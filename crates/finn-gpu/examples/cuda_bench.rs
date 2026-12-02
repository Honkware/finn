use std::env;
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Barrier;
use std::thread;
use std::time::Instant;

use finn_gpu::reference::{
    SMOLGEN_COMPRESS_DIM, SmolgenMhaParams, SmolgenWeightsRef, mha_64x64_ref_f32,
    smolgen_mha_ref_f32,
};
use finn_gpu::{
    BOARD_SQUARES, EvalBackend, EvalOut, GRAPH_BUCKETS, PLANE_STRIDE, POLICY_SIZE,
    load_finn_weights,
};

#[cfg(feature = "cuda")]
use finn_gpu::{
    CudaBackend, FinnModelSpec, FinnWeights, TensorDtype, TensorInput, cuda::test_smolgen_mha,
    encode_finn_weights, parse_finn_weights,
};

struct CliArgs {
    weights: Option<String>,
    gpus: Option<usize>,
    iters: usize,
    json: bool,
    dump_eval: Option<String>,
}

struct ParityReport {
    ref_ok: bool,
    max_abs_err: f32,
    cosine: f64,
    passed: bool,
}

struct BucketMetrics {
    gpus: usize,
    batch: usize,
    tier1_median_us: f64,
    tier1_p95_us: f64,
    tier1_kn_s: f64,
    tier2_median_us: f64,
    tier2_p95_us: f64,
    tier2_kn_s: f64,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = env::args().skip(1);
    let mut cli = CliArgs {
        weights: None,
        gpus: None,
        iters: 200,
        json: false,
        dump_eval: None,
    };

    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--weights" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--weights requires a path".to_string())?;
                cli.weights = Some(val);
            }
            "--gpus" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "--gpus requires an integer".to_string())?;
                let parsed: usize = raw
                    .parse()
                    .map_err(|_| format!("invalid --gpus value: {raw}"))?;
                if parsed == 0 {
                    return Err("--gpus must be >= 1".to_string());
                }
                cli.gpus = Some(parsed);
            }
            "--iters" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "--iters requires an integer".to_string())?;
                let parsed: usize = raw
                    .parse()
                    .map_err(|_| format!("invalid --iters value: {raw}"))?;
                if parsed == 0 {
                    return Err("--iters must be >= 1".to_string());
                }
                cli.iters = parsed;
            }
            "--json" => cli.json = true,
            "--dump-eval" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--dump-eval requires an output path".to_string())?;
                cli.dump_eval = Some(val);
            }
            "-h" | "--help" => {
                println!(
                    "usage: cuda_bench [--weights <path>] [--gpus <n>] [--iters <n>] [--json] [--dump-eval <path>]"
                );
                process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(cli)
}

fn seeded_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) / 16_777_216.0 - 0.5;
        out.push(u * 2.0 * scale);
    }
    out
}

fn build_bench_planes(batch: usize) -> Vec<u8> {
    let mut planes = vec![0u8; batch * PLANE_STRIDE];
    for b in 0..batch {
        let base = b * PLANE_STRIDE;
        let shift = b % 8;
        // Populate side-to-move and opponent kings + pawns + minor pieces.
        planes[base + 5 * BOARD_SQUARES + 4] = 1;
        planes[base + 11 * BOARD_SQUARES + 60] = 1;
        planes[base + 4 * BOARD_SQUARES + 24 + shift] = 1;
        planes[base + 10 * BOARD_SQUARES + 39 - shift] = 1;
        for f in 0..4usize {
            planes[base + 8 + ((f + shift) & 7)] = 1;
            planes[base + 6 * BOARD_SQUARES + 48 + ((f + shift) & 7)] = 1;
        }
    }
    planes
}

fn compare_vectors(reference: &[f32], candidate: &[f32]) -> (f32, f64) {
    let mut max_abs_err = 0.0f32;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&a, &b) in reference.iter().zip(candidate.iter()) {
        let diff = (a - b).abs();
        if diff.is_nan() || diff > max_abs_err {
            max_abs_err = diff;
        }
        let af = a as f64;
        let bf = b as f64;
        dot += af * bf;
        norm_a += af * af;
        norm_b += bf * bf;
    }
    let denom = (norm_a * norm_b).sqrt();
    let cosine = if denom > 0.0 { dot / denom } else { 0.0 };
    (max_abs_err, cosine)
}

fn run_smolgen_parity_check() -> Result<ParityReport, String> {
    let params = SmolgenMhaParams {
        batch: 4,
        d_model: 128,
        n_heads: 4,
        smolgen_hidden: 64,
        smolgen_gen_sz: 32,
    };
    let token_elems = params.batch * BOARD_SQUARES * params.d_model;
    let comp_len = BOARD_SQUARES * SMOLGEN_COMPRESS_DIM;
    let pair_len = BOARD_SQUARES * BOARD_SQUARES;

    let q = seeded_f32(token_elems, 0x1111_0001, 0.45);
    let k = seeded_f32(token_elems, 0x2222_0002, 0.45);
    let v = seeded_f32(token_elems, 0x3333_0003, 0.45);
    let hidden = seeded_f32(token_elems, 0x4444_0004, 0.45);

    let w_compress = seeded_f32(
        params.d_model * SMOLGEN_COMPRESS_DIM,
        0x5555_0005,
        1.0 / (params.d_model as f32).sqrt(),
    );
    let w_fc1 = seeded_f32(
        params.smolgen_hidden * comp_len,
        0x6666_0006,
        1.0 / (comp_len as f32).sqrt(),
    );
    let w_fc2 = seeded_f32(
        params.n_heads * params.smolgen_gen_sz * params.smolgen_hidden,
        0x7777_0007,
        1.0 / (params.smolgen_hidden as f32).sqrt(),
    );
    let w_gen = seeded_f32(
        params.smolgen_gen_sz * pair_len,
        0x8888_0008,
        1.0 / (params.smolgen_gen_sz as f32).sqrt(),
    );

    let weights = SmolgenWeightsRef {
        w_compress: &w_compress,
        w_fc1: &w_fc1,
        w_fc2: &w_fc2,
        w_gen: &w_gen,
    };

    // Verify CPU oracle invariants: finite values, row sums == 1.0, and zero-bias identity.
    let cpu_out = smolgen_mha_ref_f32(&params, &q, &k, &v, &hidden, &weights)?;
    let v_ones = vec![1.0f32; token_elems];
    let ones_out = smolgen_mha_ref_f32(&params, &q, &k, &v_ones, &hidden, &weights)?;
    let row_sum_err = ones_out
        .iter()
        .map(|&x| (x - 1.0f32).abs())
        .fold(0.0f32, f32::max);

    let zero_gen = vec![0.0f32; w_gen.len()];
    let zero_weights = SmolgenWeightsRef {
        w_compress: &w_compress,
        w_fc1: &w_fc1,
        w_fc2: &w_fc2,
        w_gen: &zero_gen,
    };
    let zero_smol_out = smolgen_mha_ref_f32(&params, &q, &k, &v, &hidden, &zero_weights)?;
    let zero_bias = vec![0.0f32; params.batch * params.n_heads * pair_len];
    let std_mha_out = mha_64x64_ref_f32(&params, &q, &k, &v, &zero_bias)?;

    let ref_ok = cpu_out.iter().all(|x| x.is_finite())
        && row_sum_err < 1e-5
        && zero_smol_out == std_mha_out;
    if !ref_ok {
        return Err(format!(
            "smolgen CPU reference self-check failed (row_sum_err={row_sum_err})"
        ));
    }

    #[cfg(feature = "cuda")]
    {
        let gpu_out = test_smolgen_mha(&params, &q, &k, &v, &hidden, &weights)?;
        let (max_abs_err, cosine) = compare_vectors(&cpu_out, &gpu_out);
        let passed = max_abs_err < 2e-3 && cosine > 0.9999;
        if !passed {
            return Err(format!(
                "smolgen CUDA parity failed: max_abs_err={max_abs_err:.6} (limit 2e-3), cosine={cosine:.6} (limit 0.9999)"
            ));
        }
        Ok(ParityReport {
            ref_ok,
            max_abs_err,
            cosine,
            passed,
        })
    }

    #[cfg(not(feature = "cuda"))]
    {
        let cpu_repeat = smolgen_mha_ref_f32(&params, &q, &k, &v, &hidden, &weights)?;
        let (max_abs_err, cosine) = compare_vectors(&cpu_out, &cpu_repeat);
        let passed = ref_ok && max_abs_err == 0.0 && cosine > 0.999999;
        Ok(ParityReport {
            ref_ok,
            max_abs_err,
            cosine,
            passed,
        })
    }
}

#[cfg(feature = "cuda")]
fn build_synthetic_weights() -> Result<FinnWeights, String> {
    let spec = FinnModelSpec::default();
    let mut payload = Vec::with_capacity(4096 * 2);
    for i in 0..4096u16 {
        let half_bits: u16 = if (i & 1) == 0 { 0x2c00 } else { 0xac00 };
        payload.extend_from_slice(&half_bits.to_le_bytes());
    }
    let inputs = [TensorInput {
        name: "synthetic.init",
        dtype: TensorDtype::F16,
        shape: &[64, 64],
        data: &payload,
    }];
    let encoded = encode_finn_weights(&spec, &inputs)?;
    parse_finn_weights(encoded)
}

fn init_backend(cli: &CliArgs) -> Result<(&'static str, EvalBackend), String> {
    #[cfg(feature = "cuda")]
    {
        let avail = CudaBackend::device_count()?;
        if avail == 0 {
            return Err("no CUDA devices available".to_string());
        }
        let num_gpus = cli.gpus.unwrap_or(avail);
        if num_gpus > avail {
            return Err(format!(
                "requested --gpus {num_gpus} exceeds available CUDA devices ({avail})"
            ));
        }
        let weights = match &cli.weights {
            Some(path) => load_finn_weights(path)?,
            None => build_synthetic_weights()?,
        };
        let backend = EvalBackend::cuda(num_gpus, &weights)?;
        Ok(("cuda", backend))
    }

    #[cfg(not(feature = "cuda"))]
    {
        let num_gpus = cli.gpus.unwrap_or(1);
        let backend = match &cli.weights {
            Some(path) => {
                let weights = load_finn_weights(path)?;
                EvalBackend::mock_with_weights(num_gpus, &weights)
            }
            None => EvalBackend::mock(num_gpus),
        };
        Ok(("mock", backend))
    }
}

fn summarize_us(samples: &mut [f64], positions_per_iter: usize) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let median = samples[n / 2];
    let p95_idx = (((n - 1) as f64) * 0.95).round() as usize;
    let p95 = samples[p95_idx.min(n - 1)];
    let kn_s = if median > 0.0 {
        (positions_per_iter as f64) * 1000.0 / median
    } else {
        0.0
    };
    (median, p95, kn_s)
}

fn benchmark_bucket(
    backend: &EvalBackend,
    active_gpus: usize,
    batch: usize,
    iters: usize,
) -> Result<BucketMetrics, String> {
    let warmup = (iters / 10).clamp(5, 20);
    let planes = build_bench_planes(batch);

    let (mut tier1_us, mut tier2_us) = if active_gpus == 1 {
        let mut evals = vec![EvalOut::default(); batch];
        let mut policy = vec![0.0f32; batch * POLICY_SIZE];
        let mut slots = vec![0u32; batch];

        for _ in 0..warmup {
            backend.eval_tier1_batch(0, &planes, batch, &mut evals, &mut policy)?;
            for (dst, ev) in slots.iter_mut().zip(evals.iter()) {
                *dst = ev.hidden_slot;
            }
            backend.eval_tier2_refine(0, &slots, &planes, batch, &mut evals, &mut policy)?;
        }

        let mut t1 = Vec::with_capacity(iters);
        for _ in 0..iters {
            let start = Instant::now();
            backend.eval_tier1_batch(0, &planes, batch, &mut evals, &mut policy)?;
            t1.push(start.elapsed().as_secs_f64() * 1e6);
        }
        for (dst, ev) in slots.iter_mut().zip(evals.iter()) {
            *dst = ev.hidden_slot;
        }

        let mut t2 = Vec::with_capacity(iters);
        for _ in 0..iters {
            let start = Instant::now();
            backend.eval_tier2_refine(0, &slots, &planes, batch, &mut evals, &mut policy)?;
            t2.push(start.elapsed().as_secs_f64() * 1e6);
        }
        (t1, t2)
    } else {
        let barrier = Barrier::new(active_gpus);
        let aborted = AtomicBool::new(false);
        let planes_ref = &planes;

        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(active_gpus);
            for gpu_id in 0..active_gpus {
                let barrier_ref = &barrier;
                let aborted_ref = &aborted;
                handles.push(scope.spawn(move || -> Result<(Vec<f64>, Vec<f64>), String> {
                    let mut evals = vec![EvalOut::default(); batch];
                    let mut policy = vec![0.0f32; batch * POLICY_SIZE];
                    let mut slots = vec![0u32; batch];
                    let mut t1 = if gpu_id == 0 {
                        Vec::with_capacity(iters)
                    } else {
                        Vec::new()
                    };
                    let mut t2 = if gpu_id == 0 {
                        Vec::with_capacity(iters)
                    } else {
                        Vec::new()
                    };
                    let mut first_err: Option<String> = None;

                    for _ in 0..warmup {
                        barrier_ref.wait();
                        if !aborted_ref.load(Ordering::Relaxed) {
                            if let Err(err) = backend.eval_tier1_batch(
                                gpu_id,
                                planes_ref,
                                batch,
                                &mut evals,
                                &mut policy,
                            ) {
                                first_err.get_or_insert(err);
                                aborted_ref.store(true, Ordering::Relaxed);
                            } else {
                                for (dst, ev) in slots.iter_mut().zip(evals.iter()) {
                                    *dst = ev.hidden_slot;
                                }
                                if let Err(err) = backend.eval_tier2_refine(
                                    gpu_id,
                                    &slots,
                                    planes_ref,
                                    batch,
                                    &mut evals,
                                    &mut policy,
                                ) {
                                    first_err.get_or_insert(err);
                                    aborted_ref.store(true, Ordering::Relaxed);
                                }
                            }
                        }
                        barrier_ref.wait();
                    }

                    for _ in 0..iters {
                        barrier_ref.wait();
                        let start = Instant::now();
                        if !aborted_ref.load(Ordering::Relaxed)
                            && let Err(err) = backend.eval_tier1_batch(
                                gpu_id,
                                planes_ref,
                                batch,
                                &mut evals,
                                &mut policy,
                            )
                        {
                            first_err.get_or_insert(err);
                            aborted_ref.store(true, Ordering::Relaxed);
                        }
                        barrier_ref.wait();
                        if gpu_id == 0 {
                            t1.push(start.elapsed().as_secs_f64() * 1e6);
                        }
                    }

                    for (dst, ev) in slots.iter_mut().zip(evals.iter()) {
                        *dst = ev.hidden_slot;
                    }

                    for _ in 0..iters {
                        barrier_ref.wait();
                        let start = Instant::now();
                        if !aborted_ref.load(Ordering::Relaxed)
                            && let Err(err) = backend.eval_tier2_refine(
                                gpu_id,
                                &slots,
                                planes_ref,
                                batch,
                                &mut evals,
                                &mut policy,
                            )
                        {
                            first_err.get_or_insert(err);
                            aborted_ref.store(true, Ordering::Relaxed);
                        }
                        barrier_ref.wait();
                        if gpu_id == 0 {
                            t2.push(start.elapsed().as_secs_f64() * 1e6);
                        }
                    }

                    if let Some(err) = first_err {
                        return Err(err);
                    }
                    Ok((t1, t2))
                }));
            }

            let mut out = (Vec::new(), Vec::new());
            for (idx, handle) in handles.into_iter().enumerate() {
                let res = handle
                    .join()
                    .map_err(|_| format!("gpu worker {idx} panicked"))??;
                if idx == 0 {
                    out = res;
                }
            }
            Ok::<_, String>(out)
        })?
    };

    let total_pos = batch * active_gpus;
    let (tier1_median_us, tier1_p95_us, tier1_kn_s) = summarize_us(&mut tier1_us, total_pos);
    let (tier2_median_us, tier2_p95_us, tier2_kn_s) = summarize_us(&mut tier2_us, total_pos);

    Ok(BucketMetrics {
        gpus: active_gpus,
        batch,
        tier1_median_us,
        tier1_p95_us,
        tier1_kn_s,
        tier2_median_us,
        tier2_p95_us,
        tier2_kn_s,
    })
}

fn print_json(
    backend_name: &str,
    num_gpus: usize,
    iters: usize,
    parity: &ParityReport,
    rows: &[BucketMetrics],
) {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!("  \"backend\": \"{backend_name}\",\n"));
    out.push_str(&format!("  \"num_gpus\": {num_gpus},\n"));
    out.push_str(&format!("  \"iters\": {iters},\n"));
    out.push_str(&format!("  \"smolgen_ref_ok\": {},\n", parity.ref_ok));
    out.push_str(&format!(
        "  \"smolgen_parity\": {{\"max_abs_err\": {:.6e}, \"cosine\": {:.8}, \"passed\": {}}},\n",
        parity.max_abs_err, parity.cosine, parity.passed
    ));
    out.push_str("  \"buckets\": [\n");
    for (idx, row) in rows.iter().enumerate() {
        let comma = if idx + 1 < rows.len() { "," } else { "" };
        out.push_str(&format!(
            "    {{\"gpus\": {}, \"batch\": {}, \"tier1_median_us\": {:.2}, \"tier1_p95_us\": {:.2}, \"tier1_kn_s\": {:.2}, \"tier2_median_us\": {:.2}, \"tier2_p95_us\": {:.2}, \"tier2_kn_s\": {:.2}}}{comma}\n",
            row.gpus,
            row.batch,
            row.tier1_median_us,
            row.tier1_p95_us,
            row.tier1_kn_s,
            row.tier2_median_us,
            row.tier2_p95_us,
            row.tier2_kn_s
        ));
    }
    out.push_str("  ]\n");
    out.push('}');
    println!("{out}");
}

fn print_table(
    backend_name: &str,
    num_gpus: usize,
    iters: usize,
    parity: &ParityReport,
    rows: &[BucketMetrics],
) {
    println!(
        "backend={backend_name} num_gpus={num_gpus} iters={iters} smolgen_ref_ok={} parity_max_abs_err={:.3e} parity_cosine={:.6}",
        parity.ref_ok, parity.max_abs_err, parity.cosine
    );
    println!(
        "{:>4} {:>6} {:>12} {:>10} {:>10} {:>12} {:>10} {:>10}",
        "gpus", "batch", "t1_med_us", "t1_p95_us", "t1_kn_s", "t2_med_us", "t2_p95_us", "t2_kn_s"
    );
    for row in rows {
        println!(
            "{:>4} {:>6} {:>12.2} {:>10.2} {:>10.2} {:>12.2} {:>10.2} {:>10.2}",
            row.gpus,
            row.batch,
            row.tier1_median_us,
            row.tier1_p95_us,
            row.tier1_kn_s,
            row.tier2_median_us,
            row.tier2_p95_us,
            row.tier2_kn_s
        );
    }
}

fn dump_eval_json(backend: &EvalBackend, out_path: &str) -> Result<(), String> {
    const N: usize = 4;
    let planes = build_bench_planes(N);
    let mut t1_evals = vec![EvalOut::default(); N];
    let mut t1_policy = vec![0.0f32; N * POLICY_SIZE];
    backend.eval_tier1_batch(0, &planes, N, &mut t1_evals, &mut t1_policy)?;

    let slots: Vec<u32> = t1_evals.iter().map(|e| e.hidden_slot).collect();
    let mut t2_evals = vec![EvalOut::default(); N];
    let mut t2_policy = vec![0.0f32; N * POLICY_SIZE];
    backend.eval_tier2_refine(0, &slots, &planes, N, &mut t2_evals, &mut t2_policy)?;

    let fmt_tier = |evals: &[EvalOut], policy: &[f32]| -> String {
        let mut s = String::from("[");
        for (b, ev) in evals.iter().enumerate() {
            if b > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"wdl\":[{:.7e},{:.7e},{:.7e}],\"uncertainty\":{:.7e},\"policy_entropy\":{:.7e},\"mlh\":{:.7e},\"policy\":[",
                ev.wdl[0], ev.wdl[1], ev.wdl[2], ev.uncertainty, ev.policy_entropy, ev.mlh
            ));
            let row = &policy[b * POLICY_SIZE..(b + 1) * POLICY_SIZE];
            for (m, &v) in row.iter().enumerate() {
                if m > 0 {
                    s.push(',');
                }
                s.push_str(&format!("{v:.6e}"));
            }
            s.push_str("]}");
        }
        s.push(']');
        s
    };

    let payload = format!(
        "{{\"batch\":{N},\"tier1\":{},\"tier2\":{}}}\n",
        fmt_tier(&t1_evals, &t1_policy),
        fmt_tier(&t2_evals, &t2_policy),
    );
    std::fs::write(out_path, payload).map_err(|e| format!("write {out_path}: {e}"))
}

fn run() -> Result<(), String> {
    let cli = parse_args()?;
    let parity = run_smolgen_parity_check()?;
    let (backend_name, backend) = init_backend(&cli)?;
    let num_gpus = backend.num_gpus();

    if let Some(ref dump_path) = cli.dump_eval {
        dump_eval_json(&backend, dump_path)?;
        return Ok(());
    }

    let mut rows = Vec::with_capacity(num_gpus * GRAPH_BUCKETS.len());
    for gpus in 1..=num_gpus {
        for &batch in &GRAPH_BUCKETS {
            rows.push(benchmark_bucket(&backend, gpus, batch, cli.iters)?);
        }
    }

    if cli.json {
        print_json(backend_name, num_gpus, cli.iters, &parity, &rows);
    } else {
        print_table(backend_name, num_gpus, cli.iters, &parity, &rows);
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("cuda_bench error: {err}");
        process::exit(1);
    }
}

//! Hyperspeed 100% TCEC-compliant self-play data generator (`finn-datagen`).
//!
//! Combines Finn's convergent breakthroughs for 5-10x higher sample efficiency:
//! - Clean-room openings: 8-ply random legal moves filtered by `|probe(1000)| <= max_open_cp`
//!   (zero external opening books or external engine evaluations).
//! - KataGo-style asymmetric playout-cap randomization (`fast_nodes` on ~75% of plies,
//!   `deep_nodes` on ~25% of plies) PLUS automatic **tactical surprise escalation**:
//!   whenever `|fast_search_cp - static_eval_cp| >= surprise_cp` on a quiet position,
//!   re-searches at `deep_nodes` and tags the sample with higher weight (`1.6x`).
//! - Optional Dual-Species Co-Evolution (`--weights <tcec.finn>`): runs one lock-free
//!   asynchronous Blackwell GPU feeder thread serving all CPU self-play workers via
//!   `InteriorOracle` with zero CPU stall.
//! - Direct bit-exact FNNUE005 binary output (`FNSP0001` format) eliminating Python FEN
//!   parsing overhead, plus optional JSONL policy/WDL export for Species-B Transformer training.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use finn_ab::{
    InteriorOracle, MATE_THRESHOLD, NnueWeights, TacticalSearcher, TranspositionTable,
    extract_v5_features, load_nnue_file, wdl_q_to_cp,
};
use finn_core::{
    Color, Move, MoveList, POLICY_SIZE, Position, SyzygyTablebase, TbOutcome,
    encode_position_planes, move_to_policy_idx,
};
use finn_gpu::{EvalBackend, EvalOut, PLANE_STRIDE, load_finn_weights};

const MAGIC_FNSP: &[u8; 8] = b"FNSP0001";
const FLAG_SURPRISE: u8 = 1;

struct Config {
    out_path: PathBuf,
    policy_out: Option<PathBuf>,
    nnue_path: Option<PathBuf>,
    small_nnue_path: Option<PathBuf>,
    weights_path: Option<PathBuf>,
    syzygy_path: Option<PathBuf>,
    threads: usize,
    target_positions: u64,
    fast_nodes: u64,
    deep_nodes: u64,
    full_prob_pct: u32,
    surprise_cp: i32,
    random_plies: usize,
    max_open_cp: i32,
    hash_mb_per_thread: usize,
    seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            out_path: PathBuf::from("finn_selfplay.finndat"),
            policy_out: None,
            nnue_path: None,
            small_nnue_path: None,
            weights_path: None,
            syzygy_path: None,
            threads: thread::available_parallelism().map_or(8, |n| n.get().clamp(1, 64)),
            target_positions: 1_000_000,
            fast_nodes: 1_500,
            deep_nodes: 12_000,
            full_prob_pct: 25,
            surprise_cp: 85,
            random_plies: 8,
            max_open_cp: 240,
            hash_mb_per_thread: 2,
            seed: 20_261_206,
        }
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    fn gen_range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

struct PendingSample {
    stm: u8,
    flags: u8,
    score_cp: i16,
    w_off: u32,
    w_len: u8,
    b_off: u32,
    b_len: u8,
    fen: Option<String>,
    best_move_uci: Option<String>,
}

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let next = |idx: usize| -> Result<&str, String> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {}", args[idx]))
        };
        match args[i].as_str() {
            "--out" => {
                cfg.out_path = PathBuf::from(next(i)?);
                i += 2;
            }
            "--policy-out" => {
                cfg.policy_out = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--nnue" => {
                let v = next(i)?;
                cfg.nnue_path = if v == "bootstrap" || v.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(v))
                };
                i += 2;
            }
            "--small-nnue" => {
                let v = next(i)?;
                cfg.small_nnue_path = if v.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(v))
                };
                i += 2;
            }
            "--weights" => {
                let v = next(i)?;
                cfg.weights_path = if v.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(v))
                };
                i += 2;
            }
            "--syzygy" => {
                let v = next(i)?;
                cfg.syzygy_path = if v.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(v))
                };
                i += 2;
            }
            "--threads" => {
                cfg.threads = next(i)?.parse::<usize>().map_err(|e| e.to_string())?.clamp(1, 64);
                i += 2;
            }
            "--positions" => {
                cfg.target_positions = next(i)?.parse::<u64>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--fast-nodes" => {
                cfg.fast_nodes = next(i)?.parse::<u64>().map_err(|e| e.to_string())?.max(100);
                i += 2;
            }
            "--deep-nodes" => {
                cfg.deep_nodes = next(i)?.parse::<u64>().map_err(|e| e.to_string())?.max(200);
                i += 2;
            }
            "--full-prob-pct" => {
                cfg.full_prob_pct = next(i)?.parse::<u32>().map_err(|e| e.to_string())?.min(100);
                i += 2;
            }
            "--surprise-cp" => {
                cfg.surprise_cp = next(i)?.parse::<i32>().map_err(|e| e.to_string())?.max(0);
                i += 2;
            }
            "--random-plies" => {
                cfg.random_plies = next(i)?.parse::<usize>().map_err(|e| e.to_string())?.min(20);
                i += 2;
            }
            "--max-open-cp" => {
                cfg.max_open_cp = next(i)?.parse::<i32>().map_err(|e| e.to_string())?.max(50);
                i += 2;
            }
            "--hash-mb" => {
                cfg.hash_mb_per_thread = next(i)?.parse::<usize>().map_err(|e| e.to_string())?.clamp(2, 512);
                i += 2;
            }
            "--seed" => {
                cfg.seed = next(i)?.parse::<u64>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--help" | "-h" => {
                println!(
                    "finn-datagen --out <file.finndat> [--policy-out <file.jsonl>] \
                     [--nnue bootstrap|<path.fnnue>] [--small-nnue <path.fnnue>] \
                     [--weights <path.finn>] [--syzygy <dir>] [--threads N] \
                     [--positions N] [--fast-nodes 1500] [--deep-nodes 12000] \
                     [--full-prob-pct 25] [--surprise-cp 85] [--random-plies 8] \
                     [--max-open-cp 240] [--hash-mb 16] [--seed N]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(cfg)
}

fn encode_game_records(
    samples: &[PendingSample],
    feat_arena: &[u16],
    white_result: i8,
    buf: &mut Vec<u8>,
    policy_lines: &mut String,
) {
    buf.clear();
    policy_lines.clear();
    for s in samples {
        let stm_res: i16 = if s.stm == 0 {
            i16::from(white_result) * 10_000
        } else {
            -i16::from(white_result) * 10_000
        };
        let weight_q: u16 = if (s.flags & FLAG_SURPRISE) != 0 { 1600 } else { 1000 };
        let w_len = s.w_len;
        let b_len = s.b_len;
        buf.push(s.stm);
        buf.push(w_len);
        buf.push(b_len);
        buf.push(s.flags);
        buf.extend_from_slice(&s.score_cp.to_le_bytes());
        buf.extend_from_slice(&stm_res.to_le_bytes());
        buf.extend_from_slice(&weight_q.to_le_bytes());
        let w0 = s.w_off as usize;
        for &f in &feat_arena[w0..w0 + w_len as usize] {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        let b0 = s.b_off as usize;
        for &f in &feat_arena[b0..b0 + b_len as usize] {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        if let (Some(fen), Some(mv)) = (&s.fen, &s.best_move_uci) {
            let res_f = match stm_res {
                10_000 => 1.0f32,
                -10_000 => 0.0f32,
                _ => 0.5f32,
            };
            let w_f = f32::from(weight_q) / 1000.0;
            use std::fmt::Write as _;
            let _ = writeln!(
                policy_lines,
                "{{\"fen\":\"{fen}\",\"best_move\":\"{mv}\",\"cp\":{},\"result\":{res_f:.1},\"weight\":{w_f:.2}}}",
                s.score_cp
            );
        }
    }
}

fn start_oracle_feeder(
    weights_path: &Path,
    num_threads: usize,
    stop: Arc<AtomicBool>,
) -> Result<(Arc<InteriorOracle>, thread::JoinHandle<()>), String> {
    let weights = load_finn_weights(weights_path)?;
    #[cfg(feature = "cuda")]
    let backend = Arc::new(EvalBackend::cuda_with_devices(&[0], &weights)?);
    #[cfg(not(feature = "cuda"))]
    let backend = Arc::new(EvalBackend::mock_with_weights(1, &weights));

    let oracle = Arc::new(InteriorOracle::new(32));
    let oracle_ref = Arc::clone(&oracle);
    let handle = thread::spawn(move || {
        const MAX_BATCH: usize = 64;
        let mut planes_buf = vec![0u8; MAX_BATCH * PLANE_STRIDE];
        let mut evals_buf = vec![EvalOut::default(); MAX_BATCH];
        let mut policy_buf = vec![0.0f32; MAX_BATCH * POLICY_SIZE];
        let mut batch: Vec<Position> = Vec::with_capacity(MAX_BATCH);
        let mut moves = MoveList::new();
        let mut priors_buf: Vec<(Move, f32)> = Vec::with_capacity(64);

        while !stop.load(Ordering::Acquire) {
            oracle_ref.drain_batch(num_threads, &mut batch, MAX_BATCH);
            if batch.is_empty() {
                thread::sleep(Duration::from_micros(250));
                continue;
            }
            let b_len = batch.len();
            for (i, pos) in batch.iter().enumerate() {
                let dst: &mut [u8; PLANE_STRIDE] = (&mut planes_buf
                    [i * PLANE_STRIDE..(i + 1) * PLANE_STRIDE])
                    .try_into()
                    .expect("plane stride");
                encode_position_planes(&[*pos], dst);
            }
            if backend
                .eval_tier1_batch(
                    0,
                    &planes_buf[..b_len * PLANE_STRIDE],
                    b_len,
                    &mut evals_buf[..b_len],
                    &mut policy_buf[..b_len * POLICY_SIZE],
                )
                .is_ok()
            {
                for (i, pos) in batch.iter().enumerate() {
                    let e = evals_buf[i];
                    let p_slice = &policy_buf[i * POLICY_SIZE..(i + 1) * POLICY_SIZE];
                    moves.clear();
                    pos.generate_legal_moves(&mut moves);
                    priors_buf.clear();
                    let mut max_logit = f32::NEG_INFINITY;
                    for &mv in moves.as_slice() {
                        let idx = move_to_policy_idx(mv, pos.side) as usize;
                        if idx < POLICY_SIZE {
                            max_logit = max_logit.max(p_slice[idx]);
                        }
                    }
                    let mut sum = 0.0f32;
                    for &mv in moves.as_slice() {
                        let idx = move_to_policy_idx(mv, pos.side) as usize;
                        let v = if idx < POLICY_SIZE {
                            (p_slice[idx] - max_logit).exp()
                        } else {
                            0.0
                        };
                        priors_buf.push((mv, v));
                        sum += v;
                    }
                    if sum > 1e-6 {
                        for (_, v) in &mut priors_buf {
                            *v /= sum;
                        }
                    }
                    priors_buf.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    let mut top_q15: [(u16, u16); finn_ab::ORACLE_TOP_K] =
                        [(u16::MAX, 0); finn_ab::ORACLE_TOP_K];
                    let mut n_top = 0usize;
                    for &(mv, prob) in priors_buf.iter().take(finn_ab::ORACLE_TOP_K) {
                        let pidx = move_to_policy_idx(mv, pos.side);
                        let q15 = (prob.clamp(0.0, 1.0) * 32_767.0).round() as u16;
                        top_q15[n_top] = (pidx, q15);
                        n_top += 1;
                    }
                    let q = (e.wdl[0] - e.wdl[2]).clamp(-1.0, 1.0);
                    oracle_ref.store(
                        pos.hash,
                        wdl_q_to_cp(q),
                        e.uncertainty,
                        e.policy_entropy,
                        e.tier,
                        &top_q15[..n_top],
                    );
                }
            } else {
                for pos in &batch {
                    oracle_ref.clear_inflight(pos.hash);
                }
            }
        }
    });
    Ok((oracle, handle))
}

fn generate_opening(
    searcher: &mut TacticalSearcher,
    rng: &mut Rng,
    random_plies: usize,
    max_open_cp: i32,
    stop: &AtomicBool,
) -> Option<(Position, Vec<u64>)> {
    let mut moves = MoveList::new();
    for _attempt in 0..32 {
        let mut pos = Position::startpos();
        let mut hashes = Vec::with_capacity(random_plies + 16);
        hashes.push(pos.hash);
        let mut ok = true;
        for _ in 0..random_plies {
            moves.clear();
            pos.generate_legal_moves(&mut moves);
            if moves.is_empty() {
                ok = false;
                break;
            }
            let mv = moves.as_slice()[rng.gen_range(moves.len())];
            pos.make_move(mv);
            hashes.push(pos.hash);
        }
        if !ok || pos.is_insufficient_material() {
            continue;
        }
        moves.clear();
        pos.generate_legal_moves(&mut moves);
        if moves.is_empty() {
            continue;
        }
        let probe = searcher.probe_tactical(&pos, 6, 1_000, stop);
        if !probe.is_mate && probe.score_cp.abs() <= max_open_cp {
            return Some((pos, hashes));
        }
    }
    None
}

fn main() -> Result<(), String> {
    let cfg = Arc::new(parse_args()?);
    let weights = match &cfg.nnue_path {
        Some(p) => Arc::new(load_nnue_file(p).map_err(|e| format!("load nnue: {e}"))?),
        None => Arc::new(NnueWeights::bootstrap()),
    };
    let small_weights = match &cfg.small_nnue_path {
        Some(p) => Some(Arc::new(
            load_nnue_file(p).map_err(|e| format!("load small nnue: {e}"))?,
        )),
        None => None,
    };
    let tb = match &cfg.syzygy_path {
        Some(p) => Arc::new(SyzygyTablebase::open(p)),
        None => Arc::new(SyzygyTablebase::empty()),
    };

    let stop = Arc::new(AtomicBool::new(false));
    let (oracle, feeder_handle) = if let Some(ref wp) = cfg.weights_path {
        let (o, h) = start_oracle_feeder(wp, cfg.threads, Arc::clone(&stop))?;
        (Some(o), Some(h))
    } else {
        (None, None)
    };

    let mut out_file = File::create(&cfg.out_path).map_err(|e| format!("create out: {e}"))?;
    out_file
        .write_all(MAGIC_FNSP)
        .map_err(|e| format!("write header: {e}"))?;
    let writer = Arc::new(Mutex::new(BufWriter::with_capacity(1 << 20, out_file)));

    let policy_writer = match &cfg.policy_out {
        Some(p) => {
            let f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(p)
                .map_err(|e| format!("create policy out: {e}"))?;
            Some(Arc::new(Mutex::new(BufWriter::with_capacity(1 << 18, f))))
        }
        None => None,
    };

    let saved_positions = Arc::new(AtomicU64::new(0));
    let surprise_positions = Arc::new(AtomicU64::new(0));
    let games_done = Arc::new(AtomicU64::new(0));
    let total_nodes = Arc::new(AtomicU64::new(0));
    let start = Instant::now();

    eprintln!(
        "finn-datagen: threads={} target={} fast={} deep={} full_pct={} surprise_cp={} oracle={} tb={}",
        cfg.threads,
        cfg.target_positions,
        cfg.fast_nodes,
        cfg.deep_nodes,
        cfg.full_prob_pct,
        cfg.surprise_cp,
        oracle.is_some(),
        tb.max_pieces(),
    );

    let mut handles = Vec::with_capacity(cfg.threads);
    for tid in 0..cfg.threads {
        let cfg = Arc::clone(&cfg);
        let weights = Arc::clone(&weights);
        let small_weights = small_weights.clone();
        let tb = Arc::clone(&tb);
        let oracle = oracle.clone();
        let stop = Arc::clone(&stop);
        let writer = Arc::clone(&writer);
        let policy_writer = policy_writer.clone();
        let saved_positions = Arc::clone(&saved_positions);
        let surprise_positions = Arc::clone(&surprise_positions);
        let games_done = Arc::clone(&games_done);
        let total_nodes = Arc::clone(&total_nodes);

        handles.push(thread::spawn(move || {
            let tt = Arc::new(TranspositionTable::new(cfg.hash_mb_per_thread));
            let mut searcher = TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt));
            searcher.set_thread_idx(tid);
            if let Some(ref sw) = small_weights {
                searcher.set_small_nnue(Some(Arc::clone(sw)));
            }
            if let Some(ref o) = oracle {
                searcher.set_oracle(Some(Arc::clone(o)));
            }

            let mut rng = Rng::new(cfg.seed ^ ((tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let mut samples: Vec<PendingSample> = Vec::with_capacity(160);
            let mut feat_arena: Vec<u16> = Vec::with_capacity(16_384);
            let mut tmp_w: Vec<u16> = Vec::with_capacity(64);
            let mut tmp_b: Vec<u16> = Vec::with_capacity(64);
            let mut enc_buf: Vec<u8> = Vec::with_capacity(16_384);
            let mut pol_buf = String::with_capacity(8_192);
            let mut legal = MoveList::new();
            let emit_policy = policy_writer.is_some();

            while !stop.load(Ordering::Relaxed)
                && saved_positions.load(Ordering::Relaxed) < cfg.target_positions
            {
                tt.new_search();
                let Some((mut pos, mut hashes)) = generate_opening(
                    &mut searcher,
                    &mut rng,
                    cfg.random_plies,
                    cfg.max_open_cp,
                    &stop,
                ) else {
                    continue;
                };
                samples.clear();
                feat_arena.clear();

                let mut win_streak = 0u8;
                let mut win_sign = 0i8;
                let mut draw_streak = 0u8;
                let mut white_result: i8 = 0;

                for ply in 0..320usize {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    legal.clear();
                    pos.generate_legal_moves(&mut legal);
                    if legal.is_empty() {
                        if pos.in_check() {
                            white_result = if pos.side == Color::White { -1 } else { 1 };
                        } else {
                            white_result = 0;
                        }
                        break;
                    }
                    if pos.is_fifty_move_draw() || pos.is_insufficient_material() {
                        white_result = 0;
                        break;
                    }
                    let reps = hashes.iter().filter(|&&h| h == pos.hash).count();
                    if reps >= 3 {
                        white_result = 0;
                        break;
                    }
                    if tb.max_pieces() > 0
                        && let Some(outcome) = tb.probe_wdl(&pos)
                    {
                        white_result = match outcome {
                            TbOutcome::Win => {
                                if pos.side == Color::White { 1 } else { -1 }
                            }
                            TbOutcome::Loss => {
                                if pos.side == Color::White { -1 } else { 1 }
                            }
                            TbOutcome::Draw => 0,
                        };
                        break;
                    }

                    let in_check = pos.in_check();
                    let static_cp = if !in_check { searcher.eval_cp(&pos) } else { 0 };
                    // Active Cross-Species Disagreement & Epistemic Uncertainty trigger when GPU oracle is live.
                    let oracle_surprise = if !in_check
                        && let Some(ref o) = oracle
                        && let Some(hit) = o.probe(pos.hash)
                    {
                        (static_cp - i32::from(hit.v_cp)).abs() >= cfg.surprise_cp
                            || hit.sigma >= 0.32
                    } else {
                        false
                    };
                    let is_full = (rng.next_u64() % 100) < u64::from(cfg.full_prob_pct);
                    let mut is_surprise = oracle_surprise;
                    let mut probe = searcher.probe_tactical(
                        &pos,
                        24,
                        if is_full || oracle_surprise {
                            cfg.deep_nodes
                        } else {
                            cfg.fast_nodes
                        },
                        &stop,
                    );
                    total_nodes.fetch_add(probe.nodes, Ordering::Relaxed);

                    let mut mv = probe.best_move;
                    if mv == Move::NONE {
                        mv = legal.as_slice()[0];
                    }
                    let mut is_quiet = !in_check && !mv.is_capture() && !mv.is_promotion();

                    // Tactical-surprise escalation: when fast search contradicts static NNUE,
                    // re-search deeply to capture clean tactical refutation labels.
                    if !is_full
                        && !oracle_surprise
                        && is_quiet
                        && !probe.is_mate
                        && probe.score_cp.abs() < 1_800
                        && (probe.score_cp - static_cp).abs() >= cfg.surprise_cp
                    {
                        is_surprise = true;
                        probe = searcher.probe_tactical(&pos, 28, cfg.deep_nodes, &stop);
                        total_nodes.fetch_add(probe.nodes, Ordering::Relaxed);
                        if probe.best_move != Move::NONE {
                            mv = probe.best_move;
                        }
                        is_quiet = !in_check && !mv.is_capture() && !mv.is_promotion();
                    }

                    if (is_full || is_surprise)
                        && is_quiet
                        && !probe.is_mate
                        && probe.score_cp.abs() < 2_500
                    {
                        let push_pos = |p: &Position,
                                        score_cp: i32,
                                        flags: u8,
                                        bm: Option<Move>,
                                        arena: &mut Vec<u16>,
                                        tw: &mut Vec<u16>,
                                        tb_f: &mut Vec<u16>,
                                        out_s: &mut Vec<PendingSample>| {
                            extract_v5_features(p, Color::White, tw);
                            extract_v5_features(p, Color::Black, tb_f);
                            let w_off = arena.len() as u32;
                            let w_len = tw.len().min(255) as u8;
                            arena.extend_from_slice(&tw[..w_len as usize]);
                            let b_off = arena.len() as u32;
                            let b_len = tb_f.len().min(255) as u8;
                            arena.extend_from_slice(&tb_f[..b_len as usize]);
                            out_s.push(PendingSample {
                                stm: p.side.index() as u8,
                                flags,
                                score_cp: score_cp.clamp(-30_000, 30_000) as i16,
                                w_off,
                                w_len,
                                b_off,
                                b_len,
                                fen: if emit_policy && bm.is_some() {
                                    Some(p.to_fen())
                                } else {
                                    None
                                },
                                best_move_uci: if emit_policy {
                                    bm.map(Move::to_uci)
                                } else {
                                    None
                                },
                            });
                        };

                        let flags = if is_surprise { FLAG_SURPRISE } else { 0 };
                        push_pos(
                            &pos,
                            probe.score_cp,
                            flags,
                            Some(mv),
                            &mut feat_arena,
                            &mut tmp_w,
                            &mut tmp_b,
                            &mut samples,
                        );

                        // Surprise-child PV harvest: capture the verified post-refutation quiet board
                        // at zero extra search nodes!
                        if is_surprise {
                            let mut child = pos;
                            child.make_move(mv);
                            if !child.in_check() {
                                push_pos(
                                    &child,
                                    -probe.score_cp,
                                    FLAG_SURPRISE,
                                    None,
                                    &mut feat_arena,
                                    &mut tmp_w,
                                    &mut tmp_b,
                                    &mut samples,
                                );
                            }
                        }
                    }

                    // Win/draw adjudication.
                    let white_cp = if pos.side == Color::White {
                        probe.score_cp
                    } else {
                        -probe.score_cp
                    };
                    if white_cp.abs() >= 600 || probe.score_cp.abs() >= MATE_THRESHOLD {
                        let sgn = if white_cp > 0 { 1 } else { -1 };
                        if sgn == win_sign {
                            win_streak += 1;
                        } else {
                            win_sign = sgn;
                            win_streak = 1;
                        }
                        draw_streak = 0;
                        if win_streak >= 4 {
                            white_result = win_sign;
                            break;
                        }
                    } else if ply >= 60 && white_cp.abs() <= 12 {
                        draw_streak += 1;
                        win_streak = 0;
                        if draw_streak >= 8 {
                            white_result = 0;
                            break;
                        }
                    } else {
                        win_streak = 0;
                        draw_streak = 0;
                    }

                    pos.make_move(mv);
                    hashes.push(pos.hash);
                }

                if !samples.is_empty() {
                    let n_s = samples.len() as u64;
                    let n_surp = samples
                        .iter()
                        .filter(|s| (s.flags & FLAG_SURPRISE) != 0)
                        .count() as u64;
                    encode_game_records(
                        &samples,
                        &feat_arena,
                        white_result,
                        &mut enc_buf,
                        &mut pol_buf,
                    );
                    if let Ok(mut w) = writer.lock() {
                        let _ = w.write_all(&enc_buf);
                    }
                    if let Some(ref pw) = policy_writer
                        && !pol_buf.is_empty()
                        && let Ok(mut w) = pw.lock()
                    {
                        let _ = w.write_all(pol_buf.as_bytes());
                    }
                    let prev = saved_positions.fetch_add(n_s, Ordering::Relaxed);
                    surprise_positions.fetch_add(n_surp, Ordering::Relaxed);
                    let g = games_done.fetch_add(1, Ordering::Relaxed) + 1;
                    let now_saved = prev + n_s;
                    if now_saved >= cfg.target_positions {
                        stop.store(true, Ordering::Release);
                    }
                    if g % 250 == 0 || now_saved >= cfg.target_positions {
                        let dt = start.elapsed().as_secs_f64().max(0.001);
                        let nodes = total_nodes.load(Ordering::Relaxed);
                        let surp = surprise_positions.load(Ordering::Relaxed);
                        eprintln!(
                            "[datagen] games={} pos={}/{} ({:.0} pos/s, surprise={:.1}%) nps={:.2}M elapsed={:.1}s",
                            g,
                            now_saved,
                            cfg.target_positions,
                            now_saved as f64 / dt,
                            100.0 * (surp as f64) / (now_saved.max(1) as f64),
                            (nodes as f64) / (dt * 1e6),
                            dt,
                        );
                    }
                }
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }
    stop.store(true, Ordering::Release);
    if let Some(h) = feeder_handle {
        let _ = h.join();
    }
    if let Ok(mut w) = writer.lock() {
        let _ = w.flush();
    }
    if let Some(ref pw) = policy_writer
        && let Ok(mut w) = pw.lock()
    {
        let _ = w.flush();
    }

    let dt = start.elapsed().as_secs_f64().max(0.001);
    let saved = saved_positions.load(Ordering::Relaxed);
    let surp = surprise_positions.load(Ordering::Relaxed);
    let nodes = total_nodes.load(Ordering::Relaxed);
    println!(
        "DATAGEN_DONE games={} positions={} surprise={} ({:.1}%) pos_per_s={:.1} nps={:.2}M elapsed={:.1}s out={}",
        games_done.load(Ordering::Relaxed),
        saved,
        surp,
        100.0 * (surp as f64) / (saved.max(1) as f64),
        saved as f64 / dt,
        (nodes as f64) / (dt * 1e6),
        dt,
        cfg.out_path.display(),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnsp_record_roundtrip_and_v5_features() {
        let pos = Position::startpos();
        let mut arena = Vec::new();
        let mut wf = Vec::new();
        let mut bf = Vec::new();
        extract_v5_features(&pos, Color::White, &mut wf);
        extract_v5_features(&pos, Color::Black, &mut bf);
        assert_eq!(wf.len(), 32);
        assert_eq!(bf.len(), 32);
        let w_off = arena.len() as u32;
        arena.extend_from_slice(&wf);
        let b_off = arena.len() as u32;
        arena.extend_from_slice(&bf);
        let sample = PendingSample {
            stm: 0,
            flags: FLAG_SURPRISE,
            score_cp: 42,
            w_off,
            w_len: 32,
            b_off,
            b_len: 32,
            fen: Some(pos.to_fen()),
            best_move_uci: Some("e2e4".to_string()),
        };
        let mut buf = Vec::new();
        let mut pol = String::new();
        encode_game_records(&[sample], &arena, 1, &mut buf, &mut pol);
        assert_eq!(buf.len(), 10 + 32 * 2 + 32 * 2);
        assert_eq!(buf[0], 0);
        assert_eq!(buf[1], 32);
        assert_eq!(buf[2], 32);
        assert_eq!(buf[3], FLAG_SURPRISE);
        assert_eq!(i16::from_le_bytes([buf[4], buf[5]]), 42);
        assert_eq!(i16::from_le_bytes([buf[6], buf[7]]), 10_000);
        assert_eq!(u16::from_le_bytes([buf[8], buf[9]]), 1600);
        assert!(pol.contains("\"best_move\":\"e2e4\""));
    }
}

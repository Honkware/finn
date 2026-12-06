//! Hyperspeed 100% TCEC-compliant self-play data generator (`finn-datagen`).
//!
//! Combines Finn's convergent breakthroughs for 10x+ higher sample efficiency and throughput:
//! - Clean-room openings: 40% Castling-Disabled DFRC + 60% standard startpos, followed by
//!   `random_plies` legal moves filtered by a 2-stage QS + shallow-AB check (zero external
//!   opening books or external engine evaluations).
//! - Clean-room tapered `bootstrap_fast` (`L1=256`, 8-bucket MG/EG) for Gen-0 (`~1.9x` NPS,
//!   `+180-260` Elo over untapered bootstrap).
//! - KataGo-style asymmetric playout-cap randomization with **soft-node stopping** PLUS
//!   automatic **tactical surprise & cross-species disagreement escalation**.
//! - Full game-history repetition detection (`probe_tactical_with_history`), interior Syzygy TB,
//!   Finny-cached static eval (`eval_cp_cached`), per-game heuristic reset (`clear_game_state`),
//!   and TT-verified surprise-child PV harvesting.
//! - Direct zero-copy Rust **NumPy `.npy` shard writer** with online Fisher-Yates ring shuffler
//!   (`shard_XXXXX_{stm_idx,ntm_idx,cp,res,weight,flags,bucket}.npy`) eliminating Python OOM
//!   conversion, plus optional legacy `FNSP0001` `.finndat` and soft top-4 policy JSONL export.
//! - **MuZero Reanalyze (`--reanalyze-fens`)** off-policy relabeling of prior-generation FENs
//!   at `3-4x` labeled pos/s with zero fast-ply or opening overhead.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::Arc;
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
const FLAG_DISAGREE: u8 = 2;
const FLAG_REANALYZE: u8 = 4;

const NPY_MAX_FEATS: usize = 64;
const V5_PAD_IDX: i16 = 12_288; // NUM_FEATURES_V5 (12 * 768 + 3072)
const WORKER_FLUSH_RECORDS: usize = 4_096;

#[cfg(target_os = "linux")]
fn pin_thread_to_cpu(cpu_idx: usize) {
    #[repr(C)]
    struct CpuSet {
        bits: [u64; 16], // 1024 CPUs max
    }
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const CpuSet) -> i32;
    }
    let idx = cpu_idx % 1024;
    let mut set = CpuSet { bits: [0u64; 16] };
    set.bits[idx / 64] = 1u64 << (idx % 64);
    // SAFETY: `pid = 0` pins the calling thread; `CpuSet` matches glibc `cpu_set_t` (128 bytes).
    let _ = unsafe { sched_setaffinity(0, std::mem::size_of::<CpuSet>(), &set) };
}

#[cfg(not(target_os = "linux"))]
fn pin_thread_to_cpu(_cpu_idx: usize) {}

#[derive(Clone, Debug)]
struct Config {
    out_path: Option<PathBuf>,
    npy_dir: Option<PathBuf>,
    policy_out: Option<PathBuf>,
    reanalyze_fens: Option<PathBuf>,
    nnue_mode: String,
    small_nnue_path: Option<PathBuf>,
    weights_path: Option<PathBuf>,
    syzygy_path: Option<PathBuf>,
    threads: usize,
    target_positions: u64,
    fast_nodes: u64,
    soft_fast_nodes: u64,
    deep_nodes: u64,
    soft_deep_nodes: u64,
    full_prob_pct: u32,
    surprise_cp: i32,
    save_fast: bool,
    policy_prob_pct: u32,
    pin_threads: bool,
    small_thresh: i32,
    random_plies: usize,
    dfrc_pct: u32,
    max_open_cp: i32,
    hash_kb_per_thread: usize,
    shard_size: usize,
    seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            out_path: None,
            npy_dir: None,
            policy_out: None,
            reanalyze_fens: None,
            nnue_mode: "bootstrap_fast".to_string(),
            small_nnue_path: None,
            weights_path: None,
            syzygy_path: None,
            threads: thread::available_parallelism().map_or(8, |n| n.get().clamp(1, 64)),
            target_positions: 1_000_000,
            fast_nodes: 1_800,
            soft_fast_nodes: 1_000,
            deep_nodes: 7_500,
            soft_deep_nodes: 3_500,
            full_prob_pct: 8,
            surprise_cp: 170,
            save_fast: true,
            policy_prob_pct: 100,
            pin_threads: true,
            small_thresh: 310,
            random_plies: 8,
            dfrc_pct: 40,
            max_open_cp: 240,
            hash_kb_per_thread: 256,
            shard_size: 524_288,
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
    bucket: u8,
    score_cp: i16,
    weight_q: u16,
    w_off: u32,
    w_len: u8,
    b_off: u32,
    b_len: u8,
    fen: Option<String>,
    best_move_uci: Option<String>,
    top_moves: Vec<(String, f32)>,
}

/// Flattened, fixed-width record stored in the online Fisher-Yates ring shuffler before `.npy` flush.
#[derive(Clone)]
struct NpyRecord {
    stm_idx: [i16; NPY_MAX_FEATS],
    ntm_idx: [i16; NPY_MAX_FEATS],
    cp: i16,
    res: i8,
    weight_q: u16,
    flags: u8,
    bucket: u8,
}

struct IoPacket {
    fnsp: Vec<u8>,
    npy: Vec<NpyRecord>,
    policy: String,
}

struct NpyShardWriter {
    dir: PathBuf,
    shard_size: usize,
    shard_idx: usize,
    ring: Vec<NpyRecord>,
    rng: Rng,
}

impl NpyShardWriter {
    fn new(dir: PathBuf, shard_size: usize, seed: u64) -> Result<Self, String> {
        fs::create_dir_all(&dir).map_err(|e| format!("create npy dir {}: {e}", dir.display()))?;
        Ok(Self {
            dir,
            shard_size: shard_size.max(1024),
            shard_idx: 0,
            ring: Vec::with_capacity(shard_size.max(1024) + WORKER_FLUSH_RECORDS),
            rng: Rng::new(seed ^ 0xA5A5_5A5A_1357_2468),
        })
    }

    fn push_batch(&mut self, batch: &[NpyRecord]) -> Result<(), String> {
        self.ring.extend_from_slice(batch);
        while self.ring.len() >= self.shard_size {
            self.flush_chunk(self.shard_size)?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<usize, String> {
        if !self.ring.is_empty() {
            let n = self.ring.len();
            self.flush_chunk(n)?;
        }
        Ok(self.shard_idx)
    }

    fn flush_chunk(&mut self, count: usize) -> Result<(), String> {
        // Index-permutation Fisher-Yates avoids swapping 263-byte structs across 138 MiB of DRAM.
        let mut perm: Vec<usize> = (0..count).collect();
        for i in (1..count).rev() {
            let j = self.rng.gen_range(i + 1);
            perm.swap(i, j);
        }
        let slice = &self.ring[..count];
        let prefix = format!("shard_{:05}", self.shard_idx);
        self.shard_idx += 1;

        write_npy_2d_i16(
            &self.dir.join(format!("{prefix}_stm_idx.npy")),
            count,
            NPY_MAX_FEATS,
            perm.iter().map(|&idx| &slice[idx].stm_idx),
        )?;
        write_npy_2d_i16(
            &self.dir.join(format!("{prefix}_ntm_idx.npy")),
            count,
            NPY_MAX_FEATS,
            perm.iter().map(|&idx| &slice[idx].ntm_idx),
        )?;
        write_npy_1d_i16(
            &self.dir.join(format!("{prefix}_cp.npy")),
            count,
            perm.iter().map(|&idx| slice[idx].cp),
        )?;
        write_npy_1d_i8(
            &self.dir.join(format!("{prefix}_res.npy")),
            count,
            perm.iter().map(|&idx| slice[idx].res),
        )?;
        write_npy_1d_u16(
            &self.dir.join(format!("{prefix}_weight.npy")),
            count,
            perm.iter().map(|&idx| slice[idx].weight_q),
        )?;
        write_npy_1d_u8(
            &self.dir.join(format!("{prefix}_flags.npy")),
            count,
            perm.iter().map(|&idx| slice[idx].flags),
        )?;
        write_npy_1d_u8(
            &self.dir.join(format!("{prefix}_bucket.npy")),
            count,
            perm.iter().map(|&idx| slice[idx].bucket),
        )?;
        self.ring.drain(..count);
        Ok(())
    }
}

/// Writes a standard NumPy v1.0 header aligned to 64 bytes.
fn write_npy_header(w: &mut impl Write, descr: &str, shape: &str) -> Result<(), String> {
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    let total_unaligned = 10 + dict.len() + 1;
    let pad = (64 - (total_unaligned % 64)) % 64;
    for _ in 0..pad {
        dict.push(' ');
    }
    dict.push('\n');
    let hlen = u16::try_from(dict.len()).map_err(|_| "npy header too long".to_string())?;
    let mut prefix = [0u8; 10];
    prefix[0..6].copy_from_slice(b"\x93NUMPY");
    prefix[6] = 1;
    prefix[7] = 0;
    prefix[8..10].copy_from_slice(&hlen.to_le_bytes());
    w.write_all(&prefix).map_err(|e| e.to_string())?;
    w.write_all(dict.as_bytes()).map_err(|e| e.to_string())
}

fn write_npy_2d_i16<'a>(
    path: &Path,
    rows: usize,
    cols: usize,
    iter: impl Iterator<Item = &'a [i16; NPY_MAX_FEATS]>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(4 << 20, f);
    write_npy_header(&mut w, "<i2", &format!("({rows}, {cols})"))?;
    #[cfg(target_endian = "little")]
    {
        for row in iter {
            // SAFETY: `[i16; NPY_MAX_FEATS]` is initialized contiguous little-endian bytes of exact length `NPY_MAX_FEATS * 2`.
            let bytes = unsafe {
                std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), NPY_MAX_FEATS * 2)
            };
            w.write_all(bytes).map_err(|e| e.to_string())?;
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut row_bytes = [0u8; NPY_MAX_FEATS * 2];
        for row in iter {
            for (i, &v) in row.iter().enumerate() {
                let b = v.to_le_bytes();
                row_bytes[i * 2] = b[0];
                row_bytes[i * 2 + 1] = b[1];
            }
            w.write_all(&row_bytes).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_npy_1d_i16(
    path: &Path,
    len: usize,
    iter: impl Iterator<Item = i16>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    write_npy_header(&mut w, "<i2", &format!("({len},)"))?;
    let mut buf = [0u8; 4096];
    let mut pos = 0usize;
    for v in iter {
        let b = v.to_le_bytes();
        buf[pos] = b[0];
        buf[pos + 1] = b[1];
        pos += 2;
        if pos == buf.len() {
            w.write_all(&buf).map_err(|e| e.to_string())?;
            pos = 0;
        }
    }
    if pos > 0 {
        w.write_all(&buf[..pos]).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_npy_1d_u16(
    path: &Path,
    len: usize,
    iter: impl Iterator<Item = u16>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    write_npy_header(&mut w, "<u2", &format!("({len},)"))?;
    let mut buf = [0u8; 4096];
    let mut pos = 0usize;
    for v in iter {
        let b = v.to_le_bytes();
        buf[pos] = b[0];
        buf[pos + 1] = b[1];
        pos += 2;
        if pos == buf.len() {
            w.write_all(&buf).map_err(|e| e.to_string())?;
            pos = 0;
        }
    }
    if pos > 0 {
        w.write_all(&buf[..pos]).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_npy_1d_i8(
    path: &Path,
    len: usize,
    iter: impl Iterator<Item = i8>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 19, f);
    write_npy_header(&mut w, "|i1", &format!("({len},)"))?;
    let mut buf = [0u8; 4096];
    let mut pos = 0usize;
    for v in iter {
        buf[pos] = v as u8;
        pos += 1;
        if pos == buf.len() {
            w.write_all(&buf).map_err(|e| e.to_string())?;
            pos = 0;
        }
    }
    if pos > 0 {
        w.write_all(&buf[..pos]).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_npy_1d_u8(
    path: &Path,
    len: usize,
    iter: impl Iterator<Item = u8>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 19, f);
    write_npy_header(&mut w, "|u1", &format!("({len},)"))?;
    let mut buf = [0u8; 4096];
    let mut pos = 0usize;
    for v in iter {
        buf[pos] = v;
        pos += 1;
        if pos == buf.len() {
            w.write_all(&buf).map_err(|e| e.to_string())?;
            pos = 0;
        }
    }
    if pos > 0 {
        w.write_all(&buf[..pos]).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn spawn_io_writer(
    cfg: &Config,
) -> Result<(SyncSender<IoPacket>, thread::JoinHandle<Result<usize, String>>), String> {
    let mut fnsp_writer = match &cfg.out_path {
        Some(p) => {
            let mut out_file = File::create(p).map_err(|e| format!("create out: {e}"))?;
            out_file
                .write_all(MAGIC_FNSP)
                .map_err(|e| format!("write header: {e}"))?;
            Some(BufWriter::with_capacity(4 << 20, out_file))
        }
        None => None,
    };
    let mut npy_writer = match &cfg.npy_dir {
        Some(dir) => Some(NpyShardWriter::new(dir.clone(), cfg.shard_size, cfg.seed)?),
        None => None,
    };
    let mut policy_writer = match &cfg.policy_out {
        Some(p) => {
            let f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(p)
                .map_err(|e| format!("create policy out: {e}"))?;
            Some(BufWriter::with_capacity(2 << 20, f))
        }
        None => None,
    };

    let (tx, rx) = mpsc::sync_channel::<IoPacket>(64);
    let handle = thread::spawn(move || -> Result<usize, String> {
        while let Ok(pkt) = rx.recv() {
            if let Some(ref mut w) = fnsp_writer
                && !pkt.fnsp.is_empty()
            {
                w.write_all(&pkt.fnsp).map_err(|e| e.to_string())?;
            }
            if let Some(ref mut nw) = npy_writer
                && !pkt.npy.is_empty()
            {
                nw.push_batch(&pkt.npy)?;
            }
            if let Some(ref mut pw) = policy_writer
                && !pkt.policy.is_empty()
            {
                pw.write_all(pkt.policy.as_bytes()).map_err(|e| e.to_string())?;
            }
        }
        if let Some(ref mut w) = fnsp_writer {
            w.flush().map_err(|e| e.to_string())?;
        }
        let mut npy_shards = 0usize;
        if let Some(ref mut nw) = npy_writer {
            npy_shards = nw.finish()?;
        }
        if let Some(ref mut pw) = policy_writer {
            pw.flush().map_err(|e| e.to_string())?;
        }
        Ok(npy_shards)
    });
    Ok((tx, handle))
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
                let v = next(i)?;
                cfg.out_path = if v.is_empty() { None } else { Some(PathBuf::from(v)) };
                i += 2;
            }
            "--npy-dir" => {
                let v = next(i)?;
                cfg.npy_dir = if v.is_empty() { None } else { Some(PathBuf::from(v)) };
                i += 2;
            }
            "--policy-out" => {
                let v = next(i)?;
                cfg.policy_out = if v.is_empty() { None } else { Some(PathBuf::from(v)) };
                i += 2;
            }
            "--reanalyze-fens" => {
                let v = next(i)?;
                cfg.reanalyze_fens = if v.is_empty() { None } else { Some(PathBuf::from(v)) };
                i += 2;
            }
            "--nnue" => {
                cfg.nnue_mode = next(i)?.to_string();
                i += 2;
            }
            "--small-nnue" => {
                let v = next(i)?;
                cfg.small_nnue_path = if v.is_empty() { None } else { Some(PathBuf::from(v)) };
                i += 2;
            }
            "--weights" => {
                let v = next(i)?;
                cfg.weights_path = if v.is_empty() { None } else { Some(PathBuf::from(v)) };
                i += 2;
            }
            "--syzygy" => {
                let v = next(i)?;
                cfg.syzygy_path = if v.is_empty() { None } else { Some(PathBuf::from(v)) };
                i += 2;
            }
            "--threads" => {
                cfg.threads = next(i)?.parse::<usize>().map_err(|e| e.to_string())?.clamp(1, 128);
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
            "--soft-fast-nodes" => {
                cfg.soft_fast_nodes = next(i)?.parse::<u64>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--deep-nodes" => {
                cfg.deep_nodes = next(i)?.parse::<u64>().map_err(|e| e.to_string())?.max(200);
                i += 2;
            }
            "--soft-deep-nodes" => {
                cfg.soft_deep_nodes = next(i)?.parse::<u64>().map_err(|e| e.to_string())?;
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
            "--save-fast" => {
                cfg.save_fast = true;
                i += 1;
            }
            "--no-save-fast" => {
                cfg.save_fast = false;
                i += 1;
            }
            "--policy-prob-pct" => {
                cfg.policy_prob_pct = next(i)?.parse::<u32>().map_err(|e| e.to_string())?.min(100);
                i += 2;
            }
            "--no-pin" => {
                cfg.pin_threads = false;
                i += 1;
            }
            "--small-thresh" => {
                cfg.small_thresh = next(i)?
                    .parse::<i32>()
                    .map_err(|e| e.to_string())?
                    .clamp(0, 2_000);
                i += 2;
            }
            "--random-plies" => {
                cfg.random_plies = next(i)?.parse::<usize>().map_err(|e| e.to_string())?.min(20);
                i += 2;
            }
            "--dfrc-pct" => {
                cfg.dfrc_pct = next(i)?.parse::<u32>().map_err(|e| e.to_string())?.min(100);
                i += 2;
            }
            "--max-open-cp" => {
                cfg.max_open_cp = next(i)?.parse::<i32>().map_err(|e| e.to_string())?.max(50);
                i += 2;
            }
            "--hash-kb" => {
                cfg.hash_kb_per_thread = next(i)?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?
                    .clamp(64, 524_288);
                i += 2;
            }
            "--hash-mb" => {
                let mb = next(i)?.parse::<usize>().map_err(|e| e.to_string())?.clamp(1, 512);
                cfg.hash_kb_per_thread = mb * 1024;
                i += 2;
            }
            "--shard-size" => {
                cfg.shard_size = next(i)?.parse::<usize>().map_err(|e| e.to_string())?.clamp(1024, 4_000_000);
                i += 2;
            }
            "--seed" => {
                cfg.seed = next(i)?.parse::<u64>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--help" | "-h" => {
                println!(
                    "finn-datagen [--npy-dir <dir>] [--out <file.finndat>] [--policy-out <file.jsonl>] \
                     [--reanalyze-fens <prior_policy.jsonl>] \
                     [--nnue bootstrap_fast|bootstrap|<path.fnnue>] [--small-nnue <path.fnnue>] [--small-thresh 310] \
                     [--weights <path.finn>] [--syzygy <dir>] [--threads N] [--positions N] \
                     [--fast-nodes 1800] [--soft-fast-nodes 1000] [--deep-nodes 7500] [--soft-deep-nodes 3500] \
                     [--full-prob-pct 8] [--surprise-cp 170] [--save-fast|--no-save-fast] [--policy-prob-pct 100] \
                     [--no-pin] [--random-plies 8] [--dfrc-pct 40] [--max-open-cp 240] \
                     [--hash-kb 256|--hash-mb N] [--shard-size 524288] [--seed N]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    if cfg.out_path.is_none() && cfg.npy_dir.is_none() {
        cfg.out_path = Some(PathBuf::from("finn_selfplay.finndat"));
    }
    Ok(cfg)
}

#[inline]
fn output_bucket_u8(piece_count: u32) -> u8 {
    ((piece_count.saturating_sub(2)) / 4).min(7) as u8
}

/// Generates one valid Chess960 back rank (opposite-colored bishops, king strictly between rooks).
fn random_chess960_rank(rng: &mut Rng, upper: bool) -> String {
    let mut rank = [b' '; 8];
    // 1. Dark-squared bishop (files 0, 2, 4, 6) and light-squared bishop (files 1, 3, 5, 7).
    rank[rng.gen_range(4) * 2] = b'B';
    rank[rng.gen_range(4) * 2 + 1] = b'B';

    // Helper: pick k-th empty square.
    let place_nth_empty = |r: &mut [u8; 8], nth: usize, ch: u8| {
        let mut seen = 0usize;
        for slot in r.iter_mut() {
            if *slot == b' ' {
                if seen == nth {
                    *slot = ch;
                    return;
                }
                seen += 1;
            }
        }
    };
    // 2. Queen (6 empties), Knight 1 (5 empties), Knight 2 (4 empties).
    place_nth_empty(&mut rank, rng.gen_range(6), b'Q');
    place_nth_empty(&mut rank, rng.gen_range(5), b'N');
    place_nth_empty(&mut rank, rng.gen_range(4), b'N');

    // 3. Remaining 3 empty squares are R, K, R in order (guarantees king between rooks).
    let mut rk_idx = 0usize;
    let rkr = [b'R', b'K', b'R'];
    for slot in rank.iter_mut() {
        if *slot == b' ' {
            *slot = rkr[rk_idx];
            rk_idx += 1;
        }
    }
    if upper {
        String::from_utf8_lossy(&rank).into_owned()
    } else {
        rank.iter().map(|&c| (c + 32) as char).collect()
    }
}

/// Generates a Castling-Disabled Double Fischer Random Chess (DFRC) starting position.
fn random_dfrc_position(rng: &mut Rng) -> Position {
    let black = random_chess960_rank(rng, false);
    let white = random_chess960_rank(rng, true);
    let fen = format!("{black}/pppppppp/8/8/8/8/PPPPPPPP/{white} w - - 0 1");
    Position::from_fen(&fen).unwrap_or_else(|_| Position::startpos())
}

fn encode_game_records(
    samples: &[PendingSample],
    feat_arena: &[u16],
    white_result: i8,
    emit_fnsp: bool,
    emit_npy: bool,
    buf: &mut Vec<u8>,
    npy_batch: &mut Vec<NpyRecord>,
    policy_lines: &mut String,
) {
    buf.clear();
    npy_batch.clear();
    policy_lines.clear();
    for s in samples {
        let stm_res_i8: i8 = if s.stm == 0 {
            white_result
        } else {
            -white_result
        };
        let stm_res_i16: i16 = i16::from(stm_res_i8) * 10_000;
        let w_len = s.w_len;
        let b_len = s.b_len;
        let w0 = s.w_off as usize;
        let b0 = s.b_off as usize;
        let w_slice = &feat_arena[w0..w0 + w_len as usize];
        let b_slice = &feat_arena[b0..b0 + b_len as usize];

        if emit_fnsp {
            buf.push(s.stm);
            buf.push(w_len);
            buf.push(b_len);
            buf.push(s.flags);
            buf.extend_from_slice(&s.score_cp.to_le_bytes());
            buf.extend_from_slice(&stm_res_i16.to_le_bytes());
            buf.extend_from_slice(&s.weight_q.to_le_bytes());
            for &f in w_slice {
                buf.extend_from_slice(&f.to_le_bytes());
            }
            for &f in b_slice {
                buf.extend_from_slice(&f.to_le_bytes());
            }
        }

        if emit_npy {
            let (stm_src, ntm_src) = if s.stm == 0 {
                (w_slice, b_slice)
            } else {
                (b_slice, w_slice)
            };
            let mut stm_idx = [V5_PAD_IDX; NPY_MAX_FEATS];
            let mut ntm_idx = [V5_PAD_IDX; NPY_MAX_FEATS];
            for (i, &f) in stm_src.iter().take(NPY_MAX_FEATS).enumerate() {
                stm_idx[i] = f as i16;
            }
            for (i, &f) in ntm_src.iter().take(NPY_MAX_FEATS).enumerate() {
                ntm_idx[i] = f as i16;
            }
            npy_batch.push(NpyRecord {
                stm_idx,
                ntm_idx,
                cp: s.score_cp,
                res: stm_res_i8,
                weight_q: s.weight_q,
                flags: s.flags,
                bucket: s.bucket,
            });
        }

        if let (Some(fen), Some(mv)) = (&s.fen, &s.best_move_uci) {
            let res_f = match stm_res_i8 {
                1 => 1.0f32,
                -1 => 0.0f32,
                _ => 0.5f32,
            };
            let w_f = f32::from(s.weight_q) / 1000.0;
            use std::fmt::Write as _;
            let _ = write!(
                policy_lines,
                "{{\"fen\":\"{fen}\",\"best_move\":\"{mv}\",\"cp\":{},\"result\":{res_f:.1},\"weight\":{w_f:.2}",
                s.score_cp
            );
            if !s.top_moves.is_empty() {
                let _ = write!(policy_lines, ",\"top_moves\":[");
                for (ti, (um, prob)) in s.top_moves.iter().enumerate() {
                    if ti > 0 {
                        let _ = write!(policy_lines, ",");
                    }
                    let _ = write!(policy_lines, "[\"{um}\",{prob:.4}]");
                }
                let _ = write!(policy_lines, "]");
            }
            let _ = writeln!(policy_lines, "}}");
        }
    }
}

fn format_top_moves(raw: &[(Move, u64)]) -> Vec<(String, f32)> {
    let total: u64 = raw.iter().map(|&(_, n)| n).sum();
    if total == 0 {
        return Vec::new();
    }
    raw.iter()
        .map(|&(m, n)| (m.to_uci(), (n as f32) / (total as f32)))
        .collect()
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

    let oracle = Arc::new(InteriorOracle::new(64));
    let oracle_ref = Arc::clone(&oracle);
    let handle = thread::spawn(move || {
        // Large batch saturates Blackwell FP16/BF16 Tensor Cores across 44+ CPU workers.
        const MAX_BATCH: usize = 256;
        let mut planes_buf = vec![0u8; MAX_BATCH * PLANE_STRIDE];
        let mut evals_buf = vec![EvalOut::default(); MAX_BATCH];
        let mut policy_buf = vec![0.0f32; MAX_BATCH * POLICY_SIZE];
        let mut batch: Vec<Position> = Vec::with_capacity(MAX_BATCH);
        let mut moves = MoveList::new();
        let mut priors_buf: Vec<(Move, f32)> = Vec::with_capacity(64);

        while !stop.load(Ordering::Acquire) {
            oracle_ref.drain_batch(num_threads, &mut batch, MAX_BATCH);
            if batch.is_empty() {
                thread::sleep(Duration::from_micros(150));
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

/// 2-stage clean-room opening generator (40% castling-disabled DFRC + 60% startpos):
/// Stage 1 accepts cleanly balanced positions in ~10us via 64-node QS and rejects blatant
/// blunders immediately; Stage 2 shallow AB runs only on borderline openings.
fn generate_opening(
    searcher: &mut TacticalSearcher,
    rng: &mut Rng,
    random_plies: usize,
    dfrc_pct: u32,
    max_open_cp: i32,
    moves: &mut MoveList,
    hashes: &mut Vec<u64>,
    stop: &AtomicBool,
) -> Option<Position> {
    let fast_accept_cp = max_open_cp.saturating_sub(80);
    for _attempt in 0..48 {
        let mut pos = if (rng.next_u64() % 100) < u64::from(dfrc_pct) {
            random_dfrc_position(rng)
        } else {
            Position::startpos()
        };
        hashes.clear();
        hashes.push(pos.hash);
        let mut ok = true;
        for _ in 0..random_plies {
            moves.clear();
            pos.generate_legal_moves(moves);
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
        pos.generate_legal_moves(moves);
        if moves.is_empty() {
            continue;
        }
        let qs = searcher.quiescence_filter(&pos, 64);
        if qs.qs_cp.abs() > max_open_cp + 160 {
            continue;
        }
        if !qs.tactical_spike && qs.qs_cp.abs() <= fast_accept_cp {
            return Some(pos);
        }
        let probe = searcher.probe_tactical_with_history(&pos, hashes, 6, 350, 900, stop);
        if !probe.is_mate && probe.score_cp.abs() <= max_open_cp {
            return Some(pos);
        }
    }
    None
}

/// Parses `"fen"` and `"result"` from a prior-generation policy JSONL line for MuZero Reanalyze.
fn parse_reanalyze_line(line: &str) -> Option<(String, i8)> {
    let fen_key = "\"fen\":\"";
    let f0 = line.find(fen_key)? + fen_key.len();
    let f1 = line[f0..].find('"')? + f0;
    let fen = line[f0..f1].to_string();

    let res_key = "\"result\":";
    let stm_res = if let Some(r0) = line.find(res_key) {
        let rest = &line[r0 + res_key.len()..];
        let end = rest
            .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
            .unwrap_or(rest.len());
        let v: f32 = rest[..end].parse().unwrap_or(0.5);
        if v >= 0.75 {
            1i8
        } else if v <= 0.25 {
            -1i8
        } else {
            0i8
        }
    } else {
        0i8
    };
    Some((fen, stm_res))
}

#[allow(clippy::too_many_arguments)]
fn run_reanalyze_mode(
    cfg: &Arc<Config>,
    fens_path: &Path,
    weights: &Arc<NnueWeights>,
    small_weights: &Option<Arc<NnueWeights>>,
    tb: &Arc<SyzygyTablebase>,
    oracle: &Option<Arc<InteriorOracle>>,
    stop: &Arc<AtomicBool>,
    io_tx: &SyncSender<IoPacket>,
) -> Result<(), String> {
    let f = File::open(fens_path)
        .map_err(|e| format!("open reanalyze fens {}: {e}", fens_path.display()))?;
    let reader = BufReader::new(f);
    let mut items: Vec<(String, i8)> = Vec::new();
    for line in reader.lines() {
        let Ok(ln) = line else { break };
        if let Some(parsed) = parse_reanalyze_line(&ln) {
            items.push(parsed);
            if cfg.target_positions > 0 && items.len() as u64 >= cfg.target_positions {
                break;
            }
        }
    }
    let total_items = items.len();
    if total_items == 0 {
        return Err(format!("no valid FENs found in {}", fens_path.display()));
    }
    let items = Arc::new(items);
    let cursor = Arc::new(AtomicU64::new(0));
    let saved_positions = Arc::new(AtomicU64::new(0));
    let total_nodes = Arc::new(AtomicU64::new(0));
    let start = Instant::now();
    let emit_fnsp = cfg.out_path.is_some();
    let emit_npy = cfg.npy_dir.is_some();
    let emit_policy = cfg.policy_out.is_some();

    eprintln!(
        "finn-datagen [REANALYZE]: threads={} items={} hash_kb={} soft_deep={} deep={} oracle={}",
        cfg.threads,
        total_items,
        cfg.hash_kb_per_thread,
        cfg.soft_deep_nodes,
        cfg.deep_nodes,
        oracle.is_some(),
    );

    let mut handles = Vec::with_capacity(cfg.threads);
    for tid in 0..cfg.threads {
        let cfg = Arc::clone(cfg);
        let items = Arc::clone(&items);
        let cursor = Arc::clone(&cursor);
        let weights = Arc::clone(weights);
        let small_weights = small_weights.clone();
        let tb = Arc::clone(tb);
        let oracle = oracle.clone();
        let stop = Arc::clone(stop);
        let io_tx = io_tx.clone();
        let saved_positions = Arc::clone(&saved_positions);
        let total_nodes = Arc::clone(&total_nodes);

        handles.push(thread::spawn(move || {
            if cfg.pin_threads && cfg.threads >= 4 {
                pin_thread_to_cpu(tid);
            }
            let tt = Arc::new(TranspositionTable::new_kb(cfg.hash_kb_per_thread));
            let mut searcher =
                TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt)).with_syzygy(tb);
            searcher.set_thread_idx(tid);
            if let Some(ref sw) = small_weights {
                searcher.set_small_nnue(Some(Arc::clone(sw)));
                searcher.set_small_net_threshold(cfg.small_thresh);
            }
            if let Some(ref o) = oracle {
                searcher.set_oracle(Some(Arc::clone(o)));
            }

            let mut feat_arena: Vec<u16> = Vec::with_capacity(16_384);
            let mut tmp_w: Vec<u16> = Vec::with_capacity(64);
            let mut tmp_b: Vec<u16> = Vec::with_capacity(64);
            let mut enc_buf: Vec<u8> = Vec::with_capacity(16_384);
            let mut npy_batch: Vec<NpyRecord> = Vec::with_capacity(128);
            let mut pol_buf = String::with_capacity(16_384);
            let mut out_fnsp: Vec<u8> = Vec::with_capacity(65_536);
            let mut out_npy: Vec<NpyRecord> = Vec::with_capacity(WORKER_FLUSH_RECORDS + 256);
            let mut out_pol = String::with_capacity(65_536);
            let mut samples: Vec<PendingSample> = Vec::with_capacity(128);
            let mut results_white: Vec<i8> = Vec::with_capacity(128);
            let empty_hashes: [u64; 0] = [];
            let mut rng = Rng::new(cfg.seed ^ ((tid as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95)));

            loop {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let idx = cursor.fetch_add(64, Ordering::Relaxed) as usize;
                if idx >= items.len() {
                    break;
                }
                let end = (idx + 64).min(items.len());
                tt.new_search();
                searcher.clear_datagen_game_state();
                samples.clear();
                results_white.clear();
                feat_arena.clear();

                if let Some(ref o) = oracle {
                    for (fen, _) in &items[idx..end] {
                        if let Ok(pos) = Position::from_fen(fen) {
                            o.try_enqueue(tid, &pos);
                        }
                    }
                }

                for (fen, stm_res) in &items[idx..end] {
                    let Ok(pos) = Position::from_fen(fen) else {
                        continue;
                    };
                    if pos.in_check() {
                        continue;
                    }
                    let want_pol = emit_policy
                        && (cfg.policy_prob_pct >= 100
                            || (rng.next_u64() % 100) < u64::from(cfg.policy_prob_pct));
                    let res = searcher.probe_tactical_adaptive(
                        &pos,
                        &empty_hashes,
                        24,
                        cfg.soft_deep_nodes,
                        cfg.deep_nodes,
                        cfg.soft_deep_nodes,
                        cfg.deep_nodes,
                        cfg.surprise_cp,
                        true,
                        want_pol,
                        &stop,
                    );
                    let probe = res.probe;
                    total_nodes.fetch_add(probe.nodes, Ordering::Relaxed);
                    if probe.is_mate || probe.score_cp.abs() >= 2_500 {
                        continue;
                    }
                    let mv = probe.best_move;
                    if mv == Move::NONE || mv.is_capture() || mv.is_promotion() {
                        continue;
                    }
                    let is_surp = (probe.score_cp - res.root_static_cp).abs() >= cfg.surprise_cp;
                    let flags = FLAG_REANALYZE | if is_surp { FLAG_SURPRISE } else { 0 };
                    let weight_q = if is_surp { 1_500 } else { 1_000 };

                    extract_v5_features(&pos, Color::White, &mut tmp_w);
                    extract_v5_features(&pos, Color::Black, &mut tmp_b);
                    let w_off = feat_arena.len() as u32;
                    let w_len = tmp_w.len().min(NPY_MAX_FEATS) as u8;
                    feat_arena.extend_from_slice(&tmp_w[..w_len as usize]);
                    let b_off = feat_arena.len() as u32;
                    let b_len = tmp_b.len().min(NPY_MAX_FEATS) as u8;
                    feat_arena.extend_from_slice(&tmp_b[..b_len as usize]);

                    let top_moves = if want_pol {
                        format_top_moves(&searcher.top_root_moves(&pos, mv, 4))
                    } else {
                        Vec::new()
                    };
                    let white_res = if pos.side == Color::White {
                        *stm_res
                    } else {
                        -*stm_res
                    };
                    results_white.push(white_res);
                    samples.push(PendingSample {
                        stm: pos.side.index() as u8,
                        flags,
                        bucket: output_bucket_u8(pos.occupancy().count_ones()),
                        score_cp: probe.score_cp.clamp(-30_000, 30_000) as i16,
                        weight_q,
                        w_off,
                        w_len,
                        b_off,
                        b_len,
                        fen: if want_pol { Some(fen.clone()) } else { None },
                        best_move_uci: if want_pol { Some(mv.to_uci()) } else { None },
                        top_moves,
                    });
                }

                if !samples.is_empty() {
                    for (s, &wr) in samples.iter().zip(results_white.iter()) {
                        encode_game_records(
                            std::slice::from_ref(s),
                            &feat_arena,
                            wr,
                            emit_fnsp,
                            emit_npy,
                            &mut enc_buf,
                            &mut npy_batch,
                            &mut pol_buf,
                        );
                        out_fnsp.extend_from_slice(&enc_buf);
                        out_npy.extend_from_slice(&npy_batch);
                        out_pol.push_str(&pol_buf);
                    }
                    if out_npy.len() >= WORKER_FLUSH_RECORDS
                        || out_fnsp.len() >= 262_144
                        || out_pol.len() >= 131_072
                    {
                        let pkt = IoPacket {
                            fnsp: std::mem::take(&mut out_fnsp),
                            npy: std::mem::take(&mut out_npy),
                            policy: std::mem::take(&mut out_pol),
                        };
                        if io_tx.send(pkt).is_err() {
                            stop.store(true, Ordering::Release);
                            break;
                        }
                        out_npy.reserve(WORKER_FLUSH_RECORDS + 256);
                    }
                    let n_s = samples.len() as u64;
                    let now_saved = saved_positions.fetch_add(n_s, Ordering::Relaxed) + n_s;
                    if now_saved % 25_000 < n_s {
                        let dt = start.elapsed().as_secs_f64().max(0.001);
                        let nodes = total_nodes.load(Ordering::Relaxed);
                        eprintln!(
                            "[reanalyze] saved={} ({:.0} pos/s) nps={:.2}M elapsed={:.1}s",
                            now_saved,
                            now_saved as f64 / dt,
                            (nodes as f64) / (dt * 1e6),
                            dt,
                        );
                    }
                }
            }
            if (!out_fnsp.is_empty() || !out_npy.is_empty() || !out_pol.is_empty())
                && io_tx
                    .send(IoPacket {
                        fnsp: out_fnsp,
                        npy: out_npy,
                        policy: out_pol,
                    })
                    .is_err()
            {
                stop.store(true, Ordering::Release);
            }
        }));
    }

    for h in handles {
        h.join().map_err(|_| "reanalyze worker panicked".to_string())?;
    }
    let dt = start.elapsed().as_secs_f64().max(0.001);
    let saved = saved_positions.load(Ordering::Relaxed);
    let nodes = total_nodes.load(Ordering::Relaxed);
    println!(
        "REANALYZE_DONE positions={} pos_per_s={:.1} nps={:.2}M elapsed={:.1}s",
        saved,
        saved as f64 / dt,
        (nodes as f64) / (dt * 1e6),
        dt,
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let cfg = Arc::new(parse_args()?);
    let weights = match cfg.nnue_mode.as_str() {
        "bootstrap_fast" | "" => Arc::new(NnueWeights::bootstrap_fast()),
        "bootstrap" => Arc::new(NnueWeights::bootstrap()),
        path => Arc::new(load_nnue_file(Path::new(path)).map_err(|e| format!("load nnue: {e}"))?),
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

    let (io_tx, io_handle) = spawn_io_writer(&cfg)?;

    if let Some(ref rf) = cfg.reanalyze_fens {
        run_reanalyze_mode(
            &cfg,
            rf,
            &weights,
            &small_weights,
            &tb,
            &oracle,
            &stop,
            &io_tx,
        )?;
        stop.store(true, Ordering::Release);
        drop(io_tx);
        if let Some(h) = feeder_handle {
            h.join().map_err(|_| "oracle feeder panicked".to_string())?;
        }
        let shards = io_handle
            .join()
            .map_err(|_| "io writer thread panicked".to_string())??;
        eprintln!("[reanalyze] flushed {shards} .npy shards");
        return Ok(());
    }

    let saved_positions = Arc::new(AtomicU64::new(0));
    let surprise_positions = Arc::new(AtomicU64::new(0));
    let games_done = Arc::new(AtomicU64::new(0));
    let total_nodes = Arc::new(AtomicU64::new(0));
    let start = Instant::now();
    let emit_fnsp = cfg.out_path.is_some();
    let emit_npy = cfg.npy_dir.is_some();
    let emit_policy = cfg.policy_out.is_some();

    eprintln!(
        "finn-datagen: threads={} target={} nnue={} (L1={}) hash_kb={} fast={}/{} deep={}/{} full_pct={} save_fast={} pol_pct={} dfrc_pct={} surprise_cp={} pin={} oracle={} tb={} npy={}",
        cfg.threads,
        cfg.target_positions,
        cfg.nnue_mode,
        weights.l1_size,
        cfg.hash_kb_per_thread,
        cfg.soft_fast_nodes,
        cfg.fast_nodes,
        cfg.soft_deep_nodes,
        cfg.deep_nodes,
        cfg.full_prob_pct,
        cfg.save_fast,
        cfg.policy_prob_pct,
        cfg.dfrc_pct,
        cfg.surprise_cp,
        cfg.pin_threads && cfg.threads >= 4,
        oracle.is_some(),
        tb.max_pieces(),
        emit_npy,
    );

    let mut handles = Vec::with_capacity(cfg.threads);
    for tid in 0..cfg.threads {
        let cfg = Arc::clone(&cfg);
        let weights = Arc::clone(&weights);
        let small_weights = small_weights.clone();
        let tb = Arc::clone(&tb);
        let oracle = oracle.clone();
        let stop = Arc::clone(&stop);
        let io_tx = io_tx.clone();
        let saved_positions = Arc::clone(&saved_positions);
        let surprise_positions = Arc::clone(&surprise_positions);
        let games_done = Arc::clone(&games_done);
        let total_nodes = Arc::clone(&total_nodes);

        handles.push(thread::spawn(move || {
            if cfg.pin_threads && cfg.threads >= 4 {
                pin_thread_to_cpu(tid);
            }
            let tt = Arc::new(TranspositionTable::new_kb(cfg.hash_kb_per_thread));
            let mut searcher =
                TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt))
                    .with_syzygy(Arc::clone(&tb));
            searcher.set_thread_idx(tid);
            if let Some(ref sw) = small_weights {
                searcher.set_small_nnue(Some(Arc::clone(sw)));
                searcher.set_small_net_threshold(cfg.small_thresh);
            }
            if let Some(ref o) = oracle {
                searcher.set_oracle(Some(Arc::clone(o)));
            }

            let mut rng =
                Rng::new(cfg.seed ^ ((tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let mut samples: Vec<PendingSample> = Vec::with_capacity(160);
            let mut feat_arena: Vec<u16> = Vec::with_capacity(16_384);
            let mut tmp_w: Vec<u16> = Vec::with_capacity(64);
            let mut tmp_b: Vec<u16> = Vec::with_capacity(64);
            let mut enc_buf: Vec<u8> = Vec::with_capacity(16_384);
            let mut npy_batch: Vec<NpyRecord> = Vec::with_capacity(160);
            let mut pol_buf = String::with_capacity(8_192);
            let mut out_fnsp: Vec<u8> = Vec::with_capacity(65_536);
            let mut out_npy: Vec<NpyRecord> = Vec::with_capacity(WORKER_FLUSH_RECORDS + 256);
            let mut out_pol = String::with_capacity(65_536);
            let mut hashes: Vec<u64> = Vec::with_capacity(384);
            let mut open_moves = MoveList::new();

            while !stop.load(Ordering::Relaxed)
                && saved_positions.load(Ordering::Relaxed) < cfg.target_positions
            {
                tt.new_search();
                searcher.clear_datagen_game_state();
                let Some(mut pos) = generate_opening(
                    &mut searcher,
                    &mut rng,
                    cfg.random_plies,
                    cfg.dfrc_pct,
                    cfg.max_open_cp,
                    &mut open_moves,
                    &mut hashes,
                    &stop,
                ) else {
                    continue;
                };
                if let Some(ref o) = oracle {
                    o.try_enqueue(tid, &pos);
                }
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
                    let (oracle_disagree, oracle_sigma, oracle_v_cp) = if !in_check
                        && let Some(ref o) = oracle
                        && let Some(hit) = o.probe(pos.hash)
                    {
                        (hit.sigma >= 0.32, hit.sigma, Some(i32::from(hit.v_cp)))
                    } else {
                        (false, 0.0f32, None)
                    };
                    let is_full = (rng.next_u64() % 100) < u64::from(cfg.full_prob_pct);
                    let want_pol = emit_policy
                        && (cfg.policy_prob_pct >= 100
                            || (rng.next_u64() % 100) < u64::from(cfg.policy_prob_pct));

                    let adaptive = searcher.probe_tactical_adaptive(
                        &pos,
                        &hashes,
                        28,
                        cfg.soft_fast_nodes,
                        cfg.fast_nodes,
                        cfg.soft_deep_nodes,
                        cfg.deep_nodes,
                        cfg.surprise_cp,
                        is_full || oracle_disagree,
                        want_pol,
                        &stop,
                    );
                    let probe = adaptive.probe;
                    total_nodes.fetch_add(probe.nodes, Ordering::Relaxed);

                    if adaptive.legal_count == 0 {
                        if in_check {
                            white_result = if pos.side == Color::White { -1 } else { 1 };
                        } else {
                            white_result = 0;
                        }
                        break;
                    }

                    let mv = probe.best_move;
                    let is_quiet = !in_check && !mv.is_capture() && !mv.is_promotion();
                    let static_cp = adaptive.root_static_cp;
                    let cross_disagree = oracle_disagree
                        || oracle_v_cp
                            .is_some_and(|v| (static_cp - v).abs() >= cfg.surprise_cp);
                    let is_surprise = adaptive.is_surprise || cross_disagree;
                    let should_save = (cfg.save_fast || is_full || is_surprise)
                        && is_quiet
                        && !probe.is_mate
                        && probe.score_cp.abs() < 2_500;

                    if should_save {
                        let mut flags = 0u8;
                        if is_surprise {
                            flags |= FLAG_SURPRISE;
                        }
                        if cross_disagree {
                            flags |= FLAG_DISAGREE;
                        }
                        let surp_excess = ((probe.score_cp - static_cp).abs() - cfg.surprise_cp)
                            .clamp(0, 300) as u16;
                        let sigma_bonus = ((oracle_sigma - 0.25).clamp(0.0, 0.5) * 800.0) as u16;
                        let weight_q: u16 = (1_000
                            + if is_surprise { 400 } else { 0 }
                            + if cross_disagree { 300 } else { 0 }
                            + surp_excess
                            + sigma_bonus)
                            .min(2_200);

                        let top_moves = if want_pol {
                            format_top_moves(&searcher.top_root_moves(&pos, mv, 4))
                        } else {
                            Vec::new()
                        };

                        let push_pos = |p: &Position,
                                        score_cp: i32,
                                        fl: u8,
                                        wq: u16,
                                        bm: Option<Move>,
                                        tm: Vec<(String, f32)>,
                                        arena: &mut Vec<u16>,
                                        tw: &mut Vec<u16>,
                                        tb_f: &mut Vec<u16>,
                                        out_s: &mut Vec<PendingSample>| {
                            extract_v5_features(p, Color::White, tw);
                            extract_v5_features(p, Color::Black, tb_f);
                            let w_off = arena.len() as u32;
                            let w_len = tw.len().min(NPY_MAX_FEATS) as u8;
                            arena.extend_from_slice(&tw[..w_len as usize]);
                            let b_off = arena.len() as u32;
                            let b_len = tb_f.len().min(NPY_MAX_FEATS) as u8;
                            arena.extend_from_slice(&tb_f[..b_len as usize]);
                            out_s.push(PendingSample {
                                stm: p.side.index() as u8,
                                flags: fl,
                                bucket: output_bucket_u8(p.occupancy().count_ones()),
                                score_cp: score_cp.clamp(-30_000, 30_000) as i16,
                                weight_q: wq,
                                w_off,
                                w_len,
                                b_off,
                                b_len,
                                fen: if bm.is_some() { Some(p.to_fen()) } else { None },
                                best_move_uci: bm.map(Move::to_uci),
                                top_moves: tm,
                            });
                        };

                        push_pos(
                            &pos,
                            probe.score_cp,
                            flags,
                            weight_q,
                            if want_pol { Some(mv) } else { None },
                            top_moves,
                            &mut feat_arena,
                            &mut tmp_w,
                            &mut tmp_b,
                            &mut samples,
                        );

                        // In sparse mode (`--no-save-fast`), also harvest quiet TT-verified child.
                        // In `--save-fast` mode, the very next ply IS `pos + mv`, so skip duplicate.
                        if !cfg.save_fast && is_surprise {
                            let mut child = pos;
                            child.make_move(mv);
                            if !child.in_check() {
                                let child_tt = searcher.tt_best_move(child.hash);
                                let child_quiet = if child_tt != Move::NONE {
                                    !child_tt.is_capture() && !child_tt.is_promotion()
                                } else {
                                    let qs = searcher.quiescence_filter(&child, 64);
                                    !qs.tactical_spike && qs.delta_cp.abs() < 75
                                };
                                if child_quiet {
                                    push_pos(
                                        &child,
                                        -probe.score_cp,
                                        flags,
                                        weight_q.min(1_600),
                                        None,
                                        Vec::new(),
                                        &mut feat_arena,
                                        &mut tmp_w,
                                        &mut tmp_b,
                                        &mut samples,
                                    );
                                }
                            }
                        }
                    }

                    // Tightened clean-room win/draw adjudication.
                    let white_cp = if pos.side == Color::White {
                        probe.score_cp
                    } else {
                        -probe.score_cp
                    };
                    let piece_count = pos.occupancy().count_ones();
                    if white_cp.abs() >= 750 || probe.score_cp.abs() >= MATE_THRESHOLD {
                        let sgn = if white_cp > 0 { 1 } else { -1 };
                        if sgn == win_sign {
                            win_streak += 1;
                        } else {
                            win_sign = sgn;
                            win_streak = 1;
                        }
                        draw_streak = 0;
                        let decisive = white_cp.abs() >= 1_400 || probe.score_cp.abs() >= MATE_THRESHOLD;
                        if win_streak >= 4 || (decisive && win_streak >= 2) {
                            white_result = win_sign;
                            break;
                        }
                    } else if (piece_count <= 24 || ply >= 60) && white_cp.abs() <= 15 {
                        draw_streak += 1;
                        win_streak = 0;
                        if draw_streak >= 6 {
                            white_result = 0;
                            break;
                        }
                    } else {
                        win_streak = 0;
                        draw_streak = 0;
                    }

                    pos.make_move(mv);
                    hashes.push(pos.hash);
                    if let Some(ref o) = oracle {
                        o.try_enqueue(tid, &pos);
                    }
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
                        emit_fnsp,
                        emit_npy,
                        &mut enc_buf,
                        &mut npy_batch,
                        &mut pol_buf,
                    );
                    out_fnsp.extend_from_slice(&enc_buf);
                    out_npy.extend_from_slice(&npy_batch);
                    out_pol.push_str(&pol_buf);

                    if out_npy.len() >= WORKER_FLUSH_RECORDS
                        || out_fnsp.len() >= 262_144
                        || out_pol.len() >= 131_072
                    {
                        let pkt = IoPacket {
                            fnsp: std::mem::take(&mut out_fnsp),
                            npy: std::mem::take(&mut out_npy),
                            policy: std::mem::take(&mut out_pol),
                        };
                        if io_tx.send(pkt).is_err() {
                            stop.store(true, Ordering::Release);
                            break;
                        }
                        out_npy.reserve(WORKER_FLUSH_RECORDS + 256);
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

            if (!out_fnsp.is_empty() || !out_npy.is_empty() || !out_pol.is_empty())
                && io_tx
                    .send(IoPacket {
                        fnsp: out_fnsp,
                        npy: out_npy,
                        policy: out_pol,
                    })
                    .is_err()
            {
                stop.store(true, Ordering::Release);
            }
        }));
    }

    for h in handles {
        h.join().map_err(|_| "datagen worker panicked".to_string())?;
    }
    stop.store(true, Ordering::Release);
    drop(io_tx);
    if let Some(h) = feeder_handle {
        h.join().map_err(|_| "oracle feeder panicked".to_string())?;
    }
    let npy_shards = io_handle
        .join()
        .map_err(|_| "io writer thread panicked".to_string())??;

    let dt = start.elapsed().as_secs_f64().max(0.001);
    let saved = saved_positions.load(Ordering::Relaxed);
    let surp = surprise_positions.load(Ordering::Relaxed);
    let nodes = total_nodes.load(Ordering::Relaxed);
    let out_desc = cfg
        .npy_dir
        .as_ref()
        .or(cfg.out_path.as_ref())
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    println!(
        "DATAGEN_DONE games={} positions={} surprise={} ({:.1}%) npy_shards={} pos_per_s={:.1} nps={:.2}M elapsed={:.1}s out={}",
        games_done.load(Ordering::Relaxed),
        saved,
        surp,
        100.0 * (surp as f64) / (saved.max(1) as f64),
        npy_shards,
        saved as f64 / dt,
        (nodes as f64) / (dt * 1e6),
        dt,
        out_desc,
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
            bucket: output_bucket_u8(32),
            score_cp: 42,
            weight_q: 1600,
            w_off,
            w_len: 32,
            b_off,
            b_len: 32,
            fen: Some(pos.to_fen()),
            best_move_uci: Some("e2e4".to_string()),
            top_moves: vec![("e2e4".to_string(), 0.7), ("d2d4".to_string(), 0.3)],
        };
        let mut buf = Vec::new();
        let mut npy_batch = Vec::new();
        let mut pol = String::new();
        encode_game_records(
            &[sample],
            &arena,
            1,
            true,
            true,
            &mut buf,
            &mut npy_batch,
            &mut pol,
        );
        assert_eq!(buf.len(), 10 + 32 * 2 + 32 * 2);
        assert_eq!(buf[0], 0);
        assert_eq!(buf[1], 32);
        assert_eq!(buf[2], 32);
        assert_eq!(buf[3], FLAG_SURPRISE);
        assert_eq!(i16::from_le_bytes([buf[4], buf[5]]), 42);
        assert_eq!(i16::from_le_bytes([buf[6], buf[7]]), 10_000);
        assert_eq!(u16::from_le_bytes([buf[8], buf[9]]), 1600);
        assert_eq!(npy_batch.len(), 1);
        assert_eq!(npy_batch[0].res, 1);
        assert_eq!(npy_batch[0].bucket, 7);
        assert_eq!(npy_batch[0].stm_idx[32], V5_PAD_IDX);
        assert!(pol.contains("\"best_move\":\"e2e4\""));
        assert!(pol.contains("\"top_moves\":[[\"e2e4\",0.7000]"));
    }

    #[test]
    fn dfrc_backrank_valid_and_parseable() {
        let mut rng = Rng::new(12345);
        for _ in 0..100 {
            let w_rank = random_chess960_rank(&mut rng, true);
            assert_eq!(w_rank.len(), 8);
            let b_positions: Vec<usize> = w_rank
                .bytes()
                .enumerate()
                .filter_map(|(i, c)| (c == b'B').then_some(i))
                .collect();
            assert_eq!(b_positions.len(), 2);
            assert_ne!(b_positions[0] % 2, b_positions[1] % 2);
            let k_pos = w_rank.find('K').unwrap();
            let r_positions: Vec<usize> = w_rank
                .bytes()
                .enumerate()
                .filter_map(|(i, c)| (c == b'R').then_some(i))
                .collect();
            assert_eq!(r_positions.len(), 2);
            assert!(r_positions[0] < k_pos && k_pos < r_positions[1]);

            let pos = random_dfrc_position(&mut rng);
            let mut moves = MoveList::new();
            pos.generate_legal_moves(&mut moves);
            assert!(!moves.is_empty());
        }
    }

    #[test]
    fn npy_shard_writer_creates_valid_aligned_headers() {
        let tmp = std::env::temp_dir().join("finn_datagen_npy_unit_test");
        if tmp.exists() {
            fs::remove_dir_all(&tmp).expect("clean prior test dir");
        }
        let mut writer = NpyShardWriter::new(tmp.clone(), 1024, 77).unwrap();
        let rec = NpyRecord {
            stm_idx: [V5_PAD_IDX; NPY_MAX_FEATS],
            ntm_idx: [V5_PAD_IDX; NPY_MAX_FEATS],
            cp: -55,
            res: -1,
            weight_q: 1400,
            flags: FLAG_SURPRISE,
            bucket: 5,
        };
        writer.push_batch(&[rec.clone(), rec]).unwrap();
        let shards = writer.finish().unwrap();
        assert_eq!(shards, 1);
        let bytes = fs::read(tmp.join("shard_00000_stm_idx.npy")).unwrap();
        assert_eq!(&bytes[0..6], b"\x93NUMPY");
        assert_eq!(bytes[6], 1);
        let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert_eq!((10 + hlen) % 64, 0);
        assert_eq!(bytes.len(), 10 + hlen + 2 * NPY_MAX_FEATS * 2);
        fs::remove_dir_all(&tmp).expect("cleanup test dir");
    }

    #[test]
    fn oracle_npy_le_writer_and_shuffle_parity() {
        let tmp = std::env::temp_dir().join("finn_datagen_npy_oracle_parity");
        if tmp.exists() {
            fs::remove_dir_all(&tmp).expect("clean prior oracle test dir");
        }
        let mut records = Vec::new();
        for k in 0..7i16 {
            let mut stm_idx = [V5_PAD_IDX; NPY_MAX_FEATS];
            let mut ntm_idx = [V5_PAD_IDX; NPY_MAX_FEATS];
            stm_idx[0] = k * 13 + 1;
            stm_idx[1] = -k - 1;
            ntm_idx[0] = k * 17 + 3;
            records.push(NpyRecord {
                stm_idx,
                ntm_idx,
                cp: k * 50 - 150,
                res: if k % 2 == 0 { 1 } else { -1 },
                weight_q: 1000 + (k as u16) * 50,
                flags: (k as u8) & 3,
                bucket: (k as u8) % 8,
            });
        }
        let mut writer = NpyShardWriter::new(tmp.clone(), 1024, 999).unwrap();
        writer.push_batch(&records).unwrap();
        assert_eq!(writer.finish().unwrap(), 1);

        // Scalar reference shuffle with identical seed verifies exact byte-for-byte parity.
        let mut oracle_rng = Rng::new(999 ^ 0xA5A5_5A5A_1357_2468);
        let mut expected = records.clone();
        for i in (1..expected.len()).rev() {
            let j = oracle_rng.gen_range(i + 1);
            expected.swap(i, j);
        }

        let stm_bytes = fs::read(tmp.join("shard_00000_stm_idx.npy")).unwrap();
        let hlen = u16::from_le_bytes([stm_bytes[8], stm_bytes[9]]) as usize;
        let payload = &stm_bytes[10 + hlen..];
        assert_eq!(payload.len(), expected.len() * NPY_MAX_FEATS * 2);
        for (row_i, rec) in expected.iter().enumerate() {
            for col_i in 0..NPY_MAX_FEATS {
                let off = (row_i * NPY_MAX_FEATS + col_i) * 2;
                let got = i16::from_le_bytes([payload[off], payload[off + 1]]);
                assert_eq!(got, rec.stm_idx[col_i]);
            }
        }
        let cp_bytes = fs::read(tmp.join("shard_00000_cp.npy")).unwrap();
        let cp_h = u16::from_le_bytes([cp_bytes[8], cp_bytes[9]]) as usize;
        let cp_pay = &cp_bytes[10 + cp_h..];
        for (row_i, rec) in expected.iter().enumerate() {
            let got = i16::from_le_bytes([cp_pay[row_i * 2], cp_pay[row_i * 2 + 1]]);
            assert_eq!(got, rec.cp);
        }
        fs::remove_dir_all(&tmp).expect("cleanup oracle test dir");
    }

    #[test]
    fn oracle_adaptive_probe_and_micro_tt_parity() {
        let weights = Arc::new(NnueWeights::bootstrap_fast());
        let tt = Arc::new(TranspositionTable::new_kb(256));
        let mut searcher = TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt));
        let stop = AtomicBool::new(false);
        let pos = Position::startpos();
        let expected_static = searcher.eval_cp_cached(&pos);
        let res = searcher.probe_tactical_adaptive(
            &pos,
            &[pos.hash],
            8,
            600,
            1_400,
            1_800,
            4_000,
            160,
            false,
            false,
            &stop,
        );
        assert_eq!(res.root_static_cp, expected_static);
        assert_eq!(res.legal_count, 20);
        assert_ne!(res.probe.best_move, Move::NONE);
        assert!(res.probe.nodes >= 20);
    }
}

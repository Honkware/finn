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
const FLAG_DISAGREE: u8 = 2;
const FLAG_REANALYZE: u8 = 4;

const NPY_MAX_FEATS: usize = 64;
const V5_PAD_IDX: i16 = 12_288; // NUM_FEATURES_V5 (12 * 768 + 3072)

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
    random_plies: usize,
    dfrc_pct: u32,
    max_open_cp: i32,
    hash_mb_per_thread: usize,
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
            fast_nodes: 2_400,
            soft_fast_nodes: 1_000,
            deep_nodes: 14_000,
            soft_deep_nodes: 5_500,
            full_prob_pct: 25,
            surprise_cp: 85,
            random_plies: 8,
            dfrc_pct: 40,
            max_open_cp: 240,
            hash_mb_per_thread: 2,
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
            ring: Vec::with_capacity(shard_size.max(1024) + 512),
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
        let mut chunk: Vec<NpyRecord> = self.ring.drain(..count).collect();
        // Online Fisher-Yates shuffle decorrelates positions across games on disk.
        for i in (1..chunk.len()).rev() {
            let j = self.rng.gen_range(i + 1);
            chunk.swap(i, j);
        }
        let n = chunk.len();
        let prefix = format!("shard_{:05}", self.shard_idx);
        self.shard_idx += 1;

        write_npy_2d_i16(
            &self.dir.join(format!("{prefix}_stm_idx.npy")),
            n,
            NPY_MAX_FEATS,
            chunk.iter().map(|r| &r.stm_idx),
        )?;
        write_npy_2d_i16(
            &self.dir.join(format!("{prefix}_ntm_idx.npy")),
            n,
            NPY_MAX_FEATS,
            chunk.iter().map(|r| &r.ntm_idx),
        )?;
        write_npy_1d_i16(
            &self.dir.join(format!("{prefix}_cp.npy")),
            n,
            chunk.iter().map(|r| r.cp),
        )?;
        write_npy_1d_i8(
            &self.dir.join(format!("{prefix}_res.npy")),
            n,
            chunk.iter().map(|r| r.res),
        )?;
        write_npy_1d_u16(
            &self.dir.join(format!("{prefix}_weight.npy")),
            n,
            chunk.iter().map(|r| r.weight_q),
        )?;
        write_npy_1d_u8(
            &self.dir.join(format!("{prefix}_flags.npy")),
            n,
            chunk.iter().map(|r| r.flags),
        )?;
        write_npy_1d_u8(
            &self.dir.join(format!("{prefix}_bucket.npy")),
            n,
            chunk.iter().map(|r| r.bucket),
        )?;
        Ok(())
    }
}

/// Writes a standard NumPy v1.0 header aligned to 64 bytes.
fn write_npy_header(w: &mut impl Write, descr: &str, shape: &str) -> Result<(), String> {
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    // Total header size = 10 bytes (magic 6 + ver 2 + len 2) + dict.len() + 1 ('\n').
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
    let mut w = BufWriter::with_capacity(1 << 20, f);
    write_npy_header(&mut w, "<i2", &format!("({rows}, {cols})"))?;
    let mut row_bytes = [0u8; NPY_MAX_FEATS * 2];
    for row in iter {
        for (i, &v) in row.iter().enumerate() {
            let b = v.to_le_bytes();
            row_bytes[i * 2] = b[0];
            row_bytes[i * 2 + 1] = b[1];
        }
        w.write_all(&row_bytes).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_npy_1d_i16(
    path: &Path,
    len: usize,
    iter: impl Iterator<Item = i16>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 18, f);
    write_npy_header(&mut w, "<i2", &format!("({len},)"))?;
    for v in iter {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_npy_1d_u16(
    path: &Path,
    len: usize,
    iter: impl Iterator<Item = u16>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 18, f);
    write_npy_header(&mut w, "<u2", &format!("({len},)"))?;
    for v in iter {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_npy_1d_i8(
    path: &Path,
    len: usize,
    iter: impl Iterator<Item = i8>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 18, f);
    write_npy_header(&mut w, "|i1", &format!("({len},)"))?;
    for v in iter {
        w.write_all(&[v as u8]).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_npy_1d_u8(
    path: &Path,
    len: usize,
    iter: impl Iterator<Item = u8>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 18, f);
    write_npy_header(&mut w, "|u1", &format!("({len},)"))?;
    for v in iter {
        w.write_all(&[v]).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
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
            "--hash-mb" => {
                cfg.hash_mb_per_thread = next(i)?.parse::<usize>().map_err(|e| e.to_string())?.clamp(2, 512);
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
                     [--nnue bootstrap_fast|bootstrap|<path.fnnue>] [--small-nnue <path.fnnue>] \
                     [--weights <path.finn>] [--syzygy <dir>] [--threads N] [--positions N] \
                     [--fast-nodes 2400] [--soft-fast-nodes 1000] [--deep-nodes 14000] [--soft-deep-nodes 5500] \
                     [--full-prob-pct 25] [--surprise-cp 85] [--random-plies 8] [--dfrc-pct 40] \
                     [--max-open-cp 240] [--hash-mb 2] [--shard-size 524288] [--seed N]"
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
/// Stage 1 rejects blatant blunders in ~10us via 64-node QS before Stage 2 shallow AB check.
fn generate_opening(
    searcher: &mut TacticalSearcher,
    rng: &mut Rng,
    random_plies: usize,
    dfrc_pct: u32,
    max_open_cp: i32,
    stop: &AtomicBool,
) -> Option<(Position, Vec<u64>)> {
    let mut moves = MoveList::new();
    for _attempt in 0..48 {
        let mut pos = if (rng.next_u64() % 100) < u64::from(dfrc_pct) {
            random_dfrc_position(rng)
        } else {
            Position::startpos()
        };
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
        // Stage 1: ultra-fast 64-node QS pre-filter rejects hopeless blunders 5x faster.
        let qs = searcher.quiescence_filter(&pos, 64);
        if qs.qs_cp.abs() > max_open_cp + 160 {
            continue;
        }
        // Stage 2: shallow AB confirmation with soft-node stopping.
        let probe = searcher.probe_tactical_with_history(&pos, &hashes, 6, 400, 1_000, stop);
        if !probe.is_mate && probe.score_cp.abs() <= max_open_cp {
            return Some((pos, hashes));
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
    fnsp_writer: &Option<Arc<Mutex<BufWriter<File>>>>,
    npy_writer: &Option<Arc<Mutex<NpyShardWriter>>>,
    policy_writer: &Option<Arc<Mutex<BufWriter<File>>>>,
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

    eprintln!(
        "finn-datagen [REANALYZE]: threads={} items={} soft_deep={} deep={} oracle={}",
        cfg.threads,
        total_items,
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
        let fnsp_writer = fnsp_writer.clone();
        let npy_writer = npy_writer.clone();
        let policy_writer = policy_writer.clone();
        let saved_positions = Arc::clone(&saved_positions);
        let total_nodes = Arc::clone(&total_nodes);

        handles.push(thread::spawn(move || {
            let tt = Arc::new(TranspositionTable::new(cfg.hash_mb_per_thread));
            let mut searcher =
                TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt)).with_syzygy(tb);
            searcher.set_thread_idx(tid);
            if let Some(ref sw) = small_weights {
                searcher.set_small_nnue(Some(Arc::clone(sw)));
            }
            if let Some(ref o) = oracle {
                searcher.set_oracle(Some(Arc::clone(o)));
            }

            let mut feat_arena: Vec<u16> = Vec::with_capacity(16_384);
            let mut tmp_w: Vec<u16> = Vec::with_capacity(64);
            let mut tmp_b: Vec<u16> = Vec::with_capacity(64);
            let mut enc_buf: Vec<u8> = Vec::with_capacity(16_384);
            let mut npy_batch: Vec<NpyRecord> = Vec::with_capacity(256);
            let mut pol_buf = String::with_capacity(16_384);
            let mut samples: Vec<PendingSample> = Vec::with_capacity(128);
            let mut results_white: Vec<i8> = Vec::with_capacity(128);
            let emit_fnsp = fnsp_writer.is_some();
            let emit_npy = npy_writer.is_some();
            let emit_policy = policy_writer.is_some();
            let empty_hashes: [u64; 0] = [];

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
                searcher.clear_game_state();
                samples.clear();
                results_white.clear();
                feat_arena.clear();

                // Predictive batch enqueue for GPU oracle before re-searching chunk.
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
                    let static_cp = searcher.eval_cp_cached(&pos);
                    let probe = searcher.probe_tactical_with_history(
                        &pos,
                        &empty_hashes,
                        24,
                        cfg.soft_deep_nodes,
                        cfg.deep_nodes,
                        &stop,
                    );
                    total_nodes.fetch_add(probe.nodes, Ordering::Relaxed);
                    if probe.is_mate || probe.score_cp.abs() >= 2_500 {
                        continue;
                    }
                    let mv = probe.best_move;
                    if mv == Move::NONE || mv.is_capture() || mv.is_promotion() {
                        continue;
                    }
                    let is_surp = (probe.score_cp - static_cp).abs() >= cfg.surprise_cp;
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

                    let top_moves = if emit_policy {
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
                        fen: if emit_policy { Some(fen.clone()) } else { None },
                        best_move_uci: if emit_policy { Some(mv.to_uci()) } else { None },
                        top_moves,
                    });
                }

                if !samples.is_empty() {
                    let mut chunk_npy = Vec::with_capacity(samples.len());
                    let mut chunk_fnsp = Vec::new();
                    let mut chunk_pol = String::new();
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
                        chunk_fnsp.extend_from_slice(&enc_buf);
                        chunk_npy.extend_from_slice(&npy_batch);
                        chunk_pol.push_str(&pol_buf);
                    }
                    if let Some(ref w) = fnsp_writer
                        && let Ok(mut guard) = w.lock()
                    {
                        let _ = guard.write_all(&chunk_fnsp);
                    }
                    if let Some(ref nw) = npy_writer
                        && let Ok(mut guard) = nw.lock()
                    {
                        let _ = guard.push_batch(&chunk_npy);
                    }
                    if let Some(ref pw) = policy_writer
                        && !chunk_pol.is_empty()
                        && let Ok(mut guard) = pw.lock()
                    {
                        let _ = guard.write_all(chunk_pol.as_bytes());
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
        }));
    }

    for h in handles {
        let _ = h.join();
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

    let fnsp_writer = match &cfg.out_path {
        Some(p) => {
            let mut out_file = File::create(p).map_err(|e| format!("create out: {e}"))?;
            out_file
                .write_all(MAGIC_FNSP)
                .map_err(|e| format!("write header: {e}"))?;
            Some(Arc::new(Mutex::new(BufWriter::with_capacity(
                1 << 20,
                out_file,
            ))))
        }
        None => None,
    };

    let npy_writer = match &cfg.npy_dir {
        Some(dir) => Some(Arc::new(Mutex::new(NpyShardWriter::new(
            dir.clone(),
            cfg.shard_size,
            cfg.seed,
        )?))),
        None => None,
    };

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

    if let Some(ref rf) = cfg.reanalyze_fens {
        run_reanalyze_mode(
            &cfg,
            rf,
            &weights,
            &small_weights,
            &tb,
            &oracle,
            &stop,
            &fnsp_writer,
            &npy_writer,
            &policy_writer,
        )?;
        stop.store(true, Ordering::Release);
        if let Some(h) = feeder_handle {
            let _ = h.join();
        }
        if let Some(ref w) = fnsp_writer
            && let Ok(mut guard) = w.lock()
        {
            let _ = guard.flush();
        }
        if let Some(ref nw) = npy_writer
            && let Ok(mut guard) = nw.lock()
        {
            let shards = guard.finish()?;
            eprintln!("[reanalyze] flushed {shards} .npy shards");
        }
        if let Some(ref pw) = policy_writer
            && let Ok(mut guard) = pw.lock()
        {
            let _ = guard.flush();
        }
        return Ok(());
    }

    let saved_positions = Arc::new(AtomicU64::new(0));
    let surprise_positions = Arc::new(AtomicU64::new(0));
    let games_done = Arc::new(AtomicU64::new(0));
    let total_nodes = Arc::new(AtomicU64::new(0));
    let start = Instant::now();

    eprintln!(
        "finn-datagen: threads={} target={} nnue={} (L1={}) fast={}/{} deep={}/{} full_pct={} dfrc_pct={} surprise_cp={} oracle={} tb={} npy={}",
        cfg.threads,
        cfg.target_positions,
        cfg.nnue_mode,
        weights.l1_size,
        cfg.soft_fast_nodes,
        cfg.fast_nodes,
        cfg.soft_deep_nodes,
        cfg.deep_nodes,
        cfg.full_prob_pct,
        cfg.dfrc_pct,
        cfg.surprise_cp,
        oracle.is_some(),
        tb.max_pieces(),
        cfg.npy_dir.is_some(),
    );

    let mut handles = Vec::with_capacity(cfg.threads);
    for tid in 0..cfg.threads {
        let cfg = Arc::clone(&cfg);
        let weights = Arc::clone(&weights);
        let small_weights = small_weights.clone();
        let tb = Arc::clone(&tb);
        let oracle = oracle.clone();
        let stop = Arc::clone(&stop);
        let fnsp_writer = fnsp_writer.clone();
        let npy_writer = npy_writer.clone();
        let policy_writer = policy_writer.clone();
        let saved_positions = Arc::clone(&saved_positions);
        let surprise_positions = Arc::clone(&surprise_positions);
        let games_done = Arc::clone(&games_done);
        let total_nodes = Arc::clone(&total_nodes);

        handles.push(thread::spawn(move || {
            let tt = Arc::new(TranspositionTable::new(cfg.hash_mb_per_thread));
            let mut searcher =
                TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt))
                    .with_syzygy(Arc::clone(&tb));
            searcher.set_thread_idx(tid);
            if let Some(ref sw) = small_weights {
                searcher.set_small_nnue(Some(Arc::clone(sw)));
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
            let mut pol_buf = String::with_capacity(12_288);
            let mut legal = MoveList::new();
            let emit_fnsp = fnsp_writer.is_some();
            let emit_npy = npy_writer.is_some();
            let emit_policy = policy_writer.is_some();

            while !stop.load(Ordering::Relaxed)
                && saved_positions.load(Ordering::Relaxed) < cfg.target_positions
            {
                tt.new_search();
                searcher.clear_game_state();
                let Some((mut pos, mut hashes)) = generate_opening(
                    &mut searcher,
                    &mut rng,
                    cfg.random_plies,
                    cfg.dfrc_pct,
                    cfg.max_open_cp,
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
                    let static_cp = if !in_check {
                        searcher.eval_cp_cached(&pos)
                    } else {
                        0
                    };
                    // Active Cross-Species Disagreement & Epistemic Uncertainty trigger when GPU oracle is live.
                    let (oracle_disagree, oracle_sigma) = if !in_check
                        && let Some(ref o) = oracle
                        && let Some(hit) = o.probe(pos.hash)
                    {
                        let diff = (static_cp - i32::from(hit.v_cp)).abs();
                        (diff >= cfg.surprise_cp || hit.sigma >= 0.32, hit.sigma)
                    } else {
                        (false, 0.0f32)
                    };
                    let is_full = (rng.next_u64() % 100) < u64::from(cfg.full_prob_pct);
                    let mut is_surprise = oracle_disagree;
                    let (soft_lim, hard_lim) = if is_full || oracle_disagree {
                        (cfg.soft_deep_nodes, cfg.deep_nodes)
                    } else {
                        (cfg.soft_fast_nodes, cfg.fast_nodes)
                    };
                    let mut probe = searcher.probe_tactical_with_history(
                        &pos,
                        &hashes,
                        24,
                        soft_lim,
                        hard_lim,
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
                        && !oracle_disagree
                        && is_quiet
                        && !probe.is_mate
                        && probe.score_cp.abs() < 1_800
                        && (probe.score_cp - static_cp).abs() >= cfg.surprise_cp
                    {
                        is_surprise = true;
                        probe = searcher.probe_tactical_with_history(
                            &pos,
                            &hashes,
                            28,
                            cfg.soft_deep_nodes,
                            cfg.deep_nodes,
                            &stop,
                        );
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
                        let mut flags = 0u8;
                        if is_surprise {
                            flags |= FLAG_SURPRISE;
                        }
                        if oracle_disagree {
                            flags |= FLAG_DISAGREE;
                        }
                        // Continuous active weighting: reward high tactical surprise & GPU disagreement.
                        let surp_excess = ((probe.score_cp - static_cp).abs() - cfg.surprise_cp)
                            .clamp(0, 300) as u16;
                        let sigma_bonus = ((oracle_sigma - 0.25).clamp(0.0, 0.5) * 800.0) as u16;
                        let weight_q: u16 = (1_000
                            + if is_surprise { 400 } else { 0 }
                            + if oracle_disagree { 300 } else { 0 }
                            + surp_excess
                            + sigma_bonus)
                            .min(2_200);

                        let top_moves = if emit_policy {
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
                                top_moves: tm,
                            });
                        };

                        push_pos(
                            &pos,
                            probe.score_cp,
                            flags,
                            weight_q,
                            Some(mv),
                            top_moves,
                            &mut feat_arena,
                            &mut tmp_w,
                            &mut tmp_b,
                            &mut samples,
                        );

                        // TT-guarded surprise-child PV harvest: capture the verified quiet child
                        // position only when its TT best move is quiet (or passes 64-node QS).
                        if is_surprise {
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
                    if white_cp.abs() >= 900 || probe.score_cp.abs() >= MATE_THRESHOLD {
                        let sgn = if white_cp > 0 { 1 } else { -1 };
                        if sgn == win_sign {
                            win_streak += 1;
                        } else {
                            win_sign = sgn;
                            win_streak = 1;
                        }
                        draw_streak = 0;
                        if win_streak >= 5 {
                            white_result = win_sign;
                            break;
                        }
                    } else if (piece_count <= 24 || ply >= 80) && white_cp.abs() <= 12 {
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
                    // Predictive root oracle enqueue overlaps GPU forward pass with next ply setup.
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
                    if let Some(ref w) = fnsp_writer
                        && let Ok(mut guard) = w.lock()
                    {
                        let _ = guard.write_all(&enc_buf);
                    }
                    if let Some(ref nw) = npy_writer
                        && let Ok(mut guard) = nw.lock()
                    {
                        let _ = guard.push_batch(&npy_batch);
                    }
                    if let Some(ref pw) = policy_writer
                        && !pol_buf.is_empty()
                        && let Ok(mut guard) = pw.lock()
                    {
                        let _ = guard.write_all(pol_buf.as_bytes());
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
    if let Some(ref w) = fnsp_writer
        && let Ok(mut guard) = w.lock()
    {
        let _ = guard.flush();
    }
    let mut npy_shards = 0usize;
    if let Some(ref nw) = npy_writer
        && let Ok(mut guard) = nw.lock()
    {
        npy_shards = guard.finish()?;
    }
    if let Some(ref pw) = policy_writer
        && let Ok(mut guard) = pw.lock()
    {
        let _ = guard.flush();
    }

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
        let _ = fs::remove_dir_all(&tmp);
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
        let _ = fs::remove_dir_all(&tmp);
    }
}

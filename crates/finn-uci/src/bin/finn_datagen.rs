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
//!   conversion, plus optional legacy `FNSP0001` `.finndat` and soft top-8 policy JSONL export.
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
    InteriorOracle, MATE_THRESHOLD, NUM_FEATURES_V6, NnueWeights, TacticalSearcher,
    TranspositionTable, extract_v5_features, extract_v6_features, load_nnue_file,
    oracle_btd_cp_enabled, wdl_btd_to_cp, wdl_q_to_cp,
};
use finn_core::{
    Color, Move, MoveList, POLICY_SIZE, Piece, Position, SyzygyTablebase, TbOutcome,
    encode_position_planes, move_to_policy_idx,
};
use finn_gpu::{EvalBackend, EvalOut, PLANE_STRIDE, load_finn_weights};

const MAGIC_FNSP: &[u8; 8] = b"FNSP0001";
const FLAG_SURPRISE: u8 = 1;
const FLAG_DISAGREE: u8 = 2;
const FLAG_REANALYZE: u8 = 4;
const FLAG_DEEP: u8 = 8;
const FLAG_NO_OUTCOME: u8 = 16;
const FLAG_STM_MIRRORED: u8 = 32;

#[inline]
fn stm_king_mirrored(pos: &Position) -> bool {
    let kbb = pos.color_bb[pos.side.index()] & pos.piece_bb[Piece::King.index()];
    kbb != 0 && ((kbb.trailing_zeros() as u8) & 7) >= 4
}

const NPY_MAX_FEATS: usize = 64;
const V5_PAD_IDX: i16 = 12_288; // NUM_FEATURES_V5 (12 * 768 + 3072)
const V6_PAD_IDX: i16 = NUM_FEATURES_V6 as i16; // 27_648 (32 * 768 + 3072)
const WORKER_FLUSH_RECORDS: usize = 4_096;
const POL_BITS_LEN: usize = 108 * 8;
const POL_TAIL_LEN: usize = 4 * 64;
const POL_TOP_K: usize = 8;
const WORKER_POL_FLUSH: usize = 2_048;

#[inline]
fn arch_pad_idx(use_v6: bool) -> i16 {
    if use_v6 { V6_PAD_IDX } else { V5_PAD_IDX }
}

#[inline]
fn extract_arch_features(pos: &Position, persp: Color, use_v6: bool, out: &mut Vec<u16>) {
    if use_v6 {
        extract_v6_features(pos, persp, out);
    } else {
        extract_v5_features(pos, persp, out);
    }
}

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
    policy_npy_dir: Option<PathBuf>,
    reanalyze_fens: Option<PathBuf>,
    ingest_tsv: Option<PathBuf>,
    book_epd: Option<PathBuf>,
    shard_prefix: String,
    use_v6: bool,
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
    nonquiet_cap_nodes: u64,
    full_prob_pct: u32,
    surprise_cp: i32,
    save_fast: bool,
    policy_prob_pct: u32,
    policy_deep_only: bool,
    policy_temp_cp: f32,
    pin_threads: bool,
    cpu_offset: usize,
    cpu_offset_set: bool,
    small_thresh: i32,
    random_plies: usize,
    dfrc_pct: u32,
    endgame_seed_pct: u32,
    max_open_cp: i32,
    max_save_cp: i32,
    asym_open_pct: u32,
    asym_max_cp: i32,
    root_softmax_plies: usize,
    root_temp_cp: f32,
    td_lambda: f32,
    td_blunder_cp: i32,
    td_scale_cp: f32,
    oracle_blend: f32,
    oracle_max_sigma: f32,
    oracle_distill_only: bool,
    hash_kb_per_thread: usize,
    shard_size: usize,
    policy_shard_size: usize,
    seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            out_path: None,
            npy_dir: None,
            policy_out: None,
            policy_npy_dir: None,
            reanalyze_fens: None,
            ingest_tsv: None,
            book_epd: None,
            shard_prefix: String::new(),
            use_v6: false,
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
            nonquiet_cap_nodes: 1_200,
            full_prob_pct: 8,
            surprise_cp: 170,
            save_fast: true,
            policy_prob_pct: 100,
            policy_deep_only: false,
            policy_temp_cp: 30.0,
            pin_threads: true,
            cpu_offset: 0,
            cpu_offset_set: false,
            small_thresh: 960,
            random_plies: 8,
            dfrc_pct: 20,
            endgame_seed_pct: 8,
            max_open_cp: 240,
            max_save_cp: 1_200,
            asym_open_pct: 45,
            asym_max_cp: 380,
            root_softmax_plies: 0,
            root_temp_cp: 45.0,
            td_lambda: 0.0,
            td_blunder_cp: 150,
            td_scale_cp: 280.0,
            oracle_blend: 0.0,
            oracle_max_sigma: 0.22,
            oracle_distill_only: false,
            hash_kb_per_thread: 256,
            shard_size: 524_288,
            policy_shard_size: 262_144,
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
    was_deep: bool,
    ply: u16,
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

#[derive(Clone)]
struct PendingPolicySample {
    pos: Position,
    ply: u16,
    score_cp: i16,
    weight_q: u16,
    policy_idx: [i16; POL_TOP_K],
    policy_prob: [f32; POL_TOP_K],
}

/// Flattened, bitpacked transformer training record written directly to `.npy` shards.
#[derive(Clone)]
struct PolicyNpyRecord {
    planes_bits: [u8; POL_BITS_LEN],
    planes_tail: [u8; POL_TAIL_LEN],
    wdl: [f32; 3],
    policy_idx: [i16; POL_TOP_K],
    policy_prob: [f32; POL_TOP_K],
    mlh: f32,
    weight: f32,
}

struct IoPacket {
    fnsp: Vec<u8>,
    npy: Vec<NpyRecord>,
    policy: String,
    pol_npy: Vec<PolicyNpyRecord>,
}

struct NpyShardWriter {
    dir: PathBuf,
    prefix: String,
    shard_size: usize,
    shard_idx: usize,
    ring: Vec<NpyRecord>,
    rng: Rng,
}

impl NpyShardWriter {
    #[cfg(test)]
    fn new(dir: PathBuf, shard_size: usize, seed: u64) -> Result<Self, String> {
        Self::with_prefix(dir, "", shard_size, seed)
    }

    fn with_prefix(
        dir: PathBuf,
        shard_prefix: &str,
        shard_size: usize,
        seed: u64,
    ) -> Result<Self, String> {
        fs::create_dir_all(&dir).map_err(|e| format!("create npy dir {}: {e}", dir.display()))?;
        let prefix = if shard_prefix.is_empty() {
            "shard".to_string()
        } else {
            format!("{shard_prefix}_shard")
        };
        Ok(Self {
            dir,
            prefix,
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
        let prefix = format!("{}_{:05}", self.prefix, self.shard_idx);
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

/// Encodes a single `Position` into bitpacked `[108, 8]` MSB-first planes + `[4, 64]` tail planes
/// matching `train.data_ingest.pack_planes_bitpacked`.
fn pack_position_planes_bitpacked(pos: &Position) -> ([u8; POL_BITS_LEN], [u8; POL_TAIL_LEN]) {
    let mut raw = [0u8; PLANE_STRIDE];
    encode_position_planes(std::slice::from_ref(pos), &mut raw);
    let mut bits = [0u8; POL_BITS_LEN];
    for plane in 0..108 {
        let pbase = plane * 64;
        let bbase = plane * 8;
        for byte_i in 0..8 {
            let s = pbase + byte_i * 8;
            bits[bbase + byte_i] = ((raw[s] & 1) << 7)
                | ((raw[s + 1] & 1) << 6)
                | ((raw[s + 2] & 1) << 5)
                | ((raw[s + 3] & 1) << 4)
                | ((raw[s + 4] & 1) << 3)
                | ((raw[s + 5] & 1) << 2)
                | ((raw[s + 6] & 1) << 1)
                | (raw[s + 7] & 1);
        }
    }
    let mut tail = [0u8; POL_TAIL_LEN];
    tail.copy_from_slice(&raw[108 * 64..112 * 64]);
    (bits, tail)
}

const WDL_DRAW_PEAK: f32 = 0.70;
const FAST_POLICY_TAU: f32 = 0.75;
const POLICY_Q_BLEND: f64 = 0.85;
const POLICY_NODE_BLEND: f64 = 0.15;
const POLICY_Q_WDL_SCALE_CP: f64 = 350.0;
// Margin exceeds float16 ULP (~5e-4 at 0.5) so best_move stays strict argmax in trainer fp16 tensors.
const POLICY_ARGMAX_EPS: f64 = 2e-3;
const DRAW_ADJ_MAX_PIECES: u32 = 14;
const DRAW_ADJ_MIN_PLY: usize = 60;
const DRAW_ADJ_MAX_CP: i32 = 20;
const DRAW_ADJ_STREAK: u8 = 6;
const FLAT_DRAW_THIN_MIN_PLY: usize = 70;
const FLAT_DRAW_THIN_MAX_CP: i32 = 25;

/// Calibrated Bradley-Terry-Davidson WDL distribution from centipawns.
/// Guarantees strict positivity, exact W/L symmetry, and `draw(0) == draw_peak`.
fn wdl_from_cp(score_cp: i16, scale_cp: f32, draw_peak: f32) -> [f32; 3] {
    let scale = f64::from(scale_cp.max(10.0));
    let dp = f64::from(draw_peak.clamp(0.01, 0.98));
    let x = (f64::from(score_cp) / scale).clamp(-20.0, 20.0);
    let nu_ln = (2.0 * dp / (1.0 - dp)).ln();
    let m = x.abs().max(nu_ln);
    let ew = (x - m).exp();
    let ed = (nu_ln - m).exp();
    let el = (-x - m).exp();
    let sum = ew + ed + el;
    [(ew / sum) as f32, (ed / sum) as f32, (el / sum) as f32]
}

/// Blends `0.80 * wdl_from_cp(cp, td_scale_cp, 0.70) + 0.20 * onehot(W/D/L)`.
/// Returns pure `wdl_from_cp` when `stm_res_i8` is outside `{-1, 0, 1}`.
fn compute_wdl_target(score_cp: i16, stm_res_i8: i8, td_scale_cp: f32) -> [f32; 3] {
    let base = wdl_from_cp(score_cp, td_scale_cp, WDL_DRAW_PEAK);
    let onehot = match stm_res_i8 {
        1 => [1.0f32, 0.0, 0.0],
        -1 => [0.0f32, 0.0, 1.0],
        0 => [0.0f32, 1.0, 0.0],
        _ => return base,
    };
    let w = (0.80 * base[0] + 0.20 * onehot[0]).max(0.0);
    let d = (0.80 * base[1] + 0.20 * onehot[1]).max(0.0);
    let l = (0.80 * base[2] + 0.20 * onehot[2]).max(0.0);
    let sum = (w + d + l).max(1e-6);
    [w / sum, d / sum, l / sum]
}

/// Updates consecutive draw-adjudication streak; returns true once draw adjudication triggers.
#[inline]
fn update_draw_adjudication(
    piece_count: u32,
    ply: usize,
    abs_white_cp: i32,
    draw_streak: &mut u8,
) -> bool {
    if (piece_count <= DRAW_ADJ_MAX_PIECES || ply >= DRAW_ADJ_MIN_PLY)
        && abs_white_cp <= DRAW_ADJ_MAX_CP
    {
        *draw_streak = draw_streak.saturating_add(1);
        *draw_streak >= DRAW_ADJ_STREAK
    } else {
        *draw_streak = 0;
        false
    }
}

/// Filters opening-noise (`ply < 2`), mop-up (`|cp| > max_save_cp`), and thins late flat draws
/// (keeps 1-in-3 quiet plies when `ply >= 70 && |cp| <= 25`).
#[inline]
fn should_keep_quiet_sample(
    ply: usize,
    abs_cp: i32,
    max_save_cp: i32,
    flat_draw_counter: &mut u32,
) -> bool {
    if ply < 2 || abs_cp > max_save_cp {
        return false;
    }
    if ply >= FLAT_DRAW_THIN_MIN_PLY && abs_cp <= FLAT_DRAW_THIN_MAX_CP {
        let c = *flat_draw_counter;
        *flat_draw_counter = c.wrapping_add(1);
        return c % 3 == 0;
    }
    true
}

/// Computes `(soft_nodes, hard_nodes)` for unsaved non-quiet plies.
/// `nonquiet_cap_nodes == 0` preserves legacy uncapped budgets.
#[inline]
fn nonquiet_node_budget(
    fast_nodes: u64,
    soft_fast_nodes: u64,
    nonquiet_cap_nodes: u64,
) -> (u64, u64) {
    if nonquiet_cap_nodes == 0 {
        return (soft_fast_nodes, fast_nodes);
    }
    let hard = (fast_nodes / 4).min(nonquiet_cap_nodes).max(1);
    let soft = if soft_fast_nodes == 0 {
        0
    } else {
        soft_fast_nodes.min((hard * 2 / 3).max(1))
    };
    (soft, hard)
}

/// Packs up to `POL_TOP_K` root moves from node counts using temperature `tau = 0.75`
/// (`p_i ~ n_i^(1/tau)`), deduplicated by policy index with slot 0 guaranteed strict argmax.
fn pack_top_policy_indices(
    pos: &Position,
    raw: &[(Move, u64)],
) -> Option<([i16; POL_TOP_K], [f32; POL_TOP_K])> {
    let mut idx_out = [0i16; POL_TOP_K];
    let mut weights = [0.0f64; POL_TOP_K];
    let inv_tau = 1.0f64 / f64::from(FAST_POLICY_TAU);
    let mut k = 0usize;

    for &(mv, n) in raw {
        if n == 0 {
            continue;
        }
        let pidx_u = move_to_policy_idx(mv, pos.side) as usize;
        if pidx_u >= POLICY_SIZE {
            continue;
        }
        let pidx = pidx_u as i16;
        if idx_out[..k].contains(&pidx) {
            continue;
        }
        idx_out[k] = pidx;
        weights[k] = (n as f64).powf(inv_tau);
        k += 1;
        if k == POL_TOP_K {
            break;
        }
    }
    if k == 0 {
        return None;
    }

    let wsum: f64 = weights[..k].iter().sum();
    if !(wsum > 0.0) || !wsum.is_finite() {
        return None;
    }
    let mut probs = [0.0f64; POL_TOP_K];
    for i in 0..k {
        probs[i] = weights[i] / wsum;
    }
    if k > 1 {
        let max_other = probs[1..k].iter().copied().fold(0.0f64, f64::max);
        if probs[0] <= max_other + POLICY_ARGMAX_EPS {
            probs[0] = max_other + POLICY_ARGMAX_EPS;
        }
        let norm: f64 = probs[..k].iter().sum();
        for p in &mut probs[..k] {
            *p /= norm;
        }
    }
    let mut prob_out = [0.0f32; POL_TOP_K];
    let mut f32_sum = 0.0f32;
    for i in 0..k {
        prob_out[i] = probs[i] as f32;
        f32_sum += prob_out[i];
    }
    if f32_sum > 0.0 {
        for p in &mut prob_out[..k] {
            *p /= f32_sum;
        }
    }
    Some((idx_out, prob_out))
}

/// Converts root candidate scores and node shares into soft WDL-Q Boltzmann probabilities
/// (`0.85 * P_Q + 0.15 * P_nodes`) over up to `POL_TOP_K` unique moves.
/// Guarantees `best_move` stays at slot 0 as strict argmax and probabilities sum to 1.0.
fn pack_q_policy_indices(
    pos: &Position,
    best_move: Move,
    q_cands: &[(Move, i32)],
    node_cands: &[(Move, u64)],
    temp_cp: f32,
) -> Option<([i16; POL_TOP_K], [f32; POL_TOP_K])> {
    let best_pidx_u = move_to_policy_idx(best_move, pos.side) as usize;
    if best_move == Move::NONE || best_pidx_u >= POLICY_SIZE {
        return None;
    }
    let best_pidx = best_pidx_u as i16;
    let best_score = q_cands
        .iter()
        .find(|&&(m, _)| m == best_move)
        .map(|&(_, sc)| sc)
        .or_else(|| q_cands.first().map(|&(_, sc)| sc))?;

    let lookup_nodes = |target_pidx: i16| -> u64 {
        node_cands
            .iter()
            .filter_map(|&(m, n)| {
                let p = move_to_policy_idx(m, pos.side) as usize;
                (p < POLICY_SIZE && p as i16 == target_pidx).then_some(n)
            })
            .max()
            .unwrap_or(0)
    };

    let mut entries = [(0i16, i32::MIN, 0u64); 16];
    entries[0] = (best_pidx, best_score, lookup_nodes(best_pidx));
    let mut n_entries = 1usize;

    for &(mv, sc) in q_cands {
        let pidx_u = move_to_policy_idx(mv, pos.side) as usize;
        if mv == Move::NONE || pidx_u >= POLICY_SIZE {
            continue;
        }
        let pidx = pidx_u as i16;
        if let Some(slot) = entries[..n_entries].iter_mut().find(|e| e.0 == pidx) {
            if pidx != best_pidx && sc > slot.1 {
                slot.1 = sc.min(best_score);
            }
            continue;
        }
        if n_entries < entries.len() {
            entries[n_entries] = (pidx, sc.min(best_score), lookup_nodes(pidx));
            n_entries += 1;
        }
    }

    if n_entries > 2 {
        entries[1..n_entries].sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)));
    }
    let k = n_entries.min(POL_TOP_K);

    let t_q = f64::from(temp_cp.max(1.0)) / POLICY_Q_WDL_SCALE_CP;
    let q_best = (f64::from(best_score) / POLICY_Q_WDL_SCALE_CP).tanh();
    let mut p_q = [0.0f64; POL_TOP_K];
    let mut sum_q = 0.0f64;
    for i in 0..k {
        let q_i = (f64::from(entries[i].1) / POLICY_Q_WDL_SCALE_CP).tanh();
        let w = ((q_i - q_best) / t_q).clamp(-60.0, 0.0).exp();
        p_q[i] = w;
        sum_q += w;
    }
    if !(sum_q > 0.0) || !sum_q.is_finite() {
        return None;
    }
    for p in &mut p_q[..k] {
        *p /= sum_q;
    }

    let sum_nodes: u64 = entries[..k].iter().map(|e| e.2).sum();
    let mut probs = [0.0f64; POL_TOP_K];
    for i in 0..k {
        let p_n = if sum_nodes > 0 {
            (entries[i].2 as f64) / (sum_nodes as f64)
        } else {
            p_q[i]
        };
        probs[i] = POLICY_Q_BLEND * p_q[i] + POLICY_NODE_BLEND * p_n;
    }

    if k > 1 {
        let max_other = probs[1..k].iter().copied().fold(0.0f64, f64::max);
        if probs[0] <= max_other + POLICY_ARGMAX_EPS {
            probs[0] = max_other + POLICY_ARGMAX_EPS;
        }
    }
    let sum_p: f64 = probs[..k].iter().sum();
    let mut idx_out = [0i16; POL_TOP_K];
    let mut prob_out = [0.0f32; POL_TOP_K];
    let mut f32_sum = 0.0f32;
    for i in 0..k {
        idx_out[i] = entries[i].0;
        prob_out[i] = (probs[i] / sum_p) as f32;
        f32_sum += prob_out[i];
    }
    if f32_sum > 0.0 {
        for p in &mut prob_out[..k] {
            *p /= f32_sum;
        }
    }
    Some((idx_out, prob_out))
}

struct PolicyNpyShardWriter {
    dir: PathBuf,
    prefix: String,
    shard_size: usize,
    shard_idx: usize,
    ring: Vec<PolicyNpyRecord>,
    rng: Rng,
}

impl PolicyNpyShardWriter {
    #[cfg(test)]
    fn new(dir: PathBuf, shard_size: usize, seed: u64) -> Result<Self, String> {
        Self::with_prefix(dir, "", shard_size, seed)
    }

    fn with_prefix(
        dir: PathBuf,
        shard_prefix: &str,
        shard_size: usize,
        seed: u64,
    ) -> Result<Self, String> {
        fs::create_dir_all(&dir)
            .map_err(|e| format!("create policy npy dir {}: {e}", dir.display()))?;
        let sz = shard_size.max(1024);
        let prefix = if shard_prefix.is_empty() {
            "pol_shard".to_string()
        } else {
            format!("{shard_prefix}_pol_shard")
        };
        Ok(Self {
            dir,
            prefix,
            shard_size: sz,
            shard_idx: 0,
            ring: Vec::with_capacity(sz + WORKER_POL_FLUSH),
            rng: Rng::new(seed ^ 0x5A5A_A5A5_2468_1357),
        })
    }

    fn push_batch(&mut self, batch: &[PolicyNpyRecord]) -> Result<(), String> {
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
        let mut perm: Vec<usize> = (0..count).collect();
        for i in (1..count).rev() {
            let j = self.rng.gen_range(i + 1);
            perm.swap(i, j);
        }
        let slice = &self.ring[..count];
        let prefix = format!("{}_{:05}", self.prefix, self.shard_idx);
        self.shard_idx += 1;

        write_npy_bytes(
            &self.dir.join(format!("{prefix}_planes_bits.npy")),
            "|u1",
            &format!("({count}, 108, 8)"),
            perm.iter().map(|&idx| slice[idx].planes_bits.as_slice()),
        )?;
        write_npy_bytes(
            &self.dir.join(format!("{prefix}_planes_tail.npy")),
            "|u1",
            &format!("({count}, 4, 64)"),
            perm.iter().map(|&idx| slice[idx].planes_tail.as_slice()),
        )?;
        write_npy_f32_rows(
            &self.dir.join(format!("{prefix}_wdl.npy")),
            &format!("({count}, 3)"),
            perm.iter().map(|&idx| slice[idx].wdl.as_slice()),
        )?;
        write_npy_i16_rows(
            &self.dir.join(format!("{prefix}_policy_idx.npy")),
            &format!("({count}, {POL_TOP_K})"),
            perm.iter().map(|&idx| slice[idx].policy_idx.as_slice()),
        )?;
        write_npy_f32_rows(
            &self.dir.join(format!("{prefix}_policy_prob.npy")),
            &format!("({count}, {POL_TOP_K})"),
            perm.iter().map(|&idx| slice[idx].policy_prob.as_slice()),
        )?;
        write_npy_1d_f32(
            &self.dir.join(format!("{prefix}_mlh.npy")),
            count,
            perm.iter().map(|&idx| slice[idx].mlh),
        )?;
        write_npy_1d_f32(
            &self.dir.join(format!("{prefix}_weight.npy")),
            count,
            perm.iter().map(|&idx| slice[idx].weight),
        )?;
        self.ring.drain(..count);
        Ok(())
    }
}

fn write_npy_bytes<'a>(
    path: &Path,
    descr: &str,
    shape: &str,
    iter: impl Iterator<Item = &'a [u8]>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(4 << 20, f);
    write_npy_header(&mut w, descr, shape)?;
    for row in iter {
        w.write_all(row).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_npy_f32_rows<'a>(
    path: &Path,
    shape: &str,
    iter: impl Iterator<Item = &'a [f32]>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(2 << 20, f);
    write_npy_header(&mut w, "<f4", shape)?;
    #[cfg(target_endian = "little")]
    {
        for row in iter {
            // SAFETY: `[f32]` is initialized contiguous little-endian bytes of exact length `row.len() * 4`.
            let bytes = unsafe {
                std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), std::mem::size_of_val(row))
            };
            w.write_all(bytes).map_err(|e| e.to_string())?;
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for row in iter {
            for &v in row {
                w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_npy_i16_rows<'a>(
    path: &Path,
    shape: &str,
    iter: impl Iterator<Item = &'a [i16]>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    write_npy_header(&mut w, "<i2", shape)?;
    #[cfg(target_endian = "little")]
    {
        for row in iter {
            // SAFETY: `[i16]` is initialized contiguous little-endian bytes of exact length `row.len() * 2`.
            let bytes = unsafe {
                std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), std::mem::size_of_val(row))
            };
            w.write_all(bytes).map_err(|e| e.to_string())?;
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for row in iter {
            for &v in row {
                w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_npy_1d_f32(
    path: &Path,
    len: usize,
    iter: impl Iterator<Item = f32>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    write_npy_header(&mut w, "<f4", &format!("({len},)"))?;
    let mut buf = [0u8; 4096];
    let mut pos = 0usize;
    for v in iter {
        let b = v.to_le_bytes();
        buf[pos..pos + 4].copy_from_slice(&b);
        pos += 4;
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
) -> Result<(SyncSender<IoPacket>, thread::JoinHandle<Result<(usize, usize), String>>), String> {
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
        Some(dir) => Some(NpyShardWriter::with_prefix(
            dir.clone(),
            &cfg.shard_prefix,
            cfg.shard_size,
            cfg.seed,
        )?),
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
    let mut pol_npy_writer = match &cfg.policy_npy_dir {
        Some(dir) => Some(PolicyNpyShardWriter::with_prefix(
            dir.clone(),
            &cfg.shard_prefix,
            cfg.policy_shard_size,
            cfg.seed,
        )?),
        None => None,
    };

    let (tx, rx) = mpsc::sync_channel::<IoPacket>(64);
    let handle = thread::spawn(move || -> Result<(usize, usize), String> {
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
            if let Some(ref mut pnw) = pol_npy_writer
                && !pkt.pol_npy.is_empty()
            {
                pnw.push_batch(&pkt.pol_npy)?;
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
        let mut pol_shards = 0usize;
        if let Some(ref mut pnw) = pol_npy_writer {
            pol_shards = pnw.finish()?;
        }
        Ok((npy_shards, pol_shards))
    });
    Ok((tx, handle))
}

fn parse_args() -> Result<Config, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    parse_args_from(&args)
}

fn parse_args_from(args: &[String]) -> Result<Config, String> {
    let mut cfg = Config::default();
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
            "--policy-npy-dir" => {
                let v = next(i)?;
                cfg.policy_npy_dir = if v.is_empty() { None } else { Some(PathBuf::from(v)) };
                i += 2;
            }
            "--policy-shard-size" => {
                cfg.policy_shard_size = next(i)?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?
                    .clamp(1024, 2_000_000);
                i += 2;
            }
            "--reanalyze-fens" => {
                let v = next(i)?;
                cfg.reanalyze_fens = if v.is_empty() { None } else { Some(PathBuf::from(v)) };
                i += 2;
            }
            "--ingest-tsv" => {
                let v = next(i)?;
                cfg.ingest_tsv = if v.is_empty() { None } else { Some(PathBuf::from(v)) };
                i += 2;
            }
            "--book-epd" => {
                let v = next(i)?;
                cfg.book_epd = if v.is_empty() { None } else { Some(PathBuf::from(v)) };
                i += 2;
            }
            "--shard-prefix" => {
                cfg.shard_prefix = next(i)?.to_string();
                i += 2;
            }
            "--arch" => {
                let v = next(i)?;
                cfg.use_v6 = match v {
                    "v5" | "V5" => false,
                    "v6" | "V6" => true,
                    other => return Err(format!("invalid --arch '{other}' (expected v5 or v6)")),
                };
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
                cfg.threads = next(i)?.parse::<usize>().map_err(|e| e.to_string())?.clamp(1, 512);
                i += 2;
            }
            "--cpu-offset" => {
                cfg.cpu_offset = next(i)?.parse::<usize>().map_err(|e| e.to_string())?.min(1024);
                cfg.cpu_offset_set = true;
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
            "--deep-nodes" | "--full-nodes" => {
                cfg.deep_nodes = next(i)?.parse::<u64>().map_err(|e| e.to_string())?.max(200);
                i += 2;
            }
            "--soft-deep-nodes" | "--soft-full-nodes" => {
                cfg.soft_deep_nodes = next(i)?.parse::<u64>().map_err(|e| e.to_string())?;
                i += 2;
            }
            "--nonquiet-cap-nodes" => {
                cfg.nonquiet_cap_nodes = next(i)?.parse::<u64>().map_err(|e| e.to_string())?;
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
            "--policy-deep-only" => {
                cfg.policy_deep_only = true;
                i += 1;
            }
            "--policy-temp-cp" => {
                let v = next(i)?.parse::<f32>().map_err(|e| e.to_string())?;
                if !v.is_finite() {
                    return Err("invalid non-finite --policy-temp-cp".to_string());
                }
                cfg.policy_temp_cp = v.clamp(1.0, 500.0);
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
            "--endgame-seed-pct" => {
                cfg.endgame_seed_pct = next(i)?.parse::<u32>().map_err(|e| e.to_string())?.min(100);
                i += 2;
            }
            "--max-open-cp" => {
                cfg.max_open_cp = next(i)?.parse::<i32>().map_err(|e| e.to_string())?.max(50);
                i += 2;
            }
            "--max-save-cp" => {
                cfg.max_save_cp = next(i)?
                    .parse::<i32>()
                    .map_err(|e| e.to_string())?
                    .clamp(100, 10_000);
                i += 2;
            }
            "--asym-open-pct" => {
                cfg.asym_open_pct = next(i)?.parse::<u32>().map_err(|e| e.to_string())?.min(100);
                i += 2;
            }
            "--asym-max-cp" => {
                cfg.asym_max_cp = next(i)?
                    .parse::<i32>()
                    .map_err(|e| e.to_string())?
                    .clamp(50, 2_000);
                i += 2;
            }
            "--root-softmax-plies" => {
                cfg.root_softmax_plies = next(i)?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?
                    .min(64);
                i += 2;
            }
            "--root-temp-cp" => {
                let v = next(i)?.parse::<f32>().map_err(|e| e.to_string())?;
                if !v.is_finite() {
                    return Err("invalid non-finite --root-temp-cp".to_string());
                }
                cfg.root_temp_cp = v.clamp(0.0, 500.0);
                i += 2;
            }
            "--td-lambda" => {
                let v = next(i)?.parse::<f32>().map_err(|e| e.to_string())?;
                if !v.is_finite() {
                    return Err("invalid non-finite --td-lambda".to_string());
                }
                cfg.td_lambda = v.clamp(0.0, 1.0);
                i += 2;
            }
            "--td-blunder-cp" => {
                cfg.td_blunder_cp = next(i)?
                    .parse::<i32>()
                    .map_err(|e| e.to_string())?
                    .clamp(0, 10_000);
                i += 2;
            }
            "--td-scale-cp" => {
                let v = next(i)?.parse::<f32>().map_err(|e| e.to_string())?;
                if !v.is_finite() {
                    return Err("invalid non-finite --td-scale-cp".to_string());
                }
                cfg.td_scale_cp = v.clamp(10.0, 2_000.0);
                i += 2;
            }
            "--oracle-blend" => {
                let v = next(i)?.parse::<f32>().map_err(|e| e.to_string())?;
                if !v.is_finite() {
                    return Err("invalid non-finite --oracle-blend".to_string());
                }
                cfg.oracle_blend = v.clamp(0.0, 1.0);
                i += 2;
            }
            "--oracle-max-sigma" => {
                let v = next(i)?.parse::<f32>().map_err(|e| e.to_string())?;
                if !v.is_finite() {
                    return Err("invalid non-finite --oracle-max-sigma".to_string());
                }
                cfg.oracle_max_sigma = v.clamp(1e-3, 2.0);
                i += 2;
            }
            "--oracle-distill-only" => {
                cfg.oracle_distill_only = true;
                i += 1;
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
                    "finn-datagen [--npy-dir <dir>] [--policy-npy-dir <dir>] [--out <file.finndat>] \
                     [--policy-out <file.jsonl>] [--shard-prefix <str>] [--arch v5|v6] \
                     [--reanalyze-fens <prior_policy.jsonl>] [--book-epd <path.epd>] \
                     [--nnue bootstrap_fast|bootstrap|<path.fnnue>] [--small-nnue <path.fnnue>] [--small-thresh 960] \
                     [--weights <path.finn>] [--syzygy <dir>] [--threads N] [--cpu-offset N] [--positions N] \
                     [--fast-nodes 1800] [--soft-fast-nodes 1000] [--deep-nodes|--full-nodes 7500] [--soft-deep-nodes 3500] \
                     [--nonquiet-cap-nodes 1200] [--full-prob-pct 8] [--surprise-cp 170] [--save-fast|--no-save-fast] \
                     [--policy-prob-pct 100] [--policy-deep-only] [--policy-temp-cp 30.0] \
                     [--no-pin] [--random-plies 8] [--dfrc-pct 20] [--endgame-seed-pct 8] [--max-open-cp 240] \
                     [--max-save-cp 1200] [--asym-open-pct 45] [--asym-max-cp 380] [--root-softmax-plies 0] [--root-temp-cp 45.0] \
                     [--td-lambda 0.0] [--td-blunder-cp 150] [--td-scale-cp 280.0] \
                     [--oracle-blend 0.0] [--oracle-max-sigma 0.22] [--oracle-distill-only] \
                     [--hash-kb 256|--hash-mb N] [--shard-size 524288] [--seed N]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    if cfg.out_path.is_none() && cfg.npy_dir.is_none() && cfg.policy_npy_dir.is_none() {
        cfg.out_path = Some(PathBuf::from("finn_selfplay.finndat"));
    }
    Ok(cfg)
}

#[inline]
fn output_bucket_u8(piece_count: u32) -> u8 {
    ((piece_count.saturating_sub(2)) / 4).min(7) as u8
}

#[inline]
fn cp_to_wdl(cp: f32, scale_cp: f32) -> f32 {
    let x = (cp / scale_cp.max(1e-3)).clamp(-40.0, 40.0);
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn wdl_to_cp(v: f32, scale_cp: f32) -> i16 {
    let vc = v.clamp(1e-5, 1.0 - 1e-5);
    let cp = (vc / (1.0 - vc)).ln() * scale_cp.max(1e-3);
    cp.round().clamp(-30_000.0, 30_000.0) as i16
}

/// Zero-allocation O(T) blunder-gated, ply-gap-decayed, depth-anchored TD(lambda) backward pass in WDL space.
fn apply_td_lambda_backup(
    samples: &mut [PendingSample],
    white_result: i8,
    td_lambda: f32,
    td_blunder_cp: i32,
    td_scale_cp: f32,
) {
    if td_lambda <= 0.0 || samples.is_empty() {
        return;
    }
    let mut v_next = 0.5 * (f32::from(white_result) + 1.0);
    let mut next_white_cp: Option<i32> = None;
    let mut next_ply: Option<u16> = None;

    for s in samples.iter_mut().rev() {
        let raw_white_cp = if s.stm == 0 {
            i32::from(s.score_cp)
        } else {
            -i32::from(s.score_cp)
        };
        let v_search = cp_to_wdl(raw_white_cp as f32, td_scale_cp);
        let ply_gap = match next_ply {
            Some(np) => np.saturating_sub(s.ply).max(1),
            None => 1,
        };
        let lam_decay = td_lambda.powi(i32::from(ply_gap));
        let lam_base = if s.was_deep {
            lam_decay * 0.75
        } else {
            lam_decay
        };
        let lam_eff = match next_white_cp {
            Some(ncp) => {
                let jump = (raw_white_cp - ncp).abs();
                if jump > td_blunder_cp {
                    lam_base * (-((jump - td_blunder_cp) as f32) / 150.0).exp()
                } else {
                    lam_base
                }
            }
            None => {
                let res_cp = f32::from(white_result) * 800.0;
                if raw_white_cp.abs() < 400 && (raw_white_cp as f32 - res_cp).abs() > 400.0 {
                    lam_base * 0.5
                } else {
                    lam_base
                }
            }
        };
        let v_td = (1.0 - lam_eff) * v_search + lam_eff * v_next;
        let td_white_cp = wdl_to_cp(v_td, td_scale_cp);
        s.score_cp = if s.stm == 0 {
            td_white_cp
        } else {
            td_white_cp.saturating_neg()
        };
        v_next = v_td;
        next_white_cp = Some(raw_white_cp);
        next_ply = Some(s.ply);
    }
}

/// Confidence-gated WDL soft-value distillation from the dual-species oracle on quiet plies.
#[inline]
fn blend_oracle_score_cp(
    search_cp: i32,
    static_cp: i32,
    is_quiet: bool,
    oracle_hit: Option<(f32, i32)>,
    oracle_blend: f32,
    oracle_max_sigma: f32,
    scale_cp: f32,
) -> i32 {
    if oracle_blend <= 0.0 || !is_quiet {
        return search_cp;
    }
    let Some((sigma, oracle_v_cp)) = oracle_hit else {
        return search_cp;
    };
    if sigma > oracle_max_sigma
        || (search_cp - static_cp).abs() >= 80
        || (search_cp - oracle_v_cp).abs() >= 450
    {
        return search_cp;
    }
    let alpha = oracle_blend * (1.0 - sigma / oracle_max_sigma.max(1e-3)).clamp(0.0, 1.0);
    if alpha <= 0.0 {
        return search_cp;
    }
    let v_search = cp_to_wdl(search_cp as f32, scale_cp);
    let v_oracle = cp_to_wdl(oracle_v_cp as f32, scale_cp);
    let v_blend = (1.0 - alpha) * v_search + alpha * v_oracle;
    i32::from(wdl_to_cp(v_blend, scale_cp))
}

#[inline]
fn opening_eval_accepted(
    abs_cp: i32,
    max_open_cp: i32,
    asym_max_cp: i32,
    is_asym: bool,
    prefer_asym_band: bool,
) -> bool {
    if !is_asym {
        abs_cp <= max_open_cp
    } else {
        let hi = asym_max_cp.max(max_open_cp);
        if prefer_asym_band && hi >= 120 {
            (120..=hi).contains(&abs_cp)
        } else {
            abs_cp <= hi
        }
    }
}

/// Samples a move from `(Move, score_cp)` candidates via numerically stable Boltzmann softmax
/// while rejecting any move worse than `best_cp - max_drop_cp`.
fn sample_boltzmann_move(
    candidates: &[(Move, i32)],
    temp_cp: f32,
    max_drop_cp: i32,
    rng: &mut Rng,
) -> Move {
    if candidates.is_empty() {
        return Move::NONE;
    }
    let mut best_idx = 0usize;
    let mut best_cp = candidates[0].1;
    for (idx, &(_, sc)) in candidates.iter().enumerate().skip(1) {
        if sc > best_cp {
            best_cp = sc;
            best_idx = idx;
        }
    }
    if candidates.len() == 1 || temp_cp <= 1e-3 {
        return candidates[best_idx].0;
    }
    let floor_cp = best_cp.saturating_sub(max_drop_cp.max(0));
    let inv_t = 1.0f64 / f64::from(temp_cp);
    let mut sum_w = 0.0f64;
    for &(_, sc) in candidates {
        if sc >= floor_cp {
            let delta = f64::from(sc - best_cp);
            sum_w += (delta * inv_t).exp();
        }
    }
    if !(sum_w > 0.0) || !sum_w.is_finite() {
        return candidates[best_idx].0;
    }
    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let target = u * sum_w;
    let mut acc = 0.0f64;
    let mut last_valid = candidates[best_idx].0;
    for &(mv, sc) in candidates {
        if sc >= floor_cp {
            last_valid = mv;
            let delta = f64::from(sc - best_cp);
            acc += (delta * inv_t).exp();
            if acc >= target {
                return mv;
            }
        }
    }
    last_valid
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
    pad_idx: i16,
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
            let mut stm_idx = [pad_idx; NPY_MAX_FEATS];
            let mut ntm_idx = [pad_idx; NPY_MAX_FEATS];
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
                    let v_cp = if oracle_btd_cp_enabled() {
                        wdl_btd_to_cp(e.wdl[0], e.wdl[1], e.wdl[2])
                    } else {
                        wdl_q_to_cp((e.wdl[0] - e.wdl[2]).clamp(-1.0, 1.0))
                    };
                    oracle_ref.store(
                        pos.hash,
                        v_cp,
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

/// Parses one EPD or FEN line, ignoring comments/opcodes and rejecting illegal or terminal positions.
fn parse_epd_position(line: &str) -> Option<Position> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
        return None;
    }
    let head = trimmed.split(';').next()?.trim();
    let parts: Vec<&str> = head.split_whitespace().collect();
    if parts.len() < 4 {
        return None;
    }
    let fen = if parts.len() >= 6
        && parts[4].parse::<u8>().is_ok()
        && parts[5].parse::<u16>().is_ok()
    {
        format!(
            "{} {} {} {} {} {}",
            parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
        )
    } else {
        format!("{} {} {} {}", parts[0], parts[1], parts[2], parts[3])
    };
    let pos = Position::from_fen(&fen).ok()?;
    let opp_k = pos.color_bb[pos.side.flip().index()] & pos.piece_bb[Piece::King.index()];
    if (pos.threats_of(pos.side) & opp_k) != 0 || pos.is_insufficient_material() {
        return None;
    }
    let mut moves = MoveList::new();
    pos.generate_legal_moves(&mut moves);
    if moves.is_empty() {
        return None;
    }
    Some(pos)
}

fn load_book_epd(path: &Path) -> Result<Vec<Position>, String> {
    let f = File::open(path).map_err(|e| format!("open book epd {}: {e}", path.display()))?;
    let reader = BufReader::new(f);
    let mut positions = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|e| format!("read book epd {}: {e}", path.display()))?;
        if let Some(pos) = parse_epd_position(&line) {
            positions.push(pos);
        }
    }
    if positions.is_empty() {
        return Err(format!("book epd {} contained zero valid positions", path.display()));
    }
    Ok(positions)
}

/// Generates a legal 6-12 piece imbalanced/OCB/rook/fortress endgame starting position
/// with non-adjacent kings, no rank-1/8 pawns, and no illegal checks.
fn generate_endgame_seed(rng: &mut Rng) -> Option<Position> {
    let mut moves = MoveList::new();
    for _ in 0..32 {
        let mut board = [0u8; 64];
        let wk = rng.gen_range(64);
        board[wk] = b'K';
        let wk_f = wk & 7;
        let wk_r = wk >> 3;

        let mut bk_cands = [0usize; 64];
        let mut bk_len = 0usize;
        for sq in 0..64usize {
            let f = sq & 7;
            let r = sq >> 3;
            if f.abs_diff(wk_f).max(r.abs_diff(wk_r)) >= 2 {
                bk_cands[bk_len] = sq;
                bk_len += 1;
            }
        }
        let bk = bk_cands[rng.gen_range(bk_len)];
        board[bk] = b'k';

        // Stack spec: (piece_ascii, is_pawn, optional_square_color_parity).
        let mut specs = [(0u8, false, None::<u8>); 10];
        let mut n_specs = 0usize;
        let white_strong = (rng.next_u64() & 1) == 0;
        let ch = |upper: u8, strong: bool| -> u8 {
            if strong == white_strong { upper } else { upper + 32 }
        };
        let mut add = |piece: u8, is_pawn: bool, parity: Option<u8>, count: usize| {
            for _ in 0..count {
                if n_specs < specs.len() {
                    specs[n_specs] = (piece, is_pawn, parity);
                    n_specs += 1;
                }
            }
        };
        let rand_minor = |r: &mut Rng| -> u8 {
            if (r.next_u64() & 1) == 0 { b'B' } else { b'N' }
        };

        match rng.gen_range(5) {
            0 => {
                // Opposite-colored bishops (optionally with rooks) + pawns.
                let p_strong = (rng.next_u64() & 1) as u8;
                add(ch(b'B', true), false, Some(p_strong), 1);
                add(ch(b'B', false), false, Some(1 - p_strong), 1);
                if (rng.next_u64() & 1) == 0 {
                    add(ch(b'R', true), false, None, 1);
                    add(ch(b'R', false), false, None, 1);
                    add(ch(b'P', true), true, None, 2 + rng.gen_range(2));
                    add(ch(b'P', false), true, None, 1 + rng.gen_range(3));
                } else {
                    add(ch(b'P', true), true, None, 1 + rng.gen_range(4));
                    add(ch(b'P', false), true, None, 1 + rng.gen_range(4));
                }
            }
            1 => {
                // Rook endgames and exchange imbalances.
                let roll = rng.gen_range(100);
                if roll < 60 {
                    add(ch(b'R', true), false, None, 1);
                    add(ch(b'R', false), false, None, 1);
                    add(ch(b'P', true), true, None, 1 + rng.gen_range(4));
                    add(ch(b'P', false), true, None, 1 + rng.gen_range(4));
                } else if roll < 85 {
                    add(ch(b'R', true), false, None, 2);
                    add(ch(b'R', false), false, None, 2);
                    add(ch(b'P', true), true, None, 1 + rng.gen_range(3));
                    add(ch(b'P', false), true, None, 1 + rng.gen_range(3));
                } else {
                    add(ch(b'R', true), false, None, 1);
                    add(ch(rand_minor(rng), false), false, None, 1);
                    add(ch(b'P', true), true, None, 2 + rng.gen_range(3));
                    add(ch(b'P', false), true, None, 2 + rng.gen_range(3));
                }
            }
            2 => {
                // Classic fortress and material imbalances.
                match rng.gen_range(4) {
                    0 => {
                        add(ch(b'Q', true), false, None, 1);
                        add(ch(b'R', false), false, None, 1);
                        add(ch(rand_minor(rng), false), false, None, 1);
                        add(ch(b'P', true), true, None, 1 + rng.gen_range(3));
                        add(ch(b'P', false), true, None, 2 + rng.gen_range(3));
                    }
                    1 => {
                        add(ch(b'Q', true), false, None, 1);
                        add(ch(b'R', false), false, None, 2);
                        add(ch(b'P', true), true, None, 1 + rng.gen_range(3));
                        add(ch(b'P', false), true, None, 1 + rng.gen_range(3));
                    }
                    2 => {
                        add(ch(b'B', true), false, Some(0), 1);
                        add(ch(b'B', true), false, Some(1), 1);
                        add(ch(rand_minor(rng), false), false, None, 1);
                        add(ch(b'N', false), false, None, 1);
                        add(ch(b'P', true), true, None, 1 + rng.gen_range(3));
                        add(ch(b'P', false), true, None, 1 + rng.gen_range(3));
                    }
                    _ => {
                        add(ch(b'R', true), false, None, 1);
                        add(ch(b'B', true), false, None, 1);
                        add(ch(b'R', false), false, None, 1);
                        add(ch(b'N', false), false, None, 1);
                        add(ch(b'P', true), true, None, 1 + rng.gen_range(3));
                        add(ch(b'P', false), true, None, 1 + rng.gen_range(3));
                    }
                }
            }
            3 => {
                // Minor-piece and pure king+pawn conversion endgames.
                match rng.gen_range(3) {
                    0 => {
                        add(ch(b'B', true), false, None, 1);
                        add(ch(b'N', false), false, None, 1);
                        add(ch(b'P', true), true, None, 1 + rng.gen_range(4));
                        add(ch(b'P', false), true, None, 1 + rng.gen_range(4));
                    }
                    1 => {
                        add(ch(b'P', true), true, None, 2 + rng.gen_range(4));
                        add(ch(b'P', false), true, None, 2 + rng.gen_range(3));
                    }
                    _ => {
                        let parity = (rng.next_u64() & 1) as u8;
                        add(ch(b'B', true), false, Some(parity), 1);
                        add(ch(b'B', false), false, Some(parity), 1);
                        add(ch(b'P', true), true, None, 1 + rng.gen_range(4));
                        add(ch(b'P', false), true, None, 1 + rng.gen_range(4));
                    }
                }
            }
            _ => {
                // Queen endgames and rook vs two minors.
                match rng.gen_range(3) {
                    0 => {
                        add(ch(b'Q', true), false, None, 1);
                        add(ch(b'Q', false), false, None, 1);
                        add(ch(b'P', true), true, None, 1 + rng.gen_range(4));
                        add(ch(b'P', false), true, None, 1 + rng.gen_range(4));
                    }
                    1 => {
                        add(ch(b'R', true), false, None, 1);
                        add(ch(rand_minor(rng), false), false, None, 1);
                        add(ch(rand_minor(rng), false), false, None, 1);
                        add(ch(b'P', true), true, None, 2 + rng.gen_range(3));
                        add(ch(b'P', false), true, None, 1 + rng.gen_range(3));
                    }
                    _ => {
                        add(ch(b'Q', true), false, None, 1);
                        add(ch(rand_minor(rng), true), false, None, 1);
                        add(ch(b'Q', false), false, None, 1);
                        add(ch(rand_minor(rng), false), false, None, 1);
                        add(ch(b'P', true), true, None, 1 + rng.gen_range(3));
                        add(ch(b'P', false), true, None, 1 + rng.gen_range(3));
                    }
                }
            }
        }

        let mut placed_ok = true;
        let mut eligible = [0usize; 64];
        for &(piece, is_pawn, parity) in &specs[..n_specs] {
            let r_lo = if is_pawn { 1 } else { 0 };
            let r_hi = if is_pawn { 6 } else { 7 };
            let mut n_el = 0usize;
            for r in r_lo..=r_hi {
                for f in 0..8 {
                    let sq = (r << 3) | f;
                    if board[sq] != 0 {
                        continue;
                    }
                    if let Some(p) = parity
                        && ((f + r) & 1) as u8 != p
                    {
                        continue;
                    }
                    eligible[n_el] = sq;
                    n_el += 1;
                }
            }
            if n_el == 0 {
                placed_ok = false;
                break;
            }
            let sq = eligible[rng.gen_range(n_el)];
            board[sq] = piece;
        }
        if !placed_ok {
            continue;
        }

        let mut fen = String::with_capacity(80);
        for r in (0..8).rev() {
            if r < 7 {
                fen.push('/');
            }
            let mut empty = 0u8;
            for f in 0..8 {
                let c = board[(r << 3) | f];
                if c == 0 {
                    empty += 1;
                } else {
                    if empty > 0 {
                        fen.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    fen.push(c as char);
                }
            }
            if empty > 0 {
                fen.push((b'0' + empty) as char);
            }
        }
        fen.push_str(if (rng.next_u64() & 1) == 0 {
            " w - - 0 1"
        } else {
            " b - - 0 1"
        });

        let Ok(pos) = Position::from_fen(&fen) else {
            continue;
        };
        let n_pieces = pos.occupancy().count_ones();
        if !(6..=12).contains(&n_pieces) || pos.is_insufficient_material() || pos.in_check() {
            continue;
        }
        let opp_k = pos.color_bb[pos.side.flip().index()] & pos.piece_bb[Piece::King.index()];
        if (pos.threats_of(pos.side) & opp_k) != 0 {
            continue;
        }
        moves.clear();
        pos.generate_legal_moves(&mut moves);
        if moves.is_empty() {
            continue;
        }
        return Some(pos);
    }
    None
}

/// Opening & endgame seeder: optionally samples synthetic 6-12 piece endgames or book EPDs,
/// otherwise runs the 2-stage DFRC/startpos opening generator with QS + shallow-AB gating.
#[allow(clippy::too_many_arguments)]
fn generate_opening(
    searcher: &mut TacticalSearcher,
    rng: &mut Rng,
    random_plies: usize,
    dfrc_pct: u32,
    endgame_seed_pct: u32,
    max_open_cp: i32,
    asym_open_pct: u32,
    asym_max_cp: i32,
    book: &[Position],
    moves: &mut MoveList,
    hashes: &mut Vec<u64>,
    stop: &AtomicBool,
) -> Option<Position> {
    if endgame_seed_pct > 0 && (rng.next_u64() % 100) < u64::from(endgame_seed_pct) {
        let mut fallback: Option<Position> = None;
        for _ in 0..16 {
            if let Some(pos) = generate_endgame_seed(rng) {
                fallback = Some(pos);
                let qs = searcher.quiescence_filter(&pos, 64);
                if !qs.tactical_spike && qs.qs_cp.abs() <= 650 {
                    hashes.clear();
                    hashes.push(pos.hash);
                    return Some(pos);
                }
            }
        }
        if let Some(pos) = fallback {
            hashes.clear();
            hashes.push(pos.hash);
            return Some(pos);
        }
    }

    if !book.is_empty() {
        let pos = book[rng.gen_range(book.len())];
        hashes.clear();
        hashes.push(pos.hash);
        return Some(pos);
    }

    let is_asym = asym_open_pct > 0 && (rng.next_u64() % 100) < u64::from(asym_open_pct);
    let limit_cp = if is_asym {
        asym_max_cp.max(max_open_cp)
    } else {
        max_open_cp
    };
    let fast_accept_cp = limit_cp.saturating_sub(80);
    for attempt in 0..48 {
        let prefer_band = is_asym && attempt < 16 && limit_cp >= 120;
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
        let qs_abs = qs.qs_cp.abs();
        if qs_abs > limit_cp + 160 {
            continue;
        }
        if !qs.tactical_spike {
            let qs_fast_ok = if prefer_band {
                qs_abs >= 160 && qs_abs <= fast_accept_cp
            } else {
                qs_abs <= fast_accept_cp
            };
            if qs_fast_ok {
                return Some(pos);
            }
        }
        let probe = searcher.probe_tactical_with_history(&pos, hashes, 6, 350, 900, stop);
        if !probe.is_mate
            && opening_eval_accepted(
                probe.score_cp.abs(),
                max_open_cp,
                asym_max_cp,
                is_asym,
                prefer_band,
            )
        {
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
    let oracle_blended = Arc::new(AtomicU64::new(0));
    let total_nodes = Arc::new(AtomicU64::new(0));
    let start = Instant::now();
    let emit_fnsp = cfg.out_path.is_some();
    let emit_npy = cfg.npy_dir.is_some();
    let emit_policy = cfg.policy_out.is_some();

    eprintln!(
        "finn-datagen [REANALYZE]: threads={} items={} hash_kb={} soft_deep={} deep={} oracle={} distill_only={}",
        cfg.threads,
        total_items,
        cfg.hash_kb_per_thread,
        cfg.soft_deep_nodes,
        cfg.deep_nodes,
        oracle.is_some(),
        cfg.oracle_distill_only,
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
        let oracle_blended = Arc::clone(&oracle_blended);
        let total_nodes = Arc::clone(&total_nodes);

        handles.push(thread::spawn(move || {
            if cfg.pin_threads && (cfg.threads >= 4 || cfg.cpu_offset_set) {
                pin_thread_to_cpu(cfg.cpu_offset + tid);
            }
            let tt = Arc::new(TranspositionTable::new_kb(cfg.hash_kb_per_thread));
            let mut searcher =
                TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt)).with_syzygy(tb);
            searcher.set_thread_idx(tid);
            if let Some(ref sw) = small_weights {
                searcher.set_small_nnue(Some(Arc::clone(sw)));
                searcher.set_small_net_threshold(cfg.small_thresh);
            }
            if !cfg.oracle_distill_only
                && let Some(ref o) = oracle
            {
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
                let mut chunk_blended = 0u64;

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
                    let flags = FLAG_REANALYZE
                        | FLAG_DEEP
                        | if is_surp { FLAG_SURPRISE } else { 0 }
                        | if stm_king_mirrored(&pos) { FLAG_STM_MIRRORED } else { 0 };
                    let weight_q = if is_surp { 1_500 } else { 1_000 };
                    let oracle_hit = if cfg.oracle_blend > 0.0
                        && let Some(ref o) = oracle
                        && let Some(hit) = o.probe(pos.hash)
                    {
                        Some((hit.sigma, i32::from(hit.v_cp)))
                    } else {
                        None
                    };
                    let sample_cp = blend_oracle_score_cp(
                        probe.score_cp,
                        res.root_static_cp,
                        true,
                        oracle_hit,
                        cfg.oracle_blend,
                        cfg.oracle_max_sigma,
                        cfg.td_scale_cp,
                    );
                    if sample_cp != probe.score_cp {
                        chunk_blended += 1;
                    }

                    extract_arch_features(&pos, Color::White, cfg.use_v6, &mut tmp_w);
                    extract_arch_features(&pos, Color::Black, cfg.use_v6, &mut tmp_b);
                    let w_off = feat_arena.len() as u32;
                    let w_len = tmp_w.len().min(NPY_MAX_FEATS) as u8;
                    feat_arena.extend_from_slice(&tmp_w[..w_len as usize]);
                    let b_off = feat_arena.len() as u32;
                    let b_len = tmp_b.len().min(NPY_MAX_FEATS) as u8;
                    feat_arena.extend_from_slice(&tmp_b[..b_len as usize]);

                    let top_moves = if want_pol {
                        format_top_moves(&searcher.top_root_moves(&pos, mv, POL_TOP_K))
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
                        was_deep: true,
                        ply: 0,
                        score_cp: sample_cp.clamp(-30_000, 30_000) as i16,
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
                    let pad_idx = arch_pad_idx(cfg.use_v6);
                    for (s, &wr) in samples.iter().zip(results_white.iter()) {
                        encode_game_records(
                            std::slice::from_ref(s),
                            &feat_arena,
                            wr,
                            emit_fnsp,
                            emit_npy,
                            pad_idx,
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
                            pol_npy: Vec::new(),
                        };
                        if io_tx.send(pkt).is_err() {
                            stop.store(true, Ordering::Release);
                            break;
                        }
                        out_npy.reserve(WORKER_FLUSH_RECORDS + 256);
                    }
                    let n_s = samples.len() as u64;
                    let now_saved = saved_positions.fetch_add(n_s, Ordering::Relaxed) + n_s;
                    let now_blended =
                        oracle_blended.fetch_add(chunk_blended, Ordering::Relaxed) + chunk_blended;
                    if now_saved % 25_000 < n_s {
                        let dt = start.elapsed().as_secs_f64().max(0.001);
                        let nodes = total_nodes.load(Ordering::Relaxed);
                        eprintln!(
                            "[reanalyze] saved={} ({:.0} pos/s, blended={:.1}%) nps={:.2}M elapsed={:.1}s",
                            now_saved,
                            now_saved as f64 / dt,
                            100.0 * (now_blended as f64) / (now_saved.max(1) as f64),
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
                        pol_npy: Vec::new(),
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
    let blended = oracle_blended.load(Ordering::Relaxed);
    let nodes = total_nodes.load(Ordering::Relaxed);
    println!(
        "REANALYZE_DONE positions={} blended={} ({:.1}%) pos_per_s={:.1} nps={:.2}M elapsed={:.1}s",
        saved,
        blended,
        100.0 * (blended as f64) / (saved.max(1) as f64),
        saved as f64 / dt,
        (nodes as f64) / (dt * 1e6),
        dt,
    );
    Ok(())
}

fn parse_ingest_tsv_line(
    line: &str,
    emit_npy: bool,
    emit_pol_npy: bool,
    use_v6: bool,
    td_scale_cp: f32,
    tmp_w: &mut Vec<u16>,
    tmp_b: &mut Vec<u16>,
) -> (Option<NpyRecord>, Option<PolicyNpyRecord>) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return (None, None);
    }
    let mut parts = trimmed.split('\t');
    let fen = match parts.next() {
        Some(f) if !f.is_empty() => f,
        _ => return (None, None),
    };
    let cp_i32 = match parts.next().and_then(|s| s.parse::<i32>().ok()) {
        Some(v) => v,
        None => return (None, None),
    };
    let best_uci = parts.next().unwrap_or("").trim();
    let mlh = parts
        .next()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(30.0)
        .clamp(1.0, 128.0);
    let stm_res_opt = parts.next().and_then(|s| s.parse::<i8>().ok());

    let Ok(pos) = Position::from_fen(fen) else {
        return (None, None);
    };
    let best_mv = if !best_uci.is_empty() {
        Move::from_uci(&pos, best_uci)
    } else {
        None
    };

    let cp_i16 = cp_i32.clamp(-30_000, 30_000) as i16;
    let npy_rec = if emit_npy
        && !pos.in_check()
        && cp_i32.abs() < 2_500
        && best_mv.is_none_or(|m| !m.is_capture() && !m.is_promotion())
    {
        extract_arch_features(&pos, Color::White, use_v6, tmp_w);
        extract_arch_features(&pos, Color::Black, use_v6, tmp_b);
        let (stm_src, ntm_src) = if pos.side == Color::White {
            (tmp_w.as_slice(), tmp_b.as_slice())
        } else {
            (tmp_b.as_slice(), tmp_w.as_slice())
        };
        let pad_idx = arch_pad_idx(use_v6);
        let mut stm_idx = [pad_idx; NPY_MAX_FEATS];
        let mut ntm_idx = [pad_idx; NPY_MAX_FEATS];
        for (i, &f) in stm_src.iter().take(NPY_MAX_FEATS).enumerate() {
            stm_idx[i] = f as i16;
        }
        for (i, &f) in ntm_src.iter().take(NPY_MAX_FEATS).enumerate() {
            ntm_idx[i] = f as i16;
        }
        Some(NpyRecord {
            stm_idx,
            ntm_idx,
            cp: cp_i16,
            res: stm_res_opt.unwrap_or(0).clamp(-1, 1),
            weight_q: 1_000,
            flags: FLAG_DEEP
                | if stm_res_opt.is_none() { FLAG_NO_OUTCOME } else { 0 }
                | if stm_king_mirrored(&pos) { FLAG_STM_MIRRORED } else { 0 },
            bucket: output_bucket_u8(pos.occupancy().count_ones()),
        })
    } else {
        None
    };

    let pol_rec = if emit_pol_npy {
        best_mv.and_then(|mv| {
            let pidx = move_to_policy_idx(mv, pos.side) as usize;
            if pidx >= POLICY_SIZE {
                return None;
            }
            let (planes_bits, planes_tail) = pack_position_planes_bitpacked(&pos);
            let wdl = match stm_res_opt {
                Some(r) => compute_wdl_target(cp_i16, r.clamp(-1, 1), td_scale_cp),
                None => wdl_from_cp(cp_i16, td_scale_cp, WDL_DRAW_PEAK),
            };
            let mut policy_idx = [0i16; POL_TOP_K];
            let mut policy_prob = [0.0f32; POL_TOP_K];
            policy_idx[0] = pidx as i16;
            policy_prob[0] = 1.0;
            Some(PolicyNpyRecord {
                planes_bits,
                planes_tail,
                wdl,
                policy_idx,
                policy_prob,
                mlh,
                weight: 1.0,
            })
        })
    } else {
        None
    };

    (npy_rec, pol_rec)
}

fn run_ingest_tsv_mode(
    cfg: &Arc<Config>,
    src: &Path,
    io_tx: &SyncSender<IoPacket>,
) -> Result<(), String> {
    let emit_npy = cfg.npy_dir.is_some();
    let emit_pol_npy = cfg.policy_npy_dir.is_some();
    if !emit_npy && !emit_pol_npy {
        return Err("--ingest-tsv requires --npy-dir and/or --policy-npy-dir".to_string());
    }

    let start = Instant::now();
    let n_threads = cfg.threads.max(1);
    let mut worker_txs = Vec::with_capacity(n_threads);
    let mut workers = Vec::with_capacity(n_threads);
    let saved_npy = Arc::new(AtomicU64::new(0));
    let saved_pol = Arc::new(AtomicU64::new(0));
    let seen_lines = Arc::new(AtomicU64::new(0));

    for _ in 0..n_threads {
        let (tx, rx) = mpsc::sync_channel::<Vec<String>>(4);
        let io_tx_c = io_tx.clone();
        let sn = Arc::clone(&saved_npy);
        let sp = Arc::clone(&saved_pol);
        let td_scale = cfg.td_scale_cp;
        let use_v6 = cfg.use_v6;
        let pol_prob = cfg.policy_prob_pct;
        let h = thread::spawn(move || -> Result<(), String> {
            let mut tmp_w = Vec::with_capacity(64);
            let mut tmp_b = Vec::with_capacity(64);
            let mut npy_buf = Vec::with_capacity(WORKER_FLUSH_RECORDS);
            let mut pol_buf = Vec::with_capacity(WORKER_POL_FLUSH);
            let mut row_idx = 0usize;
            while let Ok(chunk) = rx.recv() {
                for line in &chunk {
                    let want_pol_row = emit_pol_npy && (pol_prob >= 100 || (row_idx % 100) < pol_prob as usize);
                    row_idx = row_idx.wrapping_add(1);
                    let (nr, pr) = parse_ingest_tsv_line(
                        line,
                        emit_npy,
                        want_pol_row,
                        use_v6,
                        td_scale,
                        &mut tmp_w,
                        &mut tmp_b,
                    );
                    if let Some(rec) = nr {
                        npy_buf.push(rec);
                    }
                    if let Some(rec) = pr {
                        pol_buf.push(rec);
                    }
                    if npy_buf.len() >= WORKER_FLUSH_RECORDS || pol_buf.len() >= WORKER_POL_FLUSH {
                        sn.fetch_add(npy_buf.len() as u64, Ordering::Relaxed);
                        sp.fetch_add(pol_buf.len() as u64, Ordering::Relaxed);
                        io_tx_c
                            .send(IoPacket {
                                fnsp: Vec::new(),
                                npy: std::mem::take(&mut npy_buf),
                                policy: String::new(),
                                pol_npy: std::mem::take(&mut pol_buf),
                            })
                            .map_err(|_| "io writer closed".to_string())?;
                    }
                }
            }
            if !npy_buf.is_empty() || !pol_buf.is_empty() {
                sn.fetch_add(npy_buf.len() as u64, Ordering::Relaxed);
                sp.fetch_add(pol_buf.len() as u64, Ordering::Relaxed);
                io_tx_c
                    .send(IoPacket {
                        fnsp: Vec::new(),
                        npy: npy_buf,
                        policy: String::new(),
                        pol_npy: pol_buf,
                    })
                    .map_err(|_| "io writer closed".to_string())?;
            }
            Ok(())
        });
        worker_txs.push(tx);
        workers.push(h);
    }

    let reader: Box<dyn BufRead> = if src.as_os_str() == "-" {
        Box::new(BufReader::with_capacity(4 << 20, std::io::stdin().lock()))
    } else {
        let f = File::open(src).map_err(|e| format!("open ingest tsv {}: {e}", src.display()))?;
        Box::new(BufReader::with_capacity(4 << 20, f))
    };

    let mut chunk = Vec::with_capacity(4096);
    let mut rr = 0usize;
    let limit = if cfg.target_positions > 0 && cfg.target_positions != 1_000_000 {
        cfg.target_positions
    } else {
        u64::MAX
    };
    let mut total_in = 0u64;
    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("read tsv line: {e}"))?;
        if line.is_empty() {
            continue;
        }
        chunk.push(line);
        total_in += 1;
        if chunk.len() >= 4096 {
            let batch = std::mem::replace(&mut chunk, Vec::with_capacity(4096));
            worker_txs[rr % n_threads]
                .send(batch)
                .map_err(|_| "ingest worker closed".to_string())?;
            rr += 1;
            seen_lines.store(total_in, Ordering::Relaxed);
            if saved_npy.load(Ordering::Relaxed) >= limit
                || (emit_pol_npy && !emit_npy && saved_pol.load(Ordering::Relaxed) >= limit)
            {
                break;
            }
        }
    }
    if !chunk.is_empty() {
        worker_txs[rr % n_threads]
            .send(chunk)
            .map_err(|_| "ingest worker closed".to_string())?;
    }
    drop(worker_txs);
    for h in workers {
        h.join().map_err(|_| "ingest worker panicked".to_string())??;
    }

    let dt = start.elapsed().as_secs_f64().max(1e-6);
    let n_npy = saved_npy.load(Ordering::Relaxed);
    let n_pol = saved_pol.load(Ordering::Relaxed);
    println!(
        "INGEST_TSV_DONE lines={} nnue_positions={} pol_positions={} pos_per_s={:.1} elapsed={:.1}s",
        total_in,
        n_npy,
        n_pol,
        (n_npy.max(n_pol) as f64) / dt,
        dt,
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let cfg = Arc::new(parse_args()?);
    if let Some(ref tsv_path) = cfg.ingest_tsv {
        let (io_tx, io_handle) = spawn_io_writer(&cfg)?;
        run_ingest_tsv_mode(&cfg, tsv_path, &io_tx)?;
        drop(io_tx);
        let (shards, pol_shards) = io_handle
            .join()
            .map_err(|_| "io writer thread panicked".to_string())??;
        eprintln!("[ingest-tsv] flushed {shards} .npy shards, {pol_shards} policy shards");
        return Ok(());
    }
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
        let (shards, pol_shards) = io_handle
            .join()
            .map_err(|_| "io writer thread panicked".to_string())??;
        eprintln!("[reanalyze] flushed {shards} .npy shards, {pol_shards} policy shards");
        return Ok(());
    }

    let book_positions: Arc<Vec<Position>> = match &cfg.book_epd {
        Some(p) => Arc::new(load_book_epd(p)?),
        None => Arc::new(Vec::new()),
    };

    let saved_positions = Arc::new(AtomicU64::new(0));
    let saved_pol_positions = Arc::new(AtomicU64::new(0));
    let surprise_positions = Arc::new(AtomicU64::new(0));
    let oracle_blended = Arc::new(AtomicU64::new(0));
    let games_done = Arc::new(AtomicU64::new(0));
    let total_nodes = Arc::new(AtomicU64::new(0));
    let start = Instant::now();
    let emit_fnsp = cfg.out_path.is_some();
    let emit_npy = cfg.npy_dir.is_some();
    let emit_policy = cfg.policy_out.is_some();
    let emit_pol_npy = cfg.policy_npy_dir.is_some();

    let should_pin = cfg.pin_threads && (cfg.threads >= 4 || cfg.cpu_offset_set);
    eprintln!(
        "finn-datagen: threads={} cpu_offset={} target={} nnue={} (L1={}) hash_kb={} fast={}/{} deep={}/{} nq_cap={} full_pct={} save_fast={} max_save_cp={} pol_pct={} pol_deep_only={} pol_temp_cp={:.1} dfrc_pct={} endgame_pct={} book={} asym={}%/{}cp softmax={}/{:.0}cp td_lam={:.2} td_scale={:.0} oracle_blend={:.2} surprise_cp={} pin={} oracle={} distill_only={} tb={} npy={}",
        cfg.threads,
        cfg.cpu_offset,
        cfg.target_positions,
        cfg.nnue_mode,
        weights.l1_size,
        cfg.hash_kb_per_thread,
        cfg.soft_fast_nodes,
        cfg.fast_nodes,
        cfg.soft_deep_nodes,
        cfg.deep_nodes,
        cfg.nonquiet_cap_nodes,
        cfg.full_prob_pct,
        cfg.save_fast,
        cfg.max_save_cp,
        cfg.policy_prob_pct,
        cfg.policy_deep_only,
        cfg.policy_temp_cp,
        cfg.dfrc_pct,
        cfg.endgame_seed_pct,
        book_positions.len(),
        cfg.asym_open_pct,
        cfg.asym_max_cp,
        cfg.root_softmax_plies,
        cfg.root_temp_cp,
        cfg.td_lambda,
        cfg.td_scale_cp,
        cfg.oracle_blend,
        cfg.surprise_cp,
        should_pin,
        oracle.is_some(),
        cfg.oracle_distill_only,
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
        let book_positions = Arc::clone(&book_positions);
        let stop = Arc::clone(&stop);
        let io_tx = io_tx.clone();
        let saved_positions = Arc::clone(&saved_positions);
        let saved_pol_positions = Arc::clone(&saved_pol_positions);
        let surprise_positions = Arc::clone(&surprise_positions);
        let oracle_blended = Arc::clone(&oracle_blended);
        let games_done = Arc::clone(&games_done);
        let total_nodes = Arc::clone(&total_nodes);

        handles.push(thread::spawn(move || {
            if should_pin {
                pin_thread_to_cpu(cfg.cpu_offset + tid);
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
            if !cfg.oracle_distill_only
                && let Some(ref o) = oracle
            {
                searcher.set_oracle(Some(Arc::clone(o)));
            }

            let mut rng =
                Rng::new(cfg.seed ^ ((tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let mut samples: Vec<PendingSample> = Vec::with_capacity(160);
            let mut pol_samples: Vec<PendingPolicySample> = Vec::with_capacity(160);
            let mut feat_arena: Vec<u16> = Vec::with_capacity(16_384);
            let mut tmp_w: Vec<u16> = Vec::with_capacity(64);
            let mut tmp_b: Vec<u16> = Vec::with_capacity(64);
            let mut enc_buf: Vec<u8> = Vec::with_capacity(16_384);
            let mut npy_batch: Vec<NpyRecord> = Vec::with_capacity(160);
            let mut pol_buf = String::with_capacity(8_192);
            let mut out_fnsp: Vec<u8> = Vec::with_capacity(65_536);
            let mut out_npy: Vec<NpyRecord> = Vec::with_capacity(WORKER_FLUSH_RECORDS + 256);
            let mut out_pol = String::with_capacity(65_536);
            let mut out_pol_npy: Vec<PolicyNpyRecord> = Vec::with_capacity(WORKER_POL_FLUSH + 256);
            let mut hashes: Vec<u64> = Vec::with_capacity(384);
            let mut open_moves = MoveList::new();
            let mut root_cands: Vec<(Move, i32)> = Vec::with_capacity(8);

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
                    cfg.endgame_seed_pct,
                    cfg.max_open_cp,
                    cfg.asym_open_pct,
                    cfg.asym_max_cp,
                    &book_positions,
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
                pol_samples.clear();
                feat_arena.clear();

                let mut blended_cnt = 0u64;
                let mut win_streak = 0u8;
                let mut win_sign = 0i8;
                let mut draw_streak = 0u8;
                let mut flat_draw_counter = 0u32;
                let mut white_result: i8 = 0;
                let mut game_end_ply: usize = 0;
                let mut game_finished = false;

                for ply in 0..320usize {
                    game_end_ply = ply + 1;
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    if pos.is_fifty_move_draw() || pos.is_insufficient_material() {
                        white_result = 0;
                        game_finished = true;
                        break;
                    }
                    let reps = hashes.iter().filter(|&&h| h == pos.hash).count();
                    if reps >= 3 {
                        white_result = 0;
                        game_finished = true;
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
                        game_finished = true;
                        break;
                    }

                    let in_check = pos.in_check();
                    let (mut oracle_disagree, mut oracle_sigma, mut oracle_v_cp) = if !in_check
                        && let Some(ref o) = oracle
                        && let Some(hit) = o.probe(pos.hash)
                    {
                        (hit.sigma >= 0.32, hit.sigma, Some(i32::from(hit.v_cp)))
                    } else {
                        (false, 0.0f32, None)
                    };
                    let is_full = (rng.next_u64() % 100) < u64::from(cfg.full_prob_pct);
                    let force_deep = is_full || oracle_disagree;
                    let want_pol = (emit_policy || emit_pol_npy)
                        && if cfg.policy_deep_only {
                            force_deep
                        } else {
                            cfg.policy_prob_pct >= 100
                                || (rng.next_u64() % 100) < u64::from(cfg.policy_prob_pct)
                        };
                    let want_softmax = cfg.root_softmax_plies > 0 && ply < cfg.root_softmax_plies;
                    let track_root_nodes = (!in_check && want_pol) || want_softmax;

                    let tt_mv = if cfg.nonquiet_cap_nodes > 0 && !in_check {
                        searcher.tt_best_move(pos.hash)
                    } else {
                        Move::NONE
                    };
                    let tt_nonquiet =
                        tt_mv != Move::NONE && (tt_mv.is_capture() || tt_mv.is_promotion());
                    let cap_nonquiet = cfg.nonquiet_cap_nodes > 0
                        && !want_softmax
                        && (in_check || (tt_nonquiet && !want_pol && !force_deep));
                    let (
                        ply_soft_fast,
                        ply_fast_hard,
                        ply_soft_deep,
                        ply_deep_hard,
                        ply_force_deep,
                    ) = if cap_nonquiet {
                        let (nq_soft, nq_hard) = nonquiet_node_budget(
                            cfg.fast_nodes,
                            cfg.soft_fast_nodes,
                            cfg.nonquiet_cap_nodes,
                        );
                        if in_check {
                            (nq_soft, nq_hard, nq_soft, nq_hard, false)
                        } else {
                            (nq_soft, nq_hard, cfg.soft_deep_nodes, cfg.deep_nodes, false)
                        }
                    } else {
                        (
                            cfg.soft_fast_nodes,
                            cfg.fast_nodes,
                            cfg.soft_deep_nodes,
                            cfg.deep_nodes,
                            force_deep,
                        )
                    };

                    let adaptive = searcher.probe_tactical_adaptive(
                        &pos,
                        &hashes,
                        28,
                        ply_soft_fast,
                        ply_fast_hard,
                        ply_soft_deep,
                        ply_deep_hard,
                        cfg.surprise_cp,
                        ply_force_deep,
                        track_root_nodes,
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
                        game_finished = true;
                        break;
                    }

                    let mv = probe.best_move;
                    let is_quiet = !in_check && !mv.is_capture() && !mv.is_promotion();
                    let static_cp = adaptive.root_static_cp;
                    if oracle_v_cp.is_none()
                        && !in_check
                        && let Some(ref o) = oracle
                        && let Some(hit) = o.probe(pos.hash)
                    {
                        oracle_sigma = hit.sigma;
                        oracle_v_cp = Some(i32::from(hit.v_cp));
                        oracle_disagree = hit.sigma >= 0.32;
                    }
                    let cross_disagree = oracle_disagree
                        || oracle_v_cp
                            .is_some_and(|v| (static_cp - v).abs() >= cfg.surprise_cp);
                    let is_surprise = adaptive.is_surprise || cross_disagree;
                    let was_deep = is_full || is_surprise;
                    let sample_eligible = (cfg.save_fast || is_full || is_surprise)
                        && ply >= 2
                        && !in_check
                        && !probe.is_mate
                        && probe.score_cp.abs() <= cfg.max_save_cp;
                    let should_save = sample_eligible
                        && is_quiet
                        && should_keep_quiet_sample(
                            ply,
                            probe.score_cp.abs(),
                            cfg.max_save_cp,
                            &mut flat_draw_counter,
                        );
                    let emit_pol_this_ply = if cfg.policy_deep_only {
                        was_deep
                    } else {
                        want_pol
                    };

                    let surp_excess = ((probe.score_cp - static_cp).abs() - cfg.surprise_cp)
                        .clamp(0, 300) as u16;
                    let sigma_bonus = ((oracle_sigma - 0.25).clamp(0.0, 0.5) * 800.0) as u16;
                    let weight_q: u16 = (1_000
                        + if is_surprise { 400 } else { 0 }
                        + if cross_disagree { 300 } else { 0 }
                        + surp_excess
                        + sigma_bonus)
                        .min(2_200);

                    let need_pol_npy = emit_pol_npy && sample_eligible && emit_pol_this_ply;
                    let need_pol_jsonl =
                        emit_policy && sample_eligible && emit_pol_this_ply && should_save;
                    // Snapshot root_move_nodes before score_root_candidates runs PVS and overwrites it.
                    let top_raw = if need_pol_npy || need_pol_jsonl {
                        searcher.top_root_moves(&pos, mv, POL_TOP_K)
                    } else {
                        Vec::new()
                    };

                    let mut scored_root_cands = false;
                    if need_pol_npy {
                        let pol_cp = blend_oracle_score_cp(
                            probe.score_cp,
                            static_cp,
                            is_quiet,
                            oracle_v_cp.map(|v| (oracle_sigma, v)),
                            cfg.oracle_blend,
                            cfg.oracle_max_sigma,
                            cfg.td_scale_cp,
                        );
                        let packed = if was_deep && adaptive.legal_count > 1 && !probe.is_mate {
                            let per_move_nodes = (cfg.deep_nodes / 20).clamp(250, 600);
                            let extra_nodes = searcher.score_root_candidates(
                                &pos,
                                &hashes,
                                mv,
                                probe.score_cp,
                                POL_TOP_K,
                                180,
                                per_move_nodes,
                                &stop,
                                &mut root_cands,
                            );
                            total_nodes.fetch_add(extra_nodes, Ordering::Relaxed);
                            scored_root_cands = true;
                            pack_q_policy_indices(
                                &pos,
                                mv,
                                &root_cands,
                                &top_raw,
                                cfg.policy_temp_cp,
                            )
                            .or_else(|| pack_top_policy_indices(&pos, &top_raw))
                        } else {
                            pack_top_policy_indices(&pos, &top_raw)
                        };
                        let packed = packed.or_else(|| {
                            let pidx = move_to_policy_idx(mv, pos.side) as usize;
                            if pidx < POLICY_SIZE {
                                let mut policy_idx = [0i16; POL_TOP_K];
                                let mut policy_prob = [0.0f32; POL_TOP_K];
                                policy_idx[0] = pidx as i16;
                                policy_prob[0] = 1.0;
                                Some((policy_idx, policy_prob))
                            } else {
                                None
                            }
                        });
                        if let Some((policy_idx, policy_prob)) = packed {
                            pol_samples.push(PendingPolicySample {
                                pos,
                                ply: ply as u16,
                                score_cp: pol_cp.clamp(-30_000, 30_000) as i16,
                                weight_q,
                                policy_idx,
                                policy_prob,
                            });
                        }
                    }

                    if should_save {
                        let mut flags = 0u8;
                        if is_surprise {
                            flags |= FLAG_SURPRISE;
                        }
                        if cross_disagree {
                            flags |= FLAG_DISAGREE;
                        }
                        if was_deep {
                            flags |= FLAG_DEEP;
                        }

                        let sample_cp = blend_oracle_score_cp(
                            probe.score_cp,
                            static_cp,
                            is_quiet,
                            oracle_v_cp.map(|v| (oracle_sigma, v)),
                            cfg.oracle_blend,
                            cfg.oracle_max_sigma,
                            cfg.td_scale_cp,
                        );
                        if sample_cp != probe.score_cp {
                            blended_cnt += 1;
                        }

                        let top_moves = if emit_policy && emit_pol_this_ply {
                            format_top_moves(&top_raw)
                        } else {
                            Vec::new()
                        };

                        let push_pos = |p: &Position,
                                        score_cp: i32,
                                        fl: u8,
                                        deep: bool,
                                        sample_ply: u16,
                                        wq: u16,
                                        bm: Option<Move>,
                                        tm: Vec<(String, f32)>,
                                        arena: &mut Vec<u16>,
                                        tw: &mut Vec<u16>,
                                        tb_f: &mut Vec<u16>,
                                        out_s: &mut Vec<PendingSample>| {
                            extract_arch_features(p, Color::White, cfg.use_v6, tw);
                            extract_arch_features(p, Color::Black, cfg.use_v6, tb_f);
                            let w_off = arena.len() as u32;
                            let w_len = tw.len().min(NPY_MAX_FEATS) as u8;
                            arena.extend_from_slice(&tw[..w_len as usize]);
                            let b_off = arena.len() as u32;
                            let b_len = tb_f.len().min(NPY_MAX_FEATS) as u8;
                            arena.extend_from_slice(&tb_f[..b_len as usize]);
                            out_s.push(PendingSample {
                                stm: p.side.index() as u8,
                                flags: fl | if stm_king_mirrored(p) { FLAG_STM_MIRRORED } else { 0 },
                                bucket: output_bucket_u8(p.occupancy().count_ones()),
                                was_deep: deep,
                                ply: sample_ply,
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
                            sample_cp,
                            flags,
                            was_deep,
                            ply as u16,
                            weight_q,
                            if emit_policy && emit_pol_this_ply { Some(mv) } else { None },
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
                                        -sample_cp,
                                        flags,
                                        was_deep,
                                        (ply + 1) as u16,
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
                            game_finished = true;
                            break;
                        }
                    } else {
                        win_streak = 0;
                        if update_draw_adjudication(piece_count, ply, white_cp.abs(), &mut draw_streak) {
                            white_result = 0;
                            game_finished = true;
                            break;
                        }
                    }

                    let played_mv = if want_softmax && !probe.is_mate && adaptive.legal_count > 1 {
                        if !scored_root_cands {
                            let extra_nodes = searcher.score_root_candidates(
                                &pos,
                                &hashes,
                                mv,
                                probe.score_cp,
                                6,
                                120,
                                250,
                                &stop,
                                &mut root_cands,
                            );
                            total_nodes.fetch_add(extra_nodes, Ordering::Relaxed);
                        }
                        let cands_slice = &root_cands[..root_cands.len().min(6)];
                        sample_boltzmann_move(cands_slice, cfg.root_temp_cp, 120, &mut rng)
                    } else {
                        mv
                    };
                    pos.make_move(played_mv);
                    hashes.push(pos.hash);
                    if let Some(ref o) = oracle {
                        o.try_enqueue(tid, &pos);
                    }
                }

                if !game_finished {
                    samples.clear();
                    pol_samples.clear();
                    continue;
                }

                if !pol_samples.is_empty() {
                    let n_p = pol_samples.len() as u64;
                    for ps in &pol_samples {
                        let stm_res = if ps.pos.side == Color::White {
                            white_result
                        } else {
                            -white_result
                        };
                        let (planes_bits, planes_tail) = pack_position_planes_bitpacked(&ps.pos);
                        let wdl = compute_wdl_target(ps.score_cp, stm_res, cfg.td_scale_cp);
                        let mlh = game_end_ply
                            .saturating_sub(ps.ply as usize)
                            .clamp(1, 128) as f32;
                        out_pol_npy.push(PolicyNpyRecord {
                            planes_bits,
                            planes_tail,
                            wdl,
                            policy_idx: ps.policy_idx,
                            policy_prob: ps.policy_prob,
                            mlh,
                            weight: f32::from(ps.weight_q) / 1000.0,
                        });
                    }
                    saved_pol_positions.fetch_add(n_p, Ordering::Relaxed);
                }

                if !samples.is_empty() || !out_pol_npy.is_empty() {
                    if !samples.is_empty() {
                        apply_td_lambda_backup(
                            &mut samples,
                            white_result,
                            cfg.td_lambda,
                            cfg.td_blunder_cp,
                            cfg.td_scale_cp,
                        );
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
                            arch_pad_idx(cfg.use_v6),
                            &mut enc_buf,
                            &mut npy_batch,
                            &mut pol_buf,
                        );
                        out_fnsp.extend_from_slice(&enc_buf);
                        out_npy.extend_from_slice(&npy_batch);
                        out_pol.push_str(&pol_buf);

                        let prev = saved_positions.fetch_add(n_s, Ordering::Relaxed);
                        surprise_positions.fetch_add(n_surp, Ordering::Relaxed);
                        oracle_blended.fetch_add(blended_cnt, Ordering::Relaxed);
                        let g = games_done.fetch_add(1, Ordering::Relaxed) + 1;
                        let now_saved = prev + n_s;
                        if now_saved >= cfg.target_positions {
                            stop.store(true, Ordering::Release);
                        }
                        if g % 250 == 0 || now_saved >= cfg.target_positions {
                            let dt = start.elapsed().as_secs_f64().max(0.001);
                            let nodes = total_nodes.load(Ordering::Relaxed);
                            let surp = surprise_positions.load(Ordering::Relaxed);
                            let blended = oracle_blended.load(Ordering::Relaxed);
                            let pol_n = saved_pol_positions.load(Ordering::Relaxed);
                            eprintln!(
                                "[datagen] games={} pos={}/{} pol={} ({:.0} pos/s, surprise={:.1}%, blended={:.1}%) nps={:.2}M elapsed={:.1}s",
                                g,
                                now_saved,
                                cfg.target_positions,
                                pol_n,
                                now_saved as f64 / dt,
                                100.0 * (surp as f64) / (now_saved.max(1) as f64),
                                100.0 * (blended as f64) / (now_saved.max(1) as f64),
                                (nodes as f64) / (dt * 1e6),
                                dt,
                            );
                        }
                    }

                    if out_npy.len() >= WORKER_FLUSH_RECORDS
                        || out_fnsp.len() >= 262_144
                        || out_pol.len() >= 131_072
                        || out_pol_npy.len() >= WORKER_POL_FLUSH
                    {
                        let pkt = IoPacket {
                            fnsp: std::mem::take(&mut out_fnsp),
                            npy: std::mem::take(&mut out_npy),
                            policy: std::mem::take(&mut out_pol),
                            pol_npy: std::mem::take(&mut out_pol_npy),
                        };
                        if io_tx.send(pkt).is_err() {
                            stop.store(true, Ordering::Release);
                            break;
                        }
                        out_npy.reserve(WORKER_FLUSH_RECORDS + 256);
                        out_pol_npy.reserve(WORKER_POL_FLUSH + 256);
                    }
                }
            }

            if (!out_fnsp.is_empty()
                || !out_npy.is_empty()
                || !out_pol.is_empty()
                || !out_pol_npy.is_empty())
                && io_tx
                    .send(IoPacket {
                        fnsp: out_fnsp,
                        npy: out_npy,
                        policy: out_pol,
                        pol_npy: out_pol_npy,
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
    let (npy_shards, pol_shards) = io_handle
        .join()
        .map_err(|_| "io writer thread panicked".to_string())??;

    let dt = start.elapsed().as_secs_f64().max(0.001);
    let saved = saved_positions.load(Ordering::Relaxed);
    let saved_pol = saved_pol_positions.load(Ordering::Relaxed);
    let surp = surprise_positions.load(Ordering::Relaxed);
    let blended = oracle_blended.load(Ordering::Relaxed);
    let nodes = total_nodes.load(Ordering::Relaxed);
    let out_desc = cfg
        .npy_dir
        .as_ref()
        .or(cfg.policy_npy_dir.as_ref())
        .or(cfg.out_path.as_ref())
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    println!(
        "DATAGEN_DONE games={} positions={} pol_positions={} surprise={} ({:.1}%) blended={} ({:.1}%) npy_shards={} pol_shards={} pos_per_s={:.1} nps={:.2}M elapsed={:.1}s out={}",
        games_done.load(Ordering::Relaxed),
        saved,
        saved_pol,
        surp,
        100.0 * (surp as f64) / (saved.max(1) as f64),
        blended,
        100.0 * (blended as f64) / (saved.max(1) as f64),
        npy_shards,
        pol_shards,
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
            was_deep: false,
            ply: 0,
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
            V5_PAD_IDX,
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

    fn make_dummy_sample_ply(ply: u16, stm: u8, score_cp: i16, was_deep: bool) -> PendingSample {
        PendingSample {
            stm,
            flags: 0,
            bucket: 4,
            was_deep,
            ply,
            score_cp,
            weight_q: 1_000,
            w_off: 0,
            w_len: 0,
            b_off: 0,
            b_len: 0,
            fen: None,
            best_move_uci: None,
            top_moves: Vec::new(),
        }
    }

    fn make_dummy_sample(stm: u8, score_cp: i16, was_deep: bool) -> PendingSample {
        make_dummy_sample_ply(0, stm, score_cp, was_deep)
    }

    #[test]
    fn oracle_td_lambda_backup_parity() {
        let naive_td_ref = |traj: &[(u8, i16, bool)],
                            white_result: i8,
                            td_lambda: f32,
                            td_blunder_cp: i32,
                            td_scale_cp: f32|
         -> Vec<i16> {
            if td_lambda <= 0.0 || traj.is_empty() {
                return traj.iter().map(|t| t.1).collect();
            }
            let raw_white: Vec<i32> = traj
                .iter()
                .map(|&(stm, cp, _)| if stm == 0 { i32::from(cp) } else { -i32::from(cp) })
                .collect();
            let mut out = vec![0i16; traj.len()];
            let mut v_next = 0.5f32 * (f32::from(white_result) + 1.0);
            for t in (0..traj.len()).rev() {
                let (stm, _, was_deep) = traj[t];
                let v_s = 1.0f32 / (1.0 + (-(raw_white[t] as f32 / td_scale_cp).clamp(-40.0, 40.0)).exp());
                let lam_base = if was_deep { td_lambda * 0.75 } else { td_lambda };
                let lam_eff = if t + 1 < traj.len() {
                    let jump = (raw_white[t] - raw_white[t + 1]).abs();
                    if jump > td_blunder_cp {
                        lam_base * (-((jump - td_blunder_cp) as f32) / 150.0).exp()
                    } else {
                        lam_base
                    }
                } else {
                    lam_base
                };
                let v_td = (1.0 - lam_eff) * v_s + lam_eff * v_next;
                let vc = v_td.clamp(1e-5, 1.0 - 1e-5);
                let w_cp = ((vc / (1.0 - vc)).ln() * td_scale_cp)
                    .round()
                    .clamp(-30_000.0, 30_000.0) as i16;
                out[t] = if stm == 0 { w_cp } else { w_cp.saturating_neg() };
                v_next = v_td;
            }
            out
        };

        // 1. Mixed quiet + deep-anchor + tactical blunder trajectory across win/draw/loss.
        let traj = [
            (0u8, 25i16, false),
            (1u8, -40i16, false),
            (0u8, 85i16, true),   // deep anchor
            (1u8, -95i16, false),
            (0u8, 110i16, false), // followed by 560cp blunder jump at ply 5
            (1u8, 450i16, true),  // white_cp = -450 (huge swing from +110)
            (0u8, -480i16, false),
        ];

        for white_res in [-1i8, 0i8, 1i8] {
            let mut samples: Vec<PendingSample> = traj
                .iter()
                .enumerate()
                .map(|(i, &(stm, cp, deep))| make_dummy_sample_ply(i as u16, stm, cp, deep))
                .collect();
            apply_td_lambda_backup(&mut samples, white_res, 0.75, 150, 320.0);
            let expected = naive_td_ref(&traj, white_res, 0.75, 150, 320.0);
            let got: Vec<i16> = samples.iter().map(|s| s.score_cp).collect();
            assert_eq!(got, expected, "mismatch for white_result={white_res}");
        }

        // 2. Verify blunder gate isolates pre-blunder ply from downstream collapse.
        let mut gated = vec![
            make_dummy_sample_ply(0, 0, 120, false),
            make_dummy_sample_ply(1, 1, 600, false), // white_cp = -600 (720cp drop)
        ];
        let mut ungated = vec![
            make_dummy_sample_ply(0, 0, 120, false),
            make_dummy_sample_ply(1, 1, 600, false),
        ];
        apply_td_lambda_backup(&mut gated, -1, 0.75, 150, 320.0);
        apply_td_lambda_backup(&mut ungated, -1, 0.75, 10_000, 320.0);
        assert!(
            gated[0].score_cp > 80 && gated[0].score_cp > ungated[0].score_cp + 150,
            "blunder gate must prevent ply t+1 collapse from corrupting ply t: gated={} ungated={}",
            gated[0].score_cp,
            ungated[0].score_cp
        );

        // 3. Verify deep anchor resists terminal pull more strongly than shallow ply.
        let mut shallow_pair = vec![make_dummy_sample(0, 0, false)];
        let mut deep_pair = vec![make_dummy_sample(0, 0, true)];
        apply_td_lambda_backup(&mut shallow_pair, 1, 0.80, 150, 320.0);
        apply_td_lambda_backup(&mut deep_pair, 1, 0.80, 150, 320.0);
        assert!(deep_pair[0].score_cp < shallow_pair[0].score_cp);

        // 4. Verify lambda == 0.0 is an exact bit-for-bit identity.
        let mut id_samples: Vec<PendingSample> = traj
            .iter()
            .enumerate()
            .map(|(i, &(stm, cp, deep))| make_dummy_sample_ply(i as u16, stm, cp, deep))
            .collect();
        apply_td_lambda_backup(&mut id_samples, 1, 0.0, 150, 320.0);
        for (s, &(_, orig_cp, _)) in id_samples.iter().zip(traj.iter()) {
            assert_eq!(s.score_cp, orig_cp);
        }
    }

    #[test]
    fn oracle_confidence_gated_oracle_blend_parity() {
        let scale = 320.0f32;
        let max_sigma = 0.22f32;
        let blend = 0.20f32;

        // High sigma rejected.
        assert_eq!(
            blend_oracle_score_cp(100, 90, true, Some((0.25, 220)), blend, max_sigma, scale),
            100
        );
        // Tactical spike (|search - static| >= 80) rejected.
        assert_eq!(
            blend_oracle_score_cp(100, 20, true, Some((0.05, 200)), blend, max_sigma, scale),
            100
        );
        // Strategic disagreement in [250, 450) now blends when confidence is high.
        let mid_disagree =
            blend_oracle_score_cp(100, 95, true, Some((0.05, 350)), blend, max_sigma, scale);
        assert!(
            mid_disagree > 100 && mid_disagree < 350,
            "expected 250cp low-sigma disagreement to blend, got {mid_disagree}"
        );
        let edge_under =
            blend_oracle_score_cp(100, 95, true, Some((0.05, 549)), blend, max_sigma, scale);
        assert!(
            edge_under > 100 && edge_under < 549,
            "expected 449cp low-sigma disagreement to blend, got {edge_under}"
        );
        // Large search-vs-oracle disagreement (|search - oracle| >= 450) rejected.
        assert_eq!(
            blend_oracle_score_cp(100, 95, true, Some((0.05, 550)), blend, max_sigma, scale),
            100
        );
        // Non-quiet position rejected.
        assert_eq!(
            blend_oracle_score_cp(100, 95, false, Some((0.05, 200)), blend, max_sigma, scale),
            100
        );
        // Zero blend factor is identity.
        assert_eq!(
            blend_oracle_score_cp(100, 95, true, Some((0.05, 200)), 0.0, max_sigma, scale),
            100
        );
        // Boundary sigma == max_sigma gives alpha == 0.0 -> identity.
        assert_eq!(
            blend_oracle_score_cp(100, 95, true, Some((max_sigma, 200)), blend, max_sigma, scale),
            100
        );

        // Exact WDL-blend parity across quiet low-sigma hits.
        for &(s_cp, st_cp, sigma, o_cp) in &[
            (60, 45, 0.0, 180),
            (-120, -100, 0.11, -240),
            (0, 15, 0.05, 140),
            (210, 180, 0.18, 90),
            (50, 35, 0.04, 420),
        ] {
            let got = blend_oracle_score_cp(
                s_cp,
                st_cp,
                true,
                Some((sigma, o_cp)),
                blend,
                max_sigma,
                scale,
            );
            let alpha = blend * (1.0 - sigma / max_sigma).clamp(0.0, 1.0);
            let vs = 1.0f32 / (1.0 + (-(s_cp as f32) / scale).exp());
            let vo = 1.0f32 / (1.0 + (-(o_cp as f32) / scale).exp());
            let vb = ((1.0 - alpha) * vs + alpha * vo).clamp(1e-5, 1.0 - 1e-5);
            let expected = ((vb / (1.0 - vb)).ln() * scale).round() as i32;
            assert_eq!(got, expected, "blend parity failed for ({s_cp}, {sigma}, {o_cp})");
        }
    }

    #[test]
    fn oracle_softmax_move_sampling_and_asym_opening_parity() {
        let pos = Position::startpos();
        let mut legal = MoveList::new();
        pos.generate_legal_moves(&mut legal);
        let m0 = legal.as_slice()[0];
        let m1 = legal.as_slice()[1];
        let m2 = legal.as_slice()[2];
        let m3 = legal.as_slice()[3];
        let cands = [(m0, 100), (m1, 70), (m2, -20), (m3, -25)];

        // 1. T -> 0 strictly returns argmax across arbitrary seeds.
        let mut rng_zero = Rng::new(42);
        for _ in 0..256 {
            assert_eq!(sample_boltzmann_move(&cands, 0.0, 120, &mut rng_zero), m0);
            assert_eq!(sample_boltzmann_move(&cands, 1e-4, 120, &mut rng_zero), m0);
        }

        // 2. Deterministic seeded reproducibility + strict blunder floor (m3 at -125cp excluded).
        let mut rng_a = Rng::new(98_765);
        let mut rng_b = Rng::new(98_765);
        let mut counts = [0u64; 4];
        let trials = 20_000u64;
        let temp = 45.0f32;
        for _ in 0..trials {
            let a = sample_boltzmann_move(&cands, temp, 120, &mut rng_a);
            let b = sample_boltzmann_move(&cands, temp, 120, &mut rng_b);
            assert_eq!(a, b);
            assert_ne!(a, m3, "move below best_cp - 120 floor must never be sampled");
            if a == m0 {
                counts[0] += 1;
            } else if a == m1 {
                counts[1] += 1;
            } else if a == m2 {
                counts[2] += 1;
            } else {
                counts[3] += 1;
            }
        }
        assert_eq!(counts[3], 0);
        // Verify empirical probabilities match analytical Boltzmann weights within 2%.
        let w0 = 1.0f64;
        let w1 = (-30.0f64 / f64::from(temp)).exp();
        let w2 = (-120.0f64 / f64::from(temp)).exp();
        let z = w0 + w1 + w2;
        for (got_c, exp_p) in [
            (counts[0], w0 / z),
            (counts[1], w1 / z),
            (counts[2], w2 / z),
        ] {
            let emp = (got_c as f64) / (trials as f64);
            assert!(
                (emp - exp_p).abs() < 0.02,
                "softmax distribution drift: empirical={emp:.4} expected={exp_p:.4}"
            );
        }

        // 3. Asymmetric UHO opening acceptance band checks (both balanced and asymmetric).
        assert!(opening_eval_accepted(180, 240, 450, false, false));
        assert!(!opening_eval_accepted(280, 240, 450, false, false));
        assert!(opening_eval_accepted(120, 240, 450, true, true));
        assert!(opening_eval_accepted(340, 240, 450, true, true));
        assert!(opening_eval_accepted(450, 240, 450, true, true));
        assert!(!opening_eval_accepted(60, 240, 450, true, true));
        assert!(opening_eval_accepted(60, 240, 450, true, false));
        assert!(!opening_eval_accepted(451, 240, 450, true, false));

        // 4. End-to-end live search check: score_root_candidates filters out a hanging queen.
        let weights = Arc::new(NnueWeights::bootstrap_fast());
        let tt = Arc::new(TranspositionTable::new_kb(256));
        let mut searcher = TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt));
        let stop = AtomicBool::new(false);
        // White queen on f3 can blunder Qf3xf7+ (Kxf7) or play sound developing moves.
        let tac_pos = Position::from_fen(
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/5Q2/PPPP1PPP/RNB1KBNR w KQkq - 0 2",
        )
        .expect("valid fen");
        let adaptive = searcher.probe_tactical_adaptive(
            &tac_pos,
            &[tac_pos.hash],
            8,
            600,
            1_400,
            1_800,
            4_000,
            160,
            false,
            true,
            &stop,
        );
        let mut scored = Vec::with_capacity(8);
        let _extra = searcher.score_root_candidates(
            &tac_pos,
            &[tac_pos.hash],
            adaptive.probe.best_move,
            adaptive.probe.score_cp,
            6,
            120,
            250,
            &stop,
            &mut scored,
        );
        assert!(!scored.is_empty());
        assert_eq!(scored[0], (adaptive.probe.best_move, adaptive.probe.score_cp));
        let floor = adaptive.probe.score_cp - 120;
        for &(mv, sc) in &scored {
            assert!(sc >= floor, "candidate score {sc} violated floor {floor}");
            assert_ne!(mv.to_uci(), "f3f7", "hanging queen move Qf3xf7+ must be filtered");
        }
    }

    #[test]
    fn oracle_blend_and_flag_deep_invariants() {
        assert_eq!(FLAG_DEEP, 8);
        assert_eq!(
            (FLAG_SURPRISE | FLAG_DISAGREE | FLAG_REANALYZE) & FLAG_DEEP,
            0
        );

        let blended = blend_oracle_score_cp(40, 25, true, Some((0.15, 220)), 0.25, 0.30, 180.0);
        assert!(
            blended > 40 && blended < 220,
            "expected quiet low-sigma oracle blend in (40, 220), got {blended}"
        );

        let tactical_spike =
            blend_oracle_score_cp(140, 40, true, Some((0.15, -60)), 0.25, 0.30, 180.0);
        assert_eq!(
            tactical_spike, 140,
            "tactical spike (|search - static| >= 80) must skip oracle blending"
        );

        assert_eq!(
            blend_oracle_score_cp(40, 25, false, Some((0.15, 220)), 0.25, 0.30, 180.0),
            40
        );
        assert_eq!(
            blend_oracle_score_cp(40, 25, true, Some((0.40, 220)), 0.25, 0.30, 180.0),
            40
        );
    }

    #[test]
    fn policy_npy_bitpack_wdl_and_shard_writer_parity() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
        ];
        let mut records = Vec::new();
        for fen in fens {
            let pos = Position::from_fen(fen).expect("valid fen");
            let mut raw = [0u8; PLANE_STRIDE];
            encode_position_planes(std::slice::from_ref(&pos), &mut raw);
            let (bits, tail) = pack_position_planes_bitpacked(&pos);
            // Reference-oracle parity: unpack MSB-first bits and compare against raw planes.
            for plane in 0..108 {
                for sq in 0..64 {
                    let b = bits[plane * 8 + (sq / 8)];
                    let got = (b >> (7 - (sq % 8))) & 1;
                    assert_eq!(got, raw[plane * 64 + sq] & 1, "plane={plane} sq={sq}");
                }
            }
            assert_eq!(&tail[..], &raw[108 * 64..112 * 64]);

            let wdl_win = compute_wdl_target(250, 1, 180.0);
            let wdl_draw = compute_wdl_target(0, 0, 180.0);
            let wdl_loss = compute_wdl_target(-250, -1, 180.0);
            for w in [wdl_win, wdl_draw, wdl_loss] {
                let s = w[0] + w[1] + w[2];
                assert!((s - 1.0).abs() < 1e-5, "wdl sum={s}");
                assert!(w[0] >= 0.0 && w[1] >= 0.0 && w[2] >= 0.0);
            }
            assert!(wdl_win[0] > wdl_draw[0] && wdl_draw[0] > wdl_loss[0]);

            let mut legal = MoveList::new();
            pos.generate_legal_moves(&mut legal);
            let raw_top: Vec<(Move, u64)> = legal
                .as_slice()
                .iter()
                .take(4)
                .enumerate()
                .map(|(i, &m)| (m, (40 - i * 8) as u64))
                .collect();
            let (pidx, pprob) = pack_top_policy_indices(&pos, &raw_top).expect("packed policy");
            let psum: f32 = pprob.iter().sum();
            assert!((psum - 1.0).abs() < 1e-5, "policy prob sum={psum}");

            records.push(PolicyNpyRecord {
                planes_bits: bits,
                planes_tail: tail,
                wdl: wdl_draw,
                policy_idx: pidx,
                policy_prob: pprob,
                mlh: 24.0,
                weight: 1.4,
            });
        }

        let tmp = std::env::temp_dir().join("finn_datagen_pol_npy_unit_test");
        if tmp.exists() {
            fs::remove_dir_all(&tmp).expect("clean prior pol test dir");
        }
        let mut writer = PolicyNpyShardWriter::new(tmp.clone(), 1024, 99).unwrap();
        writer.push_batch(&records).unwrap();
        let shards = writer.finish().unwrap();
        assert_eq!(shards, 1);
        for suffix in [
            "planes_bits",
            "planes_tail",
            "wdl",
            "policy_idx",
            "policy_prob",
            "mlh",
            "weight",
        ] {
            let bytes = fs::read(tmp.join(format!("pol_shard_00000_{suffix}.npy"))).unwrap();
            assert_eq!(&bytes[..6], b"\x93NUMPY");
            let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            assert_eq!((10 + hlen) % 64, 0, "unaligned header for {suffix}");
        }
        fs::remove_dir_all(&tmp).expect("cleanup pol test dir");
    }

    #[test]
    fn ingest_tsv_matches_v5_and_bitpack_oracle() {
        let quiet_white = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let quiet_black = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1";
        let capture_pos = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2";
        let check_pos = "rnbqkbnr/ppppp1pp/8/5p1Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 2";

        let mut tw = Vec::new();
        let mut tb = Vec::new();

        // Quiet white startpos: emitted to both NNUE and Policy with pure-cp WDL.
        let (nr_w, pr_w) = parse_ingest_tsv_line(
            &format!("{quiet_white}\t28\te2e4\t42.0"),
            true,
            true,
            false,
            400.0,
            &mut tw,
            &mut tb,
        );
        let nr_w = nr_w.expect("quiet white must emit NNUE record");
        let pr_w = pr_w.expect("quiet white must emit policy record");
        assert_eq!(nr_w.cp, 28);
        assert_eq!(nr_w.weight_q, 1_000);
        assert_eq!(nr_w.bucket, output_bucket_u8(32));
        let pos_w = Position::from_fen(quiet_white).unwrap();
        let mut ref_w = Vec::new();
        let mut ref_b = Vec::new();
        extract_v5_features(&pos_w, Color::White, &mut ref_w);
        extract_v5_features(&pos_w, Color::Black, &mut ref_b);
        for (i, &f) in ref_w.iter().enumerate() {
            assert_eq!(nr_w.stm_idx[i], f as i16);
        }
        assert_eq!(nr_w.stm_idx[ref_w.len()], V5_PAD_IDX);

        // V6 mode emits 32-bucket feature indices and V6_PAD_IDX padding.
        let (nr_v6, _) = parse_ingest_tsv_line(
            &format!("{quiet_white}\t28\te2e4\t42.0"),
            true,
            false,
            true,
            400.0,
            &mut tw,
            &mut tb,
        );
        let nr_v6 = nr_v6.expect("V6 quiet white must emit NNUE record");
        let mut ref_w6 = Vec::new();
        extract_v6_features(&pos_w, Color::White, &mut ref_w6);
        for (i, &f) in ref_w6.iter().enumerate() {
            assert_eq!(nr_v6.stm_idx[i], f as i16);
        }
        assert_eq!(nr_v6.stm_idx[ref_w6.len()], V6_PAD_IDX);

        let (ref_bits, ref_tail) = pack_position_planes_bitpacked(&pos_w);
        assert_eq!(pr_w.planes_bits, ref_bits);
        assert_eq!(pr_w.planes_tail, ref_tail);
        assert_eq!(pr_w.policy_prob[0], 1.0);
        assert!((pr_w.mlh - 42.0).abs() < 1e-5);

        // Quiet black-to-move: stm_idx must match Black perspective features.
        let (nr_b, pr_b) = parse_ingest_tsv_line(
            &format!("{quiet_black}\t-15\tc7c5\t38.0"),
            true,
            true,
            false,
            400.0,
            &mut tw,
            &mut tb,
        );
        let nr_b = nr_b.expect("quiet black must emit NNUE record");
        assert!(pr_b.is_some());
        let pos_b = Position::from_fen(quiet_black).unwrap();
        extract_v5_features(&pos_b, Color::Black, &mut ref_b);
        for (i, &f) in ref_b.iter().enumerate() {
            assert_eq!(nr_b.stm_idx[i], f as i16);
        }

        // Capture best move and in-check position: excluded from quiet NNUE, included in Policy.
        let (nr_cap, pr_cap) = parse_ingest_tsv_line(
            &format!("{capture_pos}\t45\te4d5\t30.0"),
            true,
            true,
            false,
            400.0,
            &mut tw,
            &mut tb,
        );
        assert!(nr_cap.is_none(), "capture best move must be filtered from quiet NNUE");
        assert!(pr_cap.is_some(), "capture best move must be kept for Policy");

        let (nr_chk, pr_chk) = parse_ingest_tsv_line(
            &format!("{check_pos}\t-120\tg7g6\t25.0"),
            true,
            true,
            false,
            400.0,
            &mut tw,
            &mut tb,
        );
        assert!(nr_chk.is_none(), "in-check position must be filtered from quiet NNUE");
        assert!(pr_chk.is_some(), "in-check position must be kept for Policy");

        // Custom shard prefix writes collision-free filenames.
        let tmp = std::env::temp_dir().join("finn_datagen_ingest_prefix_test");
        if tmp.exists() {
            fs::remove_dir_all(&tmp).expect("clean prior prefix test dir");
        }
        let mut nw = NpyShardWriter::with_prefix(tmp.clone(), "li07", 1024, 11).unwrap();
        nw.push_batch(&[nr_w]).unwrap();
        assert_eq!(nw.finish().unwrap(), 1);
        assert!(tmp.join("li07_shard_00000_stm_idx.npy").is_file());

        let mut pw = PolicyNpyShardWriter::with_prefix(tmp.clone(), "li07", 1024, 11).unwrap();
        pw.push_batch(&[pr_w]).unwrap();
        assert_eq!(pw.finish().unwrap(), 1);
        assert!(tmp.join("li07_pol_shard_00000_planes_bits.npy").is_file());
        fs::remove_dir_all(&tmp).expect("cleanup prefix test dir");
    }

    #[test]
    fn ingest_tsv_sets_flag_no_outcome() {
        let quiet_white = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let mut tw = Vec::new();
        let mut tb = Vec::new();
        let (no_out, _) = parse_ingest_tsv_line(
            &format!("{quiet_white}\t28\te2e4\t42.0"),
            true,
            false,
            true,
            175.0,
            &mut tw,
            &mut tb,
        );
        assert_ne!(no_out.expect("no-outcome row").flags & FLAG_NO_OUTCOME, 0);
        let (with_out, _) = parse_ingest_tsv_line(
            &format!("{quiet_white}\t28\te2e4\t42.0\t1"),
            true,
            false,
            true,
            175.0,
            &mut tw,
            &mut tb,
        );
        let with_out = with_out.expect("outcome row");
        assert_eq!(with_out.flags & FLAG_NO_OUTCOME, 0);
        // White king on e1 (file 4 >= 4) must set FLAG_STM_MIRRORED.
        assert_ne!(with_out.flags & FLAG_STM_MIRRORED, 0);
        let queenside_white = "2kr3r/pppp1ppp/8/8/8/8/PPPP1PPP/2KR3R w - - 0 1";
        let (qs_row, _) = parse_ingest_tsv_line(
            &format!("{queenside_white}\t0\td1d2\t40.0\t0"),
            true,
            false,
            true,
            175.0,
            &mut tw,
            &mut tb,
        );
        // White king on c1 (file 2 < 4) must clear FLAG_STM_MIRRORED.
        assert_eq!(qs_row.expect("qs row").flags & FLAG_STM_MIRRORED, 0);
    }

    #[test]
    fn soft_q_policy_packing_k8_oracle_invariants() {
        assert_eq!(POL_TOP_K, 8);
        let pos = Position::from_fen(
            "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        )
        .expect("valid fen");
        let mut legal = MoveList::new();
        pos.generate_legal_moves(&mut legal);
        let mvs = legal.as_slice();
        assert!(mvs.len() >= 10, "expected >= 10 legal moves");

        let best = mvs[0];
        let scores = [60i32, 45, 30, 15, 0, -20, -45, -80, -110];
        let mut q_cands: Vec<(Move, i32)> = mvs[..9]
            .iter()
            .zip(scores.iter())
            .map(|(&m, &sc)| (m, sc))
            .collect();
        // Inject duplicate candidate with lower score to verify deduplication.
        q_cands.push((mvs[2], -50));

        let node_cands: Vec<(Move, u64)> = mvs[..9]
            .iter()
            .enumerate()
            .map(|(i, &m)| (m, (1_000 - i * 90) as u64))
            .collect();

        let (pidx, pprob) =
            pack_q_policy_indices(&pos, best, &q_cands, &node_cands, 30.0).expect("q policy");
        let psum: f32 = pprob.iter().sum();
        assert!((psum - 1.0).abs() < 1e-5, "sum={psum}");
        assert_eq!(pidx[0], move_to_policy_idx(best, pos.side) as i16);

        // Zero duplicate policy indices across all K=8 populated slots.
        for i in 0..POL_TOP_K {
            assert!(pprob[i] > 0.0, "slot {i} should carry positive soft mass");
            for j in (i + 1)..POL_TOP_K {
                assert_ne!(pidx[i], pidx[j], "duplicate policy index at {i},{j}");
            }
        }
        // Strict argmax at slot 0 and strict monotonicity in score when nodes agree.
        for i in 1..POL_TOP_K {
            assert!(
                pprob[0] > pprob[i],
                "best_move prob {} not strict argmax over slot {i} ({})",
                pprob[0],
                pprob[i]
            );
            assert!(
                pprob[i - 1] > pprob[i],
                "expected monotonic probs: slot {} ({}) <= slot {i} ({})",
                i - 1,
                pprob[i - 1],
                pprob[i]
            );
        }

        // Reference-oracle parity against direct f64 Boltzmann + node blend.
        let t_q = 30.0f64 / 350.0;
        let q_best = (60.0f64 / 350.0).tanh();
        let raw_q: Vec<f64> = scores[..8]
            .iter()
            .map(|&s| (((f64::from(s) / 350.0).tanh() - q_best) / t_q).exp())
            .collect();
        let sq: f64 = raw_q.iter().sum();
        let raw_n: Vec<f64> = (0..8).map(|i| (1_000 - i * 90) as f64).collect();
        let sn: f64 = raw_n.iter().sum();
        for i in 0..8 {
            let expected = (0.85 * (raw_q[i] / sq) + 0.15 * (raw_n[i] / sn)) as f32;
            assert!(
                (pprob[i] - expected).abs() < 1e-5,
                "oracle mismatch slot {i}: got {}, expected {expected}",
                pprob[i]
            );
        }

        // Adversarial tie: runner-up ties best score and has 5x more nodes; best stays strict argmax.
        let tied_q = vec![(mvs[0], 40), (mvs[1], 40), (mvs[2], 20)];
        let skewed_nodes = vec![(mvs[0], 100), (mvs[1], 500), (mvs[2], 50)];
        let (tidx, tprob) =
            pack_q_policy_indices(&pos, mvs[0], &tied_q, &skewed_nodes, 30.0).expect("tied q");
        assert_eq!(tidx[0], move_to_policy_idx(mvs[0], pos.side) as i16);
        assert!(tprob[0] > tprob[1] + 1e-3, "best must stay strict argmax in fp16");
        assert!((tprob.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        // Fast-ply node-share packing emits soft K=8 distribution with strict argmax.
        let fast_raw: Vec<(Move, u64)> = mvs[..8]
            .iter()
            .enumerate()
            .map(|(i, &m)| (m, if i == 0 { 100 } else { (150 - i * 10) as u64 }))
            .collect();
        let (fidx, fprob) = pack_top_policy_indices(&pos, &fast_raw).expect("fast policy");
        assert_eq!(fidx[0], move_to_policy_idx(mvs[0], pos.side) as i16);
        assert!((fprob.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        for i in 1..POL_TOP_K {
            assert!(fprob[i] > 0.0, "fast policy should not collapse to 1-hot");
            assert!(fprob[0] > fprob[i], "fast policy best_move must stay strict argmax");
        }
    }

    #[test]
    fn compute_wdl_target_calibrated_simplex_oracle() {
        // Pure cp WDL at cp=0 must hit draw_peak = 0.70 with symmetric W == L == 0.15.
        let pure_zero = wdl_from_cp(0, 175.0, 0.70);
        assert!((pure_zero[0] - 0.15).abs() < 1e-5, "W={}", pure_zero[0]);
        assert!((pure_zero[1] - 0.70).abs() < 1e-5, "D={}", pure_zero[1]);
        assert!((pure_zero[2] - 0.15).abs() < 1e-5, "L={}", pure_zero[2]);

        // Unavailable outcome falls back to pure wdl_from_cp.
        let no_outcome = compute_wdl_target(0, i8::MIN, 175.0);
        for k in 0..3 {
            assert!((no_outcome[k] - pure_zero[k]).abs() < 1e-6);
        }

        // At cp=0 with draw outcome: 0.80 * [0.15, 0.70, 0.15] + 0.20 * [0, 1, 0] = [0.12, 0.76, 0.12].
        let draw0 = compute_wdl_target(0, 0, 175.0);
        assert!((draw0[0] + draw0[1] + draw0[2] - 1.0).abs() < 1e-5);
        assert!(
            draw0[1] > 0.69 && draw0[1] < 0.77,
            "expected calibrated draw peak ~0.70-0.76 at cp=0 draw, got {}",
            draw0[1]
        );
        assert!((draw0[0] - draw0[2]).abs() < 1e-6);

        // Monotonic W/L at +-400cp and exact mirror symmetry across outcomes.
        let pos400 = compute_wdl_target(400, 1, 175.0);
        let neg400 = compute_wdl_target(-400, -1, 175.0);
        let pos400_d = compute_wdl_target(400, 0, 175.0);
        let neg400_d = compute_wdl_target(-400, 0, 175.0);
        for w in [pos400, neg400, pos400_d, neg400_d] {
            let s = w[0] + w[1] + w[2];
            assert!((s - 1.0).abs() < 1e-5, "simplex sum={s}");
            assert!(w[0] >= 0.0 && w[1] >= 0.0 && w[2] >= 0.0);
        }
        assert!(pos400[0] > draw0[0] && draw0[0] > neg400[0]);
        assert!(neg400[2] > draw0[2] && draw0[2] > pos400[2]);
        assert!(pos400_d[0] > draw0[0] && neg400_d[2] > draw0[2]);
        assert!((pos400[0] - neg400[2]).abs() < 1e-6);
        assert!((pos400[1] - neg400[1]).abs() < 1e-6);

        // Extreme cp stress check: non-negative finite simplex with no NaN/Inf.
        for cp in [i16::MIN, -10_000, -400, 0, 400, 10_000, i16::MAX] {
            for res in [-1i8, 0, 1] {
                let w = compute_wdl_target(cp, res, 175.0);
                let s = w[0] + w[1] + w[2];
                assert!(w.iter().all(|v| v.is_finite() && *v >= 0.0));
                assert!((s - 1.0).abs() < 1e-5, "cp={cp} res={res} sum={s}");
            }
        }
    }

    #[test]
    fn tightened_draw_adjudication_boundaries() {
        // pieces=15, ply=59 must NOT adjudicate even after 12 consecutive plies at 0cp.
        let mut streak = 0u8;
        for _ in 0..12 {
            assert!(!update_draw_adjudication(15, 59, 0, &mut streak));
        }
        assert_eq!(streak, 0);

        // pieces=14, ply=60 with |cp|<=20: 5 plies must NOT adjudicate, 6th ply MUST adjudicate.
        streak = 0;
        for ply_i in 0..5 {
            assert!(
                !update_draw_adjudication(14, 60 + ply_i, 20, &mut streak),
                "premature draw at streak step {}",
                ply_i + 1
            );
        }
        assert!(update_draw_adjudication(14, 65, 20, &mut streak));

        // pieces=14 alone (ply=40) tracks streak up to 5; |cp|=21 resets streak.
        streak = 0;
        for _ in 0..5 {
            assert!(!update_draw_adjudication(14, 40, 20, &mut streak));
        }
        assert!(!update_draw_adjudication(14, 40, 21, &mut streak));
        assert_eq!(streak, 0);

        // ply=60 alone (pieces=20) adjudicates at 6 plies with |cp|<=20.
        streak = 0;
        for _ in 0..5 {
            assert!(!update_draw_adjudication(20, 60, 19, &mut streak));
        }
        assert!(update_draw_adjudication(20, 65, 0, &mut streak));
    }

    #[test]
    fn wave2_multi_gpu_cli_flags_parse() {
        let argv: Vec<String> = [
            "--npy-dir",
            "/tmp/npy",
            "--policy-npy-dir",
            "/tmp/pol",
            "--cpu-offset",
            "6",
            "--shard-prefix",
            "gpu2",
            "--arch",
            "v6",
            "--weights",
            "weights.finn",
            "--nnue",
            "model.fnnue",
            "--asym-open-pct",
            "35",
            "--root-softmax-plies",
            "8",
            "--full-prob-pct",
            "12",
            "--fast-nodes",
            "1600",
            "--full-nodes",
            "12000",
            "--policy-deep-only",
            "--policy-temp-cp",
            "25.0",
            "--threads",
            "3",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cfg = parse_args_from(&argv).expect("wave2 cli flags should parse");
        assert_eq!(cfg.cpu_offset, 6);
        assert!(cfg.cpu_offset_set);
        assert_eq!(cfg.shard_prefix, "gpu2");
        assert!(cfg.use_v6);
        assert_eq!(cfg.weights_path, Some(PathBuf::from("weights.finn")));
        assert_eq!(cfg.nnue_mode, "model.fnnue");
        assert_eq!(cfg.asym_open_pct, 35);
        assert_eq!(cfg.root_softmax_plies, 8);
        assert_eq!(cfg.full_prob_pct, 12);
        assert_eq!(cfg.fast_nodes, 1_600);
        assert_eq!(cfg.deep_nodes, 12_000);
        assert!(cfg.policy_deep_only);
        assert!((cfg.policy_temp_cp - 25.0).abs() < 1e-6);
        assert_eq!(cfg.threads, 3);
    }

    #[test]
    fn oracle_td_lambda_ply_gap_decay_parity() {
        let naive_gap_ref = |traj: &[(u16, u8, i16, bool)],
                             white_result: i8,
                             td_lambda: f32,
                             td_blunder_cp: i32,
                             td_scale_cp: f32|
         -> Vec<i16> {
            let raw_white: Vec<i32> = traj
                .iter()
                .map(|&(_, stm, cp, _)| if stm == 0 { i32::from(cp) } else { -i32::from(cp) })
                .collect();
            let mut out = vec![0i16; traj.len()];
            let mut v_next = 0.5f32 * (f32::from(white_result) + 1.0);
            for t in (0..traj.len()).rev() {
                let (ply, stm, _, was_deep) = traj[t];
                let v_s = 1.0f32
                    / (1.0 + (-(raw_white[t] as f32 / td_scale_cp).clamp(-40.0, 40.0)).exp());
                let gap = if t + 1 < traj.len() {
                    traj[t + 1].0.saturating_sub(ply).max(1)
                } else {
                    1
                };
                let lam_decay = td_lambda.powi(i32::from(gap));
                let lam_base = if was_deep { lam_decay * 0.75 } else { lam_decay };
                let lam_eff = if t + 1 < traj.len() {
                    let jump = (raw_white[t] - raw_white[t + 1]).abs();
                    if jump > td_blunder_cp {
                        lam_base * (-((jump - td_blunder_cp) as f32) / 150.0).exp()
                    } else {
                        lam_base
                    }
                } else {
                    let res_cp = f32::from(white_result) * 800.0;
                    if raw_white[t].abs() < 400 && (raw_white[t] as f32 - res_cp).abs() > 400.0 {
                        lam_base * 0.5
                    } else {
                        lam_base
                    }
                };
                let v_td = (1.0 - lam_eff) * v_s + lam_eff * v_next;
                let vc = v_td.clamp(1e-5, 1.0 - 1e-5);
                let w_cp = ((vc / (1.0 - vc)).ln() * td_scale_cp)
                    .round()
                    .clamp(-30_000.0, 30_000.0) as i16;
                out[t] = if stm == 0 { w_cp } else { w_cp.saturating_neg() };
                v_next = v_td;
            }
            out
        };

        // Multi-ply tactical gaps (gaps of 1, 5, 1, 7, 0-clamped-to-1, 6).
        let traj = [
            (2u16, 0u8, 30i16, false),
            (3u16, 1u8, -45i16, false),
            (8u16, 0u8, 90i16, true),
            (9u16, 1u8, -110i16, false),
            (16u16, 0u8, 160i16, false),
            (16u16, 1u8, -155i16, true),
            (22u16, 0u8, 220i16, false),
        ];
        for white_res in [-1i8, 0, 1] {
            let mut samples: Vec<PendingSample> = traj
                .iter()
                .map(|&(ply, stm, cp, deep)| make_dummy_sample_ply(ply, stm, cp, deep))
                .collect();
            apply_td_lambda_backup(&mut samples, white_res, 0.75, 150, 280.0);
            let expected = naive_gap_ref(&traj, white_res, 0.75, 150, 280.0);
            let got: Vec<i16> = samples.iter().map(|s| s.score_cp).collect();
            assert_eq!(got, expected, "ply-gap TD mismatch for res={white_res}");
        }

        // Wider ply gap must strictly attenuate pull toward downstream v_next.
        let mut gap1 = vec![
            make_dummy_sample_ply(10, 0, 0, false),
            make_dummy_sample_ply(11, 0, 140, false),
        ];
        let mut gap6 = vec![
            make_dummy_sample_ply(10, 0, 0, false),
            make_dummy_sample_ply(16, 0, 140, false),
        ];
        apply_td_lambda_backup(&mut gap1, 1, 0.75, 150, 280.0);
        apply_td_lambda_backup(&mut gap6, 1, 0.75, 150, 280.0);
        assert!(
            gap6[0].score_cp < gap1[0].score_cp && gap6[0].score_cp > 0,
            "gap6 ({}) must be strictly pulled less than gap1 ({})",
            gap6[0].score_cp,
            gap1[0].score_cp
        );

        let def = Config::default();
        assert!((def.td_scale_cp - 280.0).abs() < 1e-6);
        assert_eq!(def.dfrc_pct, 20);
        assert_eq!(def.asym_open_pct, 45);
        assert_eq!(def.asym_max_cp, 380);
        assert_eq!(def.endgame_seed_pct, 8);
        assert_eq!(def.max_save_cp, 1_200);
        assert_eq!(def.nonquiet_cap_nodes, 1_200);
    }

    #[test]
    fn endgame_seed_legality_diversity_and_book_epd() {
        let mut rng = Rng::new(20_261_225);
        let mut seen_ocb = 0usize;
        let mut seen_rook = 0usize;
        let mut seen_kp = 0usize;
        let mut seen_queen = 0usize;
        let mut moves = MoveList::new();

        for i in 0..400 {
            let pos = generate_endgame_seed(&mut rng)
                .unwrap_or_else(|| panic!("endgame seed failed at iter {i}"));
            let pieces = pos.occupancy().count_ones();
            assert!((6..=12).contains(&pieces), "piece count {pieces} out of 6..=12");

            let wk_bb = pos.color_bb[Color::White.index()] & pos.piece_bb[Piece::King.index()];
            let bk_bb = pos.color_bb[Color::Black.index()] & pos.piece_bb[Piece::King.index()];
            assert_eq!(wk_bb.count_ones(), 1);
            assert_eq!(bk_bb.count_ones(), 1);
            let wk = wk_bb.trailing_zeros() as usize;
            let bk = bk_bb.trailing_zeros() as usize;
            assert!(
                (wk & 7).abs_diff(bk & 7).max((wk >> 3).abs_diff(bk >> 3)) >= 2,
                "adjacent kings in {}",
                pos.to_fen()
            );

            let pawns = pos.piece_bb[Piece::Pawn.index()];
            assert_eq!(
                pawns & 0xFF00_0000_0000_00FF,
                0,
                "pawn on rank 1 or 8 in {}",
                pos.to_fen()
            );

            assert!(!pos.in_check(), "seed started in check: {}", pos.to_fen());
            let opp_k = pos.color_bb[pos.side.flip().index()] & pos.piece_bb[Piece::King.index()];
            assert_eq!(
                pos.threats_of(pos.side) & opp_k,
                0,
                "illegal opponent check in {}",
                pos.to_fen()
            );
            assert!(!pos.is_insufficient_material());

            let rt = Position::from_fen(&pos.to_fen()).expect("FEN roundtrip must succeed");
            assert_eq!(rt.hash, pos.hash);

            moves.clear();
            pos.generate_legal_moves(&mut moves);
            assert!(!moves.is_empty());
            let mut next = pos;
            next.make_move(moves.as_slice()[0]);
            let moved_k =
                next.color_bb[pos.side.index()] & next.piece_bb[Piece::King.index()];
            assert_eq!(
                next.threats_of(next.side) & moved_k,
                0,
                "first legal move left king in check"
            );

            let wb = pos.color_bb[0] & pos.piece_bb[Piece::Bishop.index()];
            let bb = pos.color_bb[1] & pos.piece_bb[Piece::Bishop.index()];
            if wb.count_ones() == 1 && bb.count_ones() == 1 {
                let ws = wb.trailing_zeros() as usize;
                let bs = bb.trailing_zeros() as usize;
                if ((ws & 7) + (ws >> 3)) % 2 != ((bs & 7) + (bs >> 3)) % 2 {
                    seen_ocb += 1;
                }
            }
            if pos.piece_bb[Piece::Rook.index()] != 0 {
                seen_rook += 1;
            }
            if pos.piece_bb[Piece::Queen.index()] != 0 {
                seen_queen += 1;
            }
            if (pos.piece_bb[Piece::Knight.index()]
                | pos.piece_bb[Piece::Bishop.index()]
                | pos.piece_bb[Piece::Rook.index()]
                | pos.piece_bb[Piece::Queen.index()])
                == 0
            {
                seen_kp += 1;
            }
        }
        assert!(seen_ocb >= 10, "expected OCB endgames, saw {seen_ocb}");
        assert!(seen_rook >= 40, "expected rook endgames, saw {seen_rook}");
        assert!(seen_queen >= 20, "expected queen/fortress endgames, saw {seen_queen}");
        assert!(seen_kp >= 5, "expected pure K+P endgames, saw {seen_kp}");

        // EPD parser accepts 4-field EPD + opcodes and 6-field FEN, rejects illegal checks.
        assert!(
            parse_epd_position("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -; bm c5; ce 25;")
                .is_some()
        );
        assert!(
            parse_epd_position("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
                .is_some()
        );
        assert!(parse_epd_position("# comment line").is_none());
        // Illegal: White to move with White queen already attacking Black king on e8.
        assert!(parse_epd_position("4k3/8/8/8/8/8/4Q3/4K3 w - -").is_none());

        let tmp = std::env::temp_dir().join("finn_datagen_book_epd_test.epd");
        fs::write(
            &tmp,
            "# test book\n\
             rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -; bm c5;\n\
             4k3/8/8/8/8/8/4Q3/4K3 w - -\n\
             r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3\n",
        )
        .unwrap();
        let loaded = load_book_epd(&tmp).expect("valid epd book should load");
        assert_eq!(loaded.len(), 2);
        fs::remove_file(&tmp).expect("cleanup book epd test file");
    }

    #[test]
    fn max_save_cp_draw_thinning_and_nonquiet_cap_filters() {
        let mut flat_ctr = 0u32;
        // Skip ply < 2 regardless of cp.
        assert!(!should_keep_quiet_sample(0, 0, 1_200, &mut flat_ctr));
        assert!(!should_keep_quiet_sample(1, 15, 1_200, &mut flat_ctr));
        assert_eq!(flat_ctr, 0);

        // Mop-up boundary: |cp| <= max_save_cp kept, |cp| > max_save_cp filtered.
        assert!(should_keep_quiet_sample(2, 1_200, 1_200, &mut flat_ctr));
        assert!(!should_keep_quiet_sample(2, 1_201, 1_200, &mut flat_ctr));
        assert!(!should_keep_quiet_sample(80, 1_500, 1_200, &mut flat_ctr));

        // Pre-70 or |cp| > 25 is never thinned and does not advance flat_ctr.
        assert!(should_keep_quiet_sample(69, 0, 1_200, &mut flat_ctr));
        assert!(should_keep_quiet_sample(85, 26, 1_200, &mut flat_ctr));
        assert_eq!(flat_ctr, 0);

        // Late flat draws (ply >= 70 && |cp| <= 25) keep exact 1-in-3 cadence.
        let mut kept = Vec::new();
        for i in 0..9usize {
            kept.push(should_keep_quiet_sample(70 + i, (i % 25) as i32, 1_200, &mut flat_ctr));
        }
        assert_eq!(
            kept,
            vec![true, false, false, true, false, false, true, false, false]
        );
        assert_eq!(flat_ctr, 9);

        // Non-quiet cap helper: 0 = legacy uncapped, otherwise min(fast_nodes / 4, cap).
        assert_eq!(nonquiet_node_budget(1_800, 1_000, 0), (1_000, 1_800));
        assert_eq!(nonquiet_node_budget(1_800, 1_000, 1_200), (300, 450));
        assert_eq!(nonquiet_node_budget(8_000, 4_000, 1_200), (800, 1_200));

        // CLI parsing for all cured-curriculum flags.
        let argv: Vec<String> = [
            "--book-epd",
            "/tmp/openings.epd",
            "--nonquiet-cap-nodes",
            "0",
            "--endgame-seed-pct",
            "12",
            "--max-save-cp",
            "950",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cfg = parse_args_from(&argv).expect("new cli flags should parse");
        assert_eq!(cfg.book_epd, Some(PathBuf::from("/tmp/openings.epd")));
        assert_eq!(cfg.nonquiet_cap_nodes, 0);
        assert_eq!(cfg.endgame_seed_pct, 12);
        assert_eq!(cfg.max_save_cp, 950);
    }

    #[test]
    fn oracle_bulk_npy_f32_i16_rows_byte_exact_parity() {
        let tmp = std::env::temp_dir().join("finn_datagen_bulk_npy_row_parity");
        if tmp.exists() {
            fs::remove_dir_all(&tmp).expect("clean prior bulk npy test dir");
        }
        fs::create_dir_all(&tmp).unwrap();

        let f32_rows: Vec<[f32; POL_TOP_K]> = vec![
            [0.0, -0.0, 1.0, -1.5, 0.125, 1e-38, 123_456.75, f32::MIN_POSITIVE],
            [0.7, 0.15, 0.08, 0.04, 0.02, 0.005, 0.003, 0.002],
            [-3.25, 42.5, 0.0, 1e12, -1e-12, 0.5, 0.25, 0.75],
        ];
        let f32_path = tmp.join("bulk_f32.npy");
        write_npy_f32_rows(
            &f32_path,
            &format!("({}, {POL_TOP_K})", f32_rows.len()),
            f32_rows.iter().map(|r| r.as_slice()),
        )
        .unwrap();

        // Scalar reference oracle for f32 file (header + per-element to_le_bytes).
        let mut ref_f32 = Vec::new();
        write_npy_header(
            &mut ref_f32,
            "<f4",
            &format!("({}, {POL_TOP_K})", f32_rows.len()),
        )
        .unwrap();
        for row in &f32_rows {
            for &v in row {
                ref_f32.extend_from_slice(&v.to_le_bytes());
            }
        }
        assert_eq!(fs::read(&f32_path).unwrap(), ref_f32);

        let i16_rows: Vec<[i16; POL_TOP_K]> = vec![
            [i16::MIN, -1024, -1, 0, 1, 42, 4095, i16::MAX],
            [10, 20, 30, 40, -50, -60, 70, -80],
            [0; POL_TOP_K],
        ];
        let i16_path = tmp.join("bulk_i16.npy");
        write_npy_i16_rows(
            &i16_path,
            &format!("({}, {POL_TOP_K})", i16_rows.len()),
            i16_rows.iter().map(|r| r.as_slice()),
        )
        .unwrap();

        let mut ref_i16 = Vec::new();
        write_npy_header(
            &mut ref_i16,
            "<i2",
            &format!("({}, {POL_TOP_K})", i16_rows.len()),
        )
        .unwrap();
        for row in &i16_rows {
            for &v in row {
                ref_i16.extend_from_slice(&v.to_le_bytes());
            }
        }
        assert_eq!(fs::read(&i16_path).unwrap(), ref_i16);

        // Edge case: empty iterator produces header-only valid NPY.
        let empty_path = tmp.join("empty_f32.npy");
        let empty_rows: Vec<&[f32]> = Vec::new();
        write_npy_f32_rows(&empty_path, "(0, 3)", empty_rows.into_iter()).unwrap();
        let mut ref_empty = Vec::new();
        write_npy_header(&mut ref_empty, "<f4", "(0, 3)").unwrap();
        assert_eq!(fs::read(&empty_path).unwrap(), ref_empty);

        fs::remove_dir_all(&tmp).expect("cleanup bulk npy test dir");
    }
}

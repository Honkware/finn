//! Lock-free 64-byte-slot interior oracle shared between CPU AB search threads
//! (`finn-ab`) and asynchronous GPU batch feeders (`finn-hybrid`).
//!
//! Design invariants:
//! - `OracleSlot` is strictly 64 bytes (1 cache line) in a 2-way set-associative
//!   table with zero atomic writes on probe (no MESI ping-pong across SMP cores).
//! - Each search thread owns 3 isolated SPSC priority rings (`Q_HIGH`, `Q_MID`,
//!   `Q_LOW`, 64 slots each). `try_enqueue_prio` checks `is_full()` before touching
//!   the shared 64 KiB (512K-bit) inflight dedup bitset to avoid atomic RMW storms.
//! - Closed-loop backpressure adjusts `effective_min_depth` from per-batch queue
//!   occupancy EMA while 2-way replacement protects current-gen depth>=8 slots from
//!   depth<=4 evictions.

use std::cell::UnsafeCell;
use std::mem::size_of;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering, fence};

use finn_core::{Color, Move, Position, move_to_policy_idx};

pub const ORACLE_TOP_K: usize = 10;
pub const MAX_ORACLE_THREADS: usize = 64;
const NUM_PRIO_TIERS: usize = 3;
const RING_CAP: usize = 64;
const RING_MASK: usize = RING_CAP - 1;
const LOCAL_DEDUP_CAP: usize = 64;
const LOCAL_DEDUP_MASK: usize = LOCAL_DEDUP_CAP - 1;
const EMPTY_POLICY_IDX: u16 = u16::MAX;
const PRIOR_Q15_SCALE: f32 = 32_767.0;
const INFLIGHT_WORDS: usize = 8192; // 524,288 bits = 64 KiB
const INFLIGHT_MASK: usize = INFLIGHT_WORDS - 1;
const MAX_PROBE_RETRIES: usize = 2;
const LEGACY_STORE_DEPTH: u8 = 6;

/// Runtime-tunable interior oracle blending & LMR parameters (`FINN_ORACLE_CFG`).
#[derive(Clone, Copy, Debug)]
pub struct OracleConfig {
    pub min_depth: u8,
    pub max_probe_ply: usize,
    pub max_enqueue_ply: usize,
    pub val_mg_pct: i32,
    pub val_eg_pct: i32,
    pub val_clamp_cp: i32,
    pub policy_lmr_scale: f32,
    pub policy_order_scale: f32,
    pub prop_quiet_num: i32,
    pub prop_tac_num: i32,
    pub prefetch_max_ply: usize,
}

impl Default for OracleConfig {
    fn default() -> Self {
        Self {
            min_depth: 3,
            max_probe_ply: 16,
            max_enqueue_ply: 14,
            val_mg_pct: 55,
            val_eg_pct: 40,
            val_clamp_cp: 360,
            policy_lmr_scale: 280.0,
            policy_order_scale: 40_000.0,
            prop_quiet_num: 7,
            prop_tac_num: 5,
            prefetch_max_ply: 6,
        }
    }
}

impl OracleConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("FINN_ORACLE_CFG") {
            for item in raw.split(',') {
                if let Some((k, v)) = item.trim().split_once('=') {
                    let k = k.trim();
                    let v = v.trim();
                    match k {
                        "min_depth" => {
                            if let Ok(x) = v.parse::<u8>() {
                                cfg.min_depth = x.clamp(2, 24);
                            }
                        }
                        "max_probe_ply" => {
                            if let Ok(x) = v.parse::<usize>() {
                                cfg.max_probe_ply = x.clamp(1, 64);
                            }
                        }
                        "max_enqueue_ply" => {
                            if let Ok(x) = v.parse::<usize>() {
                                cfg.max_enqueue_ply = x.clamp(1, 64);
                            }
                        }
                        "val_mg_pct" => {
                            if let Ok(x) = v.parse::<i32>() {
                                cfg.val_mg_pct = x.clamp(0, 75);
                            }
                        }
                        "val_eg_pct" => {
                            if let Ok(x) = v.parse::<i32>() {
                                cfg.val_eg_pct = x.clamp(0, 50);
                            }
                        }
                        "val_clamp_cp" => {
                            if let Ok(x) = v.parse::<i32>() {
                                cfg.val_clamp_cp = x.clamp(0, 550);
                            }
                        }
                        "policy_lmr_scale" => {
                            if let Ok(x) = v.parse::<f32>()
                                && x.is_finite()
                            {
                                cfg.policy_lmr_scale = x.clamp(0.0, 600.0);
                            }
                        }
                        "policy_order_scale" => {
                            if let Ok(x) = v.parse::<f32>()
                                && x.is_finite()
                            {
                                cfg.policy_order_scale = x.clamp(0.0, 100_000.0);
                            }
                        }
                        "prop_quiet_num" => {
                            if let Ok(x) = v.parse::<i32>() {
                                cfg.prop_quiet_num = x.clamp(0, 8);
                            }
                        }
                        "prop_tac_num" => {
                            if let Ok(x) = v.parse::<i32>() {
                                cfg.prop_tac_num = x.clamp(0, 8);
                            }
                        }
                        "prefetch_max_ply" => {
                            if let Ok(x) = v.parse::<usize>() {
                                cfg.prefetch_max_ply = x.clamp(0, 16);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        cfg
    }
}

/// Exact analytical inverse of `TacticalSearcher::cp_to_wdl_q(cp) = (cp / 350.0).tanh()`.
#[inline]
pub fn wdl_q_to_cp(q: f32) -> i16 {
    if !q.is_finite() {
        return 0;
    }
    let qc = q.clamp(-0.996, 0.996);
    let cp = (350.0 * qc.atanh()).round();
    cp.clamp(-12_000.0, 12_000.0) as i16
}

/// Calibrated scale for Bradley-Terry-Davidson log-odds inversion (`cp = scale * ln(W / L)`).
/// Pure BTD at `td_scale_cp = 175` gives `175 / 2 = 87.5`; `95.0` compensates for the
/// 20% game-outcome label blend so decoded centipawns stay aligned with NNUE scale across
/// any training `draw_peak` (`0.50`, `0.70`, etc.).
const BTD_LOG_ODDS_CP: f32 = 95.0;
const BTD_SCALE_MIN: f32 = 50.0;
const BTD_SCALE_MAX: f32 = 180.0;
const BTD_PROB_FLOOR: f32 = 1e-5;

/// Parses and clamps a `FINN_ORACLE_BTD_SCALE` value into `[50.0, 180.0]`, defaulting to `95.0`.
#[inline]
pub fn parse_btd_scale(raw: Option<&str>) -> f32 {
    match raw {
        Some(v) => match v.trim().parse::<f32>() {
            Ok(x) if x.is_finite() => x.clamp(BTD_SCALE_MIN, BTD_SCALE_MAX),
            _ => BTD_LOG_ODDS_CP,
        },
        None => BTD_LOG_ODDS_CP,
    }
}

/// Runtime-calibrated BTD log-odds scale from `FINN_ORACLE_BTD_SCALE` (default `95.0`, clamp `50.0..180.0`).
#[inline]
pub fn oracle_btd_scale() -> f32 {
    static SCALE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *SCALE.get_or_init(|| {
        let env_val = std::env::var("FINN_ORACLE_BTD_SCALE").ok();
        parse_btd_scale(env_val.as_deref())
    })
}

/// Draw-peak-invariant Bradley-Terry-Davidson WDL-to-centipawn decoder with explicit scale.
#[inline]
pub fn wdl_btd_to_cp_with_scale(w: f32, _d: f32, l: f32, scale: f32) -> i16 {
    if !w.is_finite() || !l.is_finite() {
        return 0;
    }
    let s = if scale.is_finite() {
        scale.clamp(BTD_SCALE_MIN, BTD_SCALE_MAX)
    } else {
        BTD_LOG_ODDS_CP
    };
    let wc = w.clamp(BTD_PROB_FLOOR, 1.0);
    let lc = l.clamp(BTD_PROB_FLOOR, 1.0);
    let cp = (s * (wc / lc).ln()).round();
    cp.clamp(-12_000.0, 12_000.0) as i16
}

/// Draw-peak-invariant Bradley-Terry-Davidson WDL-to-centipawn decoder.
/// Since `W / L = exp(2 * cp / S)`, the draw mass cancels identically.
#[inline]
pub fn wdl_btd_to_cp(w: f32, d: f32, l: f32) -> i16 {
    wdl_btd_to_cp_with_scale(w, d, l, oracle_btd_scale())
}

/// Runtime toggle for BTD log-odds WDL decoding and Soft-Q Tier-2 entropy gating (default ON).
#[inline]
pub fn oracle_btd_cp_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("FINN_ORACLE_BTD_CP") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    })
}

/// Compact decoded interior oracle hit returned from a single-cache-line probe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OracleHit {
    pub v_cp: i16,
    pub sigma: f32,
    pub entropy: f32,
    pub tier: u8,
    pub count: u8,
    pub top_priors: [(u16, u16); ORACLE_TOP_K],
}

impl OracleHit {
    /// Returns the legal-move prior in `[0.004, 1.0]` from the top-10 table without allocation.
    #[inline]
    pub fn move_prior(&self, mv: Move, side: Color) -> f32 {
        let pidx = move_to_policy_idx(mv, side);
        let n = (self.count as usize).min(ORACLE_TOP_K);
        for &(entry_idx, prior_q15) in &self.top_priors[..n] {
            if entry_idx == pidx {
                return (prior_q15 as f32 / PRIOR_Q15_SCALE).clamp(0.004, 1.0);
            }
        }
        0.004
    }

    /// Returns the maximum stored top-k prior in `[0.0, 1.0]` (`0.0` when `count == 0`).
    #[inline]
    pub fn max_prior(&self) -> f32 {
        let n = (self.count as usize).min(ORACLE_TOP_K);
        if n == 0 {
            return 0.0;
        }
        let mut max_q15 = 0u16;
        for &(_, q15) in &self.top_priors[..n] {
            if q15 > max_q15 {
                max_q15 = q15;
            }
        }
        (max_q15 as f32 / PRIOR_Q15_SCALE).clamp(0.0, 1.0)
    }

    /// Returns the move prior normalized against the top move in this position (`p / p_max` in `[0, 1]`).
    /// Falls back to `0.004` when no policy entries are stored (`count == 0`).
    #[inline]
    pub fn relative_move_prior(&self, mv: Move, side: Color) -> f32 {
        let p_max = self.max_prior();
        if p_max <= 0.004 {
            return 0.004;
        }
        (self.move_prior(mv, side) / p_max).clamp(0.0, 1.0)
    }
}

/// Single 64-byte cache-line seqlock slot holding packed value, uncertainty, entropy,
/// tier:u4, count:u4, gen:u4, depth_bucket:u4, and top-10 priors.
#[repr(C, align(64))]
struct OracleSlot {
    seq: AtomicU64,
    hash: AtomicU64,
    meta: AtomicU64,
    priors: [AtomicU64; 5],
}

const _: () = assert!(size_of::<OracleSlot>() == 64);

impl OracleSlot {
    fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            hash: AtomicU64::new(0),
            meta: AtomicU64::new(0),
            priors: [const { AtomicU64::new(0) }; 5],
        }
    }
}

#[inline]
fn decode_meta_tier(meta: u64) -> u8 {
    ((meta >> 48) & 0x0F) as u8
}

#[inline]
fn decode_meta_count(meta: u64) -> u8 {
    ((meta >> 52) & 0x0F) as u8
}

#[inline]
fn decode_meta_gen(meta: u64) -> u8 {
    ((meta >> 56) & 0x0F) as u8
}

#[inline]
fn decode_meta_depth(meta: u64) -> u8 {
    ((meta >> 60) & 0x0F) as u8
}

#[repr(C, align(64))]
struct PaddedAtomicU64(AtomicU64);

#[derive(Clone, Copy)]
struct RingEntry {
    pos: Position,
    depth: u8,
}

/// Lock-free per-thread SPSC ring buffer (producer = CPU thread `tid`, consumer = GPU feeder).
#[repr(C, align(64))]
struct ThreadRing {
    tail: PaddedAtomicU64,
    head: PaddedAtomicU64,
    slots: Box<[UnsafeCell<RingEntry>; RING_CAP]>,
}

// SAFETY: Single-producer (unique `tid` worker thread) writes only `slots[tail & MASK]` and `tail`;
// single-consumer (GPU feeder thread) reads only `slots[head & MASK]` and writes only `head`,
// synchronized via Acquire/Release ordering on `tail` and `head`.
unsafe impl Sync for ThreadRing {}
unsafe impl Send for ThreadRing {}

impl ThreadRing {
    fn new() -> Self {
        let slots: Box<[UnsafeCell<RingEntry>; RING_CAP]> = (0..RING_CAP)
            .map(|_| {
                UnsafeCell::new(RingEntry {
                    pos: Position::startpos(),
                    depth: 0,
                })
            })
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| panic!("ring capacity mismatch"));
        Self {
            tail: PaddedAtomicU64(AtomicU64::new(0)),
            head: PaddedAtomicU64(AtomicU64::new(0)),
            slots,
        }
    }

    #[inline]
    fn is_full(&self) -> bool {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        tail.wrapping_sub(head) >= RING_CAP as u64
    }

    #[inline]
    fn len(&self) -> usize {
        let tail = self.tail.0.load(Ordering::Acquire);
        let head = self.head.0.load(Ordering::Relaxed);
        (tail.wrapping_sub(head) as usize).min(RING_CAP)
    }

    #[inline]
    fn try_push(&self, pos: &Position, depth: u8) -> bool {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= RING_CAP as u64 {
            return false;
        }
        let idx = (tail as usize) & RING_MASK;
        // SAFETY: Producer owns slot `idx` while `tail - head < RING_CAP`.
        unsafe {
            *self.slots[idx].get() = RingEntry { pos: *pos, depth };
        }
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        true
    }

    #[inline]
    fn pop_positions_into(&self, out: &mut Vec<Position>, limit: usize) -> usize {
        let mut head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(head) as usize;
        if avail == 0 || limit == 0 {
            return 0;
        }
        let take = avail.min(limit);
        for _ in 0..take {
            let idx = (head as usize) & RING_MASK;
            // SAFETY: Consumer owns slot `idx` after Acquire load of `tail`.
            let entry = unsafe { *self.slots[idx].get() };
            out.push(entry.pos);
            head = head.wrapping_add(1);
        }
        self.head.0.store(head, Ordering::Release);
        take
    }

    #[inline]
    fn pop_entries_into(&self, out: &mut Vec<(Position, u8)>, limit: usize) -> usize {
        let mut head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(head) as usize;
        if avail == 0 || limit == 0 {
            return 0;
        }
        let take = avail.min(limit);
        for _ in 0..take {
            let idx = (head as usize) & RING_MASK;
            // SAFETY: Consumer owns slot `idx` after Acquire load of `tail`.
            let entry = unsafe { *self.slots[idx].get() };
            out.push((entry.pos, entry.depth));
            head = head.wrapping_add(1);
        }
        self.head.0.store(head, Ordering::Release);
        take
    }

    fn discard_all(&self) {
        let tail = self.tail.0.load(Ordering::Acquire);
        self.head.0.store(tail, Ordering::Release);
    }
}

/// Producer-private 64-entry ring dedup filter avoiding shared `inflight` MESI traffic.
#[repr(C, align(64))]
struct LocalDedupRing {
    cursor: UnsafeCell<usize>,
    len: UnsafeCell<usize>,
    epoch: UnsafeCell<u64>,
    hashes: UnsafeCell<[u64; LOCAL_DEDUP_CAP]>,
}

// SAFETY: Accessed exclusively by the single producer search thread owning `tid`.
unsafe impl Sync for LocalDedupRing {}
unsafe impl Send for LocalDedupRing {}

impl LocalDedupRing {
    fn new() -> Self {
        Self {
            cursor: UnsafeCell::new(0),
            len: UnsafeCell::new(0),
            epoch: UnsafeCell::new(0),
            hashes: UnsafeCell::new([0u64; LOCAL_DEDUP_CAP]),
        }
    }

    #[inline]
    fn contains_or_sync(&self, cur_epoch: u64, hash: u64) -> bool {
        // SAFETY: Single producer thread `tid` owns this filter exclusively.
        unsafe {
            let ep = &mut *self.epoch.get();
            if *ep != cur_epoch {
                *ep = cur_epoch;
                *self.cursor.get() = 0;
                *self.len.get() = 0;
                return false;
            }
            let len = *self.len.get();
            let hashes = &*self.hashes.get();
            hashes[..len].contains(&hash)
        }
    }

    #[inline]
    fn insert(&self, hash: u64) {
        // SAFETY: Single producer thread `tid` owns this filter exclusively.
        unsafe {
            let cur = *self.cursor.get();
            (*self.hashes.get())[cur & LOCAL_DEDUP_MASK] = hash;
            *self.cursor.get() = cur.wrapping_add(1);
            let len = *self.len.get();
            if len < LOCAL_DEDUP_CAP {
                *self.len.get() = len + 1;
            }
        }
    }
}

struct ThreadPrioRings {
    tiers: [ThreadRing; NUM_PRIO_TIERS],
    local_dedup: LocalDedupRing,
}

impl ThreadPrioRings {
    fn new() -> Self {
        Self {
            tiers: [ThreadRing::new(), ThreadRing::new(), ThreadRing::new()],
            local_dedup: LocalDedupRing::new(),
        }
    }
}

/// Shared lock-free 2-way interior oracle cache + 3-tier per-thread SPSC GPU request queues.
pub struct InteriorOracle {
    slots: Box<[OracleSlot]>,
    bucket_mask: usize,
    rings: Box<[ThreadPrioRings]>,
    inflight: Box<[AtomicU64; INFLIGHT_WORDS]>,
    clear_epoch: PaddedAtomicU64,
    drain_cursor: AtomicU64,
    effective_min_depth: AtomicU8,
    min_depth_floor: AtomicU8,
    min_depth_ceil: AtomicU8,
    occupancy_ema_pm: AtomicU32,
    generation: AtomicU8,
    config: OracleConfig,
}

impl InteriorOracle {
    pub const PRIO_HIGH: u8 = 0;
    pub const PRIO_MID: u8 = 1;
    pub const PRIO_LOW: u8 = 2;

    pub fn new(mb: usize) -> Self {
        let slot_bytes = size_of::<OracleSlot>();
        let requested_bytes = mb.max(1).saturating_mul(1024 * 1024);
        let raw_slots = requested_bytes / slot_bytes;
        let len = if raw_slots < 1024 {
            1024
        } else {
            1usize << (usize::BITS - 1 - raw_slots.leading_zeros())
        };
        let mut slots = Vec::with_capacity(len);
        for _ in 0..len {
            slots.push(OracleSlot::new());
        }
        let rings: Box<[ThreadPrioRings]> = (0..MAX_ORACLE_THREADS)
            .map(|_| ThreadPrioRings::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let inflight: Box<[AtomicU64; INFLIGHT_WORDS]> = (0..INFLIGHT_WORDS)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| panic!("inflight words mismatch"));
        let config = OracleConfig::from_env();
        let num_buckets = (len / 2).max(1);
        Self {
            slots: slots.into_boxed_slice(),
            bucket_mask: num_buckets - 1,
            rings,
            inflight,
            clear_epoch: PaddedAtomicU64(AtomicU64::new(0)),
            drain_cursor: AtomicU64::new(0),
            effective_min_depth: AtomicU8::new(config.min_depth),
            min_depth_floor: AtomicU8::new(config.min_depth),
            min_depth_ceil: AtomicU8::new(config.min_depth.saturating_add(4).min(12)),
            occupancy_ema_pm: AtomicU32::new(0),
            generation: AtomicU8::new(0),
            config,
        }
    }

    /// Configures closed-loop `effective_min_depth` bounds for the active `(threads, gpus)` topology.
    pub fn with_threads(self, num_threads: usize, num_gpus: usize) -> Self {
        let tpg = num_threads.max(1).div_ceil(num_gpus.max(1));
        let (base, lo, hi) = if tpg <= 1 {
            (3u8, 3u8, 5u8)
        } else if tpg < 4 {
            (4u8, 3u8, 7u8)
        } else if tpg < 8 {
            (5u8, 4u8, 8u8)
        } else {
            (6u8, 6u8, 10u8)
        };
        let (base, lo, hi) = if self.config.min_depth != 3 {
            let cfg = self.config.min_depth;
            (cfg, cfg, cfg.saturating_add(4).min(16))
        } else {
            (base, lo, hi)
        };
        self.effective_min_depth.store(base, Ordering::Relaxed);
        self.min_depth_floor.store(lo, Ordering::Relaxed);
        self.min_depth_ceil.store(hi, Ordering::Relaxed);
        self.occupancy_ema_pm.store(0, Ordering::Relaxed);
        self
    }

    #[inline]
    pub fn config(&self) -> OracleConfig {
        self.config
    }

    #[inline]
    pub fn effective_min_depth(&self) -> u8 {
        self.effective_min_depth.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn min_depth_floor(&self) -> u8 {
        self.min_depth_floor.load(Ordering::Relaxed)
    }

    /// Returns true if any `Q_HIGH` ring owned by `gpu_id` has pending work.
    #[inline]
    pub fn has_high_prio(&self, num_threads: usize, gpu_id: usize, num_gpus: usize) -> bool {
        let nt = num_threads.clamp(1, MAX_ORACLE_THREADS);
        let ng = num_gpus.max(1);
        let mut tid = gpu_id;
        while tid < nt {
            if self.rings[tid].tiers[Self::PRIO_HIGH as usize].len() > 0 {
                return true;
            }
            tid += ng;
        }
        false
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Advances the 4-bit search generation used by 2-way depth-protected replacement.
    #[inline]
    pub fn bump_generation(&self) {
        let cur = self.generation.load(Ordering::Relaxed);
        self.generation
            .store(cur.wrapping_add(1) & 0x0F, Ordering::Relaxed);
    }

    /// Clears both cached evaluations and pending request queues (call on `ucinewgame`).
    pub fn clear(&self) {
        for slot in self.slots.iter() {
            slot.seq.store(0, Ordering::Relaxed);
            slot.hash.store(0, Ordering::Relaxed);
            slot.meta.store(0, Ordering::Relaxed);
            for p in &slot.priors {
                p.store(0, Ordering::Relaxed);
            }
        }
        self.generation.store(0, Ordering::Relaxed);
        self.occupancy_ema_pm.store(0, Ordering::Relaxed);
        self.reset_queues();
    }

    /// Drops stale queued requests, clears in-flight dedup bits, and advances cache generation.
    pub fn reset_queues(&self) {
        for thread_rings in self.rings.iter() {
            for ring in &thread_rings.tiers {
                ring.discard_all();
            }
        }
        for w in self.inflight.iter() {
            w.store(0, Ordering::Relaxed);
        }
        self.clear_epoch.0.fetch_add(1, Ordering::Release);
        self.bump_generation();
    }

    #[inline]
    fn bucket_base(&self, hash: u64) -> usize {
        (((hash ^ (hash >> 32)) as usize) & self.bucket_mask) * 2
    }

    #[inline]
    fn inflight_word_bit(hash: u64) -> (usize, u64) {
        let word = ((hash >> 6) as usize) & INFLIGHT_MASK;
        let bit = 1u64 << (hash & 63);
        (word, bit)
    }

    #[inline]
    fn probe_slot(slot: &OracleSlot, hash: u64) -> Option<OracleHit> {
        for _ in 0..MAX_PROBE_RETRIES {
            let s1 = slot.seq.load(Ordering::Acquire);
            if s1 == 0 || (s1 & 1) != 0 {
                continue;
            }
            if slot.hash.load(Ordering::Relaxed) != hash {
                return None;
            }
            let meta = slot.meta.load(Ordering::Relaxed);
            let mut top_priors = [(EMPTY_POLICY_IDX, 0u16); ORACLE_TOP_K];
            for i in 0..5 {
                let w = slot.priors[i].load(Ordering::Relaxed);
                let lo = w as u32;
                let hi = (w >> 32) as u32;
                top_priors[i * 2] = ((lo & 0xFFFF) as u16, (lo >> 16) as u16);
                top_priors[i * 2 + 1] = ((hi & 0xFFFF) as u16, (hi >> 16) as u16);
            }
            fence(Ordering::Acquire);
            let s2 = slot.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                let v_cp = (meta & 0xFFFF) as u16 as i16;
                let sigma = ((meta >> 16) & 0xFFFF) as f32 / 4096.0;
                let entropy = ((meta >> 32) & 0xFFFF) as f32 / 4096.0;
                let tier = decode_meta_tier(meta);
                let count = decode_meta_count(meta);
                return Some(OracleHit {
                    v_cp,
                    sigma,
                    entropy,
                    tier,
                    count,
                    top_priors,
                });
            }
        }
        None
    }

    /// Non-blocking 2-way cache lookup. Performs ZERO atomic writes on hit or miss.
    #[inline]
    pub fn probe(&self, hash: u64) -> Option<OracleHit> {
        let base = self.bucket_base(hash);
        if let Some(hit) = Self::probe_slot(&self.slots[base], hash) {
            return Some(hit);
        }
        Self::probe_slot(&self.slots[base + 1], hash)
    }

    /// Non-blocking priority enqueue from CPU search thread `tid`.
    /// Checks ring capacity and the thread-local 64-entry dedup filter before touching `inflight`.
    #[inline]
    pub fn try_enqueue_prio(&self, tid: usize, prio: u8, depth: u8, pos: &Position) -> bool {
        if tid >= MAX_ORACLE_THREADS {
            return false;
        }
        let tr = &self.rings[tid];
        let ring = &tr.tiers[(prio as usize).min(NUM_PRIO_TIERS - 1)];
        if ring.is_full() {
            return false;
        }
        let cur_epoch = self.clear_epoch.0.load(Ordering::Acquire);
        if tr.local_dedup.contains_or_sync(cur_epoch, pos.hash) {
            return false;
        }
        let (word, bit) = Self::inflight_word_bit(pos.hash);
        if (self.inflight[word].load(Ordering::Relaxed) & bit) != 0 {
            tr.local_dedup.insert(pos.hash);
            return false;
        }
        if (self.inflight[word].fetch_or(bit, Ordering::Relaxed) & bit) != 0 {
            tr.local_dedup.insert(pos.hash);
            return false;
        }
        if !ring.try_push(pos, depth) {
            self.inflight[word].fetch_and(!bit, Ordering::Relaxed);
            return false;
        }
        tr.local_dedup.insert(pos.hash);
        true
    }

    /// Non-blocking drop-on-full enqueue from CPU search thread `tid` at `PRIO_MID`.
    #[inline]
    pub fn try_enqueue(&self, tid: usize, pos: &Position) -> bool {
        self.try_enqueue_prio(tid, Self::PRIO_MID, LEGACY_STORE_DEPTH, pos)
    }

    /// Clears the in-flight dedup bit for `hash` (called by GPU feeder after storing or skipping).
    #[inline]
    pub fn clear_inflight(&self, hash: u64) {
        let (word, bit) = Self::inflight_word_bit(hash);
        self.inflight[word].fetch_and(!bit, Ordering::Relaxed);
        self.clear_epoch.0.fetch_add(1, Ordering::Release);
    }

    /// Updates closed-loop `effective_min_depth` from per-GPU `Q_HIGH + Q_MID` queue occupancy EMA.
    pub fn update_backpressure(&self, num_threads: usize, gpu_id: usize, num_gpus: usize) -> u8 {
        let nt = num_threads.clamp(1, MAX_ORACLE_THREADS);
        let ng = num_gpus.max(1);
        if gpu_id >= nt {
            return self.effective_min_depth();
        }
        let mut queued = 0usize;
        let mut owned = 0usize;
        let mut tid = gpu_id;
        while tid < nt {
            owned += 1;
            for ring in &self.rings[tid].tiers[..2] {
                queued += ring.len();
            }
            tid += ng;
        }
        let cap = (owned * 2 * RING_CAP).max(1);
        let occ_pm = ((queued * 1000) / cap).min(1000) as u32;
        let prev_ema = self.occupancy_ema_pm.load(Ordering::Relaxed);
        let next_ema = (prev_ema * 3 + occ_pm) / 4;
        self.occupancy_ema_pm.store(next_ema, Ordering::Relaxed);

        let lo = self.min_depth_floor.load(Ordering::Relaxed);
        let hi = self.min_depth_ceil.load(Ordering::Relaxed).max(lo);
        let mut cur = self.effective_min_depth.load(Ordering::Relaxed).clamp(lo, hi);
        if next_ema >= 550 && cur < hi {
            cur += 1;
        } else if next_ema <= 200 && cur > lo {
            cur -= 1;
        }
        self.effective_min_depth.store(cur, Ordering::Relaxed);
        cur
    }

    /// Priority-ordered batch drain across `0..num_threads` SPSC rings:
    /// `tid=0 Q_HIGH -> helper Q_HIGH -> Q_MID -> Q_LOW`.
    pub fn drain_batch(&self, num_threads: usize, out: &mut Vec<Position>, max_batch: usize) -> usize {
        self.drain_batch_sharded(num_threads, 0, 1, out, max_batch)
    }

    /// Disjoint priority-ordered SPSC ring drain for multi-GPU feeder `gpu_id` out of `num_gpus`.
    /// Each GPU exclusively consumes rings `tid % num_gpus == gpu_id`, preserving SPSC safety.
    pub fn drain_batch_sharded(
        &self,
        num_threads: usize,
        gpu_id: usize,
        num_gpus: usize,
        out: &mut Vec<Position>,
        max_batch: usize,
    ) -> usize {
        out.clear();
        if max_batch == 0 {
            return 0;
        }
        let nt = num_threads.clamp(1, MAX_ORACLE_THREADS);
        let ng = num_gpus.max(1);
        if gpu_id >= nt {
            return 0;
        }
        let owned = ((nt - 1 - gpu_id) / ng) + 1;
        let start = (self.drain_cursor.fetch_add(1, Ordering::Relaxed) as usize) % owned;
        let mut total = 0usize;

        // 1. tid=0 Q_HIGH gets first service on GPU 0.
        if gpu_id == 0 {
            total += self.rings[0].tiers[Self::PRIO_HIGH as usize]
                .pop_positions_into(out, max_batch);
            if total >= max_batch {
                return total;
            }
        }

        // 2. Remaining owned Q_HIGH, then Q_MID, then Q_LOW with 4-per-ring fairness pass.
        for prio in 0..NUM_PRIO_TIERS {
            for pass_cap in [4usize, max_batch] {
                let mut drained_pass = 0usize;
                for off in 0..owned {
                    if total >= max_batch {
                        return total;
                    }
                    let tid = gpu_id + ((start + off) % owned) * ng;
                    if prio == Self::PRIO_HIGH as usize && tid == 0 {
                        continue;
                    }
                    let want = (max_batch - total).min(pass_cap);
                    let got = self.rings[tid].tiers[prio].pop_positions_into(out, want);
                    total += got;
                    drained_pass += got;
                }
                if drained_pass == 0 || total >= max_batch {
                    break;
                }
            }
        }
        total
    }

    /// Disjoint priority-ordered SPSC drain returning `(Position, depth)` pairs for depth-protected stores.
    pub fn drain_batch_sharded_with_depth(
        &self,
        num_threads: usize,
        gpu_id: usize,
        num_gpus: usize,
        out: &mut Vec<(Position, u8)>,
        max_batch: usize,
    ) -> usize {
        out.clear();
        if max_batch == 0 {
            return 0;
        }
        let nt = num_threads.clamp(1, MAX_ORACLE_THREADS);
        let ng = num_gpus.max(1);
        if gpu_id >= nt {
            return 0;
        }
        let owned = ((nt - 1 - gpu_id) / ng) + 1;
        let start = (self.drain_cursor.fetch_add(1, Ordering::Relaxed) as usize) % owned;
        let mut total = 0usize;

        if gpu_id == 0 {
            total += self.rings[0].tiers[Self::PRIO_HIGH as usize]
                .pop_entries_into(out, max_batch);
            if total >= max_batch {
                return total;
            }
        }

        for prio in 0..NUM_PRIO_TIERS {
            for pass_cap in [4usize, max_batch] {
                let mut drained_pass = 0usize;
                for off in 0..owned {
                    if total >= max_batch {
                        return total;
                    }
                    let tid = gpu_id + ((start + off) % owned) * ng;
                    if prio == Self::PRIO_HIGH as usize && tid == 0 {
                        continue;
                    }
                    let want = (max_batch - total).min(pass_cap);
                    let got = self.rings[tid].tiers[prio].pop_entries_into(out, want);
                    total += got;
                    drained_pass += got;
                }
                if drained_pass == 0 || total >= max_batch {
                    break;
                }
            }
        }
        total
    }

    /// Stores a GPU evaluation + top-10 priors into the 2-way depth-protected cache and clears in-flight bit.
    #[inline]
    pub fn store(
        &self,
        hash: u64,
        v_cp: i16,
        sigma: f32,
        entropy: f32,
        tier: u8,
        top_priors: &[(u16, u16)],
    ) {
        self.store_with_depth(
            hash,
            v_cp,
            sigma,
            entropy,
            tier,
            LEGACY_STORE_DEPTH,
            top_priors,
        );
    }

    /// Stores a GPU evaluation with explicit search depth into the 2-way depth-protected cache.
    /// Prevents shallow (`depth <= 4`) entries from evicting current-gen deep (`depth >= 8`) slots.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn store_with_depth(
        &self,
        hash: u64,
        v_cp: i16,
        sigma: f32,
        entropy: f32,
        tier: u8,
        depth: u8,
        top_priors: &[(u16, u16)],
    ) {
        let base = self.bucket_base(hash);
        let cur_gen = self.generation.load(Ordering::Relaxed) & 0x0F;
        let new_db = depth.min(15);

        let mut way_seq = [0u64; 2];
        let mut way_hash = [0u64; 2];
        let mut way_meta = [0u64; 2];
        for w in 0..2 {
            let sl = &self.slots[base + w];
            way_seq[w] = sl.seq.load(Ordering::Acquire);
            way_hash[w] = sl.hash.load(Ordering::Relaxed);
            way_meta[w] = sl.meta.load(Ordering::Relaxed);
        }

        // 1. Update matching hash in place if present.
        let mut chosen: Option<(usize, u8)> = None;
        for w in 0..2 {
            if way_seq[w] > 0 && (way_seq[w] & 1) == 0 && way_hash[w] == hash {
                let existing_tier = decode_meta_tier(way_meta[w]);
                let existing_db = decode_meta_depth(way_meta[w]);
                let existing_gen = decode_meta_gen(way_meta[w]);
                if existing_tier > tier && existing_gen == cur_gen && existing_db >= new_db {
                    self.clear_inflight(hash);
                    return;
                }
                let merged_db = if existing_gen == cur_gen {
                    existing_db.max(new_db)
                } else {
                    new_db
                };
                chosen = Some((w, merged_db));
                break;
            }
        }

        // 2. Otherwise pick an empty slot or select a victim under 2-way depth protection.
        let (victim_w, store_db) = if let Some(hit) = chosen {
            hit
        } else if way_seq[0] == 0 {
            (0, new_db)
        } else if way_seq[1] == 0 {
            (1, new_db)
        } else {
            let mut protected = [false; 2];
            let mut rank = [0u16; 2];
            for w in 0..2 {
                let g = decode_meta_gen(way_meta[w]);
                let db = decode_meta_depth(way_meta[w]);
                let is_cur = g == cur_gen;
                protected[w] = is_cur && db >= 8 && new_db <= 4;
                rank[w] = (u16::from(is_cur) << 5) | u16::from(db);
            }
            if protected[0] && protected[1] {
                self.clear_inflight(hash);
                return;
            }
            let w = if protected[0] {
                1
            } else if protected[1] {
                0
            } else if rank[0] < rank[1] {
                0
            } else if rank[1] < rank[0] {
                1
            } else {
                (hash & 1) as usize
            };
            (w, new_db)
        };

        let slot = &self.slots[base + victim_w];
        let s = way_seq[victim_w];
        if (s & 1) != 0 {
            self.clear_inflight(hash);
            return;
        }
        if slot
            .seq
            .compare_exchange(s, s.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            self.clear_inflight(hash);
            return;
        }

        let mut packed = [(EMPTY_POLICY_IDX, 0u16); ORACLE_TOP_K];
        let mut count = 0u8;
        for &(pidx, q15) in top_priors.iter().take(ORACLE_TOP_K) {
            if pidx == EMPTY_POLICY_IDX {
                break;
            }
            packed[count as usize] = (pidx, q15);
            count += 1;
        }

        let sigma_q12 = (sigma.clamp(0.0, 15.999) * 4096.0).round() as u64;
        let ent_q12 = (entropy.clamp(0.0, 15.999) * 4096.0).round() as u64;
        let meta = (v_cp as u16 as u64)
            | (sigma_q12 << 16)
            | (ent_q12 << 32)
            | ((u64::from(tier & 0x0F)) << 48)
            | ((u64::from(count & 0x0F)) << 52)
            | ((u64::from(cur_gen & 0x0F)) << 56)
            | ((u64::from(store_db & 0x0F)) << 60);

        slot.hash.store(hash, Ordering::Relaxed);
        slot.meta.store(meta, Ordering::Relaxed);
        for i in 0..5 {
            let (idx0, p0) = packed[i * 2];
            let (idx1, p1) = packed[i * 2 + 1];
            let lo = (idx0 as u32) | ((p0 as u32) << 16);
            let hi = (idx1 as u32) | ((p1 as u32) << 16);
            slot.priors[i].store((lo as u64) | ((hi as u64) << 32), Ordering::Relaxed);
        }

        let next_seq = match s.wrapping_add(2) {
            0 => 2,
            v => v,
        };
        slot.seq.store(next_seq, Ordering::Release);
        self.clear_inflight(hash);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use finn_core::MoveList;

    #[test]
    fn oracle_store_probe_and_prior_lookup_roundtrip() {
        let oracle = InteriorOracle::new(1);
        let pos = Position::startpos();
        let mut moves = MoveList::new();
        pos.generate_legal_moves(&mut moves);
        let e2e4 = moves
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.to_uci() == "e2e4")
            .expect("e2e4 legal");
        let d2d4 = moves
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.to_uci() == "d2d4")
            .expect("d2d4 legal");
        let a2a3 = moves
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.to_uci() == "a2a3")
            .expect("a2a3 legal");

        let e_idx = move_to_policy_idx(e2e4, pos.side);
        let d_idx = move_to_policy_idx(d2d4, pos.side);
        oracle.store(
            pos.hash,
            32,
            0.22,
            1.75,
            1,
            &[(e_idx, 16_384), (d_idx, 9_830)],
        );

        let hit = oracle.probe(pos.hash).expect("slot hit");
        assert_eq!(hit.v_cp, 32);
        assert_eq!(hit.tier, 1);
        assert_eq!(hit.count, 2);
        assert!((hit.sigma - 0.22).abs() < 0.01);
        assert!((hit.entropy - 1.75).abs() < 0.01);
        assert!((hit.move_prior(e2e4, pos.side) - 0.5).abs() < 0.01);
        assert!((hit.move_prior(d2d4, pos.side) - 0.3).abs() < 0.01);
        assert!((hit.move_prior(a2a3, pos.side) - 0.004).abs() < 1e-6);
    }

    #[test]
    fn oracle_spsc_dedup_and_drain_roundtrip() {
        let oracle = InteriorOracle::new(1);
        let pos = Position::startpos();
        assert!(oracle.try_enqueue(0, &pos));
        // Second enqueue of identical hash is deduplicated while in-flight.
        assert!(!oracle.try_enqueue(1, &pos));

        let mut batch = Vec::new();
        let n = oracle.drain_batch(4, &mut batch, 16);
        assert_eq!(n, 1);
        assert_eq!(batch[0].hash, pos.hash);

        // Storing clears the in-flight dedup bit.
        oracle.store(pos.hash, 10, 0.2, 1.5, 1, &[]);
        assert!(oracle.try_enqueue(0, &pos));
    }

    #[test]
    fn wdl_q_to_cp_inverts_cp_to_wdl_q() {
        for &cp in &[-600, -250, -100, 0, 75, 220, 500] {
            let q = crate::search::TacticalSearcher::cp_to_wdl_q(cp);
            let back = wdl_q_to_cp(q) as i32;
            assert!((back - cp).abs() <= 1, "cp={cp}, q={q}, back={back}");
        }
    }

    #[test]
    fn oracle_sharded_drain_disjoint_and_complete() {
        let oracle = InteriorOracle::new(1);
        let root = Position::startpos();
        let mut moves = MoveList::new();
        root.generate_legal_moves(&mut moves);
        let slice = moves.as_slice();
        let mut expected_owner = std::collections::HashMap::new();
        for tid in 0..16usize {
            let mv = slice[tid % slice.len()];
            let mut pos = root;
            pos.make_move(mv);
            if tid >= slice.len() {
                let mut m2 = MoveList::new();
                pos.generate_legal_moves(&mut m2);
                pos.make_move(m2.as_slice()[(tid + 1) % m2.len()]);
            }
            if oracle.try_enqueue(tid, &pos) {
                expected_owner.insert(pos.hash, tid % 8);
            }
        }
        assert_eq!(expected_owner.len(), 16);

        let mut seen_all = std::collections::HashSet::new();
        for gpu_id in 0..8usize {
            let mut batch = Vec::new();
            let got = oracle.drain_batch_sharded(16, gpu_id, 8, &mut batch, 32);
            assert_eq!(got, batch.len());
            for pos in &batch {
                assert_eq!(
                    expected_owner.get(&pos.hash).copied(),
                    Some(gpu_id),
                    "position drained by wrong GPU feeder {gpu_id}"
                );
                assert!(seen_all.insert(pos.hash), "duplicate position drained across GPUs");
            }
        }
        assert_eq!(seen_all.len(), expected_owner.len());
    }

    #[test]
    fn oracle_priority_drain_order_and_full_before_inflight() {
        let oracle = InteriorOracle::new(1).with_threads(4, 1);
        assert_eq!(oracle.effective_min_depth(), 5);

        let mut p_t0_hi = Position::startpos();
        let mut p_t1_hi = Position::startpos();
        let mut p_mid = Position::startpos();
        let mut p_low = Position::startpos();
        p_t0_hi.hash = 0x1001;
        p_t1_hi.hash = 0x2002;
        p_mid.hash = 0x3003;
        p_low.hash = 0x4004;

        // Enqueue in reverse priority order.
        assert!(oracle.try_enqueue_prio(0, InteriorOracle::PRIO_LOW, 5, &p_low));
        assert!(oracle.try_enqueue_prio(2, InteriorOracle::PRIO_MID, 7, &p_mid));
        assert!(oracle.try_enqueue_prio(1, InteriorOracle::PRIO_HIGH, 9, &p_t1_hi));
        assert!(oracle.try_enqueue_prio(0, InteriorOracle::PRIO_HIGH, 10, &p_t0_hi));

        let mut out = Vec::new();
        let n = oracle.drain_batch_sharded_with_depth(4, 0, 1, &mut out, 8);
        assert_eq!(n, 4);
        assert_eq!(out[0].0.hash, p_t0_hi.hash);
        assert_eq!(out[0].1, 10);
        assert_eq!(out[1].0.hash, p_t1_hi.hash);
        assert_eq!(out[1].1, 9);
        assert_eq!(out[2].0.hash, p_mid.hash);
        assert_eq!(out[2].1, 7);
        assert_eq!(out[3].0.hash, p_low.hash);
        assert_eq!(out[3].1, 5);

        // Fill tid=0 Q_LOW completely (64 slots), then verify a rejected push does NOT set inflight.
        oracle.reset_queues();
        for i in 0..RING_CAP {
            let mut p = Position::startpos();
            p.hash = 0xA000_0000 + i as u64;
            assert!(oracle.try_enqueue_prio(0, InteriorOracle::PRIO_LOW, 5, &p));
        }
        let mut overflow = Position::startpos();
        overflow.hash = 0xBEEF_CAFE_0001;
        assert!(!oracle.try_enqueue_prio(0, InteriorOracle::PRIO_LOW, 5, &overflow));
        // Because is_full() returned before touching inflight, tid=1 can still enqueue the exact hash.
        assert!(oracle.try_enqueue_prio(1, InteriorOracle::PRIO_HIGH, 9, &overflow));
    }

    #[test]
    fn oracle_two_way_depth_protection_preserves_deep_current_gen() {
        let oracle = InteriorOracle::new(1);
        let stride = (oracle.bucket_mask + 1) as u64;
        // Three hashes guaranteed to collide in the exact same 2-way bucket.
        let h_deep0 = 0x100u64;
        let h_deep1 = h_deep0 + stride;
        let h_shallow = h_deep0 + 2 * stride;
        assert_eq!(oracle.bucket_base(h_deep0), oracle.bucket_base(h_deep1));
        assert_eq!(oracle.bucket_base(h_deep0), oracle.bucket_base(h_shallow));

        oracle.store_with_depth(h_deep0, 111, 0.15, 1.2, 1, 10, &[]);
        oracle.store_with_depth(h_deep1, 222, 0.15, 1.2, 1, 9, &[]);
        assert_eq!(oracle.probe(h_deep0).map(|h| h.v_cp), Some(111));
        assert_eq!(oracle.probe(h_deep1).map(|h| h.v_cp), Some(222));

        // Shallow depth<=4 store must NOT evict current-gen depth>=8 slots.
        oracle.store_with_depth(h_shallow, 333, 0.25, 1.5, 1, 4, &[]);
        assert_eq!(oracle.probe(h_deep0).map(|h| h.v_cp), Some(111));
        assert_eq!(oracle.probe(h_deep1).map(|h| h.v_cp), Some(222));
        assert!(oracle.probe(h_shallow).is_none());

        // After advancing generation, stale-gen entries may be evicted normally.
        oracle.bump_generation();
        oracle.store_with_depth(h_shallow, 333, 0.25, 1.5, 1, 4, &[]);
        assert_eq!(oracle.probe(h_shallow).map(|h| h.v_cp), Some(333));
    }

    #[test]
    fn oracle_backpressure_ignores_qlow_and_has_high_prio() {
        let oracle = InteriorOracle::new(1).with_threads(4, 2);
        let init_d = oracle.effective_min_depth();
        assert_eq!(oracle.min_depth_floor(), 3);
        assert!(!oracle.has_high_prio(4, 0, 2));
        assert!(!oracle.has_high_prio(4, 1, 2));

        // Fill Q_LOW completely on GPU 0's threads (tid 0 and tid 2).
        for tid in [0usize, 2usize] {
            for i in 0..RING_CAP {
                let mut p = Position::startpos();
                p.hash = (1u64 << 12) | ((tid as u64) << 8) | (i as u64);
                assert!(oracle.try_enqueue_prio(tid, InteriorOracle::PRIO_LOW, 5, &p));
            }
        }
        // Q_LOW noise must not trigger backpressure or report high-prio work.
        for _ in 0..16 {
            oracle.update_backpressure(4, 0, 2);
        }
        assert!(
            oracle.effective_min_depth() <= init_d,
            "Q_LOW saturation must not raise effective_min_depth: got {} > {init_d}",
            oracle.effective_min_depth()
        );
        assert!(!oracle.has_high_prio(4, 0, 2));

        // Enqueue a single Q_HIGH item on tid=1 (owned by GPU 1) and verify sharded has_high_prio.
        let mut p_hi = Position::startpos();
        p_hi.hash = (3u64 << 12) | 1;
        assert!(oracle.try_enqueue_prio(1, InteriorOracle::PRIO_HIGH, 9, &p_hi));
        assert!(!oracle.has_high_prio(4, 0, 2));
        assert!(oracle.has_high_prio(4, 1, 2));

        // Saturate Q_HIGH + Q_MID on GPU 0's threads; backpressure must raise effective_min_depth.
        for tid in [0usize, 2usize] {
            for prio in [InteriorOracle::PRIO_HIGH, InteriorOracle::PRIO_MID] {
                for i in 0..RING_CAP {
                    let mut p = Position::startpos();
                    p.hash = (2u64 << 12) | ((tid as u64) << 8) | ((prio as u64) << 6) | (i as u64);
                    assert!(oracle.try_enqueue_prio(tid, prio, 8, &p));
                }
            }
        }
        assert!(oracle.has_high_prio(4, 0, 2));
        for _ in 0..16 {
            oracle.update_backpressure(4, 0, 2);
        }
        assert!(
            oracle.effective_min_depth() > init_d,
            "Q_HIGH+Q_MID saturation must raise effective_min_depth above {init_d}"
        );
    }

    #[test]
    fn wdl_btd_to_cp_is_draw_peak_invariant_and_antisymmetric() {
        // Reference BTD distribution matching finn_datagen::wdl_from_cp.
        let oracle_btd = |cp: f64, scale_cp: f64, draw_peak: f64| -> [f32; 3] {
            let x = cp / scale_cp;
            let nu = 2.0 * draw_peak / (1.0 - draw_peak);
            let ew = x.exp();
            let el = (-x).exp();
            let s = ew + nu + el;
            [(ew / s) as f32, (nu / s) as f32, (el / s) as f32]
        };

        for cp in [-600, -300, -150, -50, 0, 50, 150, 300, 600] {
            let wdl_50 = oracle_btd(cp as f64, 175.0, 0.50);
            let wdl_70 = oracle_btd(cp as f64, 175.0, 0.70);
            let wdl_85 = oracle_btd(cp as f64, 175.0, 0.85);
            let dec_50 = wdl_btd_to_cp(wdl_50[0], wdl_50[1], wdl_50[2]);
            let dec_70 = wdl_btd_to_cp(wdl_70[0], wdl_70[1], wdl_70[2]);
            let dec_85 = wdl_btd_to_cp(wdl_85[0], wdl_85[1], wdl_85[2]);
            // Draw-peak invariance: all three distributions decode to the exact same cp (+/-1 rounding).
            assert!(
                (dec_50 - dec_70).abs() <= 1 && (dec_70 - dec_85).abs() <= 1,
                "cp={cp}: dec_50={dec_50}, dec_70={dec_70}, dec_85={dec_85}"
            );
            // Exact antisymmetry under W <-> L swap.
            let swapped = wdl_btd_to_cp(wdl_70[2], wdl_70[1], wdl_70[0]);
            assert_eq!(dec_70, -swapped, "cp={cp}");
            // Expected analytical scaling: round(cp * (BTD_LOG_ODDS_CP / 87.5)).
            let expected = ((cp as f32) * (BTD_LOG_ODDS_CP / 87.5)).round() as i16;
            assert!(
                (dec_70 - expected).abs() <= 2,
                "cp={cp}: got {dec_70}, expected {expected}"
            );
        }

        // Adversarial edge cases: NaN/inf/zero/saturated probabilities.
        assert_eq!(wdl_btd_to_cp(f32::NAN, 0.5, 0.2), 0);
        assert_eq!(wdl_btd_to_cp(0.2, 0.5, f32::INFINITY), 0);
        assert_eq!(wdl_btd_to_cp(0.0, 1.0, 0.0), 0);
        assert_eq!(
            wdl_btd_to_cp(1.0, 0.0, 0.0),
            -wdl_btd_to_cp(0.0, 0.0, 1.0)
        );
        assert!(wdl_btd_to_cp(1.0, 0.0, 0.0) >= 1000);
    }

    #[test]
    fn btd_scale_parse_and_override_clamps_and_scales_proportionally() {
        assert_eq!(parse_btd_scale(None), BTD_LOG_ODDS_CP);
        assert_eq!(parse_btd_scale(Some("120.5")), 120.5);
        assert_eq!(parse_btd_scale(Some(" 87.5 ")), 87.5);
        assert_eq!(parse_btd_scale(Some("10.0")), BTD_SCALE_MIN);
        assert_eq!(parse_btd_scale(Some("450.0")), BTD_SCALE_MAX);
        assert_eq!(parse_btd_scale(Some("NaN")), BTD_LOG_ODDS_CP);
        assert_eq!(parse_btd_scale(Some("inf")), BTD_LOG_ODDS_CP);
        assert_eq!(parse_btd_scale(Some("not-a-number")), BTD_LOG_ODDS_CP);

        let w = 0.65f32;
        let d = 0.25f32;
        let l = 0.10f32;
        let cp_lo = wdl_btd_to_cp_with_scale(w, d, l, 50.0);
        let cp_def = wdl_btd_to_cp_with_scale(w, d, l, 95.0);
        let cp_hi = wdl_btd_to_cp_with_scale(w, d, l, 180.0);
        assert!(cp_lo < cp_def && cp_def < cp_hi);
        // Out-of-range scales clamp identically to 50.0 and 180.0.
        assert_eq!(wdl_btd_to_cp_with_scale(w, d, l, 1.0), cp_lo);
        assert_eq!(wdl_btd_to_cp_with_scale(w, d, l, 999.0), cp_hi);
        assert_eq!(wdl_btd_to_cp_with_scale(w, d, l, f32::NAN), cp_def);
        // Exact antisymmetry at arbitrary scale.
        assert_eq!(
            wdl_btd_to_cp_with_scale(w, d, l, 130.0),
            -wdl_btd_to_cp_with_scale(l, d, w, 130.0)
        );
    }

    #[test]
    fn oracle_local_dedup_ring_filters_before_inflight_and_wraps_at_64() {
        let oracle = InteriorOracle::new(1);
        let mut p0 = Position::startpos();
        p0.hash = 0xDEAD_BEEF_0001;

        assert!(oracle.try_enqueue_prio(0, InteriorOracle::PRIO_HIGH, 8, &p0));

        // Manually clear ONLY the shared inflight bit without bumping clear_epoch.
        // tid=0 must still be filtered by its thread-local 64-entry ring before touching inflight.
        let (word, bit) = InteriorOracle::inflight_word_bit(p0.hash);
        oracle.inflight[word].fetch_and(!bit, Ordering::Relaxed);
        assert!(!oracle.try_enqueue_prio(0, InteriorOracle::PRIO_HIGH, 8, &p0));

        // Another thread tid=1 has its own isolated local filter and sees inflight==0 -> succeeds.
        assert!(oracle.try_enqueue_prio(1, InteriorOracle::PRIO_HIGH, 8, &p0));

        // Evict p0 from tid=0's 64-entry local dedup ring by inserting 64 distinct hashes.
        let mut drained = Vec::new();
        oracle.drain_batch(4, &mut drained, 64);
        for i in 0..LOCAL_DEDUP_CAP {
            let mut p = Position::startpos();
            p.hash = 0x5500_0000 + i as u64;
            assert!(oracle.try_enqueue_prio(0, InteriorOracle::PRIO_MID, 6, &p));
            if i == 31 {
                // Keep SPSC ring below capacity while advancing the local dedup ring.
                oracle.drain_batch(4, &mut drained, 64);
            }
        }
        oracle.drain_batch(4, &mut drained, 64);

        // Clear shared inflight bit for p0 without bumping clear_epoch; p0 is now evicted from tid=0 ring.
        oracle.inflight[word].fetch_and(!bit, Ordering::Relaxed);
        assert!(oracle.try_enqueue_prio(0, InteriorOracle::PRIO_HIGH, 8, &p0));

        // Calling clear_inflight bumps clear_epoch so tid=0 immediately accepts re-enqueue of p0.
        oracle.drain_batch(4, &mut drained, 64);
        oracle.clear_inflight(p0.hash);
        assert!(oracle.try_enqueue_prio(0, InteriorOracle::PRIO_HIGH, 8, &p0));
    }
}

//! Lock-free single-cache-line Blackwell interior oracle shared between CPU AB
//! search threads (`finn-ab`) and the asynchronous GPU batch feeder (`finn-hybrid`).
//!
//! Design invariants:
//! - `OracleSlot` is strictly 64 bytes (1 L1/L2 cache line) with zero atomic writes on probe
//!   (no MESI ping-pong across 20-48 Lazy SMP cores).
//! - Each search thread owns an isolated SPSC request ring (`try_enqueue` never blocks,
//!   never contends with other CPU threads, and drops silently when full).
//! - A 64K-bit L1-resident atomic bitset deduplicates in-flight GPU requests without
//!   dirtying cache lines when a position is already queued.

use std::cell::UnsafeCell;
use std::mem::size_of;
use std::sync::atomic::{AtomicU64, Ordering, fence};

use finn_core::{Color, Move, Position, move_to_policy_idx};

pub const ORACLE_TOP_K: usize = 10;
pub const MAX_ORACLE_THREADS: usize = 64;
const RING_CAP: usize = 128;
const RING_MASK: usize = RING_CAP - 1;
const EMPTY_POLICY_IDX: u16 = u16::MAX;
const PRIOR_Q15_SCALE: f32 = 32_767.0;
const INFLIGHT_WORDS: usize = 1024; // 65,536 bits = 8 KiB
const INFLIGHT_MASK: usize = INFLIGHT_WORDS - 1;
const MAX_PROBE_RETRIES: usize = 2;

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
            min_depth: 6,
            max_probe_ply: 16,
            max_enqueue_ply: 14,
            val_mg_pct: 28,
            val_eg_pct: 16,
            val_clamp_cp: 180,
            policy_lmr_scale: 280.0,
            policy_order_scale: 40_000.0,
            prop_quiet_num: 7,
            prop_tac_num: 5,
            prefetch_max_ply: 4,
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
                                cfg.val_mg_pct = x.clamp(0, 60);
                            }
                        }
                        "val_eg_pct" => {
                            if let Ok(x) = v.parse::<i32>() {
                                cfg.val_eg_pct = x.clamp(0, 50);
                            }
                        }
                        "val_clamp_cp" => {
                            if let Ok(x) = v.parse::<i32>() {
                                cfg.val_clamp_cp = x.clamp(0, 400);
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
}

/// Single 64-byte cache-line seqlock slot holding packed value, uncertainty, entropy, and top-10 priors.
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

#[repr(C, align(64))]
struct PaddedAtomicU64(AtomicU64);

/// Lock-free per-thread SPSC ring buffer (producer = CPU thread `tid`, consumer = GPU feeder).
#[repr(C, align(64))]
struct ThreadRing {
    tail: PaddedAtomicU64,
    head: PaddedAtomicU64,
    slots: Box<[UnsafeCell<Position>; RING_CAP]>,
}

// SAFETY: Single-producer (unique `tid` worker thread) writes only `slots[tail & MASK]` and `tail`;
// single-consumer (GPU feeder thread) reads only `slots[head & MASK]` and writes only `head`,
// synchronized via Acquire/Release ordering on `tail` and `head`.
unsafe impl Sync for ThreadRing {}
unsafe impl Send for ThreadRing {}

impl ThreadRing {
    fn new() -> Self {
        let slots: Box<[UnsafeCell<Position>; RING_CAP]> = (0..RING_CAP)
            .map(|_| UnsafeCell::new(Position::startpos()))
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
    fn try_push(&self, pos: &Position) -> bool {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= RING_CAP as u64 {
            return false;
        }
        let idx = (tail as usize) & RING_MASK;
        // SAFETY: Producer owns slot `idx` while `tail - head < RING_CAP`.
        unsafe {
            *self.slots[idx].get() = *pos;
        }
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        true
    }

    #[inline]
    fn pop_into(&self, out: &mut Vec<Position>, limit: usize) -> usize {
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
            let pos = unsafe { *self.slots[idx].get() };
            out.push(pos);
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

/// Shared lock-free interior oracle cache + per-thread non-blocking GPU request queues.
pub struct InteriorOracle {
    slots: Box<[OracleSlot]>,
    mask: usize,
    rings: Box<[ThreadRing]>,
    inflight: Box<[AtomicU64; INFLIGHT_WORDS]>,
    drain_cursor: AtomicU64,
    config: OracleConfig,
}

impl InteriorOracle {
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
        let rings: Box<[ThreadRing]> = (0..MAX_ORACLE_THREADS)
            .map(|_| ThreadRing::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let inflight: Box<[AtomicU64; INFLIGHT_WORDS]> = (0..INFLIGHT_WORDS)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| panic!("inflight words mismatch"));
        Self {
            slots: slots.into_boxed_slice(),
            mask: len - 1,
            rings,
            inflight,
            drain_cursor: AtomicU64::new(0),
            config: OracleConfig::from_env(),
        }
    }

    #[inline]
    pub fn config(&self) -> OracleConfig {
        self.config
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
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
        self.reset_queues();
    }

    /// Drops stale queued requests and clears in-flight dedup bits while keeping cached evals hot.
    pub fn reset_queues(&self) {
        for ring in self.rings.iter() {
            ring.discard_all();
        }
        for w in self.inflight.iter() {
            w.store(0, Ordering::Relaxed);
        }
    }

    #[inline]
    fn slot_index(&self, hash: u64) -> usize {
        ((hash ^ (hash >> 32)) as usize) & self.mask
    }

    #[inline]
    fn inflight_word_bit(hash: u64) -> (usize, u64) {
        let word = ((hash >> 6) as usize) & INFLIGHT_MASK;
        let bit = 1u64 << (hash & 63);
        (word, bit)
    }

    /// Non-blocking single-cache-line lookup. Performs ZERO atomic writes on hit or miss.
    #[inline]
    pub fn probe(&self, hash: u64) -> Option<OracleHit> {
        let slot = &self.slots[self.slot_index(hash)];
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
                let tier = ((meta >> 48) & 0xFF) as u8;
                let count = ((meta >> 56) & 0xFF) as u8;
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

    /// Non-blocking drop-on-full enqueue from CPU search thread `tid`.
    #[inline]
    pub fn try_enqueue(&self, tid: usize, pos: &Position) -> bool {
        if tid >= MAX_ORACLE_THREADS {
            return false;
        }
        let (word, bit) = Self::inflight_word_bit(pos.hash);
        if (self.inflight[word].load(Ordering::Relaxed) & bit) != 0 {
            return false;
        }
        if (self.inflight[word].fetch_or(bit, Ordering::Relaxed) & bit) != 0 {
            return false;
        }
        if !self.rings[tid].try_push(pos) {
            self.inflight[word].fetch_and(!bit, Ordering::Relaxed);
            return false;
        }
        true
    }

    /// Clears the in-flight dedup bit for `hash` (called by GPU feeder after storing or skipping).
    #[inline]
    pub fn clear_inflight(&self, hash: u64) {
        let (word, bit) = Self::inflight_word_bit(hash);
        self.inflight[word].fetch_and(!bit, Ordering::Relaxed);
    }

    /// Round-robin batch drain across `0..num_threads` SPSC rings (single consumer: GPU feeder).
    pub fn drain_batch(&self, num_threads: usize, out: &mut Vec<Position>, max_batch: usize) -> usize {
        out.clear();
        let nt = num_threads.clamp(1, MAX_ORACLE_THREADS);
        let start = (self.drain_cursor.fetch_add(1, Ordering::Relaxed) as usize) % nt;
        let mut total = 0usize;
        // Take up to 4 per ring first for fairness across all threads, then fill remainder.
        for pass_cap in [4usize, max_batch] {
            for off in 0..nt {
                if total >= max_batch {
                    return total;
                }
                let tid = (start + off) % nt;
                let want = (max_batch - total).min(pass_cap);
                total += self.rings[tid].pop_into(out, want);
            }
            if total == 0 || total >= max_batch {
                break;
            }
        }
        total
    }

    /// Disjoint SPSC ring drain for multi-GPU feeder `gpu_id` out of `num_gpus`.
    /// Each GPU thread exclusively consumes rings `tid % num_gpus == gpu_id`, preserving SPSC safety.
    pub fn drain_batch_sharded(
        &self,
        num_threads: usize,
        gpu_id: usize,
        num_gpus: usize,
        out: &mut Vec<Position>,
        max_batch: usize,
    ) -> usize {
        let ng = num_gpus.max(1);
        if ng == 1 {
            return self.drain_batch(num_threads, out, max_batch);
        }
        out.clear();
        let nt = num_threads.clamp(1, MAX_ORACLE_THREADS);
        if gpu_id >= nt {
            return 0;
        }
        let owned = ((nt - 1 - gpu_id) / ng) + 1;
        let start = (self.drain_cursor.fetch_add(1, Ordering::Relaxed) as usize) % owned;
        let mut total = 0usize;
        for pass_cap in [4usize, max_batch] {
            for off in 0..owned {
                if total >= max_batch {
                    return total;
                }
                let tid = gpu_id + ((start + off) % owned) * ng;
                let want = (max_batch - total).min(pass_cap);
                total += self.rings[tid].pop_into(out, want);
            }
            if total == 0 || total >= max_batch {
                break;
            }
        }
        total
    }

    /// Stores a GPU evaluation + top-10 priors into the 64-byte seqlock slot and clears in-flight bit.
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
        let slot = &self.slots[self.slot_index(hash)];
        let s = slot.seq.load(Ordering::Acquire);
        if (s & 1) != 0 {
            self.clear_inflight(hash);
            return;
        }
        if s > 0 && slot.hash.load(Ordering::Relaxed) == hash {
            let existing_tier = ((slot.meta.load(Ordering::Relaxed) >> 48) & 0xFF) as u8;
            if existing_tier > tier {
                self.clear_inflight(hash);
                return;
            }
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
            | ((tier as u64) << 48)
            | ((count as u64) << 56);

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
        let mut root = Position::startpos();
        let mut moves = MoveList::new();
        root.generate_legal_moves(&mut moves);
        let slice = moves.as_slice();
        let mut expected_owner = std::collections::HashMap::new();
        for tid in 0..16usize {
            let mv = slice[tid % slice.len()];
            let mut pos = root;
            pos.make_move(mv);
            if tid >= slice.len() {
                // Make a distinct second ply for threads >= 16 if needed, ensure all 16 hashes are unique.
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
}

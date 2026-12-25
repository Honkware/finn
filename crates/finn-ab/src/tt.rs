use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU64, Ordering};

use finn_core::Move;

use crate::search::{MATE_SCORE, MATE_THRESHOLD};

pub const TT_EVAL_NONE: i16 = i16::MIN;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum ProbeBound {
    Exact = 1,
    Lower = 2,
    Upper = 3,
}

impl ProbeBound {
    #[inline]
    fn from_bits(bits: u8) -> Option<Self> {
        match bits {
            1 => Some(ProbeBound::Exact),
            2 => Some(ProbeBound::Lower),
            3 => Some(ProbeBound::Upper),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TtEntry {
    pub best_move: Move,
    pub score: i16,
    pub depth: u8,
    pub bound: ProbeBound,
    pub static_eval: i16,
    pub was_pv: bool,
    pub had_oracle: bool,
}

const CLUSTER_SLOTS: usize = 6;

#[inline]
fn tt_tag16(hash: u64) -> u16 {
    // Mix lower 32 bits asymmetrically so the tag stays orthogonal to top-bit fast-range cluster indexing up to 256 GiB.
    (hash as u16) ^ ((hash >> 16) as u16).rotate_left(5)
}

#[inline]
fn fold_data16(data: u64) -> u16 {
    let x = data ^ (data >> 32);
    (x as u16) ^ ((x >> 16) as u16)
}

#[repr(C, align(64))]
struct TtCluster {
    keys: [AtomicU16; CLUSTER_SLOTS],
    _pad: [u16; 2],
    data: [AtomicU64; CLUSTER_SLOTS],
}

const _: () = assert!(std::mem::size_of::<TtCluster>() == 64);
const _: () = assert!(std::mem::align_of::<TtCluster>() == 64);

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
}

#[cfg(target_os = "linux")]
const MADV_HUGEPAGE_ADVISORY: std::ffi::c_int = 14;

/// Lockless XOR-verified 6-way cache-line-clustered transposition table.
pub struct TranspositionTable {
    clusters: Box<[TtCluster]>,
    generation: AtomicU8,
}

impl TranspositionTable {
    #[inline]
    fn cluster_idx(&self, hash: u64) -> usize {
        ((hash as u128).wrapping_mul(self.clusters.len() as u128) >> 64) as usize
    }

    pub fn new(mb: usize) -> Self {
        Self::new_parallel(mb, 1)
    }

    pub fn new_kb(kb: usize) -> Self {
        Self::new_bytes(kb.saturating_mul(1024), 1)
    }

    pub fn new_parallel(mb: usize, threads: usize) -> Self {
        Self::new_bytes(mb.saturating_mul(1024 * 1024), threads)
    }

    fn new_bytes(requested_bytes: usize, threads: usize) -> Self {
        let cluster_bytes = std::mem::size_of::<TtCluster>();
        let len = (requested_bytes / cluster_bytes).max(256);
        let layout = std::alloc::Layout::array::<TtCluster>(len).expect("TT layout overflow");
        // SAFETY: `TtCluster` is `#[repr(C, align(64))]` containing only atomic integers and padding;
        // zeroed memory represents empty slots (`keys = 0, data = 0`), and `Vec::from_raw_parts`
        // matches the exact allocation layout for subsequent `into_boxed_slice` deallocation.
        let clusters: Box<[TtCluster]> = unsafe {
            let ptr = std::alloc::alloc_zeroed(layout).cast::<TtCluster>();
            assert!(!ptr.is_null(), "transposition table OOM for {requested_bytes} bytes");
            #[cfg(target_os = "linux")]
            if layout.size() >= 2 * 1024 * 1024 {
                // Transparent hugepages are a best-effort hint for multi-MiB tables; skip for L2-sized micro-TTs.
                let _thp_rc = madvise(
                    ptr.cast::<std::ffi::c_void>(),
                    layout.size(),
                    MADV_HUGEPAGE_ADVISORY,
                );
            }
            Vec::from_raw_parts(ptr, len, len).into_boxed_slice()
        };
        let tt = Self {
            clusters,
            generation: AtomicU8::new(1),
        };
        if threads > 1 && len >= 4096 {
            tt.clear_parallel(threads);
        }
        tt
    }

    pub fn clear(&self) {
        self.clear_parallel(1);
    }

    pub fn clear_parallel(&self, threads: usize) {
        let workers = threads.clamp(1, 64).min(self.clusters.len().max(1));
        if workers <= 1 || self.clusters.len() < 4096 {
            for cluster in self.clusters.iter() {
                for i in 0..CLUSTER_SLOTS {
                    cluster.keys[i].store(0, Ordering::Relaxed);
                    cluster.data[i].store(0, Ordering::Relaxed);
                }
            }
        } else {
            let chunk_size = self.clusters.len().div_ceil(workers);
            std::thread::scope(|s| {
                for chunk in self.clusters.chunks(chunk_size) {
                    s.spawn(move || {
                        for cluster in chunk {
                            for i in 0..CLUSTER_SLOTS {
                                cluster.keys[i].store(0, Ordering::Relaxed);
                                cluster.data[i].store(0, Ordering::Relaxed);
                            }
                        }
                    });
                }
            });
        }
        self.generation.store(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn new_search(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.clusters.len() * CLUSTER_SLOTS
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.clusters.is_empty()
    }

    #[inline]
    pub fn prefetch(&self, hash: u64) {
        let idx = self.cluster_idx(hash);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `idx < self.clusters.len()`, and `_mm_prefetch` is a non-faulting hint.
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let ptr = self.clusters.as_ptr().add(idx).cast::<i8>();
            _mm_prefetch(ptr, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = idx;
    }

    #[inline]
    pub fn probe(&self, hash: u64) -> Option<TtEntry> {
        let cluster = &self.clusters[self.cluster_idx(hash)];
        let tag = tt_tag16(hash);
        for i in 0..CLUSTER_SLOTS {
            let data = cluster.data[i].load(Ordering::Relaxed);
            if data == 0 {
                continue;
            }
            let key_xor = cluster.keys[i].load(Ordering::Relaxed);
            if (key_xor ^ fold_data16(data)) == tag {
                let bound = ProbeBound::from_bits(((data >> 40) & 0x03) as u8)?;
                return Some(TtEntry {
                    best_move: Move((data & 0xFFFF) as u16),
                    score: ((data >> 16) & 0xFFFF) as u16 as i16,
                    depth: ((data >> 32) & 0x7F) as u8,
                    bound,
                    static_eval: ((data >> 48) & 0xFFFF) as u16 as i16,
                    was_pv: ((data >> 47) & 1) != 0,
                    had_oracle: ((data >> 39) & 1) != 0,
                });
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn store(
        &self,
        hash: u64,
        best_move: Move,
        score: i32,
        depth: u8,
        bound: ProbeBound,
        static_eval: i32,
        was_pv: bool,
    ) {
        self.store_with_oracle(hash, best_move, score, depth, bound, static_eval, was_pv, false);
    }

    /// Stores a TT entry with a 1-bit `had_oracle` tag packed into bit 39 of `TtCluster::data`
    /// (`depth` uses bits `32..=38` since `MAX_PLY = 96 < 128`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn store_with_oracle(
        &self,
        hash: u64,
        best_move: Move,
        score: i32,
        depth: u8,
        bound: ProbeBound,
        static_eval: i32,
        was_pv: bool,
        had_oracle: bool,
    ) {
        let cluster = &self.clusters[self.cluster_idx(hash)];
        let tag = tt_tag16(hash);
        let age = self.generation.load(Ordering::Relaxed) & 0x1F;
        let depth = depth.min(127);

        let mut target_idx = 0usize;
        let mut first_empty: Option<usize> = None;
        let mut lowest_priority = i32::MAX;
        let mut mv_to_store = best_move;

        for i in 0..CLUSTER_SLOTS {
            let old_data = cluster.data[i].load(Ordering::Relaxed);
            if old_data == 0 {
                if first_empty.is_none() {
                    first_empty = Some(i);
                }
                continue;
            }
            let old_key_xor = cluster.keys[i].load(Ordering::Relaxed);
            let same_key = (old_key_xor ^ fold_data16(old_data)) == tag;
            let old_depth = ((old_data >> 32) & 0x7F) as u8;
            let old_had_oracle = ((old_data >> 39) & 1) != 0;
            let old_age = ((old_data >> 42) & 0x1F) as u8;
            let old_bound = ((old_data >> 40) & 0x03) as u8;
            let old_was_pv = ((old_data >> 47) & 1) != 0;

            if same_key {
                if mv_to_store == Move::NONE {
                    mv_to_store = Move((old_data & 0xFFFF) as u16);
                }
                let age_dist = age.wrapping_sub(old_age) & 0x1F;
                let exact_protected = old_bound == ProbeBound::Exact as u8
                    && bound != ProbeBound::Exact
                    && depth < old_depth
                    && !(had_oracle && !old_had_oracle);
                let replace = !exact_protected
                    && if depth <= 1 {
                        old_depth <= depth
                            || (old_depth as i32) <= (depth as i32) + 4 * (age_dist as i32) - 4
                    } else {
                        bound == ProbeBound::Exact
                            || (had_oracle && !old_had_oracle)
                            || (depth as i32 + 4 + 2 * i32::from(was_pv)
                                > old_depth as i32 + 2 * i32::from(old_was_pv)
                                    - 4 * (age_dist as i32))
                    };
                if !replace {
                    let old_mv = Move((old_data & 0xFFFF) as u16);
                    if old_mv == Move::NONE && best_move != Move::NONE {
                        let patched = (old_data & !0xFFFFu64) | (best_move.0 as u64);
                        cluster.data[i].store(patched, Ordering::Relaxed);
                        cluster.keys[i].store(tag ^ fold_data16(patched), Ordering::Relaxed);
                    }
                    return;
                }
                target_idx = i;
                first_empty = None;
                break;
            }

            let age_dist = age.wrapping_sub(old_age) & 0x1F;
            let priority = (old_depth as i32)
                - 8 * (age_dist as i32)
                + if old_bound == ProbeBound::Exact as u8 {
                    2
                } else {
                    0
                }
                + if old_was_pv { 2 } else { 0 };
            if priority < lowest_priority {
                lowest_priority = priority;
                target_idx = i;
            }
        }
        if let Some(empty_idx) = first_empty {
            target_idx = empty_idx;
        }

        let packed_score = score.clamp(-MATE_SCORE, MATE_SCORE) as i16 as u16;
        let packed_eval = if static_eval.abs() > MATE_THRESHOLD {
            TT_EVAL_NONE as u16
        } else {
            static_eval as i16 as u16
        };
        let data = (mv_to_store.0 as u64)
            | ((packed_score as u64) << 16)
            | ((depth as u64) << 32)
            | (u64::from(had_oracle) << 39)
            | ((bound as u64) << 40)
            | ((age as u64) << 42)
            | (u64::from(was_pv) << 47)
            | ((packed_eval as u64) << 48);

        cluster.data[target_idx].store(data, Ordering::Relaxed);
        cluster.keys[target_idx].store(tag ^ fold_data16(data), Ordering::Relaxed);
    }
}

#[inline]
pub fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_THRESHOLD {
        score + ply as i32
    } else if score <= -MATE_THRESHOLD {
        score - ply as i32
    } else {
        score
    }
}

#[inline]
pub fn score_from_tt(score: i16, ply: usize) -> i32 {
    let s = score as i32;
    if s >= MATE_THRESHOLD {
        s - ply as i32
    } else if s <= -MATE_THRESHOLD {
        s + ply as i32
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tt_preserves_best_move_on_non_replace() {
        let tt = TranspositionTable::new(1);
        let h = 0x1234_5678_9ABC_DEF0u64;
        tt.store(h, Move::NONE, 120, 12, ProbeBound::Upper, 45, true);
        // Shallower entry fails replace gate, but must still backfill the missing move.
        tt.store(h, Move(777), 90, 2, ProbeBound::Lower, 45, false);
        let entry = tt.probe(h).expect("entry present");
        assert_eq!(entry.depth, 12);
        assert_eq!(entry.score, 120);
        assert_eq!(entry.bound, ProbeBound::Upper);
        assert_eq!(entry.best_move, Move(777));
        assert!(!entry.had_oracle);
        // Existing non-empty move must not be overwritten on a subsequent non-replace store.
        tt.store(h, Move(888), 80, 2, ProbeBound::Lower, 45, false);
        let entry2 = tt.probe(h).expect("entry present");
        assert_eq!(entry2.best_move, Move(777));
    }

    #[test]
    fn tt_had_oracle_bit39_roundtrip_all_depths() {
        let tt = TranspositionTable::new(1);
        for d in 0u8..=96 {
            for &had_oracle in &[false, true] {
                let h = 0x9E37_79B9_7F4A_7C15u64
                    .wrapping_mul((d as u64 + 1) * 2 + u64::from(had_oracle));
                let bound = match d % 3 {
                    0 => ProbeBound::Exact,
                    1 => ProbeBound::Lower,
                    _ => ProbeBound::Upper,
                };
                let was_pv = (d & 1) == 0;
                let score = -400 + (d as i32) * 7;
                let eval = -200 + (d as i32) * 3;
                tt.store_with_oracle(h, Move(10 + d as u16), score, d, bound, eval, was_pv, had_oracle);
                let e = tt.probe(h).expect("entry present");
                assert_eq!(e.depth, d, "depth corrupted for d={d} had_oracle={had_oracle}");
                assert_eq!(e.had_oracle, had_oracle);
                assert_eq!(e.bound, bound);
                assert_eq!(e.was_pv, was_pv);
                assert_eq!(e.score, score as i16);
                assert_eq!(e.static_eval, eval as i16);
                assert_eq!(e.best_move, Move(10 + d as u16));
            }
        }
        // Oracle-informed entry refreshes a deeper stale pure-NNUE entry in place.
        let h_stale = 0x5555_AAAA_1111_2222u64;
        tt.store(h_stale, Move(50), 10, 14, ProbeBound::Lower, 10, false);
        assert!(!tt.probe(h_stale).expect("stale entry").had_oracle);
        tt.store_with_oracle(h_stale, Move(51), 110, 6, ProbeBound::Lower, 10, false, true);
        let refreshed = tt.probe(h_stale).expect("refreshed entry");
        assert!(refreshed.had_oracle);
        assert_eq!(refreshed.depth, 6);
        assert_eq!(refreshed.score, 110);
    }

    #[test]
    fn oracle_six_slot_tt_roundtrip_and_orthogonality() {
        let tt = TranspositionTable::new(1);
        assert_eq!(tt.len() % CLUSTER_SLOTS, 0);
        let clusters = tt.len() / CLUSTER_SLOTS;
        assert_eq!(clusters, (1024 * 1024) / 64);

        // Verify 6 distinct hashes sharing the exact same top-bit cluster index all coexist cleanly.
        let mut same_cluster = Vec::new();
        let target_cluster = tt.cluster_idx(0xABCD_0000_0000_0000u64);
        let mut h = 0xABCD_0000_0000_0001u64;
        while same_cluster.len() < CLUSTER_SLOTS {
            if tt.cluster_idx(h) == target_cluster {
                same_cluster.push(h);
            }
            h = h.wrapping_add(0x0001_0001_0001u64);
        }
        for (i, &key) in same_cluster.iter().enumerate() {
            let bound = match i % 3 {
                0 => ProbeBound::Exact,
                1 => ProbeBound::Lower,
                _ => ProbeBound::Upper,
            };
            tt.store(
                key,
                Move(100 + i as u16),
                -250 + (i as i32) * 90,
                4 + i as u8,
                bound,
                -100 + (i as i32) * 45,
                i % 2 == 0,
            );
        }
        for (i, &key) in same_cluster.iter().enumerate() {
            let e = tt.probe(key).expect("6-slot cluster entry present");
            assert_eq!(e.best_move, Move(100 + i as u16));
            assert_eq!(e.score, -250 + (i as i16) * 90);
            assert_eq!(e.depth, 4 + i as u8);
            assert_eq!(e.static_eval, -100 + (i as i16) * 45);
            assert_eq!(e.was_pv, i % 2 == 0);
        }
    }

    #[test]
    fn cross_move_qsearch_does_not_evict_deep_pv() {
        let tt = TranspositionTable::new(1);
        let h = 0x0123_4567_89AB_CDEFu64;
        tt.store(h, Move(555), 42, 16, ProbeBound::Exact, 30, true);
        tt.new_search();
        // Depth-0 QSearch store on the next move must preserve the deep Exact PV entry.
        tt.store(h, Move::NONE, -10, 0, ProbeBound::Upper, 30, false);
        let entry = tt.probe(h).expect("deep PV entry preserved");
        assert_eq!(entry.depth, 16);
        assert_eq!(entry.score, 42);
        assert_eq!(entry.bound, ProbeBound::Exact);
        assert_eq!(entry.best_move, Move(555));
        assert!(entry.was_pv);
    }

    #[test]
    fn tt_preserves_exact_over_shallower_pv_bound() {
        let tt = TranspositionTable::new(1);
        let h = 0xDEAD_BEEF_CAFE_0001u64;
        tt.store(h, Move(111), 85, 10, ProbeBound::Exact, 40, true);
        // Shallower PV bound previously passed the +4/+2 depth bonus gate and clobbered Exact.
        tt.store(h, Move(222), 140, 8, ProbeBound::Lower, 40, true);
        let kept = tt.probe(h).expect("exact entry preserved");
        assert_eq!(kept.depth, 10);
        assert_eq!(kept.score, 85);
        assert_eq!(kept.bound, ProbeBound::Exact);
        assert_eq!(kept.best_move, Move(111));

        // Same or deeper bound is permitted to replace Exact.
        tt.store(h, Move(333), 95, 10, ProbeBound::Lower, 40, true);
        let replaced = tt.probe(h).expect("same-depth bound replaces exact");
        assert_eq!(replaced.depth, 10);
        assert_eq!(replaced.score, 95);
        assert_eq!(replaced.bound, ProbeBound::Lower);
        assert_eq!(replaced.best_move, Move(333));
    }
}


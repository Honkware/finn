use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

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
}

#[repr(C, align(16))]
struct TtSlot {
    key_xor: AtomicU64,
    data: AtomicU64,
}

#[repr(C, align(64))]
struct TtCluster {
    slots: [TtSlot; 4],
}

const _: () = assert!(std::mem::size_of::<TtCluster>() == 64);
const _: () = assert!(std::mem::align_of::<TtCluster>() == 64);

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
}

#[cfg(target_os = "linux")]
const MADV_HUGEPAGE_ADVISORY: std::ffi::c_int = 14;

/// Lockless XOR-verified 4-way cache-line-clustered power-of-two transposition table.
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
        // SAFETY: `TtCluster` is `#[repr(C, align(64))]` containing only `AtomicU64` words;
        // zeroed memory represents empty slots (`key_xor = 0, data = 0`), and `Vec::from_raw_parts`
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
                for slot in &cluster.slots {
                    slot.key_xor.store(0, Ordering::Relaxed);
                    slot.data.store(0, Ordering::Relaxed);
                }
            }
        } else {
            let chunk_size = self.clusters.len().div_ceil(workers);
            std::thread::scope(|s| {
                for chunk in self.clusters.chunks(chunk_size) {
                    s.spawn(move || {
                        for cluster in chunk {
                            for slot in &cluster.slots {
                                slot.key_xor.store(0, Ordering::Relaxed);
                                slot.data.store(0, Ordering::Relaxed);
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
        self.clusters.len() * 4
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
        for slot in &cluster.slots {
            let key_xor = slot.key_xor.load(Ordering::Relaxed);
            let data = slot.data.load(Ordering::Relaxed);
            if data != 0 && (key_xor ^ data) == hash {
                let bound = ProbeBound::from_bits(((data >> 40) & 0x03) as u8)?;
                return Some(TtEntry {
                    best_move: Move((data & 0xFFFF) as u16),
                    score: ((data >> 16) & 0xFFFF) as u16 as i16,
                    depth: ((data >> 32) & 0xFF) as u8,
                    bound,
                    static_eval: ((data >> 48) & 0xFFFF) as u16 as i16,
                    was_pv: ((data >> 47) & 1) != 0,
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
        let cluster = &self.clusters[self.cluster_idx(hash)];
        let age = self.generation.load(Ordering::Relaxed) & 0x1F;

        let mut target_idx = 0usize;
        let mut first_empty: Option<usize> = None;
        let mut lowest_priority = i32::MAX;
        let mut mv_to_store = best_move;

        for (i, slot) in cluster.slots.iter().enumerate() {
            let old_key_xor = slot.key_xor.load(Ordering::Relaxed);
            let old_data = slot.data.load(Ordering::Relaxed);
            if old_data == 0 {
                if first_empty.is_none() {
                    first_empty = Some(i);
                }
                continue;
            }
            let same_key = (old_key_xor ^ old_data) == hash;
            let old_depth = ((old_data >> 32) & 0xFF) as u8;
            let old_age = ((old_data >> 42) & 0x1F) as u8;
            let old_bound = ((old_data >> 40) & 0x03) as u8;
            let old_was_pv = ((old_data >> 47) & 1) != 0;

            if same_key {
                if mv_to_store == Move::NONE {
                    mv_to_store = Move((old_data & 0xFFFF) as u16);
                }
                let replace = if depth <= 1 {
                    old_age != age || old_depth <= depth
                } else {
                    old_age != age
                        || bound == ProbeBound::Exact
                        || (depth as i32 + 4 + 2 * i32::from(was_pv)
                            > old_depth as i32 + 2 * i32::from(old_was_pv))
                };
                if !replace {
                    let old_mv = Move((old_data & 0xFFFF) as u16);
                    if old_mv == Move::NONE && best_move != Move::NONE {
                        let patched = (old_data & !0xFFFFu64) | (best_move.0 as u64);
                        slot.data.store(patched, Ordering::Relaxed);
                        slot.key_xor.store(hash ^ patched, Ordering::Relaxed);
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
            | ((bound as u64) << 40)
            | ((age as u64) << 42)
            | ((u64::from(was_pv)) << 47)
            | ((packed_eval as u64) << 48);

        let slot = &cluster.slots[target_idx];
        slot.data.store(data, Ordering::Relaxed);
        slot.key_xor.store(hash ^ data, Ordering::Relaxed);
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
        // Existing non-empty move must not be overwritten on a subsequent non-replace store.
        tt.store(h, Move(888), 80, 2, ProbeBound::Lower, 45, false);
        let entry2 = tt.probe(h).expect("entry present");
        assert_eq!(entry2.best_move, Move(777));
    }
}


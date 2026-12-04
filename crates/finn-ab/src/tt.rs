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

/// Lockless XOR-verified 4-way cache-line-clustered power-of-two transposition table.
pub struct TranspositionTable {
    clusters: Box<[TtCluster]>,
    mask: usize,
    generation: AtomicU8,
}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let cluster_bytes = std::mem::size_of::<TtCluster>();
        let requested_bytes = mb.saturating_mul(1024 * 1024);
        let raw_clusters = requested_bytes / cluster_bytes;
        let len = if raw_clusters < 256 {
            256
        } else {
            1usize << (usize::BITS - 1 - raw_clusters.leading_zeros())
        };
        let mut clusters = Vec::with_capacity(len);
        for _ in 0..len {
            clusters.push(TtCluster {
                slots: [
                    TtSlot {
                        key_xor: AtomicU64::new(0),
                        data: AtomicU64::new(0),
                    },
                    TtSlot {
                        key_xor: AtomicU64::new(0),
                        data: AtomicU64::new(0),
                    },
                    TtSlot {
                        key_xor: AtomicU64::new(0),
                        data: AtomicU64::new(0),
                    },
                    TtSlot {
                        key_xor: AtomicU64::new(0),
                        data: AtomicU64::new(0),
                    },
                ],
            });
        }
        Self {
            clusters: clusters.into_boxed_slice(),
            mask: len - 1,
            generation: AtomicU8::new(1),
        }
    }

    pub fn clear(&self) {
        for cluster in self.clusters.iter() {
            for slot in &cluster.slots {
                slot.key_xor.store(0, Ordering::Relaxed);
                slot.data.store(0, Ordering::Relaxed);
            }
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
        let idx = (hash as usize) & self.mask;
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `idx <= self.mask < self.clusters.len()`, and `_mm_prefetch` is a non-faulting hint.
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
        let cluster = &self.clusters[(hash as usize) & self.mask];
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
                });
            }
        }
        None
    }

    #[inline]
    pub fn store(
        &self,
        hash: u64,
        best_move: Move,
        score: i32,
        depth: u8,
        bound: ProbeBound,
        static_eval: i32,
    ) {
        let cluster = &self.clusters[(hash as usize) & self.mask];
        let age = self.generation.load(Ordering::Relaxed) & 0x3F;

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
            let old_age = ((old_data >> 42) & 0x3F) as u8;
            let old_bound = ((old_data >> 40) & 0x03) as u8;

            if same_key {
                if mv_to_store == Move::NONE {
                    mv_to_store = Move((old_data & 0xFFFF) as u16);
                }
                let replace = if depth == 0 {
                    old_age != age || old_depth == 0
                } else {
                    old_age != age
                        || (bound == ProbeBound::Exact
                            && old_bound != ProbeBound::Exact as u8
                            && depth.saturating_add(3) >= old_depth)
                        || depth.saturating_add(2) >= old_depth
                        || depth >= old_depth
                };
                if !replace {
                    return;
                }
                target_idx = i;
                first_empty = None;
                break;
            }

            let age_dist = age.wrapping_sub(old_age) & 0x3F;
            let priority = (old_depth as i32)
                - 8 * (age_dist as i32)
                + if old_bound == ProbeBound::Exact as u8 {
                    2
                } else {
                    0
                };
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

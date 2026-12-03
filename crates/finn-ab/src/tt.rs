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

/// Lockless XOR-verified power-of-two transposition table.
pub struct TranspositionTable {
    entries: Box<[TtSlot]>,
    mask: usize,
    generation: AtomicU8,
}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let slot_bytes = std::mem::size_of::<TtSlot>();
        let requested_bytes = mb.saturating_mul(1024 * 1024);
        let raw_slots = requested_bytes / slot_bytes;
        let len = if raw_slots < 1024 {
            1024
        } else {
            1usize << (usize::BITS - 1 - raw_slots.leading_zeros())
        };
        let mut entries = Vec::with_capacity(len);
        for _ in 0..len {
            entries.push(TtSlot {
                key_xor: AtomicU64::new(0),
                data: AtomicU64::new(0),
            });
        }
        Self {
            entries: entries.into_boxed_slice(),
            mask: len - 1,
            generation: AtomicU8::new(1),
        }
    }

    pub fn clear(&self) {
        for slot in self.entries.iter() {
            slot.key_xor.store(0, Ordering::Relaxed);
            slot.data.store(0, Ordering::Relaxed);
        }
        self.generation.store(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn new_search(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn probe(&self, hash: u64) -> Option<TtEntry> {
        let slot = &self.entries[(hash as usize) & self.mask];
        let key_xor = slot.key_xor.load(Ordering::Relaxed);
        let data = slot.data.load(Ordering::Relaxed);
        if data == 0 || (key_xor ^ data) != hash {
            return None;
        }
        let bound = ProbeBound::from_bits(((data >> 40) & 0x03) as u8)?;
        Some(TtEntry {
            best_move: Move((data & 0xFFFF) as u16),
            score: ((data >> 16) & 0xFFFF) as u16 as i16,
            depth: ((data >> 32) & 0xFF) as u8,
            bound,
            static_eval: ((data >> 48) & 0xFFFF) as u16 as i16,
        })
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
        let slot = &self.entries[(hash as usize) & self.mask];
        let age = self.generation.load(Ordering::Relaxed) & 0x3F;
        let old_key_xor = slot.key_xor.load(Ordering::Relaxed);
        let old_data = slot.data.load(Ordering::Relaxed);

        let mut mv_to_store = best_move;
        if old_data != 0 {
            let same_key = (old_key_xor ^ old_data) == hash;
            let old_depth = ((old_data >> 32) & 0xFF) as u8;
            let old_age = ((old_data >> 42) & 0x3F) as u8;
            let old_bound = ((old_data >> 40) & 0x03) as u8;

            if same_key && mv_to_store == Move::NONE {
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
                    || (same_key && depth >= old_depth)
            };
            if !replace {
                return;
            }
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

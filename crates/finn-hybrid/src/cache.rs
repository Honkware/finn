use std::mem::size_of;
use std::sync::atomic::{AtomicU64, Ordering, fence};

use finn_core::{Color, Move, move_to_policy_idx};
use finn_gpu::EvalOut;
use finn_mcgs::PRIOR_Q15_SCALE;

pub const CACHE_TOP_K: usize = 16;
const EMPTY_POLICY_IDX: u16 = u16::MAX;
const MAX_PROBE_RETRIES: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CachedEval {
    pub eval: EvalOut,
    pub top_priors: [(u16, u16); CACHE_TOP_K],
}

impl CachedEval {
    /// Reconstructs normalized legal-move priors from the cached top-K entries without heap allocation.
    pub fn expand_priors(&self, moves: &[Move], side: Color, out_priors: &mut Vec<f32>) {
        out_priors.clear();
        if moves.is_empty() {
            return;
        }
        out_priors.reserve(moves.len());

        let mut matched_mass = 0.0f32;
        let mut unmatched_count = 0usize;

        for &mv in moves {
            let pidx = move_to_policy_idx(mv, side);
            let mut found = 0.0f32;
            for &(entry_idx, prior_q15) in &self.top_priors {
                if entry_idx == EMPTY_POLICY_IDX {
                    break;
                }
                if entry_idx == pidx {
                    found = (prior_q15 as f32 / PRIOR_Q15_SCALE).clamp(0.0, 1.0);
                    break;
                }
            }
            if found > 0.0 {
                matched_mass += found;
            } else {
                unmatched_count += 1;
            }
            out_priors.push(found);
        }

        if unmatched_count > 0 {
            let residual = (1.0 - matched_mass).max(0.02);
            let fill = residual / unmatched_count as f32;
            for p in out_priors.iter_mut() {
                if *p == 0.0 {
                    *p = fill;
                }
            }
        }

        let total: f32 = out_priors.iter().sum();
        if total > 0.0 && total.is_finite() {
            let inv = 1.0 / total;
            for p in out_priors.iter_mut() {
                *p *= inv;
            }
        } else {
            let uniform = 1.0 / moves.len() as f32;
            out_priors.fill(uniform);
        }
    }
}

/// 128-byte aligned atomic seqlock slot for zero-unsafe, lock-free neural eval caching.
#[repr(C, align(64))]
struct CacheSlot {
    seq: AtomicU64,
    hash: AtomicU64,
    eval_words: [AtomicU64; 4],
    prior_words: [AtomicU64; 8],
}

const _: () = assert!(size_of::<CacheSlot>() == 128);

impl CacheSlot {
    fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            hash: AtomicU64::new(0),
            eval_words: [const { AtomicU64::new(0) }; 4],
            prior_words: [const { AtomicU64::new(0) }; 8],
        }
    }
}

/// Fixed power-of-two lock-free seqlock cache keyed by position Zobrist hash.
pub struct NeuralCache {
    slots: Box<[CacheSlot]>,
    mask: usize,
    hits: AtomicU64,
}

impl NeuralCache {
    pub fn new(mb: usize) -> Self {
        let slot_bytes = size_of::<CacheSlot>();
        let requested_bytes = mb.max(1).saturating_mul(1024 * 1024);
        let raw_slots = requested_bytes / slot_bytes;
        let len = if raw_slots < 1024 {
            1024
        } else {
            1usize << (usize::BITS - 1 - raw_slots.leading_zeros())
        };

        let mut slots = Vec::with_capacity(len);
        for _ in 0..len {
            slots.push(CacheSlot::new());
        }

        Self {
            slots: slots.into_boxed_slice(),
            mask: len - 1,
            hits: AtomicU64::new(0),
        }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn clear(&self) {
        for slot in self.slots.iter() {
            slot.seq.store(0, Ordering::Relaxed);
            slot.hash.store(0, Ordering::Relaxed);
            for w in &slot.eval_words {
                w.store(0, Ordering::Relaxed);
            }
            for w in &slot.prior_words {
                w.store(0, Ordering::Relaxed);
            }
        }
        self.hits.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    #[inline]
    fn slot_index(&self, hash: u64) -> usize {
        ((hash ^ (hash >> 32)) as usize) & self.mask
    }

    #[inline]
    pub fn probe(&self, hash: u64) -> Option<CachedEval> {
        let slot = &self.slots[self.slot_index(hash)];

        for _ in 0..MAX_PROBE_RETRIES {
            let s1 = slot.seq.load(Ordering::Acquire);
            if s1 == 0 || (s1 & 1) != 0 {
                continue;
            }

            let stored_hash = slot.hash.load(Ordering::Relaxed);
            if stored_hash != hash {
                return None;
            }

            let e0 = slot.eval_words[0].load(Ordering::Relaxed);
            let e1 = slot.eval_words[1].load(Ordering::Relaxed);
            let e2 = slot.eval_words[2].load(Ordering::Relaxed);
            let e3 = slot.eval_words[3].load(Ordering::Relaxed);

            let mut top_priors = [(EMPTY_POLICY_IDX, 0u16); CACHE_TOP_K];
            for i in 0..8 {
                let w = slot.prior_words[i].load(Ordering::Relaxed);
                let lo = w as u32;
                let hi = (w >> 32) as u32;
                top_priors[i * 2] = ((lo & 0xFFFF) as u16, (lo >> 16) as u16);
                top_priors[i * 2 + 1] = ((hi & 0xFFFF) as u16, (hi >> 16) as u16);
            }

            fence(Ordering::Acquire);
            let s2 = slot.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                let eval = unpack_eval([e0, e1, e2, e3]);
                return Some(CachedEval { eval, top_priors });
            }
        }

        None
    }

    #[inline]
    pub fn store(&self, hash: u64, eval: EvalOut, top_priors: [(u16, u16); CACHE_TOP_K]) {
        let slot = &self.slots[self.slot_index(hash)];
        let s = slot.seq.load(Ordering::Acquire);
        if (s & 1) != 0 {
            return;
        }

        // Preserve Tier-2 refinements over Tier-1 writes for the same position.
        if s > 0 && slot.hash.load(Ordering::Relaxed) == hash {
            let existing_tier = (slot.eval_words[3].load(Ordering::Relaxed) >> 32) as u8;
            if existing_tier > eval.tier {
                return;
            }
        }

        if slot
            .seq
            .compare_exchange(s, s.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }

        let eval_words = pack_eval(eval);
        slot.hash.store(hash, Ordering::Relaxed);
        for (dst, &val) in slot.eval_words.iter().zip(eval_words.iter()) {
            dst.store(val, Ordering::Relaxed);
        }
        for i in 0..8 {
            let (idx0, p0) = top_priors[i * 2];
            let (idx1, p1) = top_priors[i * 2 + 1];
            let lo = (idx0 as u32) | ((p0 as u32) << 16);
            let hi = (idx1 as u32) | ((p1 as u32) << 16);
            let packed = (lo as u64) | ((hi as u64) << 32);
            slot.prior_words[i].store(packed, Ordering::Relaxed);
        }

        // Advance to next even sequence number (avoiding 0 on wrap so valid slots stay non-zero).
        let next_seq = match s.wrapping_add(2) {
            0 => 2,
            v => v,
        };
        slot.seq.store(next_seq, Ordering::Release);
    }
}

#[inline]
fn pack_eval(eval: EvalOut) -> [u64; 4] {
    let w0 = (eval.wdl[0].to_bits() as u64) | ((eval.wdl[1].to_bits() as u64) << 32);
    let w1 = (eval.wdl[2].to_bits() as u64) | ((eval.uncertainty.to_bits() as u64) << 32);
    let w2 = (eval.policy_entropy.to_bits() as u64) | ((eval.mlh.to_bits() as u64) << 32);
    let w3 = (eval.hidden_slot as u64) | ((eval.tier as u64) << 32);
    [w0, w1, w2, w3]
}

#[inline]
fn unpack_eval(words: [u64; 4]) -> EvalOut {
    EvalOut {
        wdl: [
            f32::from_bits(words[0] as u32),
            f32::from_bits((words[0] >> 32) as u32),
            f32::from_bits(words[1] as u32),
        ],
        uncertainty: f32::from_bits((words[1] >> 32) as u32),
        policy_entropy: f32::from_bits(words[2] as u32),
        mlh: f32::from_bits((words[2] >> 32) as u32),
        hidden_slot: words[3] as u32,
        tier: (words[3] >> 32) as u8,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_store_probe_tier_priority_and_clear() {
        let cache = NeuralCache::new(1);
        assert!(cache.capacity().is_power_of_two());
        assert_eq!(cache.hits(), 0);

        let hash = 0x1234_5678_9abc_def0u64;
        let eval_t1 = EvalOut {
            wdl: [0.6, 0.25, 0.15],
            uncertainty: 0.24,
            policy_entropy: 1.9,
            mlh: 32.0,
            tier: 1,
            hidden_slot: 77,
        };
        let mut priors = [(EMPTY_POLICY_IDX, 0u16); CACHE_TOP_K];
        priors[0] = (12, 16_384);
        priors[1] = (45, 8_192);

        cache.store(hash, eval_t1, priors);
        let hit = cache.probe(hash).expect("cache hit after store");
        assert_eq!(hit.eval, eval_t1);
        assert_eq!(hit.top_priors[0], (12, 16_384));
        assert_eq!(hit.top_priors[1], (45, 8_192));
        // Probe is strictly read-only to avoid cross-core MESI contention.
        assert_eq!(cache.hits(), 0);

        let eval_t2 = EvalOut {
            wdl: [0.7, 0.2, 0.1],
            uncertainty: 0.11,
            policy_entropy: 1.2,
            mlh: 29.0,
            tier: 2,
            hidden_slot: 77,
        };
        cache.store(hash, eval_t2, priors);
        assert_eq!(cache.probe(hash).expect("tier2 hit").eval.tier, 2);

        // Tier-1 write must not downgrade existing Tier-2 entry for the same hash.
        cache.store(hash, eval_t1, priors);
        assert_eq!(cache.probe(hash).expect("tier2 preserved").eval.tier, 2);

        cache.clear();
        assert_eq!(cache.hits(), 0);
        assert!(cache.probe(hash).is_none());
    }
}

pub mod reference;
pub mod weights;

#[cfg(feature = "cuda")]
pub mod cuda;

use std::mem::size_of;
use std::sync::Mutex;

#[cfg(feature = "cuda")]
pub use cuda::CudaBackend;
pub use weights::{
    FINN_FORMAT_VERSION, FINN_MAGIC, FINN_MAX_CODA, FINN_MAX_LOOP, FINN_MAX_PRELUDE,
    FINN_TENSOR_ALIGN, FinnModelSpec, FinnWeights, QuantMode, TensorDesc, TensorDtype, TensorInput,
    build_policy_move_table, compute_weight_slab_elems, crc32_ieee, encode_finn_weights,
    f32_to_f16, fnv1a_64, load_finn_weights, pack_weights_f16_slab, parse_finn_weights,
    write_finn_weights,
};

pub const INPUT_PLANES: usize = 112;
pub const BOARD_SQUARES: usize = 64;
pub const PLANE_STRIDE: usize = INPUT_PLANES * BOARD_SQUARES;
pub const POLICY_SIZE: usize = 1858;
pub const POLICY_TOPK: usize = 16;
pub const GRAPH_BUCKETS: [usize; 13] = [1, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512];

const RING_CAPACITY: usize = 4096;
const PIECE_VALUES: [f32; 6] = [1.0, 3.1, 3.3, 5.0, 9.2, 0.0];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EvalOut {
    pub wdl: [f32; 3],
    pub uncertainty: f32,
    pub policy_entropy: f32,
    pub mlh: f32,
    pub tier: u8,
    pub hidden_slot: u32,
}

// Keep Rust EvalOut byte-identical to FinnEvalOut in csrc/finn_kernels.h.
const _: () = assert!(size_of::<EvalOut>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolicyTopK {
    pub idx: [u16; POLICY_TOPK],
    pub logit: [f32; POLICY_TOPK],
}

impl Default for PolicyTopK {
    fn default() -> Self {
        Self {
            idx: [u16::MAX; POLICY_TOPK],
            logit: [-1e30; POLICY_TOPK],
        }
    }
}

// Keep Rust PolicyTopK byte-identical to FinnPolicyTopK in csrc/finn_kernels.h.
const _: () = assert!(size_of::<PolicyTopK>() == 96);

/// Extracts exact descending top-16 `(idx, logit)` pairs matching `finn_output_heads_kernel`.
pub fn extract_policy_topk(logits: &[f32]) -> PolicyTopK {
    let mut out = PolicyTopK::default();
    let n = logits.len().min(POLICY_SIZE);
    for (m, &raw) in logits.iter().take(n).enumerate() {
        let lv = if raw.is_finite() { raw } else { -1e30 };
        let li = m as u16;
        let last = POLICY_TOPK - 1;
        if out.idx[last] != u16::MAX && (lv < out.logit[last] || (lv == out.logit[last] && li >= out.idx[last])) {
            continue;
        }
        let mut pos = last;
        while pos > 0 {
            let prev_idx = out.idx[pos - 1];
            let prev_val = out.logit[pos - 1];
            if prev_idx == u16::MAX || lv > prev_val || (lv == prev_val && li < prev_idx) {
                out.idx[pos] = prev_idx;
                out.logit[pos] = prev_val;
                pos -= 1;
            } else {
                break;
            }
        }
        out.idx[pos] = li;
        out.logit[pos] = lv;
    }
    out
}

#[derive(Clone, Debug, Default)]
pub struct BatchResult {
    pub evals: Vec<EvalOut>,
    pub policy_logits: Vec<f32>,
}

#[derive(Clone, Copy, Default)]
struct CachedHidden {
    occupied: bool,
    score: f32,
    phase: f32,
    uncertainty: f32,
    mlh: f32,
    pos_hash: u64,
    us_squares_mask: u64,
}

struct GpuSlotRing {
    cursor: u32,
    slots: Vec<CachedHidden>,
}

impl GpuSlotRing {
    fn new() -> Self {
        Self {
            cursor: 0,
            slots: vec![CachedHidden::default(); RING_CAPACITY],
        }
    }

    fn insert(&mut self, entry: CachedHidden) -> u32 {
        let slot = self.cursor;
        self.slots[(slot as usize) % RING_CAPACITY] = entry;
        self.cursor = self.cursor.wrapping_add(1);
        slot
    }

    fn get(&self, slot: u32) -> Option<CachedHidden> {
        let entry = self.slots[(slot as usize) % RING_CAPACITY];
        entry.occupied.then_some(entry)
    }
}

pub struct MockBackend {
    num_gpus: usize,
    spec: FinnModelSpec,
    rings: Vec<Mutex<GpuSlotRing>>,
}

impl MockBackend {
    pub fn new(num_gpus: usize) -> Self {
        Self::with_spec(num_gpus, FinnModelSpec::default())
    }

    pub fn with_spec(num_gpus: usize, spec: FinnModelSpec) -> Self {
        let gpus = num_gpus.max(1);
        let rings = (0..gpus).map(|_| Mutex::new(GpuSlotRing::new())).collect();
        Self {
            num_gpus: gpus,
            spec,
            rings,
        }
    }

    pub fn spec(&self) -> FinnModelSpec {
        self.spec
    }

    pub fn num_gpus(&self) -> usize {
        self.num_gpus
    }

    fn decode_position(planes: &[u8]) -> CachedHidden {
        let mut us_mat = 0.0f32;
        let mut them_mat = 0.0f32;
        let mut center_diff = 0.0f32;
        let mut piece_count = 0u32;
        let mut us_squares_mask = 0u64;
        let mut pos_hash: u64 = 0xcbf2_9ce4_8422_2325;

        for p in 0..12usize {
            let base = p * BOARD_SQUARES;
            let is_us = p < 6;
            let piece_val = PIECE_VALUES[p % 6];
            for sq in 0..BOARD_SQUARES {
                let v = planes[base + sq];
                if v != 0 {
                    piece_count += 1;
                    pos_hash ^= ((p as u64) << 8) | (sq as u64);
                    pos_hash = pos_hash.wrapping_mul(0x0000_0100_0000_01b3);

                    let file = sq & 7;
                    let rank = sq >> 3;
                    let center_bonus = if (3..=4).contains(&file) && (3..=4).contains(&rank) {
                        0.28
                    } else if (2..=5).contains(&file) && (2..=5).contains(&rank) {
                        0.09
                    } else {
                        0.0
                    };

                    if is_us {
                        us_mat += piece_val;
                        center_diff += center_bonus;
                        us_squares_mask |= 1u64 << sq;
                    } else {
                        them_mat += piece_val;
                        center_diff -= center_bonus;
                    }
                }
            }
        }

        let total_mat = us_mat + them_mat;
        let phase = (total_mat / 78.0).clamp(0.0, 1.0);
        let score = (us_mat - them_mat) * 0.42 + center_diff * 0.22;
        let imbalance = (us_mat - them_mat).abs();
        let tension = 1.0 / (1.0 + 0.22 * imbalance * imbalance);
        let uncertainty = (0.035 + 0.24 * phase * (0.45 + 0.55 * tension)).clamp(0.02, 0.35);
        let mlh = (6.0 + 36.0 * phase + (piece_count as f32) * 0.45).clamp(4.0, 96.0);

        CachedHidden {
            occupied: true,
            score,
            phase,
            uncertainty,
            mlh,
            pos_hash,
            us_squares_mask,
        }
    }

    fn score_to_wdl(score: f32, phase: f32, sharpen: f32) -> [f32; 3] {
        let s = score * sharpen;
        let draw_logit = 0.55 - 0.35 * phase - 0.28 * s.abs();
        let win_logit = s;
        let loss_logit = -s;
        let m = win_logit.max(draw_logit).max(loss_logit);
        let ew = (win_logit - m).exp();
        let ed = (draw_logit - m).exp();
        let el = (loss_logit - m).exp();
        let inv = 1.0 / (ew + ed + el);
        [ew * inv, ed * inv, el * inv]
    }

    fn fill_policy_and_entropy(
        pos_hash: u64,
        us_squares_mask: u64,
        scale: f32,
        out_policy: &mut [f32],
    ) -> f32 {
        let mut max_logit = f32::NEG_INFINITY;
        let mut state = pos_hash ^ 0x9e37_79b9_7f4a_7c15;

        for (idx, dst) in out_policy.iter_mut().take(POLICY_SIZE).enumerate() {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let raw = (state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 / 16_777_216.0;
            let sq = idx & 63;
            let occupied_boost = if (us_squares_mask & (1u64 << sq)) != 0 {
                1.35
            } else {
                -0.65
            };
            // Concentrate mass on a small set of candidate moves per occupied square.
            let candidate_peak = if ((idx as u64 ^ pos_hash) & 31) == 0 {
                2.1
            } else {
                0.0
            };
            let logit = (occupied_boost + candidate_peak + (raw - 0.5) * 1.4) * scale;
            *dst = logit;
            if logit > max_logit {
                max_logit = logit;
            }
        }

        let mut sum_exp = 0.0f64;
        let mut sum_x_exp = 0.0f64;
        for &logit in out_policy.iter().take(POLICY_SIZE) {
            let shifted = (logit - max_logit) as f64;
            let e = shifted.exp();
            sum_exp += e;
            sum_x_exp += shifted * e;
        }
        let log_z = sum_exp.ln();
        let entropy = (log_z - sum_x_exp / sum_exp).max(0.0);
        entropy as f32
    }

    pub fn eval_tier1_batch(
        &self,
        gpu_id: usize,
        planes: &[u8],
        batch_len: usize,
        out_evals: &mut [EvalOut],
        out_policy: &mut [f32],
    ) -> Result<(), String> {
        let mut ring = self.rings[gpu_id]
            .lock()
            .map_err(|_| format!("gpu {gpu_id} ring lock poisoned"))?;

        for i in 0..batch_len {
            let item_planes = &planes[i * PLANE_STRIDE..(i + 1) * PLANE_STRIDE];
            let hidden = Self::decode_position(item_planes);
            let slot = ring.insert(hidden);
            let wdl = Self::score_to_wdl(hidden.score, hidden.phase, 1.0);
            let policy_slice = &mut out_policy[i * POLICY_SIZE..(i + 1) * POLICY_SIZE];
            let policy_entropy =
                Self::fill_policy_and_entropy(hidden.pos_hash, hidden.us_squares_mask, 1.0, policy_slice);
            out_evals[i] = EvalOut {
                wdl,
                uncertainty: hidden.uncertainty,
                policy_entropy,
                mlh: hidden.mlh,
                tier: 1,
                hidden_slot: slot,
            };
        }
        Ok(())
    }

    pub fn eval_tier2_refine(
        &self,
        gpu_id: usize,
        hidden_slots: &[u32],
        planes: &[u8],
        batch_len: usize,
        out_evals: &mut [EvalOut],
        out_policy: &mut [f32],
    ) -> Result<(), String> {
        let ring = self.rings[gpu_id]
            .lock()
            .map_err(|_| format!("gpu {gpu_id} ring lock poisoned"))?;

        let extra_loops = self.spec.k_tier2.saturating_sub(self.spec.k_tier1).max(1) as f32;
        let uncertainty_decay = (0.58f32).powf(extra_loops * 0.5);
        let sharpen = 1.0 + 0.08 * extra_loops;

        for i in 0..batch_len {
            let slot = hidden_slots[i];
            let hidden = ring.get(slot).unwrap_or_else(|| {
                let item_planes = &planes[i * PLANE_STRIDE..(i + 1) * PLANE_STRIDE];
                Self::decode_position(item_planes)
            });

            // Small deterministic tactical residual representing deeper recurrent iterations.
            let tactical_delta = (((hidden.pos_hash >> 16) & 0xff) as f32 / 255.0 - 0.5) * 0.14;
            let refined_score = hidden.score + tactical_delta * hidden.phase;
            let wdl = Self::score_to_wdl(refined_score, hidden.phase, sharpen);
            let policy_slice = &mut out_policy[i * POLICY_SIZE..(i + 1) * POLICY_SIZE];
            let policy_entropy = Self::fill_policy_and_entropy(
                hidden.pos_hash,
                hidden.us_squares_mask,
                1.0 + 0.14 * extra_loops,
                policy_slice,
            );
            out_evals[i] = EvalOut {
                wdl,
                uncertainty: (hidden.uncertainty * uncertainty_decay).max(0.005),
                policy_entropy,
                mlh: (hidden.mlh * 0.96).max(2.0),
                tier: 2,
                hidden_slot: slot,
            };
        }
        Ok(())
    }

    pub fn eval_tier1_topk(
        &self,
        gpu_id: usize,
        planes: &[u8],
        batch_len: usize,
        out_evals: &mut [EvalOut],
        out_topk: &mut [PolicyTopK],
    ) -> Result<(), String> {
        let mut ring = self.rings[gpu_id]
            .lock()
            .map_err(|_| format!("gpu {gpu_id} ring lock poisoned"))?;
        let mut tmp_policy = [0.0f32; POLICY_SIZE];
        for i in 0..batch_len {
            let item_planes = &planes[i * PLANE_STRIDE..(i + 1) * PLANE_STRIDE];
            let hidden = Self::decode_position(item_planes);
            let slot = ring.insert(hidden);
            let wdl = Self::score_to_wdl(hidden.score, hidden.phase, 1.0);
            let policy_entropy = Self::fill_policy_and_entropy(
                hidden.pos_hash,
                hidden.us_squares_mask,
                1.0,
                &mut tmp_policy,
            );
            out_evals[i] = EvalOut {
                wdl,
                uncertainty: hidden.uncertainty,
                policy_entropy,
                mlh: hidden.mlh,
                tier: 1,
                hidden_slot: slot,
            };
            out_topk[i] = extract_policy_topk(&tmp_policy);
        }
        Ok(())
    }

    pub fn eval_tier2_refine_topk(
        &self,
        gpu_id: usize,
        hidden_slots: &[u32],
        planes: &[u8],
        batch_len: usize,
        out_evals: &mut [EvalOut],
        out_topk: &mut [PolicyTopK],
    ) -> Result<(), String> {
        let ring = self.rings[gpu_id]
            .lock()
            .map_err(|_| format!("gpu {gpu_id} ring lock poisoned"))?;
        let extra_loops = self.spec.k_tier2.saturating_sub(self.spec.k_tier1).max(1) as f32;
        let uncertainty_decay = (0.58f32).powf(extra_loops * 0.5);
        let sharpen = 1.0 + 0.08 * extra_loops;
        let mut tmp_policy = [0.0f32; POLICY_SIZE];
        for i in 0..batch_len {
            let slot = hidden_slots[i];
            let hidden = ring.get(slot).unwrap_or_else(|| {
                let item_planes = &planes[i * PLANE_STRIDE..(i + 1) * PLANE_STRIDE];
                Self::decode_position(item_planes)
            });
            let tactical_delta = (((hidden.pos_hash >> 16) & 0xff) as f32 / 255.0 - 0.5) * 0.14;
            let refined_score = hidden.score + tactical_delta * hidden.phase;
            let wdl = Self::score_to_wdl(refined_score, hidden.phase, sharpen);
            let policy_entropy = Self::fill_policy_and_entropy(
                hidden.pos_hash,
                hidden.us_squares_mask,
                1.0 + 0.14 * extra_loops,
                &mut tmp_policy,
            );
            out_evals[i] = EvalOut {
                wdl,
                uncertainty: (hidden.uncertainty * uncertainty_decay).max(0.005),
                policy_entropy,
                mlh: (hidden.mlh * 0.96).max(2.0),
                tier: 2,
                hidden_slot: slot,
            };
            out_topk[i] = extract_policy_topk(&tmp_policy);
        }
        Ok(())
    }
}

pub enum EvalBackend {
    Mock(MockBackend),
    #[cfg(feature = "cuda")]
    Cuda(CudaBackend),
}

impl EvalBackend {
    pub fn mock(num_gpus: usize) -> Self {
        Self::Mock(MockBackend::new(num_gpus))
    }

    pub fn mock_with_weights(num_gpus: usize, weights: &FinnWeights) -> Self {
        Self::Mock(MockBackend::with_spec(num_gpus, weights.spec))
    }

    #[cfg(feature = "cuda")]
    pub fn cuda(num_gpus: usize, weights: &FinnWeights) -> Result<Self, String> {
        Ok(Self::Cuda(CudaBackend::new(num_gpus, weights)?))
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_with_devices(gpu_ids: &[usize], weights: &FinnWeights) -> Result<Self, String> {
        Ok(Self::Cuda(CudaBackend::with_devices(gpu_ids, weights)?))
    }

    pub fn num_gpus(&self) -> usize {
        match self {
            Self::Mock(m) => m.num_gpus(),
            #[cfg(feature = "cuda")]
            Self::Cuda(c) => c.num_gpus(),
        }
    }

    /// Returns true if `eval_tier2_refine` may read host `planes` as a fallback.
    /// CUDA Tier-2 refinement reads hidden states directly from device ring memory.
    #[inline]
    pub fn tier2_needs_planes(&self) -> bool {
        match self {
            Self::Mock(_) => true,
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => false,
        }
    }

    /// Returns the CUDA graph bucket size for a launch of `batch_len` items.
    /// Batches larger than 512 are dispatched as multiple 512-sized launches.
    pub fn bucket_for(batch_len: usize) -> usize {
        for &bucket in &GRAPH_BUCKETS {
            if batch_len <= bucket {
                return bucket;
            }
        }
        GRAPH_BUCKETS[GRAPH_BUCKETS.len() - 1]
    }

    pub fn eval_tier1_batch(
        &self,
        gpu_id: usize,
        planes: &[u8],
        batch_len: usize,
        out_evals: &mut [EvalOut],
        out_policy: &mut [f32],
    ) -> Result<(), String> {
        validate_batch_args(self.num_gpus(), gpu_id, planes, batch_len, out_evals, out_policy)?;
        if batch_len == 0 {
            return Ok(());
        }
        match self {
            Self::Mock(m) => m.eval_tier1_batch(gpu_id, planes, batch_len, out_evals, out_policy),
            #[cfg(feature = "cuda")]
            Self::Cuda(c) => c.eval_tier1_batch(gpu_id, planes, batch_len, out_evals, out_policy),
        }
    }

    pub fn eval_tier2_refine(
        &self,
        gpu_id: usize,
        hidden_slots: &[u32],
        planes: &[u8],
        batch_len: usize,
        out_evals: &mut [EvalOut],
        out_policy: &mut [f32],
    ) -> Result<(), String> {
        validate_batch_args(self.num_gpus(), gpu_id, planes, batch_len, out_evals, out_policy)?;
        if hidden_slots.len() < batch_len {
            return Err(format!(
                "hidden_slots len {} < batch_len {batch_len}",
                hidden_slots.len()
            ));
        }
        if batch_len == 0 {
            return Ok(());
        }
        match self {
            Self::Mock(m) => {
                m.eval_tier2_refine(gpu_id, hidden_slots, planes, batch_len, out_evals, out_policy)
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(c) => {
                c.eval_tier2_refine(gpu_id, hidden_slots, planes, batch_len, out_evals, out_policy)
            }
        }
    }

    pub fn eval_tier1_topk(
        &self,
        gpu_id: usize,
        planes: &[u8],
        batch_len: usize,
        out_evals: &mut [EvalOut],
        out_topk: &mut [PolicyTopK],
    ) -> Result<(), String> {
        validate_topk_batch_args(self.num_gpus(), gpu_id, planes, batch_len, out_evals, out_topk)?;
        if batch_len == 0 {
            return Ok(());
        }
        match self {
            Self::Mock(m) => m.eval_tier1_topk(gpu_id, planes, batch_len, out_evals, out_topk),
            #[cfg(feature = "cuda")]
            Self::Cuda(c) => c.eval_tier1_topk(gpu_id, planes, batch_len, out_evals, out_topk),
        }
    }

    pub fn eval_tier2_refine_topk(
        &self,
        gpu_id: usize,
        hidden_slots: &[u32],
        planes: &[u8],
        batch_len: usize,
        out_evals: &mut [EvalOut],
        out_topk: &mut [PolicyTopK],
    ) -> Result<(), String> {
        validate_topk_batch_args(self.num_gpus(), gpu_id, planes, batch_len, out_evals, out_topk)?;
        if hidden_slots.len() < batch_len {
            return Err(format!(
                "hidden_slots len {} < batch_len {batch_len}",
                hidden_slots.len()
            ));
        }
        if batch_len == 0 {
            return Ok(());
        }
        match self {
            Self::Mock(m) => {
                m.eval_tier2_refine_topk(gpu_id, hidden_slots, planes, batch_len, out_evals, out_topk)
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(c) => {
                c.eval_tier2_refine_topk(gpu_id, hidden_slots, planes, batch_len, out_evals, out_topk)
            }
        }
    }

    pub fn eval_tier1_owned(
        &self,
        gpu_id: usize,
        planes: &[u8],
        batch_len: usize,
    ) -> Result<BatchResult, String> {
        let mut evals = vec![EvalOut::default(); batch_len];
        let mut policy_logits = vec![0.0f32; batch_len * POLICY_SIZE];
        self.eval_tier1_batch(gpu_id, planes, batch_len, &mut evals, &mut policy_logits)?;
        Ok(BatchResult {
            evals,
            policy_logits,
        })
    }
}

fn validate_batch_args(
    num_gpus: usize,
    gpu_id: usize,
    planes: &[u8],
    batch_len: usize,
    out_evals: &[EvalOut],
    out_policy: &[f32],
) -> Result<(), String> {
    if gpu_id >= num_gpus {
        return Err(format!("gpu_id {gpu_id} out of range for {num_gpus} GPUs"));
    }
    let min_planes = batch_len
        .checked_mul(PLANE_STRIDE)
        .ok_or_else(|| "planes size overflow".to_string())?;
    if planes.len() < min_planes {
        return Err(format!(
            "planes buffer {} bytes < required {min_planes} for batch_len {batch_len}",
            planes.len()
        ));
    }
    if out_evals.len() < batch_len {
        return Err(format!(
            "out_evals len {} < batch_len {batch_len}",
            out_evals.len()
        ));
    }
    let min_policy = batch_len
        .checked_mul(POLICY_SIZE)
        .ok_or_else(|| "policy buffer size overflow".to_string())?;
    if out_policy.len() < min_policy {
        return Err(format!(
            "out_policy len {} < required {min_policy} for batch_len {batch_len}",
            out_policy.len()
        ));
    }
    Ok(())
}

fn validate_topk_batch_args(
    num_gpus: usize,
    gpu_id: usize,
    planes: &[u8],
    batch_len: usize,
    out_evals: &[EvalOut],
    out_topk: &[PolicyTopK],
) -> Result<(), String> {
    if gpu_id >= num_gpus {
        return Err(format!("gpu_id {gpu_id} out of range for {num_gpus} GPUs"));
    }
    let min_planes = batch_len
        .checked_mul(PLANE_STRIDE)
        .ok_or_else(|| "planes size overflow".to_string())?;
    if planes.len() < min_planes {
        return Err(format!(
            "planes buffer {} bytes < required {min_planes} for batch_len {batch_len}",
            planes.len()
        ));
    }
    if out_evals.len() < batch_len {
        return Err(format!(
            "out_evals len {} < batch_len {batch_len}",
            out_evals.len()
        ));
    }
    if out_topk.len() < batch_len {
        return Err(format!(
            "out_topk len {} < batch_len {batch_len}",
            out_topk.len()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32_bitwise_oracle(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in bytes {
            crc ^= b as u32;
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xedb8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    fn make_planes(us_pieces: &[(usize, usize)], them_pieces: &[(usize, usize)]) -> Vec<u8> {
        let mut planes = vec![0u8; PLANE_STRIDE];
        for &(piece, sq) in us_pieces {
            planes[piece * BOARD_SQUARES + sq] = 1;
        }
        for &(piece, sq) in them_pieces {
            planes[(6 + piece) * BOARD_SQUARES + sq] = 1;
        }
        planes
    }

    #[test]
    fn crc32_table_matches_bitwise_oracle() {
        let vectors: [&[u8]; 4] = [
            b"",
            b"123456789",
            b"FINNWT01_smolgen_weights",
            &[0u8, 1, 2, 127, 128, 254, 255],
        ];
        for v in vectors {
            assert_eq!(crc32_ieee(v), crc32_bitwise_oracle(v));
        }
        assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn weights_roundtrip_alignment_and_crc_corruption_rejected() {
        let spec = FinnModelSpec {
            d_model: 256,
            n_heads: 8,
            d_ff: 512,
            n_prelude: 1,
            n_loop_layers: 2,
            k_tier1: 2,
            k_tier2: 4,
            n_coda: 1,
            smolgen_hidden: 64,
            smolgen_gen_sz: 64,
            quant_mode: QuantMode::Int8,
            flags: 0x3,
        };
        let w0: Vec<u8> = (0..128).map(|i| (i as u8).wrapping_mul(3)).collect();
        let s0: Vec<u8> = [0.25f32, 0.5, 0.75, 1.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let inputs = [
            TensorInput {
                name: "loop.0.mha.qkv",
                dtype: TensorDtype::I8,
                shape: &[4, 32],
                data: &w0,
            },
            TensorInput {
                name: "loop.0.mha.qkv.scale",
                dtype: TensorDtype::F32,
                shape: &[4],
                data: &s0,
            },
        ];

        let encoded = encode_finn_weights(&spec, &inputs).expect("encode weights");
        let parsed = parse_finn_weights(encoded.clone()).expect("parse weights");
        assert_eq!(parsed.spec, spec);
        assert_eq!(parsed.tensors.len(), 2);
        for desc in &parsed.tensors {
            assert_eq!(desc.byte_offset % (FINN_TENSOR_ALIGN as u64), 0);
        }
        let (d0, data0) = parsed.tensor("loop.0.mha.qkv").expect("find qkv");
        assert_eq!(d0.shape, vec![4, 32]);
        assert_eq!(data0, w0.as_slice());

        // Flip one payload byte and confirm CRC32 rejects it.
        let mut corrupted = encoded;
        let payload_off = d0.byte_offset as usize;
        corrupted[payload_off] ^= 0x01;
        let err = parse_finn_weights(corrupted).expect_err("corrupted payload must fail CRC32");
        assert!(err.contains("CRC32 mismatch"), "unexpected error: {err}");
    }

    #[test]
    fn graph_bucket_selection_covers_edges() {
        assert_eq!(GRAPH_BUCKETS.len(), 13);
        assert_eq!(EvalBackend::bucket_for(0), 1);
        assert_eq!(EvalBackend::bucket_for(1), 1);
        assert_eq!(EvalBackend::bucket_for(2), 4);
        assert_eq!(EvalBackend::bucket_for(4), 4);
        assert_eq!(EvalBackend::bucket_for(5), 8);
        assert_eq!(EvalBackend::bucket_for(8), 8);
        assert_eq!(EvalBackend::bucket_for(9), 16);
        assert_eq!(EvalBackend::bucket_for(16), 16);
        assert_eq!(EvalBackend::bucket_for(17), 32);
        assert_eq!(EvalBackend::bucket_for(32), 32);
        assert_eq!(EvalBackend::bucket_for(33), 48);
        assert_eq!(EvalBackend::bucket_for(48), 48);
        assert_eq!(EvalBackend::bucket_for(49), 64);
        assert_eq!(EvalBackend::bucket_for(64), 64);
        assert_eq!(EvalBackend::bucket_for(128), 128);
        assert_eq!(EvalBackend::bucket_for(192), 192);
        assert_eq!(EvalBackend::bucket_for(255), 256);
        assert_eq!(EvalBackend::bucket_for(384), 384);
        assert_eq!(EvalBackend::bucket_for(512), 512);
        assert_eq!(EvalBackend::bucket_for(768), 512);
    }

    #[test]
    fn looped_mid60_dimensions_pass_weight_and_reference_validation() {
        let spec = FinnModelSpec {
            d_model: 640,
            n_heads: 20,
            d_ff: 1920,
            n_prelude: 1,
            n_loop_layers: 6,
            k_tier1: 2,
            k_tier2: 4,
            n_coda: 1,
            smolgen_hidden: 256,
            smolgen_gen_sz: 256,
            quant_mode: QuantMode::Fp8,
            flags: 0,
        };

        // Verify CUDA kernel alignment and limit invariants for LoopedMid60.
        assert_eq!(spec.d_model % spec.n_heads, 0);
        assert_eq!(spec.d_model / spec.n_heads, 32);
        assert_eq!(spec.d_model % 16, 0);
        assert_eq!(spec.d_ff % 16, 0);
        assert_eq!(spec.d_model % 64, 0);
        assert_eq!(spec.d_ff % 64, 0);
        assert!((spec.n_prelude as usize) <= FINN_MAX_PRELUDE);
        assert!((spec.n_loop_layers as usize) <= FINN_MAX_LOOP);
        assert!((spec.n_coda as usize) <= FINN_MAX_CODA);

        // Header encode/parse roundtrip with representative LoopedMid60 tensor shapes.
        let d = spec.d_model as usize;
        let ln_gamma: Vec<u8> = (0..d)
            .flat_map(|_| f32_to_f16(1.0).to_le_bytes())
            .collect();
        let step_embed: Vec<u8> = (0..(spec.k_tier2 as usize) * d)
            .flat_map(|_| f32_to_f16(0.0).to_le_bytes())
            .collect();
        let inputs = [
            TensorInput {
                name: "loop_step_embed",
                dtype: TensorDtype::F16,
                shape: &[spec.k_tier2, spec.d_model],
                data: &step_embed,
            },
            TensorInput {
                name: "prelude.0.ln1_gamma",
                dtype: TensorDtype::F16,
                shape: &[spec.d_model],
                data: &ln_gamma,
            },
            TensorInput {
                name: "loop.5.ln2_gamma",
                dtype: TensorDtype::F16,
                shape: &[spec.d_model],
                data: &ln_gamma,
            },
            TensorInput {
                name: "coda.0.ln1_gamma",
                dtype: TensorDtype::F16,
                shape: &[spec.d_model],
                data: &ln_gamma,
            },
        ];
        let encoded = encode_finn_weights(&spec, &inputs).expect("encode LoopedMid60 archive");
        let parsed = parse_finn_weights(encoded).expect("parse LoopedMid60 archive");
        assert_eq!(parsed.spec, spec);

        // Verify slab element count matches the exact CUDA bind_weight_views formula.
        let ff = spec.d_ff as usize;
        let h = spec.n_heads as usize;
        let sh = spec.smolgen_hidden as usize;
        let sg = spec.smolgen_gen_sz as usize;
        let k_steps = spec.k_tier2.max(spec.k_tier1) as usize;
        let total_layers = (spec.n_prelude + spec.n_loop_layers + spec.n_coda) as usize;
        let shared = (INPUT_PLANES * d)
            + (BOARD_SQUARES * d)
            + (k_steps * d)
            + (sg * BOARD_SQUARES * BOARD_SQUARES)
            + d
            + (5 * d)
            + 5
            + (64 * d)
            + (64 * d)
            + (3 * 64);
        let per_layer = d
            + (3 * d * d)
            + (d * d)
            + (d * reference::SMOLGEN_COMPRESS_DIM)
            + (sh * BOARD_SQUARES * reference::SMOLGEN_COMPRESS_DIM)
            + (h * sg * sh)
            + d
            + (ff * d)
            + (ff * d)
            + (d * ff);
        assert_eq!(
            compute_weight_slab_elems(&spec),
            shared + total_layers * per_layer
        );

        // Verify Smolgen + MHA reference validation and execution at B=1 for LoopedMid60.
        let params = reference::SmolgenMhaParams {
            batch: 1,
            d_model: d,
            n_heads: h,
            smolgen_hidden: sh,
            smolgen_gen_sz: sg,
        };
        assert_eq!(params.validate().expect("LoopedMid60 smolgen params"), 32);

        let token_elems = params.batch * BOARD_SQUARES * d;
        let q = vec![0.1f32; token_elems];
        let k = vec![0.1f32; token_elems];
        let v = vec![1.0f32; token_elems];
        let hidden = vec![0.05f32; token_elems];
        let w_compress = vec![0.01f32; d * reference::SMOLGEN_COMPRESS_DIM];
        let w_fc1 = vec![0.01f32; sh * BOARD_SQUARES * reference::SMOLGEN_COMPRESS_DIM];
        let w_fc2 = vec![0.01f32; h * sg * sh];
        let w_gen = vec![0.01f32; sg * BOARD_SQUARES * BOARD_SQUARES];
        let weights = reference::SmolgenWeightsRef {
            w_compress: &w_compress,
            w_fc1: &w_fc1,
            w_fc2: &w_fc2,
            w_gen: &w_gen,
        };
        let out = reference::smolgen_mha_ref_f32(&params, &q, &k, &v, &hidden, &weights)
            .expect("LoopedMid60 smolgen_mha_ref_f32");
        assert_eq!(out.len(), token_elems);
        for &val in &out {
            assert!((val - 1.0f32).abs() < 1e-5, "unexpected attention output {val}");
        }
    }

    #[test]
    fn looped_mid60_python_export_layout_packs_all_layers_and_mlh_row() {
        let spec = FinnModelSpec {
            d_model: 640,
            n_heads: 20,
            d_ff: 1920,
            n_prelude: 1,
            n_loop_layers: 6,
            k_tier1: 2,
            k_tier2: 4,
            n_coda: 1,
            smolgen_hidden: 256,
            smolgen_gen_sz: 256,
            quant_mode: QuantMode::Int8,
            flags: 0,
        };
        let d = spec.d_model as usize;
        let h = spec.n_heads as usize;
        let ff = spec.d_ff as usize;
        let sh = spec.smolgen_hidden as usize;
        let sg = spec.smolgen_gen_sz as usize;
        let k2 = spec.k_tier2 as usize;

        // Python exports input_proj.weight as [d_model, 112] INT8; packer transposes to [112, d_model].
        let mut input_proj_i8 = vec![0u8; d * INPUT_PLANES];
        input_proj_i8[3 * INPUT_PLANES + 7] = 10i8 as u8;
        let mut input_proj_sc = vec![0.0f32; d];
        input_proj_sc[3] = 0.25;
        let input_proj_sc_b: Vec<u8> = input_proj_sc.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut pos_f16 = vec![0u16; BOARD_SQUARES * d];
        pos_f16[2 * d + 5] = f32_to_f16(-0.75);
        let pos_b: Vec<u8> = pos_f16.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut step_f16 = vec![0u16; k2 * d];
        step_f16[3 * d + 11] = f32_to_f16(0.5);
        let step_b: Vec<u8> = step_f16.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut wgen_i8 = vec![0u8; sg * BOARD_SQUARES * BOARD_SQUARES];
        wgen_i8[9] = (-6i8) as u8;
        let mut wgen_sc = vec![0.0f32; sg];
        wgen_sc[0] = 0.5;
        let wgen_sc_b: Vec<u8> = wgen_sc.iter().flat_map(|v| v.to_le_bytes()).collect();

        let final_ln_b: Vec<u8> = (0..d)
            .flat_map(|i| f32_to_f16(if i == 0 { 1.25 } else { 1.0 }).to_le_bytes())
            .collect();

        // Row 4 carries MLH weights scaled by mlh_norm_scale (64.0) on export.
        let mut vh_i8 = vec![0u8; 5 * d];
        vh_i8[4 * d + 13] = 20i8 as u8;
        let mut vh_sc = vec![0.0f32; 5];
        vh_sc[4] = 0.25;
        let vh_sc_b: Vec<u8> = vh_sc.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut vb_f16 = [0u16; 5];
        vb_f16[4] = f32_to_f16(32.0);
        let vb_b: Vec<u8> = vb_f16.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut pfrom_i8 = vec![0u8; 64 * d];
        pfrom_i8[d + 4] = 8i8 as u8;
        let mut pfrom_sc = vec![0.0f32; 64];
        pfrom_sc[1] = 0.125;
        let pfrom_sc_b: Vec<u8> = pfrom_sc.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut pto_i8 = vec![0u8; 64 * d];
        pto_i8[2 * d + 9] = (-4i8) as u8;
        let mut pto_sc = vec![0.0f32; 64];
        pto_sc[2] = 0.25;
        let pto_sc_b: Vec<u8> = pto_sc.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut ppromo_i8 = vec![0u8; 3 * 64];
        ppromo_i8[64 + 3] = 12i8 as u8;
        let mut ppromo_sc = vec![0.0f32; 3];
        ppromo_sc[1] = 0.125;
        let ppromo_sc_b: Vec<u8> = ppromo_sc.iter().flat_map(|v| v.to_le_bytes()).collect();

        // Representative last loop layer (loop.5) using exact Python state_dict export names.
        let mut l5_comp_i8 = vec![0u8; 32 * d];
        l5_comp_i8[6 * d + 19] = 16i8 as u8;
        let mut l5_comp_sc = vec![0.0f32; 32];
        l5_comp_sc[6] = 0.125;
        let l5_comp_sc_b: Vec<u8> = l5_comp_sc.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut l5_fc2_i8 = vec![0u8; h * sg * sh];
        l5_fc2_i8[(19 * sg + 7) * sh + 3] = 8i8 as u8;
        let mut l5_fc2_sc = vec![0.0f32; h * sg];
        l5_fc2_sc[19 * sg + 7] = 0.25;
        let l5_fc2_sc_b: Vec<u8> = l5_fc2_sc.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut l5_up_i8 = vec![0u8; ff * d];
        l5_up_i8[(ff - 1) * d + 2] = (-10i8) as u8;
        let mut l5_up_sc = vec![0.0f32; ff];
        l5_up_sc[ff - 1] = 0.25;
        let l5_up_sc_b: Vec<u8> = l5_up_sc.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut coda_dn_i8 = vec![0u8; d * ff];
        coda_dn_i8[(d - 1) * ff + (ff - 1)] = 6i8 as u8;
        let mut coda_dn_sc = vec![0.0f32; d];
        coda_dn_sc[d - 1] = 0.5;
        let coda_dn_sc_b: Vec<u8> = coda_dn_sc.iter().flat_map(|v| v.to_le_bytes()).collect();

        let inputs = [
            TensorInput { name: "input_proj.weight", dtype: TensorDtype::I8, shape: &[d as u32, INPUT_PLANES as u32], data: &input_proj_i8 },
            TensorInput { name: "input_proj.weight.scale", dtype: TensorDtype::F32, shape: &[d as u32], data: &input_proj_sc_b },
            TensorInput { name: "pos_embed", dtype: TensorDtype::F16, shape: &[1, BOARD_SQUARES as u32, d as u32], data: &pos_b },
            TensorInput { name: "loop_step_embed", dtype: TensorDtype::F16, shape: &[k2 as u32, 1, d as u32], data: &step_b },
            TensorInput { name: "smolgen.weight_gen", dtype: TensorDtype::I8, shape: &[sg as u32, (BOARD_SQUARES * BOARD_SQUARES) as u32], data: &wgen_i8 },
            TensorInput { name: "smolgen.weight_gen.scale", dtype: TensorDtype::F32, shape: &[sg as u32], data: &wgen_sc_b },
            TensorInput { name: "final_norm.weight", dtype: TensorDtype::F16, shape: &[d as u32], data: &final_ln_b },
            TensorInput { name: "value_head.weight", dtype: TensorDtype::I8, shape: &[5, d as u32], data: &vh_i8 },
            TensorInput { name: "value_head.weight.scale", dtype: TensorDtype::F32, shape: &[5], data: &vh_sc_b },
            TensorInput { name: "value_head.bias", dtype: TensorDtype::F16, shape: &[5], data: &vb_b },
            TensorInput { name: "policy_head.from_proj.weight", dtype: TensorDtype::I8, shape: &[64, d as u32], data: &pfrom_i8 },
            TensorInput { name: "policy_head.from_proj.weight.scale", dtype: TensorDtype::F32, shape: &[64], data: &pfrom_sc_b },
            TensorInput { name: "policy_head.to_proj.weight", dtype: TensorDtype::I8, shape: &[64, d as u32], data: &pto_i8 },
            TensorInput { name: "policy_head.to_proj.weight.scale", dtype: TensorDtype::F32, shape: &[64], data: &pto_sc_b },
            TensorInput { name: "policy_head.underpromo_proj.weight", dtype: TensorDtype::I8, shape: &[3, 64], data: &ppromo_i8 },
            TensorInput { name: "policy_head.underpromo_proj.weight.scale", dtype: TensorDtype::F32, shape: &[3], data: &ppromo_sc_b },
            TensorInput { name: "loop.5.attn.smolgen_compress.weight", dtype: TensorDtype::I8, shape: &[32, d as u32], data: &l5_comp_i8 },
            TensorInput { name: "loop.5.attn.smolgen_compress.weight.scale", dtype: TensorDtype::F32, shape: &[32], data: &l5_comp_sc_b },
            TensorInput { name: "loop.5.attn.smolgen_fc2.weight", dtype: TensorDtype::I8, shape: &[(h * sg) as u32, sh as u32], data: &l5_fc2_i8 },
            TensorInput { name: "loop.5.attn.smolgen_fc2.weight.scale", dtype: TensorDtype::F32, shape: &[(h * sg) as u32], data: &l5_fc2_sc_b },
            TensorInput { name: "loop.5.w_up.weight", dtype: TensorDtype::I8, shape: &[ff as u32, d as u32], data: &l5_up_i8 },
            TensorInput { name: "loop.5.w_up.weight.scale", dtype: TensorDtype::F32, shape: &[ff as u32], data: &l5_up_sc_b },
            TensorInput { name: "coda.0.w_down.weight", dtype: TensorDtype::I8, shape: &[d as u32, ff as u32], data: &coda_dn_i8 },
            TensorInput { name: "coda.0.w_down.weight.scale", dtype: TensorDtype::F32, shape: &[d as u32], data: &coda_dn_sc_b },
        ];

        let encoded = encode_finn_weights(&spec, &inputs).expect("encode mid60");
        let parsed = parse_finn_weights(encoded).expect("parse mid60");
        let slab = pack_weights_f16_slab(&parsed);
        assert_eq!(slab.len(), compute_weight_slab_elems(&spec));

        // Verify transposed input_proj [112, 640], pos/step embeds, weight_gen, final_norm, MLH row 4, and policy heads.
        assert_eq!(slab[7 * d + 3], f32_to_f16(2.5));
        let pos_off = INPUT_PLANES * d;
        assert_eq!(slab[pos_off + 2 * d + 5], f32_to_f16(-0.75));
        let step_off = pos_off + BOARD_SQUARES * d;
        assert_eq!(slab[step_off + 3 * d + 11], f32_to_f16(0.5));
        let wgen_off = step_off + k2 * d;
        assert_eq!(slab[wgen_off + 9], f32_to_f16(-3.0));
        let fln_off = wgen_off + sg * BOARD_SQUARES * BOARD_SQUARES;
        assert_eq!(slab[fln_off], f32_to_f16(1.25));
        let vh_off = fln_off + d;
        assert_eq!(slab[vh_off + 4 * d + 13], f32_to_f16(5.0));
        let vb_off = vh_off + 5 * d;
        assert_eq!(slab[vb_off + 4], f32_to_f16(32.0));
        let pfrom_off = vb_off + 5;
        assert_eq!(slab[pfrom_off + d + 4], f32_to_f16(1.0));
        let pto_off = pfrom_off + 64 * d;
        assert_eq!(slab[pto_off + 2 * d + 9], f32_to_f16(-1.0));
        let ppromo_off = pto_off + 64 * d;
        assert_eq!(slab[ppromo_off + 64 + 3], f32_to_f16(1.5));

        // Verify loop.5 (layer index 6 after prelude.0) and coda.0 (layer index 7).
        let shared_len = ppromo_off + 3 * 64;
        let per_layer = d + (3 * d * d) + (d * d) + (d * 32) + (sh * BOARD_SQUARES * 32)
            + (h * sg * sh) + d + (ff * d) + (ff * d) + (d * ff);
        let loop5 = shared_len + 6 * per_layer;
        let l5_comp_off = loop5 + d + 3 * d * d + d * d;
        assert_eq!(slab[l5_comp_off + 19 * 32 + 6], f32_to_f16(2.0));
        let l5_fc2_off = l5_comp_off + d * 32 + sh * BOARD_SQUARES * 32;
        assert_eq!(slab[l5_fc2_off + (19 * sg + 7) * sh + 3], f32_to_f16(2.0));
        let l5_up_off = l5_fc2_off + h * sg * sh + d + ff * d;
        assert_eq!(slab[l5_up_off + (ff - 1) * d + 2], f32_to_f16(-2.5));
        let coda0 = shared_len + 7 * per_layer;
        assert_eq!(slab[coda0 + per_layer - 1], f32_to_f16(3.0));
    }

    #[test]
    fn mock_backend_material_ordering_and_tier2_refinement() {
        let backend = EvalBackend::mock(2);
        assert_eq!(backend.num_gpus(), 2);

        // Position 0: heavy middlegame with material advantage for side to move.
        let winning_mid = make_planes(
            &[
                (4, 27),
                (3, 0),
                (3, 7),
                (2, 28),
                (1, 18),
                (0, 12),
                (0, 13),
                (5, 4),
            ],
            &[(3, 56), (1, 57), (0, 52), (0, 53), (5, 60)],
        );
        // Position 1: balanced complex middlegame.
        let tense_mid = make_planes(
            &[
                (4, 3),
                (3, 0),
                (3, 7),
                (2, 2),
                (2, 5),
                (1, 18),
                (0, 27),
                (0, 28),
                (5, 4),
            ],
            &[
                (4, 59),
                (3, 56),
                (3, 63),
                (2, 58),
                (2, 61),
                (1, 42),
                (0, 35),
                (0, 36),
                (5, 60),
            ],
        );
        // Position 2: quiet king + pawn endgame.
        let quiet_end = make_planes(&[(0, 12), (5, 4)], &[(0, 52), (5, 60)]);

        let mut planes = Vec::with_capacity(3 * PLANE_STRIDE);
        planes.extend_from_slice(&winning_mid);
        planes.extend_from_slice(&tense_mid);
        planes.extend_from_slice(&quiet_end);

        let mut t1_evals = vec![EvalOut::default(); 3];
        let mut t1_policy = vec![0.0f32; 3 * POLICY_SIZE];
        backend
            .eval_tier1_batch(1, &planes, 3, &mut t1_evals, &mut t1_policy)
            .expect("tier1 batch");

        for ev in &t1_evals {
            assert_eq!(ev.tier, 1);
            let sum = ev.wdl[0] + ev.wdl[1] + ev.wdl[2];
            assert!((sum - 1.0).abs() < 1e-5, "wdl sum {sum}");
            assert!(ev.uncertainty > 0.0);
            assert!(ev.policy_entropy > 0.0);
            assert!(ev.mlh > 0.0);
        }

        // Winning side has higher win probability than balanced position.
        assert!(t1_evals[0].wdl[0] > t1_evals[1].wdl[0]);
        // Complex middlegame has higher uncertainty and MLH than quiet endgame.
        assert!(t1_evals[1].uncertainty > t1_evals[2].uncertainty);
        assert!(t1_evals[1].mlh > t1_evals[2].mlh);

        // Policy logits must be non-uniform.
        let p0 = &t1_policy[..POLICY_SIZE];
        let min_l = p0.iter().copied().fold(f32::INFINITY, f32::min);
        let max_l = p0.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max_l - min_l > 1.0);

        // Tier-2 refinement reduces uncertainty and sharpens policy entropy.
        let slots: Vec<u32> = t1_evals.iter().map(|e| e.hidden_slot).collect();
        let mut t2_evals = vec![EvalOut::default(); 3];
        let mut t2_policy = vec![0.0f32; 3 * POLICY_SIZE];
        backend
            .eval_tier2_refine(1, &slots, &planes, 3, &mut t2_evals, &mut t2_policy)
            .expect("tier2 refine");

        for i in 0..3 {
            assert_eq!(t2_evals[i].tier, 2);
            assert_eq!(t2_evals[i].hidden_slot, t1_evals[i].hidden_slot);
            assert!(
                t2_evals[i].uncertainty < t1_evals[i].uncertainty,
                "tier2 must contract uncertainty on item {i}"
            );
            assert!(
                t2_evals[i].policy_entropy < t1_evals[i].policy_entropy,
                "tier2 must sharpen policy entropy on item {i}"
            );
        }
    }

    #[test]
    fn invalid_gpu_and_short_buffers_return_error() {
        let backend = EvalBackend::mock(1);
        let planes = vec![0u8; PLANE_STRIDE];
        let mut evals = vec![EvalOut::default(); 1];
        let mut policy = vec![0.0f32; POLICY_SIZE];
        assert!(backend
            .eval_tier1_batch(1, &planes, 1, &mut evals, &mut policy)
            .is_err());
        assert!(backend
            .eval_tier1_batch(0, &planes[..16], 1, &mut evals, &mut policy)
            .is_err());
        assert!(backend
            .eval_tier2_refine(0, &[], &planes, 1, &mut evals, &mut policy)
            .is_err());
    }

    #[test]
    fn policy_move_table_matches_canonical_lc0_order() {
        let table = build_policy_move_table();
        assert_eq!(table.len(), POLICY_SIZE);

        let mut seen = std::collections::HashSet::with_capacity(POLICY_SIZE);
        let mut queen_slides = 0usize;
        let mut knight_hops = 0usize;
        let mut underpromos = 0usize;

        for (idx, &entry) in table.iter().enumerate() {
            assert!(seen.insert(entry), "duplicate packed move at index {idx}");
            let from = (entry & 63) as i32;
            let to = ((entry >> 6) & 63) as i32;
            let promo = (entry >> 12) & 3;
            assert_ne!(from, to, "self-move at index {idx}");

            let df = (to & 7) - (from & 7);
            let dr = (to >> 3) - (from >> 3);
            if idx < 1792 {
                assert_eq!(promo, 0, "base move {idx} must have promo=0");
                if df == 0 || dr == 0 || df.abs() == dr.abs() {
                    queen_slides += 1;
                } else {
                    assert!(
                        (df.abs() == 1 && dr.abs() == 2) || (df.abs() == 2 && dr.abs() == 1),
                        "invalid base delta ({df},{dr}) at index {idx}"
                    );
                    knight_hops += 1;
                }
            } else {
                assert_eq!(from >> 3, 6, "underpromo must originate on rank 7");
                assert_eq!(to >> 3, 7, "underpromo must land on rank 8");
                assert!(df.abs() <= 1, "underpromo file delta out of range");
                assert!((1..=3).contains(&promo), "invalid promo code {promo}");
                underpromos += 1;
            }
        }

        assert_eq!(queen_slides, 1456);
        assert_eq!(knight_hops, 336);
        assert_eq!(underpromos, 66);

        // Boundary spot checks matching crates/finn-core/src/encode.rs.
        assert_eq!(table[0], 8 << 6);
        assert_eq!(table[1791], 63 | (53 << 6));
        assert_eq!(table[1792], 48 | (56 << 6) | (1 << 12));
        assert_eq!(table[1857], 55 | (63 << 6) | (3 << 12));
    }

    #[test]
    fn f32_to_f16_handles_special_and_normal_values() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(1e10), 0x7bff);
        assert_eq!(f32_to_f16(-1e10), 0xfbff);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        let nan_bits = f32_to_f16(f32::NAN);
        assert_eq!(nan_bits & 0x7c00, 0x7c00);
        assert_ne!(nan_bits & 0x03ff, 0);
        assert_eq!(f32_to_f16(2.0f32.powi(-15)), 0x0200);
    }

    #[test]
    fn pack_weights_f16_slab_binds_distinct_layers_and_dequantizes_int8() {
        let spec = FinnModelSpec {
            d_model: 16,
            n_heads: 4,
            d_ff: 32,
            n_prelude: 1,
            n_loop_layers: 2,
            k_tier1: 1,
            k_tier2: 2,
            n_coda: 1,
            smolgen_hidden: 8,
            smolgen_gen_sz: 4,
            quant_mode: QuantMode::Int8,
            flags: 0,
        };
        let d = spec.d_model as usize;
        let ff = spec.d_ff as usize;
        let sh = spec.smolgen_hidden as usize;
        let sg = spec.smolgen_gen_sz as usize;

        let input_embed_f16: Vec<u8> = (0..INPUT_PLANES * d)
            .flat_map(|i| f32_to_f16(if i == 0 { 1.5 } else { 0.0 }).to_le_bytes())
            .collect();
        let pos_embed_f32: Vec<u8> = (0..BOARD_SQUARES * d)
            .flat_map(|i| (if i == 3 { -0.5f32 } else { 0.0f32 }).to_le_bytes())
            .collect();
        let loop_step_f16: Vec<u8> = (0..2 * d)
            .flat_map(|i| f32_to_f16(if i >= d { 0.25 } else { 0.5 }).to_le_bytes())
            .collect();
        let smol_gen_f16: Vec<u8> = (0..sg * BOARD_SQUARES * BOARD_SQUARES)
            .flat_map(|i| f32_to_f16(if i == 7 { 2.0 } else { 0.0 }).to_le_bytes())
            .collect();
        let wdl_head_f16: Vec<u8> = (0..5 * d)
            .flat_map(|i| f32_to_f16(if i == 0 { 0.75 } else { 0.0 }).to_le_bytes())
            .collect();
        let policy_head_f16: Vec<u8> = (0..64 * d)
            .flat_map(|i| f32_to_f16(if i == 1 { -1.25 } else { 0.0 }).to_le_bytes())
            .collect();

        // prelude.0.qkv_w quantized per-channel INT8: channel 0 = 10 * 0.125 = 1.25, channel 1 = -8 * 0.25 = -2.0.
        let mut pre_qkv_i8 = vec![0u8; 3 * d * d];
        pre_qkv_i8[0] = 10i8 as u8;
        pre_qkv_i8[d] = (-8i8) as u8;
        let mut pre_qkv_scales = vec![0.0f32; 3 * d];
        pre_qkv_scales[0] = 0.125;
        pre_qkv_scales[1] = 0.25;
        let pre_qkv_scale_bytes: Vec<u8> =
            pre_qkv_scales.iter().flat_map(|v| v.to_le_bytes()).collect();

        // Distinct loop.0 and loop.1 weights to confirm per-layer binding.
        let loop0_qkv_f16: Vec<u8> = (0..3 * d * d)
            .flat_map(|_| f32_to_f16(0.5).to_le_bytes())
            .collect();
        let loop1_qkv_f16: Vec<u8> = (0..3 * d * d)
            .flat_map(|_| f32_to_f16(-0.5).to_le_bytes())
            .collect();

        // Store loop.0.smol_compress as [32, d] so packer transposes to [d, 32].
        let mut loop0_comp_vals = vec![0u16; 32 * d];
        loop0_comp_vals[5 * d + 2] = f32_to_f16(3.0);
        let loop0_comp_f16: Vec<u8> = loop0_comp_vals
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        // coda.0.ffn_down quantized per-channel INT8.
        let mut coda_down_i8 = vec![0u8; d * ff];
        coda_down_i8[0] = 4i8 as u8;
        let coda_down_scales: Vec<u8> = (0..d)
            .flat_map(|c| (if c == 0 { 0.5f32 } else { 0.0f32 }).to_le_bytes())
            .collect();

        let inputs = [
            TensorInput {
                name: "input_embed",
                dtype: TensorDtype::F16,
                shape: &[INPUT_PLANES as u32, d as u32],
                data: &input_embed_f16,
            },
            TensorInput {
                name: "pos_embed",
                dtype: TensorDtype::F32,
                shape: &[BOARD_SQUARES as u32, d as u32],
                data: &pos_embed_f32,
            },
            TensorInput {
                name: "loop_step_embed",
                dtype: TensorDtype::F16,
                shape: &[2, d as u32],
                data: &loop_step_f16,
            },
            TensorInput {
                name: "smol_weight_gen",
                dtype: TensorDtype::F16,
                shape: &[sg as u32, (BOARD_SQUARES * BOARD_SQUARES) as u32],
                data: &smol_gen_f16,
            },
            TensorInput {
                name: "wdl_head",
                dtype: TensorDtype::F16,
                shape: &[5, d as u32],
                data: &wdl_head_f16,
            },
            TensorInput {
                name: "policy_head",
                dtype: TensorDtype::F16,
                shape: &[64, d as u32],
                data: &policy_head_f16,
            },
            TensorInput {
                name: "prelude.0.qkv_w",
                dtype: TensorDtype::I8,
                shape: &[(3 * d) as u32, d as u32],
                data: &pre_qkv_i8,
            },
            TensorInput {
                name: "prelude.0.qkv_w.scale",
                dtype: TensorDtype::F32,
                shape: &[(3 * d) as u32],
                data: &pre_qkv_scale_bytes,
            },
            TensorInput {
                name: "loop.0.qkv_w",
                dtype: TensorDtype::F16,
                shape: &[(3 * d) as u32, d as u32],
                data: &loop0_qkv_f16,
            },
            TensorInput {
                name: "loop.0.smol_compress",
                dtype: TensorDtype::F16,
                shape: &[32, d as u32],
                data: &loop0_comp_f16,
            },
            TensorInput {
                name: "loop.1.qkv_w",
                dtype: TensorDtype::F16,
                shape: &[(3 * d) as u32, d as u32],
                data: &loop1_qkv_f16,
            },
            TensorInput {
                name: "coda.0.ffn_down",
                dtype: TensorDtype::I8,
                shape: &[d as u32, ff as u32],
                data: &coda_down_i8,
            },
            TensorInput {
                name: "coda.0.ffn_down.scale",
                dtype: TensorDtype::F32,
                shape: &[d as u32],
                data: &coda_down_scales,
            },
        ];

        let encoded = encode_finn_weights(&spec, &inputs).expect("encode archive");
        let parsed = parse_finn_weights(encoded).expect("parse archive");
        let slab = pack_weights_f16_slab(&parsed);

        let expected_len = compute_weight_slab_elems(&spec);
        assert_eq!(slab.len(), expected_len);

        let shared_len = (INPUT_PLANES * d)
            + (BOARD_SQUARES * d)
            + (2 * d)
            + (sg * BOARD_SQUARES * BOARD_SQUARES)
            + d
            + (5 * d)
            + 5
            + (64 * d)
            + (64 * d)
            + (3 * 64);
        let per_layer = d
            + (3 * d * d)
            + (d * d)
            + (d * 32)
            + (sh * BOARD_SQUARES * 32)
            + (spec.n_heads as usize * sg * sh)
            + d
            + (ff * d)
            + (ff * d)
            + (d * ff);

        // Shared offsets.
        assert_eq!(slab[0], f32_to_f16(1.5));
        assert_eq!(slab[INPUT_PLANES * d + 3], f32_to_f16(-0.5));
        let step_off = (INPUT_PLANES + BOARD_SQUARES) * d;
        assert_eq!(slab[step_off], f32_to_f16(0.5));
        assert_eq!(slab[step_off + d], f32_to_f16(0.25));
        let gen_off = step_off + 2 * d;
        assert_eq!(slab[gen_off + 7], f32_to_f16(2.0));
        let final_ln_off = gen_off + sg * BOARD_SQUARES * BOARD_SQUARES;
        assert_eq!(slab[final_ln_off], f32_to_f16(1.0));
        let val_off = final_ln_off + d;
        assert_eq!(slab[val_off], f32_to_f16(0.75));
        let pol_from_off = val_off + 5 * d + 5;
        assert_eq!(slab[pol_from_off + 1], f32_to_f16(-1.25));

        // Prelude layer 0: default ln1_gamma=1.0, INT8 per-channel dequant on qkv_w.
        let pre0 = shared_len;
        assert_eq!(slab[pre0], f32_to_f16(1.0));
        assert_eq!(slab[pre0 + d], f32_to_f16(1.25));
        assert_eq!(slab[pre0 + d + d], f32_to_f16(-2.0));

        // Loop layers 0 and 1 have distinct qkv_w values, and loop.0 smol_compress transposed [32, d] -> [d, 32].
        let loop0 = shared_len + per_layer;
        let loop1 = shared_len + 2 * per_layer;
        assert_eq!(slab[loop0 + d], f32_to_f16(0.5));
        assert_eq!(slab[loop1 + d], f32_to_f16(-0.5));
        let loop0_comp_off = loop0 + d + 3 * d * d + d * d;
        assert_eq!(slab[loop0_comp_off + 2 * 32 + 5], f32_to_f16(3.0));

        // Coda layer 0: INT8 ffn_down element 0 = 4 * 0.5 = 2.0.
        let coda0 = shared_len + 3 * per_layer;
        let coda0_down_off = coda0 + per_layer - d * ff;
        assert_eq!(slab[coda0_down_off], f32_to_f16(2.0));
    }

    #[test]
    fn policy_topk_matches_full_sort_oracle_and_mock_backend() {
        let mut logits = vec![-5.0f32; POLICY_SIZE];
        // Include ties to verify deterministic smaller-index tie-breaking matching GPU warp_argmax.
        logits[17] = 4.25;
        logits[5] = 4.25;
        logits[1857] = 7.5;
        logits[900] = 6.0;
        logits[42] = f32::NAN;
        for i in 0..32usize {
            logits[200 + i * 13] = 1.0 + (i as f32) * 0.15;
        }

        let got = extract_policy_topk(&logits);
        let mut oracle: Vec<(u16, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u16, if v.is_finite() { v } else { -1e30 }))
            .collect();
        oracle.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        for k in 0..POLICY_TOPK {
            assert_eq!(got.idx[k], oracle[k].0, "mismatch idx at rank {k}");
            assert_eq!(got.logit[k], oracle[k].1, "mismatch logit at rank {k}");
        }
        assert_eq!(got.idx[0], 1857);
        assert_eq!(got.idx[1], 900);
        // Tie on 4.25: index 5 must precede index 17.
        let pos5 = got.idx.iter().position(|&x| x == 5).expect("idx 5 in topk");
        let pos17 = got.idx.iter().position(|&x| x == 17).expect("idx 17 in topk");
        assert!(pos5 < pos17);

        // Verify MockBackend top-k Tier-1 & Tier-2 match full-policy Tier-1 & Tier-2 exactly.
        let backend_full = EvalBackend::mock(1);
        let backend_topk = EvalBackend::mock(1);
        let planes = make_planes(&[(4, 27), (0, 12), (5, 4)], &[(3, 56), (5, 60)]);
        let mut e_full = [EvalOut::default(); 1];
        let mut p_full = vec![0.0f32; POLICY_SIZE];
        backend_full
            .eval_tier1_batch(0, &planes, 1, &mut e_full, &mut p_full)
            .expect("full tier1");

        let mut e_topk = [EvalOut::default(); 1];
        let mut tk = [PolicyTopK::default(); 1];
        backend_topk
            .eval_tier1_topk(0, &planes, 1, &mut e_topk, &mut tk)
            .expect("topk tier1");

        assert_eq!(e_full[0], e_topk[0]);
        assert_eq!(tk[0], extract_policy_topk(&p_full));

        let slots = [e_full[0].hidden_slot];
        let mut t2_full = [EvalOut::default(); 1];
        let mut t2_p = vec![0.0f32; POLICY_SIZE];
        backend_full
            .eval_tier2_refine(0, &slots, &planes, 1, &mut t2_full, &mut t2_p)
            .expect("full tier2");
        let mut t2_topk = [EvalOut::default(); 1];
        let mut t2_tk = [PolicyTopK::default(); 1];
        backend_topk
            .eval_tier2_refine_topk(0, &slots, &planes, 1, &mut t2_topk, &mut t2_tk)
            .expect("topk tier2");

        assert_eq!(t2_full[0], t2_topk[0]);
        assert_eq!(t2_tk[0], extract_policy_topk(&t2_p));
    }
}

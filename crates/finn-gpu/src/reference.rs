use crate::BOARD_SQUARES;

pub const SMOLGEN_COMPRESS_DIM: usize = 32;
pub const SMOLGEN_MAX_HIDDEN: usize = 512;
pub const SMOLGEN_MAX_GEN: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmolgenMhaParams {
    pub batch: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub smolgen_hidden: usize,
    pub smolgen_gen_sz: usize,
}

impl SmolgenMhaParams {
    pub fn validate(&self) -> Result<usize, String> {
        if self.batch == 0 || self.d_model == 0 || self.n_heads == 0 {
            return Err(format!(
                "invalid smolgen dimensions: batch={} d_model={} n_heads={}",
                self.batch, self.d_model, self.n_heads
            ));
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(format!(
                "d_model {} is not divisible by n_heads {}",
                self.d_model, self.n_heads
            ));
        }
        if self.smolgen_hidden == 0 || self.smolgen_hidden > SMOLGEN_MAX_HIDDEN {
            return Err(format!(
                "smolgen_hidden {} out of range 1..={SMOLGEN_MAX_HIDDEN}",
                self.smolgen_hidden
            ));
        }
        if self.smolgen_gen_sz == 0 || self.smolgen_gen_sz > SMOLGEN_MAX_GEN {
            return Err(format!(
                "smolgen_gen_sz {} out of range 1..={SMOLGEN_MAX_GEN}",
                self.smolgen_gen_sz
            ));
        }
        Ok(self.d_model / self.n_heads)
    }

    pub fn validate_inputs(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        hidden: &[f32],
        weights: &SmolgenWeightsRef<'_>,
    ) -> Result<usize, String> {
        let d_head = self.validate()?;
        let token_elems = self.batch * BOARD_SQUARES * self.d_model;
        let comp_len = BOARD_SQUARES * SMOLGEN_COMPRESS_DIM;
        let pair_len = BOARD_SQUARES * BOARD_SQUARES;

        let checks = [
            ("q", q.len(), token_elems),
            ("k", k.len(), token_elems),
            ("v", v.len(), token_elems),
            ("hidden", hidden.len(), token_elems),
            ("w_compress", weights.w_compress.len(), self.d_model * SMOLGEN_COMPRESS_DIM),
            ("w_fc1", weights.w_fc1.len(), self.smolgen_hidden * comp_len),
            (
                "w_fc2",
                weights.w_fc2.len(),
                self.n_heads * self.smolgen_gen_sz * self.smolgen_hidden,
            ),
            ("w_gen", weights.w_gen.len(), self.smolgen_gen_sz * pair_len),
        ];
        for (name, actual, expected) in checks {
            if actual != expected {
                return Err(format!(
                    "{name} length {actual} does not match expected {expected}"
                ));
            }
        }
        Ok(d_head)
    }
}

pub struct SmolgenWeightsRef<'a> {
    pub w_compress: &'a [f32],
    pub w_fc1: &'a [f32],
    pub w_fc2: &'a [f32],
    pub w_gen: &'a [f32],
}

/// Exact FP32 CPU oracle for `finn_smolgen_bias_kernel` in `csrc/smolgen_mha.cu`.
/// Input `hidden` has layout `[B, 64, d_model]`, output bias has layout `[B, n_heads, 64, 64]`.
pub fn smolgen_bias_ref_f32(
    params: &SmolgenMhaParams,
    hidden: &[f32],
    weights: &SmolgenWeightsRef<'_>,
) -> Result<Vec<f32>, String> {
    params.validate()?;
    let token_elems = params.batch * BOARD_SQUARES * params.d_model;
    let comp_len = BOARD_SQUARES * SMOLGEN_COMPRESS_DIM;
    let pair_len = BOARD_SQUARES * BOARD_SQUARES;
    if hidden.len() != token_elems {
        return Err(format!(
            "hidden length {} != expected {token_elems}",
            hidden.len()
        ));
    }
    if weights.w_compress.len() != params.d_model * SMOLGEN_COMPRESS_DIM {
        return Err("w_compress length mismatch".to_string());
    }
    if weights.w_fc1.len() != params.smolgen_hidden * comp_len {
        return Err("w_fc1 length mismatch".to_string());
    }
    if weights.w_fc2.len() != params.n_heads * params.smolgen_gen_sz * params.smolgen_hidden {
        return Err("w_fc2 length mismatch".to_string());
    }
    if weights.w_gen.len() != params.smolgen_gen_sz * pair_len {
        return Err("w_gen length mismatch".to_string());
    }

    let hidden_dim = params.smolgen_hidden;
    let gen_dim = params.smolgen_gen_sz;
    let mut out_bias = vec![0.0f32; params.batch * params.n_heads * pair_len];
    let mut comp = vec![0.0f32; comp_len];
    let mut mid = vec![0.0f32; hidden_dim];
    let mut gen_act = vec![0.0f32; gen_dim];

    for b in 0..params.batch {
        let x_b = &hidden[b * BOARD_SQUARES * params.d_model..(b + 1) * BOARD_SQUARES * params.d_model];

        // 1. Compress per-square features [64, d_model] -> [64, 32].
        for sq in 0..BOARD_SQUARES {
            let x_sq = &x_b[sq * params.d_model..(sq + 1) * params.d_model];
            for c in 0..SMOLGEN_COMPRESS_DIM {
                let mut acc = 0.0f32;
                for (d, &xv) in x_sq.iter().enumerate() {
                    acc += xv * weights.w_compress[d * SMOLGEN_COMPRESS_DIM + c];
                }
                comp[sq * SMOLGEN_COMPRESS_DIM + c] = acc;
            }
        }

        // 2. Board-level MLP: fc1 + layer normalization (eps = 1e-5) + SiLU.
        let mut sum = 0.0f32;
        let mut sq_sum = 0.0f32;
        for (h, slot) in mid.iter_mut().enumerate() {
            let row = &weights.w_fc1[h * comp_len..(h + 1) * comp_len];
            let mut acc = 0.0f32;
            for (&cv, &wv) in comp.iter().zip(row.iter()) {
                acc += cv * wv;
            }
            *slot = acc;
            sum += acc;
            sq_sum += acc * acc;
        }
        let inv_n = 1.0f32 / (hidden_dim as f32);
        let mean = sum * inv_n;
        let var = (sq_sum * inv_n - mean * mean).max(0.0f32);
        let inv_std = 1.0f32 / (var + 1e-5f32).sqrt();
        for v in &mut mid {
            let norm = (*v - mean) * inv_std;
            *v = norm / (1.0f32 + (-norm).exp());
        }

        // 3. Per-head generation projected through shared weight_gen -> [64, 64] bias.
        for head in 0..params.n_heads {
            for (g, dst) in gen_act.iter_mut().enumerate() {
                let row_start = (head * gen_dim + g) * hidden_dim;
                let row = &weights.w_fc2[row_start..row_start + hidden_dim];
                let mut acc = 0.0f32;
                for (&mv, &wv) in mid.iter().zip(row.iter()) {
                    acc += mv * wv;
                }
                *dst = acc / (1.0f32 + (-acc).exp());
            }

            let bias_base = (b * params.n_heads + head) * pair_len;
            let bias_bh = &mut out_bias[bias_base..bias_base + pair_len];
            for (pair, dst) in bias_bh.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (g, &gv) in gen_act.iter().enumerate() {
                    acc += gv * weights.w_gen[g * pair_len + pair];
                }
                *dst = acc;
            }
        }
    }

    Ok(out_bias)
}

/// Exact FP32 CPU oracle for `finn_mha_64x64_kernel` in `csrc/smolgen_mha.cu`.
/// Inputs `q`, `k`, `v` and output share layout `[B, 64, d_model]`; `smolgen_bias` is `[B, n_heads, 64, 64]`.
pub fn mha_64x64_ref_f32(
    params: &SmolgenMhaParams,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    smolgen_bias: &[f32],
) -> Result<Vec<f32>, String> {
    let d_head = params.validate()?;
    let token_elems = params.batch * BOARD_SQUARES * params.d_model;
    let pair_len = BOARD_SQUARES * BOARD_SQUARES;
    let bias_elems = params.batch * params.n_heads * pair_len;
    if q.len() != token_elems || k.len() != token_elems || v.len() != token_elems {
        return Err("q/k/v buffer length mismatch".to_string());
    }
    if smolgen_bias.len() != bias_elems {
        return Err(format!(
            "smolgen_bias length {} != expected {bias_elems}",
            smolgen_bias.len()
        ));
    }

    let scale = 1.0f32 / (d_head as f32).sqrt();
    let mut out = vec![0.0f32; token_elems];
    let mut scores = [0.0f32; BOARD_SQUARES];
    let mut weights_row = [0.0f32; BOARD_SQUARES];

    for b in 0..params.batch {
        let b_base = b * BOARD_SQUARES * params.d_model;
        for head in 0..params.n_heads {
            let head_off = head * d_head;
            let bias_bh = &smolgen_bias[(b * params.n_heads + head) * pair_len..];

            for q_sq in 0..BOARD_SQUARES {
                let q_row = &q[b_base + q_sq * params.d_model + head_off..][..d_head];
                let mut row_max = f32::NEG_INFINITY;
                for (k_sq, score_slot) in scores.iter_mut().enumerate() {
                    let k_row = &k[b_base + k_sq * params.d_model + head_off..][..d_head];
                    let mut dot = 0.0f32;
                    for (&qv, &kv) in q_row.iter().zip(k_row.iter()) {
                        dot += qv * kv;
                    }
                    let s = dot * scale + bias_bh[q_sq * BOARD_SQUARES + k_sq];
                    *score_slot = s;
                    if s > row_max {
                        row_max = s;
                    }
                }

                let mut sum_exp = 0.0f32;
                for (&s, w_slot) in scores.iter().zip(weights_row.iter_mut()) {
                    let e = (s - row_max).exp();
                    *w_slot = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0f32 / sum_exp;
                for w_slot in &mut weights_row {
                    *w_slot *= inv_sum;
                }

                let out_row = &mut out[b_base + q_sq * params.d_model + head_off..][..d_head];
                for (d, out_slot) in out_row.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for (k_sq, &w_k) in weights_row.iter().enumerate() {
                        acc += w_k * v[b_base + k_sq * params.d_model + head_off + d];
                    }
                    *out_slot = acc;
                }
            }
        }
    }

    Ok(out)
}

/// Combined FP32 CPU reference matching `finn_smolgen_bias_kernel` + `finn_mha_64x64_kernel`.
/// Tensors `q`, `k`, `v`, `hidden`, and the returned output all have layout `[B, 64, d_model]`.
pub fn smolgen_mha_ref_f32(
    params: &SmolgenMhaParams,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    hidden: &[f32],
    weights: &SmolgenWeightsRef<'_>,
) -> Result<Vec<f32>, String> {
    params.validate_inputs(q, k, v, hidden, weights)?;
    let bias = smolgen_bias_ref_f32(params, hidden, weights)?;
    mha_64x64_ref_f32(params, q, k, v, &bias)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 40) as f32) / 16_777_216.0 - 0.5;
            out.push(u * 2.0 * scale);
        }
        out
    }

    #[test]
    fn smolgen_mha_ref_satisfies_row_sum_zero_bias_and_determinism() {
        let params = SmolgenMhaParams {
            batch: 2,
            d_model: 32,
            n_heads: 4,
            smolgen_hidden: 16,
            smolgen_gen_sz: 8,
        };
        let token_elems = params.batch * BOARD_SQUARES * params.d_model;
        let comp_len = BOARD_SQUARES * SMOLGEN_COMPRESS_DIM;
        let pair_len = BOARD_SQUARES * BOARD_SQUARES;

        let q = seeded_vec(token_elems, 0x101, 0.5);
        let k = seeded_vec(token_elems, 0x202, 0.5);
        let v = seeded_vec(token_elems, 0x303, 0.5);
        let hidden = seeded_vec(token_elems, 0x404, 0.5);

        let w_compress = seeded_vec(params.d_model * SMOLGEN_COMPRESS_DIM, 0x505, 0.2);
        let w_fc1 = seeded_vec(params.smolgen_hidden * comp_len, 0x606, 0.05);
        let w_fc2 = seeded_vec(
            params.n_heads * params.smolgen_gen_sz * params.smolgen_hidden,
            0x707,
            0.2,
        );
        let w_gen = seeded_vec(params.smolgen_gen_sz * pair_len, 0x808, 0.2);

        let weights = SmolgenWeightsRef {
            w_compress: &w_compress,
            w_fc1: &w_fc1,
            w_fc2: &w_fc2,
            w_gen: &w_gen,
        };

        // 1. Attention row sums == 1.0: constant V = 1.0 across all keys yields exact 1.0 output.
        let v_ones = vec![1.0f32; token_elems];
        let ones_out =
            smolgen_mha_ref_f32(&params, &q, &k, &v_ones, &hidden, &weights).expect("ones ref");
        let max_row_sum_err = ones_out
            .iter()
            .map(|&x| (x - 1.0f32).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_row_sum_err < 1e-6,
            "attention row sums drifted from 1.0: max_err={max_row_sum_err}"
        );

        // 2. Zero smolgen bias matches standard scaled dot-product MHA.
        let zero_gen = vec![0.0f32; w_gen.len()];
        let zero_weights = SmolgenWeightsRef {
            w_compress: &w_compress,
            w_fc1: &w_fc1,
            w_fc2: &w_fc2,
            w_gen: &zero_gen,
        };
        let via_smolgen =
            smolgen_mha_ref_f32(&params, &q, &k, &v, &hidden, &zero_weights).expect("zero bias");
        let zero_bias = vec![0.0f32; params.batch * params.n_heads * pair_len];
        let std_mha =
            mha_64x64_ref_f32(&params, &q, &k, &v, &zero_bias).expect("standard mha");
        assert_eq!(via_smolgen, std_mha);

        // 3. Deterministic output on seeded inputs, and non-zero bias alters result.
        let run_a = smolgen_mha_ref_f32(&params, &q, &k, &v, &hidden, &weights).expect("run a");
        let run_b = smolgen_mha_ref_f32(&params, &q, &k, &v, &hidden, &weights).expect("run b");
        assert_eq!(run_a, run_b);

        let bias_delta = run_a
            .iter()
            .zip(std_mha.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            bias_delta > 1e-4,
            "non-zero smolgen weights should shift attention output (delta={bias_delta})"
        );
    }

    #[test]
    fn smolgen_mha_ref_rejects_bad_shapes() {
        let bad = SmolgenMhaParams {
            batch: 1,
            d_model: 30,
            n_heads: 4,
            smolgen_hidden: 16,
            smolgen_gen_sz: 8,
        };
        let empty = SmolgenWeightsRef {
            w_compress: &[],
            w_fc1: &[],
            w_fc2: &[],
            w_gen: &[],
        };
        assert!(smolgen_mha_ref_f32(&bad, &[], &[], &[], &[], &empty).is_err());
    }
}

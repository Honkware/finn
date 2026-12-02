#include "finn_kernels.h"

#include <math.h>

namespace {

constexpr int kInputPlanes = FINN_INPUT_PLANES;
constexpr int kBoardSquares = FINN_BOARD_SQUARES;
constexpr int kPolicySize = FINN_POLICY_SIZE;

__constant__ uint16_t kPolicyMoveTable[FINN_POLICY_SIZE];

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__global__ void finn_embed_planes_kernel(
    const uint8_t* __restrict__ planes,
    const __half* __restrict__ w_embed,
    const __half* __restrict__ pos_embed,
    __half* __restrict__ out_hidden,
    int d_model
) {
    const int sq = blockIdx.x;
    const int b = blockIdx.y;
    const uint8_t* p_b = planes + static_cast<size_t>(b) * kInputPlanes * kBoardSquares;
    __half* dst = out_hidden + (static_cast<size_t>(b) * kBoardSquares + sq) * d_model;

    for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
        float acc = __half2float(pos_embed[sq * d_model + d]);
        for (int p = 0; p < kInputPlanes; ++p) {
            const uint8_t val = p_b[p * kBoardSquares + sq];
            if (val != 0) {
                acc += static_cast<float>(val) * __half2float(w_embed[p * d_model + d]);
            }
        }
        dst[d] = __float2half(acc);
    }
}

__global__ void finn_add_loop_step_embed_kernel(
    __half* __restrict__ hidden,
    const __half* __restrict__ step_embed,
    int d_model
) {
    const int token = blockIdx.x;
    __half* row = hidden + static_cast<size_t>(token) * d_model;
    for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
        row[d] = __float2half(__half2float(row[d]) + __half2float(step_embed[d]));
    }
}

__global__ void finn_rmsnorm_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ gamma,
    __half* __restrict__ out,
    int d_model
) {
    const int token = blockIdx.x;
    const __half* row = x + static_cast<size_t>(token) * d_model;
    __half* dst = out + static_cast<size_t>(token) * d_model;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    const bool row_aligned2 =
        ((d_model & 1) == 0) && ((reinterpret_cast<uintptr_t>(row) & 3u) == 0);
    float local = 0.0f;
    if (row_aligned2) {
        const int half2_n = d_model >> 1;
        const __half2* row2 = reinterpret_cast<const __half2*>(row);
        for (int i = tid; i < half2_n; i += blockDim.x) {
            const float2 fv = __half22float2(row2[i]);
            local += fv.x * fv.x + fv.y * fv.y;
        }
    } else {
        for (int d = tid; d < d_model; d += blockDim.x) {
            const float v = __half2float(row[d]);
            local += v * v;
        }
    }

    local = warp_sum(local);
    __shared__ float s_warp[8];
    if (lane == 0) {
        s_warp[warp] = local;
    }
    __syncthreads();

    __shared__ float s_inv_rms;
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            total += s_warp[w];
        }
        s_inv_rms = rsqrtf(total / static_cast<float>(d_model) + 1e-5f);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    const bool dst_aligned2 =
        row_aligned2 && ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0);
    const bool gam_aligned2 =
        dst_aligned2 && ((reinterpret_cast<uintptr_t>(gamma) & 3u) == 0);
    if (gam_aligned2) {
        const int half2_n = d_model >> 1;
        const __half2* row2 = reinterpret_cast<const __half2*>(row);
        const __half2* gam2 = reinterpret_cast<const __half2*>(gamma);
        __half2* dst2 = reinterpret_cast<__half2*>(dst);
        for (int i = tid; i < half2_n; i += blockDim.x) {
            const float2 xv = __half22float2(row2[i]);
            const float2 gv = __half22float2(gam2[i]);
            dst2[i] = __floats2half2_rn(xv.x * inv_rms * gv.x, xv.y * inv_rms * gv.y);
        }
    } else if (dst_aligned2) {
        const int half2_n = d_model >> 1;
        const __half2* row2 = reinterpret_cast<const __half2*>(row);
        __half2* dst2 = reinterpret_cast<__half2*>(dst);
        for (int i = tid; i < half2_n; i += blockDim.x) {
            const float2 xv = __half22float2(row2[i]);
            const float g0 = __half2float(gamma[i * 2]);
            const float g1 = __half2float(gamma[i * 2 + 1]);
            dst2[i] = __floats2half2_rn(xv.x * inv_rms * g0, xv.y * inv_rms * g1);
        }
    } else {
        for (int d = tid; d < d_model; d += blockDim.x) {
            dst[d] = __float2half(__half2float(row[d]) * inv_rms * __half2float(gamma[d]));
        }
    }
}

// Row-major Y[tokens, out_dim] = X[tokens, in_dim] @ W[out_dim, in_dim]^T (+ Y).
inline void finn_gemm_f16_tc(
    cublasHandle_t cublas,
    const __half* x,
    const __half* w,
    __half* out,
    int tokens,
    int in_dim,
    int out_dim,
    bool residual_add
) {
    const float alpha = 1.0f;
    const float beta = residual_add ? 1.0f : 0.0f;
    cublasGemmEx(
        cublas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        out_dim,
        tokens,
        in_dim,
        &alpha,
        w,
        CUDA_R_16F,
        in_dim,
        x,
        CUDA_R_16F,
        in_dim,
        &beta,
        out,
        CUDA_R_16F,
        out_dim,
        CUBLAS_COMPUTE_32F_FAST_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

__global__ void finn_swiglu_mul_kernel(
    __half* __restrict__ gate,
    const __half* __restrict__ up,
    size_t n_elems
) {
    const size_t pair_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = pair_idx * 2;
    const bool aligned2 =
        (((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up)) & 3u) == 0);
    if (aligned2 && base + 1 < n_elems) {
        const __half2 g2 = reinterpret_cast<const __half2*>(gate)[pair_idx];
        const __half2 u2 = reinterpret_cast<const __half2*>(up)[pair_idx];
        const float2 gf = __half22float2(g2);
        const float2 uf = __half22float2(u2);
        reinterpret_cast<__half2*>(gate)[pair_idx] =
            __floats2half2_rn(silu_f(gf.x) * uf.x, silu_f(gf.y) * uf.y);
    } else {
        if (base < n_elems) {
            const float g = __half2float(gate[base]);
            const float u = __half2float(up[base]);
            gate[base] = __float2half(silu_f(g) * u);
        }
        if (base + 1 < n_elems) {
            const float g = __half2float(gate[base + 1]);
            const float u = __half2float(up[base + 1]);
            gate[base + 1] = __float2half(silu_f(g) * u);
        }
    }
}

__global__ void finn_ring_store_kernel(
    const __half* __restrict__ hidden,
    const uint32_t* __restrict__ slots,
    __half* __restrict__ ring_cache,
    uint32_t ring_slots,
    int d_model
) {
    const int b = blockIdx.x;
    const uint32_t raw_slot = slots[b];
    if (raw_slot == 0xffffffffu) {
        return;
    }
    const int elems = kBoardSquares * d_model;
    const uint32_t slot = raw_slot % ring_slots;
    const __half* src = hidden + static_cast<size_t>(b) * elems;
    __half* dst = ring_cache + static_cast<size_t>(slot) * elems;

    for (int i = threadIdx.x; i < elems; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void finn_ring_gather_kernel(
    const __half* __restrict__ ring_cache,
    const uint32_t* __restrict__ slots,
    __half* __restrict__ hidden,
    uint32_t ring_slots,
    int d_model
) {
    const int b = blockIdx.x;
    const int elems = kBoardSquares * d_model;
    const uint32_t slot = slots[b] % ring_slots;
    const __half* src = ring_cache + static_cast<size_t>(slot) * elems;
    __half* dst = hidden + static_cast<size_t>(b) * elems;

    for (int i = threadIdx.x; i < elems; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// Computes WDL, calibrated uncertainty sigma = exp(0.5 * clamp(logvar, -8, 4)),
// MLH = softplus(raw), factorized bilinear 64x64 -> 1858 policy from Tensor-Core
// pre-projected embeddings, and exact online-softmax Shannon policy entropy per board.
__global__ void finn_output_heads_kernel(
    const __half* __restrict__ norm_hidden,
    const __half* __restrict__ pol_from,
    const __half* __restrict__ pol_to,
    const __half* __restrict__ value_head_w,
    const __half* __restrict__ value_head_b,
    const __half* __restrict__ policy_promo_w,
    const uint32_t* __restrict__ slots,
    FinnEvalOut* __restrict__ out_evals,
    float* __restrict__ out_policy,
    int d_model,
    uint8_t tier
) {
    constexpr int kPolDim = FINN_POLICY_DIM;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;

    const __half* x_b = norm_hidden + static_cast<size_t>(b) * kBoardSquares * d_model;
    const __half* f_b = pol_from + static_cast<size_t>(b) * kBoardSquares * kPolDim;
    const __half* t_b = pol_to + static_cast<size_t>(b) * kBoardSquares * kPolDim;
    float* pol_b = out_policy + static_cast<size_t>(b) * kPolicySize;

    __shared__ float s_pool[1024];
    __shared__ float s_from[kBoardSquares * kPolDim];
    __shared__ float s_to[kBoardSquares * kPolDim];
    __shared__ float s_promo[3 * kPolDim];
    __shared__ float s_warp_reduce[8];

    const int pool_dim = d_model < 1024 ? d_model : 1024;
    for (int d = tid; d < pool_dim; d += nthreads) {
        float sum = 0.0f;
        for (int sq = 0; sq < kBoardSquares; ++sq) {
            sum += __half2float(x_b[sq * d_model + d]);
        }
        s_pool[d] = sum * (1.0f / static_cast<float>(kBoardSquares));
    }

    for (int idx = tid; idx < kBoardSquares * kPolDim; idx += nthreads) {
        s_from[idx] = __half2float(f_b[idx]);
        s_to[idx] = __half2float(t_b[idx]);
    }
    for (int idx = tid; idx < 3 * kPolDim; idx += nthreads) {
        s_promo[idx] = __half2float(policy_promo_w[idx]);
    }
    __syncthreads();

    // Emit 1,858 canonical Lc0 move logits via __constant__ lookup table.
    const float pol_scale = rsqrtf(static_cast<float>(kPolDim));
    float local_max = -1e30f;
    for (int m = tid; m < kPolicySize; m += nthreads) {
        const uint16_t packed = kPolicyMoveTable[m];
        const int from_sq = packed & 63;
        const int to_sq = (packed >> 6) & 63;
        const int promo = (packed >> 12) & 3;
        const float* f_row = s_from + from_sq * kPolDim;
        const float* t_row = s_to + to_sq * kPolDim;
        float logit = 0.0f;
        for (int p = 0; p < kPolDim; ++p) {
            logit += f_row[p] * t_row[p];
        }
        logit *= pol_scale;
        if (promo != 0) {
            const float* pr = s_promo + (promo - 1) * kPolDim;
            float p_delta = 0.0f;
            for (int p = 0; p < kPolDim; ++p) {
                p_delta += pr[p] * t_row[p];
            }
            logit += p_delta;
        }
        pol_b[m] = logit;
        local_max = fmaxf(local_max, logit);
    }

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    local_max = warp_max(local_max);
    if (lane == 0) {
        s_warp_reduce[warp_id] = local_max;
    }
    __syncthreads();

    __shared__ float s_pol_max;
    if (tid == 0) {
        float m = -1e30f;
        const int nwarps = nthreads >> 5;
        for (int w = 0; w < nwarps; ++w) {
            m = fmaxf(m, s_warp_reduce[w]);
        }
        s_pol_max = m;
    }
    __syncthreads();

    float local_z = 0.0f;
    float local_xz = 0.0f;
    const float pol_max = s_pol_max;
    for (int m = tid; m < kPolicySize; m += nthreads) {
        const float shifted = pol_b[m] - pol_max;
        const float e = __expf(shifted);
        local_z += e;
        local_xz += shifted * e;
    }

    local_z = warp_sum(local_z);
    local_xz = warp_sum(local_xz);
    __shared__ float s_z_sum;
    __shared__ float s_xz_sum;
    if (tid == 0) {
        s_z_sum = 0.0f;
        s_xz_sum = 0.0f;
    }
    __syncthreads();
    if (lane == 0) {
        atomicAdd(&s_z_sum, local_z);
        atomicAdd(&s_xz_sum, local_xz);
    }
    __syncthreads();

    if (tid == 0) {
        // 5 scalar head outputs: [w_logit, d_logit, l_logit, unc_logvar, mlh_raw].
        float head_out[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < 5; ++k) {
            const __half* w_row = value_head_w + static_cast<size_t>(k) * pool_dim;
            float acc = __half2float(value_head_b[k]);
            for (int d = 0; d < pool_dim; ++d) {
                acc += s_pool[d] * __half2float(w_row[d]);
            }
            head_out[k] = acc;
        }

        const float wdl_max = fmaxf(head_out[0], fmaxf(head_out[1], head_out[2]));
        const float ew = __expf(head_out[0] - wdl_max);
        const float ed = __expf(head_out[1] - wdl_max);
        const float el = __expf(head_out[2] - wdl_max);
        const float inv = 1.0f / (ew + ed + el);

        const float logvar = fminf(fmaxf(head_out[3], -8.0f), 4.0f);
        const float entropy = fmaxf(logf(fmaxf(s_z_sum, 1e-12f)) - s_xz_sum / fmaxf(s_z_sum, 1e-12f), 0.0f);

        FinnEvalOut res;
        res.wdl[0] = ew * inv;
        res.wdl[1] = ed * inv;
        res.wdl[2] = el * inv;
        res.uncertainty = sqrtf(__expf(logvar));
        res.policy_entropy = entropy;
        res.mlh = softplus_f(head_out[4]);
        res.tier = tier;
        res.hidden_slot = slots[b];
        out_evals[b] = res;
    }
}

void run_transformer_block(
    const FinnCudaConfig& cfg,
    const FinnDeviceWeights& w,
    const FinnLayerWeights& layer,
    const FinnGpuArena& arena,
    int batch,
    cudaStream_t stream
) {
    const int tokens = batch * kBoardSquares;
    const int d_model = static_cast<int>(cfg.d_model);
    const int n_heads = static_cast<int>(cfg.n_heads);
    const int d_head = d_model / n_heads;
    const int d_ff = static_cast<int>(cfg.d_ff);

    finn_rmsnorm_kernel<<<tokens, 256, 0, stream>>>(
        arena.d_hidden, layer.ln1_gamma, arena.d_norm, d_model
    );
    finn_launch_smolgen_bias(
        arena.cublas,
        arena.d_norm,
        layer.smol_compress,
        layer.smol_fc1,
        layer.smol_fc2,
        w.smol_weight_gen,
        arena.d_smol_comp,
        arena.d_smol_mid,
        arena.d_smol_gen,
        arena.d_smolgen_bias,
        batch,
        d_model,
        n_heads,
        static_cast<int>(cfg.smolgen_hidden),
        static_cast<int>(cfg.smolgen_gen_sz),
        stream
    );
    finn_gemm_f16_tc(
        arena.cublas, arena.d_norm, layer.qkv_w, arena.d_qkv, tokens, d_model, 3 * d_model, false
    );
    finn_launch_mha_64x64(
        arena.d_qkv, arena.d_smolgen_bias, arena.d_attn_out, batch, n_heads, d_head, stream
    );
    finn_gemm_f16_tc(
        arena.cublas, arena.d_attn_out, layer.out_w, arena.d_hidden, tokens, d_model, d_model, true
    );
    finn_rmsnorm_kernel<<<tokens, 256, 0, stream>>>(
        arena.d_hidden, layer.ln2_gamma, arena.d_norm, d_model
    );
    finn_gemm_f16_tc(
        arena.cublas, arena.d_norm, layer.ffn_gate, arena.d_ffn_buf, tokens, d_model, d_ff, false
    );
    finn_gemm_f16_tc(
        arena.cublas, arena.d_norm, layer.ffn_up, arena.d_ffn_up, tokens, d_model, d_ff, false
    );
    const size_t ffn_elems = static_cast<size_t>(tokens) * d_ff;
    const size_t ffn_pairs = (ffn_elems + 1) / 2;
    const int swiglu_blocks = static_cast<int>((ffn_pairs + 255) / 256);
    finn_swiglu_mul_kernel<<<swiglu_blocks, 256, 0, stream>>>(
        arena.d_ffn_buf, arena.d_ffn_up, ffn_elems
    );
    finn_gemm_f16_tc(
        arena.cublas, arena.d_ffn_buf, layer.ffn_down, arena.d_hidden, tokens, d_ff, d_model, true
    );
}

void run_output_heads(
    const FinnCudaConfig& cfg,
    const FinnDeviceWeights& w,
    const FinnGpuArena& arena,
    int batch,
    uint8_t tier,
    cudaStream_t stream
) {
    const int d_model = static_cast<int>(cfg.d_model);
    const int tokens = batch * kBoardSquares;
    finn_rmsnorm_kernel<<<tokens, 256, 0, stream>>>(
        arena.d_hidden, w.final_ln_gamma, arena.d_norm, d_model
    );
    finn_gemm_f16_tc(
        arena.cublas, arena.d_norm, w.policy_from_w, arena.d_pol_from, tokens, d_model, FINN_POLICY_DIM, false
    );
    finn_gemm_f16_tc(
        arena.cublas, arena.d_norm, w.policy_to_w, arena.d_pol_to, tokens, d_model, FINN_POLICY_DIM, false
    );
    finn_output_heads_kernel<<<batch, 256, 0, stream>>>(
        arena.d_norm,
        arena.d_pol_from,
        arena.d_pol_to,
        w.value_head_w,
        w.value_head_b,
        w.policy_promo_w,
        arena.d_slots,
        arena.d_evals,
        arena.d_policy,
        d_model,
        tier
    );
}

}  // namespace

cudaError_t finn_init_policy_table() {
    uint16_t h_table[FINN_POLICY_SIZE];
    finn_fill_policy_move_table(h_table);
    return cudaMemcpyToSymbol(kPolicyMoveTable, h_table, sizeof(h_table));
}

void finn_run_tier1_pipeline(
    const FinnCudaConfig& cfg,
    const FinnDeviceWeights& w,
    const FinnGpuArena& arena,
    int batch,
    cudaStream_t stream
) {
    const int d_model = static_cast<int>(cfg.d_model);
    const int tokens = batch * kBoardSquares;
    finn_embed_planes_kernel<<<dim3(kBoardSquares, batch), 256, 0, stream>>>(
        arena.d_planes, w.input_embed, w.pos_embed, arena.d_hidden, d_model
    );

    for (uint32_t i = 0; i < cfg.n_prelude; ++i) {
        run_transformer_block(cfg, w, w.prelude[i], arena, batch, stream);
    }

    for (uint32_t k = 0; k < cfg.k_tier1; ++k) {
        finn_add_loop_step_embed_kernel<<<tokens, 256, 0, stream>>>(
            arena.d_hidden, w.loop_step_embed + static_cast<size_t>(k) * d_model, d_model
        );
        for (uint32_t l = 0; l < cfg.n_loop_layers; ++l) {
            run_transformer_block(cfg, w, w.loop_layers[l], arena, batch, stream);
        }
    }

    // Cache recurrent hidden state into the per-GPU ring buffer for potential Tier-2 promotion.
    finn_ring_store_kernel<<<batch, 256, 0, stream>>>(
        arena.d_hidden, arena.d_slots, arena.d_ring_cache, arena.ring_slots, d_model
    );

    for (uint32_t i = 0; i < cfg.n_coda; ++i) {
        run_transformer_block(cfg, w, w.coda[i], arena, batch, stream);
    }

    run_output_heads(cfg, w, arena, batch, 1, stream);
}

void finn_run_tier2_pipeline(
    const FinnCudaConfig& cfg,
    const FinnDeviceWeights& w,
    const FinnGpuArena& arena,
    int batch,
    cudaStream_t stream
) {
    const int d_model = static_cast<int>(cfg.d_model);
    const int tokens = batch * kBoardSquares;

    // Resume directly from the Tier-1 ring-cached recurrent hidden state.
    finn_ring_gather_kernel<<<batch, 256, 0, stream>>>(
        arena.d_ring_cache, arena.d_slots, arena.d_hidden, arena.ring_slots, d_model
    );

    for (uint32_t k = cfg.k_tier1; k < cfg.k_tier2; ++k) {
        finn_add_loop_step_embed_kernel<<<tokens, 256, 0, stream>>>(
            arena.d_hidden, w.loop_step_embed + static_cast<size_t>(k) * d_model, d_model
        );
        for (uint32_t l = 0; l < cfg.n_loop_layers; ++l) {
            run_transformer_block(cfg, w, w.loop_layers[l], arena, batch, stream);
        }
    }

    for (uint32_t i = 0; i < cfg.n_coda; ++i) {
        run_transformer_block(cfg, w, w.coda[i], arena, batch, stream);
    }

    run_output_heads(cfg, w, arena, batch, 2, stream);
}

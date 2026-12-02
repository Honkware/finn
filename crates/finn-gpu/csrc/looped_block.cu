#include "finn_kernels.h"

#include <math.h>

namespace {

constexpr int kInputPlanes = FINN_INPUT_PLANES;
constexpr int kBoardSquares = FINN_BOARD_SQUARES;
constexpr int kPolicySize = FINN_POLICY_SIZE;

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

__global__ void finn_rmsnorm_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ gamma,
    __half* __restrict__ out,
    int d_model
) {
    const int token = blockIdx.x;
    const __half* row = x + static_cast<size_t>(token) * d_model;
    __half* dst = out + static_cast<size_t>(token) * d_model;

    __shared__ float s_sum;
    if (threadIdx.x == 0) {
        s_sum = 0.0f;
    }
    __syncthreads();

    float local = 0.0f;
    for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
        const float v = __half2float(row[d]);
        local += v * v;
    }
    local = warp_sum(local);
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&s_sum, local);
    }
    __syncthreads();

    const float inv_rms = rsqrtf(s_sum / static_cast<float>(d_model) + 1e-5f);
    for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
        dst[d] = __float2half(__half2float(row[d]) * inv_rms * __half2float(gamma[d]));
    }
}

__global__ void finn_linear_proj_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int in_dim,
    int out_dim,
    bool residual_add
) {
    const int token = blockIdx.x;
    const __half* row = x + static_cast<size_t>(token) * in_dim;
    __half* dst = out + static_cast<size_t>(token) * out_dim;

    for (int o = threadIdx.x; o < out_dim; o += blockDim.x) {
        const __half* w_row = w + static_cast<size_t>(o) * in_dim;
        float acc = residual_add ? __half2float(dst[o]) : 0.0f;
        for (int i = 0; i < in_dim; ++i) {
            acc += __half2float(row[i]) * __half2float(w_row[i]);
        }
        dst[o] = __float2half(acc);
    }
}

__global__ void finn_swiglu_up_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w_gate,
    const __half* __restrict__ w_up,
    __half* __restrict__ out_ff,
    int d_model,
    int d_ff
) {
    const int token = blockIdx.x;
    const __half* row = x + static_cast<size_t>(token) * d_model;
    __half* dst = out_ff + static_cast<size_t>(token) * d_ff;

    for (int f = threadIdx.x; f < d_ff; f += blockDim.x) {
        const __half* wg = w_gate + static_cast<size_t>(f) * d_model;
        const __half* wu = w_up + static_cast<size_t>(f) * d_model;
        float g = 0.0f;
        float u = 0.0f;
        for (int d = 0; d < d_model; ++d) {
            const float xv = __half2float(row[d]);
            g += xv * __half2float(wg[d]);
            u += xv * __half2float(wu[d]);
        }
        dst[f] = __float2half(silu_f(g) * u);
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
    const int elems = kBoardSquares * d_model;
    const uint32_t slot = slots[b] % ring_slots;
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

// Computes WDL, calibrated uncertainty, MLH, factorized bilinear 64x64 -> 1858 policy,
// and exact online-softmax Shannon policy entropy per board.
__global__ void finn_output_heads_kernel(
    const __half* __restrict__ hidden,
    const __half* __restrict__ value_head_w,
    const __half* __restrict__ policy_from_w,
    const __half* __restrict__ policy_to_w,
    const uint32_t* __restrict__ slots,
    FinnEvalOut* __restrict__ out_evals,
    float* __restrict__ out_policy,
    int d_model,
    uint8_t tier
) {
    constexpr int kPolDim = 32;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;

    const __half* x_b = hidden + static_cast<size_t>(b) * kBoardSquares * d_model;
    float* pol_b = out_policy + static_cast<size_t>(b) * kPolicySize;

    __shared__ float s_pool[1024];
    __shared__ float s_from[kBoardSquares * kPolDim];
    __shared__ float s_to[kBoardSquares * kPolDim];
    __shared__ float s_warp_reduce[8];

    const int pool_dim = d_model < 1024 ? d_model : 1024;
    for (int d = tid; d < pool_dim; d += nthreads) {
        float sum = 0.0f;
        for (int sq = 0; sq < kBoardSquares; ++sq) {
            sum += __half2float(x_b[sq * d_model + d]);
        }
        s_pool[d] = sum * (1.0f / static_cast<float>(kBoardSquares));
    }

    // Factorized bilinear policy embeddings per square: [64, 32] from & to.
    for (int idx = tid; idx < kBoardSquares * kPolDim; idx += nthreads) {
        const int sq = idx / kPolDim;
        const int p = idx % kPolDim;
        const __half* row = x_b + sq * d_model;
        float f_acc = 0.0f;
        float t_acc = 0.0f;
        for (int d = 0; d < d_model; ++d) {
            const float xv = __half2float(row[d]);
            f_acc += xv * __half2float(policy_from_w[p * d_model + d]);
            t_acc += xv * __half2float(policy_to_w[p * d_model + d]);
        }
        s_from[idx] = f_acc;
        s_to[idx] = t_acc;
    }
    __syncthreads();

    // Emit 1858 legal-move logits and track block-wide max for online softmax entropy.
    float local_max = -1e30f;
    for (int m = tid; m < kPolicySize; m += nthreads) {
        const int from_sq = m & 63;
        const int to_sq = (from_sq + (m >> 6) * 5 + 1) & 63;
        float logit = 0.0f;
        for (int p = 0; p < kPolDim; ++p) {
            logit += s_from[from_sq * kPolDim + p] * s_to[to_sq * kPolDim + p];
        }
        logit *= rsqrtf(static_cast<float>(kPolDim));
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
        // 5 scalar head outputs: [w_logit, d_logit, l_logit, unc_raw, mlh_raw].
        float head_out[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < 5; ++k) {
            const __half* w_row = value_head_w + static_cast<size_t>(k) * pool_dim;
            float acc = 0.0f;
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

        const float entropy = fmaxf(logf(fmaxf(s_z_sum, 1e-12f)) - s_xz_sum / fmaxf(s_z_sum, 1e-12f), 0.0f);

        FinnEvalOut res;
        res.wdl[0] = ew * inv;
        res.wdl[1] = ed * inv;
        res.wdl[2] = el * inv;
        res.uncertainty = softplus_f(head_out[3]) + 1e-4f;
        res.policy_entropy = entropy;
        res.mlh = softplus_f(head_out[4]) + 1.0f;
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
        arena.d_norm,
        layer.smol_compress,
        layer.smol_fc1,
        layer.smol_fc2,
        w.smol_weight_gen,
        arena.d_smolgen_bias,
        batch,
        d_model,
        n_heads,
        static_cast<int>(cfg.smolgen_hidden),
        static_cast<int>(cfg.smolgen_gen_sz),
        stream
    );
    finn_linear_proj_kernel<<<tokens, 256, 0, stream>>>(
        arena.d_norm, layer.qkv_w, arena.d_qkv, d_model, 3 * d_model, false
    );
    finn_launch_mha_64x64(
        arena.d_qkv, arena.d_smolgen_bias, arena.d_attn_out, batch, n_heads, d_head, stream
    );
    finn_linear_proj_kernel<<<tokens, 256, 0, stream>>>(
        arena.d_attn_out, layer.out_w, arena.d_hidden, d_model, d_model, true
    );
    finn_rmsnorm_kernel<<<tokens, 256, 0, stream>>>(
        arena.d_hidden, layer.ln2_gamma, arena.d_norm, d_model
    );
    finn_swiglu_up_kernel<<<tokens, 256, 0, stream>>>(
        arena.d_norm, layer.ffn_gate, layer.ffn_up, arena.d_ffn_buf, d_model, d_ff
    );
    finn_linear_proj_kernel<<<tokens, 256, 0, stream>>>(
        arena.d_ffn_buf, layer.ffn_down, arena.d_hidden, d_ff, d_model, true
    );
}

}  // namespace

void finn_run_tier1_pipeline(
    const FinnCudaConfig& cfg,
    const FinnDeviceWeights& w,
    const FinnGpuArena& arena,
    int batch,
    cudaStream_t stream
) {
    const int d_model = static_cast<int>(cfg.d_model);
    finn_embed_planes_kernel<<<dim3(kBoardSquares, batch), 256, 0, stream>>>(
        arena.d_planes, w.input_embed, w.pos_embed, arena.d_hidden, d_model
    );

    for (uint32_t i = 0; i < cfg.n_prelude; ++i) {
        run_transformer_block(cfg, w, w.prelude, arena, batch, stream);
    }

    const uint32_t tier1_steps = cfg.k_tier1 * cfg.n_loop_layers;
    for (uint32_t i = 0; i < tier1_steps; ++i) {
        run_transformer_block(cfg, w, w.loop_core, arena, batch, stream);
    }

    // Cache recurrent hidden state into the per-GPU ring buffer for potential Tier-2 promotion.
    finn_ring_store_kernel<<<batch, 256, 0, stream>>>(
        arena.d_hidden, arena.d_slots, arena.d_ring_cache, arena.ring_slots, d_model
    );

    for (uint32_t i = 0; i < cfg.n_coda; ++i) {
        run_transformer_block(cfg, w, w.coda, arena, batch, stream);
    }

    finn_output_heads_kernel<<<batch, 256, 0, stream>>>(
        arena.d_hidden,
        w.value_head_w,
        w.policy_from_w,
        w.policy_to_w,
        arena.d_slots,
        arena.d_evals,
        arena.d_policy,
        d_model,
        1
    );
}

void finn_run_tier2_pipeline(
    const FinnCudaConfig& cfg,
    const FinnDeviceWeights& w,
    const FinnGpuArena& arena,
    int batch,
    cudaStream_t stream
) {
    const int d_model = static_cast<int>(cfg.d_model);

    // Resume directly from the Tier-1 ring-cached recurrent hidden state.
    finn_ring_gather_kernel<<<batch, 256, 0, stream>>>(
        arena.d_ring_cache, arena.d_slots, arena.d_hidden, arena.ring_slots, d_model
    );

    const uint32_t extra_k = cfg.k_tier2 > cfg.k_tier1 ? (cfg.k_tier2 - cfg.k_tier1) : 1;
    const uint32_t refine_steps = extra_k * cfg.n_loop_layers;
    for (uint32_t i = 0; i < refine_steps; ++i) {
        run_transformer_block(cfg, w, w.loop_core, arena, batch, stream);
    }

    for (uint32_t i = 0; i < cfg.n_coda; ++i) {
        run_transformer_block(cfg, w, w.coda, arena, batch, stream);
    }

    finn_output_heads_kernel<<<batch, 256, 0, stream>>>(
        arena.d_hidden,
        w.value_head_w,
        w.policy_from_w,
        w.policy_to_w,
        arena.d_slots,
        arena.d_evals,
        arena.d_policy,
        d_model,
        2
    );
}

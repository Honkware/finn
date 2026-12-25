#include "finn_kernels.h"

#include <math.h>
#include <mma.h>
#include <vector>

namespace {

constexpr int kBoardSquares = FINN_BOARD_SQUARES;
constexpr int kSmolCompressDim = 32;
constexpr int kMaxSmolHidden = 512;
constexpr int kMaxSmolGen = 256;

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// In-place per-board LayerNorm (eps=1e-5) + SiLU on [batch, smol_hidden].
__global__ void finn_smol_ln_silu_kernel(
    __half* __restrict__ data,
    int smol_hidden
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    __half* row = data + static_cast<size_t>(b) * smol_hidden;

    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    const bool fast_vec4 = ((smol_hidden & 7) == 0)
        && (smol_hidden <= 1024)
        && (blockDim.x == 128)
        && ((reinterpret_cast<size_t>(row) & 15u) == 0);

    if (fast_vec4) {
        const int vec_n = smol_hidden >> 3;
        float4* row_v4 = reinterpret_cast<float4*>(row);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        float local_sum = 0.0f;
        float local_sq = 0.0f;
        if (tid < vec_n) {
            const float4 in4 = row_v4[tid];
            const __half2* ih = reinterpret_cast<const __half2*>(&in4);
            const float2 f0 = __half22float2(ih[0]);
            const float2 f1 = __half22float2(ih[1]);
            const float2 f2 = __half22float2(ih[2]);
            const float2 f3 = __half22float2(ih[3]);
            v0 = f0.x;
            v1 = f0.y;
            v2 = f1.x;
            v3 = f1.y;
            v4 = f2.x;
            v5 = f2.y;
            v6 = f3.x;
            v7 = f3.y;
            local_sum = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
            local_sq = ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3))
                     + ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));
        }

        local_sum = warp_reduce_sum(local_sum);
        local_sq = warp_reduce_sum(local_sq);
        if (lane == 0) {
            s_sum[warp] = local_sum;
            s_sq[warp] = local_sq;
        }
        __syncthreads();

        if (tid == 0) {
            float total_sum = 0.0f;
            float total_sq = 0.0f;
            for (int w = 0; w < nwarps; ++w) {
                total_sum += s_sum[w];
                total_sq += s_sq[w];
            }
            const float inv_n = 1.0f / static_cast<float>(smol_hidden);
            const float mean = total_sum * inv_n;
            const float var = fmaxf(total_sq * inv_n - mean * mean, 0.0f);
            s_mean = mean;
            s_inv_std = rsqrtf(var + 1e-5f);
        }
        __syncthreads();

        if (tid < vec_n) {
            const float mean = s_mean;
            const float inv_std = s_inv_std;
            float4 out4;
            __half2* oh = reinterpret_cast<__half2*>(&out4);
            oh[0] = __floats2half2_rn(
                silu_f((v0 - mean) * inv_std),
                silu_f((v1 - mean) * inv_std)
            );
            oh[1] = __floats2half2_rn(
                silu_f((v2 - mean) * inv_std),
                silu_f((v3 - mean) * inv_std)
            );
            oh[2] = __floats2half2_rn(
                silu_f((v4 - mean) * inv_std),
                silu_f((v5 - mean) * inv_std)
            );
            oh[3] = __floats2half2_rn(
                silu_f((v6 - mean) * inv_std),
                silu_f((v7 - mean) * inv_std)
            );
            row_v4[tid] = out4;
        }
        return;
    }

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (int h = tid; h < smol_hidden; h += blockDim.x) {
        const float v = __half2float(row[h]);
        local_sum += v;
        local_sq += v * v;
    }

    local_sum = warp_reduce_sum(local_sum);
    local_sq = warp_reduce_sum(local_sq);

    if (lane == 0) {
        s_sum[warp] = local_sum;
        s_sq[warp] = local_sq;
    }
    __syncthreads();

    if (tid == 0) {
        float total_sum = 0.0f;
        float total_sq = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            total_sum += s_sum[w];
            total_sq += s_sq[w];
        }
        const float inv_n = 1.0f / static_cast<float>(smol_hidden);
        const float mean = total_sum * inv_n;
        const float var = fmaxf(total_sq * inv_n - mean * mean, 0.0f);
        s_mean = mean;
        s_inv_std = rsqrtf(var + 1e-5f);
    }
    __syncthreads();

    const float mean = s_mean;
    const float inv_std = s_inv_std;
    for (int h = tid; h < smol_hidden; h += blockDim.x) {
        const float norm = (__half2float(row[h]) - mean) * inv_std;
        row[h] = __float2half(silu_f(norm));
    }
}

__global__ void finn_silu_f16_kernel(
    __half* __restrict__ data,
    size_t n_elems
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        data[idx] = __float2half(silu_f(__half2float(data[idx])));
    }
}

__global__ void finn_silu_f16_vec4_kernel(
    __half* __restrict__ data,
    size_t n_vecs
) {
    const size_t v = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v < n_vecs) {
        float4* data_v4 = reinterpret_cast<float4*>(data);
        const float4 in4 = data_v4[v];
        const __half2* ih = reinterpret_cast<const __half2*>(&in4);
        const float2 f0 = __half22float2(ih[0]);
        const float2 f1 = __half22float2(ih[1]);
        const float2 f2 = __half22float2(ih[2]);
        const float2 f3 = __half22float2(ih[3]);
        float4 out4;
        __half2* oh = reinterpret_cast<__half2*>(&out4);
        oh[0] = __floats2half2_rn(silu_f(f0.x), silu_f(f0.y));
        oh[1] = __floats2half2_rn(silu_f(f1.x), silu_f(f1.y));
        oh[2] = __floats2half2_rn(silu_f(f2.x), silu_f(f2.y));
        oh[3] = __floats2half2_rn(silu_f(f3.x), silu_f(f3.y));
        data_v4[v] = out4;
    }
}

// Fused warp-tiled online-softmax 64x64 multi-head attention.
// Grid: (n_heads, batch), Block: (32, 4). Each warp computes 16 query rows
// keeping all 64 key scores in registers across the 32 warp lanes (2 keys/lane).
__global__ void finn_mha_64x64_kernel(
    const __half* __restrict__ qkv,
    const __half* __restrict__ smolgen_bias,
    __half* __restrict__ out,
    int n_heads,
    int d_head,
    float* __restrict__ d_amax_out,
    float* __restrict__ d_amax_zero,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ d_act_scale
) {
    extern __shared__ __half smem[];
    __half* s_k = smem;
    __half* s_v = smem + kBoardSquares * d_head;
    __shared__ float s_w[4][kBoardSquares];
    __shared__ float s_out_max[4];

    const int head = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int nthreads = blockDim.x * blockDim.y;

    const int d_model = n_heads * d_head;
    const int qkv_stride = 3 * d_model;
    const size_t batch_qkv_base = static_cast<size_t>(b) * kBoardSquares * qkv_stride;

    // Stage K and V for this (batch, head) into shared memory once.
    const int kv_elems = kBoardSquares * d_head;
    for (int idx = tid; idx < kv_elems; idx += nthreads) {
        const int sq = idx / d_head;
        const int d = idx % d_head;
        const size_t row_base = batch_qkv_base + static_cast<size_t>(sq) * qkv_stride;
        s_k[idx] = qkv[row_base + d_model + head * d_head + d];
        s_v[idx] = qkv[row_base + 2 * d_model + head * d_head + d];
    }
    __syncthreads();

    const float scale = rsqrtf(static_cast<float>(d_head));
    const __half* bias_bh =
        smolgen_bias + (static_cast<size_t>(b) * n_heads + head) * (kBoardSquares * kBoardSquares);
    const int k0 = lane;
    const int k1 = lane + 32;

    const int q_start = warp * 16;
    const int q_end = q_start + 16;
    float local_max = 0.0f;
#if FINN_HAS_CUDA_FP8
    const bool direct_fp8 = (out_fp8 != nullptr && d_act_scale != nullptr);
    const float fp8_scale = direct_fp8 ? (*d_act_scale) : 1.0f;
    const float inv_fp8_scale = direct_fp8 ? (1.0f / fp8_scale) : 1.0f;
    const float hi_thresh = fp8_scale * 320.0f;
#else
    (void)out_fp8;
    (void)d_act_scale;
#endif

    for (int q = q_start; q < q_end; ++q) {
        const __half* q_ptr =
            qkv + batch_qkv_base + static_cast<size_t>(q) * qkv_stride + head * d_head;

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        const __half* k0_ptr = s_k + k0 * d_head;
        const __half* k1_ptr = s_k + k1 * d_head;
        for (int d = 0; d < d_head; ++d) {
            const float qv = __half2float(q_ptr[d]);
            dot0 += qv * __half2float(k0_ptr[d]);
            dot1 += qv * __half2float(k1_ptr[d]);
        }

        const float s0 = dot0 * scale + __half2float(bias_bh[q * kBoardSquares + k0]);
        const float s1 = dot1 * scale + __half2float(bias_bh[q * kBoardSquares + k1]);

        const float row_max = warp_reduce_max(fmaxf(s0, s1));
        const float p0 = __expf(s0 - row_max);
        const float p1 = __expf(s1 - row_max);
        const float inv_sum = 1.0f / warp_reduce_sum(p0 + p1);
        s_w[warp][k0] = p0 * inv_sum;
        s_w[warp][k1] = p1 * inv_sum;
        __syncwarp();

        const size_t row_out_off =
            (static_cast<size_t>(b) * kBoardSquares + q) * d_model + head * d_head;
        for (int d = lane; d < d_head; d += 32) {
            float acc = 0.0f;
            #pragma unroll 8
            for (int k = 0; k < kBoardSquares; ++k) {
                acc += s_w[warp][k] * __half2float(s_v[k * d_head + d]);
            }
            local_max = fmaxf(local_max, fabsf(acc));
#if FINN_HAS_CUDA_FP8
            if (direct_fp8) {
                const float qv = fminf(fmaxf(acc * inv_fp8_scale, -448.0f), 448.0f);
                out_fp8[row_out_off + d] = static_cast<uint8_t>(
                    __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3)
                );
            } else {
                out[row_out_off + d] = __float2half(acc);
            }
#else
            out[row_out_off + d] = __float2half(acc);
#endif
        }
        __syncwarp();
    }

#if FINN_HAS_CUDA_FP8
    if (direct_fp8) {
        if (__any_sync(0xffffffffu, local_max > hi_thresh)) {
            const float wmax = warp_reduce_max(local_max);
            if (lane == 0 && wmax > hi_thresh) {
                const float new_scale = fmaxf((wmax * 1.5f) / 448.0f, 1e-5f);
                atomicMax(reinterpret_cast<unsigned int*>(d_act_scale), __float_as_uint(new_scale));
            }
        }
        return;
    }
#endif

    if (d_amax_out != nullptr) {
        local_max = warp_reduce_max(local_max);
        if (lane == 0) {
            s_out_max[warp] = local_max;
        }
        __syncthreads();
        if (tid == 0) {
            const float bmax = fmaxf(fmaxf(s_out_max[0], s_out_max[1]), fmaxf(s_out_max[2], s_out_max[3]));
            if (bmax > 0.0f) {
                atomicMax(reinterpret_cast<unsigned int*>(d_amax_out), __float_as_uint(bmax));
            }
        }
    }
    if (d_amax_zero != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
        *d_amax_zero = 0.0f;
    }
}

// Fused FP16 WMMA Tensor Core 64x64 multi-head attention for d_head in {16, 32, 48, 64}.
// Grid: (n_heads, batch), Block: (32, 4). Uses +8 half shared-memory padding to avoid
// bank conflicts, float4 QKV loads, and aliases P over Q+K after Q@K^T to raise occupancy.
__global__ void finn_mha_64x64_wmma_kernel(
    const __half* __restrict__ qkv,
    const __half* __restrict__ smolgen_bias,
    __half* __restrict__ out,
    int n_heads,
    int d_head,
    float* __restrict__ d_amax_out,
    float* __restrict__ d_amax_zero,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ d_act_scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    extern __shared__ float smem_f[];

    const int ld_d = d_head + 8;
    constexpr int kLdP = kBoardSquares + 8;

    // Shared layout: s_scores[4 * 16 * 64] (16 KB), s_v[64 * ld_d], and s_q/s_k[2 * 64 * ld_d]
    // (reused after Step 1 as s_p[64 * kLdP]).
    float* s_scores = smem_f;
    __half* s_v = reinterpret_cast<__half*>(s_scores + 4 * 16 * kBoardSquares);
    __half* s_q = s_v + kBoardSquares * ld_d;
    __half* s_k = s_q + kBoardSquares * ld_d;
    __shared__ float s_out_max[4];

    const int head = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int nthreads = blockDim.x * blockDim.y;

    const int d_model = n_heads * d_head;
    const int qkv_stride = 3 * d_model;
    const size_t batch_qkv_base = static_cast<size_t>(b) * kBoardSquares * qkv_stride;

    const int vecs_per_row = d_head >> 3;
    const int total_vecs = kBoardSquares * vecs_per_row;
    for (int idx = tid; idx < total_vecs; idx += nthreads) {
        const int sq = idx / vecs_per_row;
        const int v = idx - sq * vecs_per_row;
        const size_t row_base = batch_qkv_base + static_cast<size_t>(sq) * qkv_stride;
        const int head_off = head * d_head + (v << 3);
        const int dst_off = sq * ld_d + (v << 3);
        *reinterpret_cast<float4*>(s_q + dst_off) =
            *reinterpret_cast<const float4*>(qkv + row_base + head_off);
        *reinterpret_cast<float4*>(s_k + dst_off) =
            *reinterpret_cast<const float4*>(qkv + row_base + d_model + head_off);
        *reinterpret_cast<float4*>(s_v + dst_off) =
            *reinterpret_cast<const float4*>(qkv + row_base + 2 * d_model + head_off);
    }
    __syncthreads();

    const int q_base = warp * 16;
    float* s_scores_w = s_scores + warp * (16 * kBoardSquares);

    // Step 1: S[q_base..q_base+16, 0..64] = Q[q_base..q_base+16, :] @ K^T[:, 0..64].
    for (int k_base = 0; k_base < kBoardSquares; k_base += 16) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        for (int dt = 0; dt < d_head; dt += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, s_q + q_base * ld_d + dt, ld_d);
            wmma::load_matrix_sync(b_frag, s_k + k_base * ld_d + dt, ld_d);
            wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
        wmma::store_matrix_sync(s_scores_w + k_base, acc, kBoardSquares, wmma::mem_row_major);
    }
    // Wait until all warps finish reading s_q and s_k before aliasing s_q as s_p.
    __syncthreads();

    // Step 2: Scale + Smolgen bias + row-wise softmax into FP16 P[64, kLdP] inside s_q.
    const float scale = rsqrtf(static_cast<float>(d_head));
    const __half* bias_bh =
        smolgen_bias + (static_cast<size_t>(b) * n_heads + head) * (kBoardSquares * kBoardSquares);
    __half* s_p_w = s_q + q_base * kLdP;
    const int k0 = lane;
    const int k1 = lane + 32;

    for (int r = 0; r < 16; ++r) {
        const int q = q_base + r;
        const float s0 =
            s_scores_w[r * kBoardSquares + k0] * scale + __half2float(bias_bh[q * kBoardSquares + k0]);
        const float s1 =
            s_scores_w[r * kBoardSquares + k1] * scale + __half2float(bias_bh[q * kBoardSquares + k1]);
        const float row_max = warp_reduce_max(fmaxf(s0, s1));
        const float p0 = __expf(s0 - row_max);
        const float p1 = __expf(s1 - row_max);
        const float inv_sum = 1.0f / warp_reduce_sum(p0 + p1);
        s_p_w[r * kLdP + k0] = __float2half(p0 * inv_sum);
        s_p_w[r * kLdP + k1] = __float2half(p1 * inv_sum);
    }
    __syncwarp();

    // Step 3: O[q_base..q_base+16, 0..d_head] = P[q_base..q_base+16, 0..64] @ V[0..64, 0..d_head].
    for (int dt = 0; dt < d_head; dt += 16) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        for (int kt = 0; kt < kBoardSquares; kt += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> v_frag;
            wmma::load_matrix_sync(p_frag, s_p_w + kt, kLdP);
            wmma::load_matrix_sync(v_frag, s_v + kt * ld_d + dt, ld_d);
            wmma::mma_sync(acc, p_frag, v_frag, acc);
        }
        wmma::store_matrix_sync(s_scores_w + dt, acc, d_head, wmma::mem_row_major);
    }
    __syncwarp();

    const int half2_per_row = d_head >> 1;
    const int total_h2 = 16 * half2_per_row;
    float local_max = 0.0f;
#if FINN_HAS_CUDA_FP8
    const bool direct_fp8 = (out_fp8 != nullptr && d_act_scale != nullptr);
    const float fp8_scale = direct_fp8 ? (*d_act_scale) : 1.0f;
    const float inv_fp8_scale = direct_fp8 ? (1.0f / fp8_scale) : 1.0f;
    const float hi_thresh = fp8_scale * 320.0f;
#else
    (void)out_fp8;
    (void)d_act_scale;
#endif
    for (int idx = lane; idx < total_h2; idx += 32) {
        const int r = idx / half2_per_row;
        const int d2 = idx - r * half2_per_row;
        const int s_off = r * d_head + (d2 << 1);
        const float v0 = s_scores_w[s_off];
        const float v1 = s_scores_w[s_off + 1];
        local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
        const size_t elem_off =
            (static_cast<size_t>(b) * kBoardSquares + q_base + r) * d_model
            + head * d_head
            + (d2 << 1);
#if FINN_HAS_CUDA_FP8
        if (direct_fp8) {
            const float2 vf = make_float2(
                fminf(fmaxf(v0 * inv_fp8_scale, -448.0f), 448.0f),
                fminf(fmaxf(v1 * inv_fp8_scale, -448.0f), 448.0f)
            );
            *reinterpret_cast<uint16_t*>(out_fp8 + elem_off) = static_cast<uint16_t>(
                __nv_cvt_float2_to_fp8x2(vf, __NV_SATFINITE, __NV_E4M3)
            );
        } else {
            *reinterpret_cast<__half2*>(out + elem_off) = __floats2half2_rn(v0, v1);
        }
#else
        *reinterpret_cast<__half2*>(out + elem_off) = __floats2half2_rn(v0, v1);
#endif
    }
#if FINN_HAS_CUDA_FP8
    if (direct_fp8) {
        if (__any_sync(0xffffffffu, local_max > hi_thresh)) {
            const float wmax = warp_reduce_max(local_max);
            if (lane == 0 && wmax > hi_thresh) {
                const float new_scale = fmaxf((wmax * 1.5f) / 448.0f, 1e-5f);
                atomicMax(reinterpret_cast<unsigned int*>(d_act_scale), __float_as_uint(new_scale));
            }
        }
        return;
    }
#endif
    if (d_amax_out != nullptr) {
        local_max = warp_reduce_max(local_max);
        if (lane == 0) {
            s_out_max[warp] = local_max;
        }
        __syncthreads();
        if (tid == 0) {
            const float bmax = fmaxf(fmaxf(s_out_max[0], s_out_max[1]), fmaxf(s_out_max[2], s_out_max[3]));
            if (bmax > 0.0f) {
                atomicMax(reinterpret_cast<unsigned int*>(d_amax_out), __float_as_uint(bmax));
            }
        }
    }
    if (d_amax_zero != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
        *d_amax_zero = 0.0f;
    }
#else
    (void)qkv;
    (void)smolgen_bias;
    (void)out;
    (void)n_heads;
    (void)d_head;
    (void)d_amax_out;
    (void)d_amax_zero;
    (void)out_fp8;
    (void)d_act_scale;
#endif
}

}  // namespace

cublasStatus_t finn_launch_smolgen_bias(
    cublasHandle_t cublas,
    const __half* hidden,
    const __half* w_compress,
    const __half* w_fc1,
    const __half* w_fc2,
    const __half* w_gen,
    __half* d_smol_comp,
    __half* d_smol_mid,
    __half* d_smol_gen,
    __half* out_bias,
    int batch,
    int d_model,
    int n_heads,
    int smolgen_hidden,
    int smolgen_gen_sz,
    bool use_fp16_acc,
    cudaStream_t stream,
    const FinnGpuArena* fp8_arena,
    const FinnLayerWeights* fp8_layer,
    const FinnDeviceWeights* fp8_dev,
    int bucket_idx
) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const __half alpha_h = __float2half(1.0f);
    const __half beta_h = __float2half(0.0f);
    const void* alpha_ptr = use_fp16_acc ? static_cast<const void*>(&alpha_h) : static_cast<const void*>(&alpha);
    const void* beta_ptr = use_fp16_acc ? static_cast<const void*>(&beta_h) : static_cast<const void*>(&beta);
#if (defined(CUDART_VERSION) && (CUDART_VERSION >= 11000)) || \
    (defined(CUDA_VERSION) && (CUDA_VERSION >= 11000))
    const cublasComputeType_t fp32_tc_compute = CUBLAS_COMPUTE_32F_FAST_16F;
#else
    const cublasComputeType_t fp32_tc_compute = CUBLAS_COMPUTE_32F;
#endif
    const cublasComputeType_t gemm_compute =
        use_fp16_acc ? CUBLAS_COMPUTE_16F : fp32_tc_compute;
    const int tokens = batch * kBoardSquares;
    const int comp_len = kBoardSquares * kSmolCompressDim;
    const int head_gen = n_heads * smolgen_gen_sz;
    const int pair_len = kBoardSquares * kBoardSquares;

#if FINN_HAS_CUDA_FP8
    const FinnFp8SmolPlans* smol_fp8 =
        (fp8_arena && fp8_arena->use_fp8_smolgen && fp8_arena->aux_lt_handle &&
         fp8_arena->fp8_smol_buckets && fp8_arena->d_smol_fp8_act && fp8_arena->d_smol_amax &&
         fp8_arena->d_smol_act_scale && fp8_layer && fp8_dev &&
         bucket_idx >= 0 && bucket_idx < FINN_NUM_BUCKETS)
            ? &fp8_arena->fp8_smol_buckets[bucket_idx]
            : nullptr;
#else
    (void)fp8_arena;
    (void)fp8_layer;
    (void)fp8_dev;
    (void)bucket_idx;
#endif

    // 1. Row-major: d_smol_comp[B*64, 32] = hidden[B*64, d_model] @ w_compress[d_model, 32]
    //    Col-major: C^T[32, B*64] = B^T[32, d_model] @ A^T[d_model, B*64]
    cublasStatus_t st = cublasGemmEx(
        cublas,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        kSmolCompressDim,
        tokens,
        d_model,
        alpha_ptr,
        w_compress,
        CUDA_R_16F,
        kSmolCompressDim,
        hidden,
        CUDA_R_16F,
        d_model,
        beta_ptr,
        d_smol_comp,
        CUDA_R_16F,
        kSmolCompressDim,
        gemm_compute,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        return st;
    }

    // 2. Row-major: d_smol_mid[B, sh] = d_smol_comp[B, 2048] @ w_fc1[sh, 2048]^T
    //    Col-major: C^T[sh, B] = (B_cm)^T[sh, 2048] @ A^T[2048, B]
#if FINN_HAS_CUDA_FP8
    if (smol_fp8 && smol_fp8->fc1.valid && fp8_layer->smol_fc1_w_fp8 && fp8_layer->smol_fc1_desc) {
        finn_quantize_fp16_to_fp8_e4m3(
            d_smol_comp,
            fp8_arena->d_smol_fp8_act,
            fp8_arena->d_smol_amax,
            fp8_arena->d_smol_act_scale,
            batch * comp_len,
            stream
        );
        st = cublasLtMatmul(
            fp8_arena->aux_lt_handle,
            fp8_layer->smol_fc1_desc,
            &alpha,
            fp8_layer->smol_fc1_w_fp8,
            smol_fp8->fc1.a_desc,
            fp8_arena->d_smol_fp8_act,
            smol_fp8->fc1.b_desc,
            &beta,
            d_smol_mid,
            smol_fp8->fc1.c_desc,
            d_smol_mid,
            smol_fp8->fc1.d_desc,
            &smol_fp8->fc1.algo,
            fp8_arena->d_aux_lt_ws,
            fp8_arena->aux_lt_ws_bytes,
            stream
        );
    } else
#endif
    {
        st = cublasGemmEx(
            cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            smolgen_hidden,
            batch,
            comp_len,
            alpha_ptr,
            w_fc1,
            CUDA_R_16F,
            comp_len,
            d_smol_comp,
            CUDA_R_16F,
            comp_len,
            beta_ptr,
            d_smol_mid,
            CUDA_R_16F,
            smolgen_hidden,
            gemm_compute,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        return st;
    }

    const bool ln_fast_vec4 = ((smolgen_hidden & 7) == 0)
        && (smolgen_hidden <= 1024)
        && ((reinterpret_cast<size_t>(d_smol_mid) & 15u) == 0);
    const int ln_threads = ln_fast_vec4 ? 128 : 256;
    finn_smol_ln_silu_kernel<<<batch, ln_threads, 0, stream>>>(d_smol_mid, smolgen_hidden);

    // 3. Row-major: d_smol_gen[B, H*sg] = d_smol_mid[B, sh] @ w_fc2[H*sg, sh]^T
    //    Col-major: C^T[H*sg, B] = (B_cm)^T[H*sg, sh] @ A^T[sh, B]
#if FINN_HAS_CUDA_FP8
    if (smol_fp8 && smol_fp8->fc2.valid && fp8_layer->smol_fc2_w_fp8 && fp8_layer->smol_fc2_desc) {
        finn_quantize_fp16_to_fp8_e4m3(
            d_smol_mid,
            fp8_arena->d_smol_fp8_act,
            fp8_arena->d_smol_amax,
            fp8_arena->d_smol_act_scale,
            batch * smolgen_hidden,
            stream
        );
        st = cublasLtMatmul(
            fp8_arena->aux_lt_handle,
            fp8_layer->smol_fc2_desc,
            &alpha,
            fp8_layer->smol_fc2_w_fp8,
            smol_fp8->fc2.a_desc,
            fp8_arena->d_smol_fp8_act,
            smol_fp8->fc2.b_desc,
            &beta,
            d_smol_gen,
            smol_fp8->fc2.c_desc,
            d_smol_gen,
            smol_fp8->fc2.d_desc,
            &smol_fp8->fc2.algo,
            fp8_arena->d_aux_lt_ws,
            fp8_arena->aux_lt_ws_bytes,
            stream
        );
    } else
#endif
    {
        st = cublasGemmEx(
            cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            head_gen,
            batch,
            smolgen_hidden,
            alpha_ptr,
            w_fc2,
            CUDA_R_16F,
            smolgen_hidden,
            d_smol_mid,
            CUDA_R_16F,
            smolgen_hidden,
            beta_ptr,
            d_smol_gen,
            CUDA_R_16F,
            head_gen,
            gemm_compute,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        return st;
    }

    const size_t gen_elems = static_cast<size_t>(batch) * static_cast<size_t>(head_gen);
    if (((gen_elems & 7u) == 0) && ((reinterpret_cast<size_t>(d_smol_gen) & 15u) == 0)) {
        const size_t n_vecs = gen_elems >> 3;
        const int silu_blocks = static_cast<int>((n_vecs + 255) / 256);
        finn_silu_f16_vec4_kernel<<<silu_blocks, 256, 0, stream>>>(d_smol_gen, n_vecs);
    } else {
        const int silu_blocks = static_cast<int>((gen_elems + 255) / 256);
        finn_silu_f16_kernel<<<silu_blocks, 256, 0, stream>>>(d_smol_gen, gen_elems);
    }

    // 4. Row-major: out_bias[B*H, 4096] (FP16) = d_smol_gen[B*H, sg] @ w_gen[sg, 4096]
    //    Col-major: C^T[4096, B*H] = B^T[4096, sg] @ A^T[sg, B*H]
#if FINN_HAS_CUDA_FP8
    if (smol_fp8 && smol_fp8->gen.valid && fp8_dev->smol_gen_w_fp8 && fp8_dev->smol_gen_desc) {
        finn_quantize_fp16_to_fp8_e4m3(
            d_smol_gen,
            fp8_arena->d_smol_fp8_act,
            fp8_arena->d_smol_amax,
            fp8_arena->d_smol_act_scale,
            batch * head_gen,
            stream
        );
        return cublasLtMatmul(
            fp8_arena->aux_lt_handle,
            fp8_dev->smol_gen_desc,
            &alpha,
            fp8_dev->smol_gen_w_fp8,
            smol_fp8->gen.a_desc,
            fp8_arena->d_smol_fp8_act,
            smol_fp8->gen.b_desc,
            &beta,
            out_bias,
            smol_fp8->gen.c_desc,
            out_bias,
            smol_fp8->gen.d_desc,
            &smol_fp8->gen.algo,
            fp8_arena->d_aux_lt_ws,
            fp8_arena->aux_lt_ws_bytes,
            stream
        );
    }
#endif
    return cublasGemmEx(
        cublas,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        pair_len,
        batch * n_heads,
        smolgen_gen_sz,
        alpha_ptr,
        w_gen,
        CUDA_R_16F,
        pair_len,
        d_smol_gen,
        CUDA_R_16F,
        smolgen_gen_sz,
        beta_ptr,
        out_bias,
        CUDA_R_16F,
        pair_len,
        gemm_compute,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

void finn_launch_mha_64x64(
    const __half* qkv,
    const __half* smolgen_bias,
    __half* out,
    int batch,
    int n_heads,
    int d_head,
    cudaStream_t stream,
    float* d_amax_out,
    float* d_amax_zero,
    uint8_t* out_fp8,
    float* d_act_scale
) {
    dim3 grid(n_heads, batch);
    dim3 block(32, 4);
    if ((d_head % 16) == 0 && d_head >= 16 && d_head <= 64) {
        const int ld_d = d_head + 8;
        constexpr int kLdP = kBoardSquares + 8;
        const size_t qk_halfs = static_cast<size_t>(2 * kBoardSquares * ld_d);
        const size_t p_halfs = static_cast<size_t>(kBoardSquares * kLdP);
        const size_t qk_or_p_halfs = qk_halfs > p_halfs ? qk_halfs : p_halfs;
        const size_t smem_bytes =
            static_cast<size_t>(4 * 16 * kBoardSquares) * sizeof(float)
            + (static_cast<size_t>(kBoardSquares * ld_d) + qk_or_p_halfs) * sizeof(__half);
        finn_mha_64x64_wmma_kernel<<<grid, block, smem_bytes, stream>>>(
            qkv,
            smolgen_bias,
            out,
            n_heads,
            d_head,
            d_amax_out,
            d_amax_zero,
            out_fp8,
            d_act_scale
        );
        return;
    }
    const size_t smem_bytes = static_cast<size_t>(2 * kBoardSquares * d_head) * sizeof(__half);
    finn_mha_64x64_kernel<<<grid, block, smem_bytes, stream>>>(
        qkv,
        smolgen_bias,
        out,
        n_heads,
        d_head,
        d_amax_out,
        d_amax_zero,
        out_fp8,
        d_act_scale
    );
}

extern "C" int finn_cuda_test_smolgen_mha(
    const float* q,
    const float* k,
    const float* v,
    const float* hidden,
    const float* w_compress,
    const float* w_fc1,
    const float* w_fc2,
    const float* w_gen,
    float* out,
    int batch,
    int d_model,
    int n_heads,
    int smolgen_hidden,
    int smolgen_gen_sz
) {
    if (!q || !k || !v || !hidden || !w_compress || !w_fc1 || !w_fc2 || !w_gen || !out) {
        return -1;
    }
    if (batch <= 0 || d_model <= 0 || n_heads <= 0 || (d_model % n_heads) != 0) {
        return -2;
    }
    if (smolgen_hidden <= 0 || smolgen_hidden > kMaxSmolHidden ||
        smolgen_gen_sz <= 0 || smolgen_gen_sz > kMaxSmolGen) {
        return -3;
    }

    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }

    const size_t tokens = static_cast<size_t>(batch) * kBoardSquares;
    const size_t hidden_elems = tokens * static_cast<size_t>(d_model);
    const size_t qkv_elems = hidden_elems * 3;
    const size_t comp_elems = static_cast<size_t>(d_model) * kSmolCompressDim;
    const size_t fc1_elems =
        static_cast<size_t>(smolgen_hidden) * kBoardSquares * kSmolCompressDim;
    const size_t fc2_elems =
        static_cast<size_t>(n_heads) * smolgen_gen_sz * smolgen_hidden;
    const size_t gen_elems =
        static_cast<size_t>(smolgen_gen_sz) * kBoardSquares * kBoardSquares;
    const size_t bias_elems =
        static_cast<size_t>(batch) * n_heads * kBoardSquares * kBoardSquares;
    const size_t smol_comp_elems = tokens * kSmolCompressDim;
    const size_t smol_mid_elems = static_cast<size_t>(batch) * smolgen_hidden;
    const size_t smol_gen_elems = static_cast<size_t>(batch) * n_heads * smolgen_gen_sz;

    std::vector<__half> h_qkv(qkv_elems);
    std::vector<__half> h_hidden(hidden_elems);
    std::vector<__half> h_w_compress(comp_elems);
    std::vector<__half> h_w_fc1(fc1_elems);
    std::vector<__half> h_w_fc2(fc2_elems);
    std::vector<__half> h_w_gen(gen_elems);
    std::vector<__half> h_out(hidden_elems);

    for (size_t t = 0; t < tokens; ++t) {
        const size_t src_base = t * static_cast<size_t>(d_model);
        const size_t dst_base = t * 3 * static_cast<size_t>(d_model);
        for (int d = 0; d < d_model; ++d) {
            const size_t idx = src_base + static_cast<size_t>(d);
            h_hidden[idx] = __float2half(hidden[idx]);
            h_qkv[dst_base + static_cast<size_t>(d)] = __float2half(q[idx]);
            h_qkv[dst_base + static_cast<size_t>(d_model) + static_cast<size_t>(d)] =
                __float2half(k[idx]);
            h_qkv[dst_base + 2 * static_cast<size_t>(d_model) + static_cast<size_t>(d)] =
                __float2half(v[idx]);
        }
    }
    for (size_t i = 0; i < comp_elems; ++i) h_w_compress[i] = __float2half(w_compress[i]);
    for (size_t i = 0; i < fc1_elems; ++i) h_w_fc1[i] = __float2half(w_fc1[i]);
    for (size_t i = 0; i < fc2_elems; ++i) h_w_fc2[i] = __float2half(w_fc2[i]);
    for (size_t i = 0; i < gen_elems; ++i) h_w_gen[i] = __float2half(w_gen[i]);

    __half* d_hidden = nullptr;
    __half* d_qkv = nullptr;
    __half* d_w_compress = nullptr;
    __half* d_w_fc1 = nullptr;
    __half* d_w_fc2 = nullptr;
    __half* d_w_gen = nullptr;
    __half* d_smol_comp = nullptr;
    __half* d_smol_mid = nullptr;
    __half* d_smol_gen = nullptr;
    __half* d_bias = nullptr;
    __half* d_out = nullptr;
    cublasHandle_t cublas = nullptr;

    if (err == cudaSuccess) err = cudaMalloc(&d_hidden, hidden_elems * sizeof(__half));
    if (err == cudaSuccess) err = cudaMalloc(&d_qkv, qkv_elems * sizeof(__half));
    if (err == cudaSuccess) err = cudaMalloc(&d_w_compress, comp_elems * sizeof(__half));
    if (err == cudaSuccess) err = cudaMalloc(&d_w_fc1, fc1_elems * sizeof(__half));
    if (err == cudaSuccess) err = cudaMalloc(&d_w_fc2, fc2_elems * sizeof(__half));
    if (err == cudaSuccess) err = cudaMalloc(&d_w_gen, gen_elems * sizeof(__half));
    if (err == cudaSuccess) err = cudaMalloc(&d_smol_comp, smol_comp_elems * sizeof(__half));
    if (err == cudaSuccess) err = cudaMalloc(&d_smol_mid, smol_mid_elems * sizeof(__half));
    if (err == cudaSuccess) err = cudaMalloc(&d_smol_gen, smol_gen_elems * sizeof(__half));
    if (err == cudaSuccess) err = cudaMalloc(&d_bias, bias_elems * sizeof(__half));
    if (err == cudaSuccess) err = cudaMalloc(&d_out, hidden_elems * sizeof(__half));

    if (err == cudaSuccess) {
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH) != CUBLAS_STATUS_SUCCESS) {
            err = cudaErrorUnknown;
        }
    }

    if (err == cudaSuccess) {
        err = cudaMemcpy(d_hidden, h_hidden.data(), hidden_elems * sizeof(__half), cudaMemcpyHostToDevice);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpy(d_qkv, h_qkv.data(), qkv_elems * sizeof(__half), cudaMemcpyHostToDevice);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpy(d_w_compress, h_w_compress.data(), comp_elems * sizeof(__half), cudaMemcpyHostToDevice);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpy(d_w_fc1, h_w_fc1.data(), fc1_elems * sizeof(__half), cudaMemcpyHostToDevice);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpy(d_w_fc2, h_w_fc2.data(), fc2_elems * sizeof(__half), cudaMemcpyHostToDevice);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpy(d_w_gen, h_w_gen.data(), gen_elems * sizeof(__half), cudaMemcpyHostToDevice);
    }

    if (err == cudaSuccess) {
        const cublasStatus_t st = finn_launch_smolgen_bias(
            cublas,
            d_hidden,
            d_w_compress,
            d_w_fc1,
            d_w_fc2,
            d_w_gen,
            d_smol_comp,
            d_smol_mid,
            d_smol_gen,
            d_bias,
            batch,
            d_model,
            n_heads,
            smolgen_hidden,
            smolgen_gen_sz,
            false,
            nullptr
        );
        err = st == CUBLAS_STATUS_SUCCESS ? cudaGetLastError() : cudaErrorUnknown;
    }
    if (err == cudaSuccess) {
        finn_launch_mha_64x64(
            d_qkv,
            d_bias,
            d_out,
            batch,
            n_heads,
            d_model / n_heads,
            nullptr
        );
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(nullptr);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpy(h_out.data(), d_out, hidden_elems * sizeof(__half), cudaMemcpyDeviceToHost);
    }
    if (err == cudaSuccess) {
        for (size_t i = 0; i < hidden_elems; ++i) {
            out[i] = __half2float(h_out[i]);
        }
    }

    if (cublas) cublasDestroy(cublas);
    cudaFree(d_hidden);
    cudaFree(d_qkv);
    cudaFree(d_w_compress);
    cudaFree(d_w_fc1);
    cudaFree(d_w_fc2);
    cudaFree(d_w_gen);
    cudaFree(d_smol_comp);
    cudaFree(d_smol_mid);
    cudaFree(d_smol_gen);
    cudaFree(d_bias);
    cudaFree(d_out);

    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

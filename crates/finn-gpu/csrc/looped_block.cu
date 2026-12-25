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

__device__ __forceinline__ void warp_argmax(float& val, uint16_t& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, val, offset);
        const unsigned int oi = __shfl_xor_sync(0xffffffffu, static_cast<unsigned int>(idx), offset);
        const uint16_t oidx = static_cast<uint16_t>(oi);
        if (ov > val || (ov == val && oidx < idx)) {
            val = ov;
            idx = oidx;
        }
    }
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

    __shared__ uint8_t s_raw[kInputPlanes];
    __shared__ uint8_t s_nz_p[kInputPlanes];
    __shared__ float s_nz_v[kInputPlanes];
    __shared__ int s_nz_n;

    if (threadIdx.x < kInputPlanes) {
        s_raw[threadIdx.x] = p_b[threadIdx.x * kBoardSquares + sq];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int p = 0; p < kInputPlanes; ++p) {
            if (s_raw[p] != 0) {
                s_nz_p[n] = static_cast<uint8_t>(p);
                s_nz_v[n] = static_cast<float>(s_raw[p]);
                ++n;
            }
        }
        s_nz_n = n;
    }
    __syncthreads();

    const int nz_n = s_nz_n;
    const __half* pos_row = pos_embed + static_cast<size_t>(sq) * d_model;
    const bool vec4_ok = ((d_model & 7) == 0)
        && (((reinterpret_cast<uintptr_t>(dst)
              | reinterpret_cast<uintptr_t>(pos_row)
              | reinterpret_cast<uintptr_t>(w_embed)) & 15u) == 0);
    if (vec4_ok) {
        const int vec_n = d_model >> 3;
        const float4* pos_v4 = reinterpret_cast<const float4*>(pos_row);
        float4* dst_v4 = reinterpret_cast<float4*>(dst);
        for (int v = threadIdx.x; v < vec_n; v += blockDim.x) {
            const float4 p4 = pos_v4[v];
            const __half2* ph = reinterpret_cast<const __half2*>(&p4);
            const float2 pf0 = __half22float2(ph[0]);
            const float2 pf1 = __half22float2(ph[1]);
            const float2 pf2 = __half22float2(ph[2]);
            const float2 pf3 = __half22float2(ph[3]);
            float a0 = pf0.x, a1 = pf0.y;
            float a2 = pf1.x, a3 = pf1.y;
            float a4 = pf2.x, a5 = pf2.y;
            float a6 = pf3.x, a7 = pf3.y;
            for (int i = 0; i < nz_n; ++i) {
                const float val = s_nz_v[i];
                const float4* w_v4 = reinterpret_cast<const float4*>(
                    w_embed + static_cast<size_t>(static_cast<int>(s_nz_p[i])) * d_model
                );
                const float4 w4 = w_v4[v];
                const __half2* wh = reinterpret_cast<const __half2*>(&w4);
                const float2 wf0 = __half22float2(wh[0]);
                const float2 wf1 = __half22float2(wh[1]);
                const float2 wf2 = __half22float2(wh[2]);
                const float2 wf3 = __half22float2(wh[3]);
                a0 = fmaf(val, wf0.x, a0);
                a1 = fmaf(val, wf0.y, a1);
                a2 = fmaf(val, wf1.x, a2);
                a3 = fmaf(val, wf1.y, a3);
                a4 = fmaf(val, wf2.x, a4);
                a5 = fmaf(val, wf2.y, a5);
                a6 = fmaf(val, wf3.x, a6);
                a7 = fmaf(val, wf3.y, a7);
            }
            float4 out4;
            __half2* oh = reinterpret_cast<__half2*>(&out4);
            oh[0] = __floats2half2_rn(a0, a1);
            oh[1] = __floats2half2_rn(a2, a3);
            oh[2] = __floats2half2_rn(a4, a5);
            oh[3] = __floats2half2_rn(a6, a7);
            dst_v4[v] = out4;
        }
    } else {
        for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
            float acc = __half2float(pos_row[d]);
            for (int i = 0; i < nz_n; ++i) {
                acc = fmaf(
                    s_nz_v[i],
                    __half2float(w_embed[static_cast<size_t>(static_cast<int>(s_nz_p[i])) * d_model + d]),
                    acc
                );
            }
            dst[d] = __float2half(acc);
        }
    }
}

__global__ void finn_add_loop_step_embed_kernel(
    __half* __restrict__ hidden,
    const __half* __restrict__ step_embed,
    int d_model
) {
    const int token = blockIdx.x;
    __half* row = hidden + static_cast<size_t>(token) * d_model;
    const bool vec4_ok = ((d_model & 7) == 0)
        && (((reinterpret_cast<uintptr_t>(row) | reinterpret_cast<uintptr_t>(step_embed)) & 15u) == 0);
    if (vec4_ok) {
        const int vec_n = d_model >> 3;
        float4* row_v4 = reinterpret_cast<float4*>(row);
        const float4* step_v4 = reinterpret_cast<const float4*>(step_embed);
        for (int v = threadIdx.x; v < vec_n; v += blockDim.x) {
            const float4 r4 = row_v4[v];
            const float4 s4 = step_v4[v];
            const __half2* rh = reinterpret_cast<const __half2*>(&r4);
            const __half2* sh = reinterpret_cast<const __half2*>(&s4);
            const float2 rf0 = __half22float2(rh[0]), sf0 = __half22float2(sh[0]);
            const float2 rf1 = __half22float2(rh[1]), sf1 = __half22float2(sh[1]);
            const float2 rf2 = __half22float2(rh[2]), sf2 = __half22float2(sh[2]);
            const float2 rf3 = __half22float2(rh[3]), sf3 = __half22float2(sh[3]);
            float4 out4;
            __half2* oh = reinterpret_cast<__half2*>(&out4);
            oh[0] = __floats2half2_rn(rf0.x + sf0.x, rf0.y + sf0.y);
            oh[1] = __floats2half2_rn(rf1.x + sf1.x, rf1.y + sf1.y);
            oh[2] = __floats2half2_rn(rf2.x + sf2.x, rf2.y + sf2.y);
            oh[3] = __floats2half2_rn(rf3.x + sf3.x, rf3.y + sf3.y);
            row_v4[v] = out4;
        }
    } else {
        for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
            row[d] = __float2half(__half2float(row[d]) + __half2float(step_embed[d]));
        }
    }
}

__global__ void finn_rmsnorm_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ gamma,
    __half* __restrict__ out,
    int d_model,
    float* __restrict__ d_amax_out,
    float* __restrict__ d_amax_zero,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ d_act_scale
) {
    const int token = blockIdx.x;
    const __half* row = x + static_cast<size_t>(token) * d_model;
    __half* dst = (out != nullptr) ? (out + static_cast<size_t>(token) * d_model) : nullptr;
    uint8_t* dst_fp8 = (out_fp8 != nullptr) ? (out_fp8 + static_cast<size_t>(token) * d_model) : nullptr;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    float local_amax = 0.0f;

#if FINN_HAS_CUDA_FP8
    const bool direct_fp8 = (dst_fp8 != nullptr && d_act_scale != nullptr);
    const float fp8_scale = direct_fp8 ? (*d_act_scale) : 1.0f;
    const float inv_fp8_scale = direct_fp8 ? (1.0f / fp8_scale) : 1.0f;
    const float hi_thresh = fp8_scale * 320.0f;
#else
    const bool direct_fp8 = false;
    (void)dst_fp8;
    (void)d_act_scale;
#endif

    const bool dst_aligned16 = (dst == nullptr) || ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0);
    const bool fp8_aligned8 = (dst_fp8 == nullptr) || ((reinterpret_cast<uintptr_t>(dst_fp8) & 7u) == 0);
    const bool fast_f4 =
        ((d_model & 7) == 0)
        && (d_model <= 1024)
        && (blockDim.x == 128)
        && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0)
        && dst_aligned16
        && fp8_aligned8;
    if (fast_f4) {
        const int vec_n = d_model >> 3;
        float v[8];
        float local = 0.0f;
        if (tid < vec_n) {
            const float4 raw = reinterpret_cast<const float4*>(row)[tid];
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fv = __half22float2(h2[k]);
                v[2 * k] = fv.x;
                v[2 * k + 1] = fv.y;
                local += fv.x * fv.x + fv.y * fv.y;
            }
        }
        local = warp_sum(local);
        __shared__ float s_warp4[4];
        if (lane == 0) {
            s_warp4[warp] = local;
        }
        __syncthreads();
        __shared__ float s_inv_rms4;
        if (tid == 0) {
            const float total = s_warp4[0] + s_warp4[1] + s_warp4[2] + s_warp4[3];
            s_inv_rms4 = rsqrtf(total / static_cast<float>(d_model) + 1e-5f);
        }
        __syncthreads();
        const float inv_rms = s_inv_rms4;
        if (tid < vec_n) {
            float o[8];
            if ((reinterpret_cast<uintptr_t>(gamma) & 15u) == 0) {
                const float4 graw = reinterpret_cast<const float4*>(gamma)[tid];
                const __half2* gh2 = reinterpret_cast<const __half2*>(&graw);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 gv = __half22float2(gh2[k]);
                    const float o0 = v[2 * k] * inv_rms * gv.x;
                    const float o1 = v[2 * k + 1] * inv_rms * gv.y;
                    o[2 * k] = o0;
                    o[2 * k + 1] = o1;
                    local_amax = fmaxf(local_amax, fmaxf(fabsf(o0), fabsf(o1)));
                }
            } else {
                const int base = tid << 3;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float g0 = __half2float(gamma[base + 2 * k]);
                    const float g1 = __half2float(gamma[base + 2 * k + 1]);
                    const float o0 = v[2 * k] * inv_rms * g0;
                    const float o1 = v[2 * k + 1] * inv_rms * g1;
                    o[2 * k] = o0;
                    o[2 * k + 1] = o1;
                    local_amax = fmaxf(local_amax, fmaxf(fabsf(o0), fabsf(o1)));
                }
            }
            if (dst != nullptr) {
                float4 out_raw;
                __half2* oh2 = reinterpret_cast<__half2*>(&out_raw);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    oh2[k] = __floats2half2_rn(o[2 * k], o[2 * k + 1]);
                }
                reinterpret_cast<float4*>(dst)[tid] = out_raw;
            }
#if FINN_HAS_CUDA_FP8
            if (direct_fp8) {
                uint16_t packed[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 vf = make_float2(
                        fminf(fmaxf(o[2 * k] * inv_fp8_scale, -448.0f), 448.0f),
                        fminf(fmaxf(o[2 * k + 1] * inv_fp8_scale, -448.0f), 448.0f)
                    );
                    packed[k] = static_cast<uint16_t>(
                        __nv_cvt_float2_to_fp8x2(vf, __NV_SATFINITE, __NV_E4M3)
                    );
                }
                uint2 out2;
                out2.x = static_cast<uint32_t>(packed[0]) | (static_cast<uint32_t>(packed[1]) << 16);
                out2.y = static_cast<uint32_t>(packed[2]) | (static_cast<uint32_t>(packed[3]) << 16);
                reinterpret_cast<uint2*>(dst_fp8)[tid] = out2;
            }
#endif
        }
    } else {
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
            !direct_fp8 && (dst != nullptr) && row_aligned2 && ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0);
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
                const float o0 = xv.x * inv_rms * gv.x;
                const float o1 = xv.y * inv_rms * gv.y;
                local_amax = fmaxf(local_amax, fmaxf(fabsf(o0), fabsf(o1)));
                dst2[i] = __floats2half2_rn(o0, o1);
            }
        } else if (dst_aligned2) {
            const int half2_n = d_model >> 1;
            const __half2* row2 = reinterpret_cast<const __half2*>(row);
            __half2* dst2 = reinterpret_cast<__half2*>(dst);
            for (int i = tid; i < half2_n; i += blockDim.x) {
                const float2 xv = __half22float2(row2[i]);
                const float g0 = __half2float(gamma[i * 2]);
                const float g1 = __half2float(gamma[i * 2 + 1]);
                const float o0 = xv.x * inv_rms * g0;
                const float o1 = xv.y * inv_rms * g1;
                local_amax = fmaxf(local_amax, fmaxf(fabsf(o0), fabsf(o1)));
                dst2[i] = __floats2half2_rn(o0, o1);
            }
        } else {
            for (int d = tid; d < d_model; d += blockDim.x) {
                const float o = __half2float(row[d]) * inv_rms * __half2float(gamma[d]);
                local_amax = fmaxf(local_amax, fabsf(o));
                if (dst != nullptr) {
                    dst[d] = __float2half(o);
                }
#if FINN_HAS_CUDA_FP8
                if (direct_fp8) {
                    const float qv = fminf(fmaxf(o * inv_fp8_scale, -448.0f), 448.0f);
                    dst_fp8[d] = static_cast<uint8_t>(
                        __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3)
                    );
                }
#endif
            }
        }
    }

#if FINN_HAS_CUDA_FP8
    if (direct_fp8) {
        if (__any_sync(0xffffffffu, local_amax > hi_thresh)) {
            const float wmax = warp_max(local_amax);
            if (lane == 0 && wmax > hi_thresh) {
                const float new_scale = fmaxf((wmax * 1.5f) / 448.0f, 1e-5f);
                atomicMax(reinterpret_cast<unsigned int*>(d_act_scale), __float_as_uint(new_scale));
            }
        }
        return;
    }
#endif

    if (d_amax_out != nullptr) {
        local_amax = warp_max(local_amax);
        __shared__ float s_amax[8];
        if (lane == 0) {
            s_amax[warp] = local_amax;
        }
        __syncthreads();
        if (tid < 32) {
            float bmax = (tid < nwarps) ? s_amax[tid] : 0.0f;
            bmax = warp_max(bmax);
            if (tid == 0 && bmax > 0.0f) {
                atomicMax(reinterpret_cast<unsigned int*>(d_amax_out), __float_as_uint(bmax));
            }
        }
    }
    if (d_amax_zero != nullptr && blockIdx.x == 0 && tid == 0) {
        *d_amax_zero = 0.0f;
    }
}

inline void launch_rmsnorm(
    const __half* x,
    const __half* gamma,
    __half* out,
    int tokens,
    int d_model,
    cudaStream_t stream,
    float* d_amax_out = nullptr,
    float* d_amax_zero = nullptr,
    uint8_t* out_fp8 = nullptr,
    float* d_act_scale = nullptr
) {
    const int threads = ((d_model & 7) == 0 && d_model <= 1024) ? 128 : 256;
    finn_rmsnorm_kernel<<<tokens, threads, 0, stream>>>(
        x, gamma, out, d_model, d_amax_out, d_amax_zero, out_fp8, d_act_scale
    );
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
    bool residual_add,
    bool use_fp16_acc
) {
    if (use_fp16_acc) {
        const __half alpha_h = __float2half(1.0f);
        const __half beta_h = __float2half(residual_add ? 1.0f : 0.0f);
        cublasGemmEx(
            cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            out_dim,
            tokens,
            in_dim,
            &alpha_h,
            w,
            CUDA_R_16F,
            in_dim,
            x,
            CUDA_R_16F,
            in_dim,
            &beta_h,
            out,
            CUDA_R_16F,
            out_dim,
            CUBLAS_COMPUTE_16F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        return;
    }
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

#if FINN_HAS_CUDA_FP8
__global__ void finn_amax_fp16_kernel(
    const __half* __restrict__ src,
    float* __restrict__ d_amax,
    int num_elems
) {
    float local_max = 0.0f;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const bool aligned = (reinterpret_cast<uintptr_t>(src) & 15u) == 0;
    if (aligned) {
        const int vec_n = num_elems >> 3;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        for (int i = tid; i < vec_n; i += stride) {
            const float4 raw = src4[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __half22float2(h2[k]);
                local_max = fmaxf(local_max, fabsf(f.x));
                local_max = fmaxf(local_max, fabsf(f.y));
            }
        }
        const int tail_start = vec_n << 3;
        for (int i = tail_start + tid; i < num_elems; i += stride) {
            local_max = fmaxf(local_max, fabsf(__half2float(src[i])));
        }
    } else {
        for (int i = tid; i < num_elems; i += stride) {
            local_max = fmaxf(local_max, fabsf(__half2float(src[i])));
        }
    }

    local_max = warp_max(local_max);
    __shared__ float s_warp[8];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        s_warp[warp_id] = local_max;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        const int nwarps = blockDim.x >> 5;
        float bmax = (threadIdx.x < nwarps) ? s_warp[threadIdx.x] : 0.0f;
        bmax = warp_max(bmax);
        if (threadIdx.x == 0 && bmax > 0.0f) {
            atomicMax(reinterpret_cast<unsigned int*>(d_amax), __float_as_uint(bmax));
        }
    }
}

__global__ void finn_finalize_fp8_scale_kernel(
    float* __restrict__ d_amax,
    float* __restrict__ d_scale
) {
    const float amax = *d_amax;
    *d_scale = fmaxf(amax / 448.0f, 1e-6f);
    *d_amax = 0.0f;
}

__global__ void finn_cast_fp16_to_fp8_kernel(
    const __half* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    const float* __restrict__ d_scale,
    int num_elems
) {
    const float inv_scale = 1.0f / (*d_scale);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const bool aligned =
        (((reinterpret_cast<uintptr_t>(src) & 15u) == 0)
         && ((reinterpret_cast<uintptr_t>(dst_fp8) & 7u) == 0));
    if (aligned) {
        const int vec_n = num_elems >> 3;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        uint2* dst2 = reinterpret_cast<uint2*>(dst_fp8);
        for (int i = tid; i < vec_n; i += stride) {
            const float4 raw = src4[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            uint16_t packed[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __half22float2(h2[k]);
                const float2 v = make_float2(
                    fminf(fmaxf(f.x * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(f.y * inv_scale, -448.0f), 448.0f)
                );
                packed[k] = static_cast<uint16_t>(
                    __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3)
                );
            }
            uint2 out2;
            out2.x = static_cast<uint32_t>(packed[0]) | (static_cast<uint32_t>(packed[1]) << 16);
            out2.y = static_cast<uint32_t>(packed[2]) | (static_cast<uint32_t>(packed[3]) << 16);
            dst2[i] = out2;
        }
        const int tail_start = vec_n << 3;
        for (int i = tail_start + tid; i < num_elems; i += stride) {
            const float v = fminf(fmaxf(__half2float(src[i]) * inv_scale, -448.0f), 448.0f);
            dst_fp8[i] = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3)
            );
        }
    } else {
        for (int i = tid; i < num_elems; i += stride) {
            const float v = fminf(fmaxf(__half2float(src[i]) * inv_scale, -448.0f), 448.0f);
            dst_fp8[i] = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3)
            );
        }
    }
}

__global__ void finn_cast_fp16_to_fp8_from_amax_kernel(
    const __half* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    const float* __restrict__ d_amax,
    float* __restrict__ d_scale,
    int num_elems
) {
    const float scale = fmaxf((*d_amax) / 448.0f, 1e-6f);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale = scale;
    }
    const float inv_scale = 1.0f / scale;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const bool aligned =
        (((reinterpret_cast<uintptr_t>(src) & 15u) == 0)
         && ((reinterpret_cast<uintptr_t>(dst_fp8) & 7u) == 0));
    if (aligned) {
        const int vec_n = num_elems >> 3;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        uint2* dst2 = reinterpret_cast<uint2*>(dst_fp8);
        for (int i = tid; i < vec_n; i += stride) {
            const float4 raw = src4[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            uint16_t packed[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __half22float2(h2[k]);
                const float2 v = make_float2(
                    fminf(fmaxf(f.x * inv_scale, -448.0f), 448.0f),
                    fminf(fmaxf(f.y * inv_scale, -448.0f), 448.0f)
                );
                packed[k] = static_cast<uint16_t>(
                    __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3)
                );
            }
            uint2 out2;
            out2.x = static_cast<uint32_t>(packed[0]) | (static_cast<uint32_t>(packed[1]) << 16);
            out2.y = static_cast<uint32_t>(packed[2]) | (static_cast<uint32_t>(packed[3]) << 16);
            dst2[i] = out2;
        }
        const int tail_start = vec_n << 3;
        for (int i = tail_start + tid; i < num_elems; i += stride) {
            const float v = fminf(fmaxf(__half2float(src[i]) * inv_scale, -448.0f), 448.0f);
            dst_fp8[i] = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3)
            );
        }
    } else {
        for (int i = tid; i < num_elems; i += stride) {
            const float v = fminf(fmaxf(__half2float(src[i]) * inv_scale, -448.0f), 448.0f);
            dst_fp8[i] = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3)
            );
        }
    }
}
#endif

inline void finn_gemm_fp8_lt(
    const FinnGpuArena& arena,
    const FinnFp8GemmPlan& plan,
    cublasLtMatmulDesc_t layer_desc,
    const __half* x,
    const uint8_t* w_fp8,
    __half* out,
    int tokens,
    int in_dim,
    bool residual_add,
    const float* precomputed_amax,
    cudaStream_t stream
) {
#if FINN_HAS_CUDA_FP8
    if (precomputed_amax != nullptr) {
        const int num_elems = tokens * in_dim;
        if (num_elems > 0) {
            int blocks = (num_elems + 2047) / 2048;
            if (blocks > 1024) blocks = 1024;
            if (blocks < 1) blocks = 1;
            finn_cast_fp16_to_fp8_from_amax_kernel<<<blocks, 256, 0, stream>>>(
                x, arena.d_fp8_act, precomputed_amax, arena.d_act_scale, num_elems
            );
        }
    } else {
        finn_quantize_fp16_to_fp8_e4m3(
            x,
            arena.d_fp8_act,
            arena.d_act_amax,
            arena.d_act_scale,
            tokens * in_dim,
            stream
        );
    }
#else
    finn_quantize_fp16_to_fp8_e4m3(
        x,
        arena.d_fp8_act,
        arena.d_act_amax,
        arena.d_act_scale,
        tokens * in_dim,
        stream
    );
#endif
    const float alpha = 1.0f;
    const float beta = residual_add ? 1.0f : 0.0f;
    cublasLtMatmul(
        arena.lt_handle,
        layer_desc,
        &alpha,
        w_fp8,
        plan.a_desc,
        arena.d_fp8_act,
        plan.b_desc,
        &beta,
        out,
        plan.c_desc,
        out,
        plan.d_desc,
        &plan.algo,
        arena.d_lt_ws,
        arena.lt_ws_bytes,
        stream
    );
}

inline void finn_gemm_fp8_lt_prequant(
    const FinnGpuArena& arena,
    const FinnFp8GemmPlan& plan,
    cublasLtMatmulDesc_t layer_desc,
    const uint8_t* x_fp8,
    const uint8_t* w_fp8,
    __half* out,
    bool residual_add,
    cudaStream_t stream
) {
    const float alpha = 1.0f;
    const float beta = residual_add ? 1.0f : 0.0f;
    cublasLtMatmul(
        arena.lt_handle,
        layer_desc,
        &alpha,
        w_fp8,
        plan.a_desc,
        x_fp8,
        plan.b_desc,
        &beta,
        out,
        plan.c_desc,
        out,
        plan.d_desc,
        &plan.algo,
        arena.d_lt_ws,
        arena.lt_ws_bytes,
        stream
    );
}

#if FINN_HAS_CUDA_FP4
__device__ __forceinline__ uint8_t float_to_e2m1_rn(float x) {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    uint8_t mag;
    if (a <= 0.25f) {
        mag = 0u;
    } else if (a < 0.75f) {
        mag = 1u;
    } else if (a <= 1.25f) {
        mag = 2u;
    } else if (a < 1.75f) {
        mag = 3u;
    } else if (a <= 2.5f) {
        mag = 4u;
    } else if (a < 3.5f) {
        mag = 5u;
    } else if (a <= 5.0f) {
        mag = 6u;
    } else {
        mag = 7u;
    }
    return sign | mag;
}

__device__ __forceinline__ float e2m1_to_float(uint8_t code) {
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[code & 7u];
    return (code & 8u) ? -v : v;
}

__device__ __forceinline__ size_t nvfp4_sf_swizzle_idx(int row, int col_blk, int padded_inner) {
    const size_t num_tile_cols = static_cast<size_t>(padded_inner) >> 2;
    const size_t tile_r = static_cast<size_t>(row) >> 7;
    const size_t tile_c = static_cast<size_t>(col_blk) >> 2;
    const size_t lr = static_cast<size_t>(row) & 127;
    const size_t lc = static_cast<size_t>(col_blk) & 3;
    return ((tile_c + tile_r * num_tile_cols) << 9) + ((lr & 31) << 4) + ((lr >> 5) << 2) + lc;
}

__global__ void finn_quantize_fp16_to_nvfp4_4over6_kernel(
    const __half* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_sf_swizzled,
    float g_w,
    int rows,
    int cols
) {
    const int num_col_blks = cols >> 4;
    const size_t total_blks = static_cast<size_t>(rows) * static_cast<size_t>(num_col_blks);
    const int padded_inner = ((num_col_blks + 3) >> 2) << 2;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool aligned4 = (reinterpret_cast<uintptr_t>(src) & 15u) == 0;

    for (size_t blk_idx = tid; blk_idx < total_blks; blk_idx += stride) {
        const int row = static_cast<int>(blk_idx / static_cast<size_t>(num_col_blks));
        const int col_blk = static_cast<int>(blk_idx % static_cast<size_t>(num_col_blks));

        float vals[16];
        float bmax = 0.0f;
        if (aligned4) {
            const float4* src4 = reinterpret_cast<const float4*>(src);
            const float4 r0 = src4[blk_idx * 2];
            const float4 r1 = src4[blk_idx * 2 + 1];
            const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
            const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f0 = __half22float2(h0[k]);
                const float2 f1 = __half22float2(h1[k]);
                vals[2 * k] = f0.x;
                vals[2 * k + 1] = f0.y;
                vals[8 + 2 * k] = f1.x;
                vals[8 + 2 * k + 1] = f1.y;
                bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            }
        } else {
            const __half* base = src + blk_idx * 16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float v = __half2float(base[k]);
                vals[k] = v;
                bmax = fmaxf(bmax, fabsf(v));
            }
        }

        uint2* dst2 = reinterpret_cast<uint2*>(dst_fp4);
        const size_t sf_idx = nvfp4_sf_swizzle_idx(row, col_blk, padded_inner);
        if (bmax == 0.0f) {
            dst2[blk_idx] = make_uint2(0u, 0u);
            dst_sf_swizzled[sf_idx] = 0u;
            continue;
        }

        uint8_t best_sf = 0u;
        uint8_t best_codes[16]{};
        float best_err = 1e30f;

        #pragma unroll
        for (int cand = 0; cand < 2; ++cand) {
            const float m_peak = (cand == 0) ? 6.0f : 4.0f;
            const float raw_s = fminf(fmaxf((bmax / m_peak) / g_w, 0.0f), 448.0f);
            const uint8_t sf_b = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(raw_s, __NV_SATFINITE, __NV_E4M3)
            );
            const float q_sc =
                __half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(sf_b, __NV_E4M3).x)) * g_w;
            if (q_sc <= 1e-12f) {
                continue;
            }
            const float inv_q = 1.0f / q_sc;
            uint8_t codes[16];
            float err = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const uint8_t code = float_to_e2m1_rn(vals[k] * inv_q);
                codes[k] = code;
                const float diff = vals[k] - e2m1_to_float(code) * q_sc;
                err = fmaf(diff, diff, err);
            }
            if (err < best_err) {
                best_err = err;
                best_sf = sf_b;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    best_codes[k] = codes[k];
                }
            }
        }

        uint2 packed;
        packed.x = static_cast<uint32_t>((best_codes[0] & 0xFu) | ((best_codes[1] & 0xFu) << 4))
                 | (static_cast<uint32_t>((best_codes[2] & 0xFu) | ((best_codes[3] & 0xFu) << 4)) << 8)
                 | (static_cast<uint32_t>((best_codes[4] & 0xFu) | ((best_codes[5] & 0xFu) << 4)) << 16)
                 | (static_cast<uint32_t>((best_codes[6] & 0xFu) | ((best_codes[7] & 0xFu) << 4)) << 24);
        packed.y = static_cast<uint32_t>((best_codes[8] & 0xFu) | ((best_codes[9] & 0xFu) << 4))
                 | (static_cast<uint32_t>((best_codes[10] & 0xFu) | ((best_codes[11] & 0xFu) << 4)) << 8)
                 | (static_cast<uint32_t>((best_codes[12] & 0xFu) | ((best_codes[13] & 0xFu) << 4)) << 16)
                 | (static_cast<uint32_t>((best_codes[14] & 0xFu) | ((best_codes[15] & 0xFu) << 4)) << 24);
        dst2[blk_idx] = packed;
        dst_sf_swizzled[sf_idx] = best_sf;
    }
}

__global__ void finn_quantize_fp16_to_nvfp4_act_kernel(
    const __half* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_sf_swizzled,
    int tokens,
    int in_dim
) {
    constexpr float kActGlobalScale = FINN_NVFP4_ACT_GLOBAL_SCALE;
    constexpr float kInvActGlobalScale = 1.0f / FINN_NVFP4_ACT_GLOBAL_SCALE;
    const int num_col_blks = in_dim >> 4;
    const size_t total_blks = static_cast<size_t>(tokens) * static_cast<size_t>(num_col_blks);
    const int padded_inner = ((num_col_blks + 3) >> 2) << 2;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool aligned4 = (reinterpret_cast<uintptr_t>(src) & 15u) == 0;

    for (size_t blk_idx = tid; blk_idx < total_blks; blk_idx += stride) {
        const int row = static_cast<int>(blk_idx / static_cast<size_t>(num_col_blks));
        const int col_blk = static_cast<int>(blk_idx % static_cast<size_t>(num_col_blks));

        float vals[16];
        float bmax = 0.0f;
        if (aligned4) {
            const float4* src4 = reinterpret_cast<const float4*>(src);
            const float4 r0 = src4[blk_idx * 2];
            const float4 r1 = src4[blk_idx * 2 + 1];
            const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
            const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f0 = __half22float2(h0[k]);
                const float2 f1 = __half22float2(h1[k]);
                vals[2 * k] = f0.x;
                vals[2 * k + 1] = f0.y;
                vals[8 + 2 * k] = f1.x;
                vals[8 + 2 * k + 1] = f1.y;
                bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            }
        } else {
            const __half* base = src + blk_idx * 16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float v = __half2float(base[k]);
                vals[k] = v;
                bmax = fmaxf(bmax, fabsf(v));
            }
        }

        uint2* dst2 = reinterpret_cast<uint2*>(dst_fp4);
        const size_t sf_idx = nvfp4_sf_swizzle_idx(row, col_blk, padded_inner);
        const float raw_s = fminf(fmaxf((bmax / 6.0f) * kInvActGlobalScale, 0.0f), 448.0f);
        const uint8_t sf_b = static_cast<uint8_t>(
            __nv_cvt_float_to_fp8(raw_s, __NV_SATFINITE, __NV_E4M3)
        );
        const float q_sc =
            __half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(sf_b, __NV_E4M3).x)) * kActGlobalScale;
        const float inv_q = (q_sc > 1e-12f) ? (1.0f / q_sc) : 0.0f;

        uint8_t codes[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            codes[k] = (inv_q > 0.0f) ? float_to_e2m1_rn(vals[k] * inv_q) : 0u;
        }
        uint2 packed;
        packed.x = static_cast<uint32_t>((codes[0] & 0xFu) | ((codes[1] & 0xFu) << 4))
                 | (static_cast<uint32_t>((codes[2] & 0xFu) | ((codes[3] & 0xFu) << 4)) << 8)
                 | (static_cast<uint32_t>((codes[4] & 0xFu) | ((codes[5] & 0xFu) << 4)) << 16)
                 | (static_cast<uint32_t>((codes[6] & 0xFu) | ((codes[7] & 0xFu) << 4)) << 24);
        packed.y = static_cast<uint32_t>((codes[8] & 0xFu) | ((codes[9] & 0xFu) << 4))
                 | (static_cast<uint32_t>((codes[10] & 0xFu) | ((codes[11] & 0xFu) << 4)) << 8)
                 | (static_cast<uint32_t>((codes[12] & 0xFu) | ((codes[13] & 0xFu) << 4)) << 16)
                 | (static_cast<uint32_t>((codes[14] & 0xFu) | ((codes[15] & 0xFu) << 4)) << 24);
        dst2[blk_idx] = packed;
        dst_sf_swizzled[sf_idx] = sf_b;
    }
}
#endif

inline void finn_gemm_nvfp4_lt(
    const FinnGpuArena& arena,
    const FinnFp8GemmPlan& plan,
    cublasLtMatmulDesc_t layer_desc,
    const __half* x,
    const uint8_t* w_fp4,
    float alpha,
    __half* out,
    int tokens,
    int in_dim,
    bool residual_add,
    cudaStream_t stream
) {
#if FINN_HAS_CUDA_FP4
    const int total_blks = tokens * (in_dim >> 4);
    if (total_blks > 0) {
        int blocks = (total_blks + 255) / 256;
        if (blocks > 4096) blocks = 4096;
        finn_quantize_fp16_to_nvfp4_act_kernel<<<blocks, 256, 0, stream>>>(
            x, arena.d_fp4_act, arena.d_fp4_act_sf, tokens, in_dim
        );
    }
    const float beta = residual_add ? 1.0f : 0.0f;
    cublasLtMatmul(
        arena.lt_handle,
        layer_desc,
        &alpha,
        w_fp4,
        plan.a_desc,
        arena.d_fp4_act,
        plan.b_desc,
        &beta,
        out,
        plan.c_desc,
        out,
        plan.d_desc,
        &plan.algo,
        arena.d_lt_ws,
        arena.lt_ws_bytes,
        stream
    );
#else
    (void)arena;
    (void)plan;
    (void)layer_desc;
    (void)x;
    (void)w_fp4;
    (void)alpha;
    (void)out;
    (void)tokens;
    (void)in_dim;
    (void)residual_add;
    (void)stream;
#endif
}

// Splits fused [tokens, 2*d_ff] Gate+Up projection and computes out[t, i] = silu(gate) * up.
__global__ void finn_swiglu_split_kernel(
    const __half* __restrict__ gate_up,
    __half* __restrict__ out,
    int d_ff,
    float* __restrict__ d_amax_out = nullptr,
    float* __restrict__ d_amax_zero = nullptr,
    uint8_t* __restrict__ out_fp8 = nullptr,
    float* __restrict__ d_act_scale = nullptr
) {
    const int token = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const __half* gate_row = gate_up + static_cast<size_t>(token) * static_cast<size_t>(2 * d_ff);
    const __half* up_row = gate_row + d_ff;
    __half* dst_row =
        (out != nullptr) ? (out + static_cast<size_t>(token) * static_cast<size_t>(d_ff)) : nullptr;
    uint8_t* dst_fp8 =
        (out_fp8 != nullptr) ? (out_fp8 + static_cast<size_t>(token) * static_cast<size_t>(d_ff)) : nullptr;
    float local_amax = 0.0f;

#if FINN_HAS_CUDA_FP8
    const bool direct_fp8 = (dst_fp8 != nullptr && d_act_scale != nullptr);
    const float fp8_scale = direct_fp8 ? (*d_act_scale) : 1.0f;
    const float inv_fp8_scale = direct_fp8 ? (1.0f / fp8_scale) : 1.0f;
    const float hi_thresh = fp8_scale * 320.0f;
#else
    const bool direct_fp8 = false;
    (void)dst_fp8;
    (void)d_act_scale;
#endif

    const bool dst_aligned16 = (dst_row == nullptr) || ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0);
    const bool fp8_aligned8 = (dst_fp8 == nullptr) || ((reinterpret_cast<uintptr_t>(dst_fp8) & 7u) == 0);
    const bool aligned4 =
        ((d_ff & 7) == 0)
        && (((reinterpret_cast<uintptr_t>(gate_row) | reinterpret_cast<uintptr_t>(up_row)) & 15u) == 0)
        && dst_aligned16
        && fp8_aligned8;
    if (aligned4) {
        const int vec_n = d_ff >> 3;
        const float4* g4 = reinterpret_cast<const float4*>(gate_row);
        const float4* u4 = reinterpret_cast<const float4*>(up_row);
        float4* o4 = reinterpret_cast<float4*>(dst_row);
        uint2* o_fp8 = reinterpret_cast<uint2*>(dst_fp8);
        for (int i = tid; i < vec_n; i += blockDim.x) {
            const float4 gr = g4[i];
            const float4 ur = u4[i];
            const __half2* gh2 = reinterpret_cast<const __half2*>(&gr);
            const __half2* uh2 = reinterpret_cast<const __half2*>(&ur);
            float o[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 gf = __half22float2(gh2[k]);
                const float2 uf = __half22float2(uh2[k]);
                const float o0 = silu_f(gf.x) * uf.x;
                const float o1 = silu_f(gf.y) * uf.y;
                o[2 * k] = o0;
                o[2 * k + 1] = o1;
                local_amax = fmaxf(local_amax, fmaxf(fabsf(o0), fabsf(o1)));
            }
            if (o4 != nullptr) {
                float4 oraw;
                __half2* oh2 = reinterpret_cast<__half2*>(&oraw);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    oh2[k] = __floats2half2_rn(o[2 * k], o[2 * k + 1]);
                }
                o4[i] = oraw;
            }
#if FINN_HAS_CUDA_FP8
            if (direct_fp8) {
                uint16_t packed[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 vf = make_float2(
                        fminf(fmaxf(o[2 * k] * inv_fp8_scale, -448.0f), 448.0f),
                        fminf(fmaxf(o[2 * k + 1] * inv_fp8_scale, -448.0f), 448.0f)
                    );
                    packed[k] = static_cast<uint16_t>(
                        __nv_cvt_float2_to_fp8x2(vf, __NV_SATFINITE, __NV_E4M3)
                    );
                }
                uint2 out2;
                out2.x = static_cast<uint32_t>(packed[0]) | (static_cast<uint32_t>(packed[1]) << 16);
                out2.y = static_cast<uint32_t>(packed[2]) | (static_cast<uint32_t>(packed[3]) << 16);
                o_fp8[i] = out2;
            }
#endif
        }
    } else {
        for (int i = tid; i < d_ff; i += blockDim.x) {
            const float o = silu_f(__half2float(gate_row[i])) * __half2float(up_row[i]);
            local_amax = fmaxf(local_amax, fabsf(o));
            if (dst_row != nullptr) {
                dst_row[i] = __float2half(o);
            }
#if FINN_HAS_CUDA_FP8
            if (direct_fp8) {
                const float qv = fminf(fmaxf(o * inv_fp8_scale, -448.0f), 448.0f);
                dst_fp8[i] = static_cast<uint8_t>(
                    __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3)
                );
            }
#endif
        }
    }

#if FINN_HAS_CUDA_FP8
    if (direct_fp8) {
        if (__any_sync(0xffffffffu, local_amax > hi_thresh)) {
            const float wmax = warp_max(local_amax);
            if (lane == 0 && wmax > hi_thresh) {
                const float new_scale = fmaxf((wmax * 1.5f) / 448.0f, 1e-5f);
                atomicMax(reinterpret_cast<unsigned int*>(d_act_scale), __float_as_uint(new_scale));
            }
        }
        return;
    }
#endif

    if (d_amax_out != nullptr) {
        local_amax = warp_max(local_amax);
        __shared__ float s_amax[8];
        if (lane == 0) {
            s_amax[warp] = local_amax;
        }
        __syncthreads();
        if (tid < 32) {
            float bmax = (tid < nwarps) ? s_amax[tid] : 0.0f;
            bmax = warp_max(bmax);
            if (tid == 0 && bmax > 0.0f) {
                atomicMax(reinterpret_cast<unsigned int*>(d_amax_out), __float_as_uint(bmax));
            }
        }
    }
    if (d_amax_zero != nullptr && blockIdx.x == 0 && tid == 0) {
        *d_amax_zero = 0.0f;
    }
}

__global__ void finn_transpose_f16_kernel(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int rows,
    int cols
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * cols;
    if (idx < total) {
        const int r = idx / cols;
        const int c = idx - r * cols;
        dst[static_cast<size_t>(c) * rows + r] = src[idx];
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

    if (((elems & 7) == 0)
        && (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0))
    {
        const int vec_n = elems >> 3;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4* d4 = reinterpret_cast<float4*>(dst);
        for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
            d4[i] = s4[i];
        }
        return;
    }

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

    if (((elems & 7) == 0)
        && (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0))
    {
        const int vec_n = elems >> 3;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4* d4 = reinterpret_cast<float4*>(dst);
        for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
            d4[i] = s4[i];
        }
        return;
    }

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
    FinnPolicyTopK* __restrict__ out_topk,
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

    __shared__ alignas(16) float s_pool[1024];
    __shared__ alignas(16) float s_from[kBoardSquares * kPolDim];
    __shared__ alignas(16) float s_to[kBoardSquares * kPolDim];
    __shared__ alignas(16) float s_promo[3 * kPolDim];
    __shared__ float s_warp_reduce[8];

    const int pool_dim = d_model < 1024 ? d_model : 1024;
    const float inv_sq = 1.0f / static_cast<float>(kBoardSquares);
    const bool pool_vec4_ok = ((d_model & 7) == 0)
        && ((pool_dim & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(x_b) & 15u) == 0);
    if (pool_vec4_ok) {
        const int vec_dim = pool_dim >> 3;
        float4* s_pool_v4 = reinterpret_cast<float4*>(s_pool);
        for (int v = tid; v < vec_dim; v += nthreads) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int sq = 0; sq < kBoardSquares; ++sq) {
                const float4 x4 = reinterpret_cast<const float4*>(
                    x_b + static_cast<size_t>(sq) * d_model
                )[v];
                const __half2* xh = reinterpret_cast<const __half2*>(&x4);
                const float2 xf0 = __half22float2(xh[0]);
                const float2 xf1 = __half22float2(xh[1]);
                const float2 xf2 = __half22float2(xh[2]);
                const float2 xf3 = __half22float2(xh[3]);
                s0 += xf0.x; s1 += xf0.y;
                s2 += xf1.x; s3 += xf1.y;
                s4 += xf2.x; s5 += xf2.y;
                s6 += xf3.x; s7 += xf3.y;
            }
            s_pool_v4[2 * v] = make_float4(s0 * inv_sq, s1 * inv_sq, s2 * inv_sq, s3 * inv_sq);
            s_pool_v4[2 * v + 1] = make_float4(s4 * inv_sq, s5 * inv_sq, s6 * inv_sq, s7 * inv_sq);
        }
    } else {
        for (int d = tid; d < pool_dim; d += nthreads) {
            float sum = 0.0f;
            for (int sq = 0; sq < kBoardSquares; ++sq) {
                sum += __half2float(x_b[sq * d_model + d]);
            }
            s_pool[d] = sum * inv_sq;
        }
    }

    constexpr int kPolElems = kBoardSquares * kPolDim;
    const bool stage_vec4_ok = ((kPolElems & 7) == 0)
        && (((reinterpret_cast<uintptr_t>(f_b) | reinterpret_cast<uintptr_t>(t_b)) & 15u) == 0);
    if (stage_vec4_ok) {
        constexpr int kPolVecs = kPolElems >> 3;
        const float4* f_v4 = reinterpret_cast<const float4*>(f_b);
        const float4* t_v4 = reinterpret_cast<const float4*>(t_b);
        float4* sf_v4 = reinterpret_cast<float4*>(s_from);
        float4* st_v4 = reinterpret_cast<float4*>(s_to);
        for (int v = tid; v < kPolVecs; v += nthreads) {
            const float4 fr = f_v4[v];
            const float4 tr = t_v4[v];
            const __half2* fh = reinterpret_cast<const __half2*>(&fr);
            const __half2* th = reinterpret_cast<const __half2*>(&tr);
            const float2 ff0 = __half22float2(fh[0]);
            const float2 ff1 = __half22float2(fh[1]);
            const float2 ff2 = __half22float2(fh[2]);
            const float2 ff3 = __half22float2(fh[3]);
            sf_v4[2 * v] = make_float4(ff0.x, ff0.y, ff1.x, ff1.y);
            sf_v4[2 * v + 1] = make_float4(ff2.x, ff2.y, ff3.x, ff3.y);
            const float2 tf0 = __half22float2(th[0]);
            const float2 tf1 = __half22float2(th[1]);
            const float2 tf2 = __half22float2(th[2]);
            const float2 tf3 = __half22float2(th[3]);
            st_v4[2 * v] = make_float4(tf0.x, tf0.y, tf1.x, tf1.y);
            st_v4[2 * v + 1] = make_float4(tf2.x, tf2.y, tf3.x, tf3.y);
        }
    } else {
        for (int idx = tid; idx < kPolElems; idx += nthreads) {
            s_from[idx] = __half2float(f_b[idx]);
            s_to[idx] = __half2float(t_b[idx]);
        }
    }
    for (int idx = tid; idx < 3 * kPolDim; idx += nthreads) {
        s_promo[idx] = __half2float(policy_promo_w[idx]);
    }
    __syncthreads();

    // Emit 1,858 canonical Lc0 move logits via __constant__ lookup table and cache in registers.
    const float pol_scale = rsqrtf(static_cast<float>(kPolDim));
    const bool vec4_ok = ((kPolDim & 3) == 0) &&
        (((reinterpret_cast<size_t>(s_from) |
           reinterpret_cast<size_t>(s_to) |
           reinterpret_cast<size_t>(s_promo)) & 15) == 0);
    const int n4 = kPolDim >> 2;
    float local_max = -1e30f;
    float r_logit[8];
    uint16_t r_idx[8];
    int r_count = 0;
    for (int m = tid; m < kPolicySize; m += nthreads) {
        const uint16_t packed = kPolicyMoveTable[m];
        const int from_sq = packed & 63;
        const int to_sq = (packed >> 6) & 63;
        const int promo = (packed >> 12) & 3;
        const float* f_row = s_from + from_sq * kPolDim;
        const float* t_row = s_to + to_sq * kPolDim;
        float logit = 0.0f;
        if (vec4_ok) {
            const float4* f4 = reinterpret_cast<const float4*>(f_row);
            const float4* t4 = reinterpret_cast<const float4*>(t_row);
            float a0 = 0.0f;
            float a1 = 0.0f;
            float a2 = 0.0f;
            float a3 = 0.0f;
            for (int p = 0; p < n4; ++p) {
                const float4 fv = f4[p];
                const float4 tv = t4[p];
                a0 = fmaf(fv.x, tv.x, a0);
                a1 = fmaf(fv.y, tv.y, a1);
                a2 = fmaf(fv.z, tv.z, a2);
                a3 = fmaf(fv.w, tv.w, a3);
            }
            logit = ((a0 + a1) + (a2 + a3)) * pol_scale;
            if (promo != 0) {
                const float4* p4 = reinterpret_cast<const float4*>(
                    s_promo + (promo - 1) * kPolDim);
                float q0 = 0.0f;
                float q1 = 0.0f;
                float q2 = 0.0f;
                float q3 = 0.0f;
                for (int p = 0; p < n4; ++p) {
                    const float4 pv = p4[p];
                    const float4 tv = t4[p];
                    q0 = fmaf(pv.x, tv.x, q0);
                    q1 = fmaf(pv.y, tv.y, q1);
                    q2 = fmaf(pv.z, tv.z, q2);
                    q3 = fmaf(pv.w, tv.w, q3);
                }
                logit += (q0 + q1) + (q2 + q3);
            }
        } else {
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
        }
        pol_b[m] = logit;
        if (r_count < 8) {
            r_logit[r_count] = logit;
            r_idx[r_count] = static_cast<uint16_t>(m);
            ++r_count;
        }
        local_max = fmaxf(local_max, logit);
    }

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = nthreads >> 5;
    local_max = warp_max(local_max);
    if (lane == 0) {
        s_warp_reduce[warp_id] = local_max;
    }
    __syncthreads();

    __shared__ float s_pol_max;
    if (tid == 0) {
        float m = -1e30f;
        for (int w = 0; w < nwarps; ++w) {
            m = fmaxf(m, s_warp_reduce[w]);
        }
        s_pol_max = m;
    }
    __syncthreads();

    float local_z = 0.0f;
    float local_xz = 0.0f;
    const float pol_max = s_pol_max;
    for (int i = 0; i < r_count; ++i) {
        const float shifted = r_logit[i] - pol_max;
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

    if (out_topk != nullptr) {
        __shared__ float s_tk_val[8];
        __shared__ uint16_t s_tk_idx[8];
        __shared__ uint16_t s_win_idx;
        FinnPolicyTopK* tk_dst = out_topk + b;
        for (int k = 0; k < FINN_POLICY_TOPK; ++k) {
            float bval = -1e30f;
            uint16_t bidx = 0xFFFFu;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < r_count) {
                    const float lv = r_logit[i];
                    const uint16_t li = r_idx[i];
                    if (lv > bval || (lv == bval && li < bidx)) {
                        bval = lv;
                        bidx = li;
                    }
                }
            }
            warp_argmax(bval, bidx);
            if (lane == 0) {
                s_tk_val[warp_id] = bval;
                s_tk_idx[warp_id] = bidx;
            }
            __syncthreads();
            if (tid == 0) {
                float wval = -1e30f;
                uint16_t widx = 0xFFFFu;
                for (int w = 0; w < nwarps; ++w) {
                    const float cv = s_tk_val[w];
                    const uint16_t ci = s_tk_idx[w];
                    if (cv > wval || (cv == wval && ci < widx)) {
                        wval = cv;
                        widx = ci;
                    }
                }
                tk_dst->idx[k] = widx;
                tk_dst->logit[k] = wval;
                s_win_idx = widx;
            }
            __syncthreads();
            const uint16_t chosen = s_win_idx;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < r_count && r_idx[i] == chosen) {
                    r_logit[i] = -1e30f;
                }
            }
        }
    }

    float local_head[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int d = tid; d < pool_dim; d += nthreads) {
        const float pv = s_pool[d];
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const __half* w_row = value_head_w + static_cast<size_t>(k) * pool_dim;
            local_head[k] = fmaf(pv, __half2float(w_row[d]), local_head[k]);
        }
    }

    __shared__ float s_head_warp[5][8];
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        const float wsum = warp_sum(local_head[k]);
        if (lane == 0) {
            s_head_warp[k][warp_id] = wsum;
        }
    }
    __syncthreads();

    if (tid == 0) {
        // 5 scalar head outputs: [w_logit, d_logit, l_logit, unc_logvar, mlh_raw].
        float head_out[5];
        for (int k = 0; k < 5; ++k) {
            float acc = __half2float(value_head_b[k]);
            for (int w = 0; w < nwarps; ++w) {
                acc += s_head_warp[k][w];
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
    int bucket_idx,
    cudaStream_t stream
) {
    const int tokens = batch * kBoardSquares;
    const int d_model = static_cast<int>(cfg.d_model);
    const int n_heads = static_cast<int>(cfg.n_heads);
    const int d_head = d_model / n_heads;
    const int d_ff = static_cast<int>(cfg.d_ff);

    const bool can_tile_ffn =
        arena.use_ffn_tile && (batch >= 64) && ((batch & 1) == 0) &&
        (bucket_idx >= 2) && (bucket_idx < FINN_NUM_BUCKETS);
    const int ffn_chunks = can_tile_ffn ? 2 : 1;
    const int ffn_tokens = can_tile_ffn ? (tokens >> 1) : tokens;
    const int ffn_bucket_idx = can_tile_ffn ? (bucket_idx - 2) : bucket_idx;

    const FinnFp8BucketPlans* fp8_plan =
        (arena.use_fp8 && arena.lt_handle && arena.fp8_buckets && bucket_idx >= 0 &&
         bucket_idx < FINN_NUM_BUCKETS)
            ? &arena.fp8_buckets[bucket_idx]
            : nullptr;
    const FinnFp8BucketPlans* ffn_fp8_plan =
        (arena.use_fp8 && arena.lt_handle && arena.fp8_buckets && ffn_bucket_idx >= 0 &&
         ffn_bucket_idx < FINN_NUM_BUCKETS)
            ? &arena.fp8_buckets[ffn_bucket_idx]
            : nullptr;
    const FinnFp8BucketPlans* fp4_plan =
        (arena.fp4_mode > 0 && arena.lt_handle && arena.fp4_buckets && bucket_idx >= 0 &&
         bucket_idx < FINN_NUM_BUCKETS)
            ? &arena.fp4_buckets[bucket_idx]
            : nullptr;
    const FinnFp8BucketPlans* ffn_fp4_plan =
        (arena.fp4_mode > 0 && arena.lt_handle && arena.fp4_buckets && ffn_bucket_idx >= 0 &&
         ffn_bucket_idx < FINN_NUM_BUCKETS)
            ? &arena.fp4_buckets[ffn_bucket_idx]
            : nullptr;

    const bool use_fp4_qkv =
        (arena.fp4_mode == 1) && fp4_plan && fp4_plan->qkv.valid && layer.qkv_w_fp4 && layer.qkv_desc_fp4;
    const bool use_fp4_out =
        (arena.fp4_mode == 1) && fp4_plan && fp4_plan->out.valid && layer.out_w_fp4 && layer.out_desc_fp4;
    const bool use_fp4_gu =
        (arena.fp4_mode >= 1) && ffn_fp4_plan && ffn_fp4_plan->ffn_gu.valid && layer.ffn_gu_w_fp4 &&
        layer.ffn_gu_desc_fp4;
    const bool use_fp4_dn =
        (arena.fp4_mode >= 1) && ffn_fp4_plan && ffn_fp4_plan->ffn_dn.valid && layer.ffn_dn_w_fp4 &&
        layer.ffn_dn_desc_fp4;

    const bool use_fp8_qkv =
        !use_fp4_qkv && fp8_plan && fp8_plan->qkv.valid && layer.qkv_w_fp8 && layer.qkv_desc;
    const bool use_fp8_out =
        !use_fp4_out && fp8_plan && fp8_plan->out.valid && layer.out_w_fp8 && layer.out_desc;
    const bool use_fp8_gu =
        !use_fp4_gu && ffn_fp8_plan && ffn_fp8_plan->ffn_gu.valid && layer.ffn_gu_w_fp8 &&
        layer.ffn_gu_desc;
    const bool use_fp8_dn =
        !use_fp4_dn && ffn_fp8_plan && ffn_fp8_plan->ffn_dn.valid && layer.ffn_dn_w_fp8 &&
        layer.ffn_dn_desc;

    const bool direct_fp8_qkv =
        arena.use_fused_fp8 && use_fp8_qkv && (arena.d_fp8_act != nullptr) &&
        (layer.qkv_act_scale_fp8 != nullptr);
    const bool direct_fp8_out =
        arena.use_fused_fp8 && use_fp8_out && (arena.d_fp8_act != nullptr) &&
        (layer.out_act_scale_fp8 != nullptr);
    const bool direct_fp8_gu =
        arena.use_fused_fp8 && use_fp8_gu && (arena.d_fp8_act != nullptr) &&
        (layer.ffn_gu_act_scale_fp8 != nullptr);
    const bool direct_fp8_dn =
        arena.use_fused_fp8 && use_fp8_dn && (arena.d_fp8_act != nullptr) &&
        (layer.ffn_dn_act_scale_fp8 != nullptr);

    // ln1 always emits FP16 d_norm for Smolgen; when fused FP8 is active it simultaneously emits d_fp8_act.
    launch_rmsnorm(
        arena.d_hidden,
        layer.ln1_gamma,
        arena.d_norm,
        tokens,
        d_model,
        stream,
        nullptr,
        nullptr,
        direct_fp8_qkv ? arena.d_fp8_act : nullptr,
        direct_fp8_qkv ? layer.qkv_act_scale_fp8 : nullptr
    );
    const bool can_overlap =
        arena.aux_stream && arena.aux_cublas && arena.ev_fork && arena.ev_join;
    if (can_overlap) {
        cudaEventRecord(arena.ev_fork, stream);
        cudaStreamWaitEvent(arena.aux_stream, arena.ev_fork, 0);
        finn_launch_smolgen_bias(
            arena.aux_cublas,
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
            arena.use_fp16_acc,
            arena.aux_stream,
            &arena,
            &layer,
            &w,
            bucket_idx
        );
        if (use_fp4_qkv) {
            finn_gemm_nvfp4_lt(
                arena,
                fp4_plan->qkv,
                layer.qkv_desc_fp4,
                arena.d_norm,
                layer.qkv_w_fp4,
                layer.qkv_alpha_fp4,
                arena.d_qkv,
                tokens,
                d_model,
                false,
                stream
            );
        } else if (direct_fp8_qkv) {
            finn_gemm_fp8_lt_prequant(
                arena,
                fp8_plan->qkv,
                layer.qkv_desc,
                arena.d_fp8_act,
                layer.qkv_w_fp8,
                arena.d_qkv,
                false,
                stream
            );
        } else if (use_fp8_qkv) {
            finn_gemm_fp8_lt(
                arena,
                fp8_plan->qkv,
                layer.qkv_desc,
                arena.d_norm,
                layer.qkv_w_fp8,
                arena.d_qkv,
                tokens,
                d_model,
                false,
                nullptr,
                stream
            );
        } else {
            finn_gemm_f16_tc(
                arena.cublas,
                arena.d_norm,
                layer.qkv_w,
                arena.d_qkv,
                tokens,
                d_model,
                3 * d_model,
                false,
                arena.use_fp16_acc
            );
        }
        cudaEventRecord(arena.ev_join, arena.aux_stream);
        cudaStreamWaitEvent(stream, arena.ev_join, 0);
    } else {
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
            arena.use_fp16_acc,
            stream,
            &arena,
            &layer,
            &w,
            bucket_idx
        );
        if (use_fp4_qkv) {
            finn_gemm_nvfp4_lt(
                arena,
                fp4_plan->qkv,
                layer.qkv_desc_fp4,
                arena.d_norm,
                layer.qkv_w_fp4,
                layer.qkv_alpha_fp4,
                arena.d_qkv,
                tokens,
                d_model,
                false,
                stream
            );
        } else if (direct_fp8_qkv) {
            finn_gemm_fp8_lt_prequant(
                arena,
                fp8_plan->qkv,
                layer.qkv_desc,
                arena.d_fp8_act,
                layer.qkv_w_fp8,
                arena.d_qkv,
                false,
                stream
            );
        } else if (use_fp8_qkv) {
            finn_gemm_fp8_lt(
                arena,
                fp8_plan->qkv,
                layer.qkv_desc,
                arena.d_norm,
                layer.qkv_w_fp8,
                arena.d_qkv,
                tokens,
                d_model,
                false,
                nullptr,
                stream
            );
        } else {
            finn_gemm_f16_tc(
                arena.cublas,
                arena.d_norm,
                layer.qkv_w,
                arena.d_qkv,
                tokens,
                d_model,
                3 * d_model,
                false,
                arena.use_fp16_acc
            );
        }
    }
    finn_launch_mha_64x64(
        arena.d_qkv,
        arena.d_smolgen_bias,
        arena.d_attn_out,
        batch,
        n_heads,
        d_head,
        stream,
        nullptr,
        nullptr,
        direct_fp8_out ? arena.d_fp8_act : nullptr,
        direct_fp8_out ? layer.out_act_scale_fp8 : nullptr
    );
    if (use_fp4_out) {
        finn_gemm_nvfp4_lt(
            arena,
            fp4_plan->out,
            layer.out_desc_fp4,
            arena.d_attn_out,
            layer.out_w_fp4,
            layer.out_alpha_fp4,
            arena.d_hidden,
            tokens,
            d_model,
            true,
            stream
        );
    } else if (direct_fp8_out) {
        finn_gemm_fp8_lt_prequant(
            arena,
            fp8_plan->out,
            layer.out_desc,
            arena.d_fp8_act,
            layer.out_w_fp8,
            arena.d_hidden,
            true,
            stream
        );
    } else if (use_fp8_out) {
        finn_gemm_fp8_lt(
            arena,
            fp8_plan->out,
            layer.out_desc,
            arena.d_attn_out,
            layer.out_w_fp8,
            arena.d_hidden,
            tokens,
            d_model,
            true,
            nullptr,
            stream
        );
    } else {
        finn_gemm_f16_tc(
            arena.cublas,
            arena.d_attn_out,
            layer.out_w,
            arena.d_hidden,
            tokens,
            d_model,
            d_model,
            true,
            arena.use_fp16_acc
        );
    }

    // 2-chunk L2-resident FFN tiling for B >= 64 keeps d_ffn_gate_up + activations inside L2.
    for (int chunk = 0; chunk < ffn_chunks; ++chunk) {
        const size_t tok_off = static_cast<size_t>(chunk) * static_cast<size_t>(ffn_tokens);
        __half* hidden_chunk = arena.d_hidden + tok_off * static_cast<size_t>(d_model);
        launch_rmsnorm(
            hidden_chunk,
            layer.ln2_gamma,
            direct_fp8_gu ? nullptr : arena.d_norm,
            ffn_tokens,
            d_model,
            stream,
            nullptr,
            nullptr,
            direct_fp8_gu ? arena.d_fp8_act : nullptr,
            direct_fp8_gu ? layer.ffn_gu_act_scale_fp8 : nullptr
        );
        // ffn_gate and ffn_up are laid out contiguously as [2 * d_ff, d_model] in the weight slab.
        if (use_fp4_gu) {
            finn_gemm_nvfp4_lt(
                arena,
                ffn_fp4_plan->ffn_gu,
                layer.ffn_gu_desc_fp4,
                arena.d_norm,
                layer.ffn_gu_w_fp4,
                layer.ffn_gu_alpha_fp4,
                arena.d_ffn_gate_up,
                ffn_tokens,
                d_model,
                false,
                stream
            );
        } else if (direct_fp8_gu) {
            finn_gemm_fp8_lt_prequant(
                arena,
                ffn_fp8_plan->ffn_gu,
                layer.ffn_gu_desc,
                arena.d_fp8_act,
                layer.ffn_gu_w_fp8,
                arena.d_ffn_gate_up,
                false,
                stream
            );
        } else if (use_fp8_gu) {
            finn_gemm_fp8_lt(
                arena,
                ffn_fp8_plan->ffn_gu,
                layer.ffn_gu_desc,
                arena.d_norm,
                layer.ffn_gu_w_fp8,
                arena.d_ffn_gate_up,
                ffn_tokens,
                d_model,
                false,
                nullptr,
                stream
            );
        } else {
            finn_gemm_f16_tc(
                arena.cublas,
                arena.d_norm,
                layer.ffn_gate,
                arena.d_ffn_gate_up,
                ffn_tokens,
                d_model,
                2 * d_ff,
                false,
                arena.use_fp16_acc
            );
        }
        finn_swiglu_split_kernel<<<ffn_tokens, 256, 0, stream>>>(
            arena.d_ffn_gate_up,
            direct_fp8_dn ? nullptr : arena.d_ffn_buf,
            d_ff,
            nullptr,
            nullptr,
            direct_fp8_dn ? arena.d_fp8_act : nullptr,
            direct_fp8_dn ? layer.ffn_dn_act_scale_fp8 : nullptr
        );
        if (use_fp4_dn) {
            finn_gemm_nvfp4_lt(
                arena,
                ffn_fp4_plan->ffn_dn,
                layer.ffn_dn_desc_fp4,
                arena.d_ffn_buf,
                layer.ffn_dn_w_fp4,
                layer.ffn_dn_alpha_fp4,
                hidden_chunk,
                ffn_tokens,
                d_ff,
                true,
                stream
            );
        } else if (direct_fp8_dn) {
            finn_gemm_fp8_lt_prequant(
                arena,
                ffn_fp8_plan->ffn_dn,
                layer.ffn_dn_desc,
                arena.d_fp8_act,
                layer.ffn_dn_w_fp8,
                hidden_chunk,
                true,
                stream
            );
        } else if (use_fp8_dn) {
            finn_gemm_fp8_lt(
                arena,
                ffn_fp8_plan->ffn_dn,
                layer.ffn_dn_desc,
                arena.d_ffn_buf,
                layer.ffn_dn_w_fp8,
                hidden_chunk,
                ffn_tokens,
                d_ff,
                true,
                nullptr,
                stream
            );
        } else {
            finn_gemm_f16_tc(
                arena.cublas,
                arena.d_ffn_buf,
                layer.ffn_down,
                hidden_chunk,
                ffn_tokens,
                d_ff,
                d_model,
                true,
                arena.use_fp16_acc
            );
        }
    }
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
    launch_rmsnorm(arena.d_hidden, w.final_ln_gamma, arena.d_norm, tokens, d_model, stream);
    const bool can_overlap =
        arena.aux_stream && arena.aux_cublas && arena.ev_fork && arena.ev_join;
    if (can_overlap) {
        cudaEventRecord(arena.ev_fork, stream);
        cudaStreamWaitEvent(arena.aux_stream, arena.ev_fork, 0);
        finn_gemm_f16_tc(
            arena.cublas,
            arena.d_norm,
            w.policy_from_w,
            arena.d_pol_from,
            tokens,
            d_model,
            FINN_POLICY_DIM,
            false,
            false
        );
        finn_gemm_f16_tc(
            arena.aux_cublas,
            arena.d_norm,
            w.policy_to_w,
            arena.d_pol_to,
            tokens,
            d_model,
            FINN_POLICY_DIM,
            false,
            false
        );
        cudaEventRecord(arena.ev_join, arena.aux_stream);
        cudaStreamWaitEvent(stream, arena.ev_join, 0);
    } else {
        finn_gemm_f16_tc(
            arena.cublas,
            arena.d_norm,
            w.policy_from_w,
            arena.d_pol_from,
            tokens,
            d_model,
            FINN_POLICY_DIM,
            false,
            false
        );
        finn_gemm_f16_tc(
            arena.cublas,
            arena.d_norm,
            w.policy_to_w,
            arena.d_pol_to,
            tokens,
            d_model,
            FINN_POLICY_DIM,
            false,
            false
        );
    }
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
        arena.d_policy_topk,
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

void finn_transpose_f16(
    const __half* src,
    __half* dst,
    int rows,
    int cols,
    cudaStream_t stream
) {
    const int total = rows * cols;
    if (total <= 0) return;
    const int blocks = (total + 255) / 256;
    finn_transpose_f16_kernel<<<blocks, 256, 0, stream>>>(src, dst, rows, cols);
}

void finn_quantize_fp16_to_fp8_e4m3(
    const __half* src,
    uint8_t* dst_fp8,
    float* d_amax,
    float* d_scale,
    int num_elems,
    cudaStream_t stream
) {
#if FINN_HAS_CUDA_FP8
    if (num_elems <= 0) return;
    int blocks = (num_elems + 2047) / 2048;
    if (blocks > 512) blocks = 512;
    if (blocks < 1) blocks = 1;
    finn_amax_fp16_kernel<<<blocks, 256, 0, stream>>>(src, d_amax, num_elems);
    finn_finalize_fp8_scale_kernel<<<1, 1, 0, stream>>>(d_amax, d_scale);
    finn_cast_fp16_to_fp8_kernel<<<blocks, 256, 0, stream>>>(src, dst_fp8, d_scale, num_elems);
#else
    (void)src;
    (void)dst_fp8;
    (void)d_amax;
    (void)d_scale;
    (void)num_elems;
    (void)stream;
#endif
}

#if FINN_HAS_CUDA_FP4
void finn_quantize_fp16_to_nvfp4_4over6(
    const __half* src,
    uint8_t* dst_fp4,
    uint8_t* dst_sf_swizzled,
    float* d_amax,
    float* h_global_scale_out,
    int rows,
    int cols,
    cudaStream_t stream
) {
    if (!src || !dst_fp4 || !dst_sf_swizzled || !d_amax || !h_global_scale_out ||
        rows <= 0 || cols <= 0 || (cols & 15) != 0) {
        return;
    }
    const int num_elems = rows * cols;
    int blocks = (num_elems + 2047) / 2048;
    if (blocks > 512) blocks = 512;
    if (blocks < 1) blocks = 1;
    cudaMemsetAsync(d_amax, 0, sizeof(float), stream);
    finn_amax_fp16_kernel<<<blocks, 256, 0, stream>>>(src, d_amax, num_elems);
    float h_amax = 0.0f;
    cudaMemcpyAsync(&h_amax, d_amax, sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    const float g_w = fmaxf(h_amax / (6.0f * 448.0f), 1e-8f);
    *h_global_scale_out = g_w;

    const int num_col_blks = cols >> 4;
    const size_t padded_outer = (static_cast<size_t>(rows) + 127) & ~static_cast<size_t>(127);
    const size_t padded_inner = (static_cast<size_t>(num_col_blks) + 3) & ~static_cast<size_t>(3);
    cudaMemsetAsync(dst_sf_swizzled, 0, padded_outer * padded_inner, stream);

    const size_t total_blks = static_cast<size_t>(rows) * static_cast<size_t>(num_col_blks);
    int q_blocks = static_cast<int>((total_blks + 255) / 256);
    if (q_blocks > 4096) q_blocks = 4096;
    if (q_blocks < 1) q_blocks = 1;
    finn_quantize_fp16_to_nvfp4_4over6_kernel<<<q_blocks, 256, 0, stream>>>(
        src, dst_fp4, dst_sf_swizzled, g_w, rows, cols
    );
}
#endif

void finn_run_tier1_pipeline(
    const FinnCudaConfig& cfg,
    const FinnDeviceWeights& w,
    const FinnGpuArena& arena,
    int batch,
    int bucket_idx,
    cudaStream_t stream
) {
    const int d_model = static_cast<int>(cfg.d_model);
    const int tokens = batch * kBoardSquares;
    finn_embed_planes_kernel<<<dim3(kBoardSquares, batch), 128, 0, stream>>>(
        arena.d_planes, w.input_embed, w.pos_embed, arena.d_hidden, d_model
    );

    for (uint32_t i = 0; i < cfg.n_prelude; ++i) {
        run_transformer_block(cfg, w, w.prelude[i], arena, batch, bucket_idx, stream);
    }

    for (uint32_t k = 0; k < cfg.k_tier1; ++k) {
        finn_add_loop_step_embed_kernel<<<tokens, 256, 0, stream>>>(
            arena.d_hidden, w.loop_step_embed + static_cast<size_t>(k) * d_model, d_model
        );
        for (uint32_t l = 0; l < cfg.n_loop_layers; ++l) {
            run_transformer_block(cfg, w, w.loop_layers[l], arena, batch, bucket_idx, stream);
        }
    }

    // Cache recurrent hidden state into the per-GPU ring buffer for potential Tier-2 promotion.
    finn_ring_store_kernel<<<batch, 256, 0, stream>>>(
        arena.d_hidden, arena.d_slots, arena.d_ring_cache, arena.ring_slots, d_model
    );

    for (uint32_t i = 0; i < cfg.n_coda; ++i) {
        run_transformer_block(cfg, w, w.coda[i], arena, batch, bucket_idx, stream);
    }

    run_output_heads(cfg, w, arena, batch, 1, stream);
}

void finn_run_tier2_pipeline(
    const FinnCudaConfig& cfg,
    const FinnDeviceWeights& w,
    const FinnGpuArena& arena,
    int batch,
    int bucket_idx,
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
            run_transformer_block(cfg, w, w.loop_layers[l], arena, batch, bucket_idx, stream);
        }
    }

    for (uint32_t i = 0; i < cfg.n_coda; ++i) {
        run_transformer_block(cfg, w, w.coda[i], arena, batch, bucket_idx, stream);
    }

    run_output_heads(cfg, w, arena, batch, 2, stream);
}

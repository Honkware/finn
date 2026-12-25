#ifndef FINN_KERNELS_H
#define FINN_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#define FINN_INPUT_PLANES 112
#define FINN_BOARD_SQUARES 64
#define FINN_POLICY_SIZE 1858
#define FINN_POLICY_DIM 64
#define FINN_POLICY_TOPK 16
#define FINN_NUM_BUCKETS 13
#define FINN_MAX_GPUS 8
#define FINN_MAX_PRELUDE 4
#define FINN_MAX_LOOP 24
#define FINN_MAX_CODA 4

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FinnEvalOut {
    float wdl[3];
    float uncertainty;
    float policy_entropy;
    float mlh;
    uint8_t tier;
    uint32_t hidden_slot;
} FinnEvalOut;

typedef struct FinnPolicyTopK {
    uint16_t idx[FINN_POLICY_TOPK];
    float logit[FINN_POLICY_TOPK];
} FinnPolicyTopK;

typedef struct FinnCudaConfig {
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t d_ff;
    uint32_t n_prelude;
    uint32_t n_loop_layers;
    uint32_t k_tier1;
    uint32_t k_tier2;
    uint32_t n_coda;
    uint32_t smolgen_hidden;
    uint32_t smolgen_gen_sz;
    uint32_t quant_mode;
    uint32_t ring_slots;
    uint32_t num_gpus;
    int32_t gpu_ids[FINN_MAX_GPUS];
} FinnCudaConfig;

typedef struct FinnCudaHandle FinnCudaHandle;

/* Packs 1,858 canonical White-perspective Lc0 policy moves into uint16:
 * bits 0..6 = from_sq, bits 6..12 = to_sq, bits 12..14 = promo (0=none, 1=N, 2=B, 3=R).
 * Order matches crates/finn-core/src/encode.rs (1,456 queen slides + 336 knight hops + 66 underpromotions).
 */
static inline void finn_fill_policy_move_table(uint16_t* out) {
    static const int kQueenDirs[8][2] = {
        {0, 1}, {1, 1}, {1, 0}, {1, -1},
        {0, -1}, {-1, -1}, {-1, 0}, {-1, 1},
    };
    static const int kKnightDirs[8][2] = {
        {1, 2}, {2, 1}, {2, -1}, {1, -2},
        {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2},
    };
    int next = 0;
    for (int from_i = 0; from_i < FINN_BOARD_SQUARES; ++from_i) {
        const int f0 = from_i & 7;
        const int r0 = from_i >> 3;
        for (int d = 0; d < 8; ++d) {
            int f = f0 + kQueenDirs[d][0];
            int r = r0 + kQueenDirs[d][1];
            while (f >= 0 && f < 8 && r >= 0 && r < 8) {
                const int to_i = r * 8 + f;
                out[next++] = (uint16_t)((from_i & 63) | ((to_i & 63) << 6));
                f += kQueenDirs[d][0];
                r += kQueenDirs[d][1];
            }
        }
        for (int d = 0; d < 8; ++d) {
            const int f = f0 + kKnightDirs[d][0];
            const int r = r0 + kKnightDirs[d][1];
            if (f >= 0 && f < 8 && r >= 0 && r < 8) {
                const int to_i = r * 8 + f;
                out[next++] = (uint16_t)((from_i & 63) | ((to_i & 63) << 6));
            }
        }
    }
    for (int file = 0; file < 8; ++file) {
        const int from_i = 6 * 8 + file;
        for (int df = -1; df <= 1; ++df) {
            const int tf = file + df;
            if (tf < 0 || tf >= 8) {
                continue;
            }
            const int to_i = 7 * 8 + tf;
            for (int promo = 1; promo <= 3; ++promo) {
                out[next++] = (uint16_t)(
                    (from_i & 63) | ((to_i & 63) << 6) | ((promo & 3) << 12)
                );
            }
        }
    }
}

int finn_cuda_device_count(int* out_count);

int finn_cuda_init(
    const FinnCudaConfig* cfg,
    const uint8_t* weight_blob,
    size_t weight_bytes,
    FinnCudaHandle** out_handle
);

void finn_cuda_destroy(FinnCudaHandle* handle);

int finn_cuda_eval_tier1(
    FinnCudaHandle* handle,
    int gpu_id,
    const uint8_t* planes,
    int batch_len,
    FinnEvalOut* out_evals,
    float* out_policy
);

int finn_cuda_eval_tier2(
    FinnCudaHandle* handle,
    int gpu_id,
    const uint32_t* hidden_slots,
    const uint8_t* planes,
    int batch_len,
    FinnEvalOut* out_evals,
    float* out_policy
);

int finn_cuda_eval_tier1_topk(
    FinnCudaHandle* handle,
    int gpu_id,
    const uint8_t* planes,
    int batch_len,
    FinnEvalOut* out_evals,
    FinnPolicyTopK* out_topk
);

int finn_cuda_eval_tier2_topk(
    FinnCudaHandle* handle,
    int gpu_id,
    const uint32_t* hidden_slots,
    const uint8_t* planes,
    int batch_len,
    FinnEvalOut* out_evals,
    FinnPolicyTopK* out_topk
);

int finn_cuda_test_smolgen_mha(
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
);

#ifdef __cplusplus
}

static_assert(sizeof(FinnEvalOut) == 32, "FinnEvalOut ABI must match Rust EvalOut");
static_assert(sizeof(FinnPolicyTopK) == 96, "FinnPolicyTopK ABI must match Rust PolicyTopK");
#endif

#if defined(__cplusplus) && defined(__CUDACC__)
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
#include <cuda_fp8.h>
#define FINN_HAS_CUDA_FP8 1
#else
#define FINN_HAS_CUDA_FP8 0
#endif
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080) && FINN_HAS_CUDA_FP8
#define FINN_HAS_CUDA_FP4 1
#define FINN_NVFP4_ACT_GLOBAL_SCALE 0.125f
#else
#define FINN_HAS_CUDA_FP4 0
#endif

struct FinnLayerWeights {
    const __half* ln1_gamma;
    const __half* qkv_w;
    const __half* out_w;
    const __half* smol_compress;
    const __half* smol_fc1;
    const __half* smol_fc2;
    const __half* ln2_gamma;
    const __half* ffn_gate;
    const __half* ffn_up;
    const __half* ffn_down;
    const uint8_t* qkv_w_fp8;
    const uint8_t* out_w_fp8;
    const uint8_t* ffn_gu_w_fp8;
    const uint8_t* ffn_dn_w_fp8;
    const float* qkv_scale_fp8;
    const float* out_scale_fp8;
    const float* ffn_gu_scale_fp8;
    const float* ffn_dn_scale_fp8;
    float* qkv_act_scale_fp8;
    float* out_act_scale_fp8;
    float* ffn_gu_act_scale_fp8;
    float* ffn_dn_act_scale_fp8;
    cublasLtMatmulDesc_t qkv_desc;
    cublasLtMatmulDesc_t out_desc;
    cublasLtMatmulDesc_t ffn_gu_desc;
    cublasLtMatmulDesc_t ffn_dn_desc;
    const uint8_t* smol_fc1_w_fp8;
    const uint8_t* smol_fc2_w_fp8;
    const float* smol_fc1_scale_fp8;
    const float* smol_fc2_scale_fp8;
    cublasLtMatmulDesc_t smol_fc1_desc;
    cublasLtMatmulDesc_t smol_fc2_desc;
    const uint8_t* qkv_w_fp4;
    const uint8_t* out_w_fp4;
    const uint8_t* ffn_gu_w_fp4;
    const uint8_t* ffn_dn_w_fp4;
    const uint8_t* qkv_sf_fp4;
    const uint8_t* out_sf_fp4;
    const uint8_t* ffn_gu_sf_fp4;
    const uint8_t* ffn_dn_sf_fp4;
    float qkv_alpha_fp4;
    float out_alpha_fp4;
    float ffn_gu_alpha_fp4;
    float ffn_dn_alpha_fp4;
    cublasLtMatmulDesc_t qkv_desc_fp4;
    cublasLtMatmulDesc_t out_desc_fp4;
    cublasLtMatmulDesc_t ffn_gu_desc_fp4;
    cublasLtMatmulDesc_t ffn_dn_desc_fp4;
};

struct FinnDeviceWeights {
    const __half* input_embed;
    const __half* pos_embed;
    const __half* loop_step_embed;
    const __half* smol_weight_gen;
    const __half* final_ln_gamma;
    const __half* value_head_w;
    const __half* value_head_b;
    const __half* policy_from_w;
    const __half* policy_to_w;
    const __half* policy_promo_w;
    const uint8_t* smol_gen_w_fp8;
    const float* smol_gen_scale_fp8;
    cublasLtMatmulDesc_t smol_gen_desc;
    FinnLayerWeights prelude[FINN_MAX_PRELUDE];
    FinnLayerWeights loop_layers[FINN_MAX_LOOP];
    FinnLayerWeights coda[FINN_MAX_CODA];
};

struct FinnFp8GemmPlan {
    cublasLtMatrixLayout_t a_desc;
    cublasLtMatrixLayout_t b_desc;
    cublasLtMatrixLayout_t c_desc;
    cublasLtMatrixLayout_t d_desc;
    cublasLtMatmulAlgo_t algo;
    bool valid;
};

struct FinnFp8BucketPlans {
    FinnFp8GemmPlan qkv;
    FinnFp8GemmPlan out;
    FinnFp8GemmPlan ffn_gu;
    FinnFp8GemmPlan ffn_dn;
};

struct FinnFp8SmolPlans {
    FinnFp8GemmPlan fc1;
    FinnFp8GemmPlan fc2;
    FinnFp8GemmPlan gen;
};

struct FinnGpuArena {
    uint8_t* d_planes;
    uint32_t* d_slots;
    __half* d_hidden;
    __half* d_norm;
    __half* d_qkv;
    __half* d_attn_out;
    __half* d_ffn_buf;
    __half* d_ffn_gate_up;
    __half* d_smol_comp;
    __half* d_smol_mid;
    __half* d_smol_gen;
    __half* d_smolgen_bias;
    __half* d_pol_from;
    __half* d_pol_to;
    __half* d_ring_cache;
    FinnEvalOut* d_evals;
    float* d_policy;
    FinnPolicyTopK* d_policy_topk;
    cublasHandle_t cublas;
    cublasHandle_t aux_cublas;
    cublasLtHandle_t lt_handle;
    cublasLtHandle_t aux_lt_handle;
    void* d_lt_ws;
    size_t lt_ws_bytes;
    void* d_aux_lt_ws;
    size_t aux_lt_ws_bytes;
    uint8_t* d_fp8_act;
    float* d_act_amax;
    float* d_act_scale;
    const FinnFp8BucketPlans* fp8_buckets;
    uint8_t* d_smol_fp8_act;
    float* d_smol_amax;
    float* d_smol_act_scale;
    const FinnFp8SmolPlans* fp8_smol_buckets;
    uint8_t* d_fp4_act;
    uint8_t* d_fp4_act_sf;
    const FinnFp8BucketPlans* fp4_buckets;
    cudaStream_t aux_stream;
    cudaEvent_t ev_fork;
    cudaEvent_t ev_join;
    uint32_t ring_slots;
    int fp4_mode;
    bool use_fp16_acc;
    bool use_fp8;
    bool use_fused_fp8;
    bool use_fp8_smolgen;
    bool use_ffn_tile;
    bool calibrate_fp8_scales;
};

cudaError_t finn_init_policy_table();

void finn_transpose_f16(
    const __half* src,
    __half* dst,
    int rows,
    int cols,
    cudaStream_t stream
);

void finn_quantize_fp16_to_fp8_e4m3(
    const __half* src,
    uint8_t* dst_fp8,
    float* d_amax,
    float* d_scale,
    int num_elems,
    cudaStream_t stream
);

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
);
#endif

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
    const FinnGpuArena* fp8_arena = nullptr,
    const FinnLayerWeights* fp8_layer = nullptr,
    const FinnDeviceWeights* fp8_dev = nullptr,
    int bucket_idx = -1
);

void finn_launch_mha_64x64(
    const __half* qkv,
    const __half* smolgen_bias,
    __half* out,
    int batch,
    int n_heads,
    int d_head,
    cudaStream_t stream,
    float* d_amax_out = nullptr,
    float* d_amax_zero = nullptr,
    uint8_t* out_fp8 = nullptr,
    float* d_act_scale = nullptr
);

void finn_run_tier1_pipeline(
    const FinnCudaConfig& cfg,
    const FinnDeviceWeights& w,
    const FinnGpuArena& arena,
    int batch,
    int bucket_idx,
    cudaStream_t stream
);

void finn_run_tier2_pipeline(
    const FinnCudaConfig& cfg,
    const FinnDeviceWeights& w,
    const FinnGpuArena& arena,
    int batch,
    int bucket_idx,
    cudaStream_t stream
);
#endif

#endif  // FINN_KERNELS_H

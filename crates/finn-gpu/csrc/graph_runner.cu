#include "finn_kernels.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>

namespace {

constexpr int kBuckets[FINN_NUM_BUCKETS] = {1, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512};
constexpr int kMaxBatch = 512;
static_assert(kBuckets[FINN_NUM_BUCKETS - 1] == kMaxBatch, "largest bucket must match kMaxBatch");
constexpr int kPlaneStride = FINN_INPUT_PLANES * FINN_BOARD_SQUARES;

bool should_use_fp16_acc(int dev_id) {
    if (const char* env = std::getenv("FINN_FP16_ACC")) {
        return std::atoi(env) != 0;
    }
    int major = 0;
    int minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_id) == cudaSuccess) {
        const int cc = major * 10 + minor;
        // Consumer Ampere (86) and Ada (89) benefit from FP16-acc TC; Blackwell (120)
        // aligned TMA FP32-acc kernels measured 6-12% faster with higher precision.
        return cc == 86 || cc == 89;
    }
    return false;
}

bool should_use_fp8(int dev_id, const FinnCudaConfig& cfg) {
#if !FINN_HAS_CUDA_FP8
    (void)dev_id;
    (void)cfg;
    return false;
#else
    if ((cfg.d_model % 16) != 0 || (cfg.d_ff % 16) != 0) {
        return false;
    }
    int major = 0;
    int minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_id) != cudaSuccess) {
        return false;
    }
    const int cc = major * 10 + minor;
    if (const char* env = std::getenv("FINN_CUDA_FP8")) {
        return (std::atoi(env) != 0) && (cc >= 89);
    }
    return cc >= 89;
#endif
}

bool should_use_fp8_fast_accum(int dev_id) {
    if (const char* env = std::getenv("FINN_FP8_FAST_ACCUM")) {
        return std::atoi(env) != 0;
    }
    int major = 0;
    int minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_id) == cudaSuccess) {
        const int cc = major * 10 + minor;
        // Ada (89) and Hopper (90) need FAST_ACCUM for peak FP8 TC throughput; Blackwell (100+) does not.
        return cc < 100;
    }
    return true;
}

bool should_use_fused_fp8() {
    if (const char* env = std::getenv("FINN_FP8_FUSED")) {
        return std::atoi(env) != 0;
    }
    if (const char* env = std::getenv("FINN_CUDA_FUSED_FP8")) {
        return std::atoi(env) != 0;
    }
    return true;
}

bool should_use_fp8_smolgen() {
    if (const char* env = std::getenv("FINN_FP8_SMOLGEN")) {
        return std::atoi(env) != 0;
    }
    return false;
}

bool should_use_ffn_tile() {
    if (const char* env = std::getenv("FINN_FFN_TILE")) {
        return std::atoi(env) != 0;
    }
    return true;
}

bool should_autotune_fp8() {
    if (const char* env = std::getenv("FINN_FP8_AUTOTUNE")) {
        return std::atoi(env) != 0;
    }
    return true;
}

int desired_fp4_mode(int dev_id, const FinnCudaConfig& cfg) {
#if !FINN_HAS_CUDA_FP4
    (void)dev_id;
    (void)cfg;
    return 0;
#else
    const char* env = std::getenv("FINN_CUDA_FP4");
    if (!env) {
        return 0;
    }
    const int mode = std::atoi(env);
    if (mode != 1 && mode != 2) {
        return 0;
    }
    if ((cfg.d_model % 64) != 0 || (cfg.d_ff % 64) != 0) {
        return 0;
    }
    int major = 0;
    int minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_id) != cudaSuccess) {
        return 0;
    }
    const int cc = major * 10 + minor;
    return (cc >= 100) ? mode : 0;
#endif
}

struct GpuContext {
    int device_id = 0;
    cudaStream_t stream = nullptr;
    uint8_t* h_planes[2] = {nullptr, nullptr};
    uint32_t* h_slots[2] = {nullptr, nullptr};
    FinnEvalOut* h_evals[2] = {nullptr, nullptr};
    float* h_policy[2] = {nullptr, nullptr};
    FinnPolicyTopK* h_policy_topk[2] = {nullptr, nullptr};
    int stage_idx = 0;
    std::atomic<uint32_t> slot_cursor{0};

    __half* d_weight_slab = nullptr;
    uint8_t* d_fp8_weight_slab = nullptr;
    float* d_fp8_weight_scales = nullptr;
    float* d_fp8_act_scales = nullptr;
    uint8_t* d_fp8_smol_weight_slab = nullptr;
    float* d_fp8_smol_weight_scales = nullptr;
    uint8_t* d_fp4_weight_slab = nullptr;
    uint8_t* d_fp4_weight_sf_slab = nullptr;
    void* d_cublas_ws = nullptr;
    void* d_aux_cublas_ws = nullptr;
    FinnDeviceWeights weights{};
    FinnFp8BucketPlans fp8_buckets[FINN_NUM_BUCKETS] = {};
    FinnFp8SmolPlans fp8_smol_buckets[FINN_NUM_BUCKETS] = {};
    FinnFp8BucketPlans fp4_buckets[FINN_NUM_BUCKETS] = {};
    FinnGpuArena arena{};

    cudaGraphExec_t tier1_graphs[FINN_NUM_BUCKETS] = {};
    cudaGraphExec_t tier2_graphs[FINN_NUM_BUCKETS] = {};
};

int bucket_index_for(int batch_len) {
    for (int i = 0; i < FINN_NUM_BUCKETS; ++i) {
        if (batch_len <= kBuckets[i]) {
            return i;
        }
    }
    return FINN_NUM_BUCKETS - 1;
}

size_t compute_prefix_through_value_b_elems(const FinnCudaConfig& cfg) {
    const size_t d = cfg.d_model;
    const size_t sg = cfg.smolgen_gen_sz;
    const size_t k_steps =
        (cfg.k_tier2 > cfg.k_tier1 ? cfg.k_tier2 : cfg.k_tier1) > 0
            ? static_cast<size_t>(cfg.k_tier2 > cfg.k_tier1 ? cfg.k_tier2 : cfg.k_tier1)
            : 1;
    return (FINN_INPUT_PLANES * d) + (FINN_BOARD_SQUARES * d) + (k_steps * d) +
        (sg * FINN_BOARD_SQUARES * FINN_BOARD_SQUARES) + d + (5 * d) + 5;
}

// Pad after 5-half value_head_b to 128-half (256-byte) boundary so all policy and
// transformer layer weight matrices stay aligned for 128-bit/TMA Tensor Core loads.
size_t compute_value_b_align_pad_elems(const FinnCudaConfig& cfg) {
    const size_t prefix = compute_prefix_through_value_b_elems(cfg);
    return (128 - (prefix & 127)) & 127;
}

size_t compute_weight_slab_elems(const FinnCudaConfig& cfg) {
    const size_t d = cfg.d_model;
    const size_t h = cfg.n_heads;
    const size_t ff = cfg.d_ff;
    const size_t sh = cfg.smolgen_hidden;
    const size_t sg = cfg.smolgen_gen_sz;
    const size_t k_steps =
        (cfg.k_tier2 > cfg.k_tier1 ? cfg.k_tier2 : cfg.k_tier1) > 0
            ? static_cast<size_t>(cfg.k_tier2 > cfg.k_tier1 ? cfg.k_tier2 : cfg.k_tier1)
            : 1;
    const size_t total_layers =
        static_cast<size_t>(cfg.n_prelude) +
        static_cast<size_t>(cfg.n_loop_layers) +
        static_cast<size_t>(cfg.n_coda);
    const size_t per_layer =
        d + (3 * d * d) + (d * d) + (d * 32) + (sh * FINN_BOARD_SQUARES * 32) +
        (h * sg * sh) + d + (ff * d) + (ff * d) + (d * ff);
    const size_t shared =
        (FINN_INPUT_PLANES * d) + (FINN_BOARD_SQUARES * d) + (k_steps * d) +
        (sg * FINN_BOARD_SQUARES * FINN_BOARD_SQUARES) +
        d + (5 * d) + 5 + (FINN_POLICY_DIM * d) + (FINN_POLICY_DIM * d) +
        (3 * FINN_POLICY_DIM);
    return shared + total_layers * per_layer;
}

void bind_weight_views(const FinnCudaConfig& cfg, __half* base, FinnDeviceWeights* out) {
    const size_t d = cfg.d_model;
    const size_t h = cfg.n_heads;
    const size_t ff = cfg.d_ff;
    const size_t sh = cfg.smolgen_hidden;
    const size_t sg = cfg.smolgen_gen_sz;
    const size_t k_steps =
        (cfg.k_tier2 > cfg.k_tier1 ? cfg.k_tier2 : cfg.k_tier1) > 0
            ? static_cast<size_t>(cfg.k_tier2 > cfg.k_tier1 ? cfg.k_tier2 : cfg.k_tier1)
            : 1;
    const size_t align_pad = compute_value_b_align_pad_elems(cfg);

    __half* p = base;
    auto take = [&](size_t n) -> const __half* {
        const __half* ptr = p;
        p += n;
        return ptr;
    };
    auto bind_layer = [&](FinnLayerWeights* layer) {
        layer->ln1_gamma = take(d);
        layer->qkv_w = take(3 * d * d);
        layer->out_w = take(d * d);
        layer->smol_compress = take(d * 32);
        layer->smol_fc1 = take(sh * FINN_BOARD_SQUARES * 32);
        layer->smol_fc2 = take(h * sg * sh);
        layer->ln2_gamma = take(d);
        layer->ffn_gate = take(ff * d);
        layer->ffn_up = take(ff * d);
        layer->ffn_down = take(d * ff);
    };

    out->input_embed = take(FINN_INPUT_PLANES * d);
    out->pos_embed = take(FINN_BOARD_SQUARES * d);
    out->loop_step_embed = take(k_steps * d);
    out->smol_weight_gen = take(sg * FINN_BOARD_SQUARES * FINN_BOARD_SQUARES);
    out->final_ln_gamma = take(d);
    out->value_head_w = take(5 * d);
    out->value_head_b = take(5);
    p += align_pad;
    out->policy_from_w = take(FINN_POLICY_DIM * d);
    out->policy_to_w = take(FINN_POLICY_DIM * d);
    out->policy_promo_w = take(3 * FINN_POLICY_DIM);

    for (uint32_t i = 0; i < cfg.n_prelude; ++i) {
        bind_layer(&out->prelude[i]);
    }
    for (uint32_t i = 0; i < cfg.n_loop_layers; ++i) {
        bind_layer(&out->loop_layers[i]);
    }
    for (uint32_t i = 0; i < cfg.n_coda; ++i) {
        bind_layer(&out->coda[i]);
    }
}

void destroy_fp8_plan(FinnFp8GemmPlan& p) {
    if (p.a_desc) cublasLtMatrixLayoutDestroy(p.a_desc);
    if (p.b_desc) cublasLtMatrixLayoutDestroy(p.b_desc);
    if (p.c_desc) cublasLtMatrixLayoutDestroy(p.c_desc);
    if (p.d_desc) cublasLtMatrixLayoutDestroy(p.d_desc);
    p.a_desc = nullptr;
    p.b_desc = nullptr;
    p.c_desc = nullptr;
    p.d_desc = nullptr;
    p.valid = false;
}

void destroy_fp8_layer(FinnLayerWeights& layer) {
    if (layer.qkv_desc) cublasLtMatmulDescDestroy(layer.qkv_desc);
    if (layer.out_desc) cublasLtMatmulDescDestroy(layer.out_desc);
    if (layer.ffn_gu_desc) cublasLtMatmulDescDestroy(layer.ffn_gu_desc);
    if (layer.ffn_dn_desc) cublasLtMatmulDescDestroy(layer.ffn_dn_desc);
    if (layer.smol_fc1_desc) cublasLtMatmulDescDestroy(layer.smol_fc1_desc);
    if (layer.smol_fc2_desc) cublasLtMatmulDescDestroy(layer.smol_fc2_desc);
    layer.qkv_desc = nullptr;
    layer.out_desc = nullptr;
    layer.ffn_gu_desc = nullptr;
    layer.ffn_dn_desc = nullptr;
    layer.smol_fc1_desc = nullptr;
    layer.smol_fc2_desc = nullptr;
    layer.qkv_w_fp8 = nullptr;
    layer.out_w_fp8 = nullptr;
    layer.ffn_gu_w_fp8 = nullptr;
    layer.ffn_dn_w_fp8 = nullptr;
    layer.qkv_scale_fp8 = nullptr;
    layer.out_scale_fp8 = nullptr;
    layer.ffn_gu_scale_fp8 = nullptr;
    layer.ffn_dn_scale_fp8 = nullptr;
    layer.qkv_act_scale_fp8 = nullptr;
    layer.out_act_scale_fp8 = nullptr;
    layer.ffn_gu_act_scale_fp8 = nullptr;
    layer.ffn_dn_act_scale_fp8 = nullptr;
    layer.smol_fc1_w_fp8 = nullptr;
    layer.smol_fc2_w_fp8 = nullptr;
    layer.smol_fc1_scale_fp8 = nullptr;
    layer.smol_fc2_scale_fp8 = nullptr;
}

void destroy_nvfp4_layer(FinnLayerWeights& layer) {
    if (layer.qkv_desc_fp4) cublasLtMatmulDescDestroy(layer.qkv_desc_fp4);
    if (layer.out_desc_fp4) cublasLtMatmulDescDestroy(layer.out_desc_fp4);
    if (layer.ffn_gu_desc_fp4) cublasLtMatmulDescDestroy(layer.ffn_gu_desc_fp4);
    if (layer.ffn_dn_desc_fp4) cublasLtMatmulDescDestroy(layer.ffn_dn_desc_fp4);
    layer.qkv_desc_fp4 = nullptr;
    layer.out_desc_fp4 = nullptr;
    layer.ffn_gu_desc_fp4 = nullptr;
    layer.ffn_dn_desc_fp4 = nullptr;
    layer.qkv_w_fp4 = nullptr;
    layer.out_w_fp4 = nullptr;
    layer.ffn_gu_w_fp4 = nullptr;
    layer.ffn_dn_w_fp4 = nullptr;
    layer.qkv_sf_fp4 = nullptr;
    layer.out_sf_fp4 = nullptr;
    layer.ffn_gu_sf_fp4 = nullptr;
    layer.ffn_dn_sf_fp4 = nullptr;
    layer.qkv_alpha_fp4 = 0.0f;
    layer.out_alpha_fp4 = 0.0f;
    layer.ffn_gu_alpha_fp4 = 0.0f;
    layer.ffn_dn_alpha_fp4 = 0.0f;
}

void destroy_fp8_smolgen_resources(const FinnCudaConfig& cfg, GpuContext& ctx) {
    for (int i = 0; i < FINN_NUM_BUCKETS; ++i) {
        destroy_fp8_plan(ctx.fp8_smol_buckets[i].fc1);
        destroy_fp8_plan(ctx.fp8_smol_buckets[i].fc2);
        destroy_fp8_plan(ctx.fp8_smol_buckets[i].gen);
    }
    auto clear_layer = [](FinnLayerWeights& layer) {
        if (layer.smol_fc1_desc) cublasLtMatmulDescDestroy(layer.smol_fc1_desc);
        if (layer.smol_fc2_desc) cublasLtMatmulDescDestroy(layer.smol_fc2_desc);
        layer.smol_fc1_desc = nullptr;
        layer.smol_fc2_desc = nullptr;
        layer.smol_fc1_w_fp8 = nullptr;
        layer.smol_fc2_w_fp8 = nullptr;
        layer.smol_fc1_scale_fp8 = nullptr;
        layer.smol_fc2_scale_fp8 = nullptr;
    };
    for (uint32_t i = 0; i < cfg.n_prelude && i < FINN_MAX_PRELUDE; ++i) {
        clear_layer(ctx.weights.prelude[i]);
    }
    for (uint32_t i = 0; i < cfg.n_loop_layers && i < FINN_MAX_LOOP; ++i) {
        clear_layer(ctx.weights.loop_layers[i]);
    }
    for (uint32_t i = 0; i < cfg.n_coda && i < FINN_MAX_CODA; ++i) {
        clear_layer(ctx.weights.coda[i]);
    }
    if (ctx.weights.smol_gen_desc) {
        cublasLtMatmulDescDestroy(ctx.weights.smol_gen_desc);
        ctx.weights.smol_gen_desc = nullptr;
    }
    ctx.weights.smol_gen_w_fp8 = nullptr;
    ctx.weights.smol_gen_scale_fp8 = nullptr;
    if (ctx.arena.d_smol_fp8_act) {
        cudaFree(ctx.arena.d_smol_fp8_act);
        ctx.arena.d_smol_fp8_act = nullptr;
    }
    if (ctx.arena.d_smol_amax) {
        cudaFree(ctx.arena.d_smol_amax);
        ctx.arena.d_smol_amax = nullptr;
    }
    if (ctx.arena.d_smol_act_scale) {
        cudaFree(ctx.arena.d_smol_act_scale);
        ctx.arena.d_smol_act_scale = nullptr;
    }
    if (ctx.d_fp8_smol_weight_slab) {
        cudaFree(ctx.d_fp8_smol_weight_slab);
        ctx.d_fp8_smol_weight_slab = nullptr;
    }
    if (ctx.d_fp8_smol_weight_scales) {
        cudaFree(ctx.d_fp8_smol_weight_scales);
        ctx.d_fp8_smol_weight_scales = nullptr;
    }
    ctx.arena.fp8_smol_buckets = nullptr;
    ctx.arena.use_fp8_smolgen = false;
}

void destroy_fp8_resources(const FinnCudaConfig& cfg, GpuContext& ctx) {
    destroy_fp8_smolgen_resources(cfg, ctx);
    for (int i = 0; i < FINN_NUM_BUCKETS; ++i) {
        destroy_fp8_plan(ctx.fp8_buckets[i].qkv);
        destroy_fp8_plan(ctx.fp8_buckets[i].out);
        destroy_fp8_plan(ctx.fp8_buckets[i].ffn_gu);
        destroy_fp8_plan(ctx.fp8_buckets[i].ffn_dn);
    }
    for (uint32_t i = 0; i < cfg.n_prelude && i < FINN_MAX_PRELUDE; ++i) {
        destroy_fp8_layer(ctx.weights.prelude[i]);
    }
    for (uint32_t i = 0; i < cfg.n_loop_layers && i < FINN_MAX_LOOP; ++i) {
        destroy_fp8_layer(ctx.weights.loop_layers[i]);
    }
    for (uint32_t i = 0; i < cfg.n_coda && i < FINN_MAX_CODA; ++i) {
        destroy_fp8_layer(ctx.weights.coda[i]);
    }
    if (ctx.arena.d_fp8_act) {
        cudaFree(ctx.arena.d_fp8_act);
        ctx.arena.d_fp8_act = nullptr;
    }
    if (ctx.arena.d_act_amax) {
        cudaFree(ctx.arena.d_act_amax);
        ctx.arena.d_act_amax = nullptr;
    }
    if (ctx.arena.d_act_scale) {
        cudaFree(ctx.arena.d_act_scale);
        ctx.arena.d_act_scale = nullptr;
    }
    if (ctx.d_fp8_weight_slab) {
        cudaFree(ctx.d_fp8_weight_slab);
        ctx.d_fp8_weight_slab = nullptr;
    }
    if (ctx.d_fp8_weight_scales) {
        cudaFree(ctx.d_fp8_weight_scales);
        ctx.d_fp8_weight_scales = nullptr;
    }
    if (ctx.d_fp8_act_scales) {
        cudaFree(ctx.d_fp8_act_scales);
        ctx.d_fp8_act_scales = nullptr;
    }
    ctx.arena.fp8_buckets = nullptr;
    ctx.arena.use_fp8 = false;
}

void destroy_nvfp4_resources(const FinnCudaConfig& cfg, GpuContext& ctx) {
    for (int i = 0; i < FINN_NUM_BUCKETS; ++i) {
        destroy_fp8_plan(ctx.fp4_buckets[i].qkv);
        destroy_fp8_plan(ctx.fp4_buckets[i].out);
        destroy_fp8_plan(ctx.fp4_buckets[i].ffn_gu);
        destroy_fp8_plan(ctx.fp4_buckets[i].ffn_dn);
    }
    for (uint32_t i = 0; i < cfg.n_prelude && i < FINN_MAX_PRELUDE; ++i) {
        destroy_nvfp4_layer(ctx.weights.prelude[i]);
    }
    for (uint32_t i = 0; i < cfg.n_loop_layers && i < FINN_MAX_LOOP; ++i) {
        destroy_nvfp4_layer(ctx.weights.loop_layers[i]);
    }
    for (uint32_t i = 0; i < cfg.n_coda && i < FINN_MAX_CODA; ++i) {
        destroy_nvfp4_layer(ctx.weights.coda[i]);
    }
    if (ctx.arena.d_fp4_act) {
        cudaFree(ctx.arena.d_fp4_act);
        ctx.arena.d_fp4_act = nullptr;
    }
    if (ctx.arena.d_fp4_act_sf) {
        cudaFree(ctx.arena.d_fp4_act_sf);
        ctx.arena.d_fp4_act_sf = nullptr;
    }
    if (ctx.d_fp4_weight_slab) {
        cudaFree(ctx.d_fp4_weight_slab);
        ctx.d_fp4_weight_slab = nullptr;
    }
    if (ctx.d_fp4_weight_sf_slab) {
        cudaFree(ctx.d_fp4_weight_sf_slab);
        ctx.d_fp4_weight_sf_slab = nullptr;
    }
    ctx.arena.fp4_buckets = nullptr;
    ctx.arena.fp4_mode = 0;
}

void destroy_lt_handle(GpuContext& ctx) {
    if (ctx.arena.lt_handle) {
        cublasLtDestroy(ctx.arena.lt_handle);
        ctx.arena.lt_handle = nullptr;
    }
    if (ctx.arena.aux_lt_handle) {
        cublasLtDestroy(ctx.arena.aux_lt_handle);
        ctx.arena.aux_lt_handle = nullptr;
    }
    ctx.arena.d_lt_ws = nullptr;
    ctx.arena.lt_ws_bytes = 0;
    ctx.arena.d_aux_lt_ws = nullptr;
    ctx.arena.aux_lt_ws_bytes = 0;
}

bool ensure_lt_handle(GpuContext& ctx, size_t ws_bytes) {
    if (!ctx.arena.lt_handle) {
        if (cublasLtCreate(&ctx.arena.lt_handle) != CUBLAS_STATUS_SUCCESS) {
            ctx.arena.lt_handle = nullptr;
            return false;
        }
    }
    ctx.arena.d_lt_ws = ctx.d_cublas_ws;
    ctx.arena.lt_ws_bytes = ws_bytes;
    return true;
}

#if FINN_HAS_CUDA_FP8
bool create_fp8_layer_desc(
    cublasLtMatmulDesc_t* out_desc,
    const float* a_scale,
    const float* b_scale,
    int8_t fast_accum
) {
    if (cublasLtMatmulDescCreate(out_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
        CUBLAS_STATUS_SUCCESS) {
        *out_desc = nullptr;
        return false;
    }
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    if (cublasLtMatmulDescSetAttribute(
            *out_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            *out_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            *out_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale, sizeof(a_scale)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            *out_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale, sizeof(b_scale)) !=
            CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulDescDestroy(*out_desc);
        *out_desc = nullptr;
        return false;
    }
    (void)cublasLtMatmulDescSetAttribute(
        *out_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)
    );
    return true;
}

bool init_fp8_plan(
    cublasLtHandle_t lt_handle,
    cublasLtMatmulDesc_t sample_desc,
    const uint8_t* sample_a_fp8,
    const uint8_t* sample_b_fp8,
    __half* sample_cd_f16,
    void* d_ws,
    size_t ws_bytes,
    int tokens,
    int in_dim,
    int out_dim,
    bool residual_add,
    bool autotune,
    cudaStream_t stream,
    cudaEvent_t ev_start,
    cudaEvent_t ev_stop,
    FinnFp8GemmPlan* plan
) {
    destroy_fp8_plan(*plan);
    if (cublasLtMatrixLayoutCreate(&plan->a_desc, CUDA_R_8F_E4M3, in_dim, out_dim, in_dim) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan->b_desc, CUDA_R_8F_E4M3, in_dim, tokens, in_dim) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan->c_desc, CUDA_R_16F, out_dim, tokens, out_dim) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan->d_desc, CUDA_R_16F, out_dim, tokens, out_dim) !=
            CUBLAS_STATUS_SUCCESS) {
        destroy_fp8_plan(*plan);
        return false;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        destroy_fp8_plan(*plan);
        return false;
    }
    const uint64_t max_ws = static_cast<uint64_t>(ws_bytes);
    constexpr int kMaxHeur = 8;
    cublasLtMatmulHeuristicResult_t heuristics[kMaxHeur]{};
    int returned = 0;
    const cublasStatus_t st =
        (cublasLtMatmulPreferenceSetAttribute(
             pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) ==
         CUBLAS_STATUS_SUCCESS)
            ? cublasLtMatmulAlgoGetHeuristic(
                  lt_handle,
                  sample_desc,
                  plan->a_desc,
                  plan->b_desc,
                  plan->c_desc,
                  plan->d_desc,
                  pref,
                  kMaxHeur,
                  heuristics,
                  &returned
              )
            : CUBLAS_STATUS_NOT_SUPPORTED;
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
        destroy_fp8_plan(*plan);
        return false;
    }

    int best_idx = 0;
    for (int k = 0; k < returned; ++k) {
        if (heuristics[k].state == CUBLAS_STATUS_SUCCESS) {
            best_idx = k;
            break;
        }
    }

    if (autotune && returned > 1 && sample_a_fp8 != nullptr && sample_b_fp8 != nullptr &&
        sample_cd_f16 != nullptr && ev_start != nullptr && ev_stop != nullptr) {
        const float alpha = 1.0f;
        const float beta = residual_add ? 1.0f : 0.0f;
        bool have_best = false;
        float best_ms = 0.0f;
        for (int k = 0; k < returned; ++k) {
            if (heuristics[k].state != CUBLAS_STATUS_SUCCESS) {
                continue;
            }
            const cublasStatus_t warm_st = cublasLtMatmul(
                lt_handle,
                sample_desc,
                &alpha,
                sample_a_fp8,
                plan->a_desc,
                sample_b_fp8,
                plan->b_desc,
                &beta,
                sample_cd_f16,
                plan->c_desc,
                sample_cd_f16,
                plan->d_desc,
                &heuristics[k].algo,
                d_ws,
                ws_bytes,
                stream
            );
            if (warm_st != CUBLAS_STATUS_SUCCESS) {
                continue;
            }
            if (cudaEventRecord(ev_start, stream) != cudaSuccess) {
                continue;
            }
            bool iter_ok = true;
            for (int it = 0; it < 3; ++it) {
                if (cublasLtMatmul(
                        lt_handle,
                        sample_desc,
                        &alpha,
                        sample_a_fp8,
                        plan->a_desc,
                        sample_b_fp8,
                        plan->b_desc,
                        &beta,
                        sample_cd_f16,
                        plan->c_desc,
                        sample_cd_f16,
                        plan->d_desc,
                        &heuristics[k].algo,
                        d_ws,
                        ws_bytes,
                        stream
                    ) != CUBLAS_STATUS_SUCCESS) {
                    iter_ok = false;
                    break;
                }
            }
            if (!iter_ok || cudaEventRecord(ev_stop, stream) != cudaSuccess ||
                cudaEventSynchronize(ev_stop) != cudaSuccess) {
                continue;
            }
            float elapsed_ms = 0.0f;
            if (cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop) == cudaSuccess &&
                std::isfinite(elapsed_ms) && elapsed_ms >= 0.0f) {
                if (!have_best || elapsed_ms < best_ms) {
                    best_ms = elapsed_ms;
                    best_idx = k;
                    have_best = true;
                }
            }
        }
    }

    plan->algo = heuristics[best_idx].algo;
    plan->valid = true;
    return true;
}

bool init_fp8_smolgen_resources(const FinnCudaConfig& cfg, GpuContext& ctx, size_t aux_ws_bytes) {
    const size_t h = cfg.n_heads;
    const size_t sh = cfg.smolgen_hidden;
    const size_t sg = cfg.smolgen_gen_sz;
    const size_t comp_len = static_cast<size_t>(FINN_BOARD_SQUARES) * 32;
    const size_t head_gen = h * sg;
    const size_t pair_len = static_cast<size_t>(FINN_BOARD_SQUARES) * FINN_BOARD_SQUARES;
    const size_t total_layers =
        static_cast<size_t>(cfg.n_prelude) +
        static_cast<size_t>(cfg.n_loop_layers) +
        static_cast<size_t>(cfg.n_coda);
    if (total_layers == 0 || (sh % 16) != 0 || (sg % 16) != 0 || (head_gen % 16) != 0) {
        return false;
    }

    if (!ctx.arena.aux_lt_handle) {
        if (cublasLtCreate(&ctx.arena.aux_lt_handle) != CUBLAS_STATUS_SUCCESS) {
            ctx.arena.aux_lt_handle = nullptr;
            return false;
        }
    }
    ctx.arena.d_aux_lt_ws = ctx.d_aux_cublas_ws;
    ctx.arena.aux_lt_ws_bytes = aux_ws_bytes;

    const size_t fc1_elems = sh * comp_len;
    const size_t fc2_elems = head_gen * sh;
    const size_t gen_elems = sg * pair_len;
    const size_t total_w_bytes = total_layers * (fc1_elems + fc2_elems) + gen_elems;
    const size_t total_scales = total_layers * 2 + 1;
    size_t max_in = comp_len > sh ? comp_len : sh;
    if (head_gen > max_in) max_in = head_gen;
    const size_t max_act_bytes = static_cast<size_t>(kMaxBatch) * max_in;
    const int8_t fast_accum = should_use_fp8_fast_accum(ctx.device_id) ? 1 : 0;

    __half* d_wgen_t = nullptr;
    if (cudaMalloc(&ctx.d_fp8_smol_weight_slab, total_w_bytes) != cudaSuccess ||
        cudaMalloc(&ctx.d_fp8_smol_weight_scales, total_scales * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx.arena.d_smol_fp8_act, max_act_bytes) != cudaSuccess ||
        cudaMalloc(&ctx.arena.d_smol_amax, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx.arena.d_smol_act_scale, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_wgen_t, gen_elems * sizeof(__half)) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_smol_amax, 0, sizeof(float), ctx.stream) != cudaSuccess) {
        if (d_wgen_t) cudaFree(d_wgen_t);
        destroy_fp8_smolgen_resources(cfg, ctx);
        return false;
    }
    ctx.arena.fp8_smol_buckets = ctx.fp8_smol_buckets;

    uint8_t* w_ptr = ctx.d_fp8_smol_weight_slab;
    float* s_ptr = ctx.d_fp8_smol_weight_scales;
    auto quantize_layer = [&](FinnLayerWeights& layer) -> bool {
        uint8_t* fc1_fp8 = w_ptr;
        w_ptr += fc1_elems;
        float* fc1_sc = s_ptr++;
        uint8_t* fc2_fp8 = w_ptr;
        w_ptr += fc2_elems;
        float* fc2_sc = s_ptr++;

        finn_quantize_fp16_to_fp8_e4m3(
            layer.smol_fc1, fc1_fp8, ctx.arena.d_smol_amax, fc1_sc,
            static_cast<int>(fc1_elems), ctx.stream
        );
        finn_quantize_fp16_to_fp8_e4m3(
            layer.smol_fc2, fc2_fp8, ctx.arena.d_smol_amax, fc2_sc,
            static_cast<int>(fc2_elems), ctx.stream
        );
        layer.smol_fc1_w_fp8 = fc1_fp8;
        layer.smol_fc2_w_fp8 = fc2_fp8;
        layer.smol_fc1_scale_fp8 = fc1_sc;
        layer.smol_fc2_scale_fp8 = fc2_sc;
        return create_fp8_layer_desc(
                   &layer.smol_fc1_desc, fc1_sc, ctx.arena.d_smol_act_scale, fast_accum
               ) &&
               create_fp8_layer_desc(
                   &layer.smol_fc2_desc, fc2_sc, ctx.arena.d_smol_act_scale, fast_accum
               );
    };

    for (uint32_t i = 0; i < cfg.n_prelude; ++i) {
        if (!quantize_layer(ctx.weights.prelude[i])) {
            cudaFree(d_wgen_t);
            destroy_fp8_smolgen_resources(cfg, ctx);
            return false;
        }
    }
    for (uint32_t i = 0; i < cfg.n_loop_layers; ++i) {
        if (!quantize_layer(ctx.weights.loop_layers[i])) {
            cudaFree(d_wgen_t);
            destroy_fp8_smolgen_resources(cfg, ctx);
            return false;
        }
    }
    for (uint32_t i = 0; i < cfg.n_coda; ++i) {
        if (!quantize_layer(ctx.weights.coda[i])) {
            cudaFree(d_wgen_t);
            destroy_fp8_smolgen_resources(cfg, ctx);
            return false;
        }
    }

    // Transpose shared w_gen [sg, 4096] -> [4096, sg] so cuBLASLt FP8 uses TN layout.
    uint8_t* gen_fp8 = w_ptr;
    float* gen_sc = s_ptr;
    finn_transpose_f16(
        ctx.weights.smol_weight_gen, d_wgen_t, static_cast<int>(sg), static_cast<int>(pair_len),
        ctx.stream
    );
    finn_quantize_fp16_to_fp8_e4m3(
        d_wgen_t, gen_fp8, ctx.arena.d_smol_amax, gen_sc, static_cast<int>(gen_elems), ctx.stream
    );
    ctx.weights.smol_gen_w_fp8 = gen_fp8;
    ctx.weights.smol_gen_scale_fp8 = gen_sc;
    if (!create_fp8_layer_desc(
            &ctx.weights.smol_gen_desc, gen_sc, ctx.arena.d_smol_act_scale, fast_accum
        )) {
        cudaFree(d_wgen_t);
        destroy_fp8_smolgen_resources(cfg, ctx);
        return false;
    }

    const float init_scale = 1.0f;
    if (cudaMemsetAsync(ctx.arena.d_smol_amax, 0, sizeof(float), ctx.stream) != cudaSuccess ||
        cudaMemcpyAsync(
            ctx.arena.d_smol_act_scale, &init_scale, sizeof(float), cudaMemcpyHostToDevice, ctx.stream
        ) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_smol_fp8_act, 0, max_act_bytes, ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_smol_mid, 0, static_cast<size_t>(kMaxBatch) * sh * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_smol_gen, 0, static_cast<size_t>(kMaxBatch) * head_gen * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_smolgen_bias, 0, static_cast<size_t>(kMaxBatch) * h * pair_len * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
        cudaFree(d_wgen_t);
        destroy_fp8_smolgen_resources(cfg, ctx);
        return false;
    }
    cudaFree(d_wgen_t);
    d_wgen_t = nullptr;

    const FinnLayerWeights* sample_layer =
        cfg.n_prelude > 0
            ? &ctx.weights.prelude[0]
            : (cfg.n_loop_layers > 0 ? &ctx.weights.loop_layers[0] : &ctx.weights.coda[0]);

    bool any_valid = false;
    for (int i = 0; i < FINN_NUM_BUCKETS; ++i) {
        const int b = kBuckets[i];
        if (init_fp8_plan(
                ctx.arena.aux_lt_handle, sample_layer->smol_fc1_desc, sample_layer->smol_fc1_w_fp8,
                ctx.arena.d_smol_fp8_act, ctx.arena.d_smol_mid, ctx.arena.d_aux_lt_ws, aux_ws_bytes,
                b, static_cast<int>(comp_len), static_cast<int>(sh), false, false, ctx.stream,
                nullptr, nullptr, &ctx.fp8_smol_buckets[i].fc1)) {
            any_valid = true;
        }
        if (init_fp8_plan(
                ctx.arena.aux_lt_handle, sample_layer->smol_fc2_desc, sample_layer->smol_fc2_w_fp8,
                ctx.arena.d_smol_fp8_act, ctx.arena.d_smol_gen, ctx.arena.d_aux_lt_ws, aux_ws_bytes,
                b, static_cast<int>(sh), static_cast<int>(head_gen), false, false, ctx.stream,
                nullptr, nullptr, &ctx.fp8_smol_buckets[i].fc2)) {
            any_valid = true;
        }
        if (init_fp8_plan(
                ctx.arena.aux_lt_handle, ctx.weights.smol_gen_desc, ctx.weights.smol_gen_w_fp8,
                ctx.arena.d_smol_fp8_act, ctx.arena.d_smolgen_bias, ctx.arena.d_aux_lt_ws, aux_ws_bytes,
                b * static_cast<int>(h), static_cast<int>(sg), static_cast<int>(pair_len), false,
                false, ctx.stream, nullptr, nullptr, &ctx.fp8_smol_buckets[i].gen)) {
            any_valid = true;
        }
    }
    if (!any_valid) {
        destroy_fp8_smolgen_resources(cfg, ctx);
        return false;
    }
    ctx.arena.use_fp8_smolgen = true;
    return true;
}

bool init_fp8_resources(const FinnCudaConfig& cfg, GpuContext& ctx, size_t ws_bytes, size_t aux_ws_bytes) {
    const size_t d = cfg.d_model;
    const size_t ff = cfg.d_ff;
    const size_t total_layers =
        static_cast<size_t>(cfg.n_prelude) +
        static_cast<size_t>(cfg.n_loop_layers) +
        static_cast<size_t>(cfg.n_coda);
    if (total_layers == 0 || d == 0 || ff == 0) {
        return false;
    }

    const size_t layer_fp8_bytes = (4 * d * d) + (3 * d * ff);
    const size_t total_fp8_bytes = total_layers * layer_fp8_bytes;
    const size_t total_scales = total_layers * 4;
    const size_t max_tokens = static_cast<size_t>(kMaxBatch) * FINN_BOARD_SQUARES;
    const size_t ffn_max_tokens = ctx.arena.use_ffn_tile
        ? (static_cast<size_t>(kMaxBatch / 2) * FINN_BOARD_SQUARES)
        : max_tokens;
    const size_t act_cap_attn = max_tokens * d;
    const size_t act_cap_ffn = ffn_max_tokens * (d > ff ? d : ff);
    const size_t max_act_bytes = act_cap_attn > act_cap_ffn ? act_cap_attn : act_cap_ffn;
    const int8_t fast_accum = should_use_fp8_fast_accum(ctx.device_id) ? 1 : 0;

    if (!ensure_lt_handle(ctx, ws_bytes) ||
        cudaMalloc(&ctx.d_fp8_weight_slab, total_fp8_bytes) != cudaSuccess ||
        cudaMalloc(&ctx.d_fp8_weight_scales, total_scales * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx.d_fp8_act_scales, total_scales * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx.arena.d_fp8_act, max_act_bytes) != cudaSuccess ||
        cudaMalloc(&ctx.arena.d_act_amax, 2 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx.arena.d_act_scale, sizeof(float)) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_act_amax, 0, 2 * sizeof(float), ctx.stream) != cudaSuccess) {
        destroy_fp8_resources(cfg, ctx);
        return false;
    }
    ctx.arena.fp8_buckets = ctx.fp8_buckets;

    constexpr size_t kMaxLayerScales = (FINN_MAX_PRELUDE + FINN_MAX_LOOP + FINN_MAX_CODA) * 4;
    float h_init_act_scales[kMaxLayerScales];
    for (size_t i = 0; i < total_scales && i < kMaxLayerScales; ++i) {
        h_init_act_scales[i] = 4.0f / 448.0f;
    }
    if (cudaMemcpyAsync(
            ctx.d_fp8_act_scales,
            h_init_act_scales,
            total_scales * sizeof(float),
            cudaMemcpyHostToDevice,
            ctx.stream
        ) != cudaSuccess) {
        destroy_fp8_resources(cfg, ctx);
        return false;
    }

    uint8_t* w_ptr = ctx.d_fp8_weight_slab;
    float* s_ptr = ctx.d_fp8_weight_scales;
    float* a_ptr = ctx.d_fp8_act_scales;
    const bool use_fused = ctx.arena.use_fused_fp8;
    auto quantize_layer = [&](FinnLayerWeights& layer) -> bool {
        auto take_w = [&](size_t n) -> uint8_t* {
            uint8_t* p = w_ptr;
            w_ptr += n;
            return p;
        };
        auto take_s = [&]() -> float* {
            float* s = s_ptr;
            s_ptr += 1;
            return s;
        };
        auto take_a = [&]() -> float* {
            float* a = a_ptr;
            a_ptr += 1;
            return a;
        };

        uint8_t* qkv_fp8 = take_w(3 * d * d);
        float* qkv_sc = take_s();
        float* qkv_act_sc = take_a();
        uint8_t* out_fp8 = take_w(d * d);
        float* out_sc = take_s();
        float* out_act_sc = take_a();
        uint8_t* gu_fp8 = take_w(2 * ff * d);
        float* gu_sc = take_s();
        float* gu_act_sc = take_a();
        uint8_t* dn_fp8 = take_w(d * ff);
        float* dn_sc = take_s();
        float* dn_act_sc = take_a();

        finn_quantize_fp16_to_fp8_e4m3(
            layer.qkv_w, qkv_fp8, ctx.arena.d_act_amax, qkv_sc, static_cast<int>(3 * d * d), ctx.stream
        );
        finn_quantize_fp16_to_fp8_e4m3(
            layer.out_w, out_fp8, ctx.arena.d_act_amax, out_sc, static_cast<int>(d * d), ctx.stream
        );
        finn_quantize_fp16_to_fp8_e4m3(
            layer.ffn_gate, gu_fp8, ctx.arena.d_act_amax, gu_sc, static_cast<int>(2 * ff * d), ctx.stream
        );
        finn_quantize_fp16_to_fp8_e4m3(
            layer.ffn_down, dn_fp8, ctx.arena.d_act_amax, dn_sc, static_cast<int>(d * ff), ctx.stream
        );

        layer.qkv_w_fp8 = qkv_fp8;
        layer.out_w_fp8 = out_fp8;
        layer.ffn_gu_w_fp8 = gu_fp8;
        layer.ffn_dn_w_fp8 = dn_fp8;
        layer.qkv_scale_fp8 = qkv_sc;
        layer.out_scale_fp8 = out_sc;
        layer.ffn_gu_scale_fp8 = gu_sc;
        layer.ffn_dn_scale_fp8 = dn_sc;
        layer.qkv_act_scale_fp8 = qkv_act_sc;
        layer.out_act_scale_fp8 = out_act_sc;
        layer.ffn_gu_act_scale_fp8 = gu_act_sc;
        layer.ffn_dn_act_scale_fp8 = dn_act_sc;

        const float* b_qkv = use_fused ? qkv_act_sc : ctx.arena.d_act_scale;
        const float* b_out = use_fused ? out_act_sc : ctx.arena.d_act_scale;
        const float* b_gu = use_fused ? gu_act_sc : ctx.arena.d_act_scale;
        const float* b_dn = use_fused ? dn_act_sc : ctx.arena.d_act_scale;

        return create_fp8_layer_desc(&layer.qkv_desc, qkv_sc, b_qkv, fast_accum) &&
               create_fp8_layer_desc(&layer.out_desc, out_sc, b_out, fast_accum) &&
               create_fp8_layer_desc(&layer.ffn_gu_desc, gu_sc, b_gu, fast_accum) &&
               create_fp8_layer_desc(&layer.ffn_dn_desc, dn_sc, b_dn, fast_accum);
    };

    for (uint32_t i = 0; i < cfg.n_prelude; ++i) {
        if (!quantize_layer(ctx.weights.prelude[i])) {
            destroy_fp8_resources(cfg, ctx);
            return false;
        }
    }
    for (uint32_t i = 0; i < cfg.n_loop_layers; ++i) {
        if (!quantize_layer(ctx.weights.loop_layers[i])) {
            destroy_fp8_resources(cfg, ctx);
            return false;
        }
    }
    for (uint32_t i = 0; i < cfg.n_coda; ++i) {
        if (!quantize_layer(ctx.weights.coda[i])) {
            destroy_fp8_resources(cfg, ctx);
            return false;
        }
    }

    const bool autotune = should_autotune_fp8();
    const float init_scale = 1.0f;
    if (cudaMemsetAsync(ctx.arena.d_act_amax, 0, 2 * sizeof(float), ctx.stream) != cudaSuccess ||
        cudaMemcpyAsync(
            ctx.arena.d_act_scale, &init_scale, sizeof(float), cudaMemcpyHostToDevice, ctx.stream
        ) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_fp8_act, 0, max_act_bytes, ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_hidden, 0, max_tokens * d * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_qkv, 0, max_tokens * 3 * d * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_ffn_gate_up, 0, ffn_max_tokens * 2 * ff * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
        destroy_fp8_resources(cfg, ctx);
        return false;
    }

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    if (autotune) {
        if (cudaEventCreate(&ev_start) != cudaSuccess || cudaEventCreate(&ev_stop) != cudaSuccess) {
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_stop) cudaEventDestroy(ev_stop);
            destroy_fp8_resources(cfg, ctx);
            return false;
        }
    }

    const FinnLayerWeights* sample_layer =
        cfg.n_prelude > 0
            ? &ctx.weights.prelude[0]
            : (cfg.n_loop_layers > 0 ? &ctx.weights.loop_layers[0] : &ctx.weights.coda[0]);

    bool plans_ok = true;
    for (int i = 0; i < FINN_NUM_BUCKETS; ++i) {
        const int tokens = kBuckets[i] * FINN_BOARD_SQUARES;
        if (!init_fp8_plan(
                ctx.arena.lt_handle, sample_layer->qkv_desc, sample_layer->qkv_w_fp8,
                ctx.arena.d_fp8_act, ctx.arena.d_qkv, ctx.arena.d_lt_ws, ws_bytes, tokens,
                static_cast<int>(d), static_cast<int>(3 * d), false, autotune, ctx.stream,
                ev_start, ev_stop, &ctx.fp8_buckets[i].qkv) ||
            !init_fp8_plan(
                ctx.arena.lt_handle, sample_layer->out_desc, sample_layer->out_w_fp8,
                ctx.arena.d_fp8_act, ctx.arena.d_hidden, ctx.arena.d_lt_ws, ws_bytes, tokens,
                static_cast<int>(d), static_cast<int>(d), true, autotune, ctx.stream,
                ev_start, ev_stop, &ctx.fp8_buckets[i].out)) {
            plans_ok = false;
            break;
        }
        if (static_cast<size_t>(tokens) <= ffn_max_tokens) {
            if (!init_fp8_plan(
                    ctx.arena.lt_handle, sample_layer->ffn_gu_desc, sample_layer->ffn_gu_w_fp8,
                    ctx.arena.d_fp8_act, ctx.arena.d_ffn_gate_up, ctx.arena.d_lt_ws, ws_bytes, tokens,
                    static_cast<int>(d), static_cast<int>(2 * ff), false, autotune, ctx.stream,
                    ev_start, ev_stop, &ctx.fp8_buckets[i].ffn_gu) ||
                !init_fp8_plan(
                    ctx.arena.lt_handle, sample_layer->ffn_dn_desc, sample_layer->ffn_dn_w_fp8,
                    ctx.arena.d_fp8_act, ctx.arena.d_hidden, ctx.arena.d_lt_ws, ws_bytes, tokens,
                    static_cast<int>(ff), static_cast<int>(d), true, autotune, ctx.stream,
                    ev_start, ev_stop, &ctx.fp8_buckets[i].ffn_dn)) {
                plans_ok = false;
                break;
            }
        }
    }

    if (ev_start) cudaEventDestroy(ev_start);
    if (ev_stop) cudaEventDestroy(ev_stop);
    if (!plans_ok) {
        destroy_fp8_resources(cfg, ctx);
        return false;
    }

    if (cudaMemsetAsync(ctx.arena.d_act_amax, 0, 2 * sizeof(float), ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_hidden, 0, max_tokens * d * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_qkv, 0, max_tokens * 3 * d * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_ffn_gate_up, 0, ffn_max_tokens * 2 * ff * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
        destroy_fp8_resources(cfg, ctx);
        return false;
    }

    ctx.arena.use_fp8 = true;
    if (should_use_fp8_smolgen()) {
        (void)init_fp8_smolgen_resources(cfg, ctx, aux_ws_bytes);
    }
    return true;
}
#endif

#if FINN_HAS_CUDA_FP4
constexpr size_t align256_sz(size_t n) {
    return (n + 255) & ~static_cast<size_t>(255);
}

constexpr size_t nvfp4_sf_bytes(size_t rows, size_t cols) {
    const size_t num_col_blks = cols >> 4;
    const size_t padded_outer = (rows + 127) & ~static_cast<size_t>(127);
    const size_t padded_inner = (num_col_blks + 3) & ~static_cast<size_t>(3);
    return padded_outer * padded_inner;
}

bool create_nvfp4_layer_desc(
    cublasLtMatmulDesc_t* out_desc,
    const uint8_t* w_sf,
    const uint8_t* act_sf
) {
    if (cublasLtMatmulDescCreate(out_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
        CUBLAS_STATUS_SUCCESS) {
        *out_desc = nullptr;
        return false;
    }
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t sc_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    if (cublasLtMatmulDescSetAttribute(
            *out_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            *out_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            *out_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc_mode, sizeof(sc_mode)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            *out_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc_mode, sizeof(sc_mode)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            *out_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf, sizeof(w_sf)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            *out_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &act_sf, sizeof(act_sf)) !=
            CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulDescDestroy(*out_desc);
        *out_desc = nullptr;
        return false;
    }
    return true;
}

bool init_nvfp4_plan(
    cublasLtHandle_t lt_handle,
    cublasLtMatmulDesc_t sample_desc,
    const uint8_t* sample_a_fp4,
    const uint8_t* sample_b_fp4,
    float sample_alpha,
    __half* sample_cd_f16,
    void* d_ws,
    size_t ws_bytes,
    int tokens,
    int in_dim,
    int out_dim,
    bool residual_add,
    bool autotune,
    cudaStream_t stream,
    cudaEvent_t ev_start,
    cudaEvent_t ev_stop,
    FinnFp8GemmPlan* plan
) {
    destroy_fp8_plan(*plan);
    if (cublasLtMatrixLayoutCreate(&plan->a_desc, CUDA_R_4F_E2M1, in_dim, out_dim, in_dim) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan->b_desc, CUDA_R_4F_E2M1, in_dim, tokens, in_dim) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan->c_desc, CUDA_R_16F, out_dim, tokens, out_dim) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan->d_desc, CUDA_R_16F, out_dim, tokens, out_dim) !=
            CUBLAS_STATUS_SUCCESS) {
        destroy_fp8_plan(*plan);
        return false;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        destroy_fp8_plan(*plan);
        return false;
    }
    const uint64_t max_ws = static_cast<uint64_t>(ws_bytes);
    constexpr int kMaxHeur = 8;
    cublasLtMatmulHeuristicResult_t heuristics[kMaxHeur]{};
    int returned = 0;
    const cublasStatus_t st =
        (cublasLtMatmulPreferenceSetAttribute(
             pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) ==
         CUBLAS_STATUS_SUCCESS)
            ? cublasLtMatmulAlgoGetHeuristic(
                  lt_handle,
                  sample_desc,
                  plan->a_desc,
                  plan->b_desc,
                  plan->c_desc,
                  plan->d_desc,
                  pref,
                  kMaxHeur,
                  heuristics,
                  &returned
              )
            : CUBLAS_STATUS_NOT_SUPPORTED;
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
        destroy_fp8_plan(*plan);
        return false;
    }

    int best_idx = 0;
    for (int k = 0; k < returned; ++k) {
        if (heuristics[k].state == CUBLAS_STATUS_SUCCESS) {
            best_idx = k;
            break;
        }
    }

    if (autotune && returned > 1 && sample_a_fp4 != nullptr && sample_b_fp4 != nullptr &&
        sample_cd_f16 != nullptr && ev_start != nullptr && ev_stop != nullptr) {
        const float alpha = sample_alpha;
        const float beta = residual_add ? 1.0f : 0.0f;
        bool have_best = false;
        float best_ms = 0.0f;
        for (int k = 0; k < returned; ++k) {
            if (heuristics[k].state != CUBLAS_STATUS_SUCCESS) {
                continue;
            }
            const cublasStatus_t warm_st = cublasLtMatmul(
                lt_handle,
                sample_desc,
                &alpha,
                sample_a_fp4,
                plan->a_desc,
                sample_b_fp4,
                plan->b_desc,
                &beta,
                sample_cd_f16,
                plan->c_desc,
                sample_cd_f16,
                plan->d_desc,
                &heuristics[k].algo,
                d_ws,
                ws_bytes,
                stream
            );
            if (warm_st != CUBLAS_STATUS_SUCCESS) {
                continue;
            }
            if (cudaEventRecord(ev_start, stream) != cudaSuccess) {
                continue;
            }
            bool iter_ok = true;
            for (int it = 0; it < 3; ++it) {
                if (cublasLtMatmul(
                        lt_handle,
                        sample_desc,
                        &alpha,
                        sample_a_fp4,
                        plan->a_desc,
                        sample_b_fp4,
                        plan->b_desc,
                        &beta,
                        sample_cd_f16,
                        plan->c_desc,
                        sample_cd_f16,
                        plan->d_desc,
                        &heuristics[k].algo,
                        d_ws,
                        ws_bytes,
                        stream
                    ) != CUBLAS_STATUS_SUCCESS) {
                    iter_ok = false;
                    break;
                }
            }
            if (!iter_ok || cudaEventRecord(ev_stop, stream) != cudaSuccess ||
                cudaEventSynchronize(ev_stop) != cudaSuccess) {
                continue;
            }
            float elapsed_ms = 0.0f;
            if (cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop) == cudaSuccess &&
                std::isfinite(elapsed_ms) && elapsed_ms >= 0.0f) {
                if (!have_best || elapsed_ms < best_ms) {
                    best_ms = elapsed_ms;
                    best_idx = k;
                    have_best = true;
                }
            }
        }
    }

    plan->algo = heuristics[best_idx].algo;
    plan->valid = true;
    return true;
}

bool init_nvfp4_resources(const FinnCudaConfig& cfg, GpuContext& ctx, size_t ws_bytes, int mode) {
    const size_t d = cfg.d_model;
    const size_t ff = cfg.d_ff;
    const size_t total_layers =
        static_cast<size_t>(cfg.n_prelude) +
        static_cast<size_t>(cfg.n_loop_layers) +
        static_cast<size_t>(cfg.n_coda);
    if (total_layers == 0 || d == 0 || ff == 0 || (d % 64) != 0 || (ff % 64) != 0 ||
        (mode != 1 && mode != 2)) {
        return false;
    }

    const bool all_layers = (mode == 1);
    const size_t qkv_w_b = align256_sz((3 * d * d) / 2);
    const size_t qkv_sf_b = align256_sz(nvfp4_sf_bytes(3 * d, d));
    const size_t out_w_b = align256_sz((d * d) / 2);
    const size_t out_sf_b = align256_sz(nvfp4_sf_bytes(d, d));
    const size_t gu_w_b = align256_sz((2 * ff * d) / 2);
    const size_t gu_sf_b = align256_sz(nvfp4_sf_bytes(2 * ff, d));
    const size_t dn_w_b = align256_sz((d * ff) / 2);
    const size_t dn_sf_b = align256_sz(nvfp4_sf_bytes(d, ff));

    const size_t per_layer_w = (all_layers ? (qkv_w_b + out_w_b) : 0) + gu_w_b + dn_w_b;
    const size_t per_layer_sf = (all_layers ? (qkv_sf_b + out_sf_b) : 0) + gu_sf_b + dn_sf_b;
    const size_t max_tokens = static_cast<size_t>(kMaxBatch) * FINN_BOARD_SQUARES;
    const size_t ffn_max_tokens = ctx.arena.use_ffn_tile
        ? (static_cast<size_t>(kMaxBatch / 2) * FINN_BOARD_SQUARES)
        : max_tokens;
    const size_t max_in = d > ff ? d : ff;
    const size_t act_w_bytes = (max_tokens * max_in) / 2;
    const size_t act_sf_bytes = nvfp4_sf_bytes(max_tokens, max_in);

    float* d_init_amax = nullptr;
    if (!ensure_lt_handle(ctx, ws_bytes) ||
        cudaMalloc(&ctx.d_fp4_weight_slab, total_layers * per_layer_w) != cudaSuccess ||
        cudaMalloc(&ctx.d_fp4_weight_sf_slab, total_layers * per_layer_sf) != cudaSuccess ||
        cudaMalloc(&ctx.arena.d_fp4_act, act_w_bytes) != cudaSuccess ||
        cudaMalloc(&ctx.arena.d_fp4_act_sf, act_sf_bytes) != cudaSuccess ||
        cudaMalloc(&d_init_amax, sizeof(float)) != cudaSuccess) {
        if (d_init_amax) cudaFree(d_init_amax);
        destroy_nvfp4_resources(cfg, ctx);
        return false;
    }
    ctx.arena.fp4_buckets = ctx.fp4_buckets;

    uint8_t* w_ptr = ctx.d_fp4_weight_slab;
    uint8_t* sf_ptr = ctx.d_fp4_weight_sf_slab;
    auto quantize_layer = [&](FinnLayerWeights& layer) -> bool {
        auto take_w = [&](size_t n) -> uint8_t* {
            uint8_t* p = w_ptr;
            w_ptr += n;
            return p;
        };
        auto take_sf = [&](size_t n) -> uint8_t* {
            uint8_t* s = sf_ptr;
            sf_ptr += n;
            return s;
        };

        if (all_layers) {
            uint8_t* qkv_fp4 = take_w(qkv_w_b);
            uint8_t* qkv_sf = take_sf(qkv_sf_b);
            float g_qkv = 0.0f;
            finn_quantize_fp16_to_nvfp4_4over6(
                layer.qkv_w, qkv_fp4, qkv_sf, d_init_amax, &g_qkv,
                static_cast<int>(3 * d), static_cast<int>(d), ctx.stream
            );
            layer.qkv_w_fp4 = qkv_fp4;
            layer.qkv_sf_fp4 = qkv_sf;
            layer.qkv_alpha_fp4 = g_qkv * FINN_NVFP4_ACT_GLOBAL_SCALE;
            if (!create_nvfp4_layer_desc(&layer.qkv_desc_fp4, qkv_sf, ctx.arena.d_fp4_act_sf)) {
                return false;
            }

            uint8_t* out_fp4 = take_w(out_w_b);
            uint8_t* out_sf = take_sf(out_sf_b);
            float g_out = 0.0f;
            finn_quantize_fp16_to_nvfp4_4over6(
                layer.out_w, out_fp4, out_sf, d_init_amax, &g_out,
                static_cast<int>(d), static_cast<int>(d), ctx.stream
            );
            layer.out_w_fp4 = out_fp4;
            layer.out_sf_fp4 = out_sf;
            layer.out_alpha_fp4 = g_out * FINN_NVFP4_ACT_GLOBAL_SCALE;
            if (!create_nvfp4_layer_desc(&layer.out_desc_fp4, out_sf, ctx.arena.d_fp4_act_sf)) {
                return false;
            }
        }

        uint8_t* gu_fp4 = take_w(gu_w_b);
        uint8_t* gu_sf = take_sf(gu_sf_b);
        float g_gu = 0.0f;
        finn_quantize_fp16_to_nvfp4_4over6(
            layer.ffn_gate, gu_fp4, gu_sf, d_init_amax, &g_gu,
            static_cast<int>(2 * ff), static_cast<int>(d), ctx.stream
        );
        layer.ffn_gu_w_fp4 = gu_fp4;
        layer.ffn_gu_sf_fp4 = gu_sf;
        layer.ffn_gu_alpha_fp4 = g_gu * FINN_NVFP4_ACT_GLOBAL_SCALE;
        if (!create_nvfp4_layer_desc(&layer.ffn_gu_desc_fp4, gu_sf, ctx.arena.d_fp4_act_sf)) {
            return false;
        }

        uint8_t* dn_fp4 = take_w(dn_w_b);
        uint8_t* dn_sf = take_sf(dn_sf_b);
        float g_dn = 0.0f;
        finn_quantize_fp16_to_nvfp4_4over6(
            layer.ffn_down, dn_fp4, dn_sf, d_init_amax, &g_dn,
            static_cast<int>(d), static_cast<int>(ff), ctx.stream
        );
        layer.ffn_dn_w_fp4 = dn_fp4;
        layer.ffn_dn_sf_fp4 = dn_sf;
        layer.ffn_dn_alpha_fp4 = g_dn * FINN_NVFP4_ACT_GLOBAL_SCALE;
        return create_nvfp4_layer_desc(&layer.ffn_dn_desc_fp4, dn_sf, ctx.arena.d_fp4_act_sf);
    };

    for (uint32_t i = 0; i < cfg.n_prelude; ++i) {
        if (!quantize_layer(ctx.weights.prelude[i])) {
            cudaFree(d_init_amax);
            destroy_nvfp4_resources(cfg, ctx);
            return false;
        }
    }
    for (uint32_t i = 0; i < cfg.n_loop_layers; ++i) {
        if (!quantize_layer(ctx.weights.loop_layers[i])) {
            cudaFree(d_init_amax);
            destroy_nvfp4_resources(cfg, ctx);
            return false;
        }
    }
    for (uint32_t i = 0; i < cfg.n_coda; ++i) {
        if (!quantize_layer(ctx.weights.coda[i])) {
            cudaFree(d_init_amax);
            destroy_nvfp4_resources(cfg, ctx);
            return false;
        }
    }
    cudaFree(d_init_amax);
    d_init_amax = nullptr;

    const bool autotune = should_autotune_fp8();
    if (cudaMemsetAsync(ctx.arena.d_fp4_act, 0, act_w_bytes, ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_fp4_act_sf, 0, act_sf_bytes, ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_hidden, 0, max_tokens * d * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_qkv, 0, max_tokens * 3 * d * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_ffn_gate_up, 0, ffn_max_tokens * 2 * ff * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
        destroy_nvfp4_resources(cfg, ctx);
        return false;
    }

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    if (autotune) {
        if (cudaEventCreate(&ev_start) != cudaSuccess || cudaEventCreate(&ev_stop) != cudaSuccess) {
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_stop) cudaEventDestroy(ev_stop);
            destroy_nvfp4_resources(cfg, ctx);
            return false;
        }
    }

    const FinnLayerWeights* sample_layer =
        cfg.n_prelude > 0
            ? &ctx.weights.prelude[0]
            : (cfg.n_loop_layers > 0 ? &ctx.weights.loop_layers[0] : &ctx.weights.coda[0]);

    bool plans_ok = true;
    for (int i = 0; i < FINN_NUM_BUCKETS; ++i) {
        const int tokens = kBuckets[i] * FINN_BOARD_SQUARES;
        if (all_layers) {
            if (!init_nvfp4_plan(
                    ctx.arena.lt_handle, sample_layer->qkv_desc_fp4, sample_layer->qkv_w_fp4,
                    ctx.arena.d_fp4_act, sample_layer->qkv_alpha_fp4, ctx.arena.d_qkv,
                    ctx.arena.d_lt_ws, ws_bytes, tokens, static_cast<int>(d),
                    static_cast<int>(3 * d), false, autotune, ctx.stream, ev_start, ev_stop,
                    &ctx.fp4_buckets[i].qkv) ||
                !init_nvfp4_plan(
                    ctx.arena.lt_handle, sample_layer->out_desc_fp4, sample_layer->out_w_fp4,
                    ctx.arena.d_fp4_act, sample_layer->out_alpha_fp4, ctx.arena.d_hidden,
                    ctx.arena.d_lt_ws, ws_bytes, tokens, static_cast<int>(d), static_cast<int>(d),
                    true, autotune, ctx.stream, ev_start, ev_stop, &ctx.fp4_buckets[i].out)) {
                plans_ok = false;
                break;
            }
        }
        if (static_cast<size_t>(tokens) <= ffn_max_tokens) {
            if (!init_nvfp4_plan(
                    ctx.arena.lt_handle, sample_layer->ffn_gu_desc_fp4, sample_layer->ffn_gu_w_fp4,
                    ctx.arena.d_fp4_act, sample_layer->ffn_gu_alpha_fp4, ctx.arena.d_ffn_gate_up,
                    ctx.arena.d_lt_ws, ws_bytes, tokens, static_cast<int>(d), static_cast<int>(2 * ff),
                    false, autotune, ctx.stream, ev_start, ev_stop, &ctx.fp4_buckets[i].ffn_gu) ||
                !init_nvfp4_plan(
                    ctx.arena.lt_handle, sample_layer->ffn_dn_desc_fp4, sample_layer->ffn_dn_w_fp4,
                    ctx.arena.d_fp4_act, sample_layer->ffn_dn_alpha_fp4, ctx.arena.d_hidden,
                    ctx.arena.d_lt_ws, ws_bytes, tokens, static_cast<int>(ff), static_cast<int>(d),
                    true, autotune, ctx.stream, ev_start, ev_stop, &ctx.fp4_buckets[i].ffn_dn)) {
                plans_ok = false;
                break;
            }
        }
    }

    if (ev_start) cudaEventDestroy(ev_start);
    if (ev_stop) cudaEventDestroy(ev_stop);
    if (!plans_ok) {
        destroy_nvfp4_resources(cfg, ctx);
        return false;
    }

    if (cudaMemsetAsync(ctx.arena.d_fp4_act, 0, act_w_bytes, ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_fp4_act_sf, 0, act_sf_bytes, ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_hidden, 0, max_tokens * d * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_qkv, 0, max_tokens * 3 * d * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaMemsetAsync(ctx.arena.d_ffn_gate_up, 0, ffn_max_tokens * 2 * ff * sizeof(__half), ctx.stream) != cudaSuccess ||
        cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
        destroy_nvfp4_resources(cfg, ctx);
        return false;
    }

    ctx.arena.fp4_mode = mode;
    return true;
}
#endif

void destroy_gpu_context(const FinnCudaConfig& cfg, GpuContext& ctx) {
    cudaSetDevice(ctx.device_id);
    for (int i = 0; i < FINN_NUM_BUCKETS; ++i) {
        if (ctx.tier1_graphs[i]) {
            cudaGraphExecDestroy(ctx.tier1_graphs[i]);
            ctx.tier1_graphs[i] = nullptr;
        }
        if (ctx.tier2_graphs[i]) {
            cudaGraphExecDestroy(ctx.tier2_graphs[i]);
            ctx.tier2_graphs[i] = nullptr;
        }
    }
    destroy_fp8_resources(cfg, ctx);
    destroy_nvfp4_resources(cfg, ctx);
    destroy_lt_handle(ctx);
    for (int i = 0; i < 2; ++i) {
        if (ctx.h_planes[i]) cudaFreeHost(ctx.h_planes[i]);
        if (ctx.h_slots[i]) cudaFreeHost(ctx.h_slots[i]);
        if (ctx.h_evals[i]) cudaFreeHost(ctx.h_evals[i]);
        if (ctx.h_policy[i]) cudaFreeHost(ctx.h_policy[i]);
        if (ctx.h_policy_topk[i]) cudaFreeHost(ctx.h_policy_topk[i]);
        ctx.h_planes[i] = nullptr;
        ctx.h_slots[i] = nullptr;
        ctx.h_evals[i] = nullptr;
        ctx.h_policy[i] = nullptr;
        ctx.h_policy_topk[i] = nullptr;
    }
    cudaFree(ctx.arena.d_planes);
    cudaFree(ctx.arena.d_slots);
    cudaFree(ctx.arena.d_hidden);
    cudaFree(ctx.arena.d_norm);
    cudaFree(ctx.arena.d_qkv);
    cudaFree(ctx.arena.d_attn_out);
    cudaFree(ctx.arena.d_ffn_buf);
    cudaFree(ctx.arena.d_ffn_gate_up);
    cudaFree(ctx.arena.d_smol_comp);
    cudaFree(ctx.arena.d_smol_mid);
    cudaFree(ctx.arena.d_smol_gen);
    cudaFree(ctx.arena.d_smolgen_bias);
    cudaFree(ctx.arena.d_pol_from);
    cudaFree(ctx.arena.d_pol_to);
    cudaFree(ctx.arena.d_ring_cache);
    cudaFree(ctx.arena.d_evals);
    cudaFree(ctx.arena.d_policy);
    cudaFree(ctx.arena.d_policy_topk);
    cudaFree(ctx.d_weight_slab);
    cudaFree(ctx.d_cublas_ws);
    ctx.d_cublas_ws = nullptr;
    cudaFree(ctx.d_aux_cublas_ws);
    ctx.d_aux_cublas_ws = nullptr;
    if (ctx.arena.cublas) {
        cublasDestroy(ctx.arena.cublas);
        ctx.arena.cublas = nullptr;
    }
    if (ctx.arena.aux_cublas) {
        cublasDestroy(ctx.arena.aux_cublas);
        ctx.arena.aux_cublas = nullptr;
    }
    if (ctx.arena.ev_fork) {
        cudaEventDestroy(ctx.arena.ev_fork);
        ctx.arena.ev_fork = nullptr;
    }
    if (ctx.arena.ev_join) {
        cudaEventDestroy(ctx.arena.ev_join);
        ctx.arena.ev_join = nullptr;
    }
    if (ctx.stream) {
        cudaStreamDestroy(ctx.stream);
        ctx.stream = nullptr;
    }
    if (ctx.arena.aux_stream) {
        cudaStreamDestroy(ctx.arena.aux_stream);
        ctx.arena.aux_stream = nullptr;
    }
}

cudaError_t capture_bucket_graphs(const FinnCudaConfig& cfg, GpuContext& ctx) {
    for (int i = 0; i < FINN_NUM_BUCKETS; ++i) {
        const int b = kBuckets[i];
        cudaGraph_t graph = nullptr;

        cudaError_t err = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess) return err;
        finn_run_tier1_pipeline(cfg, ctx.weights, ctx.arena, b, i, ctx.stream);
        err = cudaStreamEndCapture(ctx.stream, &graph);
        if (err != cudaSuccess) return err;
        err = cudaGraphInstantiate(&ctx.tier1_graphs[i], graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (err != cudaSuccess) return err;

        graph = nullptr;
        err = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess) return err;
        finn_run_tier2_pipeline(cfg, ctx.weights, ctx.arena, b, i, ctx.stream);
        err = cudaStreamEndCapture(ctx.stream, &graph);
        if (err != cudaSuccess) return err;
        err = cudaGraphInstantiate(&ctx.tier2_graphs[i], graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

}  // namespace

struct FinnCudaHandle {
    FinnCudaConfig cfg;
    int num_gpus;
    GpuContext gpus[FINN_MAX_GPUS];
};

extern "C" {

int finn_cuda_device_count(int* out_count) {
    if (!out_count) return -1;
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        *out_count = 0;
        return static_cast<int>(err);
    }
    *out_count = count;
    return 0;
}

int finn_cuda_init(
    const FinnCudaConfig* cfg,
    const uint8_t* weight_blob,
    size_t weight_bytes,
    FinnCudaHandle** out_handle
) {
    if (!cfg || !out_handle || cfg->num_gpus == 0 || cfg->num_gpus > FINN_MAX_GPUS) {
        return -1;
    }
    if (cfg->n_heads == 0 || cfg->d_model == 0 || (cfg->d_model % cfg->n_heads) != 0) {
        return -2;
    }
    if (cfg->n_prelude > FINN_MAX_PRELUDE ||
        cfg->n_loop_layers > FINN_MAX_LOOP ||
        cfg->n_coda > FINN_MAX_CODA) {
        return -5;
    }
    if (cfg->smolgen_hidden == 0 || cfg->smolgen_gen_sz == 0) {
        return -6;
    }

    int avail_gpus = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&avail_gpus);
    if (count_err != cudaSuccess || avail_gpus < static_cast<int>(cfg->num_gpus)) {
        return -3;
    }

    auto* handle = new (std::nothrow) FinnCudaHandle();
    if (!handle) return -4;
    handle->cfg = *cfg;
    handle->num_gpus = static_cast<int>(cfg->num_gpus);

    const size_t slab_elems = compute_weight_slab_elems(*cfg);
    const size_t prefix_elems = compute_prefix_through_value_b_elems(*cfg);
    const size_t align_pad = compute_value_b_align_pad_elems(*cfg);
    const size_t slab_bytes = slab_elems * sizeof(__half);
    const size_t device_slab_bytes = (slab_elems + align_pad) * sizeof(__half);
    const size_t prefix_bytes = prefix_elems * sizeof(__half);
    const uint32_t ring_slots = cfg->ring_slots > 0 ? cfg->ring_slots : 4096;

    for (int g = 0; g < handle->num_gpus; ++g) {
        const int dev_id = cfg->gpu_ids[g];
        if (dev_id < 0 || dev_id >= avail_gpus) {
            finn_cuda_destroy(handle);
            return -3;
        }
        GpuContext& ctx = handle->gpus[g];
        ctx.device_id = dev_id;
        ctx.arena.ring_slots = ring_slots;
        ctx.arena.use_fp16_acc = should_use_fp16_acc(dev_id);
        ctx.arena.use_fused_fp8 = should_use_fused_fp8();
        ctx.arena.use_ffn_tile = should_use_ffn_tile();

        cudaError_t err = cudaSetDevice(dev_id);
        if (err == cudaSuccess) err = finn_init_policy_table();
        if (err == cudaSuccess) err = cudaStreamCreateWithFlags(&ctx.stream, cudaStreamNonBlocking);
        if (err == cudaSuccess) {
            err = cudaStreamCreateWithFlags(&ctx.arena.aux_stream, cudaStreamNonBlocking);
        }
        if (err == cudaSuccess) {
            err = cudaEventCreateWithFlags(&ctx.arena.ev_fork, cudaEventDisableTiming);
        }
        if (err == cudaSuccess) {
            err = cudaEventCreateWithFlags(&ctx.arena.ev_join, cudaEventDisableTiming);
        }

        for (int s = 0; s < 2 && err == cudaSuccess; ++s) {
            err = cudaHostAlloc(&ctx.h_planes[s], kMaxBatch * kPlaneStride, cudaHostAllocPortable);
            if (err == cudaSuccess)
                err = cudaHostAlloc(&ctx.h_slots[s], kMaxBatch * sizeof(uint32_t), cudaHostAllocPortable);
            if (err == cudaSuccess)
                err = cudaHostAlloc(&ctx.h_evals[s], kMaxBatch * sizeof(FinnEvalOut), cudaHostAllocPortable);
            if (err == cudaSuccess)
                err = cudaHostAlloc(
                    &ctx.h_policy[s],
                    static_cast<size_t>(kMaxBatch) * FINN_POLICY_SIZE * sizeof(float),
                    cudaHostAllocPortable
                );
            if (err == cudaSuccess)
                err = cudaHostAlloc(
                    &ctx.h_policy_topk[s],
                    static_cast<size_t>(kMaxBatch) * sizeof(FinnPolicyTopK),
                    cudaHostAllocPortable
                );
        }

        const size_t max_tokens = static_cast<size_t>(kMaxBatch) * FINN_BOARD_SQUARES;
        const size_t ffn_max_tokens = ctx.arena.use_ffn_tile
            ? (static_cast<size_t>(kMaxBatch / 2) * FINN_BOARD_SQUARES)
            : max_tokens;
        if (err == cudaSuccess) err = cudaMalloc(&ctx.d_weight_slab, device_slab_bytes);
        if (err == cudaSuccess) err = cudaMemset(ctx.d_weight_slab, 0, device_slab_bytes);
        if (err == cudaSuccess && weight_blob && weight_bytes > 0) {
            const size_t copy_bytes = weight_bytes < slab_bytes ? weight_bytes : slab_bytes;
            const size_t first_copy = copy_bytes < prefix_bytes ? copy_bytes : prefix_bytes;
            err = cudaMemcpy(ctx.d_weight_slab, weight_blob, first_copy, cudaMemcpyHostToDevice);
            if (err == cudaSuccess && copy_bytes > prefix_bytes) {
                err = cudaMemcpy(
                    ctx.d_weight_slab + prefix_elems + align_pad,
                    weight_blob + prefix_bytes,
                    copy_bytes - prefix_bytes,
                    cudaMemcpyHostToDevice
                );
            }
        }

        if (err == cudaSuccess) err = cudaMalloc(&ctx.arena.d_planes, kMaxBatch * kPlaneStride);
        if (err == cudaSuccess) err = cudaMemset(ctx.arena.d_planes, 0, kMaxBatch * kPlaneStride);
        if (err == cudaSuccess) err = cudaMalloc(&ctx.arena.d_slots, kMaxBatch * sizeof(uint32_t));
        if (err == cudaSuccess) err = cudaMalloc(&ctx.arena.d_hidden, max_tokens * cfg->d_model * sizeof(__half));
        if (err == cudaSuccess) err = cudaMalloc(&ctx.arena.d_norm, max_tokens * cfg->d_model * sizeof(__half));
        if (err == cudaSuccess) err = cudaMalloc(&ctx.arena.d_qkv, max_tokens * 3 * cfg->d_model * sizeof(__half));
        if (err == cudaSuccess) err = cudaMalloc(&ctx.arena.d_attn_out, max_tokens * cfg->d_model * sizeof(__half));
        if (err == cudaSuccess) err = cudaMalloc(&ctx.arena.d_ffn_buf, ffn_max_tokens * cfg->d_ff * sizeof(__half));
        if (err == cudaSuccess) {
            err = cudaMalloc(&ctx.arena.d_ffn_gate_up, ffn_max_tokens * 2 * cfg->d_ff * sizeof(__half));
        }
        if (err == cudaSuccess) err = cudaMalloc(&ctx.arena.d_smol_comp, max_tokens * 32 * sizeof(__half));
        if (err == cudaSuccess) err = cudaMalloc(&ctx.arena.d_smol_mid, static_cast<size_t>(kMaxBatch) * cfg->smolgen_hidden * sizeof(__half));
        if (err == cudaSuccess) {
            err = cudaMalloc(
                &ctx.arena.d_smol_gen,
                static_cast<size_t>(kMaxBatch) * cfg->n_heads * cfg->smolgen_gen_sz * sizeof(__half)
            );
        }
        constexpr size_t kCublasWsBytes = 32 * 1024 * 1024;
        if (err == cudaSuccess) err = cudaMalloc(&ctx.d_cublas_ws, kCublasWsBytes);
        constexpr size_t kAuxCublasWsBytes = 16 * 1024 * 1024;
        if (err == cudaSuccess) err = cudaMalloc(&ctx.d_aux_cublas_ws, kAuxCublasWsBytes);
        if (err == cudaSuccess) {
            err = cudaMalloc(
                &ctx.arena.d_smolgen_bias,
                static_cast<size_t>(kMaxBatch) * cfg->n_heads * FINN_BOARD_SQUARES *
                    FINN_BOARD_SQUARES * sizeof(__half)
            );
        }
        if (err == cudaSuccess) {
            err = cudaMalloc(
                &ctx.arena.d_pol_from,
                max_tokens * FINN_POLICY_DIM * sizeof(__half)
            );
        }
        if (err == cudaSuccess) {
            err = cudaMalloc(
                &ctx.arena.d_pol_to,
                max_tokens * FINN_POLICY_DIM * sizeof(__half)
            );
        }
        if (err == cudaSuccess) {
            err = cudaMalloc(
                &ctx.arena.d_ring_cache,
                static_cast<size_t>(ring_slots) * FINN_BOARD_SQUARES * cfg->d_model * sizeof(__half)
            );
        }
        if (err == cudaSuccess) err = cudaMalloc(&ctx.arena.d_evals, kMaxBatch * sizeof(FinnEvalOut));
        if (err == cudaSuccess) {
            err = cudaMalloc(
                &ctx.arena.d_policy,
                static_cast<size_t>(kMaxBatch) * FINN_POLICY_SIZE * sizeof(float)
            );
        }
        if (err == cudaSuccess) {
            err = cudaMalloc(
                &ctx.arena.d_policy_topk,
                static_cast<size_t>(kMaxBatch) * sizeof(FinnPolicyTopK)
            );
        }
        if (err == cudaSuccess) {
            if (cublasCreate(&ctx.arena.cublas) != CUBLAS_STATUS_SUCCESS ||
                cublasSetStream(ctx.arena.cublas, ctx.stream) != CUBLAS_STATUS_SUCCESS ||
                cublasSetMathMode(ctx.arena.cublas, CUBLAS_TENSOR_OP_MATH) != CUBLAS_STATUS_SUCCESS ||
                cublasSetWorkspace(ctx.arena.cublas, ctx.d_cublas_ws, kCublasWsBytes) != CUBLAS_STATUS_SUCCESS ||
                cublasCreate(&ctx.arena.aux_cublas) != CUBLAS_STATUS_SUCCESS ||
                cublasSetStream(ctx.arena.aux_cublas, ctx.arena.aux_stream) != CUBLAS_STATUS_SUCCESS ||
                cublasSetMathMode(ctx.arena.aux_cublas, CUBLAS_TENSOR_OP_MATH) != CUBLAS_STATUS_SUCCESS ||
                cublasSetWorkspace(ctx.arena.aux_cublas, ctx.d_aux_cublas_ws, kAuxCublasWsBytes) !=
                    CUBLAS_STATUS_SUCCESS) {
                err = cudaErrorUnknown;
            }
        }

        if (err == cudaSuccess) {
            bind_weight_views(*cfg, ctx.d_weight_slab, &ctx.weights);
            const int fp4_mode = desired_fp4_mode(dev_id, *cfg);
            bool need_fp8 = (fp4_mode == 0 || fp4_mode == 2);
            if (fp4_mode == 1) {
#if FINN_HAS_CUDA_FP4
                if (!init_nvfp4_resources(*cfg, ctx, kCublasWsBytes, 1)) {
                    need_fp8 = true;
                }
#else
                need_fp8 = true;
#endif
            }
#if FINN_HAS_CUDA_FP8
            if (need_fp8 && should_use_fp8(dev_id, *cfg)) {
                (void)init_fp8_resources(*cfg, ctx, kCublasWsBytes, kAuxCublasWsBytes);
            }
#else
            (void)need_fp8;
#endif
#if FINN_HAS_CUDA_FP4
            if (fp4_mode == 2) {
                (void)init_nvfp4_resources(*cfg, ctx, kCublasWsBytes, 2);
            }
#endif
            // Warm up cuBLAS/cuBLASLt handles and calibrate per-layer fused FP8 activation scales
            // on 8 deterministic chess-like synthetic boards before CUDA graph capture.
            constexpr int kCalibIdx = 2;
            constexpr int kCalibBatch = kBuckets[kCalibIdx];
            std::memset(ctx.h_planes[0], 0, static_cast<size_t>(kCalibBatch) * kPlaneStride);
            for (int b = 0; b < kCalibBatch; ++b) {
                uint8_t* bp = ctx.h_planes[0] + static_cast<size_t>(b) * kPlaneStride;
                for (int p = 0; p < 12; ++p) {
                    const int count = (p % 6 == 0) ? 6 : ((p % 6 == 5) ? 1 : 2);
                    for (int c = 0; c < count; ++c) {
                        const int sq = (p * 5 + c * 11 + b * 7) & 63;
                        bp[p * FINN_BOARD_SQUARES + sq] = 1;
                    }
                }
                for (int cp = 104; cp < 108; ++cp) {
                    if (((b + cp) & 1) == 0) {
                        std::memset(bp + cp * FINN_BOARD_SQUARES, 1, FINN_BOARD_SQUARES);
                    }
                }
                if (b & 1) {
                    std::memset(bp + 108 * FINN_BOARD_SQUARES, 1, FINN_BOARD_SQUARES);
                }
                std::memset(
                    bp + 109 * FINN_BOARD_SQUARES,
                    static_cast<uint8_t>(b * 4),
                    FINN_BOARD_SQUARES
                );
                std::memset(bp + 111 * FINN_BOARD_SQUARES, 1, FINN_BOARD_SQUARES);
                ctx.h_slots[0][b] = static_cast<uint32_t>(b);
            }
            err = cudaMemcpyAsync(
                ctx.arena.d_planes,
                ctx.h_planes[0],
                static_cast<size_t>(kCalibBatch) * kPlaneStride,
                cudaMemcpyHostToDevice,
                ctx.stream
            );
            if (err == cudaSuccess) {
                err = cudaMemcpyAsync(
                    ctx.arena.d_slots,
                    ctx.h_slots[0],
                    static_cast<size_t>(kCalibBatch) * sizeof(uint32_t),
                    cudaMemcpyHostToDevice,
                    ctx.stream
                );
            }
            if (err == cudaSuccess) {
#if FINN_HAS_CUDA_FP8
                if (ctx.arena.use_fused_fp8 && ctx.d_fp8_act_scales != nullptr) {
                    const size_t total_layers =
                        static_cast<size_t>(cfg->n_prelude) +
                        static_cast<size_t>(cfg->n_loop_layers) +
                        static_cast<size_t>(cfg->n_coda);
                    const size_t total_scales = total_layers * 4;
                    constexpr size_t kMaxLayerScales =
                        (FINN_MAX_PRELUDE + FINN_MAX_LOOP + FINN_MAX_CODA) * 4;
                    err = cudaMemsetAsync(
                        ctx.d_fp8_act_scales, 0, total_scales * sizeof(float), ctx.stream
                    );
                    if (err == cudaSuccess) {
                        ctx.arena.calibrate_fp8_scales = true;
                        finn_run_tier1_pipeline(*cfg, ctx.weights, ctx.arena, kCalibBatch, kCalibIdx, ctx.stream);
                        finn_run_tier2_pipeline(*cfg, ctx.weights, ctx.arena, kCalibBatch, kCalibIdx, ctx.stream);
                        ctx.arena.calibrate_fp8_scales = false;
                        float h_scales[kMaxLayerScales];
                        err = cudaMemcpyAsync(
                            h_scales,
                            ctx.d_fp8_act_scales,
                            total_scales * sizeof(float),
                            cudaMemcpyDeviceToHost,
                            ctx.stream
                        );
                        if (err == cudaSuccess) {
                            err = cudaStreamSynchronize(ctx.stream);
                        }
                        if (err == cudaSuccess) {
                            for (size_t i = 0; i < total_scales && i < kMaxLayerScales; ++i) {
                                const float amax = h_scales[i];
                                if (amax > 1e-6f && amax < 65504.0f) {
                                    // 2.5x headroom above peak amax preserves full FP8 E4M3 3-bit mantissa precision
                                    // across 28,000x dynamic range while preventing clipping on hotter boards.
                                    h_scales[i] = fmaxf((amax * 2.5f) / 448.0f, 1.0f / 448.0f);
                                } else {
                                    h_scales[i] = 16.0f / 448.0f;
                                }
                            }
                            err = cudaMemcpyAsync(
                                ctx.d_fp8_act_scales,
                                h_scales,
                                total_scales * sizeof(float),
                                cudaMemcpyHostToDevice,
                                ctx.stream
                            );
                        }
                    }
                }
#endif
                if (err == cudaSuccess) {
                    finn_run_tier1_pipeline(*cfg, ctx.weights, ctx.arena, kCalibBatch, kCalibIdx, ctx.stream);
                    finn_run_tier2_pipeline(*cfg, ctx.weights, ctx.arena, kCalibBatch, kCalibIdx, ctx.stream);
                }
                if (err == cudaSuccess && ctx.arena.d_act_amax) {
                    err = cudaMemsetAsync(ctx.arena.d_act_amax, 0, 2 * sizeof(float), ctx.stream);
                }
                if (err == cudaSuccess && ctx.arena.d_smol_amax) {
                    err = cudaMemsetAsync(ctx.arena.d_smol_amax, 0, sizeof(float), ctx.stream);
                }
                if (err == cudaSuccess) {
                    err = cudaMemsetAsync(
                        ctx.arena.d_planes, 0, static_cast<size_t>(kCalibBatch) * kPlaneStride, ctx.stream
                    );
                }
                if (err == cudaSuccess) {
                    err = cudaStreamSynchronize(ctx.stream);
                }
            }
            if (err == cudaSuccess) {
                err = capture_bucket_graphs(*cfg, ctx);
            }
        }
        if (err != cudaSuccess) {
            finn_cuda_destroy(handle);
            return static_cast<int>(err);
        }
    }

    *out_handle = handle;
    return 0;
}

void finn_cuda_destroy(FinnCudaHandle* handle) {
    if (!handle) return;
    for (int g = 0; g < handle->num_gpus; ++g) {
        destroy_gpu_context(handle->cfg, handle->gpus[g]);
    }
    delete handle;
}

int finn_cuda_eval_tier1(
    FinnCudaHandle* handle,
    int gpu_id,
    const uint8_t* planes,
    int batch_len,
    FinnEvalOut* out_evals,
    float* out_policy
) {
    if (!handle || gpu_id < 0 || gpu_id >= handle->num_gpus || batch_len < 0) return -1;
    if (batch_len == 0) return 0;
    if (!planes || !out_evals || !out_policy) return -1;

    GpuContext& ctx = handle->gpus[gpu_id];
    cudaError_t err = cudaSetDevice(ctx.device_id);
    if (err != cudaSuccess) return static_cast<int>(err);

    auto stage_tier1_chunk = [&](int off, int chunk, int bucket, int buf) {
        std::memcpy(
            ctx.h_planes[buf],
            planes + static_cast<size_t>(off) * kPlaneStride,
            static_cast<size_t>(chunk) * kPlaneStride
        );
        const uint32_t base_slot = ctx.slot_cursor.fetch_add(
            static_cast<uint32_t>(chunk), std::memory_order_relaxed
        );
        for (int i = 0; i < chunk; ++i) {
            ctx.h_slots[buf][i] = base_slot + static_cast<uint32_t>(i);
        }
        for (int i = chunk; i < bucket; ++i) {
            ctx.h_slots[buf][i] = 0xffffffffu;
        }
    };

    int offset = 0;
    int cur_chunk = batch_len < kMaxBatch ? batch_len : kMaxBatch;
    int cur_b_idx = bucket_index_for(cur_chunk);
    int cur_bucket = kBuckets[cur_b_idx];
    int cur_buf = ctx.stage_idx;
    ctx.stage_idx ^= 1;
    stage_tier1_chunk(offset, cur_chunk, cur_bucket, cur_buf);

    int prev_offset = 0;
    int prev_chunk = 0;
    int prev_buf = 0;
    bool has_prev = false;

    while (offset < batch_len) {
        err = cudaMemcpyAsync(
            ctx.arena.d_planes,
            ctx.h_planes[cur_buf],
            static_cast<size_t>(cur_chunk) * kPlaneStride,
            cudaMemcpyHostToDevice,
            ctx.stream
        );
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.arena.d_slots,
                ctx.h_slots[cur_buf],
                static_cast<size_t>(cur_bucket) * sizeof(uint32_t),
                cudaMemcpyHostToDevice,
                ctx.stream
            );
        }
        if (err == cudaSuccess) {
            err = cudaGraphLaunch(ctx.tier1_graphs[cur_b_idx], ctx.stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.h_evals[cur_buf],
                ctx.arena.d_evals,
                static_cast<size_t>(cur_chunk) * sizeof(FinnEvalOut),
                cudaMemcpyDeviceToHost,
                ctx.stream
            );
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.h_policy[cur_buf],
                ctx.arena.d_policy,
                static_cast<size_t>(cur_chunk) * FINN_POLICY_SIZE * sizeof(float),
                cudaMemcpyDeviceToHost,
                ctx.stream
            );
        }
        if (err != cudaSuccess) return static_cast<int>(err);

        // Unpack previous chunk and stage next chunk in the alternate pinned slot while GPU runs.
        if (has_prev) {
            std::memcpy(
                out_evals + prev_offset,
                ctx.h_evals[prev_buf],
                static_cast<size_t>(prev_chunk) * sizeof(FinnEvalOut)
            );
            std::memcpy(
                out_policy + static_cast<size_t>(prev_offset) * FINN_POLICY_SIZE,
                ctx.h_policy[prev_buf],
                static_cast<size_t>(prev_chunk) * FINN_POLICY_SIZE * sizeof(float)
            );
            has_prev = false;
        }

        const int next_offset = offset + cur_chunk;
        int next_chunk = 0;
        int next_b_idx = 0;
        int next_bucket = 0;
        int next_buf = 0;
        if (next_offset < batch_len) {
            next_chunk = (batch_len - next_offset) < kMaxBatch
                ? (batch_len - next_offset)
                : kMaxBatch;
            next_b_idx = bucket_index_for(next_chunk);
            next_bucket = kBuckets[next_b_idx];
            next_buf = ctx.stage_idx;
            ctx.stage_idx ^= 1;
            stage_tier1_chunk(next_offset, next_chunk, next_bucket, next_buf);
        }

        err = cudaStreamSynchronize(ctx.stream);
        if (err != cudaSuccess) return static_cast<int>(err);

        prev_offset = offset;
        prev_chunk = cur_chunk;
        prev_buf = cur_buf;
        has_prev = true;

        offset = next_offset;
        cur_chunk = next_chunk;
        cur_b_idx = next_b_idx;
        cur_bucket = next_bucket;
        cur_buf = next_buf;
    }

    if (has_prev) {
        std::memcpy(
            out_evals + prev_offset,
            ctx.h_evals[prev_buf],
            static_cast<size_t>(prev_chunk) * sizeof(FinnEvalOut)
        );
        std::memcpy(
            out_policy + static_cast<size_t>(prev_offset) * FINN_POLICY_SIZE,
            ctx.h_policy[prev_buf],
            static_cast<size_t>(prev_chunk) * FINN_POLICY_SIZE * sizeof(float)
        );
    }
    return 0;
}

int finn_cuda_eval_tier2(
    FinnCudaHandle* handle,
    int gpu_id,
    const uint32_t* hidden_slots,
    const uint8_t* planes,
    int batch_len,
    FinnEvalOut* out_evals,
    float* out_policy
) {
    if (!handle || gpu_id < 0 || gpu_id >= handle->num_gpus || batch_len < 0) return -1;
    if (batch_len == 0) return 0;
    if (!hidden_slots || !out_evals || !out_policy) return -1;
    (void)planes;

    GpuContext& ctx = handle->gpus[gpu_id];
    cudaError_t err = cudaSetDevice(ctx.device_id);
    if (err != cudaSuccess) return static_cast<int>(err);

    auto stage_tier2_chunk = [&](int off, int chunk, int bucket, int buf) {
        std::memcpy(
            ctx.h_slots[buf],
            hidden_slots + off,
            static_cast<size_t>(chunk) * sizeof(uint32_t)
        );
        const uint32_t pad_slot = hidden_slots[off];
        for (int i = chunk; i < bucket; ++i) {
            ctx.h_slots[buf][i] = pad_slot;
        }
    };

    int offset = 0;
    int cur_chunk = batch_len < kMaxBatch ? batch_len : kMaxBatch;
    int cur_b_idx = bucket_index_for(cur_chunk);
    int cur_bucket = kBuckets[cur_b_idx];
    int cur_buf = ctx.stage_idx;
    ctx.stage_idx ^= 1;
    stage_tier2_chunk(offset, cur_chunk, cur_bucket, cur_buf);

    int prev_offset = 0;
    int prev_chunk = 0;
    int prev_buf = 0;
    bool has_prev = false;

    while (offset < batch_len) {
        err = cudaMemcpyAsync(
            ctx.arena.d_slots,
            ctx.h_slots[cur_buf],
            static_cast<size_t>(cur_bucket) * sizeof(uint32_t),
            cudaMemcpyHostToDevice,
            ctx.stream
        );
        if (err == cudaSuccess) {
            err = cudaGraphLaunch(ctx.tier2_graphs[cur_b_idx], ctx.stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.h_evals[cur_buf],
                ctx.arena.d_evals,
                static_cast<size_t>(cur_chunk) * sizeof(FinnEvalOut),
                cudaMemcpyDeviceToHost,
                ctx.stream
            );
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.h_policy[cur_buf],
                ctx.arena.d_policy,
                static_cast<size_t>(cur_chunk) * FINN_POLICY_SIZE * sizeof(float),
                cudaMemcpyDeviceToHost,
                ctx.stream
            );
        }
        if (err != cudaSuccess) return static_cast<int>(err);

        if (has_prev) {
            std::memcpy(
                out_evals + prev_offset,
                ctx.h_evals[prev_buf],
                static_cast<size_t>(prev_chunk) * sizeof(FinnEvalOut)
            );
            std::memcpy(
                out_policy + static_cast<size_t>(prev_offset) * FINN_POLICY_SIZE,
                ctx.h_policy[prev_buf],
                static_cast<size_t>(prev_chunk) * FINN_POLICY_SIZE * sizeof(float)
            );
            has_prev = false;
        }

        const int next_offset = offset + cur_chunk;
        int next_chunk = 0;
        int next_b_idx = 0;
        int next_bucket = 0;
        int next_buf = 0;
        if (next_offset < batch_len) {
            next_chunk = (batch_len - next_offset) < kMaxBatch
                ? (batch_len - next_offset)
                : kMaxBatch;
            next_b_idx = bucket_index_for(next_chunk);
            next_bucket = kBuckets[next_b_idx];
            next_buf = ctx.stage_idx;
            ctx.stage_idx ^= 1;
            stage_tier2_chunk(next_offset, next_chunk, next_bucket, next_buf);
        }

        err = cudaStreamSynchronize(ctx.stream);
        if (err != cudaSuccess) return static_cast<int>(err);

        prev_offset = offset;
        prev_chunk = cur_chunk;
        prev_buf = cur_buf;
        has_prev = true;

        offset = next_offset;
        cur_chunk = next_chunk;
        cur_b_idx = next_b_idx;
        cur_bucket = next_bucket;
        cur_buf = next_buf;
    }

    if (has_prev) {
        std::memcpy(
            out_evals + prev_offset,
            ctx.h_evals[prev_buf],
            static_cast<size_t>(prev_chunk) * sizeof(FinnEvalOut)
        );
        std::memcpy(
            out_policy + static_cast<size_t>(prev_offset) * FINN_POLICY_SIZE,
            ctx.h_policy[prev_buf],
            static_cast<size_t>(prev_chunk) * FINN_POLICY_SIZE * sizeof(float)
        );
    }
    return 0;
}

int finn_cuda_eval_tier1_topk(
    FinnCudaHandle* handle,
    int gpu_id,
    const uint8_t* planes,
    int batch_len,
    FinnEvalOut* out_evals,
    FinnPolicyTopK* out_topk
) {
    if (!handle || gpu_id < 0 || gpu_id >= handle->num_gpus || batch_len < 0) return -1;
    if (batch_len == 0) return 0;
    if (!planes || !out_evals || !out_topk) return -1;

    GpuContext& ctx = handle->gpus[gpu_id];
    cudaError_t err = cudaSetDevice(ctx.device_id);
    if (err != cudaSuccess) return static_cast<int>(err);

    auto stage_tier1_chunk = [&](int off, int chunk, int bucket, int buf) {
        std::memcpy(
            ctx.h_planes[buf],
            planes + static_cast<size_t>(off) * kPlaneStride,
            static_cast<size_t>(chunk) * kPlaneStride
        );
        const uint32_t base_slot = ctx.slot_cursor.fetch_add(
            static_cast<uint32_t>(chunk), std::memory_order_relaxed
        );
        for (int i = 0; i < chunk; ++i) {
            ctx.h_slots[buf][i] = base_slot + static_cast<uint32_t>(i);
        }
        for (int i = chunk; i < bucket; ++i) {
            ctx.h_slots[buf][i] = 0xffffffffu;
        }
    };

    int offset = 0;
    int cur_chunk = batch_len < kMaxBatch ? batch_len : kMaxBatch;
    int cur_b_idx = bucket_index_for(cur_chunk);
    int cur_bucket = kBuckets[cur_b_idx];
    int cur_buf = ctx.stage_idx;
    ctx.stage_idx ^= 1;
    stage_tier1_chunk(offset, cur_chunk, cur_bucket, cur_buf);

    int prev_offset = 0;
    int prev_chunk = 0;
    int prev_buf = 0;
    bool has_prev = false;

    while (offset < batch_len) {
        err = cudaMemcpyAsync(
            ctx.arena.d_planes,
            ctx.h_planes[cur_buf],
            static_cast<size_t>(cur_chunk) * kPlaneStride,
            cudaMemcpyHostToDevice,
            ctx.stream
        );
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.arena.d_slots,
                ctx.h_slots[cur_buf],
                static_cast<size_t>(cur_bucket) * sizeof(uint32_t),
                cudaMemcpyHostToDevice,
                ctx.stream
            );
        }
        if (err == cudaSuccess) {
            err = cudaGraphLaunch(ctx.tier1_graphs[cur_b_idx], ctx.stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.h_evals[cur_buf],
                ctx.arena.d_evals,
                static_cast<size_t>(cur_chunk) * sizeof(FinnEvalOut),
                cudaMemcpyDeviceToHost,
                ctx.stream
            );
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.h_policy_topk[cur_buf],
                ctx.arena.d_policy_topk,
                static_cast<size_t>(cur_chunk) * sizeof(FinnPolicyTopK),
                cudaMemcpyDeviceToHost,
                ctx.stream
            );
        }
        if (err != cudaSuccess) return static_cast<int>(err);

        if (has_prev) {
            std::memcpy(
                out_evals + prev_offset,
                ctx.h_evals[prev_buf],
                static_cast<size_t>(prev_chunk) * sizeof(FinnEvalOut)
            );
            std::memcpy(
                out_topk + prev_offset,
                ctx.h_policy_topk[prev_buf],
                static_cast<size_t>(prev_chunk) * sizeof(FinnPolicyTopK)
            );
            has_prev = false;
        }

        const int next_offset = offset + cur_chunk;
        int next_chunk = 0;
        int next_b_idx = 0;
        int next_bucket = 0;
        int next_buf = 0;
        if (next_offset < batch_len) {
            next_chunk = (batch_len - next_offset) < kMaxBatch
                ? (batch_len - next_offset)
                : kMaxBatch;
            next_b_idx = bucket_index_for(next_chunk);
            next_bucket = kBuckets[next_b_idx];
            next_buf = ctx.stage_idx;
            ctx.stage_idx ^= 1;
            stage_tier1_chunk(next_offset, next_chunk, next_bucket, next_buf);
        }

        err = cudaStreamSynchronize(ctx.stream);
        if (err != cudaSuccess) return static_cast<int>(err);

        prev_offset = offset;
        prev_chunk = cur_chunk;
        prev_buf = cur_buf;
        has_prev = true;

        offset = next_offset;
        cur_chunk = next_chunk;
        cur_b_idx = next_b_idx;
        cur_bucket = next_bucket;
        cur_buf = next_buf;
    }

    if (has_prev) {
        std::memcpy(
            out_evals + prev_offset,
            ctx.h_evals[prev_buf],
            static_cast<size_t>(prev_chunk) * sizeof(FinnEvalOut)
        );
        std::memcpy(
            out_topk + prev_offset,
            ctx.h_policy_topk[prev_buf],
            static_cast<size_t>(prev_chunk) * sizeof(FinnPolicyTopK)
        );
    }
    return 0;
}

int finn_cuda_eval_tier2_topk(
    FinnCudaHandle* handle,
    int gpu_id,
    const uint32_t* hidden_slots,
    const uint8_t* planes,
    int batch_len,
    FinnEvalOut* out_evals,
    FinnPolicyTopK* out_topk
) {
    if (!handle || gpu_id < 0 || gpu_id >= handle->num_gpus || batch_len < 0) return -1;
    if (batch_len == 0) return 0;
    if (!hidden_slots || !out_evals || !out_topk) return -1;
    (void)planes;

    GpuContext& ctx = handle->gpus[gpu_id];
    cudaError_t err = cudaSetDevice(ctx.device_id);
    if (err != cudaSuccess) return static_cast<int>(err);

    auto stage_tier2_chunk = [&](int off, int chunk, int bucket, int buf) {
        std::memcpy(
            ctx.h_slots[buf],
            hidden_slots + off,
            static_cast<size_t>(chunk) * sizeof(uint32_t)
        );
        const uint32_t pad_slot = hidden_slots[off];
        for (int i = chunk; i < bucket; ++i) {
            ctx.h_slots[buf][i] = pad_slot;
        }
    };

    int offset = 0;
    int cur_chunk = batch_len < kMaxBatch ? batch_len : kMaxBatch;
    int cur_b_idx = bucket_index_for(cur_chunk);
    int cur_bucket = kBuckets[cur_b_idx];
    int cur_buf = ctx.stage_idx;
    ctx.stage_idx ^= 1;
    stage_tier2_chunk(offset, cur_chunk, cur_bucket, cur_buf);

    int prev_offset = 0;
    int prev_chunk = 0;
    int prev_buf = 0;
    bool has_prev = false;

    while (offset < batch_len) {
        err = cudaMemcpyAsync(
            ctx.arena.d_slots,
            ctx.h_slots[cur_buf],
            static_cast<size_t>(cur_bucket) * sizeof(uint32_t),
            cudaMemcpyHostToDevice,
            ctx.stream
        );
        if (err == cudaSuccess) {
            err = cudaGraphLaunch(ctx.tier2_graphs[cur_b_idx], ctx.stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.h_evals[cur_buf],
                ctx.arena.d_evals,
                static_cast<size_t>(cur_chunk) * sizeof(FinnEvalOut),
                cudaMemcpyDeviceToHost,
                ctx.stream
            );
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.h_policy_topk[cur_buf],
                ctx.arena.d_policy_topk,
                static_cast<size_t>(cur_chunk) * sizeof(FinnPolicyTopK),
                cudaMemcpyDeviceToHost,
                ctx.stream
            );
        }
        if (err != cudaSuccess) return static_cast<int>(err);

        if (has_prev) {
            std::memcpy(
                out_evals + prev_offset,
                ctx.h_evals[prev_buf],
                static_cast<size_t>(prev_chunk) * sizeof(FinnEvalOut)
            );
            std::memcpy(
                out_topk + prev_offset,
                ctx.h_policy_topk[prev_buf],
                static_cast<size_t>(prev_chunk) * sizeof(FinnPolicyTopK)
            );
            has_prev = false;
        }

        const int next_offset = offset + cur_chunk;
        int next_chunk = 0;
        int next_b_idx = 0;
        int next_bucket = 0;
        int next_buf = 0;
        if (next_offset < batch_len) {
            next_chunk = (batch_len - next_offset) < kMaxBatch
                ? (batch_len - next_offset)
                : kMaxBatch;
            next_b_idx = bucket_index_for(next_chunk);
            next_bucket = kBuckets[next_b_idx];
            next_buf = ctx.stage_idx;
            ctx.stage_idx ^= 1;
            stage_tier2_chunk(next_offset, next_chunk, next_bucket, next_buf);
        }

        err = cudaStreamSynchronize(ctx.stream);
        if (err != cudaSuccess) return static_cast<int>(err);

        prev_offset = offset;
        prev_chunk = cur_chunk;
        prev_buf = cur_buf;
        has_prev = true;

        offset = next_offset;
        cur_chunk = next_chunk;
        cur_b_idx = next_b_idx;
        cur_bucket = next_bucket;
        cur_buf = next_buf;
    }

    if (has_prev) {
        std::memcpy(
            out_evals + prev_offset,
            ctx.h_evals[prev_buf],
            static_cast<size_t>(prev_chunk) * sizeof(FinnEvalOut)
        );
        std::memcpy(
            out_topk + prev_offset,
            ctx.h_policy_topk[prev_buf],
            static_cast<size_t>(prev_chunk) * sizeof(FinnPolicyTopK)
        );
    }
    return 0;
}

}  // extern "C"

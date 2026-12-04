#include "finn_kernels.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <new>

namespace {

constexpr int kBuckets[FINN_NUM_BUCKETS] = {16, 32, 48, 64, 128, 256, 512};
constexpr int kMaxBatch = 512;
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

struct GpuContext {
    int device_id = 0;
    cudaStream_t stream = nullptr;
    uint8_t* h_planes[2] = {nullptr, nullptr};
    uint32_t* h_slots[2] = {nullptr, nullptr};
    FinnEvalOut* h_evals[2] = {nullptr, nullptr};
    float* h_policy[2] = {nullptr, nullptr};
    int stage_idx = 0;
    std::atomic<uint32_t> slot_cursor{0};

    __half* d_weight_slab = nullptr;
    void* d_cublas_ws = nullptr;
    void* d_aux_cublas_ws = nullptr;
    FinnDeviceWeights weights{};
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

void destroy_gpu_context(GpuContext& ctx) {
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
    for (int i = 0; i < 2; ++i) {
        if (ctx.h_planes[i]) cudaFreeHost(ctx.h_planes[i]);
        if (ctx.h_slots[i]) cudaFreeHost(ctx.h_slots[i]);
        if (ctx.h_evals[i]) cudaFreeHost(ctx.h_evals[i]);
        if (ctx.h_policy[i]) cudaFreeHost(ctx.h_policy[i]);
        ctx.h_planes[i] = nullptr;
        ctx.h_slots[i] = nullptr;
        ctx.h_evals[i] = nullptr;
        ctx.h_policy[i] = nullptr;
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
        finn_run_tier1_pipeline(cfg, ctx.weights, ctx.arena, b, ctx.stream);
        err = cudaStreamEndCapture(ctx.stream, &graph);
        if (err != cudaSuccess) return err;
        err = cudaGraphInstantiate(&ctx.tier1_graphs[i], graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (err != cudaSuccess) return err;

        graph = nullptr;
        err = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess) return err;
        finn_run_tier2_pipeline(cfg, ctx.weights, ctx.arena, b, ctx.stream);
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
        }

        const size_t max_tokens = static_cast<size_t>(kMaxBatch) * FINN_BOARD_SQUARES;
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
        if (err == cudaSuccess) err = cudaMalloc(&ctx.arena.d_ffn_buf, max_tokens * cfg->d_ff * sizeof(__half));
        if (err == cudaSuccess) {
            err = cudaMalloc(&ctx.arena.d_ffn_gate_up, max_tokens * 2 * cfg->d_ff * sizeof(__half));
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
            // Warm up cuBLAS once before stream capture so internal handle state is initialized.
            err = cudaMemsetAsync(ctx.arena.d_planes, 0, kBuckets[0] * kPlaneStride, ctx.stream);
            if (err == cudaSuccess) {
                err = cudaMemsetAsync(ctx.arena.d_slots, 0, kBuckets[0] * sizeof(uint32_t), ctx.stream);
            }
            if (err == cudaSuccess) {
                finn_run_tier1_pipeline(*cfg, ctx.weights, ctx.arena, kBuckets[0], ctx.stream);
                err = cudaStreamSynchronize(ctx.stream);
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
        destroy_gpu_context(handle->gpus[g]);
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

    GpuContext& ctx = handle->gpus[gpu_id];
    cudaError_t err = cudaSetDevice(ctx.device_id);
    if (err != cudaSuccess) return static_cast<int>(err);

    int offset = 0;
    while (offset < batch_len) {
        const int chunk = (batch_len - offset) < kMaxBatch ? (batch_len - offset) : kMaxBatch;
        const int b_idx = bucket_index_for(chunk);
        const int bucket = kBuckets[b_idx];
        const int buf = ctx.stage_idx;
        ctx.stage_idx ^= 1;

        std::memcpy(
            ctx.h_planes[buf],
            planes + static_cast<size_t>(offset) * kPlaneStride,
            static_cast<size_t>(chunk) * kPlaneStride
        );
        const uint32_t base_slot = ctx.slot_cursor.fetch_add(static_cast<uint32_t>(chunk));
        for (int i = 0; i < bucket; ++i) {
            ctx.h_slots[buf][i] =
                i < chunk ? (base_slot + static_cast<uint32_t>(i)) : 0xffffffffu;
        }

        err = cudaMemcpyAsync(
            ctx.arena.d_planes,
            ctx.h_planes[buf],
            static_cast<size_t>(chunk) * kPlaneStride,
            cudaMemcpyHostToDevice,
            ctx.stream
        );
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.arena.d_slots,
                ctx.h_slots[buf],
                static_cast<size_t>(bucket) * sizeof(uint32_t),
                cudaMemcpyHostToDevice,
                ctx.stream
            );
        }
        if (err == cudaSuccess) {
            err = cudaGraphLaunch(ctx.tier1_graphs[b_idx], ctx.stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.h_evals[buf],
                ctx.arena.d_evals,
                static_cast<size_t>(chunk) * sizeof(FinnEvalOut),
                cudaMemcpyDeviceToHost,
                ctx.stream
            );
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.h_policy[buf],
                ctx.arena.d_policy,
                static_cast<size_t>(chunk) * FINN_POLICY_SIZE * sizeof(float),
                cudaMemcpyDeviceToHost,
                ctx.stream
            );
        }
        if (err == cudaSuccess) err = cudaStreamSynchronize(ctx.stream);
        if (err != cudaSuccess) return static_cast<int>(err);

        std::memcpy(out_evals + offset, ctx.h_evals[buf], static_cast<size_t>(chunk) * sizeof(FinnEvalOut));
        std::memcpy(
            out_policy + static_cast<size_t>(offset) * FINN_POLICY_SIZE,
            ctx.h_policy[buf],
            static_cast<size_t>(chunk) * FINN_POLICY_SIZE * sizeof(float)
        );
        offset += chunk;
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
    (void)planes;

    GpuContext& ctx = handle->gpus[gpu_id];
    cudaError_t err = cudaSetDevice(ctx.device_id);
    if (err != cudaSuccess) return static_cast<int>(err);

    int offset = 0;
    while (offset < batch_len) {
        const int chunk = (batch_len - offset) < kMaxBatch ? (batch_len - offset) : kMaxBatch;
        const int b_idx = bucket_index_for(chunk);
        const int bucket = kBuckets[b_idx];
        const int buf = ctx.stage_idx;
        ctx.stage_idx ^= 1;

        std::memcpy(ctx.h_slots[buf], hidden_slots + offset, static_cast<size_t>(chunk) * sizeof(uint32_t));
        for (int i = chunk; i < bucket; ++i) {
            ctx.h_slots[buf][i] = hidden_slots[offset];
        }

        err = cudaMemcpyAsync(
            ctx.arena.d_slots,
            ctx.h_slots[buf],
            static_cast<size_t>(bucket) * sizeof(uint32_t),
            cudaMemcpyHostToDevice,
            ctx.stream
        );
        if (err == cudaSuccess) {
            err = cudaGraphLaunch(ctx.tier2_graphs[b_idx], ctx.stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.h_evals[buf],
                ctx.arena.d_evals,
                static_cast<size_t>(chunk) * sizeof(FinnEvalOut),
                cudaMemcpyDeviceToHost,
                ctx.stream
            );
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                ctx.h_policy[buf],
                ctx.arena.d_policy,
                static_cast<size_t>(chunk) * FINN_POLICY_SIZE * sizeof(float),
                cudaMemcpyDeviceToHost,
                ctx.stream
            );
        }
        if (err == cudaSuccess) err = cudaStreamSynchronize(ctx.stream);
        if (err != cudaSuccess) return static_cast<int>(err);

        std::memcpy(out_evals + offset, ctx.h_evals[buf], static_cast<size_t>(chunk) * sizeof(FinnEvalOut));
        std::memcpy(
            out_policy + static_cast<size_t>(offset) * FINN_POLICY_SIZE,
            ctx.h_policy[buf],
            static_cast<size_t>(chunk) * FINN_POLICY_SIZE * sizeof(float)
        );
        offset += chunk;
    }
    return 0;
}

}  // extern "C"

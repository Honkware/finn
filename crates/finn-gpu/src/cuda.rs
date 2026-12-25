use std::ffi::c_int;
use std::ptr;

use crate::reference::{SmolgenMhaParams, SmolgenWeightsRef};
use crate::weights::FinnWeights;
use crate::{BOARD_SQUARES, EvalOut, PolicyTopK};

#[repr(C)]
struct FinnCudaConfig {
    d_model: u32,
    n_heads: u32,
    d_ff: u32,
    n_prelude: u32,
    n_loop_layers: u32,
    k_tier1: u32,
    k_tier2: u32,
    n_coda: u32,
    smolgen_hidden: u32,
    smolgen_gen_sz: u32,
    quant_mode: u32,
    ring_slots: u32,
    num_gpus: u32,
    gpu_ids: [i32; 8],
}

#[repr(C)]
struct FinnCudaHandle {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn finn_cuda_device_count(out_count: *mut c_int) -> c_int;
    fn finn_cuda_init(
        cfg: *const FinnCudaConfig,
        weight_blob: *const u8,
        weight_bytes: usize,
        out_handle: *mut *mut FinnCudaHandle,
    ) -> c_int;
    fn finn_cuda_destroy(handle: *mut FinnCudaHandle);
    fn finn_cuda_eval_tier1(
        handle: *mut FinnCudaHandle,
        gpu_id: c_int,
        planes: *const u8,
        batch_len: c_int,
        out_evals: *mut EvalOut,
        out_policy: *mut f32,
    ) -> c_int;
    fn finn_cuda_eval_tier2(
        handle: *mut FinnCudaHandle,
        gpu_id: c_int,
        hidden_slots: *const u32,
        planes: *const u8,
        batch_len: c_int,
        out_evals: *mut EvalOut,
        out_policy: *mut f32,
    ) -> c_int;
    fn finn_cuda_eval_tier1_topk(
        handle: *mut FinnCudaHandle,
        gpu_id: c_int,
        planes: *const u8,
        batch_len: c_int,
        out_evals: *mut EvalOut,
        out_topk: *mut PolicyTopK,
    ) -> c_int;
    fn finn_cuda_eval_tier2_topk(
        handle: *mut FinnCudaHandle,
        gpu_id: c_int,
        hidden_slots: *const u32,
        planes: *const u8,
        batch_len: c_int,
        out_evals: *mut EvalOut,
        out_topk: *mut PolicyTopK,
    ) -> c_int;
    fn finn_cuda_test_smolgen_mha(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        hidden: *const f32,
        w_compress: *const f32,
        w_fc1: *const f32,
        w_fc2: *const f32,
        w_gen: *const f32,
        out: *mut f32,
        batch: c_int,
        d_model: c_int,
        n_heads: c_int,
        smolgen_hidden: c_int,
        smolgen_gen_sz: c_int,
    ) -> c_int;
}

pub fn test_smolgen_mha(
    params: &SmolgenMhaParams,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    hidden: &[f32],
    weights: &SmolgenWeightsRef<'_>,
) -> Result<Vec<f32>, String> {
    params.validate_inputs(q, k, v, hidden, weights)?;
    let mut out = vec![0.0f32; params.batch * BOARD_SQUARES * params.d_model];
    // SAFETY: `validate_inputs` checked every slice length against the exact dimensions passed.
    let rc = unsafe {
        finn_cuda_test_smolgen_mha(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            hidden.as_ptr(),
            weights.w_compress.as_ptr(),
            weights.w_fc1.as_ptr(),
            weights.w_fc2.as_ptr(),
            weights.w_gen.as_ptr(),
            out.as_mut_ptr(),
            params.batch as c_int,
            params.d_model as c_int,
            params.n_heads as c_int,
            params.smolgen_hidden as c_int,
            params.smolgen_gen_sz as c_int,
        )
    };
    if rc != 0 {
        return Err(format!("finn_cuda_test_smolgen_mha failed with code {rc}"));
    }
    Ok(out)
}

pub struct CudaBackend {
    handle: *mut FinnCudaHandle,
    num_gpus: usize,
    gpu_locks: Vec<std::sync::Mutex<()>>,
}

// SAFETY: Each GPU slot inside FinnCudaHandle owns an isolated CUDA stream,
// pinned host staging buffers, and captured graph set; `gpu_locks[gpu_id]`
// serializes host threads sharing the same GPU while distinct GPUs run in parallel.
unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl CudaBackend {
    pub fn device_count() -> Result<usize, String> {
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid aligned out-pointer.
        let rc = unsafe { finn_cuda_device_count(&mut count) };
        if rc != 0 {
            return Err(format!("finn_cuda_device_count failed with code {rc}"));
        }
        Ok(count.max(0) as usize)
    }

    pub fn new(num_gpus: usize, weights: &FinnWeights) -> Result<Self, String> {
        let ids: Vec<usize> = (0..num_gpus).collect();
        Self::with_devices(&ids, weights)
    }

    pub fn with_devices(gpu_ids: &[usize], weights: &FinnWeights) -> Result<Self, String> {
        if gpu_ids.is_empty() || gpu_ids.len() > 8 {
            return Err(format!(
                "cuda backend requires 1..=8 GPUs, got {}",
                gpu_ids.len()
            ));
        }
        let num_gpus = gpu_ids.len();
        let spec = weights.spec;
        if spec.n_prelude as usize > crate::weights::FINN_MAX_PRELUDE
            || spec.n_loop_layers as usize > crate::weights::FINN_MAX_LOOP
            || spec.n_coda as usize > crate::weights::FINN_MAX_CODA
        {
            return Err(format!(
                "layer counts exceed CUDA limits: prelude={} (max {}), loop={} (max {}), coda={} (max {})",
                spec.n_prelude,
                crate::weights::FINN_MAX_PRELUDE,
                spec.n_loop_layers,
                crate::weights::FINN_MAX_LOOP,
                spec.n_coda,
                crate::weights::FINN_MAX_CODA,
            ));
        }
        let mut dev_ids = [0i32; 8];
        for (i, &id) in gpu_ids.iter().enumerate() {
            dev_ids[i] = id as i32;
        }
        let cfg = FinnCudaConfig {
            d_model: spec.d_model,
            n_heads: spec.n_heads,
            d_ff: spec.d_ff,
            n_prelude: spec.n_prelude,
            n_loop_layers: spec.n_loop_layers,
            k_tier1: spec.k_tier1,
            k_tier2: spec.k_tier2,
            n_coda: spec.n_coda,
            smolgen_hidden: spec.smolgen_hidden,
            smolgen_gen_sz: spec.smolgen_gen_sz,
            quant_mode: spec.quant_mode as u32,
            ring_slots: 4096,
            num_gpus: num_gpus as u32,
            gpu_ids: dev_ids,
        };
        let slab = crate::weights::pack_weights_f16_slab(weights);
        let slab_bytes = slab.len() * std::mem::size_of::<u16>();
        let mut handle: *mut FinnCudaHandle = ptr::null_mut();
        // SAFETY: `cfg` and `slab` stay valid for the duration of `finn_cuda_init`,
        // which copies the little-endian IEEE FP16 slab to device memory before returning.
        let rc = unsafe {
            finn_cuda_init(&cfg, slab.as_ptr().cast::<u8>(), slab_bytes, &mut handle)
        };
        if rc != 0 || handle.is_null() {
            return Err(format!("finn_cuda_init failed with code {rc}"));
        }
        let gpu_locks = (0..num_gpus).map(|_| std::sync::Mutex::new(())).collect();
        Ok(Self {
            handle,
            num_gpus,
            gpu_locks,
        })
    }

    pub fn num_gpus(&self) -> usize {
        self.num_gpus
    }

    pub fn eval_tier1_batch(
        &self,
        gpu_id: usize,
        planes: &[u8],
        batch_len: usize,
        out_evals: &mut [EvalOut],
        out_policy: &mut [f32],
    ) -> Result<(), String> {
        let _guard = self.gpu_locks[gpu_id]
            .lock()
            .map_err(|_| format!("gpu {gpu_id} lock poisoned"))?;
        // SAFETY: Caller has validated gpu_id and slice lengths for batch_len; per-GPU lock held.
        let rc = unsafe {
            finn_cuda_eval_tier1(
                self.handle,
                gpu_id as c_int,
                planes.as_ptr(),
                batch_len as c_int,
                out_evals.as_mut_ptr(),
                out_policy.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("finn_cuda_eval_tier1 failed with code {rc}"));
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
        let _guard = self.gpu_locks[gpu_id]
            .lock()
            .map_err(|_| format!("gpu {gpu_id} lock poisoned"))?;
        // SAFETY: Caller has validated gpu_id and slice lengths for batch_len; per-GPU lock held.
        let rc = unsafe {
            finn_cuda_eval_tier2(
                self.handle,
                gpu_id as c_int,
                hidden_slots.as_ptr(),
                planes.as_ptr(),
                batch_len as c_int,
                out_evals.as_mut_ptr(),
                out_policy.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("finn_cuda_eval_tier2 failed with code {rc}"));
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
        let _guard = self.gpu_locks[gpu_id]
            .lock()
            .map_err(|_| format!("gpu {gpu_id} lock poisoned"))?;
        // SAFETY: Caller has validated gpu_id and slice lengths for batch_len; per-GPU lock held.
        let rc = unsafe {
            finn_cuda_eval_tier1_topk(
                self.handle,
                gpu_id as c_int,
                planes.as_ptr(),
                batch_len as c_int,
                out_evals.as_mut_ptr(),
                out_topk.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("finn_cuda_eval_tier1_topk failed with code {rc}"));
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
        let _guard = self.gpu_locks[gpu_id]
            .lock()
            .map_err(|_| format!("gpu {gpu_id} lock poisoned"))?;
        // SAFETY: Caller has validated gpu_id and slice lengths for batch_len; per-GPU lock held.
        let rc = unsafe {
            finn_cuda_eval_tier2_topk(
                self.handle,
                gpu_id as c_int,
                hidden_slots.as_ptr(),
                planes.as_ptr(),
                batch_len as c_int,
                out_evals.as_mut_ptr(),
                out_topk.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("finn_cuda_eval_tier2_topk failed with code {rc}"));
        }
        Ok(())
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `finn_cuda_init` and is destroyed once.
            unsafe { finn_cuda_destroy(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

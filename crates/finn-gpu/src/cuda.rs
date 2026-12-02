use std::ffi::c_int;
use std::ptr;

use crate::weights::FinnWeights;
use crate::EvalOut;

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
}

pub struct CudaBackend {
    handle: *mut FinnCudaHandle,
    num_gpus: usize,
}

// SAFETY: Each GPU worker inside FinnCudaHandle owns an isolated CUDA stream,
// pinned host staging buffers, and captured graph set; concurrent calls targeting
// distinct gpu_id values do not share mutable state.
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
        if num_gpus == 0 {
            return Err("cuda backend requires at least 1 GPU".to_string());
        }
        let spec = weights.spec;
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
        };
        let raw = weights.raw_bytes();
        let mut handle: *mut FinnCudaHandle = ptr::null_mut();
        // SAFETY: `cfg` and `raw` stay valid for the duration of `finn_cuda_init`,
        // which copies weights to device memory before returning.
        let rc = unsafe { finn_cuda_init(&cfg, raw.as_ptr(), raw.len(), &mut handle) };
        if rc != 0 || handle.is_null() {
            return Err(format!("finn_cuda_init failed with code {rc}"));
        }
        Ok(Self { handle, num_gpus })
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
        // SAFETY: Caller has validated gpu_id and slice lengths for batch_len.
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
        // SAFETY: Caller has validated gpu_id and slice lengths for batch_len.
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

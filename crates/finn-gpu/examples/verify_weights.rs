use std::env;
use std::process;

use finn_gpu::load_finn_weights;

fn main() {
    let Some(path) = env::args().nth(1) else {
        eprintln!("usage: verify_weights <path.finn>");
        process::exit(2);
    };
    match load_finn_weights(&path) {
        Ok(w) => {
            println!(
                "ok d_model={} n_heads={} d_ff={} k_tier1={} k_tier2={} quant={:?} tensors={}",
                w.spec.d_model,
                w.spec.n_heads,
                w.spec.d_ff,
                w.spec.k_tier1,
                w.spec.k_tier2,
                w.spec.quant_mode,
                w.tensors.len()
            );
        }
        Err(err) => {
            eprintln!("error: {err}");
            process::exit(1);
        }
    }
}

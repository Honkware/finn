use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const CUDA_SOURCES: [&str; 3] = [
    "csrc/smolgen_mha.cu",
    "csrc/looped_block.cu",
    "csrc/graph_runner.cu",
];

const ARCH_FLAGS: [&str; 12] = [
    "-gencode",
    "arch=compute_80,code=sm_80",
    "-gencode",
    "arch=compute_86,code=sm_86",
    "-gencode",
    "arch=compute_89,code=sm_89",
    "-gencode",
    "arch=compute_90,code=sm_90",
    "-gencode",
    "arch=compute_120,code=sm_120",
    "-gencode",
    "arch=compute_120,code=compute_120",
];

fn find_cuda_root() -> Option<PathBuf> {
    for var in ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"] {
        if let Some(val) = env::var_os(var) {
            let p = PathBuf::from(val);
            if p.join("bin/nvcc").exists() {
                return Some(p);
            }
        }
    }
    let default_root = PathBuf::from("/usr/local/cuda");
    if default_root.join("bin/nvcc").exists() {
        return Some(default_root);
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=csrc/finn_kernels.h");
    for src in CUDA_SOURCES {
        println!("cargo:rerun-if-changed={src}");
    }
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NVCC");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let cuda_root = find_cuda_root();
    let nvcc = env::var_os("NVCC")
        .map(PathBuf::from)
        .or_else(|| cuda_root.as_ref().map(|r| r.join("bin/nvcc")))
        .unwrap_or_else(|| PathBuf::from("nvcc"));

    let mut objects = Vec::with_capacity(CUDA_SOURCES.len());
    for src in CUDA_SOURCES {
        let stem = Path::new(src)
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("valid cuda source stem");
        let obj = out_dir.join(format!("{stem}.o"));
        let status = Command::new(&nvcc)
            .args([
                "-c",
                "-O3",
                "--use_fast_math",
                "-std=c++17",
                "-Xcompiler",
                "-fPIC",
                "-Icsrc",
            ])
            .args(ARCH_FLAGS)
            .arg(src)
            .arg("-o")
            .arg(&obj)
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke nvcc at {}: {e}", nvcc.display()));
        if !status.success() {
            panic!("nvcc failed compiling {src} with status {status}");
        }
        objects.push(obj);
    }

    let archive = out_dir.join("libfinn_cuda.a");
    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&archive);
    for obj in &objects {
        ar_cmd.arg(obj);
    }
    let ar_status = ar_cmd
        .status()
        .expect("failed to invoke ar to archive libfinn_cuda.a");
    if !ar_status.success() {
        panic!("ar failed creating libfinn_cuda.a with status {ar_status}");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    if let Some(root) = cuda_root {
        let lib64 = root.join("lib64");
        if lib64.exists() {
            println!("cargo:rustc-link-search=native={}", lib64.display());
        }
    }
    println!("cargo:rustc-link-lib=static=finn_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

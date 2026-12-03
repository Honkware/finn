#!/usr/bin/env bash
# TCEC / Linux release build script for Finn.
set -euo pipefail

usage() {
    printf 'usage: %s [--cuda] [--syzygy] [output_path]\n' "${0##*/}" >&2
    exit 2
}

force_cuda=0
force_syzygy=0
out_path=""

while (($# > 0)); do
    case "$1" in
        --cuda)
            force_cuda=1
            ;;
        --syzygy)
            force_syzygy=1
            ;;
        -h|--help)
            usage
            ;;
        -*)
            printf 'update.sh: unknown option: %s\n' "$1" >&2
            usage
            ;;
        *)
            if [[ -n "$out_path" ]]; then
                printf 'update.sh: unexpected argument: %s\n' "$1" >&2
                usage
            fi
            out_path="$1"
            ;;
    esac
    shift
done

out_path="${out_path:-./finn}"
if [[ "$out_path" != /* ]]; then
    out_path="${PWD}/${out_path}"
fi

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_root"

if ! command -v cargo >/dev/null 2>&1; then
    printf 'update.sh: cargo not found on PATH\n' >&2
    exit 1
fi

nvcc_bin=""
if [[ -n "${NVCC:-}" && -x "${NVCC}" ]]; then
    nvcc_bin="${NVCC}"
elif command -v nvcc >/dev/null 2>&1; then
    nvcc_bin="$(command -v nvcc)"
elif [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
    nvcc_bin="${CUDA_HOME}/bin/nvcc"
elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
    nvcc_bin="/usr/local/cuda/bin/nvcc"
fi

fathom_src=""
if [[ -n "${FATHOM_DIR:-}" && -f "${FATHOM_DIR}/tbprobe.c" ]]; then
    fathom_src="${FATHOM_DIR}/tbprobe.c"
elif [[ -n "${FATHOM_DIR:-}" && -f "${FATHOM_DIR}/src/tbprobe.c" ]]; then
    fathom_src="${FATHOM_DIR}/src/tbprobe.c"
elif [[ -f "${repo_root}/third_party/fathom/src/tbprobe.c" ]]; then
    fathom_src="${repo_root}/third_party/fathom/src/tbprobe.c"
elif [[ -f "${repo_root}/crates/finn-core/csrc/fathom/tbprobe.c" ]]; then
    fathom_src="${repo_root}/crates/finn-core/csrc/fathom/tbprobe.c"
fi

cuda_enabled=0
syzygy_enabled=0
features=()
cargo_args=(build --release -p finn-uci --bin finn)
if ((force_cuda == 1)) || [[ -n "$nvcc_bin" ]]; then
    if [[ -z "$nvcc_bin" ]]; then
        printf 'update.sh: --cuda requested but nvcc not found on PATH or /usr/local/cuda/bin/nvcc\n' >&2
        exit 1
    fi
    cuda_bin_dir="$(dirname -- "$nvcc_bin")"
    export PATH="${cuda_bin_dir}:${PATH}"
    export CUDA_HOME="${CUDA_HOME:-$(dirname -- "$cuda_bin_dir")}"
    features+=(cuda)
    cuda_enabled=1
fi
if ((force_syzygy == 1)) || [[ -n "$fathom_src" ]]; then
    if [[ -z "$fathom_src" ]]; then
        printf 'update.sh: --syzygy requested but Fathom tbprobe.c not found in third_party/fathom or FATHOM_DIR\n' >&2
        exit 1
    fi
    export FATHOM_DIR="$(dirname -- "$fathom_src")"
    features+=(syzygy)
    syzygy_enabled=1
fi
if ((${#features[@]} > 0)); then
    IFS=,
    cargo_args+=(--features "${features[*]}")
    unset IFS
fi

export RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-C target-cpu=native"
cargo "${cargo_args[@]}"

built_bin="${repo_root}/target/release/finn"
if [[ ! -x "$built_bin" ]]; then
    printf 'update.sh: expected binary missing at %s\n' "$built_bin" >&2
    exit 1
fi

uci_out="$(printf 'uci\nisready\nquit\n' | "$built_bin")"
if [[ "$uci_out" != *uciok* || "$uci_out" != *readyok* ]]; then
    printf 'update.sh: smoke check failed for %s (missing uciok or readyok)\n' "$built_bin" >&2
    exit 1
fi

mkdir -p -- "$(dirname -- "$out_path")"
built_real="$(realpath -- "$built_bin")"
out_real="$(realpath -m -- "$out_path")"
if [[ "$built_real" != "$out_real" ]]; then
    install -m 0755 -- "$built_bin" "$out_path"
fi

if ((cuda_enabled == 1)); then
    printf 'installed %s (cuda=on, syzygy=%s, nvcc=%s)\n' "$out_path" "$( ((syzygy_enabled == 1)) && echo on || echo off )" "$nvcc_bin"
else
    printf 'installed %s (cuda=off, syzygy=%s)\n' "$out_path" "$( ((syzygy_enabled == 1)) && echo on || echo off )"
fi

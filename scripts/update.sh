#!/usr/bin/env bash
# TCEC / Linux release build script for Finn.
set -euo pipefail

usage() {
    printf 'usage: %s [--cuda] [output_path]\n' "${0##*/}" >&2
    exit 2
}

force_cuda=0
out_path=""

while (($# > 0)); do
    case "$1" in
        --cuda)
            force_cuda=1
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

cuda_enabled=0
cargo_args=(build --release -p finn-uci --bin finn)
if ((force_cuda == 1)) || [[ -n "$nvcc_bin" ]]; then
    if [[ -z "$nvcc_bin" ]]; then
        printf 'update.sh: --cuda requested but nvcc not found on PATH or /usr/local/cuda/bin/nvcc\n' >&2
        exit 1
    fi
    cuda_bin_dir="$(dirname -- "$nvcc_bin")"
    export PATH="${cuda_bin_dir}:${PATH}"
    export CUDA_HOME="${CUDA_HOME:-$(dirname -- "$cuda_bin_dir")}"
    cargo_args+=(--features cuda)
    cuda_enabled=1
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
    printf 'installed %s (cuda=on, nvcc=%s)\n' "$out_path" "$nvcc_bin"
else
    printf 'installed %s (cuda=off)\n' "$out_path"
fi

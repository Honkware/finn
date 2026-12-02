#!/usr/bin/env bash
# Reproducible CUDA build, test, weight conversion, and fastchess SPRT runner.
set -euo pipefail

if (($# > 1)); then
    printf 'usage: %s [lc0_weights_path]\n' "${0##*/}" >&2
    exit 2
fi

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

lc0_weights="${1:-${LC0_WEIGHTS:-}}"
finn_bin="${FINN_BIN:-${repo_root}/target/release/finn}"
finn_weights="${FINN_WEIGHTS:-${repo_root}/weights.finn}"
quant="${QUANT:-int8}"
opp_bin="${OPP_BIN:-}"
book="${BOOK:-}"
tc="${TC:-10+0.1}"
games="${GAMES:-400}"
concurrency="${CONCURRENCY:-1}"

if ! command -v cargo >/dev/null 2>&1; then
    printf 'bench_cloud_gpu.sh: cargo not found on PATH\n' >&2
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

if [[ -z "$nvcc_bin" ]]; then
    printf 'bench_cloud_gpu.sh: nvcc not found on PATH or /usr/local/cuda/bin/nvcc\n' >&2
    exit 1
fi

if ! command -v fastchess >/dev/null 2>&1; then
    printf 'bench_cloud_gpu.sh: fastchess not found on PATH\n' >&2
    exit 1
fi

if [[ -z "$opp_bin" ]]; then
    printf 'bench_cloud_gpu.sh: OPP_BIN is required\n' >&2
    exit 1
fi
if [[ ! -x "$opp_bin" ]]; then
    printf 'bench_cloud_gpu.sh: OPP_BIN is not executable: %s\n' "$opp_bin" >&2
    exit 1
fi

if [[ -z "$book" ]]; then
    printf 'bench_cloud_gpu.sh: BOOK is required\n' >&2
    exit 1
fi
if [[ ! -f "$book" ]]; then
    printf 'bench_cloud_gpu.sh: BOOK file not found: %s\n' "$book" >&2
    exit 1
fi

if ! [[ "$games" =~ ^[1-9][0-9]*$ ]]; then
    printf 'bench_cloud_gpu.sh: GAMES must be a positive integer, got: %s\n' "$games" >&2
    exit 1
fi
if ! [[ "$concurrency" =~ ^[1-9][0-9]*$ ]]; then
    printf 'bench_cloud_gpu.sh: CONCURRENCY must be a positive integer, got: %s\n' "$concurrency" >&2
    exit 1
fi

if [[ -n "$lc0_weights" ]]; then
    if [[ ! -f "$lc0_weights" ]]; then
        printf 'bench_cloud_gpu.sh: LC0 weights file not found: %s\n' "$lc0_weights" >&2
        exit 1
    fi
    if ! command -v python3 >/dev/null 2>&1; then
        printf 'bench_cloud_gpu.sh: python3 not found on PATH (required for convert_lc0_weights.py)\n' >&2
        exit 1
    fi
fi

cuda_bin_dir="$(dirname -- "$nvcc_bin")"
export PATH="${cuda_bin_dir}:${PATH}"
export CUDA_HOME="${CUDA_HOME:-$(dirname -- "$cuda_bin_dir")}"
export RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-C target-cpu=native"

cd -- "$repo_root"

cargo build --release --bin finn --features cuda
cargo test --workspace --release

if [[ ! -x "$finn_bin" ]]; then
    printf 'bench_cloud_gpu.sh: FINN_BIN is not executable: %s\n' "$finn_bin" >&2
    exit 1
fi

if [[ -n "$lc0_weights" ]]; then
    python3 "${repo_root}/tools/convert_lc0_weights.py" \
        "$lc0_weights" "$finn_weights" --quant "$quant"
fi

finn_engine_args=(-engine "cmd=${finn_bin}" "name=Finn")
if [[ -f "$finn_weights" ]]; then
    finn_engine_args+=("option.WeightsFile=${finn_weights}")
fi

rounds=$(( (games + 1) / 2 ))

fastchess \
    "${finn_engine_args[@]}" \
    -engine "cmd=${opp_bin}" "name=Opponent" \
    -openings "file=${book}" format=epd order=random \
    -sprt elo0=0 elo1=10 alpha=0.05 beta=0.05 \
    -each "tc=${tc}" \
    -games 2 \
    -rounds "$rounds" \
    -concurrency "$concurrency" \
    -recover

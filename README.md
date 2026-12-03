# Finn

Finn is a hybrid CPU/GPU UCI chess engine written in Rust and CUDA C++17, pairing Threat-NNUE alpha-beta search with batched Monte Carlo Graph Search (MCGS) over a Looped Smolgen Transformer. It targets Linux x86_64 hosts with NVIDIA CUDA 12.4-12.8 GPUs and includes a CPU mock backend for CI.

## Limits and current status

- Supported hosts are Linux x86_64 with NVIDIA CUDA 12.4-12.8. Windows, macOS, AMD ROCm, and Apple Silicon GPUs are unsupported.
- All six Rust crates, custom FP16 WMMA / 256B-aligned cuBLAS CUDA Graph kernels (`sm_80..sm_120`), lazy fused-SIMD `FNNUE004` (`L1=1536` Pairwise SCReLU, AVX2/AVX-512), Fathom Syzygy WDL/DTZ probing, and the PyTorch training pipeline (`train/`) are implemented and tested (`57` Rust release tests, `26` Python tests).
- Verified single-GPU NVIDIA RTX PRO 6000 Blackwell (`sm_120`) CUDA throughput (`cuda_bench`, `1.000000` cosine parity vs CPU FP32 reference, `max_abs_err=5.982e-5`):
  - **Frontier 119M** (20/36 eff. layers): `10.31 / 11.42 kn/s` (`B=64`), `11.49 / 12.76 kn/s` (`B=128`), `11.48 / 12.78 kn/s` (`B=512`).
  - **Medium 26M** (10/18 eff. layers): `47.49 / 53.48 kn/s` (`B=64`), `63.82 / 72.01 kn/s` (`B=256`).
- Training and `fastchess` scaling on open `Lc0 test80` V6, Lichess depth-20+ evaluations, Cross-Paradigm Transformer-to-NNUE co-distillation, Finn 8-ply self-play RL, and Phase 4 tactical disagreements are ongoing. See [docs/TCEC_QUESTIONNAIRE_v2.4.md](docs/TCEC_QUESTIONNAIRE_v2.4.md) for TCEC Season 30/31 details and provenance.

## Quickstart

Requires Rust (edition 2024) and, for GPU execution, NVIDIA CUDA Toolkit 12.4-12.8 (`nvcc`, `cudart`, `cublasLt`).

```bash
# Build release binary (auto-detects nvcc and Fathom Syzygy, runs uci/isready smoke check)
./scripts/update.sh

# Force CUDA + Syzygy build and install to a custom path
FATHOM_DIR=/path/to/Fathom ./scripts/update.sh --cuda --syzygy /path/to/finn

# CPU-only build and workspace test suite
cargo build --release --bin finn
cargo test --workspace --release
pytest -q
```

Convert an Lc0 `.pb.gz`, `.npz`, or `.json` weight bundle to Finn's 64-byte-aligned `.finn` (`FINNWT01`) binary format (`fp16`, `int8`, or `fp8`, with optional `--k-tier1` and `--k-tier2` loop counts):

```bash
python3 tools/convert_lc0_weights.py path/to/lc0.pb.gz weights.finn --quant fp16 --k-tier1 2 --k-tier2 4
```

Run a reproducible cloud GPU SPRT match via `fastchess`:

```bash
OPP_BIN=/path/to/opponent BOOK=/path/to/openings.epd TC=10+0.1 GAMES=400 CONCURRENCY=1 \
  ./scripts/bench_cloud_gpu.sh path/to/lc0.pb.gz
```

`scripts/bench_cloud_gpu.sh` builds `finn` with `--features cuda` and `-C target-cpu=native`, runs `cargo test --workspace --release`, converts weights when an input path (or `LC0_WEIGHTS`) is given, and runs `fastchess` with `-openings file=$BOOK format=epd order=random -sprt elo0=0 elo1=10 alpha=0.05 beta=0.05 -each tc=$TC`. It exits with a one-line error if `nvcc`, `fastchess`, `OPP_BIN`, or `BOOK` is missing. Environment overrides:

- `FINN_BIN` (default `./target/release/finn`)
- `FINN_WEIGHTS` (default `./weights.finn`), `LC0_WEIGHTS`, `QUANT` (`int8`)
- `OPP_BIN`, `BOOK` (required)
- `TC` (`10+0.1`), `GAMES` (`400`), `CONCURRENCY` (`1`)

## Architecture

Finn is organized as a six-crate Cargo workspace plus training and weight tooling:

| Path | Role |
|---|---|
| `crates/finn-core` | Bitboard position state, magic sliding attacks, legal move generation, 112-plane / 1858-policy encoding, Fathom Syzygy WDL/DTZ probing |
| `crates/finn-ab` | Lazy fused-SIMD Threat-NNUE (`FNNUE001`..`004`, `L1=1536` Pairwise SCReLU), lockless TT with static-eval reuse, Lazy-SMP alpha-beta with helper depth diversity, capture-hist LMR, singular extensions, pawn/non-pawn/continuation corrhist, interior Syzygy WDL |
| `crates/finn-gpu` | `.finn` (`FINNWT01`) weight loader, CUDA C++17 FP16 WMMA / 256B-aligned cuBLAS kernels (`smolgen_mha.cu`, `looped_block.cu`, `graph_runner.cu`) with fused Gate+Up GEMM, FP16 Smolgen bias, float4 RMSNorm, and graph buckets `32..512`, CPU mock backend |
| `crates/finn-mcgs` | Flat arena DAG storage (`GraphArena`), compact node/edge tables, GHI-safe transposition MCGS selection, MLH tie-breaker, and hard-clamped backup |
| `crates/finn-hybrid` | Coordinator combining instant root Syzygy DTZ, Lazy-SMP CPU root/leaf tactical probes, root blunder verification, batch-gated Tier-2 refinement, and GPU MCGS tree search |
| `crates/finn-uci` | `finn` binary implementing the UCI protocol, ply-to-move MLH clock control, and option dispatch |
| `train/` | Looped Smolgen PyTorch trainer (`MuonAdamW`, WSD schedule, progressive loop curriculum, Rho-1 hard mining, direct Tier-1+Tier-2 supervision, EMA, `--symmetric-stm`), `FNNUE004` trainer, Transformer-to-NNUE co-distillation (`codistill_nnue.py`), parallel `lc0-v6` / Lichess ingest, 8-ply self-play RL, and Phase 4 disagreement co-training |
| `tools/convert_lc0_weights.py` | Offline converter from Lc0 `.pb.gz`/`.npz`/`.json` bundles to `.finn` |

## UCI options

| Option | Type | Default | Purpose |
|---|---|---|---|
| `Threads` | spin | `2` | CPU worker threads for Lazy-SMP root/leaf alpha-beta |
| `GpuThreads` | spin | `2` | Host submission/polling threads feeding GPU evaluation batches |
| `GPUs` | string | `0` | Comma-separated CUDA device indices (for example `0` or `0,1`) |
| `Hash` | spin | `32` | Alpha-beta transposition table size in MiB |
| `ArenaMB` | spin | `64` | MCGS graph arena memory budget in MiB |
| `MaxBatchSize` | spin | `64` | Maximum Tier-1/Tier-2 GPU batch size (`16..512`) |
| `PolicyTemp` | spin | `100` | Softmax policy temperature in percent (`100` = `1.00`, `50..200`) |
| `CPuct` | spin | `175` | Base PUCT exploration constant in percent (`175` = `1.75`, `50..400`) |
| `Tier2UncTau` | spin | `42` | Tier-2 uncertainty promotion threshold in percent (`42` = `0.42`) |
| `Tier2EntTau` | spin | `280` | Tier-2 policy entropy promotion threshold in percent (`280` = `2.80`) |
| `SyzygyPath` | string | `<empty>` | Path(s) to Syzygy endgame tablebases |
| `WeightsFile` | string | `<empty>` | Path to `.finn` neural network weights for GPU evaluation |
| `NnueFile` | string | `<empty>` | Path to Threat-NNUE weights file (overrides embedded bootstrap net) |
| `Ponder` | check | `false` | Enable opponent-turn pondering |
| `OwnBook` | check | `false` | Enable internal opening book lookup when configured |

## Target support

Designed for TCEC Season 31 Linux hosts (Ubuntu 24.04 / 26.04) and cloud CUDA 12 GPUs. `crates/finn-gpu/build.rs` compiles device code for SM 80, 86, 89, 90, and 120 (with PTX `compute_120`).

| Target | Status | Notes |
|---|---|---|
| Linux x86_64 + CUDA 12.4-12.8 (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`) | Supported | Ampere, Ada, Hopper, Blackwell (TCEC, H100, RTX 5090, RTX PRO 6000) |
| Linux x86_64 CPU-only (no `nvcc`) | CI / dev | Uses mock GPU backend; builds without `--features cuda` |
| Windows / macOS | Unsupported | Not built or tested |
| AMD ROCm / Apple Silicon GPUs | Unsupported | CUDA-only kernel backend |

## Acknowledgments

Finn draws on prior open-source chess engine research and tooling from Stockfish, Lc0, Ceres, Reckless, PlentyChess, Bullet, and Fathom.

## License

GPL-3.0-only. See [LICENSE](LICENSE).

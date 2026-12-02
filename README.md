# Finn

Finn is a hybrid CPU/GPU UCI chess engine written in Rust and CUDA C++17, pairing Threat-NNUE alpha-beta search with batched Monte Carlo Graph Search (MCGS) over a Looped Smolgen Transformer. It targets Linux x86_64 hosts with NVIDIA CUDA 12.4-12.8 GPUs and includes a CPU mock backend for CI.

## Limits and current status

- Supported hosts are Linux x86_64 with NVIDIA CUDA 12.4-12.8. Windows, macOS, AMD ROCm, and Apple Silicon GPUs are unsupported.
- All six Rust crates, custom FP16 WMMA / cuBLAS CUDA Graph kernels (`sm_80..sm_120`), 8-king-bucket Threat-NNUE (`FNNUE003`), and the PyTorch training pipeline (`train/`) are implemented and tested (`54` Rust release tests, `22` Python tests).
- Verified single-GPU NVIDIA L4 (`sm_89`) CUDA throughput: `7.75 kn/s` raw (`5.6-7.15 kn/s` live hybrid search) for Medium 26M and `2.95 kn/s` raw for Frontier 119M (`1.000000` cosine parity vs CPU FP32 reference).
- Training and `fastchess` scaling on open `Lc0 test80` V6, Lichess evaluations, Finn 8-ply self-play RL, and Phase 4 tactical disagreements are ongoing. See [docs/TCEC_QUESTIONNAIRE_v2.4.md](docs/TCEC_QUESTIONNAIRE_v2.4.md) for TCEC Season 31 details and provenance.

## Quickstart

Requires Rust (edition 2024) and, for GPU execution, NVIDIA CUDA Toolkit 12.4-12.8 (`nvcc`, `cudart`, `cublasLt`).

```bash
# Build release binary (auto-detects nvcc, runs uci/isready smoke check, writes ./finn)
./scripts/update.sh

# Force CUDA build and install to a custom path
./scripts/update.sh --cuda /path/to/finn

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
| `crates/finn-core` | Bitboard position state, magic sliding attacks, legal move generation, 112-plane / 1858-policy encoding, Syzygy tablebase interface |
| `crates/finn-ab` | Threat-NNUE (`FNNUE001`/`002`/`003`) incremental evaluator, lockless TT, Lazy-SMP alpha-beta with singular extensions, countermoves, corrhist, SEE, QS |
| `crates/finn-gpu` | `.finn` (`FINNWT01`) weight loader, CUDA C++17 FP16 WMMA / cuBLAS kernels (`smolgen_mha.cu`, `looped_block.cu`, `graph_runner.cu`) with graph buckets `32..512`, CPU mock backend |
| `crates/finn-mcgs` | Flat arena DAG storage (`GraphArena`), compact node/edge tables, GHI-safe transposition MCGS selection, MLH tie-breaker, and hard-clamped backup |
| `crates/finn-hybrid` | Coordinator combining CPU tactical probes, root blunder verification, batch-gated Tier-2 refinement, and GPU MCGS tree search |
| `crates/finn-uci` | `finn` binary implementing the UCI protocol, ply-to-move MLH clock control, and option dispatch |
| `train/` | Looped Smolgen PyTorch trainer (`MuonAdamW`, dual-tier consistency, EMA, `--symmetric-stm`), `FNNUE003` trainer, parallel `lc0-v6` / Lichess ingest, 8-ply self-play RL, and Phase 4 disagreement co-training |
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

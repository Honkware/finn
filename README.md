# Finn

Finn is a hybrid CPU/GPU UCI chess engine written in Rust and CUDA C++17, pairing Threat-NNUE alpha-beta search with batched Monte Carlo Graph Search (MCGS) over a Looped Smolgen Transformer. It targets Linux x86_64 hosts with NVIDIA CUDA 12.4-12.8 GPUs and includes a CPU mock backend for CI.

## Limits and current status

- Supported hosts are Linux x86_64 with NVIDIA CUDA 12.4-12.8. Windows, macOS, AMD ROCm, and Apple Silicon GPUs are unsupported.
- Phase 1 ships a bootstrap Threat-NNUE, an offline Lc0 weight converter (`tools/convert_lc0_weights.py`), and a deterministic CPU mock backend for CI without a GPU.
- Phase 3 Looped Smolgen Transformer training is next; no Elo or NPS numbers are claimed yet.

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
pytest tests/test_convert_lc0_weights.py
```

Convert an Lc0 `.pb.gz`, `.npz`, or `.json` weight bundle to Finn's 64-byte-aligned `.finn` (`FINNWT01`) binary format (`fp16`, `int8`, or `fp8`, with optional `--k-tier1` and `--k-tier2` loop counts):

```bash
python3 tools/convert_lc0_weights.py path/to/lc0.pb.gz weights.finn --quant int8 --k-tier1 2 --k-tier2 4
```

Run a reproducible cloud GPU SPRT match (Colab RTX PRO 6000, RunPod RTX 5090, or H100) via `fastchess`:

```bash
OPP_BIN=/path/to/opponent BOOK=/path/to/openings.epd TC=10+0.1 GAMES=400 CONCURRENCY=1 \
  ./scripts/bench_cloud_gpu.sh path/to/lc0.pb.gz
```

`scripts/bench_cloud_gpu.sh` builds `finn` with `--features cuda` and `-C target-cpu=native`, runs `cargo test --workspace --release`, converts Lc0 weights when an input path (or `LC0_WEIGHTS`) is given, and runs `fastchess` with `-openings file=$BOOK format=epd order=random -sprt elo0=0 elo1=10 alpha=0.05 beta=0.05 -each tc=$TC`. It exits with a one-line error if `nvcc`, `fastchess`, `OPP_BIN`, or `BOOK` is missing. Environment overrides:

- `FINN_BIN` (default `./target/release/finn`)
- `FINN_WEIGHTS` (default `./weights.finn`), `LC0_WEIGHTS`, `QUANT` (`int8`)
- `OPP_BIN`, `BOOK` (required)
- `TC` (`10+0.1`), `GAMES` (`400`), `CONCURRENCY` (`1`)

## Architecture

Finn is organized as a six-crate Cargo workspace plus offline weight tooling:

| Path | Role |
|---|---|
| `crates/finn-core` | Bitboard position state, magic sliding attacks, legal move generation, 112-plane / 1858-policy encoding, Syzygy tablebase interface |
| `crates/finn-ab` | Threat-NNUE accumulator and evaluator, lockless transposition table, tactical alpha-beta, quiescence search, SEE |
| `crates/finn-gpu` | `.finn` (`FINNWT01`) weight loader, CUDA C++17 kernels (`smolgen_mha.cu`, `looped_block.cu`, `graph_runner.cu`) with graph buckets `32..512`, CPU mock backend |
| `crates/finn-mcgs` | Flat arena DAG storage (`GraphArena`), compact node/edge tables, MCGS selection and backup |
| `crates/finn-hybrid` | Coordinator combining CPU tactical probes with GPU MCGS tree search |
| `crates/finn-uci` | `finn` binary implementing the UCI protocol and option dispatch |
| `tools/convert_lc0_weights.py` | Offline converter from Lc0 `.pb.gz`/`.npz`/`.json` bundles to `.finn` |

## UCI options

| Option | Type | Purpose |
|---|---|---|
| `Threads` | spin | CPU worker threads for alpha-beta tactical search and MCGS tree traversal |
| `GpuThreads` | spin | Host submission/polling threads feeding GPU evaluation batches |
| `GPUs` | string | Comma-separated CUDA device indices (for example `0` or `0,1`) |
| `Hash` | spin | Alpha-beta transposition table size in MiB |
| `ArenaMB` | spin | MCGS graph arena memory budget in MiB |
| `SyzygyPath` | string | Path(s) to Syzygy endgame tablebases |
| `WeightsFile` | string | Path to `.finn` neural network weights for GPU evaluation |
| `NnueFile` | string | Path to Threat-NNUE weights file (overrides embedded bootstrap net) |
| `Ponder` | check | Enable opponent-turn pondering |
| `OwnBook` | check | Enable internal opening book lookup when configured |

## Target support

Designed for TCEC Season 31 Linux hosts (Ubuntu 24.04 / 26.04) and rented CUDA 12 cloud GPUs. `crates/finn-gpu/build.rs` compiles device code for SM 80, 86, 89, 90, and 120 (with PTX `compute_120`).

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

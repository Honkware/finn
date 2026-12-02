# TCEC Engine Questionnaire v2.4 - Finn

## 1. Engine Identity & Authorship

| Field | Value |
|---|---|
| Engine Name | Finn (`id name Finn 0.1.0`) |
| Author / Maintainer | Honkware (`id author Honkware`) |
| Source Repository | https://github.com/Honkware/finn |
| License | GPL-3.0-only (full source code and training scripts published in the repository) |
| Protocol | UCI (Universal Chess Interface) |
| Binary Build Command | `./scripts/update.sh --cuda /path/to/finn` (Rust 2024 + CUDA C++17 fatbin targeting `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`, and PTX `compute_120`) |

## 2. Originality & TCEC Rules Compliance
Finn is written from scratch as a clean-room six-crate Rust workspace (`finn-core`, `finn-ab`, `finn-gpu`, `finn-mcgs`, `finn-hybrid`, `finn-uci`) paired with custom CUDA C++17 kernels (`smolgen_mha.cu`, `looped_block.cu`, `graph_runner.cu`) and an original PyTorch training stack (`train/`).

- **Engine Code (100% original):** Bitboard move generation, magic attacks, Threat-Input SCReLU NNUE (`FNNUE001`/`FNNUE002`/`FNNUE003`), Lazy-SMP alpha-beta co-processor, flat-arena transposition-DAG MCGS, asymmetric hard-clamping hybrid coordinator, and CUDA FP16 WMMA / cuBLAS graph runner are all implemented from scratch in this repository.
- **Training Code (100% original):** `train/models/looped_smolgen.py`, `train/train_transformer.py` (MuonAdamW + dual-tier consistency + EMA + symmetric STM), `train/train_nnue.py` (8 horizontally-mirrored king buckets x 8 material output buckets), `train/selfplay_gen.py`, and `train/co_train.py` are original implementations.
- **Training Data Provenance:**
  - Transformer weights: open Lc0 `test80` V6 training chunks (8-ply history, soft MCTS policies, WDL, MLH) combined with Finn-generated 8-ply self-play games (`FINN_SELFPLAY_LOG`) and Finn GPU-vs-AB Phase 4 tactical disagreement records (`FINN_DISAGREE_LOG`).
  - Threat-NNUE weights (`FNNUE003`): open Lichess chess-position evaluations (quiet filtered positions, depth >= 18) plus Finn Phase 4 disagreement positions.
  - No Stockfish, Lc0, or third-party engine binaries or source files are bundled or copied.

## 3. Architecture Summary
- **GPU Backbone (`finn-gpu`):** Looped Smolgen Transformer (`FINNWT01` format, 64-byte aligned FP16/INT8 tensors) with Tier-1 (`k=2` recurrent loops) and Tier-2 (`k=4` recurrent loops) state handoff, evaluated through bucketed CUDA Graphs (`B in {32, 64, 128, 256, 512}`).
  - Medium profile: ~26M parameters (`d_model=384`, 12 heads, `d_ff=1024`, 1 prelude + 4x{2,4} looped + 1 coda).
  - Frontier profile: ~119M parameters (`d_model=768`, 24 heads, `d_ff=2048`, 2 prelude + 8x{2,4} looped + 2 coda).
- **Tree Search (`finn-mcgs`):** Lock-free flat-arena Transposition-DAG MCGS with path-local GHI repetition/50-move guards, MLH tie-breaking, and asymmetric CPU-to-GPU hard clamping.
- **CPU Co-Processor (`finn-ab`):** Always-on Lazy-SMP iterative-deepening alpha-beta search with Threat-Input SCReLU NNUE (`FNNUE003`: 6,336 features across 8 king buckets + threat features, `L1=512`, 8 output buckets), RFP, razoring, NMP, IIR, LMP, singular extensions, countermoves, correction history, and root blunder verification.
- **Endgame Tablebases:** Optional Fathom Syzygy WDL/DTZ probing compiled via `--features syzygy` and configured via `SyzygyPath`.

## 4. Target TCEC Hardware & Recommended Options
Tested on Linux x86_64 with NVIDIA CUDA 12.4-12.8; targets the TCEC GPU server (`2x AMD EPYC 9175F` 32c/64t, `8x NVIDIA RTX 5090` `sm_120`, 256 GiB RAM budget, 3-7 piece Syzygy).

Recommended TCEC UCI configuration:
- `GPUs`: `0,1,2,3,4,5,6,7` (or assigned GPU indices)
- `GpuThreads`: `16` (2 host feeders per GPU)
- `Threads`: `48` (remaining CPU cores for Lazy-SMP root/leaf AB)
- `Hash`: `32768` (32 GiB AB transposition table)
- `ArenaMB`: `65536` (64 GiB MCGS graph arena)
- `MaxBatchSize`: `256`
- `PolicyTemp`: `100`
- `CPuct`: `175`
- `Tier2UncTau`: `42`
- `Tier2EntTau`: `280`
- `SyzygyPath`: `/path/to/syzygy`
- `WeightsFile`: `/path/to/finn_weights.finn`
- `NnueFile`: `/path/to/finn_nnue.fnnue`
- `Ponder`: `false` (or per TCEC league setting)
- `OwnBook`: `false`

## 5. Verified Measurements (Single NVIDIA L4 `sm_89`)
- Raw CUDA Graph throughput (`cuda_bench`, `B=64..512`, FP16 WMMA): `7.75 kn/s` (Medium 26M), `2.95 kn/s` (Frontier 119M), `1.000000` cosine parity vs CPU FP32 reference.
- Live hybrid UCI search throughput (`finn_cuda_v7`, Medium 26M + `FNNUE003`, 6 CPU / 2 GPU threads): `5.6-7.15 kn/s` on L4.
- Test suite: 54/54 Rust release tests + 22/22 Python tests passing, zero `clippy -D warnings` diagnostics.

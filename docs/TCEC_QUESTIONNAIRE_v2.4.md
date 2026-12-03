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

- **Engine Code (100% original):** Bitboard move generation, magic attacks, lazy fused-SIMD Threat-Input Pairwise SCReLU NNUE (`FNNUE001`..`004`), Lazy-SMP alpha-beta co-processor with helper depth diversity, flat-arena transposition-DAG MCGS, asymmetric hard-clamping hybrid coordinator, and 256B-aligned CUDA FP16 WMMA / cuBLAS graph runner are all implemented from scratch in this repository.
- **Training Code (100% original):** `train/models/looped_smolgen.py`, `train/train_transformer.py` (MuonAdamW + WSD + progressive loop curriculum + Rho-1 hard mining + direct Tier-1/Tier-2 supervision + EMA + symmetric STM), `train/train_nnue.py` (`FNNUE004` `L1=1536` Pairwise SCReLU across 8 king buckets x 8 output buckets), `train/codistill_nnue.py` (Cross-Paradigm Transformer-to-NNUE co-distillation), `train/selfplay_gen.py`, and `train/co_train.py` are original implementations.
- **Training Data Provenance:**
  - Transformer weights: open Lc0 `test80` V6 training chunks (8-ply history, soft MCTS policies, WDL, MLH) combined with Finn-generated 8-ply self-play games (`FINN_SELFPLAY_LOG`) and Finn GPU-vs-AB Phase 4 tactical disagreement records (`FINN_DISAGREE_LOG`).
  - Threat-NNUE weights (`FNNUE004`): open Lichess chess-position evaluations (35.57M quiet filtered positions, depth >= 20), Cross-Paradigm co-distillation from Finn's own `Frontier 119M` Transformer, and Finn Phase 4 disagreement positions.
  - No Stockfish, Lc0, or third-party engine binaries or source files are bundled or copied.

## 3. Architecture Summary
- **GPU Backbone (`finn-gpu`):** Looped Smolgen Transformer (`FINNWT01` format, 64-byte aligned FP16/INT8 tensors, 256-byte TMA-aligned device slab) with fused Gate+Up GEMM, FP16 Smolgen bias, single-pass `float4` RMSNorm, bank-conflict-free WMMA MHA, and Tier-1 (`k=2`) / Tier-2 (`k=4`) state handoff evaluated through bucketed CUDA Graphs (`B in {32, 64, 128, 256, 512}`).
  - Medium profile: ~26M parameters (`d_model=384`, 12 heads, `d_ff=1024`, 1 prelude + 4x{2,4} looped + 1 coda).
  - Frontier profile: ~119M parameters (`d_model=768`, 24 heads, `d_ff=2048`, 2 prelude + 8x{2,4} looped + 2 coda).
- **Tree Search (`finn-mcgs`):** Lock-free flat-arena Transposition-DAG MCGS with path-local GHI repetition/50-move guards, MLH tie-breaking, and asymmetric CPU-to-GPU hard clamping.
- **CPU Co-Processor (`finn-ab`):** Always-on Lazy-SMP iterative-deepening alpha-beta search (up to depth 96 with staggered helper depth diversity) with lazy fused-SIMD `FNNUE004` (`L1=1536` Pairwise SCReLU, AVX2/AVX-512), TT static-eval reuse, RFP, razoring, NMP, IIR, LMP, capture-history LMR, singular extensions, countermoves, pawn/non-pawn/continuation corrhist, SEE, QS, and interior Syzygy WDL probing.
- **Endgame Tablebases:** Fathom Syzygy WDL interior + instant root DTZ move probing (with 3-fold repetition guard) compiled via `--features syzygy` and configured via `SyzygyPath`.

## 4. Target TCEC Hardware & Recommended Options
Tested on Linux x86_64 with NVIDIA CUDA 12.4-12.8; targets TCEC Season 30/31 hybrid CPU+GPU rules on the TCEC GPU server (`2x AMD EPYC 9175F` 32c/64t, `8x NVIDIA RTX 5090` `sm_120`, 256 GiB RAM budget, 3-7 piece Syzygy).

Recommended TCEC UCI configuration:
- `GPUs`: `0,1,2,3,4,5,6,7` (or assigned GPU indices)
- `GpuThreads`: `16` (2 host feeders per GPU)
- `Threads`: `48` (remaining CPU cores for Lazy-SMP root/leaf AB)
- `Hash`: `32768` (32 GiB AB transposition table)
- `ArenaMB`: `65536` (64 GiB MCGS graph arena)
- `MaxBatchSize`: `256` (use `64` for single-GPU blitz)
- `PolicyTemp`: `100`
- `CPuct`: `175`
- `Tier2UncTau`: `42`
- `Tier2EntTau`: `280`
- `SyzygyPath`: `/path/to/syzygy`
- `WeightsFile`: `/path/to/finn_weights.finn`
- `NnueFile`: `/path/to/finn_nnue.fnnue`
- `Ponder`: `false` (or per TCEC league setting)
- `OwnBook`: `false`

## 5. Verified Measurements (NVIDIA RTX PRO 6000 Blackwell `sm_120`)
- Raw CUDA Graph throughput (`cuda_bench`, `e05f1bf`, FP32-acc aligned TMA, `1.000000` cosine parity vs CPU FP32 reference, `max_abs_err=5.982e-5`):
  - **Frontier 119M** (20/36 eff. layers): `8.04 / 8.85 kn/s` (`B=32`), `10.31 / 11.42 kn/s` (`B=64`), `11.49 / 12.76 kn/s` (`B=128`), `11.48 / 12.78 kn/s` (`B=512`).
  - **Medium 26M** (10/18 eff. layers): `37.11 / 41.72 kn/s` (`B=32`), `47.49 / 53.48 kn/s` (`B=64`), `56.38 / 65.48 kn/s` (`B=128`), `63.82 / 72.01 kn/s` (`B=256`).
- Threat-NNUE (`FNNUE004 L1=1536`, 35.57M quiet depth-20+ positions, `val_mse=0.005454`) + Lazy/Fused-SIMD + 3-4-5 Syzygy: `+149.8 +/- 84.8 Elo` (`22.5/32 @ 5+0.1`) over `FNNUE004` 11.6M v1 (~`+200 Elo` over `FNNUE003-512`).
- Test suite: 57/57 Rust release tests (standard + `--features finn-core/syzygy`) + 26/26 Python tests passing, zero `clippy -D warnings` diagnostics.

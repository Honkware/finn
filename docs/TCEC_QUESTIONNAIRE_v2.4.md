# TCEC Engine Questionnaire v2.4 - Finn

## 1. Engine Identity & Authorship

| Field | Value |
|---|---|
| Engine Name | Finn (`id name Finn 0.1.0`) |
| Author / Maintainer | Honkware (`id author Honkware`) |
| Source Repository | https://github.com/Honkware/finn |
| License | GPL-3.0-only (full engine source code and training scripts published in the repository) |
| Protocol | UCI (Universal Chess Interface) |
| Binary Build Command | `./scripts/update.sh --cuda --syzygy /path/to/finn` (Rust 2024 + CUDA C++17 fatbin targeting `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`, and PTX `compute_120`) |

## 2. Originality, Clean-Room Provenance & TCEC Compliance
Finn is written from scratch as a six-crate Rust workspace (`finn-core`, `finn-ab`, `finn-gpu`, `finn-mcgs`, `finn-hybrid`, `finn-uci`) paired with custom CUDA C++17 kernels (`smolgen_mha.cu`, `looped_block.cu`, `graph_runner.cu`) and a PyTorch training stack (`train/`).

- **Engine Code (100% original):** Bitboard move generation, magic attack tables, incremental Threat-Input Pairwise SCReLU NNUE (`FNNUE001`..`FNNUE006`), Lazy-SMP iterative-deepening alpha-beta search with staggered helper depth diversity, asynchronous interior GPU oracle (`AbPrimary`), flat-arena transposition-DAG MCGS, and CUDA FP16/INT8 graph runner are implemented from scratch in this repository.
- **Training Code (100% original):** Native Rust self-play generator (`finn-datagen`), `train/models/looped_smolgen.py`, `train/train_transformer.py` (Muon + AdamW, WSD-sqrt schedule, FP8 dynamic training with BF16 cooldown, progressive loop curriculum, EMA, symmetric STM), `train/train_nnue.py` (`FNNUE006` Pairwise SCReLU with 32 king buckets, threat features, PSQT bypass, factorizer, WDL scale calibration, checkpoint soup, and calibrated LwF polish), and `train/permute_fnnue_v5.py` are original implementations.
- **Training Data Provenance (100% clean-room self-play, TCEC NNUE Guideline #3 compliant):**
  - **Competition NNUE (`gen10_tcec_768_v6_final_perm.fnnue`, `FNNUE006 L1=768`, 42 MB):** Trained strictly from random initialization on 144,788,781 positions (557 bitpacked shards) generated exclusively by Finn's own `finn-datagen` self-play using Finn's prior clean-room `tcec_gen9_2048_perm.fnnue` (`7k-20k` node searches, TD-lambda 0.45, randomized neutral/asymmetric openings including 10% DFRC). Zero third-party engine evaluations, Stockfish labels, Lichess eval dumps, or external checkpoints were used in initialization, training, or distillation.
  - **Competition GPU Transformer (`ld_tcec_v6_clean.finn`, `looped_deep` INT8, 31 MB):** Warm-started strictly from Finn's prior clean-room `tcec_ld_60m_v5.finn` (`finn-datagen` lineage) and trained for 155,000 additional steps across 73.1M policy/WDL/MLH positions (279 clean-room `sp_g9_*` shards) generated exclusively by Finn's `finn-datagen`.
  - **Third-Party Code:** Only Fathom (optional C Syzygy tablebase probing library, compiled when `--features syzygy` is enabled). No Stockfish, Lc0, or other chess engine source files, binaries, or weights are bundled or copied.
- **AI Assistance Disclosure (Q5):** Coding agents / LLMs were used as interactive engineering assistants during implementation, refactoring, debugging, and training-pipeline scripting under direct author design, review, and empirical SPRT/test verification. All architecture decisions, training runs, and release checks were directed and validated by the author.

## 3. Architecture Summary
- **Primary Hybrid Mode (`SearchMode=AbPrimary`):** Always-on Lazy-SMP alpha-beta search (`finn-ab`) paired with an asynchronous lock-free GPU interior oracle (`finn-gpu` + `finn-ab/src/oracle.rs`). Root and shallow PV-corridor positions are evaluated in coalesced GPU batches via `LD_TCEC_v6_Clean`, blending strategic value residuals (`55%` middlegame / `40%` endgame, clamped to `+/-360cp`, `min_depth=3`, `prefetch_max_ply=6`) and policy priors into alpha-beta move ordering and LMR while alpha-beta owns full tactical verification.
- **Pure CPU Mode (`SearchMode=AbOnly`):** Lazy-SMP alpha-beta search with incremental AVX-512 VNNI / AVX2 `FNNUE006` (`L1=768` Pairwise SCReLU across 32 king buckets, 8 output buckets, direct PSQT bypass, and piece-threat inputs; `76.8%` zero-chunk sparsity after neuron permutation), TT static-eval reuse, RFP, razoring, NMP with TT-upper guard, ProbCut, IIR, LMP, quiet/threat/capture history, singular extensions, multi-table correction history (pawn, non-pawn, major, minor, continuation), SEE, QS, and interior Syzygy WDL + root DTZ probing.
- **GPU Backbone (`finn-gpu`):** Weight-tied Looped Smolgen Transformer (`FINNWT01` format, 64-byte aligned INT8/FP16 tensors) evaluated through bucketed CUDA Graphs (`B in {32, 64, 128, 256, 512}`).

## 4. Target TCEC Hardware & Recommended UCI Options
Tested on Linux x86_64 with NVIDIA CUDA 12.9 (`sm_89` L40S and `sm_120` RTX 5090); targets TCEC CPU and Hybrid GPU leagues.

Recommended TCEC Hybrid GPU UCI configuration (`SearchMode=AbPrimary`):
- `SearchMode`: `AbPrimary` (use `AbOnly` for CPU-only divisions)
- `GPUs`: `0,1,2,3,4,5,6,7` (or assigned GPU indices)
- `Threads`: `48` (or assigned CPU thread count)
- `Hash`: `32768` (or assigned memory budget in MiB)
- `MaxBatchSize`: `256` (use `64` for single-GPU blitz)
- `SyzygyPath`: `/path/to/syzygy`
- `WeightsFile`: `/path/to/ld_tcec_v6_clean.finn`
- `NnueFile`: `/path/to/gen10_tcec_768_v6_final_perm.fnnue`
- `Ponder`: `false` (or per TCEC league setting)
- `OwnBook`: `false`

## 5. Verified Gen 10 Measurements
All competition weights below are 100% clean-room (`sp_g9_*` self-play only), benchmarked with `fastchess` at `10+0.1` (`Hash=64`, `Threads=1`, 3-4-5 Syzygy adjudication, 0 forfeits / 0 illegal moves across 1,280 total gauntlet games on 44-core Intel Xeon Platinum 8558 Emerald Rapids + 4x NVIDIA L40S 48GB):

- **Clean-room 3-way NNUE Playoff (`144.8M` shards, `48g 10+0.1`, `AbOnly`):**
  - `Gen10_TCEC_768_V6_Final` vs `Gen10_TCEC_1024_V6_Final`: **`28.5/48 (+65.9 Elo, W13/D31/L4)`**
  - `Gen10_TCEC_768_V6_Final` vs `Gen10_TCEC_1280_V6_Final`: **`29.0/48 (+73.5 Elo, W16/D26/L6)`**
- **640-Game Top-10 Boss Gauntlet (`Gen10_TCEC_768_V6_Final` + `ld_tcec_v6_clean.finn`, `64g/boss` each for `AbOnly` and `AbPrimary`, BayesElo anchored `SF19_Full = 3800`):**
  - **`Finn_AbPrimary` (1x L40S):** **`3494 (+30/-31)`** (`54.0/320`, `34%` draws, `+142 Elo` over `AbOnly`, `99%` LOS)
    - vs `SF19_Full`: `7.0/64 (-364.3 Elo, W0/D14/L50)`
    - vs `Reckless`: `8.5/64 (-325.9 Elo, W0/D17/L47)`
    - vs `PlentyChess`: `13.0/64 (-237.5 Elo, W0/D26/L38)`
    - vs `Viridithas`: `13.0/64 (-237.5 Elo, W0/D26/L38)`
    - vs `Stormphrax 8.0`: `12.5/64 (-246.0 Elo, W0/D25/L39)`
  - **`Finn_AbOnly` (1 CPU thread):** **`3352 (+39/-43)`** (`25.0/320`, including `7.5/64` with `W1/D13/L50` vs `Viridithas` and `8.0/64` vs `Stormphrax 8.0`)
- **Multi-Thread & Multi-GPU Stability (`Threads=44`, `Hash=8192`, `4x L40S`, 5s search):**
  - `AbOnly`: `390 kn/s` (`1T`) -> `18.55 Mn/s` (`44T`, `47.6x` scaling, depth `31`, exit `0`)
  - `AbPrimary`: `421 kn/s` (`1T + 1x L40S`) -> `13.69 Mn/s` (`44T + 4x L40S`, `32.5x` scaling, depth `29`, exit `0`)
- **Compute Credit:** Gen 10 self-play, training, and benchmarking were powered by a CloudRift AI Grant (https://cloudrift.ai/), including RTX 5090 kernel benchmarks using CloudRift Emmy (https://github.com/cloudrift-ai/emmy).

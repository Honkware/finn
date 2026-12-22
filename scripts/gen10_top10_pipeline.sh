#!/usr/bin/env bash
set -euo pipefail

# Turnkey Gen-10 Top-10 training and evaluation pipeline for Finn.
# Runs on any single- or multi-GPU Linux host (B200, H100, A100, L40S, RTX PRO 6000).

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data_gen10}"
WEIGHTS_DIR="${WEIGHTS_DIR:-${REPO_ROOT}/weights_gen10}"
GEN9_S2="${GEN9_S2:-${WEIGHTS_DIR}/tcec_gen9_2048_perm.fnnue}"
LICHESS_TSV="${LICHESS_TSV:-}"
SYZYGY_DIR="${SYZYGY_DIR:-}"
CPU_THREADS="${CPU_THREADS:-$(nproc)}"
SP_POSITIONS="${SP_POSITIONS:-150000000}"
BASE_EPOCHS="${BASE_EPOCHS:-6}"
POLISH_EPOCHS="${POLISH_EPOCHS:-4}"
SMALL_EPOCHS="${SMALL_EPOCHS:-5}"
LD_STEPS="${LD_STEPS:-35000}"
BATCH_SIZE="${BATCH_SIZE:-16384}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${DATA_DIR}" "${WEIGHTS_DIR}"
cd "${REPO_ROOT}"

echo "[gen10] Stage 0: building native fat-LTO finn and finn-datagen"
RUSTFLAGS="-C target-cpu=native" cargo build --release -p finn-uci --bins
FINN_BIN="${REPO_ROOT}/target/release/finn"
DATAGEN_BIN="${REPO_ROOT}/target/release/finn-datagen"

LI_V6_DIR="${DATA_DIR}/lichess_v6_npy"
SP_V6_DIR="${DATA_DIR}/gen10_sp_v6_npy"
SP_POL_DIR="${DATA_DIR}/gen10_sp_pol_npy"
LI_POL_DIR="${DATA_DIR}/lichess_pol_npy"

if [[ -n "${LICHESS_TSV}" && -f "${LICHESS_TSV}" && ! -d "${LI_V6_DIR}" ]]; then
    echo "[gen10] Stage 1A: ingesting depth-20+ TSV into FNNUE006 (32-bucket) shards"
    mkdir -p "${LI_V6_DIR}" "${LI_POL_DIR}"
    "${DATAGEN_BIN}" \
        --arch v6 \
        --ingest-tsv "${LICHESS_TSV}" \
        --npy-dir "${LI_V6_DIR}" \
        --policy-npy-dir "${LI_POL_DIR}" \
        --td-scale-cp 175 \
        --threads "${CPU_THREADS}" \
        --shard-size 524288 \
        --policy-shard-size 262144
fi

if [[ "${SP_POSITIONS}" -gt 0 && ! -d "${SP_V6_DIR}" ]]; then
    echo "[gen10] Stage 1B: generating ${SP_POSITIONS} deep Gen9_S2 V6 self-play positions"
    mkdir -p "${SP_V6_DIR}" "${SP_POL_DIR}"
    SYZ_ARGS=()
    if [[ -n "${SYZYGY_DIR}" && -d "${SYZYGY_DIR}" ]]; then
        SYZ_ARGS=(--syzygy "${SYZYGY_DIR}")
    fi
    "${DATAGEN_BIN}" \
        --arch v6 \
        --nnue "${GEN9_S2}" \
        "${SYZ_ARGS[@]}" \
        --npy-dir "${SP_V6_DIR}" \
        --policy-npy-dir "${SP_POL_DIR}" \
        --positions "${SP_POSITIONS}" \
        --threads "${CPU_THREADS}" \
        --fast-nodes 10000 --soft-fast-nodes 6000 \
        --deep-nodes 30000 --soft-deep-nodes 18000 \
        --full-prob-pct 15 --surprise-cp 170 \
        --save-fast --policy-prob-pct 100 \
        --dfrc-pct 45 --random-plies 8 --max-open-cp 240 \
        --td-lambda 0.45 --td-blunder-cp 150 --td-scale-cp 175 \
        --shard-size 262144 --policy-shard-size 262144
fi

TRAIN_DIRS=()
DIR_WEIGHTS=()
if [[ -d "${LI_V6_DIR}" ]]; then
    TRAIN_DIRS+=("${LI_V6_DIR}")
    DIR_WEIGHTS+=("1.0")
fi
if [[ -d "${SP_V6_DIR}" ]]; then
    TRAIN_DIRS+=("${SP_V6_DIR}")
    DIR_WEIGHTS+=("1.8")
fi
if [[ "${#TRAIN_DIRS[@]}" -eq 0 ]]; then
    echo "[gen10] ERROR: no V6 shard directories found under ${DATA_DIR}" >&2
    exit 1
fi
DW_CSV="$(IFS=,; echo "${DIR_WEIGHTS[*]}")"

BIG_BASE_RAW="${WEIGHTS_DIR}/gen10_big_3072_v6_base_raw.fnnue"
BIG_BASE_PERM="${WEIGHTS_DIR}/gen10_big_3072_v6_base_perm.fnnue"
BIG_BASE_CKPT="${WEIGHTS_DIR}/gen10_big_3072_v6_base.pt"
WIDEN_ARGS=()
if [[ -f "${GEN9_S2}" ]]; then
    WIDEN_ARGS=(--widen-from "${GEN9_S2}")
fi

echo "[gen10] Stage 2A: training Gen10_Big_3072_V6 (32 king buckets + PSQT bypass + L1=3072)"
PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -m train.train_nnue \
    "${TRAIN_DIRS[@]}" \
    --dir-weights "${DW_CSV}" \
    "${WIDEN_ARGS[@]}" \
    --arch v6 \
    --l1-size 3072 \
    --out "${BIG_BASE_RAW}" \
    --save-ckpt "${BIG_BASE_CKPT}" \
    --factorizer --bf16 --compile \
    --wdl-scale 200 --target-wdl-scale 200 \
    --loss-power 2.45 --qp-asymmetry 0.23 \
    --ft-weight-decay 0.02 --factorizer-weight-decay 4e-5 --dense-weight-decay 0.0 \
    --ft-bucket-lr-mult 0.25 --threat-lr-mult 0.5 \
    --wdl-blend-start 0.85 --wdl-blend-end 0.60 \
    --bucket-balance-alpha 0.25 \
    --lr-schedule wsd --wsd-decay-frac 0.25 \
    --epochs "${BASE_EPOCHS}" --batch-size "${BATCH_SIZE}" \
    --lr 1.0e-3 --soup-k 3 --val-frac 0.005

PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -m train.permute_fnnue_v5 \
    --input "${BIG_BASE_RAW}" \
    --output "${BIG_BASE_PERM}" \
    --npy-dir "${TRAIN_DIRS[0]}"

BIG_FINAL_RAW="${WEIGHTS_DIR}/gen10_big_3072_v6_final_raw.fnnue"
BIG_FINAL_PERM="${WEIGHTS_DIR}/gen10_big_3072_v6_final_perm.fnnue"
if [[ -d "${SP_V6_DIR}" ]]; then
    echo "[gen10] Stage 2B: LwF self-play polish on deep Gen10 V6 shards"
    PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -m train.train_nnue \
        "${SP_V6_DIR}" \
        --arch v6 \
        --init-ckpt "${BIG_BASE_CKPT}" \
        --lwf-teacher "${BIG_BASE_PERM}" --lwf-alpha 0.25 \
        --l1-size 3072 \
        --out "${BIG_FINAL_RAW}" \
        --factorizer --bf16 --compile \
        --wdl-scale 200 --target-wdl-scale 200 \
        --loss-power 2.45 --qp-asymmetry 0.23 \
        --ft-weight-decay 0.02 --factorizer-weight-decay 4e-5 --dense-weight-decay 0.0 \
        --ft-bucket-lr-mult 0.25 --threat-lr-mult 0.5 \
        --wdl-blend-start 0.85 --wdl-blend-end 0.60 \
        --bucket-balance-alpha 0.20 \
        --lr-schedule wsd --wsd-decay-frac 0.30 \
        --epochs "${POLISH_EPOCHS}" --batch-size "${BATCH_SIZE}" \
        --lr 2.5e-4 --soup-k 3 --val-frac 0.01

    PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -m train.permute_fnnue_v5 \
        --input "${BIG_FINAL_RAW}" \
        --output "${BIG_FINAL_PERM}" \
        --npy-dir "${SP_V6_DIR}"
else
    cp "${BIG_BASE_PERM}" "${BIG_FINAL_PERM}"
fi

SMALL_RAW="${WEIGHTS_DIR}/gen10_small_128_v6_raw.fnnue"
SMALL_PERM="${WEIGHTS_DIR}/gen10_small_128_v6_perm.fnnue"
echo "[gen10] Stage 3: training matched 200-scale Gen10_Small_128_V6"
PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -m train.train_nnue \
    "${TRAIN_DIRS[@]}" \
    --dir-weights "${DW_CSV}" \
    --arch v6 \
    --l1-size 128 \
    --out "${SMALL_RAW}" \
    --factorizer --bf16 --compile \
    --wdl-scale 200 --target-wdl-scale 200 \
    --loss-power 2.45 --qp-asymmetry 0.23 \
    --ft-weight-decay 0.02 --factorizer-weight-decay 4e-5 --dense-weight-decay 0.0 \
    --wdl-blend-start 0.85 --wdl-blend-end 0.60 \
    --bucket-balance-alpha 0.25 \
    --lr-schedule wsd --wsd-decay-frac 0.25 \
    --epochs "${SMALL_EPOCHS}" --batch-size "${BATCH_SIZE}" \
    --lr 2.0e-3 --soup-k 3 --val-frac 0.005

PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -m train.permute_fnnue_v5 \
    --input "${SMALL_RAW}" \
    --output "${SMALL_PERM}" \
    --npy-dir "${TRAIN_DIRS[0]}"

POL_DIRS=()
[[ -d "${LI_POL_DIR}" ]] && POL_DIRS+=("${LI_POL_DIR}")
[[ -d "${SP_POL_DIR}" ]] && POL_DIRS+=("${SP_POL_DIR}")
if [[ "${#POL_DIRS[@]}" -gt 0 ]]; then
    echo "[gen10] Stage 4: training LD_TCEC_v6 Looped Transformer (${LD_STEPS} steps)"
    POL_MIX_DIR="${DATA_DIR}/pol_mix_tmp"
    rm -rf "${POL_MIX_DIR}" && mkdir -p "${POL_MIX_DIR}"
    for d in "${POL_DIRS[@]}"; do
        for f in "${d}"/*.npy; do
            [[ -e "$f" ]] && ln -sf "$f" "${POL_MIX_DIR}/$(basename "$f")"
        done
    done
    INIT_FINN_ARGS=()
    if [[ -f "${WEIGHTS_DIR}/tcec_ld_60m_v5.finn" ]]; then
        INIT_FINN_ARGS=(--init-finn "${WEIGHTS_DIR}/tcec_ld_60m_v5.finn")
    fi
    PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -m train.train_transformer \
        --config looped_deep \
        "${INIT_FINN_ARGS[@]}" \
        --data-dir "${POL_MIX_DIR}" \
        --steps "${LD_STEPS}" --batch-size 1024 \
        --lr 1.8e-3 --adamw-lr 2.5e-4 --warmup-steps 300 \
        --lr-schedule wsd_sqrt --decay-frac 0.25 \
        --fp8 --fp8-bf16-cooldown --normuon-beta2 0.95 \
        --hard-mine-gamma 0.3 --tier2-amortize-weight 0.25 --decided-keep-prob 0.35 \
        --max-ram-shards 96 --ema-decay 0.999 --ema-every 2 \
        --symmetric-stm --compile --save-every 5000 \
        --save-ckpt "${WEIGHTS_DIR}/ld_tcec_v6.pt" \
        --output-finn "${WEIGHTS_DIR}/ld_tcec_v6.finn" \
        --quant-mode int8
fi

echo "[gen10] DONE"
echo "  Binary:     ${FINN_BIN}"
echo "  Big NNUE:   ${BIG_FINAL_PERM}"
echo "  Small NNUE: ${SMALL_PERM}"
echo "  GPU Oracle: ${WEIGHTS_DIR}/ld_tcec_v6.finn"

#!/usr/bin/env bash
set -euo pipefail

# Spawn disjoint --cpu-offset finn-datagen workers across 180 vCPUs with live background rsync to the training hub.
DATAGEN_BIN="${DATAGEN_BIN:?DATAGEN_BIN required}"
NNUE_FILE="${NNUE_FILE:?NNUE_FILE required}"
SMALL_NNUE_FILE="${SMALL_NNUE_FILE:-}"
SMALL_THRESH="${SMALL_THRESH:-960}"
SYZYGY_DIR="${SYZYGY_DIR:-/workspace/syzygy345}"
OUT_NPY="${OUT_NPY:?OUT_NPY required}"
OUT_POL="${OUT_POL:-}"
WORKERS="${WORKERS:-6}"
THREADS_PER_WORKER="${THREADS_PER_WORKER:-30}"
TOTAL_POSITIONS="${TOTAL_POSITIONS:-300000000}"
SEED_BASE="${SEED_BASE:-20261222}"
FAST_NODES="${FAST_NODES:-10000}"
SOFT_FAST_NODES="${SOFT_FAST_NODES:-6000}"
DEEP_NODES="${DEEP_NODES:-30000}"
SOFT_DEEP_NODES="${SOFT_DEEP_NODES:-18000}"
POLICY_PROB_PCT="${POLICY_PROB_PCT:-40}"
RSYNC_DEST="${RSYNC_DEST:-}"
RSYNC_SSH="${RSYNC_SSH:-ssh -o StrictHostKeyChecking=no}"
FINN_TUNE_PARAMS="${FINN_TUNE_PARAMS:-}"
export FINN_TUNE_PARAMS

mkdir -p "${OUT_NPY}"
if [[ -n "${OUT_POL}" ]]; then
    mkdir -p "${OUT_POL}"
fi

POS_PER_WORKER=$(( (TOTAL_POSITIONS + WORKERS - 1) / WORKERS ))

SYNC_PID=""
if [[ -n "${RSYNC_DEST}" ]]; then
    (
        while true; do
            rsync -a --partial --min-size=1024 -e "${RSYNC_SSH}" "${OUT_NPY}/" "${RSYNC_DEST}/v6/" || true
            if [[ -n "${OUT_POL}" ]]; then
                rsync -a --partial --min-size=1024 -e "${RSYNC_SSH}" "${OUT_POL}/" "${RSYNC_DEST}/pol/" || true
            fi
            sleep 45
        done
    ) &
    SYNC_PID=$!
fi

cleanup() {
    if [[ -n "${SYNC_PID}" ]]; then
        kill "${SYNC_PID}" 2>/dev/null || true
        wait "${SYNC_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

PIDS=()
for (( w = 0; w < WORKERS; w++ )); do
    CPU_OFF=$(( w * THREADS_PER_WORKER ))
    SEED=$(( SEED_BASE + w * 7919 ))
    EXTRA=()
    if [[ -n "${SMALL_NNUE_FILE}" && -f "${SMALL_NNUE_FILE}" ]]; then
        EXTRA+=(--small-nnue "${SMALL_NNUE_FILE}" --small-thresh "${SMALL_THRESH}")
    fi
    if [[ -n "${OUT_POL}" ]]; then
        EXTRA+=(--policy-npy-dir "${OUT_POL}" --policy-shard-size 262144 --policy-prob-pct "${POLICY_PROB_PCT}")
    fi
    "${DATAGEN_BIN}" \
        --arch v6 \
        --nnue "${NNUE_FILE}" \
        --syzygy "${SYZYGY_DIR}" \
        "${EXTRA[@]}" \
        --npy-dir "${OUT_NPY}" \
        --shard-prefix "sp_w${w}" \
        --shard-size 262144 \
        --threads "${THREADS_PER_WORKER}" \
        --cpu-offset "${CPU_OFF}" \
        --positions "${POS_PER_WORKER}" \
        --soft-fast-nodes "${SOFT_FAST_NODES}" --fast-nodes "${FAST_NODES}" \
        --soft-deep-nodes "${SOFT_DEEP_NODES}" --deep-nodes "${DEEP_NODES}" \
        --full-prob-pct 15 --surprise-cp 170 \
        --save-fast --dfrc-pct 45 --random-plies 8 --max-open-cp 240 \
        --asym-open-pct 30 --asym-max-cp 420 \
        --root-softmax-plies 4 --root-temp-cp 40.0 \
        --td-lambda 0.45 --td-blunder-cp 150 --td-scale-cp 175.0 \
        --seed "${SEED}" \
        > "${OUT_NPY}/worker_${w}.log" 2>&1 &
    PIDS+=($!)
done

FAIL=0
for pid in "${PIDS[@]}"; do
    wait "${pid}" || FAIL=1
done

# Final flush sync
if [[ -n "${RSYNC_DEST}" ]]; then
    rsync -a --partial -e "${RSYNC_SSH}" "${OUT_NPY}/" "${RSYNC_DEST}/v6/"
    if [[ -n "${OUT_POL}" ]]; then
        rsync -a --partial -e "${RSYNC_SSH}" "${OUT_POL}/" "${RSYNC_DEST}/pol/"
    fi
fi

exit "${FAIL}"

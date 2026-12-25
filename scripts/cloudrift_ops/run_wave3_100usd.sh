#!/usr/bin/env bash
# Wave 3 Gen-13 $87.10 / $100.00 CloudRift phase orchestrator.
#
# Phases (8x L40S 48GB + 192 vCPUs at $5.20/hr):
#   phase1   ($14.30, 2.75h) Stop-loss proof gate on Gen-12 weights: 4-corpus PGO,
#                            co-located 160c CPU SPSA + 16-slot 8-GPU Hybrid SPSA,
#                            BTD scale calibration, and 320g 5-boss gate.
#   phase2a  ($44.20, 8.50h) 600M cured-curriculum V6 + 200M deep Soft-Q K=8 datagen.
#   phase2b  ($22.10, 4.25h) Parallel Gen-13 V6_1024 vs V7_1024 NNUE (single-NNUE,
#                            group-L1 sparsity, wsd_sqrt), V6/V7 playoff + Gen-13 CPU SPSA,
#                            and 8-GPU calibration-safe Looped Transformer training.
#   phase2c  ($6.50,  1.25h) Final 4-corpus PGO, BTD calibration, 16-slot Hybrid
#                            recalibration, 320g-480g 5-boss gauntlet, and private HF upload.
#   Total planned: $87.10 / $100.00 hard cap ($12.90 stop-loss contingency).
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
WORKDIR="${WORKDIR:-/workspace}"
DATA_DIR="${DATA_DIR:-${WORKDIR}/data/wave3_gen13}"
ANCHOR_POL_DIR="${ANCHOR_POL_DIR:-${DATA_DIR}/pol_anchor}"
WEIGHTS_DIR="${WEIGHTS_DIR:-${WORKDIR}/weights/wave3_gen13}"
OUT_DIR="${OUT_DIR:-${WORKDIR}/out/wave3_gen13}"
STATE_DIR="${STATE_DIR:-${OUT_DIR}/state}"
BENCH_DIR="${BENCH_DIR:-${WORKDIR}/bench}"
SYZYGY_DIR="${SYZYGY_DIR:-${WORKDIR}/syzygy345}"
EPD_FILE="${EPD_FILE:-${WORKDIR}/bench/UHO_Lichess_4852_v1.epd}"

TARGET_CPU="${TARGET_CPU:-x86-64-v4}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
HF_REPO="${HF_REPO:-Honkware/finn-gen13}"
MIN_DISK_FREE_GB="${MIN_DISK_FREE_GB:-40}"
DRY_RUN="${DRY_RUN:-0}"

# Budget ledger ($87.10 planned against $100.00 hard ceiling)
BUDGET_CAP_USD="${BUDGET_CAP_USD:-100.00}"
COST_PHASE1_USD="${COST_PHASE1_USD:-14.30}"
COST_PHASE2A_USD="${COST_PHASE2A_USD:-44.20}"
COST_PHASE2B_USD="${COST_PHASE2B_USD:-22.10}"
COST_PHASE2C_USD="${COST_PHASE2C_USD:-6.50}"

# Stop-loss thresholds (mean Elo vs 5-boss pool, zero forfeits required)
GATE_P1_MIN_ELO="${GATE_P1_MIN_ELO:--185.0}"
GATE_P2C_MIN_ELO="${GATE_P2C_MIN_ELO:--120.0}"
MAX_ALLOWED_FORFEITS="${MAX_ALLOWED_FORFEITS:-0}"

# Co-location layout on 8x L40S + 192-vCPU host (reserve cores 0..31 for DDP/GPU)
DDP_GPUS="${DDP_GPUS:-0,1,2,3,4,5,6,7}"
DDP_NPROC="${DDP_NPROC:-8}"
DDP_RESERVE_CORES="${DDP_RESERVE_CORES:-32}"
SPSA_CPU_WORKERS="${SPSA_CPU_WORKERS:-160}"
SPSA_CPU_PAIRS_P1="${SPSA_CPU_PAIRS_P1:-40000}"
SPSA_HYBRID_PAIRS_P1="${SPSA_HYBRID_PAIRS_P1:-4000}"
SPSA_CPU_PAIRS_P2B="${SPSA_CPU_PAIRS_P2B:-40000}"
SPSA_HYBRID_PAIRS_P2C="${SPSA_HYBRID_PAIRS_P2C:-2000}"
SLOTS_PER_GPU="${SLOTS_PER_GPU:-2}"

# Seed artifacts from Gen 12 (Honkware/finn-gen12)
PREV_NNUE="${PREV_NNUE:-${WORKDIR}/weights/gen12/gen12_768_v2_perm.fnnue}"
PREV_ORACLE_FINN="${PREV_ORACLE_FINN:-${WORKDIR}/weights/gen12/gen12_mid60.finn}"
PREV_ORACLE_ALT_FINN="${PREV_ORACLE_ALT_FINN:-${WORKDIR}/weights/gen12/gen12_ld_31m.finn}"
ORACLE_CONFIG="${ORACLE_CONFIG:-looped_mid60}"

FINN_BIN="${OUT_DIR}/bin/finn"
DATAGEN_BIN="${OUT_DIR}/bin/finn-datagen"
GEN13_V6_RAW="${WEIGHTS_DIR}/gen13_v6_1024_raw.fnnue"
GEN13_V6_PERM="${WEIGHTS_DIR}/gen13_v6_1024_perm.fnnue"
GEN13_V6_CKPT="${WEIGHTS_DIR}/gen13_v6_1024.pt"
GEN13_V7_RAW="${WEIGHTS_DIR}/gen13_v7_1024_raw.fnnue"
GEN13_V7_PERM="${WEIGHTS_DIR}/gen13_v7_1024_perm.fnnue"
GEN13_V7_CKPT="${WEIGHTS_DIR}/gen13_v7_1024.pt"
GEN13_BEST_NNUE="${GEN13_BEST_NNUE:-${GEN13_V6_PERM}}"
GEN13_ORACLE_CKPT="${WEIGHTS_DIR}/gen13_${ORACLE_CONFIG}.pt"
GEN13_ORACLE_FINN="${WEIGHTS_DIR}/gen13_${ORACLE_CONFIG}.finn"
SPSA_CPU_P1_JSON="${OUT_DIR}/spsa_cpu_p1_gen12.json"
SPSA_HYBRID_P1_JSON="${OUT_DIR}/spsa_hybrid_p1_gen12.json"
SPSA_CPU_JSON="${OUT_DIR}/spsa_cpu_gen13.json"
SPSA_HYBRID_JSON="${OUT_DIR}/spsa_hybrid_gen13.json"
BTD_SCALE_FILE="${STATE_DIR}/btd_scale.txt"
LEDGER_FILE="${STATE_DIR}/spend_ledger.json"

if [[ -f "${REPO_ROOT}/scripts/cloudrift_ops/wave2_guard.sh" ]]; then
    # shellcheck source=/dev/null
    source "${REPO_ROOT}/scripts/cloudrift_ops/wave2_guard.sh"
fi

log() {
    printf '[wave3 %s] %s\n' "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" "$*"
}

die() {
    printf '[wave3] ERROR: %s\n' "$*" >&2
    exit 1
}

run_cmd() {
    if [[ "${DRY_RUN}" == "1" ]]; then
        printf '[wave3 DRY_RUN] %q' "$1"
        shift
        for arg in "$@"; do
            printf ' %q' "$arg"
        done
        printf '\n'
        return 0
    fi
    "$@"
}

ensure_dirs() {
    if [[ "${DRY_RUN}" == "1" ]]; then
        log "DRY_RUN: would create ${DATA_DIR}, ${WEIGHTS_DIR}, ${OUT_DIR}/bin, ${STATE_DIR}"
        return 0
    fi
    mkdir -p "${DATA_DIR}/v6" "${DATA_DIR}/pol" "${WEIGHTS_DIR}" "${OUT_DIR}/bin" "${STATE_DIR}"
}

check_disk_guard() {
    local check_path="${WORKDIR}"
    [[ -d "${check_path}" ]] || check_path="${PWD}"
    local avail_gb
    avail_gb="$(df -Pk "${check_path}" | awk 'NR==2 { printf "%.1f", $4 / 1048576.0 }')"
    if [[ "${DRY_RUN}" == "1" ]]; then
        log "disk guard check (${check_path}): ${avail_gb} GB free (min ${MIN_DISK_FREE_GB} GB)"
        return 0
    fi
    if awk -v free="${avail_gb}" -v min="${MIN_DISK_FREE_GB}" 'BEGIN { exit !(free < min) }'; then
        die "disk guard triggered on ${check_path}: ${avail_gb} GB < ${MIN_DISK_FREE_GB} GB"
    fi
}

check_budget_gate() {
    local phase="$1"
    local est_cost="$2"
    if [[ "${DRY_RUN}" == "1" ]]; then
        log "budget gate (${phase}): est=\$${est_cost} cap=\$${BUDGET_CAP_USD}"
        return 0
    fi
    "${PYTHON_BIN}" - "${LEDGER_FILE}" "${phase}" "${est_cost}" "${BUDGET_CAP_USD}" <<'PY'
import json, sys
from pathlib import Path

ledger_path = Path(sys.argv[1])
phase = sys.argv[2]
est = float(sys.argv[3])
cap = float(sys.argv[4])

data = {"phases": {}, "total_usd": 0.0}
if ledger_path.is_file():
    data = json.loads(ledger_path.read_text(encoding="utf-8"))

prior = sum(float(v) for k, v in data.get("phases", {}).items() if k != phase)
projected = prior + est
if projected > cap + 1e-6:
    sys.stderr.write(
        f"[wave3] STOP-LOSS BUDGET GATE: phase={phase} projected=${projected:.2f} > cap=${cap:.2f}\n"
    )
    sys.exit(1)
print(f"[wave3] budget gate PASS: phase={phase} prior=${prior:.2f} + est=${est:.2f} = ${projected:.2f} <= ${cap:.2f}", flush=True)
PY
}

record_phase_spend() {
    local phase="$1"
    local cost="$2"
    if [[ "${DRY_RUN}" == "1" ]]; then
        log "DRY_RUN: would record spend phase=${phase} cost=\$${cost}"
        return 0
    fi
    "${PYTHON_BIN}" - "${LEDGER_FILE}" "${phase}" "${cost}" <<'PY'
import json, os, sys
from pathlib import Path

ledger_path = Path(sys.argv[1])
phase = sys.argv[2]
cost = float(sys.argv[3])

data = {"phases": {}, "total_usd": 0.0}
if ledger_path.is_file():
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
data.setdefault("phases", {})[phase] = round(cost, 2)
data["total_usd"] = round(sum(float(v) for v in data["phases"].values()), 2)
ledger_path.parent.mkdir(parents=True, exist_ok=True)
tmp = ledger_path.with_suffix(".tmp")
tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, ledger_path)
PY
}

check_gauntlet_gate() {
    local summary_json="$1"
    local min_elo="$2"
    local label="$3"
    if [[ "${DRY_RUN}" == "1" ]]; then
        log "DRY_RUN: would enforce stop-loss gate ${label} (forfeits<=${MAX_ALLOWED_FORFEITS}, mean_elo>=${min_elo}) on ${summary_json}"
        return 0
    fi
    "${PYTHON_BIN}" - "${summary_json}" "${min_elo}" "${MAX_ALLOWED_FORFEITS}" "${label}" <<'PY'
import json, sys
from pathlib import Path

p = Path(sys.argv[1])
min_elo = float(sys.argv[2])
max_ff = int(sys.argv[3])
label = sys.argv[4]

if not p.is_file():
    sys.stderr.write(f"[wave3] STOP-LOSS GATE FAIL ({label}): missing {p}\n")
    sys.exit(1)

doc = json.loads(p.read_text(encoding="utf-8"))
ff = int(doc.get("total_forfeits", 0))
mean_elo = float(doc.get("mean_elo", -9999.0))
if ff > max_ff:
    sys.stderr.write(f"[wave3] STOP-LOSS GATE FAIL ({label}): forfeits={ff} > max={max_ff}\n")
    sys.exit(1)
if mean_elo < min_elo:
    sys.stderr.write(f"[wave3] STOP-LOSS GATE FAIL ({label}): mean_elo={mean_elo:.2f} < floor={min_elo:.2f}\n")
    sys.exit(1)
print(f"[wave3] STOP-LOSS GATE PASS ({label}): mean_elo={mean_elo:+.2f}, forfeits={ff}", flush=True)
PY
}

read_spsa_env() {
    local json_path="$1"
    local key="$2"
    if [[ ! -f "${json_path}" ]]; then
        return 0
    fi
    "${PYTHON_BIN}" - "${json_path}" "${key}" <<'PY'
import json, sys
from pathlib import Path
doc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(doc.get("env_by_group", {}).get(sys.argv[2], ""), end="")
PY
}

spsa_cpu_affinity_range() {
    local ncpus
    ncpus="$(nproc)"
    if [[ "${ncpus}" -le "${DDP_RESERVE_CORES}" ]]; then
        printf '0-%d' "$(( ncpus - 1 ))"
    else
        printf '%d-%d' "${DDP_RESERVE_CORES}" "$(( ncpus - 1 ))"
    fi
}

upload_hf_private() {
    local tag="$1"
    shift
    if [[ "${DRY_RUN}" == "1" ]]; then
        log "DRY_RUN: would upload (${tag}) to private HF repo ${HF_REPO}: $*"
        return 0
    fi
    if [[ -z "${HF_TOKEN:-}" ]]; then
        log "warning: HF_TOKEN unset; skipping private HF upload (${tag}) to ${HF_REPO}"
        return 0
    fi
    log "uploading ${tag} artifacts to private HF repo ${HF_REPO}"
    "${PYTHON_BIN}" - "${HF_REPO}" "${tag}" "$@" <<'PY'
import os, sys
from pathlib import Path
from huggingface_hub import HfApi

repo_id = sys.argv[1]
tag = sys.argv[2]
paths = [Path(p) for p in sys.argv[3:] if p]
token = os.environ.get("HF_TOKEN", "")
if not token:
    sys.exit(0)

api = HfApi(token=token)
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
for item in paths:
    if item.is_file():
        api.upload_file(
            path_or_fileobj=str(item),
            path_in_repo=f"{tag}/{item.name}",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"wave3 {tag}: upload {item.name}",
        )
    elif item.is_dir():
        api.upload_folder(
            folder_path=str(item),
            path_in_repo=f"{tag}/{item.name}",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"wave3 {tag}: upload {item.name}/",
        )
print(f"[wave3] HF private upload complete: {repo_id}/{tag}", flush=True)
PY
}

run_phase1() {
    log "=== PHASE 1: Stop-Loss Proof Gate on Gen-12 Weights (est \$${COST_PHASE1_USD}) ==="
    check_disk_guard
    check_budget_gate "phase1" "${COST_PHASE1_USD}"
    ensure_dirs

    local pgo_args=(
        --target-cpu "${TARGET_CPU}"
        --features "cuda,syzygy"
        --datagen-features "syzygy"
        --out-bin "${FINN_BIN}"
        --out-datagen-bin "${DATAGEN_BIN}"
        --lto fat
    )
    [[ -f "${PREV_NNUE}" ]] && pgo_args+=(--nnue "${PREV_NNUE}")
    [[ -f "${PREV_ORACLE_FINN}" ]] && pgo_args+=(--weights "${PREV_ORACLE_FINN}")
    [[ -d "${SYZYGY_DIR}" ]] && pgo_args+=(--syzygy "${SYZYGY_DIR}")
    [[ -f "${EPD_FILE}" ]] && pgo_args+=(--epd "${EPD_FILE}")

    run_cmd bash "${REPO_ROOT}/scripts/build_pgo.sh" "${pgo_args[@]}"

    local cpu_range
    cpu_range="$(spsa_cpu_affinity_range)"
    local spsa_pid=""
    cleanup_p1() {
        if [[ -n "${spsa_pid}" ]] && kill -0 "${spsa_pid}" 2>/dev/null; then
            kill -TERM "${spsa_pid}" 2>/dev/null || true
            wait "${spsa_pid}" 2>/dev/null || true
        fi
    }
    trap cleanup_p1 RETURN

    local cpu_spsa_cmd=(
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_spsa_async.py"
        --mode cpu
        --param-set extended
        --finn-bin "${FINN_BIN}"
        --fastchess "${BENCH_DIR}/fastchess"
        --nnue "${PREV_NNUE}"
        --syzygy "${SYZYGY_DIR}"
        --epd "${EPD_FILE}"
        --out-json "${SPSA_CPU_P1_JSON}"
        --total-pairs "${SPSA_CPU_PAIRS_P1}"
        --batch-pairs 4
        --workers "${SPSA_CPU_WORKERS}"
        --tc "4+0.04"
    )
    [[ -f "${SPSA_CPU_P1_JSON}" ]] && cpu_spsa_cmd+=(--resume "${SPSA_CPU_P1_JSON}")

    if [[ "${DRY_RUN}" == "1" ]]; then
        log "DRY_RUN: co-locating CPU SPSA on cores ${cpu_range}:"
        run_cmd taskset -c "${cpu_range}" "${cpu_spsa_cmd[@]}"
    else
        log "launching co-located ${SPSA_CPU_WORKERS}c CPU Async SPSA on cores ${cpu_range}"
        taskset -c "${cpu_range}" "${cpu_spsa_cmd[@]}" > "${OUT_DIR}/spsa_cpu_p1.log" 2>&1 &
        spsa_pid=$!
    fi

    local hybrid_spsa_cmd=(
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_spsa_async.py"
        --mode hybrid
        --finn-bin "${FINN_BIN}"
        --fastchess "${BENCH_DIR}/fastchess"
        --nnue "${PREV_NNUE}"
        --weights "${PREV_ORACLE_FINN}"
        --syzygy "${SYZYGY_DIR}"
        --epd "${EPD_FILE}"
        --gpus "${DDP_GPUS}"
        --slots-per-gpu "${SLOTS_PER_GPU}"
        --threads 4
        --hash-mb 128
        --tc "4+0.04"
        --total-pairs "${SPSA_HYBRID_PAIRS_P1}"
        --batch-pairs 4
        --out-json "${SPSA_HYBRID_P1_JSON}"
    )
    [[ -f "${SPSA_HYBRID_P1_JSON}" ]] && hybrid_spsa_cmd+=(--resume "${SPSA_HYBRID_P1_JSON}")
    run_cmd "${hybrid_spsa_cmd[@]}"

    if [[ -n "${spsa_pid}" ]]; then
        log "waiting for co-located Phase 1 CPU Async SPSA (pid=${spsa_pid}) to complete"
        wait "${spsa_pid}"
        spsa_pid=""
    fi

    local tuned_search tuned_oracle tuned_tm
    tuned_search="$(read_spsa_env "${SPSA_CPU_P1_JSON}" "FINN_TUNE_PARAMS")"
    tuned_oracle="$(read_spsa_env "${SPSA_HYBRID_P1_JSON}" "FINN_ORACLE_CFG")"
    tuned_tm="$(read_spsa_env "${SPSA_HYBRID_P1_JSON}" "FINN_TM_PARAMS")"
    [[ -z "${tuned_tm}" ]] && tuned_tm="$(read_spsa_env "${SPSA_CPU_P1_JSON}" "FINN_TM_PARAMS")"

    local p1_gauntlet_dir="${OUT_DIR}/gauntlet_phase1"
    run_cmd "${PYTHON_BIN}" "${REPO_ROOT}/scripts/cloudrift_ops/run_boss_gauntlet_180c.py" \
        --finn-bin "${FINN_BIN}" \
        --bench-dir "${BENCH_DIR}" \
        --syzygy "${SYZYGY_DIR}" \
        --epd "${EPD_FILE}" \
        --nnue "${PREV_NNUE}" \
        --weights "${PREV_ORACLE_FINN}" \
        --tune-env "${tuned_search}" \
        --tm-env "${tuned_tm}" \
        --oracle-cfg "${tuned_oracle}" \
        --mode AbPrimary \
        --rounds 32 \
        --hybrid-threads 4 \
        --gpus "${DDP_GPUS}" \
        --slots-per-gpu "${SLOTS_PER_GPU}" \
        --tc "10+0.1" \
        --out-dir "${p1_gauntlet_dir}"

    check_gauntlet_gate "${p1_gauntlet_dir}/GAUNTLET_SUMMARY.json" "${GATE_P1_MIN_ELO}" "phase1_stoploss_gate"
    record_phase_spend "phase1" "${COST_PHASE1_USD}"
    log "PHASE 1 COMPLETE"
}

run_phase2a() {
    log "=== PHASE 2A: Cured-Curriculum 600M V6 + 200M Deep Soft-Q K=8 Datagen (est \$${COST_PHASE2A_USD}) ==="
    check_disk_guard
    check_budget_gate "phase2a" "${COST_PHASE2A_USD}"
    ensure_dirs

    local tuned_search
    tuned_search="$(read_spsa_env "${SPSA_CPU_P1_JSON}" "FINN_TUNE_PARAMS")"

    run_cmd env \
        DATAGEN_BIN="${DATAGEN_BIN}" \
        NNUE_FILE="${PREV_NNUE}" \
        SYZYGY_DIR="${SYZYGY_DIR}" \
        BOOK_EPD="${EPD_FILE}" \
        OUT_NPY="${DATA_DIR}/v6" \
        OUT_POL="${DATA_DIR}/pol" \
        WORKERS="${P2A_WORKERS:-6}" \
        THREADS_PER_WORKER="${P2A_THREADS_PER_WORKER:-30}" \
        TOTAL_POSITIONS="${P2A_POSITIONS:-600000000}" \
        POLICY_PROB_PCT=35 \
        POLICY_DEEP_ONLY=1 \
        DFRC_PCT=20 \
        RANDOM_PLIES=6 \
        ASYM_OPEN_PCT=45 \
        ASYM_MAX_CP=380 \
        ENDGAME_SEED_PCT=8 \
        TD_LAMBDA=0.40 \
        TD_SCALE_CP=280.0 \
        NONQUIET_CAP_NODES=1200 \
        MAX_SAVE_CP=1200 \
        FINN_TUNE_PARAMS="${tuned_search}" \
        bash "${REPO_ROOT}/scripts/cloudrift_ops/run_datagen_180c.sh"

    record_phase_spend "phase2a" "${COST_PHASE2A_USD}"
    log "PHASE 2A COMPLETE"
}

run_phase2b() {
    log "=== PHASE 2B: Parallel V6/V7 1024 NNUE + Calibration-Safe Looped Transformer + CPU SPSA (est \$${COST_PHASE2B_USD}) ==="
    check_disk_guard
    check_budget_gate "phase2b" "${COST_PHASE2B_USD}"
    ensure_dirs

    local widen_args=()
    local lwf_args=()
    if [[ -f "${PREV_NNUE}" ]]; then
        widen_args=(--widen-from "${PREV_NNUE}")
        lwf_args=(--lwf-teacher "${PREV_NNUE}" --lwf-alpha 0.20 --lwf-wdl-scale 200)
    fi

    # Stage 1: Train Gen-13 V6_1024 (GPUs 0-3) and V7_1024 (GPUs 4-7) in parallel
    local v6_cmd=(
        env CUDA_VISIBLE_DEVICES="0,1,2,3" PYTHONPATH="${REPO_ROOT}"
        torchrun --standalone --master_port=29510 --nproc_per_node=4 -m train.train_nnue
        "${DATA_DIR}/v6"
        "${widen_args[@]}"
        "${lwf_args[@]}"
        --arch v6
        --l1-size 1024
        --out "${GEN13_V6_RAW}"
        --save-ckpt "${GEN13_V6_CKPT}"
        --factorizer --bf16 --compile
        --wdl-scale 200 --target-wdl-scale 200
        --loss-power 2.45 --qp-asymmetry 0.23
        --ft-weight-decay 0.02 --factorizer-weight-decay 4e-5 --dense-weight-decay 0.0
        --ft-bucket-lr-mult 0.25 --threat-lr-mult 0.50
        --group-l1 3e-4
        --wdl-blend-start 0.85 --wdl-blend-end 0.60
        --bucket-balance-alpha 0.25
        --lr-schedule wsd_sqrt --wsd-decay-frac 0.25
        --epochs 6 --batch-size 16384 --lr 1.0e-3 --soup-k 3 --val-frac 0.005
    )

    local v7_cmd=(
        env CUDA_VISIBLE_DEVICES="4,5,6,7" PYTHONPATH="${REPO_ROOT}"
        torchrun --standalone --master_port=29511 --nproc_per_node=4 -m train.train_nnue
        "${DATA_DIR}/v6"
        "${lwf_args[@]}"
        --arch v7
        --l1-size 1024
        --out "${GEN13_V7_RAW}"
        --save-ckpt "${GEN13_V7_CKPT}"
        --factorizer --bf16 --compile
        --wdl-scale 200 --target-wdl-scale 200
        --loss-power 2.45 --qp-asymmetry 0.23
        --ft-weight-decay 0.02 --factorizer-weight-decay 4e-5 --dense-weight-decay 0.0
        --ft-bucket-lr-mult 0.25 --threat-lr-mult 0.50
        --group-l1 3e-4
        --wdl-blend-start 0.85 --wdl-blend-end 0.60
        --bucket-balance-alpha 0.25
        --lr-schedule wsd_sqrt --wsd-decay-frac 0.25
        --epochs 6 --batch-size 16384 --lr 1.0e-3 --soup-k 3 --val-frac 0.005
    )

    if [[ "${DRY_RUN}" == "1" ]]; then
        run_cmd "${v6_cmd[@]}"
        run_cmd "${v7_cmd[@]}"
    else
        "${v6_cmd[@]}" > "${OUT_DIR}/train_nnue_v6.log" 2>&1 &
        local pid_v6=$!
        "${v7_cmd[@]}" > "${OUT_DIR}/train_nnue_v7.log" 2>&1 &
        local pid_v7=$!
        wait "${pid_v6}"
        wait "${pid_v7}"
    fi

    run_cmd env PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -m train.permute_fnnue_v5 \
        --input "${GEN13_V6_RAW}" \
        --output "${GEN13_V6_PERM}" \
        --npy-dir "${DATA_DIR}/v6" \
        --max-positions 200000

    run_cmd env PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -m train.permute_fnnue_v5 \
        --input "${GEN13_V7_RAW}" \
        --output "${GEN13_V7_PERM}" \
        --npy-dir "${DATA_DIR}/v6" \
        --max-positions 200000

    # Stage 2: Co-locate Gen-13 CPU SPSA on cores 32..191 while 8x L40S trains Looped Transformer
    local cpu_range
    cpu_range="$(spsa_cpu_affinity_range)"
    local spsa_pid=""
    cleanup_p2b() {
        if [[ -n "${spsa_pid}" ]] && kill -0 "${spsa_pid}" 2>/dev/null; then
            kill -TERM "${spsa_pid}" 2>/dev/null || true
            wait "${spsa_pid}" 2>/dev/null || true
        fi
    }
    trap cleanup_p2b RETURN

    local init_tune init_tm
    init_tune="$(read_spsa_env "${SPSA_CPU_P1_JSON}" "FINN_TUNE_PARAMS")"
    init_tm="$(read_spsa_env "${SPSA_CPU_P1_JSON}" "FINN_TM_PARAMS")"

    local spsa_cmd=(
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_spsa_async.py"
        --mode cpu
        --param-set extended
        --finn-bin "${FINN_BIN}"
        --fastchess "${BENCH_DIR}/fastchess"
        --nnue "${GEN13_BEST_NNUE}"
        --syzygy "${SYZYGY_DIR}"
        --epd "${EPD_FILE}"
        --init-tune-env "${init_tune}"
        --init-tm-env "${init_tm}"
        --out-json "${SPSA_CPU_JSON}"
        --total-pairs "${SPSA_CPU_PAIRS_P2B}"
        --batch-pairs 4
        --workers "${SPSA_CPU_WORKERS}"
        --tc "4+0.04"
    )
    [[ -f "${SPSA_CPU_JSON}" ]] && spsa_cmd+=(--resume "${SPSA_CPU_JSON}")

    if [[ "${DRY_RUN}" == "1" ]]; then
        log "DRY_RUN: co-locating Gen-13 CPU SPSA on cores ${cpu_range}:"
        run_cmd taskset -c "${cpu_range}" "${spsa_cmd[@]}"
    else
        log "launching co-located ${SPSA_CPU_WORKERS}c Gen-13 CPU SPSA on cores ${cpu_range}"
        taskset -c "${cpu_range}" "${spsa_cmd[@]}" > "${OUT_DIR}/spsa_cpu_p2b.log" 2>&1 &
        spsa_pid=$!
    fi

    local init_finn_args=()
    [[ -f "${PREV_ORACLE_FINN}" ]] && init_finn_args=(--init-finn "${PREV_ORACLE_FINN}")
    local anchor_args=()
    [[ -d "${ANCHOR_POL_DIR}" ]] && anchor_args=(--anchor-data-dir "${ANCHOR_POL_DIR}" --anchor-frac 0.25)

    run_cmd env CUDA_VISIBLE_DEVICES="${DDP_GPUS}" PYTHONPATH="${REPO_ROOT}" \
        torchrun --standalone --nproc_per_node="${DDP_NPROC}" -m train.train_transformer \
        --config "${ORACLE_CONFIG}" \
        "${init_finn_args[@]}" \
        --data-dir "${DATA_DIR}/pol" \
        "${anchor_args[@]}" \
        --steps "${P2B_LD_STEPS:-40000}" \
        --batch-size 1024 \
        --lr 1.8e-3 --adamw-lr 2.5e-4 --warmup-steps 300 \
        --lr-schedule wsd_sqrt --decay-frac 0.25 \
        --cooldown-unweighted-wdl \
        --volatility-aux \
        --fp8 --fp8-bf16-cooldown --normuon-beta2 0.95 \
        --hard-mine-gamma 0.3 --tier2-amortize-weight 0.25 --decided-keep-prob 0.35 \
        --max-ram-shards 96 --ema-decay 0.999 --ema-every 2 \
        --symmetric-stm --compile --save-every 5000 \
        --save-ckpt "${GEN13_ORACLE_CKPT}" \
        --output-finn "${GEN13_ORACLE_FINN}" \
        --quant-mode int8

    if [[ -n "${spsa_pid}" ]]; then
        log "waiting for co-located Gen-13 CPU SPSA (pid=${spsa_pid}) to complete"
        wait "${spsa_pid}"
        spsa_pid=""
    fi

    if [[ "${DRY_RUN}" != "1" && ! -s "${GEN13_ORACLE_FINN}" ]]; then
        die "STOP-LOSS GATE FAIL (phase2b): missing or empty oracle export ${GEN13_ORACLE_FINN}"
    fi

    upload_hf_private "phase2b" "${GEN13_V6_PERM}" "${GEN13_V7_PERM}" "${GEN13_ORACLE_FINN}" "${SPSA_CPU_JSON}"
    record_phase_spend "phase2b" "${COST_PHASE2B_USD}"
    log "PHASE 2B COMPLETE"
}

run_phase2c() {
    log "=== PHASE 2C: Final 4-Corpus PGO + BTD Calib + 16-Way Hybrid SPSA + 5-Boss Gauntlet + HF Release (est \$${COST_PHASE2C_USD}) ==="
    check_disk_guard
    check_budget_gate "phase2c" "${COST_PHASE2C_USD}"
    ensure_dirs

    local nnue_list="${GEN13_BEST_NNUE}"
    if [[ -f "${PREV_NNUE}" && "${PREV_NNUE}" != "${GEN13_BEST_NNUE}" ]]; then
        nnue_list="${GEN13_BEST_NNUE},${PREV_NNUE}"
    fi

    run_cmd bash "${REPO_ROOT}/scripts/build_pgo.sh" \
        --target-cpu "${TARGET_CPU}" \
        --features "cuda,syzygy" \
        --datagen-features "syzygy" \
        --nnue-list "${nnue_list}" \
        --weights "${GEN13_ORACLE_FINN}" \
        --syzygy "${SYZYGY_DIR}" \
        --epd "${EPD_FILE}" \
        --out-bin "${FINN_BIN}" \
        --out-datagen-bin "${DATAGEN_BIN}" \
        --lto fat

    run_cmd env PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" "${REPO_ROOT}/train/calibrate_btd_scale.py" \
        --model "${GEN13_ORACLE_FINN}" \
        --fnnue "${GEN13_BEST_NNUE}" \
        --data-dir "${DATA_DIR}/pol" \
        --num-positions 20000

    local tuned_search tuned_tm
    tuned_search="$(read_spsa_env "${SPSA_CPU_JSON}" "FINN_TUNE_PARAMS")"
    tuned_tm="$(read_spsa_env "${SPSA_CPU_JSON}" "FINN_TM_PARAMS")"

    local hybrid_spsa_cmd=(
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_spsa_async.py"
        --mode hybrid
        --finn-bin "${FINN_BIN}"
        --fastchess "${BENCH_DIR}/fastchess"
        --nnue "${GEN13_BEST_NNUE}"
        --weights "${GEN13_ORACLE_FINN}"
        --syzygy "${SYZYGY_DIR}"
        --epd "${EPD_FILE}"
        --gpus "${DDP_GPUS}"
        --slots-per-gpu "${SLOTS_PER_GPU}"
        --threads 4
        --hash-mb 128
        --tc "4+0.04"
        --total-pairs "${SPSA_HYBRID_PAIRS_P2C}"
        --batch-pairs 4
        --init-tune-env "${tuned_search}"
        --init-tm-env "${tuned_tm}"
        --out-json "${SPSA_HYBRID_JSON}"
    )
    [[ -f "${SPSA_HYBRID_JSON}" ]] && hybrid_spsa_cmd+=(--resume "${SPSA_HYBRID_JSON}")
    run_cmd "${hybrid_spsa_cmd[@]}"

    local tuned_oracle final_tm
    tuned_oracle="$(read_spsa_env "${SPSA_HYBRID_JSON}" "FINN_ORACLE_CFG")"
    final_tm="$(read_spsa_env "${SPSA_HYBRID_JSON}" "FINN_TM_PARAMS")"
    [[ -z "${final_tm}" ]] && final_tm="${tuned_tm}"

    local final_gauntlet_dir="${OUT_DIR}/gauntlet_final"
    run_cmd "${PYTHON_BIN}" "${REPO_ROOT}/scripts/cloudrift_ops/run_boss_gauntlet_180c.py" \
        --finn-bin "${FINN_BIN}" \
        --bench-dir "${BENCH_DIR}" \
        --syzygy "${SYZYGY_DIR}" \
        --epd "${EPD_FILE}" \
        --nnue "${GEN13_BEST_NNUE}" \
        --weights "${GEN13_ORACLE_FINN}" \
        --tune-env "${tuned_search}" \
        --tm-env "${final_tm}" \
        --oracle-cfg "${tuned_oracle}" \
        --mode both \
        --rounds 32 \
        --threads 1 \
        --hybrid-threads 4 \
        --concurrency 60 \
        --gpus "${DDP_GPUS}" \
        --slots-per-gpu "${SLOTS_PER_GPU}" \
        --tc "10+0.1" \
        --out-dir "${final_gauntlet_dir}"

    check_gauntlet_gate "${final_gauntlet_dir}/GAUNTLET_SUMMARY.json" "${GATE_P2C_MIN_ELO}" "phase2c_final_gauntlet"

    upload_hf_private "release" \
        "${GEN13_V6_PERM}" \
        "${GEN13_V7_PERM}" \
        "${GEN13_ORACLE_FINN}" \
        "${SPSA_CPU_JSON}" \
        "${SPSA_HYBRID_JSON}" \
        "${final_gauntlet_dir}/GAUNTLET_SUMMARY.txt" \
        "${final_gauntlet_dir}/GAUNTLET_SUMMARY.json"

    record_phase_spend "phase2c" "${COST_PHASE2C_USD}"
    log "PHASE 2C COMPLETE (Gen-13 published to private ${HF_REPO})"
}

print_budget() {
    local total
    total="$(awk -v a="${COST_PHASE1_USD}" -v b="${COST_PHASE2A_USD}" -v c="${COST_PHASE2B_USD}" -v d="${COST_PHASE2C_USD}" 'BEGIN { printf "%.2f", a+b+c+d }')"
    local headroom
    headroom="$(awk -v cap="${BUDGET_CAP_USD}" -v tot="${total}" 'BEGIN { printf "%.2f", cap-tot }')"
    cat <<EOF
Wave 3 Gen-13 CloudRift Budget Schedule:
  phase1   \$${COST_PHASE1_USD}  Stop-loss proof gate on Gen-12 weights (4-corpus PGO + CPU/Hybrid SPSA + 320g 5-boss gate)
  phase2a  \$${COST_PHASE2A_USD}  Cured-curriculum 600M V6 + 200M deep Soft-Q K=8 datagen
  phase2b  \$${COST_PHASE2B_USD}  Parallel Gen-13 V6/V7 1024 NNUE + 8x L40S Looped Transformer + co-located 160c CPU SPSA
  phase2c  \$${COST_PHASE2C_USD}  Final 4-corpus PGO + BTD calib + 16-way Hybrid SPSA + 5-boss gauntlet + private HF upload
  ---------------------------------------------------------------------------
  Planned  \$${total} / \$${BUDGET_CAP_USD} cap (\$${headroom} stop-loss headroom)
  HF Repo  ${HF_REPO} (private)
EOF
}

usage() {
    cat <<'EOF'
Usage: scripts/cloudrift_ops/run_wave3_100usd.sh [--dry-run] <phase1|phase2a|phase2b|phase2c|all|budget|upload>

Commands:
  phase1    Stop-loss proof gate on Gen-12 weights ($14.30)
  phase2a   Cured-curriculum 600M V6 + 200M deep Soft-Q K=8 datagen ($44.20)
  phase2b   Parallel V6/V7 1024 NNUE + 8x L40S Looped Transformer + CPU SPSA ($22.10)
  phase2c   Final 4-corpus PGO + BTD calib + 16-way Hybrid SPSA + 5-boss gauntlet + HF upload ($6.50)
  all       Run phase1 -> phase2a -> phase2b -> phase2c sequentially with stop-loss gates ($87.10)
  budget    Print the $87.10 / $100.00 cost schedule and HF target
  upload    Upload existing Gen-13 artifacts to private HF repo (Honkware/finn-gen13)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN="1"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) break ;;
    esac
done

CMD="${1:-}"
case "${CMD}" in
    phase1) run_phase1 ;;
    phase2a) run_phase2a ;;
    phase2b) run_phase2b ;;
    phase2c) run_phase2c ;;
    all)
        run_phase1
        run_phase2a
        run_phase2b
        run_phase2c
        ;;
    budget) print_budget ;;
    upload)
        upload_hf_private "release" \
            "${GEN13_V6_PERM}" \
            "${GEN13_V7_PERM}" \
            "${GEN13_ORACLE_FINN}" \
            "${SPSA_CPU_JSON}" \
            "${SPSA_HYBRID_JSON}"
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac

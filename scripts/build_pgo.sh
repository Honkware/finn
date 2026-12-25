#!/usr/bin/env bash
# 4-Corpus Profile-Guided Optimization (PGO) build for Finn UCI and finn-datagen.
#
# Corpora collected for `finn`:
#   1. AbOnly single-thread across one or more L1 NNUE networks (--nnue / --nnue-list)
#   2. AbOnly Lazy-SMP (Threads=8, Hash=256)
#   3. AbPrimary GPU-Oracle (Threads=4, --weights <file.finn>) when weights + cuda are enabled
#
# Separate corpus collected for `finn-datagen`:
#   4. Standalone self-play datagen workload merged into datagen.profdata
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

TARGET_CPU="${TARGET_CPU:-x86-64-v4}"
FEATURES="${FEATURES:-cuda,syzygy}"
DATAGEN_FEATURES="${DATAGEN_FEATURES:-syzygy}"
NNUE_FILE="${NNUE_FILE:-}"
NNUE_LIST="${NNUE_LIST:-}"
SMALL_NNUE_FILE="${SMALL_NNUE_FILE:-}"
WEIGHTS_FILE="${WEIGHTS_FILE:-}"
SYZYGY_DIR="${SYZYGY_DIR:-}"
EPD_FILE="${EPD_FILE:-}"
GPU_ID="${GPU_ID:-0}"

BENCH_POSITIONS="${BENCH_POSITIONS:-16}"
BENCH_NODES="${BENCH_NODES:-400000}"
SMP_THREADS="${SMP_THREADS:-8}"
SMP_HASH="${SMP_HASH:-256}"
SMP_POSITIONS="${SMP_POSITIONS:-8}"
SMP_NODES="${SMP_NODES:-600000}"
HYBRID_THREADS="${HYBRID_THREADS:-4}"
HYBRID_HASH="${HYBRID_HASH:-128}"
HYBRID_POSITIONS="${HYBRID_POSITIONS:-8}"
HYBRID_NODES="${HYBRID_NODES:-150000}"

DATAGEN_POSITIONS="${DATAGEN_POSITIONS:-4000}"
DATAGEN_THREADS="${DATAGEN_THREADS:-4}"
BUILD_DATAGEN="${BUILD_DATAGEN:-1}"

OUT_BIN="${OUT_BIN:-}"
OUT_DATAGEN_BIN="${OUT_DATAGEN_BIN:-}"
CARGO_EXTRA_ARGS="${CARGO_EXTRA_ARGS:-}"
PGO_INST_LTO="${PGO_INST_LTO:-thin}"
PGO_LTO="${PGO_LTO:-fat}"

usage() {
    cat <<'EOF'
Usage: scripts/build_pgo.sh [options]

Options:
  --target-cpu <cpu>          LLVM target-cpu (default: x86-64-v4; e.g. x86-64-v3, native)
  --features <csv>            Cargo features for finn (default: cuda,syzygy; empty for none)
  --datagen-features <csv>    Cargo features for finn-datagen (default: syzygy)
  --nnue <path>               Primary .fnnue network for AbOnly and datagen profiling
  --nnue-list <p1,p2,...>     Comma-separated .fnnue list to profile multiple L1 widths
  --small-nnue <path>         Optional small .fnnue network for dual-net profiling
  --weights <path>            Optional .finn GPU oracle weights for AbPrimary corpus 3
  --syzygy <dir>              Optional Syzygy 3-4-5 tablebase directory
  --epd <path>                Optional EPD positions file for UCI profiling
  --gpu <id>                  GPU index for AbPrimary corpus 3 (default: 0)
  --bench-positions <n>       Positions per AbOnly 1T network (default: 16)
  --bench-nodes <n>           Nodes per AbOnly 1T position (default: 400000)
  --smp-threads <n>           Threads for AbOnly Lazy-SMP corpus 2 (default: 8)
  --smp-hash <mb>             Hash MB for AbOnly Lazy-SMP corpus 2 (default: 256)
  --hybrid-threads <n>        Threads for AbPrimary GPU corpus 3 (default: 4)
  --datagen-positions <n>     Positions for standalone finn-datagen corpus 4 (default: 4000)
  --datagen-threads <n>       Threads for standalone finn-datagen corpus 4 (default: 4)
  --out-bin <path>            Copy final finn binary to this path
  --out-datagen-bin <path>    Copy final finn-datagen binary to this path
  --lto <thin|fat>            Final stage CARGO_PROFILE_RELEASE_LTO (default: fat)
  --skip-datagen              Build only finn (skip separate finn-datagen PGO build)
  -h, --help                  Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target-cpu) TARGET_CPU="$2"; shift 2 ;;
        --features) FEATURES="$2"; shift 2 ;;
        --datagen-features) DATAGEN_FEATURES="$2"; shift 2 ;;
        --nnue) NNUE_FILE="$2"; shift 2 ;;
        --nnue-list) NNUE_LIST="$2"; shift 2 ;;
        --small-nnue) SMALL_NNUE_FILE="$2"; shift 2 ;;
        --weights) WEIGHTS_FILE="$2"; shift 2 ;;
        --syzygy) SYZYGY_DIR="$2"; shift 2 ;;
        --epd) EPD_FILE="$2"; shift 2 ;;
        --gpu) GPU_ID="$2"; shift 2 ;;
        --bench-positions) BENCH_POSITIONS="$2"; shift 2 ;;
        --bench-nodes) BENCH_NODES="$2"; shift 2 ;;
        --smp-threads) SMP_THREADS="$2"; shift 2 ;;
        --smp-hash) SMP_HASH="$2"; shift 2 ;;
        --hybrid-threads) HYBRID_THREADS="$2"; shift 2 ;;
        --datagen-positions) DATAGEN_POSITIONS="$2"; shift 2 ;;
        --datagen-threads) DATAGEN_THREADS="$2"; shift 2 ;;
        --out-bin) OUT_BIN="$2"; shift 2 ;;
        --out-datagen-bin) OUT_DATAGEN_BIN="$2"; shift 2 ;;
        --lto) PGO_LTO="$2"; shift 2 ;;
        --skip-datagen) BUILD_DATAGEN="0"; shift ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

NNUE_ARRAY=()
if [[ -n "$NNUE_LIST" ]]; then
    IFS=',' read -r -a _raw_nnues <<< "$NNUE_LIST"
    for item in "${_raw_nnues[@]}"; do
        if [[ -n "$item" ]]; then
            NNUE_ARRAY+=("$item")
        fi
    done
fi
if [[ -n "$NNUE_FILE" ]]; then
    _seen=0
    for item in "${NNUE_ARRAY[@]}"; do
        if [[ "$item" == "$NNUE_FILE" ]]; then
            _seen=1
            break
        fi
    done
    if [[ "$_seen" -eq 0 ]]; then
        NNUE_ARRAY=("$NNUE_FILE" "${NNUE_ARRAY[@]}")
    fi
fi

for net in "${NNUE_ARRAY[@]}"; do
    if [[ ! -f "$net" ]]; then
        echo "error: NNUE file not found: $net" >&2
        exit 1
    fi
done
if [[ "${#NNUE_ARRAY[@]}" -eq 0 ]]; then
    echo "[pgo] warning: no NNUE file provided; FNNUE006 deep-head / VNNI paths will not be profiled hot." >&2
fi
if [[ -n "$SMALL_NNUE_FILE" && ! -f "$SMALL_NNUE_FILE" ]]; then
    echo "error: SMALL_NNUE_FILE not found: $SMALL_NNUE_FILE" >&2
    exit 1
fi
if [[ -n "$WEIGHTS_FILE" && ! -f "$WEIGHTS_FILE" ]]; then
    echo "error: WEIGHTS_FILE not found: $WEIGHTS_FILE" >&2
    exit 1
fi
if [[ -n "$EPD_FILE" && ! -f "$EPD_FILE" ]]; then
    echo "error: EPD_FILE not found: $EPD_FILE" >&2
    exit 1
fi

find_llvm_profdata() {
    if command -v llvm-profdata >/dev/null 2>&1; then
        command -v llvm-profdata
        return 0
    fi
    local sysroot cand
    sysroot="$(rustc --print sysroot)"
    cand="$(find "$sysroot/lib/rustlib" -maxdepth 4 -name 'llvm-profdata' -type f 2>/dev/null | head -n 1 || true)"
    if [[ -n "$cand" ]]; then
        echo "$cand"
        return 0
    fi
    echo "error: llvm-profdata not found; install via 'rustup component add llvm-tools'" >&2
    return 1
}

LLVM_PROFDATA="$(find_llvm_profdata)"
PGO_DIR="$(mktemp -d /tmp/finn_pgo.XXXXXX)"
cleanup() {
    rm -rf "$PGO_DIR"
}
trap cleanup EXIT

PROF_FINN_RAW="$PGO_DIR/raw_finn"
PROF_FINN_MERGED="$PGO_DIR/finn.profdata"
PROF_DG_RAW="$PGO_DIR/raw_datagen"
PROF_DG_MERGED="$PGO_DIR/datagen.profdata"
INST_TARGET_DIR="$PGO_DIR/target_inst"
mkdir -p "$PROF_FINN_RAW" "$PROF_DG_RAW"

FINN_FEAT_ARGS=()
if [[ -n "$FEATURES" ]]; then
    FINN_FEAT_ARGS=(--features "$FEATURES")
fi
DG_FEAT_ARGS=()
if [[ -n "$DATAGEN_FEATURES" ]]; then
    DG_FEAT_ARGS=(--features "$DATAGEN_FEATURES")
fi

run_uci_corpus() {
    local bin_path="$1"
    local search_mode="$2"
    local threads="$3"
    local hash_mb="$4"
    local n_pos="$5"
    local nodes="$6"
    local nnue_path="$7"
    local weights_path="$8"
    local corpus_tag="$9"

    LLVM_PROFILE_FILE="${PROF_FINN_RAW}/${corpus_tag}_%p_%m.profraw" \
    CUDA_VISIBLE_DEVICES="${GPU_ID}" \
    python3 - \
        "$bin_path" "$search_mode" "$threads" "$hash_mb" "$n_pos" "$nodes" \
        "$nnue_path" "$SMALL_NNUE_FILE" "$weights_path" "$SYZYGY_DIR" "$EPD_FILE" <<'PY'
import subprocess
import sys

(
    bin_path,
    search_mode,
    threads,
    hash_mb,
    n_pos,
    nodes,
    nnue,
    small_nnue,
    weights,
    syzygy,
    epd,
) = (
    sys.argv[1],
    sys.argv[2],
    int(sys.argv[3]),
    int(sys.argv[4]),
    int(sys.argv[5]),
    int(sys.argv[6]),
    sys.argv[7],
    sys.argv[8],
    sys.argv[9],
    sys.argv[10],
    sys.argv[11],
)

fallback_fens = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "2r1k3/p2p1bp1/1p4Q1/4q3/P3P2N/B5P1/7P/R5K1 w - - 1 31",
    "r1bqk2r/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQK2R w KQkq - 2 7",
    "r2q1rk1/pp1nbppp/2p1pn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQ1RK1 b - - 2 8",
    "2rr2k1/1p2qppp/p1n1pn2/3p4/3P4/P1N1PN2/1P2BPPP/2RRQ1K1 w - - 4 16",
    "3r2k1/pp3ppp/2p1bn2/4p3/4P3/2N2N2/PPP2PPP/3R2K1 w - - 0 15",
    "8/5pk1/6p1/3P3p/2R4P/6P1/5PK1/3r4 w - - 0 38",
    "r1b2rk1/2q1bppp/p2ppn2/1p6/3NPP2/2N1B3/PPP1B1PP/R2Q1RK1 w - - 0 11",
    "r2q1rk1/1pp2ppp/p1np1n2/2b1p1B1/4P1b1/2NP1N2/PPP1BPPP/R2Q1RK1 b - - 3 8",
    "4r1k1/1p3ppp/p1n2n2/2bp4/8/1PN1PN2/PB3PPP/3R1RK1 w - - 2 18",
    "6k1/5p1p/4p1p1/p2p4/1p1P4/1P2P1P1/P4P1P/6K1 w - - 0 32",
]

if epd:
    with open(epd, "r", encoding="utf-8") as fh:
        fens = [line.strip().split(";")[0].strip() for _, line in zip(range(n_pos), fh) if line.strip()]
else:
    fens = fallback_fens[:n_pos]

proc = subprocess.Popen(
    [bin_path],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    bufsize=1,
)
assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

def send(cmd: str) -> None:
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()

def wait_for(prefix: str) -> None:
    for line in proc.stdout:
        if line.startswith(prefix):
            return
    raise RuntimeError(f"EOF waiting for {prefix}")

send("uci")
wait_for("uciok")
send(f"setoption name SearchMode value {search_mode}")
send(f"setoption name Threads value {threads}")
send(f"setoption name Hash value {hash_mb}")
if nnue:
    send(f"setoption name NnueFile value {nnue}")
if small_nnue:
    send(f"setoption name SmallNnueFile value {small_nnue}")
if syzygy:
    send(f"setoption name SyzygyPath value {syzygy}")
if search_mode == "AbPrimary" and weights:
    send(f"setoption name WeightsFile value {weights}")
    send("setoption name GPUs value 0")
send("ucinewgame")
send("isready")
wait_for("readyok")

for fen in fens:
    send(f"position fen {fen}")
    send(f"go nodes {nodes}")
    wait_for("bestmove")

send("quit")
rc = proc.wait(timeout=15)
if rc != 0:
    sys.stderr.write(proc.stderr.read())
    sys.exit(rc)
PY
}

echo "[pgo] stage 1/4: building instrumented finn (target-cpu=${TARGET_CPU}, features=${FEATURES:-none}, lto=${PGO_INST_LTO})"
(
    cd "$REPO_ROOT"
    # shellcheck disable=SC2086
    CARGO_TARGET_DIR="$INST_TARGET_DIR" \
    CARGO_PROFILE_RELEASE_LTO="$PGO_INST_LTO" \
    RUSTFLAGS="-C target-cpu=${TARGET_CPU} -C profile-generate=${PROF_FINN_RAW}" \
        cargo build --release -p finn-uci --bin finn "${FINN_FEAT_ARGS[@]}" $CARGO_EXTRA_ARGS --quiet
)
INST_FINN="$INST_TARGET_DIR/release/finn"

echo "[pgo] stage 2/4: collecting 3 UCI corpora for finn"
if [[ "${#NNUE_ARRAY[@]}" -gt 0 ]]; then
    idx=0
    for net in "${NNUE_ARRAY[@]}"; do
        echo "[pgo]   corpus 1.${idx}: AbOnly 1T (${BENCH_POSITIONS} pos x ${BENCH_NODES} nodes, nnue=$(basename "$net"))"
        run_uci_corpus "$INST_FINN" "AbOnly" 1 16 "$BENCH_POSITIONS" "$BENCH_NODES" "$net" "" "c1_ab1t_${idx}"
        idx=$(( idx + 1 ))
    done
    PRIMARY_NNUE="${NNUE_ARRAY[0]}"
else
    echo "[pgo]   corpus 1: AbOnly 1T bootstrap (${BENCH_POSITIONS} pos x ${BENCH_NODES} nodes)"
    run_uci_corpus "$INST_FINN" "AbOnly" 1 16 "$BENCH_POSITIONS" "$BENCH_NODES" "" "" "c1_ab1t_boot"
    PRIMARY_NNUE=""
fi

echo "[pgo]   corpus 2: AbOnly Lazy-SMP (Threads=${SMP_THREADS}, Hash=${SMP_HASH}MB, ${SMP_POSITIONS} pos x ${SMP_NODES} nodes)"
run_uci_corpus "$INST_FINN" "AbOnly" "$SMP_THREADS" "$SMP_HASH" "$SMP_POSITIONS" "$SMP_NODES" "$PRIMARY_NNUE" "" "c2_smp"

if [[ -n "$WEIGHTS_FILE" && ",${FEATURES}," == *",cuda,"* ]]; then
    echo "[pgo]   corpus 3: AbPrimary GPU-Oracle (Threads=${HYBRID_THREADS}, Hash=${HYBRID_HASH}MB, weights=$(basename "$WEIGHTS_FILE"))"
    run_uci_corpus "$INST_FINN" "AbPrimary" "$HYBRID_THREADS" "$HYBRID_HASH" "$HYBRID_POSITIONS" "$HYBRID_NODES" "$PRIMARY_NNUE" "$WEIGHTS_FILE" "c3_hybrid"
else
    echo "[pgo]   corpus 3: skipped AbPrimary GPU-Oracle (pass --weights <file.finn> with cuda feature to enable)"
fi

echo "[pgo] stage 3/4: merging finn profiles -> ${PROF_FINN_MERGED}"
"$LLVM_PROFDATA" merge -o "$PROF_FINN_MERGED" "$PROF_FINN_RAW"

echo "[pgo] stage 4/4: building PGO-optimized finn (target-cpu=${TARGET_CPU}, features=${FEATURES:-none}, lto=${PGO_LTO})"
(
    cd "$REPO_ROOT"
    # shellcheck disable=SC2086
    CARGO_PROFILE_RELEASE_LTO="$PGO_LTO" \
    RUSTFLAGS="-C target-cpu=${TARGET_CPU} -C profile-use=${PROF_FINN_MERGED} -C llvm-args=-pgo-warn-missing-function" \
        cargo build --release -p finn-uci --bin finn "${FINN_FEAT_ARGS[@]}" $CARGO_EXTRA_ARGS --quiet
)

FINAL_BIN="$REPO_ROOT/target/release/finn"
if [[ -n "$OUT_BIN" ]]; then
    mkdir -p "$(dirname "$OUT_BIN")"
    cp "$FINAL_BIN" "$OUT_BIN"
    echo "[pgo] wrote ${OUT_BIN}"
else
    echo "[pgo] built ${FINAL_BIN}"
fi

if [[ "$BUILD_DATAGEN" == "1" ]]; then
    echo "[pgo] datagen 1/4: building instrumented finn-datagen (target-cpu=${TARGET_CPU}, features=${DATAGEN_FEATURES:-none})"
    (
        cd "$REPO_ROOT"
        # shellcheck disable=SC2086
        CARGO_TARGET_DIR="$INST_TARGET_DIR" \
        CARGO_PROFILE_RELEASE_LTO="$PGO_INST_LTO" \
        RUSTFLAGS="-C target-cpu=${TARGET_CPU} -C profile-generate=${PROF_DG_RAW}" \
            cargo build --release -p finn-uci --bin finn-datagen "${DG_FEAT_ARGS[@]}" $CARGO_EXTRA_ARGS --quiet
    )
    INST_DG="$INST_TARGET_DIR/release/finn-datagen"
    DG_SCRATCH="$PGO_DIR/dg_out"
    mkdir -p "$DG_SCRATCH/npy" "$DG_SCRATCH/pol"

    DG_ARGS=(
        --arch v6
        --npy-dir "$DG_SCRATCH/npy"
        --policy-npy-dir "$DG_SCRATCH/pol"
        --shard-prefix "pgo_dg"
        --shard-size 4096
        --policy-shard-size 4096
        --threads "$DATAGEN_THREADS"
        --positions "$DATAGEN_POSITIONS"
        --soft-fast-nodes 1500
        --fast-nodes 2500
        --soft-deep-nodes 4500
        --deep-nodes 7500
        --full-prob-pct 20
        --save-fast
        --policy-prob-pct 40
        --dfrc-pct 45
        --random-plies 8
        --no-pin
        --seed 20261225
    )
    if [[ -n "$PRIMARY_NNUE" ]]; then
        DG_ARGS+=(--nnue "$PRIMARY_NNUE")
    fi
    if [[ -n "$SMALL_NNUE_FILE" ]]; then
        DG_ARGS+=(--small-nnue "$SMALL_NNUE_FILE")
    fi
    if [[ -n "$SYZYGY_DIR" && -d "$SYZYGY_DIR" ]]; then
        DG_ARGS+=(--syzygy "$SYZYGY_DIR")
    fi

    echo "[pgo] datagen 2/4: collecting corpus 4 (${DATAGEN_POSITIONS} positions x ${DATAGEN_THREADS} threads)"
    LLVM_PROFILE_FILE="${PROF_DG_RAW}/c4_datagen_%p_%m.profraw" \
        "$INST_DG" "${DG_ARGS[@]}" >/dev/null

    echo "[pgo] datagen 3/4: merging separate datagen profile -> ${PROF_DG_MERGED}"
    "$LLVM_PROFDATA" merge -o "$PROF_DG_MERGED" "$PROF_DG_RAW"

    echo "[pgo] datagen 4/4: building PGO-optimized finn-datagen (target-cpu=${TARGET_CPU}, features=${DATAGEN_FEATURES:-none}, lto=${PGO_LTO})"
    (
        cd "$REPO_ROOT"
        # shellcheck disable=SC2086
        CARGO_PROFILE_RELEASE_LTO="$PGO_LTO" \
        RUSTFLAGS="-C target-cpu=${TARGET_CPU} -C profile-use=${PROF_DG_MERGED} -C llvm-args=-pgo-warn-missing-function" \
            cargo build --release -p finn-uci --bin finn-datagen "${DG_FEAT_ARGS[@]}" $CARGO_EXTRA_ARGS --quiet
    )

    FINAL_DATAGEN_BIN="$REPO_ROOT/target/release/finn-datagen"
    if [[ -n "$OUT_DATAGEN_BIN" ]]; then
        mkdir -p "$(dirname "$OUT_DATAGEN_BIN")"
        cp "$FINAL_DATAGEN_BIN" "$OUT_DATAGEN_BIN"
        echo "[pgo] wrote ${OUT_DATAGEN_BIN}"
    else
        echo "[pgo] built ${FINAL_DATAGEN_BIN}"
    fi
fi

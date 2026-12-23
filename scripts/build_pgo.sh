#!/usr/bin/env bash
# Reproducible Profile-Guided Optimization (PGO) build for Finn.
# Stage 1: build instrumented finn binary with -C profile-generate
# Stage 2: run deterministic AbOnly UCI training bench to collect .profraw
# Stage 3: merge profiles with llvm-profdata
# Stage 4: rebuild release finn binary with -C profile-use
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_CPU="${TARGET_CPU:-native}"
NNUE_FILE="${NNUE_FILE:-}"
SMALL_NNUE_FILE="${SMALL_NNUE_FILE:-}"
EPD_FILE="${EPD_FILE:-}"
BENCH_POSITIONS="${BENCH_POSITIONS:-16}"
BENCH_NODES="${BENCH_NODES:-500000}"
OUT_BIN="${OUT_BIN:-}"
OUT_DATAGEN_BIN="${OUT_DATAGEN_BIN:-}"
BUILD_DATAGEN="${BUILD_DATAGEN:-0}"
CARGO_EXTRA_ARGS="${CARGO_EXTRA_ARGS:-}"

PGO_INST_LTO="${PGO_INST_LTO:-thin}"
PGO_LTO="${PGO_LTO:-fat}"

if [[ -z "$NNUE_FILE" ]]; then
    echo "[pgo] warning: NNUE_FILE is unset; FNNUE006 deep-head / VNNI paths will NOT be profiled hot." >&2
    echo "[pgo] warning: pass NNUE_FILE=/path/to/net.fnnue (and optionally SMALL_NNUE_FILE=...) for full NNUE PGO coverage." >&2
elif [[ ! -f "$NNUE_FILE" ]]; then
    echo "error: NNUE_FILE not found: $NNUE_FILE" >&2
    exit 1
fi

if [[ -n "$SMALL_NNUE_FILE" && ! -f "$SMALL_NNUE_FILE" ]]; then
    echo "error: SMALL_NNUE_FILE not found: $SMALL_NNUE_FILE" >&2
    exit 1
fi

find_llvm_profdata() {
    if command -v llvm-profdata >/dev/null 2>&1; then
        command -v llvm-profdata
        return 0
    fi
    local sysroot
    sysroot="$(rustc --print sysroot)"
    local cand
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

PROF_RAW_DIR="$PGO_DIR/raw"
PROF_MERGED="$PGO_DIR/merged.profdata"
INST_TARGET_DIR="$PGO_DIR/target_inst"
mkdir -p "$PROF_RAW_DIR"

echo "[pgo] stage 1/4: building instrumented finn (target-cpu=$TARGET_CPU, lto=$PGO_INST_LTO)"
(
    cd "$REPO_ROOT"
    # shellcheck disable=SC2086
    CARGO_TARGET_DIR="$INST_TARGET_DIR" \
    CARGO_PROFILE_RELEASE_LTO="$PGO_INST_LTO" \
    RUSTFLAGS="-C target-cpu=$TARGET_CPU -C profile-generate=$PROF_RAW_DIR" \
        cargo build --release -p finn-uci --bin finn $CARGO_EXTRA_ARGS --quiet
)

INST_BIN="$INST_TARGET_DIR/release/finn"

echo "[pgo] stage 2/4: collecting profile over $BENCH_POSITIONS positions (${BENCH_NODES} nodes each)"
python3 - "$INST_BIN" "$BENCH_POSITIONS" "$BENCH_NODES" "$NNUE_FILE" "$SMALL_NNUE_FILE" "$EPD_FILE" <<'PY'
import subprocess, sys

inst_bin, n_pos, nodes, nnue, small_nnue, epd = (
    sys.argv[1],
    int(sys.argv[2]),
    int(sys.argv[3]),
    sys.argv[4],
    sys.argv[5],
    sys.argv[6],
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
    with open(epd, "r", encoding="utf-8") as f:
        fens = [line.strip().split(";")[0].strip() for _, line in zip(range(n_pos), f) if line.strip()]
else:
    fens = fallback_fens[:n_pos]

proc = subprocess.Popen(
    [inst_bin],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    bufsize=1,
)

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
send("setoption name SearchMode value AbOnly")
send("setoption name Threads value 1")
send("setoption name Hash value 8")
if nnue:
    send(f"setoption name NnueFile value {nnue}")
if small_nnue:
    send(f"setoption name SmallNnueFile value {small_nnue}")
send("ucinewgame")
send("isready")
wait_for("readyok")

for fen in fens:
    send(f"position fen {fen}")
    send(f"go nodes {nodes}")
    wait_for("bestmove")

send("quit")
rc = proc.wait(timeout=10)
if rc != 0:
    sys.stderr.write(proc.stderr.read())
    sys.exit(rc)
PY

echo "[pgo] stage 3/4: merging profiles via $LLVM_PROFDATA"
"$LLVM_PROFDATA" merge -o "$PROF_MERGED" "$PROF_RAW_DIR"

BIN_ARGS=(--bin finn)
if [[ "$BUILD_DATAGEN" == "1" ]]; then
    BIN_ARGS+=(--bin finn-datagen)
    echo "[pgo] stage 4/4: building PGO-optimized finn + finn-datagen (target-cpu=$TARGET_CPU, lto=$PGO_LTO)"
else
    echo "[pgo] stage 4/4: building PGO-optimized finn (target-cpu=$TARGET_CPU, lto=$PGO_LTO)"
fi
(
    cd "$REPO_ROOT"
    # shellcheck disable=SC2086
    CARGO_PROFILE_RELEASE_LTO="$PGO_LTO" \
    RUSTFLAGS="-C target-cpu=$TARGET_CPU -C profile-use=$PROF_MERGED -C llvm-args=-pgo-warn-missing-function" \
        cargo build --release -p finn-uci "${BIN_ARGS[@]}" $CARGO_EXTRA_ARGS --quiet
)

FINAL_BIN="$REPO_ROOT/target/release/finn"
if [[ -n "$OUT_BIN" ]]; then
    cp "$FINAL_BIN" "$OUT_BIN"
    echo "[pgo] wrote $OUT_BIN"
else
    echo "[pgo] built $FINAL_BIN"
fi

if [[ "$BUILD_DATAGEN" == "1" ]]; then
    FINAL_DATAGEN_BIN="$REPO_ROOT/target/release/finn-datagen"
    if [[ -n "$OUT_DATAGEN_BIN" ]]; then
        cp "$FINAL_DATAGEN_BIN" "$OUT_DATAGEN_BIN"
        echo "[pgo] wrote $OUT_DATAGEN_BIN"
    else
        echo "[pgo] built $FINAL_DATAGEN_BIN"
    fi
fi

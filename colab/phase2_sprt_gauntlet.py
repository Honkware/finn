#!/usr/bin/env python3
"""Phase 2 cloud-GPU internal de-risk SPRT gauntlet runner via fastchess."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from colab.common import (
    detect_gpu_env,
    ensure_fastchess,
    ensure_finn_cuda,
    ensure_stockfish_19,
    run_cmd,
    write_json_report,
)

_ELO_RE = re.compile(r"Elo\s*:\s*([+-]?\d+(?:\.\d+)?)\s*\+/-\s*(\d+(?:\.\d+)?)")
_LLR_RE = re.compile(
    r"LLR\s*:\s*([+-]?\d+(?:\.\d+)?)\s*\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)"
)
_WDL_RE = re.compile(r"Wins\s*:\s*(\d+),\s*Losses\s*:\s*(\d+),\s*Draws\s*:\s*(\d+)")
_HEADER_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]$')
_EVAL_COMMENT_RE = re.compile(r"\{([+-]?\d+(?:\.\d+)?|M[+-]?\d+)/(\d+)")


@dataclass(slots=True, frozen=True)
class SprtSummary:
    verdict: str
    elo: float | None
    elo_error: float | None
    llr: float | None
    lower_bound: float | None
    upper_bound: float | None
    wins: int
    losses: int
    draws: int


def parse_sprt_output(stdout: str) -> SprtSummary:
    elo: float | None = None
    elo_err: float | None = None
    llr: float | None = None
    lower_b: float | None = None
    upper_b: float | None = None
    wins = 0
    losses = 0
    draws = 0

    for match in _ELO_RE.finditer(stdout):
        elo = float(match.group(1))
        elo_err = float(match.group(2))
    for match in _LLR_RE.finditer(stdout):
        llr = float(match.group(1))
        lower_b = float(match.group(2))
        upper_b = float(match.group(3))
    for match in _WDL_RE.finditer(stdout):
        wins = int(match.group(1))
        losses = int(match.group(2))
        draws = int(match.group(3))

    upper_out = stdout.upper()
    if "H1 WAS ACCEPTED" in upper_out or "SPRT PASSED" in upper_out:
        verdict = "H1_ACCEPTED"
    elif "H0 WAS ACCEPTED" in upper_out or "SPRT FAILED" in upper_out:
        verdict = "H0_ACCEPTED"
    elif llr is not None and upper_b is not None and llr >= upper_b:
        verdict = "H1_ACCEPTED"
    elif llr is not None and lower_b is not None and llr <= lower_b:
        verdict = "H0_ACCEPTED"
    else:
        verdict = "INCONCLUSIVE"

    return SprtSummary(
        verdict=verdict,
        elo=elo,
        elo_error=elo_err,
        llr=llr,
        lower_bound=lower_b,
        upper_bound=upper_b,
        wins=wins,
        losses=losses,
        draws=draws,
    )


def extract_disagreements_jsonl(
    pgn_path: Path,
    out_jsonl: Path,
    *,
    swing_cp: int = 150,
) -> int:
    """Emit (fen, wdl_target, weight) rows from fastchess PGN opening games with sharp swings."""
    if not pgn_path.is_file():
        return 0

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    result_to_wdl = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
    written = 0

    headers: dict[str, str] = {}
    move_lines: list[str] = []
    game_idx = 0

    def flush_game(fh) -> None:
        nonlocal written, game_idx
        fen = headers.get("FEN")
        result = headers.get("Result", "")
        if not fen or result not in result_to_wdl:
            return
        game_idx += 1
        wdl = result_to_wdl[result]
        body = " ".join(move_lines)
        evals_cp: list[int] = []
        for m in _EVAL_COMMENT_RE.finditer(body):
            tok = m.group(1)
            if tok.startswith(("M", "+M", "-M")):
                evals_cp.append(-10000 if "-" in tok else 10000)
            else:
                evals_cp.append(int(round(float(tok) * 100.0)))

        max_swing = 0
        if len(evals_cp) >= 2:
            max_swing = max(abs(evals_cp[i] - evals_cp[i - 1]) for i in range(1, len(evals_cp)))

        initial_eval = evals_cp[0] if evals_cp else 0
        outcome_mismatch = (wdl == 1.0 and initial_eval < -swing_cp) or (
            wdl == 0.0 and initial_eval > swing_cp
        )
        if max_swing >= swing_cp or outcome_mismatch:
            weight = 2.0 if outcome_mismatch else 1.5
            row = {
                "fen": fen,
                "wdl_target": wdl,
                "weight": weight,
                "game_index": game_idx,
                "max_swing_cp": max_swing,
                "initial_eval_cp": initial_eval,
                "white": headers.get("White", ""),
                "black": headers.get("Black", ""),
            }
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            written += 1

    with pgn_path.open("r", encoding="utf-8", errors="replace") as pgn_fh, out_jsonl.open(
        "w", encoding="utf-8"
    ) as out_fh:
        in_moves = False
        for raw in pgn_fh:
            line = raw.strip()
            if not line:
                if in_moves and headers:
                    flush_game(out_fh)
                    headers = {}
                    move_lines = []
                    in_moves = False
                continue
            hdr = _HEADER_RE.match(line)
            if hdr:
                if in_moves and headers:
                    flush_game(out_fh)
                    headers = {}
                    move_lines = []
                    in_moves = False
                headers[hdr.group(1)] = hdr.group(2)
            else:
                in_moves = True
                move_lines.append(line)
        if headers:
            flush_game(out_fh)

    return written


def resolve_opponent(opponent: str, opponent_bin: Path | None, bin_dir: Path) -> tuple[str, Path]:
    if opponent_bin is not None:
        resolved = opponent_bin.resolve()
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            raise RuntimeError(f"opponent binary is not executable: {resolved}")
        return opponent, resolved

    if opponent == "stockfish19":
        return "Stockfish19", ensure_stockfish_19(bin_dir)

    found = shutil.which(opponent)
    if found is None:
        raise RuntimeError(
            f"opponent {opponent!r} not found on PATH; pass --opponent-bin /path/to/{opponent}"
        )
    return opponent, Path(found)


def run_phase2_sprt(args: argparse.Namespace) -> int:
    repo_root = args.repo_root.resolve()
    work_dir = args.work_dir if args.work_dir.is_absolute() else (repo_root / args.work_dir)
    bin_dir = work_dir / "bin"
    out_path = args.out if args.out.is_absolute() else (repo_root / args.out)
    pgn_path = args.pgn_out if args.pgn_out.is_absolute() else (work_dir / args.pgn_out)

    book_path = args.book.resolve()
    if not book_path.is_file():
        raise RuntimeError(f"opening book file not found: {book_path}")

    started = time.time()
    gpu_env = detect_gpu_env()

    weights_path: Path | None = None
    if args.weights_file is not None:
        weights_path = (
            args.weights_file if args.weights_file.is_absolute() else (repo_root / args.weights_file)
        )
    elif args.lc0_weights is not None:
        weights_path = work_dir / "weights.finn"

    if args.lc0_weights is not None and weights_path is not None:
        if args.force_convert or not weights_path.is_file():
            converter = repo_root / "tools" / "convert_lc0_weights.py"
            run_cmd(
                [
                    sys.executable,
                    str(converter),
                    str(args.lc0_weights.resolve()),
                    str(weights_path),
                    "--quant",
                    args.quant,
                ],
                cwd=repo_root,
                timeout=600,
            )

    finn_bin = args.finn_bin if args.finn_bin.is_absolute() else (repo_root / args.finn_bin)
    if args.no_build:
        if not finn_bin.is_file() or not os.access(finn_bin, os.X_OK):
            raise RuntimeError(f"--no-build specified but Finn binary missing: {finn_bin}")
    else:
        finn_bin = ensure_finn_cuda(repo_root, finn_bin)

    fastchess_bin = ensure_fastchess(bin_dir)
    opp_name, opp_bin = resolve_opponent(args.opponent, args.opponent_bin, bin_dir)

    gpu_ids = args.gpus
    if not gpu_ids:
        gpu_ids = ",".join(str(g.index) for g in gpu_env.gpus) if gpu_env.gpus else "0"

    finn_engine_args = [
        "-engine",
        f"cmd={finn_bin}",
        "name=Finn",
        f"option.Threads={args.threads}",
        f"option.GpuThreads={args.gpu_threads}",
        f"option.GPUs={gpu_ids}",
        f"option.ArenaMB={args.arena_mb}",
        f"option.Hash={args.hash_mb}",
    ]
    if weights_path is not None and weights_path.is_file():
        finn_engine_args.append(f"option.WeightsFile={weights_path}")
    if args.nnue_file is not None:
        nnue_path = args.nnue_file.resolve()
        if not nnue_path.is_file():
            raise RuntimeError(f"NNUE file not found: {nnue_path}")
        finn_engine_args.append(f"option.NnueFile={nnue_path}")

    opp_engine_args = ["-engine", f"cmd={opp_bin}", f"name={opp_name}"]
    if args.opp_threads is not None:
        opp_engine_args.append(f"option.Threads={args.opp_threads}")
    if args.opp_hash_mb is not None:
        opp_engine_args.append(f"option.Hash={args.opp_hash_mb}")

    book_format = "pgn" if book_path.suffix.lower() == ".pgn" else "epd"
    pgn_path.parent.mkdir(parents=True, exist_ok=True)
    rounds = (args.games + 1) // 2

    fc_cmd = [
        str(fastchess_bin),
        *finn_engine_args,
        *opp_engine_args,
        "-openings",
        f"file={book_path}",
        f"format={book_format}",
        "order=random",
        "-sprt",
        f"elo0={args.elo0}",
        f"elo1={args.elo1}",
        f"alpha={args.alpha}",
        f"beta={args.beta}",
        "-each",
        f"tc={args.tc}",
        "-games",
        "2",
        "-rounds",
        str(rounds),
        "-concurrency",
        str(args.concurrency),
        "-pgnout",
        f"file={pgn_path}",
        "-recover",
    ]

    proc = run_cmd(fc_cmd, cwd=repo_root, check=True)
    summary = parse_sprt_output(proc.stdout + "\n" + proc.stderr)

    disagreement_count = 0
    disagreement_path: Path | None = None
    if args.disagreement_out is not None:
        disagreement_path = (
            args.disagreement_out
            if args.disagreement_out.is_absolute()
            else (repo_root / args.disagreement_out)
        )
        disagreement_count = extract_disagreements_jsonl(
            pgn_path, disagreement_path, swing_cp=args.swing_cp
        )

    report: dict[str, object] = {
        "phase": "2_sprt_gauntlet",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "elapsed_s": round(time.time() - started, 3),
        "environment": gpu_env.to_dict(),
        "config": {
            "finn_bin": str(finn_bin),
            "opponent": opp_name,
            "opponent_bin": str(opp_bin),
            "weights_file": str(weights_path) if weights_path else None,
            "nnue_file": str(args.nnue_file.resolve()) if args.nnue_file else None,
            "book": str(book_path),
            "tc": args.tc,
            "games": args.games,
            "concurrency": args.concurrency,
            "threads": args.threads,
            "gpu_threads": args.gpu_threads,
            "gpus": gpu_ids,
            "arena_mb": args.arena_mb,
            "hash_mb": args.hash_mb,
            "elo0": args.elo0,
            "elo1": args.elo1,
            "alpha": args.alpha,
            "beta": args.beta,
        },
        "sprt": {
            "verdict": summary.verdict,
            "elo": summary.elo,
            "elo_error": summary.elo_error,
            "llr": summary.llr,
            "lower_bound": summary.lower_bound,
            "upper_bound": summary.upper_bound,
            "wins": summary.wins,
            "losses": summary.losses,
            "draws": summary.draws,
        },
        "artifacts": {
            "pgn": str(pgn_path),
            "disagreement_jsonl": str(disagreement_path) if disagreement_path else None,
            "disagreement_rows": disagreement_count,
        },
    }
    write_json_report(out_path, report)
    print(
        f"phase2_sprt_gauntlet verdict={summary.verdict} "
        f"(W={summary.wins} D={summary.draws} L={summary.losses}, elo={summary.elo}); "
        f"report={out_path}"
    )
    return 0 if summary.verdict != "H0_ACCEPTED" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 cloud-GPU fastchess SPRT gauntlet for Finn."
    )
    parser.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    parser.add_argument("--work-dir", type=Path, default=Path("results/phase2_work"))
    parser.add_argument("--out", type=Path, default=Path("results/phase2_sprt_gauntlet.json"))
    parser.add_argument("--pgn-out", type=Path, default=Path("gauntlet.pgn"))
    parser.add_argument("--disagreement-out", type=Path, default=None)
    parser.add_argument("--swing-cp", type=int, default=150)

    parser.add_argument("--finn-bin", type=Path, default=Path("target/release/finn"))
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--lc0-weights", type=Path, default=None)
    parser.add_argument("--weights-file", type=Path, default=None)
    parser.add_argument("--nnue-file", type=Path, default=None)
    parser.add_argument("--quant", choices=("fp16", "int8", "fp8"), default="int8")
    parser.add_argument("--force-convert", action="store_true")

    parser.add_argument("--opponent", choices=("stockfish19", "lc0", "reckless"), default="stockfish19")
    parser.add_argument("--opponent-bin", type=Path, default=None)
    parser.add_argument("--opp-threads", type=int, default=None)
    parser.add_argument("--opp-hash-mb", type=int, default=None)
    parser.add_argument("--book", type=Path, required=True, help="Path to UHO .epd or .pgn opening book")

    parser.add_argument("--tc", type=str, default="10+0.1")
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu-threads", type=int, default=2)
    parser.add_argument("--gpus", type=str, default="")
    parser.add_argument("--arena-mb", type=int, default=256)
    parser.add_argument("--hash-mb", type=int, default=128)

    parser.add_argument("--elo0", type=float, default=0.0)
    parser.add_argument("--elo1", type=float, default=10.0)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.05)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_phase2_sprt(args)


if __name__ == "__main__":
    raise SystemExit(main())

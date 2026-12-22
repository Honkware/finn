#!/usr/bin/env python3
"""Top-10 Boss Gauntlet runner (fastchess + BayesElo) for Finn AbOnly and AbPrimary."""

from __future__ import annotations

import argparse
import math
import re
import statistics
import subprocess
import time
from pathlib import Path


def _summarize_pgn(label: str, eng: str, pgn: Path) -> str:
    txt = pgn.read_text(errors="replace") if pgn.is_file() else ""
    w = d = l = ff = 0
    d1, d2 = [], []
    for blk in re.split(r'(?=\[Event ")', txt.strip()):
        m1 = re.search(r'\[White "([^"]+)"\]', blk)
        mr = re.search(r'\[Result "([^"]+)"\]', blk)
        if not (m1 and mr):
            continue
        r = mr.group(1)
        if r not in ("1-0", "0-1", "1/2-1/2"):
            continue
        wa = m1.group(1) == eng
        if "forfeit" in blk.lower() or "illegal" in blk.lower():
            ff += 1
        if r == "1/2-1/2":
            d += 1
        elif (r == "1-0" and wa) or (r == "0-1" and not wa):
            w += 1
        else:
            l += 1
        for idx, m in enumerate(re.finditer(r"\{([+-]?\d+\.\d+|M[+-]?\d+)/(\d+)\s", blk)):
            dv = int(m.group(2))
            if (idx % 2 == 0) == wa:
                d1.append(dv)
            else:
                d2.append(dv)
    n = max(1, w + d + l)
    pts = w + 0.5 * d
    elo = -400.0 * math.log10(1.0 / min(0.999, max(0.001, pts / n)) - 1.0)
    return (
        f"{label:32s} {pts:5.1f}/{n:<3d} ({elo:+6.1f} Elo, W{w}/D{d}/L{l}) "
        f"depth={statistics.mean(d1) if d1 else 0:.1f}vs{statistics.mean(d2) if d2 else 0:.1f} ff={ff}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--finn-bin", type=Path, required=True)
    parser.add_argument("--bench-dir", type=Path, default=Path("/workspace/bench"))
    parser.add_argument("--syzygy", type=Path, default=Path("/workspace/syzygy345"))
    parser.add_argument("--epd", type=Path, required=True)
    parser.add_argument("--nnue", type=Path, required=True)
    parser.add_argument("--small-nnue", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--tune-env", type=str, default="")
    parser.add_argument("--mode", choices=("AbOnly", "AbPrimary", "both"), default="AbOnly")
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=60)
    parser.add_argument("--tc", type=str, default="10+0.1")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fc = args.bench_dir / "fastchess"
    be = args.bench_dir / "bayeselo"
    adjud = f"-draw movenumber=40 movecount=8 score=10 -resign movecount=3 score=600 twosided=true -tb {args.syzygy}"

    wrap = Path("/tmp/finn_gauntlet_wrap.sh")
    exports = f'export FINN_TUNE_PARAMS="{args.tune_env}"\n' if args.tune_env else ""
    wrap.write_text(f'#!/usr/bin/env bash\n{exports}exec {args.finn_bin} "$@"\n')
    wrap.chmod(0o755)

    modes = ["AbOnly", "AbPrimary"] if args.mode == "both" else [args.mode]
    bosses = [
        ("SF19_Full", args.bench_dir / "sf19"),
        ("Reckless", args.bench_dir / "reckless"),
        ("PlentyChess", args.bench_dir / "plentychess"),
        ("Viridithas", args.bench_dir / "viridithas"),
        ("Stormphrax", args.bench_dir / "stormphrax"),
    ]
    hash_mb = max(64, args.threads * 64)
    lines: list[str] = []
    pgns: list[Path] = []
    t0 = time.perf_counter()

    for mode in modes:
        if mode == "AbPrimary" and (args.weights is None or not args.weights.is_file()):
            continue
        finn_opts = [
            f"'option.SearchMode={mode}'",
            f"'option.Threads={args.threads}'",
            f"'option.Hash={hash_mb}'",
            "'option.Move Overhead=30'",
            f"'option.NnueFile={args.nnue}'",
            f"'option.SyzygyPath={args.syzygy}'",
        ]
        if args.small_nnue is not None and args.small_nnue.is_file():
            finn_opts.append(f"'option.SmallNnueFile={args.small_nnue}'")
        if mode == "AbPrimary" and args.weights is not None:
            finn_opts.append(f"'option.WeightsFile={args.weights}'")
        eng_name = f"Finn_{mode}"
        conc = 1 if mode == "AbPrimary" else args.concurrency

        for bname, bbin in bosses:
            if not bbin.is_file():
                continue
            pgn = args.out_dir / f"{mode.lower()}_vs_{bname.lower()}.pgn"
            pgn.unlink(missing_ok=True)
            cmd = (
                f"{fc} "
                f"-engine cmd={wrap} name={eng_name} {' '.join(finn_opts)} "
                f"-engine cmd={bbin} name={bname} 'option.Threads={args.threads}' 'option.Hash={hash_mb}' "
                f"-openings file={args.epd} format=epd order=sequential -each tc={args.tc} "
                f"-rounds {args.rounds} -repeat -concurrency {conc} -recover {adjud} "
                f"-pgnout file={pgn}"
            )
            subprocess.run(cmd, shell=True, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            line = _summarize_pgn(f"{eng_name}_vs_{bname}", eng_name, pgn)
            print(line, flush=True)
            lines.append(line)
            pgns.append(pgn)

    if pgns and be.is_file():
        comb = args.out_dir / "combined_gauntlet.pgn"
        comb.write_text("\n\n".join(p.read_text(errors="replace") for p in pgns if p.is_file()))
        res = subprocess.run(
            [str(be)],
            input=f"readpgn {comb}\nelo\nmm\nexactdist\noffset 3800 SF19_Full\nratings\nlos\nx\nx\n",
            capture_output=True,
            text=True,
            check=False,
        )
        lines.append("=== BAYESELO (ANCHORED SF19_Full=3800) ===")
        lines.append(res.stdout)

    lines.append(f"WALL_S={time.perf_counter() - t0:.1f}")
    summary = "\n".join(lines) + "\n"
    (args.out_dir / "GAUNTLET_SUMMARY.txt").write_text(summary)
    print(summary, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

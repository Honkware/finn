#!/usr/bin/env python3
"""Top-10 Boss Gauntlet runner (16-way GPU-sharded fastchess + pentanomial + BayesElo)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import queue
import re
import shlex
import stat
import statistics
import subprocess
import time
from pathlib import Path


def _parse_pgn_metrics(eng: str, pgn: Path) -> dict:
    txt = pgn.read_text(encoding="utf-8", errors="replace") if pgn.is_file() else ""
    w = d = l = ff = 0
    d1: list[int] = []
    d2: list[int] = []
    game_scores: list[float] = []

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
            game_scores.append(0.5)
        elif (r == "1-0" and wa) or (r == "0-1" and not wa):
            w += 1
            game_scores.append(1.0)
        else:
            l += 1
            game_scores.append(0.0)
        for idx, m in enumerate(re.finditer(r"\{([+-]?\d+\.\d+|M[+-]?\d+)/(\d+)\s", blk)):
            dv = int(m.group(2))
            if (idx % 2 == 0) == wa:
                d1.append(dv)
            else:
                d2.append(dv)

    penta = [0, 0, 0, 0, 0]  # [LL, LD, WL/DD, WD, WW]
    for i in range(0, len(game_scores) - 1, 2):
        bucket = int(round((game_scores[i] + game_scores[i + 1]) * 2.0))
        if 0 <= bucket <= 4:
            penta[bucket] += 1

    n = w + d + l
    pts = w + 0.5 * d
    mu_g = pts / max(1, n)
    mu_c = min(0.999, max(0.001, mu_g))
    elo = -400.0 * math.log10(1.0 / mu_c - 1.0)

    n_pairs = sum(penta)
    if n_pairs > 0:
        xs = (0.0, 0.25, 0.5, 0.75, 1.0)
        mu_p = sum(c * x for c, x in zip(penta, xs)) / n_pairs
        var_p = sum(c * ((x - mu_p) ** 2) for c, x in zip(penta, xs)) / n_pairs
        se_p = math.sqrt(var_p / n_pairs) if n_pairs > 1 else 0.0
        lo_c = min(0.999, max(0.001, mu_p - 1.959964 * se_p))
        hi_c = min(0.999, max(0.001, mu_p + 1.959964 * se_p))
        ci95 = 0.5 * (
            (-400.0 * math.log10(1.0 / hi_c - 1.0))
            - (-400.0 * math.log10(1.0 / lo_c - 1.0))
        )
        z = (mu_p - 0.5) / se_p if se_p > 1e-9 else (10.0 if mu_p > 0.5 else (-10.0 if mu_p < 0.5 else 0.0))
        los_pct = 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))
    else:
        ci95 = 0.0
        los_pct = 50.0

    return {
        "games": n,
        "points": pts,
        "wins": w,
        "draws": d,
        "losses": l,
        "forfeits": ff,
        "elo": round(elo, 2),
        "ci95": round(ci95, 2),
        "los_pct": round(los_pct, 1),
        "penta": penta,
        "depth_finn": round(statistics.mean(d1), 1) if d1 else 0.0,
        "depth_opp": round(statistics.mean(d2), 1) if d2 else 0.0,
    }


def _format_summary_line(label: str, m: dict) -> str:
    return (
        f"{label:32s} {m['points']:5.1f}/{m['games']:<3d} "
        f"({m['elo']:+6.1f} +/-{m['ci95']:4.1f} Elo, LOS={m['los_pct']:5.1f}%, "
        f"W{m['wins']}/D{m['draws']}/L{m['losses']}, penta={m['penta']}) "
        f"depth={m['depth_finn']:.1f}vs{m['depth_opp']:.1f} ff={m['forfeits']}"
    )


def _write_wrapper(
    path: Path,
    finn_bin: Path,
    tune_env: str,
    tm_env: str,
    oracle_cfg: str,
    gpu_id: int | None,
) -> Path:
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    if gpu_id is not None:
        lines.append(f"export CUDA_VISIBLE_DEVICES={shlex.quote(str(gpu_id))}")
    if tune_env:
        lines.append(f"export FINN_TUNE_PARAMS={shlex.quote(tune_env)}")
    if tm_env:
        lines.append(f"export FINN_TM_PARAMS={shlex.quote(tm_env)}")
    if oracle_cfg:
        lines.append(f"export FINN_ORACLE_CFG={shlex.quote(oracle_cfg)}")
    lines.append(f"exec {shlex.quote(str(finn_bin))} \"$@\"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    return path


def _build_fastchess_cmd(
    fc_bin: Path,
    wrap_bin: Path,
    eng_name: str,
    finn_opts: list[str],
    boss_name: str,
    boss_bin: Path,
    threads: int,
    hash_mb: int,
    epd_path: Path,
    tc: str,
    rounds: int,
    concurrency: int,
    syzygy: Path | None,
    pgn_out: Path,
    sprt_args: tuple[float, float, float, float] | None,
) -> list[str]:
    cmd = [
        str(fc_bin),
        "-engine",
        f"cmd={wrap_bin}",
        f"name={eng_name}",
        *finn_opts,
        "-engine",
        f"cmd={boss_bin}",
        f"name={boss_name}",
        f"option.Threads={threads}",
        f"option.Hash={hash_mb}",
        "-openings",
        f"file={epd_path}",
        "format=epd",
        "order=sequential",
        "-each",
        f"tc={tc}",
        "-rounds",
        str(rounds),
        "-repeat",
        "-concurrency",
        str(concurrency),
        "-recover",
        "-draw",
        "movenumber=40",
        "movecount=8",
        "score=10",
        "-resign",
        "movecount=3",
        "score=600",
        "twosided=true",
        "-pgnout",
        f"file={pgn_out}",
    ]
    if syzygy is not None and syzygy.is_dir():
        cmd.extend(["-tb", str(syzygy)])
    if sprt_args is not None:
        elo0, elo1, alpha, beta = sprt_args
        cmd.extend(
            [
                "-sprt",
                f"elo0={elo0}",
                f"elo1={elo1}",
                f"alpha={alpha}",
                f"beta={beta}",
            ]
        )
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Top-10 Boss Gauntlet runner with 16-way GPU sharding for AbPrimary."
    )
    parser.add_argument("--finn-bin", type=Path, required=True)
    parser.add_argument("--bench-dir", type=Path, default=Path("/workspace/bench"))
    parser.add_argument("--syzygy", type=Path, default=Path("/workspace/syzygy345"))
    parser.add_argument("--epd", type=Path, required=True)
    parser.add_argument("--nnue", type=Path, required=True)
    parser.add_argument("--small-nnue", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--tune-env", type=str, default=os.environ.get("FINN_TUNE_PARAMS", ""))
    parser.add_argument("--tm-env", type=str, default=os.environ.get("FINN_TM_PARAMS", ""))
    parser.add_argument("--oracle-cfg", type=str, default=os.environ.get("FINN_ORACLE_CFG", ""))
    parser.add_argument("--mode", choices=("AbOnly", "AbPrimary", "both"), default="AbOnly")
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--hybrid-threads", type=int, default=0, help="Threads for AbPrimary (0=use --threads)")
    parser.add_argument("--concurrency", type=int, default=60, help="Concurrency for AbOnly matches")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs for AbPrimary")
    parser.add_argument("--slots-per-gpu", type=int, default=2, help="Concurrent AbPrimary match slots per GPU")
    parser.add_argument("--tc", type=str, default="10+0.1")
    parser.add_argument("--sprt", action="store_true", help="Enable fastchess -sprt early stopping")
    parser.add_argument("--sprt-elo0", type=float, default=0.0)
    parser.add_argument("--sprt-elo1", type=float, default=5.0)
    parser.add_argument("--sprt-alpha", type=float, default=0.05)
    parser.add_argument("--sprt-beta", type=float, default=0.05)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wrap_dir = args.out_dir / ".wrappers"
    shard_dir = args.out_dir / ".shards"
    wrap_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    fc = args.bench_dir / "fastchess"
    be = args.bench_dir / "bayeselo"
    gpus = [int(tok.strip()) for tok in args.gpus.split(",") if tok.strip()]
    if not gpus:
        gpus = [0]
    gpu_slots = [(gpu_id, slot_idx) for slot_idx in range(max(1, args.slots_per_gpu)) for gpu_id in gpus]

    openings = [ln.strip() for ln in args.epd.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not openings:
        raise SystemExit(f"error: no EPD lines found in {args.epd}")

    sprt_args = (
        (args.sprt_elo0, args.sprt_elo1, args.sprt_alpha, args.sprt_beta)
        if args.sprt
        else None
    )

    modes = ["AbOnly", "AbPrimary"] if args.mode == "both" else [args.mode]
    all_bosses = [
        ("SF19_Full", args.bench_dir / "sf19"),
        ("Reckless", args.bench_dir / "reckless"),
        ("PlentyChess", args.bench_dir / "plentychess"),
        ("Viridithas", args.bench_dir / "viridithas"),
        ("Stormphrax", args.bench_dir / "stormphrax"),
    ]
    active_bosses = [(name, path) for name, path in all_bosses if path.is_file()]

    lines: list[str] = []
    pgns: list[Path] = []
    structured_matches: list[dict] = []
    t0 = time.perf_counter()

    for mode in modes:
        if mode == "AbPrimary" and (args.weights is None or not args.weights.is_file()):
            continue

        mode_threads = args.hybrid_threads if (mode == "AbPrimary" and args.hybrid_threads > 0) else args.threads
        hash_mb = max(64, mode_threads * 64)
        eng_name = f"Finn_{mode}"
        finn_opts = [
            f"option.SearchMode={mode}",
            f"option.Threads={mode_threads}",
            f"option.Hash={hash_mb}",
            "option.Move Overhead=30",
            f"option.NnueFile={args.nnue}",
        ]
        if args.syzygy.is_dir():
            finn_opts.append(f"option.SyzygyPath={args.syzygy}")
        if args.small_nnue is not None and args.small_nnue.is_file():
            finn_opts.append(f"option.SmallNnueFile={args.small_nnue}")
        if mode == "AbPrimary" and args.weights is not None:
            finn_opts.append(f"option.WeightsFile={args.weights}")
            # CUDA_VISIBLE_DEVICES in each slot wrapper remaps the assigned GPU to ordinal 0.
            finn_opts.append("option.GPUs=0")

        if mode == "AbOnly":
            cpu_wrap = _write_wrapper(
                wrap_dir / "finn_abonly.sh",
                args.finn_bin,
                args.tune_env,
                args.tm_env,
                args.oracle_cfg,
                gpu_id=None,
            )
            for bname, bbin in active_bosses:
                pgn = args.out_dir / f"{mode.lower()}_vs_{bname.lower()}.pgn"
                pgn.unlink(missing_ok=True)
                cmd = _build_fastchess_cmd(
                    fc_bin=fc,
                    wrap_bin=cpu_wrap,
                    eng_name=eng_name,
                    finn_opts=finn_opts,
                    boss_name=bname,
                    boss_bin=bbin,
                    threads=mode_threads,
                    hash_mb=hash_mb,
                    epd_path=args.epd,
                    tc=args.tc,
                    rounds=args.rounds,
                    concurrency=args.concurrency,
                    syzygy=args.syzygy,
                    pgn_out=pgn,
                    sprt_args=sprt_args,
                )
                subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                metrics = _parse_pgn_metrics(eng_name, pgn)
                label = f"{eng_name}_vs_{bname}"
                line = _format_summary_line(label, metrics)
                print(line, flush=True)
                lines.append(line)
                pgns.append(pgn)
                structured_matches.append({"mode": mode, "boss": bname, "label": label, **metrics})
            continue

        # AbPrimary: shard across all (GPU x slots_per_gpu) workers concurrently across the 5 bosses.
        slot_queue: queue.Queue[tuple[int, int, Path]] = queue.Queue()
        for gpu_id, slot_idx in gpu_slots:
            swrap = _write_wrapper(
                wrap_dir / f"finn_gpu{gpu_id}_s{slot_idx}.sh",
                args.finn_bin,
                args.tune_env,
                args.tm_env,
                args.oracle_cfg,
                gpu_id=gpu_id,
            )
            slot_queue.put((gpu_id, slot_idx, swrap))

        jobs: list[tuple[str, Path, int, Path, Path, int]] = []
        boss_shard_pgns: dict[str, list[Path]] = {bname: [] for bname, _ in active_bosses}

        if args.sprt or not active_bosses:
            # In SPRT mode, keep one continuous fastchess process per boss so LLR stopping stays exact.
            for bname, bbin in active_bosses:
                spgn = shard_dir / f"abprimary_vs_{bname.lower()}_sprt.pgn"
                spgn.unlink(missing_ok=True)
                jobs.append((bname, bbin, 0, args.epd, spgn, args.rounds))
                boss_shard_pgns[bname].append(spgn)
        else:
            shards_per_boss = min(
                args.rounds,
                max(1, math.ceil(len(gpu_slots) / max(1, len(active_bosses)))),
            )
            base_chunk = args.rounds // shards_per_boss
            rem = args.rounds % shards_per_boss
            for bname, bbin in active_bosses:
                cursor = 0
                for sidx in range(shards_per_boss):
                    c_rounds = base_chunk + (1 if sidx < rem else 0)
                    if c_rounds <= 0:
                        continue
                    slice_lines = [openings[(cursor + k) % len(openings)] for k in range(c_rounds)]
                    cursor += c_rounds
                    sepd = shard_dir / f"abprimary_{bname.lower()}_s{sidx}.epd"
                    spgn = shard_dir / f"abprimary_{bname.lower()}_s{sidx}.pgn"
                    sepd.write_text("\n".join(slice_lines) + "\n", encoding="utf-8")
                    spgn.unlink(missing_ok=True)
                    jobs.append((bname, bbin, sidx, sepd, spgn, c_rounds))
                    boss_shard_pgns[bname].append(spgn)

        def _run_gpu_shard(job: tuple[str, Path, int, Path, Path, int]) -> None:
            bname, bbin, _sidx, sepd, spgn, c_rounds = job
            gpu_id, slot_idx, swrap = slot_queue.get()
            try:
                cmd = _build_fastchess_cmd(
                    fc_bin=fc,
                    wrap_bin=swrap,
                    eng_name=eng_name,
                    finn_opts=finn_opts,
                    boss_name=bname,
                    boss_bin=bbin,
                    threads=mode_threads,
                    hash_mb=hash_mb,
                    epd_path=sepd,
                    tc=args.tc,
                    rounds=c_rounds,
                    concurrency=1,
                    syzygy=args.syzygy,
                    pgn_out=spgn,
                    sprt_args=sprt_args,
                )
                subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            finally:
                slot_queue.put((gpu_id, slot_idx, swrap))

        print(
            f"[gauntlet] AbPrimary sharded: bosses={len(active_bosses)} shards={len(jobs)} "
            f"gpu_slots={len(gpu_slots)} (gpus={gpus}, slots_per_gpu={args.slots_per_gpu})",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_slots)) as pool:
            futs = [pool.submit(_run_gpu_shard, job) for job in jobs]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

        for bname, _ in active_bosses:
            merged_pgn = args.out_dir / f"{mode.lower()}_vs_{bname.lower()}.pgn"
            chunks = [
                sp.read_text(encoding="utf-8", errors="replace").strip()
                for sp in boss_shard_pgns[bname]
                if sp.is_file()
            ]
            merged_pgn.write_text("\n\n".join(c for c in chunks if c) + "\n", encoding="utf-8")
            metrics = _parse_pgn_metrics(eng_name, merged_pgn)
            label = f"{eng_name}_vs_{bname}"
            line = _format_summary_line(label, metrics)
            print(line, flush=True)
            lines.append(line)
            pgns.append(merged_pgn)
            structured_matches.append({"mode": mode, "boss": bname, "label": label, **metrics})

    bayeselo_out = ""
    if pgns and be.is_file():
        comb = args.out_dir / "combined_gauntlet.pgn"
        comb.write_text(
            "\n\n".join(p.read_text(encoding="utf-8", errors="replace").strip() for p in pgns if p.is_file())
            + "\n",
            encoding="utf-8",
        )
        anchor = "SF19_Full" if any(b == "SF19_Full" for b, _ in active_bosses) else (active_bosses[0][0] if active_bosses else "")
        offset_cmd = f"offset 3800 {anchor}\n" if anchor else ""
        res = subprocess.run(
            [str(be)],
            input=f"readpgn {comb}\nelo\nmm\nexactdist\n{offset_cmd}ratings\nlos\nx\nx\n",
            capture_output=True,
            text=True,
            check=False,
        )
        bayeselo_out = res.stdout
        lines.append(f"=== BAYESELO (ANCHORED {anchor}=3800) ===")
        lines.append(bayeselo_out)

    wall_s = round(time.perf_counter() - t0, 1)
    lines.append(f"WALL_S={wall_s:.1f}")
    summary = "\n".join(lines) + "\n"
    (args.out_dir / "GAUNTLET_SUMMARY.txt").write_text(summary, encoding="utf-8")
    (args.out_dir / "GAUNTLET_SUMMARY.json").write_text(
        json.dumps(
            {
                "wall_s": wall_s,
                "mode": args.mode,
                "rounds": args.rounds,
                "tc": args.tc,
                "gpus": gpus,
                "slots_per_gpu": args.slots_per_gpu,
                "sprt": args.sprt,
                "matches": structured_matches,
                "total_forfeits": sum(m["forfeits"] for m in structured_matches),
                "mean_elo": round(
                    statistics.mean(m["elo"] for m in structured_matches), 2
                )
                if structured_matches
                else 0.0,
                "bayeselo": bayeselo_out,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(summary, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

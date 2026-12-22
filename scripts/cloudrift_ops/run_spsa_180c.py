#!/usr/bin/env python3
"""High-concurrency SPSA tuner for Finn's SearchParams via FINN_TUNE_PARAMS."""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import time
from pathlib import Path


def _parse_score(pgn: Path, engine_name: str) -> tuple[float, int]:
    if not pgn.is_file():
        return 0.0, 0
    txt = pgn.read_text(errors="replace")
    pts = 0.0
    n = 0
    for blk in re.split(r'(?=\[Event ")', txt.strip()):
        m1 = re.search(r'\[White "([^"]+)"\]', blk)
        mr = re.search(r'\[Result "([^"]+)"\]', blk)
        if not (m1 and mr):
            continue
        res = mr.group(1)
        if res not in ("1-0", "0-1", "1/2-1/2"):
            continue
        n += 1
        wa = m1.group(1) == engine_name
        if res == "1/2-1/2":
            pts += 0.5
        elif (res == "1-0" and wa) or (res == "0-1" and not wa):
            pts += 1.0
    return pts, n


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--finn-bin", type=Path, required=True)
    parser.add_argument("--fastchess", type=Path, required=True)
    parser.add_argument("--nnue", type=Path, required=True)
    parser.add_argument("--small-nnue", type=Path, default=None)
    parser.add_argument("--syzygy", type=Path, required=True)
    parser.add_argument("--epd", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--pairs-per-iter", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=60)
    parser.add_argument("--tc", type=str, default="2+0.03")
    parser.add_argument("--init-env", type=str, default="")
    parser.add_argument("--seed", type=int, default=20261222)
    args = parser.parse_args()

    openings = [ln.strip() for ln in args.epd.read_text().splitlines() if ln.strip()]
    specs = [
        ("rfp_d", 72.0, 35.0, 130.0, 8.0, 12.0),
        ("rfp_imp", 52.0, 10.0, 100.0, 8.0, 12.0),
        ("rfp_ow", 18.0, 0.0, 60.0, 6.0, 8.0),
        ("razor_d", 220.0, 100.0, 400.0, 24.0, 32.0),
        ("nmp_div", 200.0, 100.0, 360.0, 20.0, 28.0),
        ("probcut_m", 200.0, 100.0, 360.0, 20.0, 28.0),
        ("lmr_base_100", 80.0, 40.0, 140.0, 10.0, 14.0),
        ("lmr_div_100", 235.0, 160.0, 320.0, 18.0, 24.0),
        ("lmr_hist_div", 16000.0, 4000.0, 32000.0, 1800.0, 2400.0),
        ("lmr_cut", 1024.0, 256.0, 3072.0, 200.0, 280.0),
        ("lmr_noimp", 1024.0, 128.0, 2048.0, 180.0, 240.0),
        ("fp_base", 115.0, 40.0, 260.0, 18.0, 24.0),
        ("fp_d", 85.0, 35.0, 160.0, 12.0, 18.0),
        ("hist_prune_m", 2800.0, 800.0, 5000.0, 350.0, 480.0),
        ("see_quiet_m", 65.0, 25.0, 140.0, 10.0, 14.0),
        ("see_cap_m", 95.0, 35.0, 170.0, 12.0, 18.0),
    ]
    if args.small_nnue is not None and args.small_nnue.is_file():
        specs.append(("small_thresh", 960.0, 200.0, 1800.0, 120.0, 160.0))

    init_map: dict[str, float] = {}
    for tok in args.init_env.split(","):
        if "=" in tok:
            k, v = tok.split("=", 1)
            init_map[k.strip()] = float(v.strip())
    theta = [max(s[2], min(s[3], init_map.get(s[0], s[1]))) for s in specs]

    rng = random.Random(args.seed)
    alpha_exp, gamma_exp, stab_a = 0.602, 0.101, 15.0
    t0 = time.perf_counter()

    def fmt_env(vals: list[float]) -> str:
        return ",".join(f"{specs[i][0]}={int(round(vals[i]))}" for i in range(len(specs)))

    def write_wrap(path: Path, env_str: str) -> None:
        path.write_text(f'#!/usr/bin/env bash\nexport FINN_TUNE_PARAMS="{env_str}"\nexec {args.finn_bin} "$@"\n')
        path.chmod(0o755)

    sm_opt = f"'option.SmallNnueFile={args.small_nnue}' " if (args.small_nnue and args.small_nnue.is_file()) else ""
    w_plus = Path("/tmp/spsa_plus.sh")
    w_minus = Path("/tmp/spsa_minus.sh")
    epd_tmp = Path("/tmp/spsa_open.epd")
    pgn_tmp = Path("/tmp/spsa_iter.pgn")

    for k in range(1, args.iters + 1):
        ck_scale = 1.0 / (k**gamma_exp)
        ak_scale = 1.0 / ((k + stab_a) ** alpha_exp)
        delta = [1.0 if rng.random() < 0.5 else -1.0 for _ in specs]
        p_plus = [max(specs[i][2], min(specs[i][3], theta[i] + delta[i] * specs[i][4] * ck_scale)) for i in range(len(specs))]
        p_minus = [max(specs[i][2], min(specs[i][3], theta[i] - delta[i] * specs[i][4] * ck_scale)) for i in range(len(specs))]
        write_wrap(w_plus, fmt_env(p_plus))
        write_wrap(w_minus, fmt_env(p_minus))
        chosen = rng.choices(openings, k=args.pairs_per_iter)
        epd_tmp.write_text("\n".join(chosen) + "\n")
        pgn_tmp.unlink(missing_ok=True)
        cmd = (
            f"{args.fastchess} "
            f"-engine cmd={w_plus} name=Plus 'option.SearchMode=AbOnly' 'option.Threads=1' 'option.Hash=64' "
            f"'option.Move Overhead=25' 'option.NnueFile={args.nnue}' {sm_opt}'option.SyzygyPath={args.syzygy}' "
            f"-engine cmd={w_minus} name=Minus 'option.SearchMode=AbOnly' 'option.Threads=1' 'option.Hash=64' "
            f"'option.Move Overhead=25' 'option.NnueFile={args.nnue}' {sm_opt}'option.SyzygyPath={args.syzygy}' "
            f"-openings file={epd_tmp} format=epd order=sequential -each tc={args.tc} "
            f"-rounds {args.pairs_per_iter} -repeat -concurrency {args.concurrency} -recover "
            f"-draw movenumber=40 movecount=8 score=10 -resign movecount=3 score=600 twosided=true -tb {args.syzygy} "
            f"-pgnout file={pgn_tmp}"
        )
        subprocess.run(cmd, shell=True, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pts, n = _parse_score(pgn_tmp, "Plus")
        if n > 0:
            score_diff = (pts - 0.5 * n) / max(1.0, 0.5 * n)
            for i in range(len(specs)):
                theta[i] = max(specs[i][2], min(specs[i][3], theta[i] + specs[i][5] * ak_scale * score_diff * delta[i]))
        if k % 10 == 0 or k == args.iters:
            print(f"[SPSA {k:03d}/{args.iters}] pts={pts:.1f}/{n} dt={time.perf_counter()-t0:.0f}s env={fmt_env(theta)}", flush=True)

    payload = {
        "env": fmt_env(theta),
        "params": {specs[i][0]: int(round(theta[i])) for i in range(len(specs))},
        "iters": args.iters,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"SPSA_DONE env={payload['env']} wall={payload['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Concurrent 20-shard Lichess/chess-position-evaluations ingest into FNNUE006 and policy .npy shards."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


def _ingest_one(
    shard_idx: int,
    datagen_bin: Path,
    npy_dir: Path,
    pol_dir: Path | None,
    threads_per_job: int,
    min_depth: int,
    td_scale_cp: float,
    hf_cache: Path,
    policy_prob_pct: int,
) -> str:
    t0 = time.perf_counter()
    fname = f"data/data_{shard_idx:04d}.parquet"
    pq_path = hf_hub_download(
        repo_id="Lichess/chess-position-evaluations",
        filename=fname,
        repo_type="dataset",
        local_dir=str(hf_cache),
    )
    pf = pq.ParquetFile(pq_path)
    cols = [c for c in ("fen", "cp", "mate", "depth", "line") if c in pf.schema.names]

    cmd = [
        str(datagen_bin),
        "--arch",
        "v6",
        "--ingest-tsv",
        "-",
        "--threads",
        str(threads_per_job),
        "--shard-prefix",
        f"li{shard_idx:02d}",
        "--td-scale-cp",
        str(td_scale_cp),
        "--npy-dir",
        str(npy_dir),
        "--shard-size",
        "524288",
        "--seed",
        str(20261222 + shard_idx * 97),
    ]
    if pol_dir is not None:
        cmd.extend([
            "--policy-npy-dir",
            str(pol_dir),
            "--policy-shard-size",
            "262144",
            "--policy-prob-pct",
            str(policy_prob_pct),
        ])

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True, bufsize=4 << 20)
    assert proc.stdin is not None
    emitted = 0
    cur_fen: str | None = None
    cur_depth = -1
    cur_cp = 0
    cur_mv = ""
    cur_mlh = 30.0
    buf: list[str] = []

    def _flush() -> None:
        nonlocal emitted
        if cur_fen is None:
            return
        buf.append(f"{cur_fen}\t{cur_cp}\t{cur_mv}\t{cur_mlh:.1f}\n")
        emitted += 1
        if len(buf) >= 16384:
            proc.stdin.write("".join(buf))
            buf.clear()

    for batch in pf.iter_batches(batch_size=65536, columns=cols):
        rows = batch.to_pydict()
        fens = rows["fen"]
        cps = rows.get("cp", [None] * len(fens))
        mates = rows.get("mate", [None] * len(fens))
        depths = rows.get("depth", [min_depth] * len(fens))
        lines = rows.get("line", [""] * len(fens))
        for fen, cp_v, mate_v, dep_v, ln_v in zip(fens, cps, mates, depths, lines):
            d_int = int(dep_v) if dep_v is not None else min_depth
            if d_int < min_depth:
                continue
            parts = fen.split()
            if len(parts) < 2:
                continue
            is_black = parts[1] == "b"
            if mate_v is not None:
                m_int = int(mate_v)
                w_cp = 3000 if m_int > 0 else -3000
                mlh = min(60.0, float(abs(m_int) * 2))
            elif cp_v is not None:
                w_cp = int(cp_v)
                mlh = 30.0
            else:
                continue
            stm_cp = -w_cp if is_black else w_cp
            mv = ""
            if ln_v:
                tok = str(ln_v).strip().split()[0]
                if 4 <= len(tok) <= 5:
                    mv = tok
            if fen != cur_fen:
                _flush()
                cur_fen = fen
                cur_depth = d_int
                cur_cp = stm_cp
                cur_mv = mv
                cur_mlh = mlh
            elif d_int > cur_depth or (d_int == cur_depth and not cur_mv and mv):
                cur_depth = d_int
                cur_cp = stm_cp
                if mv:
                    cur_mv = mv
                cur_mlh = mlh

    _flush()
    if buf:
        proc.stdin.write("".join(buf))
        buf.clear()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"shard {shard_idx}: finn-datagen exited {rc}")
    try:
        Path(pq_path).unlink(missing_ok=True)
    except OSError:
        pass
    return f"LI{shard_idx:02d}_OK emitted={emitted:,} dt={time.perf_counter() - t0:.1f}s"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datagen-bin", type=Path, required=True)
    parser.add_argument("--npy-dir", type=Path, required=True)
    parser.add_argument("--policy-dir", type=Path, default=None)
    parser.add_argument("--shards", type=str, default="0-19")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--min-depth", type=int, default=20)
    parser.add_argument("--td-scale-cp", type=float, default=175.0)
    parser.add_argument("--policy-prob-pct", type=int, default=100)
    parser.add_argument("--hf-cache", type=Path, default=Path("/tmp/hf_lichess"))
    args = parser.parse_args()

    if "-" in args.shards:
        lo, hi = args.shards.split("-", 1)
        shard_ids = list(range(int(lo), int(hi) + 1))
    else:
        shard_ids = [int(x) for x in args.shards.split(",") if x.strip()]

    args.npy_dir.mkdir(parents=True, exist_ok=True)
    if args.policy_dir is not None:
        args.policy_dir.mkdir(parents=True, exist_ok=True)
    args.hf_cache.mkdir(parents=True, exist_ok=True)

    nproc = os.cpu_count() or 16
    workers = max(1, min(args.workers, len(shard_ids)))
    threads_per_job = max(1, nproc // workers)
    t0 = time.perf_counter()
    print(
        f"[ingest] {len(shard_ids)} shards, workers={workers}, threads/job={threads_per_job}, "
        f"pol_pct={args.policy_prob_pct}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                _ingest_one,
                sid,
                args.datagen_bin,
                args.npy_dir,
                args.policy_dir,
                threads_per_job,
                args.min_depth,
                args.td_scale_cp,
                args.hf_cache,
                args.policy_prob_pct,
            ): sid
            for sid in shard_ids
        }
        for fut in as_completed(futs):
            print(fut.result(), flush=True)
    print(f"[ingest] ALL DONE in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""High-throughput 44-core Stockfish 19 MultiPV-4 UCI oracle generator for Transformer and FNNUE005 shards."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from train.co_train import encode_fen_planes, encode_history_fens_planes, uci_to_policy_index
from train.data_ingest import cp_to_wdl_triplet, pack_planes_bitpacked, pack_sparse_policy
from train.models.looped_smolgen import POLICY_SIZE
from train.train_nnue import extract_fen_features_v5

_INFO_DEPTH_RE = re.compile(r"\bdepth\s+(\d+)")
_INFO_MULTIPV_RE = re.compile(r"\bmultipv\s+(\d+)")
_INFO_SCORE_RE = re.compile(r"\bscore\s+(cp|mate)\s+(-?\d+)")
_INFO_WDL_RE = re.compile(r"\bwdl\s+(\d+)\s+(\d+)\s+(\d+)")
_INFO_PV_RE = re.compile(r"\bpv\s+([a-h][1-8][a-h][1-8][nbrq]?)")


@dataclass(slots=True, frozen=True)
class OracleCandidate:
    fen: str
    history_fens: tuple[str, ...] | None
    gpu_q: float | None
    priority: int  # 0 = disagreement/selfplay, 1 = book/epd


@dataclass(slots=True, frozen=True)
class PvEval:
    depth: int
    cp: float
    wdl: tuple[float, float, float]
    move_uci: str
    is_mate: bool
    mate_val: int


@dataclass(slots=True)
class OracleSample:
    fen: str
    history_fens: tuple[str, ...] | None
    gpu_q: float | None
    wdl: tuple[float, float, float]
    best_cp: float
    pv_moves: tuple[tuple[str, float], ...]
    mlh: float


def normalize_fen(raw: str) -> str | None:
    parts = raw.strip().split()
    if len(parts) < 4 or parts[1] not in ("w", "b"):
        return None
    if len(parts[0].split("/")) != 8:
        return None
    halfmove = parts[4] if len(parts) >= 5 and parts[4].isdigit() else "0"
    fullmove = parts[5] if len(parts) >= 6 and parts[5].isdigit() else "1"
    return f"{parts[0]} {parts[1]} {parts[2]} {parts[3]} {halfmove} {fullmove}"


def collect_candidates(
    input_paths: Sequence[Path],
    *,
    max_positions: int,
    seed: int = 2026,
) -> list[OracleCandidate]:
    """Load unique normalized positions, keeping disagreement/selfplay items before book EPDs."""
    by_fen: dict[str, OracleCandidate] = {}

    for path in input_paths:
        if not path.is_file() or path.stat().st_size == 0:
            continue
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            with path.open("r", encoding="utf-8", errors="ignore") as fh:
                for raw in fh:
                    s = raw.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    fen = normalize_fen(str(rec.get("fen", "")))
                    if fen is None:
                        continue
                    hist_raw = rec.get("history_fens")
                    hist: tuple[str, ...] | None = None
                    if isinstance(hist_raw, list) and hist_raw:
                        cleaned_h = [normalize_fen(str(h)) or str(h).strip() for h in hist_raw[-8:]]
                        if cleaned_h:
                            hist = tuple(cleaned_h)
                    gpu_q_val: float | None = None
                    if "gpu_q" in rec and rec["gpu_q"] is not None:
                        q_f = float(rec["gpu_q"])
                        if math.isfinite(q_f):
                            gpu_q_val = max(-1.0, min(1.0, q_f))
                    elif "q" in rec and rec["q"] is not None:
                        q_f = float(rec["q"])
                        if math.isfinite(q_f):
                            gpu_q_val = max(-1.0, min(1.0, q_f))
                    prev = by_fen.get(fen)
                    if prev is None:
                        by_fen[fen] = OracleCandidate(fen=fen, history_fens=hist, gpu_q=gpu_q_val, priority=0)
                    else:
                        by_fen[fen] = OracleCandidate(
                            fen=fen,
                            history_fens=prev.history_fens or hist,
                            gpu_q=gpu_q_val if gpu_q_val is not None else prev.gpu_q,
                            priority=0,
                        )
        else:
            with path.open("r", encoding="utf-8", errors="ignore") as fh:
                for raw in fh:
                    s = raw.strip()
                    if not s or s.startswith("#"):
                        continue
                    epd_body = s.split(";", 1)[0].strip()
                    fen = normalize_fen(epd_body)
                    if fen is None or fen in by_fen:
                        continue
                    by_fen[fen] = OracleCandidate(fen=fen, history_fens=None, gpu_q=None, priority=1)

    high = [c for c in by_fen.values() if c.priority == 0]
    low = [c for c in by_fen.values() if c.priority > 0]
    rng = random.Random(seed)
    rng.shuffle(high)
    rng.shuffle(low)
    ordered = high + low
    if max_positions > 0 and len(ordered) > max_positions:
        ordered = ordered[:max_positions]
    return ordered


def _estimate_mlh(fen: str, pv1: PvEval) -> float:
    if pv1.is_mate and pv1.mate_val != 0:
        return float(min(90, max(2, abs(pv1.mate_val) * 2)))
    board = fen.split()[0]
    non_kings = sum(1 for ch in board if ch.isalpha() and ch.lower() != "k")
    return float(min(90.0, max(8.0, 10.0 + 1.5 * non_kings)))


def parse_uci_pv_lines(lines: Sequence[str], fen: str) -> OracleSample | None:
    """Parse collected UCI `info` lines for a position into WDL and MultiPV candidate scores."""
    pv_map: dict[int, tuple[bool, PvEval]] = {}
    has_legal_best = False

    for raw in lines:
        line = raw.strip()
        if line.startswith("bestmove "):
            parts = line.split()
            has_legal_best = len(parts) >= 2 and parts[1] not in ("(none)", "0000")
            break
        if not line.startswith("info ") or " score " not in line or " pv " not in line:
            continue
        m_depth = _INFO_DEPTH_RE.search(line)
        m_score = _INFO_SCORE_RE.search(line)
        m_pv = _INFO_PV_RE.search(line)
        if not m_score or not m_pv:
            continue

        depth = int(m_depth.group(1)) if m_depth else 1
        m_mpv = _INFO_MULTIPV_RE.search(line)
        mpv = int(m_mpv.group(1)) if m_mpv else 1
        kind = m_score.group(1)
        val = int(m_score.group(2))
        is_bound = (" lowerbound" in line) or (" upperbound" in line)

        if kind == "mate":
            if val == 0:
                continue
            is_mate = True
            mate_val = val
            cp = float(10_000 - min(999, val * 10)) if val > 0 else float(-10_000 + min(999, (-val) * 10))
        else:
            is_mate = False
            mate_val = 0
            cp = float(max(-10_000, min(10_000, val)))

        m_wdl = _INFO_WDL_RE.search(line)
        if m_wdl:
            w, d, l = float(m_wdl.group(1)), float(m_wdl.group(2)), float(m_wdl.group(3))
            tot = w + d + l
            if tot > 0.0 and math.isfinite(tot):
                wdl = (w / tot, d / tot, l / tot)
            else:
                wdl = cp_to_wdl_triplet(cp)
        elif is_mate:
            wdl = (1.0, 0.0, 0.0) if mate_val > 0 else (0.0, 0.0, 1.0)
        else:
            wdl = cp_to_wdl_triplet(cp)

        cand = PvEval(
            depth=depth,
            cp=cp,
            wdl=wdl,
            move_uci=m_pv.group(1).lower(),
            is_mate=is_mate,
            mate_val=mate_val,
        )
        prev = pv_map.get(mpv)
        if prev is None:
            pv_map[mpv] = (is_bound, cand)
        else:
            prev_bound, prev_eval = prev
            if depth > prev_eval.depth or (depth == prev_eval.depth and (prev_bound and not is_bound or not is_bound)):
                pv_map[mpv] = (is_bound, cand)

    if not has_legal_best or not pv_map:
        return None
    top_key = 1 if 1 in pv_map else min(pv_map)
    pv1 = pv_map[top_key][1]
    ordered_pvs = tuple((pv_map[k][1].move_uci, pv_map[k][1].cp) for k in sorted(pv_map))
    return OracleSample(
        fen=fen,
        history_fens=None,
        gpu_q=None,
        wdl=pv1.wdl,
        best_cp=pv1.cp,
        pv_moves=ordered_pvs,
        mlh=_estimate_mlh(fen, pv1),
    )


def _query_chunk_with_engine(
    args: tuple[str, list[OracleCandidate], int, int, int],
) -> list[OracleSample]:
    sf_bin, chunk, nodes, multipv, hash_mb = args
    if not chunk:
        return []
    proc = subprocess.Popen(
        [sf_bin],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    samples: list[OracleSample] = []
    try:
        proc.stdin.write(
            f"uci\n"
            f"setoption name Threads value 1\n"
            f"setoption name Hash value {hash_mb}\n"
            f"setoption name MultiPV value {multipv}\n"
            f"setoption name UCI_ShowWDL value true\n"
            f"isready\n"
        )
        proc.stdin.flush()
        while True:
            ln = proc.stdout.readline()
            if not ln:
                raise RuntimeError(f"Stockfish oracle exited early during UCI init: {sf_bin}")
            if ln.strip() == "readyok":
                break

        for cand in chunk:
            proc.stdin.write(f"position fen {cand.fen}\ngo nodes {nodes}\n")
            proc.stdin.flush()
            lines: list[str] = []
            while True:
                ln = proc.stdout.readline()
                if not ln:
                    break
                lines.append(ln)
                if ln.startswith("bestmove "):
                    break
            parsed = parse_uci_pv_lines(lines, cand.fen)
            if parsed is not None:
                parsed.history_fens = cand.history_fens
                parsed.gpu_q = cand.gpu_q
                samples.append(parsed)
    finally:
        try:
            proc.stdin.write("quit\n")
            proc.stdin.flush()
        except OSError:
            pass
        proc.wait(timeout=5)
    return samples


def build_oracle_shards(
    samples: Sequence[OracleSample],
    *,
    out_tf_npz: Path | None = None,
    out_nnue_npz: Path | None = None,
    policy_temp_cp: float = 60.0,
    sparse_top_k: int = 32,
) -> dict[str, float]:
    """Encode Stockfish MultiPV-4 samples into bitpacked Transformer and FNNUE005 CSR .npz shards."""
    if out_tf_npz is None and out_nnue_npz is None:
        raise ValueError("at least one of out_tf_npz or out_nnue_npz must be provided")
    temp_cp = max(10.0, float(policy_temp_cp))
    planes_list: list[np.ndarray] = []
    tf_wdl_list: list[np.ndarray] = []
    pol_list: list[np.ndarray] = []
    mlh_list: list[float] = []
    weight_list: list[float] = []
    records_count = 0

    w_idx: list[int] = []
    w_offsets: list[int] = [0]
    b_idx: list[int] = []
    b_offsets: list[int] = [0]
    stm_list: list[int] = []
    cp_list: list[float] = []
    nnue_wdl_list: list[float] = []
    nnue_weight_list: list[float] = []

    for smp in samples:
        w, d, l = smp.wdl
        wdl_arr = np.asarray([w, d, l], dtype=np.float32)
        w_sum = float(wdl_arr.sum())
        if w_sum <= 1e-6 or not math.isfinite(w_sum):
            continue
        wdl_arr /= w_sum

        sf_q = float(wdl_arr[0] - wdl_arr[2])
        if smp.gpu_q is not None and math.isfinite(smp.gpu_q):
            sample_w = float(max(2.0, min(8.0, 2.0 + 6.0 * abs(float(smp.gpu_q) - sf_q))))
        else:
            sample_w = 2.0

        if out_tf_npz is not None:
            parts = smp.fen.split()
            is_black = parts[1] == "b"
            max_cp = max(cp for _, cp in smp.pv_moves)
            pol = np.zeros(POLICY_SIZE, dtype=np.float32)
            for mv_uci, cp in smp.pv_moves:
                idx = uci_to_policy_index(mv_uci, black_to_move=is_black)
                if idx is None or not (0 <= idx < POLICY_SIZE):
                    continue
                pol[idx] += math.exp(max(-40.0, min(0.0, (cp - max_cp) / temp_cp)))
            pol_sum = float(pol.sum())
            if pol_sum <= 0.0 or not math.isfinite(pol_sum):
                continue
            pol /= pol_sum

            try:
                if smp.history_fens:
                    planes_arr, _ = encode_history_fens_planes(smp.history_fens)
                else:
                    planes_arr, _ = encode_fen_planes(smp.fen)
            except ValueError:
                continue

            planes_list.append(planes_arr)
            tf_wdl_list.append(wdl_arr)
            pol_list.append(pol)

        if out_nnue_npz is not None:
            try:
                wf, bf, stm = extract_fen_features_v5(smp.fen)
            except ValueError:
                if out_tf_npz is not None and planes_list:
                    planes_list.pop()
                    tf_wdl_list.pop()
                    pol_list.pop()
                continue
            w_idx.extend(wf)
            b_idx.extend(bf)
            w_offsets.append(len(w_idx))
            b_offsets.append(len(b_idx))
            stm_list.append(stm)
            cp_clipped = float(max(-4000.0, min(4000.0, smp.best_cp)))
            cp_list.append(cp_clipped)
            nnue_sig = 1.0 / (1.0 + math.exp(-cp_clipped / 400.0))
            nnue_wdl_list.append(float(max(1e-4, min(1.0 - 1e-4, nnue_sig))))
            nnue_weight_list.append(sample_w)

        mlh_list.append(float(max(1.0, min(120.0, smp.mlh))))
        weight_list.append(sample_w)
        records_count += 1

    if records_count == 0:
        return {"records": 0.0}

    if out_tf_npz is not None and planes_list:
        out_tf_npz.parent.mkdir(parents=True, exist_ok=True)
        planes_all = np.stack(planes_list, axis=0)
        p_bits, p_tail = pack_planes_bitpacked(planes_all)
        pol_dense = np.stack(pol_list, axis=0)
        pol_idx, pol_prob = pack_sparse_policy(pol_dense, top_k=sparse_top_k)

        tf_tmp = out_tf_npz.with_name(f".{out_tf_npz.stem}.tmp.npz")
        np.savez(
            tf_tmp,
            planes_bits=p_bits,
            planes_tail=p_tail,
            wdl=np.stack(tf_wdl_list, axis=0),
            policy_idx=pol_idx,
            policy_prob=pol_prob,
            mlh=np.asarray(mlh_list, dtype=np.float32),
            weight=np.asarray(weight_list, dtype=np.float32),
        )
        os.replace(tf_tmp, out_tf_npz)

    if out_nnue_npz is not None and stm_list:
        out_nnue_npz.parent.mkdir(parents=True, exist_ok=True)
        nnue_tmp = out_nnue_npz.with_name(f".{out_nnue_npz.stem}.tmp.npz")
        np.savez(
            nnue_tmp,
            w_indices=np.asarray(w_idx, dtype=np.int16),
            w_offsets=np.asarray(w_offsets, dtype=np.int64),
            b_indices=np.asarray(b_idx, dtype=np.int16),
            b_offsets=np.asarray(b_offsets, dtype=np.int64),
            stm=np.asarray(stm_list, dtype=np.uint8),
            cp=np.asarray(cp_list, dtype=np.float32),
            wdl=np.asarray(nnue_wdl_list, dtype=np.float32),
            weight=np.asarray(nnue_weight_list, dtype=np.float32),
            feature_version=np.int32(5),
        )
        os.replace(nnue_tmp, out_nnue_npz)

    return {
        "records": float(records_count),
        "mean_weight": float(np.mean(weight_list)),
        "mean_mlh": float(np.mean(mlh_list)),
        "nnue_records": float(len(stm_list)),
    }


def generate_sf19_oracle(
    *,
    sf_bin: str,
    inputs: Sequence[Path],
    out_tf_npz: Path | None = None,
    out_nnue_npz: Path | None = None,
    workers: int = 44,
    nodes: int = 120_000,
    multipv: int = 4,
    max_positions: int = 80_000,
    policy_temp_cp: float = 60.0,
    sparse_top_k: int = 32,
    hash_mb: int = 32,
    seed: int = 2026,
) -> dict[str, float]:
    if out_tf_npz is None and out_nnue_npz is None:
        raise ValueError("at least one of out_tf_npz or out_nnue_npz must be provided")
    candidates = collect_candidates(inputs, max_positions=max_positions, seed=seed)
    if not candidates:
        raise ValueError("no valid positions found across oracle inputs")

    n_workers = max(1, min(workers, len(candidates)))
    chunk_size = math.ceil(len(candidates) / n_workers)
    chunks = [candidates[i : i + chunk_size] for i in range(0, len(candidates), chunk_size)]
    t0 = time.monotonic()

    all_samples: list[OracleSample] = []
    if len(chunks) == 1:
        all_samples.extend(_query_chunk_with_engine((sf_bin, chunks[0], nodes, multipv, hash_mb)))
    else:
        tasks = [(sf_bin, c, nodes, multipv, hash_mb) for c in chunks]
        done = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            for chunk_out in pool.map(_query_chunk_with_engine, tasks):
                all_samples.extend(chunk_out)
                done += len(chunk_out)
                elapsed = max(1e-3, time.monotonic() - t0)
                print(
                    f"[sf19_oracle] {len(all_samples):,}/{len(candidates):,} "
                    f"({100.0 * len(all_samples) / len(candidates):.1f}%) {done / elapsed:,.1f} pos/s",
                    flush=True,
                )

    elapsed = max(1e-3, time.monotonic() - t0)
    stats = build_oracle_shards(
        all_samples,
        out_tf_npz=out_tf_npz,
        out_nnue_npz=out_nnue_npz,
        policy_temp_cp=policy_temp_cp,
        sparse_top_k=sparse_top_k,
    )
    stats["pos_per_s"] = len(all_samples) / elapsed
    stats["elapsed_s"] = elapsed
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="44-core SF19 MultiPV-4 UCI oracle shard generator")
    ap.add_argument("--sf-bin", default="/content/bench/sf19")
    ap.add_argument("--inputs", type=Path, nargs="+", required=True)
    ap.add_argument("--out-tf-npz", type=Path, default=None)
    ap.add_argument("--out-nnue-npz", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=44)
    ap.add_argument("--nodes", type=int, default=120_000)
    ap.add_argument("--multipv", type=int, default=4)
    ap.add_argument("--max-positions", type=int, default=80_000)
    ap.add_argument("--policy-temp-cp", type=float, default=60.0)
    ap.add_argument("--sparse-top-k", type=int, default=32)
    ap.add_argument("--hash-mb", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)
    if args.out_tf_npz is None and args.out_nnue_npz is None:
        ap.error("at least one of --out-tf-npz or --out-nnue-npz must be provided")
    st = generate_sf19_oracle(
        sf_bin=args.sf_bin,
        inputs=args.inputs,
        out_tf_npz=args.out_tf_npz,
        out_nnue_npz=args.out_nnue_npz,
        workers=args.workers,
        nodes=args.nodes,
        multipv=args.multipv,
        max_positions=args.max_positions,
        policy_temp_cp=args.policy_temp_cp,
        sparse_top_k=args.sparse_top_k,
        hash_mb=args.hash_mb,
        seed=args.seed,
    )
    print(f"sf19_oracle summary: {st}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

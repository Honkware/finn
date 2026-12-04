#!/usr/bin/env python3
"""Convert Finn native FINN_SELFPLAY_LOG JSONL records into soft-policy RL training shards."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from train.co_train import encode_fen_planes, encode_history_fens_planes, uci_to_policy_index
from train.data_ingest import cp_to_wdl_triplet, pack_planes_bitpacked, pack_sparse_policy
from train.models.looped_smolgen import POLICY_SIZE


def convert_selfplay_jsonl_to_npz(
    jsonl_paths: Sequence[Path],
    output_npz: Path,
    *,
    min_visits: int = 16,
    policy_temp: float = 1.0,
    ab_blend: float = 0.35,
    sample_weight: float = 1.5,
    sparse_top_k: int = 0,
    bitpack: bool = False,
    disagree_boost: float = 1.5,
) -> dict[str, float]:
    """Build soft-policy (planes/bitpacked, wdl, policy, mlh, weight) shard from Finn search records."""
    planes_list: list[np.ndarray] = []
    wdl_list: list[np.ndarray] = []
    pol_list: list[np.ndarray] = []
    mlh_list: list[float] = []
    weights_list: list[float] = []

    inv_temp = 1.0 / max(policy_temp, 0.05)

    for src in jsonl_paths:
        if not src.exists():
            continue
        with src.open("r", encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                fen = str(rec.get("fen", "")).strip()
                parts = fen.split()
                if len(parts) < 2:
                    continue
                is_black = parts[1] == "b"
                visits_raw = rec.get("visits", [])
                if not visits_raw:
                    continue

                total_v = sum(int(v) for _, v in visits_raw if int(v) > 0)
                if total_v < min_visits:
                    continue

                pol = np.zeros(POLICY_SIZE, dtype=np.float32)
                for uci, cnt in visits_raw:
                    c = int(cnt)
                    if c <= 0:
                        continue
                    idx = uci_to_policy_index(str(uci), black_to_move=is_black)
                    if idx is not None and 0 <= idx < POLICY_SIZE:
                        pol[idx] += float(c) ** inv_temp
                pol_sum = float(pol.sum())
                if pol_sum <= 0.0:
                    continue
                pol /= pol_sum

                wdl_raw = rec.get("wdl")
                if isinstance(wdl_raw, list) and len(wdl_raw) == 3:
                    search_wdl = np.asarray(wdl_raw, dtype=np.float32)
                    s_sum = float(search_wdl.sum())
                    search_wdl = (
                        search_wdl / s_sum
                        if s_sum > 1e-6
                        else np.array([0.0, 1.0, 0.0], dtype=np.float32)
                    )
                else:
                    q_val = float(np.clip(rec.get("q", 0.0), -1.0, 1.0))
                    search_wdl = np.array(
                        [(1.0 + q_val) * 0.5, 0.0, (1.0 - q_val) * 0.5], dtype=np.float32
                    )

                sample_w = float(sample_weight)
                ab_cp = rec.get("ab_cp")
                if ab_cp is not None and (ab_blend > 0.0 or disagree_boost > 0.0):
                    ab_wdl = np.asarray(cp_to_wdl_triplet(float(ab_cp)), dtype=np.float32)
                    target_wdl = (
                        (1.0 - ab_blend) * search_wdl + ab_blend * ab_wdl
                        if ab_blend > 0.0
                        else search_wdl
                    )
                    if disagree_boost > 0.0:
                        disagree = abs(
                            float(search_wdl[0] - search_wdl[2]) - float(ab_wdl[0] - ab_wdl[2])
                        )
                        sample_w *= min(2.5, 1.0 + float(disagree_boost) * disagree)
                else:
                    target_wdl = search_wdl
                target_wdl = target_wdl / max(float(target_wdl.sum()), 1e-6)

                mlh_val = float(np.clip(rec.get("mlh", 30.0), 1.0, 120.0))
                hist_fens = rec.get("history_fens")
                if isinstance(hist_fens, list) and hist_fens:
                    planes_arr, _ = encode_history_fens_planes([str(h) for h in hist_fens])
                else:
                    planes_arr, _ = encode_fen_planes(fen)
                planes_list.append(planes_arr)
                wdl_list.append(target_wdl.astype(np.float32))
                pol_list.append(pol)
                mlh_list.append(mlh_val)
                weights_list.append(sample_w)

    if not planes_list:
        return {"records": 0.0}

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    planes_all = np.stack(planes_list, axis=0)
    pol_dense = np.stack(pol_list, axis=0)
    payload: dict[str, np.ndarray] = {
        "wdl": np.stack(wdl_list, axis=0),
        "mlh": np.asarray(mlh_list, dtype=np.float32),
        "weight": np.asarray(weights_list, dtype=np.float32),
    }
    if bitpack:
        p_bits, p_tail = pack_planes_bitpacked(planes_all)
        payload["planes_bits"] = p_bits
        payload["planes_tail"] = p_tail
    else:
        payload["planes"] = planes_all
    if sparse_top_k > 0:
        pol_idx, pol_prob = pack_sparse_policy(pol_dense, top_k=sparse_top_k)
        payload["policy_idx"] = pol_idx
        payload["policy_prob"] = pol_prob
    else:
        payload["policy"] = pol_dense
    np.savez(output_npz, **payload)
    return {
        "records": float(len(planes_list)),
        "mean_mlh": float(np.mean(mlh_list)),
        "mean_weight": float(np.mean(weights_list)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert Finn FINN_SELFPLAY_LOG JSONL into RL .npz shards."
    )
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-visits", type=int, default=16)
    parser.add_argument("--policy-temp", type=float, default=1.0)
    parser.add_argument("--ab-blend", type=float, default=0.35)
    parser.add_argument("--weight", type=float, default=1.5)
    parser.add_argument("--disagree-boost", type=float, default=1.5)
    parser.add_argument("--sparse-top-k", type=int, default=32)
    parser.add_argument("--bitpack", action="store_true")
    args = parser.parse_args(argv)
    stats = convert_selfplay_jsonl_to_npz(
        args.input,
        args.output,
        min_visits=args.min_visits,
        policy_temp=args.policy_temp,
        ab_blend=args.ab_blend,
        sample_weight=args.weight,
        sparse_top_k=args.sparse_top_k,
        bitpack=args.bitpack,
        disagree_boost=args.disagree_boost,
    )
    print(f"selfplay_gen summary: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

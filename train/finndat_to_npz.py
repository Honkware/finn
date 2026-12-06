#!/usr/bin/env python3
"""Zero-parse converter from native Rust `finn-datagen` FNSP0001 binary shards
to packed FNNUE005 CSR `.npz` shards ready for `train/train_nnue.py --arch v5`.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

MAGIC = b"FNSP0001"
HDR_FMT = "<BBBBhhH"
HDR_SIZE = struct.calcsize(HDR_FMT)


def convert_finndat_to_npz(
    inputs: list[Path],
    output_npz: Path,
    *,
    wdl_blend: float = 0.70,
    wdl_scale: float = 400.0,
) -> int:
    stms: list[int] = []
    wdls: list[float] = []
    cps: list[float] = []
    weights: list[float] = []
    w_offsets: list[int] = [0]
    b_offsets: list[int] = [0]
    w_chunks: list[np.ndarray] = []
    b_chunks: list[np.ndarray] = []
    w_cursor = 0
    b_cursor = 0

    for path in inputs:
        raw = path.read_bytes()
        if len(raw) < 8 or raw[:8] != MAGIC:
            raise ValueError(f"{path}: invalid FNSP0001 magic")
        mv = memoryview(raw)
        pos = 8
        end = len(raw)
        while pos + HDR_SIZE <= end:
            stm, w_len, b_len, _flags, score_cp, res_q, weight_q = struct.unpack_from(
                HDR_FMT, mv, pos
            )
            pos += HDR_SIZE
            need = 2 * (w_len + b_len)
            if pos + need > end:
                break
            wf = np.frombuffer(mv[pos : pos + 2 * w_len], dtype=np.uint16).astype(np.int16)
            pos += 2 * w_len
            bf = np.frombuffer(mv[pos : pos + 2 * b_len], dtype=np.uint16).astype(np.int16)
            pos += 2 * b_len

            cp_f = float(score_cp)
            cp_wdl = 1.0 / (1.0 + float(np.exp(-np.clip(cp_f, -4000.0, 4000.0) / wdl_scale)))
            res_wdl = 1.0 if res_q > 0 else (0.0 if res_q < 0 else 0.5)
            blended = wdl_blend * cp_wdl + (1.0 - wdl_blend) * res_wdl

            stms.append(stm)
            cps.append(cp_f)
            wdls.append(blended)
            weights.append(float(weight_q) / 1000.0)
            w_chunks.append(wf)
            b_chunks.append(bf)
            w_cursor += w_len
            b_cursor += b_len
            w_offsets.append(w_cursor)
            b_offsets.append(b_cursor)

    n = len(stms)
    if n == 0:
        raise ValueError("no records decoded from input shards")

    w_indices = np.concatenate(w_chunks) if w_chunks else np.empty(0, dtype=np.int16)
    b_indices = np.concatenate(b_chunks) if b_chunks else np.empty(0, dtype=np.int16)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_npz,
        feature_version=np.int32(5),
        stm=np.asarray(stms, dtype=np.uint8),
        cp=np.asarray(cps, dtype=np.float32),
        wdl=np.asarray(wdls, dtype=np.float32),
        weight=np.asarray(weights, dtype=np.float32),
        w_offsets=np.asarray(w_offsets, dtype=np.int64),
        b_offsets=np.asarray(b_offsets, dtype=np.int64),
        w_indices=w_indices,
        b_indices=b_indices,
    )
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert FNSP0001 .finndat shards to FNNUE005 CSR .npz")
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--wdl-blend", type=float, default=0.70, help="Weight on search WDL vs game outcome")
    ap.add_argument("--wdl-scale", type=float, default=400.0)
    args = ap.parse_args()
    n = convert_finndat_to_npz(
        args.inputs, args.output, wdl_blend=args.wdl_blend, wdl_scale=args.wdl_scale
    )
    print(f"Converted {n:,} FNSP0001 positions -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

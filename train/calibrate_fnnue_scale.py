#!/usr/bin/env python3
"""Zero-cost linear eval rescaler for FNNUE005 binary weight files."""

from __future__ import annotations

import argparse
import math
import struct
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from train.permute_fnnue_v5 import (
    _DEFAULT_VERIFY_FENS,
    _eval_v5_exact_cp,
    load_fnnue_v5,
    save_fnnue_v5,
)
from train.train_nnue import L2_SIZE_V5, L3_SIZE_V5, OUTPUT_BUCKETS

_I8_MIN = -127
_I8_MAX = 127
_I32_MIN = -2_147_483_648
_I32_MAX = 2_147_483_647


def _rescale_bucket_tail(tail: bytes, scale: float) -> tuple[bytes, int]:
    """Scale skip bias (fc0_b[15]), fc2_w, and fc2_b inside one packed bucket tail."""
    fc0_b_len = L2_SIZE_V5 * 4
    fc1_w_len = L3_SIZE_V5 * 32
    fc1_b_len = L3_SIZE_V5 * 4
    fc2_w_off = fc0_b_len + fc1_w_len + fc1_b_len
    fc2_b_off = fc2_w_off + L3_SIZE_V5
    expected_len = fc2_b_off + 4
    if len(tail) != expected_len:
        raise ValueError(f"unexpected FNNUE005 bucket tail size {len(tail)} != {expected_len}")

    buf = bytearray(tail)

    # Channel 15 of fc0 feeds directly into the output sum (total = fc2 + skip).
    skip_bias_off = (L2_SIZE_V5 - 1) * 4
    skip_b = struct.unpack_from("<i", buf, skip_bias_off)[0]
    skip_b_scaled = int(np.clip(np.rint(float(skip_b) * scale), _I32_MIN, _I32_MAX))
    struct.pack_into("<i", buf, skip_bias_off, skip_b_scaled)

    fc2_w = np.frombuffer(tail, dtype="<i1", count=L3_SIZE_V5, offset=fc2_w_off).astype(np.float64)
    fc2_w_raw = np.rint(fc2_w * scale)
    fc2_saturated = int(((fc2_w_raw < _I8_MIN) | (fc2_w_raw > _I8_MAX)).sum())
    fc2_w_new = np.clip(fc2_w_raw, _I8_MIN, _I8_MAX).astype("<i1")
    buf[fc2_w_off:fc2_b_off] = fc2_w_new.tobytes(order="C")

    fc2_b = struct.unpack_from("<i", buf, fc2_b_off)[0]
    fc2_b_scaled = int(np.clip(np.rint(float(fc2_b) * scale), _I32_MIN, _I32_MAX))
    struct.pack_into("<i", buf, fc2_b_off, fc2_b_scaled)

    return bytes(buf), fc2_saturated


def rescale_fnnue_v5(
    input_path: Path | str,
    output_path: Path | str,
    scale: float,
    *,
    verify_fens: Sequence[str] = _DEFAULT_VERIFY_FENS,
) -> dict[str, object]:
    """Linearly rescale FNNUE005/FNNUE006 output weights (fc2, fc0 skip channel, and PSQT) and rewrite CRC32."""
    scale_f = float(scale)
    if not math.isfinite(scale_f) or scale_f <= 0.0:
        raise ValueError(f"scale must be a finite positive float, got {scale!r}")

    in_path = Path(input_path)
    out_path = Path(output_path)
    state = load_fnnue_v5(in_path)

    fc0_weights = np.array(state["fc0_weights"], copy=True)
    skip_w_raw = np.rint(fc0_weights[:, :, L2_SIZE_V5 - 1].astype(np.float64) * scale_f)
    skip_saturated = int(((skip_w_raw < _I8_MIN) | (skip_w_raw > _I8_MAX)).sum())
    fc0_weights[:, :, L2_SIZE_V5 - 1] = np.clip(skip_w_raw, _I8_MIN, _I8_MAX).astype("<i1")

    orig_tails: list[bytes] = list(state["bucket_tails"])  # type: ignore[arg-type]
    new_tails: list[bytes] = []
    fc2_saturated = 0
    for b in range(OUTPUT_BUCKETS):
        new_tail, sat = _rescale_bucket_tail(orig_tails[b], scale_f)
        new_tails.append(new_tail)
        fc2_saturated += sat

    total_saturated = fc2_saturated + skip_saturated
    if total_saturated > 0:
        warnings.warn(
            f"rescale_fnnue_v5(scale={scale_f:.4f}): {total_saturated} int8 weight(s) saturated "
            f"[-127, 127] (fc2={fc2_saturated}, skip={skip_saturated})",
            RuntimeWarning,
            stacklevel=2,
        )

    psqt_orig = state.get("psqt_weights")
    psqt_new: np.ndarray | None = None
    if isinstance(psqt_orig, np.ndarray):
        psqt_raw = np.rint(psqt_orig.astype(np.float64) * scale_f)
        psqt_new = np.clip(psqt_raw, _I32_MIN, _I32_MAX).astype("<i4")

    new_state: dict[str, object] = {
        "magic": state["magic"],
        "num_feats": state["num_feats"],
        "king_buckets": state["king_buckets"],
        "l1": state["l1"],
        "ft_biases": state["ft_biases"],
        "ft_weights": state["ft_weights"],
        "psqt_weights": psqt_new,
        "fc0_weights": fc0_weights,
        "bucket_tails": new_tails,
    }
    save_fnnue_v5(out_path, new_state)
    reloaded = load_fnnue_v5(out_path)

    probe_before: list[int] = []
    probe_after: list[int] = []
    ratios: list[float] = []
    max_abs_err_cp = 0
    for fen in verify_fens:
        cp_before = _eval_v5_exact_cp(state, fen)
        cp_after = _eval_v5_exact_cp(reloaded, fen)
        probe_before.append(cp_before)
        probe_after.append(cp_after)
        expected = int(round(scale_f * cp_before))
        err = abs(cp_after - expected)
        if err > max_abs_err_cp:
            max_abs_err_cp = err
        if abs(cp_before) >= 10:
            ratios.append(float(cp_after) / float(cp_before))

    mean_ratio = float(np.mean(ratios)) if ratios else scale_f
    return {
        "l1": int(state["l1"]),  # type: ignore[arg-type]
        "scale": scale_f,
        "fc2_saturated": fc2_saturated,
        "skip_saturated": skip_saturated,
        "saturated_weights": total_saturated,
        "probe_before": probe_before,
        "probe_after": probe_after,
        "mean_ratio": mean_ratio,
        "max_abs_err_cp": max_abs_err_cp,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Linearly rescale FNNUE005 eval output (fc2 + skip channel) and recompute CRC32."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input FNNUE005 .fnnue path")
    parser.add_argument("--output", type=Path, required=True, help="Output rescaled .fnnue path")
    parser.add_argument(
        "--scale",
        type=float,
        required=True,
        help="Positive linear multiplier applied to output weights and biases (e.g. 0.72)",
    )
    args = parser.parse_args(argv)
    stats = rescale_fnnue_v5(args.input, args.output, args.scale)
    print(
        f"CALIBRATE_V5_OK l1={stats['l1']} scale={stats['scale']:.4f} "
        f"saturated={stats['saturated_weights']} (fc2={stats['fc2_saturated']}, "
        f"skip={stats['skip_saturated']}) mean_ratio={stats['mean_ratio']:.4f} "
        f"max_abs_err_cp={stats['max_abs_err_cp']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

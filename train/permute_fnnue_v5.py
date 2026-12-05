#!/usr/bin/env python3
"""Lossless FNNUE005 feature-transformer neuron permutation for sparse SIMD skipping."""

from __future__ import annotations

import argparse
import json
import struct
import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from train.train_nnue import (
    EVAL_SCALE,
    HEADER_LEN,
    KING_BUCKETS_V5,
    L1_MAX,
    L2_SIZE_V5,
    L3_SIZE_V5,
    MAGIC_V5,
    NUM_FEATURES_V5,
    OUTPUT_BUCKETS,
    QA,
    Q_ACT_V5,
    Q_L_V5,
    extract_fen_features_v5,
)

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)


def _bit_popcount_rows(bits_u64: np.ndarray) -> np.ndarray:
    """Count set bits along axis=-1 for a packed uint64 array using a 16-bit LUT."""
    u16_view = bits_u64.view(np.uint16)
    return _POPCOUNT_LUT[u16_view].sum(axis=-1, dtype=np.int64)


def load_fnnue_v5(path: Path) -> dict[str, object]:
    """Load and CRC-verify an FNNUE005 binary weight file."""
    raw = path.read_bytes()
    if len(raw) < HEADER_LEN + 4:
        raise ValueError(f"{path}: file too short ({len(raw)} bytes)")
    magic, num_feats, l1, qa, qb, scale, buckets = struct.unpack("<8sIIHHHH", raw[:HEADER_LEN])
    if magic != MAGIC_V5:
        raise ValueError(f"{path}: expected {MAGIC_V5!r}, got {magic!r}")
    if (
        num_feats != NUM_FEATURES_V5
        or l1 < 64
        or l1 > L1_MAX
        or l1 % 64 != 0
        or qa != QA
        or qb != Q_L_V5
        or scale != EVAL_SCALE
        or buckets != OUTPUT_BUCKETS
    ):
        raise ValueError(
            f"{path}: incompatible FNNUE005 parameters "
            f"(feats={num_feats}, l1={l1}, qa={qa}, qb={qb}, scale={scale}, buckets={buckets})"
        )

    per_bucket = (
        l1 * L2_SIZE_V5
        + L2_SIZE_V5 * 4
        + L3_SIZE_V5 * 32
        + L3_SIZE_V5 * 4
        + L3_SIZE_V5
        + 4
    )
    expected_len = HEADER_LEN + l1 * 2 + NUM_FEATURES_V5 * l1 * 2 + OUTPUT_BUCKETS * per_bucket + 4
    if len(raw) != expected_len:
        raise ValueError(f"{path}: invalid file size {len(raw)} != {expected_len}")

    stored_crc = struct.unpack("<I", raw[-4:])[0]
    actual_crc = zlib.crc32(raw[:-4]) & 0xFFFF_FFFF
    if stored_crc != actual_crc:
        raise ValueError(f"{path}: CRC32 mismatch {stored_crc:#010x} != {actual_crc:#010x}")

    off = HEADER_LEN
    ft_biases = np.frombuffer(raw, dtype="<i2", count=l1, offset=off).copy()
    off += l1 * 2
    ft_weights = (
        np.frombuffer(raw, dtype="<i2", count=NUM_FEATURES_V5 * l1, offset=off)
        .reshape(NUM_FEATURES_V5, l1)
        .copy()
    )
    off += NUM_FEATURES_V5 * l1 * 2

    fc0_list = []
    bucket_tails: list[bytes] = []
    tail_len = L2_SIZE_V5 * 4 + L3_SIZE_V5 * 32 + L3_SIZE_V5 * 4 + L3_SIZE_V5 + 4
    fc0_bytes = l1 * L2_SIZE_V5
    for _ in range(OUTPUT_BUCKETS):
        fc0_b = (
            np.frombuffer(raw, dtype="<i1", count=fc0_bytes, offset=off)
            .reshape(l1 // 4, L2_SIZE_V5, 4)
            .transpose(0, 2, 1)
            .reshape(l1, L2_SIZE_V5)
            .copy()
        )
        fc0_list.append(fc0_b)
        off += fc0_bytes
        bucket_tails.append(raw[off : off + tail_len])
        off += tail_len

    return {
        "l1": l1,
        "ft_biases": ft_biases,
        "ft_weights": ft_weights,
        "fc0_weights": np.stack(fc0_list, axis=0),
        "bucket_tails": bucket_tails,
    }


def save_fnnue_v5(path: Path, state: dict[str, object]) -> None:
    """Serialize FNNUE005 arrays in NNZ-SIMD order with IEEE CRC32."""
    l1 = int(state["l1"])  # type: ignore[arg-type]
    ft_biases: np.ndarray = state["ft_biases"]  # type: ignore[assignment]
    ft_weights: np.ndarray = state["ft_weights"]  # type: ignore[assignment]
    fc0_weights: np.ndarray = state["fc0_weights"]  # type: ignore[assignment]
    bucket_tails: list[bytes] = state["bucket_tails"]  # type: ignore[assignment]

    header = struct.pack(
        "<8sIIHHHH", MAGIC_V5, NUM_FEATURES_V5, l1, QA, Q_L_V5, EVAL_SCALE, OUTPUT_BUCKETS
    )
    fc0_simd = fc0_weights.reshape(OUTPUT_BUCKETS, l1 // 4, 4, L2_SIZE_V5).transpose(0, 1, 3, 2)
    parts: list[bytes] = [
        header,
        ft_biases.astype("<i2", copy=False).tobytes(order="C"),
        ft_weights.astype("<i2", copy=False).tobytes(order="C"),
    ]
    for b in range(OUTPUT_BUCKETS):
        parts.append(fc0_simd[b].astype("<i1", copy=False).tobytes(order="C"))
        parts.append(bucket_tails[b])

    body = b"".join(parts)
    crc = zlib.crc32(body) & 0xFFFF_FFFF
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".fnnue.tmp")
    tmp.write_bytes(body + struct.pack("<I", crc))
    tmp.replace(path)


def _eval_v5_exact_cp(state: dict[str, object], fen: str) -> int:
    l1 = int(state["l1"])  # type: ignore[arg-type]
    half = l1 // 2
    ft_biases: np.ndarray = state["ft_biases"]  # type: ignore[assignment]
    ft_weights: np.ndarray = state["ft_weights"]  # type: ignore[assignment]
    fc0_weights: np.ndarray = state["fc0_weights"]  # type: ignore[assignment]
    bucket_tails: list[bytes] = state["bucket_tails"]  # type: ignore[assignment]

    wf, bf, stm = extract_fen_features_v5(fen)
    sf, nf = (wf, bf) if stm == 0 else (bf, wf)
    ps_limit = KING_BUCKETS_V5 * 768
    piece_count = sum(1 for x in wf if x < ps_limit)
    bucket = min(OUTPUT_BUCKETS - 1, max(0, (piece_count - 2) // 4))

    acc_s = ft_biases.astype(np.int32) + ft_weights[sf].sum(axis=0, dtype=np.int32)
    acc_n = ft_biases.astype(np.int32) + ft_weights[nf].sum(axis=0, dtype=np.int32)
    s0 = np.clip(acc_s[:half], 0, QA)
    s1 = np.clip(acc_s[half:], 0, QA)
    n0 = np.clip(acc_n[:half], 0, QA)
    n1 = np.clip(acc_n[half:], 0, QA)
    ft_out = np.concatenate(((s0 * s1 + 256) >> 9, (n0 * n1 + 256) >> 9)).astype(np.int32)

    tail = bucket_tails[bucket]
    off = 0
    fc0_b = np.frombuffer(tail, dtype="<i4", count=L2_SIZE_V5, offset=off).astype(np.int64)
    off += L2_SIZE_V5 * 4
    fc1_w = (
        np.frombuffer(tail, dtype="<i1", count=L3_SIZE_V5 * 32, offset=off)
        .reshape(L3_SIZE_V5, 32)
        .astype(np.int32)
    )
    off += L3_SIZE_V5 * 32
    fc1_b = np.frombuffer(tail, dtype="<i4", count=L3_SIZE_V5, offset=off).astype(np.int32)
    off += L3_SIZE_V5 * 4
    fc2_w = np.frombuffer(tail, dtype="<i1", count=L3_SIZE_V5, offset=off).astype(np.int32)
    off += L3_SIZE_V5
    fc2_b = int(struct.unpack("<i", tail[off : off + 4])[0])

    acc0 = fc0_b.copy()
    for c in range(l1 // 4):
        seg = ft_out[c * 4 : (c + 1) * 4]
        if int(seg[0] | seg[1] | seg[2] | seg[3]) == 0:
            continue
        acc0 += (seg[:, None] * fc0_weights[bucket, c * 4 : (c + 1) * 4, :].astype(np.int64)).sum(axis=0)

    skip = int(acc0[15])
    h1 = np.zeros(32, dtype=np.int32)
    t = np.clip((acc0[:15].astype(np.int32) + 32) >> 6, 0, Q_ACT_V5)
    h1[:15] = t
    h1[15:30] = (t * t + Q_ACT_V5 // 2) // Q_ACT_V5
    acc1 = fc1_b + (fc1_w @ h1)
    h2 = np.clip((acc1 + 32) >> 6, 0, Q_ACT_V5)
    fc2 = fc2_b + int((fc2_w * h2).sum())

    total = fc2 + skip
    denom = Q_ACT_V5 * Q_L_V5
    scaled = total * EVAL_SCALE
    half_d = denom // 2
    if scaled >= 0:
        return int((scaled + half_d) // denom)
    return int(-((-scaled + half_d) // denom))


def _load_fens(paths: Sequence[Path], max_positions: int, seed: int) -> list[str]:
    seen: set[str] = set()
    fens: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        if p.suffix.lower() == ".jsonl":
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                        fen = str(obj.get("fen", "")).strip()
                    except json.JSONDecodeError:
                        continue
                    if fen and fen not in seen:
                        seen.add(fen)
                        fens.append(fen)
        else:
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    ln = ln.strip()
                    if not ln or ln.startswith("#"):
                        continue
                    fen = ln.split(";")[0].strip()
                    parts = fen.split()
                    if len(parts) >= 4:
                        norm = " ".join(parts[:6]) if len(parts) >= 6 else f"{' '.join(parts[:4])} 0 1"
                        if norm not in seen:
                            seen.add(norm)
                            fens.append(norm)
                    if len(fens) >= max_positions * 3:
                        break
    if not fens:
        fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r1bqk2r/pp2bppp/2n1pn2/3p4/3P1B2/2NBPN2/PP3PPP/R2QK2R w KQkq - 0 8",
            "2r2rk1/1p1qbppp/p2pbn2/4p3/4P3/1NN1BP2/PPPQ2PP/2KR3R w - - 0 13",
        ]
    if len(fens) > max_positions:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(fens), size=max_positions, replace=False)
        fens = [fens[int(i)] for i in idx]
    return fens


def _compute_active_matrix(state: dict[str, object], fens: Sequence[str]) -> np.ndarray:
    l1 = int(state["l1"])  # type: ignore[arg-type]
    half = l1 // 2
    ft_biases: np.ndarray = state["ft_biases"].astype(np.int32)  # type: ignore[union-attr]
    ft_weights: np.ndarray = state["ft_weights"].astype(np.int32)  # type: ignore[union-attr]

    n = len(fens)
    active = np.empty((2 * n, half), dtype=np.uint8)
    for idx, fen in enumerate(fens):
        wf, bf, _ = extract_fen_features_v5(fen)
        acc_w = ft_biases + ft_weights[wf].sum(axis=0, dtype=np.int32)
        acc_b = ft_biases + ft_weights[bf].sum(axis=0, dtype=np.int32)
        w0 = np.clip(acc_w[:half], 0, QA)
        w1 = np.clip(acc_w[half:], 0, QA)
        b0 = np.clip(acc_b[:half], 0, QA)
        b1 = np.clip(acc_b[half:], 0, QA)
        active[2 * idx] = (((w0 * w1 + 256) >> 9) > 0).astype(np.uint8)
        active[2 * idx + 1] = (((b0 * b1 + 256) >> 9) > 0).astype(np.uint8)
    return active


def _zero_chunk_rate(active: np.ndarray, order: np.ndarray) -> float:
    half = len(order)
    reordered = active[:, order].reshape(active.shape[0], half // 4, 4)
    chunk_nz = reordered.any(axis=2)
    return float(1.0 - chunk_nz.mean())


def _pack_columns_u64(active: np.ndarray) -> tuple[np.ndarray, int]:
    """Pack binary activation columns into (half, ceil(M/64)) uint64 bitsets."""
    n_rows, half = active.shape
    pad = (-n_rows) % 64
    if pad:
        active = np.pad(active, ((0, pad), (0, 0)), mode="constant", constant_values=0)
    n_words = active.shape[0] // 64
    bits = np.packbits(active.T.reshape(half, n_words, 64), axis=2, bitorder="little").view(np.uint64)
    return bits.reshape(half, n_words), n_rows


def _greedy_chunk_order(col_bits: np.ndarray, col_counts: np.ndarray, *, seed_mode: str) -> np.ndarray:
    half = col_bits.shape[0]
    n_chunks = half // 4
    unused = np.ones(half, dtype=bool)
    order: list[int] = []
    for _ in range(n_chunks):
        avail = np.flatnonzero(unused)
        if seed_mode == "rarest":
            seed_idx = int(avail[int(np.argmin(col_counts[avail]))])
        elif seed_mode == "freq":
            seed_idx = int(avail[int(np.argmax(col_counts[avail]))])
        else:
            raise ValueError(seed_mode)
        unused[seed_idx] = False
        order.append(seed_idx)
        union_bits = col_bits[seed_idx].copy()
        for _ in range(3):
            avail = np.flatnonzero(unused)
            cand_unions = col_bits[avail] | union_bits[None, :]
            costs = _bit_popcount_rows(cand_unions)
            min_cost = int(costs.min())
            ties = avail[costs == min_cost]
            best_col = int(ties[int(np.argmin(col_counts[ties]))])
            unused[best_col] = False
            order.append(best_col)
            union_bits |= col_bits[best_col]
    return np.asarray(order, dtype=np.int64)


def _refine_swap(
    col_bits: np.ndarray,
    n_rows: int,
    order: np.ndarray,
    *,
    max_rounds: int = 4,
) -> np.ndarray:
    chunks = order.reshape(-1, 4).copy()
    n_chunks = len(chunks)

    def chunk_cost(c_ids: np.ndarray) -> int:
        u = col_bits[c_ids[0]] | col_bits[c_ids[1]] | col_bits[c_ids[2]] | col_bits[c_ids[3]]
        return int(_bit_popcount_rows(u[None, :])[0])

    costs = np.array([chunk_cost(chunks[g]) for g in range(n_chunks)], dtype=np.int64)
    for _ in range(max_rounds):
        improved = False
        # Focus swaps between active-tail and mid-activity chunks where gains exist.
        ranked = np.argsort(-costs)
        for idx_a in ranked:
            if costs[idx_a] == 0 or costs[idx_a] >= n_rows:
                continue
            for idx_b in range(n_chunks):
                if idx_b <= idx_a:
                    continue
                cur_pair = int(costs[idx_a] + costs[idx_b])
                best_gain = 0
                best_pair: tuple[int, int, int, int] | None = None
                for p in range(4):
                    rem_a = np.delete(chunks[idx_a], p)
                    u_a = col_bits[rem_a[0]] | col_bits[rem_a[1]] | col_bits[rem_a[2]]
                    col_p = chunks[idx_a, p]
                    for q in range(4):
                        col_q = chunks[idx_b, q]
                        rem_b = np.delete(chunks[idx_b], q)
                        u_b = col_bits[rem_b[0]] | col_bits[rem_b[1]] | col_bits[rem_b[2]]
                        c_a_new = int(_bit_popcount_rows((u_a | col_bits[col_q])[None, :])[0])
                        c_b_new = int(_bit_popcount_rows((u_b | col_bits[col_p])[None, :])[0])
                        gain = cur_pair - (c_a_new + c_b_new)
                        if gain > best_gain:
                            best_gain = gain
                            best_pair = (p, q, c_a_new, c_b_new)
                if best_pair is not None:
                    p, q, ca_n, cb_n = best_pair
                    chunks[idx_a, p], chunks[idx_b, q] = chunks[idx_b, q], chunks[idx_a, p]
                    costs[idx_a] = ca_n
                    costs[idx_b] = cb_n
                    improved = True
        if not improved:
            break
    return chunks.reshape(-1)


def permute_fnnue_v5_file(
    input_path: Path,
    output_path: Path,
    *,
    position_paths: Sequence[Path] = (),
    max_positions: int = 8192,
    verify_fens: int = 64,
    seed: int = 42,
) -> dict[str, float | int]:
    """Losslessly permute FNNUE005 FT neuron pairs to maximize all-zero 4-byte SIMD chunks."""
    state = load_fnnue_v5(input_path)
    l1 = int(state["l1"])  # type: ignore[arg-type]
    half = l1 // 2

    fens = _load_fens(position_paths, max_positions=max_positions, seed=seed)
    active = _compute_active_matrix(state, fens)
    identity = np.arange(half, dtype=np.int64)
    rate_before = _zero_chunk_rate(active, identity)

    col_bits, n_rows = _pack_columns_u64(active)
    col_counts = _bit_popcount_rows(col_bits)

    cand_orders = [identity]
    for mode in ("rarest", "freq"):
        greedy = _greedy_chunk_order(col_bits, col_counts, seed_mode=mode)
        refined = _refine_swap(col_bits, n_rows, greedy, max_rounds=4)
        cand_orders.extend((greedy, refined))

    best_order = max(cand_orders, key=lambda ord_arr: _zero_chunk_rate(active, ord_arr))
    rate_after = _zero_chunk_rate(active, best_order)

    full_perm = np.concatenate((best_order, best_order + half))
    new_state: dict[str, object] = {
        "l1": l1,
        "ft_biases": state["ft_biases"][full_perm].copy(),  # type: ignore[index]
        "ft_weights": state["ft_weights"][:, full_perm].copy(),  # type: ignore[index]
        "fc0_weights": state["fc0_weights"][:, full_perm, :].copy(),  # type: ignore[index]
        "bucket_tails": list(state["bucket_tails"]),  # type: ignore[arg-type]
    }

    max_diff = 0
    check_fens = fens[: min(len(fens), verify_fens)]
    for fen in check_fens:
        ref_cp = _eval_v5_exact_cp(state, fen)
        new_cp = _eval_v5_exact_cp(new_state, fen)
        diff = abs(new_cp - ref_cp)
        if diff > max_diff:
            max_diff = diff
    if max_diff != 0:
        raise RuntimeError(f"permutation parity check failed: max_diff={max_diff} != 0")

    save_fnnue_v5(output_path, new_state)
    # Reload output binary to confirm CRC and roundtrip integrity.
    reloaded = load_fnnue_v5(output_path)
    for fen in check_fens[:16]:
        if _eval_v5_exact_cp(reloaded, fen) != _eval_v5_exact_cp(state, fen):
            raise RuntimeError(f"reloaded CRC parity mismatch on {fen}")

    return {
        "l1": l1,
        "positions": len(fens),
        "zero_chunk_rate_before": rate_before,
        "zero_chunk_rate_after": rate_after,
        "max_verify_diff": max_diff,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Losslessly permute FNNUE005 FT neurons for sparse SIMD skipping.")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--positions", type=Path, nargs="*", default=())
    ap.add_argument("--max-positions", type=int, default=8192)
    ap.add_argument("--verify-fens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    stats = permute_fnnue_v5_file(
        args.input,
        args.output,
        position_paths=args.positions,
        max_positions=args.max_positions,
        verify_fens=args.verify_fens,
        seed=args.seed,
    )
    print(
        f"PERMUTE_V5_OK l1={stats['l1']} positions={stats['positions']} "
        f"zero_chunk_rate_before={stats['zero_chunk_rate_before']:.4f} "
        f"zero_chunk_rate_after={stats['zero_chunk_rate_after']:.4f} "
        f"max_verify_diff={stats['max_verify_diff']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
    FC1_IN_V7,
    HEADER_LEN,
    KING_BUCKETS_V5,
    KING_BUCKETS_V6,
    L1_MAX,
    L2_SIZE_V5,
    L2_SIZE_V7,
    L3_SIZE_V5,
    MAGIC_V5,
    MAGIC_V6,
    MAGIC_V7,
    NUM_FEATURES_V5,
    NUM_FEATURES_V6,
    OUTPUT_BUCKETS,
    PSQT_SCALE_V6,
    QA,
    Q_ACT_V5,
    Q_L_V5,
    extract_fen_features_v5,
    extract_fen_features_v6,
)

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)


def _bit_popcount_rows(bits_u64: np.ndarray) -> np.ndarray:
    """Count set bits along axis=-1 for a packed uint64 array using a 16-bit LUT."""
    u16_view = bits_u64.view(np.uint16)
    return _POPCOUNT_LUT[u16_view].sum(axis=-1, dtype=np.int64)


def load_fnnue_v5(path: Path) -> dict[str, object]:
    """Load and CRC-verify an FNNUE005, FNNUE006, or FNNUE007 binary weight file."""
    raw = path.read_bytes()
    if len(raw) < HEADER_LEN + 4:
        raise ValueError(f"{path}: file too short ({len(raw)} bytes)")
    magic, num_feats, l1, qa, qb, scale, buckets = struct.unpack("<8sIIHHHH", raw[:HEADER_LEN])
    if magic == MAGIC_V5:
        has_psqt = False
        is_v7 = False
        expected_feats = NUM_FEATURES_V5
        king_buckets = KING_BUCKETS_V5
    elif magic in (MAGIC_V6, MAGIC_V7):
        has_psqt = True
        is_v7 = magic == MAGIC_V7
        if num_feats == NUM_FEATURES_V6:
            expected_feats = NUM_FEATURES_V6
            king_buckets = KING_BUCKETS_V6
        elif num_feats == NUM_FEATURES_V5:
            expected_feats = NUM_FEATURES_V5
            king_buckets = KING_BUCKETS_V5
        else:
            raise ValueError(f"{path}: unsupported {magic!r} num_feats={num_feats}")
    else:
        raise ValueError(
            f"{path}: expected {MAGIC_V5!r}, {MAGIC_V6!r}, or {MAGIC_V7!r}, got {magic!r}"
        )
    if (
        num_feats != expected_feats
        or l1 < 64
        or l1 > L1_MAX
        or l1 % 64 != 0
        or qa != QA
        or qb != Q_L_V5
        or scale != EVAL_SCALE
        or buckets != OUTPUT_BUCKETS
    ):
        raise ValueError(
            f"{path}: incompatible FNNUE005/006/007 parameters "
            f"(feats={num_feats}, l1={l1}, qa={qa}, qb={qb}, scale={scale}, buckets={buckets})"
        )

    l2_size = L2_SIZE_V7 if is_v7 else L2_SIZE_V5
    fc1_cols = FC1_IN_V7 if is_v7 else 32
    per_bucket = (
        l1 * l2_size
        + l2_size * 4
        + L3_SIZE_V5 * fc1_cols
        + L3_SIZE_V5 * 4
        + L3_SIZE_V5
        + 4
    )
    psqt_bytes = expected_feats * OUTPUT_BUCKETS * 4 if has_psqt else 0
    expected_len = HEADER_LEN + l1 * 2 + expected_feats * l1 * 2 + psqt_bytes + OUTPUT_BUCKETS * per_bucket + 4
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
        np.frombuffer(raw, dtype="<i2", count=expected_feats * l1, offset=off)
        .reshape(expected_feats, l1)
        .copy()
    )
    off += expected_feats * l1 * 2
    psqt_weights: np.ndarray | None = None
    if has_psqt:
        psqt_weights = (
            np.frombuffer(raw, dtype="<i4", count=expected_feats * OUTPUT_BUCKETS, offset=off)
            .reshape(expected_feats, OUTPUT_BUCKETS)
            .copy()
        )
        off += psqt_bytes

    fc0_list = []
    bucket_tails: list[bytes] = []
    tail_len = l2_size * 4 + L3_SIZE_V5 * fc1_cols + L3_SIZE_V5 * 4 + L3_SIZE_V5 + 4
    fc0_bytes = l1 * l2_size
    for _ in range(OUTPUT_BUCKETS):
        fc0_b = (
            np.frombuffer(raw, dtype="<i1", count=fc0_bytes, offset=off)
            .reshape(l1 // 4, l2_size, 4)
            .transpose(0, 2, 1)
            .reshape(l1, l2_size)
            .copy()
        )
        fc0_list.append(fc0_b)
        off += fc0_bytes
        bucket_tails.append(raw[off : off + tail_len])
        off += tail_len

    return {
        "magic": magic,
        "num_feats": expected_feats,
        "king_buckets": king_buckets,
        "l1": l1,
        "l2_size": l2_size,
        "fc1_cols": fc1_cols,
        "l3_screlu": is_v7,
        "ft_biases": ft_biases,
        "ft_weights": ft_weights,
        "psqt_weights": psqt_weights,
        "fc0_weights": np.stack(fc0_list, axis=0),
        "bucket_tails": bucket_tails,
    }


def save_fnnue_v5(path: Path, state: dict[str, object]) -> None:
    """Serialize FNNUE005/FNNUE006/FNNUE007 arrays in NNZ-SIMD order with IEEE CRC32."""
    magic: bytes = state.get("magic", MAGIC_V5)  # type: ignore[assignment]
    num_feats = int(state.get("num_feats", NUM_FEATURES_V5))  # type: ignore[arg-type]
    l1 = int(state["l1"])  # type: ignore[arg-type]
    l2_size = int(state.get("l2_size", L2_SIZE_V7 if magic == MAGIC_V7 else L2_SIZE_V5))  # type: ignore[arg-type]
    ft_biases: np.ndarray = state["ft_biases"]  # type: ignore[assignment]
    ft_weights: np.ndarray = state["ft_weights"]  # type: ignore[assignment]
    psqt_weights: np.ndarray | None = state.get("psqt_weights")  # type: ignore[assignment]
    fc0_weights: np.ndarray = state["fc0_weights"]  # type: ignore[assignment]
    bucket_tails: list[bytes] = state["bucket_tails"]  # type: ignore[assignment]

    header = struct.pack(
        "<8sIIHHHH", magic, num_feats, l1, QA, Q_L_V5, EVAL_SCALE, OUTPUT_BUCKETS
    )
    fc0_simd = fc0_weights.reshape(OUTPUT_BUCKETS, l1 // 4, 4, l2_size).transpose(0, 1, 3, 2)
    parts: list[bytes] = [
        header,
        ft_biases.astype("<i2", copy=False).tobytes(order="C"),
        ft_weights.astype("<i2", copy=False).tobytes(order="C"),
    ]
    if magic in (MAGIC_V6, MAGIC_V7):
        pw = psqt_weights if psqt_weights is not None else np.zeros((num_feats, OUTPUT_BUCKETS), dtype="<i4")
        parts.append(pw.astype("<i4", copy=False).tobytes(order="C"))
    for b in range(OUTPUT_BUCKETS):
        parts.append(fc0_simd[b].astype("<i1", copy=False).tobytes(order="C"))
        parts.append(bucket_tails[b])

    body = b"".join(parts)
    crc = zlib.crc32(body) & 0xFFFF_FFFF
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".fnnue.tmp")
    tmp.write_bytes(body + struct.pack("<I", crc))
    tmp.replace(path)


def _eval_v5_exact_cp_features(
    state: dict[str, object],
    stm_feats: Sequence[int] | np.ndarray,
    ntm_feats: Sequence[int] | np.ndarray,
    bucket: int | None = None,
) -> int:
    magic: bytes = state.get("magic", MAGIC_V5)  # type: ignore[assignment]
    num_feats = int(state.get("num_feats", NUM_FEATURES_V5))  # type: ignore[arg-type]
    king_buckets = int(state.get("king_buckets", KING_BUCKETS_V5))  # type: ignore[arg-type]
    l1 = int(state["l1"])  # type: ignore[arg-type]
    l2_size = int(state.get("l2_size", L2_SIZE_V7 if magic == MAGIC_V7 else L2_SIZE_V5))  # type: ignore[arg-type]
    fc1_cols = int(state.get("fc1_cols", FC1_IN_V7 if l2_size == L2_SIZE_V7 else 32))  # type: ignore[arg-type]
    l3_screlu = bool(state.get("l3_screlu", l2_size == L2_SIZE_V7))
    half = l1 // 2
    ft_biases: np.ndarray = state["ft_biases"]  # type: ignore[assignment]
    ft_weights: np.ndarray = state["ft_weights"]  # type: ignore[assignment]
    psqt_weights: np.ndarray | None = state.get("psqt_weights")  # type: ignore[assignment]
    fc0_weights: np.ndarray = state["fc0_weights"]  # type: ignore[assignment]
    bucket_tails: list[bytes] = state["bucket_tails"]  # type: ignore[assignment]

    sf = np.asarray(stm_feats, dtype=np.int64)
    nf = np.asarray(ntm_feats, dtype=np.int64)
    sf = sf[(sf >= 0) & (sf < num_feats)]
    nf = nf[(nf >= 0) & (nf < num_feats)]

    if bucket is None:
        ps_limit = king_buckets * 768
        piece_count = int((sf < ps_limit).sum())
        bucket = min(OUTPUT_BUCKETS - 1, max(0, (piece_count - 2) // 4))

    acc_s = ft_biases.astype(np.int32) + ft_weights[sf].sum(axis=0, dtype=np.int32)
    acc_n = ft_biases.astype(np.int32) + ft_weights[nf].sum(axis=0, dtype=np.int32)
    s0 = np.clip(acc_s[:half], 0, QA)
    s1 = np.clip(acc_s[half:], 0, QA)
    n0 = np.clip(acc_n[:half], 0, QA)
    n1 = np.clip(acc_n[half:], 0, QA)
    ft_out = np.concatenate(((s0 * s1 + 256) >> 9, (n0 * n1 + 256) >> 9)).astype(np.int32)

    tail = bucket_tails[int(bucket)]
    off = 0
    fc0_b = np.frombuffer(tail, dtype="<i4", count=l2_size, offset=off).astype(np.int64)
    off += l2_size * 4
    fc1_w = (
        np.frombuffer(tail, dtype="<i1", count=L3_SIZE_V5 * fc1_cols, offset=off)
        .reshape(L3_SIZE_V5, fc1_cols)
        .astype(np.int32)
    )
    off += L3_SIZE_V5 * fc1_cols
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
        acc0 += (seg[:, None] * fc0_weights[int(bucket), c * 4 : (c + 1) * 4, :].astype(np.int64)).sum(axis=0)

    l2_hidden = l2_size - 1
    skip = int(acc0[l2_hidden])
    h1 = np.zeros(fc1_cols, dtype=np.int32)
    t = np.clip((acc0[:l2_hidden].astype(np.int32) + 32) >> 6, 0, Q_ACT_V5)
    h1[:l2_hidden] = t
    if l2_size == L2_SIZE_V7:
        h1[32:63] = (t * t + Q_ACT_V5 // 2) // Q_ACT_V5
    else:
        h1[15:30] = (t * t + Q_ACT_V5 // 2) // Q_ACT_V5
    acc1 = fc1_b + (fc1_w @ h1)
    t2 = np.clip((acc1 + 32) >> 6, 0, Q_ACT_V5)
    h2 = (t2 * t2 + Q_ACT_V5 // 2) // Q_ACT_V5 if l3_screlu else t2
    fc2 = fc2_b + int((fc2_w * h2).sum())

    total = fc2 + skip
    denom = Q_ACT_V5 * Q_L_V5
    scaled = total * EVAL_SCALE
    half_d = denom // 2
    pos_cp = int((scaled + half_d) // denom) if scaled >= 0 else int(-((-scaled + half_d) // denom))
    if psqt_weights is not None:
        b_i = int(bucket)
        psqt_diff = int(psqt_weights[sf, b_i].sum(dtype=np.int64) - psqt_weights[nf, b_i].sum(dtype=np.int64))
        psqt_div = 2 * PSQT_SCALE_V6
        psqt_cp = int(psqt_diff // psqt_div) if psqt_diff >= 0 else -int((-psqt_diff) // psqt_div)
        return pos_cp + psqt_cp
    return pos_cp


def _eval_v5_exact_cp(state: dict[str, object], fen: str) -> int:
    king_buckets = int(state.get("king_buckets", KING_BUCKETS_V5))  # type: ignore[arg-type]
    wf, bf, stm = (
        extract_fen_features_v6(fen) if king_buckets == KING_BUCKETS_V6 else extract_fen_features_v5(fen)
    )
    sf, nf = (wf, bf) if stm == 0 else (bf, wf)
    return _eval_v5_exact_cp_features(state, sf, nf)


_DEFAULT_VERIFY_FENS: tuple[str, ...] = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bqk2r/pp2bppp/2n1pn2/3p4/3P1B2/2NBPN2/PP3PPP/R2QK2R w KQkq - 0 8",
    "2r2rk1/1p1qbppp/p2pbn2/4p3/4P3/1NN1BP2/PPPQ2PP/2KR3R w - - 0 13",
)


def _discover_npy_shard_pairs(paths: Sequence[Path]) -> list[tuple[Path, Path, Path | None]]:
    pairs: list[tuple[Path, Path, Path | None]] = []
    seen_stm: set[Path] = set()
    for p in paths:
        if not p.exists():
            continue
        if p.is_dir():
            candidates = sorted(p.glob("*_stm_idx.npy"))
        elif p.name.endswith("_stm_idx.npy"):
            candidates = [p]
        else:
            continue
        for stm_p in candidates:
            resolved = stm_p.resolve()
            if resolved in seen_stm:
                continue
            prefix = stm_p.name[: -len("_stm_idx.npy")]
            ntm_p = stm_p.with_name(f"{prefix}_ntm_idx.npy")
            if not ntm_p.is_file():
                continue
            bkt_p = stm_p.with_name(f"{prefix}_bucket.npy")
            seen_stm.add(resolved)
            pairs.append((stm_p, ntm_p, bkt_p if bkt_p.is_file() else None))
    return pairs


def _load_padded_from_npy_shards(
    shard_pairs: Sequence[tuple[Path, Path, Path | None]],
    max_positions: int,
    seed: int,
    *,
    pad_idx: int = NUM_FEATURES_V5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    counts: list[int] = []
    max_cols = 1
    for stm_p, _, _ in shard_pairs:
        arr = np.load(stm_p, mmap_mode="r")
        counts.append(int(arr.shape[0]))
        if arr.ndim == 2:
            max_cols = max(max_cols, int(arr.shape[1]))
    total = sum(counts)
    if total == 0:
        empty = np.empty((0, max_cols), dtype=np.int16)
        return empty, empty, None

    rng = np.random.default_rng(seed)
    target_n = min(total, max_positions)
    if target_n < total:
        # Proportional deterministic sampling across shards without loading full shards into RAM.
        raw_quota = np.array([c * (target_n / float(total)) for c in counts], dtype=np.float64)
        quotas = np.floor(raw_quota).astype(np.int64)
        rem = target_n - int(quotas.sum())
        if rem > 0:
            order = np.argsort(-(raw_quota - quotas))
            for idx in order[:rem]:
                if quotas[idx] < counts[idx]:
                    quotas[idx] += 1
    else:
        quotas = np.array(counts, dtype=np.int64)

    stm_parts: list[np.ndarray] = []
    ntm_parts: list[np.ndarray] = []
    bkt_parts: list[np.ndarray] = []
    has_buckets = all(bkt_p is not None for _, _, bkt_p in shard_pairs)

    for (stm_p, ntm_p, bkt_p), cnt, take in zip(shard_pairs, counts, quotas, strict=True):
        if take <= 0 or cnt <= 0:
            continue
        s_mm = np.load(stm_p, mmap_mode="r")
        n_mm = np.load(ntm_p, mmap_mode="r")
        if take >= cnt:
            s_arr = np.asarray(s_mm, dtype=np.int16)
            n_arr = np.asarray(n_mm, dtype=np.int16)
            b_arr = np.asarray(np.load(bkt_p, mmap_mode="r"), dtype=np.uint8) if (has_buckets and bkt_p) else None
        else:
            sel = np.sort(rng.choice(cnt, size=int(take), replace=False))
            s_arr = np.asarray(s_mm[sel], dtype=np.int16)
            n_arr = np.asarray(n_mm[sel], dtype=np.int16)
            b_arr = (
                np.asarray(np.load(bkt_p, mmap_mode="r")[sel], dtype=np.uint8)
                if (has_buckets and bkt_p)
                else None
            )
        if s_arr.shape[1] < max_cols:
            s_arr = np.pad(s_arr, ((0, 0), (0, max_cols - s_arr.shape[1])), constant_values=pad_idx)
        if n_arr.shape[1] < max_cols:
            n_arr = np.pad(n_arr, ((0, 0), (0, max_cols - n_arr.shape[1])), constant_values=pad_idx)
        stm_parts.append(s_arr)
        ntm_parts.append(n_arr)
        if b_arr is not None:
            bkt_parts.append(b_arr)

    stm_all = np.concatenate(stm_parts, axis=0)
    ntm_all = np.concatenate(ntm_parts, axis=0)
    bkt_all = np.concatenate(bkt_parts, axis=0) if has_buckets and len(bkt_parts) == len(stm_parts) else None
    return stm_all, ntm_all, bkt_all


def _load_padded_from_npz_shards(
    npz_paths: Sequence[Path],
    max_positions: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    from train.train_nnue import _load_padded_nnue_shard

    stm_parts: list[np.ndarray] = []
    ntm_parts: list[np.ndarray] = []
    max_cols = 1
    total = 0
    for p in npz_paths:
        sp, np_arr, _, _ = _load_padded_nnue_shard(p, float(EVAL_SCALE), KING_BUCKETS_V5)
        if sp.shape[0] == 0:
            continue
        max_cols = max(max_cols, int(sp.shape[1]), int(np_arr.shape[1]))
        stm_parts.append(sp)
        ntm_parts.append(np_arr)
        total += int(sp.shape[0])
        if total >= max_positions * 2:
            break
    if not stm_parts:
        empty = np.empty((0, 1), dtype=np.int16)
        return empty, empty
    padded_s = [
        np.pad(a, ((0, 0), (0, max_cols - a.shape[1])), constant_values=NUM_FEATURES_V5)
        if a.shape[1] < max_cols
        else a
        for a in stm_parts
    ]
    padded_n = [
        np.pad(a, ((0, 0), (0, max_cols - a.shape[1])), constant_values=NUM_FEATURES_V5)
        if a.shape[1] < max_cols
        else a
        for a in ntm_parts
    ]
    stm_all = np.concatenate(padded_s, axis=0)
    ntm_all = np.concatenate(padded_n, axis=0)
    if stm_all.shape[0] > max_positions:
        rng = np.random.default_rng(seed)
        sel = rng.choice(stm_all.shape[0], size=max_positions, replace=False)
        stm_all = stm_all[sel]
        ntm_all = ntm_all[sel]
    return stm_all, ntm_all


def _load_fens(paths: Sequence[Path], max_positions: int, seed: int) -> list[str]:
    seen: set[str] = set()
    fens: list[str] = []
    for p in paths:
        if not p.exists() or p.is_dir() or p.suffix.lower() in (".npy", ".npz"):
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
        fens = list(_DEFAULT_VERIFY_FENS)
    if len(fens) > max_positions:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(fens), size=max_positions, replace=False)
        fens = [fens[int(i)] for i in idx]
    return fens


def _fens_to_padded_v5(
    fens: Sequence[str],
    *,
    king_buckets: int = KING_BUCKETS_V5,
) -> tuple[np.ndarray, np.ndarray]:
    use_v6 = king_buckets == KING_BUCKETS_V6
    pad_idx = NUM_FEATURES_V6 if use_v6 else NUM_FEATURES_V5
    s_lists: list[list[int]] = []
    n_lists: list[list[int]] = []
    max_cols = 1
    for fen in fens:
        wf, bf, stm = extract_fen_features_v6(fen) if use_v6 else extract_fen_features_v5(fen)
        sf, nf = (wf, bf) if stm == 0 else (bf, wf)
        s_lists.append(sf)
        n_lists.append(nf)
        max_cols = max(max_cols, len(sf), len(nf))
    n = len(fens)
    stm_pad = np.full((n, max_cols), pad_idx, dtype=np.int16)
    ntm_pad = np.full((n, max_cols), pad_idx, dtype=np.int16)
    for i, (sf, nf) in enumerate(zip(s_lists, n_lists, strict=True)):
        stm_pad[i, : len(sf)] = sf
        ntm_pad[i, : len(nf)] = nf
    return stm_pad, ntm_pad


def _compute_active_matrix_padded(
    state: dict[str, object],
    stm_pad: np.ndarray,
    ntm_pad: np.ndarray,
    *,
    batch_size: int = 8192,
) -> np.ndarray:
    """Compute exact FNNUE005/006 binary pairwise activation matrix (2*N, L1//2) using batched PyTorch."""
    num_feats = int(state.get("num_feats", NUM_FEATURES_V5))  # type: ignore[arg-type]
    l1 = int(state["l1"])  # type: ignore[arg-type]
    half = l1 // 2
    ft_biases: np.ndarray = state["ft_biases"]  # type: ignore[assignment]
    ft_weights: np.ndarray = state["ft_weights"]  # type: ignore[assignment]
    n = int(stm_pad.shape[0])
    if n == 0:
        return np.empty((0, half), dtype=np.uint8)

    try:
        import torch
        import torch.nn.functional as F

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        w_pad = np.zeros((num_feats + 1, l1), dtype=np.float32)
        w_pad[:num_feats] = ft_weights.astype(np.float32, copy=False)
        w_t = torch.from_numpy(w_pad).to(device)
        b_t = torch.from_numpy(ft_biases.astype(np.float32, copy=False)).to(device)

        # Max sum magnitude <= 65 * 32767 = 2.13M < 2^24, so FP32 embedding_bag sum is bit-exact int32.
        active = np.empty((2 * n, half), dtype=np.uint8)
        with torch.no_grad():
            for start in range(0, n, batch_size):
                stop = min(n, start + batch_size)
                s_idx = torch.from_numpy(np.ascontiguousarray(stm_pad[start:stop])).to(
                    device, dtype=torch.int32, non_blocking=True
                )
                n_idx = torch.from_numpy(np.ascontiguousarray(ntm_pad[start:stop])).to(
                    device, dtype=torch.int32, non_blocking=True
                )
                acc_s = (F.embedding_bag(s_idx, w_t, mode="sum", padding_idx=num_feats) + b_t).round().to(torch.int32)
                acc_n = (F.embedding_bag(n_idx, w_t, mode="sum", padding_idx=num_feats) + b_t).round().to(torch.int32)
                s0 = acc_s[:, :half].clamp_(0, QA)
                s1 = acc_s[:, half:].clamp_(0, QA)
                n0 = acc_n[:, :half].clamp_(0, QA)
                n1 = acc_n[:, half:].clamp_(0, QA)
                act_s = (((s0 * s1 + 256) >> 9) > 0).to(torch.uint8).cpu().numpy()
                act_n = (((n0 * n1 + 256) >> 9) > 0).to(torch.uint8).cpu().numpy()
                active[2 * start : 2 * stop : 2] = act_s
                active[2 * start + 1 : 2 * stop : 2] = act_n
        return active
    except ImportError:
        w_pad_i32 = np.zeros((num_feats + 1, l1), dtype=np.int32)
        w_pad_i32[:num_feats] = ft_weights.astype(np.int32, copy=False)
        b_i32 = ft_biases.astype(np.int32, copy=False)
        active = np.empty((2 * n, half), dtype=np.uint8)
        for start in range(0, n, 1024):
            stop = min(n, start + 1024)
            acc_s = b_i32[None, :] + w_pad_i32[stm_pad[start:stop].astype(np.int64)].sum(axis=1, dtype=np.int32)
            acc_n = b_i32[None, :] + w_pad_i32[ntm_pad[start:stop].astype(np.int64)].sum(axis=1, dtype=np.int32)
            s0, s1 = np.clip(acc_s[:, :half], 0, QA), np.clip(acc_s[:, half:], 0, QA)
            n0, n1 = np.clip(acc_n[:, :half], 0, QA), np.clip(acc_n[:, half:], 0, QA)
            active[2 * start : 2 * stop : 2] = (((s0 * s1 + 256) >> 9) > 0).astype(np.uint8)
            active[2 * start + 1 : 2 * stop : 2] = (((n0 * n1 + 256) >> 9) > 0).astype(np.uint8)
        return active


def _compute_active_matrix(state: dict[str, object], fens: Sequence[str]) -> np.ndarray:
    kb = int(state.get("king_buckets", KING_BUCKETS_V5))  # type: ignore[arg-type]
    stm_pad, ntm_pad = _fens_to_padded_v5(fens, king_buckets=kb)
    return _compute_active_matrix_padded(state, stm_pad, ntm_pad)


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


def _greedy_chunk_order_fast(active: np.ndarray, *, seed_mode: str) -> np.ndarray:
    """Vectorized greedy 4-lane block-skip grouping using matrix-vector marginal zero-mask costs."""
    n_rows, half = active.shape
    n_chunks = half // 4
    try:
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x = torch.from_numpy(np.ascontiguousarray(active.T)).to(device=device, dtype=torch.float32)
        col_counts = x.sum(dim=1)
        unused = torch.ones(half, dtype=torch.bool, device=device)
        order: list[int] = []
        tie_eps = 1.0 / float(max(1, n_rows) + 1)

        for _ in range(n_chunks):
            avail = torch.nonzero(unused, as_tuple=False).squeeze(1)
            if seed_mode == "rarest":
                seed_idx = int(avail[int(torch.argmin(col_counts[avail]).item())].item())
            elif seed_mode == "freq":
                seed_idx = int(avail[int(torch.argmax(col_counts[avail]).item())].item())
            else:
                raise ValueError(seed_mode)
            unused[seed_idx] = False
            order.append(seed_idx)
            zero_mask = 1.0 - x[seed_idx]
            for _ in range(3):
                avail = torch.nonzero(unused, as_tuple=False).squeeze(1)
                # Exact marginal active rows added by each candidate, tie-breaking by rarer neuron.
                add_costs = torch.mv(x[avail], zero_mask)
                score = add_costs + col_counts[avail] * tie_eps
                best_col = int(avail[int(torch.argmin(score).item())].item())
                unused[best_col] = False
                order.append(best_col)
                zero_mask = zero_mask * (1.0 - x[best_col])
        return np.asarray(order, dtype=np.int64)
    except ImportError:
        col_bits, _ = _pack_columns_u64(active)
        col_counts_np = _bit_popcount_rows(col_bits)
        unused_np = np.ones(half, dtype=bool)
        order_np: list[int] = []
        for _ in range(n_chunks):
            avail = np.flatnonzero(unused_np)
            seed_idx = (
                int(avail[int(np.argmin(col_counts_np[avail]))])
                if seed_mode == "rarest"
                else int(avail[int(np.argmax(col_counts_np[avail]))])
            )
            unused_np[seed_idx] = False
            order_np.append(seed_idx)
            union_bits = col_bits[seed_idx].copy()
            for _ in range(3):
                avail = np.flatnonzero(unused_np)
                costs = _bit_popcount_rows(col_bits[avail] | union_bits[None, :])
                min_cost = int(costs.min())
                ties = avail[costs == min_cost]
                best_col = int(ties[int(np.argmin(col_counts_np[ties]))])
                unused_np[best_col] = False
                order_np.append(best_col)
                union_bits |= col_bits[best_col]
        return np.asarray(order_np, dtype=np.int64)


def _refine_swap_vectorized(
    active: np.ndarray,
    order: np.ndarray,
    *,
    max_rounds: int = 16,
    row_chunk: int = 8192,
) -> np.ndarray:
    """Exact vectorized LOO 4-lane swap optimizer evaluating all H*(H-1)/2 swaps per round via GEMM."""
    n_rows, half = active.shape
    n_chunks = half // 4
    chunks = order.reshape(n_chunks, 4).copy()
    if n_chunks <= 1 or n_rows == 0:
        return chunks.reshape(-1)

    try:
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            x_u8 = torch.from_numpy(np.ascontiguousarray(active.T))
            x_on_dev = x_u8.to(device) if device.type == "cuda" else x_u8
            ar_g = torch.arange(n_chunks, device=device)
            tri_r, tri_c = torch.triu_indices(n_chunks, n_chunks, offset=1, device=device)

            with torch.no_grad():
                for _ in range(max_rounds):
                    chunks_t = torch.from_numpy(chunks).to(device=device, dtype=torch.long)
                    flat_order = chunks_t.reshape(-1)
                    add_cost = torch.zeros((half, half), dtype=torch.float32, device=device)

                    for r0 in range(0, n_rows, row_chunk):
                        r1 = min(n_rows, r0 + row_chunk)
                        xb = x_on_dev[:, r0:r1].to(dtype=torch.float32)
                        c_blk = xb[chunks_t]  # (G, 4, B)
                        s_blk = c_blk.sum(dim=1, keepdim=True)
                        # Leave-one-out zero mask: 1 iff all 3 other lanes in the 4-lane chunk are 0.
                        loo_zero = ((s_blk - c_blk) == 0).to(dtype=torch.float32).reshape(half, r1 - r0)
                        add_cost.addmm_(loo_zero, xb.T)

                    # Reorder columns into current slot order so A[i, j] = marginal cost of neuron j in slot i.
                    a_mat = add_cost[:, flat_order]
                    cur_diag = a_mat.diagonal()
                    delta = cur_diag[:, None] - a_mat
                    gain = delta + delta.T  # Exact gain for swapping slot i <-> slot j.
                    gain_4d = gain.view(n_chunks, 4, n_chunks, 4)
                    gain_4d[ar_g, :, ar_g, :] = 0.0

                    # Best (p, q) swap per unordered chunk pair (ga < gb).
                    pair_16 = gain_4d.permute(0, 2, 1, 3).reshape(n_chunks, n_chunks, 16)
                    best_val, best_pq = pair_16.max(dim=-1)
                    upper_vals = best_val[tri_r, tri_c]
                    pos_mask = upper_vals > 0.5
                    if not bool(pos_mask.any().item()):
                        break

                    pos_vals = upper_vals[pos_mask]
                    pos_ra = tri_r[pos_mask]
                    pos_rb = tri_c[pos_mask]
                    pos_pq = best_pq[pos_ra, pos_rb]
                    sort_idx = torch.argsort(pos_vals, descending=True)

                    ga_list = pos_ra[sort_idx].cpu().tolist()
                    gb_list = pos_rb[sort_idx].cpu().tolist()
                    pq_list = pos_pq[sort_idx].cpu().tolist()

                    used = np.zeros(n_chunks, dtype=bool)
                    swaps = 0
                    for ga, gb, pq in zip(ga_list, gb_list, pq_list, strict=True):
                        if used[ga] or used[gb]:
                            continue
                        p, q = divmod(int(pq), 4)
                        chunks[ga, p], chunks[gb, q] = chunks[gb, q], chunks[ga, p]
                        used[ga] = True
                        used[gb] = True
                        swaps += 1
                    if swaps == 0:
                        break
        finally:
            if device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return chunks.reshape(-1)
    except ImportError:
        # Pure-NumPy fallback using the same exact vectorized LOO GEMM formulation.
        x_np = np.ascontiguousarray(active.T, dtype=np.float32)
        tri_r, tri_c = np.triu_indices(n_chunks, k=1)
        for _ in range(max_rounds):
            flat_order = chunks.reshape(-1)
            add_cost = np.zeros((half, half), dtype=np.float32)
            for r0 in range(0, n_rows, row_chunk):
                r1 = min(n_rows, r0 + row_chunk)
                xb = x_np[:, r0:r1]
                c_blk = xb[chunks]
                s_blk = c_blk.sum(axis=1, keepdims=True)
                loo_zero = ((s_blk - c_blk) == 0).astype(np.float32).reshape(half, r1 - r0)
                add_cost += loo_zero @ xb.T
            a_mat = add_cost[:, flat_order]
            cur_diag = np.diag(a_mat)
            delta = cur_diag[:, None] - a_mat
            gain = delta + delta.T
            gain_4d = gain.reshape(n_chunks, 4, n_chunks, 4)
            for g in range(n_chunks):
                gain_4d[g, :, g, :] = 0.0
            pair_16 = gain_4d.transpose(0, 2, 1, 3).reshape(n_chunks, n_chunks, 16)
            best_pq = np.argmax(pair_16, axis=-1)
            best_val = np.take_along_axis(pair_16, best_pq[..., None], axis=-1)[..., 0]
            upper_vals = best_val[tri_r, tri_c]
            pos = np.flatnonzero(upper_vals > 0.5)
            if pos.size == 0:
                break
            pos = pos[np.argsort(-upper_vals[pos])]
            used = np.zeros(n_chunks, dtype=bool)
            swaps = 0
            for idx in pos:
                ga, gb = int(tri_r[idx]), int(tri_c[idx])
                if used[ga] or used[gb]:
                    continue
                p, q = divmod(int(best_pq[ga, gb]), 4)
                chunks[ga, p], chunks[gb, q] = chunks[gb, q], chunks[ga, p]
                used[ga] = True
                used[gb] = True
                swaps += 1
            if swaps == 0:
                break
        return chunks.reshape(-1)


def permute_fnnue_v5_file(
    input_path: Path,
    output_path: Path,
    *,
    position_paths: Sequence[Path] = (),
    npy_dir: Path | None = None,
    max_positions: int = 200000,
    verify_fens: int = 64,
    seed: int = 42,
) -> dict[str, float | int]:
    """Losslessly permute FNNUE005/006/007 FT neuron pairs to maximize all-zero 4-byte SIMD chunks."""
    state = load_fnnue_v5(input_path)
    l1 = int(state["l1"])  # type: ignore[arg-type]
    num_feats = int(state.get("num_feats", NUM_FEATURES_V5))  # type: ignore[arg-type]
    king_buckets = int(state.get("king_buckets", KING_BUCKETS_V5))  # type: ignore[arg-type]
    l2_size = int(state.get("l2_size", L2_SIZE_V5))  # type: ignore[arg-type]
    fc1_cols = int(state.get("fc1_cols", FC1_IN_V7 if l2_size == L2_SIZE_V7 else 32))  # type: ignore[arg-type]
    l3_screlu = bool(state.get("l3_screlu", l2_size == L2_SIZE_V7))
    half = l1 // 2

    all_inputs = list(position_paths)
    if npy_dir is not None:
        all_inputs.insert(0, npy_dir)

    npy_pairs = _discover_npy_shard_pairs(all_inputs)
    npz_paths = [p for p in all_inputs if p.is_file() and p.suffix.lower() == ".npz"]
    verify_buckets: np.ndarray | None = None

    if npy_pairs:
        stm_pad, ntm_pad, verify_buckets = _load_padded_from_npy_shards(
            npy_pairs, max_positions=max_positions, seed=seed, pad_idx=num_feats
        )
        n_positions = int(stm_pad.shape[0])
        active = _compute_active_matrix_padded(state, stm_pad, ntm_pad)
    elif npz_paths:
        stm_pad, ntm_pad = _load_padded_from_npz_shards(
            npz_paths, max_positions=max_positions, seed=seed
        )
        n_positions = int(stm_pad.shape[0])
        active = _compute_active_matrix_padded(state, stm_pad, ntm_pad)
    else:
        fens = _load_fens(all_inputs, max_positions=max_positions, seed=seed)
        stm_pad, ntm_pad = _fens_to_padded_v5(fens, king_buckets=king_buckets)
        n_positions = len(fens)
        active = _compute_active_matrix_padded(state, stm_pad, ntm_pad)

    identity = np.arange(half, dtype=np.int64)
    rate_before = _zero_chunk_rate(active, identity)

    cand_orders = [identity]
    for mode in ("rarest", "freq"):
        greedy = _greedy_chunk_order_fast(active, seed_mode=mode)
        refined = _refine_swap_vectorized(active, greedy, max_rounds=16)
        cand_orders.extend((greedy, refined))

    best_order = max(cand_orders, key=lambda ord_arr: _zero_chunk_rate(active, ord_arr))
    rate_after = _zero_chunk_rate(active, best_order)

    full_perm = np.concatenate((best_order, best_order + half))
    psqt_w: np.ndarray | None = state.get("psqt_weights")  # type: ignore[assignment]
    new_state: dict[str, object] = {
        "magic": state.get("magic", MAGIC_V5),
        "num_feats": num_feats,
        "king_buckets": king_buckets,
        "l1": l1,
        "l2_size": l2_size,
        "fc1_cols": fc1_cols,
        "l3_screlu": l3_screlu,
        "ft_biases": state["ft_biases"][full_perm].copy(),  # type: ignore[index]
        "ft_weights": state["ft_weights"][:, full_perm].copy(),  # type: ignore[index]
        "psqt_weights": psqt_w.copy() if psqt_w is not None else None,
        "fc0_weights": state["fc0_weights"][:, full_perm, :].copy(),  # type: ignore[index]
        "bucket_tails": list(state["bucket_tails"]),  # type: ignore[arg-type]
    }

    max_diff = 0
    n_check = min(int(stm_pad.shape[0]), verify_fens)
    for idx in range(n_check):
        bkt = int(verify_buckets[idx]) if verify_buckets is not None else None
        ref_cp = _eval_v5_exact_cp_features(state, stm_pad[idx], ntm_pad[idx], bucket=bkt)
        new_cp = _eval_v5_exact_cp_features(new_state, stm_pad[idx], ntm_pad[idx], bucket=bkt)
        diff = abs(new_cp - ref_cp)
        if diff > max_diff:
            max_diff = diff
    for fen in _DEFAULT_VERIFY_FENS:
        diff = abs(_eval_v5_exact_cp(new_state, fen) - _eval_v5_exact_cp(state, fen))
        if diff > max_diff:
            max_diff = diff
    if max_diff != 0:
        raise RuntimeError(f"permutation parity check failed: max_diff={max_diff} != 0")

    save_fnnue_v5(output_path, new_state)
    # Reload output binary to confirm CRC and roundtrip integrity.
    reloaded = load_fnnue_v5(output_path)
    for idx in range(min(16, n_check)):
        bkt = int(verify_buckets[idx]) if verify_buckets is not None else None
        if _eval_v5_exact_cp_features(reloaded, stm_pad[idx], ntm_pad[idx], bucket=bkt) != _eval_v5_exact_cp_features(
            state, stm_pad[idx], ntm_pad[idx], bucket=bkt
        ):
            raise RuntimeError(f"reloaded CRC parity mismatch on sample {idx}")
    for fen in _DEFAULT_VERIFY_FENS:
        if _eval_v5_exact_cp(reloaded, fen) != _eval_v5_exact_cp(state, fen):
            raise RuntimeError(f"reloaded CRC parity mismatch on {fen}")

    return {
        "l1": l1,
        "positions": n_positions,
        "zero_chunk_rate_before": rate_before,
        "zero_chunk_rate_after": rate_after,
        "max_verify_diff": max_diff,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Losslessly permute FNNUE005/006/007 FT neurons for sparse SIMD skipping.")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--npy-dir",
        type=Path,
        default=None,
        help="Directory of finn-datagen shard_*_stm_idx.npy / _ntm_idx.npy files",
    )
    ap.add_argument(
        "--positions",
        type=Path,
        nargs="*",
        default=(),
        help="Input .npy shard dir/files, .npz shards, .jsonl, or FEN text files",
    )
    ap.add_argument("--max-positions", type=int, default=200000)
    ap.add_argument("--verify-fens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    stats = permute_fnnue_v5_file(
        args.input,
        args.output,
        position_paths=args.positions,
        npy_dir=args.npy_dir,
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

#!/usr/bin/env python3
"""Bit-exact ingestion of open Lc0 V6 chunks and Lichess Stockfish Parquet into Finn shards."""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import math
import struct
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from train.co_train import encode_fen_planes, uci_to_policy_index
from train.models.looped_smolgen import BOARD_SQUARES, POLICY_SIZE
from train.train_nnue import extract_fen_features, extract_fen_features_v5

V6_RECORD_BYTES = 8356
V6_VERSION = 6
_V6_HEADER_STRUCT = struct.Struct("<II")
_V6_META_STRUCT = struct.Struct("<8B15fIHHff")
_V6_PROBS_OFFSET = 8
_V6_PLANES_OFFSET = _V6_PROBS_OFFSET + POLICY_SIZE * 4  # 7440
_V6_META_OFFSET = _V6_PLANES_OFFSET + 104 * 8  # 8272

_FILES = "abcdefgh"
_RANKS = "12345678"


def _sq_name(sq: int) -> str:
    return f"{_FILES[sq & 7]}{_RANKS[sq >> 3]}"


def build_lc0_move_list() -> list[str]:
    """Generate Lc0's canonical 1,858-entry kMoveStrs order from encoder.cc.

    First 1,792 entries: for each from_sq 0..63, all queen-slide and knight destinations
    in ascending to_sq order (where 7th->8th rank base moves represent knight promotions
    in Lc0's convention). Last 66 entries: rank 7->8 promotions for q, r, b in that order.
    """
    moves: list[str] = []
    for from_sq in range(BOARD_SQUARES):
        f0, r0 = from_sq & 7, from_sq >> 3
        for to_sq in range(BOARD_SQUARES):
            if to_sq == from_sq:
                continue
            df = abs((to_sq & 7) - f0)
            dr = abs((to_sq >> 3) - r0)
            is_queen = df == 0 or dr == 0 or df == dr
            is_knight = (df == 1 and dr == 2) or (df == 2 and dr == 1)
            if is_queen or is_knight:
                moves.append(f"{_sq_name(from_sq)}{_sq_name(to_sq)}")
    assert len(moves) == 1792

    for file_idx in range(8):
        src = 6 * 8 + file_idx
        for df in (-1, 0, 1):
            tf = file_idx + df
            if not (0 <= tf < 8):
                continue
            dst = 7 * 8 + tf
            for promo in ("q", "r", "b"):
                moves.append(f"{_sq_name(src)}{_sq_name(dst)}{promo}")
    assert len(moves) == POLICY_SIZE
    return moves


def _transform_sq(sq: int, inv_bits: int) -> int:
    """Invert Lc0 canonicalization transform bits (bit0=flip, bit1=mirror, bit2=transpose)."""
    f = sq & 7
    r = sq >> 3
    if inv_bits & 4:
        f, r = r, f
    if inv_bits & 2:
        r = 7 - r
    if inv_bits & 1:
        f = 7 - f
    return (r << 3) | f


def build_lc0_to_finn_policy_tables() -> np.ndarray:
    """Build [2, 1858] int32 remap table: lc0_idx -> finn_idx for inv_bits in (0, 1).

    Handles both the different base-move ordering and Lc0's promotion convention
    (Lc0 encodes knight promos in the base slot and q/r/b in the 66 extra slots;
    Finn encodes queen promos in the base slot and n/b/r in the 66 extra slots).
    """
    lc0_moves = build_lc0_move_list()
    tables = np.empty((2, POLICY_SIZE), dtype=np.int32)

    for inv_bits in range(2):
        seen: set[int] = set()
        for lc0_idx, uci in enumerate(lc0_moves):
            f_from = _FILES.index(uci[0])
            r_from = _RANKS.index(uci[1])
            f_to = _FILES.index(uci[2])
            r_to = _RANKS.index(uci[3])
            src = (r_from << 3) | f_from
            dst = (r_to << 3) | f_to
            promo = uci[4:]

            if inv_bits != 0:
                src = _transform_sq(src, inv_bits)
                dst = _transform_sq(dst, inv_bits)

            if promo == "q":
                finn_uci = f"{_sq_name(src)}{_sq_name(dst)}"
            elif promo in ("r", "b"):
                finn_uci = f"{_sq_name(src)}{_sq_name(dst)}{promo}"
            else:
                from_r, from_f = src >> 3, src & 7
                to_r, to_f = dst >> 3, dst & 7
                if from_r == 6 and to_r == 7 and abs(to_f - from_f) <= 1:
                    finn_uci = f"{_sq_name(src)}{_sq_name(dst)}n"
                else:
                    finn_uci = f"{_sq_name(src)}{_sq_name(dst)}"

            finn_idx = uci_to_policy_index(finn_uci, black_to_move=False)
            assert finn_idx is not None, f"unmapped move {finn_uci!r}"
            tables[inv_bits, lc0_idx] = finn_idx
            seen.add(finn_idx)

        assert len(seen) == POLICY_SIZE, f"inv_bits={inv_bits} mapped {len(seen)} unique moves"

    return tables


_LC0_TO_FINN_PERM = build_lc0_to_finn_policy_tables()


def _untransform_planes_104(planes_104: np.ndarray, inv_bits: int) -> np.ndarray:
    """Invert D4 board canonicalization on a [104, 64] uint8 plane stack."""
    if inv_bits == 0:
        return planes_104
    grid = planes_104.reshape(104, 8, 8)
    if inv_bits & 4:
        grid = np.swapaxes(grid, 1, 2)
    if inv_bits & 2:
        grid = grid[:, ::-1, :]
    if inv_bits & 1:
        grid = grid[:, :, ::-1]
    return np.ascontiguousarray(grid).reshape(104, 64)


def decode_v6_chunk_bytes(
    raw: bytes,
    *,
    result_blend: float = 0.5,
    skip_transformed: bool = False,
    stride: int = 1,
) -> dict[str, np.ndarray]:
    """Decode raw uncompressed Lc0 V6TrainingData bytes into Finn training arrays.

    Returns dict with keys:
      planes: uint8 [N, 112, 64]
      wdl:    float32 [N, 3]
      policy: float32 [N, 1858] (remapped to Finn's exact policy index order)
      mlh:    float32 [N]
      weight: float32 [N]
    """
    n_total = len(raw) // V6_RECORD_BYTES
    if n_total == 0:
        return {
            "planes": np.zeros((0, 112, 64), dtype=np.uint8),
            "wdl": np.zeros((0, 3), dtype=np.float32),
            "policy": np.zeros((0, POLICY_SIZE), dtype=np.float32),
            "mlh": np.zeros((0,), dtype=np.float32),
            "weight": np.zeros((0,), dtype=np.float32),
        }

    planes_out: list[np.ndarray] = []
    wdl_out: list[tuple[float, float, float]] = []
    policy_out: list[np.ndarray] = []
    mlh_out: list[float] = []

    mv = memoryview(raw)
    step = max(1, stride)
    for i in range(0, n_total, step):
        off = i * V6_RECORD_BYTES
        ver, input_fmt = _V6_HEADER_STRUCT.unpack_from(mv, off)
        if ver != V6_VERSION:
            continue

        meta = _V6_META_STRUCT.unpack_from(mv, off + _V6_META_OFFSET)
        c_us_ooo, c_us_oo, c_them_ooo, c_them_oo = meta[0], meta[1], meta[2], meta[3]
        stm_or_ep, rule50, inv_info = meta[4], meta[5], meta[6]
        # Bit 6 indicates rescorer-deleted record.
        if inv_info & 0x40:
            continue

        inv_bits = inv_info & 0x07
        if skip_transformed and inv_bits != 0:
            continue
        # Only invert transforms where promotion slots remain canonical (inv_bits in 0..1)
        # or non-pawn-promotion boards; skip rare mirror/transpose records for clean parity.
        if inv_bits not in (0, 1):
            continue

        probs_raw = np.frombuffer(
            mv, dtype="<f4", count=POLICY_SIZE, offset=off + _V6_PROBS_OFFSET
        )
        valid_mask = np.isfinite(probs_raw) & (probs_raw > 0.0)
        if not np.any(valid_mask):
            continue
        probs_clean = np.where(valid_mask, probs_raw, 0.0).astype(np.float32, copy=False)
        prob_sum = float(probs_clean.sum())
        if prob_sum <= 1e-6:
            continue
        probs_clean = probs_clean / prob_sum

        # Remap Lc0 1858 policy vector -> Finn 1858 policy vector.
        finn_pol = np.zeros(POLICY_SIZE, dtype=np.float32)
        finn_pol[_LC0_TO_FINN_PERM[inv_bits]] = probs_clean

        # Unpack 104 reversed-bitboard planes -> [104, 64] uint8.
        plane_bytes = np.frombuffer(
            mv, dtype=np.uint8, count=104 * 8, offset=off + _V6_PLANES_OFFSET
        )
        p104 = np.unpackbits(plane_bytes, bitorder="big").reshape(104, 64)
        p104 = _untransform_planes_104(p104, inv_bits)

        full_planes = np.zeros((112, 64), dtype=np.uint8)
        full_planes[:104] = p104
        if c_us_ooo:
            full_planes[104].fill(1)
        if c_us_oo:
            full_planes[105].fill(1)
        if c_them_ooo:
            full_planes[106].fill(1)
        if c_them_oo:
            full_planes[107].fill(1)
        is_black = bool(inv_info & 0x80) if input_fmt >= 3 else bool(stm_or_ep)
        if is_black:
            full_planes[108].fill(1)
        full_planes[109].fill(min(rule50, 255))
        full_planes[111].fill(1)

        # Blend MCTS best_q/best_d with game outcome result_q/result_d.
        best_q, best_d = float(meta[9]), float(meta[11])
        plies_left = float(meta[14])
        res_q, res_d = float(meta[15]), float(meta[16])
        if not (math.isfinite(best_q) and math.isfinite(best_d)):
            best_q, best_d = res_q, res_d
        if not (math.isfinite(res_q) and math.isfinite(res_d)):
            res_q, res_d = best_q, best_d
        q = (1.0 - result_blend) * best_q + result_blend * res_q
        d = (1.0 - result_blend) * best_d + result_blend * res_d
        d = max(0.0, min(1.0, d))
        w = max(0.0, min(1.0, 0.5 * (1.0 - d + q)))
        l = max(0.0, min(1.0, 0.5 * (1.0 - d - q)))
        wdl_sum = w + d + l
        if wdl_sum <= 1e-6:
            w, d, l = 0.0, 1.0, 0.0
        else:
            w, d, l = w / wdl_sum, d / wdl_sum, l / wdl_sum

        mlh = max(0.0, min(200.0, plies_left if math.isfinite(plies_left) else 20.0))

        planes_out.append(full_planes)
        wdl_out.append((w, d, l))
        policy_out.append(finn_pol)
        mlh_out.append(mlh)

    if not planes_out:
        return {
            "planes": np.zeros((0, 112, 64), dtype=np.uint8),
            "wdl": np.zeros((0, 3), dtype=np.float32),
            "policy": np.zeros((0, POLICY_SIZE), dtype=np.float32),
            "mlh": np.zeros((0,), dtype=np.float32),
            "weight": np.zeros((0,), dtype=np.float32),
        }

    return {
        "planes": np.stack(planes_out, axis=0),
        "wdl": np.asarray(wdl_out, dtype=np.float32),
        "policy": np.stack(policy_out, axis=0),
        "mlh": np.asarray(mlh_out, dtype=np.float32),
        "weight": np.ones(len(planes_out), dtype=np.float32),
    }


def pack_sparse_policy(
    dense_policy: np.ndarray, top_k: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Compress dense [N, 1858] soft policy into normalized Top-K (int16 idx, float16 prob)."""
    n = int(dense_policy.shape[0])
    k = max(1, min(int(top_k), POLICY_SIZE))
    if n == 0:
        return (
            np.zeros((0, k), dtype=np.int16),
            np.zeros((0, k), dtype=np.float16),
        )
    part_idx = np.argpartition(dense_policy, -k, axis=-1)[:, -k:]
    part_vals = np.take_along_axis(dense_policy, part_idx, axis=-1)
    order = np.argsort(-part_vals, axis=-1)
    top_idx = np.take_along_axis(part_idx, order, axis=-1)
    top_vals = np.take_along_axis(part_vals, order, axis=-1).astype(np.float32, copy=False)
    top_vals = np.where(top_vals > 0.0, top_vals, 0.0)
    sums = top_vals.sum(axis=-1, keepdims=True)
    top_vals = np.where(sums > 1e-6, top_vals / np.maximum(sums, 1e-6), 0.0)
    top_idx = np.where(top_vals > 0.0, top_idx, 0)
    return top_idx.astype(np.int16), top_vals.astype(np.float16)


def _decode_v6_gz_worker(
    args: tuple[bytes, float, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    gz_bytes, result_blend, stride, sparse_top_k = args
    raw = gzip.decompress(gz_bytes)
    dec = decode_v6_chunk_bytes(raw, result_blend=result_blend, stride=stride)
    if sparse_top_k > 0:
        pol_idx, pol_prob = pack_sparse_policy(dec["policy"], top_k=sparse_top_k)
        return dec["planes"], dec["wdl"], pol_idx, pol_prob, dec["mlh"]
    return dec["planes"], dec["wdl"], dec["policy"], None, dec["mlh"]


BITPACK_BINARY_PLANES = 108


def pack_planes_bitpacked(planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack binary planes [N, 108, 64] into [N, 108, 8] uint8 bits plus [N, 4, 64] uint8 tail."""
    arr = np.asarray(planes, dtype=np.uint8)
    bits = np.packbits(arr[:, :BITPACK_BINARY_PLANES, :], axis=-1, bitorder="big")
    tail = np.ascontiguousarray(arr[:, BITPACK_BINARY_PLANES:, :])
    return bits, tail


def convert_lc0_v6_sources_to_npz(
    sources: Sequence[Path],
    out_dir: Path,
    *,
    max_positions: int = 200_000,
    shard_size: int = 50_000,
    stride: int = 2,
    result_blend: float = 0.5,
    sparse_top_k: int = 0,
    workers: int = 1,
    bitpack: bool = False,
) -> dict[str, int]:
    """Stream Lc0 V6 .tar or .gz files into compact .npz shards for train_transformer.py."""
    out_dir.mkdir(parents=True, exist_ok=True)
    buf_planes: list[np.ndarray] = []
    buf_wdl: list[np.ndarray] = []
    buf_pol: list[np.ndarray] = []
    buf_pol_prob: list[np.ndarray] = []
    buf_mlh: list[np.ndarray] = []
    buf_count = 0
    total_written = 0
    shards_written = 0

    def flush_shard(force: bool = False) -> None:
        nonlocal buf_count, total_written, shards_written
        if buf_count == 0 or (not force and buf_count < shard_size):
            return
        planes_all = np.concatenate(buf_planes, axis=0)
        wdl_all = np.concatenate(buf_wdl, axis=0)
        pol_all = np.concatenate(buf_pol, axis=0)
        mlh_all = np.concatenate(buf_mlh, axis=0)
        prob_all = np.concatenate(buf_pol_prob, axis=0) if sparse_top_k > 0 else None

        buf_planes.clear()
        buf_wdl.clear()
        buf_pol.clear()
        buf_pol_prob.clear()
        buf_mlh.clear()

        offset = 0
        total_buf = int(mlh_all.shape[0])
        while offset < total_buf:
            rem = total_buf - offset
            if not force and rem < shard_size:
                break
            take = min(shard_size, rem)
            end = offset + take
            shard_path = out_dir / f"lc0_v6_shard_{shards_written:04d}.npz"
            payload: dict[str, np.ndarray] = {
                "wdl": wdl_all[offset:end],
                "mlh": mlh_all[offset:end],
                "weight": np.ones(take, dtype=np.float32),
            }
            if bitpack:
                p_bits, p_tail = pack_planes_bitpacked(planes_all[offset:end])
                payload["planes_bits"] = p_bits
                payload["planes_tail"] = p_tail
            else:
                payload["planes"] = planes_all[offset:end]
            if sparse_top_k > 0 and prob_all is not None:
                payload["policy_idx"] = pol_all[offset:end]
                payload["policy_prob"] = prob_all[offset:end]
            else:
                payload["policy"] = pol_all[offset:end]
            np.savez(shard_path, **payload)
            total_written += take
            shards_written += 1
            offset = end

        if offset < total_buf:
            buf_planes.append(planes_all[offset:])
            buf_wdl.append(wdl_all[offset:])
            buf_pol.append(pol_all[offset:])
            if sparse_top_k > 0 and prob_all is not None:
                buf_pol_prob.append(prob_all[offset:])
            buf_mlh.append(mlh_all[offset:])
            buf_count = total_buf - offset
        else:
            buf_count = 0

    def append_decoded(
        planes: np.ndarray,
        wdl: np.ndarray,
        pol: np.ndarray,
        pol_prob: np.ndarray | None,
        mlh: np.ndarray,
    ) -> None:
        nonlocal buf_count
        n = int(mlh.shape[0])
        if n == 0:
            return
        rem = max_positions - (total_written + buf_count)
        if rem <= 0:
            return
        if n > rem:
            planes = planes[:rem]
            wdl = wdl[:rem]
            pol = pol[:rem]
            if pol_prob is not None:
                pol_prob = pol_prob[:rem]
            mlh = mlh[:rem]
            n = rem
        buf_planes.append(planes)
        buf_wdl.append(wdl)
        buf_pol.append(pol)
        if pol_prob is not None:
            buf_pol_prob.append(pol_prob)
        buf_mlh.append(mlh)
        buf_count += n
        if buf_count >= shard_size:
            flush_shard(force=False)

    def _iter_gz_payloads() -> Any:
        for src in sources:
            if src.suffix == ".tar" or src.name.endswith(".tar"):
                with tarfile.open(src, "r") as tf:
                    for member in tf:
                        if not member.isfile() or not member.name.endswith(".gz"):
                            continue
                        fh = tf.extractfile(member)
                        if fh is not None:
                            yield fh.read()
            elif src.suffix == ".gz":
                yield src.read_bytes()

    if workers > 1:
        batch_cap = max(32, workers * 16)
        pending: list[tuple[bytes, float, int, int]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for gz_bytes in _iter_gz_payloads():
                if total_written + buf_count >= max_positions:
                    break
                pending.append((gz_bytes, result_blend, stride, sparse_top_k))
                if len(pending) >= batch_cap:
                    for res in pool.map(_decode_v6_gz_worker, pending, chunksize=4):
                        append_decoded(*res)
                        if total_written + buf_count >= max_positions:
                            break
                    pending.clear()
            if pending and total_written + buf_count < max_positions:
                for res in pool.map(_decode_v6_gz_worker, pending, chunksize=4):
                    append_decoded(*res)
                    if total_written + buf_count >= max_positions:
                        break
    else:
        for gz_bytes in _iter_gz_payloads():
            if total_written + buf_count >= max_positions:
                break
            append_decoded(*_decode_v6_gz_worker((gz_bytes, result_blend, stride, sparse_top_k)))

    flush_shard(force=True)
    return {"positions": total_written, "shards": shards_written}


def cp_to_wdl_triplet(cp: float) -> tuple[float, float, float]:
    """Convert side-to-move centipawns to a calibrated (W, D, L) target triplet."""
    clipped = max(-2000.0, min(2000.0, cp))
    win_prob = 1.0 / (1.0 + math.exp(-clipped / 280.0))
    draw_prob = 0.35 * math.exp(-((clipped / 260.0) ** 2))
    rem = max(0.0, 1.0 - draw_prob)
    return (rem * win_prob, draw_prob, rem * (1.0 - win_prob))


def _is_quiet_position(fen: str, best_move_uci: str) -> bool:
    """Return True if side-to-move is not in check and best_move_uci is neither a capture nor promotion."""
    parts = fen.strip().split()
    if len(parts) < 2:
        return False
    if best_move_uci:
        if len(best_move_uci) == 5:
            return False
        if len(best_move_uci) < 4:
            return False
        src_f = ord(best_move_uci[0]) - ord("a")
        src_r = ord(best_move_uci[1]) - ord("1")
        dst_f = ord(best_move_uci[2]) - ord("a")
        dst_r = ord(best_move_uci[3]) - ord("1")
        if not (0 <= src_f < 8 and 0 <= src_r < 8 and 0 <= dst_f < 8 and 0 <= dst_r < 8):
            return False
    else:
        src_f = src_r = dst_f = dst_r = -1

    ranks = parts[0].split("/")
    if len(ranks) != 8:
        return False
    board: dict[int, tuple[int, int]] = {}
    color_bb = [0, 0]
    piece_bb = [0, 0, 0, 0, 0, 0]
    piece_map = {
        "P": (0, 0), "N": (0, 1), "B": (0, 2), "R": (0, 3), "Q": (0, 4), "K": (0, 5),
        "p": (1, 0), "n": (1, 1), "b": (1, 2), "r": (1, 3), "q": (1, 4), "k": (1, 5),
    }
    for fen_r, rstr in enumerate(ranks):
        r = 7 - fen_r
        f = 0
        for ch in rstr:
            if "1" <= ch <= "8":
                f += ord(ch) - ord("0")
            elif ch in piece_map:
                c, p = piece_map[ch]
                sq = (r << 3) | f
                board[sq] = (c, p)
                bit = 1 << sq
                color_bb[c] |= bit
                piece_bb[p] |= bit
                f += 1
            else:
                return False

    stm = 1 if parts[1] == "b" else 0
    if src_f >= 0:
        src_sq = (src_r << 3) | src_f
        dst_sq = (dst_r << 3) | dst_f
        if dst_sq in board:
            return False
        src_piece = board.get(src_sq)
        if src_piece is not None and src_piece[1] == 0 and src_f != dst_f:
            # Diagonal pawn move onto empty square is en passant capture.
            return False

    # Reject in-check positions for static NNUE training.
    king_bb = color_bb[stm] & piece_bb[5]
    if king_bb == 0:
        return False
    ksq = (king_bb & -king_bb).bit_length() - 1
    kr, kf = ksq >> 3, ksq & 7
    opp = 1 - stm
    occ = color_bb[0] | color_bb[1]

    # Opponent pawn check.
    pawn_r = kr + (1 if stm == 0 else -1)
    if 0 <= pawn_r < 8:
        for df in (-1, 1):
            pf_i = kf + df
            if 0 <= pf_i < 8 and board.get((pawn_r << 3) | pf_i) == (opp, 0):
                return False
    # Opponent knight check.
    for dr, df in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
        nr, nf = kr + dr, kf + df
        if 0 <= nr < 8 and 0 <= nf < 8 and board.get((nr << 3) | nf) == (opp, 1):
            return False
    # Opponent king adjacency.
    for dr in (-1, 0, 1):
        for df in (-1, 0, 1):
            if dr == 0 and df == 0:
                continue
            nr, nf = kr + dr, kf + df
            if 0 <= nr < 8 and 0 <= nf < 8 and board.get((nr << 3) | nf) == (opp, 5):
                return False
    # Opponent slider checks.
    for dirs, slider_pieces in (
        (((-1, -1), (-1, 1), (1, -1), (1, 1)), (2, 4)),
        (((-1, 0), (1, 0), (0, -1), (0, 1)), (3, 4)),
    ):
        for dr, df in dirs:
            nr, nf = kr + dr, kf + df
            while 0 <= nr < 8 and 0 <= nf < 8:
                sq = (nr << 3) | nf
                if occ & (1 << sq):
                    occ_p = board.get(sq)
                    if occ_p is not None and occ_p[0] == opp and occ_p[1] in slider_pieces:
                        return False
                    break
                nr += dr
                nf += df
    return True


def _ingest_row_group_worker(
    args: tuple[str, int, int, int, int, bool, bool, str | None, str],
) -> dict[str, Any]:
    """Process one Parquet row group independently, writing Transformer shards directly to disk."""
    import pyarrow.parquet as pq

    ppath_str, rg_idx, rg_num, quota, min_depth, want_nnue, quiet_nnue_only, tf_dir_str, nnue_arch = args
    extract_fn = extract_fen_features_v5 if nnue_arch == "v5" else extract_fen_features
    pf = pq.ParquetFile(ppath_str)
    cols = [c for c in ("fen", "cp", "mate", "depth", "line") if c in pf.schema.names]

    w_indices: list[int] = []
    w_lens: list[int] = []
    b_indices: list[int] = []
    b_lens: list[int] = []
    stms: list[int] = []
    cps: list[float] = []

    tf_planes: list[np.ndarray] = []
    tf_wdl: list[tuple[float, float, float]] = []
    tf_pol: list[int] = []
    tf_mlh: list[float] = []

    kept = 0
    cur_fen: str | None = None
    cur_best_stm_cp = -1e9
    cur_best_mlh = 30.0
    cur_best_move = ""
    cur_is_black = False

    def emit() -> None:
        nonlocal kept
        if cur_fen is None or kept >= quota:
            return
        if want_nnue:
            is_quiet = (
                (not quiet_nnue_only)
                or (abs(cur_best_stm_cp) < 2500.0 and _is_quiet_position(cur_fen, cur_best_move))
            )
            if is_quiet:
                wf, bf, stm = extract_fn(cur_fen)
                w_indices.extend(wf)
                w_lens.append(len(wf))
                b_indices.extend(bf)
                b_lens.append(len(bf))
                stms.append(stm)
                cps.append(cur_best_stm_cp)
        if tf_dir_str is not None and cur_best_move:
            pol_idx = uci_to_policy_index(cur_best_move, black_to_move=cur_is_black)
            if pol_idx is not None and 0 <= pol_idx < POLICY_SIZE:
                planes_arr, _ = encode_fen_planes(cur_fen)
                tf_planes.append(planes_arr)
                tf_wdl.append(cp_to_wdl_triplet(cur_best_stm_cp))
                tf_pol.append(pol_idx)
                tf_mlh.append(cur_best_mlh)
        kept += 1

    for batch in pf.iter_batches(batch_size=8192, row_groups=[rg_idx], columns=cols):
        if kept >= quota:
            break
        rows = batch.to_pydict()
        fens = rows["fen"]
        cp_col = rows.get("cp", [None] * len(fens))
        mate_col = rows.get("mate", [None] * len(fens))
        depth_col = rows.get("depth", [min_depth] * len(fens))
        line_col = rows.get("line", [""] * len(fens))

        for fen, cp_val, mate_val, depth_val, line_val in zip(
            fens, cp_col, mate_col, depth_col, line_col
        ):
            if kept >= quota:
                break
            if depth_val is not None and int(depth_val) < min_depth:
                continue
            parts = fen.split()
            if len(parts) < 2:
                continue
            is_black = parts[1] == "b"
            if mate_val is not None:
                m_int = int(mate_val)
                white_cp = 3000.0 if m_int > 0 else -3000.0
                est_mlh = min(60.0, float(abs(m_int) * 2))
            elif cp_val is not None:
                white_cp = float(cp_val)
                est_mlh = 30.0
            else:
                continue
            stm_cp = -white_cp if is_black else white_cp
            first_mv = ""
            if line_val:
                tok = str(line_val).strip().split()[0]
                if 4 <= len(tok) <= 5:
                    first_mv = tok

            if fen != cur_fen:
                emit()
                if kept >= quota:
                    cur_fen = None
                    break
                cur_fen = fen
                cur_best_stm_cp = stm_cp
                cur_best_mlh = est_mlh
                cur_best_move = first_mv
                cur_is_black = is_black
            elif stm_cp > cur_best_stm_cp or (not cur_best_move and first_mv):
                cur_best_stm_cp = stm_cp
                cur_best_mlh = est_mlh
                if first_mv:
                    cur_best_move = first_mv

    emit()

    tf_shards = 0
    if tf_dir_str is not None and tf_planes:
        out_p = Path(tf_dir_str) / f"lichess_sf_rg_{rg_num:04d}.npz"
        np.savez(
            out_p,
            planes=np.stack(tf_planes, axis=0),
            wdl=np.asarray(tf_wdl, dtype=np.float32),
            policy=np.asarray(tf_pol, dtype=np.int64),
            mlh=np.asarray(tf_mlh, dtype=np.float32),
            weight=np.ones(len(tf_mlh), dtype=np.float32),
        )
        tf_shards = 1

    res: dict[str, Any] = {"kept": kept, "tf_shards": tf_shards, "nnue_kept": len(stms)}
    if want_nnue:
        res["w_indices"] = np.asarray(w_indices, dtype=np.int16)
        res["w_lens"] = np.asarray(w_lens, dtype=np.int32)
        res["b_indices"] = np.asarray(b_indices, dtype=np.int16)
        res["b_lens"] = np.asarray(b_lens, dtype=np.int32)
        res["stm"] = np.asarray(stms, dtype=np.uint8)
        res["cp"] = np.asarray(cps, dtype=np.float32)
    return res


def convert_lichess_parquet_to_shards(
    parquet_paths: Sequence[Path],
    *,
    nnue_out_npz: Path | None = None,
    transformer_out_dir: Path | None = None,
    max_positions: int = 500_000,
    min_depth: int = 16,
    shard_size: int = 50_000,
    quiet_nnue_only: bool = True,
    nnue_arch: str = "v4",
    workers: int = 1,
) -> dict[str, int]:
    """Convert HuggingFace Lichess/chess-position-evaluations Parquet files to NNUE and/or Transformer shards."""
    import pyarrow.parquet as pq

    if nnue_arch not in ("v4", "v5"):
        raise ValueError(f"unsupported nnue_arch {nnue_arch!r}; expected 'v4' or 'v5'")

    rg_plan: list[tuple[Path, int]] = []
    for ppath in parquet_paths:
        pf = pq.ParquetFile(ppath)
        for rg_idx in range(pf.num_row_groups):
            rg_plan.append((ppath, rg_idx))

    total_rgs = max(1, len(rg_plan))
    per_rg_quota = max(1, (max_positions + total_rgs - 1) // total_rgs)

    if workers > 1 and len(rg_plan) > 1:
        if transformer_out_dir is not None:
            transformer_out_dir.mkdir(parents=True, exist_ok=True)
        tasks = []
        remaining = max_positions
        for rg_num, (ppath, rg_idx) in enumerate(rg_plan):
            q = min(remaining, per_rg_quota)
            if q <= 0:
                break
            remaining -= q
            tasks.append(
                (
                    str(ppath),
                    rg_idx,
                    rg_num,
                    q,
                    min_depth,
                    nnue_out_npz is not None,
                    quiet_nnue_only,
                    str(transformer_out_dir) if transformer_out_dir is not None else None,
                    nnue_arch,
                )
            )
        w_parts: list[np.ndarray] = []
        w_len_parts: list[np.ndarray] = []
        b_parts: list[np.ndarray] = []
        b_len_parts: list[np.ndarray] = []
        stm_parts: list[np.ndarray] = []
        cp_parts: list[np.ndarray] = []
        total_kept = 0
        total_nnue = 0
        total_shards = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for r in pool.map(_ingest_row_group_worker, tasks):
                total_kept += int(r["kept"])
                total_nnue += int(r["nnue_kept"])
                total_shards += int(r["tf_shards"])
                if nnue_out_npz is not None and r["nnue_kept"] > 0:
                    w_parts.append(r["w_indices"])
                    w_len_parts.append(r["w_lens"])
                    b_parts.append(r["b_indices"])
                    b_len_parts.append(r["b_lens"])
                    stm_parts.append(r["stm"])
                    cp_parts.append(r["cp"])
        if nnue_out_npz is not None:
            nnue_out_npz.parent.mkdir(parents=True, exist_ok=True)
            w_idx_arr = np.concatenate(w_parts) if w_parts else np.empty(0, dtype=np.int16)
            b_idx_arr = np.concatenate(b_parts) if b_parts else np.empty(0, dtype=np.int16)
            w_lens_all = np.concatenate(w_len_parts) if w_len_parts else np.empty(0, dtype=np.int32)
            b_lens_all = np.concatenate(b_len_parts) if b_len_parts else np.empty(0, dtype=np.int32)
            w_off = np.empty(len(w_lens_all) + 1, dtype=np.int64)
            b_off = np.empty(len(b_lens_all) + 1, dtype=np.int64)
            w_off[0] = 0
            b_off[0] = 0
            if len(w_lens_all) > 0:
                np.cumsum(w_lens_all, out=w_off[1:])
                np.cumsum(b_lens_all, out=b_off[1:])
            payload: dict[str, np.ndarray] = {
                "w_indices": w_idx_arr,
                "w_offsets": w_off,
                "b_indices": b_idx_arr,
                "b_offsets": b_off,
                "stm": np.concatenate(stm_parts) if stm_parts else np.empty(0, dtype=np.uint8),
                "cp": np.concatenate(cp_parts) if cp_parts else np.empty(0, dtype=np.float32),
            }
            if nnue_arch == "v5":
                payload["feature_version"] = np.int32(5)
            np.savez(nnue_out_npz, **payload)
        return {"positions": total_kept, "nnue_positions": total_nnue, "transformer_shards": total_shards}

    w_indices: list[int] = []
    w_offsets: list[int] = [0]
    b_indices: list[int] = []
    b_offsets: list[int] = [0]
    stms: list[int] = []
    cps: list[float] = []

    tf_planes: list[np.ndarray] = []
    tf_wdl: list[tuple[float, float, float]] = []
    tf_pol: list[int] = []
    tf_mlh: list[float] = []
    tf_shards = 0

    if transformer_out_dir is not None:
        transformer_out_dir.mkdir(parents=True, exist_ok=True)

    def flush_tf() -> None:
        nonlocal tf_shards
        if transformer_out_dir is None or not tf_planes:
            return
        out_p = transformer_out_dir / f"lichess_sf_shard_{tf_shards:04d}.npz"
        np.savez(
            out_p,
            planes=np.stack(tf_planes, axis=0),
            wdl=np.asarray(tf_wdl, dtype=np.float32),
            policy=np.asarray(tf_pol, dtype=np.int64),
            mlh=np.asarray(tf_mlh, dtype=np.float32),
            weight=np.ones(len(tf_mlh), dtype=np.float32),
        )
        tf_shards += 1
        tf_planes.clear()
        tf_wdl.clear()
        tf_pol.clear()
        tf_mlh.clear()

    kept = 0
    nnue_kept = 0
    cur_fen: str | None = None
    cur_best_stm_cp = -1e9
    cur_best_mlh = 30.0
    cur_best_move = ""
    cur_is_black = False

    extract_fn = extract_fen_features_v5 if nnue_arch == "v5" else extract_fen_features

    def emit_unique_position(limit: int) -> None:
        nonlocal kept, nnue_kept
        if cur_fen is None or kept >= limit:
            return
        if nnue_out_npz is not None:
            is_quiet = (
                (not quiet_nnue_only)
                or (abs(cur_best_stm_cp) < 2500.0 and _is_quiet_position(cur_fen, cur_best_move))
            )
            if is_quiet:
                wf, bf, stm = extract_fn(cur_fen)
                w_indices.extend(wf)
                w_offsets.append(len(w_indices))
                b_indices.extend(bf)
                b_offsets.append(len(b_indices))
                stms.append(stm)
                cps.append(cur_best_stm_cp)
                nnue_kept += 1

        if transformer_out_dir is not None and cur_best_move:
            pol_idx = uci_to_policy_index(cur_best_move, black_to_move=cur_is_black)
            if pol_idx is not None and 0 <= pol_idx < POLICY_SIZE:
                planes_arr, _ = encode_fen_planes(cur_fen)
                tf_planes.append(planes_arr)
                tf_wdl.append(cp_to_wdl_triplet(cur_best_stm_cp))
                tf_pol.append(pol_idx)
                tf_mlh.append(cur_best_mlh)
                if len(tf_planes) >= shard_size:
                    flush_tf()

        kept += 1

    pf_cache: dict[Path, Any] = {}

    for rg_num, (ppath, rg_idx) in enumerate(rg_plan):
        if kept >= max_positions:
            break
        rg_target = min(max_positions, kept + per_rg_quota) if total_rgs > 1 else max_positions
        if rg_num == total_rgs - 1:
            rg_target = max_positions

        pf = pf_cache.get(ppath)
        if pf is None:
            pf = pq.ParquetFile(ppath)
            pf_cache[ppath] = pf
        cols = [c for c in ("fen", "cp", "mate", "depth", "line") if c in pf.schema.names]
        cur_fen = None
        for batch in pf.iter_batches(batch_size=8192, row_groups=[rg_idx], columns=cols):
            if kept >= rg_target:
                break
            rows = batch.to_pydict()
            fens = rows["fen"]
            cp_col = rows.get("cp", [None] * len(fens))
            mate_col = rows.get("mate", [None] * len(fens))
            depth_col = rows.get("depth", [min_depth] * len(fens))
            line_col = rows.get("line", [""] * len(fens))

            for fen, cp_val, mate_val, depth_val, line_val in zip(
                fens, cp_col, mate_col, depth_col, line_col
            ):
                if kept >= rg_target:
                    break
                if depth_val is not None and int(depth_val) < min_depth:
                    continue
                parts = fen.split()
                if len(parts) < 2:
                    continue
                is_black = parts[1] == "b"
                if mate_val is not None:
                    m_int = int(mate_val)
                    white_cp = 3000.0 if m_int > 0 else -3000.0
                    est_mlh = min(60.0, float(abs(m_int) * 2))
                elif cp_val is not None:
                    white_cp = float(cp_val)
                    est_mlh = 30.0
                else:
                    continue
                stm_cp = -white_cp if is_black else white_cp
                first_mv = ""
                if line_val:
                    tok = str(line_val).strip().split()[0]
                    if 4 <= len(tok) <= 5:
                        first_mv = tok

                if fen != cur_fen:
                    emit_unique_position(rg_target)
                    if kept >= rg_target:
                        cur_fen = None
                        break
                    cur_fen = fen
                    cur_best_stm_cp = stm_cp
                    cur_best_mlh = est_mlh
                    cur_best_move = first_mv
                    cur_is_black = is_black
                elif stm_cp > cur_best_stm_cp or (not cur_best_move and first_mv):
                    cur_best_stm_cp = stm_cp
                    cur_best_mlh = est_mlh
                    if first_mv:
                        cur_best_move = first_mv

        emit_unique_position(rg_target)
        cur_fen = None

    flush_tf()
    if nnue_out_npz is not None:
        nnue_out_npz.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "w_indices": np.asarray(w_indices, dtype=np.int16),
            "w_offsets": np.asarray(w_offsets, dtype=np.int64),
            "b_indices": np.asarray(b_indices, dtype=np.int16),
            "b_offsets": np.asarray(b_offsets, dtype=np.int64),
            "stm": np.asarray(stms, dtype=np.uint8),
            "cp": np.asarray(cps, dtype=np.float32),
        }
        if nnue_arch == "v5":
            payload["feature_version"] = np.int32(5)
        np.savez(nnue_out_npz, **payload)

    return {"positions": kept, "nnue_positions": nnue_kept, "transformer_shards": tf_shards}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert Lc0 V6 or Lichess Parquet into Finn shards.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_v6 = sub.add_parser("lc0-v6", help="Convert Lc0 V6 .tar/.gz chunks into Transformer .npz shards")
    p_v6.add_argument("--input", type=Path, nargs="+", required=True)
    p_v6.add_argument("--out-dir", type=Path, required=True)
    p_v6.add_argument("--max-positions", type=int, default=200_000)
    p_v6.add_argument("--shard-size", type=int, default=50_000)
    p_v6.add_argument("--stride", type=int, default=2)
    p_v6.add_argument("--result-blend", type=float, default=0.5)
    p_v6.add_argument("--sparse-top-k", type=int, default=32)
    p_v6.add_argument("--workers", type=int, default=1)
    p_v6.add_argument("--bitpack", action="store_true", help="Bitpack binary planes (6.4x smaller shards)")

    p_li = sub.add_parser("lichess", help="Convert Lichess Stockfish Parquet into NNUE/Transformer shards")
    p_li.add_argument("--input", type=Path, nargs="+", required=True)
    p_li.add_argument("--nnue-out", type=Path, default=None)
    p_li.add_argument("--transformer-out", type=Path, default=None)
    p_li.add_argument("--max-positions", type=int, default=500_000)
    p_li.add_argument("--min-depth", type=int, default=16)
    p_li.add_argument("--nnue-arch", choices=("v4", "v5"), default="v4")
    p_li.add_argument("--workers", type=int, default=1)

    args = parser.parse_args(argv)
    if args.cmd == "lc0-v6":
        summary = convert_lc0_v6_sources_to_npz(
            args.input,
            args.out_dir,
            max_positions=args.max_positions,
            shard_size=args.shard_size,
            stride=args.stride,
            result_blend=args.result_blend,
            sparse_top_k=args.sparse_top_k,
            workers=args.workers,
            bitpack=args.bitpack,
        )
    else:
        summary = convert_lichess_parquet_to_shards(
            args.input,
            nnue_out_npz=args.nnue_out,
            transformer_out_dir=args.transformer_out,
            max_positions=args.max_positions,
            min_depth=args.min_depth,
            nnue_arch=args.nnue_arch,
            workers=args.workers,
        )
    print(f"data_ingest summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

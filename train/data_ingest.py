#!/usr/bin/env python3
"""Bit-exact ingestion of open Lc0 V6 chunks and Lichess Stockfish Parquet into Finn shards."""

from __future__ import annotations

import argparse
import gzip
import math
import struct
import tarfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from train.co_train import encode_fen_planes, uci_to_policy_index
from train.models.looped_smolgen import BOARD_SQUARES, POLICY_SIZE
from train.train_nnue import extract_fen_features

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


def convert_lc0_v6_sources_to_npz(
    sources: Sequence[Path],
    out_dir: Path,
    *,
    max_positions: int = 200_000,
    shard_size: int = 50_000,
    stride: int = 2,
    result_blend: float = 0.5,
) -> dict[str, int]:
    """Stream Lc0 V6 .tar or .gz files into compact .npz shards for train_transformer.py."""
    out_dir.mkdir(parents=True, exist_ok=True)
    buf_planes: list[np.ndarray] = []
    buf_wdl: list[np.ndarray] = []
    buf_pol: list[np.ndarray] = []
    buf_mlh: list[np.ndarray] = []
    buf_count = 0
    total_written = 0
    shards_written = 0

    def flush_shard() -> None:
        nonlocal buf_count, total_written, shards_written
        if buf_count == 0:
            return
        planes = np.concatenate(buf_planes, axis=0)[:shard_size]
        wdl = np.concatenate(buf_wdl, axis=0)[:shard_size]
        pol = np.concatenate(buf_pol, axis=0)[:shard_size]
        mlh = np.concatenate(buf_mlh, axis=0)[:shard_size]
        shard_path = out_dir / f"lc0_v6_shard_{shards_written:04d}.npz"
        np.savez(
            shard_path,
            planes=planes,
            wdl=wdl,
            policy=pol,
            mlh=mlh,
            weight=np.ones(len(mlh), dtype=np.float32),
        )
        total_written += len(mlh)
        shards_written += 1
        buf_planes.clear()
        buf_wdl.clear()
        buf_pol.clear()
        buf_mlh.clear()
        buf_count = 0

    def consume_gz_bytes(gz_bytes: bytes) -> None:
        nonlocal buf_count
        raw = gzip.decompress(gz_bytes)
        decoded = decode_v6_chunk_bytes(raw, result_blend=result_blend, stride=stride)
        n = int(decoded["mlh"].shape[0])
        if n == 0:
            return
        rem = max_positions - (total_written + buf_count)
        if rem <= 0:
            return
        if n > rem:
            for k in ("planes", "wdl", "policy", "mlh"):
                decoded[k] = decoded[k][:rem]
            n = rem
        buf_planes.append(decoded["planes"])
        buf_wdl.append(decoded["wdl"])
        buf_pol.append(decoded["policy"])
        buf_mlh.append(decoded["mlh"])
        buf_count += n
        if buf_count >= shard_size:
            flush_shard()

    for src in sources:
        if total_written + buf_count >= max_positions:
            break
        if src.suffix == ".tar" or src.name.endswith(".tar"):
            with tarfile.open(src, "r") as tf:
                for member in tf:
                    if total_written + buf_count >= max_positions:
                        break
                    if not member.isfile() or not member.name.endswith(".gz"):
                        continue
                    fh = tf.extractfile(member)
                    if fh is not None:
                        consume_gz_bytes(fh.read())
        elif src.suffix == ".gz":
            consume_gz_bytes(src.read_bytes())

    flush_shard()
    return {"positions": total_written, "shards": shards_written}


def cp_to_wdl_triplet(cp: float) -> tuple[float, float, float]:
    """Convert side-to-move centipawns to a calibrated (W, D, L) target triplet."""
    clipped = max(-2000.0, min(2000.0, cp))
    win_prob = 1.0 / (1.0 + math.exp(-clipped / 280.0))
    draw_prob = 0.35 * math.exp(-((clipped / 260.0) ** 2))
    rem = max(0.0, 1.0 - draw_prob)
    return (rem * win_prob, draw_prob, rem * (1.0 - win_prob))


def convert_lichess_parquet_to_shards(
    parquet_paths: Sequence[Path],
    *,
    nnue_out_npz: Path | None = None,
    transformer_out_dir: Path | None = None,
    max_positions: int = 500_000,
    min_depth: int = 16,
    shard_size: int = 50_000,
) -> dict[str, int]:
    """Convert HuggingFace Lichess/chess-position-evaluations Parquet files to NNUE and/or Transformer shards."""
    import pyarrow.parquet as pq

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
    cur_fen: str | None = None
    cur_best_stm_cp = -1e9
    cur_best_mlh = 30.0
    cur_best_move = ""
    cur_is_black = False

    def emit_unique_position() -> None:
        nonlocal kept
        if cur_fen is None or kept >= max_positions:
            return
        if nnue_out_npz is not None:
            wf, bf, stm = extract_fen_features(cur_fen)
            w_indices.extend(wf)
            w_offsets.append(len(w_indices))
            b_indices.extend(bf)
            b_offsets.append(len(b_indices))
            stms.append(stm)
            cps.append(cur_best_stm_cp)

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

    for ppath in parquet_paths:
        if kept >= max_positions:
            break
        pf = pq.ParquetFile(ppath)
        cols = [c for c in ("fen", "cp", "mate", "depth", "line") if c in pf.schema.names]
        for batch in pf.iter_batches(batch_size=8192, columns=cols):
            if kept >= max_positions:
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
                if kept >= max_positions:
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
                    emit_unique_position()
                    if kept >= max_positions:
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

    emit_unique_position()
    flush_tf()
    if nnue_out_npz is not None:
        nnue_out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            nnue_out_npz,
            w_indices=np.asarray(w_indices, dtype=np.int16),
            w_offsets=np.asarray(w_offsets, dtype=np.int32),
            b_indices=np.asarray(b_indices, dtype=np.int16),
            b_offsets=np.asarray(b_offsets, dtype=np.int32),
            stm=np.asarray(stms, dtype=np.uint8),
            cp=np.asarray(cps, dtype=np.float32),
        )

    return {"positions": kept, "transformer_shards": tf_shards}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert Lc0 V6 or Lichess Parquet into Finn shards.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_v6 = sub.add_parser("lc0-v6", help="Convert Lc0 V6 .tar/.gz chunks into Transformer .npz shards")
    p_v6.add_argument("--input", type=Path, nargs="+", required=True)
    p_v6.add_argument("--out-dir", type=Path, required=True)
    p_v6.add_argument("--max-positions", type=int, default=200_000)
    p_v6.add_argument("--shard-size", type=int, default=50_000)
    p_v6.add_argument("--stride", type=int, default=2)

    p_li = sub.add_parser("lichess", help="Convert Lichess Stockfish Parquet into NNUE/Transformer shards")
    p_li.add_argument("--input", type=Path, nargs="+", required=True)
    p_li.add_argument("--nnue-out", type=Path, default=None)
    p_li.add_argument("--transformer-out", type=Path, default=None)
    p_li.add_argument("--max-positions", type=int, default=500_000)
    p_li.add_argument("--min-depth", type=int, default=16)

    args = parser.parse_args(argv)
    if args.cmd == "lc0-v6":
        summary = convert_lc0_v6_sources_to_npz(
            args.input,
            args.out_dir,
            max_positions=args.max_positions,
            shard_size=args.shard_size,
            stride=args.stride,
        )
    else:
        summary = convert_lichess_parquet_to_shards(
            args.input,
            nnue_out_npz=args.nnue_out,
            transformer_out_dir=args.transformer_out,
            max_positions=args.max_positions,
            min_depth=args.min_depth,
        )
    print(f"data_ingest summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

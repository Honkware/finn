"""Stage-2 bidirectional disagreement co-training flywheel (GPU Transformer <-> CPU AB/NNUE)."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from train.models.looped_smolgen import (
    BASE_POLICY_MOVES,
    BOARD_SQUARES,
    POLICY_SIZE,
    build_policy_index_tables,
)

_PIECE_TO_INDEX: dict[str, int] = {
    "p": 0,
    "n": 1,
    "b": 2,
    "r": 3,
    "q": 4,
    "k": 5,
}
_PROMO_TO_KIND: dict[str, int] = {"n": 0, "b": 1, "r": 2}
_POLICY_LOOKUP: dict[tuple[int, int, int | None], int] | None = None


@dataclass(slots=True, frozen=True)
class CoTrainConfig:
    base_weight: float = 1.0
    disagree_alpha: float = 4.0
    mate_bonus: float = 6.0
    max_weight: float = 20.0
    cp_scale: float = 410.0
    refutation_threshold: float = 0.25
    ab_refutation_blend: float = 0.75
    ab_quiet_blend: float = 0.25
    outcome_blend: float = 0.15
    refutation_policy_mass: float = 0.85


@dataclass(slots=True, frozen=True)
class DisagreementRecord:
    fen: str
    gpu_q: float
    ab_cp: float
    ab_is_mate: bool
    ab_best_move: str
    mcgs_wdl: tuple[float, float, float]
    mcgs_policy_top: tuple[tuple[str, float], ...]
    outcome: float


def _policy_lookup() -> dict[tuple[int, int, int | None], int]:
    global _POLICY_LOOKUP
    if _POLICY_LOOKUP is None:
        from_sq, to_sq, _, promo_kind = build_policy_index_tables()
        table: dict[tuple[int, int, int | None], int] = {}
        for idx in range(BASE_POLICY_MOVES):
            table[(from_sq[idx], to_sq[idx], None)] = idx
        for offset, kind in enumerate(promo_kind):
            idx = BASE_POLICY_MOVES + offset
            table[(from_sq[idx], to_sq[idx], kind)] = idx
        _POLICY_LOOKUP = table
    return _POLICY_LOOKUP


def _flip_rank(sq: int) -> int:
    return sq ^ 56


def encode_fen_planes(fen: str) -> tuple[np.ndarray, bool]:
    """Encode a FEN string into Finn's perspective-flipped [112, 64] uint8 planes."""
    parts = fen.strip().split()
    if len(parts) < 4:
        raise ValueError(f"invalid FEN (expected >= 4 fields): {fen!r}")

    board_str, side_str, castling_str = parts[0], parts[1], parts[2]
    halfmove = int(parts[4]) if len(parts) >= 5 and parts[4].isdigit() else 0
    black_to_move = side_str == "b"

    planes = np.zeros((112, BOARD_SQUARES), dtype=np.uint8)
    ranks = board_str.split("/")
    if len(ranks) != 8:
        raise ValueError(f"invalid FEN board ranks: {fen!r}")

    for fen_rank_idx, rank_str in enumerate(ranks):
        rank = 7 - fen_rank_idx
        file_idx = 0
        for ch in rank_str:
            if ch.isdigit():
                file_idx += int(ch)
                continue
            piece_idx = _PIECE_TO_INDEX.get(ch.lower())
            if piece_idx is None:
                raise ValueError(f"unexpected FEN piece {ch!r} in {fen!r}")
            is_white = ch.isupper()
            is_us = (not is_white) if black_to_move else is_white
            raw_sq = rank * 8 + file_idx
            sq = _flip_rank(raw_sq) if black_to_move else raw_sq
            plane_idx = (0 if is_us else 6) + piece_idx
            planes[plane_idx, sq] = 1
            file_idx += 1
        if file_idx != 8:
            raise ValueError(f"FEN rank {rank_str!r} has width {file_idx}, expected 8")

    if black_to_move:
        us_q, us_k = "q" in castling_str, "k" in castling_str
        them_q, them_k = "Q" in castling_str, "K" in castling_str
    else:
        us_q, us_k = "Q" in castling_str, "K" in castling_str
        them_q, them_k = "q" in castling_str, "k" in castling_str

    if us_q:
        planes[104, :] = 1
    if us_k:
        planes[105, :] = 1
    if them_q:
        planes[106, :] = 1
    if them_k:
        planes[107, :] = 1
    if black_to_move:
        planes[108, :] = 1
    planes[109, :] = min(255, max(0, halfmove))
    planes[111, :] = 1
    return planes, black_to_move


def encode_history_fens_planes(history_fens: Sequence[str]) -> tuple[np.ndarray, bool]:
    """Encode up to 8 chronological FENs into Finn's perspective-flipped [112, 64] uint8 planes."""
    if not history_fens:
        raise ValueError("history_fens must be non-empty")
    current_fen = history_fens[-1]
    planes, black_to_move = encode_fen_planes(current_fen)
    if len(history_fens) == 1:
        return planes, black_to_move

    max_plies = min(8, len(history_fens))
    # Build position repetition keys (board + side + castling + ep) matching Zobrist identity.
    keys = [" ".join(f.strip().split()[:4]) for f in history_fens]
    for t in range(max_plies):
        hist_idx = len(history_fens) - 1 - t
        base_plane = t * 13
        if t > 0:
            parts = history_fens[hist_idx].strip().split()
            if len(parts) < 2:
                continue
            ranks = parts[0].split("/")
            if len(ranks) != 8:
                continue
            for fen_rank_idx, rank_str in enumerate(ranks):
                rank = 7 - fen_rank_idx
                file_idx = 0
                for ch in rank_str:
                    if ch.isdigit():
                        file_idx += int(ch)
                        continue
                    piece_idx = _PIECE_TO_INDEX.get(ch.lower())
                    if piece_idx is None:
                        continue
                    is_white = ch.isupper()
                    is_us = (not is_white) if black_to_move else is_white
                    raw_sq = rank * 8 + file_idx
                    sq = _flip_rank(raw_sq) if black_to_move else raw_sq
                    planes[base_plane + (0 if is_us else 6) + piece_idx, sq] = 1
                    file_idx += 1
        if keys[hist_idx] in keys[:hist_idx]:
            planes[base_plane + 12, :] = 1
    return planes, black_to_move



def uci_to_policy_index(uci: str, black_to_move: bool) -> int | None:
    """Map a UCI move string (e.g. 'e2e4', 'a7a8n') to its canonical 0..1857 policy index."""
    move = uci.strip().lower()
    if len(move) not in (4, 5):
        return None
    f0 = ord(move[0]) - ord("a")
    r0 = ord(move[1]) - ord("1")
    f1 = ord(move[2]) - ord("a")
    r1 = ord(move[3]) - ord("1")
    if not (0 <= f0 < 8 and 0 <= r0 < 8 and 0 <= f1 < 8 and 0 <= r1 < 8):
        return None

    src = r0 * 8 + f0
    dst = r1 * 8 + f1
    if black_to_move:
        src = _flip_rank(src)
        dst = _flip_rank(dst)

    promo_kind = _PROMO_TO_KIND.get(move[4]) if len(move) == 5 else None
    return _policy_lookup().get((src, dst, promo_kind))


def ab_cp_to_q(ab_cp: float, ab_is_mate: bool, cp_scale: float = 410.0) -> float:
    """Convert alpha-beta centipawn or mate score into side-to-move expected value in [-1, 1]."""
    if ab_is_mate:
        return 1.0 if ab_cp >= 0.0 else -1.0
    return math.tanh(ab_cp / cp_scale)


def compute_priority_weight(
    gpu_q: float,
    ab_cp: float,
    ab_is_mate: bool,
    cfg: CoTrainConfig = CoTrainConfig(),
) -> float:
    """Assign higher replay priority when CPU-AB refutes or finds a mate missed by the GPU net."""
    ab_q = ab_cp_to_q(ab_cp, ab_is_mate, cp_scale=cfg.cp_scale)
    raw = cfg.base_weight + cfg.disagree_alpha * abs(gpu_q - ab_q) + (cfg.mate_bonus if ab_is_mate else 0.0)
    return min(cfg.max_weight, max(cfg.base_weight, raw))


def _q_to_wdl(q: float, is_mate: bool) -> tuple[float, float, float]:
    q_clamped = max(-1.0, min(1.0, q))
    if is_mate:
        return (1.0, 0.0, 0.0) if q_clamped >= 0.0 else (0.0, 0.0, 1.0)
    draw = max(0.0, 1.0 - abs(q_clamped)) * 0.5
    win = max(0.0, 0.5 * (1.0 + q_clamped - draw))
    loss = max(0.0, 1.0 - win - draw)
    total = win + draw + loss
    return (win / total, draw / total, loss / total)


def _normalize_wdl(vals: Sequence[float]) -> tuple[float, float, float]:
    w = max(0.0, float(vals[0]))
    d = max(0.0, float(vals[1]))
    l_val = max(0.0, float(vals[2]))
    s = w + d + l_val
    if s <= 0.0:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (w / s, d / s, l_val / s)


def _parse_policy_top(raw: Any) -> tuple[tuple[str, float], ...]:
    pairs: list[tuple[str, float]] = []
    if isinstance(raw, dict):
        for mv, prob in raw.items():
            pairs.append((str(mv), max(0.0, float(prob))))
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and "move" in item:
                pairs.append((str(item["move"]), max(0.0, float(item.get("prob", item.get("p", 0.0))))))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                pairs.append((str(item[0]), max(0.0, float(item[1]))))
    return tuple(pairs)


def load_disagreement_jsonl(path: Path) -> list[DisagreementRecord]:
    records: list[DisagreementRecord] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        doc = json.loads(line)
        mcgs_wdl_raw = doc.get("mcgs_wdl", [0.333, 0.334, 0.333])
        if len(mcgs_wdl_raw) != 3:
            raise ValueError(f"{path}:{line_no}: mcgs_wdl must have 3 elements")
        records.append(
            DisagreementRecord(
                fen=str(doc["fen"]),
                gpu_q=float(doc["gpu_q"]),
                ab_cp=float(doc["ab_cp"]),
                ab_is_mate=bool(doc["ab_is_mate"]),
                ab_best_move=str(doc.get("ab_best_move", "")),
                mcgs_wdl=_normalize_wdl(mcgs_wdl_raw),
                mcgs_policy_top=_parse_policy_top(doc.get("mcgs_policy_top", [])),
                outcome=float(doc.get("outcome", 0.0)),
            )
        )
    return records


def build_co_train_artifacts(
    input_jsonl: Path,
    output_shard_npz: Path,
    output_nnue_jsonl: Path,
    cfg: CoTrainConfig = CoTrainConfig(),
) -> dict[str, float]:
    """Convert disagreement records into weighted Transformer .npz shards and NNUE distillation JSONL."""
    records = load_disagreement_jsonl(input_jsonl)
    if not records:
        raise ValueError(f"{input_jsonl}: no disagreement records found")

    n = len(records)
    planes_arr = np.zeros((n, 112, BOARD_SQUARES), dtype=np.uint8)
    wdl_arr = np.zeros((n, 3), dtype=np.float32)
    policy_arr = np.zeros((n, POLICY_SIZE), dtype=np.float32)
    mlh_arr = np.zeros((n,), dtype=np.float32)
    weight_arr = np.zeros((n,), dtype=np.float32)

    nnue_lines: list[str] = []
    refutation_count = 0
    mate_count = 0

    for idx, rec in enumerate(records):
        planes, black_to_move = encode_fen_planes(rec.fen)
        planes_arr[idx] = planes

        ab_q = ab_cp_to_q(rec.ab_cp, rec.ab_is_mate, cp_scale=cfg.cp_scale)
        disagreement = abs(rec.gpu_q - ab_q)
        is_refutation = rec.ab_is_mate or disagreement >= cfg.refutation_threshold
        if is_refutation:
            refutation_count += 1
        if rec.ab_is_mate:
            mate_count += 1

        weight = compute_priority_weight(rec.gpu_q, rec.ab_cp, rec.ab_is_mate, cfg=cfg)
        weight_arr[idx] = weight

        ab_wdl = _q_to_wdl(ab_q, rec.ab_is_mate)
        out_wdl = _q_to_wdl(rec.outcome, abs(rec.outcome) >= 0.999)
        ab_mix = cfg.ab_refutation_blend if is_refutation else cfg.ab_quiet_blend
        mcgs_mix = max(0.0, 1.0 - ab_mix - cfg.outcome_blend)

        target_wdl = _normalize_wdl(
            (
                ab_mix * ab_wdl[0] + mcgs_mix * rec.mcgs_wdl[0] + cfg.outcome_blend * out_wdl[0],
                ab_mix * ab_wdl[1] + mcgs_mix * rec.mcgs_wdl[1] + cfg.outcome_blend * out_wdl[1],
                ab_mix * ab_wdl[2] + mcgs_mix * rec.mcgs_wdl[2] + cfg.outcome_blend * out_wdl[2],
            )
        )
        wdl_arr[idx] = target_wdl

        pol = np.zeros((POLICY_SIZE,), dtype=np.float32)
        for mv_uci, prob in rec.mcgs_policy_top:
            mv_idx = uci_to_policy_index(mv_uci, black_to_move)
            if mv_idx is not None and prob > 0.0:
                pol[mv_idx] += prob
        pol_sum = float(pol.sum())
        if pol_sum > 0.0:
            pol /= pol_sum

        ab_idx = uci_to_policy_index(rec.ab_best_move, black_to_move) if rec.ab_best_move else None
        if ab_idx is not None:
            if is_refutation:
                # Override GPU search prior with CPU-AB refutation move (arXiv:2508.21380v4).
                if pol_sum > 0.0:
                    pol *= 1.0 - cfg.refutation_policy_mass
                    pol[ab_idx] += cfg.refutation_policy_mass
                else:
                    pol[ab_idx] = 1.0
            elif pol_sum == 0.0:
                pol[ab_idx] = 1.0
        elif pol_sum == 0.0:
            pol.fill(1.0 / POLICY_SIZE)

        pol /= float(pol.sum())
        policy_arr[idx] = pol
        mlh_arr[idx] = 4.0 if rec.ab_is_mate else 32.0

        nnue_entry = {
            "fen": rec.fen,
            "wdl_target": [round(target_wdl[0], 6), round(target_wdl[1], 6), round(target_wdl[2], 6)],
            "weight": round(weight, 6),
        }
        nnue_lines.append(json.dumps(nnue_entry, separators=(",", ":")))

    output_shard_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_shard_npz,
        planes=planes_arr,
        wdl=wdl_arr,
        policy=policy_arr,
        mlh=mlh_arr,
        weight=weight_arr,
    )

    output_nnue_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_nnue_jsonl.write_text("\n".join(nnue_lines) + "\n", encoding="utf-8")

    return {
        "records": float(n),
        "mean_weight": float(weight_arr.mean()),
        "max_weight": float(weight_arr.max()),
        "refutation_count": float(refutation_count),
        "mate_count": float(mate_count),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build weighted Transformer shards and NNUE targets from GPU/CPU disagreement logs"
    )
    parser.add_argument("input_jsonl", type=Path, help="Input disagreement JSONL log")
    parser.add_argument("output_shard_npz", type=Path, help="Output weighted .npz training shard")
    parser.add_argument("output_nnue_jsonl", type=Path, help="Output distilled NNUE target JSONL")
    parser.add_argument("--base-weight", type=float, default=1.0)
    parser.add_argument("--disagree-alpha", type=float, default=4.0)
    parser.add_argument("--mate-bonus", type=float, default=6.0)
    args = parser.parse_args(argv)

    cfg = CoTrainConfig(
        base_weight=args.base_weight,
        disagree_alpha=args.disagree_alpha,
        mate_bonus=args.mate_bonus,
    )
    stats = build_co_train_artifacts(
        args.input_jsonl,
        args.output_shard_npz,
        args.output_nnue_jsonl,
        cfg=cfg,
    )
    print(
        f"co_train built records={int(stats['records'])} refutations={int(stats['refutation_count'])} "
        f"mates={int(stats['mate_count'])} mean_w={stats['mean_weight']:.2f} max_w={stats['max_weight']:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

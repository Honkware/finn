#!/usr/bin/env python3
"""PyTorch trainer and FNNUE001 binary exporter for Finn's Threat-Input NNUE."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import struct
import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Standard centipawn material priors (P, N, B, R, Q, K) for PSQT virtual factorizer initialization.
_PSQT_MATERIAL_PRIOR_CP: tuple[float, ...] = (100.0, 320.0, 330.0, 500.0, 900.0, 0.0)

# Realistic middlegame (21pc, b=4) and endgame (9-10pc, b=1..2) probe FENs replacing 31-piece b=7 startpos probes.
_NNUE_PROBE_FENS: tuple[tuple[str, str], ...] = (
    ("mid_+Q", "3r1rk1/pp2bppp/5n2/8/8/3Q1N2/PP1B1PPP/3R1RK1 w - - 0 18"),
    ("mid_+R", "5rk1/pp1qbppp/5n2/8/8/5N2/PP1QBPPP/3R1RK1 w - - 0 18"),
    ("end_+Q", "6k1/5p1p/6p1/8/3Q4/6P1/5P1P/6K1 w - - 0 40"),
    ("end_+R", "6k1/5p1p/6p1/8/3R4/6P1/5P1P/6K1 w - - 0 40"),
    ("end_Q_vs_R", "3r2k1/5p1p/6p1/8/8/2Q3P1/5P1P/6K1 w - - 0 40"),
)


def _format_probe_evals(net: ThreatNnue | DeepThreatNnue, device: torch.device) -> str:
    return " ".join(f"{name}={net.evaluate_fen_cp(fen, device):+.0f}cp" for name, fen in _NNUE_PROBE_FENS)


def _foreach_clamp_sym_(tensors: list[Tensor], lim: float) -> None:
    if not tensors:
        return
    if hasattr(torch, "_foreach_clamp_"):
        torch._foreach_clamp_(tensors, -lim, lim)
    elif hasattr(torch, "_foreach_clamp_min_") and hasattr(torch, "_foreach_clamp_max_"):
        torch._foreach_clamp_min_(tensors, -lim)
        torch._foreach_clamp_max_(tensors, lim)
    else:
        for t in tensors:
            t.clamp_(-lim, lim)


def _foreach_zero_rows_(rows: list[Tensor]) -> None:
    if not rows:
        return
    if hasattr(torch, "_foreach_zero_"):
        torch._foreach_zero_(rows)
    else:
        for r in rows:
            r.zero_()


def _detect_ddp_env() -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return rank, local_rank, world_size

# Exact layout and quantization constants matching crates/finn-ab/src/nnue.rs.
L1_SIZE = 512
L1_MAX = 3072
HALF_PS_FEATURES = 2 * 6 * 64
KING_BUCKETS = 8
THREAT_SQ_BUCKETS = 8
THREAT_FEATURES = 2 * 6 * THREAT_SQ_BUCKETS * 2
NUM_FEATURES = HALF_PS_FEATURES + THREAT_FEATURES
NUM_FEATURES_V3 = KING_BUCKETS * HALF_PS_FEATURES + THREAT_FEATURES

KING_BUCKETS_V5 = 12
KING_ZONES_V5 = 3
KING_BUCKETS_V6 = 32
KING_ZONES_V6 = 8
THREAT_TYPES_V5 = 2 * 6 * 4
THREAT_FEATURES_V5 = THREAT_TYPES_V5 * 64
NUM_FEATURES_V5 = KING_BUCKETS_V5 * HALF_PS_FEATURES + THREAT_FEATURES_V5
NUM_FEATURES_V6 = KING_BUCKETS_V6 * HALF_PS_FEATURES + THREAT_FEATURES_V5
L2_SIZE_V5 = 16
L2_SIZE_V7 = 32
FC1_IN_V7 = 64
L3_SIZE_V5 = 32
Q_ACT_V5 = 127
Q_L_V5 = 64
PSQT_SCALE_V6 = 64

FLAG_SURPRISE = 1
FLAG_DISAGREE = 2
FLAG_REANALYZE = 4
FLAG_DEEP = 8
FLAG_NO_OUTCOME = 16

_FT_BIAS_INIT = 0.0

QA = 255
QB = 64
EVAL_SCALE = 400
OUTPUT_BUCKETS = 8

MAGIC = b"FNNUE001"
MAGIC_V2 = b"FNNUE002"
MAGIC_V3 = b"FNNUE003"
MAGIC_V4 = b"FNNUE004"
MAGIC_V5 = b"FNNUE005"
MAGIC_V6 = b"FNNUE006"
MAGIC_V7 = b"FNNUE007"
HEADER_LEN = 24
PAYLOAD_LEN = L1_SIZE * 2 + NUM_FEATURES * L1_SIZE * 2 + 2 * L1_SIZE + 4
FILE_LEN = HEADER_LEN + PAYLOAD_LEN + 4
PAYLOAD_LEN_V2 = L1_SIZE * 2 + NUM_FEATURES * L1_SIZE * 2 + OUTPUT_BUCKETS * (2 * L1_SIZE + 4)
FILE_LEN_V2 = HEADER_LEN + PAYLOAD_LEN_V2 + 4
PAYLOAD_LEN_V3 = L1_SIZE * 2 + NUM_FEATURES_V3 * L1_SIZE * 2 + OUTPUT_BUCKETS * (2 * L1_SIZE + 4)
FILE_LEN_V3 = HEADER_LEN + PAYLOAD_LEN_V3 + 4

WHITE = 0
BLACK = 1

PAWN = 0
KNIGHT = 1
BISHOP = 2
ROOK = 3
QUEEN = 4
KING = 5

_FEN_PIECE_MAP: dict[str, tuple[int, int]] = {
    "P": (WHITE, PAWN),
    "N": (WHITE, KNIGHT),
    "B": (WHITE, BISHOP),
    "R": (WHITE, ROOK),
    "Q": (WHITE, QUEEN),
    "K": (WHITE, KING),
    "p": (BLACK, PAWN),
    "n": (BLACK, KNIGHT),
    "b": (BLACK, BISHOP),
    "r": (BLACK, ROOK),
    "q": (BLACK, QUEEN),
    "k": (BLACK, KING),
}

_FILE_A = 0x0101_0101_0101_0101
_FILE_H = 0x8080_8080_8080_8080
_MASK_64 = 0xFFFF_FFFF_FFFF_FFFF

_KNIGHT_ATTACKS: tuple[int, ...] = tuple(
    sum(
        1 << ((sq >> 3) + dr) * 8 + ((sq & 7) + df)
        for dr, df in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
        if 0 <= (sq >> 3) + dr < 8 and 0 <= (sq & 7) + df < 8
    )
    for sq in range(64)
)

_KING_ATTACKS: tuple[int, ...] = tuple(
    sum(
        1 << ((sq >> 3) + dr) * 8 + ((sq & 7) + df)
        for dr in (-1, 0, 1)
        for df in (-1, 0, 1)
        if (dr != 0 or df != 0) and 0 <= (sq >> 3) + dr < 8 and 0 <= (sq & 7) + df < 8
    )
    for sq in range(64)
)

_DIAG_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_ORTHO_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def orient_square(persp: int, sq: int) -> int:
    return sq if persp == WHITE else (sq ^ 56)


def king_bucket_and_mirror_osq(osq: int) -> tuple[int, bool]:
    file_idx = osq & 7
    rank = osq >> 3
    mirror = file_idx >= 4
    mf = (7 - file_idx) if mirror else file_idx
    if rank == 0:
        bucket = 0 if mf <= 1 else (1 if mf == 2 else 2)
    elif rank == 1:
        bucket = 3 if mf <= 1 else 4
    elif rank in (2, 3):
        bucket = 5
    elif rank in (4, 5):
        bucket = 6
    else:
        bucket = 7
    return bucket, mirror


def king_bucket_and_mirror_v5_osq(osq: int) -> tuple[int, bool]:
    file_idx = osq & 7
    rank = osq >> 3
    mirror = file_idx >= 4
    mf = (7 - file_idx) if mirror else file_idx
    if rank == 0:
        bucket = mf
    elif rank == 1:
        bucket = 4 + (mf >> 1)
    elif rank in (2, 3):
        bucket = 6 + (mf >> 1)
    elif rank in (4, 5):
        bucket = 8 + (mf >> 1)
    else:
        bucket = 10 + (mf >> 1)
    return bucket, mirror


def king_bucket_and_mirror_v6_osq(osq: int) -> tuple[int, bool]:
    file_idx = osq & 7
    rank = osq >> 3
    mirror = file_idx >= 4
    mf = (7 - file_idx) if mirror else file_idx
    return rank * 4 + mf, mirror


def v6_to_v5_king_bucket(kb_v6: int) -> int:
    """Exact parent V5 king bucket (0..11) covering a V6 mirrored king bucket (0..31)."""
    rank = kb_v6 >> 2
    mf = kb_v6 & 3
    if rank == 0:
        return mf
    if rank == 1:
        return 4 + (mf >> 1)
    if rank in (2, 3):
        return 6 + (mf >> 1)
    if rank in (4, 5):
        return 8 + (mf >> 1)
    return 10 + (mf >> 1)


def remap_v1_features_to_v3(feats: Sequence[int]) -> list[int]:
    """Remap 1-king-bucket feature indices (0..960) to 8-mirrored-king-bucket FNNUE003 indices."""
    king_osq = 0
    for f in feats:
        if 320 <= f < 384:
            king_osq = f - 320
            break
    kb, mirror = king_bucket_and_mirror_osq(king_osq)
    kb_off = kb * HALF_PS_FEATURES
    threat_off = KING_BUCKETS * HALF_PS_FEATURES
    out: list[int] = []
    for f in feats:
        if f < HALF_PS_FEATURES:
            osq = (f & 63) ^ 7 if mirror else (f & 63)
            out.append(kb_off + (f & ~63) + osq)
        else:
            out.append(threat_off + (f - HALF_PS_FEATURES))
    return out


def half_ps_feature(persp: int, piece_color: int, piece: int, sq: int) -> int:
    rel_color = 0 if piece_color == persp else 1
    return rel_color * 384 + piece * 64 + orient_square(persp, sq)


def threat_sq_bucket(persp: int, sq: int) -> int:
    osq = orient_square(persp, sq)
    rank_band = osq >> 4
    file_idx = osq & 7
    is_center = 1 if 2 <= file_idx <= 5 else 0
    return rank_band * 2 + is_center


def threat_feature(
    persp: int,
    victim_color: int,
    victim_piece: int,
    sq: int,
    defended: bool,
) -> int:
    rel_owner = 0 if victim_color == persp else 1
    bucket = threat_sq_bucket(persp, sq)
    return (
        HALF_PS_FEATURES
        + (rel_owner * 6 + victim_piece) * (THREAT_SQ_BUCKETS * 2)
        + bucket * 2
        + (1 if defended else 0)
    )


def threat_feature_v5(
    threat_base: int,
    persp: int,
    mirror: bool,
    victim_color: int,
    victim_piece: int,
    sq: int,
    defended: bool,
    by_pawn: bool,
) -> int:
    rel_owner = 0 if victim_color == persp else 1
    osq = orient_square(persp, sq)
    if mirror:
        osq ^= 7
    kind = ((1 if defended else 0) << 1) | (1 if by_pawn else 0)
    return threat_base + (((rel_owner * 6 + victim_piece) * 4 + kind) * 64) + osq


def _slider_attacks(sq: int, occ: int, dirs: tuple[tuple[int, int], ...]) -> int:
    r0 = sq >> 3
    f0 = sq & 7
    atk = 0
    for dr, df in dirs:
        r = r0 + dr
        f = f0 + df
        while 0 <= r < 8 and 0 <= f < 8:
            bit = 1 << ((r << 3) | f)
            atk |= bit
            if occ & bit:
                break
            r += dr
            f += df
    return atk


def _parse_fen_state(fen: str) -> tuple[list[int], list[int], list[int], list[int], int]:
    """Parse a FEN string into (color_bb, piece_bb, threats, pawn_threats, stm)."""
    fields = fen.strip().split()
    if len(fields) < 2:
        raise ValueError(f"invalid FEN (expected at least board and stm): {fen!r}")

    ranks = fields[0].split("/")
    if len(ranks) != 8:
        raise ValueError(f"invalid FEN board rank count ({len(ranks)}): {fen!r}")

    color_bb = [0, 0]
    piece_bb = [0, 0, 0, 0, 0, 0]
    for fen_rank_idx, rank_str in enumerate(ranks):
        rank = 7 - fen_rank_idx
        file_idx = 0
        for ch in rank_str:
            if "1" <= ch <= "8":
                file_idx += ord(ch) - ord("0")
            elif ch in _FEN_PIECE_MAP:
                if file_idx >= 8:
                    raise ValueError(f"FEN rank overflow in {fen!r}")
                color, piece = _FEN_PIECE_MAP[ch]
                bit = 1 << ((rank << 3) | file_idx)
                color_bb[color] |= bit
                piece_bb[piece] |= bit
                file_idx += 1
            else:
                raise ValueError(f"unexpected FEN piece token {ch!r} in {fen!r}")
        if file_idx != 8:
            raise ValueError(f"incomplete FEN rank {rank + 1} in {fen!r}")

    stm_tok = fields[1]
    if stm_tok == "w":
        stm = WHITE
    elif stm_tok == "b":
        stm = BLACK
    else:
        raise ValueError(f"invalid FEN side to move {stm_tok!r}")

    occ = color_bb[WHITE] | color_bb[BLACK]
    threats = [0, 0]
    pawn_threats = [0, 0]
    for c in (WHITE, BLACK):
        ours = color_bb[c]
        pawns = ours & piece_bb[PAWN]
        if c == WHITE:
            p_atk = (
                ((pawns & (~_FILE_A & _MASK_64)) << 7) | ((pawns & (~_FILE_H & _MASK_64)) << 9)
            ) & _MASK_64
        else:
            p_atk = (
                ((pawns & (~_FILE_H & _MASK_64)) >> 7) | ((pawns & (~_FILE_A & _MASK_64)) >> 9)
            ) & _MASK_64
        pawn_threats[c] = p_atk
        atk = p_atk

        knights = ours & piece_bb[KNIGHT]
        while knights:
            lsb = knights & -knights
            atk |= _KNIGHT_ATTACKS[lsb.bit_length() - 1]
            knights ^= lsb

        king_bb = ours & piece_bb[KING]
        if king_bb:
            atk |= _KING_ATTACKS[(king_bb & -king_bb).bit_length() - 1]

        queens = ours & piece_bb[QUEEN]
        diag = (ours & piece_bb[BISHOP]) | queens
        while diag:
            lsb = diag & -diag
            atk |= _slider_attacks(lsb.bit_length() - 1, occ, _DIAG_DIRS)
            diag ^= lsb

        ortho = (ours & piece_bb[ROOK]) | queens
        while ortho:
            lsb = ortho & -ortho
            atk |= _slider_attacks(lsb.bit_length() - 1, occ, _ORTHO_DIRS)
            ortho ^= lsb

        threats[c] = atk

    return color_bb, piece_bb, threats, pawn_threats, stm


def extract_fen_features(fen: str) -> tuple[list[int], list[int], int]:
    """Parse a FEN string into (white_features, black_features, stm) matching finn-ab."""
    color_bb, piece_bb, threats, _, stm = _parse_fen_state(fen)

    white_feats: list[int] = []
    black_feats: list[int] = []
    for c in (WHITE, BLACK):
        opp_atk = threats[1 - c]
        own_atk = threats[c]
        for piece in range(6):
            cp_bb = color_bb[c] & piece_bb[piece]

            bb = cp_bb
            while bb:
                lsb = bb & -bb
                sq = lsb.bit_length() - 1
                white_feats.append(half_ps_feature(WHITE, c, piece, sq))
                black_feats.append(half_ps_feature(BLACK, c, piece, sq))
                bb ^= lsb

            hanging = cp_bb & opp_atk & (~own_atk & _MASK_64)
            while hanging:
                lsb = hanging & -hanging
                sq = lsb.bit_length() - 1
                white_feats.append(threat_feature(WHITE, c, piece, sq, False))
                black_feats.append(threat_feature(BLACK, c, piece, sq, False))
                hanging ^= lsb

            defended = cp_bb & opp_atk & own_atk
            while defended:
                lsb = defended & -defended
                sq = lsb.bit_length() - 1
                white_feats.append(threat_feature(WHITE, c, piece, sq, True))
                black_feats.append(threat_feature(BLACK, c, piece, sq, True))
                defended ^= lsb

    return white_feats, black_feats, stm


def _extract_fen_features_threat(fen: str, king_buckets: int) -> tuple[list[int], list[int], int]:
    color_bb, piece_bb, threats, pawn_threats, stm = _parse_fen_state(fen)
    wk_bb = color_bb[WHITE] & piece_bb[KING]
    bk_bb = color_bb[BLACK] & piece_bb[KING]
    kb_fn = king_bucket_and_mirror_v6_osq if king_buckets == KING_BUCKETS_V6 else king_bucket_and_mirror_v5_osq
    w_kb, w_mir = kb_fn((wk_bb & -wk_bb).bit_length() - 1) if wk_bb else (0, False)
    b_kb, b_mir = kb_fn(((bk_bb & -bk_bb).bit_length() - 1) ^ 56) if bk_bb else (0, False)
    threat_base = king_buckets * HALF_PS_FEATURES

    white_feats: list[int] = []
    black_feats: list[int] = []
    for c in (WHITE, BLACK):
        opp_atk = threats[1 - c]
        own_atk = threats[c]
        opp_pawn = pawn_threats[1 - c]
        for piece in range(6):
            cp_bb = color_bb[c] & piece_bb[piece]

            bb = cp_bb
            while bb:
                lsb = bb & -bb
                sq = lsb.bit_length() - 1
                w_osq = orient_square(WHITE, sq) ^ (7 if w_mir else 0)
                b_osq = orient_square(BLACK, sq) ^ (7 if b_mir else 0)
                w_rel = 0 if c == WHITE else 1
                b_rel = 0 if c == BLACK else 1
                white_feats.append(w_kb * HALF_PS_FEATURES + w_rel * 384 + piece * 64 + w_osq)
                black_feats.append(b_kb * HALF_PS_FEATURES + b_rel * 384 + piece * 64 + b_osq)
                bb ^= lsb

            opp_hit = cp_bb & opp_atk
            masks = (
                (False, False, opp_hit & (~own_atk & _MASK_64) & (~opp_pawn & _MASK_64)),
                (False, True, opp_hit & (~own_atk & _MASK_64) & opp_pawn),
                (True, False, opp_hit & own_atk & (~opp_pawn & _MASK_64)),
                (True, True, opp_hit & own_atk & opp_pawn),
            )
            for defended, by_pawn, mask in masks:
                m = mask
                while m:
                    lsb = m & -m
                    sq = lsb.bit_length() - 1
                    white_feats.append(
                        threat_feature_v5(threat_base, WHITE, w_mir, c, piece, sq, defended, by_pawn)
                    )
                    black_feats.append(
                        threat_feature_v5(threat_base, BLACK, b_mir, c, piece, sq, defended, by_pawn)
                    )
                    m ^= lsb

    return white_feats, black_feats, stm


def extract_fen_features_v5(fen: str) -> tuple[list[int], list[int], int]:
    """Parse a FEN string into FNNUE005 (white_features, black_features, stm) matching finn-ab."""
    return _extract_fen_features_threat(fen, KING_BUCKETS_V5)


def extract_fen_features_v6(fen: str) -> tuple[list[int], list[int], int]:
    """Parse a FEN string into FNNUE006 (32 king buckets + threats) matching finn-ab."""
    return _extract_fen_features_threat(fen, KING_BUCKETS_V6)


@dataclass(slots=True, frozen=True)
class NnueSample:
    white_feats: tuple[int, ...]
    black_feats: tuple[int, ...]
    stm: int
    wdl_target: float
    weight: float = 1.0


@dataclass(slots=True, frozen=True)
class NnueTrainConfig:
    steps: int = 200
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    wdl_scale: float = float(EVAL_SCALE)
    ema_decay: float = 0.0
    ema_every: int = 4
    loss_power: float = 2.0
    compile_model: bool = False
    seed: int = 42
    device: str = "cpu"
    use_bf16: bool = True
    use_factorizer: bool = True
    wdl_blend_start: float = 0.85
    wdl_blend_end: float = 0.55
    wdl_blend_schedule: str = "cosine"
    lr_schedule: str = "cosine"
    warmup_frac: float = 0.03
    wsd_decay_frac: float = 0.20
    min_lr_ratio: float = 0.02
    group_l1: float = 0.0
    hot_split_every: int = 0
    hot_split_dormant_thresh: float = 0.01
    hot_split_max_frac: float = 0.20
    leaky_ste_warmup_frac: float = 0.20
    leaky_ste_alpha: float = 0.05
    deep_weight_mult: float = 1.35
    lwf_teacher_path: Path | None = None
    lwf_alpha: float = 0.0
    lwf_wdl_scale: float = 0.0
    hard_mine_beta: float = 0.0
    soup_k: int = 0
    auto_wdl_scale: bool = False
    target_wdl_scale: float = 0.0
    bucket_balance_alpha: float = 0.0
    dir_weights: tuple[float, ...] | None = None
    flags_mask: int = 0
    bf16_ft: bool = False
    ft_weight_decay: float = 0.0
    factorizer_weight_decay: float = 0.0
    dense_weight_decay: float | None = None
    ft_bucket_lr_mult: float = 1.0
    threat_lr_mult: float = 1.0
    qp_asymmetry: float = 0.0
    whole_shard_val: bool = True


def _pad_embedding_row_if_needed(
    state_dict: dict[str, Tensor],
    key: str,
    expected_rows: int,
) -> None:
    w = state_dict.get(key)
    if w is not None and w.ndim == 2 and w.shape[0] == expected_rows - 1:
        state_dict[key] = torch.cat((w, w.new_zeros((1, w.shape[1]))), dim=0)


class ThreatNnue(nn.Module):
    """Sparse Threat-Input SCReLU / Pairwise-SCReLU NNUE mirroring crates/finn-ab/src/nnue.rs."""

    def __init__(
        self,
        num_features: int | None = None,
        l1_size: int = L1_SIZE,
        num_buckets: int = 1,
        king_buckets: int = 1,
        pairwise: bool = False,
    ) -> None:
        super().__init__()
        if num_buckets not in (1, OUTPUT_BUCKETS):
            raise ValueError(f"num_buckets must be 1 or {OUTPUT_BUCKETS}, got {num_buckets}")
        if king_buckets not in (1, KING_BUCKETS):
            raise ValueError(f"king_buckets must be 1 or {KING_BUCKETS}, got {king_buckets}")
        if pairwise and (l1_size < 64 or l1_size > L1_MAX or l1_size % 64 != 0):
            raise ValueError(f"pairwise l1_size must be a multiple of 64 in [64, {L1_MAX}], got {l1_size}")
        if not pairwise and l1_size != L1_SIZE:
            raise ValueError(f"non-pairwise l1_size must be {L1_SIZE}, got {l1_size}")
        expected_feats = king_buckets * HALF_PS_FEATURES + THREAT_FEATURES
        if num_features is None:
            num_features = expected_feats
        elif num_features != expected_feats:
            raise ValueError(f"num_features {num_features} != expected {expected_feats}")
        self.king_buckets = king_buckets
        self.ps_limit = king_buckets * HALF_PS_FEATURES
        self.num_features = num_features
        self.l1_size = l1_size
        self.num_buckets = num_buckets
        self.pairwise = pairwise
        self.out_width = l1_size // 2 if pairwise else l1_size
        # Extra zeroed padding row at index `num_features` eliminates per-step torch.cat copies.
        self.ft = nn.EmbeddingBag(
            num_features + 1,
            l1_size,
            mode="sum",
            padding_idx=num_features,
            include_last_offset=True,
        )
        self.ft_bias = nn.Parameter(torch.zeros(l1_size))
        if num_buckets == 1:
            self.out_weight = nn.Parameter(torch.empty(2, self.out_width))
            self.out_bias = nn.Parameter(torch.zeros(()))
        else:
            self.out_weight = nn.Parameter(torch.empty(num_buckets, 2, self.out_width))
            self.out_bias = nn.Parameter(torch.zeros(num_buckets))
        nn.init.normal_(self.ft.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.ft.weight[self.num_features].zero_()
        nn.init.normal_(self.out_weight, mean=0.0, std=0.05)
        self._register_load_state_dict_pre_hook(self._legacy_load_hook)

    def _legacy_load_hook(
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        _local_metadata: dict[str, object],
        _strict: bool,
        _missing_keys: list[str],
        _unexpected_keys: list[str],
        _error_msgs: list[str],
    ) -> None:
        _pad_embedding_row_if_needed(state_dict, f"{prefix}ft.weight", self.num_features + 1)

    def _activate(self, acc: Tensor) -> Tensor:
        clamped = torch.clamp(acc, 0.0, 1.0)
        if self.pairwise:
            half = self.l1_size // 2
            return clamped[..., :half] * clamped[..., half:]
        return clamped.square()

    def forward(
        self,
        stm_indices: Tensor,
        stm_offsets: Tensor,
        ntm_indices: Tensor,
        ntm_offsets: Tensor,
        buckets: Tensor | None = None,
    ) -> Tensor:
        acc_stm = self.ft(stm_indices, stm_offsets) + self.ft_bias
        acc_ntm = self.ft(ntm_indices, ntm_offsets) + self.ft_bias
        act_stm = self._activate(acc_stm)
        act_ntm = self._activate(acc_ntm)
        if self.num_buckets == 1:
            raw = (
                torch.matmul(act_stm, self.out_weight[0])
                + torch.matmul(act_ntm, self.out_weight[1])
                + self.out_bias
            )
        else:
            if buckets is None:
                n = act_stm.shape[0]
                counts = torch.empty(n, dtype=torch.long, device=stm_indices.device)
                for i in range(n):
                    seg = stm_indices[int(stm_offsets[i]) : int(stm_offsets[i + 1])]
                    counts[i] = (seg < self.ps_limit).sum()
                buckets = torch.clamp((counts - 2) // 4, 0, self.num_buckets - 1)
            w = self.out_weight[buckets]
            raw = (
                (act_stm * w[:, 0]).sum(dim=-1)
                + (act_ntm * w[:, 1]).sum(dim=-1)
                + self.out_bias[buckets]
            )
        return raw * float(EVAL_SCALE)

    @torch.no_grad()
    def clamp_quant_ranges(self) -> None:
        # Keep weights within exact int16 (ft) and symmetric int8 [-127, 127] (out) ranges
        # so AVX2/AVX-512 madd_epi16 stays overflow-free (255 * 127 = 32385 < i16::MAX).
        ft_lim = 32767.0 / float(QA)
        out_lim = 127.0 / float(QB)
        self.ft.weight.clamp_(-ft_lim, ft_lim)
        self.ft.weight[self.num_features].zero_()
        self.ft_bias.clamp_(-ft_lim, ft_lim)
        self.out_weight.clamp_(-out_lim, out_lim)

    def forward_padded(
        self,
        stm_pad: Tensor,
        ntm_pad: Tensor,
        buckets: Tensor | None = None,
        *,
        use_bf16: bool = False,
    ) -> Tensor:
        del use_bf16
        acc_stm = self.ft(stm_pad) + self.ft_bias
        acc_ntm = self.ft(ntm_pad) + self.ft_bias
        act_stm = self._activate(acc_stm)
        act_ntm = self._activate(acc_ntm)
        if self.num_buckets == 1:
            raw = (
                torch.matmul(act_stm, self.out_weight[0])
                + torch.matmul(act_ntm, self.out_weight[1])
                + self.out_bias
            )
        else:
            if buckets is None:
                piece_counts = (stm_pad < self.ps_limit).sum(dim=1)
                buckets = torch.clamp((piece_counts - 2) // 4, 0, self.num_buckets - 1)
            w = self.out_weight[buckets]
            raw = (
                (act_stm * w[:, 0]).sum(dim=-1)
                + (act_ntm * w[:, 1]).sum(dim=-1)
                + self.out_bias[buckets]
            )
        return raw * float(EVAL_SCALE)

    @torch.no_grad()
    def evaluate_fen_cp(self, fen: str, device: torch.device) -> float:
        wf, bf, stm = extract_fen_features(fen)
        if self.king_buckets == KING_BUCKETS:
            wf = remap_v1_features_to_v3(wf)
            bf = remap_v1_features_to_v3(bf)
        sf, nf = (wf, bf) if stm == WHITE else (bf, wf)
        s_t = torch.tensor([sf], dtype=torch.int32, device=device)
        n_t = torch.tensor([nf], dtype=torch.int32, device=device)
        return float(self.forward_padded(s_t, n_t).item())


def _ste_round_clamp(
    x: Tensor,
    scale: float,
    q_min: float,
    q_max: float,
    *,
    leaky_alpha: Tensor | float | None = None,
    leaky_floor: float = -0.5,
) -> Tensor:
    x_c = torch.clamp(x, q_min / scale, q_max / scale)
    q = torch.clamp(torch.round(x_c * scale), q_min, q_max) / scale
    if leaky_alpha is not None:
        x_grad = x_c + leaky_alpha * torch.clamp(x, leaky_floor, 0.0)
        return x_grad + (q - x_grad).detach()
    return x_c + (q - x_c).detach()


def _leaky_ste_alpha_at_step(
    step: int,
    total_steps: int,
    *,
    warmup_frac: float,
    max_alpha: float,
) -> float:
    alpha0 = float(max_alpha)
    w_frac = float(warmup_frac)
    if alpha0 <= 0.0 or w_frac <= 0.0 or total_steps <= 0:
        return 0.0
    frac = float(step) / float(total_steps)
    if frac >= w_frac:
        return 0.0
    return alpha0 * (1.0 - frac / w_frac)


def _group_l1_coeff_at_step(
    step: int,
    total_steps: int,
    *,
    target_coeff: float,
    leaky_ste_warmup_frac: float,
    leaky_ste_alpha: float,
    ramp_frac: float = 0.10,
) -> float:
    coeff = float(target_coeff)
    if coeff <= 0.0:
        return 0.0
    if total_steps <= 0:
        return coeff
    if float(leaky_ste_alpha) > 0.0 and float(leaky_ste_warmup_frac) > 0.0:
        start_step = int(math.ceil(total_steps * float(leaky_ste_warmup_frac)))
    else:
        start_step = 0
    if step < start_step:
        return 0.0
    ramp_steps = max(1, int(round(total_steps * float(ramp_frac))))
    progress = min(1.0, float(step - start_step + 1) / float(ramp_steps))
    return coeff * progress


class DeepThreatNnue(nn.Module):
    """FNNUE005/006/007 deep NNUE with 3-Tier Virtual Factorizer, optional PSQT bypass, and L1 -> L2 -> 32 -> 1 head."""

    def __init__(
        self,
        l1_size: int = 1024,
        num_buckets: int = OUTPUT_BUCKETS,
        *,
        king_buckets: int = KING_BUCKETS_V5,
        use_psqt: bool = False,
        use_factorizer: bool = True,
        bf16_ft: bool = False,
        l2_size: int = L2_SIZE_V5,
        l3_screlu: bool = False,
    ) -> None:
        super().__init__()
        if l1_size < 64 or l1_size > L1_MAX or l1_size % 64 != 0:
            raise ValueError(f"FNNUE005/006/007 l1_size must be a multiple of 64 in [64, {L1_MAX}], got {l1_size}")
        if num_buckets != OUTPUT_BUCKETS:
            raise ValueError(f"FNNUE005/006/007 requires num_buckets == {OUTPUT_BUCKETS}, got {num_buckets}")
        if king_buckets not in (KING_BUCKETS_V5, KING_BUCKETS_V6):
            raise ValueError(
                f"FNNUE005/006/007 requires king_buckets in ({KING_BUCKETS_V5}, {KING_BUCKETS_V6}), got {king_buckets}"
            )
        if l2_size not in (L2_SIZE_V5, L2_SIZE_V7):
            raise ValueError(f"l2_size must be {L2_SIZE_V5} or {L2_SIZE_V7}, got {l2_size}")
        if l3_screlu and l2_size != L2_SIZE_V7:
            raise ValueError(f"l3_screlu requires FNNUE007 (l2_size == {L2_SIZE_V7}), got l2_size={l2_size}")
        self.king_buckets = int(king_buckets)
        self.king_zones = KING_ZONES_V6 if self.king_buckets == KING_BUCKETS_V6 else KING_ZONES_V5
        self.ps_limit = self.king_buckets * HALF_PS_FEATURES
        self.num_features = self.ps_limit + THREAT_FEATURES_V5
        self.l1_size = l1_size
        self.l2_size = int(l2_size)
        self.l2_hidden = self.l2_size - 1
        self.fc1_in = 2 * self.l2_hidden
        self.is_v7 = self.l2_size == L2_SIZE_V7
        self.l3_screlu = bool(l3_screlu or self.is_v7)
        self.num_buckets = num_buckets
        self.pairwise = True
        self.use_psqt = bool(use_psqt or self.king_buckets == KING_BUCKETS_V6 or self.is_v7)
        self.use_factorizer = bool(use_factorizer)
        self.bf16_ft = bool(bf16_ft)

        # Extra zeroed padding row at index `padding_idx` eliminates 201 MB/step torch.cat copies.
        self.ft = nn.EmbeddingBag(
            self.num_features + 1,
            l1_size,
            mode="sum",
            padding_idx=self.num_features,
            include_last_offset=True,
        )
        # Tier 1: Global Piece-Square factorizer (768 -> L1), ignores king bucket.
        self.ft_virtual_ps = nn.EmbeddingBag(
            HALF_PS_FEATURES + 1,
            l1_size,
            mode="sum",
            padding_idx=HALF_PS_FEATURES,
            include_last_offset=True,
        )
        # Tier 2: King-Zone factorizer (king_zones * 768 -> L1), groups every 4 buckets into one zone.
        self.ft_virtual_kz = nn.EmbeddingBag(
            self.king_zones * HALF_PS_FEATURES + 1,
            l1_size,
            mode="sum",
            padding_idx=self.king_zones * HALF_PS_FEATURES,
            include_last_offset=True,
        )
        # Tier 3: Threat-Type factorizer (2 * 6 * 4 = 48 -> L1), ignores square.
        self.ft_virtual_threat = nn.EmbeddingBag(
            THREAT_TYPES_V5 + 1,
            l1_size,
            mode="sum",
            padding_idx=THREAT_TYPES_V5,
            include_last_offset=True,
        )
        if self.use_psqt:
            # Direct incremental PSQT bypass in EVAL_SCALE units (quantized by EVAL_SCALE * PSQT_SCALE_V6 at export).
            self.psqt: nn.EmbeddingBag | None = nn.EmbeddingBag(
                self.num_features + 1,
                OUTPUT_BUCKETS,
                mode="sum",
                padding_idx=self.num_features,
                include_last_offset=True,
            )
            self.psqt_virtual_ps: nn.EmbeddingBag | None = nn.EmbeddingBag(
                HALF_PS_FEATURES + 1,
                OUTPUT_BUCKETS,
                mode="sum",
                padding_idx=HALF_PS_FEATURES,
                include_last_offset=True,
            )
            self.psqt_virtual_kz: nn.EmbeddingBag | None = nn.EmbeddingBag(
                self.king_zones * HALF_PS_FEATURES + 1,
                OUTPUT_BUCKETS,
                mode="sum",
                padding_idx=self.king_zones * HALF_PS_FEATURES,
                include_last_offset=True,
            )
            self.psqt_virtual_threat: nn.EmbeddingBag | None = nn.EmbeddingBag(
                THREAT_TYPES_V5 + 1,
                OUTPUT_BUCKETS,
                mode="sum",
                padding_idx=THREAT_TYPES_V5,
                include_last_offset=True,
            )
        else:
            self.psqt = None
            self.psqt_virtual_ps = None
            self.psqt_virtual_kz = None
            self.psqt_virtual_threat = None

        self.ft_bias = nn.Parameter(torch.full((l1_size,), _FT_BIAS_INIT))
        self.fc0_weight = nn.Parameter(torch.empty(OUTPUT_BUCKETS, l1_size, self.l2_size))
        self.fc0_bias = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, self.l2_size))
        self.fc1_weight = nn.Parameter(torch.empty(OUTPUT_BUCKETS, L3_SIZE_V5, self.fc1_in))
        self.fc1_bias = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, L3_SIZE_V5))
        self.fc2_weight = nn.Parameter(torch.empty(OUTPUT_BUCKETS, L3_SIZE_V5))
        self.fc2_bias = nn.Parameter(torch.zeros(OUTPUT_BUCKETS))

        nn.init.normal_(self.ft.weight, mean=0.0, std=0.03)
        if self.use_factorizer:
            nn.init.normal_(self.ft_virtual_ps.weight, mean=0.0, std=0.03)
            nn.init.normal_(self.ft_virtual_kz.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.ft_virtual_threat.weight, mean=0.0, std=0.02)
        else:
            with torch.no_grad():
                self.ft_virtual_ps.weight.zero_()
                self.ft_virtual_kz.weight.zero_()
                self.ft_virtual_threat.weight.zero_()
            self.ft_virtual_ps.weight.requires_grad_(False)
            self.ft_virtual_kz.weight.requires_grad_(False)
            self.ft_virtual_threat.weight.requires_grad_(False)
        if self.use_psqt:
            assert self.psqt is not None
            assert self.psqt_virtual_ps is not None
            assert self.psqt_virtual_kz is not None
            assert self.psqt_virtual_threat is not None
            with torch.no_grad():
                self.psqt.weight.zero_()
                self.psqt_virtual_ps.weight.zero_()
                self.psqt_virtual_kz.weight.zero_()
                self.psqt_virtual_threat.weight.zero_()
                if self.use_factorizer:
                    # Own pieces (+v) and opponent pieces (-v) give 0.5*(psqt_stm - psqt_ntm)*EVAL_SCALE == +piece_cp.
                    inv_scale = 1.0 / float(EVAL_SCALE)
                    for piece_idx, cp_val in enumerate(_PSQT_MATERIAL_PRIOR_CP):
                        if cp_val == 0.0:
                            continue
                        val = cp_val * inv_scale
                        own_start = piece_idx * 64
                        opp_start = 384 + own_start
                        self.psqt_virtual_ps.weight[own_start : own_start + 64].fill_(val)
                        self.psqt_virtual_ps.weight[opp_start : opp_start + 64].fill_(-val)
                    self.psqt_virtual_ps.weight[HALF_PS_FEATURES].zero_()
            if not self.use_factorizer:
                self.psqt_virtual_ps.weight.requires_grad_(False)
                self.psqt_virtual_kz.weight.requires_grad_(False)
                self.psqt_virtual_threat.weight.requires_grad_(False)
        with torch.no_grad():
            self.ft.weight[self.num_features].zero_()
            self.ft_virtual_ps.weight[HALF_PS_FEATURES].zero_()
            self.ft_virtual_kz.weight[self.king_zones * HALF_PS_FEATURES].zero_()
            self.ft_virtual_threat.weight[THREAT_TYPES_V5].zero_()
        nn.init.normal_(self.fc0_weight, mean=0.0, std=0.05)
        nn.init.normal_(self.fc1_weight, mean=0.0, std=0.05)
        nn.init.normal_(self.fc2_weight, mean=0.0, std=0.05)
        self.register_buffer("_leaky_ste_alpha_t", torch.zeros(()), persistent=False)
        self._leaky_ste_alpha_val: float = 0.0
        self._leaky_ste_active: bool = False
        self._register_load_state_dict_pre_hook(self._legacy_load_hook)

    @property
    def leaky_ste_alpha(self) -> float:
        return self._leaky_ste_alpha_val

    @leaky_ste_alpha.setter
    def leaky_ste_alpha(self, value: float) -> None:
        val = max(0.0, float(value))
        self._leaky_ste_alpha_val = val
        self._leaky_ste_active = val > 0.0
        self._leaky_ste_alpha_t.fill_(val)

    def _legacy_load_hook(
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        _local_metadata: dict[str, object],
        _strict: bool,
        _missing_keys: list[str],
        _unexpected_keys: list[str],
        _error_msgs: list[str],
    ) -> None:
        _pad_embedding_row_if_needed(state_dict, f"{prefix}ft.weight", self.num_features + 1)
        _pad_embedding_row_if_needed(state_dict, f"{prefix}ft_virtual_ps.weight", HALF_PS_FEATURES + 1)
        _pad_embedding_row_if_needed(
            state_dict, f"{prefix}ft_virtual_kz.weight", self.king_zones * HALF_PS_FEATURES + 1
        )
        _pad_embedding_row_if_needed(
            state_dict, f"{prefix}ft_virtual_threat.weight", THREAT_TYPES_V5 + 1
        )
        ref = state_dict.get(f"{prefix}ft.weight")
        if ref is not None:
            kz_key = f"{prefix}ft_virtual_kz.weight"
            th_key = f"{prefix}ft_virtual_threat.weight"
            if kz_key not in state_dict:
                state_dict[kz_key] = ref.new_zeros((self.king_zones * HALF_PS_FEATURES + 1, self.l1_size))
            if th_key not in state_dict:
                state_dict[th_key] = ref.new_zeros((THREAT_TYPES_V5 + 1, self.l1_size))
            if self.use_psqt:
                for p_key, rows in (
                    (f"{prefix}psqt.weight", self.num_features + 1),
                    (f"{prefix}psqt_virtual_ps.weight", HALF_PS_FEATURES + 1),
                    (f"{prefix}psqt_virtual_kz.weight", self.king_zones * HALF_PS_FEATURES + 1),
                    (f"{prefix}psqt_virtual_threat.weight", THREAT_TYPES_V5 + 1),
                ):
                    if p_key not in state_dict:
                        state_dict[p_key] = ref.new_zeros((rows, OUTPUT_BUCKETS))

    def _virtual_indices(self, idx: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        is_ps = idx < self.ps_limit
        is_threat = (idx >= self.ps_limit) & (idx < self.num_features)
        ps_mod = idx % HALF_PS_FEATURES
        zone_size = 4 * HALF_PS_FEATURES
        kz_idx = (idx // zone_size) * HALF_PS_FEATURES + ps_mod
        th_idx = (idx - self.ps_limit) // 64
        v_ps = torch.where(is_ps, ps_mod, HALF_PS_FEATURES)
        v_kz = torch.where(is_ps, kz_idx, self.king_zones * HALF_PS_FEATURES)
        v_th = torch.where(is_threat, th_idx, THREAT_TYPES_V5)
        return v_ps, v_kz, v_th

    def _accumulate_padded(
        self,
        idx: Tensor,
        *,
        virtual_idx: tuple[Tensor, Tensor, Tensor] | None = None,
        use_bf16_ft: bool = False,
    ) -> Tensor:
        if use_bf16_ft:
            acc = F.embedding_bag(
                idx, self.ft.weight.to(torch.bfloat16), mode="sum", padding_idx=self.num_features
            ).float()
            if self.use_factorizer:
                v_ps, v_kz, v_th = self._virtual_indices(idx) if virtual_idx is None else virtual_idx
                acc = (
                    acc
                    + F.embedding_bag(
                        v_ps,
                        self.ft_virtual_ps.weight.to(torch.bfloat16),
                        mode="sum",
                        padding_idx=HALF_PS_FEATURES,
                    ).float()
                    + F.embedding_bag(
                        v_kz,
                        self.ft_virtual_kz.weight.to(torch.bfloat16),
                        mode="sum",
                        padding_idx=self.king_zones * HALF_PS_FEATURES,
                    ).float()
                    + F.embedding_bag(
                        v_th,
                        self.ft_virtual_threat.weight.to(torch.bfloat16),
                        mode="sum",
                        padding_idx=THREAT_TYPES_V5,
                    ).float()
                )
            return acc + self.ft_bias
        acc = self.ft(idx) + self.ft_bias
        if self.use_factorizer:
            v_ps, v_kz, v_th = self._virtual_indices(idx) if virtual_idx is None else virtual_idx
            acc = (
                acc
                + self.ft_virtual_ps(v_ps)
                + self.ft_virtual_kz(v_kz)
                + self.ft_virtual_threat(v_th)
            )
        return acc

    def _accumulate_psqt_padded(
        self,
        idx: Tensor,
        *,
        virtual_idx: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor | None:
        if not self.use_psqt or self.psqt is None:
            return None
        acc = self.psqt(idx)
        if self.use_factorizer:
            assert self.psqt_virtual_ps is not None
            assert self.psqt_virtual_kz is not None
            assert self.psqt_virtual_threat is not None
            v_ps, v_kz, v_th = self._virtual_indices(idx) if virtual_idx is None else virtual_idx
            acc = (
                acc
                + self.psqt_virtual_ps(v_ps)
                + self.psqt_virtual_kz(v_kz)
                + self.psqt_virtual_threat(v_th)
            )
        return acc

    def _effective_ft_table(self, *, dtype: torch.dtype | None = None) -> Tensor:
        if not self.use_factorizer:
            return self.ft.weight.to(dtype) if dtype is not None else self.ft.weight
        ps_limit = self.ps_limit
        nf = self.num_features
        l1 = self.l1_size
        ps_part = (
            self.ft.weight[:ps_limit].view(self.king_zones, 4, HALF_PS_FEATURES, l1)
            + self.ft_virtual_ps.weight[:HALF_PS_FEATURES].view(1, 1, HALF_PS_FEATURES, l1)
            + self.ft_virtual_kz.weight[: self.king_zones * HALF_PS_FEATURES].view(
                self.king_zones, 1, HALF_PS_FEATURES, l1
            )
        ).reshape(ps_limit, l1)
        th_part = (
            self.ft.weight[ps_limit:nf].view(THREAT_TYPES_V5, 64, l1)
            + self.ft_virtual_threat.weight[:THREAT_TYPES_V5].view(THREAT_TYPES_V5, 1, l1)
        ).reshape(nf - ps_limit, l1)
        pad_row = self.ft.weight[nf : nf + 1]
        if dtype is not None:
            return torch.cat((ps_part.to(dtype), th_part.to(dtype), pad_row.to(dtype)), dim=0)
        return torch.cat((ps_part, th_part, pad_row), dim=0)

    def _effective_psqt_table(self) -> Tensor | None:
        if not self.use_psqt or self.psqt is None:
            return None
        if not self.use_factorizer:
            return self.psqt.weight
        assert self.psqt_virtual_ps is not None
        assert self.psqt_virtual_kz is not None
        assert self.psqt_virtual_threat is not None
        ps_limit = self.ps_limit
        nf = self.num_features
        b = OUTPUT_BUCKETS
        ps_part = (
            self.psqt.weight[:ps_limit].view(self.king_zones, 4, HALF_PS_FEATURES, b)
            + self.psqt_virtual_ps.weight[:HALF_PS_FEATURES].view(1, 1, HALF_PS_FEATURES, b)
            + self.psqt_virtual_kz.weight[: self.king_zones * HALF_PS_FEATURES].view(
                self.king_zones, 1, HALF_PS_FEATURES, b
            )
        ).reshape(ps_limit, b)
        th_part = (
            self.psqt.weight[ps_limit:nf].view(THREAT_TYPES_V5, 64, b)
            + self.psqt_virtual_threat.weight[:THREAT_TYPES_V5].view(THREAT_TYPES_V5, 1, b)
        ).reshape(nf - ps_limit, b)
        pad_row = self.psqt.weight[nf : nf + 1]
        return torch.cat((ps_part, th_part, pad_row), dim=0)

    def _accumulate_pair_padded(
        self,
        stm_pad: Tensor,
        ntm_pad: Tensor,
        *,
        bf16_ft: bool | None = None,
        both_pad: Tensor | None = None,
        both_virtual: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        use_bf16_ft = self.bf16_ft if bf16_ft is None else bool(bf16_ft)
        if stm_pad.shape[1] == ntm_pad.shape[1]:
            both = torch.cat((stm_pad, ntm_pad), dim=0) if both_pad is None else both_pad
            acc_both = self._accumulate_padded(
                both, virtual_idx=both_virtual, use_bf16_ft=use_bf16_ft
            )
            acc_stm, acc_ntm = acc_both.chunk(2, dim=0)
            return acc_stm, acc_ntm
        acc_stm = self._accumulate_padded(stm_pad, use_bf16_ft=use_bf16_ft)
        acc_ntm = self._accumulate_padded(ntm_pad, use_bf16_ft=use_bf16_ft)
        return acc_stm, acc_ntm

    def _accumulate_psqt_pair_padded(
        self,
        stm_pad: Tensor,
        ntm_pad: Tensor,
        *,
        both_pad: Tensor | None = None,
        both_virtual: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor | None, Tensor | None]:
        if not self.use_psqt or self.psqt is None:
            return None, None
        if stm_pad.shape[1] == ntm_pad.shape[1]:
            both = torch.cat((stm_pad, ntm_pad), dim=0) if both_pad is None else both_pad
            p_both = self._accumulate_psqt_padded(both, virtual_idx=both_virtual)
            assert p_both is not None
            p_stm, p_ntm = p_both.chunk(2, dim=0)
            return p_stm, p_ntm
        p_stm = self._accumulate_psqt_padded(stm_pad)
        p_ntm = self._accumulate_psqt_padded(ntm_pad)
        return p_stm, p_ntm

    def _accumulate_csr(self, idx: Tensor, offsets: Tensor) -> Tensor:
        acc = self.ft(idx, offsets) + self.ft_bias
        if self.use_factorizer:
            v_ps, v_kz, v_th = self._virtual_indices(idx)
            acc = (
                acc
                + self.ft_virtual_ps(v_ps, offsets)
                + self.ft_virtual_kz(v_kz, offsets)
                + self.ft_virtual_threat(v_th, offsets)
            )
        return acc

    def _accumulate_psqt_csr(self, idx: Tensor, offsets: Tensor) -> Tensor | None:
        if not self.use_psqt or self.psqt is None:
            return None
        acc = self.psqt(idx, offsets)
        if self.use_factorizer:
            assert self.psqt_virtual_ps is not None
            assert self.psqt_virtual_kz is not None
            assert self.psqt_virtual_threat is not None
            v_ps, v_kz, v_th = self._virtual_indices(idx)
            acc = (
                acc
                + self.psqt_virtual_ps(v_ps, offsets)
                + self.psqt_virtual_kz(v_kz, offsets)
                + self.psqt_virtual_threat(v_th, offsets)
            )
        return acc

    def _forward_acc(
        self,
        acc_stm: Tensor,
        acc_ntm: Tensor,
        buckets: Tensor,
        *,
        psqt_stm: Tensor | None = None,
        psqt_ntm: Tensor | None = None,
        use_bf16: bool = False,
        return_ft_out: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        batch = acc_stm.shape[0]
        row_idx = torch.arange(batch, device=acc_stm.device)
        half = self.l1_size // 2
        # Keep FT accumulation, pairwise SCReLU, and bias quantization in FP32 for exact int16/int32 parity.
        leaky_a = self._leaky_ste_alpha_t if (self.training and self._leaky_ste_active) else None
        s_c = _ste_round_clamp(acc_stm.float(), float(QA), 0.0, float(QA), leaky_alpha=leaky_a)
        n_c = _ste_round_clamp(acc_ntm.float(), float(QA), 0.0, float(QA), leaky_alpha=leaky_a)
        raw_ft_out = torch.cat(
            (s_c[..., :half] * s_c[..., half:], n_c[..., :half] * n_c[..., half:]),
            dim=-1,
        )
        ft_out = _ste_round_clamp(raw_ft_out, float(Q_ACT_V5), 0.0, float(Q_ACT_V5))
        fc0_w_q = _ste_round_clamp(self.fc0_weight, float(Q_L_V5), -127.0, 127.0)
        fc0_b_q = _ste_round_clamp(
            self.fc0_bias, float(Q_ACT_V5 * Q_L_V5), -2_147_483_648.0, 2_147_483_647.0
        )
        fc0_mat = fc0_w_q.permute(1, 0, 2).reshape(self.l1_size, self.num_buckets * self.l2_size)
        fc1_w_q = _ste_round_clamp(self.fc1_weight, float(Q_L_V5), -127.0, 127.0)
        fc1_b_q = _ste_round_clamp(
            self.fc1_bias, float(Q_ACT_V5 * Q_L_V5), -2_147_483_648.0, 2_147_483_647.0
        )
        fc1_mat = fc1_w_q.permute(2, 0, 1).reshape(self.fc1_in, self.num_buckets * L3_SIZE_V5)
        fc2_w_q = _ste_round_clamp(self.fc2_weight, float(Q_L_V5), -127.0, 127.0)
        fc2_b_q = _ste_round_clamp(
            self.fc2_bias, float(Q_ACT_V5 * Q_L_V5), -2_147_483_648.0, 2_147_483_647.0
        )

        bf16_dense = bool(use_bf16 and acc_stm.is_cuda)
        if bf16_dense:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                acc0_mm = torch.matmul(ft_out, fc0_mat).float()
        else:
            acc0_mm = torch.matmul(ft_out, fc0_mat)
        acc0 = acc0_mm.view(batch, self.num_buckets, self.l2_size)[row_idx, buckets] + fc0_b_q[buckets]
        skip = acc0[:, self.l2_hidden]
        crelu = _ste_round_clamp(acc0[:, : self.l2_hidden], float(Q_ACT_V5), 0.0, float(Q_ACT_V5))
        crelu_sq = _ste_round_clamp(crelu.square(), float(Q_ACT_V5), 0.0, float(Q_ACT_V5))
        h1 = torch.cat((crelu, crelu_sq), dim=-1)

        if bf16_dense:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                acc1_mm = torch.matmul(h1, fc1_mat).float()
        else:
            acc1_mm = torch.matmul(h1, fc1_mat)
        acc1 = acc1_mm.view(batch, self.num_buckets, L3_SIZE_V5)[row_idx, buckets] + fc1_b_q[buckets]
        h2_lin = _ste_round_clamp(acc1, float(Q_ACT_V5), 0.0, float(Q_ACT_V5))
        if self.l3_screlu:
            h2 = _ste_round_clamp(h2_lin.square(), float(Q_ACT_V5), 0.0, float(Q_ACT_V5))
        else:
            h2 = h2_lin

        if bf16_dense:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                fc2_mm = torch.matmul(h2, fc2_w_q.transpose(0, 1)).float()
        else:
            fc2_mm = torch.matmul(h2, fc2_w_q.transpose(0, 1))
        fc2 = fc2_mm[row_idx, buckets] + fc2_b_q[buckets]
        out_cp = (fc2 + skip) * float(EVAL_SCALE)
        if psqt_stm is not None and psqt_ntm is not None:
            psqt_diff = 0.5 * (psqt_stm[row_idx, buckets].float() - psqt_ntm[row_idx, buckets].float())
            out_cp = out_cp + psqt_diff * float(EVAL_SCALE)
        if return_ft_out:
            return out_cp, ft_out
        return out_cp

    def forward(
        self,
        stm_indices: Tensor,
        stm_offsets: Tensor,
        ntm_indices: Tensor,
        ntm_offsets: Tensor,
        buckets: Tensor | None = None,
    ) -> Tensor:
        acc_stm = self._accumulate_csr(stm_indices, stm_offsets)
        acc_ntm = self._accumulate_csr(ntm_indices, ntm_offsets)
        psqt_stm = self._accumulate_psqt_csr(stm_indices, stm_offsets)
        psqt_ntm = self._accumulate_psqt_csr(ntm_indices, ntm_offsets)
        if buckets is None:
            n = acc_stm.shape[0]
            counts = torch.empty(n, dtype=torch.long, device=stm_indices.device)
            for i in range(n):
                seg = stm_indices[int(stm_offsets[i]) : int(stm_offsets[i + 1])]
                counts[i] = (seg < self.ps_limit).sum()
            buckets = torch.clamp((counts - 2) // 4, 0, self.num_buckets - 1)
        out = self._forward_acc(
            acc_stm,
            acc_ntm,
            buckets,
            psqt_stm=psqt_stm,
            psqt_ntm=psqt_ntm,
            use_bf16=False,
            return_ft_out=False,
        )
        assert isinstance(out, Tensor)
        return out

    @torch.no_grad()
    def folded_ft_weight(self, dtype: torch.dtype = torch.float64) -> Tensor:
        """Mathematically fold all 3 virtual factorizer tables into [num_features, L1]."""
        nf = self.num_features
        eff = self.ft.weight[:nf].detach().to(dtype=dtype).clone()
        if self.use_factorizer:
            ps_limit = self.ps_limit
            l1 = self.l1_size
            vps = self.ft_virtual_ps.weight[:HALF_PS_FEATURES].detach().to(dtype=dtype)
            vkz = self.ft_virtual_kz.weight[: self.king_zones * HALF_PS_FEATURES].detach().to(dtype=dtype)
            vth = self.ft_virtual_threat.weight[:THREAT_TYPES_V5].detach().to(dtype=dtype)
            eff[:ps_limit].view(self.king_buckets, HALF_PS_FEATURES, l1).add_(vps.unsqueeze(0))
            eff[:ps_limit].view(self.king_zones, 4, HALF_PS_FEATURES, l1).add_(
                vkz.view(self.king_zones, 1, HALF_PS_FEATURES, l1)
            )
            eff[ps_limit:nf].view(THREAT_TYPES_V5, 64, l1).add_(vth.unsqueeze(1))
        return eff

    @torch.no_grad()
    def folded_psqt_weight(self, dtype: torch.dtype = torch.float64) -> Tensor | None:
        """Mathematically fold all 3 virtual PSQT factorizers into [num_features, OUTPUT_BUCKETS]."""
        if not self.use_psqt or self.psqt is None:
            return None
        nf = self.num_features
        eff = self.psqt.weight[:nf].detach().to(dtype=dtype).clone()
        if self.use_factorizer:
            assert self.psqt_virtual_ps is not None
            assert self.psqt_virtual_kz is not None
            assert self.psqt_virtual_threat is not None
            ps_limit = self.ps_limit
            b = OUTPUT_BUCKETS
            vps = self.psqt_virtual_ps.weight[:HALF_PS_FEATURES].detach().to(dtype=dtype)
            vkz = self.psqt_virtual_kz.weight[: self.king_zones * HALF_PS_FEATURES].detach().to(dtype=dtype)
            vth = self.psqt_virtual_threat.weight[:THREAT_TYPES_V5].detach().to(dtype=dtype)
            eff[:ps_limit].view(self.king_buckets, HALF_PS_FEATURES, b).add_(vps.unsqueeze(0))
            eff[:ps_limit].view(self.king_zones, 4, HALF_PS_FEATURES, b).add_(
                vkz.view(self.king_zones, 1, HALF_PS_FEATURES, b)
            )
            eff[ps_limit:nf].view(THREAT_TYPES_V5, 64, b).add_(vth.unsqueeze(1))
        return eff

    @torch.no_grad()
    def fold_factorizers_(self) -> DeepThreatNnue:
        """Fold virtual factorizers in-place into ft.weight[:num_features] (and psqt) and zero virtual tables."""
        nf = self.num_features
        eff = self.folded_ft_weight(dtype=self.ft.weight.dtype)
        self.ft.weight[:nf].copy_(eff)
        self.ft.weight[nf].zero_()
        self.ft_virtual_ps.weight.zero_()
        self.ft_virtual_kz.weight.zero_()
        self.ft_virtual_threat.weight.zero_()
        if self.use_psqt and self.psqt is not None:
            eff_p = self.folded_psqt_weight(dtype=self.psqt.weight.dtype)
            assert eff_p is not None
            self.psqt.weight[:nf].copy_(eff_p)
            self.psqt.weight[nf].zero_()
            assert self.psqt_virtual_ps is not None
            assert self.psqt_virtual_kz is not None
            assert self.psqt_virtual_threat is not None
            self.psqt_virtual_ps.weight.zero_()
            self.psqt_virtual_kz.weight.zero_()
            self.psqt_virtual_threat.weight.zero_()
        return self

    @torch.no_grad()
    def clamp_quant_ranges(self) -> None:
        ft_lim = 1.98
        virt_lim = 0.66
        dense_lim = 127.0 / float(Q_L_V5)
        nf = self.num_features
        kz_pad = self.king_zones * HALF_PS_FEATURES
        _foreach_clamp_sym_([self.ft.weight, self.ft_bias], ft_lim)
        _foreach_clamp_sym_(
            [self.ft_virtual_ps.weight, self.ft_virtual_kz.weight, self.ft_virtual_threat.weight],
            virt_lim,
        )
        _foreach_clamp_sym_([self.fc0_weight, self.fc1_weight, self.fc2_weight], dense_lim)
        pad_rows: list[Tensor] = [
            self.ft.weight[nf],
            self.ft_virtual_ps.weight[HALF_PS_FEATURES],
            self.ft_virtual_kz.weight[kz_pad],
            self.ft_virtual_threat.weight[THREAT_TYPES_V5],
        ]
        if self.use_psqt and self.psqt is not None:
            psqt_lim = 25.0
            assert self.psqt_virtual_ps is not None
            assert self.psqt_virtual_kz is not None
            assert self.psqt_virtual_threat is not None
            _foreach_clamp_sym_(
                [
                    self.psqt.weight,
                    self.psqt_virtual_ps.weight,
                    self.psqt_virtual_kz.weight,
                    self.psqt_virtual_threat.weight,
                ],
                psqt_lim,
            )
            pad_rows.extend(
                (
                    self.psqt.weight[nf],
                    self.psqt_virtual_ps.weight[HALF_PS_FEATURES],
                    self.psqt_virtual_kz.weight[kz_pad],
                    self.psqt_virtual_threat.weight[THREAT_TYPES_V5],
                )
            )
        _foreach_zero_rows_(pad_rows)

    def _accumulate_pair_cuda_csr(
        self,
        stm_pad: Tensor,
        ntm_pad: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        """Fold virtual factorizers into effective tables and run padding-free CSR EmbeddingBag.

        Eliminates CUDA backward atomicAdd contention on padding_idx and the 12-row threat
        factorizer table while preserving mathematically identical forward outputs and gradients.
        """
        both = torch.cat((stm_pad, ntm_pad), dim=0)
        mask = both < self.num_features
        flat_idx = both[mask]
        lens = mask.sum(dim=1, dtype=torch.int32)
        offs = torch.zeros(both.shape[0], dtype=torch.int32, device=both.device)
        if both.shape[0] > 1:
            offs[1:] = lens[:-1].cumsum(0)
        eff_ft = self._effective_ft_table(dtype=torch.bfloat16 if self.bf16_ft else None)
        acc_both = F.embedding_bag(flat_idx, eff_ft, offsets=offs, mode="sum")
        if self.bf16_ft:
            acc_both = acc_both.float()
        acc_both = acc_both + self.ft_bias
        acc_stm, acc_ntm = acc_both.chunk(2, dim=0)
        if self.use_psqt and self.psqt is not None:
            eff_p = self._effective_psqt_table()
            assert eff_p is not None
            p_both = F.embedding_bag(flat_idx, eff_p, offsets=offs, mode="sum")
            psqt_stm, psqt_ntm = p_both.chunk(2, dim=0)
        else:
            psqt_stm, psqt_ntm = None, None
        return acc_stm, acc_ntm, psqt_stm, psqt_ntm

    def forward_padded_with_act(
        self,
        stm_pad: Tensor,
        ntm_pad: Tensor,
        buckets: Tensor | None = None,
        *,
        use_bf16: bool = False,
    ) -> tuple[Tensor, Tensor]:
        if stm_pad.is_cuda and stm_pad.shape[1] == ntm_pad.shape[1]:
            acc_stm, acc_ntm, psqt_stm, psqt_ntm = self._accumulate_pair_cuda_csr(stm_pad, ntm_pad)
        else:
            both_pad = torch.cat((stm_pad, ntm_pad), dim=0) if stm_pad.shape[1] == ntm_pad.shape[1] else None
            both_virtual = (
                self._virtual_indices(both_pad)
                if (both_pad is not None and self.use_factorizer)
                else None
            )
            acc_stm, acc_ntm = self._accumulate_pair_padded(
                stm_pad, ntm_pad, both_pad=both_pad, both_virtual=both_virtual
            )
            psqt_stm, psqt_ntm = self._accumulate_psqt_pair_padded(
                stm_pad, ntm_pad, both_pad=both_pad, both_virtual=both_virtual
            )
        if buckets is None:
            piece_counts = (stm_pad < self.ps_limit).sum(dim=1)
            buckets = torch.clamp((piece_counts - 2) // 4, 0, self.num_buckets - 1)
        out = self._forward_acc(
            acc_stm,
            acc_ntm,
            buckets,
            psqt_stm=psqt_stm,
            psqt_ntm=psqt_ntm,
            use_bf16=use_bf16,
            return_ft_out=True,
        )
        assert isinstance(out, tuple)
        return out

    def forward_padded(
        self,
        stm_pad: Tensor,
        ntm_pad: Tensor,
        buckets: Tensor | None = None,
        *,
        use_bf16: bool = False,
    ) -> Tensor:
        if stm_pad.is_cuda and stm_pad.shape[1] == ntm_pad.shape[1]:
            acc_stm, acc_ntm, psqt_stm, psqt_ntm = self._accumulate_pair_cuda_csr(stm_pad, ntm_pad)
        else:
            both_pad = torch.cat((stm_pad, ntm_pad), dim=0) if stm_pad.shape[1] == ntm_pad.shape[1] else None
            both_virtual = (
                self._virtual_indices(both_pad)
                if (both_pad is not None and self.use_factorizer)
                else None
            )
            acc_stm, acc_ntm = self._accumulate_pair_padded(
                stm_pad, ntm_pad, both_pad=both_pad, both_virtual=both_virtual
            )
            psqt_stm, psqt_ntm = self._accumulate_psqt_pair_padded(
                stm_pad, ntm_pad, both_pad=both_pad, both_virtual=both_virtual
            )
        if buckets is None:
            piece_counts = (stm_pad < self.ps_limit).sum(dim=1)
            buckets = torch.clamp((piece_counts - 2) // 4, 0, self.num_buckets - 1)
        out = self._forward_acc(
            acc_stm,
            acc_ntm,
            buckets,
            psqt_stm=psqt_stm,
            psqt_ntm=psqt_ntm,
            use_bf16=use_bf16,
            return_ft_out=False,
        )
        assert isinstance(out, Tensor)
        return out

    @torch.no_grad()
    def evaluate_fen_cp(self, fen: str, device: torch.device) -> float:
        wf, bf, stm = (
            extract_fen_features_v6(fen)
            if self.king_buckets == KING_BUCKETS_V6
            else extract_fen_features_v5(fen)
        )
        sf, nf = (wf, bf) if stm == WHITE else (bf, wf)
        s_t = torch.tensor([sf], dtype=torch.int32, device=device)
        n_t = torch.tensor([nf], dtype=torch.int32, device=device)
        return float(self.forward_padded(s_t, n_t).item())


@torch.no_grad()
def verify_factorizer_folding(
    model: DeepThreatNnue,
    *,
    n_samples: int = 16,
    seed: int = 0,
) -> float:
    """Verify exact mathematical parity (< 1e-5) between unfolded 3-tier factorizer and folded FT/PSQT."""
    device = model.ft.weight.device
    nf = model.num_features
    gen = torch.Generator(device="cpu").manual_seed(seed)
    stm_ps = torch.randint(0, model.ps_limit, (n_samples, 24), generator=gen, dtype=torch.int32)
    stm_th = torch.randint(model.ps_limit, nf, (n_samples, 8), generator=gen, dtype=torch.int32)
    pad_t = torch.full((n_samples, 4), nf, dtype=torch.int32)
    stm = torch.cat((stm_ps, stm_th, pad_t), dim=1).to(device)
    ntm_ps = torch.randint(0, model.ps_limit, (n_samples, 24), generator=gen, dtype=torch.int32)
    ntm_th = torch.randint(model.ps_limit, nf, (n_samples, 8), generator=gen, dtype=torch.int32)
    ntm = torch.cat((ntm_ps, ntm_th, pad_t), dim=1).to(device)

    acc_unfolded_s = model._accumulate_padded(stm)
    acc_unfolded_n = model._accumulate_padded(ntm)

    folded_w = model.folded_ft_weight(dtype=torch.float32)
    folded_pad = torch.cat((folded_w, folded_w.new_zeros((1, model.l1_size))), dim=0)
    acc_folded_s = torch.nn.functional.embedding_bag(stm, folded_pad, mode="sum", padding_idx=nf) + model.ft_bias
    acc_folded_n = torch.nn.functional.embedding_bag(ntm, folded_pad, mode="sum", padding_idx=nf) + model.ft_bias
    max_diff = float(
        max(
            (acc_unfolded_s - acc_folded_s).abs().max().item(),
            (acc_unfolded_n - acc_folded_n).abs().max().item(),
        )
    )
    if model.use_psqt:
        p_unf_s, p_unf_n = model._accumulate_psqt_pair_padded(stm, ntm)
        folded_p = model.folded_psqt_weight(dtype=torch.float32)
        assert p_unf_s is not None and p_unf_n is not None and folded_p is not None
        folded_p_pad = torch.cat((folded_p, folded_p.new_zeros((1, OUTPUT_BUCKETS))), dim=0)
        p_fold_s = torch.nn.functional.embedding_bag(stm, folded_p_pad, mode="sum", padding_idx=nf)
        p_fold_n = torch.nn.functional.embedding_bag(ntm, folded_p_pad, mode="sum", padding_idx=nf)
        max_diff = max(
            max_diff,
            float((p_unf_s - p_fold_s).abs().max().item()),
            float((p_unf_n - p_fold_n).abs().max().item()),
        )
    return max_diff


def _split_quantized_tensor(w: Tensor, mult: int, scale: float) -> list[Tensor]:
    """Split a quantized weight slice into `mult` parts whose int8-quantized sum equals round(w * scale)."""
    if mult <= 1:
        return [w.clone()]
    q = torch.round(w * scale).to(torch.int32)
    base = torch.div(q, mult, rounding_mode="trunc")
    rem = q - base * mult
    step = torch.sign(rem).to(torch.int32)
    rem_abs = rem.abs()
    zeros = torch.zeros_like(step)
    parts: list[Tensor] = []
    for k in range(mult):
        q_k = base + torch.where(k < rem_abs, step, zeros)
        parts.append(q_k.to(dtype=w.dtype) / scale)
    return parts


def _expand_v5_rows_to_v6(rows_v5: Tensor) -> Tensor:
    """Losslessly expand a [NUM_FEATURES_V5, D] feature table to [NUM_FEATURES_V6, D] via exact king-bucket mapping."""
    d = rows_v5.shape[1]
    out = rows_v5.new_empty((NUM_FEATURES_V6, d))
    ps_v5 = KING_BUCKETS_V5 * HALF_PS_FEATURES
    ps_v6 = KING_BUCKETS_V6 * HALF_PS_FEATURES
    for kb6 in range(KING_BUCKETS_V6):
        kb5 = v6_to_v5_king_bucket(kb6)
        out[kb6 * HALF_PS_FEATURES : (kb6 + 1) * HALF_PS_FEATURES].copy_(
            rows_v5[kb5 * HALF_PS_FEATURES : (kb5 + 1) * HALF_PS_FEATURES]
        )
    out[ps_v6:NUM_FEATURES_V6].copy_(rows_v5[ps_v5:NUM_FEATURES_V5])
    return out


@torch.no_grad()
def load_fnnue_v5_model(
    path: Path | str,
    *,
    target_l1: int | None = None,
    target_king_buckets: int | None = None,
    target_l2: int | None = None,
    use_psqt: bool | None = None,
    use_factorizer: bool = True,
    noise_std: float = 1e-5,
    seed: int = 42,
) -> DeepThreatNnue:
    """Load an FNNUE005/006/007 .fnnue file with optional lossless V5->V6 bucket expansion and Net2WiderNet."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < HEADER_LEN + 4:
        raise ValueError(f"{p}: FNNUE005/006/007 file too short ({len(raw)} bytes)")
    magic, num_feats, old_l1, qa, qb, scale, buckets = struct.unpack("<8sIIHHHH", raw[:HEADER_LEN])
    if magic == MAGIC_V5:
        has_psqt = False
        is_file_v7 = False
        old_kb = KING_BUCKETS_V5
        expected_feats = NUM_FEATURES_V5
    elif magic in (MAGIC_V6, MAGIC_V7):
        has_psqt = True
        is_file_v7 = magic == MAGIC_V7
        if num_feats == NUM_FEATURES_V6:
            old_kb = KING_BUCKETS_V6
            expected_feats = NUM_FEATURES_V6
        elif num_feats == NUM_FEATURES_V5:
            old_kb = KING_BUCKETS_V5
            expected_feats = NUM_FEATURES_V5
        else:
            raise ValueError(f"{p}: unsupported {magic!r} num_feats={num_feats}")
    else:
        raise ValueError(
            f"{p}: expected {MAGIC_V5!r}, {MAGIC_V6!r}, or {MAGIC_V7!r}, got {magic!r}"
        )

    if (
        num_feats != expected_feats
        or old_l1 < 64
        or old_l1 > L1_MAX
        or old_l1 % 64 != 0
        or qa != QA
        or qb != Q_L_V5
        or scale != EVAL_SCALE
        or buckets != OUTPUT_BUCKETS
    ):
        raise ValueError(
            f"{p}: incompatible FNNUE005/006/007 header (feats={num_feats}, l1={old_l1}, qa={qa}, qb={qb}, scale={scale}, buckets={buckets})"
        )

    old_l2 = L2_SIZE_V7 if is_file_v7 else L2_SIZE_V5
    old_fc1_cols = FC1_IN_V7 if is_file_v7 else 32
    old_fc1_in = 2 * (old_l2 - 1)
    if target_l2 is not None and int(target_l2) != old_l2:
        raise ValueError(
            f"{p}: cannot widen across deep-head architectures (file L2={old_l2}, target L2={target_l2})"
        )
    per_bucket = (
        old_l1 * old_l2
        + old_l2 * 4
        + L3_SIZE_V5 * old_fc1_cols
        + L3_SIZE_V5 * 4
        + L3_SIZE_V5
        + 4
    )
    psqt_bytes = expected_feats * OUTPUT_BUCKETS * 4 if has_psqt else 0
    expected_len = HEADER_LEN + old_l1 * 2 + expected_feats * old_l1 * 2 + psqt_bytes + OUTPUT_BUCKETS * per_bucket + 4
    if len(raw) != expected_len:
        raise ValueError(f"{p}: invalid {magic!r} file size {len(raw)} != {expected_len}")

    stored_crc = struct.unpack("<I", raw[-4:])[0]
    actual_crc = zlib.crc32(raw[:-4]) & 0xFFFF_FFFF
    if stored_crc != actual_crc:
        raise ValueError(f"{p}: CRC32 mismatch {stored_crc:#010x} != {actual_crc:#010x}")

    off = HEADER_LEN
    ft_biases_np = np.frombuffer(raw, dtype="<i2", count=old_l1, offset=off).astype(np.float32) / float(QA)
    off += old_l1 * 2
    ft_weights_np = (
        np.frombuffer(raw, dtype="<i2", count=expected_feats * old_l1, offset=off)
        .reshape(expected_feats, old_l1)
        .astype(np.float32)
        / float(QA)
    )
    off += expected_feats * old_l1 * 2

    psqt_weights_np: np.ndarray | None = None
    if has_psqt:
        psqt_weights_np = (
            np.frombuffer(raw, dtype="<i4", count=expected_feats * OUTPUT_BUCKETS, offset=off)
            .reshape(expected_feats, OUTPUT_BUCKETS)
            .astype(np.float32)
            / float(EVAL_SCALE * PSQT_SCALE_V6)
        )
        off += psqt_bytes

    fc0_w_np = np.empty((OUTPUT_BUCKETS, old_l1, old_l2), dtype=np.float32)
    fc0_b_np = np.empty((OUTPUT_BUCKETS, old_l2), dtype=np.float32)
    fc1_w_np = np.empty((OUTPUT_BUCKETS, L3_SIZE_V5, old_fc1_in), dtype=np.float32)
    fc1_b_np = np.empty((OUTPUT_BUCKETS, L3_SIZE_V5), dtype=np.float32)
    fc2_w_np = np.empty((OUTPUT_BUCKETS, L3_SIZE_V5), dtype=np.float32)
    fc2_b_np = np.empty((OUTPUT_BUCKETS,), dtype=np.float32)

    bias_scale = float(Q_ACT_V5 * Q_L_V5)
    for b in range(OUTPUT_BUCKETS):
        fc0_bytes = old_l1 * old_l2
        fc0_w_np[b] = (
            np.frombuffer(raw, dtype="<i1", count=fc0_bytes, offset=off)
            .reshape(old_l1 // 4, old_l2, 4)
            .transpose(0, 2, 1)
            .reshape(old_l1, old_l2)
            .astype(np.float32)
            / float(Q_L_V5)
        )
        off += fc0_bytes
        fc0_b_np[b] = np.frombuffer(raw, dtype="<i4", count=old_l2, offset=off).astype(np.float32) / bias_scale
        off += old_l2 * 4
        fc1_full = (
            np.frombuffer(raw, dtype="<i1", count=L3_SIZE_V5 * old_fc1_cols, offset=off)
            .reshape(L3_SIZE_V5, old_fc1_cols)
            .astype(np.float32)
            / float(Q_L_V5)
        )
        if is_file_v7:
            fc1_w_np[b, :, :31] = fc1_full[:, :31]
            fc1_w_np[b, :, 31:62] = fc1_full[:, 32:63]
        else:
            fc1_w_np[b] = fc1_full[:, :30]
        off += L3_SIZE_V5 * old_fc1_cols
        fc1_b_np[b] = np.frombuffer(raw, dtype="<i4", count=L3_SIZE_V5, offset=off).astype(np.float32) / bias_scale
        off += L3_SIZE_V5 * 4
        fc2_w_np[b] = np.frombuffer(raw, dtype="<i1", count=L3_SIZE_V5, offset=off).astype(np.float32) / float(Q_L_V5)
        off += L3_SIZE_V5
        fc2_b_np[b] = float(struct.unpack("<i", raw[off : off + 4])[0]) / bias_scale
        off += 4

    new_l1 = old_l1 if target_l1 is None else int(target_l1)
    if new_l1 < old_l1:
        raise ValueError(f"Net2WiderNet cannot shrink L1 ({old_l1} -> {new_l1})")
    if new_l1 > L1_MAX or new_l1 % 64 != 0:
        raise ValueError(f"target_l1 must be a multiple of 64 in [{old_l1}, {L1_MAX}], got {new_l1}")

    new_kb = old_kb if target_king_buckets is None else int(target_king_buckets)
    if new_kb < old_kb or new_kb not in (KING_BUCKETS_V5, KING_BUCKETS_V6):
        raise ValueError(f"cannot map king_buckets {old_kb} -> {new_kb}")
    want_psqt = bool(has_psqt or new_kb == KING_BUCKETS_V6) if use_psqt is None else bool(use_psqt)

    net = DeepThreatNnue(
        l1_size=new_l1,
        num_buckets=OUTPUT_BUCKETS,
        king_buckets=new_kb,
        use_psqt=want_psqt,
        use_factorizer=use_factorizer,
        l2_size=old_l2,
        l3_screlu=is_file_v7,
    )
    nf_new = net.num_features
    # Weights loaded from .fnnue are already folded, so start virtual factorizer residuals at 0.
    net.ft_virtual_ps.weight.zero_()
    net.ft_virtual_kz.weight.zero_()
    net.ft_virtual_threat.weight.zero_()
    net.fc0_bias.copy_(torch.from_numpy(fc0_b_np))
    net.fc1_weight.copy_(torch.from_numpy(fc1_w_np))
    net.fc1_bias.copy_(torch.from_numpy(fc1_b_np))
    net.fc2_weight.copy_(torch.from_numpy(fc2_w_np))
    net.fc2_bias.copy_(torch.from_numpy(fc2_b_np))

    ft_w_old = torch.from_numpy(ft_weights_np)
    if old_kb == KING_BUCKETS_V5 and new_kb == KING_BUCKETS_V6:
        ft_w_old = _expand_v5_rows_to_v6(ft_w_old)
    ft_b_old = torch.from_numpy(ft_biases_np)
    fc0_w_old = torch.from_numpy(fc0_w_np)

    if net.use_psqt and net.psqt is not None:
        net.psqt.weight.zero_()
        assert net.psqt_virtual_ps is not None
        assert net.psqt_virtual_kz is not None
        assert net.psqt_virtual_threat is not None
        net.psqt_virtual_ps.weight.zero_()
        net.psqt_virtual_kz.weight.zero_()
        net.psqt_virtual_threat.weight.zero_()
        if psqt_weights_np is not None:
            psqt_old = torch.from_numpy(psqt_weights_np)
            if old_kb == KING_BUCKETS_V5 and new_kb == KING_BUCKETS_V6:
                psqt_old = _expand_v5_rows_to_v6(psqt_old)
            net.psqt.weight[:nf_new].copy_(psqt_old)
            net.psqt.weight[nf_new].zero_()

    if new_l1 == old_l1:
        net.ft.weight[:nf_new].copy_(ft_w_old)
        net.ft.weight[nf_new].zero_()
        net.ft_bias.copy_(ft_b_old)
        net.fc0_weight.copy_(fc0_w_old)
        return net

    old_half = old_l1 // 2
    new_half = new_l1 // 2
    extra = new_half - old_half

    # Rank existing pairs by outgoing fc0 L2 energy so highest-impact neurons are split first.
    pair_norm = (
        fc0_w_old[:, :old_half, :].square().sum(dim=(0, 2))
        + fc0_w_old[:, old_half:, :].square().sum(dim=(0, 2))
    )
    ranked_parents = torch.argsort(pair_norm, descending=True).tolist()

    # Map each parent pair p -> list of destination pair indices [p, child_1, ...].
    parent_to_dests: list[list[int]] = [[j] for j in range(old_half)]
    for k in range(extra):
        parent_j = int(ranked_parents[k % old_half])
        parent_to_dests[parent_j].append(old_half + k)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    net.ft.weight.zero_()
    net.ft_bias.zero_()
    net.fc0_weight.zero_()

    for p_idx, dests in enumerate(parent_to_dests):
        mult = len(dests)
        stm_splits = _split_quantized_tensor(fc0_w_old[:, p_idx, :], mult, float(Q_L_V5))
        ntm_splits = _split_quantized_tensor(fc0_w_old[:, p_idx + old_half, :], mult, float(Q_L_V5))
        for copy_i, dst_j in enumerate(dests):
            net.ft.weight[:nf_new, dst_j].copy_(ft_w_old[:, p_idx])
            net.ft.weight[:nf_new, dst_j + new_half].copy_(ft_w_old[:, p_idx + old_half])
            net.ft_bias[dst_j] = ft_b_old[p_idx]
            net.ft_bias[dst_j + new_half] = ft_b_old[p_idx + old_half]
            if copy_i > 0 and noise_std > 0.0:
                # Tiny symmetry-breaking noise well below 0.5/QA keeps initial output function-preserving.
                n_a = torch.randn((nf_new,), generator=gen, dtype=torch.float32) * float(noise_std)
                n_b = torch.randn((nf_new,), generator=gen, dtype=torch.float32) * float(noise_std)
                net.ft.weight[:nf_new, dst_j].add_(n_a)
                net.ft.weight[:nf_new, dst_j + new_half].add_(n_b)
            net.fc0_weight[:, dst_j, :].copy_(stm_splits[copy_i])
            net.fc0_weight[:, dst_j + new_half, :].copy_(ntm_splits[copy_i])

    net.ft.weight[nf_new].zero_()
    return net


def widen_fnnue_v5(
    path: Path | str,
    target_l1: int,
    *,
    target_king_buckets: int | None = None,
    target_l2: int | None = None,
    use_psqt: bool | None = None,
    use_factorizer: bool = True,
    noise_std: float = 1e-5,
    seed: int = 42,
) -> DeepThreatNnue:
    """Alias for lossless Pairwise-SCReLU Net2WiderNet widening (and optional V5->V6 upgrade)."""
    return load_fnnue_v5_model(
        path,
        target_l1=target_l1,
        target_king_buckets=target_king_buckets,
        target_l2=target_l2,
        use_psqt=use_psqt,
        use_factorizer=use_factorizer,
        noise_std=noise_std,
        seed=seed,
    )


@torch.no_grad()
def adversarial_hot_split(
    model: DeepThreatNnue,
    optimizer: torch.optim.Optimizer | None,
    fire_rate: Tensor,
    surprise_energy: Tensor,
    *,
    dormant_thresh: float = 0.01,
    max_frac: float = 0.20,
    noise_std: float = 0.004,
    seed: int | None = None,
) -> int:
    """Recycle dormant pairwise neurons via 50% Continual-Backprop re-init and 50% hot-parent split."""
    half = model.l1_size // 2
    nf = model.num_features
    device = model.ft.weight.device
    fr = fire_rate.detach().to(device=device, dtype=torch.float32).reshape(half)
    se = surprise_energy.detach().to(device=device, dtype=torch.float32).reshape(half)

    dormant_idx = torch.nonzero(fr < float(dormant_thresh), as_tuple=False).squeeze(1)
    if dormant_idx.numel() == 0:
        return 0
    active_idx = torch.nonzero(fr >= float(dormant_thresh), as_tuple=False).squeeze(1)

    cap = max(1, int(half * float(max_frac)))
    k = min(int(dormant_idx.numel()), cap)
    if k <= 0:
        return 0

    # Pick lowest-firing dormant neurons first; deadest 50% get fresh re-init, rest clone hot parents.
    dorm_order = torch.argsort(fr[dormant_idx], descending=False)[:k]
    children = dormant_idx[dorm_order].tolist()
    if active_idx.numel() == 0:
        n_clone = 0
        n_reinit = k
    else:
        n_reinit = k // 2
        n_clone = min(k - n_reinit, int(active_idx.numel()))
        n_reinit = k - n_clone
    reinit_children = children[:n_reinit]
    clone_children = children[n_reinit:]

    parents: list[int] = []
    if n_clone > 0:
        # Rank active pairs by surprise-weighted energy (fall back to fc0 energy if no surprise flags seen).
        active_scores = se[active_idx]
        if float(active_scores.abs().max().item()) <= 1e-12:
            fc0_e = (
                model.fc0_weight[:, :half, :].square().sum(dim=(0, 2))
                + model.fc0_weight[:, half:, :].square().sum(dim=(0, 2))
            )
            active_scores = fc0_e[active_idx]
        top_rel = torch.argsort(active_scores, descending=True)[:n_clone]
        parents = active_idx[top_rel].tolist()

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(int(seed))

    virt_tables = (model.ft_virtual_ps, model.ft_virtual_kz, model.ft_virtual_threat)
    reset_cols: list[int] = []

    # Deadest 50%: Continual-Backprop fresh re-init with zero outgoing fc0 (exact function-preserving).
    for d_j in reinit_children:
        d_b = d_j + half
        reset_cols.extend((d_j, d_b))
        model.fc0_weight[:, d_j, :].zero_()
        model.fc0_weight[:, d_b, :].zero_()
        model.ft_bias[d_j] = _FT_BIAS_INIT
        model.ft_bias[d_b] = _FT_BIAS_INIT
        if model.use_factorizer:
            model.ft.weight[:nf, d_j].zero_()
            model.ft.weight[:nf, d_b].zero_()
            vps_dtype = model.ft_virtual_ps.weight.dtype
            model.ft_virtual_ps.weight[:HALF_PS_FEATURES, d_j].copy_(
                torch.randn((HALF_PS_FEATURES,), generator=gen, device=device, dtype=vps_dtype) * 0.03
            )
            model.ft_virtual_ps.weight[:HALF_PS_FEATURES, d_b].copy_(
                torch.randn((HALF_PS_FEATURES,), generator=gen, device=device, dtype=vps_dtype) * 0.03
            )
            model.ft_virtual_kz.weight[:-1, d_j].zero_()
            model.ft_virtual_kz.weight[:-1, d_b].zero_()
            model.ft_virtual_threat.weight[:-1, d_j].zero_()
            model.ft_virtual_threat.weight[:-1, d_b].zero_()
        else:
            ft_dtype = model.ft.weight.dtype
            model.ft.weight[:nf, d_j].copy_(
                torch.randn((nf,), generator=gen, device=device, dtype=ft_dtype) * 0.03
            )
            model.ft.weight[:nf, d_b].copy_(
                torch.randn((nf,), generator=gen, device=device, dtype=ft_dtype) * 0.03
            )

    # Remaining 50%: clone hot parent + symmetry-breaking perturbation + quantized fc0 split.
    for p_j, d_j in zip(parents, clone_children, strict=True):
        p_b = p_j + half
        d_b = d_j + half
        reset_cols.extend((p_j, d_j, p_b, d_b))

        model.ft.weight[:nf, d_j].copy_(model.ft.weight[:nf, p_j])
        model.ft.weight[:nf, d_b].copy_(model.ft.weight[:nf, p_b])
        if model.use_factorizer:
            for vt in virt_tables:
                n_rows = vt.weight.shape[0] - 1
                vt.weight[:n_rows, d_j].copy_(vt.weight[:n_rows, p_j])
                vt.weight[:n_rows, d_b].copy_(vt.weight[:n_rows, p_b])
        model.ft_bias[d_j] = model.ft_bias[p_j]
        model.ft_bias[d_b] = model.ft_bias[p_b]

        if noise_std > 0.0:
            n1 = torch.randn((nf,), generator=gen, device=device, dtype=model.ft.weight.dtype) * float(noise_std)
            n2 = torch.randn((nf,), generator=gen, device=device, dtype=model.ft.weight.dtype) * float(noise_std)
            model.ft.weight[:nf, d_j].add_(n1)
            model.ft.weight[:nf, d_b].add_(n2)

        stm_p, stm_d = _split_quantized_tensor(model.fc0_weight[:, p_j, :], 2, float(Q_L_V5))
        ntm_p, ntm_d = _split_quantized_tensor(model.fc0_weight[:, p_b, :], 2, float(Q_L_V5))
        model.fc0_weight[:, p_j, :].copy_(stm_p)
        model.fc0_weight[:, d_j, :].copy_(stm_d)
        model.fc0_weight[:, p_b, :].copy_(ntm_p)
        model.fc0_weight[:, d_b, :].copy_(ntm_d)

    # Reset Adam first/second moments for touched neuron columns/rows so recycled neurons adapt cleanly.
    if optimizer is not None and reset_cols:
        col_t = torch.tensor(reset_cols, dtype=torch.long, device=device)
        col_params = [model.ft.weight, model.ft_bias]
        if model.use_factorizer:
            col_params.extend(vt.weight for vt in virt_tables)
        for param in col_params:
            st = optimizer.state.get(param)
            if not st:
                continue
            for buf_name in ("exp_avg", "exp_avg_sq"):
                buf = st.get(buf_name)
                if isinstance(buf, Tensor):
                    if buf.ndim == 2:
                        buf[:, col_t] = 0.0
                    elif buf.ndim == 1:
                        buf[col_t] = 0.0
        st_fc0 = optimizer.state.get(model.fc0_weight)
        if st_fc0:
            for buf_name in ("exp_avg", "exp_avg_sq"):
                buf = st_fc0.get(buf_name)
                if isinstance(buf, Tensor) and buf.ndim == 3:
                    buf[:, col_t, :] = 0.0

    model.ft.weight[nf].zero_()
    return k


def avx512_group_l1_penalty(ft_out: Tensor, coeff: float) -> Tensor:
    """4-lane AVX-512 Group-L1 sparsity regularizer encouraging whole 4-neuron zero blocks."""
    if coeff <= 0.0:
        return ft_out.new_zeros(())
    bsz = ft_out.shape[0]
    grouped = ft_out.view(bsz, -1, 4)
    return float(coeff) * torch.sqrt(grouped.square().sum(dim=-1) + 1e-8).mean()


def wdl_sigmoid_mse(
    eval_cp: Tensor,
    wdl_target: Tensor,
    weight: Tensor | None = None,
    scale: float = float(EVAL_SCALE),
    loss_power: float = 2.0,
    hard_mine_beta: float = 0.0,
    qp_asymmetry: float = 0.0,
) -> Tensor:
    pred_wdl = torch.sigmoid(eval_cp.float() / scale)
    diff = pred_wdl - wdl_target.float()
    err = (
        diff.square()
        if abs(loss_power - 2.0) < 1e-6
        else diff.abs().clamp_min(1e-7).pow(loss_power)
    )
    if qp_asymmetry > 0.0:
        err = err * torch.where(diff > 0.0, 1.0 + float(qp_asymmetry), 1.0)
    eff_w = weight.float() if weight is not None else None
    if hard_mine_beta > 0.0:
        abs_err = diff.abs().detach()
        hm = 1.0 + float(hard_mine_beta) * (abs_err / abs_err.mean().clamp_min(1e-4)).clamp(0.0, 4.0)
        hm = hm / hm.mean().clamp_min(1e-6)
        eff_w = hm if eff_w is None else (eff_w * hm)
    if eff_w is not None:
        return (err * eff_w).sum() / torch.clamp(eff_w.sum(), min=1e-8)
    return err.mean()


def _make_nnue_optimizer(
    net: nn.Module,
    lr: float,
    weight_decay: float,
    device: torch.device,
    *,
    ft_weight_decay: float = 0.0,
    factorizer_weight_decay: float = 0.0,
    dense_weight_decay: float | None = None,
) -> torch.optim.Optimizer:
    """Split optimizer groups for Stockfish PR #594 style FT/factorizer/dense/bias weight decay."""
    eff_dense_wd = float(weight_decay if dense_weight_decay is None else dense_weight_decay)
    dense_params: list[nn.Parameter] = []
    ft_params: list[nn.Parameter] = []
    fact_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in net.named_parameters():
        if not param.requires_grad:
            continue
        lower = name.lower()
        if "bias" in lower or param.ndim < 2:
            no_decay_params.append(param)
        elif "virtual" in lower or lower.startswith("psqt"):
            fact_params.append(param)
        elif lower == "ft.weight" or lower.startswith("ft."):
            ft_params.append(param)
        else:
            dense_params.append(param)

    groups: list[dict[str, object]] = []
    if dense_params:
        groups.append({"params": dense_params, "weight_decay": eff_dense_wd})
    if ft_params:
        groups.append({"params": ft_params, "weight_decay": float(ft_weight_decay)})
    if fact_params:
        groups.append({"params": fact_params, "weight_decay": float(factorizer_weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})

    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, lr=lr, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, lr=lr)


def _nnue_lr_multiplier(
    step: int,
    total_steps: int,
    *,
    lr_schedule: str,
    warmup_frac: float = 0.03,
    wsd_decay_frac: float = 0.20,
    min_lr_ratio: float = 0.02,
) -> float:
    if total_steps <= 1:
        return 1.0
    warmup_steps = int(round(total_steps * max(0.0, min(0.5, warmup_frac))))
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if lr_schedule in ("wsd", "wsd_sqrt", "wsd_cosine"):
        decay_steps = max(1, int(round(total_steps * max(0.0, min(1.0, wsd_decay_frac)))))
        decay_start = max(warmup_steps, total_steps - decay_steps)
        if step < decay_start:
            return 1.0
        p = min(1.0, max(0.0, (step - decay_start) / float(max(1, total_steps - decay_start))))
        if lr_schedule == "wsd_cosine":
            return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * p))
        # Default WSD 1 - sqrt(p) cooldown (optimal under scaling laws).
        return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - math.sqrt(p))
    # Standard cosine schedule after optional linear warmup.
    denom = float(max(1, total_steps - warmup_steps))
    p = min(1.0, max(0.0, (step - warmup_steps) / denom))
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * p))


def _make_nnue_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    config: NnueTrainConfig,
) -> torch.optim.lr_scheduler.LRScheduler:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _nnue_lr_multiplier(
            s,
            total_steps,
            lr_schedule=config.lr_schedule,
            warmup_frac=config.warmup_frac,
            wsd_decay_frac=config.wsd_decay_frac,
            min_lr_ratio=config.min_lr_ratio,
        ),
    )


def _wdl_blend_at_step(step: int, total_steps: int, config: NnueTrainConfig) -> float:
    start = float(config.wdl_blend_start)
    end = float(config.wdl_blend_end)
    if abs(start - end) < 1e-9 or total_steps <= 1:
        return start
    p = min(1.0, max(0.0, float(step) / float(max(1, total_steps - 1))))
    if config.wdl_blend_schedule == "linear":
        return start + (end - start) * p
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * p))


def _compile_forward_padded(
    net: ThreatNnue | DeepThreatNnue,
    config: NnueTrainConfig,
    device: torch.device,
    *,
    with_act: bool = False,
):
    fn = net.forward_padded_with_act if (with_act and isinstance(net, DeepThreatNnue)) else net.forward_padded
    if config.compile_model and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            return torch.compile(fn, dynamic=True)
        except RuntimeError:
            pass
    return fn


def sample_from_fen(
    fen: str, wdl_target: float, weight: float = 1.0, king_buckets: int = 1
) -> NnueSample:
    if king_buckets == KING_BUCKETS_V6:
        white_feats, black_feats, stm = extract_fen_features_v6(fen)
    elif king_buckets == KING_BUCKETS_V5:
        white_feats, black_feats, stm = extract_fen_features_v5(fen)
    else:
        white_feats, black_feats, stm = extract_fen_features(fen)
        if king_buckets == KING_BUCKETS:
            white_feats = remap_v1_features_to_v3(white_feats)
            black_feats = remap_v1_features_to_v3(black_feats)
    return NnueSample(
        white_feats=tuple(white_feats),
        black_feats=tuple(black_feats),
        stm=stm,
        wdl_target=float(wdl_target),
        weight=float(weight),
    )


def load_jsonl_samples(
    paths: Sequence[Path], max_samples: int | None = None, king_buckets: int = 1
) -> list[NnueSample]:
    """Load (fen, wdl_target, weight) rows from one or more JSONL shards."""
    samples: list[NnueSample] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "fen" not in row:
                    raise ValueError(f"{path}:{line_no} missing 'fen' field")
                raw_wdl = row.get("wdl_target", row.get("wdl", row.get("result")))
                if raw_wdl is None:
                    raise ValueError(f"{path}:{line_no} missing 'wdl_target'/'wdl'/'result'")
                if isinstance(raw_wdl, list) and len(raw_wdl) == 3:
                    wdl_val = float(raw_wdl[0]) + 0.5 * float(raw_wdl[1])
                else:
                    wdl_val = float(raw_wdl)
                weight = float(row.get("weight", 1.0))
                samples.append(
                    sample_from_fen(str(row["fen"]), wdl_val, weight, king_buckets=king_buckets)
                )
                if max_samples is not None and len(samples) >= max_samples:
                    return samples
    if not samples:
        raise ValueError("no valid NNUE training samples found in input JSONL files")
    return samples


def collate_sparse_batch(
    samples: Sequence[NnueSample],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    stm_indices: list[int] = []
    stm_offsets: list[int] = [0]
    ntm_indices: list[int] = []
    ntm_offsets: list[int] = [0]
    targets: list[float] = []
    weights: list[float] = []

    for s in samples:
        if s.stm == WHITE:
            stm_f, ntm_f = s.white_feats, s.black_feats
        else:
            stm_f, ntm_f = s.black_feats, s.white_feats
        stm_indices.extend(stm_f)
        stm_offsets.append(len(stm_indices))
        ntm_indices.extend(ntm_f)
        ntm_offsets.append(len(ntm_indices))
        targets.append(s.wdl_target)
        weights.append(s.weight)

    return (
        torch.tensor(stm_indices, dtype=torch.long, device=device),
        torch.tensor(stm_offsets, dtype=torch.long, device=device),
        torch.tensor(ntm_indices, dtype=torch.long, device=device),
        torch.tensor(ntm_offsets, dtype=torch.long, device=device),
        torch.tensor(targets, dtype=torch.float32, device=device),
        torch.tensor(weights, dtype=torch.float32, device=device),
    )


def train_nnue(
    samples: Sequence[NnueSample],
    config: NnueTrainConfig,
    model: ThreatNnue | DeepThreatNnue | None = None,
) -> tuple[ThreatNnue | DeepThreatNnue, list[float]]:
    """Train ThreatNnue / DeepThreatNnue with AdamW on WDL sigmoid MSE loss and return per-step losses."""
    if not samples:
        raise ValueError("samples must be non-empty")

    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    net = model.to(device) if model is not None else ThreatNnue().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    rng = np.random.default_rng(config.seed)
    n_samples = len(samples)
    batch_sz = min(config.batch_size, n_samples)
    losses: list[float] = []

    net.train()
    for _ in range(config.steps):
        if batch_sz == n_samples:
            batch = samples
        else:
            pick = rng.choice(n_samples, size=batch_sz, replace=False)
            batch = [samples[int(i)] for i in pick]

        stm_idx, stm_off, ntm_idx, ntm_off, targets, weights = collate_sparse_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        eval_cp = net(stm_idx, stm_off, ntm_idx, ntm_off)
        loss = wdl_sigmoid_mse(eval_cp, targets, weights, scale=config.wdl_scale)
        loss.backward()
        optimizer.step()
        net.clamp_quant_ranges()
        losses.append(float(loss.detach().cpu().item()))

    return net, losses


def pack_fnnue_v5_bytes(model: DeepThreatNnue) -> bytes:
    """Fold 3-tier virtual factorizers cleanly into FT/PSQT weights and serialize to FNNUE005/006/007 bytes."""
    l1 = model.l1_size
    if l1 < 64 or l1 > L1_MAX or l1 % 64 != 0:
        raise ValueError(f"unsupported FNNUE005/006/007 l1_size={l1}")
    if model.num_buckets != OUTPUT_BUCKETS:
        raise ValueError(
            f"FNNUE005/006/007 requires num_buckets == {OUTPUT_BUCKETS}, got {model.num_buckets}"
        )
    is_v7 = bool(model.is_v7)
    has_psqt = bool(is_v7 or model.use_psqt or model.king_buckets == KING_BUCKETS_V6)
    l2 = L2_SIZE_V7 if is_v7 else L2_SIZE_V5
    fc1_cols = FC1_IN_V7 if is_v7 else 32
    num_feats = model.num_features

    with torch.no_grad():
        ft_biases_f = model.ft_bias.detach().cpu().to(torch.float64).numpy()
        eff_ft = model.folded_ft_weight(dtype=torch.float64).cpu().numpy()
        eff_psqt_t = model.folded_psqt_weight(dtype=torch.float64) if has_psqt else None
        eff_psqt = (
            eff_psqt_t.cpu().numpy()
            if eff_psqt_t is not None
            else (np.zeros((num_feats, OUTPUT_BUCKETS), dtype=np.float64) if has_psqt else None)
        )
        fc0_w_f = model.fc0_weight.detach().cpu().to(torch.float64).numpy()
        fc0_b_f = model.fc0_bias.detach().cpu().to(torch.float64).numpy()
        fc1_w_f = model.fc1_weight.detach().cpu().to(torch.float64).numpy()
        fc1_b_f = model.fc1_bias.detach().cpu().to(torch.float64).numpy()
        fc2_w_f = model.fc2_weight.detach().cpu().to(torch.float64).numpy()
        fc2_b_f = model.fc2_bias.detach().cpu().to(torch.float64).numpy()

    ft_biases_i16 = np.clip(np.rint(ft_biases_f * QA), -32767, 32767).astype("<i2")
    ft_weights_i16 = np.clip(np.rint(eff_ft * QA), -32767, 32767).astype("<i2")

    # Reshape fc0 weights from [8, L1, L2] into NNZ-SIMD order [8, L1 // 4, L2, 4].
    fc0_w_chunk = fc0_w_f.reshape(OUTPUT_BUCKETS, l1 // 4, 4, l2).transpose(0, 1, 3, 2)
    fc0_w_i8 = np.clip(np.rint(fc0_w_chunk * Q_L_V5), -127, 127).astype("<i1")
    fc0_b_i32 = np.clip(
        np.rint(fc0_b_f * Q_ACT_V5 * Q_L_V5), -2_147_483_648, 2_147_483_647
    ).astype("<i4")

    fc1_padded = np.zeros((OUTPUT_BUCKETS, L3_SIZE_V5, fc1_cols), dtype=np.float64)
    if is_v7:
        fc1_padded[:, :, :31] = fc1_w_f[:, :, :31]
        fc1_padded[:, :, 32:63] = fc1_w_f[:, :, 31:62]
    else:
        fc1_padded[:, :, :30] = fc1_w_f
    fc1_w_i8 = np.clip(np.rint(fc1_padded * Q_L_V5), -127, 127).astype("<i1")
    fc1_b_i32 = np.clip(
        np.rint(fc1_b_f * Q_ACT_V5 * Q_L_V5), -2_147_483_648, 2_147_483_647
    ).astype("<i4")

    fc2_w_i8 = np.clip(np.rint(fc2_w_f * Q_L_V5), -127, 127).astype("<i1")
    fc2_b_i32 = np.clip(
        np.rint(fc2_b_f * Q_ACT_V5 * Q_L_V5), -2_147_483_648, 2_147_483_647
    ).astype("<i4")

    magic = MAGIC_V7 if is_v7 else (MAGIC_V6 if has_psqt else MAGIC_V5)
    header = struct.pack(
        "<8sIIHHHH", magic, num_feats, l1, QA, Q_L_V5, EVAL_SCALE, OUTPUT_BUCKETS
    )
    parts: list[bytes] = [
        header,
        ft_biases_i16.tobytes(order="C"),
        ft_weights_i16.tobytes(order="C"),
    ]
    psqt_bytes = 0
    if has_psqt:
        assert eff_psqt is not None
        psqt_i32 = np.clip(
            np.rint(eff_psqt * float(EVAL_SCALE * PSQT_SCALE_V6)),
            -2_147_483_648,
            2_147_483_647,
        ).astype("<i4")
        parts.append(psqt_i32.tobytes(order="C"))
        psqt_bytes = num_feats * OUTPUT_BUCKETS * 4
    for b in range(OUTPUT_BUCKETS):
        parts.extend(
            (
                fc0_w_i8[b].tobytes(order="C"),
                fc0_b_i32[b].tobytes(order="C"),
                fc1_w_i8[b].tobytes(order="C"),
                fc1_b_i32[b].tobytes(order="C"),
                fc2_w_i8[b].tobytes(order="C"),
                fc2_b_i32[b].tobytes(order="C"),
            )
        )
    body = b"".join(parts)
    per_bucket = l1 * l2 + l2 * 4 + L3_SIZE_V5 * fc1_cols + L3_SIZE_V5 * 4 + L3_SIZE_V5 + 4
    expected_len = HEADER_LEN + l1 * 2 + num_feats * l1 * 2 + psqt_bytes + OUTPUT_BUCKETS * per_bucket + 4
    crc = zlib.crc32(body) & 0xFFFF_FFFF
    blob = body + struct.pack("<I", crc)
    if len(blob) != expected_len:
        raise ValueError(f"internal {magic!r} packing size mismatch: {len(blob)} != {expected_len}")
    return blob


def pack_fnnue_bytes(model: ThreatNnue | DeepThreatNnue) -> bytes:
    """Serialize ThreatNnue (FNNUE001-004) or DeepThreatNnue (FNNUE005) weights to bytes."""
    if isinstance(model, DeepThreatNnue):
        return pack_fnnue_v5_bytes(model)
    is_v4 = model.pairwise
    is_v3 = (not is_v4) and (model.king_buckets == KING_BUCKETS)
    expected_feats = NUM_FEATURES_V3 if (is_v4 or is_v3) else NUM_FEATURES
    if is_v4:
        if model.king_buckets != KING_BUCKETS or model.num_buckets != OUTPUT_BUCKETS:
            raise ValueError("FNNUE004 requires king_buckets == 8 and num_buckets == 8")
        if model.l1_size < 64 or model.l1_size > L1_MAX or model.l1_size % 64 != 0:
            raise ValueError(f"unsupported FNNUE004 l1_size={model.l1_size}")
    elif model.num_features != expected_feats or model.l1_size != L1_SIZE:
        raise ValueError(
            f"unsupported architecture ({model.num_features}x{model.l1_size}), "
            f"expected {expected_feats}x{L1_SIZE}"
        )
    if is_v3 and model.num_buckets != OUTPUT_BUCKETS:
        raise ValueError("FNNUE003 requires num_buckets == 8")

    with torch.no_grad():
        ft_biases_f = model.ft_bias.detach().cpu().to(torch.float64).numpy()
        ft_weights_f = model.ft.weight[: model.num_features].detach().cpu().to(torch.float64).numpy()
        out_weights_f = model.out_weight.detach().cpu().to(torch.float64).numpy()
        out_bias_f = model.out_bias.detach().cpu().to(torch.float64).numpy()

    ft_biases_i16 = np.clip(np.rint(ft_biases_f * QA), -32768, 32767).astype("<i2")
    ft_weights_i16 = np.clip(np.rint(ft_weights_f * QA), -32768, 32767).astype("<i2")
    out_weights_i8 = np.clip(np.rint(out_weights_f * QB), -127, 127).astype("<i1")

    if is_v4:
        out_biases_i32 = np.clip(
            np.rint(out_bias_f * QA * QB), -2_147_483_648, 2_147_483_647
        ).astype("<i4")
        header = struct.pack(
            "<8sIIHHHH", MAGIC_V4, NUM_FEATURES_V3, model.l1_size, QA, QB, EVAL_SCALE, OUTPUT_BUCKETS
        )
        body = b"".join(
            (
                header,
                ft_biases_i16.tobytes(order="C"),
                ft_weights_i16.tobytes(order="C"),
                out_weights_i8.tobytes(order="C"),
                out_biases_i32.tobytes(order="C"),
            )
        )
        out_width = model.l1_size // 2
        expected_len = (
            HEADER_LEN
            + model.l1_size * 2
            + NUM_FEATURES_V3 * model.l1_size * 2
            + OUTPUT_BUCKETS * (2 * out_width + 4)
            + 4
        )
    elif is_v3:
        out_biases_i32 = np.clip(
            np.rint(out_bias_f * QA * QB), -2_147_483_648, 2_147_483_647
        ).astype("<i4")
        header = struct.pack(
            "<8sIIHHHH", MAGIC_V3, NUM_FEATURES_V3, L1_SIZE, QA, QB, EVAL_SCALE, OUTPUT_BUCKETS
        )
        body = b"".join(
            (
                header,
                ft_biases_i16.tobytes(order="C"),
                ft_weights_i16.tobytes(order="C"),
                out_weights_i8.tobytes(order="C"),
                out_biases_i32.tobytes(order="C"),
            )
        )
        expected_len = FILE_LEN_V3
    elif model.num_buckets == OUTPUT_BUCKETS:
        out_biases_i32 = np.clip(
            np.rint(out_bias_f * QA * QB), -2_147_483_648, 2_147_483_647
        ).astype("<i4")
        header = struct.pack(
            "<8sIIHHHH", MAGIC_V2, NUM_FEATURES, L1_SIZE, QA, QB, EVAL_SCALE, OUTPUT_BUCKETS
        )
        body = b"".join(
            (
                header,
                ft_biases_i16.tobytes(order="C"),
                ft_weights_i16.tobytes(order="C"),
                out_weights_i8.tobytes(order="C"),
                out_biases_i32.tobytes(order="C"),
            )
        )
        expected_len = FILE_LEN_V2
    else:
        out_bias_i32 = int(
            np.clip(round(float(out_bias_f) * QA * QB), -2_147_483_648, 2_147_483_647)
        )
        header = struct.pack("<8sIIHHHH", MAGIC, NUM_FEATURES, L1_SIZE, QA, QB, EVAL_SCALE, 0)
        body = b"".join(
            (
                header,
                ft_biases_i16.tobytes(order="C"),
                ft_weights_i16.tobytes(order="C"),
                out_weights_i8.tobytes(order="C"),
                struct.pack("<i", out_bias_i32),
            )
        )
        expected_len = FILE_LEN

    crc = zlib.crc32(body) & 0xFFFF_FFFF
    blob = body + struct.pack("<I", crc)
    if len(blob) != expected_len:
        raise ValueError(f"internal FNNUE packing size mismatch: {len(blob)} != {expected_len}")
    return blob


def export_fnnue(model: ThreatNnue | DeepThreatNnue, path: Path | str) -> Path:
    """Quantize and write NNUE weights to a validated .fnnue file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pack_fnnue_bytes(model))
    return out_path


_KB_LUT = np.array([king_bucket_and_mirror_osq(s)[0] for s in range(64)], dtype=np.int16)
_MIR_LUT = np.array([7 if king_bucket_and_mirror_osq(s)[1] else 0 for s in range(64)], dtype=np.int16)
_KB_V5_LUT = np.array([king_bucket_and_mirror_v5_osq(s)[0] for s in range(64)], dtype=np.int16)
_MIR_V5_LUT = np.array([7 if king_bucket_and_mirror_v5_osq(s)[1] else 0 for s in range(64)], dtype=np.int16)

_NP_NOT_A = np.uint64(0xFEFE_FEFE_FEFE_FEFE)
_NP_NOT_H = np.uint64(0x7F7F_7F7F_7F7F_7F7F)
_NP_NOT_AB = np.uint64(0xFCFC_FCFC_FCFC_FCFC)
_NP_NOT_GH = np.uint64(0x3F3F_3F3F_3F3F_3F3F)
_DEBRUIJN_MUL = np.uint64(0x03F79D71B4CB0A89)
_DEBRUIJN_TABLE = np.full(64, -1, dtype=np.int32)
for _db_i in range(64):
    _DEBRUIJN_TABLE[(((1 << _db_i) * 0x03F79D71B4CB0A89) & _MASK_64) >> 58] = _db_i


def _kogge_ray(
    g: np.ndarray,
    empty_2: np.ndarray,
    shift: int,
    left: bool,
    step_mask: np.uint64 | None,
) -> np.ndarray:
    pr = empty_2 if step_mask is None else (empty_2 & step_mask)
    s1 = np.uint64(shift)
    s2 = np.uint64(shift * 2)
    s4 = np.uint64(shift * 4)
    if left:
        g = g | (pr & (g << s1))
        pr = pr & (pr << s1)
        g = g | (pr & (g << s2))
        pr = pr & (pr << s2)
        g = g | (pr & (g << s4))
        atk = g << s1
    else:
        g = g | (pr & (g >> s1))
        pr = pr & (pr >> s1)
        g = g | (pr & (g >> s2))
        pr = pr & (pr >> s2)
        g = g | (pr & (g >> s4))
        atk = g >> s1
    return atk if step_mask is None else (atk & step_mask)


def _reconstruct_v5_from_v1_padded(pad_mat: np.ndarray) -> np.ndarray:
    """Vectorized V1->V5 reconstruction computing exact attacks via NumPy uint64 Kogge-Stone."""
    n, cols = pad_mat.shape
    if n == 0:
        return np.empty((0, 1), dtype=np.int16)

    vals = pad_mat.astype(np.int32)
    bb = np.zeros((n, 12), dtype=np.uint64)
    row_idx = np.arange(n, dtype=np.int64)
    one = np.uint64(1)
    for c in range(cols):
        v = vals[:, c]
        m = (v >= 0) & (v < HALF_PS_FEATURES)
        if np.any(m):
            vm = v[m]
            bb[row_idx[m], vm >> 6] |= one << (vm & 63).astype(np.uint64)

    is_king = (vals >= 320) & (vals < 384)
    has_king = is_king.any(axis=1)
    first_king_col = np.argmax(is_king, axis=1)
    king_osq = np.where(has_king, vals[row_idx, first_king_col] - 320, 0).astype(np.int64)
    kb_arr = _KB_V5_LUT[king_osq].astype(np.int32)
    mir_xor = _MIR_V5_LUT[king_osq].astype(np.int32)

    ps_mask = (vals >= 0) & (vals < HALF_PS_FEATURES)
    ps_counts = ps_mask.sum(axis=1)
    max_ps = max(1, int(ps_counts.max()))
    ps_col = np.cumsum(ps_mask, axis=1) - 1
    r_sel, c_sel = np.nonzero(ps_mask)
    v_sel = vals[r_sel, c_sel]
    ps_vals = kb_arr[r_sel] * HALF_PS_FEATURES + (v_sel & ~63) + ((v_sel & 63) ^ mir_xor[r_sel])
    ps_mat = np.full((n, max_ps), NUM_FEATURES_V5, dtype=np.int16)
    ps_mat[r_sel, ps_col[r_sel, c_sel]] = ps_vals.astype(np.int16)

    occ = bb[:, 0]
    for pt in range(1, 12):
        occ = occ | bb[:, pt]
    empty = ~occ
    empty_2 = np.broadcast_to(empty[None, :], (2, n))

    diag = np.stack((bb[:, BISHOP] | bb[:, QUEEN], bb[:, 6 + BISHOP] | bb[:, 6 + QUEEN]), axis=0)
    diag_atk = (
        _kogge_ray(diag, empty_2, 9, True, _NP_NOT_A)
        | _kogge_ray(diag, empty_2, 7, True, _NP_NOT_H)
        | _kogge_ray(diag, empty_2, 7, False, _NP_NOT_A)
        | _kogge_ray(diag, empty_2, 9, False, _NP_NOT_H)
    )
    ortho = np.stack((bb[:, ROOK] | bb[:, QUEEN], bb[:, 6 + ROOK] | bb[:, 6 + QUEEN]), axis=0)
    ortho_atk = (
        _kogge_ray(ortho, empty_2, 8, True, None)
        | _kogge_ray(ortho, empty_2, 8, False, None)
        | _kogge_ray(ortho, empty_2, 1, True, _NP_NOT_A)
        | _kogge_ray(ortho, empty_2, 1, False, _NP_NOT_H)
    )
    kn = np.stack((bb[:, KNIGHT], bb[:, 6 + KNIGHT]), axis=0)
    kn_atk = (
        ((kn & _NP_NOT_H) << np.uint64(17))
        | ((kn & _NP_NOT_A) << np.uint64(15))
        | ((kn & _NP_NOT_GH) << np.uint64(10))
        | ((kn & _NP_NOT_AB) << np.uint64(6))
        | ((kn & _NP_NOT_A) >> np.uint64(17))
        | ((kn & _NP_NOT_H) >> np.uint64(15))
        | ((kn & _NP_NOT_AB) >> np.uint64(10))
        | ((kn & _NP_NOT_GH) >> np.uint64(6))
    )
    kg = np.stack((bb[:, KING], bb[:, 6 + KING]), axis=0)
    k_lr = ((kg & _NP_NOT_A) >> np.uint64(1)) | ((kg & _NP_NOT_H) << np.uint64(1))
    k_any = kg | k_lr
    kg_atk = k_lr | (k_any << np.uint64(8)) | (k_any >> np.uint64(8))

    pawn_atk_0 = ((bb[:, PAWN] & _NP_NOT_A) << np.uint64(7)) | ((bb[:, PAWN] & _NP_NOT_H) << np.uint64(9))
    pawn_atk_1 = ((bb[:, 6 + PAWN] & _NP_NOT_H) >> np.uint64(7)) | ((bb[:, 6 + PAWN] & _NP_NOT_A) >> np.uint64(9))
    atk_0 = pawn_atk_0 | kn_atk[0] | kg_atk[0] | diag_atk[0] | ortho_atk[0]
    atk_1 = pawn_atk_1 | kn_atk[1] | kg_atk[1] | diag_atk[1] | ortho_atk[1]

    threat_base = KING_BUCKETS_V5 * HALF_PS_FEATURES
    t_mat = np.full((n, 32), NUM_FEATURES_V5, dtype=np.int16)
    t_col = np.zeros(n, dtype=np.int32)
    rel_all = (
        bb[:, 0] | bb[:, 1] | bb[:, 2] | bb[:, 3] | bb[:, 4] | bb[:, 5],
        bb[:, 6] | bb[:, 7] | bb[:, 8] | bb[:, 9] | bb[:, 10] | bb[:, 11],
    )
    for rel in (0, 1):
        opp_atk = atk_1 if rel == 0 else atk_0
        own_atk = atk_0 if rel == 0 else atk_1
        opp_pawn = pawn_atk_1 if rel == 0 else pawn_atk_0
        hit = rel_all[rel] & opp_atk
        while True:
            idx = np.flatnonzero(hit)
            if idx.size == 0:
                break
            h = hit[idx]
            lsb = h & (~h + one)
            with np.errstate(over="ignore"):
                osq = _DEBRUIJN_TABLE[((lsb * _DEBRUIJN_MUL) >> np.uint64(58)).astype(np.int64)]
            v_piece = np.zeros(idx.size, dtype=np.int32)
            for p in range(1, 6):
                v_piece = np.where((bb[idx, rel * 6 + p] & lsb) != 0, p, v_piece)
            defended = ((own_atk[idx] & lsb) != 0).astype(np.int32)
            by_pawn = ((opp_pawn[idx] & lsb) != 0).astype(np.int32)
            kind = (defended << 1) | by_pawn
            osq_mir = osq ^ mir_xor[idx]
            feat = threat_base + (((rel * 6 + v_piece) * 4 + kind) * 64) + osq_mir
            col = t_col[idx]
            t_mat[idx, col] = feat.astype(np.int16)
            t_col[idx] = col + 1
            hit[idx] = h ^ lsb

    max_t = int(t_col.max())
    if max_t == 0:
        return ps_mat
    return np.concatenate((ps_mat, t_mat[:, :max_t]), axis=1)


def _remap_padded_v1_to_v3(pad_mat: np.ndarray) -> np.ndarray:
    """Vectorized zero-reingest remap of padded V1 [N, L] int16 features (pad=960) to V3 (pad=6336)."""
    is_king = (pad_mat >= 320) & (pad_mat < 384)
    has_king = is_king.any(axis=1)
    first_king_col = np.argmax(is_king, axis=1)
    rows = np.arange(pad_mat.shape[0])
    king_osq = np.where(has_king, pad_mat[rows, first_king_col] - 320, 0).astype(np.int64)
    kb_off = (_KB_LUT[king_osq].astype(np.int32) * HALF_PS_FEATURES)[:, None]
    xor_mask = _MIR_LUT[king_osq].astype(np.int32)[:, None]

    vals = pad_mat.astype(np.int32)
    is_ps = vals < HALF_PS_FEATURES
    is_threat = (vals >= HALF_PS_FEATURES) & (vals < NUM_FEATURES)
    ps_remapped = kb_off + (vals & ~63) + ((vals & 63) ^ xor_mask)
    threat_remapped = (KING_BUCKETS * HALF_PS_FEATURES) + (vals - HALF_PS_FEATURES)
    out = np.full(pad_mat.shape, NUM_FEATURES_V3, dtype=np.int16)
    out[is_ps] = ps_remapped[is_ps].astype(np.int16)
    out[is_threat] = threat_remapped[is_threat].astype(np.int16)
    return out


def _build_padded_feature_matrix(
    w_indices: np.ndarray,
    w_offsets: np.ndarray,
    b_indices: np.ndarray,
    b_offsets: np.ndarray,
    stms: np.ndarray,
    pad_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = int(stms.shape[0])
    w_lens = np.diff(w_offsets)
    b_lens = np.diff(b_offsets)
    max_len = int(max(int(w_lens.max()), int(b_lens.max()), 1))

    w_pad = np.full((n, max_len), pad_idx, dtype=np.int16)
    b_pad = np.full((n, max_len), pad_idx, dtype=np.int16)
    if w_indices.size > 0:
        w_rows = np.repeat(np.arange(n, dtype=np.int64), w_lens)
        w_cols = np.arange(w_indices.size, dtype=np.int64) - np.repeat(w_offsets[:-1], w_lens)
        w_pad[w_rows, w_cols] = w_indices
    if b_indices.size > 0:
        b_rows = np.repeat(np.arange(n, dtype=np.int64), b_lens)
        b_cols = np.arange(b_indices.size, dtype=np.int64) - np.repeat(b_offsets[:-1], b_lens)
        b_pad[b_rows, b_cols] = b_indices

    is_w = (stms == WHITE)[:, None]
    stm_pad = np.where(is_w, w_pad, b_pad)
    ntm_pad = np.where(is_w, b_pad, w_pad)
    return stm_pad, ntm_pad


def pack_jsonl_to_nnue_npz(
    jsonl_paths: Sequence[Path],
    out_npz: Path,
    *,
    wdl_scale: float = float(EVAL_SCALE),
    max_samples: int | None = None,
    arch: str = "v4",
) -> int:
    """Convert JSONL NNUE samples (including Phase 4 disagreement logs) into a packed CSR .npz shard."""
    if arch not in ("v4", "v5"):
        raise ValueError(f"unsupported arch {arch!r}; expected 'v4' or 'v5'")
    kb = KING_BUCKETS_V5 if arch == "v5" else 1
    samples = load_jsonl_samples(jsonl_paths, max_samples=max_samples, king_buckets=kb)
    if not samples:
        raise ValueError("no valid samples found in JSONL inputs")

    w_idx_list: list[int] = []
    b_idx_list: list[int] = []
    w_offsets = np.empty(len(samples) + 1, dtype=np.int64)
    b_offsets = np.empty(len(samples) + 1, dtype=np.int64)
    stms = np.empty(len(samples), dtype=np.uint8)
    cps = np.empty(len(samples), dtype=np.float32)
    wdls = np.empty(len(samples), dtype=np.float32)
    weights = np.empty(len(samples), dtype=np.float32)

    w_offsets[0] = 0
    b_offsets[0] = 0
    for i, s in enumerate(samples):
        w_idx_list.extend(s.white_feats)
        b_idx_list.extend(s.black_feats)
        w_offsets[i + 1] = len(w_idx_list)
        b_offsets[i + 1] = len(b_idx_list)
        stms[i] = s.stm
        p = min(max(float(s.wdl_target), 1e-4), 1.0 - 1e-4)
        wdls[i] = p
        cps[i] = float(wdl_scale * math.log(p / (1.0 - p)))
        weights[i] = float(s.weight)

    payload: dict[str, np.ndarray] = {
        "w_indices": np.asarray(w_idx_list, dtype=np.int16),
        "w_offsets": w_offsets,
        "b_indices": np.asarray(b_idx_list, dtype=np.int16),
        "b_offsets": b_offsets,
        "stm": stms,
        "cp": cps,
        "wdl": wdls,
        "weight": weights,
    }
    if arch == "v5":
        payload["feature_version"] = np.int32(5)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **payload)
    return len(samples)


def _enable_cuda_tf32(device: torch.device) -> None:
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _init_nnue_ema(
    net: nn.Module,
    ema_decay: float,
) -> tuple[dict[str, Tensor], list[Tensor], list[Tensor], bool] | None:
    if not (0.0 < ema_decay < 1.0):
        return None
    raw_state = net.state_dict()
    ema_state = {k: v.detach().float().clone() for k, v in raw_state.items()}
    float_dst: list[Tensor] = []
    float_src: list[Tensor] = []
    for k, dst_t in ema_state.items():
        src_t = raw_state[k]
        if src_t.is_floating_point():
            float_dst.append(dst_t)
            float_src.append(src_t)
    src_all_f32 = all(t.dtype == torch.float32 for t in float_src)
    return ema_state, float_dst, float_src, src_all_f32


def _update_nnue_ema(
    ema_bundle: tuple[dict[str, Tensor], list[Tensor], list[Tensor], bool],
    *,
    ema_decay: float,
    global_step: int,
    last_ema_step: int,
) -> int:
    _, float_dst, float_src, src_all_f32 = ema_bundle
    if not float_dst:
        return global_step + 1
    steps_since = max(1, (global_step + 1) - last_ema_step)
    eff_decay = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
    alpha = 1.0 - (eff_decay**steps_since)
    with torch.no_grad():
        srcs = (
            [t.detach() for t in float_src]
            if src_all_f32
            else [t.detach().float() for t in float_src]
        )
        torch._foreach_lerp_(float_dst, srcs, alpha)
    return global_step + 1


def _load_padded_nnue_shard(
    path: Path,
    wdl_scale: float,
    king_buckets: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Load one packed CSR .npz NNUE shard and return (stm_pad, ntm_pad, targets, weights_or_none)."""
    with np.load(path) as data:
        stms_i = np.asarray(data["stm"], dtype=np.uint8)
        if stms_i.shape[0] == 0:
            empty_i16 = np.empty((0, 0), dtype=np.int16)
            return empty_i16, empty_i16, np.empty(0, dtype=np.float32), None
        is_native_v5 = (
            "feature_version" in data.files
            and int(np.asarray(data["feature_version"]).item()) == 5
        )
        if is_native_v5 and king_buckets != KING_BUCKETS_V5:
            raise ValueError(f"{path} is a native FNNUE005 shard and requires --arch v5")
        w_off = np.asarray(data["w_offsets"], dtype=np.int64)
        b_off = np.asarray(data["b_offsets"], dtype=np.int64)
        w_idx = np.asarray(data["w_indices"], dtype=np.int16)
        b_idx = np.asarray(data["b_indices"], dtype=np.int16)
        if "wdl" in data.files:
            t_i = np.clip(np.asarray(data["wdl"], dtype=np.float32), 0.0, 1.0)
        else:
            cp_i = np.asarray(data["cp"], dtype=np.float32)
            t_i = (1.0 / (1.0 + np.exp(-np.clip(cp_i, -4000.0, 4000.0) / wdl_scale))).astype(
                np.float32
            )
        wt_i = (
            np.clip(np.asarray(data["weight"], dtype=np.float32), 0.05, 50.0)
            if "weight" in data.files
            else None
        )

    pad_idx = NUM_FEATURES_V5 if is_native_v5 else NUM_FEATURES
    stm_p, ntm_p = _build_padded_feature_matrix(
        w_idx, w_off, b_idx, b_off, stms_i, pad_idx=pad_idx
    )
    del w_idx, b_idx, w_off, b_off, stms_i
    if king_buckets == KING_BUCKETS_V5:
        if not is_native_v5:
            stm_p = _reconstruct_v5_from_v1_padded(stm_p)
            ntm_p = _reconstruct_v5_from_v1_padded(ntm_p)
    elif king_buckets == KING_BUCKETS:
        stm_p = _remap_padded_v1_to_v3(stm_p)
        ntm_p = _remap_padded_v1_to_v3(ntm_p)
    return stm_p, ntm_p, t_i, wt_i


def discover_npy_shards_with_weights(
    paths: Sequence[Path],
    dir_weights: Sequence[float] | None = None,
) -> list[tuple[dict[str, Path], float]]:
    """Discover finn-datagen `shard_*_stm_idx.npy` shard groups paired with per-input replay weights."""
    if dir_weights is not None:
        if len(dir_weights) != len(paths):
            raise ValueError(
                f"dir_weights length ({len(dir_weights)}) must match input paths ({len(paths)})"
            )
        for w in dir_weights:
            if not math.isfinite(float(w)) or float(w) <= 0.0:
                raise ValueError(f"dir_weights entries must be finite positive floats, got {w!r}")

    shards: list[tuple[dict[str, Path], float]] = []
    seen: set[Path] = set()
    for path_idx, p in enumerate(paths):
        dir_w = float(dir_weights[path_idx]) if dir_weights is not None else 1.0
        if not p.exists():
            continue
        if p.is_dir():
            stm_files = sorted(p.glob("*_stm_idx.npy"))
        elif p.is_file() and p.name.endswith("_stm_idx.npy"):
            stm_files = [p]
        else:
            continue
        for stm_p in stm_files:
            resolved = stm_p.resolve()
            if resolved in seen:
                continue
            prefix = stm_p.name[: -len("_stm_idx.npy")]
            ntm_p = stm_p.with_name(f"{prefix}_ntm_idx.npy")
            cp_p = stm_p.with_name(f"{prefix}_cp.npy")
            res_p = stm_p.with_name(f"{prefix}_res.npy")
            if not (ntm_p.is_file() and cp_p.is_file() and res_p.is_file()):
                continue
            entry: dict[str, Path] = {
                "stm_idx": stm_p,
                "ntm_idx": ntm_p,
                "cp": cp_p,
                "res": res_p,
            }
            for opt_key in ("weight", "flags", "bucket"):
                opt_p = stm_p.with_name(f"{prefix}_{opt_key}.npy")
                if opt_p.is_file():
                    entry[opt_key] = opt_p
            seen.add(resolved)
            shards.append((entry, dir_w))
    return shards


def discover_npy_shards(paths: Sequence[Path]) -> list[dict[str, Path]]:
    """Discover finn-datagen `shard_*_stm_idx.npy` shard groups from directories or explicit file paths."""
    return [sh for sh, _ in discover_npy_shards_with_weights(paths)]


def _load_npy_shard_arrays(
    shard: dict[str, Path],
    *,
    dir_weight: float = 1.0,
    flags_mask: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Load one finn-datagen .npy shard group into compact typed NumPy arrays."""
    stm = np.ascontiguousarray(np.load(shard["stm_idx"]), dtype=np.int16)
    ntm = np.ascontiguousarray(np.load(shard["ntm_idx"]), dtype=np.int16)
    cp = np.ascontiguousarray(np.load(shard["cp"]), dtype=np.int16)
    res = np.ascontiguousarray(np.load(shard["res"]), dtype=np.int8)
    n = int(cp.shape[0])
    if "weight" in shard:
        # Store uint16 weights as int16 bit-view so CUDA index_select works across all PyTorch versions.
        wt_u16 = np.ascontiguousarray(np.load(shard["weight"]), dtype=np.uint16)
        wt_i16 = wt_u16.view(np.int16)
    else:
        wt_i16 = np.full(n, 1000, dtype=np.uint16).view(np.int16)
    if abs(dir_weight - 1.0) > 1e-6:
        scaled = np.rint(wt_i16.view(np.uint16).astype(np.float32) * float(dir_weight))
        wt_i16 = np.clip(scaled, 50.0, 50000.0).astype(np.uint16).view(np.int16)
    if "flags" in shard:
        flags = np.ascontiguousarray(np.load(shard["flags"]), dtype=np.uint8)
    else:
        flags = np.zeros(n, dtype=np.uint8)
    if "bucket" in shard:
        bucket = np.ascontiguousarray(np.load(shard["bucket"]), dtype=np.uint8)
    else:
        bucket = None
    if flags_mask > 0:
        keep = (flags & np.uint8(flags_mask)) != 0
        stm = np.ascontiguousarray(stm[keep], dtype=np.int16)
        ntm = np.ascontiguousarray(ntm[keep], dtype=np.int16)
        cp = np.ascontiguousarray(cp[keep], dtype=np.int16)
        res = np.ascontiguousarray(res[keep], dtype=np.int8)
        wt_i16 = np.ascontiguousarray(wt_i16[keep], dtype=np.int16)
        flags = np.ascontiguousarray(flags[keep], dtype=np.uint8)
        if bucket is not None:
            bucket = np.ascontiguousarray(bucket[keep], dtype=np.uint8)
    return stm, ntm, cp, res, wt_i16, flags, bucket


def fit_empirical_wdl_scale(
    cp: np.ndarray,
    res: np.ndarray,
    init_scale: float = 400.0,
    *,
    flags: np.ndarray | None = None,
    max_samples: int = 500_000,
    max_abs_cp: float = 2500.0,
    loss: str = "mse",
    seed: int = 42,
) -> float:
    """Fit logistic WDL scale K in [70, 900] minimizing Brier MSE or logistic NLL vs 0.5*(res + 1)."""
    if loss not in ("mse", "nll"):
        raise ValueError(f"unsupported WDL calibration loss {loss!r}; choose 'mse' or 'nll'")
    lo_bound, hi_bound = 70.0, 900.0
    fallback = float(np.clip(float(init_scale), lo_bound, hi_bound))
    cp_arr = np.asarray(cp).ravel()
    res_arr = np.asarray(res).ravel()
    flg_arr = np.asarray(flags).ravel() if flags is not None else None
    n_total = min(int(cp_arr.shape[0]), int(res_arr.shape[0]))
    if flg_arr is not None:
        n_total = min(n_total, int(flg_arr.shape[0]))
    if n_total < 32:
        return fallback
    cp_arr = cp_arr[:n_total]
    res_arr = res_arr[:n_total]
    if flg_arr is not None:
        flg_arr = flg_arr[:n_total]

    # O(max_samples) random draw avoids allocating an O(N) permutation buffer on 100M+ datasets.
    if n_total > max_samples:
        rng = np.random.default_rng(seed)
        draw = min(n_total, max_samples * 4 if flg_arr is not None else max_samples * 2)
        idx = rng.integers(0, n_total, size=draw)
        cp_sub = cp_arr[idx].astype(np.float64, copy=False)
        res_sub = res_arr[idx].astype(np.float64, copy=False)
        flg_sub = flg_arr[idx] if flg_arr is not None else None
    else:
        cp_sub = cp_arr.astype(np.float64, copy=False)
        res_sub = res_arr.astype(np.float64, copy=False)
        flg_sub = flg_arr

    cp_cap = float(max_abs_cp)
    valid = np.isfinite(cp_sub) & np.isfinite(res_sub) & (np.abs(cp_sub) <= cp_cap)
    if flg_sub is not None:
        valid &= (flg_sub & np.uint8(FLAG_NO_OUTCOME)) == 0
    cp_f = cp_sub[valid]
    y_f = 0.5 * (res_sub[valid] + 1.0)
    if cp_f.shape[0] > max_samples:
        cp_f = cp_f[:max_samples]
        y_f = y_f[:max_samples]
    n_fit = int(cp_f.shape[0])
    if n_fit < 32 or float(np.std(cp_f)) < 1e-6:
        return fallback

    if loss == "nll":
        def _obj(k: float) -> float:
            z = np.clip(cp_f / k, -40.0, 40.0)
            return float(np.mean(np.logaddexp(0.0, z) - y_f * z))
    else:
        def _obj(k: float) -> float:
            p = 1.0 / (1.0 + np.exp(-np.clip(cp_f / k, -40.0, 40.0)))
            diff = p - y_f
            return float(np.dot(diff, diff) / float(n_fit))

    grid = np.geomspace(lo_bound, hi_bound, num=25)
    grid_vals = [_obj(float(k)) for k in grid]
    best_idx = int(np.argmin(grid_vals))
    a = float(grid[max(0, best_idx - 1)])
    b = float(grid[min(len(grid) - 1, best_idx + 1)])

    inv_phi = (math.sqrt(5.0) - 1.0) * 0.5
    c = b - (b - a) * inv_phi
    d = a + (b - a) * inv_phi
    fc = _obj(c)
    fd = _obj(d)
    for _ in range(40):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - (b - a) * inv_phi
            fc = _obj(c)
        else:
            a, c, fc = c, d, fd
            d = a + (b - a) * inv_phi
            fd = _obj(d)
    return float(np.clip(0.5 * (a + b), lo_bound, hi_bound))


def compute_bucket_balance_weights(
    buckets: np.ndarray,
    alpha: float,
    num_buckets: int = OUTPUT_BUCKETS,
    *,
    is_counts: bool = False,
) -> np.ndarray:
    """Compute inverse-power output-bucket weights clamped to [0.70, 1.80] and normalized to dataset mean 1.0."""
    if alpha <= 0.0 or buckets.size == 0:
        return np.ones(num_buckets, dtype=np.float32)
    if is_counts:
        counts = np.asarray(buckets, dtype=np.int64).ravel()[:num_buckets]
        if counts.shape[0] < num_buckets:
            counts = np.pad(counts, (0, num_buckets - counts.shape[0]))
    else:
        counts = np.bincount(
            np.asarray(buckets, dtype=np.int64).ravel(), minlength=num_buckets
        )[:num_buckets]
    total = int(counts.sum())
    if total == 0:
        return np.ones(num_buckets, dtype=np.float32)
    mean_count = float(total) / float(num_buckets)
    raw = np.clip((mean_count / np.maximum(counts, 1).astype(np.float64)) ** float(alpha), 0.70, 1.80)
    weighted_mean = float(np.dot(raw, counts.astype(np.float64))) / float(total)
    if weighted_mean <= 0.0:
        return np.ones(num_buckets, dtype=np.float32)
    return (raw / weighted_mean).astype(np.float32)


def _decode_weight_milli(wt_i16: Tensor) -> Tensor:
    return ((wt_i16.to(torch.int32) & 0xFFFF).float() * 0.001).clamp(0.05, 50.0)


def _compute_gpu_blended_wdl(
    cp_i16: Tensor,
    res_i8: Tensor,
    blend: float,
    scale: float,
    flags_u8: Tensor | None = None,
) -> Tensor:
    wdl_cp = torch.sigmoid(cp_i16.float().clamp(-4000.0, 4000.0) / float(scale))
    wdl_res = (res_i8.float() + 1.0) * 0.5
    if flags_u8 is not None:
        has_outcome = (flags_u8 & FLAG_NO_OUTCOME) == 0
        eff_blend = torch.where(has_outcome, float(blend), 1.0)
        return eff_blend * wdl_cp + (1.0 - eff_blend) * wdl_res
    return float(blend) * wdl_cp + (1.0 - float(blend)) * wdl_res


def _load_lwf_teacher(
    config: NnueTrainConfig,
    device: torch.device,
    *,
    target_king_buckets: int | None = None,
) -> DeepThreatNnue | None:
    if config.lwf_teacher_path is None or config.lwf_alpha <= 0.0:
        return None
    teacher = load_fnnue_v5_model(
        config.lwf_teacher_path,
        target_king_buckets=target_king_buckets,
        use_factorizer=False,
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def _average_state_dicts(states: Sequence[dict[str, Tensor]]) -> dict[str, Tensor]:
    if len(states) == 1:
        return {k: v.clone() for k, v in states[0].items()}
    inv_n = 1.0 / float(len(states))
    avg: dict[str, Tensor] = {}
    for k, ref in states[0].items():
        if ref.is_floating_point():
            acc = ref.float().clone()
            for st in states[1:]:
                acc.add_(st[k].float())
            avg[k] = (acc * inv_n).to(dtype=ref.dtype)
        else:
            avg[k] = ref.clone()
    return avg


def _record_soup_snapshot(
    snapshots: list[tuple[float, dict[str, Tensor]]],
    score: float,
    state_dict: dict[str, Tensor],
    soup_k: int,
) -> None:
    if soup_k < 2:
        return
    cpu_sd = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
    snapshots.append((float(score), cpu_sd))
    snapshots.sort(key=lambda item: item[0])
    if len(snapshots) > soup_k:
        del snapshots[soup_k:]


def _apply_same_basin_soup(
    net: ThreatNnue | DeepThreatNnue,
    snapshots: Sequence[tuple[float, dict[str, Tensor]]],
    device: torch.device,
    *,
    eval_val_fn=None,
) -> None:
    if len(snapshots) < 2:
        return
    ordered = sorted(snapshots, key=lambda item: item[0])
    if eval_val_fn is None:
        souped = _average_state_dicts([sd for _, sd in ordered])
        net.load_state_dict(souped)
        net.to(device)
        net.clamp_quant_ranges()
        print(f"[nnue soup] uniform-merged {len(ordered)} checkpoints", flush=True)
        return

    chosen: list[dict[str, Tensor]] = [ordered[0][1]]
    net.load_state_dict(chosen[0])
    net.to(device)
    net.clamp_quant_ranges()
    best_single = float(eval_val_fn(net))
    best_soup = best_single
    for _, cand_sd in ordered[1:]:
        trial = _average_state_dicts([*chosen, cand_sd])
        net.load_state_dict(trial)
        net.to(device)
        net.clamp_quant_ranges()
        trial_mse = float(eval_val_fn(net))
        if trial_mse <= best_soup:
            chosen.append(cand_sd)
            best_soup = trial_mse
    final_sd = _average_state_dicts(chosen)
    net.load_state_dict(final_sd)
    net.to(device)
    net.clamp_quant_ranges()
    print(
        f"[nnue soup] merged {len(chosen)}/{len(ordered)} checkpoints "
        f"(val_mse {best_single:.6f} -> {best_soup:.6f})",
        flush=True,
    )


def _gpu_vram_budget_bytes(device: torch.device, *, max_frac: float = 0.85) -> int:
    if device.type != "cuda":
        return 0
    free_driver, _ = torch.cuda.mem_get_info(device)
    cached_free = max(
        0,
        int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)),
    )
    free_vram = int(free_driver) + cached_free
    # Reserve >=5 GiB on 24+ GiB cards for L1=3072 optimizer/activation headroom without double-subtracting.
    min_headroom = 5_000_000_000 if free_vram >= 20_000_000_000 else 1_500_000_000
    headroom = max(int(free_vram * 0.12), min_headroom)
    return max(0, min(int(free_vram * max_frac), free_vram - headroom))


def _alloc_nnue_stage_slot(
    slot: dict[str, Tensor],
    cap_rows: int,
    max_cols: int,
    has_bucket: bool,
    device: torch.device,
    *,
    pin_memory: bool = False,
) -> bool:
    """Allocate or reuse a persistent CPU/GPU superchunk staging slot; returns whether memory is pinned."""
    s_cur = slot.get("s")
    b_cur = slot.get("b")
    need_alloc = (
        s_cur is None
        or s_cur.device != device
        or s_cur.shape[0] < cap_rows
        or s_cur.shape[1] != max_cols
    )
    use_pin = bool(pin_memory and device.type == "cpu")
    if need_alloc:
        s_cur = None
        b_cur = None
        slot.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        try:
            slot["s"] = torch.empty((cap_rows, max_cols), dtype=torch.int16, device=device, pin_memory=use_pin)
            slot["n"] = torch.empty((cap_rows, max_cols), dtype=torch.int16, device=device, pin_memory=use_pin)
            slot["c"] = torch.empty((cap_rows,), dtype=torch.int16, device=device, pin_memory=use_pin)
            slot["r"] = torch.empty((cap_rows,), dtype=torch.int8, device=device, pin_memory=use_pin)
            slot["w"] = torch.empty((cap_rows,), dtype=torch.int16, device=device, pin_memory=use_pin)
            slot["f"] = torch.empty((cap_rows,), dtype=torch.uint8, device=device, pin_memory=use_pin)
            if has_bucket:
                slot["b"] = torch.empty((cap_rows,), dtype=torch.uint8, device=device, pin_memory=use_pin)
        except RuntimeError:
            if not use_pin:
                raise
            slot.clear()
            use_pin = False
            slot["s"] = torch.empty((cap_rows, max_cols), dtype=torch.int16, device=device)
            slot["n"] = torch.empty((cap_rows, max_cols), dtype=torch.int16, device=device)
            slot["c"] = torch.empty((cap_rows,), dtype=torch.int16, device=device)
            slot["r"] = torch.empty((cap_rows,), dtype=torch.int8, device=device)
            slot["w"] = torch.empty((cap_rows,), dtype=torch.int16, device=device)
            slot["f"] = torch.empty((cap_rows,), dtype=torch.uint8, device=device)
            if has_bucket:
                slot["b"] = torch.empty((cap_rows,), dtype=torch.uint8, device=device)
    elif has_bucket and (b_cur is None or b_cur.device != device or b_cur.shape[0] < cap_rows):
        actual_pin = bool(s_cur is not None and s_cur.is_pinned())
        slot["b"] = torch.empty(
            (slot["s"].shape[0],), dtype=torch.uint8, device=device, pin_memory=actual_pin
        )
    return bool(slot["s"].is_pinned()) if device.type == "cpu" else False


class _PaddedNnueDdpWrapper(nn.Module):
    """Lightweight DDP forward adapter so DistributedDataParallel hooks fire on forward_padded calls."""

    def __init__(self, net: DeepThreatNnue, *, with_act: bool = False) -> None:
        super().__init__()
        self.net = net
        self.with_act = bool(with_act)

    def forward(
        self,
        stm_pad: Tensor,
        ntm_pad: Tensor,
        buckets: Tensor | None = None,
        *,
        use_bf16: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if self.with_act:
            return self.net.forward_padded_with_act(stm_pad, ntm_pad, buckets, use_bf16=use_bf16)
        return self.net.forward_padded(stm_pad, ntm_pad, buckets, use_bf16=use_bf16)


def train_nnue_npy_dir(
    npy_paths: Sequence[Path],
    config: NnueTrainConfig,
    epochs: int = 8,
    model: DeepThreatNnue | None = None,
    val_frac: float = 0.02,
    l1_size: int = 1024,
    king_buckets: int = KING_BUCKETS_V5,
    use_psqt: bool = False,
    l2_size: int = L2_SIZE_V5,
    l3_screlu: bool = False,
    max_resident_bytes: int | None = None,
) -> tuple[DeepThreatNnue, list[float]]:
    """Train FNNUE005/006/007 directly on finn-datagen `.npy` shards with VRAM residency, async superchunks, and optional DDP."""
    rank, local_rank, world_size = _detect_ddp_env()
    ddp_active = world_size > 1
    created_pg = False
    dist = None
    if ddp_active:
        import torch.distributed as dist_mod

        dist = dist_mod
        if not dist.is_initialized():
            backend = "nccl" if (torch.cuda.is_available() and config.device != "cpu") else "gloo"
            dist.init_process_group(backend=backend)
            created_pg = True
        if torch.cuda.is_available() and config.device != "cpu":
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(config.device)
    is_main = rank == 0

    shard_list = discover_npy_shards_with_weights(npy_paths, dir_weights=config.dir_weights)
    if not shard_list:
        raise ValueError(f"no finn-datagen *_stm_idx.npy shards found in {list(npy_paths)}")

    shard_counts: list[int] = []
    max_cols = 64
    flags_mask = int(config.flags_mask)
    for sh, _ in shard_list:
        mm = np.load(sh["stm_idx"], mmap_mode="r")
        raw_cnt = int(mm.shape[0])
        if raw_cnt > 0 and mm.ndim == 2:
            max_cols = max(max_cols, int(mm.shape[1]))
        if raw_cnt <= 0:
            shard_counts.append(0)
        elif flags_mask > 0:
            if "flags" in sh:
                f_mm = np.load(sh["flags"], mmap_mode="r")
                shard_counts.append(int(np.count_nonzero((f_mm & np.uint8(flags_mask)) != 0)))
            else:
                shard_counts.append(0)
        else:
            shard_counts.append(raw_cnt)
    valid_shards = [
        (sh, cnt, dir_w)
        for (sh, dir_w), cnt in zip(shard_list, shard_counts, strict=True)
        if cnt > 0
    ]
    if not valid_shards:
        raise ValueError("discovered .npy shards contain 0 positions")

    total_n_all = sum(cnt for _, cnt, _ in valid_shards)
    if flags_mask > 0 and is_main:
        print(
            f"[nnue flags-filter] mask={flags_mask} kept={total_n_all:,} positions across {len(valid_shards)} shards",
            flush=True,
        )
    torch.manual_seed(config.seed)
    _enable_cuda_tf32(device)
    use_bf16 = bool(config.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    bf16_ft_active = bool(config.bf16_ft and use_bf16)

    if model is not None:
        net = model.to(device)
        if bf16_ft_active:
            net.bf16_ft = True
    else:
        net = DeepThreatNnue(
            l1_size=l1_size,
            num_buckets=OUTPUT_BUCKETS,
            king_buckets=king_buckets,
            use_psqt=use_psqt,
            use_factorizer=config.use_factorizer,
            bf16_ft=bf16_ft_active,
            l2_size=l2_size,
            l3_screlu=l3_screlu,
        ).to(device)

    teacher = _load_lwf_teacher(config, device, target_king_buckets=net.king_buckets)
    optimizer = _make_nnue_optimizer(
        net,
        lr=config.lr,
        weight_decay=config.weight_decay,
        device=device,
        ft_weight_decay=config.ft_weight_decay,
        factorizer_weight_decay=config.factorizer_weight_decay,
        dense_weight_decay=config.dense_weight_decay,
    )
    # Pre-step grad scaling cancels inside AdamW m/(sqrt(v)+eps); scale post-step deltas only when mult != 1.0.
    ft_b_mult = float(config.ft_bucket_lr_mult)
    ft_t_mult = float(config.threat_lr_mult)
    ft_slice_lr_active = (
        isinstance(net, DeepThreatNnue)
        and (abs(ft_b_mult - 1.0) > 1e-6 or abs(ft_t_mult - 1.0) > 1e-6)
    )
    ft_prev_buf: Tensor | None = (
        torch.empty_like(net.ft.weight) if ft_slice_lr_active else None
    )
    ft_ps_lim = int(net.ps_limit)
    ft_nf_lim = int(net.num_features)
    deep_weight_mult = float(config.deep_weight_mult)

    half = net.l1_size // 2
    cooldown_start_epoch = (
        max(1, epochs - max(1, int(round(epochs * config.wsd_decay_frac))))
        if config.lr_schedule in ("wsd", "wsd_sqrt", "wsd_cosine")
        else epochs
    )
    if config.soup_k >= 2:
        tail_from_k = max(1, epochs - int(config.soup_k) + 1)
        soup_tail_start = (
            max(cooldown_start_epoch, tail_from_k)
            if config.lr_schedule in ("wsd", "wsd_sqrt", "wsd_cosine")
            else tail_from_k
        )
        hot_split_cutoff = min(cooldown_start_epoch, soup_tail_start)
    else:
        soup_tail_start = epochs + 1
        hot_split_cutoff = cooldown_start_epoch

    eff_hot_split_every = int(config.hot_split_every)
    need_act = config.group_l1 > 0.0 or (eff_hot_split_every > 0 and hot_split_cutoff > 1)
    if ddp_active:
        from torch.nn.parallel import DistributedDataParallel

        ddp_mod: nn.Module = DistributedDataParallel(
            _PaddedNnueDdpWrapper(net, with_act=need_act),
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            gradient_as_bucket_view=True,
        )
        if config.compile_model and device.type == "cuda" and hasattr(torch, "compile"):
            try:
                forward_fn = torch.compile(ddp_mod, dynamic=True)
            except RuntimeError:
                forward_fn = ddp_mod
        else:
            forward_fn = ddp_mod
    else:
        forward_fn = _compile_forward_padded(net, config, device, with_act=need_act)

    ema_bundle = _init_nnue_ema(net, config.ema_decay)
    ema_interval = max(1, int(config.ema_every))
    global_step = 0
    last_ema_step = 0

    rng = np.random.default_rng(config.seed)
    n_val_cap = 786_432
    pad_fill = int(net.num_features)
    has_all_buckets = all("bucket" in sh for sh, _, _ in valid_shards)

    use_whole_shard_val = bool(config.whole_shard_val and val_frac > 0.0 and len(valid_shards) >= 10)
    val_shards: list[tuple[dict[str, Path], int, float]] = []
    if use_whole_shard_val:
        n_val_shards = min(3 if len(valid_shards) >= 200 else 2, max(1, len(valid_shards) // 5))
        val_shard_ids = set(rng.choice(len(valid_shards), size=n_val_shards, replace=False).tolist())
        val_shards = [valid_shards[i] for i in sorted(val_shard_ids)]
        train_shards_all = [valid_shards[i] for i in range(len(valid_shards)) if i not in val_shard_ids]
    else:
        train_shards_all = valid_shards

    if ddp_active and len(train_shards_all) >= world_size:
        rank_shards = train_shards_all[rank::world_size]
        shard_rows_by_rank = False
    else:
        rank_shards = train_shards_all
        shard_rows_by_rank = ddp_active

    rank_total_n = sum(cnt for _, cnt, _ in rank_shards)
    bytes_per_sample = max_cols * 2 * 2 + 2 + 1 + 2 + 1 + 1  # ~263 B/sample for 64-wide V5/V6
    total_bytes = rank_total_n * bytes_per_sample
    if device.type == "cuda":
        torch.cuda.empty_cache()
    vram_budget = _gpu_vram_budget_bytes(device, max_frac=0.85)
    resident_gpu = device.type == "cuda" and total_bytes <= vram_budget
    cpu_res_limit = 8_000_000_000 if max_resident_bytes is None else int(max_resident_bytes)
    resident_cpu = device.type != "cuda" and total_bytes <= cpu_res_limit
    if ddp_active and dist is not None:
        res_flags = torch.tensor([int(resident_gpu), int(resident_cpu)], dtype=torch.int32, device=device)
        dist.all_reduce(res_flags, op=dist.ReduceOp.MIN)
        resident_gpu = bool(int(res_flags[0].item()))
        resident_cpu = bool(int(res_flags[1].item()))
    resident_all = resident_gpu or resident_cpu

    data_wdl_scale = float(config.wdl_scale)
    student_wdl_scale = (
        float(config.target_wdl_scale)
        if config.target_wdl_scale > 0.0
        else float(config.wdl_scale)
    )
    lwf_teacher_scale = (
        float(config.lwf_wdl_scale)
        if config.lwf_wdl_scale > 0.0
        else student_wdl_scale
    )
    bucket_weights_t: Tensor | None = None
    stm_val: Tensor | None = None
    ntm_val: Tensor | None = None
    cp_val: Tensor | None = None
    res_val: Tensor | None = None
    flg_val: Tensor | None = None
    bkt_val: Tensor | None = None
    n_val = 0
    val_holdout_by_shard: dict[int, np.ndarray] = {}

    if use_whole_shard_val:
        val_total_rows = sum(cnt for _, cnt, _ in val_shards)
        n_val = min(n_val_cap, val_total_rows)
        if is_main and n_val > 0:
            v_s_parts: list[np.ndarray] = []
            v_n_parts: list[np.ndarray] = []
            v_c_parts: list[np.ndarray] = []
            v_r_parts: list[np.ndarray] = []
            v_f_parts: list[np.ndarray] = []
            v_b_parts: list[np.ndarray] = []
            rem = n_val
            for sh, _, dir_w in val_shards:
                if rem <= 0:
                    break
                s_a, n_a, c_a, r_a, _, f_a, b_a = _load_npy_shard_arrays(
                    sh, dir_weight=dir_w, flags_mask=flags_mask
                )
                take = min(rem, int(c_a.shape[0]))
                if take <= 0:
                    continue
                if s_a.shape[1] < max_cols:
                    s_pad = np.full((take, max_cols), pad_fill, dtype=np.int16)
                    n_pad = np.full((take, max_cols), pad_fill, dtype=np.int16)
                    s_pad[:, : s_a.shape[1]] = s_a[:take]
                    n_pad[:, : n_a.shape[1]] = n_a[:take]
                    v_s_parts.append(s_pad)
                    v_n_parts.append(n_pad)
                else:
                    v_s_parts.append(np.ascontiguousarray(s_a[:take, :max_cols], dtype=np.int16))
                    v_n_parts.append(np.ascontiguousarray(n_a[:take, :max_cols], dtype=np.int16))
                v_c_parts.append(c_a[:take])
                v_r_parts.append(r_a[:take])
                v_f_parts.append(f_a[:take])
                if has_all_buckets and b_a is not None:
                    v_b_parts.append(b_a[:take])
                rem -= take
            stm_val = torch.from_numpy(np.concatenate(v_s_parts, axis=0)).to(device)
            ntm_val = torch.from_numpy(np.concatenate(v_n_parts, axis=0)).to(device)
            cp_val = torch.from_numpy(np.concatenate(v_c_parts, axis=0)).to(device)
            res_val = torch.from_numpy(np.concatenate(v_r_parts, axis=0)).to(device)
            flg_val = torch.from_numpy(np.concatenate(v_f_parts, axis=0)).to(device)
            bkt_val = (
                torch.from_numpy(np.concatenate(v_b_parts, axis=0)).to(device)
                if has_all_buckets and v_b_parts
                else None
            )
            n_val = int(cp_val.shape[0])
            del v_s_parts, v_n_parts, v_c_parts, v_r_parts, v_f_parts, v_b_parts
            print(
                f"[nnue val] whole-shard holdout: {len(val_shards)}/{len(valid_shards)} shard(s), "
                f"val={n_val:,} rows",
                flush=True,
            )

    def _fit_and_log_wdl_scales(
        cal_cp: np.ndarray,
        cal_res: np.ndarray,
        cal_flg: np.ndarray,
    ) -> float:
        brier_k = fit_empirical_wdl_scale(
            cal_cp,
            cal_res,
            init_scale=config.wdl_scale,
            flags=cal_flg,
            max_abs_cp=1200.0,
            loss="mse",
            seed=config.seed,
        )
        nll_k = fit_empirical_wdl_scale(
            cal_cp,
            cal_res,
            init_scale=config.wdl_scale,
            flags=cal_flg,
            max_abs_cp=1200.0,
            loss="nll",
            seed=config.seed,
        )
        if is_main:
            print(
                f"[nnue wdl-cal] |cp|<=1200 nll_mle_k={nll_k:.1f} brier_mse_k={brier_k:.1f} -> "
                f"data_wdl_scale={nll_k:.1f} target_wdl_scale={student_wdl_scale:.1f}",
                flush=True,
            )
        return nll_k

    if resident_all:
        stm_np = np.full((rank_total_n, max_cols), pad_fill, dtype=np.int16)
        ntm_np = np.full((rank_total_n, max_cols), pad_fill, dtype=np.int16)
        cp_np = np.empty(rank_total_n, dtype=np.int16)
        res_np = np.empty(rank_total_n, dtype=np.int8)
        wt_np = np.empty(rank_total_n, dtype=np.int16)
        flg_np = np.empty(rank_total_n, dtype=np.uint8)
        bkt_np = np.empty(rank_total_n, dtype=np.uint8) if has_all_buckets else None

        off = 0
        for sh, cnt, dir_w in rank_shards:
            s_a, n_a, c_a, r_a, w_a, f_a, b_a = _load_npy_shard_arrays(
                sh, dir_weight=dir_w, flags_mask=flags_mask
            )
            stm_np[off : off + cnt, : s_a.shape[1]] = s_a
            ntm_np[off : off + cnt, : n_a.shape[1]] = n_a
            cp_np[off : off + cnt] = c_a
            res_np[off : off + cnt] = r_a
            wt_np[off : off + cnt] = w_a
            flg_np[off : off + cnt] = f_a
            if bkt_np is not None and b_a is not None:
                bkt_np[off : off + cnt] = b_a
            off += cnt

        if use_whole_shard_val:
            train_idx = np.arange(rank_total_n, dtype=np.int64)
            if shard_rows_by_rank:
                train_idx = train_idx[rank::world_size]
            val_idx = np.empty(0, dtype=np.int64)
        else:
            perm_all = rng.permutation(rank_total_n)
            n_val = (
                min(500_000, int(rank_total_n * val_frac))
                if rank_total_n >= 200 and val_frac > 0.0
                else 0
            )
            val_idx = perm_all[:n_val]
            train_idx = perm_all[n_val:]
            if shard_rows_by_rank:
                train_idx = train_idx[rank::world_size]
        n_train = int(train_idx.shape[0])

        cp_tr_np = cp_np[train_idx] if not use_whole_shard_val or shard_rows_by_rank else cp_np
        res_tr_np = res_np[train_idx] if not use_whole_shard_val or shard_rows_by_rank else res_np
        flg_tr_np = flg_np[train_idx] if not use_whole_shard_val or shard_rows_by_rank else flg_np
        bkt_tr_np = (
            (bkt_np[train_idx] if not use_whole_shard_val or shard_rows_by_rank else bkt_np)
            if bkt_np is not None
            else None
        )
        if config.auto_wdl_scale:
            data_wdl_scale = _fit_and_log_wdl_scales(cp_tr_np, res_tr_np, flg_tr_np)
            if ddp_active and dist is not None:
                k_t = torch.tensor([data_wdl_scale], dtype=torch.float64, device=device)
                dist.broadcast(k_t, src=0)
                data_wdl_scale = float(k_t.item())
        if config.bucket_balance_alpha > 0.0 and bkt_tr_np is not None:
            bkt_w_np = compute_bucket_balance_weights(bkt_tr_np, config.bucket_balance_alpha)
            bucket_weights_t = torch.from_numpy(bkt_w_np).to(device)
            if ddp_active and dist is not None:
                dist.broadcast(bucket_weights_t, src=0)
            if is_main:
                print(
                    f"[nnue bucket-bal] alpha={config.bucket_balance_alpha:.2f} "
                    f"weights={[round(float(x), 3) for x in bucket_weights_t.cpu().tolist()]}",
                    flush=True,
                )

        dst_dev = device if resident_gpu else torch.device("cpu")
        if use_whole_shard_val and not shard_rows_by_rank:
            stm_train = torch.from_numpy(stm_np).to(dst_dev)
            ntm_train = torch.from_numpy(ntm_np).to(dst_dev)
            cp_train = torch.from_numpy(cp_np).to(dst_dev)
            res_train = torch.from_numpy(res_np).to(dst_dev)
            wt_train = torch.from_numpy(wt_np).to(dst_dev)
            flg_train = torch.from_numpy(flg_np).to(dst_dev)
            bkt_train = torch.from_numpy(bkt_np).to(dst_dev) if bkt_np is not None else None
        else:
            stm_train = torch.from_numpy(stm_np[train_idx]).to(dst_dev)
            ntm_train = torch.from_numpy(ntm_np[train_idx]).to(dst_dev)
            cp_train = torch.from_numpy(cp_tr_np).to(dst_dev)
            res_train = torch.from_numpy(res_tr_np).to(dst_dev)
            wt_train = torch.from_numpy(wt_np[train_idx]).to(dst_dev)
            flg_train = torch.from_numpy(flg_tr_np).to(dst_dev)
            bkt_train = torch.from_numpy(bkt_tr_np).to(dst_dev) if bkt_tr_np is not None else None
            if not use_whole_shard_val and n_val > 0 and is_main:
                stm_val = torch.from_numpy(stm_np[val_idx]).to(device)
                ntm_val = torch.from_numpy(ntm_np[val_idx]).to(device)
                cp_val = torch.from_numpy(cp_np[val_idx]).to(device)
                res_val = torch.from_numpy(res_np[val_idx]).to(device)
                flg_val = torch.from_numpy(flg_np[val_idx]).to(device)
                bkt_val = torch.from_numpy(bkt_np[val_idx]).to(device) if bkt_np is not None else None
        del cp_tr_np, res_tr_np, flg_tr_np, bkt_tr_np
        del stm_np, ntm_np, cp_np, res_np, wt_np, flg_np, bkt_np

        batch_sz = min(config.batch_size, max(1, n_train))
        steps_per_epoch = max(1, (n_train + batch_sz - 1) // batch_sz)

        t_wdl_train: Tensor | None = None
        if teacher is not None and config.lwf_alpha > 0.0:
            t_wdl_train = torch.empty(n_train, dtype=torch.float16, device=dst_dev)
            teacher_chunk = max(batch_sz, 65536)
            with torch.no_grad():
                for t0 in range(0, n_train, teacher_chunk):
                    t1 = min(n_train, t0 + teacher_chunk)
                    ts = stm_train[t0:t1].to(device, dtype=torch.int32, non_blocking=not resident_gpu)
                    tn = ntm_train[t0:t1].to(device, dtype=torch.int32, non_blocking=not resident_gpu)
                    tb_b = (
                        bkt_train[t0:t1].to(device, dtype=torch.long, non_blocking=not resident_gpu)
                        if bkt_train is not None
                        else None
                    )
                    t_cp = teacher.forward_padded(ts, tn, tb_b, use_bf16=use_bf16)
                    t_wdl_train[t0:t1] = torch.sigmoid(t_cp / lwf_teacher_scale).to(
                        dst_dev, dtype=torch.float16
                    )
            teacher = None
    else:
        t_wdl_train = None
        target_val_total = (
            min(500_000, int(rank_total_n * max(val_frac, 0.002)))
            if (not use_whole_shard_val and val_frac > 0.0 and rank_total_n >= 200)
            else 0
        )
        val_s_parts: list[np.ndarray] = []
        val_n_parts: list[np.ndarray] = []
        val_c_parts: list[np.ndarray] = []
        val_r_parts: list[np.ndarray] = []
        val_f_parts: list[np.ndarray] = []
        val_b_parts: list[np.ndarray] = []
        cal_cp_parts: list[np.ndarray] = []
        cal_res_parts: list[np.ndarray] = []
        cal_flg_parts: list[np.ndarray] = []
        bkt_counts = np.zeros(OUTPUT_BUCKETS, dtype=np.int64)
        per_shard_val = max(1, target_val_total // len(rank_shards)) if target_val_total > 0 else 0
        cal_per_shard = max(1, 500_000 // len(rank_shards))

        need_shard_scan = (
            (not use_whole_shard_val and per_shard_val > 0)
            or (config.auto_wdl_scale and is_main)
            or (config.bucket_balance_alpha > 0.0 and has_all_buckets and is_main)
        )
        if need_shard_scan:
            for si, (sh, cnt, dir_w) in enumerate(rank_shards):
                raw_stm_mm = np.load(sh["stm_idx"], mmap_mode="r")
                raw_ntm_mm = np.load(sh["ntm_idx"], mmap_mode="r")
                raw_cp_mm = np.load(sh["cp"], mmap_mode="r")
                raw_res_mm = np.load(sh["res"], mmap_mode="r")
                raw_flg_mm = np.load(sh["flags"], mmap_mode="r") if "flags" in sh else None
                raw_bkt_mm = np.load(sh["bucket"], mmap_mode="r") if "bucket" in sh else None
                if flags_mask > 0 and raw_flg_mm is not None:
                    valid_pos = np.flatnonzero((np.asarray(raw_flg_mm, dtype=np.uint8) & np.uint8(flags_mask)) != 0)
                else:
                    valid_pos = None
                eff_cnt = int(valid_pos.shape[0]) if valid_pos is not None else int(raw_cp_mm.shape[0])
                if eff_cnt == 0:
                    continue

                if not use_whole_shard_val:
                    take_v = min(per_shard_val, eff_cnt // 20) if per_shard_val > 0 and eff_cnt >= 40 else 0
                    if take_v > 0:
                        sel_local = rng.choice(eff_cnt, size=take_v, replace=False)
                        sel_local.sort()
                        val_holdout_by_shard[si] = sel_local
                        if is_main:
                            sel_raw = valid_pos[sel_local] if valid_pos is not None else sel_local
                            s_v = np.full((take_v, max_cols), pad_fill, dtype=np.int16)
                            n_v = np.full((take_v, max_cols), pad_fill, dtype=np.int16)
                            s_src = np.asarray(raw_stm_mm[sel_raw], dtype=np.int16)
                            n_src = np.asarray(raw_ntm_mm[sel_raw], dtype=np.int16)
                            s_v[:, : s_src.shape[1]] = s_src
                            n_v[:, : n_src.shape[1]] = n_src
                            val_s_parts.append(s_v)
                            val_n_parts.append(n_v)
                            val_c_parts.append(np.asarray(raw_cp_mm[sel_raw], dtype=np.int16))
                            val_r_parts.append(np.asarray(raw_res_mm[sel_raw], dtype=np.int8))
                            val_f_parts.append(
                                np.asarray(raw_flg_mm[sel_raw], dtype=np.uint8)
                                if raw_flg_mm is not None
                                else np.zeros(take_v, dtype=np.uint8)
                            )
                            if has_all_buckets and raw_bkt_mm is not None:
                                val_b_parts.append(np.asarray(raw_bkt_mm[sel_raw], dtype=np.uint8))
                            n_val += take_v

                if config.auto_wdl_scale and is_main:
                    take_c = min(eff_cnt, cal_per_shard)
                    sel_cl = rng.integers(0, eff_cnt, size=take_c) if take_c < eff_cnt else np.arange(eff_cnt)
                    sel_cr = valid_pos[sel_cl] if valid_pos is not None else sel_cl
                    cal_cp_parts.append(np.asarray(raw_cp_mm[sel_cr], dtype=np.int16))
                    cal_res_parts.append(np.asarray(raw_res_mm[sel_cr], dtype=np.int8))
                    cal_flg_parts.append(
                        np.asarray(raw_flg_mm[sel_cr], dtype=np.uint8)
                        if raw_flg_mm is not None
                        else np.zeros(take_c, dtype=np.uint8)
                    )
                if config.bucket_balance_alpha > 0.0 and has_all_buckets and is_main and raw_bkt_mm is not None:
                    b_arr = np.asarray(raw_bkt_mm[valid_pos] if valid_pos is not None else raw_bkt_mm, dtype=np.int64)
                    bkt_counts += np.bincount(b_arr, minlength=OUTPUT_BUCKETS)[:OUTPUT_BUCKETS]

        if not use_whole_shard_val and n_val > 0 and is_main:
            stm_val = torch.from_numpy(np.concatenate(val_s_parts, axis=0)).to(device)
            ntm_val = torch.from_numpy(np.concatenate(val_n_parts, axis=0)).to(device)
            cp_val = torch.from_numpy(np.concatenate(val_c_parts, axis=0)).to(device)
            res_val = torch.from_numpy(np.concatenate(val_r_parts, axis=0)).to(device)
            flg_val = torch.from_numpy(np.concatenate(val_f_parts, axis=0)).to(device)
            bkt_val = (
                torch.from_numpy(np.concatenate(val_b_parts, axis=0)).to(device)
                if has_all_buckets and val_b_parts
                else None
            )
            del val_s_parts, val_n_parts, val_c_parts, val_r_parts, val_f_parts, val_b_parts

        if config.auto_wdl_scale:
            if is_main and cal_cp_parts:
                data_wdl_scale = _fit_and_log_wdl_scales(
                    np.concatenate(cal_cp_parts),
                    np.concatenate(cal_res_parts),
                    np.concatenate(cal_flg_parts),
                )
                del cal_cp_parts, cal_res_parts, cal_flg_parts
            if ddp_active and dist is not None:
                k_t = torch.tensor([data_wdl_scale], dtype=torch.float64, device=device)
                dist.broadcast(k_t, src=0)
                data_wdl_scale = float(k_t.item())
        if config.bucket_balance_alpha > 0.0 and has_all_buckets:
            if is_main:
                bkt_w_np = compute_bucket_balance_weights(
                    bkt_counts, config.bucket_balance_alpha, is_counts=True
                )
                bucket_weights_t = torch.from_numpy(bkt_w_np).to(device)
            else:
                bucket_weights_t = torch.ones(OUTPUT_BUCKETS, dtype=torch.float32, device=device)
            if ddp_active and dist is not None:
                dist.broadcast(bucket_weights_t, src=0)
            if is_main:
                print(
                    f"[nnue bucket-bal] alpha={config.bucket_balance_alpha:.2f} "
                    f"weights={[round(float(x), 3) for x in bucket_weights_t.cpu().tolist()]}",
                    flush=True,
                )

        held_rows = sum(int(h.shape[0]) for h in val_holdout_by_shard.values())
        n_train = max(0, rank_total_n - held_rows)
        batch_sz = min(config.batch_size, max(1, n_train))
        # Super-chunk budget: cap at 45% of VRAM budget so wide L1=1024/1536 + AdamW + factorizer never OOM.
        if max_resident_bytes is not None:
            chunk_byte_budget = max(bytes_per_sample * batch_sz, int(max_resident_bytes))
        else:
            chunk_byte_budget = max(
                bytes_per_sample * max(batch_sz, 524_288),
                int(vram_budget * 0.45) if device.type == "cuda" else 2_000_000_000,
            )
        max_chunk_rows = max(batch_sz, chunk_byte_budget // bytes_per_sample)
        steps_per_epoch = max(1, (n_train + batch_sz - 1) // batch_sz)

    if ddp_active and dist is not None:
        steps_t = torch.tensor([steps_per_epoch], dtype=torch.int64, device=device)
        dist.all_reduce(steps_t, op=dist.ReduceOp.MIN)
        steps_per_epoch = max(1, int(steps_t.item()))

    total_steps = max(1, epochs * steps_per_epoch)
    scheduler = _make_nnue_scheduler(optimizer, total_steps, config)
    mode_tag = "vram-resident" if resident_gpu else ("ram-resident" if resident_cpu else "superchunk-stream")
    if is_main:
        ddp_tag = f" ddp={world_size}x" if ddp_active else ""
        print(
            f"[nnue npy/{mode_tag}{ddp_tag}] {len(valid_shards)} shard(s), total={total_n_all:,} "
            f"(rank_train={n_train:,}, val={n_val:,}), batch={batch_sz}, steps/ep={steps_per_epoch}, "
            f"bf16={use_bf16}, bf16_ft={net.bf16_ft}, factorizer={net.use_factorizer}, "
            f"whole_shard_val={use_whole_shard_val}, hot_split={eff_hot_split_every}(<{hot_split_cutoff}), "
            f"soup_k={config.soup_k}(>={soup_tail_start}), "
            f"sched={config.lr_schedule}, blend={config.wdl_blend_start:.2f}->{config.wdl_blend_end:.2f}, "
            f"wdl_scale={data_wdl_scale:.1f}->{student_wdl_scale:.1f}, "
            f"loss_pow={config.loss_power:.2f}, qp_asym={config.qp_asymmetry:.2f}, "
            f"ft_wd={config.ft_weight_decay:.4g}, ft_b_lr={config.ft_bucket_lr_mult:.2f}, th_lr={config.threat_lr_mult:.2f}, "
            f"deep_w={deep_weight_mult:.2f}, leaky_ste={config.leaky_ste_alpha:.3g}@{config.leaky_ste_warmup_frac:.2f}",
            flush=True,
        )

    def _eval_validation(eval_net: DeepThreatNnue) -> float:
        assert stm_val is not None and ntm_val is not None and cp_val is not None and res_val is not None
        eval_net.eval()
        val_sq = torch.zeros((), device=device)
        val_blend = float(config.wdl_blend_end)
        with torch.no_grad():
            for v0 in range(0, n_val, batch_sz):
                v1 = min(n_val, v0 + batch_sz)
                vs = stm_val[v0:v1].to(dtype=torch.int32)
                vn = ntm_val[v0:v1].to(dtype=torch.int32)
                vb = bkt_val[v0:v1].long() if bkt_val is not None else None
                vf = flg_val[v0:v1] if flg_val is not None else None
                vt = _compute_gpu_blended_wdl(
                    cp_val[v0:v1], res_val[v0:v1], val_blend, data_wdl_scale, flags_u8=vf
                )
                v_cp = eval_net.forward_padded(vs, vn, vb, use_bf16=use_bf16)
                v_pred = torch.sigmoid(v_cp / student_wdl_scale)
                val_sq.add_((v_pred - vt).square().sum())
        return float(val_sq.item()) / float(n_val)

    def _pack_superchunks(shard_indices: np.ndarray) -> list[list[int]]:
        groups: list[list[int]] = []
        cur: list[int] = []
        cur_rows = 0
        for si in shard_indices:
            idx = int(si)
            _, cnt, _ = rank_shards[idx]
            eff = cnt - int(val_holdout_by_shard[idx].shape[0]) if idx in val_holdout_by_shard else cnt
            if eff <= 0:
                continue
            if cur and cur_rows + eff > max_chunk_rows:
                groups.append(cur)
                cur = [idx]
                cur_rows = eff
            else:
                cur.append(idx)
                cur_rows += eff
        if cur:
            groups.append(cur)
        return groups

    def _fill_superchunk_slot(
        group: list[int],
        slot: dict[str, Tensor],
        cap_rows: int,
        use_pin: bool,
        io_pool: concurrent.futures.ThreadPoolExecutor,
    ) -> tuple[int, bool]:
        plan: list[tuple[int, int, int]] = []
        off_g = 0
        for idx in group:
            eff = (
                rank_shards[idx][1]
                - (int(val_holdout_by_shard[idx].shape[0]) if idx in val_holdout_by_shard else 0)
            )
            if eff <= 0:
                continue
            plan.append((idx, off_g, eff))
            off_g += eff
        total_g = off_g
        has_b = all("bucket" in rank_shards[idx][0] for idx, _, _ in plan)
        _alloc_nnue_stage_slot(
            slot,
            max(cap_rows, total_g),
            max_cols,
            has_b,
            torch.device("cpu"),
            pin_memory=use_pin,
        )
        s_np = slot["s"][:total_g].numpy()
        n_np = slot["n"][:total_g].numpy()
        c_np = slot["c"][:total_g].numpy()
        r_np = slot["r"][:total_g].numpy()
        w_np = slot["w"][:total_g].numpy()
        f_np = slot["f"][:total_g].numpy()
        b_np = slot["b"][:total_g].numpy() if has_b else None

        def _fill_one(item: tuple[int, int, int]) -> None:
            idx, dst0, exp_k = item
            sh, _, dir_w = rank_shards[idx]
            s_mm = np.load(sh["stm_idx"], mmap_mode="r")
            n_mm = np.load(sh["ntm_idx"], mmap_mode="r")
            c_mm = np.load(sh["cp"], mmap_mode="r")
            r_mm = np.load(sh["res"], mmap_mode="r")
            w_mm = np.load(sh["weight"], mmap_mode="r") if "weight" in sh else None
            f_mm = np.load(sh["flags"], mmap_mode="r") if "flags" in sh else None
            b_mm = np.load(sh["bucket"], mmap_mode="r") if (b_np is not None and "bucket" in sh) else None

            hold = val_holdout_by_shard.get(idx)
            has_hold = hold is not None and hold.shape[0] > 0
            s_cols = int(s_mm.shape[1])
            n_cols = int(n_mm.shape[1])
            scale_w = abs(dir_w - 1.0) > 1e-6

            if flags_mask == 0 and not has_hold:
                k = int(c_mm.shape[0])
                dst1 = dst0 + k
                s_np[dst0:dst1, :s_cols] = s_mm
                if s_cols < max_cols:
                    s_np[dst0:dst1, s_cols:] = pad_fill
                n_np[dst0:dst1, :n_cols] = n_mm
                if n_cols < max_cols:
                    n_np[dst0:dst1, n_cols:] = pad_fill
                c_np[dst0:dst1] = c_mm
                r_np[dst0:dst1] = r_mm
                if w_mm is not None:
                    if scale_w:
                        scaled = np.rint(np.asarray(w_mm, dtype=np.float32) * float(dir_w))
                        w_np[dst0:dst1] = np.clip(scaled, 50.0, 50000.0).astype(np.uint16).view(np.int16)
                    else:
                        w_np[dst0:dst1] = np.asarray(w_mm, dtype=np.uint16).view(np.int16)
                else:
                    v = int(np.clip(round(1000.0 * float(dir_w)), 50, 50000)) if scale_w else 1000
                    w_np[dst0:dst1] = np.asarray(v, dtype=np.uint16).view(np.int16)
                if f_mm is not None:
                    f_np[dst0:dst1] = f_mm
                else:
                    f_np[dst0:dst1] = 0
                if b_np is not None and b_mm is not None:
                    b_np[dst0:dst1] = b_mm
                return

            n_raw = int(c_mm.shape[0])
            if flags_mask > 0:
                if f_mm is None:
                    return
                keep = (np.asarray(f_mm, dtype=np.uint8) & np.uint8(flags_mask)) != 0
                if has_hold:
                    assert hold is not None
                    valid_idx = np.flatnonzero(keep)
                    keep[valid_idx[hold]] = False
            else:
                keep = np.ones(n_raw, dtype=np.bool_)
                if has_hold:
                    assert hold is not None
                    keep[hold] = False
            dst1 = dst0 + exp_k
            s_np[dst0:dst1, :s_cols] = s_mm[keep]
            if s_cols < max_cols:
                s_np[dst0:dst1, s_cols:] = pad_fill
            n_np[dst0:dst1, :n_cols] = n_mm[keep]
            if n_cols < max_cols:
                n_np[dst0:dst1, n_cols:] = pad_fill
            c_np[dst0:dst1] = c_mm[keep]
            r_np[dst0:dst1] = r_mm[keep]
            if w_mm is not None:
                w_sel = np.asarray(w_mm[keep], dtype=np.uint16)
                if scale_w:
                    scaled = np.rint(w_sel.astype(np.float32) * float(dir_w))
                    w_np[dst0:dst1] = np.clip(scaled, 50.0, 50000.0).astype(np.uint16).view(np.int16)
                else:
                    w_np[dst0:dst1] = w_sel.view(np.int16)
            else:
                v = int(np.clip(round(1000.0 * float(dir_w)), 50, 50000)) if scale_w else 1000
                w_np[dst0:dst1] = np.asarray(v, dtype=np.uint16).view(np.int16)
            if f_mm is not None:
                f_np[dst0:dst1] = f_mm[keep]
            else:
                f_np[dst0:dst1] = 0
            if b_np is not None and b_mm is not None:
                b_np[dst0:dst1] = b_mm[keep]

        if len(plan) > 1:
            list(io_pool.map(_fill_one, plan))
        elif plan:
            _fill_one(plan[0])
        return total_g, has_b

    best_val_loss = float("inf")
    best_state: dict[str, Tensor] | None = None
    soup_snapshots: list[tuple[float, dict[str, Tensor]]] = []
    losses: list[float] = []
    gen_seed = config.seed + rank * 1_000_003 if ddp_active else config.seed
    gen = torch.Generator(device=device if (resident_gpu or device.type == "cuda") else "cpu").manual_seed(gen_seed)
    shard_rng = np.random.default_rng(gen_seed)

    gpu_slot: dict[str, Tensor] = {}
    pin_slots: list[dict[str, Tensor]] = [{}, {}]
    pin_events: list[torch.cuda.Event | None] = [None, None]
    h2d_stream = torch.cuda.Stream(device=device) if (not resident_all and device.type == "cuda") else None

    def _run_chunk(
        s_src: Tensor,
        n_src: Tensor,
        c_src: Tensor,
        r_src: Tensor,
        w_src: Tensor,
        f_src: Tensor,
        b_src: Tensor | None,
        on_gpu: bool,
        is_last_chunk: bool,
        pair_fires: Tensor | None,
        surprise_energy: Tensor | None,
        t_wdl_src: Tensor | None = None,
        *,
        max_batches: int | None = None,
    ) -> tuple[float, int, int]:
        nonlocal global_step, last_ema_step
        n_ch = int(c_src.shape[0])
        order = torch.randperm(
            n_ch, generator=gen if on_gpu else None, device=device if on_gpu else "cpu"
        )
        ch_loss_t = torch.zeros((), device=device)
        ch_batches = 0
        ch_samples = 0
        chunk_loss_t = torch.zeros((), device=device)
        chunk_batches = 0
        for start in range(0, n_ch, batch_sz):
            if max_batches is not None and ch_batches >= max_batches:
                break
            stop = min(n_ch, start + batch_sz)
            sel = order[start:stop]
            if on_gpu:
                sb = s_src[sel].to(dtype=torch.int32)
                nb = n_src[sel].to(dtype=torch.int32)
                cb = c_src[sel]
                rb = r_src[sel]
                wb_raw = w_src[sel]
                fb = f_src[sel]
                bb = b_src[sel].long() if b_src is not None else None
                t_wdl_cached = t_wdl_src[sel].float() if t_wdl_src is not None else None
            else:
                sb = s_src[sel].to(device, dtype=torch.int32, non_blocking=True)
                nb = n_src[sel].to(device, dtype=torch.int32, non_blocking=True)
                cb = c_src[sel].to(device, non_blocking=True)
                rb = r_src[sel].to(device, non_blocking=True)
                wb_raw = w_src[sel].to(device, non_blocking=True)
                fb = f_src[sel].to(device, non_blocking=True)
                bb = b_src[sel].to(device, dtype=torch.long, non_blocking=True) if b_src is not None else None
                t_wdl_cached = (
                    t_wdl_src[sel].to(device, dtype=torch.float32, non_blocking=True)
                    if t_wdl_src is not None
                    else None
                )

            blend = _wdl_blend_at_step(global_step, total_steps, config)
            tb = _compute_gpu_blended_wdl(cb, rb, blend, data_wdl_scale, flags_u8=fb)
            wb = _decode_weight_milli(wb_raw)
            if bucket_weights_t is not None and bb is not None:
                wb = wb * bucket_weights_t[bb]
            if abs(deep_weight_mult - 1.0) > 1e-6:
                wb = wb * torch.where((fb & FLAG_DEEP) != 0, deep_weight_mult, 1.0)

            net.leaky_ste_alpha = _leaky_ste_alpha_at_step(
                global_step,
                total_steps,
                warmup_frac=config.leaky_ste_warmup_frac,
                max_alpha=config.leaky_ste_alpha,
            )

            optimizer.zero_grad(set_to_none=True)
            if need_act:
                eval_cp, ft_out = forward_fn(sb, nb, bb, use_bf16=use_bf16)
            else:
                eval_cp = forward_fn(sb, nb, bb, use_bf16=use_bf16)
                ft_out = None

            loss = wdl_sigmoid_mse(
                eval_cp,
                tb,
                wb,
                scale=student_wdl_scale,
                loss_power=config.loss_power,
                hard_mine_beta=config.hard_mine_beta,
                qp_asymmetry=config.qp_asymmetry,
            )
            if config.group_l1 > 0.0 and ft_out is not None:
                eff_group_l1 = _group_l1_coeff_at_step(
                    global_step,
                    total_steps,
                    target_coeff=config.group_l1,
                    leaky_ste_warmup_frac=config.leaky_ste_warmup_frac,
                    leaky_ste_alpha=config.leaky_ste_alpha,
                )
                if eff_group_l1 > 0.0:
                    loss = loss + avx512_group_l1_penalty(ft_out, eff_group_l1)
            if config.lwf_alpha > 0.0 and (t_wdl_cached is not None or teacher is not None):
                if t_wdl_cached is not None:
                    t_wdl = t_wdl_cached
                else:
                    assert teacher is not None
                    with torch.no_grad():
                        t_cp = teacher.forward_padded(sb, nb, bb, use_bf16=use_bf16)
                        t_wdl = torch.sigmoid(t_cp / lwf_teacher_scale)
                lwf_loss = wdl_sigmoid_mse(
                    eval_cp, t_wdl, wb, scale=student_wdl_scale, loss_power=2.0
                )
                loss = loss + float(config.lwf_alpha) * lwf_loss

            if pair_fires is not None and surprise_energy is not None and ft_out is not None:
                with torch.no_grad():
                    act_s = ft_out[:, :half]
                    act_n = ft_out[:, half:]
                    pair_fires.add_((act_s > 0.0).sum(dim=0, dtype=torch.float32))
                    pair_fires.add_((act_n > 0.0).sum(dim=0, dtype=torch.float32))
                    surp_mask = ((fb & FLAG_SURPRISE) != 0).float()
                    err_abs = (torch.sigmoid(eval_cp.detach() / student_wdl_scale) - tb).abs()
                    sw_vec = (surp_mask * err_abs).to(dtype=act_s.dtype)
                    surprise_energy.add_(torch.mv(act_s.t(), sw_vec))
                    surprise_energy.add_(torch.mv(act_n.t(), sw_vec))

            loss.backward()
            if ft_prev_buf is not None:
                ft_prev_buf.copy_(net.ft.weight.detach())
            optimizer.step()
            if ft_prev_buf is not None:
                with torch.no_grad():
                    if abs(ft_b_mult - 1.0) > 1e-6:
                        net.ft.weight[:ft_ps_lim].lerp_(ft_prev_buf[:ft_ps_lim], 1.0 - ft_b_mult)
                    if abs(ft_t_mult - 1.0) > 1e-6:
                        net.ft.weight[ft_ps_lim:ft_nf_lim].lerp_(
                            ft_prev_buf[ft_ps_lim:ft_nf_lim], 1.0 - ft_t_mult
                        )
            scheduler.step()

            is_chunk_end = stop == n_ch or (max_batches is not None and ch_batches + 1 >= max_batches)
            is_ep_end = is_last_chunk and is_chunk_end
            if (global_step + 1) % 4 == 0 or is_ep_end:
                net.clamp_quant_ranges()

            if ema_bundle is not None and ((global_step + 1) % ema_interval == 0 or is_ep_end):
                last_ema_step = _update_nnue_ema(
                    ema_bundle,
                    ema_decay=config.ema_decay,
                    global_step=global_step,
                    last_ema_step=last_ema_step,
                )
            loss_det = loss.detach()
            global_step += 1
            ch_loss_t.add_(loss_det)
            chunk_loss_t.add_(loss_det)
            ch_batches += 1
            chunk_batches += 1
            ch_samples += stop - start
            if (
                chunk_batches >= 64
                or is_chunk_end
                or (epochs == 1 and steps_per_epoch >= 2 and ch_batches == steps_per_epoch // 2)
            ):
                losses.append(float((chunk_loss_t / float(chunk_batches)).item()))
                chunk_loss_t.zero_()
                chunk_batches = 0
        mean_l = float((ch_loss_t / float(max(1, ch_batches))).item())
        return mean_l, ch_batches, ch_samples

    io_pool = (
        concurrent.futures.ThreadPoolExecutor(max_workers=4)
        if not resident_all
        else None
    )
    prefetch_pool = (
        concurrent.futures.ThreadPoolExecutor(max_workers=1)
        if not resident_all
        else None
    )

    try:
        for epoch in range(1, epochs + 1):
            net.train()
            t_ep = time.perf_counter()
            ep_loss_sum = 0.0
            ep_batches = 0
            ep_samples = 0
            track_hot = eff_hot_split_every > 0 and epoch < hot_split_cutoff
            pair_fires = torch.zeros(half, device=device, dtype=torch.float32) if track_hot else None
            surprise_energy = torch.zeros(half, device=device, dtype=torch.float32) if track_hot else None

            if resident_all:
                ch_mean, ch_b, ch_n = _run_chunk(
                    stm_train,
                    ntm_train,
                    cp_train,
                    res_train,
                    wt_train,
                    flg_train,
                    bkt_train,
                    resident_gpu,
                    True,
                    pair_fires,
                    surprise_energy,
                    t_wdl_train,
                    max_batches=steps_per_epoch if ddp_active else None,
                )
                ep_loss_sum += ch_mean * float(ch_b)
                ep_batches += ch_b
                ep_samples += ch_n
            else:
                assert io_pool is not None and prefetch_pool is not None
                shard_order = shard_rng.permutation(len(rank_shards))
                groups = _pack_superchunks(shard_order)
                use_pin_cpu = device.type == "cuda"
                remaining_batches = steps_per_epoch if ddp_active else None

                def _submit_group(g_idx: int) -> concurrent.futures.Future[tuple[int, bool]]:
                    sid = g_idx & 1
                    ev_prev = pin_events[sid]
                    if ev_prev is not None:
                        ev_prev.synchronize()
                        pin_events[sid] = None
                    return prefetch_pool.submit(
                        _fill_superchunk_slot,
                        groups[g_idx],
                        pin_slots[sid],
                        max_chunk_rows,
                        use_pin_cpu,
                        io_pool,
                    )

                fut = _submit_group(0) if groups else None
                for g_pos, _ in enumerate(groups):
                    if remaining_batches is not None and remaining_batches <= 0:
                        if fut is not None:
                            fut.result()
                        break
                    assert fut is not None
                    cur_sid = g_pos & 1
                    n_ch_g, has_b_g = fut.result()

                    slot_cpu = pin_slots[cur_sid]
                    chunk_bytes = n_ch_g * bytes_per_sample
                    have_gpu_slot = (
                        "s" in gpu_slot
                        and gpu_slot["s"].shape[0] >= n_ch_g
                        and (not has_b_g or "b" in gpu_slot)
                    )
                    fit_gpu = device.type == "cuda" and (
                        have_gpu_slot or chunk_bytes <= _gpu_vram_budget_bytes(device, max_frac=0.85)
                    )

                    if fit_gpu:
                        assert h2d_stream is not None
                        gpu_cap = max(max_chunk_rows, n_ch_g)
                        _alloc_nnue_stage_slot(
                            gpu_slot,
                            gpu_cap,
                            max_cols,
                            has_b_g,
                            device,
                            pin_memory=False,
                        )
                        cur_stream = torch.cuda.current_stream(device)
                        h2d_stream.wait_stream(cur_stream)
                        with torch.cuda.stream(h2d_stream):
                            gpu_slot["s"][:n_ch_g].copy_(slot_cpu["s"][:n_ch_g], non_blocking=True)
                            gpu_slot["n"][:n_ch_g].copy_(slot_cpu["n"][:n_ch_g], non_blocking=True)
                            gpu_slot["c"][:n_ch_g].copy_(slot_cpu["c"][:n_ch_g], non_blocking=True)
                            gpu_slot["r"][:n_ch_g].copy_(slot_cpu["r"][:n_ch_g], non_blocking=True)
                            gpu_slot["w"][:n_ch_g].copy_(slot_cpu["w"][:n_ch_g], non_blocking=True)
                            gpu_slot["f"][:n_ch_g].copy_(slot_cpu["f"][:n_ch_g], non_blocking=True)
                            if has_b_g:
                                gpu_slot["b"][:n_ch_g].copy_(slot_cpu["b"][:n_ch_g], non_blocking=True)
                            copy_ev = torch.cuda.Event()
                            copy_ev.record(h2d_stream)
                            pin_events[cur_sid] = copy_ev
                        cur_stream.wait_stream(h2d_stream)

                        s_t = gpu_slot["s"][:n_ch_g]
                        n_t = gpu_slot["n"][:n_ch_g]
                        c_t = gpu_slot["c"][:n_ch_g]
                        r_t = gpu_slot["r"][:n_ch_g]
                        w_t = gpu_slot["w"][:n_ch_g]
                        f_t = gpu_slot["f"][:n_ch_g]
                        b_t = gpu_slot["b"][:n_ch_g] if has_b_g else None
                    else:
                        s_t = slot_cpu["s"][:n_ch_g]
                        n_t = slot_cpu["n"][:n_ch_g]
                        c_t = slot_cpu["c"][:n_ch_g]
                        r_t = slot_cpu["r"][:n_ch_g]
                        w_t = slot_cpu["w"][:n_ch_g]
                        f_t = slot_cpu["f"][:n_ch_g]
                        b_t = slot_cpu["b"][:n_ch_g] if has_b_g else None

                    if g_pos + 1 < len(groups) and (remaining_batches is None or remaining_batches > 0):
                        fut = _submit_group(g_pos + 1)
                    else:
                        fut = None

                    ch_dev = device if fit_gpu else torch.device("cpu")
                    t_wdl_ch: Tensor | None = None
                    if teacher is not None and config.lwf_alpha > 0.0:
                        t_wdl_ch = torch.empty(n_ch_g, dtype=torch.float16, device=ch_dev)
                        t_step = max(batch_sz, 65536)
                        with torch.no_grad():
                            for t0 in range(0, n_ch_g, t_step):
                                t1 = min(n_ch_g, t0 + t_step)
                                ts = s_t[t0:t1].to(device, dtype=torch.int32, non_blocking=not fit_gpu)
                                tn = n_t[t0:t1].to(device, dtype=torch.int32, non_blocking=not fit_gpu)
                                tb_b = (
                                    b_t[t0:t1].to(device, dtype=torch.long, non_blocking=not fit_gpu)
                                    if b_t is not None
                                    else None
                                )
                                t_cp = teacher.forward_padded(ts, tn, tb_b, use_bf16=use_bf16)
                                t_wdl_ch[t0:t1] = torch.sigmoid(t_cp / lwf_teacher_scale).to(
                                    ch_dev, dtype=torch.float16
                                )

                    ch_mean, ch_b, ch_n = _run_chunk(
                        s_t,
                        n_t,
                        c_t,
                        r_t,
                        w_t,
                        f_t,
                        b_t,
                        fit_gpu,
                        g_pos + 1 == len(groups),
                        pair_fires,
                        surprise_energy,
                        t_wdl_ch,
                        max_batches=remaining_batches,
                    )
                    ep_loss_sum += ch_mean * float(ch_b)
                    ep_batches += ch_b
                    ep_samples += ch_n
                    if remaining_batches is not None:
                        remaining_batches -= ch_b
                    del t_wdl_ch

            net.clamp_quant_ranges()
            if (
                track_hot
                and pair_fires is not None
                and surprise_energy is not None
                and epoch % eff_hot_split_every == 0
                and ep_samples > 0
            ):
                total_ep_samples = ep_samples
                if ddp_active and dist is not None:
                    dist.all_reduce(pair_fires, op=dist.ReduceOp.SUM)
                    dist.all_reduce(surprise_energy, op=dist.ReduceOp.SUM)
                    cnt_t = torch.tensor([ep_samples], dtype=torch.int64, device=device)
                    dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
                    total_ep_samples = int(cnt_t.item())
                fire_rate = pair_fires / float(2 * total_ep_samples)
                n_dorm = int((fire_rate < config.hot_split_dormant_thresh).sum().item())
                n_res = adversarial_hot_split(
                    net,
                    optimizer,
                    fire_rate,
                    surprise_energy,
                    dormant_thresh=config.hot_split_dormant_thresh,
                    max_frac=config.hot_split_max_frac,
                    seed=config.seed + epoch * 1009,
                )
                if (n_res > 0 or n_dorm > 0) and is_main:
                    print(
                        f"[hot-split ep {epoch:02d}] resurrected={n_res} dormant={n_dorm} "
                        f"(cap={max(1, int(half * config.hot_split_max_frac))})",
                        flush=True,
                    )

            ep_sec = max(1e-6, time.perf_counter() - t_ep)
            samples_s = float(ep_samples * (world_size if ddp_active else 1)) / ep_sec
            ep_train_mean = ep_loss_sum / float(max(1, ep_batches))

            if is_main:
                if n_val > 0 and stm_val is not None:
                    live_state: dict[str, Tensor] | None = None
                    if ema_bundle is not None:
                        live_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                        net.load_state_dict(ema_bundle[0])
                        net.clamp_quant_ranges()
                    val_mse = _eval_validation(net)
                    if val_mse < best_val_loss:
                        best_val_loss = val_mse
                        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    if config.soup_k >= 2 and epoch >= soup_tail_start:
                        _record_soup_snapshot(soup_snapshots, val_mse, net.state_dict(), config.soup_k)
                    probes_str = _format_probe_evals(net, device)
                    if live_state is not None:
                        net.load_state_dict(live_state)
                        del live_state
                    print(
                        f"[nnue ep {epoch:02d}/{epochs}] train_loss={ep_train_mean:.6f} "
                        f"val_mse={val_mse:.6f} samples_s={samples_s:,.0f} {probes_str}",
                        flush=True,
                    )
                else:
                    if config.soup_k >= 2 and epoch >= soup_tail_start:
                        snap_sd = ema_bundle[0] if ema_bundle is not None else net.state_dict()
                        _record_soup_snapshot(soup_snapshots, ep_train_mean, snap_sd, config.soup_k)
                    print(
                        f"[nnue ep {epoch:02d}/{epochs}] train_loss={ep_train_mean:.6f} samples_s={samples_s:,.0f}",
                        flush=True,
                    )

        if is_main:
            if config.soup_k >= 2 and len(soup_snapshots) >= 2:
                _apply_same_basin_soup(
                    net,
                    soup_snapshots,
                    device,
                    eval_val_fn=_eval_validation if (n_val > 0 and stm_val is not None) else None,
                )
            elif best_state is not None:
                net.load_state_dict(best_state)
            elif ema_bundle is not None:
                net.load_state_dict(ema_bundle[0])
            net.to(device)
            net.clamp_quant_ranges()
        if ddp_active and dist is not None:
            for p in net.parameters():
                dist.broadcast(p.data, src=0)
            dist.barrier()
    finally:
        net.leaky_ste_alpha = 0.0
        ft_prev_buf = None
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=True)
        if io_pool is not None:
            io_pool.shutdown(wait=True)
        gpu_slot.clear()
        pin_slots.clear()
        if created_pg and dist is not None and dist.is_initialized():
            dist.destroy_process_group()

    return net, losses


def _train_nnue_streaming_shards(
    valid_paths: Sequence[tuple[Path, int]],
    config: NnueTrainConfig,
    epochs: int,
    model: ThreatNnue | DeepThreatNnue | None,
    val_frac: float,
    num_buckets: int,
    king_buckets: int,
    l1_size: int,
    pairwise: bool,
) -> tuple[ThreatNnue | DeepThreatNnue, list[float]]:
    """Train on multi-shard .npz NNUE datasets exceeding VRAM budget by streaming one shard at a time."""
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    _enable_cuda_tf32(device)
    use_bf16 = bool(config.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    if model is not None:
        net = model.to(device)
    elif king_buckets == KING_BUCKETS_V5:
        net = DeepThreatNnue(
            l1_size=l1_size, num_buckets=num_buckets, use_factorizer=config.use_factorizer
        ).to(device)
    else:
        net = ThreatNnue(
            l1_size=l1_size,
            num_buckets=num_buckets,
            king_buckets=king_buckets,
            pairwise=pairwise,
        ).to(device)
    teacher = _load_lwf_teacher(config, device) if isinstance(net, DeepThreatNnue) else None
    optimizer = _make_nnue_optimizer(
        net, lr=config.lr, weight_decay=config.weight_decay, device=device
    )
    need_act = isinstance(net, DeepThreatNnue) and config.group_l1 > 0.0
    forward_fn = _compile_forward_padded(net, config, device, with_act=need_act)
    ema_bundle = _init_nnue_ema(net, config.ema_decay)
    ema_interval = max(1, int(config.ema_every))
    global_step = 0
    last_ema_step = 0

    total_n = sum(cnt for _, cnt in valid_paths)
    s0_path, s0_n = valid_paths[0]
    n_val = min(500_000, int(s0_n * max(val_frac, 0.02))) if val_frac > 0.0 and s0_n >= 200 else 0
    rng = np.random.default_rng(config.seed)
    s0_perm = rng.permutation(s0_n)
    s0_val_idx = s0_perm[:n_val]
    s0_train_idx = s0_perm[n_val:]

    stm0, ntm0, targ0, _ = _load_padded_nnue_shard(s0_path, config.wdl_scale, king_buckets)
    stm_val = torch.from_numpy(stm0[s0_val_idx]).to(device) if n_val > 0 else None
    ntm_val = torch.from_numpy(ntm0[s0_val_idx]).to(device) if n_val > 0 else None
    targ_val = torch.from_numpy(targ0[s0_val_idx]).to(device) if n_val > 0 else None
    del stm0, ntm0, targ0

    batch_sz = config.batch_size
    steps_per_epoch = sum(
        max(1, ((cnt - (n_val if i == 0 else 0)) + batch_sz - 1) // batch_sz)
        for i, (_, cnt) in enumerate(valid_paths)
    )
    total_steps = max(1, epochs * steps_per_epoch)
    scheduler = _make_nnue_scheduler(optimizer, total_steps, config)
    print(
        f"[nnue stream] {len(valid_paths)} shards, total={total_n:,} (train={total_n - n_val:,}, "
        f"val={n_val:,}), steps/ep={steps_per_epoch}, loss_power={config.loss_power:.2f}",
        flush=True,
    )

    def _eval_val_stream(eval_net: ThreatNnue | DeepThreatNnue) -> float:
        assert stm_val is not None and ntm_val is not None and targ_val is not None
        eval_net.eval()
        val_sq_t = torch.zeros((), device=device)
        with torch.no_grad():
            for v0 in range(0, n_val, batch_sz):
                v1 = min(n_val, v0 + batch_sz)
                v_cp = eval_net.forward_padded(
                    stm_val[v0:v1].to(dtype=torch.int32),
                    ntm_val[v0:v1].to(dtype=torch.int32),
                    use_bf16=use_bf16,
                )
                v_pred = torch.sigmoid(v_cp / config.wdl_scale)
                val_sq_t.add_((v_pred - targ_val[v0:v1]).square().sum())
        return float(val_sq_t.item()) / float(n_val)

    best_val_loss = float("inf")
    best_state: dict[str, Tensor] | None = None
    soup_snapshots: list[tuple[float, dict[str, Tensor]]] = []
    losses: list[float] = []
    gen = torch.Generator(device=device).manual_seed(config.seed)

    for epoch in range(1, epochs + 1):
        net.train()
        t_ep = time.perf_counter()
        ep_loss_sum = 0.0
        ep_batches = 0
        ep_samples = 0
        shard_order = rng.permutation(len(valid_paths))
        n_shards_ep = len(shard_order)
        for s_pos, si in enumerate(shard_order):
            spath, _ = valid_paths[int(si)]
            sp, np_arr, tp, wp = _load_padded_nnue_shard(spath, config.wdl_scale, king_buckets)
            if int(si) == 0 and n_val > 0:
                sp = sp[s0_train_idx]
                np_arr = np_arr[s0_train_idx]
                tp = tp[s0_train_idx]
                if wp is not None:
                    wp = wp[s0_train_idx]
            n_sh = int(tp.shape[0])
            sh_bytes = n_sh * sp.shape[1] * 4 + n_sh * 8
            fit_gpu = device.type == "cuda" and sh_bytes <= _gpu_vram_budget_bytes(device, max_frac=0.80)

            s_t = torch.from_numpy(sp)
            n_t = torch.from_numpy(np_arr)
            t_t = torch.from_numpy(tp)
            w_t = torch.from_numpy(wp) if wp is not None else None
            if fit_gpu:
                s_t = s_t.to(device)
                n_t = n_t.to(device)
                t_t = t_t.to(device)
                if w_t is not None:
                    w_t = w_t.to(device)
                del sp, np_arr, tp, wp

            order = torch.randperm(
                n_sh, generator=gen if fit_gpu else None, device=device if fit_gpu else "cpu"
            )
            is_last_shard = s_pos + 1 == n_shards_ep
            sh_loss_t = torch.zeros((), device=device)
            sh_batches = 0
            for start in range(0, n_sh, batch_sz):
                stop = min(n_sh, start + batch_sz)
                sel = order[start:stop]
                if fit_gpu:
                    sb = s_t[sel].to(dtype=torch.int32)
                    nb = n_t[sel].to(dtype=torch.int32)
                    tb = t_t[sel]
                    wb = w_t[sel] if w_t is not None else None
                else:
                    sb = s_t[sel].to(device, dtype=torch.int32, non_blocking=True)
                    nb = n_t[sel].to(device, dtype=torch.int32, non_blocking=True)
                    tb = t_t[sel].to(device, non_blocking=True)
                    wb = w_t[sel].to(device, non_blocking=True) if w_t is not None else None
                if isinstance(net, DeepThreatNnue):
                    net.leaky_ste_alpha = _leaky_ste_alpha_at_step(
                        global_step,
                        total_steps,
                        warmup_frac=config.leaky_ste_warmup_frac,
                        max_alpha=config.leaky_ste_alpha,
                    )
                optimizer.zero_grad(set_to_none=True)
                if need_act:
                    eval_cp, ft_out = forward_fn(sb, nb, use_bf16=use_bf16)
                else:
                    eval_cp = forward_fn(sb, nb, use_bf16=use_bf16)
                    ft_out = None
                loss = wdl_sigmoid_mse(
                    eval_cp,
                    tb,
                    wb,
                    scale=config.wdl_scale,
                    loss_power=config.loss_power,
                    hard_mine_beta=config.hard_mine_beta,
                )
                if config.group_l1 > 0.0 and ft_out is not None:
                    eff_group_l1 = _group_l1_coeff_at_step(
                        global_step,
                        total_steps,
                        target_coeff=config.group_l1,
                        leaky_ste_warmup_frac=config.leaky_ste_warmup_frac,
                        leaky_ste_alpha=config.leaky_ste_alpha,
                    )
                    if eff_group_l1 > 0.0:
                        loss = loss + avx512_group_l1_penalty(ft_out, eff_group_l1)
                if teacher is not None and config.lwf_alpha > 0.0:
                    with torch.no_grad():
                        t_wdl = torch.sigmoid(teacher.forward_padded(sb, nb, use_bf16=use_bf16) / config.wdl_scale)
                    loss = loss + float(config.lwf_alpha) * wdl_sigmoid_mse(
                        eval_cp, t_wdl, wb, scale=config.wdl_scale, loss_power=2.0
                    )
                loss.backward()
                optimizer.step()
                scheduler.step()
                net.clamp_quant_ranges()
                is_ep_end = is_last_shard and stop == n_sh
                if ema_bundle is not None and (
                    (global_step + 1) % ema_interval == 0 or is_ep_end
                ):
                    last_ema_step = _update_nnue_ema(
                        ema_bundle,
                        ema_decay=config.ema_decay,
                        global_step=global_step,
                        last_ema_step=last_ema_step,
                    )
                global_step += 1
                sh_loss_t.add_(loss.detach())
                sh_batches += 1
                ep_samples += stop - start

            if sh_batches > 0:
                sh_mean = float((sh_loss_t / float(sh_batches)).item())
                losses.append(sh_mean)
                ep_loss_sum += sh_mean * float(sh_batches)
                ep_batches += sh_batches

            del s_t, n_t, t_t, w_t
            if not fit_gpu:
                del sp, np_arr, tp, wp

        ep_sec = max(1e-6, time.perf_counter() - t_ep)
        samples_s = float(ep_samples) / ep_sec
        if n_val > 0 and stm_val is not None and ntm_val is not None and targ_val is not None:
            live_state: dict[str, Tensor] | None = None
            if ema_bundle is not None:
                live_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                net.load_state_dict(ema_bundle[0])
                net.clamp_quant_ranges()
            val_mse = _eval_val_stream(net)
            if val_mse < best_val_loss:
                best_val_loss = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if config.soup_k >= 2 and epoch >= max(1, epochs - max(config.soup_k * 2, 4)):
                _record_soup_snapshot(soup_snapshots, val_mse, net.state_dict(), config.soup_k)
            probes_str = _format_probe_evals(net, device)
            if live_state is not None:
                net.load_state_dict(live_state)
                del live_state
            print(
                f"[nnue ep {epoch:02d}/{epochs}] train_loss={ep_loss_sum / max(1, ep_batches):.6f} "
                f"val_mse={val_mse:.6f} samples_s={samples_s:,.0f} {probes_str}",
                flush=True,
            )
        else:
            print(
                f"[nnue ep {epoch:02d}/{epochs}] train_loss={ep_loss_sum / max(1, ep_batches):.6f} "
                f"samples_s={samples_s:,.0f}",
                flush=True,
            )

    if config.soup_k >= 2 and len(soup_snapshots) >= 2:
        _apply_same_basin_soup(
            net,
            soup_snapshots,
            device,
            eval_val_fn=_eval_val_stream if (n_val > 0 and stm_val is not None) else None,
        )
    elif best_state is not None:
        net.load_state_dict(best_state)
    elif ema_bundle is not None:
        net.load_state_dict(ema_bundle[0])
    if isinstance(net, DeepThreatNnue):
        net.leaky_ste_alpha = 0.0
    net.to(device)
    net.clamp_quant_ranges()

    return net, losses


def train_nnue_packed_npz(
    npz_paths: Sequence[Path],
    config: NnueTrainConfig,
    epochs: int = 8,
    model: ThreatNnue | DeepThreatNnue | None = None,
    val_frac: float = 0.05,
    num_buckets: int = 1,
    king_buckets: int = 1,
    l1_size: int = L1_SIZE,
    pairwise: bool = False,
) -> tuple[ThreatNnue | DeepThreatNnue, list[float]]:
    """Train ThreatNnue / DeepThreatNnue from packed CSR .npz shards with dynamic 80% VRAM residency."""
    valid_paths: list[tuple[Path, int]] = []
    for path in npz_paths:
        if not path.is_file() or path.stat().st_size == 0:
            continue
        with np.load(path) as data:
            cnt = int(data["stm"].shape[0])
        if cnt > 0:
            valid_paths.append((path, cnt))
    if not valid_paths:
        raise ValueError("packed NPZ contains 0 samples")

    total_n = sum(cnt for _, cnt in valid_paths)
    device = torch.device(config.device)
    est_bytes = total_n * (64 * 4 + 8)
    vram_budget = _gpu_vram_budget_bytes(device, max_frac=0.80)
    should_stream = (
        len(valid_paths) > 1
        and (
            (device.type == "cuda" and est_bytes > vram_budget)
            or (device.type != "cuda" and est_bytes > 12_000_000_000)
        )
    )
    if should_stream:
        return _train_nnue_streaming_shards(
            valid_paths,
            config=config,
            epochs=epochs,
            model=model,
            val_frac=val_frac,
            num_buckets=num_buckets,
            king_buckets=king_buckets,
            l1_size=l1_size,
            pairwise=pairwise,
        )

    stm_pad_parts: list[np.ndarray] = []
    ntm_pad_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    has_non_unit_weights = False
    max_cols = 1

    for path, _ in valid_paths:
        stm_p, ntm_p, t_i, wt_opt = _load_padded_nnue_shard(path, config.wdl_scale, king_buckets)
        if wt_opt is not None:
            has_non_unit_weights = True
            wt_i = wt_opt
        else:
            wt_i = np.ones(t_i.shape[0], dtype=np.float32)
        max_cols = max(max_cols, stm_p.shape[1], ntm_p.shape[1])
        stm_pad_parts.append(stm_p)
        ntm_pad_parts.append(ntm_p)
        target_parts.append(t_i)
        weight_parts.append(wt_i)

    if king_buckets == KING_BUCKETS_V5:
        pad_val = NUM_FEATURES_V5
    elif king_buckets == KING_BUCKETS:
        pad_val = NUM_FEATURES_V3
    else:
        pad_val = NUM_FEATURES
    n = sum(int(p.shape[0]) for p in stm_pad_parts)
    stm_pad_np = np.full((n, max_cols), pad_val, dtype=np.int16)
    ntm_pad_np = np.full((n, max_cols), pad_val, dtype=np.int16)
    targets_np = np.empty(n, dtype=np.float32)
    weights_np = np.empty(n, dtype=np.float32) if has_non_unit_weights else None

    pos_off = 0
    for i in range(len(stm_pad_parts)):
        sp = stm_pad_parts[i]
        np_arr = ntm_pad_parts[i]
        m = int(sp.shape[0])
        stm_pad_np[pos_off : pos_off + m, : sp.shape[1]] = sp
        ntm_pad_np[pos_off : pos_off + m, : np_arr.shape[1]] = np_arr
        targets_np[pos_off : pos_off + m] = target_parts[i]
        if weights_np is not None:
            weights_np[pos_off : pos_off + m] = weight_parts[i]
        stm_pad_parts[i] = np.empty((0, 0), dtype=np.int16)
        ntm_pad_parts[i] = np.empty((0, 0), dtype=np.int16)
        pos_off += m
    del stm_pad_parts, ntm_pad_parts, target_parts, weight_parts

    rng = np.random.default_rng(config.seed)
    perm_all = rng.permutation(n)
    n_val = int(n * val_frac) if n >= 200 and val_frac > 0.0 else 0
    val_idx = perm_all[:n_val]
    train_idx = perm_all[n_val:]
    n_train = int(train_idx.shape[0])

    torch.manual_seed(config.seed)
    _enable_cuda_tf32(device)
    use_bf16 = bool(config.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    if model is not None:
        net = model.to(device)
    elif king_buckets == KING_BUCKETS_V5:
        net = DeepThreatNnue(
            l1_size=l1_size, num_buckets=num_buckets, use_factorizer=config.use_factorizer
        ).to(device)
    else:
        net = ThreatNnue(
            l1_size=l1_size,
            num_buckets=num_buckets,
            king_buckets=king_buckets,
            pairwise=pairwise,
        ).to(device)
    teacher = _load_lwf_teacher(config, device) if isinstance(net, DeepThreatNnue) else None
    optimizer = _make_nnue_optimizer(
        net, lr=config.lr, weight_decay=config.weight_decay, device=device
    )
    need_act = isinstance(net, DeepThreatNnue) and config.group_l1 > 0.0
    forward_fn = _compile_forward_padded(net, config, device, with_act=need_act)
    ema_bundle = _init_nnue_ema(net, config.ema_decay)
    ema_interval = max(1, int(config.ema_every))
    global_step = 0
    last_ema_step = 0

    batch_sz = min(config.batch_size, n_train)
    steps_per_epoch = max(1, (n_train + batch_sz - 1) // batch_sz)
    total_steps = max(1, epochs * steps_per_epoch)
    scheduler = _make_nnue_scheduler(optimizer, total_steps, config)

    # Allow full VRAM-resident loading up to ~80% of free VRAM (int16 indices kept directly in VRAM).
    data_bytes = n * max_cols * 4 + n * (8 if weights_np is not None else 4)
    resident_gpu = device.type == "cuda" and data_bytes <= _gpu_vram_budget_bytes(device, max_frac=0.80)

    stm_all_t = torch.from_numpy(stm_pad_np)
    ntm_all_t = torch.from_numpy(ntm_pad_np)
    targ_all_t = torch.from_numpy(targets_np)
    wt_all_t = torch.from_numpy(weights_np) if weights_np is not None else None

    if resident_gpu:
        stm_train = stm_all_t[train_idx].to(device)
        ntm_train = ntm_all_t[train_idx].to(device)
        targ_train = targ_all_t[train_idx].to(device)
        wt_train = wt_all_t[train_idx].to(device) if wt_all_t is not None else None
        if n_val > 0:
            stm_val = stm_all_t[val_idx].to(device)
            ntm_val = ntm_all_t[val_idx].to(device)
            targ_val = targ_all_t[val_idx].to(device)
        del stm_all_t, ntm_all_t, targ_all_t, wt_all_t, stm_pad_np, ntm_pad_np, targets_np, weights_np
    else:
        train_idx_t = torch.from_numpy(train_idx)
        val_idx_t = torch.from_numpy(val_idx)

    def _eval_val_npz(eval_net: ThreatNnue | DeepThreatNnue) -> float:
        eval_net.eval()
        val_sq_t = torch.zeros((), device=device)
        with torch.no_grad():
            for v0 in range(0, n_val, batch_sz):
                v1 = min(n_val, v0 + batch_sz)
                if resident_gpu:
                    vs = stm_val[v0:v1].to(dtype=torch.int32)
                    vn = ntm_val[v0:v1].to(dtype=torch.int32)
                    vt = targ_val[v0:v1]
                else:
                    vrow = val_idx_t[v0:v1]
                    vs = stm_all_t[vrow].to(device, dtype=torch.int32, non_blocking=True)
                    vn = ntm_all_t[vrow].to(device, dtype=torch.int32, non_blocking=True)
                    vt = targ_all_t[vrow].to(device, non_blocking=True)
                v_cp = eval_net.forward_padded(vs, vn, use_bf16=use_bf16)
                v_pred = torch.sigmoid(v_cp / config.wdl_scale)
                val_sq_t.add_((v_pred - vt).square().sum())
        return float(val_sq_t.item()) / float(n_val)

    best_val_loss = float("inf")
    best_state: dict[str, Tensor] | None = None
    soup_snapshots: list[tuple[float, dict[str, Tensor]]] = []
    losses: list[float] = []
    gen = torch.Generator(device=device if resident_gpu else "cpu").manual_seed(config.seed)

    for epoch in range(1, epochs + 1):
        net.train()
        t_ep = time.perf_counter()
        order = torch.randperm(n_train, generator=gen, device=device if resident_gpu else "cpu")
        ep_loss_t = torch.zeros((), device=device)
        chunk_loss_t = torch.zeros((), device=device)
        chunk_batches = 0
        ep_batches = 0
        for start in range(0, n_train, batch_sz):
            stop = min(n_train, start + batch_sz)
            sel = order[start:stop]
            if resident_gpu:
                s_b = stm_train[sel].to(dtype=torch.int32)
                n_b = ntm_train[sel].to(dtype=torch.int32)
                t_b = targ_train[sel]
                batch_w = wt_train[sel] if wt_train is not None else None
            else:
                row_idx = train_idx_t[sel]
                s_b = stm_all_t[row_idx].to(device, dtype=torch.int32, non_blocking=True)
                n_b = ntm_all_t[row_idx].to(device, dtype=torch.int32, non_blocking=True)
                t_b = targ_all_t[row_idx].to(device, non_blocking=True)
                batch_w = wt_all_t[row_idx].to(device, non_blocking=True) if wt_all_t is not None else None
            if isinstance(net, DeepThreatNnue):
                net.leaky_ste_alpha = _leaky_ste_alpha_at_step(
                    global_step,
                    total_steps,
                    warmup_frac=config.leaky_ste_warmup_frac,
                    max_alpha=config.leaky_ste_alpha,
                )
            optimizer.zero_grad(set_to_none=True)
            if need_act:
                eval_cp, ft_out = forward_fn(s_b, n_b, use_bf16=use_bf16)
            else:
                eval_cp = forward_fn(s_b, n_b, use_bf16=use_bf16)
                ft_out = None
            loss = wdl_sigmoid_mse(
                eval_cp,
                t_b,
                batch_w,
                scale=config.wdl_scale,
                loss_power=config.loss_power,
                hard_mine_beta=config.hard_mine_beta,
            )
            if config.group_l1 > 0.0 and ft_out is not None:
                eff_group_l1 = _group_l1_coeff_at_step(
                    global_step,
                    total_steps,
                    target_coeff=config.group_l1,
                    leaky_ste_warmup_frac=config.leaky_ste_warmup_frac,
                    leaky_ste_alpha=config.leaky_ste_alpha,
                )
                if eff_group_l1 > 0.0:
                    loss = loss + avx512_group_l1_penalty(ft_out, eff_group_l1)
            if teacher is not None and config.lwf_alpha > 0.0:
                with torch.no_grad():
                    t_wdl = torch.sigmoid(teacher.forward_padded(s_b, n_b, use_bf16=use_bf16) / config.wdl_scale)
                loss = loss + float(config.lwf_alpha) * wdl_sigmoid_mse(
                    eval_cp, t_wdl, batch_w, scale=config.wdl_scale, loss_power=2.0
                )
            loss.backward()
            optimizer.step()
            scheduler.step()
            net.clamp_quant_ranges()
            if ema_bundle is not None and (
                (global_step + 1) % ema_interval == 0 or stop == n_train
            ):
                last_ema_step = _update_nnue_ema(
                    ema_bundle,
                    ema_decay=config.ema_decay,
                    global_step=global_step,
                    last_ema_step=last_ema_step,
                )
            loss_det = loss.detach()
            global_step += 1
            ep_loss_t.add_(loss_det)
            chunk_loss_t.add_(loss_det)
            chunk_batches += 1
            ep_batches += 1
            if (
                chunk_batches >= 64
                or stop == n_train
                or (epochs == 1 and steps_per_epoch >= 2 and ep_batches == steps_per_epoch // 2)
            ):
                losses.append(float((chunk_loss_t / float(chunk_batches)).item()))
                chunk_loss_t.zero_()
                chunk_batches = 0

        ep_sec = max(1e-6, time.perf_counter() - t_ep)
        samples_s = float(n_train) / ep_sec
        if n_val > 0:
            live_state: dict[str, Tensor] | None = None
            if ema_bundle is not None:
                live_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                net.load_state_dict(ema_bundle[0])
                net.clamp_quant_ranges()
            val_mse = _eval_val_npz(net)
            if val_mse < best_val_loss:
                best_val_loss = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if config.soup_k >= 2 and epoch >= max(1, epochs - max(config.soup_k * 2, 4)):
                _record_soup_snapshot(soup_snapshots, val_mse, net.state_dict(), config.soup_k)
            if epoch == 1 or epoch == epochs or epoch % 5 == 0:
                ep_mean = float((ep_loss_t / float(max(1, ep_batches))).item())
                probes_str = _format_probe_evals(net, device)
                print(
                    f"[nnue ep {epoch:02d}/{epochs}] train_loss={ep_mean:.6f} "
                    f"val_mse={val_mse:.6f} samples_s={samples_s:,.0f} {probes_str}",
                    flush=True,
                )
            if live_state is not None:
                net.load_state_dict(live_state)
                del live_state
        elif epoch == 1 or epoch == epochs or epoch % 5 == 0:
            ep_mean = float((ep_loss_t / float(max(1, ep_batches))).item())
            print(
                f"[nnue ep {epoch:02d}/{epochs}] train_loss={ep_mean:.6f} samples_s={samples_s:,.0f}",
                flush=True,
            )

    if config.soup_k >= 2 and len(soup_snapshots) >= 2:
        _apply_same_basin_soup(
            net,
            soup_snapshots,
            device,
            eval_val_fn=_eval_val_npz if n_val > 0 else None,
        )
    elif best_state is not None:
        net.load_state_dict(best_state)
    elif ema_bundle is not None:
        net.load_state_dict(ema_bundle[0])
    if isinstance(net, DeepThreatNnue):
        net.leaky_ste_alpha = 0.0
    net.to(device)
    net.clamp_quant_ranges()

    return net, losses


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train Finn Threat-Input SCReLU / Pairwise-SCReLU NNUE and export FNNUE001-005."
    )
    parser.add_argument(
        "shards",
        nargs="*",
        type=Path,
        help="Input JSONL, .npz, shard_*_stm_idx.npy, or .npy shard directory paths",
    )
    parser.add_argument(
        "--npy-dir",
        type=Path,
        default=None,
        help="Directory of finn-datagen shard_*_{stm_idx,ntm_idx,cp,res,weight,flags,bucket}.npy files",
    )
    parser.add_argument(
        "--train-npz",
        "--data",
        dest="extra_inputs",
        type=Path,
        nargs="*",
        default=(),
        help="Additional input .npz files, .npy shard directory, or shard_*_stm_idx.npy paths",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output .fnnue file path")
    parser.add_argument("--save-ckpt", type=Path, default=None, help="Optional .pt checkpoint output path")
    parser.add_argument("--init-ckpt", type=Path, default=None, help="Optional .pt checkpoint to warm-start from")
    parser.add_argument(
        "--widen-from",
        type=Path,
        default=None,
        help="Optional FNNUE005/006/007 .fnnue file for lossless Pairwise-SCReLU Net2WiderNet (and V5->V6 upgrade) init",
    )
    parser.add_argument("--arch", type=str, choices=("v4", "v5", "v6", "v7"), default="v4")
    parser.add_argument(
        "--psqt",
        action="store_true",
        default=False,
        help="Enable direct incremental PSQT bypass head (outputs FNNUE006/007; auto-enabled for --arch v6/v7)",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (default: 16384 for .npy shards, 256 for legacy .npz/.jsonl)",
    )
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--loss-power", type=float, default=2.0)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument(
        "--whole-shard-val",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hold out 2-3 whole shards for validation when >= 10 shards (eliminates RAM masking and in-game leakage)",
    )
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA forward_padded")
    parser.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use BF16 autocast for dense FC layers on CUDA while keeping FT/loss in FP32 (default=enabled)",
    )
    parser.add_argument(
        "--bf16-ft",
        action="store_true",
        default=False,
        help="Cast effective FT table to BF16 during embedding_bag on CUDA when --bf16 is enabled (L2-resident on Blackwell)",
    )
    parser.add_argument(
        "--factorizer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable 3-Tier Hierarchical Virtual Factorizer (PS + King-Zone + Threat-Type) for V5/V6 (default=enabled)",
    )
    parser.add_argument(
        "--wdl-scale",
        type=float,
        default=float(EVAL_SCALE),
        help="Base logistic WDL centipawn scale (default=400.0)",
    )
    parser.add_argument(
        "--auto-wdl-scale",
        action="store_true",
        default=False,
        help="Fit empirical data_wdl_scale from (cp, res) before epoch 1 to cure eval scale inflation",
    )
    parser.add_argument(
        "--target-wdl-scale",
        type=float,
        default=0.0,
        help="Target student WDL centipawn scale (0.0=use --wdl-scale; e.g. 300.0 anchors +100cp near 58%% win)",
    )
    parser.add_argument(
        "--bucket-balance-alpha",
        type=float,
        default=0.0,
        help="Inverse-power output-bucket reweighting exponent in [0, 1] (0=disabled, e.g. 0.35 for endgame balance)",
    )
    parser.add_argument(
        "--dir-weights",
        type=str,
        default=None,
        help="Comma-separated positive replay weights matching input shard directories (e.g. 1.0,0.55,1.25)",
    )
    parser.add_argument(
        "--flags-mask",
        type=int,
        default=0,
        help="Optional bitmask filter keeping only samples where (flags & flags_mask) != 0 (e.g. 15 for high-signal/deep positions)",
    )
    parser.add_argument(
        "--wdl-blend",
        type=float,
        default=None,
        help="Fixed search-vs-outcome WDL blend weight (overrides annealing if start/end not set)",
    )
    parser.add_argument(
        "--wdl-blend-start",
        type=float,
        default=None,
        help="Starting WDL search blend weight for GPU annealing (default=0.85)",
    )
    parser.add_argument(
        "--wdl-blend-end",
        type=float,
        default=None,
        help="Final WDL search blend weight for GPU annealing (default=0.55)",
    )
    parser.add_argument(
        "--wdl-blend-schedule",
        choices=("cosine", "linear"),
        default="cosine",
        help="GPU WDL-blend annealing curve (default=cosine)",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=("cosine", "wsd", "wsd_sqrt", "wsd_cosine"),
        default="cosine",
        help="Learning rate schedule (default=cosine; wsd uses 1-sqrt(p) cooldown)",
    )
    parser.add_argument("--warmup-frac", type=float, default=0.03)
    parser.add_argument("--wsd-decay-frac", type=float, default=0.20)
    parser.add_argument("--min-lr-ratio", type=float, default=0.02)
    parser.add_argument(
        "--group-l1",
        type=float,
        default=0.0,
        help="4-lane AVX-512 Group-L1 sparsity regularizer strength on post-pairwise ft_out (0=disabled)",
    )
    parser.add_argument(
        "--hot-split-every",
        type=int,
        default=0,
        help="Run surprise-directed dormant-neuron resurrection every N epochs (0=disabled)",
    )
    parser.add_argument(
        "--leaky-ste-warmup-frac",
        type=float,
        default=0.20,
        help="Fraction of total steps with annealed leaky-STE FT gradient warmup (0=disabled, default=0.20)",
    )
    parser.add_argument(
        "--leaky-ste-alpha",
        type=float,
        default=0.05,
        help="Initial leaky-STE negative slope in [-0.5, 0.0] during FT warmup (default=0.05)",
    )
    parser.add_argument(
        "--deep-weight-mult",
        type=float,
        default=1.35,
        help="Sample loss weight multiplier for FLAG_DEEP (bit 8) positions (1.0=disabled, default=1.35)",
    )
    parser.add_argument(
        "--lwf-teacher",
        type=Path,
        default=None,
        help="Optional previous FNNUE005/006 .fnnue teacher path for Learning-without-Forgetting (LwF)",
    )
    parser.add_argument(
        "--lwf-alpha",
        type=float,
        default=0.0,
        help="Weight on LwF distillation loss when --lwf-teacher is set",
    )
    parser.add_argument(
        "--lwf-wdl-scale",
        type=float,
        default=0.0,
        help="WDL sigmoid divisor for --lwf-teacher centipawns (0=use target/student WDL scale)",
    )
    parser.add_argument(
        "--hard-mine-beta",
        type=float,
        default=0.0,
        help="Online error-driven hard-mining reweighting strength (0=disabled)",
    )
    parser.add_argument(
        "--soup-k",
        type=int,
        default=0,
        help="Same-Basin NNUE Soup checkpoint count to merge at end of training (0=disabled)",
    )
    parser.add_argument(
        "--ft-weight-decay",
        type=float,
        default=0.0,
        help="AdamW weight decay on main FT table (default=0.0; recommended 0.02)",
    )
    parser.add_argument(
        "--factorizer-weight-decay",
        type=float,
        default=0.0,
        help="AdamW weight decay on virtual factorizer and PSQT tables (default=0.0; recommended 4e-5)",
    )
    parser.add_argument(
        "--dense-weight-decay",
        type=float,
        default=None,
        help="AdamW weight decay on dense FC layers (defaults to --weight-decay; recommended 0.0)",
    )
    parser.add_argument(
        "--ft-bucket-lr-mult",
        type=float,
        default=1.0,
        help="Effective post-step LR multiplier for king-bucket piece-square FT rows (default=1.0)",
    )
    parser.add_argument(
        "--threat-lr-mult",
        type=float,
        default=1.0,
        help="Effective post-step LR multiplier for threat FT rows (default=1.0)",
    )
    parser.add_argument(
        "--qp-asymmetry",
        type=float,
        default=0.0,
        help="Overestimation penalty multiplier when pred_wdl > target_wdl (default=0.0; recommended 0.23)",
    )
    parser.add_argument("--l1-size", type=int, default=None)
    parser.add_argument("--pairwise", action="store_true", help="Enable FNNUE004 Pairwise SCReLU")
    parser.add_argument("--buckets", type=int, choices=(1, OUTPUT_BUCKETS), default=1)
    parser.add_argument("--king-buckets", type=int, choices=(1, KING_BUCKETS), default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    all_inputs: list[Path] = list(args.shards)
    if args.npy_dir is not None:
        all_inputs.insert(0, args.npy_dir)
    if args.extra_inputs:
        all_inputs.extend(args.extra_inputs)
    if not all_inputs:
        parser.error("provide input shard paths, --npy-dir, or --train-npz/--data")

    parsed_dir_weights: tuple[float, ...] | None = None
    if args.dir_weights is not None:
        raw_parts = [tok.strip() for tok in args.dir_weights.split(",") if tok.strip()]
        try:
            parsed_dir_weights = tuple(float(tok) for tok in raw_parts)
        except ValueError as exc:
            parser.error(f"invalid --dir-weights {args.dir_weights!r}: {exc}")
        if len(parsed_dir_weights) != len(all_inputs):
            parser.error(
                f"--dir-weights has {len(parsed_dir_weights)} value(s), "
                f"expected {len(all_inputs)} to match input shard paths"
            )
        if any(not math.isfinite(w) or w <= 0.0 for w in parsed_dir_weights):
            parser.error(f"--dir-weights entries must be finite positive floats: {parsed_dir_weights}")

    npy_shards = discover_npy_shards(all_inputs)
    is_npy_mode = len(npy_shards) > 0

    if args.wdl_blend is not None and args.wdl_blend_start is None and args.wdl_blend_end is None:
        blend_start = float(args.wdl_blend)
        blend_end = float(args.wdl_blend)
    else:
        blend_start = float(args.wdl_blend_start) if args.wdl_blend_start is not None else 0.85
        blend_end = float(args.wdl_blend_end) if args.wdl_blend_end is not None else 0.55

    eff_batch = args.batch_size if args.batch_size is not None else (16384 if is_npy_mode else 256)
    if is_npy_mode:
        if args.arch in ("v6", "v7"):
            arch = args.arch
        else:
            # Auto-detect V6 shards (pad_idx == 27648 > 12288) if --arch was omitted.
            sample_mm = np.load(npy_shards[0]["stm_idx"], mmap_mode="r")
            max_idx = int(sample_mm[: min(1024, sample_mm.shape[0])].max()) if sample_mm.shape[0] > 0 else 0
            arch = "v6" if max_idx > NUM_FEATURES_V5 else "v5"
    else:
        arch = args.arch

    cfg = NnueTrainConfig(
        steps=args.steps,
        batch_size=eff_batch,
        lr=args.lr,
        weight_decay=args.weight_decay,
        wdl_scale=args.wdl_scale,
        ema_decay=args.ema_decay,
        loss_power=args.loss_power,
        compile_model=args.compile,
        seed=args.seed,
        device=args.device,
        use_bf16=args.bf16,
        use_factorizer=args.factorizer,
        wdl_blend_start=blend_start,
        wdl_blend_end=blend_end,
        wdl_blend_schedule=args.wdl_blend_schedule,
        lr_schedule=args.lr_schedule,
        warmup_frac=args.warmup_frac,
        wsd_decay_frac=args.wsd_decay_frac,
        min_lr_ratio=args.min_lr_ratio,
        group_l1=args.group_l1,
        hot_split_every=args.hot_split_every,
        leaky_ste_warmup_frac=args.leaky_ste_warmup_frac,
        leaky_ste_alpha=args.leaky_ste_alpha,
        deep_weight_mult=args.deep_weight_mult,
        lwf_teacher_path=args.lwf_teacher,
        lwf_alpha=args.lwf_alpha,
        lwf_wdl_scale=args.lwf_wdl_scale,
        hard_mine_beta=args.hard_mine_beta,
        soup_k=args.soup_k,
        auto_wdl_scale=args.auto_wdl_scale,
        target_wdl_scale=args.target_wdl_scale,
        bucket_balance_alpha=args.bucket_balance_alpha,
        dir_weights=parsed_dir_weights,
        flags_mask=args.flags_mask,
        bf16_ft=args.bf16_ft,
        ft_weight_decay=args.ft_weight_decay,
        factorizer_weight_decay=args.factorizer_weight_decay,
        dense_weight_decay=args.dense_weight_decay,
        ft_bucket_lr_mult=args.ft_bucket_lr_mult,
        threat_lr_mult=args.threat_lr_mult,
        qp_asymmetry=args.qp_asymmetry,
        whole_shard_val=args.whole_shard_val,
    )
    rank, _, world_size = _detect_ddp_env()
    is_main = rank == 0 or world_size <= 1
    use_psqt = bool(args.psqt or arch in ("v6", "v7"))
    l2_size = L2_SIZE_V7 if arch == "v7" else L2_SIZE_V5
    l3_screlu = arch == "v7"
    if arch in ("v5", "v6", "v7"):
        l1_size = args.l1_size if args.l1_size is not None else 1024
        king_buckets = KING_BUCKETS_V6 if arch in ("v6", "v7") else KING_BUCKETS_V5
        num_buckets = OUTPUT_BUCKETS
        pairwise = True
    else:
        l1_size = args.l1_size if args.l1_size is not None else L1_SIZE
        king_buckets = KING_BUCKETS if args.pairwise else args.king_buckets
        num_buckets = OUTPUT_BUCKETS if (args.pairwise or king_buckets == KING_BUCKETS) else args.buckets
        pairwise = args.pairwise

    warm_model: DeepThreatNnue | None = None
    if args.widen_from is not None:
        if arch not in ("v5", "v6", "v7"):
            raise ValueError("--widen-from requires --arch v5/v6/v7 (or .npy V5/V6 shards)")
        warm_model = load_fnnue_v5_model(
            args.widen_from,
            target_l1=l1_size,
            target_king_buckets=king_buckets,
            target_l2=l2_size,
            use_psqt=use_psqt,
            use_factorizer=args.factorizer,
            seed=args.seed,
        )
        warm_model.clamp_quant_ranges()
    elif args.init_ckpt is not None:
        if arch not in ("v5", "v6", "v7"):
            raise ValueError("--init-ckpt currently requires --arch v5/v6/v7")
        ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        ckpt_l1 = int(ckpt["l1_size"])
        ckpt_buckets = int(ckpt["num_buckets"])
        ckpt_kb = int(ckpt.get("king_buckets", KING_BUCKETS_V5))
        ckpt_l2 = int(ckpt.get("l2_size", L2_SIZE_V5))
        ckpt_l3_screlu = bool(ckpt.get("l3_screlu", ckpt_l2 == L2_SIZE_V7))
        ckpt_psqt = bool(ckpt.get("use_psqt", ckpt_kb == KING_BUCKETS_V6 or ckpt_l2 == L2_SIZE_V7))
        if (
            ckpt_l1 != l1_size
            or ckpt_buckets != num_buckets
            or ckpt_kb != king_buckets
            or ckpt_l2 != l2_size
            or ckpt_l3_screlu != l3_screlu
        ):
            raise ValueError(
                f"--init-ckpt shape mismatch: got l1={ckpt_l1}, l2={ckpt_l2}, kb={ckpt_kb}, buckets={ckpt_buckets}, "
                f"expected l1={l1_size}, l2={l2_size}, kb={king_buckets}, buckets={num_buckets}"
            )
        warm_model = DeepThreatNnue(
            l1_size=ckpt_l1,
            num_buckets=ckpt_buckets,
            king_buckets=ckpt_kb,
            use_psqt=bool(use_psqt or ckpt_psqt),
            use_factorizer=args.factorizer,
            l2_size=ckpt_l2,
            l3_screlu=ckpt_l3_screlu,
        )
        warm_model.load_state_dict(ckpt["model"], strict=True)
        warm_model.clamp_quant_ranges()

    if is_npy_mode:
        model, losses = train_nnue_npy_dir(
            all_inputs,
            cfg,
            epochs=args.epochs,
            model=warm_model,
            val_frac=args.val_frac,
            l1_size=l1_size,
            king_buckets=king_buckets,
            use_psqt=use_psqt,
            l2_size=l2_size,
            l3_screlu=l3_screlu,
        )
        sample_label = (
            f"{len(npy_shards)} zero-copy npy shard(s) x {args.epochs} epochs "
            f"(arch={arch}, kb={king_buckets}, psqt={use_psqt}, l1={l1_size}, l2={l2_size}, factorizer={args.factorizer}, bf16={args.bf16})"
        )
    elif all(p.suffix == ".npz" for p in all_inputs):
        model, losses = train_nnue_packed_npz(
            all_inputs,
            cfg,
            epochs=args.epochs,
            model=warm_model,
            val_frac=args.val_frac,
            num_buckets=num_buckets,
            king_buckets=king_buckets,
            l1_size=l1_size,
            pairwise=pairwise,
        )
        sample_label = (
            f"{len(all_inputs)} packed npz shard(s) x {args.epochs} epochs "
            f"(arch={arch}, l1={l1_size}, pairwise={pairwise}, king_buckets={king_buckets}, buckets={num_buckets})"
        )
    else:
        samples = load_jsonl_samples(
            all_inputs, max_samples=args.max_samples, king_buckets=king_buckets
        )
        init_model: ThreatNnue | DeepThreatNnue = (
            warm_model
            if warm_model is not None
            else (
                DeepThreatNnue(
                    l1_size=l1_size,
                    num_buckets=num_buckets,
                    king_buckets=king_buckets,
                    use_psqt=use_psqt,
                    use_factorizer=args.factorizer,
                    l2_size=l2_size,
                    l3_screlu=l3_screlu,
                )
                if arch in ("v5", "v6", "v7")
                else ThreatNnue(
                    l1_size=l1_size,
                    num_buckets=num_buckets,
                    king_buckets=king_buckets,
                    pairwise=pairwise,
                )
            )
        )
        model, losses = train_nnue(samples, cfg, model=init_model)
        sample_label = (
            f"{len(samples)} JSONL samples x {cfg.steps} steps "
            f"(arch={arch}, kb={king_buckets}, psqt={use_psqt}, l1={l1_size}, l2={l2_size}, pairwise={pairwise}, buckets={num_buckets})"
        )

    if is_main:
        if args.save_ckpt is not None:
            args.save_ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp_ckpt = args.save_ckpt.with_suffix(".pt.tmp")
            torch.save(
                {
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "arch": arch,
                    "l1_size": l1_size,
                    "l2_size": getattr(model, "l2_size", L2_SIZE_V5),
                    "l3_screlu": getattr(model, "l3_screlu", False),
                    "king_buckets": king_buckets,
                    "num_buckets": num_buckets,
                    "use_psqt": getattr(model, "use_psqt", False),
                    "use_factorizer": getattr(model, "use_factorizer", False),
                },
                tmp_ckpt,
            )
            tmp_ckpt.replace(args.save_ckpt)

        out_path = export_fnnue(model, args.out)
        print(
            f"trained {sample_label} "
            f"(loss {losses[0]:.6f} -> {losses[-1]:.6f}); exported {out_path} ({out_path.stat().st_size} bytes)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

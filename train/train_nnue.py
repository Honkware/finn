#!/usr/bin/env python3
"""PyTorch trainer and FNNUE001 binary exporter for Finn's Threat-Input NNUE."""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

# Exact layout and quantization constants matching crates/finn-ab/src/nnue.rs.
L1_SIZE = 512
L1_MAX = 2048
HALF_PS_FEATURES = 2 * 6 * 64
KING_BUCKETS = 8
THREAT_SQ_BUCKETS = 8
THREAT_FEATURES = 2 * 6 * THREAT_SQ_BUCKETS * 2
NUM_FEATURES = HALF_PS_FEATURES + THREAT_FEATURES
NUM_FEATURES_V3 = KING_BUCKETS * HALF_PS_FEATURES + THREAT_FEATURES

KING_BUCKETS_V5 = 12
THREAT_FEATURES_V5 = 2 * 6 * 4 * 64
NUM_FEATURES_V5 = KING_BUCKETS_V5 * HALF_PS_FEATURES + THREAT_FEATURES_V5

KING_BUCKETS_V6 = 16
V6_TO_V5_KING_BUCKET = (0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11)
FACTOR_THREAT_FEATURES_V6 = 2 * 4 * 5 * 64
PAWN_STRUCT_FEATURES_V6 = 2 * 4 * 64
NUM_FEATURES_V6 = (
    KING_BUCKETS_V6 * HALF_PS_FEATURES
    + THREAT_FEATURES_V5
    + FACTOR_THREAT_FEATURES_V6
    + PAWN_STRUCT_FEATURES_V6
)

L2_SIZE_V5 = 16
L3_SIZE_V5 = 32
Q_ACT_V5 = 127
Q_L_V5 = 64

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
    if rank == 0:
        bucket = mf
    elif rank == 1:
        bucket = 4 + mf
    elif rank in (2, 3):
        bucket = 8 + mf
    elif rank in (4, 5):
        bucket = 12 + (mf >> 1)
    else:
        bucket = 14 + (mf >> 1)
    return bucket, mirror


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


def extract_fen_features_v5(fen: str) -> tuple[list[int], list[int], int]:
    """Parse a FEN string into FNNUE005 (white_features, black_features, stm) matching finn-ab."""
    color_bb, piece_bb, threats, pawn_threats, stm = _parse_fen_state(fen)
    wk_bb = color_bb[WHITE] & piece_bb[KING]
    bk_bb = color_bb[BLACK] & piece_bb[KING]
    w_kb, w_mir = king_bucket_and_mirror_v5_osq((wk_bb & -wk_bb).bit_length() - 1) if wk_bb else (0, False)
    b_kb, b_mir = (
        king_bucket_and_mirror_v5_osq(((bk_bb & -bk_bb).bit_length() - 1) ^ 56) if bk_bb else (0, False)
    )
    threat_base = KING_BUCKETS_V5 * HALF_PS_FEATURES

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


def factor_threat_feature_v6(
    threat_base: int,
    persp: int,
    mirror: bool,
    victim_color: int,
    att_type: int,
    victim_piece: int,
    sq: int,
) -> int:
    rel_owner = 0 if victim_color == persp else 1
    osq = orient_square(persp, sq) ^ (7 if mirror else 0)
    return (
        threat_base
        + THREAT_FEATURES_V5
        + (((rel_owner * 4 + att_type) * 5 + victim_piece) * 64)
        + osq
    )


def pawn_struct_feature_v6(
    threat_base: int,
    persp: int,
    mirror: bool,
    pawn_color: int,
    flag: int,
    sq: int,
) -> int:
    rel_owner = 0 if pawn_color == persp else 1
    osq = orient_square(persp, sq) ^ (7 if mirror else 0)
    return (
        threat_base
        + THREAT_FEATURES_V5
        + FACTOR_THREAT_FEATURES_V6
        + ((rel_owner * 4 + flag) * 64)
        + osq
    )


def _nort_fill_64(b: int) -> int:
    b = (b | (b << 8)) & _MASK_64
    b = (b | (b << 16)) & _MASK_64
    b = (b | (b << 32)) & _MASK_64
    return b


def _sout_fill_64(b: int) -> int:
    b |= b >> 8
    b |= b >> 16
    b |= b >> 32
    return b & _MASK_64


def _adj_files_64(b: int) -> int:
    return (((b & (~_FILE_A & _MASK_64)) >> 1) | ((b & (~_FILE_H & _MASK_64)) << 1)) & _MASK_64


def extract_fen_features_v6(fen: str) -> tuple[list[int], list[int], int]:
    """Parse a FEN string into FNNUE006 (white_features, black_features, stm) matching finn-ab."""
    color_bb, piece_bb, threats, pawn_threats, stm = _parse_fen_state(fen)
    occ = color_bb[WHITE] | color_bb[BLACK]
    wk_bb = color_bb[WHITE] & piece_bb[KING]
    bk_bb = color_bb[BLACK] & piece_bb[KING]
    w_kb, w_mir = king_bucket_and_mirror_v6_osq((wk_bb & -wk_bb).bit_length() - 1) if wk_bb else (0, False)
    b_kb, b_mir = (
        king_bucket_and_mirror_v6_osq(((bk_bb & -bk_bb).bit_length() - 1) ^ 56) if bk_bb else (0, False)
    )
    threat_base = KING_BUCKETS_V6 * HALF_PS_FEATURES

    # Exact non-pawn attack bitboards: [color][0=N, 1=B, 2=R, 3=Q]
    np_threats = [[0, 0, 0, 0], [0, 0, 0, 0]]
    for c in (WHITE, BLACK):
        ours = color_bb[c]
        kn = ours & piece_bb[KNIGHT]
        while kn:
            lsb = kn & -kn
            np_threats[c][0] |= _KNIGHT_ATTACKS[lsb.bit_length() - 1]
            kn ^= lsb
        bi = ours & piece_bb[BISHOP]
        while bi:
            lsb = bi & -bi
            np_threats[c][1] |= _slider_attacks(lsb.bit_length() - 1, occ, _DIAG_DIRS)
            bi ^= lsb
        rk = ours & piece_bb[ROOK]
        while rk:
            lsb = rk & -rk
            np_threats[c][2] |= _slider_attacks(lsb.bit_length() - 1, occ, _ORTHO_DIRS)
            rk ^= lsb
        qn = ours & piece_bb[QUEEN]
        while qn:
            lsb = qn & -qn
            sq = lsb.bit_length() - 1
            np_threats[c][3] |= _slider_attacks(sq, occ, _DIAG_DIRS) | _slider_attacks(sq, occ, _ORTHO_DIRS)
            qn ^= lsb

    wp = color_bb[WHITE] & piece_bb[PAWN]
    bp = color_bb[BLACK] & piece_bb[PAWN]
    bp_front = _sout_fill_64(bp >> 8)
    wp_front = _nort_fill_64((wp << 8) & _MASK_64)
    w_file = _nort_fill_64(wp) | _sout_fill_64(wp)
    b_file = _nort_fill_64(bp) | _sout_fill_64(bp)
    pawn_struct = (
        (
            wp & (~(bp_front | _adj_files_64(bp_front)) & _MASK_64),
            wp & (~_adj_files_64(w_file) & _MASK_64),
            wp & pawn_threats[WHITE],
            wp & (_nort_fill_64((wp << 8) & _MASK_64) | _sout_fill_64(wp >> 8)),
        ),
        (
            bp & (~(wp_front | _adj_files_64(wp_front)) & _MASK_64),
            bp & (~_adj_files_64(b_file) & _MASK_64),
            bp & pawn_threats[BLACK],
            bp & (_nort_fill_64((bp << 8) & _MASK_64) | _sout_fill_64(bp >> 8)),
        ),
    )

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

        for at in range(4):
            atk_bb = np_threats[1 - c][at] & color_bb[c]
            if not atk_bb:
                continue
            for vp in range(5):
                m = atk_bb & piece_bb[vp]
                while m:
                    lsb = m & -m
                    sq = lsb.bit_length() - 1
                    white_feats.append(
                        factor_threat_feature_v6(threat_base, WHITE, w_mir, c, at, vp, sq)
                    )
                    black_feats.append(
                        factor_threat_feature_v6(threat_base, BLACK, b_mir, c, at, vp, sq)
                    )
                    m ^= lsb

        for fl in range(4):
            m = pawn_struct[c][fl]
            while m:
                lsb = m & -m
                sq = lsb.bit_length() - 1
                white_feats.append(pawn_struct_feature_v6(threat_base, WHITE, w_mir, c, fl, sq))
                black_feats.append(pawn_struct_feature_v6(threat_base, BLACK, b_mir, c, fl, sq))
                m ^= lsb

    return white_feats, black_feats, stm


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
        self.ft = nn.EmbeddingBag(num_features, l1_size, mode="sum", include_last_offset=True)
        self.ft_bias = nn.Parameter(torch.zeros(l1_size))
        if num_buckets == 1:
            self.out_weight = nn.Parameter(torch.empty(2, self.out_width))
            self.out_bias = nn.Parameter(torch.zeros(()))
        else:
            self.out_weight = nn.Parameter(torch.empty(num_buckets, 2, self.out_width))
            self.out_bias = nn.Parameter(torch.zeros(num_buckets))
        nn.init.normal_(self.ft.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.out_weight, mean=0.0, std=0.05)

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
        self.ft_bias.clamp_(-ft_lim, ft_lim)
        self.out_weight.clamp_(-out_lim, out_lim)

    def forward_padded(self, stm_pad: Tensor, ntm_pad: Tensor) -> Tensor:
        pad_weight = torch.cat(
            (self.ft.weight, self.ft.weight.new_zeros((1, self.l1_size))),
            dim=0,
        )
        acc_stm = torch.nn.functional.embedding_bag(
            stm_pad, pad_weight, mode="sum"
        ) + self.ft_bias
        acc_ntm = torch.nn.functional.embedding_bag(
            ntm_pad, pad_weight, mode="sum"
        ) + self.ft_bias
        act_stm = self._activate(acc_stm)
        act_ntm = self._activate(acc_ntm)
        if self.num_buckets == 1:
            raw = (
                torch.matmul(act_stm, self.out_weight[0])
                + torch.matmul(act_ntm, self.out_weight[1])
                + self.out_bias
            )
        else:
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
        s_t = torch.tensor([sf], dtype=torch.long, device=device)
        n_t = torch.tensor([nf], dtype=torch.long, device=device)
        return float(self.forward_padded(s_t, n_t).item())


def _ste_round_clamp(x: Tensor, scale: float, q_min: float, q_max: float) -> Tensor:
    x_c = torch.clamp(x, q_min / scale, q_max / scale)
    q = torch.clamp(torch.round(x_c * scale), q_min, q_max) / scale
    return x_c + (q - x_c).detach()


class DeepThreatNnue(nn.Module):
    """FNNUE005/FNNUE006 deep NNUE with virtual 768 PS factorizer and L1 -> 16 (15+skip) -> 32 -> 1 head."""

    def __init__(
        self, l1_size: int = 1024, num_buckets: int = OUTPUT_BUCKETS, version: int = 5
    ) -> None:
        super().__init__()
        if l1_size < 64 or l1_size > L1_MAX or l1_size % 64 != 0:
            raise ValueError(
                f"FNNUE005/006 l1_size must be a multiple of 64 in [64, {L1_MAX}], got {l1_size}"
            )
        if num_buckets != OUTPUT_BUCKETS:
            raise ValueError(f"FNNUE005/006 requires num_buckets == {OUTPUT_BUCKETS}, got {num_buckets}")
        if version not in (5, 6):
            raise ValueError(f"DeepThreatNnue version must be 5 or 6, got {version}")
        self.version = version
        self.king_buckets = KING_BUCKETS_V6 if version == 6 else KING_BUCKETS_V5
        self.ps_limit = self.king_buckets * HALF_PS_FEATURES
        self.num_features = NUM_FEATURES_V6 if version == 6 else NUM_FEATURES_V5
        self.l1_size = l1_size
        self.num_buckets = num_buckets
        self.pairwise = True

        self.ft = nn.EmbeddingBag(self.num_features, l1_size, mode="sum", include_last_offset=True)
        self.ft_virtual_ps = nn.EmbeddingBag(
            HALF_PS_FEATURES, l1_size, mode="sum", include_last_offset=True
        )
        self.ft_bias = nn.Parameter(torch.zeros(l1_size))
        self.fc0_weight = nn.Parameter(torch.empty(OUTPUT_BUCKETS, l1_size, L2_SIZE_V5))
        self.fc0_bias = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, L2_SIZE_V5))
        self.fc1_weight = nn.Parameter(torch.empty(OUTPUT_BUCKETS, L3_SIZE_V5, 30))
        self.fc1_bias = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, L3_SIZE_V5))
        self.fc2_weight = nn.Parameter(torch.empty(OUTPUT_BUCKETS, L3_SIZE_V5))
        self.fc2_bias = nn.Parameter(torch.zeros(OUTPUT_BUCKETS))

        nn.init.normal_(self.ft.weight, mean=0.0, std=0.03)
        nn.init.normal_(self.ft_virtual_ps.weight, mean=0.0, std=0.04)
        nn.init.normal_(self.fc0_weight, mean=0.0, std=0.05)
        nn.init.normal_(self.fc1_weight, mean=0.0, std=0.05)
        nn.init.normal_(self.fc2_weight, mean=0.0, std=0.05)

    def _forward_acc(self, acc_stm: Tensor, acc_ntm: Tensor, buckets: Tensor) -> Tensor:
        batch = acc_stm.shape[0]
        row_idx = torch.arange(batch, device=acc_stm.device)
        half = self.l1_size // 2
        s_c = _ste_round_clamp(acc_stm, float(QA), 0.0, float(QA))
        n_c = _ste_round_clamp(acc_ntm, float(QA), 0.0, float(QA))
        raw_ft_out = torch.cat(
            (s_c[..., :half] * s_c[..., half:], n_c[..., :half] * n_c[..., half:]),
            dim=-1,
        )
        ft_out = _ste_round_clamp(raw_ft_out, float(Q_ACT_V5), 0.0, float(Q_ACT_V5))
        fc0_w_q = _ste_round_clamp(self.fc0_weight, float(Q_L_V5), -127.0, 127.0)
        fc0_b_q = _ste_round_clamp(
            self.fc0_bias, float(Q_ACT_V5 * Q_L_V5), -2_147_483_648.0, 2_147_483_647.0
        )
        fc0_mat = fc0_w_q.permute(1, 0, 2).reshape(self.l1_size, self.num_buckets * L2_SIZE_V5)
        acc0 = (
            torch.matmul(ft_out, fc0_mat).view(batch, self.num_buckets, L2_SIZE_V5)[row_idx, buckets]
            + fc0_b_q[buckets]
        )
        skip = acc0[:, 15]
        crelu = _ste_round_clamp(acc0[:, :15], float(Q_ACT_V5), 0.0, float(Q_ACT_V5))
        crelu_sq = _ste_round_clamp(crelu.square(), float(Q_ACT_V5), 0.0, float(Q_ACT_V5))
        h1 = torch.cat((crelu, crelu_sq), dim=-1)
        fc1_w_q = _ste_round_clamp(self.fc1_weight, float(Q_L_V5), -127.0, 127.0)
        fc1_b_q = _ste_round_clamp(
            self.fc1_bias, float(Q_ACT_V5 * Q_L_V5), -2_147_483_648.0, 2_147_483_647.0
        )
        fc1_mat = fc1_w_q.permute(2, 0, 1).reshape(30, self.num_buckets * L3_SIZE_V5)
        acc1 = (
            torch.matmul(h1, fc1_mat).view(batch, self.num_buckets, L3_SIZE_V5)[row_idx, buckets]
            + fc1_b_q[buckets]
        )
        h2 = _ste_round_clamp(acc1, float(Q_ACT_V5), 0.0, float(Q_ACT_V5))
        fc2_w_q = _ste_round_clamp(self.fc2_weight, float(Q_L_V5), -127.0, 127.0)
        fc2_b_q = _ste_round_clamp(
            self.fc2_bias, float(Q_ACT_V5 * Q_L_V5), -2_147_483_648.0, 2_147_483_647.0
        )
        fc2 = torch.matmul(h2, fc2_w_q.transpose(0, 1))[row_idx, buckets] + fc2_b_q[buckets]
        return (fc2 + skip) * float(EVAL_SCALE)

    def forward(
        self,
        stm_indices: Tensor,
        stm_offsets: Tensor,
        ntm_indices: Tensor,
        ntm_offsets: Tensor,
        buckets: Tensor | None = None,
    ) -> Tensor:
        pad_vps = torch.cat(
            (self.ft_virtual_ps.weight, self.ft_virtual_ps.weight.new_zeros((1, self.l1_size))),
            dim=0,
        )
        v_stm = torch.where(stm_indices < self.ps_limit, stm_indices % HALF_PS_FEATURES, HALF_PS_FEATURES)
        v_ntm = torch.where(ntm_indices < self.ps_limit, ntm_indices % HALF_PS_FEATURES, HALF_PS_FEATURES)
        acc_stm = (
            self.ft(stm_indices, stm_offsets)
            + torch.nn.functional.embedding_bag(
                v_stm, pad_vps, stm_offsets, mode="sum", include_last_offset=True
            )
            + self.ft_bias
        )
        acc_ntm = (
            self.ft(ntm_indices, ntm_offsets)
            + torch.nn.functional.embedding_bag(
                v_ntm, pad_vps, ntm_offsets, mode="sum", include_last_offset=True
            )
            + self.ft_bias
        )
        if buckets is None:
            n = acc_stm.shape[0]
            counts = torch.empty(n, dtype=torch.long, device=stm_indices.device)
            for i in range(n):
                seg = stm_indices[int(stm_offsets[i]) : int(stm_offsets[i + 1])]
                counts[i] = (seg < self.ps_limit).sum()
            buckets = torch.clamp((counts - 2) // 4, 0, self.num_buckets - 1)
        return self._forward_acc(acc_stm, acc_ntm, buckets)

    @torch.no_grad()
    def clamp_quant_ranges(self) -> None:
        ft_lim = 32767.0 / float(QA)
        half_ft_lim = 0.5 * (32767.0 / float(QA))
        dense_lim = 127.0 / float(Q_L_V5)
        self.ft.weight.clamp_(-half_ft_lim, half_ft_lim)
        self.ft_virtual_ps.weight.clamp_(-half_ft_lim, half_ft_lim)
        self.ft_bias.clamp_(-ft_lim, ft_lim)
        self.fc0_weight.clamp_(-dense_lim, dense_lim)
        self.fc1_weight.clamp_(-dense_lim, dense_lim)
        self.fc2_weight.clamp_(-dense_lim, dense_lim)

    def forward_padded(self, stm_pad: Tensor, ntm_pad: Tensor) -> Tensor:
        pad_ft = torch.cat(
            (self.ft.weight, self.ft.weight.new_zeros((1, self.l1_size))),
            dim=0,
        )
        pad_vps = torch.cat(
            (self.ft_virtual_ps.weight, self.ft_virtual_ps.weight.new_zeros((1, self.l1_size))),
            dim=0,
        )
        v_stm = torch.where(stm_pad < self.ps_limit, stm_pad % HALF_PS_FEATURES, HALF_PS_FEATURES)
        v_ntm = torch.where(ntm_pad < self.ps_limit, ntm_pad % HALF_PS_FEATURES, HALF_PS_FEATURES)
        acc_stm = (
            torch.nn.functional.embedding_bag(stm_pad, pad_ft, mode="sum")
            + torch.nn.functional.embedding_bag(v_stm, pad_vps, mode="sum")
            + self.ft_bias
        )
        acc_ntm = (
            torch.nn.functional.embedding_bag(ntm_pad, pad_ft, mode="sum")
            + torch.nn.functional.embedding_bag(v_ntm, pad_vps, mode="sum")
            + self.ft_bias
        )
        piece_counts = (stm_pad < self.ps_limit).sum(dim=1)
        buckets = torch.clamp((piece_counts - 2) // 4, 0, self.num_buckets - 1)
        return self._forward_acc(acc_stm, acc_ntm, buckets)

    @torch.no_grad()
    def evaluate_fen_cp(self, fen: str, device: torch.device) -> float:
        wf, bf, stm = extract_fen_features_v5(fen)
        sf, nf = (wf, bf) if stm == WHITE else (bf, wf)
        s_t = torch.tensor([sf], dtype=torch.long, device=device)
        n_t = torch.tensor([nf], dtype=torch.long, device=device)
        return float(self.forward_padded(s_t, n_t).item())


def wdl_sigmoid_mse(
    eval_cp: Tensor,
    wdl_target: Tensor,
    weight: Tensor | None = None,
    scale: float = float(EVAL_SCALE),
    loss_power: float = 2.0,
) -> Tensor:
    pred_wdl = torch.sigmoid(eval_cp / scale)
    diff = pred_wdl - wdl_target
    err = (
        diff.square()
        if abs(loss_power - 2.0) < 1e-6
        else diff.abs().clamp_min(1e-7).pow(loss_power)
    )
    if weight is not None:
        return (err * weight).sum() / torch.clamp(weight.sum(), min=1e-8)
    return err.mean()


def _make_nnue_optimizer(
    net: nn.Module, lr: float, weight_decay: float, device: torch.device
) -> torch.optim.Optimizer:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)


def _compile_forward_padded(
    net: ThreatNnue | DeepThreatNnue, config: NnueTrainConfig, device: torch.device
):
    if config.compile_model and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            return torch.compile(net.forward_padded, dynamic=True)
        except RuntimeError:
            pass
    return net.forward_padded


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
    """Coalesce virtual 768 PS factorizer and serialize DeepThreatNnue to FNNUE005 bytes."""
    l1 = model.l1_size
    if l1 < 64 or l1 > L1_MAX or l1 % 64 != 0:
        raise ValueError(f"unsupported FNNUE005 l1_size={l1}")
    if model.num_buckets != OUTPUT_BUCKETS:
        raise ValueError(f"FNNUE005 requires num_buckets == {OUTPUT_BUCKETS}, got {model.num_buckets}")

    with torch.no_grad():
        ft_biases_f = model.ft_bias.detach().cpu().to(torch.float64).numpy()
        ft_raw_f = model.ft.weight.detach().cpu().to(torch.float64).numpy()
        vps_f = model.ft_virtual_ps.weight.detach().cpu().to(torch.float64).numpy()
        fc0_w_f = model.fc0_weight.detach().cpu().to(torch.float64).numpy()
        fc0_b_f = model.fc0_bias.detach().cpu().to(torch.float64).numpy()
        fc1_w_f = model.fc1_weight.detach().cpu().to(torch.float64).numpy()
        fc1_b_f = model.fc1_bias.detach().cpu().to(torch.float64).numpy()
        fc2_w_f = model.fc2_weight.detach().cpu().to(torch.float64).numpy()
        fc2_b_f = model.fc2_bias.detach().cpu().to(torch.float64).numpy()

    kb = model.king_buckets
    nf = model.num_features
    magic = MAGIC_V6 if getattr(model, "version", 5) == 6 else MAGIC_V5
    ps_limit = kb * HALF_PS_FEATURES
    eff_ft = ft_raw_f.copy()
    eff_ft[:ps_limit] = (
        eff_ft[:ps_limit].reshape(kb, HALF_PS_FEATURES, l1) + vps_f[None, :, :]
    ).reshape(ps_limit, l1)

    ft_biases_i16 = np.clip(np.rint(ft_biases_f * QA), -32767, 32767).astype("<i2")
    ft_weights_i16 = np.clip(np.rint(eff_ft * QA), -32767, 32767).astype("<i2")

    # Reshape fc0 weights from [8, L1, 16] into NNZ-SIMD order [8, L1 // 4, 16, 4].
    fc0_w_chunk = fc0_w_f.reshape(OUTPUT_BUCKETS, l1 // 4, 4, L2_SIZE_V5).transpose(0, 1, 3, 2)
    fc0_w_i8 = np.clip(np.rint(fc0_w_chunk * Q_L_V5), -127, 127).astype("<i1")
    fc0_b_i32 = np.clip(
        np.rint(fc0_b_f * Q_ACT_V5 * Q_L_V5), -2_147_483_648, 2_147_483_647
    ).astype("<i4")

    fc1_padded = np.zeros((OUTPUT_BUCKETS, L3_SIZE_V5, 32), dtype=np.float64)
    fc1_padded[:, :, :30] = fc1_w_f
    fc1_w_i8 = np.clip(np.rint(fc1_padded * Q_L_V5), -127, 127).astype("<i1")
    fc1_b_i32 = np.clip(
        np.rint(fc1_b_f * Q_ACT_V5 * Q_L_V5), -2_147_483_648, 2_147_483_647
    ).astype("<i4")

    fc2_w_i8 = np.clip(np.rint(fc2_w_f * Q_L_V5), -127, 127).astype("<i1")
    fc2_b_i32 = np.clip(
        np.rint(fc2_b_f * Q_ACT_V5 * Q_L_V5), -2_147_483_648, 2_147_483_647
    ).astype("<i4")

    header = struct.pack(
        "<8sIIHHHH", magic, nf, l1, QA, Q_L_V5, EVAL_SCALE, OUTPUT_BUCKETS
    )
    parts: list[bytes] = [
        header,
        ft_biases_i16.tobytes(order="C"),
        ft_weights_i16.tobytes(order="C"),
    ]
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
    per_bucket = l1 * L2_SIZE_V5 + L2_SIZE_V5 * 4 + L3_SIZE_V5 * 32 + L3_SIZE_V5 * 4 + L3_SIZE_V5 + 4
    expected_len = HEADER_LEN + l1 * 2 + nf * l1 * 2 + OUTPUT_BUCKETS * per_bucket + 4
    crc = zlib.crc32(body) & 0xFFFF_FFFF
    blob = body + struct.pack("<I", crc)
    if len(blob) != expected_len:
        raise ValueError(f"internal FNNUE005/006 packing size mismatch: {len(blob)} != {expected_len}")
    return blob


def upgrade_v5_state_to_v6(state_dict: dict[str, Tensor], l1_size: int) -> dict[str, Tensor]:
    """Lossless 0.000 cp V5 (12hm) -> V6 (16hm + zero-init factorized threats & pawn struct) upgrade."""
    out = {k: v.clone() for k, v in state_dict.items()}
    ft_v5 = state_dict["ft.weight"]
    if ft_v5.shape != (NUM_FEATURES_V5, l1_size):
        raise ValueError(f"expected V5 ft.weight {(NUM_FEATURES_V5, l1_size)}, got {tuple(ft_v5.shape)}")
    ft_v6 = torch.zeros((NUM_FEATURES_V6, l1_size), dtype=ft_v5.dtype)
    for new_kb, old_kb in enumerate(V6_TO_V5_KING_BUCKET):
        s0 = old_kb * HALF_PS_FEATURES
        d0 = new_kb * HALF_PS_FEATURES
        ft_v6[d0 : d0 + HALF_PS_FEATURES] = ft_v5[s0 : s0 + HALF_PS_FEATURES]
    v5_t = KING_BUCKETS_V5 * HALF_PS_FEATURES
    v6_t = KING_BUCKETS_V6 * HALF_PS_FEATURES
    ft_v6[v6_t : v6_t + THREAT_FEATURES_V5] = ft_v5[v5_t : v5_t + THREAT_FEATURES_V5]
    out["ft.weight"] = ft_v6
    return out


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
        ft_weights_f = model.ft.weight.detach().cpu().to(torch.float64).numpy()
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


_KB_V6_LUT = np.array([king_bucket_and_mirror_v6_osq(s)[0] for s in range(64)], dtype=np.int16)
_MIR_V6_LUT = np.array(
    [7 if king_bucket_and_mirror_v6_osq(s)[1] else 0 for s in range(64)], dtype=np.int16
)


def _np_nort_fill(b: np.ndarray) -> np.ndarray:
    b = b | (b << np.uint64(8))
    b = b | (b << np.uint64(16))
    b = b | (b << np.uint64(32))
    return b


def _np_sout_fill(b: np.ndarray) -> np.ndarray:
    b = b | (b >> np.uint64(8))
    b = b | (b >> np.uint64(16))
    b = b | (b >> np.uint64(32))
    return b


def _np_adj_files(b: np.ndarray) -> np.ndarray:
    return ((b & _NP_NOT_A) >> np.uint64(1)) | ((b & _NP_NOT_H) << np.uint64(1))


def _reconstruct_v6_from_padded(pad_mat: np.ndarray, is_native_v5: bool = False) -> np.ndarray:
    """Vectorized V1/V5->V6 reconstruction via NumPy uint64 Kogge-Stone + pawn-structure fills."""
    n, cols = pad_mat.shape
    if n == 0:
        return np.empty((0, 1), dtype=np.int16)

    raw_vals = pad_mat.astype(np.int32)
    if is_native_v5:
        v5_ps_limit = KING_BUCKETS_V5 * HALF_PS_FEATURES
        ps_mask = (raw_vals >= 0) & (raw_vals < v5_ps_limit)
        vals = np.where(ps_mask, raw_vals % HALF_PS_FEATURES, NUM_FEATURES)
    else:
        vals = raw_vals
        ps_mask = (vals >= 0) & (vals < HALF_PS_FEATURES)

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
    kb_arr = _KB_V6_LUT[king_osq].astype(np.int32)
    mir_xor = np.zeros(n, dtype=np.int32) if is_native_v5 else _MIR_V6_LUT[king_osq].astype(np.int32)

    ps_counts = ps_mask.sum(axis=1)
    max_ps = max(1, int(ps_counts.max()))
    ps_col = np.cumsum(ps_mask, axis=1) - 1
    r_sel, c_sel = np.nonzero(ps_mask)
    v_sel = vals[r_sel, c_sel]
    ps_vals = kb_arr[r_sel] * HALF_PS_FEATURES + (v_sel & ~63) + ((v_sel & 63) ^ mir_xor[r_sel])
    ps_mat = np.full((n, max_ps), NUM_FEATURES_V6, dtype=np.int16)
    ps_mat[r_sel, ps_col[r_sel, c_sel]] = ps_vals.astype(np.int16)

    occ = bb[:, 0]
    for pt in range(1, 12):
        occ = occ | bb[:, pt]
    empty = ~occ
    empty_2 = np.broadcast_to(empty[None, :], (2, n))

    b_bb = np.stack((bb[:, BISHOP], bb[:, 6 + BISHOP]), axis=0)
    r_bb = np.stack((bb[:, ROOK], bb[:, 6 + ROOK]), axis=0)
    q_bb = np.stack((bb[:, QUEEN], bb[:, 6 + QUEEN]), axis=0)
    b_atk = (
        _kogge_ray(b_bb, empty_2, 9, True, _NP_NOT_A)
        | _kogge_ray(b_bb, empty_2, 7, True, _NP_NOT_H)
        | _kogge_ray(b_bb, empty_2, 7, False, _NP_NOT_A)
        | _kogge_ray(b_bb, empty_2, 9, False, _NP_NOT_H)
    )
    r_atk = (
        _kogge_ray(r_bb, empty_2, 8, True, None)
        | _kogge_ray(r_bb, empty_2, 8, False, None)
        | _kogge_ray(r_bb, empty_2, 1, True, _NP_NOT_A)
        | _kogge_ray(r_bb, empty_2, 1, False, _NP_NOT_H)
    )
    q_atk = (
        _kogge_ray(q_bb, empty_2, 9, True, _NP_NOT_A)
        | _kogge_ray(q_bb, empty_2, 7, True, _NP_NOT_H)
        | _kogge_ray(q_bb, empty_2, 7, False, _NP_NOT_A)
        | _kogge_ray(q_bb, empty_2, 9, False, _NP_NOT_H)
        | _kogge_ray(q_bb, empty_2, 8, True, None)
        | _kogge_ray(q_bb, empty_2, 8, False, None)
        | _kogge_ray(q_bb, empty_2, 1, True, _NP_NOT_A)
        | _kogge_ray(q_bb, empty_2, 1, False, _NP_NOT_H)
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
    atk_0 = pawn_atk_0 | kn_atk[0] | kg_atk[0] | b_atk[0] | r_atk[0] | q_atk[0]
    atk_1 = pawn_atk_1 | kn_atk[1] | kg_atk[1] | b_atk[1] | r_atk[1] | q_atk[1]

    threat_base = KING_BUCKETS_V6 * HALF_PS_FEATURES
    t_mat = np.full((n, 224), NUM_FEATURES_V6, dtype=np.int16)
    t_col = np.zeros(n, dtype=np.int32)
    rel_all = (
        bb[:, 0] | bb[:, 1] | bb[:, 2] | bb[:, 3] | bb[:, 4] | bb[:, 5],
        bb[:, 6] | bb[:, 7] | bb[:, 8] | bb[:, 9] | bb[:, 10] | bb[:, 11],
    )
    rel_no_king = (
        bb[:, 0] | bb[:, 1] | bb[:, 2] | bb[:, 3] | bb[:, 4],
        bb[:, 6] | bb[:, 7] | bb[:, 8] | bb[:, 9] | bb[:, 10],
    )

    # 1. Base V5 threats (3,072 features)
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

    # 2. Factorized N/B/R/Q attacker x victim(P/N/B/R/Q) threats (2,560 features)
    np_atks = (
        (kn_atk[0], b_atk[0], r_atk[0], q_atk[0]),
        (kn_atk[1], b_atk[1], r_atk[1], q_atk[1]),
    )
    fac_base = threat_base + THREAT_FEATURES_V5
    for rel in (0, 1):
        opp_i = 1 - rel
        for at in range(4):
            hit = rel_no_king[rel] & np_atks[opp_i][at]
            while True:
                idx = np.flatnonzero(hit)
                if idx.size == 0:
                    break
                h = hit[idx]
                lsb = h & (~h + one)
                with np.errstate(over="ignore"):
                    osq = _DEBRUIJN_TABLE[((lsb * _DEBRUIJN_MUL) >> np.uint64(58)).astype(np.int64)]
                v_piece = np.zeros(idx.size, dtype=np.int32)
                for p in range(1, 5):
                    v_piece = np.where((bb[idx, rel * 6 + p] & lsb) != 0, p, v_piece)
                osq_mir = osq ^ mir_xor[idx]
                feat = fac_base + (((rel * 4 + at) * 5 + v_piece) * 64) + osq_mir
                col = t_col[idx]
                t_mat[idx, col] = feat.astype(np.int16)
                t_col[idx] = col + 1
                hit[idx] = h ^ lsb

    # 3. Pawn-structure features (512 features: passed, isolated, protected, doubled)
    p0 = bb[:, PAWN]
    p1 = bb[:, 6 + PAWN]
    p1_front = _np_sout_fill(p1 >> np.uint64(8))
    p0_front = _np_nort_fill(p0 << np.uint64(8))
    p0_file = _np_nort_fill(p0) | _np_sout_fill(p0)
    p1_file = _np_nort_fill(p1) | _np_sout_fill(p1)
    pstruct = (
        (
            p0 & ~(p1_front | _np_adj_files(p1_front)),
            p0 & ~_np_adj_files(p0_file),
            p0 & pawn_atk_0,
            p0 & (_np_nort_fill(p0 << np.uint64(8)) | _np_sout_fill(p0 >> np.uint64(8))),
        ),
        (
            p1 & ~(p0_front | _np_adj_files(p0_front)),
            p1 & ~_np_adj_files(p1_file),
            p1 & pawn_atk_1,
            p1 & (_np_nort_fill(p1 << np.uint64(8)) | _np_sout_fill(p1 >> np.uint64(8))),
        ),
    )
    ps_base = fac_base + FACTOR_THREAT_FEATURES_V6
    for rel in (0, 1):
        for fl in range(4):
            hit = pstruct[rel][fl].copy()
            while True:
                idx = np.flatnonzero(hit)
                if idx.size == 0:
                    break
                h = hit[idx]
                lsb = h & (~h + one)
                with np.errstate(over="ignore"):
                    osq = _DEBRUIJN_TABLE[((lsb * _DEBRUIJN_MUL) >> np.uint64(58)).astype(np.int64)]
                osq_mir = osq ^ mir_xor[idx]
                feat = ps_base + ((rel * 4 + fl) * 64) + osq_mir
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
        if is_native_v5 and king_buckets not in (KING_BUCKETS_V5, KING_BUCKETS_V6):
            raise ValueError(f"{path} is a native FNNUE005 shard and requires --arch v5 or v6")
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
    if king_buckets == KING_BUCKETS_V6:
        stm_p = _reconstruct_v6_from_padded(stm_p, is_native_v5=is_native_v5)
        ntm_p = _reconstruct_v6_from_padded(ntm_p, is_native_v5=is_native_v5)
    elif king_buckets == KING_BUCKETS_V5:
        if not is_native_v5:
            stm_p = _reconstruct_v5_from_v1_padded(stm_p)
            ntm_p = _reconstruct_v5_from_v1_padded(ntm_p)
    elif king_buckets == KING_BUCKETS:
        stm_p = _remap_padded_v1_to_v3(stm_p)
        ntm_p = _remap_padded_v1_to_v3(ntm_p)
    return stm_p, ntm_p, t_i, wt_i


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
    """Train on >25M multi-shard NNUE datasets by loading one shard at a time into GPU VRAM."""
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    _enable_cuda_tf32(device)
    if model is not None:
        net = model.to(device)
    elif king_buckets in (KING_BUCKETS_V5, KING_BUCKETS_V6):
        ver = 6 if king_buckets == KING_BUCKETS_V6 else 5
        net = DeepThreatNnue(l1_size=l1_size, num_buckets=num_buckets, version=ver).to(device)
    else:
        net = ThreatNnue(
            l1_size=l1_size,
            num_buckets=num_buckets,
            king_buckets=king_buckets,
            pairwise=pairwise,
        ).to(device)
    optimizer = _make_nnue_optimizer(
        net, lr=config.lr, weight_decay=max(config.weight_decay, 2e-4), device=device
    )
    forward_fn = _compile_forward_padded(net, config, device)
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=config.lr * 0.02
    )
    print(
        f"[nnue stream] {len(valid_paths)} shards, total={total_n:,} (train={total_n - n_val:,}, "
        f"val={n_val:,}), steps/ep={steps_per_epoch}, loss_power={config.loss_power:.2f}",
        flush=True,
    )

    best_val_loss = float("inf")
    best_state: dict[str, Tensor] | None = None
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
            sh_bytes = n_sh * sp.shape[1] * 4 + n_sh * 4
            fit_gpu = False
            if device.type == "cuda":
                free_vram, _ = torch.cuda.mem_get_info(device)
                fit_gpu = sh_bytes < int(free_vram * 0.70)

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
                    sb = s_t[sel].long()
                    nb = n_t[sel].long()
                    tb = t_t[sel]
                    wb = w_t[sel] if w_t is not None else None
                else:
                    sb = s_t[sel].to(device, dtype=torch.long, non_blocking=True)
                    nb = n_t[sel].to(device, dtype=torch.long, non_blocking=True)
                    tb = t_t[sel].to(device, non_blocking=True)
                    wb = w_t[sel].to(device, non_blocking=True) if w_t is not None else None
                optimizer.zero_grad(set_to_none=True)
                eval_cp = forward_fn(sb, nb)
                loss = wdl_sigmoid_mse(
                    eval_cp,
                    tb,
                    wb,
                    scale=config.wdl_scale,
                    loss_power=config.loss_power,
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
            net.eval()
            live_state: dict[str, Tensor] | None = None
            if ema_bundle is not None:
                live_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                net.load_state_dict(ema_bundle[0])
                net.clamp_quant_ranges()
            val_sq_t = torch.zeros((), device=device)
            with torch.no_grad():
                for v0 in range(0, n_val, batch_sz):
                    v1 = min(n_val, v0 + batch_sz)
                    v_cp = net.forward_padded(stm_val[v0:v1].long(), ntm_val[v0:v1].long())
                    v_pred = torch.sigmoid(v_cp / config.wdl_scale)
                    val_sq_t.add_((v_pred - targ_val[v0:v1]).square().sum())
            val_mse = float(val_sq_t.item()) / float(n_val)
            if val_mse < best_val_loss:
                best_val_loss = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            q_cp = net.evaluate_fen_cp(
                "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", device
            )
            r_cp = net.evaluate_fen_cp(
                "1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", device
            )
            if live_state is not None:
                net.load_state_dict(live_state)
                del live_state
            print(
                f"[nnue ep {epoch:02d}/{epochs}] train_loss={ep_loss_sum / max(1, ep_batches):.6f} "
                f"val_mse={val_mse:.6f} samples_s={samples_s:,.0f} +Q={q_cp:+.0f}cp +R={r_cp:+.0f}cp",
                flush=True,
            )
        else:
            print(
                f"[nnue ep {epoch:02d}/{epochs}] train_loss={ep_loss_sum / max(1, ep_batches):.6f} "
                f"samples_s={samples_s:,.0f}",
                flush=True,
            )

    if best_state is not None:
        net.load_state_dict(best_state)
    elif ema_bundle is not None:
        net.load_state_dict(ema_bundle[0])
    net.to(device)
    net.clamp_quant_ranges()

    return net, losses


def train_nnue_packed_npz(
    npz_paths: Sequence[Path],
    config: NnueTrainConfig,
    epochs: int = 8,
    model: ThreatNnue | None = None,
    val_frac: float = 0.05,
    num_buckets: int = 1,
    king_buckets: int = 1,
    l1_size: int = L1_SIZE,
    pairwise: bool = False,
) -> tuple[ThreatNnue, list[float]]:
    """Train ThreatNnue from packed CSR .npz shards with optional WDL targets and sample weights."""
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
    if len(valid_paths) > 1 and total_n > 25_000_000:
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

    if king_buckets == KING_BUCKETS_V6:
        pad_val = NUM_FEATURES_V6
    elif king_buckets == KING_BUCKETS_V5:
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
    device = torch.device(config.device)
    _enable_cuda_tf32(device)
    if model is not None:
        net = model.to(device)
    elif king_buckets in (KING_BUCKETS_V5, KING_BUCKETS_V6):
        ver = 6 if king_buckets == KING_BUCKETS_V6 else 5
        net = DeepThreatNnue(l1_size=l1_size, num_buckets=num_buckets, version=ver).to(device)
    else:
        net = ThreatNnue(
            l1_size=l1_size,
            num_buckets=num_buckets,
            king_buckets=king_buckets,
            pairwise=pairwise,
        ).to(device)
    optimizer = _make_nnue_optimizer(
        net, lr=config.lr, weight_decay=max(config.weight_decay, 2e-4), device=device
    )
    forward_fn = _compile_forward_padded(net, config, device)
    ema_bundle = _init_nnue_ema(net, config.ema_decay)
    ema_interval = max(1, int(config.ema_every))
    global_step = 0
    last_ema_step = 0

    batch_sz = min(config.batch_size, n_train)
    steps_per_epoch = max(1, (n_train + batch_sz - 1) // batch_sz)
    total_steps = max(1, epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=config.lr * 0.02
    )

    # Keep full dataset on GPU only when it comfortably fits in free VRAM (< 45% VRAM);
    # otherwise index in-place from host RAM via train_idx/val_idx without duplicating arrays.
    data_bytes = n * max_cols * 4 + n * 4
    resident_gpu = False
    if device.type == "cuda":
        free_vram, _ = torch.cuda.mem_get_info(device)
        resident_gpu = data_bytes < int(free_vram * 0.45)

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

    best_val_loss = float("inf")
    best_state: dict[str, Tensor] | None = None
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
                s_b = stm_train[sel].long()
                n_b = ntm_train[sel].long()
                t_b = targ_train[sel]
                batch_w = wt_train[sel] if wt_train is not None else None
            else:
                row_idx = train_idx_t[sel]
                s_b = stm_all_t[row_idx].to(device, dtype=torch.long, non_blocking=True)
                n_b = ntm_all_t[row_idx].to(device, dtype=torch.long, non_blocking=True)
                t_b = targ_all_t[row_idx].to(device, non_blocking=True)
                batch_w = wt_all_t[row_idx].to(device, non_blocking=True) if wt_all_t is not None else None
            optimizer.zero_grad(set_to_none=True)
            eval_cp = forward_fn(s_b, n_b)
            loss = wdl_sigmoid_mse(
                eval_cp,
                t_b,
                batch_w,
                scale=config.wdl_scale,
                loss_power=config.loss_power,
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
            net.eval()
            live_state: dict[str, Tensor] | None = None
            if ema_bundle is not None:
                live_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                net.load_state_dict(ema_bundle[0])
                net.clamp_quant_ranges()
            val_sq_t = torch.zeros((), device=device)
            with torch.no_grad():
                for v0 in range(0, n_val, batch_sz):
                    v1 = min(n_val, v0 + batch_sz)
                    if resident_gpu:
                        vs = stm_val[v0:v1].long()
                        vn = ntm_val[v0:v1].long()
                        vt = targ_val[v0:v1]
                    else:
                        vrow = val_idx_t[v0:v1]
                        vs = stm_all_t[vrow].to(device, dtype=torch.long, non_blocking=True)
                        vn = ntm_all_t[vrow].to(device, dtype=torch.long, non_blocking=True)
                        vt = targ_all_t[vrow].to(device, non_blocking=True)
                    v_cp = net.forward_padded(vs, vn)
                    v_pred = torch.sigmoid(v_cp / config.wdl_scale)
                    val_sq_t.add_((v_pred - vt).square().sum())
            val_mse = float(val_sq_t.item()) / float(n_val)
            if val_mse < best_val_loss:
                best_val_loss = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if epoch == 1 or epoch == epochs or epoch % 5 == 0:
                ep_mean = float((ep_loss_t / float(max(1, ep_batches))).item())
                q_cp = net.evaluate_fen_cp(
                    "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", device
                )
                r_cp = net.evaluate_fen_cp(
                    "1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", device
                )
                print(
                    f"[nnue ep {epoch:02d}/{epochs}] train_loss={ep_mean:.6f} "
                    f"val_mse={val_mse:.6f} samples_s={samples_s:,.0f} +Q={q_cp:+.0f}cp +R={r_cp:+.0f}cp",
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

    if best_state is not None:
        net.load_state_dict(best_state)
    elif ema_bundle is not None:
        net.load_state_dict(ema_bundle[0])
    net.to(device)
    net.clamp_quant_ranges()

    return net, losses


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train Finn Threat-Input SCReLU / Pairwise-SCReLU NNUE and export FNNUE001-005."
    )
    parser.add_argument("shards", nargs="+", type=Path, help="Input JSONL or .npz shard paths")
    parser.add_argument("--out", type=Path, required=True, help="Output .fnnue file path")
    parser.add_argument("--save-ckpt", type=Path, default=None, help="Optional .pt checkpoint output path")
    parser.add_argument("--init-ckpt", type=Path, default=None, help="Optional .pt checkpoint to warm-start from")
    parser.add_argument("--arch", type=str, choices=("v4", "v5", "v6"), default="v4")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--loss-power", type=float, default=2.0)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA forward_padded")
    parser.add_argument("--l1-size", type=int, default=None)
    parser.add_argument("--pairwise", action="store_true", help="Enable FNNUE004 Pairwise SCReLU")
    parser.add_argument("--buckets", type=int, choices=(1, OUTPUT_BUCKETS), default=1)
    parser.add_argument("--king-buckets", type=int, choices=(1, KING_BUCKETS), default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    cfg = NnueTrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        loss_power=args.loss_power,
        compile_model=args.compile,
        seed=args.seed,
        device=args.device,
    )
    if args.arch in ("v5", "v6"):
        l1_size = args.l1_size if args.l1_size is not None else 1024
        king_buckets = KING_BUCKETS_V6 if args.arch == "v6" else KING_BUCKETS_V5
        num_buckets = OUTPUT_BUCKETS
        pairwise = True
    else:
        l1_size = args.l1_size if args.l1_size is not None else L1_SIZE
        king_buckets = KING_BUCKETS if args.pairwise else args.king_buckets
        num_buckets = OUTPUT_BUCKETS if (args.pairwise or king_buckets == KING_BUCKETS) else args.buckets
        pairwise = args.pairwise

    warm_model: DeepThreatNnue | None = None
    if args.init_ckpt is not None:
        if args.arch not in ("v5", "v6"):
            raise ValueError("--init-ckpt currently requires --arch v5 or v6")
        ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        ckpt_l1 = int(ckpt["l1_size"])
        ckpt_buckets = int(ckpt["num_buckets"])
        if ckpt_l1 != l1_size or ckpt_buckets != num_buckets:
            raise ValueError(
                f"--init-ckpt shape mismatch: got l1={ckpt_l1}, buckets={ckpt_buckets}, expected l1={l1_size}, buckets={num_buckets}"
            )
        ver = 6 if args.arch == "v6" else 5
        warm_model = DeepThreatNnue(l1_size=ckpt_l1, num_buckets=ckpt_buckets, version=ver)
        state = ckpt["model"]
        if ver == 6 and state["ft.weight"].shape[0] == NUM_FEATURES_V5:
            state = upgrade_v5_state_to_v6(state, ckpt_l1)
            print(f"[nnue] lossless V5->V6 warm-start applied from {args.init_ckpt}", flush=True)
        warm_model.load_state_dict(state, strict=True)
        warm_model.clamp_quant_ranges()

    if all(p.suffix == ".npz" for p in args.shards):
        model, losses = train_nnue_packed_npz(
            args.shards,
            cfg,
            epochs=args.epochs,
            model=warm_model,
            num_buckets=num_buckets,
            king_buckets=king_buckets,
            l1_size=l1_size,
            pairwise=pairwise,
        )
        sample_label = (
            f"{len(args.shards)} packed npz shard(s) x {args.epochs} epochs "
            f"(arch={args.arch}, l1={l1_size}, pairwise={pairwise}, king_buckets={king_buckets}, buckets={num_buckets})"
        )
    else:
        samples = load_jsonl_samples(
            args.shards, max_samples=args.max_samples, king_buckets=king_buckets
        )
        init_model: ThreatNnue | DeepThreatNnue = (
            warm_model
            if warm_model is not None
            else (
                DeepThreatNnue(
                    l1_size=l1_size,
                    num_buckets=num_buckets,
                    version=6 if args.arch == "v6" else 5,
                )
                if args.arch in ("v5", "v6")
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
            f"(arch={args.arch}, l1={l1_size}, pairwise={pairwise}, king_buckets={king_buckets}, buckets={num_buckets})"
        )

    if args.save_ckpt is not None:
        args.save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp_ckpt = args.save_ckpt.with_suffix(".pt.tmp")
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "arch": args.arch,
                "l1_size": l1_size,
                "king_buckets": king_buckets,
                "num_buckets": num_buckets,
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

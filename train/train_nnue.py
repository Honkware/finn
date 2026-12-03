#!/usr/bin/env python3
"""PyTorch trainer and FNNUE001 binary exporter for Finn's Threat-Input NNUE."""

from __future__ import annotations

import argparse
import json
import math
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

# Exact layout and quantization constants matching crates/finn-ab/src/nnue.rs.
L1_SIZE = 512
L1_MAX = 1536
HALF_PS_FEATURES = 2 * 6 * 64
KING_BUCKETS = 8
THREAT_SQ_BUCKETS = 8
THREAT_FEATURES = 2 * 6 * THREAT_SQ_BUCKETS * 2
NUM_FEATURES = HALF_PS_FEATURES + THREAT_FEATURES
NUM_FEATURES_V3 = KING_BUCKETS * HALF_PS_FEATURES + THREAT_FEATURES

QA = 255
QB = 64
EVAL_SCALE = 400
OUTPUT_BUCKETS = 8

MAGIC = b"FNNUE001"
MAGIC_V2 = b"FNNUE002"
MAGIC_V3 = b"FNNUE003"
MAGIC_V4 = b"FNNUE004"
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


def extract_fen_features(fen: str) -> tuple[list[int], list[int], int]:
    """Parse a FEN string into (white_features, black_features, stm) matching finn-ab."""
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
    for c in (WHITE, BLACK):
        ours = color_bb[c]
        pawns = ours & piece_bb[PAWN]
        if c == WHITE:
            atk = (((pawns & (~_FILE_A & _MASK_64)) << 7) | ((pawns & (~_FILE_H & _MASK_64)) << 9)) & _MASK_64
        else:
            atk = (((pawns & (~_FILE_H & _MASK_64)) >> 7) | ((pawns & (~_FILE_A & _MASK_64)) >> 9)) & _MASK_64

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


def wdl_sigmoid_mse(
    eval_cp: Tensor,
    wdl_target: Tensor,
    weight: Tensor | None = None,
    scale: float = float(EVAL_SCALE),
) -> Tensor:
    pred_wdl = torch.sigmoid(eval_cp / scale)
    sq_err = (pred_wdl - wdl_target).square()
    if weight is not None:
        return (sq_err * weight).sum() / torch.clamp(weight.sum(), min=1e-8)
    return sq_err.mean()


def sample_from_fen(
    fen: str, wdl_target: float, weight: float = 1.0, king_buckets: int = 1
) -> NnueSample:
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
    model: ThreatNnue | None = None,
) -> tuple[ThreatNnue, list[float]]:
    """Train ThreatNnue with AdamW on WDL sigmoid MSE loss and return per-step losses."""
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


def pack_fnnue_bytes(model: ThreatNnue) -> bytes:
    """Serialize ThreatNnue to FNNUE001, FNNUE002, FNNUE003, or FNNUE004 (pairwise variable L1)."""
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


def export_fnnue(model: ThreatNnue, path: Path | str) -> Path:
    """Quantize and write ThreatNnue weights to a validated .fnnue file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pack_fnnue_bytes(model))
    return out_path


_KB_LUT = np.array([king_bucket_and_mirror_osq(s)[0] for s in range(64)], dtype=np.int16)
_MIR_LUT = np.array([7 if king_bucket_and_mirror_osq(s)[1] else 0 for s in range(64)], dtype=np.int16)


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
) -> int:
    """Convert JSONL NNUE samples (including Phase 4 disagreement logs) into a packed V1 CSR .npz shard."""
    samples = load_jsonl_samples(jsonl_paths, max_samples=max_samples, king_buckets=1)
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

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        w_indices=np.asarray(w_idx_list, dtype=np.int16),
        w_offsets=w_offsets,
        b_indices=np.asarray(b_idx_list, dtype=np.int16),
        b_offsets=b_offsets,
        stm=stms,
        cp=cps,
        wdl=wdls,
        weight=weights,
    )
    return len(samples)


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

    stm_p, ntm_p = _build_padded_feature_matrix(
        w_idx, w_off, b_idx, b_off, stms_i, pad_idx=NUM_FEATURES
    )
    del w_idx, b_idx, w_off, b_off, stms_i
    if king_buckets == KING_BUCKETS:
        stm_p = _remap_padded_v1_to_v3(stm_p)
        ntm_p = _remap_padded_v1_to_v3(ntm_p)
    return stm_p, ntm_p, t_i, wt_i


def _train_nnue_streaming_shards(
    valid_paths: Sequence[tuple[Path, int]],
    config: NnueTrainConfig,
    epochs: int,
    model: ThreatNnue | None,
    val_frac: float,
    num_buckets: int,
    king_buckets: int,
    l1_size: int,
    pairwise: bool,
) -> tuple[ThreatNnue, list[float]]:
    """Train on >25M multi-shard NNUE datasets by loading one shard at a time into GPU VRAM."""
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    net = (
        model.to(device)
        if model is not None
        else ThreatNnue(
            l1_size=l1_size,
            num_buckets=num_buckets,
            king_buckets=king_buckets,
            pairwise=pairwise,
        ).to(device)
    )
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=config.lr, weight_decay=max(config.weight_decay, 2e-4)
    )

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
        f"val={n_val:,}), steps/ep={steps_per_epoch}",
        flush=True,
    )

    best_val_loss = float("inf")
    best_state: dict[str, Tensor] | None = None
    losses: list[float] = []
    gen = torch.Generator(device=device).manual_seed(config.seed)

    for epoch in range(1, epochs + 1):
        net.train()
        ep_loss_sum = 0.0
        ep_batches = 0
        shard_order = rng.permutation(len(valid_paths))
        for si in shard_order:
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
            for start in range(0, n_sh, batch_sz):
                sel = order[start : min(n_sh, start + batch_sz)]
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
                eval_cp = net.forward_padded(sb, nb)
                loss = wdl_sigmoid_mse(eval_cp, tb, wb, scale=config.wdl_scale)
                loss.backward()
                optimizer.step()
                scheduler.step()
                net.clamp_quant_ranges()
                val = float(loss.detach().cpu().item())
                losses.append(val)
                ep_loss_sum += val
                ep_batches += 1

            del s_t, n_t, t_t, w_t
            if not fit_gpu:
                del sp, np_arr, tp, wp
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if n_val > 0 and stm_val is not None and ntm_val is not None and targ_val is not None:
            net.eval()
            val_sq = 0.0
            with torch.no_grad():
                for v0 in range(0, n_val, batch_sz):
                    v1 = min(n_val, v0 + batch_sz)
                    v_cp = net.forward_padded(stm_val[v0:v1].long(), ntm_val[v0:v1].long())
                    v_pred = torch.sigmoid(v_cp / config.wdl_scale)
                    val_sq += float((v_pred - targ_val[v0:v1]).square().sum().cpu().item())
            val_mse = val_sq / float(n_val)
            if val_mse < best_val_loss:
                best_val_loss = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            q_cp = net.evaluate_fen_cp(
                "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", device
            )
            r_cp = net.evaluate_fen_cp(
                "1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", device
            )
            print(
                f"[nnue ep {epoch:02d}/{epochs}] train_mse={ep_loss_sum / max(1, ep_batches):.6f} "
                f"val_mse={val_mse:.6f} +Q={q_cp:+.0f}cp +R={r_cp:+.0f}cp",
                flush=True,
            )

    if best_state is not None:
        net.load_state_dict(best_state)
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

    pad_val = NUM_FEATURES_V3 if king_buckets == KING_BUCKETS else NUM_FEATURES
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
    net = (
        model.to(device)
        if model is not None
        else ThreatNnue(
            l1_size=l1_size,
            num_buckets=num_buckets,
            king_buckets=king_buckets,
            pairwise=pairwise,
        ).to(device)
    )
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=config.lr, weight_decay=max(config.weight_decay, 2e-4)
    )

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
        order = torch.randperm(n_train, generator=gen, device=device if resident_gpu else "cpu")
        ep_loss_sum = 0.0
        ep_batches = 0
        for start in range(0, n_train, batch_sz):
            sel = order[start : min(n_train, start + batch_sz)]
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
            eval_cp = net.forward_padded(s_b, n_b)
            loss = wdl_sigmoid_mse(eval_cp, t_b, batch_w, scale=config.wdl_scale)
            loss.backward()
            optimizer.step()
            scheduler.step()
            net.clamp_quant_ranges()
            val = float(loss.detach().cpu().item())
            losses.append(val)
            ep_loss_sum += val
            ep_batches += 1

        if n_val > 0:
            net.eval()
            val_sq = 0.0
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
                    val_sq += float((v_pred - vt).square().sum().cpu().item())
            val_mse = val_sq / float(n_val)
            if val_mse < best_val_loss:
                best_val_loss = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if epoch == 1 or epoch == epochs or epoch % 5 == 0:
                q_cp = net.evaluate_fen_cp(
                    "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", device
                )
                r_cp = net.evaluate_fen_cp(
                    "1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", device
                )
                print(
                    f"[nnue ep {epoch:02d}/{epochs}] train_mse={ep_loss_sum / max(1, ep_batches):.6f} "
                    f"val_mse={val_mse:.6f} +Q={q_cp:+.0f}cp +R={r_cp:+.0f}cp",
                    flush=True,
                )

    if best_state is not None:
        net.load_state_dict(best_state)
        net.to(device)
        net.clamp_quant_ranges()

    return net, losses


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train Finn Threat-Input SCReLU / Pairwise-SCReLU NNUE and export FNNUE001-004."
    )
    parser.add_argument("shards", nargs="+", type=Path, help="Input JSONL or .npz shard paths")
    parser.add_argument("--out", type=Path, required=True, help="Output .fnnue file path")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--l1-size", type=int, default=L1_SIZE)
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
        seed=args.seed,
        device=args.device,
    )
    king_buckets = KING_BUCKETS if args.pairwise else args.king_buckets
    num_buckets = OUTPUT_BUCKETS if (args.pairwise or king_buckets == KING_BUCKETS) else args.buckets
    if all(p.suffix == ".npz" for p in args.shards):
        model, losses = train_nnue_packed_npz(
            args.shards,
            cfg,
            epochs=args.epochs,
            num_buckets=num_buckets,
            king_buckets=king_buckets,
            l1_size=args.l1_size,
            pairwise=args.pairwise,
        )
        sample_label = (
            f"{len(args.shards)} packed npz shard(s) x {args.epochs} epochs "
            f"(l1={args.l1_size}, pairwise={args.pairwise}, king_buckets={king_buckets}, buckets={num_buckets})"
        )
    else:
        samples = load_jsonl_samples(
            args.shards, max_samples=args.max_samples, king_buckets=king_buckets
        )
        model, losses = train_nnue(
            samples,
            cfg,
            model=ThreatNnue(
                l1_size=args.l1_size,
                num_buckets=num_buckets,
                king_buckets=king_buckets,
                pairwise=args.pairwise,
            ),
        )
        sample_label = (
            f"{len(samples)} JSONL samples x {cfg.steps} steps "
            f"(l1={args.l1_size}, pairwise={args.pairwise}, king_buckets={king_buckets}, buckets={num_buckets})"
        )

    out_path = export_fnnue(model, args.out)
    print(
        f"trained {sample_label} "
        f"(loss {losses[0]:.6f} -> {losses[-1]:.6f}); exported {out_path} ({out_path.stat().st_size} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""PyTorch trainer and FNNUE001 binary exporter for Finn's Threat-Input NNUE."""

from __future__ import annotations

import argparse
import json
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
HALF_PS_FEATURES = 2 * 6 * 64
THREAT_SQ_BUCKETS = 8
THREAT_FEATURES = 2 * 6 * THREAT_SQ_BUCKETS * 2
NUM_FEATURES = HALF_PS_FEATURES + THREAT_FEATURES

QA = 255
QB = 64
EVAL_SCALE = 400

MAGIC = b"FNNUE001"
HEADER_LEN = 24
PAYLOAD_LEN = L1_SIZE * 2 + NUM_FEATURES * L1_SIZE * 2 + 2 * L1_SIZE + 4
FILE_LEN = HEADER_LEN + PAYLOAD_LEN + 4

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
    """Sparse Threat-Input SCReLU NNUE mirroring crates/finn-ab/src/nnue.rs."""

    def __init__(self, num_features: int = NUM_FEATURES, l1_size: int = L1_SIZE) -> None:
        super().__init__()
        self.num_features = num_features
        self.l1_size = l1_size
        self.ft = nn.EmbeddingBag(num_features, l1_size, mode="sum", include_last_offset=True)
        self.ft_bias = nn.Parameter(torch.zeros(l1_size))
        self.out_weight = nn.Parameter(torch.empty(2, l1_size))
        self.out_bias = nn.Parameter(torch.zeros(()))
        nn.init.normal_(self.ft.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.out_weight, mean=0.0, std=0.05)

    def forward(
        self,
        stm_indices: Tensor,
        stm_offsets: Tensor,
        ntm_indices: Tensor,
        ntm_offsets: Tensor,
    ) -> Tensor:
        acc_stm = self.ft(stm_indices, stm_offsets) + self.ft_bias
        acc_ntm = self.ft(ntm_indices, ntm_offsets) + self.ft_bias
        act_stm = torch.clamp(acc_stm, 0.0, 1.0).square()
        act_ntm = torch.clamp(acc_ntm, 0.0, 1.0).square()
        raw = (
            torch.matmul(act_stm, self.out_weight[0])
            + torch.matmul(act_ntm, self.out_weight[1])
            + self.out_bias
        )
        return raw * float(EVAL_SCALE)

    @torch.no_grad()
    def clamp_quant_ranges(self) -> None:
        # Keep weights within exact int16 (ft) and symmetric int8 [-127, 127] (out) ranges
        # so AVX2 madd_epi16 stays overflow-free (255 * 127 = 32385 < i16::MAX).
        ft_lim = 32767.0 / float(QA)
        out_lim = 127.0 / float(QB)
        self.ft.weight.clamp_(-ft_lim, ft_lim)
        self.ft_bias.clamp_(-ft_lim, ft_lim)
        self.out_weight.clamp_(-out_lim, out_lim)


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


def sample_from_fen(fen: str, wdl_target: float, weight: float = 1.0) -> NnueSample:
    white_feats, black_feats, stm = extract_fen_features(fen)
    return NnueSample(
        white_feats=tuple(white_feats),
        black_feats=tuple(black_feats),
        stm=stm,
        wdl_target=float(wdl_target),
        weight=float(weight),
    )


def load_jsonl_samples(paths: Sequence[Path], max_samples: int | None = None) -> list[NnueSample]:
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
                samples.append(sample_from_fen(str(row["fen"]), wdl_val, weight))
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
    """Serialize ThreatNnue to the exact FNNUE001 binary layout expected by finn-ab."""
    if model.num_features != NUM_FEATURES or model.l1_size != L1_SIZE:
        raise ValueError(
            f"unsupported architecture ({model.num_features}x{model.l1_size}), "
            f"expected {NUM_FEATURES}x{L1_SIZE}"
        )

    with torch.no_grad():
        ft_biases_f = model.ft_bias.detach().cpu().to(torch.float64).numpy()
        ft_weights_f = model.ft.weight.detach().cpu().to(torch.float64).numpy()
        out_weights_f = model.out_weight.detach().cpu().to(torch.float64).numpy()
        out_bias_f = float(model.out_bias.detach().cpu().item())

    ft_biases_i16 = np.clip(np.rint(ft_biases_f * QA), -32768, 32767).astype("<i2")
    ft_weights_i16 = np.clip(np.rint(ft_weights_f * QA), -32768, 32767).astype("<i2")
    out_weights_i8 = np.clip(np.rint(out_weights_f * QB), -127, 127).astype("<i1")
    out_bias_i32 = int(np.clip(round(out_bias_f * QA * QB), -2_147_483_648, 2_147_483_647))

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
    crc = zlib.crc32(body) & 0xFFFF_FFFF
    blob = body + struct.pack("<I", crc)
    if len(blob) != FILE_LEN:
        raise ValueError(f"internal FNNUE001 packing size mismatch: {len(blob)} != {FILE_LEN}")
    return blob


def export_fnnue(model: ThreatNnue, path: Path | str) -> Path:
    """Quantize and write ThreatNnue weights to a validated .fnnue file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pack_fnnue_bytes(model))
    return out_path


def train_nnue_packed_npz(
    npz_paths: Sequence[Path],
    config: NnueTrainConfig,
    epochs: int = 8,
    model: ThreatNnue | None = None,
) -> tuple[ThreatNnue, list[float]]:
    """Train ThreatNnue directly from packed CSR .npz feature shards on GPU/CPU."""
    w_idx_parts: list[np.ndarray] = []
    b_idx_parts: list[np.ndarray] = []
    w_len_parts: list[np.ndarray] = []
    b_len_parts: list[np.ndarray] = []
    stm_parts: list[np.ndarray] = []
    cp_parts: list[np.ndarray] = []

    for path in npz_paths:
        with np.load(path) as data:
            w_off = np.asarray(data["w_offsets"], dtype=np.int64)
            b_off = np.asarray(data["b_offsets"], dtype=np.int64)
            w_idx_parts.append(np.asarray(data["w_indices"], dtype=np.int64))
            b_idx_parts.append(np.asarray(data["b_indices"], dtype=np.int64))
            w_len_parts.append(np.diff(w_off))
            b_len_parts.append(np.diff(b_off))
            stm_parts.append(np.asarray(data["stm"], dtype=np.uint8))
            cp_parts.append(np.asarray(data["cp"], dtype=np.float32))

    w_indices = np.concatenate(w_idx_parts)
    b_indices = np.concatenate(b_idx_parts)
    w_lens = np.concatenate(w_len_parts)
    b_lens = np.concatenate(b_len_parts)
    stms = np.concatenate(stm_parts)
    cps = np.concatenate(cp_parts)

    n = int(stms.shape[0])
    if n == 0:
        raise ValueError("packed NPZ contains 0 samples")

    w_offsets = np.empty(n + 1, dtype=np.int64)
    w_offsets[0] = 0
    np.cumsum(w_lens, out=w_offsets[1:])
    b_offsets = np.empty(n + 1, dtype=np.int64)
    b_offsets[0] = 0
    np.cumsum(b_lens, out=b_offsets[1:])

    # Pre-orient stm/ntm CSR arrays once so inner training batches slice contiguously.
    stm_indices = np.empty_like(w_indices)
    ntm_indices = np.empty_like(b_indices)
    stm_offsets = np.empty(n + 1, dtype=np.int64)
    ntm_offsets = np.empty(n + 1, dtype=np.int64)
    stm_offsets[0] = 0
    ntm_offsets[0] = 0
    s_cur = 0
    n_cur = 0
    for i in range(n):
        ws, we = int(w_offsets[i]), int(w_offsets[i + 1])
        bs, be = int(b_offsets[i]), int(b_offsets[i + 1])
        wl, bl = we - ws, be - bs
        if stms[i] == WHITE:
            stm_indices[s_cur : s_cur + wl] = w_indices[ws:we]
            ntm_indices[n_cur : n_cur + bl] = b_indices[bs:be]
            s_cur += wl
            n_cur += bl
        else:
            stm_indices[s_cur : s_cur + bl] = b_indices[bs:be]
            ntm_indices[n_cur : n_cur + wl] = w_indices[ws:we]
            s_cur += bl
            n_cur += wl
        stm_offsets[i + 1] = s_cur
        ntm_offsets[i + 1] = n_cur

    targets_all = 1.0 / (1.0 + np.exp(-np.clip(cps, -4000.0, 4000.0) / config.wdl_scale))

    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    net = model.to(device) if model is not None else ThreatNnue().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    batch_sz = min(config.batch_size, n)
    steps_per_epoch = max(1, (n + batch_sz - 1) // batch_sz)
    total_steps = max(1, epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=config.lr * 0.05
    )

    stm_idx_t = torch.from_numpy(stm_indices).to(device)
    ntm_idx_t = torch.from_numpy(ntm_indices).to(device)
    stm_off_t = torch.from_numpy(stm_offsets).to(device)
    ntm_off_t = torch.from_numpy(ntm_offsets).to(device)
    targets_t = torch.from_numpy(targets_all.astype(np.float32)).to(device)

    losses: list[float] = []
    net.train()
    for _ in range(epochs):
        # Contiguous chunked batches avoid expensive scatter gathers on EmbeddingBag.
        for start in range(0, n, batch_sz):
            end = min(n, start + batch_sz)
            s0 = int(stm_offsets[start])
            s1 = int(stm_offsets[end])
            n0 = int(ntm_offsets[start])
            n1 = int(ntm_offsets[end])

            optimizer.zero_grad(set_to_none=True)
            eval_cp = net(
                stm_idx_t[s0:s1],
                stm_off_t[start : end + 1] - s0,
                ntm_idx_t[n0:n1],
                ntm_off_t[start : end + 1] - n0,
            )
            loss = wdl_sigmoid_mse(eval_cp, targets_t[start:end], scale=config.wdl_scale)
            loss.backward()
            optimizer.step()
            scheduler.step()
            net.clamp_quant_ranges()
            losses.append(float(loss.detach().cpu().item()))

    return net, losses


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train Finn Threat-Input SCReLU NNUE from JSONL or packed NPZ shards and export FNNUE001."
    )
    parser.add_argument("shards", nargs="+", type=Path, help="Input JSONL or .npz shard paths")
    parser.add_argument("--out", type=Path, required=True, help="Output .fnnue file path")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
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
    if all(p.suffix == ".npz" for p in args.shards):
        model, losses = train_nnue_packed_npz(args.shards, cfg, epochs=args.epochs)
        sample_label = f"{len(args.shards)} packed npz shard(s) x {args.epochs} epochs"
    else:
        samples = load_jsonl_samples(args.shards, max_samples=args.max_samples)
        model, losses = train_nnue(samples, cfg)
        sample_label = f"{len(samples)} JSONL samples x {cfg.steps} steps"

    out_path = export_fnnue(model, args.out)
    print(
        f"trained {sample_label} "
        f"(loss {losses[0]:.6f} -> {losses[-1]:.6f}); exported {out_path} ({out_path.stat().st_size} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

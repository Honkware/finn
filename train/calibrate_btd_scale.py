#!/usr/bin/env python3
"""Calibrate exact FINN_ORACLE_BTD_SCALE per .finn/.pt model against a reference .fnnue."""

from __future__ import annotations

import argparse
import math
import struct
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from train.models.looped_smolgen import (
    LoopedSmolgenConfig,
    LoopedSmolgenNet,
    POLICY_SIZE,
    export_finn_weights,
    load_finn_weights,
    read_finn_header_config,
)
from train.permute_fnnue_v5 import (
    _DEFAULT_VERIFY_FENS,
    _eval_v5_exact_cp,
    load_fnnue_v5,
    save_fnnue_v5,
)
from train.train_nnue import (
    BLACK,
    BISHOP,
    EVAL_SCALE,
    HALF_PS_FEATURES,
    KING,
    KING_BUCKETS_V5,
    KING_BUCKETS_V6,
    KNIGHT,
    L2_SIZE_V5,
    L3_SIZE_V5,
    MAGIC_V5,
    MAGIC_V6,
    NUM_FEATURES_V5,
    NUM_FEATURES_V6,
    OUTPUT_BUCKETS,
    PAWN,
    PSQT_SCALE_V6,
    QA,
    Q_ACT_V5,
    Q_L_V5,
    QUEEN,
    ROOK,
    WHITE,
    _DIAG_DIRS,
    _FILE_A,
    _FILE_H,
    _KING_ATTACKS,
    _KNIGHT_ATTACKS,
    _MASK_64,
    _ORTHO_DIRS,
    _slider_attacks,
    king_bucket_and_mirror_v5_osq,
    king_bucket_and_mirror_v6_osq,
    orient_square,
    threat_feature_v5,
)
from train.train_transformer import NpzShardDataset, _config_from_name

DEFAULT_BTD_SCALE = 95.0
BTD_PROB_FLOOR = 1e-5


def _bitboards_from_planes_batch(
    planes_12: np.ndarray,
    stm_black: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert [B, 12, 64] STM-oriented binary planes into canonical [B, 2, 6] uint64 bitboards."""
    packed = np.packbits(planes_12.astype(np.uint8, copy=False), axis=-1, bitorder="little")
    # packed has shape [B, 12, 8]; reversing the 8 rank bytes applies sq ^ 56.
    black_mask = stm_black.astype(np.bool_, copy=False)
    if np.any(black_mask):
        flipped = packed[black_mask, :, ::-1].copy()
        packed = packed.copy()
        packed[black_mask, :6, :] = flipped[:, 6:12, :]
        packed[black_mask, 6:12, :] = flipped[:, :6, :]
    bb = np.ascontiguousarray(packed).view("<u8").reshape(-1, 2, 6)
    stm_arr = black_mask.astype(np.int64)
    return bb, stm_arr


def _extract_features_from_bitboards(
    white_pieces: Sequence[int],
    black_pieces: Sequence[int],
    stm: int,
    king_buckets: int,
) -> tuple[list[int], list[int], int, bool] | None:
    """Extract FNNUE005/006 (stm_feats, ntm_feats, bucket, in_check) from canonical bitboards."""
    wk_bb = int(white_pieces[KING])
    bk_bb = int(black_pieces[KING])
    if wk_bb.bit_count() != 1 or bk_bb.bit_count() != 1:
        return None

    piece_bb = [int(white_pieces[p]) | int(black_pieces[p]) for p in range(6)]
    color_bb = [
        int(white_pieces[0] | white_pieces[1] | white_pieces[2] | white_pieces[3] | white_pieces[4] | white_pieces[5]),
        int(black_pieces[0] | black_pieces[1] | black_pieces[2] | black_pieces[3] | black_pieces[4] | black_pieces[5]),
    ]
    occ = color_bb[WHITE] | color_bb[BLACK]
    piece_count = occ.bit_count()
    if piece_count < 2:
        return None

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

        k_bb = ours & piece_bb[KING]
        atk |= _KING_ATTACKS[(k_bb & -k_bb).bit_length() - 1]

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

    stm_king = wk_bb if stm == WHITE else bk_bb
    in_check = bool(stm_king & threats[1 - stm])

    kb_fn = (
        king_bucket_and_mirror_v6_osq
        if king_buckets == KING_BUCKETS_V6
        else king_bucket_and_mirror_v5_osq
    )
    w_kb, w_mir = kb_fn((wk_bb & -wk_bb).bit_length() - 1)
    b_kb, b_mir = kb_fn(((bk_bb & -bk_bb).bit_length() - 1) ^ 56)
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

    stm_feats, ntm_feats = (white_feats, black_feats) if stm == WHITE else (black_feats, white_feats)
    bucket = min(OUTPUT_BUCKETS - 1, max(0, (piece_count - 2) // 4))
    return stm_feats, ntm_feats, bucket, in_check


class _BatchedFnnueV5Evaluator:
    """Vectorized exact integer FNNUE005/FNNUE006 evaluator matching _eval_v5_exact_cp bit-for-bit."""

    def __init__(self, state: dict[str, object]) -> None:
        self.num_feats = int(state.get("num_feats", NUM_FEATURES_V5))  # type: ignore[arg-type]
        self.king_buckets = int(state.get("king_buckets", KING_BUCKETS_V5))  # type: ignore[arg-type]
        self.l1 = int(state["l1"])  # type: ignore[arg-type]
        self.half = self.l1 // 2
        self.ft_biases = np.asarray(state["ft_biases"], dtype=np.int32)
        ft_w = np.asarray(state["ft_weights"], dtype=np.int32)
        self.ft_w_pad = np.vstack((ft_w, np.zeros((1, self.l1), dtype=np.int32)))

        psqt = state.get("psqt_weights")
        if isinstance(psqt, np.ndarray):
            self.psqt_pad: np.ndarray | None = np.vstack(
                (psqt.astype(np.int64), np.zeros((1, OUTPUT_BUCKETS), dtype=np.int64))
            )
        else:
            self.psqt_pad = None

        self.fc0_w = np.asarray(state["fc0_weights"], dtype=np.int64)
        bucket_tails: list[bytes] = list(state["bucket_tails"])  # type: ignore[arg-type]
        self.fc0_b: list[np.ndarray] = []
        self.fc1_w: list[np.ndarray] = []
        self.fc1_b: list[np.ndarray] = []
        self.fc2_w: list[np.ndarray] = []
        self.fc2_b: list[int] = []
        for tail in bucket_tails:
            off = 0
            fc0_b = np.frombuffer(tail, dtype="<i4", count=L2_SIZE_V5, offset=off).astype(np.int64).copy()
            off += L2_SIZE_V5 * 4
            fc1_w = (
                np.frombuffer(tail, dtype="<i1", count=L3_SIZE_V5 * 32, offset=off)
                .reshape(L3_SIZE_V5, 32)
                .astype(np.int32)
                .copy()
            )
            off += L3_SIZE_V5 * 32
            fc1_b = np.frombuffer(tail, dtype="<i4", count=L3_SIZE_V5, offset=off).astype(np.int32).copy()
            off += L3_SIZE_V5 * 4
            fc2_w = np.frombuffer(tail, dtype="<i1", count=L3_SIZE_V5, offset=off).astype(np.int32).copy()
            off += L3_SIZE_V5
            fc2_b = int(struct.unpack("<i", tail[off : off + 4])[0])
            self.fc0_b.append(fc0_b)
            self.fc1_w.append(fc1_w)
            self.fc1_b.append(fc1_b)
            self.fc2_w.append(fc2_w)
            self.fc2_b.append(fc2_b)

    def eval_batch(
        self,
        stm_list: Sequence[Sequence[int]],
        ntm_list: Sequence[Sequence[int]],
        buckets: Sequence[int],
    ) -> np.ndarray:
        n = len(stm_list)
        if n == 0:
            return np.empty(0, dtype=np.int32)

        sentinel = self.num_feats
        max_s = max(1, max(len(f) for f in stm_list))
        max_n = max(1, max(len(f) for f in ntm_list))
        stm_pad = np.full((n, max_s), sentinel, dtype=np.int64)
        ntm_pad = np.full((n, max_n), sentinel, dtype=np.int64)
        for i, (sf, nf) in enumerate(zip(stm_list, ntm_list, strict=True)):
            if sf:
                stm_pad[i, : len(sf)] = sf
            if nf:
                ntm_pad[i, : len(nf)] = nf
        stm_pad = np.where((stm_pad >= 0) & (stm_pad < self.num_feats), stm_pad, sentinel)
        ntm_pad = np.where((ntm_pad >= 0) & (ntm_pad < self.num_feats), ntm_pad, sentinel)

        acc_s = self.ft_biases[None, :] + self.ft_w_pad[stm_pad].sum(axis=1, dtype=np.int32)
        acc_n = self.ft_biases[None, :] + self.ft_w_pad[ntm_pad].sum(axis=1, dtype=np.int32)
        s0 = np.clip(acc_s[:, : self.half], 0, QA)
        s1 = np.clip(acc_s[:, self.half :], 0, QA)
        n0 = np.clip(acc_n[:, : self.half], 0, QA)
        n1 = np.clip(acc_n[:, self.half :], 0, QA)
        ft_out = np.concatenate(((s0 * s1 + 256) >> 9, (n0 * n1 + 256) >> 9), axis=1).astype(np.int64)

        b_arr = np.asarray(buckets, dtype=np.int64)
        out_cp = np.empty(n, dtype=np.int32)
        denom = Q_ACT_V5 * Q_L_V5
        half_d = denom // 2

        for b in range(OUTPUT_BUCKETS):
            idx = np.flatnonzero(b_arr == b)
            if idx.size == 0:
                continue
            acc0 = self.fc0_b[b][None, :] + (ft_out[idx] @ self.fc0_w[b])
            skip = acc0[:, 15]
            t = np.clip((acc0[:, :15].astype(np.int32) + 32) >> 6, 0, Q_ACT_V5)
            h1 = np.zeros((idx.size, 32), dtype=np.int32)
            h1[:, :15] = t
            h1[:, 15:30] = (t * t + Q_ACT_V5 // 2) // Q_ACT_V5
            acc1 = self.fc1_b[b][None, :] + (h1 @ self.fc1_w[b].T)
            h2 = np.clip((acc1 + 32) >> 6, 0, Q_ACT_V5)
            fc2 = self.fc2_b[b] + (h2.astype(np.int64) * self.fc2_w[b][None, :]).sum(axis=1)
            total = fc2 + skip
            scaled = total * EVAL_SCALE
            pos_cp = np.where(
                scaled >= 0,
                (scaled + half_d) // denom,
                -((-scaled + half_d) // denom),
            )
            if self.psqt_pad is not None:
                psqt_s = self.psqt_pad[stm_pad[idx], b].sum(axis=1, dtype=np.int64)
                psqt_n = self.psqt_pad[ntm_pad[idx], b].sum(axis=1, dtype=np.int64)
                psqt_diff = psqt_s - psqt_n
                psqt_div = 2 * PSQT_SCALE_V6
                psqt_cp = np.where(
                    psqt_diff >= 0,
                    psqt_diff // psqt_div,
                    -((-psqt_diff) // psqt_div),
                )
                pos_cp = pos_cp + psqt_cp
            out_cp[idx] = pos_cp.astype(np.int32)

        return out_cp


def _infer_pt_config(
    state: dict[str, torch.Tensor],
    config_name: str | None,
) -> LoopedSmolgenConfig:
    ffn_type = "swiglu"
    if "prelude.0.w_gate_up.weight" not in state and "prelude.0.w_gate.weight" not in state:
        if "prelude.0.w_up.weight" in state:
            ffn_type = "sqrelu"
    lora_key = "tier2_lora.0.0.qkv_a.weight"
    tier2_lora_rank = int(state[lora_key].shape[0]) if lora_key in state else 0

    if config_name is not None:
        return _config_from_name(
            config_name,
            ffn_type=ffn_type,
            tier2_lora_rank=tier2_lora_rank,
        )

    d_model = int(state["input_proj.weight"].shape[0])
    k_tier2 = int(state["loop_step_embed"].shape[0])
    smolgen_gen_sz = int(state["smolgen_weight_gen"].shape[0])
    smolgen_hidden = int(state["prelude.0.attn.smolgen_fc1.weight"].shape[0])
    n_heads = int(state["prelude.0.attn.smolgen_fc2.weight"].shape[0]) // smolgen_gen_sz
    w_down_in = int(state["prelude.0.w_down.weight"].shape[1])
    d_ff = int(round(w_down_in / 1.5)) if ffn_type == "sqrelu" else w_down_in
    n_prelude = len({k.split(".")[1] for k in state if k.startswith("prelude.")})
    n_loop = len({k.split(".")[1] for k in state if k.startswith("loop_blocks.")})
    n_coda = len({k.split(".")[1] for k in state if k.startswith("coda.")})

    for preset in (
        LoopedSmolgenConfig.micro(),
        LoopedSmolgenConfig.medium(),
        LoopedSmolgenConfig.looped_deep(),
        LoopedSmolgenConfig.looped_ld45m(),
        LoopedSmolgenConfig.mid60(),
        LoopedSmolgenConfig.frontier(),
    ):
        if (
            preset.d_model == d_model
            and preset.n_heads == n_heads
            and preset.d_ff == d_ff
            and preset.n_prelude == n_prelude
            and preset.n_loop_layers == n_loop
            and preset.k_tier2 == k_tier2
            and preset.n_coda == n_coda
            and preset.smolgen_hidden == smolgen_hidden
            and preset.smolgen_gen_sz == smolgen_gen_sz
        ):
            return LoopedSmolgenConfig(
                d_model=preset.d_model,
                n_heads=preset.n_heads,
                d_ff=preset.d_ff,
                n_prelude=preset.n_prelude,
                n_loop_layers=preset.n_loop_layers,
                k_tier1=preset.k_tier1,
                k_tier2=preset.k_tier2,
                n_coda=preset.n_coda,
                smolgen_hidden=preset.smolgen_hidden,
                smolgen_gen_sz=preset.smolgen_gen_sz,
                ffn_type=ffn_type,
                tier2_lora_rank=tier2_lora_rank,
            )

    k_tier1 = max(1, k_tier2 - len({k.split(".")[1] for k in state if k.startswith("tier2_lora.")}))
    return LoopedSmolgenConfig(
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_prelude=n_prelude,
        n_loop_layers=n_loop,
        k_tier1=min(k_tier1, k_tier2),
        k_tier2=k_tier2,
        n_coda=n_coda,
        smolgen_hidden=smolgen_hidden,
        smolgen_gen_sz=smolgen_gen_sz,
        ffn_type=ffn_type,
        tier2_lora_rank=tier2_lora_rank,
    )


def load_transformer_model(
    model_path: Path,
    *,
    config_name: str | None = None,
    device: torch.device | str = "cpu",
) -> LoopedSmolgenNet:
    """Load a FINNWT01 .finn binary or PyTorch .pt checkpoint into an eval LoopedSmolgenNet."""
    if not model_path.is_file():
        raise FileNotFoundError(f"model not found: {model_path}")
    with model_path.open("rb") as fh:
        magic = fh.read(8)
    if magic == b"FINNWT01":
        cfg = read_finn_header_config(model_path)
        model = LoopedSmolgenNet(cfg, mlh_norm_scale=1.0)
        load_finn_weights(model, model_path, mlh_norm_scale=1.0)
        return model.to(device).eval()

    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    mlh_scale = float(ckpt.get("mlh_norm_scale", 1.0)) if isinstance(ckpt, dict) else 1.0
    if isinstance(ckpt, dict) and "ema_model" in ckpt:
        state = dict(ckpt["ema_model"])
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state = dict(ckpt["model"])
    else:
        state = dict(ckpt)
    cfg = _infer_pt_config(state, config_name)
    model = LoopedSmolgenNet(cfg, mlh_norm_scale=mlh_scale)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _weighted_median_ratio(x: np.ndarray, y: np.ndarray) -> float:
    """Exact L1 minimizer of sum_i |y_i - s * x_i| via weighted median of y_i / x_i."""
    ratios = y / x
    weights = np.abs(x)
    order = np.argsort(ratios)
    r_sorted = ratios[order]
    w_sorted = weights[order]
    cum = np.cumsum(w_sorted)
    half = 0.5 * float(cum[-1])
    idx = int(np.searchsorted(cum, half, side="left"))
    idx = min(max(idx, 0), len(r_sorted) - 1)
    return float(r_sorted[idx])


def _huber_origin_slope(x: np.ndarray, y: np.ndarray, delta: float = 50.0, iters: int = 25) -> float:
    s = _weighted_median_ratio(x, y)
    for _ in range(iters):
        resid = np.abs(y - s * x)
        w = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-6))
        denom = float(np.dot(w * x, x))
        if denom <= 1e-12:
            break
        s = float(np.dot(w * x, y) / denom)
    return s


def fit_btd_scale(
    log_odds: np.ndarray,
    ref_cp: np.ndarray,
    *,
    min_cp: float = 30.0,
    max_cp: float = 500.0,
    default_scale: float = DEFAULT_BTD_SCALE,
    loss: str = "l1",
) -> dict[str, float]:
    """Regress reference NNUE centipawns against ln(W/L) on |cp| in [min_cp, max_cp]."""
    if loss not in ("l1", "huber", "ols"):
        raise ValueError(f"unsupported loss {loss!r}; choose 'l1', 'huber', or 'ols'")
    x = np.asarray(log_odds, dtype=np.float64)
    y = np.asarray(ref_cp, dtype=np.float64)
    mask = (
        np.isfinite(x)
        & np.isfinite(y)
        & (np.abs(y) >= float(min_cp))
        & (np.abs(y) <= float(max_cp))
        & (np.abs(x) >= 1e-4)
    )
    n_trimmed = int(mask.sum())
    if n_trimmed < 16:
        raise ValueError(
            f"too few trimmed positions ({n_trimmed}) in |cp| in [{min_cp}, {max_cp}]"
        )
    xt = x[mask]
    yt = y[mask]

    denom = float(np.dot(xt, xt))
    if denom <= 1e-12:
        raise ValueError("degenerate ln(W/L) variance; cannot fit BTD scale")
    scale_ols = float(np.dot(xt, yt) / denom)
    scale_l1 = _weighted_median_ratio(xt, yt)
    scale_huber = _huber_origin_slope(xt, yt, delta=50.0)

    if loss == "ols":
        opt_scale = scale_ols
    elif loss == "huber":
        opt_scale = scale_huber
    else:
        opt_scale = scale_l1

    pred_before = float(default_scale) * xt
    pred_after = opt_scale * xt
    mae_before = float(np.mean(np.abs(yt - pred_before)))
    mae_after = float(np.mean(np.abs(yt - pred_after)))
    rmse_before = float(np.sqrt(np.mean((yt - pred_before) ** 2)))
    rmse_after = float(np.sqrt(np.mean((yt - pred_after) ** 2)))

    x_std = float(np.std(xt))
    y_std = float(np.std(yt))
    if x_std > 1e-12 and y_std > 1e-12:
        pearson_r = float(np.corrcoef(xt, yt)[0, 1])
    else:
        pearson_r = 0.0

    return {
        "optimal_scale": opt_scale,
        "scale_l1": scale_l1,
        "scale_huber": scale_huber,
        "scale_ols": scale_ols,
        "default_scale": float(default_scale),
        "mae_before_cp": mae_before,
        "mae_after_cp": mae_after,
        "rmse_before_cp": rmse_before,
        "rmse_after_cp": rmse_after,
        "pearson_r": pearson_r,
        "n_total": float(len(x)),
        "n_trimmed": float(n_trimmed),
    }


def calibrate_btd_scale(
    model_path: Path,
    fnnue_path: Path,
    data_dir: Path,
    *,
    num_positions: int = 50_000,
    batch_size: int = 256,
    tier: int = 1,
    min_cp: float = 30.0,
    max_cp: float = 500.0,
    default_scale: float = DEFAULT_BTD_SCALE,
    loss: str = "l1",
    config_name: str | None = None,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate N quiet shard positions under model + reference .fnnue and fit BTD scale."""
    if tier not in (1, 2):
        raise ValueError(f"tier must be 1 or 2, got {tier}")
    resolved_dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    use_bf16 = resolved_dev.type == "cuda" and torch.cuda.is_bf16_supported()
    plane_dtype = torch.bfloat16 if use_bf16 else torch.float32

    model = load_transformer_model(model_path, config_name=config_name, device=resolved_dev)
    fnnue_state = load_fnnue_v5(fnnue_path)
    fnnue_eval = _BatchedFnnueV5Evaluator(fnnue_state)
    dataset = NpzShardDataset(data_dir)
    n_avail = len(dataset)
    if n_avail == 0:
        raise ValueError(f"empty dataset at {data_dir}")

    rng = np.random.default_rng(seed)
    # Oversample candidate pool by 1.5x so skipping in-check positions still yields target N.
    target_n = min(int(num_positions), n_avail)
    cand_n = min(n_avail, max(target_n, int(math.ceil(target_n * 1.5))))
    cand_idx = rng.choice(n_avail, size=cand_n, replace=False)
    cand_idx.sort()

    log_odds_chunks: list[np.ndarray] = []
    ref_cp_chunks: list[np.ndarray] = []
    collected = 0
    skipped_check = 0
    skipped_invalid = 0
    slot: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for start in range(0, cand_n, batch_size):
            if collected >= target_n:
                break
            chunk_idx = torch.from_numpy(cand_idx[start : start + batch_size].astype(np.int64))
            planes_cpu = dataset.fetch_planes(chunk_idx, "cpu", out_dtype=torch.uint8).numpy()
            bb, stm_arr = _bitboards_from_planes_batch(planes_cpu[:, :12, :], planes_cpu[:, 108, 0] > 0)

            keep_local: list[int] = []
            stm_list: list[list[int]] = []
            ntm_list: list[list[int]] = []
            bucket_list: list[int] = []
            for local_i in range(int(planes_cpu.shape[0])):
                feat = _extract_features_from_bitboards(
                    bb[local_i, 0],
                    bb[local_i, 1],
                    int(stm_arr[local_i]),
                    fnnue_eval.king_buckets,
                )
                if feat is None:
                    skipped_invalid += 1
                    continue
                sf, nf, bkt, in_check = feat
                if in_check:
                    skipped_check += 1
                    continue
                keep_local.append(local_i)
                stm_list.append(sf)
                ntm_list.append(nf)
                bucket_list.append(bkt)
                if collected + len(keep_local) >= target_n:
                    break

            if not keep_local:
                continue

            cp_batch = fnnue_eval.eval_batch(stm_list, ntm_list, bucket_list)
            sel_planes = torch.from_numpy(planes_cpu[keep_local]).to(
                device=resolved_dev, dtype=plane_dtype
            )
            if tier == 1:
                out, _ = model.forward_tier1(sel_planes)
            else:
                out = model.forward_full(sel_planes)
            probs = F.softmax(out.wdl_logits.float(), dim=-1).cpu().numpy()
            w_clamped = np.clip(probs[:, 0], BTD_PROB_FLOOR, 1.0)
            l_clamped = np.clip(probs[:, 2], BTD_PROB_FLOOR, 1.0)
            lo = np.log(w_clamped / l_clamped)

            log_odds_chunks.append(lo)
            ref_cp_chunks.append(cp_batch.astype(np.float64))
            collected += len(keep_local)
            slot.clear()

    if not log_odds_chunks:
        raise RuntimeError(
            f"no quiet positions evaluated (skipped_check={skipped_check}, skipped_invalid={skipped_invalid})"
        )

    all_lo = np.concatenate(log_odds_chunks, axis=0)
    all_cp = np.concatenate(ref_cp_chunks, axis=0)
    stats = fit_btd_scale(
        all_lo,
        all_cp,
        min_cp=min_cp,
        max_cp=max_cp,
        default_scale=default_scale,
        loss=loss,
    )
    stats["evaluated_quiet"] = float(collected)
    stats["skipped_check"] = float(skipped_check)
    stats["skipped_invalid"] = float(skipped_invalid)
    return stats


def _make_synthetic_fnnue(path: Path, *, v6: bool = True, seed: int = 13) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    l1 = 64
    num_feats = NUM_FEATURES_V6 if v6 else NUM_FEATURES_V5
    king_buckets = KING_BUCKETS_V6 if v6 else KING_BUCKETS_V5
    magic = MAGIC_V6 if v6 else MAGIC_V5
    ft_biases = rng.integers(-40, 41, size=(l1,), dtype=np.int16)
    ft_weights = rng.integers(-64, 65, size=(num_feats, l1), dtype=np.int16)
    psqt_weights = (
        rng.integers(-400, 401, size=(num_feats, OUTPUT_BUCKETS), dtype=np.int32) if v6 else None
    )
    fc0_weights = rng.integers(-24, 25, size=(OUTPUT_BUCKETS, l1, L2_SIZE_V5), dtype=np.int8)
    bucket_tails: list[bytes] = []
    for _ in range(OUTPUT_BUCKETS):
        fc0_b = rng.integers(-500, 501, size=(L2_SIZE_V5,), dtype="<i4")
        fc1_w = rng.integers(-24, 25, size=(L3_SIZE_V5, 32), dtype="<i1")
        fc1_b = rng.integers(-500, 501, size=(L3_SIZE_V5,), dtype="<i4")
        fc2_w = rng.integers(-24, 25, size=(L3_SIZE_V5,), dtype="<i1")
        fc2_b = int(rng.integers(-500, 501))
        bucket_tails.append(
            fc0_b.tobytes()
            + fc1_w.tobytes()
            + fc1_b.tobytes()
            + fc2_w.tobytes()
            + struct.pack("<i", fc2_b)
        )
    state: dict[str, object] = {
        "magic": magic,
        "num_feats": num_feats,
        "king_buckets": king_buckets,
        "l1": l1,
        "ft_biases": ft_biases,
        "ft_weights": ft_weights,
        "psqt_weights": psqt_weights,
        "fc0_weights": fc0_weights,
        "bucket_tails": bucket_tails,
    }
    save_fnnue_v5(path, state)
    return load_fnnue_v5(path)


def run_smoke_oracle_parity_test() -> dict[str, float]:
    """Verify exact 0-cp batched FNNUE parity, synthetic BTD scale recovery, and end-to-end CLI flow."""
    from train.co_train import encode_fen_planes

    with tempfile.TemporaryDirectory(prefix="finn_btd_smoke_") as tmp_str:
        tmp = Path(tmp_str)
        # 1. Bit-exact FNNUE005 and FNNUE006 parity on White- and Black-to-move FENs.
        test_fens = list(_DEFAULT_VERIFY_FENS) + [
            "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
            "2r2rk1/1p1qbppp/p2pbn2/4p3/4P3/1NN1BP2/PPPQ2PP/2KR3R b - - 1 13",
            "4r1k1/pp3ppp/2n5/3p4/3P4/2N2N2/PP3PPP/4R1K1 b - - 0 18",
        ]
        planes_arr = np.stack([encode_fen_planes(f)[0] for f in test_fens], axis=0)
        bb, stm_arr = _bitboards_from_planes_batch(planes_arr[:, :12, :], planes_arr[:, 108, 0] > 0)

        for v6 in (False, True):
            fnnue_p = tmp / ("ref_v6.fnnue" if v6 else "ref_v5.fnnue")
            state = _make_synthetic_fnnue(fnnue_p, v6=v6, seed=19 if v6 else 17)
            evaluator = _BatchedFnnueV5Evaluator(state)
            stm_list, ntm_list, bkt_list = [], [], []
            for i in range(len(test_fens)):
                feat = _extract_features_from_bitboards(
                    bb[i, 0], bb[i, 1], int(stm_arr[i]), evaluator.king_buckets
                )
                assert feat is not None
                sf, nf, bkt, in_check = feat
                assert not in_check
                stm_list.append(sf)
                ntm_list.append(nf)
                bkt_list.append(bkt)
            got_cp = evaluator.eval_batch(stm_list, ntm_list, bkt_list)
            ref_cp = np.array([_eval_v5_exact_cp(state, f) for f in test_fens], dtype=np.int32)
            max_diff = int(np.abs(got_cp - ref_cp).max())
            if max_diff != 0:
                raise AssertionError(
                    f"batched FNNUE parity mismatch (v6={v6}): max_diff={max_diff} got={got_cp} ref={ref_cp}"
                )

        # 2. Synthetic ground-truth BTD regression recovery test (true scale = 128.0 vs default 95.0).
        rng = np.random.default_rng(7)
        true_scale = 128.0
        syn_cp = rng.uniform(-650.0, 650.0, size=2000)
        syn_lo = syn_cp / true_scale + rng.normal(0.0, 0.08, size=2000)
        # Inject 2% gross outliers to confirm L1/Huber robustness.
        syn_lo[:40] += rng.choice([-4.0, 4.0], size=40)
        syn_stats = fit_btd_scale(
            syn_lo,
            syn_cp,
            min_cp=30.0,
            max_cp=500.0,
            default_scale=DEFAULT_BTD_SCALE,
            loss="l1",
        )
        scale_err = abs(syn_stats["optimal_scale"] - true_scale)
        if scale_err > 2.5 or syn_stats["mae_after_cp"] >= syn_stats["mae_before_cp"]:
            raise AssertionError(f"synthetic BTD scale recovery failed: {syn_stats}")

        # 3. End-to-end .finn + .fnnue + .npz shard pipeline verification.
        fnnue_p = tmp / "ref_v6.fnnue"
        finn_p = tmp / "micro_test.finn"
        shard_p = tmp / "quiet_shard.npz"
        torch.manual_seed(29)
        micro = LoopedSmolgenNet(LoopedSmolgenConfig.micro()).eval()
        export_finn_weights(micro, finn_p, quant_mode="int8")

        n_rep = 8
        tiled_planes = np.tile(planes_arr, (n_rep, 1, 1))
        n_rows = int(tiled_planes.shape[0])
        np.savez(
            shard_p,
            planes=tiled_planes,
            wdl=np.tile(np.array([[0.4, 0.3, 0.3]], dtype=np.float32), (n_rows, 1)),
            policy=np.zeros((n_rows,), dtype=np.int64),
            mlh=np.full((n_rows,), 30.0, dtype=np.float32),
            weight=np.ones((n_rows,), dtype=np.float32),
        )
        e2e = calibrate_btd_scale(
            finn_p,
            fnnue_p,
            shard_p,
            num_positions=n_rows,
            batch_size=16,
            tier=1,
            min_cp=0.0,
            max_cp=5000.0,
            device="cpu",
        )
        if not math.isfinite(e2e["optimal_scale"]):
            raise AssertionError(f"end-to-end calibration returned non-finite scale: {e2e}")
        return syn_stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit exact FINN_ORACLE_BTD_SCALE against a reference FNNUE005/006 network."
    )
    parser.add_argument("--model", type=Path, default=None, help="Path to .finn or .pt transformer")
    parser.add_argument("--fnnue", type=Path, default=None, help="Path to reference .fnnue file")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Policy shard directory or single .npz/*_planes_bits.npy shard",
    )
    parser.add_argument(
        "--config",
        choices=("micro", "medium", "looped_deep", "looped_ld45m", "mid60", "looped_mid60", "frontier"),
        default=None,
        help="Optional preset name when loading a .pt checkpoint (auto-inferred if omitted)",
    )
    parser.add_argument(
        "--num-positions",
        type=int,
        default=50_000,
        help="Number of quiet (non-check) shard positions to evaluate (default=50000)",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tier", type=int, choices=(1, 2), default=1, help="Transformer tier to calibrate")
    parser.add_argument("--min-cp", type=float, default=30.0, help="Lower |cp| trim bound")
    parser.add_argument("--max-cp", type=float, default=500.0, help="Upper |cp| trim bound")
    parser.add_argument(
        "--default-scale",
        type=float,
        default=DEFAULT_BTD_SCALE,
        help="Baseline BTD_LOG_ODDS_CP scale for before/after MAE comparison (default=95.0)",
    )
    parser.add_argument(
        "--loss",
        choices=("l1", "huber", "ols"),
        default="l1",
        help="Zero-intercept regression objective (default=l1 for minimum MAE)",
    )
    parser.add_argument("--device", default="auto", help="Torch device: auto, cpu, or cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run self-contained synthetic FNNUE parity and BTD scale recovery test",
    )
    args = parser.parse_args(argv)

    if args.smoke:
        syn = run_smoke_oracle_parity_test()
        print(
            f"CALIBRATE_BTD_SMOKE_OK FINN_ORACLE_BTD_SCALE={syn['optimal_scale']:.4f} "
            f"mae_before={syn['mae_before_cp']:.2f}cp mae_after={syn['mae_after_cp']:.2f}cp "
            f"pearson_r={syn['pearson_r']:.4f}",
            flush=True,
        )
        return 0

    if args.model is None or args.fnnue is None or args.data_dir is None:
        parser.error("--model, --fnnue, and --data-dir are required unless --smoke is passed")

    stats = calibrate_btd_scale(
        args.model,
        args.fnnue,
        args.data_dir,
        num_positions=args.num_positions,
        batch_size=args.batch_size,
        tier=args.tier,
        min_cp=args.min_cp,
        max_cp=args.max_cp,
        default_scale=args.default_scale,
        loss=args.loss,
        config_name=args.config,
        device=args.device,
        seed=args.seed,
    )
    print(f"FINN_ORACLE_BTD_SCALE={stats['optimal_scale']:.4f}", flush=True)
    print(
        f"calibrated tier={args.tier} evaluated={int(stats['evaluated_quiet'])} "
        f"trimmed={int(stats['n_trimmed'])} (|cp| in [{args.min_cp:.0f}, {args.max_cp:.0f}]) "
        f"skipped_check={int(stats['skipped_check'])} "
        f"scale_l1={stats['scale_l1']:.4f} scale_huber={stats['scale_huber']:.4f} "
        f"scale_ols={stats['scale_ols']:.4f} "
        f"mae_before={stats['mae_before_cp']:.2f}cp mae_after={stats['mae_after_cp']:.2f}cp "
        f"rmse_before={stats['rmse_before_cp']:.2f}cp rmse_after={stats['rmse_after_cp']:.2f}cp "
        f"pearson_r={stats['pearson_r']:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

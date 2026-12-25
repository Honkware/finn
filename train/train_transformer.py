"""Stage-1 training loop for LoopedSmolgenNet with multi-head loss, MuonAdamW, and INT8 QAT."""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import queue
import random
try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]
import threading
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from train.models.looped_smolgen import (
    LoopedSmolgenConfig,
    LoopedSmolgenNet,
    ModelOutput,
    POLICY_SIZE,
    QatLinear,
    export_finn_weights,
    load_finn_weights,
    read_finn_header_config,
)
from train.muon import MuonAdamW, apply_qk_clip


@dataclass(slots=True, frozen=True)
class LossConfig:
    wdl_weight: float = 1.5
    uncertainty_weight: float = 0.20
    policy_weight: float = 1.0
    mlh_weight: float = 0.05
    tier1_wdl_weight: float = 0.75
    tier1_policy_weight: float = 0.75
    tier1_uncertainty_weight: float = 0.20
    tier1_mlh_weight: float = 0.05
    consistency_weight: float = 0.35
    huber_delta: float = 0.25
    mlh_norm_scale: float = 64.0
    volatility_aux: bool = False
    volatility_huber_delta: float = 0.5


@dataclass(slots=True, frozen=True)
class TrainingBatch:
    planes: torch.Tensor
    wdl: torch.Tensor
    policy: torch.Tensor
    mlh: torch.Tensor
    weight: torch.Tensor
    policy_prob: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> TrainingBatch:
        return TrainingBatch(
            planes=self.planes.to(device, non_blocking=True),
            wdl=self.wdl.to(device, non_blocking=True),
            policy=self.policy.to(device, non_blocking=True),
            mlh=self.mlh.to(device, non_blocking=True),
            weight=self.weight.to(device, non_blocking=True),
            policy_prob=(
                self.policy_prob.to(device, non_blocking=True)
                if self.policy_prob is not None
                else None
            ),
        )


def _policy_loss_per_sample(policy_logits: torch.Tensor, batch: TrainingBatch) -> torch.Tensor:
    logits = policy_logits.float()
    if batch.policy_prob is not None:
        log_probs = F.log_softmax(logits, dim=-1)
        gathered = log_probs.gather(-1, batch.policy.long())
        return -(batch.policy_prob.float() * gathered).sum(dim=-1)
    if batch.policy.ndim == 1:
        return F.cross_entropy(logits, batch.policy.long(), reduction="none")
    policy_target = batch.policy.float()
    return -(policy_target * F.log_softmax(logits, dim=-1)).sum(dim=-1)


def _uncertainty_loss_per_sample(
    logvar: torch.Tensor,
    q_pred: torch.Tensor,
    q_target: torch.Tensor,
    target_wdl: torch.Tensor,
    *,
    volatility_aux: bool,
    huber_delta: float,
    q_ref_t2: torch.Tensor | None = None,
) -> torch.Tensor:
    if not volatility_aux:
        return 0.5 * (torch.exp(-logvar) * (q_pred.detach() - q_target).pow(2) + logvar)
    huber_err_sq = 2.0 * F.huber_loss(
        q_pred.detach(), q_target, delta=max(1e-3, float(huber_delta)), reduction="none"
    )
    # Trinomial outcome variance Var(Z | W, D, L) = (W + L) - (W - L)^2.
    wdl_var = (target_wdl[:, 0] + target_wdl[:, 2] - q_target.pow(2)).clamp(0.0, 1.0)
    var_obs = huber_err_sq + 0.05 * wdl_var
    if q_ref_t2 is not None:
        var_obs = var_obs + 0.25 * (q_ref_t2.detach() - q_pred.detach()).pow(2)
    var_obs = var_obs.clamp(1e-4, 4.0)
    sigma_sg = torch.exp(0.5 * logvar).detach()
    beta_nll = 0.5 * sigma_sg * (torch.exp(-logvar) * var_obs + logvar)
    huber_lv = F.huber_loss(logvar, torch.log(var_obs), delta=1.0, reduction="none")
    return beta_nll + 0.5 * huber_lv


def _resolve_loss_weights(
    raw_weight: torch.Tensor,
    *,
    unweighted_wdl: bool,
    weight_boost: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute de-stacked base weights and calibration-safe WDL weights."""
    raw_w = raw_weight.float().clamp_min(1e-6)
    boost_f = float(weight_boost)
    if boost_f > 1.0 + 1e-6:
        is_boosted = raw_w > (1.0 + 1e-6)
        # Boosted rows already appear boost_f times in the window perm; divide out boost_f
        # so sampling boost never double-stacks onto batch.weight.
        sample_w = torch.where(is_boosted, (raw_w / boost_f).clamp_min(1.0), raw_w)
        # Horvitz-Thompson inverse weight keeps expected WDL contribution at <= 1.0x.
        non_boost_wdl = torch.ones_like(raw_w) if unweighted_wdl else raw_w.clamp_max(1.0)
        wdl_w = torch.where(is_boosted, torch.full_like(raw_w, 1.0 / boost_f), non_boost_wdl)
        wdl_w = wdl_w / wdl_w.mean().clamp_min(1e-6)
        return sample_w, wdl_w
    if unweighted_wdl:
        return raw_w, torch.ones_like(raw_w)
    return raw_w, raw_w / raw_w.mean().clamp_min(1e-6)


def compute_multitask_loss_tensors(
    out_t1: ModelOutput,
    out_t2: ModelOutput,
    batch: TrainingBatch,
    cfg: LossConfig = LossConfig(),
    *,
    hard_mine_gamma: float = 0.0,
    optimistic_policy_alpha: float = 0.0,
    optimistic_policy_temp: float = 0.25,
    tier2_amortize_weight: float = 0.0,
    use_tier2: bool = True,
    unweighted_wdl: bool = False,
    weight_boost: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute weighted losses returning detached 0-d GPU tensors to avoid per-step host sync."""
    sample_w, wdl_base_w = _resolve_loss_weights(
        batch.weight,
        unweighted_wdl=unweighted_wdl,
        weight_boost=weight_boost,
    )

    target_wdl = batch.wdl.float()
    wdl_t2_per = -(target_wdl * F.log_softmax(out_t2.wdl_logits.float(), dim=-1)).sum(dim=-1)
    target_ent_per = -(target_wdl * torch.log(target_wdl.clamp_min(1e-12))).sum(dim=-1)
    wdl_kl_per = (wdl_t2_per - target_ent_per).clamp_min(0.0)
    if use_tier2:
        wdl_t1_per = -(target_wdl * F.log_softmax(out_t1.wdl_logits.float(), dim=-1)).sum(dim=-1)
    else:
        wdl_t1_per = wdl_t2_per

    probs_t2 = F.softmax(out_t2.wdl_logits.float(), dim=-1)
    q_pred = probs_t2[:, 0] - probs_t2[:, 2]
    q_target = target_wdl[:, 0] - target_wdl[:, 2]
    logvar = out_t2.uncertainty_logvar.float()
    het_nll_per = _uncertainty_loss_per_sample(
        logvar,
        q_pred,
        q_target,
        target_wdl,
        volatility_aux=cfg.volatility_aux,
        huber_delta=cfg.volatility_huber_delta,
    )

    policy_per = _policy_loss_per_sample(out_t2.policy_logits, batch)

    if hard_mine_gamma > 0.0:
        surprise = (wdl_t2_per + 0.5 * policy_per).detach()
        scale = surprise.median().clamp_min(1e-3)
        sample_w = sample_w * (surprise / scale).clamp(0.25, 4.0).pow(hard_mine_gamma)
    norm_w = sample_w / sample_w.mean().clamp_min(1e-6)
    wdl_w = wdl_base_w if (unweighted_wdl or float(weight_boost) > 1.0 + 1e-6) else norm_w

    if optimistic_policy_alpha > 0.0:
        opt_temp = max(1e-3, float(optimistic_policy_temp))
        adv = (q_target - q_pred.detach()).clamp(-1.0, 1.0)
        exp_w = torch.exp((adv / opt_temp).clamp(-2.0, 2.0)).clamp(0.25, 4.0)
        opt_scale = (1.0 + float(optimistic_policy_alpha) * (exp_w - 1.0)).clamp(0.25, 4.0)
        pol_w = norm_w * opt_scale
        pol_w = pol_w / pol_w.mean().clamp_min(1e-6)
    else:
        pol_w = norm_w

    mlh_scale = max(1e-6, float(cfg.mlh_norm_scale))
    mlh_target = batch.mlh.float() / mlh_scale
    mlh_per = F.huber_loss(
        out_t2.mlh.float(), mlh_target, delta=cfg.huber_delta, reduction="none"
    )

    wdl_loss = (wdl_t2_per * wdl_w).mean()
    wdl_kl_loss = (wdl_kl_per * wdl_w).mean()
    wdl_t1_loss = (wdl_t1_per * wdl_w).mean() if use_tier2 else wdl_loss
    het_loss = (het_nll_per * norm_w).mean()
    policy_loss = (policy_per * pol_w).mean()
    mlh_loss = (mlh_per * norm_w).mean()

    if use_tier2:
        # Supervise Tier-1 policy, uncertainty, and MLH directly since ~90% of live MCGS
        # evaluations run at Tier-1 and Tier-1 uncertainty gates Tier-2 promotion.
        policy_t1_per = _policy_loss_per_sample(out_t1.policy_logits, batch)
        probs_t1 = F.softmax(out_t1.wdl_logits.float(), dim=-1)
        q_pred_t1 = probs_t1[:, 0] - probs_t1[:, 2]
        logvar_t1 = out_t1.uncertainty_logvar.float()
        het_t1_per = _uncertainty_loss_per_sample(
            logvar_t1,
            q_pred_t1,
            q_target,
            target_wdl,
            volatility_aux=cfg.volatility_aux,
            huber_delta=cfg.volatility_huber_delta,
            q_ref_t2=q_pred,
        )
        mlh_t1_per = F.huber_loss(
            out_t1.mlh.float(), mlh_target, delta=cfg.huber_delta, reduction="none"
        )
        policy_t1_loss = (policy_t1_per * pol_w).mean()
        het_t1_loss = (het_t1_per * norm_w).mean()
        mlh_t1_loss = (mlh_t1_per * norm_w).mean()

        # Gate Tier-1->Tier-2 distillation by position confidence so easy boards align closely
        # while hard tactical positions retain extra Tier-2 depth capacity.
        easy_gate = torch.exp(-2.0 * (q_pred.detach() - q_target).abs())
        t2_wdl_probs = probs_t2.detach()
        t2_pol_probs = F.softmax(out_t2.policy_logits.float().detach(), dim=-1)
        cons_wdl = F.kl_div(
            F.log_softmax(out_t1.wdl_logits.float(), dim=-1), t2_wdl_probs, reduction="none"
        ).sum(dim=-1)
        cons_pol = F.kl_div(
            F.log_softmax(out_t1.policy_logits.float(), dim=-1), t2_pol_probs, reduction="none"
        ).sum(dim=-1)
        cons_per = easy_gate * (cons_wdl + 0.5 * cons_pol)
        consistency_loss = (cons_per * norm_w).mean()

        if tier2_amortize_weight > 0.0:
            err_t1 = (q_pred_t1.detach() - q_target).abs()
            err_t2 = (q_pred.detach() - q_target).abs()
            amort_gate = F.relu(err_t1 - err_t2).clamp_max(1.0)
            amort_per = amort_gate * (cons_wdl + 0.5 * cons_pol)
            amortize_loss = (amort_per * norm_w).mean()
        else:
            amortize_loss = wdl_loss.new_zeros(())
    else:
        policy_t1_loss = wdl_loss.new_zeros(())
        het_t1_loss = wdl_loss.new_zeros(())
        mlh_t1_loss = wdl_loss.new_zeros(())
        consistency_loss = wdl_loss.new_zeros(())
        amortize_loss = wdl_loss.new_zeros(())

    total = (
        cfg.wdl_weight * wdl_loss
        + cfg.tier1_wdl_weight * wdl_t1_loss
        + cfg.uncertainty_weight * het_loss
        + cfg.policy_weight * policy_loss
        + cfg.mlh_weight * mlh_loss
        + cfg.tier1_policy_weight * policy_t1_loss
        + cfg.tier1_uncertainty_weight * het_t1_loss
        + cfg.tier1_mlh_weight * mlh_t1_loss
        + cfg.consistency_weight * consistency_loss
        + tier2_amortize_weight * amortize_loss
    )
    metrics_t = {
        "total": total.detach(),
        "wdl": wdl_loss.detach(),
        "wdl_kl": wdl_kl_loss.detach(),
        "uncertainty_nll": het_loss.detach(),
        "policy": policy_loss.detach(),
        "mlh": mlh_loss.detach(),
        "consistency": consistency_loss.detach(),
        "amortize": amortize_loss.detach(),
    }
    return total, metrics_t


def compute_multitask_loss(
    out_t1: ModelOutput,
    out_t2: ModelOutput,
    batch: TrainingBatch,
    cfg: LossConfig = LossConfig(),
    *,
    hard_mine_gamma: float = 0.0,
    optimistic_policy_alpha: float = 0.0,
    optimistic_policy_temp: float = 0.25,
    tier2_amortize_weight: float = 0.0,
    use_tier2: bool = True,
    unweighted_wdl: bool = False,
    weight_boost: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted WDL CE, heteroscedastic NLL, policy KL/CE, MLH Huber, and Tier-1->2 consistency."""
    total, metrics_t = compute_multitask_loss_tensors(
        out_t1,
        out_t2,
        batch,
        cfg=cfg,
        hard_mine_gamma=hard_mine_gamma,
        optimistic_policy_alpha=optimistic_policy_alpha,
        optimistic_policy_temp=optimistic_policy_temp,
        tier2_amortize_weight=tier2_amortize_weight,
        use_tier2=use_tier2,
        unweighted_wdl=unweighted_wdl,
        weight_boost=weight_boost,
    )
    return total, {k: float(v.item()) for k, v in metrics_t.items()}


def compute_distill_loss_tensor(
    student: ModelOutput,
    teacher: ModelOutput,
    *,
    temp: float = 1.5,
    sample_w: torch.Tensor | None = None,
    wdl_w: torch.Tensor | None = None,
    policy_top_k: int = 64,
    student_mlh_scale: float = 1.0,
    teacher_mlh_scale: float = 1.0,
) -> torch.Tensor:
    """Compute temperature-scaled top-K soft policy KL, WDL KL, MLH, and uncertainty distillation."""
    t_scale = max(0.1, float(temp))
    t_logits = teacher.policy_logits.float().detach()
    k = max(1, min(int(policy_top_k), int(t_logits.shape[-1])))
    top_vals, top_idx = torch.topk(t_logits, k, dim=-1)
    t_pol = F.softmax(top_vals / t_scale, dim=-1)
    s_log_all = F.log_softmax(student.policy_logits.float() / t_scale, dim=-1)
    s_log_top = s_log_all.gather(-1, top_idx)
    pol_kl_per = (t_scale * t_scale) * (
        t_pol * (torch.log(t_pol.clamp_min(1e-12)) - s_log_top)
    ).sum(dim=-1)

    t_wdl = F.softmax(teacher.wdl_logits.float().detach(), dim=-1)
    s_log_wdl = F.log_softmax(student.wdl_logits.float(), dim=-1)
    wdl_kl_per = F.kl_div(s_log_wdl, t_wdl, reduction="none").sum(dim=-1)

    s_mlh_scale = max(1e-6, float(student_mlh_scale))
    t_mlh_scale = max(1e-6, float(teacher_mlh_scale))
    t_mlh = teacher.mlh.float().detach() * (t_mlh_scale / s_mlh_scale)
    mlh_beta = 0.25 if s_mlh_scale > 1.0 + 1e-6 else 5.0
    mlh_distill_w = 0.05 if s_mlh_scale > 1.0 + 1e-6 else 0.002
    mlh_per = F.smooth_l1_loss(
        student.mlh.float(),
        t_mlh,
        beta=mlh_beta,
        reduction="none",
    )
    unc_per = F.mse_loss(
        student.uncertainty_logvar.float(),
        teacher.uncertainty_logvar.float().detach(),
        reduction="none",
    )
    aux_per = pol_kl_per + mlh_distill_w * mlh_per + 0.25 * unc_per
    if wdl_w is not None:
        ww = wdl_w.float().clamp_min(1e-6)
        ww = ww / ww.mean().clamp_min(1e-6)
        wdl_term = (wdl_kl_per * ww).mean()
        if sample_w is not None:
            sw = sample_w.float().clamp_min(1e-6)
            sw = sw / sw.mean().clamp_min(1e-6)
            return 1.5 * wdl_term + (aux_per * sw).mean()
        return 1.5 * wdl_term + aux_per.mean()
    per_sample = aux_per + 1.5 * wdl_kl_per
    if sample_w is not None:
        w = sample_w.float().clamp_min(1e-6)
        w = w / w.mean().clamp_min(1e-6)
        return (per_sample * w).mean()
    return per_sample.mean()


def _pack_dense_policy_top_k(dense: np.ndarray, top_k: int = 32) -> tuple[np.ndarray, np.ndarray]:
    n = int(dense.shape[0])
    k = max(1, min(int(top_k), POLICY_SIZE))
    part_idx = np.argpartition(dense, -k, axis=-1)[:, -k:]
    part_vals = np.take_along_axis(dense, part_idx, axis=-1)
    order = np.argsort(-part_vals, axis=-1)
    top_idx = np.take_along_axis(part_idx, order, axis=-1)
    top_vals = np.take_along_axis(part_vals, order, axis=-1).astype(np.float32, copy=False)
    top_vals = np.where(top_vals > 0.0, top_vals, 0.0)
    sums = top_vals.sum(axis=-1, keepdims=True)
    top_vals = np.where(sums > 1e-6, top_vals / np.maximum(sums, 1e-6), 0.0)
    top_idx = np.where(top_vals > 0.0, top_idx, 0)
    return top_idx.astype(np.int16), top_vals.astype(np.float16)


def _pad_sparse_width(
    idx: np.ndarray, prob: np.ndarray, target_k: int
) -> tuple[np.ndarray, np.ndarray]:
    cur_k = int(idx.shape[1])
    if cur_k == target_k:
        return idx, prob
    if cur_k > target_k:
        sub_idx = idx[:, :target_k]
        sub_prob = prob[:, :target_k].astype(np.float32)
        sums = sub_prob.sum(axis=-1, keepdims=True)
        sub_prob = np.where(sums > 1e-6, sub_prob / np.maximum(sums, 1e-6), 0.0)
        return sub_idx, sub_prob.astype(np.float16)
    pad = target_k - cur_k
    out_idx = np.pad(idx, ((0, 0), (0, pad)), mode="constant", constant_values=0)
    out_prob = np.pad(prob, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)
    return out_idx, out_prob


def _discover_shards(path: Path) -> list[Path]:
    if not path.is_dir():
        return [path]
    return sorted(path.glob("*.npz")) + sorted(path.glob("*_planes_bits.npy"))


def _load_single_npz_shard(
    shard: Path,
) -> tuple[
    tuple[str, np.ndarray, np.ndarray | None],
    np.ndarray,
    tuple[str, np.ndarray, np.ndarray | None],
    np.ndarray,
    np.ndarray,
]:
    if shard.name.endswith("_planes_bits.npy"):
        prefix = str(shard)[: -len("_planes_bits.npy")]
        bits_arr = np.asarray(np.load(shard), dtype=np.uint8)
        tail_arr = np.asarray(np.load(f"{prefix}_planes_tail.npy"), dtype=np.uint8)
        wdl_arr = np.asarray(np.load(f"{prefix}_wdl.npy"), dtype=np.float32)
        pol_idx = np.asarray(np.load(f"{prefix}_policy_idx.npy"), dtype=np.int16)
        pol_prob = np.asarray(np.load(f"{prefix}_policy_prob.npy"), dtype=np.float16)
        mlh_arr = np.asarray(np.load(f"{prefix}_mlh.npy"), dtype=np.float32)
        w_path = Path(f"{prefix}_weight.npy")
        w_arr = (
            np.asarray(np.load(w_path), dtype=np.float32)
            if w_path.is_file()
            else np.ones(int(bits_arr.shape[0]), dtype=np.float32)
        )
        return ("bitpacked", bits_arr, tail_arr), wdl_arr, ("sparse", pol_idx, pol_prob), mlh_arr, w_arr

    with np.load(shard) as data:
        if "planes_bits" in data and "planes_tail" in data:
            bits_arr = np.asarray(data["planes_bits"], dtype=np.uint8)
            tail_arr = np.asarray(data["planes_tail"], dtype=np.uint8)
            n_rows = int(bits_arr.shape[0])
            plane_entry = ("bitpacked", bits_arr, tail_arr)
        else:
            planes_arr = np.asarray(data["planes"], dtype=np.uint8)
            n_rows = int(planes_arr.shape[0])
            plane_entry = ("dense", planes_arr, None)
        wdl_arr = np.asarray(data["wdl"], dtype=np.float32)
        if "policy_idx" in data and "policy_prob" in data:
            pol_entry = (
                "sparse",
                np.asarray(data["policy_idx"], dtype=np.int16),
                np.asarray(data["policy_prob"], dtype=np.float16),
            )
        else:
            pol_raw = data["policy"]
            if pol_raw.ndim == 1:
                pol_entry = ("hard", np.asarray(pol_raw, dtype=np.int64), None)
            else:
                pol_entry = ("dense", np.asarray(pol_raw, dtype=np.float32), None)
        mlh_arr = np.asarray(data["mlh"], dtype=np.float32)
        if "weight" in data:
            w_arr = np.asarray(data["weight"], dtype=np.float32)
        else:
            w_arr = np.ones(n_rows, dtype=np.float32)
    return plane_entry, wdl_arr, pol_entry, mlh_arr, w_arr


def _open_mmap_npy_shard(
    shard: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    prefix = str(shard)[: -len("_planes_bits.npy")]
    bits_mm = np.load(shard, mmap_mode="r")
    tail_mm = np.load(f"{prefix}_planes_tail.npy", mmap_mode="r")
    wdl_mm = np.load(f"{prefix}_wdl.npy", mmap_mode="r")
    pol_idx_mm = np.load(f"{prefix}_policy_idx.npy", mmap_mode="r")
    pol_prob_mm = np.load(f"{prefix}_policy_prob.npy", mmap_mode="r")
    mlh_mm = np.load(f"{prefix}_mlh.npy", mmap_mode="r")
    w_path = Path(f"{prefix}_weight.npy")
    w_mm = np.load(w_path, mmap_mode="r") if w_path.is_file() else None
    return bits_mm, tail_mm, wdl_mm, pol_idx_mm, pol_prob_mm, mlh_mm, w_mm


class NpzShardDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Loads one or more .npz or Rust .npy shards with zero-copy mmap streaming for .npy shards."""

    _BIT_SHIFTS_CPU = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8)

    def __init__(self, path: Path | Sequence[Path], *, use_mmap: bool = True) -> None:
        if isinstance(path, Path):
            shard_paths = _discover_shards(path)
        else:
            shard_paths = list(path)
        if not shard_paths:
            raise FileNotFoundError(f"no .npz or *_planes_bits.npy shards found at {path}")

        self._planes_dense: torch.Tensor | None = None
        self._planes_bits: torch.Tensor | None = None
        self._planes_tail: torch.Tensor | None = None
        self._wdl: torch.Tensor | None = None
        self._policy: torch.Tensor | None = None
        self._policy_prob: torch.Tensor | None = None
        self._mlh: torch.Tensor | None = None
        self._weight: torch.Tensor | None = None
        self._bit_shifts_cache: dict[str, torch.Tensor] = {}

        self._is_mmap = False
        self._mmap_shards: list[
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray | None,
            ]
        ] = []
        self._shard_offsets = np.zeros(1, dtype=np.int64)
        self._sparse_k = 0
        self._bits_tail_shapes: tuple[tuple[int, ...], tuple[int, ...]] = ((108, 8), (4, 64))

        if use_mmap and all(sp.name.endswith("_planes_bits.npy") for sp in shard_paths):
            self._is_mmap = True
            offsets = [0]
            sparse_k = 0
            for sp in shard_paths:
                entry = _open_mmap_npy_shard(sp)
                n_rows = int(entry[0].shape[0])
                if n_rows <= 0:
                    continue
                self._mmap_shards.append(entry)
                offsets.append(offsets[-1] + n_rows)
                sparse_k = max(sparse_k, int(entry[3].shape[1]))
            self._shard_offsets = np.asarray(offsets, dtype=np.int64)
            self._n_samples = int(self._shard_offsets[-1])
            self._sparse_k = max(1, sparse_k)
            if self._mmap_shards:
                self._bits_tail_shapes = (
                    tuple(int(d) for d in self._mmap_shards[0][0].shape[1:]),
                    tuple(int(d) for d in self._mmap_shards[0][1].shape[1:]),
                )
            return

        raw_planes: list[tuple[str, np.ndarray, np.ndarray | None]] = []
        wdl_list: list[np.ndarray] = []
        pol_entries: list[tuple[str, np.ndarray, np.ndarray | None]] = []
        mlh_list: list[np.ndarray] = []
        weight_list: list[np.ndarray] = []

        if len(shard_paths) > 1:
            workers = min(16, max(1, (os.cpu_count() or 4) // 2), len(shard_paths))
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                loaded = list(ex.map(_load_single_npz_shard, shard_paths))
        else:
            loaded = [_load_single_npz_shard(shard_paths[0])]

        for plane_entry, wdl_arr, pol_entry, mlh_arr, w_arr in loaded:
            raw_planes.append(plane_entry)
            wdl_list.append(wdl_arr)
            pol_entries.append(pol_entry)
            mlh_list.append(mlh_arr)
            weight_list.append(w_arr)

        kinds = {k for k, _, _ in pol_entries}
        if kinds == {"hard"}:
            self._policy = torch.from_numpy(np.concatenate([a for _, a, _ in pol_entries], axis=0))
        elif kinds == {"dense"}:
            self._policy = torch.from_numpy(np.concatenate([a for _, a, _ in pol_entries], axis=0))
        else:
            # Unify any mixture of sparse, dense soft, and 1D hard shards into Top-K sparse soft
            # policy so soft MCTS/Lc0/self-play distributions are never collapsed to 1-hot argmax.
            sparse_widths = [int(a.shape[1]) for k, a, _ in pol_entries if k == "sparse"]
            target_k = max(sparse_widths) if sparse_widths else 32
            idx_list: list[np.ndarray] = []
            prob_list: list[np.ndarray] = []
            for kind, arr, prob_arr in pol_entries:
                if kind == "sparse":
                    assert prob_arr is not None
                    p_idx, p_prob = _pad_sparse_width(arr, prob_arr, target_k)
                elif kind == "dense":
                    p_idx, p_prob = _pack_dense_policy_top_k(arr, top_k=target_k)
                else:
                    n_rows = int(arr.shape[0])
                    p_idx = np.zeros((n_rows, target_k), dtype=np.int16)
                    p_prob = np.zeros((n_rows, target_k), dtype=np.float16)
                    p_idx[:, 0] = arr.astype(np.int16)
                    p_prob[:, 0] = np.float16(1.0)
                idx_list.append(p_idx)
                prob_list.append(p_prob)
            self._policy = torch.from_numpy(np.concatenate(idx_list, axis=0))
            self._policy_prob = torch.from_numpy(np.concatenate(prob_list, axis=0))

        plane_kinds = {k for k, _, _ in raw_planes}
        if plane_kinds == {"dense"}:
            self._planes_dense = torch.from_numpy(
                np.concatenate([a for _, a, _ in raw_planes], axis=0)
            )
            self._n_samples = int(self._planes_dense.shape[0])
        else:
            bits_list: list[np.ndarray] = []
            tail_list: list[np.ndarray] = []
            for kind, arr, tail_arr in raw_planes:
                if kind == "bitpacked":
                    assert tail_arr is not None
                    bits_list.append(arr)
                    tail_list.append(tail_arr)
                else:
                    bits_list.append(np.packbits(arr[:, :108, :], axis=-1, bitorder="big"))
                    tail_list.append(np.ascontiguousarray(arr[:, 108:, :]))
            self._planes_bits = torch.from_numpy(np.concatenate(bits_list, axis=0))
            self._planes_tail = torch.from_numpy(np.concatenate(tail_list, axis=0))
            self._n_samples = int(self._planes_bits.shape[0])

        self._wdl = torch.from_numpy(np.concatenate(wdl_list, axis=0))
        self._mlh = torch.from_numpy(np.concatenate(mlh_list, axis=0))
        self._weight = torch.from_numpy(np.concatenate(weight_list, axis=0))

    def _materialize_mmap(self) -> None:
        if not self._is_mmap or self._wdl is not None:
            return
        bits_list = [np.asarray(e[0], dtype=np.uint8) for e in self._mmap_shards]
        tail_list = [np.asarray(e[1], dtype=np.uint8) for e in self._mmap_shards]
        wdl_list = [np.asarray(e[2], dtype=np.float32) for e in self._mmap_shards]
        pidx_list: list[np.ndarray] = []
        pprob_list: list[np.ndarray] = []
        for e in self._mmap_shards:
            pi, pp = _pad_sparse_width(
                np.asarray(e[3], dtype=np.int16),
                np.asarray(e[4], dtype=np.float16),
                self._sparse_k,
            )
            pidx_list.append(pi)
            pprob_list.append(pp)
        mlh_list = [np.asarray(e[5], dtype=np.float32) for e in self._mmap_shards]
        w_list = [
            np.asarray(e[6], dtype=np.float32)
            if e[6] is not None
            else np.ones(int(e[0].shape[0]), dtype=np.float32)
            for e in self._mmap_shards
        ]
        self._planes_bits = torch.from_numpy(np.concatenate(bits_list, axis=0))
        self._planes_tail = torch.from_numpy(np.concatenate(tail_list, axis=0))
        self._wdl = torch.from_numpy(np.concatenate(wdl_list, axis=0))
        self._policy = torch.from_numpy(np.concatenate(pidx_list, axis=0))
        self._policy_prob = torch.from_numpy(np.concatenate(pprob_list, axis=0))
        self._mlh = torch.from_numpy(np.concatenate(mlh_list, axis=0))
        self._weight = torch.from_numpy(np.concatenate(w_list, axis=0))

    @property
    def planes_bits(self) -> torch.Tensor | None:
        if self._is_mmap and self._planes_bits is None:
            self._materialize_mmap()
        return self._planes_bits

    @property
    def planes_tail(self) -> torch.Tensor | None:
        if self._is_mmap and self._planes_tail is None:
            self._materialize_mmap()
        return self._planes_tail

    @property
    def wdl(self) -> torch.Tensor:
        if self._is_mmap and self._wdl is None:
            self._materialize_mmap()
        assert self._wdl is not None
        return self._wdl

    @property
    def policy(self) -> torch.Tensor:
        if self._is_mmap and self._policy is None:
            self._materialize_mmap()
        assert self._policy is not None
        return self._policy

    @property
    def policy_prob(self) -> torch.Tensor | None:
        if self._is_mmap and self._policy_prob is None:
            self._materialize_mmap()
        return self._policy_prob

    @property
    def mlh(self) -> torch.Tensor:
        if self._is_mmap and self._mlh is None:
            self._materialize_mmap()
        assert self._mlh is not None
        return self._mlh

    @property
    def weight(self) -> torch.Tensor:
        if self._is_mmap and self._weight is None:
            self._materialize_mmap()
        assert self._weight is not None
        return self._weight

    @property
    def planes(self) -> torch.Tensor:
        if self._planes_dense is not None:
            return self._planes_dense
        pb = self.planes_bits
        pt = self.planes_tail
        assert pb is not None and pt is not None
        unpacked = ((pb.unsqueeze(-1) >> self._BIT_SHIFTS_CPU) & 1).reshape(
            self._n_samples, 108, 64
        )
        return torch.cat((unpacked, pt), dim=1)

    def high_signal_mask(self, q_thresh: float) -> torch.Tensor:
        if not self._is_mmap:
            assert self._wdl is not None and self._weight is not None
            q_abs = (self._wdl[:, 0] - self._wdl[:, 2]).abs()
            return (q_abs <= q_thresh) | (self._weight > 1.0 + 1e-6)
        out = np.empty(self._n_samples, dtype=np.bool_)
        for i, entry in enumerate(self._mmap_shards):
            s0 = int(self._shard_offsets[i])
            s1 = int(self._shard_offsets[i + 1])
            wdl_sh = np.asarray(entry[2], dtype=np.float32)
            mask = np.abs(wdl_sh[:, 0] - wdl_sh[:, 2]) <= q_thresh
            if entry[6] is not None:
                mask |= np.asarray(entry[6], dtype=np.float32) > (1.0 + 1e-6)
            out[s0:s1] = mask
        return torch.from_numpy(out)

    def boost_indices(self) -> torch.Tensor:
        if not self._is_mmap:
            assert self._weight is not None
            return torch.nonzero(self._weight > 1.0 + 1e-6, as_tuple=False).squeeze(1)
        parts: list[np.ndarray] = []
        for i, entry in enumerate(self._mmap_shards):
            if entry[6] is None:
                continue
            loc = np.flatnonzero(np.asarray(entry[6], dtype=np.float32) > (1.0 + 1e-6))
            if loc.size > 0:
                parts.append(loc.astype(np.int64) + int(self._shard_offsets[i]))
        if not parts:
            return torch.empty(0, dtype=torch.long)
        return torch.from_numpy(np.concatenate(parts, axis=0))

    def _ensure_slot_buf(
        self,
        slot: dict[str, torch.Tensor],
        key: str,
        shape_tail: tuple[int, ...],
        dtype: torch.dtype,
        bsz: int,
        cap: int,
        pin_memory: bool,
    ) -> torch.Tensor:
        buf = slot.get(key)
        if (
            buf is None
            or buf.dtype != dtype
            or tuple(buf.shape[1:]) != shape_tail
            or buf.shape[0] < bsz
        ):
            alloc_rows = max(cap, bsz)
            buf = torch.empty((alloc_rows, *shape_tail), dtype=dtype, pin_memory=pin_memory)
            slot[key] = buf
        return buf[:bsz]

    def gather_into_slot(
        self,
        idx: torch.Tensor,
        slot: dict[str, torch.Tensor],
        *,
        cap: int,
        pin_memory: bool = True,
    ) -> dict[str, torch.Tensor | None]:
        bsz = int(idx.shape[0])
        if not self._is_mmap:
            assert self._wdl is not None and self._policy is not None
            assert self._mlh is not None and self._weight is not None

            def _sel(key: str, src: torch.Tensor) -> torch.Tensor:
                view = self._ensure_slot_buf(
                    slot, key, tuple(src.shape[1:]), src.dtype, bsz, cap, pin_memory
                )
                torch.index_select(src, 0, idx, out=view)
                return view

            out: dict[str, torch.Tensor | None] = {
                "wdl": _sel("wdl", self._wdl),
                "policy": _sel("policy", self._policy),
                "mlh": _sel("mlh", self._mlh),
                "weight": _sel("weight", self._weight),
                "policy_prob": (
                    _sel("policy_prob", self._policy_prob)
                    if self._policy_prob is not None
                    else None
                ),
                "planes_dense": None,
                "planes_bits": None,
                "planes_tail": None,
            }
            if self._planes_dense is not None:
                out["planes_dense"] = _sel("planes_dense", self._planes_dense)
            else:
                assert self._planes_bits is not None and self._planes_tail is not None
                out["planes_bits"] = _sel("planes_bits", self._planes_bits)
                out["planes_tail"] = _sel("planes_tail", self._planes_tail)
            return out

        bits_tail, tail_shape = self._bits_tail_shapes
        bits_v = self._ensure_slot_buf(slot, "planes_bits", bits_tail, torch.uint8, bsz, cap, pin_memory)
        tail_v = self._ensure_slot_buf(slot, "planes_tail", tail_shape, torch.uint8, bsz, cap, pin_memory)
        wdl_v = self._ensure_slot_buf(slot, "wdl", (3,), torch.float32, bsz, cap, pin_memory)
        pol_v = self._ensure_slot_buf(slot, "policy", (self._sparse_k,), torch.int16, bsz, cap, pin_memory)
        prob_v = self._ensure_slot_buf(slot, "policy_prob", (self._sparse_k,), torch.float16, bsz, cap, pin_memory)
        mlh_v = self._ensure_slot_buf(slot, "mlh", (), torch.float32, bsz, cap, pin_memory)
        wt_v = self._ensure_slot_buf(slot, "weight", (), torch.float32, bsz, cap, pin_memory)

        bits_np = bits_v.numpy()
        tail_np = tail_v.numpy()
        wdl_np = wdl_v.numpy()
        pol_np = pol_v.numpy()
        prob_np = prob_v.numpy()
        mlh_np = mlh_v.numpy()
        wt_np = wt_v.numpy()

        idx_np = idx.numpy()
        shard_ids = np.searchsorted(self._shard_offsets, idx_np, side="right") - 1
        local_ids = idx_np - self._shard_offsets[shard_ids]
        order = np.argsort(shard_ids, kind="mergesort")
        s_sorted = shard_ids[order]
        cuts = np.flatnonzero(np.diff(s_sorted)) + 1
        starts = np.concatenate(([0], cuts))
        ends = np.concatenate((cuts, [bsz]))

        for st, en in zip(starts.tolist(), ends.tolist(), strict=True):
            sid = int(s_sorted[st])
            pos = order[st:en]
            loc = local_ids[pos]
            b_mm, t_mm, wdl_mm, pi_mm, pp_mm, m_mm, wt_mm = self._mmap_shards[sid]
            bits_np[pos] = b_mm[loc]
            tail_np[pos] = t_mm[loc]
            wdl_np[pos] = wdl_mm[loc]
            k_sh = int(pi_mm.shape[1])
            if k_sh == self._sparse_k:
                pol_np[pos] = pi_mm[loc]
                prob_np[pos] = pp_mm[loc]
            else:
                pol_np[pos, :k_sh] = pi_mm[loc]
                pol_np[pos, k_sh:] = 0
                prob_np[pos, :k_sh] = pp_mm[loc]
                prob_np[pos, k_sh:] = 0
            mlh_np[pos] = m_mm[loc]
            if wt_mm is not None:
                wt_np[pos] = wt_mm[loc]
            else:
                wt_np[pos] = 1.0

        return {
            "wdl": wdl_v,
            "policy": pol_v,
            "policy_prob": prob_v,
            "mlh": mlh_v,
            "weight": wt_v,
            "planes_dense": None,
            "planes_bits": bits_v,
            "planes_tail": tail_v,
        }

    def unpack_device_planes(
        self,
        bits: torch.Tensor,
        tail: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        dev_key = str(bits.device)
        shifts = self._bit_shifts_cache.get(dev_key)
        if shifts is None:
            shifts = self._BIT_SHIFTS_CPU.to(bits.device)
            self._bit_shifts_cache[dev_key] = shifts
        bsz = int(bits.shape[0])
        unpacked = ((bits.unsqueeze(-1) >> shifts) & 1).reshape(bsz, 108, 64).to(dtype=out_dtype)
        return torch.cat((unpacked, tail.to(dtype=out_dtype)), dim=1)

    def fetch_planes(
        self,
        idx: torch.Tensor,
        device: torch.device | str,
        *,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if self._planes_dense is not None:
            return self._planes_dense[idx].to(device, dtype=out_dtype, non_blocking=True)
        if self._is_mmap:
            gathered = self.gather_into_slot(idx, {}, cap=int(idx.shape[0]), pin_memory=False)
            bits_t = gathered["planes_bits"]
            tail_t = gathered["planes_tail"]
            assert bits_t is not None and tail_t is not None
            return self.unpack_device_planes(
                bits_t.to(device, non_blocking=True),
                tail_t.to(device, non_blocking=True),
                out_dtype=out_dtype,
            )
        assert self._planes_bits is not None and self._planes_tail is not None
        bits = self._planes_bits[idx].to(device, non_blocking=True)
        tail = self._planes_tail[idx].to(device, non_blocking=True)
        return self.unpack_device_planes(bits, tail, out_dtype=out_dtype)

    def fetch_batch(
        self,
        idx: torch.Tensor,
        device: torch.device | str,
        *,
        plane_dtype: torch.dtype = torch.float32,
        slot: dict[str, torch.Tensor] | None = None,
    ) -> TrainingBatch:
        use_slot = slot if slot is not None else {}
        g = self.gather_into_slot(idx, use_slot, cap=int(idx.shape[0]), pin_memory=False)
        if g["planes_dense"] is not None:
            planes_d = g["planes_dense"].to(device, dtype=plane_dtype, non_blocking=True)
        else:
            bits_h = g["planes_bits"]
            tail_h = g["planes_tail"]
            assert bits_h is not None and tail_h is not None
            planes_d = self.unpack_device_planes(
                bits_h.to(device, non_blocking=True),
                tail_h.to(device, non_blocking=True),
                out_dtype=plane_dtype,
            )
        wdl_h = g["wdl"]
        pol_h = g["policy"]
        mlh_h = g["mlh"]
        wt_h = g["weight"]
        prob_h = g["policy_prob"]
        assert wdl_h is not None and pol_h is not None and mlh_h is not None and wt_h is not None
        return TrainingBatch(
            planes=planes_d,
            wdl=wdl_h.to(device, non_blocking=True),
            policy=pol_h.to(device, non_blocking=True),
            mlh=mlh_h.to(device, non_blocking=True),
            weight=wt_h.to(device, non_blocking=True),
            policy_prob=prob_h.to(device, non_blocking=True) if prob_h is not None else None,
        )

    def __len__(self) -> int:
        return self._n_samples

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._is_mmap:
            sid = int(np.searchsorted(self._shard_offsets, idx, side="right") - 1)
            loc = idx - int(self._shard_offsets[sid])
            b_mm, t_mm, wdl_mm, pi_mm, _, m_mm, wt_mm = self._mmap_shards[sid]
            b_t = torch.from_numpy(np.array(b_mm[loc], dtype=np.uint8, copy=True))
            t_t = torch.from_numpy(np.array(t_mm[loc], dtype=np.uint8, copy=True))
            u = ((b_t.unsqueeze(-1) >> self._BIT_SHIFTS_CPU) & 1).reshape(108, 64)
            p = torch.cat((u, t_t), dim=0)
            wdl_t = torch.from_numpy(np.array(wdl_mm[loc], dtype=np.float32, copy=True))
            pol_arr = np.zeros(self._sparse_k, dtype=np.int16)
            k_sh = int(pi_mm.shape[1])
            pol_arr[:k_sh] = pi_mm[loc]
            pol_t = torch.from_numpy(pol_arr)
            mlh_t = torch.tensor(float(m_mm[loc]), dtype=torch.float32)
            wt_t = torch.tensor(float(wt_mm[loc]) if wt_mm is not None else 1.0, dtype=torch.float32)
            return p, wdl_t, pol_t, mlh_t, wt_t
        if self._planes_dense is not None:
            p = self._planes_dense[idx]
        else:
            assert self._planes_bits is not None and self._planes_tail is not None
            u = ((self._planes_bits[idx].unsqueeze(-1) >> self._BIT_SHIFTS_CPU) & 1).reshape(108, 64)
            p = torch.cat((u, self._planes_tail[idx]), dim=0)
        assert self._wdl is not None and self._policy is not None
        assert self._mlh is not None and self._weight is not None
        return (
            p,
            self._wdl[idx],
            self._policy[idx],
            self._mlh[idx],
            self._weight[idx],
        )


def _build_window_perm(
    dataset: NpzShardDataset,
    perm_gen: torch.Generator,
    *,
    decided_keep_prob: float = 1.0,
    decided_q_thresh: float = 0.96,
    weight_boost: float = 1.0,
) -> torch.Tensor:
    n_total = len(dataset)
    if n_total == 0:
        return torch.arange(0, dtype=torch.long)
    if decided_keep_prob >= 1.0 - 1e-6:
        keep_idx = torch.arange(n_total, dtype=torch.long)
    else:
        high_signal = dataset.high_signal_mask(decided_q_thresh)
        if bool(high_signal.all()):
            keep_idx = torch.arange(n_total, dtype=torch.long)
        else:
            keep_rand = torch.rand((n_total,), generator=perm_gen) < decided_keep_prob
            keep_idx = torch.nonzero(high_signal | keep_rand, as_tuple=False).squeeze(1)
            if int(keep_idx.numel()) == 0:
                keep_idx = torch.arange(n_total, dtype=torch.long)

    if weight_boost > 1.0 + 1e-6:
        boost_idx = dataset.boost_indices()
        if int(boost_idx.numel()) > 0:
            extra_parts: list[torch.Tensor] = [keep_idx]
            extra = weight_boost - 1.0
            full_repeats = int(extra)
            frac = extra - float(full_repeats)
            for _ in range(full_repeats):
                extra_parts.append(boost_idx)
            if frac > 1e-6:
                frac_mask = torch.rand((int(boost_idx.numel()),), generator=perm_gen) < frac
                frac_idx = boost_idx[frac_mask]
                if int(frac_idx.numel()) > 0:
                    extra_parts.append(frac_idx)
            keep_idx = torch.cat(extra_parts, dim=0)

    order = torch.randperm(int(keep_idx.numel()), generator=perm_gen)
    return keep_idx[order]


def _load_window_state(
    window_paths: Sequence[Path],
    window_seed: int,
    *,
    decided_keep_prob: float,
    decided_q_thresh: float,
    weight_boost: float = 1.0,
) -> tuple[NpzShardDataset, torch.Tensor]:
    ds = NpzShardDataset(window_paths)
    gen = torch.Generator(device="cpu").manual_seed(window_seed)
    perm = _build_window_perm(
        ds,
        gen,
        decided_keep_prob=decided_keep_prob,
        decided_q_thresh=decided_q_thresh,
        weight_boost=weight_boost,
    )
    return ds, perm


_TORCHAO_FP8_SKIP = ("input_proj", "value_head", "policy_head", "smolgen_", "tier2_lora")


def _should_use_torchao_fp8(mod: torch.nn.Module, fqn: str) -> bool:
    """Select token-level trunk Linear layers safe for torchao dynamic FP8 (_scaled_mm M % 16 == 0)."""
    if not isinstance(mod, torch.nn.Linear):
        return False
    if any(tok in fqn for tok in _TORCHAO_FP8_SKIP):
        return False
    return (
        min(mod.in_features, mod.out_features) >= 128
        and mod.in_features % 16 == 0
        and mod.out_features % 16 == 0
    )


def _unwrap_fp8_linear_inplace(root: torch.nn.Module) -> int:
    """Replace wrapped FP8 Linear layers back with plain nn.Linear keeping identical Parameter objects."""
    replaced = 0
    for name, child in list(root.named_children()):
        if (
            isinstance(child, torch.nn.Linear)
            and type(child) is not torch.nn.Linear
            and not isinstance(child, QatLinear)
        ):
            has_bias = child.bias is not None
            plain = torch.nn.Linear(
                child.in_features,
                child.out_features,
                bias=has_bias,
                device=child.weight.device,
                dtype=child.weight.dtype,
            )
            plain.weight = child.weight
            if has_bias:
                plain.bias = child.bias
            setattr(root, name, plain)
            replaced += 1
        else:
            replaced += _unwrap_fp8_linear_inplace(child)
    return replaced


def _to_sparse_policy(
    policy: torch.Tensor,
    policy_prob: torch.Tensor | None,
    target_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if policy_prob is not None:
        cur_k = int(policy.shape[1])
        if cur_k == target_k:
            return policy.to(dtype=torch.int16), policy_prob.to(dtype=torch.float16)
        if cur_k > target_k:
            sub_idx = policy[:, :target_k].to(dtype=torch.int16)
            sub_prob = policy_prob[:, :target_k].float()
            sums = sub_prob.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            return sub_idx, (sub_prob / sums).to(dtype=torch.float16)
        pad = target_k - cur_k
        return (
            F.pad(policy.to(dtype=torch.int16), (0, pad), value=0),
            F.pad(policy_prob.to(dtype=torch.float16), (0, pad), value=0.0),
        )
    if policy.ndim == 1:
        bsz = int(policy.shape[0])
        p_idx = torch.zeros((bsz, target_k), dtype=torch.int16, device=policy.device)
        p_prob = torch.zeros((bsz, target_k), dtype=torch.float16, device=policy.device)
        p_idx[:, 0] = policy.to(dtype=torch.int16)
        p_prob[:, 0] = 1.0
        return p_idx, p_prob
    top_vals, top_idx = torch.topk(policy.float(), k=min(target_k, int(policy.shape[1])), dim=-1)
    top_vals = top_vals.clamp_min(0.0)
    sums = top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    top_vals = top_vals / sums
    if top_idx.shape[1] < target_k:
        pad = target_k - int(top_idx.shape[1])
        top_idx = F.pad(top_idx, (0, pad), value=0)
        top_vals = F.pad(top_vals, (0, pad), value=0.0)
    return top_idx.to(dtype=torch.int16), top_vals.to(dtype=torch.float16)


def _concat_training_batches(
    main_batch: TrainingBatch,
    anchor_batch: TrainingBatch,
    *,
    cap_anchor_weight: bool = False,
) -> TrainingBatch:
    """Concatenate primary and anchor batches while unifying mixed policy representations."""
    a_weight = anchor_batch.weight.clamp_max(1.0) if cap_anchor_weight else anchor_batch.weight
    if (
        main_batch.policy_prob is None
        and anchor_batch.policy_prob is None
        and main_batch.policy.ndim == anchor_batch.policy.ndim
    ):
        pol = torch.cat((main_batch.policy, anchor_batch.policy), dim=0)
        pol_prob: torch.Tensor | None = None
    else:
        widths = [
            int(b.policy.shape[1])
            for b in (main_batch, anchor_batch)
            if b.policy_prob is not None
        ]
        target_k = max(widths) if widths else 32
        m_idx, m_prob = _to_sparse_policy(main_batch.policy, main_batch.policy_prob, target_k)
        a_idx, a_prob = _to_sparse_policy(anchor_batch.policy, anchor_batch.policy_prob, target_k)
        pol = torch.cat((m_idx, a_idx), dim=0)
        pol_prob = torch.cat((m_prob, a_prob), dim=0)
    return TrainingBatch(
        planes=torch.cat((main_batch.planes, anchor_batch.planes), dim=0),
        wdl=torch.cat((main_batch.wdl, anchor_batch.wdl), dim=0),
        policy=pol,
        mlh=torch.cat((main_batch.mlh, anchor_batch.mlh), dim=0),
        weight=torch.cat((main_batch.weight, a_weight), dim=0),
        policy_prob=pol_prob,
    )


class _CudaBatchPrefetcher:
    """Two-slot pinned-memory CUDA batch prefetcher with async shard-window preloading."""

    def __init__(
        self,
        *,
        device: torch.device,
        batch_size: int,
        use_bf16: bool,
        base_shards: list[Path],
        priority_shards: list[Path],
        max_ram_shards: int,
        initial_dataset: NpzShardDataset,
        initial_perm: torch.Tensor,
        shard_cursor: int,
        shard_rng: np.random.Generator,
        perm_gen: torch.Generator,
        decided_keep_prob: float,
        decided_q_thresh: float,
        weight_boost: float = 1.0,
        anchor_shards: list[Path] | None = None,
        anchor_max_ram_shards: int = 0,
        anchor_batch_size: int = 0,
        initial_anchor_dataset: NpzShardDataset | None = None,
        initial_anchor_perm: torch.Tensor | None = None,
        anchor_shard_cursor: int = 0,
        anchor_shard_rng: np.random.Generator | None = None,
        anchor_perm_gen: torch.Generator | None = None,
    ) -> None:
        self._device = device
        self._batch_size = batch_size
        self._anchor_bs = max(0, min(batch_size - 1, int(anchor_batch_size)))
        self._main_bs = batch_size - self._anchor_bs
        self._plane_dtype = torch.bfloat16 if use_bf16 else torch.float32
        self._base_shards = base_shards
        self._priority_shards = priority_shards
        self._max_ram_shards = max_ram_shards
        self._dataset = initial_dataset
        self._perm = initial_perm
        self._cursor = 0
        self._shard_cursor = shard_cursor
        self._shard_rng = shard_rng
        self._perm_gen = perm_gen
        self._decided_keep_prob = decided_keep_prob
        self._decided_q_thresh = decided_q_thresh
        self._weight_boost = weight_boost
        self._sampling_lock = threading.Lock()
        self._resample_pending = False

        self._anchor_shards = list(anchor_shards) if anchor_shards else []
        self._anchor_max_ram_shards = int(anchor_max_ram_shards)
        self._anchor_dataset = initial_anchor_dataset
        self._anchor_perm = initial_anchor_perm
        self._anchor_cursor = 0
        self._anchor_shard_cursor = int(anchor_shard_cursor)
        self._anchor_shard_rng = anchor_shard_rng
        self._anchor_perm_gen = anchor_perm_gen

        self._stream = torch.cuda.Stream(device=device)
        self._num_slots = 3
        self._slot_cursor = 0
        self._pin_slots: list[dict[str, torch.Tensor]] = [{} for _ in range(self._num_slots)]
        self._anchor_pin_slots: list[dict[str, torch.Tensor]] = [{} for _ in range(self._num_slots)]
        self._slot_copy_events: list[torch.cuda.Event | None] = [None] * self._num_slots
        self._queue: queue.Queue[
            tuple[TrainingBatch | BaseException, torch.cuda.Event | None]
        ] = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._window_ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._next_window_fut: (
            concurrent.futures.Future[tuple[NpzShardDataset, torch.Tensor]] | None
        ) = None
        self._thread = threading.Thread(target=self._run, name="finn-cuda-prefetch", daemon=True)
        self._thread.start()

    def set_sampling(
        self,
        *,
        decided_keep_prob: float | None = None,
        weight_boost: float | None = None,
    ) -> None:
        with self._sampling_lock:
            if decided_keep_prob is not None:
                self._decided_keep_prob = float(decided_keep_prob)
            if weight_boost is not None:
                self._weight_boost = float(weight_boost)
            self._resample_pending = True

    def _next_window_paths(self) -> list[Path]:
        if not self._base_shards:
            return list(self._priority_shards)
        win_sz = self._max_ram_shards if self._max_ram_shards > 0 else len(self._base_shards)
        if self._priority_shards and self._max_ram_shards > 0:
            prio_cap = min(len(self._priority_shards), max(1, self._max_ram_shards // 3))
            base_cap = max(1, win_sz - prio_cap)
        else:
            prio_cap = len(self._priority_shards)
            base_cap = win_sz
        if self._shard_cursor >= len(self._base_shards):
            self._shard_rng.shuffle(self._base_shards)
            self._shard_cursor = 0
        window = list(self._base_shards[self._shard_cursor : self._shard_cursor + base_cap])
        self._shard_cursor += len(window)
        if self._priority_shards and prio_cap > 0:
            if prio_cap >= len(self._priority_shards):
                window.extend(self._priority_shards)
            else:
                pick = self._shard_rng.choice(
                    len(self._priority_shards), size=prio_cap, replace=False
                )
                for idx in pick:
                    window.append(self._priority_shards[int(idx)])
        return window

    def _next_anchor_window_paths(self) -> list[Path]:
        assert self._anchor_shard_rng is not None
        win_sz = (
            self._anchor_max_ram_shards
            if self._anchor_max_ram_shards > 0
            else len(self._anchor_shards)
        )
        if self._anchor_shard_cursor >= len(self._anchor_shards):
            self._anchor_shard_rng.shuffle(self._anchor_shards)
            self._anchor_shard_cursor = 0
        window = list(
            self._anchor_shards[self._anchor_shard_cursor : self._anchor_shard_cursor + win_sz]
        )
        self._anchor_shard_cursor += len(window)
        return window

    def _put_item(
        self, item: tuple[TrainingBatch | BaseException, torch.cuda.Event | None]
    ) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _stage_to_device(
        self,
        ds: NpzShardDataset,
        g: dict[str, torch.Tensor | None],
    ) -> TrainingBatch:
        wdl_h = g["wdl"]
        pol_h = g["policy"]
        mlh_h = g["mlh"]
        weight_h = g["weight"]
        pol_prob_h = g["policy_prob"]
        dense_h = g["planes_dense"]
        bits_h = g["planes_bits"]
        tail_h = g["planes_tail"]
        assert wdl_h is not None and pol_h is not None and mlh_h is not None and weight_h is not None
        if dense_h is not None:
            planes_d = dense_h.to(self._device, dtype=self._plane_dtype, non_blocking=True)
        else:
            assert bits_h is not None and tail_h is not None
            bits_d = bits_h.to(self._device, non_blocking=True)
            tail_d = tail_h.to(self._device, non_blocking=True)
            planes_d = ds.unpack_device_planes(bits_d, tail_d, out_dtype=self._plane_dtype)
        return TrainingBatch(
            planes=planes_d,
            wdl=wdl_h.to(self._device, non_blocking=True),
            policy=pol_h.to(self._device, non_blocking=True),
            mlh=mlh_h.to(self._device, non_blocking=True),
            weight=weight_h.to(self._device, non_blocking=True),
            policy_prob=(
                pol_prob_h.to(self._device, non_blocking=True)
                if pol_prob_h is not None
                else None
            ),
        )

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                with self._sampling_lock:
                    cur_keep = self._decided_keep_prob
                    cur_boost = self._weight_boost
                    need_resample = self._resample_pending
                    self._resample_pending = False

                if need_resample:
                    self._perm = _build_window_perm(
                        self._dataset,
                        self._perm_gen,
                        decided_keep_prob=cur_keep,
                        decided_q_thresh=self._decided_q_thresh,
                        weight_boost=cur_boost,
                    )
                    self._cursor = 0
                    if self._next_window_fut is not None:
                        self._next_window_fut.cancel()
                        self._next_window_fut = None

                n_perm = int(self._perm.numel())
                exhausted = self._cursor >= n_perm or (
                    n_perm >= self._main_bs and self._cursor + self._main_bs > n_perm
                )
                if exhausted:
                    if self._base_shards:
                        if self._next_window_fut is not None:
                            self._dataset, self._perm = self._next_window_fut.result()
                            self._next_window_fut = None
                        else:
                            win_paths = self._next_window_paths()
                            w_seed = int(self._shard_rng.integers(0, 2**31 - 1))
                            self._dataset, self._perm = _load_window_state(
                                win_paths,
                                w_seed,
                                decided_keep_prob=cur_keep,
                                decided_q_thresh=self._decided_q_thresh,
                                weight_boost=cur_boost,
                            )
                    else:
                        self._perm = _build_window_perm(
                            self._dataset,
                            self._perm_gen,
                            decided_keep_prob=cur_keep,
                            decided_q_thresh=self._decided_q_thresh,
                            weight_boost=cur_boost,
                        )
                    self._cursor = 0
                    n_perm = int(self._perm.numel())

                if (
                    self._base_shards
                    and self._next_window_fut is None
                    and self._cursor >= int(0.7 * n_perm)
                ):
                    win_paths = self._next_window_paths()
                    w_seed = int(self._shard_rng.integers(0, 2**31 - 1))
                    self._next_window_fut = self._window_ex.submit(
                        _load_window_state,
                        win_paths,
                        w_seed,
                        decided_keep_prob=cur_keep,
                        decided_q_thresh=self._decided_q_thresh,
                        weight_boost=cur_boost,
                    )

                end = min(n_perm, self._cursor + self._main_bs)
                idx = self._perm[self._cursor : end]
                self._cursor = end

                anchor_idx: torch.Tensor | None = None
                if self._anchor_bs > 0 and self._anchor_dataset is not None and self._anchor_perm is not None:
                    a_n = int(self._anchor_perm.numel())
                    a_exhausted = self._anchor_cursor >= a_n or (
                        a_n >= self._anchor_bs and self._anchor_cursor + self._anchor_bs > a_n
                    )
                    if a_exhausted:
                        if self._anchor_shards and self._anchor_max_ram_shards > 0 and len(self._anchor_shards) > self._anchor_max_ram_shards:
                            assert self._anchor_shard_rng is not None
                            a_paths = self._next_anchor_window_paths()
                            a_seed = int(self._anchor_shard_rng.integers(0, 2**31 - 1))
                            self._anchor_dataset, self._anchor_perm = _load_window_state(
                                a_paths,
                                a_seed,
                                decided_keep_prob=1.0,
                                decided_q_thresh=self._decided_q_thresh,
                                weight_boost=1.0,
                            )
                        else:
                            assert self._anchor_perm_gen is not None
                            self._anchor_perm = _build_window_perm(
                                self._anchor_dataset,
                                self._anchor_perm_gen,
                                decided_keep_prob=1.0,
                                decided_q_thresh=self._decided_q_thresh,
                                weight_boost=1.0,
                            )
                        self._anchor_cursor = 0
                        a_n = int(self._anchor_perm.numel())
                    a_end = min(a_n, self._anchor_cursor + self._anchor_bs)
                    anchor_idx = self._anchor_perm[self._anchor_cursor : a_end]
                    self._anchor_cursor = a_end

                slot_id = self._slot_cursor
                self._slot_cursor = (slot_id + 1) % self._num_slots
                prev_copy_ev = self._slot_copy_events[slot_id]
                if prev_copy_ev is not None:
                    prev_copy_ev.synchronize()
                slot = self._pin_slots[slot_id]

                ds = self._dataset
                g = ds.gather_into_slot(idx, slot, cap=self._main_bs, pin_memory=True)
                a_g: dict[str, torch.Tensor | None] | None = None
                if anchor_idx is not None and self._anchor_dataset is not None:
                    a_g = self._anchor_dataset.gather_into_slot(
                        anchor_idx,
                        self._anchor_pin_slots[slot_id],
                        cap=self._anchor_bs,
                        pin_memory=True,
                    )

                with torch.cuda.stream(self._stream):
                    batch = self._stage_to_device(ds, g)
                    if a_g is not None and self._anchor_dataset is not None:
                        anchor_batch = self._stage_to_device(self._anchor_dataset, a_g)
                        batch = _concat_training_batches(
                            batch,
                            anchor_batch,
                            cap_anchor_weight=(cur_boost > 1.0 + 1e-6),
                        )
                    ev = torch.cuda.Event()
                    ev.record(self._stream)
                    self._slot_copy_events[slot_id] = ev

                if not self._put_item((batch, ev)):
                    break
        except BaseException as exc:
            self._put_item((exc, None))

    def next_batch(self) -> TrainingBatch:
        item, ready_ev = self._queue.get()
        if ready_ev is None:
            assert isinstance(item, BaseException)
            raise item
        assert isinstance(item, TrainingBatch)
        cur_stream = torch.cuda.current_stream(self._device)
        cur_stream.wait_event(ready_ev)
        item.planes.record_stream(cur_stream)
        item.wdl.record_stream(cur_stream)
        item.policy.record_stream(cur_stream)
        item.mlh.record_stream(cur_stream)
        item.weight.record_stream(cur_stream)
        if item.policy_prob is not None:
            item.policy_prob.record_stream(cur_stream)
        return item

    def close(self) -> None:
        self._stop.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._window_ex.shutdown(wait=False)


def make_synthetic_batch(
    batch_size: int,
    seed: int = 0,
    device: torch.device | str = "cpu",
    soft_policy: bool = False,
) -> TrainingBatch:
    """Create a deterministic synthetic training batch for smoke runs and unit tests."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    planes = torch.bernoulli(torch.full((batch_size, 112, 64), 0.12), generator=gen)
    wdl_logits = torch.randn((batch_size, 3), generator=gen)
    wdl = F.softmax(wdl_logits, dim=-1)
    if soft_policy:
        policy = F.softmax(torch.randn((batch_size, POLICY_SIZE), generator=gen), dim=-1)
    else:
        policy = torch.randint(0, POLICY_SIZE, (batch_size,), generator=gen, dtype=torch.long)
    mlh = torch.rand((batch_size,), generator=gen) * 60.0 + 4.0
    weight = torch.ones((batch_size,), dtype=torch.float32)
    return TrainingBatch(planes=planes, wdl=wdl, policy=policy, mlh=mlh, weight=weight).to(device)


def cosine_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_ratio: float = 0.1,
) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_frac: float = 0.15,
    min_ratio: float = 0.05,
    decay_style: str = "cosine",
) -> float:
    """Warmup-Stable-Decay multiplier supporting cosine and 1-sqrt(p) cooldown schedules."""
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if decay_frac <= 0.0:
        return 1.0
    decay_steps = max(1, int(round(total_steps * min(1.0, decay_frac))))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return 1.0
    progress = (step - decay_start) / max(1, total_steps - decay_start)
    progress = min(1.0, max(0.0, progress))
    if decay_style == "sqrt":
        return min_ratio + (1.0 - min_ratio) * (1.0 - math.sqrt(progress))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def _config_from_name(
    name: str,
    *,
    ffn_type: str = "swiglu",
    tier2_lora_rank: int = 0,
) -> LoopedSmolgenConfig:
    if name == "frontier":
        base = LoopedSmolgenConfig.frontier()
    elif name in ("mid60", "looped_mid60"):
        base = LoopedSmolgenConfig.mid60()
    elif name in ("looped_ld45m", "ld45m"):
        base = LoopedSmolgenConfig.looped_ld45m()
    elif name == "looped_deep":
        base = LoopedSmolgenConfig.looped_deep()
    elif name == "medium":
        base = LoopedSmolgenConfig.medium()
    else:
        base = LoopedSmolgenConfig.micro()
    if ffn_type != base.ffn_type or tier2_lora_rank != base.tier2_lora_rank:
        return replace(base, ffn_type=ffn_type, tier2_lora_rank=int(tier2_lora_rank))
    return base


def _detect_ddp_env() -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return rank, local_rank, world_size


def train_stage1(
    cfg: LoopedSmolgenConfig,
    *,
    data_path: Path | None = None,
    anchor_data_path: Path | None = None,
    anchor_frac: float = 0.0,
    smoke: bool = False,
    steps: int = 20,
    batch_size: int = 16,
    lr: float = 3e-3,
    adamw_lr: float = 3e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    warmup_steps: int = 4,
    lr_schedule: str = "cosine",
    decay_frac: float = 0.15,
    wsd_decay_style: str = "cosine",
    tier2_start_step: int = 0,
    tier2_prob: float = 1.0,
    split_tier2_frac: float = 1.0,
    decided_keep_prob: float = 1.0,
    decided_q_thresh: float = 0.96,
    cooldown_decided_keep: float | None = None,
    cooldown_weight_boost: float = 1.0,
    cooldown_unweighted_wdl: bool | None = None,
    hard_mine_gamma: float = 0.0,
    qat_start_step: int | None = None,
    loss_cfg: LossConfig = LossConfig(),
    output_finn: Path | None = None,
    quant_mode: str = "int8",
    resume_ckpt: Path | None = None,
    init_finn: Path | None = None,
    save_ckpt: Path | None = None,
    save_predecay_ckpt: Path | None = None,
    save_every: int = 0,
    max_ram_shards: int = 0,
    log_every: int = 0,
    compile_model: bool = False,
    compile_mode: str = "default",
    use_flex_attn: bool = False,
    zero_history_init: bool = False,
    symmetric_stm: bool = False,
    ema_decay: float = 0.0,
    ema_every: int = 1,
    use_fp8: bool = False,
    fp8_backend: str = "native",
    fp8_bf16_cooldown: bool = False,
    normuon_beta2: float = 0.0,
    polar_express: bool = True,
    qk_clip_max: float = 0.0,
    optimistic_policy_alpha: float = 0.0,
    optimistic_policy_temp: float = 0.25,
    tier2_amortize_weight: float = 0.0,
    teacher_ckpt: Path | None = None,
    teacher_finn: Path | None = None,
    teacher_config: str = "frontier",
    distill_alpha: float = 0.0,
    distill_temp: float = 1.5,
    seed: int = 42,
) -> dict[str, float]:
    """Run Stage-1 transformer training with Tier-1->Tier-2 handoff, MuonAdamW, optional QAT/FP8, and DDP."""
    if not smoke and data_path is None:
        raise ValueError("pass either data_path or smoke=True")
    if fp8_backend not in ("native", "torchao"):
        raise ValueError(f"unsupported fp8_backend {fp8_backend!r}; choose 'native' or 'torchao'")
    if teacher_ckpt is not None and teacher_finn is not None:
        raise ValueError("pass at most one of teacher_ckpt or teacher_finn")
    if not (0.0 <= float(anchor_frac) < 1.0):
        raise ValueError(f"anchor_frac must be in [0, 1), got {anchor_frac}")
    if lr_schedule == "wsd_sqrt":
        lr_schedule = "wsd"
        wsd_decay_style = "sqrt"

    rank, local_rank, world_size = _detect_ddp_env()
    ddp_active = world_size > 1
    created_pg = False
    dist = None
    if ddp_active:
        import torch.distributed as dist_mod

        dist = dist_mod
        if not dist.is_initialized():
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            dist.init_process_group(backend=backend)
            created_pg = True
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    plane_dtype = torch.bfloat16 if use_bf16 else torch.float32

    eff_mlh_scale = max(1e-6, float(loss_cfg.mlh_norm_scale))
    model = LoopedSmolgenNet(
        cfg,
        qat_enabled=(qat_start_step == 0),
        mlh_norm_scale=eff_mlh_scale,
    ).to(device)
    if is_main and cfg.tier2_lora_rank > 0:
        lora_params = model.tier2_lora_param_count()
        total_params = sum(p.numel() for p in set(model.parameters()))
        base_params = max(1, total_params - lora_params)
        pct = 100.0 * float(lora_params) / float(base_params)
        print(
            f"tier2 depth-aware LoRA enabled: rank={cfg.tier2_lora_rank} "
            f"tier2_steps={cfg.k_tier2 - cfg.k_tier1} "
            f"lora_params={lora_params:,} (+{pct:.2f}% over {base_params:,} base params).",
            flush=True,
        )
    if use_flex_attn:
        n_flex = model.set_flex_attn(True)
        if is_main:
            if n_flex > 0:
                print(f"flex_attention enabled across {n_flex} SmolgenAttention modules.", flush=True)
            else:
                print(
                    "flex_attention requested but unavailable in this PyTorch build; "
                    "using F.scaled_dot_product_attention fallback.",
                    flush=True,
                )
    if qk_clip_max > 0.0:
        model.set_qk_tracking(True)
    if resume_ckpt is not None and resume_ckpt.is_file():
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=True)
        ckpt_mlh_scale = 1.0
        if isinstance(ckpt, dict):
            ckpt_mlh_scale = float(ckpt.get("mlh_norm_scale", 1.0))
        if isinstance(ckpt, dict) and "ema_model" in ckpt:
            state = dict(ckpt["ema_model"])
        elif isinstance(ckpt, dict) and "model" in ckpt:
            state = dict(ckpt["model"])
        else:
            state = dict(ckpt)
        if abs(ckpt_mlh_scale - eff_mlh_scale) > 1e-6:
            ratio = ckpt_mlh_scale / eff_mlh_scale
            for key in ("value_head.weight", "value_head.bias"):
                if key in state:
                    t = state[key].clone()
                    t[4].mul_(ratio)
                    state[key] = t
            if is_main:
                print(
                    f"rescaled resume value_head[4] MLH row by {ratio:.6g} "
                    f"(ckpt mlh_norm_scale={ckpt_mlh_scale:.1f} -> {eff_mlh_scale:.1f}).",
                    flush=True,
                )
        model.load_state_dict(state)
    elif init_finn is not None:
        if not init_finn.is_file():
            raise FileNotFoundError(f"init_finn not found: {init_finn}")
        info = load_finn_weights(model, init_finn, mlh_norm_scale=eff_mlh_scale)
        model = model.to(device)
        if is_main:
            print(
                f"warm-started from FINNWT01 {init_finn} "
                f"(tensors={info['tensors']}, dequantized={info['dequantized_tensors']}, "
                f"mlh_norm_scale={eff_mlh_scale:.1f}).",
                flush=True,
            )

    zero_hist_hook_handle = None
    if zero_history_init:
        with torch.no_grad():
            model.input_proj.weight[:, 12:104].zero_()

        def _zero_history_grad(grad: torch.Tensor) -> torch.Tensor:
            grad[:, 12:104].zero_()
            return grad

        zero_hist_hook_handle = model.input_proj.weight.register_hook(_zero_history_grad)
    if symmetric_stm:
        with torch.no_grad():
            model.input_proj.weight[:, 108].zero_()

    plain_ref_keys: set[str] | None = None
    fp8_active = False
    fp8_mode = "none"
    if use_fp8:
        if device.type != "cuda" or torch.cuda.get_device_capability(device) < (8, 9):
            if is_main:
                print("fp8 requested but CUDA SM >= 8.9 unavailable; using bf16 fallback.", flush=True)
        elif qat_start_step is not None:
            if is_main:
                print("fp8 requested alongside qat_start_step; keeping bf16 for QAT stability.", flush=True)
        elif fp8_backend == "native":
            n_fp8_mods = model.set_fp8(True)
            fp8_active = True
            fp8_mode = "native"
            if is_main:
                print(
                    f"fp8 dynamic training enabled via native scaled_mm ({n_fp8_mods} modules).",
                    flush=True,
                )
        else:
            try:
                from torchao.float8 import Float8LinearConfig, convert_to_float8_training

                try:
                    fp8_cfg = Float8LinearConfig.from_recipe_name("tensorwise")
                except (AttributeError, TypeError, ValueError):
                    fp8_cfg = Float8LinearConfig()
                ref_keys = set(model.state_dict().keys())
                convert_to_float8_training(
                    model, config=fp8_cfg, module_filter_fn=_should_use_torchao_fp8
                )
                plain_ref_keys = ref_keys
                fp8_active = True
                fp8_mode = "torchao"
                if is_main:
                    print("fp8 dynamic training enabled via torchao.", flush=True)
            except ImportError:
                if is_main:
                    print("fp8 requested but torchao not installed; using bf16 fallback.", flush=True)

    use_ema = 0.0 < ema_decay < 1.0
    raw_state = model.state_dict()
    if plain_ref_keys is not None:
        raw_state = {
            k: v
            for k, v in raw_state.items()
            if k in plain_ref_keys and isinstance(v, torch.Tensor)
        }
    ema_state: dict[str, torch.Tensor] | None = (
        {k: v.detach().float().clone() for k, v in raw_state.items()}
        if use_ema
        else None
    )
    ema_float_dst: list[torch.Tensor] = []
    ema_float_src: list[torch.Tensor] = []
    ema_nonfloat_dst: list[torch.Tensor] = []
    ema_nonfloat_src: list[torch.Tensor] = []
    if ema_state is not None:
        for k, dst_t in ema_state.items():
            src_t = raw_state[k]
            if src_t.is_floating_point():
                ema_float_dst.append(dst_t)
                ema_float_src.append(src_t)
            else:
                ema_nonfloat_dst.append(dst_t)
                ema_nonfloat_src.append(src_t)
    ema_src_all_f32 = all(t.dtype == torch.float32 for t in ema_float_src)
    ema_interval = max(1, ema_every)
    last_ema_step = 0

    optimizer = MuonAdamW.from_model(
        model,
        lr=lr,
        adamw_lr=adamw_lr,
        weight_decay=weight_decay,
        normuon_beta2=normuon_beta2,
        polar_express=polar_express,
    )
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]

    class _Tier1OnlyRunner(torch.nn.Module):
        def __init__(self, net: LoopedSmolgenNet) -> None:
            super().__init__()
            self.net = net

        def forward(self, planes: torch.Tensor) -> tuple[ModelOutput, ModelOutput]:
            t1, _ = self.net.forward_tier1(planes)
            return t1, t1

    class _DualTierRunner(torch.nn.Module):
        def __init__(self, net: LoopedSmolgenNet, split_frac: float = 1.0) -> None:
            super().__init__()
            self.net = net
            self.split_frac = float(split_frac)

        def forward(self, planes: torch.Tensor) -> tuple[ModelOutput, ModelOutput]:
            if 0.0 < self.split_frac < 1.0:
                return self.net.forward_tier1_and_tier2(planes, split_tier2_frac=self.split_frac)
            t1, loop_state = self.net.forward_tier1(planes)
            t2 = self.net.forward_tier2(loop_state)
            return t1, t2

    class _DdpUnifiedRunner(torch.nn.Module):
        def __init__(self, net: LoopedSmolgenNet, split_frac: float = 1.0) -> None:
            super().__init__()
            self.net = net
            self.split_frac = float(split_frac)

        def forward(self, planes: torch.Tensor, use_tier2: bool = True) -> tuple[ModelOutput, ModelOutput]:
            if not use_tier2:
                t1, _ = self.net.forward_tier1(planes)
                return t1, t1
            if 0.0 < self.split_frac < 1.0:
                return self.net.forward_tier1_and_tier2(planes, split_tier2_frac=self.split_frac)
            t1, loop_state = self.net.forward_tier1(planes)
            t2 = self.net.forward_tier2(loop_state)
            return t1, t2

    def _build_runner(use_t2: bool) -> torch.nn.Module:
        mod: torch.nn.Module = (
            _DualTierRunner(model, split_frac=split_tier2_frac)
            if use_t2
            else _Tier1OnlyRunner(model)
        )
        if compile_model and device.type == "cuda":
            return torch.compile(mod, mode=compile_mode)
        return mod

    def _build_ddp_runner() -> torch.nn.Module:
        from torch.nn.parallel import DistributedDataParallel

        ddp_mod: torch.nn.Module = _DdpUnifiedRunner(model, split_frac=split_tier2_frac)
        dynamic_lora = cfg.tier2_lora_rank > 0 and (tier2_start_step > 0 or tier2_prob < 1.0)
        ddp_wrapped = DistributedDataParallel(
            ddp_mod,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            static_graph=not dynamic_lora,
            find_unused_parameters=dynamic_lora,
            gradient_as_bucket_view=True,
        )
        if compile_model and device.type == "cuda":
            return torch.compile(ddp_wrapped, mode=compile_mode)
        return ddp_wrapped

    ddp_runner: torch.nn.Module | None = None
    runner_t1: torch.nn.Module | None = None
    runner_t2: torch.nn.Module | None = None
    if ddp_active:
        ddp_runner = _build_ddp_runner()
    else:
        if tier2_start_step > 0 or tier2_prob < 1.0:
            runner_t1 = _build_runner(False)
        if tier2_start_step < steps or steps <= 0:
            runner_t2 = _build_runner(True)

    teacher_model: LoopedSmolgenNet | None = None
    teacher_t1: torch.nn.Module | None = None
    teacher_t2: torch.nn.Module | None = None
    teacher_mlh_scale = 1.0
    if teacher_finn is not None and distill_alpha > 0.0:
        if not teacher_finn.is_file():
            raise FileNotFoundError(f"teacher_finn not found: {teacher_finn}")
        t_cfg = read_finn_header_config(teacher_finn)
        teacher_mlh_scale = 1.0
        teacher_model = LoopedSmolgenNet(t_cfg, mlh_norm_scale=teacher_mlh_scale)
        t_info = load_finn_weights(teacher_model, teacher_finn, mlh_norm_scale=teacher_mlh_scale)
        teacher_model = teacher_model.to(device).eval()
        for tp in teacher_model.parameters():
            tp.requires_grad_(False)
        if is_main:
            print(
                f"online FINNWT01 distillation enabled: teacher_finn={teacher_finn} "
                f"(d={t_cfg.d_model}, h={t_cfg.n_heads}, loop={t_cfg.n_loop_layers}, "
                f"k1={t_cfg.k_tier1}, k2={t_cfg.k_tier2}, tensors={t_info['tensors']}) "
                f"alpha={distill_alpha:.2f} temp={distill_temp:.2f}",
                flush=True,
            )
    elif teacher_ckpt is not None and distill_alpha > 0.0:
        if not teacher_ckpt.is_file():
            raise FileNotFoundError(f"teacher_ckpt not found: {teacher_ckpt}")
        t_cfg = _config_from_name(teacher_config)
        t_ckpt = torch.load(teacher_ckpt, map_location=device, weights_only=True)
        if isinstance(t_ckpt, dict):
            teacher_mlh_scale = float(t_ckpt.get("mlh_norm_scale", 1.0))
        teacher_model = LoopedSmolgenNet(t_cfg, mlh_norm_scale=teacher_mlh_scale).to(device)
        if isinstance(t_ckpt, dict) and "ema_model" in t_ckpt:
            t_state = t_ckpt["ema_model"]
        elif isinstance(t_ckpt, dict) and "model" in t_ckpt:
            t_state = t_ckpt["model"]
        else:
            t_state = t_ckpt
        teacher_model.load_state_dict(t_state)
        teacher_model.eval()
        for tp in teacher_model.parameters():
            tp.requires_grad_(False)
        if is_main:
            print(
                f"online distillation enabled: teacher={teacher_config} ckpt={teacher_ckpt} "
                f"alpha={distill_alpha:.2f} temp={distill_temp:.2f}",
                flush=True,
            )

    def _get_teacher_runner(use_t2: bool) -> torch.nn.Module:
        nonlocal teacher_t1, teacher_t2
        assert teacher_model is not None
        if use_t2:
            if teacher_t2 is None:
                mod: torch.nn.Module = _DualTierRunner(teacher_model)
                if compile_model and device.type == "cuda":
                    teacher_t2 = torch.compile(mod, mode=compile_mode)
                else:
                    teacher_t2 = mod
            return teacher_t2
        if teacher_t1 is None:
            mod = _Tier1OnlyRunner(teacher_model)
            if compile_model and device.type == "cuda":
                teacher_t1 = torch.compile(mod, mode=compile_mode)
            else:
                teacher_t1 = mod
        return teacher_t1

    dataset: NpzShardDataset | None = None
    n_samples = 0
    perm: torch.Tensor | None = None
    cursor = 0
    rank_seed = seed + rank * 1_000_003 if ddp_active else seed
    perm_gen = torch.Generator(device="cpu").manual_seed(rank_seed)
    base_shards: list[Path] = []
    priority_shards: list[Path] = []
    shard_cursor = 0
    shard_rng = np.random.default_rng(rank_seed)

    anchor_dataset: NpzShardDataset | None = None
    anchor_perm: torch.Tensor | None = None
    anchor_cursor = 0
    anchor_shards: list[Path] = []
    anchor_shard_cursor = 0
    anchor_max_ram_shards = max(1, max_ram_shards // 4) if max_ram_shards > 0 else 0
    anchor_perm_gen = torch.Generator(device="cpu").manual_seed(rank_seed ^ 0x9E3779B9)
    anchor_shard_rng = np.random.default_rng(rank_seed ^ 0x9E3779B9)
    anchor_bs = (
        max(1, min(batch_size - 1, int(round(batch_size * float(anchor_frac)))))
        if (anchor_data_path is not None and float(anchor_frac) > 0.0 and batch_size >= 2)
        else 0
    )
    main_bs = batch_size - anchor_bs

    active_keep_prob = float(decided_keep_prob)
    active_weight_boost = 1.0
    active_unweighted_wdl = False

    def _load_next_window() -> None:
        nonlocal dataset, n_samples, perm, cursor, shard_cursor
        if not base_shards:
            window = list(priority_shards)
        else:
            win_sz = max_ram_shards if max_ram_shards > 0 else len(base_shards)
            if shard_cursor >= len(base_shards):
                shard_rng.shuffle(base_shards)
                shard_cursor = 0
            window = base_shards[shard_cursor : shard_cursor + win_sz]
            shard_cursor += len(window)
            if priority_shards:
                window = [*window, *priority_shards]
        dataset = NpzShardDataset(window)
        n_samples = len(dataset)
        perm = _build_window_perm(
            dataset,
            perm_gen,
            decided_keep_prob=active_keep_prob,
            decided_q_thresh=decided_q_thresh,
            weight_boost=active_weight_boost,
        )
        cursor = 0

    def _load_next_anchor_window() -> None:
        nonlocal anchor_dataset, anchor_perm, anchor_cursor, anchor_shard_cursor
        win_sz = anchor_max_ram_shards if anchor_max_ram_shards > 0 else len(anchor_shards)
        if anchor_shard_cursor >= len(anchor_shards):
            anchor_shard_rng.shuffle(anchor_shards)
            anchor_shard_cursor = 0
        window = anchor_shards[anchor_shard_cursor : anchor_shard_cursor + win_sz]
        anchor_shard_cursor += len(window)
        anchor_dataset = NpzShardDataset(window)
        anchor_perm = _build_window_perm(
            anchor_dataset,
            anchor_perm_gen,
            decided_keep_prob=1.0,
            decided_q_thresh=decided_q_thresh,
            weight_boost=1.0,
        )
        anchor_cursor = 0

    if not smoke and data_path is not None:
        all_shards = _discover_shards(data_path)
        if not all_shards:
            raise FileNotFoundError(f"no .npz or *_planes_bits.npy shards found at {data_path}")
        if ddp_active and len(all_shards) >= world_size:
            all_shards = all_shards[rank::world_size]
        if max_ram_shards > 0 and len(all_shards) > max_ram_shards:
            for sp in all_shards:
                if sp.name.startswith(("phase4_", "selfplay_")):
                    priority_shards.append(sp)
                else:
                    base_shards.append(sp)
            shard_rng.shuffle(base_shards)
            _load_next_window()
        else:
            dataset = NpzShardDataset(all_shards)
            n_samples = len(dataset)
            perm = _build_window_perm(
                dataset,
                perm_gen,
                decided_keep_prob=active_keep_prob,
                decided_q_thresh=decided_q_thresh,
                weight_boost=active_weight_boost,
            )
            cursor = 0

        if anchor_bs > 0 and anchor_data_path is not None:
            found_anchor = _discover_shards(anchor_data_path)
            if not found_anchor:
                raise FileNotFoundError(
                    f"no .npz or *_planes_bits.npy anchor shards found at {anchor_data_path}"
                )
            if ddp_active and len(found_anchor) >= world_size:
                found_anchor = found_anchor[rank::world_size]
            anchor_shards = list(found_anchor)
            if anchor_max_ram_shards > 0 and len(anchor_shards) > anchor_max_ram_shards:
                anchor_shard_rng.shuffle(anchor_shards)
                _load_next_anchor_window()
            else:
                anchor_dataset = NpzShardDataset(anchor_shards)
                anchor_perm = _build_window_perm(
                    anchor_dataset,
                    anchor_perm_gen,
                    decided_keep_prob=1.0,
                    decided_q_thresh=decided_q_thresh,
                    weight_boost=1.0,
                )
                anchor_cursor = 0
            if is_main:
                print(
                    f"anchor mixing enabled: {len(anchor_shards)} shard(s) from {anchor_data_path} "
                    f"(anchor_frac={anchor_frac:.2f}, anchor_bs={anchor_bs}/{batch_size}).",
                    flush=True,
                )

    prefetcher: _CudaBatchPrefetcher | None = None
    if not smoke and device.type == "cuda" and dataset is not None and perm is not None and steps > 0:
        prefetcher = _CudaBatchPrefetcher(
            device=device,
            batch_size=batch_size,
            use_bf16=use_bf16,
            base_shards=base_shards,
            priority_shards=priority_shards,
            max_ram_shards=max_ram_shards,
            initial_dataset=dataset,
            initial_perm=perm,
            shard_cursor=shard_cursor,
            shard_rng=shard_rng,
            perm_gen=perm_gen,
            decided_keep_prob=active_keep_prob,
            decided_q_thresh=decided_q_thresh,
            weight_boost=active_weight_boost,
            anchor_shards=anchor_shards,
            anchor_max_ram_shards=anchor_max_ram_shards,
            anchor_batch_size=anchor_bs,
            initial_anchor_dataset=anchor_dataset,
            initial_anchor_perm=anchor_perm,
            anchor_shard_cursor=anchor_shard_cursor,
            anchor_shard_rng=anchor_shard_rng,
            anchor_perm_gen=anchor_perm_gen,
        )

    if decay_frac <= 0.0:
        decay_start_wsd = steps
    else:
        decay_steps_wsd = max(1, int(round(steps * min(1.0, decay_frac))))
        decay_start_wsd = max(warmup_steps, steps - decay_steps_wsd)
    # Keep tier2_rng identically seeded across ranks so DDP executes matching control flow.
    tier2_rng = random.Random(seed ^ 0x517CC1B7)
    cooldown_switched = False

    first_loss = 0.0
    last_metrics: dict[str, float] = {}
    last_top1 = 0.0
    cpu_fetch_slot: dict[str, torch.Tensor] = {}
    model.train()

    try:
        for step in range(steps):
            if qat_start_step is not None and step == qat_start_step:
                model.set_qat(True)
                if compile_model and device.type == "cuda":
                    torch._dynamo.reset()
                    teacher_t1 = None
                    teacher_t2 = None
                if ddp_active:
                    ddp_runner = _build_ddp_runner()
                else:
                    if runner_t1 is not None:
                        runner_t1 = _build_runner(False)
                    if runner_t2 is not None:
                        runner_t2 = _build_runner(True)

            in_wsd_decay = lr_schedule == "wsd" and step >= decay_start_wsd
            if in_wsd_decay and not cooldown_switched:
                cooldown_switched = True
                if is_main and save_predecay_ckpt is not None:
                    save_predecay_ckpt.parent.mkdir(parents=True, exist_ok=True)
                    tmp_pre = save_predecay_ckpt.with_suffix(".pt.tmp")
                    pre_model_sd = (
                        {
                            k: v.detach()
                            for k, v in model.state_dict().items()
                            if k in plain_ref_keys and isinstance(v, torch.Tensor)
                        }
                        if plain_ref_keys is not None
                        else model.state_dict()
                    )
                    pre_payload: dict[str, object] = {
                        "model": pre_model_sd,
                        "step": step,
                        "mlh_norm_scale": eff_mlh_scale,
                    }
                    if ema_state is not None:
                        pre_payload["ema_model"] = ema_state
                    torch.save(pre_payload, tmp_pre)
                    tmp_pre.replace(save_predecay_ckpt)
                    print(
                        f"saved pre-decay checkpoint @ step {step}: {save_predecay_ckpt}",
                        flush=True,
                    )
                cooldown_sampling_active = (
                    cooldown_decided_keep is not None or cooldown_weight_boost > 1.0
                )
                active_unweighted_wdl = (
                    cooldown_sampling_active
                    if cooldown_unweighted_wdl is None
                    else bool(cooldown_unweighted_wdl)
                )
                if cooldown_sampling_active:
                    if cooldown_decided_keep is not None:
                        active_keep_prob = float(cooldown_decided_keep)
                    active_weight_boost = float(cooldown_weight_boost)
                    if prefetcher is not None:
                        prefetcher.set_sampling(
                            decided_keep_prob=active_keep_prob,
                            weight_boost=active_weight_boost,
                        )
                    elif dataset is not None:
                        perm = _build_window_perm(
                            dataset,
                            perm_gen,
                            decided_keep_prob=active_keep_prob,
                            decided_q_thresh=decided_q_thresh,
                            weight_boost=active_weight_boost,
                        )
                        cursor = 0
                    if is_main:
                        print(
                            f"wsd cooldown sampling active @ step {step + 1}: "
                            f"decided_keep={active_keep_prob:.2f} weight_boost={active_weight_boost:.2f} "
                            f"unweighted_wdl={active_unweighted_wdl}",
                            flush=True,
                        )
                elif active_unweighted_wdl and is_main:
                    print(
                        f"wsd cooldown unweighted_wdl=True active @ step {step + 1}",
                        flush=True,
                    )
                if fp8_active and fp8_bf16_cooldown:
                    if fp8_mode == "native":
                        n_unwrapped = model.set_fp8(False)
                    else:
                        n_unwrapped = _unwrap_fp8_linear_inplace(model)
                    fp8_active = False
                    if fp8_mode == "torchao" and ema_state is not None:
                        cur_sd = model.state_dict()
                        ema_float_dst.clear()
                        ema_float_src.clear()
                        ema_nonfloat_dst.clear()
                        ema_nonfloat_src.clear()
                        for k, dst_t in ema_state.items():
                            src_t = cur_sd[k]
                            if src_t.is_floating_point():
                                ema_float_dst.append(dst_t)
                                ema_float_src.append(src_t)
                            else:
                                ema_nonfloat_dst.append(dst_t)
                                ema_nonfloat_src.append(src_t)
                        ema_src_all_f32 = all(t.dtype == torch.float32 for t in ema_float_src)
                    if compile_model and device.type == "cuda":
                        torch._dynamo.reset()
                        teacher_t1 = None
                        teacher_t2 = None
                    if ddp_active:
                        ddp_runner = _build_ddp_runner()
                    else:
                        runner_t1 = None
                        runner_t2 = _build_runner(True)
                    if is_main:
                        print(
                            f"wsd cooldown switched to full BF16 @ step {step + 1} "
                            f"({fp8_mode}: disabled {n_unwrapped} FP8 modules/layers).",
                            flush=True,
                        )

            if step < tier2_start_step:
                step_tier2 = False
            elif tier2_prob >= 1.0 or step + 1 == steps:
                step_tier2 = True
            else:
                step_tier2 = tier2_rng.random() < tier2_prob

            if not ddp_active:
                if step_tier2:
                    if runner_t2 is None:
                        runner_t2 = _build_runner(True)
                    active_runner = runner_t2
                else:
                    if runner_t1 is None:
                        runner_t1 = _build_runner(False)
                    active_runner = runner_t1
            else:
                assert ddp_runner is not None
                active_runner = ddp_runner

            if lr_schedule == "wsd":
                mult = wsd_lr_multiplier(
                    step,
                    steps,
                    warmup_steps,
                    decay_frac=decay_frac,
                    decay_style=wsd_decay_style,
                )
            else:
                mult = cosine_lr_multiplier(step, steps, warmup_steps)
            for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
                group["lr"] = base_lr * mult

            if smoke:
                batch = make_synthetic_batch(batch_size, seed=rank_seed + step, device=device)
                if use_bf16:
                    batch = TrainingBatch(
                        planes=batch.planes.to(dtype=torch.bfloat16),
                        wdl=batch.wdl,
                        policy=batch.policy,
                        mlh=batch.mlh,
                        weight=batch.weight,
                        policy_prob=batch.policy_prob,
                    )
            elif prefetcher is not None:
                batch = prefetcher.next_batch()
            else:
                assert dataset is not None and perm is not None
                n_perm = int(perm.numel())
                exhausted = cursor >= n_perm or (n_perm >= main_bs and cursor + main_bs > n_perm)
                if exhausted:
                    if base_shards:
                        _load_next_window()
                        assert dataset is not None and perm is not None
                    else:
                        perm = _build_window_perm(
                            dataset,
                            perm_gen,
                            decided_keep_prob=active_keep_prob,
                            decided_q_thresh=decided_q_thresh,
                            weight_boost=active_weight_boost,
                        )
                        cursor = 0
                    n_perm = int(perm.numel())
                end = min(n_perm, cursor + main_bs)
                idx = perm[cursor:end]
                cursor = end
                batch = dataset.fetch_batch(
                    idx, device, plane_dtype=plane_dtype, slot=cpu_fetch_slot
                )
                if anchor_bs > 0 and anchor_dataset is not None and anchor_perm is not None:
                    a_n = int(anchor_perm.numel())
                    a_exhausted = anchor_cursor >= a_n or (
                        a_n >= anchor_bs and anchor_cursor + anchor_bs > a_n
                    )
                    if a_exhausted:
                        if (
                            anchor_shards
                            and anchor_max_ram_shards > 0
                            and len(anchor_shards) > anchor_max_ram_shards
                        ):
                            _load_next_anchor_window()
                            assert anchor_dataset is not None and anchor_perm is not None
                        else:
                            anchor_perm = _build_window_perm(
                                anchor_dataset,
                                anchor_perm_gen,
                                decided_keep_prob=1.0,
                                decided_q_thresh=decided_q_thresh,
                                weight_boost=1.0,
                            )
                            anchor_cursor = 0
                        a_n = int(anchor_perm.numel())
                    a_end = min(a_n, anchor_cursor + anchor_bs)
                    a_idx = anchor_perm[anchor_cursor:a_end]
                    anchor_cursor = a_end
                    anchor_batch = anchor_dataset.fetch_batch(
                        a_idx, device, plane_dtype=plane_dtype
                    )
                    batch = _concat_training_batches(
                        batch,
                        anchor_batch,
                        cap_anchor_weight=(active_weight_boost > 1.0 + 1e-6),
                    )

            optimizer.zero_grad(set_to_none=True)
            autocast_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                if use_bf16
                else nullcontext()
            )
            with autocast_ctx:
                if ddp_active:
                    out_t1, out_t2 = active_runner(batch.planes, step_tier2)
                else:
                    out_t1, out_t2 = active_runner(batch.planes)
                loss, metrics_t = compute_multitask_loss_tensors(
                    out_t1,
                    out_t2,
                    batch,
                    cfg=loss_cfg,
                    hard_mine_gamma=hard_mine_gamma,
                    optimistic_policy_alpha=optimistic_policy_alpha,
                    optimistic_policy_temp=optimistic_policy_temp,
                    tier2_amortize_weight=tier2_amortize_weight,
                    use_tier2=step_tier2,
                    unweighted_wdl=active_unweighted_wdl,
                    weight_boost=active_weight_boost,
                )
                if teacher_model is not None and distill_alpha > 0.0:
                    with torch.no_grad():
                        t_runner = _get_teacher_runner(step_tier2)
                        _, t_out2 = t_runner(batch.planes)
                    d_sample_w, d_wdl_w = _resolve_loss_weights(
                        batch.weight,
                        unweighted_wdl=active_unweighted_wdl,
                        weight_boost=active_weight_boost,
                    )
                    use_decoupled_wdl = (
                        active_unweighted_wdl or active_weight_boost > 1.0 + 1e-6
                    )
                    d_loss = compute_distill_loss_tensor(
                        out_t1,
                        t_out2,
                        temp=distill_temp,
                        sample_w=d_sample_w,
                        wdl_w=d_wdl_w if use_decoupled_wdl else None,
                        student_mlh_scale=eff_mlh_scale,
                        teacher_mlh_scale=teacher_mlh_scale,
                    )
                    if step_tier2:
                        d_loss = 0.5 * (
                            d_loss
                            + compute_distill_loss_tensor(
                                out_t2,
                                t_out2,
                                temp=distill_temp,
                                sample_w=d_sample_w,
                                wdl_w=d_wdl_w if use_decoupled_wdl else None,
                                student_mlh_scale=eff_mlh_scale,
                                teacher_mlh_scale=teacher_mlh_scale,
                            )
                        )
                    loss = (1.0 - distill_alpha) * loss + distill_alpha * d_loss
                    metrics_t["distill"] = d_loss.detach()
                    metrics_t["total"] = loss.detach()

            loss.backward()
            if zero_history_init and model.input_proj.weight.grad is not None:
                model.input_proj.weight.grad[:, 12:104].zero_()
            if symmetric_stm and model.input_proj.weight.grad is not None:
                model.input_proj.weight.grad[:, 108].zero_()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if qk_clip_max > 0.0:
                apply_qk_clip(model, max_logit=qk_clip_max)
            if zero_history_init:
                with torch.no_grad():
                    model.input_proj.weight[:, 12:104].zero_()
            if symmetric_stm:
                with torch.no_grad():
                    model.input_proj.weight[:, 108].zero_()

            if ema_state is not None and ((step + 1) % ema_interval == 0 or step + 1 == steps):
                steps_since = max(1, (step + 1) - last_ema_step)
                eff_decay = min(ema_decay, (1.0 + step) / (10.0 + step))
                alpha = 1.0 - (eff_decay**steps_since)
                last_ema_step = step + 1
                with torch.no_grad():
                    if ema_float_dst:
                        srcs = (
                            [t.detach() for t in ema_float_src]
                            if ema_src_all_f32
                            else [t.detach().float() for t in ema_float_src]
                        )
                        torch._foreach_lerp_(ema_float_dst, srcs, alpha)
                    if ema_nonfloat_dst:
                        for dst_t, src_t in zip(ema_nonfloat_dst, ema_nonfloat_src, strict=True):
                            dst_t.copy_(src_t.detach())
                    if zero_history_init and "input_proj.weight" in ema_state:
                        ema_state["input_proj.weight"][:, 12:104].zero_()
                    if symmetric_stm and "input_proj.weight" in ema_state:
                        ema_state["input_proj.weight"][:, 108].zero_()

            should_log = (
                step == 0
                or step + 1 == steps
                or (log_every > 0 and (step + 1) % log_every == 0)
            )
            if should_log and is_main:
                with torch.no_grad():
                    pred_top1 = out_t2.policy_logits.argmax(dim=-1)
                    if batch.policy_prob is not None:
                        best_k = batch.policy_prob.argmax(dim=-1, keepdim=True)
                        tgt_top1 = batch.policy.gather(-1, best_k).squeeze(-1).long()
                    elif batch.policy.ndim == 1:
                        tgt_top1 = batch.policy.long()
                    else:
                        tgt_top1 = batch.policy.argmax(dim=-1)
                    last_top1 = float((pred_top1 == tgt_top1).float().mean().item())
                last_metrics = {k: float(v.item()) for k, v in metrics_t.items()}
                if step == 0:
                    first_loss = last_metrics["total"]
                if log_every > 0:
                    tier_tag = "L2" if step_tier2 else "L1"
                    print(
                        f"step {step + 1}/{steps} [{tier_tag}] total={last_metrics['total']:.4f} "
                        f"wdl={last_metrics['wdl']:.4f} wdl_kl={last_metrics['wdl_kl']:.4f} "
                        f"pol={last_metrics['policy']:.4f} "
                        f"top1={last_top1 * 100.0:.1f}% mlh={last_metrics['mlh']:.4f}",
                        flush=True,
                    )

            if (
                is_main
                and save_every > 0
                and save_ckpt is not None
                and (step + 1) % save_every == 0
                and (step + 1) < steps
            ):
                save_ckpt.parent.mkdir(parents=True, exist_ok=True)
                tmp_ckpt = save_ckpt.with_suffix(".pt.tmp")
                save_model_sd = (
                    {
                        k: v.detach()
                        for k, v in model.state_dict().items()
                        if k in plain_ref_keys and isinstance(v, torch.Tensor)
                    }
                    if plain_ref_keys is not None
                    else model.state_dict()
                )
                payload: dict[str, object] = {
                    "model": save_model_sd,
                    "step": step + 1,
                    "mlh_norm_scale": eff_mlh_scale,
                }
                if ema_state is not None:
                    payload["ema_model"] = ema_state
                torch.save(payload, tmp_ckpt)
                tmp_ckpt.replace(save_ckpt)

        summary = {
            "steps": float(steps),
            "initial_loss": first_loss,
            "final_loss": last_metrics.get("total", 0.0),
            "wdl": last_metrics.get("wdl", 0.0),
            "wdl_kl": last_metrics.get("wdl_kl", 0.0),
            "uncertainty_nll": last_metrics.get("uncertainty_nll", 0.0),
            "policy": last_metrics.get("policy", 0.0),
            "policy_top1": last_top1,
            "mlh": last_metrics.get("mlh", 0.0),
            "consistency": last_metrics.get("consistency", 0.0),
        }

        if is_main and save_ckpt is not None:
            save_ckpt.parent.mkdir(parents=True, exist_ok=True)
            final_model_sd = (
                {
                    k: v.detach()
                    for k, v in model.state_dict().items()
                    if k in plain_ref_keys and isinstance(v, torch.Tensor)
                }
                if plain_ref_keys is not None
                else model.state_dict()
            )
            final_payload: dict[str, object] = {
                "model": final_model_sd,
                "step": steps,
                "mlh_norm_scale": eff_mlh_scale,
            }
            if ema_state is not None:
                final_payload["ema_model"] = ema_state
            torch.save(final_payload, save_ckpt)

        if is_main and output_finn is not None:
            if fp8_active and fp8_mode == "native":
                model.set_fp8(False)
                fp8_active = False
            if fp8_active and plain_ref_keys is not None:
                export_model = LoopedSmolgenNet(cfg, mlh_norm_scale=eff_mlh_scale).to(device="cpu")
                clean_sd = (
                    {k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in ema_state.items()}
                    if ema_state is not None
                    else {
                        k: v.detach().to(device="cpu", dtype=torch.float32)
                        for k, v in model.state_dict().items()
                        if k in plain_ref_keys and isinstance(v, torch.Tensor)
                    }
                )
                export_model.load_state_dict(clean_sd)
                export_model.eval()
                export_info = export_finn_weights(
                    export_model,
                    output_finn,
                    quant_mode=quant_mode,
                    mlh_norm_scale=eff_mlh_scale,
                )
            else:
                if ema_state is not None:
                    model.load_state_dict(ema_state)
                model.eval()
                export_info = export_finn_weights(
                    model,
                    output_finn,
                    quant_mode=quant_mode,
                    mlh_norm_scale=eff_mlh_scale,
                )
            summary["exported_bytes"] = float(export_info["bytes"])
            summary["exported_tensors"] = float(export_info["tensors"])

        if ddp_active and dist is not None:
            dist.barrier()
        return summary
    finally:
        if zero_hist_hook_handle is not None:
            zero_hist_hook_handle.remove()
        if prefetcher is not None:
            prefetcher.close()
        if created_pg and dist is not None and dist.is_initialized():
            dist.destroy_process_group()


def main(argv: Sequence[str] | None = None) -> int:
    if resource is not None and hasattr(resource, "RLIMIT_NOFILE"):
        soft_fd, hard_fd = resource.getrlimit(resource.RLIMIT_NOFILE)
        target_fd = min(65536, hard_fd) if hard_fd > 0 else 65536
        if soft_fd < target_fd:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target_fd, hard_fd))
    parser = argparse.ArgumentParser(description="Stage-1 training for Finn LoopedSmolgenNet")
    parser.add_argument(
        "--config",
        choices=("micro", "medium", "looped_deep", "looped_ld45m", "mid60", "looped_mid60", "frontier"),
        default="micro",
    )
    parser.add_argument(
        "--ffn-type",
        choices=("swiglu", "sqrelu"),
        default="swiglu",
        help="FFN architecture: swiglu (FINNWT01 compatible) or 1.5x sqrelu (BT4/BT5 Squared-ReLU)",
    )
    parser.add_argument(
        "--tier2-lora-rank",
        type=int,
        default=0,
        help="Depth-aware LoRA rank applied on Tier-2 loops (k >= k_tier1); 0=disabled (FINNWT01 compatible)",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory or .npz shard path")
    parser.add_argument(
        "--anchor-data-dir",
        type=Path,
        default=None,
        help="Optional prior-gen anchor shard directory mixed into every batch to prevent cooldown drift",
    )
    parser.add_argument(
        "--anchor-frac",
        type=float,
        default=None,
        help="Fraction [0, 1) of each batch drawn from --anchor-data-dir (defaults to 0.25 when set, 0.0 when unset)",
    )
    parser.add_argument("--smoke", action="store_true", help="Run synthetic smoke training")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3, help="Muon LR for 2D hidden weights")
    parser.add_argument("--adamw-lr", type=float, default=3e-4, help="AdamW LR for heads/norms/embeds")
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--lr-schedule", choices=("cosine", "wsd", "wsd_sqrt"), default="cosine")
    parser.add_argument(
        "--decay-frac",
        type=float,
        default=0.15,
        help="Final fraction of steps used for decay phase under --lr-schedule wsd",
    )
    parser.add_argument(
        "--wsd-decay-style",
        choices=("cosine", "sqrt"),
        default="cosine",
        help="WSD decay curve shape: cosine or 1-sqrt(p) (default=cosine; wsd_sqrt sets sqrt)",
    )
    parser.add_argument(
        "--tier2-start-step",
        type=int,
        default=0,
        help="Run fast Tier-1-only pass until this step, then enable recurrent Tier-2 loop",
    )
    parser.add_argument(
        "--tier2-prob",
        type=float,
        default=1.0,
        help="Probability of running full Tier-2 supervision per step once active (1.0=always)",
    )
    parser.add_argument(
        "--split-tier2-frac",
        type=float,
        default=1.0,
        help="Fraction of highest-uncertainty batch items run through Tier-2 loops (e.g. 0.5; 1.0=full batch)",
    )
    parser.add_argument(
        "--decided-keep-prob",
        type=float,
        default=1.0,
        help="Subsampling probability for dead-decided positions (|W-L| > thresh, weight <= 1)",
    )
    parser.add_argument(
        "--decided-q-thresh",
        type=float,
        default=0.96,
        help="|W-L| threshold defining dead-decided positions when --decided-keep-prob < 1.0",
    )
    parser.add_argument(
        "--cooldown-decided-keep",
        type=float,
        default=None,
        help="Optional --decided-keep-prob override activated on entering WSD decay",
    )
    parser.add_argument(
        "--cooldown-weight-boost",
        type=float,
        default=1.0,
        help="Sampling multiplier for weight > 1 high-signal positions during WSD decay",
    )
    parser.add_argument(
        "--cooldown-unweighted-wdl",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep WDL loss strictly unweighted (1.0x) during WSD cooldown (defaults to True when cooldown sampling is active)",
    )
    parser.add_argument(
        "--volatility-aux",
        action="store_true",
        help="Use Huberized Beta-NLL + volatility log-variance loss for smoother hit.sigma calibration",
    )
    parser.add_argument(
        "--hard-mine-gamma",
        type=float,
        default=0.0,
        help="Online surprise reweighting exponent (0=uniform, e.g. 0.4 focuses on hard boards)",
    )
    parser.add_argument(
        "--mlh-norm-scale",
        type=float,
        default=64.0,
        help="Divisor normalizing MLH targets during training (1.0=legacy raw ply; exported .finn is rescaled back to plies)",
    )
    parser.add_argument(
        "--mlh-weight",
        type=float,
        default=None,
        help="Override MLH loss weight (defaults to 0.05 when --mlh-norm-scale > 1, else 0.005)",
    )
    parser.add_argument("--qat-start-step", type=int, default=None)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument(
        "--init-finn",
        type=Path,
        default=None,
        help="Optional exported FINNWT01 .finn binary for warm-start finetuning",
    )
    parser.add_argument("--save-ckpt", type=Path, default=None)
    parser.add_argument(
        "--save-predecay-ckpt",
        type=Path,
        default=None,
        help="Optional atomic checkpoint snapshot saved immediately before entering WSD decay",
    )
    parser.add_argument("--save-every", type=int, default=0, help="Periodic checkpoint interval in steps")
    parser.add_argument("--max-ram-shards", type=int, default=0, help="Rotate through N shards at a time to bound host RAM (0=load all)")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--output-finn", type=Path, default=None)
    parser.add_argument("--quant-mode", choices=("int8", "fp16"), default="int8")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
        default="default",
        help="torch.compile optimization mode when --compile is enabled",
    )
    parser.add_argument(
        "--flex-attn",
        action="store_true",
        help="Use torch.nn.attention.flex_attention with Smolgen score_mod (falls back to SDPA if unavailable)",
    )
    parser.add_argument(
        "--zero-history-init",
        action="store_true",
        help="Zero input_proj history channels [12:104] and mask their gradients for single-ply shards",
    )
    parser.add_argument(
        "--symmetric-stm",
        action="store_true",
        help="Keep input_proj channel 108 (is_black) zeroed for White/Black perspective symmetry",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="Exponential moving average decay for exported weights (0=disabled, e.g. 0.999)",
    )
    parser.add_argument(
        "--ema-every",
        type=int,
        default=1,
        help="Apply EMA update every K steps using decayed alpha (default=1)",
    )
    parser.add_argument(
        "--fp8",
        action="store_true",
        help="Enable optional dynamic tensorwise FP8 training on SM >= 8.9 GPUs",
    )
    parser.add_argument(
        "--fp8-backend",
        choices=("native", "torchao"),
        default="native",
        help="Dynamic FP8 Linear backend when --fp8 is set (default=native scaled_mm)",
    )
    parser.add_argument(
        "--fp8-bf16-cooldown",
        action="store_true",
        help="Switch FP8 Linear layers back to full BF16 in-place upon entering WSD decay",
    )
    parser.add_argument(
        "--normuon-beta2",
        type=float,
        default=0.0,
        help="Optional NorMuon row-norm EMA beta2 for MuonAdamW (0=disabled, e.g. 0.95)",
    )
    parser.add_argument(
        "--polar-express",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use 4-step Polar Express orthogonalization in Muon/NorMuon (default=enabled)",
    )
    parser.add_argument(
        "--qk-clip-max",
        type=float,
        default=0.0,
        help="Max per-head attention logit threshold for QK-Clip (0=disabled, e.g. 100.0)",
    )
    parser.add_argument(
        "--optimistic-policy-alpha",
        type=float,
        default=0.0,
        help="Advantage-weighted optimistic policy weighting blend (0=disabled)",
    )
    parser.add_argument(
        "--optimistic-policy-temp",
        type=float,
        default=0.25,
        help="Temperature for optimistic policy advantage scaling",
    )
    parser.add_argument(
        "--tier2-amortize-weight",
        type=float,
        default=0.0,
        help="Asymmetric Tier-2->Tier-1 tactical skill-gain amortization weight (0=disabled)",
    )
    parser.add_argument(
        "--teacher-ckpt",
        type=Path,
        default=None,
        help="Optional frozen teacher checkpoint path for online soft-target distillation",
    )
    parser.add_argument(
        "--teacher-finn",
        type=Path,
        default=None,
        help="Optional frozen FINNWT01 .finn binary teacher for online soft-target KL distillation",
    )
    parser.add_argument(
        "--teacher-config",
        choices=("micro", "medium", "looped_deep", "looped_ld45m", "mid60", "looped_mid60", "frontier"),
        default="frontier",
        help="Architecture config for --teacher-ckpt",
    )
    parser.add_argument(
        "--distill-alpha",
        type=float,
        default=0.0,
        help="Blend weight [0, 1] for online soft-target distillation loss",
    )
    parser.add_argument(
        "--distill-temp",
        type=float,
        default=1.5,
        help="Softmax temperature for policy distillation KL divergence",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cfg = _config_from_name(
        args.config,
        ffn_type=args.ffn_type,
        tier2_lora_rank=args.tier2_lora_rank,
    )
    anchor_frac = (
        float(args.anchor_frac)
        if args.anchor_frac is not None
        else (0.25 if args.anchor_data_dir is not None else 0.0)
    )
    if not (0.0 <= anchor_frac < 1.0):
        parser.error(f"--anchor-frac must be in [0, 1), got {anchor_frac}")
    mlh_scale = float(args.mlh_norm_scale)
    if mlh_scale <= 0.0:
        parser.error(f"--mlh-norm-scale must be positive, got {mlh_scale}")
    normalized_mlh = mlh_scale > 1.0 + 1e-6
    mlh_w = (
        float(args.mlh_weight)
        if args.mlh_weight is not None
        else (0.05 if normalized_mlh else 0.005)
    )
    loss_cfg = LossConfig(
        mlh_weight=mlh_w,
        tier1_mlh_weight=mlh_w,
        huber_delta=0.25 if normalized_mlh else 10.0,
        mlh_norm_scale=mlh_scale,
        volatility_aux=bool(args.volatility_aux),
    )

    stats = train_stage1(
        cfg,
        data_path=args.data_dir,
        anchor_data_path=args.anchor_data_dir,
        anchor_frac=anchor_frac,
        smoke=args.smoke,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        adamw_lr=args.adamw_lr,
        warmup_steps=args.warmup_steps,
        lr_schedule=args.lr_schedule,
        decay_frac=args.decay_frac,
        wsd_decay_style=args.wsd_decay_style,
        tier2_start_step=args.tier2_start_step,
        tier2_prob=args.tier2_prob,
        split_tier2_frac=args.split_tier2_frac,
        decided_keep_prob=args.decided_keep_prob,
        decided_q_thresh=args.decided_q_thresh,
        cooldown_decided_keep=args.cooldown_decided_keep,
        cooldown_weight_boost=args.cooldown_weight_boost,
        cooldown_unweighted_wdl=args.cooldown_unweighted_wdl,
        hard_mine_gamma=args.hard_mine_gamma,
        qat_start_step=args.qat_start_step,
        loss_cfg=loss_cfg,
        resume_ckpt=args.resume_ckpt,
        init_finn=args.init_finn,
        save_ckpt=args.save_ckpt,
        save_predecay_ckpt=args.save_predecay_ckpt,
        save_every=args.save_every,
        max_ram_shards=args.max_ram_shards,
        log_every=args.log_every,
        output_finn=args.output_finn,
        quant_mode=args.quant_mode,
        compile_model=args.compile,
        compile_mode=args.compile_mode,
        use_flex_attn=args.flex_attn,
        zero_history_init=args.zero_history_init,
        symmetric_stm=args.symmetric_stm,
        ema_decay=args.ema_decay,
        ema_every=args.ema_every,
        use_fp8=args.fp8,
        fp8_backend=args.fp8_backend,
        fp8_bf16_cooldown=args.fp8_bf16_cooldown,
        normuon_beta2=args.normuon_beta2,
        polar_express=args.polar_express,
        qk_clip_max=args.qk_clip_max,
        optimistic_policy_alpha=args.optimistic_policy_alpha,
        optimistic_policy_temp=args.optimistic_policy_temp,
        tier2_amortize_weight=args.tier2_amortize_weight,
        teacher_ckpt=args.teacher_ckpt,
        teacher_finn=args.teacher_finn,
        teacher_config=args.teacher_config,
        distill_alpha=args.distill_alpha,
        distill_temp=args.distill_temp,
        seed=args.seed,
    )
    if int(os.environ.get("RANK", "0")) == 0:
        print(
            f"stage1 done steps={int(stats['steps'])} "
            f"initial_loss={stats['initial_loss']:.4f} final_loss={stats['final_loss']:.4f} "
            f"wdl_kl={stats['wdl_kl']:.4f} top1={stats['policy_top1'] * 100.0:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

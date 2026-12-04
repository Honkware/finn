"""Stage-1 training loop for LoopedSmolgenNet with multi-head loss, MuonAdamW, and INT8 QAT."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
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
    export_finn_weights,
)
from train.muon import MuonAdamW


@dataclass(slots=True, frozen=True)
class LossConfig:
    wdl_weight: float = 1.5
    uncertainty_weight: float = 0.20
    policy_weight: float = 1.0
    mlh_weight: float = 0.005
    tier1_wdl_weight: float = 0.75
    tier1_policy_weight: float = 0.75
    tier1_uncertainty_weight: float = 0.20
    tier1_mlh_weight: float = 0.005
    consistency_weight: float = 0.35
    huber_delta: float = 10.0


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


def compute_multitask_loss(
    out_t1: ModelOutput,
    out_t2: ModelOutput,
    batch: TrainingBatch,
    cfg: LossConfig = LossConfig(),
    *,
    hard_mine_gamma: float = 0.0,
    use_tier2: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted WDL CE, heteroscedastic NLL, policy KL/CE, MLH Huber, and Tier-1->2 consistency."""
    sample_w = batch.weight.float().clamp_min(1e-6)

    target_wdl = batch.wdl.float()
    wdl_t2_per = -(target_wdl * F.log_softmax(out_t2.wdl_logits.float(), dim=-1)).sum(dim=-1)
    if use_tier2:
        wdl_t1_per = -(target_wdl * F.log_softmax(out_t1.wdl_logits.float(), dim=-1)).sum(dim=-1)
    else:
        wdl_t1_per = wdl_t2_per

    probs_t2 = F.softmax(out_t2.wdl_logits.float(), dim=-1)
    q_pred = probs_t2[:, 0] - probs_t2[:, 2]
    q_target = target_wdl[:, 0] - target_wdl[:, 2]
    logvar = out_t2.uncertainty_logvar.float()
    het_nll_per = 0.5 * (torch.exp(-logvar) * (q_pred - q_target).pow(2) + logvar)

    policy_per = _policy_loss_per_sample(out_t2.policy_logits, batch)

    if hard_mine_gamma > 0.0:
        surprise = (wdl_t2_per + 0.5 * policy_per).detach()
        scale = surprise.median().clamp_min(1e-3)
        sample_w = sample_w * (surprise / scale).clamp(0.25, 4.0).pow(hard_mine_gamma)
    norm_w = sample_w / sample_w.mean().clamp_min(1e-6)

    mlh_per = F.huber_loss(
        out_t2.mlh.float(), batch.mlh.float(), delta=cfg.huber_delta, reduction="none"
    )

    wdl_loss = (wdl_t2_per * norm_w).mean()
    wdl_t1_loss = (wdl_t1_per * norm_w).mean() if use_tier2 else wdl_loss
    het_loss = (het_nll_per * norm_w).mean()
    policy_loss = (policy_per * norm_w).mean()
    mlh_loss = (mlh_per * norm_w).mean()

    if use_tier2:
        # Supervise Tier-1 policy, uncertainty, and MLH directly since ~90% of live MCGS
        # evaluations run at Tier-1 and Tier-1 uncertainty gates Tier-2 promotion.
        policy_t1_per = _policy_loss_per_sample(out_t1.policy_logits, batch)
        probs_t1 = F.softmax(out_t1.wdl_logits.float(), dim=-1)
        q_pred_t1 = probs_t1[:, 0] - probs_t1[:, 2]
        logvar_t1 = out_t1.uncertainty_logvar.float()
        het_t1_per = 0.5 * (torch.exp(-logvar_t1) * (q_pred_t1 - q_target).pow(2) + logvar_t1)
        mlh_t1_per = F.huber_loss(
            out_t1.mlh.float(), batch.mlh.float(), delta=cfg.huber_delta, reduction="none"
        )
        policy_t1_loss = (policy_t1_per * norm_w).mean()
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
    else:
        policy_t1_loss = wdl_loss.new_zeros(())
        het_t1_loss = wdl_loss.new_zeros(())
        mlh_t1_loss = wdl_loss.new_zeros(())
        consistency_loss = wdl_loss.new_zeros(())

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
    )
    metrics = {
        "total": float(total.detach().item()),
        "wdl": float(wdl_loss.detach().item()),
        "uncertainty_nll": float(het_loss.detach().item()),
        "policy": float(policy_loss.detach().item()),
        "mlh": float(mlh_loss.detach().item()),
        "consistency": float(consistency_loss.detach().item()),
    }
    return total, metrics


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


class NpzShardDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Loads one or more .npz shards supporting uncompressed or bitpacked planes and hard/soft/sparse policies."""

    _BIT_SHIFTS_CPU = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8)

    def __init__(self, path: Path | Sequence[Path]) -> None:
        if isinstance(path, Path):
            shard_paths = sorted(path.glob("*.npz")) if path.is_dir() else [path]
        else:
            shard_paths = list(path)
        if not shard_paths:
            raise FileNotFoundError(f"no .npz shards found at {path}")

        raw_planes: list[tuple[str, np.ndarray, np.ndarray | None]] = []
        wdl_list: list[np.ndarray] = []
        pol_entries: list[tuple[str, np.ndarray, np.ndarray | None]] = []
        mlh_list: list[np.ndarray] = []
        weight_list: list[np.ndarray] = []

        for shard in shard_paths:
            with np.load(shard) as data:
                if "planes_bits" in data and "planes_tail" in data:
                    bits_arr = np.asarray(data["planes_bits"], dtype=np.uint8)
                    tail_arr = np.asarray(data["planes_tail"], dtype=np.uint8)
                    n_rows = int(bits_arr.shape[0])
                    raw_planes.append(("bitpacked", bits_arr, tail_arr))
                else:
                    planes_arr = np.asarray(data["planes"], dtype=np.uint8)
                    n_rows = int(planes_arr.shape[0])
                    raw_planes.append(("dense", planes_arr, None))
                wdl_arr = np.asarray(data["wdl"], dtype=np.float32)
                if "policy_idx" in data and "policy_prob" in data:
                    pol_entries.append(
                        (
                            "sparse",
                            np.asarray(data["policy_idx"], dtype=np.int16),
                            np.asarray(data["policy_prob"], dtype=np.float16),
                        )
                    )
                else:
                    pol_raw = data["policy"]
                    if pol_raw.ndim == 1:
                        pol_entries.append(("hard", np.asarray(pol_raw, dtype=np.int64), None))
                    else:
                        pol_entries.append(("dense", np.asarray(pol_raw, dtype=np.float32), None))
                mlh_arr = np.asarray(data["mlh"], dtype=np.float32)
                if "weight" in data:
                    w_arr = np.asarray(data["weight"], dtype=np.float32)
                else:
                    w_arr = np.ones(n_rows, dtype=np.float32)

                wdl_list.append(wdl_arr)
                mlh_list.append(mlh_arr)
                weight_list.append(w_arr)

        kinds = {k for k, _, _ in pol_entries}
        self.policy_prob: torch.Tensor | None = None
        if kinds == {"hard"}:
            self.policy = torch.from_numpy(np.concatenate([a for _, a, _ in pol_entries], axis=0))
        elif kinds == {"dense"}:
            self.policy = torch.from_numpy(np.concatenate([a for _, a, _ in pol_entries], axis=0))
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
            self.policy = torch.from_numpy(np.concatenate(idx_list, axis=0))
            self.policy_prob = torch.from_numpy(np.concatenate(prob_list, axis=0))

        plane_kinds = {k for k, _, _ in raw_planes}
        self._planes_dense: torch.Tensor | None = None
        self.planes_bits: torch.Tensor | None = None
        self.planes_tail: torch.Tensor | None = None
        self._bit_shifts_cache: dict[str, torch.Tensor] = {}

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
            self.planes_bits = torch.from_numpy(np.concatenate(bits_list, axis=0))
            self.planes_tail = torch.from_numpy(np.concatenate(tail_list, axis=0))
            self._n_samples = int(self.planes_bits.shape[0])

        self.wdl = torch.from_numpy(np.concatenate(wdl_list, axis=0))
        self.mlh = torch.from_numpy(np.concatenate(mlh_list, axis=0))
        self.weight = torch.from_numpy(np.concatenate(weight_list, axis=0))

    @property
    def planes(self) -> torch.Tensor:
        if self._planes_dense is not None:
            return self._planes_dense
        assert self.planes_bits is not None and self.planes_tail is not None
        unpacked = ((self.planes_bits.unsqueeze(-1) >> self._BIT_SHIFTS_CPU) & 1).reshape(
            self._n_samples, 108, 64
        )
        return torch.cat((unpacked, self.planes_tail), dim=1)

    def fetch_planes(self, idx: torch.Tensor, device: torch.device | str) -> torch.Tensor:
        if self._planes_dense is not None:
            return self._planes_dense[idx].to(device, non_blocking=True).float()
        assert self.planes_bits is not None and self.planes_tail is not None
        bits = self.planes_bits[idx].to(device, non_blocking=True)
        tail = self.planes_tail[idx].to(device, non_blocking=True)
        dev_key = str(bits.device)
        shifts = self._bit_shifts_cache.get(dev_key)
        if shifts is None:
            shifts = self._BIT_SHIFTS_CPU.to(bits.device)
            self._bit_shifts_cache[dev_key] = shifts
        bsz = int(bits.shape[0])
        unpacked = ((bits.unsqueeze(-1) >> shifts) & 1).reshape(bsz, 108, 64).float()
        return torch.cat((unpacked, tail.float()), dim=1)

    def __len__(self) -> int:
        return self._n_samples

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._planes_dense is not None:
            p = self._planes_dense[idx]
        else:
            assert self.planes_bits is not None and self.planes_tail is not None
            u = ((self.planes_bits[idx].unsqueeze(-1) >> self._BIT_SHIFTS_CPU) & 1).reshape(108, 64)
            p = torch.cat((u, self.planes_tail[idx]), dim=0)
        return (
            p,
            self.wdl[idx],
            self.policy[idx],
            self.mlh[idx],
            self.weight[idx],
        )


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
) -> float:
    """Warmup-Stable-Decay multiplier for continual multi-wave training without cosine restarts."""
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(1, int(round(total_steps * min(0.5, max(0.0, decay_frac)))))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return 1.0
    progress = (step - decay_start) / max(1, total_steps - decay_start)
    progress = min(1.0, max(0.0, progress))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def train_stage1(
    cfg: LoopedSmolgenConfig,
    *,
    data_path: Path | None = None,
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
    tier2_start_step: int = 0,
    hard_mine_gamma: float = 0.0,
    qat_start_step: int | None = None,
    loss_cfg: LossConfig = LossConfig(),
    output_finn: Path | None = None,
    quant_mode: str = "int8",
    resume_ckpt: Path | None = None,
    save_ckpt: Path | None = None,
    save_every: int = 0,
    max_ram_shards: int = 0,
    log_every: int = 0,
    compile_model: bool = False,
    zero_history_init: bool = False,
    symmetric_stm: bool = False,
    ema_decay: float = 0.0,
    seed: int = 42,
) -> dict[str, float]:
    """Run Stage-1 transformer training with Tier-1->Tier-2 handoff, MuonAdamW, and optional QAT."""
    if not smoke and data_path is None:
        raise ValueError("pass either data_path or smoke=True")

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model = LoopedSmolgenNet(cfg, qat_enabled=(qat_start_step == 0)).to(device)
    if resume_ckpt is not None and resume_ckpt.is_file():
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=True)
        if isinstance(ckpt, dict) and "ema_model" in ckpt:
            state = ckpt["ema_model"]
        elif isinstance(ckpt, dict) and "model" in ckpt:
            state = ckpt["model"]
        else:
            state = ckpt
        model.load_state_dict(state)
    if zero_history_init:
        with torch.no_grad():
            model.input_proj.weight[:, 13:104].zero_()
    if symmetric_stm:
        with torch.no_grad():
            model.input_proj.weight[:, 108].zero_()

    use_ema = 0.0 < ema_decay < 1.0
    ema_state: dict[str, torch.Tensor] | None = (
        {k: v.detach().float().clone() for k, v in model.state_dict().items()}
        if use_ema
        else None
    )

    optimizer = MuonAdamW.from_model(
        model,
        lr=lr,
        adamw_lr=adamw_lr,
        weight_decay=weight_decay,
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
        def __init__(self, net: LoopedSmolgenNet) -> None:
            super().__init__()
            self.net = net

        def forward(self, planes: torch.Tensor) -> tuple[ModelOutput, ModelOutput]:
            t1, loop_state = self.net.forward_tier1(planes)
            t2 = self.net.forward_tier2(loop_state)
            return t1, t2

    def _build_runner(tier2_active: bool) -> torch.nn.Module:
        mod: torch.nn.Module = _DualTierRunner(model) if tier2_active else _Tier1OnlyRunner(model)
        if compile_model and device.type == "cuda":
            return torch.compile(mod)
        return mod

    tier2_active = tier2_start_step <= 0
    runner: torch.nn.Module = _build_runner(tier2_active)

    dataset: NpzShardDataset | None = None
    n_samples = 0
    perm: torch.Tensor | None = None
    cursor = 0
    perm_gen = torch.Generator(device="cpu").manual_seed(seed)
    base_shards: list[Path] = []
    priority_shards: list[Path] = []
    shard_cursor = 0
    shard_rng = np.random.default_rng(seed)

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
        perm = torch.randperm(n_samples, generator=perm_gen)
        cursor = 0

    if not smoke and data_path is not None:
        all_shards = sorted(data_path.glob("*.npz")) if data_path.is_dir() else [data_path]
        if not all_shards:
            raise FileNotFoundError(f"no .npz shards found at {data_path}")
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
            perm = torch.randperm(n_samples, generator=perm_gen)
            cursor = 0

    first_loss = 0.0
    last_metrics: dict[str, float] = {}
    last_top1 = 0.0
    model.train()

    for step in range(steps):
        need_recompile = False
        if not tier2_active and step >= tier2_start_step:
            tier2_active = True
            need_recompile = True
        if qat_start_step is not None and step == qat_start_step:
            model.set_qat(True)
            need_recompile = True
        if need_recompile:
            if compile_model and device.type == "cuda":
                torch._dynamo.reset()
            runner = _build_runner(tier2_active)

        if lr_schedule == "wsd":
            mult = wsd_lr_multiplier(step, steps, warmup_steps, decay_frac=decay_frac)
        else:
            mult = cosine_lr_multiplier(step, steps, warmup_steps)
        for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
            group["lr"] = base_lr * mult

        if smoke:
            batch = make_synthetic_batch(batch_size, seed=seed + step, device=device)
        else:
            assert dataset is not None and perm is not None
            exhausted = cursor >= n_samples or (
                n_samples >= batch_size and cursor + batch_size > n_samples
            )
            if exhausted:
                if base_shards:
                    _load_next_window()
                    assert dataset is not None and perm is not None
                else:
                    perm = torch.randperm(n_samples, generator=perm_gen)
                    cursor = 0
            end = min(n_samples, cursor + batch_size)
            idx = perm[cursor:end]
            cursor = end
            pol_prob_batch = (
                dataset.policy_prob[idx].to(device, non_blocking=True)
                if dataset.policy_prob is not None
                else None
            )
            batch = TrainingBatch(
                planes=dataset.fetch_planes(idx, device),
                wdl=dataset.wdl[idx].to(device, non_blocking=True),
                policy=dataset.policy[idx].to(device, non_blocking=True),
                mlh=dataset.mlh[idx].to(device, non_blocking=True),
                weight=dataset.weight[idx].to(device, non_blocking=True),
                policy_prob=pol_prob_batch,
            )

        optimizer.zero_grad(set_to_none=True)
        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_bf16
            else nullcontext()
        )
        with autocast_ctx:
            out_t1, out_t2 = runner(batch.planes)
            loss, metrics = compute_multitask_loss(
                out_t1,
                out_t2,
                batch,
                cfg=loss_cfg,
                hard_mine_gamma=hard_mine_gamma,
                use_tier2=tier2_active,
            )

        loss.backward()
        if symmetric_stm and model.input_proj.weight.grad is not None:
            model.input_proj.weight.grad[:, 108].zero_()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if symmetric_stm:
            with torch.no_grad():
                model.input_proj.weight[:, 108].zero_()
        if ema_state is not None:
            eff_decay = min(ema_decay, (1.0 + step) / (10.0 + step))
            alpha = 1.0 - eff_decay
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].lerp_(v.detach().float(), alpha)
                    else:
                        ema_state[k].copy_(v.detach())
                if symmetric_stm and "input_proj.weight" in ema_state:
                    ema_state["input_proj.weight"][:, 108].zero_()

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

        if step == 0:
            first_loss = metrics["total"]
        last_metrics = metrics
        if log_every > 0 and ((step + 1) % log_every == 0 or step == 0 or step + 1 == steps):
            tier_tag = "L2" if tier2_active else "L1"
            print(
                f"step {step + 1}/{steps} [{tier_tag}] total={metrics['total']:.4f} wdl={metrics['wdl']:.4f} "
                f"pol={metrics['policy']:.4f} top1={last_top1 * 100.0:.1f}% mlh={metrics['mlh']:.3f}",
                flush=True,
            )
        if save_every > 0 and save_ckpt is not None and (step + 1) % save_every == 0 and (step + 1) < steps:
            save_ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp_ckpt = save_ckpt.with_suffix(".pt.tmp")
            payload: dict[str, object] = {"model": model.state_dict(), "step": step + 1}
            if ema_state is not None:
                payload["ema_model"] = ema_state
            torch.save(payload, tmp_ckpt)
            tmp_ckpt.replace(save_ckpt)

    summary = {
        "steps": float(steps),
        "initial_loss": first_loss,
        "final_loss": last_metrics.get("total", 0.0),
        "wdl": last_metrics.get("wdl", 0.0),
        "uncertainty_nll": last_metrics.get("uncertainty_nll", 0.0),
        "policy": last_metrics.get("policy", 0.0),
        "policy_top1": last_top1,
        "mlh": last_metrics.get("mlh", 0.0),
        "consistency": last_metrics.get("consistency", 0.0),
    }

    if save_ckpt is not None:
        save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        final_payload: dict[str, object] = {"model": model.state_dict(), "step": steps}
        if ema_state is not None:
            final_payload["ema_model"] = ema_state
        torch.save(final_payload, save_ckpt)

    if output_finn is not None:
        if ema_state is not None:
            model.load_state_dict(ema_state)
        model.eval()
        export_info = export_finn_weights(model, output_finn, quant_mode=quant_mode)
        summary["exported_bytes"] = float(export_info["bytes"])
        summary["exported_tensors"] = float(export_info["tensors"])

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-1 training for Finn LoopedSmolgenNet")
    parser.add_argument(
        "--config",
        choices=("micro", "medium", "looped_deep", "frontier"),
        default="micro",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory or .npz shard path")
    parser.add_argument("--smoke", action="store_true", help="Run synthetic smoke training")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3, help="Muon LR for 2D hidden weights")
    parser.add_argument("--adamw-lr", type=float, default=3e-4, help="AdamW LR for heads/norms/embeds")
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="cosine")
    parser.add_argument(
        "--decay-frac",
        type=float,
        default=0.15,
        help="Final fraction of steps used for decay phase under --lr-schedule wsd",
    )
    parser.add_argument(
        "--tier2-start-step",
        type=int,
        default=0,
        help="Run fast Tier-1-only pass until this step, then enable recurrent Tier-2 loop",
    )
    parser.add_argument(
        "--hard-mine-gamma",
        type=float,
        default=0.0,
        help="Online surprise reweighting exponent (0=uniform, e.g. 0.4 focuses on hard boards)",
    )
    parser.add_argument("--qat-start-step", type=int, default=None)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--save-ckpt", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=0, help="Periodic checkpoint interval in steps")
    parser.add_argument("--max-ram-shards", type=int, default=0, help="Rotate through N shards at a time to bound host RAM (0=load all)")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--output-finn", type=Path, default=None)
    parser.add_argument("--quant-mode", choices=("int8", "fp16"), default="int8")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    parser.add_argument(
        "--zero-history-init",
        action="store_true",
        help="Zero input_proj history channels [13:104] after loading resume checkpoint",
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
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.config == "frontier":
        cfg = LoopedSmolgenConfig.frontier()
    elif args.config == "looped_deep":
        cfg = LoopedSmolgenConfig.looped_deep()
    elif args.config == "medium":
        cfg = LoopedSmolgenConfig.medium()
    else:
        cfg = LoopedSmolgenConfig.micro()

    stats = train_stage1(
        cfg,
        data_path=args.data_dir,
        smoke=args.smoke,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        adamw_lr=args.adamw_lr,
        warmup_steps=args.warmup_steps,
        lr_schedule=args.lr_schedule,
        decay_frac=args.decay_frac,
        tier2_start_step=args.tier2_start_step,
        hard_mine_gamma=args.hard_mine_gamma,
        qat_start_step=args.qat_start_step,
        resume_ckpt=args.resume_ckpt,
        save_ckpt=args.save_ckpt,
        save_every=args.save_every,
        max_ram_shards=args.max_ram_shards,
        log_every=args.log_every,
        output_finn=args.output_finn,
        quant_mode=args.quant_mode,
        compile_model=args.compile,
        zero_history_init=args.zero_history_init,
        symmetric_stm=args.symmetric_stm,
        ema_decay=args.ema_decay,
        seed=args.seed,
    )
    print(
        f"stage1 done steps={int(stats['steps'])} "
        f"initial_loss={stats['initial_loss']:.4f} final_loss={stats['final_loss']:.4f} "
        f"top1={stats['policy_top1'] * 100.0:.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

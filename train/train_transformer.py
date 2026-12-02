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
    consistency_weight: float = 0.35
    huber_delta: float = 10.0


@dataclass(slots=True, frozen=True)
class TrainingBatch:
    planes: torch.Tensor
    wdl: torch.Tensor
    policy: torch.Tensor
    mlh: torch.Tensor
    weight: torch.Tensor

    def to(self, device: torch.device | str) -> TrainingBatch:
        return TrainingBatch(
            planes=self.planes.to(device, non_blocking=True),
            wdl=self.wdl.to(device, non_blocking=True),
            policy=self.policy.to(device, non_blocking=True),
            mlh=self.mlh.to(device, non_blocking=True),
            weight=self.weight.to(device, non_blocking=True),
        )


def compute_multitask_loss(
    out_t1: ModelOutput,
    out_t2: ModelOutput,
    batch: TrainingBatch,
    cfg: LossConfig = LossConfig(),
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted WDL CE, heteroscedastic NLL, policy KL/CE, MLH Huber, and Tier-1->2 consistency."""
    sample_w = batch.weight.float().clamp_min(1e-6)
    norm_w = sample_w / sample_w.mean().clamp_min(1e-6)

    target_wdl = batch.wdl.float()
    wdl_t2_per = -(target_wdl * F.log_softmax(out_t2.wdl_logits.float(), dim=-1)).sum(dim=-1)
    wdl_t1_per = -(target_wdl * F.log_softmax(out_t1.wdl_logits.float(), dim=-1)).sum(dim=-1)

    probs_t2 = F.softmax(out_t2.wdl_logits.float(), dim=-1)
    q_pred = probs_t2[:, 0] - probs_t2[:, 2]
    q_target = target_wdl[:, 0] - target_wdl[:, 2]
    logvar = out_t2.uncertainty_logvar.float()
    het_nll_per = 0.5 * (torch.exp(-logvar) * (q_pred - q_target).pow(2) + logvar)

    if batch.policy.ndim == 1:
        policy_per = F.cross_entropy(out_t2.policy_logits.float(), batch.policy.long(), reduction="none")
    else:
        policy_target = batch.policy.float()
        policy_per = -(policy_target * F.log_softmax(out_t2.policy_logits.float(), dim=-1)).sum(dim=-1)

    mlh_per = F.huber_loss(
        out_t2.mlh.float(), batch.mlh.float(), delta=cfg.huber_delta, reduction="none"
    )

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

    wdl_loss = (wdl_t2_per * norm_w).mean()
    wdl_t1_loss = (wdl_t1_per * norm_w).mean()
    het_loss = (het_nll_per * norm_w).mean()
    policy_loss = (policy_per * norm_w).mean()
    mlh_loss = (mlh_per * norm_w).mean()
    consistency_loss = (cons_per * norm_w).mean()

    total = (
        cfg.wdl_weight * wdl_loss
        + cfg.tier1_wdl_weight * wdl_t1_loss
        + cfg.uncertainty_weight * het_loss
        + cfg.policy_weight * policy_loss
        + cfg.mlh_weight * mlh_loss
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


class NpzShardDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Loads one or more .npz shards containing planes, wdl, policy, mlh, and optional weights."""

    def __init__(self, path: Path | Sequence[Path]) -> None:
        if isinstance(path, Path):
            shard_paths = sorted(path.glob("*.npz")) if path.is_dir() else [path]
        else:
            shard_paths = list(path)
        if not shard_paths:
            raise FileNotFoundError(f"no .npz shards found at {path}")

        planes_list: list[np.ndarray] = []
        wdl_list: list[np.ndarray] = []
        policy_list: list[np.ndarray] = []
        mlh_list: list[np.ndarray] = []
        weight_list: list[np.ndarray] = []

        for shard in shard_paths:
            with np.load(shard) as data:
                planes_arr = np.asarray(data["planes"], dtype=np.uint8)
                wdl_arr = np.asarray(data["wdl"], dtype=np.float32)
                pol_raw = data["policy"]
                policy_arr = (
                    np.asarray(pol_raw, dtype=np.int64)
                    if pol_raw.ndim == 1
                    else np.asarray(pol_raw, dtype=np.float32)
                )
                mlh_arr = np.asarray(data["mlh"], dtype=np.float32)
                if "weight" in data:
                    w_arr = np.asarray(data["weight"], dtype=np.float32)
                else:
                    w_arr = np.ones(planes_arr.shape[0], dtype=np.float32)

                planes_list.append(planes_arr)
                wdl_list.append(wdl_arr)
                policy_list.append(policy_arr)
                mlh_list.append(mlh_arr)
                weight_list.append(w_arr)

        if any(p.ndim == 1 for p in policy_list) and any(p.ndim == 2 for p in policy_list):
            policy_list = [
                np.argmax(p, axis=-1).astype(np.int64) if p.ndim == 2 else p
                for p in policy_list
            ]

        self.planes = torch.from_numpy(np.concatenate(planes_list, axis=0))
        self.wdl = torch.from_numpy(np.concatenate(wdl_list, axis=0))
        self.policy = torch.from_numpy(np.concatenate(policy_list, axis=0))
        self.mlh = torch.from_numpy(np.concatenate(mlh_list, axis=0))
        self.weight = torch.from_numpy(np.concatenate(weight_list, axis=0))

    def __len__(self) -> int:
        return int(self.planes.shape[0])

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.planes[idx],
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
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state)

    optimizer = MuonAdamW.from_model(
        model,
        lr=lr,
        adamw_lr=adamw_lr,
        weight_decay=weight_decay,
    )
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]

    class _DualTierRunner(torch.nn.Module):
        def __init__(self, net: LoopedSmolgenNet) -> None:
            super().__init__()
            self.net = net

        def forward(self, planes: torch.Tensor) -> tuple[ModelOutput, ModelOutput]:
            t1, loop_state = self.net.forward_tier1(planes)
            t2 = self.net.forward_tier2(loop_state)
            return t1, t2

    runner: torch.nn.Module = _DualTierRunner(model)
    if compile_model and device.type == "cuda":
        runner = torch.compile(runner)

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
        if qat_start_step is not None and step == qat_start_step:
            model.set_qat(True)
            if compile_model and device.type == "cuda":
                torch._dynamo.reset()
                runner = torch.compile(_DualTierRunner(model))

        mult = cosine_lr_multiplier(step, steps, warmup_steps)
        for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
            group["lr"] = base_lr * mult

        if smoke:
            batch = make_synthetic_batch(batch_size, seed=seed + step, device=device)
        else:
            assert dataset is not None and perm is not None
            if cursor >= n_samples:
                if base_shards:
                    _load_next_window()
                    assert dataset is not None and perm is not None
                else:
                    perm = torch.randperm(n_samples, generator=perm_gen)
                    cursor = 0
            end = min(n_samples, cursor + batch_size)
            idx = perm[cursor:end]
            cursor = end
            batch = TrainingBatch(
                planes=dataset.planes[idx].to(device, non_blocking=True).float(),
                wdl=dataset.wdl[idx].to(device, non_blocking=True),
                policy=dataset.policy[idx].to(device, non_blocking=True),
                mlh=dataset.mlh[idx].to(device, non_blocking=True),
                weight=dataset.weight[idx].to(device, non_blocking=True),
            )

        optimizer.zero_grad(set_to_none=True)
        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_bf16
            else nullcontext()
        )
        with autocast_ctx:
            out_t1, out_t2 = runner(batch.planes)
            loss, metrics = compute_multitask_loss(out_t1, out_t2, batch, cfg=loss_cfg)

        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        with torch.no_grad():
            pred_top1 = out_t2.policy_logits.argmax(dim=-1)
            tgt_top1 = batch.policy if batch.policy.ndim == 1 else batch.policy.argmax(dim=-1)
            last_top1 = float((pred_top1 == tgt_top1).float().mean().item())

        if step == 0:
            first_loss = metrics["total"]
        last_metrics = metrics
        if log_every > 0 and ((step + 1) % log_every == 0 or step == 0 or step + 1 == steps):
            print(
                f"step {step + 1}/{steps} total={metrics['total']:.4f} wdl={metrics['wdl']:.4f} "
                f"pol={metrics['policy']:.4f} top1={last_top1 * 100.0:.1f}% mlh={metrics['mlh']:.3f}",
                flush=True,
            )
        if save_every > 0 and save_ckpt is not None and (step + 1) % save_every == 0 and (step + 1) < steps:
            save_ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp_ckpt = save_ckpt.with_suffix(".pt.tmp")
            torch.save({"model": model.state_dict(), "step": step + 1}, tmp_ckpt)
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
        torch.save({"model": model.state_dict(), "step": steps}, save_ckpt)

    if output_finn is not None:
        model.eval()
        export_info = export_finn_weights(model, output_finn, quant_mode=quant_mode)
        summary["exported_bytes"] = float(export_info["bytes"])
        summary["exported_tensors"] = float(export_info["tensors"])

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-1 training for Finn LoopedSmolgenNet")
    parser.add_argument("--config", choices=("micro", "medium", "frontier"), default="micro")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory or .npz shard path")
    parser.add_argument("--smoke", action="store_true", help="Run synthetic smoke training")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3, help="Muon LR for 2D hidden weights")
    parser.add_argument("--adamw-lr", type=float, default=3e-4, help="AdamW LR for heads/norms/embeds")
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--qat-start-step", type=int, default=None)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--save-ckpt", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=0, help="Periodic checkpoint interval in steps")
    parser.add_argument("--max-ram-shards", type=int, default=0, help="Rotate through N shards at a time to bound host RAM (0=load all)")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--output-finn", type=Path, default=None)
    parser.add_argument("--quant-mode", choices=("int8", "fp16"), default="int8")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.config == "frontier":
        cfg = LoopedSmolgenConfig.frontier()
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
        qat_start_step=args.qat_start_step,
        resume_ckpt=args.resume_ckpt,
        save_ckpt=args.save_ckpt,
        save_every=args.save_every,
        max_ram_shards=args.max_ram_shards,
        log_every=args.log_every,
        output_finn=args.output_finn,
        quant_mode=args.quant_mode,
        compile_model=args.compile,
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

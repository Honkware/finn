"""Muon orthogonalized momentum paired with AdamW for embeddings, norms, biases, and heads."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315
_ADAMW_NAME_TOKENS = ("embed", "norm", "bias", "head", "input_proj", "smolgen_weight_gen")


def newton_schulz_5(grad: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate the nearest semi-orthogonal matrix to grad via 5 quintic Newton-Schulz steps."""
    if grad.ndim != 2:
        raise ValueError(f"newton_schulz_5 expects a 2D tensor, got shape {tuple(grad.shape)}")

    work_dtype = torch.bfloat16 if grad.is_cuda else torch.float32
    x = grad.to(dtype=work_dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.mT

    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.mT
        poly = _NS_B * gram + _NS_C * (gram @ gram)
        x = _NS_A * x + poly @ x

    if transposed:
        x = x.mT
    return x.to(dtype=grad.dtype)


def newton_schulz_5_batched(grads: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz orthogonalization over [N, R, C] matrices."""
    if grads.ndim != 3:
        raise ValueError(f"newton_schulz_5_batched expects a 3D tensor, got shape {tuple(grads.shape)}")

    work_dtype = torch.bfloat16 if grads.is_cuda else torch.float32
    x = grads.to(dtype=work_dtype)
    transposed = x.shape[1] > x.shape[2]
    if transposed:
        x = x.transpose(1, 2).contiguous()

    inv_norm = (x.float().flatten(1).norm(dim=1) + eps).reciprocal().to(dtype=work_dtype).view(-1, 1, 1)
    x = x * inv_norm
    for _ in range(steps):
        gram = torch.bmm(x, x.transpose(1, 2))
        poly = _NS_B * gram + _NS_C * torch.bmm(gram, gram)
        x = _NS_A * x + torch.bmm(poly, x)

    if transposed:
        x = x.transpose(1, 2)
    return x.to(dtype=grads.dtype)


class MuonAdamW(Optimizer):
    """Hybrid optimizer: Muon on 2D hidden matrices (min dim >= 32), AdamW everywhere else."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 3e-3,
        adamw_lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        min_muon_dim: int = 32,
    ) -> None:
        if lr <= 0.0 or adamw_lr <= 0.0:
            raise ValueError(f"learning rates must be positive: lr={lr}, adamw_lr={adamw_lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")

        defaults = {
            "lr": lr,
            "adamw_lr": adamw_lr,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "min_muon_dim": min_muon_dim,
            "use_muon": None,
        }

        raw_params = list(params)
        if raw_params and isinstance(raw_params[0], dict):
            param_groups = raw_params
        else:
            muon_list: list[torch.Tensor] = []
            adamw_list: list[torch.Tensor] = []
            for p in raw_params:
                if not isinstance(p, torch.Tensor):
                    raise TypeError(f"expected Tensor or param group dict, got {type(p).__name__}")
                if p.ndim == 2 and min(p.shape) >= min_muon_dim:
                    muon_list.append(p)
                else:
                    adamw_list.append(p)
            param_groups = []
            if muon_list:
                param_groups.append({"params": muon_list, "lr": lr, "use_muon": True})
            if adamw_list:
                param_groups.append({"params": adamw_list, "lr": adamw_lr, "use_muon": False})

        super().__init__(param_groups, defaults)

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        lr: float = 3e-3,
        adamw_lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        min_muon_dim: int = 32,
    ) -> MuonAdamW:
        """Partition model parameters so only 2D hidden trunk weights use Muon."""
        muon_params: list[nn.Parameter] = []
        adamw_decay: list[nn.Parameter] = []
        adamw_no_decay: list[nn.Parameter] = []
        seen: set[int] = set()

        for name, param in model.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            lower = name.lower()
            is_excluded = any(tok in lower for tok in _ADAMW_NAME_TOKENS)
            if not is_excluded and param.ndim == 2 and min(param.shape) >= min_muon_dim:
                muon_params.append(param)
            elif param.ndim >= 2 and not lower.endswith("bias") and "norm" not in lower:
                adamw_decay.append(param)
            else:
                adamw_no_decay.append(param)

        groups: list[dict[str, Any]] = []
        if muon_params:
            groups.append({"params": muon_params, "lr": lr, "weight_decay": weight_decay, "use_muon": True})
        if adamw_decay:
            groups.append(
                {"params": adamw_decay, "lr": adamw_lr, "weight_decay": weight_decay, "use_muon": False}
            )
        if adamw_no_decay:
            groups.append(
                {"params": adamw_no_decay, "lr": adamw_lr, "weight_decay": 0.0, "use_muon": False}
            )
        return cls(
            groups,
            lr=lr,
            adamw_lr=adamw_lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            min_muon_dim=min_muon_dim,
        )

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            wd: float = group["weight_decay"]
            momentum: float = group["momentum"]
            nesterov: bool = group["nesterov"]
            ns_steps: int = group["ns_steps"]
            beta1, beta2 = group["betas"]
            eps: float = group["eps"]
            min_dim: int = group["min_muon_dim"]
            group_muon: bool | None = group["use_muon"]

            muon_buckets: dict[
                tuple[tuple[int, ...], torch.dtype, torch.device],
                tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
            ] = {}
            adamw_buckets: dict[
                tuple[int, torch.dtype, torch.device, bool],
                tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
            ] = {}

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("MuonAdamW does not support sparse gradients")

                use_muon = (
                    (p.ndim == 2 and min(p.shape) >= min_dim)
                    if group_muon is None
                    else bool(group_muon and p.ndim == 2 and min(p.shape) >= min_dim)
                )

                state = self.state[p]
                if use_muon:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    bkey = (tuple(p.shape), p.dtype, p.device)
                    bucket = muon_buckets.get(bkey)
                    if bucket is None:
                        bucket = ([], [], [])
                        muon_buckets[bkey] = bucket
                    bucket[0].append(p)
                    bucket[1].append(grad)
                    bucket[2].append(state["momentum_buffer"])
                else:
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    step_num = int(state["step"])
                    apply_wd = wd != 0.0 and p.ndim >= 2
                    akey = (step_num, p.dtype, p.device, apply_wd)
                    abucket = adamw_buckets.get(akey)
                    if abucket is None:
                        abucket = ([], [], [], [])
                        adamw_buckets[akey] = abucket
                    abucket[0].append(p)
                    abucket[1].append(grad)
                    abucket[2].append(state["exp_avg"])
                    abucket[3].append(state["exp_avg_sq"])

            for (shape, _dtype, _dev), (params, grads, bufs) in muon_buckets.items():
                torch._foreach_mul_(bufs, momentum)
                torch._foreach_add_(bufs, grads)
                updates = torch._foreach_add(grads, bufs, alpha=momentum) if nesterov else bufs
                orthos = newton_schulz_5_batched(torch.stack(updates, dim=0), steps=ns_steps).unbind(0)
                aspect_scale = max(1.0, shape[0] / shape[1]) ** 0.5
                if wd != 0.0:
                    torch._foreach_mul_(params, 1.0 - lr * wd)
                torch._foreach_add_(params, orthos, alpha=-lr * aspect_scale)

            for (step_num, _dtype, _dev, apply_wd), (
                params,
                grads,
                exp_avgs,
                exp_avg_sqs,
            ) in adamw_buckets.items():
                if apply_wd:
                    torch._foreach_mul_(params, 1.0 - lr * wd)
                torch._foreach_mul_(exp_avgs, beta1)
                torch._foreach_add_(exp_avgs, grads, alpha=1.0 - beta1)
                torch._foreach_mul_(exp_avg_sqs, beta2)
                torch._foreach_addcmul_(exp_avg_sqs, grads, grads, 1.0 - beta2)
                bias_c1 = 1.0 - beta1**step_num
                bias_c2 = 1.0 - beta2**step_num
                denoms = torch._foreach_sqrt(exp_avg_sqs)
                torch._foreach_div_(denoms, bias_c2**0.5)
                torch._foreach_add_(denoms, eps)
                torch._foreach_addcdiv_(params, exp_avgs, denoms, -lr / bias_c1)

        return loss

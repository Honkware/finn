"""Muon / NorMuon orthogonalized momentum paired with AdamW for embeddings, norms, biases, and heads."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315
_ADAMW_NAME_TOKENS = ("embed", "norm", "bias", "head", "input_proj", "smolgen_weight_gen")
_COMPILED_BATCHED_NS5: Any = None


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


def _ns5_bmm_canonical(x: torch.Tensor, ns_steps: int, eps: float) -> torch.Tensor:
    norms = x.float().flatten(1).norm(dim=1).clamp_min(eps).view(-1, 1, 1).to(dtype=x.dtype)
    x = x / norms
    for _ in range(ns_steps):
        a = torch.bmm(x, x.transpose(1, 2))
        b = torch.baddbmm(a, a, a, beta=_NS_B, alpha=_NS_C)
        x = torch.baddbmm(x, b, x, beta=_NS_A, alpha=1.0)
    return x


def _batched_muon_bucket_core(
    x: torch.Tensor,
    v_stack: torch.Tensor,
    *,
    ns_steps: int,
    normuon_beta2: float,
    step: int,
    eps: float,
    reduce_dim: int,
    compile_ns: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched quintic Newton-Schulz and optional NorMuon second-moment normalization on (B, r, c)."""
    global _COMPILED_BATCHED_NS5
    if compile_ns and x.is_cuda and hasattr(torch, "compile"):
        if _COMPILED_BATCHED_NS5 is None:
            _COMPILED_BATCHED_NS5 = torch.compile(_ns5_bmm_canonical, dynamic=True)
        orth_raw = _COMPILED_BATCHED_NS5(x, ns_steps, eps)
    else:
        orth_raw = _ns5_bmm_canonical(x, ns_steps, eps)

    if normuon_beta2 <= 0.0:
        return orth_raw, v_stack

    orth = orth_raw.float()
    frob_before = orth.flatten(1).norm(dim=1).clamp_min(eps).view(-1, 1, 1)
    v_cur = orth.square().mean(dim=reduce_dim, keepdim=True)
    v_new = v_stack.lerp(v_cur, 1.0 - normuon_beta2)
    v_hat = v_new / (1.0 - (normuon_beta2**step))
    orth = orth / (v_hat.sqrt() + eps)
    frob_after = orth.flatten(1).norm(dim=1).clamp_min(eps).view(-1, 1, 1)
    orth = orth * (frob_before / frob_after)
    return orth, v_new


class MuonAdamW(Optimizer):
    """Hybrid optimizer: Muon/NorMuon on 2D hidden matrices (min dim >= 32), AdamW everywhere else."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 3e-3,
        adamw_lr: float = 3e-4,
        momentum: float = 0.95,
        normuon_beta2: float = 0.0,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        min_muon_dim: int = 32,
        compile_ns: bool = True,
    ) -> None:
        if lr <= 0.0 or adamw_lr <= 0.0:
            raise ValueError(f"learning rates must be positive: lr={lr}, adamw_lr={adamw_lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        if not 0.0 <= normuon_beta2 < 1.0:
            raise ValueError(f"normuon_beta2 must be in [0, 1), got {normuon_beta2}")

        defaults = {
            "lr": lr,
            "adamw_lr": adamw_lr,
            "momentum": momentum,
            "normuon_beta2": normuon_beta2,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "min_muon_dim": min_muon_dim,
            "compile_ns": compile_ns,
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
        normuon_beta2: float = 0.0,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        min_muon_dim: int = 32,
        compile_ns: bool = True,
    ) -> MuonAdamW:
        """Partition model parameters so only 2D hidden trunk weights use Muon/NorMuon."""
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
            normuon_beta2=normuon_beta2,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            min_muon_dim=min_muon_dim,
            compile_ns=compile_ns,
        )

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = float(group["lr"])
            wd: float = float(group["weight_decay"])
            momentum: float = float(group["momentum"])
            normuon_beta2: float = float(group.get("normuon_beta2", 0.0))
            nesterov: bool = bool(group["nesterov"])
            ns_steps: int = int(group["ns_steps"])
            beta1, beta2 = group["betas"]
            eps: float = float(group["eps"])
            min_dim: int = int(group["min_muon_dim"])
            compile_ns: bool = bool(group.get("compile_ns", True))
            group_muon: bool | None = group["use_muon"]

            muon_buckets: dict[
                tuple[int, int, torch.dtype, torch.device, int],
                list[tuple[torch.Tensor, torch.Tensor, bool]],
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
                    m_dim, n_dim = p.shape
                    if "momentum_buffer" not in state:
                        state["step"] = 0
                        state["momentum_buffer"] = torch.zeros_like(p)
                    elif "step" not in state:
                        state["step"] = 0
                    if normuon_beta2 > 0.0 and "second_moment" not in state:
                        v_shape = (m_dim, 1) if m_dim >= n_dim else (1, n_dim)
                        state["second_moment"] = torch.zeros(v_shape, dtype=torch.float32, device=p.device)
                    r, c = (n_dim, m_dim) if m_dim > n_dim else (m_dim, n_dim)
                    bkey = (r, c, p.dtype, p.device, int(state["step"]))
                    muon_buckets.setdefault(bkey, []).append((p, grad, m_dim > n_dim))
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

            for (r, c, dtype, dev, prev_step), items in muon_buckets.items():
                step_num = prev_step + 1
                p_list = [p for p, _, _ in items]
                g_list = [g for _, g, _ in items]
                buf_list = [self.state[p]["momentum_buffer"] for p in p_list]
                for p in p_list:
                    self.state[p]["step"] = step_num

                torch._foreach_mul_(buf_list, momentum)
                torch._foreach_add_(buf_list, g_list)
                updates = torch._foreach_add(g_list, buf_list, alpha=momentum) if nesterov else buf_list

                work_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
                x_stack = torch.stack(
                    [(u.T if tr else u).to(dtype=work_dtype) for u, (_, _, tr) in zip(updates, items, strict=True)],
                    dim=0,
                )
                if normuon_beta2 > 0.0:
                    v_stack = torch.stack(
                        [
                            (self.state[p]["second_moment"].T if tr else self.state[p]["second_moment"])
                            for p, _, tr in items
                        ],
                        dim=0,
                    )
                else:
                    v_stack = torch.empty((len(items), 1, 1), dtype=torch.float32, device=dev)
                reduce_dim = -1 if r == c else -2

                orth_stack, v_new_stack = _batched_muon_bucket_core(
                    x_stack,
                    v_stack,
                    ns_steps=ns_steps,
                    normuon_beta2=normuon_beta2,
                    step=step_num,
                    eps=eps,
                    reduce_dim=reduce_dim,
                    compile_ns=compile_ns,
                )

                orth_typed = orth_stack.to(dtype=dtype)
                orth_list: list[torch.Tensor] = []
                for idx, (p, _, tr) in enumerate(items):
                    if normuon_beta2 > 0.0:
                        v_dst = self.state[p]["second_moment"]
                        v_dst.copy_(v_new_stack[idx].T if tr else v_new_stack[idx])
                    orth_list.append(orth_typed[idx].T if tr else orth_typed[idx])

                aspect_scale = math.sqrt(c / r)
                if wd != 0.0:
                    torch._foreach_mul_(p_list, 1.0 - lr * wd)
                torch._foreach_add_(p_list, orth_list, alpha=-lr * aspect_scale)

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

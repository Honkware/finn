"""Muon / NorMuon orthogonalized momentum paired with AdamW for embeddings, norms, biases, and heads."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315
# Polar Express BF16-safe minimax quintic schedules (Amsel et al. 2025, safety=1.02).
_POLAR_EXPRESS_SAFETY = 1.02
_POLAR_EXPRESS_4: tuple[tuple[float, float, float], ...] = (
    (3.9767473040687644, -10.807628976384445, 7.811273829178425),
    (4.0562822501501365, -11.469142330770982, 8.624277483334456),
    (3.6081399749522980, -8.247927371345753, 5.758009050478160),
    (2.5768374410434770, -3.0340742680597046, 1.487863940782558),
)
_POLAR_EXPRESS_5: tuple[tuple[float, float, float], ...] = (
    (4.0163286302693320, -11.114639501901138, 8.078703028494552),
    (4.0966552028747160, -11.794944356533497, 8.919540928514534),
    (4.0966552028747160, -11.794944356533497, 8.919540928514534),
    (3.7101320899240835, -8.919430109300870, 6.346240953734786),
    (2.7626907872601510, -3.6078025190603045, 1.896804630313606),
)
_ADAMW_NAME_TOKENS = ("embed", "norm", "bias", "head", "input_proj", "smolgen_weight_gen")
_COMPILED_BATCHED_NS5: Any = None
_COMPILED_BATCHED_PE: Any = None


def _polar_express_schedule(steps: int) -> tuple[tuple[float, float, float], ...]:
    if steps <= 4:
        return _POLAR_EXPRESS_4[: max(1, steps)]
    if steps == 5:
        return _POLAR_EXPRESS_5
    # Repeat final contraction step if >5 steps are explicitly requested.
    return _POLAR_EXPRESS_5 + (_POLAR_EXPRESS_5[-1],) * (steps - 5)


def newton_schulz_5(
    grad: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    *,
    polar_express: bool = False,
) -> torch.Tensor:
    """Approximate the nearest semi-orthogonal matrix via quintic Newton-Schulz or Polar Express."""
    if grad.ndim != 2:
        raise ValueError(f"newton_schulz_5 expects a 2D tensor, got shape {tuple(grad.shape)}")

    work_dtype = torch.bfloat16 if grad.is_cuda else torch.float32
    x = grad.to(dtype=work_dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.mT

    if polar_express:
        norm = x.float().norm().clamp_min(eps) * _POLAR_EXPRESS_SAFETY
        x = x / norm.to(dtype=work_dtype)
        for a, b, c in _polar_express_schedule(steps):
            gram = x @ x.mT
            poly = b * gram + c * (gram @ gram)
            x = a * x + poly @ x
    else:
        x = x / (x.norm() + eps)
        for _ in range(steps):
            gram = x @ x.mT
            poly = _NS_B * gram + _NS_C * (gram @ gram)
            x = _NS_A * x + poly @ x

    if transposed:
        x = x.mT
    return x.to(dtype=grad.dtype)


def polar_express_4(grad: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """4-step Polar Express orthogonalization cutting NS FLOPs by 20% with tighter spectral bounds."""
    return newton_schulz_5(grad, steps=4, eps=eps, polar_express=True)


def newton_schulz_5_batched(
    grads: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    *,
    polar_express: bool = False,
) -> torch.Tensor:
    """Batched quintic Newton-Schulz or Polar Express orthogonalization over [N, R, C] matrices."""
    if grads.ndim != 3:
        raise ValueError(f"newton_schulz_5_batched expects a 3D tensor, got shape {tuple(grads.shape)}")

    work_dtype = torch.bfloat16 if grads.is_cuda else torch.float32
    x = grads.to(dtype=work_dtype)
    transposed = x.shape[1] > x.shape[2]
    if transposed:
        x = x.transpose(1, 2).contiguous()

    if polar_express:
        inv_norm = (
            (x.float().flatten(1).norm(dim=1).clamp_min(eps) * _POLAR_EXPRESS_SAFETY)
            .reciprocal()
            .to(dtype=work_dtype)
            .view(-1, 1, 1)
        )
        x = x * inv_norm
        for a, b, c in _polar_express_schedule(steps):
            gram = torch.bmm(x, x.transpose(1, 2))
            poly = b * gram + c * torch.bmm(gram, gram)
            x = a * x + torch.bmm(poly, x)
    else:
        inv_norm = (x.float().flatten(1).norm(dim=1) + eps).reciprocal().to(dtype=work_dtype).view(-1, 1, 1)
        x = x * inv_norm
        for _ in range(steps):
            gram = torch.bmm(x, x.transpose(1, 2))
            poly = _NS_B * gram + _NS_C * torch.bmm(gram, gram)
            x = _NS_A * x + torch.bmm(poly, x)

    if transposed:
        x = x.transpose(1, 2)
    return x.to(dtype=grads.dtype)


def polar_express_4_batched(grads: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Batched 4-step Polar Express orthogonalization over [N, R, C] matrices."""
    return newton_schulz_5_batched(grads, steps=4, eps=eps, polar_express=True)


def _ns5_bmm_canonical(x: torch.Tensor, ns_steps: int, eps: float) -> torch.Tensor:
    norms = x.float().flatten(1).norm(dim=1).clamp_min(eps).view(-1, 1, 1).to(dtype=x.dtype)
    x = x / norms
    for _ in range(ns_steps):
        a = torch.bmm(x, x.transpose(1, 2))
        b = torch.baddbmm(a, a, a, beta=_NS_B, alpha=_NS_C)
        x = torch.baddbmm(x, b, x, beta=_NS_A, alpha=1.0)
    return x


def _polar_express_bmm_canonical(x: torch.Tensor, ns_steps: int, eps: float) -> torch.Tensor:
    norms = (
        (x.float().flatten(1).norm(dim=1).clamp_min(eps) * _POLAR_EXPRESS_SAFETY)
        .view(-1, 1, 1)
        .to(dtype=x.dtype)
    )
    x = x / norms
    for ca, cb, cc in _polar_express_schedule(ns_steps):
        a = torch.bmm(x, x.transpose(1, 2))
        b = torch.baddbmm(a, a, a, beta=cb, alpha=cc)
        x = torch.baddbmm(x, b, x, beta=ca, alpha=1.0)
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
    polar_express: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched Polar Express / Newton-Schulz and optional NorMuon second-moment normalization."""
    global _COMPILED_BATCHED_NS5, _COMPILED_BATCHED_PE
    if polar_express:
        if compile_ns and x.is_cuda and hasattr(torch, "compile"):
            if _COMPILED_BATCHED_PE is None:
                _COMPILED_BATCHED_PE = torch.compile(_polar_express_bmm_canonical, dynamic=True)
            orth_raw = _COMPILED_BATCHED_PE(x, ns_steps, eps)
        else:
            orth_raw = _polar_express_bmm_canonical(x, ns_steps, eps)
    else:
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


@torch.no_grad()
def apply_qk_clip(
    model: nn.Module,
    max_logit: float = 100.0,
    *,
    alpha: float = 0.5,
) -> int:
    """Apply Kimi-K2 QK-Clip to attention Q/K head weights to prevent FP8/BF16 logit explosion.

    Uses per-head max attention logits recorded on attention modules (``last_qk_max``) when
    available, falling back to a batched spectral-norm upper bound on ``(W_Q^h, W_K^h)``.
    Returns the total number of attention heads clipped.
    """
    if max_logit <= 0.0:
        return 0
    clipped_heads = 0
    alpha_f = min(1.0, max(0.0, float(alpha)))
    beta_f = 1.0 - alpha_f

    for mod in model.modules():
        qkv = getattr(mod, "qkv", None)
        n_heads = getattr(mod, "n_heads", None)
        d_head = getattr(mod, "d_head", None)
        if not isinstance(qkv, nn.Linear) or n_heads is None or d_head is None:
            continue
        w = qkv.weight
        d_model = int(n_heads) * int(d_head)
        if w.shape[0] != 3 * d_model:
            continue

        obs_max = getattr(mod, "last_qk_max", None)
        if isinstance(obs_max, torch.Tensor) and obs_max.numel() == n_heads:
            head_max = obs_max.detach().to(device=w.device, dtype=torch.float32).reshape(n_heads)
            mod.last_qk_max = None
        else:
            # Estimate per-head spectral norm upper bound ||W_Q^h||_2 * ||W_K^h||_2 * d_model / sqrt(d_head).
            wq = w[:d_model].detach().float().view(n_heads, d_head, -1)
            wk = w[d_model : 2 * d_model].detach().float().view(n_heads, d_head, -1)
            uq = torch.ones((n_heads, d_head, 1), device=w.device, dtype=torch.float32)
            uk = torch.ones((n_heads, d_head, 1), device=w.device, dtype=torch.float32)
            for _ in range(3):
                vq = torch.bmm(wq.transpose(1, 2), uq)
                vq = vq / vq.norm(dim=1, keepdim=True).clamp_min(1e-8)
                uq = torch.bmm(wq, vq)
                uq = uq / uq.norm(dim=1, keepdim=True).clamp_min(1e-8)
                vk = torch.bmm(wk.transpose(1, 2), uk)
                vk = vk / vk.norm(dim=1, keepdim=True).clamp_min(1e-8)
                uk = torch.bmm(wk, vk)
                uk = uk / uk.norm(dim=1, keepdim=True).clamp_min(1e-8)
            sq = torch.bmm(uq.transpose(1, 2), torch.bmm(wq, vq)).squeeze(-1).squeeze(-1).abs()
            sk = torch.bmm(uk.transpose(1, 2), torch.bmm(wk, vk)).squeeze(-1).squeeze(-1).abs()
            head_max = sq * sk * (float(w.shape[1]) / (float(d_head) ** 0.5))

        over = head_max > float(max_logit)
        if not bool(over.any().item()):
            continue
        eta = (float(max_logit) / head_max.clamp_min(float(max_logit))).clamp(max=1.0)
        q_scale = torch.where(over, eta.pow(alpha_f), torch.ones_like(eta)).to(dtype=w.dtype)
        k_scale = torch.where(over, eta.pow(beta_f), torch.ones_like(eta)).to(dtype=w.dtype)

        w_q_view = w[:d_model].view(n_heads, d_head, -1)
        w_k_view = w[d_model : 2 * d_model].view(n_heads, d_head, -1)
        w_q_view.mul_(q_scale.view(n_heads, 1, 1))
        w_k_view.mul_(k_scale.view(n_heads, 1, 1))
        clipped_heads += int(over.sum().item())

    return clipped_heads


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
        ns_steps: int | None = None,
        polar_express: bool = True,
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

        resolved_ns_steps = (4 if polar_express else 5) if ns_steps is None else int(ns_steps)
        defaults = {
            "lr": lr,
            "adamw_lr": adamw_lr,
            "momentum": momentum,
            "normuon_beta2": normuon_beta2,
            "nesterov": nesterov,
            "ns_steps": resolved_ns_steps,
            "polar_express": polar_express,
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
        ns_steps: int | None = None,
        polar_express: bool = True,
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
            polar_express=polar_express,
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
            polar_express: bool = bool(group.get("polar_express", True))
            beta1, beta2 = group["betas"]
            eps: float = float(group["eps"])
            min_dim: int = int(group["min_muon_dim"])
            compile_ns: bool = bool(group.get("compile_ns", True))
            group_muon: bool | None = group["use_muon"]

            muon_buckets: dict[
                tuple[int, int, torch.dtype, torch.device, int],
                list[tuple[torch.Tensor, torch.Tensor]],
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
                    bkey = (m_dim, n_dim, p.dtype, p.device, int(state["step"]))
                    muon_buckets.setdefault(bkey, []).append((p, grad))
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

            for (m_dim, n_dim, dtype, dev, prev_step), items in muon_buckets.items():
                step_num = prev_step + 1
                tr = m_dim > n_dim
                p_list = [p for p, _ in items]
                g_list = [g for _, g in items]
                buf_list = [self.state[p]["momentum_buffer"] for p in p_list]
                for p in p_list:
                    self.state[p]["step"] = step_num

                torch._foreach_mul_(buf_list, momentum)
                torch._foreach_add_(buf_list, g_list)
                updates = torch._foreach_add(g_list, buf_list, alpha=momentum) if nesterov else buf_list

                work_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
                x_stack = torch.stack(
                    [(u.T if tr else u).to(dtype=work_dtype) for u in updates],
                    dim=0,
                )
                if normuon_beta2 > 0.0:
                    v_stack = torch.stack(
                        [
                            (self.state[p]["second_moment"].T if tr else self.state[p]["second_moment"])
                            for p in p_list
                        ],
                        dim=0,
                    )
                else:
                    v_stack = torch.empty((len(items), 1, 1), dtype=torch.float32, device=dev)
                reduce_dim = -1 if m_dim == n_dim else -2

                orth_stack, v_new_stack = _batched_muon_bucket_core(
                    x_stack,
                    v_stack,
                    ns_steps=ns_steps,
                    normuon_beta2=normuon_beta2,
                    step=step_num,
                    eps=eps,
                    reduce_dim=reduce_dim,
                    compile_ns=compile_ns,
                    polar_express=polar_express,
                )

                orth_typed = orth_stack.to(dtype=dtype)
                orth_list: list[torch.Tensor] = []
                for idx, p in enumerate(p_list):
                    if normuon_beta2 > 0.0:
                        v_dst = self.state[p]["second_moment"]
                        v_dst.copy_(v_new_stack[idx].T if tr else v_new_stack[idx])
                    orth_list.append(orth_typed[idx].T if tr else orth_typed[idx])

                aspect_scale = max(1.0, m_dim / n_dim) ** 0.5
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

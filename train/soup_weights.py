"""Weight-space checkpoint averaging (model soup) with Zero-FLOP 3-Head Bayesian Polish."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from train.models.looped_smolgen import (
    LoopedSmolgenConfig,
    LoopedSmolgenNet,
    export_finn_weights,
)


def _extract_state_dict(
    ckpt: object,
    *,
    use_raw: bool = False,
) -> dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        if not use_raw and "ema_model" in ckpt and isinstance(ckpt["ema_model"], dict):
            return ckpt["ema_model"]
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            return ckpt["model"]
        return {k: v for k, v in ckpt.items() if isinstance(v, torch.Tensor)}
    raise TypeError(f"unsupported checkpoint payload type: {type(ckpt)!r}")


def _blend_state_dicts_f32(
    states: Sequence[dict[str, torch.Tensor]],
    norm_w: Sequence[float],
    *,
    symmetric_stm: bool = False,
) -> dict[str, torch.Tensor]:
    ref_sd = states[0]
    avg_f32: dict[str, torch.Tensor] = {}
    for k, ref_t in ref_sd.items():
        if ref_t.is_floating_point():
            acc = torch.zeros(ref_t.shape, dtype=torch.float32)
            for w_i, sd in zip(norm_w, states, strict=True):
                acc.add_(sd[k].float(), alpha=w_i)
            avg_f32[k] = acc
        else:
            avg_f32[k] = ref_t.clone()
    if symmetric_stm and "input_proj.weight" in avg_f32:
        avg_f32["input_proj.weight"][:, 108].zero_()
    return avg_f32


def fold_bayesian_calibration(
    state_dict: dict[str, torch.Tensor],
    *,
    policy_temp: float = 1.0,
    wdl_temp: float = 1.0,
    delta_logvar: float = 0.0,
    delta_wdl_bias: Sequence[float] = (0.0, 0.0, 0.0),
    mlh_scale: float = 1.0,
    mlh_bias: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Fold fitted policy/WDL temperatures, WDL/logvar biases, and MLH affine transform into head weights."""
    pol_t = float(policy_temp)
    wdl_t = float(wdl_temp)
    d_lv = float(delta_logvar)
    d_wdl = [float(x) for x in delta_wdl_bias]
    m_scale = float(mlh_scale)
    m_bias = float(mlh_bias)

    if not math.isfinite(pol_t) or pol_t <= 0.0:
        raise ValueError(f"policy_temp must be finite positive, got {policy_temp}")
    if not math.isfinite(wdl_t) or wdl_t <= 0.0:
        raise ValueError(f"wdl_temp must be finite positive, got {wdl_temp}")
    if not math.isfinite(d_lv):
        raise ValueError(f"delta_logvar must be finite, got {delta_logvar}")
    if len(d_wdl) != 3 or not all(math.isfinite(x) for x in d_wdl):
        raise ValueError(f"delta_wdl_bias must be 3 finite floats, got {delta_wdl_bias!r}")
    if not math.isfinite(m_scale) or m_scale <= 0.0:
        raise ValueError(f"mlh_scale must be finite positive, got {mlh_scale}")
    if not math.isfinite(m_bias):
        raise ValueError(f"mlh_bias must be finite, got {mlh_bias}")

    out: dict[str, torch.Tensor] = {k: v.clone() for k, v in state_dict.items()}

    if abs(pol_t - 1.0) > 1e-7:
        pol_scale = 1.0 / math.sqrt(pol_t)
        for key in (
            "policy_head.from_proj.weight",
            "policy_head.to_proj.weight",
            "policy_head.underpromo_proj.weight",
        ):
            if key in out:
                t = out[key]
                out[key] = (t.float() * pol_scale).to(dtype=t.dtype)

    has_wdl_bias = any(abs(x) > 1e-7 for x in d_wdl)
    has_mlh_scale = abs(m_scale - 1.0) > 1e-7
    has_mlh_bias = abs(m_bias) > 1e-7

    if (
        abs(wdl_t - 1.0) > 1e-7 or has_mlh_scale
    ) and "value_head.weight" in out:
        w = out["value_head.weight"]
        w_f32 = w.float().clone()
        if abs(wdl_t - 1.0) > 1e-7:
            w_f32[:3, :].mul_(1.0 / wdl_t)
        if has_mlh_scale and w_f32.shape[0] > 4:
            w_f32[4, :].mul_(m_scale)
        out["value_head.weight"] = w_f32.to(dtype=w.dtype)

    if (
        abs(wdl_t - 1.0) > 1e-7
        or has_wdl_bias
        or abs(d_lv) > 1e-7
        or has_mlh_scale
        or has_mlh_bias
    ) and "value_head.bias" in out:
        b = out["value_head.bias"]
        b_f32 = b.float().clone()
        if abs(wdl_t - 1.0) > 1e-7:
            b_f32[:3].mul_(1.0 / wdl_t)
        if has_wdl_bias:
            b_f32[:3].add_(torch.tensor(d_wdl, dtype=torch.float32, device=b_f32.device))
        if abs(d_lv) > 1e-7 and b_f32.numel() > 3:
            b_f32[3] = b_f32[3] + d_lv
        if b_f32.numel() > 4:
            if has_mlh_scale:
                b_f32[4] = b_f32[4] * m_scale
            if has_mlh_bias:
                b_f32[4] = b_f32[4] + m_bias
        out["value_head.bias"] = b_f32.to(dtype=b.dtype)

    return out


def _generate_simplex_candidates(
    n_models: int,
    *,
    base_weights: Sequence[float] | None,
    max_candidates: int = 25,
    seed: int = 42,
) -> list[list[float]]:
    if n_models <= 1:
        return [[1.0]]
    seen: set[tuple[int, ...]] = set()
    candidates: list[list[float]] = []

    def _add(raw_w: Sequence[float]) -> None:
        if len(candidates) >= max_candidates:
            return
        vals = [max(0.0, float(v)) for v in raw_w]
        s = sum(vals)
        if s <= 0.0:
            return
        norm = [v / s for v in vals]
        key = tuple(round(v * 10000) for v in norm)
        if key not in seen:
            seen.add(key)
            candidates.append(norm)

    _add([1.0] * n_models)
    if base_weights is not None:
        _add(base_weights)
    for i in range(n_models):
        vec = [0.0] * n_models
        vec[i] = 1.0
        _add(vec)
    if n_models >= 2:
        _add([float(i + 1) for i in range(n_models)])
        _add([float(n_models - i) for i in range(n_models)])
        for i in range(n_models):
            for j in range(i + 1, n_models):
                for a, b in ((0.5, 0.5), (0.7, 0.3), (0.3, 0.7)):
                    vec = [0.0] * n_models
                    vec[i] = a
                    vec[j] = b
                    _add(vec)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    while len(candidates) < max_candidates:
        sample = torch.rand(n_models, generator=gen).pow(2)
        _add(sample.tolist())
    return candidates


def fit_bayesian_polish(
    cfg: LoopedSmolgenConfig,
    states: Sequence[dict[str, torch.Tensor]],
    data_path: Path,
    *,
    max_samples: int = 4096,
    base_weights: Sequence[float] | None = None,
    symmetric_stm: bool = False,
    seed: int = 42,
) -> dict[str, object]:
    """Search simplex soup blend + joint Tier-1/Tier-2 5-head calibration polish."""
    if not states:
        raise ValueError("at least one state_dict is required for Bayesian polish")

    from train.train_transformer import NpzShardDataset

    ds = NpzShardDataset(data_path)
    n_total = len(ds)
    if n_total == 0:
        raise ValueError(f"polish dataset is empty: {data_path}")
    n_eval = min(max(1, int(max_samples)), n_total)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = (
        torch.arange(n_eval, dtype=torch.long)
        if n_eval == n_total
        else torch.randperm(n_total, generator=gen)[:n_eval]
    )
    planes = ds.fetch_planes(idx, device, out_dtype=torch.float32)
    target_wdl = ds.wdl[idx].to(device=device, dtype=torch.float32)
    target_wdl = target_wdl / target_wdl.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    q_target = target_wdl[:, 0] - target_wdl[:, 2]
    pol = ds.policy[idx].to(device=device)
    pol_prob = (
        ds.policy_prob[idx].to(device=device, dtype=torch.float32)
        if ds.policy_prob is not None
        else None
    )
    raw_mlh = getattr(ds, "mlh", None)
    target_mlh = (
        raw_mlh[idx].to(device=device, dtype=torch.float32)
        if raw_mlh is not None
        else None
    )
    if target_mlh is not None and not (
        bool(torch.isfinite(target_mlh).all()) and bool((target_mlh > 0.0).any())
    ):
        target_mlh = None

    def _policy_ce(logits: torch.Tensor) -> float:
        lp = F.log_softmax(logits.float(), dim=-1)
        if pol_prob is not None:
            per = -(pol_prob * lp.gather(-1, pol.long())).sum(dim=-1)
        elif pol.ndim == 1:
            per = F.cross_entropy(logits.float(), pol.long(), reduction="none")
        else:
            per = -(pol.float() * lp).sum(dim=-1)
        return float(per.mean().item())

    def _wdl_ce(logits: torch.Tensor) -> float:
        per = -(target_wdl * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)
        return float(per.mean().item())

    net = LoopedSmolgenNet(cfg).to(device=device)
    net.eval()
    eval_bs = 128
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    has_tier2 = cfg.k_tier2 > cfg.k_tier1
    w1 = 0.75 if has_tier2 else 1.0
    w2 = 1.0 - w1

    def _eval_weights(w: Sequence[float]) -> tuple[float, dict[str, torch.Tensor]]:
        blended = _blend_state_dicts_f32(states, w, symmetric_stm=symmetric_stm)
        net.load_state_dict(blended)
        t1_wdl_chunks: list[torch.Tensor] = []
        t1_pol_chunks: list[torch.Tensor] = []
        t1_lv_chunks: list[torch.Tensor] = []
        t1_mlh_chunks: list[torch.Tensor] = []
        t2_wdl_chunks: list[torch.Tensor] = []
        t2_pol_chunks: list[torch.Tensor] = []
        t2_lv_chunks: list[torch.Tensor] = []
        t2_mlh_chunks: list[torch.Tensor] = []
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_bf16
            else nullcontext()
        )
        with torch.inference_mode(), amp_ctx:
            for start in range(0, n_eval, eval_bs):
                batch_planes = planes[start : start + eval_bs]
                out1, loop_state = net.forward_tier1(batch_planes)
                t1_wdl_chunks.append(out1.wdl_logits.float())
                t1_pol_chunks.append(out1.policy_logits.float())
                t1_lv_chunks.append(out1.uncertainty_logvar.float())
                t1_mlh_chunks.append(out1.mlh.float())
                if has_tier2:
                    out2 = net.forward_tier2(loop_state)
                    t2_wdl_chunks.append(out2.wdl_logits.float())
                    t2_pol_chunks.append(out2.policy_logits.float())
                    t2_lv_chunks.append(out2.uncertainty_logvar.float())
                    t2_mlh_chunks.append(out2.mlh.float())

        t1_wdl = torch.cat(t1_wdl_chunks, dim=0)
        t1_pol = torch.cat(t1_pol_chunks, dim=0)
        t1_lv = torch.cat(t1_lv_chunks, dim=0)
        t1_mlh = torch.cat(t1_mlh_chunks, dim=0)
        out_map: dict[str, torch.Tensor] = {
            "t1_wdl": t1_wdl,
            "t1_pol": t1_pol,
            "t1_lv": t1_lv,
            "t1_mlh": t1_mlh,
        }
        score = _wdl_ce(t1_wdl) + _policy_ce(t1_pol)
        if has_tier2:
            t2_wdl = torch.cat(t2_wdl_chunks, dim=0)
            t2_pol = torch.cat(t2_pol_chunks, dim=0)
            t2_lv = torch.cat(t2_lv_chunks, dim=0)
            t2_mlh = torch.cat(t2_mlh_chunks, dim=0)
            out_map.update(t2_wdl=t2_wdl, t2_pol=t2_pol, t2_lv=t2_lv, t2_mlh=t2_mlh)
            score = w1 * score + w2 * (_wdl_ce(t2_wdl) + _policy_ce(t2_pol))
        return score, out_map

    default_w = (
        [float(v) / sum(float(x) for x in base_weights) for v in base_weights]
        if base_weights is not None
        else [1.0 / len(states) for _ in states]
    )
    candidates = _generate_simplex_candidates(
        len(states), base_weights=base_weights, max_candidates=25, seed=seed
    )

    base_score, base_out = _eval_weights(default_w)
    best_w = default_w
    best_score = base_score
    best_out = base_out

    for cand_w in candidates:
        if all(abs(a - b) <= 1e-6 for a, b in zip(cand_w, default_w, strict=True)):
            continue
        score, out_map = _eval_weights(cand_w)
        if score < best_score:
            best_score = score
            best_w = cand_w
            best_out = out_map

    if len(states) >= 2:
        eval_budget = 24
        used_evals = 0
        for step_sz in (0.08, 0.03, 0.01):
            if used_evals >= eval_budget:
                break
            improved = True
            while improved and used_evals < eval_budget:
                improved = False
                for i in range(len(states)):
                    if used_evals >= eval_budget:
                        break
                    for j in range(len(states)):
                        if i == j or best_w[j] < step_sz - 1e-9:
                            continue
                        if used_evals >= eval_budget:
                            break
                        cand_w = list(best_w)
                        cand_w[i] += step_sz
                        cand_w[j] = max(0.0, cand_w[j] - step_sz)
                        s = sum(cand_w)
                        cand_w = [v / s for v in cand_w]
                        score, out_map = _eval_weights(cand_w)
                        used_evals += 1
                        if score < best_score - 1e-6:
                            best_score = score
                            best_w = cand_w
                            best_out = out_map
                            improved = True
                            break

    def _fit_temp_1d(loss_fn: object) -> float:
        best_t = 1.0
        best_val = float(loss_fn(1.0))  # type: ignore[operator]
        for step_idx in range(31):
            t = 0.50 + 0.05 * step_idx
            val = float(loss_fn(t))  # type: ignore[operator]
            if val < best_val:
                best_val = val
                best_t = t
        center = best_t
        for offset in range(-10, 11):
            t = min(2.5, max(0.35, center + 0.01 * offset))
            val = float(loss_fn(t))  # type: ignore[operator]
            if val < best_val:
                best_val = val
                best_t = t
        center = best_t
        for offset in range(-10, 11):
            t = min(2.5, max(0.35, center + 0.001 * offset))
            val = float(loss_fn(t))  # type: ignore[operator]
            if val < best_val:
                best_val = val
                best_t = t
        return best_t

    def _joint_pol_ce(pol_t: float) -> float:
        ce = w1 * _policy_ce(best_out["t1_pol"] / float(pol_t))
        if has_tier2:
            ce += w2 * _policy_ce(best_out["t2_pol"] / float(pol_t))
        return ce

    def _joint_wdl_ce_t(wdl_t: float) -> float:
        ce = w1 * _wdl_ce(best_out["t1_wdl"] / float(wdl_t))
        if has_tier2:
            ce += w2 * _wdl_ce(best_out["t2_wdl"] / float(wdl_t))
        return ce

    def _joint_het_nll(dlv: float, bias_t: torch.Tensor, wdl_t: float) -> float:
        def _branch_nll(wdl_l: torch.Tensor, lv_v: torch.Tensor) -> float:
            p = F.softmax(wdl_l / wdl_t + bias_t, dim=-1)
            q_p = p[:, 0] - p[:, 2]
            lv = (lv_v + dlv).clamp(-8.0, 4.0)
            return float((0.5 * (torch.exp(-lv) * (q_p - q_target).pow(2) + lv)).mean().item())

        nll = w1 * _branch_nll(best_out["t1_wdl"], best_out["t1_lv"])
        if has_tier2:
            nll += w2 * _branch_nll(best_out["t2_wdl"], best_out["t2_lv"])
        return nll

    zero_b = torch.zeros(3, device=device, dtype=torch.float32)
    base_pol_ce = w1 * _policy_ce(base_out["t1_pol"]) + (
        w2 * _policy_ce(base_out["t2_pol"]) if has_tier2 else 0.0
    )
    base_wdl_ce = w1 * _wdl_ce(base_out["t1_wdl"]) + (
        w2 * _wdl_ce(base_out["t2_wdl"]) if has_tier2 else 0.0
    )
    base_het_nll = w1 * float(
        (
            0.5
            * (
                torch.exp(-base_out["t1_lv"])
                * (
                    (F.softmax(base_out["t1_wdl"], dim=-1)[:, 0]
                     - F.softmax(base_out["t1_wdl"], dim=-1)[:, 2])
                    - q_target
                ).pow(2)
                + base_out["t1_lv"]
            )
        )
        .mean()
        .item()
    )
    if has_tier2:
        p2_base = F.softmax(base_out["t2_wdl"], dim=-1)
        base_het_nll += w2 * float(
            (
                0.5
                * (
                    torch.exp(-base_out["t2_lv"]) * ((p2_base[:, 0] - p2_base[:, 2]) - q_target).pow(2)
                    + base_out["t2_lv"]
                )
            )
            .mean()
            .item()
        )

    het_uncal = _joint_het_nll(0.0, zero_b, 1.0)
    best_pol_t = _fit_temp_1d(_joint_pol_ce)
    best_wdl_t = max(0.85, min(1.15, _fit_temp_1d(_joint_wdl_ce_t)))

    scaled_t1_wdl = (best_out["t1_wdl"] / best_wdl_t).detach()
    scaled_t2_wdl = (best_out["t2_wdl"] / best_wdl_t).detach() if has_tier2 else None

    def _wdl_ce_with_bias(b_vec: torch.Tensor) -> torch.Tensor:
        loss = w1 * -(target_wdl * F.log_softmax(scaled_t1_wdl + b_vec, dim=-1)).sum(dim=-1).mean()
        if scaled_t2_wdl is not None:
            loss = loss + w2 * -(
                target_wdl * F.log_softmax(scaled_t2_wdl + b_vec, dim=-1)
            ).sum(dim=-1).mean()
        return loss

    wdl_ce_no_bias = float(_wdl_ce_with_bias(zero_b).item())
    b_raw = torch.zeros(3, device=device, dtype=torch.float32, requires_grad=True)
    b_opt = torch.optim.Adam([b_raw], lr=0.03)

    def _project_wdl_bias(vec: torch.Tensor) -> torch.Tensor:
        z = vec - vec.mean()
        scale = (0.35 / z.abs().max().clamp_min(1e-8)).clamp_max(1.0)
        return z * scale

    for _ in range(40):
        b_opt.zero_grad()
        loss = _wdl_ce_with_bias(_project_wdl_bias(b_raw))
        loss.backward()
        b_opt.step()
    with torch.no_grad():
        b_final = _project_wdl_bias(b_raw)
        wdl_ce_biased = float(_wdl_ce_with_bias(b_final).item())
        if wdl_ce_biased < wdl_ce_no_bias - 1e-7:
            best_wdl_bias = [float(x) for x in b_final.tolist()]
            best_wdl_bias_t = b_final
            final_wdl_ce = wdl_ce_biased
        else:
            best_wdl_bias = [0.0, 0.0, 0.0]
            best_wdl_bias_t = zero_b
            final_wdl_ce = wdl_ce_no_bias

    het_after_wdl = _joint_het_nll(0.0, best_wdl_bias_t, best_wdl_t)
    if het_after_wdl > het_uncal + 0.02:
        best_wdl_t = 1.0
        best_wdl_bias = [0.0, 0.0, 0.0]
        best_wdl_bias_t = zero_b
        final_wdl_ce = w1 * _wdl_ce(best_out["t1_wdl"]) + (
            w2 * _wdl_ce(best_out["t2_wdl"]) if has_tier2 else 0.0
        )

    p1_cal = F.softmax(best_out["t1_wdl"] / best_wdl_t + best_wdl_bias_t, dim=-1)
    q1_cal = p1_cal[:, 0] - p1_cal[:, 2]
    mle_ratio = w1 * float((torch.exp(-best_out["t1_lv"]) * (q1_cal - q_target).pow(2)).mean().item())
    if has_tier2:
        p2_cal = F.softmax(best_out["t2_wdl"] / best_wdl_t + best_wdl_bias_t, dim=-1)
        q2_cal = p2_cal[:, 0] - p2_cal[:, 2]
        mle_ratio += w2 * float(
            (torch.exp(-best_out["t2_lv"]) * (q2_cal - q_target).pow(2)).mean().item()
        )
    raw_delta_lv = math.log(max(1e-6, mle_ratio))
    best_delta_lv = max(-0.50, min(0.50, raw_delta_lv))

    het_zero = _joint_het_nll(0.0, best_wdl_bias_t, best_wdl_t)
    het_cal = _joint_het_nll(best_delta_lv, best_wdl_bias_t, best_wdl_t)
    if not (het_cal < het_zero - 1e-5 and het_cal <= het_uncal + 1e-5):
        best_delta_lv = 0.0
        het_cal = het_zero

    best_mlh_scale = 1.0
    best_mlh_bias = 0.0
    base_mlh_loss = 0.0
    final_mlh_loss = 0.0
    if target_mlh is not None:
        base_mlh_loss = w1 * float(
            F.huber_loss(base_out["t1_mlh"], target_mlh, delta=10.0, reduction="mean").item()
        )
        if has_tier2:
            base_mlh_loss += w2 * float(
                F.huber_loss(base_out["t2_mlh"], target_mlh, delta=10.0, reduction="mean").item()
            )

        def _inv_softplus(y: torch.Tensor) -> torch.Tensor:
            yc = y.clamp_min(1e-6)
            return torch.where(yc > 20.0, yc, torch.log(torch.expm1(yc)))

        raw_t1_mlh = _inv_softplus(best_out["t1_mlh"]).detach()
        raw_t2_mlh = _inv_softplus(best_out["t2_mlh"]).detach() if has_tier2 else None

        def _mlh_huber(s_val: torch.Tensor | float, b_val: torch.Tensor | float) -> torch.Tensor:
            loss = w1 * F.huber_loss(
                F.softplus(raw_t1_mlh * s_val + b_val), target_mlh, delta=10.0, reduction="mean"
            )
            if raw_t2_mlh is not None:
                loss = loss + w2 * F.huber_loss(
                    F.softplus(raw_t2_mlh * s_val + b_val), target_mlh, delta=10.0, reduction="mean"
                )
            return loss

        mlh_uncal = float(_mlh_huber(1.0, 0.0).item())
        s_param = torch.tensor(1.0, device=device, dtype=torch.float32, requires_grad=True)
        b_mlh_param = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True)
        m_opt = torch.optim.Adam([s_param, b_mlh_param], lr=0.04)
        for _ in range(50):
            m_opt.zero_grad()
            loss = _mlh_huber(s_param, b_mlh_param)
            loss.backward()
            m_opt.step()
            with torch.no_grad():
                s_param.clamp_(0.70, 1.40)
                b_mlh_param.clamp_(-4.0, 4.0)
        with torch.no_grad():
            mlh_fit = float(_mlh_huber(s_param, b_mlh_param).item())
            if mlh_fit < mlh_uncal - 1e-7:
                best_mlh_scale = float(s_param.item())
                best_mlh_bias = float(b_mlh_param.item())
                final_mlh_loss = mlh_fit
            else:
                final_mlh_loss = mlh_uncal

    return {
        "weights": best_w,
        "tier1_weight": w1,
        "policy_temp": best_pol_t,
        "wdl_temp": best_wdl_t,
        "delta_wdl_bias": best_wdl_bias,
        "delta_logvar": best_delta_lv,
        "mlh_scale": best_mlh_scale,
        "mlh_bias": best_mlh_bias,
        "samples": n_eval,
        "baseline_wdl_ce": base_wdl_ce,
        "wdl_ce": final_wdl_ce,
        "baseline_policy_ce": base_pol_ce,
        "policy_ce": _joint_pol_ce(best_pol_t),
        "baseline_het_nll": base_het_nll,
        "het_nll": het_cal,
        "baseline_mlh_loss": base_mlh_loss,
        "mlh_loss": final_mlh_loss,
    }


def soup_checkpoints(
    cfg: LoopedSmolgenConfig,
    ckpt_paths: Sequence[Path],
    *,
    weights: Sequence[float] | None = None,
    use_raw: bool = False,
    symmetric_stm: bool = False,
    policy_temp: float = 1.0,
    wdl_temp: float = 1.0,
    delta_logvar: float = 0.0,
    delta_wdl_bias: Sequence[float] = (0.0, 0.0, 0.0),
    mlh_scale: float = 1.0,
    mlh_bias: float = 0.0,
    fit_polish_data: Path | None = None,
    polish_samples: int = 4096,
    no_head_polish: bool = False,
    seed: int = 42,
    out_ckpt: Path | None = None,
    output_finn: Path | None = None,
    quant_mode: str = "fp16",
) -> dict[str, object]:
    """Verify shape/key/finiteness parity across checkpoints, polish heads, and export soup."""
    if not ckpt_paths:
        raise ValueError("at least one checkpoint path is required")
    if weights is not None:
        if len(weights) != len(ckpt_paths):
            raise ValueError("weights length must match ckpt_paths length")
        w_vals = [float(w) for w in weights]
        if any((not torch.isfinite(torch.tensor(w)) or w <= 0.0) for w in w_vals):
            raise ValueError(f"all soup weights must be finite positive numbers: {w_vals}")
    else:
        w_vals = [1.0 for _ in ckpt_paths]

    w_sum = sum(w_vals)
    norm_w = [w / w_sum for w in w_vals]

    states: list[dict[str, torch.Tensor]] = []
    for path in ckpt_paths:
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        sd = _extract_state_dict(payload, use_raw=use_raw)
        if not sd:
            raise ValueError(f"empty state_dict in checkpoint: {path}")
        states.append(sd)

    ref_sd = states[0]
    ref_keys = set(ref_sd.keys())
    for idx, sd in enumerate(states):
        cur_keys = set(sd.keys())
        if cur_keys != ref_keys:
            missing = sorted(ref_keys - cur_keys)
            extra = sorted(cur_keys - ref_keys)
            raise ValueError(
                f"checkpoint {ckpt_paths[idx]} key mismatch (missing={missing[:5]}, extra={extra[:5]})"
            )
        for k, ref_t in ref_sd.items():
            cur_t = sd[k]
            if cur_t.shape != ref_t.shape:
                raise ValueError(
                    f"shape mismatch for {k} in {ckpt_paths[idx]}: {cur_t.shape} vs {ref_t.shape}"
                )
            if cur_t.is_floating_point() and not bool(torch.isfinite(cur_t).all()):
                raise ValueError(f"non-finite tensor {k} in {ckpt_paths[idx]}")

    polish_info: dict[str, object] | None = None
    active_pol_t = float(policy_temp)
    active_wdl_t = float(wdl_temp)
    active_delta_lv = float(delta_logvar)
    active_delta_wdl_bias = [float(x) for x in delta_wdl_bias]
    active_mlh_scale = float(mlh_scale)
    active_mlh_bias = float(mlh_bias)
    if fit_polish_data is not None:
        polish_info = fit_bayesian_polish(
            cfg,
            states,
            fit_polish_data,
            max_samples=polish_samples,
            base_weights=norm_w,
            symmetric_stm=symmetric_stm,
            seed=seed,
        )
        norm_w = [float(x) for x in polish_info["weights"]]  # type: ignore[attr-defined]
        if not no_head_polish:
            active_pol_t = float(polish_info["policy_temp"])  # type: ignore[arg-type]
            active_wdl_t = float(polish_info["wdl_temp"])  # type: ignore[arg-type]
            active_delta_lv = float(polish_info["delta_logvar"])  # type: ignore[arg-type]
            active_delta_wdl_bias = [float(x) for x in polish_info["delta_wdl_bias"]]  # type: ignore[attr-defined]
            active_mlh_scale = float(polish_info["mlh_scale"])  # type: ignore[arg-type]
            active_mlh_bias = float(polish_info["mlh_bias"])  # type: ignore[arg-type]

    if no_head_polish:
        active_pol_t = 1.0
        active_wdl_t = 1.0
        active_delta_lv = 0.0
        active_delta_wdl_bias = [0.0, 0.0, 0.0]
        active_mlh_scale = 1.0
        active_mlh_bias = 0.0

    avg_f32 = _blend_state_dicts_f32(states, norm_w, symmetric_stm=symmetric_stm)
    avg_f32 = fold_bayesian_calibration(
        avg_f32,
        policy_temp=active_pol_t,
        wdl_temp=active_wdl_t,
        delta_logvar=active_delta_lv,
        delta_wdl_bias=active_delta_wdl_bias,
        mlh_scale=active_mlh_scale,
        mlh_bias=active_mlh_bias,
    )

    avg_model_sd = {
        k: (
            v.to(dtype=ref_sd[k].dtype)
            if ref_sd[k].is_floating_point()
            else v.clone()
        )
        for k, v in avg_f32.items()
    }

    summary: dict[str, object] = {
        "sources": [str(p) for p in ckpt_paths],
        "weights": norm_w,
        "policy_temp": active_pol_t,
        "wdl_temp": active_wdl_t,
        "delta_wdl_bias": active_delta_wdl_bias,
        "delta_logvar": active_delta_lv,
        "mlh_scale": active_mlh_scale,
        "mlh_bias": active_mlh_bias,
        "tensors": len(avg_f32),
    }
    if polish_info is not None:
        summary["polish"] = polish_info

    if out_ckpt is not None:
        out_ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp_ckpt = out_ckpt.with_suffix(".pt.tmp")
        torch.save(
            {
                "model": avg_model_sd,
                "ema_model": avg_f32,
                "soup_sources": [str(p) for p in ckpt_paths],
                "soup_weights": norm_w,
                "policy_temp": active_pol_t,
                "wdl_temp": active_wdl_t,
                "delta_wdl_bias": active_delta_wdl_bias,
                "delta_logvar": active_delta_lv,
                "mlh_scale": active_mlh_scale,
                "mlh_bias": active_mlh_bias,
            },
            tmp_ckpt,
        )
        tmp_ckpt.replace(out_ckpt)
        summary["out_ckpt"] = str(out_ckpt)

    if output_finn is not None:
        net = LoopedSmolgenNet(cfg).to(device="cpu")
        net.load_state_dict(avg_f32)
        net.eval()
        info = export_finn_weights(net, output_finn, quant_mode=quant_mode)
        summary["output_finn"] = str(output_finn)
        summary["exported_bytes"] = int(info["bytes"])
        summary["exported_tensors"] = int(info["tensors"])

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Average Finn checkpoints (WSD model soup + Bayesian polish)")
    ap.add_argument(
        "--config",
        choices=("micro", "medium", "looped_deep", "frontier"),
        required=True,
    )
    ap.add_argument("--ckpts", nargs="+", type=Path, required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--use-raw", action="store_true")
    ap.add_argument("--symmetric-stm", action="store_true")
    ap.add_argument("--fit-polish-data", type=Path, default=None)
    ap.add_argument("--polish-samples", type=int, default=4096)
    ap.add_argument("--no-head-polish", action="store_true")
    ap.add_argument("--policy-temp", type=float, default=1.0)
    ap.add_argument("--wdl-temp", type=float, default=1.0)
    ap.add_argument("--delta-logvar", type=float, default=0.0)
    ap.add_argument("--mlh-scale", type=float, default=1.0)
    ap.add_argument("--mlh-bias", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-ckpt", type=Path, default=None)
    ap.add_argument("--output-finn", type=Path, default=None)
    ap.add_argument("--quant-mode", choices=("int8", "fp16"), default="fp16")
    args = ap.parse_args(argv)

    if args.config == "frontier":
        cfg = LoopedSmolgenConfig.frontier()
    elif args.config == "looped_deep":
        cfg = LoopedSmolgenConfig.looped_deep()
    elif args.config == "medium":
        cfg = LoopedSmolgenConfig.medium()
    else:
        cfg = LoopedSmolgenConfig.micro()

    info = soup_checkpoints(
        cfg,
        args.ckpts,
        weights=args.weights,
        use_raw=args.use_raw,
        symmetric_stm=args.symmetric_stm,
        policy_temp=args.policy_temp,
        wdl_temp=args.wdl_temp,
        delta_logvar=args.delta_logvar,
        mlh_scale=args.mlh_scale,
        mlh_bias=args.mlh_bias,
        fit_polish_data=args.fit_polish_data,
        polish_samples=args.polish_samples,
        no_head_polish=args.no_head_polish,
        seed=args.seed,
        out_ckpt=args.out_ckpt,
        output_finn=args.output_finn,
        quant_mode=args.quant_mode,
    )
    print(f"soup complete: {info}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

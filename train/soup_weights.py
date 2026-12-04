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
) -> dict[str, torch.Tensor]:
    """Fold fitted policy/WDL temperatures and uncertainty intercept directly into head weights."""
    pol_t = float(policy_temp)
    wdl_t = float(wdl_temp)
    d_lv = float(delta_logvar)
    if not math.isfinite(pol_t) or pol_t <= 0.0:
        raise ValueError(f"policy_temp must be finite positive, got {policy_temp}")
    if not math.isfinite(wdl_t) or wdl_t <= 0.0:
        raise ValueError(f"wdl_temp must be finite positive, got {wdl_temp}")
    if not math.isfinite(d_lv):
        raise ValueError(f"delta_logvar must be finite, got {delta_logvar}")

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

    if abs(wdl_t - 1.0) > 1e-7:
        wdl_scale = 1.0 / wdl_t
        if "value_head.weight" in out:
            w = out["value_head.weight"]
            w_f32 = w.float().clone()
            w_f32[:3, :].mul_(wdl_scale)
            out["value_head.weight"] = w_f32.to(dtype=w.dtype)
        if "value_head.bias" in out:
            b = out["value_head.bias"]
            b_f32 = b.float().clone()
            b_f32[:3].mul_(wdl_scale)
            out["value_head.bias"] = b_f32.to(dtype=b.dtype)

    if abs(d_lv) > 1e-7 and "value_head.bias" in out:
        b = out["value_head.bias"]
        b_f32 = b.float().clone()
        if b_f32.numel() > 3:
            b_f32[3] = b_f32[3] + d_lv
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
    """Search simplex soup blend + head temperatures + closed-form heteroscedastic logvar."""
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
    pol_prob = ds.policy_prob[idx].to(device=device, dtype=torch.float32) if ds.policy_prob is not None else None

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

    def _eval_weights(w: Sequence[float]) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
        blended = _blend_state_dicts_f32(states, w, symmetric_stm=symmetric_stm)
        net.load_state_dict(blended)
        wdl_chunks: list[torch.Tensor] = []
        pol_chunks: list[torch.Tensor] = []
        lv_chunks: list[torch.Tensor] = []
        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
        with torch.inference_mode(), amp_ctx:
            for start in range(0, n_eval, eval_bs):
                out = net.forward_full(planes[start : start + eval_bs])
                wdl_chunks.append(out.wdl_logits.float())
                pol_chunks.append(out.policy_logits.float())
                lv_chunks.append(out.uncertainty_logvar.float())
        wdl_logits = torch.cat(wdl_chunks, dim=0)
        pol_logits = torch.cat(pol_chunks, dim=0)
        logvar = torch.cat(lv_chunks, dim=0)
        score = _wdl_ce(wdl_logits) + _policy_ce(pol_logits)
        return score, wdl_logits, pol_logits, logvar

    default_w = (
        [float(v) / sum(float(x) for x in base_weights) for v in base_weights]
        if base_weights is not None
        else [1.0 / len(states) for _ in states]
    )
    candidates = _generate_simplex_candidates(len(states), base_weights=base_weights, max_candidates=25, seed=seed)

    base_score, base_wdl_logits, base_pol_logits, base_logvar = _eval_weights(default_w)
    best_w = default_w
    best_score = base_score
    best_wdl_logits = base_wdl_logits
    best_pol_logits = base_pol_logits
    best_logvar = base_logvar

    for cand_w in candidates:
        if all(abs(a - b) <= 1e-6 for a, b in zip(cand_w, default_w, strict=True)):
            continue
        score, wdl_l, pol_l, lv = _eval_weights(cand_w)
        if score < best_score:
            best_score = score
            best_w = cand_w
            best_wdl_logits = wdl_l
            best_pol_logits = pol_l
            best_logvar = lv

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

    base_pol_ce = _policy_ce(base_pol_logits)
    base_wdl_ce = _wdl_ce(base_wdl_logits)
    probs_uncal = F.softmax(base_wdl_logits, dim=-1)
    q_uncal = probs_uncal[:, 0] - probs_uncal[:, 2]
    base_het_nll = float(
        (0.5 * (torch.exp(-base_logvar) * (q_uncal - q_target).pow(2) + base_logvar)).mean().item()
    )

    best_pol_t = _fit_temp_1d(lambda t: _policy_ce(best_pol_logits / float(t)))
    best_wdl_t = _fit_temp_1d(lambda t: _wdl_ce(best_wdl_logits / float(t)))

    probs_cal = F.softmax(best_wdl_logits / best_wdl_t, dim=-1)
    q_pred_cal = probs_cal[:, 0] - probs_cal[:, 2]
    err_sq = (q_pred_cal - q_target).pow(2)
    mle_ratio = float((torch.exp(-best_logvar) * err_sq).mean().item())
    raw_delta_lv = math.log(max(1e-6, mle_ratio))
    best_delta_lv = max(-2.0, min(2.0, raw_delta_lv))

    def _het_nll(dlv: float) -> float:
        lv = best_logvar + dlv
        return float((0.5 * (torch.exp(-lv) * err_sq + lv)).mean().item())

    het_zero = _het_nll(0.0)
    het_cal = _het_nll(best_delta_lv)
    if het_cal > het_zero:
        best_delta_lv = 0.0
        het_cal = het_zero

    return {
        "weights": best_w,
        "policy_temp": best_pol_t,
        "wdl_temp": best_wdl_t,
        "delta_logvar": best_delta_lv,
        "samples": n_eval,
        "baseline_wdl_ce": base_wdl_ce,
        "wdl_ce": _wdl_ce(best_wdl_logits / best_wdl_t),
        "baseline_policy_ce": base_pol_ce,
        "policy_ce": _policy_ce(best_pol_logits / best_pol_t),
        "baseline_het_nll": base_het_nll,
        "het_nll": het_cal,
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
    fit_polish_data: Path | None = None,
    polish_samples: int = 4096,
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
        active_pol_t = float(polish_info["policy_temp"])  # type: ignore[arg-type]
        active_wdl_t = float(polish_info["wdl_temp"])  # type: ignore[arg-type]
        active_delta_lv = float(polish_info["delta_logvar"])  # type: ignore[arg-type]

    avg_f32 = _blend_state_dicts_f32(states, norm_w, symmetric_stm=symmetric_stm)
    avg_f32 = fold_bayesian_calibration(
        avg_f32,
        policy_temp=active_pol_t,
        wdl_temp=active_wdl_t,
        delta_logvar=active_delta_lv,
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
        "delta_logvar": active_delta_lv,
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
                "delta_logvar": active_delta_lv,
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
    ap.add_argument("--policy-temp", type=float, default=1.0)
    ap.add_argument("--wdl-temp", type=float, default=1.0)
    ap.add_argument("--delta-logvar", type=float, default=0.0)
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
        fit_polish_data=args.fit_polish_data,
        polish_samples=args.polish_samples,
        seed=args.seed,
        out_ckpt=args.out_ckpt,
        output_finn=args.output_finn,
        quant_mode=args.quant_mode,
    )
    print(f"soup complete: {info}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

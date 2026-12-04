"""Weight-space checkpoint averaging (model soup) for WSD cooldown branches."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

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


def soup_checkpoints(
    cfg: LoopedSmolgenConfig,
    ckpt_paths: Sequence[Path],
    *,
    weights: Sequence[float] | None = None,
    use_raw: bool = False,
    symmetric_stm: bool = False,
    out_ckpt: Path | None = None,
    output_finn: Path | None = None,
    quant_mode: str = "fp16",
) -> dict[str, object]:
    """Verify shape/key/finiteness parity across checkpoints and export their weighted soup."""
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
        "tensors": len(avg_f32),
    }

    if out_ckpt is not None:
        out_ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp_ckpt = out_ckpt.with_suffix(".pt.tmp")
        torch.save(
            {
                "model": avg_model_sd,
                "ema_model": avg_f32,
                "soup_sources": [str(p) for p in ckpt_paths],
                "soup_weights": norm_w,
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
    ap = argparse.ArgumentParser(description="Average Finn checkpoints (WSD model soup)")
    ap.add_argument(
        "--config",
        choices=("micro", "medium", "looped_deep", "frontier"),
        required=True,
    )
    ap.add_argument("--ckpts", nargs="+", type=Path, required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--use-raw", action="store_true")
    ap.add_argument("--symmetric-stm", action="store_true")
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
        out_ckpt=args.out_ckpt,
        output_finn=args.output_finn,
        quant_mode=args.quant_mode,
    )
    print(f"soup complete: {info}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

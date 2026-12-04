"""Cross-paradigm co-distillation: blend Frontier Transformer positional WDL into packed NNUE shards."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from train.co_train import encode_fen_planes
from train.models.looped_smolgen import LoopedSmolgenConfig, LoopedSmolgenNet
from train.train_nnue import EVAL_SCALE, extract_fen_features, extract_fen_features_v5


def _config_by_name(name: str) -> LoopedSmolgenConfig:
    builders = {
        "frontier": LoopedSmolgenConfig.frontier,
        "looped_deep": LoopedSmolgenConfig.looped_deep,
        "medium": LoopedSmolgenConfig.medium,
        "micro": LoopedSmolgenConfig.micro,
    }
    if name not in builders:
        raise ValueError(f"unknown config {name!r}; expected one of {sorted(builders)}")
    return builders[name]()


def _load_transformer_from_ckpt(
    ckpt_path: Path,
    config_name: str,
    device: torch.device,
) -> LoopedSmolgenNet:
    cfg = _config_by_name(config_name)
    model = LoopedSmolgenNet(cfg).to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = (
        payload.get("ema_model")
        or payload.get("ema_state_dict")
        or payload.get("model_state_dict")
        or payload.get("model")
        or payload
    )
    cleaned = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    return model


def codistill_fens_to_nnue_npz(
    fens: Sequence[str],
    sf_cps: Sequence[float],
    model: LoopedSmolgenNet | Sequence[LoopedSmolgenNet],
    out_npz: Path,
    *,
    alpha: float = 0.25,
    batch_size: int = 1024,
    wdl_scale: float = float(EVAL_SCALE),
    device: torch.device | str = "cpu",
    use_tier2: bool = False,
    arch: str = "v4",
    uncertainty_tau: float = 0.30,
) -> dict[str, float]:
    """Score FENs with one or more Transformer teachers and write blended SF+Transformer NNUE CSR .npz."""
    if len(fens) != len(sf_cps):
        raise ValueError("fens and sf_cps must have the same length")
    if not fens:
        raise ValueError("fens must be non-empty")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if arch not in ("v4", "v5"):
        raise ValueError(f"unsupported NNUE arch {arch!r}; expected 'v4' or 'v5'")

    models = [model] if isinstance(model, LoopedSmolgenNet) else list(model)
    if not models:
        raise ValueError("at least one teacher model is required")

    dev = torch.device(device)
    for m in models:
        m.to(dev)
        m.eval()

    valid_w_idx: list[int] = []
    valid_b_idx: list[int] = []
    w_offsets: list[int] = [0]
    b_offsets: list[int] = [0]
    stms: list[int] = []
    sf_cp_list: list[float] = []
    planes_batch: list[np.ndarray] = []
    tf_wdl_scores: list[float] = []
    tf_vars: list[float] = []

    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    def _flush_batch() -> None:
        if not planes_batch:
            return
        arr = np.stack(planes_batch, axis=0)
        planes_batch.clear()
        x = torch.from_numpy(arr).to(dev, dtype=torch.float32, non_blocking=True)
        prec_sum = torch.zeros((x.shape[0],), device=dev, dtype=torch.float32)
        weighted_p_sum = torch.zeros((x.shape[0],), device=dev, dtype=torch.float32)
        with (
            torch.no_grad(),
            torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp),
        ):
            for m in models:
                out1, loop_state = m.forward_tier1(x)
                out = m.forward_tier2(loop_state) if use_tier2 else out1
                probs = torch.softmax(out.wdl_logits.float(), dim=-1)
                win_score = (probs[:, 0] + 0.5 * probs[:, 1]).clamp(0.0, 1.0)
                var_m = torch.exp(out.uncertainty_logvar.float().clamp(-8.0, 4.0)).clamp_min(1e-4)
                prec_m = 1.0 / var_m
                prec_sum = prec_sum + prec_m
                weighted_p_sum = weighted_p_sum + prec_m * win_score
        tf_p = (weighted_p_sum / prec_sum).clamp(0.0, 1.0)
        tf_var = 1.0 / prec_sum
        tf_wdl_scores.extend(tf_p.cpu().tolist())
        tf_vars.extend(tf_var.cpu().tolist())

    extract_fn = extract_fen_features_v5 if arch == "v5" else extract_fen_features
    for fen, cp in zip(fens, sf_cps):
        try:
            wf, bf, stm = extract_fn(fen)
            planes, _ = encode_fen_planes(fen)
        except ValueError:
            continue
        valid_w_idx.extend(wf)
        valid_b_idx.extend(bf)
        w_offsets.append(len(valid_w_idx))
        b_offsets.append(len(valid_b_idx))
        stms.append(stm)
        sf_cp_list.append(float(cp))
        planes_batch.append(planes)
        if len(planes_batch) >= batch_size:
            _flush_batch()
    _flush_batch()

    n = len(stms)
    if n == 0:
        raise ValueError("no valid positions encoded for co-distillation")

    sf_cp_arr = np.asarray(sf_cp_list, dtype=np.float32)
    sf_wdl = (1.0 / (1.0 + np.exp(-np.clip(sf_cp_arr, -4000.0, 4000.0) / wdl_scale))).astype(
        np.float32
    )
    tf_wdl = np.asarray(tf_wdl_scores, dtype=np.float32)
    tf_var_arr = np.asarray(tf_vars, dtype=np.float32)
    if uncertainty_tau > 0.0:
        tau2 = float(uncertainty_tau) ** 2
        alpha_eff = (float(alpha) * (tau2 / (tau2 + tf_var_arr))).astype(np.float32)
    else:
        alpha_eff = np.full(n, float(alpha), dtype=np.float32)

    blended_wdl = np.clip((1.0 - alpha_eff) * sf_wdl + alpha_eff * tf_wdl, 1e-4, 1.0 - 1e-4).astype(
        np.float32
    )
    blended_cp = (wdl_scale * np.log(blended_wdl / (1.0 - blended_wdl))).astype(np.float32)
    # Upweight informative positions where Transformer and SF diverge moderately without outlier noise.
    disagree = np.abs(sf_wdl - tf_wdl)
    weights = np.clip(1.0 + 1.5 * disagree, 1.0, 2.5).astype(np.float32)

    payload: dict[str, np.ndarray] = {
        "w_indices": np.asarray(valid_w_idx, dtype=np.int16),
        "w_offsets": np.asarray(w_offsets, dtype=np.int64),
        "b_indices": np.asarray(valid_b_idx, dtype=np.int16),
        "b_offsets": np.asarray(b_offsets, dtype=np.int64),
        "stm": np.asarray(stms, dtype=np.uint8),
        "cp": blended_cp,
        "wdl": blended_wdl,
        "weight": weights,
    }
    if arch == "v5":
        payload["feature_version"] = np.int32(5)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **payload)
    return {
        "records": float(n),
        "mean_abs_disagree": float(disagree.mean()),
        "mean_weight": float(weights.mean()),
        "alpha": float(alpha),
        "mean_alpha_eff": float(alpha_eff.mean()),
        "mean_tf_sigma": float(np.sqrt(tf_var_arr).mean()),
    }


def _load_quiet_fens_from_parquet(
    parquet_paths: Sequence[Path],
    *,
    min_depth: int = 20,
    max_positions: int = 2_000_000,
) -> tuple[list[str], list[float]]:
    import pyarrow.parquet as pq

    fens: list[str] = []
    cps: list[float] = []
    for path in parquet_paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=65_536, columns=["fen", "cp", "mate", "depth"]):
            d = batch.to_pydict()
            for fen, cp, mate, depth in zip(d["fen"], d["cp"], d["mate"], d["depth"]):
                if depth is None or int(depth) < min_depth:
                    continue
                if mate is not None or cp is None:
                    continue
                cp_val = float(cp)
                if not math.isfinite(cp_val) or abs(cp_val) > 2500.0:
                    continue
                fens.append(str(fen))
                cps.append(cp_val)
                if len(fens) >= max_positions:
                    return fens, cps
    return fens, cps


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Co-distill Transformer ensemble WDL with Stockfish depth-20+ cp into NNUE .npz."
    )
    parser.add_argument("--ckpt", nargs="+", type=Path, required=True, help="Trained Transformer .pt checkpoints")
    parser.add_argument("--config", nargs="+", type=str, default=["frontier"], help="Transformer config names")
    parser.add_argument("--parquet", nargs="+", type=Path, required=True, help="Lichess Parquet files")
    parser.add_argument("--out", type=Path, required=True, help="Output packed NNUE .npz shard")
    parser.add_argument("--alpha", type=float, default=0.25, help="Maximum Transformer WDL blend fraction")
    parser.add_argument("--arch", choices=("v4", "v5"), default="v4", help="Target NNUE feature architecture")
    parser.add_argument(
        "--uncertainty-tau",
        type=float,
        default=0.30,
        help="Epistemic sigma scale for inverse-variance blend damping (0 disables)",
    )
    parser.add_argument("--min-depth", type=int, default=20)
    parser.add_argument("--max-positions", type=int, default=2_000_000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--tier2", action="store_true", help="Use Tier-2 looped pass for teacher labels")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    cfg_names = list(args.config)
    if len(cfg_names) == 1 and len(args.ckpt) > 1:
        cfg_names = cfg_names * len(args.ckpt)
    elif len(cfg_names) != len(args.ckpt):
        raise ValueError(
            f"--config count ({len(cfg_names)}) must match --ckpt count ({len(args.ckpt)}) or be 1"
        )

    dev = torch.device(args.device)
    models = [
        _load_transformer_from_ckpt(ckpt_p, cfg_name, dev)
        for ckpt_p, cfg_name in zip(args.ckpt, cfg_names, strict=True)
    ]
    fens, cps = _load_quiet_fens_from_parquet(
        args.parquet, min_depth=args.min_depth, max_positions=args.max_positions
    )
    stats = codistill_fens_to_nnue_npz(
        fens,
        cps,
        models,
        args.out,
        alpha=args.alpha,
        batch_size=args.batch_size,
        device=dev,
        use_tier2=args.tier2,
        arch=args.arch,
        uncertainty_tau=args.uncertainty_tau,
    )
    print(
        f"codistilled {int(stats['records'])} positions -> {args.out} "
        f"(arch={args.arch}, teachers={len(models)}, alpha={stats['alpha']:.2f}, "
        f"alpha_eff={stats['mean_alpha_eff']:.3f}, tf_sigma={stats['mean_tf_sigma']:.3f}, "
        f"mean_disagree={stats['mean_abs_disagree']:.4f}, mean_w={stats['mean_weight']:.3f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

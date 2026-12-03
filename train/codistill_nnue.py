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
from train.train_nnue import EVAL_SCALE, extract_fen_features


def _config_by_name(name: str) -> LoopedSmolgenConfig:
    builders = {
        "frontier": LoopedSmolgenConfig.frontier,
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
    model: LoopedSmolgenNet,
    out_npz: Path,
    *,
    alpha: float = 0.25,
    batch_size: int = 1024,
    wdl_scale: float = float(EVAL_SCALE),
    device: torch.device | str = "cpu",
    use_tier2: bool = False,
) -> dict[str, float]:
    """Score FENs with a trained Transformer and write a blended SF+Transformer NNUE CSR .npz shard."""
    if len(fens) != len(sf_cps):
        raise ValueError("fens and sf_cps must have the same length")
    if not fens:
        raise ValueError("fens must be non-empty")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    dev = torch.device(device)
    model = model.to(dev)
    model.eval()

    valid_w_idx: list[int] = []
    valid_b_idx: list[int] = []
    w_offsets: list[int] = [0]
    b_offsets: list[int] = [0]
    stms: list[int] = []
    sf_cp_list: list[float] = []
    planes_batch: list[np.ndarray] = []
    tf_wdl_scores: list[float] = []

    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    def _flush_batch() -> None:
        if not planes_batch:
            return
        arr = np.stack(planes_batch, axis=0)
        planes_batch.clear()
        x = torch.from_numpy(arr).to(dev, dtype=torch.float32, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            out1, loop_state = model.forward_tier1(x)
            if use_tier2:
                out2 = model.forward_tier2(loop_state)
                wdl_logits = out2.wdl_logits
            else:
                wdl_logits = out1.wdl_logits
            probs = torch.softmax(wdl_logits.float(), dim=-1)
            win_score = (probs[:, 0] + 0.5 * probs[:, 1]).clamp(0.0, 1.0)
        tf_wdl_scores.extend(win_score.cpu().tolist())

    for fen, cp in zip(fens, sf_cps):
        try:
            wf, bf, stm = extract_fen_features(fen)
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
    blended_wdl = np.clip((1.0 - alpha) * sf_wdl + alpha * tf_wdl, 1e-4, 1.0 - 1e-4).astype(
        np.float32
    )
    blended_cp = (wdl_scale * np.log(blended_wdl / (1.0 - blended_wdl))).astype(np.float32)
    # Upweight informative positions where Transformer and SF diverge moderately without outlier noise.
    disagree = np.abs(sf_wdl - tf_wdl)
    weights = np.clip(1.0 + 1.5 * disagree, 1.0, 2.5).astype(np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        w_indices=np.asarray(valid_w_idx, dtype=np.int16),
        w_offsets=np.asarray(w_offsets, dtype=np.int64),
        b_indices=np.asarray(valid_b_idx, dtype=np.int16),
        b_offsets=np.asarray(b_offsets, dtype=np.int64),
        stm=np.asarray(stms, dtype=np.uint8),
        cp=blended_cp,
        wdl=blended_wdl,
        weight=weights,
    )
    return {
        "records": float(n),
        "mean_abs_disagree": float(disagree.mean()),
        "mean_weight": float(weights.mean()),
        "alpha": float(alpha),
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
        description="Co-distill Frontier Transformer positional WDL with Stockfish depth-20+ cp into NNUE .npz."
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Trained Transformer .pt checkpoint")
    parser.add_argument("--config", type=str, default="frontier", help="Transformer config name")
    parser.add_argument("--parquet", nargs="+", type=Path, required=True, help="Lichess Parquet files")
    parser.add_argument("--out", type=Path, required=True, help="Output packed NNUE .npz shard")
    parser.add_argument("--alpha", type=float, default=0.25, help="Transformer WDL blend fraction")
    parser.add_argument("--min-depth", type=int, default=20)
    parser.add_argument("--max-positions", type=int, default=2_000_000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--tier2", action="store_true", help="Use Tier-2 looped pass for teacher labels")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    dev = torch.device(args.device)
    model = _load_transformer_from_ckpt(args.ckpt, args.config, dev)
    fens, cps = _load_quiet_fens_from_parquet(
        args.parquet, min_depth=args.min_depth, max_positions=args.max_positions
    )
    stats = codistill_fens_to_nnue_npz(
        fens,
        cps,
        model,
        args.out,
        alpha=args.alpha,
        batch_size=args.batch_size,
        device=dev,
        use_tier2=args.tier2,
    )
    print(
        f"codistilled {int(stats['records'])} positions -> {args.out} "
        f"(alpha={stats['alpha']:.2f}, mean_disagree={stats['mean_abs_disagree']:.4f}, "
        f"mean_w={stats['mean_weight']:.3f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

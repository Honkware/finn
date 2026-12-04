"""Cross-paradigm co-distillation: blend Frontier Transformer positional WDL into packed NNUE shards."""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from train.co_train import encode_fen_planes
from train.data_ingest import _is_quiet_position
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


class _CodistillTeacherRunner(torch.nn.Module):
    def __init__(self, net: LoopedSmolgenNet, *, use_tier2: bool) -> None:
        super().__init__()
        self.net = net
        self.use_tier2 = use_tier2

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out1, loop_state = self.net.forward_tier1(planes)
        out = self.net.forward_tier2(loop_state) if self.use_tier2 else out1
        probs = torch.softmax(out.wdl_logits.float(), dim=-1)
        win_score = (probs[:, 0] + 0.5 * probs[:, 1]).clamp(0.0, 1.0)
        var_m = torch.exp(out.uncertainty_logvar.float().clamp(-8.0, 4.0)).clamp_min(1e-4)
        return win_score, var_m


def _encode_codistill_chunk(
    args: tuple[list[str], list[float], str],
) -> dict[str, np.ndarray]:
    """Encode a chunk of (fen, stm_cp) into NNUE sparse features and Transformer planes."""
    chunk_fens, chunk_cps, arch = args
    extract_fn = extract_fen_features_v5 if arch == "v5" else extract_fen_features
    w_idx: list[int] = []
    w_lens: list[int] = []
    b_idx: list[int] = []
    b_lens: list[int] = []
    stms: list[int] = []
    sf_cp_list: list[float] = []
    planes_list: list[np.ndarray] = []

    for fen, cp in zip(chunk_fens, chunk_cps, strict=True):
        try:
            wf, bf, stm = extract_fn(fen)
            planes, _ = encode_fen_planes(fen)
        except ValueError:
            continue
        w_idx.extend(wf)
        w_lens.append(len(wf))
        b_idx.extend(bf)
        b_lens.append(len(bf))
        stms.append(stm)
        sf_cp_list.append(float(cp))
        planes_list.append(planes)

    if planes_list:
        planes_arr = np.stack(planes_list, axis=0)
    else:
        planes_arr = np.empty((0, 112, 64), dtype=np.uint8)

    return {
        "w_indices": np.asarray(w_idx, dtype=np.int16),
        "w_lens": np.asarray(w_lens, dtype=np.int32),
        "b_indices": np.asarray(b_idx, dtype=np.int16),
        "b_lens": np.asarray(b_lens, dtype=np.int32),
        "stm": np.asarray(stms, dtype=np.uint8),
        "sf_cp": np.asarray(sf_cp_list, dtype=np.float32),
        "planes": planes_arr,
    }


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
    workers: int = 1,
    chunk_size: int = 8_192,
    compile_models: bool = False,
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
    runners: list[torch.nn.Module] = []
    for m in models:
        m.to(dev)
        m.eval()
        runner: torch.nn.Module = _CodistillTeacherRunner(m, use_tier2=use_tier2)
        if compile_models and dev.type == "cuda" and hasattr(torch, "compile"):
            runner = torch.compile(runner, mode="default", dynamic=True)
        runners.append(runner)

    csize = max(1, int(chunk_size))
    tasks = [
        (list(fens[i : i + csize]), [float(c) for c in sf_cps[i : i + csize]], arch)
        for i in range(0, len(fens), csize)
    ]

    w_idx_parts: list[np.ndarray] = []
    w_len_parts: list[np.ndarray] = []
    b_idx_parts: list[np.ndarray] = []
    b_len_parts: list[np.ndarray] = []
    stm_parts: list[np.ndarray] = []
    sf_cp_parts: list[np.ndarray] = []
    tf_wdl_scores: list[float] = []
    tf_vars: list[float] = []

    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    x_dtype = amp_dtype if use_amp else torch.float32
    total_fens = len(fens)
    done_pos = 0
    next_log = 1_000_000
    t_infer_start = time.monotonic()

    def _consume_encoded_chunk(chunk: dict[str, np.ndarray]) -> None:
        nonlocal done_pos, next_log
        planes_arr = chunk.pop("planes")
        m_cnt = int(chunk["stm"].shape[0])
        if m_cnt == 0:
            return
        w_idx_parts.append(chunk["w_indices"])
        w_len_parts.append(chunk["w_lens"])
        b_idx_parts.append(chunk["b_indices"])
        b_len_parts.append(chunk["b_lens"])
        stm_parts.append(chunk["stm"])
        sf_cp_parts.append(chunk["sf_cp"])

        for start in range(0, m_cnt, batch_size):
            sub = planes_arr[start : min(m_cnt, start + batch_size)]
            x = torch.from_numpy(sub).to(dev, non_blocking=True).to(dtype=x_dtype)
            prec_sum = torch.zeros((x.shape[0],), device=dev, dtype=torch.float32)
            weighted_p_sum = torch.zeros((x.shape[0],), device=dev, dtype=torch.float32)
            with (
                torch.inference_mode(),
                torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp),
            ):
                for runner in runners:
                    win_score, var_m = runner(x)
                    prec_m = 1.0 / var_m
                    prec_sum = prec_sum + prec_m
                    weighted_p_sum = weighted_p_sum + prec_m * win_score
            tf_p = (weighted_p_sum / prec_sum).clamp(0.0, 1.0)
            tf_var = 1.0 / prec_sum
            tf_wdl_scores.extend(tf_p.cpu().tolist())
            tf_vars.extend(tf_var.cpu().tolist())
        del planes_arr
        done_pos += m_cnt
        while done_pos >= next_log:
            elapsed = max(1e-3, time.monotonic() - t_infer_start)
            print(
                f"[codistill] {done_pos:,}/{total_fens:,} ({100.0 * done_pos / max(1, total_fens):.1f}%) "
                f"{done_pos / elapsed:,.0f} pos/s",
                flush=True,
            )
            next_log += 1_000_000

    if workers > 1 and len(tasks) > 1:
        max_w = min(int(workers), len(tasks))
        max_in_flight = max_w * 2
        in_flight: deque[concurrent.futures.Future[dict[str, np.ndarray]]] = deque()
        task_iter = iter(tasks)
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as pool:
            for _ in range(max_in_flight):
                t = next(task_iter, None)
                if t is None:
                    break
                in_flight.append(pool.submit(_encode_codistill_chunk, t))
            while in_flight:
                fut = in_flight.popleft()
                nxt = next(task_iter, None)
                if nxt is not None:
                    in_flight.append(pool.submit(_encode_codistill_chunk, nxt))
                _consume_encoded_chunk(fut.result())
    else:
        for task in tasks:
            _consume_encoded_chunk(_encode_codistill_chunk(task))

    if not stm_parts:
        raise ValueError("no valid positions encoded for co-distillation")

    w_idx_arr = np.concatenate(w_idx_parts) if w_idx_parts else np.empty(0, dtype=np.int16)
    b_idx_arr = np.concatenate(b_idx_parts) if b_idx_parts else np.empty(0, dtype=np.int16)
    w_lens_all = np.concatenate(w_len_parts) if w_len_parts else np.empty(0, dtype=np.int32)
    b_lens_all = np.concatenate(b_len_parts) if b_len_parts else np.empty(0, dtype=np.int32)
    stms_arr = np.concatenate(stm_parts)
    sf_cp_arr = np.concatenate(sf_cp_parts)
    n = int(stms_arr.shape[0])

    w_offsets = np.empty(n + 1, dtype=np.int64)
    b_offsets = np.empty(n + 1, dtype=np.int64)
    w_offsets[0] = 0
    b_offsets[0] = 0
    if n > 0:
        np.cumsum(w_lens_all, out=w_offsets[1:])
        np.cumsum(b_lens_all, out=b_offsets[1:])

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
        "w_indices": w_idx_arr,
        "w_offsets": w_offsets,
        "b_indices": b_idx_arr,
        "b_offsets": b_offsets,
        "stm": stms_arr,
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
    quiet_only: bool = True,
) -> tuple[list[str], list[float]]:
    import pyarrow.parquet as pq

    fens: list[str] = []
    cps: list[float] = []

    for path in parquet_paths:
        if len(fens) >= max_positions:
            break
        pf = pq.ParquetFile(path)
        cols = [c for c in ("fen", "cp", "mate", "depth", "line") if c in pf.schema.names]
        cur_fen: str | None = None
        cur_best_stm_cp = -1e9
        cur_best_move = ""
        cur_has_valid_cp = False

        def emit() -> None:
            if not cur_has_valid_cp or cur_fen is None or len(fens) >= max_positions:
                return
            if abs(cur_best_stm_cp) > 2500.0:
                return
            if quiet_only and not _is_quiet_position(cur_fen, cur_best_move):
                return
            fens.append(cur_fen)
            cps.append(cur_best_stm_cp)

        for batch in pf.iter_batches(batch_size=65_536, columns=cols):
            if len(fens) >= max_positions:
                break
            d = batch.to_pydict()
            fen_col = d["fen"]
            cp_col = d.get("cp", [None] * len(fen_col))
            mate_col = d.get("mate", [None] * len(fen_col))
            depth_col = d.get("depth", [min_depth] * len(fen_col))
            line_col = d.get("line", [""] * len(fen_col))

            for raw_fen, cp_val, mate_val, depth_val, line_val in zip(
                fen_col, cp_col, mate_col, depth_col, line_col
            ):
                if len(fens) >= max_positions:
                    break
                if depth_val is None or int(depth_val) < min_depth:
                    continue
                if mate_val is not None or cp_val is None:
                    continue
                white_cp = float(cp_val)
                if not math.isfinite(white_cp):
                    continue
                fen_str = str(raw_fen)
                parts = fen_str.split()
                if len(parts) < 2:
                    continue
                is_black = parts[1] == "b"
                stm_cp = -white_cp if is_black else white_cp
                first_mv = ""
                if line_val:
                    toks = str(line_val).strip().split()
                    if toks and 4 <= len(toks[0]) <= 5:
                        first_mv = toks[0]

                if fen_str != cur_fen:
                    emit()
                    if len(fens) >= max_positions:
                        cur_fen = None
                        cur_has_valid_cp = False
                        break
                    cur_fen = fen_str
                    cur_best_stm_cp = stm_cp
                    cur_best_move = first_mv
                    cur_has_valid_cp = True
                elif stm_cp > cur_best_stm_cp:
                    cur_best_stm_cp = stm_cp
                    if first_mv:
                        cur_best_move = first_mv
                elif not cur_best_move and first_mv:
                    cur_best_move = first_mv

        emit()
        cur_fen = None
        cur_has_valid_cp = False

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
    parser.add_argument("--workers", type=int, default=1, help="Parallel CPU workers for feature/plane encoding")
    parser.add_argument(
        "--include-tactical",
        action="store_true",
        help="Disable static quiet-position filtering when reading Lichess Parquet",
    )
    parser.add_argument("--tier2", action="store_true", help="Use Tier-2 looped pass for teacher labels")
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile teacher forward passes with torch.compile on CUDA",
    )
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
        args.parquet,
        min_depth=args.min_depth,
        max_positions=args.max_positions,
        quiet_only=not args.include_tactical,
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
        workers=args.workers,
        compile_models=args.compile,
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

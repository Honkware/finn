#!/usr/bin/env python3
"""Offline Tier-2 LoopedSmolgenNet rescorer for FNNUE006 .npy shards (Emmy -> Inductor fallback)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train.models.looped_smolgen import LoopedSmolgenConfig, LoopedSmolgenNet, load_finn_weights
from train.train_nnue import HALF_PS_FEATURES, KING_BUCKETS_V6, extract_fen_features_v6

V6_PS_LIMIT = KING_BUCKETS_V6 * HALF_PS_FEATURES  # 32 * 768 = 24576
INPUT_PLANES = 112
BOARD_SQUARES = 64
FLAG_STM_MIRRORED = 32


class _Tier2ValueWrapper(torch.nn.Module):
    """Static-shape Tier-2 value wrapper returning (wdl_logits, uncertainty_logvar)."""

    def __init__(self, net: LoopedSmolgenNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out2 = self.net.forward_full(planes)
        return out2.wdl_logits, out2.uncertainty_logvar


def decode_stm_idx_to_planes(
    stm_idx: torch.Tensor,
    *,
    flags: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reconstruct (B, 112, 64) STM-symmetric input planes from V6 stm_idx without extra disk I/O."""
    bsz, width = stm_idx.shape
    if out is None or out.shape != (bsz, INPUT_PLANES, BOARD_SQUARES) or out.dtype != dtype or out.device != stm_idx.device:
        planes = torch.zeros((bsz, INPUT_PLANES, BOARD_SQUARES), device=stm_idx.device, dtype=dtype)
    else:
        planes = out
        planes.zero_()

    idx_i64 = stm_idx.to(dtype=torch.long)
    valid = (idx_i64 >= 0) & (idx_i64 < V6_PS_LIMIT)
    ps = idx_i64.clamp(0, V6_PS_LIMIT - 1) % HALF_PS_FEATURES
    plane = ps >> 6
    sq = ps & 63
    if flags is not None:
        mirrored = ((flags.to(device=stm_idx.device, dtype=torch.int16) & FLAG_STM_MIRRORED) != 0).unsqueeze(1)
        sq = torch.where(mirrored, sq ^ 7, sq)
    # Plane 111 is constant 1.0; writing invalid indices into plane 110 keeps planes 0..109 exact.
    flat_idx = torch.where(valid, (plane << 6) | sq, torch.full_like(ps, 110 * BOARD_SQUARES))
    flat_view = planes.view(bsz, INPUT_PLANES * BOARD_SQUARES)
    ones = torch.ones((bsz, width), device=stm_idx.device, dtype=dtype)
    flat_view.scatter_(1, flat_idx, ones)
    planes[:, 110, :] = 0.0
    planes[:, 111, :] = 1.0
    return planes


def compute_gated_rescore_cp(
    search_cp: torch.Tensor,
    wdl_logits: torch.Tensor,
    uncertainty_logvar: torch.Tensor,
    *,
    blend: float = 0.20,
    max_sigma: float = 0.22,
    quiet_diff_cp: float = 250.0,
    scale_cp: float = 175.0,
    max_abs_search_cp: float = 2000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend quiet, low-uncertainty Tier-2 transformer WDL evaluations into search centipawns."""
    s_cp = search_cp.float()
    probs = F.softmax(wdl_logits.float(), dim=-1)
    v_q = (probs[:, 0] - probs[:, 2]).clamp(-0.9999, 0.9999)
    v_cp = torch.atanh(v_q) * (2.0 * scale_cp)
    sigma = torch.exp(0.5 * uncertainty_logvar.float())

    gate = (
        (sigma <= max_sigma)
        & ((s_cp - v_cp).abs() < quiet_diff_cp)
        & (s_cp.abs() < max_abs_search_cp)
        & torch.isfinite(v_cp)
        & torch.isfinite(sigma)
    )
    p_search = torch.sigmoid(s_cp / scale_cp)
    p_gpu = 0.5 * (v_q + 1.0)
    p_mix = ((1.0 - blend) * p_search + blend * p_gpu).clamp(1e-5, 1.0 - 1e-5)
    blended_cp = torch.round(torch.logit(p_mix) * scale_cp).clamp(-32000.0, 32000.0).to(torch.int16)
    return torch.where(gate, blended_cp, search_cp), gate


def _load_model(
    cfg_name: str,
    ckpt: Path | None,
    finn: Path | None,
    device: torch.device,
) -> tuple[LoopedSmolgenNet, LoopedSmolgenConfig]:
    cfg = LoopedSmolgenConfig.frontier() if cfg_name == "frontier" else LoopedSmolgenConfig.looped_deep()
    model = LoopedSmolgenNet(cfg, qat_enabled=False)
    if ckpt is not None and ckpt.is_file():
        payload = torch.load(ckpt, map_location="cpu", weights_only=True)
        sd = payload.get("ema_model") or payload.get("model") or payload
        model.load_state_dict(sd, strict=True)
    elif finn is not None and finn.is_file():
        load_finn_weights(model, finn)
    else:
        raise FileNotFoundError("Provide an existing --ckpt or --finn weight file")
    model.eval()
    return model.to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32), cfg


def _fp64_wdl_kl(ref_fn, cand_fn, planes: torch.Tensor) -> tuple[float, float]:
    with torch.no_grad():
        ref_wdl, ref_lv = ref_fn(planes.double())
        cand_wdl, cand_lv = cand_fn(planes)
        p_ref = F.softmax(ref_wdl, dim=-1).clamp_min(1e-12)
        log_p_cand = F.log_softmax(cand_wdl.double(), dim=-1)
        kl = float((p_ref * (p_ref.log() - log_p_cand)).sum(dim=-1).mean().item())
        lv_err = float((ref_lv - cand_lv.double()).abs().max().item())
    return kl, lv_err


def _compile_backend(
    wrap_fp16: _Tier2ValueWrapper,
    cfg: LoopedSmolgenConfig,
    backend_pref: str,
    batch_size: int,
    device: torch.device,
    tune_iters: int,
    max_kl: float,
    emmy_timeout_s: int = 120,
) -> tuple[object, str, float]:
    if device.type != "cuda" or backend_pref == "eager":
        return wrap_fp16, "eager", 0.0

    import signal

    def _on_alarm(_signum, _frame):
        raise TimeoutError(f"backend compile exceeded {emmy_timeout_s}s")

    net_fp64 = LoopedSmolgenNet(cfg, qat_enabled=False)
    net_fp64.load_state_dict({k: v.detach().cpu().double() for k, v in wrap_fp16.net.state_dict().items()}, strict=True)
    wrap_fp64 = _Tier2ValueWrapper(net_fp64.to(device=device, dtype=torch.float64)).eval()

    torch.manual_seed(2026)
    probe = torch.randint(0, 2, (batch_size, INPUT_PLANES, BOARD_SQUARES), device=device).to(dtype=torch.float16)
    probe[:, 12:111, :] = 0.0
    probe[:, 111, :] = 1.0

    candidates = [backend_pref] if backend_pref != "auto" else ["emmy", "inductor", "eager"]
    if backend_pref == "emmy":
        candidates.extend(["inductor", "eager"])

    use_alarm = emmy_timeout_s > 0 and hasattr(signal, "SIGALRM")
    for cand in candidates:
        if cand == "eager":
            return wrap_fp16, "eager", 0.0
        prev_handler = None
        armed = False
        try:
            if cand == "emmy":
                import emmy  # noqa: F401
                os.environ.setdefault("EMMY_FAST_MATH", "1")
                if tune_iters > 0:
                    os.environ["EMMY_TUNE_ITERS"] = str(tune_iters)
                if use_alarm:
                    prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
                    signal.alarm(emmy_timeout_s)
                    armed = True
                fn = torch.compile(wrap_fp16, backend="emmy", dynamic=False)
            else:
                fn = torch.compile(wrap_fp16, backend="inductor", mode="max-autotune", dynamic=False)
            with torch.no_grad():
                fn(probe)
            torch.cuda.synchronize()
            if armed:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, prev_handler)
                armed = False
            n_check = min(batch_size, 32)
            kl, lv_err = _fp64_wdl_kl(
                lambda x: wrap_fp64(x[:n_check]),
                lambda x: tuple(t[:n_check] for t in fn(x)),
                probe,
            )
            if not np.isfinite(kl) or kl > max_kl:
                print(f"[rescore] backend={cand} rejected: kl={kl:.2e} > {max_kl:.2e} (lv_err={lv_err:.2e})", flush=True)
                torch._dynamo.reset()
                continue
            print(f"[rescore] backend={cand} active (kl={kl:.2e}, lv_err={lv_err:.2e})", flush=True)
            return fn, cand, kl
        except Exception as exc:
            if armed:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, prev_handler)
                armed = False
            print(f"[rescore] backend={cand} failed ({exc}); trying fallback", flush=True)
            torch._dynamo.reset()
        finally:
            if armed:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, prev_handler)
    return wrap_fp16, "eager", 0.0


def _check_mirror_bias(
    wrap: _Tier2ValueWrapper,
    stm_idx: torch.Tensor,
    flags: torch.Tensor | None,
    device: torch.device,
) -> dict[str, float]:
    n = min(int(stm_idx.shape[0]), 256)
    f_arg = flags[:n].to(device) if flags is not None else None
    planes = decode_stm_idx_to_planes(stm_idx[:n].to(device), flags=f_arg, dtype=next(wrap.parameters()).dtype)
    mirrored = planes.view(n, INPUT_PLANES, 8, 8).flip(-1).reshape(n, INPUT_PLANES, BOARD_SQUARES)
    with torch.no_grad():
        w0, _ = wrap(planes)
        w1, _ = wrap(mirrored)
        p0 = F.softmax(w0.float(), dim=-1)
        p1 = F.softmax(w1.float(), dim=-1)
        q0 = p0[:, 0] - p0[:, 2]
        q1 = p1[:, 0] - p1[:, 2]
        diff = (q0 - q1).abs()
    return {
        "mirror_q_mae": float(diff.mean().item()),
        "mirror_q_p95": float(torch.quantile(diff, 0.95).item()),
        "mirror_q_bias": float((q1 - q0).mean().item()),
    }


def _link_companion_files(stm_path: Path, out_dir: Path, prefix: str) -> None:
    for suffix in ("_stm_idx.npy", "_ntm_idx.npy", "_res.npy", "_weight.npy", "_flags.npy", "_bucket.npy"):
        src = stm_path.with_name(f"{prefix}{suffix}")
        if not src.is_file():
            continue
        dst = out_dir / src.name
        if dst.exists() or dst.is_symlink():
            if dst.resolve() == src.resolve():
                continue
            dst.unlink()
        dst.symlink_to(src.resolve())


def _verify_fen_decode(fen: str, *, mirrored: bool, expect_stm_king_sq: int) -> None:
    w_feats, b_feats, stm = extract_fen_features_v6(fen)
    feats = w_feats if stm == 0 else b_feats
    padded = feats + [V6_PS_LIMIT] * max(0, 64 - len(feats))
    t = torch.tensor([padded[:64]], dtype=torch.int16)
    f_t = torch.tensor([FLAG_STM_MIRRORED if mirrored else 0], dtype=torch.uint8)
    planes = decode_stm_idx_to_planes(t, flags=f_t, dtype=torch.float32)
    assert float(planes[0, 111].min().item()) == 1.0
    assert float(planes[0, 12:111].abs().max().item()) == 0.0
    expected_pieces = sum(1 for f in feats if f < V6_PS_LIMIT)
    got_pieces = int(planes[0, :12].sum().item())
    assert got_pieces == expected_pieces, f"piece count mismatch: {got_pieces} != {expected_pieces}"
    assert float(planes[0, 5, expect_stm_king_sq].item()) == 1.0, (
        f"STM king plane mismatch for {fen} (mirrored={mirrored}, sq={expect_stm_king_sq})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Rescore FNNUE006 .npy shards with Tier-2 LoopedSmolgenNet")
    parser.add_argument("--in-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", choices=("looped_deep", "frontier"), default="looped_deep")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--finn", type=Path, default=None)
    parser.add_argument("--backend", choices=("auto", "emmy", "inductor", "eager"), default="auto")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--tune", type=int, default=0)
    parser.add_argument("--blend", type=float, default=0.20)
    parser.add_argument("--max-sigma", type=float, default=0.22)
    parser.add_argument("--quiet-diff-cp", type=float, default=250.0)
    parser.add_argument("--scale-cp", type=float, default=175.0)
    parser.add_argument("--max-kl", type=float, default=1e-3)
    parser.add_argument("--emmy-timeout-s", type=int, default=120)
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument("--shard-mod", type=int, default=1)
    parser.add_argument("--shard-rem", type=int, default=0)
    parser.add_argument("--check-mirror-bias", action="store_true")
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args()
    if args.shard_mod < 1 or not (0 <= args.shard_rem < args.shard_mod):
        raise SystemExit(f"Invalid --shard-mod={args.shard_mod} --shard-rem={args.shard_rem}")

    # e1 (file=4, mirrored=True) and c1 (file=2, mirrored=False) verify exact un-mirroring.
    _verify_fen_decode("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", mirrored=True, expect_stm_king_sq=4)
    _verify_fen_decode("2kr3r/pppp1ppp/8/8/8/8/PPPP1PPP/2KR3R w - - 0 1", mirrored=False, expect_stm_king_sq=2)
    stm_files = sorted(args.in_dir.glob("*_stm_idx.npy"))
    if args.shard_mod > 1:
        stm_files = [p for idx, p in enumerate(stm_files) if idx % args.shard_mod == args.shard_rem]
    if args.max_shards > 0:
        stm_files = stm_files[: args.max_shards]
    if not stm_files:
        raise SystemExit(f"No *_stm_idx.npy shards found in {args.in_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_dir.resolve() == args.in_dir.resolve():
        raise SystemExit("--out-dir must differ from --in-dir to preserve source shards")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = _load_model(args.config, args.ckpt, args.finn, device)
    wrap = _Tier2ValueWrapper(model).eval()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    fn, active_backend, kl_val = _compile_backend(
        wrap, cfg, args.backend, args.batch_size, device, args.tune, args.max_kl, args.emmy_timeout_s
    )

    mirror_stats: dict[str, float] = {}
    if args.check_mirror_bias:
        sample_stm = torch.from_numpy(np.load(stm_files[0], mmap_mode="r")[:256].copy())
        fl_path0 = stm_files[0].with_name(f"{stm_files[0].name[:-len('_stm_idx.npy')]}_flags.npy")
        sample_fl = torch.from_numpy(np.load(fl_path0, mmap_mode="r")[:256].copy()) if fl_path0.is_file() else None
        mirror_stats = _check_mirror_bias(wrap, sample_stm, sample_fl, device)
        print(f"[rescore] mirror check: {mirror_stats}", flush=True)

    t0 = time.perf_counter()
    total_rows = 0
    total_blended = 0
    abs_delta_sum = 0.0
    plane_buf = torch.zeros((args.batch_size, INPUT_PLANES, BOARD_SQUARES), device=device, dtype=dtype)
    stm_pad_buf = torch.full((args.batch_size, 64), V6_PS_LIMIT, device=device, dtype=torch.int16)
    flg_pad_buf = torch.zeros((args.batch_size,), device=device, dtype=torch.uint8)

    for s_idx, stm_path in enumerate(stm_files, 1):
        prefix = stm_path.name[: -len("_stm_idx.npy")]
        cp_path = stm_path.with_name(f"{prefix}_cp.npy")
        if not cp_path.is_file():
            continue
        fl_path = stm_path.with_name(f"{prefix}_flags.npy")
        stm_np = np.load(stm_path, mmap_mode="r")
        cp_np = np.load(cp_path, mmap_mode="r")
        fl_np = np.load(fl_path, mmap_mode="r") if fl_path.is_file() else None
        n = int(cp_np.shape[0])
        width = int(stm_np.shape[1]) if stm_np.ndim == 2 else 64
        if stm_pad_buf.shape[1] != width:
            stm_pad_buf = torch.full((args.batch_size, width), V6_PS_LIMIT, device=device, dtype=torch.int16)

        out_cp = np.empty(n, dtype=np.int16)
        shard_blended = 0
        for start in range(0, n, args.batch_size):
            end = min(n, start + args.batch_size)
            valid_n = end - start
            stm_chunk = torch.from_numpy(np.array(stm_np[start:end], copy=True)).to(device, dtype=torch.int16)
            cp_chunk = torch.from_numpy(np.array(cp_np[start:end], copy=True)).to(device, dtype=torch.int16)
            fl_chunk = (
                torch.from_numpy(np.array(fl_np[start:end], copy=True)).to(device, dtype=torch.uint8)
                if fl_np is not None
                else None
            )
            if valid_n == args.batch_size:
                in_stm = stm_chunk
                in_fl = fl_chunk
            else:
                stm_pad_buf.fill_(V6_PS_LIMIT)
                stm_pad_buf[:valid_n].copy_(stm_chunk)
                in_stm = stm_pad_buf
                if fl_chunk is not None:
                    flg_pad_buf.zero_()
                    flg_pad_buf[:valid_n].copy_(fl_chunk)
                    in_fl = flg_pad_buf
                else:
                    in_fl = None
            decode_stm_idx_to_planes(in_stm, flags=in_fl, dtype=dtype, out=plane_buf)
            with torch.no_grad():
                wdl_logits, unc_logvar = fn(plane_buf)
                mixed_cp, gate = compute_gated_rescore_cp(
                    cp_chunk,
                    wdl_logits[:valid_n],
                    unc_logvar[:valid_n],
                    blend=args.blend,
                    max_sigma=args.max_sigma,
                    quiet_diff_cp=args.quiet_diff_cp,
                    scale_cp=args.scale_cp,
                )
            out_cp[start:end] = mixed_cp.cpu().numpy()
            n_g = int(gate.sum().item())
            shard_blended += n_g
            if n_g > 0:
                abs_delta_sum += float((mixed_cp.float() - cp_chunk.float()).abs().sum().item())

        _link_companion_files(stm_path, args.out_dir, prefix)
        dst_cp = args.out_dir / f"{prefix}_cp.npy"
        tmp_cp = args.out_dir / f"{prefix}_cp.npy.tmp"
        with open(tmp_cp, "wb") as f_out:
            np.save(f_out, out_cp)
        tmp_cp.replace(dst_cp)
        total_rows += n
        total_blended += shard_blended
        if s_idx == 1 or s_idx % 25 == 0 or s_idx == len(stm_files):
            dt = max(1e-6, time.perf_counter() - t0)
            print(
                f"[rescore {s_idx}/{len(stm_files)}] rows={total_rows:,} blended={total_blended:,} "
                f"({100.0 * total_blended / max(1, total_rows):.1f}%) rate={total_rows / dt:,.0f} pos/s",
                flush=True,
            )

    wall_s = max(1e-6, time.perf_counter() - t0)
    report = {
        "backend": active_backend,
        "kl_vs_fp64": kl_val,
        "shards": len(stm_files),
        "rows": total_rows,
        "blended": total_blended,
        "blended_pct": round(100.0 * total_blended / max(1, total_rows), 2),
        "mean_abs_delta_cp": round(abs_delta_sum / max(1, total_blended), 3),
        "pos_per_s": round(total_rows / wall_s, 1),
        "wall_s": round(wall_s, 2),
        "mirror_stats": mirror_stats,
    }
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"RESCORE_DONE {json.dumps(report)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

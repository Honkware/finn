#!/usr/bin/env python3
"""RTX 5090 inference benchmark comparing Eager, Inductor, and Emmy on LoopedSmolgenNet."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train.models.looped_smolgen import LoopedSmolgenConfig, LoopedSmolgenNet, load_finn_weights


class _Tier2InferenceWrapper(torch.nn.Module):
    """Static-shape full-batch Tier-2 wrapper returning (wdl_logits, policy_logits)."""

    def __init__(self, net: LoopedSmolgenNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out2 = self.net.forward_full(planes)
        return out2.wdl_logits, out2.policy_logits


def _make_model(cfg_name: str, ckpt: Path | None, finn: Path | None, device: torch.device) -> LoopedSmolgenNet:
    cfg = LoopedSmolgenConfig.frontier() if cfg_name == "frontier" else LoopedSmolgenConfig.looped_deep()
    model = LoopedSmolgenNet(cfg, qat_enabled=False)
    if ckpt is not None and ckpt.is_file():
        payload = torch.load(ckpt, map_location="cpu", weights_only=True)
        sd = payload.get("ema_model") or payload.get("model") or payload
        model.load_state_dict(sd, strict=True)
    elif finn is not None and finn.is_file():
        load_finn_weights(model, finn)
    model.eval()
    return model.to(device=device, dtype=torch.float16)


def _measure_ms(fn, planes: torch.Tensor, warmup: int, iters: int) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn(planes)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn(planes)
        end.record()
        torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / float(iters)


def _fp64_parity(ref_fn, cand_fn, planes: torch.Tensor, max_check: int = 32) -> dict[str, float]:
    n_check = min(int(planes.shape[0]), max_check)
    with torch.no_grad():
        ref_wdl, ref_pol = ref_fn(planes[:n_check].double())
        cand_wdl, cand_pol = cand_fn(planes)
        cand_wdl64 = cand_wdl[:n_check].double()
        cand_pol64 = cand_pol[:n_check].double()
        wdl_abs = float((ref_wdl - cand_wdl64).abs().max().item())
        p_ref = F.softmax(ref_pol, dim=-1).clamp_min(1e-12)
        log_p_cand = F.log_softmax(cand_pol64, dim=-1)
        kl = float((p_ref * (p_ref.log() - log_p_cand)).sum(dim=-1).mean().item())
        top1_agree = float((ref_pol.argmax(dim=-1) == cand_pol64.argmax(dim=-1)).float().mean().item())
    return {"wdl_max_abs": wdl_abs, "policy_kl": kl, "top1_agree": top1_agree}


def _dump_emmy_ptx(out_path: Path) -> None:
    snippet = (
        "import torch, torch.nn as nn\n"
        "nn.RMSNorm(512)(torch.randn(16, 64, 512))"
    )
    try:
        proc = subprocess.run(
            ["emmy", "compile", "-c", snippet, "--ir", "ptx"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            out_path.write_text("\n".join(proc.stdout.splitlines()[:160]) + "\n")
    except FileNotFoundError:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark LoopedSmolgenNet across Eager, Inductor, and Emmy")
    parser.add_argument("--config", choices=("looped_deep", "frontier"), default="looped_deep")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--finn", type=Path, default=None)
    parser.add_argument("--batches", type=str, default="64,256,1024")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--tune", type=int, default=0)
    parser.add_argument("--out-json", type=Path, default=Path("emmy_bench.json"))
    parser.add_argument("--ptx-out", type=Path, default=Path("emmy_rmsnorm_excerpt.ptx"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for bench_smolgen_emmy.py")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]

    net_fp16 = _make_model(args.config, args.ckpt, args.finn, device)
    wrap_fp16 = _Tier2InferenceWrapper(net_fp16).eval()

    cfg = LoopedSmolgenConfig.frontier() if args.config == "frontier" else LoopedSmolgenConfig.looped_deep()
    net_fp64 = LoopedSmolgenNet(cfg, qat_enabled=False)
    net_fp64.load_state_dict({k: v.detach().cpu().double() for k, v in net_fp16.state_dict().items()}, strict=True)
    wrap_fp64 = _Tier2InferenceWrapper(net_fp64.to(device=device, dtype=torch.float64)).eval()

    emmy_available = False
    try:
        import emmy  # noqa: F401
        emmy_available = True
    except ImportError:
        print("[bench] emmy-ml not installed; running eager + inductor only", flush=True)

    rows: list[dict[str, object]] = []
    for bsz in batches:
        torch.manual_seed(1234 + bsz)
        planes = torch.randint(0, 2, (bsz, 112, 64), device=device).to(dtype=torch.float16)
        planes[:, 108:, :] = 0.0
        planes[:, 111, :] = 1.0

        eager_ms = _measure_ms(wrap_fp16, planes, args.warmup, args.iters)
        inductor_ms = None
        emmy_ms = None
        emmy_parity: dict[str, float] = {}
        emmy_error = ""

        try:
            ind_fn = torch.compile(wrap_fp16, backend="inductor", mode="max-autotune", dynamic=False)
            inductor_ms = _measure_ms(ind_fn, planes, args.warmup, args.iters)
        except Exception as exc:
            print(f"[bench] inductor B={bsz} failed: {exc}", flush=True)

        if emmy_available:
            os.environ.setdefault("EMMY_FAST_MATH", "1")
            if args.tune > 0:
                os.environ["EMMY_TUNE_ITERS"] = str(args.tune)
            try:
                t0 = time.perf_counter()
                emmy_fn = torch.compile(wrap_fp16, backend="emmy", dynamic=False)
                emmy_ms = _measure_ms(emmy_fn, planes, args.warmup, args.iters)
                compile_s = time.perf_counter() - t0
                emmy_parity = _fp64_parity(wrap_fp64, emmy_fn, planes)
                print(
                    f"[bench] emmy B={bsz} ms={emmy_ms:.3f} compile_s={compile_s:.1f} "
                    f"kl={emmy_parity['policy_kl']:.2e} wdl_err={emmy_parity['wdl_max_abs']:.2e}",
                    flush=True,
                )
            except Exception as exc:
                emmy_error = str(exc)
                print(f"[bench] emmy B={bsz} failed: {exc}", flush=True)

        row: dict[str, object] = {
            "config": args.config,
            "batch": bsz,
            "gpu": gpu_name,
            "sm": f"{cap[0]}{cap[1]}",
            "eager_ms": round(eager_ms, 4),
            "eager_pos_s": round(bsz * 1000.0 / eager_ms, 1),
            "inductor_ms": round(inductor_ms, 4) if inductor_ms is not None else None,
            "inductor_pos_s": round(bsz * 1000.0 / inductor_ms, 1) if inductor_ms else None,
            "emmy_ms": round(emmy_ms, 4) if emmy_ms is not None else None,
            "emmy_pos_s": round(bsz * 1000.0 / emmy_ms, 1) if emmy_ms else None,
            "emmy_vs_eager": round(eager_ms / emmy_ms, 3) if emmy_ms else None,
            "emmy_vs_inductor": round(inductor_ms / emmy_ms, 3) if (emmy_ms and inductor_ms) else None,
            "emmy_parity": emmy_parity,
            "emmy_error": emmy_error,
        }
        rows.append(row)

    if emmy_available:
        _dump_emmy_ptx(args.ptx_out)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"gpu": gpu_name, "sm": f"{cap[0]}{cap[1]}", "rows": rows}, indent=2) + "\n")
    print("| Batch | Eager (ms / pos/s) | Inductor (ms / pos/s) | Emmy (ms / pos/s) | Emmy vs Ind | KL vs FP64 |")
    print("|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        ind_s = f"{r['inductor_ms']:.2f} / {r['inductor_pos_s']:,.0f}" if r["inductor_ms"] else "n/a"
        emm_s = f"{r['emmy_ms']:.2f} / {r['emmy_pos_s']:,.0f}" if r["emmy_ms"] else "n/a"
        vs_i = f"{r['emmy_vs_inductor']:.2f}x" if r["emmy_vs_inductor"] else "n/a"
        par = r["emmy_parity"]
        kl_s = f"{par['policy_kl']:.2e}" if isinstance(par, dict) and "policy_kl" in par else "n/a"
        print(f"| {r['batch']} | {r['eager_ms']:.2f} / {r['eager_pos_s']:,.0f} | {ind_s} | {emm_s} | {vs_i} | {kl_s} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

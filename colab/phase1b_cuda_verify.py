#!/usr/bin/env python3
"""Phase 1b cloud-GPU CUDA verification gate runner for Finn."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from colab.common import (
    detect_gpu_env,
    ensure_finn_cuda,
    run_cmd,
    write_json_report,
)


def parse_version_tuple(version: str) -> tuple[int, int]:
    parts = version.strip().split(".")
    if len(parts) < 2:
        raise ValueError(f"invalid CUDA version string: {version!r}")
    return int(parts[0]), int(parts[1])


def extract_json_payload(stdout: str) -> dict[str, object]:
    text = stdout.strip()
    if not text:
        raise ValueError("cuda_bench produced empty stdout")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
    raise ValueError("unable to locate JSON object in cuda_bench stdout")


def evaluate_cuda_bench(
    payload: dict[str, object],
    *,
    max_parity_err: float,
    min_cosine: float,
    max_graph_launch_us: float,
    max_tier1_median_us: float,
) -> tuple[bool, list[str]]:
    failures: list[str] = []

    if payload.get("ok") is False or payload.get("smolgen_ref_ok") is False:
        failures.append("cuda_bench reported ok/smolgen_ref_ok=false")

    if payload.get("parity_ok") is False:
        failures.append("Smolgen MHA CUDA-vs-FP32 parity_ok=false")

    for pkey in ("smolgen_parity", "parity"):
        parity_section = payload.get(pkey)
        if not isinstance(parity_section, dict):
            continue
        if parity_section.get("ok") is False or parity_section.get("passed") is False:
            failures.append(f"{pkey} reported passed=false")
        err_val = parity_section.get("max_abs_err", parity_section.get("max_err"))
        if isinstance(err_val, (int, float)) and float(err_val) > max_parity_err:
            failures.append(f"{pkey}.max_abs_err={float(err_val):.6g} > {max_parity_err:.6g}")
        cos_val = parity_section.get("cosine")
        if isinstance(cos_val, (int, float)) and float(cos_val) < min_cosine:
            failures.append(f"{pkey}.cosine={float(cos_val):.6f} < {min_cosine:.6f}")

    top_err = payload.get("max_abs_err", payload.get("max_parity_err"))
    if isinstance(top_err, (int, float)) and float(top_err) > max_parity_err:
        failures.append(f"max_abs_err={float(top_err):.6g} > {max_parity_err:.6g}")

    top_launch = payload.get("graph_launch_us", payload.get("max_graph_launch_us"))
    if isinstance(top_launch, (int, float)) and float(top_launch) > max_graph_launch_us:
        failures.append(
            f"graph_launch_us={float(top_launch):.3f} > {max_graph_launch_us:.3f}"
        )

    buckets = payload.get("buckets")
    if isinstance(buckets, list):
        if not buckets:
            failures.append("cuda_bench reported zero bucket measurements")
        for idx, entry in enumerate(buckets):
            if not isinstance(entry, dict):
                continue
            label = f"gpus={entry.get('gpus', '?')},batch={entry.get('batch', idx)}"
            if entry.get("parity_ok") is False or entry.get("ok") is False:
                failures.append(f"buckets[{label}] reported failure")
            launch_us = entry.get("graph_launch_us", entry.get("launch_us"))
            if isinstance(launch_us, (int, float)) and float(launch_us) > max_graph_launch_us:
                failures.append(
                    f"buckets[{label}] graph_launch_us={float(launch_us):.3f} > {max_graph_launch_us:.3f}"
                )
            tier1_med = entry.get("tier1_median_us")
            if isinstance(tier1_med, (int, float)) and float(tier1_med) > max_tier1_median_us:
                failures.append(
                    f"buckets[{label}] tier1_median_us={float(tier1_med):.2f} > {max_tier1_median_us:.2f}"
                )

    return len(failures) == 0, failures


def run_phase1b_verify(args: argparse.Namespace) -> int:
    repo_root = args.repo_root.resolve()
    out_path = args.out if args.out.is_absolute() else (repo_root / args.out)
    out_bin = args.finn_bin if args.finn_bin.is_absolute() else (repo_root / args.finn_bin)

    started = time.time()
    gpu_env = detect_gpu_env()
    failures: list[str] = []
    steps: dict[str, object] = {}

    if gpu_env.nvcc_path is None:
        failures.append("nvcc not found in environment")
    if gpu_env.gpu_count == 0:
        failures.append("no NVIDIA GPUs detected via nvidia-smi")
    if gpu_env.cuda_version is not None:
        ver = parse_version_tuple(gpu_env.cuda_version)
        min_ver = parse_version_tuple(args.min_cuda)
        max_ver = parse_version_tuple(args.max_cuda)
        if ver < min_ver:
            failures.append(f"CUDA {gpu_env.cuda_version} is below minimum {args.min_cuda}")
        elif not args.allow_newer_cuda and ver > max_ver:
            failures.append(
                f"CUDA {gpu_env.cuda_version} exceeds verified window {args.min_cuda}-{args.max_cuda}"
            )

    cuda_env: dict[str, str] = {}
    if gpu_env.nvcc_path is not None:
        cuda_bin = str(Path(gpu_env.nvcc_path).parent)
        cuda_home = str(Path(gpu_env.nvcc_path).parent.parent)
        cuda_env["CUDA_HOME"] = cuda_home
        cuda_env["PATH"] = f"{cuda_bin}:{os.environ.get('PATH', '')}"

    bench_payload: dict[str, object] | None = None
    if not failures:
        try:
            t0 = time.monotonic()
            built_bin = ensure_finn_cuda(repo_root, out_bin)
            steps["build_finn_cuda"] = {
                "ok": True,
                "binary": str(built_bin),
                "elapsed_s": round(time.monotonic() - t0, 3),
            }
        except RuntimeError as exc:
            steps["build_finn_cuda"] = {"ok": False, "error": str(exc)}
            failures.append(str(exc))

    if not failures:
        try:
            t0 = time.monotonic()
            run_cmd(
                ["cargo", "test", "--release", "-p", "finn-gpu", "--features", "cuda"],
                cwd=repo_root,
                env=cuda_env,
                timeout=1800,
            )
            run_cmd(
                ["cargo", "test", "--workspace", "--release"],
                cwd=repo_root,
                env=cuda_env,
                timeout=1800,
            )
            steps["cargo_test_cuda"] = {"ok": True, "elapsed_s": round(time.monotonic() - t0, 3)}
        except RuntimeError as exc:
            steps["cargo_test_cuda"] = {"ok": False, "error": str(exc)}
            failures.append(str(exc))

    if not failures:
        bench_cmd = [
            "cargo",
            "run",
            "--release",
            "-p",
            "finn-gpu",
            "--features",
            "cuda",
            "--example",
            "cuda_bench",
            "--",
            "--iters",
            str(args.iters),
            "--json",
        ]
        try:
            t0 = time.monotonic()
            proc = run_cmd(bench_cmd, cwd=repo_root, env=cuda_env, timeout=1800)
            bench_payload = extract_json_payload(proc.stdout)
            gate_ok, gate_failures = evaluate_cuda_bench(
                bench_payload,
                max_parity_err=args.max_parity_err,
                min_cosine=args.min_cosine,
                max_graph_launch_us=args.max_graph_launch_us,
                max_tier1_median_us=args.max_tier1_median_us,
            )
            steps["cuda_bench"] = {
                "ok": gate_ok,
                "elapsed_s": round(time.monotonic() - t0, 3),
                "result": bench_payload,
            }
            if not gate_ok:
                failures.extend(gate_failures)
        except (RuntimeError, ValueError, json.JSONDecodeError) as exc:
            steps["cuda_bench"] = {"ok": False, "error": str(exc)}
            failures.append(str(exc))

    report: dict[str, object] = {
        "phase": "1b_cuda_verify",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "elapsed_s": round(time.time() - started, 3),
        "passed": len(failures) == 0,
        "thresholds": {
            "min_cuda": args.min_cuda,
            "max_cuda": args.max_cuda,
            "max_parity_err": args.max_parity_err,
            "min_cosine": args.min_cosine,
            "max_graph_launch_us": args.max_graph_launch_us,
            "max_tier1_median_us": args.max_tier1_median_us,
            "iters": args.iters,
        },
        "environment": gpu_env.to_dict(),
        "steps": steps,
        "failures": failures,
    }
    write_json_report(out_path, report)

    if failures:
        print(f"phase1b_cuda_verify FAILED ({len(failures)} issue(s)): {'; '.join(failures)}", file=sys.stderr)
        print(f"report written to {out_path}", file=sys.stderr)
        return 1

    print(f"phase1b_cuda_verify PASSED; report written to {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify Phase 1b CUDA build, Smolgen MHA parity, and Bucketed CUDA Graph latency."
    )
    parser.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    parser.add_argument("--finn-bin", type=Path, default=Path("target/release/finn"))
    parser.add_argument("--out", type=Path, default=Path("results/phase1b_cuda_verify.json"))
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--min-cuda", type=str, default="12.4")
    parser.add_argument("--max-cuda", type=str, default="12.8")
    parser.add_argument("--allow-newer-cuda", action="store_true")
    parser.add_argument("--max-parity-err", type=float, default=2e-3)
    parser.add_argument("--min-cosine", type=float, default=0.9999)
    parser.add_argument("--max-graph-launch-us", type=float, default=50.0)
    parser.add_argument("--max-tier1-median-us", type=float, default=5000.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_phase1b_verify(args)


if __name__ == "__main__":
    raise SystemExit(main())

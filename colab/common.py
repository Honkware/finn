"""Linux cloud-GPU environment detection, tool provisioning, and reporting helpers."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

STOCKFISH_19_URL = (
    "https://github.com/official-stockfish/Stockfish/releases/download/"
    "sf_19/stockfish-linux-x86-64-universal.tar.gz"
)
FASTCHESS_REPO_URL = "https://github.com/Disservin/fastchess.git"

_NVCC_RELEASE_RE = re.compile(r"release\s+(\d+\.\d+)")


@dataclass(slots=True, frozen=True)
class GpuDevice:
    index: int
    name: str
    vram_mib: int


@dataclass(slots=True, frozen=True)
class GpuEnv:
    cuda_version: str | None
    nvcc_path: str | None
    gpus: tuple[GpuDevice, ...]
    gpu_count: int
    total_vram_mib: int
    cpu_cores: int

    def to_dict(self) -> dict[str, object]:
        return {
            "cuda_version": self.cuda_version,
            "nvcc_path": self.nvcc_path,
            "gpu_count": self.gpu_count,
            "total_vram_mib": self.total_vram_mib,
            "cpu_cores": self.cpu_cores,
            "gpus": [
                {"index": g.index, "name": g.name, "vram_mib": g.vram_mib}
                for g in self.gpus
            ],
        }


def run_cmd(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    check: bool = True,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess and raise a single-line RuntimeError on failure when check=True."""
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        list(args),
        cwd=str(cwd) if cwd is not None else None,
        env=merged_env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if check and proc.returncode != 0:
        detail = ""
        for stream in (proc.stderr, proc.stdout):
            lines = [ln.strip() for ln in stream.splitlines() if ln.strip()]
            if lines:
                detail = lines[-1]
                break
        cmd_str = " ".join(args)
        msg = f"command failed (exit {proc.returncode}): {cmd_str}"
        if detail:
            msg = f"{msg} | {detail}"
        raise RuntimeError(msg)
    return proc


def detect_gpu_env() -> GpuEnv:
    """Inspect CUDA toolkit, visible NVIDIA GPUs, VRAM, and host CPU core count."""
    nvcc_path: str | None = None
    candidates = [
        os.environ.get("NVCC"),
        shutil.which("nvcc"),
        str(Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc") if "CUDA_HOME" in os.environ else None,
        "/usr/local/cuda/bin/nvcc",
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            nvcc_path = cand
            break

    cuda_version: str | None = None
    if nvcc_path is not None:
        try:
            ver_proc = run_cmd([nvcc_path, "--version"], check=False, timeout=15)
        except (OSError, subprocess.SubprocessError):
            ver_proc = None
        if ver_proc is not None and ver_proc.returncode == 0:
            match = _NVCC_RELEASE_RE.search(ver_proc.stdout + "\n" + ver_proc.stderr)
            if match:
                cuda_version = match.group(1)

    gpus: list[GpuDevice] = []
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        try:
            smi_proc = run_cmd(
                [
                    nvidia_smi,
                    "--query-gpu=index,name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            smi_proc = None
        if smi_proc is not None and smi_proc.returncode == 0:
            for line in smi_proc.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue
                try:
                    idx = int(parts[0])
                    name = parts[1]
                    vram = int(float(parts[2]))
                except ValueError:
                    continue
                gpus.append(GpuDevice(index=idx, name=name, vram_mib=vram))

    gpu_tuple = tuple(gpus)
    return GpuEnv(
        cuda_version=cuda_version,
        nvcc_path=nvcc_path,
        gpus=gpu_tuple,
        gpu_count=len(gpu_tuple),
        total_vram_mib=sum(g.vram_mib for g in gpu_tuple),
        cpu_cores=os.cpu_count() or 1,
    )


def write_json_report(path: Path | str, payload: Mapping[str, object]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


def ensure_stockfish_19(dest_dir: Path | str, url: str = STOCKFISH_19_URL) -> Path:
    """Download and extract the official Stockfish 19 Linux x86-64 binary if missing."""
    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    final_bin = target_dir / "stockfish"
    if final_bin.is_file() and os.access(final_bin, os.X_OK):
        return final_bin

    archive_path = target_dir / "stockfish-linux-x86-64-universal.tar.gz"
    if not archive_path.is_file():
        req = urllib.request.Request(url, headers={"User-Agent": "finn-colab/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp, archive_path.open("wb") as fh:
                shutil.copyfileobj(resp, fh)
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError(f"failed to download Stockfish 19 from {url}: {exc}") from exc

    extract_dir = target_dir / "stockfish-extract"
    extract_dir.mkdir(parents=True, exist_ok=True)
    extract_root = extract_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            member_dest = (extract_root / member.name).resolve()
            if not str(member_dest).startswith(str(extract_root)):
                raise RuntimeError(f"unsafe archive member path in Stockfish tarball: {member.name}")
        tf.extractall(path=extract_root)

    candidate: Path | None = None
    for path in sorted(extract_root.rglob("*")):
        if not path.is_file():
            continue
        lower = path.name.lower()
        if "stockfish" in lower and not lower.endswith((".txt", ".md", ".nnue", ".tar", ".gz")):
            candidate = path
            break
    if candidate is None:
        raise RuntimeError(f"Stockfish binary not found after extracting {archive_path}")

    shutil.copy2(candidate, final_bin)
    final_bin.chmod(final_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return final_bin


def ensure_fastchess(dest_dir: Path | str, repo_url: str = FASTCHESS_REPO_URL) -> Path:
    """Locate fastchess on PATH/dest_dir, or clone and compile Disservin/fastchess."""
    existing = shutil.which("fastchess")
    if existing is not None:
        return Path(existing)

    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    final_bin = target_dir / "fastchess"
    if final_bin.is_file() and os.access(final_bin, os.X_OK):
        return final_bin

    src_dir = target_dir / "fastchess-src"
    if not (src_dir / ".git").exists():
        run_cmd(["git", "clone", "--depth", "1", repo_url, str(src_dir)], timeout=300)

    jobs = str(max(1, os.cpu_count() or 1))
    run_cmd(["make", f"-j{jobs}"], cwd=src_dir, timeout=600)

    built = src_dir / "fastchess"
    if not built.is_file():
        raise RuntimeError(f"fastchess build succeeded but binary missing at {built}")
    shutil.copy2(built, final_bin)
    final_bin.chmod(final_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return final_bin


def ensure_finn_cuda(repo_root: Path | str, out_bin: Path | str) -> Path:
    """Build Finn with CUDA enabled via scripts/update.sh --cuda."""
    root = Path(repo_root).resolve()
    out_path = Path(out_bin).resolve()
    update_script = root / "scripts" / "update.sh"
    if not update_script.is_file():
        raise RuntimeError(f"missing build script: {update_script}")

    run_cmd(["bash", str(update_script), "--cuda", str(out_path)], cwd=root, timeout=1800)
    if not out_path.is_file() or not os.access(out_path, os.X_OK):
        raise RuntimeError(f"CUDA build finished but binary is not executable: {out_path}")
    return out_path

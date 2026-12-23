#!/usr/bin/env bash
set -euo pipefail

# Bootstrap a fresh CloudRift Ubuntu 24.04 GPU/CPU node for Finn build, datagen, SPSA, and gauntlets.
WORKDIR="${WORKDIR:-/workspace}"
mkdir -p "${WORKDIR}/bin" "${WORKDIR}/bench" "${WORKDIR}/syzygy345" "${WORKDIR}/weights" "${WORKDIR}/data" "${WORKDIR}/out"

export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
sudo apt-get install -y -qq git curl build-essential g++ make cmake pkg-config libssl-dev zstd rsync ca-certificates bzip2 python3-pip python3-venv

if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
# shellcheck source=/dev/null
source "${HOME}/.cargo/env"
rustup component add llvm-tools || true

NPROC="$(nproc)"

# Fathom (Syzygy C sources)
if [[ ! -d "${WORKDIR}/fathom/src" ]]; then
    git clone --depth 1 https://github.com/jdart1/Fathom.git "${WORKDIR}/fathom"
fi

# fastchess
if [[ ! -x "${WORKDIR}/bench/fastchess" ]]; then
    rm -rf /tmp/fc
    git clone --depth 1 https://github.com/Disservin/fastchess.git /tmp/fc
    make -C /tmp/fc -j"${NPROC}"
    cp /tmp/fc/fastchess "${WORKDIR}/bench/fastchess"
    chmod +x "${WORKDIR}/bench/fastchess"
fi

# bayeselo
if [[ ! -x "${WORKDIR}/bench/bayeselo" ]]; then
    rm -rf /tmp/be /tmp/be.tar.bz2
    mkdir -p /tmp/be
    curl -fsSL https://www.remi-coulom.fr/Bayesian-Elo/bayeselo.tar.bz2 -o /tmp/be.tar.bz2
    tar -xjf /tmp/be.tar.bz2 -C /tmp/be
    make -C /tmp/be/BayesElo -j"${NPROC}" || g++ -O3 -std=c++11 /tmp/be/BayesElo/*.cpp -o /tmp/be/BayesElo/bayeselo -lm
    cp /tmp/be/BayesElo/bayeselo "${WORKDIR}/bench/bayeselo"
    chmod +x "${WORKDIR}/bench/bayeselo"
fi

# Stockfish 19 (avx512 when supported else avx2)
if [[ ! -x "${WORKDIR}/bench/sf19" ]]; then
    SF_ARCH="x86-64-avx2"
    if grep -q "avx512_vnni" /proc/cpuinfo 2>/dev/null; then
        SF_ARCH="x86-64-vnni512"
    elif grep -q "avx512f" /proc/cpuinfo 2>/dev/null; then
        SF_ARCH="x86-64-avx512"
    fi
    rm -rf /tmp/sf
    git clone --depth 1 https://github.com/official-stockfish/Stockfish.git /tmp/sf
    make -C /tmp/sf/src -j"${NPROC}" build ARCH="${SF_ARCH}"
    cp /tmp/sf/src/stockfish "${WORKDIR}/bench/sf19"
    chmod +x "${WORKDIR}/bench/sf19"
fi

# Top-10 open-source boss binaries
python3 - "${WORKDIR}/bench" <<'PY'
import json, stat, sys, tarfile, urllib.request, zipfile
from pathlib import Path

bench = Path(sys.argv[1])
cpuinfo = Path("/proc/cpuinfo").read_text(errors="ignore")
has_vnni512 = "avx512_vnni" in cpuinfo
has_avx512 = "avx512f" in cpuinfo
if has_vnni512:
    prefer = ["vnni512", "avx512", "avx2", "v3", "linux"]
elif has_avx512:
    prefer = ["avx512", "avx2", "v3", "linux"]
else:
    prefer = ["avx2", "v3", "linux"]
bad = ("win", ".exe", "mac", "darwin", "arm", "aarch64", "src", "source", ".nnue", ".bin", ".txt", ".sha")
if not has_vnni512:
    bad = (*bad, "vnni512", "vnni")
if not has_avx512:
    bad = (*bad, "avx512")

for repo, out_name in (
    ("codedeliveryservice/Reckless", "reckless"),
    ("Yoshie2000/PlentyChess", "plentychess"),
    ("cosmobobak/viridithas", "viridithas"),
    ("Ciekce/Stormphrax", "stormphrax"),
):
    out_bin = bench / out_name
    if out_bin.is_file() and out_bin.stat().st_size > 100_000:
        continue
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/releases/latest",
            headers={"User-Agent": "finn-bench"},
        )
        rel = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
        best = None
        for asset in rel.get("assets", []):
            name = asset["name"].lower()
            if any(b in name for b in bad):
                continue
            for rank, sub in enumerate(prefer):
                if sub in name:
                    if best is None or rank < best[0]:
                        best = (rank, asset["name"], asset["browser_download_url"])
                    break
        if best is None:
            print(f"WARN: no matching binary for {repo}", flush=True)
            continue
        _, aname, url = best
        dl = Path("/tmp") / aname
        urllib.request.urlretrieve(url, dl)
        if aname.endswith(".zip"):
            with zipfile.ZipFile(dl) as zf:
                cand = max((zi for zi in zf.infolist() if not zi.is_dir()), key=lambda z: z.file_size)
                out_bin.write_bytes(zf.read(cand))
        elif aname.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
            with tarfile.open(dl) as tf:
                cand = max((m for m in tf.getmembers() if m.isfile()), key=lambda m: m.size)
                out_bin.write_bytes(tf.extractfile(cand).read())
        else:
            out_bin.write_bytes(dl.read_bytes())
        out_bin.chmod(out_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        print(f"INSTALLED {out_name} from {repo}:{aname}", flush=True)
    except Exception as exc:
        print(f"WARN: failed {repo}: {exc}", flush=True)
PY

# Syzygy 3-4-5
if [[ "$(find "${WORKDIR}/syzygy345" -maxdepth 1 -name '*.rtbw' | wc -l)" -lt 145 ]]; then
    python3 - "${WORKDIR}/syzygy345" <<'PY'
import re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

syz = Path(sys.argv[1])
jobs = []
for base in (
    "https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl/",
    "https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz/",
):
    html = urllib.request.urlopen(base, timeout=30).read().decode("utf-8", errors="ignore")
    for name in sorted(set(re.findall(r'href="([^"]+\.rtb[wz])"', html))):
        dst = syz / name
        if not dst.exists() or dst.stat().st_size == 0:
            jobs.append((base + name, dst))

def _dl(item):
    url, dst = item
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)

with ThreadPoolExecutor(max_workers=24) as pool:
    list(pool.map(_dl, jobs))
print(f"SYZYGY_READY wdl={len(list(syz.glob('*.rtbw')))}", flush=True)
PY
fi

# Python deps
pip install --break-system-packages -q numpy pyarrow huggingface_hub python-chess pytest || true
echo "BOOTSTRAP_OK nproc=${NPROC} workdir=${WORKDIR}"

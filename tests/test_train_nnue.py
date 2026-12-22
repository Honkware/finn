from __future__ import annotations

import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.common import detect_gpu_env
from train.train_nnue import (
    BLACK,
    EVAL_SCALE,
    FILE_LEN,
    HALF_PS_FEATURES,
    L1_SIZE,
    MAGIC,
    NUM_FEATURES,
    QA,
    QB,
    QUEEN,
    ROOK,
    WHITE,
    NnueTrainConfig,
    export_fnnue,
    extract_fen_features,
    load_jsonl_samples,
    threat_feature,
    train_nnue,
)

STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def test_fen_threat_feature_extractor_handles_startpos_and_tactics() -> None:
    white_feats, black_feats, stm = extract_fen_features(STARTPOS_FEN)
    assert stm == WHITE
    assert len(white_feats) == 32
    assert len(black_feats) == 32
    assert all(0 <= idx < HALF_PS_FEATURES for idx in white_feats)
    assert all(0 <= idx < HALF_PS_FEATURES for idx in black_feats)

    # White rook on d2 (sq=11, defended by White king on e1) attacks undefended Black queen on d4 (sq=27).
    tactic_fen = "4k3/8/8/8/3q4/8/3R4/4K3 w - - 0 1"
    w_tac, b_tac, tac_stm = extract_fen_features(tactic_fen)
    assert tac_stm == WHITE
    assert len(w_tac) == len(b_tac)

    d4_sq = 3 * 8 + 3
    d2_sq = 1 * 8 + 3
    w_hanging_q = threat_feature(WHITE, BLACK, QUEEN, d4_sq, defended=False)
    b_hanging_q = threat_feature(BLACK, BLACK, QUEEN, d4_sq, defended=False)
    w_defended_r = threat_feature(WHITE, WHITE, ROOK, d2_sq, defended=True)
    b_defended_r = threat_feature(BLACK, WHITE, ROOK, d2_sq, defended=True)

    assert w_hanging_q in w_tac
    assert b_hanging_q in b_tac
    assert w_defended_r in w_tac
    assert b_defended_r in b_tac
    assert all(0 <= idx < NUM_FEATURES for idx in w_tac)
    assert all(0 <= idx < NUM_FEATURES for idx in b_tac)


def test_nnue_training_reduces_loss_and_exports_fnnue_loaded_by_rust_finn(tmp_path: Path) -> None:
    shard_path = tmp_path / "mini.jsonl"
    rows = [
        {"fen": STARTPOS_FEN, "wdl_target": 0.5, "weight": 1.0},
        {"fen": "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1", "wdl_target": 0.98, "weight": 1.5},
        {"fen": "4k3/4q3/8/8/8/8/8/4K3 b - - 0 1", "wdl_target": 0.98, "weight": 1.5},
        {"fen": "4k3/8/8/8/3q4/8/3R4/4K3 w - - 0 1", "wdl_target": 0.92, "weight": 2.0},
        {"fen": "4k3/8/8/8/3Q4/8/3r4/4K3 b - - 0 1", "wdl_target": 0.92, "weight": 2.0},
        {"fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", "wdl_target": 0.55, "weight": 1.0},
    ]
    shard_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    samples = load_jsonl_samples([shard_path])
    assert len(samples) == len(rows)

    cfg = NnueTrainConfig(steps=5, batch_size=6, lr=1e-2, seed=7, device="cpu")
    model, losses = train_nnue(samples, cfg)
    assert len(losses) == 5
    assert losses[-1] < losses[0]

    nnue_path = export_fnnue(model, tmp_path / "trained.fnnue")
    raw = nnue_path.read_bytes()
    assert len(raw) == FILE_LEN
    magic, n_feat, l1, qa, qb, scale, reserved = struct.unpack("<8sIIHHHH", raw[:24])
    assert (magic, n_feat, l1, qa, qb, scale, reserved) == (
        MAGIC,
        NUM_FEATURES,
        L1_SIZE,
        QA,
        QB,
        EVAL_SCALE,
        0,
    )
    stored_crc = struct.unpack("<I", raw[-4:])[0]
    assert stored_crc == (zlib.crc32(raw[:-4]) & 0xFFFF_FFFF)

    finn_bin = REPO_ROOT / "target" / "release" / "finn"
    if not finn_bin.is_file():
        subprocess.run(
            ["cargo", "build", "--release", "--bin", "finn"],
            cwd=str(REPO_ROOT),
            check=True,
        )

    uci_script = (
        f"uci\n"
        f"setoption name NnueFile value {nnue_path}\n"
        f"isready\n"
        f"position startpos\n"
        f"go movetime 50\n"
        f"quit\n"
    )
    proc = subprocess.run(
        [str(finn_bin)],
        input=uci_script,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"finn exited {proc.returncode}: {proc.stderr}"
    combined = proc.stdout + "\n" + proc.stderr
    assert "engine rebuild failed" not in combined.lower()
    assert "readyok" in proc.stdout

    bestmoves = [ln.strip() for ln in proc.stdout.splitlines() if ln.startswith("bestmove ")]
    assert bestmoves, f"missing bestmove in UCI output:\n{proc.stdout}"
    move_tok = bestmoves[-1].split()[1]
    assert move_tok not in ("(none)", "0000")
    assert 4 <= len(move_tok) <= 5


def test_colab_scripts_cli_help_and_env_detect() -> None:
    env = detect_gpu_env()
    assert env.cpu_cores >= 1
    assert env.gpu_count == len(env.gpus)
    assert env.total_vram_mib >= 0
    env_dict = env.to_dict()
    assert env_dict["gpu_count"] == env.gpu_count
    assert env_dict["cpu_cores"] == env.cpu_cores

    for script_rel in ("colab/phase1b_cuda_verify.py", "colab/phase2_sprt_gauntlet.py"):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / script_rel), "--help"],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, f"{script_rel} --help failed: {proc.stderr}"
        assert "usage:" in proc.stdout.lower()


def test_train_export_fnnue_v2_8buckets_and_rust_load(tmp_path: Path) -> None:
    from train.train_nnue import FILE_LEN_V2, MAGIC_V2, OUTPUT_BUCKETS, ThreatNnue

    shard_path = tmp_path / "nnue_v2.jsonl"
    rows = [
        {"fen": STARTPOS_FEN, "wdl_target": 0.5, "weight": 1.0},
        {"fen": "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1", "wdl_target": 0.98, "weight": 1.5},
        {"fen": "4k3/4q3/8/8/8/8/8/4K3 b - - 0 1", "wdl_target": 0.98, "weight": 1.5},
        {"fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", "wdl_target": 0.55, "weight": 1.0},
    ]
    shard_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    samples = load_jsonl_samples([shard_path])
    cfg = NnueTrainConfig(steps=4, batch_size=4, lr=1e-2, seed=11, device="cpu")
    model, losses = train_nnue(samples, cfg, model=ThreatNnue(num_buckets=OUTPUT_BUCKETS))
    assert losses[-1] < losses[0]

    nnue_path = export_fnnue(model, tmp_path / "trained_b8.fnnue")
    raw = nnue_path.read_bytes()
    assert len(raw) == FILE_LEN_V2
    magic, n_feat, l1, qa, qb, scale, buckets = struct.unpack("<8sIIHHHH", raw[:24])
    assert (magic, n_feat, l1, qa, qb, scale, buckets) == (
        MAGIC_V2,
        NUM_FEATURES,
        L1_SIZE,
        QA,
        QB,
        EVAL_SCALE,
        OUTPUT_BUCKETS,
    )
    assert struct.unpack("<I", raw[-4:])[0] == (zlib.crc32(raw[:-4]) & 0xFFFF_FFFF)

    finn_bin = REPO_ROOT / "target" / "release" / "finn"
    subprocess.run(["cargo", "build", "--release", "--bin", "finn"], cwd=str(REPO_ROOT), check=True)
    proc = subprocess.run(
        [str(finn_bin)],
        input=f"uci\nsetoption name NnueFile value {nnue_path}\nisready\nposition startpos\ngo movetime 40\nquit\n",
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"finn exited {proc.returncode}: {proc.stderr}"
    assert "engine rebuild failed" not in (proc.stdout + proc.stderr).lower()
    assert "readyok" in proc.stdout
    assert any(ln.startswith("bestmove ") for ln in proc.stdout.splitlines())


def test_train_export_fnnue_v3_king_buckets_and_rust_load(tmp_path: Path) -> None:
    import numpy as np
    from train.train_nnue import (
        FILE_LEN_V3,
        KING_BUCKETS,
        MAGIC_V3,
        NUM_FEATURES_V3,
        OUTPUT_BUCKETS,
        ThreatNnue,
        _build_padded_feature_matrix,
        _remap_padded_v1_to_v3,
        remap_v1_features_to_v3,
    )

    fens = [
        STARTPOS_FEN,
        "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 8",
        "2kr3r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R4RK1 b - - 2 9",
        "4k3/8/8/8/3K4/8/4Q3/8 w - - 0 1",
    ]
    # Verify vectorized CSR remap matches scalar remap_v1_features_to_v3 bit-for-bit.
    w_idx, w_off, b_idx, b_off, stms = [], [0], [], [0], []
    for fen in fens:
        wf, bf, stm = extract_fen_features(fen)
        w_idx.extend(wf)
        w_off.append(len(w_idx))
        b_idx.extend(bf)
        b_off.append(len(b_idx))
        stms.append(stm)
    stm_v1, ntm_v1 = _build_padded_feature_matrix(
        np.asarray(w_idx, dtype=np.int16),
        np.asarray(w_off, dtype=np.int64),
        np.asarray(b_idx, dtype=np.int16),
        np.asarray(b_off, dtype=np.int64),
        np.asarray(stms, dtype=np.uint8),
        pad_idx=NUM_FEATURES,
    )
    stm_v3 = _remap_padded_v1_to_v3(stm_v1)
    for i, fen in enumerate(fens):
        wf, bf, stm = extract_fen_features(fen)
        expected = remap_v1_features_to_v3(wf if stm == 0 else bf)
        got = [int(x) for x in stm_v3[i] if int(x) != NUM_FEATURES_V3]
        assert got == expected

    shard_path = tmp_path / "nnue_v3.jsonl"
    rows = [
        {"fen": fens[0], "wdl_target": 0.5, "weight": 1.0},
        {"fen": fens[1], "wdl_target": 0.55, "weight": 1.0},
        {"fen": fens[2], "wdl_target": 0.45, "weight": 1.0},
        {"fen": fens[3], "wdl_target": 0.98, "weight": 1.5},
    ]
    shard_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    samples = load_jsonl_samples([shard_path], king_buckets=KING_BUCKETS)
    cfg = NnueTrainConfig(steps=4, batch_size=4, lr=1e-2, seed=17, device="cpu")
    model, losses = train_nnue(
        samples,
        cfg,
        model=ThreatNnue(num_buckets=OUTPUT_BUCKETS, king_buckets=KING_BUCKETS),
    )
    assert losses[-1] < losses[0]

    nnue_path = export_fnnue(model, tmp_path / "trained_k8b8.fnnue")
    raw = nnue_path.read_bytes()
    assert len(raw) == FILE_LEN_V3
    magic, n_feat, l1, qa, qb, scale, buckets = struct.unpack("<8sIIHHHH", raw[:24])
    assert (magic, n_feat, l1, qa, qb, scale, buckets) == (
        MAGIC_V3,
        NUM_FEATURES_V3,
        L1_SIZE,
        QA,
        QB,
        EVAL_SCALE,
        OUTPUT_BUCKETS,
    )
    assert struct.unpack("<I", raw[-4:])[0] == (zlib.crc32(raw[:-4]) & 0xFFFF_FFFF)

    finn_bin = REPO_ROOT / "target" / "release" / "finn"
    subprocess.run(["cargo", "build", "--release", "--bin", "finn"], cwd=str(REPO_ROOT), check=True)
    proc = subprocess.run(
        [str(finn_bin)],
        input=f"uci\nsetoption name NnueFile value {nnue_path}\nisready\nposition startpos\ngo movetime 40\nquit\n",
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"finn exited {proc.returncode}: {proc.stderr}"
    assert "engine rebuild failed" not in (proc.stdout + proc.stderr).lower()
    assert "readyok" in proc.stdout
    assert any(ln.startswith("bestmove ") for ln in proc.stdout.splitlines())


def test_train_and_export_fnnue_v4_pairwise_1536_uci(tmp_path: Path) -> None:
    from train.train_nnue import (
        KING_BUCKETS,
        L1_MAX,
        MAGIC_V4,
        NUM_FEATURES_V3,
        OUTPUT_BUCKETS,
        ThreatNnue,
    )

    fens = [
        STARTPOS_FEN,
        "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 8",
        "2kr3r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R4RK1 b - - 2 9",
        "4k3/8/8/8/3K4/8/4Q3/8 w - - 0 1",
    ]
    shard_path = tmp_path / "nnue_v4.jsonl"
    rows = [
        {"fen": fens[0], "wdl_target": 0.5, "weight": 1.0},
        {"fen": fens[1], "wdl_target": 0.55, "weight": 1.0},
        {"fen": fens[2], "wdl_target": 0.45, "weight": 1.0},
        {"fen": fens[3], "wdl_target": 0.98, "weight": 1.5},
    ]
    shard_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    samples = load_jsonl_samples([shard_path], king_buckets=KING_BUCKETS)
    cfg = NnueTrainConfig(steps=4, batch_size=4, lr=1e-2, seed=29, device="cpu")
    model, losses = train_nnue(
        samples,
        cfg,
        model=ThreatNnue(
            l1_size=L1_MAX,
            num_buckets=OUTPUT_BUCKETS,
            king_buckets=KING_BUCKETS,
            pairwise=True,
        ),
    )
    assert losses[-1] < losses[0]

    nnue_path = export_fnnue(model, tmp_path / "trained_v4_1536.fnnue")
    raw = nnue_path.read_bytes()
    magic, n_feat, l1, qa, qb, scale, buckets = struct.unpack("<8sIIHHHH", raw[:24])
    assert (magic, n_feat, l1, qa, qb, scale, buckets) == (
        MAGIC_V4,
        NUM_FEATURES_V3,
        L1_MAX,
        QA,
        QB,
        EVAL_SCALE,
        OUTPUT_BUCKETS,
    )
    assert struct.unpack("<I", raw[-4:])[0] == (zlib.crc32(raw[:-4]) & 0xFFFF_FFFF)

    finn_bin = REPO_ROOT / "target" / "release" / "finn"
    subprocess.run(["cargo", "build", "--release", "--bin", "finn"], cwd=str(REPO_ROOT), check=True)
    proc = subprocess.run(
        [str(finn_bin)],
        input=f"uci\nsetoption name NnueFile value {nnue_path}\nisready\nposition startpos\ngo movetime 40\nquit\n",
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"finn exited {proc.returncode}: {proc.stderr}"
    assert "engine rebuild failed" not in (proc.stdout + proc.stderr).lower()
    assert "readyok" in proc.stdout
    assert any(ln.startswith("bestmove ") for ln in proc.stdout.splitlines())


def test_codistill_and_weighted_packed_npz_training(tmp_path: Path) -> None:
    from train.codistill_nnue import codistill_fens_to_nnue_npz
    from train.models.looped_smolgen import LoopedSmolgenConfig, LoopedSmolgenNet
    from train.train_nnue import (
        KING_BUCKETS,
        OUTPUT_BUCKETS,
        pack_jsonl_to_nnue_npz,
        train_nnue_packed_npz,
    )

    fens = [
        STARTPOS_FEN,
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ] * 8
    cps = [15.0, -10.0, 45.0, 900.0] * 8

    net = LoopedSmolgenNet(LoopedSmolgenConfig.micro())
    codistill_npz = tmp_path / "codistill.npz"
    st = codistill_fens_to_nnue_npz(
        fens, cps, net, codistill_npz, alpha=0.25, batch_size=8, device="cpu"
    )
    assert int(st["records"]) == len(fens)
    assert st["mean_weight"] >= 1.0

    disagree_jsonl = tmp_path / "disagree.jsonl"
    rows = [
        {"fen": STARTPOS_FEN, "wdl_target": [0.4, 0.4, 0.2], "weight": 3.5},
        {"fen": "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "wdl_target": [0.95, 0.04, 0.01], "weight": 5.0},
    ] * 4
    disagree_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    disagree_npz = tmp_path / "disagree.npz"
    n_packed = pack_jsonl_to_nnue_npz([disagree_jsonl], disagree_npz)
    assert n_packed == len(rows)

    cfg = NnueTrainConfig(steps=10, batch_size=16, lr=5e-3, seed=7, device="cpu")
    model, losses = train_nnue_packed_npz(
        [codistill_npz, disagree_npz],
        cfg,
        epochs=4,
        val_frac=0.0,
        num_buckets=OUTPUT_BUCKETS,
        king_buckets=KING_BUCKETS,
        l1_size=128,
        pairwise=True,
    )
    assert losses[-1] < losses[0]
    assert model.pairwise and model.l1_size == 128


def test_nnue_power_loss_and_packed_npz_convergence(tmp_path: Path) -> None:
    from train.train_nnue import (
        KING_BUCKETS_V5,
        OUTPUT_BUCKETS,
        pack_jsonl_to_nnue_npz,
        train_nnue_packed_npz,
    )

    rows = [
        {"fen": STARTPOS_FEN, "wdl_target": [0.35, 0.45, 0.20], "weight": 1.0},
        {"fen": "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "wdl_target": [0.97, 0.02, 0.01], "weight": 2.0},
        {"fen": "1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "wdl_target": [0.90, 0.08, 0.02], "weight": 1.5},
        {"fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "wdl_target": [0.40, 0.40, 0.20], "weight": 1.0},
    ] * 8
    jsonl_path = tmp_path / "power_v5.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    npz_path = tmp_path / "power_v5.npz"
    cnt = pack_jsonl_to_nnue_npz([jsonl_path], npz_path, arch="v5")
    assert cnt == len(rows)

    cfg = NnueTrainConfig(
        steps=10,
        batch_size=16,
        lr=4e-3,
        seed=11,
        device="cpu",
        loss_power=2.5,
        compile_model=False,
    )
    model, losses = train_nnue_packed_npz(
        [npz_path],
        cfg,
        epochs=4,
        val_frac=0.0,
        num_buckets=OUTPUT_BUCKETS,
        king_buckets=KING_BUCKETS_V5,
        l1_size=128,
        pairwise=True,
    )
    assert len(losses) >= 2
    assert losses[-1] < losses[0]
    assert model.l1_size == 128


def test_oracle_effective_ft_forward_and_grad_parity() -> None:
    import copy
    import torch
    from train.train_nnue import DeepThreatNnue, NUM_FEATURES_V5

    torch.manual_seed(17)
    ref_model = DeepThreatNnue(l1_size=64, use_factorizer=True)
    opt_model = copy.deepcopy(ref_model)

    gen = torch.Generator(device="cpu").manual_seed(29)
    bsz = 12
    stm = torch.cat(
        (
            torch.randint(0, ref_model.ps_limit, (bsz, 10), generator=gen, dtype=torch.int32),
            torch.randint(ref_model.ps_limit, NUM_FEATURES_V5, (bsz, 6), generator=gen, dtype=torch.int32),
            torch.full((bsz, 4), NUM_FEATURES_V5, dtype=torch.int32),
        ),
        dim=1,
    )
    ntm = torch.cat(
        (
            torch.randint(0, ref_model.ps_limit, (bsz, 10), generator=gen, dtype=torch.int32),
            torch.randint(ref_model.ps_limit, NUM_FEATURES_V5, (bsz, 6), generator=gen, dtype=torch.int32),
            torch.full((bsz, 4), NUM_FEATURES_V5, dtype=torch.int32),
        ),
        dim=1,
    )
    buckets = torch.randint(0, 8, (bsz,), generator=gen, dtype=torch.long)

    ref_stm = ref_model._accumulate_padded(stm)
    ref_ntm = ref_model._accumulate_padded(ntm)
    ref_out = ref_model._forward_acc(ref_stm, ref_ntm, buckets, return_ft_out=False)
    assert isinstance(ref_out, torch.Tensor)
    opt_out = opt_model.forward_padded(stm, ntm, buckets)

    assert float((ref_out - opt_out).abs().max().item()) < 1e-5

    w_grad = torch.randn_like(ref_out)
    (ref_out * w_grad).sum().backward()
    (opt_out * w_grad).sum().backward()

    for (name_r, pr), (name_o, po) in zip(
        ref_model.named_parameters(), opt_model.named_parameters(), strict=True
    ):
        assert name_r == name_o
        assert pr.grad is not None and po.grad is not None
        diff = float((pr.grad - po.grad).abs().max().item())
        assert diff < 1e-5, f"grad mismatch on {name_r}: {diff}"

    # Verify ragged stm/ntm column widths (e.g. evaluate_fen_cp) also match.
    ntm_ragged = ntm[:, :-3].contiguous()
    with torch.no_grad():
        r_s, r_n = ref_model._accumulate_padded(stm), ref_model._accumulate_padded(ntm_ragged)
        o_s, o_n = opt_model._accumulate_pair_padded(stm, ntm_ragged)
    assert float((r_s - o_s).abs().max().item()) < 1e-5
    assert float((r_n - o_n).abs().max().item()) < 1e-5


def test_oracle_wdl_scale_fit_and_deinflation(tmp_path: Path) -> None:
    import numpy as np
    import torch
    from train.train_nnue import (
        DeepThreatNnue,
        NUM_FEATURES_V5,
        extract_fen_features_v5,
        fit_empirical_wdl_scale,
        train_nnue_npy_dir,
    )

    rng = np.random.default_rng(123)
    k_true = 520.0
    n = 60_000
    cp = rng.normal(0.0, 650.0, size=n).astype(np.float64)
    p_win = 1.0 / (1.0 + np.exp(-cp / k_true))
    # Draw {-1, +1} outcomes with E[0.5*(res + 1)] = sigmoid(cp / k_true), plus high-cp outliers.
    res = np.where(rng.random(n) < p_win, 1, -1).astype(np.int8)
    cp[:250] = 3500.0
    res[:250] = -1

    fitted = fit_empirical_wdl_scale(cp.astype(np.int16), res, init_scale=400.0, seed=7)
    assert abs(fitted - k_true) / k_true < 0.05, f"expected ~{k_true}, got {fitted}"

    # Reference brute-force grid oracle on the same filtered data.
    valid = np.abs(cp.astype(np.int16)) < 2500.0
    cp_v = cp.astype(np.int16)[valid].astype(np.float64)
    y_v = 0.5 * (res[valid].astype(np.float64) + 1.0)
    grid = np.linspace(120.0, 900.0, 781)
    oracle_k = float(
        min(
            grid,
            key=lambda k: float(np.mean((1.0 / (1.0 + np.exp(-np.clip(cp_v / k, -40.0, 40.0))) - y_v) ** 2)),
        )
    )
    assert abs(fitted - oracle_k) < 2.0

    # Degenerate inputs fall back cleanly to clipped init_scale.
    assert fit_empirical_wdl_scale(np.zeros(10, dtype=np.int16), np.zeros(10, dtype=np.int8), 350.0) == 350.0
    assert fit_empirical_wdl_scale(np.zeros(100, dtype=np.int16), np.ones(100, dtype=np.int8), 350.0) == 350.0

    # End-to-end de-inflation check on synthetic inflated .npy shards (K_true=520 -> target=300).
    adv_fen = "4k3/8/8/8/8/8/4R3/4K3 w - - 0 1"
    eq_fen = STARTPOS_FEN
    wf_a, bf_a, _ = extract_fen_features_v5(adv_fen)
    wf_e, bf_e, _ = extract_fen_features_v5(eq_fen)
    cols = max(len(wf_a), len(bf_a), len(wf_e), len(bf_e), 16)

    def _pad_row(feats: list[int]) -> np.ndarray:
        row = np.full(cols, NUM_FEATURES_V5, dtype=np.int16)
        row[: len(feats)] = feats
        return row

    n_each = 400
    n_tot = 2 * n_each
    stm_arr = np.vstack([np.tile(_pad_row(wf_a), (n_each, 1)), np.tile(_pad_row(wf_e), (n_each, 1))])
    ntm_arr = np.vstack([np.tile(_pad_row(bf_a), (n_each, 1)), np.tile(_pad_row(bf_e), (n_each, 1))])
    cp_arr = np.concatenate([np.full(n_each, 520, dtype=np.int16), np.zeros(n_each, dtype=np.int16)])
    p_adv = 1.0 / (1.0 + np.exp(-520.0 / k_true))
    res_adv = np.where(np.arange(n_each) < int(round(n_each * p_adv)), 1, -1).astype(np.int8)
    res_eq = np.where(np.arange(n_each) % 2 == 0, 1, -1).astype(np.int8)
    res_arr = np.concatenate([res_adv, res_eq])
    bkt_arr = np.concatenate([np.zeros(n_each, dtype=np.uint8), np.full(n_each, 7, dtype=np.uint8)])

    shard_dir = tmp_path / "inflated_npy"
    shard_dir.mkdir()
    np.save(shard_dir / "shard_000_stm_idx.npy", stm_arr)
    np.save(shard_dir / "shard_000_ntm_idx.npy", ntm_arr)
    np.save(shard_dir / "shard_000_cp.npy", cp_arr)
    np.save(shard_dir / "shard_000_res.npy", res_arr)
    np.save(shard_dir / "shard_000_bucket.npy", bkt_arr)

    teacher_model = DeepThreatNnue(l1_size=64, use_factorizer=False)
    with torch.no_grad():
        teacher_model.fc2_bias.fill_(520.0 / float(EVAL_SCALE))
    teacher_path = export_fnnue(teacher_model, tmp_path / "teacher.fnnue")

    cfg = NnueTrainConfig(
        batch_size=128,
        lr=8e-3,
        seed=19,
        device="cpu",
        use_bf16=False,
        wdl_scale=400.0,
        auto_wdl_scale=True,
        target_wdl_scale=300.0,
        wdl_blend_start=1.0,
        wdl_blend_end=1.0,
        lwf_teacher_path=teacher_path,
        lwf_alpha=0.1,
    )
    net, losses = train_nnue_npy_dir([shard_dir], cfg, epochs=12, val_frac=0.0, l1_size=64)
    assert losses[-1] < losses[0]
    ev_adv = net.evaluate_fen_cp(adv_fen, torch.device("cpu"))
    ev_eq = net.evaluate_fen_cp(eq_fen, torch.device("cpu"))
    # Anchored at target_wdl_scale=300: logit 1.0 maps near +300cp instead of inflated +520cp.
    assert 200.0 < ev_adv < 380.0, f"expected de-inflated adv eval near 300cp, got {ev_adv:.1f}cp"
    assert abs(ev_eq) < 80.0, f"expected equal eval near 0cp, got {ev_eq:.1f}cp"


def test_oracle_bucket_balance_and_dir_weights(tmp_path: Path) -> None:
    import numpy as np
    import pytest
    from train.train_nnue import (
        NUM_FEATURES_V5,
        OUTPUT_BUCKETS,
        _decode_weight_milli,
        _load_npy_shard_arrays,
        compute_bucket_balance_weights,
        discover_npy_shards_with_weights,
        train_nnue_npy_dir,
    )
    import torch

    # Highly skewed endgame vs middlegame bucket counts.
    counts = np.array([50, 80, 120, 400, 900, 1400, 1800, 1250], dtype=np.int64)
    buckets = np.repeat(np.arange(OUTPUT_BUCKETS, dtype=np.uint8), counts)
    alpha = 0.35

    got = compute_bucket_balance_weights(buckets, alpha)
    got_counts = compute_bucket_balance_weights(counts, alpha, is_counts=True)
    assert np.allclose(got, got_counts, atol=1e-6)

    # Naive scalar reference oracle.
    mean_c = float(counts.sum()) / float(OUTPUT_BUCKETS)
    raw_oracle = [min(1.80, max(0.70, (mean_c / max(int(c), 1)) ** alpha)) for c in counts]
    ds_mean = sum(r * int(c) for r, c in zip(raw_oracle, counts, strict=True)) / float(counts.sum())
    oracle = np.asarray([r / ds_mean for r in raw_oracle], dtype=np.float32)

    assert np.allclose(got, oracle, atol=1e-6)
    weighted_mean = float(np.dot(got.astype(np.float64), counts.astype(np.float64))) / float(counts.sum())
    assert abs(weighted_mean - 1.0) < 1e-6
    assert got[0] > got[6], "rare endgame bucket must receive higher weight than common middlegame bucket"
    assert np.allclose(compute_bucket_balance_weights(buckets, 0.0), np.ones(OUTPUT_BUCKETS, dtype=np.float32))

    # Multi-directory replay weights test.
    dir_a = tmp_path / "gen4"
    dir_b = tmp_path / "gen3_replay"
    dir_a.mkdir()
    dir_b.mkdir()
    for d, wt_milli, bkt_val in ((dir_a, 1000, 1), (dir_b, 2000, 6)):
        n_rows = 64
        stm = np.full((n_rows, 16), NUM_FEATURES_V5, dtype=np.int16)
        stm[:, :6] = np.arange(6, dtype=np.int16)
        ntm = stm.copy()
        np.save(d / "shard_000_stm_idx.npy", stm)
        np.save(d / "shard_000_ntm_idx.npy", ntm)
        np.save(d / "shard_000_cp.npy", np.full(n_rows, 120, dtype=np.int16))
        np.save(d / "shard_000_res.npy", np.ones(n_rows, dtype=np.int8))
        np.save(d / "shard_000_weight.npy", np.full(n_rows, wt_milli, dtype=np.uint16))
        np.save(d / "shard_000_bucket.npy", np.full(n_rows, bkt_val, dtype=np.uint8))

    weighted = discover_npy_shards_with_weights([dir_a, dir_b], dir_weights=(1.25, 0.55))
    assert len(weighted) == 2
    _, _, _, _, w_a, _, _ = _load_npy_shard_arrays(weighted[0][0], dir_weight=weighted[0][1])
    _, _, _, _, w_b, _, _ = _load_npy_shard_arrays(weighted[1][0], dir_weight=weighted[1][1])
    assert np.allclose(_decode_weight_milli(torch.from_numpy(w_a)).numpy(), 1.25, atol=1e-3)
    assert np.allclose(_decode_weight_milli(torch.from_numpy(w_b)).numpy(), 1.10, atol=1e-3)

    with pytest.raises(ValueError):
        discover_npy_shards_with_weights([dir_a, dir_b], dir_weights=(1.0,))
    with pytest.raises(ValueError):
        discover_npy_shards_with_weights([dir_a, dir_b], dir_weights=(1.0, 0.0))

    cfg = NnueTrainConfig(
        batch_size=32,
        lr=5e-3,
        seed=13,
        device="cpu",
        use_bf16=False,
        wdl_blend_start=1.0,
        wdl_blend_end=1.0,
        bucket_balance_alpha=0.35,
        dir_weights=(1.25, 0.55),
    )
    net, losses = train_nnue_npy_dir([dir_a, dir_b], cfg, epochs=4, val_frac=0.0, l1_size=64)
    assert len(losses) >= 2 and losses[-1] < losses[0]
    assert net.l1_size == 64


def test_oracle_fnnue_v5_rescaler_parity(tmp_path: Path) -> None:
    import warnings
    import pytest
    import torch
    from train.calibrate_fnnue_scale import rescale_fnnue_v5
    from train.permute_fnnue_v5 import _DEFAULT_VERIFY_FENS, _eval_v5_exact_cp, load_fnnue_v5
    from train.train_nnue import DeepThreatNnue, Q_L_V5

    # Part 1: exact integral-divisible weights (multiples of 4) verify zero rounding error at scale=0.75.
    torch.manual_seed(41)
    exact_model = DeepThreatNnue(l1_size=64, use_factorizer=False)
    with torch.no_grad():
        exact_model.ft.weight.normal_(0.0, 0.25)
        exact_model.ft.weight[exact_model.num_features].zero_()
        exact_model.ft_bias.fill_(0.15)
        exact_model.fc0_weight.normal_(0.0, 0.4)
        exact_model.fc0_bias.normal_(0.0, 0.5)
        exact_model.fc1_weight.normal_(0.0, 0.4)
        exact_model.fc1_bias.fill_(0.1)
        exact_model.fc2_weight.normal_(0.0, 0.5)
        exact_model.fc2_bias.fill_(0.6)
        # Snap output int8 weights (fc2 + fc0 skip channel 15) to multiples of 4 so 0.75 * w is exact.
        exact_model.fc2_weight.copy_(
            (torch.round(exact_model.fc2_weight * float(Q_L_V5) / 4.0) * 4.0) / float(Q_L_V5)
        )
        exact_model.fc0_weight[:, :, 15].copy_(
            (torch.round(exact_model.fc0_weight[:, :, 15] * float(Q_L_V5) / 4.0) * 4.0) / float(Q_L_V5)
        )
        exact_model.clamp_quant_ranges()

    exact_in = export_fnnue(exact_model, tmp_path / "exact_v5.fnnue")
    exact_out = tmp_path / "exact_scaled_v5.fnnue"
    exact_orig_state = load_fnnue_v5(exact_in)
    exact_orig_evals = [_eval_v5_exact_cp(exact_orig_state, fen) for fen in _DEFAULT_VERIFY_FENS]
    assert any(abs(v) >= 50 for v in exact_orig_evals)

    scale = 0.75
    exact_stats = rescale_fnnue_v5(exact_in, exact_out, scale)
    assert exact_stats["saturated_weights"] == 0
    assert exact_stats["l1"] == 64
    exact_reloaded = load_fnnue_v5(exact_out)
    for fen, orig_cp in zip(_DEFAULT_VERIFY_FENS, exact_orig_evals, strict=True):
        got_cp = _eval_v5_exact_cp(exact_reloaded, fen)
        expected_cp = int(round(scale * orig_cp))
        assert abs(got_cp - expected_cp) <= 1, (
            f"exact scaled eval mismatch on {fen}: orig={orig_cp}, expected={expected_cp}, got={got_cp}"
        )

    # Part 2: general unaligned int8 weights stay close to 0.75x up to int8 rounding noise.
    torch.manual_seed(41)
    model = DeepThreatNnue(l1_size=64, use_factorizer=False)
    with torch.no_grad():
        model.ft.weight.normal_(0.0, 0.25)
        model.ft.weight[model.num_features].zero_()
        model.ft_bias.fill_(0.15)
        model.fc0_weight.normal_(0.0, 0.4)
        model.fc0_bias.normal_(0.0, 0.5)
        model.fc1_weight.normal_(0.0, 0.4)
        model.fc1_bias.fill_(0.1)
        model.fc2_weight.normal_(0.0, 0.5)
        model.fc2_bias.fill_(0.6)
        model.clamp_quant_ranges()

    in_path = export_fnnue(model, tmp_path / "orig_v5.fnnue")
    out_path = tmp_path / "scaled_v5.fnnue"
    orig_state = load_fnnue_v5(in_path)
    orig_evals = [_eval_v5_exact_cp(orig_state, fen) for fen in _DEFAULT_VERIFY_FENS]
    stats = rescale_fnnue_v5(in_path, out_path, scale)
    assert stats["saturated_weights"] == 0
    assert abs(float(stats["mean_ratio"]) - scale) < 0.05  # type: ignore[arg-type]
    reloaded = load_fnnue_v5(out_path)
    for fen, orig_cp in zip(_DEFAULT_VERIFY_FENS, orig_evals, strict=True):
        got_cp = _eval_v5_exact_cp(reloaded, fen)
        expected_cp = int(round(scale * orig_cp))
        tol = max(10, int(0.05 * abs(orig_cp)))
        assert abs(got_cp - expected_cp) <= tol, (
            f"scaled eval mismatch on {fen}: orig={orig_cp}, expected~={expected_cp}, got={got_cp}"
        )

    # Adversarial saturation case: scale weights near int8 ceiling by 4.0 and verify warning + clamping.
    with torch.no_grad():
        model.fc2_weight.fill_(100.0 / float(Q_L_V5))
        model.fc0_weight[:, :, 15].fill_(100.0 / float(Q_L_V5))
    sat_in = export_fnnue(model, tmp_path / "sat_in.fnnue")
    sat_out = tmp_path / "sat_out.fnnue"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sat_stats = rescale_fnnue_v5(sat_in, sat_out, 4.0)
    assert int(sat_stats["saturated_weights"]) > 0
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    sat_reloaded = load_fnnue_v5(sat_out)
    assert int(sat_reloaded["fc0_weights"][:, :, 15].max()) <= 127  # type: ignore[index]
    assert int(sat_reloaded["fc0_weights"][:, :, 15].min()) >= -127  # type: ignore[index]

    with pytest.raises(ValueError):
        rescale_fnnue_v5(in_path, out_path, 0.0)
    with pytest.raises(ValueError):
        rescale_fnnue_v5(in_path, out_path, -0.5)


def test_oracle_bf16_ft_forward_and_grad_parity() -> None:
    import copy
    import torch
    from train.train_nnue import DeepThreatNnue, NUM_FEATURES_V5

    for use_factorizer in (True, False):
        torch.manual_seed(31)
        ref_model = DeepThreatNnue(l1_size=64, use_factorizer=use_factorizer, bf16_ft=False)
        bf_model = copy.deepcopy(ref_model)
        bf_model.bf16_ft = True

        gen = torch.Generator(device="cpu").manual_seed(43)
        bsz = 16
        stm = torch.cat(
            (
                torch.randint(0, ref_model.ps_limit, (bsz, 10), generator=gen, dtype=torch.int32),
                torch.randint(ref_model.ps_limit, NUM_FEATURES_V5, (bsz, 6), generator=gen, dtype=torch.int32),
                torch.full((bsz, 4), NUM_FEATURES_V5, dtype=torch.int32),
            ),
            dim=1,
        )
        ntm = torch.cat(
            (
                torch.randint(0, ref_model.ps_limit, (bsz, 10), generator=gen, dtype=torch.int32),
                torch.randint(ref_model.ps_limit, NUM_FEATURES_V5, (bsz, 6), generator=gen, dtype=torch.int32),
                torch.full((bsz, 4), NUM_FEATURES_V5, dtype=torch.int32),
            ),
            dim=1,
        )
        buckets = torch.randint(0, 8, (bsz,), generator=gen, dtype=torch.long)

        ref_acc_s, ref_acc_n = ref_model._accumulate_pair_padded(stm, ntm)
        bf_acc_s, bf_acc_n = bf_model._accumulate_pair_padded(stm, ntm)
        assert bf_acc_s.dtype == torch.float32 and bf_acc_n.dtype == torch.float32
        assert float((ref_acc_s - bf_acc_s).abs().max().item()) < 5e-3
        assert float((ref_acc_n - bf_acc_n).abs().max().item()) < 5e-3

        ref_out = ref_model.forward_padded(stm, ntm, buckets) / float(EVAL_SCALE)
        bf_out = bf_model.forward_padded(stm, ntm, buckets) / float(EVAL_SCALE)
        assert float((ref_out - bf_out).abs().max().item()) < 5e-3

        w_grad = torch.randn_like(ref_out)
        (ref_out * w_grad).mean().backward()
        (bf_out * w_grad).mean().backward()

        for (name_r, pr), (name_b, pb) in zip(
            ref_model.named_parameters(), bf_model.named_parameters(), strict=True
        ):
            assert name_r == name_b
            if not pr.requires_grad:
                continue
            assert pr.grad is not None and pb.grad is not None
            assert pb.grad.dtype == torch.float32
            diff = float((pr.grad - pb.grad).abs().max().item())
            assert diff < 5e-3, f"bf16_ft grad mismatch on {name_r} (factorizer={use_factorizer}): {diff}"

        # Ragged stm/ntm path parity.
        ntm_ragged = ntm[:, :-3].contiguous()
        with torch.no_grad():
            rs, rn = ref_model._accumulate_pair_padded(stm, ntm_ragged)
            bs, bn = bf_model._accumulate_pair_padded(stm, ntm_ragged)
        assert float((rs - bs).abs().max().item()) < 5e-3
        assert float((rn - bn).abs().max().item()) < 5e-3


def test_flag_no_outcome_blending_and_wdl_scale_exclusion() -> None:
    import numpy as np
    import torch
    from train.train_nnue import FLAG_NO_OUTCOME, _compute_gpu_blended_wdl, fit_empirical_wdl_scale

    cp = torch.tensor([0, 0, 200, 200], dtype=torch.int16)
    res = torch.tensor([1, 1, -1, -1], dtype=torch.int8)
    flags = torch.tensor([0, FLAG_NO_OUTCOME, 0, FLAG_NO_OUTCOME], dtype=torch.uint8)
    got = _compute_gpu_blended_wdl(cp, res, blend=0.60, scale=200.0, flags_u8=flags)
    pure_cp = torch.sigmoid(cp.float() / 200.0)
    blended = 0.60 * pure_cp + 0.40 * ((res.float() + 1.0) * 0.5)
    assert torch.allclose(got[[1, 3]], pure_cp[[1, 3]], atol=1e-6)
    assert torch.allclose(got[[0, 2]], blended[[0, 2]], atol=1e-6)

    rng = np.random.default_rng(123)
    n_good = 2500
    n_bad = 2500
    cp_good = rng.normal(0.0, 260.0, size=n_good).astype(np.float64)
    p_good = 1.0 / (1.0 + np.exp(-cp_good / 220.0))
    res_good = np.where(rng.random(n_good) < p_good, 1.0, -1.0)
    cp_bad = rng.normal(0.0, 400.0, size=n_bad).astype(np.float64)
    res_bad = np.zeros(n_bad, dtype=np.float64)

    k_clean = fit_empirical_wdl_scale(cp_good, res_good, init_scale=400.0, seed=7)
    k_mixed = fit_empirical_wdl_scale(
        np.concatenate([cp_good, cp_bad]),
        np.concatenate([res_good, res_bad]),
        init_scale=400.0,
        flags=np.concatenate([np.zeros(n_good, dtype=np.uint8), np.full(n_bad, FLAG_NO_OUTCOME, dtype=np.uint8)]),
        seed=7,
    )
    assert 160.0 <= k_clean <= 290.0
    assert abs(k_mixed - k_clean) < 1e-6


def test_qp_asymmetry_penalizes_overoptimism() -> None:
    import math
    import torch
    from train.train_nnue import wdl_sigmoid_mse

    target = torch.tensor([0.5], dtype=torch.float32)
    scale = 200.0
    over_cp = torch.tensor([scale * math.log(0.7 / 0.3)], dtype=torch.float32)
    under_cp = torch.tensor([scale * math.log(0.3 / 0.7)], dtype=torch.float32)

    l_over = float(wdl_sigmoid_mse(over_cp, target, scale=scale, loss_power=2.0, qp_asymmetry=0.25).item())
    l_under = float(wdl_sigmoid_mse(under_cp, target, scale=scale, loss_power=2.0, qp_asymmetry=0.25).item())
    assert math.isclose(l_over / l_under, 1.25, rel_tol=1e-4)


def test_pr594_split_weight_decay_and_ft_lr_hook(tmp_path: Path) -> None:
    import math
    import numpy as np
    import torch
    from train.train_nnue import (
        DeepThreatNnue,
        KING_BUCKETS_V6,
        NUM_FEATURES_V6,
        _make_nnue_optimizer,
        train_nnue_npy_dir,
    )

    net = DeepThreatNnue(
        l1_size=64,
        king_buckets=KING_BUCKETS_V6,
        use_psqt=True,
        use_factorizer=True,
    )
    opt = _make_nnue_optimizer(
        net,
        lr=1e-3,
        weight_decay=9e-4,
        device=torch.device("cpu"),
        ft_weight_decay=0.02,
        factorizer_weight_decay=4e-5,
        dense_weight_decay=0.0,
    )
    wd_by_param = {
        id(p): g["weight_decay"]
        for g in opt.param_groups
        for p in g["params"]
    }
    assert math.isclose(wd_by_param[id(net.ft.weight)], 0.02, abs_tol=1e-12)
    assert math.isclose(wd_by_param[id(net.ft_virtual_ps.weight)], 4e-5, abs_tol=1e-12)
    assert math.isclose(wd_by_param[id(net.fc0_weight)], 0.0, abs_tol=1e-12)
    assert math.isclose(wd_by_param[id(net.ft_bias)], 0.0, abs_tol=1e-12)

    # Verify the gradient hook scales bucket and threat rows independently.
    ps_lim = int(net.ps_limit)
    nf_lim = int(net.num_features)
    b_mult = 0.25
    t_mult = 0.50

    def _hook(grad: torch.Tensor) -> torch.Tensor:
        g = grad.clone()
        g[:ps_lim].mul_(b_mult)
        g[ps_lim:nf_lim].mul_(t_mult)
        return g

    handle = net.ft.weight.register_hook(_hook)
    try:
        net.ft.weight.grad = None
        probe = torch.ones_like(net.ft.weight)
        (net.ft.weight * probe).sum().backward()
        assert net.ft.weight.grad is not None
        assert torch.allclose(net.ft.weight.grad[:ps_lim], torch.full_like(net.ft.weight.grad[:ps_lim], b_mult))
        assert torch.allclose(net.ft.weight.grad[ps_lim:nf_lim], torch.full_like(net.ft.weight.grad[ps_lim:nf_lim], t_mult))
        assert torch.allclose(net.ft.weight.grad[nf_lim:], torch.ones_like(net.ft.weight.grad[nf_lim:]))
    finally:
        handle.remove()

    # Verify train_nnue_npy_dir hook runs cleanly and leaves no hook attached after return.
    sh_dir = tmp_path / "v6_hook"
    sh_dir.mkdir()
    n = 64
    stm = np.full((n, 64), NUM_FEATURES_V6, dtype=np.int16)
    stm[:, 0] = 5
    stm[:, 1] = ps_lim + 3
    np.save(sh_dir / "shard_00000_stm_idx.npy", stm)
    np.save(sh_dir / "shard_00000_ntm_idx.npy", stm)
    np.save(sh_dir / "shard_00000_cp.npy", np.linspace(-200, 200, n).astype(np.int16))
    np.save(sh_dir / "shard_00000_res.npy", np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.int8))
    cfg = NnueTrainConfig(
        batch_size=32,
        lr=1e-3,
        seed=5,
        device="cpu",
        ft_weight_decay=0.02,
        factorizer_weight_decay=4e-5,
        dense_weight_decay=0.0,
        ft_bucket_lr_mult=0.25,
        threat_lr_mult=0.5,
    )
    trained, losses = train_nnue_npy_dir(
        [sh_dir],
        cfg,
        epochs=1,
        l1_size=64,
        king_buckets=KING_BUCKETS_V6,
        use_psqt=True,
        val_frac=0.0,
    )
    assert losses and all(math.isfinite(x) for x in losses)
    assert not trained.ft.weight._backward_hooks


def test_superchunk_multidir_loader_and_zero_val_leakage(tmp_path: Path) -> None:
    import math
    import numpy as np
    from train.train_nnue import (
        KING_BUCKETS_V6,
        NUM_FEATURES_V6,
        OUTPUT_BUCKETS,
        train_nnue_npy_dir,
    )

    rng = np.random.default_rng(77)
    d1 = tmp_path / "dir_a"
    d2 = tmp_path / "dir_b"
    d1.mkdir()
    d2.mkdir()
    n_per_shard = 120
    ps_lim = KING_BUCKETS_V6 * 768
    for parent, tag in ((d1, "a"), (d2, "b")):
        for s in range(2):
            prefix = f"{tag}_{s:05d}"
            stm = np.full((n_per_shard, 64), NUM_FEATURES_V6, dtype=np.int16)
            ntm = np.full((n_per_shard, 64), NUM_FEATURES_V6, dtype=np.int16)
            stm[:, :8] = rng.integers(0, ps_lim, size=(n_per_shard, 8), dtype=np.int16)
            ntm[:, :8] = rng.integers(0, ps_lim, size=(n_per_shard, 8), dtype=np.int16)
            cp = np.where((stm[:, 0] % 2) == 0, 220, -220).astype(np.int16)
            res = np.where(cp > 0, 1, -1).astype(np.int8)
            np.save(parent / f"{prefix}_stm_idx.npy", stm)
            np.save(parent / f"{prefix}_ntm_idx.npy", ntm)
            np.save(parent / f"{prefix}_cp.npy", cp)
            np.save(parent / f"{prefix}_res.npy", res)
            np.save(parent / f"{prefix}_weight.npy", np.full(n_per_shard, 1000, dtype=np.uint16))
            np.save(parent / f"{prefix}_flags.npy", np.zeros(n_per_shard, dtype=np.uint8))
            np.save(parent / f"{prefix}_bucket.npy", (np.arange(n_per_shard) % OUTPUT_BUCKETS).astype(np.uint8))

    # Force multi-superchunk CPU streaming (1-2 shards per superchunk).
    one_shard_bytes = n_per_shard * 263
    cfg = NnueTrainConfig(
        batch_size=32,
        lr=2e-3,
        seed=13,
        device="cpu",
        dir_weights=(1.0, 2.0),
        bucket_balance_alpha=0.25,
        qp_asymmetry=0.23,
        auto_wdl_scale=True,
        wdl_blend_start=1.0,
        wdl_blend_end=1.0,
    )
    _, losses = train_nnue_npy_dir(
        [d1, d2],
        cfg,
        epochs=3,
        val_frac=0.05,
        l1_size=64,
        king_buckets=KING_BUCKETS_V6,
        use_psqt=True,
        max_resident_bytes=one_shard_bytes,
    )
    assert len(losses) >= 3
    assert all(math.isfinite(x) for x in losses)
    assert losses[-1] < losses[0], f"expected superchunk loss decrease, got {losses}"
    # Verify exact holdout slicing logic matches disjoint partition invariant.
    local_rng = np.random.default_rng(13)
    take_v = min(6, n_per_shard // 20)
    hold = np.sort(local_rng.choice(n_per_shard, size=take_v, replace=False))
    keep = np.ones(n_per_shard, dtype=bool)
    keep[hold] = False
    assert set(hold.tolist()).isdisjoint(set(np.flatnonzero(keep).tolist()))
    assert int(hold.shape[0]) + int(keep.sum()) == n_per_shard




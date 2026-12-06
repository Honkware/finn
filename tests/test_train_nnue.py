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



"""Unit, parity, QAT optimization, Rust FINNWT01 export, and co-training flywheel tests."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train.co_train import (
    CoTrainConfig,
    build_co_train_artifacts,
    compute_priority_weight,
    uci_to_policy_index,
)
from train.models.looped_smolgen import (
    LoopedSmolgenConfig,
    LoopedSmolgenNet,
    POLICY_SIZE,
    export_finn_weights,
)
from train.muon import MuonAdamW
from train.train_transformer import (
    NpzShardDataset,
    compute_multitask_loss,
    make_synthetic_batch,
    train_stage1,
)


def test_frontier_config_parameter_count_in_100m_to_150m() -> None:
    cfg = LoopedSmolgenConfig.frontier()
    with torch.device("meta"):
        model = LoopedSmolgenNet(cfg)

    unique_params = sum(p.numel() for p in set(model.parameters()))
    assert 100_000_000 <= unique_params <= 150_000_000, (
        f"frontier unique parameter count {unique_params:,} outside [100M, 150M]"
    )
    assert cfg.n_prelude + cfg.n_loop_layers * cfg.k_tier1 + cfg.n_coda == 20
    assert cfg.n_prelude + cfg.n_loop_layers * cfg.k_tier2 + cfg.n_coda == 36


def test_tier1_to_tier2_resume_matches_full_unrolled_forward() -> None:
    torch.manual_seed(7)
    cfg = LoopedSmolgenConfig.micro()
    model = LoopedSmolgenNet(cfg).eval()
    planes = torch.rand((3, cfg.input_planes, 64), dtype=torch.float32)

    with torch.no_grad():
        out_t1, loop_state = model.forward_tier1(planes)
        out_t2 = model.forward_tier2(loop_state)
        out_full = model.forward_full(planes, k_loops=cfg.k_tier2)
        out_t1_full = model.forward_full(planes, k_loops=cfg.k_tier1)

    assert loop_state.shape == (3, 64, cfg.d_model)
    assert out_t2.wdl_logits.shape == (3, 3)
    assert out_t2.uncertainty_logvar.shape == (3,)
    assert out_t2.mlh.shape == (3,)
    assert out_t2.policy_logits.shape == (3, POLICY_SIZE)

    for name, a, b in (
        ("wdl_logits", out_t2.wdl_logits, out_full.wdl_logits),
        ("uncertainty_logvar", out_t2.uncertainty_logvar, out_full.uncertainty_logvar),
        ("mlh", out_t2.mlh, out_full.mlh),
        ("policy_logits", out_t2.policy_logits, out_full.policy_logits),
        ("tier1_wdl", out_t1.wdl_logits, out_t1_full.wdl_logits),
    ):
        max_err = float((a - b).abs().max().item())
        assert max_err < 1e-5, f"{name} resume parity error {max_err} >= 1e-5"


def test_muon_training_step_reduces_loss_with_qat() -> None:
    torch.manual_seed(11)
    cfg = LoopedSmolgenConfig.micro()
    model = LoopedSmolgenNet(cfg, qat_enabled=True).train()
    optimizer = MuonAdamW.from_model(model, lr=8e-3, adamw_lr=2e-3, weight_decay=0.01)

    muon_groups = [g for g in optimizer.param_groups if g.get("use_muon")]
    adamw_groups = [g for g in optimizer.param_groups if not g.get("use_muon")]
    assert muon_groups and sum(len(g["params"]) for g in muon_groups) > 0
    assert adamw_groups and sum(len(g["params"]) for g in adamw_groups) > 0

    batch = make_synthetic_batch(batch_size=8, seed=19, device="cpu")
    losses: list[float] = []
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        out_t1, loop_state = model.forward_tier1(batch.planes)
        out_t2 = model.forward_tier2(loop_state)
        loss, _ = compute_multitask_loss(out_t1, out_t2, batch)
        assert torch.isfinite(loss)
        loss.backward()
        for param in model.parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().item()))

    assert losses[-1] < losses[0], f"expected loss drop across 4 QAT steps, got {losses}"


def test_export_finn_weights_parsed_by_rust_verify_weights(tmp_path: Path) -> None:
    torch.manual_seed(23)
    cfg = LoopedSmolgenConfig.micro()
    model = LoopedSmolgenNet(cfg).eval()
    out_finn = tmp_path / "micro_int8.finn"

    summary = export_finn_weights(model, out_finn, quant_mode="int8")
    assert out_finn.is_file()
    assert summary["quantized_tensors"] > 0
    assert summary["bytes"] == out_finn.stat().st_size

    proc = subprocess.run(
        [
            "cargo",
            "run",
            "--release",
            "-p",
            "finn-gpu",
            "--example",
            "verify_weights",
            "--",
            str(out_finn),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"verify_weights failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "d_model=64" in proc.stdout
    assert "n_heads=4" in proc.stdout
    assert "k_tier1=1" in proc.stdout
    assert "k_tier2=2" in proc.stdout
    assert "quant=Int8" in proc.stdout


def test_co_train_upweights_ab_refutations_and_emits_nnue_targets(tmp_path: Path) -> None:
    records = [
        {
            "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            "gpu_q": 0.05,
            "ab_cp": 22,
            "ab_is_mate": False,
            "ab_best_move": "e7e5",
            "mcgs_wdl": [0.35, 0.35, 0.30],
            "mcgs_policy_top": [["e7e5", 0.55], ["c7c5", 0.45]],
            "outcome": 0.0,
        },
        {
            "fen": "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "gpu_q": 0.65,
            "ab_cp": -480,
            "ab_is_mate": False,
            "ab_best_move": "c2c3",
            "mcgs_wdl": [0.75, 0.15, 0.10],
            "mcgs_policy_top": [["b1c3", 0.70], ["c2c3", 0.30]],
            "outcome": -1.0,
        },
        {
            "fen": "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
            "gpu_q": 0.10,
            "ab_cp": 10000,
            "ab_is_mate": True,
            "ab_best_move": "d1d8",
            "mcgs_wdl": [0.40, 0.30, 0.30],
            "mcgs_policy_top": [["g2g3", 0.80], ["d1d8", 0.20]],
            "outcome": 1.0,
        },
    ]

    in_jsonl = tmp_path / "disagreements.jsonl"
    in_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    out_shard = tmp_path / "weighted_shard.npz"
    out_nnue = tmp_path / "nnue_targets.jsonl"

    cfg = CoTrainConfig()
    stats = build_co_train_artifacts(in_jsonl, out_shard, out_nnue, cfg=cfg)
    assert stats["records"] == 3.0
    assert stats["refutation_count"] == 2.0
    assert stats["mate_count"] == 1.0

    w_quiet = compute_priority_weight(0.05, 22, False, cfg=cfg)
    w_tactical = compute_priority_weight(0.65, -480, False, cfg=cfg)
    w_mate = compute_priority_weight(0.10, 10000, True, cfg=cfg)
    assert w_mate > w_tactical > w_quiet

    with np.load(out_shard) as shard:
        assert shard["planes"].shape == (3, 112, 64)
        assert shard["wdl"].shape == (3, 3)
        assert shard["policy"].shape == (3, POLICY_SIZE)
        assert shard["weight"].shape == (3,)
        assert float(shard["weight"][2]) > float(shard["weight"][1]) > float(shard["weight"][0])
        mate_move_idx = uci_to_policy_index("d1d8", black_to_move=False)
        assert mate_move_idx is not None
        assert float(shard["policy"][2, mate_move_idx]) > 0.80

    nnue_rows = [json.loads(line) for line in out_nnue.read_text(encoding="utf-8").splitlines() if line]
    assert len(nnue_rows) == 3
    for row in nnue_rows:
        assert set(row.keys()) == {"fen", "wdl_target", "weight"}
        wdl = row["wdl_target"]
        assert len(wdl) == 3
        assert all(0.0 <= v <= 1.0 for v in wdl)
        assert math.isclose(sum(wdl), 1.0, abs_tol=1e-4)
        assert row["weight"] >= cfg.base_weight
    assert nnue_rows[2]["weight"] > nnue_rows[1]["weight"] > nnue_rows[0]["weight"]

    # Confirm the weighted shard trains cleanly through Stage-1 training loop.
    ds = NpzShardDataset(out_shard)
    assert len(ds) == 3
    stage1_stats = train_stage1(
        LoopedSmolgenConfig.micro(),
        data_path=out_shard,
        steps=2,
        batch_size=3,
        qat_start_step=1,
    )
    assert math.isfinite(stage1_stats["final_loss"])


def test_train_stage1_ema_and_symmetric_stm(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "micro_ema.pt"
    finn_path = tmp_path / "micro_ema.finn"
    stats = train_stage1(
        LoopedSmolgenConfig.micro(),
        smoke=True,
        steps=4,
        batch_size=4,
        symmetric_stm=True,
        ema_decay=0.95,
        save_ckpt=ckpt_path,
        output_finn=finn_path,
        quant_mode="fp16",
    )
    assert math.isfinite(stats["final_loss"])
    assert finn_path.is_file() and finn_path.stat().st_size > 64

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert "model" in ckpt and "ema_model" in ckpt
    assert float(ckpt["model"]["input_proj.weight"][:, 108].abs().max()) == 0.0
    assert float(ckpt["ema_model"]["input_proj.weight"][:, 108].abs().max()) == 0.0


def test_train_stage1_wsd_progressive_loop_and_hard_mining() -> None:
    from train.train_transformer import wsd_lr_multiplier

    assert math.isclose(wsd_lr_multiplier(0, 100, warmup_steps=10, decay_frac=0.2), 0.1, rel_tol=1e-5)
    assert math.isclose(wsd_lr_multiplier(50, 100, warmup_steps=10, decay_frac=0.2), 1.0, rel_tol=1e-5)
    assert wsd_lr_multiplier(99, 100, warmup_steps=10, decay_frac=0.2) < 0.1

    stats = train_stage1(
        LoopedSmolgenConfig.micro(),
        smoke=True,
        steps=6,
        batch_size=8,
        warmup_steps=2,
        lr_schedule="wsd",
        decay_frac=0.25,
        tier2_start_step=3,
        hard_mine_gamma=0.4,
    )
    assert math.isfinite(stats["final_loss"])
    assert stats["consistency"] >= 0.0


def test_tier1_heads_receive_direct_gradients_under_dual_tier_loss() -> None:
    from train.models.looped_smolgen import ModelOutput, POLICY_SIZE
    from train.train_transformer import TrainingBatch, compute_multitask_loss

    bsz = 4
    t1 = ModelOutput(
        wdl_logits=torch.zeros(bsz, 3, requires_grad=True),
        uncertainty_logvar=torch.full((bsz,), -1.0, requires_grad=True),
        policy_logits=torch.zeros(bsz, POLICY_SIZE, requires_grad=True),
        mlh=torch.full((bsz,), 5.0, requires_grad=True),
    )
    t2 = ModelOutput(
        wdl_logits=torch.zeros(bsz, 3, requires_grad=True),
        uncertainty_logvar=torch.full((bsz,), -1.0, requires_grad=True),
        policy_logits=torch.zeros(bsz, POLICY_SIZE, requires_grad=True),
        mlh=torch.full((bsz,), 5.0, requires_grad=True),
    )
    batch = TrainingBatch(
        planes=torch.zeros(bsz, 112, 8, 8),
        wdl=torch.tensor([[1.0, 0.0, 0.0]] * bsz),
        policy=torch.zeros(bsz, dtype=torch.long),
        mlh=torch.full((bsz,), 40.0),
        weight=torch.ones(bsz),
    )
    loss, _ = compute_multitask_loss(t1, t2, batch, use_tier2=True)
    loss.backward()
    assert t1.policy_logits.grad is not None and float(t1.policy_logits.grad.abs().max()) > 0.0
    assert t1.uncertainty_logvar.grad is not None and float(t1.uncertainty_logvar.grad.abs().max()) > 0.0
    assert t1.mlh.grad is not None and float(t1.mlh.grad.abs().max()) > 0.0


def test_policy_head_index_select_matches_2d_indexing_bit_exact() -> None:
    from train.models.looped_smolgen import BASE_POLICY_MOVES, PolicyHead

    torch.manual_seed(17)
    cfg = LoopedSmolgenConfig.micro()
    head = PolicyHead(cfg, qat_enabled=False).eval()
    tokens = torch.randn(4, 64, cfg.d_model)
    with torch.no_grad():
        got = head(tokens)
        from_feat = head.from_proj(tokens)
        to_feat = head.to_proj(tokens)
        pair_logits = torch.matmul(from_feat, to_feat.transpose(-1, -2)) * head.scale
        base_ref = pair_logits[:, head.from_idx, head.to_idx]
        promo_rank = head.underpromo_proj(to_feat[:, 56:64, :])
        promo_ref = promo_rank[:, head.underpromo_to_file, head.underpromo_kind]
        ref = torch.cat([base_ref[:, :BASE_POLICY_MOVES], base_ref[:, BASE_POLICY_MOVES:] + promo_ref], dim=-1)
    assert float((got - ref).abs().max().item()) == 0.0


def test_discover_shards_combines_npz_and_bitpacked_npy(tmp_path: Path) -> None:
    from train.train_transformer import _discover_shards

    a = tmp_path / "a_shard.npz"
    b = tmp_path / "b_shard_planes_bits.npy"
    c = tmp_path / "c_other.npy"
    a.write_bytes(b"")
    b.write_bytes(b"")
    c.write_bytes(b"")
    found = _discover_shards(tmp_path)
    assert found == [a, b]


def test_compute_distill_loss_topk_mask_and_sample_weight() -> None:
    from train.models.looped_smolgen import ModelOutput
    from train.train_transformer import compute_distill_loss_tensor

    bsz = 2
    t_pol = torch.full((bsz, POLICY_SIZE), -10.0)
    t_pol[0, :4] = torch.tensor([5.0, 4.0, 3.0, 2.0])
    t_pol[1, :4] = torch.tensor([5.0, 4.0, 3.0, 2.0])
    s_pol = torch.zeros((bsz, POLICY_SIZE), requires_grad=True)
    teacher = ModelOutput(
        wdl_logits=torch.tensor([[2.0, 0.0, -1.0], [2.0, 0.0, -1.0]]),
        uncertainty_logvar=torch.zeros(bsz),
        mlh=torch.full((bsz,), 30.0),
        policy_logits=t_pol,
    )
    student = ModelOutput(
        wdl_logits=torch.zeros((bsz, 3), requires_grad=True),
        uncertainty_logvar=torch.zeros(bsz, requires_grad=True),
        mlh=torch.full((bsz,), 25.0, requires_grad=True),
        policy_logits=s_pol,
    )
    # Heavily favor sample 0 over sample 1.
    w = torch.tensor([10.0, 0.1])
    loss = compute_distill_loss_tensor(student, teacher, temp=1.5, sample_w=w, policy_top_k=64)
    assert torch.isfinite(loss)
    loss.backward()
    assert s_pol.grad is not None
    assert float(s_pol.grad[0].abs().sum().item()) > 10.0 * float(s_pol.grad[1].abs().sum().item())


def test_het_nll_detaches_q_pred_from_wdl_gradients() -> None:
    from train.models.looped_smolgen import ModelOutput
    from train.train_transformer import LossConfig, TrainingBatch, compute_multitask_loss

    bsz = 4
    batch = TrainingBatch(
        planes=torch.zeros(bsz, 112, 64),
        wdl=torch.tensor([[0.9, 0.05, 0.05]] * bsz),
        policy=torch.zeros(bsz, dtype=torch.long),
        mlh=torch.full((bsz,), 25.0),
        weight=torch.ones(bsz),
    )
    grads = []
    for uw in (0.0, 5.0):
        t1 = ModelOutput(
            wdl_logits=torch.tensor([[0.2, 0.1, -0.3]] * bsz, requires_grad=True),
            uncertainty_logvar=torch.full((bsz,), -2.0, requires_grad=True),
            policy_logits=torch.zeros(bsz, POLICY_SIZE, requires_grad=True),
            mlh=torch.full((bsz,), 20.0, requires_grad=True),
        )
        t2 = ModelOutput(
            wdl_logits=torch.tensor([[0.2, 0.1, -0.3]] * bsz, requires_grad=True),
            uncertainty_logvar=torch.full((bsz,), -2.0, requires_grad=True),
            policy_logits=torch.zeros(bsz, POLICY_SIZE, requires_grad=True),
            mlh=torch.full((bsz,), 20.0, requires_grad=True),
        )
        loss, _ = compute_multitask_loss(
            t1,
            t2,
            batch,
            cfg=LossConfig(uncertainty_weight=uw, tier1_uncertainty_weight=uw),
            use_tier2=True,
        )
        loss.backward()
        assert t2.wdl_logits.grad is not None and t1.wdl_logits.grad is not None
        grads.append((t1.wdl_logits.grad.clone(), t2.wdl_logits.grad.clone()))
    assert torch.allclose(grads[0][0], grads[1][0], atol=1e-7)
    assert torch.allclose(grads[0][1], grads[1][1], atol=1e-7)


def test_rescore_stm_idx_decoder_and_gated_blend_parity() -> None:
    from scripts.rescore_shards_emmy import (
        FLAG_STM_MIRRORED,
        V6_PS_LIMIT,
        compute_gated_rescore_cp,
        decode_stm_idx_to_planes,
    )
    from train.train_nnue import extract_fen_features_v6

    piece_map = {"P": (0, 0), "N": (0, 1), "B": (0, 2), "R": (0, 3), "Q": (0, 4), "K": (0, 5),
                 "p": (1, 0), "n": (1, 1), "b": (1, 2), "r": (1, 3), "q": (1, 4), "k": (1, 5)}

    def _ref_planes_from_fen(fen: str) -> tuple[torch.Tensor, bool]:
        board_part, stm_part = fen.split()[:2]
        stm_c = 0 if stm_part == "w" else 1
        ref = torch.zeros((112, 64), dtype=torch.float32)
        stm_king_sq = -1
        for r_idx, rank_str in enumerate(board_part.split("/")):
            rank = 7 - r_idx
            file_i = 0
            for ch in rank_str:
                if ch.isdigit():
                    file_i += int(ch)
                    continue
                color, piece = piece_map[ch]
                sq = rank * 8 + file_i
                rel_c = 0 if color == stm_c else 1
                osq = sq if stm_c == 0 else (sq ^ 56)
                ref[rel_c * 6 + piece, osq] = 1.0
                if color == stm_c and piece == 5:
                    stm_king_sq = sq
                file_i += 1
        assert stm_king_sq >= 0
        ref[111, :] = 1.0
        return ref, (stm_king_sq & 7) >= 4

    fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",  # W king e1 (mirrored)
        "2kr3r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/2KR3R w - - 0 8",  # W king c1 (unmirrored)
        "r4rk1/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R4RK1 b - - 2 9",  # B king g8 (mirrored)
        "2kr4/pppq1ppp/2n1bn2/4p3/4P3/2N1BN2/PPPQ1PPP/3R2K1 b - - 0 10",  # B king c8 (unmirrored)
    ]
    rows_idx = []
    rows_flg = []
    refs = []
    for fen in fens:
        wf, bf, stm = extract_fen_features_v6(fen)
        feats = wf if stm == 0 else bf
        padded = feats + [V6_PS_LIMIT] * max(0, 64 - len(feats))
        rows_idx.append(padded[:64])
        ref, is_mirrored = _ref_planes_from_fen(fen)
        rows_flg.append(FLAG_STM_MIRRORED if is_mirrored else 0)
        refs.append(ref)

    got = decode_stm_idx_to_planes(
        torch.tensor(rows_idx, dtype=torch.int16),
        flags=torch.tensor(rows_flg, dtype=torch.uint8),
        dtype=torch.float32,
    )
    assert torch.equal(got, torch.stack(refs, dim=0))

    # Gating: row 0 quiet/low-sigma blends; row 1 high-sigma, row 2 large diff, row 3 mate CP stay untouched.
    search_cp = torch.tensor([50, 50, 50, 2400], dtype=torch.int16)
    wdl_logits = torch.tensor([
        [1.0, 0.5, 0.0],
        [1.0, 0.5, 0.0],
        [5.0, 0.0, -5.0],
        [2.0, 0.0, -2.0],
    ], dtype=torch.float32)
    unc_lv = torch.tensor([-4.0, 0.0, -4.0, -4.0], dtype=torch.float32)  # sigma=0.135 vs 1.0
    mixed, gate = compute_gated_rescore_cp(
        search_cp, wdl_logits, unc_lv, blend=0.20, max_sigma=0.22, quiet_diff_cp=250.0, scale_cp=175.0
    )
    assert gate.tolist() == [True, False, False, False]
    assert int(mixed[0].item()) != 50
    assert mixed[1:].tolist() == [50, 50, 2400]


def test_looped_mid60_export_rust_roundtrip_and_mlh_scale(tmp_path: Path) -> None:
    from train.models.looped_smolgen import load_finn_weights
    from train.train_transformer import _config_from_name

    cfg = _config_from_name("looped_mid60")
    assert cfg == LoopedSmolgenConfig.mid60() == LoopedSmolgenConfig.looped_mid60()
    assert (cfg.d_model, cfg.n_heads, cfg.d_ff) == (640, 20, 1920)
    assert (cfg.n_prelude, cfg.n_loop_layers, cfg.k_tier1, cfg.k_tier2, cfg.n_coda) == (1, 6, 2, 4, 1)

    torch.manual_seed(31)
    model = LoopedSmolgenNet(cfg, mlh_norm_scale=64.0).eval()
    unique_params = sum(p.numel() for p in set(model.parameters()))
    assert 58_000_000 <= unique_params <= 59_500_000

    with torch.no_grad():
        model.value_head.bias[4].fill_(0.45)

    out_finn = tmp_path / "mid60_int8.finn"
    summary = export_finn_weights(model, out_finn, quant_mode="int8", mlh_norm_scale=64.0)
    assert out_finn.is_file()
    assert summary["bytes"] == out_finn.stat().st_size

    proc = subprocess.run(
        [
            "cargo",
            "run",
            "--quiet",
            "-p",
            "finn-gpu",
            "--example",
            "verify_weights",
            "--",
            str(out_finn),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"verify_weights failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "d_model=640" in proc.stdout
    assert "n_heads=20" in proc.stdout
    assert "d_ff=1920" in proc.stdout
    assert "k_tier1=2" in proc.stdout
    assert "k_tier2=4" in proc.stdout
    assert "quant=Int8" in proc.stdout

    reloaded = LoopedSmolgenNet(cfg, mlh_norm_scale=64.0).eval()
    info = load_finn_weights(reloaded, out_finn, mlh_norm_scale=64.0)
    assert info["dequantized_tensors"] > 0
    assert math.isclose(float(reloaded.value_head.bias[4].item()), 0.45, abs_tol=2e-3)


def test_torchao_fp8_filter_skips_board_level_smolgen_and_unwrap_preserves_qat() -> None:
    from train.models.looped_smolgen import QatLinear
    from train.train_transformer import _should_use_torchao_fp8, _unwrap_fp8_linear_inplace

    with torch.device("meta"):
        mid60 = LoopedSmolgenNet(LoopedSmolgenConfig.mid60())

    selected = [
        fqn for fqn, mod in mid60.named_modules() if _should_use_torchao_fp8(mod, fqn)
    ]
    assert len(selected) == 8 * 4  # 8 blocks x (qkv, out_proj, w_gate_up, w_down)
    assert all("smolgen" not in fqn for fqn in selected)
    assert all("input_proj" not in fqn and "value_head" not in fqn and "policy_head" not in fqn for fqn in selected)

    class _FakeFp8Linear(torch.nn.Linear):
        pass

    class _Container(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.keep_qat = QatLinear(16, 16, bias=False)
            self.wrap_fp8 = _FakeFp8Linear(16, 16, bias=False)

    box = _Container()
    w_before = box.wrap_fp8.weight
    replaced = _unwrap_fp8_linear_inplace(box)
    assert replaced == 1
    assert isinstance(box.keep_qat, QatLinear)
    assert type(box.wrap_fp8) is torch.nn.Linear
    assert box.wrap_fp8.weight is w_before


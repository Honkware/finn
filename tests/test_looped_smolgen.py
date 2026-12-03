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



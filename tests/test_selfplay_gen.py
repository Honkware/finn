"""Unit tests for native Finn self-play RL shard conversion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from train.selfplay_gen import convert_selfplay_jsonl_to_npz


def test_selfplay_jsonl_to_npz_builds_normalized_soft_policy(tmp_path: Path) -> None:
    log_path = tmp_path / "selfplay_r1.jsonl"
    recs = [
        {
            "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "best": "e2e4",
            "q": 0.12,
            "wdl": [0.42, 0.36, 0.22],
            "ab_cp": 25,
            "mlh": 34.5,
            "visits": [["e2e4", 60], ["d2d4", 40]],
        },
        {
            "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            "best": "c7c5",
            "q": -0.05,
            "wdl": [0.25, 0.45, 0.30],
            "ab_cp": -15,
            "mlh": 33.0,
            "visits": [["c7c5", 50], ["e7e5", 30]],
        },
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    out_npz = tmp_path / "selfplay_r1.npz"
    stats = convert_selfplay_jsonl_to_npz([log_path], out_npz, min_visits=16)
    assert stats["records"] == 2.0
    assert out_npz.exists()

    with np.load(out_npz) as data:
        assert data["planes"].shape == (2, 112, 64)
        assert data["wdl"].shape == (2, 3)
        assert data["policy"].shape == (2, 1858)
        assert np.allclose(data["wdl"].sum(axis=-1), 1.0, atol=1e-5)
        assert np.allclose(data["policy"].sum(axis=-1), 1.0, atol=1e-5)
        assert float(data["policy"][0].max()) == np.float32(0.6)


def test_selfplay_history_fens_and_mixed_sparse_loader_preserve_soft_policy(tmp_path: Path) -> None:
    import torch

    from train.models.looped_smolgen import LoopedSmolgenConfig, LoopedSmolgenNet
    from train.train_transformer import NpzShardDataset, TrainingBatch, compute_multitask_loss, train_stage1

    fen0 = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    fen1 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    fen2 = "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
    log_path = tmp_path / "selfplay_hist.jsonl"
    rec = {
        "fen": fen2,
        "history_fens": [fen0, fen1, fen2],
        "best": "g1f3",
        "q": 0.15,
        "wdl": [0.45, 0.35, 0.20],
        "ab_cp": 30,
        "mlh": 35.0,
        "visits": [["g1f3", 70], ["b1c3", 30]],
    }
    log_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    shard_dir = tmp_path / "mixed"
    shard_dir.mkdir()
    sp_npz = shard_dir / "selfplay_r2.npz"
    stats = convert_selfplay_jsonl_to_npz([log_path], sp_npz, min_visits=16, sparse_top_k=8)
    assert stats["records"] == 1.0

    with np.load(sp_npz) as data:
        planes = data["planes"][0]
        # Current board (t=0) and prior 2 history plies (t=1, t=2) must all be populated.
        assert int(planes[:12].sum()) == 32
        assert int(planes[13:25].sum()) == 32
        assert int(planes[26:38].sum()) == 32
        assert int(planes[39:51].sum()) == 0
        assert data["policy_idx"].shape == (1, 8)
        assert data["policy_prob"].shape == (1, 8)
        assert np.isclose(float(data["policy_prob"][0, 0]), 0.7, atol=1e-2)
        assert np.isclose(float(data["policy_prob"][0, 1]), 0.3, atol=1e-2)

    # Mix sparse soft-policy shard with a 1D hard-label shard and verify soft probs survive.
    hard_npz = shard_dir / "lichess_shard_0000.npz"
    np.savez(
        hard_npz,
        planes=np.zeros((2, 112, 64), dtype=np.uint8),
        wdl=np.full((2, 3), 1.0 / 3.0, dtype=np.float32),
        policy=np.array([10, 20], dtype=np.int64),
        mlh=np.array([25.0, 25.0], dtype=np.float32),
        weight=np.ones(2, dtype=np.float32),
    )

    ds = NpzShardDataset(shard_dir)
    assert ds.policy_prob is not None
    assert ds.policy.shape == (3, 8)
    assert ds.policy_prob.shape == (3, 8)
    # Last row is selfplay_r2.npz (sorted after lichess_shard_0000.npz) with 0.7/0.3 soft probs.
    assert np.isclose(float(ds.policy_prob[2, 0]), 0.7, atol=1e-2)
    assert np.isclose(float(ds.policy_prob[2, 1]), 0.3, atol=1e-2)
    assert np.isclose(float(ds.policy_prob[0, 0]), 1.0, atol=1e-2)

    cfg = LoopedSmolgenConfig.micro()
    net = LoopedSmolgenNet(cfg)
    batch = TrainingBatch(
        planes=ds.planes.float(),
        wdl=ds.wdl,
        policy=ds.policy,
        mlh=ds.mlh,
        weight=ds.weight,
        policy_prob=ds.policy_prob,
    )
    t1, state = net.forward_tier1(batch.planes)
    t2 = net.forward_tier2(state)
    loss, metrics = compute_multitask_loss(t1, t2, batch)
    assert torch.isfinite(loss)
    assert metrics["policy"] > 0.0

    ckpt_path = tmp_path / "base.pt"
    torch.save({"model": net.state_dict()}, ckpt_path)
    out_ckpt = tmp_path / "zeroed.pt"
    train_stage1(
        cfg,
        data_path=hard_npz,
        steps=1,
        batch_size=2,
        lr=1e-6,
        adamw_lr=1e-6,
        resume_ckpt=ckpt_path,
        save_ckpt=out_ckpt,
        zero_history_init=True,
    )
    loaded = torch.load(out_ckpt, map_location="cpu", weights_only=True)["model"]
    assert float(loaded["input_proj.weight"][:, 13:104].abs().max()) == 0.0


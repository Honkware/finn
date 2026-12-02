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

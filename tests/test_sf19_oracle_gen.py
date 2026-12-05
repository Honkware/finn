from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from train.sf19_oracle_gen import (
    build_oracle_shards,
    collect_candidates,
    generate_sf19_oracle,
    parse_uci_pv_lines,
)
from train.train_nnue import KING_BUCKETS_V5, _load_padded_nnue_shard
from train.train_transformer import NpzShardDataset


def test_parse_and_schema_roundtrip(tmp_path: Path) -> None:
    black_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    lines = [
        "info depth 14 seldepth 20 multipv 1 score cp 15 wdl 320 510 170 nodes 50000 pv e7e5 g1f3",
        "info depth 14 seldepth 19 multipv 2 score cp -10 wdl 260 520 220 nodes 50000 pv c7c5",
        "info depth 14 seldepth 18 multipv 3 score cp -35 wdl 210 510 280 nodes 50000 pv e7e6",
        "bestmove e7e5 ponder g1f3",
    ]
    smp = parse_uci_pv_lines(lines, black_fen)
    assert smp is not None
    assert abs(sum(smp.wdl) - 1.0) < 1e-5
    assert abs(smp.best_cp - 15.0) < 1e-5
    assert len(smp.pv_moves) == 3

    smp.gpu_q = -0.35
    tf_npz = tmp_path / "oracle_tf.npz"
    nnue_npz = tmp_path / "oracle_v5.npz"
    st = build_oracle_shards([smp], out_tf_npz=tf_npz, out_nnue_npz=nnue_npz, policy_temp_cp=60.0)
    assert st["records"] == 1.0
    assert st["mean_weight"] > 2.0

    ds = NpzShardDataset(tf_npz)
    assert len(ds) == 1
    planes, wdl, pol, mlh, wt = ds[0]
    assert planes.shape == (112, 64)
    assert abs(float(wdl.sum()) - 1.0) < 1e-4
    assert ds.policy_prob is not None
    assert (pol[:3] >= 0).all()
    assert abs(float(ds.policy_prob[0].float().sum()) - 1.0) < 1e-3
    assert float(wt) > 2.0
    assert 8.0 <= float(mlh) <= 90.0

    stm_p, ntm_p, t_wdl, t_w = _load_padded_nnue_shard(
        nnue_npz, wdl_scale=400.0, king_buckets=KING_BUCKETS_V5
    )
    assert stm_p.shape[0] == 1 and ntm_p.shape[0] == 1
    assert 0.0 < float(t_wdl[0]) < 1.0
    assert t_w is not None and float(t_w[0]) == float(wt)


def test_collect_prioritizes_disagree_and_mock_uci(tmp_path: Path) -> None:
    jl = tmp_path / "disagree.jsonl"
    fen_a = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    fen_b = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
    jl.write_text(
        json.dumps({"fen": fen_a, "gpu_q": 0.6}) + "\n",
        encoding="utf-8",
    )
    epd = tmp_path / "book.epd"
    epd.write_text(
        f"{fen_a}; id 1\n{fen_b}; id 2\n",
        encoding="utf-8",
    )
    cands = collect_candidates([epd, jl], max_positions=1, seed=7)
    assert len(cands) == 1
    assert cands[0].fen == fen_a
    assert cands[0].gpu_q == 0.6

    fake_sf = tmp_path / "fake_sf.py"
    fake_sf.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "for raw in sys.stdin:\n"
        "    cmd = raw.strip()\n"
        "    if cmd == 'uci':\n"
        "        print('id name FakeSF\\nuciok', flush=True)\n"
        "    elif cmd == 'isready':\n"
        "        print('readyok', flush=True)\n"
        "    elif cmd.startswith('go '):\n"
        "        print('info depth 10 multipv 1 score cp 24 wdl 340 500 160 pv e2e4', flush=True)\n"
        "        print('info depth 10 multipv 2 score cp 12 wdl 310 510 180 pv d2d4', flush=True)\n"
        "        print('bestmove e2e4', flush=True)\n"
        "    elif cmd == 'quit':\n"
        "        break\n",
        encoding="utf-8",
    )
    fake_sf.chmod(0o755)

    out_tf = tmp_path / "mock_tf.npz"
    out_nnue = tmp_path / "mock_v5.npz"
    st = generate_sf19_oracle(
        sf_bin=str(fake_sf),
        inputs=[jl, epd],
        out_tf_npz=out_tf,
        out_nnue_npz=out_nnue,
        workers=2,
        nodes=1000,
        multipv=2,
        max_positions=2,
    )
    assert st["records"] == 2.0
    assert NpzShardDataset(out_tf).wdl.shape == (2, 3)
    with np.load(out_nnue) as z:
        assert int(np.asarray(z["feature_version"]).item()) == 5
        assert z["wdl"].shape == (2,)

    out_nnue_only = tmp_path / "mock_v5_only.npz"
    st2 = generate_sf19_oracle(
        sf_bin=str(fake_sf),
        inputs=[jl, epd],
        out_tf_npz=None,
        out_nnue_npz=out_nnue_only,
        workers=1,
        nodes=1000,
        multipv=1,
        max_positions=2,
    )
    assert st2["nnue_records"] == 2.0
    assert out_nnue_only.is_file()
    with np.load(out_nnue_only) as z2:
        expected_sig = 1.0 / (1.0 + np.exp(-z2["cp"] / 400.0))
        assert np.allclose(z2["wdl"], expected_sig, atol=1e-4)

    from train.train_nnue import main as nnue_main
    ckpt1 = tmp_path / "nnue1.pt"
    out1 = tmp_path / "nnue1.fnnue"
    assert nnue_main([
        str(out_nnue_only), "--arch", "v5", "--l1-size", "64", "--epochs", "1",
        "--batch-size", "2", "--save-ckpt", str(ckpt1), "--out", str(out1), "--device", "cpu",
    ]) == 0
    ckpt2 = tmp_path / "nnue2.pt"
    out2 = tmp_path / "nnue2.fnnue"
    assert nnue_main([
        str(out_nnue_only), "--arch", "v5", "--l1-size", "64", "--init-ckpt", str(ckpt1),
        "--epochs", "1", "--batch-size", "2", "--save-ckpt", str(ckpt2), "--out", str(out2), "--device", "cpu",
    ]) == 0
    assert out2.is_file()


"""Unit tests for Lc0 V6 training chunk decoding and packed Threat-NNUE training."""

from __future__ import annotations

import gzip
import struct
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train.co_train import uci_to_policy_index
from train.data_ingest import (
    V6_RECORD_BYTES,
    V6_VERSION,
    _LC0_TO_FINN_PERM,
    build_lc0_move_list,
    convert_lc0_v6_sources_to_npz,
    decode_v6_chunk_bytes,
)
from train.models.looped_smolgen import POLICY_SIZE
from train.train_nnue import NnueTrainConfig, extract_fen_features, train_nnue_packed_npz


def _reverse_bits_in_bytes(mask: int) -> int:
    out = 0
    for byte_idx in range(8):
        b = (mask >> (byte_idx * 8)) & 0xFF
        rev = int(f"{b:08b}"[::-1], 2)
        out |= rev << (byte_idx * 8)
    return out


def _make_v6_record(
    *,
    lc0_move_idx: int,
    pawn_sq: int,
    inv_info: int = 0,
    input_fmt: int = 1,
    best_q: float = 0.6,
    best_d: float = 0.2,
    res_q: float = 1.0,
    res_d: float = 0.0,
    plies_left: float = 24.0,
) -> bytes:
    buf = bytearray(V6_RECORD_BYTES)
    struct.pack_into("<II", buf, 0, V6_VERSION, input_fmt)

    probs = np.full(POLICY_SIZE, -1.0, dtype="<f4")
    probs[lc0_move_idx] = 1.0
    buf[8 : 8 + POLICY_SIZE * 4] = probs.tobytes()

    # Plane 0 = our pawns, with ReverseBitsInBytes as Lc0 trainingdata.cc stores it.
    plane0 = _reverse_bits_in_bytes(1 << pawn_sq)
    struct.pack_into("<Q", buf, 8 + POLICY_SIZE * 4, plane0)

    # Meta starts at 8272: 8 bytes + 15 floats + IHHff.
    meta_off = 8 + POLICY_SIZE * 4 + 104 * 8
    struct.pack_into(
        "<8B15fIHHff",
        buf,
        meta_off,
        1,  # castling_us_ooo
        1,  # castling_us_oo
        0,  # castling_them_ooo
        0,  # castling_them_oo
        0,  # stm_or_ep
        12,  # rule50
        inv_info,
        0,
        best_q,  # root_q
        best_q,  # best_q
        best_d,  # root_d
        best_d,  # best_d
        plies_left,  # root_m
        plies_left,  # best_m
        plies_left,  # plies_left
        res_q,  # result_q
        res_d,  # result_d
        best_q,  # played_q
        best_d,  # played_d
        plies_left,  # played_m
        0.0,  # orig_q
        0.0,  # orig_d
        0.0,  # orig_m
        800,  # visits
        lc0_move_idx,
        lc0_move_idx,
        0.05,
        0.1,
    )
    return bytes(buf)


def test_lc0_to_finn_policy_bijection_and_promotions() -> None:
    lc0_moves = build_lc0_move_list()
    assert len(lc0_moves) == POLICY_SIZE
    assert len(set(_LC0_TO_FINN_PERM[0].tolist())) == POLICY_SIZE
    assert len(set(_LC0_TO_FINN_PERM[1].tolist())) == POLICY_SIZE

    # Regular move e2e4 maps to exact Finn index for e2e4.
    lc0_e2e4 = lc0_moves.index("e2e4")
    assert _LC0_TO_FINN_PERM[0, lc0_e2e4] == uci_to_policy_index("e2e4", black_to_move=False)

    # Under horizontal flip (inv_bits=1), d2d4 (mirrored e2e4) un-flips back to e2e4.
    lc0_d2d4 = lc0_moves.index("d2d4")
    assert _LC0_TO_FINN_PERM[1, lc0_d2d4] == uci_to_policy_index("e2e4", black_to_move=False)

    # Lc0 queen promotion 'a7a8q' maps to Finn's base slot 'a7a8', and Lc0 'a7a8' maps to Finn 'a7a8n'.
    lc0_a7a8q = lc0_moves.index("a7a8q")
    lc0_a7a8 = lc0_moves.index("a7a8")
    assert _LC0_TO_FINN_PERM[0, lc0_a7a8q] == uci_to_policy_index("a7a8", black_to_move=False)
    assert _LC0_TO_FINN_PERM[0, lc0_a7a8] == uci_to_policy_index("a7a8n", black_to_move=False)


def test_decode_v6_chunk_planes_and_horizontal_unflip(tmp_path: Path) -> None:
    lc0_moves = build_lc0_move_list()
    # Record 1: canonical (inv=0), White pawn on e2 (sq=12), move e2e4.
    rec1 = _make_v6_record(lc0_move_idx=lc0_moves.index("e2e4"), pawn_sq=12, inv_info=0)
    # Record 2: horizontally flipped (inv=1), pawn stored on d2 (sq=11), move d2d4 -> un-flips to e2/e2e4.
    rec2 = _make_v6_record(lc0_move_idx=lc0_moves.index("d2d4"), pawn_sq=11, inv_info=1, input_fmt=5)

    gz_path = tmp_path / "chunk_0001.gz"
    gz_path.write_bytes(gzip.compress(rec1 + rec2))

    summary = convert_lc0_v6_sources_to_npz(
        [gz_path], tmp_path / "shards", max_positions=10, shard_size=10, stride=1
    )
    assert summary["positions"] == 2
    assert summary["shards"] == 1

    with np.load(tmp_path / "shards" / "lc0_v6_shard_0000.npz") as shard:
        planes = shard["planes"]
        pol = shard["policy"]
        wdl = shard["wdl"]
        mlh = shard["mlh"]
        assert planes.shape == (2, 112, 64)
        # Both records must have pawn on e2 (sq=12) after ReverseBitsInBytes + horizontal un-flip.
        assert planes[0, 0, 12] == 1 and int(planes[0, 0].sum()) == 1
        assert planes[1, 0, 12] == 1 and int(planes[1, 0].sum()) == 1
        assert int(planes[0, 104, 0]) == 1 and int(planes[0, 105, 0]) == 1
        assert int(planes[0, 109, 0]) == 12 and int(planes[0, 111, 0]) == 1
        finn_e2e4 = uci_to_policy_index("e2e4", black_to_move=False)
        assert int(np.argmax(pol[0])) == finn_e2e4
        assert int(np.argmax(pol[1])) == finn_e2e4
        assert np.allclose(wdl.sum(axis=-1), 1.0, atol=1e-5)
        assert np.allclose(mlh, 24.0)


def test_packed_npz_nnue_training_reduces_loss(tmp_path: Path) -> None:
    fens_cps = [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 20.0),
        ("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1", 900.0),
        ("4k3/4q3/8/8/8/8/8/4K3 w - - 0 1", -900.0),
        ("4k3/4q3/8/8/8/8/8/4K3 b - - 0 1", 900.0),
    ]
    w_idx, w_off, b_idx, b_off, stms, cps = [], [0], [], [0], [], []
    for fen, cp in fens_cps:
        wf, bf, stm = extract_fen_features(fen)
        w_idx.extend(wf)
        w_off.append(len(w_idx))
        b_idx.extend(bf)
        b_off.append(len(b_idx))
        stms.append(stm)
        cps.append(cp)

    npz_path = tmp_path / "nnue_pack.npz"
    np.savez(
        npz_path,
        w_indices=np.asarray(w_idx, dtype=np.int16),
        w_offsets=np.asarray(w_off, dtype=np.int32),
        b_indices=np.asarray(b_idx, dtype=np.int16),
        b_offsets=np.asarray(b_off, dtype=np.int32),
        stm=np.asarray(stms, dtype=np.uint8),
        cp=np.asarray(cps, dtype=np.float32),
    )

    cfg = NnueTrainConfig(batch_size=4, lr=1e-2, seed=7, device="cpu")
    _, losses = train_nnue_packed_npz([npz_path], cfg, epochs=12)
    assert losses[-1] < losses[0], f"expected loss drop, got {losses[0]} -> {losses[-1]}"


def test_quiet_position_filter_rejects_captures_checks_and_promotions() -> None:
    from train.data_ingest import _is_quiet_position

    # Startpos quiet opening move e2e4 -> quiet.
    assert _is_quiet_position(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4"
    )
    # Direct capture Qxe5 -> non-quiet.
    assert not _is_quiet_position(
        "rnb1kbnr/pp2pppp/8/2p1q3/8/2N5/PPPPQPPP/R1B1KBNR w KQkq - 0 5", "e2e5"
    )
    # Side to move in check (Black rook checks White king on e1) -> non-quiet.
    assert not _is_quiet_position("4k3/8/8/8/8/8/8/4K2r w - - 0 1", "e1d2")
    # En passant capture (diagonal pawn move onto empty square) -> non-quiet.
    assert not _is_quiet_position(
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", "e5f6"
    )
    # Promotion move -> non-quiet.
    assert not _is_quiet_position("7k/P7/8/8/8/8/8/7K w - - 0 1", "a7a8q")


def test_streaming_shard_window_rotation(tmp_path: Path) -> None:
    from train.models.looped_smolgen import LoopedSmolgenConfig
    from train.train_transformer import train_stage1

    rng = np.random.default_rng(7)
    for name in ("lichess_0000.npz", "lichess_0001.npz", "phase4_disagree.npz"):
        n = 4
        planes = rng.integers(0, 2, size=(n, 112, 64), dtype=np.uint8)
        wdl = np.tile(np.array([[0.5, 0.3, 0.2]], dtype=np.float32), (n, 1))
        pol = (
            np.eye(1858, dtype=np.float32)[:n]
            if name.startswith("phase4_")
            else np.arange(n, dtype=np.int64)
        )
        mlh = np.full((n,), 25.0, dtype=np.float32)
        np.savez(tmp_path / name, planes=planes, wdl=wdl, policy=pol, mlh=mlh)

    stats = train_stage1(
        LoopedSmolgenConfig.micro(),
        data_path=tmp_path,
        steps=4,
        batch_size=4,
        max_ram_shards=1,
        seed=3,
    )
    assert stats["steps"] == 4.0
    assert np.isfinite(stats["final_loss"])


def test_bitpacked_and_mixed_shard_roundtrip(tmp_path: Path) -> None:
    import torch
    from train.data_ingest import pack_planes_bitpacked
    from train.train_transformer import NpzShardDataset

    rng = np.random.default_rng(11)
    p1 = rng.integers(0, 2, size=(6, 112, 64), dtype=np.uint8)
    p1[:, 109, :] = 42  # non-binary rule50 plane must survive losslessly in planes_tail
    p2 = rng.integers(0, 2, size=(4, 112, 64), dtype=np.uint8)
    p2[:, 109, :] = 77

    bits, tail = pack_planes_bitpacked(p1)
    assert bits.shape == (6, 108, 8)
    assert tail.shape == (6, 4, 64)

    wdl1 = np.tile(np.array([[0.6, 0.3, 0.1]], dtype=np.float32), (6, 1))
    wdl2 = np.tile(np.array([[0.2, 0.5, 0.3]], dtype=np.float32), (4, 1))
    np.savez(
        tmp_path / "a_bitpacked.npz",
        planes_bits=bits,
        planes_tail=tail,
        wdl=wdl1,
        policy=np.arange(6, dtype=np.int64),
        mlh=np.full((6,), 30.0, dtype=np.float32),
    )
    np.savez(
        tmp_path / "b_dense.npz",
        planes=p2,
        wdl=wdl2,
        policy=np.arange(4, dtype=np.int64),
        mlh=np.full((4,), 20.0, dtype=np.float32),
    )

    ds = NpzShardDataset(tmp_path)
    assert len(ds) == 10
    assert ds.planes_bits is not None and ds.planes_bits.shape == (10, 108, 8)
    expected = np.concatenate([p1, p2], axis=0)
    assert np.array_equal(ds.planes.numpy(), expected)
    idx = torch.tensor([0, 5, 6, 9], dtype=torch.long)
    fetched = ds.fetch_planes(idx, "cpu").numpy()
    assert np.array_equal(fetched, expected[[0, 5, 6, 9]].astype(np.float32))




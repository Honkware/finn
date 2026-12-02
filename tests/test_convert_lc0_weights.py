"""Round-trip, quantization error bound, protobuf decode, and Rust loader parity tests."""

from __future__ import annotations

import gzip
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import convert_lc0_weights as conv


def _write_npy_f32(shape: tuple[int, ...], values: list[float]) -> bytes:
    header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape!r}, }}".encode("latin1")
    pad = (16 - ((10 + len(header) + 1) % 16)) % 16
    header_padded = header + (b" " * pad) + b"\n"
    return (
        b"\x93NUMPY\x01\x00"
        + struct.pack("<H", len(header_padded))
        + header_padded
        + struct.pack(f"<{len(values)}f", *values)
    )


def _encode_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        chunk = n & 0x7F
        n >>= 7
        if n:
            out.append(chunk | 0x80)
        else:
            out.append(chunk)
            return bytes(out)


def _pb_bytes(field_num: int, payload: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(payload)) + payload


def _pb_f32(field_num: int, val: float) -> bytes:
    return _encode_varint((field_num << 3) | 5) + struct.pack("<f", val)


def _encode_lc0_layer(values: list[float]) -> bytes:
    lo = min(values)
    hi = max(values)
    span = hi - lo if hi > lo else 1.0
    q = [max(0, min(65535, int(round((v - lo) / span * 65535.0)))) for v in values]
    raw = struct.pack(f"<{len(q)}H", *q)
    return _pb_f32(1, lo) + _pb_f32(2, hi) + _pb_bytes(3, raw)


def _build_synthetic_bt4_npz(path: Path) -> dict[str, tuple[tuple[int, ...], list[float]]]:
    rng = random.Random(42)
    d_model = 64
    d_ff = 128
    smol_hidden = 32
    smol_gen = 16
    tensors: dict[str, tuple[tuple[int, ...], list[float]]] = {
        "input.embed.w": ((d_model, 112), [rng.uniform(-0.8, 0.8) for _ in range(d_model * 112)]),
        "input.embed.b": ((d_model,), [rng.uniform(-0.1, 0.1) for _ in range(d_model)]),
        "smolgen.weight_gen": (
            (smol_gen, 64 * 64),
            [rng.uniform(-0.4, 0.4) for _ in range(smol_gen * 64 * 64)],
        ),
        "encoder.0.mha.qkv": (
            (3 * d_model, d_model),
            [rng.uniform(-1.5, 1.5) for _ in range(3 * d_model * d_model)],
        ),
        "encoder.1.mha.qkv": (
            (3 * d_model, d_model),
            # Include one all-zero output channel to verify zero-scale guard.
            [0.0] * d_model + [rng.uniform(-2.0, 2.0) for _ in range((3 * d_model - 1) * d_model)],
        ),
        "encoder.1.smolgen.compress": (
            (32, d_model),
            [rng.uniform(-0.5, 0.5) for _ in range(32 * d_model)],
        ),
        "encoder.1.ffn.dense1_w": (
            (d_ff, d_model),
            [rng.uniform(-1.0, 1.0) for _ in range(d_ff * d_model)],
        ),
        "encoder.2.mha.out_w": (
            (d_model, d_model),
            [rng.uniform(-0.9, 0.9) for _ in range(d_model * d_model)],
        ),
        "value.head.w": ((5, d_model), [rng.uniform(-0.5, 0.5) for _ in range(5 * d_model)]),
        "policy.from.w": ((32, d_model), [rng.uniform(-0.5, 0.5) for _ in range(32 * d_model)]),
    }
    spec = {
        "d_model": d_model,
        "n_heads": 4,
        "d_ff": d_ff,
        "n_prelude": 1,
        "n_loop_layers": 1,
        "n_coda": 1,
        "smolgen_hidden": smol_hidden,
        "smolgen_gen_sz": smol_gen,
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("spec.json", json.dumps(spec))
        for name, (shape, vals) in tensors.items():
            zf.writestr(f"{name}.npy", _write_npy_f32(shape, vals))
    return tensors


def _parse_finn_header_and_dir(blob: bytes) -> tuple[tuple[int, ...], list[dict[str, object]]]:
    assert blob[:8] == conv.FINN_MAGIC
    hdr = struct.unpack("<14I", blob[8:64])
    tensor_count = hdr[13]
    dir_end = 64 + tensor_count * 64
    entries: list[dict[str, object]] = []
    for i in range(tensor_count):
        base = 64 + i * 64
        fields = struct.unpack("<Q6I2Q4I", blob[base : base + 64])
        name_hash, dtype, ndim = fields[0], fields[1], fields[2]
        shape = tuple(fields[3 : 3 + ndim])
        byte_offset, byte_len, crc, name_off, name_len = (
            fields[7],
            fields[8],
            fields[9],
            fields[10],
            fields[11],
        )
        name = blob[dir_end + name_off : dir_end + name_off + name_len].decode("utf-8")
        entries.append(
            {
                "name": name,
                "name_hash": name_hash,
                "dtype": dtype,
                "shape": shape,
                "byte_offset": byte_offset,
                "byte_len": byte_len,
                "crc32": crc,
                "payload": blob[byte_offset : byte_offset + byte_len],
            }
        )
    return hdr, entries


class TestConvertLc0Weights(unittest.TestCase):
    def test_bt4_npz_int8_roundtrip_alignment_crc_and_error_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            npz_path = tmp / "bt4_synth.npz"
            out_path = tmp / "bt4_synth.finn"
            ref_tensors = _build_synthetic_bt4_npz(npz_path)

            spec, records = conv.convert_bundle(npz_path, out_path, quant="int8", k_tier1=2, k_tier2=4)
            self.assertEqual(spec.d_model, 64)
            self.assertEqual(spec.n_heads, 4)
            self.assertEqual(spec.quant_mode, conv.QUANT_MODES["int8"])

            blob = out_path.read_bytes()
            hdr, entries = _parse_finn_header_and_dir(blob)
            self.assertEqual(hdr[0], conv.FINN_FORMAT_VERSION)
            self.assertEqual(len(entries), len(records))

            by_name = {str(e["name"]): e for e in entries}
            # Verify remapping of encoder.0 -> prelude.0, encoder.1 -> loop.0, encoder.2 -> coda.0.
            self.assertIn("prelude.0.mha.qkv", by_name)
            self.assertIn("loop.0.mha.qkv", by_name)
            self.assertIn("loop.0.smolgen.compress", by_name)
            self.assertIn("coda.0.mha.out_w", by_name)

            for e in entries:
                offset = int(e["byte_offset"])
                payload = bytes(e["payload"])
                self.assertEqual(offset % 64, 0, f"{e['name']} not 64-byte aligned")
                self.assertEqual(zlib.crc32(payload) & 0xFFFFFFFF, int(e["crc32"]))
                self.assertEqual(conv.fnv1a_64(str(e["name"]).encode("utf-8")), int(e["name_hash"]))

            # Oracle check: symmetric per-channel INT8 dequantization error bound vs FP32 reference.
            q_entry = by_name["loop.0.mha.qkv"]
            s_entry = by_name["loop.0.mha.qkv.scale"]
            shape, ref_vals = ref_tensors["encoder.1.mha.qkv"]
            out_ch, inner = shape
            q_bytes = bytes(q_entry["payload"])
            q_signed = struct.unpack(f"<{len(q_bytes)}b", q_bytes)
            scales = struct.unpack(f"<{out_ch}f", bytes(s_entry["payload"]))

            dot = 0.0
            norm_ref = 0.0
            norm_deq = 0.0
            for c in range(out_ch):
                scale = scales[c]
                max_ch_err = 0.0
                for j in range(inner):
                    ref = ref_vals[c * inner + j]
                    deq = q_signed[c * inner + j] * scale
                    max_ch_err = max(max_ch_err, abs(ref - deq))
                    dot += ref * deq
                    norm_ref += ref * ref
                    norm_deq += deq * deq
                # Rounding error of symmetric INT8 is bounded by 0.5 * scale.
                self.assertLessEqual(max_ch_err, 0.5 * scale + 1e-6)

            cosine = dot / (math.sqrt(norm_ref) * math.sqrt(norm_deq))
            self.assertGreater(cosine, 0.9995)

            # Verify Rust's load_finn_weights parses this exact Python-generated .finn file.
            proc = subprocess.run(
                [
                    "cargo",
                    "run",
                    "--quiet",
                    "-p",
                    "finn-gpu",
                    "--release",
                    "--example",
                    "verify_weights",
                    "--",
                    str(out_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Rust loader failed: {proc.stderr}")
            self.assertIn("ok d_model=64 n_heads=4 d_ff=128 k_tier1=2 k_tier2=4 quant=Int8", proc.stdout)

    def test_lc0_pb_gz_protobuf_decode_and_fp16_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pb_gz = tmp / "mini_bt4.pb.gz"
            out_finn = tmp / "mini_bt4.finn"

            rng = random.Random(7)
            d_model = 32
            q_layer = _encode_lc0_layer([rng.uniform(-1.0, 1.0) for _ in range(d_model * d_model)])
            k_layer = _encode_lc0_layer([rng.uniform(-1.0, 1.0) for _ in range(d_model * d_model)])
            smol_comp = _encode_lc0_layer([rng.uniform(-0.5, 0.5) for _ in range(32 * d_model)])
            smol_msg = _pb_bytes(1, smol_comp)
            mha_msg = _pb_bytes(1, q_layer) + _pb_bytes(3, k_layer) + _pb_bytes(9, smol_msg)
            ffn_w1 = _encode_lc0_layer([rng.uniform(-0.7, 0.7) for _ in range(64 * d_model)])
            ffn_msg = _pb_bytes(1, ffn_w1)
            enc_msg = _pb_bytes(1, mha_msg) + _pb_bytes(2, ffn_msg)

            emb_b = _encode_lc0_layer([rng.uniform(-0.1, 0.1) for _ in range(d_model)])
            smol_gen = _encode_lc0_layer([rng.uniform(-0.3, 0.3) for _ in range(4 * 4096)])
            weights_msg = _pb_bytes(101, emb_b) + _pb_bytes(105, enc_msg) + _pb_bytes(112, smol_gen)
            net_msg = _pb_bytes(3, weights_msg)
            pb_gz.write_bytes(gzip.compress(net_msg))

            spec, records = conv.convert_bundle(pb_gz, out_finn, quant="fp16", k_tier1=1, k_tier2=3)
            self.assertEqual(spec.d_model, d_model)
            self.assertEqual(spec.d_ff, 64)
            self.assertEqual(spec.smolgen_gen_sz, 4)
            self.assertEqual(spec.quant_mode, conv.QUANT_MODES["fp16"])
            names = {r.name for r in records}
            self.assertIn("smolgen.weight_gen", names)
            self.assertIn("prelude.0.smolgen.compress", names)
            self.assertIn("prelude.0.mha.q_w", names)

    def test_lc0_linear16_float16_bfloat16_layer_decoding(self) -> None:
        # LINEAR16 min/max quantization error is bounded by (max - min) / (2 * 65535).
        vals = [-2.5, -0.75, 0.0, 0.125, 1.333, 3.75]
        layer_lin16 = _encode_lc0_layer(vals) + _encode_varint((4 << 3) | 0) + _encode_varint(1)
        dec_lin16 = conv.decode_lc0_layer(layer_lin16)
        self.assertEqual(len(dec_lin16), len(vals))
        bound = (max(vals) - min(vals)) / (2.0 * 65535.0) + 1e-6
        for expected, actual in zip(vals, dec_lin16):
            self.assertLessEqual(abs(expected - actual), bound)

        # Constant layer (min == max) decodes cleanly without division by zero.
        const_layer = _encode_lc0_layer([1.25, 1.25, 1.25, 1.25])
        self.assertEqual(conv.decode_lc0_layer(const_layer), [1.25, 1.25, 1.25, 1.25])

        # FLOAT16 encoding (enum = 2).
        raw_f16 = struct.pack("<4e", -1.5, 0.0, 0.5, 4.25)
        layer_f16 = _pb_bytes(3, raw_f16) + _encode_varint((4 << 3) | 0) + _encode_varint(2)
        self.assertEqual(conv.decode_lc0_layer(layer_f16), [-1.5, 0.0, 0.5, 4.25])

        # BFLOAT16 encoding (enum = 3).
        bf16_u16 = [struct.unpack("<I", struct.pack("<f", x))[0] >> 16 for x in (-2.0, 1.0, 3.5)]
        raw_bf16 = struct.pack("<3H", *bf16_u16)
        layer_bf16 = _pb_bytes(3, raw_bf16) + _encode_varint((4 << 3) | 0) + _encode_varint(3)
        self.assertEqual(conv.decode_lc0_layer(layer_bf16), [-2.0, 1.0, 3.5])

    def test_lc0_official_bt4_net_proto_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pb_gz = tmp / "real_bt4_mini.pb.gz"
            out_finn = tmp / "real_bt4_mini.finn"

            rng = random.Random(19)
            d_model = 32
            n_heads = 4
            d_ff = 64
            sh = 8
            sg = 4

            def make_enc(seed_bias: float) -> bytes:
                q_w = _encode_lc0_layer([seed_bias + rng.uniform(-0.5, 0.5) for _ in range(d_model * d_model)])
                k_w = _encode_lc0_layer([rng.uniform(-0.5, 0.5) for _ in range(d_model * d_model)])
                v_w = _encode_lc0_layer([rng.uniform(-0.5, 0.5) for _ in range(d_model * d_model)])
                out_w = _encode_lc0_layer([rng.uniform(-0.5, 0.5) for _ in range(d_model * d_model)])
                comp = _encode_lc0_layer([rng.uniform(-0.2, 0.2) for _ in range(d_model * 32)])
                d1 = _encode_lc0_layer([rng.uniform(-0.2, 0.2) for _ in range(sh * 64 * 32)])
                d2 = _encode_lc0_layer([rng.uniform(-0.2, 0.2) for _ in range(n_heads * sg * sh)])
                smol = _pb_bytes(1, comp) + _pb_bytes(2, d1) + _pb_bytes(6, d2)
                mha = (
                    _pb_bytes(1, q_w)
                    + _pb_bytes(3, k_w)
                    + _pb_bytes(5, v_w)
                    + _pb_bytes(7, out_w)
                    + _pb_bytes(9, smol)
                )
                ln1 = _encode_lc0_layer([1.0] * d_model)
                ln2 = _encode_lc0_layer([1.0] * d_model)
                ffn1 = _encode_lc0_layer([rng.uniform(-0.4, 0.4) for _ in range(d_ff * d_model)])
                ffn2 = _encode_lc0_layer([rng.uniform(-0.4, 0.4) for _ in range(d_model * d_ff)])
                ffn = _pb_bytes(1, ffn1) + _pb_bytes(3, ffn2)
                return _pb_bytes(1, mha) + _pb_bytes(2, ln1) + _pb_bytes(4, ffn) + _pb_bytes(5, ln2)

            ip_emb_w = _encode_lc0_layer([rng.uniform(-0.3, 0.3) for _ in range(112 * d_model)])
            ip_emb_b = _encode_lc0_layer([0.0] * d_model)
            smol_gen = _encode_lc0_layer([rng.uniform(-0.2, 0.2) for _ in range(sg * 4096)])
            val_w = _encode_lc0_layer([rng.uniform(-0.2, 0.2) for _ in range(5 * d_model)])
            pol_from = _encode_lc0_layer([rng.uniform(-0.2, 0.2) for _ in range(32 * d_model)])
            pol_to = _encode_lc0_layer([rng.uniform(-0.2, 0.2) for _ in range(32 * d_model)])

            val_heads = _pb_bytes(1, _pb_bytes(1, val_w))
            pol_heads = _pb_bytes(3, _pb_bytes(3, pol_from) + _pb_bytes(5, pol_to))

            weights_msg = (
                _pb_bytes(25, ip_emb_w)
                + _pb_bytes(26, ip_emb_b)
                + _pb_bytes(27, make_enc(0.1))
                + _pb_bytes(27, make_enc(-0.1))
                + _encode_varint((28 << 3) | 0)
                + _encode_varint(n_heads)
                + _pb_bytes(35, smol_gen)
                + _pb_bytes(44, val_heads)
                + _pb_bytes(45, pol_heads)
            )
            fmt_msg = _encode_varint((1 << 3) | 0) + _encode_varint(1)
            net_msg = _pb_bytes(4, fmt_msg) + _pb_bytes(10, weights_msg)
            pb_gz.write_bytes(gzip.compress(net_msg))

            spec, records = conv.convert_bundle(pb_gz, out_finn, quant="fp16", k_tier1=1, k_tier2=1)
            self.assertEqual(spec.d_model, d_model)
            self.assertEqual(spec.n_heads, n_heads)
            self.assertEqual(spec.d_ff, d_ff)
            self.assertEqual(spec.n_prelude, 0)
            self.assertEqual(spec.n_loop_layers, 2)
            self.assertEqual(spec.n_coda, 0)
            self.assertEqual(spec.smolgen_hidden, sh)
            self.assertEqual(spec.smolgen_gen_sz, sg)

            names = {r.name for r in records}
            for expected in (
                "input_embed",
                "smol_weight_gen",
                "value_head_w",
                "policy_from_w",
                "policy_to_w",
                "loop.0.qkv_w",
                "loop.0.out_w",
                "loop.0.smol_compress",
                "loop.0.smol_fc1",
                "loop.0.smol_fc2",
                "loop.0.ffn_gate",
                "loop.0.ffn_up",
                "loop.0.ffn_down",
                "loop.1.qkv_w",
                "loop.1.ffn_down",
            ):
                self.assertIn(expected, names)


if __name__ == "__main__":
    unittest.main()

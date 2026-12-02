#!/usr/bin/env python3
"""Convert Lc0 BT4/BT6 protobuf (.pb.gz) or .npz/.json bundles to .finn weights."""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import math
import struct
import sys
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

FINN_MAGIC = b"FINNWT01"
FINN_FORMAT_VERSION = 1
FINN_HEADER_SIZE = 64
FINN_ENTRY_SIZE = 64
FINN_TENSOR_ALIGN = 64

QUANT_MODES: dict[str, int] = {"fp16": 0, "int8": 1, "fp8": 2}
DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_I8 = 2
DTYPE_FP8_E4M3 = 3

DTYPE_SIZES: dict[int, int] = {
    DTYPE_F32: 4,
    DTYPE_F16: 2,
    DTYPE_I8: 1,
    DTYPE_FP8_E4M3: 1,
}


@dataclass(slots=True, frozen=True)
class FinnModelSpec:
    d_model: int = 768
    n_heads: int = 24
    d_ff: int = 1536
    n_prelude: int = 2
    n_loop_layers: int = 4
    k_tier1: int = 2
    k_tier2: int = 4
    n_coda: int = 2
    smolgen_hidden: int = 256
    smolgen_gen_sz: int = 256
    quant_mode: int = 1
    flags: int = 0


@dataclass(slots=True, frozen=True)
class TensorRecord:
    name: str
    dtype: int
    shape: tuple[int, ...]
    payload: bytes


def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def pack_fp16(values: Sequence[float]) -> bytes:
    clamped = [max(-65504.0, min(65504.0, float(v))) for v in values]
    return struct.pack(f"<{len(clamped)}e", *clamped)


def quantize_int8_per_channel(
    values: Sequence[float], shape: tuple[int, ...]
) -> tuple[bytes, bytes, tuple[int, ...]]:
    """Symmetric per-channel INT8 quantization along axis 0."""
    out_ch = shape[0]
    inner = math.prod(shape[1:]) if len(shape) > 1 else 1
    if len(values) != out_ch * inner:
        raise ValueError(f"value count {len(values)} does not match shape {shape}")

    q_vals = bytearray(len(values))
    scales: list[float] = []
    for c in range(out_ch):
        base = c * inner
        row = values[base : base + inner]
        max_abs = max((abs(v) for v in row), default=0.0)
        scale = max_abs / 127.0 if max_abs > 0.0 else 1e-8
        inv_scale = 1.0 / scale
        scales.append(scale)
        for j, v in enumerate(row):
            q = int(round(v * inv_scale))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            q_vals[base + j] = q & 0xFF

    scale_bytes = struct.pack(f"<{out_ch}f", *scales)
    return bytes(q_vals), scale_bytes, (out_ch,)


def quantize_fp8_e4m3(values: Sequence[float]) -> tuple[bytes, bytes]:
    """Per-tensor scaled FP8 E4M3FN encoding (bias 7, max 448.0)."""
    max_abs = max((abs(v) for v in values), default=0.0)
    scale = max_abs / 448.0 if max_abs > 0.0 else 1e-8
    inv_scale = 1.0 / scale
    out = bytearray(len(values))

    for i, raw in enumerate(values):
        x = raw * inv_scale
        sign = 0x80 if x < 0.0 else 0
        ax = abs(x)
        if ax < 2.0**-9:
            out[i] = sign
            continue
        if ax >= 448.0:
            out[i] = sign | 0x7E
            continue
        mant, exp = math.frexp(ax)
        # frexp returns ax = mant * 2^exp with mant in [0.5, 1.0); normalize to [1, 2).
        norm_exp = exp - 1
        frac = mant * 2.0 - 1.0
        biased = norm_exp + 7
        if biased <= 0:
            sub = int(round(ax / (2.0**-9)))
            out[i] = sign | max(0, min(7, sub))
        else:
            q_frac = int(round(frac * 8.0))
            if q_frac == 8:
                q_frac = 0
                biased += 1
            if biased >= 15 and q_frac >= 7:
                out[i] = sign | 0x7E
            else:
                out[i] = sign | ((biased & 0x0F) << 3) | (q_frac & 0x07)

    return bytes(out), struct.pack("<f", scale)


def encode_finn_bytes(spec: FinnModelSpec, tensors: Sequence[TensorRecord]) -> bytes:
    string_table = bytearray()
    name_spans: list[tuple[int, int]] = []

    for t in tensors:
        if len(t.shape) > 4:
            raise ValueError(f"tensor {t.name!r} has {len(t.shape)} dims (max 4)")
        expected_bytes = math.prod(t.shape) * DTYPE_SIZES[t.dtype]
        if len(t.payload) != expected_bytes:
            raise ValueError(
                f"tensor {t.name!r} payload is {len(t.payload)} bytes, expected {expected_bytes}"
            )
        raw_name = t.name.encode("utf-8")
        name_spans.append((len(string_table), len(raw_name)))
        string_table.extend(raw_name)

    meta_end = FINN_HEADER_SIZE + len(tensors) * FINN_ENTRY_SIZE + len(string_table)
    cursor = (meta_end + FINN_TENSOR_ALIGN - 1) & ~(FINN_TENSOR_ALIGN - 1)

    offsets: list[int] = []
    for t in tensors:
        offsets.append(cursor)
        cursor = (cursor + len(t.payload) + FINN_TENSOR_ALIGN - 1) & ~(FINN_TENSOR_ALIGN - 1)

    out = bytearray()
    out.extend(FINN_MAGIC)
    out.extend(
        struct.pack(
            "<14I",
            FINN_FORMAT_VERSION,
            spec.d_model,
            spec.n_heads,
            spec.d_ff,
            spec.n_prelude,
            spec.n_loop_layers,
            spec.k_tier1,
            spec.k_tier2,
            spec.n_coda,
            spec.smolgen_hidden,
            spec.smolgen_gen_sz,
            spec.quant_mode,
            spec.flags,
            len(tensors),
        )
    )
    assert len(out) == FINN_HEADER_SIZE

    for i, t in enumerate(tensors):
        shape4 = list(t.shape) + [0] * (4 - len(t.shape))
        name_off, name_len = name_spans[i]
        crc = zlib.crc32(t.payload) & 0xFFFFFFFF
        out.extend(
            struct.pack(
                "<Q6I2Q4I",
                fnv1a_64(t.name.encode("utf-8")),
                t.dtype,
                len(t.shape),
                shape4[0],
                shape4[1],
                shape4[2],
                shape4[3],
                offsets[i],
                len(t.payload),
                crc,
                name_off,
                name_len,
                0,
            )
        )

    out.extend(string_table)
    for i, t in enumerate(tensors):
        if len(out) < offsets[i]:
            out.extend(b"\x00" * (offsets[i] - len(out)))
        out.extend(t.payload)
    if len(out) < cursor:
        out.extend(b"\x00" * (cursor - len(out)))
    return bytes(out)


def _iter_pb_fields(buf: bytes) -> list[tuple[int, int, int | bytes]]:
    fields: list[tuple[int, int, int | bytes]] = []
    pos = 0
    end = len(buf)
    while pos < end:
        tag = 0
        shift = 0
        while True:
            b = buf[pos]
            pos += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        field_num = tag >> 3
        wire_type = tag & 7
        if wire_type == 0:
            val = 0
            shift = 0
            while True:
                b = buf[pos]
                pos += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            fields.append((field_num, wire_type, val))
        elif wire_type == 1:
            fields.append((field_num, wire_type, buf[pos : pos + 8]))
            pos += 8
        elif wire_type == 2:
            length = 0
            shift = 0
            while True:
                b = buf[pos]
                pos += 1
                length |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            fields.append((field_num, wire_type, buf[pos : pos + length]))
            pos += length
        elif wire_type == 5:
            fields.append((field_num, wire_type, buf[pos : pos + 4]))
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type} at offset {pos}")
    return fields


LC0_ENC_UNKNOWN = 0
LC0_ENC_LINEAR16 = 1
LC0_ENC_FLOAT16 = 2
LC0_ENC_BFLOAT16 = 3


def decode_lc0_layer(buf: bytes, default_encoding: int = LC0_ENC_LINEAR16) -> list[float]:
    """Decode a pblczero Weights.Layer message (LINEAR16, FLOAT16, or BFLOAT16)."""
    min_val = 0.0
    max_val = 0.0
    raw = b""
    encoding = LC0_ENC_UNKNOWN
    for fnum, wtype, val in _iter_pb_fields(buf):
        if fnum == 1 and wtype == 5 and isinstance(val, bytes):
            min_val = struct.unpack("<f", val)[0]
        elif fnum == 2 and wtype == 5 and isinstance(val, bytes):
            max_val = struct.unpack("<f", val)[0]
        elif fnum == 3 and wtype == 2 and isinstance(val, bytes):
            raw = val
        elif fnum == 4 and wtype == 0 and isinstance(val, int):
            encoding = val
    if not raw or len(raw) % 2 != 0:
        return []
    eff_enc = encoding if encoding != LC0_ENC_UNKNOWN else default_encoding
    count = len(raw) // 2
    if eff_enc == LC0_ENC_FLOAT16:
        return list(struct.unpack(f"<{count}e", raw))
    if eff_enc == LC0_ENC_BFLOAT16:
        u16s = struct.unpack(f"<{count}H", raw)
        return [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]
    q_vals = struct.unpack(f"<{count}H", raw)
    span = (max_val - min_val) / 65535.0
    return [min_val + q * span for q in q_vals]


def _extract_lc0_real_weights(
    weights_buf: bytes, default_encoding: int
) -> tuple[dict[str, tuple[tuple[int, ...], list[float]]], dict[str, int]]:
    """Extract official pblczero.Weights (Net field 10) into canonical FINNWT01 names."""
    tensors: dict[str, tuple[tuple[int, ...], list[float]]] = {}
    encoder_blobs: list[bytes] = []
    headcount = 0
    ip_emb_w: list[float] = []
    ip_emb_b: list[float] = []
    smolgen_w_vals: list[float] = []
    val_head_vals: list[float] = []
    pol_from_vals: list[float] = []
    pol_to_vals: list[float] = []

    for fnum, wtype, val in _iter_pb_fields(weights_buf):
        if fnum == 28 and wtype == 0 and isinstance(val, int):
            headcount = val
            continue
        if wtype != 2 or not isinstance(val, bytes):
            continue
        if fnum == 25:
            ip_emb_w = decode_lc0_layer(val, default_encoding)
        elif fnum == 26:
            ip_emb_b = decode_lc0_layer(val, default_encoding)
        elif fnum == 27:
            encoder_blobs.append(val)
        elif fnum == 35:
            smolgen_w_vals = decode_lc0_layer(val, default_encoding)
        elif fnum == 29 and not val_head_vals:
            val_head_vals = decode_lc0_layer(val, default_encoding)
        elif fnum == 17 and not pol_from_vals:
            pol_from_vals = decode_lc0_layer(val, default_encoding)
        elif fnum == 19 and not pol_to_vals:
            pol_to_vals = decode_lc0_layer(val, default_encoding)
        elif fnum == 44:
            # ValueHeads: field 1 = winner ValueHead (field 1 = ip_val_w).
            for vf, vw, vv in _iter_pb_fields(val):
                if vf == 1 and vw == 2 and isinstance(vv, bytes):
                    for hf, hw, hv in _iter_pb_fields(vv):
                        if hf == 1 and hw == 2 and isinstance(hv, bytes):
                            decoded = decode_lc0_layer(hv, default_encoding)
                            if decoded:
                                val_head_vals = decoded
        elif fnum == 45:
            # PolicyHeads: field 3 = vanilla PolicyHead (3=ip2_pol_w/from, 5=ip3_pol_w/to).
            for pf, pw, pv in _iter_pb_fields(val):
                if pf == 3 and pw == 2 and isinstance(pv, bytes):
                    for hf, hw, hv in _iter_pb_fields(pv):
                        if hw != 2 or not isinstance(hv, bytes):
                            continue
                        if hf == 3:
                            decoded = decode_lc0_layer(hv, default_encoding)
                            if decoded:
                                pol_from_vals = decoded
                        elif hf == 5:
                            decoded = decode_lc0_layer(hv, default_encoding)
                            if decoded:
                                pol_to_vals = decoded

    d_model = 256
    if ip_emb_b:
        d_model = len(ip_emb_b)
    elif ip_emb_w and len(ip_emb_w) % 112 == 0:
        d_model = len(ip_emb_w) // 112
    elif encoder_blobs:
        for fnum, wtype, sub in _iter_pb_fields(encoder_blobs[0]):
            if fnum == 2 and wtype == 2 and isinstance(sub, bytes):
                ln1 = decode_lc0_layer(sub, default_encoding)
                if ln1:
                    d_model = len(ln1)
                    break

    if ip_emb_w:
        if len(ip_emb_w) % d_model == 0:
            tensors["input_embed"] = ((len(ip_emb_w) // d_model, d_model), ip_emb_w)
        else:
            tensors["input_embed"] = ((len(ip_emb_w),), ip_emb_w)

    smolgen_gen_sz = 256
    if smolgen_w_vals:
        if len(smolgen_w_vals) % 4096 == 0:
            smolgen_gen_sz = len(smolgen_w_vals) // 4096
            tensors["smol_weight_gen"] = ((smolgen_gen_sz, 4096), smolgen_w_vals)
        else:
            tensors["smol_weight_gen"] = ((len(smolgen_w_vals),), smolgen_w_vals)

    if val_head_vals:
        v_shape = (
            (len(val_head_vals) // d_model, d_model)
            if len(val_head_vals) % d_model == 0
            else (len(val_head_vals),)
        )
        tensors["value_head_w"] = (v_shape, val_head_vals)
    if pol_from_vals:
        pf_shape = (
            (len(pol_from_vals) // d_model, d_model)
            if len(pol_from_vals) % d_model == 0
            else (len(pol_from_vals),)
        )
        tensors["policy_from_w"] = (pf_shape, pol_from_vals)
    if pol_to_vals:
        pt_shape = (
            (len(pol_to_vals) // d_model, d_model)
            if len(pol_to_vals) % d_model == 0
            else (len(pol_to_vals),)
        )
        tensors["policy_to_w"] = (pt_shape, pol_to_vals)

    d_ff = d_model * 2
    smolgen_hidden = 256
    for idx, enc_buf in enumerate(encoder_blobs):
        q_vals: list[float] = []
        k_vals: list[float] = []
        v_vals: list[float] = []
        for fnum, wtype, sub in _iter_pb_fields(enc_buf):
            if wtype != 2 or not isinstance(sub, bytes):
                continue
            if fnum == 1:
                for mf, mw, mv in _iter_pb_fields(sub):
                    if mw != 2 or not isinstance(mv, bytes):
                        continue
                    if mf == 1:
                        q_vals = decode_lc0_layer(mv, default_encoding)
                    elif mf == 3:
                        k_vals = decode_lc0_layer(mv, default_encoding)
                    elif mf == 5:
                        v_vals = decode_lc0_layer(mv, default_encoding)
                    elif mf == 7:
                        out_vals = decode_lc0_layer(mv, default_encoding)
                        if out_vals:
                            shape = (
                                (d_model, len(out_vals) // d_model)
                                if len(out_vals) % d_model == 0
                                else (len(out_vals),)
                            )
                            tensors[f"loop.{idx}.out_w"] = (shape, out_vals)
                    elif mf == 9:
                        for sf, sw, sv in _iter_pb_fields(mv):
                            if sw != 2 or not isinstance(sv, bytes):
                                continue
                            if sf == 1:
                                vals = decode_lc0_layer(sv, default_encoding)
                                if vals:
                                    shape = (
                                        (d_model, len(vals) // d_model)
                                        if len(vals) % d_model == 0
                                        else (len(vals),)
                                    )
                                    tensors[f"loop.{idx}.smol_compress"] = (shape, vals)
                            elif sf == 2:
                                vals = decode_lc0_layer(sv, default_encoding)
                                if vals:
                                    if len(vals) % (64 * 32) == 0:
                                        smolgen_hidden = len(vals) // (64 * 32)
                                        shape = (smolgen_hidden, 64 * 32)
                                    else:
                                        shape = (len(vals),)
                                    tensors[f"loop.{idx}.smol_fc1"] = (shape, vals)
                            elif sf == 6:
                                vals = decode_lc0_layer(sv, default_encoding)
                                if vals:
                                    shape = (
                                        (len(vals) // smolgen_hidden, smolgen_hidden)
                                        if smolgen_hidden > 0 and len(vals) % smolgen_hidden == 0
                                        else (len(vals),)
                                    )
                                    tensors[f"loop.{idx}.smol_fc2"] = (shape, vals)
            elif fnum == 2:
                vals = decode_lc0_layer(sub, default_encoding)
                if vals:
                    tensors[f"loop.{idx}.ln1_gamma"] = ((len(vals),), vals)
            elif fnum == 4:
                for ff, fw, fv in _iter_pb_fields(sub):
                    if fw != 2 or not isinstance(fv, bytes):
                        continue
                    if ff == 1:
                        vals = decode_lc0_layer(fv, default_encoding)
                        if vals:
                            if len(vals) % d_model == 0:
                                d_ff = len(vals) // d_model
                                shape = (d_ff, d_model)
                            else:
                                shape = (len(vals),)
                            tensors[f"loop.{idx}.ffn_gate"] = (shape, vals)
                            tensors[f"loop.{idx}.ffn_up"] = (shape, list(vals))
                    elif ff == 3:
                        vals = decode_lc0_layer(fv, default_encoding)
                        if vals:
                            shape = (
                                (d_model, len(vals) // d_model)
                                if len(vals) % d_model == 0
                                else (len(vals),)
                            )
                            tensors[f"loop.{idx}.ffn_down"] = (shape, vals)
            elif fnum == 5:
                vals = decode_lc0_layer(sub, default_encoding)
                if vals:
                    tensors[f"loop.{idx}.ln2_gamma"] = ((len(vals),), vals)

        if q_vals and k_vals and v_vals and len(q_vals) == len(k_vals) == len(v_vals):
            qkv_vals = q_vals + k_vals + v_vals
            shape = (
                (len(qkv_vals) // d_model, d_model)
                if len(qkv_vals) % d_model == 0
                else (len(qkv_vals),)
            )
            tensors[f"loop.{idx}.qkv_w"] = (shape, qkv_vals)
        else:
            for tag, vals in (("q_w", q_vals), ("k_w", k_vals), ("v_w", v_vals)):
                if vals:
                    shape = (
                        (d_model, len(vals) // d_model)
                        if len(vals) % d_model == 0
                        else (len(vals),)
                    )
                    tensors[f"loop.{idx}.mha.{tag}"] = (shape, vals)

    inferred = {
        "d_model": d_model,
        "n_heads": headcount if headcount > 0 else max(1, d_model // 32),
        "d_ff": d_ff,
        "n_prelude": 0,
        "n_loop_layers": len(encoder_blobs),
        "n_coda": 0,
        "smolgen_hidden": smolgen_hidden,
        "smolgen_gen_sz": smolgen_gen_sz,
        "n_encoders": len(encoder_blobs),
    }
    return tensors, inferred


def load_lc0_protobuf(path: Path) -> tuple[dict[str, tuple[tuple[int, ...], list[float]]], dict[str, int]]:
    data = path.read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)

    default_encoding = LC0_ENC_LINEAR16
    real_weights_buf = b""
    legacy_weights_buf = b""
    for fnum, wtype, val in _iter_pb_fields(data):
        if fnum == 4 and wtype == 2 and isinstance(val, bytes):
            for ff, fw, fv in _iter_pb_fields(val):
                if ff == 1 and fw == 0 and isinstance(fv, int) and fv != 0:
                    default_encoding = fv
        elif fnum == 10 and wtype == 2 and isinstance(val, bytes):
            real_weights_buf = val
        elif fnum == 3 and wtype == 2 and isinstance(val, bytes):
            legacy_weights_buf = val

    if real_weights_buf:
        return _extract_lc0_real_weights(real_weights_buf, default_encoding)

    weights_buf = legacy_weights_buf
    if not weights_buf:
        raise ValueError(f"{path}: missing Lc0 Weights message (field 10 or legacy field 3)")

    tensors: dict[str, tuple[tuple[int, ...], list[float]]] = {}
    encoder_blobs: list[bytes] = []
    smolgen_w_vals: list[float] = []

    top_map = {
        100: "input.embed.w",
        101: "input.embed.b",
        102: "input.mult_gate",
        103: "input.add_gate",
        106: "policy.embed.w",
        107: "value.embed.w",
        108: "mlh.embed.w",
    }

    for fnum, wtype, val in _iter_pb_fields(weights_buf):
        if wtype != 2 or not isinstance(val, bytes):
            continue
        if fnum == 105:
            encoder_blobs.append(val)
        elif fnum == 112:
            smolgen_w_vals = decode_lc0_layer(val, default_encoding)
        elif fnum in top_map:
            decoded = decode_lc0_layer(val, default_encoding)
            if decoded:
                tensors[top_map[fnum]] = ((len(decoded),), decoded)

    d_model = 256
    if "input.embed.b" in tensors:
        d_model = len(tensors["input.embed.b"][1])
    elif "input.embed.w" in tensors:
        w_len = len(tensors["input.embed.w"][1])
        if w_len % 112 == 0:
            d_model = w_len // 112
            tensors["input.embed.w"] = ((d_model, 112), tensors["input.embed.w"][1])

    smolgen_gen_sz = 256
    if smolgen_w_vals and len(smolgen_w_vals) % 4096 == 0:
        smolgen_gen_sz = len(smolgen_w_vals) // 4096
        tensors["smolgen.weight_gen"] = ((smolgen_gen_sz, 4096), smolgen_w_vals)
    elif smolgen_w_vals:
        tensors["smolgen.weight_gen"] = ((len(smolgen_w_vals),), smolgen_w_vals)

    d_ff = d_model * 2
    smolgen_hidden = 256
    for idx, enc_buf in enumerate(encoder_blobs):
        for fnum, wtype, sub in _iter_pb_fields(enc_buf):
            if wtype != 2 or not isinstance(sub, bytes):
                continue
            if fnum == 1:
                mha_names = {1: "q_w", 3: "k_w", 5: "v_w", 7: "out_w"}
                for mf, mw, mv in _iter_pb_fields(sub):
                    if mw != 2 or not isinstance(mv, bytes):
                        continue
                    if mf in mha_names:
                        vals = decode_lc0_layer(mv, default_encoding)
                        if vals:
                            shape = (
                                (d_model, len(vals) // d_model)
                                if len(vals) % d_model == 0
                                else (len(vals),)
                            )
                            tensors[f"encoder.{idx}.mha.{mha_names[mf]}"] = (shape, vals)
                    elif mf == 9:
                        sm_names = {1: "compress", 2: "dense1_w", 4: "dense2_w", 6: "dense2_w"}
                        for sf, sw, sv in _iter_pb_fields(mv):
                            if sw == 2 and isinstance(sv, bytes) and sf in sm_names:
                                vals = decode_lc0_layer(sv, default_encoding)
                                if vals:
                                    if sf == 2 and len(vals) % (64 * 32) == 0:
                                        smolgen_hidden = len(vals) // (64 * 32)
                                        shape = (smolgen_hidden, 64 * 32)
                                    elif sf == 1 and len(vals) % d_model == 0:
                                        shape = (len(vals) // d_model, d_model)
                                    else:
                                        shape = (len(vals),)
                                    tensors[f"encoder.{idx}.smolgen.{sm_names[sf]}"] = (shape, vals)
            elif fnum == 2:
                ffn_names = {1: "dense1_w", 3: "dense2_w"}
                for ff, fw, fv in _iter_pb_fields(sub):
                    if fw == 2 and isinstance(fv, bytes) and ff in ffn_names:
                        vals = decode_lc0_layer(fv, default_encoding)
                        if vals:
                            if ff == 1 and len(vals) % d_model == 0:
                                d_ff = len(vals) // d_model
                                shape = (d_ff, d_model)
                            elif ff == 3 and len(vals) % d_model == 0:
                                shape = (d_model, len(vals) // d_model)
                            else:
                                shape = (len(vals),)
                            tensors[f"encoder.{idx}.ffn.{ffn_names[ff]}"] = (shape, vals)

    inferred = {
        "d_model": d_model,
        "d_ff": d_ff,
        "smolgen_hidden": smolgen_hidden,
        "smolgen_gen_sz": smolgen_gen_sz,
        "n_encoders": len(encoder_blobs),
    }
    return tensors, inferred


def _read_npy_f32(raw: bytes) -> tuple[tuple[int, ...], list[float]]:
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("invalid .npy magic header")
    major = raw[6]
    if major == 1:
        header_len = struct.unpack("<H", raw[8:10])[0]
        offset = 10
    elif major in (2, 3):
        header_len = struct.unpack("<I", raw[8:12])[0]
        offset = 12
    else:
        raise ValueError(f"unsupported .npy version {major}")

    header = ast.literal_eval(raw[offset : offset + header_len].decode("latin1").strip())
    descr = str(header["descr"])
    shape = tuple(int(d) for d in header["shape"])
    payload = raw[offset + header_len :]
    count = math.prod(shape)

    if descr in ("<f4", "=f4", "f4"):
        vals = list(struct.unpack(f"<{count}f", payload[: count * 4]))
    elif descr in ("<f2", "=f2", "f2"):
        vals = list(struct.unpack(f"<{count}e", payload[: count * 2]))
    elif descr in ("<f8", "=f8", "f8"):
        vals = [float(v) for v in struct.unpack(f"<{count}d", payload[: count * 8])]
    else:
        raise ValueError(f"unsupported .npy dtype {descr!r}")
    return shape, vals


def load_input_bundle(path: Path) -> tuple[dict[str, tuple[tuple[int, ...], list[float]]], dict[str, int]]:
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".npz"):
        tensors: dict[str, tuple[tuple[int, ...], list[float]]] = {}
        spec_meta: dict[str, int] = {}
        with zipfile.ZipFile(path, "r") as zf:
            for member in zf.namelist():
                if member == "spec.json":
                    spec_meta = json.loads(zf.read(member).decode("utf-8"))
                elif member.endswith(".npy"):
                    name = member[:-4]
                    tensors[name] = _read_npy_f32(zf.read(member))
        return tensors, spec_meta
    if suffixes.endswith(".json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        tensors = {}
        for name, entry in doc.get("tensors", {}).items():
            shape = tuple(int(d) for d in entry["shape"])
            vals = [float(x) for x in entry["data"]]
            tensors[name] = (shape, vals)
        return tensors, dict(doc.get("spec", {}))
    return load_lc0_protobuf(path)


def convert_bundle(
    input_path: Path,
    output_path: Path,
    quant: str = "int8",
    k_tier1: int = 2,
    k_tier2: int = 4,
) -> tuple[FinnModelSpec, list[TensorRecord]]:
    if quant not in QUANT_MODES:
        raise ValueError(f"unsupported quant mode {quant!r}; choose from {sorted(QUANT_MODES)}")

    raw_tensors, meta = load_input_bundle(input_path)
    if not raw_tensors:
        raise ValueError(f"{input_path}: no tensors found")

    n_enc = int(meta.get("n_encoders", 0))
    n_prelude = int(meta.get("n_prelude", 2 if n_enc >= 4 else 1))
    n_coda = int(meta.get("n_coda", 2 if n_enc >= 4 else 1))
    n_loop = int(meta.get("n_loop_layers", max(1, n_enc - n_prelude - n_coda) if n_enc > 0 else 4))

    spec = FinnModelSpec(
        d_model=int(meta.get("d_model", 768)),
        n_heads=int(meta.get("n_heads", 24)),
        d_ff=int(meta.get("d_ff", 1536)),
        n_prelude=n_prelude,
        n_loop_layers=n_loop,
        k_tier1=k_tier1,
        k_tier2=k_tier2,
        n_coda=n_coda,
        smolgen_hidden=int(meta.get("smolgen_hidden", 256)),
        smolgen_gen_sz=int(meta.get("smolgen_gen_sz", 256)),
        quant_mode=QUANT_MODES[quant],
        flags=int(meta.get("flags", 0)),
    )

    records: list[TensorRecord] = []
    for name in sorted(raw_tensors):
        shape, vals = raw_tensors[name]
        # Remap Lc0 encoder indices into prelude / looped core / coda namespaces.
        out_name = name
        if name.startswith("encoder."):
            parts = name.split(".", 2)
            if len(parts) == 3 and parts[1].isdigit():
                layer_idx = int(parts[1])
                rest = parts[2]
                if layer_idx < spec.n_prelude:
                    out_name = f"prelude.{layer_idx}.{rest}"
                elif layer_idx < spec.n_prelude + spec.n_loop_layers:
                    out_name = f"loop.{layer_idx - spec.n_prelude}.{rest}"
                else:
                    out_name = f"coda.{layer_idx - spec.n_prelude - spec.n_loop_layers}.{rest}"

        if quant == "int8" and len(shape) >= 2:
            q_bytes, s_bytes, s_shape = quantize_int8_per_channel(vals, shape)
            records.append(TensorRecord(out_name, DTYPE_I8, shape, q_bytes))
            records.append(TensorRecord(f"{out_name}.scale", DTYPE_F32, s_shape, s_bytes))
        elif quant == "fp8" and len(shape) >= 2:
            q_bytes, s_bytes = quantize_fp8_e4m3(vals)
            records.append(TensorRecord(out_name, DTYPE_FP8_E4M3, shape, q_bytes))
            records.append(TensorRecord(f"{out_name}.scale", DTYPE_F32, (1,), s_bytes))
        else:
            records.append(TensorRecord(out_name, DTYPE_F16, shape, pack_fp16(vals)))

    blob = encode_finn_bytes(spec, records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(blob)
    return spec, records


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert Lc0 .pb.gz, .npz, or .json weights into 64-byte-aligned .finn format"
    )
    parser.add_argument("input", type=Path, help="Input Lc0 .pb.gz, .npz, or .json weight bundle")
    parser.add_argument("output", type=Path, help="Output .finn binary path")
    parser.add_argument("--quant", choices=("fp16", "int8", "fp8"), default="int8")
    parser.add_argument("--k-tier1", type=int, default=2)
    parser.add_argument("--k-tier2", type=int, default=4)
    args = parser.parse_args(argv)

    spec, records = convert_bundle(
        args.input,
        args.output,
        quant=args.quant,
        k_tier1=args.k_tier1,
        k_tier2=args.k_tier2,
    )
    total_bytes = args.output.stat().st_size
    print(
        f"wrote {args.output} ({total_bytes} bytes, {len(records)} tensors, "
        f"d_model={spec.d_model}, heads={spec.n_heads}, quant={args.quant})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

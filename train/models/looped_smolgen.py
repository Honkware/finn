"""Looped Smolgen chess transformer with Tier-1/Tier-2 state handoff and FINNWT01 export."""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import flex_attention as _torch_flex_attention
except ImportError:
    _torch_flex_attention = None

from train.fp8 import can_use_fp8_linear, fp8_linear

FINN_MAGIC = b"FINNWT01"
FINN_FORMAT_VERSION = 1
FINN_HEADER_SIZE = 64
FINN_ENTRY_SIZE = 64
FINN_TENSOR_ALIGN = 64

QUANT_MODE_IDS: dict[str, int] = {"fp16": 0, "int8": 1}
DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_I8 = 2
DTYPE_SIZES: dict[int, int] = {DTYPE_F32: 4, DTYPE_F16: 2, DTYPE_I8: 1}

BOARD_SQUARES = 64
BASE_POLICY_MOVES = 1792
POLICY_SIZE = 1858
SMOLGEN_COMPRESS_DIM = 32
POLICY_DIM = 64


@dataclass(slots=True, frozen=True)
class LoopedSmolgenConfig:
    d_model: int
    n_heads: int
    d_ff: int
    n_prelude: int
    n_loop_layers: int
    k_tier1: int
    k_tier2: int
    n_coda: int
    smolgen_hidden: int
    smolgen_gen_sz: int
    input_planes: int = 112
    policy_size: int = POLICY_SIZE
    dropout: float = 0.0
    ffn_type: str = "swiglu"
    tier2_lora_rank: int = 0

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be positive and divisible by n_heads ({self.n_heads})"
            )
        if self.k_tier1 < 1 or self.k_tier2 < self.k_tier1:
            raise ValueError(f"invalid loop counts: k_tier1={self.k_tier1}, k_tier2={self.k_tier2}")
        if self.policy_size != POLICY_SIZE:
            raise ValueError(f"policy_size must be {POLICY_SIZE}, got {self.policy_size}")
        if self.ffn_type not in ("swiglu", "sqrelu"):
            raise ValueError(f"unsupported ffn_type {self.ffn_type!r}; choose 'swiglu' or 'sqrelu'")
        if self.tier2_lora_rank < 0:
            raise ValueError(f"tier2_lora_rank must be non-negative, got {self.tier2_lora_rank}")

    @classmethod
    def frontier(cls) -> LoopedSmolgenConfig:
        """~118M unique parameters: 20 effective layers at Tier-1, 36 at Tier-2."""
        return cls(
            d_model=768,
            n_heads=24,
            d_ff=2048,
            n_prelude=2,
            n_loop_layers=8,
            k_tier1=2,
            k_tier2=4,
            n_coda=2,
            smolgen_hidden=256,
            smolgen_gen_sz=256,
        )

    @classmethod
    def mid60(cls) -> LoopedSmolgenConfig:
        """~58.7M unique parameters: d_model=640, 20x32 heads, 14 layers Tier-1, 26 Tier-2."""
        return cls(
            d_model=640,
            n_heads=20,
            d_ff=1920,
            n_prelude=1,
            n_loop_layers=6,
            k_tier1=2,
            k_tier2=4,
            n_coda=1,
            smolgen_hidden=256,
            smolgen_gen_sz=256,
        )

    @classmethod
    def looped_mid60(cls) -> LoopedSmolgenConfig:
        """Alias for mid60 (~58.7M unique parameters, d=640, h=20, ff=1920)."""
        return cls.mid60()

    @classmethod
    def looped_ld45m(cls) -> LoopedSmolgenConfig:
        """~41M unique parameters: d=512, h=16, ff=1536, 6 loop blocks (20 layers Tier-1, 32 Tier-2)."""
        return cls(
            d_model=512,
            n_heads=16,
            d_ff=1536,
            n_prelude=1,
            n_loop_layers=6,
            k_tier1=3,
            k_tier2=5,
            n_coda=1,
            smolgen_hidden=256,
            smolgen_gen_sz=256,
        )

    @classmethod
    def looped_deep(cls) -> LoopedSmolgenConfig:
        """~31M unique parameters: high-recurrence L2-resident preset (18 layers Tier-1, 26 Tier-2)."""
        return cls(
            d_model=512,
            n_heads=16,
            d_ff=1536,
            n_prelude=1,
            n_loop_layers=4,
            k_tier1=4,
            k_tier2=6,
            n_coda=1,
            smolgen_hidden=256,
            smolgen_gen_sz=256,
        )

    @classmethod
    def medium(cls) -> LoopedSmolgenConfig:
        """~26M unique parameters: fast high-kn/s backbone for rapid Colab training and SPRT."""
        return cls(
            d_model=384,
            n_heads=12,
            d_ff=1024,
            n_prelude=1,
            n_loop_layers=4,
            k_tier1=2,
            k_tier2=4,
            n_coda=1,
            smolgen_hidden=128,
            smolgen_gen_sz=128,
        )

    @classmethod
    def micro(cls) -> LoopedSmolgenConfig:
        """Small CPU-friendly config for fast unit and weight-export parity tests."""
        return cls(
            d_model=64,
            n_heads=4,
            d_ff=128,
            n_prelude=1,
            n_loop_layers=2,
            k_tier1=1,
            k_tier2=2,
            n_coda=1,
            smolgen_hidden=32,
            smolgen_gen_sz=32,
        )


@dataclass(slots=True, frozen=True)
class ModelOutput:
    wdl_logits: torch.Tensor
    uncertainty_logvar: torch.Tensor
    mlh: torch.Tensor
    policy_logits: torch.Tensor


def build_policy_index_tables() -> tuple[list[int], list[int], list[int], list[int]]:
    """Build canonical White-perspective 1858-move tables matching crates/finn-core/src/encode.rs.

    Returns (from_sq, to_sq, underpromo_to_file, underpromo_kind) where:
    - from_sq, to_sq have length 1858 (indices 0..1792 base moves, 1792..1858 underpromotions).
    - underpromo_to_file, underpromo_kind have length 66 (destination file 0..7, promo N/B/R 0..2).
    """
    queen_dirs = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
    knight_dirs = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))

    from_sq: list[int] = []
    to_sq: list[int] = []
    for from_i in range(BOARD_SQUARES):
        f0 = from_i & 7
        r0 = from_i >> 3
        for df, dr in queen_dirs:
            f = f0 + df
            r = r0 + dr
            while 0 <= f < 8 and 0 <= r < 8:
                from_sq.append(from_i)
                to_sq.append(r * 8 + f)
                f += df
                r += dr
        for df, dr in knight_dirs:
            f = f0 + df
            r = r0 + dr
            if 0 <= f < 8 and 0 <= r < 8:
                from_sq.append(from_i)
                to_sq.append(r * 8 + f)

    assert len(from_sq) == BASE_POLICY_MOVES

    underpromo_to_file: list[int] = []
    underpromo_kind: list[int] = []
    for file_idx in range(8):
        src = 6 * 8 + file_idx
        for df in (-1, 0, 1):
            tf = file_idx + df
            if not (0 <= tf < 8):
                continue
            dst = 7 * 8 + tf
            for kind in range(3):
                from_sq.append(src)
                to_sq.append(dst)
                underpromo_to_file.append(tf)
                underpromo_kind.append(kind)

    assert len(from_sq) == POLICY_SIZE
    return from_sq, to_sq, underpromo_to_file, underpromo_kind


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            weight = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
            return F.rms_norm(x, (self.weight.shape[0],), weight, self.eps)
        orig_dtype = x.dtype
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        weight = self.weight if self.weight.dtype == orig_dtype else self.weight.to(dtype=orig_dtype)
        return (x_f32 * rms).to(orig_dtype) * weight


class QatLinear(nn.Linear):
    """Linear layer with optional symmetric per-channel INT8 straight-through fake quantization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        qat_enabled: bool = False,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.qat_enabled = qat_enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if self.qat_enabled:
            scale = weight.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
            quantized = torch.clamp(torch.round(weight / scale), -127.0, 127.0) * scale
            weight = weight + (quantized - weight).detach()
        autocast_active = (
            (x.is_cuda and torch.is_autocast_enabled("cuda"))
            or (not x.is_cuda and torch.is_autocast_enabled("cpu"))
        )
        if not autocast_active:
            if weight.dtype != x.dtype:
                weight = weight.to(dtype=x.dtype)
            bias = (
                None
                if self.bias is None
                else (self.bias if self.bias.dtype == x.dtype else self.bias.to(dtype=x.dtype))
            )
            return F.linear(x, weight, bias)
        return F.linear(x, weight, self.bias)


def _linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    use_fp8: bool,
) -> torch.Tensor:
    if use_fp8 and can_use_fp8_linear(x, weight):
        return fp8_linear(x, weight, bias)
    w = weight if weight.dtype == x.dtype else weight.to(dtype=x.dtype)
    b = None if bias is None else (bias if bias.dtype == x.dtype else bias.to(dtype=x.dtype))
    return F.linear(x, w, b)


class SmolgenAttention(nn.Module):
    """Multi-head self-attention with dynamic board-level Smolgen logit bias matching CUDA kernels."""

    def __init__(self, cfg: LoopedSmolgenConfig, qat_enabled: bool = False) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.smolgen_hidden = cfg.smolgen_hidden
        self.smolgen_gen_sz = cfg.smolgen_gen_sz
        self.dropout = cfg.dropout
        self.use_fp8_linear = False
        self.use_flex_attn = False
        self.track_qk_max = False
        self.last_qk_max: torch.Tensor | None = None

        self.qkv = QatLinear(cfg.d_model, 3 * cfg.d_model, bias=False, qat_enabled=qat_enabled)
        self.out_proj = QatLinear(cfg.d_model, cfg.d_model, bias=False, qat_enabled=qat_enabled)

        self.smolgen_compress = QatLinear(
            cfg.d_model, SMOLGEN_COMPRESS_DIM, bias=False, qat_enabled=qat_enabled
        )
        self.smolgen_fc1 = QatLinear(
            BOARD_SQUARES * SMOLGEN_COMPRESS_DIM,
            cfg.smolgen_hidden,
            bias=False,
            qat_enabled=qat_enabled,
        )
        self.smolgen_norm = nn.LayerNorm(cfg.smolgen_hidden, eps=1e-5, elementwise_affine=False)
        self.smolgen_fc2 = QatLinear(
            cfg.smolgen_hidden,
            cfg.n_heads * cfg.smolgen_gen_sz,
            bias=False,
            qat_enabled=qat_enabled,
        )

    def forward(
        self,
        x: torch.Tensor,
        smolgen_weight_gen: torch.Tensor,
        qkv_delta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = x.shape[0]
        comp = self.smolgen_compress(x).reshape(bsz, BOARD_SQUARES * SMOLGEN_COMPRESS_DIM)
        mid = F.silu(self.smolgen_norm(self.smolgen_fc1(comp)))
        head_gen = F.silu(self.smolgen_fc2(mid)).view(bsz, self.n_heads, self.smolgen_gen_sz)
        swg = (
            smolgen_weight_gen
            if smolgen_weight_gen.dtype == head_gen.dtype
            else smolgen_weight_gen.to(dtype=head_gen.dtype)
        )
        bias = torch.matmul(head_gen, swg).view(
            bsz, self.n_heads, BOARD_SQUARES, BOARD_SQUARES
        )

        if self.use_fp8_linear and not self.qkv.qat_enabled:
            qkv_proj = _linear_op(x, self.qkv.weight, None, True)
        else:
            qkv_proj = self.qkv(x)
        if qkv_delta is not None:
            qkv_proj = qkv_proj + (
                qkv_delta if qkv_delta.dtype == qkv_proj.dtype else qkv_delta.to(dtype=qkv_proj.dtype)
            )
        qkv = qkv_proj.view(bsz, BOARD_SQUARES, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.track_qk_max and self.training:
            with torch.no_grad():
                q_max = q.detach().float().norm(dim=-1).amax(dim=(0, 2))
                k_max = k.detach().float().norm(dim=-1).amax(dim=(0, 2))
                self.last_qk_max = q_max * k_max * (float(self.d_head) ** -0.5)

        bias_q = bias.to(q.dtype)
        if (
            self.use_flex_attn
            and _torch_flex_attention is not None
            and not (self.dropout > 0.0 and self.training)
        ):
            def _smolgen_score_mod(
                score: torch.Tensor,
                b: torch.Tensor,
                h: torch.Tensor,
                q_idx: torch.Tensor,
                kv_idx: torch.Tensor,
            ) -> torch.Tensor:
                return score + bias_q[b, h, q_idx, kv_idx]

            attn_out = _torch_flex_attention(q, k, v, score_mod=_smolgen_score_mod)
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=bias_q,
                dropout_p=self.dropout if self.training else 0.0,
            )
        merged = attn_out.transpose(1, 2).reshape(bsz, BOARD_SQUARES, self.d_model)
        if self.use_fp8_linear and not self.out_proj.qat_enabled:
            return _linear_op(merged, self.out_proj.weight, None, True)
        return self.out_proj(merged)


class Tier2BlockLoRA(nn.Module):
    """Depth-specific low-rank QKV and FFN adapters applied only on Tier-2 loop iterations."""

    def __init__(self, d_model: int, rank: int, alpha: float | None = None) -> None:
        super().__init__()
        self.rank = int(rank)
        self.scale = float(rank if alpha is None else alpha) / float(rank)
        self.qkv_a = nn.Linear(d_model, rank, bias=False)
        self.qkv_b = nn.Linear(rank, 3 * d_model, bias=False)
        self.ffn_a = nn.Linear(d_model, rank, bias=False)
        self.ffn_b = nn.Linear(rank, d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.qkv_a.weight.device.type == "meta":
            return
        nn.init.kaiming_uniform_(self.qkv_a.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.qkv_b.weight)
        nn.init.kaiming_uniform_(self.ffn_a.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.ffn_b.weight)

    @staticmethod
    def _proj(x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        w = layer.weight if layer.weight.dtype == x.dtype else layer.weight.to(dtype=x.dtype)
        return F.linear(x, w, None)

    def qkv_delta(self, h: torch.Tensor) -> torch.Tensor:
        return self._proj(self._proj(h, self.qkv_a), self.qkv_b) * self.scale

    def ffn_delta(self, h: torch.Tensor) -> torch.Tensor:
        return self._proj(self._proj(h, self.ffn_a), self.ffn_b) * self.scale


def _fuse_legacy_gate_up_hook(
    state_dict: dict[str, torch.Tensor],
    prefix: str,
    _local_metadata: dict[str, object],
    _strict: bool,
    _missing_keys: list[str],
    _unexpected_keys: list[str],
    _error_msgs: list[str],
) -> None:
    gate_key = f"{prefix}w_gate.weight"
    up_key = f"{prefix}w_up.weight"
    fused_key = f"{prefix}w_gate_up.weight"
    if fused_key not in state_dict and gate_key in state_dict and up_key in state_dict:
        w_gate = state_dict.pop(gate_key)
        w_up = state_dict.pop(up_key)
        state_dict[fused_key] = torch.cat((w_gate, w_up), dim=0)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Smolgen attention block paired with SwiGLU or 1.5x SqReLU FFN."""

    def __init__(self, cfg: LoopedSmolgenConfig, qat_enabled: bool = False) -> None:
        super().__init__()
        self.qat_enabled = qat_enabled
        self.use_fp8_linear = False
        self.ffn_type = cfg.ffn_type
        self.norm_attn = RMSNorm(cfg.d_model)
        self.attn = SmolgenAttention(cfg, qat_enabled=qat_enabled)
        self.norm_ffn = RMSNorm(cfg.d_model)
        if cfg.ffn_type == "sqrelu":
            # 1.5x hidden width preserves exact 3 * d_model * d_ff parameter budget vs SwiGLU.
            d_ff_sq = int(round(1.5 * cfg.d_ff))
            self.w_up = QatLinear(cfg.d_model, d_ff_sq, bias=False, qat_enabled=qat_enabled)
            self.w_down = QatLinear(d_ff_sq, cfg.d_model, bias=False, qat_enabled=qat_enabled)
        else:
            self.w_gate_up = QatLinear(cfg.d_model, 2 * cfg.d_ff, bias=False, qat_enabled=qat_enabled)
            self.w_down = QatLinear(cfg.d_ff, cfg.d_model, bias=False, qat_enabled=qat_enabled)
            self._register_load_state_dict_pre_hook(_fuse_legacy_gate_up_hook)
        self.resid_drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        smolgen_weight_gen: torch.Tensor,
        tier2_lora: Tier2BlockLoRA | None = None,
    ) -> torch.Tensor:
        h_attn = self.norm_attn(x)
        qkv_delta = tier2_lora.qkv_delta(h_attn) if tier2_lora is not None else None
        x = x + self.resid_drop(self.attn(h_attn, smolgen_weight_gen, qkv_delta=qkv_delta))
        h = self.norm_ffn(x)
        if self.ffn_type == "sqrelu":
            if self.use_fp8_linear and not self.qat_enabled:
                up = _linear_op(h, self.w_up.weight, None, True)
                ffn = _linear_op(F.relu(up).square(), self.w_down.weight, None, True)
            else:
                ffn = self.w_down(F.relu(self.w_up(h)).square())
        else:
            if self.use_fp8_linear and not self.qat_enabled:
                gu = _linear_op(h, self.w_gate_up.weight, None, True)
                gate, up = gu.chunk(2, dim=-1)
                ffn = _linear_op(F.silu(gate) * up, self.w_down.weight, None, True)
            else:
                gu = self.w_gate_up(h)
                gate, up = gu.chunk(2, dim=-1)
                ffn = self.w_down(F.silu(gate) * up)
        if tier2_lora is not None:
            delta_ffn = tier2_lora.ffn_delta(h)
            ffn = ffn + (delta_ffn if delta_ffn.dtype == ffn.dtype else delta_ffn.to(dtype=ffn.dtype))
        return x + self.resid_drop(ffn)


class PolicyHead(nn.Module):
    """Factorized bilinear 64-dim from/to policy head gathered into 1858 canonical Lc0 moves."""

    def __init__(self, cfg: LoopedSmolgenConfig, qat_enabled: bool = False) -> None:
        super().__init__()
        d_policy = POLICY_DIM
        self.scale = d_policy**-0.5
        self.from_proj = QatLinear(cfg.d_model, d_policy, bias=False, qat_enabled=qat_enabled)
        self.to_proj = QatLinear(cfg.d_model, d_policy, bias=False, qat_enabled=qat_enabled)
        self.underpromo_proj = QatLinear(d_policy, 3, bias=False, qat_enabled=qat_enabled)

        from_sq, to_sq, promo_file, promo_kind = build_policy_index_tables()
        self.register_buffer("from_idx", torch.tensor(from_sq, dtype=torch.long), persistent=False)
        self.register_buffer("to_idx", torch.tensor(to_sq, dtype=torch.long), persistent=False)
        self.register_buffer(
            "underpromo_to_file", torch.tensor(promo_file, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "underpromo_kind", torch.tensor(promo_kind, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "pair_flat_idx",
            self.from_idx * BOARD_SQUARES + self.to_idx,
            persistent=False,
        )
        self.register_buffer(
            "promo_flat_idx",
            self.underpromo_to_file * 3 + self.underpromo_kind,
            persistent=False,
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        from_feat = self.from_proj(tokens)
        to_feat = self.to_proj(tokens)
        pair_logits = torch.matmul(from_feat, to_feat.transpose(-1, -2)) * self.scale
        base_logits = pair_logits.flatten(1).index_select(1, self.pair_flat_idx)

        promo_rank = self.underpromo_proj(to_feat[:, 56:64, :])
        promo_delta = promo_rank.flatten(1).index_select(1, self.promo_flat_idx)
        return torch.cat(
            [base_logits[:, :BASE_POLICY_MOVES], base_logits[:, BASE_POLICY_MOVES:] + promo_delta],
            dim=-1,
        )


class LoopedSmolgenNet(nn.Module):
    """Prelude -> weight-tied recurrent loop core -> coda transformer with 4 chess heads."""

    def __init__(
        self,
        cfg: LoopedSmolgenConfig,
        qat_enabled: bool = False,
        mlh_norm_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if mlh_norm_scale <= 0.0:
            raise ValueError(f"mlh_norm_scale must be positive, got {mlh_norm_scale}")
        self.cfg = cfg
        self.mlh_norm_scale = float(mlh_norm_scale)

        self.input_proj = QatLinear(
            cfg.input_planes, cfg.d_model, bias=False, qat_enabled=qat_enabled
        )
        self.pos_embed = nn.Parameter(torch.empty(1, BOARD_SQUARES, cfg.d_model))
        self.smolgen_weight_gen = nn.Parameter(
            torch.empty(cfg.smolgen_gen_sz, BOARD_SQUARES * BOARD_SQUARES)
        )

        self.prelude = nn.ModuleList(
            [TransformerBlock(cfg, qat_enabled=qat_enabled) for _ in range(cfg.n_prelude)]
        )
        self.loop_blocks = nn.ModuleList(
            [TransformerBlock(cfg, qat_enabled=qat_enabled) for _ in range(cfg.n_loop_layers)]
        )
        n_tier2_steps = cfg.k_tier2 - cfg.k_tier1
        if cfg.tier2_lora_rank > 0 and n_tier2_steps > 0:
            self.tier2_lora: nn.ModuleList | None = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            Tier2BlockLoRA(cfg.d_model, cfg.tier2_lora_rank)
                            for _ in range(cfg.n_loop_layers)
                        ]
                    )
                    for _ in range(n_tier2_steps)
                ]
            )
        else:
            self.tier2_lora = None
        self.loop_step_embed = nn.Parameter(torch.empty(cfg.k_tier2, 1, cfg.d_model))
        self.coda = nn.ModuleList(
            [TransformerBlock(cfg, qat_enabled=qat_enabled) for _ in range(cfg.n_coda)]
        )
        self.final_norm = RMSNorm(cfg.d_model)

        # Unified 5-output head matching CUDA finn_output_heads_kernel:
        # [w_logit, d_logit, l_logit, uncertainty_logvar, mlh_raw].
        self.value_head = QatLinear(cfg.d_model, 5, bias=True, qat_enabled=qat_enabled)
        self.policy_head = PolicyHead(cfg, qat_enabled=qat_enabled)

        self._reset_parameters()

    def tier2_lora_param_count(self) -> int:
        if self.tier2_lora is None:
            return 0
        return sum(p.numel() for p in self.tier2_lora.parameters())

    def _reset_parameters(self) -> None:
        if self.pos_embed.device.type == "meta":
            return
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)
        nn.init.normal_(self.loop_step_embed, mean=0.0, std=0.02)
        nn.init.normal_(self.smolgen_weight_gen, mean=0.0, std=1.0 / math.sqrt(self.cfg.smolgen_gen_sz))

        depth_scale = 1.0 / math.sqrt(
            2.0 * (self.cfg.n_prelude + self.cfg.n_loop_layers * self.cfg.k_tier2 + self.cfg.n_coda)
        )
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        for block in (*self.prelude, *self.loop_blocks, *self.coda):
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=0.02 * depth_scale)
            nn.init.normal_(block.w_down.weight, mean=0.0, std=0.02 * depth_scale)
        # Re-zero LoRA B matrices after global Linear init so step-0 Tier-2 matches base trunk.
        if self.tier2_lora is not None:
            for mod in self.tier2_lora.modules():
                if isinstance(mod, Tier2BlockLoRA):
                    mod.reset_parameters()

    def set_qat(self, enabled: bool) -> None:
        for mod in self.modules():
            if isinstance(mod, (QatLinear, TransformerBlock)):
                mod.qat_enabled = enabled

    def set_flex_attn(self, enabled: bool) -> int:
        flag = bool(enabled) and (_torch_flex_attention is not None)
        count = 0
        for mod in self.modules():
            if isinstance(mod, SmolgenAttention):
                mod.use_flex_attn = flag
                if flag:
                    count += 1
        return count

    def set_qk_tracking(self, enabled: bool) -> int:
        flag = bool(enabled)
        count = 0
        for mod in self.modules():
            if isinstance(mod, SmolgenAttention):
                mod.track_qk_max = flag
                if not flag:
                    mod.last_qk_max = None
                count += 1
        return count

    def _run_prelude(self, planes: torch.Tensor) -> torch.Tensor:
        tokens = planes.transpose(1, 2)
        if not tokens.is_floating_point():
            tokens = tokens.to(dtype=self.input_proj.weight.dtype)
        x = self.input_proj(tokens)
        pos = self.pos_embed if self.pos_embed.dtype == x.dtype else self.pos_embed.to(dtype=x.dtype)
        x = x + pos
        for block in self.prelude:
            x = block(x, self.smolgen_weight_gen)
        return x

    def _run_loops(self, state: torch.Tensor, start_k: int, end_k: int) -> torch.Tensor:
        x = state
        for step_idx in range(start_k, end_k):
            step_emb = self.loop_step_embed[step_idx]
            if step_emb.dtype != x.dtype:
                step_emb = step_emb.to(dtype=x.dtype)
            x = x + step_emb
            step_loras = (
                self.tier2_lora[step_idx - self.cfg.k_tier1]
                if self.tier2_lora is not None and step_idx >= self.cfg.k_tier1
                else None
            )
            for b_idx, block in enumerate(self.loop_blocks):
                lora = step_loras[b_idx] if step_loras is not None else None
                x = block(x, self.smolgen_weight_gen, tier2_lora=lora)
        return x

    def _run_coda_and_heads(self, state: torch.Tensor) -> ModelOutput:
        x = state
        for block in self.coda:
            x = block(x, self.smolgen_weight_gen)
        h = self.final_norm(x)
        pooled = h.mean(dim=1)
        head_out = self.value_head(pooled)
        # S * softplus(z, beta=S) == softplus(S * z, beta=1), matching finn-gpu after row-4 export scaling.
        mlh_out = (
            F.softplus(head_out[:, 4], beta=self.mlh_norm_scale)
            if abs(self.mlh_norm_scale - 1.0) > 1e-6
            else F.softplus(head_out[:, 4])
        )
        return ModelOutput(
            wdl_logits=head_out[:, :3],
            uncertainty_logvar=head_out[:, 3].clamp(-8.0, 4.0),
            mlh=mlh_out,
            policy_logits=self.policy_head(h),
        )

    def forward_tier1(self, planes: torch.Tensor) -> tuple[ModelOutput, torch.Tensor]:
        """Run prelude + k_tier1 loops, cache loop_state before coda, and return Tier-1 output."""
        x = self._run_prelude(planes)
        loop_state = self._run_loops(x, 0, self.cfg.k_tier1)
        return self._run_coda_and_heads(loop_state), loop_state

    def forward_tier2(
        self,
        loop_state: torch.Tensor,
        *,
        tier1_out: ModelOutput | None = None,
        split_tier2_frac: float = 1.0,
    ) -> ModelOutput:
        """Resume from cached Tier-1 loop_state for loops k_tier1..k_tier2, then coda + heads.

        When ``0 < split_tier2_frac < 1`` and ``tier1_out`` is supplied, only the top
        ``ceil(B * split_tier2_frac)`` highest-uncertainty samples execute the extra Tier-2 loops
        and coda, scattering their refined predictions over ``tier1_out``.
        """
        bsz = int(loop_state.shape[0])
        if 0.0 < split_tier2_frac < 1.0 and tier1_out is not None and bsz > 1:
            k_sel = max(1, min(bsz, int(math.ceil(bsz * float(split_tier2_frac)))))
            _, top_idx = torch.topk(
                tier1_out.uncertainty_logvar.detach(),
                k=k_sel,
                dim=0,
                largest=True,
                sorted=False,
            )
            sub_refined = self._run_loops(loop_state[top_idx], self.cfg.k_tier1, self.cfg.k_tier2)
            sub_out = self._run_coda_and_heads(sub_refined)
            return ModelOutput(
                wdl_logits=tier1_out.wdl_logits.index_copy(
                    0, top_idx, sub_out.wdl_logits.to(dtype=tier1_out.wdl_logits.dtype)
                ),
                uncertainty_logvar=tier1_out.uncertainty_logvar.index_copy(
                    0,
                    top_idx,
                    sub_out.uncertainty_logvar.to(dtype=tier1_out.uncertainty_logvar.dtype),
                ),
                mlh=tier1_out.mlh.index_copy(0, top_idx, sub_out.mlh.to(dtype=tier1_out.mlh.dtype)),
                policy_logits=tier1_out.policy_logits.index_copy(
                    0, top_idx, sub_out.policy_logits.to(dtype=tier1_out.policy_logits.dtype)
                ),
            )
        refined = self._run_loops(loop_state, self.cfg.k_tier1, self.cfg.k_tier2)
        return self._run_coda_and_heads(refined)

    def forward_tier1_and_tier2(
        self,
        planes: torch.Tensor,
        *,
        split_tier2_frac: float = 1.0,
    ) -> tuple[ModelOutput, ModelOutput]:
        """Run Tier-1 and (full or split-batch) Tier-2 in a single entry point."""
        t1, loop_state = self.forward_tier1(planes)
        t2 = self.forward_tier2(loop_state, tier1_out=t1, split_tier2_frac=split_tier2_frac)
        return t1, t2

    def forward_full(self, planes: torch.Tensor, k_loops: int | None = None) -> ModelOutput:
        """Single-call forward running prelude, k_loops (default k_tier2), coda, and heads."""
        steps = self.cfg.k_tier2 if k_loops is None else k_loops
        if steps < 0 or steps > self.cfg.k_tier2:
            raise ValueError(f"k_loops ({steps}) must be in [0, {self.cfg.k_tier2}]")
        x = self._run_prelude(planes)
        loop_state = self._run_loops(x, 0, steps)
        return self._run_coda_and_heads(loop_state)

    def forward(self, planes: torch.Tensor, k_loops: int | None = None) -> ModelOutput:
        return self.forward_full(planes, k_loops=k_loops)

    def set_fp8(self, enabled: bool) -> int:
        flag = bool(enabled)
        count = 0
        for root in (self.prelude, self.loop_blocks, self.coda):
            for mod in root.modules():
                if hasattr(mod, "use_fp8_linear"):
                    mod.use_fp8_linear = flag
                    count += 1
        return count


def _fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for byte in data:
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _export_tensor_name(raw_name: str) -> str:
    if raw_name.startswith("loop_blocks."):
        return "loop." + raw_name[len("loop_blocks.") :]
    if raw_name == "smolgen_weight_gen":
        return "smolgen.weight_gen"
    return raw_name


def read_finn_header_config(input_path: Path) -> LoopedSmolgenConfig:
    """Parse a 64-byte FINNWT01 v1 header into a LoopedSmolgenConfig."""
    with input_path.open("rb") as fh:
        raw = fh.read(FINN_HEADER_SIZE)
    if len(raw) < FINN_HEADER_SIZE or raw[:8] != FINN_MAGIC:
        raise ValueError(f"invalid FINNWT01 header in {input_path}")
    (
        version,
        d_model,
        n_heads,
        d_ff,
        n_prelude,
        n_loop_layers,
        k_tier1,
        k_tier2,
        n_coda,
        smolgen_hidden,
        smolgen_gen_sz,
        _quant_mode_id,
        _reserved,
        _n_records,
    ) = struct.unpack("<14I", raw[8:FINN_HEADER_SIZE])
    if version != FINN_FORMAT_VERSION:
        raise ValueError(f"unsupported FINNWT01 version {version} in {input_path}")
    return LoopedSmolgenConfig(
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_prelude=n_prelude,
        n_loop_layers=n_loop_layers,
        k_tier1=k_tier1,
        k_tier2=k_tier2,
        n_coda=n_coda,
        smolgen_hidden=smolgen_hidden,
        smolgen_gen_sz=smolgen_gen_sz,
    )


def export_finn_weights(
    model: LoopedSmolgenNet,
    output_path: Path,
    quant_mode: str = "int8",
    *,
    mlh_norm_scale: float | None = None,
    allow_drop_tier2_lora: bool = False,
) -> dict[str, int]:
    """Serialize LoopedSmolgenNet state_dict into 64-byte-aligned CRC32 FINNWT01 v1 binary format."""
    if quant_mode not in QUANT_MODE_IDS:
        raise ValueError(f"unsupported quant_mode {quant_mode!r}; choose from {sorted(QUANT_MODE_IDS)}")

    eff_mlh_scale = float(
        getattr(model, "mlh_norm_scale", 1.0) if mlh_norm_scale is None else mlh_norm_scale
    )
    if eff_mlh_scale <= 0.0:
        raise ValueError(f"mlh_norm_scale must be positive, got {eff_mlh_scale}")

    cfg = model.cfg
    if cfg.ffn_type != "swiglu":
        raise ValueError(
            f"FINNWT01 v1 export requires ffn_type='swiglu' for finn-gpu compatibility, "
            f"got {cfg.ffn_type!r}"
        )
    if cfg.tier2_lora_rank > 0 and not allow_drop_tier2_lora:
        raise ValueError(
            f"FINNWT01 v1 does not serialize depth-specific tier2_lora tensors "
            f"(tier2_lora_rank={cfg.tier2_lora_rank}); train with tier2_lora_rank=0, "
            f"distill into a rank-0 student, or pass allow_drop_tier2_lora=True to export "
            f"the shared trunk only"
        )

    records: list[tuple[str, int, tuple[int, ...], bytes]] = []
    quantized_count = 0

    with torch.no_grad():
        raw_state = model.state_dict()
        state: dict[str, torch.Tensor] = {}
        for raw_name, raw_tensor in raw_state.items():
            if raw_name.startswith("tier2_lora."):
                if not allow_drop_tier2_lora:
                    raise ValueError(f"unexpected tier2_lora tensor {raw_name!r} during FINNWT01 export")
                continue
            if raw_name.endswith(".w_gate_up.weight"):
                w_gate, w_up = raw_tensor.chunk(2, dim=0)
                prefix = raw_name[: -len("w_gate_up.weight")]
                state[f"{prefix}w_gate.weight"] = w_gate
                state[f"{prefix}w_up.weight"] = w_up
            else:
                state[raw_name] = raw_tensor
        for raw_name in sorted(state):
            tensor = state[raw_name].detach().to(device="cpu", dtype=torch.float32).contiguous()
            if abs(eff_mlh_scale - 1.0) > 1e-6 and raw_name in ("value_head.weight", "value_head.bias"):
                tensor = tensor.clone()
                tensor[4].mul_(eff_mlh_scale)
            shape = tuple(int(d) for d in tensor.shape)
            if len(shape) > 4:
                raise ValueError(f"tensor {raw_name!r} has {len(shape)} dims (max 4)")
            out_name = _export_tensor_name(raw_name)

            if quant_mode == "int8" and tensor.ndim == 2:
                max_abs = tensor.abs().amax(dim=1)
                scales = torch.where(max_abs > 0.0, max_abs / 127.0, torch.full_like(max_abs, 1e-8))
                q_int8 = torch.clamp(torch.round(tensor / scales.unsqueeze(1)), -127.0, 127.0).to(
                    torch.int8
                )
                q_bytes = q_int8.numpy().tobytes()
                s_bytes = scales.numpy().astype("<f4", copy=False).tobytes()
                records.append((out_name, DTYPE_I8, shape, q_bytes))
                records.append((f"{out_name}.scale", DTYPE_F32, (shape[0],), s_bytes))
                quantized_count += 1
            else:
                clamped = tensor.clamp(-65504.0, 65504.0)
                f16_bytes = clamped.numpy().astype("<f2").tobytes()
                records.append((out_name, DTYPE_F16, shape, f16_bytes))

    string_table = bytearray()
    name_spans: list[tuple[int, int]] = []
    for name, dtype, shape, payload in records:
        expected_bytes = math.prod(shape) * DTYPE_SIZES[dtype]
        if len(payload) != expected_bytes:
            raise ValueError(f"tensor {name!r} size {len(payload)} != expected {expected_bytes}")
        raw_utf8 = name.encode("utf-8")
        name_spans.append((len(string_table), len(raw_utf8)))
        string_table.extend(raw_utf8)

    meta_end = FINN_HEADER_SIZE + len(records) * FINN_ENTRY_SIZE + len(string_table)
    cursor = (meta_end + FINN_TENSOR_ALIGN - 1) & ~(FINN_TENSOR_ALIGN - 1)
    offsets: list[int] = []
    for _, _, _, payload in records:
        offsets.append(cursor)
        cursor = (cursor + len(payload) + FINN_TENSOR_ALIGN - 1) & ~(FINN_TENSOR_ALIGN - 1)

    out = bytearray()
    out.extend(FINN_MAGIC)
    out.extend(
        struct.pack(
            "<14I",
            FINN_FORMAT_VERSION,
            cfg.d_model,
            cfg.n_heads,
            cfg.d_ff,
            cfg.n_prelude,
            cfg.n_loop_layers,
            cfg.k_tier1,
            cfg.k_tier2,
            cfg.n_coda,
            cfg.smolgen_hidden,
            cfg.smolgen_gen_sz,
            QUANT_MODE_IDS[quant_mode],
            0,
            len(records),
        )
    )
    assert len(out) == FINN_HEADER_SIZE

    for idx, (name, dtype, shape, payload) in enumerate(records):
        shape4 = list(shape) + [0] * (4 - len(shape))
        name_off, name_len = name_spans[idx]
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        out.extend(
            struct.pack(
                "<Q6I2Q4I",
                _fnv1a_64(name.encode("utf-8")),
                dtype,
                len(shape),
                shape4[0],
                shape4[1],
                shape4[2],
                shape4[3],
                offsets[idx],
                len(payload),
                crc,
                name_off,
                name_len,
                0,
            )
        )

    out.extend(string_table)
    for idx, (_, _, _, payload) in enumerate(records):
        if len(out) < offsets[idx]:
            out.extend(b"\x00" * (offsets[idx] - len(out)))
        out.extend(payload)
    if len(out) < cursor:
        out.extend(b"\x00" * (cursor - len(out)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(out))

    unique_params = sum(p.numel() for p in set(model.parameters()))
    return {
        "tensors": len(records),
        "quantized_tensors": quantized_count,
        "bytes": len(out),
        "params": unique_params,
    }


def _import_tensor_name(exported_name: str) -> str:
    if exported_name.startswith("loop."):
        return "loop_blocks." + exported_name[len("loop.") :]
    if exported_name == "smolgen.weight_gen":
        return "smolgen_weight_gen"
    return exported_name


def load_finn_weights(
    model: LoopedSmolgenNet,
    input_path: Path,
    *,
    mlh_norm_scale: float | None = None,
) -> dict[str, int]:
    """Load and dequantize a FINNWT01 v1 binary into `model` with config, FNV1a, and CRC32 checks."""
    import numpy as np

    eff_mlh_scale = float(
        getattr(model, "mlh_norm_scale", 1.0) if mlh_norm_scale is None else mlh_norm_scale
    )
    if eff_mlh_scale <= 0.0:
        raise ValueError(f"mlh_norm_scale must be positive, got {eff_mlh_scale}")
    if model.cfg.ffn_type != "swiglu":
        raise ValueError(
            f"FINNWT01 v1 weights require ffn_type='swiglu', got {model.cfg.ffn_type!r}"
        )

    raw = input_path.read_bytes()
    if len(raw) < FINN_HEADER_SIZE or raw[:8] != FINN_MAGIC:
        raise ValueError(f"invalid FINNWT01 header in {input_path}")
    (
        version,
        d_model,
        n_heads,
        d_ff,
        n_prelude,
        n_loop_layers,
        k_tier1,
        k_tier2,
        n_coda,
        smolgen_hidden,
        smolgen_gen_sz,
        quant_mode_id,
        _reserved,
        n_records,
    ) = struct.unpack("<14I", raw[8:FINN_HEADER_SIZE])
    if version != FINN_FORMAT_VERSION:
        raise ValueError(f"unsupported FINNWT01 version {version} in {input_path}")
    cfg = model.cfg
    actual = (
        d_model,
        n_heads,
        d_ff,
        n_prelude,
        n_loop_layers,
        k_tier1,
        k_tier2,
        n_coda,
        smolgen_hidden,
        smolgen_gen_sz,
    )
    expected = (
        cfg.d_model,
        cfg.n_heads,
        cfg.d_ff,
        cfg.n_prelude,
        cfg.n_loop_layers,
        cfg.k_tier1,
        cfg.k_tier2,
        cfg.n_coda,
        cfg.smolgen_hidden,
        cfg.smolgen_gen_sz,
    )
    if actual != expected:
        raise ValueError(f"FINNWT01 config mismatch in {input_path}: file={actual} model={expected}")

    table_end = FINN_HEADER_SIZE + n_records * FINN_ENTRY_SIZE
    if len(raw) < table_end:
        raise ValueError(f"truncated FINNWT01 table in {input_path}")

    entries: dict[str, tuple[int, tuple[int, ...], bytes]] = {}
    for idx in range(n_records):
        off = FINN_HEADER_SIZE + idx * FINN_ENTRY_SIZE
        (
            name_hash,
            dtype,
            ndim,
            s0,
            s1,
            s2,
            s3,
            data_off,
            byte_len,
            crc,
            name_off,
            name_len,
            _pad,
        ) = struct.unpack("<Q6I2Q4I", raw[off : off + FINN_ENTRY_SIZE])
        name_bytes = raw[table_end + name_off : table_end + name_off + name_len]
        if _fnv1a_64(name_bytes) != name_hash:
            raise ValueError(f"FINNWT01 FNV1a hash mismatch at entry {idx} in {input_path}")
        name = name_bytes.decode("utf-8")
        payload = raw[data_off : data_off + byte_len]
        if len(payload) != byte_len or (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
            raise ValueError(f"FINNWT01 CRC32 mismatch for tensor {name!r} in {input_path}")
        shape = (s0, s1, s2, s3)[:ndim]
        entries[name] = (dtype, shape, payload)

    unfused: dict[str, torch.Tensor] = {}
    dequantized = 0
    for name, (dtype, shape, payload) in entries.items():
        if name.endswith(".scale"):
            continue
        if dtype == DTYPE_I8:
            scale_key = f"{name}.scale"
            if scale_key not in entries:
                raise ValueError(f"missing INT8 scale tensor {scale_key!r} in {input_path}")
            s_dtype, s_shape, s_payload = entries[scale_key]
            if s_dtype != DTYPE_F32 or s_shape != (shape[0],):
                raise ValueError(f"invalid scale tensor {scale_key!r} in {input_path}")
            q_arr = np.frombuffer(payload, dtype=np.int8).reshape(shape).astype(np.float32)
            s_arr = np.frombuffer(s_payload, dtype="<f4").reshape((shape[0], 1))
            arr = q_arr * s_arr
            dequantized += 1
        elif dtype == DTYPE_F16:
            arr = np.frombuffer(payload, dtype="<f2").reshape(shape).astype(np.float32)
        elif dtype == DTYPE_F32:
            arr = np.frombuffer(payload, dtype="<f4").reshape(shape).copy()
        else:
            raise ValueError(f"unsupported dtype {dtype} for tensor {name!r}")
        unfused[_import_tensor_name(name)] = torch.from_numpy(arr)

    state: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()
    for name, tensor in unfused.items():
        if name in consumed:
            continue
        if name.endswith(".w_gate.weight"):
            prefix = name[: -len("w_gate.weight")]
            up_key = f"{prefix}w_up.weight"
            if up_key not in unfused:
                raise ValueError(f"missing paired tensor {up_key!r} in {input_path}")
            state[f"{prefix}w_gate_up.weight"] = torch.cat((tensor, unfused[up_key]), dim=0)
            consumed.add(name)
            consumed.add(up_key)
        elif name.endswith(".w_up.weight"):
            continue
        else:
            state[name] = tensor

    if abs(eff_mlh_scale - 1.0) > 1e-6:
        inv_scale = 1.0 / eff_mlh_scale
        for key in ("value_head.weight", "value_head.bias"):
            if key in state:
                state[key] = state[key].clone()
                state[key][4].mul_(inv_scale)

    if model.cfg.tier2_lora_rank > 0:
        incompat = model.load_state_dict(state, strict=False)
        bad_missing = [k for k in incompat.missing_keys if not k.startswith("tier2_lora.")]
        if bad_missing or incompat.unexpected_keys:
            raise RuntimeError(
                f"FINNWT01 state mismatch for tier2_lora model: "
                f"missing={bad_missing} unexpected={incompat.unexpected_keys}"
            )
    else:
        model.load_state_dict(state, strict=True)
    return {
        "tensors": len(state),
        "dequantized_tensors": dequantized,
        "quant_mode_id": quant_mode_id,
    }


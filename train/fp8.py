"""Native PyTorch FP8 (E4M3) dynamic tensorwise linear ops via torch._scaled_mm.

Designed for Blackwell (sm_120) / Hopper (sm_90) Tensor Cores with zero external
dependencies and 100% standard nn.Linear state_dict compatibility.
"""

from __future__ import annotations

import torch

_FP8_E4M3_MAX = 448.0
_AMAX_EPS = 1e-12


def _quantize_fp8_e4m3_tensorwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor to float8_e4m3fn with dynamic FP32 per-tensor scale."""
    amax = x.abs().amax().float().clamp_min(_AMAX_EPS)
    scale = (amax / _FP8_E4M3_MAX).reshape(1)
    inv_scale = (_FP8_E4M3_MAX / amax).to(x.dtype)
    x_fp8 = (x * inv_scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return x_fp8, scale


class _FP8MatmulFn(torch.autograd.Function):
    """Dynamic tensorwise E4M3 FP8 matmul: Y = X @ W^T with full-precision accumulation."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        x_c = x_2d.contiguous()
        w_c = weight.contiguous()
        x_fp8, sx = _quantize_fp8_e4m3_tensorwise(x_c)
        w_fp8, sw = _quantize_fp8_e4m3_tensorwise(w_c)

        # Keep full FP32 accumulation (equal throughput to fast-accum on Blackwell sm_120).
        y = torch._scaled_mm(
            x_fp8,
            w_fp8.t(),
            scale_a=sx,
            scale_b=sw,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
        )
        ctx.save_for_backward(x_fp8, sx, w_fp8, sw)
        ctx.weight_dtype = weight.dtype
        ctx.x_dtype = x_2d.dtype
        return y

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        grad_y: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        x_fp8, sx, w_fp8, sw = ctx.saved_tensors
        dy_c = grad_y.contiguous()
        dy_fp8, sdy = _quantize_fp8_e4m3_tensorwise(dy_c)

        grad_x: torch.Tensor | None = None
        grad_w: torch.Tensor | None = None

        if ctx.needs_input_grad[0]:
            w_col = w_fp8.t().contiguous().t()
            grad_x = torch._scaled_mm(
                dy_fp8,
                w_col,
                scale_a=sdy,
                scale_b=sw,
                out_dtype=torch.bfloat16,
                use_fast_accum=False,
            )
            if grad_x.dtype != ctx.x_dtype:
                grad_x = grad_x.to(ctx.x_dtype)

        if ctx.needs_input_grad[1]:
            dy_t = dy_fp8.t().contiguous()
            x_col = x_fp8.t().contiguous().t()
            grad_w = torch._scaled_mm(
                dy_t,
                x_col,
                scale_a=sdy,
                scale_b=sx,
                out_dtype=torch.bfloat16,
                use_fast_accum=False,
            )
            if grad_w.dtype != ctx.weight_dtype:
                grad_w = grad_w.to(ctx.weight_dtype)

        return grad_x, grad_w


def fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply dynamic tensorwise FP8 E4M3 linear transformation with BF16 output."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    y_2d = _FP8MatmulFn.apply(x_2d, weight)
    y = y_2d.reshape(*orig_shape[:-1], weight.shape[0])
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y


def can_use_fp8_linear(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Return True when inputs satisfy CUDA FP8 _scaled_mm alignment constraints."""
    if not x.is_cuda:
        return False
    n_out, k_in = weight.shape
    m_rows = x.numel() // max(k_in, 1)
    return (m_rows % 16 == 0) and (k_in % 16 == 0) and (n_out % 16 == 0)

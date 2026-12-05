"""Cross-family single-pass uncentered RMSNorm (`x * weight.float()`) for frozen final norms.

Matches upstream uncentered norms (e.g. `MuseGlimmerRMSNorm`, NOT centered `1 + weight`), saving only BF16 `x`
and FP32 `rstd` with strict unit-column-stride checks and explicit uncentered-class dispatch allowlisting.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_SINGLE_PASS_HIDDEN = 8192
_UNCENTERED_RMSNORM_CLASS_NAMES = frozenset(
    {
        "MuseGlimmerRMSNorm",
        "LlamaRMSNorm",
        "Qwen2RMSNorm",
        "Qwen3RMSNorm",
        "MistralRMSNorm",
        "RMSNorm",
    }
)


def _single_pass_block(hidden: int) -> int:
    return max(64, triton.next_power_of_2(hidden))


def _ensure_unit_col_stride_2d(tensor: torch.Tensor, hidden: int) -> torch.Tensor:
    """Return a 2D ``[rows, hidden]`` view/tensor guaranteed to have unit inner column stride (``stride(-1) == 1``)."""
    t_2d = tensor.reshape(-1, hidden)
    if t_2d.stride(-1) != 1 or (t_2d.shape[0] > 1 and t_2d.stride(0) < hidden):
        t_2d = t_2d.contiguous()
    return t_2d


@triton.jit
def _uncentered_rmsnorm_fwd_1pass(
    x_ptr, w_ptr, out_ptr, rstd_ptr, stride_x, stride_out, hidden, eps, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (x * rstd) * w
    tl.store(out_ptr + row * stride_out + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _uncentered_rmsnorm_bwd_dx_1pass(
    dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, stride_dy, stride_x, stride_dx, hidden, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    m = dy * w
    dot = tl.sum(m * x, axis=0)
    dx = rstd * (m - (dot / hidden) * (rstd * rstd) * x)
    tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _FrozenUncenteredRMSNormFn(torch.autograd.Function):
    """Autograd wrapper for frozen-weight uncentered ``RMSNorm`` (``x * w``) saving only ``(x, rstd)``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        hidden = int(orig_shape[-1])
        x_2d = _ensure_unit_col_stride_2d(x, hidden)
        w_1d = weight.reshape(hidden)
        if w_1d.stride(0) != 1:
            w_1d = w_1d.contiguous()
        rows = int(x_2d.shape[0])
        # Explicit contiguous output layout (never empty_like, which can inherit unusual strides).
        out_2d = torch.empty((rows, hidden), device=x.device, dtype=x.dtype)
        rstd = torch.empty((rows,), device=x.device, dtype=torch.float32)
        if rows == 0:
            ctx.save_for_backward(x_2d, w_1d, rstd)
            ctx.orig_shape = orig_shape
            return out_2d.view(orig_shape)
        if x.device.type == "cuda" and hidden <= _MAX_SINGLE_PASS_HIDDEN:
            _uncentered_rmsnorm_fwd_1pass[(rows,)](
                x_2d,
                w_1d,
                out_2d,
                rstd,
                x_2d.stride(0),
                out_2d.stride(0),
                hidden,
                float(eps),
                BLOCK=_single_pass_block(hidden),
                num_warps=8,
            )
        else:
            xf = x_2d.float()
            rstd = torch.pow(xf.pow(2).mean(-1) + eps, -0.5)
            out_2d.copy_((xf * rstd.unsqueeze(-1) * w_1d.float()).to(x.dtype))
        ctx.save_for_backward(x_2d, w_1d, rstd)
        ctx.orig_shape = orig_shape
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_1d, rstd = ctx.saved_tensors
        hidden = int(x_2d.shape[-1])
        dy_2d = _ensure_unit_col_stride_2d(grad_out, hidden)
        rows = int(x_2d.shape[0])
        dx_2d = torch.empty((rows, hidden), device=x_2d.device, dtype=x_2d.dtype)
        if rows == 0:
            return dx_2d.view(ctx.orig_shape), None, None
        if x_2d.device.type == "cuda" and hidden <= _MAX_SINGLE_PASS_HIDDEN:
            _uncentered_rmsnorm_bwd_dx_1pass[(rows,)](
                dy_2d,
                x_2d,
                w_1d,
                rstd,
                dx_2d,
                dy_2d.stride(0),
                x_2d.stride(0),
                dx_2d.stride(0),
                hidden,
                BLOCK=_single_pass_block(hidden),
                num_warps=8,
            )
        else:
            xf = x_2d.float()
            m = dy_2d.float() * w_1d.float()
            dot = (m * xf).mean(-1, keepdim=True)
            rs = rstd.unsqueeze(-1)
            dx_2d.copy_((rs * (m - dot * (rs * rs) * xf)).to(x_2d.dtype))
        return dx_2d.view(ctx.orig_shape), None, None


def is_supported_uncentered_rmsnorm(norm_module: torch.nn.Module, *, trusted_uncentered: bool = False) -> bool:
    """Return True strictly for known uncentered frozen-weight RMSNorm modules (never centered or LayerNorm)."""
    if not trusted_uncentered and type(norm_module).__name__ not in _UNCENTERED_RMSNORM_CLASS_NAMES:
        return False
    if getattr(norm_module, "bias", None) is not None:
        return False
    if getattr(norm_module, "with_scale", True) is False:
        return False
    weight = getattr(norm_module, "weight", None)
    eps = getattr(norm_module, "eps", None)
    if eps is None:
        eps = getattr(norm_module, "variance_epsilon", None)
    return weight is not None and eps is not None and not weight.requires_grad


def frozen_uncentered_rmsnorm(
    x: torch.Tensor, norm_module: torch.nn.Module, *, trusted_uncentered: bool = False
) -> torch.Tensor:
    """Apply fused single-pass uncentered RMSNorm for supported frozen norms; otherwise delegate eagerly."""
    if not is_supported_uncentered_rmsnorm(norm_module, trusted_uncentered=trusted_uncentered):
        return norm_module(x)
    eps = getattr(norm_module, "eps", None)
    if eps is None:
        eps = norm_module.variance_epsilon
    return _FrozenUncenteredRMSNormFn.apply(x, norm_module.weight, float(eps))

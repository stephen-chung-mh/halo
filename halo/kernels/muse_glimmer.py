"""Triton kernels for Muse Glimmer's decoder layers: register-resident centered ``1 + w`` sandwich RMSNorms with
residual fusion, native ``[B, S, H, D]`` weightless Q/K norm + scale + conditional RoPE with zero-save inverse-RoPE
backward, post-attention sigmoid gating, and in-place SwiGLU backward with recomputed activation."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.fused_glu import GluCombine, _glu_forward
from halo.kernels.masked_lora import cpu_philox_mask, drop_threshold_u32, fmix32

_MAX_SINGLE_PASS_HIDDEN = 8192
_ELEM_BLOCK = 2048
_DROP_BLOCK = 4096
_QK_BLOCK_H = 4
_blackwell_device_cache: dict[int, bool] = {}
_device_sm_count_cache: dict[int, int] = {}


def _is_blackwell(device: torch.device) -> bool:
    """Return True on Blackwell+ (sm_100+) GPUs where tcgen05 cuBLAS outruns non-TMA Triton tl.dot epilogues."""
    if device.type != "cuda":
        return False
    idx = 0 if device.index is None else int(device.index)
    cached = _blackwell_device_cache.get(idx)
    if cached is not None:
        return cached
    is_bw = torch.cuda.get_device_capability(device)[0] >= 10
    _blackwell_device_cache[idx] = is_bw
    return is_bw


def _device_num_sms(device: torch.device) -> int:
    idx = 0 if device.index is None else int(device.index)
    cached = _device_sm_count_cache.get(idx)
    if cached is not None:
        return cached
    sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    _device_sm_count_cache[idx] = sms
    return sms


def _tma_scratch_alloc(size: int, _align: int, _stream):
    return torch.empty(size, dtype=torch.int8, device="cuda")


def _tma_available() -> bool:
    return hasattr(tl, "make_tensor_descriptor") and hasattr(triton, "set_allocator")


def _ensure_tma_allocator() -> None:
    """Register the Triton TMA global-scratch allocator on the active thread (including PyTorch autograd workers)."""
    triton.set_allocator(_tma_scratch_alloc)


def _single_pass_block(hidden: int) -> int:
    return max(64, triton.next_power_of_2(hidden))


# ---------------------------------------------------------------------------
# 1. Centered (1 + w) RMSNorm & Sandwich Residual-Norm Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _centered_rmsnorm_fwd_1pass(
    x_ptr, w_ptr, out_ptr, rstd_ptr, stride_x, stride_out, hidden, eps, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (x * rstd) * (1.0 + w)
    tl.store(out_ptr + row * stride_out + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["base_row", "thresh_u32", "drop_scale", "drop_seed"])
def _centered_rmsnorm_fwd_with_rstd_1pass(
    x_ptr,
    w_ptr,
    rstd_ptr,
    out_ptr,
    stride_x,
    stride_out,
    hidden,
    base_row,
    thresh_u32,
    drop_scale,
    drop_seed,
    HAS_DROPOUT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    rstd = tl.load(rstd_ptr + row)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y_dt = ((x * rstd) * (1.0 + w)).to(out_ptr.dtype.element_ty)
    if HAS_DROPOUT:
        lin = ((base_row + row) * hidden + cols).to(tl.uint32)
        keep = fmix32(lin ^ drop_seed.to(tl.uint32)) >= thresh_u32.to(tl.uint32)
        y_dt = tl.where(keep, y_dt.to(tl.float32) * drop_scale, 0.0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + cols, y_dt, mask=mask)


@triton.jit(do_not_specialize=["dy_base_row", "dy_thresh_u32", "dy_drop_scale", "dy_drop_seed"])
def _centered_rmsnorm_bwd_dx_1pass(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    add_ptr,
    residual_ptr,
    dy_add_ptr,
    dx_ptr,
    stride_dy,
    stride_x,
    stride_add,
    stride_residual,
    stride_dy_add,
    stride_dx,
    hidden,
    dy_base_row,
    dy_thresh_u32,
    dy_drop_scale,
    dy_drop_seed,
    HAS_ADD: tl.constexpr,
    FROM_RESIDUAL: tl.constexpr,
    HAS_DY_ADD: tl.constexpr,
    DY_ADD_DROP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    rstd = tl.load(rstd_ptr + row)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_DY_ADD:
        da = tl.load(dy_add_ptr + row * stride_dy_add + cols, mask=mask, other=0.0).to(tl.float32)
        if DY_ADD_DROP:
            lin = ((dy_base_row + row) * hidden + cols).to(tl.uint32)
            keep = fmix32(lin ^ dy_drop_seed.to(tl.uint32)) >= dy_thresh_u32.to(tl.uint32)
            da = tl.where(keep, da * dy_drop_scale, 0.0)
        dy = (dy + da).to(dy_ptr.dtype.element_ty).to(tl.float32)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dy_w = dy * (1.0 + w)
    if FROM_RESIDUAL:
        mid = tl.load(residual_ptr + row * stride_residual + cols, mask=mask, other=0.0).to(tl.float32)
        u = (x - mid) / tl.where(mask, 1.0 + w, 1.0)
        u = u * tl.rsqrt(tl.maximum(tl.sum(u * u, axis=0) / hidden, 1.0))
        dx = rstd * (dy_w - u * (tl.sum(dy_w * u, axis=0) / hidden))
    else:
        coeff = rstd * rstd * rstd * (tl.sum(dy_w * x, axis=0) / hidden)
        dx = dy_w * rstd - x * coeff
    if HAS_ADD:
        dx = dx + tl.load(add_ptr + row * stride_add + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _post_norm_res_fwd_1pass(
    res_ptr, y_ptr, w_ptr, out_ptr, rstd_ptr, stride_res, stride_y, stride_out, hidden, eps, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    y = tl.load(y_ptr + row * stride_y + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(y * y, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = ((y * rstd) * (1.0 + w)).to(out_ptr.dtype.element_ty).to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_out + cols, (res + normed).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["base_row", "thresh_u32", "drop_scale", "drop_seed"])
def _post_norm_res_pre_norm_fwd_1pass(
    res_ptr,
    y_ptr,
    w_post_ptr,
    w_pre_ptr,
    x_mid_ptr,
    h_next_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    stride_row,
    stride_h_next,
    hidden,
    eps_post,
    eps_pre,
    base_row,
    thresh_u32,
    drop_scale,
    drop_seed,
    USE_SAVED_RSTD: tl.constexpr,
    WRITE_X_MID: tl.constexpr,
    WRITE_H_NEXT: tl.constexpr,
    HAS_DROPOUT_NEXT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    off = row * stride_row + cols
    y = tl.load(y_ptr + off, mask=mask, other=0.0).to(tl.float32)
    if USE_SAVED_RSTD:
        rstd_post = tl.load(rstd_post_ptr + row)
    else:
        rstd_post = tl.rsqrt(tl.sum(y * y, axis=0) / hidden + eps_post)
        tl.store(rstd_post_ptr + row, rstd_post)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out_dt = x_mid_ptr.dtype.element_ty
    normed = ((y * rstd_post) * (1.0 + w_post)).to(out_dt).to(tl.float32)
    res = tl.load(res_ptr + off, mask=mask, other=0.0).to(tl.float32)
    x_mid_dt = (res + normed).to(out_dt)
    if WRITE_X_MID:
        tl.store(x_mid_ptr + off, x_mid_dt, mask=mask)
    if WRITE_H_NEXT:
        x_mid = x_mid_dt.to(tl.float32)
        if USE_SAVED_RSTD:
            rstd_pre = tl.load(rstd_pre_ptr + row)
        else:
            rstd_pre = tl.rsqrt(tl.sum(x_mid * x_mid, axis=0) / hidden + eps_pre)
            tl.store(rstd_pre_ptr + row, rstd_pre)
        w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        h_next_dt = ((x_mid * rstd_pre) * (1.0 + w_pre)).to(h_next_ptr.dtype.element_ty)
        if HAS_DROPOUT_NEXT:
            lin = ((base_row + row) * hidden + cols).to(tl.uint32)
            keep = fmix32(lin ^ drop_seed.to(tl.uint32)) >= thresh_u32.to(tl.uint32)
            h_next_dt = tl.where(keep, h_next_dt.to(tl.float32) * drop_scale, 0.0).to(h_next_ptr.dtype.element_ty)
        tl.store(h_next_ptr + row * stride_h_next + cols, h_next_dt, mask=mask)


@triton.jit
def _sandwich_bwd_1pass(
    dh2_ptr,
    dx_res_ptr,
    x_mid_ptr,
    y_o_ptr,
    w_pre_ptr,
    rstd_pre_ptr,
    w_post_ptr,
    rstd_post_ptr,
    dx_mid_out_ptr,
    dy_o_out_ptr,
    stride_row,
    hidden,
    BLOCK: tl.constexpr,
):
    """Fused backward for ``x_mid = x_in + post_norm(y_o); h2 = pre_norm(x_mid)``."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    off = row * stride_row + cols

    rstd_pre = tl.load(rstd_pre_ptr + row)
    dh2 = tl.load(dh2_ptr + off, mask=mask, other=0.0).to(tl.float32)
    x_mid = tl.load(x_mid_ptr + off, mask=mask, other=0.0).to(tl.float32)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dh2_w = dh2 * (1.0 + w_pre)
    coeff_pre = rstd_pre * rstd_pre * rstd_pre * (tl.sum(dh2_w * x_mid, axis=0) / hidden)
    dx_from_h2 = (dh2_w * rstd_pre - x_mid * coeff_pre).to(dx_mid_out_ptr.dtype.element_ty).to(tl.float32)

    dx_res = tl.load(dx_res_ptr + off, mask=mask, other=0.0).to(tl.float32)
    dx_mid_dt = (dx_res + dx_from_h2).to(dx_mid_out_ptr.dtype.element_ty)
    tl.store(dx_mid_out_ptr + off, dx_mid_dt, mask=mask)

    dx_mid = dx_mid_dt.to(tl.float32)
    rstd_post = tl.load(rstd_post_ptr + row)
    y_o = tl.load(y_o_ptr + off, mask=mask, other=0.0).to(tl.float32)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dx_mid_w = dx_mid * (1.0 + w_post)
    coeff_post = rstd_post * rstd_post * rstd_post * (tl.sum(dx_mid_w * y_o, axis=0) / hidden)
    dy_o = dx_mid_w * rstd_post - y_o * coeff_post
    tl.store(dy_o_out_ptr + off, dy_o.to(dy_o_out_ptr.dtype.element_ty), mask=mask)


def centered_rmsnorm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(y, rstd)`` for ``y = ((x * rstd) * (1 + w)).to(x.dtype)`` over ``[T, H]``."""
    rows, hidden = x.shape
    if x.is_cuda and hidden <= _MAX_SINGLE_PASS_HIDDEN:
        dst = torch.empty_like(x) if out is None else out
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        _centered_rmsnorm_fwd_1pass[(rows,)](
            x, weight, dst, rstd, x.stride(0), dst.stride(0), hidden, eps, BLOCK=_single_pass_block(hidden), num_warps=8
        )
        return dst, rstd
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1) + eps)
    res = (xf * rstd.unsqueeze(-1) * (1.0 + weight.float())).to(x.dtype)
    if out is not None:
        out.copy_(res)
        return out, rstd
    return res, rstd


def centered_rmsnorm_recompute(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    *,
    drop_p: float = 0.0,
    drop_seed: int = 0,
    base_row: int = 0,
) -> torch.Tensor:
    """Recompute ``y`` from saved ``x`` and ``rstd`` with zero reduction and optional fused Philox dropout."""
    rows, hidden = x.shape
    has_drop = drop_p > 0.0
    if x.is_cuda and hidden <= _MAX_SINGLE_PASS_HIDDEN:
        out = torch.empty_like(x)
        _centered_rmsnorm_fwd_with_rstd_1pass[(rows,)](
            x,
            weight,
            rstd,
            out,
            x.stride(0),
            out.stride(0),
            hidden,
            int(base_row),
            drop_threshold_u32(drop_p),
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            int(drop_seed) & 0x7FFFFFFF,
            HAS_DROPOUT=has_drop,
            BLOCK=_single_pass_block(hidden),
            num_warps=8,
        )
        return out
    out = (x.float() * rstd.unsqueeze(-1) * (1.0 + weight.float())).to(x.dtype)
    if has_drop:
        stateless_dropout_(out, drop_p, drop_seed, base_row=base_row)
    return out


def centered_rmsnorm_bwd_dx(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    add_to: torch.Tensor | None = None,
    *,
    residual: torch.Tensor | None = None,
    dy_add: torch.Tensor | None = None,
    dy_add_drop_p: float = 0.0,
    dy_add_seed: int = 0,
    dy_add_base_row: int = 0,
) -> torch.Tensor:
    """Centered RMSNorm input gradient, optionally fusing ``dy += stateless_dropout(dy_add)``."""
    rows, hidden = x.shape
    has_dy_add = dy_add is not None
    dy_add_drop = has_dy_add and dy_add_drop_p > 0.0
    if x.is_cuda and hidden <= _MAX_SINGLE_PASS_HIDDEN:
        if residual is not None:
            x, dy, residual = x.contiguous(), dy.contiguous(), residual.contiguous()
        dx = torch.empty_like(x)
        has_add = add_to is not None
        add_arg = add_to if has_add else x
        residual_arg = residual if residual is not None else x
        dy_add_arg = dy_add if has_dy_add else x
        _centered_rmsnorm_bwd_dx_1pass[(rows,)](
            dy,
            x,
            weight.contiguous(),
            rstd.contiguous(),
            add_arg,
            residual_arg,
            dy_add_arg,
            dx,
            dy.stride(0),
            x.stride(0),
            add_arg.stride(0),
            residual_arg.stride(0),
            dy_add_arg.stride(0),
            dx.stride(0),
            hidden,
            int(dy_add_base_row),
            drop_threshold_u32(dy_add_drop_p) if dy_add_drop else 0,
            float(1.0 / (1.0 - dy_add_drop_p)) if dy_add_drop else 1.0,
            int(dy_add_seed) & 0x7FFFFFFF,
            HAS_ADD=has_add,
            FROM_RESIDUAL=residual is not None,
            HAS_DY_ADD=has_dy_add,
            DY_ADD_DROP=dy_add_drop,
            BLOCK=_single_pass_block(hidden),
            num_warps=8,
        )
        return dx
    dy_eff = dy
    if has_dy_add:
        dy_eff = dy.clone()
        stateless_dropout_add_(dy_eff, dy_add, dy_add_drop_p, dy_add_seed, base_row=dy_add_base_row)
    xf = x.float()
    scale = 1.0 + weight.float()
    dy_w = dy_eff.float() * scale
    if residual is not None:
        u = (xf - residual.float()) / scale
        u = u * u.square().mean(-1, keepdim=True).clamp_min(1.0).rsqrt()
        dx = (rstd.unsqueeze(-1) * (dy_w - u * (dy_w * u).mean(-1, keepdim=True))).to(x.dtype)
    else:
        coeff = (rstd * rstd * rstd * (dy_w * xf).mean(-1)).unsqueeze(-1)
        dx = (dy_w * rstd.unsqueeze(-1) - xf * coeff).to(x.dtype)
    return dx if add_to is None else add_to + dx


def fused_post_norm_res_fwd(
    residual: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(residual + centered_rmsnorm(y, weight, eps), rstd)`` in one register-resident pass."""
    rows, hidden = y.shape
    if y.is_cuda and hidden <= _MAX_SINGLE_PASS_HIDDEN:
        out = torch.empty_like(y)
        rstd = torch.empty(rows, device=y.device, dtype=torch.float32)
        _post_norm_res_fwd_1pass[(rows,)](
            residual,
            y,
            weight.contiguous(),
            out,
            rstd,
            residual.stride(0),
            y.stride(0),
            out.stride(0),
            hidden,
            eps,
            BLOCK=_single_pass_block(hidden),
            num_warps=8,
        )
        return out, rstd
    normed, rstd = centered_rmsnorm_fwd(y, weight, eps)
    return residual + normed, rstd


def fused_post_norm_res_pre_norm_fwd(
    residual: torch.Tensor,
    y: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
    *,
    write_x_mid: bool = True,
    x_mid_out: torch.Tensor | None = None,
    h_next_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(x_mid_or_None, h_next, rstd_post, rstd_pre)`` in one register-resident pass."""
    rows, hidden = y.shape
    if y.is_cuda and hidden <= _MAX_SINGLE_PASS_HIDDEN:
        x_mid = (torch.empty_like(y) if x_mid_out is None else x_mid_out) if write_x_mid else y
        h_next = torch.empty_like(y) if h_next_out is None else h_next_out
        rstd_post = torch.empty(rows, device=y.device, dtype=torch.float32)
        rstd_pre = torch.empty(rows, device=y.device, dtype=torch.float32)
        _post_norm_res_pre_norm_fwd_1pass[(rows,)](
            residual,
            y,
            w_post,
            w_pre,
            x_mid,
            h_next,
            rstd_post,
            rstd_pre,
            y.stride(0),
            h_next.stride(0),
            hidden,
            eps_post,
            eps_pre,
            0,
            0,
            1.0,
            0,
            USE_SAVED_RSTD=False,
            WRITE_X_MID=write_x_mid,
            WRITE_H_NEXT=True,
            HAS_DROPOUT_NEXT=False,
            BLOCK=_single_pass_block(hidden),
            num_warps=8,
        )
        return (x_mid if write_x_mid else None), h_next, rstd_post, rstd_pre
    x_mid, rstd_post = fused_post_norm_res_fwd(residual, y, w_post, eps_post)
    if write_x_mid and x_mid_out is not None:
        x_mid_out.copy_(x_mid)
        x_mid = x_mid_out
    h_next, rstd_pre = centered_rmsnorm_fwd(x_mid, w_pre, eps_pre, out=h_next_out)
    return (x_mid if write_x_mid else None), h_next, rstd_post, rstd_pre


def fused_post_norm_res_pre_norm_recompute(
    residual: torch.Tensor,
    y: torch.Tensor,
    w_post: torch.Tensor,
    rstd_post: torch.Tensor,
    w_pre: torch.Tensor,
    rstd_pre: torch.Tensor,
    *,
    write_h_next: bool = True,
    drop_p: float = 0.0,
    drop_seed: int = 0,
    base_row: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Recompute ``(x_mid, h_next_or_None)`` from saved ``residual``, ``y`` and ``rstd`` pair with zero reductions."""
    rows, hidden = y.shape
    has_drop = write_h_next and drop_p > 0.0
    if y.is_cuda and hidden <= _MAX_SINGLE_PASS_HIDDEN:
        x_mid = torch.empty_like(y)
        h_next = torch.empty_like(y) if write_h_next else x_mid
        _post_norm_res_pre_norm_fwd_1pass[(rows,)](
            residual,
            y,
            w_post,
            w_pre,
            x_mid,
            h_next,
            rstd_post,
            rstd_pre,
            y.stride(0),
            h_next.stride(0),
            hidden,
            0.0,
            0.0,
            int(base_row),
            drop_threshold_u32(drop_p),
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            int(drop_seed) & 0x7FFFFFFF,
            USE_SAVED_RSTD=True,
            WRITE_X_MID=True,
            WRITE_H_NEXT=write_h_next,
            HAS_DROPOUT_NEXT=has_drop,
            BLOCK=_single_pass_block(hidden),
            num_warps=8,
        )
        return x_mid, (h_next if write_h_next else None)
    x_mid = residual + centered_rmsnorm_recompute(y, w_post, rstd_post)
    if not write_h_next:
        return x_mid, None
    h_next = centered_rmsnorm_recompute(x_mid, w_pre, rstd_pre, drop_p=drop_p, drop_seed=drop_seed, base_row=base_row)
    return x_mid, h_next


def fused_sandwich_bwd(
    dh2: torch.Tensor,
    dx_res: torch.Tensor,
    x_mid: torch.Tensor,
    y_o: torch.Tensor,
    w_pre: torch.Tensor,
    rstd_pre: torch.Tensor,
    w_post: torch.Tensor,
    rstd_post: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(dx_mid, dy_o)`` for ``x_mid = x_in + post_norm(y_o); h2 = pre_norm(x_mid)`` in one pass."""
    rows, hidden = y_o.shape
    if y_o.is_cuda and hidden <= _MAX_SINGLE_PASS_HIDDEN:
        dx_mid = torch.empty_like(y_o)
        dy_o = torch.empty_like(y_o)
        _sandwich_bwd_1pass[(rows,)](
            dh2,
            dx_res,
            x_mid,
            y_o,
            w_pre,
            rstd_pre,
            w_post,
            rstd_post,
            dx_mid,
            dy_o,
            y_o.stride(0),
            hidden,
            BLOCK=_single_pass_block(hidden),
            num_warps=8,
        )
        return dx_mid, dy_o
    dx_mid = centered_rmsnorm_bwd_dx(dh2, x_mid, w_pre, rstd_pre, add_to=dx_res)
    dy_o = centered_rmsnorm_bwd_dx(dx_mid, y_o, w_post, rstd_post)
    return dx_mid, dy_o


# ---------------------------------------------------------------------------
# 2. Pre-Attention Fused Q/K Weightless RMSNorm + Scale + Conditional RoPE
# ---------------------------------------------------------------------------


@triton.jit
def _qkv_qk_norm_scale_rope_fwd_kernel(
    qkvg_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    stride_qkvg,
    cos_stride_b,
    cos_stride_s,
    seq_len,
    n_q_heads,
    n_kv_heads,
    q_blocks,
    kv_blocks,
    qk_eps,
    qk_scale,
    HAS_ROPE: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    d = 2 * HALF_D
    idx = tl.arange(0, HALF_D)[None, :]
    h_offs = tl.arange(0, BLOCK_H)
    q_cols = n_q_heads * d
    k_cols = n_kv_heads * d

    if blk < q_blocks:
        heads = blk * BLOCK_H + h_offs
        h_mask_1d = heads < n_q_heads
        h_mask = h_mask_1d[:, None]
        base = tok * stride_qkvg + heads[:, None] * d
        x1 = tl.load(qkvg_ptr + base + idx, mask=h_mask, other=0.0).to(tl.float32)
        x2 = tl.load(qkvg_ptr + base + HALF_D + idx, mask=h_mask, other=0.0).to(tl.float32)
        ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / d + qk_eps
        rstd = tl.rsqrt(ms)
        tl.store(q_rstd_ptr + tok * n_q_heads + heads, rstd, mask=h_mask_1d)
        scale_vec = (rstd * qk_scale)[:, None]
        u1 = x1 * scale_vec
        u2 = x2 * scale_vec
        if HAS_ROPE:
            b = tok // seq_len
            s = tok % seq_len
            c_off = b * cos_stride_b + s * cos_stride_s + idx
            c = tl.load(cos_ptr + c_off).to(tl.float32)
            sn = tl.load(sin_ptr + c_off).to(tl.float32)
            y1 = u1 * c - u2 * sn
            y2 = u2 * c + u1 * sn
        else:
            y1, y2 = u1, u2
        out_base = (tok * n_q_heads + heads[:, None]) * d
        tl.store(q_out_ptr + out_base + idx, y1.to(q_out_ptr.dtype.element_ty), mask=h_mask)
        tl.store(q_out_ptr + out_base + HALF_D + idx, y2.to(q_out_ptr.dtype.element_ty), mask=h_mask)
    elif blk < q_blocks + kv_blocks:
        kh = (blk - q_blocks) * BLOCK_H + h_offs
        h_mask_1d = kh < n_kv_heads
        h_mask = h_mask_1d[:, None]
        base = tok * stride_qkvg + q_cols + kh[:, None] * d
        x1 = tl.load(qkvg_ptr + base + idx, mask=h_mask, other=0.0).to(tl.float32)
        x2 = tl.load(qkvg_ptr + base + HALF_D + idx, mask=h_mask, other=0.0).to(tl.float32)
        ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / d + qk_eps
        rstd = tl.rsqrt(ms)
        tl.store(k_rstd_ptr + tok * n_kv_heads + kh, rstd, mask=h_mask_1d)
        rstd_col = rstd[:, None]
        u1 = x1 * rstd_col
        u2 = x2 * rstd_col
        if HAS_ROPE:
            b = tok // seq_len
            s = tok % seq_len
            c_off = b * cos_stride_b + s * cos_stride_s + idx
            c = tl.load(cos_ptr + c_off).to(tl.float32)
            sn = tl.load(sin_ptr + c_off).to(tl.float32)
            y1 = u1 * c - u2 * sn
            y2 = u2 * c + u1 * sn
        else:
            y1, y2 = u1, u2
        out_base = (tok * n_kv_heads + kh[:, None]) * d
        tl.store(k_out_ptr + out_base + idx, y1.to(k_out_ptr.dtype.element_ty), mask=h_mask)
        tl.store(k_out_ptr + out_base + HALF_D + idx, y2.to(k_out_ptr.dtype.element_ty), mask=h_mask)
    else:
        vh = (blk - q_blocks - kv_blocks) * BLOCK_H + h_offs
        h_mask = (vh < n_kv_heads)[:, None]
        base = tok * stride_qkvg + q_cols + k_cols + vh[:, None] * d
        v1 = tl.load(qkvg_ptr + base + idx, mask=h_mask, other=0.0)
        v2 = tl.load(qkvg_ptr + base + HALF_D + idx, mask=h_mask, other=0.0)
        out_base = (tok * n_kv_heads + vh[:, None]) * d
        tl.store(v_out_ptr + out_base + idx, v1, mask=h_mask)
        tl.store(v_out_ptr + out_base + HALF_D + idx, v2, mask=h_mask)


@triton.jit
def _qkv_qk_norm_scale_rope_bwd_kernel(
    dq_rot_ptr,
    dk_rot_ptr,
    dv_out_ptr,
    q_rot_ptr,
    k_rot_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    cos_ptr,
    sin_ptr,
    dqkvg_ptr,
    stride_dqkvg,
    cos_stride_b,
    cos_stride_s,
    seq_len,
    n_q_heads,
    n_kv_heads,
    q_blocks,
    kv_blocks,
    qk_scale,
    inv_qk_scale,
    HAS_ROPE: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    d = 2 * HALF_D
    idx = tl.arange(0, HALF_D)[None, :]
    h_offs = tl.arange(0, BLOCK_H)
    q_cols = n_q_heads * d
    k_cols = n_kv_heads * d

    if blk < q_blocks:
        heads = blk * BLOCK_H + h_offs
        h_mask_1d = heads < n_q_heads
        h_mask = h_mask_1d[:, None]
        in_base = (tok * n_q_heads + heads[:, None]) * d
        dy1 = tl.load(dq_rot_ptr + in_base + idx, mask=h_mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dq_rot_ptr + in_base + HALF_D + idx, mask=h_mask, other=0.0).to(tl.float32)
        y1 = tl.load(q_rot_ptr + in_base + idx, mask=h_mask, other=0.0).to(tl.float32)
        y2 = tl.load(q_rot_ptr + in_base + HALF_D + idx, mask=h_mask, other=0.0).to(tl.float32)
        rstd = tl.load(q_rstd_ptr + tok * n_q_heads + heads, mask=h_mask_1d, other=0.0)[:, None]
        if HAS_ROPE:
            b = tok // seq_len
            s = tok % seq_len
            c_off = b * cos_stride_b + s * cos_stride_s + idx
            c = tl.load(cos_ptr + c_off).to(tl.float32)
            sn = tl.load(sin_ptr + c_off).to(tl.float32)
            inv_r2 = 1.0 / (c * c + sn * sn)
            dv1 = dy1 * c + dy2 * sn
            dv2 = dy2 * c - dy1 * sn
            v1 = (y1 * c + y2 * sn) * inv_r2
            v2 = (y2 * c - y1 * sn) * inv_r2
        else:
            dv1, dv2 = dy1, dy2
            v1, v2 = y1, y2
        du1 = dv1 * qk_scale
        du2 = dv2 * qk_scale
        u1 = v1 * inv_qk_scale
        u2 = v2 * inv_qk_scale
        dot = ((tl.sum(du1 * u1, axis=1) + tl.sum(du2 * u2, axis=1)) / d)[:, None]
        dq1 = rstd * (du1 - u1 * dot)
        dq2 = rstd * (du2 - u2 * dot)
        out_base = tok * stride_dqkvg + heads[:, None] * d
        tl.store(dqkvg_ptr + out_base + idx, dq1.to(dqkvg_ptr.dtype.element_ty), mask=h_mask)
        tl.store(dqkvg_ptr + out_base + HALF_D + idx, dq2.to(dqkvg_ptr.dtype.element_ty), mask=h_mask)
    elif blk < q_blocks + kv_blocks:
        kh = (blk - q_blocks) * BLOCK_H + h_offs
        h_mask_1d = kh < n_kv_heads
        h_mask = h_mask_1d[:, None]
        in_base = (tok * n_kv_heads + kh[:, None]) * d
        dy1 = tl.load(dk_rot_ptr + in_base + idx, mask=h_mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dk_rot_ptr + in_base + HALF_D + idx, mask=h_mask, other=0.0).to(tl.float32)
        y1 = tl.load(k_rot_ptr + in_base + idx, mask=h_mask, other=0.0).to(tl.float32)
        y2 = tl.load(k_rot_ptr + in_base + HALF_D + idx, mask=h_mask, other=0.0).to(tl.float32)
        rstd = tl.load(k_rstd_ptr + tok * n_kv_heads + kh, mask=h_mask_1d, other=0.0)[:, None]
        if HAS_ROPE:
            b = tok // seq_len
            s = tok % seq_len
            c_off = b * cos_stride_b + s * cos_stride_s + idx
            c = tl.load(cos_ptr + c_off).to(tl.float32)
            sn = tl.load(sin_ptr + c_off).to(tl.float32)
            inv_r2 = 1.0 / (c * c + sn * sn)
            du1 = dy1 * c + dy2 * sn
            du2 = dy2 * c - dy1 * sn
            u1 = (y1 * c + y2 * sn) * inv_r2
            u2 = (y2 * c - y1 * sn) * inv_r2
        else:
            du1, du2 = dy1, dy2
            u1, u2 = y1, y2
        dot = ((tl.sum(du1 * u1, axis=1) + tl.sum(du2 * u2, axis=1)) / d)[:, None]
        dk1 = rstd * (du1 - u1 * dot)
        dk2 = rstd * (du2 - u2 * dot)
        out_base = tok * stride_dqkvg + q_cols + kh[:, None] * d
        tl.store(dqkvg_ptr + out_base + idx, dk1.to(dqkvg_ptr.dtype.element_ty), mask=h_mask)
        tl.store(dqkvg_ptr + out_base + HALF_D + idx, dk2.to(dqkvg_ptr.dtype.element_ty), mask=h_mask)
    else:
        vh = (blk - q_blocks - kv_blocks) * BLOCK_H + h_offs
        h_mask = (vh < n_kv_heads)[:, None]
        in_base = (tok * n_kv_heads + vh[:, None]) * d
        v1 = tl.load(dv_out_ptr + in_base + idx, mask=h_mask, other=0.0)
        v2 = tl.load(dv_out_ptr + in_base + HALF_D + idx, mask=h_mask, other=0.0)
        out_base = tok * stride_dqkvg + q_cols + k_cols + vh[:, None] * d
        tl.store(dqkvg_ptr + out_base + idx, v1, mask=h_mask)
        tl.store(dqkvg_ptr + out_base + HALF_D + idx, v2, mask=h_mask)


@triton.jit
def _qkv_qk_norm_scale_rope_fwd_1tok_kernel(
    qkvg_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    stride_qkvg,
    cos_stride_b,
    cos_stride_s,
    seq_len,
    qk_eps,
    qk_scale,
    HAS_ROPE: tl.constexpr,
    N_Q_HEADS: tl.constexpr,
    N_KV_HEADS: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """One-block-per-token fused Q/K RMSNorm + scale + RoPE + V copy, loading ``cos``/``sin`` once per token."""
    tok = tl.program_id(0).to(tl.int64)
    d = 2 * HALF_D
    idx = tl.arange(0, HALF_D)[None, :]
    if HAS_ROPE:
        b = tok // seq_len
        s = tok % seq_len
        c_off = b * cos_stride_b + s * cos_stride_s + idx
        c = tl.load(cos_ptr + c_off).to(tl.float32)
        sn = tl.load(sin_ptr + c_off).to(tl.float32)

    q_heads = tl.arange(0, N_Q_HEADS)
    q_base = tok * stride_qkvg + q_heads[:, None] * d
    qx1 = tl.load(qkvg_ptr + q_base + idx).to(tl.float32)
    qx2 = tl.load(qkvg_ptr + q_base + HALF_D + idx).to(tl.float32)
    q_rstd = tl.rsqrt((tl.sum(qx1 * qx1, axis=1) + tl.sum(qx2 * qx2, axis=1)) / d + qk_eps)
    tl.store(q_rstd_ptr + tok * N_Q_HEADS + q_heads, q_rstd)
    qs = (q_rstd * qk_scale)[:, None]
    qu1 = qx1 * qs
    qu2 = qx2 * qs
    if HAS_ROPE:
        qy1 = qu1 * c - qu2 * sn
        qy2 = qu2 * c + qu1 * sn
    else:
        qy1, qy2 = qu1, qu2
    q_out_base = (tok * N_Q_HEADS + q_heads[:, None]) * d
    tl.store(q_out_ptr + q_out_base + idx, qy1.to(q_out_ptr.dtype.element_ty))
    tl.store(q_out_ptr + q_out_base + HALF_D + idx, qy2.to(q_out_ptr.dtype.element_ty))

    kv_heads = tl.arange(0, N_KV_HEADS)
    q_cols = N_Q_HEADS * d
    k_cols = N_KV_HEADS * d
    k_base = tok * stride_qkvg + q_cols + kv_heads[:, None] * d
    kx1 = tl.load(qkvg_ptr + k_base + idx).to(tl.float32)
    kx2 = tl.load(qkvg_ptr + k_base + HALF_D + idx).to(tl.float32)
    k_rstd = tl.rsqrt((tl.sum(kx1 * kx1, axis=1) + tl.sum(kx2 * kx2, axis=1)) / d + qk_eps)
    tl.store(k_rstd_ptr + tok * N_KV_HEADS + kv_heads, k_rstd)
    ku1 = kx1 * k_rstd[:, None]
    ku2 = kx2 * k_rstd[:, None]
    if HAS_ROPE:
        ky1 = ku1 * c - ku2 * sn
        ky2 = ku2 * c + ku1 * sn
    else:
        ky1, ky2 = ku1, ku2
    kv_out_base = (tok * N_KV_HEADS + kv_heads[:, None]) * d
    tl.store(k_out_ptr + kv_out_base + idx, ky1.to(k_out_ptr.dtype.element_ty))
    tl.store(k_out_ptr + kv_out_base + HALF_D + idx, ky2.to(k_out_ptr.dtype.element_ty))

    v_base = tok * stride_qkvg + q_cols + k_cols + kv_heads[:, None] * d
    tl.store(v_out_ptr + kv_out_base + idx, tl.load(qkvg_ptr + v_base + idx))
    tl.store(v_out_ptr + kv_out_base + HALF_D + idx, tl.load(qkvg_ptr + v_base + HALF_D + idx))


@triton.jit
def _qkv_qk_norm_scale_rope_bwd_1tok_kernel(
    dq_rot_ptr,
    dk_rot_ptr,
    dv_out_ptr,
    q_rot_ptr,
    k_rot_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    cos_ptr,
    sin_ptr,
    dqkvg_ptr,
    stride_dqkvg,
    cos_stride_b,
    cos_stride_s,
    seq_len,
    qk_scale,
    inv_qk_scale,
    HAS_ROPE: tl.constexpr,
    N_Q_HEADS: tl.constexpr,
    N_KV_HEADS: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """One-block-per-token fused inverse-RoPE + Q/K RMSNorm backward + dV scatter directly into ``dqkvg``."""
    tok = tl.program_id(0).to(tl.int64)
    d = 2 * HALF_D
    idx = tl.arange(0, HALF_D)[None, :]
    if HAS_ROPE:
        b = tok // seq_len
        s = tok % seq_len
        c_off = b * cos_stride_b + s * cos_stride_s + idx
        c = tl.load(cos_ptr + c_off).to(tl.float32)
        sn = tl.load(sin_ptr + c_off).to(tl.float32)
        inv_r2 = 1.0 / (c * c + sn * sn)

    q_heads = tl.arange(0, N_Q_HEADS)
    q_in_base = (tok * N_Q_HEADS + q_heads[:, None]) * d
    dy1 = tl.load(dq_rot_ptr + q_in_base + idx).to(tl.float32)
    dy2 = tl.load(dq_rot_ptr + q_in_base + HALF_D + idx).to(tl.float32)
    y1 = tl.load(q_rot_ptr + q_in_base + idx).to(tl.float32)
    y2 = tl.load(q_rot_ptr + q_in_base + HALF_D + idx).to(tl.float32)
    rstd = tl.load(q_rstd_ptr + tok * N_Q_HEADS + q_heads)[:, None]
    if HAS_ROPE:
        dv1 = dy1 * c + dy2 * sn
        dv2 = dy2 * c - dy1 * sn
        v1 = (y1 * c + y2 * sn) * inv_r2
        v2 = (y2 * c - y1 * sn) * inv_r2
    else:
        dv1, dv2, v1, v2 = dy1, dy2, y1, y2
    du1 = dv1 * qk_scale
    du2 = dv2 * qk_scale
    u1 = v1 * inv_qk_scale
    u2 = v2 * inv_qk_scale
    dot = ((tl.sum(du1 * u1, axis=1) + tl.sum(du2 * u2, axis=1)) / d)[:, None]
    q_out_base = tok * stride_dqkvg + q_heads[:, None] * d
    tl.store(dqkvg_ptr + q_out_base + idx, (rstd * (du1 - u1 * dot)).to(dqkvg_ptr.dtype.element_ty))
    tl.store(dqkvg_ptr + q_out_base + HALF_D + idx, (rstd * (du2 - u2 * dot)).to(dqkvg_ptr.dtype.element_ty))

    kv_heads = tl.arange(0, N_KV_HEADS)
    q_cols = N_Q_HEADS * d
    k_cols = N_KV_HEADS * d
    kv_in_base = (tok * N_KV_HEADS + kv_heads[:, None]) * d
    kdy1 = tl.load(dk_rot_ptr + kv_in_base + idx).to(tl.float32)
    kdy2 = tl.load(dk_rot_ptr + kv_in_base + HALF_D + idx).to(tl.float32)
    ky1 = tl.load(k_rot_ptr + kv_in_base + idx).to(tl.float32)
    ky2 = tl.load(k_rot_ptr + kv_in_base + HALF_D + idx).to(tl.float32)
    krstd = tl.load(k_rstd_ptr + tok * N_KV_HEADS + kv_heads)[:, None]
    if HAS_ROPE:
        kdu1 = kdy1 * c + kdy2 * sn
        kdu2 = kdy2 * c - kdy1 * sn
        ku1 = (ky1 * c + ky2 * sn) * inv_r2
        ku2 = (ky2 * c - ky1 * sn) * inv_r2
    else:
        kdu1, kdu2, ku1, ku2 = kdy1, kdy2, ky1, ky2
    kdot = ((tl.sum(kdu1 * ku1, axis=1) + tl.sum(kdu2 * ku2, axis=1)) / d)[:, None]
    k_out_base = tok * stride_dqkvg + q_cols + kv_heads[:, None] * d
    tl.store(dqkvg_ptr + k_out_base + idx, (krstd * (kdu1 - ku1 * kdot)).to(dqkvg_ptr.dtype.element_ty))
    tl.store(dqkvg_ptr + k_out_base + HALF_D + idx, (krstd * (kdu2 - ku2 * kdot)).to(dqkvg_ptr.dtype.element_ty))

    v_out_base = tok * stride_dqkvg + q_cols + k_cols + kv_heads[:, None] * d
    tl.store(dqkvg_ptr + v_out_base + idx, tl.load(dv_out_ptr + kv_in_base + idx))
    tl.store(dqkvg_ptr + v_out_base + HALF_D + idx, tl.load(dv_out_ptr + kv_in_base + HALF_D + idx))


def _can_use_1tok_qk_rope(
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    *,
    device: torch.device | None = None,
    tokens: int = 0,
    force_1tok: bool = False,
) -> bool:
    if (
        not force_1tok
        and device is not None
        and _is_blackwell(device)
        and tokens < 2048
    ):
        return False
    return (
        head_dim >= 4
        and head_dim <= 256
        and (head_dim & (head_dim - 1)) == 0
        and 1 <= n_q_heads <= 32
        and (n_q_heads & (n_q_heads - 1)) == 0
        and 1 <= n_kv_heads <= 32
        and (n_kv_heads & (n_kv_heads - 1)) == 0
    )


def fused_qkv_qk_norm_scale_rope_fwd(
    qkvg: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    batch: int,
    seq_len: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    qk_eps: float,
    qk_scale: float,
    _force_1tok: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(q_rot, k_rot, v, q_rstd, k_rstd)`` in native ``[B, S, H, D]`` layout directly from packed ``[T, Q+K+V+G]``."""
    tokens = batch * seq_len
    device, dtype = qkvg.device, qkvg.dtype
    q_out = torch.empty((batch, seq_len, n_q_heads, head_dim), device=device, dtype=dtype)
    k_out = torch.empty((batch, seq_len, n_kv_heads, head_dim), device=device, dtype=dtype)
    v_out = torch.empty((batch, seq_len, n_kv_heads, head_dim), device=device, dtype=dtype)
    q_rstd = torch.empty((tokens, n_q_heads), device=device, dtype=torch.float32)
    k_rstd = torch.empty((tokens, n_kv_heads), device=device, dtype=torch.float32)

    if qkvg.is_cuda and (head_dim & (head_dim - 1)) == 0 and head_dim >= 4:
        has_rope = cos is not None and sin is not None
        cos_arg = cos.contiguous() if has_rope else qkvg
        sin_arg = sin.contiguous() if has_rope else qkvg
        cos_sb = 0 if (not has_rope or cos_arg.shape[0] == 1) else cos_arg.stride(0)
        cos_ss = cos_arg.stride(1) if has_rope else 0
        if _can_use_1tok_qk_rope(
            n_q_heads, n_kv_heads, head_dim, device=device, tokens=tokens, force_1tok=_force_1tok
        ):
            _qkv_qk_norm_scale_rope_fwd_1tok_kernel[(tokens,)](
                qkvg,
                cos_arg,
                sin_arg,
                q_out,
                k_out,
                v_out,
                q_rstd,
                k_rstd,
                qkvg.stride(0),
                cos_sb,
                cos_ss,
                seq_len,
                qk_eps,
                qk_scale,
                HAS_ROPE=has_rope,
                N_Q_HEADS=n_q_heads,
                N_KV_HEADS=n_kv_heads,
                HALF_D=head_dim // 2,
                num_warps=8,
            )
            return q_out, k_out, v_out, q_rstd, k_rstd
        q_blocks = triton.cdiv(n_q_heads, _QK_BLOCK_H)
        kv_blocks = triton.cdiv(n_kv_heads, _QK_BLOCK_H)
        grid = (tokens, q_blocks + 2 * kv_blocks)
        _qkv_qk_norm_scale_rope_fwd_kernel[grid](
            qkvg,
            cos_arg,
            sin_arg,
            q_out,
            k_out,
            v_out,
            q_rstd,
            k_rstd,
            qkvg.stride(0),
            cos_sb,
            cos_ss,
            seq_len,
            n_q_heads,
            n_kv_heads,
            q_blocks,
            kv_blocks,
            qk_eps,
            qk_scale,
            HAS_ROPE=has_rope,
            HALF_D=head_dim // 2,
            BLOCK_H=_QK_BLOCK_H,
            num_warps=4,
        )
        return q_out, k_out, v_out, q_rstd, k_rstd

    q_cols = n_q_heads * head_dim
    k_cols = n_kv_heads * head_dim
    q_raw = qkvg[:, :q_cols].view(batch, seq_len, n_q_heads, head_dim).float()
    k_raw = qkvg[:, q_cols : q_cols + k_cols].view(batch, seq_len, n_kv_heads, head_dim).float()
    v_out.copy_(qkvg[:, q_cols + k_cols : q_cols + 2 * k_cols].view(batch, seq_len, n_kv_heads, head_dim))
    qr = torch.rsqrt(q_raw.pow(2).mean(-1) + qk_eps)
    kr = torch.rsqrt(k_raw.pow(2).mean(-1) + qk_eps)
    q_rstd.copy_(qr.reshape(tokens, n_q_heads))
    k_rstd.copy_(kr.reshape(tokens, n_kv_heads))
    qn = q_raw * qr.unsqueeze(-1) * qk_scale
    kn = k_raw * kr.unsqueeze(-1)
    if cos is not None and sin is not None:
        half = head_dim // 2
        c = cos.unsqueeze(2).float()[..., :half]
        s = sin.unsqueeze(2).float()[..., :half]
        q_rot = torch.cat((qn[..., :half] * c - qn[..., half:] * s, qn[..., half:] * c + qn[..., :half] * s), dim=-1)
        k_rot = torch.cat((kn[..., :half] * c - kn[..., half:] * s, kn[..., half:] * c + kn[..., :half] * s), dim=-1)
    else:
        q_rot, k_rot = qn, kn
    q_out.copy_(q_rot.to(dtype))
    k_out.copy_(k_rot.to(dtype))
    return q_out, k_out, v_out, q_rstd, k_rstd


def fused_qkv_qk_norm_scale_rope_bwd(
    dq_rot: torch.Tensor,
    dk_rot: torch.Tensor,
    dv_out: torch.Tensor,
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    dqkvg: torch.Tensor,
    *,
    qk_scale: float,
    _force_1tok: bool = False,
) -> None:
    """Write ``(dQ_raw, dK_raw, dV)`` directly into the leading slices of ``dqkvg [T, Q+K+V+G]``."""
    batch, seq_len, n_q_heads, head_dim = dq_rot.shape
    n_kv_heads = dk_rot.shape[2]
    tokens = batch * seq_len
    if dqkvg.is_cuda and (head_dim & (head_dim - 1)) == 0 and head_dim >= 4:
        has_rope = cos is not None and sin is not None
        cos_arg = cos.contiguous() if has_rope else dqkvg
        sin_arg = sin.contiguous() if has_rope else dqkvg
        cos_sb = 0 if (not has_rope or cos_arg.shape[0] == 1) else cos_arg.stride(0)
        cos_ss = cos_arg.stride(1) if has_rope else 0
        if _can_use_1tok_qk_rope(
            n_q_heads, n_kv_heads, head_dim, device=dqkvg.device, tokens=tokens, force_1tok=_force_1tok
        ):
            _qkv_qk_norm_scale_rope_bwd_1tok_kernel[(tokens,)](
                dq_rot.contiguous(),
                dk_rot.contiguous(),
                dv_out.contiguous(),
                q_rot.contiguous(),
                k_rot.contiguous(),
                q_rstd,
                k_rstd,
                cos_arg,
                sin_arg,
                dqkvg,
                dqkvg.stride(0),
                cos_sb,
                cos_ss,
                seq_len,
                qk_scale,
                1.0 / qk_scale,
                HAS_ROPE=has_rope,
                N_Q_HEADS=n_q_heads,
                N_KV_HEADS=n_kv_heads,
                HALF_D=head_dim // 2,
                num_warps=8,
            )
            return
        q_blocks = triton.cdiv(n_q_heads, _QK_BLOCK_H)
        kv_blocks = triton.cdiv(n_kv_heads, _QK_BLOCK_H)
        grid = (tokens, q_blocks + 2 * kv_blocks)
        _qkv_qk_norm_scale_rope_bwd_kernel[grid](
            dq_rot.contiguous(),
            dk_rot.contiguous(),
            dv_out.contiguous(),
            q_rot.contiguous(),
            k_rot.contiguous(),
            q_rstd,
            k_rstd,
            cos_arg,
            sin_arg,
            dqkvg,
            dqkvg.stride(0),
            cos_sb,
            cos_ss,
            seq_len,
            n_q_heads,
            n_kv_heads,
            q_blocks,
            kv_blocks,
            qk_scale,
            1.0 / qk_scale,
            HAS_ROPE=has_rope,
            HALF_D=head_dim // 2,
            BLOCK_H=_QK_BLOCK_H,
            num_warps=4,
        )
        return

    half = head_dim // 2
    dy_q, y_q = dq_rot.float(), q_rot.float()
    dy_k, y_k = dk_rot.float(), k_rot.float()
    if cos is not None and sin is not None:
        c = cos.unsqueeze(2).float()[..., :half]
        s = sin.unsqueeze(2).float()[..., :half]
        inv_r2 = 1.0 / (c * c + s * s)
        dv_q = torch.cat((dy_q[..., :half] * c + dy_q[..., half:] * s, dy_q[..., half:] * c - dy_q[..., :half] * s), dim=-1)
        v_q = torch.cat(
            ((y_q[..., :half] * c + y_q[..., half:] * s) * inv_r2, (y_q[..., half:] * c - y_q[..., :half] * s) * inv_r2),
            dim=-1,
        )
        du_k = torch.cat((dy_k[..., :half] * c + dy_k[..., half:] * s, dy_k[..., half:] * c - dy_k[..., :half] * s), dim=-1)
        u_k = torch.cat(
            ((y_k[..., :half] * c + y_k[..., half:] * s) * inv_r2, (y_k[..., half:] * c - y_k[..., :half] * s) * inv_r2),
            dim=-1,
        )
    else:
        dv_q, v_q = dy_q, y_q
        du_k, u_k = dy_k, y_k
    du_q = dv_q * qk_scale
    u_q = v_q / qk_scale
    dq_raw = q_rstd.view(batch, seq_len, n_q_heads, 1) * (du_q - u_q * (du_q * u_q).mean(-1, keepdim=True))
    dk_raw = k_rstd.view(batch, seq_len, n_kv_heads, 1) * (du_k - u_k * (du_k * u_k).mean(-1, keepdim=True))
    q_cols = n_q_heads * head_dim
    k_cols = n_kv_heads * head_dim
    dqkvg[:, :q_cols] = dq_raw.reshape(tokens, q_cols).to(dqkvg.dtype)
    dqkvg[:, q_cols : q_cols + k_cols] = dk_raw.reshape(tokens, k_cols).to(dqkvg.dtype)
    dqkvg[:, q_cols + k_cols : q_cols + 2 * k_cols] = dv_out.reshape(tokens, k_cols)


# ---------------------------------------------------------------------------
# 3. Post-Attention Sigmoid Gating & SwiGLU In-Place Backward
# ---------------------------------------------------------------------------


@triton.jit
def _attn_sigmoid_gate_fwd_kernel(
    attn_ptr,
    gate_in_ptr,
    gated_out_ptr,
    gate_save_ptr,
    stride_attn,
    stride_gate_in,
    stride_gated_out,
    stride_gate_save,
    width,
    SAVE_GATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    cols = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    a = tl.load(attn_ptr + row * stride_attn + cols, mask=mask, other=0.0).to(tl.float32)
    g_raw = tl.load(gate_in_ptr + row * stride_gate_in + cols, mask=mask, other=0.0)
    if SAVE_GATE:
        tl.store(gate_save_ptr + row * stride_gate_save + cols, g_raw, mask=mask)
    sig = tl.sigmoid(g_raw.to(tl.float32))
    tl.store(gated_out_ptr + row * stride_gated_out + cols, (a * sig).to(gated_out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["base_row", "thresh_u32", "drop_scale", "drop_seed"])
def _attn_sigmoid_gate_bwd_kernel(
    dgated_ptr,
    attn_ptr,
    gate_ptr,
    dattn_out_ptr,
    dgate_out_ptr,
    stride_dgated,
    stride_attn,
    stride_gate,
    stride_dattn,
    stride_dgate,
    width,
    base_row,
    thresh_u32,
    drop_scale,
    drop_seed,
    WRITE_RECOMP_GATED: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Computes ``d_attn`` and ``d_gate`` (scattered directly into ``dqkvg``), overwriting ``dgated`` with recomputed
    ``attn * sigmoid(gate)`` (optionally ``fmix32``-dropped) when requested."""
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    cols = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    dy = tl.load(dgated_ptr + row * stride_dgated + cols, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(attn_ptr + row * stride_attn + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    da = dy * sig
    dg = dy * a * sig * (1.0 - sig)
    tl.store(dattn_out_ptr + row * stride_dattn + cols, da.to(dattn_out_ptr.dtype.element_ty), mask=mask)
    tl.store(dgate_out_ptr + row * stride_dgate + cols, dg.to(dgate_out_ptr.dtype.element_ty), mask=mask)
    if WRITE_RECOMP_GATED:
        recomp = (a * sig).to(dgated_ptr.dtype.element_ty)
        if HAS_DROPOUT:
            lin = ((base_row + row) * width + cols).to(tl.uint32)
            keep = fmix32(lin ^ drop_seed.to(tl.uint32)) >= thresh_u32.to(tl.uint32)
            recomp = tl.where(keep, recomp.to(tl.float32) * drop_scale, 0.0).to(dgated_ptr.dtype.element_ty)
        tl.store(dgated_ptr + row * stride_dgated + cols, recomp, mask=mask)


def fused_attn_sigmoid_gate_fwd(
    attn_out: torch.Tensor,
    gate_view: torch.Tensor,
    *,
    save_gate: bool = True,
    gated_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(attn_out * sigmoid(gate_view), contiguous_gate_or_None)`` for ``[T, Q]``."""
    rows, width = attn_out.shape
    gated = torch.empty((rows, width), device=attn_out.device, dtype=attn_out.dtype) if gated_out is None else gated_out
    gate_save = torch.empty((rows, width), device=attn_out.device, dtype=attn_out.dtype) if save_gate else None
    if attn_out.is_cuda:
        grid = (rows, triton.cdiv(width, _ELEM_BLOCK))
        gate_save_arg = gate_save if save_gate else gated
        _attn_sigmoid_gate_fwd_kernel[grid](
            attn_out,
            gate_view,
            gated,
            gate_save_arg,
            attn_out.stride(0),
            gate_view.stride(0),
            gated.stride(0),
            gate_save_arg.stride(0),
            width,
            SAVE_GATE=save_gate,
            BLOCK=_ELEM_BLOCK,
            num_warps=8,
        )
        return gated, gate_save
    if save_gate:
        gate_save.copy_(gate_view)
    gated.copy_((attn_out.float() * torch.sigmoid(gate_view.float())).to(attn_out.dtype))
    return gated, gate_save


def fused_attn_sigmoid_gate_bwd(
    d_gated: torch.Tensor,
    attn_out: torch.Tensor,
    gate_pre: torch.Tensor,
    d_gate_dest: torch.Tensor,
    *,
    recompute_gated_inplace: bool = True,
    drop_p: float = 0.0,
    drop_seed: int = 0,
    base_row: int = 0,
) -> torch.Tensor:
    """Returns ``d_attn_out [T, Q]``, writes ``d_gate`` into ``d_gate_dest``, and optionally overwrites ``d_gated`` with
    recomputed ``attn_out * sigmoid(gate_pre)`` (optionally ``fmix32``-dropped)."""
    rows, width = attn_out.shape
    d_attn = torch.empty((rows, width), device=attn_out.device, dtype=attn_out.dtype)
    has_drop = recompute_gated_inplace and drop_p > 0.0
    if attn_out.is_cuda:
        grid = (rows, triton.cdiv(width, _ELEM_BLOCK))
        _attn_sigmoid_gate_bwd_kernel[grid](
            d_gated,
            attn_out,
            gate_pre,
            d_attn,
            d_gate_dest,
            d_gated.stride(0),
            attn_out.stride(0),
            gate_pre.stride(0),
            d_attn.stride(0),
            d_gate_dest.stride(0),
            width,
            int(base_row),
            drop_threshold_u32(drop_p),
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            int(drop_seed) & 0x7FFFFFFF,
            WRITE_RECOMP_GATED=recompute_gated_inplace,
            HAS_DROPOUT=has_drop,
            BLOCK=_ELEM_BLOCK,
            num_warps=8,
        )
        return d_attn
    sig = torch.sigmoid(gate_pre.float())
    dy = d_gated.float()
    a = attn_out.float()
    d_attn.copy_((dy * sig).to(attn_out.dtype))
    d_gate_dest.copy_((dy * a * sig * (1.0 - sig)).to(d_gate_dest.dtype))
    if recompute_gated_inplace:
        d_gated.copy_((a * sig).to(d_gated.dtype))
        if has_drop:
            stateless_dropout_(d_gated, drop_p, drop_seed, base_row=base_row)
    return d_attn


@triton.jit(do_not_specialize=["m_dim", "s_g", "s_u"])
def _fused_lora_b_swiglu_fwd_kernel(
    gu_ptr,
    sw_ptr,
    hg_ptr,
    bg_ptr,
    hu_ptr,
    bu_ptr,
    m_dim,
    inter_dim: tl.constexpr,
    rank_dim: tl.constexpr,
    stride_gum,
    stride_swm,
    stride_hgm,
    stride_hum,
    stride_bgn,
    stride_bun,
    s_g,
    s_u,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass fused ``gate_up += (s_g * h_g @ b_g.T, s_u * h_u @ b_u.T)`` + ``swiglu = silu(g) * u``.

    Eliminates two strided ``beta=1`` read-modify-write passes over ``[T, 2*I]`` and a separate SwiGLU read pass,
    matching the bf16-rounded ``addmm_ -> silu(g)*u`` semantics in registers."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < m_dim
    mask_n = rn < inter_dim
    mask_mn = mask_m[:, None] & mask_n[None, :]

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, rank_dim, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mask_k = rk < rank_dim
        hg = tl.load(hg_ptr + rm[:, None] * stride_hgm + rk[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        bg = tl.load(bg_ptr + rn[:, None] * stride_bgn + rk[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc_g = tl.dot(hg, tl.trans(bg), acc_g)
        hu = tl.load(hu_ptr + rm[:, None] * stride_hum + rk[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        bu = tl.load(bu_ptr + rn[:, None] * stride_bun + rk[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc_u = tl.dot(hu, tl.trans(bu), acc_u)

    g_ptrs = gu_ptr + rm[:, None] * stride_gum + rn[None, :]
    u_ptrs = g_ptrs + inter_dim
    out_dt = gu_ptr.dtype.element_ty
    g_bf = (tl.load(g_ptrs, mask=mask_mn, other=0.0).to(tl.float32) + acc_g * s_g).to(out_dt)
    u_bf = (tl.load(u_ptrs, mask=mask_mn, other=0.0).to(tl.float32) + acc_u * s_u).to(out_dt)
    tl.store(g_ptrs, g_bf, mask=mask_mn)
    tl.store(u_ptrs, u_bf, mask=mask_mn)
    gf = g_bf.to(tl.float32)
    uf = u_bf.to(tl.float32)
    sw = (gf * tl.sigmoid(gf)) * uf
    tl.store(sw_ptr + rm[:, None] * stride_swm + rn[None, :], sw.to(out_dt), mask=mask_mn)


def fused_lora_b_swiglu_fwd(
    gate_up: torch.Tensor,
    h_g: torch.Tensor,
    b_g: torch.Tensor,
    s_g: float,
    h_u: torch.Tensor,
    b_u: torch.Tensor,
    s_u: float,
    *,
    sw_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update ``gate_up [T, 2*I]`` in-place with gate/up LoRA-B projections and return ``silu(gate) * up [T, I]``."""
    rows = gate_up.shape[0]
    inter = gate_up.shape[1] // 2
    r_g = h_g.shape[1]
    r_u = h_u.shape[1]
    if (
        gate_up.is_cuda
        and not _is_blackwell(gate_up.device)
        and gate_up.dtype in (torch.bfloat16, torch.float16)
        and gate_up.stride(1) == 1
        and h_g.stride(1) == 1
        and h_u.stride(1) == 1
        and b_g.stride(1) == 1
        and b_u.stride(1) == 1
        and r_g == r_u
        and r_g >= 16
        and rows >= 16
    ):
        dst = torch.empty((rows, inter), device=gate_up.device, dtype=gate_up.dtype) if sw_out is None else sw_out
        block_k = min(64, triton.next_power_of_2(r_g))
        grid = (triton.cdiv(rows, 64), triton.cdiv(inter, 128))
        _fused_lora_b_swiglu_fwd_kernel[grid](
            gate_up,
            dst,
            h_g,
            b_g,
            h_u,
            b_u,
            rows,
            inter,
            r_g,
            gate_up.stride(0),
            dst.stride(0),
            h_g.stride(0),
            h_u.stride(0),
            b_g.stride(0),
            b_u.stride(0),
            float(s_g),
            float(s_u),
            BLOCK_M=64,
            BLOCK_N=128,
            BLOCK_K=block_k,
            num_warps=8,
            num_stages=2,
        )
        return dst

    gate_up[:, :inter].addmm_(h_g, b_g.t(), alpha=s_g)
    gate_up[:, inter:].addmm_(h_u, b_u.t(), alpha=s_u)
    if gate_up.is_cuda:
        return _glu_forward(gate_up[:, :inter], gate_up[:, inter:], GluCombine.silu(), out=sw_out)
    res = GluCombine.silu()._eager(gate_up[:, :inter], gate_up[:, inter:])
    if sw_out is not None:
        sw_out.copy_(res)
        return sw_out
    return res


@triton.jit(do_not_specialize=["base_row", "thresh_u32", "drop_scale", "drop_seed"])
def _swiglu_packed_bwd_with_out_kernel(
    gate_up_ptr,
    dy_ptr,
    dgate_up_ptr,
    stride_gu,
    stride_dy,
    stride_dgu,
    inter_dim,
    base_row,
    thresh_u32,
    drop_scale,
    drop_seed,
    WRITE_SWIGLU_INPLACE: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    BLOCK: tl.constexpr,
    GRADIENT: tl.constexpr = True,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    cols = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < inter_dim
    g = tl.load(gate_up_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gate_up_ptr + row * stride_gu + inter_dim + cols, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu_g = g * sig
    if GRADIENT:
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        du = dy * silu_g
        dg = dy * u * sig * (1.0 + g * (1.0 - sig))
        tl.store(dgate_up_ptr + row * stride_dgu + cols, dg.to(dgate_up_ptr.dtype.element_ty), mask=mask)
        tl.store(dgate_up_ptr + row * stride_dgu + inter_dim + cols, du.to(dgate_up_ptr.dtype.element_ty), mask=mask)
    if WRITE_SWIGLU_INPLACE:
        sw = (silu_g * u).to(dy_ptr.dtype.element_ty)
        if HAS_DROPOUT:
            lin = ((base_row + row) * inter_dim + cols).to(tl.uint32)
            keep = fmix32(lin ^ drop_seed.to(tl.uint32)) >= thresh_u32.to(tl.uint32)
            sw = tl.where(keep, sw.to(tl.float32) * drop_scale, 0.0).to(dy_ptr.dtype.element_ty)
        tl.store(dy_ptr + row * stride_dy + cols, sw, mask=mask)


def replay_dropped_swiglu_(
    gate_up: torch.Tensor, out: torch.Tensor, drop_p: float, seed: int, tile_rows: int
) -> None:
    """Recreate the resident backward's activation into an owned contiguous workspace."""
    rows, width = out.shape
    if out.is_cuda:
        _swiglu_packed_bwd_with_out_kernel[(rows, triton.cdiv(width, _ELEM_BLOCK))](
            gate_up, out, out, gate_up.stride(0), width, width, width, 0, drop_threshold_u32(drop_p),
            1.0 / (1.0 - drop_p) if drop_p else 1.0, int(seed) & 0x7FFFFFFF,
            WRITE_SWIGLU_INPLACE=True, HAS_DROPOUT=drop_p > 0.0, BLOCK=_ELEM_BLOCK, GRADIENT=False, num_warps=8,
        )
        return
    for start in range(0, rows, tile_rows):
        span = slice(start, start + tile_rows)
        gate = gate_up[span, :width].float()
        out[span].copy_(gate * torch.sigmoid(gate) * gate_up[span, width:].float())
        if drop_p:
            stateless_dropout_(out[span], drop_p, seed, base_row=start)


def expand_swiglu_derivative_(gate_up: torch.Tensor, packed: torch.Tensor, tile_rows: int) -> None:
    """Expand a contiguous [T, I] derivative in the prefix of packed into [T, 2*I], preserving gate_up.

    Uses descending disjoint half-slices (``2 * start >= end`` guarantees ``[start, end)`` inputs and
    ``[2 * start, 2 * end)`` outputs never overlap in flat storage) plus a tiny ``<= 64``-row tail clone,
    reusing the already-compiled SwiGLU backward kernel with zero execution-barrier hazards.
    """
    rows, two_i = packed.shape
    width = two_i // 2
    dy = packed.view(-1)[: rows * width].view(rows, width)
    if packed.is_cuda:
        grid_cols = triton.cdiv(width, _ELEM_BLOCK)
        end = rows
        while end > 64:
            start = max(64, (end + 1) // 2)
            span = slice(start, end)
            _swiglu_packed_bwd_with_out_kernel[(end - start, grid_cols)](
                gate_up[span],
                dy[span],
                packed[span],
                gate_up.stride(0),
                dy.stride(0),
                packed.stride(0),
                width,
                0,
                0,
                1.0,
                0,
                WRITE_SWIGLU_INPLACE=False,
                HAS_DROPOUT=False,
                BLOCK=_ELEM_BLOCK,
                GRADIENT=True,
                num_warps=8,
            )
            end = start
        if end > 0:
            tail_dy = dy[:end].clone()
            _swiglu_packed_bwd_with_out_kernel[(end, grid_cols)](
                gate_up[:end],
                tail_dy,
                packed[:end],
                gate_up.stride(0),
                tail_dy.stride(0),
                packed.stride(0),
                width,
                0,
                0,
                1.0,
                0,
                WRITE_SWIGLU_INPLACE=False,
                HAS_DROPOUT=False,
                BLOCK=_ELEM_BLOCK,
                GRADIENT=True,
                num_warps=8,
            )
        return
    end = rows
    while end:
        start = max((end + 1) // 2 if end > 1 else 0, end - tile_rows)
        span = slice(start, end)
        gate, up = gate_up[span, :width].float(), gate_up[span, width:].float()
        incoming = dy[span].float()
        sig = torch.sigmoid(gate)
        du = incoming * (gate * sig)
        packed[span, :width].copy_(incoming * up * sig * (1.0 + gate * (1.0 - sig)))
        packed[span, width:].copy_(du)
        end = start


def fused_swiglu_packed_bwd_with_out(
    gate_up: torch.Tensor,
    d_swiglu: torch.Tensor,
    *,
    write_swiglu_inplace: bool = True,
    inplace_gate_up: bool = False,
    drop_p: float = 0.0,
    drop_seed: int = 0,
    base_row: int = 0,
) -> torch.Tensor:
    """Computes ``d_gate_up [T, 2*I]`` from packed ``gate_up`` (optionally overwriting ``gate_up`` in place) and
    optionally overwrites ``d_swiglu`` in place with recomputed ``silu(gate) * up`` (optionally ``fmix32``-dropped)."""
    rows, two_i = gate_up.shape
    inter = two_i // 2
    d_gate_up = gate_up if inplace_gate_up else torch.empty_like(gate_up)
    has_drop = write_swiglu_inplace and drop_p > 0.0
    if gate_up.is_cuda:
        grid = (rows, triton.cdiv(inter, _ELEM_BLOCK))
        _swiglu_packed_bwd_with_out_kernel[grid](
            gate_up,
            d_swiglu,
            d_gate_up,
            gate_up.stride(0),
            d_swiglu.stride(0),
            d_gate_up.stride(0),
            inter,
            int(base_row),
            drop_threshold_u32(drop_p),
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            int(drop_seed) & 0x7FFFFFFF,
            WRITE_SWIGLU_INPLACE=write_swiglu_inplace,
            HAS_DROPOUT=has_drop,
            BLOCK=_ELEM_BLOCK,
            num_warps=8,
        )
        return d_gate_up
    g = gate_up[:, :inter].float()
    u = gate_up[:, inter:].float()
    dy = d_swiglu.float()
    sig = torch.sigmoid(g)
    silu_g = g * sig
    sw = (silu_g * u).to(d_swiglu.dtype) if write_swiglu_inplace else None
    dg = (dy * u * sig * (1.0 + g * (1.0 - sig))).to(gate_up.dtype)
    du = (dy * silu_g).to(gate_up.dtype)
    d_gate_up[:, :inter] = dg
    d_gate_up[:, inter:] = du
    if sw is not None:
        d_swiglu.copy_(sw)
        if has_drop:
            stateless_dropout_(d_swiglu, drop_p, drop_seed, base_row=base_row)
    return d_gate_up


# ---------------------------------------------------------------------------
# 4. Zero-VRAM Stateless Counter-Keyed Dropout (Forward/Recompute/Backward Exact)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["base_elem", "thresh_u32", "scale", "seed"])
def _stateless_dropout_kernel(
    dst_ptr,
    src_ptr,
    n_elements,
    base_elem,
    thresh_u32,
    scale,
    seed,
    ADD_TO_DST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    keep = fmix32((base_elem + offs).to(tl.uint32) ^ seed.to(tl.uint32)) >= thresh_u32.to(tl.uint32)
    y = tl.where(keep, x * scale, 0.0)
    if ADD_TO_DST:
        y = tl.load(dst_ptr + offs, mask=mask, other=0.0).to(tl.float32) + y
    tl.store(dst_ptr + offs, y.to(dst_ptr.dtype.element_ty), mask=mask)


def _cpu_stateless_dropout_mask(shape: tuple[int, ...], p: float, seed: int, *, base_row: int = 0) -> torch.Tensor:
    if len(shape) == 2:
        return cpu_philox_mask(shape[0], shape[1], p, seed, base_row=base_row)
    total = 1
    for dim in shape:
        total *= dim
    return cpu_philox_mask(1, total, p, seed, base_row=0).view(shape)


@triton.jit(do_not_specialize=["base_row", "thresh_u32", "scale", "seed"])
def _stateless_dropout_2d_strided_kernel(
    dst_ptr,
    src_ptr,
    stride_dst,
    stride_src,
    width,
    base_row,
    thresh_u32,
    scale,
    seed,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(src_ptr + row * stride_src + cols, mask=mask, other=0.0).to(tl.float32)
    lin = ((base_row + row) * width + cols).to(tl.uint32)
    y = tl.where(fmix32(lin ^ seed.to(tl.uint32)) >= thresh_u32.to(tl.uint32), x * scale, 0.0)
    tl.store(dst_ptr + row * stride_dst + cols, y.to(dst_ptr.dtype.element_ty), mask=mask)


def stateless_dropout(
    x: torch.Tensor,
    p: float,
    seed: int,
    *,
    base_row: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Out-of-place deterministic dropout using counter-based ``fmix32`` hash (0 saved mask bytes)."""
    if p <= 0.0:
        if out is not None:
            out.copy_(x)
            return out
        return x
    scale = 1.0 / (1.0 - p)
    if x.is_cuda and x.ndim == 2 and not x.is_contiguous() and x.stride(1) == 1:
        rows, width = x.shape
        dst = torch.empty((rows, width), device=x.device, dtype=x.dtype) if out is None else out
        grid = (rows, triton.cdiv(width, _ELEM_BLOCK))
        _stateless_dropout_2d_strided_kernel[grid](
            dst,
            x,
            dst.stride(0),
            x.stride(0),
            width,
            int(base_row),
            drop_threshold_u32(p),
            scale,
            int(seed) & 0x7FFFFFFF,
            BLOCK=_ELEM_BLOCK,
            num_warps=8,
        )
        return dst
    src = x.contiguous()
    dst = torch.empty_like(src) if out is None else out
    if src.is_cuda:
        n = src.numel()
        base_elem = int(base_row) * (src.shape[1] if src.ndim == 2 else 1)
        _stateless_dropout_kernel[(triton.cdiv(n, _DROP_BLOCK),)](
            dst,
            src,
            n,
            base_elem,
            drop_threshold_u32(p),
            scale,
            int(seed) & 0x7FFFFFFF,
            ADD_TO_DST=False,
            BLOCK=_DROP_BLOCK,
            num_warps=8,
        )
        return dst
    keep = _cpu_stateless_dropout_mask(tuple(src.shape), p, seed, base_row=base_row).to(src.device)
    dst.copy_(torch.where(keep, src.float() * scale, 0.0).to(src.dtype))
    return dst


def stateless_dropout_(x: torch.Tensor, p: float, seed: int, *, base_row: int = 0) -> torch.Tensor:
    """In-place deterministic dropout using counter-based ``fmix32`` hash (0 saved mask bytes)."""
    if p <= 0.0:
        return x
    if not x.is_contiguous():
        x.copy_(stateless_dropout(x, p, seed, base_row=base_row))
        return x
    scale = 1.0 / (1.0 - p)
    if x.is_cuda:
        n = x.numel()
        base_elem = int(base_row) * (x.shape[1] if x.ndim == 2 else 1)
        _stateless_dropout_kernel[(triton.cdiv(n, _DROP_BLOCK),)](
            x,
            x,
            n,
            base_elem,
            drop_threshold_u32(p),
            scale,
            int(seed) & 0x7FFFFFFF,
            ADD_TO_DST=False,
            BLOCK=_DROP_BLOCK,
            num_warps=8,
        )
        return x
    keep = _cpu_stateless_dropout_mask(tuple(x.shape), p, seed, base_row=base_row).to(x.device)
    x.copy_(torch.where(keep, x.float() * scale, 0.0).to(x.dtype))
    return x


def stateless_dropout_add_(
    dst: torch.Tensor, src: torch.Tensor, p: float, seed: int, *, base_row: int = 0
) -> torch.Tensor:
    """In-place fused ``dst += stateless_dropout(src, p, seed)`` with 0 saved mask bytes."""
    if p <= 0.0:
        return dst.add_(src)
    src_c = src.contiguous()
    scale = 1.0 / (1.0 - p)
    if dst.is_cuda and dst.is_contiguous():
        n = dst.numel()
        base_elem = int(base_row) * (dst.shape[1] if dst.ndim == 2 else 1)
        _stateless_dropout_kernel[(triton.cdiv(n, _DROP_BLOCK),)](
            dst,
            src_c,
            n,
            base_elem,
            drop_threshold_u32(p),
            scale,
            int(seed) & 0x7FFFFFFF,
            ADD_TO_DST=True,
            BLOCK=_DROP_BLOCK,
            num_warps=8,
        )
        return dst
    keep = _cpu_stateless_dropout_mask(tuple(src_c.shape), p, seed, base_row=base_row).to(dst.device)
    dst.add_(torch.where(keep, src_c.float() * scale, 0.0).to(dst.dtype))
    return dst


# ---------------------------------------------------------------------------
# 5. Fused LoRA Epilogue & Dropout-GEMM Kernels (Exact-BF16)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["m_dim", "sq", "sk", "sv"])
def _fused_qkv_lora_b_add_kernel(
    qkvg_ptr,
    hq_ptr,
    bq_ptr,
    hk_ptr,
    bk_ptr,
    hv_ptr,
    bv_ptr,
    m_dim,
    q_cols: tl.constexpr,
    k_cols: tl.constexpr,
    r_dim: tl.constexpr,
    stride_qkvg,
    stride_hq,
    stride_hk,
    stride_hv,
    stride_bq,
    stride_bk,
    stride_bv,
    sq,
    sk,
    sv,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-launch fused Q/K/V LoRA-B accumulation into packed ``qkvg [T, Q+2K+G]``."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rm < m_dim
    n_q_blks = q_cols // BLOCK_N
    n_k_blks = k_cols // BLOCK_N
    if pid_n < n_q_blks:
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        h_ptr, s_h, b_ptr, s_b, sc, out_col = hq_ptr, stride_hq, bq_ptr, stride_bq, sq, rn
    elif pid_n < n_q_blks + n_k_blks:
        rn = (pid_n - n_q_blks) * BLOCK_N + tl.arange(0, BLOCK_N)
        h_ptr, s_h, b_ptr, s_b, sc, out_col = hk_ptr, stride_hk, bk_ptr, stride_bk, sk, q_cols + rn
    else:
        rn = (pid_n - n_q_blks - n_k_blks) * BLOCK_N + tl.arange(0, BLOCK_N)
        h_ptr, s_h, b_ptr, s_b, sc, out_col = hv_ptr, stride_hv, bv_ptr, stride_bv, sv, q_cols + k_cols + rn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, r_dim, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mk = rk < r_dim
        h = tl.load(h_ptr + rm[:, None] * s_h + rk[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        b = tl.load(b_ptr + rn[:, None] * s_b + rk[None, :], mask=mk[None, :], other=0.0)
        acc = tl.dot(h, tl.trans(b), acc)
    ptrs = qkvg_ptr + rm[:, None] * stride_qkvg + out_col[None, :]
    cur = tl.load(ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
    tl.store(ptrs, (cur + acc * sc).to(qkvg_ptr.dtype.element_ty), mask=mask_m[:, None])


def fused_qkv_lora_b_add_(
    qkvg: torch.Tensor,
    h_q: torch.Tensor,
    b_q: torch.Tensor,
    s_q: float,
    h_k: torch.Tensor,
    b_k: torch.Tensor,
    s_k: float,
    h_v: torch.Tensor,
    b_v: torch.Tensor,
    s_v: float,
    q_cols: int,
    k_cols: int,
    *,
    b_kv_t: torch.Tensor | None = None,
) -> None:
    """In-place add Q, K, and V LoRA-B projections into packed ``qkvg`` in one Triton launch when eligible."""
    rows = qkvg.shape[0]
    r_q, r_k, r_v = h_q.shape[1], h_k.shape[1], h_v.shape[1]
    if (
        qkvg.is_cuda
        and (not _is_blackwell(qkvg.device) or rows <= 1024)
        and qkvg.dtype in (torch.bfloat16, torch.float16)
        and qkvg.stride(1) == 1
        and h_q.stride(1) == 1
        and h_k.stride(1) == 1
        and h_v.stride(1) == 1
        and b_q.stride(1) == 1
        and b_k.stride(1) == 1
        and b_v.stride(1) == 1
        and q_cols > 0
        and k_cols > 0
        and q_cols % 128 == 0
        and k_cols % 128 == 0
        and r_q == r_k == r_v
        and r_q >= 16
        and rows >= 16
    ):
        block_k = min(64, triton.next_power_of_2(r_q))
        grid = (triton.cdiv(rows, 64), (q_cols + 2 * k_cols) // 128)
        _fused_qkv_lora_b_add_kernel[grid](
            qkvg,
            h_q,
            b_q,
            h_k,
            b_k,
            h_v,
            b_v,
            rows,
            q_cols,
            k_cols,
            r_q,
            qkvg.stride(0),
            h_q.stride(0),
            h_k.stride(0),
            h_v.stride(0),
            b_q.stride(0),
            b_k.stride(0),
            b_v.stride(0),
            float(s_q),
            float(s_k),
            float(s_v),
            BLOCK_M=64,
            BLOCK_N=128,
            BLOCK_K=block_k,
            num_warps=8,
            num_stages=2,
        )
        return
    qkvg[:, :q_cols].addmm_(h_q, b_q.t(), alpha=s_q)
    if (
        qkvg.is_cuda
        and b_kv_t is not None
        and r_k == r_v
        and s_k == s_v
        and qkvg.stride(1) == 1
        and h_k.stride(1) == 1
        and h_v.stride(1) == 1
        and h_k.stride(0) == h_v.stride(0)
        and h_k.untyped_storage().data_ptr() == h_v.untyped_storage().data_ptr()
        and h_v.storage_offset() == h_k.storage_offset() + r_k
    ):
        kv_view = qkvg.as_strided((2, rows, k_cols), (k_cols, qkvg.stride(0), 1), storage_offset=qkvg.storage_offset() + q_cols)
        h_kv_view = h_k.as_strided((2, rows, r_k), (r_k, h_k.stride(0), 1), storage_offset=h_k.storage_offset())
        torch.baddbmm(kv_view, h_kv_view, b_kv_t, beta=1.0, alpha=s_k, out=kv_view)
        return
    qkvg[:, q_cols : q_cols + k_cols].addmm_(h_k, b_k.t(), alpha=s_k)
    qkvg[:, q_cols + k_cols : q_cols + 2 * k_cols].addmm_(h_v, b_v.t(), alpha=s_v)


@triton.jit(do_not_specialize=["m_dim", "scale"])
def _fused_lora_b_add_kernel(
    y_ptr,
    h_ptr,
    b_ptr,
    m_dim,
    n_dim: tl.constexpr,
    r_dim: tl.constexpr,
    stride_ym,
    stride_hm,
    stride_bn,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass ``y += scale * (h @ b.T)`` fused epilogue for wide LoRA-B outputs at long sequences."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < m_dim
    mask_n = rn < n_dim
    mask_mn = mask_m[:, None] & mask_n[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, r_dim, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mk = rk < r_dim
        h = tl.load(h_ptr + rm[:, None] * stride_hm + rk[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        b = tl.load(b_ptr + rn[:, None] * stride_bn + rk[None, :], mask=mask_n[:, None] & mk[None, :], other=0.0)
        acc = tl.dot(h, tl.trans(b), acc)
    ptrs = y_ptr + rm[:, None] * stride_ym + rn[None, :]
    cur = tl.load(ptrs, mask=mask_mn, other=0.0).to(tl.float32)
    tl.store(ptrs, (cur + acc * scale).to(y_ptr.dtype.element_ty), mask=mask_mn)


def fused_lora_b_add_(
    y: torch.Tensor,
    h: torch.Tensor,
    b_mat: torch.Tensor,
    scaling: float,
    *,
    _force_triton: bool = False,
) -> torch.Tensor:
    """In-place ``y += scaling * (h @ b_mat.T)``, dispatching to Triton when ``rows >= 4096``."""
    rows, n_dim = y.shape
    r_dim = h.shape[1]
    if (
        y.is_cuda
        and not _is_blackwell(y.device)
        and y.dtype in (torch.bfloat16, torch.float16)
        and y.dtype == h.dtype == b_mat.dtype
        and y.stride(1) == 1
        and h.stride(1) == 1
        and b_mat.stride(1) == 1
        and r_dim >= 16
        and (_force_triton or rows >= 4096)
    ):
        block_k = min(64, triton.next_power_of_2(r_dim))
        grid = (triton.cdiv(rows, 64), triton.cdiv(n_dim, 128))
        _fused_lora_b_add_kernel[grid](
            y,
            h,
            b_mat,
            rows,
            n_dim,
            r_dim,
            y.stride(0),
            h.stride(0),
            b_mat.stride(0),
            float(scaling),
            BLOCK_M=64,
            BLOCK_N=128,
            BLOCK_K=block_k,
            num_warps=8,
            num_stages=2,
        )
        return y
    y.addmm_(h, b_mat.t(), alpha=scaling)
    return y


@triton.jit(do_not_specialize=["m_dim", "base_row", "thresh_u32", "drop_scale", "drop_seed"])
def _drop_mm_fwd_splitk_kernel(
    x_ptr,
    a_ptr,
    out_f32_ptr,
    m_dim,
    n_dim: tl.constexpr,
    k_dim: tl.constexpr,
    stride_xm,
    stride_an,
    stride_om,
    base_row,
    thresh_u32,
    drop_scale,
    drop_seed,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Single-read split-K fused ``stateless_dropout(x, p, seed) @ a.T`` using L2 fp32 atomic reduction."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_sk = tl.program_id(1).to(tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    mask_m = rm < m_dim
    mask_n = rn < n_dim
    k_per_split = tl.cdiv(k_dim, SPLIT_K)
    k_start = pid_sk * k_per_split
    k_end = tl.minimum(k_start + k_per_split, k_dim)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    dt = x_ptr.dtype.element_ty
    for k0 in range(k_start, k_end, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mk = rk < k_end
        x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        lin = ((base_row + rm[:, None]) * k_dim + rk[None, :]).to(tl.uint32)
        keep = fmix32(lin ^ drop_seed.to(tl.uint32)) >= thresh_u32.to(tl.uint32)
        xd = tl.where(keep, x.to(tl.float32) * drop_scale, 0.0).to(dt)
        a = tl.load(a_ptr + rn[:, None] * stride_an + rk[None, :], mask=mask_n[:, None] & mk[None, :], other=0.0)
        acc = tl.dot(xd, tl.trans(a), acc)
    tl.atomic_add(out_f32_ptr + rm[:, None] * stride_om + rn[None, :], acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["m_dim", "base_row", "thresh_u32", "drop_scale", "drop_seed"])
def _tma_drop_mm_fwd_kernel(
    x_ptr,
    a_ptr,
    out_ptr,
    m_dim,
    n_dim: tl.constexpr,
    k_dim: tl.constexpr,
    stride_xm,
    stride_an,
    stride_om,
    stride_osplit,
    base_row,
    thresh_u32,
    drop_scale,
    drop_seed,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    K_STAGES: tl.constexpr,
    WARP_SPEC: tl.constexpr,
):
    """Non-destructive Blackwell TMA ``stateless_dropout(x, p, seed) @ a.T`` with deterministic Split-K."""
    desc_x = tl.make_tensor_descriptor(
        x_ptr, shape=[m_dim, k_dim], strides=[stride_xm, 1], block_shape=[BLOCK_M, BLOCK_K]
    )
    desc_a = tl.make_tensor_descriptor(
        a_ptr, shape=[n_dim, k_dim], strides=[stride_an, 1], block_shape=[BLOCK_N, BLOCK_K]
    )
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_sk = tl.program_id(2)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N
    k_per_split = tl.cdiv(tl.cdiv(k_dim, SPLIT_K), BLOCK_K) * BLOCK_K
    k_start = pid_sk * k_per_split
    k_end = tl.minimum(k_start + k_per_split, k_dim)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    dt = x_ptr.dtype.element_ty
    rm_u32 = (base_row + off_m).to(tl.uint32) + tl.arange(0, BLOCK_M).to(tl.uint32)
    row_base = rm_u32[:, None] * tl.full((), k_dim, dtype=tl.uint32)
    for k0 in tl.range(k_start, k_end, BLOCK_K, num_stages=K_STAGES, warp_specialize=WARP_SPEC):
        x = desc_x.load([off_m, k0])
        a = desc_a.load([off_n, k0])
        rk_u32 = k0.to(tl.uint32) + tl.arange(0, BLOCK_K).to(tl.uint32)
        keep = fmix32((row_base + rk_u32[None, :]) ^ drop_seed.to(tl.uint32)) >= thresh_u32.to(tl.uint32)
        xd = tl.where(keep, x.to(tl.float32) * drop_scale, 0.0).to(dt)
        acc = tl.dot(xd, tl.trans(a), acc)
    rm64 = off_m.to(tl.int64) + tl.arange(0, BLOCK_M)
    rn64 = off_n.to(tl.int64) + tl.arange(0, BLOCK_N)
    mask = (rm64[:, None] < m_dim) & (rn64[None, :] < n_dim)
    o_ptrs = out_ptr + pid_sk.to(tl.int64) * stride_osplit + rm64[:, None] * stride_om + rn64[None, :]
    tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _launch_tma_drop_mm_fwd(
    x: torch.Tensor,
    a_mat: torch.Tensor,
    drop_p: float,
    seed: int,
    base_row: int,
    *,
    block_m: int,
    split_k: int,
    warp_spec: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    _ensure_tma_allocator()
    rows, k_dim = x.shape
    r_dim = a_mat.shape[0]
    grid = (triton.cdiv(rows, block_m), triton.cdiv(r_dim, 64), split_k)
    thresh = drop_threshold_u32(drop_p)
    scale = float(1.0 / (1.0 - drop_p))
    seed_i = int(seed) & 0x7FFFFFFF
    if split_k == 1:
        dst = torch.empty((rows, r_dim), device=x.device, dtype=x.dtype) if out is None else out
        _tma_drop_mm_fwd_kernel[grid](
            x,
            a_mat,
            dst,
            rows,
            r_dim,
            k_dim,
            x.stride(0),
            a_mat.stride(0),
            dst.stride(0),
            0,
            int(base_row),
            thresh,
            scale,
            seed_i,
            BLOCK_M=block_m,
            BLOCK_N=64,
            BLOCK_K=128,
            SPLIT_K=1,
            K_STAGES=3,
            WARP_SPEC=warp_spec,
            num_warps=8,
        )
        return dst
    part = torch.empty((split_k, rows, r_dim), device=x.device, dtype=torch.float32)
    _tma_drop_mm_fwd_kernel[grid](
        x,
        a_mat,
        part,
        rows,
        r_dim,
        k_dim,
        x.stride(0),
        a_mat.stride(0),
        part.stride(1),
        part.stride(0),
        int(base_row),
        thresh,
        scale,
        seed_i,
        BLOCK_M=block_m,
        BLOCK_N=64,
        BLOCK_K=128,
        SPLIT_K=split_k,
        K_STAGES=3,
        WARP_SPEC=warp_spec,
        num_warps=8,
    )
    reduced = part.sum(dim=0)
    if out is not None:
        out.copy_(reduced)
        return out
    return reduced.to(x.dtype)


def fused_drop_mm_fwd(
    x: torch.Tensor,
    a_mat: torch.Tensor,
    drop_p: float,
    seed: int,
    *,
    base_row: int = 0,
    inplace_x: bool = False,
    out: torch.Tensor | None = None,
    _force_triton: bool = False,
) -> torch.Tensor:
    """Compute ``stateless_dropout(x, drop_p, seed) @ a_mat.T``, avoiding in-place writeback on wide ``K``."""
    rows, k_dim = x.shape
    r_dim = a_mat.shape[0]
    if (
        x.is_cuda
        and _is_blackwell(x.device)
        and _tma_available()
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.dtype == a_mat.dtype
        and 0.0 < drop_p < 1.0
        and x.stride(1) == 1
        and a_mat.stride(1) == 1
        and r_dim == 64
        and k_dim >= 4096
        and k_dim % 128 == 0
        and x.data_ptr() % 16 == 0
        and a_mat.data_ptr() % 16 == 0
        and x.stride(0) % 8 == 0
        and a_mat.stride(0) % 8 == 0
        and (out is None or (out.stride(1) == 1 and out.dtype == x.dtype))
    ):
        if k_dim >= 8192 and (_force_triton or rows >= 2048):
            if rows >= 16384:
                return _launch_tma_drop_mm_fwd(
                    x, a_mat, drop_p, seed, base_row, block_m=64, split_k=4, warp_spec=False, out=out
                )
            if rows >= 8192:
                return _launch_tma_drop_mm_fwd(
                    x, a_mat, drop_p, seed, base_row, block_m=64, split_k=1, warp_spec=True, out=out
                )
            if rows >= 4096:
                return _launch_tma_drop_mm_fwd(
                    x, a_mat, drop_p, seed, base_row, block_m=64, split_k=2, warp_spec=True, out=out
                )
            return _launch_tma_drop_mm_fwd(
                x, a_mat, drop_p, seed, base_row, block_m=64, split_k=4, warp_spec=True, out=out
            )
        if k_dim >= 4096 and rows >= 16384:
            return _launch_tma_drop_mm_fwd(
                x, a_mat, drop_p, seed, base_row, block_m=128, split_k=1, warp_spec=True, out=out
            )
    if (
        x.is_cuda
        and not _is_blackwell(x.device)
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.dtype == a_mat.dtype
        and 0.0 < drop_p < 1.0
        and x.stride(1) == 1
        and a_mat.stride(1) == 1
        and 16 <= r_dim <= 64
        and k_dim >= 8192
        and (_force_triton or rows >= 2048)
    ):
        out_f32 = torch.zeros((rows, r_dim), device=x.device, dtype=torch.float32)
        block_n = max(16, triton.next_power_of_2(r_dim))
        split_k = 8
        grid = (triton.cdiv(rows, 64), split_k)
        _drop_mm_fwd_splitk_kernel[grid](
            x,
            a_mat,
            out_f32,
            rows,
            r_dim,
            k_dim,
            x.stride(0),
            a_mat.stride(0),
            out_f32.stride(0),
            int(base_row),
            drop_threshold_u32(drop_p),
            float(1.0 / (1.0 - drop_p)),
            int(seed) & 0x7FFFFFFF,
            BLOCK_M=64,
            BLOCK_N=block_n,
            BLOCK_K=64,
            SPLIT_K=split_k,
            num_warps=4,
            num_stages=3,
        )
        if out is not None:
            out.copy_(out_f32)
            return out
        return out_f32.to(x.dtype)
    if drop_p > 0.0:
        x_d = (
            stateless_dropout_(x, drop_p, seed, base_row=base_row)
            if inplace_x
            else stateless_dropout(x, drop_p, seed, base_row=base_row)
        )
    else:
        x_d = x
    return torch.mm(x_d, a_mat.t(), out=out) if out is not None else torch.mm(x_d, a_mat.t())


@triton.jit(do_not_specialize=["m_dim", "base_row", "thresh_u32", "drop_scale", "drop_seed"])
def _fused_add_dropout_mm_kernel(
    dst_ptr,
    dh_ptr,
    a_ptr,
    m_dim,
    n_dim: tl.constexpr,
    k_dim: tl.constexpr,
    stride_dm,
    stride_dhm,
    stride_ak,
    base_row,
    thresh_u32,
    drop_scale,
    drop_seed,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass ``dst += stateless_dropout(dh @ a, p, seed)`` with zero temporary ``[M, N]`` allocation."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < m_dim
    mask_n = rn < n_dim
    mask_mn = mask_m[:, None] & mask_n[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, k_dim, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mk = rk < k_dim
        dh = tl.load(dh_ptr + rm[:, None] * stride_dhm + rk[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        a = tl.load(a_ptr + rk[:, None] * stride_ak + rn[None, :], mask=mk[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(dh, a, acc)
    dst_ptrs = dst_ptr + rm[:, None] * stride_dm + rn[None, :]
    dst_val = tl.load(dst_ptrs, mask=mask_mn, other=0.0).to(tl.float32)
    lin = ((base_row + rm[:, None]) * n_dim + rn[None, :]).to(tl.uint32)
    keep = fmix32(lin ^ drop_seed.to(tl.uint32)) >= thresh_u32.to(tl.uint32)
    out = dst_val + tl.where(keep, acc * drop_scale, 0.0)
    tl.store(dst_ptrs, out.to(dst_ptr.dtype.element_ty), mask=mask_mn)


@triton.jit(do_not_specialize=["m_dim", "base_row", "thresh_u32", "drop_scale", "drop_seed"])
def _tma_add_dropout_mm_kernel(
    dst_ptr,
    dh_ptr,
    a_ptr,
    m_dim,
    n_dim: tl.constexpr,
    k_dim: tl.constexpr,
    stride_dm,
    stride_dhm,
    stride_ak,
    base_row,
    thresh_u32,
    drop_scale,
    drop_seed,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PERSIST_SMS: tl.constexpr,
    LOOP_STAGES: tl.constexpr,
):
    """Persistent warp-specialized Blackwell TMA ``dst += stateless_dropout(dh @ a, p, seed)`` for single-dot ``K``."""
    desc_dh = tl.make_tensor_descriptor(
        dh_ptr, shape=[m_dim, k_dim], strides=[stride_dhm, 1], block_shape=[BLOCK_M, BLOCK_K]
    )
    desc_a = tl.make_tensor_descriptor(
        a_ptr, shape=[k_dim, n_dim], strides=[stride_ak, 1], block_shape=[BLOCK_K, BLOCK_N]
    )
    desc_dst = tl.make_tensor_descriptor(
        dst_ptr, shape=[m_dim, n_dim], strides=[stride_dm, 1], block_shape=[BLOCK_M, BLOCK_N]
    )
    start_pid = tl.program_id(0)
    num_m = tl.cdiv(m_dim, BLOCK_M)
    num_n = tl.cdiv(n_dim, BLOCK_N)
    total = num_m * num_n
    for tid in tl.range(start_pid, total, PERSIST_SMS, num_stages=LOOP_STAGES, warp_specialize=True):
        pid_m = tid // num_n
        pid_n = tid % num_n
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BLOCK_N
        dh = desc_dh.load([off_m, 0])
        a = desc_a.load([0, off_n])
        acc = tl.dot(dh, a)
        cur = desc_dst.load([off_m, off_n]).to(tl.float32)
        rm = (base_row + off_m).to(tl.uint32) + tl.arange(0, BLOCK_M).to(tl.uint32)
        rn = off_n.to(tl.uint32) + tl.arange(0, BLOCK_N).to(tl.uint32)
        lin = rm[:, None] * tl.full((), n_dim, dtype=tl.uint32) + rn[None, :]
        keep = fmix32(lin ^ drop_seed.to(tl.uint32)) >= thresh_u32.to(tl.uint32)
        out = cur + tl.where(keep, acc * drop_scale, 0.0)
        desc_dst.store([off_m, off_n], out.to(dst_ptr.dtype.element_ty))


def fused_add_dropout_mm_(
    dst: torch.Tensor,
    dh: torch.Tensor,
    a_mat: torch.Tensor,
    drop_p: float,
    seed: int,
    *,
    base_row: int = 0,
    scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place ``dst += stateless_dropout(dh @ a_mat, drop_p, seed)`` with zero intermediate buffer."""
    if drop_p <= 0.0:
        dst.addmm_(dh, a_mat)
        return dst
    rows, n_dim = dst.shape
    k_dim = dh.shape[1]
    if (
        dst.is_cuda
        and _is_blackwell(dst.device)
        and _tma_available()
        and dst.dtype in (torch.bfloat16, torch.float16)
        and dst.dtype == dh.dtype == a_mat.dtype
        and dst.stride(1) == 1
        and dh.stride(1) == 1
        and a_mat.stride(1) == 1
        and k_dim in (64, 128)
        and n_dim >= 256
        and n_dim % 8 == 0
        and rows >= 128
        and dst.data_ptr() % 16 == 0
        and dh.data_ptr() % 16 == 0
        and a_mat.data_ptr() % 16 == 0
        and dst.stride(0) % 8 == 0
        and dh.stride(0) % 8 == 0
        and a_mat.stride(0) % 8 == 0
    ):
        _ensure_tma_allocator()
        if k_dim == 128:
            bm, bn = 128, 128
        elif n_dim >= 8192 or rows < 4096:
            bm, bn = 64, 256
        else:
            bm, bn = 128, 128
        num_sms = _device_num_sms(dst.device)
        n_tiles = triton.cdiv(rows, bm) * triton.cdiv(n_dim, bn)
        _tma_add_dropout_mm_kernel[(min(n_tiles, num_sms),)](
            dst,
            dh,
            a_mat,
            rows,
            n_dim,
            k_dim,
            dst.stride(0),
            dh.stride(0),
            a_mat.stride(0),
            int(base_row),
            drop_threshold_u32(drop_p),
            float(1.0 / (1.0 - drop_p)),
            int(seed) & 0x7FFFFFFF,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=k_dim,
            PERSIST_SMS=num_sms,
            LOOP_STAGES=3,
            num_warps=8,
            num_stages=1,
        )
        return dst
    if (
        dst.is_cuda
        and not _is_blackwell(dst.device)
        and dst.dtype in (torch.bfloat16, torch.float16)
        and dst.dtype == dh.dtype == a_mat.dtype
        and dst.stride(1) == 1
        and dh.stride(1) == 1
        and a_mat.stride(1) == 1
        and rows >= 16
        and k_dim >= 16
    ):
        block_k = min(64, triton.next_power_of_2(k_dim))
        grid = (triton.cdiv(rows, 32), triton.cdiv(n_dim, 128))
        _fused_add_dropout_mm_kernel[grid](
            dst,
            dh,
            a_mat,
            rows,
            n_dim,
            k_dim,
            dst.stride(0),
            dh.stride(0),
            a_mat.stride(0),
            int(base_row),
            drop_threshold_u32(drop_p),
            float(1.0 / (1.0 - drop_p)),
            int(seed) & 0x7FFFFFFF,
            BLOCK_M=32,
            BLOCK_N=128,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=2,
        )
        return dst
    if not dst.is_cuda and dh.dtype == torch.bfloat16:
        tmp = torch.mm(dh.float(), a_mat.float())
    elif (
        scratch is not None
        and scratch.shape == dst.shape
        and scratch.dtype == dst.dtype
        and scratch.device == dst.device
    ):
        tmp = torch.mm(dh, a_mat, out=scratch)
    else:
        tmp = torch.mm(dh, a_mat)
    stateless_dropout_add_(dst, tmp, drop_p, seed, base_row=base_row)
    return dst


@triton.jit
def _pack_w_aug_2d_kernel(
    src_ptrs,
    dst_ptrs,
    scales_ptr,
    rows,
    dst_stride_m,
    R_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    """Fused multi-slice ``dst[m, :R] = src[m, :R] * scale`` for strided ``W_aug`` border columns."""
    slot = tl.program_id(0)
    tile_m = tl.program_id(1)
    off_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    off_r = tl.arange(0, R_DIM)
    mask = off_m[:, None] < rows
    elem_ty = tl.bfloat16 if IS_BF16 else tl.float16
    src_base = tl.load(src_ptrs + slot).to(tl.pointer_type(elem_ty))
    dst_base = tl.load(dst_ptrs + slot).to(tl.pointer_type(elem_ty))
    sc = tl.load(scales_ptr + slot)
    x = tl.load(src_base + off_m[:, None].to(tl.int64) * R_DIM + off_r[None, :], mask=mask, other=0.0)
    y = (x.to(tl.float32) * sc).to(elem_ty)
    tl.store(dst_base + off_m[:, None].to(tl.int64) * dst_stride_m + off_r[None, :], y, mask=mask)


@triton.jit
def _pack_flat_slots_kernel(
    src_ptrs,
    dst_ptrs,
    numel_per_slot,
    BLOCK: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    """Coalesced multi-slot flat copy for horizontal ``A`` slabs and stacked ``b_kv_pair``."""
    slot = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel_per_slot
    elem_ty = tl.bfloat16 if IS_BF16 else tl.float16
    src_base = tl.load(src_ptrs + slot).to(tl.pointer_type(elem_ty))
    dst_base = tl.load(dst_ptrs + slot).to(tl.pointer_type(elem_ty))
    v = tl.load(src_base + offs, mask=mask)
    tl.store(dst_base + offs, v, mask=mask)


@triton.jit
def _pack_transpose_2d_kernel(
    src_ptrs,
    dst_ptrs,
    rows,
    cols: tl.constexpr,
    BLOCK_M: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    """Multi-slot transpose ``dst[c, r] = src[r, c]`` for cached forward ``b_kv_t_pair [2, R, KV]``."""
    slot = tl.program_id(0)
    tile_m = tl.program_id(1)
    off_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    off_c = tl.arange(0, cols)
    mask = off_m[:, None] < rows
    elem_ty = tl.bfloat16 if IS_BF16 else tl.float16
    src_base = tl.load(src_ptrs + slot).to(tl.pointer_type(elem_ty))
    dst_base = tl.load(dst_ptrs + slot).to(tl.pointer_type(elem_ty))
    x = tl.load(src_base + off_m[:, None].to(tl.int64) * cols + off_c[None, :], mask=mask, other=0.0)
    tl.store(dst_base + off_c[:, None].to(tl.int64) * rows + off_m[None, :], tl.trans(x), mask=tl.trans(mask))


def launch_pack_w_aug_2d(
    src_ptrs: torch.Tensor,
    dst_ptrs: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
    r_dim: int,
    dst_stride: int,
    dtype: torch.dtype,
) -> None:
    """Copy and scale uniform-shape contiguous ``[rows, r_dim]`` LoRA-B slabs into strided ``W_aug`` borders."""
    if src_ptrs.numel() == 0:
        return
    _pack_w_aug_2d_kernel[(int(src_ptrs.numel()), triton.cdiv(rows, 64))](
        src_ptrs,
        dst_ptrs,
        scales,
        rows,
        dst_stride,
        R_DIM=r_dim,
        BLOCK_M=64,
        IS_BF16=dtype == torch.bfloat16,
        num_warps=4,
    )


def launch_pack_flat_slots(
    src_ptrs: torch.Tensor,
    dst_ptrs: torch.Tensor,
    numel_per_slot: int,
    dtype: torch.dtype,
) -> None:
    """Copy uniform-numel contiguous LoRA slots in a single Triton launch."""
    if src_ptrs.numel() == 0:
        return
    _pack_flat_slots_kernel[(int(src_ptrs.numel()), triton.cdiv(numel_per_slot, 2048))](
        src_ptrs,
        dst_ptrs,
        numel_per_slot,
        BLOCK=2048,
        IS_BF16=dtype == torch.bfloat16,
        num_warps=8,
    )


def launch_pack_transpose_2d(
    src_ptrs: torch.Tensor,
    dst_ptrs: torch.Tensor,
    rows: int,
    cols: int,
    dtype: torch.dtype,
) -> None:
    """Copy-transpose uniform-shape ``[rows, cols] -> [cols, rows]`` slots in one Triton launch."""
    if src_ptrs.numel() == 0:
        return
    _pack_transpose_2d_kernel[(int(src_ptrs.numel()), triton.cdiv(rows, 64))](
        src_ptrs,
        dst_ptrs,
        rows,
        cols=cols,
        BLOCK_M=64,
        IS_BF16=dtype == torch.bfloat16,
        num_warps=4,
    )


def warm_muse_glimmer_kernels(
    device: torch.device,
    dtype: torch.dtype,
    norm_weight_dtype: torch.dtype,
    hidden_size: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    inter: int,
    *,
    lora_rank: int = 64,
) -> None:
    """Compile every Triton kernel in this module once on a 1-token dummy batch at model load."""
    if device.type != "cuda":
        return
    x = torch.zeros((1, hidden_size), device=device, dtype=dtype)
    w = torch.zeros(hidden_size, device=device, dtype=norm_weight_dtype)
    y, rstd = centered_rmsnorm_fwd(x, w, 1e-6)
    centered_rmsnorm_recompute(x, w, rstd)
    centered_rmsnorm_recompute(x, w, rstd, drop_p=0.05, drop_seed=1)
    centered_rmsnorm_bwd_dx(y, x, w, rstd)
    centered_rmsnorm_bwd_dx(y, x, w, rstd, add_to=x)
    centered_rmsnorm_bwd_dx(y, x, w, rstd, residual=x)
    x_out, rstd_post = fused_post_norm_res_fwd(x, y, w, 1e-6)
    x_mid, h_next, r1, r2 = fused_post_norm_res_pre_norm_fwd(x, y, w, 1e-6, w, 1e-6, write_x_mid=True)
    fused_post_norm_res_pre_norm_fwd(x, y, w, 1e-6, w, 1e-6, write_x_mid=False)
    fused_post_norm_res_pre_norm_recompute(x, y, w, r1, w, r2)
    fused_post_norm_res_pre_norm_recompute(x, y, w, r1, w, r2, drop_p=0.05, drop_seed=1)
    fused_sandwich_bwd(h_next, x_out, x_mid, y, w, r2, w, r1)

    q_cols = n_q_heads * head_dim
    k_cols = n_kv_heads * head_dim
    qkvg = torch.zeros((4, q_cols + 2 * k_cols + q_cols), device=device, dtype=dtype)
    cos_b1 = torch.ones((1, 2, head_dim), device=device, dtype=dtype)
    sin_b1 = torch.zeros((1, 2, head_dim), device=device, dtype=dtype)
    cos_b2 = torch.ones((2, 2, head_dim), device=device, dtype=dtype)
    sin_b2 = torch.zeros((2, 2, head_dim), device=device, dtype=dtype)
    is_blackwell = _is_blackwell(device)
    for c_arg, s_arg in ((cos_b1, sin_b1), (cos_b2, sin_b2), (None, None)):
        qr, kr, vr, q_rs, k_rs = fused_qkv_qk_norm_scale_rope_fwd(
            qkvg,
            c_arg,
            s_arg,
            batch=2,
            seq_len=2,
            n_q_heads=n_q_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            qk_eps=1e-6,
            qk_scale=3.87,
        )
        dqkvg = torch.empty_like(qkvg)
        fused_qkv_qk_norm_scale_rope_bwd(qr, kr, vr, qr, kr, q_rs, k_rs, c_arg, s_arg, dqkvg, qk_scale=3.87)
        if is_blackwell:
            # Also warm the 1-token kernel used at tokens >= 2048 on Blackwell.
            qr, kr, vr, q_rs, k_rs = fused_qkv_qk_norm_scale_rope_fwd(
                qkvg,
                c_arg,
                s_arg,
                batch=2,
                seq_len=2,
                n_q_heads=n_q_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                qk_eps=1e-6,
                qk_scale=3.87,
                _force_1tok=True,
            )
            fused_qkv_qk_norm_scale_rope_bwd(
                qr, kr, vr, qr, kr, q_rs, k_rs, c_arg, s_arg, dqkvg, qk_scale=3.87, _force_1tok=True
            )

    attn_2d = torch.zeros((1, q_cols), device=device, dtype=dtype)
    qkvg_1 = qkvg[:1]
    gated, gate_save = fused_attn_sigmoid_gate_fwd(attn_2d, qkvg_1[:, q_cols + 2 * k_cols :], save_gate=True)
    fused_attn_sigmoid_gate_fwd(attn_2d, qkvg_1[:, q_cols + 2 * k_cols :], save_gate=False)
    fused_attn_sigmoid_gate_bwd(gated, attn_2d, gate_save, qkvg_1[:, q_cols + 2 * k_cols :], recompute_gated_inplace=True)
    fused_attn_sigmoid_gate_bwd(
        gated, attn_2d, gate_save, qkvg_1[:, q_cols + 2 * k_cols :], recompute_gated_inplace=True, drop_p=0.05, drop_seed=1
    )
    fused_attn_sigmoid_gate_bwd(
        gated, attn_2d, gate_save, qkvg_1[:, q_cols + 2 * k_cols :], recompute_gated_inplace=False
    )

    gu = torch.zeros((16, 2 * inter), device=device, dtype=dtype)
    dy = torch.zeros((1, inter), device=device, dtype=dtype)
    if lora_rank >= 16 and dtype in (torch.bfloat16, torch.float16):
        h_gu = torch.zeros((16, 2 * lora_rank), device=device, dtype=dtype)
        b_gu = torch.zeros((inter, lora_rank), device=device, dtype=dtype)
        fused_lora_b_swiglu_fwd(gu, h_gu[:, :lora_rank], b_gu, 1.0, h_gu[:, lora_rank:], b_gu, 1.0)
        qkvg_16 = torch.zeros((16, q_cols + 2 * k_cols + q_cols), device=device, dtype=dtype)
        h_r16 = torch.zeros((16, lora_rank), device=device, dtype=dtype)
        b_q16 = torch.zeros((q_cols, lora_rank), device=device, dtype=dtype)
        b_k16 = torch.zeros((k_cols, lora_rank), device=device, dtype=dtype)
        fused_qkv_lora_b_add_(qkvg_16, h_r16, b_q16, 1.0, h_r16, b_k16, 1.0, h_r16, b_k16, 1.0, q_cols, k_cols)
        if not is_blackwell:
            y_h16 = torch.zeros((16, hidden_size), device=device, dtype=dtype)
            b_h16 = torch.zeros((hidden_size, lora_rank), device=device, dtype=dtype)
            fused_lora_b_add_(y_h16, h_r16, b_h16, 1.0, _force_triton=True)
            a_i16 = torch.zeros((lora_rank, inter), device=device, dtype=dtype)
            sw_16 = torch.zeros((16, inter), device=device, dtype=dtype)
            fused_drop_mm_fwd(sw_16, a_i16, 0.05, 1, _force_triton=True)
            fused_add_dropout_mm_(
                y_h16,
                torch.zeros((16, 3 * lora_rank), device=device, dtype=dtype),
                torch.zeros((3 * lora_rank, hidden_size), device=device, dtype=dtype),
                0.05,
                1,
            )
            fused_add_dropout_mm_(
                y_h16,
                h_gu,
                torch.zeros((2 * lora_rank, hidden_size), device=device, dtype=dtype),
                0.05,
                1,
            )
            fused_add_dropout_mm_(
                torch.zeros((16, q_cols), device=device, dtype=dtype),
                h_r16,
                torch.zeros((lora_rank, q_cols), device=device, dtype=dtype),
                0.05,
                1,
            )
            fused_add_dropout_mm_(sw_16, h_r16, a_i16, 0.05, 1)
        elif _tma_available() and lora_rank == 64:
            sw_128 = torch.zeros((128, inter), device=device, dtype=dtype)
            a_i64 = torch.zeros((64, inter), device=device, dtype=dtype)
            h_r128 = torch.zeros((128, 64), device=device, dtype=dtype)
            fused_add_dropout_mm_(sw_128, h_r128, a_i64, 0.05, 1)
            q_128 = torch.zeros((128, q_cols), device=device, dtype=dtype)
            a_q64 = torch.zeros((64, q_cols), device=device, dtype=dtype)
            fused_add_dropout_mm_(q_128, h_r128, a_q64, 0.05, 1)
            if q_cols >= 256 and q_cols % 8 == 0:
                _tma_add_dropout_mm_kernel[(1,)](
                    q_128, h_r128, a_q64, 128, q_cols, 64, q_128.stride(0), h_r128.stride(0), a_q64.stride(0),
                    0, drop_threshold_u32(0.05), 1.0 / 0.95, 1,
                    BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, PERSIST_SMS=_device_num_sms(device), LOOP_STAGES=3,
                    num_warps=8, num_stages=1,
                )
            y_h128 = torch.zeros((128, hidden_size), device=device, dtype=dtype)
            h_gu128 = torch.zeros((128, 128), device=device, dtype=dtype)
            a_gu128 = torch.zeros((128, hidden_size), device=device, dtype=dtype)
            fused_add_dropout_mm_(y_h128, h_gu128, a_gu128, 0.05, 1)
            if inter >= 8192 and inter % 128 == 0:
                for sk, ws in ((1, True), (2, True), (4, True), (4, False)):
                    _launch_tma_drop_mm_fwd(sw_128, a_i64, 0.05, 1, 0, block_m=64, split_k=sk, warp_spec=ws)
            if q_cols >= 4096 and q_cols % 128 == 0:
                _launch_tma_drop_mm_fwd(q_128, a_q64, 0.05, 1, 0, block_m=128, split_k=1, warp_spec=True)
    else:
        _glu_forward(gu[:1, :inter], gu[:1, inter:], GluCombine.silu())
    fused_swiglu_packed_bwd_with_out(gu[:1], dy, write_swiglu_inplace=True)
    fused_swiglu_packed_bwd_with_out(gu[:1], dy, write_swiglu_inplace=True, drop_p=0.05, drop_seed=1)
    fused_swiglu_packed_bwd_with_out(gu[:1], dy, write_swiglu_inplace=False)
    replay_dropped_swiglu_(gu[:1], dy, 0.05, 1, 1)
    expand_swiglu_derivative_(gu[:1], gu[:1].clone(), 1)
    stateless_dropout_(x, 0.05, 1)
    x_strided = torch.zeros((1, hidden_size + 2 * lora_rank), device=device, dtype=dtype)[:, :hidden_size]
    stateless_dropout(x_strided, 0.05, 1)
    stateless_dropout_add_(x, y, 0.05, 1)
    centered_rmsnorm_bwd_dx(y, x, w, rstd, add_to=x, dy_add=y, dy_add_drop_p=0.05, dy_add_seed=1)
    if lora_rank >= 16 and (lora_rank & (lora_rank - 1)) == 0 and dtype in (torch.bfloat16, torch.float16):
        s_t = torch.zeros((16, lora_rank), device=device, dtype=dtype)
        d_t = torch.zeros((16, lora_rank), device=device, dtype=dtype)
        p_s = torch.tensor([s_t.data_ptr()], device=device, dtype=torch.int64)
        p_d = torch.tensor([d_t.data_ptr()], device=device, dtype=torch.int64)
        sc_t = torch.tensor([1.0], device=device, dtype=torch.float32)
        launch_pack_w_aug_2d(p_s, p_d, sc_t, 16, lora_rank, lora_rank, dtype)
        launch_pack_flat_slots(p_s, p_d, 16 * lora_rank, dtype)
        launch_pack_transpose_2d(p_s, p_d, 16, lora_rank, dtype)

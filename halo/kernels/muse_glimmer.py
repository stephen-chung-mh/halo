"""Muse Glimmer Triton kernels: centered (1+w) sandwich RMSNorm, QK-norm+RoPE, sigmoid gate, and SwiGLU backward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.lora_epilogues import (
    _is_blackwell,
    fused_add_dropout_mm_,
    fused_drop_mm_fwd,
    fused_lora_b_add_,
    fused_lora_b_swiglu_fwd,
    fused_qkv_lora_b_add_,
    stateless_dropout,
    stateless_dropout_,
    stateless_dropout_add_,
    warm_lora_epilogue_kernels,
)
from halo.kernels.lowp.frozen_fp8 import (
    _ue8m0_exp_and_inv,
    fused_attn_sigmoid_gate_fp8_fwd,
    fused_post_norm_res_pre_norm_fp8_fwd,
    fused_swiglu_fwd_b32_int4_fp8_drop,
    fused_swiglu_fwd_b128_fp8_drop,
    fused_swiglu_fwd_fp8_drop,
)
from halo.kernels.lowp.nvfp4_adjoint import (
    Nvfp4DelayedPrequantPlan,
    nvfp4_emit_1d_block,
    nvfp4_emit_1d_block_vec4,
    quantize_nvfp4_prefix,
)
from halo.kernels.lowp.precision_plan import ResolvedPrecisionPlan, resolve_precision_plan
from halo.kernels.lowp.quantization import E4M3_MAX
from halo.kernels.masked_lora import (
    drop_threshold_u16,
    fmix32_pair_keep_2d,
    fmix32_pair_keep_row,
    resolve_seed_u32,
    split_drop_seed,
)

__all__ = [
    "centered_rmsnorm_bwd_dx",
    "centered_rmsnorm_fwd",
    "centered_rmsnorm_recompute",
    "expand_swiglu_derivative_",
    "fused_add_dropout_mm_",
    "fused_attn_sigmoid_gate_bwd",
    "fused_attn_sigmoid_gate_fwd",
    "fused_drop_mm_fwd",
    "fused_lora_b_add_",
    "fused_lora_b_swiglu_fwd",
    "fused_o_dx_sigmoid_gate_dao",
    "fused_post_norm_res_fwd",
    "fused_post_norm_res_pre_norm_fwd",
    "fused_post_norm_res_pre_norm_recompute",
    "fused_qkv_lora_b_add_",
    "fused_qkv_qk_norm_scale_rope_bwd",
    "fused_qkv_qk_norm_scale_rope_fwd",
    "fused_sandwich_bwd",
    "fused_swiglu_packed_bwd_with_out",
    "replay_dropped_swiglu_",
    "stateless_dropout",
    "stateless_dropout_",
    "stateless_dropout_add_",
    "warm_muse_glimmer_kernels",
]

_MAX_SINGLE_PASS_HIDDEN = 8192
_ELEM_BLOCK = 2048
_QK_BLOCK_H = 4


def _single_pass_block(hidden: int) -> int:
    return max(64, triton.next_power_of_2(hidden))


# ---------------------------------------------------------------------------
# 1. Centered (1 + w) RMSNorm & Sandwich Residual-Norm Kernels
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _centered_rmsnorm_fwd_1pass(
    x_ptr,
    w_ptr,
    out_ptr,
    drop_out_ptr,
    rstd_ptr,
    seed_ptr,
    stride_x,
    stride_out,
    stride_drop,
    hidden,
    eps,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    HAS_DROP_OUT: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y_dt = ((x * rstd) * (1.0 + w)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + cols, y_dt, mask=mask)
    if HAS_DROP_OUT:
        seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        keep = fmix32_pair_keep_row(
            base_row + row, 0, hidden, seed_u32, thresh_u16.to(tl.uint32), BLOCK, EVEN_WIDTH
        )
        yd_dt = tl.where(keep, y_dt.to(tl.float32) * drop_scale, 0.0).to(drop_out_ptr.dtype.element_ty)
        tl.store(drop_out_ptr + row * stride_drop + cols, yd_dt, mask=mask)


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _centered_rmsnorm_fwd_with_rstd_1pass(
    x_ptr,
    w_ptr,
    rstd_ptr,
    out_ptr,
    seed_ptr,
    stride_x,
    stride_out,
    hidden,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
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
        seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        keep = fmix32_pair_keep_row(
            base_row + row, 0, hidden, seed_u32, thresh_u16.to(tl.uint32), BLOCK, EVEN_WIDTH
        )
        y_dt = tl.where(keep, y_dt.to(tl.float32) * drop_scale, 0.0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + cols, y_dt, mask=mask)


@triton.jit(do_not_specialize=["dy_base_row", "dy_thresh_u16", "dy_drop_scale", "dy_drop_seed"])
def _centered_rmsnorm_bwd_dx_1pass(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    add_ptr,
    residual_ptr,
    dy_add_ptr,
    dx_ptr,
    h_drop_ptr,
    seed_ptr,
    out_q_ptr,
    out_sf_ptr,
    ring_ptr,
    out_s_glob_ptr,
    step_ptr,
    stride_dy,
    stride_x,
    stride_add,
    stride_residual,
    stride_dy_add,
    stride_dx,
    stride_h_drop,
    hidden,
    dy_base_row,
    dy_thresh_u16,
    dy_drop_scale,
    dy_drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    HAS_ADD: tl.constexpr,
    FROM_RESIDUAL: tl.constexpr,
    HAS_DY_ADD: tl.constexpr,
    DY_ADD_DROP: tl.constexpr,
    WRITE_H_DROP: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    EMIT_NVFP4: tl.constexpr = False,
    EMIT_ROW_FP8: tl.constexpr = False,
    HEADROOM: tl.constexpr = 16.0,
    K_SF_PAD: tl.constexpr = 4,
    FMAX: tl.constexpr = 448.0,
    residual_sources=None,
    STORE_MID: tl.constexpr = True,
):
    row = tl.program_id(0).to(tl.int64)
    if EMIT_NVFP4:
        step = tl.load(step_ptr) & 0x7FFFFFFF
        read_idx = step % 3
        write_idx = (step + 1) % 3
        clear_idx = (step + 2) % 3
        prev_amax_i32 = tl.load(ring_ptr + read_idx)
        prev_amax = prev_amax_i32.to(tl.float32, bitcast=True)
        is_valid = (prev_amax > 1e-9) & (prev_amax < 1e30)
        fb_i32 = tl.load(ring_ptr + 3, mask=~is_valid, other=0)
        fb_amax = fb_i32.to(tl.float32, bitcast=True)
        fb_valid = (fb_amax > 1e-9) & (fb_amax < 1e30)
        safe_amax = tl.where(is_valid, prev_amax, tl.where(fb_valid, fb_amax, 1.0))
        s_glob = tl.maximum(safe_amax * HEADROOM * (1.0 / (6.0 * 448.0)), 1e-12)
        inv_s_glob = 1.0 / s_glob
        if row == 0:
            tl.store(out_s_glob_ptr, s_glob)
            tl.store(ring_ptr + clear_idx, prev_amax_i32 & 0)
            tl.store(ring_ptr + 3, prev_amax_i32, mask=is_valid)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    rstd = tl.load(rstd_ptr + row)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    if DY_ADD_DROP:
        seed_u32 = resolve_seed_u32(dy_drop_seed, seed_ptr, HAS_SEED_PTR)
        keep = fmix32_pair_keep_row(
            dy_base_row + row, 0, hidden, seed_u32, dy_thresh_u16.to(tl.uint32), BLOCK, EVEN_WIDTH
        )
    if HAS_DY_ADD:
        da = tl.load(dy_add_ptr + row * stride_dy_add + cols, mask=mask, other=0.0).to(tl.float32)
        if DY_ADD_DROP:
            da = tl.where(keep, da * dy_drop_scale, 0.0)
        dy = (dy + da).to(dy_ptr.dtype.element_ty).to(tl.float32)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    gain = 1.0 + w
    if WRITE_H_DROP:
        h_dt = ((x * rstd) * gain).to(h_drop_ptr.dtype.element_ty)
        if DY_ADD_DROP:
            h_dt = tl.where(keep, h_dt.to(tl.float32) * dy_drop_scale, 0.0).to(h_drop_ptr.dtype.element_ty)
        tl.store(h_drop_ptr + row * stride_h_drop + cols, h_dt, mask=mask)
    dy_w = dy * gain
    if FROM_RESIDUAL:
        if residual_sources is None:
            mid = tl.load(residual_ptr + row * stride_residual + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            res_ptr, y_ptr, w_post_ptr, rstd_post_ptr = residual_sources
            off = row * stride_residual + cols
            y = tl.load(y_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            rstd_post = tl.load(rstd_post_ptr + row)
            res = tl.load(res_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dtype = residual_ptr.dtype.element_ty if STORE_MID else y_ptr.dtype.element_ty
            normed = ((y * rstd_post) * (1.0 + w_post)).to(dtype).to(tl.float32)
            mid_dt = (res + normed).to(dtype)
            if STORE_MID:
                tl.store(residual_ptr + off, mid_dt, mask=mask, eviction_policy="evict_first")
            mid = mid_dt.to(tl.float32)
        u = (x - mid) / tl.where(mask, gain, 1.0)
        u = u * tl.rsqrt(tl.maximum(tl.sum(u * u, axis=0) / hidden, 1.0))
        dx = rstd * (dy_w - u * (tl.sum(dy_w * u, axis=0) / hidden))
    else:
        coeff = rstd * rstd * rstd * (tl.sum(dy_w * x, axis=0) / hidden)
        dx = dy_w * rstd - x * coeff
    if HAS_ADD:
        dx = dx + tl.load(add_ptr + row * stride_add + cols, mask=mask, other=0.0).to(tl.float32)
    dx_dt = dx.to(dx_ptr.dtype.element_ty)
    tl.store(dx_ptr + row * stride_dx + cols, dx_dt, mask=mask)
    if EMIT_NVFP4:
        dx_q_in = tl.where(mask, dx_dt.to(tl.float32), 0.0)
        if BLOCK >= 64:
            row_max = nvfp4_emit_1d_block_vec4(
                dx_q_in, row, 0, hidden, hidden, out_q_ptr, out_sf_ptr, s_glob, inv_s_glob, K_SF_PAD, BLOCK
            )
        else:
            row_max = nvfp4_emit_1d_block(
                dx_q_in, row, 0, hidden, hidden, out_q_ptr, out_sf_ptr, s_glob, inv_s_glob, K_SF_PAD, BLOCK
            )
        row_max_safe = tl.where((row_max == row_max) & (row_max < 1e30), row_max, 0.0)
        row_max_i32 = row_max_safe.to(tl.int32, bitcast=True)
        if row_max_i32 > tl.load(ring_ptr + write_idx, cache_modifier=".cg"):
            tl.atomic_max(ring_ptr + write_idx, row_max_i32)
    elif EMIT_ROW_FP8:
        dx_q_in = tl.where(mask, dx_dt.to(tl.float32), 0.0)
        amax = tl.max(tl.abs(dx_q_in), axis=0)
        scale = tl.where(amax > 0.0, amax / FMAX, 1.0)
        inv = tl.where(amax > 0.0, FMAX / amax, 1.0)
        tl.store(out_q_ptr + row * hidden + cols, (dx_q_in * inv).to(tl.float8e4nv), mask=mask)
        tl.store(out_sf_ptr + row, scale)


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


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _post_norm_res_pre_norm_fwd_1pass(
    res_ptr,
    y_ptr,
    w_post_ptr,
    w_pre_ptr,
    x_mid_ptr,
    h_next_ptr,
    h_next_drop_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    seed_ptr,
    q_fp8_ptr,
    s_fp8_ptr,
    stride_row,
    stride_h_next,
    stride_h_next_drop,
    hidden,
    eps_post,
    eps_pre,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    USE_SAVED_RSTD: tl.constexpr,
    WRITE_X_MID: tl.constexpr,
    WRITE_H_NEXT: tl.constexpr,
    HAS_DROPOUT_NEXT: tl.constexpr,
    WRITE_H_NEXT_DROP: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    EMIT_ROW_FP8: tl.constexpr = False,
    FMAX: tl.constexpr = 448.0,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    off = row * stride_row + cols
    y = tl.load(y_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if USE_SAVED_RSTD:
        rstd_post = tl.load(rstd_post_ptr + row)
    else:
        rstd_post = tl.rsqrt(tl.sum(y * y, axis=0) / hidden + eps_post)
        tl.store(rstd_post_ptr + row, rstd_post)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    out_dt = x_mid_ptr.dtype.element_ty
    normed = ((y * rstd_post) * (1.0 + w_post)).to(out_dt).to(tl.float32)
    res = tl.load(res_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x_mid_dt = (res + normed).to(out_dt)
    if WRITE_X_MID:
        tl.store(x_mid_ptr + off, x_mid_dt, mask=mask, eviction_policy="evict_first")
    if WRITE_H_NEXT:
        x_mid = x_mid_dt.to(tl.float32)
        if USE_SAVED_RSTD:
            rstd_pre = tl.load(rstd_pre_ptr + row)
        else:
            rstd_pre = tl.rsqrt(tl.sum(x_mid * x_mid, axis=0) / hidden + eps_pre)
            tl.store(rstd_pre_ptr + row, rstd_pre)
        w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        h_next_dt = ((x_mid * rstd_pre) * (1.0 + w_pre)).to(h_next_ptr.dtype.element_ty)
        if EMIT_ROW_FP8:
            h_f32 = tl.where(mask, h_next_dt.to(tl.float32), 0.0)
            amax = tl.max(tl.abs(h_f32), axis=0)
            scale = tl.where(amax > 0.0, amax / FMAX, 1.0)
            inv = tl.where(amax > 0.0, FMAX / amax, 1.0)
            tl.store(q_fp8_ptr + row * hidden + cols, (h_f32 * inv).to(tl.float8e4nv), mask=mask, eviction_policy="evict_first")
            tl.store(s_fp8_ptr + row, scale)
        if WRITE_H_NEXT_DROP:
            if not EMIT_ROW_FP8:
                tl.store(h_next_ptr + row * stride_h_next + cols, h_next_dt, mask=mask, eviction_policy="evict_first")
            seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
            keep = fmix32_pair_keep_row(
                base_row + row, 0, hidden, seed_u32, thresh_u16.to(tl.uint32), BLOCK, EVEN_WIDTH
            )
            h_drop_dt = tl.where(keep, h_next_dt.to(tl.float32) * drop_scale, 0.0).to(h_next_drop_ptr.dtype.element_ty)
            tl.store(h_next_drop_ptr + row * stride_h_next_drop + cols, h_drop_dt, mask=mask, eviction_policy="evict_first")
        else:
            if HAS_DROPOUT_NEXT:
                seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
                keep = fmix32_pair_keep_row(
                    base_row + row, 0, hidden, seed_u32, thresh_u16.to(tl.uint32), BLOCK, EVEN_WIDTH
                )
                h_next_dt = tl.where(keep, h_next_dt.to(tl.float32) * drop_scale, 0.0).to(h_next_ptr.dtype.element_ty)
            tl.store(h_next_ptr + row * stride_h_next + cols, h_next_dt, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _post_norm_res_pre_norm_fwd_tiled(
    res_ptr,
    y_ptr,
    w_post_ptr,
    w_pre_ptr,
    x_mid_ptr,
    h_next_ptr,
    h_next_drop_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    seed_ptr,
    stride_row,
    stride_h_next,
    stride_h_next_drop,
    eps_post,
    eps_pre,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_H_NEXT_DROP: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_BLOCK: tl.constexpr,
):
    """Sub-frame L1-tiled sandwich RMSNorm forward eliminating next_power_of_2(H) register walls."""
    row = tl.program_id(0).to(tl.int64)
    row_off = row * stride_row
    out_dt = x_mid_ptr.dtype.element_ty

    acc_y2 = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for c0 in tl.static_range(0, HIDDEN, BLOCK_K):
        cols = c0 + tl.arange(0, BLOCK_K)
        if EVEN_BLOCK:
            y = tl.load(y_ptr + row_off + cols, eviction_policy="evict_last").to(tl.float32)
        else:
            y = tl.load(y_ptr + row_off + cols, mask=cols < HIDDEN, other=0.0, eviction_policy="evict_last").to(
                tl.float32
            )
        acc_y2 += y * y
    rstd_post = tl.rsqrt(tl.sum(acc_y2, axis=0) / HIDDEN + eps_post)
    tl.store(rstd_post_ptr + row, rstd_post)

    acc_x2 = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for c0 in tl.static_range(0, HIDDEN, BLOCK_K):
        cols = c0 + tl.arange(0, BLOCK_K)
        if EVEN_BLOCK:
            y = tl.load(y_ptr + row_off + cols, eviction_policy="evict_first").to(tl.float32)
            w_post = tl.load(w_post_ptr + cols, eviction_policy="evict_last").to(tl.float32)
            res = tl.load(res_ptr + row_off + cols, eviction_policy="evict_first").to(tl.float32)
            normed = ((y * rstd_post) * (1.0 + w_post)).to(out_dt).to(tl.float32)
            x_mid_dt = (res + normed).to(out_dt)
            tl.store(x_mid_ptr + row_off + cols, x_mid_dt, eviction_policy="evict_last")
            xm = x_mid_dt.to(tl.float32)
        else:
            m = cols < HIDDEN
            y = tl.load(y_ptr + row_off + cols, mask=m, other=0.0, eviction_policy="evict_first").to(tl.float32)
            w_post = tl.load(w_post_ptr + cols, mask=m, other=0.0, eviction_policy="evict_last").to(tl.float32)
            res = tl.load(res_ptr + row_off + cols, mask=m, other=0.0, eviction_policy="evict_first").to(tl.float32)
            normed = ((y * rstd_post) * (1.0 + w_post)).to(out_dt).to(tl.float32)
            x_mid_dt = (res + normed).to(out_dt)
            tl.store(x_mid_ptr + row_off + cols, x_mid_dt, mask=m, eviction_policy="evict_last")
            xm = tl.where(m, x_mid_dt.to(tl.float32), 0.0)
        acc_x2 += xm * xm
    rstd_pre = tl.rsqrt(tl.sum(acc_x2, axis=0) / HIDDEN + eps_pre)
    tl.store(rstd_pre_ptr + row, rstd_pre)

    seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR) if WRITE_H_NEXT_DROP else tl.full((), 0, tl.uint32)
    h_off = row * stride_h_next
    hd_off = row * stride_h_next_drop
    for c0 in tl.static_range(0, HIDDEN, BLOCK_K):
        cols = c0 + tl.arange(0, BLOCK_K)
        if EVEN_BLOCK:
            xm = tl.load(x_mid_ptr + row_off + cols, eviction_policy="evict_first").to(tl.float32)
            w_pre = tl.load(w_pre_ptr + cols, eviction_policy="evict_last").to(tl.float32)
            h_dt = ((xm * rstd_pre) * (1.0 + w_pre)).to(h_next_ptr.dtype.element_ty)
            tl.store(h_next_ptr + h_off + cols, h_dt, eviction_policy="evict_first")
            if WRITE_H_NEXT_DROP:
                keep = fmix32_pair_keep_row(
                    base_row + row, c0, HIDDEN, seed_u32, thresh_u16.to(tl.uint32), BLOCK_K, EVEN_WIDTH
                )
                hd_dt = tl.where(keep, h_dt.to(tl.float32) * drop_scale, 0.0).to(h_next_drop_ptr.dtype.element_ty)
                tl.store(h_next_drop_ptr + hd_off + cols, hd_dt, eviction_policy="evict_first")
        else:
            m = cols < HIDDEN
            xm = tl.load(x_mid_ptr + row_off + cols, mask=m, other=0.0, eviction_policy="evict_first").to(tl.float32)
            w_pre = tl.load(w_pre_ptr + cols, mask=m, other=0.0, eviction_policy="evict_last").to(tl.float32)
            h_dt = ((xm * rstd_pre) * (1.0 + w_pre)).to(h_next_ptr.dtype.element_ty)
            tl.store(h_next_ptr + h_off + cols, h_dt, mask=m, eviction_policy="evict_first")
            if WRITE_H_NEXT_DROP:
                keep = fmix32_pair_keep_row(
                    base_row + row, c0, HIDDEN, seed_u32, thresh_u16.to(tl.uint32), BLOCK_K, EVEN_WIDTH
                )
                hd_dt = tl.where(keep, h_dt.to(tl.float32) * drop_scale, 0.0).to(h_next_drop_ptr.dtype.element_ty)
                tl.store(h_next_drop_ptr + hd_off + cols, hd_dt, mask=m, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _post_norm_res_pre_norm_fwd_tiled_fp8_1x128(
    res_ptr,
    y_ptr,
    w_post_ptr,
    w_pre_ptr,
    x_mid_ptr,
    h_next_ptr,
    h_next_drop_ptr,
    q_ptr,
    sf_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    seed_ptr,
    stride_row,
    stride_h_next,
    stride_h_next_drop,
    stride_q,
    sf_stride_m,
    sf_stride_g,
    sf_stride_t,
    eps_post,
    eps_pre,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_H_NEXT_BF16: tl.constexpr,
    WRITE_H_NEXT_DROP: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    HIDDEN: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
    SF_TILE_ROWS: tl.constexpr = 0,
):
    """Sub-frame 512-wide (4x128 = 1 int32 UE8M0 word/tile) Blackwell NormFwd -> 1x128 FP8 + Drop (66 regs, 0 spills)."""
    row = tl.program_id(0).to(tl.int64)
    row_off = row * stride_row
    out_dt = x_mid_ptr.dtype.element_ty

    acc_y2 = tl.zeros((512,), dtype=tl.float32)
    for c0 in tl.static_range(0, HIDDEN, 512):
        cols = c0 + tl.arange(0, 512)
        y = tl.load(y_ptr + row_off + cols, eviction_policy="evict_last").to(tl.float32)
        acc_y2 += y * y
    rstd_post = tl.rsqrt(tl.sum(acc_y2, axis=0) / HIDDEN + eps_post)
    tl.store(rstd_post_ptr + row, rstd_post)

    acc_x2 = tl.zeros((512,), dtype=tl.float32)
    for c0 in tl.static_range(0, HIDDEN, 512):
        cols = c0 + tl.arange(0, 512)
        y = tl.load(y_ptr + row_off + cols, eviction_policy="evict_first").to(tl.float32)
        w_post = tl.load(w_post_ptr + cols, eviction_policy="evict_last").to(tl.float32)
        res = tl.load(res_ptr + row_off + cols, eviction_policy="evict_first").to(tl.float32)
        normed = ((y * rstd_post) * (1.0 + w_post)).to(out_dt).to(tl.float32)
        x_mid_dt = (res + normed).to(out_dt)
        tl.store(x_mid_ptr + row_off + cols, x_mid_dt, eviction_policy="evict_last")
        xm = x_mid_dt.to(tl.float32)
        acc_x2 += xm * xm
    rstd_pre = tl.rsqrt(tl.sum(acc_x2, axis=0) / HIDDEN + eps_pre)
    tl.store(rstd_pre_ptr + row, rstd_pre)

    seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR) if WRITE_H_NEXT_DROP else tl.full((), 0, tl.uint32)
    shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
    h_off = row * stride_h_next
    hd_off = row * stride_h_next_drop
    q_off = row * stride_q
    if SF_TILE_ROWS > 0:
        sf_row_off = (row // SF_TILE_ROWS) * sf_stride_t + (row % SF_TILE_ROWS) * sf_stride_m
    else:
        sf_row_off = row * sf_stride_m
    for g in tl.static_range(0, HIDDEN // 512):
        c0 = g * 512
        cols = c0 + tl.arange(0, 512)
        xm = tl.load(x_mid_ptr + row_off + cols, eviction_policy="evict_first").to(tl.float32)
        w_pre = tl.load(w_pre_ptr + cols, eviction_policy="evict_last").to(tl.float32)
        h_dt = ((xm * rstd_pre) * (1.0 + w_pre)).to(out_dt)
        if WRITE_H_NEXT_BF16:
            tl.store(h_next_ptr + h_off + cols, h_dt, eviction_policy="evict_first")
        h_f32 = h_dt.to(tl.float32)
        val_2d = tl.reshape(h_f32, (4, 128))
        amax = tl.max(tl.abs(val_2d), axis=1)
        exp, inv = _ue8m0_exp_and_inv(amax, FLOOR, FMAX)
        q_1d = tl.reshape((val_2d * inv[:, None]).to(tl.float8e4nv), (512,))
        tl.store(q_ptr + q_off + cols, q_1d, eviction_policy="evict_first")
        packed = tl.sum((exp.to(tl.uint32) & tl.full((), 0xFF, tl.uint32)) << shifts, axis=0).to(tl.int32)
        tl.store(sf_ptr + sf_row_off + tl.full((), g, tl.int64) * sf_stride_g, packed)
        if WRITE_H_NEXT_DROP:
            keep = fmix32_pair_keep_row(
                base_row + row, c0, HIDDEN, seed_u32, thresh_u16.to(tl.uint32), 512, EVEN_WIDTH
            )
            hd_dt = tl.where(keep, h_f32 * drop_scale, 0.0).to(h_next_drop_ptr.dtype.element_ty)
            tl.store(h_next_drop_ptr + hd_off + cols, hd_dt, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _post_norm_res_pre_norm_fwd_1pass_fp8_1x128(
    res_ptr,
    y_ptr,
    w_post_ptr,
    w_pre_ptr,
    x_mid_ptr,
    h_next_ptr,
    h_next_drop_ptr,
    q_ptr,
    sf_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    seed_ptr,
    stride_row,
    stride_h_next,
    stride_h_next_drop,
    stride_q,
    sf_stride_m,
    sf_stride_g,
    sf_stride_t,
    eps_post,
    eps_pre,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_X_MID: tl.constexpr,
    WRITE_H_NEXT_BF16: tl.constexpr,
    WRITE_H_NEXT_DROP: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
    SF_TILE_ROWS: tl.constexpr = 0,
):
    """Single-pass Blackwell NormFwd -> 1x128 UE8M0 FP8 + Drop for small-M (<=2048) or non-512-multiple widths."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    off = row * stride_row + cols
    y = tl.load(y_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd_post = tl.rsqrt(tl.sum(y * y, axis=0) / HIDDEN + eps_post)
    tl.store(rstd_post_ptr + row, rstd_post)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    out_dt = x_mid_ptr.dtype.element_ty
    normed = ((y * rstd_post) * (1.0 + w_post)).to(out_dt).to(tl.float32)
    res = tl.load(res_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x_mid_dt = (res + normed).to(out_dt)
    if WRITE_X_MID:
        tl.store(x_mid_ptr + off, x_mid_dt, mask=mask, eviction_policy="evict_first")
    x_mid = tl.where(mask, x_mid_dt.to(tl.float32), 0.0)
    rstd_pre = tl.rsqrt(tl.sum(x_mid * x_mid, axis=0) / HIDDEN + eps_pre)
    tl.store(rstd_pre_ptr + row, rstd_pre)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    h_dt = ((x_mid * rstd_pre) * (1.0 + w_pre)).to(out_dt)
    if WRITE_H_NEXT_BF16:
        tl.store(h_next_ptr + row * stride_h_next + cols, h_dt, mask=mask, eviction_policy="evict_first")
    h_f32 = tl.where(mask, h_dt.to(tl.float32), 0.0)
    val_2d = tl.reshape(h_f32, (BLOCK // 128, 128))
    amax = tl.max(tl.abs(val_2d), axis=1)
    exp, inv = _ue8m0_exp_and_inv(amax, FLOOR, FMAX)
    q_1d = tl.reshape((val_2d * inv[:, None]).to(tl.float8e4nv), (BLOCK,))
    tl.store(q_ptr + row * stride_q + cols, q_1d, mask=mask, eviction_policy="evict_first")
    blk_idx = tl.reshape(tl.arange(0, BLOCK // 128), (BLOCK // 512, 4))
    exp_u32 = tl.where(
        blk_idx < (HIDDEN // 128),
        tl.reshape(exp.to(tl.uint32) & tl.full((), 0xFF, tl.uint32), (BLOCK // 512, 4)),
        0,
    )
    shifts = (tl.arange(0, 4) * 8).to(tl.uint32)[None, :]
    packed = tl.sum(exp_u32 << shifts, axis=1).to(tl.int32)
    g_offs = tl.arange(0, BLOCK // 512)
    ng = (HIDDEN // 128 + 3) // 4
    if SF_TILE_ROWS > 0:
        sf_row_off = (row // SF_TILE_ROWS) * sf_stride_t + (row % SF_TILE_ROWS) * sf_stride_m
    else:
        sf_row_off = row * sf_stride_m
    tl.store(sf_ptr + sf_row_off + g_offs.to(tl.int64) * sf_stride_g, packed, mask=g_offs < ng)
    if WRITE_H_NEXT_DROP:
        seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        keep = fmix32_pair_keep_row(base_row + row, 0, HIDDEN, seed_u32, thresh_u16.to(tl.uint32), BLOCK, EVEN_WIDTH)
        hd_dt = tl.where(keep, h_f32 * drop_scale, 0.0).to(h_next_drop_ptr.dtype.element_ty)
        tl.store(h_next_drop_ptr + row * stride_h_next_drop + cols, hd_dt, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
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
    h_pre_drop_ptr,
    seed_ptr,
    out_q_ptr,
    out_sf_ptr,
    stride_dh2,
    stride_row,
    stride_h_pre,
    hidden,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    FROM_RESIDUAL: tl.constexpr,
    WRITE_H_PRE_DROP: tl.constexpr,
    HAS_DROP_PRE: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    RECOMPUTE_X_MID: tl.constexpr = False,
    EMIT_ROW_FP8: tl.constexpr = False,
    FMAX: tl.constexpr = 448.0,
):
    """Fused backward for ``x_mid = x_in + post_norm(y_o); h2 = pre_norm(x_mid)`` (supports inverted/recomputed residual)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    off = row * stride_row + cols
    out_dt = dx_mid_out_ptr.dtype.element_ty

    if RECOMPUTE_X_MID:
        rstd_post = tl.load(rstd_post_ptr + row)
        y_o_dt = tl.load(y_o_ptr + off, mask=mask, other=0.0)
        w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        gain_post = 1.0 + w_post
        normed = ((y_o_dt.to(tl.float32) * rstd_post) * gain_post).to(out_dt).to(tl.float32)
        x_in = tl.load(x_mid_ptr + off, mask=mask, other=0.0).to(tl.float32)
        x_mid_dt = (x_in + normed).to(out_dt)
    else:
        x_mid_dt = tl.load(x_mid_ptr + off, mask=mask, other=0.0)

    rstd_pre = tl.load(rstd_pre_ptr + row)
    dh2_dt = tl.load(dh2_ptr + row * stride_dh2 + cols, mask=mask, other=0.0)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    gain_pre = 1.0 + w_pre
    if WRITE_H_PRE_DROP:
        h_pre_dt = ((x_mid_dt.to(tl.float32) * rstd_pre) * gain_pre).to(h_pre_drop_ptr.dtype.element_ty)
        if HAS_DROP_PRE:
            seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
            keep = fmix32_pair_keep_row(
                base_row + row, 0, hidden, seed_u32, thresh_u16.to(tl.uint32), BLOCK, EVEN_WIDTH
            )
            h_pre_dt = tl.where(keep, h_pre_dt.to(tl.float32) * drop_scale, 0.0).to(h_pre_drop_ptr.dtype.element_ty)
        tl.store(h_pre_drop_ptr + row * stride_h_pre + cols, h_pre_dt, mask=mask)
    dh2_w = dh2_dt.to(tl.float32) * gain_pre
    coeff_pre = rstd_pre * rstd_pre * rstd_pre * (tl.sum(dh2_w * x_mid_dt.to(tl.float32), axis=0) / hidden)
    dx_from_h2 = dh2_w * rstd_pre - x_mid_dt.to(tl.float32) * coeff_pre

    dx_res = tl.load(dx_res_ptr + off, mask=mask, other=0.0)
    dx_mid_dt = dx_res + dx_from_h2.to(out_dt)
    tl.store(dx_mid_out_ptr + off, dx_mid_dt, mask=mask)

    dx_mid = dx_mid_dt.to(tl.float32)
    if not RECOMPUTE_X_MID:
        rstd_post = tl.load(rstd_post_ptr + row)
        y_o_dt = tl.load(y_o_ptr + off, mask=mask, other=0.0)
        w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        gain_post = 1.0 + w_post
    dx_mid_w = dx_mid * gain_post
    if FROM_RESIDUAL:
        u = tl.where(mask, (x_mid_dt.to(tl.float32) - y_o_dt.to(tl.float32)) / tl.where(mask, gain_post, 1.0), 0.0)
        dy_o = rstd_post * (dx_mid_w - u * (tl.sum(dx_mid_w * u, axis=0) / hidden))
    else:
        coeff_post = rstd_post * rstd_post * rstd_post * (tl.sum(dx_mid_w * y_o_dt.to(tl.float32), axis=0) / hidden)
        dy_o = dx_mid_w * rstd_post - y_o_dt.to(tl.float32) * coeff_post
    dy_o_dt = dy_o.to(dy_o_out_ptr.dtype.element_ty)
    tl.store(dy_o_out_ptr + off, dy_o_dt, mask=mask)
    if EMIT_ROW_FP8:
        dy_o_f = tl.where(mask, dy_o_dt.to(tl.float32), 0.0)
        amax = tl.max(tl.abs(dy_o_f), axis=0)
        scale = tl.where(amax > 0.0, amax / FMAX, 1.0)
        inv = tl.where(amax > 0.0, FMAX / amax, 1.0)
        tl.store(out_q_ptr + row * hidden + cols, (dy_o_f * inv).to(tl.float8e4nv), mask=mask)
        tl.store(out_sf_ptr + row, scale)


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _sandwich_bwd_tiled_kernel(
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
    h_pre_drop_ptr,
    seed_ptr,
    stride_dh2,
    stride_row,
    stride_h_pre,
    hidden,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    FROM_RESIDUAL: tl.constexpr,
    RECOMPUTE_X_MID: tl.constexpr,
    WRITE_H_PRE_DROP: tl.constexpr,
    HAS_DROP_PRE: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Sub-frame tiled sandwich backward for SM100+ wide hidden dims (safe under ``h_pre_drop_out is dh2``)."""
    row = tl.program_id(0).to(tl.int64)
    rstd_pre = tl.load(rstd_pre_ptr + row)
    rstd_post = tl.load(rstd_post_ptr + row)
    out_dt = dx_mid_out_ptr.dtype.element_ty
    if HAS_DROP_PRE:
        seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        thr_u32 = thresh_u16.to(tl.uint32)

    acc_pre = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for c0 in tl.range(0, hidden, BLOCK_K, loop_unroll_factor=1):
        cols = c0 + tl.arange(0, BLOCK_K)
        mask = cols < hidden
        off = row * stride_row + cols
        if RECOMPUTE_X_MID:
            yo = tl.load(y_o_ptr + off, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            gpost = 1.0 + tl.load(w_post_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            normed = ((yo * rstd_post) * gpost).to(out_dt).to(tl.float32)
            xin = tl.load(x_mid_ptr + off, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            xm = (xin + normed).to(out_dt).to(tl.float32)
        else:
            xm = tl.load(x_mid_ptr + off, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        dh2 = tl.load(dh2_ptr + row * stride_dh2 + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(
            tl.float32
        )
        gp = 1.0 + tl.load(w_pre_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        acc_pre += (dh2 * gp) * xm
    coeff_pre = rstd_pre * rstd_pre * rstd_pre * (tl.sum(acc_pre, axis=0) / hidden)

    acc_post = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for c0 in tl.range(0, hidden, BLOCK_K, loop_unroll_factor=1):
        cols = c0 + tl.arange(0, BLOCK_K)
        mask = cols < hidden
        off = row * stride_row + cols
        yo = tl.load(y_o_ptr + off, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        gpost = 1.0 + tl.load(w_post_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        if RECOMPUTE_X_MID:
            normed = ((yo * rstd_post) * gpost).to(out_dt).to(tl.float32)
            xin = tl.load(x_mid_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            xm = (xin + normed).to(out_dt).to(tl.float32)
        else:
            xm = tl.load(x_mid_ptr + off, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        dh2 = tl.load(dh2_ptr + row * stride_dh2 + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        gp = 1.0 + tl.load(w_pre_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        dx_from_h2 = (dh2 * gp) * rstd_pre - xm * coeff_pre
        dx_res = tl.load(dx_res_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first")
        dx_mid_dt = dx_res + dx_from_h2.to(out_dt)
        tl.store(dx_mid_out_ptr + off, dx_mid_dt, mask=mask, eviction_policy="evict_last")
        if WRITE_H_PRE_DROP:
            h_pre_dt = ((xm * rstd_pre) * gp).to(h_pre_drop_ptr.dtype.element_ty)
            if HAS_DROP_PRE:
                keep = fmix32_pair_keep_row(base_row + row, c0, hidden, seed_u32, thr_u32, BLOCK_K, EVEN_WIDTH)
                h_pre_dt = tl.where(keep, h_pre_dt.to(tl.float32) * drop_scale, 0.0).to(h_pre_drop_ptr.dtype.element_ty)
            tl.store(h_pre_drop_ptr + row * stride_h_pre + cols, h_pre_dt, mask=mask, eviction_policy="evict_first")
        dx_mid = tl.where(mask, dx_mid_dt.to(tl.float32), 0.0)
        if FROM_RESIDUAL:
            acc_post += (dx_mid * gpost) * ((xm - yo) / tl.where(mask, gpost, 1.0))
        else:
            acc_post += (dx_mid * gpost) * yo
    coeff_post = (
        (tl.sum(acc_post, axis=0) / hidden)
        if FROM_RESIDUAL
        else (rstd_post * rstd_post * rstd_post * (tl.sum(acc_post, axis=0) / hidden))
    )

    for c0 in tl.range(0, hidden, BLOCK_K, loop_unroll_factor=1):
        cols = c0 + tl.arange(0, BLOCK_K)
        mask = cols < hidden
        off = row * stride_row + cols
        dx_mid = tl.load(dx_mid_out_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        yo = tl.load(y_o_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        gpost = 1.0 + tl.load(w_post_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        if FROM_RESIDUAL:
            xm = tl.load(x_mid_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            u = (xm - yo) / tl.where(mask, gpost, 1.0)
            dy_o = rstd_post * (dx_mid * gpost - u * coeff_post)
        else:
            dy_o = (dx_mid * gpost) * rstd_post - yo * coeff_post
        tl.store(dy_o_out_ptr + off, dy_o.to(dy_o_out_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")


def centered_rmsnorm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
    drop_out: torch.Tensor | None = None,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(y, rstd)`` for ``y = ((x * rstd) * (1 + w)).to(x.dtype)`` over ``[T, H]``, optionally emitting dropped output."""
    rows, hidden = x.shape
    has_drop_out = drop_out is not None and drop_p > 0.0
    if x.is_cuda and hidden <= _MAX_SINGLE_PASS_HIDDEN:
        dst = torch.empty_like(x) if out is None else out
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        drop_arg = drop_out if has_drop_out else dst
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, x.device)
        _centered_rmsnorm_fwd_1pass[(rows,)](
            x,
            weight,
            dst,
            drop_arg,
            rstd,
            seed_ptr,
            x.stride(0),
            dst.stride(0),
            drop_arg.stride(0),
            hidden,
            eps,
            int(base_row),
            drop_threshold_u16(drop_p) if has_drop_out else 0,
            float(1.0 / (1.0 - drop_p)) if has_drop_out else 1.0,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            HAS_DROP_OUT=has_drop_out,
            EVEN_WIDTH=(hidden % 2 == 0),
            BLOCK=_single_pass_block(hidden),
            num_warps=8,
        )
        return dst, rstd
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1) + eps)
    res = (xf * rstd.unsqueeze(-1) * (1.0 + weight.float())).to(x.dtype)
    if out is not None:
        out.copy_(res)
        dst = out
    else:
        dst = res
    if has_drop_out:
        stateless_dropout(dst, drop_p, drop_seed, base_row=base_row, out=drop_out)
    elif drop_out is not None:
        drop_out.copy_(dst)
    return dst, rstd


def centered_rmsnorm_recompute(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    *,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
) -> torch.Tensor:
    """Recompute ``y`` from saved ``x`` and ``rstd`` with zero reduction and optional fused Philox dropout."""
    rows, hidden = x.shape
    has_drop = drop_p > 0.0
    if x.is_cuda and hidden <= _MAX_SINGLE_PASS_HIDDEN:
        out = torch.empty_like(x)
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, x.device)
        _centered_rmsnorm_fwd_with_rstd_1pass[(rows,)](
            x,
            weight,
            rstd,
            out,
            seed_ptr,
            x.stride(0),
            out.stride(0),
            hidden,
            int(base_row),
            drop_threshold_u16(drop_p),
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            HAS_DROPOUT=has_drop,
            EVEN_WIDTH=(hidden % 2 == 0),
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
    residual_sources: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    dy_add: torch.Tensor | None = None,
    dy_add_drop_p: float = 0.0,
    dy_add_seed: int | torch.Tensor = 0,
    dy_add_base_row: int = 0,
    h_drop_out: torch.Tensor | None = None,
    nvfp4_plan: Nvfp4DelayedPrequantPlan | None = None,
    row_fp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Centered RMSNorm input gradient with optional dropout, residual inversion and quantized outputs.

    Given (skip, y, post_weight, post_rstd) in residual_sources, consume the rounded midpoint in the
    inverse gradient. Supplying residual also writes the midpoint there for a later reader.
    """
    if nvfp4_plan is not None and row_fp8_out is not None:
        raise ValueError("nvfp4_plan and row_fp8_out cannot both be provided")
    rows, hidden = x.shape
    if residual_sources is not None:
        if residual is not None and not residual.is_contiguous():
            raise ValueError("reconstructing the midpoint requires a contiguous residual output")
        residual_sources = tuple(t.contiguous() for t in residual_sources)
    invert = residual is not None or residual_sources is not None
    has_dy_add = dy_add is not None
    write_h_drop = h_drop_out is not None
    dy_add_drop = (has_dy_add or write_h_drop) and dy_add_drop_p > 0.0
    emit_nvfp4 = nvfp4_plan is not None
    emit_row_fp8 = row_fp8_out is not None
    if x.is_cuda and hidden <= _MAX_SINGLE_PASS_HIDDEN:
        if invert:
            x, dy = x.contiguous(), dy.contiguous()
            if residual is not None:
                residual = residual.contiguous()
        dx = torch.empty_like(x)
        has_add = add_to is not None
        add_arg = add_to if has_add else x
        residual_arg = residual if residual is not None else x
        dy_add_arg = dy_add if has_dy_add else x
        h_drop_arg = h_drop_out if write_h_drop else x
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(dy_add_seed, x.device)
        if emit_nvfp4:
            out_q_arg = nvfp4_plan.out_q
            out_sf_arg = nvfp4_plan.out_sf
            ring_arg = nvfp4_plan.ring
            s_glob_arg = nvfp4_plan.s_glob_buf
            step_arg = nvfp4_plan.step_ptr
            headroom_arg = nvfp4_plan.headroom
            k_sf_pad_arg = nvfp4_plan.k_sf_pad
        elif emit_row_fp8:
            out_q_arg, out_sf_arg = row_fp8_out
            ring_arg = step_arg = s_glob_arg = rstd
            headroom_arg = 16.0
            k_sf_pad_arg = 4
        else:
            out_q_arg = out_sf_arg = ring_arg = s_glob_arg = step_arg = rstd
            headroom_arg = 16.0
            k_sf_pad_arg = 4
        warps = 8 if (emit_nvfp4 and residual_sources is None) else (16 if (hidden > 4096 and (invert or has_dy_add)) else 8)
        _centered_rmsnorm_bwd_dx_1pass[(rows,)](
            dy,
            x,
            weight.contiguous(),
            rstd.contiguous(),
            add_arg,
            residual_arg,
            dy_add_arg,
            dx,
            h_drop_arg,
            seed_ptr,
            out_q_arg,
            out_sf_arg,
            ring_arg,
            s_glob_arg,
            step_arg,
            dy.stride(0),
            x.stride(0),
            add_arg.stride(0),
            residual_arg.stride(0),
            dy_add_arg.stride(0),
            dx.stride(0),
            h_drop_arg.stride(0),
            hidden,
            int(dy_add_base_row),
            drop_threshold_u16(dy_add_drop_p) if dy_add_drop else 0,
            float(1.0 / (1.0 - dy_add_drop_p)) if dy_add_drop else 1.0,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            HAS_ADD=has_add,
            FROM_RESIDUAL=invert,
            HAS_DY_ADD=has_dy_add,
            DY_ADD_DROP=dy_add_drop,
            WRITE_H_DROP=write_h_drop,
            EVEN_WIDTH=(hidden % 2 == 0),
            BLOCK=_single_pass_block(hidden),
            EMIT_NVFP4=emit_nvfp4,
            EMIT_ROW_FP8=emit_row_fp8,
            HEADROOM=headroom_arg,
            K_SF_PAD=k_sf_pad_arg,
            FMAX=E4M3_MAX,
            residual_sources=residual_sources,
            STORE_MID=residual is not None,
            num_warps=warps,
        )
        return dx
    if emit_nvfp4 or emit_row_fp8:
        raise ValueError("nvfp4_plan and row_fp8_out require CUDA with hidden <= 8192")
    dy_eff = dy
    if has_dy_add:
        dy_eff = dy.clone()
        stateless_dropout_add_(dy_eff, dy_add, dy_add_drop_p, dy_add_seed, base_row=dy_add_base_row)
    xf = x.float()
    scale = 1.0 + weight.float()
    dy_w = dy_eff.float() * scale
    if write_h_drop:
        h_val = ((xf * rstd.unsqueeze(-1)) * scale).to(h_drop_out.dtype)
        if dy_add_drop_p > 0.0:
            stateless_dropout(h_val, dy_add_drop_p, dy_add_seed, base_row=dy_add_base_row, out=h_drop_out)
        else:
            h_drop_out.copy_(h_val)
    if residual_sources is not None:
        skip, y, w_post, rstd_post = residual_sources
        mid = skip + centered_rmsnorm_recompute(y, w_post, rstd_post)
        residual = mid if residual is None else residual.copy_(mid)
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
    h_next_drop_out: torch.Tensor | None = None,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    row_fp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    fp8_1x128_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    fp8_1x128_tile_rows: int = 0,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(x_mid_or_None, h_next, rstd_post, rstd_pre)`` in one fused pass, optionally filling
    ``h_next_drop_out = stateless_dropout(h_next, drop_p, drop_seed)``, Hopper rowwise FP8 ``row_fp8_out``,
    or Blackwell 1x128 packed UE8M0 FP8 ``fp8_1x128_out`` (supporting per-tile 3D ``sf`` when ``fp8_1x128_tile_rows > 0``)."""
    rows, hidden = y.shape
    write_drop = h_next_drop_out is not None and drop_p > 0.0
    emit_row_fp8 = row_fp8_out is not None
    emit_fp8_1x128 = fp8_1x128_out is not None
    if emit_row_fp8 and emit_fp8_1x128:
        raise ValueError("row_fp8_out and fp8_1x128_out are mutually exclusive")
    if y.is_cuda and hidden <= _MAX_SINGLE_PASS_HIDDEN:
        x_mid = (torch.empty_like(y) if x_mid_out is None else x_mid_out) if write_x_mid else y
        emit_any_fp8 = emit_row_fp8 or emit_fp8_1x128
        h_next = (
            h_next_out
            if h_next_out is not None
            else (h_next_drop_out if (emit_any_fp8 and write_drop) else torch.empty_like(y))
        )
        h_drop = h_next_drop_out if write_drop else h_next
        rstd_post = torch.empty(rows, device=y.device, dtype=torch.float32)
        rstd_pre = torch.empty(rows, device=y.device, dtype=torch.float32)
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, y.device)
        thresh_u16 = drop_threshold_u16(drop_p) if write_drop else 0
        drop_scale = float(1.0 / (1.0 - drop_p)) if write_drop else 1.0
        even_width = hidden % 2 == 0
        is_sm100 = _is_blackwell(y.device)

        if emit_fp8_1x128:
            if hidden % 128 != 0:
                raise ValueError(f"fp8_1x128_out requires hidden % 128 == 0, got {hidden}")
            q_fp8_arg, sf_fp8_arg = fp8_1x128_out
            if fp8_1x128_tile_rows > 0:
                if sf_fp8_arg.ndim != 3:
                    raise ValueError(
                        f"fp8_1x128_tile_rows={fp8_1x128_tile_rows} requires 3D sf tensor, got {tuple(sf_fp8_arg.shape)}"
                    )
                sf_stride_t, sf_stride_g, sf_stride_m = (
                    sf_fp8_arg.stride(0),
                    sf_fp8_arg.stride(1),
                    sf_fp8_arg.stride(2),
                )
            else:
                sf_stride_t, sf_stride_m, sf_stride_g = 0, sf_fp8_arg.stride(0), sf_fp8_arg.stride(1)
            write_h_bf16 = not write_drop
            if rows >= 4096 and hidden > 4096 and hidden % 512 == 0 and write_x_mid:
                _post_norm_res_pre_norm_fwd_tiled_fp8_1x128[(rows,)](
                    residual,
                    y,
                    w_post,
                    w_pre,
                    x_mid,
                    h_next,
                    h_drop,
                    q_fp8_arg,
                    sf_fp8_arg,
                    rstd_post,
                    rstd_pre,
                    seed_ptr,
                    y.stride(0),
                    h_next.stride(0),
                    h_drop.stride(0),
                    q_fp8_arg.stride(0),
                    sf_stride_m,
                    sf_stride_g,
                    sf_stride_t,
                    eps_post,
                    eps_pre,
                    int(base_row),
                    thresh_u16,
                    drop_scale,
                    seed_i,
                    HAS_SEED_PTR=has_seed_ptr,
                    WRITE_H_NEXT_BF16=write_h_bf16,
                    WRITE_H_NEXT_DROP=write_drop,
                    EVEN_WIDTH=even_width,
                    HIDDEN=hidden,
                    FLOOR=1e-4,
                    FMAX=E4M3_MAX,
                    SF_TILE_ROWS=fp8_1x128_tile_rows,
                    num_warps=2,
                )
            else:
                _post_norm_res_pre_norm_fwd_1pass_fp8_1x128[(rows,)](
                    residual,
                    y,
                    w_post,
                    w_pre,
                    x_mid,
                    h_next,
                    h_drop,
                    q_fp8_arg,
                    sf_fp8_arg,
                    rstd_post,
                    rstd_pre,
                    seed_ptr,
                    y.stride(0),
                    h_next.stride(0),
                    h_drop.stride(0),
                    q_fp8_arg.stride(0),
                    sf_stride_m,
                    sf_stride_g,
                    sf_stride_t,
                    eps_post,
                    eps_pre,
                    int(base_row),
                    thresh_u16,
                    drop_scale,
                    seed_i,
                    HAS_SEED_PTR=has_seed_ptr,
                    WRITE_X_MID=write_x_mid,
                    WRITE_H_NEXT_BF16=write_h_bf16,
                    WRITE_H_NEXT_DROP=write_drop,
                    EVEN_WIDTH=even_width,
                    HIDDEN=hidden,
                    BLOCK=max(512, _single_pass_block(hidden)),
                    FLOOR=1e-4,
                    FMAX=E4M3_MAX,
                    SF_TILE_ROWS=fp8_1x128_tile_rows,
                    num_warps=4,
                )
            return (x_mid if write_x_mid else None), h_next, rstd_post, rstd_pre

        if not emit_row_fp8 and hidden > 4096 and hidden % 512 == 0 and write_x_mid and (is_sm100 or rows <= 2048):
            _post_norm_res_pre_norm_fwd_tiled[(rows,)](
                residual,
                y,
                w_post,
                w_pre,
                x_mid,
                h_next,
                h_drop,
                rstd_post,
                rstd_pre,
                seed_ptr,
                y.stride(0),
                h_next.stride(0),
                h_drop.stride(0),
                eps_post,
                eps_pre,
                int(base_row),
                thresh_u16,
                drop_scale,
                seed_i,
                HAS_SEED_PTR=has_seed_ptr,
                WRITE_H_NEXT_DROP=write_drop,
                EVEN_WIDTH=even_width,
                HIDDEN=hidden,
                BLOCK_K=1024,
                EVEN_BLOCK=(hidden % 1024 == 0),
                num_warps=(4 if is_sm100 else 8),
            )
            return x_mid, h_next, rstd_post, rstd_pre

        q_fp8_arg, s_fp8_arg = row_fp8_out if emit_row_fp8 else (h_next, rstd_pre)
        _post_norm_res_pre_norm_fwd_1pass[(rows,)](
            residual,
            y,
            w_post,
            w_pre,
            x_mid,
            h_next,
            h_drop,
            rstd_post,
            rstd_pre,
            seed_ptr,
            q_fp8_arg,
            s_fp8_arg,
            y.stride(0),
            h_next.stride(0),
            h_drop.stride(0),
            hidden,
            eps_post,
            eps_pre,
            int(base_row),
            thresh_u16,
            drop_scale,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            USE_SAVED_RSTD=False,
            WRITE_X_MID=write_x_mid,
            WRITE_H_NEXT=True,
            HAS_DROPOUT_NEXT=False,
            WRITE_H_NEXT_DROP=write_drop,
            EVEN_WIDTH=even_width,
            BLOCK=_single_pass_block(hidden),
            EMIT_ROW_FP8=emit_row_fp8,
            FMAX=E4M3_MAX,
            num_warps=8,
        )
        return (x_mid if write_x_mid else None), h_next, rstd_post, rstd_pre
    if emit_row_fp8 or emit_fp8_1x128:
        raise ValueError("row_fp8_out and fp8_1x128_out require CUDA with hidden <= 8192")
    x_mid, rstd_post = fused_post_norm_res_fwd(residual, y, w_post, eps_post)
    if write_x_mid and x_mid_out is not None:
        x_mid_out.copy_(x_mid)
        x_mid = x_mid_out
    h_next, rstd_pre = centered_rmsnorm_fwd(
        x_mid,
        w_pre,
        eps_pre,
        out=h_next_out,
        drop_out=(h_next_drop_out if write_drop else None),
        drop_p=(drop_p if write_drop else 0.0),
        drop_seed=drop_seed,
        base_row=base_row,
    )
    return (x_mid if write_x_mid else None), h_next, rstd_post, rstd_pre


def fused_post_norm_res_pre_norm_recompute(
    residual: torch.Tensor,
    y: torch.Tensor,
    w_post: torch.Tensor,
    rstd_post: torch.Tensor,
    w_pre: torch.Tensor,
    rstd_pre: torch.Tensor,
    *,
    write_x_mid: bool = True,
    write_h_next: bool = True,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Recompute ``(x_mid_or_None, h_next_or_None)`` from saved ``residual``, ``y`` and ``rstd`` with no reductions."""
    rows, hidden = y.shape
    has_drop = write_h_next and drop_p > 0.0
    if y.is_cuda and hidden <= _MAX_SINGLE_PASS_HIDDEN:
        x_mid = torch.empty_like(y) if write_x_mid else y
        h_next = torch.empty_like(y) if write_h_next else x_mid
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, y.device)
        _post_norm_res_pre_norm_fwd_1pass[(rows,)](
            residual,
            y,
            w_post,
            w_pre,
            x_mid,
            h_next,
            h_next,
            rstd_post,
            rstd_pre,
            seed_ptr,
            h_next,
            rstd_pre,
            y.stride(0),
            h_next.stride(0),
            h_next.stride(0),
            hidden,
            0.0,
            0.0,
            int(base_row),
            drop_threshold_u16(drop_p),
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            USE_SAVED_RSTD=True,
            WRITE_X_MID=write_x_mid,
            WRITE_H_NEXT=write_h_next,
            HAS_DROPOUT_NEXT=has_drop,
            WRITE_H_NEXT_DROP=False,
            EVEN_WIDTH=(hidden % 2 == 0),
            BLOCK=_single_pass_block(hidden),
            EMIT_ROW_FP8=False,
            FMAX=E4M3_MAX,
            num_warps=8,
        )
        return (x_mid if write_x_mid else None), (h_next if write_h_next else None)
    x_mid = residual + centered_rmsnorm_recompute(y, w_post, rstd_post)
    if not write_h_next:
        return (x_mid if write_x_mid else None), None
    h_next = centered_rmsnorm_recompute(x_mid, w_pre, rstd_pre, drop_p=drop_p, drop_seed=drop_seed, base_row=base_row)
    return (x_mid if write_x_mid else None), h_next


def fused_sandwich_bwd(
    dh2: torch.Tensor,
    dx_res: torch.Tensor,
    x_mid: torch.Tensor,
    y_o: torch.Tensor,
    w_pre: torch.Tensor,
    rstd_pre: torch.Tensor,
    w_post: torch.Tensor,
    rstd_post: torch.Tensor,
    *,
    from_residual: bool = False,
    recompute_x_mid: bool = False,
    h_pre_drop_out: torch.Tensor | None = None,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    row_fp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    _force_tiled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(dx_mid, dy_o)`` for ``x_mid = x_in + post_norm(y_o); h2 = pre_norm(x_mid)`` in one pass.

    When ``from_residual=True``, ``y_o`` carries the pre-addition residual ``x_in`` and the post-norm
    derivative is recovered from ``(x_mid - x_in) / (1 + w_post)`` without storing ``y_o``.
    When ``recompute_x_mid=True``, ``x_mid`` carries ``x_in`` and ``x_mid`` is recomputed bit-identically in-register.
    When ``h_pre_drop_out`` is given (may alias ``dh2`` in place), also emits dropped ``pre_norm(x_mid)``.
    When ``row_fp8_out`` is given on CUDA (``hidden <= 8192``), also emits bit-identical rowwise E4M3 ``dy_o``.
    """
    if recompute_x_mid and from_residual:
        raise ValueError("recompute_x_mid and from_residual cannot both be True")
    rows, hidden = y_o.shape
    write_h_pre = h_pre_drop_out is not None
    has_drop_pre = write_h_pre and drop_p > 0.0
    emit_row_fp8 = row_fp8_out is not None
    if y_o.is_cuda and hidden <= _MAX_SINGLE_PASS_HIDDEN:
        dh2_c = dh2 if dh2.stride(1) == 1 else dh2.contiguous()
        dx_res_c = dx_res.contiguous()
        x_mid_c = x_mid.contiguous()
        y_o_c = y_o.contiguous()
        dx_mid = torch.empty_like(y_o_c)
        dy_o = torch.empty_like(y_o_c)
        h_pre_arg = h_pre_drop_out if write_h_pre else y_o_c
        out_q_arg, out_sf_arg = row_fp8_out if emit_row_fp8 else (rstd_post, rstd_post)
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, y_o.device)
        is_bw = _is_blackwell(y_o.device)
        if (
            is_bw
            and not emit_row_fp8
            and hidden > 4096
            and (_force_tiled or (from_residual and rows >= 8192) or (recompute_x_mid and rows >= 4096))
        ):
            _sandwich_bwd_tiled_kernel[(rows,)](
                dh2_c,
                dx_res_c,
                x_mid_c,
                y_o_c,
                w_pre,
                rstd_pre,
                w_post,
                rstd_post,
                dx_mid,
                dy_o,
                h_pre_arg,
                seed_ptr,
                dh2_c.stride(0),
                y_o_c.stride(0),
                h_pre_arg.stride(0),
                hidden,
                int(base_row),
                drop_threshold_u16(drop_p) if has_drop_pre else 0,
                float(1.0 / (1.0 - drop_p)) if has_drop_pre else 1.0,
                seed_i,
                HAS_SEED_PTR=has_seed_ptr,
                FROM_RESIDUAL=from_residual,
                RECOMPUTE_X_MID=recompute_x_mid,
                WRITE_H_PRE_DROP=write_h_pre,
                HAS_DROP_PRE=has_drop_pre,
                EVEN_WIDTH=(hidden % 2 == 0),
                BLOCK_K=512,
                num_warps=(2 if from_residual else 4),
            )
            return dx_mid, dy_o
        warps = (
            8
            if hidden > 4096
            and (
                (not is_bw and not from_residual and not recompute_x_mid)
                or (is_bw and from_residual and not emit_row_fp8)
            )
            else (16 if hidden > 4096 else 8)
        )
        _sandwich_bwd_1pass[(rows,)](
            dh2_c,
            dx_res_c,
            x_mid_c,
            y_o_c,
            w_pre,
            rstd_pre,
            w_post,
            rstd_post,
            dx_mid,
            dy_o,
            h_pre_arg,
            seed_ptr,
            out_q_arg,
            out_sf_arg,
            dh2_c.stride(0),
            y_o_c.stride(0),
            h_pre_arg.stride(0),
            hidden,
            int(base_row),
            drop_threshold_u16(drop_p) if has_drop_pre else 0,
            float(1.0 / (1.0 - drop_p)) if has_drop_pre else 1.0,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            FROM_RESIDUAL=from_residual,
            WRITE_H_PRE_DROP=write_h_pre,
            HAS_DROP_PRE=has_drop_pre,
            EVEN_WIDTH=(hidden % 2 == 0),
            BLOCK=_single_pass_block(hidden),
            RECOMPUTE_X_MID=recompute_x_mid,
            EMIT_ROW_FP8=emit_row_fp8,
            FMAX=E4M3_MAX,
            num_warps=warps,
        )
        return dx_mid, dy_o
    if emit_row_fp8:
        raise ValueError("row_fp8_out requires CUDA with hidden <= 8192")
    if recompute_x_mid:
        x_mid, _ = fused_post_norm_res_pre_norm_recompute(
            x_mid, y_o, w_post, rstd_post, w_pre, rstd_pre, write_h_next=False
        )
    dx_mid = centered_rmsnorm_bwd_dx(
        dh2,
        x_mid,
        w_pre,
        rstd_pre,
        add_to=dx_res,
        dy_add_drop_p=(drop_p if write_h_pre else 0.0),
        dy_add_seed=drop_seed,
        dy_add_base_row=base_row,
        h_drop_out=h_pre_drop_out,
    )
    if from_residual:
        dy_o = centered_rmsnorm_bwd_dx(dx_mid, x_mid, w_post, rstd_post, residual=y_o)
    else:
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
    CHUNK_H: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """One-block-per-token fused Q/K RMSNorm + scale + RoPE + V copy with sub-frame head chunking."""
    tok = tl.program_id(0).to(tl.int64)
    d = 2 * HALF_D
    idx = tl.arange(0, HALF_D)[None, :]
    if HAS_ROPE:
        b = tok // seq_len
        s = tok % seq_len
        c_off = b * cos_stride_b + s * cos_stride_s + idx
        c = tl.load(cos_ptr + c_off, eviction_policy="evict_last").to(tl.float32)
        sn = tl.load(sin_ptr + c_off, eviction_policy="evict_last").to(tl.float32)

    for h0 in tl.static_range(0, N_Q_HEADS, CHUNK_H):
        q_heads = h0 + tl.arange(0, CHUNK_H)
        q_base = tok * stride_qkvg + q_heads[:, None] * d
        qx1 = tl.load(qkvg_ptr + q_base + idx, eviction_policy="evict_first").to(tl.float32)
        qx2 = tl.load(qkvg_ptr + q_base + HALF_D + idx, eviction_policy="evict_first").to(tl.float32)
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
        tl.store(q_out_ptr + q_out_base + idx, qy1.to(q_out_ptr.dtype.element_ty), eviction_policy="evict_first")
        tl.store(q_out_ptr + q_out_base + HALF_D + idx, qy2.to(q_out_ptr.dtype.element_ty), eviction_policy="evict_first")

    kv_heads = tl.arange(0, N_KV_HEADS)
    q_cols = N_Q_HEADS * d
    k_cols = N_KV_HEADS * d
    k_base = tok * stride_qkvg + q_cols + kv_heads[:, None] * d
    kx1 = tl.load(qkvg_ptr + k_base + idx, eviction_policy="evict_first").to(tl.float32)
    kx2 = tl.load(qkvg_ptr + k_base + HALF_D + idx, eviction_policy="evict_first").to(tl.float32)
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
    tl.store(k_out_ptr + kv_out_base + idx, ky1.to(k_out_ptr.dtype.element_ty), eviction_policy="evict_first")
    tl.store(k_out_ptr + kv_out_base + HALF_D + idx, ky2.to(k_out_ptr.dtype.element_ty), eviction_policy="evict_first")

    v_base = tok * stride_qkvg + q_cols + k_cols + kv_heads[:, None] * d
    tl.store(
        v_out_ptr + kv_out_base + idx,
        tl.load(qkvg_ptr + v_base + idx, eviction_policy="evict_first"),
        eviction_policy="evict_first",
    )
    tl.store(
        v_out_ptr + kv_out_base + HALF_D + idx,
        tl.load(qkvg_ptr + v_base + HALF_D + idx, eviction_policy="evict_first"),
        eviction_policy="evict_first",
    )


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
    CHUNK_H: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """One-block-per-token fused inverse-RoPE + Q/K RMSNorm backward + dV scatter with sub-frame head chunking."""
    tok = tl.program_id(0).to(tl.int64)
    d = 2 * HALF_D
    idx = tl.arange(0, HALF_D)[None, :]
    if HAS_ROPE:
        b = tok // seq_len
        s = tok % seq_len
        c_off = b * cos_stride_b + s * cos_stride_s + idx
        c = tl.load(cos_ptr + c_off, eviction_policy="evict_last").to(tl.float32)
        sn = tl.load(sin_ptr + c_off, eviction_policy="evict_last").to(tl.float32)
        inv_r2 = 1.0 / (c * c + sn * sn)

    out_dt = dqkvg_ptr.dtype.element_ty
    for h0 in tl.static_range(0, N_Q_HEADS, CHUNK_H):
        q_heads = h0 + tl.arange(0, CHUNK_H)
        q_in_base = (tok * N_Q_HEADS + q_heads[:, None]) * d
        dy1 = tl.load(dq_rot_ptr + q_in_base + idx, eviction_policy="evict_first").to(tl.float32)
        dy2 = tl.load(dq_rot_ptr + q_in_base + HALF_D + idx, eviction_policy="evict_first").to(tl.float32)
        y1 = tl.load(q_rot_ptr + q_in_base + idx, eviction_policy="evict_first").to(tl.float32)
        y2 = tl.load(q_rot_ptr + q_in_base + HALF_D + idx, eviction_policy="evict_first").to(tl.float32)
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
        tl.store(
            dqkvg_ptr + q_out_base + idx,
            (rstd * (du1 - u1 * dot)).to(out_dt),
            eviction_policy="evict_first",
        )
        tl.store(
            dqkvg_ptr + q_out_base + HALF_D + idx,
            (rstd * (du2 - u2 * dot)).to(out_dt),
            eviction_policy="evict_first",
        )

    kv_heads = tl.arange(0, N_KV_HEADS)
    q_cols = N_Q_HEADS * d
    k_cols = N_KV_HEADS * d
    kv_in_base = (tok * N_KV_HEADS + kv_heads[:, None]) * d
    kdy1 = tl.load(dk_rot_ptr + kv_in_base + idx, eviction_policy="evict_first").to(tl.float32)
    kdy2 = tl.load(dk_rot_ptr + kv_in_base + HALF_D + idx, eviction_policy="evict_first").to(tl.float32)
    ky1 = tl.load(k_rot_ptr + kv_in_base + idx, eviction_policy="evict_first").to(tl.float32)
    ky2 = tl.load(k_rot_ptr + kv_in_base + HALF_D + idx, eviction_policy="evict_first").to(tl.float32)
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
    tl.store(
        dqkvg_ptr + k_out_base + idx,
        (krstd * (kdu1 - ku1 * kdot)).to(dqkvg_ptr.dtype.element_ty),
        eviction_policy="evict_first",
    )
    tl.store(
        dqkvg_ptr + k_out_base + HALF_D + idx,
        (krstd * (kdu2 - ku2 * kdot)).to(dqkvg_ptr.dtype.element_ty),
        eviction_policy="evict_first",
    )

    v_out_base = tok * stride_dqkvg + q_cols + k_cols + kv_heads[:, None] * d
    tl.store(
        dqkvg_ptr + v_out_base + idx,
        tl.load(dv_out_ptr + kv_in_base + idx, eviction_policy="evict_first"),
        eviction_policy="evict_first",
    )
    tl.store(
        dqkvg_ptr + v_out_base + HALF_D + idx,
        tl.load(dv_out_ptr + kv_in_base + HALF_D + idx, eviction_policy="evict_first"),
        eviction_policy="evict_first",
    )


def _select_1tok_qk_chunk(
    n_q_heads: int,
    device: torch.device | None,
    tokens: int,
    *,
    is_bwd: bool,
    force_chunk: int = 0,
) -> tuple[int, int]:
    """Select sub-frame head chunk size and warp count for 1-token QK-Norm + RoPE."""
    if force_chunk > 0 and n_q_heads % force_chunk == 0:
        return force_chunk, (2 if force_chunk <= 4 else 4)
    if device is not None and _is_blackwell(device):
        if ((is_bwd and tokens >= 4096) or (not is_bwd and tokens >= 8192)) and n_q_heads >= 4 and n_q_heads % 4 == 0:
            return 4, 2
        if n_q_heads >= 16 and n_q_heads % 16 == 0:
            return 16, 4
    return n_q_heads, (8 if is_bwd else 4)


def _can_use_1tok_qk_rope(
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    *,
    device: torch.device | None = None,
    tokens: int = 0,
    force_1tok: bool = False,
) -> bool:
    return (
        tokens > 0
        and head_dim >= 4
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
    _force_chunk_h: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(q_rot, k_rot, v, q_rstd, k_rstd)`` in native ``[B, S, H, D]`` layout directly from packed ``[T, Q+K+V+G]``."""
    tokens = batch * seq_len
    device, dtype = qkvg.device, qkvg.dtype
    q_out = torch.empty((batch, seq_len, n_q_heads, head_dim), device=device, dtype=dtype)
    k_out = torch.empty((batch, seq_len, n_kv_heads, head_dim), device=device, dtype=dtype)
    v_out = torch.empty((batch, seq_len, n_kv_heads, head_dim), device=device, dtype=dtype)
    q_rstd = torch.empty((tokens, n_q_heads), device=device, dtype=torch.float32)
    k_rstd = torch.empty((tokens, n_kv_heads), device=device, dtype=torch.float32)
    if tokens == 0:
        return q_out, k_out, v_out, q_rstd, k_rstd

    if qkvg.is_cuda and (head_dim & (head_dim - 1)) == 0 and head_dim >= 4:
        has_rope = cos is not None and sin is not None
        cos_arg = cos.contiguous() if has_rope else qkvg
        sin_arg = sin.contiguous() if has_rope else qkvg
        cos_sb = 0 if (not has_rope or cos_arg.shape[0] == 1) else cos_arg.stride(0)
        cos_ss = cos_arg.stride(1) if has_rope else 0
        if _can_use_1tok_qk_rope(
            n_q_heads, n_kv_heads, head_dim, device=device, tokens=tokens, force_1tok=_force_1tok
        ):
            chunk_h, n_warps = _select_1tok_qk_chunk(
                n_q_heads, device, tokens, is_bwd=False, force_chunk=_force_chunk_h
            )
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
                CHUNK_H=chunk_h,
                HALF_D=head_dim // 2,
                num_warps=n_warps,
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
    _force_chunk_h: int = 0,
) -> None:
    """Write ``(dQ_raw, dK_raw, dV)`` directly into the leading slices of ``dqkvg [T, Q+K+V+G]``."""
    batch, seq_len, n_q_heads, head_dim = dq_rot.shape
    n_kv_heads = dk_rot.shape[2]
    tokens = batch * seq_len
    if tokens == 0:
        return
    if dqkvg.is_cuda and (head_dim & (head_dim - 1)) == 0 and head_dim >= 4:
        has_rope = cos is not None and sin is not None
        cos_arg = cos.contiguous() if has_rope else dqkvg
        sin_arg = sin.contiguous() if has_rope else dqkvg
        cos_sb = 0 if (not has_rope or cos_arg.shape[0] == 1) else cos_arg.stride(0)
        cos_ss = cos_arg.stride(1) if has_rope else 0
        if _can_use_1tok_qk_rope(
            n_q_heads,
            n_kv_heads,
            head_dim,
            device=dqkvg.device,
            tokens=tokens,
            force_1tok=(_force_1tok or tokens >= 1024),
        ):
            chunk_h, n_warps = _select_1tok_qk_chunk(
                n_q_heads, dqkvg.device, tokens, is_bwd=True, force_chunk=_force_chunk_h
            )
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
                CHUNK_H=chunk_h,
                HALF_D=head_dim // 2,
                num_warps=n_warps,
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


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _attn_sigmoid_gate_fwd_kernel(
    attn_ptr,
    gate_in_ptr,
    gated_out_ptr,
    gate_save_ptr,
    drop_out_ptr,
    seed_ptr,
    q_fp8_ptr,
    s_fp8_ptr,
    stride_attn,
    stride_gate_in,
    stride_gated_out,
    stride_gate_save,
    stride_drop_out,
    width,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    SAVE_GATE: tl.constexpr,
    WRITE_DROP: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    EMIT_ROW_FP8: tl.constexpr = False,
    FMAX: tl.constexpr = 448.0,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    col0 = col_block * BLOCK
    cols = col0 + tl.arange(0, BLOCK)
    mask = cols < width
    a = tl.load(attn_ptr + row * stride_attn + cols, mask=mask, other=0.0).to(tl.float32)
    g_raw = tl.load(gate_in_ptr + row * stride_gate_in + cols, mask=mask, other=0.0)
    if SAVE_GATE:
        tl.store(gate_save_ptr + row * stride_gate_save + cols, g_raw, mask=mask)
    sig = tl.sigmoid(g_raw.to(tl.float32))
    gated = (a * sig).to(gated_out_ptr.dtype.element_ty)
    if not (EMIT_ROW_FP8 and WRITE_DROP):
        tl.store(gated_out_ptr + row * stride_gated_out + cols, gated, mask=mask)
    if EMIT_ROW_FP8:
        g_f32 = tl.where(mask, gated.to(tl.float32), 0.0)
        amax = tl.max(tl.abs(g_f32), axis=0)
        scale = tl.where(amax > 0.0, amax / FMAX, 1.0)
        inv = tl.where(amax > 0.0, FMAX / amax, 1.0)
        tl.store(q_fp8_ptr + row * width + cols, (g_f32 * inv).to(tl.float8e4nv), mask=mask)
        tl.store(s_fp8_ptr + row, scale)
    if WRITE_DROP:
        seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        keep = fmix32_pair_keep_row(
            base_row + row, col0, width, seed_u32, thresh_u16.to(tl.uint32), BLOCK, EVEN_WIDTH
        )
        dropped = tl.where(keep, gated.to(tl.float32) * drop_scale, 0.0).to(drop_out_ptr.dtype.element_ty)
        tl.store(drop_out_ptr + row * stride_drop_out + cols, dropped, mask=mask)


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _attn_sigmoid_gate_bwd_kernel(
    dgated_ptr,
    attn_ptr,
    gate_ptr,
    dattn_out_ptr,
    dgate_out_ptr,
    seed_ptr,
    stride_dgated,
    stride_attn,
    stride_gate,
    stride_dattn,
    stride_dgate,
    width,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_RECOMP_GATED: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    WRITE_DGATE: tl.constexpr = True,
):
    """Computes ``d_attn`` and optionally ``d_gate`` (scattered directly into ``dqkvg``), overwriting ``dgated`` with
    recomputed ``attn * sigmoid(gate)`` (optionally ``fmix32``-dropped) when requested."""
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    col0 = col_block * BLOCK
    cols = col0 + tl.arange(0, BLOCK)
    mask = cols < width
    dy = tl.load(dgated_ptr + row * stride_dgated + cols, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(attn_ptr + row * stride_attn + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    da = dy * sig
    tl.store(dattn_out_ptr + row * stride_dattn + cols, da.to(dattn_out_ptr.dtype.element_ty), mask=mask)
    if WRITE_DGATE:
        dg = dy * a * sig * (1.0 - sig)
        tl.store(dgate_out_ptr + row * stride_dgate + cols, dg.to(dgate_out_ptr.dtype.element_ty), mask=mask)
    if WRITE_RECOMP_GATED:
        recomp = (a * sig).to(dgated_ptr.dtype.element_ty)
        if HAS_DROPOUT:
            seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
            keep = fmix32_pair_keep_row(
                base_row + row, col0, width, seed_u32, thresh_u16.to(tl.uint32), BLOCK, EVEN_WIDTH
            )
            recomp = tl.where(keep, recomp.to(tl.float32) * drop_scale, 0.0).to(dgated_ptr.dtype.element_ty)
        tl.store(dgated_ptr + row * stride_dgated + cols, recomp, mask=mask)


@triton.jit(do_not_specialize=["rows", "base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _attn_gate_bwd_nvfp4_only_kernel(
    dgated_ptr,
    attn_ptr,
    gate_ptr,
    dattn_out_ptr,
    out_q_ptr,
    out_sf_ptr,
    ring_ptr,
    out_s_glob_ptr,
    step_ptr,
    seed_ptr,
    stride_dgated,
    stride_attn,
    stride_gate,
    stride_dattn,
    rows,
    width,
    col_offset,
    total_k,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HEADROOM: tl.constexpr,
    K_SF_PAD: tl.constexpr,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_RECOMP_GATED: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    QUAD_STRIDE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Gate backward emitting ``d_gate`` directly into NVFP4 suffix columns ``[col_offset : col_offset + width]`` with
    zero BF16 ``d_gate`` HBM write, while clearing the delayed-scale ring and folding suffix ``absmax``."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1)
    c0 = pid_c * BLOCK_C
    cols = c0 + tl.arange(0, BLOCK_C)
    cmask = cols < width

    step = tl.load(step_ptr) & 0x7FFFFFFF
    read_idx = step % 3
    write_idx = (step + 1) % 3
    clear_idx = (step + 2) % 3
    prev_amax_i32 = tl.load(ring_ptr + read_idx)
    prev_amax = prev_amax_i32.to(tl.float32, bitcast=True)
    is_valid = (prev_amax > 1e-9) & (prev_amax < 1e30)
    fb_i32 = tl.load(ring_ptr + 3, mask=~is_valid, other=0)
    fb_amax = fb_i32.to(tl.float32, bitcast=True)
    fb_valid = (fb_amax > 1e-9) & (fb_amax < 1e30)
    safe_amax = tl.where(is_valid, prev_amax, tl.where(fb_valid, fb_amax, 1.0))
    s_glob = tl.maximum(safe_amax * HEADROOM * (1.0 / (6.0 * 448.0)), 1e-12)
    inv_s_glob = 1.0 / s_glob
    if pid_m == 0 and pid_c == 0:
        tl.store(out_s_glob_ptr, s_glob)
        tl.store(ring_ptr + clear_idx, prev_amax_i32 & 0)
        tl.store(ring_ptr + 3, prev_amax_i32, mask=is_valid)

    seed_u32 = (
        resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        if (WRITE_RECOMP_GATED and HAS_DROPOUT)
        else tl.full((), 0, tl.uint32)
    )
    thr_u32 = thresh_u16.to(tl.uint32)
    cta_max = tl.full((), 0.0, dtype=tl.float32)

    for i in tl.static_range(0, 4):
        row = ((pid_m // 32) * 128 + i * 32 + (pid_m % 32)) if QUAD_STRIDE else (pid_m * 4 + i)
        if row < rows:
            dy = tl.load(dgated_ptr + row * stride_dgated + cols, mask=cmask, other=0.0).to(tl.float32)
            a = tl.load(attn_ptr + row * stride_attn + cols, mask=cmask, other=0.0).to(tl.float32)
            g = tl.load(gate_ptr + row * stride_gate + cols, mask=cmask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            da = dy * sig
            dg = tl.where(cmask, (dy * a * sig * (1.0 - sig)).to(dgated_ptr.dtype.element_ty).to(tl.float32), 0.0)
            tl.store(dattn_out_ptr + row * stride_dattn + cols, da.to(dattn_out_ptr.dtype.element_ty), mask=cmask)
            if WRITE_RECOMP_GATED:
                recomp = (a * sig).to(dgated_ptr.dtype.element_ty)
                if HAS_DROPOUT:
                    keep = fmix32_pair_keep_row(base_row + row, c0, width, seed_u32, thr_u32, BLOCK_C, EVEN_WIDTH)
                    recomp = tl.where(keep, recomp.to(tl.float32) * drop_scale, 0.0).to(dgated_ptr.dtype.element_ty)
                tl.store(dgated_ptr + row * stride_dgated + cols, recomp, mask=cmask)
            bmax = nvfp4_emit_1d_block_vec4(
                dg,
                row,
                col_offset + c0,
                col_offset + width,
                total_k,
                out_q_ptr,
                out_sf_ptr,
                s_glob,
                inv_s_glob,
                K_SF_PAD,
                BLOCK_C,
            )
            cta_max = tl.maximum(cta_max, bmax)

    cta_max_safe = tl.where((cta_max == cta_max) & (cta_max < 1e30), cta_max, 0.0)
    cta_max_i32 = cta_max_safe.to(tl.int32, bitcast=True)
    if cta_max_i32 > tl.load(ring_ptr + write_idx, cache_modifier=".cg"):
        tl.atomic_max(ring_ptr + write_idx, cta_max_i32)


def fused_attn_sigmoid_gate_fwd(
    attn_out: torch.Tensor,
    gate_view: torch.Tensor,
    *,
    save_gate: bool = True,
    gated_out: torch.Tensor | None = None,
    drop_out: torch.Tensor | None = None,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    row_fp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    _num_warps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(attn_out * sigmoid(gate_view), contiguous_gate_or_None)`` for ``[T, Q]``, optionally writing
    ``drop_out = stateless_dropout(gated, drop_p, drop_seed)`` and Hopper rowwise FP8 ``row_fp8_out`` from registers."""
    rows, width = attn_out.shape
    write_drop = drop_out is not None and drop_p > 0.0
    if row_fp8_out is not None and not (attn_out.is_cuda and width <= _MAX_SINGLE_PASS_HIDDEN):
        raise ValueError("row_fp8_out requires CUDA with width <= 8192")
    emit_row_fp8 = row_fp8_out is not None
    gated = (
        gated_out
        if gated_out is not None
        else (drop_out if (emit_row_fp8 and write_drop) else torch.empty((rows, width), device=attn_out.device, dtype=attn_out.dtype))
    )
    gate_save = torch.empty((rows, width), device=attn_out.device, dtype=attn_out.dtype) if save_gate else None
    if attn_out.is_cuda:
        blk = _single_pass_block(width) if emit_row_fp8 else (4096 if (write_drop and width >= 4096) else _ELEM_BLOCK)
        grid = (rows, 1 if emit_row_fp8 else triton.cdiv(width, blk))
        gate_save_arg = gate_save if save_gate else gated
        drop_arg = drop_out if write_drop else gated
        warps = _num_warps if _num_warps is not None else (16 if (write_drop and rows >= 8192) else 8)
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, attn_out.device)
        q_fp8_arg, s_fp8_arg = row_fp8_out if emit_row_fp8 else (gated, gated)
        _attn_sigmoid_gate_fwd_kernel[grid](
            attn_out,
            gate_view,
            gated,
            gate_save_arg,
            drop_arg,
            seed_ptr,
            q_fp8_arg,
            s_fp8_arg,
            attn_out.stride(0),
            gate_view.stride(0),
            gated.stride(0),
            gate_save_arg.stride(0),
            drop_arg.stride(0),
            width,
            int(base_row),
            drop_threshold_u16(drop_p),
            float(1.0 / (1.0 - drop_p)) if write_drop else 1.0,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            SAVE_GATE=save_gate,
            WRITE_DROP=write_drop,
            EVEN_WIDTH=(width % 2 == 0),
            BLOCK=blk,
            EMIT_ROW_FP8=emit_row_fp8,
            FMAX=E4M3_MAX,
            num_warps=warps,
        )
        return gated, gate_save
    if save_gate:
        gate_save.copy_(gate_view)
    gated.copy_((attn_out.float() * torch.sigmoid(gate_view.float())).to(attn_out.dtype))
    if write_drop:
        drop_out.copy_(stateless_dropout(gated, drop_p, drop_seed, base_row=base_row))
    return gated, gate_save


def fused_attn_sigmoid_gate_bwd(
    d_gated: torch.Tensor,
    attn_out: torch.Tensor,
    gate_pre: torch.Tensor,
    d_gate_dest: torch.Tensor | None,
    *,
    recompute_gated_inplace: bool = True,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    nvfp4_plan: Nvfp4DelayedPrequantPlan | None = None,
    nvfp4_col_offset: int = 0,
) -> torch.Tensor:
    """Returns ``d_attn_out [T, Q]``, optionally writes ``d_gate`` into ``d_gate_dest`` (or directly into Blackwell
    NVFP4 suffix columns ``[nvfp4_col_offset : nvfp4_col_offset + Q]`` with zero BF16 ``d_gate`` HBM traffic), and
    optionally overwrites ``d_gated`` with recomputed ``attn_out * sigmoid(gate_pre)`` (optionally ``fmix32``-dropped)."""
    rows, width = attn_out.shape
    d_attn = torch.empty((rows, width), device=attn_out.device, dtype=attn_out.dtype)
    has_drop = recompute_gated_inplace and drop_p > 0.0
    if nvfp4_plan is not None:
        total_k = nvfp4_plan.out_q.shape[1] * 2
        if (
            not attn_out.is_cuda
            or d_gate_dest is not None
            or rows < 16
            or rows % 16 != 0
            or width % 64 != 0
            or nvfp4_col_offset % 64 != 0
            or nvfp4_col_offset + width > total_k
        ):
            raise ValueError(
                f"nvfp4_plan gate backward requires CUDA, d_gate_dest=None, 16-aligned rows >= 16, "
                f"and 64-aligned [col_offset={nvfp4_col_offset}, width={width}] <= {total_k}"
            )
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, attn_out.device)
        blk_c = 1024 if width >= 1024 else 512
        grid_m = triton.cdiv(rows, 128) * 32
        _attn_gate_bwd_nvfp4_only_kernel[(grid_m, triton.cdiv(width, blk_c))](
            d_gated,
            attn_out,
            gate_pre,
            d_attn,
            nvfp4_plan.out_q,
            nvfp4_plan.out_sf,
            nvfp4_plan.ring,
            nvfp4_plan.s_glob_buf,
            nvfp4_plan.step_ptr,
            seed_ptr,
            d_gated.stride(0),
            attn_out.stride(0),
            gate_pre.stride(0),
            d_attn.stride(0),
            rows,
            width,
            nvfp4_col_offset,
            total_k,
            int(base_row),
            drop_threshold_u16(drop_p),
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            seed_i,
            HEADROOM=float(nvfp4_plan.headroom),
            K_SF_PAD=int(nvfp4_plan.k_sf_pad),
            HAS_SEED_PTR=has_seed_ptr,
            WRITE_RECOMP_GATED=recompute_gated_inplace,
            HAS_DROPOUT=has_drop,
            EVEN_WIDTH=(width % 2 == 0),
            QUAD_STRIDE=True,
            BLOCK_C=blk_c,
            num_warps=4,
        )
        return d_attn
    if attn_out.is_cuda:
        blk = 4096 if width >= 4096 else _ELEM_BLOCK
        grid = (rows, triton.cdiv(width, blk))
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, attn_out.device)
        write_dgate = d_gate_dest is not None
        dgate_arg = d_gate_dest if write_dgate else d_attn
        _attn_sigmoid_gate_bwd_kernel[grid](
            d_gated,
            attn_out,
            gate_pre,
            d_attn,
            dgate_arg,
            seed_ptr,
            d_gated.stride(0),
            attn_out.stride(0),
            gate_pre.stride(0),
            d_attn.stride(0),
            dgate_arg.stride(0),
            width,
            int(base_row),
            drop_threshold_u16(drop_p),
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            WRITE_RECOMP_GATED=recompute_gated_inplace,
            HAS_DROPOUT=has_drop,
            EVEN_WIDTH=(width % 2 == 0),
            BLOCK=blk,
            WRITE_DGATE=write_dgate,
            num_warps=8,
        )
        return d_attn
    sig = torch.sigmoid(gate_pre.float())
    dy = d_gated.float()
    a = attn_out.float()
    d_attn.copy_((dy * sig).to(attn_out.dtype))
    if d_gate_dest is not None:
        d_gate_dest.copy_((dy * a * sig * (1.0 - sig)).to(d_gate_dest.dtype))
    if recompute_gated_inplace:
        d_gated.copy_((a * sig).to(d_gated.dtype))
        if has_drop:
            stateless_dropout_(d_gated, drop_p, drop_seed, base_row=base_row)
    return d_attn


@triton.jit(do_not_specialize=["m_dim", "thresh_u16", "drop_scale", "drop_seed"])
def _fused_o_dx_sigmoid_gate_dao_kernel(
    dgated_ptr,
    dho_ptr,
    ao_ptr,
    attn_ptr,
    gate_ptr,
    dattn_ptr,
    dgate_ptr,
    dao_ptr,
    seed_ptr,
    m_dim,
    r_dim,
    q_dim: tl.constexpr,
    R_PAD: tl.constexpr,
    stride_dg,
    stride_dho,
    stride_ao,
    stride_at,
    stride_gt,
    stride_da,
    stride_dgt,
    stride_dao,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    HAS_DROP: tl.constexpr,
    ACCUM_DAO: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT_M: tl.constexpr,
):
    """Single-pass ``d_gated + drop(d_h_o @ A_o)`` + sigmoid-gate backward + ``dA_o`` accumulation in registers."""
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    off_n = pid_n * BN
    n_offs = off_n + tl.arange(0, BN)
    n_mask = n_offs < q_dim
    r_offs = tl.arange(0, R_PAD)
    r_mask = r_offs < r_dim
    ao = tl.load(
        ao_ptr + r_offs[:, None].to(tl.int64) * stride_ao + n_offs[None, :],
        mask=r_mask[:, None] & n_mask[None, :],
        other=0.0,
    )
    acc_dao = tl.zeros((R_PAD, BN), dtype=tl.float32)
    seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR) if HAS_DROP else tl.full((), 0, tl.uint32)
    thr_u32 = thresh_u16.to(tl.uint32)
    total_tiles = tl.cdiv(m_dim, BM)
    tiles_per_split = tl.cdiv(total_tiles, SPLIT_M)
    t_start = pid_s * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, total_tiles)
    for ti in range(t_start, t_end):
        off_m = ti * BM
        m_offs = off_m + tl.arange(0, BM)
        m_offs64 = m_offs.to(tl.int64)
        m_mask = m_offs < m_dim
        mn_mask = m_mask[:, None] & n_mask[None, :]
        dho = tl.load(
            dho_ptr + m_offs64[:, None] * stride_dho + r_offs[None, :],
            mask=m_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        dx_lora = tl.dot(dho, ao)
        dg_v = tl.load(dgated_ptr + m_offs64[:, None] * stride_dg + n_offs[None, :], mask=mn_mask, other=0.0).to(
            tl.float32
        )
        at = tl.load(attn_ptr + m_offs64[:, None] * stride_at + n_offs[None, :], mask=mn_mask, other=0.0).to(
            tl.float32
        )
        gt = tl.load(gate_ptr + m_offs64[:, None] * stride_gt + n_offs[None, :], mask=mn_mask, other=0.0).to(
            tl.float32
        )
        if HAS_DROP:
            rm = m_offs.to(tl.uint32)
            keep = fmix32_pair_keep_2d(rm, off_n, q_dim, seed_u32, thr_u32, BN, True)
            dy = dg_v + tl.where(keep, dx_lora * drop_scale, 0.0)
        else:
            dy = dg_v + dx_lora
        sig = tl.sigmoid(gt)
        gated = at * sig
        d_at = dy * sig
        d_gt = dy * gated * (1.0 - sig)
        tl.store(
            dattn_ptr + m_offs64[:, None] * stride_da + n_offs[None, :],
            d_at.to(dattn_ptr.dtype.element_ty),
            mask=mn_mask,
        )
        tl.store(
            dgate_ptr + m_offs64[:, None] * stride_dgt + n_offs[None, :],
            d_gt.to(dgate_ptr.dtype.element_ty),
            mask=mn_mask,
        )
        if HAS_DROP:
            g_drop = tl.where(keep, gated * drop_scale, 0.0).to(dho_ptr.dtype.element_ty)
        else:
            g_drop = gated.to(dho_ptr.dtype.element_ty)
        acc_dao = tl.dot(tl.trans(dho), g_drop, acc=acc_dao)
    rn_mask = r_mask[:, None] & n_mask[None, :]
    if SPLIT_M == 1:
        if ACCUM_DAO:
            cur_dao = tl.load(
                dao_ptr + r_offs[:, None].to(tl.int64) * stride_dao + n_offs[None, :], mask=rn_mask, other=0.0
            ).to(tl.float32)
            acc_dao = cur_dao + acc_dao
        tl.store(
            dao_ptr + r_offs[:, None].to(tl.int64) * stride_dao + n_offs[None, :],
            acc_dao.to(dao_ptr.dtype.element_ty),
            mask=rn_mask,
        )
    else:
        part_off = pid_s.to(tl.int64) * (r_dim * q_dim)
        tl.store(
            dao_ptr + part_off + r_offs[:, None].to(tl.int64) * q_dim + n_offs[None, :],
            acc_dao,
            mask=rn_mask,
        )


def fused_o_dx_sigmoid_gate_dao(
    d_gated: torch.Tensor,
    d_h_o: torch.Tensor,
    a_o: torch.Tensor,
    attn_out: torch.Tensor,
    gate_pre: torch.Tensor,
    d_gate_dest: torch.Tensor,
    dao_out: torch.Tensor,
    *,
    accum_dao: bool = True,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
) -> torch.Tensor:
    """Fuse ``o_proj`` LoRA-A ``dX`` + attention sigmoid-gate backward + ``dA_o`` into one register-resident pass."""
    rows, q_dim = d_gated.shape
    r_dim = a_o.shape[0]
    d_attn = torch.empty((rows, q_dim), device=d_gated.device, dtype=d_gated.dtype)
    if rows == 0:
        if not accum_dao:
            dao_out.zero_()
        return d_attn
    has_drop = drop_p > 0.0
    if (
        d_gated.is_cuda
        and d_gated.dtype in (torch.bfloat16, torch.float16)
        and d_h_o.dtype == d_gated.dtype
        and a_o.dtype == d_gated.dtype
        and attn_out.dtype == d_gated.dtype
        and gate_pre.dtype == d_gated.dtype
        and d_gate_dest.dtype == d_gated.dtype
        and d_gated.stride(1) == 1
        and d_h_o.stride(1) == 1
        and a_o.stride(1) == 1
        and attn_out.stride(1) == 1
        and gate_pre.stride(1) == 1
        and d_gate_dest.stride(1) == 1
        and dao_out.stride(1) == 1
        and q_dim % 32 == 0
        and 1 <= r_dim <= 128
    ):
        r_pad = max(16, triton.next_power_of_2(r_dim))
        bm, bn = 64, 32
        split_m = 4 if (rows > 2048 and rows >= 4 * bm) else 1
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, d_gated.device)
        part_buf = (
            torch.empty((split_m, r_dim, q_dim), device=d_gated.device, dtype=torch.float32) if split_m > 1 else None
        )
        dst_ptr = dao_out if split_m == 1 else part_buf
        _fused_o_dx_sigmoid_gate_dao_kernel[(triton.cdiv(q_dim, bn), split_m)](
            d_gated,
            d_h_o,
            a_o,
            attn_out,
            gate_pre,
            d_attn,
            d_gate_dest,
            dst_ptr,
            seed_ptr,
            rows,
            r_dim,
            q_dim,
            r_pad,
            d_gated.stride(0),
            d_h_o.stride(0),
            a_o.stride(0),
            attn_out.stride(0),
            gate_pre.stride(0),
            d_attn.stride(0),
            d_gate_dest.stride(0),
            dao_out.stride(0),
            drop_threshold_u16(drop_p) if has_drop else 0,
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            HAS_DROP=has_drop,
            ACCUM_DAO=accum_dao,
            BM=bm,
            BN=bn,
            SPLIT_M=split_m,
            num_warps=4,
        )
        if part_buf is not None:
            reduced = part_buf.sum(dim=0)
            if accum_dao:
                dao_out.add_(reduced.to(dao_out.dtype))
            else:
                dao_out.copy_(reduced.to(dao_out.dtype))
        return d_attn
    dg = d_gated.clone()
    fused_add_dropout_mm_(dg, d_h_o, a_o, drop_p, drop_seed)
    d_attn = fused_attn_sigmoid_gate_bwd(
        dg, attn_out, gate_pre, d_gate_dest, recompute_gated_inplace=True, drop_p=drop_p, drop_seed=drop_seed
    )
    dao_val = torch.mm(d_h_o.float().t(), dg.float()).to(dao_out.dtype)
    if accum_dao:
        dao_out.add_(dao_val)
    else:
        dao_out.copy_(dao_val)
    return d_attn


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _swiglu_packed_bwd_with_out_kernel(
    gate_up_ptr,
    dy_ptr,
    dgate_up_ptr,
    seed_ptr,
    stride_gu,
    stride_dy,
    stride_dgu,
    inter_dim,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_SWIGLU_INPLACE: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    GRADIENT: tl.constexpr = True,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    col0 = col_block * BLOCK
    cols = col0 + tl.arange(0, BLOCK)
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
            seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
            keep = fmix32_pair_keep_row(
                base_row + row, col0, inter_dim, seed_u32, thresh_u16.to(tl.uint32), BLOCK, EVEN_WIDTH
            )
            sw = tl.where(keep, sw.to(tl.float32) * drop_scale, 0.0).to(dy_ptr.dtype.element_ty)
        tl.store(dy_ptr + row * stride_dy + cols, sw, mask=mask)


def replay_dropped_swiglu_(
    gate_up: torch.Tensor, out: torch.Tensor, drop_p: float, seed: int | torch.Tensor, tile_rows: int
) -> None:
    """Recreate the resident backward's activation into an owned contiguous workspace."""
    rows, width = out.shape
    if out.is_cuda:
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(seed, out.device)
        _swiglu_packed_bwd_with_out_kernel[(rows, triton.cdiv(width, _ELEM_BLOCK))](
            gate_up, out, out, seed_ptr, gate_up.stride(0), width, width, width, 0, drop_threshold_u16(drop_p),
            1.0 / (1.0 - drop_p) if drop_p else 1.0, seed_i, HAS_SEED_PTR=has_seed_ptr,
            WRITE_SWIGLU_INPLACE=True, HAS_DROPOUT=drop_p > 0.0, EVEN_WIDTH=(width % 2 == 0),
            BLOCK=_ELEM_BLOCK, GRADIENT=False, num_warps=8,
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

    Processes descending disjoint halves [start, end) -> [2*start, 2*end) (so 2*start >= end for every
    multi-row launch, and end == 1 runs a single row with same-thread register ordering), avoiding any
    cross-warp in-place global aliasing without intra-CTA barriers."""
    rows, two_i = packed.shape
    width = two_i // 2
    dy = packed.view(-1)[: rows * width].view(rows, width)
    if packed.is_cuda:
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(0, packed.device)
        end = rows
        while end:
            start = (end + 1) // 2 if end > 1 else 0
            span_rows = end - start
            _swiglu_packed_bwd_with_out_kernel[(span_rows, triton.cdiv(width, _ELEM_BLOCK))](
                gate_up[start:end],
                dy[start:end],
                packed[start:end],
                seed_ptr,
                gate_up.stride(0),
                width,
                packed.stride(0),
                width,
                0,
                0,
                1.0,
                seed_i,
                HAS_SEED_PTR=has_seed_ptr,
                WRITE_SWIGLU_INPLACE=False,
                HAS_DROPOUT=False,
                EVEN_WIDTH=(width % 2 == 0),
                BLOCK=_ELEM_BLOCK,
                num_warps=8,
            )
            end = start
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


@triton.jit(do_not_specialize=["rows", "base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _swiglu_packed_bwd_colmajor_kernel(
    gate_up_ptr,
    dy_ptr,
    dgate_up_ptr,
    row_amax_ptr,
    seed_ptr,
    out_q_ptr,
    out_sf_ptr,
    ring_ptr,
    out_s_glob_ptr,
    step_ptr,
    rows,
    stride_gu,
    stride_dy,
    stride_dgu,
    inter_dim,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_SWIGLU_INPLACE: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    EMIT_AMAX: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EMIT_NVFP4: tl.constexpr = False,
    HEADROOM: tl.constexpr = 16.0,
    K_SF_PAD: tl.constexpr = 4,
    QUAD_STRIDE: tl.constexpr = False,
):
    col_blk = tl.program_id(0).to(tl.int64)
    row_blk = tl.program_id(1).to(tl.int64)
    col0 = col_blk * BLOCK_N
    cols = col0 + tl.arange(0, BLOCK_N)
    cmask = cols < inter_dim
    if EMIT_NVFP4:
        step = tl.load(step_ptr) & 0x7FFFFFFF
        read_idx = step % 3
        write_idx = (step + 1) % 3
        clear_idx = (step + 2) % 3
        prev_amax_i32 = tl.load(ring_ptr + read_idx)
        prev_amax = prev_amax_i32.to(tl.float32, bitcast=True)
        is_valid = (prev_amax > 1e-9) & (prev_amax < 1e30)
        fb_i32 = tl.load(ring_ptr + 3, mask=~is_valid, other=0)
        fb_amax = fb_i32.to(tl.float32, bitcast=True)
        fb_valid = (fb_amax > 1e-9) & (fb_amax < 1e30)
        safe_amax = tl.where(is_valid, prev_amax, tl.where(fb_valid, fb_amax, 1.0))
        s_glob = tl.maximum(safe_amax * HEADROOM * (1.0 / (6.0 * 448.0)), 1e-12)
        inv_s_glob = 1.0 / s_glob
        if col_blk == 0 and row_blk == 0:
            tl.store(out_s_glob_ptr, s_glob)
            tl.store(ring_ptr + clear_idx, prev_amax_i32 & 0)
            tl.store(ring_ptr + 3, prev_amax_i32, mask=is_valid)
        cta_max = tl.full((), 0.0, dtype=tl.float32)
        total_k = 2 * inter_dim
    seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR) if (WRITE_SWIGLU_INPLACE and HAS_DROPOUT) else tl.full((), 0, tl.uint32)
    out_dt = dgate_up_ptr.dtype.element_ty
    for r_i in tl.static_range(0, BLOCK_M):
        row = ((row_blk // 32) * 128 + r_i * 32 + (row_blk % 32)) if QUAD_STRIDE else (row_blk * BLOCK_M + r_i)
        if row < rows:
            g = tl.load(gate_up_ptr + row * stride_gu + cols, mask=cmask, other=0.0).to(tl.float32)
            u = tl.load(gate_up_ptr + row * stride_gu + inter_dim + cols, mask=cmask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=cmask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            silu_g = g * sig
            du_dt = (dy * silu_g).to(out_dt)
            dg_dt = (dy * u * sig * (1.0 + g * (1.0 - sig))).to(out_dt)
            tl.store(dgate_up_ptr + row * stride_dgu + cols, dg_dt, mask=cmask)
            tl.store(dgate_up_ptr + row * stride_dgu + inter_dim + cols, du_dt, mask=cmask)
            if EMIT_NVFP4:
                dg_q = tl.where(cmask, dg_dt.to(tl.float32), 0.0)
                du_q = tl.where(cmask, du_dt.to(tl.float32), 0.0)
                mg = nvfp4_emit_1d_block_vec4(
                    dg_q, row, col0, inter_dim, total_k, out_q_ptr, out_sf_ptr, s_glob, inv_s_glob, K_SF_PAD, BLOCK_N
                )
                mu = nvfp4_emit_1d_block_vec4(
                    du_q,
                    row,
                    inter_dim + col0,
                    total_k,
                    total_k,
                    out_q_ptr,
                    out_sf_ptr,
                    s_glob,
                    inv_s_glob,
                    K_SF_PAD,
                    BLOCK_N,
                )
                cta_max = tl.maximum(cta_max, tl.maximum(mg, mu))
            if EMIT_AMAX:
                rmax = tl.maximum(
                    tl.max(tl.where(cmask, tl.abs(dg_dt.to(tl.float32)), 0.0), axis=0),
                    tl.max(tl.where(cmask, tl.abs(du_dt.to(tl.float32)), 0.0), axis=0),
                )
                rmax_i32 = rmax.to(tl.int32, bitcast=True)
                cur_i32 = tl.load(row_amax_ptr + row, cache_modifier=".cg")
                if rmax_i32 > cur_i32:
                    tl.atomic_max(row_amax_ptr + row, rmax_i32)
            if WRITE_SWIGLU_INPLACE:
                sw = (silu_g * u).to(dy_ptr.dtype.element_ty)
                if HAS_DROPOUT:
                    keep = fmix32_pair_keep_row(
                        base_row + row,
                        col0,
                        inter_dim,
                        seed_u32,
                        thresh_u16.to(tl.uint32),
                        BLOCK_N,
                        EVEN_WIDTH,
                    )
                    sw = tl.where(keep, sw.to(tl.float32) * drop_scale, 0.0).to(dy_ptr.dtype.element_ty)
                tl.store(dy_ptr + row * stride_dy + cols, sw, mask=cmask)
    if EMIT_NVFP4:
        cta_max_safe = tl.where((cta_max == cta_max) & (cta_max < 1e30), cta_max, 0.0)
        cta_max_i32 = cta_max_safe.to(tl.int32, bitcast=True)
        if cta_max_i32 > tl.load(ring_ptr + write_idx, cache_modifier=".cg"):
            tl.atomic_max(ring_ptr + write_idx, cta_max_i32)


def fused_swiglu_packed_bwd_with_out(
    gate_up: torch.Tensor,
    d_swiglu: torch.Tensor,
    *,
    write_swiglu_inplace: bool = True,
    inplace_gate_up: bool = False,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    row_amax_out: torch.Tensor | None = None,
    nvfp4_plan: Nvfp4DelayedPrequantPlan | None = None,
    _force_quad: bool | None = None,
) -> torch.Tensor:
    """Computes ``d_gate_up [T, 2*I]`` from packed ``gate_up`` (optionally overwriting ``gate_up`` in place) and
    optionally overwrites ``d_swiglu`` in place with recomputed ``silu(gate) * up`` (optionally ``fmix32``-dropped).
    When ``row_amax_out`` (``int32[T]``) is provided, populates per-row ``absmax(d_gate_up)`` bit-cast to int32.
    When ``nvfp4_plan`` is provided on Blackwell CUDA, emits ``SWIZZLE_32_4_4`` NVFP4 ``d_gate_up`` from registers."""
    rows, two_i = gate_up.shape
    inter = two_i // 2
    d_gate_up = gate_up if inplace_gate_up else torch.empty_like(gate_up)
    if rows == 0:
        if row_amax_out is not None:
            row_amax_out.zero_()
        return d_gate_up
    emit_nvfp4 = nvfp4_plan is not None
    if emit_nvfp4 and not (gate_up.is_cuda and rows >= 16 and rows % 16 == 0 and inter >= 4096 and inter % 64 == 0):
        raise ValueError("nvfp4_plan requires CUDA with 16-aligned rows >= 16 and 64-aligned inter >= 4096")
    has_drop = write_swiglu_inplace and drop_p > 0.0
    if gate_up.is_cuda:
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, gate_up.device)
        if rows >= 4 and inter >= 4096:
            emit_amax = row_amax_out is not None
            if emit_amax:
                row_amax_out.zero_()
                amax_arg = row_amax_out
            else:
                amax_arg = seed_ptr
            if emit_nvfp4:
                assert nvfp4_plan is not None
                out_q_arg, out_sf_arg = nvfp4_plan.out_q, nvfp4_plan.out_sf
                ring_arg, s_glob_arg, step_arg = nvfp4_plan.ring, nvfp4_plan.s_glob_buf, nvfp4_plan.step_ptr
                headroom_v, k_sf_pad_v = float(nvfp4_plan.headroom), int(nvfp4_plan.k_sf_pad)
                use_quad = (rows >= 16384 and rows % 128 == 0) if _force_quad is None else _force_quad
                block_m = 4 if use_quad else 2
                grid_m = (triton.cdiv(rows, 128) * 32) if use_quad else triton.cdiv(rows, block_m)
            else:
                out_q_arg = out_sf_arg = d_gate_up
                ring_arg = step_arg = seed_ptr
                s_glob_arg = d_gate_up
                headroom_v, k_sf_pad_v = 16.0, 4
                use_quad = False
                block_m = 4
                grid_m = triton.cdiv(rows, 4)
            _swiglu_packed_bwd_colmajor_kernel[(triton.cdiv(inter, 1024), grid_m)](
                gate_up,
                d_swiglu,
                d_gate_up,
                amax_arg,
                seed_ptr,
                out_q_arg,
                out_sf_arg,
                ring_arg,
                s_glob_arg,
                step_arg,
                rows,
                gate_up.stride(0),
                d_swiglu.stride(0),
                d_gate_up.stride(0),
                inter,
                int(base_row),
                drop_threshold_u16(drop_p),
                float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
                seed_i,
                HAS_SEED_PTR=has_seed_ptr,
                WRITE_SWIGLU_INPLACE=write_swiglu_inplace,
                HAS_DROPOUT=has_drop,
                EMIT_AMAX=emit_amax,
                EVEN_WIDTH=(inter % 2 == 0),
                BLOCK_N=1024,
                BLOCK_M=block_m,
                EMIT_NVFP4=emit_nvfp4,
                HEADROOM=headroom_v,
                K_SF_PAD=k_sf_pad_v,
                QUAD_STRIDE=use_quad,
                num_warps=4,
            )
            return d_gate_up
        grid = (rows, triton.cdiv(inter, _ELEM_BLOCK))
        _swiglu_packed_bwd_with_out_kernel[grid](
            gate_up,
            d_swiglu,
            d_gate_up,
            seed_ptr,
            gate_up.stride(0),
            d_swiglu.stride(0),
            d_gate_up.stride(0),
            inter,
            int(base_row),
            drop_threshold_u16(drop_p),
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            WRITE_SWIGLU_INPLACE=write_swiglu_inplace,
            HAS_DROPOUT=has_drop,
            EVEN_WIDTH=(inter % 2 == 0),
            BLOCK=_ELEM_BLOCK,
            num_warps=8,
        )
        if row_amax_out is not None:
            row_amax_out.copy_(d_gate_up.abs().amax(dim=-1).float().view(torch.int32))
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
    if row_amax_out is not None:
        row_amax_out.copy_(d_gate_up.abs().amax(dim=-1).float().view(torch.int32))
    if sw is not None:
        d_swiglu.copy_(sw)
        if has_drop:
            stateless_dropout_(d_swiglu, drop_p, drop_seed, base_row=base_row)
    return d_gate_up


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
    precision_plan: ResolvedPrecisionPlan | None = None,
) -> None:
    """Compile every Triton kernel in this module once on a 16-aligned dummy batch at model load."""
    if device.type != "cuda":
        return
    x = torch.zeros((16, hidden_size), device=device, dtype=dtype)
    w = torch.zeros(hidden_size, device=device, dtype=norm_weight_dtype)
    y, rstd = centered_rmsnorm_fwd(x, w, 1e-6)
    centered_rmsnorm_fwd(x, w, 1e-6, drop_out=torch.empty_like(x), drop_p=0.05, drop_seed=1)
    centered_rmsnorm_recompute(x, w, rstd)
    centered_rmsnorm_recompute(x, w, rstd, drop_p=0.05, drop_seed=1)
    centered_rmsnorm_bwd_dx(y, x, w, rstd)
    centered_rmsnorm_bwd_dx(y, x, w, rstd, add_to=x)
    centered_rmsnorm_bwd_dx(y, x, w, rstd, add_to=x, dy_add=y, dy_add_drop_p=0.05, dy_add_seed=1)
    centered_rmsnorm_bwd_dx(y, x, w, rstd, residual=x)
    x_out, rstd_post = fused_post_norm_res_fwd(x, y, w, 1e-6)
    x_mid, h_next, r1, r2 = fused_post_norm_res_pre_norm_fwd(x, y, w, 1e-6, w, 1e-6, write_x_mid=True)
    fused_post_norm_res_pre_norm_fwd(
        x, y, w, 1e-6, w, 1e-6, write_x_mid=True, h_next_drop_out=torch.empty_like(x), drop_p=0.05, drop_seed=1
    )
    fused_post_norm_res_pre_norm_fwd(x, y, w, 1e-6, w, 1e-6, write_x_mid=False)
    fused_post_norm_res_pre_norm_recompute(x, y, w, r1, w, r2)
    fused_post_norm_res_pre_norm_recompute(x, y, w, r1, w, r2, write_x_mid=False)
    fused_post_norm_res_pre_norm_recompute(x, y, w, r1, w, r2, write_h_next=False)
    fused_post_norm_res_pre_norm_recompute(x, y, w, r1, w, r2, drop_p=0.05, drop_seed=1)
    seed_dev_bwd = torch.ones((), device=device, dtype=torch.int32)
    centered_rmsnorm_bwd_dx(h_next, x, w, r1, add_to=x_out, dy_add=y, dy_add_drop_p=0.05, dy_add_seed=1, h_drop_out=y)
    centered_rmsnorm_bwd_dx(
        h_next, x, w, r1, add_to=x_out, dy_add=y, dy_add_drop_p=0.05, dy_add_seed=seed_dev_bwd, h_drop_out=y
    )
    is_blackwell = _is_blackwell(device)
    fused_sandwich_bwd(h_next, x_out, x_mid, y, w, r2, w, r1)
    fused_sandwich_bwd(h_next, x_out, x_mid, y, w, r2, w, r1, h_pre_drop_out=h_next, drop_p=0.05, drop_seed=1)
    if is_blackwell and hidden_size > 4096:
        for h_out, dp, sd in ((None, 0.0, 1), (h_next, 0.05, 1), (h_next, 0.05, seed_dev_bwd)):
            fused_sandwich_bwd(
                h_next, x_out, x_mid, y, w, r2, w, r1, from_residual=True, h_pre_drop_out=h_out, drop_p=dp, drop_seed=sd
            )
            for fr, rc in ((True, False), (False, True)):
                fused_sandwich_bwd(
                    h_next,
                    x_out,
                    x_mid,
                    y,
                    w,
                    r2,
                    w,
                    r1,
                    from_residual=fr,
                    recompute_x_mid=rc,
                    h_pre_drop_out=h_out,
                    drop_p=dp,
                    drop_seed=sd,
                    _force_tiled=True,
                )

    q_cols = n_q_heads * head_dim
    k_cols = n_kv_heads * head_dim
    # Use seq_len=16 so Triton compiles with tt.divisibility=16 matching every canonical training shape.
    qkvg = torch.zeros((32, q_cols + 2 * k_cols + q_cols), device=device, dtype=dtype)
    cos_b1 = torch.ones((1, 16, head_dim), device=device, dtype=dtype)
    sin_b1 = torch.zeros((1, 16, head_dim), device=device, dtype=dtype)
    cos_b2 = torch.ones((2, 16, head_dim), device=device, dtype=dtype)
    sin_b2 = torch.zeros((2, 16, head_dim), device=device, dtype=dtype)
    for c_arg, s_arg in ((cos_b1, sin_b1), (cos_b2, sin_b2), (None, None)):
        qr, kr, vr, q_rs, k_rs = fused_qkv_qk_norm_scale_rope_fwd(
            qkvg,
            c_arg,
            s_arg,
            batch=2,
            seq_len=16,
            n_q_heads=n_q_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            qk_eps=1e-6,
            qk_scale=3.87,
        )
        dqkvg = torch.empty_like(qkvg)
        fused_qkv_qk_norm_scale_rope_bwd(qr, kr, vr, qr, kr, q_rs, k_rs, c_arg, s_arg, dqkvg, qk_scale=3.87)
        if is_blackwell:
            # Warm both Blackwell sub-frame head chunk sizes (16@<=2k/4k-fwd, 4@>=4k-bwd/8k-fwd).
            for chunk_h in (4, 16):
                if n_q_heads % chunk_h != 0:
                    continue
                qr, kr, vr, q_rs, k_rs = fused_qkv_qk_norm_scale_rope_fwd(
                    qkvg,
                    c_arg,
                    s_arg,
                    batch=2,
                    seq_len=16,
                    n_q_heads=n_q_heads,
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    qk_eps=1e-6,
                    qk_scale=3.87,
                    _force_1tok=True,
                    _force_chunk_h=chunk_h,
                )
                fused_qkv_qk_norm_scale_rope_bwd(
                    qr, kr, vr, qr, kr, q_rs, k_rs, c_arg, s_arg, dqkvg, qk_scale=3.87, _force_1tok=True, _force_chunk_h=chunk_h
                )

    attn_2d = torch.zeros((16, q_cols), device=device, dtype=dtype)
    qkvg_16 = qkvg[:16]
    gated, gate_save = fused_attn_sigmoid_gate_fwd(attn_2d, qkvg_16[:, q_cols + 2 * k_cols :], save_gate=True)
    fused_attn_sigmoid_gate_fwd(attn_2d, qkvg_16[:, q_cols + 2 * k_cols :], save_gate=False)
    o_drop_16 = torch.empty_like(attn_2d)
    for nw in (8, 16):
        fused_attn_sigmoid_gate_fwd(
            attn_2d, qkvg_16[:, q_cols + 2 * k_cols :], save_gate=True, drop_out=o_drop_16, drop_p=0.05, drop_seed=1, _num_warps=nw
        )
        fused_attn_sigmoid_gate_fwd(
            attn_2d, qkvg_16[:, q_cols + 2 * k_cols :], save_gate=False, drop_out=o_drop_16, drop_p=0.05, drop_seed=1, _num_warps=nw
        )
    fused_attn_sigmoid_gate_bwd(gated, attn_2d, gate_save, qkvg_16[:, q_cols + 2 * k_cols :], recompute_gated_inplace=True)
    fused_attn_sigmoid_gate_bwd(
        gated, attn_2d, gate_save, qkvg_16[:, q_cols + 2 * k_cols :], recompute_gated_inplace=True, drop_p=0.05, drop_seed=1
    )
    fused_attn_sigmoid_gate_bwd(
        gated, attn_2d, gate_save, qkvg_16[:, q_cols + 2 * k_cols :], recompute_gated_inplace=False
    )
    fused_attn_sigmoid_gate_bwd(gated, attn_2d, gate_save, None, recompute_gated_inplace=True, drop_p=0.05, drop_seed=1)
    fused_attn_sigmoid_gate_bwd(
        gated, attn_2d, gate_save, None, recompute_gated_inplace=True, drop_p=0.05, drop_seed=seed_dev_bwd
    )

    gu = torch.zeros((16, 2 * inter), device=device, dtype=dtype)
    dy = torch.zeros((16, inter), device=device, dtype=dtype)
    fused_swiglu_packed_bwd_with_out(gu[:1], dy[:1], write_swiglu_inplace=True)
    fused_swiglu_packed_bwd_with_out(gu[:1], dy[:1], write_swiglu_inplace=True, drop_p=0.05, drop_seed=1)
    fused_swiglu_packed_bwd_with_out(gu[:1], dy[:1], write_swiglu_inplace=False)
    fused_swiglu_packed_bwd_with_out(gu, dy, write_swiglu_inplace=True)
    fused_swiglu_packed_bwd_with_out(gu, dy, write_swiglu_inplace=True, drop_p=0.05, drop_seed=1)
    fused_swiglu_packed_bwd_with_out(gu, dy, write_swiglu_inplace=False)
    if not is_blackwell:
        amax16 = torch.zeros((16,), device=device, dtype=torch.int32)
        fused_swiglu_packed_bwd_with_out(gu, dy, write_swiglu_inplace=True, drop_p=0.05, drop_seed=1, row_amax_out=amax16)
        fused_swiglu_packed_bwd_with_out(gu, dy, write_swiglu_inplace=True, row_amax_out=amax16)
    replay_dropped_swiglu_(gu, dy, 0.05, 1, 1)
    expand_swiglu_derivative_(gu, gu.clone(), 1)
    if precision_plan is None:
        precision_plan = resolve_precision_plan(device, tokens=1024, auto_min_m=1024)
    if precision_plan.nvfp4_enabled and hidden_size % 16 == 0:
        rstd16 = torch.ones((16,), device=device, dtype=torch.float32)
        k_sf_pad = ((hidden_size // 16 + 3) // 4) * 4
        plan16 = Nvfp4DelayedPrequantPlan(
            out_q=torch.empty((16, hidden_size // 2), device=device, dtype=torch.uint8),
            out_sf=torch.zeros((128, k_sf_pad), device=device, dtype=torch.float8_e4m3fn),
            ring=torch.zeros((4,), device=device, dtype=torch.int32),
            s_glob_buf=torch.empty((), device=device, dtype=torch.float32),
            step_ptr=torch.zeros((1,), device=device, dtype=torch.int32),
            k_sf_pad=k_sf_pad,
            headroom=16.0,
            advance_step=False,
        )
        centered_rmsnorm_bwd_dx(x, x, w, rstd16, nvfp4_plan=plan16)
        centered_rmsnorm_bwd_dx(x, x, w, rstd16, residual=x, nvfp4_plan=plan16)
        if inter >= 4096 and inter % 64 == 0:
            k_sf_gu = ((2 * inter // 16 + 3) // 4) * 4
            plan_gu16 = Nvfp4DelayedPrequantPlan(
                out_q=torch.empty((16, inter), device=device, dtype=torch.uint8),
                out_sf=torch.zeros((128, k_sf_gu), device=device, dtype=torch.float8_e4m3fn),
                ring=torch.zeros((4,), device=device, dtype=torch.int32),
                s_glob_buf=torch.empty((), device=device, dtype=torch.float32),
                step_ptr=torch.zeros((1,), device=device, dtype=torch.int32),
                k_sf_pad=k_sf_gu,
                headroom=16.0,
                advance_step=False,
            )
            seed_dev_nv = torch.ones((), device=device, dtype=torch.int32)
            for q_flag in (False, True):
                for sd in (1, seed_dev_nv):
                    fused_swiglu_packed_bwd_with_out(
                        gu,
                        dy,
                        write_swiglu_inplace=True,
                        drop_p=0.05,
                        drop_seed=sd,
                        nvfp4_plan=plan_gu16,
                        _force_quad=q_flag,
                    )
        qkvg_prefix = q_cols + 2 * k_cols
        qkvg_total = qkvg_prefix + q_cols
        if q_cols >= 1024 and q_cols % 64 == 0 and qkvg_prefix % 64 == 0:
            k_sf_qkvg = ((qkvg_total // 16 + 3) // 4) * 4
            plan_qkvg16 = Nvfp4DelayedPrequantPlan(
                out_q=torch.empty((16, qkvg_total // 2), device=device, dtype=torch.uint8),
                out_sf=torch.zeros((128, k_sf_qkvg), device=device, dtype=torch.float8_e4m3fn),
                ring=torch.zeros((4,), device=device, dtype=torch.int32),
                s_glob_buf=torch.empty((), device=device, dtype=torch.float32),
                step_ptr=torch.zeros((1,), device=device, dtype=torch.int32),
                k_sf_pad=k_sf_qkvg,
                headroom=16.0,
                advance_step=False,
            )
            seed_dev_qkv = torch.ones((), device=device, dtype=torch.int32)
            for sd in (1, seed_dev_qkv):
                fused_attn_sigmoid_gate_bwd(
                    gated,
                    attn_2d,
                    gate_save,
                    None,
                    recompute_gated_inplace=True,
                    drop_p=0.05,
                    drop_seed=sd,
                    nvfp4_plan=plan_qkvg16,
                    nvfp4_col_offset=qkvg_prefix,
                )
            quantize_nvfp4_prefix(qkvg_16[:, :qkvg_prefix].contiguous(), plan_qkvg16)
    fp8_be = precision_plan.fp8_backend
    if fp8_be in ("deepgemm", "mxfp8") and hidden_size <= _MAX_SINGLE_PASS_HIDDEN and hidden_size % 128 == 0:
        seed_dev = torch.ones((), device=device, dtype=torch.int32)
        q16 = torch.empty((16, hidden_size), device=device, dtype=torch.float8_e4m3fn)
        x_drop16 = torch.empty_like(x)
        if fp8_be == "mxfp8":
            for nw in (2, 16):
                for sd in (1, seed_dev):
                    fused_post_norm_res_pre_norm_fp8_fwd(
                        x, y, w, 1e-6, w, 1e-6, write_x_mid=True, q_out=q16,
                        h_next_drop_out=x_drop16, drop_p=0.05, drop_seed=sd, backend="mxfp8", _num_warps=nw,
                    )
            fused_post_norm_res_pre_norm_fp8_fwd(
                x, y, w, 1e-6, w, 1e-6, write_x_mid=True, q_out=q16,
                h_next_drop_out=x_drop16, drop_p=0.0, drop_seed=0, backend="mxfp8", _num_warps=2,
            )
            if q_cols % 128 == 0:
                qo16 = torch.empty((16, q_cols), device=device, dtype=torch.float8_e4m3fn)
                o_backends = ("mxfp8", "deepgemm") if precision_plan.use_1k_deepgemm_sub else ("mxfp8",)
                for o_be in o_backends:
                    for save_g in (True, False):
                        for sd in (1, seed_dev):
                            fused_attn_sigmoid_gate_fp8_fwd(
                                attn_2d, qkvg_16[:, q_cols + 2 * k_cols :], save_gate=save_g,
                                q_out=qo16, drop_out=o_drop_16, drop_p=0.05, drop_seed=sd, backend=o_be,
                            )
            if inter >= 128 and inter % 128 == 0:
                fused_swiglu_fwd_b128_fp8_drop(gu, drop_p=0.05, drop_seed=1)
                fused_swiglu_fwd_b128_fp8_drop(gu, drop_p=0.0, drop_seed=0)
                fused_swiglu_fwd_b32_int4_fp8_drop(gu, drop_p=0.05, drop_seed=1)
                fused_swiglu_fwd_b32_int4_fp8_drop(gu, drop_p=0.0, drop_seed=0)
                if precision_plan.use_1k_deepgemm_sub:
                    for sd in (1, seed_dev):
                        fused_swiglu_fwd_fp8_drop(gu, drop_p=0.05, drop_seed=sd, backend="deepgemm")
        else:
            ng = (hidden_size // 128 + 3) // 4
            sf16 = torch.zeros((ng, 16), device=device, dtype=torch.int32).t()[:16, :]
            sf16_tiled = torch.zeros((1, ng, 16), device=device, dtype=torch.int32)
            for sd in (1, seed_dev):
                fused_post_norm_res_pre_norm_fwd(
                    x, y, w, 1e-6, w, 1e-6, write_x_mid=True, h_next_drop_out=x_drop16, drop_p=0.05, drop_seed=sd
                )
                fused_post_norm_res_pre_norm_fwd(
                    x, y, w, 1e-6, w, 1e-6, write_x_mid=True, fp8_1x128_out=(q16, sf16)
                )
                fused_post_norm_res_pre_norm_fwd(
                    x, y, w, 1e-6, w, 1e-6, write_x_mid=True,
                    h_next_drop_out=x_drop16, drop_p=0.05, drop_seed=sd, fp8_1x128_out=(q16, sf16),
                )
                fused_post_norm_res_pre_norm_fp8_fwd(
                    x, y, w, 1e-6, w, 1e-6, write_x_mid=True, q_out=q16,
                    h_next_drop_out=x_drop16, drop_p=0.05, drop_seed=sd, backend="deepgemm",
                )
            if q_cols % 128 == 0:
                qo16 = torch.empty((16, q_cols), device=device, dtype=torch.float8_e4m3fn)
                for save_g in (True, False):
                    for sd in (1, seed_dev):
                        fused_attn_sigmoid_gate_fp8_fwd(
                            attn_2d, qkvg_16[:, q_cols + 2 * k_cols :], save_gate=save_g,
                            q_out=qo16, drop_out=o_drop_16, drop_p=0.05, drop_seed=sd, backend="deepgemm",
                        )
            if hidden_size > 4096 and hidden_size % 512 == 0:
                for sd in (1, seed_dev):
                    seed_i, seed_ptr, has_seed_ptr = split_drop_seed(sd, device)
                    rstd_tmp = torch.empty((16,), device=device, dtype=torch.float32)
                    for w_drop in (False, True):
                        _post_norm_res_pre_norm_fwd_tiled_fp8_1x128[(16,)](
                            x, y, w, w, x, x, x, q16, sf16, rstd_tmp, rstd_tmp, seed_ptr,
                            x.stride(0), x.stride(0), x.stride(0), q16.stride(0), sf16.stride(0), sf16.stride(1), 0,
                            1e-6, 1e-6, 0, drop_threshold_u16(0.05) if w_drop else 0,
                            float(1.0 / 0.95) if w_drop else 1.0, seed_i,
                            HAS_SEED_PTR=has_seed_ptr, WRITE_H_NEXT_BF16=not w_drop, WRITE_H_NEXT_DROP=w_drop,
                            EVEN_WIDTH=True, HIDDEN=hidden_size, FLOOR=1e-4, FMAX=E4M3_MAX, SF_TILE_ROWS=0, num_warps=2,
                        )
                        if not has_seed_ptr and not w_drop:
                            _post_norm_res_pre_norm_fwd_tiled_fp8_1x128[(16,)](
                                x, y, w, w, x, x, x, q16, sf16_tiled, rstd_tmp, rstd_tmp, seed_ptr,
                                x.stride(0), x.stride(0), x.stride(0), q16.stride(0),
                                sf16_tiled.stride(2), sf16_tiled.stride(1), sf16_tiled.stride(0),
                                1e-6, 1e-6, 0, 0, 1.0, seed_i,
                                HAS_SEED_PTR=False, WRITE_H_NEXT_BF16=True, WRITE_H_NEXT_DROP=False,
                                EVEN_WIDTH=True, HIDDEN=hidden_size, FLOOR=1e-4, FMAX=E4M3_MAX,
                                SF_TILE_ROWS=8192, num_warps=2,
                            )
    elif fp8_be == "scaled_mm":
        seed_dev = torch.ones((), device=device, dtype=torch.int32)
        qh16 = torch.empty((16, hidden_size), device=device, dtype=torch.float8_e4m3fn)
        sh16 = torch.empty((16, 1), device=device, dtype=torch.float32)
        centered_rmsnorm_bwd_dx(y, x, w, rstd, row_fp8_out=(qh16, sh16))
        centered_rmsnorm_bwd_dx(y, x, w, rstd, residual=x, row_fp8_out=(qh16, sh16))
        for sd in (1, seed_dev):
            fused_post_norm_res_pre_norm_fwd(
                x, y, w, 1e-6, w, 1e-6, write_x_mid=True, row_fp8_out=(qh16, sh16)
            )
            fused_post_norm_res_pre_norm_fwd(
                x, y, w, 1e-6, w, 1e-6, write_x_mid=True,
                h_next_drop_out=torch.empty_like(x), drop_p=0.05, drop_seed=sd, row_fp8_out=(qh16, sh16),
            )
        if q_cols <= _MAX_SINGLE_PASS_HIDDEN:
            qq16 = torch.empty((16, q_cols), device=device, dtype=torch.float8_e4m3fn)
            sq16 = torch.empty((16, 1), device=device, dtype=torch.float32)
            for save_g in (True, False):
                fused_attn_sigmoid_gate_fwd(
                    attn_2d, qkvg_16[:, q_cols + 2 * k_cols :], save_gate=save_g, row_fp8_out=(qq16, sq16)
                )
                for sd in (1, seed_dev):
                    for w_cnt in (8, 16):
                        fused_attn_sigmoid_gate_fwd(
                            attn_2d, qkvg_16[:, q_cols + 2 * k_cols :], save_gate=save_g,
                            drop_out=o_drop_16, drop_p=0.05, drop_seed=sd, row_fp8_out=(qq16, sq16), _num_warps=w_cnt,
                        )
    if q_cols % 32 == 0 and 1 <= lora_rank <= 128:
        dho16 = torch.zeros((16, lora_rank), device=device, dtype=dtype)
        ao16 = torch.zeros((lora_rank, q_cols), device=device, dtype=dtype)
        dao16 = torch.zeros((lora_rank, q_cols), device=device, dtype=dtype)
        seed_dev_o = torch.ones((), device=device, dtype=torch.int32)
        for sd in (1, seed_dev_o):
            fused_o_dx_sigmoid_gate_dao(
                attn_2d, dho16, ao16, attn_2d, gate_save, qkvg_16[:, q_cols + 2 * k_cols :], dao16,
                accum_dao=True, drop_p=0.05, drop_seed=sd,
            )
    warm_lora_epilogue_kernels(device, dtype, hidden_size, q_cols, k_cols, inter, lora_rank=lora_rank)

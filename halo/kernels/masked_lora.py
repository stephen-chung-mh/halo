"""Fast-hash (Murmur3 ``fmix32``) counter-keyed LoRA dropout and Hopper Tensor-Core Triton kernels:

- ``fmix32`` / ``drop_threshold_u32`` / ``cpu_philox_mask``: bit-consistent CPU/GPU counter-keyed dropout masks
  strictly invariant to ``base_row`` / token-tiling / rematerialization tier.
- ``fused_masked_lora_a_fwd``: cuBLAS ``X @ A_i^T`` paired with fast ``fmix32`` dropout (zero extra allocation when
  ``inplace_last=True`` for single-projection sites like ``o_proj`` and ``down_proj``; at most one transient buffer
  for multi-projection sites).
- ``fused_masked_lora_dx_add_``: Hopper-tiled Tensor-Core Triton kernel fusing ``dst += sum_i drop_i(s_i * dH_i @ A_i)``
  with zero wide temporary allocations.
- ``fused_rmsnorm_masked_lora_da``: Hopper-tiled Tensor-Core Triton kernel fusing centered ``(1 + w)`` RMSNorm
  recompute + independent per-projection ``fmix32`` masks + deterministic split-T ``dA_i = s_i * dH_i^T @ h_drop_i``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl

_DROP_BLOCK = 4096
_BLOCK_R = 64
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


def drop_threshold_u32(drop_p: float) -> int:
    """Unsigned 32-bit integer threshold ``floor(drop_p * 2^32)`` matching GPU ``uint32`` comparisons."""
    if drop_p <= 0.0:
        return 0
    if drop_p >= 1.0:
        return 0x100000000
    return int(drop_p * 4294967296.0)


@triton.jit
def fmix32(x):
    """MurmurHash3 32-bit finalizer (full avalanche, 2 integer multiplies + 3 xor-shifts)."""
    x = x ^ (x >> 16)
    x = x * tl.full((), 0x85EBCA6B, tl.uint32)
    x = x ^ (x >> 13)
    x = x * tl.full((), 0xC2B2AE35, tl.uint32)
    x = x ^ (x >> 16)
    return x


def cpu_philox_mask(
    rows: int, width: int, drop_p: float, seed: int, *, base_row: int = 0
) -> torch.Tensor:
    """Pure counter-keyed CPU dropout mask bit-identical to GPU ``fmix32`` and strictly invariant to ``base_row``."""
    idx = (
        torch.arange(base_row, base_row + rows, dtype=torch.int64)[:, None] * width
        + torch.arange(width, dtype=torch.int64)[None, :]
    )
    x = (idx ^ (int(seed) & 0x7FFFFFFF)) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    return x >= drop_threshold_u32(drop_p)


# ---------------------------------------------------------------------------
# 1. Fast Counter-Keyed Elementwise Dropout + Forward X @ A^T
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["base_elem", "thresh_u32", "scale", "seed"])
def _fmix_dropout_into_kernel(
    dst_ptr,
    src_ptr,
    n_elements,
    base_elem,
    thresh_u32,
    scale,
    seed,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    h = fmix32((base_elem + offs).to(tl.uint32) ^ seed.to(tl.uint32))
    y = tl.where(h >= thresh_u32.to(tl.uint32), x * scale, 0.0)
    tl.store(dst_ptr + offs, y.to(dst_ptr.dtype.element_ty), mask=mask)


def _fmix_dropout_into(
    dst: torch.Tensor, src: torch.Tensor, drop_p: float, seed: int, *, base_row: int = 0
) -> None:
    """Write ``drop(src, drop_p, seed, base_row)`` into contiguous ``dst`` (may alias ``src`` for in-place)."""
    n = src.numel()
    if n == 0:
        return
    scale = 1.0 / (1.0 - drop_p)
    base_elem = int(base_row) * (src.shape[1] if src.ndim == 2 else 1)
    _fmix_dropout_into_kernel[(triton.cdiv(n, _DROP_BLOCK),)](
        dst,
        src,
        n,
        base_elem,
        drop_threshold_u32(drop_p),
        float(scale),
        int(seed) & 0x7FFFFFFF,
        BLOCK=_DROP_BLOCK,
        num_warps=8,
    )


def fused_masked_lora_a_fwd(
    x: torch.Tensor,
    weights_a: Sequence[torch.Tensor],
    *,
    drop_p: float = 0.0,
    seeds: Sequence[int] = (),
    base_row: int = 0,
    inplace_last: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Compute ``(drop(x, drop_p, seed_i) @ a_i.T, ...)`` on cuBLAS with fast ``fmix32`` per-projection dropout.

    When ``inplace_last=True`` and ``len(weights_a) == 1`` with contiguous CUDA ``x``, drops ``x`` in place with zero
    extra activation allocation (caller must not reuse ``x`` afterward).
    """
    n_proj = len(weights_a)
    if not (1 <= n_proj <= 3):
        raise ValueError(f"fused_masked_lora_a_fwd supports 1..3 projections, got {n_proj}")
    rows, width = x.shape
    if rows == 0:
        return tuple(torch.empty((0, a.shape[0]), device=x.device, dtype=x.dtype) for a in weights_a)
    has_drop = drop_p > 0.0
    if has_drop and len(seeds) < n_proj:
        raise ValueError(f"Expected {n_proj} dropout seeds, got {len(seeds)}")
    if not has_drop:
        return tuple(torch.mm(x, a.t()) for a in weights_a)

    if x.is_cuda and x.dtype in _SUPPORTED_DTYPES and all(a.dtype == x.dtype for a in weights_a):
        src = x.contiguous()
        if n_proj == 1:
            if inplace_last and src is x:
                _fmix_dropout_into(src, src, drop_p, seeds[0], base_row=base_row)
                return (torch.mm(src, weights_a[0].t()),)
            buf = torch.empty_like(src)
            _fmix_dropout_into(buf, src, drop_p, seeds[0], base_row=base_row)
            return (torch.mm(buf, weights_a[0].t()),)
        buf = torch.empty_like(src)
        outs: list[torch.Tensor] = []
        for i, a in enumerate(weights_a):
            _fmix_dropout_into(buf, src, drop_p, seeds[i], base_row=base_row)
            outs.append(torch.mm(buf, a.t()))
        return tuple(outs)

    scale = 1.0 / (1.0 - drop_p)
    outs_cpu: list[torch.Tensor] = []
    for i, a in enumerate(weights_a):
        keep = cpu_philox_mask(rows, width, drop_p, seeds[i], base_row=base_row).to(x.device)
        x_drop = torch.where(keep, x.float() * scale, 0.0).to(x.dtype)
        outs_cpu.append(torch.mm(x_drop, a.t()))
    return tuple(outs_cpu)


# ---------------------------------------------------------------------------
# 2. Backward dX: dst += sum_i drop_mask(s_i * (dH_i @ A_i), p, seed_i)
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "rows",
        "base_row",
        "thresh_u32",
        "eff_scale0",
        "eff_scale1",
        "eff_scale2",
        "seed0",
        "seed1",
        "seed2",
    ]
)
def _masked_lora_dx_add_kernel(
    dst_ptr,
    dh0_ptr,
    dh1_ptr,
    dh2_ptr,
    a0_ptr,
    a1_ptr,
    a2_ptr,
    rows,
    width,
    r0,
    r1,
    r2,
    stride_dst,
    stride_dh0,
    stride_dh1,
    stride_dh2,
    stride_a0,
    stride_a1,
    stride_a2,
    base_row,
    thresh_u32,
    eff_scale0,
    eff_scale1,
    eff_scale2,
    seed0,
    seed1,
    seed2,
    N_PROJ: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < rows
    n_mask = n_offs < width

    total = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    thresh = thresh_u32.to(tl.uint32)
    if HAS_DROPOUT:
        lin = ((base_row + m_offs[:, None]) * width + n_offs[None, :]).to(tl.uint32)

    acc0 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for r_start in range(0, r0, BLOCK_R):
        r_offs = (r_start + tl.arange(0, BLOCK_R)).to(tl.int64)
        r_mask = r_offs < r0
        dh0 = tl.load(
            dh0_ptr + m_offs[:, None] * stride_dh0 + r_offs[None, :],
            mask=m_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        a0 = tl.load(
            a0_ptr + r_offs[:, None] * stride_a0 + n_offs[None, :],
            mask=r_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc0 = tl.dot(dh0, a0, acc0)
    if HAS_DROPOUT:
        total += tl.where(fmix32(lin ^ seed0.to(tl.uint32)) >= thresh, acc0 * eff_scale0, 0.0)
    else:
        total += acc0 * eff_scale0

    if N_PROJ >= 2:
        acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for r_start in range(0, r1, BLOCK_R):
            r_offs = (r_start + tl.arange(0, BLOCK_R)).to(tl.int64)
            r_mask = r_offs < r1
            dh1 = tl.load(
                dh1_ptr + m_offs[:, None] * stride_dh1 + r_offs[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            a1 = tl.load(
                a1_ptr + r_offs[:, None] * stride_a1 + n_offs[None, :],
                mask=r_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc1 = tl.dot(dh1, a1, acc1)
        if HAS_DROPOUT:
            total += tl.where(fmix32(lin ^ seed1.to(tl.uint32)) >= thresh, acc1 * eff_scale1, 0.0)
        else:
            total += acc1 * eff_scale1

    if N_PROJ >= 3:
        acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for r_start in range(0, r2, BLOCK_R):
            r_offs = (r_start + tl.arange(0, BLOCK_R)).to(tl.int64)
            r_mask = r_offs < r2
            dh2 = tl.load(
                dh2_ptr + m_offs[:, None] * stride_dh2 + r_offs[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            a2 = tl.load(
                a2_ptr + r_offs[:, None] * stride_a2 + n_offs[None, :],
                mask=r_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc2 = tl.dot(dh2, a2, acc2)
        if HAS_DROPOUT:
            total += tl.where(fmix32(lin ^ seed2.to(tl.uint32)) >= thresh, acc2 * eff_scale2, 0.0)
        else:
            total += acc2 * eff_scale2

    dst_ptrs = dst_ptr + m_offs[:, None] * stride_dst + n_offs[None, :]
    dst_mask = m_mask[:, None] & n_mask[None, :]
    dst_val = tl.load(dst_ptrs, mask=dst_mask, other=0.0).to(tl.float32)
    tl.store(dst_ptrs, (dst_val + total).to(dst_ptr.dtype.element_ty), mask=dst_mask)


def fused_masked_lora_dx_add_(
    dst: torch.Tensor,
    dhs: Sequence[torch.Tensor],
    weights_a: Sequence[torch.Tensor],
    scalings: Sequence[float],
    *,
    drop_p: float = 0.0,
    seeds: Sequence[int] = (),
    base_row: int = 0,
) -> torch.Tensor:
    """In-place ``dst += sum_i drop_mask(scalings[i] * (dhs[i] @ weights_a[i]), drop_p, seeds[i])`` with zero wide
    temporary allocations."""
    n_proj = len(dhs)
    if not (1 <= n_proj <= 3) or len(weights_a) != n_proj or len(scalings) != n_proj:
        raise ValueError(f"fused_masked_lora_dx_add_ expects 1..3 matched operands, got {n_proj}")
    rows, width = dst.shape
    if rows == 0:
        return dst
    has_drop = drop_p > 0.0
    if has_drop and len(seeds) < n_proj:
        raise ValueError(f"Expected {n_proj} dropout seeds, got {len(seeds)}")
    inv_keep = (1.0 / (1.0 - drop_p)) if has_drop else 1.0

    if (
        dst.is_cuda
        and dst.dtype in _SUPPORTED_DTYPES
        and dst.stride(-1) == 1
        and all(dh.dtype == dst.dtype and a.dtype == dst.dtype for dh, a in zip(dhs, weights_a, strict=True))
    ):
        if n_proj == 1 and not has_drop:
            dst.addmm_(dhs[0], weights_a[0], alpha=float(scalings[0]))
            return dst
        dh0 = dhs[0].contiguous()
        dh1 = dhs[1].contiguous() if n_proj >= 2 else dh0
        dh2 = dhs[2].contiguous() if n_proj >= 3 else dh0
        a0 = weights_a[0].contiguous()
        a1 = weights_a[1].contiguous() if n_proj >= 2 else a0
        a2 = weights_a[2].contiguous() if n_proj >= 3 else a0
        s0 = (int(seeds[0]) & 0x7FFFFFFF) if has_drop else 0
        s1 = (int(seeds[1]) & 0x7FFFFFFF) if (has_drop and n_proj >= 2) else 0
        s2 = (int(seeds[2]) & 0x7FFFFFFF) if (has_drop and n_proj >= 3) else 0
        block_m = 128 if n_proj == 1 else 64
        block_n = 128
        warps = 8 if n_proj == 1 else 4
        grid = (triton.cdiv(rows, block_m), triton.cdiv(width, block_n))
        _masked_lora_dx_add_kernel[grid](
            dst,
            dh0,
            dh1,
            dh2,
            a0,
            a1,
            a2,
            rows,
            width,
            a0.shape[0],
            a1.shape[0] if n_proj >= 2 else 0,
            a2.shape[0] if n_proj >= 3 else 0,
            dst.stride(0),
            dh0.stride(0),
            dh1.stride(0),
            dh2.stride(0),
            a0.stride(0),
            a1.stride(0),
            a2.stride(0),
            int(base_row),
            drop_threshold_u32(drop_p),
            float(scalings[0]) * inv_keep,
            (float(scalings[1]) * inv_keep) if n_proj >= 2 else 0.0,
            (float(scalings[2]) * inv_keep) if n_proj >= 3 else 0.0,
            s0,
            s1,
            s2,
            N_PROJ=n_proj,
            HAS_DROPOUT=has_drop,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_R=_BLOCK_R,
            num_warps=warps,
            num_stages=3,
        )
        return dst

    acc = torch.zeros_like(dst, dtype=torch.float32)
    for i in range(n_proj):
        term = torch.mm(dhs[i], weights_a[i]).float() * float(scalings[i])
        if has_drop:
            keep = cpu_philox_mask(rows, width, drop_p, seeds[i], base_row=base_row).to(dst.device)
            term = torch.where(keep, term * inv_keep, 0.0)
        acc.add_(term)
    dst.copy_((dst.float() + acc).to(dst.dtype))
    return dst


# ---------------------------------------------------------------------------
# 3. Backward dA: dA_i = s_i * (dH_i^T @ drop(RMSNorm(X), p, seed_i))
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "rows",
        "base_row",
        "t_per_split",
        "norm_offset",
        "thresh_u32",
        "eff_scale0",
        "eff_scale1",
        "eff_scale2",
        "seed0",
        "seed1",
        "seed2",
        "stride_out0_split",
        "stride_out1_split",
        "stride_out2_split",
    ]
)
def _rmsnorm_masked_lora_da_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    dh0_ptr,
    dh1_ptr,
    dh2_ptr,
    out0_ptr,
    out1_ptr,
    out2_ptr,
    rows,
    width,
    r0,
    r1,
    r2,
    stride_x,
    stride_dh0,
    stride_dh1,
    stride_dh2,
    stride_out0_r,
    stride_out1_r,
    stride_out2_r,
    stride_out0_split,
    stride_out1_split,
    stride_out2_split,
    base_row,
    t_per_split,
    norm_offset,
    thresh_u32,
    eff_scale0,
    eff_scale1,
    eff_scale2,
    seed0,
    seed1,
    seed2,
    N_PROJ: tl.constexpr,
    USE_RMSNORM: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    SPLIT_T: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_r = tl.program_id(1).to(tl.int64)
    pid_s = tl.program_id(2)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    n_mask = n_offs < width
    r_mask0 = r_offs < r0
    r_mask1 = r_offs < r1
    r_mask2 = r_offs < r2

    t_start = pid_s * t_per_split
    t_end = tl.minimum(t_start + t_per_split, rows)
    x_dt = x_ptr.dtype.element_ty
    zero_x = tl.zeros((1, 1), dtype=x_dt)
    thresh = thresh_u32.to(tl.uint32)
    u_s0 = seed0.to(tl.uint32)
    u_s1 = seed1.to(tl.uint32)
    u_s2 = seed2.to(tl.uint32)

    if USE_RMSNORM:
        w_scale = norm_offset + tl.load(w_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)

    acc0 = tl.zeros((BLOCK_R, BLOCK_N), dtype=tl.float32)
    if N_PROJ >= 2:
        acc1 = tl.zeros((BLOCK_R, BLOCK_N), dtype=tl.float32)
    if N_PROJ >= 3:
        acc2 = tl.zeros((BLOCK_R, BLOCK_N), dtype=tl.float32)

    col_u32 = n_offs.to(tl.uint32)[None, :]
    for t in range(t_start, t_end, BLOCK_T):
        t_offs = (t + tl.arange(0, BLOCK_T)).to(tl.int64)
        t_mask = t_offs < t_end
        x_tile = tl.load(
            x_ptr + t_offs[:, None] * stride_x + n_offs[None, :],
            mask=t_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        if USE_RMSNORM:
            rs = tl.load(rstd_ptr + t_offs, mask=t_mask, other=0.0).to(tl.float32)
            h_dt = ((x_tile.to(tl.float32) * rs[:, None]) * w_scale[None, :]).to(x_dt)
        else:
            h_dt = x_tile

        if HAS_DROPOUT:
            lin = ((base_row + t_offs) * width).to(tl.uint32)[:, None] + col_u32
            h0 = tl.where(fmix32(lin ^ u_s0) >= thresh, h_dt, zero_x)
        else:
            h0 = h_dt
        dh0 = tl.load(
            dh0_ptr + t_offs[:, None] * stride_dh0 + r_offs[None, :],
            mask=t_mask[:, None] & r_mask0[None, :],
            other=0.0,
        )
        acc0 = tl.dot(tl.trans(dh0), h0, acc0)

        if N_PROJ >= 2:
            if HAS_DROPOUT:  # noqa: SIM108
                h1 = tl.where(fmix32(lin ^ u_s1) >= thresh, h_dt, zero_x)
            else:
                h1 = h_dt
            dh1 = tl.load(
                dh1_ptr + t_offs[:, None] * stride_dh1 + r_offs[None, :],
                mask=t_mask[:, None] & r_mask1[None, :],
                other=0.0,
            )
            acc1 = tl.dot(tl.trans(dh1), h1, acc1)

        if N_PROJ >= 3:
            if HAS_DROPOUT:  # noqa: SIM108
                h2 = tl.where(fmix32(lin ^ u_s2) >= thresh, h_dt, zero_x)
            else:
                h2 = h_dt
            dh2 = tl.load(
                dh2_ptr + t_offs[:, None] * stride_dh2 + r_offs[None, :],
                mask=t_mask[:, None] & r_mask2[None, :],
                other=0.0,
            )
            acc2 = tl.dot(tl.trans(dh2), h2, acc2)

    pid_s64 = pid_s.to(tl.int64)
    if SPLIT_T:  # noqa: SIM108
        out0_base = out0_ptr + pid_s64 * stride_out0_split
    else:
        out0_base = out0_ptr
    tl.store(
        out0_base + r_offs[:, None] * stride_out0_r + n_offs[None, :],
        (acc0 * eff_scale0).to(out0_ptr.dtype.element_ty),
        mask=r_mask0[:, None] & n_mask[None, :],
    )
    if N_PROJ >= 2:
        if SPLIT_T:  # noqa: SIM108
            out1_base = out1_ptr + pid_s64 * stride_out1_split
        else:
            out1_base = out1_ptr
        tl.store(
            out1_base + r_offs[:, None] * stride_out1_r + n_offs[None, :],
            (acc1 * eff_scale1).to(out1_ptr.dtype.element_ty),
            mask=r_mask1[:, None] & n_mask[None, :],
        )
    if N_PROJ >= 3:
        if SPLIT_T:  # noqa: SIM108
            out2_base = out2_ptr + pid_s64 * stride_out2_split
        else:
            out2_base = out2_ptr
        tl.store(
            out2_base + r_offs[:, None] * stride_out2_r + n_offs[None, :],
            (acc2 * eff_scale2).to(out2_ptr.dtype.element_ty),
            mask=r_mask2[:, None] & n_mask[None, :],
        )


def fused_rmsnorm_masked_lora_da(
    x: torch.Tensor,
    dhs: Sequence[torch.Tensor],
    scalings: Sequence[float],
    *,
    norm_weight: torch.Tensor | None = None,
    rstd: torch.Tensor | None = None,
    norm_offset: float = 1.0,
    drop_p: float = 0.0,
    seeds: Sequence[int] = (),
    base_row: int = 0,
    out_dtypes: Sequence[torch.dtype] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Compute ``(scalings[i] * (dhs[i].T @ drop(h, drop_p, seeds[i])), ...)`` where ``h`` is ``x`` or register-fused
    ``RMSNorm(x, norm_weight, rstd)`` without materializing ``h`` or dropped copies in HBM."""
    n_proj = len(dhs)
    if not (1 <= n_proj <= 3) or len(scalings) != n_proj:
        raise ValueError(f"fused_rmsnorm_masked_lora_da expects 1..3 matched projections, got {n_proj}")
    use_norm = norm_weight is not None
    if use_norm and rstd is None:
        raise ValueError("rstd is required when norm_weight is provided")
    rows, width = x.shape
    target_dtypes = tuple(out_dtypes) if out_dtypes is not None else (x.dtype,) * n_proj
    if rows == 0:
        return tuple(
            torch.zeros((dh.shape[1], width), device=x.device, dtype=dt)
            for dh, dt in zip(dhs, target_dtypes, strict=True)
        )
    has_drop = drop_p > 0.0
    if has_drop and len(seeds) < n_proj:
        raise ValueError(f"Expected {n_proj} dropout seeds, got {len(seeds)}")
    inv_keep = (1.0 / (1.0 - drop_p)) if has_drop else 1.0

    if (
        x.is_cuda
        and x.dtype in _SUPPORTED_DTYPES
        and x.stride(-1) == 1
        and all(dh.dtype == x.dtype for dh in dhs)
    ):
        dh0 = dhs[0].contiguous()
        dh1 = dhs[1].contiguous() if n_proj >= 2 else dh0
        dh2 = dhs[2].contiguous() if n_proj >= 3 else dh0
        r0 = dh0.shape[1]
        r1 = dh1.shape[1] if n_proj >= 2 else 0
        r2 = dh2.shape[1] if n_proj >= 3 else 0
        max_r = max(r0, r1, r2)
        block_t = 128
        block_n = 64
        n_blocks = triton.cdiv(width, block_n)
        r_blocks = triton.cdiv(max_r, _BLOCK_R)
        if rows <= 1024:
            split_t = 1
        elif rows <= 2048:
            split_t = 2
        elif rows <= 8192:
            split_t = 4
        else:
            split_t = 8
        t_per_split = triton.cdiv(triton.cdiv(rows, split_t), block_t) * block_t
        split_t = triton.cdiv(rows, t_per_split)
        use_split = split_t > 1
        same_rank = n_proj > 1 and all(dh.shape[1] == r0 for dh in dhs)

        if use_split:
            if same_rank:
                part = torch.empty((n_proj, split_t, r0, width), device=x.device, dtype=torch.float32)
                o0, o1, o2 = part[0], part[1], (part[2] if n_proj == 3 else part[0])
            else:
                part = None
                o0 = torch.empty((split_t, r0, width), device=x.device, dtype=torch.float32)
                o1 = torch.empty((split_t, r1, width), device=x.device, dtype=torch.float32) if n_proj >= 2 else o0
                o2 = torch.empty((split_t, r2, width), device=x.device, dtype=torch.float32) if n_proj >= 3 else o0
        else:
            part = None
            o0 = torch.empty((r0, width), device=x.device, dtype=target_dtypes[0])
            o1 = torch.empty((r1, width), device=x.device, dtype=target_dtypes[1]) if n_proj >= 2 else o0
            o2 = torch.empty((r2, width), device=x.device, dtype=target_dtypes[2]) if n_proj >= 3 else o0

        s0 = (int(seeds[0]) & 0x7FFFFFFF) if has_drop else 0
        s1 = (int(seeds[1]) & 0x7FFFFFFF) if (has_drop and n_proj >= 2) else 0
        s2 = (int(seeds[2]) & 0x7FFFFFFF) if (has_drop and n_proj >= 3) else 0
        grid = (n_blocks, r_blocks, split_t)
        _rmsnorm_masked_lora_da_kernel[grid](
            x,
            norm_weight if use_norm else x,
            rstd if use_norm else x,
            dh0,
            dh1,
            dh2,
            o0,
            o1,
            o2,
            rows,
            width,
            r0,
            r1,
            r2,
            x.stride(0),
            dh0.stride(0),
            dh1.stride(0),
            dh2.stride(0),
            o0.stride(-2),
            o1.stride(-2),
            o2.stride(-2),
            o0.stride(0) if use_split else 0,
            o1.stride(0) if use_split else 0,
            o2.stride(0) if use_split else 0,
            int(base_row),
            int(t_per_split),
            float(norm_offset),
            drop_threshold_u32(drop_p),
            float(scalings[0]) * inv_keep,
            (float(scalings[1]) * inv_keep) if n_proj >= 2 else 0.0,
            (float(scalings[2]) * inv_keep) if n_proj >= 3 else 0.0,
            s0,
            s1,
            s2,
            N_PROJ=n_proj,
            USE_RMSNORM=use_norm,
            HAS_DROPOUT=has_drop,
            SPLIT_T=use_split,
            BLOCK_T=block_t,
            BLOCK_N=block_n,
            BLOCK_R=_BLOCK_R,
            num_warps=4,
            num_stages=2,
        )
        if not use_split:
            return (o0,) if n_proj == 1 else ((o0, o1) if n_proj == 2 else (o0, o1, o2))
        if part is not None:
            reduced = part.sum(dim=1)
            if all(dt == target_dtypes[0] for dt in target_dtypes):
                if reduced.dtype != target_dtypes[0]:
                    reduced = reduced.to(target_dtypes[0])
                return tuple(reduced[i] for i in range(n_proj))
            return tuple(
                reduced[i] if reduced.dtype == dt else reduced[i].to(dt)
                for i, dt in enumerate(target_dtypes)
            )
        raw_split = [o0.sum(dim=0)]
        if n_proj >= 2:
            raw_split.append(o1.sum(dim=0))
        if n_proj >= 3:
            raw_split.append(o2.sum(dim=0))
        return tuple(t if t.dtype == dt else t.to(dt) for t, dt in zip(raw_split, target_dtypes, strict=True))

    if use_norm:
        h = ((x.float() * rstd.float()[:, None]) * (norm_offset + norm_weight.float()[None, :])).to(x.dtype)
    else:
        h = x
    outs_cpu: list[torch.Tensor] = []
    for i in range(n_proj):
        if has_drop:
            keep = cpu_philox_mask(rows, width, drop_p, seeds[i], base_row=base_row).to(x.device)
            h_in = torch.where(keep, h.float() * inv_keep, 0.0).to(x.dtype)
        else:
            h_in = h
        da = torch.mm(dhs[i].t(), h_in).float() * float(scalings[i])
        outs_cpu.append(da if target_dtypes[i] == torch.float32 else da.to(target_dtypes[i]))
    return tuple(outs_cpu)


def warm_masked_lora_kernels(
    device: torch.device,
    dtype: torch.dtype,
    norm_weight_dtype: torch.dtype,
    hidden_size: int,
    q_dim: int,
    inter_dim: int,
    lora_rank: int = 64,
    *,
    has_dropout: bool | None = None,
) -> None:
    """Compile the active Triton variants in this module once at model load without redundant dead variants."""
    if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
        return
    drop_modes = (0.05,) if has_dropout is True else ((0.0,) if has_dropout is False else (0.0, 0.05))
    x_h = torch.zeros((1152, hidden_size), device=device, dtype=dtype)
    x_q = torch.zeros((64, q_dim), device=device, dtype=dtype)
    w_h = torch.zeros(hidden_size, device=device, dtype=norm_weight_dtype)
    rstd_h = torch.ones(1152, device=device, dtype=torch.float32)

    a_h = torch.zeros((lora_rank, hidden_size), device=device, dtype=dtype)
    a_q = torch.zeros((lora_rank, q_dim), device=device, dtype=dtype)
    dh_s = torch.zeros((64, lora_rank), device=device, dtype=dtype)
    dh_l = torch.zeros((1152, lora_rank), device=device, dtype=dtype)

    for drop_p in drop_modes:
        seeds3 = (1, 2, 3) if drop_p > 0.0 else ()
        seeds2 = (1, 2) if drop_p > 0.0 else ()
        seeds1 = (1,) if drop_p > 0.0 else ()
        if drop_p > 0.0:
            _fmix_dropout_into(x_q, x_q, drop_p, 1)
            fused_masked_lora_dx_add_(x_q, (dh_s,), (a_q,), (2.0,), drop_p=drop_p, seeds=seeds1)
        fused_masked_lora_dx_add_(x_h[:64], (dh_s, dh_s), (a_h, a_h), (2.0, 2.0), drop_p=drop_p, seeds=seeds2)
        fused_masked_lora_dx_add_(x_h[:64], (dh_s, dh_s, dh_s), (a_h, a_h, a_h), (2.0, 2.0, 2.0), drop_p=drop_p, seeds=seeds3)
        for x_cur, dh_cur, rstd_cur in ((x_h[:64], dh_s, rstd_h[:64]), (x_h, dh_l, rstd_h)):
            fused_rmsnorm_masked_lora_da(
                x_cur, (dh_cur, dh_cur), (2.0, 2.0), norm_weight=w_h, rstd=rstd_cur, drop_p=drop_p, seeds=seeds2
            )
            fused_rmsnorm_masked_lora_da(
                x_cur, (dh_cur, dh_cur), (2.0, 2.0), norm_weight=None, rstd=None, drop_p=drop_p, seeds=seeds2
            )
            fused_rmsnorm_masked_lora_da(
                x_cur, (dh_cur, dh_cur, dh_cur), (2.0, 2.0, 2.0), norm_weight=w_h, rstd=rstd_cur, drop_p=drop_p, seeds=seeds3
            )

"""Fast-hash (``fmix32``) counter-keyed LoRA dropout and 7-seed independent-mask fallback helpers.

Provides bit-consistent CPU/GPU dropout masks invariant to ``base_row`` tiling alongside ``fused_masked_lora_a_fwd``,
``fused_masked_lora_dx_add_``, and ``fused_rmsnorm_masked_lora_da``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl

_DROP_BLOCK = 4096
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_dummy_seed_cache: dict[torch.device, torch.Tensor] = {}


def split_drop_seed(seed: int | torch.Tensor, device: torch.device) -> tuple[int, torch.Tensor, bool]:
    """Normalize an eager Python int or CUDA-Graph device int32 scalar tensor into ``(seed_i, seed_ptr, has_ptr)``."""
    if isinstance(seed, torch.Tensor):
        return 0, seed, True
    dummy = _dummy_seed_cache.get(device)
    if dummy is None:
        dummy = torch.zeros((1,), device=device, dtype=torch.int32)
        _dummy_seed_cache[device] = dummy
    return int(seed) & 0x7FFFFFFF, dummy, False


def scalar_seed_int(seed: int | torch.Tensor) -> int:
    """Resolve a CPU/eager seed to a masked 31-bit Python int."""
    val = int(seed.item()) if isinstance(seed, torch.Tensor) else int(seed)
    return val & 0x7FFFFFFF


@triton.jit
def resolve_seed_u32(seed_val, seed_ptr, HAS_SEED_PTR: tl.constexpr):
    """Read per-step dropout seed from device memory inside CUDA Graphs or use immediate scalar in eager mode."""
    if HAS_SEED_PTR:
        return tl.load(seed_ptr).to(tl.uint32)
    return seed_val.to(tl.uint32)


def drop_threshold_u32(drop_p: float) -> int:
    """Unsigned 32-bit integer threshold ``floor(drop_p * 2^32)`` matching GPU ``uint32`` comparisons."""
    if drop_p <= 0.0:
        return 0
    if drop_p >= 1.0:
        return 0x100000000
    return int(drop_p * 4294967296.0)


def drop_threshold_u16(drop_p: float) -> int:
    """Unsigned 16-bit threshold ``round(drop_p * 2^16)`` for paired-lane ``fmix32`` dropout."""
    if drop_p <= 0.0:
        return 0
    if drop_p >= 1.0:
        return 0x10000
    return int(round(drop_p * 65536.0))


@triton.jit
def fmix32(x):
    """MurmurHash3 32-bit finalizer (full avalanche, 2 integer multiplies + 3 xor-shifts)."""
    x = x ^ (x >> 16)
    x = x * tl.full((), 0x85EBCA6B, tl.uint32)
    x = x ^ (x >> 13)
    x = x * tl.full((), 0xC2B2AE35, tl.uint32)
    x = x ^ (x >> 16)
    return x


@triton.jit
def fmix32_pair_keep_lin(lin_u32, seed_u32, thresh_u16):
    """Paired-lane keep mask from arbitrary uint32 linear index ``lin_u32`` (bit-identical to fast paths)."""
    h = fmix32((lin_u32 >> 1) ^ seed_u32)
    u16 = tl.where((lin_u32 & 1) == 0, h & 0xFFFF, h >> 16)
    return u16 >= thresh_u16


@triton.jit
def fmix32_pair_keep_1d(start_lin_i64, seed_u32, thresh_u16, BLOCK: tl.constexpr, EVEN_START: tl.constexpr):
    """Half-cost paired-lane 1D keep mask over ``[start_lin_i64, start_lin_i64 + BLOCK)`` via ``tl.interleave``."""
    if EVEN_START:
        pidx = ((start_lin_i64 >> 1) + tl.arange(0, BLOCK // 2)).to(tl.uint32)
        h = fmix32(pidx ^ seed_u32)
        return tl.interleave((h & 0xFFFF) >= thresh_u16, (h >> 16) >= thresh_u16)
    lin = (start_lin_i64 + tl.arange(0, BLOCK)).to(tl.uint32)
    return fmix32_pair_keep_lin(lin, seed_u32, thresh_u16)


@triton.jit
def fmix32_pair_keep_row(
    row_i64, col0, width, seed_u32, thresh_u16, BLOCK: tl.constexpr, EVEN_WIDTH: tl.constexpr
):
    """Half-cost paired-lane keep mask for row ``row_i64`` at even column offset ``col0``."""
    if EVEN_WIDTH:
        pidx = (row_i64 * (width // 2) + (col0 // 2) + tl.arange(0, BLOCK // 2)).to(tl.uint32)
        h = fmix32(pidx ^ seed_u32)
        return tl.interleave((h & 0xFFFF) >= thresh_u16, (h >> 16) >= thresh_u16)
    lin = (row_i64 * width + col0 + tl.arange(0, BLOCK)).to(tl.uint32)
    return fmix32_pair_keep_lin(lin, seed_u32, thresh_u16)


@triton.jit
def fmix32_pair_keep_2d(
    rm_u32, col0, width: tl.constexpr, seed_u32, thresh_u16, BLOCK_C: tl.constexpr, EVEN_WIDTH: tl.constexpr
):
    """Half-cost paired-lane keep mask for 2D tile ``(rm_u32, col0 + [0..BLOCK_C))``."""
    if EVEN_WIDTH:
        rc_p = ((col0 >> 1) + tl.arange(0, BLOCK_C // 2)).to(tl.uint32)
        pidx = rm_u32[:, None] * tl.full((), width // 2, dtype=tl.uint32) + rc_p[None, :]
        h = fmix32(pidx ^ seed_u32)
        return tl.interleave((h & 0xFFFF) >= thresh_u16, (h >> 16) >= thresh_u16)
    rc = (col0 + tl.arange(0, BLOCK_C)).to(tl.uint32)
    lin = rm_u32[:, None] * tl.full((), width, dtype=tl.uint32) + rc[None, :]
    return fmix32_pair_keep_lin(lin, seed_u32, thresh_u16)


def cpu_philox_mask(
    rows: int, width: int, drop_p: float, seed: int, *, base_row: int = 0
) -> torch.Tensor:
    """Pure counter-keyed CPU dropout mask bit-identical to GPU paired-lane ``fmix32`` and ``base_row``-invariant."""
    lin = (
        torch.arange(base_row, base_row + rows, dtype=torch.int64)[:, None] * width
        + torch.arange(width, dtype=torch.int64)[None, :]
    )
    x = (((lin >> 1) & 0xFFFFFFFF) ^ (int(seed) & 0x7FFFFFFF)) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    u16 = torch.where((lin & 1) == 0, x & 0xFFFF, x >> 16)
    return u16 >= drop_threshold_u16(drop_p)


@triton.jit(do_not_specialize=["base_elem", "thresh_u16", "scale", "seed"])
def _fmix_dropout_into_kernel(
    dst_ptr,
    src_ptr,
    n_elements,
    base_elem,
    thresh_u16,
    scale,
    seed,
    ADD_TO_DST: tl.constexpr,
    EVEN_START: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    keep = fmix32_pair_keep_1d(base_elem + start, seed.to(tl.uint32), thresh_u16.to(tl.uint32), BLOCK, EVEN_START)
    y = tl.where(keep, x * scale, 0.0)
    if ADD_TO_DST:
        y = tl.load(dst_ptr + offs, mask=mask, other=0.0).to(tl.float32) + y
    tl.store(dst_ptr + offs, y.to(dst_ptr.dtype.element_ty), mask=mask)


def _fmix_dropout_into(
    dst: torch.Tensor,
    src: torch.Tensor,
    drop_p: float,
    seed: int,
    *,
    base_row: int = 0,
    add_to_dst: bool = False,
    scale_mult: float = 1.0,
) -> None:
    """Write ``drop(src, drop_p, seed, base_row) * scale_mult`` into contiguous ``dst`` (accumulating if requested)."""
    n = src.numel()
    if n == 0:
        return
    scale = (1.0 / (1.0 - drop_p)) * scale_mult
    base_elem = int(base_row) * (src.shape[1] if src.ndim == 2 else 1)
    _fmix_dropout_into_kernel[(triton.cdiv(n, _DROP_BLOCK),)](
        dst,
        src,
        n,
        base_elem,
        drop_threshold_u16(drop_p),
        float(scale),
        int(seed) & 0x7FFFFFFF,
        ADD_TO_DST=add_to_dst,
        EVEN_START=(base_elem % 2 == 0),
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
    """Compute ``(drop(x, drop_p, seed_i) @ a_i.T, ...)`` on cuBLAS with fast ``fmix32`` per-projection dropout."""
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
        if n_proj == 1 and inplace_last and src is x:
            _fmix_dropout_into(src, src, drop_p, seeds[0], base_row=base_row)
            return (torch.mm(src, weights_a[0].t()),)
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
    """In-place ``dst += sum_i drop_mask(scalings[i] * (dhs[i] @ weights_a[i]), drop_p, seeds[i])``."""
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
        and dst.is_contiguous()
        and all(dh.dtype == dst.dtype and a.dtype == dst.dtype for dh, a in zip(dhs, weights_a, strict=True))
    ):
        if not has_drop:
            for dh, a, s in zip(dhs, weights_a, scalings, strict=True):
                dst.addmm_(dh, a, alpha=float(s))
            return dst
        tmp = torch.empty_like(dst)
        for i, (dh, a, s) in enumerate(zip(dhs, weights_a, scalings, strict=True)):
            torch.mm(dh, a, out=tmp)
            _fmix_dropout_into(
                dst, tmp, drop_p, seeds[i], base_row=base_row, add_to_dst=True, scale_mult=float(s)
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
    """Compute ``(scalings[i] * (dhs[i].T @ drop(h, drop_p, seeds[i])), ...)`` with optional RMSNorm recompute."""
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

    if use_norm:
        h = ((x.float() * rstd.float()[:, None]) * (norm_offset + norm_weight.float()[None, :])).to(x.dtype)
    else:
        h = x

    if (
        h.is_cuda
        and h.dtype in _SUPPORTED_DTYPES
        and all(dh.dtype == h.dtype for dh in dhs)
    ):
        src = h.contiguous()
        buf = torch.empty_like(src) if has_drop else src
        outs: list[torch.Tensor] = []
        for i, (dh, s, dt) in enumerate(zip(dhs, scalings, target_dtypes, strict=True)):
            if has_drop:
                _fmix_dropout_into(buf, src, drop_p, seeds[i], base_row=base_row)
            da = torch.mm(dh.t(), buf)
            if float(s) != 1.0:
                da = da * float(s)
            outs.append(da if da.dtype == dt else da.to(dt))
        return tuple(outs)

    outs_cpu: list[torch.Tensor] = []
    for i in range(n_proj):
        if has_drop:
            keep = cpu_philox_mask(rows, width, drop_p, seeds[i], base_row=base_row).to(h.device)
            h_in = torch.where(keep, h.float() * inv_keep, 0.0).to(h.dtype)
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
    """Compile the active ``fmix32`` dropout Triton variants once at model load."""
    del norm_weight_dtype, hidden_size, inter_dim, lora_rank
    if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES or has_dropout is False:
        return
    x_q = torch.zeros((64, q_dim), device=device, dtype=dtype)
    _fmix_dropout_into(x_q, x_q, 0.05, 1, add_to_dst=False)
    _fmix_dropout_into(x_q, x_q, 0.05, 1, add_to_dst=True)

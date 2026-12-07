"""Model-agnostic rank-r LoRA epilogue and stateless fmix32 dropout Triton kernels.

Provides Hopper-tuned and Blackwell persistent-TMA warp-specialized kernels for LoRA-B accumulation,
fused LoRA-B + SwiGLU, fused dropout-GEMM forward/backward, and counter-keyed stateless dropout.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from halo.kernels.fused_glu import GluCombine, _glu_forward
from halo.kernels.lowp.frozen_fp8 import rowwise_fp8_from_amax_and_drop
from halo.kernels.lowp.nvfp4_adjoint import (
    Nvfp4DelayedPrequantPlan,
    nvfp4_emit_1d_block_vec4,
    nvfp4_emit_2d_tile_128x64,
)
from halo.kernels.masked_lora import (
    cpu_philox_mask,
    drop_threshold_u16,
    fmix32,
    fmix32_pair_keep_1d,
    fmix32_pair_keep_2d,
    fmix32_pair_keep_row,
    resolve_seed_u32,
    scalar_seed_int,
    split_drop_seed,
)

_ELEM_BLOCK = 2048
_DROP_BLOCK = 4096
_B128_GROUP = 128
_B128_GROUPS_PER_CTA = 8
_B32_INT4_GROUP = 32
_B32_INT4_GROUPS_128_PER_CTA = 4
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



@triton.jit(do_not_specialize=["m_dim", "s_g", "s_u"])
def _fused_lora_b_swiglu_fwd_kernel(
    gu_ptr,
    sw_ptr,
    amax_i32_ptr,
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
    WRITE_ROW_AMAX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass fused ``gate_up += (s_g * h_g @ b_g.T, s_u * h_u @ b_u.T)`` + ``swiglu = silu(g) * u``.

    Eliminates two strided ``beta=1`` read-modify-write passes over ``[T, 2*I]`` and a separate SwiGLU read pass,
    matching the bf16-rounded ``addmm_ -> silu(g)*u`` semantics in registers. When ``WRITE_ROW_AMAX`` is true,
    also reduces per-row ``amax`` into ``amax_i32_ptr`` via monotonic ``atomic_max`` so downstream Hopper rowwise
    FP8 quantization + dropout completes in a single HBM pass."""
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
    sw_bf = ((gf * tl.sigmoid(gf)) * uf).to(out_dt)
    tl.store(sw_ptr + rm[:, None] * stride_swm + rn[None, :], sw_bf, mask=mask_mn)
    if WRITE_ROW_AMAX:
        sw_abs = tl.where(mask_mn, tl.abs(sw_bf.to(tl.float32)), 0.0)
        row_max_i32 = tl.max(sw_abs, axis=1).to(tl.int32, bitcast=True)
        tl.atomic_max(amax_i32_ptr + rm, row_max_i32, mask=mask_m)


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
    row_amax_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update ``gate_up [T, 2*I]`` in-place with gate/up LoRA-B projections and return ``silu(gate) * up [T, I]``.

    When ``row_amax_out`` (an ``int32[T]`` tensor) is supplied, populates each row's bit-cast FP32 absolute
    maximum so downstream rowwise FP8 quantization completes in a single read pass."""
    rows = gate_up.shape[0]
    inter = gate_up.shape[1] // 2
    r_g = h_g.shape[1]
    r_u = h_u.shape[1]
    write_amax = row_amax_out is not None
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
        if write_amax:
            row_amax_out.zero_()
            amax_arg = row_amax_out
        else:
            amax_arg = dst
        block_k = min(64, triton.next_power_of_2(r_g))
        grid = (triton.cdiv(rows, 64), triton.cdiv(inter, 128))
        _fused_lora_b_swiglu_fwd_kernel[grid](
            gate_up,
            dst,
            amax_arg,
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
            WRITE_ROW_AMAX=write_amax,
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
        res = _glu_forward(gate_up[:, :inter], gate_up[:, inter:], GluCombine.silu(), out=sw_out)
    else:
        res = GluCombine.silu()._eager(gate_up[:, :inter], gate_up[:, inter:])
        if sw_out is not None:
            sw_out.copy_(res)
            res = sw_out
    if write_amax:
        row_amax_out.copy_(res.abs().amax(dim=-1).float().view(torch.int32))
    return res



# ---------------------------------------------------------------------------
# 4. Zero-VRAM Stateless Counter-Keyed Dropout (Forward/Recompute/Backward Exact)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["base_elem", "thresh_u16", "scale", "seed"])
def _stateless_dropout_kernel(
    dst_ptr,
    src_ptr,
    seed_ptr,
    n_elements,
    base_elem,
    thresh_u16,
    scale,
    seed,
    HAS_SEED_PTR: tl.constexpr,
    ADD_TO_DST: tl.constexpr,
    EVEN_START: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    seed_u32 = resolve_seed_u32(seed, seed_ptr, HAS_SEED_PTR)
    keep = fmix32_pair_keep_1d(base_elem + start, seed_u32, thresh_u16.to(tl.uint32), BLOCK, EVEN_START)
    y = tl.where(keep, x * scale, 0.0)
    if ADD_TO_DST:
        y = tl.load(dst_ptr + offs, mask=mask, other=0.0).to(tl.float32) + y
    tl.store(dst_ptr + offs, y.to(dst_ptr.dtype.element_ty), mask=mask)


def _cpu_stateless_dropout_mask(
    shape: tuple[int, ...], p: float, seed: int | torch.Tensor, *, base_row: int = 0
) -> torch.Tensor:
    seed_i = scalar_seed_int(seed)
    if len(shape) == 2:
        return cpu_philox_mask(shape[0], shape[1], p, seed_i, base_row=base_row)
    total = 1
    for dim in shape:
        total *= dim
    return cpu_philox_mask(1, total, p, seed_i, base_row=0).view(shape)


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "scale", "seed"])
def _stateless_dropout_2d_strided_kernel(
    dst_ptr,
    src_ptr,
    seed_ptr,
    stride_dst,
    stride_src,
    width,
    base_row,
    thresh_u16,
    scale,
    seed,
    HAS_SEED_PTR: tl.constexpr,
    ADD_TO_DST: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    col0 = col_blk * BLOCK
    cols = col0 + tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(src_ptr + row * stride_src + cols, mask=mask, other=0.0).to(tl.float32)
    seed_u32 = resolve_seed_u32(seed, seed_ptr, HAS_SEED_PTR)
    keep = fmix32_pair_keep_row(
        base_row + row, col0, width, seed_u32, thresh_u16.to(tl.uint32), BLOCK, EVEN_WIDTH
    )
    y = tl.where(keep, x * scale, 0.0)
    if ADD_TO_DST:
        y = tl.load(dst_ptr + row * stride_dst + cols, mask=mask, other=0.0).to(tl.float32) + y
    tl.store(dst_ptr + row * stride_dst + cols, y.to(dst_ptr.dtype.element_ty), mask=mask)


def stateless_dropout(
    x: torch.Tensor,
    p: float,
    seed: int | torch.Tensor,
    *,
    base_row: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Out-of-place deterministic dropout using paired-lane ``fmix32`` hash (0 saved mask bytes)."""
    if p <= 0.0:
        if out is not None:
            out.copy_(x)
            return out
        return x
    scale = 1.0 / (1.0 - p)
    dst_strided = out is not None and not out.is_contiguous()
    if (
        x.is_cuda
        and x.ndim == 2
        and (not x.is_contiguous() or dst_strided)
        and x.stride(1) == 1
        and (out is None or out.stride(1) == 1)
    ):
        rows, width = x.shape
        dst = torch.empty((rows, width), device=x.device, dtype=x.dtype) if out is None else out
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(seed, x.device)
        grid = (rows, triton.cdiv(width, _ELEM_BLOCK))
        _stateless_dropout_2d_strided_kernel[grid](
            dst,
            x,
            seed_ptr,
            dst.stride(0),
            x.stride(0),
            width,
            int(base_row),
            drop_threshold_u16(p),
            scale,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            ADD_TO_DST=False,
            EVEN_WIDTH=(width % 2 == 0),
            BLOCK=_ELEM_BLOCK,
            num_warps=8,
        )
        return dst
    src = x.contiguous()
    dst = torch.empty_like(src) if out is None else out
    if src.is_cuda:
        n = src.numel()
        base_elem = int(base_row) * (src.shape[1] if src.ndim == 2 else 1)
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(seed, src.device)
        _stateless_dropout_kernel[(triton.cdiv(n, _DROP_BLOCK),)](
            dst,
            src,
            seed_ptr,
            n,
            base_elem,
            drop_threshold_u16(p),
            scale,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            ADD_TO_DST=False,
            EVEN_START=(base_elem % 2 == 0),
            BLOCK=_DROP_BLOCK,
            num_warps=8,
        )
        return dst
    keep = _cpu_stateless_dropout_mask(tuple(src.shape), p, seed, base_row=base_row).to(src.device)
    dst.copy_(torch.where(keep, src.float() * scale, 0.0).to(src.dtype))
    return dst


def stateless_dropout_(x: torch.Tensor, p: float, seed: int | torch.Tensor, *, base_row: int = 0) -> torch.Tensor:
    """In-place deterministic dropout using paired-lane ``fmix32`` hash (0 saved mask bytes)."""
    if p <= 0.0:
        return x
    if not x.is_contiguous():
        x.copy_(stateless_dropout(x, p, seed, base_row=base_row))
        return x
    scale = 1.0 / (1.0 - p)
    if x.is_cuda:
        n = x.numel()
        base_elem = int(base_row) * (x.shape[1] if x.ndim == 2 else 1)
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(seed, x.device)
        _stateless_dropout_kernel[(triton.cdiv(n, _DROP_BLOCK),)](
            x,
            x,
            seed_ptr,
            n,
            base_elem,
            drop_threshold_u16(p),
            scale,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            ADD_TO_DST=False,
            EVEN_START=(base_elem % 2 == 0),
            BLOCK=_DROP_BLOCK,
            num_warps=8,
        )
        return x
    keep = _cpu_stateless_dropout_mask(tuple(x.shape), p, seed, base_row=base_row).to(x.device)
    x.copy_(torch.where(keep, x.float() * scale, 0.0).to(x.dtype))
    return x


def stateless_dropout_add_(
    dst: torch.Tensor, src: torch.Tensor, p: float, seed: int | torch.Tensor, *, base_row: int = 0
) -> torch.Tensor:
    """In-place fused ``dst += stateless_dropout(src, p, seed)`` with 0 saved mask bytes."""
    if p <= 0.0:
        return dst.add_(src)
    scale = 1.0 / (1.0 - p)
    if dst.is_cuda and dst.ndim == 2 and (not dst.is_contiguous() or not src.is_contiguous()) and dst.stride(1) == 1:
        src_2d = src if src.stride(1) == 1 else src.contiguous()
        rows, width = dst.shape
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(seed, dst.device)
        grid = (rows, triton.cdiv(width, _ELEM_BLOCK))
        _stateless_dropout_2d_strided_kernel[grid](
            dst,
            src_2d,
            seed_ptr,
            dst.stride(0),
            src_2d.stride(0),
            width,
            int(base_row),
            drop_threshold_u16(p),
            scale,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            ADD_TO_DST=True,
            EVEN_WIDTH=(width % 2 == 0),
            BLOCK=_ELEM_BLOCK,
            num_warps=8,
        )
        return dst
    src_c = src.contiguous()
    if dst.is_cuda and dst.is_contiguous():
        n = dst.numel()
        base_elem = int(base_row) * (dst.shape[1] if dst.ndim == 2 else 1)
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(seed, dst.device)
        _stateless_dropout_kernel[(triton.cdiv(n, _DROP_BLOCK),)](
            dst,
            src_c,
            seed_ptr,
            n,
            base_elem,
            drop_threshold_u16(p),
            scale,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            ADD_TO_DST=True,
            EVEN_START=(base_elem % 2 == 0),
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
        kv_view = qkvg.as_strided(
            (2, rows, k_cols), (k_cols, qkvg.stride(0), 1), storage_offset=qkvg.storage_offset() + q_cols
        )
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


@triton.jit(do_not_specialize=["m_dim", "base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _drop_mm_fwd_splitk_kernel(
    x_ptr,
    a_ptr,
    out_f32_ptr,
    seed_ptr,
    m_dim,
    n_dim: tl.constexpr,
    k_dim: tl.constexpr,
    stride_xm,
    stride_an,
    stride_om,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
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
    k_per_split = tl.cdiv(tl.cdiv(k_dim, SPLIT_K), BLOCK_K) * BLOCK_K
    k_start = pid_sk * k_per_split
    k_end = tl.minimum(k_start + k_per_split, k_dim)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    dt = x_ptr.dtype.element_ty
    rm_u32 = (base_row + rm).to(tl.uint32)
    seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
    thr_u32 = thresh_u16.to(tl.uint32)
    for k0 in range(k_start, k_end, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mk = rk < k_end
        x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        keep = fmix32_pair_keep_2d(rm_u32, k0, k_dim, seed_u32, thr_u32, BLOCK_K, EVEN_WIDTH)
        xd = tl.where(keep, x.to(tl.float32) * drop_scale, 0.0).to(dt)
        a = tl.load(a_ptr + rn[:, None] * stride_an + rk[None, :], mask=mask_n[:, None] & mk[None, :], other=0.0)
        acc = tl.dot(xd, tl.trans(a), acc)
    tl.atomic_add(out_f32_ptr + rm[:, None] * stride_om + rn[None, :], acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["m_dim", "base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _tma_drop_mm_fwd_kernel(
    x_ptr,
    a_ptr,
    out_ptr,
    seed_ptr,
    m_dim,
    n_dim: tl.constexpr,
    k_dim: tl.constexpr,
    stride_xm,
    stride_an,
    stride_om,
    stride_osplit,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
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
    seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
    thr_u32 = thresh_u16.to(tl.uint32)
    for k0 in tl.range(k_start, k_end, BLOCK_K, num_stages=K_STAGES, warp_specialize=WARP_SPEC):
        x = desc_x.load([off_m, k0])
        a = desc_a.load([off_n, k0])
        keep = fmix32_pair_keep_2d(rm_u32, k0, k_dim, seed_u32, thr_u32, BLOCK_K, True)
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
    seed: int | torch.Tensor,
    base_row: int,
    *,
    block_m: int,
    block_n: int = 64,
    split_k: int,
    warp_spec: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    _ensure_tma_allocator()
    rows, k_dim = x.shape
    r_dim = a_mat.shape[0]
    grid = (triton.cdiv(rows, block_m), triton.cdiv(r_dim, block_n), split_k)
    thresh = drop_threshold_u16(drop_p)
    scale = float(1.0 / (1.0 - drop_p))
    seed_i, seed_ptr, has_seed_ptr = split_drop_seed(seed, x.device)
    if split_k == 1:
        dst = torch.empty((rows, r_dim), device=x.device, dtype=x.dtype) if out is None else out
        _tma_drop_mm_fwd_kernel[grid](
            x,
            a_mat,
            dst,
            seed_ptr,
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
            HAS_SEED_PTR=has_seed_ptr,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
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
        seed_ptr,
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
        HAS_SEED_PTR=has_seed_ptr,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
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
    seed: int | torch.Tensor,
    *,
    base_row: int = 0,
    inplace_x: bool = False,
    out: torch.Tensor | None = None,
    drop_buf: torch.Tensor | None = None,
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
        and r_dim in (64, 128)
        and k_dim >= 4096
        and k_dim % 128 == 0
        and x.data_ptr() % 16 == 0
        and a_mat.data_ptr() % 16 == 0
        and x.stride(0) % 8 == 0
        and a_mat.stride(0) % 8 == 0
        and (out is None or (out.stride(1) == 1 and out.dtype == x.dtype))
    ):
        if r_dim == 128:
            return _launch_tma_drop_mm_fwd(
                x, a_mat, drop_p, seed, base_row, block_m=64, block_n=128, split_k=1, warp_spec=True, out=out
            )
        if k_dim >= 8192:
            if _force_triton or rows >= 4096:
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
        elif k_dim >= 4096:
            if rows >= 16384:
                return _launch_tma_drop_mm_fwd(
                    x, a_mat, drop_p, seed, base_row, block_m=128, split_k=1, warp_spec=True, out=out
                )
            if rows >= 8192:
                return _launch_tma_drop_mm_fwd(
                    x, a_mat, drop_p, seed, base_row, block_m=64, split_k=1, warp_spec=True, out=out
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
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(seed, x.device)
        grid = (triton.cdiv(rows, 64), split_k)
        _drop_mm_fwd_splitk_kernel[grid](
            x,
            a_mat,
            out_f32,
            seed_ptr,
            rows,
            r_dim,
            k_dim,
            x.stride(0),
            a_mat.stride(0),
            out_f32.stride(0),
            int(base_row),
            drop_threshold_u16(drop_p),
            float(1.0 / (1.0 - drop_p)),
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            EVEN_WIDTH=(k_dim % 2 == 0),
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
            else stateless_dropout(x, drop_p, seed, base_row=base_row, out=drop_buf)
        )
    else:
        x_d = x
    if not x_d.is_cuda and x_d.dtype == torch.bfloat16:
        res = torch.mm(x_d.float(), a_mat.float().t()).to(x_d.dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res
    return torch.mm(x_d, a_mat.t(), out=out) if out is not None else torch.mm(x_d, a_mat.t())


@triton.jit(do_not_specialize=["m_dim", "base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _fused_add_dropout_mm_kernel(
    dst_ptr,
    dh_ptr,
    a_ptr,
    seed_ptr,
    m_dim,
    n_dim: tl.constexpr,
    k_dim: tl.constexpr,
    stride_dm,
    stride_dhm,
    stride_ak,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass ``dst += stateless_dropout(dh @ a, p, seed)`` with zero temporary ``[M, N]`` allocation."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col0 = pid_n * BLOCK_N
    rn = col0 + tl.arange(0, BLOCK_N)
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
    rm_u32 = (base_row + rm).to(tl.uint32)
    seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
    keep = fmix32_pair_keep_2d(
        rm_u32, col0, n_dim, seed_u32, thresh_u16.to(tl.uint32), BLOCK_N, EVEN_WIDTH
    )
    out = dst_val + tl.where(keep, acc * drop_scale, 0.0)
    tl.store(dst_ptrs, out.to(dst_ptr.dtype.element_ty), mask=mask_mn)


@triton.jit(do_not_specialize=["m_dim", "base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _tma_add_dropout_mm_kernel(
    dst_ptr,
    dh_ptr,
    a_ptr,
    seed_ptr,
    m_dim,
    n_dim: tl.constexpr,
    k_dim: tl.constexpr,
    stride_dm,
    stride_dhm,
    stride_ak,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PERSIST_SMS: tl.constexpr,
    LOOP_STAGES: tl.constexpr,
    WARP_SPEC: tl.constexpr = True,
):
    """Persistent Hopper/Blackwell TMA ``dst += stateless_dropout(dh @ a, p, seed)`` for single-dot ``K``."""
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
    seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
    thr_u32 = thresh_u16.to(tl.uint32)
    for tid in tl.range(start_pid, total, PERSIST_SMS, num_stages=LOOP_STAGES, warp_specialize=WARP_SPEC):
        pid_m = tid // num_n
        pid_n = tid % num_n
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BLOCK_N
        dh = desc_dh.load([off_m, 0])
        a = desc_a.load([0, off_n])
        acc = tl.dot(dh, a)
        cur = desc_dst.load([off_m, off_n]).to(tl.float32)
        rm = (base_row + off_m).to(tl.uint32) + tl.arange(0, BLOCK_M).to(tl.uint32)
        keep = fmix32_pair_keep_2d(rm, off_n, n_dim, seed_u32, thr_u32, BLOCK_N, True)
        out = cur + tl.where(keep, acc * drop_scale, 0.0)
        desc_dst.store([off_m, off_n], out.to(dst_ptr.dtype.element_ty))


def fused_add_dropout_mm_(
    dst: torch.Tensor,
    dh: torch.Tensor,
    a_mat: torch.Tensor,
    drop_p: float,
    seed: int | torch.Tensor,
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
    is_bw = dst.is_cuda and _is_blackwell(dst.device)
    is_hopper = dst.is_cuda and not is_bw and torch.cuda.get_device_capability(dst.device)[0] >= 9
    if (
        dst.is_cuda
        and (is_bw or is_hopper)
        and _tma_available()
        and dst.dtype in (torch.bfloat16, torch.float16)
        and dst.dtype == dh.dtype == a_mat.dtype
        and dst.stride(1) == 1
        and dh.stride(1) == 1
        and a_mat.stride(1) == 1
        and k_dim in (64, 128)
        and n_dim >= 256
        and n_dim % 8 == 0
        and rows >= 2048
        and dst.data_ptr() % 16 == 0
        and dh.data_ptr() % 16 == 0
        and a_mat.data_ptr() % 16 == 0
        and dst.stride(0) % 8 == 0
        and dh.stride(0) % 8 == 0
        and a_mat.stride(0) % 8 == 0
    ):
        _ensure_tma_allocator()
        if is_bw:
            if k_dim == 128:
                bm, bn = 128, 128
            elif n_dim >= 8192 or rows < 4096:
                bm, bn = 64, 256
            else:
                bm, bn = 128, 128
        else:
            bm, bn = (64, 128) if k_dim == 128 else (128, 128)
        num_sms = _device_num_sms(dst.device)
        n_tiles = triton.cdiv(rows, bm) * triton.cdiv(n_dim, bn)
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(seed, dst.device)
        _tma_add_dropout_mm_kernel[(min(n_tiles, num_sms),)](
            dst,
            dh,
            a_mat,
            seed_ptr,
            rows,
            n_dim,
            k_dim,
            dst.stride(0),
            dh.stride(0),
            a_mat.stride(0),
            int(base_row),
            drop_threshold_u16(drop_p),
            float(1.0 / (1.0 - drop_p)),
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=k_dim,
            PERSIST_SMS=num_sms,
            LOOP_STAGES=3,
            WARP_SPEC=is_bw,
            num_warps=8,
            num_stages=1,
        )
        return dst
    if (
        dst.is_cuda
        and (not is_bw or rows < 2048)
        and dst.dtype in (torch.bfloat16, torch.float16)
        and dst.dtype == dh.dtype == a_mat.dtype
        and dst.stride(1) == 1
        and dh.stride(1) == 1
        and a_mat.stride(1) == 1
        and rows >= 16
        and k_dim >= 16
    ):
        block_k = min(64, triton.next_power_of_2(k_dim))
        bm = 64 if (is_hopper or is_bw) else 32
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(seed, dst.device)
        grid = (triton.cdiv(rows, bm), triton.cdiv(n_dim, 128))
        _fused_add_dropout_mm_kernel[grid](
            dst,
            dh,
            a_mat,
            seed_ptr,
            rows,
            n_dim,
            k_dim,
            dst.stride(0),
            dh.stride(0),
            a_mat.stride(0),
            int(base_row),
            drop_threshold_u16(drop_p),
            float(1.0 / (1.0 - drop_p)),
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            EVEN_WIDTH=(n_dim % 2 == 0),
            BLOCK_M=bm,
            BLOCK_N=128,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=(3 if (is_hopper or is_bw) else 2),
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




def b128_int8_packed_row_bytes(inter: int) -> int:
    """Exact byte width of one row in a Block-128 symmetric INT8 packed ``[gate | up]`` tile."""
    if inter <= 0 or inter % _B128_GROUP != 0:
        raise ValueError(f"inter ({inter}) must be a positive multiple of {_B128_GROUP}")
    n_groups = inter // _B128_GROUP
    return 2 * inter + 2 * n_groups * 4


def b128_int8_packed_tile_bytes(rows: int, inter: int) -> int:
    """Exact byte length of a ``uint8`` Block-128 symmetric INT8 packed ``[gate | up]`` tile (33/64 of BF16)."""
    return rows * b128_int8_packed_row_bytes(inter)


@triton.jit
def _glu_fwd_and_quant_b128_kernel(
    gate_up_ptr,
    sw_out_ptr,
    q_out_ptr,
    s_out_ptr,
    row_amax_ptr,
    stride_gu,
    stride_sw,
    stride_q,
    stride_s,
    inter_dim,
    n_groups,
    GROUPS_PER_CTA: tl.constexpr,
    EMIT_ROW_AMAX: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    gblk = tl.program_id(1).to(tl.int64)
    grp_offs = gblk * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
    g_mask = grp_offs < n_groups
    c_in = tl.arange(0, 128)
    cols = grp_offs[:, None] * 128 + c_in[None, :]
    mask = g_mask[:, None] & (cols < inter_dim)

    g = tl.load(gate_up_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gate_up_ptr + row * stride_gu + inter_dim + cols, mask=mask, other=0.0).to(tl.float32)

    sw = (g * tl.sigmoid(g) * u).to(sw_out_ptr.dtype.element_ty)
    tl.store(sw_out_ptr + row * stride_sw + cols, sw, mask=mask)
    if EMIT_ROW_AMAX:
        bmax = tl.max(tl.where(mask, tl.abs(sw.to(tl.float32)), 0.0))
        bmax_i32 = bmax.to(tl.int32, bitcast=True)
        if bmax_i32 > tl.load(row_amax_ptr + row, cache_modifier=".cg"):
            tl.atomic_max(row_amax_ptr + row, bmax_i32)

    sg = tl.maximum(tl.max(tl.abs(g), axis=1) * (1.0 / 127.0), 1e-12)
    su = tl.maximum(tl.max(tl.abs(u), axis=1) * (1.0 / 127.0), 1e-12)
    qg = libdevice.rint(tl.clamp(g * (1.0 / sg[:, None]), -127.0, 127.0)).to(tl.int8)
    qu = libdevice.rint(tl.clamp(u * (1.0 / su[:, None]), -127.0, 127.0)).to(tl.int8)

    tl.store(q_out_ptr + row * stride_q + cols, qg, mask=mask)
    tl.store(q_out_ptr + row * stride_q + inter_dim + cols, qu, mask=mask)
    tl.store(s_out_ptr + row * stride_s + grp_offs, sg, mask=g_mask)
    tl.store(s_out_ptr + row * stride_s + n_groups + grp_offs, su, mask=g_mask)


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _b128_swiglu_bwd_with_out_kernel(
    q_ptr,
    s_ptr,
    dy_ptr,
    dgate_up_ptr,
    row_amax_ptr,
    seed_ptr,
    stride_q,
    stride_s,
    stride_dy,
    stride_dgu,
    inter_dim,
    n_groups,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_SWIGLU_INPLACE: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    GROUPS_PER_CTA: tl.constexpr,
    EMIT_ROW_AMAX: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    gblk = tl.program_id(1).to(tl.int64)
    grp_offs = gblk * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
    g_mask = grp_offs < n_groups
    c_in = tl.arange(0, 128)
    cols = grp_offs[:, None] * 128 + c_in[None, :]
    mask = g_mask[:, None] & (cols < inter_dim)

    sg = tl.load(s_ptr + row * stride_s + grp_offs, mask=g_mask, other=0.0)
    su = tl.load(s_ptr + row * stride_s + n_groups + grp_offs, mask=g_mask, other=0.0)
    g = tl.load(q_ptr + row * stride_q + cols, mask=mask, other=0).to(tl.float32) * sg[:, None]
    u = tl.load(q_ptr + row * stride_q + inter_dim + cols, mask=mask, other=0).to(tl.float32) * su[:, None]
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)

    sig = tl.sigmoid(g)
    silu_g = g * sig
    du_dt = (dy * silu_g).to(dgate_up_ptr.dtype.element_ty)
    dg_dt = (dy * u * sig * (1.0 + g * (1.0 - sig))).to(dgate_up_ptr.dtype.element_ty)
    tl.store(dgate_up_ptr + row * stride_dgu + cols, dg_dt, mask=mask)
    tl.store(dgate_up_ptr + row * stride_dgu + inter_dim + cols, du_dt, mask=mask)
    if EMIT_ROW_AMAX:
        bmax = tl.maximum(
            tl.max(tl.where(mask, tl.abs(dg_dt.to(tl.float32)), 0.0)),
            tl.max(tl.where(mask, tl.abs(du_dt.to(tl.float32)), 0.0)),
        )
        bmax_i32 = bmax.to(tl.int32, bitcast=True)
        if bmax_i32 > tl.load(row_amax_ptr + row, cache_modifier=".cg"):
            tl.atomic_max(row_amax_ptr + row, bmax_i32)

    if WRITE_SWIGLU_INPLACE:
        sw = (silu_g * u).to(dy_ptr.dtype.element_ty)
        if HAS_DROPOUT:
            seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
            pidx = ((base_row + row) * (inter_dim // 2) + grp_offs[:, None] * 64 + tl.arange(0, 64)[None, :]).to(
                tl.uint32
            )
            h = fmix32(pidx ^ seed_u32)
            t16 = thresh_u16.to(tl.uint32)
            keep = tl.interleave((h & 0xFFFF) >= t16, (h >> 16) >= t16)
            sw = tl.where(keep, sw.to(tl.float32) * drop_scale, 0.0).to(dy_ptr.dtype.element_ty)
        tl.store(dy_ptr + row * stride_dy + cols, sw, mask=mask)


@triton.jit(do_not_specialize=["rows", "base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _b128_swiglu_bwd_nvfp4_kernel(
    q_ptr,
    s_ptr,
    dy_ptr,
    dgate_up_ptr,
    out_q_ptr,
    out_sf_ptr,
    ring_ptr,
    out_s_glob_ptr,
    step_ptr,
    seed_ptr,
    rows,
    stride_q,
    stride_s,
    stride_dy,
    stride_dgu,
    inter_dim,
    n_groups,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_SWIGLU_INPLACE: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    GROUPS_PER_CTA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEADROOM: tl.constexpr,
    K_SF_PAD: tl.constexpr,
):
    """Dequantize Block-128 INT8 ``gate_up`` tiles, compute SwiGLU backward, and emit Blackwell ``SWIZZLE_32_4_4``
    NVFP4 ``d_gate_up`` from registers in one pass (capped at ``maxnreg=64`` for 50% SM100 occupancy)."""
    gblk = tl.program_id(0).to(tl.int64)
    row_blk = tl.program_id(1).to(tl.int64)
    grp_offs = gblk * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
    g_mask = grp_offs < n_groups
    c_in = tl.arange(0, 128)
    cols = grp_offs[:, None] * 128 + c_in[None, :]
    mask = g_mask[:, None] & (cols < inter_dim)
    col0 = gblk * (GROUPS_PER_CTA * 128)
    BLOCK_N: tl.constexpr = GROUPS_PER_CTA * 128
    total_k = 2 * inter_dim

    step = tl.load(step_ptr) & 0x7FFFFFFF
    read_idx = step % 3
    write_idx = (step + 1) % 3
    clear_idx = (step + 2) % 3
    prev_i32 = tl.load(ring_ptr + read_idx)
    prev_amax = prev_i32.to(tl.float32, bitcast=True)
    is_valid = (prev_amax > 1e-9) & (prev_amax < 1e30)
    fb_i32 = tl.load(ring_ptr + 3, mask=~is_valid, other=0)
    fb_amax = fb_i32.to(tl.float32, bitcast=True)
    safe_amax = tl.where(is_valid, prev_amax, tl.where((fb_amax > 1e-9) & (fb_amax < 1e30), fb_amax, 1.0))
    s_glob = tl.maximum(safe_amax * HEADROOM * (1.0 / (6.0 * 448.0)), 1e-12)
    inv_s_glob = 1.0 / s_glob
    if gblk == 0 and row_blk == 0:
        tl.store(out_s_glob_ptr, s_glob)
        tl.store(ring_ptr + clear_idx, prev_i32 & 0)
        tl.store(ring_ptr + 3, prev_i32, mask=is_valid)

    seed_u32 = (
        resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        if (WRITE_SWIGLU_INPLACE and HAS_DROPOUT)
        else tl.full((), 0, tl.uint32)
    )
    cta_max = tl.full((), 0.0, dtype=tl.float32)
    out_dt = dgate_up_ptr.dtype.element_ty
    for r_i in tl.static_range(0, BLOCK_M):
        row = row_blk * BLOCK_M + r_i
        if row < rows:
            sg = tl.load(s_ptr + row * stride_s + grp_offs, mask=g_mask, other=0.0)
            su = tl.load(s_ptr + row * stride_s + n_groups + grp_offs, mask=g_mask, other=0.0)
            g = tl.load(q_ptr + row * stride_q + cols, mask=mask, other=0).to(tl.float32) * sg[:, None]
            u = tl.load(q_ptr + row * stride_q + inter_dim + cols, mask=mask, other=0).to(tl.float32) * su[:, None]
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)

            sig = tl.sigmoid(g)
            silu_g = g * sig
            du_dt = (dy * silu_g).to(out_dt)
            dg_dt = (dy * u * sig * (1.0 + g * (1.0 - sig))).to(out_dt)
            tl.store(dgate_up_ptr + row * stride_dgu + cols, dg_dt, mask=mask)
            tl.store(dgate_up_ptr + row * stride_dgu + inter_dim + cols, du_dt, mask=mask)

            dg_1d = tl.reshape(tl.where(mask, dg_dt.to(tl.float32), 0.0), (BLOCK_N,))
            du_1d = tl.reshape(tl.where(mask, du_dt.to(tl.float32), 0.0), (BLOCK_N,))
            mg = nvfp4_emit_1d_block_vec4(
                dg_1d, row, col0, inter_dim, total_k, out_q_ptr, out_sf_ptr, s_glob, inv_s_glob, K_SF_PAD, BLOCK_N
            )
            mu = nvfp4_emit_1d_block_vec4(
                du_1d,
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

            if WRITE_SWIGLU_INPLACE:
                sw = (silu_g * u).to(dy_ptr.dtype.element_ty)
                if HAS_DROPOUT:
                    pidx = ((base_row + row) * (inter_dim // 2) + grp_offs[:, None] * 64 + tl.arange(0, 64)[None, :]).to(
                        tl.uint32
                    )
                    h = fmix32(pidx ^ seed_u32)
                    t16 = thresh_u16.to(tl.uint32)
                    keep = tl.interleave((h & 0xFFFF) >= t16, (h >> 16) >= t16)
                    sw = tl.where(keep, sw.to(tl.float32) * drop_scale, 0.0).to(dy_ptr.dtype.element_ty)
                tl.store(dy_ptr + row * stride_dy + cols, sw, mask=mask)

    cta_max_safe = tl.where((cta_max == cta_max) & (cta_max < 1e30), cta_max, 0.0)
    cta_max_i32 = cta_max_safe.to(tl.int32, bitcast=True)
    if cta_max_i32 > tl.load(ring_ptr + write_idx, cache_modifier=".cg"):
        tl.atomic_max(ring_ptr + write_idx, cta_max_i32)


def _b128_row_views(
    packed: torch.Tensor, rows: int, inter: int, *, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(q_int8 [rows, 2*inter], s_f32 [rows, 2*n_groups])`` views into a 2D row-packed ``uint8`` tile."""
    row_bytes = b128_int8_packed_row_bytes(inter)
    if packed.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 packed tile, got dtype={packed.dtype}")
    if device is not None and (
        packed.device.type != device.type or (device.index is not None and packed.device.index != device.index)
    ):
        raise ValueError(f"Expected packed tile on {device}, got {packed.device}")
    if packed.ndim != 2 or packed.shape != (rows, row_bytes) or not packed.is_contiguous():
        raise ValueError(
            f"Expected contiguous 2D uint8 row-packed tile of shape ({rows}, {row_bytes}), got {tuple(packed.shape)}"
        )
    q_cols = 2 * inter
    q_view = packed.view(torch.int8)[:, :q_cols]
    s_view = packed.view(torch.float32)[:, q_cols // 4 :]
    return q_view, s_view


@triton.jit(do_not_specialize=["m_dim", "s_g", "s_u"])
def _fused_lora_b_swiglu_quant_b128_kernel(
    gu_ptr,
    sw_ptr,
    q_out_ptr,
    s_out_ptr,
    hg_ptr,
    bg_ptr,
    hu_ptr,
    bu_ptr,
    m_dim,
    inter_dim: tl.constexpr,
    n_groups: tl.constexpr,
    rank_dim: tl.constexpr,
    stride_gum,
    stride_swm,
    stride_qm,
    stride_sm,
    stride_hgm,
    stride_hum,
    stride_bgn,
    stride_bun,
    s_g,
    s_u,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass Hopper 3-in-1 ``LoRA-B_gu + SwiGLU + B128 INT8`` with zero BF16 ``gate_up`` writeback."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * 128 + tl.arange(0, 128)
    mask_m = rm < m_dim
    mask_n = rn < inter_dim
    mask_mn = mask_m[:, None] & mask_n[None, :]
    out_dt = gu_ptr.dtype.element_ty

    acc_g = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    for k0 in range(0, rank_dim, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mk = rk < rank_dim
        hg = tl.load(hg_ptr + rm[:, None] * stride_hgm + rk[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        bg = tl.load(bg_ptr + rn[:, None] * stride_bgn + rk[None, :], mask=mask_n[:, None] & mk[None, :], other=0.0)
        acc_g = tl.dot(hg, tl.trans(bg), acc_g)
        hu = tl.load(hu_ptr + rm[:, None] * stride_hum + rk[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        bu = tl.load(bu_ptr + rn[:, None] * stride_bun + rk[None, :], mask=mask_n[:, None] & mk[None, :], other=0.0)
        acc_u = tl.dot(hu, tl.trans(bu), acc_u)

    g_ptrs = gu_ptr + rm[:, None] * stride_gum + rn[None, :]
    u_ptrs = g_ptrs + inter_dim
    g_bf = (tl.load(g_ptrs, mask=mask_mn, other=0.0).to(tl.float32) + acc_g * s_g).to(out_dt)
    u_bf = (tl.load(u_ptrs, mask=mask_mn, other=0.0).to(tl.float32) + acc_u * s_u).to(out_dt)
    gf = tl.where(mask_mn, g_bf.to(tl.float32), 0.0)
    uf = tl.where(mask_mn, u_bf.to(tl.float32), 0.0)
    sw_bf = ((gf * tl.sigmoid(gf)) * uf).to(out_dt)
    tl.store(sw_ptr + rm[:, None] * stride_swm + rn[None, :], sw_bf, mask=mask_mn)

    sg = tl.maximum(tl.max(tl.abs(gf), axis=1) * (1.0 / 127.0), 1e-12)
    su = tl.maximum(tl.max(tl.abs(uf), axis=1) * (1.0 / 127.0), 1e-12)
    qg = libdevice.rint(tl.clamp(gf * (1.0 / sg[:, None]), -127.0, 127.0)).to(tl.int8)
    qu = libdevice.rint(tl.clamp(uf * (1.0 / su[:, None]), -127.0, 127.0)).to(tl.int8)
    tl.store(q_out_ptr + rm[:, None] * stride_qm + rn[None, :], qg, mask=mask_mn)
    tl.store(q_out_ptr + rm[:, None] * stride_qm + inter_dim + rn[None, :], qu, mask=mask_mn)
    tl.store(s_out_ptr + rm * stride_sm + pid_n, sg, mask=mask_m)
    tl.store(s_out_ptr + rm * stride_sm + n_groups + pid_n, su, mask=mask_m)


def fused_lora_b_swiglu_quant_b128(
    gate_up: torch.Tensor,
    h_g: torch.Tensor,
    b_g: torch.Tensor,
    s_g: float,
    h_u: torch.Tensor,
    b_u: torch.Tensor,
    s_u: float,
    *,
    sw_out: torch.Tensor | None = None,
    packed_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``SwiGLU(gate_up + LoRA-B)`` and row-packed Block-128 INT8 tile in one pass (no ``gate_up`` writeback).

    Caps Hopper ``num_warps=8`` register usage at ``maxnreg=128`` (2 CTAs/SM) to avoid the 130-reg occupancy cliff."""
    rows, two_i = gate_up.shape
    inter = two_i // 2
    r_g = h_g.shape[1]
    r_u = h_u.shape[1]
    row_bytes = b128_int8_packed_row_bytes(inter)
    n_groups = inter // _B128_GROUP
    sw = torch.empty((rows, inter), device=gate_up.device, dtype=gate_up.dtype) if sw_out is None else sw_out
    packed = (
        torch.empty((rows, row_bytes), device=gate_up.device, dtype=torch.uint8)
        if packed_out is None
        else packed_out
    )
    q_view, s_view = _b128_row_views(packed, rows, inter, device=gate_up.device)
    if rows == 0:
        return sw, packed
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
        block_k = min(64, triton.next_power_of_2(r_g))
        grid = (triton.cdiv(rows, 64), n_groups)
        _fused_lora_b_swiglu_quant_b128_kernel[grid](
            gate_up,
            sw,
            q_view,
            s_view,
            h_g,
            b_g,
            h_u,
            b_u,
            rows,
            inter,
            n_groups,
            r_g,
            gate_up.stride(0),
            sw.stride(0),
            q_view.stride(0),
            s_view.stride(0),
            h_g.stride(0),
            h_u.stride(0),
            b_g.stride(0),
            b_u.stride(0),
            float(s_g),
            float(s_u),
            BLOCK_M=64,
            BLOCK_K=block_k,
            num_warps=8,
            num_stages=3,
            maxnreg=128,
        )
        return sw, packed
    gu_eff = gate_up.clone()
    if gu_eff.is_cuda:
        gu_eff[:, :inter].addmm_(h_g, b_g.t(), alpha=s_g)
        gu_eff[:, inter:].addmm_(h_u, b_u.t(), alpha=s_u)
    else:
        gu_eff[:, :inter] = (gu_eff[:, :inter].float() + (h_g.float() @ b_g.float().t()) * s_g).to(gu_eff.dtype)
        gu_eff[:, inter:] = (gu_eff[:, inter:].float() + (h_u.float() @ b_u.float().t()) * s_u).to(gu_eff.dtype)
    return fused_glu_fwd_and_quant_b128(gu_eff, sw_out=sw, packed_out=packed)


def fused_glu_fwd_and_quant_b128(
    gate_up: torch.Tensor,
    *,
    sw_out: torch.Tensor | None = None,
    packed_out: torch.Tensor | None = None,
    row_amax_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact SwiGLU forward ``[T, I]`` and row-packed Block-128 symmetric INT8 ``uint8`` tile in one pass.

    When ``row_amax_out`` (``int32[T]``) is provided, populates per-row ``absmax(sw_out)`` bit-cast to ``int32``."""
    rows, two_i = gate_up.shape
    inter = two_i // 2
    row_bytes = b128_int8_packed_row_bytes(inter)
    n_groups = inter // _B128_GROUP
    sw = torch.empty((rows, inter), device=gate_up.device, dtype=gate_up.dtype) if sw_out is None else sw_out
    packed = (
        torch.empty((rows, row_bytes), device=gate_up.device, dtype=torch.uint8)
        if packed_out is None
        else packed_out
    )
    q_view, s_view = _b128_row_views(packed, rows, inter, device=gate_up.device)
    if rows == 0:
        if row_amax_out is not None:
            row_amax_out.zero_()
        return sw, packed
    if gate_up.is_cuda:
        emit_amax = row_amax_out is not None
        if emit_amax:
            row_amax_out.zero_()
        amax_arg = row_amax_out if emit_amax else s_view
        grid = (rows, triton.cdiv(n_groups, _B128_GROUPS_PER_CTA))
        _glu_fwd_and_quant_b128_kernel[grid](
            gate_up,
            sw,
            q_view,
            s_view,
            amax_arg,
            gate_up.stride(0),
            sw.stride(0),
            q_view.stride(0),
            s_view.stride(0),
            inter,
            n_groups,
            GROUPS_PER_CTA=_B128_GROUPS_PER_CTA,
            EMIT_ROW_AMAX=emit_amax,
            num_warps=4,
        )
        return sw, packed
    g = gate_up[:, :inter].float()
    u = gate_up[:, inter:].float()
    sw.copy_((g * torch.sigmoid(g) * u).to(gate_up.dtype))
    if row_amax_out is not None:
        row_amax_out.copy_(sw.abs().amax(dim=-1).float().view(torch.int32))
    g_grp = g.view(rows, n_groups, _B128_GROUP)
    u_grp = u.view(rows, n_groups, _B128_GROUP)
    sg = torch.clamp(g_grp.abs().amax(dim=-1) * (1.0 / 127.0), min=1e-12)
    su = torch.clamp(u_grp.abs().amax(dim=-1) * (1.0 / 127.0), min=1e-12)
    qg = torch.round(torch.clamp(g_grp / sg.unsqueeze(-1), -127.0, 127.0)).to(torch.int8)
    qu = torch.round(torch.clamp(u_grp / su.unsqueeze(-1), -127.0, 127.0)).to(torch.int8)
    q_view[:, :inter].copy_(qg.view(rows, inter))
    q_view[:, inter:].copy_(qu.view(rows, inter))
    s_view[:, :n_groups].copy_(sg)
    s_view[:, n_groups:].copy_(su)
    return sw, packed


def fused_b128_swiglu_packed_bwd_with_out(
    packed: torch.Tensor,
    d_swiglu: torch.Tensor,
    *,
    write_swiglu_inplace: bool = True,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    row_amax_out: torch.Tensor | None = None,
    nvfp4_plan: Nvfp4DelayedPrequantPlan | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``d_gate_up [T, 2*I]`` directly from a read-only Block-128 INT8 packed ``uint8`` tile and optionally
    overwrite ``d_swiglu`` in place with recomputed ``silu(gate) * up`` (optionally ``fmix32``-dropped).
    When ``row_amax_out`` (``int32[T]``) is provided, populates per-row ``absmax(d_gate_up)`` bit-cast to ``int32``.
    When ``nvfp4_plan`` is provided on Blackwell CUDA, emits ``SWIZZLE_32_4_4`` NVFP4 ``d_gate_up`` from registers."""
    rows, inter = d_swiglu.shape
    expected = b128_int8_packed_tile_bytes(rows, inter)
    if packed.dtype != torch.uint8 or packed.numel() != expected:
        raise ValueError(
            f"Expected uint8 packed tile of {expected} bytes, got {packed.dtype} with {packed.numel()} bytes"
        )
    if nvfp4_plan is not None and row_amax_out is not None:
        raise ValueError("nvfp4_plan and row_amax_out are mutually exclusive")
    n_groups = inter // _B128_GROUP
    q_view, s_view = _b128_row_views(packed, rows, inter, device=d_swiglu.device)
    if out is not None:
        if (
            out.shape != (rows, 2 * inter)
            or out.dtype != d_swiglu.dtype
            or out.device != d_swiglu.device
            or out.stride(1) != 1
        ):
            raise ValueError(
                f"out must be a row-major {(rows, 2 * inter)} {d_swiglu.dtype} tensor on {d_swiglu.device}, "
                f"got shape={tuple(out.shape)} dtype={out.dtype} device={out.device} stride={out.stride()}"
            )
        d_gate_up = out
    else:
        d_gate_up = torch.empty((rows, 2 * inter), device=d_swiglu.device, dtype=d_swiglu.dtype)
    if rows == 0:
        if row_amax_out is not None:
            row_amax_out.zero_()
        return d_gate_up
    if nvfp4_plan is not None and not (
        d_swiglu.is_cuda
        and rows >= 16
        and rows % 16 == 0
        and inter >= _B128_GROUP
        and inter % _B128_GROUP == 0
        and d_swiglu.dtype in (torch.bfloat16, torch.float16)
    ):
        raise ValueError(
            "nvfp4_plan requires CUDA bf16/fp16 with 16-aligned rows >= 16 and 128-aligned inter >= 128"
        )
    has_drop = write_swiglu_inplace and drop_p > 0.0
    if d_swiglu.is_cuda:
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, d_swiglu.device)
        if nvfp4_plan is not None:
            block_m = 2
            grid = (triton.cdiv(n_groups, _B128_GROUPS_PER_CTA), triton.cdiv(rows, block_m))
            _b128_swiglu_bwd_nvfp4_kernel[grid](
                q_view,
                s_view,
                d_swiglu,
                d_gate_up,
                nvfp4_plan.out_q,
                nvfp4_plan.out_sf,
                nvfp4_plan.ring,
                nvfp4_plan.s_glob_buf,
                nvfp4_plan.step_ptr,
                seed_ptr,
                rows,
                q_view.stride(0),
                s_view.stride(0),
                d_swiglu.stride(0),
                d_gate_up.stride(0),
                inter,
                n_groups,
                int(base_row),
                drop_threshold_u16(drop_p),
                float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
                seed_i,
                HAS_SEED_PTR=has_seed_ptr,
                WRITE_SWIGLU_INPLACE=write_swiglu_inplace,
                HAS_DROPOUT=has_drop,
                GROUPS_PER_CTA=_B128_GROUPS_PER_CTA,
                BLOCK_M=block_m,
                HEADROOM=nvfp4_plan.headroom,
                K_SF_PAD=nvfp4_plan.k_sf_pad,
                num_warps=4,
                maxnreg=64,
            )
            return d_gate_up
        emit_amax = row_amax_out is not None
        if emit_amax:
            row_amax_out.zero_()
        amax_arg = row_amax_out if emit_amax else s_view
        grid = (rows, triton.cdiv(n_groups, _B128_GROUPS_PER_CTA))
        _b128_swiglu_bwd_with_out_kernel[grid](
            q_view,
            s_view,
            d_swiglu,
            d_gate_up,
            amax_arg,
            seed_ptr,
            q_view.stride(0),
            s_view.stride(0),
            d_swiglu.stride(0),
            d_gate_up.stride(0),
            inter,
            n_groups,
            int(base_row),
            drop_threshold_u16(drop_p),
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            WRITE_SWIGLU_INPLACE=write_swiglu_inplace,
            HAS_DROPOUT=has_drop,
            GROUPS_PER_CTA=_B128_GROUPS_PER_CTA,
            EMIT_ROW_AMAX=emit_amax,
            num_warps=4,
        )
        return d_gate_up
    g = (q_view[:, :inter].unflatten(1, (n_groups, _B128_GROUP)).float() * s_view[:, :n_groups].unsqueeze(-1)).view(
        rows, inter
    )
    u = (q_view[:, inter:].unflatten(1, (n_groups, _B128_GROUP)).float() * s_view[:, n_groups:].unsqueeze(-1)).view(
        rows, inter
    )
    dy = d_swiglu.float()
    sig = torch.sigmoid(g)
    silu_g = g * sig
    sw = (silu_g * u).to(d_swiglu.dtype) if write_swiglu_inplace else None
    d_gate_up[:, :inter] = (dy * u * sig * (1.0 + g * (1.0 - sig))).to(d_swiglu.dtype)
    d_gate_up[:, inter:] = (dy * silu_g).to(d_swiglu.dtype)
    if row_amax_out is not None:
        row_amax_out.copy_(d_gate_up.abs().amax(dim=-1).float().view(torch.int32))
    if sw is not None:
        d_swiglu.copy_(sw)
        if has_drop:
            stateless_dropout_(d_swiglu, drop_p, drop_seed, base_row=base_row)
    return d_gate_up


def b32_int4_packed_row_bytes(inter: int) -> int:
    """Exact byte width of one row in a Block-32 symmetric INT4 ([-7..+7], fp16 scale) packed ``[gate | up]`` tile."""
    if inter <= 0 or inter % _B128_GROUP != 0:
        raise ValueError(f"inter ({inter}) must be a positive multiple of {_B128_GROUP}")
    n_groups_32 = inter // _B32_INT4_GROUP
    return inter + 2 * n_groups_32 * 2


def b32_int4_packed_tile_bytes(rows: int, inter: int) -> int:
    """Exact byte length of a ``uint8`` Block-32 symmetric INT4 packed ``[gate | up]`` tile (9/32 of BF16)."""
    return rows * b32_int4_packed_row_bytes(inter)


def _b32_int4_row_views(
    packed: torch.Tensor, rows: int, inter: int, *, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(q_u8 [rows, inter], s_f16 [rows, 2 * (inter // 32)])`` views into a 2D row-packed ``uint8`` tile."""
    row_bytes = b32_int4_packed_row_bytes(inter)
    if packed.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 packed tile, got dtype={packed.dtype}")
    if device is not None and (
        packed.device.type != device.type or (device.index is not None and packed.device.index != device.index)
    ):
        raise ValueError(f"Expected packed tile on {device}, got {packed.device}")
    if packed.ndim != 2 or packed.shape != (rows, row_bytes) or not packed.is_contiguous():
        raise ValueError(
            f"Expected contiguous 2D uint8 row-packed tile of shape ({rows}, {row_bytes}), got {tuple(packed.shape)}"
        )
    q_view = packed[:, :inter]
    s_view = packed.view(torch.float16)[:, inter // 2 :]
    return q_view, s_view


@triton.jit
def _glu_fwd_and_quant_b32_int4_kernel(
    gate_up_ptr,
    sw_out_ptr,
    q_out_ptr,
    s_out_ptr,
    row_amax_ptr,
    rows,
    stride_gu,
    stride_sw,
    stride_q,
    stride_s,
    inter_dim,
    n_groups_32,
    ROWS: tl.constexpr,
    EMIT_ROW_AMAX: tl.constexpr = False,
):
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = r < rows
    r64 = r.to(tl.int64)
    grp = tl.program_id(1)
    c = grp * 128 + tl.arange(0, 128)
    mask = rmask[:, None] & (c < inter_dim)[None, :]
    out_dt = sw_out_ptr.dtype.element_ty

    gv = tl.load(gate_up_ptr + r64[:, None] * stride_gu + c[None, :], mask=mask, other=0.0).to(tl.float32)
    uv = tl.load(gate_up_ptr + r64[:, None] * stride_gu + inter_dim + c[None, :], mask=mask, other=0.0).to(tl.float32)

    sw = (gv * tl.sigmoid(gv) * uv).to(out_dt)
    tl.store(sw_out_ptr + r64[:, None] * stride_sw + c[None, :], sw, mask=mask)
    if EMIT_ROW_AMAX:
        bmax = tl.max(tl.where(mask, tl.abs(sw.to(tl.float32)), 0.0), axis=1)
        bmax_i32 = bmax.to(tl.int32, bitcast=True)
        cur_i32 = tl.load(row_amax_ptr + r64, mask=rmask, other=0, cache_modifier=".cg")
        tl.atomic_max(row_amax_ptr + r64, bmax_i32, mask=rmask & (bmax_i32 > cur_i32))

    gv_32 = tl.reshape(gv, (ROWS, 4, 32))
    sg_h = tl.maximum(tl.max(tl.abs(gv_32), axis=2) * (1.0 / 7.0), 1e-6).to(tl.float16)
    qg_i = (libdevice.rint(tl.clamp(gv_32 * (1.0 / sg_h.to(tl.float32))[:, :, None], -7.0, 7.0)).to(tl.int32) + 8).to(
        tl.uint8
    )
    qg_lo, qg_hi = tl.split(tl.reshape(qg_i, (ROWS, 64, 2)))
    qg_pk = qg_lo | (qg_hi << 4)

    uv_32 = tl.reshape(uv, (ROWS, 4, 32))
    su_h = tl.maximum(tl.max(tl.abs(uv_32), axis=2) * (1.0 / 7.0), 1e-6).to(tl.float16)
    qu_i = (libdevice.rint(tl.clamp(uv_32 * (1.0 / su_h.to(tl.float32))[:, :, None], -7.0, 7.0)).to(tl.int32) + 8).to(
        tl.uint8
    )
    qu_lo, qu_hi = tl.split(tl.reshape(qu_i, (ROWS, 64, 2)))
    qu_pk = qu_lo | (qu_hi << 4)

    pk_c = grp * 64 + tl.arange(0, 64)
    pk_mask = rmask[:, None] & (pk_c < (inter_dim // 2))[None, :]
    tl.store(q_out_ptr + r64[:, None] * stride_q + pk_c[None, :], qg_pk, mask=pk_mask)
    tl.store(q_out_ptr + r64[:, None] * stride_q + (inter_dim // 2) + pk_c[None, :], qu_pk, mask=pk_mask)

    sc_c = grp * 4 + tl.arange(0, 4)
    sc_mask = rmask[:, None] & (sc_c < n_groups_32)[None, :]
    tl.store(s_out_ptr + r64[:, None] * stride_s + sc_c[None, :], sg_h, mask=sc_mask)
    tl.store(s_out_ptr + r64[:, None] * stride_s + n_groups_32 + sc_c[None, :], su_h, mask=sc_mask)


@triton.jit(do_not_specialize=["m_dim", "s_g", "s_u"])
def _fused_lora_b_swiglu_quant_b32_int4_kernel(
    gu_ptr,
    sw_ptr,
    q_out_ptr,
    s_out_ptr,
    hg_ptr,
    bg_ptr,
    hu_ptr,
    bu_ptr,
    m_dim,
    inter_dim: tl.constexpr,
    n_groups_32: tl.constexpr,
    rank_dim: tl.constexpr,
    stride_gum,
    stride_swm,
    stride_qm,
    stride_sm,
    stride_hgm,
    stride_hum,
    stride_bgn,
    stride_bun,
    s_g,
    s_u,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass Hopper 3-in-1 ``LoRA-B_gu + SwiGLU + B32 INT4`` with zero BF16 ``gate_up`` writeback."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * 128 + tl.arange(0, 128)
    mask_m = rm < m_dim
    mask_n = rn < inter_dim
    mask_mn = mask_m[:, None] & mask_n[None, :]
    out_dt = gu_ptr.dtype.element_ty

    acc_g = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    for k0 in range(0, rank_dim, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mk = rk < rank_dim
        hg = tl.load(hg_ptr + rm[:, None] * stride_hgm + rk[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        bg = tl.load(bg_ptr + rn[:, None] * stride_bgn + rk[None, :], mask=mask_n[:, None] & mk[None, :], other=0.0)
        acc_g = tl.dot(hg, tl.trans(bg), acc_g)
        hu = tl.load(hu_ptr + rm[:, None] * stride_hum + rk[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        bu = tl.load(bu_ptr + rn[:, None] * stride_bun + rk[None, :], mask=mask_n[:, None] & mk[None, :], other=0.0)
        acc_u = tl.dot(hu, tl.trans(bu), acc_u)

    g_ptrs = gu_ptr + rm[:, None] * stride_gum + rn[None, :]
    u_ptrs = g_ptrs + inter_dim
    g_bf = (tl.load(g_ptrs, mask=mask_mn, other=0.0).to(tl.float32) + acc_g * s_g).to(out_dt)
    u_bf = (tl.load(u_ptrs, mask=mask_mn, other=0.0).to(tl.float32) + acc_u * s_u).to(out_dt)
    gf = tl.where(mask_mn, g_bf.to(tl.float32), 0.0)
    uf = tl.where(mask_mn, u_bf.to(tl.float32), 0.0)
    sw_bf = ((gf * tl.sigmoid(gf)) * uf).to(out_dt)
    tl.store(sw_ptr + rm[:, None] * stride_swm + rn[None, :], sw_bf, mask=mask_mn)

    gf_32 = tl.reshape(gf, (BLOCK_M, 4, 32))
    sg_h = tl.maximum(tl.max(tl.abs(gf_32), axis=2) * (1.0 / 7.0), 1e-6).to(tl.float16)
    qg_i = (libdevice.rint(tl.clamp(gf_32 * (1.0 / sg_h.to(tl.float32))[:, :, None], -7.0, 7.0)).to(tl.int32) + 8).to(
        tl.uint8
    )
    qg_lo, qg_hi = tl.split(tl.reshape(qg_i, (BLOCK_M, 64, 2)))
    qg_pk = qg_lo | (qg_hi << 4)

    uf_32 = tl.reshape(uf, (BLOCK_M, 4, 32))
    su_h = tl.maximum(tl.max(tl.abs(uf_32), axis=2) * (1.0 / 7.0), 1e-6).to(tl.float16)
    qu_i = (libdevice.rint(tl.clamp(uf_32 * (1.0 / su_h.to(tl.float32))[:, :, None], -7.0, 7.0)).to(tl.int32) + 8).to(
        tl.uint8
    )
    qu_lo, qu_hi = tl.split(tl.reshape(qu_i, (BLOCK_M, 64, 2)))
    qu_pk = qu_lo | (qu_hi << 4)

    pk_c = pid_n * 64 + tl.arange(0, 64)
    pk_mask = mask_m[:, None] & (pk_c < (inter_dim // 2))[None, :]
    tl.store(q_out_ptr + rm[:, None] * stride_qm + pk_c[None, :], qg_pk, mask=pk_mask)
    tl.store(q_out_ptr + rm[:, None] * stride_qm + (inter_dim // 2) + pk_c[None, :], qu_pk, mask=pk_mask)

    sc_c = pid_n * 4 + tl.arange(0, 4)
    sc_mask = mask_m[:, None] & (sc_c < n_groups_32)[None, :]
    tl.store(s_out_ptr + rm[:, None] * stride_sm + sc_c[None, :], sg_h, mask=sc_mask)
    tl.store(s_out_ptr + rm[:, None] * stride_sm + n_groups_32 + sc_c[None, :], su_h, mask=sc_mask)


@triton.jit
def _nvfp4_emit_eo_3d(
    xe,
    xo,
    row,
    col_start,
    col_end,
    total_k,
    out_q_ptr,
    out_sf_ptr,
    s_glob,
    inv_s_glob,
    K_SF_PAD: tl.constexpr,
    N_SC: tl.constexpr,
):
    """Emit NVFP4 nibbles and SWIZZLE_32_4_4 FP8 scales directly from even/odd-paired ``(N_SC, 2, 8)`` registers."""
    N_QUAD: tl.constexpr = N_SC // 2
    g_max_raw = tl.maximum(tl.max(tl.abs(xe), axis=2), tl.max(tl.abs(xo), axis=2))
    blk_max = tl.max(g_max_raw)
    g_max = tl.maximum(g_max_raw, 1e-12)
    s_f8 = tl.minimum((g_max * (1.0 / 6.0)) * inv_s_glob, 448.0).to(tl.float8e4nv)
    inv_eff_s = (1.0 / tl.maximum(s_f8.to(tl.float32) * s_glob, 1e-12))[:, :, None]

    packed_u32 = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[xe * inv_eff_s, xo * inv_eff_s],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    packed_u8 = packed_u32.to(tl.uint8)
    sc_o = tl.arange(0, N_SC)[:, None, None]
    h_o = tl.arange(0, 2)[None, :, None]
    p_o = tl.arange(0, 8)[None, None, :]
    qk_offs = (col_start // 2) + sc_o * 16 + h_o * 8 + p_o
    tl.store(out_q_ptr + row * (total_k // 2) + qk_offs, packed_u8, mask=qk_offs < (col_end // 2))

    m_tile = row // 128
    m_quad = (row % 128) // 32
    m_in32 = row % 32
    sf_row_base = m_tile * (K_SF_PAD // 4) * 512 + m_in32 * 16 + m_quad * 4
    q_idx = (col_start // 64) + tl.arange(0, N_QUAD)
    g_idx = tl.arange(0, 4)
    sf_2d = tl.reshape(s_f8, (N_QUAD, 4))
    sf_offs = sf_row_base + q_idx[:, None].to(tl.int64) * 512 + g_idx[None, :]
    sf_mask = (q_idx[:, None] * 4 + g_idx[None, :]) < (col_end // 16)
    tl.store(out_sf_ptr + sf_offs, sf_2d, mask=sf_mask)
    return blk_max


@triton.jit(do_not_specialize=["rows", "base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _b32_int4_swiglu_bwd_nvfp4_eo_kernel(
    q_ptr,
    s_ptr,
    dy_u32_ptr,
    dgu_u32_ptr,
    out_q_ptr,
    out_sf_ptr,
    ring_ptr,
    out_s_glob_ptr,
    step_ptr,
    seed_ptr,
    rows,
    stride_q,
    stride_s,
    stride_dy_u32,
    stride_dgu_u32,
    inter_dim,
    n_groups_32,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_SWIGLU_INPLACE: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    IS_BF16: tl.constexpr,
    GROUPS_128_PER_CTA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEADROOM: tl.constexpr,
    K_SF_PAD: tl.constexpr,
):
    """Zero-interleave, zero-split ``(N_SC, 2, 8)`` even/odd-paired B32 INT4 SwiGLU bwd + NVFP4 kernel."""
    gblk = tl.program_id(0).to(tl.int64)
    row_blk = tl.program_id(1).to(tl.int64)
    N_SC: tl.constexpr = GROUPS_128_PER_CTA * 4
    BLOCK_N: tl.constexpr = GROUPS_128_PER_CTA * 128
    elem_ty = tl.bfloat16 if IS_BF16 else tl.float16
    half_inter = inter_dim // 2
    col0 = gblk * BLOCK_N
    sc_offs = gblk * N_SC + tl.arange(0, N_SC)
    sc_mask = sc_offs < n_groups_32
    h_offs = tl.arange(0, 2)
    p_offs = tl.arange(0, 8)
    pair_idx = sc_offs[:, None, None] * 16 + h_offs[None, :, None] * 8 + p_offs[None, None, :]
    pair_mask = pair_idx < half_inter
    total_k = 2 * inter_dim

    step = tl.load(step_ptr) & 0x7FFFFFFF
    read_idx = step % 3
    write_idx = (step + 1) % 3
    clear_idx = (step + 2) % 3
    prev_i32 = tl.load(ring_ptr + read_idx)
    prev_amax = prev_i32.to(tl.float32, bitcast=True)
    is_valid = (prev_amax > 1e-9) & (prev_amax < 1e30)
    fb_i32 = tl.load(ring_ptr + 3, mask=~is_valid, other=0)
    fb_amax = fb_i32.to(tl.float32, bitcast=True)
    safe_amax = tl.where(is_valid, prev_amax, tl.where((fb_amax > 1e-9) & (fb_amax < 1e30), fb_amax, 1.0))
    s_glob = tl.maximum(safe_amax * HEADROOM * (1.0 / (6.0 * 448.0)), 1e-12)
    inv_s_glob = 1.0 / s_glob
    if gblk == 0 and row_blk == 0:
        tl.store(out_s_glob_ptr, s_glob)
        tl.store(ring_ptr + clear_idx, prev_i32 & 0)
        tl.store(ring_ptr + 3, prev_i32, mask=is_valid)

    seed_u32 = (
        resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        if (WRITE_SWIGLU_INPLACE and HAS_DROPOUT)
        else tl.full((), 0, dtype=tl.uint32)
    )
    t16 = thresh_u16.to(tl.uint32)
    cta_max = tl.full((), 0.0, dtype=tl.float32)

    for r_i in tl.static_range(0, BLOCK_M):
        row = row_blk * BLOCK_M + r_i
        if row < rows:
            sg = tl.load(s_ptr + row * stride_s + sc_offs, mask=sc_mask, other=0.0).to(tl.float32)[:, None, None]
            su = tl.load(s_ptr + row * stride_s + n_groups_32 + sc_offs, mask=sc_mask, other=0.0).to(tl.float32)[
                :, None, None
            ]
            pk_g = tl.load(q_ptr + row * stride_q + pair_idx, mask=pair_mask, other=0x88)
            pk_u = tl.load(q_ptr + row * stride_q + half_inter + pair_idx, mask=pair_mask, other=0x88)
            dy_u32 = tl.load(dy_u32_ptr + row * stride_dy_u32 + pair_idx, mask=pair_mask, other=0).to(
                tl.uint32, bitcast=True
            )

            ge = ((pk_g & 0x0F).to(tl.int32) - 8).to(tl.float32) * sg
            go = ((pk_g >> 4).to(tl.int32) - 8).to(tl.float32) * sg
            ue = ((pk_u & 0x0F).to(tl.int32) - 8).to(tl.float32) * su
            uo = ((pk_u >> 4).to(tl.int32) - 8).to(tl.float32) * su
            dye = (dy_u32 & 0xFFFF).to(tl.uint16).to(elem_ty, bitcast=True).to(tl.float32)
            dyo = (dy_u32 >> 16).to(tl.uint16).to(elem_ty, bitcast=True).to(tl.float32)

            sige = tl.sigmoid(ge)
            sigo = tl.sigmoid(go)
            silue = ge * sige
            siluo = go * sigo

            due_dt = (dye * silue).to(elem_ty)
            duo_dt = (dyo * siluo).to(elem_ty)
            dge_dt = (dye * ue * sige * (1.0 + ge * (1.0 - sige))).to(elem_ty)
            dgo_dt = (dyo * uo * sigo * (1.0 + go * (1.0 - sigo))).to(elem_ty)

            dg_u32 = (
                dge_dt.to(tl.uint16, bitcast=True).to(tl.uint32)
                | (dgo_dt.to(tl.uint16, bitcast=True).to(tl.uint32) << 16)
            ).to(tl.int32, bitcast=True)
            du_u32 = (
                due_dt.to(tl.uint16, bitcast=True).to(tl.uint32)
                | (duo_dt.to(tl.uint16, bitcast=True).to(tl.uint32) << 16)
            ).to(tl.int32, bitcast=True)
            tl.store(dgu_u32_ptr + row * stride_dgu_u32 + pair_idx, dg_u32, mask=pair_mask)
            tl.store(dgu_u32_ptr + row * stride_dgu_u32 + half_inter + pair_idx, du_u32, mask=pair_mask)

            mg = _nvfp4_emit_eo_3d(
                tl.where(pair_mask, dge_dt.to(tl.float32), 0.0),
                tl.where(pair_mask, dgo_dt.to(tl.float32), 0.0),
                row,
                col0,
                inter_dim,
                total_k,
                out_q_ptr,
                out_sf_ptr,
                s_glob,
                inv_s_glob,
                K_SF_PAD,
                N_SC,
            )
            mu = _nvfp4_emit_eo_3d(
                tl.where(pair_mask, due_dt.to(tl.float32), 0.0),
                tl.where(pair_mask, duo_dt.to(tl.float32), 0.0),
                row,
                inter_dim + col0,
                total_k,
                total_k,
                out_q_ptr,
                out_sf_ptr,
                s_glob,
                inv_s_glob,
                K_SF_PAD,
                N_SC,
            )
            cta_max = tl.maximum(cta_max, tl.maximum(mg, mu))

            if WRITE_SWIGLU_INPLACE:
                swe_dt = (silue * ue).to(elem_ty)
                swo_dt = (siluo * uo).to(elem_ty)
                if HAS_DROPOUT:
                    pidx = ((base_row + row) * half_inter + pair_idx).to(tl.uint32)
                    h = fmix32(pidx ^ seed_u32)
                    swe_dt = tl.where((h & 0xFFFF) >= t16, swe_dt.to(tl.float32) * drop_scale, 0.0).to(elem_ty)
                    swo_dt = tl.where((h >> 16) >= t16, swo_dt.to(tl.float32) * drop_scale, 0.0).to(elem_ty)
                sw_u32 = (
                    swe_dt.to(tl.uint16, bitcast=True).to(tl.uint32)
                    | (swo_dt.to(tl.uint16, bitcast=True).to(tl.uint32) << 16)
                ).to(tl.int32, bitcast=True)
                tl.store(dy_u32_ptr + row * stride_dy_u32 + pair_idx, sw_u32, mask=pair_mask)

    cta_max_safe = tl.where((cta_max == cta_max) & (cta_max < 1e30), cta_max, 0.0)
    cta_max_i32 = cta_max_safe.to(tl.int32, bitcast=True)
    if cta_max_i32 > tl.load(ring_ptr + write_idx, cache_modifier=".cg"):
        tl.atomic_max(ring_ptr + write_idx, cta_max_i32)


@triton.jit(do_not_specialize=["rows", "base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _b32_int4_swiglu_bwd_with_out_eo_kernel(
    q_ptr,
    s_ptr,
    dy_u32_ptr,
    dgu_u32_ptr,
    row_amax_ptr,
    seed_ptr,
    rows,
    stride_q,
    stride_s,
    stride_dy_u32,
    stride_dgu_u32,
    inter_dim,
    n_groups_32,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_SWIGLU_INPLACE: tl.constexpr,
    HAS_DROPOUT: tl.constexpr,
    IS_BF16: tl.constexpr,
    GROUPS_128_PER_CTA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EMIT_ROW_AMAX: tl.constexpr = False,
):
    """Zero-interleave ``(N_SC, 2, 8)`` even/odd-paired B32 INT4 SwiGLU bwd kernel with optional row-amax."""
    gblk = tl.program_id(0).to(tl.int64)
    row_blk = tl.program_id(1).to(tl.int64)
    N_SC: tl.constexpr = GROUPS_128_PER_CTA * 4
    elem_ty = tl.bfloat16 if IS_BF16 else tl.float16
    half_inter = inter_dim // 2
    sc_offs = gblk * N_SC + tl.arange(0, N_SC)
    sc_mask = sc_offs < n_groups_32
    h_offs = tl.arange(0, 2)
    p_offs = tl.arange(0, 8)
    pair_idx = sc_offs[:, None, None] * 16 + h_offs[None, :, None] * 8 + p_offs[None, None, :]
    pair_mask = pair_idx < half_inter

    seed_u32 = (
        resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        if (WRITE_SWIGLU_INPLACE and HAS_DROPOUT)
        else tl.full((), 0, dtype=tl.uint32)
    )
    t16 = thresh_u16.to(tl.uint32)

    for r_i in tl.static_range(0, BLOCK_M):
        row = row_blk * BLOCK_M + r_i
        if row < rows:
            sg = tl.load(s_ptr + row * stride_s + sc_offs, mask=sc_mask, other=0.0).to(tl.float32)[:, None, None]
            su = tl.load(s_ptr + row * stride_s + n_groups_32 + sc_offs, mask=sc_mask, other=0.0).to(tl.float32)[
                :, None, None
            ]
            pk_g = tl.load(q_ptr + row * stride_q + pair_idx, mask=pair_mask, other=0x88)
            pk_u = tl.load(q_ptr + row * stride_q + half_inter + pair_idx, mask=pair_mask, other=0x88)
            dy_u32 = tl.load(dy_u32_ptr + row * stride_dy_u32 + pair_idx, mask=pair_mask, other=0).to(
                tl.uint32, bitcast=True
            )

            ge = ((pk_g & 0x0F).to(tl.int32) - 8).to(tl.float32) * sg
            go = ((pk_g >> 4).to(tl.int32) - 8).to(tl.float32) * sg
            ue = ((pk_u & 0x0F).to(tl.int32) - 8).to(tl.float32) * su
            uo = ((pk_u >> 4).to(tl.int32) - 8).to(tl.float32) * su
            dye = (dy_u32 & 0xFFFF).to(tl.uint16).to(elem_ty, bitcast=True).to(tl.float32)
            dyo = (dy_u32 >> 16).to(tl.uint16).to(elem_ty, bitcast=True).to(tl.float32)

            sige = tl.sigmoid(ge)
            sigo = tl.sigmoid(go)
            silue = ge * sige
            siluo = go * sigo

            due_dt = (dye * silue).to(elem_ty)
            duo_dt = (dyo * siluo).to(elem_ty)
            dge_dt = (dye * ue * sige * (1.0 + ge * (1.0 - sige))).to(elem_ty)
            dgo_dt = (dyo * uo * sigo * (1.0 + go * (1.0 - sigo))).to(elem_ty)

            dg_u32 = (
                dge_dt.to(tl.uint16, bitcast=True).to(tl.uint32)
                | (dgo_dt.to(tl.uint16, bitcast=True).to(tl.uint32) << 16)
            ).to(tl.int32, bitcast=True)
            du_u32 = (
                due_dt.to(tl.uint16, bitcast=True).to(tl.uint32)
                | (duo_dt.to(tl.uint16, bitcast=True).to(tl.uint32) << 16)
            ).to(tl.int32, bitcast=True)
            tl.store(dgu_u32_ptr + row * stride_dgu_u32 + pair_idx, dg_u32, mask=pair_mask)
            tl.store(dgu_u32_ptr + row * stride_dgu_u32 + half_inter + pair_idx, du_u32, mask=pair_mask)

            if EMIT_ROW_AMAX:
                bmax_g = tl.maximum(
                    tl.max(tl.where(pair_mask, tl.abs(dge_dt.to(tl.float32)), 0.0)),
                    tl.max(tl.where(pair_mask, tl.abs(dgo_dt.to(tl.float32)), 0.0)),
                )
                bmax_u = tl.maximum(
                    tl.max(tl.where(pair_mask, tl.abs(due_dt.to(tl.float32)), 0.0)),
                    tl.max(tl.where(pair_mask, tl.abs(duo_dt.to(tl.float32)), 0.0)),
                )
                bmax_i32 = tl.maximum(bmax_g, bmax_u).to(tl.int32, bitcast=True)
                if bmax_i32 > tl.load(row_amax_ptr + row, cache_modifier=".cg"):
                    tl.atomic_max(row_amax_ptr + row, bmax_i32)

            if WRITE_SWIGLU_INPLACE:
                swe_dt = (silue * ue).to(elem_ty)
                swo_dt = (siluo * uo).to(elem_ty)
                if HAS_DROPOUT:
                    pidx = ((base_row + row) * half_inter + pair_idx).to(tl.uint32)
                    h = fmix32(pidx ^ seed_u32)
                    swe_dt = tl.where((h & 0xFFFF) >= t16, swe_dt.to(tl.float32) * drop_scale, 0.0).to(elem_ty)
                    swo_dt = tl.where((h >> 16) >= t16, swo_dt.to(tl.float32) * drop_scale, 0.0).to(elem_ty)
                sw_u32 = (
                    swe_dt.to(tl.uint16, bitcast=True).to(tl.uint32)
                    | (swo_dt.to(tl.uint16, bitcast=True).to(tl.uint32) << 16)
                ).to(tl.int32, bitcast=True)
                tl.store(dy_u32_ptr + row * stride_dy_u32 + pair_idx, sw_u32, mask=pair_mask)


def fused_lora_b_swiglu_quant_b32_int4(
    gate_up: torch.Tensor,
    h_g: torch.Tensor,
    b_g: torch.Tensor,
    s_g: float,
    h_u: torch.Tensor,
    b_u: torch.Tensor,
    s_u: float,
    *,
    sw_out: torch.Tensor | None = None,
    packed_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``SwiGLU(gate_up + LoRA-B)`` and row-packed Block-32 INT4 tile in one pass (no ``gate_up`` writeback)."""
    rows, two_i = gate_up.shape
    inter = two_i // 2
    r_g = h_g.shape[1]
    r_u = h_u.shape[1]
    row_bytes = b32_int4_packed_row_bytes(inter)
    n_groups_128 = inter // _B128_GROUP
    n_groups_32 = inter // _B32_INT4_GROUP
    sw = torch.empty((rows, inter), device=gate_up.device, dtype=gate_up.dtype) if sw_out is None else sw_out
    packed = (
        torch.empty((rows, row_bytes), device=gate_up.device, dtype=torch.uint8)
        if packed_out is None
        else packed_out
    )
    q_view, s_view = _b32_int4_row_views(packed, rows, inter, device=gate_up.device)
    if rows == 0:
        return sw, packed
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
        block_k = min(64, triton.next_power_of_2(r_g))
        grid = (triton.cdiv(rows, 64), n_groups_128)
        _fused_lora_b_swiglu_quant_b32_int4_kernel[grid](
            gate_up,
            sw,
            q_view,
            s_view,
            h_g,
            b_g,
            h_u,
            b_u,
            rows,
            inter,
            n_groups_32,
            r_g,
            gate_up.stride(0),
            sw.stride(0),
            q_view.stride(0),
            s_view.stride(0),
            h_g.stride(0),
            h_u.stride(0),
            b_g.stride(0),
            b_u.stride(0),
            float(s_g),
            float(s_u),
            BLOCK_M=64,
            BLOCK_K=block_k,
            num_warps=8,
            num_stages=3,
            maxnreg=128,
        )
        return sw, packed
    gu_eff = gate_up.clone()
    if gu_eff.is_cuda:
        gu_eff[:, :inter].addmm_(h_g, b_g.t(), alpha=s_g)
        gu_eff[:, inter:].addmm_(h_u, b_u.t(), alpha=s_u)
    else:
        gu_eff[:, :inter] = (gu_eff[:, :inter].float() + (h_g.float() @ b_g.float().t()) * s_g).to(gu_eff.dtype)
        gu_eff[:, inter:] = (gu_eff[:, inter:].float() + (h_u.float() @ b_u.float().t()) * s_u).to(gu_eff.dtype)
    return fused_glu_fwd_and_quant_b32_int4(gu_eff, sw_out=sw, packed_out=packed)


def fused_glu_fwd_and_quant_b32_int4(
    gate_up: torch.Tensor,
    *,
    sw_out: torch.Tensor | None = None,
    packed_out: torch.Tensor | None = None,
    row_amax_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact SwiGLU forward ``[T, I]`` and row-packed Block-32 symmetric INT4 ``uint8`` tile in one pass."""
    rows, two_i = gate_up.shape
    inter = two_i // 2
    row_bytes = b32_int4_packed_row_bytes(inter)
    n_groups_128 = inter // _B128_GROUP
    n_groups_32 = inter // _B32_INT4_GROUP
    sw = torch.empty((rows, inter), device=gate_up.device, dtype=gate_up.dtype) if sw_out is None else sw_out
    packed = (
        torch.empty((rows, row_bytes), device=gate_up.device, dtype=torch.uint8)
        if packed_out is None
        else packed_out
    )
    q_view, s_view = _b32_int4_row_views(packed, rows, inter, device=gate_up.device)
    if rows == 0:
        if row_amax_out is not None:
            row_amax_out.zero_()
        return sw, packed
    if gate_up.is_cuda:
        emit_amax = row_amax_out is not None
        if emit_amax:
            row_amax_out.zero_()
        amax_arg = row_amax_out if emit_amax else s_view
        grid = (triton.cdiv(rows, 8), n_groups_128)
        _glu_fwd_and_quant_b32_int4_kernel[grid](
            gate_up,
            sw,
            q_view,
            s_view,
            amax_arg,
            rows,
            gate_up.stride(0),
            sw.stride(0),
            q_view.stride(0),
            s_view.stride(0),
            inter,
            n_groups_32,
            ROWS=8,
            EMIT_ROW_AMAX=emit_amax,
            num_warps=2,
        )
        return sw, packed
    g = gate_up[:, :inter].float()
    u = gate_up[:, inter:].float()
    sw.copy_((g * torch.sigmoid(g) * u).to(gate_up.dtype))
    if row_amax_out is not None:
        row_amax_out.copy_(sw.abs().amax(dim=-1).float().view(torch.int32))
    g_grp = g.view(rows, n_groups_32, _B32_INT4_GROUP)
    u_grp = u.view(rows, n_groups_32, _B32_INT4_GROUP)
    sg = torch.clamp(g_grp.abs().amax(dim=-1) * (1.0 / 7.0), min=1e-6).to(torch.float16)
    su = torch.clamp(u_grp.abs().amax(dim=-1) * (1.0 / 7.0), min=1e-6).to(torch.float16)
    qg = (torch.round(torch.clamp(g_grp * (1.0 / sg.float().unsqueeze(-1)), -7.0, 7.0)).to(torch.int32) + 8).to(
        torch.uint8
    )
    qu = (torch.round(torch.clamp(u_grp * (1.0 / su.float().unsqueeze(-1)), -7.0, 7.0)).to(torch.int32) + 8).to(
        torch.uint8
    )
    qg_p = qg.view(rows, inter // 2, 2)
    qu_p = qu.view(rows, inter // 2, 2)
    q_view[:, : inter // 2].copy_(qg_p[:, :, 0] | (qg_p[:, :, 1] << 4))
    q_view[:, inter // 2 :].copy_(qu_p[:, :, 0] | (qu_p[:, :, 1] << 4))
    s_view[:, :n_groups_32].copy_(sg)
    s_view[:, n_groups_32:].copy_(su)
    return sw, packed


def fused_b32_int4_swiglu_packed_bwd_with_out(
    packed: torch.Tensor,
    d_swiglu: torch.Tensor,
    *,
    write_swiglu_inplace: bool = True,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    row_amax_out: torch.Tensor | None = None,
    nvfp4_plan: Nvfp4DelayedPrequantPlan | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``d_gate_up [T, 2*I]`` directly from a read-only Block-32 INT4 packed ``uint8`` tile via the
    even/odd-paired ``(N_SC, 2, 8)`` kernel, optionally overwriting ``d_swiglu`` in place with recomputed
    ``silu(gate) * up`` and emitting Blackwell ``SWIZZLE_32_4_4`` NVFP4 or Hopper ``row_amax_out``."""
    rows, inter = d_swiglu.shape
    expected = b32_int4_packed_tile_bytes(rows, inter)
    if packed.dtype != torch.uint8 or packed.numel() != expected:
        raise ValueError(
            f"Expected uint8 packed tile of {expected} bytes, got {packed.dtype} with {packed.numel()} bytes"
        )
    if nvfp4_plan is not None and row_amax_out is not None:
        raise ValueError("nvfp4_plan and row_amax_out are mutually exclusive")
    n_groups_128 = inter // _B128_GROUP
    n_groups_32 = inter // _B32_INT4_GROUP
    q_view, s_view = _b32_int4_row_views(packed, rows, inter, device=d_swiglu.device)
    if out is not None:
        if (
            out.shape != (rows, 2 * inter)
            or out.dtype != d_swiglu.dtype
            or out.device != d_swiglu.device
            or not out.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous out of shape ({rows}, {2 * inter}) matching d_swiglu")
        d_gate_up = out
    else:
        d_gate_up = torch.empty((rows, 2 * inter), device=d_swiglu.device, dtype=d_swiglu.dtype)
    if rows == 0:
        if row_amax_out is not None:
            row_amax_out.zero_()
        return d_gate_up
    if nvfp4_plan is not None and not (
        d_swiglu.is_cuda
        and rows >= 16
        and rows % 16 == 0
        and inter >= _B128_GROUP
        and inter % _B128_GROUP == 0
        and d_swiglu.dtype in (torch.bfloat16, torch.float16)
    ):
        raise ValueError(
            "nvfp4_plan requires CUDA bf16/fp16 with 16-aligned rows >= 16 and 128-aligned inter >= 128"
        )
    has_drop = write_swiglu_inplace and drop_p > 0.0
    if (
        d_swiglu.is_cuda
        and d_swiglu.dtype in (torch.bfloat16, torch.float16)
        and d_swiglu.stride(1) == 1
        and d_swiglu.stride(0) % 2 == 0
        and d_swiglu.storage_offset() % 2 == 0
    ):
        dy_u32 = d_swiglu.view(torch.int32)
        dgu_u32 = d_gate_up.view(torch.int32)
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, d_swiglu.device)
        is_bf16 = d_swiglu.dtype == torch.bfloat16
        block_m = 2
        grid = (triton.cdiv(n_groups_128, _B32_INT4_GROUPS_128_PER_CTA), triton.cdiv(rows, block_m))
        if nvfp4_plan is not None:
            _b32_int4_swiglu_bwd_nvfp4_eo_kernel[grid](
                q_view,
                s_view,
                dy_u32,
                dgu_u32,
                nvfp4_plan.out_q,
                nvfp4_plan.out_sf,
                nvfp4_plan.ring,
                nvfp4_plan.s_glob_buf,
                nvfp4_plan.step_ptr,
                seed_ptr,
                rows,
                q_view.stride(0),
                s_view.stride(0),
                dy_u32.stride(0),
                dgu_u32.stride(0),
                inter,
                n_groups_32,
                int(base_row),
                drop_threshold_u16(drop_p) if has_drop else 0,
                float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
                seed_i,
                HAS_SEED_PTR=has_seed_ptr,
                WRITE_SWIGLU_INPLACE=write_swiglu_inplace,
                HAS_DROPOUT=has_drop,
                IS_BF16=is_bf16,
                GROUPS_128_PER_CTA=_B32_INT4_GROUPS_128_PER_CTA,
                BLOCK_M=block_m,
                HEADROOM=nvfp4_plan.headroom,
                K_SF_PAD=nvfp4_plan.k_sf_pad,
                num_warps=2,
                maxnreg=64,
            )
            return d_gate_up
        emit_amax = row_amax_out is not None
        if emit_amax:
            row_amax_out.zero_()
        amax_arg = row_amax_out if emit_amax else s_view
        _b32_int4_swiglu_bwd_with_out_eo_kernel[grid](
            q_view,
            s_view,
            dy_u32,
            dgu_u32,
            amax_arg,
            seed_ptr,
            rows,
            q_view.stride(0),
            s_view.stride(0),
            dy_u32.stride(0),
            dgu_u32.stride(0),
            inter,
            n_groups_32,
            int(base_row),
            drop_threshold_u16(drop_p) if has_drop else 0,
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            WRITE_SWIGLU_INPLACE=write_swiglu_inplace,
            HAS_DROPOUT=has_drop,
            IS_BF16=is_bf16,
            GROUPS_128_PER_CTA=_B32_INT4_GROUPS_128_PER_CTA,
            BLOCK_M=block_m,
            EMIT_ROW_AMAX=emit_amax,
            num_warps=2,
            maxnreg=64,
        )
        return d_gate_up
    pk_g = q_view[:, : inter // 2]
    pk_u = q_view[:, inter // 2 :]
    qg = torch.stack(((pk_g & 0x0F).to(torch.int32) - 8, (pk_g >> 4).to(torch.int32) - 8), dim=-1).view(
        rows, n_groups_32, _B32_INT4_GROUP
    )
    qu = torch.stack(((pk_u & 0x0F).to(torch.int32) - 8, (pk_u >> 4).to(torch.int32) - 8), dim=-1).view(
        rows, n_groups_32, _B32_INT4_GROUP
    )
    g = (qg.float() * s_view[:, :n_groups_32].float().unsqueeze(-1)).view(rows, inter)
    u = (qu.float() * s_view[:, n_groups_32:].float().unsqueeze(-1)).view(rows, inter)
    dy = d_swiglu.float()
    sig = torch.sigmoid(g)
    silu_g = g * sig
    sw = (silu_g * u).to(d_swiglu.dtype) if write_swiglu_inplace else None
    d_gate_up[:, :inter] = (dy * u * sig * (1.0 + g * (1.0 - sig))).to(d_swiglu.dtype)
    d_gate_up[:, inter:] = (dy * silu_g).to(d_swiglu.dtype)
    if row_amax_out is not None:
        row_amax_out.copy_(d_gate_up.abs().amax(dim=-1).float().view(torch.int32))
    if sw is not None:
        d_swiglu.copy_(sw)
        if has_drop:
            stateless_dropout_(d_swiglu, drop_p, drop_seed, base_row=base_row)
    return d_gate_up


def warm_lora_epilogue_kernels(
    device: torch.device,
    dtype: torch.dtype,
    hidden_size: int,
    q_cols: int,
    k_cols: int,
    inter: int,
    *,
    lora_rank: int = 64,
) -> None:
    """Pre-compile architecture-appropriate LoRA epilogue and stateless dropout kernels once at model load."""
    if device.type != "cuda":
        return
    is_blackwell = _is_blackwell(device)
    x = torch.zeros((1, hidden_size), device=device, dtype=dtype)
    y = torch.zeros((1, hidden_size), device=device, dtype=dtype)
    gu = torch.zeros((16, 2 * inter), device=device, dtype=dtype)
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
            amax_16 = torch.zeros((16,), device=device, dtype=torch.int32)
            seed_dev = torch.ones((), device=device, dtype=torch.int32)
            sw_amax = fused_lora_b_swiglu_fwd(
                gu, h_gu[:, :lora_rank], b_gu, 1.0, h_gu[:, lora_rank:], b_gu, 1.0, row_amax_out=amax_16
            )
            rowwise_fp8_from_amax_and_drop(sw_amax, amax_16, drop_p=0.05, drop_seed=1)
            rowwise_fp8_from_amax_and_drop(sw_amax, amax_16, drop_p=0.05, drop_seed=seed_dev)
            rowwise_fp8_from_amax_and_drop(sw_amax, amax_16, drop_p=0.0, drop_seed=0)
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
            if _tma_available() and lora_rank == 64 and torch.cuda.get_device_capability(device)[0] >= 9:
                _ensure_tma_allocator()
                nsms = _device_num_sms(device)
                seed_i, seed_ptr, has_seed_ptr = split_drop_seed(1, device)
                for n_w, k_w, bm_w in ((inter, 64, 128), (q_cols, 64, 128), (hidden_size, 128, 64)):
                    if n_w >= 256 and n_w % 8 == 0:
                        d_w = torch.zeros((bm_w, n_w), device=device, dtype=dtype)
                        h_w = torch.zeros((bm_w, k_w), device=device, dtype=dtype)
                        a_w = torch.zeros((k_w, n_w), device=device, dtype=dtype)
                        _tma_add_dropout_mm_kernel[(1,)](
                            d_w, h_w, a_w, seed_ptr, bm_w, n_w, k_w, d_w.stride(0), h_w.stride(0), a_w.stride(0),
                            0, drop_threshold_u16(0.05), 1.0 / 0.95, seed_i, HAS_SEED_PTR=has_seed_ptr,
                            BLOCK_M=bm_w, BLOCK_N=128, BLOCK_K=k_w, PERSIST_SMS=nsms, LOOP_STAGES=3,
                            WARP_SPEC=False, num_warps=8, num_stages=1,
                        )
        elif _tma_available() and lora_rank == 64:
            _ensure_tma_allocator()
            nsms = _device_num_sms(device)
            seed_i, seed_ptr, has_seed_ptr = split_drop_seed(1, device)
            sw_128 = torch.zeros((128, inter), device=device, dtype=dtype)
            a_i64 = torch.zeros((64, inter), device=device, dtype=dtype)
            h_r128 = torch.zeros((128, 64), device=device, dtype=dtype)
            q_128 = torch.zeros((128, q_cols), device=device, dtype=dtype)
            a_q64 = torch.zeros((64, q_cols), device=device, dtype=dtype)
            y_h128 = torch.zeros((128, hidden_size), device=device, dtype=dtype)
            h_gu128 = torch.zeros((128, 128), device=device, dtype=dtype)
            a_gu128 = torch.zeros((128, hidden_size), device=device, dtype=dtype)
            for d_w, h_w, a_w, n_w, k_w, bm_w, bn_w in (
                (sw_128, h_r128, a_i64, inter, 64, 64, 256),
                (q_128, h_r128, a_q64, q_cols, 64, 64, 256),
                (q_128, h_r128, a_q64, q_cols, 64, 128, 128),
                (y_h128, h_gu128, a_gu128, hidden_size, 128, 128, 128),
            ):
                if n_w >= 256 and n_w % 8 == 0:
                    _tma_add_dropout_mm_kernel[(1,)](
                        d_w, h_w, a_w, seed_ptr, 128, n_w, k_w, d_w.stride(0), h_w.stride(0), a_w.stride(0),
                        0, drop_threshold_u16(0.05), 1.0 / 0.95, seed_i, HAS_SEED_PTR=has_seed_ptr,
                        BLOCK_M=bm_w, BLOCK_N=bn_w, BLOCK_K=k_w, PERSIST_SMS=nsms, LOOP_STAGES=3,
                        WARP_SPEC=True, num_warps=8, num_stages=1,
                    )
            if inter >= 8192 and inter % 128 == 0:
                for sk, ws in ((1, True), (2, True), (4, True), (4, False)):
                    _launch_tma_drop_mm_fwd(sw_128, a_i64, 0.05, 1, 0, block_m=64, split_k=sk, warp_spec=ws)
            if q_cols >= 4096 and q_cols % 128 == 0:
                _launch_tma_drop_mm_fwd(q_128, a_q64, 0.05, 1, 0, block_m=128, split_k=1, warp_spec=True)
                _launch_tma_drop_mm_fwd(q_128, a_q64, 0.05, 1, 0, block_m=64, split_k=1, warp_spec=True)
            if hidden_size >= 4096 and hidden_size % 128 == 0:
                _launch_tma_drop_mm_fwd(y_h128, a_gu128, 0.05, 1, 0, block_m=64, block_n=128, split_k=1, warp_spec=True)
    _glu_forward(gu[:2, :inter], gu[:2, inter:], GluCombine.silu())
    _glu_forward(gu[:1, :inter], gu[:1, inter:], GluCombine.silu())
    stateless_dropout_(x, 0.05, 1)
    x_strided = torch.zeros((1, hidden_size + 2 * lora_rank), device=device, dtype=dtype)[:, :hidden_size]
    stateless_dropout(x_strided, 0.05, 1)
    stateless_dropout_add_(x_strided, y, 0.05, 1)
    stateless_dropout_add_(x, y, 0.05, 1)
    if inter >= _B128_GROUP and inter % _B128_GROUP == 0:
        sw_1, packed_1 = fused_glu_fwd_and_quant_b128(gu[:1])
        fused_b128_swiglu_packed_bwd_with_out(packed_1, sw_1, write_swiglu_inplace=True)
        fused_b128_swiglu_packed_bwd_with_out(packed_1, sw_1, write_swiglu_inplace=True, drop_p=0.05, drop_seed=1)
        sw_b32_1, pk_b32_1 = fused_glu_fwd_and_quant_b32_int4(gu[:1])
        fused_b32_int4_swiglu_packed_bwd_with_out(pk_b32_1, sw_b32_1, write_swiglu_inplace=True)
        fused_b32_int4_swiglu_packed_bwd_with_out(
            pk_b32_1, sw_b32_1, write_swiglu_inplace=True, drop_p=0.05, drop_seed=1
        )
        if is_blackwell and dtype in (torch.bfloat16, torch.float16):
            sw_16, packed_16 = fused_glu_fwd_and_quant_b128(gu[:16])
            sw_b32_16, pk_b32_16 = fused_glu_fwd_and_quant_b32_int4(gu[:16])
            k_sf_pad = (((2 * inter) // 16 + 3) // 4) * 4
            dummy_plan = Nvfp4DelayedPrequantPlan(
                out_q=torch.empty((16, inter), device=device, dtype=torch.uint8),
                out_sf=torch.zeros((128, k_sf_pad), device=device, dtype=torch.float8_e4m3fn),
                ring=torch.zeros((4,), device=device, dtype=torch.int32),
                s_glob_buf=torch.empty((), device=device, dtype=torch.float32),
                step_ptr=torch.zeros((1,), device=device, dtype=torch.int32),
                k_sf_pad=k_sf_pad,
                headroom=16.0,
                advance_step=False,
            )
            fused_b128_swiglu_packed_bwd_with_out(
                packed_16, sw_16.clone(), write_swiglu_inplace=True, nvfp4_plan=dummy_plan
            )
            fused_b128_swiglu_packed_bwd_with_out(
                packed_16, sw_16, write_swiglu_inplace=True, drop_p=0.05, drop_seed=1, nvfp4_plan=dummy_plan
            )
            fused_b32_int4_swiglu_packed_bwd_with_out(
                pk_b32_16, sw_b32_16.clone(), write_swiglu_inplace=True, nvfp4_plan=dummy_plan
            )
            fused_b32_int4_swiglu_packed_bwd_with_out(
                pk_b32_16, sw_b32_16, write_swiglu_inplace=True, drop_p=0.05, drop_seed=1, nvfp4_plan=dummy_plan
            )
        if not is_blackwell:
            amax_1 = torch.zeros((1,), device=device, dtype=torch.int32)
            fused_b128_swiglu_packed_bwd_with_out(packed_1, sw_1, write_swiglu_inplace=True, row_amax_out=amax_1)
            fused_b128_swiglu_packed_bwd_with_out(
                packed_1, sw_1, write_swiglu_inplace=True, drop_p=0.05, drop_seed=1, row_amax_out=amax_1
            )
            fused_b32_int4_swiglu_packed_bwd_with_out(
                pk_b32_1, sw_b32_1, write_swiglu_inplace=True, row_amax_out=amax_1
            )
            fused_b32_int4_swiglu_packed_bwd_with_out(
                pk_b32_1, sw_b32_1, write_swiglu_inplace=True, drop_p=0.05, drop_seed=1, row_amax_out=amax_1
            )
            if lora_rank >= 16 and dtype in (torch.bfloat16, torch.float16):
                h_gu16 = torch.zeros((16, 2 * lora_rank), device=device, dtype=dtype)
                b_gu16 = torch.zeros((inter, lora_rank), device=device, dtype=dtype)
                fused_lora_b_swiglu_quant_b128(
                    gu, h_gu16[:, :lora_rank], b_gu16, 1.0, h_gu16[:, lora_rank:], b_gu16, 1.0
                )
                fused_lora_b_swiglu_quant_b32_int4(
                    gu, h_gu16[:, :lora_rank], b_gu16, 1.0, h_gu16[:, lora_rank:], b_gu16, 1.0
                )
    if lora_rank >= 16 and (lora_rank & (lora_rank - 1)) == 0 and dtype in (torch.bfloat16, torch.float16):
        s_t = torch.zeros((16, lora_rank), device=device, dtype=dtype)
        d_t = torch.zeros((16, lora_rank), device=device, dtype=dtype)
        p_s = torch.tensor([s_t.data_ptr()], device=device, dtype=torch.int64)
        p_d = torch.tensor([d_t.data_ptr()], device=device, dtype=torch.int64)
        sc_t = torch.tensor([1.0], device=device, dtype=torch.float32)
        launch_pack_w_aug_2d(p_s, p_d, sc_t, 16, lora_rank, lora_rank, dtype)
        launch_pack_flat_slots(p_s, p_d, 16 * lora_rank, dtype)
        launch_pack_transpose_2d(p_s, p_d, 16, lora_rank, dtype)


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


@triton.jit(do_not_specialize=["m_dim", "base_row", "thresh_u16", "drop_scale", "drop_seed", "s_g", "s_u"])
def _fused_swiglu_lora_bwd_nvfp4_kernel(
    gu_ptr,
    gu_s_ptr,
    dy_ptr,
    dhd_ptr,
    ad_ptr,
    hg_ptr,
    hu_ptr,
    dgu_ptr,
    dad_ptr,
    dbg_ptr,
    dbu_ptr,
    out_q_ptr,
    out_sf_ptr,
    ring_ptr,
    out_s_glob_ptr,
    step_ptr,
    seed_ptr,
    m_dim,
    r_d,
    r_g,
    r_u,
    inter_dim: tl.constexpr,
    R_PAD: tl.constexpr,
    stride_gu,
    stride_gu_s,
    stride_dy,
    stride_dhd,
    stride_ad,
    stride_hg,
    stride_hu,
    stride_dgu,
    stride_dad,
    stride_dbg,
    stride_dbu,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    s_g,
    s_u,
    HAS_SEED_PTR: tl.constexpr,
    HAS_DROP: tl.constexpr,
    INPUT_B32_INT4: tl.constexpr,
    WRITE_BF16_DGU: tl.constexpr,
    ACCUM_GRADS: tl.constexpr,
    HEADROOM: tl.constexpr,
    K_SF_PAD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT_M: tl.constexpr,
):
    """Single-pass column-stationary SwiGLU-LoRA-NVFP4 backward fusing ``d_swiglu += drop(d_h_d @ A_d)`` +
    SwiGLU derivative (from BF16 or B32-INT4 ``gate_up``) + ``dA_d``, ``dB_g``, ``dB_u`` accumulation in registers +
    2D ``[128, 64]`` coalesced 512-byte ``SWIZZLE_32_4_4`` NVFP4 ``d_gate_up`` emission (zero ``sw_drop`` HBM traffic,
    and zero BF16 ``d_gate_up`` traffic when ``WRITE_BF16_DGU=False``)."""
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    off_n = pid_n * BN
    n_offs = off_n + tl.arange(0, BN)
    n_mask = n_offs < inter_dim
    r_offs = tl.arange(0, R_PAD)
    rd_mask = r_offs < r_d
    rg_mask = r_offs < r_g
    ru_mask = r_offs < r_u
    elem_ty = dy_ptr.dtype.element_ty

    ad = tl.load(
        ad_ptr + r_offs[:, None].to(tl.int64) * stride_ad + n_offs[None, :],
        mask=rd_mask[:, None] & n_mask[None, :],
        other=0.0,
    )
    acc_dad = tl.zeros((R_PAD, BN), dtype=tl.float32)
    acc_dbg = tl.zeros((BN, R_PAD), dtype=tl.float32)
    acc_dbu = tl.zeros((BN, R_PAD), dtype=tl.float32)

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
    if pid_n == 0 and pid_s == 0:
        tl.store(out_s_glob_ptr, s_glob)
        tl.store(ring_ptr + clear_idx, prev_amax_i32 & 0)
        tl.store(ring_ptr + 3, prev_amax_i32, mask=is_valid)
    cta_max = tl.full((), 0.0, dtype=tl.float32)

    seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR) if HAS_DROP else tl.full((), 0, tl.uint32)
    thr_u32 = thresh_u16.to(tl.uint32)
    total_k = 2 * inter_dim
    half_inter = inter_dim // 2
    n_groups_32 = inter_dim // 32
    sc_offs = (off_n // 32) + tl.arange(0, 2)
    sc_mask = sc_offs < n_groups_32
    b_offs = (off_n // 2) + tl.arange(0, 32)
    b_mask = b_offs < half_inter

    total_tiles = tl.cdiv(m_dim, BM)
    tiles_per_split = tl.cdiv(total_tiles, SPLIT_M)
    t_start = pid_s * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, total_tiles)
    for ti in range(t_start, t_end):
        off_m = ti * BM
        m_offs = off_m + tl.arange(0, BM)
        m64 = m_offs.to(tl.int64)
        m_mask = m_offs < m_dim
        mn_mask = m_mask[:, None] & n_mask[None, :]

        dhd = tl.load(
            dhd_ptr + m64[:, None] * stride_dhd + r_offs[None, :],
            mask=m_mask[:, None] & rd_mask[None, :],
            other=0.0,
        )
        dx_lora = tl.dot(dhd, ad)
        dy = tl.load(dy_ptr + m64[:, None] * stride_dy + n_offs[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        if HAS_DROP:
            rm = (base_row + m_offs).to(tl.uint32)
            keep = fmix32_pair_keep_2d(rm, off_n, inter_dim, seed_u32, thr_u32, BN, True)
            dy_tot = dy + tl.where(keep, dx_lora * drop_scale, 0.0)
        else:
            dy_tot = dy + dx_lora
        # Match exact BF16/FP16 d_swiglu rounding boundary produced by fused_add_dropout_mm_.
        dy_tot = dy_tot.to(elem_ty).to(tl.float32)

        if INPUT_B32_INT4:
            sg = tl.load(
                gu_s_ptr + m64[:, None] * stride_gu_s + sc_offs[None, :],
                mask=m_mask[:, None] & sc_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            su = tl.load(
                gu_s_ptr + m64[:, None] * stride_gu_s + n_groups_32 + sc_offs[None, :],
                mask=m_mask[:, None] & sc_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            pk_g = tl.load(
                gu_ptr + m64[:, None] * stride_gu + b_offs[None, :],
                mask=m_mask[:, None] & b_mask[None, :],
                other=0x88,
            )
            pk_u = tl.load(
                gu_ptr + m64[:, None] * stride_gu + half_inter + b_offs[None, :],
                mask=m_mask[:, None] & b_mask[None, :],
                other=0x88,
            )
            pk_g3 = tl.reshape(pk_g, (BM, 2, 16))
            ge = ((pk_g3 & 0x0F).to(tl.int32) - 8).to(tl.float32) * sg[:, :, None]
            go = ((pk_g3 >> 4).to(tl.int32) - 8).to(tl.float32) * sg[:, :, None]
            g = tl.reshape(tl.interleave(ge, go), (BM, 64))
            pk_u3 = tl.reshape(pk_u, (BM, 2, 16))
            ue = ((pk_u3 & 0x0F).to(tl.int32) - 8).to(tl.float32) * su[:, :, None]
            uo = ((pk_u3 >> 4).to(tl.int32) - 8).to(tl.float32) * su[:, :, None]
            u = tl.reshape(tl.interleave(ue, uo), (BM, 64))
        else:
            g = tl.load(gu_ptr + m64[:, None] * stride_gu + n_offs[None, :], mask=mn_mask, other=0.0).to(tl.float32)
            u = tl.load(gu_ptr + m64[:, None] * stride_gu + inter_dim + n_offs[None, :], mask=mn_mask, other=0.0).to(
                tl.float32
            )

        sig = tl.sigmoid(g)
        silu_g = g * sig
        sw_dt = (silu_g * u).to(elem_ty)
        if HAS_DROP:
            sw_drop = tl.where(keep & mn_mask, sw_dt.to(tl.float32) * drop_scale, 0.0).to(elem_ty)
        else:
            sw_drop = tl.where(mn_mask, sw_dt, 0.0).to(elem_ty)
        acc_dad = tl.dot(tl.trans(dhd), sw_drop, acc=acc_dad)

        dg_dt = (dy_tot * u * sig * (1.0 + g * (1.0 - sig))).to(elem_ty)
        du_dt = (dy_tot * silu_g).to(elem_ty)
        if WRITE_BF16_DGU:
            tl.store(dgu_ptr + m64[:, None] * stride_dgu + n_offs[None, :], dg_dt, mask=mn_mask)
            tl.store(dgu_ptr + m64[:, None] * stride_dgu + inter_dim + n_offs[None, :], du_dt, mask=mn_mask)

        dg_masked = tl.where(mn_mask, dg_dt, 0.0).to(elem_ty)
        hg = tl.load(
            hg_ptr + m64[:, None] * stride_hg + r_offs[None, :],
            mask=m_mask[:, None] & rg_mask[None, :],
            other=0.0,
        )
        acc_dbg = tl.dot(tl.trans(dg_masked), hg, acc=acc_dbg)
        mg = nvfp4_emit_2d_tile_128x64(
            dg_masked.to(tl.float32),
            m_mask,
            off_m,
            off_n,
            total_k,
            out_q_ptr,
            out_sf_ptr,
            s_glob,
            inv_s_glob,
            K_SF_PAD,
        )

        du_masked = tl.where(mn_mask, du_dt, 0.0).to(elem_ty)
        hu = tl.load(
            hu_ptr + m64[:, None] * stride_hu + r_offs[None, :],
            mask=m_mask[:, None] & ru_mask[None, :],
            other=0.0,
        )
        acc_dbu = tl.dot(tl.trans(du_masked), hu, acc=acc_dbu)
        mu = nvfp4_emit_2d_tile_128x64(
            du_masked.to(tl.float32),
            m_mask,
            off_m,
            inter_dim + off_n,
            total_k,
            out_q_ptr,
            out_sf_ptr,
            s_glob,
            inv_s_glob,
            K_SF_PAD,
        )
        cta_max = tl.maximum(cta_max, tl.maximum(mg, mu))

    cta_max_safe = tl.where((cta_max == cta_max) & (cta_max < 1e30), cta_max, 0.0)
    cta_max_i32 = cta_max_safe.to(tl.int32, bitcast=True)
    if cta_max_i32 > tl.load(ring_ptr + write_idx, cache_modifier=".cg"):
        tl.atomic_max(ring_ptr + write_idx, cta_max_i32)

    acc_dbg = acc_dbg * s_g
    acc_dbu = acc_dbu * s_u
    rn_d_mask = rd_mask[:, None] & n_mask[None, :]
    nr_g_mask = n_mask[:, None] & rg_mask[None, :]
    nr_u_mask = n_mask[:, None] & ru_mask[None, :]
    n64 = n_offs.to(tl.int64)
    r64 = r_offs.to(tl.int64)
    if SPLIT_M == 1:
        if ACCUM_GRADS:
            acc_dad = (
                tl.load(dad_ptr + r64[:, None] * stride_dad + n_offs[None, :], mask=rn_d_mask, other=0.0).to(tl.float32)
                + acc_dad
            )
            acc_dbg = (
                tl.load(dbg_ptr + n64[:, None] * stride_dbg + r_offs[None, :], mask=nr_g_mask, other=0.0).to(tl.float32)
                + acc_dbg
            )
            acc_dbu = (
                tl.load(dbu_ptr + n64[:, None] * stride_dbu + r_offs[None, :], mask=nr_u_mask, other=0.0).to(tl.float32)
                + acc_dbu
            )
        tl.store(
            dad_ptr + r64[:, None] * stride_dad + n_offs[None, :],
            acc_dad.to(dad_ptr.dtype.element_ty),
            mask=rn_d_mask,
        )
        tl.store(
            dbg_ptr + n64[:, None] * stride_dbg + r_offs[None, :],
            acc_dbg.to(dbg_ptr.dtype.element_ty),
            mask=nr_g_mask,
        )
        tl.store(
            dbu_ptr + n64[:, None] * stride_dbu + r_offs[None, :],
            acc_dbu.to(dbu_ptr.dtype.element_ty),
            mask=nr_u_mask,
        )
    else:
        ps = pid_s.to(tl.int64)
        tl.store(
            dad_ptr + ps * (r_d * inter_dim) + r64[:, None] * inter_dim + n_offs[None, :],
            acc_dad,
            mask=rn_d_mask,
        )
        tl.store(
            dbg_ptr + ps * (inter_dim * r_g) + n64[:, None] * r_g + r_offs[None, :],
            acc_dbg,
            mask=nr_g_mask,
        )
        tl.store(
            dbu_ptr + ps * (inter_dim * r_u) + n64[:, None] * r_u + r_offs[None, :],
            acc_dbu,
            mask=nr_u_mask,
        )


def can_fused_swiglu_lora_bwd_tensors(
    gate_up: torch.Tensor,
    d_swiglu: torch.Tensor,
    d_h_d: torch.Tensor,
    a_d: torch.Tensor,
    h_g: torch.Tensor | None,
    h_u: torch.Tensor | None,
    nvfp4_plan: Nvfp4DelayedPrequantPlan | None,
    *,
    d_gate_up_out: torch.Tensor | None = None,
    dad_out: torch.Tensor | None = None,
    dbg_out: torch.Tensor | None = None,
    dbu_out: torch.Tensor | None = None,
) -> bool:
    """Single source of truth for ``fused_swiglu_lora_bwd_nvfp4`` CUDA kernel eligibility."""
    if nvfp4_plan is None or h_g is None or h_u is None or not d_swiglu.is_cuda:
        return False
    rows, inter = d_swiglu.shape
    r_d = int(a_d.shape[0])
    r_g = int(h_g.shape[1])
    r_u = int(h_u.shape[1])
    dt = d_swiglu.dtype
    is_b32 = gate_up.dtype == torch.uint8
    if is_b32:
        gu_ok = (
            inter % 128 == 0
            and gate_up.ndim == 2
            and gate_up.shape[0] == rows
            and gate_up.shape[1] == b32_int4_packed_row_bytes(inter)
            and gate_up.stride(1) == 1
        )
    else:
        gu_ok = gate_up.dtype == dt and gate_up.ndim == 2 and gate_up.shape == (rows, 2 * inter) and gate_up.stride(1) == 1
    return (
        gu_ok
        and dt in (torch.bfloat16, torch.float16)
        and d_h_d.dtype == dt
        and a_d.dtype == dt
        and h_g.dtype == dt
        and h_u.dtype == dt
        and (d_gate_up_out is None or (d_gate_up_out.dtype == dt and d_gate_up_out.stride(1) == 1))
        and d_swiglu.stride(1) == 1
        and d_h_d.stride(1) == 1
        and a_d.stride(1) == 1
        and h_g.stride(1) == 1
        and h_u.stride(1) == 1
        and (dad_out is None or dad_out.stride(1) == 1)
        and (dbg_out is None or dbg_out.stride(1) == 1)
        and (dbu_out is None or dbu_out.stride(1) == 1)
        and rows >= 16
        and rows % 16 == 0
        and inter >= 64
        and inter % 64 == 0
        and 1 <= max(r_d, r_g, r_u) <= 128
    )


def fused_swiglu_lora_bwd_nvfp4(
    gate_up: torch.Tensor,
    d_swiglu: torch.Tensor,
    d_h_d: torch.Tensor,
    a_d: torch.Tensor,
    h_g: torch.Tensor,
    h_u: torch.Tensor,
    nvfp4_plan: Nvfp4DelayedPrequantPlan | None,
    *,
    s_g: float = 1.0,
    s_u: float = 1.0,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    d_gate_up_out: torch.Tensor | None = None,
    dad_out: torch.Tensor | None = None,
    dbg_out: torch.Tensor | None = None,
    dbu_out: torch.Tensor | None = None,
    accum_grads: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass column-stationary SwiGLU + LoRA-A ``dX`` + ``dA_d, dB_g, dB_u`` + 2D NVFP4 ``d_gate_up`` backward.

    Accepts either dense BF16/FP16 ``gate_up [M, 2*I]`` or packed Block-32 INT4 ``uint8`` tiles. When
    ``d_gate_up_out is None`` (paired with Backward-N ``NVFP4-W_aug``), neither BF16 ``d_gate_up`` nor BF16
    ``sw_drop`` ever touches HBM.
    """
    rows, inter = d_swiglu.shape
    r_d = int(a_d.shape[0])
    r_g = int(h_g.shape[1])
    r_u = int(h_u.shape[1])
    dev = d_swiglu.device
    dt = d_swiglu.dtype
    dad_dst = dad_out if dad_out is not None else torch.empty((r_d, inter), device=dev, dtype=a_d.dtype)
    dbg_dst = dbg_out if dbg_out is not None else torch.empty((inter, r_g), device=dev, dtype=dt)
    dbu_dst = dbu_out if dbu_out is not None else torch.empty((inter, r_u), device=dev, dtype=dt)
    if rows == 0:
        if not accum_grads:
            dad_dst.zero_()
            dbg_dst.zero_()
            dbu_dst.zero_()
        return dad_dst, dbg_dst, dbu_dst

    is_b32 = gate_up.dtype == torch.uint8
    has_drop = drop_p > 0.0
    write_bf16_dgu = d_gate_up_out is not None
    if can_fused_swiglu_lora_bwd_tensors(
        gate_up,
        d_swiglu,
        d_h_d,
        a_d,
        h_g,
        h_u,
        nvfp4_plan,
        d_gate_up_out=d_gate_up_out,
        dad_out=dad_dst,
        dbg_out=dbg_dst,
        dbu_out=dbu_dst,
    ):
        assert nvfp4_plan is not None
        if is_b32:
            gu_q, gu_s = _b32_int4_row_views(gate_up, rows, inter, device=dev)
        else:
            gu_q, gu_s = gate_up, gate_up
        r_pad = max(16, triton.next_power_of_2(max(r_d, r_g, r_u)))
        bm, bn = 128, 64
        split_m = 4 if rows >= 2048 else (2 if rows >= 512 else 1)
        seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, dev)
        dgu_arg = d_gate_up_out if write_bf16_dgu else d_swiglu
        assert dgu_arg is not None
        if split_m > 1:
            part_dad = torch.empty((split_m, r_d, inter), device=dev, dtype=torch.float32)
            part_dbg = torch.empty((split_m, inter, r_g), device=dev, dtype=torch.float32)
            part_dbu = torch.empty((split_m, inter, r_u), device=dev, dtype=torch.float32)
            dad_ptr_arg, dbg_ptr_arg, dbu_ptr_arg = part_dad, part_dbg, part_dbu
        else:
            part_dad = part_dbg = part_dbu = None
            dad_ptr_arg, dbg_ptr_arg, dbu_ptr_arg = dad_dst, dbg_dst, dbu_dst
        _fused_swiglu_lora_bwd_nvfp4_kernel[(inter // bn, split_m)](
            gu_q,
            gu_s,
            d_swiglu,
            d_h_d,
            a_d,
            h_g,
            h_u,
            dgu_arg,
            dad_ptr_arg,
            dbg_ptr_arg,
            dbu_ptr_arg,
            nvfp4_plan.out_q,
            nvfp4_plan.out_sf,
            nvfp4_plan.ring,
            nvfp4_plan.s_glob_buf,
            nvfp4_plan.step_ptr,
            seed_ptr,
            rows,
            r_d,
            r_g,
            r_u,
            inter,
            r_pad,
            gu_q.stride(0),
            gu_s.stride(0),
            d_swiglu.stride(0),
            d_h_d.stride(0),
            a_d.stride(0),
            h_g.stride(0),
            h_u.stride(0),
            dgu_arg.stride(0),
            dad_dst.stride(0),
            dbg_dst.stride(0),
            dbu_dst.stride(0),
            int(base_row),
            drop_threshold_u16(drop_p) if has_drop else 0,
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            seed_i,
            float(s_g),
            float(s_u),
            HAS_SEED_PTR=has_seed_ptr,
            HAS_DROP=has_drop,
            INPUT_B32_INT4=is_b32,
            WRITE_BF16_DGU=write_bf16_dgu,
            ACCUM_GRADS=accum_grads,
            HEADROOM=float(nvfp4_plan.headroom),
            K_SF_PAD=int(nvfp4_plan.k_sf_pad),
            BM=bm,
            BN=bn,
            SPLIT_M=split_m,
            num_warps=8,
            # Pipelining four dots exceeds SM100 shared memory at padded ranks 64 and 128.
            num_stages=1 if r_pad >= 64 else 3,
        )
        if part_dad is not None:
            assert part_dbg is not None and part_dbu is not None
            red_dad = part_dad.sum(dim=0).to(dad_dst.dtype)
            red_dbg = part_dbg.sum(dim=0).to(dbg_dst.dtype)
            red_dbu = part_dbu.sum(dim=0).to(dbu_dst.dtype)
            if accum_grads:
                dad_dst.add_(red_dad)
                dbg_dst.add_(red_dbg)
                dbu_dst.add_(red_dbu)
            else:
                dad_dst.copy_(red_dad)
                dbg_dst.copy_(red_dbg)
                dbu_dst.copy_(red_dbu)
        return dad_dst, dbg_dst, dbu_dst

    if nvfp4_plan is not None:
        raise ValueError(
            "fused_swiglu_lora_bwd_nvfp4 received a non-None nvfp4_plan with ineligible inputs; "
            "refusing to return without populating the prequantized NVFP4 plan"
        )

    # Exact CPU / fallback reference matching BF16 & B32-INT4 semantics.
    if is_b32:
        gu_q, gu_s = _b32_int4_row_views(gate_up, rows, inter)
        n_g32 = inter // _B32_INT4_GROUP
        pk_g = gu_q[:, : inter // 2].reshape(rows, n_g32, 16)
        pk_u = gu_q[:, inter // 2 :].reshape(rows, n_g32, 16)
        sg = gu_s[:, :n_g32].float().unsqueeze(-1)
        su = gu_s[:, n_g32:].float().unsqueeze(-1)
        g_e = ((pk_g & 0x0F).to(torch.int32) - 8).float() * sg
        g_o = ((pk_g >> 4).to(torch.int32) - 8).float() * sg
        u_e = ((pk_u & 0x0F).to(torch.int32) - 8).float() * su
        u_o = ((pk_u >> 4).to(torch.int32) - 8).float() * su
        g = torch.stack((g_e, g_o), dim=-1).reshape(rows, inter)
        u = torch.stack((u_e, u_o), dim=-1).reshape(rows, inter)
    else:
        g = gate_up[:, :inter].float()
        u = gate_up[:, inter:].float()
    dy_tot = d_swiglu.clone()
    fused_add_dropout_mm_(dy_tot, d_h_d, a_d, drop_p, drop_seed, base_row=base_row)
    dy_f = dy_tot.float()
    sig = torch.sigmoid(g)
    silu_g = g * sig
    sw = (silu_g * u).to(dt)
    if has_drop:
        sw = stateless_dropout(sw, drop_p, drop_seed, base_row=base_row)
    dg = (dy_f * u * sig * (1.0 + g * (1.0 - sig))).to(dt)
    du = (dy_f * silu_g).to(dt)
    if d_gate_up_out is not None:
        d_gate_up_out[:, :inter].copy_(dg)
        d_gate_up_out[:, inter:].copy_(du)
    dad_v = torch.mm(d_h_d.float().t(), sw.float()).to(dad_dst.dtype)
    dbg_v = (torch.mm(dg.float().t(), h_g.float()) * float(s_g)).to(dbg_dst.dtype)
    dbu_v = (torch.mm(du.float().t(), h_u.float()) * float(s_u)).to(dbu_dst.dtype)
    if accum_grads:
        dad_dst.add_(dad_v)
        dbg_dst.add_(dbg_v)
        dbu_dst.add_(dbu_v)
    else:
        dad_dst.copy_(dad_v)
        dbg_dst.copy_(dbg_v)
        dbu_dst.copy_(dbu_v)
    return dad_dst, dbg_dst, dbu_dst

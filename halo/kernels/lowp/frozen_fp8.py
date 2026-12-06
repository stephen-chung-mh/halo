"""Cross-family frozen-base E4M3 FP8 matmul for LoRA fine-tuning (DeepGEMM SM100 + Hopper ``_scaled_mm``).

Quantizes immutable frozen base weights once per dual-side version key while keeping all trainable LoRA adapters,
gradients, optimizer masters, norms, attention, and output heads in reference precision."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef

from halo.env import env_int, env_str
from halo.kernels.lowp.quantization import E4M3_MAX
from halo.kernels.masked_lora import (
    drop_threshold_u16,
    fmix32,
    fmix32_pair_keep_2d,
    fmix32_pair_keep_row,
    resolve_seed_u32,
    split_drop_seed,
)

__all__ = [
    "FrozenFP8Weight",
    "apply_frozen_fp8_to_peft_model",
    "cast_1x128_packed_ue8m0",
    "cast_rowwise_fp8",
    "frozen_fp8_backend",
    "frozen_fp8_min_m",
    "frozen_fp8_mm_nn",
    "frozen_fp8_mm_nn_prequant_rowwise",
    "frozen_fp8_mm_nt",
    "frozen_fp8_mm_nt_prequant",
    "frozen_fp8_mm_nt_prequant_rowwise",
    "frozen_fp8_mode",
    "frozen_weight_version_key",
    "fused_attn_sigmoid_gate_fp8_fwd",
    "fused_post_norm_res_pre_norm_fp8_fwd",
    "fused_swiglu_fwd_fp8_drop",
    "pack_frozen_weight_fp8",
    "rowwise_fp8_from_amax_and_drop",
]

_VALID_MODES = frozenset({"off", "bwd", "all"})
_sm_cap_cache: dict[int, tuple[int, int]] = {}
_deepgemm_dense_cache: list = []


def frozen_fp8_mode() -> str:
    """Return validated frozen-base FP8 mode (``'off'``, ``'bwd'``, or ``'all'``)."""
    raw = env_str("HALO_MUSE_GLIMMER_FROZEN_FP8", "off").strip().lower()
    if raw in ("0", "false", "no", "none", ""):
        return "off"
    if raw not in _VALID_MODES:
        raise ValueError(f"HALO_MUSE_GLIMMER_FROZEN_FP8 must be one of {sorted(_VALID_MODES)}, got {raw!r}")
    return raw


def frozen_fp8_min_m(default: int = 2048) -> int:
    """Return minimum row count ``M`` before frozen-base FP8 GEMMs activate (``0`` = auto ``default``)."""
    val = env_int("HALO_MUSE_GLIMMER_FROZEN_FP8_MIN_M", 0)
    if val == 0:
        return default
    if val < 128:
        raise ValueError(f"HALO_MUSE_GLIMMER_FROZEN_FP8_MIN_M must be 0 (auto) or >= 128, got {val}")
    return val


def _device_sm(device: torch.device) -> tuple[int, int]:
    if device.type != "cuda":
        return (0, 0)
    idx = device.index or 0
    cap = _sm_cap_cache.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(device)
        _sm_cap_cache[idx] = cap
    return cap


def _deep_gemm_dense():
    """Return ``deep_gemm`` module if dense ``fp8_gemm_nt`` and ``fp8_gemm_nn`` are installed, else ``None``."""
    if not _deepgemm_dense_cache:
        try:
            import deep_gemm  # noqa: PLC0415

            ok = (
                hasattr(deep_gemm, "fp8_gemm_nt")
                and hasattr(deep_gemm, "fp8_gemm_nn")
                and hasattr(deep_gemm, "transform_sf_into_required_layout")
            )
            _deepgemm_dense_cache.append(deep_gemm if ok else None)
        except ModuleNotFoundError:
            _deepgemm_dense_cache.append(None)
    return _deepgemm_dense_cache[0]


def frozen_fp8_backend(device: torch.device) -> str | None:
    """Select active FP8 backend for ``device``: ``'deepgemm'``, ``'scaled_mm'``, or ``None``."""
    major, _ = _device_sm(device)
    if major == 10 and _deep_gemm_dense() is not None:
        return "deepgemm"
    if major >= 9 and hasattr(torch, "_scaled_mm"):
        return "scaled_mm"
    return None


@triton.jit
def _ue8m0_exp_and_inv(amax, FLOOR: tl.constexpr, FMAX: tl.constexpr):
    bits = tl.math.div_rn(tl.maximum(amax, FLOOR), FMAX).to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    inv = ((254 - exp) << 23).to(tl.float32, bitcast=True)
    return exp, inv


@triton.jit
def _cast_1x128_packed_ue8m0_kernel(
    x_ptr,
    q_ptr,
    sf_i32_ptr,
    rows,
    k,
    x_stride,
    sf_stride_m,
    sf_stride_g,
    ROWS: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Quantize 4 adjacent 128-col blocks to FP8 and emit TMA-aligned packed int32 UE8M0 scales in one pass."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = r < rows
    r64 = r.to(tl.int64)
    g = tl.program_id(1)
    base_c = g * 512
    offs = tl.arange(0, 128)
    packed = tl.zeros((ROWS,), dtype=tl.int32)
    for j in tl.static_range(4):
        c = base_c + j * 128 + offs
        mask = rmask[:, None] & (c < k)[None, :]
        x = tl.load(x_ptr + r64[:, None] * x_stride + c[None, :], mask=mask, other=0.0).to(tl.float32)
        exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(x), axis=1), FLOOR, FMAX)
        q = (x * inv[:, None]).to(tl.float8e4nv)
        tl.store(q_ptr + r64[:, None] * k + c[None, :], q, mask=mask)
        valid_blk = base_c + j * 128 < k
        packed = packed | tl.where(valid_blk, (exp & 0xFF) << (8 * j), 0)
    tl.store(sf_i32_ptr + r64 * sf_stride_m + g.to(tl.int64) * sf_stride_g, packed, mask=rmask)


@triton.jit
def _cast_128x128_weight_kernel(
    w_ptr, q_ptr, sf_ptr, n, k, s_n, s_k, TILE: tl.constexpr, FLOOR: tl.constexpr, FMAX: tl.constexpr
):
    rn = tl.program_id(0) * TILE + tl.arange(0, TILE)
    rk = tl.program_id(1) * TILE + tl.arange(0, TILE)
    mask = (rn < n)[:, None] & (rk < k)[None, :]
    w = tl.load(w_ptr + rn[:, None].to(tl.int64) * s_n + rk[None, :].to(tl.int64) * s_k, mask=mask, other=0.0).to(
        tl.float32
    )
    exp, inv = _ue8m0_exp_and_inv(tl.max(tl.max(tl.abs(w), axis=1), axis=0), FLOOR, FMAX)
    q = (w * inv).to(tl.float8e4nv)
    tl.store(q_ptr + rn[:, None].to(tl.int64) * k + rk[None, :], q, mask=mask)
    scale = (exp << 23).to(tl.float32, bitcast=True)
    tl.store(sf_ptr + tl.program_id(0).to(tl.int64) * tl.num_programs(1) + tl.program_id(1), scale)


@triton.jit
def _cast_rowwise_fp8_1pass_kernel(x_ptr, q_ptr, s_ptr, k, x_stride, BLOCK: tl.constexpr, FMAX: tl.constexpr):
    """Single-pass in-register rowwise E4M3 quantization for widths ``K <= 8192`` (cuts HBM traffic 5 -> 3 B/elem)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < k
    v = tl.load(x_ptr + row * x_stride + cols, mask=m, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=0)
    scale = tl.where(amax > 0.0, amax / FMAX, 1.0)
    inv = tl.where(amax > 0.0, FMAX / amax, 1.0)
    tl.store(q_ptr + row * k + cols, (v * inv).to(tl.float8e4nv), mask=m)
    tl.store(s_ptr + row, scale)


@triton.jit
def _cast_rowwise_fp8_kernel(x_ptr, q_ptr, s_ptr, k, x_stride, BLOCK: tl.constexpr, FMAX: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    amax = 0.0
    for c0 in range(0, k, BLOCK):
        cols = c0 + offs
        m = cols < k
        v = tl.load(x_ptr + row * x_stride + cols, mask=m, other=0.0, eviction_policy="evict_last").to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    scale = tl.where(amax > 0.0, amax / FMAX, 1.0)
    inv = tl.where(amax > 0.0, FMAX / amax, 1.0)
    for c0 in range(0, k, BLOCK):
        cols = c0 + offs
        m = cols < k
        v = tl.load(x_ptr + row * x_stride + cols, mask=m, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(q_ptr + row * k + cols, (v * inv).to(tl.float8e4nv), mask=m)
    tl.store(s_ptr + row, scale)


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _rowwise_fp8_from_amax_and_drop_kernel(
    x_ptr,
    amax_i32_ptr,
    q_ptr,
    s_ptr,
    seed_ptr,
    x_stride,
    k,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    HAS_DROP: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    FMAX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-pass rowwise E4M3 quantization from producer-computed ``amax_i32`` + optional in-place ``fmix32`` drop."""
    row = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c0 = c_blk * BLOCK
    cols = c0 + tl.arange(0, BLOCK)
    m = cols < k
    amax = tl.load(amax_i32_ptr + row).to(tl.float32, bitcast=True)
    scale = tl.where(amax > 0.0, amax / FMAX, 1.0)
    inv = tl.where(amax > 0.0, FMAX / amax, 1.0)
    if c_blk == 0:
        tl.store(s_ptr + row, scale)
    v = tl.load(x_ptr + row * x_stride + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(q_ptr + row * k + cols, (v * inv).to(tl.float8e4nv), mask=m)
    if HAS_DROP:
        seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        keep = fmix32_pair_keep_row(base_row + row, c0, k, seed_u32, thresh_u16.to(tl.uint32), BLOCK, EVEN_WIDTH)
        dropped = tl.where(keep, v * drop_scale, 0.0).to(x_ptr.dtype.element_ty)
        tl.store(x_ptr + row * x_stride + cols, dropped, mask=m)


@triton.jit
def _col_amax_partial_kernel(w_ptr, part_ptr, n, k, s_n, s_k, BN: tl.constexpr, BK: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rk = tl.program_id(1) * BK + tl.arange(0, BK)
    m = (rn < n)[:, None] & (rk < k)[None, :]
    w = tl.load(w_ptr + rn[:, None].to(tl.int64) * s_n + rk[None, :].to(tl.int64) * s_k, mask=m, other=0.0).to(
        tl.float32
    )
    tl.store(part_ptr + tl.program_id(0).to(tl.int64) * k + rk, tl.max(tl.abs(w), axis=0), mask=rk < k)


@triton.jit
def _cast_colwise_transposed_kernel(
    w_ptr, s_ptr, q_t_ptr, n, k, s_n, s_k, BN: tl.constexpr, BK: tl.constexpr, FMAX: tl.constexpr
):
    """Read BF16 ``[N, K]`` in coalesced tiles and write column-scaled ``[K, N]`` FP8 without a BF16 transpose copy."""
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rk = tl.program_id(1) * BK + tl.arange(0, BK)
    m = (rn < n)[:, None] & (rk < k)[None, :]
    w = tl.load(w_ptr + rn[:, None].to(tl.int64) * s_n + rk[None, :].to(tl.int64) * s_k, mask=m, other=0.0).to(
        tl.float32
    )
    scale = tl.load(s_ptr + rk, mask=rk < k, other=1.0)
    inv = tl.where(scale > 0.0, 1.0 / scale, 1.0)
    q = (w * inv[None, :]).to(tl.float8e4nv)
    q_t = tl.trans(q)
    tl.store(
        q_t_ptr + rk[:, None].to(tl.int64) * n + rn[None, :],
        q_t,
        mask=(rk < k)[:, None] & (rn < n)[None, :],
    )


def cast_1x128_packed_ue8m0(x: torch.Tensor, *, floor: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x [M, K]`` (``K % 128 == 0``) to E4M3 and MN-major packed int32 UE8M0 scales."""
    m, k = x.shape
    nb = k // 128
    ng = triton.cdiv(nb, 4)
    m_aligned = (m + 3) // 4 * 4
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    sf_full = torch.empty((ng, m_aligned), device=x.device, dtype=torch.int32)
    if m_aligned != m:
        sf_full[:, m:].zero_()
    sf = sf_full.t()[:m, :]
    grid = (triton.cdiv(m, 16), ng)
    _cast_1x128_packed_ue8m0_kernel[grid](
        x,
        q,
        sf,
        m,
        k,
        x.stride(0),
        sf.stride(0),
        sf.stride(1),
        ROWS=16,
        FLOOR=floor,
        FMAX=E4M3_MAX,
        num_warps=4,
    )
    return q, sf


def cast_rowwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x [M, K]`` to rowwise E4M3 and ``[M, 1]`` fp32 scales (1-pass for ``K <= 8192``, wide L2-hot above)."""
    m, k = x.shape
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    if k <= 8192:
        blk = 2048 if k <= 2048 else (4096 if k <= 4096 else 8192)
        _cast_rowwise_fp8_1pass_kernel[(m,)](x, q, s, k, x.stride(0), BLOCK=blk, FMAX=E4M3_MAX, num_warps=8)
    else:
        warps = 16 if k >= 16384 else 8
        _cast_rowwise_fp8_kernel[(m,)](x, q, s, k, x.stride(0), BLOCK=8192, FMAX=E4M3_MAX, num_warps=warps)
    return q, s


def rowwise_fp8_from_amax_and_drop(
    x: torch.Tensor,
    amax_i32: torch.Tensor,
    *,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Emit rowwise FP8 ``(q, s)`` from producer-accumulated ``amax_i32 [M]`` and drop ``x`` in place in one pass."""
    m, k = x.shape
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    has_drop = drop_p > 0.0
    seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, x.device)
    blk = 1024
    grid = (m, triton.cdiv(k, blk))
    _rowwise_fp8_from_amax_and_drop_kernel[grid](
        x,
        amax_i32,
        q,
        s,
        seed_ptr,
        x.stride(0),
        k,
        int(base_row),
        drop_threshold_u16(drop_p) if has_drop else 0,
        float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
        seed_i,
        HAS_SEED_PTR=has_seed_ptr,
        HAS_DROP=has_drop,
        EVEN_WIDTH=(k % 2 == 0),
        FMAX=E4M3_MAX,
        BLOCK=blk,
        num_warps=4,
    )
    return q, s


def _cast_colwise_transposed_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 ``w [N, K]`` column-wise into ``q_kn [K, N]`` E4M3 and ``[1, K]`` fp32 scales."""
    n, k = w.shape
    grid_n = triton.cdiv(n, 64)
    grid_k = triton.cdiv(k, 64)
    part = torch.empty((grid_n, k), device=w.device, dtype=torch.float32)
    _col_amax_partial_kernel[(grid_n, grid_k)](w, part, n, k, w.stride(0), w.stride(1), BN=64, BK=64, num_warps=4)
    amax = part.amax(dim=0)
    scales = torch.where(amax > 0.0, amax / E4M3_MAX, 1.0)
    del part, amax
    q_kn = torch.empty((k, n), device=w.device, dtype=torch.float8_e4m3fn)
    _cast_colwise_transposed_kernel[(grid_n, grid_k)](
        w, scales, q_kn, n, k, w.stride(0), w.stride(1), BN=64, BK=64, FMAX=E4M3_MAX, num_warps=4
    )
    return q_kn, scales.unsqueeze(0)


@dataclass(frozen=True)
class FrozenFP8Weight:
    """Cached FP8 representation of one immutable ``[N, K]`` frozen base weight."""

    backend: str
    data_nt: torch.Tensor | None
    sf_nt: torch.Tensor | None
    data_nn: torch.Tensor | None
    sf_nn: torch.Tensor | None
    n: int
    k: int
    version_key: tuple


def _tensor_version_stamp(tensor: torch.Tensor) -> tuple:
    """Identity + storage-lifetime + version stamp safe for inference tensors and same-address storage rebinds."""
    if tensor.is_inference():
        return (object(),)
    storage = tensor.untyped_storage()
    return (StorageWeakRef(storage), storage.data_ptr(), tensor.storage_offset(), int(tensor._version))


def frozen_weight_version_key(weight: torch.Tensor, sources: tuple[torch.Tensor, ...] = ()) -> tuple:
    """Dual-side cache key watching storage identity, address, and version on target and source tensors."""
    return (
        weight.device,
        weight.dtype,
        tuple(weight.shape),
        tuple(weight.stride()),
        _tensor_version_stamp(weight),
        tuple(_tensor_version_stamp(s) for s in sources),
    )


def _is_eligible_weight(w: torch.Tensor, backend: str | None) -> bool:
    if (
        backend is None
        or type(w.data) is not torch.Tensor
        or not w.is_cuda
        or w.dtype != torch.bfloat16
        or w.ndim != 2
        or w.requires_grad
    ):
        return False
    n, k = w.shape
    align = 128 if backend == "deepgemm" else 16
    return n >= align and k >= align and (n % align == 0) and (k % align == 0)


def pack_frozen_weight_fp8(
    weight: torch.Tensor,
    *,
    sources: tuple[torch.Tensor, ...] = (),
    need_fwd: bool = True,
    need_bwd: bool = True,
) -> FrozenFP8Weight | None:
    """Quantize an immutable ``[N, K]`` BF16 weight once for cached FP8 forward and/or input-adjoint GEMMs."""
    backend = frozen_fp8_backend(weight.device)
    if not _is_eligible_weight(weight, backend):
        return None
    n, k = weight.shape
    vkey = frozen_weight_version_key(weight, sources)
    if backend == "deepgemm":
        dg = _deep_gemm_dense()
        wq = torch.empty((n, k), device=weight.device, dtype=torch.float8_e4m3fn)
        sf_f32 = torch.empty((n // 128, k // 128), device=weight.device, dtype=torch.float32)
        _cast_128x128_weight_kernel[(n // 128, k // 128)](
            weight,
            wq,
            sf_f32,
            n,
            k,
            weight.stride(0),
            weight.stride(1),
            TILE=128,
            FLOOR=1e-12,
            FMAX=E4M3_MAX,
            num_warps=4,
        )
        sf_nt = (
            dg.transform_sf_into_required_layout(sf_f32, mn=n, k=k, recipe=(1, 128, 128), is_sfa=False)
            if need_fwd
            else None
        )
        sf_nn = (
            dg.transform_sf_into_required_layout(
                sf_f32.t().contiguous(), mn=k, k=n, recipe=(1, 128, 128), is_sfa=False
            ).t()
            if need_bwd
            else None
        )
        return FrozenFP8Weight(
            backend="deepgemm",
            data_nt=(wq if need_fwd else None),
            sf_nt=sf_nt,
            data_nn=(wq if need_bwd else None),
            sf_nn=sf_nn,
            n=n,
            k=k,
            version_key=vkey,
        )
    data_nt = sf_nt = data_nn = sf_nn = None
    if need_fwd:
        wq_nt, ws_nt = cast_rowwise_fp8(weight)
        data_nt, sf_nt = wq_nt, ws_nt.t().contiguous()
    if need_bwd:
        data_nn, sf_nn = _cast_colwise_transposed_fp8(weight)
    return FrozenFP8Weight(
        backend="scaled_mm",
        data_nt=data_nt,
        sf_nt=sf_nt,
        data_nn=data_nn,
        sf_nn=sf_nn,
        n=n,
        k=k,
        version_key=vkey,
    )


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _swiglu_fwd_fp8_drop_kernel(
    gu_ptr,
    sw_drop_ptr,
    q_ptr,
    sf_i32_ptr,
    seed_ptr,
    rows,
    inter_dim,
    stride_gu,
    stride_sw,
    sf_stride_m,
    sf_stride_g,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    HAS_DROP: tl.constexpr,
    ROWS: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Single-pass ``silu(g)*u`` emitting bit-exact ``1x128`` UE8M0 FP8 and ``fmix32``-dropped BF16 from registers."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = r < rows
    r64 = r.to(tl.int64)
    g = tl.program_id(1)
    base_c = g * 512
    offs = tl.arange(0, 128)
    packed = tl.zeros((ROWS,), dtype=tl.int32)
    out_dt = sw_drop_ptr.dtype.element_ty
    thr_u32 = thresh_u16.to(tl.uint32)
    seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR) if HAS_DROP else tl.full((), 0, tl.uint32)
    rm_u32 = (base_row + r).to(tl.uint32)
    for j in tl.static_range(4):
        c0 = base_c + j * 128
        c = c0 + offs
        mask = rmask[:, None] & (c < inter_dim)[None, :]
        gv = tl.load(gu_ptr + r64[:, None] * stride_gu + c[None, :], mask=mask, other=0.0).to(tl.float32)
        uv = tl.load(gu_ptr + r64[:, None] * stride_gu + inter_dim + c[None, :], mask=mask, other=0.0).to(tl.float32)
        sw_bf = ((gv * tl.sigmoid(gv)) * uv).to(out_dt)
        sw_f32 = sw_bf.to(tl.float32)
        exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(sw_f32), axis=1), FLOOR, FMAX)
        q = (sw_f32 * inv[:, None]).to(tl.float8e4nv)
        tl.store(q_ptr + r64[:, None] * inter_dim + c[None, :], q, mask=mask)
        valid_blk = c0 < inter_dim
        packed = packed | tl.where(valid_blk, (exp & 0xFF) << (8 * j), 0)
        if HAS_DROP:
            keep = fmix32_pair_keep_2d(rm_u32, c0, inter_dim, seed_u32, thr_u32, 128, True)
            sw_out = tl.where(keep, sw_f32 * drop_scale, 0.0).to(out_dt)
            tl.store(sw_drop_ptr + r64[:, None] * stride_sw + c[None, :], sw_out, mask=mask)
        else:
            tl.store(sw_drop_ptr + r64[:, None] * stride_sw + c[None, :], sw_bf, mask=mask)
    tl.store(sf_i32_ptr + r64 * sf_stride_m + g.to(tl.int64) * sf_stride_g, packed, mask=rmask)


def fused_swiglu_fwd_fp8_drop(
    gate_up: torch.Tensor,
    *,
    sw_out: torch.Tensor | None = None,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    floor: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``sw = silu(gate)*up`` once, emitting ``(sw_drop, q_fp8, sf_ue8m0)`` directly from registers."""
    rows, two_i = gate_up.shape
    inter = two_i // 2
    ng = triton.cdiv(inter // 128, 4)
    m_aligned = (rows + 3) // 4 * 4
    sw_drop = (
        sw_out[:rows]
        if (sw_out is not None and sw_out.shape[0] >= rows and sw_out.shape[1] == inter)
        else torch.empty((rows, inter), device=gate_up.device, dtype=gate_up.dtype)
    )
    q = torch.empty((rows, inter), device=gate_up.device, dtype=torch.float8_e4m3fn)
    sf_full = torch.empty((ng, m_aligned), device=gate_up.device, dtype=torch.int32)
    if m_aligned != rows:
        sf_full[:, rows:].zero_()
    sf = sf_full.t()[:rows, :]
    has_drop = drop_p > 0.0
    seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, gate_up.device)
    _swiglu_fwd_fp8_drop_kernel[(triton.cdiv(rows, 8), ng)](
        gate_up,
        sw_drop,
        q,
        sf,
        seed_ptr,
        rows,
        inter,
        gate_up.stride(0),
        sw_drop.stride(0),
        sf.stride(0),
        sf.stride(1),
        int(base_row),
        drop_threshold_u16(drop_p),
        float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
        seed_i,
        HAS_SEED_PTR=has_seed_ptr,
        HAS_DROP=has_drop,
        ROWS=8,
        FLOOR=floor,
        FMAX=E4M3_MAX,
        num_warps=4,
    )
    return sw_drop, q, sf


def frozen_fp8_mm_nt_prequant(
    aq: torch.Tensor,
    asf: torch.Tensor,
    w_fp8: FrozenFP8Weight,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute DeepGEMM ``x @ W^T`` directly from caller-quantized ``(aq, asf)`` (``1x128`` packed UE8M0)."""
    dg = _deep_gemm_dense()
    assert dg is not None and w_fp8.data_nt is not None and w_fp8.sf_nt is not None
    if aq.shape[0] == 0:
        return out if out is not None else torch.empty((0, w_fp8.n), device=aq.device, dtype=torch.bfloat16)
    direct_out = out is not None and out.is_contiguous() and out.dtype == torch.bfloat16
    dst = out if direct_out else torch.empty((aq.shape[0], w_fp8.n), device=aq.device, dtype=torch.bfloat16)
    dg.fp8_gemm_nt((aq, asf), (w_fp8.data_nt, w_fp8.sf_nt), dst)
    if out is not None and not direct_out:
        out.copy_(dst)
        return out
    return dst


def frozen_fp8_mm_nt_prequant_rowwise(
    aq: torch.Tensor,
    asf: torch.Tensor,
    w_fp8: FrozenFP8Weight,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute Hopper ``torch._scaled_mm`` ``x @ W^T`` directly from caller-quantized rowwise FP8 ``(aq, asf)``."""
    assert w_fp8.backend == "scaled_mm" and w_fp8.data_nt is not None and w_fp8.sf_nt is not None
    if aq.shape[0] == 0:
        return out if out is not None else torch.empty((0, w_fp8.n), device=aq.device, dtype=torch.bfloat16)
    if out is not None and out.is_contiguous() and out.dtype == torch.bfloat16:
        torch._scaled_mm(aq, w_fp8.data_nt.t(), scale_a=asf, scale_b=w_fp8.sf_nt, out_dtype=torch.bfloat16, out=out)
        return out
    res = torch._scaled_mm(aq, w_fp8.data_nt.t(), scale_a=asf, scale_b=w_fp8.sf_nt, out_dtype=torch.bfloat16)
    if out is not None:
        out.copy_(res)
        return out
    return res


def frozen_fp8_mm_nn_prequant_rowwise(
    aq: torch.Tensor,
    asf: torch.Tensor,
    w_fp8: FrozenFP8Weight,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute Hopper ``torch._scaled_mm`` ``dy @ W`` directly from caller-quantized rowwise FP8 ``(aq, asf)``."""
    assert w_fp8.backend == "scaled_mm" and w_fp8.data_nn is not None and w_fp8.sf_nn is not None
    if aq.shape[0] == 0:
        return out if out is not None else torch.empty((0, w_fp8.k), device=aq.device, dtype=torch.bfloat16)
    if out is not None and out.is_contiguous() and out.dtype == torch.bfloat16:
        torch._scaled_mm(aq, w_fp8.data_nn.t(), scale_a=asf, scale_b=w_fp8.sf_nn, out_dtype=torch.bfloat16, out=out)
        return out
    res = torch._scaled_mm(aq, w_fp8.data_nn.t(), scale_a=asf, scale_b=w_fp8.sf_nn, out_dtype=torch.bfloat16)
    if out is not None:
        out.copy_(res)
        return out
    return res


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _post_norm_res_pre_norm_fp8_fwd_1pass(
    res_ptr,
    y_ptr,
    w_post_ptr,
    w_pre_ptr,
    x_mid_ptr,
    q_ptr,
    sf_ptr,
    h_drop_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    seed_ptr,
    stride_row,
    stride_q,
    sf_stride_m,
    sf_stride_g,
    stride_h_drop,
    hidden,
    ng,
    eps_post,
    eps_pre,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_X_MID: tl.constexpr,
    WRITE_DROP: tl.constexpr,
    HAS_DROP: tl.constexpr,
    N_BLKS: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Zero-reshape native-2D ``(N_BLKS, 128)`` sandwich RMSNorm emitting ``1x128`` UE8M0 FP8 and dropped BF16."""
    row = tl.program_id(0).to(tl.int64)
    g = tl.arange(0, N_BLKS)
    cols = g[:, None] * 128 + tl.arange(0, 128)[None, :]
    mask = cols < hidden
    off = row * stride_row + cols
    y = tl.load(y_ptr + off, mask=mask, other=0.0).to(tl.float32)
    rstd_post = tl.rsqrt(tl.sum(y * y) / hidden + eps_post)
    tl.store(rstd_post_ptr + row, rstd_post)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out_dt = x_mid_ptr.dtype.element_ty
    normed = ((y * rstd_post) * (1.0 + w_post)).to(out_dt).to(tl.float32)
    res = tl.load(res_ptr + off, mask=mask, other=0.0).to(tl.float32)
    x_mid_dt = (res + normed).to(out_dt)
    if WRITE_X_MID:
        tl.store(x_mid_ptr + off, x_mid_dt, mask=mask)
    x_mid = x_mid_dt.to(tl.float32)
    rstd_pre = tl.rsqrt(tl.sum(x_mid * x_mid) / hidden + eps_pre)
    tl.store(rstd_pre_ptr + row, rstd_pre)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    h_dt = ((x_mid * rstd_pre) * (1.0 + w_pre)).to(out_dt)
    h_f32 = tl.where(mask, h_dt.to(tl.float32), 0.0)
    amax = tl.max(tl.abs(h_f32), axis=1)
    exp, inv = _ue8m0_exp_and_inv(amax, FLOOR, FMAX)
    q = (h_f32 * inv[:, None]).to(tl.float8e4nv)
    tl.store(q_ptr + row * stride_q + cols, q, mask=mask)
    exp_clean = tl.where(g < (hidden // 128), exp & 0xFF, 0)
    packed = tl.sum(tl.reshape(exp_clean, (N_BLKS // 4, 4)) << (tl.arange(0, 4)[None, :] * 8), axis=1)
    go = tl.arange(0, N_BLKS // 4)
    tl.store(sf_ptr + row * sf_stride_m + go.to(tl.int64) * sf_stride_g, packed, mask=go < ng)
    if WRITE_DROP:
        if HAS_DROP:
            seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
            pidx = ((base_row + row) * (hidden // 2) + g[:, None] * 64 + tl.arange(0, 64)[None, :]).to(tl.uint32)
            hv = fmix32(pidx ^ seed_u32)
            t32 = thresh_u16.to(tl.uint32)
            keep = tl.interleave((hv & 0xFFFF) >= t32, (hv >> 16) >= t32)
            h_drop_dt = tl.where(keep, h_f32 * drop_scale, 0.0).to(h_drop_ptr.dtype.element_ty)
            tl.store(h_drop_ptr + row * stride_h_drop + cols, h_drop_dt, mask=mask)
        else:
            tl.store(h_drop_ptr + row * stride_h_drop + cols, h_dt, mask=mask)


def fused_post_norm_res_pre_norm_fp8_fwd(
    residual: torch.Tensor,
    y: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
    *,
    write_x_mid: bool = True,
    x_mid_out: torch.Tensor | None = None,
    q_out: torch.Tensor | None = None,
    h_next_drop_out: torch.Tensor | None = None,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    floor: float = 1e-4,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(x_mid_or_None, h_q_fp8, h_sf_ue8m0, rstd_post, rstd_pre)`` skipping BF16 ``h_next`` write."""
    rows, hidden = y.shape
    ng = triton.cdiv(hidden // 128, 4)
    m_aligned = (rows + 3) // 4 * 4
    x_mid = (torch.empty_like(y) if x_mid_out is None else x_mid_out) if write_x_mid else y
    q = (
        q_out[:rows]
        if (q_out is not None and q_out.shape[0] >= rows and q_out.shape[1] == hidden)
        else torch.empty((rows, hidden), device=y.device, dtype=torch.float8_e4m3fn)
    )
    sf_full = torch.empty((ng, m_aligned), device=y.device, dtype=torch.int32)
    if m_aligned != rows:
        sf_full[:, rows:].zero_()
    sf = sf_full.t()[:rows, :]
    write_drop = h_next_drop_out is not None
    has_drop = write_drop and drop_p > 0.0
    h_drop = h_next_drop_out if write_drop else y
    rstd_post = torch.empty(rows, device=y.device, dtype=torch.float32)
    rstd_pre = torch.empty(rows, device=y.device, dtype=torch.float32)
    seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, y.device)
    n_blks = max(4, triton.next_power_of_2(triton.cdiv(hidden, 128)))
    _post_norm_res_pre_norm_fp8_fwd_1pass[(rows,)](
        residual,
        y,
        w_post,
        w_pre,
        x_mid,
        q,
        sf,
        h_drop,
        rstd_post,
        rstd_pre,
        seed_ptr,
        y.stride(0),
        q.stride(0),
        sf.stride(0),
        sf.stride(1),
        h_drop.stride(0),
        hidden,
        ng,
        eps_post,
        eps_pre,
        int(base_row),
        drop_threshold_u16(drop_p) if has_drop else 0,
        float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
        seed_i,
        HAS_SEED_PTR=has_seed_ptr,
        WRITE_X_MID=write_x_mid,
        WRITE_DROP=write_drop,
        HAS_DROP=has_drop,
        N_BLKS=n_blks,
        FLOOR=floor,
        FMAX=E4M3_MAX,
        num_warps=8,
    )
    return (x_mid if write_x_mid else None), q, sf, rstd_post, rstd_pre


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _attn_sigmoid_gate_fp8_fwd_kernel(
    attn_ptr,
    gate_in_ptr,
    gate_save_ptr,
    q_ptr,
    sf_ptr,
    drop_out_ptr,
    seed_ptr,
    rows,
    width,
    stride_attn,
    stride_gate_in,
    stride_gate_save,
    stride_q,
    sf_stride_m,
    sf_stride_g,
    stride_drop,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    SAVE_GATE: tl.constexpr,
    WRITE_DROP: tl.constexpr,
    HAS_DROP: tl.constexpr,
    ROWS: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Single-pass ``attn * sigmoid(gate)`` emitting bit-exact ``1x128`` UE8M0 FP8 and ``fmix32``-dropped BF16."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = r < rows
    r64 = r.to(tl.int64)
    g = tl.program_id(1)
    base_c = g * 512
    offs = tl.arange(0, 128)
    packed = tl.zeros((ROWS,), dtype=tl.int32)
    out_dt = attn_ptr.dtype.element_ty
    thr_u32 = thresh_u16.to(tl.uint32)
    seed_u32 = (
        resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        if (WRITE_DROP and HAS_DROP)
        else tl.full((), 0, tl.uint32)
    )
    rm_u32 = (base_row + r).to(tl.uint32)
    for j in tl.static_range(4):
        c0 = base_c + j * 128
        c = c0 + offs
        mask = rmask[:, None] & (c < width)[None, :]
        a = tl.load(attn_ptr + r64[:, None] * stride_attn + c[None, :], mask=mask, other=0.0).to(tl.float32)
        g_raw = tl.load(gate_in_ptr + r64[:, None] * stride_gate_in + c[None, :], mask=mask, other=0.0)
        if SAVE_GATE:
            tl.store(gate_save_ptr + r64[:, None] * stride_gate_save + c[None, :], g_raw, mask=mask)
        gated_bf = (a * tl.sigmoid(g_raw.to(tl.float32))).to(out_dt)
        gated_f32 = gated_bf.to(tl.float32)
        exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(gated_f32), axis=1), FLOOR, FMAX)
        q = (gated_f32 * inv[:, None]).to(tl.float8e4nv)
        tl.store(q_ptr + r64[:, None] * stride_q + c[None, :], q, mask=mask)
        packed = packed | tl.where(c0 < width, (exp & 0xFF) << (8 * j), 0)
        if WRITE_DROP:
            if HAS_DROP:
                keep = fmix32_pair_keep_2d(rm_u32, c0, width, seed_u32, thr_u32, 128, True)
                dropped = tl.where(keep, gated_f32 * drop_scale, 0.0).to(drop_out_ptr.dtype.element_ty)
                tl.store(drop_out_ptr + r64[:, None] * stride_drop + c[None, :], dropped, mask=mask)
            else:
                tl.store(drop_out_ptr + r64[:, None] * stride_drop + c[None, :], gated_bf, mask=mask)
    tl.store(sf_ptr + r64 * sf_stride_m + g.to(tl.int64) * sf_stride_g, packed, mask=rmask)


def fused_attn_sigmoid_gate_fp8_fwd(
    attn_out: torch.Tensor,
    gate_view: torch.Tensor,
    *,
    save_gate: bool = True,
    q_out: torch.Tensor | None = None,
    drop_out: torch.Tensor | None = None,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    floor: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute ``attn * sigmoid(gate)`` directly into ``(q_fp8, sf_ue8m0, gate_save_or_None)`` + ``drop_out``."""
    rows, width = attn_out.shape
    ng = triton.cdiv(width // 128, 4)
    m_aligned = (rows + 3) // 4 * 4
    q = (
        q_out[:rows]
        if (q_out is not None and q_out.shape[0] >= rows and q_out.shape[1] == width)
        else torch.empty((rows, width), device=attn_out.device, dtype=torch.float8_e4m3fn)
    )
    sf_full = torch.empty((ng, m_aligned), device=attn_out.device, dtype=torch.int32)
    if m_aligned != rows:
        sf_full[:, rows:].zero_()
    sf = sf_full.t()[:rows, :]
    gate_save = torch.empty((rows, width), device=attn_out.device, dtype=attn_out.dtype) if save_gate else None
    write_drop = drop_out is not None
    has_drop = write_drop and drop_p > 0.0
    gate_save_arg = gate_save if save_gate else attn_out
    drop_arg = drop_out if write_drop else attn_out
    seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, attn_out.device)
    _attn_sigmoid_gate_fp8_fwd_kernel[(triton.cdiv(rows, 8), ng)](
        attn_out,
        gate_view,
        gate_save_arg,
        q,
        sf,
        drop_arg,
        seed_ptr,
        rows,
        width,
        attn_out.stride(0),
        gate_view.stride(0),
        gate_save_arg.stride(0),
        q.stride(0),
        sf.stride(0),
        sf.stride(1),
        drop_arg.stride(0),
        int(base_row),
        drop_threshold_u16(drop_p) if has_drop else 0,
        float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
        seed_i,
        HAS_SEED_PTR=has_seed_ptr,
        SAVE_GATE=save_gate,
        WRITE_DROP=write_drop,
        HAS_DROP=has_drop,
        ROWS=8,
        FLOOR=floor,
        FMAX=E4M3_MAX,
        num_warps=4,
    )
    return q, sf, gate_save


def frozen_fp8_mm_nt(
    x: torch.Tensor,
    w_fp8: FrozenFP8Weight | None,
    raw_w: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    min_m: int | None = None,
) -> torch.Tensor:
    """Compute ``x @ W^T`` (``[M, K] @ [K, N] -> [M, N]`` BF16) using cached or streamed frozen FP8 weights."""
    m, k = x.shape
    if m == 0:
        n_out = w_fp8.n if w_fp8 is not None else raw_w.shape[0]
        return out if out is not None else torch.empty((0, n_out), device=x.device, dtype=x.dtype)
    min_m_eff = frozen_fp8_min_m() if min_m is None else min_m
    backend = w_fp8.backend if w_fp8 is not None else (frozen_fp8_backend(x.device) if raw_w is not None else None)
    raw_resident = raw_w is not None and raw_w.untyped_storage().nbytes() > 0
    if not raw_resident and x.stride(1) != 1:
        x = x.contiguous()
    can_fp8 = (
        backend is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and (m >= min_m_eff or not raw_resident)
        and (backend != "scaled_mm" or m % 16 == 0 or not raw_resident)
        and (
            (w_fp8 is not None and w_fp8.data_nt is not None)
            or (raw_resident and _is_eligible_weight(raw_w, backend))
        )
    )
    if not can_fp8:
        assert raw_w is not None, "raw_w required when FP8 path is ineligible"
        return torch.mm(x, raw_w.t(), out=out) if out is not None else torch.mm(x, raw_w.t())
    if backend == "deepgemm":
        dg = _deep_gemm_dense()
        n = w_fp8.n if w_fp8 is not None else raw_w.shape[0]
        if w_fp8 is not None and w_fp8.data_nt is not None:
            wq, wsf = w_fp8.data_nt, w_fp8.sf_nt
        else:
            packed = pack_frozen_weight_fp8(raw_w, need_fwd=True, need_bwd=False)
            assert packed is not None
            wq, wsf = packed.data_nt, packed.sf_nt
        aq, asf = cast_1x128_packed_ue8m0(x, floor=1e-4)
        direct_out = out is not None and out.is_contiguous() and out.dtype == torch.bfloat16
        dst = out if direct_out else torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        dg.fp8_gemm_nt((aq, asf), (wq, wsf), dst)
        if out is not None and not direct_out:
            out.copy_(dst)
            return out
        return dst
    if w_fp8 is not None and w_fp8.data_nt is not None:
        wq, wsf = w_fp8.data_nt, w_fp8.sf_nt
    else:
        wq, ws = cast_rowwise_fp8(raw_w)
        wsf = ws.t().contiguous()
    if m % 16 != 0:
        m_pad = ((m + 15) // 16) * 16
        x_pad = torch.zeros((m_pad, k), device=x.device, dtype=x.dtype)
        x_pad[:m].copy_(x)
        aq, asf = cast_rowwise_fp8(x_pad)
        res = torch._scaled_mm(aq, wq.t(), scale_a=asf, scale_b=wsf, out_dtype=torch.bfloat16)[:m]
        if out is not None:
            out.copy_(res)
            return out
        return res
    aq, asf = cast_rowwise_fp8(x)
    if out is not None and out.is_contiguous() and out.dtype == torch.bfloat16:
        torch._scaled_mm(aq, wq.t(), scale_a=asf, scale_b=wsf, out_dtype=torch.bfloat16, out=out)
        return out
    res = torch._scaled_mm(aq, wq.t(), scale_a=asf, scale_b=wsf, out_dtype=torch.bfloat16)
    if out is not None:
        out.copy_(res)
        return out
    return res


def frozen_fp8_mm_nn(
    dy: torch.Tensor,
    w_fp8: FrozenFP8Weight | None,
    raw_w: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    min_m: int | None = None,
) -> torch.Tensor:
    """Compute ``dy @ W`` (``[M, N] @ [N, K] -> [M, K]`` BF16) using cached or streamed frozen FP8 weights."""
    m, n = dy.shape
    if m == 0:
        k_out = w_fp8.k if w_fp8 is not None else raw_w.shape[1]
        return out if out is not None else torch.empty((0, k_out), device=dy.device, dtype=dy.dtype)
    min_m_eff = frozen_fp8_min_m() if min_m is None else min_m
    backend = w_fp8.backend if w_fp8 is not None else (frozen_fp8_backend(dy.device) if raw_w is not None else None)
    raw_resident = raw_w is not None and raw_w.untyped_storage().nbytes() > 0
    if not raw_resident and dy.stride(1) != 1:
        dy = dy.contiguous()
    can_fp8 = (
        backend is not None
        and dy.is_cuda
        and dy.dtype == torch.bfloat16
        and dy.stride(1) == 1
        and (m >= min_m_eff or not raw_resident)
        and (backend != "scaled_mm" or m % 16 == 0 or not raw_resident)
        and (
            (w_fp8 is not None and w_fp8.data_nn is not None)
            or (raw_resident and _is_eligible_weight(raw_w, backend))
        )
    )
    if not can_fp8:
        assert raw_w is not None, "raw_w required when FP8 path is ineligible"
        return torch.mm(dy, raw_w, out=out) if out is not None else torch.mm(dy, raw_w)
    if backend == "deepgemm":
        dg = _deep_gemm_dense()
        k = w_fp8.k if w_fp8 is not None else raw_w.shape[1]
        if w_fp8 is not None and w_fp8.data_nn is not None:
            wq, wsf = w_fp8.data_nn, w_fp8.sf_nn
        else:
            packed = pack_frozen_weight_fp8(raw_w, need_fwd=False, need_bwd=True)
            assert packed is not None
            wq, wsf = packed.data_nn, packed.sf_nn
        aq, asf = cast_1x128_packed_ue8m0(dy, floor=0.0)
        direct_out = out is not None and out.is_contiguous() and out.dtype == torch.bfloat16
        dst = out if direct_out else torch.empty((m, k), device=dy.device, dtype=torch.bfloat16)
        dg.fp8_gemm_nn((aq, asf), (wq, wsf), dst)
        if out is not None and not direct_out:
            out.copy_(dst)
            return out
        return dst
    if w_fp8 is not None and w_fp8.data_nn is not None:
        wq_kn, wsf = w_fp8.data_nn, w_fp8.sf_nn
    else:
        wq_kn, wsf = _cast_colwise_transposed_fp8(raw_w)
    if m % 16 != 0:
        m_pad = ((m + 15) // 16) * 16
        dy_pad = torch.zeros((m_pad, n), device=dy.device, dtype=dy.dtype)
        dy_pad[:m].copy_(dy)
        aq, asf = cast_rowwise_fp8(dy_pad)
        res = torch._scaled_mm(aq, wq_kn.t(), scale_a=asf, scale_b=wsf, out_dtype=torch.bfloat16)[:m]
    else:
        aq, asf = cast_rowwise_fp8(dy)
        if out is not None and out.is_contiguous() and out.dtype == torch.bfloat16:
            torch._scaled_mm(aq, wq_kn.t(), scale_a=asf, scale_b=wsf, out_dtype=torch.bfloat16, out=out)
            return out
        res = torch._scaled_mm(aq, wq_kn.t(), scale_a=asf, scale_b=wsf, out_dtype=torch.bfloat16)
    if out is not None:
        out.copy_(res)
        return out
    return res


class _FrozenBaseFP8LinearFn(torch.autograd.Function):
    """Model-agnostic autograd bridge for an immutable frozen ``nn.Linear`` base projection under LoRA."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, holder: list, mode: str, min_m: int) -> torch.Tensor:
        ctx.weight = weight
        ctx.holder = holder
        ctx.mode = mode
        ctx.min_m = min_m
        x_2d = x.reshape(-1, x.shape[-1])
        if mode == "all":
            w_fp8 = _get_or_refresh_cached(weight, holder, need_fwd=True, need_bwd=True)
            y_2d = frozen_fp8_mm_nt(x_2d, w_fp8, weight, min_m=min_m)
        else:
            y_2d = torch.mm(x_2d, weight.t())
        return y_2d.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if dy_2d.stride(1) != 1:
            dy_2d = dy_2d.contiguous()
        w_fp8 = _get_or_refresh_cached(ctx.weight, ctx.holder, need_fwd=(ctx.mode == "all"), need_bwd=True)
        dx_2d = frozen_fp8_mm_nn(dy_2d, w_fp8, ctx.weight, min_m=ctx.min_m)
        return dx_2d.reshape(*grad_out.shape[:-1], ctx.weight.shape[1]), None, None, None, None


def _get_or_refresh_cached(
    weight: torch.Tensor, holder: list, *, need_fwd: bool, need_bwd: bool
) -> FrozenFP8Weight | None:
    vkey = frozen_weight_version_key(weight)
    cached: FrozenFP8Weight | None = holder[0] if holder else None
    if (
        cached is not None
        and cached.version_key == vkey
        and (not need_fwd or cached.data_nt is not None)
        and (not need_bwd or cached.data_nn is not None)
    ):
        return cached
    packed = pack_frozen_weight_fp8(weight, need_fwd=need_fwd, need_bwd=need_bwd)
    if holder:
        holder[0] = packed
    else:
        holder.append(packed)
    return packed


class _FrozenFP8BaseLinear(nn.Linear):
    """In-place ``nn.Linear`` subclass (matching ``LowPrecisionLinear.convert_``) for frozen-base FP8 LoRA."""

    _halo_fp8_cache: list
    _halo_fp8_mode: str
    _halo_fp8_min_m: int

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        if self.weight.requires_grad or not input.is_cuda or input.dtype != torch.bfloat16:
            return super().forward(input)
        return _FrozenBaseFP8LinearFn.apply(
            input, self.weight, self._halo_fp8_cache, self._halo_fp8_mode, self._halo_fp8_min_m
        )


def apply_frozen_fp8_to_peft_model(model: nn.Module, *, mode: str = "all", min_m: int = 2048) -> int:
    """Retype eligible frozen ``base_layer`` modules inside PEFT ``LoraLinear`` to frozen-base FP8 compute.

    Leaves all LoRA adapters, biases, norms, and ``base_layer.weight`` parameters untouched for checkpoint and merge
    compatibility; invalidates cached FP8 payloads automatically whenever ``base_layer.weight._version`` changes.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {sorted(_VALID_MODES)}, got {mode!r}")
    if mode == "off":
        return 0
    from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: PLC0415

    patched = 0
    for mod in model.modules():
        if type(mod) is not LoraLinear:
            continue
        base = mod.base_layer
        if (
            type(base) is not nn.Linear
            or base.bias is not None
            or type(base.weight) is not nn.Parameter
            or base.weight.requires_grad
        ):
            continue
        base.__class__ = _FrozenFP8BaseLinear
        base._halo_fp8_cache = []
        base._halo_fp8_mode = mode
        base._halo_fp8_min_m = min_m
        patched += 1
    return patched

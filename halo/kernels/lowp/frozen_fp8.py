"""Cross-family frozen-base E4M3 FP8 matmul for LoRA fine-tuning (DeepGEMM SM100 + Hopper ``_scaled_mm``).

Quantizes immutable frozen base weights once per dual-side version key while keeping all trainable LoRA adapters,
gradients, optimizer masters, norms, attention, and output heads in reference precision."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef
from triton.language.extra import libdevice

from halo.env import env_flag, env_int, env_str
from halo.kernels.lowp.nvfp4_adjoint import Nvfp4DelayedPrequantPlan, nvfp4_emit_1d_block_vec4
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
    "batched_pack_hopper_fp8_bwd_lora_b",
    "batched_pack_mxfp8_lora_b",
    "cast_1x128_packed_ue8m0",
    "cast_1x32_mxfp8_swizzled",
    "cast_rowwise_fp8",
    "device_sm_capability",
    "drop_cached_bwd_fp8",
    "frozen_fp8_backend",
    "frozen_fp8_backend_pref",
    "frozen_fp8_min_m",
    "frozen_fp8_mm_nn",
    "frozen_fp8_mm_nn_prequant_rowwise",
    "frozen_fp8_mm_nt",
    "frozen_fp8_mm_nt_prequant",
    "frozen_fp8_mm_nt_prequant_rowwise",
    "frozen_fp8_mode",
    "frozen_fp8_mxfp8_w_aug_enabled",
    "frozen_fp8_reconstruct_bwd_mode",
    "frozen_fp8_w_bwd_aug_enabled",
    "frozen_weight_version_key",
    "fused_attn_sigmoid_gate_fp8_fwd",
    "fused_post_norm_res_pre_norm_fp8_fwd",
    "fused_post_norm_res_pre_norm_nvfp4_fwd",
    "fused_swiglu_fwd_b128_fp8_drop",
    "fused_swiglu_fwd_b32_int4_fp8_drop",
    "fused_swiglu_fwd_fp8_drop",
    "fused_swiglu_fwd_nvfp4_drop",
    "pack_frozen_weight_fp8",
    "pack_hopper_fp8_bwd_lora_b_slice_ref",
    "pack_mxfp8_tail_slice",
    "prealloc_bwd_fp8_scratch",
    "release_frozen_fp8_scratch",
    "rowwise_fp8_from_amax_and_drop",
]

_VALID_MODES = frozenset({"off", "bwd", "all", "auto"})
_VALID_BACKENDS = frozenset({"auto", "deepgemm", "mxfp8", "scaled_mm"})
_VALID_RECONSTRUCT_MODES = frozenset({"auto", "on", "off"})
_sm_cap_cache: dict[int, tuple[int, int]] = {}
_deepgemm_dense_cache: list = []
_mxfp8_support_cache: list[bool] = []
_bwd_fp8_scratch: dict[int, list[list]] = {}
_hopper_bwd_aug_epoch: list[int] = [0]


def frozen_fp8_mxfp8_w_aug_enabled() -> bool:
    """Return True when SM100 block-isolated MXFP8 augmented-weight forward LoRA-B fusion is enabled."""
    return env_flag("HALO_MUSE_GLIMMER_MXFP8_W_AUG", True)


def frozen_fp8_w_bwd_aug_enabled() -> bool:
    """Return True when Hopper per-column-exact FP8 backward adjoint ``W_bwd_aug`` fusion is enabled."""
    return env_flag("HALO_MUSE_GLIMMER_FP8_W_BWD_AUG", False)


def frozen_fp8_reconstruct_bwd_mode() -> str:
    """Return validated Hopper on-the-fly backward FP8 reconstruction mode (``'auto'``, ``'on'``, or ``'off'``)."""
    raw = env_str("HALO_MUSE_GLIMMER_FROZEN_FP8_RECONSTRUCT_BWD", "auto").strip().lower()
    if raw in ("", "auto"):
        return "auto"
    if raw in ("1", "true", "yes", "on"):
        return "on"
    if raw in ("0", "false", "no", "off", "none"):
        return "off"
    raise ValueError(
        f"HALO_MUSE_GLIMMER_FROZEN_FP8_RECONSTRUCT_BWD must be one of {sorted(_VALID_RECONSTRUCT_MODES)}, got {raw!r}"
    )


def frozen_fp8_mode() -> str:
    """Return validated frozen-base FP8 mode (``'off'``, ``'bwd'``, ``'all'``, or ``'auto'``)."""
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


def device_sm_capability(device: torch.device) -> tuple[int, int]:
    """Return cached ``(major, minor)`` SM capability for ``device``, or ``(0, 0)`` off CUDA."""
    return _device_sm(device)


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


def _mxfp8_available() -> bool:
    """Return True if PyTorch exposes Blackwell cuBLASLt ``BlockWise1x32`` MXFP8 scaled_mm."""
    if not _mxfp8_support_cache:
        ok = (
            hasattr(F, "scaled_mm")
            and hasattr(F, "ScalingType")
            and hasattr(F.ScalingType, "BlockWise1x32")
            and hasattr(F, "SwizzleType")
            and hasattr(F.SwizzleType, "SWIZZLE_32_4_4")
            and hasattr(torch, "float8_e8m0fnu")
        )
        _mxfp8_support_cache.append(ok)
    return _mxfp8_support_cache[0]


def _mxfp8_mm_nt(
    aq: torch.Tensor,
    asf: torch.Tensor,
    bq: torch.Tensor,
    bsf: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``aq @ bq.T`` via Blackwell cuBLASLt ``BlockWise1x32`` with zero-alloc ``aten._scaled_mm_v2.out``."""
    direct_out = out is not None and out.is_contiguous() and out.dtype == torch.bfloat16
    if direct_out and hasattr(torch.ops.aten, "_scaled_mm_v2") and "out" in torch.ops.aten._scaled_mm_v2.overloads():
        ra = int(F.ScalingType.BlockWise1x32.value)
        sa = int(F.SwizzleType.SWIZZLE_32_4_4.value)
        torch.ops.aten._scaled_mm_v2.out(
            aq,
            bq.t(),
            [asf],
            [ra],
            [sa],
            [bsf],
            [ra],
            [sa],
            None,
            torch.bfloat16,
            [],
            False,
            out=out,
        )
        return out
    res = F.scaled_mm(
        aq,
        bq.t(),
        scale_a=asf,
        scale_recipe_a=F.ScalingType.BlockWise1x32,
        scale_b=bsf,
        scale_recipe_b=F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=torch.bfloat16,
    )
    if out is not None:
        out.copy_(res)
        return out
    return res


def frozen_fp8_backend_pref() -> str:
    """Return validated FP8 backend preference (``'auto'``, ``'mxfp8'``, ``'deepgemm'``, or ``'scaled_mm'``)."""
    pref = env_str("HALO_MUSE_GLIMMER_FROZEN_FP8_BACKEND", "auto").strip().lower() or "auto"
    if pref not in _VALID_BACKENDS:
        raise ValueError(
            f"HALO_MUSE_GLIMMER_FROZEN_FP8_BACKEND must be one of {sorted(_VALID_BACKENDS)}, got {pref!r}"
        )
    return pref


def frozen_fp8_deepgemm_available(device: torch.device) -> bool:
    """Return True when Blackwell SM100 DeepGEMM 1x128 dense kernels are available on ``device``."""
    major, _ = _device_sm(device)
    return major == 10 and _deep_gemm_dense() is not None


def frozen_fp8_backend(device: torch.device) -> str | None:
    """Select active FP8 backend for ``device``: ``'mxfp8'``, ``'deepgemm'``, ``'scaled_mm'``, or ``None``."""
    major, _ = _device_sm(device)
    if major < 9:
        return None
    pref = frozen_fp8_backend_pref()
    if pref == "mxfp8":
        return "mxfp8" if (major == 10 and _mxfp8_available()) else None
    if pref == "deepgemm":
        return "deepgemm" if (major == 10 and _deep_gemm_dense() is not None) else None
    if pref == "scaled_mm":
        return "scaled_mm" if hasattr(torch, "_scaled_mm") else None
    if major == 10 and _mxfp8_available():
        return "mxfp8"
    if major == 10 and _deep_gemm_dense() is not None:
        return "deepgemm"
    if hasattr(torch, "_scaled_mm"):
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
def _col_amax_from_rowwise_fp8_partial_kernel(
    nt_ptr, s_row_ptr, part_ptr, n, k, s_n, s_k, BN: tl.constexpr, BK: tl.constexpr
):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rk = tl.program_id(1) * BK + tl.arange(0, BK)
    mn = rn < n
    mk = rk < k
    m = mn[:, None] & mk[None, :]
    q_nt = tl.load(nt_ptr + rn[:, None].to(tl.int64) * s_n + rk[None, :].to(tl.int64) * s_k, mask=m, other=0.0).to(
        tl.float32
    )
    sr = tl.load(s_row_ptr + rn, mask=mn, other=0.0).to(tl.float32)
    tl.store(part_ptr + tl.program_id(0).to(tl.int64) * k + rk, tl.max(tl.abs(q_nt * sr[:, None]), axis=0), mask=mk)


@triton.jit
def _reconstruct_colwise_from_rowwise_kernel(
    nt_ptr,
    s_row_ptr,
    inv_s_col_ptr,
    nn_ptr,
    n,
    k,
    s_nt_n,
    s_nt_k,
    s_nn_k,
    s_nn_n,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Transpose row-scaled FP8 ``[N, K]`` into column-scaled FP8 ``[K, N]`` on the fly in shared scratch."""
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rk = tl.program_id(1) * BK + tl.arange(0, BK)
    mn = rn < n
    mk = rk < k
    m = mn[:, None] & mk[None, :]
    q_nt = tl.load(
        nt_ptr + rn[:, None].to(tl.int64) * s_nt_n + rk[None, :].to(tl.int64) * s_nt_k, mask=m, other=0.0
    ).to(tl.float32)
    sr = tl.load(s_row_ptr + rn, mask=mn, other=0.0).to(tl.float32)
    isc = tl.load(inv_s_col_ptr + rk, mask=mk, other=0.0).to(tl.float32)
    val = tl.maximum(tl.minimum(q_nt * sr[:, None] * isc[None, :], FMAX), -FMAX)
    q_nn = tl.trans(val.to(tl.float8e4nv))
    tl.store(
        nn_ptr + rk[:, None].to(tl.int64) * s_nn_k + rn[None, :].to(tl.int64) * s_nn_n,
        q_nn,
        mask=mk[:, None] & mn[None, :],
    )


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


@triton.jit
def _cast_1x32_mxfp8_swizzled_kernel(
    x_ptr,
    q_ptr,
    sf_i32_ptr,
    rows,
    stride_xm,
    stride_qm,
    K: tl.constexpr,
    K_SF_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_G4: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Single-pass ``1x32`` UE8M0 MXFP8 quantizer writing ``int32``-vectorized ``SWIZZLE_32_4_4`` scale tiles."""
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < rows
    m64 = m_offs.to(tl.int64)
    k_offs = pid_g * (BLOCK_G4 * 128) + tl.arange(0, BLOCK_G4 * 128)
    k_mask = k_offs < K
    x_2d = tl.load(
        x_ptr + m64[:, None] * stride_xm + k_offs[None, :],
        mask=m_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    x_blk = tl.reshape(x_2d, (BLOCK_M, BLOCK_G4 * 4, 32))
    exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(x_blk), axis=2), FLOOR, FMAX)
    q_2d = tl.reshape((x_blk * inv[:, :, None]).to(tl.float8e4nv), (BLOCK_M, BLOCK_G4 * 128))
    tl.store(q_ptr + m64[:, None] * stride_qm + k_offs[None, :], q_2d, mask=m_mask[:, None] & k_mask[None, :])
    blk_k_starts = pid_g * (BLOCK_G4 * 128) + tl.arange(0, BLOCK_G4 * 4) * 32
    exp_u32 = tl.where((blk_k_starts < K)[None, :], (exp & 0xFF).to(tl.uint32), 0)
    even, odd = tl.split(tl.reshape(exp_u32, (BLOCK_M, BLOCK_G4, 2, 2)))
    lo16, hi16 = tl.split(even | (odd << 8))
    sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)
    g_tiles = pid_g * BLOCK_G4 + tl.arange(0, BLOCK_G4)
    m_tile = m_offs // 128
    m_sub = (m_offs % 128) // 32
    m_in32 = m_offs % 32
    sf_i32_idx = (
        (m_tile[:, None] * (K_SF_PAD // 4) + g_tiles[None, :]) * 128 + m_in32[:, None] * 4 + m_sub[:, None]
    )
    tl.store(sf_i32_ptr + sf_i32_idx, sf_word, mask=m_mask[:, None] & (g_tiles[None, :] < (K_SF_PAD // 4)))


def cast_1x32_mxfp8_swizzled(
    x: torch.Tensor,
    *,
    q_out: torch.Tensor | None = None,
    floor: float = 0.0,
    k_pad_tail: int = 0,
    zero_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x [M, K]`` (``K % 32 == 0``) to E4M3 and ``SWIZZLE_32_4_4`` ``float8_e8m0fnu`` scales."""
    m, k = x.shape
    k_aug = k + k_pad_tail
    m_pad = ((m + 127) // 128) * 128
    k_sf_pad = ((k_aug // 32 + 3) // 4) * 4
    q = (
        q_out[:m]
        if (q_out is not None and q_out.shape[0] >= m and q_out.shape[1] == k_aug)
        else torch.empty((m, k_aug), device=x.device, dtype=torch.float8_e4m3fn)
    )
    sf_u8 = torch.empty((m_pad, k_sf_pad), device=x.device, dtype=torch.uint8)
    if zero_tail and k_pad_tail > 0:
        q[:, k:].zero_()
        sf_u8.zero_()
    elif k_sf_pad != (k_aug // 32):
        sf_u8.zero_()
    elif m_pad != m:
        sf_u8[(m // 128) * 128 :].zero_()
    if m == 0:
        return q, sf_u8.view(torch.float8_e8m0fnu)
    n_g4 = triton.cdiv(k, 128)
    bg4 = 2 if (n_g4 % 2 == 0) else 1
    _cast_1x32_mxfp8_swizzled_kernel[(triton.cdiv(m, 32), triton.cdiv(n_g4, bg4))](
        x,
        q,
        sf_u8.view(torch.int32),
        m,
        x.stride(0),
        q.stride(0),
        K=k,
        K_SF_PAD=k_sf_pad,
        BLOCK_M=32,
        BLOCK_G4=bg4,
        FLOOR=floor,
        FMAX=E4M3_MAX,
        num_warps=4,
    )
    return q, sf_u8.view(torch.float8_e8m0fnu)


@triton.jit
def _pack_mxfp8_tail_slice_kernel(
    src_ptr,
    q_aug_ptr,
    sf_i32_ptr,
    rows,
    stride_src_m,
    stride_q_m,
    K_BASE: tl.constexpr,
    R_LIVE: tl.constexpr,
    R_PAD: tl.constexpr,
    K_SF_PAD_AUG: tl.constexpr,
    BLOCK_M: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Quantize ``src [rows, R_LIVE]`` into disjoint tail columns ``[K_BASE : K_BASE + R_PAD]`` of ``(q_aug, sf)``."""
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < rows
    m64 = m_offs.to(tl.int64)
    c_rel = pid_g * 128 + tl.arange(0, 128)
    x_2d = tl.load(
        src_ptr + m64[:, None] * stride_src_m + c_rel[None, :],
        mask=m_mask[:, None] & (c_rel < R_LIVE)[None, :],
        other=0.0,
    ).to(tl.float32)
    x_blk = tl.reshape(x_2d, (BLOCK_M, 4, 32))
    exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(x_blk), axis=2), FLOOR, FMAX)
    q_2d = tl.reshape((x_blk * inv[:, :, None]).to(tl.float8e4nv), (BLOCK_M, 128))
    tl.store(
        q_aug_ptr + m64[:, None] * stride_q_m + (K_BASE + c_rel)[None, :],
        q_2d,
        mask=m_mask[:, None] & (c_rel < R_PAD)[None, :],
    )
    exp_u32 = (exp & 0xFF).to(tl.uint32)
    even, odd = tl.split(tl.reshape(exp_u32, (BLOCK_M, 1, 2, 2)))
    lo16, hi16 = tl.split(even | (odd << 8))
    sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)
    g_tile = (K_BASE // 128) + pid_g
    m_tile = m_offs // 128
    m_sub = (m_offs % 128) // 32
    m_in32 = m_offs % 32
    sf_i32_idx = (m_tile * (K_SF_PAD_AUG // 4) + g_tile) * 128 + m_in32 * 4 + m_sub
    tl.store(sf_i32_ptr + sf_i32_idx, tl.reshape(sf_word, (BLOCK_M,)), mask=m_mask)


def pack_mxfp8_tail_slice(
    src: torch.Tensor,
    q_aug: torch.Tensor,
    sf_aug: torch.Tensor,
    *,
    k_base: int,
    r_pad: int,
    floor: float = 0.0,
) -> None:
    """Pack ``src [M, r_live]`` into columns ``[k_base : k_base + r_pad]`` of pre-allocated MXFP8 ``(q_aug, sf_aug)``."""
    m, r_live = src.shape
    if m == 0:
        return
    if src.stride(1) != 1:
        src = src.contiguous()
    _pack_mxfp8_tail_slice_kernel[(triton.cdiv(m, 32), r_pad // 128)](
        src,
        q_aug,
        sf_aug.view(torch.uint8).view(torch.int32),
        m,
        src.stride(0),
        q_aug.stride(0),
        K_BASE=k_base,
        R_LIVE=r_live,
        R_PAD=r_pad,
        K_SF_PAD_AUG=sf_aug.shape[1],
        BLOCK_M=32,
        FLOOR=floor,
        FMAX=E4M3_MAX,
        num_warps=4,
    )


@triton.jit
def _batched_pack_mxfp8_lora_b_kernel(
    src_ptrs,
    q_ptrs,
    sf_ptrs,
    row_offs_ptr,
    col_offs_ptr,
    r_lives_ptr,
    scales_ptr,
    sub_rows,
    K_BASE: tl.constexpr,
    R_PAD: tl.constexpr,
    K_AUG: tl.constexpr,
    K_SF_PAD_AUG: tl.constexpr,
    BLOCK_M: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Batched 1-launch MXFP8 quantizer updating disjoint LoRA-B border columns across all layers."""
    item = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_g = tl.program_id(2)
    src_base = tl.load(src_ptrs + item).to(tl.pointer_type(tl.bfloat16))
    q_base = tl.load(q_ptrs + item).to(tl.pointer_type(tl.float8e4nv))
    sf_base = tl.load(sf_ptrs + item).to(tl.pointer_type(tl.int32))
    row_off = tl.load(row_offs_ptr + item).to(tl.int64)
    col_off = tl.load(col_offs_ptr + item)
    r_live = tl.load(r_lives_ptr + item)
    scale = tl.load(scales_ptr + item)
    m_rel = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_rel < sub_rows
    m_rel64 = m_rel.to(tl.int64)
    m_abs64 = row_off + m_rel64
    c_rel = pid_g * 128 + tl.arange(0, 128)
    c_src = c_rel - col_off
    src_mask = m_mask[:, None] & (c_src >= 0)[None, :] & (c_src < r_live)[None, :]
    x_2d = (
        tl.load(src_base + m_rel64[:, None] * r_live.to(tl.int64) + c_src[None, :], mask=src_mask, other=0.0).to(
            tl.float32
        )
        * scale
    )
    x_blk = tl.reshape(x_2d, (BLOCK_M, 4, 32))
    exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(x_blk), axis=2), FLOOR, FMAX)
    q_2d = tl.reshape((x_blk * inv[:, :, None]).to(tl.float8e4nv), (BLOCK_M, 128))
    tl.store(
        q_base + m_abs64[:, None] * K_AUG + (K_BASE + c_rel)[None, :],
        q_2d,
        mask=m_mask[:, None] & (c_rel < R_PAD)[None, :],
    )
    exp_u32 = (exp & 0xFF).to(tl.uint32)
    even, odd = tl.split(tl.reshape(exp_u32, (BLOCK_M, 1, 2, 2)))
    lo16, hi16 = tl.split(even | (odd << 8))
    sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)
    g_tile = (K_BASE // 128) + pid_g
    m_tile = m_abs64 // 128
    m_sub = (m_abs64 % 128) // 32
    m_in32 = m_abs64 % 32
    sf_i32_idx = (m_tile * (K_SF_PAD_AUG // 4) + g_tile) * 128 + m_in32 * 4 + m_sub
    tl.store(sf_base + sf_i32_idx, tl.reshape(sf_word, (BLOCK_M,)), mask=m_mask)


def batched_pack_mxfp8_lora_b(
    src_ptrs: torch.Tensor,
    q_ptrs: torch.Tensor,
    sf_ptrs: torch.Tensor,
    row_offs: torch.Tensor,
    col_offs: torch.Tensor,
    r_lives: torch.Tensor,
    scales: torch.Tensor,
    *,
    sub_rows: int,
    k_base: int,
    r_pad: int,
    floor: float = 0.0,
) -> None:
    """Launch a single batched Triton kernel packing uniform-row LoRA-B slices into MXFP8 ``W_aug`` borders."""
    n_items = int(src_ptrs.numel())
    if n_items == 0 or sub_rows == 0:
        return
    k_aug = k_base + r_pad
    k_sf_pad_aug = ((k_aug // 32 + 3) // 4) * 4
    _batched_pack_mxfp8_lora_b_kernel[(n_items, triton.cdiv(sub_rows, 32), r_pad // 128)](
        src_ptrs,
        q_ptrs,
        sf_ptrs,
        row_offs,
        col_offs,
        r_lives,
        scales,
        sub_rows,
        K_BASE=k_base,
        R_PAD=r_pad,
        K_AUG=k_aug,
        K_SF_PAD_AUG=k_sf_pad_aug,
        BLOCK_M=32,
        FLOOR=floor,
        FMAX=E4M3_MAX,
        num_warps=4,
    )


@triton.jit
def _batched_pack_hopper_fp8_bwd_lora_b_kernel(
    src_ptrs,
    dst_q_ptrs,
    dst_sf_ptrs,
    row_offs_ptr,
    sf_offs_ptr,
    col_offs_ptr,
    r_lives_ptr,
    scales_ptr,
    N_SUB: tl.constexpr,
    N_TOTAL: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Batched 1-launch per-column-exact FP8 packer writing ``scaling * B^T`` into trailing rows of Hopper ``W_bwd``."""
    item = tl.program_id(0)
    pid_r = tl.program_id(1)
    src_base = tl.load(src_ptrs + item).to(tl.pointer_type(tl.bfloat16))
    q_base = tl.load(dst_q_ptrs + item).to(tl.pointer_type(tl.float8e4nv))
    sf_base = tl.load(dst_sf_ptrs + item).to(tl.pointer_type(tl.float32))
    row_off = tl.load(row_offs_ptr + item).to(tl.int64)
    sf_off = tl.load(sf_offs_ptr + item).to(tl.int64)
    col_off = tl.load(col_offs_ptr + item).to(tl.int64)
    r_live = tl.load(r_lives_ptr + item)
    scaling = tl.load(scales_ptr + item)

    r_local = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_local < r_live
    r_stride = r_live.to(tl.int64)

    amax_r = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for n0 in range(0, N_SUB, BLOCK_N):
        n_offs = n0 + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N_SUB
        b_nr = tl.load(
            src_base + n_offs[:, None].to(tl.int64) * r_stride + r_local[None, :],
            mask=n_mask[:, None] & r_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        amax_r = tl.maximum(amax_r, tl.max(tl.abs(b_nr * scaling), axis=0))

    scale_r = tl.where(amax_r > 0.0, amax_r * (1.0 / FMAX), 1.0)
    inv_scale_r = tl.where(amax_r > 0.0, FMAX / amax_r, 0.0)
    tl.store(sf_base + sf_off + r_local.to(tl.int64), scale_r, mask=r_mask)

    q_row_base = (row_off + r_local.to(tl.int64)) * N_TOTAL + col_off
    for n0 in range(0, N_SUB, BLOCK_N):
        n_offs = n0 + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N_SUB
        b_nr = tl.load(
            src_base + n_offs[:, None].to(tl.int64) * r_stride + r_local[None, :],
            mask=n_mask[:, None] & r_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        q_nr = tl.maximum(tl.minimum((b_nr * scaling) * inv_scale_r[None, :], FMAX), -FMAX).to(tl.float8e4nv)
        tl.store(
            q_base + q_row_base[:, None] + n_offs[None, :].to(tl.int64),
            tl.trans(q_nr),
            mask=r_mask[:, None] & n_mask[None, :],
        )


def batched_pack_hopper_fp8_bwd_lora_b(
    src_ptrs: torch.Tensor,
    dst_q_ptrs: torch.Tensor,
    dst_sf_ptrs: torch.Tensor,
    row_offs: torch.Tensor,
    sf_offs: torch.Tensor,
    col_offs: torch.Tensor,
    r_lives: torch.Tensor,
    scales: torch.Tensor,
    *,
    n_sub: int,
    n_total: int,
    max_r: int,
) -> None:
    """Launch a single batched Triton kernel packing ``scaling * B^T`` into trailing rows of Hopper ``W_bwd_aug``."""
    n_items = int(src_ptrs.numel())
    if n_items == 0 or n_sub == 0 or max_r == 0:
        return
    _hopper_bwd_aug_epoch[0] += 1
    _batched_pack_hopper_fp8_bwd_lora_b_kernel[(n_items, triton.cdiv(max_r, 32))](
        src_ptrs,
        dst_q_ptrs,
        dst_sf_ptrs,
        row_offs,
        sf_offs,
        col_offs,
        r_lives,
        scales,
        N_SUB=n_sub,
        N_TOTAL=n_total,
        BLOCK_R=32,
        BLOCK_N=128,
        FMAX=E4M3_MAX,
        num_warps=4,
    )


def pack_hopper_fp8_bwd_lora_b_slice_ref(
    b_mat: torch.Tensor,
    dst_q: torch.Tensor,
    dst_sf: torch.Tensor,
    *,
    row_off: int,
    sf_off: int,
    col_off: int,
    scaling: float,
) -> None:
    """Exact CPU / reference packer writing per-column-exact FP8 ``scaling * b_mat^T`` into Hopper ``W_bwd_aug``."""
    n_sub, r_live = int(b_mat.shape[0]), int(b_mat.shape[1])
    if n_sub == 0 or r_live == 0:
        return
    w_rn = b_mat.t().contiguous().float() * float(scaling)
    amax = w_rn.abs().amax(dim=-1)
    scale = torch.where(amax > 0.0, amax / E4M3_MAX, torch.ones_like(amax))
    inv_scale = torch.where(amax > 0.0, E4M3_MAX / amax.clamp_min(1e-30), torch.zeros_like(amax))
    q_rn = (w_rn * inv_scale[:, None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    dst_q[row_off : row_off + r_live, col_off : col_off + n_sub].copy_(q_rn)
    dst_sf.view(-1)[sf_off : sf_off + r_live].copy_(scale)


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
    """Quantize ``x [M, K]`` to rowwise E4M3 and ``[M, 1]`` fp32 scales (1-pass for ``K <= 16384``, wide L2-hot above)."""
    m, k = x.shape
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    if k <= 16384:
        blk = 2048 if k <= 2048 else (4096 if k <= 4096 else (8192 if k <= 8192 else 16384))
        warps = 16 if blk > 8192 else 8
        _cast_rowwise_fp8_1pass_kernel[(m,)](x, q, s, k, x.stride(0), BLOCK=blk, FMAX=E4M3_MAX, num_warps=warps)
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


def _cast_colwise_transposed_fp8(
    w: torch.Tensor, *, n_bwd_aug_tail: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 ``w [N, K]`` column-wise into ``q_kn [K + tail, N]`` E4M3 and ``[1, K + tail]`` fp32 scales."""
    n, k = w.shape
    grid_n = triton.cdiv(n, 64)
    grid_k = triton.cdiv(k, 64)
    part = torch.empty((grid_n, k), device=w.device, dtype=torch.float32)
    _col_amax_partial_kernel[(grid_n, grid_k)](w, part, n, k, w.stride(0), w.stride(1), BN=64, BK=64, num_warps=4)
    amax = part.amax(dim=0)
    scales_base = torch.where(amax > 0.0, amax / E4M3_MAX, 1.0)
    del part, amax
    if n_bwd_aug_tail > 0:
        q_kn = torch.zeros((k + n_bwd_aug_tail, n), device=w.device, dtype=torch.float8_e4m3fn)
        scales = torch.ones((1, k + n_bwd_aug_tail), device=w.device, dtype=torch.float32)
        scales[0, :k].copy_(scales_base)
    else:
        q_kn = torch.empty((k, n), device=w.device, dtype=torch.float8_e4m3fn)
        scales = scales_base.unsqueeze(0)
    _cast_colwise_transposed_kernel[(grid_n, grid_k)](
        w, scales_base, q_kn, n, k, w.stride(0), w.stride(1), BN=64, BK=64, FMAX=E4M3_MAX, num_warps=4
    )
    return q_kn, scales


def _col_scales_for_reconstruct(
    data_nt: torch.Tensor,
    sf_nt: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
    existing_sf_nn: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute overflow-free ``[1, K]`` column scales and ``[K]`` inverses for reconstructing ``data_nn`` from ``data_nt``."""
    n, k = data_nt.shape
    grid_n = triton.cdiv(n, 64)
    grid_k = triton.cdiv(k, 64)
    sr = sf_nt.view(-1).contiguous()
    part_nt = torch.empty((grid_n, k), device=data_nt.device, dtype=torch.float32)
    _col_amax_from_rowwise_fp8_partial_kernel[(grid_n, grid_k)](
        data_nt, sr, part_nt, n, k, data_nt.stride(0), data_nt.stride(1), BN=64, BK=64, num_warps=4
    )
    amax = part_nt.amax(dim=0)
    del part_nt
    if weight is not None:
        part_w = torch.empty((grid_n, k), device=weight.device, dtype=torch.float32)
        _col_amax_partial_kernel[(grid_n, grid_k)](
            weight, part_w, n, k, weight.stride(0), weight.stride(1), BN=64, BK=64, num_warps=4
        )
        amax = torch.maximum(amax, part_w.amax(dim=0))
        del part_w
    scales = torch.where(amax > 0.0, amax / E4M3_MAX, 1.0)
    if existing_sf_nn is not None:
        scales = torch.maximum(scales, existing_sf_nn.view(-1))
    scales = scales.clamp_min(1e-12)
    return scales.unsqueeze(0).contiguous(), (1.0 / scales).contiguous()


def prealloc_bwd_fp8_scratch(device: torch.device, numel_a: int, numel_b: int = 0) -> None:
    """Pre-allocate up to 2 per-device FP8 scratch slots (e.g., ``w_gu`` + ``w_down``) for Hopper reconstruction."""
    idx = device.index or 0
    slots = _bwd_fp8_scratch.setdefault(idx, [])
    targets = [numel_a, numel_b] if numel_b > 0 else [numel_a]
    for i, need in enumerate(targets):
        if i < len(slots):
            if slots[i][1].device != device or slots[i][1].numel() < need:
                slots[i] = [None, torch.empty((need,), device=device, dtype=torch.float8_e4m3fn)]
        else:
            slots.append([None, torch.empty((need,), device=device, dtype=torch.float8_e4m3fn)])


def release_frozen_fp8_scratch() -> None:
    """Release any cached per-device FP8 backward reconstruction scratch buffers."""
    _bwd_fp8_scratch.clear()


def _reconstruct_scaled_mm_nn(
    w_fp8: FrozenFP8Weight, *, want_aug: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    assert w_fp8.data_nt is not None and w_fp8.sf_nt is not None
    assert w_fp8.sf_nn is not None and w_fp8.inv_sf_nn is not None
    n, k = w_fp8.n, w_fp8.k
    use_aug = bool(want_aug and w_fp8.n_bwd_aug_tail > 0 and w_fp8.bwd_aug_q is not None)
    k_eff = k + (w_fp8.n_bwd_aug_tail if use_aug else 0)
    need = n * k_eff
    dev = w_fp8.data_nt.device
    idx = dev.index or 0
    slots = _bwd_fp8_scratch.setdefault(idx, [])
    sf_out = w_fp8.sf_nn if use_aug else w_fp8.sf_nn[:, :k]
    key = (w_fp8.data_nt.data_ptr(), n, k_eff, w_fp8.version_key, use_aug, _hopper_bwd_aug_epoch[0] if use_aug else 0)
    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing:
        for i, entry in enumerate(slots):
            if entry[0] == key and entry[1].device == dev and entry[1].numel() >= need:
                if i != 0:
                    slots.insert(0, slots.pop(i))
                return entry[1][:need].view(k_eff, n), sf_out
    # Select the LRU slot that already fits ``need`` to avoid regrowing a smaller secondary slot.
    pick = -1
    for i in range(len(slots) - 1, -1, -1):
        if slots[i][1].device == dev and slots[i][1].numel() >= need:
            pick = i
            break
    if pick >= 0:
        entry = slots.pop(pick)
        buf = entry[1]
    elif len(slots) < 2:
        buf = torch.empty((need,), device=dev, dtype=torch.float8_e4m3fn)
    else:
        slots.pop()
        buf = torch.empty((need,), device=dev, dtype=torch.float8_e4m3fn)
    nn_view = buf[:need].view(k_eff, n)
    nn_base = nn_view[:k]
    _reconstruct_colwise_from_rowwise_kernel[(triton.cdiv(n, 64), triton.cdiv(k, 128))](
        w_fp8.data_nt,
        w_fp8.sf_nt.view(-1),
        w_fp8.inv_sf_nn,
        nn_base,
        n,
        k,
        w_fp8.data_nt.stride(0),
        w_fp8.data_nt.stride(1),
        nn_base.stride(0),
        nn_base.stride(1),
        BN=64,
        BK=128,
        FMAX=E4M3_MAX,
        num_warps=4,
        num_stages=2,
    )
    if use_aug:
        assert w_fp8.bwd_aug_q is not None
        nn_view[k:].copy_(w_fp8.bwd_aug_q)
    slots.insert(0, [None if capturing else key, buf])
    return nn_view, sf_out


def drop_cached_bwd_fp8(w_fp8: FrozenFP8Weight) -> FrozenFP8Weight:
    """Release cached Hopper ``data_nn`` storage in place while retaining overflow-free on-the-fly reconstruction."""
    if w_fp8.backend != "scaled_mm" or w_fp8.data_nt is None or w_fp8.sf_nt is None:
        return w_fp8
    if w_fp8.data_nn is None and w_fp8.inv_sf_nn is not None:
        return w_fp8
    existing_base_sf = w_fp8.sf_nn[:, : w_fp8.k] if w_fp8.sf_nn is not None else None
    sf_base, inv_sf_nn = _col_scales_for_reconstruct(w_fp8.data_nt, w_fp8.sf_nt, existing_sf_nn=existing_base_sf)
    bwd_aug_q = w_fp8.bwd_aug_q
    if w_fp8.n_bwd_aug_tail > 0:
        sf_nn = torch.ones((1, w_fp8.k + w_fp8.n_bwd_aug_tail), device=sf_base.device, dtype=torch.float32)
        sf_nn[0, : w_fp8.k].copy_(sf_base.view(-1))
        if w_fp8.sf_nn is not None and w_fp8.sf_nn.shape[1] == w_fp8.k + w_fp8.n_bwd_aug_tail:
            sf_nn[0, w_fp8.k :].copy_(w_fp8.sf_nn[0, w_fp8.k :])
        if bwd_aug_q is None:
            if w_fp8.data_nn is not None and w_fp8.data_nn.shape[0] == w_fp8.k + w_fp8.n_bwd_aug_tail:
                bwd_aug_q = w_fp8.data_nn[w_fp8.k :].contiguous()
            else:
                bwd_aug_q = torch.zeros(
                    (w_fp8.n_bwd_aug_tail, w_fp8.n), device=sf_base.device, dtype=torch.float8_e4m3fn
                )
    else:
        sf_nn = sf_base
    return FrozenFP8Weight(
        backend=w_fp8.backend,
        data_nt=w_fp8.data_nt,
        sf_nt=w_fp8.sf_nt,
        data_nn=None,
        sf_nn=sf_nn,
        n=w_fp8.n,
        k=w_fp8.k,
        version_key=w_fp8.version_key,
        inv_sf_nn=inv_sf_nn,
        k_aug_tail=w_fp8.k_aug_tail,
        n_bwd_aug_tail=w_fp8.n_bwd_aug_tail,
        bwd_aug_q=bwd_aug_q,
    )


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
    inv_sf_nn: torch.Tensor | None = None
    k_aug_tail: int = 0
    n_bwd_aug_tail: int = 0
    bwd_aug_q: torch.Tensor | None = None

    def has_bwd(self) -> bool:
        return self.sf_nn is not None and (
            self.data_nn is not None
            or (self.backend == "scaled_mm" and self.data_nt is not None and self.sf_nt is not None and self.inv_sf_nn is not None)
        )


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
    align = 128 if backend == "deepgemm" else (32 if backend == "mxfp8" else 16)
    return n >= align and k >= align and (n % align == 0) and (k % align == 0)


def pack_frozen_weight_fp8(
    weight: torch.Tensor,
    *,
    sources: tuple[torch.Tensor, ...] = (),
    need_fwd: bool = True,
    need_bwd: bool = True,
    backend: str | None = None,
    reconstruct_bwd: bool = False,
    k_aug_tail: int = 0,
    n_bwd_aug_tail: int = 0,
) -> FrozenFP8Weight | None:
    """Quantize an immutable ``[N, K]`` BF16 weight once for cached FP8 forward and/or input-adjoint GEMMs."""
    resolved = frozen_fp8_backend(weight.device) if backend is None else backend
    if not _is_eligible_weight(weight, resolved):
        return None
    n, k = weight.shape
    vkey = frozen_weight_version_key(weight, sources)
    if resolved == "mxfp8":
        data_nt = sf_nt = data_nn = sf_nn = None
        tail_eff = k_aug_tail if (need_fwd and k_aug_tail > 0 and k % 128 == 0 and k_aug_tail % 128 == 0) else 0
        if need_fwd:
            data_nt, sf_nt = cast_1x32_mxfp8_swizzled(
                weight, floor=1e-12, k_pad_tail=tail_eff, zero_tail=(tail_eff > 0)
            )
        if need_bwd:
            data_nn, sf_nn = cast_1x32_mxfp8_swizzled(weight.t().contiguous(), floor=1e-12)
        return FrozenFP8Weight(
            backend="mxfp8",
            data_nt=data_nt,
            sf_nt=sf_nt,
            data_nn=data_nn,
            sf_nn=sf_nn,
            n=n,
            k=k,
            version_key=vkey,
            k_aug_tail=tail_eff,
        )
    if resolved == "deepgemm":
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
    data_nt = sf_nt = data_nn = sf_nn = inv_sf_nn = bwd_aug_q = None
    bwd_tail_eff = (
        n_bwd_aug_tail if (need_bwd and n_bwd_aug_tail > 0 and n_bwd_aug_tail % 16 == 0 and k % 16 == 0 and n % 16 == 0) else 0
    )
    if need_fwd:
        wq_nt, ws_nt = cast_rowwise_fp8(weight)
        data_nt, sf_nt = wq_nt, ws_nt.t().contiguous()
    if need_bwd:
        if reconstruct_bwd and data_nt is not None and sf_nt is not None:
            sf_base, inv_sf_nn = _col_scales_for_reconstruct(data_nt, sf_nt, weight=weight)
            if bwd_tail_eff > 0:
                sf_nn = torch.ones((1, k + bwd_tail_eff), device=weight.device, dtype=torch.float32)
                sf_nn[0, :k].copy_(sf_base.view(-1))
                bwd_aug_q = torch.zeros((bwd_tail_eff, n), device=weight.device, dtype=torch.float8_e4m3fn)
            else:
                sf_nn = sf_base
        else:
            data_nn, sf_nn = _cast_colwise_transposed_fp8(weight, n_bwd_aug_tail=bwd_tail_eff)
    return FrozenFP8Weight(
        backend="scaled_mm",
        data_nt=data_nt,
        sf_nt=sf_nt,
        data_nn=data_nn,
        sf_nn=sf_nn,
        n=n,
        k=k,
        version_key=vkey,
        inv_sf_nn=inv_sf_nn,
        n_bwd_aug_tail=bwd_tail_eff,
        bwd_aug_q=bwd_aug_q,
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
    stride_q,
    sf_stride_m,
    sf_stride_g,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    HAS_DROP: tl.constexpr,
    MXFP8: tl.constexpr,
    ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Single-pass ``silu(g)*u`` emitting bit-exact ``1x128`` or ``1x32`` UE8M0 FP8 and ``fmix32``-dropped BF16."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = r < rows
    r64 = r.to(tl.int64)
    g = tl.program_id(1)
    base_c = g * (GROUPS * 128)
    offs = tl.arange(0, 128)
    packed = tl.zeros((ROWS,), dtype=tl.int32)
    out_dt = sw_drop_ptr.dtype.element_ty
    thr_u32 = thresh_u16.to(tl.uint32)
    seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR) if HAS_DROP else tl.full((), 0, tl.uint32)
    rm_u32 = (base_row + r).to(tl.uint32)
    m_tile = r64 // 128
    m_sub = (r64 % 128) // 32
    m_in32 = r64 % 32
    for j in tl.static_range(GROUPS):
        c0 = base_c + j * 128
        c = c0 + offs
        mask = rmask[:, None] & (c < inter_dim)[None, :]
        gv = tl.load(gu_ptr + r64[:, None] * stride_gu + c[None, :], mask=mask, other=0.0).to(tl.float32)
        uv = tl.load(gu_ptr + r64[:, None] * stride_gu + inter_dim + c[None, :], mask=mask, other=0.0).to(tl.float32)
        sw_bf = ((gv * tl.sigmoid(gv)) * uv).to(out_dt)
        sw_f32 = sw_bf.to(tl.float32)
        if MXFP8:
            sw_32 = tl.reshape(sw_f32, (ROWS, 4, 32))
            exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(sw_32), axis=2), FLOOR, FMAX)
            q = tl.reshape((sw_32 * inv[:, :, None]).to(tl.float8e4nv), (ROWS, 128))
            tl.store(q_ptr + r64[:, None] * stride_q + c[None, :], q, mask=mask)
            exp_u32 = (exp & 0xFF).to(tl.uint32)
            even, odd = tl.split(tl.reshape(exp_u32, (ROWS, 2, 2)))
            lo16, hi16 = tl.split(even | (odd << 8))
            sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)
            g_tile = g * GROUPS + j
            sf_idx = (m_tile * sf_stride_m + g_tile) * 128 + m_in32 * 4 + m_sub
            tl.store(sf_i32_ptr + sf_idx, sf_word, mask=rmask & (g_tile < sf_stride_m))
        else:
            exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(sw_f32), axis=1), FLOOR, FMAX)
            q = (sw_f32 * inv[:, None]).to(tl.float8e4nv)
            tl.store(q_ptr + r64[:, None] * stride_q + c[None, :], q, mask=mask)
            valid_blk = c0 < inter_dim
            packed = packed | tl.where(valid_blk, (exp & 0xFF) << (8 * j), 0)
        if HAS_DROP:
            keep = fmix32_pair_keep_2d(rm_u32, c0, inter_dim, seed_u32, thr_u32, 128, True)
            sw_out = tl.where(keep, sw_f32 * drop_scale, 0.0).to(out_dt)
            tl.store(sw_drop_ptr + r64[:, None] * stride_sw + c[None, :], sw_out, mask=mask)
        else:
            tl.store(sw_drop_ptr + r64[:, None] * stride_sw + c[None, :], sw_bf, mask=mask)
    if not MXFP8:
        tl.store(sf_i32_ptr + r64 * sf_stride_m + g.to(tl.int64) * sf_stride_g, packed, mask=rmask)


def fused_swiglu_fwd_fp8_drop(
    gate_up: torch.Tensor,
    *,
    sw_out: torch.Tensor | None = None,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    floor: float = 1e-4,
    backend: str = "deepgemm",
    k_pad_tail: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``sw = silu(gate)*up`` once, emitting ``(sw_drop, q_fp8, sf)`` directly from registers."""
    rows, two_i = gate_up.shape
    inter = two_i // 2
    sw_drop = (
        sw_out[:rows]
        if (sw_out is not None and sw_out.shape[0] >= rows and sw_out.shape[1] == inter)
        else torch.empty((rows, inter), device=gate_up.device, dtype=gate_up.dtype)
    )
    is_mx = backend == "mxfp8"
    q_width = inter + (k_pad_tail if is_mx else 0)
    q = torch.empty((rows, q_width), device=gate_up.device, dtype=torch.float8_e4m3fn)
    if is_mx:
        m_pad = ((rows + 127) // 128) * 128
        k_sf_pad = ((q_width // 32 + 3) // 4) * 4
        sf_u8 = torch.empty((m_pad, k_sf_pad), device=gate_up.device, dtype=torch.uint8)
        if k_sf_pad != (q_width // 32):
            sf_u8.zero_()
        elif m_pad != rows:
            sf_u8[(rows // 128) * 128 :].zero_()
        sf_arg = sf_u8.view(torch.int32)
        sf_ret = sf_u8.view(torch.float8_e8m0fnu)
        rows_blk, groups = 16, 2
        grid = (triton.cdiv(rows, rows_blk), triton.cdiv(inter // 128, groups))
        sf_sm, sf_sg = k_sf_pad // 4, 1
    else:
        ng = triton.cdiv(inter // 128, 4)
        m_aligned = (rows + 3) // 4 * 4
        sf_full = torch.empty((ng, m_aligned), device=gate_up.device, dtype=torch.int32)
        if m_aligned != rows:
            sf_full[:, rows:].zero_()
        sf_arg = sf_full.t()[:rows, :]
        sf_ret = sf_arg
        rows_blk, groups = 8, 4
        grid = (triton.cdiv(rows, rows_blk), ng)
        sf_sm, sf_sg = sf_arg.stride(0), sf_arg.stride(1)
    if rows == 0:
        return sw_drop, q, sf_ret
    has_drop = drop_p > 0.0
    seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, gate_up.device)
    _swiglu_fwd_fp8_drop_kernel[grid](
        gate_up,
        sw_drop,
        q,
        sf_arg,
        seed_ptr,
        rows,
        inter,
        gate_up.stride(0),
        sw_drop.stride(0),
        q.stride(0),
        sf_sm,
        sf_sg,
        int(base_row),
        drop_threshold_u16(drop_p),
        float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
        seed_i,
        HAS_SEED_PTR=has_seed_ptr,
        HAS_DROP=has_drop,
        MXFP8=is_mx,
        ROWS=rows_blk,
        GROUPS=groups,
        FLOOR=floor,
        FMAX=E4M3_MAX,
        num_warps=4,
    )
    return sw_drop, q, sf_ret


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _swiglu_fwd_b128_mxfp8_drop_kernel(
    gu_ptr,
    sw_drop_ptr,
    q_fp8_ptr,
    sf_i32_ptr,
    b128_q_ptr,
    b128_s_ptr,
    seed_ptr,
    rows,
    inter_dim,
    n_groups,
    stride_gu,
    stride_sw,
    stride_q,
    stride_bq,
    stride_bs,
    sf_stride_m,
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
    """4-in-1 elementwise SwiGLU + Block-128 INT8 + MXFP8 1x32 SWIZZLE_32_4_4 + fmix32-Drop (64 regs, 0 spills)."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = r < rows
    r64 = r.to(tl.int64)
    grp = tl.program_id(1)
    c0 = grp * 128
    c = c0 + tl.arange(0, 128)
    mask = rmask[:, None] & (c < inter_dim)[None, :]
    out_dt = sw_drop_ptr.dtype.element_ty

    gv = tl.load(gu_ptr + r64[:, None] * stride_gu + c[None, :], mask=mask, other=0.0).to(tl.float32)
    uv = tl.load(gu_ptr + r64[:, None] * stride_gu + inter_dim + c[None, :], mask=mask, other=0.0).to(tl.float32)

    sg = tl.maximum(tl.max(tl.abs(gv), axis=1) * (1.0 / 127.0), 1e-12)
    su = tl.maximum(tl.max(tl.abs(uv), axis=1) * (1.0 / 127.0), 1e-12)
    qg = libdevice.rint(tl.clamp(gv * (1.0 / sg[:, None]), -127.0, 127.0)).to(tl.int8)
    qu = libdevice.rint(tl.clamp(uv * (1.0 / su[:, None]), -127.0, 127.0)).to(tl.int8)
    tl.store(b128_q_ptr + r64[:, None] * stride_bq + c[None, :], qg, mask=mask)
    tl.store(b128_q_ptr + r64[:, None] * stride_bq + inter_dim + c[None, :], qu, mask=mask)
    gmask = rmask & (grp < n_groups)
    tl.store(b128_s_ptr + r64 * stride_bs + grp, sg, mask=gmask)
    tl.store(b128_s_ptr + r64 * stride_bs + n_groups + grp, su, mask=gmask)

    sw_bf = ((gv * tl.sigmoid(gv)) * uv).to(out_dt)
    sw_f32 = sw_bf.to(tl.float32)
    sw_32 = tl.reshape(sw_f32, (ROWS, 4, 32))
    exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(sw_32), axis=2), FLOOR, FMAX)
    q_fp8 = tl.reshape((sw_32 * inv[:, :, None]).to(tl.float8e4nv), (ROWS, 128))
    tl.store(q_fp8_ptr + r64[:, None] * stride_q + c[None, :], q_fp8, mask=mask)
    exp_u32 = (exp & 0xFF).to(tl.uint32)
    even, odd = tl.split(tl.reshape(exp_u32, (ROWS, 2, 2)))
    lo16, hi16 = tl.split(even | (odd << 8))
    sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)
    m_tile = r64 // 128
    m_sub = (r64 % 128) // 32
    m_in32 = r64 % 32
    sf_idx = (m_tile * sf_stride_m + grp) * 128 + m_in32 * 4 + m_sub
    tl.store(sf_i32_ptr + sf_idx, sf_word, mask=rmask & (grp < sf_stride_m))

    if HAS_DROP:
        thr_u32 = thresh_u16.to(tl.uint32)
        seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        keep = fmix32_pair_keep_2d((base_row + r).to(tl.uint32), c0, inter_dim, seed_u32, thr_u32, 128, True)
        sw_out = tl.where(keep, sw_f32 * drop_scale, 0.0).to(out_dt)
        tl.store(sw_drop_ptr + r64[:, None] * stride_sw + c[None, :], sw_out, mask=mask)
    else:
        tl.store(sw_drop_ptr + r64[:, None] * stride_sw + c[None, :], sw_bf, mask=mask)


def fused_swiglu_fwd_b128_fp8_drop(
    gate_up: torch.Tensor,
    *,
    sw_out: torch.Tensor | None = None,
    packed_out: torch.Tensor | None = None,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    floor: float = 1e-4,
    k_pad_tail: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(sw_drop, q_fp8, sf_mxfp8, packed_b128_u8)`` in one register pass (``r8_g1_w2``, bit-exact)."""
    rows, two_i = gate_up.shape
    inter = two_i // 2
    n_groups = inter // 128
    row_bytes = 2 * inter + 2 * n_groups * 4
    sw_drop = (
        sw_out[:rows]
        if (sw_out is not None and sw_out.shape[0] >= rows and sw_out.shape[1] == inter)
        else torch.empty((rows, inter), device=gate_up.device, dtype=gate_up.dtype)
    )
    packed = (
        torch.empty((rows, row_bytes), device=gate_up.device, dtype=torch.uint8)
        if packed_out is None
        else packed_out
    )
    q_width = inter + k_pad_tail
    q_fp8 = torch.empty((rows, q_width), device=gate_up.device, dtype=torch.float8_e4m3fn)
    m_pad = ((rows + 127) // 128) * 128
    k_sf_pad = ((q_width // 32 + 3) // 4) * 4
    sf_u8 = torch.empty((m_pad, k_sf_pad), device=gate_up.device, dtype=torch.uint8)
    if k_sf_pad != (q_width // 32):
        sf_u8.zero_()
    elif m_pad != rows:
        sf_u8[(rows // 128) * 128 :].zero_()
    sf_ret = sf_u8.view(torch.float8_e8m0fnu)
    if rows == 0:
        return sw_drop, q_fp8, sf_ret, packed
    bq_view = packed.view(torch.int8)[:, : 2 * inter]
    bs_view = packed.view(torch.float32)[:, inter // 2 :]
    has_drop = drop_p > 0.0
    seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, gate_up.device)
    grid = (triton.cdiv(rows, 8), n_groups)
    _swiglu_fwd_b128_mxfp8_drop_kernel[grid](
        gate_up,
        sw_drop,
        q_fp8,
        sf_u8.view(torch.int32),
        bq_view,
        bs_view,
        seed_ptr,
        rows,
        inter,
        n_groups,
        gate_up.stride(0),
        sw_drop.stride(0),
        q_fp8.stride(0),
        bq_view.stride(0),
        bs_view.stride(0),
        k_sf_pad // 4,
        int(base_row),
        drop_threshold_u16(drop_p) if has_drop else 0,
        float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
        seed_i,
        HAS_SEED_PTR=has_seed_ptr,
        HAS_DROP=has_drop,
        ROWS=8,
        FLOOR=floor,
        FMAX=E4M3_MAX,
        num_warps=2,
    )
    return sw_drop, q_fp8, sf_ret, packed


@triton.jit(do_not_specialize=["rows", "base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _swiglu_fwd_b32_int4_mxfp8_drop_kernel(
    gu_ptr,
    sw_drop_ptr,
    q_fp8_ptr,
    sf_i32_ptr,
    b32_q_ptr,
    b32_s_ptr,
    seed_ptr,
    rows,
    inter_dim,
    n_groups_32,
    stride_gu,
    stride_sw,
    stride_q,
    stride_bq,
    stride_bs,
    sf_stride_m,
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
    """4-in-1 SwiGLU + Block-32 INT4 ([-7..+7], fp16 scale) + MXFP8 1x32 SWIZZLE_32_4_4 + fmix32-Drop (64 regs)."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = r < rows
    r64 = r.to(tl.int64)
    grp = tl.program_id(1)
    c0 = grp * 128
    c = c0 + tl.arange(0, 128)
    mask = rmask[:, None] & (c < inter_dim)[None, :]
    out_dt = sw_drop_ptr.dtype.element_ty

    gv = tl.load(gu_ptr + r64[:, None] * stride_gu + c[None, :], mask=mask, other=0.0).to(tl.float32)
    uv = tl.load(gu_ptr + r64[:, None] * stride_gu + inter_dim + c[None, :], mask=mask, other=0.0).to(tl.float32)

    gv_32 = tl.reshape(gv, (ROWS, 4, 32))
    sg_h = tl.maximum(tl.max(tl.abs(gv_32), axis=2) * (1.0 / 7.0), 1e-6).to(tl.float16)
    inv_sg = 1.0 / sg_h.to(tl.float32)
    qg_i = (libdevice.rint(tl.clamp(gv_32 * inv_sg[:, :, None], -7.0, 7.0)).to(tl.int32) + 8).to(tl.uint8)
    qg_lo, qg_hi = tl.split(tl.reshape(qg_i, (ROWS, 64, 2)))
    qg_pk = qg_lo | (qg_hi << 4)

    uv_32 = tl.reshape(uv, (ROWS, 4, 32))
    su_h = tl.maximum(tl.max(tl.abs(uv_32), axis=2) * (1.0 / 7.0), 1e-6).to(tl.float16)
    inv_su = 1.0 / su_h.to(tl.float32)
    qu_i = (libdevice.rint(tl.clamp(uv_32 * inv_su[:, :, None], -7.0, 7.0)).to(tl.int32) + 8).to(tl.uint8)
    qu_lo, qu_hi = tl.split(tl.reshape(qu_i, (ROWS, 64, 2)))
    qu_pk = qu_lo | (qu_hi << 4)

    pk_c = grp * 64 + tl.arange(0, 64)
    pk_mask = rmask[:, None] & (pk_c < (inter_dim // 2))[None, :]
    tl.store(b32_q_ptr + r64[:, None] * stride_bq + pk_c[None, :], qg_pk, mask=pk_mask)
    tl.store(b32_q_ptr + r64[:, None] * stride_bq + (inter_dim // 2) + pk_c[None, :], qu_pk, mask=pk_mask)

    sc_c = grp * 4 + tl.arange(0, 4)
    sc_mask = rmask[:, None] & (sc_c < n_groups_32)[None, :]
    tl.store(b32_s_ptr + r64[:, None] * stride_bs + sc_c[None, :], sg_h, mask=sc_mask)
    tl.store(b32_s_ptr + r64[:, None] * stride_bs + n_groups_32 + sc_c[None, :], su_h, mask=sc_mask)

    sw_bf = ((gv * tl.sigmoid(gv)) * uv).to(out_dt)
    sw_f32 = sw_bf.to(tl.float32)
    sw_32 = tl.reshape(sw_f32, (ROWS, 4, 32))
    exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(sw_32), axis=2), FLOOR, FMAX)
    q_fp8 = tl.reshape((sw_32 * inv[:, :, None]).to(tl.float8e4nv), (ROWS, 128))
    tl.store(q_fp8_ptr + r64[:, None] * stride_q + c[None, :], q_fp8, mask=mask)
    exp_u32 = (exp & 0xFF).to(tl.uint32)
    even, odd = tl.split(tl.reshape(exp_u32, (ROWS, 2, 2)))
    lo16, hi16 = tl.split(even | (odd << 8))
    sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)
    m_tile = r64 // 128
    m_sub = (r64 % 128) // 32
    m_in32 = r64 % 32
    sf_idx = (m_tile * sf_stride_m + grp) * 128 + m_in32 * 4 + m_sub
    tl.store(sf_i32_ptr + sf_idx, sf_word, mask=rmask & (grp < sf_stride_m))

    if HAS_DROP:
        thr_u32 = thresh_u16.to(tl.uint32)
        seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        keep = fmix32_pair_keep_2d((base_row + r).to(tl.uint32), c0, inter_dim, seed_u32, thr_u32, 128, True)
        sw_out = tl.where(keep, sw_f32 * drop_scale, 0.0).to(out_dt)
        tl.store(sw_drop_ptr + r64[:, None] * stride_sw + c[None, :], sw_out, mask=mask)
    else:
        tl.store(sw_drop_ptr + r64[:, None] * stride_sw + c[None, :], sw_bf, mask=mask)


def fused_swiglu_fwd_b32_int4_fp8_drop(
    gate_up: torch.Tensor,
    *,
    sw_out: torch.Tensor | None = None,
    packed_out: torch.Tensor | None = None,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
    floor: float = 1e-4,
    k_pad_tail: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(sw_drop, q_fp8, sf_mxfp8, packed_b32_int4_u8)`` in one register pass (``r8_w2``, bit-exact)."""
    rows, two_i = gate_up.shape
    inter = two_i // 2
    n_groups_128 = inter // 128
    n_groups_32 = inter // 32
    row_bytes = inter + 2 * n_groups_32 * 2
    sw_drop = (
        sw_out[:rows]
        if (sw_out is not None and sw_out.shape[0] >= rows and sw_out.shape[1] == inter)
        else torch.empty((rows, inter), device=gate_up.device, dtype=gate_up.dtype)
    )
    packed = (
        torch.empty((rows, row_bytes), device=gate_up.device, dtype=torch.uint8)
        if packed_out is None
        else packed_out
    )
    q_width = inter + k_pad_tail
    q_fp8 = torch.empty((rows, q_width), device=gate_up.device, dtype=torch.float8_e4m3fn)
    m_pad = ((rows + 127) // 128) * 128
    k_sf_pad = ((q_width // 32 + 3) // 4) * 4
    sf_u8 = torch.empty((m_pad, k_sf_pad), device=gate_up.device, dtype=torch.uint8)
    if k_sf_pad != (q_width // 32):
        sf_u8.zero_()
    elif m_pad != rows:
        sf_u8[(rows // 128) * 128 :].zero_()
    sf_ret = sf_u8.view(torch.float8_e8m0fnu)
    if rows == 0:
        return sw_drop, q_fp8, sf_ret, packed
    bq_view = packed[:, :inter]
    bs_view = packed.view(torch.float16)[:, inter // 2 :]
    has_drop = drop_p > 0.0
    seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, gate_up.device)
    grid = (triton.cdiv(rows, 8), n_groups_128)
    _swiglu_fwd_b32_int4_mxfp8_drop_kernel[grid](
        gate_up,
        sw_drop,
        q_fp8,
        sf_u8.view(torch.int32),
        bq_view,
        bs_view,
        seed_ptr,
        rows,
        inter,
        n_groups_32,
        gate_up.stride(0),
        sw_drop.stride(0),
        q_fp8.stride(0),
        bq_view.stride(0),
        bs_view.stride(0),
        k_sf_pad // 4,
        int(base_row),
        drop_threshold_u16(drop_p) if has_drop else 0,
        float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
        seed_i,
        HAS_SEED_PTR=has_seed_ptr,
        HAS_DROP=has_drop,
        ROWS=8,
        FLOOR=floor,
        FMAX=E4M3_MAX,
        num_warps=2,
    )
    return sw_drop, q_fp8, sf_ret, packed


def frozen_fp8_mm_nt_prequant(
    aq: torch.Tensor,
    asf: torch.Tensor,
    w_fp8: FrozenFP8Weight,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``x @ W^T`` directly from caller-quantized ``(aq, asf)`` (DeepGEMM ``1x128`` or MXFP8 ``1x32``)."""
    assert w_fp8.data_nt is not None and w_fp8.sf_nt is not None
    if aq.shape[0] == 0:
        return out if out is not None else torch.empty((0, w_fp8.n), device=aq.device, dtype=torch.bfloat16)
    if w_fp8.backend == "mxfp8":
        return _mxfp8_mm_nt(aq, asf, w_fp8.data_nt, w_fp8.sf_nt, out=out)
    dg = _deep_gemm_dense()
    assert dg is not None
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
    want_aug: bool = False,
) -> torch.Tensor:
    """Compute Hopper ``torch._scaled_mm`` ``dy @ W`` directly from caller-quantized rowwise FP8 ``(aq, asf)``."""
    assert w_fp8.backend == "scaled_mm" and w_fp8.has_bwd()
    use_aug = bool(want_aug and w_fp8.n_bwd_aug_tail > 0 and (w_fp8.data_nn is not None or w_fp8.bwd_aug_q is not None))
    k_eff = w_fp8.k + (w_fp8.n_bwd_aug_tail if use_aug else 0)
    if aq.shape[0] == 0:
        return out if out is not None else torch.empty((0, k_eff), device=aq.device, dtype=torch.bfloat16)
    if w_fp8.data_nn is not None:
        wq_kn = w_fp8.data_nn if use_aug else w_fp8.data_nn[: w_fp8.k]
        wsf = w_fp8.sf_nn if use_aug else w_fp8.sf_nn[:, : w_fp8.k]
    else:
        wq_kn, wsf = _reconstruct_scaled_mm_nn(w_fp8, want_aug=use_aug)
    if out is not None and out.is_contiguous() and out.dtype == torch.bfloat16:
        torch._scaled_mm(aq, wq_kn.t(), scale_a=asf, scale_b=wsf, out_dtype=torch.bfloat16, out=out)
        return out
    res = torch._scaled_mm(aq, wq_kn.t(), scale_a=asf, scale_b=wsf, out_dtype=torch.bfloat16)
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
    MXFP8: tl.constexpr,
    N_BLKS: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Zero-reshape native-2D ``(N_BLKS, 128)`` sandwich RMSNorm emitting ``1x128`` or ``1x32`` UE8M0 FP8."""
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
    if MXFP8:
        h_32 = tl.reshape(h_f32, (N_BLKS, 4, 32))
        exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(h_32), axis=2), FLOOR, FMAX)
        q = tl.reshape((h_32 * inv[:, :, None]).to(tl.float8e4nv), (N_BLKS, 128))
        tl.store(q_ptr + row * stride_q + cols, q, mask=mask)
        exp_u32 = (exp & 0xFF).to(tl.uint32)
        even, odd = tl.split(tl.reshape(exp_u32, (N_BLKS, 2, 2)))
        lo16, hi16 = tl.split(even | (odd << 8))
        sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)
        m_tile = row // 128
        m_sub = (row % 128) // 32
        m_in32 = row % 32
        sf_idx = (m_tile * ng + g.to(tl.int64)) * 128 + m_in32 * 4 + m_sub
        tl.store(sf_ptr + sf_idx, sf_word, mask=(g * 128 < hidden) & (g < ng))
    else:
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


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _post_norm_res_pre_norm_mxfp8_fwd_tiled(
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
    stride_h_drop,
    ng,
    eps_post,
    eps_pre,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_DROP: tl.constexpr,
    HAS_DROP: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    HIDDEN: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Sub-frame 512-wide (16x32 = 4 SWIZZLE_32_4_4 int32 words/tile) MXFP8 sandwich norm (64 regs, 0 spills)."""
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

    seed_u32 = (
        resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        if (WRITE_DROP and HAS_DROP)
        else tl.full((), 0, tl.uint32)
    )
    q_off = row * stride_q
    hd_off = row * stride_h_drop
    m_tile = row // 128
    m_sub = (row % 128) // 32
    m_in32 = row % 32
    sf_base = (m_tile * ng) * 128 + m_in32 * 4 + m_sub
    for g in tl.static_range(0, HIDDEN // 512):
        c0 = g * 512
        cols = c0 + tl.arange(0, 512)
        xm = tl.load(x_mid_ptr + row_off + cols, eviction_policy="evict_first").to(tl.float32)
        w_pre = tl.load(w_pre_ptr + cols, eviction_policy="evict_last").to(tl.float32)
        h_dt = ((xm * rstd_pre) * (1.0 + w_pre)).to(out_dt)
        h_f32 = h_dt.to(tl.float32)
        val_3d = tl.reshape(h_f32, (4, 4, 32))
        exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(val_3d), axis=2), FLOOR, FMAX)
        q_1d = tl.reshape((val_3d * inv[:, :, None]).to(tl.float8e4nv), (512,))
        tl.store(q_ptr + q_off + cols, q_1d, eviction_policy="evict_first")
        exp_u32 = (exp & 0xFF).to(tl.uint32)
        even, odd = tl.split(tl.reshape(exp_u32, (4, 2, 2)))
        lo16, hi16 = tl.split(even | (odd << 8))
        sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)
        g_tiles = (g * 4 + tl.arange(0, 4)).to(tl.int64)
        tl.store(sf_ptr + sf_base + g_tiles * 128, sf_word)
        if WRITE_DROP:
            if HAS_DROP:
                keep = fmix32_pair_keep_row(
                    base_row + row, c0, HIDDEN, seed_u32, thresh_u16.to(tl.uint32), 512, EVEN_WIDTH
                )
                h_dt = tl.where(keep, h_f32 * drop_scale, 0.0).to(h_drop_ptr.dtype.element_ty)
            tl.store(h_drop_ptr + hd_off + cols, h_dt, eviction_policy="evict_first")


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
    backend: str = "deepgemm",
    _num_warps: int | None = None,
    k_pad_tail: int = 0,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(x_mid_or_None, h_q_fp8, h_sf, rstd_post, rstd_pre)`` skipping BF16 ``h_next`` write."""
    rows, hidden = y.shape
    x_mid = (torch.empty_like(y) if x_mid_out is None else x_mid_out) if write_x_mid else y
    is_mx = backend == "mxfp8"
    q_width = hidden + (k_pad_tail if is_mx else 0)
    q = (
        q_out[:rows]
        if (q_out is not None and q_out.shape[0] >= rows and q_out.shape[1] == q_width)
        else torch.empty((rows, q_width), device=y.device, dtype=torch.float8_e4m3fn)
    )
    if is_mx:
        m_pad = ((rows + 127) // 128) * 128
        k_sf_pad = ((q_width // 32 + 3) // 4) * 4
        sf_u8 = torch.empty((m_pad, k_sf_pad), device=y.device, dtype=torch.uint8)
        if k_sf_pad != (q_width // 32):
            sf_u8.zero_()
        elif m_pad != rows:
            sf_u8[(rows // 128) * 128 :].zero_()
        sf_arg = sf_u8.view(torch.int32)
        sf_ret = sf_u8.view(torch.float8_e8m0fnu)
        ng_arg = k_sf_pad // 4
        sf_sm, sf_sg = 1, 1
    else:
        ng_arg = triton.cdiv(hidden // 128, 4)
        m_aligned = (rows + 3) // 4 * 4
        sf_full = torch.empty((ng_arg, m_aligned), device=y.device, dtype=torch.int32)
        if m_aligned != rows:
            sf_full[:, rows:].zero_()
        sf_arg = sf_full.t()[:rows, :]
        sf_ret = sf_arg
        sf_sm, sf_sg = sf_arg.stride(0), sf_arg.stride(1)
    write_drop = h_next_drop_out is not None
    has_drop = write_drop and drop_p > 0.0
    h_drop = h_next_drop_out if write_drop else y
    rstd_post = torch.empty(rows, device=y.device, dtype=torch.float32)
    rstd_pre = torch.empty(rows, device=y.device, dtype=torch.float32)
    if rows == 0:
        return (x_mid if write_x_mid else None), q, sf_ret, rstd_post, rstd_pre
    seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, y.device)
    if (
        is_mx
        and write_x_mid
        and (rows >= 2048 or _num_warps == 2)
        and hidden >= 1024
        and hidden % 512 == 0
        and residual.stride(0) == y.stride(0) == x_mid.stride(0)
        and ng_arg == q_width // 128
    ):
        _post_norm_res_pre_norm_mxfp8_fwd_tiled[(rows,)](
            residual,
            y,
            w_post,
            w_pre,
            x_mid,
            q,
            sf_arg,
            h_drop,
            rstd_post,
            rstd_pre,
            seed_ptr,
            y.stride(0),
            q.stride(0),
            h_drop.stride(0),
            ng_arg,
            eps_post,
            eps_pre,
            int(base_row),
            drop_threshold_u16(drop_p) if has_drop else 0,
            float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
            seed_i,
            HAS_SEED_PTR=has_seed_ptr,
            WRITE_DROP=write_drop,
            HAS_DROP=has_drop,
            EVEN_WIDTH=True,
            HIDDEN=hidden,
            FLOOR=floor,
            FMAX=E4M3_MAX,
            num_warps=(_num_warps if _num_warps is not None else 2),
        )
        return x_mid, q, sf_ret, rstd_post, rstd_pre
    n_blks = max(4, triton.next_power_of_2(triton.cdiv(hidden, 128)))
    one_pass_warps = _num_warps if _num_warps is not None else (16 if (is_mx and hidden > 4096) else 8)
    _post_norm_res_pre_norm_fp8_fwd_1pass[(rows,)](
        residual,
        y,
        w_post,
        w_pre,
        x_mid,
        q,
        sf_arg,
        h_drop,
        rstd_post,
        rstd_pre,
        seed_ptr,
        y.stride(0),
        q.stride(0),
        sf_sm,
        sf_sg,
        h_drop.stride(0),
        hidden,
        ng_arg,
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
        MXFP8=is_mx,
        N_BLKS=n_blks,
        FLOOR=floor,
        FMAX=E4M3_MAX,
        num_warps=one_pass_warps,
    )
    return (x_mid if write_x_mid else None), q, sf_ret, rstd_post, rstd_pre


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
    MXFP8: tl.constexpr,
    ROWS: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Single-pass ``attn * sigmoid(gate)`` emitting ``1x128`` or ``1x32`` UE8M0 FP8 and ``fmix32``-dropped BF16."""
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
    m_tile = r64 // 128
    m_sub = (r64 % 128) // 32
    m_in32 = r64 % 32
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
        if MXFP8:
            g_32 = tl.reshape(gated_f32, (ROWS, 4, 32))
            exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(g_32), axis=2), FLOOR, FMAX)
            q = tl.reshape((g_32 * inv[:, :, None]).to(tl.float8e4nv), (ROWS, 128))
            tl.store(q_ptr + r64[:, None] * stride_q + c[None, :], q, mask=mask)
            exp_u32 = (exp & 0xFF).to(tl.uint32)
            even, odd = tl.split(tl.reshape(exp_u32, (ROWS, 2, 2)))
            lo16, hi16 = tl.split(even | (odd << 8))
            sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)
            g_tile = g * 4 + j
            sf_idx = (m_tile * sf_stride_m + g_tile) * 128 + m_in32 * 4 + m_sub
            tl.store(sf_ptr + sf_idx, sf_word, mask=rmask & (g_tile < sf_stride_m) & (c0 < width))
        else:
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
    if not MXFP8:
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
    backend: str = "deepgemm",
    k_pad_tail: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute ``attn * sigmoid(gate)`` directly into ``(q_fp8, sf, gate_save_or_None)`` + ``drop_out``."""
    rows, width = attn_out.shape
    ng = triton.cdiv(width // 128, 4)
    is_mx = backend == "mxfp8"
    q_width = width + (k_pad_tail if is_mx else 0)
    q = (
        q_out[:rows]
        if (q_out is not None and q_out.shape[0] >= rows and q_out.shape[1] == q_width)
        else torch.empty((rows, q_width), device=attn_out.device, dtype=torch.float8_e4m3fn)
    )
    if is_mx:
        m_pad = ((rows + 127) // 128) * 128
        k_sf_pad = ((q_width // 32 + 3) // 4) * 4
        sf_u8 = torch.empty((m_pad, k_sf_pad), device=attn_out.device, dtype=torch.uint8)
        if k_sf_pad != (q_width // 32):
            sf_u8.zero_()
        elif m_pad != rows:
            sf_u8[(rows // 128) * 128 :].zero_()
        sf_arg = sf_u8.view(torch.int32)
        sf_ret = sf_u8.view(torch.float8_e8m0fnu)
        sf_sm, sf_sg = k_sf_pad // 4, 1
    else:
        m_aligned = (rows + 3) // 4 * 4
        sf_full = torch.empty((ng, m_aligned), device=attn_out.device, dtype=torch.int32)
        if m_aligned != rows:
            sf_full[:, rows:].zero_()
        sf_arg = sf_full.t()[:rows, :]
        sf_ret = sf_arg
        sf_sm, sf_sg = sf_arg.stride(0), sf_arg.stride(1)
    gate_save = torch.empty((rows, width), device=attn_out.device, dtype=attn_out.dtype) if save_gate else None
    if rows == 0:
        return q, sf_ret, gate_save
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
        sf_arg,
        drop_arg,
        seed_ptr,
        rows,
        width,
        attn_out.stride(0),
        gate_view.stride(0),
        gate_save_arg.stride(0),
        q.stride(0),
        sf_sm,
        sf_sg,
        drop_arg.stride(0),
        int(base_row),
        drop_threshold_u16(drop_p) if has_drop else 0,
        float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
        seed_i,
        HAS_SEED_PTR=has_seed_ptr,
        SAVE_GATE=save_gate,
        WRITE_DROP=write_drop,
        HAS_DROP=has_drop,
        MXFP8=is_mx,
        ROWS=8,
        FLOOR=floor,
        FMAX=E4M3_MAX,
        num_warps=4,
    )
    return q, sf_ret, gate_save


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _post_norm_res_pre_norm_nvfp4_fwd_tiled(
    res_ptr,
    y_ptr,
    w_post_ptr,
    w_pre_ptr,
    inv_sq_ptr,
    x_mid_ptr,
    q_ptr,
    sf_ptr,
    ring_ptr,
    out_s_glob_ptr,
    step_ptr,
    h_drop_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    seed_ptr,
    stride_row,
    stride_h_drop,
    eps_post,
    eps_pre,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    WRITE_DROP: tl.constexpr,
    HAS_DROP: tl.constexpr,
    HAS_INV_SQ: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    HIDDEN: tl.constexpr,
    TOTAL_K: tl.constexpr,
    K_SF_PAD: tl.constexpr,
    HEADROOM: tl.constexpr,
):
    """Sub-frame 512-wide 3-pass sandwich norm emitting delayed-scale NVFP4 (with optional static ``inv_sq``)
    and exact unscaled ``fmix32``-dropped BF16 ``h_drop`` for LoRA-A."""
    row = tl.program_id(0).to(tl.int64)
    row_off = row * stride_row
    out_dt = x_mid_ptr.dtype.element_ty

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
    if row == 0:
        tl.store(out_s_glob_ptr, s_glob)
        tl.store(ring_ptr + clear_idx, prev_i32 & 0)
        tl.store(ring_ptr + 3, prev_i32, mask=is_valid)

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

    seed_u32 = (
        resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        if (WRITE_DROP and HAS_DROP)
        else tl.full((), 0, tl.uint32)
    )
    hd_off = row * stride_h_drop
    row_max = tl.full((), 0.0, tl.float32)
    for g in tl.static_range(0, HIDDEN // 512):
        c0 = g * 512
        cols = c0 + tl.arange(0, 512)
        xm = tl.load(x_mid_ptr + row_off + cols, eviction_policy="evict_first").to(tl.float32)
        w_pre = tl.load(w_pre_ptr + cols, eviction_policy="evict_last").to(tl.float32)
        h_dt = ((xm * rstd_pre) * (1.0 + w_pre)).to(out_dt)
        h_f32 = h_dt.to(tl.float32)
        if HAS_INV_SQ:
            inv_s = tl.load(inv_sq_ptr + cols, eviction_policy="evict_last").to(tl.float32)
            q_in = (h_f32 * inv_s).to(out_dt).to(tl.float32)
        else:
            q_in = h_f32
        bmax = nvfp4_emit_1d_block_vec4(
            q_in, row, c0, HIDDEN, TOTAL_K, q_ptr, sf_ptr, s_glob, inv_s_glob, K_SF_PAD, 512
        )
        row_max = tl.maximum(row_max, bmax)
        if WRITE_DROP:
            if HAS_DROP:
                keep = fmix32_pair_keep_row(
                    base_row + row, c0, HIDDEN, seed_u32, thresh_u16.to(tl.uint32), 512, EVEN_WIDTH
                )
                h_dt = tl.where(keep, h_f32 * drop_scale, 0.0).to(h_drop_ptr.dtype.element_ty)
            tl.store(h_drop_ptr + hd_off + cols, h_dt, eviction_policy="evict_first")
    row_max_safe = tl.where((row_max == row_max) & (row_max < 1e30), row_max, 0.0)
    row_max_i32 = row_max_safe.to(tl.int32, bitcast=True)
    if row_max_i32 > tl.load(ring_ptr + write_idx, cache_modifier=".cg"):
        tl.atomic_max(ring_ptr + write_idx, row_max_i32)


def fused_post_norm_res_pre_norm_nvfp4_fwd(
    residual: torch.Tensor,
    y: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
    *,
    plan: Nvfp4DelayedPrequantPlan,
    inv_sq: torch.Tensor | None = None,
    x_mid_out: torch.Tensor | None = None,
    h_next_drop_out: torch.Tensor | None = None,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(x_mid, rstd_post, rstd_pre)`` while emitting delayed-scale NVFP4 into ``plan`` and optional ``h_drop``."""
    rows, hidden = y.shape
    if y.stride(1) != 1 or residual.stride(1) != 1 or residual.stride(0) != y.stride(0):
        y = y.contiguous()
        residual = residual.contiguous()
    x_mid = torch.empty_like(y) if x_mid_out is None else x_mid_out
    if x_mid.stride(1) != 1 or x_mid.stride(0) != y.stride(0):
        raise ValueError(
            f"x_mid_out stride {x_mid.stride()} must match y stride {y.stride()} with unit inner stride"
        )
    rstd_post = torch.empty((rows,), device=y.device, dtype=torch.float32)
    rstd_pre = torch.empty((rows,), device=y.device, dtype=torch.float32)
    if rows == 0:
        return x_mid, rstd_post, rstd_pre
    write_drop = h_next_drop_out is not None
    has_drop = write_drop and drop_p > 0.0
    h_drop_arg = h_next_drop_out if write_drop else x_mid
    if h_drop_arg.stride(1) != 1:
        raise ValueError(f"h_next_drop_out requires unit inner stride, got {h_drop_arg.stride()}")
    inv_sq_arg = inv_sq if inv_sq is not None else w_pre
    seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, y.device)
    _post_norm_res_pre_norm_nvfp4_fwd_tiled[(rows,)](
        residual,
        y,
        w_post,
        w_pre,
        inv_sq_arg,
        x_mid,
        plan.out_q,
        plan.out_sf,
        plan.ring,
        plan.s_glob_buf,
        plan.step_ptr,
        h_drop_arg,
        rstd_post,
        rstd_pre,
        seed_ptr,
        y.stride(0),
        h_drop_arg.stride(0),
        float(eps_post),
        float(eps_pre),
        int(base_row),
        drop_threshold_u16(drop_p) if has_drop else 0,
        float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
        seed_i,
        HAS_SEED_PTR=has_seed_ptr,
        WRITE_DROP=write_drop,
        HAS_DROP=has_drop,
        HAS_INV_SQ=(inv_sq is not None),
        EVEN_WIDTH=(hidden % 2 == 0),
        HIDDEN=hidden,
        TOTAL_K=int(plan.out_q.shape[1]) * 2,
        K_SF_PAD=int(plan.k_sf_pad),
        HEADROOM=float(plan.headroom),
        num_warps=4,
    )
    return x_mid, rstd_post, rstd_pre


@triton.jit(do_not_specialize=["base_row", "thresh_u16", "drop_scale", "drop_seed"])
def _swiglu_fwd_nvfp4_drop_kernel(
    gu_ptr,
    sw_drop_ptr,
    out_q_ptr,
    out_sf_ptr,
    ring_ptr,
    out_s_glob_ptr,
    step_ptr,
    b128_q_ptr,
    b128_s_ptr,
    seed_ptr,
    rows,
    inter_dim,
    n_groups,
    stride_gu,
    stride_sw,
    stride_bq,
    stride_bs,
    base_row,
    thresh_u16,
    drop_scale,
    drop_seed,
    HAS_SEED_PTR: tl.constexpr,
    HAS_DROP: tl.constexpr,
    SAVE_B128: tl.constexpr,
    SAVE_B32_INT4: tl.constexpr,
    ROWS: tl.constexpr,
    TOTAL_K: tl.constexpr,
    K_SF_PAD: tl.constexpr,
    HEADROOM: tl.constexpr,
):
    """Single-pass SwiGLU + delayed-scale NVFP4 1x16 SWIZZLE_32_4_4 + fmix32-Drop (+ optional B128 INT8 or B32 INT4 save)."""
    pid_m = tl.program_id(0)
    grp = tl.program_id(1)
    r = pid_m * ROWS + tl.arange(0, ROWS)
    rmask = r < rows
    r64 = r.to(tl.int64)
    c0 = grp * 128
    c = c0 + tl.arange(0, 128)
    mask = rmask[:, None] & (c < inter_dim)[None, :]
    out_dt = sw_drop_ptr.dtype.element_ty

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
    if pid_m == 0 and grp == 0:
        tl.store(out_s_glob_ptr, s_glob)
        tl.store(ring_ptr + clear_idx, prev_i32 & 0)
        tl.store(ring_ptr + 3, prev_i32, mask=is_valid)

    gv = tl.load(gu_ptr + r64[:, None] * stride_gu + c[None, :], mask=mask, other=0.0).to(tl.float32)
    uv = tl.load(gu_ptr + r64[:, None] * stride_gu + inter_dim + c[None, :], mask=mask, other=0.0).to(tl.float32)

    if SAVE_B128:
        sg = tl.maximum(tl.max(tl.abs(gv), axis=1) * (1.0 / 127.0), 1e-12)
        su = tl.maximum(tl.max(tl.abs(uv), axis=1) * (1.0 / 127.0), 1e-12)
        qg = libdevice.rint(tl.clamp(gv * (1.0 / sg[:, None]), -127.0, 127.0)).to(tl.int8)
        qu = libdevice.rint(tl.clamp(uv * (1.0 / su[:, None]), -127.0, 127.0)).to(tl.int8)
        tl.store(b128_q_ptr + r64[:, None] * stride_bq + c[None, :], qg, mask=mask)
        tl.store(b128_q_ptr + r64[:, None] * stride_bq + inter_dim + c[None, :], qu, mask=mask)
        gmask = rmask & (grp < n_groups)
        tl.store(b128_s_ptr + r64 * stride_bs + grp, sg, mask=gmask)
        tl.store(b128_s_ptr + r64 * stride_bs + n_groups + grp, su, mask=gmask)
    elif SAVE_B32_INT4:
        gv_32 = tl.reshape(gv, (ROWS, 4, 32))
        sg_h = tl.maximum(tl.max(tl.abs(gv_32), axis=2) * (1.0 / 7.0), 1e-6).to(tl.float16)
        inv_sg = 1.0 / sg_h.to(tl.float32)
        qg_i = (libdevice.rint(tl.clamp(gv_32 * inv_sg[:, :, None], -7.0, 7.0)).to(tl.int32) + 8).to(tl.uint8)
        qg_lo, qg_hi = tl.split(tl.reshape(qg_i, (ROWS, 64, 2)))
        qg_pk = qg_lo | (qg_hi << 4)

        uv_32 = tl.reshape(uv, (ROWS, 4, 32))
        su_h = tl.maximum(tl.max(tl.abs(uv_32), axis=2) * (1.0 / 7.0), 1e-6).to(tl.float16)
        inv_su = 1.0 / su_h.to(tl.float32)
        qu_i = (libdevice.rint(tl.clamp(uv_32 * inv_su[:, :, None], -7.0, 7.0)).to(tl.int32) + 8).to(tl.uint8)
        qu_lo, qu_hi = tl.split(tl.reshape(qu_i, (ROWS, 64, 2)))
        qu_pk = qu_lo | (qu_hi << 4)

        pk_c = grp * 64 + tl.arange(0, 64)
        pk_mask = rmask[:, None] & (pk_c < (inter_dim // 2))[None, :]
        tl.store(b128_q_ptr + r64[:, None] * stride_bq + pk_c[None, :], qg_pk, mask=pk_mask)
        tl.store(b128_q_ptr + r64[:, None] * stride_bq + (inter_dim // 2) + pk_c[None, :], qu_pk, mask=pk_mask)

        sc_c = grp * 4 + tl.arange(0, 4)
        sc_mask = rmask[:, None] & (sc_c < n_groups)[None, :]
        tl.store(b128_s_ptr + r64[:, None] * stride_bs + sc_c[None, :], sg_h, mask=sc_mask)
        tl.store(b128_s_ptr + r64[:, None] * stride_bs + n_groups + sc_c[None, :], su_h, mask=sc_mask)

    sw_bf = ((gv * tl.sigmoid(gv)) * uv).to(out_dt)
    sw_f32 = sw_bf.to(tl.float32)

    sw_e, sw_o = tl.split(tl.reshape(sw_f32, (ROWS, 8, 8, 2)))
    g_max_raw = tl.maximum(tl.max(tl.abs(sw_e), axis=2), tl.max(tl.abs(sw_o), axis=2))
    cta_max = tl.max(tl.where(rmask[:, None], g_max_raw, 0.0))
    g_max = tl.maximum(g_max_raw, 1e-12)
    s_f8 = tl.minimum((g_max * (1.0 / 6.0)) * inv_s_glob, 448.0).to(tl.float8e4nv)
    inv_eff_s = (1.0 / tl.maximum(s_f8.to(tl.float32) * s_glob, 1e-12))[:, :, None]
    packed_u32 = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[sw_e * inv_eff_s, sw_o * inv_eff_s],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    packed_2d = tl.reshape(packed_u32.to(tl.uint8), (ROWS, 64))
    qk_offs = (c0 // 2) + tl.arange(0, 64)
    tl.store(
        out_q_ptr + r64[:, None] * (TOTAL_K // 2) + qk_offs[None, :],
        packed_2d,
        mask=rmask[:, None] & (qk_offs[None, :] < (inter_dim // 2)),
    )
    m_tile = r64 // 128
    m_quad = (r64 % 128) // 32
    m_in32 = r64 % 32
    s_3d = tl.reshape(s_f8, (ROWS, 2, 4))
    q_idx = grp * 2 + tl.arange(0, 2)
    g4 = tl.arange(0, 4)
    sf_idx = (
        (m_tile[:, None, None] * (K_SF_PAD // 4) + q_idx[None, :, None].to(tl.int64)) * 512
        + m_in32[:, None, None] * 16
        + m_quad[:, None, None] * 4
        + g4[None, None, :]
    )
    sf_m = rmask[:, None, None] & ((q_idx[None, :, None] * 4 + g4[None, None, :]) < (inter_dim // 16))
    tl.store(out_sf_ptr + sf_idx, s_3d, mask=sf_m)

    cta_max_safe = tl.where((cta_max == cta_max) & (cta_max < 1e30), cta_max, 0.0)
    cta_max_i32 = cta_max_safe.to(tl.int32, bitcast=True)
    if cta_max_i32 > tl.load(ring_ptr + write_idx, cache_modifier=".cg"):
        tl.atomic_max(ring_ptr + write_idx, cta_max_i32)

    if HAS_DROP:
        thr_u32 = thresh_u16.to(tl.uint32)
        seed_u32 = resolve_seed_u32(drop_seed, seed_ptr, HAS_SEED_PTR)
        keep = fmix32_pair_keep_2d((base_row + r).to(tl.uint32), c0, inter_dim, seed_u32, thr_u32, 128, True)
        sw_out = tl.where(keep, sw_f32 * drop_scale, 0.0).to(out_dt)
        tl.store(sw_drop_ptr + r64[:, None] * stride_sw + c[None, :], sw_out, mask=mask)
    else:
        tl.store(sw_drop_ptr + r64[:, None] * stride_sw + c[None, :], sw_bf, mask=mask)


def fused_swiglu_fwd_nvfp4_drop(
    gate_up: torch.Tensor,
    *,
    plan: Nvfp4DelayedPrequantPlan,
    sw_out: torch.Tensor | None = None,
    packed_out: torch.Tensor | None = None,
    save_b128: bool = False,
    save_b32_int4: bool = False,
    drop_p: float = 0.0,
    drop_seed: int | torch.Tensor = 0,
    base_row: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute ``sw_drop`` (+ optional B128 INT8 or B32 INT4 packed ``gate_up``) while emitting delayed-scale NVFP4."""
    if save_b128 and save_b32_int4:
        raise ValueError("save_b128 and save_b32_int4 are mutually exclusive")
    rows, two_i = gate_up.shape
    inter = two_i // 2
    n_groups = inter // 128
    n_groups_32 = inter // 32
    sw_drop = (
        sw_out[:rows]
        if (sw_out is not None and sw_out.shape[0] >= rows and sw_out.shape[1] == inter)
        else torch.empty((rows, inter), device=gate_up.device, dtype=gate_up.dtype)
    )
    packed: torch.Tensor | None = None
    save_packed = save_b128 or save_b32_int4
    if save_b128:
        row_bytes = 2 * inter + 2 * n_groups * 4
        packed = (
            torch.empty((rows, row_bytes), device=gate_up.device, dtype=torch.uint8)
            if packed_out is None
            else packed_out
        )
    elif save_b32_int4:
        row_bytes = inter + 2 * n_groups_32 * 2
        packed = (
            torch.empty((rows, row_bytes), device=gate_up.device, dtype=torch.uint8)
            if packed_out is None
            else packed_out
        )
    if rows == 0:
        return sw_drop, packed
    if save_b128:
        assert packed is not None
        bq_view = packed.view(torch.int8)[:, : 2 * inter]
        bs_view = packed.view(torch.float32)[:, inter // 2 :]
        n_grp_arg, rows_blk, warps = n_groups, 8, 2
    elif save_b32_int4:
        assert packed is not None
        bq_view = packed[:, :inter]
        bs_view = packed.view(torch.float16)[:, inter // 2 :]
        n_grp_arg, rows_blk, warps = n_groups_32, 8, 2
    else:
        bq_view = gate_up
        bs_view = plan.s_glob_buf
        n_grp_arg, rows_blk, warps = n_groups, 16, 4
    has_drop = drop_p > 0.0
    seed_i, seed_ptr, has_seed_ptr = split_drop_seed(drop_seed, gate_up.device)
    _swiglu_fwd_nvfp4_drop_kernel[(triton.cdiv(rows, rows_blk), n_groups)](
        gate_up,
        sw_drop,
        plan.out_q,
        plan.out_sf,
        plan.ring,
        plan.s_glob_buf,
        plan.step_ptr,
        bq_view,
        bs_view,
        seed_ptr,
        rows,
        inter,
        n_grp_arg,
        gate_up.stride(0),
        sw_drop.stride(0),
        bq_view.stride(0) if save_packed else 0,
        bs_view.stride(0) if save_packed else 0,
        int(base_row),
        drop_threshold_u16(drop_p) if has_drop else 0,
        float(1.0 / (1.0 - drop_p)) if has_drop else 1.0,
        seed_i,
        HAS_SEED_PTR=has_seed_ptr,
        HAS_DROP=has_drop,
        SAVE_B128=save_b128,
        SAVE_B32_INT4=save_b32_int4,
        ROWS=rows_blk,
        TOTAL_K=int(plan.out_q.shape[1]) * 2,
        K_SF_PAD=int(plan.k_sf_pad),
        HEADROOM=float(plan.headroom),
        num_warps=warps,
    )
    return sw_drop, packed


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
    if backend == "mxfp8":
        if w_fp8 is not None and w_fp8.data_nt is not None:
            wq, wsf = w_fp8.data_nt, w_fp8.sf_nt
            k_tail = w_fp8.k_aug_tail
        else:
            packed = pack_frozen_weight_fp8(raw_w, need_fwd=True, need_bwd=False, backend="mxfp8")
            assert packed is not None
            wq, wsf = packed.data_nt, packed.sf_nt
            k_tail = 0
        aq, asf = cast_1x32_mxfp8_swizzled(x, floor=1e-4, k_pad_tail=k_tail, zero_tail=(k_tail > 0))
        return _mxfp8_mm_nt(aq, asf, wq, wsf, out=out)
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
    want_aug: bool = False,
) -> torch.Tensor:
    """Compute ``dy @ W`` (``[M, N] @ [N, K] -> [M, K]`` BF16) using cached or streamed frozen FP8 weights."""
    m, n = dy.shape
    use_aug = bool(
        want_aug
        and w_fp8 is not None
        and w_fp8.backend == "scaled_mm"
        and w_fp8.n_bwd_aug_tail > 0
        and (w_fp8.data_nn is not None or w_fp8.bwd_aug_q is not None)
    )
    if m == 0:
        k_out = (w_fp8.k + (w_fp8.n_bwd_aug_tail if use_aug else 0)) if w_fp8 is not None else raw_w.shape[1]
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
            (w_fp8 is not None and w_fp8.has_bwd())
            or (raw_resident and _is_eligible_weight(raw_w, backend))
        )
    )
    if not can_fp8:
        assert raw_w is not None, "raw_w required when FP8 path is ineligible"
        if out is not None and out.shape == (m, raw_w.shape[1]):
            return torch.mm(dy, raw_w, out=out)
        return torch.mm(dy, raw_w)
    if backend == "mxfp8":
        if w_fp8 is not None and w_fp8.data_nn is not None:
            wq_kn, wsf = w_fp8.data_nn, w_fp8.sf_nn
        else:
            packed = pack_frozen_weight_fp8(raw_w, need_fwd=False, need_bwd=True, backend="mxfp8")
            assert packed is not None
            wq_kn, wsf = packed.data_nn, packed.sf_nn
        aq, asf = cast_1x32_mxfp8_swizzled(dy, floor=0.0)
        return _mxfp8_mm_nt(aq, asf, wq_kn, wsf, out=out)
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
        wq_kn = w_fp8.data_nn if use_aug else w_fp8.data_nn[: w_fp8.k]
        wsf = w_fp8.sf_nn if use_aug else w_fp8.sf_nn[:, : w_fp8.k]
    elif w_fp8 is not None and w_fp8.has_bwd():
        wq_kn, wsf = _reconstruct_scaled_mm_nn(w_fp8, want_aug=use_aug)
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
        if (
            self.weight.requires_grad
            or not input.is_cuda
            or input.dtype != torch.bfloat16
            or type(self.weight.data) is not torch.Tensor
        ):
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
            or type(base.weight.data) is not torch.Tensor
            or base.weight.requires_grad
        ):
            continue
        base.__class__ = _FrozenFP8BaseLinear
        base._halo_fp8_cache = []
        base._halo_fp8_mode = mode
        base._halo_fp8_min_m = min_m
        patched += 1
    return patched

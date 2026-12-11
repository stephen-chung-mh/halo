"""Blackwell native 4-bit NVFP4 frozen-base backward adjoint matmuls (opt-in via ``HALO_NVFP4_FROZEN_BWD``).

Keeps forward passes and all trainable adapter paths exact while packing frozen ``[K, N]`` weights into MSE-optimal
1x16 E4M3-scaled E2M1 blocks and quantizing incoming cotangents in a single Blackwell PTX pass."""

from __future__ import annotations

import logging
import weakref
from collections import OrderedDict
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.multiprocessing.reductions import StorageWeakRef

from halo.env import env_flag, env_int, env_str

logger = logging.getLogger(__name__)

_ENV_NAME = "HALO_NVFP4_FROZEN_BWD"
_FWD_ENV_NAME = "HALO_NVFP4_FROZEN_FWD"
_W_AUG_ENV_NAME = "HALO_NVFP4_W_AUG"
_W_BWD_AUG_ENV_NAME = "HALO_NVFP4_W_BWD_AUG"
NVFP4_W_AUG_GAUGE = 4.0
NVFP4_W_AUG_GAUGE_INV = 0.25
_OFF_VALUES = frozenset({"", "0", "off", "false", "no"})
_ALL_VALUES = frozenset({"1", "on", "true", "yes", "all"})
_VALID_MODES = {
    "down": (frozenset({"down"}), False),
    "mlp": (frozenset({"down", "gu", "mlp"}), False),
    "all": (frozenset({"all", "down", "gu", "mlp", "o", "qkv", "qkvg"}), False),
    "down_dyn": (frozenset({"down"}), True),
    "mlp_dyn": (frozenset({"down", "gu", "mlp"}), True),
    "all_dyn": (frozenset({"all", "down", "gu", "mlp", "o", "qkv", "qkvg"}), True),
}
_FWD_VALID_MODES = {
    "gu_prefix": frozenset({"gu"}),
    "mlp_prefix": frozenset({"gu", "down"}),
}

_MSE_ALPHAS = (0.72, 0.80, 0.88, 0.94, 1.00)
# Real 60-step 30B cotangent telemetry showed up to ~19-32x consecutive-step amax jumps; 16x covers >99.5% of jumps
# with zero saturation while preserving >1,790x normal (14,300x subnormal) downward E4M3 dynamic range.
_DELAYED_HEADROOM = 16.0
# Forward activations have much tighter step-to-step amax variance (<1.5x); 4x gives 4x spike immunity with 4x better
# downward E4M3 dynamic range than 16x.
NVFP4_FWD_DELAYED_HEADROOM = 4.0
_PACK_CHUNK_ROWS = 2048

_CacheKey = tuple[StorageWeakRef, int, tuple[int, int], tuple[int, int], torch.dtype, torch.device]
_SlotKey = _CacheKey | tuple[str, StorageWeakRef, int, tuple[int, int], tuple[int, int], torch.dtype, torch.device]

# Lowercase mutable module caches (Halo convention: UPPER_SNAKE is immutable only).
_device_support_cache: dict[int, bool] = {}
_packed_weight_cache: OrderedDict[_CacheKey, PackedNvfp4Weight] = OrderedDict()
_slot_state_cache: dict[_SlotKey, _WeightSlotState] = {}
_const_ring_steps: dict[int, torch.Tensor] = {}
_graph_ring_step: dict[int, torch.Tensor] = {}
_cache_max_entries: list[int | None] = [None]
_warned_modes: set[str] = set()
_warned_fwd_modes: set[str] = set()
_active_graph_captures: list[Nvfp4GraphPhaseTable] = []


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def nvfp4_bwd_mode() -> str:
    """Normalized ``HALO_NVFP4_FROZEN_BWD`` setting: ``off``, ``auto`` (default), ``down``, ``mlp``, ``all``, or ``*_dyn``."""
    raw = (env_str(_ENV_NAME, "auto") or "auto").strip().lower()
    if raw in _OFF_VALUES:
        return "off"
    if raw == "auto":
        return "auto"
    if raw in _ALL_VALUES:
        return "all"
    if raw in _VALID_MODES:
        return raw
    if raw not in _warned_modes:
        _warned_modes.add(raw)
        logger.warning(
            f"Ignoring invalid {_ENV_NAME}={raw!r} "
            "(expected off/auto/down/mlp/all/down_dyn/mlp_dyn/all_dyn); using 'off'."
        )
    return "off"


def nvfp4_fwd_mode() -> str:
    """Normalized ``HALO_NVFP4_FROZEN_FWD`` setting: ``off``, ``auto`` (default), ``gu_prefix``, or ``mlp_prefix``."""
    raw = (env_str(_FWD_ENV_NAME, "auto") or "auto").strip().lower()
    if raw in _OFF_VALUES:
        return "off"
    if raw == "auto":
        return "auto"
    if raw in _ALL_VALUES:
        return "mlp_prefix"
    if raw in _FWD_VALID_MODES:
        return raw
    if raw not in _warned_fwd_modes:
        _warned_fwd_modes.add(raw)
        logger.warning(
            f"Ignoring invalid {_FWD_ENV_NAME}={raw!r} (expected off/auto/gu_prefix/mlp_prefix/all); using 'off'."
        )
    return "off"


def nvfp4_weight_pack_mode() -> str:
    """Normalized ``HALO_NVFP4_WEIGHT_PACK`` selector: ``'bi8'`` (8-pt bimodal E4M3FN default) or ``'prod5'`` (5-alpha)."""
    raw = (env_str("HALO_NVFP4_WEIGHT_PACK", "bi8") or "bi8").strip().lower()
    return "prod5" if raw == "prod5" else "bi8"


def nvfp4_fwd_prefix_layers(num_layers: int, *, half_depth: bool = False) -> int:
    """Early-layer count for forward NVFP4, with an optional half-depth gate/up prefix."""
    if num_layers <= 0:
        return 0
    override = env_int("HALO_NVFP4_FWD_PREFIX_LAYERS", -1)
    if override >= 0:
        return min(num_layers, override)
    return max(1, num_layers // 2 if half_depth else (num_layers * 4 + 6) // 13)


def nvfp4_fwd_enabled(device: torch.device) -> bool:
    """True when explicit ``HALO_NVFP4_FROZEN_FWD`` is active and ``device`` supports native Blackwell NVFP4."""
    return nvfp4_fwd_mode() not in ("off", "auto") and supports_nvfp4_adjoint(device)


def nvfp4_w_aug_enabled() -> bool:
    """Whether Bi-Scaled Global-Scale-Invariant NVFP4 ``W_aug`` border fusion is enabled (default on when NVFP4 fwd active)."""
    return env_flag(_W_AUG_ENV_NAME, True)


def nvfp4_w_bwd_aug_enabled() -> bool:
    """Whether N-Augmented NVFP4 backward adjoint ``W_bwd_aug`` border fusion is enabled (default on for SM100 tokens > 1536)."""
    return env_flag(_W_BWD_AUG_ENV_NAME, True)


def nvfp4_fwd_role_layers(role: str, num_layers: int, *, mode: str | None = None) -> int:
    """Role-specific forward NVFP4 prefix layer count (defaults to :func:`nvfp4_fwd_prefix_layers`)."""
    if num_layers <= 0:
        return 0
    if role == "gu":
        ov = env_int("HALO_NVFP4_FWD_GU_LAYERS", -1)
        if ov >= 0:
            return min(num_layers, ov)
    elif role == "down":
        ov = env_int("HALO_NVFP4_FWD_DOWN_LAYERS", -1)
        if ov >= 0:
            return min(num_layers, ov)
    return nvfp4_fwd_prefix_layers(num_layers, half_depth=role == "gu" and mode == "mlp_half_gu")


def nvfp4_fwd_uses(
    role: str,
    layer_idx: int,
    num_layers: int,
    device: torch.device,
    *,
    mode_override: str | None = None,
) -> bool:
    """Whether frozen forward matmul for ``(role, layer_idx)`` uses depth-selective native Blackwell NVFP4."""
    mode = nvfp4_fwd_mode() if mode_override is None else mode_override
    if mode in ("off", "auto") or not supports_nvfp4_adjoint(device):
        return False
    if layer_idx < 0 or layer_idx >= nvfp4_fwd_role_layers(role, num_layers, mode=mode):
        return False
    return role in _FWD_VALID_MODES["mlp_prefix" if mode == "mlp_half_gu" else mode]


def supports_nvfp4_adjoint(device: torch.device) -> bool:
    """Whether ``device`` supports native datacenter Blackwell (SM100/SM103) two-level ``F.scaled_mm`` NVFP4."""
    if device.type != "cuda":
        return False
    idx = 0 if device.index is None else int(device.index)
    cached = _device_support_cache.get(idx)
    if cached is not None:
        return cached
    ok = False
    try:
        cap = torch.cuda.get_device_capability(device)
        ok = (
            cap[0] == 10
            and hasattr(torch, "float4_e2m1fn_x2")
            and hasattr(F, "scaled_mm")
            and hasattr(F, "ScalingType")
            and hasattr(F, "SwizzleType")
            and hasattr(F.ScalingType, "BlockWise1x16")
            and hasattr(F.ScalingType, "TensorWise")
            and hasattr(F.SwizzleType, "SWIZZLE_32_4_4")
            and hasattr(F.SwizzleType, "NO_SWIZZLE")
        )
    except (AttributeError, RuntimeError):
        ok = False
    _device_support_cache[idx] = ok
    return ok


def nvfp4_roles_for_mode(mode: str) -> frozenset[str]:
    """Return the active backward role names for a validated ``HALO_NVFP4_FROZEN_BWD`` mode."""
    entry = _VALID_MODES.get(mode)
    return entry[0] if entry is not None else frozenset()


def nvfp4_bwd_enabled(device: torch.device) -> bool:
    """True when explicit ``HALO_NVFP4_FROZEN_BWD`` is active and ``device`` supports native NVFP4 execution."""
    return nvfp4_bwd_mode() not in ("off", "auto") and supports_nvfp4_adjoint(device)


def nvfp4_bwd_uses(role: str, device: torch.device, *, mode_override: str | None = None) -> bool:
    """Whether frozen backward adjoint matmuls for ``role`` (e.g. ``down``, ``gu``, ``o``, ``qkv``) use NVFP4."""
    mode = nvfp4_bwd_mode() if mode_override is None else mode_override
    if mode in ("off", "auto") or not supports_nvfp4_adjoint(device):
        return False
    roles, _ = _VALID_MODES[mode]
    return role in roles


def estimate_nvfp4_weight_bytes(weight_kn: torch.Tensor) -> int:
    """Exact packed NVFP4 + swizzled E4M3 scale byte footprint for a frozen ``[K, N]`` weight."""
    k_dim, n_dim = int(weight_kn.shape[0]), int(weight_kn.shape[1])
    q_bytes = n_dim * (k_dim // 2)
    sf_bytes = _round_up(n_dim, 128) * _round_up(k_dim // 16, 4)
    return q_bytes + sf_bytes


def set_nvfp4_bwd_cache_limit(max_entries: int | None) -> None:
    """Bound packed weight cache entries (``None`` = persistent, ``2`` = bounded per-layer LRU for tight VRAM)."""
    if max_entries is not None and max_entries < 0:
        raise ValueError(f"max_entries must be None or >= 0, got {max_entries}")
    _cache_max_entries[0] = max_entries
    if max_entries is not None:
        while len(_packed_weight_cache) > max_entries:
            _packed_weight_cache.popitem(last=False)


def swizzle_nvfp4_scales(sf_linear: torch.Tensor) -> torch.Tensor:
    """Pack ``[R_pad, K_sf_pad]`` block scales into Blackwell ``SWIZZLE_32_4_4`` ``(128, 4)`` tile order."""
    r_pad, k_sf_pad = sf_linear.shape
    if r_pad % 128 != 0 or k_sf_pad % 4 != 0:
        raise ValueError(f"SWIZZLE_32_4_4 requires (R % 128 == 0, K_sf % 4 == 0), got {(r_pad, k_sf_pad)}")
    return (
        sf_linear.reshape(r_pad // 128, 4, 32, k_sf_pad // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(r_pad, k_sf_pad)
    )


def _encode_e2m1_ties_to_even(scaled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """IEEE round-to-nearest-even FP32 -> E2M1 4-bit codes and exact FP32 dequantized values."""
    sgn = torch.signbit(scaled).to(torch.uint8) * 8
    a = scaled.abs()
    code = torch.zeros_like(sgn)
    code = torch.where(a > 0.25, 1, code)
    code = torch.where(a >= 0.75, 2, code)
    code = torch.where(a > 1.25, 3, code)
    code = torch.where(a >= 1.75, 4, code)
    code = torch.where(a > 2.50, 5, code)
    code = torch.where(a >= 3.50, 6, code)
    code = torch.where(a > 5.00, 7, code)
    vals = torch.zeros_like(a)
    vals = torch.where(code == 1, 0.5, vals)
    vals = torch.where(code == 2, 1.0, vals)
    vals = torch.where(code == 3, 1.5, vals)
    vals = torch.where(code == 4, 2.0, vals)
    vals = torch.where(code == 5, 3.0, vals)
    vals = torch.where(code == 6, 4.0, vals)
    vals = torch.where(code == 7, 6.0, vals)
    signed_vals = torch.where(sgn > 0, -vals, vals)
    return sgn | code, signed_vals


@triton.jit
def _eval_mse_alpha(w_e, w_o, gmax, inv_s_glob, s_glob, alpha: tl.constexpr):
    """Fused Blackwell PTX ``e2m1x2`` encode + hardware ``cvt.rn.f16x2.e2m1x2`` decode + block MSE."""
    sf_c = tl.minimum((gmax * (alpha / 6.0)) * inv_s_glob, 448.0).to(tl.float8e4nv)
    eff_s = tl.maximum(sf_c.to(tl.float32) * s_glob, 1e-12)
    inv_eff_s = (1.0 / eff_s)[:, :, None]
    packed_u32, pair_err = tl.inline_asm_elementwise(
        asm=(
            "{ .reg .b8 tmp; .reg .b32 h2; .reg .b16 h0, h1; .reg .f32 d0, d1, e0, e1;"
            " cvt.rn.satfinite.e2m1x2.f32 tmp, $3, $2;"
            " cvt.rn.f16x2.e2m1x2 h2, tmp;"
            " mov.b32 {h0, h1}, h2;"
            " cvt.f32.f16 d0, h0;"
            " cvt.f32.f16 d1, h1;"
            " sub.f32 e0, d0, $2;"
            " sub.f32 e1, d1, $3;"
            " mul.f32 e0, e0, e0;"
            " fma.rn.f32 $1, e1, e1, e0;"
            " cvt.u32.u8 $0, tmp; }"
        ),
        constraints="=r,=f,f,f",
        args=[w_e * inv_eff_s, w_o * inv_eff_s],
        dtype=(tl.uint32, tl.float32),
        is_pure=True,
        pack=1,
    )
    err = tl.sum(pair_err, axis=2) * (eff_s * eff_s)
    return err, sf_c, packed_u32


@triton.jit
def _eval_mse_e4m3_u8(w_e, w_o, base_u8, delta: tl.constexpr, s_glob):
    """Evaluate exact discrete E4M3FN lattice neighbor ``clamp(base_u8 + delta, 1, 126)`` via Blackwell PTX."""
    u8_c = tl.minimum(tl.maximum(base_u8 + delta, 1), 126).to(tl.uint8)
    sf_c = u8_c.to(tl.float8e4nv, bitcast=True)
    eff_s = tl.maximum(sf_c.to(tl.float32) * s_glob, 1e-12)
    inv_eff_s = (1.0 / eff_s)[:, :, None]
    packed_u32, pair_err = tl.inline_asm_elementwise(
        asm=(
            "{ .reg .b8 tmp; .reg .b32 h2; .reg .b16 h0, h1; .reg .f32 d0, d1, e0, e1;"
            " cvt.rn.satfinite.e2m1x2.f32 tmp, $3, $2;"
            " cvt.rn.f16x2.e2m1x2 h2, tmp;"
            " mov.b32 {h0, h1}, h2;"
            " cvt.f32.f16 d0, h0;"
            " cvt.f32.f16 d1, h1;"
            " sub.f32 e0, d0, $2;"
            " sub.f32 e1, d1, $3;"
            " mul.f32 e0, e0, e0;"
            " fma.rn.f32 $1, e1, e1, e0;"
            " cvt.u32.u8 $0, tmp; }"
        ),
        constraints="=r,=f,f,f",
        args=[w_e * inv_eff_s, w_o * inv_eff_s],
        dtype=(tl.uint32, tl.float32),
        is_pure=True,
        pack=1,
    )
    err = tl.sum(pair_err, axis=2) * (eff_s * eff_s)
    return err, sf_c, packed_u32


@triton.jit(do_not_specialize=["n_rows"])
def _col_rms_and_amax_partial_kernel(
    w_ptr,
    out_sq_ptr,
    out_amax_ptr,
    n_rows,
    k_cols,
    stride_wn,
    stride_wk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SPLIT_N: tl.constexpr,
):
    """Atomic-free coalesced BF16 reduction computing partial sum(w^2) and amax(|w|) per column."""
    pid_s = tl.program_id(0)
    pid_k = tl.program_id(1)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < k_cols
    rows_per_split = tl.cdiv(n_rows, NUM_SPLIT_N)
    r_start = pid_s * rows_per_split
    r_end = tl.minimum(r_start + rows_per_split, n_rows)

    acc_sq = tl.zeros((BLOCK_K,), dtype=tl.float32)
    acc_max = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for r0 in range(r_start, r_end, BLOCK_N):
        r_offs = r0 + tl.arange(0, BLOCK_N)
        r_mask = r_offs < r_end
        vals = tl.load(
            w_ptr + r_offs[:, None].to(tl.int64) * stride_wn + k_offs[None, :].to(tl.int64) * stride_wk,
            mask=r_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_sq += tl.sum(vals * vals, axis=0)
        acc_max = tl.maximum(acc_max, tl.max(tl.abs(vals), axis=0))

    out_off = pid_s.to(tl.int64) * k_cols + k_offs
    tl.store(out_sq_ptr + out_off, acc_sq, mask=k_mask)
    tl.store(out_amax_ptr + out_off, acc_max, mask=k_mask)


@torch.no_grad()
def _weight_col_rms_and_amax(weight_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-temp per-column ``(w_col_rms, w_col_amax)`` for ``[N, K]`` weight without FP32 full-matrix copies."""
    n_dim, k_dim = int(weight_nk.shape[0]), int(weight_nk.shape[1])
    if weight_nk.is_cuda:
        num_split = 32
        part_sq = torch.empty((num_split, k_dim), device=weight_nk.device, dtype=torch.float32)
        part_am = torch.empty((num_split, k_dim), device=weight_nk.device, dtype=torch.float32)
        _col_rms_and_amax_partial_kernel[(num_split, triton.cdiv(k_dim, 128))](
            weight_nk,
            part_sq,
            part_am,
            n_dim,
            k_dim,
            weight_nk.stride(0),
            weight_nk.stride(1),
            BLOCK_N=64,
            BLOCK_K=128,
            NUM_SPLIT_N=num_split,
            num_warps=4,
        )
        w_rms = (part_sq.double().sum(dim=0) / max(n_dim, 1)).sqrt().float().clamp(min=1e-6)
        w_amax = part_am.amax(dim=0).clamp(min=1e-6)
        return w_rms, w_amax
    w_f32 = weight_nk.float()
    w_rms = w_f32.square().mean(dim=0).sqrt().clamp(min=1e-6)
    w_amax = torch.maximum(w_f32.amax(dim=0).abs(), w_f32.amin(dim=0).abs()).clamp(min=1e-6)
    return w_rms, w_amax


@triton.jit(do_not_specialize=["N"])
def _pack_nvfp4_weight_mse_kernel(
    w_ptr,
    sq_ptr,
    out_q_ptr,
    out_sf_ptr,
    s_glob_ptr,
    partials_orig_ptr,
    partials_hat_ptr,
    K,
    N,
    stride_wk,
    stride_wn,
    K_AUG,
    K_SF_PAD,
    TRANSPOSE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K_GRP: tl.constexpr,
    USE_BI8: tl.constexpr = False,
    HAS_SQ: tl.constexpr = False,
    COMPUTE_STATS: tl.constexpr = False,
):
    """Single-pass Blackwell PTX MSE weight packer with optional register ``sq[k]`` and deterministic Frobenius stats."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    K = tl.multiple_of(K, 16)
    K_AUG = tl.multiple_of(K_AUG, 16)
    K_SF_PAD = tl.multiple_of(K_SF_PAD, 4)

    s_glob = tl.load(s_glob_ptr).to(tl.float32)
    inv_s_glob = 1.0 / tl.maximum(s_glob, 1e-12)

    n_local = tl.arange(0, BLOCK_N)
    n_offs = pid_n * BLOCK_N + n_local
    n_mask = n_offs < N
    g_local = tl.arange(0, BLOCK_K_GRP)
    g_offs = pid_k * BLOCK_K_GRP + g_local
    g_mask = g_offs < (K >> 4)
    k_offs = pid_k * (BLOCK_K_GRP * 16) + tl.arange(0, BLOCK_K_GRP * 16)
    k_mask = k_offs < K

    if TRANSPOSE:
        w_kn = tl.load(
            w_ptr + k_offs[:, None].to(tl.int64) * stride_wk + n_offs[None, :].to(tl.int64) * stride_wn,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w_2d = tl.trans(w_kn)
    else:
        w_2d = tl.load(
            w_ptr + k_offs[None, :].to(tl.int64) * stride_wk + n_offs[:, None].to(tl.int64) * stride_wn,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)

    if HAS_SQ:
        sq_k = tl.load(sq_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        w_2d = (w_2d * sq_k[None, :]).to(tl.bfloat16).to(tl.float32)

    w_e, w_o = tl.split(tl.reshape(w_2d, (BLOCK_N, BLOCK_K_GRP, 8, 2)))
    gmax = tl.maximum(tl.maximum(tl.max(tl.abs(w_e), axis=2), tl.max(tl.abs(w_o), axis=2)), 1e-12)

    if USE_BI8:
        base_f8 = tl.minimum((gmax * (1.0 / 6.0)) * inv_s_glob, 448.0).to(tl.float8e4nv)
        base_u8 = tl.minimum(tl.maximum(base_f8.to(tl.uint8, bitcast=True).to(tl.int32), 1), 126)
        best_err, best_sf, best_pk = _eval_mse_e4m3_u8(w_e, w_o, base_u8, 0, s_glob)
        ec, sfc, pkc = _eval_mse_e4m3_u8(w_e, w_o, base_u8, -1, s_glob)
        bc = ec < best_err
        best_err, best_sf, best_pk = (
            tl.where(bc, ec, best_err),
            tl.where(bc, sfc, best_sf),
            tl.where(bc[:, :, None], pkc, best_pk),
        )
        ec, sfc, pkc = _eval_mse_e4m3_u8(w_e, w_o, base_u8, 1, s_glob)
        bc = ec < best_err
        best_err, best_sf, best_pk = (
            tl.where(bc, ec, best_err),
            tl.where(bc, sfc, best_sf),
            tl.where(bc[:, :, None], pkc, best_pk),
        )
        ec, sfc, pkc = _eval_mse_e4m3_u8(w_e, w_o, base_u8, 4, s_glob)
        bc = ec < best_err
        best_err, best_sf, best_pk = (
            tl.where(bc, ec, best_err),
            tl.where(bc, sfc, best_sf),
            tl.where(bc[:, :, None], pkc, best_pk),
        )
        ec, sfc, pkc = _eval_mse_e4m3_u8(w_e, w_o, base_u8, 5, s_glob)
        bc = ec < best_err
        best_err, best_sf, best_pk = (
            tl.where(bc, ec, best_err),
            tl.where(bc, sfc, best_sf),
            tl.where(bc[:, :, None], pkc, best_pk),
        )
        ec, sfc, pkc = _eval_mse_e4m3_u8(w_e, w_o, base_u8, -2, s_glob)
        bc = ec < best_err
        best_err, best_sf, best_pk = (
            tl.where(bc, ec, best_err),
            tl.where(bc, sfc, best_sf),
            tl.where(bc[:, :, None], pkc, best_pk),
        )
        ec, sfc, pkc = _eval_mse_e4m3_u8(w_e, w_o, base_u8, 3, s_glob)
        bc = ec < best_err
        best_err, best_sf, best_pk = (
            tl.where(bc, ec, best_err),
            tl.where(bc, sfc, best_sf),
            tl.where(bc[:, :, None], pkc, best_pk),
        )
        ec, sfc, pkc = _eval_mse_e4m3_u8(w_e, w_o, base_u8, 6, s_glob)
        bc = ec < best_err
        best_sf, best_pk = tl.where(bc, sfc, best_sf), tl.where(bc[:, :, None], pkc, best_pk)
    else:
        best_err, best_sf, best_pk = _eval_mse_alpha(w_e, w_o, gmax, inv_s_glob, s_glob, 0.72)

        err1, sf1, pk1 = _eval_mse_alpha(w_e, w_o, gmax, inv_s_glob, s_glob, 0.80)
        b1 = err1 < best_err
        best_err = tl.where(b1, err1, best_err)
        best_sf = tl.where(b1, sf1, best_sf)
        best_pk = tl.where(b1[:, :, None], pk1, best_pk)

        err2, sf2, pk2 = _eval_mse_alpha(w_e, w_o, gmax, inv_s_glob, s_glob, 0.88)
        b2 = err2 < best_err
        best_err = tl.where(b2, err2, best_err)
        best_sf = tl.where(b2, sf2, best_sf)
        best_pk = tl.where(b2[:, :, None], pk2, best_pk)

        err3, sf3, pk3 = _eval_mse_alpha(w_e, w_o, gmax, inv_s_glob, s_glob, 0.94)
        b3 = err3 < best_err
        best_err = tl.where(b3, err3, best_err)
        best_sf = tl.where(b3, sf3, best_sf)
        best_pk = tl.where(b3[:, :, None], pk3, best_pk)

        err4, sf4, pk4 = _eval_mse_alpha(w_e, w_o, gmax, inv_s_glob, s_glob, 1.00)
        b4 = err4 < best_err
        best_sf = tl.where(b4, sf4, best_sf)
        best_pk = tl.where(b4[:, :, None], pk4, best_pk)

    packed_2d = tl.reshape(best_pk.to(tl.uint8), (BLOCK_N, BLOCK_K_GRP * 8))
    qk_offs = pid_k * (BLOCK_K_GRP * 8) + tl.arange(0, BLOCK_K_GRP * 8)
    tl.store(
        out_q_ptr + n_offs[:, None].to(tl.int64) * (K_AUG >> 1) + qk_offs[None, :],
        packed_2d,
        mask=n_mask[:, None] & (qk_offs[None, :] < (K >> 1)),
    )

    tile_base = ((pid_n // 4) * (K_SF_PAD >> 2) + pid_k) * 512 + (pid_n % 4) * 4
    sf_idx = tile_base + n_local[:, None] * 16 + g_local[None, :]
    tl.store(out_sf_ptr + sf_idx, best_sf, mask=n_mask[:, None] & g_mask[None, :])

    if COMPUTE_STATS:
        cta_orig = tl.sum(w_2d * w_2d)
        m0 = best_pk & 7
        m1 = (best_pk >> 4) & 7
        v0 = tl.where(m0 <= 4, m0.to(tl.float32) * 0.5, tl.where(m0 == 5, 3.0, tl.where(m0 == 6, 4.0, 6.0)))
        v1 = tl.where(m1 <= 4, m1.to(tl.float32) * 0.5, tl.where(m1 == 5, 3.0, tl.where(m1 == 6, 4.0, 6.0)))
        blk_sq = v0 * v0 + v1 * v1
        eff_s = best_sf.to(tl.float32) * s_glob
        valid_ng = n_mask[:, None] & g_mask[None, :]
        cta_hat = tl.sum(tl.where(valid_ng, tl.sum(blk_sq, axis=2) * (eff_s * eff_s), 0.0))
        pid_flat = pid_n.to(tl.int64) * tl.num_programs(1) + pid_k.to(tl.int64)
        tl.store(partials_orig_ptr + pid_flat, cta_orig)
        tl.store(partials_hat_ptr + pid_flat, cta_hat)


@torch.no_grad()
def pack_nvfp4_weight_mse(
    weight_kn: torch.Tensor,
    *,
    alphas: tuple[float, ...] = _MSE_ALPHAS,
    chunk_rows: int = _PACK_CHUNK_ROWS,
    global_scale: torch.Tensor | None = None,
    k_aug_tail: int = 0,
    n_aug_tail: int = 0,
    sq: torch.Tensor | None = None,
    compute_frob_gain: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a frozen ``[K, N]`` weight into MSE-optimal NVFP4 nibbles ``[N+n_aug_tail, (K+k_aug_tail)/2]``,
    swizzled E4M3 scales, and 0D FP32 global scale (blocks along reduction axis ``K``)."""
    k_dim, n_dim = int(weight_kn.shape[0]), int(weight_kn.shape[1])
    if k_dim % 16 != 0:
        raise ValueError(f"NVFP4 packing requires K % 16 == 0, got K={k_dim}")
    if k_aug_tail < 0 or k_aug_tail % 64 != 0 or (k_aug_tail > 0 and k_dim % 64 != 0):
        raise ValueError(
            f"NVFP4 W_aug requires K % 64 == 0 and k_aug_tail % 64 == 0, got K={k_dim}, tail={k_aug_tail}"
        )
    if n_aug_tail < 0 or n_aug_tail % 128 != 0 or (n_aug_tail > 0 and n_dim % 128 != 0):
        raise ValueError(
            f"NVFP4 W_bwd_aug requires N % 128 == 0 and n_aug_tail % 128 == 0, got N={n_dim}, tail={n_aug_tail}"
        )
    device = weight_kn.device
    k_aug = k_dim + k_aug_tail
    n_aug = n_dim + n_aug_tail
    k_sf = k_dim // 16
    n_pad = _round_up(n_aug, 128)
    k_sf_pad = _round_up(k_aug // 16, 4)

    if global_scale is None:
        w_absmax = torch.maximum(weight_kn.amax().abs(), weight_kn.amin().abs()).float().clamp(min=1e-12)
        s_glob = (w_absmax * (1.0 / (6.0 * 448.0))).reshape(())
    else:
        s_glob = global_scale

    if alphas == _MSE_ALPHAS and supports_nvfp4_adjoint(device):
        q_u8 = torch.empty((n_aug, k_aug // 2), dtype=torch.uint8, device=device)
        if k_aug_tail > 0:
            q_u8[:n_dim, k_dim // 2 :].zero_()
        if n_aug_tail > 0:
            q_u8[n_dim:].zero_()
        out_sf = torch.empty((n_pad, k_sf_pad), dtype=torch.float8_e4m3fn, device=device)
        if k_aug_tail > 0 or n_aug_tail > 0 or n_pad != n_dim or k_sf_pad != k_sf:
            out_sf.zero_()
        gn, gk = triton.cdiv(n_dim, 32), triton.cdiv(k_sf, 4)
        transpose_load = int(weight_kn.stride(1)) == 1
        has_sq = sq is not None
        sq_arg = sq if has_sq else s_glob
        if compute_frob_gain:
            p_orig = torch.empty((gn * gk,), dtype=torch.float32, device=device)
            p_hat = torch.empty((gn * gk,), dtype=torch.float32, device=device)
        else:
            p_orig = s_glob
            p_hat = s_glob
        _pack_nvfp4_weight_mse_kernel[(gn, gk)](
            weight_kn,
            sq_arg,
            q_u8,
            out_sf,
            s_glob,
            p_orig,
            p_hat,
            k_dim,
            n_dim,
            weight_kn.stride(0),
            weight_kn.stride(1),
            k_aug,
            k_sf_pad,
            TRANSPOSE=transpose_load,
            BLOCK_N=32,
            BLOCK_K_GRP=4,
            USE_BI8=(nvfp4_weight_pack_mode() == "bi8"),
            HAS_SQ=has_sq,
            COMPUTE_STATS=compute_frob_gain,
            num_warps=4,
        )
        if compute_frob_gain:
            orig_sq = p_orig.double().sum()
            hat_sq = p_hat.double().sum().clamp(min=1e-24)
            g_f = (orig_sq / hat_sq).sqrt().float().clamp(0.95, 1.10)
            s_glob = (s_glob * g_f).reshape(())
        return q_u8, out_sf, s_glob

    w_nk = weight_kn.t()
    inv_s_glob = 1.0 / s_glob
    q_u8 = torch.zeros((n_aug, k_aug // 2), dtype=torch.uint8, device=device)
    sf_lin = torch.zeros((n_pad, k_sf_pad), dtype=torch.float8_e4m3fn, device=device)
    orig_sq_acc = torch.zeros((), dtype=torch.float64, device=device) if compute_frob_gain else None
    hat_sq_acc = torch.zeros((), dtype=torch.float64, device=device) if compute_frob_gain else None

    for r0 in range(0, n_dim, chunk_rows):
        r1 = min(r0 + chunk_rows, n_dim)
        rows = r1 - r0
        wc_2d = w_nk[r0:r1].contiguous().float()
        if sq is not None:
            wc_2d = (wc_2d * sq.float()).to(weight_kn.dtype).float()
        wc = wc_2d.reshape(rows, k_sf, 16)
        gmax = wc.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        best_err: torch.Tensor | None = None
        best_codes: torch.Tensor | None = None
        best_sf: torch.Tensor | None = None
        best_dq: torch.Tensor | None = None
        for alpha in alphas:
            sf_cand = ((gmax * (alpha / 6.0)) * inv_s_glob).clamp(max=448.0).to(torch.float8_e4m3fn)
            eff_s = (sf_cand.float() * s_glob).clamp(min=1e-12)
            codes, q_vals = _encode_e2m1_ties_to_even(wc / eff_s)
            dq_vals = q_vals * eff_s
            err = (dq_vals - wc).square().sum(dim=-1)
            if best_err is None:
                best_err = err
                best_codes = codes
                best_sf = sf_cand.squeeze(-1)
                best_dq = dq_vals
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
                best_sf = torch.where(better, sf_cand.squeeze(-1), best_sf)
                best_dq = torch.where(better.unsqueeze(-1), dq_vals, best_dq)
        assert best_codes is not None and best_sf is not None and best_dq is not None
        if orig_sq_acc is not None and hat_sq_acc is not None:
            orig_sq_acc = orig_sq_acc + wc.double().square().sum()
            hat_sq_acc = hat_sq_acc + best_dq.double().square().sum()
        pairs = best_codes.reshape(rows, k_dim // 2, 2)
        q_u8[r0:r1, : k_dim // 2] = pairs[..., 0] | (pairs[..., 1] << 4)
        sf_lin[r0:r1, :k_sf] = best_sf

    if orig_sq_acc is not None and hat_sq_acc is not None:
        g_f = (orig_sq_acc / hat_sq_acc.clamp(min=1e-24)).sqrt().float().clamp(0.95, 1.10)
        s_glob = (s_glob * g_f).reshape(())
    return q_u8, swizzle_nvfp4_scales(sf_lin), s_glob


@triton.jit(do_not_specialize=["M"])
def _quant_nvfp4_ptx_dyn_kernel(
    x_ptr,
    out_q_ptr,
    out_sf_ptr,
    s_glob_ptr,
    M,
    K,
    stride_xm,
    K_SF_PAD,
    BLOCK_M: tl.constexpr,
    BLOCK_K_GRP: tl.constexpr,
):
    """Single-pass Blackwell PTX ``cvt.rn.satfinite.e2m1x2.f32`` quantizer with direct ``SWIZZLE_32_4_4`` write."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    K = tl.multiple_of(K, 16)
    K_SF_PAD = tl.multiple_of(K_SF_PAD, 4)

    s_glob = tl.load(s_glob_ptr).to(tl.float32)
    inv_s_glob = 1.0 / tl.maximum(s_glob, 1e-12)

    m_local = tl.arange(0, BLOCK_M)
    m_offs = pid_m * BLOCK_M + m_local
    m_mask = m_offs < M
    m64 = m_offs.to(tl.int64)
    g_local = tl.arange(0, BLOCK_K_GRP)
    g_offs = pid_k * BLOCK_K_GRP + g_local
    g_mask = g_offs < (K >> 4)

    k_offs = pid_k * (BLOCK_K_GRP * 16) + tl.arange(0, BLOCK_K_GRP * 16)
    k_mask = k_offs < K
    x_2d = tl.load(
        x_ptr + m64[:, None] * stride_xm + k_offs[None, :],
        mask=m_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    x_e, x_o = tl.split(tl.reshape(x_2d, (BLOCK_M, BLOCK_K_GRP, 8, 2)))
    g_max = tl.maximum(tl.max(tl.abs(x_e), axis=2), tl.max(tl.abs(x_o), axis=2))
    g_max = tl.maximum(g_max, 1e-12)

    s_f8 = tl.minimum((g_max * (1.0 / 6.0)) * inv_s_glob, 448.0).to(tl.float8e4nv)
    inv_eff_s = (1.0 / tl.maximum(s_f8.to(tl.float32) * s_glob, 1e-12))[:, :, None]

    packed_u32 = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[x_e * inv_eff_s, x_o * inv_eff_s],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    packed_2d = tl.reshape(packed_u32.to(tl.uint8), (BLOCK_M, BLOCK_K_GRP * 8))
    qk_offs = pid_k * (BLOCK_K_GRP * 8) + tl.arange(0, BLOCK_K_GRP * 8)
    tl.store(
        out_q_ptr + m64[:, None] * (K >> 1) + qk_offs[None, :],
        packed_2d,
        mask=m_mask[:, None] & (qk_offs[None, :] < (K >> 1)),
    )

    g_tile = g_offs >> 2
    g_in = g_offs & 3
    sf_idx = (
        ((pid_m // 4) * (K_SF_PAD >> 2) + g_tile[None, :]) * 512
        + (pid_m % 4) * 4
        + m_local[:, None] * 16
        + g_in[None, :]
    )
    tl.store(out_sf_ptr + sf_idx, s_f8, mask=m_mask[:, None] & g_mask[None, :])


@triton.jit(do_not_specialize=["M", "HEADROOM"])
def _quant_nvfp4_ptx_delayed_kernel(
    x_ptr,
    out_q_ptr,
    out_sf_ptr,
    ring_ptr,
    out_s_glob_ptr,
    step_ptr,
    M,
    K_PREFIX,
    TOTAL_K,
    stride_xm,
    HEADROOM,
    K_SF_PAD,
    BLOCK_M: tl.constexpr,
    BLOCK_K_GRP: tl.constexpr,
    CLEAR_RING: tl.constexpr = True,
    USE_VEC4: tl.constexpr = True,
):
    """Single-pass Blackwell PTX NVFP4 quantizer with a lock-free 3-slot ``atomic_max`` delayed-scale ring.

    Supports both full quantization (``K_PREFIX == TOTAL_K, CLEAR_RING=True``) and split-producer prefix
    quantization into a shared ``[M, TOTAL_K//2]`` / ``SWIZZLE_32_4_4`` destination (``CLEAR_RING=False``)."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    K_PREFIX = tl.multiple_of(K_PREFIX, 16)
    TOTAL_K = tl.multiple_of(TOTAL_K, 16)
    K_SF_PAD = tl.multiple_of(K_SF_PAD, 4)

    step = tl.load(step_ptr) & 0x7FFFFFFF
    read_idx = step % 3
    write_idx = (step + 1) % 3
    clear_idx = (step + 2) % 3

    prev_amax_i32 = tl.load(ring_ptr + read_idx)
    prev_amax = prev_amax_i32.to(tl.float32, bitcast=True)
    is_valid = (prev_amax > 1e-9) & (prev_amax < 1e30)
    # Grid-uniform predicated load/store on slot 3: 0 readers when valid, 0 writers when invalid.
    fb_i32 = tl.load(ring_ptr + 3, mask=~is_valid, other=0)
    fb_amax = fb_i32.to(tl.float32, bitcast=True)
    fb_valid = (fb_amax > 1e-9) & (fb_amax < 1e30)
    safe_amax = tl.where(is_valid, prev_amax, tl.where(fb_valid, fb_amax, 1.0))
    s_glob = tl.maximum(safe_amax * HEADROOM * (1.0 / (6.0 * 448.0)), 1e-12)
    inv_s_glob = 1.0 / s_glob

    if CLEAR_RING and pid_m == 0 and pid_k == 0:
        tl.store(out_s_glob_ptr, s_glob)
        tl.store(ring_ptr + clear_idx, prev_amax_i32 & 0)
        tl.store(ring_ptr + 3, prev_amax_i32, mask=is_valid)

    m_local = tl.arange(0, BLOCK_M)
    m_offs = pid_m * BLOCK_M + m_local
    m_mask = m_offs < M
    g_local = tl.arange(0, BLOCK_K_GRP)
    g_offs = pid_k * BLOCK_K_GRP + g_local
    g_mask = g_offs < (K_PREFIX >> 4)

    k_offs = pid_k * (BLOCK_K_GRP * 16) + tl.arange(0, BLOCK_K_GRP * 16)
    k_mask = k_offs < K_PREFIX
    m64 = m_offs.to(tl.int64)
    x_2d = tl.load(
        x_ptr + m64[:, None] * stride_xm + k_offs[None, :],
        mask=m_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    x_e, x_o = tl.split(tl.reshape(x_2d, (BLOCK_M, BLOCK_K_GRP, 8, 2)))
    g_max_raw = tl.maximum(tl.max(tl.abs(x_e), axis=2), tl.max(tl.abs(x_o), axis=2))
    cta_max = tl.max(tl.reshape(g_max_raw, (BLOCK_M * BLOCK_K_GRP,)), axis=0)
    cta_max_safe = tl.where((cta_max == cta_max) & (cta_max < 1e30), cta_max, 0.0)
    cta_max_i32 = cta_max_safe.to(tl.int32, bitcast=True)
    if cta_max_i32 > tl.load(ring_ptr + write_idx, cache_modifier=".cg"):
        tl.atomic_max(ring_ptr + write_idx, cta_max_i32)

    g_max = tl.maximum(g_max_raw, 1e-12)
    s_f8 = tl.minimum((g_max * (1.0 / 6.0)) * inv_s_glob, 448.0).to(tl.float8e4nv)
    inv_eff_s = (1.0 / tl.maximum(s_f8.to(tl.float32) * s_glob, 1e-12))[:, :, None]

    packed_u32 = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[x_e * inv_eff_s, x_o * inv_eff_s],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    packed_2d = tl.reshape(packed_u32.to(tl.uint8), (BLOCK_M, BLOCK_K_GRP * 8))
    qk_offs = pid_k * (BLOCK_K_GRP * 8) + tl.arange(0, BLOCK_K_GRP * 8)
    tl.store(
        out_q_ptr + m64[:, None] * (TOTAL_K >> 1) + qk_offs[None, :],
        packed_2d,
        mask=m_mask[:, None] & (qk_offs[None, :] < (K_PREFIX >> 1)),
    )

    m_tile = m64 >> 7
    m_quad = (m64 & 127) >> 5
    m_in32 = m64 & 31
    if USE_VEC4:
        N_QUAD: tl.constexpr = BLOCK_K_GRP // 4
        s_3d = tl.reshape(s_f8, (BLOCK_M, N_QUAD, 4))
        q_idx = (pid_k * N_QUAD) + tl.arange(0, N_QUAD)
        g4 = tl.arange(0, 4)
        sf_idx = (
            (m_tile[:, None, None] * (K_SF_PAD >> 2) + q_idx[None, :, None].to(tl.int64)) * 512
            + m_in32[:, None, None] * 16
            + m_quad[:, None, None] * 4
            + g4[None, None, :]
        )
        sf_m = m_mask[:, None, None] & ((q_idx[None, :, None] * 4 + g4[None, None, :]) < (K_PREFIX >> 4))
        tl.store(out_sf_ptr + sf_idx, s_3d, mask=sf_m)
    else:
        g_tile = g_offs >> 2
        g_in = g_offs & 3
        sf_idx = (
            (m_tile[:, None] * (K_SF_PAD >> 2) + g_tile[None, :].to(tl.int64)) * 512
            + m_in32[:, None] * 16
            + m_quad[:, None] * 4
            + g_in[None, :]
        )
        tl.store(out_sf_ptr + sf_idx, s_f8, mask=m_mask[:, None] & g_mask[None, :])


@triton.jit
def nvfp4_emit_1d_block(
    vals_f32,
    row,
    col_start,
    col_end,
    total_k,
    out_q_ptr,
    out_sf_ptr,
    s_glob,
    inv_s_glob,
    K_SF_PAD: tl.constexpr,
    N_ELEM: tl.constexpr,
):
    """Quantize a 1D ``[N_ELEM]`` float32 block (``N_ELEM % 16 == 0``) to NVFP4 nibbles + ``SWIZZLE_32_4_4`` scales."""
    N_GRP: tl.constexpr = N_ELEM // 16
    x_e, x_o = tl.split(tl.reshape(vals_f32, (N_GRP, 8, 2)))
    g_max_raw = tl.maximum(tl.max(tl.abs(x_e), axis=1), tl.max(tl.abs(x_o), axis=1))
    blk_max = tl.max(g_max_raw, axis=0)
    g_max = tl.maximum(g_max_raw, 1e-12)
    s_f8 = tl.minimum((g_max * (1.0 / 6.0)) * inv_s_glob, 448.0).to(tl.float8e4nv)
    inv_eff_s = (1.0 / tl.maximum(s_f8.to(tl.float32) * s_glob, 1e-12))[:, None]

    packed_u32 = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[x_e * inv_eff_s, x_o * inv_eff_s],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    packed_1d = tl.reshape(packed_u32.to(tl.uint8), (N_GRP * 8,))
    qk_offs = (col_start // 2) + tl.arange(0, N_GRP * 8)
    tl.store(out_q_ptr + row * (total_k // 2) + qk_offs, packed_1d, mask=qk_offs < (col_end // 2))

    g_offs = (col_start // 16) + tl.arange(0, N_GRP)
    g_mask = g_offs < (col_end // 16)
    m_tile = row // 128
    m_quad = (row % 128) // 32
    m_in32 = row % 32
    g_tile = g_offs // 4
    g_in4 = g_offs % 4
    sf_idx = (m_tile * (K_SF_PAD // 4) + g_tile) * 512 + m_in32 * 16 + m_quad * 4 + g_in4
    tl.store(out_sf_ptr + sf_idx, s_f8, mask=g_mask)
    return blk_max


@triton.jit
def nvfp4_emit_1d_block_vec4(
    vals_f32,
    row,
    col_start,
    col_end,
    total_k,
    out_q_ptr,
    out_sf_ptr,
    s_glob,
    inv_s_glob,
    K_SF_PAD: tl.constexpr,
    N_ELEM: tl.constexpr,
):
    """Quantize a 1D ``[N_ELEM]`` float32 block (``N_ELEM % 64 == 0``, ``col_start % 64 == 0``) to NVFP4 nibbles +
    vectorized 4-byte ``SWIZZLE_32_4_4`` FP8 scale quads."""
    N_GRP: tl.constexpr = N_ELEM // 16
    N_QUAD: tl.constexpr = N_ELEM // 64
    x_e, x_o = tl.split(tl.reshape(vals_f32, (N_GRP, 8, 2)))
    g_max_raw = tl.maximum(tl.max(tl.abs(x_e), axis=1), tl.max(tl.abs(x_o), axis=1))
    blk_max = tl.max(g_max_raw, axis=0)
    g_max = tl.maximum(g_max_raw, 1e-12)
    s_f8 = tl.minimum((g_max * (1.0 / 6.0)) * inv_s_glob, 448.0).to(tl.float8e4nv)
    inv_eff_s = (1.0 / tl.maximum(s_f8.to(tl.float32) * s_glob, 1e-12))[:, None]

    packed_u32 = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[x_e * inv_eff_s, x_o * inv_eff_s],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    packed_1d = tl.reshape(packed_u32.to(tl.uint8), (N_GRP * 8,))
    qk_offs = (col_start // 2) + tl.arange(0, N_GRP * 8)
    tl.store(out_q_ptr + row * (total_k // 2) + qk_offs, packed_1d, mask=qk_offs < (col_end // 2))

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


@triton.jit
def nvfp4_emit_1d_block_i32sf(
    vals_f32,
    row,
    col_start,
    col_end,
    total_k,
    out_q_ptr,
    out_sf_i32_ptr,
    s_glob,
    inv_s_glob,
    K_SF_PAD: tl.constexpr,
    N_ELEM: tl.constexpr,
):
    """Quantize a 1D ``[N_ELEM]`` float32 block to NVFP4 nibbles + packed int32 ``SWIZZLE_32_4_4`` scale stores."""
    N_GRP: tl.constexpr = N_ELEM // 16
    N_QUAD: tl.constexpr = N_ELEM // 64
    x_e, x_o = tl.split(tl.reshape(vals_f32, (N_GRP, 8, 2)))
    g_max_raw = tl.maximum(tl.max(tl.abs(x_e), axis=1), tl.max(tl.abs(x_o), axis=1))
    blk_max = tl.max(g_max_raw, axis=0)
    g_max = tl.maximum(g_max_raw, 1e-12)
    s_f8 = tl.minimum((g_max * (1.0 / 6.0)) * inv_s_glob, 448.0).to(tl.float8e4nv)
    inv_eff_s = (1.0 / tl.maximum(s_f8.to(tl.float32) * s_glob, 1e-12))[:, None]

    packed_u32 = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[x_e * inv_eff_s, x_o * inv_eff_s],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    packed_1d = tl.reshape(packed_u32.to(tl.uint8), (N_GRP * 8,))
    qk_offs = (col_start // 2) + tl.arange(0, N_GRP * 8)
    tl.store(out_q_ptr + row * (total_k // 2) + qk_offs, packed_1d, mask=qk_offs < (col_end // 2))

    s_u32 = s_f8.to(tl.uint8, bitcast=True).to(tl.uint32)
    even, odd = tl.split(tl.reshape(s_u32, (N_QUAD, 2, 2)))
    lo16, hi16 = tl.split(even | (odd << 8))
    sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)

    m_tile = row // 128
    m_quad = (row % 128) // 32
    m_in32 = row % 32
    sf_row_base = m_tile * (K_SF_PAD // 4) * 128 + m_in32 * 4 + m_quad
    q_idx = (col_start // 64) + tl.arange(0, N_QUAD)
    tl.store(out_sf_i32_ptr + sf_row_base + q_idx.to(tl.int64) * 128, sf_word, mask=(q_idx * 4) < (col_end // 16))
    return blk_max


@dataclass
class _WeightSlotState:
    """Tiny (< 32 B) per-weight metadata surviving bounded-LRU payload eviction across steps."""

    owner_ref: weakref.ReferenceType[torch.Tensor]
    owner_version: int
    src_version: int
    weight_global_scale: torch.Tensor
    amax_ring: torch.Tensor
    s_glob_a_buf: torch.Tensor
    ring_step: int = 0
    ring_initialized: bool = False
    owner_storage: StorageWeakRef | None = None
    src_storage: StorageWeakRef | None = None


@dataclass
class PackedNvfp4Weight:
    """Self-contained MSE-packed NVFP4 backward weight payload usable even after BF16 shadow offload."""

    owner_ref: weakref.ReferenceType[torch.Tensor]
    owner_storage: StorageWeakRef
    src_storage: StorageWeakRef
    owner_version: int
    src_version: int
    q_data: torch.Tensor
    q_data_t: torch.Tensor
    q_version: int
    scales: torch.Tensor
    scales_version: int
    global_scale: torch.Tensor
    slot: _WeightSlotState
    k_dim: int
    n_dim: int
    inv_sq: torch.Tensor | None = None
    k_aug_tail: int = 0
    n_aug_tail: int = 0

    @property
    def n_base_dim(self) -> int:
        return self.n_dim - self.n_aug_tail


def _cache_key(weight_kn: torch.Tensor) -> _CacheKey:
    return (
        StorageWeakRef(weight_kn.untyped_storage()),
        int(weight_kn.storage_offset()),
        (int(weight_kn.shape[0]), int(weight_kn.shape[1])),
        (int(weight_kn.stride(0)), int(weight_kn.stride(1))),
        weight_kn.dtype,
        weight_kn.device,
    )


def _storage_owner(tensor: torch.Tensor) -> torch.Tensor:
    return tensor._base if tensor._base is not None else tensor


def _version_or_none(tensor: torch.Tensor) -> int | None:
    return None if tensor.is_inference() else int(tensor._version)


def _get_or_init_slot(
    key: _SlotKey,
    weight_kn: torch.Tensor,
    owner: torch.Tensor,
    *,
    w_absmax_override: torch.Tensor | None = None,
) -> _WeightSlotState:
    owner_ver = _version_or_none(owner)
    src_ver = _version_or_none(weight_kn)
    owner_sref = StorageWeakRef(owner.untyped_storage())
    src_sref = StorageWeakRef(weight_kn.untyped_storage())
    slot = _slot_state_cache.get(key)
    if (
        slot is not None
        and w_absmax_override is None
        and owner_ver is not None
        and src_ver is not None
        and slot.owner_ref() is owner
        and slot.owner_storage == owner_sref
        and slot.src_storage == src_sref
        and slot.owner_version == owner_ver
        and slot.src_version == src_ver
    ):
        return slot
    if w_absmax_override is not None:
        w_absmax = w_absmax_override.float().clamp(min=1e-12)
    else:
        w_absmax = torch.maximum(weight_kn.amax().abs(), weight_kn.amin().abs()).float().clamp(min=1e-12)
    s_glob_w = (w_absmax * (1.0 / (6.0 * 448.0))).reshape(())
    slot = _WeightSlotState(
        owner_ref=weakref.ref(owner),
        owner_storage=owner_sref,
        src_storage=src_sref,
        owner_version=(-1 if owner_ver is None else owner_ver),
        src_version=(-1 if src_ver is None else src_ver),
        weight_global_scale=s_glob_w,
        amax_ring=torch.zeros((4,), dtype=torch.int32, device=weight_kn.device),
        s_glob_a_buf=torch.empty((), dtype=torch.float32, device=weight_kn.device),
    )
    if owner_ver is not None and src_ver is not None:
        _slot_state_cache[key] = slot
    return slot


def _is_entry_valid(entry: PackedNvfp4Weight, weight_kn: torch.Tensor, owner: torch.Tensor) -> bool:
    owner_ver = _version_or_none(owner)
    src_ver = _version_or_none(weight_kn)
    q_ver = _version_or_none(entry.q_data)
    sc_ver = _version_or_none(entry.scales)
    if owner_ver is None or src_ver is None or q_ver is None or sc_ver is None:
        return False
    return (
        entry.owner_ref() is owner
        and entry.owner_storage == StorageWeakRef(owner.untyped_storage())
        and entry.src_storage == StorageWeakRef(weight_kn.untyped_storage())
        and entry.owner_version == owner_ver
        and entry.src_version == src_ver
        and q_ver == entry.q_version
        and sc_ver == entry.scales_version
    )


def get_or_pack_nvfp4_weight(weight_kn: torch.Tensor) -> PackedNvfp4Weight:
    """Return cached MSE-optimal NVFP4 payload for frozen ``weight_kn`` (``[K, N]``) with dual-side version checks."""
    key = _cache_key(weight_kn)
    owner = _storage_owner(weight_kn)
    entry = _packed_weight_cache.get(key)
    if entry is not None and _is_entry_valid(entry, weight_kn, owner):
        _packed_weight_cache.move_to_end(key)
        return entry

    slot = _get_or_init_slot(key, weight_kn, owner)
    limit = _cache_max_entries[0]
    q_u8, scales, s_glob = pack_nvfp4_weight_mse(weight_kn, global_scale=slot.weight_global_scale)
    q_data = q_u8.view(torch.float4_e2m1fn_x2) if hasattr(torch, "float4_e2m1fn_x2") else q_u8
    owner_ver = _version_or_none(owner)
    src_ver = _version_or_none(weight_kn)
    q_ver = _version_or_none(q_data)
    sc_ver = _version_or_none(scales)
    entry = PackedNvfp4Weight(
        owner_ref=weakref.ref(owner),
        owner_storage=StorageWeakRef(owner.untyped_storage()),
        src_storage=StorageWeakRef(weight_kn.untyped_storage()),
        owner_version=(-1 if owner_ver is None else owner_ver),
        src_version=(-1 if src_ver is None else src_ver),
        q_data=q_data,
        q_data_t=q_data.t(),
        q_version=(-1 if q_ver is None else q_ver),
        scales=scales,
        scales_version=(-1 if sc_ver is None else sc_ver),
        global_scale=s_glob,
        slot=slot,
        k_dim=int(weight_kn.shape[0]),
        n_dim=int(weight_kn.shape[1]),
    )
    if (limit is None or limit > 0) and owner_ver is not None and src_ver is not None:
        _packed_weight_cache[key] = entry
        _packed_weight_cache.move_to_end(key)
        if limit is not None:
            while len(_packed_weight_cache) > limit:
                _packed_weight_cache.popitem(last=False)
    return entry


def pack_nvfp4_adjoint_weight(
    weight_kn: torch.Tensor,
    *,
    n_aug_tail: int = 0,
) -> PackedNvfp4Weight | None:
    """Pack eligible ``[K, N]`` BF16 weight into a self-contained :class:`PackedNvfp4Weight` (or ``None`` if ineligible).

    When ``n_aug_tail > 0`` (128-aligned with ``N % 128 == 0`` and ``K % 64 == 0``), reserves ``n_aug_tail`` disjoint
    trailing output rows for identity-gauge (``c = 1.0``) LoRA-B backward adjoint fusion ``[W_base; s * B_blkdiag]``.
    """
    if (
        weight_kn.dtype != torch.bfloat16
        or weight_kn.ndim != 2
        or weight_kn.shape[0] < 32
        or weight_kn.shape[0] % 32 != 0
        or weight_kn.shape[1] % 16 != 0
        or not supports_nvfp4_adjoint(weight_kn.device)
    ):
        return None
    k_dim, n_dim = int(weight_kn.shape[0]), int(weight_kn.shape[1])
    if n_aug_tail <= 0 or n_aug_tail % 128 != 0 or n_dim % 128 != 0 or k_dim % 64 != 0:
        return get_or_pack_nvfp4_weight(weight_kn)
    key = _cache_key(weight_kn)
    owner = _storage_owner(weight_kn)
    slot = _get_or_init_slot(key, weight_kn, owner)
    q_u8, scales, s_glob = pack_nvfp4_weight_mse(
        weight_kn, global_scale=slot.weight_global_scale, n_aug_tail=n_aug_tail
    )
    q_data = q_u8.view(torch.float4_e2m1fn_x2) if hasattr(torch, "float4_e2m1fn_x2") else q_u8
    owner_ver = _version_or_none(owner)
    src_ver = _version_or_none(weight_kn)
    q_ver = _version_or_none(q_data)
    sc_ver = _version_or_none(scales)
    return PackedNvfp4Weight(
        owner_ref=weakref.ref(owner),
        owner_storage=StorageWeakRef(owner.untyped_storage()),
        src_storage=StorageWeakRef(weight_kn.untyped_storage()),
        owner_version=(-1 if owner_ver is None else owner_ver),
        src_version=(-1 if src_ver is None else src_ver),
        q_data=q_data,
        q_data_t=q_data.t(),
        q_version=(-1 if q_ver is None else q_ver),
        scales=scales,
        scales_version=(-1 if sc_ver is None else sc_ver),
        global_scale=s_glob,
        slot=slot,
        k_dim=k_dim,
        n_dim=n_dim + n_aug_tail,
        n_aug_tail=n_aug_tail,
    )


def _nvfp4_frobenius_energy_ratio(
    weight_kn: torch.Tensor,
    q_u8: torch.Tensor,
    scales_swiz: torch.Tensor,
    s_glob: torch.Tensor,
) -> torch.Tensor:
    """Data-free spherical energy factor ``||W||_F / ||W_hat||_F`` restoring MMSE weight clipping norm shrinkage."""
    k_dim, n_dim = int(weight_kn.shape[0]), int(weight_kn.shape[1])
    k_sf = k_dim // 16
    r_pad, k_sf_pad = int(scales_swiz.shape[0]), int(scales_swiz.shape[1])
    sf_lin = (
        scales_swiz.reshape(r_pad // 128, k_sf_pad // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(r_pad, k_sf_pad)[:n_dim, :k_sf]
        .float()
        * s_glob.float()
    )
    lut_sq = torch.tensor([0.0, 0.25, 1.0, 2.25, 4.0, 9.0, 16.0, 36.0], device=weight_kn.device, dtype=torch.float32)
    w_nk = weight_kn.t()
    orig_sq = torch.zeros((), device=weight_kn.device, dtype=torch.float32)
    hat_sq = torch.zeros((), device=weight_kn.device, dtype=torch.float32)
    for r0 in range(0, n_dim, 4096):
        r1 = min(r0 + 4096, n_dim)
        qb = q_u8[r0:r1, : k_dim // 2].reshape(r1 - r0, k_sf, 8)
        blk_sq = (lut_sq[(qb & 7).to(torch.long)] + lut_sq[((qb >> 4) & 7).to(torch.long)]).sum(dim=-1)
        hat_sq = hat_sq + (blk_sq * sf_lin[r0:r1].square()).sum()
        orig_sq = orig_sq + w_nk[r0:r1].float().square().sum()
    return (orig_sq / hat_sq.clamp(min=1e-24)).sqrt().clamp(0.95, 1.10)


@torch.no_grad()
def pack_nvfp4_fwd_weight(
    weight_nk: torch.Tensor,
    *,
    norm_weight: torch.Tensor | None = None,
    norm_add_one: bool = True,
    k_aug_tail: int = 0,
) -> PackedNvfp4Weight | None:
    """Pack eligible ``[N, K]`` frozen BF16 weight for forward ``x @ W^T`` NVFP4 execution.

    Applies data-free spherical energy conservation ``g_glob = ||W||_F / ||W_hat||_F`` folded into ``global_scale``,
    and data-free SmoothQuant scaling from static ``norm_weight`` when provided.
    When ``k_aug_tail > 0``, reserves ``k_aug_tail`` disjoint 64-aligned border columns for bi-scaled LoRA-B fusion.
    """
    if (
        weight_nk.dtype != torch.bfloat16
        or weight_nk.ndim != 2
        or weight_nk.shape[1] < 32
        or weight_nk.shape[1] % 32 != 0
        or weight_nk.shape[0] % 16 != 0
        or not supports_nvfp4_adjoint(weight_nk.device)
    ):
        return None
    n_dim, k_dim = int(weight_nk.shape[0]), int(weight_nk.shape[1])
    if k_aug_tail < 0 or k_aug_tail % 64 != 0 or (k_aug_tail > 0 and k_dim % 64 != 0):
        k_aug_tail = 0
    inv_sq: torch.Tensor | None = None
    sq: torch.Tensor | None = None
    w_absmax_override: torch.Tensor | None = None
    if norm_weight is not None and norm_weight.numel() == k_dim:
        _, w_amax = _weight_col_rms_and_amax(weight_nk)
        n_raw = norm_weight.detach().float()
        n_scale = (1.0 + n_raw if norm_add_one else n_raw).abs().clamp(min=1e-4)
        sq = (n_scale / w_amax).sqrt().clamp(0.25, 4.0).contiguous()
        # Exact BF16 monotonicity: max_i |rn_bf16(w_i * sq)| == rn_bf16((max_i |w_i|) * sq) for sq >= 0.
        w_absmax_override = (w_amax * sq).to(weight_nk.dtype).float().amax().clamp(min=1e-12)
        inv_sq = (1.0 / sq).to(weight_nk.dtype).contiguous()
    w_kn = weight_nk.t()
    owner = _storage_owner(weight_nk)
    owner_ver = _version_or_none(owner)
    src_ver = _version_or_none(weight_nk)
    skey: _SlotKey = ("fwd", *_cache_key(weight_nk))
    slot = _get_or_init_slot(skey, weight_nk, owner, w_absmax_override=w_absmax_override)
    q_u8, scales, s_glob = pack_nvfp4_weight_mse(
        w_kn,
        global_scale=slot.weight_global_scale,
        k_aug_tail=k_aug_tail,
        sq=sq,
        compute_frob_gain=True,
    )
    q_data = q_u8.view(torch.float4_e2m1fn_x2) if hasattr(torch, "float4_e2m1fn_x2") else q_u8
    q_ver = _version_or_none(q_data)
    sc_ver = _version_or_none(scales)
    return PackedNvfp4Weight(
        owner_ref=weakref.ref(owner),
        owner_storage=StorageWeakRef(owner.untyped_storage()),
        src_storage=StorageWeakRef(weight_nk.untyped_storage()),
        owner_version=(-1 if owner_ver is None else owner_ver),
        src_version=(-1 if src_ver is None else src_ver),
        q_data=q_data,
        q_data_t=q_data.t(),
        q_version=(-1 if q_ver is None else q_ver),
        scales=scales,
        scales_version=(-1 if sc_ver is None else sc_ver),
        global_scale=s_glob,
        slot=slot,
        k_dim=k_dim,
        n_dim=n_dim,
        inv_sq=inv_sq,
        k_aug_tail=k_aug_tail,
    )


def warm_nvfp4_bwd_weights(
    role_weights: Iterable[tuple[str, torch.Tensor]],
    *,
    mode_override: str | None = None,
) -> int:
    """Pre-pack active frozen backward weights before activation planning so memory planners see the exact footprint."""
    packed = 0
    for role, weight_kn in role_weights:
        if (
            weight_kn.dtype == torch.bfloat16
            and weight_kn.ndim == 2
            and weight_kn.shape[0] >= 32
            and weight_kn.shape[0] % 32 == 0
            and weight_kn.shape[1] % 16 == 0
            and nvfp4_bwd_uses(role, weight_kn.device, mode_override=mode_override)
        ):
            get_or_pack_nvfp4_weight(weight_kn)
            packed += 1
    return packed


def _const_step_ptr(device: torch.device, mod3: int) -> torch.Tensor:
    idx = device.index or 0
    tbl = _const_ring_steps.get(idx)
    if tbl is None:
        tbl = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]], dtype=torch.int32, device=device)
        _const_ring_steps[idx] = tbl
    return tbl[mod3, :1]


def _graph_step_ptr(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    buf = _graph_ring_step.get(idx)
    if buf is None:
        buf = torch.zeros((1,), dtype=torch.int32, device=device)
        _graph_ring_step[idx] = buf
    return buf


class Nvfp4GraphPhaseTable:
    """Per-occurrence modulo-3 delayed-scale phase buffer bound to one compiled CUDA Graph backward."""

    _SLAB_LEN = 1024
    _MAX_PHASE_CACHE = 32

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.slots: list[_WeightSlotState] = []
        # Pre-allocate 16 B-aligned (stride 4) rows outside capture so every step_ptr keeps tt.divisibility=16.
        self._slabs: list[torch.Tensor] = [torch.zeros((self._SLAB_LEN, 4), dtype=torch.int32, device=device)]
        self._const_slabs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._phase_cache: dict[tuple[int, ...], list[torch.Tensor]] = {}
        self._finalized = False

    def record_occurrence(self, slot: _WeightSlotState) -> torch.Tensor:
        idx = len(self.slots)
        slab_idx, offset = divmod(idx, self._SLAB_LEN)
        while len(self._slabs) <= slab_idx:
            self._slabs.append(torch.zeros((self._SLAB_LEN, 4), dtype=torch.int32, device=self.device))
        self.slots.append(slot)
        return self._slabs[slab_idx][offset, :1]

    def finalize(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        n = len(self.slots)
        if n == 0:
            return
        for slab_idx in range(len(self._slabs)):
            used = min(self._SLAB_LEN, n - slab_idx * self._SLAB_LEN)
            self._const_slabs.append(
                (
                    torch.full((used, 4), 0, dtype=torch.int32, device=self.device),
                    torch.full((used, 4), 1, dtype=torch.int32, device=self.device),
                    torch.full((used, 4), 2, dtype=torch.int32, device=self.device),
                )
            )

    def prepare_replay(self) -> None:
        n = len(self.slots)
        if n == 0:
            return
        if not self._finalized:
            self.finalize()
        local_step: dict[int, int] = {}
        phases: list[int] = []
        for sl in self.slots:
            sid = id(sl)
            cur = local_step.get(sid, sl.ring_step)
            phases.append(cur % 3)
            local_step[sid] = cur + 1
        p0 = phases[0]
        if all(p == p0 for p in phases):
            for slab_idx, slab in enumerate(self._slabs):
                used = min(self._SLAB_LEN, n - slab_idx * self._SLAB_LEN)
                slab[:used].copy_(self._const_slabs[slab_idx][p0])
            return
        phase_key = tuple(phases)
        cached = self._phase_cache.get(phase_key)
        if cached is not None:
            for slab, src_dev in zip(self._slabs, cached, strict=True):
                slab[: src_dev.shape[0]].copy_(src_dev)
            return
        # Build GPU-resident slices once per periodic pattern (zero pinned-host overwrite race).
        dev_slices: list[torch.Tensor] = []
        for slab_idx, slab in enumerate(self._slabs):
            start = slab_idx * self._SLAB_LEN
            used = min(self._SLAB_LEN, n - start)
            src_dev = torch.zeros((used, 4), dtype=torch.int32, device=self.device)
            src_dev[:, 0] = torch.tensor(phases[start : start + used], dtype=torch.int32, device=self.device)
            slab[:used].copy_(src_dev)
            dev_slices.append(src_dev)
        if len(self._phase_cache) < self._MAX_PHASE_CACHE:
            self._phase_cache[phase_key] = dev_slices

    def commit_replay(self) -> None:
        for sl in self.slots:
            sl.ring_step += 1


@contextmanager
def capture_nvfp4_graph_slots(device: torch.device):
    """Record every delayed NVFP4 slot occurrence touched during CUDA Graph backward capture."""
    table = Nvfp4GraphPhaseTable(device)
    _active_graph_captures.append(table)
    try:
        yield table
    finally:
        _active_graph_captures.pop()
        table.finalize()


def _seed_warmup_slot_to_step0(slot: _WeightSlotState) -> None:
    """Reset a warmup-initialized slot to step 0 while keeping its most recent measured amax."""
    vals = [int(v) for v in slot.amax_ring.tolist()]
    newest = slot.ring_step % 3
    prev = (slot.ring_step - 1) % 3
    warm_i32 = 0
    for idx in (newest, 3, prev, 0):
        if vals[idx] != 0:
            warm_i32 = vals[idx]
            break
    slot.amax_ring.zero_()
    slot.amax_ring[0] = warm_i32
    slot.amax_ring[3] = warm_i32
    slot.ring_step = 0
    slot.ring_initialized = True


def snapshot_nvfp4_rings(
    device: torch.device,
) -> tuple[torch.device, list[tuple[_WeightSlotState, torch.Tensor, int, bool]]]:
    """Snapshot all delayed-scale rings on ``device`` so graph side-stream warmup preserves state."""
    entries: list[tuple[_WeightSlotState, torch.Tensor, int, bool]] = []
    for slot in _slot_state_cache.values():
        if slot.amax_ring.device == device:
            entries.append((slot, slot.amax_ring.clone(), slot.ring_step, slot.ring_initialized))
    return (device, entries)


def restore_nvfp4_rings(
    snapshot: tuple[torch.device, list[tuple[_WeightSlotState, torch.Tensor, int, bool]]],
) -> None:
    """Restore snapshotted delayed-scale rings and seed newly warmup-initialized slots at step 0."""
    device, entries = snapshot
    seen: set[int] = set()
    first_step: int | None = None
    for slot, ring_copy, step_val, init_val in entries:
        seen.add(id(slot))
        if init_val:
            slot.amax_ring.copy_(ring_copy)
            slot.ring_step = step_val
            slot.ring_initialized = True
            if first_step is None:
                first_step = step_val
        elif slot.ring_initialized:
            _seed_warmup_slot_to_step0(slot)
            if first_step is None:
                first_step = 0
    for slot in _slot_state_cache.values():
        if slot.amax_ring.device == device and id(slot) not in seen and slot.ring_initialized:
            _seed_warmup_slot_to_step0(slot)
            if first_step is None:
                first_step = 0
    if first_step is not None:
        _graph_step_ptr(device).fill_((first_step - 1) % 3)


def discard_nvfp4_weights(storages: Iterable[torch.UntypedStorage]) -> None:
    """Drop payloads and delayed-scale slots for these BF16 storages, including zero-byte shadows."""
    owners = {StorageWeakRef(storage) for storage in storages}
    for cache in (_packed_weight_cache, _slot_state_cache):
        for key, value in list(cache.items()):
            if value.owner_storage in owners:
                del cache[key]


def clear_nvfp4_bwd_cache() -> None:
    """Release all cached NVFP4 backward weight payloads, slot states, and reset cache bounds."""
    _packed_weight_cache.clear()
    _slot_state_cache.clear()
    _const_ring_steps.clear()
    _graph_ring_step.clear()
    _cache_max_entries[0] = None


def nvfp4_frozen_bwd_mm(
    grad_out: torch.Tensor,
    weight_kn: torch.Tensor,
    *,
    role: str = "all",
    packed: PackedNvfp4Weight | None = None,
    mode_override: str | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``grad_out @ weight_kn`` via native Blackwell NVFP4 when enabled for ``role``, else exact ``torch.mm``."""
    mode = nvfp4_bwd_mode() if mode_override is None else mode_override
    if mode in ("off", "auto") or not supports_nvfp4_adjoint(grad_out.device):
        return torch.mm(grad_out, weight_kn, out=out)
    roles, force_dynamic = _VALID_MODES[mode]
    if role not in roles:
        return torch.mm(grad_out, weight_kn, out=out)

    m_dim, k_dim = int(grad_out.shape[0]), int(grad_out.shape[1])
    w_resident = weight_kn is not None and weight_kn.untyped_storage().nbytes() > 0
    if packed is not None:
        if (
            grad_out.dtype != torch.bfloat16
            or grad_out.device != packed.q_data.device
            or ((m_dim < 16 or m_dim % 16 != 0) and w_resident)
            or k_dim != packed.k_dim
            or k_dim < 32
            or k_dim % 32 != 0
            or packed.n_dim % 16 != 0
        ):
            mm_out = out if (out is not None and tuple(out.shape) == (m_dim, int(weight_kn.shape[1]))) else None
            return torch.mm(grad_out, weight_kn, out=mm_out)
        entry = packed
    else:
        if not w_resident:
            raise RuntimeError("nvfp4_frozen_bwd_mm requires a pre-packed entry when base weight storage is offloaded")
        n_dim = int(weight_kn.shape[1])
        if (
            grad_out.dtype != torch.bfloat16
            or weight_kn.dtype != torch.bfloat16
            or grad_out.device != weight_kn.device
            or ((m_dim < 16 or m_dim % 16 != 0) and w_resident)
            or k_dim < 32
            or k_dim % 32 != 0
            or n_dim % 16 != 0
        ):
            return torch.mm(grad_out, weight_kn, out=out)
        entry = get_or_pack_nvfp4_weight(weight_kn)

    return _nvfp4_run_mm(grad_out, entry, force_dynamic=force_dynamic, headroom=_DELAYED_HEADROOM, out=out)


def _nvfp4_scaled_mm(
    q_a_u8: torch.Tensor,
    sf_a: torch.Tensor,
    s_glob_a: torch.Tensor,
    entry: PackedNvfp4Weight,
    *,
    dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run Blackwell NVFP4 ``scaled_mm`` with zero-alloc ``aten._scaled_mm_v2.out`` when ``out`` matches directly."""
    q_a = q_a_u8.view(torch.float4_e2m1fn_x2)
    direct_out = (
        out is not None
        and out.is_contiguous()
        and out.dtype == dtype
        and out.device == q_a_u8.device
        and tuple(out.shape) == (int(q_a_u8.shape[0]), entry.n_dim)
    )
    if direct_out and hasattr(torch.ops.aten, "_scaled_mm_v2") and "out" in torch.ops.aten._scaled_mm_v2.overloads():
        recipes = [int(F.ScalingType.BlockWise1x16.value), int(F.ScalingType.TensorWise.value)]
        swizzles = [int(F.SwizzleType.SWIZZLE_32_4_4.value), int(F.SwizzleType.NO_SWIZZLE.value)]
        torch.ops.aten._scaled_mm_v2.out(
            q_a,
            entry.q_data_t,
            [sf_a, s_glob_a],
            recipes,
            swizzles,
            [entry.scales, entry.global_scale],
            recipes,
            swizzles,
            None,
            dtype,
            [],
            False,
            out=out,
        )
        return out
    res = F.scaled_mm(
        q_a,
        entry.q_data_t,
        scale_a=[sf_a, s_glob_a],
        scale_recipe_a=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        scale_b=[entry.scales, entry.global_scale],
        scale_recipe_b=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        output_dtype=dtype,
    )
    if out is not None:
        out.copy_(res)
        return out
    return res


def _allocate_nvfp4_activation(
    rows: int, k: int, tail: int, device: torch.device, *, pack_tail: bool
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Allocate packed rows and swizzled scales, clearing any border that has no producer."""
    k_total = k + tail
    m_pad = _round_up(rows, 128)
    k_sf_pad = _round_up(k_total // 16, 4)
    q = torch.empty((rows, k_total // 2), dtype=torch.uint8, device=device)
    sf = torch.empty((m_pad, k_sf_pad), dtype=torch.float8_e4m3fn, device=device)
    clear_tail = tail > 0 and not pack_tail
    if clear_tail:
        q[:, k // 2 :].zero_()
    if clear_tail or m_pad != rows or k_sf_pad != k_total // 16:
        sf.zero_()
    return q, sf, k_sf_pad


def _nvfp4_run_mm(
    x_in: torch.Tensor,
    entry: PackedNvfp4Weight,
    *,
    force_dynamic: bool,
    headroom: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    m_dim, k_dim = int(x_in.shape[0]), int(x_in.shape[1])
    orig_m = m_dim
    if m_dim == 0:
        res = torch.empty((0, entry.n_dim), dtype=x_in.dtype, device=x_in.device)
        if out is not None:
            out.copy_(res)
            return out
        return res
    if m_dim % 16 != 0:
        m_pad16 = _round_up(m_dim, 16)
        x_pad = torch.zeros((m_pad16, k_dim), dtype=x_in.dtype, device=x_in.device)
        x_pad[:m_dim].copy_(x_in)
        x_in = x_pad
        m_dim = m_pad16
    elif x_in.stride(1) != 1:
        x_in = x_in.contiguous()

    slot = entry.slot
    k_total = k_dim + entry.k_aug_tail
    out_q, out_sf, k_sf_pad = _allocate_nvfp4_activation(m_dim, k_dim, entry.k_aug_tail, x_in.device, pack_tail=False)
    grid = (triton.cdiv(m_dim, 32), triton.cdiv(k_dim // 16, 4))

    capturing = torch.cuda.is_current_stream_capturing()
    if force_dynamic or (capturing and not slot.ring_initialized):
        if entry.k_aug_tail > 0:
            raise ValueError(
                "Dynamic NVFP4 quantization does not support augmented W_aug borders; warm delayed ring first."
            )
        s_glob_a = (x_in.abs().amax().float().clamp(min=1e-12) * (1.0 / (6.0 * 448.0))).reshape(())
        _quant_nvfp4_ptx_dyn_kernel[grid](
            x_in,
            out_q,
            out_sf,
            s_glob_a,
            m_dim,
            k_dim,
            x_in.stride(0),
            K_SF_PAD=k_sf_pad,
            BLOCK_M=32,
            BLOCK_K_GRP=4,
            num_warps=2,
        )
    else:
        if not slot.ring_initialized:
            amax0 = x_in.abs().amax().float().clamp(min=1e-12)
            amax0_i32 = amax0.view(torch.int32)
            slot.amax_ring[0] = amax0_i32
            slot.amax_ring[1] = 0
            slot.amax_ring[2] = 0
            slot.amax_ring[3] = amax0_i32
            slot.ring_step = 0
            slot.ring_initialized = True
        step = slot.ring_step
        if capturing:
            if _active_graph_captures and _active_graph_captures[-1].device == x_in.device:
                step_ptr = _active_graph_captures[-1].record_occurrence(slot)
            else:
                step_ptr = _graph_step_ptr(x_in.device)
        else:
            step_ptr = _const_step_ptr(x_in.device, step % 3)
        k_groups = k_dim // 16
        if m_dim >= 4096 and k_groups % 16 == 0:
            k_grp = 16
        elif k_groups % 8 == 0:
            k_grp = 8
        else:
            k_grp = 4
        q_warps = 4 if k_grp >= 8 else 2
        q_grid = (triton.cdiv(m_dim, 32), triton.cdiv(k_groups, k_grp))
        _quant_nvfp4_ptx_delayed_kernel[q_grid](
            x_in,
            out_q,
            out_sf,
            slot.amax_ring,
            slot.s_glob_a_buf,
            step_ptr,
            m_dim,
            k_dim,
            k_total,
            x_in.stride(0),
            HEADROOM=headroom,
            K_SF_PAD=k_sf_pad,
            BLOCK_M=32,
            BLOCK_K_GRP=k_grp,
            CLEAR_RING=True,
            USE_VEC4=(k_grp >= 4),
            num_warps=q_warps,
        )
        if not capturing:
            slot.ring_step = step + 1
        s_glob_a = slot.s_glob_a_buf

    if orig_m == m_dim:
        return _nvfp4_scaled_mm(out_q, out_sf, s_glob_a, entry, dtype=x_in.dtype, out=out)
    res = _nvfp4_scaled_mm(out_q, out_sf, s_glob_a, entry, dtype=x_in.dtype, out=None)[:orig_m]
    if out is not None:
        out.copy_(res)
        return out
    return res


def nvfp4_frozen_fwd_mm(
    x: torch.Tensor,
    entry: PackedNvfp4Weight,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute forward ``x @ W^T`` via native Blackwell NVFP4 (with optional static ``inv_sq`` SmoothQuant scaling)."""
    x_in = (x * entry.inv_sq) if entry.inv_sq is not None else x
    return _nvfp4_run_mm(x_in, entry, force_dynamic=False, headroom=NVFP4_FWD_DELAYED_HEADROOM, out=out)


def nvfp4_frozen_prequant_mm_slice(
    q_slice: torch.Tensor,
    sf_slice: torch.Tensor,
    s_glob: torch.Tensor,
    entry: PackedNvfp4Weight,
    *,
    dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run Blackwell NVFP4 matmul on a 128-row-aligned pre-quantized ``(q_slice, sf_slice, s_glob)`` slice."""
    return _nvfp4_scaled_mm(q_slice, sf_slice, s_glob, entry, dtype=dtype, out=out)


@dataclass(frozen=True)
class Nvfp4DelayedPrequantPlan:
    """Allocated destination buffers and delayed-scale ring handles for producer-fused backward NVFP4 emission."""

    out_q: torch.Tensor
    out_sf: torch.Tensor
    ring: torch.Tensor
    s_glob_buf: torch.Tensor
    step_ptr: torch.Tensor
    k_sf_pad: int
    headroom: float
    advance_step: bool


def prepare_nvfp4_delayed_prequant(
    entry: PackedNvfp4Weight | None,
    m_dim: int,
    *,
    role: str = "all",
    device: torch.device,
    check_bwd_role: bool = True,
    mode_override: str | None = None,
    headroom: float = _DELAYED_HEADROOM,
    pack_tail: bool = False,
) -> Nvfp4DelayedPrequantPlan | None:
    """Prepare pre-quantized NVFP4 buffers when ``entry`` has an initialized delayed ring and 16-aligned rows."""
    norm_dev = (
        torch.device("cuda", torch.cuda.current_device())
        if (device.type == "cuda" and device.index is None)
        else device
    )
    eff_bwd_mode = (nvfp4_bwd_mode() if mode_override is None else mode_override) if check_bwd_role else "off"
    if (
        entry is None
        or norm_dev.type != "cuda"
        or entry.q_data.device != norm_dev
        or m_dim < 16
        or m_dim % 16 != 0
        or entry.k_dim < 32
        or entry.k_dim % 32 != 0
        or entry.n_dim % 16 != 0
        or (check_bwd_role and not nvfp4_bwd_uses(role, norm_dev, mode_override=eff_bwd_mode))
    ):
        return None
    _, force_dynamic = _VALID_MODES.get(eff_bwd_mode, (frozenset(), False)) if check_bwd_role else (frozenset(), False)
    slot = entry.slot
    if force_dynamic or not slot.ring_initialized:
        return None
    out_q, out_sf, k_sf_pad = _allocate_nvfp4_activation(
        m_dim, entry.k_dim, entry.k_aug_tail, norm_dev, pack_tail=pack_tail
    )
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        if _active_graph_captures and _active_graph_captures[-1].device == norm_dev:
            step_ptr = _active_graph_captures[-1].record_occurrence(slot)
        else:
            step_ptr = _graph_step_ptr(norm_dev)
    else:
        step_ptr = _const_step_ptr(norm_dev, slot.ring_step % 3)
    return Nvfp4DelayedPrequantPlan(
        out_q=out_q,
        out_sf=out_sf,
        ring=slot.amax_ring,
        s_glob_buf=slot.s_glob_a_buf,
        step_ptr=step_ptr,
        k_sf_pad=k_sf_pad,
        headroom=headroom,
        advance_step=not capturing,
    )


def nvfp4_frozen_bwd_mm_prequant(
    plan: Nvfp4DelayedPrequantPlan,
    entry: PackedNvfp4Weight,
    *,
    dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run Blackwell NVFP4 ``grad_out @ W`` directly from producer-emitted ``plan`` buffers."""
    if plan.advance_step:
        entry.slot.ring_step += 1
    return _nvfp4_scaled_mm(plan.out_q, plan.out_sf, plan.s_glob_buf, entry, dtype=dtype, out=out)


def quantize_nvfp4_prefix(
    x_prefix: torch.Tensor,
    plan: Nvfp4DelayedPrequantPlan,
    *,
    clear_ring: bool = False,
) -> None:
    """Quantize contiguous prefix ``[M, K_prefix]`` into columns ``[0 : K_prefix]`` of a split-producer NVFP4 ``plan``.

    Leaves ``ring[clear_idx]`` and ``s_glob_buf`` untouched (owned by the sibling suffix producer that emitted
    ``[K_prefix : TOTAL_K]``), while folding the prefix block's ``absmax`` into ``ring[write_idx]`` via ``atomic_max``.
    """
    m_dim, k_prefix = x_prefix.shape
    total_k = plan.out_q.shape[1] * 2
    if (
        not x_prefix.is_cuda
        or x_prefix.stride(1) != 1
        or m_dim != plan.out_q.shape[0]
        or k_prefix <= 0
        or k_prefix > total_k
        or k_prefix % 64 != 0
    ):
        raise ValueError(
            f"quantize_nvfp4_prefix expects contiguous CUDA [M={plan.out_q.shape[0]}, K_prefix%64==0 <= {total_k}], "
            f"got shape={tuple(x_prefix.shape)}, stride={x_prefix.stride()}"
        )
    k_groups = k_prefix // 16
    if m_dim >= 4096 and k_groups % 16 == 0:
        k_grp = 16
    elif k_groups % 8 == 0:
        k_grp = 8
    else:
        k_grp = 4
    q_warps = 4 if k_grp >= 8 else 2
    q_grid = (triton.cdiv(m_dim, 32), triton.cdiv(k_groups, k_grp))
    _quant_nvfp4_ptx_delayed_kernel[q_grid](
        x_prefix,
        plan.out_q,
        plan.out_sf,
        plan.ring,
        plan.s_glob_buf,
        plan.step_ptr,
        m_dim,
        k_prefix,
        total_k,
        x_prefix.stride(0),
        HEADROOM=float(plan.headroom),
        K_SF_PAD=int(plan.k_sf_pad),
        BLOCK_M=32,
        BLOCK_K_GRP=k_grp,
        CLEAR_RING=clear_ring,
        USE_VEC4=True,
        num_warps=q_warps,
    )


@triton.jit(do_not_specialize=["rows"])
def _pack_nvfp4_tail_slice_kernel(
    src_ptr,
    q_aug_ptr,
    sf_ptr,
    s_glob_ptr,
    rows,
    stride_src_m,
    stride_q_m,
    K_BASE,
    R_LIVE,
    K_SF_PAD_AUG,
    GAUGE_INV: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Quantize bi-scaled activation tail ``GAUGE_INV * src [rows, R_LIVE]`` into disjoint 64-aligned NVFP4 border."""
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    K_BASE = tl.multiple_of(K_BASE, 64)
    K_SF_PAD_AUG = tl.multiple_of(K_SF_PAD_AUG, 4)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < rows
    m64 = m_offs.to(tl.int64)
    c_rel = pid_g * 64 + tl.arange(0, 64)

    s_glob = tl.load(s_glob_ptr).to(tl.float32)
    inv_s_glob = 1.0 / tl.maximum(s_glob, 1e-12)

    x_2d = (
        tl.load(
            src_ptr + m64[:, None] * stride_src_m + c_rel[None, :],
            mask=m_mask[:, None] & (c_rel < R_LIVE)[None, :],
            other=0.0,
        ).to(tl.float32)
        * GAUGE_INV
    )
    x_e, x_o = tl.split(tl.reshape(x_2d, (BLOCK_M, 4, 8, 2)))
    g_max_raw = tl.maximum(tl.max(tl.abs(x_e), axis=2), tl.max(tl.abs(x_o), axis=2))
    has_nz = g_max_raw > 0.0
    s_f8 = tl.where(has_nz, tl.minimum((g_max_raw * (1.0 / 6.0)) * inv_s_glob, 448.0), 0.0).to(tl.float8e4nv)
    inv_eff_s = tl.where(has_nz, 1.0 / tl.maximum(s_f8.to(tl.float32) * s_glob, 1e-12), 0.0)[:, :, None]

    packed_u32 = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[x_e * inv_eff_s, x_o * inv_eff_s],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    packed_2d = tl.reshape(packed_u32.to(tl.uint8), (BLOCK_M, 32))
    qk_offs = (K_BASE >> 1) + pid_g * 32 + tl.arange(0, 32)
    tl.store(q_aug_ptr + m64[:, None] * stride_q_m + qk_offs[None, :], packed_2d, mask=m_mask[:, None])

    m_tile = m64 >> 7
    m_quad = (m64 & 127) >> 5
    m_in32 = m64 & 31
    g_tile = (K_BASE >> 6) + pid_g
    g4 = tl.arange(0, 4)
    sf_idx = (
        (m_tile[:, None] * (K_SF_PAD_AUG >> 2) + g_tile) * 512
        + m_in32[:, None] * 16
        + m_quad[:, None] * 4
        + g4[None, :]
    )
    tl.store(sf_ptr + sf_idx, s_f8, mask=m_mask[:, None])


def pack_nvfp4_tail_slice(
    src: torch.Tensor,
    q_aug: torch.Tensor,
    sf_aug: torch.Tensor,
    s_glob: torch.Tensor,
    *,
    k_base: int,
    r_pad: int,
    gauge_inv: float = NVFP4_W_AUG_GAUGE_INV,
) -> None:
    """Pack ``gauge_inv * src [M, r_live]`` into disjoint border ``[k_base : k_base + r_pad]`` of NVFP4 ``(q_aug, sf_aug)``."""
    m, r_live = int(src.shape[0]), int(src.shape[1])
    if m == 0:
        return
    if k_base % 64 != 0 or r_pad <= 0 or r_pad % 64 != 0 or q_aug.shape[1] * 2 != k_base + r_pad:
        raise ValueError(
            f"pack_nvfp4_tail_slice requires 64-aligned k_base={k_base}, r_pad={r_pad}, "
            f"got q_aug.shape={tuple(q_aug.shape)}"
        )
    if src.stride(1) != 1:
        src = src.contiguous()
    if src.is_cuda and supports_nvfp4_adjoint(src.device):
        _pack_nvfp4_tail_slice_kernel[(triton.cdiv(m, 32), r_pad // 64)](
            src,
            q_aug,
            sf_aug,
            s_glob,
            m,
            src.stride(0),
            q_aug.stride(0),
            K_BASE=k_base,
            R_LIVE=r_live,
            K_SF_PAD_AUG=int(sf_aug.shape[1]),
            GAUGE_INV=float(gauge_inv),
            BLOCK_M=32,
            num_warps=4,
        )
        return
    # Exact CPU / non-Blackwell reference implementation matching SWIZZLE_32_4_4 tile layout.
    x_pad = torch.zeros((m, r_pad), dtype=torch.float32, device=src.device)
    live_cols = min(r_live, r_pad)
    x_pad[:, :live_cols] = src[:, :live_cols].float() * float(gauge_inv)
    x_blk = x_pad.reshape(m, r_pad // 16, 16)
    sg = s_glob.float().clamp(min=1e-12)
    gmax = x_blk.abs().amax(dim=-1, keepdim=True)
    has_nz = gmax > 0.0
    sf_f8 = torch.where(has_nz, ((gmax * (1.0 / 6.0)) / sg).clamp(max=448.0), torch.zeros_like(gmax)).to(
        torch.float8_e4m3fn
    )
    eff_s = (sf_f8.float() * sg).clamp(min=1e-12)
    codes, _ = _encode_e2m1_ties_to_even(torch.where(has_nz, x_blk / eff_s, torch.zeros_like(x_blk)))
    pairs = codes.reshape(m, r_pad // 2, 2)
    q_aug[:m, k_base // 2 : (k_base + r_pad) // 2] = pairs[..., 0] | (pairs[..., 1] << 4)
    sf_flat = sf_aug.reshape(-1)
    k_sf_tiles = int(sf_aug.shape[1]) // 4
    sf_tail = sf_f8.squeeze(-1)
    rows_idx = torch.arange(m, device=src.device, dtype=torch.long)
    m_tile = rows_idx // 128
    m_quad = (rows_idx % 128) // 32
    m_in32 = rows_idx % 32
    g4 = torch.arange(4, device=src.device, dtype=torch.long)
    for pid_g in range(r_pad // 64):
        g_tile = (k_base // 64) + pid_g
        idx = (m_tile[:, None] * k_sf_tiles + g_tile) * 512 + m_in32[:, None] * 16 + m_quad[:, None] * 4 + g4[None, :]
        sf_flat[idx] = sf_tail[:, pid_g * 4 : (pid_g + 1) * 4]


@triton.jit
def _batched_pack_nvfp4_lora_b_kernel(
    src_ptrs,
    q_ptrs,
    sf_ptrs,
    s_glob_ptrs,
    row_offs_ptr,
    col_offs_ptr,
    r_lives_ptr,
    scales_ptr,
    sub_rows,
    K_BASE: tl.constexpr,
    K_AUG: tl.constexpr,
    K_SF_PAD_AUG: tl.constexpr,
    BLOCK_M: tl.constexpr,
    PRUNE_ACTIVE: tl.constexpr = False,
    VEC16: tl.constexpr = False,
):
    """Batched 1-launch NVFP4 quantizer updating disjoint bi-scaled LoRA-B border columns across layers."""
    item = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_g = tl.program_id(2)
    src_base = tl.load(src_ptrs + item).to(tl.pointer_type(tl.bfloat16))
    q_base = tl.load(q_ptrs + item).to(tl.pointer_type(tl.uint8))
    sf_base = tl.load(sf_ptrs + item).to(tl.pointer_type(tl.float8e4nv))
    s_glob_base = tl.load(s_glob_ptrs + item).to(tl.pointer_type(tl.float32))
    row_off = tl.load(row_offs_ptr + item).to(tl.int64)
    col_off = tl.load(col_offs_ptr + item)
    r_live = tl.load(r_lives_ptr + item)
    scale = tl.load(scales_ptr + item)
    s_glob = tl.load(s_glob_base).to(tl.float32)
    inv_s_glob = 1.0 / tl.maximum(s_glob, 1e-12)

    g_rel = (col_off // 64) + pid_g if PRUNE_ACTIVE else pid_g
    if PRUNE_ACTIVE and g_rel * 64 >= col_off + r_live:
        return
    m_rel = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_rel < sub_rows
    m_rel64 = m_rel.to(tl.int64)
    m_abs64 = row_off + m_rel64
    c_rel = g_rel * 64 + tl.arange(0, 64)
    c_src = c_rel - col_off
    ps = src_base + m_rel64[:, None] * r_live.to(tl.int64) + c_src[None, :]
    if VEC16:
        c_blk8 = (g_rel * 8) + (tl.arange(0, 64) >> 3)
        src_mask = (
            m_mask[:, None] & (c_blk8 >= (col_off >> 3))[None, :] & (c_blk8 < ((col_off + r_live) >> 3))[None, :]
        )
        ps = tl.max_contiguous(tl.multiple_of(ps, (1, 8)), (1, 8))
    else:
        src_mask = m_mask[:, None] & (c_src >= 0)[None, :] & (c_src < r_live)[None, :]
    x_2d = tl.load(ps, mask=src_mask, other=0.0).to(tl.float32) * scale
    x_e, x_o = tl.split(tl.reshape(x_2d, (BLOCK_M, 4, 8, 2)))
    g_max_raw = tl.maximum(tl.max(tl.abs(x_e), axis=2), tl.max(tl.abs(x_o), axis=2))
    has_nz = g_max_raw > 0.0
    s_f8 = tl.where(has_nz, tl.minimum((g_max_raw * (1.0 / 6.0)) * inv_s_glob, 448.0), 0.0).to(tl.float8e4nv)
    inv_eff_s = tl.where(has_nz, 1.0 / tl.maximum(s_f8.to(tl.float32) * s_glob, 1e-12), 0.0)[:, :, None]

    packed_u32 = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[x_e * inv_eff_s, x_o * inv_eff_s],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    packed_2d = tl.reshape(packed_u32.to(tl.uint8), (BLOCK_M, 32))
    qk_offs = (K_BASE // 2) + g_rel * 32 + tl.arange(0, 32)
    pq = q_base + m_abs64[:, None] * (K_AUG // 2) + qk_offs[None, :]
    if VEC16:
        pq = tl.max_contiguous(tl.multiple_of(pq, (1, 16)), (1, 16))
    tl.store(pq, packed_2d, mask=m_mask[:, None], eviction_policy="evict_first")

    m_tile = m_abs64 // 128
    m_quad = (m_abs64 % 128) // 32
    m_in32 = m_abs64 % 32
    g_tile = (K_BASE // 64) + g_rel
    g4 = tl.arange(0, 4)
    sf_idx = (
        (m_tile[:, None] * (K_SF_PAD_AUG // 4) + g_tile) * 512
        + m_in32[:, None] * 16
        + m_quad[:, None] * 4
        + g4[None, :]
    )
    tl.store(sf_base + sf_idx, s_f8, mask=m_mask[:, None])


def batched_pack_nvfp4_lora_b(
    src_ptrs: torch.Tensor,
    q_ptrs: torch.Tensor,
    sf_ptrs: torch.Tensor,
    s_glob_ptrs: torch.Tensor,
    row_offs: torch.Tensor,
    col_offs: torch.Tensor,
    r_lives: torch.Tensor,
    scales: torch.Tensor,
    *,
    sub_rows: int,
    k_base: int,
    r_pad: int,
    max_active_tiles: int | None = None,
    vec16: bool = False,
) -> None:
    """Launch a single batched Triton kernel packing uniform-row LoRA-B slices into NVFP4 ``W_aug`` borders.

    Each layer quantizes against its own ``entry.global_scale`` (which folds ``g_glob``), cancelling ``g_glob``
    identically on the LoRA branch while keeping base ``W`` codes, scales, and ``global_scale`` bit-invariant.
    """
    n_items = int(src_ptrs.numel())
    if n_items == 0 or sub_rows == 0:
        return
    k_aug = k_base + r_pad
    k_sf_pad_aug = _round_up(k_aug // 16, 4)
    total_tiles = r_pad // 64
    prune = max_active_tiles is not None and 0 < max_active_tiles < total_tiles
    n_tiles = max_active_tiles if prune else total_tiles
    use_vec16 = bool(vec16 and k_base % 32 == 0 and r_pad % 32 == 0)
    _batched_pack_nvfp4_lora_b_kernel[(n_items, triton.cdiv(sub_rows, 32), n_tiles)](
        src_ptrs,
        q_ptrs,
        sf_ptrs,
        s_glob_ptrs,
        row_offs,
        col_offs,
        r_lives,
        scales,
        sub_rows,
        K_BASE=k_base,
        K_AUG=k_aug,
        K_SF_PAD_AUG=k_sf_pad_aug,
        BLOCK_M=32,
        PRUNE_ACTIVE=prune,
        VEC16=use_vec16,
        num_warps=4,
    )


def quantize_nvfp4_delayed_with_tail(
    x: torch.Tensor,
    entry: PackedNvfp4Weight,
    *,
    headroom: float = NVFP4_FWD_DELAYED_HEADROOM,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize ``x`` (applying static ``entry.inv_sq`` if present) into base columns of an augmented NVFP4 buffer."""
    x_in = (x * entry.inv_sq) if entry.inv_sq is not None else x
    if x_in.stride(1) != 1:
        x_in = x_in.contiguous()
    m_dim, k_dim = int(x_in.shape[0]), int(x_in.shape[1])
    k_total = k_dim + entry.k_aug_tail
    out_q, out_sf, k_sf_pad = _allocate_nvfp4_activation(m_dim, k_dim, entry.k_aug_tail, x_in.device, pack_tail=True)
    slot = entry.slot
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and not slot.ring_initialized:
        raise RuntimeError(
            "quantize_nvfp4_delayed_with_tail requires an initialized delayed ring before CUDA graph capture."
        )
    if not slot.ring_initialized:
        amax0 = x_in.abs().amax().float().clamp(min=1e-12)
        amax0_i32 = amax0.view(torch.int32)
        slot.amax_ring[0] = amax0_i32
        slot.amax_ring[1] = 0
        slot.amax_ring[2] = 0
        slot.amax_ring[3] = amax0_i32
        slot.ring_step = 0
        slot.ring_initialized = True
    step = slot.ring_step
    if capturing:
        if _active_graph_captures and _active_graph_captures[-1].device == x_in.device:
            step_ptr = _active_graph_captures[-1].record_occurrence(slot)
        else:
            step_ptr = _graph_step_ptr(x_in.device)
    else:
        step_ptr = _const_step_ptr(x_in.device, step % 3)
    k_groups = k_dim // 16
    k_grp = 16 if (m_dim >= 4096 and k_groups % 16 == 0) else (8 if k_groups % 8 == 0 else 4)
    q_warps = 4 if k_grp >= 8 else 2
    _quant_nvfp4_ptx_delayed_kernel[(triton.cdiv(m_dim, 32), triton.cdiv(k_groups, k_grp))](
        x_in,
        out_q,
        out_sf,
        slot.amax_ring,
        slot.s_glob_a_buf,
        step_ptr,
        m_dim,
        k_dim,
        k_total,
        x_in.stride(0),
        HEADROOM=float(headroom),
        K_SF_PAD=k_sf_pad,
        BLOCK_M=32,
        BLOCK_K_GRP=k_grp,
        CLEAR_RING=True,
        USE_VEC4=(k_grp >= 4),
        num_warps=q_warps,
    )
    if not capturing:
        slot.ring_step = step + 1
    return out_q, out_sf, slot.s_glob_a_buf


@triton.jit
def _batched_pack_nvfp4_bwd_lora_b_kernel(
    src_ptrs,
    q_ptrs,
    sf_ptrs,
    s_glob_ptrs,
    row_offs_ptr,
    col_offs_ptr,
    r_lives_ptr,
    scales_ptr,
    K_SUB: tl.constexpr,
    K_TOTAL: tl.constexpr,
    K_SF_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    VEC16: tl.constexpr = False,
):
    """Batched 1-launch NVFP4 quantizer updating disjoint trailing N-rows ``scaling * B^T`` for backward adjoints."""
    item = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_k = tl.program_id(2)
    src_base = tl.load(src_ptrs + item).to(tl.pointer_type(tl.bfloat16))
    q_base = tl.load(q_ptrs + item).to(tl.pointer_type(tl.uint8))
    sf_base = tl.load(sf_ptrs + item).to(tl.pointer_type(tl.float8e4nv))
    s_glob_base = tl.load(s_glob_ptrs + item).to(tl.pointer_type(tl.float32))
    row_off = tl.load(row_offs_ptr + item).to(tl.int64)
    col_off = tl.load(col_offs_ptr + item)
    r_live = tl.load(r_lives_ptr + item)
    scale = tl.load(scales_ptr + item)
    s_glob = tl.load(s_glob_base).to(tl.float32)
    inv_s_glob = 1.0 / tl.maximum(s_glob, 1e-12)

    r_local = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_local < r_live
    n_abs64 = row_off + r_local.to(tl.int64)
    k_rel = pid_k * 64 + tl.arange(0, 64)
    k_mask = k_rel < K_SUB

    ps = src_base + k_rel[:, None].to(tl.int64) * r_live.to(tl.int64) + r_local[None, :]
    if VEC16:
        r_mask_load = (r_local >> 3) < (r_live >> 3)
        ps = tl.max_contiguous(tl.multiple_of(ps, (1, 8)), (1, 8))
    else:
        r_mask_load = r_mask
    b_kr = tl.load(ps, mask=k_mask[:, None] & r_mask_load[None, :], other=0.0).to(tl.float32)
    w_rk = tl.trans(b_kr) * scale

    w_e, w_o = tl.split(tl.reshape(w_rk, (BLOCK_R, 4, 8, 2)))
    g_max_raw = tl.maximum(tl.max(tl.abs(w_e), axis=2), tl.max(tl.abs(w_o), axis=2))
    has_nz = g_max_raw > 0.0
    s_f8 = tl.where(has_nz, tl.minimum((g_max_raw * (1.0 / 6.0)) * inv_s_glob, 448.0), 0.0).to(tl.float8e4nv)
    inv_eff_s = tl.where(has_nz, 1.0 / tl.maximum(s_f8.to(tl.float32) * s_glob, 1e-12), 0.0)[:, :, None]

    packed_u32 = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[w_e * inv_eff_s, w_o * inv_eff_s],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    packed_2d = tl.reshape(packed_u32.to(tl.uint8), (BLOCK_R, 32))
    qk_offs = (col_off // 2) + pid_k * 32 + tl.arange(0, 32)
    pq = q_base + n_abs64[:, None] * (K_TOTAL // 2) + qk_offs[None, :]
    if VEC16:
        pq = tl.max_contiguous(tl.multiple_of(pq, (1, 16)), (1, 16))
    tl.store(pq, packed_2d, mask=r_mask[:, None], eviction_policy="evict_first")

    m_tile = n_abs64 // 128
    m_quad = (n_abs64 % 128) // 32
    m_in32 = n_abs64 % 32
    g_tile = (col_off // 64) + pid_k
    g4 = tl.arange(0, 4)
    sf_idx = (
        (m_tile[:, None] * (K_SF_PAD // 4) + g_tile) * 512 + m_in32[:, None] * 16 + m_quad[:, None] * 4 + g4[None, :]
    )
    tl.store(sf_base + sf_idx, s_f8, mask=r_mask[:, None])


def batched_pack_nvfp4_bwd_lora_b(
    src_ptrs: torch.Tensor,
    q_ptrs: torch.Tensor,
    sf_ptrs: torch.Tensor,
    s_glob_ptrs: torch.Tensor,
    row_offs: torch.Tensor,
    col_offs: torch.Tensor,
    r_lives: torch.Tensor,
    scales: torch.Tensor,
    *,
    k_sub: int,
    k_total: int,
    max_r: int,
    vec16: bool = False,
) -> None:
    """Launch a single batched Triton kernel packing ``scaling * B^T`` into trailing N-rows of NVFP4 ``W_bwd_aug``."""
    n_items = int(src_ptrs.numel())
    if n_items == 0 or k_sub == 0 or max_r == 0:
        return
    if k_sub % 64 != 0 or k_total % 64 != 0:
        raise ValueError(f"batched_pack_nvfp4_bwd_lora_b requires 64-aligned k_sub={k_sub}, k_total={k_total}")
    k_sf_pad = _round_up(k_total // 16, 4)
    use_vec16 = bool(vec16 and k_total % 32 == 0)
    _batched_pack_nvfp4_bwd_lora_b_kernel[(n_items, triton.cdiv(max_r, 32), k_sub // 64)](
        src_ptrs,
        q_ptrs,
        sf_ptrs,
        s_glob_ptrs,
        row_offs,
        col_offs,
        r_lives,
        scales,
        K_SUB=k_sub,
        K_TOTAL=k_total,
        K_SF_PAD=k_sf_pad,
        BLOCK_R=32,
        VEC16=use_vec16,
        num_warps=4,
    )


def pack_nvfp4_bwd_lora_b_slice_ref(
    b_mat: torch.Tensor,
    q_aug_u8: torch.Tensor,
    sf_aug: torch.Tensor,
    s_glob: torch.Tensor,
    *,
    row_off: int,
    col_off: int,
    scaling: float,
) -> None:
    """Exact CPU / reference packer writing ``scaling * b_mat^T`` into trailing N-rows of NVFP4 ``W_bwd_aug``."""
    k_sub, r_live = int(b_mat.shape[0]), int(b_mat.shape[1])
    if k_sub == 0 or r_live == 0:
        return
    if k_sub % 64 != 0 or col_off % 64 != 0:
        raise ValueError(f"Expected 64-aligned k_sub={k_sub}, col_off={col_off}")
    w_rk = b_mat.t().contiguous().float() * float(scaling)
    w_blk = w_rk.reshape(r_live, k_sub // 16, 16)
    sg = s_glob.float().clamp(min=1e-12)
    gmax = w_blk.abs().amax(dim=-1, keepdim=True)
    has_nz = gmax > 0.0
    sf_f8 = torch.where(has_nz, ((gmax * (1.0 / 6.0)) / sg).clamp(max=448.0), torch.zeros_like(gmax)).to(
        torch.float8_e4m3fn
    )
    eff_s = (sf_f8.float() * sg).clamp(min=1e-12)
    codes, _ = _encode_e2m1_ties_to_even(torch.where(has_nz, w_blk / eff_s, torch.zeros_like(w_blk)))
    pairs = codes.reshape(r_live, k_sub // 2, 2)
    q_aug_u8[row_off : row_off + r_live, col_off // 2 : (col_off + k_sub) // 2] = pairs[..., 0] | (pairs[..., 1] << 4)
    sf_flat = sf_aug.reshape(-1)
    k_sf_tiles = int(sf_aug.shape[1]) // 4
    sf_rows = sf_f8.squeeze(-1)
    rows_idx = torch.arange(row_off, row_off + r_live, device=b_mat.device, dtype=torch.long)
    m_tile = rows_idx // 128
    m_quad = (rows_idx % 128) // 32
    m_in32 = rows_idx % 32
    g4 = torch.arange(4, device=b_mat.device, dtype=torch.long)
    for pid_k in range(k_sub // 64):
        g_tile = (col_off // 64) + pid_k
        idx = (m_tile[:, None] * k_sf_tiles + g_tile) * 512 + m_in32[:, None] * 16 + m_quad[:, None] * 4 + g4[None, :]
        sf_flat[idx] = sf_rows[:, pid_k * 4 : (pid_k + 1) * 4]

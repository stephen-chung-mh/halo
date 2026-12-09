"""Model-agnostic low-precision frozen-head linear cross-entropy with zero-cancellation 2-spike decomposition.

Excises the target and argmax vocabulary spikes into exact FP32-accumulated row gathers while quantizing the
spike-free non-negative probability residual directly in Pass 2 into Blackwell NVFP4 (analytical closed-form
global scale), Blackwell DeepGEMM 1x128 FP8, or Hopper rowwise FP8 (exact online top-2 scaled-gradient monoid)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from halo.env import env_str
from halo.kernels.lowp.frozen_fp8 import (
    FrozenFP8Weight,
    _deep_gemm_dense,
    _mxfp8_mm_nt,
    _ue8m0_exp_and_inv,
    frozen_fp8_backend,
    frozen_fp8_mm_nt,
    frozen_fp8_mode,
    frozen_weight_version_key,
    hopper_fp8_fast_accum,
    pack_frozen_weight_fp8,
)
from halo.kernels.lowp.nvfp4_adjoint import (
    PackedNvfp4Weight,
    _nvfp4_scaled_mm,
    nvfp4_bwd_enabled,
    nvfp4_bwd_mode,
    pack_nvfp4_adjoint_weight,
    supports_nvfp4_adjoint,
)
from halo.kernels.lowp.precision_plan import ResolvedPrecisionPlan, resolve_ce_mode

__all__ = [
    "LowpHeadPlan",
    "clear_lowp_head_cache",
    "deepgemm_head_bucket",
    "fused_ce_lowp_mode",
    "lowp_head_ce_and_bwd_chunk",
    "lowp_head_forward_chunk",
    "resolve_lowp_head_plan",
    "warm_lowp_head_weights",
]

_VALID_MODES = frozenset({"auto", "off", "fp8", "fp8_bwd", "nvfp4", "nvfp4_bwd"})
_MIN_LOWP_CHUNK_ROWS = 128
_DEEPGEMM_HEAD_BUCKETS = (256, 512, 1024, 2048, 2560, 3584)
_CACHE_MAX_ENTRIES = 2
_FREE_MEM_SAFETY_BYTES = 2 * (1024**3)
_head_weight_cache: OrderedDict[tuple, _CachedHeadWeights] = OrderedDict()


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def deepgemm_head_bucket(rows: int) -> int:
    """Snap variable active-token chunk row counts to a small fixed DeepGEMM ladder to avoid per-step JIT misses."""
    for bucket in _DEEPGEMM_HEAD_BUCKETS:
        if rows <= bucket:
            return bucket
    return _round_up(rows, 256)


def fused_ce_lowp_mode() -> str:
    """Return validated ``HALO_FUSED_CE_LOWP`` setting (``auto``, ``off``, ``fp8``, ``fp8_bwd``, ``nvfp4``, ``nvfp4_bwd``)."""
    raw = (env_str("HALO_FUSED_CE_LOWP", "auto") or "auto").strip().lower()
    if raw in ("0", "false", "no", "none", "off"):
        return "off"
    if raw in ("", "auto"):
        return "auto"
    if raw not in _VALID_MODES:
        raise ValueError(f"HALO_FUSED_CE_LOWP must be one of {sorted(_VALID_MODES)}, got {raw!r}")
    return raw


def _resolve_effective_mode(device: torch.device) -> str:
    """Resolve ``auto`` against explicit frozen-base low-precision flags when no model plan was supplied."""
    mode = fused_ce_lowp_mode()
    if mode != "auto":
        return mode
    fp8 = frozen_fp8_mode()
    nv4 = nvfp4_bwd_mode()
    if fp8 == "auto":
        fp8 = "off"
    if nv4 == "auto":
        nv4 = "off"
    if fp8 == "off" and nv4 == "off":
        return "off"
    fp8_be = frozen_fp8_backend(device)
    nv4_on = nv4 != "off" and nvfp4_bwd_enabled(device)
    return resolve_ce_mode(mode, fp8_mode=fp8, fp8_backend=fp8_be, nvfp4_enabled=nv4_on, model_qualified=True)


@dataclass(frozen=True)
class _CachedHeadWeights:
    fp8_fwd: FrozenFP8Weight | None
    fp8_bwd: FrozenFP8Weight | None
    nvfp4_bwd: PackedNvfp4Weight | None
    vocab_pad128: int


@dataclass(frozen=True)
class LowpHeadPlan:
    """Resolved low-precision execution plan for one frozen ``lm_head`` fused CE call."""

    fwd_backend: str | None  # "deepgemm", "scaled_mm", or None (exact BF16 forward)
    bwd_backend: str  # "nvfp4", "deepgemm", or "scaled_mm"
    vocab_size: int
    vocab_pad128: int
    logits_width: int
    fp8_fwd: FrozenFP8Weight | None
    fp8_bwd: FrozenFP8Weight | None
    nvfp4_bwd: PackedNvfp4Weight | None


def clear_lowp_head_cache() -> None:
    """Release cached low-precision frozen ``lm_head`` payloads."""
    _head_weight_cache.clear()


def _estimate_head_cache_bytes(
    vocab_size: int,
    hidden_dim: int,
    *,
    fwd_fp8_backend: str | None,
    bwd_fp8_backend: str | None,
    need_fp8_fwd: bool,
    need_fp8_bwd: bool,
    need_nv4: bool,
) -> int:
    total = 0
    if need_fp8_fwd and need_fp8_bwd and fwd_fp8_backend == bwd_fp8_backend == "deepgemm":
        total += _round_up(vocab_size, 128) * hidden_dim
    else:
        if need_fp8_fwd:
            if fwd_fp8_backend == "deepgemm":
                total += _round_up(vocab_size, 128) * hidden_dim
            elif fwd_fp8_backend == "mxfp8":
                total += vocab_size * hidden_dim + _round_up(vocab_size, 128) * _round_up(hidden_dim // 32, 4)
            elif fwd_fp8_backend == "scaled_mm":
                total += vocab_size * hidden_dim
        if need_fp8_bwd:
            if bwd_fp8_backend == "deepgemm":
                total += _round_up(vocab_size, 128) * hidden_dim
            elif bwd_fp8_backend == "mxfp8":
                total += vocab_size * hidden_dim + _round_up(hidden_dim, 128) * _round_up(vocab_size // 32, 4)
            elif bwd_fp8_backend == "scaled_mm":
                total += vocab_size * hidden_dim
    if need_nv4:
        total += hidden_dim * (vocab_size // 2) + _round_up(hidden_dim, 128) * _round_up(vocab_size // 16, 4)
    return total


def _get_or_pack_head_weights(
    w_eff: torch.Tensor,
    *,
    fwd_fp8_backend: str | None,
    bwd_fp8_backend: str | None,
    need_fp8_fwd: bool,
    need_fp8_bwd: bool,
    need_nvfp4_bwd: bool,
) -> _CachedHeadWeights | None:
    vocab_size, hidden_dim = int(w_eff.shape[0]), int(w_eff.shape[1])
    vocab_pad128 = _round_up(vocab_size, 128) if ("deepgemm" in (fwd_fp8_backend, bwd_fp8_backend)) else vocab_size
    key = (
        frozen_weight_version_key(w_eff),
        fwd_fp8_backend,
        bwd_fp8_backend,
        need_fp8_fwd,
        need_fp8_bwd,
        need_nvfp4_bwd,
    )
    cached = _head_weight_cache.get(key)
    if cached is not None:
        _head_weight_cache.move_to_end(key)
        return cached

    need_bytes = _estimate_head_cache_bytes(
        vocab_size,
        hidden_dim,
        fwd_fp8_backend=fwd_fp8_backend,
        bwd_fp8_backend=bwd_fp8_backend,
        need_fp8_fwd=need_fp8_fwd,
        need_fp8_bwd=need_fp8_bwd,
        need_nv4=need_nvfp4_bwd,
    )
    free_bytes, _ = torch.cuda.mem_get_info(w_eff.device)
    cached_free = max(
        0, int(torch.cuda.memory_reserved(w_eff.device)) - int(torch.cuda.memory_allocated(w_eff.device))
    )
    if free_bytes + cached_free < need_bytes + _FREE_MEM_SAFETY_BYTES:
        return None

    fp8_fwd: FrozenFP8Weight | None = None
    fp8_bwd: FrozenFP8Weight | None = None
    if need_fp8_fwd and need_fp8_bwd and fwd_fp8_backend == bwd_fp8_backend and fwd_fp8_backend is not None:
        if fwd_fp8_backend == "deepgemm" and vocab_pad128 != vocab_size:
            w_pad = torch.zeros((vocab_pad128, hidden_dim), device=w_eff.device, dtype=w_eff.dtype)
            w_pad[:vocab_size].copy_(w_eff)
            fp8_pack = pack_frozen_weight_fp8(w_pad, need_fwd=True, need_bwd=True, backend="deepgemm")
            del w_pad
        else:
            fp8_pack = pack_frozen_weight_fp8(w_eff, need_fwd=True, need_bwd=True, backend=fwd_fp8_backend)
        if fp8_pack is None:
            return None
        fp8_fwd = fp8_pack
        fp8_bwd = fp8_pack
    else:
        if need_fp8_fwd and fwd_fp8_backend is not None:
            if fwd_fp8_backend == "deepgemm" and vocab_pad128 != vocab_size:
                w_pad = torch.zeros((vocab_pad128, hidden_dim), device=w_eff.device, dtype=w_eff.dtype)
                w_pad[:vocab_size].copy_(w_eff)
                fp8_fwd = pack_frozen_weight_fp8(w_pad, need_fwd=True, need_bwd=False, backend="deepgemm")
                del w_pad
            else:
                fp8_fwd = pack_frozen_weight_fp8(w_eff, need_fwd=True, need_bwd=False, backend=fwd_fp8_backend)
            if fp8_fwd is None:
                return None
        if need_fp8_bwd and bwd_fp8_backend is not None:
            if bwd_fp8_backend == "deepgemm" and vocab_pad128 != vocab_size:
                w_pad = torch.zeros((vocab_pad128, hidden_dim), device=w_eff.device, dtype=w_eff.dtype)
                w_pad[:vocab_size].copy_(w_eff)
                fp8_bwd = pack_frozen_weight_fp8(w_pad, need_fwd=False, need_bwd=True, backend="deepgemm")
                del w_pad
            else:
                fp8_bwd = pack_frozen_weight_fp8(w_eff, need_fwd=False, need_bwd=True, backend=bwd_fp8_backend)
            if fp8_bwd is None:
                return None

    nv4_pack: PackedNvfp4Weight | None = None
    if need_nvfp4_bwd:
        nv4_pack = pack_nvfp4_adjoint_weight(w_eff)
        if nv4_pack is None:
            return None

    entry = _CachedHeadWeights(
        fp8_fwd=fp8_fwd,
        fp8_bwd=fp8_bwd,
        nvfp4_bwd=nv4_pack,
        vocab_pad128=vocab_pad128,
    )
    _head_weight_cache[key] = entry
    while len(_head_weight_cache) > _CACHE_MAX_ENTRIES:
        _head_weight_cache.popitem(last=False)
    return entry


def resolve_lowp_head_plan(
    hidden_states: torch.Tensor,
    w_eff: torch.Tensor,
    *,
    need_x_grad: bool,
    need_w_grad: bool,
    need_b_grad: bool,
    n_active: int,
    precision_plan: ResolvedPrecisionPlan | None = None,
) -> LowpHeadPlan | None:
    """Return a validated low-precision plan for frozen-head fused linear CE, or ``None`` for exact BF16."""
    if (
        not hidden_states.is_cuda
        or not need_x_grad
        or need_w_grad
        or need_b_grad
        or n_active < _MIN_LOWP_CHUNK_ROWS
        or hidden_states.dtype != torch.bfloat16
        or w_eff.dtype != torch.bfloat16
        or w_eff.stride(1) != 1
        or type(w_eff.data) is not torch.Tensor
        or (
            torch.is_autocast_enabled(hidden_states.device.type)
            and torch.get_autocast_dtype(hidden_states.device.type) != torch.bfloat16
        )
    ):
        return None
    device = hidden_states.device
    if precision_plan is not None:
        if not precision_plan.model_qualified:
            return None
        eff_mode = precision_plan.ce_mode
        if eff_mode == "off":
            return None
        fp8_backend = (
            precision_plan.fp8_backend if precision_plan.fp8_backend is not None else frozen_fp8_backend(device)
        )
        has_nv4 = precision_plan.nvfp4_enabled or supports_nvfp4_adjoint(device)
    else:
        eff_mode = _resolve_effective_mode(device)
        if eff_mode == "off":
            return None
        fp8_backend = frozen_fp8_backend(device)
        has_nv4 = supports_nvfp4_adjoint(device)

    vocab_size, hidden_dim = int(w_eff.shape[0]), int(w_eff.shape[1])

    want_fwd_fp8 = eff_mode in ("fp8", "nvfp4")
    want_bwd_nv4 = eff_mode in ("nvfp4", "nvfp4_bwd")

    if want_bwd_nv4 and (
        not has_nv4 or vocab_size < 32 or vocab_size % 32 != 0 or hidden_dim < 16 or hidden_dim % 16 != 0
    ):
        if eff_mode == "nvfp4" and fp8_backend is not None:
            want_bwd_nv4 = False
        else:
            return None

    # Use native unpadded MXFP8 1x32 for both forward and 2-spike backward on SM100 when vocab % 32 == 0.
    fwd_fp8_backend = fp8_backend
    if fp8_backend == "mxfp8" and vocab_size >= 32 and vocab_size % 32 == 0:
        bwd_fp8_backend: str | None = "mxfp8"
    elif fp8_backend == "mxfp8":
        bwd_fp8_backend = (
            "deepgemm" if _deep_gemm_dense() is not None else ("scaled_mm" if hasattr(torch, "_scaled_mm") else None)
        )
    else:
        bwd_fp8_backend = fp8_backend

    def _can_shape(be: str | None) -> bool:
        if be is None:
            return False
        align = 128 if be == "deepgemm" else (32 if be == "mxfp8" else 16)
        return (
            hidden_dim >= align
            and hidden_dim % align == 0
            and (be == "deepgemm" or (vocab_size >= align and vocab_size % align == 0))
        )

    need_fp8_fwd = want_fwd_fp8 and _can_shape(fwd_fp8_backend)
    need_fp8_bwd = (not want_bwd_nv4) and _can_shape(bwd_fp8_backend)
    if not want_bwd_nv4 and not need_fp8_bwd:
        return None

    weights = _get_or_pack_head_weights(
        w_eff,
        fwd_fp8_backend=(fwd_fp8_backend if need_fp8_fwd else None),
        bwd_fp8_backend=(bwd_fp8_backend if need_fp8_bwd else None),
        need_fp8_fwd=need_fp8_fwd,
        need_fp8_bwd=need_fp8_bwd,
        need_nvfp4_bwd=want_bwd_nv4,
    )
    if (
        weights is None
        and need_fp8_fwd
        and need_fp8_bwd
        and fwd_fp8_backend == "mxfp8"
        and bwd_fp8_backend == "deepgemm"
    ):
        # Tight VRAM fallback: share one DeepGEMM weight payload across forward & backward.
        fwd_fp8_backend = "deepgemm"
        weights = _get_or_pack_head_weights(
            w_eff,
            fwd_fp8_backend="deepgemm",
            bwd_fp8_backend="deepgemm",
            need_fp8_fwd=True,
            need_fp8_bwd=True,
            need_nvfp4_bwd=False,
        )
    if weights is None:
        return None

    fwd_backend = fwd_fp8_backend if need_fp8_fwd else None
    bwd_backend = "nvfp4" if want_bwd_nv4 else str(bwd_fp8_backend)
    logits_width = weights.vocab_pad128 if fwd_backend == "deepgemm" else vocab_size
    return LowpHeadPlan(
        fwd_backend=fwd_backend,
        bwd_backend=bwd_backend,
        vocab_size=vocab_size,
        vocab_pad128=weights.vocab_pad128,
        logits_width=logits_width,
        fp8_fwd=weights.fp8_fwd,
        fp8_bwd=weights.fp8_bwd,
        nvfp4_bwd=weights.nvfp4_bwd,
    )


def warm_lowp_head_weights(
    w_eff: torch.Tensor, *, n_active: int = _MIN_LOWP_CHUNK_ROWS, precision_plan: ResolvedPrecisionPlan | None = None
) -> None:
    """Pre-pack and cache frozen ``lm_head`` low-precision weights before backbone activation budgeting."""
    if (
        not w_eff.is_cuda
        or w_eff.dtype != torch.bfloat16
        or w_eff.ndim != 2
        or w_eff.stride(1) != 1
        or w_eff.requires_grad
        or type(w_eff.data) is not torch.Tensor
    ):
        return
    resolve_lowp_head_plan(
        w_eff,
        w_eff,
        need_x_grad=True,
        need_w_grad=False,
        need_b_grad=False,
        n_active=n_active,
        precision_plan=precision_plan,
    )


@triton.jit
def _add_2spike_rows_kernel(
    dx_ptr,
    w_ptr,
    target_ptr,
    c_target_ptr,
    argmax_ptr,
    c_argmax_ptr,
    stride_dx,
    stride_w,
    hidden,
    BLOCK_H: tl.constexpr,
):
    """Exact FP32-accumulated ``dx[r] += c_t[r] * W[t[r]] + c_a[r] * W[a[r]]`` skipping second gather when ``c_a == 0``."""
    row = tl.program_id(0).to(tl.int64)
    col_start = tl.program_id(1) * BLOCK_H
    cols = col_start + tl.arange(0, BLOCK_H)
    mask = cols < hidden
    dx_off = row * stride_dx + cols
    acc = tl.load(dx_ptr + dx_off, mask=mask, other=0.0).to(tl.float32)

    c_t = tl.load(c_target_ptr + row)
    if c_t != 0.0:
        t_idx = tl.load(target_ptr + row).to(tl.int64)
        w_t = tl.load(w_ptr + t_idx * stride_w + cols, mask=mask, other=0.0).to(tl.float32)
        acc = acc + c_t * w_t

    c_a = tl.load(c_argmax_ptr + row)
    if c_a != 0.0:
        a_idx = tl.load(argmax_ptr + row).to(tl.int64)
        w_a = tl.load(w_ptr + a_idx * stride_w + cols, mask=mask, other=0.0).to(tl.float32)
        acc = acc + c_a * w_a

    tl.store(dx_ptr + dx_off, acc.to(dx_ptr.dtype.element_ty), mask=mask)


def _aligned_dx_perm_byte_offset(m: int, vocab_size: int) -> int:
    """256-byte-aligned offset in the upper half of BF16 ``logits_c``, disjoint from ``q_mx`` ``[0..m*V)``."""
    return ((m * vocab_size + 255) // 256) * 256


def _can_alias_dx_perm(m: int, vocab_size: int, hidden_dim: int) -> bool:
    """True iff 256B-aligned BF16 ``dx_perm [m, H]`` fits strictly inside ``logits_c`` upper half ``[m*V..2*m*V)``."""
    return _aligned_dx_perm_byte_offset(m, vocab_size) + m * hidden_dim * 2 <= 2 * m * vocab_size


def _tail_alias_slice(logits_c: torch.Tensor, logits_buf: torch.Tensor | None, nbytes: int) -> torch.Tensor | None:
    """Return a 256B-aligned uint8 slice inside unused ``logits_buf[m:]`` strictly disjoint from ``logits_c``."""
    if (
        logits_buf is None
        or nbytes <= 0
        or not logits_c.is_contiguous()
        or not logits_buf.is_contiguous()
        or logits_c.storage_offset() != 0
        or logits_buf.storage_offset() != 0
        or logits_c.untyped_storage().data_ptr() != logits_buf.untyped_storage().data_ptr()
    ):
        return None
    tail_off = _round_up(logits_c.numel() * logits_c.element_size(), 256)
    buf_bytes = logits_buf.numel() * logits_buf.element_size()
    if tail_off + nbytes > buf_bytes:
        return None
    return logits_buf.view(torch.uint8).view(-1)[tail_off : tail_off + nbytes]


@triton.jit(do_not_specialize=["m_rows", "q_cnt"])
def _add_2spike_rows_unperm_kernel(
    dx_perm_ptr,
    dx_out_ptr,
    w_ptr,
    target_ptr,
    c_target_ptr,
    argmax_ptr,
    c_argmax_ptr,
    stride_dx_perm,
    stride_dx_out,
    stride_w,
    m_rows,
    q_cnt,
    hidden,
    BLOCK_H: tl.constexpr,
    PERM_WAY: tl.constexpr = 2,
):
    """Un-permute 2-way/4-way ``dx_perm[phys(row)]`` + exact FP32 2-spike gather directly into ``dx_out[row]``."""
    row = tl.program_id(0).to(tl.int64)
    m64 = row * 0 + m_rows
    col_start = tl.program_id(1) * BLOCK_H
    cols = col_start + tl.arange(0, BLOCK_H)
    mask = cols < hidden
    if PERM_WAY == 4:
        q64 = row * 0 + q_cnt
        phys = (row % q64) * 4 + (row // q64)
    else:
        half = (m64 + 1) // 2
        phys = tl.where(row < half, 2 * row, 2 * (m64 - 1 - row) + 1)
    acc = tl.load(dx_perm_ptr + phys * stride_dx_perm + cols, mask=mask, other=0.0).to(tl.float32)

    c_t = tl.load(c_target_ptr + row)
    if c_t != 0.0:
        t_idx = tl.load(target_ptr + row).to(tl.int64)
        w_t = tl.load(w_ptr + t_idx * stride_w + cols, mask=mask, other=0.0).to(tl.float32)
        acc = acc + c_t * w_t

    c_a = tl.load(c_argmax_ptr + row)
    if c_a != 0.0:
        a_idx = tl.load(argmax_ptr + row).to(tl.int64)
        w_a = tl.load(w_ptr + a_idx * stride_w + cols, mask=mask, other=0.0).to(tl.float32)
        acc = acc + c_a * w_a

    tl.store(dx_out_ptr + row * stride_dx_out + cols, acc.to(dx_out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ce_2spike_pass1_and_excise(
    logits_ptr,
    bias_ptr,
    targets_ptr,
    losses_ptr,
    correct_ptr,
    inv_denom_ptr,
    inv_denom_scalar,
    c_target_ptr,
    argmax_idx_ptr,
    c_argmax_ptr,
    row,
    row_offset,
    vocab_size,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_BIAS: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    USE_FAST_PTX: tl.constexpr,
    RETURN_ACC: tl.constexpr,
    BLOCK_V: tl.constexpr,
    TRACK_TOP2: tl.constexpr,
):
    """Shared Pass-1 online softmax + exact 2-spike excision (plus optional top-2 row-amax monoid)."""
    target_idx = tl.load(targets_ptr + row).to(tl.int64)
    valid_t = (target_idx >= 0) & (target_idx < vocab_size)

    raw_t = tl.load(logits_ptr + row_offset + target_idx, mask=valid_t, other=0.0).to(tl.float32)
    if HAS_BIAS:
        raw_t += tl.load(bias_ptr + target_idx, mask=valid_t, other=0.0).to(tl.float32)
    if HAS_LOGIT_SCALE:
        raw_t = raw_t * logit_scale
    if HAS_SOFTCAP:
        t_t = libdevice.tanh(raw_t * inv_softcap)
        z_t = softcap * t_t
    else:
        t_t = 0.0
        z_t = raw_t

    row_max = -float("inf")
    row_sum = 0.0
    best_val = -float("inf")
    best_idx = tl.full((), 0, dtype=tl.int64)
    if TRACK_TOP2:
        v1 = 0.0
        v2 = 0.0
        i1 = tl.full((), -1, dtype=tl.int64)

    for v_start in range(0, vocab_size, BLOCK_V):
        cols = v_start + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        raw = tl.load(logits_ptr + row_offset + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            raw += tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_LOGIT_SCALE:
            raw = raw * logit_scale
        if HAS_SOFTCAP:
            arg = raw * inv_softcap
            if USE_FAST_PTX:
                tv = tl.inline_asm_elementwise(
                    "tanh.approx.f32 $0, $1;", "=f,f", [arg], dtype=tl.float32, is_pure=True, pack=1
                )
            else:
                tv = libdevice.tanh(arg)
            z = softcap * tv
        else:
            if TRACK_TOP2:
                tv = 0.0
            z = raw
        z_masked = tl.where(mask, z, -float("inf"))
        b_max = tl.max(z_masked, axis=0)
        new_max = tl.maximum(row_max, b_max)
        if TRACK_TOP2:
            if USE_FAST_PTX:
                alpha = tl.math.exp2((row_max - new_max) * 1.4426950408889634)
                e_block = tl.where(mask, tl.math.exp2((z_masked - new_max) * 1.4426950408889634), 0.0)
            else:
                alpha = tl.exp(row_max - new_max)
                e_block = tl.where(mask, tl.exp(z_masked - new_max), 0.0)
            row_sum = row_sum * alpha + tl.sum(e_block, axis=0)
        elif USE_FAST_PTX:
            row_sum = row_sum * tl.math.exp2((row_max - new_max) * 1.4426950408889634) + tl.sum(
                tl.where(mask, tl.math.exp2((z_masked - new_max) * 1.4426950408889634), 0.0), axis=0
            )
        else:
            row_sum = row_sum * tl.exp(row_max - new_max) + tl.sum(
                tl.where(mask, tl.exp(z_masked - new_max), 0.0), axis=0
            )
        row_max = new_max
        block_argmax = v_start + tl.argmax(z_masked, axis=0).to(tl.int64)
        take = b_max > best_val
        best_val = tl.where(take, b_max, best_val)
        best_idx = tl.where(take, block_argmax, best_idx)

        if TRACK_TOP2:
            # Exact online top-2 monoid of g_j = exp(z_j - row_max) * (1 - t_j^2) over j != target_idx.
            c64 = cols.to(tl.int64)
            g_raw = tl.where(mask & (c64 != target_idx), e_block * (1.0 - tv * tv if HAS_SOFTCAP else 1.0), 0.0)
            v1 = v1 * alpha
            v2 = v2 * alpha
            b_v1 = tl.max(g_raw, axis=0)
            b_i1 = v_start + tl.argmax(g_raw, axis=0).to(tl.int64)
            b_v2 = tl.max(tl.where(c64 == b_i1, 0.0, g_raw), axis=0)
            take1 = b_v1 > v1
            new_v2 = tl.where(take1, tl.maximum(v1, b_v2), tl.maximum(v2, b_v1))
            new_v1 = tl.where(take1, b_v1, v1)
            new_i1 = tl.where(take1, b_i1, i1)
            v1, i1, v2 = new_v1, new_i1, new_v2

    lse = row_max + tl.log(row_sum)
    tl.store(losses_ptr + row, tl.where(valid_t, lse - z_t, 0.0))
    if RETURN_ACC:
        tl.store(correct_ptr + row, (valid_t & (best_idx == target_idx)).to(tl.int32))

    inv_denom = tl.load(inv_denom_ptr).to(tl.float32) if HAS_INV_DENOM_PTR else inv_denom_scalar
    eff_scale = tl.where(valid_t, inv_denom, 0.0)
    l_mult = logit_scale if HAS_LOGIT_SCALE else 1.0
    p_t = tl.exp(z_t - lse)
    g_t = eff_scale * (1.0 - t_t * t_t if HAS_SOFTCAP else 1.0) * l_mult
    tl.store(c_target_ptr + row, tl.where(valid_t, -(1.0 - p_t) * g_t, 0.0))

    is_wrong = valid_t & (best_idx != target_idx)
    raw_a = tl.load(logits_ptr + row_offset + best_idx, mask=is_wrong, other=0.0).to(tl.float32)
    if HAS_BIAS:
        raw_a += tl.load(bias_ptr + best_idx, mask=is_wrong, other=0.0).to(tl.float32)
    if HAS_LOGIT_SCALE:
        raw_a = raw_a * logit_scale
    if HAS_SOFTCAP:
        t_a = libdevice.tanh(raw_a * inv_softcap)
        z_a = softcap * t_a
    else:
        t_a = 0.0
        z_a = raw_a
    p_a = tl.exp(z_a - lse)
    g_a = eff_scale * (1.0 - t_a * t_a if HAS_SOFTCAP else 1.0) * l_mult
    tl.store(argmax_idx_ptr + row, best_idx)
    tl.store(c_argmax_ptr + row, tl.where(is_wrong, p_a * g_a, 0.0))

    if TRACK_TOP2:
        max_g_no_spikes = tl.where(i1 == best_idx, v2, v1)
        row_amax = (max_g_no_spikes / tl.maximum(row_sum, 1e-30)) * eff_scale * l_mult
    else:
        row_amax = 0.0
    return lse, eff_scale, target_idx, best_idx, row_amax


@triton.jit
def _ce_2spike_block_dz(
    logits_ptr,
    bias_ptr,
    row_offset,
    cols,
    in_v,
    target_idx,
    best_idx,
    lse,
    eff_scale,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_BIAS: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    USE_FAST_PTX: tl.constexpr,
):
    """Compute one ``BLOCK_V`` tile of excised dense softmax gradient ``dz`` for Pass-2 quantization."""
    raw = tl.load(logits_ptr + row_offset + cols, mask=in_v, other=0.0).to(tl.float32)
    if HAS_BIAS:
        raw += tl.load(bias_ptr + cols, mask=in_v, other=0.0).to(tl.float32)
    if HAS_LOGIT_SCALE:
        raw = raw * logit_scale
    if HAS_SOFTCAP:
        arg = raw * inv_softcap
        if USE_FAST_PTX:
            tv = tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;", "=f,f", [arg], dtype=tl.float32, is_pure=True, pack=1
            )
        else:
            tv = libdevice.tanh(arg)
        z = softcap * tv
    else:
        tv = 0.0
        z = raw
    p = tl.math.exp2((z - lse) * 1.4426950408889634) if USE_FAST_PTX else tl.exp(z - lse)
    c64 = cols.to(tl.int64)
    is_spike = (c64 == target_idx) | (c64 == best_idx)
    dz = tl.where(in_v & (~is_spike), p * eff_scale, 0.0)
    if HAS_SOFTCAP:
        dz = dz * (1.0 - tv * tv)
    if HAS_LOGIT_SCALE:
        dz = dz * logit_scale
    return dz


@triton.jit
def _ce_2spike_nvfp4_emit_row(
    logits_ptr,
    bias_ptr,
    targets_ptr,
    losses_ptr,
    correct_ptr,
    inv_denom_ptr,
    inv_denom_scalar,
    out_q_ptr,
    out_sf_i32_ptr,
    c_target_ptr,
    argmax_idx_ptr,
    c_argmax_ptr,
    row,
    phys,
    stride_row,
    v_half64,
    vocab_size,
    k_sf_pad_q,
    s_glob,
    inv_s_glob,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_BIAS: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    USE_FAST_PTX: tl.constexpr,
    RETURN_ACC: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NEED_BARRIER: tl.constexpr,
):
    """Emit one 2-spike NVFP4 row ``row -> phys`` with packed int32 swizzled scales."""
    N_GRP: tl.constexpr = BLOCK_V // 16
    N_QUAD: tl.constexpr = BLOCK_V // 64
    n_blk_total = vocab_size // 16
    row_offset = row * stride_row
    lse, eff, t_idx, b_idx, _ = _ce_2spike_pass1_and_excise(
        logits_ptr,
        bias_ptr,
        targets_ptr,
        losses_ptr,
        correct_ptr,
        inv_denom_ptr,
        inv_denom_scalar,
        c_target_ptr,
        argmax_idx_ptr,
        c_argmax_ptr,
        row,
        row_offset,
        vocab_size,
        logit_scale,
        softcap,
        inv_softcap,
        HAS_BIAS,
        HAS_LOGIT_SCALE,
        HAS_SOFTCAP,
        HAS_INV_DENOM_PTR,
        USE_FAST_PTX,
        RETURN_ACC,
        BLOCK_V,
        False,
    )
    sf_base = ((phys // 128) * k_sf_pad_q) * 128 + (phys % 32) * 4 + ((phys % 128) // 32)
    for v_start in range(0, vocab_size, BLOCK_V):
        cols = v_start + tl.arange(0, BLOCK_V)
        dz = _ce_2spike_block_dz(
            logits_ptr,
            bias_ptr,
            row_offset,
            cols,
            cols < vocab_size,
            t_idx,
            b_idx,
            lse,
            eff,
            logit_scale,
            softcap,
            inv_softcap,
            HAS_BIAS,
            HAS_LOGIT_SCALE,
            HAS_SOFTCAP,
            USE_FAST_PTX,
        )
        x_e, x_o = tl.split(tl.reshape(dz, (N_GRP, 8, 2)))
        g_max = tl.maximum(tl.maximum(tl.max(tl.abs(x_e), axis=1), tl.max(tl.abs(x_o), axis=1)), 1e-12)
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
        packed_u8 = tl.reshape(packed_u32.to(tl.uint8), (BLOCK_V // 2,))
        if NEED_BARRIER:
            tl.debug_barrier()
        qk_offs = (v_start // 2) + tl.arange(0, BLOCK_V // 2)
        tl.store(out_q_ptr + phys * v_half64 + qk_offs, packed_u8, mask=qk_offs < v_half64)
        q_idx = (v_start // 64) + tl.arange(0, N_QUAD)
        blk_idx = q_idx[:, None] * 4 + tl.arange(0, 4)[None, :]
        sf_u8 = tl.where(blk_idx < n_blk_total, tl.reshape(s_f8.to(tl.uint8, bitcast=True), (N_QUAD, 4)), 0).to(
            tl.uint32
        )
        even, odd = tl.split(tl.reshape(sf_u8, (N_QUAD, 2, 2)))
        lo16, hi16 = tl.split(even | (odd << 8))
        sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)
        tl.store(out_sf_i32_ptr + sf_base + q_idx.to(tl.int64) * 128, sf_word, mask=q_idx < k_sf_pad_q)


@triton.jit(do_not_specialize=["inv_denom_scalar"])
def _ce_2spike_nvfp4_kernel(
    logits_ptr,
    bias_ptr,
    targets_ptr,
    losses_ptr,
    correct_ptr,
    inv_denom_ptr,
    inv_denom_scalar,
    s_glob_ptr,
    out_q_ptr,
    out_sf_i32_ptr,
    c_target_ptr,
    argmax_idx_ptr,
    c_argmax_ptr,
    stride_row,
    vocab_size,
    k_sf_pad_q,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_BIAS: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    USE_FAST_PTX: tl.constexpr,
    RETURN_ACC: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Online softmax + 2-spike excision + fused Pass-2 Blackwell NVFP4 PTX emission with analytical ``s_glob``."""
    row = tl.program_id(0).to(tl.int64)
    v_half64 = (row * 0 + vocab_size) // 2
    s_glob = tl.maximum(tl.load(s_glob_ptr).to(tl.float32), 1e-12)
    _ce_2spike_nvfp4_emit_row(
        logits_ptr,
        bias_ptr,
        targets_ptr,
        losses_ptr,
        correct_ptr,
        inv_denom_ptr,
        inv_denom_scalar,
        out_q_ptr,
        out_sf_i32_ptr,
        c_target_ptr,
        argmax_idx_ptr,
        c_argmax_ptr,
        row,
        row,
        stride_row,
        v_half64,
        vocab_size,
        k_sf_pad_q,
        s_glob,
        1.0 / s_glob,
        logit_scale,
        softcap,
        inv_softcap,
        HAS_BIAS,
        HAS_LOGIT_SCALE,
        HAS_SOFTCAP,
        HAS_INV_DENOM_PTR,
        USE_FAST_PTX,
        RETURN_ACC,
        BLOCK_V,
        False,
    )


@triton.jit(do_not_specialize=["inv_denom_scalar", "m_rows", "q_cnt"])
def _ce_2spike_nvfp4_4way_inplace_kernel(
    logits_ptr,
    bias_ptr,
    targets_ptr,
    losses_ptr,
    correct_ptr,
    inv_denom_ptr,
    inv_denom_scalar,
    s_glob_ptr,
    out_q_ptr,
    out_sf_i32_ptr,
    c_target_ptr,
    argmax_idx_ptr,
    c_argmax_ptr,
    m_rows,
    q_cnt,
    vocab_size,
    k_sf_pad_q,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_BIAS: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    USE_FAST_PTX: tl.constexpr,
    RETURN_ACC: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """4-way in-place NVFP4 2-spike CE aliasing ``q_nv4`` inside BF16 ``logits_c`` (zero extra q_nv4 allocation)."""
    pid = tl.program_id(0).to(tl.int64)
    z64 = pid * 0
    v64 = z64 + vocab_size
    m64 = z64 + m_rows
    q64 = z64 + q_cnt
    v_half64 = v64 // 2
    N_QUAD: tl.constexpr = BLOCK_V // 64
    s_glob = tl.maximum(tl.load(s_glob_ptr).to(tl.float32), 1e-12)
    inv_s_glob = 1.0 / s_glob

    if pid < m64:
        _ce_2spike_nvfp4_emit_row(
            logits_ptr,
            bias_ptr,
            targets_ptr,
            losses_ptr,
            correct_ptr,
            inv_denom_ptr,
            inv_denom_scalar,
            out_q_ptr,
            out_sf_i32_ptr,
            c_target_ptr,
            argmax_idx_ptr,
            c_argmax_ptr,
            pid,
            4 * pid,
            v64,
            v_half64,
            vocab_size,
            k_sf_pad_q,
            s_glob,
            inv_s_glob,
            logit_scale,
            softcap,
            inv_softcap,
            HAS_BIAS,
            HAS_LOGIT_SCALE,
            HAS_SOFTCAP,
            HAS_INV_DENOM_PTR,
            USE_FAST_PTX,
            RETURN_ACC,
            BLOCK_V,
            True,
        )
    tl.debug_barrier()

    for k in tl.static_range(1, 4):
        rk = pid + k * q64
        phys_k = 4 * pid + k
        if rk < m64:
            _ce_2spike_nvfp4_emit_row(
                logits_ptr,
                bias_ptr,
                targets_ptr,
                losses_ptr,
                correct_ptr,
                inv_denom_ptr,
                inv_denom_scalar,
                out_q_ptr,
                out_sf_i32_ptr,
                c_target_ptr,
                argmax_idx_ptr,
                c_argmax_ptr,
                rk,
                phys_k,
                v64,
                v_half64,
                vocab_size,
                k_sf_pad_q,
                s_glob,
                inv_s_glob,
                logit_scale,
                softcap,
                inv_softcap,
                HAS_BIAS,
                HAS_LOGIT_SCALE,
                HAS_SOFTCAP,
                HAS_INV_DENOM_PTR,
                USE_FAST_PTX,
                RETURN_ACC,
                BLOCK_V,
                False,
            )
        else:
            sf_base_k = ((phys_k // 128) * k_sf_pad_q) * 128 + (phys_k % 32) * 4 + ((phys_k % 128) // 32)
            for v_start in range(0, vocab_size, BLOCK_V):
                q_idx = (v_start // 64) + tl.arange(0, N_QUAD)
                tl.store(
                    out_sf_i32_ptr + sf_base_k + q_idx.to(tl.int64) * 128,
                    tl.zeros((N_QUAD,), dtype=tl.int32),
                    mask=q_idx < k_sf_pad_q,
                )


@triton.jit(do_not_specialize=["inv_denom_scalar"])
def _ce_2spike_fp8_1x128_kernel(
    logits_ptr,
    bias_ptr,
    targets_ptr,
    losses_ptr,
    correct_ptr,
    inv_denom_ptr,
    inv_denom_scalar,
    out_q_ptr,
    out_sf_i32_ptr,
    c_target_ptr,
    argmax_idx_ptr,
    c_argmax_ptr,
    stride_row,
    vocab_size,
    vocab_pad128,
    sf_stride_m,
    sf_stride_g,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_BIAS: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    USE_FAST_PTX: tl.constexpr,
    RETURN_ACC: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Online softmax + 2-spike excision + fused Pass-2 DeepGEMM 1x128 UE8M0 FP8 emission."""
    row = tl.program_id(0).to(tl.int64)
    row_offset = row * stride_row
    lse, eff_scale, target_idx, best_idx, _ = _ce_2spike_pass1_and_excise(
        logits_ptr,
        bias_ptr,
        targets_ptr,
        losses_ptr,
        correct_ptr,
        inv_denom_ptr,
        inv_denom_scalar,
        c_target_ptr,
        argmax_idx_ptr,
        c_argmax_ptr,
        row,
        row_offset,
        vocab_size,
        logit_scale,
        softcap,
        inv_softcap,
        HAS_BIAS,
        HAS_LOGIT_SCALE,
        HAS_SOFTCAP,
        HAS_INV_DENOM_PTR,
        USE_FAST_PTX,
        RETURN_ACC,
        BLOCK_V,
        False,
    )
    N_G512: tl.constexpr = BLOCK_V // 512
    n_blk_total = vocab_pad128 // 128
    n_g_total = (n_blk_total + 3) // 4
    for v_start in range(0, vocab_pad128, BLOCK_V):
        cols = v_start + tl.arange(0, BLOCK_V)
        in_v = cols < vocab_size
        in_pad = cols < vocab_pad128
        dz = _ce_2spike_block_dz(
            logits_ptr,
            bias_ptr,
            row_offset,
            cols,
            in_v,
            target_idx,
            best_idx,
            lse,
            eff_scale,
            logit_scale,
            softcap,
            inv_softcap,
            HAS_BIAS,
            HAS_LOGIT_SCALE,
            HAS_SOFTCAP,
            USE_FAST_PTX,
        )
        dz_3d = tl.reshape(dz, (N_G512, 4, 128))
        amax = tl.max(tl.abs(dz_3d), axis=2)
        exp, inv = _ue8m0_exp_and_inv(amax, 0.0, 448.0)
        q_3d = (dz_3d * inv[:, :, None]).to(tl.float8e4nv)
        tl.store(out_q_ptr + row * vocab_pad128 + cols, tl.reshape(q_3d, (BLOCK_V,)), mask=in_pad)

        g_idx = (v_start // 512) + tl.arange(0, N_G512)
        blk_idx = g_idx[:, None] * 4 + tl.arange(0, 4)[None, :]
        valid_blk = blk_idx < n_blk_total
        shifts = (tl.arange(0, 4) * 8)[None, :]
        packed = tl.sum(tl.where(valid_blk, (exp & 0xFF) << shifts, 0), axis=1).to(tl.int32)
        tl.store(
            out_sf_i32_ptr + row * sf_stride_m + g_idx.to(tl.int64) * sf_stride_g,
            packed,
            mask=g_idx < n_g_total,
        )


@triton.jit(do_not_specialize=["inv_denom_scalar"])
def _ce_2spike_mxfp8_1x32_kernel(
    logits_ptr,
    bias_ptr,
    targets_ptr,
    losses_ptr,
    correct_ptr,
    inv_denom_ptr,
    inv_denom_scalar,
    out_q_ptr,
    out_sf_i32_ptr,
    c_target_ptr,
    argmax_idx_ptr,
    c_argmax_ptr,
    stride_row,
    vocab_size,
    k_sf_pad_q,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_BIAS: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    USE_FAST_PTX: tl.constexpr,
    RETURN_ACC: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Online softmax + 2-spike excision + fused Pass-2 Blackwell MXFP8 1x32 SWIZZLE_32_4_4 emission."""
    row = tl.program_id(0).to(tl.int64)
    row_offset = row * stride_row
    lse, eff_scale, target_idx, best_idx, _ = _ce_2spike_pass1_and_excise(
        logits_ptr,
        bias_ptr,
        targets_ptr,
        losses_ptr,
        correct_ptr,
        inv_denom_ptr,
        inv_denom_scalar,
        c_target_ptr,
        argmax_idx_ptr,
        c_argmax_ptr,
        row,
        row_offset,
        vocab_size,
        logit_scale,
        softcap,
        inv_softcap,
        HAS_BIAS,
        HAS_LOGIT_SCALE,
        HAS_SOFTCAP,
        HAS_INV_DENOM_PTR,
        USE_FAST_PTX,
        RETURN_ACC,
        BLOCK_V,
        False,
    )
    m_tile = row // 128
    m_sub = (row % 128) // 32
    m_in32 = row % 32
    sf_row_base = (m_tile * k_sf_pad_q) * 128 + m_in32 * 4 + m_sub
    N_Q128: tl.constexpr = BLOCK_V // 128
    n_blk_total = vocab_size // 32
    for v_start in range(0, vocab_size, BLOCK_V):
        cols = v_start + tl.arange(0, BLOCK_V)
        in_v = cols < vocab_size
        dz = _ce_2spike_block_dz(
            logits_ptr,
            bias_ptr,
            row_offset,
            cols,
            in_v,
            target_idx,
            best_idx,
            lse,
            eff_scale,
            logit_scale,
            softcap,
            inv_softcap,
            HAS_BIAS,
            HAS_LOGIT_SCALE,
            HAS_SOFTCAP,
            USE_FAST_PTX,
        )
        dz_3d = tl.reshape(dz, (N_Q128, 4, 32))
        exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(dz_3d), axis=2), 0.0, 448.0)
        q_1d = tl.reshape((dz_3d * inv[:, :, None]).to(tl.float8e4nv), (BLOCK_V,))
        tl.store(out_q_ptr + row * vocab_size + cols, q_1d, mask=in_v)

        g_tiles = (v_start // 128) + tl.arange(0, N_Q128)
        blk_idx = g_tiles[:, None] * 4 + tl.arange(0, 4)[None, :]
        exp_u32 = tl.where(blk_idx < n_blk_total, (exp & 0xFF).to(tl.uint32), 0)
        even, odd = tl.split(tl.reshape(exp_u32, (N_Q128, 2, 2)))
        lo16, hi16 = tl.split(even | (odd << 8))
        sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)
        tl.store(out_sf_i32_ptr + sf_row_base + g_tiles.to(tl.int64) * 128, sf_word, mask=g_tiles < k_sf_pad_q)


@triton.jit(do_not_specialize=["inv_denom_scalar", "m_rows"])
def _ce_2spike_mxfp8_1x32_paired_inplace_kernel(
    logits_ptr,
    bias_ptr,
    targets_ptr,
    losses_ptr,
    correct_ptr,
    inv_denom_ptr,
    inv_denom_scalar,
    out_q_ptr,
    out_sf_i32_ptr,
    c_target_ptr,
    argmax_idx_ptr,
    c_argmax_ptr,
    m_rows,
    vocab_size,
    k_sf_pad_q,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_BIAS: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    USE_FAST_PTX: tl.constexpr,
    RETURN_ACC: tl.constexpr,
    BLOCK_V: tl.constexpr,
    PREDICATED_BARRIER: tl.constexpr = True,
):
    """Paired high/low-row CTA writing MXFP8 ``q_mx`` in-place into the lower half ``[0..m*V)`` of BF16 ``logits``."""
    pid = tl.program_id(0).to(tl.int64)
    z64 = pid * 0
    v64 = z64 + vocab_size
    m64 = z64 + m_rows
    N_Q128: tl.constexpr = BLOCK_V // 128
    n_blk_total = vocab_size // 32

    # Row A: r_lo = pid -> physical row 2*pid (bytes [2*pid*V .. (2*pid+1)*V) inside its own 2*V BF16 read span).
    r_lo = pid
    lo_offset = r_lo * v64
    lse_lo, eff_lo, t_lo, b_lo, _ = _ce_2spike_pass1_and_excise(
        logits_ptr,
        bias_ptr,
        targets_ptr,
        losses_ptr,
        correct_ptr,
        inv_denom_ptr,
        inv_denom_scalar,
        c_target_ptr,
        argmax_idx_ptr,
        c_argmax_ptr,
        r_lo,
        lo_offset,
        vocab_size,
        logit_scale,
        softcap,
        inv_softcap,
        HAS_BIAS,
        HAS_LOGIT_SCALE,
        HAS_SOFTCAP,
        HAS_INV_DENOM_PTR,
        USE_FAST_PTX,
        RETURN_ACC,
        BLOCK_V,
        False,
    )
    phys_lo = 2 * pid
    sf_base_lo = ((phys_lo // 128) * k_sf_pad_q) * 128 + (phys_lo % 32) * 4 + ((phys_lo % 128) // 32)
    n_tiles = tl.cdiv(vocab_size, BLOCK_V)
    for tile_idx in range(0, n_tiles):
        v_start = tile_idx * BLOCK_V
        cols = v_start + tl.arange(0, BLOCK_V)
        in_v = cols < vocab_size
        dz = _ce_2spike_block_dz(
            logits_ptr,
            bias_ptr,
            lo_offset,
            cols,
            in_v,
            t_lo,
            b_lo,
            lse_lo,
            eff_lo,
            logit_scale,
            softcap,
            inv_softcap,
            HAS_BIAS,
            HAS_LOGIT_SCALE,
            HAS_SOFTCAP,
            USE_FAST_PTX,
        )
        dz_3d = tl.reshape(dz, (N_Q128, 4, 32))
        exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(dz_3d), axis=2), 0.0, 448.0)
        q_1d = tl.reshape((dz_3d * inv[:, :, None]).to(tl.float8e4nv), (BLOCK_V,))
        # Exponential WAR barriers on tiles t_k = 2^k - 2 (0, 2, 6, 14, 30, ...) fence BF16 reads before FP8 writes.
        if not PREDICATED_BARRIER or (((tile_idx + 2) & (tile_idx + 1)) == 0):
            tl.debug_barrier()
        tl.store(out_q_ptr + phys_lo * v64 + cols, q_1d, mask=in_v)

        g_tiles = (v_start // 128) + tl.arange(0, N_Q128)
        blk_idx = g_tiles[:, None] * 4 + tl.arange(0, 4)[None, :]
        exp_u32 = tl.where(blk_idx < n_blk_total, (exp & 0xFF).to(tl.uint32), 0)
        even, odd = tl.split(tl.reshape(exp_u32, (N_Q128, 2, 2)))
        lo16, hi16 = tl.split(even | (odd << 8))
        sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)
        tl.store(out_sf_i32_ptr + sf_base_lo + g_tiles.to(tl.int64) * 128, sf_word, mask=g_tiles < k_sf_pad_q)

    # Fence all warps' BF16 reads of r_lo before writing phys_hi into [(2*pid+1)*V .. 2*(pid+1)*V).
    tl.debug_barrier()

    # Row B: r_hi = m - 1 - pid (strictly > r_lo; lives in immutable upper half [m*V .. 2*m*V)) -> phys 2*pid + 1.
    r_hi = m64 - 1 - pid
    if r_hi > r_lo:
        hi_offset = r_hi * v64
        lse_hi, eff_hi, t_hi, b_hi, _ = _ce_2spike_pass1_and_excise(
            logits_ptr,
            bias_ptr,
            targets_ptr,
            losses_ptr,
            correct_ptr,
            inv_denom_ptr,
            inv_denom_scalar,
            c_target_ptr,
            argmax_idx_ptr,
            c_argmax_ptr,
            r_hi,
            hi_offset,
            vocab_size,
            logit_scale,
            softcap,
            inv_softcap,
            HAS_BIAS,
            HAS_LOGIT_SCALE,
            HAS_SOFTCAP,
            HAS_INV_DENOM_PTR,
            USE_FAST_PTX,
            RETURN_ACC,
            BLOCK_V,
            False,
        )
        phys_hi = 2 * pid + 1
        sf_base_hi = ((phys_hi // 128) * k_sf_pad_q) * 128 + (phys_hi % 32) * 4 + ((phys_hi % 128) // 32)
        for v_start in range(0, vocab_size, BLOCK_V):
            cols = v_start + tl.arange(0, BLOCK_V)
            in_v = cols < vocab_size
            dz = _ce_2spike_block_dz(
                logits_ptr,
                bias_ptr,
                hi_offset,
                cols,
                in_v,
                t_hi,
                b_hi,
                lse_hi,
                eff_hi,
                logit_scale,
                softcap,
                inv_softcap,
                HAS_BIAS,
                HAS_LOGIT_SCALE,
                HAS_SOFTCAP,
                USE_FAST_PTX,
            )
            dz_3d = tl.reshape(dz, (N_Q128, 4, 32))
            exp, inv = _ue8m0_exp_and_inv(tl.max(tl.abs(dz_3d), axis=2), 0.0, 448.0)
            q_1d = tl.reshape((dz_3d * inv[:, :, None]).to(tl.float8e4nv), (BLOCK_V,))
            tl.store(out_q_ptr + phys_hi * v64 + cols, q_1d, mask=in_v)

            g_tiles = (v_start // 128) + tl.arange(0, N_Q128)
            blk_idx = g_tiles[:, None] * 4 + tl.arange(0, 4)[None, :]
            exp_u32 = tl.where(blk_idx < n_blk_total, (exp & 0xFF).to(tl.uint32), 0)
            even, odd = tl.split(tl.reshape(exp_u32, (N_Q128, 2, 2)))
            lo16, hi16 = tl.split(even | (odd << 8))
            sf_word = (lo16 | (hi16 << 16)).to(tl.int32, bitcast=True)
            tl.store(out_sf_i32_ptr + sf_base_hi + g_tiles.to(tl.int64) * 128, sf_word, mask=g_tiles < k_sf_pad_q)


@triton.jit(do_not_specialize=["inv_denom_scalar"])
def _ce_2spike_fp8_rowwise_kernel(
    logits_ptr,
    bias_ptr,
    targets_ptr,
    losses_ptr,
    correct_ptr,
    inv_denom_ptr,
    inv_denom_scalar,
    out_q_ptr,
    out_scale_ptr,
    c_target_ptr,
    argmax_idx_ptr,
    c_argmax_ptr,
    stride_row,
    vocab_size,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_BIAS: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    USE_FAST_PTX: tl.constexpr,
    RETURN_ACC: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Online softmax + exact online top-2 scaled-gradient monoid + fused Pass-2 Hopper rowwise FP8 emission."""
    row = tl.program_id(0).to(tl.int64)
    row_offset = row * stride_row
    lse, eff_scale, target_idx, best_idx, row_amax = _ce_2spike_pass1_and_excise(
        logits_ptr,
        bias_ptr,
        targets_ptr,
        losses_ptr,
        correct_ptr,
        inv_denom_ptr,
        inv_denom_scalar,
        c_target_ptr,
        argmax_idx_ptr,
        c_argmax_ptr,
        row,
        row_offset,
        vocab_size,
        logit_scale,
        softcap,
        inv_softcap,
        HAS_BIAS,
        HAS_LOGIT_SCALE,
        HAS_SOFTCAP,
        HAS_INV_DENOM_PTR,
        USE_FAST_PTX,
        RETURN_ACC,
        BLOCK_V,
        True,
    )
    scale_row = tl.where(row_amax > 0.0, row_amax / 448.0, 1.0)
    inv_scale_row = tl.where(row_amax > 0.0, 448.0 / row_amax, 1.0)
    tl.store(out_scale_ptr + row, scale_row)

    for v_start in range(0, vocab_size, BLOCK_V):
        cols = v_start + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        dz = _ce_2spike_block_dz(
            logits_ptr,
            bias_ptr,
            row_offset,
            cols,
            mask,
            target_idx,
            best_idx,
            lse,
            eff_scale,
            logit_scale,
            softcap,
            inv_softcap,
            HAS_BIAS,
            HAS_LOGIT_SCALE,
            HAS_SOFTCAP,
            USE_FAST_PTX,
        )
        tl.store(out_q_ptr + row * vocab_size + cols, (dz * inv_scale_row).to(tl.float8e4nv), mask=mask)


def lowp_head_forward_chunk(
    x_c: torch.Tensor,
    w_eff: torch.Tensor,
    plan: LowpHeadPlan,
    logits_buf: torch.Tensor | None,
) -> torch.Tensor:
    """Compute ``x_c @ W_eff^T`` for one active-token chunk using the resolved low-precision or exact backend."""
    m = int(x_c.shape[0])
    if plan.fwd_backend is None or plan.fp8_fwd is None or m < _MIN_LOWP_CHUNK_ROWS:
        if logits_buf is not None and logits_buf.shape[1] == plan.vocab_size:
            return torch.matmul(x_c, w_eff.t(), out=logits_buf[:m])
        return torch.matmul(x_c, w_eff.t())
    if plan.fwd_backend == "mxfp8":
        dst = logits_buf[:m] if (logits_buf is not None and logits_buf.shape[1] == plan.vocab_size) else None
        return frozen_fp8_mm_nt(x_c, plan.fp8_fwd, out=dst, min_m=_MIN_LOWP_CHUNK_ROWS)
    if plan.fwd_backend == "deepgemm":
        m_pad = deepgemm_head_bucket(m)
        dst_pad = (
            logits_buf[:m_pad]
            if (logits_buf is not None and logits_buf.shape[0] >= m_pad and logits_buf.shape[1] == plan.logits_width)
            else torch.empty((m_pad, plan.logits_width), device=x_c.device, dtype=x_c.dtype)
        )
        if m_pad == m:
            return frozen_fp8_mm_nt(x_c, plan.fp8_fwd, out=dst_pad, min_m=_MIN_LOWP_CHUNK_ROWS)
        x_pad = torch.zeros((m_pad, x_c.shape[1]), device=x_c.device, dtype=x_c.dtype)
        x_pad[:m].copy_(x_c)
        return frozen_fp8_mm_nt(x_pad, plan.fp8_fwd, out=dst_pad, min_m=_MIN_LOWP_CHUNK_ROWS)[:m]
    # Hopper _scaled_mm requires M % 16 == 0.
    m_pad16 = _round_up(m, 16)
    if m_pad16 == m:
        dst = logits_buf[:m] if (logits_buf is not None and logits_buf.shape[1] == plan.vocab_size) else None
        return frozen_fp8_mm_nt(x_c, plan.fp8_fwd, out=dst, min_m=_MIN_LOWP_CHUNK_ROWS)
    x_pad = torch.zeros((m_pad16, x_c.shape[1]), device=x_c.device, dtype=x_c.dtype)
    x_pad[:m].copy_(x_c)
    if logits_buf is not None and logits_buf.shape[0] >= m_pad16 and logits_buf.shape[1] == plan.vocab_size:
        return frozen_fp8_mm_nt(x_pad, plan.fp8_fwd, out=logits_buf[:m_pad16], min_m=_MIN_LOWP_CHUNK_ROWS)[:m]
    out_pad = frozen_fp8_mm_nt(x_pad, plan.fp8_fwd, min_m=_MIN_LOWP_CHUNK_ROWS)
    if logits_buf is not None and logits_buf.shape[1] == plan.vocab_size:
        logits_buf[:m].copy_(out_pad[:m])
        return logits_buf[:m]
    return out_pad[:m]


def lowp_head_ce_and_bwd_chunk(
    logits_c: torch.Tensor,
    w_eff: torch.Tensor,
    bias_arg: torch.Tensor,
    y_c: torch.Tensor,
    *,
    plan: LowpHeadPlan,
    inv_denom_arg: torch.Tensor,
    inv_denom_scalar: float,
    has_inv_denom_ptr: bool,
    has_bias: bool,
    has_scale: bool,
    has_cap: bool,
    l_scale: float,
    s_cap: float,
    inv_cap: float,
    use_fast_ptx: bool,
    return_acc: bool,
    block_v: int,
    dx_out: torch.Tensor | None = None,
    sf_mx_pool: torch.Tensor | None = None,
    logits_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused 2-spike CE + Pass-2 quantization + low-precision adjoint GEMM + exact FP32-accumulated 2-spike gather."""
    m = int(logits_c.shape[0])
    device = logits_c.device
    hidden_dim = int(w_eff.shape[1])
    vocab_size = plan.vocab_size

    losses_c = torch.empty(m, device=device, dtype=torch.float32)
    correct_c = torch.empty(m, device=device, dtype=torch.int32) if return_acc else losses_c
    if m == 0:
        dx_empty = dx_out if dx_out is not None else torch.empty((0, hidden_dim), device=device, dtype=torch.bfloat16)
        return losses_c, correct_c, dx_empty
    c_target = torch.empty(m, device=device, dtype=torch.float32)
    argmax_idx = torch.empty(m, device=device, dtype=torch.int64)
    c_argmax = torch.empty(m, device=device, dtype=torch.float32)
    dx_disjoint = dx_out is None or dx_out.untyped_storage().data_ptr() != logits_c.untyped_storage().data_ptr()

    if plan.bwd_backend == "nvfp4" and plan.nvfp4_bwd is not None:
        m_pad16 = _round_up(m, 16)
        m_pad = _round_up(m_pad16, 128)
        k_sf_pad = _round_up(vocab_size // 16, 4)
        if sf_mx_pool is not None and sf_mx_pool.shape[0] >= m_pad and sf_mx_pool.shape[1] == k_sf_pad:
            sf_nv4 = sf_mx_pool[:m_pad].view(torch.float8_e4m3fn)
        else:
            sf_nv4 = torch.empty((m_pad, k_sf_pad), device=device, dtype=torch.float8_e4m3fn)
        s_factor = (0.5 * (l_scale if has_scale else 1.0)) / (6.0 * 448.0)
        if has_inv_denom_ptr:
            s_glob_t = (inv_denom_arg.float() * s_factor).clamp(min=1e-12).reshape(())
        else:
            s_glob_t = torch.tensor(max(inv_denom_scalar * s_factor, 1e-12), device=device, dtype=torch.float32)
        q_tail = _tail_alias_slice(logits_c, logits_buf, m_pad16 * (vocab_size // 2)) if dx_disjoint else None
        can_4way_inplace = (
            q_tail is None
            and m >= 2048
            and logits_c.is_contiguous()
            and logits_c.dtype == torch.bfloat16
            and logits_c.shape[1] == vocab_size
            and vocab_size % 32 == 0
            and logits_c.data_ptr() % 16 == 0
            and dx_disjoint
        )
        if can_4way_inplace:
            q_cnt = m_pad16 // 4
            if m_pad != m_pad16:
                sf_nv4[(m_pad16 // 128) * 128 :].zero_()
            raw_u8 = logits_c.view(torch.uint8).view(-1)
            q_nv4 = raw_u8[: m_pad16 * (vocab_size // 2)].view(m_pad16, vocab_size // 2)
            _ce_2spike_nvfp4_4way_inplace_kernel[(q_cnt,)](
                logits_c,
                bias_arg,
                y_c,
                losses_c,
                correct_c,
                inv_denom_arg,
                inv_denom_scalar,
                s_glob_t,
                q_nv4,
                sf_nv4.view(torch.int32),
                c_target,
                argmax_idx,
                c_argmax,
                m,
                q_cnt,
                vocab_size,
                k_sf_pad // 4,
                l_scale,
                s_cap,
                inv_cap,
                HAS_BIAS=has_bias,
                HAS_LOGIT_SCALE=has_scale,
                HAS_SOFTCAP=has_cap,
                HAS_INV_DENOM_PTR=has_inv_denom_ptr,
                USE_FAST_PTX=use_fast_ptx,
                RETURN_ACC=return_acc,
                BLOCK_V=block_v,
                num_warps=4,
            )
            dx_off = _round_up(m_pad16 * (vocab_size // 2), 256)
            dx_perm_bytes = m_pad16 * hidden_dim * 2
            if logits_c.data_ptr() % 256 == 0 and dx_off + dx_perm_bytes <= 2 * m * vocab_size:
                dx_perm = raw_u8[dx_off : dx_off + dx_perm_bytes].view(torch.bfloat16).view(m_pad16, hidden_dim)
                dx_res = _nvfp4_scaled_mm(q_nv4, sf_nv4, s_glob_t, plan.nvfp4_bwd, dtype=torch.bfloat16, out=dx_perm)
            else:
                dx_res = _nvfp4_scaled_mm(q_nv4, sf_nv4, s_glob_t, plan.nvfp4_bwd, dtype=torch.bfloat16, out=None)
            dx_c = dx_out if dx_out is not None else torch.empty((m, hidden_dim), device=device, dtype=torch.bfloat16)
            _add_2spike_rows_unperm_kernel[(m, triton.cdiv(hidden_dim, 1024))](
                dx_res,
                dx_c,
                w_eff,
                y_c,
                c_target,
                argmax_idx,
                c_argmax,
                dx_res.stride(0),
                dx_c.stride(0),
                w_eff.stride(0),
                m,
                q_cnt,
                hidden_dim,
                BLOCK_H=1024,
                PERM_WAY=4,
                num_warps=4,
            )
            return losses_c, correct_c, dx_c
        if m_pad != m:
            sf_nv4[(m // 128) * 128 :].zero_()
        if q_tail is not None:
            q_nv4 = q_tail.view(m_pad16, vocab_size // 2)
        else:
            q_nv4 = torch.empty((m_pad16, vocab_size // 2), device=device, dtype=torch.uint8)
        if m_pad16 != m:
            q_nv4[m:].zero_()
        _ce_2spike_nvfp4_kernel[(m,)](
            logits_c,
            bias_arg,
            y_c,
            losses_c,
            correct_c,
            inv_denom_arg,
            inv_denom_scalar,
            s_glob_t,
            q_nv4,
            sf_nv4.view(torch.int32),
            c_target,
            argmax_idx,
            c_argmax,
            logits_c.stride(0),
            vocab_size,
            k_sf_pad // 4,
            l_scale,
            s_cap,
            inv_cap,
            HAS_BIAS=has_bias,
            HAS_LOGIT_SCALE=has_scale,
            HAS_SOFTCAP=has_cap,
            HAS_INV_DENOM_PTR=has_inv_denom_ptr,
            USE_FAST_PTX=use_fast_ptx,
            RETURN_ACC=return_acc,
            BLOCK_V=block_v,
            num_warps=8,
        )
        if m_pad16 == m and dx_out is not None and dx_out.is_contiguous() and dx_out.dtype == torch.bfloat16:
            dx_c = _nvfp4_scaled_mm(q_nv4, sf_nv4, s_glob_t, plan.nvfp4_bwd, dtype=torch.bfloat16, out=dx_out)
        elif (
            q_tail is not None
            and dx_out is not None
            and logits_c.data_ptr() % 256 == 0
            and m_pad16 * hidden_dim * 2 <= logits_c.numel() * logits_c.element_size()
        ):
            dx_pad = (
                logits_c.view(torch.uint8)
                .view(-1)[: m_pad16 * hidden_dim * 2]
                .view(torch.bfloat16)
                .view(m_pad16, hidden_dim)
            )
            _nvfp4_scaled_mm(q_nv4, sf_nv4, s_glob_t, plan.nvfp4_bwd, dtype=torch.bfloat16, out=dx_pad)
            dx_out.copy_(dx_pad[:m])
            dx_c = dx_out
        else:
            dx_res = _nvfp4_scaled_mm(q_nv4, sf_nv4, s_glob_t, plan.nvfp4_bwd, dtype=torch.bfloat16, out=None)[:m]
            if dx_out is not None:
                dx_out.copy_(dx_res)
                dx_c = dx_out
            else:
                dx_c = dx_res
        del q_nv4, sf_nv4
    elif plan.bwd_backend == "mxfp8" and plan.fp8_bwd is not None:
        assert plan.fp8_bwd.data_nn is not None and plan.fp8_bwd.sf_nn is not None
        m_pad = _round_up(m, 128)
        k_sf_pad = _round_up(vocab_size // 32, 4)
        if sf_mx_pool is not None and sf_mx_pool.shape[0] >= m_pad and sf_mx_pool.shape[1] == k_sf_pad:
            sf_mx = sf_mx_pool[:m_pad]
        else:
            sf_mx = torch.empty((m_pad, k_sf_pad), device=device, dtype=torch.uint8)
        if m_pad != m:
            sf_mx[(m // 128) * 128 :].zero_()
        q_tail = _tail_alias_slice(logits_c, logits_buf, m * vocab_size) if dx_disjoint else None
        can_paired_inplace = (
            q_tail is None
            and m >= 2048
            and logits_c.is_contiguous()
            and logits_c.dtype == torch.bfloat16
            and logits_c.shape[1] == vocab_size
            and vocab_size % 32 == 0
            and logits_c.data_ptr() % 16 == 0
            and dx_disjoint
        )
        if can_paired_inplace:
            raw_u8 = logits_c.view(torch.uint8).view(-1)
            q_mx = raw_u8[: m * vocab_size].view(torch.float8_e4m3fn).view(m, vocab_size)
            half = (m + 1) // 2
            _ce_2spike_mxfp8_1x32_paired_inplace_kernel[(half,)](
                logits_c,
                bias_arg,
                y_c,
                losses_c,
                correct_c,
                inv_denom_arg,
                inv_denom_scalar,
                q_mx,
                sf_mx.view(torch.int32),
                c_target,
                argmax_idx,
                c_argmax,
                m,
                vocab_size,
                k_sf_pad // 4,
                l_scale,
                s_cap,
                inv_cap,
                HAS_BIAS=has_bias,
                HAS_LOGIT_SCALE=has_scale,
                HAS_SOFTCAP=has_cap,
                HAS_INV_DENOM_PTR=has_inv_denom_ptr,
                USE_FAST_PTX=use_fast_ptx,
                RETURN_ACC=return_acc,
                BLOCK_V=block_v,
                PREDICATED_BARRIER=False,
                num_warps=4,
            )
            if logits_c.data_ptr() % 256 == 0 and _can_alias_dx_perm(m, vocab_size, hidden_dim):
                dx_off = _aligned_dx_perm_byte_offset(m, vocab_size)
                dx_perm = raw_u8[dx_off : dx_off + m * hidden_dim * 2].view(torch.bfloat16).view(m, hidden_dim)
            else:
                dx_perm = torch.empty((m, hidden_dim), device=device, dtype=torch.bfloat16)
            _mxfp8_mm_nt(q_mx, sf_mx.view(torch.float8_e8m0fnu), plan.fp8_bwd.data_nn, plan.fp8_bwd.sf_nn, out=dx_perm)
            dx_c = dx_out if dx_out is not None else torch.empty((m, hidden_dim), device=device, dtype=torch.bfloat16)
            _add_2spike_rows_unperm_kernel[(m, triton.cdiv(hidden_dim, 1024))](
                dx_perm,
                dx_c,
                w_eff,
                y_c,
                c_target,
                argmax_idx,
                c_argmax,
                dx_perm.stride(0),
                dx_c.stride(0),
                w_eff.stride(0),
                m,
                0,
                hidden_dim,
                BLOCK_H=1024,
                PERM_WAY=2,
                num_warps=4,
            )
            return losses_c, correct_c, dx_c
        if q_tail is not None:
            q_mx = q_tail.view(torch.float8_e4m3fn).view(m, vocab_size)
        else:
            q_mx = torch.empty((m, vocab_size), device=device, dtype=torch.float8_e4m3fn)
        _ce_2spike_mxfp8_1x32_kernel[(m,)](
            logits_c,
            bias_arg,
            y_c,
            losses_c,
            correct_c,
            inv_denom_arg,
            inv_denom_scalar,
            q_mx,
            sf_mx.view(torch.int32),
            c_target,
            argmax_idx,
            c_argmax,
            logits_c.stride(0),
            vocab_size,
            k_sf_pad // 4,
            l_scale,
            s_cap,
            inv_cap,
            HAS_BIAS=has_bias,
            HAS_LOGIT_SCALE=has_scale,
            HAS_SOFTCAP=has_cap,
            HAS_INV_DENOM_PTR=has_inv_denom_ptr,
            USE_FAST_PTX=use_fast_ptx,
            RETURN_ACC=return_acc,
            BLOCK_V=block_v,
            num_warps=(4 if m >= 1536 else 8),
        )
        dx_c = _mxfp8_mm_nt(
            q_mx, sf_mx.view(torch.float8_e8m0fnu), plan.fp8_bwd.data_nn, plan.fp8_bwd.sf_nn, out=dx_out
        )
        del q_mx, sf_mx
    elif plan.bwd_backend == "deepgemm" and plan.fp8_bwd is not None:
        dg = _deep_gemm_dense()
        v_pad = plan.vocab_pad128
        ng = triton.cdiv(v_pad // 128, 4)
        m_pad = deepgemm_head_bucket(m)
        q_f8 = torch.empty((m_pad, v_pad), device=device, dtype=torch.float8_e4m3fn)
        sf_f8 = torch.empty((ng, m_pad), device=device, dtype=torch.int32).t()
        if m_pad != m:
            q_f8[m:].zero_()
            sf_f8[m:].zero_()
        _ce_2spike_fp8_1x128_kernel[(m,)](
            logits_c,
            bias_arg,
            y_c,
            losses_c,
            correct_c,
            inv_denom_arg,
            inv_denom_scalar,
            q_f8,
            sf_f8,
            c_target,
            argmax_idx,
            c_argmax,
            logits_c.stride(0),
            vocab_size,
            v_pad,
            sf_f8.stride(0),
            sf_f8.stride(1),
            l_scale,
            s_cap,
            inv_cap,
            HAS_BIAS=has_bias,
            HAS_LOGIT_SCALE=has_scale,
            HAS_SOFTCAP=has_cap,
            HAS_INV_DENOM_PTR=has_inv_denom_ptr,
            USE_FAST_PTX=use_fast_ptx,
            RETURN_ACC=return_acc,
            BLOCK_V=block_v,
            num_warps=8,
        )
        if m_pad == m:
            direct_dx = dx_out is not None and dx_out.is_contiguous() and dx_out.dtype == torch.bfloat16
            dx_tmp = dx_out if direct_dx else torch.empty((m, hidden_dim), device=device, dtype=torch.bfloat16)
            dg.fp8_gemm_nn((q_f8, sf_f8), (plan.fp8_bwd.data_nn, plan.fp8_bwd.sf_nn), dx_tmp)
            if dx_out is not None and not direct_dx:
                dx_out.copy_(dx_tmp)
                dx_c = dx_out
            else:
                dx_c = dx_tmp
        else:
            dx_pad = torch.empty((m_pad, hidden_dim), device=device, dtype=torch.bfloat16)
            dg.fp8_gemm_nn((q_f8, sf_f8), (plan.fp8_bwd.data_nn, plan.fp8_bwd.sf_nn), dx_pad)
            if dx_out is not None:
                dx_out.copy_(dx_pad[:m])
                dx_c = dx_out
            else:
                dx_c = dx_pad[:m]
            del dx_pad
        del q_f8, sf_f8
    else:
        assert plan.fp8_bwd is not None and plan.fp8_bwd.data_nn is not None and plan.fp8_bwd.sf_nn is not None
        m_pad16 = _round_up(m, 16)
        q_f8 = torch.empty((m_pad16, vocab_size), device=device, dtype=torch.float8_e4m3fn)
        s_f8 = torch.empty((m_pad16, 1), device=device, dtype=torch.float32)
        if m_pad16 != m:
            q_f8[m:].zero_()
            s_f8[m:].fill_(1.0)
        _ce_2spike_fp8_rowwise_kernel[(m,)](
            logits_c,
            bias_arg,
            y_c,
            losses_c,
            correct_c,
            inv_denom_arg,
            inv_denom_scalar,
            q_f8,
            s_f8,
            c_target,
            argmax_idx,
            c_argmax,
            logits_c.stride(0),
            vocab_size,
            l_scale,
            s_cap,
            inv_cap,
            HAS_BIAS=has_bias,
            HAS_LOGIT_SCALE=has_scale,
            HAS_SOFTCAP=has_cap,
            HAS_INV_DENOM_PTR=has_inv_denom_ptr,
            USE_FAST_PTX=use_fast_ptx,
            RETURN_ACC=return_acc,
            BLOCK_V=(2048 if m >= 1536 else block_v),
            num_warps=(4 if m >= 1536 else 8),
        )
        fast_acc = hopper_fp8_fast_accum(vocab_size)
        direct_dx = (
            dx_out is not None
            and dx_out.is_contiguous()
            and dx_out.dtype == torch.bfloat16
            and dx_out.data_ptr() % 16 == 0
        )
        if m_pad16 == m and direct_dx:
            assert dx_out is not None
            torch._scaled_mm(
                q_f8,
                plan.fp8_bwd.data_nn.t(),
                scale_a=s_f8,
                scale_b=plan.fp8_bwd.sf_nn,
                out_dtype=torch.bfloat16,
                use_fast_accum=fast_acc,
                out=dx_out,
            )
            del q_f8, s_f8
            dx_c = dx_out
        elif m_pad16 != m and direct_dx and m >= 2048:
            assert dx_out is not None
            m_main = (m // 16) * 16
            torch._scaled_mm(
                q_f8[:m_main],
                plan.fp8_bwd.data_nn.t(),
                scale_a=s_f8[:m_main],
                scale_b=plan.fp8_bwd.sf_nn,
                out_dtype=torch.bfloat16,
                use_fast_accum=fast_acc,
                out=dx_out[:m_main],
            )
            dx_tail = torch._scaled_mm(
                q_f8[m_main:],
                plan.fp8_bwd.data_nn.t(),
                scale_a=s_f8[m_main:],
                scale_b=plan.fp8_bwd.sf_nn,
                out_dtype=torch.bfloat16,
                use_fast_accum=fast_acc,
            )
            dx_out[m_main:].copy_(dx_tail[: m - m_main])
            del q_f8, s_f8, dx_tail
            dx_c = dx_out
        else:
            dx_res = torch._scaled_mm(
                q_f8,
                plan.fp8_bwd.data_nn.t(),
                scale_a=s_f8,
                scale_b=plan.fp8_bwd.sf_nn,
                out_dtype=torch.bfloat16,
                use_fast_accum=fast_acc,
            )[:m]
            del q_f8, s_f8
            if dx_out is not None:
                dx_out.copy_(dx_res)
                dx_c = dx_out
            else:
                dx_c = dx_res

    _add_2spike_rows_kernel[(m, triton.cdiv(hidden_dim, 1024))](
        dx_c,
        w_eff,
        y_c,
        c_target,
        argmax_idx,
        c_argmax,
        dx_c.stride(0),
        w_eff.stride(0),
        hidden_dim,
        BLOCK_H=1024,
        num_warps=4,
    )
    return losses_c, correct_c, dx_c

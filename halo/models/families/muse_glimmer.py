"""Whole-layer fused LoRA custom autograd, zero-copy horizontal frozen-base weight packing, and adaptive multi-tier
sub-layer rematerialization for ``MuseGlimmerTextModel`` behind ``HALO_MUSE_GLIMMER_FUSED_LAYER``."""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
import math
from dataclasses import dataclass

import torch
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_glimmer_modeling
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.autograd.function import once_differentiable
from torch.optim.optimizer import register_optimizer_step_post_hook
from transformers.modeling_outputs import BaseModelOutputWithPast

from halo.env import env_flag, env_str
from halo.kernels.fp32_matmul import bmm_fp32, mm_fp32
from halo.kernels.fused_glu import GluCombine, _glu_forward
from halo.kernels.fused_linear_ce import _chunk_rows
from halo.kernels.lora_epilogues import (
    _is_blackwell,
    b128_int8_packed_tile_bytes,
    fused_add_dropout_mm_,
    fused_b128_swiglu_packed_bwd_with_out,
    fused_drop_mm_fwd,
    fused_glu_fwd_and_quant_b128,
    fused_lora_b_add_,
    fused_lora_b_swiglu_fwd,
    fused_qkv_lora_b_add_,
    launch_pack_flat_slots,
    launch_pack_transpose_2d,
    launch_pack_w_aug_2d,
    stateless_dropout,
    stateless_dropout_,
)
from halo.kernels.masked_lora import (
    fused_masked_lora_a_fwd,
    fused_masked_lora_dx_add_,
    fused_rmsnorm_masked_lora_da,
    warm_masked_lora_kernels,
)
from halo.kernels.muse_glimmer import (
    centered_rmsnorm_bwd_dx,
    centered_rmsnorm_fwd,
    centered_rmsnorm_recompute,
    expand_swiglu_derivative_,
    fused_attn_sigmoid_gate_bwd,
    fused_attn_sigmoid_gate_fwd,
    fused_post_norm_res_fwd,
    fused_post_norm_res_pre_norm_fwd,
    fused_post_norm_res_pre_norm_recompute,
    fused_qkv_qk_norm_scale_rope_bwd,
    fused_qkv_qk_norm_scale_rope_fwd,
    fused_sandwich_bwd,
    fused_swiglu_packed_bwd_with_out,
    replay_dropped_swiglu_,
    warm_muse_glimmer_kernels,
)
from halo.kernels.uncentered_rmsnorm import frozen_uncentered_rmsnorm
from halo.models.activation_offload import (
    TileOffloadSession,
    activation_offload_enabled,
    get_offload_pool,
)
from halo.models.attention.packed_position_ids import is_position_restart_disabled
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel, is_flash_attn_implementation
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.host_embedding import maybe_offload_frozen_embedding
from halo.models.introspection.config_access import model_type_matches
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.models.vmm_compaction import has_preallocated_opt_slabs
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

# Rematerialization tiers ordered from least to most recomputation:
# 0: save all minimal activations (0% recompute);
# 1: keep attention + o_proj + down_proj, recompute only MLP gate+up;
# 2: full layer recompute except MLP down_proj (saves only x_in + y_down);
# 3: full layer recompute (saves only x_in).
TIER_FULL_SAVE = 0
TIER_ATTN_KEPT_DOWN_EXEMPT = 1
TIER_DOWN_EXEMPT_CKPT = 2
TIER_FULL_CKPT = 3

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_FORWARD_ATTR = "_halo_muse_glimmer_fused"
_COMPOSITE_FORWARD_ATTR = "_halo_muse_glimmer_vision_offload"
_PACKED_WEIGHTS_ATTR = "_halo_packed_base_weights"
_LORA_CACHE_ATTR = "_halo_lora_compute_cache"
_BINDING_CACHE_ATTR = "_halo_layer_binding_cache"
_VISION_OFFLOAD_ATTR = "_halo_vision_offloaded_device"
_VISION_HOOK_ATTR = "_halo_vision_restore_hook"
_STATE_DICT_HOOK_ATTR = "_halo_packed_state_dict_hook"
_MIN_HEADROOM_BYTES = 12 * 1024**3
_HEADROOM_FRACTION = 0.085
_COMPACT_MIN_HEADROOM_BYTES = 4 * 1024**3
_COMPACT_HEADROOM_FRACTION = 0.025
_LARGE_VRAM_BYTES = 150 * 1024**3
_MLP_TILE_TOKENS = 8192


class _ForwardTransientArena:
    """Single-slab Gen-0 transient arena reused across all decoder layers during forward and freed before CE.

    Eliminates 52x per-layer ephemeral Default-Pool cavities (``h1``, ``qkvg``, ``gated_attn``, ``x_mid``, ``h2``,
    ``swiglu_out``) inside PyTorch's ``expandable_segments`` allocator. No view of this slab is ever saved for backward.
    """

    def __init__(
        self,
        *,
        tokens: int,
        hidden: int,
        q_cols: int,
        qkvg_cols: int,
        inter: int,
        sw_rows: int,
        device: torch.device,
        dtype: torch.dtype,
        gu_aug_cols: int = 0,
        o_aug_cols: int = 0,
    ) -> None:
        o_elems = tokens * (q_cols + o_aug_cols)
        qkvg_end = tokens * (hidden + qkvg_cols)
        gated_after_qkvg = (q_cols + o_aug_cols) > hidden
        n_attn = (qkvg_end + o_elems) if gated_after_qkvg else max(qkvg_end, o_elems)
        h2_elems = tokens * (hidden + gu_aug_cols)
        n_mlp = tokens * hidden + h2_elems + sw_rows * inter
        total_elems = max(n_attn, n_mlp)
        self.slab = torch.empty((total_elems,), device=device, dtype=dtype)
        self.nbytes = int(self.slab.numel() * self.slab.element_size())
        self.h1 = self.slab[: tokens * hidden].view(tokens, hidden)
        self.qkvg = self.slab[tokens * hidden : qkvg_end].view(tokens, qkvg_cols)
        self.h1_drop = (
            self.slab[qkvg_end : qkvg_end + tokens * hidden].view(tokens, hidden)
            if qkvg_end + tokens * hidden <= total_elems
            else None
        )
        self.prefetched_h1: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor] | None = None
        self.h1_drop_disjoint_from_ydown = self.h1_drop is not None and qkvg_cols >= hidden
        self.o_aug_cols = o_aug_cols
        gated_start = qkvg_end if gated_after_qkvg else 0
        self.gated_aug = self.slab[gated_start : gated_start + o_elems].view(tokens, q_cols + o_aug_cols)
        self.gated_attn = self.gated_aug[:, :q_cols] if o_aug_cols > 0 else self.gated_aug
        self.o_drop_buf = (
            self.slab[tokens * hidden : tokens * hidden + tokens * q_cols].view(tokens, q_cols)
            if (not gated_after_qkvg and tokens * hidden + tokens * q_cols <= total_elems)
            else None
        )
        self.x_mid = self.slab[: tokens * hidden].view(tokens, hidden)
        self.gu_aug_cols = gu_aug_cols
        self.h2_aug = self.slab[tokens * hidden : tokens * hidden + h2_elems].view(tokens, hidden + gu_aug_cols)
        self.h2 = self.h2_aug[:, :hidden] if gu_aug_cols > 0 else self.h2_aug
        self.sw_rows = sw_rows
        sw_start = tokens * hidden + h2_elems
        sw_end = sw_start + sw_rows * inter
        self.sw_buf = self.slab[sw_start:sw_end].view(sw_rows, inter)
        y_down_tail_start = sw_end
        if y_down_tail_start + tokens * hidden <= total_elems:
            self.y_down = self.slab[y_down_tail_start : y_down_tail_start + tokens * hidden].view(tokens, hidden)
            self.y_down_disjoint = True
        else:
            self.y_down = self.slab[tokens * hidden : 2 * tokens * hidden].view(tokens, hidden)
            self.y_down_disjoint = False
        # Tail of sw_buf holds full-sequence h2_drop with zero extra bytes, disjoint from sw_buf[:mlp_tile] at 16k.
        self.h2_drop_full = (
            self.slab[sw_end - tokens * hidden : sw_end].view(tokens, hidden)
            if sw_rows * inter >= tokens * hidden
            else None
        )
        h2_drop_rows = min(tokens, max(0, (total_elems - sw_start) // hidden))
        self.h2_drop = (
            self.slab[sw_start : sw_start + h2_drop_rows * hidden].view(h2_drop_rows, hidden)
            if h2_drop_rows > 0
            else None
        )
        tiled_drop_cap = (y_down_tail_start - sw_start) // hidden if self.y_down_disjoint else h2_drop_rows
        tiled_drop_rows = min(h2_drop_rows, max(0, tiled_drop_cap))
        self.h2_drop_tiled = (
            self.h2_drop[:tiled_drop_rows] if (self.h2_drop is not None and tiled_drop_rows > 0) else None
        )

_flash_adapter_cache: dict[str, object] = {}
_zero_scalar_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_zero_3d_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_empty_zero_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_lora_pack_plan_cache: dict[tuple, tuple] = {}
_hopper_cublaslt_configured = False
_lora_optim_epoch = 0
_lora_optim_hook_registered = False
_force_w_aug_override: bool | None = None


def _bump_lora_optim_epoch(*_args, **_kwargs) -> None:
    global _lora_optim_epoch
    _lora_optim_epoch += 1


def _ensure_lora_optim_hook() -> None:
    global _lora_optim_hook_registered
    if _lora_optim_hook_registered:
        return
    register_optimizer_step_post_hook(_bump_lora_optim_epoch)
    _lora_optim_hook_registered = True


def _use_gu_w_aug(device: torch.device) -> bool:
    """Enable bordered ``W_aug = [W_base, B_block_diag]`` on ``gate_up`` for Hopper/Blackwell (sm >= 90)."""
    if _force_w_aug_override is not None:
        return _force_w_aug_override
    if device.type != "cuda" or not env_flag("HALO_MUSE_GLIMMER_GU_W_AUG", True):
        return False
    return torch.cuda.get_device_capability(device)[0] >= 9


def _use_o_w_aug(device: torch.device) -> bool:
    """Enable bordered ``W_aug = [W_o, s*B_o]`` contraction on ``o_proj`` for Hopper/Blackwell (sm >= 90)."""
    if _force_w_aug_override is not None:
        return _force_w_aug_override
    if device.type != "cuda" or not env_flag("HALO_MUSE_GLIMMER_O_W_AUG", True):
        return False
    return torch.cuda.get_device_capability(device)[0] >= 9


def _clone_shared_packed_state_dict(_module: nn.Module, destination: dict, prefix: str, _local_metadata: dict) -> dict:
    """Clone shared/strided packed frozen-base views on ``state_dict()`` so ``safetensors`` saves succeed."""
    seen: set[int] = set()
    for key, val in list(destination.items()):
        if not key.startswith(prefix) or not torch.is_tensor(val) or type(val.data) is not torch.Tensor:
            continue
        ptr = val.untyped_storage().data_ptr()
        if ptr in seen or not val.is_contiguous():
            destination[key] = val.contiguous().clone()
        else:
            seen.add(ptr)
    return destination


def _maybe_configure_hopper_cublaslt(device: torch.device) -> None:
    """Prefer cuBLASLt on Hopper/Blackwell (sm_90+) where interleaved A/B beats legacy cuBLAS on frozen MLP GEMMs."""
    global _hopper_cublaslt_configured
    if _hopper_cublaslt_configured or device.type != "cuda":
        return
    if not env_flag("HALO_MUSE_GLIMMER_CUBLASLT", True):
        _hopper_cublaslt_configured = True
        return
    try:
        if torch.cuda.get_device_capability(device)[0] >= 9:
            torch.backends.cuda.preferred_blas_library("cublaslt")
    except (AttributeError, RuntimeError):
        pass
    _hopper_cublaslt_configured = True


def _zero_1x1(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    z = _zero_scalar_cache.get(key)
    if z is None:
        z = torch.zeros((1, 1), device=device, dtype=dtype)
        _zero_scalar_cache[key] = z
    return z


def _zero_1x1x1(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    z = _zero_3d_cache.get(key)
    if z is None:
        z = torch.zeros((1, 1, 1), device=device, dtype=dtype)
        _zero_3d_cache[key] = z
    return z


def _empty_0(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    e = _empty_zero_cache.get(key)
    if e is None:
        e = torch.empty(0, device=device, dtype=dtype)
        _empty_zero_cache[key] = e
    return e


class _DirectFlashAttn3:
    """Direct ``flash_attn_3::_flash_attn_forward/_backward`` adapter bypassing nested ``torch.autograd.grad``."""

    def __init__(self, fwd_op, bwd_op) -> None:
        self._fwd_op = fwd_op
        self._bwd_op = bwd_op

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
        window_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, lse, *_ = self._fwd_op(
            q,
            k,
            v,
            softmax_scale=scaling,
            causal=True,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
        )
        return out, lse

    def backward(
        self,
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        scaling: float,
        window_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        self._bwd_op(
            dout.contiguous(),
            q,
            k,
            v,
            out,
            lse,
            dq=dq,
            dk=dk,
            dv=dv,
            softmax_scale=scaling,
            is_causal=True,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            deterministic=flash_attention_deterministic(),
        )
        return dq, dk, dv

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float, window_size: tuple[int, int]
    ) -> torch.Tensor:
        return self.forward(q, k, v, scaling, window_size)[0]


class _DirectFlashAttn4:
    """Direct ``flash_attn.cute.interface._flash_attn_fwd/_bwd`` adapter bypassing nested ``torch.autograd.grad``."""

    def __init__(self, fwd_op, bwd_op) -> None:
        self._fwd_op = fwd_op
        self._bwd_op = bwd_op
        self._fwd_params = set(inspect.signature(fwd_op).parameters)
        bwd_params = list(inspect.signature(bwd_op).parameters)
        self._bwd_params = set(bwd_params)
        self._bwd_dout_first = bool(bwd_params and bwd_params[0] in ("dout", "do"))

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
        window_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kwargs: dict[str, object] = {"softmax_scale": scaling, "causal": True}
        if "return_lse" in self._fwd_params:
            kwargs["return_lse"] = True
        if "window_size" in self._fwd_params:
            kwargs["window_size"] = window_size
        elif "window_size_left" in self._fwd_params:
            kwargs["window_size_left"] = window_size[0]
            kwargs["window_size_right"] = window_size[1]
        out, lse, *_ = self._fwd_op(q, k, v, **kwargs)
        return out, lse

    def backward(
        self,
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        scaling: float,
        window_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kwargs: dict[str, object] = {"softmax_scale": scaling, "causal": True}
        if "window_size" in self._bwd_params:
            kwargs["window_size"] = window_size
        elif "window_size_left" in self._bwd_params:
            kwargs["window_size_left"] = window_size[0]
            kwargs["window_size_right"] = window_size[1]
        if "deterministic" in self._bwd_params:
            kwargs["deterministic"] = flash_attention_deterministic()
        dout_c = dout.contiguous()
        res = (
            self._bwd_op(dout_c, q, k, v, out, lse, **kwargs)
            if self._bwd_dout_first
            else self._bwd_op(q, k, v, out, dout_c, lse, **kwargs)
        )
        return res[0], res[1], res[2]

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float, window_size: tuple[int, int]
    ) -> torch.Tensor:
        return self.forward(q, k, v, scaling, window_size)[0]


def uses_muse_glimmer_fused_layer() -> bool:
    """Read per call so tests and A/B benchmarks toggle without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_FUSED_LAYER", True)


def partial_resident_tiles_enabled() -> bool:
    """Route spare activation budget on capacity overflow to individual replayed Tier-1 MLP tiles."""
    return env_flag("HALO_MUSE_GLIMMER_PARTIAL_TILES", True)


def int8_partial_tiles_enabled() -> bool:
    """Compress overflow partial-resident MLP tiles with Block-128 symmetric INT8 (33/64 of BF16)."""
    return env_flag("HALO_MUSE_GLIMMER_INT8_PARTIAL_TILES", True)


def _swa_host_first_enabled() -> bool:
    """Use ``(0, 1)`` host + ``(2, 3)`` device/replay SWA tile layout under partial-tile caching."""
    return env_flag("HALO_MUSE_GLIMMER_SWA_HOST_FIRST", True)


def _inplace_gate_up_enabled() -> bool:
    """Overwrite exclusively-owned ``gate_up`` with ``d_gate_up`` in place during non-retained backward."""
    return env_flag("HALO_MUSE_GLIMMER_INPLACE_GU", True)


def _max_whole_tier0_override() -> int | None:
    raw = (env_str("HALO_MUSE_GLIMMER_MAX_TIER0", "") or "").strip().lower()
    if raw in ("", "auto"):
        return None
    val = int(raw)
    if val < 0:
        raise ValueError(f"HALO_MUSE_GLIMMER_MAX_TIER0 must be >= 0, got {raw!r}")
    return val


def _shared_lora_dropout_enabled() -> bool:
    """Share one stateless dropout mask across projections reading the same normalized input (Q/K/V and Gate/Up)."""
    return env_flag("HALO_MUSE_GLIMMER_SHARED_DROPOUT", True)


def _invert_post_mlp(weight: torch.Tensor, dtype: torch.dtype, *, default: bool = False) -> bool:
    if dtype not in _SUPPORTED_DTYPES or not env_flag("HALO_MUSE_GLIMMER_INVERT_POST_MLP", default):
        return False
    if weight.requires_grad or weight.is_meta or weight.is_inference() or weight.numel() == 0:
        return False
    key = (weight._version, weight.data_ptr(), weight.dtype, weight.device, weight.shape, weight.stride())
    cached = getattr(weight, "_halo_post_mlp_gain_check", None)
    if cached is None or cached[0] != key:
        if weight.is_cuda and torch.cuda.is_current_stream_capturing():
            return False
        gain = 1.0 + weight.detach().float()
        eligible = bool((torch.isfinite(gain) & (gain.abs() >= 0.05)).all().item())
        cached = (key, eligible)
        weight._halo_post_mlp_gain_check = cached
    return cached[1]


def _remat_tier_override() -> int | None:
    raw = (env_str("HALO_MUSE_GLIMMER_REMAT_TIER", "auto") or "auto").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw in ("0", "1", "2", "3"):
        return int(raw)
    raise ValueError(f"HALO_MUSE_GLIMMER_REMAT_TIER must be 'auto', '0', '1', '2' or '3', got {raw!r}")


@dataclass(frozen=True)
class _LoraSlot:
    a: nn.Parameter
    b: nn.Parameter
    scaling: float
    dropout_p: float = 0.0


@dataclass(frozen=True)
class _LoraComputeCache:
    key: tuple
    a_q: torch.Tensor
    b_q: torch.Tensor
    a_k: torch.Tensor
    b_k: torch.Tensor
    a_v: torch.Tensor
    b_v: torch.Tensor
    a_o: torch.Tensor
    b_o: torch.Tensor
    a_g: torch.Tensor
    b_g: torch.Tensor
    a_u: torch.Tensor
    b_u: torch.Tensor
    a_d: torch.Tensor
    b_d: torch.Tensor
    a_qkv_cat: torch.Tensor
    a_gu_cat: torch.Tensor
    dsts: tuple[torch.Tensor, ...]
    srcs: tuple[torch.Tensor, ...]
    cat_dsts: tuple[torch.Tensor, ...]
    cat_srcs: tuple[torch.Tensor, ...]
    cat_params: tuple[nn.Parameter, ...]
    cat_ver_box: list[tuple | None]
    w_gu_aug: torch.Tensor | None = None
    gu_aug_cols: int = 0
    w_o_aug: torch.Tensor | None = None
    o_aug_cols: int = 0
    b_kv_pair: torch.Tensor | None = None
    b_kv_t_pair: torch.Tensor | None = None
    g_scale: float = 1.0
    u_scale: float = 1.0
    o_scale: float = 1.0
    aug_scale_dsts: tuple[torch.Tensor, ...] = ()
    aug_scale_vals: tuple[float, ...] = ()
    b_gu_scaled_view: torch.Tensor | None = None


def _resolve_lora_cache(
    layer: nn.Module,
    slots: tuple[_LoraSlot, _LoraSlot, _LoraSlot, _LoraSlot, _LoraSlot, _LoraSlot, _LoraSlot],
    dtype: torch.dtype,
    *,
    w_gu_aug: torch.Tensor | None = None,
    w_o_aug: torch.Tensor | None = None,
    inter_dim: int = 0,
    q_dim: int = 0,
) -> _LoraComputeCache:
    """Return zero-copy views for same-dtype LoRA params (0 extra VRAM/copies on bf16 AdamWBF16), pre-allocated cast
    buffers only for mismatched-dtype master weights, and step-cached horizontal ``A``, ``K/V``, and ``W_aug`` slabs."""
    lq, lk, lv, lo, lg, lu, ld = slots
    params = (lq.a, lq.b, lk.a, lk.b, lv.a, lv.b, lo.a, lo.b, lg.a, lg.b, lu.a, lu.b, ld.a, ld.b)
    aug_ptr = w_gu_aug.data_ptr() if w_gu_aug is not None else 0
    o_aug_ptr = w_o_aug.data_ptr() if w_o_aug is not None else 0
    scales_key = (lg.scaling, lu.scaling, lo.scaling)
    key = (dtype, lq.a.device, aug_ptr, o_aug_ptr, scales_key, tuple((p.data_ptr(), p.shape, p.dtype) for p in params))
    cached = getattr(layer, _LORA_CACHE_ATTR, None)
    if cached is not None and cached.key == key:
        return cached

    device = lq.a.device
    dsts: list[torch.Tensor] = []
    srcs: list[torch.Tensor] = []

    def _view_or_cast(p: nn.Parameter) -> torch.Tensor:
        t = p.detach()
        if t.dtype == dtype:
            return t
        buf = torch.empty(t.shape, device=device, dtype=dtype)
        dsts.append(buf)
        srcs.append(t)
        return buf

    a_q = _view_or_cast(lq.a)
    b_q = _view_or_cast(lq.b)
    a_k = _view_or_cast(lk.a)
    b_k = _view_or_cast(lk.b)
    a_v = _view_or_cast(lv.a)
    b_v = _view_or_cast(lv.b)
    a_o = _view_or_cast(lo.a)
    b_o = _view_or_cast(lo.b)
    a_g = _view_or_cast(lg.a)
    b_g = _view_or_cast(lg.b)
    a_u = _view_or_cast(lu.a)
    b_u = _view_or_cast(lu.b)
    a_d = _view_or_cast(ld.a)
    b_d = _view_or_cast(ld.b)

    r_q, r_k, r_v = a_q.shape[0], a_k.shape[0], a_v.shape[0]
    r_g, r_u, r_o = a_g.shape[0], a_u.shape[0], a_o.shape[0]
    a_qkv_cat = torch.empty((r_q + r_k + r_v, a_q.shape[1]), device=device, dtype=dtype)
    a_gu_cat = torch.empty((r_g + r_u, a_g.shape[1]), device=device, dtype=dtype)
    cat_dsts_l: list[torch.Tensor] = [
        a_qkv_cat[:r_q],
        a_qkv_cat[r_q : r_q + r_k],
        a_qkv_cat[r_q + r_k :],
        a_gu_cat[:r_g],
        a_gu_cat[r_g:],
    ]
    cat_srcs_l: list[torch.Tensor] = [a_q, a_k, a_v, a_g, a_u]
    cat_params_l: list[nn.Parameter] = [lq.a, lk.a, lv.a, lg.a, lu.a]
    aug_scale_dsts: list[torch.Tensor] = []
    aug_scale_vals: list[float] = []
    gu_aug_cols = 0
    o_aug_cols = 0
    b_kv_pair: torch.Tensor | None = None
    b_kv_t_pair: torch.Tensor | None = None

    if device.type == "cuda" and r_k == r_v and b_k.shape == b_v.shape:
        kv_dim = b_k.shape[0]
        b_kv_pair = torch.empty((2, kv_dim, r_k), device=device, dtype=dtype)
        b_kv_t_pair = torch.empty((2, r_k, kv_dim), device=device, dtype=dtype)
        cat_dsts_l.extend((b_kv_pair[0], b_kv_pair[1], b_kv_t_pair[0], b_kv_t_pair[1]))
        cat_srcs_l.extend((b_k, b_v, b_k.t(), b_v.t()))
        cat_params_l.extend((lk.b, lv.b))

    b_gu_scaled_view: torch.Tensor | None = None
    if w_gu_aug is not None:
        gu_aug_cols = r_g + r_u
        hidden = a_g.shape[1]
        g_slice = w_gu_aug[:inter_dim, hidden : hidden + r_g]
        u_slice = w_gu_aug[inter_dim:, hidden + r_g :]
        cat_dsts_l.extend((g_slice, u_slice))
        cat_srcs_l.extend((b_g, b_u))
        cat_params_l.extend((lg.b, lu.b))
        if lg.scaling != 1.0:
            aug_scale_dsts.append(g_slice)
            aug_scale_vals.append(lg.scaling)
        if lu.scaling != 1.0:
            aug_scale_dsts.append(u_slice)
            aug_scale_vals.append(lu.scaling)
        if r_g == r_u and w_gu_aug.is_contiguous():
            row_stride = w_gu_aug.stride(0)
            b_gu_scaled_view = w_gu_aug.as_strided(
                (2, inter_dim, r_g),
                (inter_dim * row_stride + r_g, row_stride, 1),
                storage_offset=w_gu_aug.storage_offset() + hidden,
            )

    if w_o_aug is not None:
        o_aug_cols = r_o
        o_slice = w_o_aug[:, q_dim : q_dim + r_o]
        cat_dsts_l.append(o_slice)
        cat_srcs_l.append(b_o)
        cat_params_l.append(lo.b)
        if lo.scaling != 1.0:
            aug_scale_dsts.append(o_slice)
            aug_scale_vals.append(lo.scaling)

    cache = _LoraComputeCache(
        key=key,
        a_q=a_q,
        b_q=b_q,
        a_k=a_k,
        b_k=b_k,
        a_v=a_v,
        b_v=b_v,
        a_o=a_o,
        b_o=b_o,
        a_g=a_g,
        b_g=b_g,
        a_u=a_u,
        b_u=b_u,
        a_d=a_d,
        b_d=b_d,
        a_qkv_cat=a_qkv_cat,
        a_gu_cat=a_gu_cat,
        dsts=tuple(dsts),
        srcs=tuple(srcs),
        cat_dsts=tuple(cat_dsts_l),
        cat_srcs=tuple(cat_srcs_l),
        cat_params=tuple(cat_params_l),
        cat_ver_box=[None],
        w_gu_aug=w_gu_aug,
        gu_aug_cols=gu_aug_cols,
        w_o_aug=w_o_aug,
        o_aug_cols=o_aug_cols,
        b_kv_pair=b_kv_pair,
        b_kv_t_pair=b_kv_t_pair,
        g_scale=lg.scaling,
        u_scale=lu.scaling,
        o_scale=lo.scaling,
        aug_scale_dsts=tuple(aug_scale_dsts),
        aug_scale_vals=tuple(aug_scale_vals),
        b_gu_scaled_view=b_gu_scaled_view,
    )
    setattr(layer, _LORA_CACHE_ATTR, cache)
    return cache


def _try_fused_pack_lora_caches(caches: list[_LoraComputeCache]) -> bool:
    """Pack uniform-shape CUDA LoRA caches (horizontal ``A``, ``K/V``, and scaled ``W_aug`` borders) in 2-5 Triton
    launches instead of hundreds of strided ``_foreach_copy_`` / ``_foreach_mul_`` calls."""
    if not caches:
        return True
    c0 = caches[0]
    dev = c0.a_q.device
    dt = c0.a_q.dtype
    if dev.type != "cuda" or dt not in (torch.bfloat16, torch.float16):
        return False
    r_dim = c0.a_q.shape[0]
    if r_dim < 16 or (r_dim & (r_dim - 1)) != 0:
        return False
    hidden = c0.a_q.shape[1]
    a_numel = r_dim * hidden
    plan_key = tuple(
        (
            c.key,
            c.a_qkv_cat.data_ptr(),
            c.a_gu_cat.data_ptr(),
            c.b_kv_pair.data_ptr() if c.b_kv_pair is not None else 0,
            c.b_kv_t_pair.data_ptr() if c.b_kv_t_pair is not None else 0,
        )
        for c in caches
    )
    plan = _lora_pack_plan_cache.get(plan_key)
    if plan is None:
        a_src_p: list[int] = []
        a_dst_p: list[int] = []
        gu_src_p: list[int] = []
        gu_dst_p: list[int] = []
        gu_sc: list[float] = []
        o_src_p: list[int] = []
        o_dst_p: list[int] = []
        o_sc: list[float] = []
        kv_src_p: list[int] = []
        kv_dst_p: list[int] = []
        kv_t_dst_p: list[int] = []
        gu_rows = 0
        gu_stride = 0
        o_rows = 0
        o_stride = 0
        kv_rows = 0
        for c in caches:
            if c.a_q.device != dev or c.a_q.dtype != dt:
                return False
            a_mats = (c.a_q, c.a_k, c.a_v, c.a_g, c.a_u)
            if any(t.shape != (r_dim, hidden) or not t.is_contiguous() for t in a_mats):
                return False
            a_dsts = (
                c.a_qkv_cat[:r_dim],
                c.a_qkv_cat[r_dim : 2 * r_dim],
                c.a_qkv_cat[2 * r_dim :],
                c.a_gu_cat[:r_dim],
                c.a_gu_cat[r_dim:],
            )
            a_src_p.extend(t.data_ptr() for t in a_mats)
            a_dst_p.extend(t.data_ptr() for t in a_dsts)
            if c.w_gu_aug is not None:
                inter = c.b_g.shape[0]
                if (
                    c.b_g.shape != (inter, r_dim)
                    or c.b_u.shape != (inter, r_dim)
                    or not c.b_g.is_contiguous()
                    or not c.b_u.is_contiguous()
                ):
                    return False
                if gu_rows == 0:
                    gu_rows = inter
                    gu_stride = c.w_gu_aug.stride(0)
                elif inter != gu_rows or c.w_gu_aug.stride(0) != gu_stride:
                    return False
                gu_src_p.extend((c.b_g.data_ptr(), c.b_u.data_ptr()))
                gu_dst_p.extend(
                    (
                        c.w_gu_aug[:inter, hidden : hidden + r_dim].data_ptr(),
                        c.w_gu_aug[inter:, hidden + r_dim :].data_ptr(),
                    )
                )
                gu_sc.extend((float(c.g_scale), float(c.u_scale)))
            if c.w_o_aug is not None:
                orows = c.b_o.shape[0]
                q_dim = c.w_o_aug.shape[1] - r_dim
                if c.b_o.shape != (orows, r_dim) or not c.b_o.is_contiguous():
                    return False
                if o_rows == 0:
                    o_rows = orows
                    o_stride = c.w_o_aug.stride(0)
                elif orows != o_rows or c.w_o_aug.stride(0) != o_stride:
                    return False
                o_src_p.append(c.b_o.data_ptr())
                o_dst_p.append(c.w_o_aug[:, q_dim : q_dim + r_dim].data_ptr())
                o_sc.append(float(c.o_scale))
            if c.b_kv_pair is not None and c.b_kv_t_pair is not None:
                krows = c.b_k.shape[0]
                if (
                    c.b_k.shape != (krows, r_dim)
                    or c.b_v.shape != (krows, r_dim)
                    or not c.b_k.is_contiguous()
                    or not c.b_v.is_contiguous()
                ):
                    return False
                if kv_rows == 0:
                    kv_rows = krows
                elif krows != kv_rows:
                    return False
                kv_src_p.extend((c.b_k.data_ptr(), c.b_v.data_ptr()))
                kv_dst_p.extend((c.b_kv_pair[0].data_ptr(), c.b_kv_pair[1].data_ptr()))
                kv_t_dst_p.extend((c.b_kv_t_pair[0].data_ptr(), c.b_kv_t_pair[1].data_ptr()))
        plan = (
            torch.tensor(a_src_p, device=dev, dtype=torch.int64),
            torch.tensor(a_dst_p, device=dev, dtype=torch.int64),
            torch.tensor(gu_src_p, device=dev, dtype=torch.int64) if gu_src_p else None,
            torch.tensor(gu_dst_p, device=dev, dtype=torch.int64) if gu_dst_p else None,
            torch.tensor(gu_sc, device=dev, dtype=torch.float32) if gu_sc else None,
            gu_rows,
            gu_stride,
            torch.tensor(o_src_p, device=dev, dtype=torch.int64) if o_src_p else None,
            torch.tensor(o_dst_p, device=dev, dtype=torch.int64) if o_dst_p else None,
            torch.tensor(o_sc, device=dev, dtype=torch.float32) if o_sc else None,
            o_rows,
            o_stride,
            torch.tensor(kv_src_p, device=dev, dtype=torch.int64) if kv_src_p else None,
            torch.tensor(kv_dst_p, device=dev, dtype=torch.int64) if kv_dst_p else None,
            torch.tensor(kv_t_dst_p, device=dev, dtype=torch.int64) if kv_t_dst_p else None,
            kv_rows,
        )
        if len(_lora_pack_plan_cache) >= 8:
            _lora_pack_plan_cache.clear()
        _lora_pack_plan_cache[plan_key] = plan

    (
        a_sp, a_dp,
        gu_sp, gu_dp, gu_sct, gu_r, gu_st,
        o_sp, o_dp, o_sct, o_r, o_st,
        kv_sp, kv_dp, kv_tdp, kv_r,
    ) = plan
    launch_pack_flat_slots(a_sp, a_dp, a_numel, dt)
    if gu_sp is not None:
        launch_pack_w_aug_2d(gu_sp, gu_dp, gu_sct, gu_r, r_dim, gu_st, dt)
    if o_sp is not None:
        launch_pack_w_aug_2d(o_sp, o_dp, o_sct, o_r, r_dim, o_st, dt)
    if kv_sp is not None:
        launch_pack_flat_slots(kv_sp, kv_dp, kv_r * r_dim, dt)
        launch_pack_transpose_2d(kv_sp, kv_tdp, kv_r, r_dim, dt)
    return True


def _sync_lora_caches(caches, *, force_cat: bool = False) -> None:
    """Refresh cast compute buffers, horizontal ``A`` slabs, ``K/V`` pairs, and ``W_aug`` once per optimizer step."""
    cache_list = list(caches)
    dsts: list[torch.Tensor] = []
    srcs: list[torch.Tensor] = []
    for c in cache_list:
        dsts.extend(c.dsts)
        srcs.extend(c.srcs)
    if dsts:
        with torch.no_grad():
            if dsts[0].is_cuda:
                torch._foreach_copy_(dsts, srcs)
            else:
                for d, s in zip(dsts, srcs, strict=True):
                    d.copy_(s)

    _ensure_lora_optim_hook()
    updated: list[tuple[_LoraComputeCache, tuple]] = []
    for c in cache_list:
        ver = (_lora_optim_epoch, tuple(p._version for p in c.cat_params))
        if force_cat or c.cat_ver_box[0] != ver:
            updated.append((c, ver))
    if not updated:
        return
    updated_caches = [c for c, _ in updated]
    with torch.no_grad():
        if not _try_fused_pack_lora_caches(updated_caches):
            cat_dsts: list[torch.Tensor] = []
            cat_srcs: list[torch.Tensor] = []
            scale_dsts: list[torch.Tensor] = []
            scale_vals: list[float] = []
            for c in updated_caches:
                cat_dsts.extend(c.cat_dsts)
                cat_srcs.extend(c.cat_srcs)
                scale_dsts.extend(c.aug_scale_dsts)
                scale_vals.extend(c.aug_scale_vals)
            if cat_dsts:
                if cat_dsts[0].is_cuda:
                    torch._foreach_copy_(cat_dsts, cat_srcs)
                    if scale_dsts:
                        if all(v == scale_vals[0] for v in scale_vals):
                            torch._foreach_mul_(scale_dsts, scale_vals[0])
                        else:
                            torch._foreach_mul_(scale_dsts, scale_vals)
                else:
                    for d, s in zip(cat_dsts, cat_srcs, strict=True):
                        d.copy_(s)
                    for d, v in zip(scale_dsts, scale_vals, strict=True):
                        d.mul_(v)
    for c, ver in updated:
        c.cat_ver_box[0] = ver


@dataclass(frozen=True)
class _LayerBinding:
    w_qkvg: torch.Tensor
    w_o: torch.Tensor
    w_gu: torch.Tensor
    w_down: torch.Tensor
    w_in: torch.Tensor
    w_post_attn: torch.Tensor
    w_pre_ff: torch.Tensor
    w_post_ff: torch.Tensor
    eps_in: float
    eps_post_attn: float
    eps_pre_ff: float
    eps_post_ff: float
    qk_eps: float
    qk_scale: float
    attn_scaling: float
    sliding_window: int | None
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    inter_dim: int
    lora_q: _LoraSlot
    lora_k: _LoraSlot
    lora_v: _LoraSlot
    lora_o: _LoraSlot
    lora_g: _LoraSlot
    lora_u: _LoraSlot
    lora_d: _LoraSlot
    drop_qkv: float
    drop_o: float
    drop_gu: float
    drop_d: float
    lora_cache: _LoraComputeCache


def _adapt_flash_func(func):
    params = set(inspect.signature(func).parameters)
    has_dropout = "dropout_p" in params
    has_window = "window_size" in params
    has_deterministic = "deterministic" in params

    def call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float, window_size: tuple[int, int]):
        kwargs = {"softmax_scale": scaling, "causal": True}
        if has_dropout:
            kwargs["dropout_p"] = 0.0
        if has_window:
            kwargs["window_size"] = window_size
        elif window_size != (-1, -1):
            raise ValueError(f"Flash kernel {func.__module__}.{func.__name__} does not accept window_size={window_size}")
        if has_deterministic:
            kwargs["deterministic"] = flash_attention_deterministic()
        out = func(q, k, v, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    return call


def _resolve_flash_callable(attn_impl: str | None):
    if not attn_impl or not is_flash_attn_implementation(attn_impl):
        return None
    cached = _flash_adapter_cache.get(attn_impl)
    if cached is not None:
        return cached
    if attn_impl == "flash_attention_4":
        try:
            fa4_ci = importlib.import_module("flash_attn.cute.interface")
            fwd_op = getattr(fa4_ci, "_flash_attn_fwd", None)
            bwd_op = getattr(fa4_ci, "_flash_attn_bwd", None)
            if fwd_op is not None and bwd_op is not None:
                fn = _DirectFlashAttn4(fwd_op, bwd_op)
                _flash_adapter_cache[attn_impl] = fn
                return fn
        except ImportError:
            pass
    if attn_impl == "flash_attention_3":
        try:
            fai = importlib.import_module("flash_attn_interface")

            fwd_op = getattr(fai, "_flash_attn_forward", None)
            bwd_op = getattr(fai, "_flash_attn_backward", None)
            if fwd_op is not None and bwd_op is not None:
                fn = _DirectFlashAttn3(fwd_op, bwd_op)
                _flash_adapter_cache[attn_impl] = fn
                return fn
        except ImportError:
            pass
    try:
        fn = _adapt_flash_func(flash_kernel(attn_impl, varlen=False))
    except ImportError:
        return None
    _flash_adapter_cache[attn_impl] = fn
    return fn


def _extract_lora_slot(module: nn.Module) -> tuple[nn.Linear, _LoraSlot] | None:
    if type(module) is not LoraLinear:
        return None
    if module.disable_adapters or module.merged:
        return None
    if len(module.active_adapters) != 1:
        return None
    adapter = module.active_adapters[0]
    if adapter not in module.lora_A or adapter in module.lora_variant:
        return None
    base = module.base_layer
    if type(base) is not nn.Linear or base.bias is not None:
        return None
    if type(base.weight) is not nn.Parameter or base.weight.requires_grad:
        return None
    drop = module.lora_dropout[adapter]
    if isinstance(drop, nn.Dropout):
        drop_p = float(drop.p)
    elif isinstance(drop, nn.Identity):
        drop_p = 0.0
    else:
        return None
    if not (0.0 <= drop_p < 1.0):
        return None
    lora_a, lora_b = module.lora_A[adapter], module.lora_B[adapter]
    if lora_a.bias is not None or lora_b.bias is not None:
        return None
    if type(lora_a.weight) is not nn.Parameter or type(lora_b.weight) is not nn.Parameter:
        return None
    if not (lora_a.weight.requires_grad and lora_b.weight.requires_grad):
        return None
    return base, _LoraSlot(lora_a.weight, lora_b.weight, float(module.scaling[adapter]), drop_p)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _pack_frozen_group(
    linears: tuple[nn.Linear, ...],
    *,
    augment_cols: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pack frozen ``nn.Linear`` base weights into one contiguous buffer (optionally with ``augment_cols`` trailing
    columns for forward ``W_aug = [W_base, B_block_diag]``) and rebind each parameter to its slice."""
    weights = [lin.weight for lin in linears]
    in_dim = weights[0].shape[1]
    total = sum(w.shape[0] for w in weights)
    if augment_cols > 0:
        w_aug = torch.zeros((total, in_dim + augment_cols), device=weights[0].device, dtype=weights[0].dtype)
        row = 0
        for lin in linears:
            rows = lin.weight.shape[0]
            w_aug[row : row + rows, :in_dim].copy_(lin.weight.detach())
            lin.weight.data = w_aug[row : row + rows, :in_dim]
            row += rows
        return w_aug[:, :in_dim], w_aug

    # Already packed into one shared contiguous storage?
    first_storage = weights[0].untyped_storage().data_ptr()
    if all(w.untyped_storage().data_ptr() == first_storage for w in weights):
        offset = weights[0].storage_offset()
        expected = offset
        contiguous_chain = True
        for w in weights:
            if w.storage_offset() != expected or not w.is_contiguous():
                contiguous_chain = False
                break
            expected += w.numel()
        if contiguous_chain:
            packed = torch.empty(0, device=weights[0].device, dtype=weights[0].dtype).set_(
                weights[0].untyped_storage(), offset, (total, in_dim)
            )
            return packed, None
    packed = torch.cat([w.detach() for w in weights], dim=0).contiguous()
    row = 0
    for lin in linears:
        rows = lin.weight.shape[0]
        lin.weight.data = packed[row : row + rows]
        row += rows
    return packed, None


def _bind_layer_or_reason(layer: nn.Module, x_dtype: torch.dtype) -> tuple[_LayerBinding | None, str | None]:
    cached = getattr(layer, _BINDING_CACHE_ATTR, None)
    if cached is not None:
        c_dtype, c_mods, c_projs, c_adapter, c_ptrs, c_binding = cached
        if (
            c_dtype is x_dtype
            and not any(
                m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
                for m in c_mods
            )
            and all(
                not p.merged
                and not p.disable_adapters
                and len(p.active_adapters) == 1
                and p.active_adapters[0] == c_adapter
                for p in c_projs
            )
            and c_binding.w_qkvg.untyped_storage().data_ptr() == c_ptrs[0]
            and c_binding.w_gu.untyped_storage().data_ptr() == c_ptrs[1]
            and c_binding.w_o is layer.self_attn.o_proj.base_layer.weight
            and c_binding.w_o.untyped_storage().data_ptr() == c_ptrs[4]
            and c_binding.w_down is layer.mlp.down_proj.base_layer.weight
            and c_binding.lora_q.a.data_ptr() == c_ptrs[2]
            and c_binding.lora_d.b.data_ptr() == c_ptrs[3]
            and (c_binding.lora_cache.w_gu_aug is not None) == _use_gu_w_aug(c_binding.w_gu.device)
            and (c_binding.lora_cache.w_o_aug is not None) == _use_o_w_aug(c_binding.w_o.device)
            and not c_binding.w_in.requires_grad
            and c_binding.w_post_ff is layer.post_feedforward_layernorm.weight
            and not c_binding.w_post_ff.requires_grad
            and c_binding.lora_q.a.requires_grad
        ):
            return c_binding, None

    if _has_hooks(layer):
        return None, "layer has hooks"
    attn, mlp = layer.self_attn, layer.mlp
    if _has_hooks(attn) or _has_hooks(mlp):
        return None, "attn or mlp has hooks"
    if getattr(attn, "attention_dropout", 0.0) != 0.0 or not getattr(attn, "is_causal", True):
        return None, "attention_dropout != 0 or non-causal"
    norms = (
        layer.input_layernorm,
        layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm,
        layer.post_feedforward_layernorm,
    )
    for norm in norms:
        if _has_hooks(norm) or type(norm.weight) is not nn.Parameter or norm.weight.requires_grad:
            return None, "norm hooked or trainable"
    attn_gate = attn.gate_proj
    if (
        type(attn_gate) is not nn.Linear
        or attn_gate.bias is not None
        or _has_hooks(attn_gate)
        or type(attn_gate.weight) is not nn.Parameter
        or attn_gate.weight.requires_grad
    ):
        return None, "attn.gate_proj ineligible"

    projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj)
    if any(_has_hooks(p) for p in projs):
        return None, "projection has hooks"
    extracted = [_extract_lora_slot(p) for p in projs]
    if any(item is None for item in extracted):
        return None, "projection not single-adapter frozen-base LoraLinear"
    (q_base, lq), (k_base, lk), (v_base, lv), (o_base, lo), (g_base, lg), (u_base, lu), (d_base, ld) = extracted
    if not (lq.dropout_p == lk.dropout_p == lv.dropout_p and lg.dropout_p == lu.dropout_p):
        return None, "mismatched lora_dropout across packed projections"
    bases = (q_base, k_base, v_base, attn_gate, o_base, g_base, u_base, d_base)
    if any(b.weight.dtype != x_dtype for b in bases):
        return None, f"base weight dtype mismatch vs {x_dtype}"

    use_gu_aug = _use_gu_w_aug(g_base.weight.device)
    gu_aug_cols = (lg.a.shape[0] + lu.a.shape[0]) if use_gu_aug else 0
    use_o_aug = _use_o_w_aug(o_base.weight.device)
    o_aug_cols = lo.a.shape[0] if use_o_aug else 0
    packed = getattr(layer, _PACKED_WEIGHTS_ATTR, None)
    if (
        packed is None
        or len(packed) != 5
        or packed[0].device != q_base.weight.device
        or packed[0].dtype != x_dtype
        or packed[0].untyped_storage().data_ptr() != q_base.weight.untyped_storage().data_ptr()
        or packed[1].untyped_storage().data_ptr() != g_base.weight.untyped_storage().data_ptr()
        or (packed[2] is not None) != use_gu_aug
        or packed[3].untyped_storage().data_ptr() != o_base.weight.untyped_storage().data_ptr()
        or (packed[4] is not None) != use_o_aug
    ):
        w_qkvg, _ = _pack_frozen_group((q_base, k_base, v_base, attn_gate))
        w_gu, w_gu_aug = _pack_frozen_group((g_base, u_base), augment_cols=gu_aug_cols)
        if use_o_aug:
            w_o_packed, w_o_aug = _pack_frozen_group((o_base,), augment_cols=o_aug_cols)
        else:
            w_o_packed, w_o_aug = o_base.weight, None
        packed = (w_qkvg, w_gu, w_gu_aug, w_o_packed, w_o_aug)
        setattr(layer, _PACKED_WEIGHTS_ATTR, packed)
        if (use_gu_aug or use_o_aug) and not getattr(layer, _STATE_DICT_HOOK_ATTR, False):
            layer._register_state_dict_hook(_clone_shared_packed_state_dict)
            setattr(layer, _STATE_DICT_HOOK_ATTR, True)
    else:
        w_qkvg, w_gu, w_gu_aug, _w_o_packed, w_o_aug = packed

    head_dim = attn.head_dim
    n_q_heads = q_base.out_features // head_dim
    n_kv_heads = k_base.out_features // head_dim
    binding = _LayerBinding(
        w_qkvg=w_qkvg,
        w_o=o_base.weight,
        w_gu=w_gu,
        w_down=d_base.weight,
        w_in=layer.input_layernorm.weight,
        w_post_attn=layer.post_attention_layernorm.weight,
        w_pre_ff=layer.pre_feedforward_layernorm.weight,
        w_post_ff=layer.post_feedforward_layernorm.weight,
        eps_in=float(layer.input_layernorm.eps),
        eps_post_attn=float(layer.post_attention_layernorm.eps),
        eps_pre_ff=float(layer.pre_feedforward_layernorm.eps),
        eps_post_ff=float(layer.post_feedforward_layernorm.eps),
        qk_eps=float(attn.qk_norm.eps),
        qk_scale=float(attn.qk_scale_factor),
        attn_scaling=float(attn.scaling),
        sliding_window=attn.sliding_window,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        inter_dim=g_base.out_features,
        lora_q=lq,
        lora_k=lk,
        lora_v=lv,
        lora_o=lo,
        lora_g=lg,
        lora_u=lu,
        lora_d=ld,
        drop_qkv=lq.dropout_p,
        drop_o=lo.dropout_p,
        drop_gu=lg.dropout_p,
        drop_d=ld.dropout_p,
        lora_cache=_resolve_lora_cache(
            layer,
            (lq, lk, lv, lo, lg, lu, ld),
            x_dtype,
            w_gu_aug=w_gu_aug,
            w_o_aug=w_o_aug,
            inter_dim=g_base.out_features,
            q_dim=q_base.out_features,
        ),
    )
    watched_mods = (layer, attn, mlp, *norms, attn_gate, *projs)
    adapter_name = attn.q_proj.active_adapters[0]
    ptrs = (
        w_qkvg.untyped_storage().data_ptr(),
        w_gu.untyped_storage().data_ptr(),
        lq.a.data_ptr(),
        ld.b.data_ptr(),
        o_base.weight.untyped_storage().data_ptr(),
    )
    setattr(layer, _BINDING_CACHE_ATTR, (x_dtype, watched_mods, projs, adapter_name, ptrs, binding))
    return binding, None


def _bind_layer(layer: nn.Module, x_dtype: torch.dtype) -> _LayerBinding | None:
    binding, _ = _bind_layer_or_reason(layer, x_dtype)
    return binding


def _tier_cost_components(
    *,
    tokens: int,
    hidden_size: int,
    q_dim: int,
    kv_dim: int,
    inter_dim: int,
    n_q_heads: int,
    element_size: int,
    lora_rank: int,
    swa_fa_recompute: bool,
    save_tier1_lora_h: bool = True,
) -> tuple[int, int, int, int, int, int]:
    bytes_h = tokens * hidden_size * element_size
    bytes_q = tokens * q_dim * element_size
    bytes_kv = tokens * kv_dim * element_size
    bytes_i = tokens * inter_dim * element_size
    bytes_r = tokens * lora_rank * element_size
    b3 = bytes_h
    b2 = 2 * bytes_h
    n_kv_heads = kv_dim * n_q_heads // q_dim
    stats_bytes = 4 * tokens * (2 * n_q_heads + n_kv_heads + 4)
    base_attn = 3 * bytes_h + 3 * bytes_q + 2 * bytes_kv + stats_bytes
    b1 = base_attn + (7 if save_tier1_lora_h else 4) * bytes_r
    b0 = base_attn + 7 * bytes_r + 2 * bytes_i
    swa_attn_out_savings = (bytes_q + 4 * tokens * n_q_heads) if swa_fa_recompute else 0
    return bytes_h, b3, b2, b1, b0, swa_attn_out_savings


def used_tier_bytes(
    tiers: list[int],
    layer_types: tuple[str, ...] | list[str],
    *,
    tokens: int,
    hidden_size: int,
    q_dim: int,
    kv_dim: int,
    inter_dim: int,
    n_q_heads: int,
    element_size: int,
    lora_rank: int = 64,
    invertible_post_mlp: frozenset[int] = frozenset(),
    swa_fa_recompute: bool = False,
    save_tier1_lora_h: bool = True,
) -> int:
    """Return exact activation bytes charged by ``resolve_layer_tiers`` for ``tiers``."""
    bytes_h, b3, b2, b1, b0, swa_attn_out_savings = _tier_cost_components(
        tokens=tokens,
        hidden_size=hidden_size,
        q_dim=q_dim,
        kv_dim=kv_dim,
        inter_dim=inter_dim,
        n_q_heads=n_q_heads,
        element_size=element_size,
        lora_rank=lora_rank,
        swa_fa_recompute=swa_fa_recompute,
        save_tier1_lora_h=save_tier1_lora_h,
    )
    num_layers = len(tiers)
    base_costs = (b0, b1, b2, b3)
    used = 0
    for i, t in enumerate(tiers):
        used += base_costs[t]
        if t <= TIER_ATTN_KEPT_DOWN_EXEMPT:
            if i + 1 < num_layers and i in invertible_post_mlp:
                used -= bytes_h
            if layer_types[i] != "full_attention":
                used -= swa_attn_out_savings
    return used


def resolve_layer_tiers(
    num_layers: int,
    layer_types: tuple[str, ...] | list[str],
    *,
    tokens: int,
    hidden_size: int,
    q_dim: int,
    kv_dim: int,
    inter_dim: int,
    n_q_heads: int,
    element_size: int,
    available_bytes: int,
    lora_rank: int = 64,
    override: int | None = None,
    invertible_post_mlp: frozenset[int] = frozenset(),
    swa_fa_recompute: bool = False,
    prefer_local_tier0: bool = False,
    max_tier0: int | None = None,
    save_tier1_lora_h: bool = True,
) -> list[int]:
    """Select per-layer rematerialization tier (0..3) maximizing FLOPs saved per activation byte within
    ``available_bytes``, prioritizing full-attention (NoPE) layers for attention retention."""
    if override is not None:
        return [override] * num_layers
    bytes_h, b3, b2, b1, b0, swa_attn_out_savings = _tier_cost_components(
        tokens=tokens,
        hidden_size=hidden_size,
        q_dim=q_dim,
        kv_dim=kv_dim,
        inter_dim=inter_dim,
        n_q_heads=n_q_heads,
        element_size=element_size,
        lora_rank=lora_rank,
        swa_fa_recompute=swa_fa_recompute,
        save_tier1_lora_h=save_tier1_lora_h,
    )

    tiers = [TIER_FULL_CKPT] * num_layers
    used = num_layers * b3
    if used >= available_bytes:
        return tiers

    # Step 1: upgrade all layers to Tier 2 (down_proj-exempt, highest FLOPs/byte).
    delta_32 = b2 - b3
    for i in range(num_layers):
        if used + delta_32 <= available_bytes:
            tiers[i] = TIER_DOWN_EXEMPT_CKPT
            used += delta_32

    # Step 2: upgrade to Tier 1 (attention-kept + down_proj-exempt), NoPE full-attention layers first!
    delta_21 = b1 - b2
    full_indices = [i for i in range(num_layers) if layer_types[i] == "full_attention"]
    local_indices = [i for i in range(num_layers) if layer_types[i] != "full_attention"]
    for i in (*full_indices, *local_indices):
        # Every next fused layer saves its input. The final output has no guaranteed decoder owner.
        inv_save = bytes_h if i + 1 < num_layers and i in invertible_post_mlp else 0
        swa_save = swa_attn_out_savings if layer_types[i] != "full_attention" else 0
        cost = delta_21 - inv_save - swa_save
        if tiers[i] == TIER_DOWN_EXEMPT_CKPT and used + cost <= available_bytes:
            tiers[i] = TIER_ATTN_KEPT_DOWN_EXEMPT
            used += cost

    # Step 3: upgrade to Tier 0 (0% recomputation) while headroom remains.
    # Under paired 3-tile Full / 2-tile SWA offload, keep the terminal layer resident first (peak backward reuse)
    # and upgrade SWA layers before earlier Full layers (2 tile replays saved vs 1 per layer).
    delta_10 = b0 - b1
    if prefer_local_tier0 and num_layers > 0:
        last = num_layers - 1
        tier0_order = (
            last,
            *(i for i in local_indices if i != last),
            *(i for i in full_indices if i != last),
        )
    else:
        tier0_order = (*full_indices, *local_indices)
    n_t0 = 0
    for i in tier0_order:
        if max_tier0 is not None and n_t0 >= max_tier0:
            break
        if tiers[i] == TIER_ATTN_KEPT_DOWN_EXEMPT and used + delta_10 <= available_bytes:
            tiers[i] = TIER_FULL_SAVE
            used += delta_10
            n_t0 += 1

    return tiers


def resolve_partial_resident_tiles(
    tiers: list[int],
    *,
    tokens: int,
    tile_rows: int,
    tile_bytes: int,
    spare_bytes: int,
    offload_session: TileOffloadSession | None,
) -> list[tuple[int, ...]]:
    """Assign spare HBM tile slots directly to uncovered (replayed) MLP tiles on Tier-1 layers.

    Spreads slots round-robin deepest-layer-first and highest-tile-index-first so every HBM tile eliminates
    one full MLP tile replay without overlapping any PCIe-offloaded tile."""
    num_layers = len(tiers)
    assigned: list[list[int]] = [[] for _ in range(num_layers)]
    if spare_bytes < tile_bytes or tile_bytes <= 0 or tokens <= tile_rows:
        return [() for _ in range(num_layers)]
    n_tiles = math.ceil(tokens / tile_rows)
    slots = spare_bytes // tile_bytes
    tile_order = (*range(2, n_tiles), *range(min(2, n_tiles) - 1, -1, -1))
    uncovered: list[tuple[int, list[int]]] = []
    for li in range(num_layers - 1, -1, -1):
        if tiers[li] != TIER_ATTN_KEPT_DOWN_EXEMPT:
            continue
        has_off = offload_session is not None and offload_session.has_layer(li)
        tiles = [
            ti
            for ti in tile_order
            if (not has_off) or offload_session.replays_tile(ti, li)
        ]
        if tiles:
            uncovered.append((li, tiles))
    while slots > 0 and uncovered:
        next_round: list[tuple[int, list[int]]] = []
        for li, tiles in uncovered:
            if slots <= 0:
                break
            assigned[li].append(tiles.pop(0))
            slots -= 1
            if tiles:
                next_round.append((li, tiles))
        uncovered = next_round
    return [tuple(sorted(ts)) for ts in assigned]


def resolve_swa_fa_recompute_flags(
    tiers: list[int],
    layer_types: tuple[str, ...] | list[str],
    *,
    swa_fa_recompute: bool,
    swa_attn_out_bytes: int,
    spare_bytes: int,
) -> list[bool]:
    """Restore saved ``attn_out``/``attn_lse`` on sliding-window layers from spare headroom after tile planning,
    deepest layers first, keeping FlashAttention replay only on remaining SWA layers."""
    flags = [
        swa_fa_recompute and (t <= TIER_ATTN_KEPT_DOWN_EXEMPT) and (layer_types[i] != "full_attention")
        for i, t in enumerate(tiers)
    ]
    if not swa_fa_recompute or swa_attn_out_bytes <= 0 or spare_bytes < swa_attn_out_bytes:
        return flags
    rem = spare_bytes
    for i in range(len(tiers) - 1, -1, -1):
        if flags[i] and rem >= swa_attn_out_bytes:
            flags[i] = False
            rem -= swa_attn_out_bytes
    return flags


def resolve_x_mid_retention(
    tiers: list[int],
    *,
    tokens: int,
    hidden_size: int,
    q_dim: int,
    kv_dim: int,
    inter_dim: int,
    n_q_heads: int,
    element_size: int,
    available_bytes: int,
    lora_rank: int = 64,
    layer_types: tuple[str, ...] | list[str] | None = None,
    invertible_post_mlp: frozenset[int] = frozenset(),
    swa_fa_recompute: bool = False,
) -> list[bool]:
    """Pareto Step 4: retain ``x_mid`` on Tier-0 layers strictly from spare headroom left after all higher-value
    attention/MLP tier upgrades (never downgrading any layer's ``gate_up`` or attention tier)."""
    save_x_mid = [False] * len(tiers)
    if not any(t == TIER_FULL_SAVE for t in tiers):
        return save_x_mid
    bytes_h = tokens * hidden_size * element_size
    used = used_tier_bytes(
        tiers,
        layer_types if layer_types is not None else ("full_attention",) * len(tiers),
        tokens=tokens,
        hidden_size=hidden_size,
        q_dim=q_dim,
        kv_dim=kv_dim,
        inter_dim=inter_dim,
        n_q_heads=n_q_heads,
        element_size=element_size,
        lora_rank=lora_rank,
        invertible_post_mlp=invertible_post_mlp,
        swa_fa_recompute=swa_fa_recompute,
    )
    for i, t in enumerate(tiers):
        if t == TIER_FULL_SAVE and used + bytes_h <= available_bytes:
            save_x_mid[i] = True
            used += bytes_h
    return save_x_mid


def _layer_window_size(sliding_window: int | None, seq_len: int) -> tuple[int, int]:
    if sliding_window and seq_len > sliding_window:
        return (sliding_window - 1, sliding_window - 1)
    return (-1, -1)


def _sample_layer_dropout_seeds(
    num_layers: int, any_dropout: bool
) -> list[tuple[int, int, int, int, int, int, int]]:
    if not any_dropout:
        return [(0, 0, 0, 0, 0, 0, 0)] * num_layers
    if _shared_lora_dropout_enabled():
        raw = torch.randint(0, 0x7FFFFFFF, (num_layers, 4), dtype=torch.int64).tolist()
        return [(r[0], r[0], r[0], r[1], r[2], r[2], r[3]) for r in raw]
    raw = torch.randint(0, 0x7FFFFFFF, (num_layers, 7), dtype=torch.int64).tolist()
    return [(r[0], r[1], r[2], r[3], r[4], r[5], r[6]) for r in raw]


def _scaled_mm_grad(lhs: torch.Tensor, rhs: torch.Tensor, scaling: float, out_dtype: torch.dtype) -> torch.Tensor:
    cpu_bf16 = not lhs.is_cuda and lhs.dtype == torch.bfloat16
    if scaling == 1.0:
        g = torch.mm(lhs.float(), rhs.float()) if cpu_bf16 else torch.mm(lhs, rhs)
        return g if g.dtype == out_dtype else g.to(out_dtype)
    if lhs.is_cuda and lhs.dtype == out_dtype:
        return torch.addmm(_zero_1x1(lhs.device, out_dtype), lhs, rhs, beta=0.0, alpha=scaling)
    g = torch.mm(lhs.float(), rhs.float()) if cpu_bf16 else torch.mm(lhs, rhs)
    if g.dtype == torch.float32:
        g.mul_(scaling)
        return g if g.dtype == out_dtype else g.to(out_dtype)
    return (g.float() * scaling).to(out_dtype)


def _scaled_mm_into(lhs: torch.Tensor, rhs: torch.Tensor, scaling: float, out: torch.Tensor) -> torch.Tensor:
    """Compute ``scaling * (lhs @ rhs)`` directly into pre-allocated slice ``out`` without concatenation."""
    if scaling == 1.0:
        return torch.mm(lhs, rhs, out=out)
    if lhs.is_cuda and lhs.dtype == out.dtype:
        return torch.addmm(_zero_1x1(lhs.device, out.dtype), lhs, rhs, beta=0.0, alpha=scaling, out=out)
    g = torch.mm(lhs, rhs)
    if g.dtype == torch.float32:
        g.mul_(scaling)
        out.copy_(g)
    else:
        out.copy_(g.float() * scaling)
    return out


def _mm_to_dtype(lhs: torch.Tensor, rhs: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if lhs.dtype == out_dtype:
        return torch.mm(lhs, rhs)
    if out_dtype == torch.float32 and lhs.is_cuda:
        return mm_fp32(lhs, rhs)
    return torch.mm(lhs, rhs).to(out_dtype)


def _add_dropped_mm_(
    dst: torch.Tensor,
    dh: torch.Tensor,
    a_mat: torch.Tensor,
    drop_p: float,
    seed: int,
    *,
    base_row: int = 0,
    scratch: torch.Tensor | None = None,
) -> None:
    """In-place ``dst += stateless_dropout(dh @ a_mat, drop_p, seed)`` via zero-allocation fused Triton kernel."""
    fused_add_dropout_mm_(dst, dh, a_mat, drop_p, seed, base_row=base_row, scratch=scratch)


def _qkv_lora_forward(
    h1: torch.Tensor,
    binding: _LayerBinding,
    q_cols: int,
    k_cols: int,
    *,
    seeds_qkv: tuple[int, int, int] = (0, 0, 0),
    inplace_h1: bool = False,
    h1_dropped: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lc = binding.lora_cache
    qkvg = torch.mm(h1, binding.w_qkvg.t(), out=out)
    if binding.drop_qkv <= 0.0 or (seeds_qkv[0] == seeds_qkv[1] == seeds_qkv[2]):
        if h1_dropped is not None:
            h1_d = h1_dropped
        else:
            h1_d = (
                stateless_dropout_(h1, binding.drop_qkv, seeds_qkv[0])
                if inplace_h1
                else stateless_dropout(h1, binding.drop_qkv, seeds_qkv[0])
            )
        h_qkv = torch.mm(h1_d, lc.a_qkv_cat.t())
        r_q = lc.a_q.shape[0]
        r_k = lc.a_k.shape[0]
        h_q = h_qkv[:, :r_q]
        h_k = h_qkv[:, r_q : r_q + r_k]
        h_v = h_qkv[:, r_q + r_k :]
    else:
        h_q, h_k, h_v = fused_masked_lora_a_fwd(
            h1, (lc.a_q, lc.a_k, lc.a_v), drop_p=binding.drop_qkv, seeds=seeds_qkv
        )
    fused_qkv_lora_b_add_(
        qkvg,
        h_q,
        lc.b_q,
        binding.lora_q.scaling,
        h_k,
        lc.b_k,
        binding.lora_k.scaling,
        h_v,
        lc.b_v,
        binding.lora_v.scaling,
        q_cols,
        k_cols,
        b_kv_t=lc.b_kv_t_pair,
    )
    return qkvg, h_q, h_k, h_v


def _gu_lora_forward(
    h2: torch.Tensor,
    binding: _LayerBinding,
    inter: int,
    *,
    seeds_gu: tuple[int, int] = (0, 0),
    base_row: int = 0,
    out: torch.Tensor | None = None,
    inplace_h2: bool = False,
    h2_drop_buf: torch.Tensor | None = None,
    h2_dropped: torch.Tensor | None = None,
    need_h: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    lc = binding.lora_cache
    hidden = binding.w_gu.shape[1]
    if lc.w_gu_aug is not None and h2.shape[1] == hidden + lc.gu_aug_cols:
        r_g = lc.a_g.shape[0]
        h2_view = h2[:, :hidden]
        if binding.drop_gu <= 0.0 or (seeds_gu[0] == seeds_gu[1]):
            if h2_dropped is not None:
                if not h2_dropped.is_cuda and h2_dropped.dtype == torch.bfloat16:
                    h2[:, hidden:].copy_(torch.mm(h2_dropped.float(), lc.a_gu_cat.float().t()).to(h2.dtype))
                else:
                    torch.mm(h2_dropped, lc.a_gu_cat.t(), out=h2[:, hidden:])
            else:
                drop_slice = (
                    h2_drop_buf[: h2.shape[0]]
                    if (h2_drop_buf is not None and h2_drop_buf.shape[0] >= h2.shape[0])
                    else None
                )
                fused_drop_mm_fwd(
                    h2_view,
                    lc.a_gu_cat,
                    binding.drop_gu,
                    seeds_gu[0],
                    base_row=base_row,
                    inplace_x=False,
                    out=h2[:, hidden:],
                    drop_buf=drop_slice,
                )
            gate_up = torch.mm(h2, lc.w_gu_aug.t(), out=out)
            if need_h:
                h_gu_copy = h2[:, hidden:].clone()
                return gate_up, h_gu_copy[:, :r_g], h_gu_copy[:, r_g:]
            return gate_up, None, None
        h_g, h_u = fused_masked_lora_a_fwd(
            h2_view, (lc.a_g, lc.a_u), drop_p=binding.drop_gu, seeds=seeds_gu, base_row=base_row
        )
        h2[:, hidden : hidden + r_g].copy_(h_g)
        h2[:, hidden + r_g :].copy_(h_u)
        gate_up = torch.mm(h2, lc.w_gu_aug.t(), out=out)
        if need_h:
            return gate_up, h_g, h_u
        return gate_up, None, None

    gate_up = torch.mm(h2, binding.w_gu.t(), out=out)
    if binding.drop_gu <= 0.0 or (seeds_gu[0] == seeds_gu[1]):
        if h2_dropped is not None:
            h2_d = h2_dropped
        else:
            h2_d = (
                stateless_dropout_(h2, binding.drop_gu, seeds_gu[0], base_row=base_row)
                if inplace_h2
                else stateless_dropout(h2, binding.drop_gu, seeds_gu[0], base_row=base_row)
            )
        h_gu = torch.mm(h2_d, lc.a_gu_cat.t())
        r_g = lc.a_g.shape[0]
        h_g = h_gu[:, :r_g]
        h_u = h_gu[:, r_g:]
    else:
        h_g, h_u = fused_masked_lora_a_fwd(
            h2, (lc.a_g, lc.a_u), drop_p=binding.drop_gu, seeds=seeds_gu, base_row=base_row
        )
    gate_up[:, :inter].addmm_(h_g, lc.b_g.t(), alpha=binding.lora_g.scaling)
    gate_up[:, inter:].addmm_(h_u, lc.b_u.t(), alpha=binding.lora_u.scaling)
    return gate_up, h_g, h_u


def _gu_lora_and_swiglu_forward(
    h2: torch.Tensor,
    binding: _LayerBinding,
    inter: int,
    *,
    seeds_gu: tuple[int, int] = (0, 0),
    base_row: int = 0,
    out: torch.Tensor | None = None,
    sw_out: torch.Tensor | None = None,
    inplace_h2: bool = False,
    h2_drop_buf: torch.Tensor | None = None,
    h2_dropped: torch.Tensor | None = None,
    need_h: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Compute ``gate_up`` (including gate/up LoRA-B) and ``swiglu_out`` in one fused HBM pass."""
    lc = binding.lora_cache
    hidden = binding.w_gu.shape[1]
    if lc.w_gu_aug is not None and h2.shape[1] == hidden + lc.gu_aug_cols:
        gate_up, h_g, h_u = _gu_lora_forward(
            h2,
            binding,
            inter,
            seeds_gu=seeds_gu,
            base_row=base_row,
            out=out,
            h2_drop_buf=h2_drop_buf,
            h2_dropped=h2_dropped,
            need_h=need_h,
        )
        if gate_up.is_cuda:
            swiglu_out = _glu_forward(gate_up[:, :inter], gate_up[:, inter:], GluCombine.silu(), out=sw_out)
        else:
            swiglu_out = GluCombine.silu()._eager(gate_up[:, :inter], gate_up[:, inter:])
            if sw_out is not None:
                sw_out.copy_(swiglu_out)
                swiglu_out = sw_out
        return gate_up, swiglu_out, h_g, h_u

    gate_up = torch.mm(h2, binding.w_gu.t(), out=out)
    if binding.drop_gu <= 0.0 or (seeds_gu[0] == seeds_gu[1]):
        if h2_dropped is not None:
            h2_d = h2_dropped
        else:
            h2_d = (
                stateless_dropout_(h2, binding.drop_gu, seeds_gu[0], base_row=base_row)
                if inplace_h2
                else stateless_dropout(h2, binding.drop_gu, seeds_gu[0], base_row=base_row)
            )
        h_gu = torch.mm(h2_d, lc.a_gu_cat.t())
        r_g = lc.a_g.shape[0]
        h_g = h_gu[:, :r_g]
        h_u = h_gu[:, r_g:]
    else:
        h_g, h_u = fused_masked_lora_a_fwd(
            h2, (lc.a_g, lc.a_u), drop_p=binding.drop_gu, seeds=seeds_gu, base_row=base_row
        )
    swiglu_out = fused_lora_b_swiglu_fwd(
        gate_up, h_g, lc.b_g, binding.lora_g.scaling, h_u, lc.b_u, binding.lora_u.scaling, sw_out=sw_out
    )
    return gate_up, swiglu_out, h_g, h_u


def _mlp_tiled_forward(
    h2: torch.Tensor,
    binding: _LayerBinding,
    inter: int,
    tile: int,
    *,
    seeds_gu: tuple[int, int] = (0, 0),
    seed_d: int = 0,
    offload_session: TileOffloadSession | None = None,
    layer_idx: int = -1,
    inplace_h2: bool = False,
    sw_buf: torch.Tensor | None = None,
    inplace_ydown_into_h2: bool = False,
    y_down_out: torch.Tensor | None = None,
    h2_drop_buf: torch.Tensor | None = None,
    h2_dropped: torch.Tensor | None = None,
    resident_tiles: tuple[int, ...] = (),
    int8_resident_tiles: bool = False,
    save_lora_h: bool = False,
) -> tuple[
    torch.Tensor,
    tuple[torch.Tensor, ...],
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Compute ``y_down [T, H]`` in token tiles so transient ``[tile, 2*I]`` gate/up buffers stay bounded at 16k-65k.
    An offload session stages each tile in the shared GPU ring. Host-backed tiles transfer to pinned memory,
    selected ``resident_tiles`` stay directly in HBM, and backward reconstructs any remaining tiles."""
    tokens = h2.shape[0]
    hidden = binding.w_gu.shape[1]
    lc = binding.lora_cache
    r_g = lc.a_g.shape[0]
    r_u = lc.a_u.shape[0]
    r_d = lc.a_d.shape[0]
    if y_down_out is not None:
        y_down = y_down_out
    elif inplace_ydown_into_h2 and h2.shape[1] == hidden:
        y_down = h2
    else:
        y_down = torch.empty((tokens, hidden), device=h2.device, dtype=h2.dtype)
    offload = offload_session is not None and offload_session.has_layer(layer_idx)
    res_set = frozenset(resident_tiles)
    use_int8_res = int8_resident_tiles and bool(res_set) and (inter % 128 == 0)
    has_gu_aug_cols = lc.w_gu_aug is not None and h2.shape[1] == hidden + lc.gu_aug_cols
    h_gu_all = torch.empty((tokens, r_g + r_u), device=h2.device, dtype=h2.dtype) if save_lora_h else None
    h_d_all = torch.empty((tokens, r_d), device=h2.device, dtype=h2.dtype) if save_lora_h else None
    gu_scratch: torch.Tensor | None = None
    saved_res: dict[int, torch.Tensor] = {}
    tile_indices = offload_session.forward_tiles(layer_idx) if offload else range((tokens + tile - 1) // tile)
    for ti in tile_indices:
        t0 = ti * tile
        t1 = min(t0 + tile, tokens)
        rows = t1 - t0
        is_res = ti in res_set
        if is_res and use_int8_res:
            if offload:
                gu_dst = offload_session.acquire_fwd_slot(layer_idx, ti, rows)
            else:
                if gu_scratch is None:
                    gu_scratch = torch.empty((min(tile, tokens), 2 * inter), device=h2.device, dtype=h2.dtype)
                gu_dst = gu_scratch[:rows]
        elif is_res:
            gu_dst = torch.empty((rows, 2 * inter), device=h2.device, dtype=h2.dtype)
        elif offload:
            gu_dst = offload_session.acquire_fwd_slot(layer_idx, ti, rows)
        else:
            gu_dst = None
        sw_dst = sw_buf[:rows] if (sw_buf is not None and sw_buf.shape[0] >= rows) else None
        need_h_tile = save_lora_h and not has_gu_aug_cols
        h2_dropped_t = h2_dropped[t0:t1] if h2_dropped is not None else None
        if is_res and use_int8_res:
            gu_t, hg_t, hu_t = _gu_lora_forward(
                h2[t0:t1],
                binding,
                inter,
                seeds_gu=seeds_gu,
                base_row=t0,
                out=gu_dst,
                inplace_h2=inplace_h2,
                h2_drop_buf=h2_drop_buf,
                h2_dropped=h2_dropped_t,
                need_h=need_h_tile,
            )
            sw_t, packed_u8 = fused_glu_fwd_and_quant_b128(gu_t, sw_out=sw_dst)
            if h_gu_all is not None:
                if has_gu_aug_cols:
                    h_gu_all[t0:t1].copy_(h2[t0:t1, hidden:])
                else:
                    h_gu_all[t0:t1, :r_g].copy_(hg_t)
                    h_gu_all[t0:t1, r_g:].copy_(hu_t)
            del hg_t, hu_t, gu_t
            saved_res[ti] = packed_u8
        else:
            gu_t, sw_t, hg_t, hu_t = _gu_lora_and_swiglu_forward(
                h2[t0:t1],
                binding,
                inter,
                seeds_gu=seeds_gu,
                base_row=t0,
                out=gu_dst,
                sw_out=sw_dst,
                inplace_h2=inplace_h2,
                h2_drop_buf=h2_drop_buf,
                h2_dropped=h2_dropped_t,
                need_h=need_h_tile,
            )
            if h_gu_all is not None:
                if has_gu_aug_cols:
                    h_gu_all[t0:t1].copy_(h2[t0:t1, hidden:])
                else:
                    h_gu_all[t0:t1, :r_g].copy_(hg_t)
                    h_gu_all[t0:t1, r_g:].copy_(hu_t)
            del hg_t, hu_t
            if is_res:
                saved_res[ti] = gu_t
            elif offload:
                offload_session.commit_fwd_tile(layer_idx, ti, rows)
            else:
                del gu_t
        yd_t = y_down[t0:t1]
        torch.mm(sw_t, binding.w_down.t(), out=yd_t)
        hd_t = fused_drop_mm_fwd(sw_t, lc.a_d, binding.drop_d, seed_d, base_row=t0, inplace_x=True)
        if h_d_all is not None:
            h_d_all[t0:t1].copy_(hd_t)
        fused_lora_b_add_(yd_t, hd_t, lc.b_d, binding.lora_d.scaling)
        del sw_t, hd_t
    del gu_scratch
    res_tuple = tuple(saved_res[ti] for ti in resident_tiles if ti in saved_res)
    if h_gu_all is not None:
        return y_down, res_tuple, h_gu_all[:, :r_g], h_gu_all[:, r_g:], h_d_all
    return y_down, res_tuple, None, None, None


def _accum_db_gu_tile(
    d_gu_t: torch.Tensor,
    hg_t: torch.Tensor,
    hu_t: torch.Tensor,
    inter: int,
    r_g: int,
    dt: torch.dtype,
    d_b_gu: torch.Tensor | None,
    d_b_g: torch.Tensor,
    d_b_u: torch.Tensor,
) -> None:
    """Accumulate tiled ``(d_b_g, d_b_u)`` in fp32 via zero-copy batched ``bmm_fp32`` when contiguous."""
    if d_b_gu is not None and d_gu_t.stride(1) == 1 and hg_t.dtype == dt and hu_t.dtype == dt:
        rows = d_gu_t.shape[0]
        dy_t = d_gu_t.as_strided((2, inter, rows), (inter, 1, d_gu_t.stride(0)))
        if (
            hg_t.untyped_storage().data_ptr() == hu_t.untyped_storage().data_ptr()
            and hu_t.storage_offset() == hg_t.storage_offset() + r_g
            and hg_t.stride(0) == hu_t.stride(0)
            and hg_t.stride(0) >= 2 * r_g
            and hg_t.stride(1) == 1
            and hu_t.stride(1) == 1
        ):
            h_pair = hg_t.as_strided((2, rows, r_g), (r_g, hg_t.stride(0), 1))
        else:
            h_pair = torch.stack((hg_t, hu_t), dim=0)
        bmm_fp32(dy_t, h_pair, out=d_b_gu)
        return
    mm_fp32(d_gu_t[:, :inter].t(), hg_t, out=d_b_g)
    mm_fp32(d_gu_t[:, inter:].t(), hu_t, out=d_b_u)


def _mlp_tiled_backward(
    h2: torch.Tensor,
    d_y_down: torch.Tensor,
    binding: _LayerBinding,
    inter: int,
    tile: int,
    a_g_dtype: torch.dtype,
    b_g_dtype: torch.dtype,
    a_u_dtype: torch.dtype,
    b_u_dtype: torch.dtype,
    a_d_dtype: torch.dtype,
    b_d_dtype: torch.dtype,
    *,
    seeds_gu: tuple[int, int] = (0, 0),
    seed_d: int = 0,
    offload_session: TileOffloadSession | None = None,
    layer_idx: int = -1,
    resident_tiles: dict[int, torch.Tensor] | None = None,
    inplace_resident_gu: bool = False,
    saved_h_g: torch.Tensor | None = None,
    saved_h_u: torch.Tensor | None = None,
    saved_h_d: torch.Tensor | None = None,
):
    """Stream MLP backward + gate/up replay (or async-prefetched / resident HBM tiles) in token tiles, accumulating
    LoRA gradients in fp32 with exact tile-invariant Philox dropout masks via global ``base_row`` offsets."""
    tokens = h2.shape[0]
    lc = binding.lora_cache
    dt = h2.dtype
    shared_gu = (binding.drop_gu <= 0.0) or (seeds_gu[0] == seeds_gu[1])
    r_g = lc.a_g.shape[0]
    r_u = lc.a_u.shape[0]
    s_g = binding.lora_g.scaling
    s_u = binding.lora_u.scaling
    s_d = binding.lora_d.scaling
    s_gu = (s_g, s_u)
    has_saved_h_gu = saved_h_g is not None and saved_h_u is not None
    d_h2 = torch.empty_like(h2)
    d_a_d = torch.zeros_like(binding.lora_d.a, dtype=torch.float32)
    if saved_h_d is not None:
        d_b_d_out = _scaled_mm_grad(d_y_down.t(), saved_h_d, s_d, b_d_dtype)
        d_b_d = None
    else:
        d_b_d_out = None
        d_b_d = torch.zeros_like(binding.lora_d.b, dtype=torch.float32)
    if h2.is_cuda and r_g == r_u:
        d_b_gu = torch.zeros((2, inter, r_g), device=h2.device, dtype=torch.float32)
        d_b_g, d_b_u = d_b_gu[0], d_b_gu[1]
    else:
        d_b_gu = None
        d_b_g = torch.zeros_like(binding.lora_g.b, dtype=torch.float32)
        d_b_u = torch.zeros_like(binding.lora_u.b, dtype=torch.float32)
    if shared_gu:
        d_a_gu = torch.zeros((r_g + r_u, h2.shape[1]), device=h2.device, dtype=torch.float32)
        d_a_g = d_a_u = None
    else:
        d_a_gu = None
        d_a_g = torch.zeros_like(binding.lora_g.a, dtype=torch.float32)
        d_a_u = torch.zeros_like(binding.lora_u.a, dtype=torch.float32)
    offload = offload_session is not None and offload_session.has_layer(layer_idx)
    res_indices = frozenset(resident_tiles) if resident_tiles else frozenset()
    for ti, t0 in enumerate(range(0, tokens, tile)):
        t1 = min(t0 + tile, tokens)
        rows = t1 - t0
        h2_t = h2[t0:t1]
        dyd_t = d_y_down[t0:t1]
        res_t = resident_tiles.pop(ti, None) if resident_tiles else None
        is_resident = res_t is not None
        restore = (not is_resident) and offload and not offload_session.replays_tile(ti, layer_idx)
        has_saved_gu = is_resident or restore
        if is_resident:
            if offload:
                offload_session.prefetch_after_resident_tile(layer_idx, ti)
            gu_t = res_t
            del res_t
            hg_t = hu_t = None
        elif restore:
            offload_session.prefetch_bwd_tile(layer_idx, ti)
            hg_t = hu_t = None
        else:
            dest = offload_session.acquire_replay_slot(layer_idx, ti, rows) if offload else None
            gu_t, hg_t, hu_t = _gu_lora_forward(
                h2_t, binding, inter, seeds_gu=seeds_gu, base_row=t0, out=dest, inplace_h2=shared_gu
            )
        d_sw_t = torch.mm(dyd_t, binding.w_down)
        d_hd_t = _scaled_mm_grad(dyd_t, lc.b_d, s_d, dt)
        _add_dropped_mm_(d_sw_t, d_hd_t, lc.a_d, binding.drop_d, seed_d, base_row=t0)
        if restore:
            # The down-projection derivatives above can overlap the gate/up restore.
            gu_t = offload_session.acquire_bwd_tile(layer_idx, ti, rows)
        if gu_t.dtype == torch.uint8:
            d_gu_t = fused_b128_swiglu_packed_bwd_with_out(
                gu_t,
                d_sw_t,
                write_swiglu_inplace=True,
                drop_p=binding.drop_d,
                drop_seed=seed_d,
                base_row=t0,
            )
        else:
            d_gu_t = fused_swiglu_packed_bwd_with_out(
                gu_t,
                d_sw_t,
                write_swiglu_inplace=True,
                inplace_gate_up=(is_resident and inplace_resident_gu),
                drop_p=binding.drop_d,
                drop_seed=seed_d,
                base_row=t0,
            )
        sw_t = d_sw_t
        del d_sw_t
        if is_resident:
            del gu_t
        elif offload:
            offload_session.release_bwd_tile(layer_idx, ti, next_slot_free=(ti + 2) in res_indices)
        else:
            del gu_t
        if d_b_d is not None:
            hd_t = torch.mm(sw_t, lc.a_d.t())
            mm_fp32(dyd_t.t(), hd_t, out=d_b_d)
            del hd_t
        mm_fp32(d_hd_t.t(), sw_t, out=d_a_d)
        del d_hd_t, sw_t

        dh2_t = d_h2[t0:t1]
        torch.mm(d_gu_t, binding.w_gu, out=dh2_t)
        if shared_gu:
            if (
                d_gu_t.is_cuda
                and r_g == r_u
                and d_gu_t.stride(1) == 1
                and lc.b_g.dtype == dt
                and lc.b_u.dtype == dt
            ):
                dy_n = d_gu_t.as_strided((2, rows, inter), (inter, d_gu_t.stride(0), 1))
                dh_gu_t = torch.empty((rows, r_g + r_u), device=h2.device, dtype=dt)
                dh_view = dh_gu_t.as_strided((2, rows, r_g), (r_g, r_g + r_u, 1))
                if lc.b_gu_scaled_view is not None:
                    torch.bmm(dy_n, lc.b_gu_scaled_view, out=dh_view)
                elif s_g == s_u:
                    torch.baddbmm(
                        _zero_1x1x1(h2.device, dt),
                        dy_n,
                        torch.stack((lc.b_g, lc.b_u), dim=0),
                        beta=0.0,
                        alpha=s_g,
                        out=dh_view,
                    )
                else:
                    torch.bmm(dy_n, torch.stack((lc.b_g, lc.b_u), dim=0), out=dh_view)
                    if s_g != 1.0:
                        dh_gu_t[:, :r_g].mul_(s_g)
                    if s_u != 1.0:
                        dh_gu_t[:, r_g:].mul_(s_u)
                del dh_view
            else:
                dh_gu_t = torch.empty((rows, r_g + r_u), device=h2.device, dtype=dt)
                _scaled_mm_into(d_gu_t[:, :inter], lc.b_g, s_g, dh_gu_t[:, :r_g])
                _scaled_mm_into(d_gu_t[:, inter:], lc.b_u, s_u, dh_gu_t[:, r_g:])
            _add_dropped_mm_(dh2_t, dh_gu_t, lc.a_gu_cat, binding.drop_gu, seeds_gu[0], base_row=t0)
            if has_saved_gu:
                stateless_dropout_(h2_t, binding.drop_gu, seeds_gu[0], base_row=t0)
                if has_saved_h_gu:
                    hg_t, hu_t = saved_h_g[t0:t1], saved_h_u[t0:t1]
                else:
                    h_gu_t = torch.mm(h2_t, lc.a_gu_cat.t())
                    hg_t, hu_t = h_gu_t[:, :r_g], h_gu_t[:, r_g:]
            elif has_saved_h_gu:
                hg_t, hu_t = saved_h_g[t0:t1], saved_h_u[t0:t1]
            _accum_db_gu_tile(d_gu_t, hg_t, hu_t, inter, r_g, dt, d_b_gu, d_b_g, d_b_u)
            mm_fp32(dh_gu_t.t(), h2_t, out=d_a_gu)
            del d_gu_t, dh_gu_t, hg_t, hu_t
        else:
            d_hg_t = torch.mm(d_gu_t[:, :inter], lc.b_g)
            d_hu_t = torch.mm(d_gu_t[:, inter:], lc.b_u)
            fused_masked_lora_dx_add_(
                dh2_t, (d_hg_t, d_hu_t), (lc.a_g, lc.a_u), s_gu, drop_p=binding.drop_gu, seeds=seeds_gu, base_row=t0
            )
            if has_saved_h_gu:
                hg_t, hu_t = saved_h_g[t0:t1], saved_h_u[t0:t1]
            elif has_saved_gu:
                hg_t, hu_t = fused_masked_lora_a_fwd(
                    h2_t, (lc.a_g, lc.a_u), drop_p=binding.drop_gu, seeds=seeds_gu, base_row=t0
                )
            _accum_db_gu_tile(d_gu_t, hg_t, hu_t, inter, r_g, dt, d_b_gu, d_b_g, d_b_u)
            dag_t, dau_t = fused_rmsnorm_masked_lora_da(
                h2_t,
                (d_hg_t, d_hu_t),
                s_gu,
                drop_p=binding.drop_gu,
                seeds=seeds_gu,
                base_row=t0,
                out_dtypes=(torch.float32, torch.float32),
            )
            d_a_g.add_(dag_t)
            d_a_u.add_(dau_t)
            del d_gu_t, d_hg_t, d_hu_t, hg_t, hu_t, dag_t, dau_t

    if offload:
        offload_session.release_layer(layer_idx)

    if s_g != 1.0:
        d_b_g.mul_(s_g)
    if s_u != 1.0:
        d_b_u.mul_(s_u)
    if d_b_d_out is None:
        if s_d != 1.0:
            d_b_d.mul_(s_d)
        d_b_d_out = d_b_d.to(b_d_dtype)
    if shared_gu:
        d_a_g_out = d_a_gu[:r_g].to(a_g_dtype)
        d_a_u_out = d_a_gu[r_g:].to(a_u_dtype)
    else:
        d_a_g_out = d_a_g.to(a_g_dtype)
        d_a_u_out = d_a_u.to(a_u_dtype)
    return (
        d_h2,
        d_a_g_out,
        d_b_g.to(b_g_dtype),
        d_a_u_out,
        d_b_u.to(b_u_dtype),
        d_a_d.to(a_d_dtype),
        d_b_d_out,
    )


class _MuseGlimmerFusedLayerFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        a_k: torch.Tensor,
        b_k: torch.Tensor,
        a_v: torch.Tensor,
        b_v: torch.Tensor,
        a_o: torch.Tensor,
        b_o: torch.Tensor,
        a_g: torch.Tensor,
        b_g: torch.Tensor,
        a_u: torch.Tensor,
        b_u: torch.Tensor,
        a_d: torch.Tensor,
        b_d: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        binding: _LayerBinding,
        attn_fn,
        tier: int,
        mlp_tile: int,
        dropout_seeds: tuple[int, int, int, int, int, int, int],
        offload_session: TileOffloadSession | None = None,
        layer_idx: int = -1,
        save_x_mid: bool = False,
        allow_invert_post_ff: bool | None = None,
        fwd_arena: _ForwardTransientArena | None = None,
        drop_attn_out: bool = False,
        resident_tiles: tuple[int, ...] = (),
        int8_resident_tiles: bool = False,
        save_tier1_lora_h: bool = True,
        next_in_norm: tuple[torch.Tensor, float, int, float, bool] | None = None,
    ) -> torch.Tensor:
        batch, seq_len, hidden = x.shape
        tokens = batch * seq_len
        dt = x.dtype
        lc = binding.lora_cache
        seed_q, seed_k, seed_v, seed_o, seed_g, seed_u, seed_d = dropout_seeds
        seeds_qkv = (seed_q, seed_k, seed_v)
        seeds_gu = (seed_g, seed_u)
        x_2d = x.reshape(tokens, hidden).contiguous()
        q_cols = binding.n_q_heads * binding.head_dim
        k_cols = binding.n_kv_heads * binding.head_dim
        inter = binding.inter_dim
        window_size = _layer_window_size(binding.sliding_window, seq_len)
        empty = _empty_0(x.device, dt)

        prefetched = fwd_arena.prefetched_h1 if fwd_arena is not None else None
        if prefetched is not None:
            fwd_arena.prefetched_h1 = None
            h1, h1_drop_pre, rstd_in = prefetched
            use_h1_dual = h1_drop_pre is not None
        else:
            use_h1_dual = (
                fwd_arena is not None
                and fwd_arena.h1_drop is not None
                and binding.drop_qkv > 0.0
                and seed_q == seed_k == seed_v
            )
            h1_drop_pre = fwd_arena.h1_drop if use_h1_dual else None
            h1, rstd_in = centered_rmsnorm_fwd(
                x_2d,
                binding.w_in,
                binding.eps_in,
                out=(fwd_arena.h1 if fwd_arena is not None else None),
                drop_out=h1_drop_pre,
                drop_p=(binding.drop_qkv if use_h1_dual else 0.0),
                drop_seed=seed_q,
            )
        qkvg, h_q, h_k, h_v = _qkv_lora_forward(
            h1,
            binding,
            q_cols,
            k_cols,
            seeds_qkv=seeds_qkv,
            inplace_h1=not use_h1_dual,
            h1_dropped=h1_drop_pre,
            out=(fwd_arena.qkvg if fwd_arena is not None else None),
        )
        del h1, h1_drop_pre
        q_rot, k_rot, v_out, q_rstd, k_rstd = fused_qkv_qk_norm_scale_rope_fwd(
            qkvg,
            cos,
            sin,
            batch=batch,
            seq_len=seq_len,
            n_q_heads=binding.n_q_heads,
            n_kv_heads=binding.n_kv_heads,
            head_dim=binding.head_dim,
            qk_eps=binding.qk_eps,
            qk_scale=binding.qk_scale,
        )

        keep_attn = tier <= TIER_ATTN_KEPT_DOWN_EXEMPT
        direct_fa3 = isinstance(attn_fn, (_DirectFlashAttn3, _DirectFlashAttn4))
        drop_attn = drop_attn_out and keep_attn and direct_fa3 and (window_size != (-1, -1))
        extra_attn = ()
        if direct_fa3:
            attn_out, attn_lse = attn_fn.forward(q_rot, k_rot, v_out, binding.attn_scaling, window_size)
            attn_out_2d = attn_out.reshape(tokens, q_cols)
            if keep_attn:
                if drop_attn:
                    extra_attn = (q_rot, k_rot, v_out, empty, empty)
                    del attn_lse
                    attn_lse = None
                else:
                    extra_attn = (q_rot, k_rot, v_out, attn_out, attn_lse)
            else:
                del q_rot, k_rot, v_out, attn_lse
                attn_lse = None
        elif keep_attn:
            with torch.enable_grad():
                q_leaf = q_rot.detach().requires_grad_(True)
                k_leaf = k_rot.detach().requires_grad_(True)
                v_leaf = v_out.detach().requires_grad_(True)
                attn_out = attn_fn(q_leaf, k_leaf, v_leaf, binding.attn_scaling, window_size)
            extra_attn = (q_leaf, k_leaf, v_leaf, attn_out, None)
            attn_out_2d = attn_out.detach().reshape(tokens, q_cols)
            del q_rot, k_rot, v_out
        else:
            attn_out = attn_fn(q_rot, k_rot, v_out, binding.attn_scaling, window_size)
            attn_out_2d = attn_out.reshape(tokens, q_cols)
            del q_rot, k_rot, v_out

        is_blackwell = x_2d.is_cuda and _is_blackwell(x_2d.device)
        use_o_aug = lc.w_o_aug is not None and (tokens >= 2048 or not is_blackwell)
        if use_o_aug:
            if fwd_arena is not None and fwd_arena.o_aug_cols == lc.o_aug_cols:
                gated_aug = fwd_arena.gated_aug
            else:
                gated_aug = torch.empty((tokens, q_cols + lc.o_aug_cols), device=x_2d.device, dtype=dt)
            gated_dst = gated_aug[:, :q_cols]
        else:
            gated_aug = None
            gated_dst = fwd_arena.gated_attn if fwd_arena is not None else None

        gated_attn, gate_pre = fused_attn_sigmoid_gate_fwd(
            attn_out_2d,
            qkvg[:, q_cols + 2 * k_cols :],
            save_gate=keep_attn,
            gated_out=gated_dst,
        )
        del qkvg
        if not keep_attn or drop_attn:
            del attn_out, attn_out_2d

        if use_o_aug:
            o_drop_buf = fwd_arena.o_drop_buf if fwd_arena is not None else None
            fused_drop_mm_fwd(
                gated_attn,
                lc.a_o,
                binding.drop_o,
                seed_o,
                inplace_x=False,
                out=gated_aug[:, q_cols:],
                drop_buf=o_drop_buf,
            )
            y_o = torch.mm(gated_aug, lc.w_o_aug.t())
            h_o = gated_aug[:, q_cols:].clone()
            del gated_aug, gated_attn
        else:
            y_o = torch.mm(gated_attn, binding.w_o.t())
            h_o = fused_drop_mm_fwd(gated_attn, lc.a_o, binding.drop_o, seed_o, inplace_x=True)
            fused_lora_b_add_(y_o, h_o, lc.b_o, binding.lora_o.scaling)
            del gated_attn

        if allow_invert_post_ff is None:
            invert_post_ff = keep_attn and _invert_post_mlp(binding.w_post_ff, dt, default=False)
        else:
            invert_post_ff = keep_attn and allow_invert_post_ff and _invert_post_mlp(binding.w_post_ff, dt, default=True)
        keep_x_mid = tier == TIER_FULL_SAVE and save_x_mid

        use_gu_aug = lc.w_gu_aug is not None
        arena_gu_ok = fwd_arena is not None and fwd_arena.gu_aug_cols == lc.gu_aug_cols
        if use_gu_aug:
            if arena_gu_ok:
                h2_dst = fwd_arena.h2
                h2_in = fwd_arena.h2_aug
                h2_drop_buf = fwd_arena.h2_drop
                h2_drop_tiled = fwd_arena.h2_drop_tiled
            else:
                h2_in = torch.empty((tokens, hidden + lc.gu_aug_cols), device=x_2d.device, dtype=dt)
                h2_dst = h2_in[:, :hidden]
                h2_drop_buf = None
                h2_drop_tiled = None
        else:
            h2_dst = fwd_arena.h2 if fwd_arena is not None else None
            h2_in = None
            h2_drop_buf = None
            h2_drop_tiled = None

        use_h2_dual = (
            fwd_arena is not None
            and fwd_arena.h2_drop_full is not None
            and binding.drop_gu > 0.0
            and seed_g == seed_u
            and (not use_gu_aug or not is_blackwell)
            and (
                tier == TIER_FULL_SAVE
                or tokens <= mlp_tile
                or fwd_arena.sw_rows * inter >= mlp_tile * inter + tokens * hidden
            )
        )
        h2_dual_buf = fwd_arena.h2_drop_full if use_h2_dual else None
        x_mid, h2, rstd_post_attn, rstd_pre_ff = fused_post_norm_res_pre_norm_fwd(
            x_2d,
            y_o,
            binding.w_post_attn,
            binding.eps_post_attn,
            binding.w_pre_ff,
            binding.eps_pre_ff,
            write_x_mid=True,
            x_mid_out=(fwd_arena.x_mid if (fwd_arena is not None and not keep_x_mid) else None),
            h_next_out=h2_dst,
            h_next_drop_out=h2_dual_buf,
            drop_p=(binding.drop_gu if use_h2_dual else 0.0),
            drop_seed=seed_g,
        )
        if not use_gu_aug:
            h2_in = h2
        if not keep_attn:
            del y_o, h_o, h_q, h_k, h_v, q_rstd, k_rstd, rstd_in, rstd_post_attn, rstd_pre_ff

        res_saved: tuple[torch.Tensor, ...] = ()
        if tier == TIER_FULL_SAVE or tokens <= mlp_tile:
            need_h = tier <= TIER_ATTN_KEPT_DOWN_EXEMPT
            if fwd_arena is not None and tokens > fwd_arena.sw_rows:
                # Stream SwiGLU -> down_proj in tile strips through the arena so 32k Tier-0 never allocates 1.25 GiB.
                gate_up, h_g, h_u = _gu_lora_forward(
                    h2_in,
                    binding,
                    inter,
                    seeds_gu=seeds_gu,
                    inplace_h2=(not use_gu_aug and not use_h2_dual),
                    h2_drop_buf=h2_drop_buf,
                    h2_dropped=h2_dual_buf,
                    need_h=need_h,
                )
                y_down = (
                    (fwd_arena.y_down if arena_gu_ok else h2_in.reshape(-1)[: tokens * hidden].view(tokens, hidden))
                    if invert_post_ff
                    else torch.empty((tokens, hidden), device=x.device, dtype=dt)
                )
                h_d = torch.empty((tokens, lc.a_d.shape[0]), device=x.device, dtype=dt)
                tile_s = fwd_arena.sw_rows
                for t0 in range(0, tokens, tile_s):
                    t1 = min(t0 + tile_s, tokens)
                    rows_t = t1 - t0
                    sw_t = _glu_forward(
                        gate_up[t0:t1, :inter], gate_up[t0:t1, inter:], GluCombine.silu(), out=fwd_arena.sw_buf[:rows_t]
                    )
                    yd_t = y_down[t0:t1]
                    torch.mm(sw_t, binding.w_down.t(), out=yd_t)
                    hd_t = fused_drop_mm_fwd(sw_t, lc.a_d, binding.drop_d, seed_d, base_row=t0, inplace_x=True)
                    h_d[t0:t1].copy_(hd_t)
                    fused_lora_b_add_(yd_t, hd_t, lc.b_d, binding.lora_d.scaling)
                del h2, h2_in
            else:
                sw_dst = (
                    fwd_arena.sw_buf[:tokens] if (fwd_arena is not None and fwd_arena.sw_rows >= tokens) else None
                )
                gate_up, swiglu_out, h_g, h_u = _gu_lora_and_swiglu_forward(
                    h2_in,
                    binding,
                    inter,
                    seeds_gu=seeds_gu,
                    sw_out=sw_dst,
                    inplace_h2=(not use_gu_aug and not use_h2_dual),
                    h2_drop_buf=h2_drop_buf,
                    h2_dropped=h2_dual_buf,
                    need_h=need_h,
                )
                if invert_post_ff:
                    if fwd_arena is not None and (arena_gu_ok or not use_gu_aug):
                        y_down = fwd_arena.y_down
                    elif use_gu_aug:
                        y_down = h2_in.reshape(-1)[: tokens * hidden].view(tokens, hidden)
                    else:
                        y_down = h2
                else:
                    y_down = torch.empty((tokens, hidden), device=x.device, dtype=dt)
                del h2, h2_in
                torch.mm(swiglu_out, binding.w_down.t(), out=y_down)
                h_d = fused_drop_mm_fwd(swiglu_out, lc.a_d, binding.drop_d, seed_d, inplace_x=True)
                fused_lora_b_add_(y_down, h_d, lc.b_d, binding.lora_d.scaling)
                del swiglu_out
        else:
            offload_layer = offload_session is not None and offload_session.has_layer(layer_idx)
            is_monotonic_tiles = (not offload_layer) or (
                tuple(offload_session.forward_tiles(layer_idx))
                == tuple(range((tokens + mlp_tile - 1) // mlp_tile))
            )
            can_arena_ydown = (
                invert_post_ff
                and fwd_arena is not None
                and (arena_gu_ok or not use_gu_aug)
                and (fwd_arena.y_down_disjoint or not use_gu_aug or is_monotonic_tiles)
            )
            y_down, res_saved, h_g, h_u, h_d = _mlp_tiled_forward(
                h2_in,
                binding,
                inter,
                mlp_tile,
                seeds_gu=seeds_gu,
                seed_d=seed_d,
                offload_session=offload_session,
                layer_idx=layer_idx,
                inplace_h2=(not use_gu_aug and not use_h2_dual),
                sw_buf=(fwd_arena.sw_buf if fwd_arena is not None else None),
                inplace_ydown_into_h2=(invert_post_ff and not use_gu_aug),
                y_down_out=(fwd_arena.y_down if can_arena_ydown else None),
                h2_drop_buf=h2_drop_tiled,
                h2_dropped=h2_dual_buf,
                resident_tiles=(resident_tiles if tier == TIER_ATTN_KEPT_DOWN_EXEMPT else ()),
                int8_resident_tiles=int8_resident_tiles,
                save_lora_h=(tier == TIER_ATTN_KEPT_DOWN_EXEMPT and save_tier1_lora_h),
            )
            del h2, h2_in
            gate_up = None

        if fwd_arena is not None and next_in_norm is not None:
            next_w_in, next_eps_in, next_seed_q, next_drop_qkv, next_shared_qkv = next_in_norm
            next_use_h1_dual = (
                next_shared_qkv
                and next_drop_qkv > 0.0
                and fwd_arena.h1_drop_disjoint_from_ydown
                and not fwd_arena.y_down_disjoint
            )
            next_h1_drop = fwd_arena.h1_drop if next_use_h1_dual else None
            x_out, h1_next, rstd_post_ff, rstd_in_next = fused_post_norm_res_pre_norm_fwd(
                x_mid,
                y_down,
                binding.w_post_ff,
                binding.eps_post_ff,
                next_w_in,
                next_eps_in,
                write_x_mid=True,
                h_next_out=fwd_arena.h1,
                h_next_drop_out=next_h1_drop,
                drop_p=(next_drop_qkv if next_use_h1_dual else 0.0),
                drop_seed=next_seed_q,
            )
            fwd_arena.prefetched_h1 = (h1_next, next_h1_drop, rstd_in_next)
        else:
            x_out, rstd_post_ff = fused_post_norm_res_fwd(x_mid, y_down, binding.w_post_ff, binding.eps_post_ff)
        ctx.invert_post_ff = invert_post_ff
        ctx.drop_attn_out = drop_attn
        if not keep_x_mid:
            del x_mid
        down_state = x_out if ctx.invert_post_ff else y_down
        del y_down
        if ctx.invert_post_ff:
            # Autograd checks for in-place changes to the frozen gain before using it as a divisor.
            extra_attn += (binding.w_post_ff,)

        ctx.binding = binding
        ctx.attn_fn = attn_fn
        ctx.direct_fa3 = direct_fa3
        ctx.tier = tier
        ctx.keep_x_mid = keep_x_mid
        ctx.mlp_tile = mlp_tile
        ctx.dropout_seeds = dropout_seeds
        ctx.offload_session = offload_session
        ctx.layer_idx = layer_idx
        ctx.shape = (batch, seq_len, hidden)
        ctx.window_size = window_size
        ctx.has_rope = cos is not None and sin is not None
        ctx.resident_tile_indices = resident_tiles if res_saved else ()

        cos_s = cos if ctx.has_rope else empty
        sin_s = sin if ctx.has_rope else empty

        if tier == TIER_FULL_SAVE:
            x_mid_s = x_mid if keep_x_mid else empty
            ctx.save_for_backward(
                x_2d,
                a_q, b_q, a_k, b_k, a_v, b_v, a_o, b_o, a_g, b_g, a_u, b_u, a_d, b_d,
                cos_s, sin_s,
                y_o, gate_pre, down_state, gate_up, x_mid_s,
                rstd_in, rstd_post_attn, rstd_pre_ff, rstd_post_ff, q_rstd, k_rstd,
                h_q, h_k, h_v, h_o, h_g, h_u, h_d,
                *extra_attn,
            )
        elif tier == TIER_ATTN_KEPT_DOWN_EXEMPT:
            del gate_up
            ctx.save_for_backward(
                x_2d,
                a_q, b_q, a_k, b_k, a_v, b_v, a_o, b_o, a_g, b_g, a_u, b_u, a_d, b_d,
                cos_s, sin_s,
                y_o, gate_pre, down_state,
                rstd_in, rstd_post_attn, rstd_pre_ff, rstd_post_ff, q_rstd, k_rstd,
                h_q, h_k, h_v, h_o,
                h_g if h_g is not None else empty,
                h_u if h_u is not None else empty,
                h_d if h_d is not None else empty,
                *res_saved,
                *extra_attn,
            )
        elif tier == TIER_DOWN_EXEMPT_CKPT:
            del gate_up, h_g, h_u, h_d
            ctx.save_for_backward(
                x_2d,
                a_q, b_q, a_k, b_k, a_v, b_v, a_o, b_o, a_g, b_g, a_u, b_u, a_d, b_d,
                cos_s, sin_s,
                down_state, rstd_post_ff,
            )
        else:
            del gate_up, h_g, h_u, h_d, down_state, rstd_post_ff
            ctx.save_for_backward(
                x_2d,
                a_q, b_q, a_k, b_k, a_v, b_v, a_o, b_o, a_g, b_g, a_u, b_u, a_d, b_d,
                cos_s, sin_s,
            )

        return x_out.view(batch, seq_len, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        binding: _LayerBinding = ctx.binding
        lc = binding.lora_cache
        tier: int = ctx.tier
        mlp_tile: int = ctx.mlp_tile
        seed_q, seed_k, seed_v, seed_o, seed_g, seed_u, seed_d = ctx.dropout_seeds
        seeds_qkv = (seed_q, seed_k, seed_v)
        seeds_gu = (seed_g, seed_u)
        batch, seq_len, hidden = ctx.shape
        tokens = batch * seq_len
        q_cols = binding.n_q_heads * binding.head_dim
        k_cols = binding.n_kv_heads * binding.head_dim
        inter = binding.inter_dim
        saved = ctx.saved_tensors
        post_ff_weight = binding.w_post_ff
        if ctx.invert_post_ff:
            post_ff_weight = saved[-1]
            saved = saved[:-1]
        x_2d = saved[0]
        a_q, b_q, a_k, b_k, a_v, b_v, a_o, b_o, a_g, b_g, a_u, b_u, a_d, b_d = saved[1:15]
        cos_s, sin_s = saved[15], saved[16]
        cos = cos_s if ctx.has_rope else None
        sin = sin_s if ctx.has_rope else None
        dt = x_2d.dtype
        dx_out = grad_out.reshape(tokens, hidden).contiguous()
        use_tiled_mlp = tier >= TIER_ATTN_KEPT_DOWN_EXEMPT and tokens > mlp_tile
        direct_fa3: bool = ctx.direct_fa3
        attn_lse = None
        h2 = None
        resident_tile_map: dict[int, torch.Tensor] | None = None

        if tier == TIER_FULL_SAVE:
            (
                y_o, gate_pre, down_state, gate_up, x_mid_s,
                rstd_in, rstd_post_attn, rstd_pre_ff, rstd_post_ff, q_rstd, k_rstd,
                h_q, h_k, h_v, h_o, h_g, h_u, h_d,
                q_leaf, k_leaf, v_leaf, attn_out, attn_lse,
            ) = saved[17:]
            if ctx.keep_x_mid:
                x_mid = x_mid_s
            else:
                x_mid, _ = fused_post_norm_res_pre_norm_recompute(
                    x_2d, y_o, binding.w_post_attn, rstd_post_attn, binding.w_pre_ff, rstd_pre_ff, write_h_next=False
                )
        elif tier == TIER_ATTN_KEPT_DOWN_EXEMPT:
            n_res = len(ctx.resident_tile_indices)
            (
                y_o, gate_pre, down_state,
                rstd_in, rstd_post_attn, rstd_pre_ff, rstd_post_ff, q_rstd, k_rstd,
                h_q, h_k, h_v, h_o, h_g_s, h_u_s, h_d_s,
            ) = saved[17:33]
            h_g = h_g_s if h_g_s.numel() else None
            h_u = h_u_s if h_u_s.numel() else None
            h_d = h_d_s if h_d_s.numel() else None
            if n_res:
                resident_tile_map = dict(zip(ctx.resident_tile_indices, saved[33 : 33 + n_res], strict=True))
            q_leaf, k_leaf, v_leaf, attn_out, attn_lse = saved[33 + n_res :]
            x_mid, h2 = fused_post_norm_res_pre_norm_recompute(
                x_2d, y_o, binding.w_post_attn, rstd_post_attn, binding.w_pre_ff, rstd_pre_ff, write_h_next=True
            )
            if not use_tiled_mlp:
                gate_up, _, _ = _gu_lora_forward(h2, binding, inter, seeds_gu=seeds_gu, need_h=False)
        else:
            # Tier 2 (down_proj-exempt) or Tier 3 (full recompute)
            h1, rstd_in = centered_rmsnorm_fwd(x_2d, binding.w_in, binding.eps_in)
            qkvg, h_q, h_k, h_v = _qkv_lora_forward(
                h1, binding, q_cols, k_cols, seeds_qkv=seeds_qkv, inplace_h1=True
            )
            del h1
            q_rot, k_rot, v_out, q_rstd, k_rstd = fused_qkv_qk_norm_scale_rope_fwd(
                qkvg, cos, sin, batch=batch, seq_len=seq_len, n_q_heads=binding.n_q_heads,
                n_kv_heads=binding.n_kv_heads, head_dim=binding.head_dim, qk_eps=binding.qk_eps,
                qk_scale=binding.qk_scale,
            )
            if direct_fa3:
                q_leaf, k_leaf, v_leaf = q_rot, k_rot, v_out
                attn_out, attn_lse = ctx.attn_fn.forward(q_leaf, k_leaf, v_leaf, binding.attn_scaling, ctx.window_size)
                del q_rot, k_rot, v_out
            else:
                with torch.enable_grad():
                    q_leaf = q_rot.detach().requires_grad_(True)
                    k_leaf = k_rot.detach().requires_grad_(True)
                    v_leaf = v_out.detach().requires_grad_(True)
                    attn_out = ctx.attn_fn(q_leaf, k_leaf, v_leaf, binding.attn_scaling, ctx.window_size)
                del q_rot, k_rot, v_out
            gated_attn, gate_pre = fused_attn_sigmoid_gate_fwd(
                attn_out.detach().reshape(tokens, q_cols), qkvg[:, q_cols + 2 * k_cols :], save_gate=True
            )
            del qkvg
            y_o = torch.mm(gated_attn, binding.w_o.t())
            stateless_dropout_(gated_attn, binding.drop_o, seed_o)
            h_o = torch.mm(gated_attn, lc.a_o.t())
            fused_lora_b_add_(y_o, h_o, lc.b_o, binding.lora_o.scaling)
            del gated_attn
            x_mid, h2, rstd_post_attn, rstd_pre_ff = fused_post_norm_res_pre_norm_fwd(
                x_2d, y_o, binding.w_post_attn, binding.eps_post_attn, binding.w_pre_ff, binding.eps_pre_ff,
                write_x_mid=True,
            )
            if tier == TIER_DOWN_EXEMPT_CKPT:
                y_down, rstd_post_ff = saved[17], saved[18]
                if not use_tiled_mlp:
                    gate_up, h_g, h_u = _gu_lora_forward(h2, binding, inter, seeds_gu=seeds_gu)
                else:
                    h_g = h_u = None
                h_d = None
            elif use_tiled_mlp:
                y_down, _, h_g, h_u, h_d = _mlp_tiled_forward(
                    h2, binding, inter, mlp_tile, seeds_gu=seeds_gu, seed_d=seed_d, save_lora_h=True
                )
                _, rstd_post_ff = centered_rmsnorm_fwd(y_down, binding.w_post_ff, binding.eps_post_ff)
            else:
                gate_up, swiglu_re, h_g, h_u = _gu_lora_and_swiglu_forward(h2, binding, inter, seeds_gu=seeds_gu)
                y_down = torch.mm(swiglu_re, binding.w_down.t())
                h_d = fused_drop_mm_fwd(swiglu_re, lc.a_d, binding.drop_d, seed_d, inplace_x=True)
                fused_lora_b_add_(y_down, h_d, lc.b_d, binding.lora_d.scaling)
                del swiglu_re
                _, rstd_post_ff = centered_rmsnorm_fwd(y_down, binding.w_post_ff, binding.eps_post_ff)

            down_state = y_down
            del y_down

        # Local tensor names now cover every remaining reader. Retained traversals keep the context's saves.
        del saved
        ctx.maybe_clear_saved_tensors()

        # --- 1 & 2. Post-FF RMSNorm + MLP backward ---
        d_y_down = centered_rmsnorm_bwd_dx(
            dx_out, down_state, post_ff_weight, rstd_post_ff, residual=x_mid if ctx.invert_post_ff else None
        )
        del down_state, rstd_post_ff, grad_out

        keep_graph = torch._C._autograd._get_current_graph_task_keep_graph()
        can_inplace_gu = _inplace_gate_up_enabled() and not keep_graph
        deferred_dh_gu: tuple[torch.Tensor, int] | None = None
        if use_tiled_mlp:
            d_h2, d_a_g, d_b_g, d_a_u, d_b_u, d_a_d, d_b_d = _mlp_tiled_backward(
                h2, d_y_down, binding, inter, mlp_tile,
                a_g.dtype, b_g.dtype, a_u.dtype, b_u.dtype, a_d.dtype, b_d.dtype,
                seeds_gu=seeds_gu, seed_d=seed_d,
                offload_session=ctx.offload_session, layer_idx=ctx.layer_idx,
                resident_tiles=resident_tile_map,
                inplace_resident_gu=can_inplace_gu,
                saved_h_g=h_g, saved_h_u=h_u, saved_h_d=h_d,
            )
            del d_y_down, h2, resident_tile_map, h_g, h_u, h_d
        else:
            inplace_tier0_gu = tier == TIER_FULL_SAVE and can_inplace_gu
            pack_derivatives = (not inplace_tier0_gu) and tier == TIER_FULL_SAVE and tokens > mlp_tile and (
                not gate_up.is_cuda
                or tokens >= 32768
                or torch.cuda.get_device_properties(gate_up.device).total_memory < _LARGE_VRAM_BYTES
            )
            if pack_derivatives:
                d_gate_up = gate_up.new_empty((tokens, 2 * inter))
                d_swiglu = d_gate_up.view(-1)[: tokens * inter].view(tokens, inter)
                replay_dropped_swiglu_(gate_up, d_swiglu, binding.drop_d, seed_d, mlp_tile)
                d_h_d = _scaled_mm_grad(d_y_down, lc.b_d, binding.lora_d.scaling, dt)
                d_a_d = _mm_to_dtype(d_h_d.t(), d_swiglu, a_d.dtype)
                torch.mm(d_y_down, binding.w_down, out=d_swiglu)
                d_swiglu_scratch = d_gate_up.view(-1)[tokens * inter :].view(tokens, inter)
                _add_dropped_mm_(
                    d_swiglu, d_h_d, lc.a_d, binding.drop_d, seed_d, scratch=d_swiglu_scratch
                )
                expand_swiglu_derivative_(gate_up, d_gate_up, mlp_tile)
            else:
                d_swiglu = torch.mm(d_y_down, binding.w_down)
                d_h_d = _scaled_mm_grad(d_y_down, lc.b_d, binding.lora_d.scaling, dt)
                _add_dropped_mm_(d_swiglu, d_h_d, lc.a_d, binding.drop_d, seed_d)
                d_gate_up = fused_swiglu_packed_bwd_with_out(
                    gate_up,
                    d_swiglu,
                    write_swiglu_inplace=True,
                    inplace_gate_up=inplace_tier0_gu,
                    drop_p=binding.drop_d,
                    drop_seed=seed_d,
                )
                if h_d is None:
                    h_d = torch.mm(d_swiglu, lc.a_d.t())
                d_a_d = _mm_to_dtype(d_h_d.t(), d_swiglu, a_d.dtype)
            del gate_up
            d_b_d = _scaled_mm_grad(d_y_down.t(), h_d, binding.lora_d.scaling, b_d.dtype)
            del d_y_down, d_h_d, d_swiglu, h_d

            shared_gu = (binding.drop_gu <= 0.0) or (seed_g == seed_u)
            use_gu_adjoint = (
                shared_gu
                and lc.w_gu_aug is not None
                and (d_gate_up.is_cuda or _force_w_aug_override is True)
                and tokens <= 4096
            )
            if use_gu_adjoint:
                d_h2_aug = torch.mm(d_gate_up, lc.w_gu_aug)
                d_h2 = d_h2_aug[:, :hidden]
                dh_gu = d_h2_aug[:, hidden:]
                del d_h2_aug
            else:
                d_h2 = torch.mm(d_gate_up, binding.w_gu)
                dh_gu = None
            r_g = lc.a_g.shape[0]
            r_u = lc.a_u.shape[0]
            use_bmm_gu = (
                d_gate_up.is_cuda
                and r_g == r_u
                and d_gate_up.stride(1) == 1
                and b_g.dtype == dt
                and b_u.dtype == dt
            )
            if use_bmm_gu:
                dy_t = d_gate_up.as_strided((2, inter, tokens), (inter, 1, d_gate_up.stride(0)))
                if (
                    h_g.untyped_storage().data_ptr() == h_u.untyped_storage().data_ptr()
                    and h_u.storage_offset() == h_g.storage_offset() + r_g
                    and h_g.stride(0) == h_u.stride(0)
                    and h_g.stride(0) >= 2 * r_g
                    and h_g.stride(1) == 1
                    and h_u.stride(1) == 1
                ):
                    h_pair = h_g.as_strided((2, tokens, r_g), (r_g, h_g.stride(0), 1))
                else:
                    h_pair = torch.stack((h_g, h_u), dim=0)
                if binding.lora_g.scaling == binding.lora_u.scaling:
                    db_pair = torch.baddbmm(
                        _zero_1x1x1(d_gate_up.device, dt),
                        dy_t,
                        h_pair,
                        beta=0.0,
                        alpha=binding.lora_g.scaling,
                    )
                else:
                    db_pair = torch.bmm(dy_t, h_pair)
                    if binding.lora_g.scaling != 1.0:
                        db_pair[0].mul_(binding.lora_g.scaling)
                    if binding.lora_u.scaling != 1.0:
                        db_pair[1].mul_(binding.lora_u.scaling)
                d_b_g = db_pair[0]
                d_b_u = db_pair[1]
                del h_pair, db_pair
            else:
                d_b_g = _scaled_mm_grad(d_gate_up[:, :inter].t(), h_g, binding.lora_g.scaling, b_g.dtype)
                d_b_u = _scaled_mm_grad(d_gate_up[:, inter:].t(), h_u, binding.lora_u.scaling, b_u.dtype)
            if shared_gu:
                if dh_gu is None:
                    if use_bmm_gu:
                        dy_n = d_gate_up.as_strided((2, tokens, inter), (inter, d_gate_up.stride(0), 1))
                        dh_gu = torch.empty((tokens, r_g + r_u), device=x_2d.device, dtype=dt)
                        dh_view = dh_gu.as_strided((2, tokens, r_g), (r_g, r_g + r_u, 1))
                        if lc.b_gu_scaled_view is not None:
                            torch.bmm(dy_n, lc.b_gu_scaled_view, out=dh_view)
                        elif binding.lora_g.scaling == binding.lora_u.scaling:
                            torch.baddbmm(
                                _zero_1x1x1(x_2d.device, dt),
                                dy_n,
                                torch.stack((lc.b_g, lc.b_u), dim=0),
                                beta=0.0,
                                alpha=binding.lora_g.scaling,
                                out=dh_view,
                            )
                        else:
                            b_pair = torch.stack((lc.b_g, lc.b_u), dim=0)
                            torch.bmm(dy_n, b_pair, out=dh_view)
                            del b_pair
                            if binding.lora_g.scaling != 1.0:
                                dh_gu[:, :r_g].mul_(binding.lora_g.scaling)
                            if binding.lora_u.scaling != 1.0:
                                dh_gu[:, r_g:].mul_(binding.lora_u.scaling)
                        del dh_view
                    else:
                        dh_gu = torch.empty((tokens, r_g + r_u), device=x_2d.device, dtype=dt)
                        _scaled_mm_into(d_gate_up[:, :inter], lc.b_g, binding.lora_g.scaling, dh_gu[:, :r_g])
                        _scaled_mm_into(d_gate_up[:, inter:], lc.b_u, binding.lora_u.scaling, dh_gu[:, r_g:])
                del d_gate_up, h_g, h_u
                _add_dropped_mm_(d_h2, dh_gu, lc.a_gu_cat, binding.drop_gu, seed_g)
                if h2 is None and d_h2.is_cuda and not _is_blackwell(d_h2.device):
                    # Hopper: emit dropped h2 in-place over d_h2 inside fused_sandwich_bwd (-52 launches, 0 alloc).
                    deferred_dh_gu = (dh_gu, r_g)
                    del h2
                else:
                    if h2 is None:
                        h2_drop = centered_rmsnorm_recompute(
                            x_mid, binding.w_pre_ff, rstd_pre_ff, drop_p=binding.drop_gu, drop_seed=seed_g
                        )
                    else:
                        stateless_dropout_(h2, binding.drop_gu, seed_g)
                        h2_drop = h2
                    da_gu_dt = a_g.dtype if a_g.dtype == a_u.dtype else torch.float32
                    d_a_gu = _mm_to_dtype(dh_gu.t(), h2_drop, da_gu_dt)
                    d_a_g = d_a_gu[:r_g] if d_a_gu.dtype == a_g.dtype else d_a_gu[:r_g].to(a_g.dtype)
                    d_a_u = d_a_gu[r_g:] if d_a_gu.dtype == a_u.dtype else d_a_gu[r_g:].to(a_u.dtype)
                    del dh_gu, h2_drop, h2
            else:
                d_h_g = torch.mm(d_gate_up[:, :inter], lc.b_g)
                d_h_u = torch.mm(d_gate_up[:, inter:], lc.b_u)
                s_gu = (binding.lora_g.scaling, binding.lora_u.scaling)
                fused_masked_lora_dx_add_(
                    d_h2, (d_h_g, d_h_u), (lc.a_g, lc.a_u), s_gu, drop_p=binding.drop_gu, seeds=seeds_gu
                )
                if h2 is None:
                    d_a_g, d_a_u = fused_rmsnorm_masked_lora_da(
                        x_mid,
                        (d_h_g, d_h_u),
                        s_gu,
                        norm_weight=binding.w_pre_ff,
                        rstd=rstd_pre_ff,
                        norm_offset=1.0,
                        drop_p=binding.drop_gu,
                        seeds=seeds_gu,
                        out_dtypes=(a_g.dtype, a_u.dtype),
                    )
                else:
                    d_a_g, d_a_u = fused_rmsnorm_masked_lora_da(
                        h2,
                        (d_h_g, d_h_u),
                        s_gu,
                        drop_p=binding.drop_gu,
                        seeds=seeds_gu,
                        out_dtypes=(a_g.dtype, a_u.dtype),
                    )
                del d_gate_up, d_h_g, d_h_u, h2, h_g, h_u

        # --- 3. Sandwich norm backward (pre_ff_norm + res + post_attn_norm) ---
        if deferred_dh_gu is not None:
            dh_gu_def, r_g_def = deferred_dh_gu
            d_x_mid, d_y_o = fused_sandwich_bwd(
                d_h2,
                dx_out,
                x_mid,
                y_o,
                binding.w_pre_ff,
                rstd_pre_ff,
                binding.w_post_attn,
                rstd_post_attn,
                h_pre_drop_out=d_h2,
                drop_p=binding.drop_gu,
                drop_seed=seed_g,
            )
            da_gu_dt = a_g.dtype if a_g.dtype == a_u.dtype else torch.float32
            d_a_gu = _mm_to_dtype(dh_gu_def.t(), d_h2, da_gu_dt)
            d_a_g = d_a_gu[:r_g_def] if d_a_gu.dtype == a_g.dtype else d_a_gu[:r_g_def].to(a_g.dtype)
            d_a_u = d_a_gu[r_g_def:] if d_a_gu.dtype == a_u.dtype else d_a_gu[r_g_def:].to(a_u.dtype)
            del dh_gu_def, deferred_dh_gu
        else:
            d_x_mid, d_y_o = fused_sandwich_bwd(
                d_h2, dx_out, x_mid, y_o, binding.w_pre_ff, rstd_pre_ff, binding.w_post_attn, rstd_post_attn
            )
        del d_h2, x_mid, y_o, rstd_pre_ff, rstd_post_attn

        # --- 4. o_proj + sigmoid-gate backward ---
        if ctx.drop_attn_out:
            attn_out, attn_lse = ctx.attn_fn.forward(
                q_leaf, k_leaf, v_leaf, binding.attn_scaling, ctx.window_size
            )
        use_o_adjoint = (
            lc.w_o_aug is not None
            and (d_y_o.is_cuda or _force_w_aug_override is True)
            and (tokens <= 4096 or not (d_y_o.is_cuda and _is_blackwell(d_y_o.device)))
        )
        if use_o_adjoint:
            d_gated_aug = torch.mm(d_y_o, lc.w_o_aug)
            d_gated = d_gated_aug[:, :q_cols]
            d_h_o = d_gated_aug[:, q_cols:]
            del d_gated_aug
        else:
            d_gated = torch.mm(d_y_o, binding.w_o)
            d_h_o = _scaled_mm_grad(d_y_o, lc.b_o, binding.lora_o.scaling, dt)
        _add_dropped_mm_(d_gated, d_h_o, lc.a_o, binding.drop_o, seed_o)

        d_qkvg = torch.empty((tokens, q_cols + 2 * k_cols + q_cols), device=x_2d.device, dtype=dt)
        d_attn_2d = fused_attn_sigmoid_gate_bwd(
            d_gated,
            attn_out.detach().reshape(tokens, q_cols),
            gate_pre,
            d_qkvg[:, q_cols + 2 * k_cols :],
            recompute_gated_inplace=True,
            drop_p=binding.drop_o,
            drop_seed=seed_o,
        )
        gated_recomp = d_gated
        del gate_pre, d_gated
        d_b_o = _scaled_mm_grad(d_y_o.t(), h_o, binding.lora_o.scaling, b_o.dtype)
        d_a_o = _mm_to_dtype(d_h_o.t(), gated_recomp, a_o.dtype)
        del d_y_o, d_h_o, gated_recomp, h_o

        # --- 5. FlashAttention backward + zero-save inverse-RoPE QK-norm backward ---
        d_attn_4d = d_attn_2d.view(batch, seq_len, binding.n_q_heads, binding.head_dim)
        if direct_fa3:
            dq_rot, dk_rot, dv_out = ctx.attn_fn.backward(
                d_attn_4d,
                q_leaf,
                k_leaf,
                v_leaf,
                attn_out,
                attn_lse,
                binding.attn_scaling,
                ctx.window_size,
            )
            del d_attn_2d, d_attn_4d, attn_out, attn_lse, v_leaf
        else:
            # Saved tensors give the retained attention graph the lifetime of its enclosing decoder graph.
            dq_rot, dk_rot, dv_out = torch.autograd.grad(
                attn_out, (q_leaf, k_leaf, v_leaf), d_attn_4d, retain_graph=tier <= TIER_ATTN_KEPT_DOWN_EXEMPT
            )
            del d_attn_2d, d_attn_4d, attn_out, v_leaf
        fused_qkv_qk_norm_scale_rope_bwd(
            dq_rot, dk_rot, dv_out, q_leaf.detach(), k_leaf.detach(), q_rstd, k_rstd, cos, sin, d_qkvg,
            qk_scale=binding.qk_scale,
        )
        del dq_rot, dk_rot, dv_out, q_leaf, k_leaf, q_rstd, k_rstd

        # --- 6. QKV + attn_gate horizontal backward + input_layernorm backward ---
        r_q = lc.a_q.shape[0]
        r_k = lc.a_k.shape[0]
        r_v = lc.a_v.shape[0]
        d_b_q = _scaled_mm_grad(d_qkvg[:, :q_cols].t(), h_q, binding.lora_q.scaling, b_q.dtype)
        use_bmm_kv_db = (
            d_qkvg.is_cuda
            and r_k == r_v
            and d_qkvg.stride(1) == 1
            and b_k.dtype == dt
            and b_v.dtype == dt
        )
        if use_bmm_kv_db:
            kv_off = d_qkvg.storage_offset() + q_cols
            kv_t = d_qkvg.as_strided((2, k_cols, tokens), (k_cols, 1, d_qkvg.stride(0)), storage_offset=kv_off)
            if (
                h_k.untyped_storage().data_ptr() == h_v.untyped_storage().data_ptr()
                and h_v.storage_offset() == h_k.storage_offset() + r_k
                and h_k.stride(0) == h_v.stride(0)
                and h_k.stride(0) >= 2 * r_k
                and h_k.stride(1) == 1
                and h_v.stride(1) == 1
            ):
                h_kv_b = h_k.as_strided((2, tokens, r_k), (r_k, h_k.stride(0), 1), storage_offset=h_k.storage_offset())
            else:
                h_kv_b = torch.stack((h_k, h_v), dim=0)
            if binding.lora_k.scaling == binding.lora_v.scaling:
                db_kv = torch.baddbmm(
                    _zero_1x1x1(d_qkvg.device, dt), kv_t, h_kv_b, beta=0.0, alpha=binding.lora_k.scaling
                )
            else:
                db_kv = torch.bmm(kv_t, h_kv_b)
                if binding.lora_k.scaling != 1.0:
                    db_kv[0].mul_(binding.lora_k.scaling)
                if binding.lora_v.scaling != 1.0:
                    db_kv[1].mul_(binding.lora_v.scaling)
            del h_kv_b
            d_b_k, d_b_v = db_kv[0], db_kv[1]
            del db_kv
        else:
            d_b_k = _scaled_mm_grad(d_qkvg[:, q_cols : q_cols + k_cols].t(), h_k, binding.lora_k.scaling, b_k.dtype)
            d_b_v = _scaled_mm_grad(
                d_qkvg[:, q_cols + k_cols : q_cols + 2 * k_cols].t(), h_v, binding.lora_v.scaling, b_v.dtype
            )
        del h_q, h_k, h_v

        shared_qkv = (binding.drop_qkv <= 0.0) or (seed_q == seed_k == seed_v)
        use_bmm_kv_dh = (
            d_qkvg.is_cuda
            and r_k == r_v
            and d_qkvg.stride(1) == 1
            and lc.b_k.dtype == dt
            and lc.b_v.dtype == dt
        )
        dx_in = None
        if shared_qkv:
            dh_qkv = torch.empty((tokens, r_q + r_k + r_v), device=x_2d.device, dtype=dt)
            _scaled_mm_into(d_qkvg[:, :q_cols], lc.b_q, binding.lora_q.scaling, dh_qkv[:, :r_q])
            if use_bmm_kv_dh:
                kv_off = d_qkvg.storage_offset() + q_cols
                kv_n = d_qkvg.as_strided((2, tokens, k_cols), (k_cols, d_qkvg.stride(0), 1), storage_offset=kv_off)
                b_kv_b = lc.b_kv_pair if lc.b_kv_pair is not None else torch.stack((lc.b_k, lc.b_v), dim=0)
                dh_kv_view = dh_qkv.as_strided(
                    (2, tokens, r_k), (r_k, dh_qkv.stride(0), 1), storage_offset=dh_qkv.storage_offset() + r_q
                )
                if binding.lora_k.scaling == binding.lora_v.scaling:
                    torch.baddbmm(
                        _zero_1x1x1(d_qkvg.device, dt),
                        kv_n,
                        b_kv_b,
                        beta=0.0,
                        alpha=binding.lora_k.scaling,
                        out=dh_kv_view,
                    )
                else:
                    torch.bmm(kv_n, b_kv_b, out=dh_kv_view)
                    if binding.lora_k.scaling != 1.0:
                        dh_qkv[:, r_q : r_q + r_k].mul_(binding.lora_k.scaling)
                    if binding.lora_v.scaling != 1.0:
                        dh_qkv[:, r_q + r_k :].mul_(binding.lora_v.scaling)
                del dh_kv_view
            else:
                _scaled_mm_into(
                    d_qkvg[:, q_cols : q_cols + k_cols], lc.b_k, binding.lora_k.scaling, dh_qkv[:, r_q : r_q + r_k]
                )
                _scaled_mm_into(
                    d_qkvg[:, q_cols + k_cols : q_cols + 2 * k_cols],
                    lc.b_v,
                    binding.lora_v.scaling,
                    dh_qkv[:, r_q + r_k :],
                )
            da_qkv_dt = a_q.dtype if (a_q.dtype == a_k.dtype == a_v.dtype) else torch.float32
            use_fused_h1_drop = (
                ctx.needs_input_grad[0]
                and d_qkvg.is_cuda
                and binding.drop_qkv > 0.0
                and dh_qkv.shape[1] not in (64, 128)
                and (_is_blackwell(d_qkvg.device) or tokens == 2048)
            )
            if use_fused_h1_drop:
                # Reuse dy_add's paired-lane dropout keep mask to emit h1_drop in-place over tmp_h1 (0 bit diffs, -51 launches).
                d_h1 = torch.mm(d_qkvg, binding.w_qkvg)
                del d_qkvg
                tmp_h1 = torch.mm(dh_qkv, lc.a_qkv_cat)
                dx_in = centered_rmsnorm_bwd_dx(
                    d_h1,
                    x_2d,
                    binding.w_in,
                    rstd_in,
                    add_to=d_x_mid,
                    dy_add=tmp_h1,
                    dy_add_drop_p=binding.drop_qkv,
                    dy_add_seed=seed_q,
                    h_drop_out=tmp_h1,
                ).view(batch, seq_len, hidden)
                del d_h1
                d_a_qkv = _mm_to_dtype(dh_qkv.t(), tmp_h1, da_qkv_dt)
                del tmp_h1
                d_a_q = d_a_qkv[:r_q] if d_a_qkv.dtype == a_q.dtype else d_a_qkv[:r_q].to(a_q.dtype)
                d_a_k = (
                    d_a_qkv[r_q : r_q + r_k]
                    if d_a_qkv.dtype == a_k.dtype
                    else d_a_qkv[r_q : r_q + r_k].to(a_k.dtype)
                )
                d_a_v = d_a_qkv[r_q + r_k :] if d_a_qkv.dtype == a_v.dtype else d_a_qkv[r_q + r_k :].to(a_v.dtype)
                del dh_qkv, d_x_mid, rstd_in
            else:
                h1_drop = centered_rmsnorm_recompute(
                    x_2d, binding.w_in, rstd_in, drop_p=binding.drop_qkv, drop_seed=seed_q
                )
                d_a_qkv = _mm_to_dtype(dh_qkv.t(), h1_drop, da_qkv_dt)
                d_a_q = d_a_qkv[:r_q] if d_a_qkv.dtype == a_q.dtype else d_a_qkv[:r_q].to(a_q.dtype)
                d_a_k = (
                    d_a_qkv[r_q : r_q + r_k]
                    if d_a_qkv.dtype == a_k.dtype
                    else d_a_qkv[r_q : r_q + r_k].to(a_k.dtype)
                )
                d_a_v = d_a_qkv[r_q + r_k :] if d_a_qkv.dtype == a_v.dtype else d_a_qkv[r_q + r_k :].to(a_v.dtype)
                del h1_drop
                if ctx.needs_input_grad[0]:
                    d_h1 = torch.mm(d_qkvg, binding.w_qkvg)
                    if (
                        d_h1.is_cuda
                        and (_is_blackwell(d_h1.device) or tokens >= 2048)
                        and binding.drop_qkv > 0.0
                        and dh_qkv.shape[1] not in (64, 128)
                    ):
                        # Fuse QKV LoRA-A dropout-add directly into input_layernorm backward (0 bit diffs, -51 launches).
                        tmp_h1 = torch.mm(dh_qkv, lc.a_qkv_cat)
                        dx_in = centered_rmsnorm_bwd_dx(
                            d_h1,
                            x_2d,
                            binding.w_in,
                            rstd_in,
                            add_to=d_x_mid,
                            dy_add=tmp_h1,
                            dy_add_drop_p=binding.drop_qkv,
                            dy_add_seed=seed_q,
                        ).view(batch, seq_len, hidden)
                        del tmp_h1
                    else:
                        _add_dropped_mm_(d_h1, dh_qkv, lc.a_qkv_cat, binding.drop_qkv, seed_q)
                        dx_in = centered_rmsnorm_bwd_dx(d_h1, x_2d, binding.w_in, rstd_in, add_to=d_x_mid).view(
                            batch, seq_len, hidden
                        )
                del d_qkvg, dh_qkv, d_x_mid, rstd_in
        else:
            d_h_q = torch.mm(d_qkvg[:, :q_cols], lc.b_q)
            if use_bmm_kv_dh:
                kv_off = d_qkvg.storage_offset() + q_cols
                kv_n = d_qkvg.as_strided((2, tokens, k_cols), (k_cols, d_qkvg.stride(0), 1), storage_offset=kv_off)
                dh_kv = torch.bmm(kv_n, torch.stack((lc.b_k, lc.b_v), dim=0))
                d_h_k, d_h_v = dh_kv[0], dh_kv[1]
                del dh_kv
            else:
                d_h_k = torch.mm(d_qkvg[:, q_cols : q_cols + k_cols], lc.b_k)
                d_h_v = torch.mm(d_qkvg[:, q_cols + k_cols : q_cols + 2 * k_cols], lc.b_v)
            s_qkv = (binding.lora_q.scaling, binding.lora_k.scaling, binding.lora_v.scaling)
            d_a_q, d_a_k, d_a_v = fused_rmsnorm_masked_lora_da(
                x_2d,
                (d_h_q, d_h_k, d_h_v),
                s_qkv,
                norm_weight=binding.w_in,
                rstd=rstd_in,
                norm_offset=1.0,
                drop_p=binding.drop_qkv,
                seeds=seeds_qkv,
                out_dtypes=(a_q.dtype, a_k.dtype, a_v.dtype),
            )
            if ctx.needs_input_grad[0]:
                d_h1 = torch.mm(d_qkvg, binding.w_qkvg)
                fused_masked_lora_dx_add_(
                    d_h1, (d_h_q, d_h_k, d_h_v), (lc.a_q, lc.a_k, lc.a_v), s_qkv, drop_p=binding.drop_qkv, seeds=seeds_qkv
                )
                dx_in = centered_rmsnorm_bwd_dx(d_h1, x_2d, binding.w_in, rstd_in, add_to=d_x_mid).view(
                    batch, seq_len, hidden
                )
            del d_qkvg, d_h_q, d_h_k, d_h_v, d_x_mid, rstd_in

        return (
            dx_in,
            d_a_q, d_b_q, d_a_k, d_b_k, d_a_v, d_b_v, d_a_o, d_b_o, d_a_g, d_b_g, d_a_u, d_b_u, d_a_d, d_b_d,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
        )


def _is_single_doc_varlen(
    cu_q: torch.Tensor | None,
    cu_k: torch.Tensor | None,
    max_q: int | None,
    max_k: int | None,
    batch: int,
    seq_len: int,
) -> bool:
    """Return ``True`` when varlen markers are absent or represent one unpadded ``[0, seq_len]`` document (as emitted by
    ``single_row_varlen_kwargs``), without forcing a device sync when ``max_length_q/k`` is provided."""
    if cu_q is None and cu_k is None:
        return True
    if batch != 1 or cu_q is None or cu_q.ndim != 1 or cu_q.numel() != 2:
        return False
    if max_q is not None:
        if int(max_q) != seq_len:
            return False
    else:
        vals = cu_q.tolist()
        if vals[0] != 0 or vals[1] != seq_len:
            return False
    if cu_k is None or cu_k is cu_q:
        return max_k is None or int(max_k) == seq_len
    if cu_k.ndim != 1 or cu_k.numel() != 2:
        return False
    if max_k is not None:
        return int(max_k) == seq_len
    vals_k = cu_k.tolist()
    return vals_k[0] == 0 and vals_k[1] == seq_len


def _is_unpadded_contiguous_batch(
    attention_mask: torch.Tensor | dict | None,
    position_ids: torch.LongTensor | None,
    kwargs: dict,
    *,
    batch: int,
    seq_len: int,
) -> tuple[bool, str | None]:
    cu_q = kwargs.get("cu_seq_lens_q")
    if cu_q is None:
        cu_q = kwargs.get("cu_seqlens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    if cu_k is None:
        cu_k = kwargs.get("cu_seqlens_k")
    max_q = kwargs.get("max_length_q")
    if max_q is None:
        max_q = kwargs.get("max_seqlen_q")
    max_k = kwargs.get("max_length_k")
    if max_k is None:
        max_k = kwargs.get("max_seqlen_k")
    if not _is_single_doc_varlen(cu_q, cu_k, max_q, max_k, batch, seq_len):
        return False, "multi-document or non-full varlen cu_seq_lens"
    if isinstance(attention_mask, dict):
        return False, "dict attention_mask"
    # When single-doc varlen markers already prove [0, seq_len] unpadded contiguity, avoid GPU->CPU .all() syncs.
    single_doc_proved = cu_q is not None and max_q is not None and int(max_q) == seq_len
    check_mask = False
    check_pos = False
    if attention_mask is not None:
        if attention_mask.ndim != 2 or tuple(attention_mask.shape) != (batch, seq_len):
            return False, "padded or non-2d attention_mask"
        check_mask = not single_doc_proved
    if position_ids is not None:
        if position_ids.ndim != 2 or position_ids.shape[1] != seq_len:
            return False, "non-2d or mismatched position_ids"
        check_pos = not single_doc_proved and not is_position_restart_disabled() and seq_len > 1
    if check_mask and check_pos:
        ok = bool((attention_mask.all() & (position_ids[:, 1:] == position_ids[:, :-1] + 1).all()).item())
        if not ok:
            return False, "padded attention_mask or non-contiguous position_ids"
    elif check_mask:
        if not bool(attention_mask.all().item()):
            return False, "padded or non-2d attention_mask"
    elif check_pos:
        if not bool((position_ids[:, 1:] == position_ids[:, :-1] + 1).all().item()):
            return False, "non-contiguous position_ids"
    return True, None


def _available_activation_bytes(
    device: torch.device,
    *,
    tokens: int,
    hidden_size: int,
    q_dim: int,
    kv_dim: int,
    inter_dim: int,
    vocab_size: int,
    element_size: int,
    compact_margin: bool = False,
) -> int:
    if device.type != "cuda":
        return 1 << 60
    total = torch.cuda.get_device_properties(device).total_memory
    allocated = torch.cuda.memory_allocated(device)
    ce_rows = _chunk_rows(tokens, vocab_size, total_tokens=tokens, device=device)
    ce_scratch = ce_rows * vocab_size * element_size + 2 * tokens * hidden_size * element_size
    attn_bwd_scratch = tokens * (5 * q_dim + 2 * kv_dim) * element_size
    mlp_tile_scratch = min(tokens, _MLP_TILE_TOKENS) * 5 * inter_dim * element_size
    if compact_margin:
        base_margin = max(_COMPACT_MIN_HEADROOM_BYTES, int(total * _COMPACT_HEADROOM_FRACTION))
    else:
        base_margin = max(_MIN_HEADROOM_BYTES, int(total * _HEADROOM_FRACTION))
    headroom = base_margin + ce_scratch + attn_bwd_scratch + mlp_tile_scratch
    return max(0, total - allocated - headroom)


def _offloadable_vision_submodules(composite: nn.Module) -> tuple[nn.Module, ...] | None:
    """Heavy frozen vision blocks whose CPU residency frees ~3.56 GiB while keeping ``patch_embedder`` on GPU so
    ``model.device`` and ``next(model.parameters()).device`` stay on CUDA."""
    tower = getattr(composite, "vision_tower", None)
    layers = getattr(tower, "layers", None) if tower is not None else None
    if layers is None:
        return None
    mods = [layers]
    for attr in ("vision_adapter", "vision_projection"):
        sub = getattr(composite, attr, None)
        if sub is not None:
            mods.append(sub)
    return tuple(mods)


def _restore_vision_submodules(composite: nn.Module, target_device: torch.device) -> None:
    offloaded = getattr(composite, _VISION_OFFLOAD_ATTR, None)
    if offloaded is None:
        return
    mods = _offloadable_vision_submodules(composite)
    if mods is not None:
        for mod in mods:
            mod.to(target_device)
    setattr(composite, _VISION_OFFLOAD_ATTR, None)


def _offload_unused_vision_submodules(composite: nn.Module) -> bool:
    """Move frozen heavy vision submodules to CPU on single-GPU text-only training, with automatic GPU restoration."""
    if getattr(composite, _VISION_OFFLOAD_ATTR, None) is not None:
        return True
    if get_global_world_size() > 1:
        return False
    mods = _offloadable_vision_submodules(composite)
    if mods is None:
        return False
    src_device = None
    for mod in mods:
        if _has_hooks(mod):
            return False
        for param in mod.parameters():
            if param.requires_grad or type(param) is not nn.Parameter or type(param.data) is not torch.Tensor:
                return False
            if not param.is_cuda:
                return False
            src_device = param.device
    if src_device is None:
        return False
    for mod in mods:
        mod.to("cpu", non_blocking=False)
    setattr(composite, _VISION_OFFLOAD_ATTR, src_device)
    tower = composite.vision_tower
    if getattr(composite, _VISION_HOOK_ATTR, None) is None:
        def _restore_on_vision_call(_module, args, kwargs):
            pv = kwargs.get("pixel_values")
            if pv is None and args:
                pv = args[0]
            dev = pv.device if isinstance(pv, torch.Tensor) else getattr(composite, _VISION_OFFLOAD_ATTR, None)
            if dev is not None:
                _restore_vision_submodules(composite, dev)

        handle = tower.register_forward_pre_hook(_restore_on_vision_call, with_kwargs=True)
        setattr(composite, _VISION_HOOK_ATTR, handle)
    torch.cuda.empty_cache()
    return True


def _build_composite_model_forward(original):
    @functools.wraps(original)
    def composite_model_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        frozen_embeds_owner = None
        if pixel_values is not None or pixel_values_videos is not None:
            media = pixel_values if pixel_values is not None else pixel_values_videos
            _restore_vision_submodules(self, media.device)
        elif uses_muse_glimmer_fused_layer() and mm_encoder_outputs is None:
            freed_static = False
            if self.training:
                had_vis = getattr(self, _VISION_OFFLOAD_ATTR, None) is not None
                if _offload_unused_vision_submodules(self) and not had_vis:
                    freed_static = True
            if inputs_embeds is None and input_ids is not None:
                embed_layer = self.get_input_embeddings()
                if self.training and input_ids.is_cuda:
                    n_tok = int(input_ids.numel())
                    large_vram = torch.cuda.get_device_properties(input_ids.device).total_memory >= _LARGE_VRAM_BYTES
                    if n_tok >= 32768 or (n_tok >= 16384 and not large_vram):
                        had_emb = hasattr(embed_layer, "_halo_host_embedding_state")
                        if maybe_offload_frozen_embedding(embed_layer) and not had_emb:
                            freed_static = True
                if freed_static and input_ids.is_cuda:
                    torch.cuda.empty_cache()
                # Avoid upstream boolean-index assignment (syncing nonzero on CUDA) on text-only rows.
                multimodal_mask = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)
                inputs_embeds = embed_layer(input_ids.masked_fill(multimodal_mask, 0))
                input_ids = None
                lm = getattr(self, "language_model", None)
                embed_w = getattr(embed_layer, "weight", None)
                if (
                    self.training
                    and lm is not None
                    and inputs_embeds.requires_grad
                    and inputs_embeds.grad_fn is None
                    and embed_w is not None
                    and not embed_w.requires_grad
                ):
                    lm._halo_frozen_input_embeds = inputs_embeds
                    frozen_embeds_owner = lm
            elif freed_static and inputs_embeds is not None and inputs_embeds.is_cuda:
                torch.cuda.empty_cache()
        try:
            return original(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )
        finally:
            if frozen_embeds_owner is not None:
                frozen_embeds_owner._halo_frozen_input_embeds = None

    setattr(composite_model_forward, _COMPOSITE_FORWARD_ATTR, True)
    return composite_model_forward


def _log_fused_skip_once(model: nn.Module, reason: str) -> None:
    if getattr(model, "_halo_logged_skip", None) != reason:
        model._halo_logged_skip = reason
        logger.info("Muse Glimmer fused path skipped: %s", reason)


def run_fused_decoder_layer(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    attn_fn,
    tier: int,
    *,
    mlp_tile: int = _MLP_TILE_TOKENS,
    dropout_seeds: tuple[int, int, int, int, int, int, int] | None = None,
    save_x_mid: bool = False,
) -> torch.Tensor | None:
    """Run one ``MuseGlimmerTextDecoderLayer`` through the fused whole-layer autograd function, or return ``None`` if
    the layer is ineligible (e.g. hooks, non-LoRA, sharded DTensor)."""
    binding = _bind_layer(layer, hidden_states.dtype)
    if binding is None:
        return None
    _sync_lora_caches((binding.lora_cache,))
    cos = position_embeddings[0] if position_embeddings is not None else None
    sin = position_embeddings[1] if position_embeddings is not None else None
    if dropout_seeds is None:
        has_drop = (binding.drop_qkv > 0.0) or (binding.drop_o > 0.0) or (binding.drop_gu > 0.0) or (binding.drop_d > 0.0)
        dropout_seeds = _sample_layer_dropout_seeds(1, has_drop)[0]
    return _MuseGlimmerFusedLayerFn.apply(
        hidden_states,
        binding.lora_q.a, binding.lora_q.b,
        binding.lora_k.a, binding.lora_k.b,
        binding.lora_v.a, binding.lora_v.b,
        binding.lora_o.a, binding.lora_o.b,
        binding.lora_g.a, binding.lora_g.b,
        binding.lora_u.a, binding.lora_u.b,
        binding.lora_d.a, binding.lora_d.b,
        cos, sin,
        binding,
        attn_fn,
        tier,
        mlp_tile,
        dropout_seeds,
        None,
        -1,
        save_x_mid,
    )


def _build_text_model_forward(original):
    @functools.wraps(original)
    def fused_text_model_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        def _fallback(reason: str | None = None, *, embeds=None):
            if reason is not None:
                _log_fused_skip_once(self, reason)
            return original(
                self,
                input_ids=None if embeds is not None else input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=embeds if embeds is not None else inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if not uses_muse_glimmer_fused_layer() or not self.training or not torch.is_grad_enabled():
            return _fallback()
        if use_cache or cache is not None or kwargs.get("output_hidden_states") or kwargs.get("output_attentions"):
            return _fallback("cache or output_hidden_states/output_attentions requested")

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        ref_tensor = inputs_embeds if inputs_embeds is not None else input_ids
        batch, seq_len = int(ref_tensor.shape[0]), int(ref_tensor.shape[1])

        ok_batch, batch_reason = _is_unpadded_contiguous_batch(
            attention_mask, position_ids, kwargs, batch=batch, seq_len=seq_len
        )
        if not ok_batch:
            return _fallback(batch_reason)

        attn_impl = getattr(self.config, "_attn_implementation", None)
        attn_fn = _resolve_flash_callable(attn_impl)
        if attn_fn is None:
            return _fallback(f"non-flash attn_implementation={attn_impl!r}")

        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if not hidden_states.is_cuda or hidden_states.dtype not in _SUPPORTED_DTYPES:
            return _fallback(f"unsupported device/dtype ({hidden_states.device}, {hidden_states.dtype})", embeds=hidden_states)

        layers = self.layers[: self.config.num_hidden_layers]
        bindings: list[_LayerBinding] = []
        for idx, layer in enumerate(layers):
            binding, reason = _bind_layer_or_reason(layer, hidden_states.dtype)
            if binding is None:
                return _fallback(f"layer {idx}: {reason}", embeds=hidden_states)
            bindings.append(binding)
        _sync_lora_caches(b.lora_cache for b in bindings)
        _maybe_configure_hopper_cublaslt(hidden_states.device)

        # Detach dummy requires_grad installed by enable_input_require_grads() when embed_tokens is frozen so Layer 0
        # skips computing unused dx_in (never detaching caller-supplied trainable inputs_embeds or fallback paths).
        if hidden_states.requires_grad and hidden_states.grad_fn is None:
            embed_w = getattr(getattr(self, "embed_tokens", None), "weight", None)
            if embed_w is not None and not embed_w.requires_grad:
                frozen_ref = getattr(self, "_halo_frozen_input_embeds", None)
                if inputs_embeds is None or hidden_states is frozen_ref:
                    hidden_states = hidden_states.detach()

        hidden = int(hidden_states.shape[2])
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
        cos, sin = self.rotary_emb(hidden_states, position_ids)

        b0 = bindings[0]
        tokens = batch * seq_len
        q_dim = b0.n_q_heads * b0.head_dim
        kv_dim = b0.n_kv_heads * b0.head_dim
        qkvg_dim = q_dim + 2 * kv_dim + q_dim
        lora_rank = max(b0.lora_q.a.shape[0], b0.lora_g.a.shape[0])

        use_fwd_arena = (
            hidden_states.is_cuda
            and tokens >= 1024
            and env_flag("HALO_MUSE_GLIMMER_FWD_ARENA", True)
        )
        fwd_arena = (
            _ForwardTransientArena(
                tokens=tokens,
                hidden=hidden,
                q_cols=q_dim,
                qkvg_cols=qkvg_dim,
                inter=b0.inter_dim,
                sw_rows=(tokens if tokens <= 16384 else _MLP_TILE_TOKENS),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
                gu_aug_cols=max(b.lora_cache.gu_aug_cols for b in bindings),
                o_aug_cols=max(b.lora_cache.o_aug_cols for b in bindings),
            )
            if use_fwd_arena
            else None
        )
        compact_margin = (
            use_fwd_arena
            and tokens >= 16384
            and hidden_states.is_cuda
            and has_preallocated_opt_slabs(hidden_states.device.index)
        )
        avail_bytes = _available_activation_bytes(
            hidden_states.device,
            tokens=tokens,
            hidden_size=hidden,
            q_dim=q_dim,
            kv_dim=kv_dim,
            inter_dim=b0.inter_dim,
            vocab_size=int(getattr(self.config, "vocab_size", 202048)),
            element_size=hidden_states.element_size(),
            compact_margin=compact_margin,
        )
        layer_types = self.config.layer_types[: len(layers)]
        override = _remat_tier_override()
        blackwell = hidden_states.is_cuda and torch.cuda.get_device_capability(hidden_states.device)[0] == 10
        prefer_local_tier0 = blackwell and tokens == 4 * _MLP_TILE_TOKENS
        max_tier0 = _max_whole_tier0_override()
        if (
            max_tier0 is None
            and blackwell
            and tokens >= 4 * _MLP_TILE_TOKENS
            and partial_resident_tiles_enabled()
            and activation_offload_enabled()
        ):
            # On Blackwell 32k overflow, R=0 pure sub-layer partial-tile HBM caching saturates zero-stall PCIe
            # (H=117 host tiles) while cutting MLP replays in half and eliminating the 2.44 GiB d_gate_up spike.
            max_tier0 = 0

        def plan_for_bytes(
            available: int,
            inv_layers: frozenset[int],
            *,
            swa_recomp: bool = False,
            prefer_local: bool = False,
            tier0_cap: int | None = None,
            keep_tier1_lora_h: bool = True,
        ) -> list[int]:
            return resolve_layer_tiers(
                len(layers), layer_types, tokens=tokens, hidden_size=hidden, q_dim=q_dim, kv_dim=kv_dim,
                inter_dim=b0.inter_dim, n_q_heads=b0.n_q_heads, element_size=hidden_states.element_size(),
                available_bytes=max(0, available), lora_rank=lora_rank,
                override=override, invertible_post_mlp=inv_layers,
                swa_fa_recompute=swa_recomp, prefer_local_tier0=prefer_local,
                max_tier0=tier0_cap, save_tier1_lora_h=keep_tier1_lora_h,
            )

        # Strict 3-level Pareto escalation: exact Tier-0 -> residual inversion -> inversion + SWA FA replay.
        tiers_exact = plan_for_bytes(avail_bytes, frozenset())
        swa_fa_recompute = False
        save_tier1_lora_h = True
        if all(t == TIER_FULL_SAVE for t in tiers_exact):
            invertible_post_mlp: frozenset[int] = frozenset()
            tiers = tiers_exact
        else:
            invertible_post_mlp = frozenset(
                i
                for i, binding in enumerate(bindings[:-1])
                if _invert_post_mlp(binding.w_post_ff, hidden_states.dtype, default=True)
            )
            tiers_inv = plan_for_bytes(
                avail_bytes,
                invertible_post_mlp,
                swa_recomp=False,
                prefer_local=prefer_local_tier0,
                tier0_cap=max_tier0,
            )
            if all(t == TIER_FULL_SAVE for t in tiers_inv):
                tiers = tiers_inv
            else:
                # Escalate to SWA FA replay only when attention-kept Tier-1 still overflows (Tier-2/3 layers),
                # when partial-tile replay elimination caps Tier-0 (max_tier0 == 0), or when host offload is off;
                # never drop SWA outputs (~6 ms/GiB) just to buy zero-replay offloaded Tier-0 upgrades (~0.2 ms/GiB).
                need_swa_recomp = (
                    any(t > TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers_inv)
                    or (max_tier0 == 0)
                    or (not activation_offload_enabled())
                )
                swa_fa_recompute = (
                    need_swa_recomp
                    and isinstance(attn_fn, (_DirectFlashAttn3, _DirectFlashAttn4))
                    and tokens >= 16384
                    and env_flag("HALO_MUSE_GLIMMER_SWA_FA_RECOMPUTE", True)
                )
                tiers = (
                    plan_for_bytes(
                        avail_bytes,
                        invertible_post_mlp,
                        swa_recomp=True,
                        prefer_local=prefer_local_tier0,
                        tier0_cap=max_tier0,
                    )
                    if swa_fa_recompute
                    else tiers_inv
                )
                if override is None and tokens > _MLP_TILE_TOKENS and any(t > TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers):
                    tiers_no_h = plan_for_bytes(
                        avail_bytes,
                        invertible_post_mlp,
                        swa_recomp=swa_fa_recompute,
                        prefer_local=prefer_local_tier0,
                        tier0_cap=max_tier0,
                        keep_tier1_lora_h=False,
                    )
                    if sum(t > TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers_no_h) < sum(
                        t > TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers
                    ):
                        save_tier1_lora_h = False
                        tiers = tiers_no_h

        plan_avail_bytes = avail_bytes
        offload_session: TileOffloadSession | None = None
        if (
            activation_offload_enabled()
            and hidden_states.is_cuda
            and tokens > _MLP_TILE_TOKENS
            and any(t >= TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers)
        ):
            pool = get_offload_pool(hidden_states.device)
            offload_tiers = tiers
            slot_bytes = _MLP_TILE_TOKENS * (2 * b0.inter_dim) * hidden_states.element_size()
            remaining = avail_bytes
            had_extra_slot = pool._gpu_extra_slot is not None
            # A reusable stage is already included in the allocator's live byte count.
            if not pool.has_gpu_stage(_MLP_TILE_TOKENS, 2 * b0.inter_dim, hidden_states.dtype):
                remaining -= 2 * slot_bytes
                offload_tiers = plan_for_bytes(
                    remaining,
                    invertible_post_mlp,
                    swa_recomp=swa_fa_recompute,
                    prefer_local=prefer_local_tier0,
                    tier0_cap=max_tier0,
                    keep_tier1_lora_h=save_tier1_lora_h,
                )
            # Prioritize Tier-1 layers (already keep attention+down), then Tier-2, then Tier-3.
            offload_candidates = [
                i for t_target in (TIER_ATTN_KEPT_DOWN_EXEMPT, TIER_DOWN_EXEMPT_CKPT, TIER_FULL_CKPT)
                for i, t in enumerate(offload_tiers)
                if t == t_target
            ]
            if offload_candidates:
                # On datacenter Blackwell the projections outrun the host link during long tiled MLPs.
                # With four full tiles, successive pairs of writers leave time for each outgoing copy.
                paired = blackwell and tokens == 4 * _MLP_TILE_TOKENS
                three_tile_layers: frozenset[int] = frozenset()
                if paired and override is None:
                    # The third forward slot must fit alongside all retained activations.
                    after_slot = remaining - (0 if had_extra_slot else slot_bytes)
                    minimum = len(layers) * tokens * hidden * hidden_states.element_size()
                    if (
                        after_slot >= minimum
                        and plan_for_bytes(
                            after_slot,
                            invertible_post_mlp,
                            swa_recomp=swa_fa_recompute,
                            prefer_local=prefer_local_tier0,
                            tier0_cap=max_tier0,
                            keep_tier1_lora_h=save_tier1_lora_h,
                        )
                        == offload_tiers
                    ):
                        three_tile_layers = frozenset(i for i in offload_candidates if layer_types[i] == "full_attention")
                offload_session = TileOffloadSession(
                    pool,
                    offload_candidates,
                    tokens=tokens,
                    tile_rows=_MLP_TILE_TOKENS,
                    cols=2 * b0.inter_dim,
                    dtype=hidden_states.dtype,
                    keep_terminal_tiles=True,
                    host_tail_only=blackwell and tokens > 3 * _MLP_TILE_TOKENS,
                    replay_before_streamed=blackwell and tokens == 2 * _MLP_TILE_TOKENS,
                    pair_forward_tiles=paired,
                    three_tile_layers=three_tile_layers,
                    swa_host_first=partial_resident_tiles_enabled() and _swa_host_first_enabled(),
                )
                if offload_session.active_layers:
                    tiers = offload_tiers
                    if not had_extra_slot and offload_session._next_writer_slot is not None:
                        remaining -= slot_bytes
                    plan_avail_bytes = max(0, remaining)
                else:
                    offload_session = None

        if offload_session is None and hidden_states.is_cuda and all(t == TIER_FULL_SAVE for t in tiers):
            pool = get_offload_pool(hidden_states.device)
            if pool.has_gpu_stage(_MLP_TILE_TOKENS, 2 * b0.inter_dim, hidden_states.dtype):
                pool.release_gpu_stage()

        partial_resident: list[tuple[int, ...]] = [() for _ in range(len(layers))]
        partial_bytes_used = 0
        use_int8_partial = False
        used_base = used_tier_bytes(
            tiers,
            layer_types,
            tokens=tokens,
            hidden_size=hidden,
            q_dim=q_dim,
            kv_dim=kv_dim,
            inter_dim=b0.inter_dim,
            n_q_heads=b0.n_q_heads,
            element_size=hidden_states.element_size(),
            lora_rank=lora_rank,
            invertible_post_mlp=invertible_post_mlp,
            swa_fa_recompute=swa_fa_recompute,
            save_tier1_lora_h=save_tier1_lora_h,
        )
        raw_tile_bytes = _MLP_TILE_TOKENS * (2 * b0.inter_dim) * hidden_states.element_size()
        if (
            partial_resident_tiles_enabled()
            and hidden_states.is_cuda
            and override is None
            and tokens > _MLP_TILE_TOKENS
            and any(t == TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers)
        ):
            spare_for_partial = max(0, plan_avail_bytes - used_base)
            n_tiles_per_layer = math.ceil(tokens / _MLP_TILE_TOKENS)
            n_uncovered = sum(
                sum(
                    1
                    for ti in range(n_tiles_per_layer)
                    if (
                        offload_session is None
                        or not offload_session.has_layer(li)
                        or offload_session.replays_tile(ti, li)
                    )
                )
                for li, t in enumerate(tiers)
                if t == TIER_ATTN_KEPT_DOWN_EXEMPT
            )
            tile_bytes = raw_tile_bytes
            if (
                int8_partial_tiles_enabled()
                and b0.inter_dim % 128 == 0
                and n_uncovered > 0
                and spare_for_partial < n_uncovered * raw_tile_bytes
            ):
                use_int8_partial = True
                tile_bytes = b128_int8_packed_tile_bytes(_MLP_TILE_TOKENS, b0.inter_dim)
            partial_resident = resolve_partial_resident_tiles(
                tiers,
                tokens=tokens,
                tile_rows=_MLP_TILE_TOKENS,
                tile_bytes=tile_bytes,
                spare_bytes=spare_for_partial,
                offload_session=offload_session,
            )
            partial_bytes_used = sum(len(ts) for ts in partial_resident) * tile_bytes

        swa_attn_out_cost = tokens * q_dim * hidden_states.element_size() + 4 * tokens * b0.n_q_heads
        int8_scratch_reserve = raw_tile_bytes if (use_int8_partial and offload_session is None) else 0
        spare_after_partial = max(0, plan_avail_bytes - used_base - partial_bytes_used - int8_scratch_reserve)
        swa_recomp_flags = resolve_swa_fa_recompute_flags(
            tiers,
            layer_types,
            swa_fa_recompute=swa_fa_recompute,
            swa_attn_out_bytes=swa_attn_out_cost,
            spare_bytes=spare_after_partial,
        )
        n_swa_initial = sum(
            1
            for i, t in enumerate(tiers)
            if swa_fa_recompute and t <= TIER_ATTN_KEPT_DOWN_EXEMPT and layer_types[i] != "full_attention"
        )
        n_swa_recomp = sum(swa_recomp_flags)
        swa_restored_bytes = (n_swa_initial - n_swa_recomp) * swa_attn_out_cost

        x_mid_flags = resolve_x_mid_retention(
            tiers,
            tokens=tokens,
            hidden_size=hidden,
            q_dim=q_dim,
            kv_dim=kv_dim,
            inter_dim=b0.inter_dim,
            n_q_heads=b0.n_q_heads,
            element_size=hidden_states.element_size(),
            available_bytes=max(0, plan_avail_bytes - partial_bytes_used - swa_restored_bytes),
            lora_rank=lora_rank,
            layer_types=layer_types,
            invertible_post_mlp=invertible_post_mlp,
            swa_fa_recompute=swa_fa_recompute,
        )
        n_offload = len(offload_session.active_layers) if offload_session is not None else 0
        n_x_mid = sum(x_mid_flags)
        n_partial = sum(len(ts) for ts in partial_resident)
        shape_key = (
            batch,
            seq_len,
            tuple(tiers),
            n_offload,
            n_x_mid,
            n_swa_recomp,
            n_partial,
            int(use_int8_partial),
        )
        if getattr(self, "_halo_logged_plan", None) != shape_key:
            self._halo_logged_plan = shape_key
            counts = {t: tiers.count(t) for t in sorted(set(tiers))}
            logger.info(
                "Muse Glimmer fused path active: shape=%dx%d, avail=%.2f GiB, lora_drop=%.3f, tiers=%s, "
                "offload_gu=%d, partial_tiles=%d, int8_partial=%d, keep_x_mid=%d, swa_recomp=%d, arena=%d",
                batch,
                seq_len,
                avail_bytes / 1024**3,
                b0.drop_qkv,
                counts,
                n_offload,
                n_partial,
                int(use_int8_partial),
                n_x_mid,
                n_swa_recomp,
                int(fwd_arena is not None),
            )

        any_drop = any(
            (b.drop_qkv > 0.0) or (b.drop_o > 0.0) or (b.drop_gu > 0.0) or (b.drop_d > 0.0) for b in bindings
        )
        seeds = _sample_layer_dropout_seeds(len(bindings), any_drop)
        rope_thetas = self.config.layer_rope_theta
        num_layers = len(bindings)
        for i, binding in enumerate(bindings):
            use_rope = bool(rope_thetas[i])
            if fwd_arena is not None and i + 1 < num_layers:
                nb = bindings[i + 1]
                ns = seeds[i + 1]
                next_in_norm = (nb.w_in, nb.eps_in, ns[0], nb.drop_qkv, ns[0] == ns[1] == ns[2])
            else:
                next_in_norm = None
            hidden_states = _MuseGlimmerFusedLayerFn.apply(
                hidden_states,
                binding.lora_q.a, binding.lora_q.b,
                binding.lora_k.a, binding.lora_k.b,
                binding.lora_v.a, binding.lora_v.b,
                binding.lora_o.a, binding.lora_o.b,
                binding.lora_g.a, binding.lora_g.b,
                binding.lora_u.a, binding.lora_u.b,
                binding.lora_d.a, binding.lora_d.b,
                cos if use_rope else None,
                sin if use_rope else None,
                binding,
                attn_fn,
                tiers[i],
                _MLP_TILE_TOKENS,
                seeds[i],
                offload_session,
                i,
                x_mid_flags[i],
                i in invertible_post_mlp,
                fwd_arena,
                swa_recomp_flags[i],
                partial_resident[i],
                use_int8_partial,
                save_tier1_lora_h,
                next_in_norm,
            )

        del fwd_arena
        if offload_session is not None:
            offload_session.start_backward_prefetch()

        if hidden_states.is_cuda and not _has_hooks(self.norm):
            hidden_states = frozen_uncentered_rmsnorm(hidden_states, self.norm, trusted_uncentered=True)
        else:
            hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, cache=None)

    setattr(fused_text_model_forward, _FORWARD_ATTR, True)
    return fused_text_model_forward


def _warm_muse_glimmer(model: nn.Module) -> None:
    if not uses_muse_glimmer_fused_layer():
        return
    if not model_type_matches(getattr(model, "config", None), "muse_glimmer"):
        return
    backbone = backbone_with_layers(model)
    layers = decoder_layers(backbone) if backbone is not None else None
    if not layers:
        return
    layer0 = layers[0]
    attn = layer0.self_attn
    q_mod = getattr(attn.q_proj, "base_layer", attn.q_proj)
    k_mod = getattr(attn.k_proj, "base_layer", attn.k_proj)
    gate_mod = getattr(layer0.mlp.gate_proj, "base_layer", layer0.mlp.gate_proj)
    w_q = q_mod.weight
    if not w_q.is_cuda or w_q.dtype not in _SUPPORTED_DTYPES:
        return
    _maybe_configure_hopper_cublaslt(w_q.device)
    head_dim = attn.head_dim
    lora_a = getattr(attn.q_proj, "lora_A", None)
    lora_rank = next(iter(lora_a.values())).weight.shape[0] if isinstance(lora_a, nn.ModuleDict) and lora_a else 64
    warm_muse_glimmer_kernels(
        w_q.device,
        w_q.dtype,
        layer0.input_layernorm.weight.dtype,
        layer0.hidden_size,
        q_mod.out_features // head_dim,
        k_mod.out_features // head_dim,
        head_dim,
        gate_mod.out_features,
        lora_rank=lora_rank,
    )
    final_norm = getattr(backbone, "norm", None)
    if final_norm is not None and not _has_hooks(final_norm):
        dummy_x = torch.zeros((1, 1, layer0.hidden_size), device=w_q.device, dtype=w_q.dtype)
        frozen_uncentered_rmsnorm(dummy_x, final_norm, trusted_uncentered=True)
        del dummy_x
    if not _shared_lora_dropout_enabled():
        lora_drop = getattr(attn.q_proj, "lora_dropout", None)
        has_dropout: bool | None = None
        if isinstance(lora_drop, nn.ModuleDict) and lora_drop:
            drop_mod = next(iter(lora_drop.values()))
            has_dropout = isinstance(drop_mod, nn.Dropout) and float(drop_mod.p) > 0.0
        warm_masked_lora_kernels(
            w_q.device,
            w_q.dtype,
            layer0.input_layernorm.weight.dtype,
            layer0.hidden_size,
            q_mod.out_features,
            gate_mod.out_features,
            lora_rank=lora_rank,
            has_dropout=has_dropout,
        )
    # Scale-1 Eager Domino Pack: pack all decoder layers once before Step 1 and flush warmup/load cavities.
    if get_global_world_size() == 1:
        for layer in layers:
            _bind_layer_or_reason(layer, w_q.dtype)
        torch.cuda.empty_cache()


def apply_muse_glimmer_patches() -> None:
    """Install the fused whole-layer LoRA fast path, vision CPU offload, and kernel warm-up for Muse Glimmer."""
    text_model = muse_glimmer_modeling.MuseGlimmerTextModel
    if not getattr(text_model.forward, _FORWARD_ATTR, False):
        verify_upstream_parameters(
            text_model.forward,
            ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
            "fused_text_model_forward",
        )
        patch_layer_forward(text_model, _build_text_model_forward(text_model.forward))
    composite_model = muse_glimmer_modeling.MuseGlimmerModel
    if not getattr(composite_model.forward, _COMPOSITE_FORWARD_ATTR, False):
        verify_upstream_parameters(
            composite_model.forward,
            (
                "self",
                "input_ids",
                "attention_mask",
                "position_ids",
                "cache",
                "inputs_embeds",
                "use_cache",
                "pixel_values",
                "image_grid_thw",
                "pixel_values_videos",
                "video_grid_thw",
                "mm_encoder_outputs",
                "kwargs",
            ),
            "composite_model_forward",
        )
        patch_layer_forward(composite_model, _build_composite_model_forward(composite_model.forward))
    register_kernel_warmup(_warm_muse_glimmer)

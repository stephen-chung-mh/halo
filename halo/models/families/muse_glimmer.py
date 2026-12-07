"""Whole-layer fused LoRA custom autograd, zero-copy horizontal frozen-base weight packing, and adaptive multi-tier
sub-layer rematerialization for ``MuseGlimmerTextModel`` behind ``HALO_MUSE_GLIMMER_FUSED_LAYER``."""

from __future__ import annotations

import functools
import logging
import math
from dataclasses import dataclass, field, replace

import torch
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_glimmer_modeling
from torch import nn
from torch.autograd.function import once_differentiable
from transformers.modeling_outputs import BaseModelOutputWithPast

from halo.env import env_flag, env_str
from halo.kernels.fp32_matmul import bmm_fp32, mm_fp32
from halo.kernels.fused_glu import GluCombine, _glu_forward
from halo.kernels.lora_epilogues import (
    _is_blackwell,
    b32_int4_packed_row_bytes,
    b32_int4_packed_tile_bytes,
    b128_int8_packed_row_bytes,
    b128_int8_packed_tile_bytes,
    fused_add_dropout_mm_,
    fused_b32_int4_swiglu_packed_bwd_with_out,
    fused_b128_swiglu_packed_bwd_with_out,
    fused_drop_mm_fwd,
    fused_glu_fwd_and_quant_b32_int4,
    fused_glu_fwd_and_quant_b128,
    fused_lora_b_add_,
    fused_lora_b_swiglu_fwd,
    fused_lora_b_swiglu_quant_b32_int4,
    fused_lora_b_swiglu_quant_b128,
    fused_qkv_lora_b_add_,
    stateless_dropout,
    stateless_dropout_,
)
from halo.kernels.lowp.frozen_fp8 import (
    FrozenFP8Weight,
    batched_pack_hopper_fp8_bwd_lora_b,
    batched_pack_mxfp8_lora_b,
    cast_1x32_mxfp8_swizzled,
    drop_cached_bwd_fp8,
    frozen_fp8_backend,
    frozen_fp8_backend_pref,
    frozen_fp8_deepgemm_available,
    frozen_fp8_mm_nn,
    frozen_fp8_mm_nn_prequant_rowwise,
    frozen_fp8_mm_nt,
    frozen_fp8_mm_nt_prequant,
    frozen_fp8_mm_nt_prequant_rowwise,
    frozen_fp8_mode,
    frozen_fp8_reconstruct_bwd_mode,
    frozen_weight_version_key,
    fused_attn_sigmoid_gate_fp8_fwd,
    fused_post_norm_res_pre_norm_fp8_fwd,
    fused_post_norm_res_pre_norm_nvfp4_fwd,
    fused_swiglu_fwd_b32_int4_fp8_drop,
    fused_swiglu_fwd_b128_fp8_drop,
    fused_swiglu_fwd_fp8_drop,
    fused_swiglu_fwd_nvfp4_drop,
    pack_frozen_weight_fp8,
    pack_mxfp8_tail_slice,
    prealloc_bwd_fp8_scratch,
    release_frozen_fp8_scratch,
    rowwise_fp8_from_amax_and_drop,
)
from halo.kernels.lowp.fused_linear_ce_lowp import clear_lowp_head_cache, fused_ce_lowp_mode
from halo.kernels.lowp.nvfp4_adjoint import (
    NVFP4_FWD_DELAYED_HEADROOM,
    NVFP4_W_AUG_GAUGE,
    PackedNvfp4Weight,
    batched_pack_nvfp4_bwd_lora_b,
    batched_pack_nvfp4_lora_b,
    clear_nvfp4_bwd_cache,
    discard_nvfp4_weights,
    nvfp4_bwd_mode,
    nvfp4_bwd_uses,
    nvfp4_frozen_bwd_mm,
    nvfp4_frozen_bwd_mm_prequant,
    nvfp4_frozen_fwd_mm,
    nvfp4_frozen_prequant_mm_slice,
    nvfp4_fwd_enabled,
    nvfp4_fwd_mode,
    nvfp4_fwd_uses,
    pack_nvfp4_adjoint_weight,
    pack_nvfp4_fwd_weight,
    pack_nvfp4_tail_slice,
    prepare_nvfp4_delayed_prequant,
    quantize_nvfp4_delayed_with_tail,
    quantize_nvfp4_prefix,
    warm_nvfp4_bwd_weights,
)
from halo.kernels.lowp.precision_plan import (
    NVFP4_FWD_MIN_TOKENS,
    PrecisionGraphKey,
    ResolvedPrecisionPlan,
    resolve_effective_nvfp4_fwd_mode,
    resolve_precision_plan,
    should_use_1k_deepgemm_sub,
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
    fused_o_dx_sigmoid_gate_dao,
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
from halo.models.direct_flash import (
    _DirectFlashAttn3,
    _DirectFlashAttn4,
    _layer_window_size,
    _resolve_flash_callable,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.host_embedding import maybe_offload_frozen_embedding
from halo.models.introspection.config_access import model_type_matches
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.lora_cache import (
    _clone_shared_packed_state_dict,
    _extract_lora_slot,
    _has_hooks,
    _LoraComputeCache,
    _LoraSlot,
    _pack_frozen_group,
    _resolve_lora_cache,
    _sync_lora_caches,
    lora_optim_epoch,
)
from halo.models.remat_planner import (
    _LARGE_VRAM_BYTES,
    _MLP_TILE_TOKENS,
    TIER_ATTN_KEPT_DOWN_EXEMPT,
    TIER_DOWN_EXEMPT_CKPT,
    TIER_FULL_CKPT,
    TIER_FULL_SAVE,
    _available_activation_bytes,
    _ForwardTransientArena,
    mlp_tile_tokens_pref,
    resolve_adaptive_mlp_tile_tokens,
    resolve_layer_tiers,
    resolve_mixed_int8_tier0_cap,
    resolve_partial_resident_tiles,
    resolve_swa_fa_recompute_flags,
    resolve_x_mid_retention,
    used_tier_bytes,
)
from halo.models.static_graph import (
    StaticCompiledDecoderGraph,
    StaticDecoderGraphCache,
    _tensor_version_safe,
    select_static_graph_overlap_mode,
    static_decoder_graph_enabled,
    static_graph_max_tokens,
)
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.models.vmm_compaction import has_preallocated_opt_slabs
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_FORWARD_ATTR = "_halo_muse_glimmer_fused"
_COMPOSITE_FORWARD_ATTR = "_halo_muse_glimmer_vision_offload"
_PACKED_WEIGHTS_ATTR = "_halo_packed_base_weights"
_BINDING_CACHE_ATTR = "_halo_layer_binding_cache"
_VISION_OFFLOAD_ATTR = "_halo_vision_offloaded_device"
_VISION_HOOK_ATTR = "_halo_vision_restore_hook"
_STATE_DICT_HOOK_ATTR = "_halo_packed_state_dict_hook"
_FP8_PACK_ATTR = "_halo_frozen_fp8_pack"
_FP8_BOUND_ATTR = "_halo_frozen_fp8_bound"
_FP8_SHADOW_ATTR = "_halo_frozen_fp8_bf16_shadow"
_FP8_SHADOW_VIEWS_ATTR = "_halo_frozen_fp8_bf16_shadow_views"
_FP8_SHADOW_HOOK_ATTR = "_halo_frozen_fp8_shadow_state_dict_hook"
_FP8_MERGE_HOOK_ATTR = "_halo_frozen_fp8_merge_hook"

_zero_scalar_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_zero_3d_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_empty_zero_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_hopper_cublaslt_configured = False
_force_w_aug_override: bool | None = None


def _use_gu_w_aug(device: torch.device, *, fp8_all_active: bool | None = None) -> bool:
    """Enable bordered ``W_aug = [W_base, B_block_diag]`` on ``gate_up`` for Hopper/Blackwell (sm >= 90)."""
    if _force_w_aug_override is not None:
        return _force_w_aug_override
    if fp8_all_active is None:
        fp8_all_active = frozen_fp8_mode() == "all" and frozen_fp8_backend(device) is not None
    if fp8_all_active:
        return False
    if device.type != "cuda" or not env_flag("HALO_MUSE_GLIMMER_GU_W_AUG", True):
        return False
    return torch.cuda.get_device_capability(device)[0] >= 9


def _use_o_w_aug(device: torch.device, *, fp8_all_active: bool | None = None) -> bool:
    """Enable bordered ``W_aug = [W_o, s*B_o]`` contraction on ``o_proj`` for Hopper/Blackwell (sm >= 90)."""
    if _force_w_aug_override is not None:
        return _force_w_aug_override
    if fp8_all_active is None:
        fp8_all_active = frozen_fp8_mode() == "all" and frozen_fp8_backend(device) is not None
    if fp8_all_active:
        return False
    if device.type != "cuda" or not env_flag("HALO_MUSE_GLIMMER_O_W_AUG", True):
        return False
    return torch.cuda.get_device_capability(device)[0] >= 9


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


def uses_muse_glimmer_fused_layer() -> bool:
    """Read per call so tests and A/B benchmarks toggle without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_FUSED_LAYER", True)


def partial_resident_tiles_enabled() -> bool:
    """Route spare activation budget on capacity overflow to individual replayed Tier-1 MLP tiles."""
    return env_flag("HALO_MUSE_GLIMMER_PARTIAL_TILES", True)


def int8_partial_tiles_enabled() -> bool:
    """Compress overflow partial-resident MLP tiles with Block-128 symmetric INT8 (33/64 of BF16)."""
    return env_flag("HALO_MUSE_GLIMMER_INT8_PARTIAL_TILES", True)


def int8_offload_enabled() -> bool:
    """Stream host-offloaded MLP tiles as row-packed compressed uint8 tiles."""
    return int8_partial_tiles_enabled() and env_flag("HALO_MUSE_GLIMMER_INT8_OFFLOAD", True)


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


_fp8_pack_seq = 0


def _next_fp8_pack_gen() -> int:
    global _fp8_pack_seq
    _fp8_pack_seq += 1
    return _fp8_pack_seq


@dataclass(frozen=True)
class _FrozenFP8Pack:
    mode: str
    qkvg: FrozenFP8Weight | None = None
    o: FrozenFP8Weight | None = None
    gu: FrozenFP8Weight | None = None
    down: FrozenFP8Weight | None = None
    min_m: int = 2048
    nvfp4_mode: str = "off"
    nvfp4_fwd_mode: str = "off"
    backend: str = ""
    sub_backends: tuple[str, str, str, str] = ("", "", "", "")
    nvfp4_qkvg: PackedNvfp4Weight | None = None
    nvfp4_o: PackedNvfp4Weight | None = None
    nvfp4_gu: PackedNvfp4Weight | None = None
    nvfp4_down: PackedNvfp4Weight | None = None
    nvfp4_fwd_gu: PackedNvfp4Weight | None = None
    nvfp4_fwd_down: PackedNvfp4Weight | None = None
    reconstruct_bwd: bool = False
    mxfp8_w_aug: bool = False
    nvfp4_w_aug: bool = False
    nvfp4_w_bwd_aug: bool = False
    fp8_w_bwd_aug: bool = False
    pack_gen: int = field(default_factory=_next_fp8_pack_gen)
    # A graph key can outlive this pack; keep a unique token without pinning its weights.
    graph_token: object = field(default_factory=object, init=False, compare=False, repr=False)


_mxfp8_w_aug_plan_cache: dict[tuple, tuple[list, list, list, list]] = {}
_mxfp8_w_aug_sync_stamp: dict[tuple, tuple] = {}
_mxfp8_w_aug_fast_cache: dict[tuple[int, int, int], tuple] = {}


def _mxfp8_aug_tail(fp8: _FrozenFP8Pack | None, slot: str, rows: int) -> int:
    if fp8 is None or fp8.mode != "all" or not fp8.mxfp8_w_aug or rows < fp8.min_m:
        return 0
    w_fp8 = getattr(fp8, slot, None)
    if w_fp8 is None or w_fp8.backend != "mxfp8" or w_fp8.data_nt is None or w_fp8.k_aug_tail <= 0:
        return 0
    return w_fp8.k_aug_tail


def _nvfp4_aug_tail(fp8: _FrozenFP8Pack | None, slot: str, rows: int) -> int:
    if fp8 is None or fp8.mode != "all" or not fp8.nvfp4_w_aug or rows < fp8.min_m:
        return 0
    entry = fp8.nvfp4_fwd_gu if slot == "gu" else (fp8.nvfp4_fwd_down if slot == "down" else None)
    if entry is None or entry.k_aug_tail <= 0:
        return 0
    return entry.k_aug_tail


def _nvfp4_w_aug_slot_tail(
    w: torch.Tensor,
    b_mats: tuple[torch.Tensor, ...],
    *,
    enabled: bool,
) -> int:
    """Return 64-aligned NVFP4 W_aug tail width (``64``..``256``) for ``w`` + ``b_mats``, else ``0``."""
    if not enabled or not w.is_cuda or w.dtype != torch.bfloat16:
        return 0
    n, k = w.shape
    if n < 16 or k < 64 or (n % 16 != 0) or (k % 64 != 0):
        return 0
    r_total = 0
    for b in b_mats:
        if (
            b.device != w.device
            or b.dtype != torch.bfloat16
            or b.ndim != 2
            or b.shape[1] <= 0
            or not b.is_contiguous()
        ):
            return 0
        r_total += int(b.shape[1])
    if r_total <= 0:
        return 0
    r_pad = ((r_total + 63) // 64) * 64
    return r_pad if r_pad <= 256 else 0


def _nvfp4_bwd_aug_slot_tail(
    w_kn: torch.Tensor,
    b_mats: tuple[torch.Tensor, ...],
    *,
    enabled: bool,
) -> int:
    """Return 128-aligned NVFP4 backward W_bwd_aug N-tail (``128`` or ``256``) for ``w_kn`` + ``b_mats``, else ``0``."""
    if not enabled or not w_kn.is_cuda or w_kn.dtype != torch.bfloat16:
        return 0
    k_dim, n_base = w_kn.shape
    if k_dim < 64 or n_base < 128 or (k_dim % 64 != 0) or (n_base % 128 != 0):
        return 0
    r_total = 0
    for b in b_mats:
        if (
            b.device != w_kn.device
            or b.dtype != torch.bfloat16
            or b.ndim != 2
            or b.shape[0] <= 0
            or (b.shape[0] % 64 != 0)
            or b.shape[1] <= 0
            or not b.is_contiguous()
        ):
            return 0
        r_total += int(b.shape[1])
    if r_total <= 0:
        return 0
    r_pad = ((r_total + 127) // 128) * 128
    return r_pad if r_pad <= 256 else 0


def _fp8_bwd_aug_slot_tail(
    w: torch.Tensor,
    b_mats: tuple[torch.Tensor, ...],
    *,
    backend: str,
    enabled: bool,
) -> int:
    """Return 16-aligned Hopper FP8 backward W_bwd_aug row tail (``16``..``256``) for ``w`` + ``b_mats``, else ``0``."""
    if not enabled or backend != "scaled_mm" or not w.is_cuda or w.dtype != torch.bfloat16:
        return 0
    n, k = w.shape
    if n < 16 or k < 16 or (n % 16 != 0) or (k % 16 != 0):
        return 0
    r_total = 0
    for b in b_mats:
        if (
            b.device != w.device
            or b.dtype != torch.bfloat16
            or b.ndim != 2
            or b.shape[0] <= 0
            or b.shape[1] <= 0
            or not b.is_contiguous()
        ):
            return 0
        r_total += int(b.shape[1])
    if r_total <= 0:
        return 0
    r_pad = ((r_total + 15) // 16) * 16
    return r_pad if r_pad <= 256 else 0


def _mxfp8_w_aug_slot_tail(
    w: torch.Tensor,
    b_mats: tuple[torch.Tensor, ...],
    *,
    backend: str,
    enabled: bool,
) -> int:
    """Return 128-aligned MXFP8 W_aug tail width (``128`` or ``256``) for ``w`` + ``b_mats``, else ``0``."""
    if not enabled or backend != "mxfp8" or not w.is_cuda or w.dtype != torch.bfloat16:
        return 0
    n, k = w.shape
    if n < 128 or k < 128 or (n % 128 != 0) or (k % 128 != 0):
        return 0
    r_total = 0
    for b in b_mats:
        if (
            b.device != w.device
            or b.dtype != torch.bfloat16
            or b.ndim != 2
            or b.shape[1] <= 0
            or not b.is_contiguous()
        ):
            return 0
        r_total += int(b.shape[1])
    if r_total <= 0:
        return 0
    r_pad = ((r_total + 127) // 128) * 128
    return r_pad if r_pad <= 256 else 0


def _concat_contiguous_h(*hs: torch.Tensor) -> torch.Tensor:
    """Zero-copy contiguous view of adjacent LoRA-A activation slices, falling back to ``torch.cat``."""
    if len(hs) == 1:
        return hs[0]
    h0 = hs[0]
    rows = h0.shape[0]
    stride0 = h0.stride(0)
    ptr0 = h0.untyped_storage().data_ptr()
    off = h0.storage_offset()
    total_r = 0
    ok = h0.stride(1) == 1
    for h in hs:
        if (
            not ok
            or h.untyped_storage().data_ptr() != ptr0
            or h.storage_offset() != off + total_r
            or h.stride(0) != stride0
            or h.stride(1) != 1
        ):
            ok = False
            break
        total_r += h.shape[1]
    if ok and stride0 >= total_r:
        return h0.as_strided((rows, total_r), (stride0, 1), storage_offset=off)
    return torch.cat(hs, dim=1)


def _sync_mxfp8_w_aug_packs(bindings: list[_LayerBinding] | tuple[_LayerBinding, ...]) -> None:
    """Refresh disjoint MXFP8/NVFP4 forward and NVFP4/Hopper-FP8 backward LoRA-B borders in batched Triton launches."""
    if not bindings:
        return
    if not any(
        b.fp8 is not None
        and (b.fp8.mxfp8_w_aug or b.fp8.nvfp4_w_aug or b.fp8.nvfp4_w_bwd_aug or b.fp8.fp8_w_bwd_aug)
        for b in bindings
    ):
        return
    b0 = bindings[0]
    b_last = bindings[-1]
    cur_epoch = lora_optim_epoch()
    fast_key = (
        b0.fp8.pack_gen if b0.fp8 is not None else -1,
        b_last.fp8.pack_gen if b_last.fp8 is not None else -1,
        len(bindings),
    )
    fast_hit = _mxfp8_w_aug_fast_cache.get(fast_key)
    if fast_hit is not None:
        fp8_lc_ids, saved_ptrs, saved_scalings, plan_quad, last_state = fast_hit
        if all(
            (
                (b.fp8.pack_gen, b.fp8.mxfp8_w_aug, b.fp8.nvfp4_w_aug, b.fp8.nvfp4_w_bwd_aug, b.fp8.fp8_w_bwd_aug)
                if b.fp8 is not None
                else (-1, False, False, False, False),
                id(b.lora_cache),
            )
            == ids
            for b, ids in zip(bindings, fp8_lc_ids, strict=True)
        ):
            cur_ptrs = tuple(
                t.data_ptr()
                for b in bindings
                for t in (
                    b.lora_cache.b_g,
                    b.lora_cache.b_u,
                    b.lora_cache.b_d,
                    b.lora_cache.b_o,
                    b.lora_cache.b_q,
                    b.lora_cache.b_k,
                    b.lora_cache.b_v,
                )
            )
            cur_scalings = tuple(
                float(s)
                for b in bindings
                for s in (
                    b.lora_g.scaling,
                    b.lora_u.scaling,
                    b.lora_d.scaling,
                    b.lora_o.scaling,
                    b.lora_q.scaling,
                    b.lora_k.scaling,
                    b.lora_v.scaling,
                )
            )
            if cur_ptrs == saved_ptrs and cur_scalings == saved_scalings:
                cur_vers = tuple(
                    (_tensor_version_safe(p), _tensor_version_safe(t))
                    for b in bindings
                    for p, t in (
                        (b.lora_g.b, b.lora_cache.b_g),
                        (b.lora_u.b, b.lora_cache.b_u),
                        (b.lora_d.b, b.lora_cache.b_d),
                        (b.lora_o.b, b.lora_cache.b_o),
                        (b.lora_q.b, b.lora_cache.b_q),
                        (b.lora_k.b, b.lora_cache.b_k),
                        (b.lora_v.b, b.lora_cache.b_v),
                    )
                )
                cur_state = (cur_epoch, cur_vers)
                if cur_state == last_state[0]:
                    return
                mxfp8_plan, nvfp4_plan, nvfp4_bwd_plan, hopper_bwd_plan = plan_quad
                for sub_rows, k_base, r_pad, sp, qp, sfp, ro, co, rl, sc in mxfp8_plan:
                    batched_pack_mxfp8_lora_b(sp, qp, sfp, ro, co, rl, sc, sub_rows=sub_rows, k_base=k_base, r_pad=r_pad)
                for sub_rows, k_base, r_pad, sp, qp, sfp, sgp, ro, co, rl, sc in nvfp4_plan:
                    batched_pack_nvfp4_lora_b(
                        sp, qp, sfp, sgp, ro, co, rl, sc, sub_rows=sub_rows, k_base=k_base, r_pad=r_pad
                    )
                for k_sub, k_total, max_r, sp, qp, sfp, sgp, ro, co, rl, sc in nvfp4_bwd_plan:
                    batched_pack_nvfp4_bwd_lora_b(
                        sp, qp, sfp, sgp, ro, co, rl, sc, k_sub=k_sub, k_total=k_total, max_r=max_r
                    )
                for n_sub, n_total, max_r, sp, qp, sfp, ro, sfo, co, rl, sc in hopper_bwd_plan:
                    batched_pack_hopper_fp8_bwd_lora_b(
                        sp, qp, sfp, ro, sfo, co, rl, sc, n_sub=n_sub, n_total=n_total, max_r=max_r
                    )
                last_state[0] = cur_state
                return
    dev: torch.device | None = None
    pack_key_parts: list[int] = []
    ver_parts: list = [cur_epoch]
    groups: dict[tuple[int, int, int], list[tuple[int, int, int, int, int, int, float]]] = {}
    nvfp4_groups: dict[tuple[int, int, int], list[tuple[int, int, int, int, int, int, int, float]]] = {}
    nvfp4_bwd_groups: dict[tuple[int, int], list[tuple[int, int, int, int, int, int, int, float]]] = {}
    hopper_bwd_groups: dict[tuple[int, int], list[tuple[int, int, int, int, int, int, int, float]]] = {}
    for b in bindings:
        fp8 = b.fp8
        if fp8 is None or not (fp8.mxfp8_w_aug or fp8.nvfp4_w_aug or fp8.nvfp4_w_bwd_aug or fp8.fp8_w_bwd_aug):
            continue
        pack_key_parts.append(fp8.pack_gen)
        lc = b.lora_cache
        q_cols = b.n_q_heads * b.head_dim
        k_cols = b.n_kv_heads * b.head_dim
        inter = b.inter_dim
        if fp8.gu is not None and fp8.gu.k_aug_tail > 0 and fp8.gu.data_nt is not None and fp8.gu.sf_nt is not None:
            wf = fp8.gu
            dev = wf.data_nt.device
            r_g = int(lc.b_g.shape[1])
            r_u = int(lc.b_u.shape[1])
            q_p = wf.data_nt.data_ptr()
            sf_p = wf.sf_nt.data_ptr()
            bg_p, bu_p = lc.b_g.data_ptr(), lc.b_u.data_ptr()
            sg, su = float(b.lora_g.scaling), float(b.lora_u.scaling)
            pack_key_parts.extend((q_p, sf_p))
            ver_parts.extend(
                (
                    bg_p,
                    _tensor_version_safe(b.lora_g.b),
                    _tensor_version_safe(lc.b_g),
                    sg,
                    bu_p,
                    _tensor_version_safe(b.lora_u.b),
                    _tensor_version_safe(lc.b_u),
                    su,
                )
            )
            grp = groups.setdefault((inter, wf.k, wf.k_aug_tail), [])
            grp.append((bg_p, q_p, sf_p, 0, 0, r_g, sg))
            grp.append((bu_p, q_p, sf_p, inter, r_g, r_u, su))
        if fp8.nvfp4_fwd_gu is not None and fp8.nvfp4_fwd_gu.k_aug_tail > 0:
            nf = fp8.nvfp4_fwd_gu
            dev = nf.q_data.device
            r_g = int(lc.b_g.shape[1])
            r_u = int(lc.b_u.shape[1])
            q_p = nf.q_data.data_ptr()
            sf_p = nf.scales.data_ptr()
            sg_p = nf.global_scale.data_ptr()
            bg_p, bu_p = lc.b_g.data_ptr(), lc.b_u.data_ptr()
            sg, su = float(b.lora_g.scaling) * NVFP4_W_AUG_GAUGE, float(b.lora_u.scaling) * NVFP4_W_AUG_GAUGE
            pack_key_parts.extend((q_p, sf_p, sg_p))
            ver_parts.extend(
                (
                    bg_p,
                    _tensor_version_safe(b.lora_g.b),
                    _tensor_version_safe(lc.b_g),
                    sg,
                    bu_p,
                    _tensor_version_safe(b.lora_u.b),
                    _tensor_version_safe(lc.b_u),
                    su,
                )
            )
            ngrp = nvfp4_groups.setdefault((inter, nf.k_dim, nf.k_aug_tail), [])
            ngrp.append((bg_p, q_p, sf_p, sg_p, 0, 0, r_g, sg))
            ngrp.append((bu_p, q_p, sf_p, sg_p, inter, r_g, r_u, su))
        if (
            fp8.down is not None
            and fp8.down.k_aug_tail > 0
            and fp8.down.data_nt is not None
            and fp8.down.sf_nt is not None
        ):
            wf = fp8.down
            dev = wf.data_nt.device
            r_d = int(lc.b_d.shape[1])
            q_p = wf.data_nt.data_ptr()
            sf_p = wf.sf_nt.data_ptr()
            bd_p, sd = lc.b_d.data_ptr(), float(b.lora_d.scaling)
            pack_key_parts.extend((q_p, sf_p))
            ver_parts.extend((bd_p, _tensor_version_safe(b.lora_d.b), _tensor_version_safe(lc.b_d), sd))
            groups.setdefault((wf.n, wf.k, wf.k_aug_tail), []).append((bd_p, q_p, sf_p, 0, 0, r_d, sd))
        if fp8.nvfp4_fwd_down is not None and fp8.nvfp4_fwd_down.k_aug_tail > 0:
            nf = fp8.nvfp4_fwd_down
            dev = nf.q_data.device
            r_d = int(lc.b_d.shape[1])
            q_p = nf.q_data.data_ptr()
            sf_p = nf.scales.data_ptr()
            sg_p = nf.global_scale.data_ptr()
            bd_p, sd = lc.b_d.data_ptr(), float(b.lora_d.scaling) * NVFP4_W_AUG_GAUGE
            pack_key_parts.extend((q_p, sf_p, sg_p))
            ver_parts.extend((bd_p, _tensor_version_safe(b.lora_d.b), _tensor_version_safe(lc.b_d), sd))
            nvfp4_groups.setdefault((nf.n_dim, nf.k_dim, nf.k_aug_tail), []).append(
                (bd_p, q_p, sf_p, sg_p, 0, 0, r_d, sd)
            )
        if fp8.o is not None and fp8.o.k_aug_tail > 0 and fp8.o.data_nt is not None and fp8.o.sf_nt is not None:
            wf = fp8.o
            dev = wf.data_nt.device
            r_o = int(lc.b_o.shape[1])
            q_p = wf.data_nt.data_ptr()
            sf_p = wf.sf_nt.data_ptr()
            bo_p, so = lc.b_o.data_ptr(), float(b.lora_o.scaling)
            pack_key_parts.extend((q_p, sf_p))
            ver_parts.extend((bo_p, _tensor_version_safe(b.lora_o.b), _tensor_version_safe(lc.b_o), so))
            groups.setdefault((wf.n, wf.k, wf.k_aug_tail), []).append((bo_p, q_p, sf_p, 0, 0, r_o, so))
        if (
            fp8.qkvg is not None
            and fp8.qkvg.k_aug_tail > 0
            and fp8.qkvg.data_nt is not None
            and fp8.qkvg.sf_nt is not None
        ):
            wf = fp8.qkvg
            dev = wf.data_nt.device
            r_q = int(lc.b_q.shape[1])
            r_k = int(lc.b_k.shape[1])
            r_v = int(lc.b_v.shape[1])
            q_p = wf.data_nt.data_ptr()
            sf_p = wf.sf_nt.data_ptr()
            bq_p, bk_p, bv_p = lc.b_q.data_ptr(), lc.b_k.data_ptr(), lc.b_v.data_ptr()
            sq, sk, sv = float(b.lora_q.scaling), float(b.lora_k.scaling), float(b.lora_v.scaling)
            pack_key_parts.extend((q_p, sf_p))
            ver_parts.extend(
                (
                    bq_p,
                    _tensor_version_safe(b.lora_q.b),
                    _tensor_version_safe(lc.b_q),
                    sq,
                    bk_p,
                    _tensor_version_safe(b.lora_k.b),
                    _tensor_version_safe(lc.b_k),
                    sk,
                    bv_p,
                    _tensor_version_safe(b.lora_v.b),
                    _tensor_version_safe(lc.b_v),
                    sv,
                )
            )
            groups.setdefault((q_cols, wf.k, wf.k_aug_tail), []).append((bq_p, q_p, sf_p, 0, 0, r_q, sq))
            grp_kv = groups.setdefault((k_cols, wf.k, wf.k_aug_tail), [])
            grp_kv.append((bk_p, q_p, sf_p, q_cols, r_q, r_k, sk))
            grp_kv.append((bv_p, q_p, sf_p, q_cols + k_cols, r_q + r_k, r_v, sv))
        if fp8.nvfp4_w_bwd_aug:
            if fp8.nvfp4_gu is not None and fp8.nvfp4_gu.n_aug_tail > 0:
                nf = fp8.nvfp4_gu
                dev = nf.q_data.device
                r_g, r_u = int(lc.b_g.shape[1]), int(lc.b_u.shape[1])
                inter = b.inter_dim
                q_p, sf_p, sg_p = nf.q_data.data_ptr(), nf.scales.data_ptr(), nf.global_scale.data_ptr()
                bg_p, bu_p = lc.b_g.data_ptr(), lc.b_u.data_ptr()
                sg, su = float(b.lora_g.scaling), float(b.lora_u.scaling)
                pack_key_parts.extend((q_p, sf_p, sg_p))
                ver_parts.extend(
                    (
                        bg_p, _tensor_version_safe(b.lora_g.b), _tensor_version_safe(lc.b_g), sg,
                        bu_p, _tensor_version_safe(b.lora_u.b), _tensor_version_safe(lc.b_u), su,
                    )
                )
                bgrp = nvfp4_bwd_groups.setdefault((inter, nf.k_dim), [])
                bgrp.append((bg_p, q_p, sf_p, sg_p, nf.n_base_dim, 0, r_g, sg))
                bgrp.append((bu_p, q_p, sf_p, sg_p, nf.n_base_dim + r_g, inter, r_u, su))
            if fp8.nvfp4_down is not None and fp8.nvfp4_down.n_aug_tail > 0:
                nf = fp8.nvfp4_down
                dev = nf.q_data.device
                r_d = int(lc.b_d.shape[1])
                q_p, sf_p, sg_p = nf.q_data.data_ptr(), nf.scales.data_ptr(), nf.global_scale.data_ptr()
                bd_p, sd = lc.b_d.data_ptr(), float(b.lora_d.scaling)
                pack_key_parts.extend((q_p, sf_p, sg_p))
                ver_parts.extend((bd_p, _tensor_version_safe(b.lora_d.b), _tensor_version_safe(lc.b_d), sd))
                nvfp4_bwd_groups.setdefault((nf.k_dim, nf.k_dim), []).append(
                    (bd_p, q_p, sf_p, sg_p, nf.n_base_dim, 0, r_d, sd)
                )
            if fp8.nvfp4_o is not None and fp8.nvfp4_o.n_aug_tail > 0:
                nf = fp8.nvfp4_o
                dev = nf.q_data.device
                r_o = int(lc.b_o.shape[1])
                q_p, sf_p, sg_p = nf.q_data.data_ptr(), nf.scales.data_ptr(), nf.global_scale.data_ptr()
                bo_p, so = lc.b_o.data_ptr(), float(b.lora_o.scaling)
                pack_key_parts.extend((q_p, sf_p, sg_p))
                ver_parts.extend((bo_p, _tensor_version_safe(b.lora_o.b), _tensor_version_safe(lc.b_o), so))
                nvfp4_bwd_groups.setdefault((nf.k_dim, nf.k_dim), []).append(
                    (bo_p, q_p, sf_p, sg_p, nf.n_base_dim, 0, r_o, so)
                )
            if fp8.nvfp4_qkvg is not None and fp8.nvfp4_qkvg.n_aug_tail > 0:
                nf = fp8.nvfp4_qkvg
                dev = nf.q_data.device
                q_cols = b.n_q_heads * b.head_dim
                k_cols = b.n_kv_heads * b.head_dim
                r_q, r_k, r_v = int(lc.b_q.shape[1]), int(lc.b_k.shape[1]), int(lc.b_v.shape[1])
                q_p, sf_p, sg_p = nf.q_data.data_ptr(), nf.scales.data_ptr(), nf.global_scale.data_ptr()
                bq_p, bk_p, bv_p = lc.b_q.data_ptr(), lc.b_k.data_ptr(), lc.b_v.data_ptr()
                sq, sk, sv = float(b.lora_q.scaling), float(b.lora_k.scaling), float(b.lora_v.scaling)
                pack_key_parts.extend((q_p, sf_p, sg_p))
                ver_parts.extend(
                    (
                        bq_p, _tensor_version_safe(b.lora_q.b), _tensor_version_safe(lc.b_q), sq,
                        bk_p, _tensor_version_safe(b.lora_k.b), _tensor_version_safe(lc.b_k), sk,
                        bv_p, _tensor_version_safe(b.lora_v.b), _tensor_version_safe(lc.b_v), sv,
                    )
                )
                nvfp4_bwd_groups.setdefault((q_cols, nf.k_dim), []).append(
                    (bq_p, q_p, sf_p, sg_p, nf.n_base_dim, 0, r_q, sq)
                )
                bkv = nvfp4_bwd_groups.setdefault((k_cols, nf.k_dim), [])
                bkv.append((bk_p, q_p, sf_p, sg_p, nf.n_base_dim + r_q, q_cols, r_k, sk))
                bkv.append((bv_p, q_p, sf_p, sg_p, nf.n_base_dim + r_q + r_k, q_cols + k_cols, r_v, sv))
        if fp8.fp8_w_bwd_aug:
            if fp8.gu is not None and fp8.gu.n_bwd_aug_tail > 0 and fp8.gu.sf_nn is not None:
                wf = fp8.gu
                dst_q = wf.data_nn if wf.data_nn is not None else wf.bwd_aug_q
                if dst_q is not None:
                    dev = dst_q.device
                    row_base = wf.k if wf.data_nn is not None else 0
                    r_g, r_u = int(lc.b_g.shape[1]), int(lc.b_u.shape[1])
                    q_p, sf_p = dst_q.data_ptr(), wf.sf_nn.data_ptr()
                    bg_p, bu_p = lc.b_g.data_ptr(), lc.b_u.data_ptr()
                    sg, su = float(b.lora_g.scaling), float(b.lora_u.scaling)
                    pack_key_parts.extend((q_p, sf_p))
                    ver_parts.extend(
                        (
                            bg_p, _tensor_version_safe(b.lora_g.b), _tensor_version_safe(lc.b_g), sg,
                            bu_p, _tensor_version_safe(b.lora_u.b), _tensor_version_safe(lc.b_u), su,
                        )
                    )
                    hgrp = hopper_bwd_groups.setdefault((inter, wf.n), [])
                    hgrp.append((bg_p, q_p, sf_p, row_base, wf.k, 0, r_g, sg))
                    hgrp.append((bu_p, q_p, sf_p, row_base + r_g, wf.k + r_g, inter, r_u, su))
            if fp8.down is not None and fp8.down.n_bwd_aug_tail > 0 and fp8.down.sf_nn is not None:
                wf = fp8.down
                dst_q = wf.data_nn if wf.data_nn is not None else wf.bwd_aug_q
                if dst_q is not None:
                    dev = dst_q.device
                    row_base = wf.k if wf.data_nn is not None else 0
                    r_d = int(lc.b_d.shape[1])
                    q_p, sf_p = dst_q.data_ptr(), wf.sf_nn.data_ptr()
                    bd_p, sd = lc.b_d.data_ptr(), float(b.lora_d.scaling)
                    pack_key_parts.extend((q_p, sf_p))
                    ver_parts.extend((bd_p, _tensor_version_safe(b.lora_d.b), _tensor_version_safe(lc.b_d), sd))
                    hopper_bwd_groups.setdefault((wf.n, wf.n), []).append(
                        (bd_p, q_p, sf_p, row_base, wf.k, 0, r_d, sd)
                    )
            if fp8.o is not None and fp8.o.n_bwd_aug_tail > 0 and fp8.o.sf_nn is not None:
                wf = fp8.o
                dst_q = wf.data_nn if wf.data_nn is not None else wf.bwd_aug_q
                if dst_q is not None:
                    dev = dst_q.device
                    row_base = wf.k if wf.data_nn is not None else 0
                    r_o = int(lc.b_o.shape[1])
                    q_p, sf_p = dst_q.data_ptr(), wf.sf_nn.data_ptr()
                    bo_p, so = lc.b_o.data_ptr(), float(b.lora_o.scaling)
                    pack_key_parts.extend((q_p, sf_p))
                    ver_parts.extend((bo_p, _tensor_version_safe(b.lora_o.b), _tensor_version_safe(lc.b_o), so))
                    hopper_bwd_groups.setdefault((wf.n, wf.n), []).append(
                        (bo_p, q_p, sf_p, row_base, wf.k, 0, r_o, so)
                    )
            if fp8.qkvg is not None and fp8.qkvg.n_bwd_aug_tail > 0 and fp8.qkvg.sf_nn is not None:
                wf = fp8.qkvg
                dst_q = wf.data_nn if wf.data_nn is not None else wf.bwd_aug_q
                if dst_q is not None:
                    dev = dst_q.device
                    row_base = wf.k if wf.data_nn is not None else 0
                    r_q, r_k, r_v = int(lc.b_q.shape[1]), int(lc.b_k.shape[1]), int(lc.b_v.shape[1])
                    q_p, sf_p = dst_q.data_ptr(), wf.sf_nn.data_ptr()
                    bq_p, bk_p, bv_p = lc.b_q.data_ptr(), lc.b_k.data_ptr(), lc.b_v.data_ptr()
                    sq, sk, sv = float(b.lora_q.scaling), float(b.lora_k.scaling), float(b.lora_v.scaling)
                    pack_key_parts.extend((q_p, sf_p))
                    ver_parts.extend(
                        (
                            bq_p, _tensor_version_safe(b.lora_q.b), _tensor_version_safe(lc.b_q), sq,
                            bk_p, _tensor_version_safe(b.lora_k.b), _tensor_version_safe(lc.b_k), sk,
                            bv_p, _tensor_version_safe(b.lora_v.b), _tensor_version_safe(lc.b_v), sv,
                        )
                    )
                    hopper_bwd_groups.setdefault((q_cols, wf.n), []).append(
                        (bq_p, q_p, sf_p, row_base, wf.k, 0, r_q, sq)
                    )
                    hkv = hopper_bwd_groups.setdefault((k_cols, wf.n), [])
                    hkv.append((bk_p, q_p, sf_p, row_base + r_q, wf.k + r_q, q_cols, r_k, sk))
                    hkv.append((bv_p, q_p, sf_p, row_base + r_q + r_k, wf.k + r_q + r_k, q_cols + k_cols, r_v, sv))
    if (not groups and not nvfp4_groups and not nvfp4_bwd_groups and not hopper_bwd_groups) or dev is None:
        return
    stamp_key = tuple(pack_key_parts)
    ver_sig = tuple(ver_parts)
    plan_key = (
        dev,
        tuple((gk, tuple(items)) for gk, items in sorted(groups.items())),
        tuple((gk, tuple(items)) for gk, items in sorted(nvfp4_groups.items())),
        tuple((gk, tuple(items)) for gk, items in sorted(nvfp4_bwd_groups.items())),
        tuple((gk, tuple(items)) for gk, items in sorted(hopper_bwd_groups.items())),
    )
    plan_quad = _mxfp8_w_aug_plan_cache.get(plan_key)
    if plan_quad is None:
        mxfp8_plan: list = []
        for (sub_rows, k_base, r_pad), items in sorted(groups.items()):
            mxfp8_plan.append(
                (
                    sub_rows,
                    k_base,
                    r_pad,
                    torch.tensor([it[0] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[1] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[2] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[3] for it in items], device=dev, dtype=torch.int32),
                    torch.tensor([it[4] for it in items], device=dev, dtype=torch.int32),
                    torch.tensor([it[5] for it in items], device=dev, dtype=torch.int32),
                    torch.tensor([it[6] for it in items], device=dev, dtype=torch.float32),
                )
            )
        nvfp4_plan: list = []
        for (sub_rows, k_base, r_pad), items in sorted(nvfp4_groups.items()):
            nvfp4_plan.append(
                (
                    sub_rows,
                    k_base,
                    r_pad,
                    torch.tensor([it[0] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[1] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[2] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[3] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[4] for it in items], device=dev, dtype=torch.int32),
                    torch.tensor([it[5] for it in items], device=dev, dtype=torch.int32),
                    torch.tensor([it[6] for it in items], device=dev, dtype=torch.int32),
                    torch.tensor([it[7] for it in items], device=dev, dtype=torch.float32),
                )
            )
        nvfp4_bwd_plan: list = []
        for (k_sub, k_total), items in sorted(nvfp4_bwd_groups.items()):
            max_r = max(it[6] for it in items)
            nvfp4_bwd_plan.append(
                (
                    k_sub,
                    k_total,
                    max_r,
                    torch.tensor([it[0] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[1] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[2] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[3] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[4] for it in items], device=dev, dtype=torch.int32),
                    torch.tensor([it[5] for it in items], device=dev, dtype=torch.int32),
                    torch.tensor([it[6] for it in items], device=dev, dtype=torch.int32),
                    torch.tensor([it[7] for it in items], device=dev, dtype=torch.float32),
                )
            )
        hopper_bwd_plan: list = []
        for (n_sub, n_total), items in sorted(hopper_bwd_groups.items()):
            max_r = max(it[6] for it in items)
            hopper_bwd_plan.append(
                (
                    n_sub,
                    n_total,
                    max_r,
                    torch.tensor([it[0] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[1] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[2] for it in items], device=dev, dtype=torch.int64),
                    torch.tensor([it[3] for it in items], device=dev, dtype=torch.int32),
                    torch.tensor([it[4] for it in items], device=dev, dtype=torch.int32),
                    torch.tensor([it[5] for it in items], device=dev, dtype=torch.int32),
                    torch.tensor([it[6] for it in items], device=dev, dtype=torch.int32),
                    torch.tensor([it[7] for it in items], device=dev, dtype=torch.float32),
                )
            )
        plan_quad = (mxfp8_plan, nvfp4_plan, nvfp4_bwd_plan, hopper_bwd_plan)
        if len(_mxfp8_w_aug_plan_cache) >= 8:
            _mxfp8_w_aug_plan_cache.clear()
        _mxfp8_w_aug_plan_cache[plan_key] = plan_quad
    if _mxfp8_w_aug_sync_stamp.get(stamp_key) != ver_sig:
        mxfp8_plan, nvfp4_plan, nvfp4_bwd_plan, hopper_bwd_plan = plan_quad
        for sub_rows, k_base, r_pad, sp, qp, sfp, ro, co, rl, sc in mxfp8_plan:
            batched_pack_mxfp8_lora_b(sp, qp, sfp, ro, co, rl, sc, sub_rows=sub_rows, k_base=k_base, r_pad=r_pad)
        for sub_rows, k_base, r_pad, sp, qp, sfp, sgp, ro, co, rl, sc in nvfp4_plan:
            batched_pack_nvfp4_lora_b(
                sp, qp, sfp, sgp, ro, co, rl, sc, sub_rows=sub_rows, k_base=k_base, r_pad=r_pad
            )
        for k_sub, k_total, max_r, sp, qp, sfp, sgp, ro, co, rl, sc in nvfp4_bwd_plan:
            batched_pack_nvfp4_bwd_lora_b(
                sp, qp, sfp, sgp, ro, co, rl, sc, k_sub=k_sub, k_total=k_total, max_r=max_r
            )
        for n_sub, n_total, max_r, sp, qp, sfp, ro, sfo, co, rl, sc in hopper_bwd_plan:
            batched_pack_hopper_fp8_bwd_lora_b(
                sp, qp, sfp, ro, sfo, co, rl, sc, n_sub=n_sub, n_total=n_total, max_r=max_r
            )
        if len(_mxfp8_w_aug_sync_stamp) >= 8:
            _mxfp8_w_aug_sync_stamp.clear()
        _mxfp8_w_aug_sync_stamp[stamp_key] = ver_sig
    if len(_mxfp8_w_aug_fast_cache) >= 8:
        _mxfp8_w_aug_fast_cache.clear()
    saved_ptrs_new = tuple(
        t.data_ptr()
        for b in bindings
        for t in (
            b.lora_cache.b_g,
            b.lora_cache.b_u,
            b.lora_cache.b_d,
            b.lora_cache.b_o,
            b.lora_cache.b_q,
            b.lora_cache.b_k,
            b.lora_cache.b_v,
        )
    )
    saved_vers_new = tuple(
        (_tensor_version_safe(p), _tensor_version_safe(t))
        for b in bindings
        for p, t in (
            (b.lora_g.b, b.lora_cache.b_g),
            (b.lora_u.b, b.lora_cache.b_u),
            (b.lora_d.b, b.lora_cache.b_d),
            (b.lora_o.b, b.lora_cache.b_o),
            (b.lora_q.b, b.lora_cache.b_q),
            (b.lora_k.b, b.lora_cache.b_k),
            (b.lora_v.b, b.lora_cache.b_v),
        )
    )
    saved_scalings_new = tuple(
        float(s)
        for b in bindings
        for s in (
            b.lora_g.scaling,
            b.lora_u.scaling,
            b.lora_d.scaling,
            b.lora_o.scaling,
            b.lora_q.scaling,
            b.lora_k.scaling,
            b.lora_v.scaling,
        )
    )
    _mxfp8_w_aug_fast_cache[fast_key] = (
        tuple(
            (
                (b.fp8.pack_gen, b.fp8.mxfp8_w_aug, b.fp8.nvfp4_w_aug, b.fp8.nvfp4_w_bwd_aug, b.fp8.fp8_w_bwd_aug)
                if b.fp8 is not None
                else (-1, False, False, False, False),
                id(b.lora_cache),
            )
            for b in bindings
        ),
        saved_ptrs_new,
        saved_scalings_new,
        plan_quad,
        [(cur_epoch, saved_vers_new)],
    )


def _base_mm_nt(
    x: torch.Tensor,
    w: torch.Tensor,
    fp8: _FrozenFP8Pack | None,
    slot: str,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if fp8 is not None and fp8.mode == "all":
        if slot == "gu" and fp8.nvfp4_fwd_gu is not None:
            if x.shape[0] >= fp8.min_m or w.numel() == 0:
                return nvfp4_frozen_fwd_mm(x, fp8.nvfp4_fwd_gu, out=out)
            return torch.mm(x, w.t(), out=out) if out is not None else torch.mm(x, w.t())
        if slot == "down" and fp8.nvfp4_fwd_down is not None:
            if x.shape[0] >= fp8.min_m or w.numel() == 0:
                return nvfp4_frozen_fwd_mm(x, fp8.nvfp4_fwd_down, out=out)
            return torch.mm(x, w.t(), out=out) if out is not None else torch.mm(x, w.t())
        return frozen_fp8_mm_nt(x, getattr(fp8, slot), w, out=out, min_m=fp8.min_m)
    return torch.mm(x, w.t(), out=out) if out is not None else torch.mm(x, w.t())


def _binding_nvfp4_bwd_mode(binding: _LayerBinding) -> str:
    if binding.fp8 is not None:
        return binding.fp8.nvfp4_mode
    return nvfp4_bwd_mode() if binding.nvfp4_bwd_mode is None else binding.nvfp4_bwd_mode


def _nvfp4_bwd_uses_for(binding: _LayerBinding, slot: str, device: torch.device) -> bool:
    return nvfp4_bwd_uses(slot, device, mode_override=_binding_nvfp4_bwd_mode(binding))


def _base_mm_nn(
    dy: torch.Tensor,
    w: torch.Tensor,
    fp8: _FrozenFP8Pack | None,
    slot: str,
    *,
    nvfp4_mode: str | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    eff_nvfp4 = (
        fp8.nvfp4_mode
        if fp8 is not None
        else (nvfp4_bwd_mode() if nvfp4_mode is None else nvfp4_mode)
    )
    if nvfp4_bwd_uses(slot, dy.device, mode_override=eff_nvfp4):
        packed = getattr(fp8, f"nvfp4_{slot}") if fp8 is not None else None
        if packed is not None and packed.n_aug_tail > 0:
            res = nvfp4_frozen_bwd_mm(
                dy, w, role=slot, packed=packed, mode_override=eff_nvfp4, out=None
            )[:, : packed.n_base_dim]
            if out is not None:
                out.copy_(res)
                return out
            return res
        return nvfp4_frozen_bwd_mm(dy, w, role=slot, packed=packed, mode_override=eff_nvfp4, out=out)
    if fp8 is not None:
        return frozen_fp8_mm_nn(dy, getattr(fp8, slot), w, out=out, min_m=fp8.min_m)
    return torch.mm(dy, w, out=out) if out is not None else torch.mm(dy, w)


def _nvfp4_bwd_aug_entry(fp8: _FrozenFP8Pack | None, slot: str, device: torch.device) -> PackedNvfp4Weight | None:
    if fp8 is None or not fp8.nvfp4_w_bwd_aug or not nvfp4_bwd_uses(slot, device, mode_override=fp8.nvfp4_mode):
        return None
    entry = getattr(fp8, f"nvfp4_{slot}", None)
    return entry if (entry is not None and entry.n_aug_tail > 0) else None


def _fp8_bwd_aug_entry(fp8: _FrozenFP8Pack | None, slot: str) -> FrozenFP8Weight | None:
    if fp8 is None or not fp8.fp8_w_bwd_aug or fp8.backend != "scaled_mm":
        return None
    wf = getattr(fp8, slot, None)
    if wf is None or wf.backend != "scaled_mm" or wf.n_bwd_aug_tail <= 0 or not wf.has_bwd():
        return None
    return wf if (wf.data_nn is not None or wf.bwd_aug_q is not None) else None


def _restore_layer_bf16_shadow(layer: nn.Module, *, keep_binding: bool = False) -> bool:
    """Restore any CPU-shadowed frozen BF16 base storages back to GPU in place."""
    shadow = getattr(layer, _FP8_SHADOW_ATTR, None)
    if shadow is None:
        return False
    # Release cached GPU FP8/NVFP4 weights before regrowing BF16 storages so restore never peaks at lowp + BF16.
    clear_lowp_head_cache()
    discard_nvfp4_weights(st for st, *_ in shadow)
    release_frozen_fp8_scratch()
    setattr(layer, _FP8_PACK_ATTR, None)
    setattr(layer, _FP8_BOUND_ATTR, None)
    for st, nbytes, cpu_buf, dev in shadow:
        if st.nbytes() == 0:
            st.resize_(nbytes)
            torch.tensor([], dtype=torch.uint8, device=dev).set_(st, 0, (nbytes,)).copy_(cpu_buf)
    setattr(layer, _FP8_SHADOW_ATTR, None)
    setattr(layer, _FP8_SHADOW_VIEWS_ATTR, None)
    if not keep_binding:
        setattr(layer, _BINDING_CACHE_ATTR, None)
    return True


def _restore_all_bf16_shadows(layers) -> bool:
    """Release all cached low-precision layer packs across ``layers`` before regrowing shadowed BF16 storages."""
    shadowed = [lyr for lyr in layers if getattr(lyr, _FP8_SHADOW_ATTR, None) is not None]
    if not shadowed:
        return False
    clear_lowp_head_cache()
    clear_nvfp4_bwd_cache()
    release_frozen_fp8_scratch()
    for lyr in shadowed:
        setattr(lyr, _FP8_PACK_ATTR, None)
        setattr(lyr, _FP8_BOUND_ATTR, None)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for lyr in shadowed:
        _restore_layer_bf16_shadow(lyr)
    return True


def _serve_shadow_state_dict_post_hook(
    module: nn.Module, destination: dict, prefix: str, _local_metadata: dict
) -> None:
    """Serve CPU shadow views on ``state_dict()`` with zero GPU restore; restore peak-safely only for ``keep_vars``."""
    shadow_views = getattr(module, _FP8_SHADOW_VIEWS_ATTR, None)
    if not shadow_views:
        return
    for rel_key, _ in shadow_views:
        val = destination.get(prefix + rel_key)
        if isinstance(val, nn.Parameter) and val.untyped_storage().nbytes() == 0:
            _restore_layer_bf16_shadow(module)
            return
    for rel_key, cpu_view in shadow_views:
        full_key = prefix + rel_key
        val = destination.get(full_key)
        if torch.is_tensor(val) and val.untyped_storage().nbytes() == 0:
            destination[full_key] = cpu_view


def _restore_shadow_load_state_dict_pre_hook(
    module: nn.Module, state_dict: dict, prefix: str, *_args, **_kwargs
) -> None:
    shadow_views = getattr(module, _FP8_SHADOW_VIEWS_ATTR, None)
    if not shadow_views:
        return
    if any((prefix + rel_key) in state_dict for rel_key, _ in shadow_views):
        _restore_layer_bf16_shadow(module)


def _wrap_shadow_merge_restore(layer: nn.Module) -> None:
    """Ensure direct ``merge_adapter()`` / ``merge_and_unload()`` restores shadowed base storages peak-safely first."""
    attn, mlp = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
    projs = []
    if attn is not None:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = getattr(attn, name, None)
            if proj is not None and callable(getattr(proj, "merge", None)):
                projs.append(proj)
    if mlp is not None:
        for name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(mlp, name, None)
            if proj is not None and callable(getattr(proj, "merge", None)):
                projs.append(proj)
    for proj in projs:
        if getattr(proj, _FP8_MERGE_HOOK_ATTR, False):
            continue
        orig_merge = proj.merge

        @functools.wraps(orig_merge)
        def _merge_with_restore(*args, _layer=layer, _orig=orig_merge, **kwargs):
            _restore_layer_bf16_shadow(_layer)
            return _orig(*args, **kwargs)

        proj.merge = _merge_with_restore
        setattr(proj, _FP8_MERGE_HOOK_ATTR, True)


def _offload_layer_bf16_shadow(layer: nn.Module, binding: _LayerBinding) -> bool:
    """Back up the 4 frozen BF16 base storages to CPU once and release GPU bytes while cached FP8 weights serve."""
    if getattr(layer, _FP8_SHADOW_ATTR, None) is not None:
        return False
    if not getattr(layer, _FP8_SHADOW_HOOK_ATTR, False):
        layer.register_state_dict_post_hook(_serve_shadow_state_dict_post_hook)
        layer.register_load_state_dict_pre_hook(_restore_shadow_load_state_dict_pre_hook)
        setattr(layer, _FP8_SHADOW_HOOK_ATTR, True)
    _wrap_shadow_merge_restore(layer)
    ptr_to_cpu: dict[int, torch.Tensor] = {}
    entries = []
    for w in (binding.w_qkvg, binding.w_o, binding.w_gu, binding.w_down):
        st = w.untyped_storage()
        ptr = st.data_ptr()
        nbytes = st.nbytes()
        if ptr == 0 or nbytes == 0 or ptr in ptr_to_cpu:
            continue
        cpu_buf = torch.empty(nbytes, dtype=torch.uint8)
        cpu_buf.copy_(torch.tensor([], dtype=torch.uint8, device=w.device).set_(st, 0, (nbytes,)))
        ptr_to_cpu[ptr] = cpu_buf
        entries.append((st, nbytes, cpu_buf, w.device))
    if not entries:
        return False
    shadow_views: list[tuple[str, torch.Tensor]] = []
    for rel_key, param in layer.named_parameters(remove_duplicate=False):
        cpu_buf = ptr_to_cpu.get(param.untyped_storage().data_ptr())
        if cpu_buf is not None:
            cpu_view = torch.tensor([], dtype=param.dtype, device="cpu").set_(
                cpu_buf.untyped_storage(), param.storage_offset(), param.shape, param.stride()
            )
            shadow_views.append((rel_key, cpu_view))
    for st, _, _, _ in entries:
        st.resize_(0)
    setattr(layer, _FP8_SHADOW_ATTR, entries)
    setattr(layer, _FP8_SHADOW_VIEWS_ATTR, shadow_views)
    return True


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
    fp8: _FrozenFP8Pack | None = None
    nvfp4_bwd_mode: str | None = None


def _layer_base_sources(layer: nn.Module) -> tuple[tuple[torch.Tensor, ...], ...]:
    attn, mlp = layer.self_attn, layer.mlp
    return (
        (
            attn.q_proj.base_layer.weight,
            attn.k_proj.base_layer.weight,
            attn.v_proj.base_layer.weight,
            attn.gate_proj.weight,
        ),
        (attn.o_proj.base_layer.weight,),
        (mlp.gate_proj.base_layer.weight, mlp.up_proj.base_layer.weight),
        (mlp.down_proj.base_layer.weight,),
    )


def _existing_mxfp8_pack_mode(layers) -> str | None:
    """Return cached pack mode when layers already hold full-MXFP8 packs (Rule 3(b) R19 sticky guard)."""
    for lyr in layers[:1]:
        cached = getattr(lyr, _FP8_PACK_ATTR, None)
        if (
            cached is not None
            and cached[1].backend == "mxfp8"
            and cached[1].sub_backends == ("mxfp8", "mxfp8", "mxfp8", "mxfp8")
        ):
            return cached[1].mode
    return None


def _use_1k_deepgemm_sub_backend(
    layers,
    *,
    backend: str,
    mode: str,
    tokens: int,
    device: torch.device,
) -> bool:
    """Return True to route 1k o/down to DeepGEMM unless layers already hold full-MXFP8 packs (Rule 3(b) R19)."""
    return should_use_1k_deepgemm_sub(
        backend=backend,
        tokens=tokens,
        backend_pref=frozen_fp8_backend_pref(),
        deepgemm_available=frozen_fp8_deepgemm_available(device),
        has_existing_mxfp8_pack=(_existing_mxfp8_pack_mode(layers) == mode),
    )


_NVFP4_FWD_MIN_TOKENS = NVFP4_FWD_MIN_TOKENS


def _existing_nvfp4_fwd_mode(layers) -> str | None:
    """Return cached forward NVFP4 mode if layer 0 already holds an active forward NVFP4 pack."""
    first_cached = getattr(layers[0], _FP8_PACK_ATTR, None) if layers else None
    if first_cached is not None and first_cached[1].nvfp4_fwd_mode != "off":
        return first_cached[1].nvfp4_fwd_mode
    return None


def _resolve_effective_nvfp4_fwd_mode(
    layers,
    *,
    fp8_mode: str,
    tokens: int,
    device: torch.device,
) -> str:
    """Resolve effective forward NVFP4 mode with 16-alignment and small-batch sticky R19 guard."""
    if not nvfp4_fwd_enabled(device):
        return "off"
    return resolve_effective_nvfp4_fwd_mode(
        requested_mode=nvfp4_fwd_mode(),
        fp8_mode=fp8_mode,
        nvfp4_supported=True,
        tokens=tokens,
        tile_rows=_MLP_TILE_TOKENS,
        existing_nvfp4_fwd_mode=_existing_nvfp4_fwd_mode(layers),
    )


def _attach_frozen_fp8_packs(
    layers,
    bindings: list[_LayerBinding],
    *,
    mode: str,
    tokens: int,
    device: torch.device,
    plan: ResolvedPrecisionPlan | None = None,
) -> list[_LayerBinding]:
    """Resolve dual-side versioned FP8 frozen-base packs (cached or 0-GiB streamed) across all decoder layers."""
    if plan is None:
        single_gpu = get_global_world_size() == 1
        auto_min_m = 1024 if (static_decoder_graph_enabled() and single_gpu) else 2048
        plan = resolve_precision_plan(
            device,
            tokens=tokens,
            auto_min_m=auto_min_m,
            existing_mxfp8_pack_mode=_existing_mxfp8_pack_mode(layers),
            existing_nvfp4_fwd_mode=_existing_nvfp4_fwd_mode(layers),
            tile_rows=_MLP_TILE_TOKENS,
            ce_pref=fused_ce_lowp_mode(),
            model_qualified=True,
            single_gpu=single_gpu,
            fp8_backend_override=frozen_fp8_backend(device) if mode != "off" else None,
        )
    eff_mode = plan.fp8_mode if mode != "off" else "off"
    backend = plan.fp8_backend if eff_mode != "off" else None
    min_m = plan.fp8_min_m
    if eff_mode == "off" or backend is None or tokens < min_m:
        if _restore_all_bf16_shadows(layers):
            torch.cuda.empty_cache()
        return bindings
    use_cached = (eff_mode == "all") or (tokens <= 8192)
    tail_rows = tokens % _MLP_TILE_TOKENS
    nvfp4_mode = plan.nvfp4_mode
    nvfp4_fwd = plan.nvfp4_fwd_mode if eff_mode == "all" else "off"
    align16_required = (backend == "scaled_mm") or (nvfp4_mode != "off") or (nvfp4_fwd != "off")
    align_safe = (not align16_required) or ((tokens % 16 == 0) and (tail_rows % 16 == 0))
    offload_base = (
        eff_mode == "all"
        and use_cached
        and tokens >= min_m
        and align_safe
        and get_global_world_size() == 1
        and env_flag("HALO_MUSE_GLIMMER_FROZEN_FP8_OFFLOAD_BASE", True)
    )
    if not offload_base and _restore_all_bf16_shadows(layers):
        torch.cuda.empty_cache()
    need_fwd = eff_mode == "all"
    nvfp4_qkvg_on = plan.nvfp4_uses("qkvg")
    nvfp4_o_on = plan.nvfp4_uses("o")
    nvfp4_gu_on = plan.nvfp4_uses("gu")
    nvfp4_down_on = plan.nvfp4_uses("down")
    use_1k_dg = plan.use_1k_deepgemm_sub
    mode = eff_mode
    mxfp8_w_aug = bool(plan.mxfp8_w_aug and use_cached)
    nvfp4_w_aug = bool(plan.nvfp4_w_aug and use_cached)
    nvfp4_w_bwd_aug = bool(plan.nvfp4_w_bwd_aug and use_cached)
    fp8_w_bwd_aug = bool(plan.fp8_w_bwd_aug and use_cached)
    first_cached = getattr(layers[0], _FP8_PACK_ATTR, None) if layers else None
    recon_mode = frozen_fp8_reconstruct_bwd_mode()
    already_reconstruct = first_cached is not None and first_cached[1].reconstruct_bwd
    reconstruct_bwd = (
        backend == "scaled_mm"
        and mode == "all"
        and use_cached
        and (recon_mode == "on" or (recon_mode == "auto" and (tokens >= 32768 or already_reconstruct)))
    )
    out_bindings: list[_LayerBinding] = []
    any_offloaded = False
    any_dropped_bwd = False
    recon_numels: set[int] = set()
    num_layers = len(layers)
    for layer_idx, (layer, binding) in enumerate(zip(layers, bindings, strict=True)):
        o_be = (
            "deepgemm"
            if (not mxfp8_w_aug and use_1k_dg and binding.w_o.shape[0] % 128 == 0 and binding.w_o.shape[1] % 128 == 0)
            else backend
        )
        down_be = (
            "deepgemm"
            if (use_1k_dg and binding.w_down.shape[0] % 128 == 0 and binding.w_down.shape[1] % 128 == 0)
            else backend
        )
        sub_backends = (backend, o_be, backend, down_be)
        lc = binding.lora_cache
        fwd_nvfp4_gu_on = nvfp4_fwd != "off" and nvfp4_fwd_uses(
            "gu", layer_idx, num_layers, device, mode_override=nvfp4_fwd
        )
        fwd_nvfp4_down_on = nvfp4_fwd != "off" and nvfp4_fwd_uses(
            "down", layer_idx, num_layers, device, mode_override=nvfp4_fwd
        )
        aug_tails = (
            _mxfp8_w_aug_slot_tail(
                binding.w_qkvg, (lc.b_q, lc.b_k, lc.b_v), backend=backend, enabled=mxfp8_w_aug
            ),
            _mxfp8_w_aug_slot_tail(binding.w_o, (lc.b_o,), backend=o_be, enabled=mxfp8_w_aug),
            _mxfp8_w_aug_slot_tail(
                binding.w_gu, (lc.b_g, lc.b_u), backend=backend, enabled=(mxfp8_w_aug and not fwd_nvfp4_gu_on)
            ),
            _mxfp8_w_aug_slot_tail(
                binding.w_down, (lc.b_d,), backend=down_be, enabled=(mxfp8_w_aug and not fwd_nvfp4_down_on)
            ),
        )
        layer_w_aug = any(t > 0 for t in aug_tails)
        nvfp4_aug_tails = (
            _nvfp4_w_aug_slot_tail(binding.w_gu, (lc.b_g, lc.b_u), enabled=(nvfp4_w_aug and fwd_nvfp4_gu_on)),
            _nvfp4_w_aug_slot_tail(binding.w_down, (lc.b_d,), enabled=(nvfp4_w_aug and fwd_nvfp4_down_on)),
        )
        layer_nvfp4_w_aug = any(t > 0 for t in nvfp4_aug_tails)
        nvfp4_bwd_aug_tails = (
            _nvfp4_bwd_aug_slot_tail(
                binding.w_qkvg, (lc.b_q, lc.b_k, lc.b_v), enabled=(nvfp4_w_bwd_aug and nvfp4_qkvg_on)
            ),
            _nvfp4_bwd_aug_slot_tail(binding.w_o, (lc.b_o,), enabled=(nvfp4_w_bwd_aug and nvfp4_o_on)),
            _nvfp4_bwd_aug_slot_tail(binding.w_gu, (lc.b_g, lc.b_u), enabled=(nvfp4_w_bwd_aug and nvfp4_gu_on)),
            _nvfp4_bwd_aug_slot_tail(binding.w_down, (lc.b_d,), enabled=(nvfp4_w_bwd_aug and nvfp4_down_on)),
        )
        layer_nvfp4_w_bwd_aug = any(t > 0 for t in nvfp4_bwd_aug_tails)
        fp8_bwd_aug_tails = (
            _fp8_bwd_aug_slot_tail(
                binding.w_qkvg, (lc.b_q, lc.b_k, lc.b_v), backend=backend, enabled=(fp8_w_bwd_aug and not nvfp4_qkvg_on)
            ),
            _fp8_bwd_aug_slot_tail(binding.w_o, (lc.b_o,), backend=o_be, enabled=(fp8_w_bwd_aug and not nvfp4_o_on)),
            _fp8_bwd_aug_slot_tail(
                binding.w_gu, (lc.b_g, lc.b_u), backend=backend, enabled=(fp8_w_bwd_aug and not nvfp4_gu_on)
            ),
            _fp8_bwd_aug_slot_tail(
                binding.w_down, (lc.b_d,), backend=down_be, enabled=(fp8_w_bwd_aug and not nvfp4_down_on)
            ),
        )
        layer_fp8_w_bwd_aug = any(t > 0 for t in fp8_bwd_aug_tails)
        cached = getattr(layer, _FP8_PACK_ATTR, None)
        # SmoothQuant also reads this resident norm when the projection itself is shadowed.
        sq_norm_key = frozen_weight_version_key(binding.w_pre_ff) if fwd_nvfp4_gu_on else None
        shadow_active = getattr(layer, _FP8_SHADOW_ATTR, None) is not None
        shadow_valid = (
            shadow_active
            and cached is not None
            and cached[0][-1] == sq_norm_key
            and cached[1].mode == mode
            and cached[1].min_m == min_m
            and cached[1].nvfp4_mode == nvfp4_mode
            and cached[1].nvfp4_fwd_mode == nvfp4_fwd
            and cached[1].backend == backend
            and cached[1].sub_backends == sub_backends
            and cached[1].mxfp8_w_aug == layer_w_aug
            and cached[1].nvfp4_w_aug == layer_nvfp4_w_aug
            and cached[1].nvfp4_w_bwd_aug == layer_nvfp4_w_bwd_aug
            and cached[1].fp8_w_bwd_aug == layer_fp8_w_bwd_aug
            and (
                getattr(cached[1].qkvg, "k_aug_tail", 0),
                getattr(cached[1].o, "k_aug_tail", 0),
                getattr(cached[1].gu, "k_aug_tail", 0),
                getattr(cached[1].down, "k_aug_tail", 0),
            )
            == aug_tails
            and (
                getattr(cached[1].nvfp4_fwd_gu, "k_aug_tail", 0),
                getattr(cached[1].nvfp4_fwd_down, "k_aug_tail", 0),
            )
            == nvfp4_aug_tails
            and (
                getattr(cached[1].nvfp4_qkvg, "n_aug_tail", 0),
                getattr(cached[1].nvfp4_o, "n_aug_tail", 0),
                getattr(cached[1].nvfp4_gu, "n_aug_tail", 0),
                getattr(cached[1].nvfp4_down, "n_aug_tail", 0),
            )
            == nvfp4_bwd_aug_tails
            and (
                getattr(cached[1].qkvg, "n_bwd_aug_tail", 0),
                getattr(cached[1].o, "n_bwd_aug_tail", 0),
                getattr(cached[1].gu, "n_bwd_aug_tail", 0),
                getattr(cached[1].down, "n_bwd_aug_tail", 0),
            )
            == fp8_bwd_aug_tails
            and (cached[1].reconstruct_bwd == reconstruct_bwd or (reconstruct_bwd and not cached[1].reconstruct_bwd))
        )
        if shadow_active and (not offload_base or not shadow_valid):
            cached = None
            _restore_layer_bf16_shadow(layer, keep_binding=True)
            shadow_active = False
        if not use_cached:
            pack = _FrozenFP8Pack(
                mode=mode,
                min_m=min_m,
                nvfp4_mode=nvfp4_mode,
                nvfp4_fwd_mode=nvfp4_fwd,
                backend=backend,
                sub_backends=sub_backends,
            )
        else:
            if shadow_active and shadow_valid:
                if reconstruct_bwd and not cached[1].reconstruct_bwd:
                    old_p = cached[1]
                    pack = _FrozenFP8Pack(
                        mode=old_p.mode,
                        qkvg=drop_cached_bwd_fp8(old_p.qkvg) if old_p.qkvg is not None else None,
                        o=drop_cached_bwd_fp8(old_p.o) if old_p.o is not None else None,
                        gu=drop_cached_bwd_fp8(old_p.gu) if old_p.gu is not None else None,
                        down=drop_cached_bwd_fp8(old_p.down) if old_p.down is not None else None,
                        min_m=old_p.min_m,
                        nvfp4_mode=old_p.nvfp4_mode,
                        nvfp4_fwd_mode=old_p.nvfp4_fwd_mode,
                        backend=old_p.backend,
                        sub_backends=old_p.sub_backends,
                        nvfp4_qkvg=old_p.nvfp4_qkvg,
                        nvfp4_o=old_p.nvfp4_o,
                        nvfp4_gu=old_p.nvfp4_gu,
                        nvfp4_down=old_p.nvfp4_down,
                        nvfp4_fwd_gu=old_p.nvfp4_fwd_gu,
                        nvfp4_fwd_down=old_p.nvfp4_fwd_down,
                        reconstruct_bwd=True,
                        mxfp8_w_aug=old_p.mxfp8_w_aug,
                        nvfp4_w_aug=old_p.nvfp4_w_aug,
                        nvfp4_w_bwd_aug=old_p.nvfp4_w_bwd_aug,
                        fp8_w_bwd_aug=old_p.fp8_w_bwd_aug,
                    )
                    setattr(layer, _FP8_PACK_ATTR, (cached[0], pack))
                    setattr(layer, _FP8_BOUND_ATTR, None)
                    any_dropped_bwd = True
                else:
                    bound_hit = getattr(layer, _FP8_BOUND_ATTR, None)
                    if (
                        bound_hit is not None
                        and bound_hit[0] == id(binding)
                        and bound_hit[1]
                        == (
                            mode,
                            backend,
                            sub_backends,
                            reconstruct_bwd,
                            nvfp4_fwd,
                            layer_w_aug,
                            aug_tails,
                            layer_nvfp4_w_aug,
                            nvfp4_aug_tails,
                            layer_nvfp4_w_bwd_aug,
                            nvfp4_bwd_aug_tails,
                            layer_fp8_w_bwd_aug,
                            fp8_bwd_aug_tails,
                        )
                        and bound_hit[2] == min_m
                        and bound_hit[3] == nvfp4_mode
                        and bound_hit[4] is True
                    ):
                        if reconstruct_bwd:
                            for wf in (cached[1].qkvg, cached[1].o, cached[1].gu, cached[1].down):
                                if wf is not None:
                                    recon_numels.add(wf.n * (wf.k + wf.n_bwd_aug_tail))
                        out_bindings.append(bound_hit[5])
                        continue
                    pack = cached[1]
            else:
                qkvg_s, o_s, gu_s, down_s = _layer_base_sources(layer)
                projection_keys = (
                    frozen_weight_version_key(binding.w_qkvg, qkvg_s),
                    frozen_weight_version_key(binding.w_o, o_s),
                    frozen_weight_version_key(binding.w_gu, gu_s),
                    frozen_weight_version_key(binding.w_down, down_s),
                )
                vkey = (
                    mode,
                    backend,
                    sub_backends,
                    min_m,
                    nvfp4_mode,
                    nvfp4_fwd,
                    reconstruct_bwd,
                    layer_w_aug,
                    aug_tails,
                    layer_nvfp4_w_aug,
                    nvfp4_aug_tails,
                    layer_nvfp4_w_bwd_aug,
                    nvfp4_bwd_aug_tails,
                    layer_fp8_w_bwd_aug,
                    fp8_bwd_aug_tails,
                    projection_keys,
                    sq_norm_key,
                )
                if cached is not None and cached[0] == vkey:
                    pack = cached[1]
                    if not offload_base:
                        bound_hit = getattr(layer, _FP8_BOUND_ATTR, None)
                        if bound_hit is not None and bound_hit[0] == id(binding) and bound_hit[1] == vkey and bound_hit[4] is False:
                            if reconstruct_bwd:
                                for wf in (pack.qkvg, pack.o, pack.gu, pack.down):
                                    if wf is not None:
                                        recon_numels.add(wf.n * (wf.k + wf.n_bwd_aug_tail))
                            out_bindings.append(bound_hit[5])
                            continue
                else:
                    if cached is not None and cached[0][-2] != projection_keys:
                        # PEFT projection slices can change without incrementing the packed view's version.
                        previous = getattr(layer, _FP8_BOUND_ATTR, None)
                        old = previous[5] if previous is not None else binding
                        weights = (old.w_qkvg, old.w_o, old.w_gu, old.w_down)
                        discard_nvfp4_weights(
                            w.untyped_storage()
                            for w, before, after in zip(weights, cached[0][-2], projection_keys, strict=True)
                            if before != after
                        )
                    nvfp4_fwd_gu = (
                        pack_nvfp4_fwd_weight(
                            binding.w_gu,
                            norm_weight=binding.w_pre_ff,
                            norm_add_one=True,
                            k_aug_tail=nvfp4_aug_tails[0],
                        )
                        if fwd_nvfp4_gu_on
                        else None
                    )
                    nvfp4_fwd_down = (
                        pack_nvfp4_fwd_weight(binding.w_down, k_aug_tail=nvfp4_aug_tails[1])
                        if fwd_nvfp4_down_on
                        else None
                    )
                    need_fp8_gu_fwd = need_fwd and (nvfp4_fwd_gu is None)
                    need_fp8_down_fwd = need_fwd and (nvfp4_fwd_down is None)
                    pack = _FrozenFP8Pack(
                        mode=mode,
                        qkvg=pack_frozen_weight_fp8(
                            binding.w_qkvg,
                            sources=qkvg_s,
                            need_fwd=need_fwd,
                            need_bwd=(not nvfp4_qkvg_on),
                            backend=backend,
                            reconstruct_bwd=reconstruct_bwd,
                            k_aug_tail=aug_tails[0],
                            n_bwd_aug_tail=fp8_bwd_aug_tails[0],
                        ),
                        o=pack_frozen_weight_fp8(
                            binding.w_o,
                            sources=o_s,
                            need_fwd=need_fwd,
                            need_bwd=(not nvfp4_o_on),
                            backend=o_be,
                            reconstruct_bwd=reconstruct_bwd,
                            k_aug_tail=aug_tails[1],
                            n_bwd_aug_tail=fp8_bwd_aug_tails[1],
                        ),
                        gu=(
                            pack_frozen_weight_fp8(
                                binding.w_gu,
                                sources=gu_s,
                                need_fwd=need_fp8_gu_fwd,
                                need_bwd=(not nvfp4_gu_on),
                                backend=backend,
                                reconstruct_bwd=reconstruct_bwd,
                                k_aug_tail=(aug_tails[2] if need_fp8_gu_fwd else 0),
                                n_bwd_aug_tail=fp8_bwd_aug_tails[2],
                            )
                            if (need_fp8_gu_fwd or not nvfp4_gu_on)
                            else None
                        ),
                        down=(
                            pack_frozen_weight_fp8(
                                binding.w_down,
                                sources=down_s,
                                need_fwd=need_fp8_down_fwd,
                                need_bwd=(not nvfp4_down_on),
                                backend=down_be,
                                reconstruct_bwd=reconstruct_bwd,
                                k_aug_tail=(aug_tails[3] if need_fp8_down_fwd else 0),
                                n_bwd_aug_tail=fp8_bwd_aug_tails[3],
                            )
                            if (need_fp8_down_fwd or not nvfp4_down_on)
                            else None
                        ),
                        min_m=min_m,
                        nvfp4_mode=nvfp4_mode,
                        nvfp4_fwd_mode=nvfp4_fwd,
                        backend=backend,
                        sub_backends=sub_backends,
                        nvfp4_qkvg=(
                            pack_nvfp4_adjoint_weight(binding.w_qkvg, n_aug_tail=nvfp4_bwd_aug_tails[0])
                            if nvfp4_qkvg_on
                            else None
                        ),
                        nvfp4_o=(
                            pack_nvfp4_adjoint_weight(binding.w_o, n_aug_tail=nvfp4_bwd_aug_tails[1])
                            if nvfp4_o_on
                            else None
                        ),
                        nvfp4_gu=(
                            pack_nvfp4_adjoint_weight(binding.w_gu, n_aug_tail=nvfp4_bwd_aug_tails[2])
                            if nvfp4_gu_on
                            else None
                        ),
                        nvfp4_down=(
                            pack_nvfp4_adjoint_weight(binding.w_down, n_aug_tail=nvfp4_bwd_aug_tails[3])
                            if nvfp4_down_on
                            else None
                        ),
                        nvfp4_fwd_gu=nvfp4_fwd_gu,
                        nvfp4_fwd_down=nvfp4_fwd_down,
                        reconstruct_bwd=reconstruct_bwd,
                        mxfp8_w_aug=layer_w_aug,
                        nvfp4_w_aug=layer_nvfp4_w_aug,
                        nvfp4_w_bwd_aug=layer_nvfp4_w_bwd_aug,
                        fp8_w_bwd_aug=layer_fp8_w_bwd_aug,
                    )
                    setattr(layer, _FP8_PACK_ATTR, (vkey, pack))
                    setattr(layer, _FP8_BOUND_ATTR, None)
            if reconstruct_bwd:
                for wf in (pack.qkvg, pack.o, pack.gu, pack.down):
                    if wf is not None:
                        recon_numels.add(wf.n * (wf.k + wf.n_bwd_aug_tail))
            nvfp4_ready = (
                (not nvfp4_qkvg_on or pack.nvfp4_qkvg is not None)
                and (not nvfp4_o_on or pack.nvfp4_o is not None)
                and (not nvfp4_gu_on or pack.nvfp4_gu is not None)
                and (not nvfp4_down_on or pack.nvfp4_down is not None)
            )
            if (
                offload_base
                and nvfp4_ready
                and pack.qkvg is not None
                and pack.o is not None
                and (pack.gu is not None or pack.nvfp4_fwd_gu is not None)
                and (pack.down is not None or pack.nvfp4_fwd_down is not None)
            ):
                if _offload_layer_bf16_shadow(layer, binding):
                    any_offloaded = True
                shadow_active = True
        out_b = _LayerBinding(
            w_qkvg=binding.w_qkvg,
            w_o=binding.w_o,
            w_gu=binding.w_gu,
            w_down=binding.w_down,
            w_in=binding.w_in,
            w_post_attn=binding.w_post_attn,
            w_pre_ff=binding.w_pre_ff,
            w_post_ff=binding.w_post_ff,
            eps_in=binding.eps_in,
            eps_post_attn=binding.eps_post_attn,
            eps_pre_ff=binding.eps_pre_ff,
            eps_post_ff=binding.eps_post_ff,
            qk_eps=binding.qk_eps,
            qk_scale=binding.qk_scale,
            attn_scaling=binding.attn_scaling,
            sliding_window=binding.sliding_window,
            n_q_heads=binding.n_q_heads,
            n_kv_heads=binding.n_kv_heads,
            head_dim=binding.head_dim,
            inter_dim=binding.inter_dim,
            lora_q=binding.lora_q,
            lora_k=binding.lora_k,
            lora_v=binding.lora_v,
            lora_o=binding.lora_o,
            lora_g=binding.lora_g,
            lora_u=binding.lora_u,
            lora_d=binding.lora_d,
            drop_qkv=binding.drop_qkv,
            drop_o=binding.drop_o,
            drop_gu=binding.drop_gu,
            drop_d=binding.drop_d,
            lora_cache=binding.lora_cache,
            fp8=pack,
        )
        if use_cached:
            if shadow_active:
                setattr(
                    layer,
                    _FP8_BOUND_ATTR,
                    (
                        id(binding),
                        (
                            mode,
                            backend,
                            sub_backends,
                            reconstruct_bwd,
                            nvfp4_fwd,
                            layer_w_aug,
                            aug_tails,
                            layer_nvfp4_w_aug,
                            nvfp4_aug_tails,
                            layer_nvfp4_w_bwd_aug,
                            nvfp4_bwd_aug_tails,
                            layer_fp8_w_bwd_aug,
                            fp8_bwd_aug_tails,
                        ),
                        min_m,
                        nvfp4_mode,
                        True,
                        out_b,
                    ),
                )
            else:
                setattr(layer, _FP8_BOUND_ATTR, (id(binding), vkey, min_m, nvfp4_mode, False, out_b))
        out_bindings.append(out_b)
    if any_offloaded or any_dropped_bwd:
        torch.cuda.empty_cache()
    if reconstruct_bwd and recon_numels:
        top = sorted(recon_numels, reverse=True)
        prealloc_bwd_fp8_scratch(device, top[0], top[1] if len(top) > 1 else top[0])
    return out_bindings


def _packed_views_match(packed: torch.Tensor, *parts: torch.Tensor) -> bool:
    """Return True iff ``parts`` are contiguous row slices inside ``packed``'s exact storage, offsets, and strides."""
    storage = packed.untyped_storage()
    offset = packed.storage_offset()
    stride = packed.stride()
    for part in parts:
        if part.untyped_storage() is not storage or part.storage_offset() != offset or part.stride() != stride:
            return False
        offset += part.shape[0] * stride[0]
    return True


def _bind_layer_or_reason(
    layer: nn.Module,
    x_dtype: torch.dtype,
    *,
    fp8_mode_hint: str | None = None,
    use_gu_aug_hint: bool | None = None,
    use_o_aug_hint: bool | None = None,
) -> tuple[_LayerBinding | None, str | None]:
    has_shadow = getattr(layer, _FP8_SHADOW_ATTR, None) is not None
    if has_shadow and (frozen_fp8_mode() if fp8_mode_hint is None else fp8_mode_hint) != "all":
        _restore_layer_bf16_shadow(layer)
        has_shadow = False
    cached = getattr(layer, _BINDING_CACHE_ATTR, None)
    if cached is not None:
        c_dtype, c_mods, c_projs, c_adapter, c_ptrs, c_binding = cached
        want_gu_aug = _use_gu_w_aug(c_binding.w_gu.device) if use_gu_aug_hint is None else use_gu_aug_hint
        want_o_aug = _use_o_w_aug(c_binding.w_o.device) if use_o_aug_hint is None else use_o_aug_hint
        if (
            c_dtype is x_dtype
            and (c_binding.lora_cache.w_gu_aug is not None) == want_gu_aug
            and (c_binding.lora_cache.w_o_aug is not None) == want_o_aug
            and (has_shadow or c_binding.w_qkvg.data_ptr() == c_ptrs[0])
            and _packed_views_match(
                c_binding.w_qkvg,
                layer.self_attn.q_proj.base_layer.weight,
                layer.self_attn.k_proj.base_layer.weight,
                layer.self_attn.v_proj.base_layer.weight,
                layer.self_attn.gate_proj.weight,
            )
            and (has_shadow or c_binding.w_gu.data_ptr() == c_ptrs[1])
            and _packed_views_match(
                c_binding.w_gu, layer.mlp.gate_proj.base_layer.weight, layer.mlp.up_proj.base_layer.weight
            )
            and c_binding.w_o is layer.self_attn.o_proj.base_layer.weight
            and (has_shadow or c_binding.w_o.data_ptr() == c_ptrs[4])
            and c_binding.w_down is layer.mlp.down_proj.base_layer.weight
            and c_binding.lora_q.a.data_ptr() == c_ptrs[2]
            and c_binding.lora_d.b.data_ptr() == c_ptrs[3]
            and c_binding.w_in is layer.input_layernorm.weight
            and not c_binding.w_in.requires_grad
            and c_binding.w_post_attn is layer.post_attention_layernorm.weight
            and not c_binding.w_post_attn.requires_grad
            and c_binding.w_pre_ff is layer.pre_feedforward_layernorm.weight
            and not c_binding.w_pre_ff.requires_grad
            and c_binding.w_post_ff is layer.post_feedforward_layernorm.weight
            and not c_binding.w_post_ff.requires_grad
            and c_binding.lora_q.a.requires_grad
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
        ):
            return c_binding, None
    if has_shadow:
        _restore_layer_bf16_shadow(layer)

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
        if (
            _has_hooks(norm)
            or type(norm.weight) is not nn.Parameter
            or type(norm.weight.data) is not torch.Tensor
            or norm.weight.requires_grad
        ):
            return None, "norm hooked or trainable"
    attn_gate = attn.gate_proj
    if (
        type(attn_gate) is not nn.Linear
        or attn_gate.bias is not None
        or _has_hooks(attn_gate)
        or type(attn_gate.weight) is not nn.Parameter
        or type(attn_gate.weight.data) is not torch.Tensor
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

    use_gu_aug = _use_gu_w_aug(g_base.weight.device) if use_gu_aug_hint is None else use_gu_aug_hint
    gu_aug_cols = (lg.a.shape[0] + lu.a.shape[0]) if use_gu_aug else 0
    use_o_aug = _use_o_w_aug(o_base.weight.device) if use_o_aug_hint is None else use_o_aug_hint
    o_aug_cols = lo.a.shape[0] if use_o_aug else 0
    packed = getattr(layer, _PACKED_WEIGHTS_ATTR, None)
    if (
        packed is None
        or len(packed) != 5
        or packed[0].device != q_base.weight.device
        or packed[0].dtype != x_dtype
        or not _packed_views_match(packed[0], q_base.weight, k_base.weight, v_base.weight, attn_gate.weight)
        or not _packed_views_match(packed[1], g_base.weight, u_base.weight)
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
        w_qkvg.data_ptr(),
        w_gu.data_ptr(),
        lq.a.data_ptr(),
        ld.b.data_ptr(),
        o_base.weight.data_ptr(),
    )
    setattr(layer, _BINDING_CACHE_ATTR, (x_dtype, watched_mods, projs, adapter_name, ptrs, binding))
    return binding, None


def _bind_layer(layer: nn.Module, x_dtype: torch.dtype) -> _LayerBinding | None:
    binding, _ = _bind_layer_or_reason(layer, x_dtype)
    return binding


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


def _same_seed(*seeds) -> bool:
    """Compare eager int seeds by value or CUDA-Graph device scalar seed tensors by identity (0 GPU ops)."""
    s0 = seeds[0]
    if isinstance(s0, torch.Tensor):
        return all(s is s0 for s in seeds[1:])
    return all(s == s0 for s in seeds[1:])


def _qkv_lora_forward(
    h1: torch.Tensor | None,
    binding: _LayerBinding,
    q_cols: int,
    k_cols: int,
    *,
    seeds_qkv: tuple = (0, 0, 0),
    inplace_h1: bool = False,
    h1_dropped: torch.Tensor | None = None,
    h1_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lc = binding.lora_cache
    rows = h1_fp8[0].shape[0] if h1_fp8 is not None else h1.shape[0]
    hidden = binding.w_qkvg.shape[1]
    qkvg_tail = _mxfp8_aug_tail(binding.fp8, "qkvg", rows)
    if qkvg_tail > 0:
        assert binding.fp8 is not None and binding.fp8.qkvg is not None
        if h1_fp8 is not None and h1_fp8[0].shape[1] == hidden + qkvg_tail:
            h1_q, h1_sf = h1_fp8
        else:
            assert h1 is not None
            h1_q, h1_sf = cast_1x32_mxfp8_swizzled(h1, floor=1e-4, k_pad_tail=qkvg_tail)
        if binding.drop_qkv <= 0.0 or _same_seed(*seeds_qkv):
            if h1_dropped is not None:
                h1_d = h1_dropped
            else:
                assert h1 is not None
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
            assert h1 is not None
            h_q, h_k, h_v = fused_masked_lora_a_fwd(
                h1, (lc.a_q, lc.a_k, lc.a_v), drop_p=binding.drop_qkv, seeds=seeds_qkv
            )
            h_qkv = _concat_contiguous_h(h_q, h_k, h_v)
        pack_mxfp8_tail_slice(h_qkv, h1_q, h1_sf, k_base=hidden, r_pad=qkvg_tail)
        qkvg = _prequant_mm_nt((h1_q, h1_sf), binding.fp8.qkvg, out=out)
        return qkvg, h_q, h_k, h_v
    if h1_fp8 is not None and binding.fp8 is not None and binding.fp8.qkvg is not None:
        qkvg = _prequant_mm_nt(h1_fp8, binding.fp8.qkvg, out=out)
    else:
        assert h1 is not None
        qkvg = _base_mm_nt(h1, binding.w_qkvg, binding.fp8, "qkvg", out=out)
    if binding.drop_qkv <= 0.0 or _same_seed(*seeds_qkv):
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
    h2: torch.Tensor | None,
    binding: _LayerBinding,
    inter: int,
    *,
    seeds_gu: tuple[int, int] = (0, 0),
    base_row: int = 0,
    out: torch.Tensor | None = None,
    inplace_h2: bool = False,
    h2_drop_buf: torch.Tensor | None = None,
    h2_dropped: torch.Tensor | None = None,
    h2_fp8: tuple[torch.Tensor, ...] | None = None,
    h2_fp8_aug_ready: bool = False,
    precomputed_h_gu: tuple[torch.Tensor, torch.Tensor] | None = None,
    need_h: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    lc = binding.lora_cache
    hidden = binding.w_gu.shape[1]
    if h2_fp8 is None and h2 is not None and lc.w_gu_aug is not None and h2.shape[1] == hidden + lc.gu_aug_cols:
        r_g = lc.a_g.shape[0]
        h2_view = h2[:, :hidden]
        if binding.drop_gu <= 0.0 or _same_seed(*seeds_gu):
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

    rows = h2_fp8[0].shape[0] if h2_fp8 is not None else h2.shape[0]
    gu_tail = _mxfp8_aug_tail(binding.fp8, "gu", rows)
    if gu_tail > 0:
        assert binding.fp8 is not None and binding.fp8.gu is not None
        if h2_fp8 is not None and len(h2_fp8) == 2 and h2_fp8[0].shape[1] == hidden + gu_tail:
            h2_q, h2_sf = h2_fp8
            aug_ready = h2_fp8_aug_ready
        else:
            assert h2 is not None
            h2_q, h2_sf = cast_1x32_mxfp8_swizzled(h2, floor=1e-4, k_pad_tail=gu_tail)
            aug_ready = False
        if precomputed_h_gu is not None:
            h_g, h_u = precomputed_h_gu
            h_gu_cat = None if aug_ready else _concat_contiguous_h(h_g, h_u)
        elif binding.drop_gu <= 0.0 or _same_seed(*seeds_gu):
            if h2_dropped is not None:
                h2_d = h2_dropped
            else:
                assert h2 is not None
                h2_d = (
                    stateless_dropout_(h2, binding.drop_gu, seeds_gu[0], base_row=base_row)
                    if inplace_h2
                    else stateless_dropout(h2, binding.drop_gu, seeds_gu[0], base_row=base_row)
                )
            h_gu_cat = torch.mm(h2_d, lc.a_gu_cat.t())
            r_g = lc.a_g.shape[0]
            h_g = h_gu_cat[:, :r_g]
            h_u = h_gu_cat[:, r_g:]
        else:
            assert h2 is not None
            h_g, h_u = fused_masked_lora_a_fwd(
                h2, (lc.a_g, lc.a_u), drop_p=binding.drop_gu, seeds=seeds_gu, base_row=base_row
            )
            h_gu_cat = None if aug_ready else _concat_contiguous_h(h_g, h_u)
        if not aug_ready:
            assert h_gu_cat is not None
            pack_mxfp8_tail_slice(h_gu_cat, h2_q, h2_sf, k_base=hidden, r_pad=gu_tail)
        gate_up = _prequant_mm_nt((h2_q, h2_sf), binding.fp8.gu, out=out)
        if need_h:
            return gate_up, h_g, h_u
        return gate_up, None, None

    nvfp4_gu_tail = _nvfp4_aug_tail(binding.fp8, "gu", rows)
    if nvfp4_gu_tail > 0:
        assert binding.fp8 is not None and binding.fp8.nvfp4_fwd_gu is not None
        nf_gu = binding.fp8.nvfp4_fwd_gu
        if h2_fp8 is not None and len(h2_fp8) == 3 and h2_fp8[0].shape[1] == (hidden + nvfp4_gu_tail) // 2:
            h2_q, h2_sf, h2_sg = h2_fp8
            aug_ready = h2_fp8_aug_ready
        else:
            assert h2 is not None
            h2_q, h2_sf, h2_sg = quantize_nvfp4_delayed_with_tail(h2, nf_gu)
            aug_ready = False
        if precomputed_h_gu is not None:
            h_g, h_u = precomputed_h_gu
            h_gu_cat = None if aug_ready else _concat_contiguous_h(h_g, h_u)
        elif binding.drop_gu <= 0.0 or _same_seed(*seeds_gu):
            if h2_dropped is not None:
                h2_d = h2_dropped
            else:
                assert h2 is not None
                h2_d = (
                    stateless_dropout_(h2, binding.drop_gu, seeds_gu[0], base_row=base_row)
                    if inplace_h2
                    else stateless_dropout(h2, binding.drop_gu, seeds_gu[0], base_row=base_row)
                )
            h_gu_cat = torch.mm(h2_d, lc.a_gu_cat.t())
            r_g = lc.a_g.shape[0]
            h_g = h_gu_cat[:, :r_g]
            h_u = h_gu_cat[:, r_g:]
        else:
            assert h2 is not None
            h_g, h_u = fused_masked_lora_a_fwd(
                h2, (lc.a_g, lc.a_u), drop_p=binding.drop_gu, seeds=seeds_gu, base_row=base_row
            )
            h_gu_cat = None if aug_ready else _concat_contiguous_h(h_g, h_u)
        if not aug_ready:
            assert h_gu_cat is not None
            pack_nvfp4_tail_slice(h_gu_cat, h2_q, h2_sf, h2_sg, k_base=hidden, r_pad=nvfp4_gu_tail)
        gate_up = nvfp4_frozen_prequant_mm_slice(h2_q, h2_sf, h2_sg, nf_gu, dtype=binding.w_gu.dtype, out=out)
        if need_h:
            return gate_up, h_g, h_u
        return gate_up, None, None

    if h2_fp8 is not None and binding.fp8 is not None and len(h2_fp8) == 3 and binding.fp8.nvfp4_fwd_gu is not None:
        gate_up = nvfp4_frozen_prequant_mm_slice(
            h2_fp8[0], h2_fp8[1], h2_fp8[2], binding.fp8.nvfp4_fwd_gu, dtype=binding.w_gu.dtype, out=out
        )
    elif h2_fp8 is not None and binding.fp8 is not None and binding.fp8.gu is not None:
        gate_up = _prequant_mm_nt(h2_fp8, binding.fp8.gu, out=out)
    else:
        assert h2 is not None
        gate_up = _base_mm_nt(h2, binding.w_gu, binding.fp8, "gu", out=out)
    if precomputed_h_gu is not None:
        h_g, h_u = precomputed_h_gu
    elif binding.drop_gu <= 0.0 or _same_seed(*seeds_gu):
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
    if (
        gate_up.is_cuda
        and lc.b_gu_scaled_view is not None
        and lc.a_g.shape[0] == lc.a_u.shape[0]
        and gate_up.stride(1) == 1
    ):
        r_g = lc.a_g.shape[0]
        gu_pair = gate_up.as_strided((2, gate_up.shape[0], inter), (inter, gate_up.stride(0), 1))
        gu_pair.baddbmm_(_as_stacked_pair(h_g, h_u, r_g), lc.b_gu_scaled_view.transpose(1, 2), beta=1.0, alpha=1.0)
    else:
        gate_up[:, :inter].addmm_(h_g, lc.b_g.t(), alpha=binding.lora_g.scaling)
        gate_up[:, inter:].addmm_(h_u, lc.b_u.t(), alpha=binding.lora_u.scaling)
    return gate_up, h_g, h_u


def _prequant_mm_nt(
    prequant: tuple[torch.Tensor, torch.Tensor], w_fp8: FrozenFP8Weight, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    if w_fp8.backend in ("deepgemm", "mxfp8"):
        return frozen_fp8_mm_nt_prequant(prequant[0], prequant[1], w_fp8, out=out)
    return frozen_fp8_mm_nt_prequant_rowwise(prequant[0], prequant[1], w_fp8, out=out)


def _can_hopper_rowfp8(
    binding: _LayerBinding,
    rows: int,
    width: int,
    slot: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    is_bwd: bool = False,
) -> bool:
    fp8 = binding.fp8
    if (
        device.type != "cuda"
        or dtype != torch.bfloat16
        or rows % 16 != 0
        or fp8 is None
        or rows < fp8.min_m
        or (not is_bwd and fp8.mode != "all")
    ):
        return False
    w_fp8 = getattr(fp8, slot, None)
    if w_fp8 is None or w_fp8.backend != "scaled_mm":
        return False
    return w_fp8.has_bwd() if is_bwd else (
        w_fp8.data_nt is not None and w_fp8.sf_nt is not None and (width <= 8192 or slot == "down")
    )


def _can_producer_fp8(
    binding: _LayerBinding,
    rows: int,
    width: int,
    slot: str,
    device: torch.device,
    dtype: torch.dtype,
) -> str | None:
    if width <= 8192 and _can_fused_fp8_prequant(binding, slot, rows, width, device, dtype):
        assert binding.fp8 is not None
        w_fp8 = getattr(binding.fp8, slot, None)
        if w_fp8 is not None:
            return w_fp8.backend
    if _can_hopper_rowfp8(binding, rows, width, slot, device, dtype):
        return "scaled_mm"
    return None


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    start = tensor.data_ptr()
    if tensor.numel() == 0:
        return start, start
    max_off = sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True) if size > 0)
    return start, start + (max_off + 1) * tensor.element_size()


def _tensors_overlap(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    if lhs.device != rhs.device or lhs.numel() == 0 or rhs.numel() == 0:
        return False
    a0, a1 = _tensor_byte_span(lhs)
    b0, b1 = _tensor_byte_span(rhs)
    return a0 < b1 and b0 < a1


def _alloc_fp8_q_buf(
    rows: int,
    width: int,
    device: torch.device,
    *,
    alias_buf: torch.Tensor | None = None,
    forbidden: tuple[torch.Tensor | None, ...] = (),
) -> torch.Tensor:
    nbytes = rows * width
    if (
        alias_buf is not None
        and alias_buf.device == device
        and alias_buf.is_contiguous()
        and alias_buf.nbytes >= nbytes
        and not any(other is not None and _tensors_overlap(alias_buf, other) for other in forbidden)
    ):
        return alias_buf.reshape(-1).view(torch.uint8)[:nbytes].view(torch.float8_e4m3fn).view(rows, width)
    return torch.empty((rows, width), device=device, dtype=torch.float8_e4m3fn)


def _alloc_rowfp8_buf(
    rows: int,
    width: int,
    device: torch.device,
    *,
    alias_buf: torch.Tensor | None = None,
    forbidden: tuple[torch.Tensor | None, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    q_buf = _alloc_fp8_q_buf(rows, width, device, alias_buf=alias_buf, forbidden=forbidden)
    return q_buf, torch.empty((rows, 1), device=device, dtype=torch.float32)


def _alloc_deepgemm_fp8_buf(
    rows: int,
    width: int,
    device: torch.device,
    *,
    alias_buf: torch.Tensor | None = None,
    forbidden: tuple[torch.Tensor | None, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    q_buf = _alloc_fp8_q_buf(rows, width, device, alias_buf=alias_buf, forbidden=forbidden)
    m_aligned = ((rows + 3) // 4) * 4
    ng = (width // 128 + 3) // 4
    sf_full = torch.empty((ng, m_aligned), device=device, dtype=torch.int32)
    if m_aligned != rows:
        sf_full[:, rows:].zero_()
    return q_buf, sf_full.t()[:rows, :]


def _alloc_deepgemm_tiled_fp8_buf(
    tokens: int,
    width: int,
    tile_rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate full-sequence FP8 ``q_buf [tokens, width]`` and 3D per-tile UE8M0 ``sf [n_tiles, ng, tile_rows]``."""
    q_buf = torch.empty((tokens, width), device=device, dtype=torch.float8_e4m3fn)
    n_tiles = tokens // tile_rows
    ng = (width // 128 + 3) // 4
    sf_tiles = torch.empty((n_tiles, ng, tile_rows), device=device, dtype=torch.int32)
    return q_buf, sf_tiles


def _alloc_producer_fp8_buf(
    backend: str,
    rows: int,
    width: int,
    device: torch.device,
    *,
    alias_buf: torch.Tensor | None = None,
    forbidden: tuple[torch.Tensor | None, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    if backend == "deepgemm":
        return _alloc_deepgemm_fp8_buf(rows, width, device, alias_buf=alias_buf, forbidden=forbidden)
    return _alloc_rowfp8_buf(rows, width, device, alias_buf=alias_buf, forbidden=forbidden)


def _can_hopper_regime3_swiglu_down(
    binding: _LayerBinding, rows: int, inter: int, device: torch.device, dtype: torch.dtype
) -> bool:
    # Disabled: 2D LoRA-B+SwiGLU-fwd (100->128->132 regs at 8 warps, 64 KiB smem) hits an SM90
    # register-occupancy cliff against the widened 2-pass rowwise FP8 cast (-1.06 to -12.71 ms/step).
    del binding, rows, inter, device, dtype
    return False


def _can_hopper_regime3_swiglu_bwd(
    binding: _LayerBinding, rows: int, two_i: int, device: torch.device, dtype: torch.dtype
) -> bool:
    return (
        rows >= 16
        and two_i > 8192
        and (two_i // 2) >= 4096
        and not _is_blackwell(device)
        and not _nvfp4_bwd_uses_for(binding, "gu", device)
        and _can_hopper_rowfp8(binding, rows, two_i, "gu", device, dtype, is_bwd=True)
    )


def _hopper_regime3_gu_bwd(
    d_gate_up: torch.Tensor,
    row_amax: torch.Tensor,
    binding: _LayerBinding,
    *,
    out: torch.Tensor | None = None,
    want_aug: bool = False,
) -> torch.Tensor:
    """Single-pass Hopper rowwise FP8 quantization from producer-emitted ``row_amax``, then frozen ``gu`` bwd."""
    assert binding.fp8 is not None and binding.fp8.gu is not None
    dgu_q, dgu_s = rowwise_fp8_from_amax_and_drop(d_gate_up, row_amax, drop_p=0.0)
    res = frozen_fp8_mm_nn_prequant_rowwise(dgu_q, dgu_s, binding.fp8.gu, out=out, want_aug=want_aug)
    del dgu_q, dgu_s
    return res


def _can_fused_fp8_prequant(
    binding: _LayerBinding, slot: str, rows: int, width: int, device: torch.device, dtype: torch.dtype
) -> bool:
    fp8 = binding.fp8
    if (
        device.type != "cuda"
        or dtype != torch.bfloat16
        or width % 128 != 0
        or fp8 is None
        or fp8.mode != "all"
        or rows < fp8.min_m
    ):
        return False
    pack = getattr(fp8, slot, None)
    return pack is not None and pack.backend in ("deepgemm", "mxfp8") and pack.data_nt is not None


def _can_fused_swiglu_fp8_down(
    binding: _LayerBinding, rows: int, inter: int, device: torch.device, dtype: torch.dtype
) -> bool:
    fp8 = binding.fp8
    if (
        fp8 is not None
        and fp8.mode == "all"
        and fp8.nvfp4_fwd_down is not None
        and fp8.nvfp4_fwd_down.slot.ring_initialized
        and device.type == "cuda"
        and dtype == torch.bfloat16
        and rows >= 16
        and rows % 16 == 0
        and inter >= 128
        and inter % 128 == 0
    ):
        return True
    return _can_fused_fp8_prequant(binding, "down", rows, inter, device, dtype)


def _fused_swiglu_fp8_down_forward(
    gate_up: torch.Tensor,
    binding: _LayerBinding,
    y_down: torch.Tensor,
    seed_d: int | torch.Tensor,
    *,
    sw_dst: torch.Tensor | None = None,
    hd_out: torch.Tensor | None = None,
    add_lora_b: bool = True,
    base_row: int = 0,
) -> torch.Tensor:
    """Fused 3-in-1 SwiGLU + FP8/NVFP4 + fmix32-drop followed by pre-quantized down_proj + LoRA."""
    assert binding.fp8 is not None
    if binding.fp8.nvfp4_fwd_down is not None:
        nf_down = binding.fp8.nvfp4_fwd_down
        nvfp4_down_tail = _nvfp4_aug_tail(binding.fp8, "down", gate_up.shape[0]) if add_lora_b else 0
        down_plan = prepare_nvfp4_delayed_prequant(
            nf_down,
            gate_up.shape[0],
            device=gate_up.device,
            check_bwd_role=False,
            headroom=NVFP4_FWD_DELAYED_HEADROOM,
            pack_tail=nvfp4_down_tail > 0,
        )
        assert down_plan is not None
        sw_drop, _ = fused_swiglu_fwd_nvfp4_drop(
            gate_up,
            plan=down_plan,
            sw_out=sw_dst,
            drop_p=binding.drop_d,
            drop_seed=seed_d,
            base_row=base_row,
        )
        if nvfp4_down_tail > 0:
            h_d = (
                torch.mm(sw_drop, binding.lora_cache.a_d.t(), out=hd_out)
                if hd_out is not None
                else torch.mm(sw_drop, binding.lora_cache.a_d.t())
            )
            pack_nvfp4_tail_slice(
                h_d,
                down_plan.out_q,
                down_plan.out_sf,
                down_plan.s_glob_buf,
                k_base=binding.inter_dim,
                r_pad=nvfp4_down_tail,
            )
            nvfp4_frozen_bwd_mm_prequant(down_plan, nf_down, dtype=gate_up.dtype, out=y_down)
            return h_d
        nvfp4_frozen_bwd_mm_prequant(down_plan, nf_down, dtype=gate_up.dtype, out=y_down)
    else:
        assert binding.fp8.down is not None
        down_tail = _mxfp8_aug_tail(binding.fp8, "down", gate_up.shape[0])
        sw_drop, sw_q, sw_sf = fused_swiglu_fwd_fp8_drop(
            gate_up,
            sw_out=sw_dst,
            drop_p=binding.drop_d,
            drop_seed=seed_d,
            base_row=base_row,
            backend=binding.fp8.down.backend,
            k_pad_tail=down_tail,
        )
        if down_tail > 0:
            h_d = (
                torch.mm(sw_drop, binding.lora_cache.a_d.t(), out=hd_out)
                if hd_out is not None
                else torch.mm(sw_drop, binding.lora_cache.a_d.t())
            )
            pack_mxfp8_tail_slice(h_d, sw_q, sw_sf, k_base=binding.inter_dim, r_pad=down_tail)
            frozen_fp8_mm_nt_prequant(sw_q, sw_sf, binding.fp8.down, out=y_down)
            return h_d
        frozen_fp8_mm_nt_prequant(sw_q, sw_sf, binding.fp8.down, out=y_down)
    h_d = (
        torch.mm(sw_drop, binding.lora_cache.a_d.t(), out=hd_out)
        if hd_out is not None
        else torch.mm(sw_drop, binding.lora_cache.a_d.t())
    )
    if add_lora_b:
        fused_lora_b_add_(y_down, h_d, binding.lora_cache.b_d, binding.lora_d.scaling)
    return h_d


def _hopper_regime3_down_forward(
    swiglu_out: torch.Tensor,
    row_amax: torch.Tensor,
    binding: _LayerBinding,
    y_down: torch.Tensor,
    seed_d: int | torch.Tensor,
    *,
    hd_out: torch.Tensor | None = None,
    add_lora_b: bool = True,
    base_row: int = 0,
) -> torch.Tensor:
    """Single-pass Hopper rowwise FP8 + in-place dropout from producer-computed ``row_amax``, then down_proj + LoRA."""
    assert binding.fp8 is not None and binding.fp8.down is not None
    sw_q, sw_s = rowwise_fp8_from_amax_and_drop(
        swiglu_out, row_amax, drop_p=binding.drop_d, drop_seed=seed_d, base_row=base_row
    )
    frozen_fp8_mm_nt_prequant_rowwise(sw_q, sw_s, binding.fp8.down, out=y_down)
    del sw_q, sw_s
    h_d = (
        torch.mm(swiglu_out, binding.lora_cache.a_d.t(), out=hd_out)
        if hd_out is not None
        else torch.mm(swiglu_out, binding.lora_cache.a_d.t())
    )
    if add_lora_b:
        fused_lora_b_add_(y_down, h_d, binding.lora_cache.b_d, binding.lora_d.scaling)
    return h_d


def _gu_lora_and_swiglu_forward(
    h2: torch.Tensor | None,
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
    h2_fp8: tuple[torch.Tensor, ...] | None = None,
    row_amax_out: torch.Tensor | None = None,
    precomputed_h_gu: tuple[torch.Tensor, torch.Tensor] | None = None,
    need_h: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Compute ``gate_up`` (including gate/up LoRA-B) and ``swiglu_out`` in one fused HBM pass."""
    lc = binding.lora_cache
    hidden = binding.w_gu.shape[1]
    rows_gu = h2_fp8[0].shape[0] if h2_fp8 is not None else h2.shape[0]
    use_mxfp8_gu_aug = (_mxfp8_aug_tail(binding.fp8, "gu", rows_gu) > 0) or (
        _nvfp4_aug_tail(binding.fp8, "gu", rows_gu) > 0
    )
    if (
        (h2_fp8 is None and h2 is not None and lc.w_gu_aug is not None and h2.shape[1] == hidden + lc.gu_aug_cols)
        or use_mxfp8_gu_aug
    ):
        gate_up, h_g, h_u = _gu_lora_forward(
            h2,
            binding,
            inter,
            seeds_gu=seeds_gu,
            base_row=base_row,
            out=out,
            inplace_h2=inplace_h2,
            h2_drop_buf=h2_drop_buf,
            h2_dropped=h2_dropped,
            h2_fp8=h2_fp8,
            precomputed_h_gu=precomputed_h_gu,
            need_h=need_h,
        )
        if gate_up.is_cuda:
            swiglu_out = _glu_forward(gate_up[:, :inter], gate_up[:, inter:], GluCombine.silu(), out=sw_out)
        else:
            swiglu_out = GluCombine.silu()._eager(gate_up[:, :inter], gate_up[:, inter:])
            if sw_out is not None:
                sw_out.copy_(swiglu_out)
                swiglu_out = sw_out
        if row_amax_out is not None:
            row_amax_out.copy_(swiglu_out.abs().amax(dim=-1).float().view(torch.int32))
        return gate_up, swiglu_out, h_g, h_u

    if h2_fp8 is not None and binding.fp8 is not None and len(h2_fp8) == 3 and binding.fp8.nvfp4_fwd_gu is not None:
        gate_up = nvfp4_frozen_prequant_mm_slice(
            h2_fp8[0], h2_fp8[1], h2_fp8[2], binding.fp8.nvfp4_fwd_gu, dtype=binding.w_gu.dtype, out=out
        )
    elif h2_fp8 is not None and binding.fp8 is not None and binding.fp8.gu is not None:
        gate_up = _prequant_mm_nt(h2_fp8, binding.fp8.gu, out=out)
    else:
        assert h2 is not None
        gate_up = _base_mm_nt(h2, binding.w_gu, binding.fp8, "gu", out=out)
    if precomputed_h_gu is not None:
        h_g, h_u = precomputed_h_gu
    elif binding.drop_gu <= 0.0 or _same_seed(*seeds_gu):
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
        gate_up,
        h_g,
        lc.b_g,
        binding.lora_g.scaling,
        h_u,
        lc.b_u,
        binding.lora_u.scaling,
        sw_out=sw_out,
        row_amax_out=row_amax_out,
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
    h2_fp8: tuple[torch.Tensor, ...] | None = None,
    resident_tiles: tuple[int, ...] = (),
    int8_resident_tiles: bool = False,
    int4_resident_tiles: bool = False,
    save_lora_h: bool = False,
    gu_scratch: torch.Tensor | None = None,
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
    elif inplace_ydown_into_h2 and h2.shape[1] == hidden and h2_fp8 is None:
        y_down = h2
    else:
        y_down = torch.empty((tokens, hidden), device=h2.device, dtype=h2.dtype)
    offload = offload_session is not None and offload_session.has_layer(layer_idx)
    offload_int8 = offload and offload_session.dtype == torch.uint8 and (inter % 128 == 0)
    offload_int4 = offload_int8 and (offload_session.cols == b32_int4_packed_row_bytes(inter))
    res_set = frozenset(resident_tiles)
    use_int8_res = int8_resident_tiles and bool(res_set) and (inter % 128 == 0)
    use_int4_res = use_int8_res and int4_resident_tiles
    has_gu_aug_cols = h2_fp8 is None and lc.w_gu_aug is not None and h2.shape[1] == hidden + lc.gu_aug_cols
    h_gu_all = torch.empty((tokens, r_g + r_u), device=h2.device, dtype=h2.dtype) if save_lora_h else None
    h_d_all = torch.empty((tokens, r_d), device=h2.device, dtype=h2.dtype) if save_lora_h else None
    shared_gu = (binding.drop_gu <= 0.0) or _same_seed(*seeds_gu)
    h_gu_src = h2_dropped if h2_dropped is not None else (h2 if binding.drop_gu <= 0.0 else None)
    if not has_gu_aug_cols and shared_gu and h_gu_src is not None:
        if not h_gu_src.is_cuda and h_gu_src.dtype == torch.bfloat16:
            h_gu_pre: torch.Tensor | None = torch.mm(h_gu_src.float(), lc.a_gu_cat.float().t()).to(h_gu_src.dtype)
            if h_gu_all is not None:
                h_gu_all.copy_(h_gu_pre)
                h_gu_pre = h_gu_all
        elif h_gu_all is not None:
            torch.mm(h_gu_src, lc.a_gu_cat.t(), out=h_gu_all)
            h_gu_pre = h_gu_all
        else:
            h_gu_pre = torch.mm(h_gu_src, lc.a_gu_cat.t())
    else:
        h_gu_pre = None
    gu_tail_full = _mxfp8_aug_tail(binding.fp8, "gu", min(tile, tokens))
    nvfp4_gu_tail_full = _nvfp4_aug_tail(binding.fp8, "gu", min(tile, tokens))
    h2_fp8_aug_prepacked = False
    if (
        gu_tail_full > 0
        and h2_fp8 is not None
        and len(h2_fp8) == 2
        and h_gu_pre is not None
        and h2_fp8[0].shape[1] == hidden + gu_tail_full
    ):
        pack_mxfp8_tail_slice(h_gu_pre, h2_fp8[0], h2_fp8[1], k_base=hidden, r_pad=gu_tail_full)
        h2_fp8_aug_prepacked = True
    elif (
        nvfp4_gu_tail_full > 0
        and h2_fp8 is not None
        and len(h2_fp8) == 3
        and h_gu_pre is not None
        and h2_fp8[0].shape[1] == (hidden + nvfp4_gu_tail_full) // 2
    ):
        pack_nvfp4_tail_slice(h_gu_pre, h2_fp8[0], h2_fp8[1], h2_fp8[2], k_base=hidden, r_pad=nvfp4_gu_tail_full)
        h2_fp8_aug_prepacked = True
    defer_down_lora_b = (
        (h_d_all is not None)
        and (_mxfp8_aug_tail(binding.fp8, "down", min(tile, tokens)) == 0)
        and (_nvfp4_aug_tail(binding.fp8, "down", min(tile, tokens)) == 0)
    )
    owns_gu_scratch = gu_scratch is None
    saved_res: dict[int, torch.Tensor] = {}
    tile_indices = offload_session.forward_tiles(layer_idx) if offload else range((tokens + tile - 1) // tile)
    for ti in tile_indices:
        t0 = ti * tile
        t1 = min(t0 + tile, tokens)
        rows = t1 - t0
        is_res = ti in res_set
        is_host_tile = (not is_res) and offload and not offload_session.replays_tile(ti, layer_idx)
        use_int8_host = is_host_tile and offload_int8
        if (is_res and use_int8_res) or use_int8_host:
            if offload and not offload_int8:
                gu_dst = offload_session.acquire_fwd_slot(layer_idx, ti, rows)
            else:
                if gu_scratch is None:
                    gu_scratch = torch.empty((min(tile, tokens), 2 * inter), device=h2.device, dtype=h2.dtype)
                gu_dst = gu_scratch[:rows]
        elif is_res:
            gu_dst = torch.empty((rows, 2 * inter), device=h2.device, dtype=h2.dtype)
        elif offload and not offload_int8:
            gu_dst = offload_session.acquire_fwd_slot(layer_idx, ti, rows)
        elif offload_int8:
            if gu_scratch is None:
                gu_scratch = torch.empty((min(tile, tokens), 2 * inter), device=h2.device, dtype=h2.dtype)
            gu_dst = gu_scratch[:rows]
        else:
            gu_dst = None
        sw_dst = sw_buf[:rows] if (sw_buf is not None and sw_buf.shape[0] >= rows) else None
        need_h_tile = save_lora_h and not has_gu_aug_cols
        h2_dropped_t = h2_dropped[t0:t1] if h2_dropped is not None else None
        pre_h_t = (h_gu_pre[t0:t1, :r_g], h_gu_pre[t0:t1, r_g:]) if h_gu_pre is not None else None
        if h2_fp8 is not None and binding.fp8 is not None and rows >= binding.fp8.min_m:
            if len(h2_fp8) == 3:
                h2_q, h2_s, h2_sg = h2_fp8
                if t0 % 128 == 0:
                    m_pad_t = ((rows + 127) // 128) * 128
                    h2_fp8_t: tuple[torch.Tensor, ...] | None = (h2_q[t0:t1], h2_s[t0 : t0 + m_pad_t], h2_sg)
                else:
                    h2_fp8_t = None
            else:
                h2_q, h2_s = h2_fp8
                if h2_s.ndim == 3:
                    h2_fp8_t = (h2_q[t0:t1], h2_s[ti].t()[:rows, :])
                elif h2_s.dtype == torch.float8_e8m0fnu:
                    if t0 % 128 == 0:
                        m_pad_t = ((rows + 127) // 128) * 128
                        h2_fp8_t = (h2_q[t0:t1], h2_s[t0 : t0 + m_pad_t])
                    else:
                        h2_fp8_t = None
                else:
                    h2_fp8_t = (h2_q[t0:t1], h2_s[t0:t1])
        else:
            h2_fp8_t = None
        if (is_res and use_int8_res) or use_int8_host:
            tile_is_int4 = offload_int4 if use_int8_host else (is_res and use_int4_res)
            # 4-in-1 SwiGLU + (B128-INT8 or B32-INT4) + delayed NVFP4 + fmix32-Drop keeps L00..L15 single-pass on 32k.
            use_b128_nvfp4_down = (
                not has_gu_aug_cols
                and binding.fp8 is not None
                and binding.fp8.nvfp4_fwd_down is not None
                and _can_fused_swiglu_fp8_down(binding, rows, inter, h2.device, h2.dtype)
            )
            use_b128_mxfp8_down = (
                not use_b128_nvfp4_down
                and not has_gu_aug_cols
                and binding.fp8 is not None
                and binding.fp8.nvfp4_fwd_down is None
                and binding.fp8.down is not None
                and binding.fp8.down.backend == "mxfp8"
                and _can_fused_swiglu_fp8_down(binding, rows, inter, h2.device, h2.dtype)
            )
            use_hopper_b128_fused = (
                not use_b128_nvfp4_down
                and not use_b128_mxfp8_down
                and not use_int8_host
                and not has_gu_aug_cols
                and h2.is_cuda
                and not _is_blackwell(h2.device)
                and h2.dtype in (torch.bfloat16, torch.float16)
                and r_g == r_u
                and r_g >= 16
                and rows >= 16
            )
            if use_hopper_b128_fused:
                if h2_fp8_t is not None and binding.fp8 is not None and binding.fp8.gu is not None:
                    gu_t = _prequant_mm_nt(h2_fp8_t, binding.fp8.gu, out=gu_dst)
                else:
                    gu_t = _base_mm_nt(h2[t0:t1], binding.w_gu, binding.fp8, "gu", out=gu_dst)
                if pre_h_t is not None:
                    hg_t, hu_t = pre_h_t
                elif binding.drop_gu <= 0.0 or _same_seed(*seeds_gu):
                    if h2_dropped_t is not None:
                        h2_d_t = h2_dropped_t
                    else:
                        h2_d_t = (
                            stateless_dropout_(h2[t0:t1], binding.drop_gu, seeds_gu[0], base_row=t0)
                            if inplace_h2
                            else stateless_dropout(h2[t0:t1], binding.drop_gu, seeds_gu[0], base_row=t0)
                        )
                    h_gu_t = torch.mm(h2_d_t, lc.a_gu_cat.t())
                    hg_t, hu_t = h_gu_t[:, :r_g], h_gu_t[:, r_g:]
                else:
                    hg_t, hu_t = fused_masked_lora_a_fwd(
                        h2[t0:t1], (lc.a_g, lc.a_u), drop_p=binding.drop_gu, seeds=seeds_gu, base_row=t0
                    )
                quant_lora_fn = fused_lora_b_swiglu_quant_b32_int4 if tile_is_int4 else fused_lora_b_swiglu_quant_b128
                sw_t, packed_u8 = quant_lora_fn(
                    gu_t,
                    hg_t,
                    lc.b_g,
                    binding.lora_g.scaling,
                    hu_t,
                    lc.b_u,
                    binding.lora_u.scaling,
                    sw_out=sw_dst,
                )
                saved_res[ti] = packed_u8
                if h_gu_all is not None and h_gu_pre is not h_gu_all:
                    h_gu_all[t0:t1, :r_g].copy_(hg_t)
                    h_gu_all[t0:t1, r_g:].copy_(hu_t)
                del hg_t, hu_t, gu_t
            else:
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
                    h2_fp8=h2_fp8_t,
                    h2_fp8_aug_ready=h2_fp8_aug_prepacked,
                    precomputed_h_gu=pre_h_t,
                    need_h=need_h_tile,
                )
                if h_gu_all is not None and h_gu_pre is not h_gu_all:
                    if has_gu_aug_cols:
                        h_gu_all[t0:t1].copy_(h2[t0:t1, hidden:])
                    else:
                        h_gu_all[t0:t1, :r_g].copy_(hg_t)
                        h_gu_all[t0:t1, r_g:].copy_(hu_t)
                del hg_t, hu_t
                if use_b128_nvfp4_down or use_b128_mxfp8_down:
                    host_slot = offload_session.acquire_fwd_slot(layer_idx, ti, rows) if use_int8_host else None
                    assert binding.fp8 is not None
                    down_tail = 0
                    if use_b128_nvfp4_down:
                        assert binding.fp8.nvfp4_fwd_down is not None
                        nvfp4_down_tail = _nvfp4_aug_tail(binding.fp8, "down", rows)
                        d_plan = prepare_nvfp4_delayed_prequant(
                            binding.fp8.nvfp4_fwd_down,
                            rows,
                            device=gu_t.device,
                            check_bwd_role=False,
                            headroom=NVFP4_FWD_DELAYED_HEADROOM,
                            pack_tail=nvfp4_down_tail > 0,
                        )
                        assert d_plan is not None
                        sw_drop_t, packed_u8 = fused_swiglu_fwd_nvfp4_drop(
                            gu_t,
                            plan=d_plan,
                            sw_out=sw_dst,
                            packed_out=host_slot,
                            save_b128=not tile_is_int4,
                            save_b32_int4=tile_is_int4,
                            drop_p=binding.drop_d,
                            drop_seed=seed_d,
                            base_row=t0,
                        )
                    else:
                        down_tail = _mxfp8_aug_tail(binding.fp8, "down", rows)
                        fwd_mxfp8_fn = (
                            fused_swiglu_fwd_b32_int4_fp8_drop if tile_is_int4 else fused_swiglu_fwd_b128_fp8_drop
                        )
                        sw_drop_t, sw_q_t, sw_sf_t, packed_u8 = fwd_mxfp8_fn(
                            gu_t,
                            sw_out=sw_dst,
                            packed_out=host_slot,
                            drop_p=binding.drop_d,
                            drop_seed=seed_d,
                            base_row=t0,
                            k_pad_tail=down_tail,
                        )
                    if use_int8_host:
                        offload_session.commit_fwd_tile(layer_idx, ti, rows)
                    else:
                        assert packed_u8 is not None
                        saved_res[ti] = packed_u8
                    del gu_t
                    yd_t = y_down[t0:t1]
                    if use_b128_nvfp4_down:
                        assert binding.fp8.nvfp4_fwd_down is not None
                        if nvfp4_down_tail > 0:
                            hd_t = (
                                torch.mm(sw_drop_t, lc.a_d.t(), out=h_d_all[t0:t1])
                                if h_d_all is not None
                                else torch.mm(sw_drop_t, lc.a_d.t())
                            )
                            pack_nvfp4_tail_slice(
                                hd_t,
                                d_plan.out_q,
                                d_plan.out_sf,
                                d_plan.s_glob_buf,
                                k_base=inter,
                                r_pad=nvfp4_down_tail,
                            )
                            nvfp4_frozen_bwd_mm_prequant(d_plan, binding.fp8.nvfp4_fwd_down, dtype=yd_t.dtype, out=yd_t)
                            del d_plan, sw_drop_t, hd_t
                            continue
                        nvfp4_frozen_bwd_mm_prequant(d_plan, binding.fp8.nvfp4_fwd_down, dtype=yd_t.dtype, out=yd_t)
                        del d_plan
                    elif down_tail > 0:
                        assert binding.fp8.down is not None
                        hd_t = (
                            torch.mm(sw_drop_t, lc.a_d.t(), out=h_d_all[t0:t1])
                            if h_d_all is not None
                            else torch.mm(sw_drop_t, lc.a_d.t())
                        )
                        pack_mxfp8_tail_slice(hd_t, sw_q_t, sw_sf_t, k_base=inter, r_pad=down_tail)
                        frozen_fp8_mm_nt_prequant(sw_q_t, sw_sf_t, binding.fp8.down, out=yd_t)
                        del sw_q_t, sw_sf_t, sw_drop_t, hd_t
                        continue
                    else:
                        assert binding.fp8.down is not None
                        frozen_fp8_mm_nt_prequant(sw_q_t, sw_sf_t, binding.fp8.down, out=yd_t)
                        del sw_q_t, sw_sf_t
                    hd_t = (
                        torch.mm(sw_drop_t, lc.a_d.t(), out=h_d_all[t0:t1])
                        if h_d_all is not None
                        else torch.mm(sw_drop_t, lc.a_d.t())
                    )
                    if not defer_down_lora_b:
                        fused_lora_b_add_(yd_t, hd_t, lc.b_d, binding.lora_d.scaling)
                    del sw_drop_t, hd_t
                    continue
                glu_quant_fn = fused_glu_fwd_and_quant_b32_int4 if tile_is_int4 else fused_glu_fwd_and_quant_b128
                if use_int8_host:
                    host_slot = offload_session.acquire_fwd_slot(layer_idx, ti, rows)
                    sw_t, _ = glu_quant_fn(gu_t, sw_out=sw_dst, packed_out=host_slot)
                    offload_session.commit_fwd_tile(layer_idx, ti, rows)
                else:
                    sw_t, packed_u8 = glu_quant_fn(gu_t, sw_out=sw_dst)
                    saved_res[ti] = packed_u8
                del gu_t
        else:
            use_fused_fp8_down = not has_gu_aug_cols and _can_fused_swiglu_fp8_down(
                binding, rows, inter, h2.device, h2.dtype
            )
            if use_fused_fp8_down:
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
                    h2_fp8=h2_fp8_t,
                    h2_fp8_aug_ready=h2_fp8_aug_prepacked,
                    precomputed_h_gu=pre_h_t,
                    need_h=need_h_tile,
                )
                if h_gu_all is not None and h_gu_pre is not h_gu_all:
                    h_gu_all[t0:t1, :r_g].copy_(hg_t)
                    h_gu_all[t0:t1, r_g:].copy_(hu_t)
                del hg_t, hu_t
                if offload:
                    offload_session.commit_fwd_tile(layer_idx, ti, rows)
                yd_t = y_down[t0:t1]
                _fused_swiglu_fp8_down_forward(
                    gu_t,
                    binding,
                    yd_t,
                    seed_d,
                    sw_dst=sw_dst,
                    hd_out=(h_d_all[t0:t1] if h_d_all is not None else None),
                    add_lora_b=(not defer_down_lora_b),
                    base_row=t0,
                )
                if is_res:
                    saved_res[ti] = gu_t
                else:
                    del gu_t
                continue
            use_hopper_r3 = (not has_gu_aug_cols) and _can_hopper_regime3_swiglu_down(
                binding, rows, inter, h2.device, h2.dtype
            )
            r3_amax = torch.empty((rows,), device=h2.device, dtype=torch.int32) if use_hopper_r3 else None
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
                h2_fp8=h2_fp8_t,
                row_amax_out=r3_amax,
                precomputed_h_gu=pre_h_t,
                need_h=need_h_tile,
            )
            if h_gu_all is not None and h_gu_pre is not h_gu_all:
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
            if r3_amax is not None:
                yd_t = y_down[t0:t1]
                _hopper_regime3_down_forward(
                    sw_t,
                    r3_amax,
                    binding,
                    yd_t,
                    seed_d,
                    hd_out=(h_d_all[t0:t1] if h_d_all is not None else None),
                    add_lora_b=(not defer_down_lora_b),
                    base_row=t0,
                )
                del sw_t, r3_amax
                continue
        yd_t = y_down[t0:t1]
        _base_mm_nt(sw_t, binding.w_down, binding.fp8, "down", out=yd_t)
        hd_t = fused_drop_mm_fwd(
            sw_t,
            lc.a_d,
            binding.drop_d,
            seed_d,
            base_row=t0,
            inplace_x=True,
            out=(h_d_all[t0:t1] if h_d_all is not None else None),
        )
        if not defer_down_lora_b:
            fused_lora_b_add_(yd_t, hd_t, lc.b_d, binding.lora_d.scaling)
        del sw_t, hd_t
    if defer_down_lora_b:
        assert h_d_all is not None
        fused_lora_b_add_(y_down, h_d_all, lc.b_d, binding.lora_d.scaling)
    del h_gu_pre
    if owns_gu_scratch:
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
    h2: torch.Tensor | None,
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
    reuse_d_y_down: bool = False,
    h2_already_dropped: bool = False,
    retain_graph: bool = False,
    dyd_row_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    """Stream MLP backward + gate/up replay (or async-prefetched / resident HBM tiles) in token tiles, accumulating
    LoRA gradients in fp32 with exact tile-invariant Philox dropout masks via global ``base_row`` offsets."""
    # With all gate tiles and both ranks saved, dropped h2 can be emitted after the final tile.
    like = d_y_down if h2 is None else h2
    tokens = like.shape[0]
    lc = binding.lora_cache
    dt = like.dtype
    shared_gu = h2 is None or (binding.drop_gu <= 0.0) or (seeds_gu[0] == seeds_gu[1])
    r_g = lc.a_g.shape[0]
    r_u = lc.a_u.shape[0]
    s_g = binding.lora_g.scaling
    s_u = binding.lora_u.scaling
    s_d = binding.lora_d.scaling
    s_gu = (s_g, s_u)
    has_saved_h_gu = saved_h_g is not None and saved_h_u is not None
    hidden = like.shape[1]
    r_d = lc.a_d.shape[0]
    down_bwd_aug = (
        _nvfp4_bwd_aug_entry(binding.fp8, "down", like.device)
        if (dyd_row_fp8 is None and like.is_cuda and binding.lora_d.b.dtype == dt)
        else None
    )
    down_fp8_aug = (
        _fp8_bwd_aug_entry(binding.fp8, "down")
        if (down_bwd_aug is None and like.is_cuda and lc.b_d.dtype == dt)
        else None
    )
    gu_bwd_aug = (
        _nvfp4_bwd_aug_entry(binding.fp8, "gu", like.device)
        if (shared_gu and like.is_cuda and lc.b_g.dtype == dt and lc.b_u.dtype == dt)
        else None
    )
    gu_fp8_aug = (
        _fp8_bwd_aug_entry(binding.fp8, "gu")
        if (
            gu_bwd_aug is None
            and shared_gu
            and tokens <= 16384
            and like.is_cuda
            and lc.b_g.dtype == dt
            and lc.b_u.dtype == dt
        )
        else None
    )
    if gu_bwd_aug is not None:
        d_h2_aug: torch.Tensor | None = torch.empty((tokens, gu_bwd_aug.n_dim), device=like.device, dtype=dt)
        d_h2 = d_h2_aug[:, :hidden]
        dh_gu_all: torch.Tensor | None = d_h2_aug[:, hidden : hidden + r_g + r_u]
    elif gu_fp8_aug is not None:
        d_h2_aug = torch.empty((tokens, gu_fp8_aug.k + gu_fp8_aug.n_bwd_aug_tail), device=like.device, dtype=dt)
        d_h2 = d_h2_aug[:, :hidden]
        dh_gu_all = d_h2_aug[:, hidden : hidden + r_g + r_u]
    else:
        d_h2_aug = None
        # Each tile finishes reading d_y_down[t0:t1] before writing d_h2[t0:t1], so reusing d_y_down saves one hidden slab.
        d_h2 = (
            d_y_down
            if (
                reuse_d_y_down
                and d_y_down.shape == like.shape
                and d_y_down.dtype == dt
                and d_y_down.is_contiguous()
                and (h2 is None or d_y_down.data_ptr() != h2.data_ptr())
            )
            else torch.empty_like(like)
        )
        dh_gu_all = torch.empty((tokens, r_g + r_u), device=like.device, dtype=dt) if shared_gu else None
    d_a_d = torch.zeros_like(binding.lora_d.a, dtype=torch.float32)
    if saved_h_d is not None:
        d_b_d_out = _scaled_mm_grad(d_y_down.t(), saved_h_d, s_d, b_d_dtype)
        d_b_d = None
    else:
        d_b_d_out = None
        d_b_d = torch.zeros_like(binding.lora_d.b, dtype=torch.float32)
    if like.is_cuda and r_g == r_u:
        d_b_gu = torch.zeros((2, inter, r_g), device=like.device, dtype=torch.float32)
        d_b_g, d_b_u = d_b_gu[0], d_b_gu[1]
    else:
        d_b_gu = None
        d_b_g = torch.zeros_like(binding.lora_g.b, dtype=torch.float32)
        d_b_u = torch.zeros_like(binding.lora_u.b, dtype=torch.float32)
    d_hd_all = None if (down_bwd_aug is not None or down_fp8_aug is not None) else _scaled_mm_grad(d_y_down, lc.b_d, s_d, dt)
    if shared_gu:
        d_a_gu: torch.Tensor | None = None
        d_a_g = d_a_u = None
    else:
        d_a_gu = None
        d_a_g = torch.zeros_like(binding.lora_g.a, dtype=torch.float32)
        d_a_u = torch.zeros_like(binding.lora_u.a, dtype=torch.float32)
    offload = offload_session is not None and offload_session.has_layer(layer_idx)
    if offload and retain_graph:
        offload_session.preserve_terminal_tiles()
    offload_int8 = offload and offload_session.dtype == torch.uint8
    res_indices = frozenset(resident_tiles) if resident_tiles else frozenset()
    for ti, t0 in enumerate(range(0, tokens, tile)):
        t1 = min(t0 + tile, tokens)
        rows = t1 - t0
        h2_t = None if h2 is None else h2[t0:t1]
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
            gu_t = offload_session.acquire_bwd_tile(layer_idx, ti, rows)
            hg_t = hu_t = None
        else:
            assert h2_t is not None
            dest = offload_session.acquire_replay_slot(layer_idx, ti, rows) if (offload and not offload_int8) else None
            gu_t, hg_t, hu_t = _gu_lora_forward(
                h2_t, binding, inter, seeds_gu=seeds_gu, base_row=t0, out=dest, inplace_h2=shared_gu
            )
        fp8 = binding.fp8
        if down_bwd_aug is not None:
            d_sw_raw = nvfp4_frozen_bwd_mm(
                dyd_t, binding.w_down, role="down", packed=down_bwd_aug, mode_override=_binding_nvfp4_bwd_mode(binding)
            )
            if d_sw_raw.shape[1] == down_bwd_aug.n_dim:
                d_sw_t = d_sw_raw[:, :inter]
                d_hd_t = d_sw_raw[:, inter : inter + r_d]
            else:
                d_sw_t = d_sw_raw
                d_hd_t = _scaled_mm_grad(dyd_t, lc.b_d, s_d, dt)
        elif (
            dyd_row_fp8 is not None
            and fp8 is not None
            and fp8.down is not None
            and rows >= fp8.min_m
            and rows % 16 == 0
        ):
            if down_fp8_aug is not None:
                d_sw_raw = frozen_fp8_mm_nn_prequant_rowwise(
                    dyd_row_fp8[0][t0:t1], dyd_row_fp8[1][t0:t1], down_fp8_aug, want_aug=True
                )
                d_sw_t = d_sw_raw[:, :inter]
                d_hd_t = d_sw_raw[:, inter : inter + r_d]
            else:
                d_sw_t = frozen_fp8_mm_nn_prequant_rowwise(dyd_row_fp8[0][t0:t1], dyd_row_fp8[1][t0:t1], fp8.down)
                assert d_hd_all is not None
                d_hd_t = d_hd_all[t0:t1]
        elif down_fp8_aug is not None:
            assert fp8 is not None
            d_sw_raw = frozen_fp8_mm_nn(dyd_t, down_fp8_aug, binding.w_down, min_m=fp8.min_m, want_aug=True)
            if d_sw_raw.shape[1] == down_fp8_aug.k + down_fp8_aug.n_bwd_aug_tail:
                d_sw_t = d_sw_raw[:, :inter]
                d_hd_t = d_sw_raw[:, inter : inter + r_d]
            else:
                d_sw_t = d_sw_raw
                d_hd_t = _scaled_mm_grad(dyd_t, lc.b_d, s_d, dt)
        else:
            d_sw_t = _base_mm_nn(dyd_t, binding.w_down, fp8, "down", nvfp4_mode=binding.nvfp4_bwd_mode)
            assert d_hd_all is not None
            d_hd_t = d_hd_all[t0:t1]
        _add_dropped_mm_(d_sw_t, d_hd_t, lc.a_d, binding.drop_d, seed_d, base_row=t0)
        dgu_amax_t: torch.Tensor | None = None
        gu_nvfp4_entry = binding.fp8.nvfp4_gu if binding.fp8 is not None else None
        gu_nvfp4_plan = None
        if like.is_cuda and inter >= 4096 and inter % 64 == 0:
            gu_nvfp4_plan = prepare_nvfp4_delayed_prequant(
                gu_nvfp4_entry, rows, role="gu", device=like.device, mode_override=_binding_nvfp4_bwd_mode(binding)
            )
        if gu_t.dtype == torch.uint8:
            if gu_nvfp4_plan is None and _can_hopper_regime3_swiglu_bwd(binding, rows, 2 * inter, like.device, dt):
                dgu_amax_t = torch.empty((rows,), device=like.device, dtype=torch.int32)
            bwd_packed_fn = (
                fused_b32_int4_swiglu_packed_bwd_with_out
                if (inter % 128 == 0 and gu_t.shape[1] == b32_int4_packed_row_bytes(inter))
                else fused_b128_swiglu_packed_bwd_with_out
            )
            d_gu_t = bwd_packed_fn(
                gu_t,
                d_sw_t,
                write_swiglu_inplace=True,
                drop_p=binding.drop_d,
                drop_seed=seed_d,
                base_row=t0,
                row_amax_out=dgu_amax_t,
                nvfp4_plan=gu_nvfp4_plan,
            )
        else:
            if gu_nvfp4_plan is None and _can_hopper_regime3_swiglu_bwd(binding, rows, 2 * inter, like.device, dt):
                dgu_amax_t = torch.empty((rows,), device=like.device, dtype=torch.int32)
            d_gu_t = fused_swiglu_packed_bwd_with_out(
                gu_t,
                d_sw_t,
                write_swiglu_inplace=True,
                inplace_gate_up=(is_resident and inplace_resident_gu),
                drop_p=binding.drop_d,
                drop_seed=seed_d,
                base_row=t0,
                row_amax_out=dgu_amax_t,
                nvfp4_plan=gu_nvfp4_plan,
            )
        sw_t = d_sw_t
        del d_sw_t
        if is_resident:
            del gu_t
        elif restore or (offload and not offload_int8):
            next_slot_free = ((ti + 2) in res_indices) or (
                offload_int8 and (ti + 2) < offload_session.n_tiles and offload_session.replays_tile(ti + 2, layer_idx)
            )
            offload_session.release_bwd_tile(layer_idx, ti, next_slot_free=next_slot_free)
        else:
            if offload:
                offload_session.prefetch_after_resident_tile(layer_idx, ti)
            del gu_t
        if d_b_d is not None:
            hd_t = torch.mm(sw_t, lc.a_d.t())
            mm_fp32(dyd_t.t(), hd_t, out=d_b_d)
            del hd_t
        mm_fp32(d_hd_t.t(), sw_t, out=d_a_d)
        del d_hd_t, sw_t

        dh2_t = d_h2[t0:t1]
        dh_gu_computed = False
        if d_h2_aug is not None and gu_bwd_aug is not None:
            dh2_aug_t = d_h2_aug[t0:t1]
            if gu_nvfp4_plan is not None:
                nvfp4_frozen_bwd_mm_prequant(gu_nvfp4_plan, gu_bwd_aug, dtype=dt, out=dh2_aug_t)
                del gu_nvfp4_plan
                dh_gu_computed = True
            else:
                res_aug = nvfp4_frozen_bwd_mm(
                    d_gu_t,
                    binding.w_gu,
                    role="gu",
                    packed=gu_bwd_aug,
                    mode_override=_binding_nvfp4_bwd_mode(binding),
                    out=(dh2_aug_t if (rows >= 16 and rows % 16 == 0) else None),
                )
                if res_aug is dh2_aug_t or res_aug.shape[1] == gu_bwd_aug.n_dim:
                    if res_aug is not dh2_aug_t:
                        dh2_aug_t.copy_(res_aug)
                    dh_gu_computed = True
                else:
                    dh2_t.copy_(res_aug)
        elif d_h2_aug is not None and gu_fp8_aug is not None:
            dh2_aug_t = d_h2_aug[t0:t1]
            if dgu_amax_t is not None:
                _hopper_regime3_gu_bwd(d_gu_t, dgu_amax_t, binding, out=dh2_aug_t, want_aug=True)
                del dgu_amax_t
                dh_gu_computed = True
            else:
                assert binding.fp8 is not None
                res_aug = frozen_fp8_mm_nn(
                    d_gu_t,
                    gu_fp8_aug,
                    binding.w_gu,
                    min_m=binding.fp8.min_m,
                    out=(dh2_aug_t if (rows >= 16 and rows % 16 == 0) else None),
                    want_aug=True,
                )
                if res_aug is dh2_aug_t or res_aug.shape[1] == gu_fp8_aug.k + gu_fp8_aug.n_bwd_aug_tail:
                    if res_aug is not dh2_aug_t:
                        dh2_aug_t.copy_(res_aug)
                    dh_gu_computed = True
                else:
                    dh2_t.copy_(res_aug)
        elif gu_nvfp4_plan is not None and gu_nvfp4_entry is not None:
            if gu_nvfp4_entry.n_aug_tail > 0:
                dh2_t.copy_(nvfp4_frozen_bwd_mm_prequant(gu_nvfp4_plan, gu_nvfp4_entry, dtype=dt)[:, :hidden])
            else:
                nvfp4_frozen_bwd_mm_prequant(gu_nvfp4_plan, gu_nvfp4_entry, dtype=dt, out=dh2_t)
            del gu_nvfp4_plan
        elif dgu_amax_t is not None:
            _hopper_regime3_gu_bwd(d_gu_t, dgu_amax_t, binding, out=dh2_t)
            del dgu_amax_t
        else:
            _base_mm_nn(d_gu_t, binding.w_gu, binding.fp8, "gu", nvfp4_mode=binding.nvfp4_bwd_mode, out=dh2_t)
        if shared_gu:
            assert dh_gu_all is not None
            dh_gu_t = dh_gu_all[t0:t1]
            if not dh_gu_computed:
                if (
                    d_gu_t.is_cuda
                    and r_g == r_u
                    and d_gu_t.stride(1) == 1
                    and lc.b_g.dtype == dt
                    and lc.b_u.dtype == dt
                ):
                    dy_n = d_gu_t.as_strided((2, rows, inter), (inter, d_gu_t.stride(0), 1))
                    dh_view = dh_gu_t.as_strided(
                        (2, rows, r_g), (r_g, dh_gu_t.stride(0), 1), storage_offset=dh_gu_t.storage_offset()
                    )
                    if lc.b_gu_scaled_view is not None:
                        torch.bmm(dy_n, lc.b_gu_scaled_view, out=dh_view)
                    elif s_g == s_u:
                        torch.baddbmm(
                            _zero_1x1x1(like.device, dt),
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
                    _scaled_mm_into(d_gu_t[:, :inter], lc.b_g, s_g, dh_gu_t[:, :r_g])
                    _scaled_mm_into(d_gu_t[:, inter:], lc.b_u, s_u, dh_gu_t[:, r_g:])
            if has_saved_gu:
                if not h2_already_dropped:
                    assert h2_t is not None
                    stateless_dropout_(h2_t, binding.drop_gu, seeds_gu[0], base_row=t0)
                if has_saved_h_gu:
                    hg_t, hu_t = saved_h_g[t0:t1], saved_h_u[t0:t1]
                else:
                    assert h2_t is not None
                    h_gu_t = torch.mm(h2_t, lc.a_gu_cat.t())
                    hg_t, hu_t = h_gu_t[:, :r_g], h_gu_t[:, r_g:]
            elif has_saved_h_gu:
                hg_t, hu_t = saved_h_g[t0:t1], saved_h_u[t0:t1]
            _accum_db_gu_tile(d_gu_t, hg_t, hu_t, inter, r_g, dt, d_b_gu, d_b_g, d_b_u)
            del d_gu_t, dh_gu_t, hg_t, hu_t
        else:
            assert h2_t is not None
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

    del d_hd_all
    deferred_dh_gu = None
    if shared_gu:
        assert dh_gu_all is not None
        _add_dropped_mm_(d_h2, dh_gu_all, lc.a_gu_cat, binding.drop_gu, seeds_gu[0])
        if h2 is None:
            deferred_dh_gu = (dh_gu_all, r_g)
        else:
            d_a_gu = mm_fp32(dh_gu_all.t(), h2)
        del dh_gu_all

    if offload and not retain_graph:
        offload_session.release_layer(layer_idx)

    if s_g != 1.0:
        d_b_g.mul_(s_g)
    if s_u != 1.0:
        d_b_u.mul_(s_u)
    if d_b_d_out is None:
        if s_d != 1.0:
            d_b_d.mul_(s_d)
        d_b_d_out = d_b_d.to(b_d_dtype)
    if deferred_dh_gu is not None:
        d_a_g_out = d_a_u_out = None
    elif shared_gu:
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
        deferred_dh_gu,
    )


def _as_stacked_pair(h0: torch.Tensor, h1: torch.Tensor, r: int) -> torch.Tensor:
    """View two adjacent rank-``r`` LoRA activations as a strided ``(2, T, r)`` batch when contiguous, else stack."""
    if (
        h0.untyped_storage().data_ptr() == h1.untyped_storage().data_ptr()
        and h1.storage_offset() == h0.storage_offset() + r
        and h0.stride(0) == h1.stride(0)
        and h0.stride(0) >= 2 * r
        and h0.stride(1) == 1
        and h1.stride(1) == 1
    ):
        return h0.as_strided((2, h0.shape[0], r), (r, h0.stride(0), 1), storage_offset=h0.storage_offset())
    return torch.stack((h0, h1), dim=0)


def _in_norm_qkv_rope_fwd(
    x_2d: torch.Tensor, binding: _LayerBinding, cos: torch.Tensor | None, sin: torch.Tensor | None,
    batch: int, seq_len: int, q_cols: int, k_cols: int, seeds_qkv: tuple, shared_qkv: bool,
    fwd_arena: _ForwardTransientArena | None,
):
    prefetched = fwd_arena.prefetched_h1 if fwd_arena is not None else None
    h1_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
    if prefetched is not None:
        fwd_arena.prefetched_h1 = None
        if len(prefetched) == 4:
            h1, h1_drop_pre, rstd_in, h1_fp8 = prefetched
        else:
            h1_raw, h1_drop_pre, rstd_in = prefetched
            if isinstance(h1_raw, tuple):
                h1, h1_fp8 = None, h1_raw
            else:
                h1 = h1_raw
        use_h1_dual = h1_drop_pre is not None
        if (
            h1 is not None
            and h1_fp8 is not None
            and _can_producer_fp8(binding, x_2d.shape[0], x_2d.shape[1], "qkvg", x_2d.device, x_2d.dtype) is None
        ):
            h1_fp8 = None
    else:
        use_h1_dual = fwd_arena is not None and fwd_arena.h1_drop is not None and binding.drop_qkv > 0.0 and shared_qkv
        h1_drop_pre = fwd_arena.h1_drop if use_h1_dual else None
        h1, rstd_in = centered_rmsnorm_fwd(
            x_2d, binding.w_in, binding.eps_in, out=(fwd_arena.h1 if fwd_arena is not None else None),
            drop_out=h1_drop_pre, drop_p=(binding.drop_qkv if use_h1_dual else 0.0), drop_seed=seeds_qkv[0],
        )
    qkvg, h_q, h_k, h_v = _qkv_lora_forward(
        h1, binding, q_cols, k_cols, seeds_qkv=seeds_qkv, inplace_h1=not use_h1_dual,
        h1_dropped=h1_drop_pre, h1_fp8=h1_fp8, out=(fwd_arena.qkvg if fwd_arena is not None else None),
    )
    del h1, h1_fp8, h1_drop_pre
    q_rot, k_rot, v_out, q_rstd, k_rstd = fused_qkv_qk_norm_scale_rope_fwd(
        qkvg, cos, sin, batch=batch, seq_len=seq_len, n_q_heads=binding.n_q_heads,
        n_kv_heads=binding.n_kv_heads, head_dim=binding.head_dim, qk_eps=binding.qk_eps, qk_scale=binding.qk_scale,
    )
    return qkvg, q_rot, k_rot, v_out, q_rstd, k_rstd, rstd_in, h_q, h_k, h_v


def _o_proj_fwd(
    gated_attn: torch.Tensor | None, gated_aug: torch.Tensor | None, o_dual_buf: torch.Tensor | None,
    binding: _LayerBinding, q_cols: int, seed_o: int | torch.Tensor, fwd_arena: _ForwardTransientArena | None,
    *,
    gated_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    h_o_precomputed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    lc = binding.lora_cache
    if gated_aug is not None:
        if o_dual_buf is not None:
            torch.mm(o_dual_buf, lc.a_o.t(), out=gated_aug[:, q_cols:])
        else:
            assert gated_attn is not None
            fused_drop_mm_fwd(
                gated_attn, lc.a_o, binding.drop_o, seed_o, inplace_x=False,
                out=gated_aug[:, q_cols:], drop_buf=(fwd_arena.o_drop_buf if fwd_arena is not None else None),
            )
        return torch.mm(gated_aug, lc.w_o_aug.t()), gated_aug[:, q_cols:].clone()
    rows = gated_fp8[0].shape[0] if gated_fp8 is not None else gated_attn.shape[0]
    o_tail = _mxfp8_aug_tail(binding.fp8, "o", rows)
    if o_tail > 0:
        assert binding.fp8 is not None and binding.fp8.o is not None
        if gated_fp8 is not None and gated_fp8[0].shape[1] == q_cols + o_tail:
            gq, gsf = gated_fp8
        else:
            assert gated_attn is not None
            gq, gsf = cast_1x32_mxfp8_swizzled(gated_attn, floor=1e-4, k_pad_tail=o_tail)
        if h_o_precomputed is not None:
            h_o = h_o_precomputed
        else:
            h_o = (
                torch.mm(o_dual_buf, lc.a_o.t())
                if o_dual_buf is not None
                else fused_drop_mm_fwd(gated_attn, lc.a_o, binding.drop_o, seed_o, inplace_x=True)
            )
        pack_mxfp8_tail_slice(h_o, gq, gsf, k_base=q_cols, r_pad=o_tail)
        y_o = _prequant_mm_nt((gq, gsf), binding.fp8.o)
        return y_o, h_o
    if gated_fp8 is not None and binding.fp8 is not None and binding.fp8.o is not None:
        y_o = _prequant_mm_nt(gated_fp8, binding.fp8.o)
    else:
        assert gated_attn is not None
        y_o = _base_mm_nt(gated_attn, binding.w_o, binding.fp8, "o")
    if h_o_precomputed is not None:
        h_o = h_o_precomputed
    else:
        h_o = (
            torch.mm(o_dual_buf, lc.a_o.t())
            if o_dual_buf is not None
            else fused_drop_mm_fwd(gated_attn, lc.a_o, binding.drop_o, seed_o, inplace_x=True)
        )
    fused_lora_b_add_(y_o, h_o, lc.b_o, binding.lora_o.scaling)
    return y_o, h_o


def _arena_fp8_alias_if_disjoint(
    buf: torch.Tensor | None, rows: int, cols: int, live: tuple[torch.Tensor | None, ...]
) -> torch.Tensor | None:
    """Return a zero-byte ``float8_e4m3fn`` view inside ``buf`` iff its byte span is disjoint from ``live``."""
    if buf is None or not buf.is_contiguous() or buf.numel() * buf.element_size() < rows * cols:
        return None
    q_start = buf.data_ptr()
    q_end = q_start + rows * cols
    for t in live:
        if t is None or t.numel() == 0:
            continue
        t_start = t.data_ptr()
        if t.ndim == 2 and t.shape[0] > 0:
            t_span = ((t.shape[0] - 1) * t.stride(0) + t.shape[1] * t.stride(1)) * t.element_size()
        else:
            t_span = t.numel() * t.element_size()
        if q_start < t_start + t_span and t_start < q_end:
            return None
    return buf.view(torch.float8_e4m3fn).reshape(-1)[: rows * cols].view(rows, cols)


def _post_attn_pre_ff_norm_fwd(
    x_2d: torch.Tensor, y_o: torch.Tensor, binding: _LayerBinding, tokens: int, hidden: int, inter: int,
    mlp_tile: int, tier: int, seed_gu: int | torch.Tensor, shared_gu: bool, keep_x_mid: bool,
    is_blackwell: bool, fwd_arena: _ForwardTransientArena | None,
):
    lc = binding.lora_cache
    use_gu_aug = lc.w_gu_aug is not None
    arena_gu_ok = fwd_arena is not None and fwd_arena.gu_aug_cols == lc.gu_aug_cols
    if use_gu_aug and arena_gu_ok:
        h2_dst, h2_in, h2_drop_buf, h2_drop_tiled = (
            fwd_arena.h2, fwd_arena.h2_aug, fwd_arena.h2_drop, fwd_arena.h2_drop_tiled,
        )
    elif use_gu_aug:
        h2_in = torch.empty((tokens, hidden + lc.gu_aug_cols), device=x_2d.device, dtype=x_2d.dtype)
        h2_dst, h2_drop_buf, h2_drop_tiled = h2_in[:, :hidden], None, None
    else:
        h2_dst, h2_in, h2_drop_buf, h2_drop_tiled = (fwd_arena.h2 if fwd_arena is not None else None), None, None, None

    use_h2_dual = (
        fwd_arena is not None and fwd_arena.h2_drop_full is not None and binding.drop_gu > 0.0 and shared_gu
        and (not use_gu_aug or not is_blackwell or tokens <= 4096)
        and (
            tier == TIER_FULL_SAVE
            or tokens <= mlp_tile
            or fwd_arena.h2_drop_full.untyped_storage().data_ptr() != fwd_arena.slab.untyped_storage().data_ptr()
            or fwd_arena.sw_rows * inter >= mlp_tile * inter + tokens * hidden
        )
    )
    h2_dual_buf = fwd_arena.h2_drop_full if use_h2_dual else None
    h2_fp8: tuple[torch.Tensor, ...] | None = None
    h2_tile_safe = (
        tier == TIER_FULL_SAVE
        or tokens <= mlp_tile
        or (tokens % mlp_tile) == 0
        or (binding.fp8 is not None and (tokens % mlp_tile) >= binding.fp8.min_m)
    )
    x_mid_dst = fwd_arena.x_mid if (fwd_arena is not None and not keep_x_mid) else None
    gu_fp8_backend = binding.fp8.gu.backend if (binding.fp8 is not None and binding.fp8.gu is not None) else ""
    is_tiled_mlp = tier >= TIER_ATTN_KEPT_DOWN_EXEMPT and tokens > mlp_tile
    can_inplace_h2_drop = (
        not use_h2_dual and not use_gu_aug and shared_gu and binding.drop_gu > 0.0 and h2_dst is not None
    )
    mxfp8_all_tiles = (not is_tiled_mlp) or (
        mlp_tile % 128 == 0
        and binding.fp8 is not None
        and mlp_tile >= binding.fp8.min_m
        and h2_tile_safe
    )
    nvfp4_gu_plan = (
        prepare_nvfp4_delayed_prequant(
            binding.fp8.nvfp4_fwd_gu,
            tokens,
            device=x_2d.device,
            check_bwd_role=False,
            headroom=NVFP4_FWD_DELAYED_HEADROOM,
            pack_tail=_nvfp4_aug_tail(binding.fp8, "gu", tokens) > 0,
        )
        if (
            not use_gu_aug
            and binding.fp8 is not None
            and binding.fp8.mode == "all"
            and binding.fp8.nvfp4_fwd_gu is not None
            and x_2d.dtype == torch.bfloat16
            and hidden % 512 == 0
            and mxfp8_all_tiles
        )
        else None
    )
    want_mxfp8_nodual = (
        nvfp4_gu_plan is None
        and not use_h2_dual
        and not use_gu_aug
        and gu_fp8_backend == "mxfp8"
        and mxfp8_all_tiles
        and hidden <= 8192
        and _can_fused_fp8_prequant(binding, "gu", tokens, hidden, x_2d.device, x_2d.dtype)
    )
    gu_fp8_tail = _mxfp8_aug_tail(binding.fp8, "gu", tokens) if gu_fp8_backend == "mxfp8" else 0
    if nvfp4_gu_plan is not None:
        assert binding.fp8 is not None and binding.fp8.nvfp4_fwd_gu is not None
        if use_h2_dual:
            h2_out_dst = h2_dual_buf
            drop_p_nv, drop_seed_nv = binding.drop_gu, seed_gu
        else:
            h2_out_dst = (
                h2_dst if h2_dst is not None else torch.empty((tokens, hidden), device=x_2d.device, dtype=x_2d.dtype)
            )
            inplace_drop = can_inplace_h2_drop
            drop_p_nv = binding.drop_gu if inplace_drop else 0.0
            drop_seed_nv = seed_gu if inplace_drop else 0
            if inplace_drop:
                h2_dual_buf = h2_out_dst
                use_h2_dual = True
        x_mid, rstd_post_attn, rstd_pre_ff = fused_post_norm_res_pre_norm_nvfp4_fwd(
            x_2d,
            y_o,
            binding.w_post_attn,
            binding.eps_post_attn,
            binding.w_pre_ff,
            binding.eps_pre_ff,
            plan=nvfp4_gu_plan,
            inv_sq=binding.fp8.nvfp4_fwd_gu.inv_sq,
            x_mid_out=x_mid_dst,
            h_next_drop_out=h2_out_dst,
            drop_p=drop_p_nv,
            drop_seed=drop_seed_nv,
        )
        if nvfp4_gu_plan.advance_step:
            binding.fp8.nvfp4_fwd_gu.slot.ring_step += 1
        h2_fp8 = (nvfp4_gu_plan.out_q, nvfp4_gu_plan.out_sf, nvfp4_gu_plan.s_glob_buf)
        h2 = h2_out_dst
    elif (
        use_h2_dual
        and not use_gu_aug
        and (
            (tier == TIER_FULL_SAVE and (tokens <= 2048 or gu_fp8_backend == "mxfp8"))
            or (gu_fp8_backend == "mxfp8" and mlp_tile % 128 == 0)
        )
        and h2_tile_safe
        and hidden <= 8192
        and _can_fused_fp8_prequant(binding, "gu", tokens, hidden, x_2d.device, x_2d.dtype)
    ):
        h2_q_dst = _arena_fp8_alias_if_disjoint(
            fwd_arena.h2 if (fwd_arena is not None and (not is_tiled_mlp or fwd_arena.y_down_disjoint)) else None,
            tokens,
            hidden + gu_fp8_tail,
            (x_2d, y_o, x_mid_dst, h2_dual_buf),
        )
        x_mid, h2_q, h2_sf, rstd_post_attn, rstd_pre_ff = fused_post_norm_res_pre_norm_fp8_fwd(
            x_2d, y_o, binding.w_post_attn, binding.eps_post_attn, binding.w_pre_ff, binding.eps_pre_ff,
            write_x_mid=True, x_mid_out=x_mid_dst,
            q_out=h2_q_dst, h_next_drop_out=h2_dual_buf, drop_p=binding.drop_gu, drop_seed=seed_gu,
            backend=gu_fp8_backend, k_pad_tail=gu_fp8_tail,
        )
        h2_fp8 = (h2_q, h2_sf)
        h2 = h2_dual_buf
    elif want_mxfp8_nodual:
        h2_out_dst = h2_dst if h2_dst is not None else torch.empty((tokens, hidden), device=x_2d.device, dtype=x_2d.dtype)
        # All tiles read h2_fp8 for base w_gu, so writing dropped h2 directly into h2_dst hoists full-seq a_gu with 0 extra bytes.
        inplace_drop = can_inplace_h2_drop
        x_mid, h2_q, h2_sf, rstd_post_attn, rstd_pre_ff = fused_post_norm_res_pre_norm_fp8_fwd(
            x_2d, y_o, binding.w_post_attn, binding.eps_post_attn, binding.w_pre_ff, binding.eps_pre_ff,
            write_x_mid=True, x_mid_out=x_mid_dst,
            q_out=None, h_next_drop_out=h2_out_dst,
            drop_p=(binding.drop_gu if inplace_drop else 0.0),
            drop_seed=(seed_gu if inplace_drop else 0),
            backend="mxfp8", k_pad_tail=gu_fp8_tail,
        )
        h2_fp8 = (h2_q, h2_sf)
        h2 = h2_out_dst
        if inplace_drop:
            h2_dual_buf = h2_out_dst
            use_h2_dual = True
    else:
        h2_fp8_tile_rows = 0
        if use_gu_aug:
            h2_fp8_kind: str | None = None
        elif not is_tiled_mlp:
            h2_fp8_kind = (
                _can_producer_fp8(binding, tokens, hidden, "gu", x_2d.device, x_2d.dtype)
                if (fwd_arena is None or tokens <= fwd_arena.sw_rows or use_h2_dual or can_inplace_h2_drop)
                else None
            )
            if h2_fp8_kind not in ("deepgemm", "scaled_mm"):
                h2_fp8_kind = None
        else:
            tile_kind = _can_producer_fp8(binding, mlp_tile, hidden, "gu", x_2d.device, x_2d.dtype)
            if (
                tile_kind == "deepgemm"
                and tokens % mlp_tile == 0
                and mlp_tile % 4 == 0
                and hidden > 4096
                and hidden % 512 == 0
            ):
                h2_fp8_kind = "deepgemm"
                h2_fp8_tile_rows = mlp_tile
            elif tile_kind == "scaled_mm":
                last_rows = tokens - ((tokens - 1) // mlp_tile) * mlp_tile
                h2_fp8_kind = (
                    "scaled_mm"
                    if _can_producer_fp8(binding, last_rows, hidden, "gu", x_2d.device, x_2d.dtype) == "scaled_mm"
                    else None
                )
            else:
                h2_fp8_kind = None
        if h2_fp8_kind == "deepgemm" and h2_fp8_tile_rows > 0:
            h2_fp8 = _alloc_deepgemm_tiled_fp8_buf(tokens, hidden, h2_fp8_tile_rows, x_2d.device)
        elif h2_fp8_kind is not None:
            h2_fp8 = _alloc_producer_fp8_buf(
                h2_fp8_kind,
                tokens,
                hidden,
                x_2d.device,
                alias_buf=(
                    fwd_arena.h2
                    if (use_h2_dual and fwd_arena is not None and (not is_tiled_mlp or fwd_arena.y_down_disjoint))
                    else None
                ),
                forbidden=(x_2d, y_o, x_mid_dst, h2_dual_buf),
            )
        if h2_fp8 is not None and can_inplace_h2_drop:
            h2_dual_buf = h2_dst
            use_h2_dual = True
        x_mid, h2, rstd_post_attn, rstd_pre_ff = fused_post_norm_res_pre_norm_fwd(
            x_2d, y_o, binding.w_post_attn, binding.eps_post_attn, binding.w_pre_ff, binding.eps_pre_ff,
            write_x_mid=True, x_mid_out=x_mid_dst,
            h_next_out=h2_dst, h_next_drop_out=h2_dual_buf,
            drop_p=(binding.drop_gu if use_h2_dual else 0.0), drop_seed=seed_gu,
            row_fp8_out=(h2_fp8 if h2_fp8_kind == "scaled_mm" else None),
            fp8_1x128_out=(h2_fp8 if h2_fp8_kind == "deepgemm" else None),
            fp8_1x128_tile_rows=h2_fp8_tile_rows,
        )
    return (
        x_mid, h2, (h2_in if use_gu_aug else h2), h2_drop_buf, h2_drop_tiled, h2_dual_buf, h2_fp8,
        use_gu_aug, arena_gu_ok, use_h2_dual, rstd_post_attn, rstd_pre_ff,
    )


def _post_ff_norm_fwd(
    x_mid: torch.Tensor, y_down: torch.Tensor, binding: _LayerBinding,
    fwd_arena: _ForwardTransientArena | None,
    next_in_norm: tuple[torch.Tensor, float, int | torch.Tensor, float, bool]
    | tuple[torch.Tensor, float, int | torch.Tensor, float, bool, bool | str | None]
    | tuple[torch.Tensor, float, int | torch.Tensor, float, bool, bool, str]
    | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if fwd_arena is not None and next_in_norm is not None:
        next_w_in, next_eps_in, next_seed_q, next_drop_qkv, next_shared_qkv = next_in_norm[:5]
        raw_fp8 = next_in_norm[5] if len(next_in_norm) > 5 else None
        next_fp8_tail = 0
        if len(next_in_norm) > 6 and raw_fp8:
            if isinstance(next_in_norm[6], int) and not isinstance(next_in_norm[6], bool):
                next_fp8_kind: str | None = str(raw_fp8) if isinstance(raw_fp8, str) else None
                next_fp8_tail = int(next_in_norm[6])
            else:
                next_fp8_kind = str(next_in_norm[6]) or "deepgemm"
        elif raw_fp8 is True:
            next_fp8_kind = "scaled_mm"
        elif isinstance(raw_fp8, str) and raw_fp8:
            next_fp8_kind = raw_fp8
        else:
            next_fp8_kind = None
        next_use_h1_dual = (
            next_shared_qkv and next_drop_qkv > 0.0
            and fwd_arena.h1_drop_disjoint_from_ydown and not fwd_arena.y_down_disjoint
        )
        next_h1_drop = fwd_arena.h1_drop if next_use_h1_dual else None
        if (
            next_use_h1_dual
            and (next_fp8_kind == "mxfp8" or (next_fp8_kind == "deepgemm" and x_mid.shape[0] <= 2048))
            and x_mid.shape[1] <= 8192
        ):
            tail_eff = next_fp8_tail if next_fp8_kind == "mxfp8" else 0
            h1_q_dst = _arena_fp8_alias_if_disjoint(
                fwd_arena.h1,
                x_mid.shape[0],
                x_mid.shape[1] + tail_eff,
                (x_mid, y_down, next_h1_drop, fwd_arena.qkvg),
            )
            x_out, h1_q, h1_sf, rstd_post_ff, rstd_in_next = fused_post_norm_res_pre_norm_fp8_fwd(
                x_mid, y_down, binding.w_post_ff, binding.eps_post_ff, next_w_in, next_eps_in,
                write_x_mid=True, q_out=h1_q_dst, h_next_drop_out=next_h1_drop,
                drop_p=next_drop_qkv, drop_seed=next_seed_q, backend=next_fp8_kind, k_pad_tail=tail_eff,
            )
            fwd_arena.prefetched_h1 = (None, next_h1_drop, rstd_in_next, (h1_q, h1_sf))
            return x_out, rstd_post_ff
        h1_fp8_kind = next_fp8_kind if next_fp8_kind in ("deepgemm", "scaled_mm") else None
        h1_fp8 = (
            _alloc_producer_fp8_buf(
                h1_fp8_kind,
                x_mid.shape[0],
                x_mid.shape[1],
                x_mid.device,
                alias_buf=(fwd_arena.h1 if next_use_h1_dual else None),
                forbidden=(x_mid, y_down, next_h1_drop, fwd_arena.qkvg),
            )
            if h1_fp8_kind is not None
            else None
        )
        x_out, h1_next, rstd_post_ff, rstd_in_next = fused_post_norm_res_pre_norm_fwd(
            x_mid, y_down, binding.w_post_ff, binding.eps_post_ff, next_w_in, next_eps_in,
            write_x_mid=True, h_next_out=fwd_arena.h1, h_next_drop_out=next_h1_drop,
            drop_p=(next_drop_qkv if next_use_h1_dual else 0.0), drop_seed=next_seed_q,
            row_fp8_out=(h1_fp8 if h1_fp8_kind == "scaled_mm" else None),
            fp8_1x128_out=(h1_fp8 if h1_fp8_kind == "deepgemm" else None),
        )
        fwd_arena.prefetched_h1 = (h1_next, next_h1_drop, rstd_in_next, h1_fp8)
        return x_out, rstd_post_ff
    return fused_post_norm_res_fwd(x_mid, y_down, binding.w_post_ff, binding.eps_post_ff)


def _post_ff_norm_bwd_and_down_mm(
    dx_out: torch.Tensor,
    down_state: torch.Tensor,
    w_post_ff: torch.Tensor,
    rstd_post_ff: torch.Tensor,
    binding: _LayerBinding,
    *,
    residual: torch.Tensor | None,
    return_dh: bool = False,
):
    """Post-FF RMSNorm backward + frozen ``down_proj`` backward with Blackwell NVFP4 / Hopper RowFP8 producer fusion."""
    tokens, hidden = dx_out.shape
    fp8 = binding.fp8
    down_nvfp4_entry = fp8.nvfp4_down if fp8 is not None else None
    down_bwd_aug = _nvfp4_bwd_aug_entry(fp8, "down", dx_out.device) if return_dh else None
    down_fp8_aug = (
        _fp8_bwd_aug_entry(fp8, "down")
        if (return_dh and down_bwd_aug is None and dx_out.is_cuda and binding.lora_cache.b_d.dtype == dx_out.dtype)
        else None
    )
    r_d = int(binding.lora_cache.a_d.shape[0])
    down_nvfp4_plan = (
        prepare_nvfp4_delayed_prequant(
            down_nvfp4_entry, tokens, role="down", device=dx_out.device, mode_override=_binding_nvfp4_bwd_mode(binding)
        )
        if hidden <= 8192
        else None
    )
    if down_nvfp4_plan is not None and down_nvfp4_entry is not None:
        d_y_down = centered_rmsnorm_bwd_dx(
            dx_out, down_state, w_post_ff, rstd_post_ff, residual=residual, nvfp4_plan=down_nvfp4_plan
        )
        d_sw_raw = nvfp4_frozen_bwd_mm_prequant(down_nvfp4_plan, down_nvfp4_entry, dtype=dx_out.dtype)
        if down_bwd_aug is not None and d_sw_raw.shape[1] == down_bwd_aug.n_dim:
            inter = down_bwd_aug.n_base_dim
            return d_y_down, d_sw_raw[:, :inter], d_sw_raw[:, inter : inter + r_d]
        d_swiglu = d_sw_raw[:, : down_nvfp4_entry.n_base_dim] if down_nvfp4_entry.n_aug_tail > 0 else d_sw_raw
        return (d_y_down, d_swiglu, None) if return_dh else (d_y_down, d_swiglu)
    if _can_hopper_rowfp8(binding, tokens, hidden, "down", dx_out.device, dx_out.dtype, is_bwd=True) and hidden <= 8192:
        row_fp8 = _alloc_rowfp8_buf(tokens, hidden, dx_out.device)
        d_y_down = centered_rmsnorm_bwd_dx(
            dx_out, down_state, w_post_ff, rstd_post_ff, residual=residual, row_fp8_out=row_fp8
        )
        assert fp8 is not None and fp8.down is not None
        if down_fp8_aug is not None:
            d_sw_raw = frozen_fp8_mm_nn_prequant_rowwise(row_fp8[0], row_fp8[1], down_fp8_aug, want_aug=True)
            inter = down_fp8_aug.k
            return d_y_down, d_sw_raw[:, :inter], d_sw_raw[:, inter : inter + r_d]
        d_swiglu = frozen_fp8_mm_nn_prequant_rowwise(row_fp8[0], row_fp8[1], fp8.down)
        return (d_y_down, d_swiglu, None) if return_dh else (d_y_down, d_swiglu)
    d_y_down = centered_rmsnorm_bwd_dx(dx_out, down_state, w_post_ff, rstd_post_ff, residual=residual)
    if down_bwd_aug is not None:
        d_sw_raw = nvfp4_frozen_bwd_mm(
            d_y_down, binding.w_down, role="down", packed=down_bwd_aug, mode_override=_binding_nvfp4_bwd_mode(binding)
        )
        if d_sw_raw.shape[1] == down_bwd_aug.n_dim:
            inter = down_bwd_aug.n_base_dim
            return d_y_down, d_sw_raw[:, :inter], d_sw_raw[:, inter : inter + r_d]
        return d_y_down, d_sw_raw, None
    if down_fp8_aug is not None:
        assert fp8 is not None
        d_sw_raw = frozen_fp8_mm_nn(d_y_down, down_fp8_aug, binding.w_down, min_m=fp8.min_m, want_aug=True)
        if d_sw_raw.shape[1] == down_fp8_aug.k + down_fp8_aug.n_bwd_aug_tail:
            inter = down_fp8_aug.k
            return d_y_down, d_sw_raw[:, :inter], d_sw_raw[:, inter : inter + r_d]
        return d_y_down, d_sw_raw, None
    d_swiglu = _base_mm_nn(d_y_down, binding.w_down, fp8, "down", nvfp4_mode=binding.nvfp4_bwd_mode)
    return (d_y_down, d_swiglu, None) if return_dh else (d_y_down, d_swiglu)


def _apply_final_norm(model: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    if hidden_states.is_cuda and not _has_hooks(model.norm):
        return frozen_uncentered_rmsnorm(hidden_states, model.norm, trusted_uncentered=True)
    return model.norm(hidden_states)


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
        next_in_norm: tuple[torch.Tensor, float, int, float, bool, bool, str]
        | tuple[torch.Tensor, float, int, float, bool, bool]
        | None = None,
        int4_resident_tiles: bool = False,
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

        qkvg, q_rot, k_rot, v_out, q_rstd, k_rstd, rstd_in, h_q, h_k, h_v = _in_norm_qkv_rope_fwd(
            x_2d, binding, cos, sin, batch, seq_len, q_cols, k_cols, seeds_qkv, seed_q == seed_k == seed_v, fwd_arena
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

        use_o_gate_dual = (
            fwd_arena is not None
            and fwd_arena.o_drop_buf is not None
            and fwd_arena.o_drop_disjoint_from_gate
            and binding.drop_o > 0.0
            and (x_2d.is_cuda or dt != torch.bfloat16)
        )
        o_dual_buf = fwd_arena.o_drop_buf if use_o_gate_dual else None
        gated_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        can_o_fp8 = not use_o_aug and _can_fused_fp8_prequant(binding, "o", tokens, q_cols, x_2d.device, dt)
        o_fp8_backend = (
            binding.fp8.o.backend if (can_o_fp8 and binding.fp8 is not None and binding.fp8.o is not None) else ""
        )
        if can_o_fp8 and o_dual_buf is not None:
            gate_view = qkvg[:, q_cols + 2 * k_cols :]
            o_fp8_tail = _mxfp8_aug_tail(binding.fp8, "o", tokens) if o_fp8_backend == "mxfp8" else 0
            gated_q_dst = _arena_fp8_alias_if_disjoint(
                fwd_arena.gated_attn if fwd_arena is not None else None,
                tokens,
                q_cols + o_fp8_tail,
                (attn_out_2d, gate_view, o_dual_buf),
            )
            gated_q, gated_sf, gate_pre = fused_attn_sigmoid_gate_fp8_fwd(
                attn_out_2d,
                gate_view,
                save_gate=keep_attn,
                q_out=gated_q_dst,
                drop_out=o_dual_buf,
                drop_p=binding.drop_o,
                drop_seed=seed_o,
                backend=o_fp8_backend,
                k_pad_tail=o_fp8_tail,
            )
            gated_attn = None
            gated_fp8 = (gated_q, gated_sf)
        else:
            want_o_rowfp8 = (not use_o_aug) and _can_hopper_rowfp8(binding, tokens, q_cols, "o", x_2d.device, dt)
            o_row_fp8 = (
                _alloc_rowfp8_buf(
                    tokens,
                    q_cols,
                    x_2d.device,
                    alias_buf=(fwd_arena.gated_attn if (use_o_gate_dual and fwd_arena is not None) else None),
                    forbidden=(attn_out_2d, qkvg, o_dual_buf),
                )
                if want_o_rowfp8
                else None
            )
            gated_attn, gate_pre = fused_attn_sigmoid_gate_fwd(
                attn_out_2d,
                qkvg[:, q_cols + 2 * k_cols :],
                save_gate=keep_attn,
                gated_out=gated_dst,
                drop_out=o_dual_buf,
                drop_p=(binding.drop_o if use_o_gate_dual else 0.0),
                drop_seed=seed_o,
                row_fp8_out=o_row_fp8,
            )
            gated_fp8 = o_row_fp8
        del qkvg
        if not keep_attn or drop_attn:
            del attn_out, attn_out_2d

        y_o, h_o = _o_proj_fwd(
            gated_attn,
            gated_aug,
            o_dual_buf,
            binding,
            q_cols,
            seed_o,
            fwd_arena,
            gated_fp8=gated_fp8,
        )
        del gated_aug, gated_attn, gated_fp8

        if allow_invert_post_ff is None:
            invert_post_ff = keep_attn and _invert_post_mlp(binding.w_post_ff, dt, default=False)
        else:
            invert_post_ff = keep_attn and allow_invert_post_ff and _invert_post_mlp(binding.w_post_ff, dt, default=True)
        keep_x_mid = tier == TIER_FULL_SAVE and save_x_mid

        (
            x_mid, h2, h2_in, h2_drop_buf, h2_drop_tiled, h2_dual_buf, h2_fp8,
            use_gu_aug, arena_gu_ok, use_h2_dual, rstd_post_attn, rstd_pre_ff,
        ) = _post_attn_pre_ff_norm_fwd(
            x_2d, y_o, binding, tokens, hidden, inter, mlp_tile, tier,
            seed_g, seed_g == seed_u, keep_x_mid, is_blackwell, fwd_arena,
        )
        if not keep_attn:
            del y_o, h_o, h_q, h_k, h_v, q_rstd, k_rstd, rstd_in, rstd_post_attn, rstd_pre_ff

        res_saved: tuple[torch.Tensor, ...] = ()
        if tier == TIER_FULL_SAVE or (
            tokens <= mlp_tile and not (tier == TIER_ATTN_KEPT_DOWN_EXEMPT and bool(resident_tiles))
        ):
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
                    h2_fp8=h2_fp8,
                    need_h=need_h,
                )
                y_down = (
                    (fwd_arena.y_down if arena_gu_ok else h2_in.reshape(-1)[: tokens * hidden].view(tokens, hidden))
                    if invert_post_ff
                    else torch.empty((tokens, hidden), device=x.device, dtype=dt)
                )
                del h2, h2_in, h2_fp8
                h_d = torch.empty((tokens, lc.a_d.shape[0]), device=x.device, dtype=dt)
                tile_s = fwd_arena.sw_rows
                for t0 in range(0, tokens, tile_s):
                    t1 = min(t0 + tile_s, tokens)
                    rows_t = t1 - t0
                    yd_t = y_down[t0:t1]
                    if _can_fused_swiglu_fp8_down(binding, rows_t, inter, x.device, dt):
                        hd_t = _fused_swiglu_fp8_down_forward(
                            gate_up[t0:t1], binding, yd_t, seed_d, sw_dst=fwd_arena.sw_buf[:rows_t], base_row=t0
                        )
                    else:
                        sw_t = _glu_forward(
                            gate_up[t0:t1, :inter],
                            gate_up[t0:t1, inter:],
                            GluCombine.silu(),
                            out=fwd_arena.sw_buf[:rows_t],
                        )
                        _base_mm_nt(sw_t, binding.w_down, binding.fp8, "down", out=yd_t)
                        hd_t = fused_drop_mm_fwd(sw_t, lc.a_d, binding.drop_d, seed_d, base_row=t0, inplace_x=True)
                        fused_lora_b_add_(yd_t, hd_t, lc.b_d, binding.lora_d.scaling)
                    h_d[t0:t1].copy_(hd_t)
            else:
                sw_dst = (
                    fwd_arena.sw_buf[:tokens] if (fwd_arena is not None and fwd_arena.sw_rows >= tokens) else None
                )
                use_fused_fp8_down = not use_gu_aug and _can_fused_swiglu_fp8_down(
                    binding, tokens, inter, x.device, dt
                )
                use_hopper_r3 = (
                    not use_gu_aug
                    and not use_fused_fp8_down
                    and _can_hopper_regime3_swiglu_down(binding, tokens, inter, x.device, dt)
                )
                r3_amax = torch.empty((tokens,), device=x.device, dtype=torch.int32) if use_hopper_r3 else None
                if use_fused_fp8_down:
                    gate_up, h_g, h_u = _gu_lora_forward(
                        h2_in,
                        binding,
                        inter,
                        seeds_gu=seeds_gu,
                        inplace_h2=(not use_gu_aug and not use_h2_dual),
                        h2_drop_buf=h2_drop_buf,
                        h2_dropped=h2_dual_buf,
                        h2_fp8=h2_fp8,
                        need_h=need_h,
                    )
                else:
                    gate_up, swiglu_out, h_g, h_u = _gu_lora_and_swiglu_forward(
                        h2_in,
                        binding,
                        inter,
                        seeds_gu=seeds_gu,
                        sw_out=sw_dst,
                        inplace_h2=(not use_gu_aug and not use_h2_dual),
                        h2_drop_buf=h2_drop_buf,
                        h2_dropped=h2_dual_buf,
                        h2_fp8=h2_fp8,
                        row_amax_out=r3_amax,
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
                del h2, h2_in, h2_fp8
                if use_fused_fp8_down:
                    h_d = _fused_swiglu_fp8_down_forward(gate_up, binding, y_down, seed_d, sw_dst=sw_dst)
                elif r3_amax is not None:
                    h_d = _hopper_regime3_down_forward(swiglu_out, r3_amax, binding, y_down, seed_d)
                    del swiglu_out, r3_amax
                else:
                    _base_mm_nt(swiglu_out, binding.w_down, binding.fp8, "down", out=y_down)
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
                h2_fp8=h2_fp8,
                resident_tiles=(resident_tiles if tier == TIER_ATTN_KEPT_DOWN_EXEMPT else ()),
                int8_resident_tiles=int8_resident_tiles,
                int4_resident_tiles=int4_resident_tiles,
                save_lora_h=(tier == TIER_ATTN_KEPT_DOWN_EXEMPT and save_tier1_lora_h),
                gu_scratch=getattr(fwd_arena, "gu_scratch", None),
            )
            del h2, h2_in, h2_fp8
            gate_up = None

        x_out, rstd_post_ff = _post_ff_norm_fwd(x_mid, y_down, binding, fwd_arena, next_in_norm)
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
        use_tiled_mlp = tier >= TIER_ATTN_KEPT_DOWN_EXEMPT and (tokens > mlp_tile or bool(ctx.resident_tile_indices))
        defer_x_mid = use_tiled_mlp and not ctx.invert_post_ff
        direct_fa3: bool = ctx.direct_fa3
        attn_lse = None
        h2 = None
        resident_tile_map: dict[int, torch.Tensor] | None = None

        h2_already_dropped = False
        residual_sources = None
        if tier == TIER_FULL_SAVE:
            (
                y_o, gate_pre, down_state, gate_up, x_mid_s,
                rstd_in, rstd_post_attn, rstd_pre_ff, rstd_post_ff, q_rstd, k_rstd,
                h_q, h_k, h_v, h_o, h_g, h_u, h_d,
                q_leaf, k_leaf, v_leaf, attn_out, attn_lse,
            ) = saved[17:]
            if ctx.keep_x_mid:
                x_mid = x_mid_s
            elif x_2d.is_cuda and not ctx.invert_post_ff and (binding.drop_gu <= 0.0 or _same_seed(*seeds_gu)):
                # The sandwich can rebuild the midpoint while emitting the shared gate/up dropout input.
                x_mid = None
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
            has_off = ctx.offload_session is not None and ctx.offload_session.has_layer(ctx.layer_idx)
            n_tiles = (tokens + mlp_tile - 1) // mlp_tile
            h2_already_dropped = (
                use_tiled_mlp
                and binding.drop_gu > 0.0
                and _same_seed(*seeds_gu)
                and all(
                    (resident_tile_map is not None and ti in resident_tile_map)
                    or (has_off and not ctx.offload_session.replays_tile(ti, ctx.layer_idx))
                    for ti in range(n_tiles)
                )
            )
            defer_h2 = h2_already_dropped and h_g is not None and h_u is not None
            x_mid = None
            if defer_h2 and ctx.invert_post_ff:
                residual_sources = (x_2d, y_o, binding.w_post_attn, rstd_post_attn)
            elif not (defer_x_mid and defer_h2):
                x_mid, h2 = fused_post_norm_res_pre_norm_recompute(
                    x_2d, y_o, binding.w_post_attn, rstd_post_attn, binding.w_pre_ff, rstd_pre_ff,
                    write_x_mid=not defer_x_mid, write_h_next=not defer_h2,
                    drop_p=(binding.drop_gu if h2_already_dropped else 0.0),
                    drop_seed=(seeds_gu[0] if h2_already_dropped else 0),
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
            y_o = _base_mm_nt(gated_attn, binding.w_o, binding.fp8, "o")
            stateless_dropout_(gated_attn, binding.drop_o, seed_o)
            h_o = torch.mm(gated_attn, lc.a_o.t())
            fused_lora_b_add_(y_o, h_o, lc.b_o, binding.lora_o.scaling)
            del gated_attn
            x_mid, h2, rstd_post_attn, rstd_pre_ff = fused_post_norm_res_pre_norm_fwd(
                x_2d, y_o, binding.w_post_attn, binding.eps_post_attn, binding.w_pre_ff, binding.eps_pre_ff,
                write_x_mid=not defer_x_mid,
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
                y_down = _base_mm_nt(swiglu_re, binding.w_down, binding.fp8, "down")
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
        keep_graph = torch._C._autograd._get_current_graph_task_keep_graph()
        can_inplace_gu = _inplace_gate_up_enabled() and not keep_graph
        deferred_dh_gu: tuple[torch.Tensor, int] | None = None
        if use_tiled_mlp:
            dyd_row_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
            if (
                hidden <= 8192
                and mlp_tile % 16 == 0
                and tokens % 16 == 0
                and _can_hopper_rowfp8(binding, mlp_tile, hidden, "down", dx_out.device, dt, is_bwd=True)
            ):
                dyd_row_fp8 = _alloc_rowfp8_buf(tokens, hidden, dx_out.device)
            d_y_down = centered_rmsnorm_bwd_dx(
                dx_out, down_state, post_ff_weight, rstd_post_ff, residual=x_mid if ctx.invert_post_ff else None,
                residual_sources=residual_sources, row_fp8_out=dyd_row_fp8,
            )
            del residual_sources
            del down_state, rstd_post_ff, grad_out
            d_h2, d_a_g, d_b_g, d_a_u, d_b_u, d_a_d, d_b_d, deferred_dh_gu = _mlp_tiled_backward(
                h2, d_y_down, binding, inter, mlp_tile,
                a_g.dtype, b_g.dtype, a_u.dtype, b_u.dtype, a_d.dtype, b_d.dtype,
                seeds_gu=seeds_gu, seed_d=seed_d,
                offload_session=ctx.offload_session, layer_idx=ctx.layer_idx,
                resident_tiles=resident_tile_map,
                inplace_resident_gu=can_inplace_gu,
                saved_h_g=h_g, saved_h_u=h_u, saved_h_d=h_d,
                reuse_d_y_down=True,
                h2_already_dropped=h2_already_dropped,
                retain_graph=keep_graph,
                dyd_row_fp8=dyd_row_fp8,
            )
            del d_y_down, dyd_row_fp8, h2, resident_tile_map, h_g, h_u, h_d
        else:
            inplace_tier0_gu = tier == TIER_FULL_SAVE and can_inplace_gu
            pack_derivatives = (not inplace_tier0_gu) and tier == TIER_FULL_SAVE and tokens > mlp_tile and (
                not gate_up.is_cuda
                or tokens >= 32768
                or torch.cuda.get_device_properties(gate_up.device).total_memory < _LARGE_VRAM_BYTES
            )
            dgu_amax: torch.Tensor | None = None
            gu_nvfp4_entry = binding.fp8.nvfp4_gu if binding.fp8 is not None else None
            gu_nvfp4_plan = None
            if pack_derivatives:
                d_y_down = centered_rmsnorm_bwd_dx(
                    dx_out, down_state, post_ff_weight, rstd_post_ff, residual=x_mid if ctx.invert_post_ff else None
                )
                del down_state, rstd_post_ff, grad_out
                d_gate_up = gate_up.new_empty((tokens, 2 * inter))
                d_swiglu = d_gate_up.view(-1)[: tokens * inter].view(tokens, inter)
                replay_dropped_swiglu_(gate_up, d_swiglu, binding.drop_d, seed_d, mlp_tile)
                d_h_d = _scaled_mm_grad(d_y_down, lc.b_d, binding.lora_d.scaling, dt)
                d_a_d = _mm_to_dtype(d_h_d.t(), d_swiglu, a_d.dtype)
                _base_mm_nn(
                    d_y_down, binding.w_down, binding.fp8, "down", nvfp4_mode=binding.nvfp4_bwd_mode, out=d_swiglu
                )
                d_swiglu_scratch = d_gate_up.view(-1)[tokens * inter :].view(tokens, inter)
                _add_dropped_mm_(
                    d_swiglu, d_h_d, lc.a_d, binding.drop_d, seed_d, scratch=d_swiglu_scratch
                )
                expand_swiglu_derivative_(gate_up, d_gate_up, mlp_tile)
            else:
                d_y_down, d_swiglu, d_h_d = _post_ff_norm_bwd_and_down_mm(
                    dx_out,
                    down_state,
                    post_ff_weight,
                    rstd_post_ff,
                    binding,
                    residual=(x_mid if ctx.invert_post_ff else None),
                    return_dh=True,
                )
                del down_state, rstd_post_ff, grad_out
                if d_h_d is None:
                    d_h_d = _scaled_mm_grad(d_y_down, lc.b_d, binding.lora_d.scaling, dt)
                _add_dropped_mm_(d_swiglu, d_h_d, lc.a_d, binding.drop_d, seed_d)
                if d_swiglu.is_cuda and inter >= 4096 and inter % 64 == 0:
                    gu_nvfp4_plan = prepare_nvfp4_delayed_prequant(
                        gu_nvfp4_entry,
                        tokens,
                        role="gu",
                        device=d_swiglu.device,
                        mode_override=_binding_nvfp4_bwd_mode(binding),
                    )
                if gu_nvfp4_plan is None and _can_hopper_regime3_swiglu_bwd(
                    binding, tokens, 2 * inter, d_swiglu.device, dt
                ):
                    dgu_amax = torch.empty((tokens,), device=d_swiglu.device, dtype=torch.int32)
                d_gate_up = fused_swiglu_packed_bwd_with_out(
                    gate_up,
                    d_swiglu,
                    write_swiglu_inplace=True,
                    inplace_gate_up=inplace_tier0_gu,
                    drop_p=binding.drop_d,
                    drop_seed=seed_d,
                    row_amax_out=dgu_amax,
                    nvfp4_plan=gu_nvfp4_plan,
                )
                if h_d is None:
                    h_d = torch.mm(d_swiglu, lc.a_d.t())
                d_a_d = _mm_to_dtype(d_h_d.t(), d_swiglu, a_d.dtype)
            del gate_up
            d_b_d = _scaled_mm_grad(d_y_down.t(), h_d, binding.lora_d.scaling, b_d.dtype)
            del d_y_down, d_h_d, d_swiglu, h_d

            shared_gu = (binding.drop_gu <= 0.0) or (seed_g == seed_u)
            r_g = lc.a_g.shape[0]
            r_u = lc.a_u.shape[0]
            gu_bwd_aug = (
                _nvfp4_bwd_aug_entry(binding.fp8, "gu", d_gate_up.device)
                if (shared_gu and d_gate_up.is_cuda and lc.b_g.dtype == dt and lc.b_u.dtype == dt)
                else None
            )
            gu_fp8_aug = (
                _fp8_bwd_aug_entry(binding.fp8, "gu")
                if (gu_bwd_aug is None and shared_gu and d_gate_up.is_cuda and lc.b_g.dtype == dt and lc.b_u.dtype == dt)
                else None
            )
            use_gu_adjoint = (
                shared_gu
                and binding.fp8 is None
                and lc.w_gu_aug is not None
                and not _nvfp4_bwd_uses_for(binding, "gu", d_gate_up.device)
                and (d_gate_up.is_cuda or _force_w_aug_override is True)
                and tokens <= 4096
            )
            if use_gu_adjoint:
                d_h2_aug = torch.mm(d_gate_up, lc.w_gu_aug)
                d_h2 = d_h2_aug[:, :hidden]
                dh_gu = d_h2_aug[:, hidden:]
                del d_h2_aug
            elif gu_bwd_aug is not None:
                if gu_nvfp4_plan is not None:
                    d_h2_raw = nvfp4_frozen_bwd_mm_prequant(gu_nvfp4_plan, gu_bwd_aug, dtype=dt)
                    del gu_nvfp4_plan
                else:
                    d_h2_raw = nvfp4_frozen_bwd_mm(
                        d_gate_up,
                        binding.w_gu,
                        role="gu",
                        packed=gu_bwd_aug,
                        mode_override=_binding_nvfp4_bwd_mode(binding),
                    )
                if d_h2_raw.shape[1] == gu_bwd_aug.n_dim:
                    d_h2 = d_h2_raw[:, :hidden]
                    dh_gu = d_h2_raw[:, hidden : hidden + r_g + r_u]
                else:
                    d_h2 = d_h2_raw
                    dh_gu = None
            elif gu_fp8_aug is not None:
                if dgu_amax is not None:
                    d_h2_raw = _hopper_regime3_gu_bwd(d_gate_up, dgu_amax, binding, want_aug=True)
                    del dgu_amax
                else:
                    assert binding.fp8 is not None
                    d_h2_raw = frozen_fp8_mm_nn(
                        d_gate_up, gu_fp8_aug, binding.w_gu, min_m=binding.fp8.min_m, want_aug=True
                    )
                if d_h2_raw.shape[1] == gu_fp8_aug.k + gu_fp8_aug.n_bwd_aug_tail:
                    d_h2 = d_h2_raw[:, :hidden]
                    dh_gu = d_h2_raw[:, hidden : hidden + r_g + r_u]
                else:
                    d_h2 = d_h2_raw
                    dh_gu = None
            elif gu_nvfp4_plan is not None and gu_nvfp4_entry is not None:
                d_h2 = nvfp4_frozen_bwd_mm_prequant(gu_nvfp4_plan, gu_nvfp4_entry, dtype=dt)
                if gu_nvfp4_entry.n_aug_tail > 0:
                    d_h2 = d_h2[:, :hidden]
                del gu_nvfp4_plan
                dh_gu = None
            elif dgu_amax is not None:
                d_h2 = _hopper_regime3_gu_bwd(d_gate_up, dgu_amax, binding)
                del dgu_amax
                dh_gu = None
            else:
                d_h2 = _base_mm_nn(d_gate_up, binding.w_gu, binding.fp8, "gu", nvfp4_mode=binding.nvfp4_bwd_mode)
                dh_gu = None
            use_bmm_gu = (
                d_gate_up.is_cuda
                and r_g == r_u
                and d_gate_up.stride(1) == 1
                and b_g.dtype == dt
                and b_u.dtype == dt
            )
            if use_bmm_gu:
                dy_t = d_gate_up.as_strided((2, inter, tokens), (inter, 1, d_gate_up.stride(0)))
                h_pair = _as_stacked_pair(h_g, h_u, r_g)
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
                if h2 is None and d_h2.is_cuda:
                    # Emit dropped h2 in-place over d_h2 inside fused_sandwich_bwd (-52 launches, 0 alloc on H200/B200).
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
        recomp_xmid_fused = x_mid is None and (
            ctx.invert_post_ff or (x_2d.is_cuda and (tier == TIER_FULL_SAVE or not _is_blackwell(x_2d.device)))
        )
        if x_mid is None and not recomp_xmid_fused:
            x_mid, _ = fused_post_norm_res_pre_norm_recompute(
                x_2d, y_o, binding.w_post_attn, rstd_post_attn, binding.w_pre_ff, rstd_pre_ff, write_h_next=False
            )
        x_mid_arg = x_2d if recomp_xmid_fused else x_mid
        dyo_row_fp8 = (
            _alloc_rowfp8_buf(tokens, hidden, x_2d.device)
            if (
                hidden <= 8192
                and _can_hopper_rowfp8(binding, tokens, hidden, "o", x_2d.device, dt, is_bwd=True)
            )
            else None
        )
        if deferred_dh_gu is not None:
            dh_gu_def, r_g_def = deferred_dh_gu
            d_x_mid, d_y_o = fused_sandwich_bwd(
                d_h2,
                dx_out,
                x_mid_arg,
                y_o,
                binding.w_pre_ff,
                rstd_pre_ff,
                binding.w_post_attn,
                rstd_post_attn,
                recompute_x_mid=recomp_xmid_fused,
                h_pre_drop_out=d_h2,
                drop_p=binding.drop_gu,
                drop_seed=seed_g,
                row_fp8_out=dyo_row_fp8,
            )
            da_gu_dt = a_g.dtype if a_g.dtype == a_u.dtype else torch.float32
            d_a_gu = mm_fp32(dh_gu_def.t(), d_h2) if use_tiled_mlp else _mm_to_dtype(dh_gu_def.t(), d_h2, da_gu_dt)
            d_a_g = d_a_gu[:r_g_def] if d_a_gu.dtype == a_g.dtype else d_a_gu[:r_g_def].to(a_g.dtype)
            d_a_u = d_a_gu[r_g_def:] if d_a_gu.dtype == a_u.dtype else d_a_gu[r_g_def:].to(a_u.dtype)
            del dh_gu_def, deferred_dh_gu
        else:
            d_x_mid, d_y_o = fused_sandwich_bwd(
                d_h2,
                dx_out,
                x_mid_arg,
                y_o,
                binding.w_pre_ff,
                rstd_pre_ff,
                binding.w_post_attn,
                rstd_post_attn,
                recompute_x_mid=recomp_xmid_fused,
                row_fp8_out=dyo_row_fp8,
            )
        del d_h2, x_mid, y_o, rstd_pre_ff, rstd_post_attn

        # --- 4. o_proj + sigmoid-gate backward ---
        if ctx.drop_attn_out:
            attn_out, attn_lse = ctx.attn_fn.forward(
                q_leaf, k_leaf, v_leaf, binding.attn_scaling, ctx.window_size
            )
        use_o_adjoint = (
            binding.fp8 is None
            and lc.w_o_aug is not None
            and not _nvfp4_bwd_uses_for(binding, "o", d_y_o.device)
            and (d_y_o.is_cuda or _force_w_aug_override is True)
            and (tokens <= 4096 or not (d_y_o.is_cuda and _is_blackwell(d_y_o.device)))
        )
        o_bwd_aug = (
            _nvfp4_bwd_aug_entry(binding.fp8, "o", d_y_o.device)
            if (d_y_o.is_cuda and lc.b_o.dtype == dt)
            else None
        )
        o_fp8_aug = (
            _fp8_bwd_aug_entry(binding.fp8, "o")
            if (o_bwd_aug is None and d_y_o.is_cuda and lc.b_o.dtype == dt)
            else None
        )
        if use_o_adjoint:
            d_gated_aug = torch.mm(d_y_o, lc.w_o_aug)
            d_gated = d_gated_aug[:, :q_cols]
            d_h_o = d_gated_aug[:, q_cols:]
            del d_gated_aug
        elif o_bwd_aug is not None:
            d_gated_raw = nvfp4_frozen_bwd_mm(
                d_y_o,
                binding.w_o,
                role="o",
                packed=o_bwd_aug,
                mode_override=_binding_nvfp4_bwd_mode(binding),
            )
            if d_gated_raw.shape[1] == o_bwd_aug.n_dim:
                d_gated = d_gated_raw[:, :q_cols]
                d_h_o = d_gated_raw[:, q_cols : q_cols + lc.a_o.shape[0]]
            else:
                d_gated = d_gated_raw
                d_h_o = _scaled_mm_grad(d_y_o, lc.b_o, binding.lora_o.scaling, dt)
        elif o_fp8_aug is not None:
            assert binding.fp8 is not None
            if dyo_row_fp8 is not None:
                d_gated_raw = frozen_fp8_mm_nn_prequant_rowwise(dyo_row_fp8[0], dyo_row_fp8[1], o_fp8_aug, want_aug=True)
            else:
                d_gated_raw = frozen_fp8_mm_nn(d_y_o, o_fp8_aug, binding.w_o, min_m=binding.fp8.min_m, want_aug=True)
            if d_gated_raw.shape[1] == o_fp8_aug.k + o_fp8_aug.n_bwd_aug_tail:
                d_gated = d_gated_raw[:, :q_cols]
                d_h_o = d_gated_raw[:, q_cols : q_cols + lc.a_o.shape[0]]
            else:
                d_gated = d_gated_raw
                d_h_o = _scaled_mm_grad(d_y_o, lc.b_o, binding.lora_o.scaling, dt)
        elif dyo_row_fp8 is not None:
            assert binding.fp8 is not None and binding.fp8.o is not None
            d_gated = frozen_fp8_mm_nn_prequant_rowwise(dyo_row_fp8[0], dyo_row_fp8[1], binding.fp8.o)
            d_h_o = _scaled_mm_grad(d_y_o, lc.b_o, binding.lora_o.scaling, dt)
        else:
            d_gated = _base_mm_nn(d_y_o, binding.w_o, binding.fp8, "o", nvfp4_mode=binding.nvfp4_bwd_mode)
            d_h_o = _scaled_mm_grad(d_y_o, lc.b_o, binding.lora_o.scaling, dt)
        del dyo_row_fp8
        use_fused_o_bwd = (
            d_gated.is_cuda
            and tokens <= 1024
            and q_cols % 32 == 0
            and 1 <= lc.a_o.shape[0] <= 128
            and dt in (torch.bfloat16, torch.float16)
            and d_h_o.dtype == dt
            and lc.a_o.dtype == dt
        )
        needs_dx = ctx.needs_input_grad[0]
        qkvg_prefix_cols = q_cols + 2 * k_cols
        qkvg_nvfp4_entry = binding.fp8.nvfp4_qkvg if binding.fp8 is not None else None
        qkvg_nvfp4_plan = (
            prepare_nvfp4_delayed_prequant(
                qkvg_nvfp4_entry, tokens, role="qkvg", device=x_2d.device, mode_override=_binding_nvfp4_bwd_mode(binding)
            )
            if (
                needs_dx
                and not use_fused_o_bwd
                and x_2d.is_cuda
                and tokens >= 2048
                and dt == torch.bfloat16
                and q_cols >= 1024
                and q_cols % 64 == 0
                and qkvg_prefix_cols % 64 == 0
                and qkvg_nvfp4_entry is not None
            )
            else None
        )
        skip_bf16_dgate = (qkvg_nvfp4_plan is not None) or (not needs_dx and not use_fused_o_bwd)
        d_qkvg = torch.empty(
            (tokens, qkvg_prefix_cols if skip_bf16_dgate else (qkvg_prefix_cols + q_cols)),
            device=x_2d.device,
            dtype=dt,
        )
        if use_fused_o_bwd:
            d_a_o = torch.empty((lc.a_o.shape[0], q_cols), device=x_2d.device, dtype=a_o.dtype)
            d_attn_2d = fused_o_dx_sigmoid_gate_dao(
                d_gated,
                d_h_o,
                lc.a_o,
                attn_out.detach().reshape(tokens, q_cols),
                gate_pre,
                d_qkvg[:, qkvg_prefix_cols:],
                d_a_o,
                accum_dao=False,
                drop_p=binding.drop_o,
                drop_seed=seed_o,
            )
            del gate_pre, d_gated
            d_b_o = _scaled_mm_grad(d_y_o.t(), h_o, binding.lora_o.scaling, b_o.dtype)
            del d_y_o, d_h_o, h_o
        else:
            _add_dropped_mm_(d_gated, d_h_o, lc.a_o, binding.drop_o, seed_o)
            d_attn_2d = fused_attn_sigmoid_gate_bwd(
                d_gated,
                attn_out.detach().reshape(tokens, q_cols),
                gate_pre,
                None if skip_bf16_dgate else d_qkvg[:, qkvg_prefix_cols:],
                recompute_gated_inplace=True,
                drop_p=binding.drop_o,
                drop_seed=seed_o,
                nvfp4_plan=qkvg_nvfp4_plan,
                nvfp4_col_offset=qkvg_prefix_cols,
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
            h_kv_b = _as_stacked_pair(h_k, h_v, r_k)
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

        qkvg_bwd_aug = (
            _nvfp4_bwd_aug_entry(binding.fp8, "qkvg", d_qkvg.device)
            if (
                needs_dx
                and shared_qkv
                and d_qkvg.is_cuda
                and lc.b_q.dtype == dt
                and lc.b_k.dtype == dt
                and lc.b_v.dtype == dt
            )
            else None
        )
        qkvg_fp8_aug = (
            _fp8_bwd_aug_entry(binding.fp8, "qkvg")
            if (
                qkvg_bwd_aug is None
                and needs_dx
                and shared_qkv
                and d_qkvg.is_cuda
                and lc.b_q.dtype == dt
                and lc.b_k.dtype == dt
                and lc.b_v.dtype == dt
            )
            else None
        )

        def _qkvg_bwd_dx() -> torch.Tensor:
            if qkvg_nvfp4_plan is not None:
                assert qkvg_nvfp4_entry is not None
                quantize_nvfp4_prefix(d_qkvg, qkvg_nvfp4_plan)
                res = nvfp4_frozen_bwd_mm_prequant(qkvg_nvfp4_plan, qkvg_nvfp4_entry, dtype=dt)
                return res[:, :hidden] if (qkvg_nvfp4_entry.n_aug_tail > 0 and qkvg_bwd_aug is None) else res
            if qkvg_bwd_aug is not None:
                return nvfp4_frozen_bwd_mm(
                    d_qkvg,
                    binding.w_qkvg,
                    role="qkvg",
                    packed=qkvg_bwd_aug,
                    mode_override=_binding_nvfp4_bwd_mode(binding),
                )
            if qkvg_fp8_aug is not None:
                assert binding.fp8 is not None
                return frozen_fp8_mm_nn(d_qkvg, qkvg_fp8_aug, binding.w_qkvg, min_m=binding.fp8.min_m, want_aug=True)
            return _base_mm_nn(d_qkvg, binding.w_qkvg, binding.fp8, "qkvg", nvfp4_mode=binding.nvfp4_bwd_mode)

        if shared_qkv:
            d_h1_pre: torch.Tensor | None = None
            dh_qkv: torch.Tensor | None = None
            if qkvg_bwd_aug is not None:
                d_h1_raw = _qkvg_bwd_dx()
                if d_h1_raw.shape[1] == qkvg_bwd_aug.n_dim:
                    d_h1_pre = d_h1_raw[:, :hidden]
                    dh_qkv = d_h1_raw[:, hidden : hidden + r_q + r_k + r_v]
                else:
                    d_h1_pre = d_h1_raw
            elif qkvg_fp8_aug is not None:
                d_h1_raw = _qkvg_bwd_dx()
                if d_h1_raw.shape[1] == qkvg_fp8_aug.k + qkvg_fp8_aug.n_bwd_aug_tail:
                    d_h1_pre = d_h1_raw[:, :hidden]
                    dh_qkv = d_h1_raw[:, hidden : hidden + r_q + r_k + r_v]
                else:
                    d_h1_pre = d_h1_raw
            if dh_qkv is None:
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
                needs_dx
                and d_qkvg.is_cuda
                and binding.drop_qkv > 0.0
                and dh_qkv.shape[1] not in (64, 128)
                and (_is_blackwell(d_qkvg.device) or tokens >= 2048)
            )
            if use_fused_h1_drop:
                # Reuse dy_add's paired-lane dropout keep mask to emit h1_drop in-place over tmp_h1 (0 bit diffs, -51 launches).
                d_h1 = d_h1_pre if d_h1_pre is not None else _qkvg_bwd_dx()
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
                if needs_dx:
                    d_h1 = d_h1_pre if d_h1_pre is not None else _qkvg_bwd_dx()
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
                b_kv_b = lc.b_kv_pair if lc.b_kv_pair is not None else torch.stack((lc.b_k, lc.b_v), dim=0)
                dh_kv = torch.bmm(kv_n, b_kv_b)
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
            if needs_dx:
                d_h1 = _qkvg_bwd_dx()
                fused_masked_lora_dx_add_(
                    d_h1, (d_h_q, d_h_k, d_h_v), (lc.a_q, lc.a_k, lc.a_v), s_qkv, drop_p=binding.drop_qkv, seeds=seeds_qkv
                )
                dx_in = centered_rmsnorm_bwd_dx(d_h1, x_2d, binding.w_in, rstd_in, add_to=d_x_mid).view(
                    batch, seq_len, hidden
                )
            del d_qkvg, d_h_q, d_h_k, d_h_v, d_x_mid, rstd_in

        if not keep_graph:
            ctx.binding = None
            ctx.offload_session = None

        return (
            dx_in,
            d_a_q, d_b_q, d_a_k, d_b_k, d_a_v, d_b_v, d_a_o, d_b_o, d_a_g, d_b_g, d_a_u, d_b_u, d_a_d, d_b_d,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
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
            lm_ref = getattr(self, "language_model", None)
            if lm_ref is not None:
                self._halo_last_precision_plan = getattr(lm_ref, "_halo_last_precision_plan", None)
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


@dataclass
class _StaticLayerSaves:
    x_in: torch.Tensor
    rstd_in: torch.Tensor
    q_rot: torch.Tensor
    k_rot: torch.Tensor
    v_out: torch.Tensor
    q_rstd: torch.Tensor
    k_rstd: torch.Tensor
    attn_out: torch.Tensor
    attn_lse: torch.Tensor
    gate_pre: torch.Tensor
    h_q: torch.Tensor
    h_k: torch.Tensor
    h_v: torch.Tensor
    h_o: torch.Tensor
    y_o: torch.Tensor
    x_mid: torch.Tensor | None
    rstd_post_attn: torch.Tensor
    rstd_pre_ff: torch.Tensor
    gate_up: torch.Tensor
    h_g: torch.Tensor
    h_u: torch.Tensor
    h_d: torch.Tensor
    down_state: torch.Tensor
    rstd_post_ff: torch.Tensor
    invert_post_ff: bool


def _static_fwd_layer(
    x: torch.Tensor, binding: _LayerBinding, attn_fn: _DirectFlashAttn3 | _DirectFlashAttn4,
    cos: torch.Tensor | None, sin: torch.Tensor | None,
    layer_seeds: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    fwd_arena: _ForwardTransientArena, *, save_x_mid: bool, invert_post_ff: bool,
    next_in_norm: tuple[torch.Tensor, float, torch.Tensor, float, bool, bool, str]
    | tuple[torch.Tensor, float, torch.Tensor, float, bool, bool]
    | None,
) -> tuple[torch.Tensor, _StaticLayerSaves]:
    batch, seq_len, hidden = x.shape
    tokens, dt, lc, inter = batch * seq_len, x.dtype, binding.lora_cache, binding.inter_dim
    q_cols, k_cols = binding.n_q_heads * binding.head_dim, binding.n_kv_heads * binding.head_dim
    seed_qkv, seed_o, seed_gu, seed_d = layer_seeds
    x_2d = x.reshape(tokens, hidden)
    is_bw = _is_blackwell(x.device)

    qkvg, q_rot, k_rot, v_out, q_rstd, k_rstd, rstd_in, h_q, h_k, h_v = _in_norm_qkv_rope_fwd(
        x_2d, binding, cos, sin, batch, seq_len, q_cols, k_cols, (seed_qkv, seed_qkv, seed_qkv), True, fwd_arena
    )
    attn_out, attn_lse = attn_fn.forward(
        q_rot, k_rot, v_out, binding.attn_scaling, _layer_window_size(binding.sliding_window, seq_len)
    )
    use_o_aug = lc.w_o_aug is not None and (tokens >= 2048 or not is_bw)
    gated_aug = fwd_arena.gated_aug if use_o_aug else None
    use_o_dual = fwd_arena.o_drop_buf is not None and fwd_arena.o_drop_disjoint_from_gate and binding.drop_o > 0.0
    o_dual_buf = fwd_arena.o_drop_buf if use_o_dual else None
    gated_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
    can_o_fp8 = not use_o_aug and _can_fused_fp8_prequant(binding, "o", tokens, q_cols, x.device, dt)
    o_fp8_backend = (
        binding.fp8.o.backend if (can_o_fp8 and binding.fp8 is not None and binding.fp8.o is not None) else ""
    )
    if can_o_fp8 and o_dual_buf is not None:
        attn_2d = attn_out.reshape(tokens, q_cols)
        gate_view = qkvg[:, q_cols + 2 * k_cols :]
        o_fp8_tail = _mxfp8_aug_tail(binding.fp8, "o", tokens) if o_fp8_backend == "mxfp8" else 0
        gated_q_dst = _arena_fp8_alias_if_disjoint(
            fwd_arena.gated_attn, tokens, q_cols + o_fp8_tail, (attn_2d, gate_view, o_dual_buf)
        )
        gated_q, gated_sf, gate_pre = fused_attn_sigmoid_gate_fp8_fwd(
            attn_2d, gate_view, save_gate=True,
            q_out=gated_q_dst, drop_out=o_dual_buf, drop_p=binding.drop_o, drop_seed=seed_o,
            backend=o_fp8_backend, k_pad_tail=o_fp8_tail,
        )
        gated_attn = None
        gated_fp8 = (gated_q, gated_sf)
    else:
        want_o_rowfp8 = (not use_o_aug) and _can_hopper_rowfp8(binding, tokens, q_cols, "o", x.device, dt)
        o_row_fp8 = (
            _alloc_rowfp8_buf(
                tokens,
                q_cols,
                x.device,
                alias_buf=(fwd_arena.gated_attn if use_o_dual else None),
                forbidden=(attn_out, qkvg, o_dual_buf),
            )
            if want_o_rowfp8
            else None
        )
        gated_attn, gate_pre = fused_attn_sigmoid_gate_fwd(
            attn_out.reshape(tokens, q_cols), qkvg[:, q_cols + 2 * k_cols :], save_gate=True,
            gated_out=(gated_aug[:, :q_cols] if gated_aug is not None else fwd_arena.gated_attn),
            drop_out=o_dual_buf, drop_p=(binding.drop_o if use_o_dual else 0.0), drop_seed=seed_o,
            row_fp8_out=o_row_fp8,
        )
        gated_fp8 = o_row_fp8
    y_o, h_o = _o_proj_fwd(
        gated_attn, gated_aug, o_dual_buf, binding, q_cols, seed_o, fwd_arena,
        gated_fp8=gated_fp8,
    )
    (
        x_mid, _, h2_in, h2_drop_buf, _, h2_dual_buf, h2_fp8,
        use_gu_aug, _, use_h2_dual, rstd_post_attn, rstd_pre_ff,
    ) = _post_attn_pre_ff_norm_fwd(
        x_2d, y_o, binding, tokens, hidden, inter, _MLP_TILE_TOKENS, TIER_FULL_SAVE,
        seed_gu, True, save_x_mid, is_bw, fwd_arena,
    )
    y_down = fwd_arena.y_down if invert_post_ff else torch.empty((tokens, hidden), device=x.device, dtype=dt)
    if not use_gu_aug and _can_fused_swiglu_fp8_down(binding, tokens, inter, x.device, dt):
        gate_up, h_g, h_u = _gu_lora_forward(
            h2_in, binding, inter, seeds_gu=(seed_gu, seed_gu),
            inplace_h2=(not use_gu_aug and not use_h2_dual), h2_drop_buf=h2_drop_buf,
            h2_dropped=h2_dual_buf, h2_fp8=h2_fp8, need_h=True,
        )
        h_d = _fused_swiglu_fp8_down_forward(gate_up, binding, y_down, seed_d, sw_dst=fwd_arena.sw_buf[:tokens])
    else:
        use_hopper_r3 = (not use_gu_aug) and _can_hopper_regime3_swiglu_down(binding, tokens, inter, x.device, dt)
        r3_amax = torch.empty((tokens,), device=x.device, dtype=torch.int32) if use_hopper_r3 else None
        gate_up, swiglu_out, h_g, h_u = _gu_lora_and_swiglu_forward(
            h2_in, binding, inter, seeds_gu=(seed_gu, seed_gu), sw_out=fwd_arena.sw_buf[:tokens],
            inplace_h2=(not use_gu_aug and not use_h2_dual), h2_drop_buf=h2_drop_buf,
            h2_dropped=h2_dual_buf, h2_fp8=h2_fp8, row_amax_out=r3_amax, need_h=True,
        )
        if r3_amax is not None:
            h_d = _hopper_regime3_down_forward(swiglu_out, r3_amax, binding, y_down, seed_d)
        else:
            _base_mm_nt(swiglu_out, binding.w_down, binding.fp8, "down", out=y_down)
            h_d = fused_drop_mm_fwd(swiglu_out, lc.a_d, binding.drop_d, seed_d, inplace_x=True)
            fused_lora_b_add_(y_down, h_d, lc.b_d, binding.lora_d.scaling)
    x_out, rstd_post_ff = _post_ff_norm_fwd(x_mid, y_down, binding, fwd_arena, next_in_norm)

    assert gate_pre is not None and h_g is not None and h_u is not None
    save = _StaticLayerSaves(
        x_in=x_2d, rstd_in=rstd_in, q_rot=q_rot, k_rot=k_rot, v_out=v_out, q_rstd=q_rstd, k_rstd=k_rstd,
        attn_out=attn_out, attn_lse=attn_lse, gate_pre=gate_pre, h_q=h_q, h_k=h_k, h_v=h_v, h_o=h_o, y_o=y_o,
        x_mid=(x_mid if save_x_mid else None), rstd_post_attn=rstd_post_attn, rstd_pre_ff=rstd_pre_ff,
        gate_up=gate_up, h_g=h_g, h_u=h_u, h_d=h_d, down_state=(x_out if invert_post_ff else y_down),
        rstd_post_ff=rstd_post_ff, invert_post_ff=invert_post_ff,
    )
    return x_out.view(batch, seq_len, hidden), save


def _static_bwd_layer(
    grad_out: torch.Tensor,
    save: _StaticLayerSaves,
    binding: _LayerBinding,
    attn_fn: _DirectFlashAttn3 | _DirectFlashAttn4,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    layer_seeds: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    dw_stream: torch.cuda.Stream | None,
    overlap_mode: str,
    needs_dx: bool,
) -> torch.Tensor | None:
    batch, seq_len, hidden = grad_out.shape
    tokens = batch * seq_len
    dt = grad_out.dtype
    lc = binding.lora_cache
    q_cols = binding.n_q_heads * binding.head_dim
    k_cols = binding.n_kv_heads * binding.head_dim
    inter = binding.inter_dim
    r_q, r_k = lc.a_q.shape[0], lc.a_k.shape[0]
    r_g = lc.a_g.shape[0]
    seed_qkv, seed_o, seed_gu, seed_d = layer_seeds
    dx_out = grad_out.reshape(tokens, hidden)
    is_bw = _is_blackwell(grad_out.device)
    window_size = _layer_window_size(binding.sliding_window, seq_len)
    main_stream = torch.cuda.current_stream(grad_out.device)

    def _acc_mm(dst: torch.Tensor, lhs: torch.Tensor, rhs: torch.Tensor, alpha: float = 1.0) -> None:
        dst.addmm_(lhs, rhs, beta=1.0, alpha=alpha)

    if save.x_mid is not None:
        x_mid_val = save.x_mid
    else:
        x_mid_val, _ = fused_post_norm_res_pre_norm_recompute(
            save.x_in,
            save.y_o,
            binding.w_post_attn,
            save.rstd_post_attn,
            binding.w_pre_ff,
            save.rstd_pre_ff,
            write_h_next=False,
        )

    # 1. Post-FF RMSNorm + MLP backward (overwrite save.gate_up in place -> 0 d_gate_up alloc!)
    d_y_down, d_swiglu, d_h_d = _post_ff_norm_bwd_and_down_mm(
        dx_out,
        save.down_state,
        binding.w_post_ff,
        save.rstd_post_ff,
        binding,
        residual=(x_mid_val if save.invert_post_ff else None),
        return_dh=True,
    )
    if d_h_d is None:
        d_h_d = _scaled_mm_grad(d_y_down, lc.b_d, binding.lora_d.scaling, dt)
    _add_dropped_mm_(d_swiglu, d_h_d, lc.a_d, binding.drop_d, seed_d)
    gu_nvfp4_entry = binding.fp8.nvfp4_gu if binding.fp8 is not None else None
    gu_nvfp4_plan = (
        prepare_nvfp4_delayed_prequant(
            gu_nvfp4_entry, tokens, role="gu", device=grad_out.device, mode_override=_binding_nvfp4_bwd_mode(binding)
        )
        if (inter >= 4096 and inter % 64 == 0 and grad_out.is_cuda)
        else None
    )
    dgu_amax: torch.Tensor | None = (
        torch.empty((tokens,), device=grad_out.device, dtype=torch.int32)
        if (gu_nvfp4_plan is None and _can_hopper_regime3_swiglu_bwd(binding, tokens, 2 * inter, grad_out.device, dt))
        else None
    )
    d_gate_up = fused_swiglu_packed_bwd_with_out(
        save.gate_up,
        d_swiglu,
        write_swiglu_inplace=True,
        inplace_gate_up=True,
        drop_p=binding.drop_d,
        drop_seed=seed_d,
        row_amax_out=dgu_amax,
        nvfp4_plan=gu_nvfp4_plan,
    )

    keep_until_join: list[torch.Tensor] = []
    capturing = torch.cuda.is_current_stream_capturing()

    def _release_dw_temps() -> None:
        if not capturing and dw_stream is not None:
            dw_stream.synchronize()
        keep_until_join.clear()

    def _dispatch_dw(fn, *keep_tensors: torch.Tensor, allow_attn_only: bool = False) -> torch.cuda.Event | None:
        use_side = dw_stream is not None and (
            overlap_mode == "all" or (allow_attn_only and overlap_mode == "attn_only")
        )
        if not use_side:
            fn()
            return None
        keep_until_join.extend(keep_tensors)
        ev = torch.cuda.Event()
        ev.record(main_stream)
        ev_done = torch.cuda.Event() if (allow_attn_only and overlap_mode == "attn_only") else None
        with torch.cuda.stream(dw_stream):
            dw_stream.wait_event(ev)
            fn()
            if ev_done is not None:
                ev_done.record(dw_stream)
        return ev_done

    def _run_dw_down() -> None:
        _acc_mm(binding.lora_d.a.grad, d_h_d.t(), d_swiglu)
        _acc_mm(binding.lora_d.b.grad, d_y_down.t(), save.h_d, binding.lora_d.scaling)

    _dispatch_dw(_run_dw_down, d_h_d, d_swiglu, d_y_down)

    use_gu_adjoint = (
        binding.fp8 is None
        and lc.w_gu_aug is not None
        and not _nvfp4_bwd_uses_for(binding, "gu", grad_out.device)
        and tokens <= 4096
    )
    gu_bwd_aug = (
        _nvfp4_bwd_aug_entry(binding.fp8, "gu", grad_out.device)
        if (grad_out.is_cuda and lc.b_g.dtype == dt and lc.b_u.dtype == dt)
        else None
    )
    gu_fp8_aug = (
        _fp8_bwd_aug_entry(binding.fp8, "gu")
        if (gu_bwd_aug is None and grad_out.is_cuda and lc.b_g.dtype == dt and lc.b_u.dtype == dt)
        else None
    )
    if use_gu_adjoint:
        d_h2_aug = torch.mm(d_gate_up, lc.w_gu_aug)
        d_h2 = d_h2_aug[:, :hidden]
        dh_gu = d_h2_aug[:, hidden:]
    elif gu_bwd_aug is not None:
        if gu_nvfp4_plan is not None:
            d_h2_raw = nvfp4_frozen_bwd_mm_prequant(gu_nvfp4_plan, gu_bwd_aug, dtype=dt)
            del gu_nvfp4_plan
        else:
            d_h2_raw = nvfp4_frozen_bwd_mm(
                d_gate_up,
                binding.w_gu,
                role="gu",
                packed=gu_bwd_aug,
                mode_override=_binding_nvfp4_bwd_mode(binding),
            )
        if d_h2_raw.shape[1] == gu_bwd_aug.n_dim:
            d_h2 = d_h2_raw[:, :hidden]
            dh_gu = d_h2_raw[:, hidden : hidden + 2 * r_g]
        else:
            d_h2 = d_h2_raw
            dy_n = d_gate_up.as_strided((2, tokens, inter), (inter, d_gate_up.stride(0), 1))
            dh_gu = torch.empty((tokens, 2 * r_g), device=grad_out.device, dtype=dt)
            dh_view = dh_gu.as_strided((2, tokens, r_g), (r_g, 2 * r_g, 1))
            if lc.b_gu_scaled_view is not None:
                torch.bmm(dy_n, lc.b_gu_scaled_view, out=dh_view)
            else:
                b_gu_b = torch.stack((lc.b_g, lc.b_u), dim=0)
                torch.baddbmm(
                    _zero_1x1x1(d_gate_up.device, dt), dy_n, b_gu_b, beta=0.0, alpha=binding.lora_g.scaling, out=dh_view
                )
    elif gu_fp8_aug is not None:
        if dgu_amax is not None:
            d_h2_raw = _hopper_regime3_gu_bwd(d_gate_up, dgu_amax, binding, want_aug=True)
            del dgu_amax
        else:
            assert binding.fp8 is not None
            d_h2_raw = frozen_fp8_mm_nn(d_gate_up, gu_fp8_aug, binding.w_gu, min_m=binding.fp8.min_m, want_aug=True)
        if d_h2_raw.shape[1] == gu_fp8_aug.k + gu_fp8_aug.n_bwd_aug_tail:
            d_h2 = d_h2_raw[:, :hidden]
            dh_gu = d_h2_raw[:, hidden : hidden + 2 * r_g]
        else:
            d_h2 = d_h2_raw
            dy_n = d_gate_up.as_strided((2, tokens, inter), (inter, d_gate_up.stride(0), 1))
            dh_gu = torch.empty((tokens, 2 * r_g), device=grad_out.device, dtype=dt)
            dh_view = dh_gu.as_strided((2, tokens, r_g), (r_g, 2 * r_g, 1))
            if lc.b_gu_scaled_view is not None:
                torch.bmm(dy_n, lc.b_gu_scaled_view, out=dh_view)
            else:
                b_gu_b = torch.stack((lc.b_g, lc.b_u), dim=0)
                torch.baddbmm(
                    _zero_1x1x1(d_gate_up.device, dt), dy_n, b_gu_b, beta=0.0, alpha=binding.lora_g.scaling, out=dh_view
                )
    else:
        if gu_nvfp4_plan is not None and gu_nvfp4_entry is not None:
            d_h2 = nvfp4_frozen_bwd_mm_prequant(gu_nvfp4_plan, gu_nvfp4_entry, dtype=dt)
            if gu_nvfp4_entry.n_aug_tail > 0:
                d_h2 = d_h2[:, :hidden]
            del gu_nvfp4_plan
        elif dgu_amax is not None:
            d_h2 = _hopper_regime3_gu_bwd(d_gate_up, dgu_amax, binding)
            del dgu_amax
        else:
            d_h2 = _base_mm_nn(d_gate_up, binding.w_gu, binding.fp8, "gu", nvfp4_mode=binding.nvfp4_bwd_mode)
        dy_n = d_gate_up.as_strided((2, tokens, inter), (inter, d_gate_up.stride(0), 1))
        dh_gu = torch.empty((tokens, 2 * r_g), device=grad_out.device, dtype=dt)
        dh_view = dh_gu.as_strided((2, tokens, r_g), (r_g, 2 * r_g, 1))
        if lc.b_gu_scaled_view is not None:
            torch.bmm(dy_n, lc.b_gu_scaled_view, out=dh_view)
        else:
            b_gu_b = torch.stack((lc.b_g, lc.b_u), dim=0)
            torch.baddbmm(
                _zero_1x1x1(d_gate_up.device, dt), dy_n, b_gu_b, beta=0.0, alpha=binding.lora_g.scaling, out=dh_view
            )

    def _run_db_gu() -> None:
        dy_t = d_gate_up.as_strided((2, inter, tokens), (inter, 1, d_gate_up.stride(0)))
        h_pair = _as_stacked_pair(save.h_g, save.h_u, r_g)
        db_gu_view = _contiguous_grad_view((binding.lora_g.b.grad, binding.lora_u.b.grad), (2, inter, r_g))
        if db_gu_view is not None:
            db_gu_view.baddbmm_(dy_t, h_pair, beta=1.0, alpha=binding.lora_g.scaling)
        else:
            db_pair = torch.baddbmm(
                _zero_1x1x1(d_gate_up.device, dt),
                dy_t,
                h_pair,
                beta=0.0,
                alpha=binding.lora_g.scaling,
            )
            binding.lora_g.b.grad.add_(db_pair[0])
            binding.lora_u.b.grad.add_(db_pair[1])

    _dispatch_dw(_run_db_gu, d_gate_up)
    _add_dropped_mm_(d_h2, dh_gu, lc.a_gu_cat, binding.drop_gu, seed_gu)

    # 2. Sandwich backward with in-place h2_drop (+ zero-ULP Hopper rowwise FP8 d_y_o emission)
    dyo_row_fp8 = (
        _alloc_rowfp8_buf(tokens, hidden, grad_out.device)
        if (
            hidden <= 8192
            and _can_hopper_rowfp8(binding, tokens, hidden, "o", grad_out.device, dt, is_bwd=True)
        )
        else None
    )
    d_x_mid, d_y_o = fused_sandwich_bwd(
        d_h2,
        dx_out,
        x_mid_val,
        save.y_o,
        binding.w_pre_ff,
        save.rstd_pre_ff,
        binding.w_post_attn,
        save.rstd_post_attn,
        h_pre_drop_out=d_h2,
        drop_p=binding.drop_gu,
        drop_seed=seed_gu,
        row_fp8_out=dyo_row_fp8,
    )

    def _run_da_gu() -> None:
        da_gu_view = _contiguous_grad_view((binding.lora_g.a.grad, binding.lora_u.a.grad), (2 * r_g, hidden))
        if da_gu_view is not None:
            _acc_mm(da_gu_view, dh_gu.t(), d_h2)
        else:
            d_a_gu = torch.mm(dh_gu.t(), d_h2)
            binding.lora_g.a.grad.add_(d_a_gu[:r_g])
            binding.lora_u.a.grad.add_(d_a_gu[r_g:])

    _dispatch_dw(_run_da_gu, dh_gu, d_h2)

    # 3. o_proj + sigmoid gate backward
    use_o_adjoint = (
        binding.fp8 is None
        and lc.w_o_aug is not None
        and not _nvfp4_bwd_uses_for(binding, "o", grad_out.device)
        and (tokens <= 4096 or not is_bw)
    )
    o_bwd_aug = (
        _nvfp4_bwd_aug_entry(binding.fp8, "o", grad_out.device)
        if (grad_out.is_cuda and lc.b_o.dtype == dt)
        else None
    )
    o_fp8_aug = (
        _fp8_bwd_aug_entry(binding.fp8, "o")
        if (o_bwd_aug is None and grad_out.is_cuda and lc.b_o.dtype == dt)
        else None
    )
    if use_o_adjoint:
        d_gated_aug = torch.mm(d_y_o, lc.w_o_aug)
        d_gated = d_gated_aug[:, :q_cols]
        d_h_o = d_gated_aug[:, q_cols:]
    elif o_bwd_aug is not None:
        d_gated_raw = nvfp4_frozen_bwd_mm(
            d_y_o,
            binding.w_o,
            role="o",
            packed=o_bwd_aug,
            mode_override=_binding_nvfp4_bwd_mode(binding),
        )
        if d_gated_raw.shape[1] == o_bwd_aug.n_dim:
            d_gated = d_gated_raw[:, :q_cols]
            d_h_o = d_gated_raw[:, q_cols : q_cols + lc.a_o.shape[0]]
        else:
            d_gated = d_gated_raw
            d_h_o = _scaled_mm_grad(d_y_o, lc.b_o, binding.lora_o.scaling, dt)
    elif o_fp8_aug is not None:
        assert binding.fp8 is not None
        if dyo_row_fp8 is not None:
            d_gated_raw = frozen_fp8_mm_nn_prequant_rowwise(dyo_row_fp8[0], dyo_row_fp8[1], o_fp8_aug, want_aug=True)
        else:
            d_gated_raw = frozen_fp8_mm_nn(d_y_o, o_fp8_aug, binding.w_o, min_m=binding.fp8.min_m, want_aug=True)
        if d_gated_raw.shape[1] == o_fp8_aug.k + o_fp8_aug.n_bwd_aug_tail:
            d_gated = d_gated_raw[:, :q_cols]
            d_h_o = d_gated_raw[:, q_cols : q_cols + lc.a_o.shape[0]]
        else:
            d_gated = d_gated_raw
            d_h_o = _scaled_mm_grad(d_y_o, lc.b_o, binding.lora_o.scaling, dt)
    elif dyo_row_fp8 is not None:
        assert binding.fp8 is not None and binding.fp8.o is not None
        d_gated = frozen_fp8_mm_nn_prequant_rowwise(dyo_row_fp8[0], dyo_row_fp8[1], binding.fp8.o)
        d_h_o = _scaled_mm_grad(d_y_o, lc.b_o, binding.lora_o.scaling, dt)
    else:
        d_gated = _base_mm_nn(d_y_o, binding.w_o, binding.fp8, "o", nvfp4_mode=binding.nvfp4_bwd_mode)
        d_h_o = _scaled_mm_grad(d_y_o, lc.b_o, binding.lora_o.scaling, dt)
    del dyo_row_fp8
    use_fused_o_bwd = (
        d_gated.is_cuda
        and tokens <= 1024
        and q_cols % 32 == 0
        and 1 <= lc.a_o.shape[0] <= 128
        and dt in (torch.bfloat16, torch.float16)
        and d_h_o.dtype == dt
        and lc.a_o.dtype == dt
    )
    qkvg_prefix_cols = q_cols + 2 * k_cols
    qkvg_nvfp4_entry = binding.fp8.nvfp4_qkvg if binding.fp8 is not None else None
    qkvg_nvfp4_plan = (
        prepare_nvfp4_delayed_prequant(
            qkvg_nvfp4_entry,
            tokens,
            role="qkvg",
            device=grad_out.device,
            mode_override=_binding_nvfp4_bwd_mode(binding),
        )
        if (
            needs_dx
            and not use_fused_o_bwd
            and grad_out.is_cuda
            and tokens >= 2048
            and dt == torch.bfloat16
            and q_cols >= 1024
            and q_cols % 64 == 0
            and qkvg_prefix_cols % 64 == 0
            and qkvg_nvfp4_entry is not None
        )
        else None
    )
    skip_bf16_dgate = (qkvg_nvfp4_plan is not None) or (not needs_dx and not use_fused_o_bwd)
    d_qkvg = torch.empty(
        (tokens, qkvg_prefix_cols if skip_bf16_dgate else (qkvg_prefix_cols + q_cols)),
        device=grad_out.device,
        dtype=dt,
    )
    if use_fused_o_bwd:
        d_attn_2d = fused_o_dx_sigmoid_gate_dao(
            d_gated,
            d_h_o,
            lc.a_o,
            save.attn_out.reshape(tokens, q_cols),
            save.gate_pre,
            d_qkvg[:, qkvg_prefix_cols:],
            binding.lora_o.a.grad,
            accum_dao=True,
            drop_p=binding.drop_o,
            drop_seed=seed_o,
        )

        def _run_dw_o() -> None:
            _acc_mm(binding.lora_o.b.grad, d_y_o.t(), save.h_o, binding.lora_o.scaling)

        ev_o_done = _dispatch_dw(_run_dw_o, d_y_o, allow_attn_only=True)
    else:
        _add_dropped_mm_(d_gated, d_h_o, lc.a_o, binding.drop_o, seed_o)
        d_attn_2d = fused_attn_sigmoid_gate_bwd(
            d_gated,
            save.attn_out.reshape(tokens, q_cols),
            save.gate_pre,
            None if skip_bf16_dgate else d_qkvg[:, qkvg_prefix_cols:],
            recompute_gated_inplace=True,
            drop_p=binding.drop_o,
            drop_seed=seed_o,
            nvfp4_plan=qkvg_nvfp4_plan,
            nvfp4_col_offset=qkvg_prefix_cols,
        )

        def _run_dw_o() -> None:
            _acc_mm(binding.lora_o.b.grad, d_y_o.t(), save.h_o, binding.lora_o.scaling)
            _acc_mm(binding.lora_o.a.grad, d_h_o.t(), d_gated)

        ev_o_done = _dispatch_dw(_run_dw_o, d_y_o, d_h_o, d_gated, allow_attn_only=True)

    # 4. FlashAttention-4/3 backward + QK-norm/RoPE backward
    d_attn_4d = d_attn_2d.view(batch, seq_len, binding.n_q_heads, binding.head_dim)
    dq_rot, dk_rot, dv_out = attn_fn.backward(
        d_attn_4d, save.q_rot, save.k_rot, save.v_out, save.attn_out, save.attn_lse, binding.attn_scaling, window_size
    )
    if ev_o_done is not None:
        main_stream.wait_event(ev_o_done)
        _release_dw_temps()
    fused_qkv_qk_norm_scale_rope_bwd(
        dq_rot, dk_rot, dv_out, save.q_rot, save.k_rot, save.q_rstd, save.k_rstd, cos, sin, d_qkvg, qk_scale=binding.qk_scale
    )

    # 5. QKV LoRA backward + input_layernorm backward
    def _run_db_qkv() -> None:
        _acc_mm(binding.lora_q.b.grad, d_qkvg[:, :q_cols].t(), save.h_q, binding.lora_q.scaling)
        kv_t = d_qkvg.as_strided((2, k_cols, tokens), (k_cols, 1, d_qkvg.stride(0)), storage_offset=q_cols)
        h_kv = _as_stacked_pair(save.h_k, save.h_v, r_k)
        db_kv_view = _contiguous_grad_view((binding.lora_k.b.grad, binding.lora_v.b.grad), (2, k_cols, r_k))
        if db_kv_view is not None:
            db_kv_view.baddbmm_(kv_t, h_kv, beta=1.0, alpha=binding.lora_k.scaling)
        else:
            db_kv = torch.baddbmm(
                _zero_1x1x1(d_qkvg.device, dt),
                kv_t,
                h_kv,
                beta=0.0,
                alpha=binding.lora_k.scaling,
            )
            binding.lora_k.b.grad.add_(db_kv[0])
            binding.lora_v.b.grad.add_(db_kv[1])

    _dispatch_dw(_run_db_qkv, d_qkvg)

    qkvg_bwd_aug = (
        _nvfp4_bwd_aug_entry(binding.fp8, "qkvg", grad_out.device)
        if (needs_dx and grad_out.is_cuda and lc.b_q.dtype == dt and lc.b_k.dtype == dt and lc.b_v.dtype == dt)
        else None
    )
    qkvg_fp8_aug = (
        _fp8_bwd_aug_entry(binding.fp8, "qkvg")
        if (
            qkvg_bwd_aug is None
            and needs_dx
            and grad_out.is_cuda
            and lc.b_q.dtype == dt
            and lc.b_k.dtype == dt
            and lc.b_v.dtype == dt
        )
        else None
    )

    def _qkvg_bwd_dx() -> torch.Tensor:
        if qkvg_nvfp4_plan is not None:
            assert qkvg_nvfp4_entry is not None
            quantize_nvfp4_prefix(d_qkvg, qkvg_nvfp4_plan)
            res = nvfp4_frozen_bwd_mm_prequant(qkvg_nvfp4_plan, qkvg_nvfp4_entry, dtype=dt)
            return res[:, :hidden] if (qkvg_nvfp4_entry.n_aug_tail > 0 and qkvg_bwd_aug is None) else res
        if qkvg_bwd_aug is not None:
            return nvfp4_frozen_bwd_mm(
                d_qkvg,
                binding.w_qkvg,
                role="qkvg",
                packed=qkvg_bwd_aug,
                mode_override=_binding_nvfp4_bwd_mode(binding),
            )
        if qkvg_fp8_aug is not None:
            assert binding.fp8 is not None
            return frozen_fp8_mm_nn(d_qkvg, qkvg_fp8_aug, binding.w_qkvg, min_m=binding.fp8.min_m, want_aug=True)
        return _base_mm_nn(d_qkvg, binding.w_qkvg, binding.fp8, "qkvg", nvfp4_mode=binding.nvfp4_bwd_mode)

    d_h1_pre: torch.Tensor | None = None
    dh_qkv: torch.Tensor | None = None
    if qkvg_bwd_aug is not None:
        d_h1_raw = _qkvg_bwd_dx()
        if d_h1_raw.shape[1] == qkvg_bwd_aug.n_dim:
            d_h1_pre = d_h1_raw[:, :hidden]
            dh_qkv = d_h1_raw[:, hidden : hidden + r_q + 2 * r_k]
        else:
            d_h1_pre = d_h1_raw
    elif qkvg_fp8_aug is not None:
        d_h1_raw = _qkvg_bwd_dx()
        if d_h1_raw.shape[1] == qkvg_fp8_aug.k + qkvg_fp8_aug.n_bwd_aug_tail:
            d_h1_pre = d_h1_raw[:, :hidden]
            dh_qkv = d_h1_raw[:, hidden : hidden + r_q + 2 * r_k]
        else:
            d_h1_pre = d_h1_raw
    if dh_qkv is None:
        dh_qkv = torch.empty((tokens, r_q + 2 * r_k), device=grad_out.device, dtype=dt)
        _scaled_mm_into(d_qkvg[:, :q_cols], lc.b_q, binding.lora_q.scaling, dh_qkv[:, :r_q])
        kv_n = d_qkvg.as_strided((2, tokens, k_cols), (k_cols, d_qkvg.stride(0), 1), storage_offset=q_cols)
        dh_kv_view = dh_qkv.as_strided((2, tokens, r_k), (r_k, dh_qkv.stride(0), 1), storage_offset=r_q)
        torch.baddbmm(
            _zero_1x1x1(d_qkvg.device, dt), kv_n, lc.b_kv_pair, beta=0.0, alpha=binding.lora_k.scaling, out=dh_kv_view
        )

    def _acc_da_qkv(h_src: torch.Tensor) -> None:
        da_qkv_view = _contiguous_grad_view(
            (binding.lora_q.a.grad, binding.lora_k.a.grad, binding.lora_v.a.grad), (r_q + 2 * r_k, hidden)
        )
        if da_qkv_view is not None:
            _acc_mm(da_qkv_view, dh_qkv.t(), h_src)
        else:
            d_a_qkv = torch.mm(dh_qkv.t(), h_src)
            binding.lora_q.a.grad.add_(d_a_qkv[:r_q])
            binding.lora_k.a.grad.add_(d_a_qkv[r_q : r_q + r_k])
            binding.lora_v.a.grad.add_(d_a_qkv[r_q + r_k :])

    dx_in = None
    if (is_bw or tokens >= 2048) and needs_dx and binding.drop_qkv > 0.0:
        d_h1 = d_h1_pre if d_h1_pre is not None else _qkvg_bwd_dx()
        tmp_h1 = torch.mm(dh_qkv, lc.a_qkv_cat)
        dx_in = centered_rmsnorm_bwd_dx(
            d_h1,
            save.x_in,
            binding.w_in,
            save.rstd_in,
            add_to=d_x_mid,
            dy_add=tmp_h1,
            dy_add_drop_p=binding.drop_qkv,
            dy_add_seed=seed_qkv,
            h_drop_out=tmp_h1,
        ).view(batch, seq_len, hidden)
        _dispatch_dw(lambda: _acc_da_qkv(tmp_h1), dh_qkv, tmp_h1)
    else:
        h1_drop = centered_rmsnorm_recompute(
            save.x_in, binding.w_in, save.rstd_in, drop_p=binding.drop_qkv, drop_seed=seed_qkv
        )
        _dispatch_dw(lambda: _acc_da_qkv(h1_drop), dh_qkv, h1_drop)
        if needs_dx:
            d_h1 = d_h1_pre if d_h1_pre is not None else _qkvg_bwd_dx()
            if (is_bw or tokens >= 2048) and binding.drop_qkv > 0.0:
                tmp_h1 = torch.mm(dh_qkv, lc.a_qkv_cat)
                dx_in = centered_rmsnorm_bwd_dx(
                    d_h1,
                    save.x_in,
                    binding.w_in,
                    save.rstd_in,
                    add_to=d_x_mid,
                    dy_add=tmp_h1,
                    dy_add_drop_p=binding.drop_qkv,
                    dy_add_seed=seed_qkv,
                ).view(batch, seq_len, hidden)
            else:
                _add_dropped_mm_(d_h1, dh_qkv, lc.a_qkv_cat, binding.drop_qkv, seed_qkv)
                dx_in = centered_rmsnorm_bwd_dx(
                    d_h1, save.x_in, binding.w_in, save.rstd_in, add_to=d_x_mid
                ).view(batch, seq_len, hidden)

    if dw_stream is not None and overlap_mode == "all":
        ev_layer_done = torch.cuda.Event()
        ev_layer_done.record(dw_stream)
        main_stream.wait_event(ev_layer_done)
        _release_dw_temps()
    return dx_in


def _contiguous_grad_view(tensors: tuple[torch.Tensor, ...], shape: tuple[int, ...]) -> torch.Tensor | None:
    """Return a zero-copy view spanning ``tensors`` when they lie back-to-back in one contiguous storage."""
    t0 = tensors[0]
    if not t0.is_contiguous():
        return None
    ptr = t0.untyped_storage().data_ptr()
    if ptr == 0:
        return None
    expected = t0.storage_offset() + t0.numel()
    for t in tensors[1:]:
        if (
            t.dtype != t0.dtype
            or t.device != t0.device
            or not t.is_contiguous()
            or t.untyped_storage().data_ptr() != ptr
            or t.storage_offset() != expected
        ):
            return None
        expected += t.numel()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return t0.as_strided(shape, tuple(strides), storage_offset=t0.storage_offset())


def _binding_params(bindings: list[_LayerBinding]) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for b in bindings:
        params.extend(
            (
                b.lora_q.a, b.lora_k.a, b.lora_v.a,
                b.lora_q.b, b.lora_k.b, b.lora_v.b,
                b.lora_o.a, b.lora_o.b,
                b.lora_g.a, b.lora_u.a,
                b.lora_g.b, b.lora_u.b,
                b.lora_d.a, b.lora_d.b,
            )
        )
    return params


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
            gc_cached: StaticDecoderGraphCache | None = getattr(self, "_halo_static_graph_cache", None)
            if gc_cached is not None and gc_cached._graph is not None:
                gc_cached.clear()
            fallback_dev = (
                embeds.device
                if isinstance(embeds, torch.Tensor)
                else (
                    inputs_embeds.device
                    if isinstance(inputs_embeds, torch.Tensor)
                    else (input_ids.device if isinstance(input_ids, torch.Tensor) else torch.device("cpu"))
                )
            )
            self._halo_last_precision_plan = resolve_precision_plan(
                fallback_dev, ce_pref=fused_ce_lowp_mode(), model_qualified=False
            )
            _restore_all_bf16_shadows(self.layers[: self.config.num_hidden_layers])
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
        tokens = batch * seq_len
        single_gpu = get_global_world_size() == 1
        auto_min_m = 1024 if (static_decoder_graph_enabled() and single_gpu) else 2048
        precision_plan = resolve_precision_plan(
            hidden_states.device,
            tokens=tokens,
            auto_min_m=auto_min_m,
            existing_mxfp8_pack_mode=_existing_mxfp8_pack_mode(layers),
            existing_nvfp4_fwd_mode=_existing_nvfp4_fwd_mode(layers),
            tile_rows=_MLP_TILE_TOKENS,
            ce_pref=fused_ce_lowp_mode(),
            model_qualified=True,
            single_gpu=single_gpu,
        )
        self._halo_last_precision_plan = precision_plan
        fp8_mode = precision_plan.fp8_mode
        fp8_all_active = fp8_mode == "all"
        if not fp8_all_active:
            gc_pre: StaticDecoderGraphCache | None = getattr(self, "_halo_static_graph_cache", None)
            if (
                gc_pre is not None
                and gc_pre._graph is not None
                and any(getattr(lyr, _FP8_SHADOW_ATTR, None) is not None for lyr in layers)
            ):
                gc_pre.clear()
        use_gu_aug_hint = _use_gu_w_aug(hidden_states.device, fp8_all_active=fp8_all_active)
        use_o_aug_hint = _use_o_w_aug(hidden_states.device, fp8_all_active=fp8_all_active)
        bindings: list[_LayerBinding] = []
        for idx, layer in enumerate(layers):
            binding, reason = _bind_layer_or_reason(
                layer,
                hidden_states.dtype,
                fp8_mode_hint=fp8_mode,
                use_gu_aug_hint=use_gu_aug_hint,
                use_o_aug_hint=use_o_aug_hint,
            )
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
            rot = self.rotary_emb
            inv_f = getattr(rot, "inv_freq", None)
            inv_ver = (
                (inv_f.data_ptr(), _tensor_version_safe(inv_f))
                if isinstance(inv_f, torch.Tensor)
                else None
            )
            rot_key = (seq_len, hidden_states.device, hidden_states.dtype, inv_ver)
            rot_cached = getattr(rot, "_halo_cos_sin_cache", None)
            if rot_cached is not None and rot_cached[0] == rot_key:
                cos, sin = rot_cached[1], rot_cached[2]
            else:
                pos_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
                cos, sin = rot(hidden_states, pos_ids)
                rot._halo_cos_sin_cache = (rot_key, cos, sin)
        else:
            cos, sin = self.rotary_emb(hidden_states, position_ids)

        b0 = bindings[0]
        graph_cache: StaticDecoderGraphCache | None = getattr(self, "_halo_static_graph_cache", None)
        # Free any mismatched graph pool before regrowing shadowed BF16 weights on shape/mode changes.
        has_fp8_shadows = any(getattr(lyr, _FP8_SHADOW_ATTR, None) is not None for lyr in layers)
        cur_fp8_mode, cur_fp8_be, cur_nvfp4 = precision_plan.graph_cache_key_for_tokens(tokens)
        cur_w_aug = precision_plan.mxfp8_w_aug_for_tokens(tokens)
        cur_nvfp4_w_aug = precision_plan.nvfp4_w_aug_for_tokens(tokens)
        cur_nvfp4_w_bwd_aug = precision_plan.nvfp4_w_bwd_aug_for_tokens(tokens)
        cur_fp8_w_bwd_aug = precision_plan.fp8_w_bwd_aug_for_tokens(tokens)
        cur_nvfp4_fwd = precision_plan.nvfp4_fwd_mode if cur_fp8_be != "" else "off"
        prev_fp8_key = (
            graph_cache._key[8]
            if (graph_cache is not None and graph_cache._key is not None and len(graph_cache._key) > 8)
            else None
        )
        if (
            graph_cache is not None
            and graph_cache._graph is not None
            and graph_cache._key is not None
            and (
                graph_cache._key[0] != batch
                or graph_cache._key[1] != seq_len
                or (
                    isinstance(prev_fp8_key, PrecisionGraphKey)
                    and prev_fp8_key.needs_pre_pack_clear(
                        fp8_mode=cur_fp8_mode,
                        fp8_backend=cur_fp8_be,
                        nvfp4_bwd_mode=cur_nvfp4,
                        nvfp4_fwd_mode=cur_nvfp4_fwd,
                        mxfp8_w_aug_requested=cur_w_aug,
                        nvfp4_w_aug_requested=cur_nvfp4_w_aug,
                        nvfp4_w_bwd_aug_requested=cur_nvfp4_w_bwd_aug,
                        fp8_w_bwd_aug_requested=cur_fp8_w_bwd_aug,
                    )
                )
                or (cur_fp8_mode == "off" and has_fp8_shadows)
            )
        ):
            graph_cache.clear()
        if cur_fp8_mode != "off" or has_fp8_shadows:
            bindings = _attach_frozen_fp8_packs(
                layers, bindings, mode=cur_fp8_mode, tokens=tokens, device=hidden_states.device, plan=precision_plan
            )
            _sync_mxfp8_w_aug_packs(bindings)
            b0 = bindings[0]
        if b0.fp8 is None:
            bindings = [replace(b, nvfp4_bwd_mode=precision_plan.nvfp4_mode) for b in bindings]
            b0 = bindings[0]
        if b0.fp8 is None and precision_plan.nvfp4_enabled:
            warm_nvfp4_bwd_weights(
                (
                    (role, weight)
                    for b in bindings
                    for role, weight in (
                        ("down", b.w_down),
                        ("gu", b.w_gu),
                        ("o", b.w_o),
                        ("qkvg", b.w_qkvg),
                    )
                ),
                mode_override=precision_plan.nvfp4_mode,
            )
        q_dim = b0.n_q_heads * b0.head_dim
        kv_dim = b0.n_kv_heads * b0.head_dim
        qkvg_dim = q_dim + 2 * kv_dim + q_dim
        lora_rank = max(b0.lora_q.a.shape[0], b0.lora_g.a.shape[0])

        any_drop = any(
            (b.drop_qkv > 0.0) or (b.drop_o > 0.0) or (b.drop_gu > 0.0) or (b.drop_d > 0.0) for b in bindings
        )
        fp8_key = (
            PrecisionGraphKey(
                fp8_mode=b0.fp8.mode,
                fp8_backend=b0.fp8.backend,
                sub_backends=b0.fp8.sub_backends,
                nvfp4_bwd_mode=b0.fp8.nvfp4_mode,
                nvfp4_fwd_mode=b0.fp8.nvfp4_fwd_mode,
                mxfp8_w_aug_requested=cur_w_aug,
                mxfp8_w_aug_active=any(b.fp8 is not None and b.fp8.mxfp8_w_aug for b in bindings),
                nvfp4_w_aug_requested=cur_nvfp4_w_aug,
                nvfp4_w_aug_active=any(b.fp8 is not None and b.fp8.nvfp4_w_aug for b in bindings),
                nvfp4_w_bwd_aug_requested=cur_nvfp4_w_bwd_aug,
                nvfp4_w_bwd_aug_active=any(b.fp8 is not None and b.fp8.nvfp4_w_bwd_aug for b in bindings),
                fp8_w_bwd_aug_requested=cur_fp8_w_bwd_aug,
                fp8_w_bwd_aug_active=any(b.fp8 is not None and b.fp8.fp8_w_bwd_aug for b in bindings),
                reconstruct_bwd=b0.fp8.reconstruct_bwd,
                qkvg_nt_ptr=b0.fp8.qkvg.data_nt.data_ptr() if (b0.fp8.qkvg and b0.fp8.qkvg.data_nt is not None) else 0,
                qkvg_nn_ptr=b0.fp8.qkvg.data_nn.data_ptr() if (b0.fp8.qkvg and b0.fp8.qkvg.data_nn is not None) else 0,
                o_nt_ptr=b0.fp8.o.data_nt.data_ptr() if (b0.fp8.o and b0.fp8.o.data_nt is not None) else 0,
                down_nt_ptr=b0.fp8.down.data_nt.data_ptr() if (b0.fp8.down and b0.fp8.down.data_nt is not None) else 0,
                nvfp4_qkvg_ptr=b0.fp8.nvfp4_qkvg.q_data.data_ptr() if b0.fp8.nvfp4_qkvg is not None else 0,
            )
            if b0.fp8 is not None
            else PrecisionGraphKey(
                fp8_mode=cur_fp8_mode,
                fp8_backend="",
                nvfp4_bwd_mode=cur_nvfp4,
                nvfp4_fwd_mode=cur_nvfp4_fwd,
                mxfp8_w_aug_requested=cur_w_aug,
                mxfp8_w_aug_active=False,
                nvfp4_w_aug_requested=cur_nvfp4_w_aug,
                nvfp4_w_aug_active=False,
                nvfp4_w_bwd_aug_requested=cur_nvfp4_w_bwd_aug,
                nvfp4_w_bwd_aug_active=False,
                fp8_w_bwd_aug_requested=cur_fp8_w_bwd_aug,
                fp8_w_bwd_aug_active=False,
            )
        )
        shared_drop_on = _shared_lora_dropout_enabled()
        overlap_key = select_static_graph_overlap_mode(hidden_states.device, tokens)
        layer_weight_sig = tuple(
            (
                b.fp8.graph_token if b.fp8 is not None else None,
                b.w_in.data_ptr(),
                b.w_post_attn.data_ptr(),
                b.w_pre_ff.data_ptr(),
                b.w_post_ff.data_ptr(),
                b.w_qkvg.data_ptr(),
                _tensor_version_safe(b.w_qkvg),
                b.w_o.data_ptr(),
                (
                    (
                        b.lora_cache.aug_ver_box[1],
                        0
                        if _tensor_version_safe(b.w_o) == b.lora_cache.aug_ver_box[0]
                        else _tensor_version_safe(b.w_o),
                    )
                    if (b.lora_cache.w_o_aug is not None and b.lora_cache.aug_ver_box is not None)
                    else _tensor_version_safe(b.w_o)
                ),
                b.w_gu.data_ptr(),
                (
                    (
                        b.lora_cache.aug_ver_box[3],
                        0
                        if _tensor_version_safe(b.w_gu) == b.lora_cache.aug_ver_box[2]
                        else _tensor_version_safe(b.w_gu),
                    )
                    if (b.lora_cache.w_gu_aug is not None and b.lora_cache.aug_ver_box is not None)
                    else _tensor_version_safe(b.w_gu)
                ),
                b.w_down.data_ptr(),
                _tensor_version_safe(b.w_down),
                b.lora_q.a.data_ptr(),
                b.lora_d.b.data_ptr(),
            )
            for b in bindings
        )
        graph_fast_key = (
            batch,
            seq_len,
            tuple(cos.shape),
            hidden_states.dtype,
            hidden_states.device,
            hidden_states.requires_grad,
            len(bindings),
            layer_weight_sig,
            fp8_key,
            (b0.drop_qkv, b0.drop_o, b0.drop_gu, b0.drop_d),
            (lora_rank, b0.lora_q.scaling, b0.lora_g.scaling),
            tuple(cos.shape) if cos is not None else None,
            tuple(sin.shape) if sin is not None else None,
            attn_impl,
            shared_drop_on,
            overlap_key,
        )
        fast_eligible = (
            static_decoder_graph_enabled()
            and hidden_states.is_cuda
            and get_global_world_size() == 1
            and not torch.cuda.is_current_stream_capturing()
            and shared_drop_on
            and 1024 <= tokens <= static_graph_max_tokens(hidden_states.device)
        )
        if graph_cache is not None:
            graph_cache.observe_key(graph_fast_key)
        if (
            fast_eligible
            and graph_cache is not None
            and graph_cache._graph is not None
            and graph_cache._key == graph_fast_key
            and not graph_cache._graph.in_flight
            and not any(p._backward_hooks for p in graph_cache._graph.grad_slab.params)
        ):
            seeds = _sample_layer_dropout_seeds(len(bindings), any_drop)
            seeds_4 = [(s[0], s[3], s[4], s[6]) for s in seeds]
            hidden_states = graph_cache._graph.apply(hidden_states, cos, sin, seeds_4)
            return BaseModelOutputWithPast(last_hidden_state=_apply_final_norm(self, hidden_states), cache=None)
        if (
            graph_cache is not None
            and graph_cache._graph is not None
            and (not fast_eligible or graph_cache._key != graph_fast_key)
        ):
            graph_cache.clear()

        gu_aug_max = max(b.lora_cache.gu_aug_cols for b in bindings)
        o_aug_max = max(b.lora_cache.o_aug_cols for b in bindings)
        use_fwd_arena = (
            hidden_states.is_cuda
            and tokens >= 1024
            and env_flag("HALO_MUSE_GLIMMER_FWD_ARENA", True)
        )
        compact_margin = (
            use_fwd_arena
            and tokens >= 16384
            and hidden_states.is_cuda
            and has_preallocated_opt_slabs(hidden_states.device.index)
        )
        layer_types = self.config.layer_types[: len(layers)]
        override = _remat_tier_override()
        blackwell = hidden_states.is_cuda and torch.cuda.get_device_capability(hidden_states.device)[0] == 10
        prefer_local_tier0 = blackwell and tokens == 4 * _MLP_TILE_TOKENS
        user_max_tier0 = _max_whole_tier0_override()
        max_tier0 = user_max_tier0
        use_int4_gu = (
            precision_plan.int4_gu
            and b0.inter_dim % 128 == 0
            and override is None
        )
        req_mlp_tile = mlp_tile_tokens_pref()
        mlp_tile = _MLP_TILE_TOKENS

        def activation_budget(tile_rows: int) -> int:
            return _available_activation_bytes(
                hidden_states.device,
                tokens=tokens,
                hidden_size=hidden,
                q_dim=q_dim,
                kv_dim=kv_dim,
                inter_dim=b0.inter_dim,
                vocab_size=int(getattr(self.config, "vocab_size", 202048)),
                element_size=hidden_states.element_size(),
                compact_margin=compact_margin,
                tile_rows=tile_rows,
            )

        def allocate_arena(tile_rows: int) -> _ForwardTransientArena | None:
            if not use_fwd_arena:
                return None
            return _ForwardTransientArena(
                tokens=tokens, hidden=hidden, q_cols=q_dim, qkvg_cols=qkvg_dim, inter=b0.inter_dim,
                sw_rows=(tokens if tokens <= 16384 else tile_rows),
                device=hidden_states.device, dtype=hidden_states.dtype,
                gu_aug_cols=gu_aug_max, o_aug_cols=o_aug_max,
            )

        fwd_arena = None
        if (
            req_mlp_tile > _MLP_TILE_TOKENS
            and hidden_states.is_cuda
            and use_int4_gu
            and user_max_tier0 is None
            and partial_resident_tiles_enabled()
            and tokens >= req_mlp_tile
            and tokens % req_mlp_tile == 0
        ):
            arena_est = (
                _ForwardTransientArena.estimate_nbytes(
                    tokens=tokens,
                    hidden=hidden,
                    q_cols=q_dim,
                    qkvg_cols=qkvg_dim,
                    inter=b0.inter_dim,
                    sw_rows=(tokens if tokens <= 16384 else req_mlp_tile),
                    element_size=hidden_states.element_size(),
                    gu_aug_cols=gu_aug_max,
                    o_aug_cols=o_aug_max,
                )
                if use_fwd_arena
                else 0
            )
            inv_cand = frozenset(
                i
                for i, binding in enumerate(bindings[:-1])
                if _invert_post_mlp(binding.w_post_ff, hidden_states.dtype, default=True)
            )

            def resident_tile(available: int) -> int:
                return resolve_adaptive_mlp_tile_tokens(
                    req_mlp_tile,
                    n_layers=len(layers),
                    layer_types=layer_types,
                    tokens=tokens,
                    hidden_size=hidden,
                    q_dim=q_dim,
                    kv_dim=kv_dim,
                    inter_dim=b0.inter_dim,
                    n_q_heads=b0.n_q_heads,
                    element_size=hidden_states.element_size(),
                    available_bytes_for_tile=available,
                    packed_tile_bytes=b32_int4_packed_tile_bytes(req_mlp_tile, b0.inter_dim),
                    lora_rank=lora_rank,
                    invertible_post_mlp=inv_cand,
                    use_int4_gu=use_int4_gu,
                )

            predicted = activation_budget(req_mlp_tile) - arena_est
            if resident_tile(predicted) == req_mlp_tile:
                fwd_arena = allocate_arena(req_mlp_tile)
                avail_bytes = activation_budget(req_mlp_tile)
                # Host staging uses 8192 rows. A larger tile must still fit fully resident after allocation.
                mlp_tile = req_mlp_tile if avail_bytes >= predicted else resident_tile(avail_bytes)
                if mlp_tile == _MLP_TILE_TOKENS:
                    fwd_arena = None
        if mlp_tile == _MLP_TILE_TOKENS:
            fwd_arena = allocate_arena(mlp_tile)
            avail_bytes = activation_budget(mlp_tile)
        packed_row_bytes = (
            (b32_int4_packed_row_bytes(b0.inter_dim) if use_int4_gu else b128_int8_packed_row_bytes(b0.inter_dim))
            if b0.inter_dim % 128 == 0
            else 0
        )
        packed_tile_bytes = (
            (
                b32_int4_packed_tile_bytes(mlp_tile, b0.inter_dim)
                if use_int4_gu
                else b128_int8_packed_tile_bytes(mlp_tile, b0.inter_dim)
            )
            if b0.inter_dim % 128 == 0
            else 0
        )
        raw_tile_bytes = mlp_tile * (2 * b0.inter_dim) * hidden_states.element_size()
        allow_single_tile = mlp_tile > _MLP_TILE_TOKENS
        max_offload_layers: int | None = None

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
            tiers_inv_free = plan_for_bytes(
                avail_bytes,
                invertible_post_mlp,
                swa_recomp=False,
                prefer_local=prefer_local_tier0,
                tier0_cap=user_max_tier0,
            )
            if all(t == TIER_FULL_SAVE for t in tiers_inv_free):
                tiers = tiers_inv_free
            else:
                solved_hbm_first = False
                if (
                    override is None
                    and user_max_tier0 is None
                    and hidden_states.is_cuda
                    and (tokens >= mlp_tile if allow_single_tile else tokens > mlp_tile)
                    and partial_resident_tiles_enabled()
                    and int8_partial_tiles_enabled()
                    and b0.inter_dim % 128 == 0
                    and all(t <= TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers_inv_free)
                    and (
                        (use_int4_gu and (tokens > 2 * _MLP_TILE_TOKENS or allow_single_tile))
                        or not activation_offload_enabled()
                    )
                ):
                    stage_deduct = (2 * packed_tile_bytes) if activation_offload_enabled() else 0
                    mixed_cap, max_offload_layers = resolve_mixed_int8_tier0_cap(
                        tiers_inv_free,
                        layer_types,
                        tokens=tokens,
                        tile_rows=mlp_tile,
                        hidden_size=hidden,
                        q_dim=q_dim,
                        kv_dim=kv_dim,
                        inter_dim=b0.inter_dim,
                        n_q_heads=b0.n_q_heads,
                        element_size=hidden_states.element_size(),
                        available_bytes=avail_bytes,
                        raw_tile_bytes=raw_tile_bytes,
                        int8_tile_bytes=packed_tile_bytes,
                        stage_deduct_bytes=stage_deduct,
                        lora_rank=lora_rank,
                        invertible_post_mlp=invertible_post_mlp,
                        save_tier1_lora_h=save_tier1_lora_h,
                        allow_single_tile=allow_single_tile,
                    )
                    if mixed_cap is not None:
                        max_tier0 = mixed_cap
                        tiers = plan_for_bytes(
                            avail_bytes,
                            invertible_post_mlp,
                            swa_recomp=False,
                            prefer_local=prefer_local_tier0,
                            tier0_cap=max_tier0,
                            keep_tier1_lora_h=save_tier1_lora_h,
                        )
                        solved_hbm_first = True
                if not solved_hbm_first:
                    if (
                        max_tier0 is None
                        and blackwell
                        and tokens >= 4 * _MLP_TILE_TOKENS
                        and partial_resident_tiles_enabled()
                        and activation_offload_enabled()
                    ):
                        # On Blackwell 32k overflow, R=0 keeps all 52 layers in Tier-1 so partial-tile HBM residency
                        # and host tile buffering can cover all layers without PCIe wire saturation.
                        max_tier0 = 0
                    tiers_inv = (
                        plan_for_bytes(
                            avail_bytes,
                            invertible_post_mlp,
                            swa_recomp=False,
                            prefer_local=prefer_local_tier0,
                            tier0_cap=max_tier0,
                        )
                        if max_tier0 != user_max_tier0
                        else tiers_inv_free
                    )
                    # Escalate to SWA FA replay only when attention-kept Tier-1 still overflows (Tier-2/3 layers),
                    # when partial-tile replay elimination caps Tier-0 (max_tier0 == 0), or when host offload is off;
                    # never drop SWA outputs (~6 ms/GiB) just to buy zero-replay offloaded Tier-0 upgrades.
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
                    if override is None and tokens > _MLP_TILE_TOKENS and any(
                        t > TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers
                    ):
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
        use_int8_offload = (
            int8_offload_enabled()
            and b0.inter_dim % 128 == 0
            and override is None
        )
        offload_cols = packed_row_bytes if use_int8_offload else (2 * b0.inter_dim)
        offload_dtype = torch.uint8 if use_int8_offload else hidden_states.dtype
        slot_bytes = _MLP_TILE_TOKENS * offload_cols * (1 if use_int8_offload else hidden_states.element_size())
        if (
            activation_offload_enabled()
            and max_offload_layers != 0
            and hidden_states.is_cuda
            and tokens > _MLP_TILE_TOKENS
            and any(t >= TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers)
        ):
            pool = get_offload_pool(hidden_states.device)
            offload_tiers = tiers
            remaining = avail_bytes
            had_extra_slot = pool._gpu_extra_slot is not None
            # Reusable stage lives in allocator memory across steps; gu_scratch is allocated per forward.
            deduct = 0
            if not pool.has_gpu_stage(_MLP_TILE_TOKENS, offload_cols, offload_dtype):
                deduct += 2 * slot_bytes
            if use_int8_offload:
                deduct += raw_tile_bytes
            if deduct > 0:
                remaining -= deduct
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
            if max_offload_layers is not None:
                offload_candidates = offload_candidates[:max_offload_layers]
            if offload_candidates:
                # On datacenter Blackwell the projections outrun the host link during long tiled MLPs.
                # With compressed uint8 host offload, 2 double-buffered host tiles/layer (tiles 0 and 1)
                # cover all 52 layers without PCIe wire saturation while freeing ~16 GiB HBM.
                paired = blackwell and tokens == 4 * _MLP_TILE_TOKENS
                host_first_two = (
                    blackwell
                    and use_int8_offload
                    and tokens >= 4 * _MLP_TILE_TOKENS
                    and len(offload_candidates) == len(layers)
                )
                host_first_only = False
                if (
                    paired
                    and not host_first_two
                    and override is None
                    and partial_resident_tiles_enabled()
                    and int8_partial_tiles_enabled()
                    and b0.inter_dim % 128 == 0
                    and len(offload_candidates) == len(layers)
                    and all(t == TIER_ATTN_KEPT_DOWN_EXEMPT for t in offload_tiers)
                ):
                    used_t1_est = used_tier_bytes(
                        offload_tiers,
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
                    lowp_active = precision_plan.is_lowp_active
                    min_tiles_per_layer = 2.0 if lowp_active else 2.75
                    host_first_only = (
                        max(0, remaining - used_t1_est) >= int(min_tiles_per_layer * len(layers)) * packed_tile_bytes
                    )
                three_tile_layers: frozenset[int] = frozenset()
                if paired and not host_first_only and not host_first_two and override is None:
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
                    cols=offload_cols,
                    dtype=offload_dtype,
                    keep_terminal_tiles=True,
                    host_tail_only=blackwell and tokens > 3 * _MLP_TILE_TOKENS and len(offload_candidates) == len(layers),
                    replay_before_streamed=blackwell and tokens == 2 * _MLP_TILE_TOKENS,
                    pair_forward_tiles=paired and len(offload_candidates) == len(layers),
                    three_tile_layers=three_tile_layers,
                    swa_host_first=partial_resident_tiles_enabled() and _swa_host_first_enabled(),
                    host_first_tile_only=host_first_only,
                    host_first_two_tiles=host_first_two,
                )
                if offload_session.active_layers:
                    tiers = offload_tiers
                    if not had_extra_slot and offload_session._next_writer_slot is not None:
                        remaining -= slot_bytes
                    plan_avail_bytes = max(0, remaining)
                else:
                    offload_session = None

        if offload_session is None and hidden_states.is_cuda:
            get_offload_pool(hidden_states.device).release_gpu_stage()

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
        offload_int8_active = offload_session is not None and offload_session.dtype == torch.uint8
        int8_scratch_reserve = 0
        if (
            partial_resident_tiles_enabled()
            and hidden_states.is_cuda
            and override is None
            and (tokens >= mlp_tile if allow_single_tile else tokens > mlp_tile)
            and any(t == TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers)
        ):
            spare_for_partial = max(0, plan_avail_bytes - used_base)
            n_tiles_per_layer = math.ceil(tokens / mlp_tile)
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
                tile_bytes = packed_tile_bytes
                if not offload_int8_active:
                    int8_scratch_reserve = raw_tile_bytes
                    spare_for_partial = max(0, plan_avail_bytes - used_base - int8_scratch_reserve)
            partial_resident = resolve_partial_resident_tiles(
                tiers,
                tokens=tokens,
                tile_rows=mlp_tile,
                tile_bytes=tile_bytes,
                spare_bytes=spare_for_partial,
                offload_session=offload_session,
                allow_single_tile=allow_single_tile,
            )
            partial_bytes_used = sum(len(ts) for ts in partial_resident) * tile_bytes
        use_int4_partial = use_int8_partial and use_int4_gu

        swa_attn_out_cost = tokens * q_dim * hidden_states.element_size() + 4 * tokens * b0.n_q_heads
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
            available_bytes=max(0, plan_avail_bytes - partial_bytes_used - swa_restored_bytes - int8_scratch_reserve),
            lora_rank=lora_rank,
            layer_types=layer_types,
            invertible_post_mlp=invertible_post_mlp,
            swa_fa_recompute=swa_fa_recompute,
        )
        if fwd_arena is not None and (offload_int8_active or int8_scratch_reserve > 0):
            fwd_arena.gu_scratch = torch.empty(
                (min(mlp_tile, tokens), 2 * b0.inter_dim),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
            if fwd_arena.h1_drop is None and fwd_arena.gu_scratch.numel() >= tokens * hidden:
                # gu_scratch is only live during tiled MLP forward, 100% time-disjoint from attention h1_drop.
                fwd_arena.h1_drop = fwd_arena.gu_scratch.view(-1)[: tokens * hidden].view(tokens, hidden)
                fwd_arena.h1_drop_disjoint_from_ydown = True
        h2_drop_bytes = tokens * hidden * hidden_states.element_size()
        spare_after_all = max(
            0,
            plan_avail_bytes
            - used_base
            - partial_bytes_used
            - swa_restored_bytes
            - int8_scratch_reserve
            - sum(x_mid_flags) * h2_drop_bytes,
        )
        h2_drop_unusable = fwd_arena is not None and (
            fwd_arena.h2_drop_full is None
            or (
                fwd_arena.h2_drop_full.untyped_storage().data_ptr() == fwd_arena.slab.untyped_storage().data_ptr()
                and fwd_arena.sw_rows * b0.inter_dim < mlp_tile * b0.inter_dim + tokens * hidden
            )
        )
        if (
            h2_drop_unusable
            and tokens > _MLP_TILE_TOKENS
            and any_drop
            and (b0.lora_cache.w_gu_aug is None or not blackwell or tokens <= 4096)
            and spare_after_all >= h2_drop_bytes + (1 << 30)
        ):
            assert fwd_arena is not None
            fwd_arena.h2_drop_full = torch.empty(
                (tokens, hidden), device=hidden_states.device, dtype=hidden_states.dtype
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
            int(offload_int8_active),
            int(use_int4_partial or (offload_int8_active and use_int4_gu)),
            mlp_tile,
        )
        if getattr(self, "_halo_logged_plan", None) != shape_key:
            self._halo_logged_plan = shape_key
            counts = {t: tiers.count(t) for t in sorted(set(tiers))}
            logger.info(
                "Muse Glimmer fused path active: shape=%dx%d, avail=%.2f GiB, lora_drop=%.3f, tiers=%s, "
                "offload_gu=%d, int8_offload=%d, partial_tiles=%d, int8_partial=%d, int4_gu=%d, mlp_tile=%d, "
                "keep_x_mid=%d, swa_recomp=%d, arena=%d",
                batch,
                seq_len,
                avail_bytes / 1024**3,
                b0.drop_qkv,
                counts,
                n_offload,
                int(offload_int8_active),
                n_partial,
                int(use_int8_partial),
                int(use_int4_partial or (offload_int8_active and use_int4_gu)),
                mlp_tile,
                n_x_mid,
                n_swa_recomp,
                int(fwd_arena is not None),
            )

        seeds = _sample_layer_dropout_seeds(len(bindings), any_drop)
        rope_thetas = self.config.layer_rope_theta
        num_layers = len(bindings)

        if (
            static_decoder_graph_enabled()
            and hidden_states.is_cuda
            and get_global_world_size() == 1
            and not torch.cuda.is_current_stream_capturing()
            and isinstance(attn_fn, (_DirectFlashAttn3, _DirectFlashAttn4))
            and all(t == TIER_FULL_SAVE for t in tiers)
            and offload_session is None
            and tokens >= 1024
            and tokens <= static_graph_max_tokens(hidden_states.device)
            and _shared_lora_dropout_enabled()
            and all(
                b.lora_g.a.shape[0] == b.lora_u.a.shape[0]
                and b.lora_g.scaling == b.lora_u.scaling
                and b.lora_k.a.shape[0] == b.lora_v.a.shape[0]
                and b.lora_k.scaling == b.lora_v.scaling
                and b.lora_cache.b_kv_pair is not None
                for b in bindings
            )
        ):
            graph_params = _binding_params(bindings)
            if all(p.dtype == hidden_states.dtype and not p._backward_hooks for p in graph_params):
                if graph_cache is None:
                    graph_cache = StaticDecoderGraphCache()
                    self._halo_static_graph_cache = graph_cache
                    graph_cache.observe_key(graph_fast_key)

                use_rope_flags = tuple(bool(rope_thetas[i]) for i in range(num_layers))
                x_mid_tuple = tuple(x_mid_flags)
                inv_flags = tuple(i in invertible_post_mlp for i in range(num_layers))
                needs_dx0 = bool(hidden_states.requires_grad)
                overlap_mode = select_static_graph_overlap_mode(hidden_states.device, tokens)

                def _build_static_graph() -> StaticCompiledDecoderGraph:
                    def _run_fwd(x_in, cos_t, sin_t, seeds_dev):
                        arena = _ForwardTransientArena(
                            tokens=tokens, hidden=hidden, q_cols=q_dim, qkvg_cols=qkvg_dim, inter=b0.inter_dim,
                            sw_rows=tokens, device=x_in.device, dtype=x_in.dtype,
                            gu_aug_cols=gu_aug_max, o_aug_cols=o_aug_max,
                        )
                        cur = x_in
                        saves: list[_StaticLayerSaves] = []
                        for li, b in enumerate(bindings):
                            l_seeds = tuple(seeds_dev[li, j] for j in range(4))
                            if li + 1 < num_layers:
                                nb = bindings[li + 1]
                                n_pfp8 = _can_producer_fp8(nb, tokens, hidden, "qkvg", cur.device, cur.dtype)
                                n_qtail = _mxfp8_aug_tail(nb.fp8, "qkvg", tokens) if n_pfp8 == "mxfp8" else 0
                                nxt = (nb.w_in, nb.eps_in, seeds_dev[li + 1, 0], nb.drop_qkv, True, n_pfp8, n_qtail)
                            else:
                                nxt = None
                            cur, sv = _static_fwd_layer(
                                cur,
                                b,
                                attn_fn,
                                cos_t if use_rope_flags[li] else None,
                                sin_t if use_rope_flags[li] else None,
                                l_seeds,
                                arena,
                                save_x_mid=x_mid_tuple[li],
                                invert_post_ff=inv_flags[li],
                                next_in_norm=nxt,
                            )
                            saves.append(sv)
                        del arena
                        return cur, saves

                    def _run_bwd(dy_top, saves, cos_t, sin_t, seeds_dev, dw_stream, ov_mode):
                        dcur = dy_top
                        for li in range(num_layers - 1, -1, -1):
                            l_seeds = tuple(seeds_dev[li, j] for j in range(4))
                            dcur = _static_bwd_layer(
                                dcur,
                                saves[li],
                                bindings[li],
                                attn_fn,
                                cos_t if use_rope_flags[li] else None,
                                sin_t if use_rope_flags[li] else None,
                                l_seeds,
                                dw_stream=dw_stream,
                                overlap_mode=ov_mode,
                                needs_dx=(li > 0 or needs_dx0),
                            )
                        return dcur

                    return StaticCompiledDecoderGraph(
                        params=graph_params,
                        x_sample=hidden_states,
                        cos_sample=cos,
                        sin_sample=sin,
                        num_layers=num_layers,
                        seeds_per_layer=4,
                        overlap_mode=overlap_mode,
                        needs_dx_in=needs_dx0,
                        run_fwd_layers=_run_fwd,
                        run_bwd_layers=_run_bwd,
                    )

                # Release outer fwd_arena before capture so graph pool never competes with an unused slab.
                del fwd_arena
                fwd_arena = None
                graph = graph_cache.get_or_build(graph_fast_key, _build_static_graph)
                if graph is not None:
                    logger.info(
                        "Muse Glimmer static compiled graph active: shape=%dx%d, overlap=%s, layers=%d",
                        batch,
                        seq_len,
                        overlap_mode,
                        num_layers,
                    )
                    seeds_4 = [(s[0], s[3], s[4], s[6]) for s in seeds]
                    hidden_states = graph.apply(hidden_states, cos, sin, seeds_4)
                    return BaseModelOutputWithPast(last_hidden_state=_apply_final_norm(self, hidden_states), cache=None)
                if use_fwd_arena:
                    fwd_arena = _ForwardTransientArena(
                        tokens=tokens, hidden=hidden, q_cols=q_dim, qkvg_cols=qkvg_dim, inter=b0.inter_dim,
                        sw_rows=(tokens if tokens <= 16384 else mlp_tile),
                        device=hidden_states.device, dtype=hidden_states.dtype,
                        gu_aug_cols=gu_aug_max, o_aug_cols=o_aug_max,
                    )

        for i, binding in enumerate(bindings):
            use_rope = bool(rope_thetas[i])
            if fwd_arena is not None and i + 1 < num_layers:
                nb = bindings[i + 1]
                ns = seeds[i + 1]
                n_pfp8 = _can_producer_fp8(nb, tokens, hidden, "qkvg", hidden_states.device, hidden_states.dtype)
                n_qtail = _mxfp8_aug_tail(nb.fp8, "qkvg", tokens) if n_pfp8 == "mxfp8" else 0
                next_in_norm = (nb.w_in, nb.eps_in, ns[0], nb.drop_qkv, ns[0] == ns[1] == ns[2], n_pfp8, n_qtail)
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
                mlp_tile,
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
                use_int4_partial,
            )

        del fwd_arena
        if offload_session is not None:
            offload_session.start_backward_prefetch()

        return BaseModelOutputWithPast(last_hidden_state=_apply_final_norm(self, hidden_states), cache=None)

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
    single_gpu = get_global_world_size() == 1
    warm_plan = resolve_precision_plan(
        w_q.device,
        tokens=1024,
        auto_min_m=1024 if (static_decoder_graph_enabled() and single_gpu) else 2048,
        ce_pref=fused_ce_lowp_mode(),
        model_qualified=True,
        single_gpu=single_gpu,
    )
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
        precision_plan=warm_plan,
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
    if single_gpu:
        fp8_all_warm = warm_plan.fp8_mode == "all"
        use_gu_aug_warm = _use_gu_w_aug(w_q.device, fp8_all_active=fp8_all_warm)
        use_o_aug_warm = _use_o_w_aug(w_q.device, fp8_all_active=fp8_all_warm)
        for layer in layers:
            _bind_layer_or_reason(
                layer,
                w_q.dtype,
                fp8_mode_hint=warm_plan.fp8_mode,
                use_gu_aug_hint=use_gu_aug_warm,
                use_o_aug_hint=use_o_aug_warm,
            )
        torch.cuda.empty_cache()


def apply_muse_glimmer_patches() -> None:
    """Install the fused whole-layer LoRA fast path, vision CPU offload, and kernel warm-up for Muse Glimmer."""
    text_model = muse_glimmer_modeling.MuseGlimmerTextModel
    text_model._halo_lowp_qualified = True
    if not getattr(text_model.forward, _FORWARD_ATTR, False):
        verify_upstream_parameters(
            text_model.forward,
            ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
            "fused_text_model_forward",
        )
        patch_layer_forward(text_model, _build_text_model_forward(text_model.forward))
    composite_model = muse_glimmer_modeling.MuseGlimmerModel
    composite_model._halo_lowp_qualified = True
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

"""Whole-layer fused LoRA custom autograd, zero-copy horizontal frozen-base weight packing, and adaptive multi-tier
sub-layer rematerialization for ``MuseGlimmerTextModel`` behind ``HALO_MUSE_GLIMMER_FUSED_LAYER``."""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
from dataclasses import dataclass

import torch
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_glimmer_modeling
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.autograd.function import once_differentiable
from transformers.modeling_outputs import BaseModelOutputWithPast

from halo.env import env_flag, env_str
from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.fused_glu import GluCombine, _glu_forward
from halo.kernels.masked_lora import (
    fused_masked_lora_a_fwd,
    fused_masked_lora_dx_add_,
    fused_rmsnorm_masked_lora_da,
    warm_masked_lora_kernels,
)
from halo.kernels.muse_glimmer import (
    centered_rmsnorm_bwd_dx,
    centered_rmsnorm_fwd,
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
from halo.models.activation_offload import (
    TileOffloadSession,
    activation_offload_enabled,
    get_offload_pool,
)
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel, is_flash_attn_implementation
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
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
_MIN_HEADROOM_BYTES = 12 * 1024**3
_HEADROOM_FRACTION = 0.085
_MLP_TILE_TOKENS = 8192
_GLU_SILU = GluCombine.silu()

_flash_adapter_cache: dict[str, object] = {}
_zero_scalar_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_empty_zero_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _zero_1x1(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    z = _zero_scalar_cache.get(key)
    if z is None:
        z = torch.zeros((1, 1), device=device, dtype=dtype)
        _zero_scalar_cache[key] = z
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


def uses_muse_glimmer_fused_layer() -> bool:
    """Read per call so tests and A/B benchmarks toggle without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_FUSED_LAYER", True)


def _invert_post_mlp(weight: torch.Tensor, dtype: torch.dtype) -> bool:
    if dtype not in _SUPPORTED_DTYPES or not env_flag("HALO_MUSE_GLIMMER_INVERT_POST_MLP"):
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
    dsts: tuple[torch.Tensor, ...]
    srcs: tuple[torch.Tensor, ...]


def _resolve_lora_cache(
    layer: nn.Module,
    slots: tuple[_LoraSlot, _LoraSlot, _LoraSlot, _LoraSlot, _LoraSlot, _LoraSlot, _LoraSlot],
    dtype: torch.dtype,
) -> _LoraComputeCache:
    """Return zero-copy views for same-dtype LoRA params (0 extra VRAM/copies on bf16 AdamWBF16) and pre-allocated cast
    buffers only for mismatched-dtype master weights (e.g. fp32 LoRA params)."""
    lq, lk, lv, lo, lg, lu, ld = slots
    params = (lq.a, lq.b, lk.a, lk.b, lv.a, lv.b, lo.a, lo.b, lg.a, lg.b, lu.a, lu.b, ld.a, ld.b)
    key = (dtype, lq.a.device, tuple((p.data_ptr(), p.shape, p.dtype) for p in params))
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

    cache = _LoraComputeCache(
        key=key,
        a_q=_view_or_cast(lq.a),
        b_q=_view_or_cast(lq.b),
        a_k=_view_or_cast(lk.a),
        b_k=_view_or_cast(lk.b),
        a_v=_view_or_cast(lv.a),
        b_v=_view_or_cast(lv.b),
        a_o=_view_or_cast(lo.a),
        b_o=_view_or_cast(lo.b),
        a_g=_view_or_cast(lg.a),
        b_g=_view_or_cast(lg.b),
        a_u=_view_or_cast(lu.a),
        b_u=_view_or_cast(lu.b),
        a_d=_view_or_cast(ld.a),
        b_d=_view_or_cast(ld.b),
        dsts=tuple(dsts),
        srcs=tuple(srcs),
    )
    setattr(layer, _LORA_CACHE_ATTR, cache)
    return cache


def _sync_lora_caches(caches) -> None:
    """Refresh cast compute buffers for any LoRA params whose dtype differs from activations (no-op for bf16)."""
    dsts: list[torch.Tensor] = []
    srcs: list[torch.Tensor] = []
    for c in caches:
        dsts.extend(c.dsts)
        srcs.extend(c.srcs)
    if not dsts:
        return
    with torch.no_grad():
        if dsts[0].is_cuda:
            torch._foreach_copy_(dsts, srcs)
        else:
            for d, s in zip(dsts, srcs, strict=True):
                d.copy_(s)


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


def _pack_frozen_group(linears: tuple[nn.Linear, ...]) -> torch.Tensor:
    """Pack frozen ``nn.Linear`` base weights into one contiguous buffer and rebind each parameter's storage to its
    C-contiguous row slice so net VRAM increase is zero."""
    weights = [lin.weight for lin in linears]
    # Already packed into one shared contiguous storage?
    first_storage = weights[0].untyped_storage().data_ptr()
    if all(w.untyped_storage().data_ptr() == first_storage for w in weights):
        total = sum(w.shape[0] for w in weights)
        offset = weights[0].storage_offset()
        expected = offset
        contiguous_chain = True
        for w in weights:
            if w.storage_offset() != expected or not w.is_contiguous():
                contiguous_chain = False
                break
            expected += w.numel()
        if contiguous_chain:
            return torch.empty(0, device=weights[0].device, dtype=weights[0].dtype).set_(
                weights[0].untyped_storage(), offset, (total, weights[0].shape[1])
            )
    packed = torch.cat([w.detach() for w in weights], dim=0).contiguous()
    row = 0
    for lin in linears:
        rows = lin.weight.shape[0]
        lin.weight.data = packed[row : row + rows]
        row += rows
    return packed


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
            and c_binding.lora_q.a.data_ptr() == c_ptrs[2]
            and c_binding.lora_d.b.data_ptr() == c_ptrs[3]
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

    packed = getattr(layer, _PACKED_WEIGHTS_ATTR, None)
    if (
        packed is None
        or packed[0].device != q_base.weight.device
        or packed[0].dtype != x_dtype
        or packed[0].untyped_storage().data_ptr() != q_base.weight.untyped_storage().data_ptr()
        or packed[1].untyped_storage().data_ptr() != g_base.weight.untyped_storage().data_ptr()
    ):
        w_qkvg = _pack_frozen_group((q_base, k_base, v_base, attn_gate))
        w_gu = _pack_frozen_group((g_base, u_base))
        packed = (w_qkvg, w_gu)
        setattr(layer, _PACKED_WEIGHTS_ATTR, packed)
    else:
        w_qkvg, w_gu = packed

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
        lora_cache=_resolve_lora_cache(layer, (lq, lk, lv, lo, lg, lu, ld), x_dtype),
    )
    watched_mods = (layer, attn, mlp, *norms, attn_gate, *projs)
    adapter_name = attn.q_proj.active_adapters[0]
    ptrs = (
        w_qkvg.untyped_storage().data_ptr(),
        w_gu.untyped_storage().data_ptr(),
        lq.a.data_ptr(),
        ld.b.data_ptr(),
    )
    setattr(layer, _BINDING_CACHE_ATTR, (x_dtype, watched_mods, projs, adapter_name, ptrs, binding))
    return binding, None


def _bind_layer(layer: nn.Module, x_dtype: torch.dtype) -> _LayerBinding | None:
    binding, _ = _bind_layer_or_reason(layer, x_dtype)
    return binding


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
) -> list[int]:
    """Select per-layer rematerialization tier (0..3) maximizing FLOPs saved per activation byte within
    ``available_bytes``, prioritizing full-attention (NoPE) layers for attention retention."""
    if override is not None:
        return [override] * num_layers
    bytes_h = tokens * hidden_size * element_size
    bytes_q = tokens * q_dim * element_size
    bytes_kv = tokens * kv_dim * element_size
    bytes_i = tokens * inter_dim * element_size
    bytes_r = tokens * lora_rank * element_size
    # Exact per-layer saved activation bytes per tier:
    # Tier 3: x_in;
    # Tier 2: x_in + y_down (skips down_proj recompute, ~I FLOPs/byte);
    # Tier 1: x_in + y_o + y_down + gate_pre + FA(Q,K,V,O,LSE) + rstds + 4*h_A (skips attn + o_proj + down_proj);
    # Tier 0: Tier 1 + gate_up + 3*h_A (0% recompute).
    b3 = bytes_h
    b2 = 2 * bytes_h
    n_kv_heads = kv_dim * n_q_heads // q_dim
    # Attention LSE and query rstd are per query head. Key rstd is per KV head.
    stats_bytes = 4 * tokens * (2 * n_q_heads + n_kv_heads + 4)
    b1 = 3 * bytes_h + 3 * bytes_q + 2 * bytes_kv + stats_bytes + 4 * bytes_r
    b0 = b1 + 2 * bytes_i + 3 * bytes_r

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
        cost = delta_21 - (bytes_h if i + 1 < num_layers and i in invertible_post_mlp else 0)
        if tiers[i] == TIER_DOWN_EXEMPT_CKPT and used + cost <= available_bytes:
            tiers[i] = TIER_ATTN_KEPT_DOWN_EXEMPT
            used += cost

    # Step 3: upgrade to Tier 0 (0% recomputation) while headroom remains.
    delta_10 = b0 - b1
    for i in (*full_indices, *local_indices):
        if tiers[i] == TIER_ATTN_KEPT_DOWN_EXEMPT and used + delta_10 <= available_bytes:
            tiers[i] = TIER_FULL_SAVE
            used += delta_10

    return tiers


def _layer_window_size(sliding_window: int | None, seq_len: int) -> tuple[int, int]:
    if sliding_window and seq_len > sliding_window:
        return (sliding_window - 1, sliding_window - 1)
    return (-1, -1)


def _sample_layer_dropout_seeds(
    num_layers: int, any_dropout: bool
) -> list[tuple[int, int, int, int, int, int, int]]:
    if not any_dropout:
        return [(0, 0, 0, 0, 0, 0, 0)] * num_layers
    raw = torch.randint(0, 0x7FFFFFFF, (num_layers, 7), dtype=torch.int64).tolist()
    return [(r[0], r[1], r[2], r[3], r[4], r[5], r[6]) for r in raw]


def _scaled_mm_grad(lhs: torch.Tensor, rhs: torch.Tensor, scaling: float, out_dtype: torch.dtype) -> torch.Tensor:
    if scaling == 1.0:
        g = torch.mm(lhs, rhs)
        return g if g.dtype == out_dtype else g.to(out_dtype)
    if lhs.is_cuda and lhs.dtype == out_dtype:
        return torch.addmm(_zero_1x1(lhs.device, out_dtype), lhs, rhs, beta=0.0, alpha=scaling)
    g = torch.mm(lhs, rhs)
    if g.dtype == torch.float32:
        g.mul_(scaling)
        return g if g.dtype == out_dtype else g.to(out_dtype)
    return (g.float() * scaling).to(out_dtype)


def _qkv_lora_forward(
    h1: torch.Tensor,
    binding: _LayerBinding,
    q_cols: int,
    k_cols: int,
    *,
    seeds_qkv: tuple[int, int, int] = (0, 0, 0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lc = binding.lora_cache
    qkvg = torch.mm(h1, binding.w_qkvg.t())
    h_q, h_k, h_v = fused_masked_lora_a_fwd(
        h1, (lc.a_q, lc.a_k, lc.a_v), drop_p=binding.drop_qkv, seeds=seeds_qkv
    )
    qkvg[:, :q_cols].addmm_(h_q, lc.b_q.t(), alpha=binding.lora_q.scaling)
    qkvg[:, q_cols : q_cols + k_cols].addmm_(h_k, lc.b_k.t(), alpha=binding.lora_k.scaling)
    qkvg[:, q_cols + k_cols : q_cols + 2 * k_cols].addmm_(h_v, lc.b_v.t(), alpha=binding.lora_v.scaling)
    return qkvg, h_q, h_k, h_v


def _gu_lora_forward(
    h2: torch.Tensor,
    binding: _LayerBinding,
    inter: int,
    *,
    seeds_gu: tuple[int, int] = (0, 0),
    base_row: int = 0,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lc = binding.lora_cache
    gate_up = torch.mm(h2, binding.w_gu.t(), out=out)
    h_g, h_u = fused_masked_lora_a_fwd(
        h2, (lc.a_g, lc.a_u), drop_p=binding.drop_gu, seeds=seeds_gu, base_row=base_row
    )
    gate_up[:, :inter].addmm_(h_g, lc.b_g.t(), alpha=binding.lora_g.scaling)
    gate_up[:, inter:].addmm_(h_u, lc.b_u.t(), alpha=binding.lora_u.scaling)
    return gate_up, h_g, h_u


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
) -> torch.Tensor:
    """Compute ``y_down [T, H]`` in token tiles so transient ``[tile, 2*I]`` gate/up buffers stay bounded at 16k-65k.
    An offload session stages each tile in the shared GPU ring. Host-backed tiles transfer to pinned memory
    and the backward pass reconstructs any remaining tiles from the input and its original dropout seeds."""
    tokens = h2.shape[0]
    lc = binding.lora_cache
    y_down = torch.empty_like(h2)
    offload = offload_session is not None and offload_session.has_layer(layer_idx)
    tile_indices = offload_session.forward_tiles(layer_idx) if offload else range((tokens + tile - 1) // tile)
    for ti in tile_indices:
        t0 = ti * tile
        t1 = min(t0 + tile, tokens)
        rows = t1 - t0
        if offload:
            gu_t = offload_session.acquire_fwd_slot(layer_idx, ti, rows)
            gu_t, hg_t, hu_t = _gu_lora_forward(
                h2[t0:t1], binding, inter, seeds_gu=seeds_gu, base_row=t0, out=gu_t
            )
            del hg_t, hu_t
            offload_session.commit_fwd_tile(layer_idx, ti, rows)
        else:
            gu_t, _, _ = _gu_lora_forward(h2[t0:t1], binding, inter, seeds_gu=seeds_gu, base_row=t0)
        sw_t = (
            _glu_forward(gu_t[:, :inter], gu_t[:, inter:], _GLU_SILU)
            if gu_t.is_cuda
            else _GLU_SILU._eager(gu_t[:, :inter], gu_t[:, inter:])
        )
        if not offload:
            del gu_t
        yd_t = y_down[t0:t1]
        torch.mm(sw_t, binding.w_down.t(), out=yd_t)
        (hd_t,) = fused_masked_lora_a_fwd(
            sw_t, (lc.a_d,), drop_p=binding.drop_d, seeds=(seed_d,), base_row=t0, inplace_last=True
        )
        yd_t.addmm_(hd_t, lc.b_d.t(), alpha=binding.lora_d.scaling)
        del sw_t, hd_t
    return y_down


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
):
    """Stream MLP backward + gate/up replay (or async-prefetched PCIe tiles) in token tiles, accumulating LoRA
    gradients in fp32 with exact tile-invariant Philox dropout masks via global ``base_row`` offsets."""
    tokens = h2.shape[0]
    lc = binding.lora_cache
    d_h2 = torch.empty_like(h2)
    d_a_d = torch.zeros_like(binding.lora_d.a, dtype=torch.float32)
    d_b_d = torch.zeros_like(binding.lora_d.b, dtype=torch.float32)
    d_a_g = torch.zeros_like(binding.lora_g.a, dtype=torch.float32)
    d_a_u = torch.zeros_like(binding.lora_u.a, dtype=torch.float32)
    d_b_g = torch.zeros_like(binding.lora_g.b, dtype=torch.float32)
    d_b_u = torch.zeros_like(binding.lora_u.b, dtype=torch.float32)
    s_gu = (binding.lora_g.scaling, binding.lora_u.scaling)
    offload = offload_session is not None and offload_session.has_layer(layer_idx)
    for ti, t0 in enumerate(range(0, tokens, tile)):
        t1 = min(t0 + tile, tokens)
        rows = t1 - t0
        h2_t = h2[t0:t1]
        dyd_t = d_y_down[t0:t1]
        restore = offload and not offload_session.replays_tile(ti, layer_idx)
        if restore:
            gu_t = offload_session.acquire_bwd_tile(layer_idx, ti, rows)
            hg_t = hu_t = None
        else:
            dest = offload_session.acquire_replay_slot(layer_idx, ti, rows) if offload else None
            gu_t, hg_t, hu_t = _gu_lora_forward(h2_t, binding, inter, seeds_gu=seeds_gu, base_row=t0, out=dest)
        d_sw_t = torch.mm(dyd_t, binding.w_down)
        d_hd_t = torch.mm(dyd_t, lc.b_d)
        fused_masked_lora_dx_add_(
            d_sw_t, (d_hd_t,), (lc.a_d,), (binding.lora_d.scaling,), drop_p=binding.drop_d, seeds=(seed_d,), base_row=t0
        )
        d_gu_t = fused_swiglu_packed_bwd_with_out(
            gu_t, d_sw_t, write_swiglu_inplace=True, drop_p=binding.drop_d, drop_seed=seed_d, base_row=t0
        )
        sw_t = d_sw_t
        del d_sw_t
        if offload:
            offload_session.release_bwd_tile(layer_idx, ti)
        else:
            del gu_t
        hd_t = torch.mm(sw_t, lc.a_d.t())
        mm_fp32(dyd_t.t(), hd_t, out=d_b_d)
        mm_fp32(d_hd_t.t(), sw_t, out=d_a_d)
        del d_hd_t, sw_t, hd_t

        dh2_t = d_h2[t0:t1]
        torch.mm(d_gu_t, binding.w_gu, out=dh2_t)
        d_hg_t = torch.mm(d_gu_t[:, :inter], lc.b_g)
        d_hu_t = torch.mm(d_gu_t[:, inter:], lc.b_u)
        fused_masked_lora_dx_add_(
            dh2_t, (d_hg_t, d_hu_t), (lc.a_g, lc.a_u), s_gu, drop_p=binding.drop_gu, seeds=seeds_gu, base_row=t0
        )
        if restore:
            hg_t, hu_t = fused_masked_lora_a_fwd(
                h2_t, (lc.a_g, lc.a_u), drop_p=binding.drop_gu, seeds=seeds_gu, base_row=t0
            )
        mm_fp32(d_gu_t[:, :inter].t(), hg_t, out=d_b_g)
        mm_fp32(d_gu_t[:, inter:].t(), hu_t, out=d_b_u)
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

    if binding.lora_g.scaling != 1.0:
        d_b_g.mul_(binding.lora_g.scaling)
    if binding.lora_u.scaling != 1.0:
        d_b_u.mul_(binding.lora_u.scaling)
    if binding.lora_d.scaling != 1.0:
        d_b_d.mul_(binding.lora_d.scaling)
        d_a_d.mul_(binding.lora_d.scaling)
    return (
        d_h2,
        d_a_g.to(a_g_dtype),
        d_b_g.to(b_g_dtype),
        d_a_u.to(a_u_dtype),
        d_b_u.to(b_u_dtype),
        d_a_d.to(a_d_dtype),
        d_b_d.to(b_d_dtype),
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

        h1, rstd_in = centered_rmsnorm_fwd(x_2d, binding.w_in, binding.eps_in)
        qkvg, h_q, h_k, h_v = _qkv_lora_forward(h1, binding, q_cols, k_cols, seeds_qkv=seeds_qkv)
        del h1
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
        direct_fa3 = isinstance(attn_fn, _DirectFlashAttn3)
        extra_attn = ()
        if direct_fa3:
            attn_out, attn_lse = attn_fn.forward(q_rot, k_rot, v_out, binding.attn_scaling, window_size)
            attn_out_2d = attn_out.reshape(tokens, q_cols)
            if keep_attn:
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

        gated_attn, gate_pre = fused_attn_sigmoid_gate_fwd(
            attn_out_2d, qkvg[:, q_cols + 2 * k_cols :], save_gate=keep_attn
        )
        del qkvg
        if not keep_attn:
            del attn_out, attn_out_2d

        y_o = torch.mm(gated_attn, binding.w_o.t())
        (h_o,) = fused_masked_lora_a_fwd(
            gated_attn, (lc.a_o,), drop_p=binding.drop_o, seeds=(seed_o,), inplace_last=True
        )
        y_o.addmm_(h_o, lc.b_o.t(), alpha=binding.lora_o.scaling)
        del gated_attn

        x_mid, h2, rstd_post_attn, rstd_pre_ff = fused_post_norm_res_pre_norm_fwd(
            x_2d, y_o, binding.w_post_attn, binding.eps_post_attn, binding.w_pre_ff, binding.eps_pre_ff, write_x_mid=True
        )
        if not keep_attn:
            del y_o, h_o, h_q, h_k, h_v, q_rstd, k_rstd, rstd_in, rstd_post_attn, rstd_pre_ff

        if tier == TIER_FULL_SAVE or tokens <= mlp_tile:
            gate_up, h_g, h_u = _gu_lora_forward(h2, binding, inter, seeds_gu=seeds_gu)
            del h2
            swiglu_out = (
                _glu_forward(gate_up[:, :inter], gate_up[:, inter:], _GLU_SILU)
                if gate_up.is_cuda
                else _GLU_SILU._eager(gate_up[:, :inter], gate_up[:, inter:])
            )
            y_down = torch.mm(swiglu_out, binding.w_down.t())
            (h_d,) = fused_masked_lora_a_fwd(
                swiglu_out, (lc.a_d,), drop_p=binding.drop_d, seeds=(seed_d,), inplace_last=True
            )
            y_down.addmm_(h_d, lc.b_d.t(), alpha=binding.lora_d.scaling)
            del swiglu_out
        else:
            y_down = _mlp_tiled_forward(
                h2,
                binding,
                inter,
                mlp_tile,
                seeds_gu=seeds_gu,
                seed_d=seed_d,
                offload_session=offload_session,
                layer_idx=layer_idx,
            )
            del h2
            gate_up = h_g = h_u = h_d = None

        x_out, rstd_post_ff = fused_post_norm_res_fwd(x_mid, y_down, binding.w_post_ff, binding.eps_post_ff)
        del x_mid
        ctx.invert_post_ff = keep_attn and _invert_post_mlp(binding.w_post_ff, dt)
        down_state = x_out if ctx.invert_post_ff else y_down
        del y_down
        if ctx.invert_post_ff:
            # Autograd checks for in-place changes to the frozen gain before using it as a divisor.
            extra_attn += (binding.w_post_ff,)

        ctx.binding = binding
        ctx.attn_fn = attn_fn
        ctx.direct_fa3 = direct_fa3
        ctx.tier = tier
        ctx.mlp_tile = mlp_tile
        ctx.dropout_seeds = dropout_seeds
        ctx.offload_session = offload_session
        ctx.layer_idx = layer_idx
        ctx.shape = (batch, seq_len, hidden)
        ctx.window_size = window_size
        ctx.has_rope = cos is not None and sin is not None

        empty = _empty_0(x.device, dt)
        cos_s = cos if ctx.has_rope else empty
        sin_s = sin if ctx.has_rope else empty

        if tier == TIER_FULL_SAVE:
            ctx.save_for_backward(
                x_2d,
                a_q, b_q, a_k, b_k, a_v, b_v, a_o, b_o, a_g, b_g, a_u, b_u, a_d, b_d,
                cos_s, sin_s,
                y_o, gate_pre, down_state, gate_up,
                rstd_in, rstd_post_attn, rstd_pre_ff, rstd_post_ff, q_rstd, k_rstd,
                h_q, h_k, h_v, h_o, h_g, h_u, h_d,
                *extra_attn,
            )
        elif tier == TIER_ATTN_KEPT_DOWN_EXEMPT:
            del gate_up, h_g, h_u, h_d
            ctx.save_for_backward(
                x_2d,
                a_q, b_q, a_k, b_k, a_v, b_v, a_o, b_o, a_g, b_g, a_u, b_u, a_d, b_d,
                cos_s, sin_s,
                y_o, gate_pre, down_state,
                rstd_in, rstd_post_attn, rstd_pre_ff, rstd_post_ff, q_rstd, k_rstd,
                h_q, h_k, h_v, h_o,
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

        if tier == TIER_FULL_SAVE:
            (
                y_o, gate_pre, down_state, gate_up,
                rstd_in, rstd_post_attn, rstd_pre_ff, rstd_post_ff, q_rstd, k_rstd,
                h_q, h_k, h_v, h_o, h_g, h_u, h_d,
                q_leaf, k_leaf, v_leaf, attn_out, attn_lse,
            ) = saved[17:]
            x_mid, _ = fused_post_norm_res_pre_norm_recompute(
                x_2d, y_o, binding.w_post_attn, rstd_post_attn, binding.w_pre_ff, rstd_pre_ff, write_h_next=False
            )
        elif tier == TIER_ATTN_KEPT_DOWN_EXEMPT:
            (
                y_o, gate_pre, down_state,
                rstd_in, rstd_post_attn, rstd_pre_ff, rstd_post_ff, q_rstd, k_rstd,
                h_q, h_k, h_v, h_o,
                q_leaf, k_leaf, v_leaf, attn_out, attn_lse,
            ) = saved[17:]
            x_mid, h2 = fused_post_norm_res_pre_norm_recompute(
                x_2d, y_o, binding.w_post_attn, rstd_post_attn, binding.w_pre_ff, rstd_pre_ff, write_h_next=True
            )
            if not use_tiled_mlp:
                gate_up, h_g, h_u = _gu_lora_forward(h2, binding, inter, seeds_gu=seeds_gu)
            h_d = None
        else:
            # Tier 2 (down_proj-exempt) or Tier 3 (full recompute)
            h1, rstd_in = centered_rmsnorm_fwd(x_2d, binding.w_in, binding.eps_in)
            qkvg, h_q, h_k, h_v = _qkv_lora_forward(h1, binding, q_cols, k_cols, seeds_qkv=seeds_qkv)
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
            (h_o,) = fused_masked_lora_a_fwd(
                gated_attn, (lc.a_o,), drop_p=binding.drop_o, seeds=(seed_o,), inplace_last=True
            )
            y_o.addmm_(h_o, lc.b_o.t(), alpha=binding.lora_o.scaling)
            del gated_attn
            x_mid, h2, rstd_post_attn, rstd_pre_ff = fused_post_norm_res_pre_norm_fwd(
                x_2d, y_o, binding.w_post_attn, binding.eps_post_attn, binding.w_pre_ff, binding.eps_pre_ff,
                write_x_mid=True,
            )
            if tier == TIER_DOWN_EXEMPT_CKPT:
                y_down, rstd_post_ff = saved[17], saved[18]
                if not use_tiled_mlp:
                    gate_up, h_g, h_u = _gu_lora_forward(h2, binding, inter, seeds_gu=seeds_gu)
                h_d = None
            elif use_tiled_mlp:
                y_down = _mlp_tiled_forward(h2, binding, inter, mlp_tile, seeds_gu=seeds_gu, seed_d=seed_d)
                _, rstd_post_ff = centered_rmsnorm_fwd(y_down, binding.w_post_ff, binding.eps_post_ff)
                h_d = None
            else:
                gate_up, h_g, h_u = _gu_lora_forward(h2, binding, inter, seeds_gu=seeds_gu)
                swiglu_re = (
                    _glu_forward(gate_up[:, :inter], gate_up[:, inter:], _GLU_SILU)
                    if gate_up.is_cuda
                    else _GLU_SILU._eager(gate_up[:, :inter], gate_up[:, inter:])
                )
                y_down = torch.mm(swiglu_re, binding.w_down.t())
                (h_d,) = fused_masked_lora_a_fwd(
                    swiglu_re, (lc.a_d,), drop_p=binding.drop_d, seeds=(seed_d,), inplace_last=True
                )
                y_down.addmm_(h_d, lc.b_d.t(), alpha=binding.lora_d.scaling)
                del swiglu_re
                _, rstd_post_ff = centered_rmsnorm_fwd(y_down, binding.w_post_ff, binding.eps_post_ff)

            down_state = y_down
            del y_down

        # Local tensor names now cover every remaining reader. Retained traversals keep the context's saves.
        del saved
        ctx.maybe_clear_saved_tensors()

        # --- 1 & 2. Post-FF RMSNorm + down_proj + SwiGLU + gate/up backward ---
        d_y_down = centered_rmsnorm_bwd_dx(
            dx_out, down_state, post_ff_weight, rstd_post_ff, residual=x_mid if ctx.invert_post_ff else None
        )
        del down_state, rstd_post_ff

        if use_tiled_mlp:
            d_h2, d_a_g, d_b_g, d_a_u, d_b_u, d_a_d, d_b_d = _mlp_tiled_backward(
                h2, d_y_down, binding, inter, mlp_tile,
                a_g.dtype, b_g.dtype, a_u.dtype, b_u.dtype, a_d.dtype, b_d.dtype,
                seeds_gu=seeds_gu, seed_d=seed_d,
                offload_session=ctx.offload_session, layer_idx=ctx.layer_idx,
            )
            del d_y_down, h2
        else:
            pack_derivatives = tier == TIER_FULL_SAVE and tokens > mlp_tile
            if pack_derivatives:
                d_gate_up = gate_up.new_empty((tokens, 2 * inter))
                d_swiglu = d_gate_up.view(-1)[: tokens * inter].view(tokens, inter)
                replay_dropped_swiglu_(gate_up, d_swiglu, binding.drop_d, seed_d, mlp_tile)
                d_h_d = torch.mm(d_y_down, lc.b_d)
                d_a_d = _scaled_mm_grad(d_h_d.t(), d_swiglu, binding.lora_d.scaling, a_d.dtype)
                torch.mm(d_y_down, binding.w_down, out=d_swiglu)
            else:
                d_swiglu = torch.mm(d_y_down, binding.w_down)
                d_h_d = torch.mm(d_y_down, lc.b_d)
            fused_masked_lora_dx_add_(
                d_swiglu, (d_h_d,), (lc.a_d,), (binding.lora_d.scaling,), drop_p=binding.drop_d, seeds=(seed_d,)
            )
            if pack_derivatives:
                expand_swiglu_derivative_(gate_up, d_gate_up, mlp_tile)
            else:
                d_gate_up = fused_swiglu_packed_bwd_with_out(
                    gate_up, d_swiglu, write_swiglu_inplace=True, drop_p=binding.drop_d, drop_seed=seed_d
                )
                if h_d is None:
                    h_d = torch.mm(d_swiglu, lc.a_d.t())
            del gate_up
            d_b_d = _scaled_mm_grad(d_y_down.t(), h_d, binding.lora_d.scaling, b_d.dtype)
            if not pack_derivatives:
                d_a_d = _scaled_mm_grad(d_h_d.t(), d_swiglu, binding.lora_d.scaling, a_d.dtype)
            del d_y_down, d_h_d, d_swiglu, h_d

            d_h2 = torch.mm(d_gate_up, binding.w_gu)
            d_h_g = torch.mm(d_gate_up[:, :inter], lc.b_g)
            d_h_u = torch.mm(d_gate_up[:, inter:], lc.b_u)
            s_gu = (binding.lora_g.scaling, binding.lora_u.scaling)
            fused_masked_lora_dx_add_(
                d_h2, (d_h_g, d_h_u), (lc.a_g, lc.a_u), s_gu, drop_p=binding.drop_gu, seeds=seeds_gu
            )
            d_b_g = _scaled_mm_grad(d_gate_up[:, :inter].t(), h_g, binding.lora_g.scaling, b_g.dtype)
            d_b_u = _scaled_mm_grad(d_gate_up[:, inter:].t(), h_u, binding.lora_u.scaling, b_u.dtype)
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
        d_x_mid, d_y_o = fused_sandwich_bwd(
            d_h2, dx_out, x_mid, y_o, binding.w_pre_ff, rstd_pre_ff, binding.w_post_attn, rstd_post_attn
        )
        del d_h2, x_mid, y_o, rstd_pre_ff, rstd_post_attn

        # --- 4. o_proj + sigmoid-gate backward ---
        d_gated = torch.mm(d_y_o, binding.w_o)
        d_h_o = torch.mm(d_y_o, lc.b_o)
        fused_masked_lora_dx_add_(
            d_gated, (d_h_o,), (lc.a_o,), (binding.lora_o.scaling,), drop_p=binding.drop_o, seeds=(seed_o,)
        )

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
        d_a_o = _scaled_mm_grad(d_h_o.t(), gated_recomp, binding.lora_o.scaling, a_o.dtype)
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
        d_h_q = torch.mm(d_qkvg[:, :q_cols], lc.b_q)
        d_h_k = torch.mm(d_qkvg[:, q_cols : q_cols + k_cols], lc.b_k)
        d_h_v = torch.mm(d_qkvg[:, q_cols + k_cols : q_cols + 2 * k_cols], lc.b_v)
        s_qkv = (binding.lora_q.scaling, binding.lora_k.scaling, binding.lora_v.scaling)

        d_b_q = _scaled_mm_grad(d_qkvg[:, :q_cols].t(), h_q, binding.lora_q.scaling, b_q.dtype)
        d_b_k = _scaled_mm_grad(d_qkvg[:, q_cols : q_cols + k_cols].t(), h_k, binding.lora_k.scaling, b_k.dtype)
        d_b_v = _scaled_mm_grad(
            d_qkvg[:, q_cols + k_cols : q_cols + 2 * k_cols].t(), h_v, binding.lora_v.scaling, b_v.dtype
        )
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
        del h_q, h_k, h_v

        dx_in = None
        if ctx.needs_input_grad[0]:
            d_h1 = torch.mm(d_qkvg, binding.w_qkvg)
            fused_masked_lora_dx_add_(
                d_h1, (d_h_q, d_h_k, d_h_v), (lc.a_q, lc.a_k, lc.a_v), s_qkv, drop_p=binding.drop_qkv, seeds=seeds_qkv
            )
            dx_in = centered_rmsnorm_bwd_dx(d_h1, x_2d, binding.w_in, rstd_in, add_to=d_x_mid).view(batch, seq_len, hidden)
        del d_qkvg, d_h_q, d_h_k, d_h_v, d_x_mid, rstd_in

        return (
            dx_in,
            d_a_q, d_b_q, d_a_k, d_b_k, d_a_v, d_b_v, d_a_o, d_b_o, d_a_g, d_b_g, d_a_u, d_b_u, d_a_d, d_b_d,
            None, None, None, None, None, None, None, None, None,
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
        check_pos = not single_doc_proved and seq_len > 1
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
) -> int:
    if device.type != "cuda":
        return 1 << 60
    total = torch.cuda.get_device_properties(device).total_memory
    allocated = torch.cuda.memory_allocated(device)
    ce_scratch = min(tokens, 4096) * vocab_size * element_size + 2 * tokens * hidden_size * element_size
    attn_bwd_scratch = tokens * (5 * q_dim + 2 * kv_dim) * element_size
    mlp_tile_scratch = min(tokens, _MLP_TILE_TOKENS) * 5 * inter_dim * element_size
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
        if pixel_values is not None or pixel_values_videos is not None:
            media = pixel_values if pixel_values is not None else pixel_values_videos
            _restore_vision_submodules(self, media.device)
        elif uses_muse_glimmer_fused_layer() and mm_encoder_outputs is None:
            if self.training:
                _offload_unused_vision_submodules(self)
            if inputs_embeds is None and input_ids is not None:
                # Avoid upstream boolean-index assignment (syncing nonzero on CUDA) on text-only rows.
                multimodal_mask = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)
                inputs_embeds = self.get_input_embeddings()(input_ids.masked_fill(multimodal_mask, 0))
                input_ids = None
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

        hidden = int(hidden_states.shape[2])
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
        cos, sin = self.rotary_emb(hidden_states, position_ids)

        b0 = bindings[0]
        tokens = batch * seq_len
        q_dim = b0.n_q_heads * b0.head_dim
        kv_dim = b0.n_kv_heads * b0.head_dim
        avail_bytes = _available_activation_bytes(
            hidden_states.device,
            tokens=tokens,
            hidden_size=hidden,
            q_dim=q_dim,
            kv_dim=kv_dim,
            inter_dim=b0.inter_dim,
            vocab_size=int(getattr(self.config, "vocab_size", 202048)),
            element_size=hidden_states.element_size(),
        )
        layer_types = self.config.layer_types[: len(layers)]
        override = _remat_tier_override()
        invertible_post_mlp = frozenset(
            i for i, binding in enumerate(bindings[:-1]) if _invert_post_mlp(binding.w_post_ff, hidden_states.dtype)
        )

        def plan_for_bytes(available: int) -> list[int]:
            return resolve_layer_tiers(
                len(layers), layer_types, tokens=tokens, hidden_size=hidden, q_dim=q_dim, kv_dim=kv_dim,
                inter_dim=b0.inter_dim, n_q_heads=b0.n_q_heads, element_size=hidden_states.element_size(),
                available_bytes=max(0, available), lora_rank=max(b0.lora_q.a.shape[0], b0.lora_g.a.shape[0]),
                override=override, invertible_post_mlp=invertible_post_mlp,
            )

        tiers = plan_for_bytes(avail_bytes)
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
            # A reusable stage is already included in the allocator's live byte count.
            if not pool.has_gpu_stage(_MLP_TILE_TOKENS, 2 * b0.inter_dim, hidden_states.dtype):
                remaining -= 2 * slot_bytes
                offload_tiers = plan_for_bytes(remaining)
            # Prioritize Tier-1 layers (already keep attention+down), then Tier-2, then Tier-3.
            offload_candidates = [
                i for t_target in (TIER_ATTN_KEPT_DOWN_EXEMPT, TIER_DOWN_EXEMPT_CKPT, TIER_FULL_CKPT)
                for i, t in enumerate(offload_tiers)
                if t == t_target
            ]
            if offload_candidates:
                # On datacenter Blackwell the projections outrun the host link during long tiled MLPs.
                # With four full tiles, successive pairs of writers leave time for each outgoing copy.
                blackwell = torch.cuda.get_device_capability(hidden_states.device)[0] == 10
                paired = blackwell and tokens == 4 * _MLP_TILE_TOKENS
                three_tile_layers: frozenset[int] = frozenset()
                if paired and override is None:
                    # The third forward slot must fit alongside all retained activations.
                    after_slot = remaining - slot_bytes
                    minimum = len(layers) * tokens * hidden * hidden_states.element_size()
                    if after_slot >= minimum and plan_for_bytes(after_slot) == offload_tiers:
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
                )
                if offload_session.active_layers:
                    tiers = offload_tiers
                else:
                    offload_session = None

        n_offload = len(offload_session.active_layers) if offload_session is not None else 0
        shape_key = (batch, seq_len, tuple(tiers), n_offload)
        if getattr(self, "_halo_logged_plan", None) != shape_key:
            self._halo_logged_plan = shape_key
            counts = {t: tiers.count(t) for t in sorted(set(tiers))}
            logger.info(
                "Muse Glimmer fused path active: shape=%dx%d, avail=%.2f GiB, lora_drop=%.3f, tiers=%s, offload_gu=%d",
                batch,
                seq_len,
                avail_bytes / 1024**3,
                b0.drop_qkv,
                counts,
                n_offload,
            )

        any_drop = any(
            (b.drop_qkv > 0.0) or (b.drop_o > 0.0) or (b.drop_gu > 0.0) or (b.drop_d > 0.0) for b in bindings
        )
        seeds = _sample_layer_dropout_seeds(len(bindings), any_drop)
        rope_thetas = self.config.layer_rope_theta
        for i, binding in enumerate(bindings):
            use_rope = bool(rope_thetas[i])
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
            )

        if offload_session is not None:
            offload_session.start_backward_prefetch()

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
    head_dim = attn.head_dim
    warm_muse_glimmer_kernels(
        w_q.device,
        w_q.dtype,
        layer0.input_layernorm.weight.dtype,
        layer0.hidden_size,
        q_mod.out_features // head_dim,
        k_mod.out_features // head_dim,
        head_dim,
        gate_mod.out_features,
    )
    lora_a = getattr(attn.q_proj, "lora_A", None)
    lora_rank = next(iter(lora_a.values())).weight.shape[0] if isinstance(lora_a, nn.ModuleDict) and lora_a else 64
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

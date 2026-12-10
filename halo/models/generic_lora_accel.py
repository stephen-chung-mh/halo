"""Cross-family single-GPU exact-BF16 PEFT LoRA & adaptive gradient-checkpointing accelerator.

Accelerates standard HuggingFace dense/VLM PEFT LoRA models during single-GPU SFT via:
  1. Exact-BF16 per-instance ``LoraLinear`` autograd reusing Halo's epoch BF16 cache & TMA epilogues.
  2. VRAM-aware adaptive ``GradientCheckpointingLayer`` relaxation (``use_reentrant=False`` only).
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.kernels.lora_epilogues import fused_add_dropout_mm_, stateless_dropout
from halo.models.lora_cache import lora_optim_epoch

_SAFETY_CUSHION_MIN_BYTES = 12 * 1024**3
_SAFETY_CUSHION_FRACTION = 0.18
_LAYER_ACT_OVERHEAD_MULT = 1.35


def _cfg_int(config: Any, field: str, default: int = 0) -> int:
    """Read an integer config field safely across composite and per-layer heterogeneous configs (e.g., Gemma 4)."""
    try:
        from halo.models.introspection.config_access import get_config_field  # noqa: PLC0415

        val = get_config_field(config, field, None, per_layer_reduce=max)
    except Exception:
        val = getattr(config, field, None)
    return int(val) if val is not None else default


def estimate_dense_decoder_layer_act_bytes(config: Any, tokens: int, element_size: int = 2) -> int:
    """Conservative per-layer uncheckpointed activation footprint for a standard GQA + SwiGLU layer."""
    hidden = _cfg_int(config, "hidden_size", 0)
    inter = _cfg_int(config, "intermediate_size", 0)
    n_q = _cfg_int(config, "num_attention_heads", 0)
    n_kv = _cfg_int(config, "num_key_value_heads", n_q) or n_q
    head_dim = _cfg_int(config, "head_dim", 0) or (hidden // max(n_q, 1))
    if hidden <= 0 or inter <= 0 or n_q <= 0 or head_dim <= 0 or tokens <= 0:
        return 0
    q_dim = n_q * head_dim
    kv_dim = n_kv * head_dim
    # Post-norm residual + Q/K/V/O + FlashAttn LSE + SwiGLU gate/up/act + LoRA inputs.
    bytes_per_tok = (
        (4 * hidden + 2 * q_dim + 2 * kv_dim + 3 * inter) * element_size + n_q * 4  # FP32 LSE
    )
    return int(tokens * bytes_per_tok * _LAYER_ACT_OVERHEAD_MULT)


def estimate_fused_ce_head_workspace_bytes(config: Any, tokens: int, chunk_size: int = 4096) -> int:
    """Conservative peak workspace estimate for ``fused_linear_cross_entropy`` overlapping retained backbone acts.

    Uses ``c_cap = min(tokens, chunk_size)`` (``4096`` covers B200's up-to-4095 single-row chunk as well as
    H200's 3328-row cap, never clipped to ``n_active``) floored by dense ``2 * tokens * hidden`` hidden-grad bytes.
    """
    vocab = _cfg_int(config, "vocab_size", 0)
    hidden = _cfg_int(config, "hidden_size", 0)
    if vocab <= 0 or hidden <= 0 or tokens <= 0:
        return 0
    c_cap = min(int(tokens), int(chunk_size))
    # Worst-case logits + grad_logits/dx workspace, floored by dense hidden grad (2*T*H).
    return max(int(c_cap * (vocab + hidden) * 4), int(2 * int(tokens) * hidden))


def estimate_step1_opt_headroom_bytes(model: nn.Module, multiplier: int = 3) -> int:
    """Conservative Step-1 lazy-optimizer headroom before the first ``optimizer.step()``."""
    trainable_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    return int(trainable_bytes * max(0, int(multiplier)))


def plan_adaptive_uncheckpointed_layers(
    num_layers: int,
    est_layer_bytes: int,
    free_bytes: int,
    total_bytes: int,
    head_workspace_bytes: int = 0,
    step1_opt_headroom_bytes: int = 0,
) -> int:
    """Return number of prefix layers safe to run uncheckpointed under current free GPU VRAM."""
    if num_layers <= 0 or est_layer_bytes <= 0 or total_bytes <= 0:
        return 0
    cushion = max(_SAFETY_CUSHION_MIN_BYTES, int(total_bytes * _SAFETY_CUSHION_FRACTION))
    usable = max(
        0,
        free_bytes - cushion - max(0, int(head_workspace_bytes)) - max(0, int(step1_opt_headroom_bytes)),
    )
    return min(num_layers, usable // est_layer_bytes)


def _declares_non_reentrant(fn: Any) -> bool:
    """Return True iff checkpoint callable explicitly binds ``use_reentrant=False``."""
    if fn is None:
        return False
    if isinstance(fn, functools.partial):
        if fn.keywords and fn.keywords.get("use_reentrant") is False:
            return True
        return _declares_non_reentrant(fn.func)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get("use_reentrant")
    return param is not None and param.default is False


def _resolve_text_stack(backbone: nn.Module) -> tuple[nn.Module, Any]:
    """Return ``(text_module, text_config)`` for both dense CausalLM and composite VLM backbones."""
    text_mod = backbone
    try:
        from halo.models.introspection.module_tree import backbone_with_layers  # noqa: PLC0415

        found = backbone_with_layers(backbone)
        if found is not None:
            text_mod = found
    except Exception:
        lm = getattr(backbone, "language_model", None)
        if isinstance(lm, nn.Module):
            text_mod = lm
    cfg = getattr(text_mod, "config", None)
    if cfg is None:
        root_cfg = getattr(backbone, "config", None)
        try:
            from halo.models.introspection.config_access import text_config  # noqa: PLC0415

            cfg = text_config(root_cfg) if root_cfg is not None else None
        except Exception:
            cfg = getattr(root_cfg, "text_config", root_cfg)
    return text_mod, cfg


def _is_lowp_qualified(backbone: nn.Module, root: nn.Module | None = None) -> bool:
    from halo.models.introspection.config_access import model_type_matches  # noqa: PLC0415
    from halo.models.introspection.module_tree import backbone_with_layers  # noqa: PLC0415
    from halo.models.introspection.unwrapping import base_transformers_model  # noqa: PLC0415

    queue: list[Any] = [backbone]
    if root is not None and root is not backbone:
        queue.append(root)
    for start in list(queue):
        if isinstance(start, nn.Module):
            base = base_transformers_model(start)
            if base is not None:
                queue.append(base)
            layered = backbone_with_layers(start)
            if layered is not None:
                queue.append(layered)

    seen: set[int] = set()
    idx = 0
    while idx < len(queue):
        mod = queue[idx]
        idx += 1
        if mod is None or id(mod) in seen:
            continue
        seen.add(id(mod))
        if (
            getattr(mod, "_halo_lowp_qualified", False)
            or getattr(mod, "_halo_muse_glimmer_fused", False)
            or hasattr(mod, "_halo_static_graph")
        ):
            return True
        fwd = getattr(mod, "forward", None)
        if fwd is not None and (
            getattr(fwd, "_halo_muse_glimmer_fused", False)
            or getattr(fwd, "_halo_muse_glimmer_vision_offload", False)
        ):
            return True
        cfg = getattr(mod, "config", None)
        if cfg is not None and model_type_matches(cfg, "muse_glimmer"):
            return True
        for attr in ("module", "base_model", "model", "language_model"):
            child = getattr(mod, attr, None)
            if isinstance(child, nn.Module) and id(child) not in seen:
                queue.append(child)
    return False


def _is_looped_config(cfg: Any) -> bool:
    if cfg is None:
        return False
    try:
        from halo.models.introspection.loops import is_looped  # noqa: PLC0415

        if is_looped(cfg):
            return True
    except Exception:
        pass
    return bool(
        (getattr(cfg, "loop_num_passes", 1) or 1) > 1
        or (getattr(cfg, "loop_count", 1) or 1) > 1
        or (getattr(cfg, "num_loops", 1) or 1) > 1
    )


def _find_eligible_gc_layers(backbone: nn.Module) -> tuple[list[nn.Module], Any] | None:
    """Locate homogeneous non-reentrant checkpointed decoder layers, or return None if ineligible."""
    text_mod, cfg = _resolve_text_stack(backbone)
    if _is_looped_config(cfg):
        return None
    layers: Any = None
    try:
        from halo.models.introspection.module_tree import decoder_layers  # noqa: PLC0415

        layers = decoder_layers(text_mod)
    except Exception:
        layers = getattr(text_mod, "layers", None)
    if not isinstance(layers, (nn.ModuleList, list)) or len(layers) == 0 or cfg is None:
        return None
    out: list[nn.Module] = []
    for layer in layers:
        if not getattr(layer, "gradient_checkpointing", False):
            return None
        if not _declares_non_reentrant(getattr(layer, "_gradient_checkpointing_func", None)):
            return None
        out.append(layer)
    return out, cfg


class _FastBf16LoraLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        a_bf16: torch.Tensor,
        b_bf16: torch.Tensor,
        scaling: float,
        drop_p: float,
        seed: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        out = torch.mm(x_2d, w_base.t())
        x_d = stateless_dropout(x_2d, drop_p, seed) if drop_p > 0.0 else x_2d
        h = torch.mm(x_d, a_bf16.t())
        out.addmm_(h, b_bf16.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x_2d, h, w_base, a_bf16, b_bf16)
        ctx.meta = (orig_shape, scaling, drop_p, seed, a_w.dtype, b_w.dtype)
        return out.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, w_base, a_bf16, b_bf16 = ctx.saved_tensors
        orig_shape, scaling, drop_p, seed, a_dt, b_dt = ctx.meta
        dy = grad_out.reshape(-1, w_base.shape[0])
        if not dy.is_contiguous():
            dy = dy.contiguous()
        need_dx = ctx.needs_input_grad[0]
        need_da = ctx.needs_input_grad[2]
        need_db = ctx.needs_input_grad[3]
        d_h = None
        if need_dx or need_da:
            d_h = torch.mm(dy, b_bf16)
            if scaling != 1.0:
                d_h.mul_(scaling)
        d_b_out = None
        if need_db:
            d_b = torch.mm(dy.t(), h)
            if scaling != 1.0:
                d_b.mul_(scaling)
            d_b_out = d_b.to(b_dt) if d_b.dtype != b_dt else d_b
        d_a_out = None
        if need_da and d_h is not None:
            x_d = stateless_dropout(x_2d, drop_p, seed) if drop_p > 0.0 else x_2d
            d_a = torch.mm(d_h.t(), x_d)
            d_a_out = d_a.to(a_dt) if d_a.dtype != a_dt else d_a
        d_x_out = None
        if need_dx and d_h is not None:
            d_x = torch.mm(dy, w_base)
            if drop_p > 0.0:
                fused_add_dropout_mm_(d_x, d_h, a_bf16, drop_p, seed)
            else:
                d_x.addmm_(d_h, a_bf16)
            d_x_out = d_x.view(orig_shape)
        return (
            d_x_out,
            None,
            d_a_out,
            d_b_out,
            None,
            None,
            None,
            None,
            None,
        )


def _install_fast_lora_on_backbone(backbone: nn.Module) -> bool:
    """Attach exact-BF16 fast dispatch onto eligible ``LoraLinear`` instances inside ``backbone`` once."""
    if getattr(backbone, "_halo_generic_lora_installed", False):
        return True
    try:
        from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: PLC0415
    except Exception:
        return False

    installed = 0
    for linear in backbone.modules():
        if not isinstance(linear, LoraLinear) or getattr(linear, "_halo_fast_lora_wrapped", False):
            continue
        orig_forward = linear.forward

        def _make_fast_forward(mod: Any, orig_fn: Any):
            def _fast_lora_forward(x: torch.Tensor, *args, **kwargs):
                # Allow grad=False during use_reentrant=False checkpoint initial forward (training=True),
                # so initial forward and backward recompute draw the exact same CPU RNG seed & fmix32 mask.
                if (
                    args
                    or kwargs
                    or not mod.training
                    or torch.is_inference_mode_enabled()
                    or mod.disable_adapters
                    or mod.merged
                    or len(mod.active_adapters) != 1
                    or mod._forward_hooks
                    or not x.is_cuda
                    or x.numel() == 0
                    or x.dtype != torch.bfloat16
                ):
                    return orig_fn(x, *args, **kwargs)
                adapter = mod.active_adapters[0]
                if (
                    adapter not in mod.lora_A
                    or adapter not in mod.lora_B
                    or adapter in getattr(mod, "lora_variant", {})
                    or getattr(mod, "use_dora", {}).get(adapter, False)
                ):
                    return orig_fn(x, *args, **kwargs)
                base = mod.base_layer
                if (
                    type(base) is not nn.Linear
                    or base.bias is not None
                    or base.weight.requires_grad
                    or base._forward_hooks
                    or type(base.weight.data) is not torch.Tensor
                    or base.weight.dtype != torch.bfloat16
                    or not base.weight.is_contiguous()
                ):
                    return orig_fn(x, *args, **kwargs)
                lora_a_mod = mod.lora_A[adapter]
                lora_b_mod = mod.lora_B[adapter]
                if getattr(lora_a_mod, "bias", None) is not None or getattr(lora_b_mod, "bias", None) is not None:
                    return orig_fn(x, *args, **kwargs)
                a_w = lora_a_mod.weight
                b_w = lora_b_mod.weight
                if (
                    type(a_w.data) is not torch.Tensor
                    or type(b_w.data) is not torch.Tensor
                    or not a_w.requires_grad
                    or not b_w.requires_grad
                    or a_w.device != x.device
                    or b_w.device != x.device
                ):
                    return orig_fn(x, *args, **kwargs)
                drop = mod.lora_dropout[adapter]
                drop_p = float(drop.p) if isinstance(drop, nn.Dropout) else 0.0
                if drop_p < 0.0 or drop_p >= 1.0:
                    return orig_fn(x, *args, **kwargs)
                epoch = lora_optim_epoch()
                cache = getattr(mod, "_halo_fast_lora_cache", None)
                if cache is None or cache[0] != epoch or cache[1] != a_w._version or cache[2] != b_w._version:
                    a_bf16 = (
                        a_w.detach().to(torch.bfloat16).contiguous()
                        if a_w.dtype != torch.bfloat16
                        else a_w.detach().contiguous()
                    )
                    b_bf16 = (
                        b_w.detach().to(torch.bfloat16).contiguous()
                        if b_w.dtype != torch.bfloat16
                        else b_w.detach().contiguous()
                    )
                    cache = (epoch, a_w._version, b_w._version, a_bf16, b_bf16)
                    mod._halo_fast_lora_cache = cache
                _, _, _, a_bf16, b_bf16 = cache
                if a_bf16.device != x.device or b_bf16.device != x.device:
                    a_bf16 = a_w.detach().to(device=x.device, dtype=torch.bfloat16).contiguous()
                    b_bf16 = b_w.detach().to(device=x.device, dtype=torch.bfloat16).contiguous()
                    mod._halo_fast_lora_cache = (epoch, a_w._version, b_w._version, a_bf16, b_bf16)
                seed = int(torch.randint(0, 1 << 31, (), dtype=torch.int64).item()) if drop_p > 0.0 else 0
                scaling = float(mod.scaling[adapter])
                if not torch.is_grad_enabled():
                    orig_shape = x.shape
                    x_2d = x.reshape(-1, orig_shape[-1])
                    if not x_2d.is_contiguous():
                        x_2d = x_2d.contiguous()
                    out = torch.mm(x_2d, base.weight.t())
                    x_d = stateless_dropout(x_2d, drop_p, seed) if drop_p > 0.0 else x_2d
                    out.addmm_(torch.mm(x_d, a_bf16.t()), b_bf16.t(), beta=1.0, alpha=scaling)
                    return out.view(*orig_shape[:-1], base.weight.shape[0])
                return _FastBf16LoraLinearFn.apply(x, base.weight, a_w, b_w, a_bf16, b_bf16, scaling, drop_p, seed)

            return _fast_lora_forward

        linear.forward = _make_fast_forward(linear, orig_forward)
        linear._halo_fast_lora_wrapped = True
        installed += 1

    backbone._halo_generic_lora_installed = installed > 0
    return installed > 0


@contextmanager
def generic_single_gpu_lora_context(
    model_or_backbone: nn.Module,
    *,
    tokens: int,
    device: torch.device | None = None,
    enabled: bool = True,
    optimizer_stepped: bool = True,
) -> Iterator[None]:
    """Scope exact-BF16 PEFT LoRA installation and adaptive GC relaxation to one single-GPU SFT compute_loss.

    Intended to wrap at the ``DistributedSFTTrainer.compute_loss`` boundary (covering both Halo's
    ``_fused_sft_head_forward`` and the ``Trainer.compute_loss`` fallback when a family uses Liger FLCE).
    """
    if (
        not enabled
        or getattr(model_or_backbone, "_halo_generic_lora_skip", False)
        or not env_flag("HALO_GENERIC_LORA_ACCEL", True)
    ):
        yield
        return
    backbone = model_or_backbone
    from halo.models.introspection.module_tree import hidden_state_backbone  # noqa: PLC0415

    try:
        resolved = hidden_state_backbone(model_or_backbone)
        if resolved is not None:
            backbone = resolved
    except Exception:
        pass
    if not backbone.training or not torch.is_grad_enabled():
        yield
        return
    if _is_lowp_qualified(backbone, root=model_or_backbone):
        model_or_backbone._halo_generic_lora_skip = True
        yield
        return

    _install_fast_lora_on_backbone(backbone)
    relaxed_layers: list[tuple[nn.Module, bool]] = []
    if env_flag("HALO_ADAPTIVE_SINGLE_GPU_GC", True) and tokens > 0:
        found = _find_eligible_gc_layers(backbone)
        if found is not None:
            layers, cfg = found
            dev = device
            if dev is None:
                p0 = next(backbone.parameters(), None)
                dev = p0.device if p0 is not None else None
            if dev is not None and dev.type == "cuda":
                plan_cache: dict[tuple[int, bool, int], int] | None = getattr(
                    backbone, "_halo_generic_gc_plan_cache", None
                )
                if plan_cache is None:
                    plan_cache = {}
                    backbone._halo_generic_gc_plan_cache = plan_cache
                plan_key = (int(tokens), bool(optimizer_stepped), len(layers))
                n_keep = plan_cache.get(plan_key)
                if n_keep is None:
                    est = estimate_dense_decoder_layer_act_bytes(cfg, tokens)
                    head_ws = estimate_fused_ce_head_workspace_bytes(cfg, tokens)
                    free_driver_b, total_b = torch.cuda.mem_get_info(dev)
                    cached_free_b = max(0, torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))
                    avail_b = free_driver_b + cached_free_b
                    opt_headroom_b = 0 if optimizer_stepped else estimate_step1_opt_headroom_bytes(model_or_backbone)
                    n_keep = plan_adaptive_uncheckpointed_layers(
                        len(layers),
                        est,
                        avail_b,
                        total_b,
                        head_workspace_bytes=head_ws,
                        step1_opt_headroom_bytes=opt_headroom_b,
                    )
                    plan_cache[plan_key] = n_keep
                if n_keep > 0:
                    for layer in layers[:n_keep]:
                        relaxed_layers.append((layer, bool(layer.gradient_checkpointing)))
                        layer.gradient_checkpointing = False

    try:
        yield
    finally:
        for layer, orig in relaxed_layers:
            layer.gradient_checkpointing = orig

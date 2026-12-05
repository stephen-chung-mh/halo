"""Cross-family hybrid GPU-hot / pinned-CPU-cold frozen embedding wrapper for capacity-bound single-GPU training.

Keeps the most frequent ``hot_rows`` vocabulary rows on GPU while relocating the full frozen embedding table to pinned
host memory, preserving exact bit-identical outputs and full ``state_dict`` shape/dtype compatibility.
"""

from __future__ import annotations

import contextlib
import logging

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

_HOST_EMBED_STATE_ATTR = "_halo_host_embedding_state"
_HOST_EMBED_ORIG_ATTR = "_halo_host_embedding_orig_forward"
_MIN_VOCAB_FOR_OFFLOAD = 65536
_DEFAULT_HOT_ROWS = 16384


def host_embedding_offload_enabled() -> bool:
    return env_flag("HALO_HOST_EMBEDDING_OFFLOAD", True)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
    )


def restore_frozen_embedding(module: nn.Module) -> bool:
    """Restore an offloaded embedding table back to its original CUDA device."""
    state = getattr(module, _HOST_EMBED_STATE_ATTR, None)
    if state is None:
        return False
    device: torch.device = state["device"]
    orig_fwd = getattr(module, _HOST_EMBED_ORIG_ATTR, None)
    module.weight.data = module.weight.data.to(device)
    if orig_fwd is not None:
        module.forward = orig_fwd
    delattr(module, _HOST_EMBED_STATE_ATTR)
    if hasattr(module, _HOST_EMBED_ORIG_ATTR):
        delattr(module, _HOST_EMBED_ORIG_ATTR)
    return True


def _is_supported_embedding(module: nn.Module) -> tuple[bool, nn.Module | None]:
    """Accept plain ``nn.Embedding`` or single-post-norm embedding subclasses (e.g. ``MuseGlimmerTextNormedEmbedding``)."""
    if not isinstance(module, nn.Embedding):
        return False, None
    if module.max_norm is not None or module.sparse:
        return False, None
    if type(module) is nn.Embedding:
        return True, None
    if (
        type(module).__name__ == "MuseGlimmerTextNormedEmbedding"
        and hasattr(module, "embed_norm")
        and set(module._modules.keys()) == {"embed_norm"}
    ):
        return True, module.embed_norm
    return False, None


def maybe_offload_frozen_embedding(
    module: nn.Module | None,
    *,
    hot_rows: int = _DEFAULT_HOT_ROWS,
) -> bool:
    """Relocate a large frozen single-GPU embedding table to pinned host RAM with a GPU hot-token cache.

    Returns ``True`` if the embedding is offloaded (either already or just relocated), ``False`` otherwise.
    """
    if module is None or not host_embedding_offload_enabled():
        return False
    if getattr(module, _HOST_EMBED_STATE_ATTR, None) is not None:
        return True
    supported, post_norm = _is_supported_embedding(module)
    if not supported or get_global_world_size() > 1 or _has_hooks(module):
        return False
    weight = module.weight
    if (
        weight.requires_grad
        or type(weight) is not nn.Parameter
        or type(weight.data) is not torch.Tensor
        or not weight.is_cuda
        or weight.ndim != 2
        or weight.shape[0] < _MIN_VOCAB_FOR_OFFLOAD
    ):
        return False

    vocab_size, hidden_dim = int(weight.shape[0]), int(weight.shape[1])
    hot_k = min(hot_rows, vocab_size)
    device = weight.device
    dtype = weight.dtype

    # Fail-closed 2-token parity check before relocating so custom embedding subclasses never silently drift.
    with torch.no_grad():
        probe_ids = torch.tensor([[0, vocab_size - 1]], device=device, dtype=torch.long)
        probe_ref = module(probe_ids)
        probe_cmp = torch.index_select(weight.data, 0, probe_ids.reshape(-1)).view(1, 2, hidden_dim)
        if post_norm is not None:
            probe_cmp = post_norm(probe_cmp)
        if not torch.equal(probe_ref, probe_cmp):
            return False

    hot_gpu = weight.data[:hot_k].detach().clone()
    host_cpu = weight.data.detach().to("cpu", non_blocking=False)
    with contextlib.suppress(RuntimeError):
        host_cpu = host_cpu.pin_memory()
    weight.data = host_cpu
    orig_forward = module.forward
    state: dict = {
        "device": device,
        "hot_gpu": hot_gpu,
        "hot_k": hot_k,
        "pin_buf": None,
        "hidden_dim": hidden_dim,
        "dtype": dtype,
        "post_norm": post_norm,
    }
    setattr(module, _HOST_EMBED_STATE_ATTR, state)
    setattr(module, _HOST_EMBED_ORIG_ATTR, orig_forward)

    def _hybrid_forward(input_ids: torch.Tensor) -> torch.Tensor:
        w = module.weight
        if w.requires_grad or w.is_cuda:
            restore_frozen_embedding(module)
            return orig_forward(input_ids)
        if not input_ids.is_cuda:
            return orig_forward(input_ids)
        orig_shape = input_ids.shape
        flat_gpu = input_ids.reshape(-1)
        n_tok = int(flat_gpu.numel())
        out_2d = torch.empty((n_tok, hidden_dim), device=device, dtype=dtype)
        # Blocking D2H on tiny int64 ids also synchronizes the default stream before reusing pin_buf.
        ids_cpu = flat_gpu.detach().to("cpu", non_blocking=False)
        cold_pos_cpu = (ids_cpu >= hot_k).nonzero(as_tuple=False).squeeze(-1)
        torch.index_select(hot_gpu, 0, flat_gpu.clamp(0, hot_k - 1), out=out_2d)
        n_cold = int(cold_pos_cpu.numel())
        if n_cold > 0:
            pin_buf: torch.Tensor | None = state["pin_buf"]
            if pin_buf is None or pin_buf.shape[0] < n_cold:
                alloc_rows = max(n_cold, 4096)
                pin_buf = torch.empty((alloc_rows, hidden_dim), dtype=dtype, pin_memory=True)
                state["pin_buf"] = pin_buf
            cold_tok_cpu = ids_cpu.index_select(0, cold_pos_cpu)
            cold_slice = pin_buf[:n_cold]
            torch.index_select(w.data, 0, cold_tok_cpu, out=cold_slice)
            cold_pos_gpu = cold_pos_cpu.to(device, non_blocking=True)
            cold_emb_gpu = cold_slice.to(device, non_blocking=True)
            out_2d.index_copy_(0, cold_pos_gpu, cold_emb_gpu)
        out = out_2d.view(*orig_shape, hidden_dim)
        if post_norm is not None:
            out = post_norm(out)
        return out

    module.forward = _hybrid_forward
    saved_gib = (vocab_size - hot_k) * hidden_dim * weight.element_size() / (1024**3)
    logger.info(
        "Relocated frozen embed_tokens (%dx%d) to pinned host RAM with hot-%d GPU cache (freed %.2f GiB)",
        vocab_size,
        hidden_dim,
        hot_k,
        saved_gib,
    )
    return True

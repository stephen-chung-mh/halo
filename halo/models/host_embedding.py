"""Cross-family hybrid GPU-hot / pinned-CPU-cold frozen embedding wrapper for capacity-bound single-GPU training.

Keeps the most frequent ``hot_rows`` vocabulary rows on GPU while relocating the full frozen embedding table to pinned
host memory, preserving exact bit-identical outputs and full ``state_dict`` shape/dtype compatibility.
"""

from __future__ import annotations

import contextlib
import logging
import types
import weakref

import torch
import torch.nn as nn
from transformers.modeling_utils import PreTrainedModel

from halo.env import env_flag
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

_HOST_EMBED_STATE_ATTR = "_halo_host_embedding_state"
_HOST_EMBED_ORIG_ATTR = "_halo_host_embedding_orig_forward"
_MIN_VOCAB_FOR_OFFLOAD = 65536
_DEFAULT_HOT_ROWS = 32768
_MAX_STAGED_CPU_IDS = 4
_PIN_RING_SLOTS = 4
_HF_MAKE_INPUTS_REQUIRE_GRADS_CODE: types.CodeType | None = next(
    (
        c
        for c in PreTrainedModel.enable_input_require_grads.__code__.co_consts
        if isinstance(c, types.CodeType) and c.co_name == "make_inputs_require_grads"
    ),
    None,
)
_staged_cpu_input_ids: list[
    tuple[weakref.ref[torch.Tensor], int, tuple[int, ...], tuple[int, ...], int, torch.Tensor, int]
] = []


def stage_cpu_input_ids(gpu_ids: torch.Tensor, cpu_ids: torch.Tensor) -> None:
    """Record a CPU copy of ``gpu_ids`` (already on CPU before H2D) so host-embedding avoids a blocking D2H sync."""
    if (
        type(gpu_ids) is not torch.Tensor
        or type(cpu_ids) is not torch.Tensor
        or cpu_ids.device.type != "cpu"
        or gpu_ids.shape != cpu_ids.shape
        or gpu_ids.dtype != cpu_ids.dtype
        or gpu_ids.is_inference()
        or cpu_ids.is_inference()
    ):
        return
    try:
        gpu_ver = int(gpu_ids._version)
        cpu_flat = (
            cpu_ids.detach().reshape(-1) if cpu_ids.is_contiguous() else cpu_ids.detach().contiguous().reshape(-1)
        )
        cpu_ver = int(cpu_flat._version)
    except RuntimeError:
        return
    entry = (
        weakref.ref(gpu_ids),
        int(gpu_ids.data_ptr()),
        tuple(int(s) for s in gpu_ids.shape),
        tuple(int(s) for s in gpu_ids.stride()),
        gpu_ver,
        cpu_flat,
        cpu_ver,
    )
    _staged_cpu_input_ids[:] = [e for e in _staged_cpu_input_ids if e[0]() is not None][-(_MAX_STAGED_CPU_IDS - 1) :]
    _staged_cpu_input_ids.append(entry)


def _lookup_staged_cpu_input_ids(gpu_ids: torch.Tensor) -> torch.Tensor | None:
    """Return the validated flat CPU copy for ``gpu_ids`` when staged and unmutated, else ``None``."""
    if not _staged_cpu_input_ids or type(gpu_ids) is not torch.Tensor or gpu_ids.is_inference():
        return None
    try:
        cur_ver = int(gpu_ids._version)
    except RuntimeError:
        return None
    ptr = int(gpu_ids.data_ptr())
    shape = tuple(int(s) for s in gpu_ids.shape)
    stride = tuple(int(s) for s in gpu_ids.stride())
    for ref, s_ptr, s_shape, s_stride, s_ver, cpu_flat, s_cpu_ver in reversed(_staged_cpu_input_ids):
        if ref() is gpu_ids and s_ptr == ptr and s_shape == shape and s_stride == stride and s_ver == cur_ver:
            try:
                if int(cpu_flat._version) == s_cpu_ver:
                    return cpu_flat
            except RuntimeError:
                return None
            return None
    return None


lookup_staged_cpu_input_ids = _lookup_staged_cpu_input_ids


def host_embedding_offload_enabled() -> bool:
    return env_flag("HALO_HOST_EMBEDDING_OFFLOAD", True)


def _is_hf_make_inputs_require_grads_hook(hook: object) -> bool:
    """True strictly for the exact unspoofable HuggingFace ``make_inputs_require_grads`` forward hook."""
    code = getattr(hook, "__code__", None)
    ref = _HF_MAKE_INPUTS_REQUIRE_GRADS_CODE
    return code is not None and ref is not None and code is ref


def _has_hooks(module: nn.Module) -> bool:
    if (
        getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
    ):
        return True
    fwd_hooks = getattr(module, "_forward_hooks", None)
    if not fwd_hooks:
        return False
    return not all(_is_hf_make_inputs_require_grads_hook(h) for h in fwd_hooks.values())


def _weight_state_key(w: torch.Tensor) -> tuple[int, int | None, torch.dtype, tuple[int, ...]]:
    try:
        ver: int | None = int(w._version)
    except RuntimeError:
        ver = None
    return (int(w.data_ptr()), ver, w.dtype, tuple(int(s) for s in w.shape))


def _sync_hot_cache_if_needed(module: nn.Module, state: dict, *, force: bool = False) -> bool:
    """Refresh the GPU hot-token cache when ``module.weight`` changes via ``load_state_dict`` or in-place edits."""
    w = module.weight
    if (
        w.requires_grad
        or w.is_cuda
        or type(w) is not nn.Parameter
        or type(w.data) is not torch.Tensor
        or w.ndim != 2
        or w.shape[0] < _MIN_VOCAB_FOR_OFFLOAD
    ):
        return False
    cur_key = _weight_state_key(w)
    if not force and not state["dirty"] and cur_key == state["weight_key"]:
        return True
    hot_k = min(int(state["requested_hot_rows"]), int(w.shape[0]))
    hidden_dim = int(w.shape[1])
    dtype = w.dtype
    device: torch.device = state["device"]
    hot_gpu: torch.Tensor = state["hot_gpu"]
    if hot_gpu.shape == (hot_k, hidden_dim) and hot_gpu.dtype == dtype and hot_gpu.device == device:
        hot_gpu.copy_(w.data[:hot_k].detach(), non_blocking=False)
    else:
        state["hot_gpu"] = w.data[:hot_k].detach().to(device=device, non_blocking=False).clone()
        state["pin_buf"] = None
        state["pin_ring"] = []
    state["hot_k"] = hot_k
    state["hidden_dim"] = hidden_dim
    state["dtype"] = dtype
    state["weight_key"] = cur_key
    state["dirty"] = False
    return True


def restore_frozen_embedding(module: nn.Module) -> bool:
    """Restore an offloaded embedding table back to its original CUDA device."""
    state = getattr(module, _HOST_EMBED_STATE_ATTR, None)
    if state is None:
        return False
    device: torch.device = state["device"]
    hook_handle = state.get("load_pre_hook")
    if hook_handle is not None:
        hook_handle.remove()
    orig_fwd = getattr(module, _HOST_EMBED_ORIG_ATTR, None)
    if type(module.weight.data) is torch.Tensor and not module.weight.is_cuda:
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
        "requested_hot_rows": hot_rows,
        "pin_buf": None,
        "pin_ring": [],
        "hidden_dim": hidden_dim,
        "dtype": dtype,
        "post_norm": post_norm,
        "weight_key": _weight_state_key(weight),
        "dirty": False,
        "load_pre_hook": None,
    }

    def _on_load_state_dict_pre(mod: nn.Module, *_args) -> None:
        st = getattr(mod, _HOST_EMBED_STATE_ATTR, None)
        if st is not None:
            st["dirty"] = True

    state["load_pre_hook"] = module.register_load_state_dict_pre_hook(_on_load_state_dict_pre)
    setattr(module, _HOST_EMBED_STATE_ATTR, state)
    setattr(module, _HOST_EMBED_ORIG_ATTR, orig_forward)

    def _hybrid_forward(input_ids: torch.Tensor) -> torch.Tensor:
        if not _sync_hot_cache_if_needed(module, state):
            restore_frozen_embedding(module)
            return orig_forward(input_ids)
        if not input_ids.is_cuda:
            return orig_forward(input_ids)
        w = module.weight
        cur_hot_gpu: torch.Tensor = state["hot_gpu"]
        cur_hot_k: int = state["hot_k"]
        cur_hidden: int = state["hidden_dim"]
        cur_dtype: torch.dtype = state["dtype"]
        orig_shape = input_ids.shape
        flat_gpu = input_ids.reshape(-1)
        n_tok = int(flat_gpu.numel())
        out_2d = torch.empty((n_tok, cur_hidden), device=device, dtype=cur_dtype)
        torch.index_select(cur_hot_gpu, 0, flat_gpu.clamp(0, cur_hot_k - 1), out=out_2d)
        ids_cpu = _lookup_staged_cpu_input_ids(input_ids)
        if ids_cpu is None:
            # Fail-closed blocking D2H fallback for direct/uncached GPU input_ids.
            ids_cpu = flat_gpu.detach().to("cpu", non_blocking=False)
        cold_pos_cpu = (ids_cpu >= cur_hot_k).nonzero(as_tuple=False).squeeze(-1)
        n_cold = int(cold_pos_cpu.numel())
        if n_cold > 0:
            cold_tok_cpu = ids_cpu.index_select(0, cold_pos_cpu)
            uniq_tok_cpu, inv_cpu = torch.unique(cold_tok_cpu, sorted=False, return_inverse=True)
            n_uniq = int(uniq_tok_cpu.numel())
            pin_ring: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.cuda.Event]] = state.setdefault(
                "pin_ring", []
            )
            chosen = next((idx for idx, (_, _, _, ev) in enumerate(pin_ring) if ev.query()), None)
            if chosen is None:
                if len(pin_ring) < _PIN_RING_SLOTS:
                    alloc_u = max(n_uniq, 2048)
                    alloc_c = max(n_cold, 4096)
                    pin_ring.append(
                        (
                            torch.empty((alloc_u, cur_hidden), dtype=cur_dtype, pin_memory=True),
                            torch.empty((alloc_c,), dtype=torch.long, pin_memory=True),
                            torch.empty((alloc_c,), dtype=torch.long, pin_memory=True),
                            torch.cuda.Event(),
                        )
                    )
                    chosen = len(pin_ring) - 1
                else:
                    chosen = 0
                    pin_ring[0][3].synchronize()
            pin_emb, pin_pos, pin_inv, done_ev = pin_ring[chosen]
            if (
                pin_emb.shape[0] < n_uniq
                or pin_emb.shape[1] != cur_hidden
                or pin_emb.dtype != cur_dtype
                or pin_pos.shape[0] < n_cold
                or pin_inv.shape[0] < n_cold
            ):
                alloc_u = max(n_uniq, pin_emb.shape[0] * 2, 2048)
                alloc_c = max(n_cold, pin_pos.shape[0] * 2, 4096)
                pin_emb = torch.empty((alloc_u, cur_hidden), dtype=cur_dtype, pin_memory=True)
                pin_pos = torch.empty((alloc_c,), dtype=torch.long, pin_memory=True)
                pin_inv = torch.empty((alloc_c,), dtype=torch.long, pin_memory=True)
                pin_ring[chosen] = (pin_emb, pin_pos, pin_inv, done_ev)
            cold_uniq_slice = pin_emb[:n_uniq]
            cold_pos_slice = pin_pos[:n_cold]
            cold_inv_slice = pin_inv[:n_cold]
            torch.index_select(w.data, 0, uniq_tok_cpu, out=cold_uniq_slice)
            cold_pos_slice.copy_(cold_pos_cpu)
            cold_inv_slice.copy_(inv_cpu)
            cold_pos_gpu = cold_pos_slice.to(device, non_blocking=True)
            cold_inv_gpu = cold_inv_slice.to(device, non_blocking=True)
            cold_uniq_gpu = cold_uniq_slice.to(device, non_blocking=True)
            out_2d.index_copy_(0, cold_pos_gpu, cold_uniq_gpu.index_select(0, cold_inv_gpu))
            done_ev.record(torch.cuda.current_stream(device))
            if chosen != len(pin_ring) - 1:
                pin_ring.append(pin_ring.pop(chosen))
        out = out_2d.view(*orig_shape, cur_hidden)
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

"""Cross-family zero-GPU-restore CPU BF16 shadow lifecycle for frozen quantized base weights.

Backs up immutable device storages to CPU once, serves zero-copy CPU views from ``state_dict()``, and performs
two-pass peak-safe GPU restoration before ``load_state_dict()``, ``keep_vars=True``, or ``merge()``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable

import torch
from torch import nn

__all__ = [
    "SHADOW_ATTR",
    "has_bf16_shadow",
    "offload_module_bf16_shadow",
    "restore_all_bf16_shadows",
    "restore_module_bf16_shadow",
]

SHADOW_ATTR = "_halo_frozen_fp8_bf16_shadow"
_SHADOW_VIEWS_ATTR = "_halo_frozen_fp8_bf16_shadow_views"
_SHADOW_HOOK_ATTR = "_halo_frozen_fp8_shadow_state_dict_hook"
_SHADOW_RELEASE_ATTR = "_halo_frozen_fp8_shadow_release"
_SHADOW_POST_RESTORE_ATTR = "_halo_frozen_fp8_shadow_post_restore"
_MERGE_HOOK_ATTR = "_halo_frozen_fp8_merge_hook"


def has_bf16_shadow(module: nn.Module) -> bool:
    """Return True when ``module`` currently holds CPU-shadowed frozen base storages."""
    return getattr(module, SHADOW_ATTR, None) is not None


def restore_module_bf16_shadow(
    module: nn.Module,
    *,
    release_packs_fn: Callable[[nn.Module, tuple[torch.UntypedStorage, ...]], None] | None = None,
    post_restore_fn: Callable[[nn.Module], None] | None = None,
    run_post_restore: bool = True,
    flush_cuda_cache: bool = False,
) -> bool:
    """Restore any CPU-shadowed frozen storages on ``module`` back to their original device in place."""
    shadow = getattr(module, SHADOW_ATTR, None)
    if shadow is None:
        return False
    storages = tuple(st for st, *_ in shadow)
    rel = release_packs_fn if release_packs_fn is not None else getattr(module, _SHADOW_RELEASE_ATTR, None)
    if rel is not None:
        rel(module, storages)
        if flush_cuda_cache and torch.cuda.is_available() and any(dev.type == "cuda" for _, _, _, dev in shadow):
            torch.cuda.empty_cache()
    for st, nbytes, cpu_buf, dev in shadow:
        if st.nbytes() == 0:
            st.resize_(nbytes)
            torch.tensor([], dtype=torch.uint8, device=dev).set_(st, 0, (nbytes,)).copy_(cpu_buf)
    setattr(module, SHADOW_ATTR, None)
    setattr(module, _SHADOW_VIEWS_ATTR, None)
    if run_post_restore:
        post = post_restore_fn if post_restore_fn is not None else getattr(module, _SHADOW_POST_RESTORE_ATTR, None)
        if post is not None:
            post(module)
    return True


def restore_all_bf16_shadows(
    modules: Iterable[nn.Module],
    *,
    release_packs_fn: Callable[[nn.Module, tuple[torch.UntypedStorage, ...]], None] | None = None,
    release_global_fn: Callable[[], None] | None = None,
    post_restore_fn: Callable[[nn.Module], None] | None = None,
) -> bool:
    """Two-pass peak-safe restore: release all quantized packs across ``modules`` before regrowing BF16."""
    shadowed = [m for m in modules if getattr(m, SHADOW_ATTR, None) is not None]
    if not shadowed:
        return False
    if release_global_fn is not None:
        release_global_fn()
    for m in shadowed:
        shadow = getattr(m, SHADOW_ATTR, None)
        storages = tuple(st for st, *_ in shadow) if shadow is not None else ()
        rel = release_packs_fn if release_packs_fn is not None else getattr(m, _SHADOW_RELEASE_ATTR, None)
        if rel is not None:
            rel(m, storages)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for m in shadowed:
        restore_module_bf16_shadow(
            m,
            release_packs_fn=lambda _m, _s: None,
            post_restore_fn=post_restore_fn,
            run_post_restore=True,
            flush_cuda_cache=False,
        )
    return True


def _serve_shadow_state_dict_post_hook(
    module: nn.Module, destination: dict, prefix: str, _local_metadata: dict
) -> None:
    """Serve CPU shadow views on ``state_dict()`` with zero GPU restore; restore peak-safely only for ``keep_vars``."""
    shadow_views = getattr(module, _SHADOW_VIEWS_ATTR, None)
    if not shadow_views:
        return
    for rel_key, _ in shadow_views:
        val = destination.get(prefix + rel_key)
        if isinstance(val, nn.Parameter) and val.untyped_storage().nbytes() == 0:
            restore_module_bf16_shadow(module)
            return
    for rel_key, cpu_view in shadow_views:
        full_key = prefix + rel_key
        val = destination.get(full_key)
        if torch.is_tensor(val) and val.untyped_storage().nbytes() == 0:
            destination[full_key] = cpu_view


def _restore_shadow_load_state_dict_pre_hook(
    module: nn.Module, state_dict: dict, prefix: str, *_args, **_kwargs
) -> None:
    shadow_views = getattr(module, _SHADOW_VIEWS_ATTR, None)
    if not shadow_views:
        return
    if any((prefix + rel_key) in state_dict for rel_key, _ in shadow_views):
        restore_module_bf16_shadow(module)


def offload_module_bf16_shadow(
    module: nn.Module,
    weights: Iterable[torch.Tensor],
    *,
    release_packs_fn: Callable[[nn.Module, tuple[torch.UntypedStorage, ...]], None] | None = None,
    post_restore_fn: Callable[[nn.Module], None] | None = None,
    merge_targets: Iterable[nn.Module] = (),
) -> bool:
    """Back up immutable storages backing ``weights`` to CPU once and shrink their device storages to 0 bytes."""
    if getattr(module, SHADOW_ATTR, None) is not None:
        return False
    if release_packs_fn is not None:
        setattr(module, _SHADOW_RELEASE_ATTR, release_packs_fn)
    if post_restore_fn is not None:
        setattr(module, _SHADOW_POST_RESTORE_ATTR, post_restore_fn)
    if not getattr(module, _SHADOW_HOOK_ATTR, False):
        module.register_state_dict_post_hook(_serve_shadow_state_dict_post_hook)
        module.register_load_state_dict_pre_hook(_restore_shadow_load_state_dict_pre_hook)
        setattr(module, _SHADOW_HOOK_ATTR, True)
    for proj in merge_targets:
        if proj is None or not callable(getattr(proj, "merge", None)) or getattr(proj, _MERGE_HOOK_ATTR, False):
            continue
        orig_merge = proj.merge

        @functools.wraps(orig_merge)
        def _merge_with_restore(*args, _mod=module, _orig=orig_merge, **kwargs):
            restore_module_bf16_shadow(_mod)
            return _orig(*args, **kwargs)

        proj.merge = _merge_with_restore
        setattr(proj, _MERGE_HOOK_ATTR, True)

    ptr_to_cpu: dict[int, torch.Tensor] = {}
    entries = []
    for w in weights:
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
    for rel_key, param in module.named_parameters(remove_duplicate=False):
        cpu_buf = ptr_to_cpu.get(param.untyped_storage().data_ptr())
        if cpu_buf is not None:
            cpu_view = torch.tensor([], dtype=param.dtype, device="cpu").set_(
                cpu_buf.untyped_storage(), param.storage_offset(), param.shape, param.stride()
            )
            shadow_views.append((rel_key, cpu_view))
    for st, _, _, _ in entries:
        st.resize_(0)
    setattr(module, SHADOW_ATTR, entries)
    setattr(module, _SHADOW_VIEWS_ATTR, shadow_views)
    return True

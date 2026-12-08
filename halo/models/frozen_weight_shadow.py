"""Cross-family zero-GPU-restore frozen BF16 weight shadow lifecycle.

Backs up immutable frozen device storages once—zero-copy against verified read-only safetensors
checkpoint shards when unmodified, or to CPU RAM fail-closed—serves zero-GPU-restore CPU views
from ``state_dict()``, and performs two-pass peak-safe GPU restoration before ``load_state_dict()``,
``keep_vars=True``, or ``merge()``.
"""

from __future__ import annotations

import functools
import json
import os
import struct
from collections.abc import Callable, Iterable
from typing import Any

import torch
from safetensors import safe_open
from torch import nn

from halo.checkpoint.reading import resolve_checkpoint_weights

__all__ = [
    "ORIGIN_ATTR",
    "SHADOW_ATTR",
    "has_bf16_shadow",
    "offload_module_bf16_shadow",
    "preserve_checkpoint_origin",
    "register_checkpoint_origins",
    "restore_all_bf16_shadows",
    "restore_module_bf16_shadow",
]

SHADOW_ATTR = "_halo_frozen_fp8_bf16_shadow"
ORIGIN_ATTR = "_halo_ckpt_origin"
_SHADOW_VIEWS_ATTR = "_halo_frozen_fp8_bf16_shadow_views"
_SHADOW_HOOK_ATTR = "_halo_frozen_fp8_shadow_state_dict_hook"
_SHADOW_RELEASE_ATTR = "_halo_frozen_fp8_shadow_release"
_SHADOW_POST_RESTORE_ATTR = "_halo_frozen_fp8_shadow_post_restore"
_MERGE_HOOK_ATTR = "_halo_frozen_fp8_merge_hook"

_SAFETENSORS_DTYPE_MAP: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def _read_safetensors_header(path: str) -> dict[str, tuple[str, tuple[int, ...]]]:
    with open(path, "rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return {
        k: (meta["dtype"], tuple(int(d) for d in meta["shape"]))
        for k, meta in hdr.items()
        if k != "__metadata__" and isinstance(meta, dict)
    }


def register_checkpoint_origins(model: nn.Module, weights_dir: str | None) -> int:
    """Attach lightweight read-only safetensors origins to unmodified checkpoint-loaded parameters."""
    if not weights_dir or not os.path.isdir(weights_dir):
        return 0
    if getattr(model, "_weight_conversions", None):
        return 0
    cw = resolve_checkpoint_weights(weights_dir)
    if not cw.shard_files:
        return 0
    weight_map = cw.weight_map
    if not weight_map:
        return 0
    header_cache: dict[str, dict[str, tuple[str, tuple[int, ...]]]] = {}
    registered = 0
    for name, param in model.named_parameters(remove_duplicate=False):
        if type(param) is not nn.Parameter or type(param.data) is not torch.Tensor or not param.is_contiguous():
            continue
        shard_name = weight_map.get(name)
        if shard_name is None:
            continue
        shard_path = cw.path(shard_name)
        if not os.path.isfile(shard_path):
            continue
        hdr = header_cache.get(shard_path)
        if hdr is None:
            try:
                hdr = _read_safetensors_header(shard_path)
            except (OSError, ValueError, KeyError, struct.error):
                hdr = {}
            header_cache[shard_path] = hdr
        meta = hdr.get(name)
        if meta is None:
            continue
        dtype_str, hdr_shape = meta
        if _SAFETENSORS_DTYPE_MAP.get(dtype_str) != param.dtype or hdr_shape != tuple(param.shape):
            continue
        setattr(param, ORIGIN_ATTR, (shard_path, name, param.dtype, hdr_shape, int(param._version)))
        registered += 1
    return registered


def preserve_checkpoint_origin(param: nn.Parameter, prev_origin: Any, prev_version: int) -> None:
    """Refresh ``ORIGIN_ATTR`` after a lossless contiguous rebind (e.g. ``_pack_frozen_group``)."""
    if not isinstance(prev_origin, tuple) or len(prev_origin) != 5:
        return
    shard_path, ckpt_key, orig_dtype, orig_shape, orig_ver = prev_origin
    if (
        orig_ver == prev_version
        and param.is_contiguous()
        and param.dtype == orig_dtype
        and tuple(param.shape) == orig_shape
    ):
        setattr(param, ORIGIN_ATTR, (shard_path, ckpt_key, orig_dtype, orig_shape, int(param._version)))
    elif hasattr(param, ORIGIN_ATTR):
        delattr(param, ORIGIN_ATTR)


def _valid_disk_origin(param: nn.Parameter) -> tuple[str, str, torch.dtype, tuple[int, ...]] | None:
    if (
        param.requires_grad
        or type(param) is not nn.Parameter
        or type(param.data) is not torch.Tensor
        or not param.is_contiguous()
    ):
        return None
    origin = getattr(param, ORIGIN_ATTR, None)
    if not isinstance(origin, tuple) or len(origin) != 5:
        return None
    shard_path, ckpt_key, orig_dtype, orig_shape, orig_ver = origin
    if (
        int(param._version) != orig_ver
        or param.dtype != orig_dtype
        or tuple(param.shape) != orig_shape
        or not os.path.isfile(shard_path)
    ):
        return None
    return shard_path, ckpt_key, orig_dtype, orig_shape


def _resolve_disk_slices(
    module: nn.Module, ptr: int, nbytes: int
) -> list[tuple[int, int, str, str, torch.dtype, tuple[int, ...]]] | None:
    """Return exact contiguous [0..nbytes) safetensors slices covering ``ptr``, else None (fail-closed)."""
    if nbytes <= 0:
        return None
    spans: dict[tuple[int, int], tuple[int, int, str, str, torch.dtype, tuple[int, ...]]] = {}
    for _, param in module.named_parameters(remove_duplicate=False):
        if param.untyped_storage().data_ptr() != ptr:
            continue
        valid = _valid_disk_origin(param)
        if valid is None:
            return None
        shard_path, ckpt_key, orig_dtype, orig_shape = valid
        elem = param.element_size()
        start = int(param.storage_offset()) * elem
        end = start + int(param.numel()) * elem
        span_key = (start, end)
        rec = (start, end, shard_path, ckpt_key, orig_dtype, orig_shape)
        prev = spans.get(span_key)
        if prev is not None and prev != rec:
            return None
        spans[span_key] = rec
    if not spans:
        return None
    ordered = sorted(spans.values(), key=lambda x: x[0])
    cursor = 0
    for start, end, *_ in ordered:
        if start != cursor or end <= start:
            return None
        cursor = end
    return ordered if cursor == nbytes else None


def has_bf16_shadow(module: nn.Module) -> bool:
    """Return True when ``module`` currently holds shadowed frozen base storages."""
    return getattr(module, SHADOW_ATTR, None) is not None


def _restore_storage_from_disk(
    dst_u8: torch.Tensor,
    disk_slices: list[tuple[int, int, str, str, torch.dtype, tuple[int, ...]]],
) -> None:
    by_shard: dict[str, list[tuple[int, int, str, torch.dtype, tuple[int, ...]]]] = {}
    for start, end, shard_path, ckpt_key, dtype, shape in disk_slices:
        by_shard.setdefault(shard_path, []).append((start, end, ckpt_key, dtype, shape))
    for shard_path, items in by_shard.items():
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for start, end, ckpt_key, dtype, shape in items:
                src = f.get_tensor(ckpt_key).contiguous()
                if src.dtype != dtype or tuple(src.shape) != shape:
                    raise RuntimeError(
                        f"Checkpoint tensor {ckpt_key!r} mismatch during shadow restore: "
                        f"got {(src.dtype, tuple(src.shape))}, expected {(dtype, shape)}"
                    )
                dst_u8[start:end].copy_(src.view(torch.uint8).reshape(-1))


def restore_module_bf16_shadow(
    module: nn.Module,
    *,
    release_packs_fn: Callable[[nn.Module, tuple[torch.UntypedStorage, ...]], None] | None = None,
    post_restore_fn: Callable[[nn.Module], None] | None = None,
    run_post_restore: bool = True,
    flush_cuda_cache: bool = False,
) -> bool:
    """Restore any shadowed frozen storages on ``module`` back to their original device in place."""
    shadow = getattr(module, SHADOW_ATTR, None)
    if shadow is None:
        return False
    storages = tuple(entry[0] for entry in shadow)
    rel = release_packs_fn if release_packs_fn is not None else getattr(module, _SHADOW_RELEASE_ATTR, None)
    if rel is not None:
        rel(module, storages)
        if flush_cuda_cache and torch.cuda.is_available() and any(entry[3].type == "cuda" for entry in shadow):
            torch.cuda.empty_cache()
    for st, nbytes, cpu_buf, dev, disk_slices in shadow:
        if st.nbytes() == 0:
            st.resize_(nbytes)
            dst_u8 = torch.tensor([], dtype=torch.uint8, device=dev).set_(st, 0, (nbytes,))
            if cpu_buf is not None:
                dst_u8.copy_(cpu_buf)
            else:
                assert disk_slices is not None
                _restore_storage_from_disk(dst_u8, disk_slices)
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
        storages = tuple(entry[0] for entry in shadow) if shadow is not None else ()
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
    """Serve CPU views on ``state_dict()`` with zero GPU restore; restore peak-safely only for ``keep_vars``."""
    shadow_views = getattr(module, _SHADOW_VIEWS_ATTR, None)
    if not shadow_views:
        return
    for rel_key, _, _ in shadow_views:
        val = destination.get(prefix + rel_key)
        if isinstance(val, nn.Parameter) and val.untyped_storage().nbytes() == 0:
            restore_module_bf16_shadow(module)
            return
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for rel_key, cpu_view, disk_origin in shadow_views:
        full_key = prefix + rel_key
        val = destination.get(full_key)
        if not (torch.is_tensor(val) and val.untyped_storage().nbytes() == 0):
            continue
        if cpu_view is not None:
            destination[full_key] = cpu_view
        elif disk_origin is not None:
            shard_path, ckpt_key, _, _ = disk_origin
            by_shard.setdefault(shard_path, []).append((full_key, ckpt_key))
    for shard_path, items in by_shard.items():
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for full_key, ckpt_key in items:
                destination[full_key] = f.get_tensor(ckpt_key)


def _restore_shadow_load_state_dict_pre_hook(
    module: nn.Module, state_dict: dict, prefix: str, *_args, **_kwargs
) -> None:
    shadow_views = getattr(module, _SHADOW_VIEWS_ATTR, None)
    if not shadow_views:
        return
    if any((prefix + rel_key) in state_dict for rel_key, _, _ in shadow_views):
        restore_module_bf16_shadow(module)


def offload_module_bf16_shadow(
    module: nn.Module,
    weights: Iterable[torch.Tensor],
    *,
    release_packs_fn: Callable[[nn.Module, tuple[torch.UntypedStorage, ...]], None] | None = None,
    post_restore_fn: Callable[[nn.Module], None] | None = None,
    merge_targets: Iterable[nn.Module] = (),
) -> bool:
    """Shadow immutable storages backing ``weights`` (zero-copy via verified checkpoint shards, else CPU RAM)
    and shrink their device storages to 0 bytes."""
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

    ptr_to_backing: dict[int, tuple[torch.Tensor | None, bool]] = {}
    entries = []
    for w in weights:
        st = w.untyped_storage()
        ptr = st.data_ptr()
        nbytes = st.nbytes()
        if ptr == 0 or nbytes == 0 or ptr in ptr_to_backing:
            continue
        disk_slices = _resolve_disk_slices(module, ptr, nbytes)
        if disk_slices is not None:
            ptr_to_backing[ptr] = (None, True)
            entries.append((st, nbytes, None, w.device, disk_slices))
        else:
            cpu_buf = torch.empty(nbytes, dtype=torch.uint8)
            cpu_buf.copy_(torch.tensor([], dtype=torch.uint8, device=w.device).set_(st, 0, (nbytes,)))
            ptr_to_backing[ptr] = (cpu_buf, False)
            entries.append((st, nbytes, cpu_buf, w.device, None))
    if not entries:
        return False

    shadow_views: list[tuple[str, torch.Tensor | None, tuple[str, str, torch.dtype, tuple[int, ...]] | None]] = []
    for rel_key, param in module.named_parameters(remove_duplicate=False):
        backing = ptr_to_backing.get(param.untyped_storage().data_ptr())
        if backing is None:
            continue
        cpu_buf, is_disk = backing
        if is_disk:
            shadow_views.append((rel_key, None, _valid_disk_origin(param)))
        else:
            assert cpu_buf is not None
            cpu_view = torch.tensor([], dtype=param.dtype, device="cpu").set_(
                cpu_buf.untyped_storage(), param.storage_offset(), param.shape, param.stride()
            )
            shadow_views.append((rel_key, cpu_view, None))
    for st, *_ in entries:
        st.resize_(0)
    setattr(module, SHADOW_ATTR, entries)
    setattr(module, _SHADOW_VIEWS_ATTR, shadow_views)
    return True

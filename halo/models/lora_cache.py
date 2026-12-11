"""Step-cached LoRA adapter layout, horizontal frozen-base weight packing, and fused Triton border synchronization
for single-GPU 7-projection transformer decoder layers."""

from __future__ import annotations

from dataclasses import dataclass
from operator import attrgetter, is_

import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.optim.optimizer import register_optimizer_step_post_hook

from halo.env import env_flag
from halo.kernels.lora_epilogues import (
    launch_pack_flat_slots,
    launch_pack_transpose_2d,
    launch_pack_w_aug_2d,
)
from halo.models.frozen_weight_shadow import ORIGIN_ATTR, preserve_checkpoint_origin

_LORA_CACHE_ATTR = "_halo_lora_compute_cache"
_GET_TENSOR_VER = attrgetter("_version")
_GET_DATA_PTR = torch.Tensor.data_ptr
_lora_pack_plan_cache: dict[tuple, tuple] = {}
_lora_pack_fast_cache: dict[tuple[int, int, int], tuple] = {}
_lora_sync_fast_cache: dict[tuple[int, int, int], tuple] = {}
_lora_optim_epoch = 0
_lora_optim_hook_registered = False


def _bump_lora_optim_epoch(*_args, **_kwargs) -> None:
    global _lora_optim_epoch
    _lora_optim_epoch += 1


def _ensure_lora_optim_hook() -> None:
    global _lora_optim_hook_registered
    if _lora_optim_hook_registered:
        return
    register_optimizer_step_post_hook(_bump_lora_optim_epoch)
    _lora_optim_hook_registered = True


def lora_optim_epoch() -> int:
    """Return global optimizer-step epoch (catching fused optimizers that skip ``Tensor._version`` bumps)."""
    _ensure_lora_optim_hook()
    return _lora_optim_epoch


def _clone_shared_packed_state_dict(_module: nn.Module, destination: dict, prefix: str, _local_metadata: dict) -> dict:
    """Clone shared/strided packed frozen-base views on ``state_dict()`` so ``safetensors`` saves succeed."""
    seen: set[int] = set()
    for key, val in list(destination.items()):
        if not key.startswith(prefix) or not torch.is_tensor(val) or type(val.data) is not torch.Tensor:
            continue
        st = val.untyped_storage()
        ptr = st.data_ptr()
        if ptr == 0 or st.nbytes() == 0:
            continue
        if ptr in seen or not val.is_contiguous():
            destination[key] = val.contiguous().clone()
        else:
            seen.add(ptr)
    return destination


@dataclass(frozen=True)
class _LoraSlot:
    a: nn.Parameter
    b: nn.Parameter
    scaling: float
    dropout_p: float = 0.0


def _lora_slot_key(slot: _LoraSlot) -> tuple:
    params = tuple((id(p), p.data_ptr(), p.device, p.dtype, p.shape, p.stride()) for p in (slot.a, slot.b))
    return params, slot.scaling, slot.dropout_p


@dataclass(frozen=True)
class _LoraCacheKey:
    dtype: torch.dtype
    gu_aug_ptr: int
    o_aug_ptr: int
    need_b_gu_scaled_view: bool
    slot_keys: tuple


@dataclass(frozen=True)
class _LoraComputeCache:
    key: _LoraCacheKey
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
    aug_ver_box: list[int] | None = None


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
    if (
        type(base.weight) is not nn.Parameter
        or type(base.weight.data) is not torch.Tensor
        or base.weight.requires_grad
    ):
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
    if (
        type(lora_a.weight) is not nn.Parameter
        or type(lora_b.weight) is not nn.Parameter
        or type(lora_a.weight.data) is not torch.Tensor
        or type(lora_b.weight.data) is not torch.Tensor
    ):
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
    prev_origins = [(getattr(lin.weight, ORIGIN_ATTR, None), int(lin.weight._version)) for lin in linears]
    packed = torch.cat([w.detach() for w in weights], dim=0).contiguous()
    row = 0
    for lin, (prev_origin, prev_ver) in zip(linears, prev_origins, strict=True):
        rows = lin.weight.shape[0]
        lin.weight.data = packed[row : row + rows]
        preserve_checkpoint_origin(lin.weight, prev_origin, prev_ver)
        row += rows
    return packed, None


def _resolve_lora_cache(
    layer: nn.Module,
    slots: tuple[_LoraSlot, _LoraSlot, _LoraSlot, _LoraSlot, _LoraSlot, _LoraSlot, _LoraSlot],
    dtype: torch.dtype,
    *,
    w_gu_aug: torch.Tensor | None = None,
    w_o_aug: torch.Tensor | None = None,
    inter_dim: int = 0,
    q_dim: int = 0,
    need_b_gu_scaled_view: bool = True,
) -> _LoraComputeCache:
    """Return zero-copy views for same-dtype LoRA params (0 extra VRAM/copies on bf16 AdamWBF16), pre-allocated cast
    buffers only for mismatched-dtype master weights, and step-cached horizontal ``A``, ``K/V``, and ``W_aug`` slabs."""
    lq, lk, lv, lo, lg, lu, ld = slots
    aug_ptr = w_gu_aug.data_ptr() if w_gu_aug is not None else 0
    o_aug_ptr = w_o_aug.data_ptr() if w_o_aug is not None else 0
    key = _LoraCacheKey(dtype, aug_ptr, o_aug_ptr, need_b_gu_scaled_view, tuple(map(_lora_slot_key, slots)))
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
    elif need_b_gu_scaled_view and device.type == "cuda" and r_g == r_u and b_g.shape == b_u.shape:
        b_gu_scaled_view = torch.empty((2, inter_dim, r_g), device=device, dtype=dtype)
        cat_dsts_l.extend((b_gu_scaled_view[0], b_gu_scaled_view[1]))
        cat_srcs_l.extend((b_g, b_u))
        cat_params_l.extend((lg.b, lu.b))
        if lg.scaling != 1.0:
            aug_scale_dsts.append(b_gu_scaled_view[0])
            aug_scale_vals.append(lg.scaling)
        if lu.scaling != 1.0:
            aug_scale_dsts.append(b_gu_scaled_view[1])
            aug_scale_vals.append(lu.scaling)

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
        aug_ver_box=[
            int(w_o_aug._version) if w_o_aug is not None else 0,
            0,
            int(w_gu_aug._version) if w_gu_aug is not None else 0,
            0,
        ],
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
    fast_id = (id(c0), id(caches[-1]), len(caches))
    fast_entry = _lora_pack_fast_cache.get(fast_id)
    plan = None
    graph_box = None
    if fast_entry is not None:
        exp_caches, ptr_tensors, saved_ptrs, cached_plan, cached_gbox = fast_entry
        if (
            len(caches) == len(exp_caches)
            and all(map(is_, caches, exp_caches))
            and tuple(map(_GET_DATA_PTR, ptr_tensors)) == saved_ptrs
        ):
            plan = cached_plan
            graph_box = cached_gbox
    if plan is None:
        plan_key = tuple(
            (
                c.key,
                c.a_qkv_cat.data_ptr(),
                c.a_gu_cat.data_ptr(),
                c.b_kv_pair.data_ptr() if c.b_kv_pair is not None else 0,
                c.b_kv_t_pair.data_ptr() if c.b_kv_t_pair is not None else 0,
                c.b_gu_scaled_view.data_ptr() if c.b_gu_scaled_view is not None else 0,
            )
            for c in caches
        )
        cached_pair = _lora_pack_plan_cache.get(plan_key)
        if cached_pair is not None:
            plan, graph_box = cached_pair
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
            elif c.b_gu_scaled_view is not None:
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
                    gu_stride = r_dim
                elif inter != gu_rows or gu_stride != r_dim:
                    return False
                gu_src_p.extend((c.b_g.data_ptr(), c.b_u.data_ptr()))
                gu_dst_p.extend((c.b_gu_scaled_view[0].data_ptr(), c.b_gu_scaled_view[1].data_ptr()))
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
        gu_v16 = all(p % 16 == 0 for p in gu_src_p) and all(p % 16 == 0 for p in gu_dst_p)
        o_v16 = all(p % 16 == 0 for p in o_src_p) and all(p % 16 == 0 for p in o_dst_p)
        kv_t_v16 = all(p % 16 == 0 for p in kv_src_p) and all(p % 16 == 0 for p in kv_t_dst_p)
        plan = (
            torch.tensor(a_src_p, device=dev, dtype=torch.int64),
            torch.tensor(a_dst_p, device=dev, dtype=torch.int64),
            torch.tensor(gu_src_p, device=dev, dtype=torch.int64) if gu_src_p else None,
            torch.tensor(gu_dst_p, device=dev, dtype=torch.int64) if gu_dst_p else None,
            torch.tensor(gu_sc, device=dev, dtype=torch.float32) if gu_sc else None,
            gu_rows,
            gu_stride,
            gu_v16,
            torch.tensor(o_src_p, device=dev, dtype=torch.int64) if o_src_p else None,
            torch.tensor(o_dst_p, device=dev, dtype=torch.int64) if o_dst_p else None,
            torch.tensor(o_sc, device=dev, dtype=torch.float32) if o_sc else None,
            o_rows,
            o_stride,
            o_v16,
            torch.tensor(kv_src_p, device=dev, dtype=torch.int64) if kv_src_p else None,
            torch.tensor(kv_dst_p, device=dev, dtype=torch.int64) if kv_dst_p else None,
            torch.tensor(kv_t_dst_p, device=dev, dtype=torch.int64) if kv_t_dst_p else None,
            kv_rows,
            kv_t_v16,
        )
        graph_box = [None, 0]
        if len(_lora_pack_plan_cache) >= 8:
            _lora_pack_plan_cache.clear()
            _lora_pack_fast_cache.clear()
        _lora_pack_plan_cache[plan_key] = (plan, graph_box)
    if fast_entry is None or fast_entry[3] is not plan:
        ptr_tensors_l: list[torch.Tensor] = []
        for c in caches:
            ptr_tensors_l.extend((c.a_q, c.a_k, c.a_v, c.a_g, c.a_u, c.a_qkv_cat, c.a_gu_cat))
            if c.w_gu_aug is not None:
                ptr_tensors_l.extend((c.b_g, c.b_u, c.w_gu_aug))
            elif c.b_gu_scaled_view is not None:
                ptr_tensors_l.extend((c.b_g, c.b_u, c.b_gu_scaled_view))
            if c.w_o_aug is not None:
                ptr_tensors_l.extend((c.b_o, c.w_o_aug))
            if c.b_kv_pair is not None and c.b_kv_t_pair is not None:
                ptr_tensors_l.extend((c.b_k, c.b_v, c.b_kv_pair, c.b_kv_t_pair))
        ptr_t = tuple(ptr_tensors_l)
        if len(_lora_pack_fast_cache) >= 8:
            _lora_pack_fast_cache.clear()
        _lora_pack_fast_cache[fast_id] = (tuple(caches), ptr_t, tuple(map(_GET_DATA_PTR, ptr_t)), plan, graph_box)

    (
        a_sp,
        a_dp,
        gu_sp,
        gu_dp,
        gu_sct,
        gu_r,
        gu_st,
        gu_v16,
        o_sp,
        o_dp,
        o_sct,
        o_r,
        o_st,
        o_v16,
        kv_sp,
        kv_dp,
        kv_tdp,
        kv_r,
        kv_t_v16,
    ) = plan

    def _run_eager() -> None:
        launch_pack_flat_slots(a_sp, a_dp, a_numel, dt)
        if gu_sp is not None:
            launch_pack_w_aug_2d(gu_sp, gu_dp, gu_sct, gu_r, r_dim, gu_st, dt, vec16=gu_v16)
        if o_sp is not None:
            launch_pack_w_aug_2d(o_sp, o_dp, o_sct, o_r, r_dim, o_st, dt, vec16=o_v16)
        if kv_sp is not None:
            launch_pack_flat_slots(kv_sp, kv_dp, kv_r * r_dim, dt)
            launch_pack_transpose_2d(kv_sp, kv_tdp, kv_r, r_dim, dt, vec16=kv_t_v16)

    assert graph_box is not None
    cap_g = graph_box[0]
    if cap_g is not None and not torch.cuda.is_current_stream_capturing():
        cap_g.replay()
        return True
    if (
        cap_g is None
        and graph_box[1] == 1
        and env_flag("HALO_LORA_PACK_GRAPH", True)
        and not torch.cuda.is_current_stream_capturing()
        and torch.cuda.current_stream(dev) == torch.cuda.default_stream(dev)
    ):
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, capture_error_mode="thread_local"):
                _run_eager()
            g.replay()
            graph_box[0] = g
            graph_box[1] = 2
            return True
        except Exception:
            graph_box[1] = -1
    _run_eager()
    if graph_box[1] == 0:
        graph_box[1] = 1
    return True


def _sync_lora_caches(caches, *, force_cat: bool = False) -> None:
    """Refresh cast compute buffers, horizontal ``A`` slabs, ``K/V`` pairs, and ``W_aug`` once per optimizer step."""
    cache_list = caches if isinstance(caches, (list, tuple)) else list(caches)
    if not cache_list:
        return
    _ensure_lora_optim_hook()
    if not force_cat:
        skey = (id(cache_list[0]), id(cache_list[-1]), len(cache_list))
        sentry = _lora_sync_fast_cache.get(skey)
        if sentry is not None:
            exp_caches, flat_cat_params, ver_slices, last_ver_box = sentry
            if len(cache_list) == len(exp_caches) and all(map(is_, cache_list, exp_caches)):
                v_all = tuple(map(_GET_TENSOR_VER, flat_cat_params))
                cur_ver = (_lora_optim_epoch, v_all)
                if cur_ver == last_ver_box[0]:
                    return
                if last_ver_box[1]:
                    with torch.no_grad():
                        packed = _try_fused_pack_lora_caches(exp_caches)
                    if packed:
                        last_ver_box[0] = cur_ver
                        for c, i0, i1 in ver_slices:
                            c.cat_ver_box[0] = (_lora_optim_epoch, v_all[i0:i1])
                        return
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

    updated: list[tuple[_LoraComputeCache, tuple]] = []
    for c in cache_list:
        ver = (_lora_optim_epoch, tuple(p._version for p in c.cat_params))
        if force_cat or c.cat_ver_box[0] != ver:
            updated.append((c, ver))
    if not updated:
        return
    updated_caches = [c for c, _ in updated]
    fused_ok = False
    with torch.no_grad():
        fused_ok = _try_fused_pack_lora_caches(updated_caches)
        if not fused_ok:
            for c in updated_caches:
                if c.aug_ver_box is not None:
                    if c.w_o_aug is not None and int(c.w_o_aug._version) != c.aug_ver_box[0]:
                        c.aug_ver_box[1] += 1
                    if c.w_gu_aug is not None and int(c.w_gu_aug._version) != c.aug_ver_box[2]:
                        c.aug_ver_box[3] += 1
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
            for c in updated_caches:
                if c.aug_ver_box is not None:
                    if c.w_o_aug is not None:
                        c.aug_ver_box[0] = int(c.w_o_aug._version)
                    if c.w_gu_aug is not None:
                        c.aug_ver_box[2] = int(c.w_gu_aug._version)
    for c, ver in updated:
        c.cat_ver_box[0] = ver
    if not dsts and len(updated) == len(cache_list):
        exp_t = tuple(cache_list)
        flat_p_l: list[torch.Tensor] = []
        ver_slices_l: list[tuple[_LoraComputeCache, int, int]] = []
        pos = 0
        for c in exp_t:
            n_p = len(c.cat_params)
            flat_p_l.extend(c.cat_params)
            ver_slices_l.append((c, pos, pos + n_p))
            pos += n_p
        if fused_ok:
            for c in exp_t:
                if c.w_o_aug is not None:
                    flat_p_l.append(c.w_o_aug)
                if c.w_gu_aug is not None:
                    flat_p_l.append(c.w_gu_aug)
        flat_p = tuple(flat_p_l)
        skey = (id(exp_t[0]), id(exp_t[-1]), len(exp_t))
        if len(_lora_sync_fast_cache) >= 8:
            _lora_sync_fast_cache.clear()
        _lora_sync_fast_cache[skey] = (
            exp_t,
            flat_p,
            tuple(ver_slices_l),
            [(_lora_optim_epoch, tuple(map(_GET_TENSOR_VER, flat_p))), fused_ok],
        )

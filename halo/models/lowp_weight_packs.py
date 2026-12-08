"""Cross-family low-precision frozen weight packing and batched LoRA-B border synchronization.

Owns :class:`LayerLowpPack`, W_aug tail validators, sticky pack inspectors, batched border
sync (:func:`sync_w_aug_packs`), and versioned per-layer pack attachment."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from operator import attrgetter, is_
from typing import Any

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.kernels.lowp.frozen_fp8 import (
    FrozenFP8Weight,
    batched_pack_mxfp8_lora_b,
    drop_cached_bwd_fp8,
    frozen_fp8_backend,
    frozen_fp8_backend_pref,
    frozen_fp8_deepgemm_available,
    frozen_fp8_reconstruct_bwd_mode,
    frozen_weight_version_key,
    pack_frozen_weight_fp8,
    prealloc_bwd_fp8_scratch,
)
from halo.kernels.lowp.fused_linear_ce_lowp import fused_ce_lowp_mode
from halo.kernels.lowp.nvfp4_adjoint import (
    NVFP4_W_AUG_GAUGE,
    PackedNvfp4Weight,
    batched_pack_nvfp4_bwd_lora_b,
    batched_pack_nvfp4_lora_b,
    discard_nvfp4_weights,
    nvfp4_fwd_calib_sq_mode,
    nvfp4_fwd_uses,
    pack_nvfp4_adjoint_weight,
    pack_nvfp4_fwd_weight,
)
from halo.kernels.lowp.precision_plan import (
    ResolvedPrecisionPlan,
    resolve_precision_plan,
    should_use_1k_deepgemm_sub,
)
from halo.models.frozen_weight_shadow import has_bf16_shadow
from halo.models.lora_cache import lora_optim_epoch
from halo.models.static_graph import _tensor_version_safe, static_decoder_graph_enabled
from halo.runtime.ranks import get_global_world_size

__all__ = [
    "BOUND_ATTR",
    "PACK_ATTR",
    "LayerLowpPack",
    "attach_frozen_lowp_packs",
    "existing_bf16_fwd_roles",
    "existing_fp8_pack_mode",
    "existing_mxfp8_pack_mode",
    "existing_nvfp4_fwd_mode",
    "existing_nvfp4_w_bwd_aug",
    "mxfp8_aug_tail",
    "mxfp8_w_aug_slot_tail",
    "next_pack_gen",
    "nvfp4_aug_tail",
    "nvfp4_bwd_aug_slot_tail",
    "nvfp4_w_aug_slot_tail",
    "sync_w_aug_packs",
    "use_1k_deepgemm_sub_backend",
    "w_aug_fast_cache",
    "w_aug_plan_cache",
    "w_aug_sync_stamp",
]

PACK_ATTR = "_halo_frozen_fp8_pack"
BOUND_ATTR = "_halo_frozen_fp8_bound"
_CALIB_GU_AMAX_ATTR = "_halo_calib_gu_amax"
_CALIB_QKVG_AMAX_ATTR = "_halo_calib_qkvg_amax"
_GET_DATA_PTR = torch.Tensor.data_ptr
_GET_TENSOR_VER = attrgetter("_version")
_GET_SCALING = attrgetter("scaling")

_pack_seq = 0


def next_pack_gen() -> int:
    global _pack_seq
    _pack_seq += 1
    return _pack_seq


@dataclass(frozen=True)
class LayerLowpPack:
    """Versioned per-layer frozen low-precision weights across all four standard decoder projections."""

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
    nvfp4_fwd_qkvg: PackedNvfp4Weight | None = None
    nvfp4_fwd_gu: PackedNvfp4Weight | None = None
    nvfp4_fwd_down: PackedNvfp4Weight | None = None
    reconstruct_bwd: bool = False
    mxfp8_w_aug: bool = False
    nvfp4_w_aug: bool = False
    nvfp4_w_bwd_aug: bool = False
    bf16_fwd_roles: frozenset[str] = frozenset()
    pack_gen: int = field(default_factory=next_pack_gen)
    # A graph key can outlive this pack; keep a unique token without pinning its weights.
    graph_token: object = field(default_factory=object, init=False, compare=False, repr=False)
    calib_gu_box: list | None = field(default=None, compare=False, hash=False, repr=False)
    calib_qkvg_box: list | None = field(default=None, compare=False, hash=False, repr=False)


w_aug_plan_cache: dict[tuple, tuple[list, list, list]] = {}
w_aug_sync_stamp: dict[tuple, tuple] = {}
w_aug_fast_cache: dict[tuple[int, int, int], tuple] = {}


def mxfp8_aug_tail(fp8: LayerLowpPack | None, slot: str, rows: int) -> int:
    if fp8 is None or fp8.mode != "all" or not fp8.mxfp8_w_aug or rows < fp8.min_m:
        return 0
    w_fp8 = getattr(fp8, slot, None)
    if w_fp8 is None or w_fp8.backend != "mxfp8" or w_fp8.data_nt is None or w_fp8.k_aug_tail <= 0:
        return 0
    return w_fp8.k_aug_tail


def nvfp4_aug_tail(fp8: LayerLowpPack | None, slot: str, rows: int) -> int:
    if fp8 is None or fp8.mode != "all" or not fp8.nvfp4_w_aug or rows < fp8.min_m:
        return 0
    if slot == "qkvg":
        entry = fp8.nvfp4_fwd_qkvg
    elif slot == "gu":
        entry = fp8.nvfp4_fwd_gu
    elif slot == "down":
        entry = fp8.nvfp4_fwd_down
    else:
        entry = None
    if entry is None or entry.k_aug_tail <= 0:
        return 0
    return entry.k_aug_tail


def _validate_b_mats_rank(
    w: torch.Tensor,
    b_mats: tuple[torch.Tensor, ...],
    *,
    align: int,
    max_pad: int = 256,
    require_rows_multiple: int = 0,
) -> int:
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
        if require_rows_multiple > 0 and (b.shape[0] <= 0 or (b.shape[0] % require_rows_multiple != 0)):
            return 0
        r_total += int(b.shape[1])
    if r_total <= 0:
        return 0
    r_pad = ((r_total + align - 1) // align) * align
    return r_pad if r_pad <= max_pad else 0


def nvfp4_w_aug_slot_tail(w: torch.Tensor, b_mats: tuple[torch.Tensor, ...], *, enabled: bool) -> int:
    """Return 64-aligned NVFP4 W_aug tail width (``64``..``256``) for ``w`` + ``b_mats``, else ``0``."""
    if not enabled or not w.is_cuda or w.dtype != torch.bfloat16:
        return 0
    n, k = w.shape
    if n < 16 or k < 64 or (n % 16 != 0) or (k % 64 != 0):
        return 0
    return _validate_b_mats_rank(w, b_mats, align=64)


def nvfp4_bwd_aug_slot_tail(
    w_kn: torch.Tensor,
    b_mats: tuple[torch.Tensor, ...],
    *,
    enabled: bool,
    scalings: tuple[float, ...] | None = None,
) -> int:
    """Return 128-aligned NVFP4 backward W_bwd_aug N-tail (``128`` or ``256``) for ``w_kn`` + ``b_mats``, else ``0``."""
    if not enabled or not w_kn.is_cuda or w_kn.dtype != torch.bfloat16:
        return 0
    if scalings is not None and any(not (0.25 <= abs(float(s)) <= 4.0) for s in scalings):
        return 0
    k_dim, n_base = w_kn.shape
    if k_dim < 64 or n_base < 128 or (k_dim % 64 != 0) or (n_base % 128 != 0):
        return 0
    return _validate_b_mats_rank(w_kn, b_mats, align=128, require_rows_multiple=64)


def mxfp8_w_aug_slot_tail(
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
    return _validate_b_mats_rank(w, b_mats, align=128)


def existing_fp8_pack_mode(layers: Sequence[nn.Module]) -> str | None:
    """Return cached FP8 pack mode on layer 0 regardless of backend (Rule 3(b) R19 sticky guard)."""
    for lyr in layers[:1]:
        cached = getattr(lyr, PACK_ATTR, None)
        if cached is not None and cached[1].mode != "off":
            return cached[1].mode
    return None


def existing_mxfp8_pack_mode(layers: Sequence[nn.Module]) -> str | None:
    """Return cached pack mode when layers already hold full-MXFP8 packs (Rule 3(b) R19 sticky guard)."""
    for lyr in layers[:1]:
        cached = getattr(lyr, PACK_ATTR, None)
        if (
            cached is not None
            and cached[1].backend == "mxfp8"
            and cached[1].sub_backends == ("mxfp8", "mxfp8", "mxfp8", "mxfp8")
        ):
            return cached[1].mode
    return None


def existing_nvfp4_fwd_mode(layers: Sequence[nn.Module]) -> str | None:
    """Return cached forward NVFP4 mode if layer 0 already holds an active forward NVFP4 pack."""
    first_cached = getattr(layers[0], PACK_ATTR, None) if layers else None
    if first_cached is not None and first_cached[1].nvfp4_fwd_mode != "off":
        return first_cached[1].nvfp4_fwd_mode
    return None


def existing_nvfp4_w_bwd_aug(layers: Sequence[nn.Module]) -> bool:
    """Return True if layer 0 already holds an active NVFP4 backward W_bwd_aug pack (Rule 3(b) R19 sticky guard)."""
    first_cached = getattr(layers[0], PACK_ATTR, None) if layers else None
    return bool(first_cached is not None and first_cached[1].nvfp4_w_bwd_aug)


def existing_bf16_fwd_roles(layers: Sequence[nn.Module]) -> frozenset[str]:
    """Return cached forward-BF16-exempt role set on layer 0 (Rule 3(b) sticky guard)."""
    first_cached = getattr(layers[0], PACK_ATTR, None) if layers else None
    return first_cached[1].bf16_fwd_roles if first_cached is not None else frozenset()


def use_1k_deepgemm_sub_backend(
    layers: Sequence[nn.Module],
    *,
    backend: str,
    mode: str,
    tokens: int,
    device: torch.device,
    backend_pref_fn: Callable[[], str] = frozen_fp8_backend_pref,
    deepgemm_available_fn: Callable[[torch.device], bool] = frozen_fp8_deepgemm_available,
) -> bool:
    """Return True to route 1k o/down to DeepGEMM unless layers already hold full-MXFP8 packs (Rule 3(b) R19)."""
    return should_use_1k_deepgemm_sub(
        backend=backend,
        tokens=tokens,
        backend_pref=backend_pref_fn(),
        deepgemm_available=deepgemm_available_fn(device),
        has_existing_mxfp8_pack=(existing_mxfp8_pack_mode(layers) == mode),
    )


def _launch_w_aug_plan(
    plan_triple: tuple[list, list, list],
    *,
    batched_pack_mxfp8_fn: Callable,
    batched_pack_nvfp4_fn: Callable,
    batched_pack_nvfp4_bwd_fn: Callable,
) -> None:
    mxfp8_plan, nvfp4_plan, nvfp4_bwd_plan = plan_triple
    for sub_rows, k_base, r_pad, sp, qp, sfp, ro, co, rl, sc in mxfp8_plan:
        batched_pack_mxfp8_fn(sp, qp, sfp, ro, co, rl, sc, sub_rows=sub_rows, k_base=k_base, r_pad=r_pad)
    for sub_rows, k_base, r_pad, sp, qp, sfp, sgp, ro, co, rl, sc in nvfp4_plan:
        batched_pack_nvfp4_fn(sp, qp, sfp, sgp, ro, co, rl, sc, sub_rows=sub_rows, k_base=k_base, r_pad=r_pad)
    for k_sub, k_total, max_r, sp, qp, sfp, sgp, ro, co, rl, sc in nvfp4_bwd_plan:
        batched_pack_nvfp4_bwd_fn(sp, qp, sfp, sgp, ro, co, rl, sc, k_sub=k_sub, k_total=k_total, max_r=max_r)


def sync_w_aug_packs(
    bindings: Sequence[Any],
    *,
    batched_pack_mxfp8_fn: Callable = batched_pack_mxfp8_lora_b,
    batched_pack_nvfp4_fn: Callable = batched_pack_nvfp4_lora_b,
    batched_pack_nvfp4_bwd_fn: Callable = batched_pack_nvfp4_bwd_lora_b,
) -> None:
    """Refresh disjoint MXFP8/NVFP4 forward and NVFP4 backward LoRA-B borders in batched Triton launches."""
    if not bindings:
        return
    if not any(
        b.fp8 is not None and (b.fp8.mxfp8_w_aug or b.fp8.nvfp4_w_aug or b.fp8.nvfp4_w_bwd_aug)
        for b in bindings
    ):
        return
    b0, b_last = bindings[0], bindings[-1]
    cur_epoch = lora_optim_epoch()
    fast_key = (
        b0.fp8.pack_gen if b0.fp8 is not None else -1,
        b_last.fp8.pack_gen if b_last.fp8 is not None else -1,
        len(bindings),
    )
    fast_hit = w_aug_fast_cache.get(fast_key)
    if fast_hit is not None:
        (
            exp_bindings,
            exp_fns,
            ptr_tensors,
            saved_ptrs,
            ver_tensors,
            scaling_slots,
            saved_scalings,
            plan_triple,
            plan_dev,
            graph_box,
            last_state,
        ) = fast_hit
        if (
            len(bindings) == len(exp_bindings)
            and all(map(is_, bindings, exp_bindings))
            and batched_pack_mxfp8_fn is exp_fns[0]
            and batched_pack_nvfp4_fn is exp_fns[1]
            and batched_pack_nvfp4_bwd_fn is exp_fns[2]
            and tuple(map(_GET_DATA_PTR, ptr_tensors)) == saved_ptrs
            and tuple(map(_GET_SCALING, scaling_slots)) == saved_scalings
        ):
            cur_state = (cur_epoch, tuple(map(_GET_TENSOR_VER, ver_tensors)))
            if cur_state == last_state[0]:
                return

            def _run_w_aug_eager() -> None:
                _launch_w_aug_plan(
                    plan_triple,
                    batched_pack_mxfp8_fn=batched_pack_mxfp8_fn,
                    batched_pack_nvfp4_fn=batched_pack_nvfp4_fn,
                    batched_pack_nvfp4_bwd_fn=batched_pack_nvfp4_bwd_fn,
                )

            cap_g = graph_box[0]
            if cap_g is not None and not torch.cuda.is_current_stream_capturing():
                cap_g.replay()
            elif (
                cap_g is None
                and graph_box[1] == 1
                and plan_dev is not None
                and plan_dev.type == "cuda"
                and env_flag("HALO_WAUG_PACK_GRAPH", True)
                and not torch.cuda.is_current_stream_capturing()
                and torch.cuda.current_stream(plan_dev) == torch.cuda.default_stream(plan_dev)
            ):
                try:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, capture_error_mode="thread_local"):
                        _run_w_aug_eager()
                    g.replay()
                    graph_box[0] = g
                    graph_box[1] = 2
                except Exception:
                    graph_box[1] = -1
                    _run_w_aug_eager()
            else:
                _run_w_aug_eager()
                if graph_box[1] == 0:
                    graph_box[1] = 1
            last_state[0] = cur_state
            return

    dev: torch.device | None = None
    pack_key_parts: list[int] = []
    ver_parts: list = [cur_epoch]
    groups: dict[tuple[int, int, int], list[tuple[int, int, int, int, int, int, float]]] = {}
    nvfp4_groups: dict[tuple[int, int, int], list[tuple[int, int, int, int, int, int, int, float]]] = {}
    nvfp4_bwd_groups: dict[tuple[int, int], list[tuple[int, int, int, int, int, int, int, float]]] = {}

    def _add_mxfp8(wf: FrozenFP8Weight, specs: Sequence[tuple[int, Any, torch.Tensor, int, int]]) -> None:
        nonlocal dev
        assert wf.data_nt is not None and wf.sf_nt is not None
        dev = wf.data_nt.device
        q_p, sf_p = wf.data_nt.data_ptr(), wf.sf_nt.data_ptr()
        pack_key_parts.extend((q_p, sf_p))
        for sub_rows, lora_slot, b_mat, row_off, col_off in specs:
            bp, sc = b_mat.data_ptr(), float(lora_slot.scaling)
            ver_parts.extend((bp, _tensor_version_safe(lora_slot.b), _tensor_version_safe(b_mat), sc))
            groups.setdefault((sub_rows, wf.k, wf.k_aug_tail), []).append(
                (bp, q_p, sf_p, row_off, col_off, int(b_mat.shape[1]), sc)
            )

    def _add_nvfp4_fwd(nf: PackedNvfp4Weight, specs: Sequence[tuple[int, Any, torch.Tensor, int, int]]) -> None:
        nonlocal dev
        dev = nf.q_data.device
        q_p, sf_p, sg_p = nf.q_data.data_ptr(), nf.scales.data_ptr(), nf.global_scale.data_ptr()
        pack_key_parts.extend((q_p, sf_p, sg_p))
        for sub_rows, lora_slot, b_mat, row_off, col_off in specs:
            bp, sc = b_mat.data_ptr(), float(lora_slot.scaling) * NVFP4_W_AUG_GAUGE
            ver_parts.extend((bp, _tensor_version_safe(lora_slot.b), _tensor_version_safe(b_mat), sc))
            nvfp4_groups.setdefault((sub_rows, nf.k_dim, nf.k_aug_tail), []).append(
                (bp, q_p, sf_p, sg_p, row_off, col_off, int(b_mat.shape[1]), sc)
            )

    def _add_nvfp4_bwd(nf: PackedNvfp4Weight, specs: Sequence[tuple[int, Any, torch.Tensor, int, int]]) -> None:
        nonlocal dev
        dev = nf.q_data.device
        q_p, sf_p, sg_p = nf.q_data.data_ptr(), nf.scales.data_ptr(), nf.global_scale.data_ptr()
        pack_key_parts.extend((q_p, sf_p, sg_p))
        for k_sub, lora_slot, b_mat, row_off, col_off in specs:
            bp, sc = b_mat.data_ptr(), float(lora_slot.scaling)
            ver_parts.extend((bp, _tensor_version_safe(lora_slot.b), _tensor_version_safe(b_mat), sc))
            nvfp4_bwd_groups.setdefault((k_sub, nf.k_dim), []).append(
                (bp, q_p, sf_p, sg_p, row_off, col_off, int(b_mat.shape[1]), sc)
            )

    for b in bindings:
        fp8 = b.fp8
        if fp8 is None or not (fp8.mxfp8_w_aug or fp8.nvfp4_w_aug or fp8.nvfp4_w_bwd_aug):
            continue
        pack_key_parts.append(fp8.pack_gen)
        lc = b.lora_cache
        q_cols = b.n_q_heads * b.head_dim
        k_cols = b.n_kv_heads * b.head_dim
        inter = b.inter_dim
        r_g, r_q, r_k = int(lc.b_g.shape[1]), int(lc.b_q.shape[1]), int(lc.b_k.shape[1])

        if fp8.gu is not None and fp8.gu.k_aug_tail > 0 and fp8.gu.data_nt is not None and fp8.gu.sf_nt is not None:
            _add_mxfp8(fp8.gu, ((inter, b.lora_g, lc.b_g, 0, 0), (inter, b.lora_u, lc.b_u, inter, r_g)))
        if fp8.nvfp4_fwd_gu is not None and fp8.nvfp4_fwd_gu.k_aug_tail > 0:
            _add_nvfp4_fwd(fp8.nvfp4_fwd_gu, ((inter, b.lora_g, lc.b_g, 0, 0), (inter, b.lora_u, lc.b_u, inter, r_g)))
        if fp8.down is not None and fp8.down.k_aug_tail > 0 and fp8.down.data_nt is not None and fp8.down.sf_nt is not None:
            _add_mxfp8(fp8.down, ((fp8.down.n, b.lora_d, lc.b_d, 0, 0),))
        if fp8.nvfp4_fwd_down is not None and fp8.nvfp4_fwd_down.k_aug_tail > 0:
            _add_nvfp4_fwd(fp8.nvfp4_fwd_down, ((fp8.nvfp4_fwd_down.n_dim, b.lora_d, lc.b_d, 0, 0),))
        if fp8.o is not None and fp8.o.k_aug_tail > 0 and fp8.o.data_nt is not None and fp8.o.sf_nt is not None:
            _add_mxfp8(fp8.o, ((fp8.o.n, b.lora_o, lc.b_o, 0, 0),))
        if fp8.qkvg is not None and fp8.qkvg.k_aug_tail > 0 and fp8.qkvg.data_nt is not None and fp8.qkvg.sf_nt is not None:
            _add_mxfp8(
                fp8.qkvg,
                (
                    (q_cols, b.lora_q, lc.b_q, 0, 0),
                    (k_cols, b.lora_k, lc.b_k, q_cols, r_q),
                    (k_cols, b.lora_v, lc.b_v, q_cols + k_cols, r_q + r_k),
                ),
            )
        if fp8.nvfp4_fwd_qkvg is not None and fp8.nvfp4_fwd_qkvg.k_aug_tail > 0:
            _add_nvfp4_fwd(
                fp8.nvfp4_fwd_qkvg,
                (
                    (q_cols, b.lora_q, lc.b_q, 0, 0),
                    (k_cols, b.lora_k, lc.b_k, q_cols, r_q),
                    (k_cols, b.lora_v, lc.b_v, q_cols + k_cols, r_q + r_k),
                ),
            )
        if fp8.nvfp4_w_bwd_aug:
            if fp8.nvfp4_gu is not None and fp8.nvfp4_gu.n_aug_tail > 0:
                nf = fp8.nvfp4_gu
                _add_nvfp4_bwd(
                    nf,
                    ((inter, b.lora_g, lc.b_g, nf.n_base_dim, 0), (inter, b.lora_u, lc.b_u, nf.n_base_dim + r_g, inter)),
                )
            if fp8.nvfp4_down is not None and fp8.nvfp4_down.n_aug_tail > 0:
                nf = fp8.nvfp4_down
                _add_nvfp4_bwd(nf, ((nf.k_dim, b.lora_d, lc.b_d, nf.n_base_dim, 0),))
            if fp8.nvfp4_o is not None and fp8.nvfp4_o.n_aug_tail > 0:
                nf = fp8.nvfp4_o
                _add_nvfp4_bwd(nf, ((nf.k_dim, b.lora_o, lc.b_o, nf.n_base_dim, 0),))
            if fp8.nvfp4_qkvg is not None and fp8.nvfp4_qkvg.n_aug_tail > 0:
                nf = fp8.nvfp4_qkvg
                _add_nvfp4_bwd(
                    nf,
                    (
                        (q_cols, b.lora_q, lc.b_q, nf.n_base_dim, 0),
                        (k_cols, b.lora_k, lc.b_k, nf.n_base_dim + r_q, q_cols),
                        (k_cols, b.lora_v, lc.b_v, nf.n_base_dim + r_q + r_k, q_cols + k_cols),
                    ),
                )

    if (not groups and not nvfp4_groups and not nvfp4_bwd_groups) or dev is None:
        return
    stamp_key = tuple(pack_key_parts)
    ver_sig = tuple(ver_parts)
    plan_key = (
        dev,
        tuple((gk, tuple(items)) for gk, items in sorted(groups.items())),
        tuple((gk, tuple(items)) for gk, items in sorted(nvfp4_groups.items())),
        tuple((gk, tuple(items)) for gk, items in sorted(nvfp4_bwd_groups.items())),
    )
    plan_triple = w_aug_plan_cache.get(plan_key)
    if plan_triple is None:
        mxfp8_plan = [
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
            for (sub_rows, k_base, r_pad), items in sorted(groups.items())
        ]
        nvfp4_plan = [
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
            for (sub_rows, k_base, r_pad), items in sorted(nvfp4_groups.items())
        ]
        nvfp4_bwd_plan = [
            (
                k_sub,
                k_total,
                max(it[6] for it in items),
                torch.tensor([it[0] for it in items], device=dev, dtype=torch.int64),
                torch.tensor([it[1] for it in items], device=dev, dtype=torch.int64),
                torch.tensor([it[2] for it in items], device=dev, dtype=torch.int64),
                torch.tensor([it[3] for it in items], device=dev, dtype=torch.int64),
                torch.tensor([it[4] for it in items], device=dev, dtype=torch.int32),
                torch.tensor([it[5] for it in items], device=dev, dtype=torch.int32),
                torch.tensor([it[6] for it in items], device=dev, dtype=torch.int32),
                torch.tensor([it[7] for it in items], device=dev, dtype=torch.float32),
            )
            for (k_sub, k_total), items in sorted(nvfp4_bwd_groups.items())
        ]
        plan_triple = (mxfp8_plan, nvfp4_plan, nvfp4_bwd_plan)
        if len(w_aug_plan_cache) >= 8:
            w_aug_plan_cache.clear()
        w_aug_plan_cache[plan_key] = plan_triple
    if w_aug_sync_stamp.get(stamp_key) != ver_sig:
        _launch_w_aug_plan(
            plan_triple,
            batched_pack_mxfp8_fn=batched_pack_mxfp8_fn,
            batched_pack_nvfp4_fn=batched_pack_nvfp4_fn,
            batched_pack_nvfp4_bwd_fn=batched_pack_nvfp4_bwd_fn,
        )
        if len(w_aug_sync_stamp) >= 8:
            w_aug_sync_stamp.clear()
        w_aug_sync_stamp[stamp_key] = ver_sig
    # Always evict prior binding tuples before caching a new pack generation so replaced LayerLowpPack weights
    # are never pinned across Step-1 CalibSQ repacks, shape switches, or checkpoint reloads.
    w_aug_fast_cache.clear()
    if any(b.fp8 is not None and (b.fp8.calib_gu_box is not None or b.fp8.calib_qkvg_box is not None) for b in bindings):
        return
    ptr_tensors_new: list[torch.Tensor] = []
    ver_tensors_new: list[torch.Tensor] = []
    seen_ver_ids: set[int] = set()
    scaling_slots_new: list[Any] = []
    for b in bindings:
        lc = b.lora_cache
        for slot, lc_b in (
            (b.lora_g, lc.b_g),
            (b.lora_u, lc.b_u),
            (b.lora_d, lc.b_d),
            (b.lora_o, lc.b_o),
            (b.lora_q, lc.b_q),
            (b.lora_k, lc.b_k),
            (b.lora_v, lc.b_v),
        ):
            ptr_tensors_new.append(lc_b)
            scaling_slots_new.append(slot)
            for t in (slot.b, lc_b):
                tid = id(t)
                if tid not in seen_ver_ids:
                    seen_ver_ids.add(tid)
                    ver_tensors_new.append(t)
    ptr_t_tuple = tuple(ptr_tensors_new)
    ver_t_tuple = tuple(ver_tensors_new)
    sc_s_tuple = tuple(scaling_slots_new)
    if all(type(t.data) is torch.Tensor for t in ver_t_tuple):
        w_aug_fast_cache[fast_key] = (
            tuple(bindings),
            (batched_pack_mxfp8_fn, batched_pack_nvfp4_fn, batched_pack_nvfp4_bwd_fn),
            ptr_t_tuple,
            tuple(map(_GET_DATA_PTR, ptr_t_tuple)),
            ver_t_tuple,
            sc_s_tuple,
            tuple(map(_GET_SCALING, sc_s_tuple)),
            plan_triple,
            dev,
            [None, 0],
            [(cur_epoch, tuple(map(_GET_TENSOR_VER, ver_t_tuple)))],
        )


def attach_frozen_lowp_packs(
    layers: Sequence[nn.Module],
    bindings: list[Any],
    *,
    mode: str,
    tokens: int,
    device: torch.device,
    tile_rows: int,
    base_sources_fn: Callable[[nn.Module], tuple[tuple[torch.Tensor, ...], ...]],
    restore_all_fn: Callable[[Sequence[nn.Module]], bool],
    restore_layer_fn: Callable[[nn.Module], bool],
    offload_layer_fn: Callable[[nn.Module, Any], bool],
    rebuild_binding_fn: Callable[[Any, LayerLowpPack], Any],
    plan: ResolvedPrecisionPlan | None = None,
    norm_add_one: bool = True,
    backend_fn: Callable[[torch.device], str | None] = frozen_fp8_backend,
    pack_fp8_fn: Callable = pack_frozen_weight_fp8,
) -> list[Any]:
    """Resolve dual-side versioned FP8/NVFP4 frozen-base packs (cached or 0-GiB streamed) across decoder layers."""
    if plan is None:
        single_gpu = get_global_world_size() == 1
        auto_min_m = 1024 if (static_decoder_graph_enabled() and single_gpu) else 2048
        plan = resolve_precision_plan(
            device,
            tokens=tokens,
            auto_min_m=auto_min_m,
            existing_mxfp8_pack_mode=existing_mxfp8_pack_mode(layers),
            existing_fp8_pack_mode=existing_fp8_pack_mode(layers),
            existing_nvfp4_fwd_mode=existing_nvfp4_fwd_mode(layers),
            existing_nvfp4_w_bwd_aug=existing_nvfp4_w_bwd_aug(layers),
            existing_bf16_fwd_roles=existing_bf16_fwd_roles(layers),
            tile_rows=tile_rows,
            ce_pref=fused_ce_lowp_mode(),
            model_qualified=True,
            single_gpu=single_gpu,
            fp8_backend_override=backend_fn(device) if mode != "off" else None,
        )
    eff_mode = plan.fp8_mode if mode != "off" else "off"
    backend = plan.fp8_backend if eff_mode != "off" else None
    min_m = plan.fp8_min_m
    if eff_mode == "off" or backend is None or tokens < min_m:
        if restore_all_fn(layers):
            torch.cuda.empty_cache()
        return bindings

    use_cached = (eff_mode == "all") or (tokens <= 8192)
    tail_rows = tokens % tile_rows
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
    if not offload_base and restore_all_fn(layers):
        torch.cuda.empty_cache()
    need_fwd = eff_mode == "all"
    bf16_fwd_roles = plan.bf16_fwd_roles if eff_mode == "all" else frozenset()
    bf16_fwd_roles_key = tuple(sorted(bf16_fwd_roles))
    nvfp4_qkvg_on = plan.nvfp4_uses("qkvg")
    nvfp4_o_on = plan.nvfp4_uses("o")
    nvfp4_gu_on = plan.nvfp4_uses("gu")
    nvfp4_down_on = plan.nvfp4_uses("down")
    use_1k_dg = plan.use_1k_deepgemm_sub
    mode = eff_mode
    mxfp8_w_aug = bool(plan.mxfp8_w_aug and use_cached)
    nvfp4_w_aug = bool(plan.nvfp4_w_aug and use_cached)
    nvfp4_w_bwd_aug = bool(plan.nvfp4_w_bwd_aug and use_cached)
    first_cached = getattr(layers[0], PACK_ATTR, None) if layers else None
    recon_mode = frozen_fp8_reconstruct_bwd_mode()
    already_reconstruct = first_cached is not None and first_cached[1].reconstruct_bwd
    reconstruct_bwd = (
        backend == "scaled_mm"
        and mode == "all"
        and use_cached
        and (recon_mode == "on" or (recon_mode == "auto" and (tokens >= 32768 or already_reconstruct)))
    )

    out_bindings: list[Any] = []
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
        fwd_nvfp4_qkvg_on = nvfp4_fwd != "off" and nvfp4_fwd_uses(
            "qkvg", layer_idx, num_layers, device, mode_override=nvfp4_fwd
        )
        fwd_nvfp4_gu_on = nvfp4_fwd != "off" and nvfp4_fwd_uses(
            "gu", layer_idx, num_layers, device, mode_override=nvfp4_fwd
        )
        calib_sq_mode = nvfp4_fwd_calib_sq_mode()
        calib_qkvg_box: list | None = None
        calib_qkvg_amax: torch.Tensor | None = None
        calib_qkvg_ready = False
        if calib_sq_mode == "step1" and fwd_nvfp4_qkvg_on:
            qbox = getattr(layer, _CALIB_QKVG_AMAX_ATTR, None)
            if qbox is None:
                qbox = [None, -1]
                setattr(layer, _CALIB_QKVG_AMAX_ATTR, qbox)
            if qbox[0] is not None and lora_optim_epoch() > qbox[1]:
                calib_qkvg_ready = True
                calib_qkvg_amax = qbox[0]
            else:
                fwd_nvfp4_qkvg_on = False
                calib_qkvg_box = qbox
        calib_gu_box: list | None = None
        calib_gu_amax: torch.Tensor | None = None
        calib_gu_ready = False
        if calib_sq_mode == "step1" and fwd_nvfp4_gu_on:
            box = getattr(layer, _CALIB_GU_AMAX_ATTR, None)
            if box is None:
                box = [None, -1]
                setattr(layer, _CALIB_GU_AMAX_ATTR, box)
            if box[0] is not None and lora_optim_epoch() > box[1]:
                calib_gu_ready = True
                calib_gu_amax = box[0]
            else:
                fwd_nvfp4_gu_on = False
                calib_gu_box = box
        fwd_nvfp4_down_on = nvfp4_fwd != "off" and nvfp4_fwd_uses(
            "down", layer_idx, num_layers, device, mode_override=nvfp4_fwd
        )
        aug_tails = (
            mxfp8_w_aug_slot_tail(
                binding.w_qkvg, (lc.b_q, lc.b_k, lc.b_v), backend=backend, enabled=(mxfp8_w_aug and not fwd_nvfp4_qkvg_on)
            ),
            mxfp8_w_aug_slot_tail(binding.w_o, (lc.b_o,), backend=o_be, enabled=mxfp8_w_aug),
            mxfp8_w_aug_slot_tail(
                binding.w_gu, (lc.b_g, lc.b_u), backend=backend, enabled=(mxfp8_w_aug and not fwd_nvfp4_gu_on)
            ),
            mxfp8_w_aug_slot_tail(
                binding.w_down, (lc.b_d,), backend=down_be, enabled=(mxfp8_w_aug and not fwd_nvfp4_down_on)
            ),
        )
        layer_w_aug = any(t > 0 for t in aug_tails)
        nvfp4_aug_tails = (
            nvfp4_w_aug_slot_tail(
                binding.w_qkvg, (lc.b_q, lc.b_k, lc.b_v), enabled=(nvfp4_w_aug and fwd_nvfp4_qkvg_on)
            ),
            nvfp4_w_aug_slot_tail(binding.w_gu, (lc.b_g, lc.b_u), enabled=(nvfp4_w_aug and fwd_nvfp4_gu_on)),
            nvfp4_w_aug_slot_tail(binding.w_down, (lc.b_d,), enabled=(nvfp4_w_aug and fwd_nvfp4_down_on)),
        )
        layer_nvfp4_w_aug = any(t > 0 for t in nvfp4_aug_tails)
        nvfp4_bwd_aug_tails = (
            nvfp4_bwd_aug_slot_tail(
                binding.w_qkvg,
                (lc.b_q, lc.b_k, lc.b_v),
                enabled=(nvfp4_w_bwd_aug and nvfp4_qkvg_on),
                scalings=(binding.lora_q.scaling, binding.lora_k.scaling, binding.lora_v.scaling),
            ),
            nvfp4_bwd_aug_slot_tail(
                binding.w_o, (lc.b_o,), enabled=(nvfp4_w_bwd_aug and nvfp4_o_on), scalings=(binding.lora_o.scaling,)
            ),
            nvfp4_bwd_aug_slot_tail(
                binding.w_gu,
                (lc.b_g, lc.b_u),
                enabled=(nvfp4_w_bwd_aug and nvfp4_gu_on),
                scalings=(binding.lora_g.scaling, binding.lora_u.scaling),
            ),
            nvfp4_bwd_aug_slot_tail(
                binding.w_down,
                (lc.b_d,),
                enabled=(nvfp4_w_bwd_aug and nvfp4_down_on),
                scalings=(binding.lora_d.scaling,),
            ),
        )
        layer_nvfp4_w_bwd_aug = any(t > 0 for t in nvfp4_bwd_aug_tails)
        cached = getattr(layer, PACK_ATTR, None)
        sq_norm_key = (
            frozen_weight_version_key(binding.w_in) if fwd_nvfp4_qkvg_on else None,
            frozen_weight_version_key(binding.w_pre_ff) if fwd_nvfp4_gu_on else None,
            calib_sq_mode,
            calib_qkvg_ready,
            calib_gu_ready,
        )
        shadow_active = has_bf16_shadow(layer)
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
            and cached[1].bf16_fwd_roles == bf16_fwd_roles
            and (
                getattr(cached[1].qkvg, "k_aug_tail", 0),
                getattr(cached[1].o, "k_aug_tail", 0),
                getattr(cached[1].gu, "k_aug_tail", 0),
                getattr(cached[1].down, "k_aug_tail", 0),
            )
            == aug_tails
            and (
                getattr(cached[1].nvfp4_fwd_qkvg, "k_aug_tail", 0),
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
            and (cached[1].reconstruct_bwd == reconstruct_bwd or (reconstruct_bwd and not cached[1].reconstruct_bwd))
        )
        if shadow_active and (not offload_base or not shadow_valid):
            cached = None
            restore_layer_fn(layer)
            shadow_active = False

        shadow_bound_sig = (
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
            bf16_fwd_roles_key,
        )
        vkey: Any = None
        if not use_cached:
            pack = LayerLowpPack(
                mode=mode,
                min_m=min_m,
                nvfp4_mode=nvfp4_mode,
                nvfp4_fwd_mode=nvfp4_fwd,
                backend=backend,
                sub_backends=sub_backends,
            )
        elif shadow_active and shadow_valid:
            if reconstruct_bwd and not cached[1].reconstruct_bwd:
                old_p = cached[1]
                pack = LayerLowpPack(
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
                    nvfp4_fwd_qkvg=old_p.nvfp4_fwd_qkvg,
                    nvfp4_fwd_gu=old_p.nvfp4_fwd_gu,
                    nvfp4_fwd_down=old_p.nvfp4_fwd_down,
                    reconstruct_bwd=True,
                    mxfp8_w_aug=old_p.mxfp8_w_aug,
                    nvfp4_w_aug=old_p.nvfp4_w_aug,
                    nvfp4_w_bwd_aug=old_p.nvfp4_w_bwd_aug,
                    bf16_fwd_roles=old_p.bf16_fwd_roles,
                )
                setattr(layer, PACK_ATTR, (cached[0], pack))
                setattr(layer, BOUND_ATTR, None)
                any_dropped_bwd = True
            else:
                bound_hit = getattr(layer, BOUND_ATTR, None)
                if (
                    bound_hit is not None
                    and bound_hit[0] == id(binding)
                    and bound_hit[1] == shadow_bound_sig
                    and bound_hit[2] == min_m
                    and bound_hit[3] == nvfp4_mode
                    and bound_hit[4] is True
                ):
                    if reconstruct_bwd:
                        for wf in (cached[1].qkvg, cached[1].o, cached[1].gu, cached[1].down):
                            if wf is not None:
                                recon_numels.add(wf.n * wf.k)
                    out_bindings.append(bound_hit[5])
                    continue
                pack = cached[1]
        else:
            qkvg_s, o_s, gu_s, down_s = base_sources_fn(layer)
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
                bf16_fwd_roles_key,
                projection_keys,
                sq_norm_key,
            )
            if cached is not None and cached[0] == vkey:
                pack = cached[1]
                if not offload_base:
                    bound_hit = getattr(layer, BOUND_ATTR, None)
                    if bound_hit is not None and bound_hit[0] == id(binding) and bound_hit[1] == vkey and bound_hit[4] is False:
                        if reconstruct_bwd:
                            for wf in (pack.qkvg, pack.o, pack.gu, pack.down):
                                if wf is not None:
                                    recon_numels.add(wf.n * wf.k)
                        out_bindings.append(bound_hit[5])
                        continue
            else:
                if cached is not None and cached[0][-2] != projection_keys:
                    if hasattr(layer, _CALIB_GU_AMAX_ATTR):
                        delattr(layer, _CALIB_GU_AMAX_ATTR)
                    if hasattr(layer, _CALIB_QKVG_AMAX_ATTR):
                        delattr(layer, _CALIB_QKVG_AMAX_ATTR)
                    previous = getattr(layer, BOUND_ATTR, None)
                    old = previous[5] if previous is not None else binding
                    weights = (old.w_qkvg, old.w_o, old.w_gu, old.w_down)
                    discard_nvfp4_weights(
                        w.untyped_storage()
                        for w, before, after in zip(weights, cached[0][-2], projection_keys, strict=True)
                        if before != after
                    )
                nvfp4_fwd_qkvg = (
                    pack_nvfp4_fwd_weight(
                        binding.w_qkvg,
                        norm_weight=binding.w_in,
                        norm_add_one=norm_add_one,
                        act_amax=calib_qkvg_amax,
                        k_aug_tail=nvfp4_aug_tails[0],
                    )
                    if fwd_nvfp4_qkvg_on
                    else None
                )
                nvfp4_fwd_gu = (
                    pack_nvfp4_fwd_weight(
                        binding.w_gu,
                        norm_weight=binding.w_pre_ff,
                        norm_add_one=norm_add_one,
                        act_amax=calib_gu_amax,
                        k_aug_tail=nvfp4_aug_tails[1],
                    )
                    if fwd_nvfp4_gu_on
                    else None
                )
                nvfp4_fwd_down = (
                    pack_nvfp4_fwd_weight(binding.w_down, k_aug_tail=nvfp4_aug_tails[2])
                    if fwd_nvfp4_down_on
                    else None
                )
                need_fp8_qkvg_fwd = need_fwd and (nvfp4_fwd_qkvg is None) and ("qkvg" not in bf16_fwd_roles)
                need_fp8_o_fwd = need_fwd and ("o" not in bf16_fwd_roles)
                need_fp8_gu_fwd = need_fwd and (nvfp4_fwd_gu is None) and ("gu" not in bf16_fwd_roles)
                need_fp8_down_fwd = need_fwd and (nvfp4_fwd_down is None) and ("down" not in bf16_fwd_roles)
                pack = LayerLowpPack(
                    mode=mode,
                    qkvg=(
                        pack_fp8_fn(
                            binding.w_qkvg,
                            sources=qkvg_s,
                            need_fwd=need_fp8_qkvg_fwd,
                            need_bwd=(not nvfp4_qkvg_on),
                            backend=backend,
                            reconstruct_bwd=reconstruct_bwd,
                            k_aug_tail=(aug_tails[0] if need_fp8_qkvg_fwd else 0),
                        )
                        if (need_fp8_qkvg_fwd or not nvfp4_qkvg_on)
                        else None
                    ),
                    o=(
                        pack_fp8_fn(
                            binding.w_o,
                            sources=o_s,
                            need_fwd=need_fp8_o_fwd,
                            need_bwd=(not nvfp4_o_on),
                            backend=o_be,
                            reconstruct_bwd=reconstruct_bwd,
                            k_aug_tail=(aug_tails[1] if need_fp8_o_fwd else 0),
                        )
                        if (need_fp8_o_fwd or not nvfp4_o_on)
                        else None
                    ),
                    gu=(
                        pack_fp8_fn(
                            binding.w_gu,
                            sources=gu_s,
                            need_fwd=need_fp8_gu_fwd,
                            need_bwd=(not nvfp4_gu_on),
                            backend=backend,
                            reconstruct_bwd=reconstruct_bwd,
                            k_aug_tail=(aug_tails[2] if need_fp8_gu_fwd else 0),
                        )
                        if (need_fp8_gu_fwd or not nvfp4_gu_on)
                        else None
                    ),
                    down=(
                        pack_fp8_fn(
                            binding.w_down,
                            sources=down_s,
                            need_fwd=need_fp8_down_fwd,
                            need_bwd=(not nvfp4_down_on),
                            backend=down_be,
                            reconstruct_bwd=reconstruct_bwd,
                            k_aug_tail=(aug_tails[3] if need_fp8_down_fwd else 0),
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
                    nvfp4_fwd_qkvg=nvfp4_fwd_qkvg,
                    nvfp4_fwd_gu=nvfp4_fwd_gu,
                    nvfp4_fwd_down=nvfp4_fwd_down,
                    reconstruct_bwd=reconstruct_bwd,
                    mxfp8_w_aug=layer_w_aug,
                    nvfp4_w_aug=layer_nvfp4_w_aug,
                    nvfp4_w_bwd_aug=layer_nvfp4_w_bwd_aug,
                    bf16_fwd_roles=bf16_fwd_roles,
                    calib_gu_box=calib_gu_box,
                    calib_qkvg_box=calib_qkvg_box,
                )
                setattr(layer, PACK_ATTR, (vkey, pack))
                setattr(layer, BOUND_ATTR, None)
                if w_aug_fast_cache:
                    w_aug_fast_cache.clear()

        if use_cached:
            if reconstruct_bwd:
                for wf in (pack.qkvg, pack.o, pack.gu, pack.down):
                    if wf is not None:
                        recon_numels.add(wf.n * wf.k)
            nvfp4_ready = (
                (not nvfp4_qkvg_on or pack.nvfp4_qkvg is not None)
                and (not nvfp4_o_on or pack.nvfp4_o is not None)
                and (not nvfp4_gu_on or pack.nvfp4_gu is not None)
                and (not nvfp4_down_on or pack.nvfp4_down is not None)
            )
            if (
                offload_base
                and nvfp4_ready
                and (pack.qkvg is not None or pack.nvfp4_fwd_qkvg is not None or "qkvg" in bf16_fwd_roles)
                and (pack.o is not None or "o" in bf16_fwd_roles)
                and (pack.gu is not None or pack.nvfp4_fwd_gu is not None or "gu" in bf16_fwd_roles)
                and (pack.down is not None or pack.nvfp4_fwd_down is not None or "down" in bf16_fwd_roles)
            ):
                offloaded = (
                    offload_layer_fn(layer, binding, skip_roles=bf16_fwd_roles)
                    if bf16_fwd_roles
                    else offload_layer_fn(layer, binding)
                )
                if offloaded:
                    any_offloaded = True
                shadow_active = True

        out_b = rebuild_binding_fn(binding, pack)
        if use_cached:
            if shadow_active:
                setattr(layer, BOUND_ATTR, (id(binding), shadow_bound_sig, min_m, nvfp4_mode, True, out_b))
            else:
                setattr(layer, BOUND_ATTR, (id(binding), vkey, min_m, nvfp4_mode, False, out_b))
        out_bindings.append(out_b)

    if any_offloaded or any_dropped_bwd:
        torch.cuda.empty_cache()
    if reconstruct_bwd and recon_numels:
        top = sorted(recon_numels, reverse=True)
        prealloc_bwd_fp8_scratch(device, top[0], top[1] if len(top) > 1 else top[0])
    return out_bindings

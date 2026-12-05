"""Pure-Python VMM compaction and phase-segregated initialization planners for PyTorch ExpandableSegment allocators.

Computes exact 20 MiB physical-page unmapping expectations, detects split-barrier weight cavities for order-agnostic
Domino compaction, verifies 512 B-aligned 2-slab optimizer layouts, and bounds multi-stream record_stream debt.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

K_MIN_ALIGN_BYTES = 512
K_SMALL_POOL_LIMIT_BYTES = 1024 * 1024
K_SMALL_VMM_CHUNK_BYTES = 2 * 1024 * 1024
K_LARGE_VMM_CHUNK_BYTES = 20 * 1024 * 1024

_preallocated_opt_devices: set[int] = set()


def register_preallocated_opt_device(device_index: int) -> None:
    """Record that single-GPU 2-slab optimizer moments are already resident on ``cuda:<device_index>``."""
    _preallocated_opt_devices.add(int(device_index))


def has_preallocated_opt_slabs(device_index: int | None) -> bool:
    """Return ``True`` when single-GPU 2-slab optimizer moments are already resident on ``cuda:<device_index>``."""
    return (0 if device_index is None else int(device_index)) in _preallocated_opt_devices


@dataclass(frozen=True)
class LayerWeightSpec:
    """One 2D linear projection inside a decoder layer with its load-order index and byte size."""

    name: str
    nbytes: int
    pack_group: str | None = None


@dataclass(frozen=True)
class DominoPackPlan:
    """Pre-Step-1 Domino compaction plan for one decoder layer."""

    packed_groups: tuple[str, ...]
    relocated_barriers: tuple[str, ...]
    coalesced_cavity_bytes: int
    post_empty_cache_upper_bound_bytes: int
    order_agnostic_closed: bool


def vmm_expected_trapped_bytes(
    hole_bytes: int,
    *,
    chunk_bytes: int = K_LARGE_VMM_CHUNK_BYTES,
    align_bytes: int = K_MIN_ALIGN_BYTES,
) -> tuple[Fraction, Fraction, Fraction]:
    """Return exact ``(mean_interior, var_interior, mean_tail)`` physical bytes remaining mapped after ``empty_cache``.

    Requires ``align_bytes | chunk_bytes`` and ``align_bytes | hole_bytes`` with ``hole_bytes > 0``.
    """
    if align_bytes <= 0 or chunk_bytes <= 0 or chunk_bytes % align_bytes != 0:
        raise ValueError(f"chunk_bytes ({chunk_bytes}) must be a positive multiple of align_bytes ({align_bytes})")
    if hole_bytes <= 0 or hole_bytes % align_bytes != 0:
        raise ValueError(f"hole_bytes ({hole_bytes}) must be a positive multiple of align_bytes ({align_bytes})")

    mean_tail = Fraction(chunk_bytes - align_bytes, 2)
    if hole_bytes < chunk_bytes:
        return Fraction(hole_bytes, 1), Fraction(0, 1), mean_tail
    rem = hole_bytes % chunk_bytes
    mean_int = Fraction(chunk_bytes - align_bytes, 1)
    var_int = Fraction((rem + align_bytes) * (chunk_bytes - rem - align_bytes), 1)
    return mean_int, var_int, mean_tail


def plan_domino_pack_order(
    layer_weights_in_load_order: Sequence[LayerWeightSpec],
    *,
    relocate_intervening_barriers: bool = True,
    has_prior_freed_hole: bool = False,
    chunk_bytes: int = K_LARGE_VMM_CHUNK_BYTES,
) -> DominoPackPlan:
    """Analyze large-pool (``> 1 MiB``) layer weights and return an order-agnostic Domino compaction plan.

    Small-pool tensors (``<= 1 MiB``, such as 1D RMSNorm weights) reside in PyTorch's separate small-pool
    ``ExpandableSegment`` and are ignored. Any unpacked projection lying strictly between the first and last
    large-pool packed projections (e.g., ``o_proj`` under both ``module_init`` and alphabetical safetensors order)
    is scheduled for in-loop relocation so all packed groups plus intervening barriers coalesce into ``k = 1``
    contiguous cavity with post-``empty_cache()`` overhead strictly bounded by ``3 * chunk_bytes`` (or
    ``5 * chunk_bytes`` when a prior freed embedding hole leaves a second interior suffix cavity).
    """
    large = [w for w in layer_weights_in_load_order if w.nbytes > K_SMALL_POOL_LIMIT_BYTES]
    packed_indices = [idx for idx, w in enumerate(large) if w.pack_group is not None]
    extra_hole_bound = (2 * chunk_bytes) if has_prior_freed_hole else 0
    if not packed_indices:
        return DominoPackPlan(
            packed_groups=(),
            relocated_barriers=(),
            coalesced_cavity_bytes=0,
            post_empty_cache_upper_bound_bytes=chunk_bytes + extra_hole_bound,
            order_agnostic_closed=True,
        )

    lo, hi = packed_indices[0], packed_indices[-1]
    groups_seen: list[str] = []
    for idx in packed_indices:
        g = large[idx].pack_group
        if g is not None and g not in groups_seen:
            groups_seen.append(g)

    intervening = [large[i] for i in range(lo + 1, hi) if large[i].pack_group is None]
    if relocate_intervening_barriers:
        relocated = tuple(w.name for w in intervening)
        cavity_bytes = sum(large[i].nbytes for i in range(lo, hi + 1))
        # k = 1 coalesced cavity (< 2C) + 1 tail (< C) [+ 1 optional prior hole (< 2C)] -> < 3C (or < 5C).
        return DominoPackPlan(
            packed_groups=tuple(groups_seen),
            relocated_barriers=relocated,
            coalesced_cavity_bytes=cavity_bytes,
            post_empty_cache_upper_bound_bytes=3 * chunk_bytes + extra_hole_bound,
            order_agnostic_closed=True,
        )

    # Without barrier relocation, check whether any single pack group is split across an intervening barrier.
    group_spans: dict[str, list[int]] = {}
    for idx in packed_indices:
        g = large[idx].pack_group
        assert g is not None
        group_spans.setdefault(g, []).append(idx)

    split_found = any(
        any(large[j].pack_group != g for j in range(idxs[0], idxs[-1] + 1)) for g, idxs in group_spans.items()
    )
    if split_found:
        return DominoPackPlan(
            packed_groups=tuple(groups_seen),
            relocated_barriers=(),
            coalesced_cavity_bytes=0,
            post_empty_cache_upper_bound_bytes=-1,
            order_agnostic_closed=False,
        )

    # Contiguous disjoint groups close Domino reuse per group (k separate cavities -> < (2k + 1)C + extra_hole_bound).
    k_groups = len(groups_seen)
    cavity_bytes = sum(large[i].nbytes for i in packed_indices)
    return DominoPackPlan(
        packed_groups=tuple(groups_seen),
        relocated_barriers=(),
        coalesced_cavity_bytes=cavity_bytes,
        post_empty_cache_upper_bound_bytes=(2 * k_groups + 1) * chunk_bytes + extra_hole_bound,
        order_agnostic_closed=True,
    )


def check_two_slab_alignment(
    param_numels: Sequence[int],
    *,
    elem_bytes: int = 2,
    align_bytes: int = K_MIN_ALIGN_BYTES,
) -> tuple[bool, int]:
    """Verify whether contiguous 2-slab optimizer moment pre-allocation needs zero padding at ``align_bytes``.

    Returns ``(zero_padding, padded_total_bytes_per_slab)`` where ``padded_total_bytes_per_slab`` is the exact
    contiguous slab size when each tensor slice starts at a multiple of ``align_bytes``.
    """
    if elem_bytes <= 0 or align_bytes <= 0:
        raise ValueError("elem_bytes and align_bytes must be positive")
    zero_pad = True
    total = 0
    for n in param_numels:
        if n < 0:
            raise ValueError(f"param numel must be non-negative, got {n}")
        raw = n * elem_bytes
        rem = raw % align_bytes
        if rem != 0:
            zero_pad = False
            total += raw + (align_bytes - rem)
        else:
            total += raw
    return zero_pad, total


def multistream_record_stream_debt_bytes(
    slab_bytes: int,
    pipeline_depth: int,
    *,
    stream1_prefetch_slots: int = 2,
    symmetric_record_stream: bool = True,
) -> int:
    """Exact 2-step multi-stream ``record_stream`` debt lower bound: Case B ``(k - 1 + S_1) B`` or Case A ``k B``."""
    if slab_bytes < 0 or pipeline_depth < 1 or stream1_prefetch_slots < 0:
        raise ValueError("slab_bytes >= 0, pipeline_depth >= 1, and stream1_prefetch_slots >= 0 required")
    if symmetric_record_stream:
        return ((pipeline_depth - 1) + stream1_prefetch_slots) * slab_bytes
    return (pipeline_depth + stream1_prefetch_slots - max(1, stream1_prefetch_slots)) * slab_bytes

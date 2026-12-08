"""Two-slab optimizer moment alignment verification and resident-device registry."""

from __future__ import annotations

from collections.abc import Sequence

K_MIN_ALIGN_BYTES = 512

_preallocated_opt_devices: set[int] = set()


def register_preallocated_opt_device(device_index: int) -> None:
    """Record that single-GPU 2-slab optimizer moments are already resident on ``cuda:<device_index>``."""
    _preallocated_opt_devices.add(int(device_index))


def has_preallocated_opt_slabs(device_index: int | None) -> bool:
    """Return ``True`` when single-GPU 2-slab optimizer moments are already resident on ``cuda:<device_index>``."""
    return (0 if device_index is None else int(device_index)) in _preallocated_opt_devices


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

"""Unit tests for 2-slab optimizer moment alignment and resident-device registry."""

from __future__ import annotations

import pytest

from halo.models.vmm_compaction import (
    K_MIN_ALIGN_BYTES,
    _preallocated_opt_devices,
    check_two_slab_alignment,
    has_preallocated_opt_slabs,
    register_preallocated_opt_device,
)


def test_two_slab_muse_glimmer_lora_alignment():
    h, q, kv, inter = 6656, 4096, 256, 19968
    r = 64
    per_layer = [
        r * h,
        q * r,
        r * h,
        kv * r,
        r * h,
        kv * r,
        r * q,
        h * r,
        r * h,
        inter * r,
        r * h,
        inter * r,
        r * inter,
        h * r,
    ]
    all_728 = per_layer * 52
    assert len(all_728) == 728
    zero_pad, slab_bytes = check_two_slab_alignment(all_728, elem_bytes=2, align_bytes=K_MIN_ALIGN_BYTES)
    assert zero_pad is True
    assert slab_bytes == sum(all_728) * 2
    assert slab_bytes == 766_771_200  # 731.25 MiB per moment slab -> 1.428 GiB for (m, v)

    # Non-multiple triggers padding detection cleanly.
    zero_pad_bad, padded = check_two_slab_alignment([100], elem_bytes=2, align_bytes=K_MIN_ALIGN_BYTES)
    assert zero_pad_bad is False and padded == 512


def test_preallocated_opt_device_registry_and_validation():
    assert has_preallocated_opt_slabs(9999) is False
    try:
        register_preallocated_opt_device(9999)
        assert has_preallocated_opt_slabs(9999) is True
    finally:
        _preallocated_opt_devices.discard(9999)

    for bad_call in (
        lambda: check_two_slab_alignment([-1]),
        lambda: check_two_slab_alignment([16], elem_bytes=0),
        lambda: check_two_slab_alignment([16], align_bytes=0),
    ):
        with pytest.raises(ValueError):
            bad_call()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

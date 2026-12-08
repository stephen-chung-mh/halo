"""Check shared storage across the activation replay and the packed SwiGLU backward."""

import pytest
import torch

from halo.kernels.muse_glimmer import (
    expand_swiglu_derivative_,
    fused_swiglu_packed_bwd_with_out,
    replay_dropped_swiglu_,
)


@pytest.mark.parametrize("rows", [1, 19, 32, 33])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_contiguous_swiglu_expansion_preserves_unread_rows(rows, dtype):
    width = 37
    generator = torch.Generator().manual_seed(719)
    saved = torch.randn(rows, 2 * width + 3, dtype=dtype, generator=generator)
    gate_up = saved[:, : 2 * width]
    original = saved.clone()
    incoming = torch.randn(rows, width, dtype=dtype, generator=generator)
    activation = incoming.clone()
    expected = fused_swiglu_packed_bwd_with_out(gate_up, activation, drop_p=0.05, drop_seed=29)

    storage = torch.full((2 * rows * width + 2,), -79, dtype=dtype)
    packed = storage[1:-1].view(rows, 2 * width)
    prefix = packed.view(-1)[: rows * width].view_as(incoming)
    replay_dropped_swiglu_(gate_up, prefix, drop_p=0.05, seed=29, tile_rows=8)
    assert torch.equal(prefix, activation)
    assert (packed.view(-1)[rows * width :] == -79).all()
    prefix.copy_(incoming)
    expand_swiglu_derivative_(gate_up, packed, tile_rows=8)
    assert torch.equal(packed, expected)
    assert torch.equal(saved, original)
    assert storage[0] == -79 and storage[-1] == -79


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

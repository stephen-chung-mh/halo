"""CPU contract tests for cross-family frozen BF16 CPU weight shadowing."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from halo.models.frozen_weight_shadow import (
    has_bf16_shadow,
    offload_module_bf16_shadow,
    restore_all_bf16_shadows,
    restore_module_bf16_shadow,
)


class _MergeableLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)
        self.base_layer.weight.requires_grad_(False)
        self.merged = False

    def merge(self) -> torch.Tensor:
        assert self.base_layer.weight.untyped_storage().nbytes() > 0
        self.merged = True
        return self.base_layer.weight.clone()


class _ToyTransformerBlock(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.proj_a = _MergeableLinear(hidden, hidden)
        self.proj_b = _MergeableLinear(hidden, hidden)
        self.pack_cache: object | None = object()


def test_offload_zero_restore_state_dict_and_keep_vars_restore() -> None:
    torch.manual_seed(0)
    block = _ToyTransformerBlock()
    orig_a = block.proj_a.base_layer.weight.detach().clone()
    orig_b = block.proj_b.base_layer.weight.detach().clone()
    released: list[int] = []

    def _release(mod: nn.Module, storages: tuple[torch.UntypedStorage, ...]) -> None:
        mod.pack_cache = None
        released.append(len(storages))

    assert offload_module_bf16_shadow(
        block,
        (block.proj_a.base_layer.weight, block.proj_b.base_layer.weight),
        release_packs_fn=_release,
        merge_targets=(block.proj_a, block.proj_b),
    )
    assert has_bf16_shadow(block)
    assert block.proj_a.base_layer.weight.untyped_storage().nbytes() == 0
    assert block.proj_b.base_layer.weight.untyped_storage().nbytes() == 0
    # Idempotent repeat offload returns False.
    assert not offload_module_bf16_shadow(block, (block.proj_a.base_layer.weight,))

    # Plain state_dict() serves exact CPU views WITHOUT restoring shadowed storages or clearing pack_cache.
    sd = block.state_dict()
    assert has_bf16_shadow(block)
    assert block.pack_cache is not None
    assert block.proj_a.base_layer.weight.untyped_storage().nbytes() == 0
    assert torch.equal(sd["proj_a.base_layer.weight"], orig_a)
    assert torch.equal(sd["proj_b.base_layer.weight"], orig_b)

    # state_dict(keep_vars=True) triggers peak-safe release + restore.
    sd_vars = block.state_dict(keep_vars=True)
    assert not has_bf16_shadow(block)
    assert block.pack_cache is None
    assert released == [2]
    assert torch.equal(sd_vars["proj_a.base_layer.weight"].detach(), orig_a)
    assert torch.equal(block.proj_b.base_layer.weight.detach(), orig_b)


def test_load_state_dict_and_merge_restore_automatically() -> None:
    torch.manual_seed(1)
    block = _ToyTransformerBlock()
    orig_a = block.proj_a.base_layer.weight.detach().clone()
    assert offload_module_bf16_shadow(
        block,
        (block.proj_a.base_layer.weight, block.proj_b.base_layer.weight),
        merge_targets=(block.proj_a, block.proj_b),
    )

    # merge() automatically restores shadowed storages before accessing weight bytes.
    merged_w = block.proj_a.merge()
    assert block.proj_a.merged is True
    assert not has_bf16_shadow(block)
    assert torch.equal(merged_w, orig_a)

    # Re-offload and verify load_state_dict() pre-hook restores before copy_.
    assert offload_module_bf16_shadow(block, (block.proj_a.base_layer.weight, block.proj_b.base_layer.weight))
    new_a = torch.full_like(orig_a, 1.5)
    new_b = torch.full_like(orig_a, -2.0)
    block.load_state_dict({"proj_a.base_layer.weight": new_a, "proj_b.base_layer.weight": new_b})
    assert not has_bf16_shadow(block)
    assert torch.equal(block.proj_a.base_layer.weight.detach(), new_a)
    assert torch.equal(block.proj_b.base_layer.weight.detach(), new_b)


def test_restore_all_is_two_pass_peak_safe() -> None:
    torch.manual_seed(2)
    blocks = [_ToyTransformerBlock(), _ToyTransformerBlock()]
    events: list[str] = []
    for idx, blk in enumerate(blocks):
        assert offload_module_bf16_shadow(blk, (blk.proj_a.base_layer.weight, blk.proj_b.base_layer.weight))
        blk._idx = idx  # type: ignore[attr-defined]

    def _release_global() -> None:
        events.append("global")

    def _release_mod(mod: nn.Module, storages: tuple[torch.UntypedStorage, ...]) -> None:
        # All storages across all blocks must still be 0-byte during pass 1 (before any regrow).
        assert all(b.proj_a.base_layer.weight.untyped_storage().nbytes() == 0 for b in blocks)
        assert len(storages) == 2
        events.append(f"release_{mod._idx}")  # type: ignore[attr-defined]

    def _post_restore(mod: nn.Module) -> None:
        assert mod.proj_a.base_layer.weight.untyped_storage().nbytes() > 0
        events.append(f"restored_{mod._idx}")  # type: ignore[attr-defined]

    assert restore_all_bf16_shadows(
        blocks,
        release_packs_fn=_release_mod,
        release_global_fn=_release_global,
        post_restore_fn=_post_restore,
    )
    assert events == ["global", "release_0", "release_1", "restored_0", "restored_1"]
    assert all(not has_bf16_shadow(b) for b in blocks)
    assert not restore_module_bf16_shadow(blocks[0])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

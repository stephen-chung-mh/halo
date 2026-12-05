"""CPU contract checks for frozen host-embedding offload guards and SWA-FA recompute / local-first Tier-0 planning."""

from __future__ import annotations

import pytest
import torch.nn as nn

from halo.models.families.muse_glimmer import (
    TIER_ATTN_KEPT_DOWN_EXEMPT,
    TIER_FULL_SAVE,
    resolve_layer_tiers,
)
from halo.models.host_embedding import maybe_offload_frozen_embedding, restore_frozen_embedding


def test_host_embedding_skips_cpu_trainable_and_small_tables():
    small = nn.Embedding(1024, 32).requires_grad_(False)
    assert not maybe_offload_frozen_embedding(small)
    assert not restore_frozen_embedding(small)

    trainable = nn.Embedding(70000, 16)
    assert not maybe_offload_frozen_embedding(trainable)


def test_resolve_layer_tiers_swa_fa_recompute_and_prefer_local_tier0():
    layer_types = ["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(52)]
    kwargs = {
        "tokens": 32768,
        "hidden_size": 6656,
        "q_dim": 4096,
        "kv_dim": 256,
        "inter_dim": 19968,
        "n_q_heads": 32,
        "element_size": 2,
        "lora_rank": 64,
    }
    budget = 110 * 1024**3
    inv = frozenset(range(51))
    tiers_base = resolve_layer_tiers(52, layer_types, available_bytes=budget, invertible_post_mlp=inv, **kwargs)
    tiers_swa = resolve_layer_tiers(
        52,
        layer_types,
        available_bytes=budget,
        invertible_post_mlp=inv,
        swa_fa_recompute=True,
        prefer_local_tier0=True,
        **kwargs,
    )
    n_t0_base = tiers_base.count(TIER_FULL_SAVE)
    n_t0_swa = tiers_swa.count(TIER_FULL_SAVE)
    # Dropping 39x 260 MiB SWA attn_out+lse (~9.9 GiB) must unlock at least 3 additional Tier-0 layers.
    assert n_t0_swa >= n_t0_base + 3
    # Terminal layer L51 must be upgraded first, followed by SWA layers before earlier full-attention layers.
    assert tiers_swa[51] == TIER_FULL_SAVE
    assert tiers_swa[0] == TIER_FULL_SAVE
    assert tiers_swa[3] == TIER_ATTN_KEPT_DOWN_EXEMPT

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

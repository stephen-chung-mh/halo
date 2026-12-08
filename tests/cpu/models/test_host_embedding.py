"""CPU contract checks for frozen host-embedding offload guards and SWA-FA recompute / local-first Tier-0 planning."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.models.host_embedding import (
    _HOST_EMBED_ORIG_ATTR,
    _HOST_EMBED_STATE_ATTR,
    _lookup_staged_cpu_input_ids,
    _sync_hot_cache_if_needed,
    _weight_state_key,
    maybe_offload_frozen_embedding,
    restore_frozen_embedding,
    stage_cpu_input_ids,
)
from halo.models.remat_planner import (
    TIER_ATTN_KEPT_DOWN_EXEMPT,
    TIER_FULL_SAVE,
    resolve_layer_tiers,
)


def test_host_embedding_skips_cpu_trainable_and_small_tables():
    small = nn.Embedding(1024, 32).requires_grad_(False)
    assert not maybe_offload_frozen_embedding(small)
    assert not restore_frozen_embedding(small)

    trainable = nn.Embedding(70000, 16)
    assert not maybe_offload_frozen_embedding(trainable)


def test_host_embedding_hot_cache_refreshes_on_parent_load_state_dict_and_inplace_edits():
    """R18 contract: parent ``load_state_dict`` (default & assign=True), in-place edits, and dtype casts refresh hot cache."""

    class _Parent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(65536, 8, dtype=torch.bfloat16)
            self.emb.weight.requires_grad_(False)

    parent = _Parent()
    emb = parent.emb
    hot_k = 16
    hot_buf = emb.weight.data[:hot_k].detach().clone()
    state: dict = {
        "device": torch.device("cpu"),
        "hot_gpu": hot_buf,
        "hot_k": hot_k,
        "requested_hot_rows": hot_k,
        "pin_buf": None,
        "hidden_dim": 8,
        "dtype": torch.bfloat16,
        "post_norm": None,
        "weight_key": _weight_state_key(emb.weight),
        "dirty": False,
        "load_pre_hook": None,
    }

    def _on_pre(mod: nn.Module, *_args) -> None:
        st = getattr(mod, _HOST_EMBED_STATE_ATTR, None)
        if st is not None:
            st["dirty"] = True

    state["load_pre_hook"] = emb.register_load_state_dict_pre_hook(_on_pre)
    setattr(emb, _HOST_EMBED_STATE_ATTR, state)
    setattr(emb, _HOST_EMBED_ORIG_ATTR, emb.forward)

    # Steady-state hit: no dirty flag, same version/ptr/dtype/shape.
    assert _sync_hot_cache_if_needed(emb, state) is True
    assert torch.equal(state["hot_gpu"], emb.weight.data[:hot_k])

    # 1) Recursive parent.load_state_dict(assign=False) must dirty and refresh hot_gpu in place.
    sd_2x = {k: (v.clone() * 2.0) for k, v in parent.state_dict().items()}
    parent.load_state_dict(sd_2x)
    assert state["dirty"] is True
    assert _sync_hot_cache_if_needed(emb, state) is True
    assert state["dirty"] is False
    assert state["hot_gpu"] is hot_buf
    assert torch.equal(state["hot_gpu"], sd_2x["emb.weight"][:hot_k])

    # 2) Direct in-place mutation without load_state_dict must trigger version-counter refresh.
    with torch.no_grad():
        emb.weight.mul_(1.5)
    assert _sync_hot_cache_if_needed(emb, state) is True
    assert torch.equal(state["hot_gpu"], emb.weight.data[:hot_k])

    # 3) Parent load_state_dict(assign=True) with new dtype rebuilds hot_gpu and clears pin_buf.
    state["pin_buf"] = torch.empty((4, 8), dtype=torch.bfloat16)
    sd_fp32 = {"emb.weight": torch.randn((65536, 8), dtype=torch.float32)}
    parent.load_state_dict(sd_fp32, assign=True)
    assert _sync_hot_cache_if_needed(emb, state) is True
    assert state["hot_gpu"].dtype == torch.float32
    assert state["pin_buf"] is None
    assert torch.equal(state["hot_gpu"], sd_fp32["emb.weight"][:hot_k])

    # 4) Restoring cleans up the pre-hook without leaking handles.
    assert restore_frozen_embedding(emb) is True
    assert len(emb._load_state_dict_pre_hooks) == 0
    assert not hasattr(emb, _HOST_EMBED_STATE_ATTR)


def test_host_embedding_staged_cpu_input_ids_hit_and_invalidation():
    gpu_mock = torch.tensor([[1, 20000, 3], [4, 5, 30000]], dtype=torch.long)
    cpu_src = gpu_mock.clone()
    stage_cpu_input_ids(gpu_mock, cpu_src)
    hit = _lookup_staged_cpu_input_ids(gpu_mock)
    assert hit is not None
    assert torch.equal(hit, cpu_src.reshape(-1))
    # Shape/stride slice must miss.
    assert _lookup_staged_cpu_input_ids(gpu_mock[:, :-1]) is None
    # In-place mutation of staged CPU source must invalidate.
    cpu_src[0, 1] = 7
    assert _lookup_staged_cpu_input_ids(gpu_mock) is None
    # Re-stage and verify in-place mutation of target tensor invalidates.
    cpu_src2 = gpu_mock.clone()
    stage_cpu_input_ids(gpu_mock, cpu_src2)
    assert _lookup_staged_cpu_input_ids(gpu_mock) is not None
    gpu_mock[0, 0] = 99
    assert _lookup_staged_cpu_input_ids(gpu_mock) is None
    # Non-contiguous CPU source stages cleanly as a contiguous 1D view.
    nc_src = torch.arange(12, dtype=torch.long).view(3, 4).t()
    assert not nc_src.is_contiguous()
    tgt = nc_src.clone()
    stage_cpu_input_ids(tgt, nc_src)
    hit_nc = _lookup_staged_cpu_input_ids(tgt)
    assert hit_nc is not None and torch.equal(hit_nc, nc_src.contiguous().reshape(-1))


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

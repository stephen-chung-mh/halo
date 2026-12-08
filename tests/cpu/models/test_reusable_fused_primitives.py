#!/usr/bin/env python
"""Model-agnostic CPU tests for ``halo.models.direct_flash``, ``halo.models.remat_planner``, and
``halo.models.lora_cache`` on synthetic non-Muse-Glimmer 7-projection LoRA decoder layers."""

from __future__ import annotations

import os

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from halo.kernels.muse_glimmer import _select_1tok_qk_chunk, fused_swiglu_packed_bwd_with_out
from halo.models.direct_flash import (
    _adapt_flash_func,
    _DirectFlashAttn4,
    _layer_window_size,
    _want_fa4_bwd_pack_gqa,
)
from halo.models.lora_cache import (
    _clone_shared_packed_state_dict,
    _extract_lora_slot,
    _pack_frozen_group,
    _resolve_lora_cache,
    _sync_lora_caches,
)
from halo.models.remat_planner import (
    TIER_ATTN_KEPT_DOWN_EXEMPT,
    TIER_DOWN_EXEMPT_CKPT,
    TIER_FULL_CKPT,
    TIER_FULL_SAVE,
    _ForwardTransientArena,
    _prefix_liveness_workspace_bytes,
    resolve_layer_tiers,
    resolve_partial_resident_tiles,
    resolve_swa_fa_recompute_flags,
    resolve_x_mid_retention,
    used_tier_bytes,
)


class _GenericDecoderBlock(nn.Module):
    """Minimal 7-projection Qwen/Llama-style decoder block with GQA and SwiGLU dimensions."""

    def __init__(self, hidden: int = 128, q_dim: int = 128, kv_dim: int = 32, inter: int = 384) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, q_dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, hidden, bias=False)
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)


def test_direct_flash_window_and_adapter_contract():
    assert _layer_window_size(None, 4096) == (-1, -1)
    assert _layer_window_size(2048, 2048) == (-1, -1)
    assert _layer_window_size(2048, 4096) == (2047, 2047)

    seen: dict[str, object] = {}

    def _stub_flash(q, k, v, *, softmax_scale, causal, dropout_p, window_size):
        seen.update(
            softmax_scale=softmax_scale,
            causal=causal,
            dropout_p=dropout_p,
            window_size=window_size,
        )
        return q + 1.0, None

    adapted = _adapt_flash_func(_stub_flash)
    q = torch.zeros(1, 4, 2, 8)
    out = adapted(q, q, q, 0.25, (2047, 2047))
    assert torch.equal(out, torch.ones_like(q))
    assert seen == {"softmax_scale": 0.25, "causal": True, "dropout_p": 0.0, "window_size": (2047, 2047)}

    def _no_window_flash(q, k, v, *, softmax_scale, causal):
        return q

    adapted_no_win = _adapt_flash_func(_no_window_flash)
    assert torch.equal(adapted_no_win(q, q, q, 0.25, (-1, -1)), q)
    with pytest.raises(ValueError, match="window_size"):
        adapted_no_win(q, q, q, 0.25, (511, 511))


def test_direct_flash4_bwd_pack_gqa_swa_regime_dispatch(monkeypatch):
    monkeypatch.delenv("FLASH_ATTENTION_BWD_PACK_GQA", raising=False)
    monkeypatch.delenv("HALO_FA4_BWD_PACK_GQA_SWA", raising=False)
    q_big = torch.empty((1, 8192, 32, 1), dtype=torch.bfloat16)
    k_gqa = torch.empty((1, 8192, 2, 1), dtype=torch.bfloat16)
    k_mha = torch.empty((1, 8192, 32, 1), dtype=torch.bfloat16)
    q_small = torch.empty((1, 4096, 32, 1), dtype=torch.bfloat16)
    k_small = torch.empty((1, 4096, 2, 1), dtype=torch.bfloat16)
    # Small SWA window (w511) at 8k+ enables pack_gqa; full/small/MHA/deterministic stay off.
    assert _want_fa4_bwd_pack_gqa(q_big, k_gqa, (511, 511), False, sm_count=148) is True
    assert _want_fa4_bwd_pack_gqa(q_big, k_gqa, (-1, -1), False, sm_count=148) is False
    assert _want_fa4_bwd_pack_gqa(q_small, k_small, (511, 511), False, sm_count=148) is False
    assert _want_fa4_bwd_pack_gqa(q_big, k_mha, (511, 511), False, sm_count=148) is False
    assert _want_fa4_bwd_pack_gqa(q_big, k_gqa, (511, 511), True, sm_count=148) is False
    # Exact LPT wave-imbalance separation on W=2048 (Muse-Glimmer) & W=4096 (Mistral):
    # same 512 CTAs: 8192x4 (rho=1.023) -> True, 16384x2 (rho=1.228) -> False; 32768x2 (rho=1.042) -> True.
    assert (
        _want_fa4_bwd_pack_gqa(
            torch.empty((4, 8192, 32, 1)), torch.empty((4, 8192, 2, 1)), (2047, 2047), False, sm_count=148
        )
        is True
    )
    assert (
        _want_fa4_bwd_pack_gqa(
            torch.empty((2, 16384, 32, 1)), torch.empty((2, 16384, 2, 1)), (2047, 2047), False, sm_count=148
        )
        is False
    )
    assert (
        _want_fa4_bwd_pack_gqa(
            torch.empty((1, 16384, 32, 1)), torch.empty((1, 16384, 2, 1)), (2047, 2047), False, sm_count=148
        )
        is False
    )
    assert (
        _want_fa4_bwd_pack_gqa(
            torch.empty((2, 32768, 32, 1)), torch.empty((2, 32768, 2, 1)), (2047, 2047), False, sm_count=148
        )
        is True
    )
    assert (
        _want_fa4_bwd_pack_gqa(
            torch.empty((1, 16384, 32, 1)), torch.empty((1, 16384, 2, 1)), (4095, 4095), False, sm_count=148
        )
        is False
    )
    assert (
        _want_fa4_bwd_pack_gqa(
            torch.empty((1, 16384, 32, 1)), torch.empty((1, 16384, 8, 1)), (4095, 4095), False, sm_count=148
        )
        is True
    )
    # Explicit user env or opt-out switch disables automatic override.
    monkeypatch.setenv("HALO_FA4_BWD_PACK_GQA_SWA", "0")
    assert _want_fa4_bwd_pack_gqa(q_big, k_gqa, (511, 511), False) is False
    monkeypatch.delenv("HALO_FA4_BWD_PACK_GQA_SWA", raising=False)
    monkeypatch.setenv("FLASH_ATTENTION_BWD_PACK_GQA", "0")
    assert _want_fa4_bwd_pack_gqa(q_big, k_gqa, (511, 511), False) is False
    monkeypatch.delenv("FLASH_ATTENTION_BWD_PACK_GQA", raising=False)

    # _DirectFlashAttn4.backward sets FLASH_ATTENTION_BWD_PACK_GQA="1" during SWA call and always restores.
    observed: list[str | None] = []

    def _stub_fwd(q, k, v, *, softmax_scale, causal, window_size):
        return q, torch.zeros(1)

    def _stub_bwd(dout, q, k, v, out, lse, *, softmax_scale, causal, window_size, deterministic):
        observed.append(os.environ.get("FLASH_ATTENTION_BWD_PACK_GQA"))
        if window_size == (511, 0):
            raise RuntimeError("boom")
        return q, k, v

    adapter = _DirectFlashAttn4(_stub_fwd, _stub_bwd)
    adapter.backward(q_big, q_big, k_gqa, k_gqa, q_big, torch.zeros(1), 0.1, (511, 511))
    assert observed == ["1"]
    assert "FLASH_ATTENTION_BWD_PACK_GQA" not in os.environ
    adapter.backward(q_big, q_big, k_gqa, k_gqa, q_big, torch.zeros(1), 0.1, (-1, -1))
    assert observed == ["1", None]
    with pytest.raises(RuntimeError, match="boom"):
        adapter.backward(q_big, q_big, k_gqa, k_gqa, q_big, torch.zeros(1), 0.1, (511, 0))
    assert "FLASH_ATTENTION_BWD_PACK_GQA" not in os.environ


def test_remat_planner_budget_conservation_and_priority_on_generic_geometry():
    # Synthetic 12-layer hybrid decoder (8 sliding + 4 full attention), Qwen-like proportions.
    layer_types = ["full_attention" if (i + 1) % 3 == 0 else "sliding_attention" for i in range(12)]
    geom = {
        "tokens": 4096,
        "hidden_size": 4096,
        "q_dim": 4096,
        "kv_dim": 1024,
        "inter_dim": 14336,
        "n_q_heads": 32,
        "element_size": 2,
        "lora_rank": 32,
    }
    full_t0_bytes = used_tier_bytes([TIER_FULL_SAVE] * 12, layer_types, **geom)
    min_t3_bytes = used_tier_bytes([TIER_FULL_CKPT] * 12, layer_types, **geom)
    assert full_t0_bytes > min_t3_bytes > 0

    for frac in (0.05, 0.20, 0.45, 0.70, 1.0, 1.25):
        budget = int(full_t0_bytes * frac)
        tiers_eq = resolve_layer_tiers(12, layer_types, available_bytes=budget, swa_fa_recompute=False, **geom)
        used_eq = used_tier_bytes(tiers_eq, layer_types, swa_fa_recompute=False, **geom)
        tiers_swa = resolve_layer_tiers(12, layer_types, available_bytes=budget, swa_fa_recompute=True, **geom)
        used_swa = used_tier_bytes(tiers_swa, layer_types, swa_fa_recompute=True, **geom)
        if budget >= min_t3_bytes:
            assert used_eq <= budget
            assert used_swa <= budget
        # Under equal per-layer Tier-1 cost, full-attention layers must be upgraded before any sliding layer.
        full_t1 = sum(
            1 for i, t in enumerate(tiers_eq) if layer_types[i] == "full_attention" and t <= TIER_ATTN_KEPT_DOWN_EXEMPT
        )
        local_t1 = sum(
            1 for i, t in enumerate(tiers_eq) if layer_types[i] != "full_attention" and t <= TIER_ATTN_KEPT_DOWN_EXEMPT
        )
        if local_t1 > 0:
            assert full_t1 == 4
        # SWA FA recomputation saves per-layer bytes, so it never upgrades fewer layers to Tier <= 1.
        assert sum(t <= TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers_swa) >= sum(
            t <= TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers_eq
        )

    # Spare-headroom partial tiles & SWA restoration never exceed spare budget and stay strictly sorted.
    tiers_t1 = [TIER_ATTN_KEPT_DOWN_EXEMPT] * 12
    partial = resolve_partial_resident_tiles(
        tiers_t1, tokens=32768, tile_rows=8192, tile_bytes=100, spare_bytes=550, offload_session=None
    )
    assert sum(len(ts) for ts in partial) == 5
    assert all(ts == tuple(sorted(ts)) for ts in partial)

    swa_flags = resolve_swa_fa_recompute_flags(
        tiers_t1, layer_types, swa_fa_recompute=True, swa_attn_out_bytes=100, spare_bytes=350
    )
    # 8 sliding layers total -> 3 deepest restored to False, 5 remain True; 4 full layers are always False.
    assert sum(swa_flags) == 5
    assert not any(swa_flags[i] for i, lt in enumerate(layer_types) if lt == "full_attention")

    # Pareto Step 4 x_mid retention only activates on Tier-0 layers and stays within available_bytes.
    x_mid_flags = resolve_x_mid_retention(
        [TIER_FULL_SAVE] * 12,
        available_bytes=full_t0_bytes + 3 * geom["tokens"] * geom["hidden_size"] * 2,
        layer_types=layer_types,
        **geom,
    )
    assert sum(x_mid_flags) == 3

    # Verify _ForwardTransientArena works for non-Muse square Q == H geometry (gated_after_qkvg=True).
    arena = _ForwardTransientArena(
        tokens=64,
        hidden=128,
        q_cols=128,
        qkvg_cols=192,
        inter=384,
        sw_rows=32,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        gu_aug_cols=16,
        o_aug_cols=8,
    )
    assert arena.h2_aug.shape == (64, 144)
    assert arena.gated_aug.shape == (64, 136)
    assert arena.sw_buf.shape == (32, 384)
    assert TIER_DOWN_EXEMPT_CKPT == 2

    # Disjoint prefix-liveness workspace takes max(ce, attn_bwd, mlp_tile) rather than summing disjoint phases.
    ws_16k = _prefix_liveness_workspace_bytes(
        tokens=16384, hidden_size=4096, q_dim=4096, kv_dim=1024, inter_dim=14336, vocab_size=152064, element_size=2
    )
    ws_32k = _prefix_liveness_workspace_bytes(
        tokens=32768, hidden_size=4096, q_dim=4096, kv_dim=1024, inter_dim=14336, vocab_size=152064, element_size=2
    )
    attn_32k = 32768 * (5 * 4096 + 2 * 1024) * 2
    mlp_32k = 8192 * 3 * 14336 * 2 + 2 * 32768 * 4096 * 2
    assert ws_32k >= ws_16k > 0
    assert ws_32k >= max(attn_32k, mlp_32k)
    assert ws_32k < attn_32k + mlp_32k


@pytest.mark.parametrize("adapter_dtype", [torch.bfloat16, torch.float32])
def test_lora_cache_packing_sync_and_state_dict_clone_on_generic_block(adapter_dtype):
    torch.manual_seed(7)
    base = _GenericDecoderBlock(hidden=64, q_dim=64, kv_dim=16, inter=128).to(torch.bfloat16)
    cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    peft_mod = get_peft_model(base, cfg)
    if adapter_dtype == torch.bfloat16:
        peft_mod = peft_mod.to(torch.bfloat16)
    blk = peft_mod.base_model.model
    with torch.no_grad():
        for name, p in blk.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.1)

    projs = (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_proj, blk.gate_proj, blk.up_proj, blk.down_proj)
    extracted = [_extract_lora_slot(p) for p in projs]
    assert all(item is not None for item in extracted)
    (q_b, lq), (k_b, lk), (v_b, lv), (o_b, lo), (g_b, lg), (u_b, lu), (_d_b, ld) = extracted

    # Pack gate+up and o with bordered W_aug columns, sync LoRA cache, and verify exact scaled borders.
    w_gu, w_gu_aug = _pack_frozen_group((g_b, u_b), augment_cols=16)
    w_o, w_o_aug = _pack_frozen_group((o_b,), augment_cols=8)
    assert w_gu_aug is not None and w_o_aug is not None
    assert w_gu.shape == (256, 64) and w_gu_aug.shape == (256, 80)
    assert w_o.shape == (64, 64) and w_o_aug.shape == (64, 72)

    cache = _resolve_lora_cache(
        blk, (lq, lk, lv, lo, lg, lu, ld), torch.bfloat16, w_gu_aug=w_gu_aug, w_o_aug=w_o_aug, inter_dim=128, q_dim=64
    )
    assert len(cache.dsts) == (0 if adapter_dtype == torch.bfloat16 else 14)
    _sync_lora_caches((cache,))

    torch.testing.assert_close(cache.a_qkv_cat[:8], lq.a.detach().to(torch.bfloat16))
    torch.testing.assert_close(cache.a_gu_cat[8:], lu.a.detach().to(torch.bfloat16))
    torch.testing.assert_close(w_gu_aug[:128, 64:72], lg.b.detach().to(torch.bfloat16) * lg.scaling)
    torch.testing.assert_close(w_gu_aug[128:, 72:80], lu.b.detach().to(torch.bfloat16) * lu.scaling)
    torch.testing.assert_close(w_o_aug[:, 64:72], lo.b.detach().to(torch.bfloat16) * lo.scaling)
    assert cache.b_gu_scaled_view is not None
    torch.testing.assert_close(cache.b_gu_scaled_view[0], lg.b.detach().to(torch.bfloat16) * lg.scaling)
    torch.testing.assert_close(cache.b_gu_scaled_view[1], lu.b.detach().to(torch.bfloat16) * lu.scaling)

    # Verify optimizer-step mutation invalidates cache cleanly and resyncs updated weights.
    with torch.no_grad():
        lo.b.add_(0.25)
    _sync_lora_caches((cache,))
    torch.testing.assert_close(w_o_aug[:, 64:72], lo.b.detach().to(torch.bfloat16) * lo.scaling)

    # Verify _clone_shared_packed_state_dict makes strided/shared packed tensors contiguous & storage-disjoint.
    blk._register_state_dict_hook(_clone_shared_packed_state_dict)
    sd = blk.state_dict()
    ptrs = [v.untyped_storage().data_ptr() for v in sd.values() if torch.is_tensor(v)]
    assert all(v.is_contiguous() for v in sd.values() if torch.is_tensor(v))
    assert len(ptrs) == len(set(ptrs))


def test_swiglu_bwd_row_amax_and_empty_rows():
    torch.manual_seed(42)
    gu = torch.randn((5, 32), dtype=torch.bfloat16)
    dy = torch.randn((5, 16), dtype=torch.bfloat16)
    amax = torch.full((5,), -1, dtype=torch.int32)
    dgu = fused_swiglu_packed_bwd_with_out(gu, dy.clone(), write_swiglu_inplace=True, row_amax_out=amax)
    expected = dgu.abs().amax(dim=-1).float().view(torch.int32)
    assert torch.equal(amax, expected)

    # R14 empty-row fast path
    amax0 = torch.empty((0,), dtype=torch.int32)
    dgu0 = fused_swiglu_packed_bwd_with_out(
        torch.empty((0, 32), dtype=torch.bfloat16),
        torch.empty((0, 16), dtype=torch.bfloat16),
        row_amax_out=amax0,
    )
    assert dgu0.shape == (0, 32)
    assert _select_1tok_qk_chunk(32, torch.device("cpu"), 4096, is_bwd=True) == (32, 8)
    assert _select_1tok_qk_chunk(32, torch.device("cpu"), 4096, is_bwd=False, force_chunk=4) == (4, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

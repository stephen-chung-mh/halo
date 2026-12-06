"""CPU contract checks for sub-layer partial-tile resident MLP planning and exact Tier-1 gradient parity."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.lora_epilogues import (
    b128_int8_packed_tile_bytes,
    fused_b128_swiglu_packed_bwd_with_out,
    fused_glu_fwd_and_quant_b128,
)
from halo.kernels.muse_glimmer import fused_swiglu_packed_bwd_with_out
from halo.models.activation_offload import PinnedTileOffloadPool, TileOffloadSession
from halo.models.families.muse_glimmer import (
    _bind_layer,
    _MuseGlimmerFusedLayerFn,
)
from halo.models.lora_cache import _sync_lora_caches
from halo.models.remat_planner import (
    TIER_ATTN_KEPT_DOWN_EXEMPT,
    TIER_FULL_SAVE,
    resolve_layer_tiers,
    resolve_partial_resident_tiles,
    resolve_swa_fa_recompute_flags,
    used_tier_bytes,
)
from tests.cpu.models.test_muse_glimmer_fused_layer import _build_peft_tiny_model, _reference_attn_callable


def test_resolve_partial_resident_tiles_covers_uncovered_replayed_tiles():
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
    budget = 114 * 1024**3
    inv = frozenset(range(51))
    tiers = resolve_layer_tiers(
        52,
        layer_types,
        available_bytes=budget,
        invertible_post_mlp=inv,
        swa_fa_recompute=True,
        max_tier0=0,
        **kwargs,
    )
    assert all(t == TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers)
    used = used_tier_bytes(tiers, layer_types, invertible_post_mlp=inv, swa_fa_recompute=True, **kwargs)
    tile_bytes = 8192 * 2 * 19968 * 2
    spare = budget - used
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    session = TileOffloadSession(
        pool,
        list(range(52)),
        tokens=32768,
        tile_rows=8192,
        cols=2 * 19968,
        dtype=torch.bfloat16,
        keep_terminal_tiles=True,
        host_tail_only=True,
        pair_forward_tiles=True,
        three_tile_layers=frozenset(i for i in range(52) if layer_types[i] == "full_attention"),
    )
    assigned = resolve_partial_resident_tiles(
        tiers,
        tokens=32768,
        tile_rows=8192,
        tile_bytes=tile_bytes,
        spare_bytes=spare,
        offload_session=session,
    )
    total_assigned = sum(len(ts) for ts in assigned)
    total_replayed = sum(sum(session.replays_tile(ti, li) for ti in range(4)) for li in range(52))
    assert total_assigned == min(spare // tile_bytes, total_replayed)
    assert total_assigned >= 55
    for li, ts in enumerate(assigned):
        for ti in ts:
            assert session.replays_tile(ti, li)


def test_partial_resident_tiles_match_full_save_gradients_on_cpu():
    model = _build_peft_tiny_model(lora_dropout=0.1)
    layer = model.base_model.model.model.language_model.layers[3]
    hidden = model.config.text_config.hidden_size
    torch.manual_seed(17)
    x = torch.randn(1, 24, hidden, requires_grad=True)
    cotangent = torch.randn_like(x)
    seeds = (11, 11, 11, 22, 33, 33, 44)
    binding = _bind_layer(layer, x.dtype)
    assert binding is not None
    _sync_lora_caches((binding.lora_cache,))

    def _run(tier: int, res_tiles: tuple[int, ...]):
        layer.zero_grad(set_to_none=True)
        x_in = x.detach().clone().requires_grad_(True)
        out = _MuseGlimmerFusedLayerFn.apply(
            x_in,
            binding.lora_q.a, binding.lora_q.b,
            binding.lora_k.a, binding.lora_k.b,
            binding.lora_v.a, binding.lora_v.b,
            binding.lora_o.a, binding.lora_o.b,
            binding.lora_g.a, binding.lora_g.b,
            binding.lora_u.a, binding.lora_u.b,
            binding.lora_d.a, binding.lora_d.b,
            None,
            None,
            binding,
            _reference_attn_callable,
            tier,
            8,
            seeds,
            None,
            3,
            False,
            False,
            None,
            False,
            res_tiles,
        )
        out.backward(cotangent)
        grads = {n: p.grad.clone() for n, p in layer.named_parameters() if p.requires_grad}
        return out.detach().clone(), x_in.grad.clone(), grads

    out_ref, dx_ref, g_ref = _run(TIER_FULL_SAVE, ())
    out_t1, dx_t1, g_t1 = _run(TIER_ATTN_KEPT_DOWN_EXEMPT, ())
    out_part, dx_part, g_part = _run(TIER_ATTN_KEPT_DOWN_EXEMPT, (0, 2))
    torch.testing.assert_close(out_part, out_t1, atol=0.0, rtol=0.0)
    torch.testing.assert_close(dx_part, dx_t1, atol=0.0, rtol=0.0)
    for name in g_t1:
        torch.testing.assert_close(g_part[name], g_t1[name], atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_part, out_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dx_part, dx_ref, atol=1e-4, rtol=1e-4)
    for name in g_ref:
        torch.testing.assert_close(g_part[name], g_ref[name], atol=1e-4, rtol=1e-4)


def test_swa_host_first_early_prefetch_and_retain_graph_inplace_safety():
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    session = TileOffloadSession(
        pool,
        [1, 0],
        tokens=16,
        tile_rows=4,
        cols=4,
        dtype=torch.float32,
        pair_forward_tiles=True,
        three_tile_layers=frozenset({1}),
        swa_host_first=True,
        max_host_bytes=5 * 4 * 4 * 4,
    )
    assert not session.replays_tile(0, 0) and not session.replays_tile(1, 0)
    assert session.replays_tile(2, 0) and session.replays_tile(3, 0)
    for li in (0, 1):
        for ti in session.forward_tiles(li):
            if ti == 2:
                continue
            session.acquire_fwd_slot(li, ti, 4).fill_(10 * li + ti)
            session.commit_fwd_tile(li, ti, 4)
    session.start_backward_prefetch()
    assert session._slot_keys == [(1, 0), (1, 1), None]
    assert torch.all(session.acquire_bwd_tile(1, 0, 4) == 10)
    session.release_bwd_tile(1, 0, next_slot_free=True)
    assert session._slot_keys == [(0, 0), (1, 1), (1, 3)]
    assert torch.all(session.acquire_bwd_tile(1, 1, 4) == 11)
    session.release_bwd_tile(1, 1, next_slot_free=False)
    assert session._slot_keys == [(0, 0), (1, 1), (1, 3)]
    session.prefetch_after_resident_tile(1, 2)
    assert session._slot_keys[0] == (0, 0)
    terminal = session.acquire_bwd_tile(1, 3, 4)
    assert terminal.data_ptr() == pool._gpu_extra_slot.data_ptr() and torch.all(terminal == 13)
    session.release_bwd_tile(1, 3, next_slot_free=False)
    assert session._slot_keys[1] == (0, 1)
    assert torch.all(session.acquire_bwd_tile(0, 0, 4) == 0)
    assert torch.all(session.acquire_bwd_tile(0, 1, 4) == 1)
    session.release_all()

    # Verify retain_graph=True preserves saved gate_up and partial resident tiles across two distinct backward passes.
    model = _build_peft_tiny_model(lora_dropout=0.1)
    layer = model.base_model.model.model.language_model.layers[3]
    hidden = model.config.text_config.hidden_size
    torch.manual_seed(29)
    x = torch.randn(1, 24, hidden, requires_grad=True)
    cotangents = (torch.randn_like(x), torch.randn_like(x))
    seeds = (7, 7, 7, 13, 19, 19, 23)
    binding = _bind_layer(layer, x.dtype)
    assert binding is not None
    _sync_lora_caches((binding.lora_cache,))
    params = tuple(p for p in layer.parameters() if p.requires_grad)

    for tier, res_tiles in ((TIER_FULL_SAVE, ()), (TIER_ATTN_KEPT_DOWN_EXEMPT, (0, 2))):
        x_in = x.detach().clone().requires_grad_(True)
        out = _MuseGlimmerFusedLayerFn.apply(
            x_in,
            binding.lora_q.a, binding.lora_q.b,
            binding.lora_k.a, binding.lora_k.b,
            binding.lora_v.a, binding.lora_v.b,
            binding.lora_o.a, binding.lora_o.b,
            binding.lora_g.a, binding.lora_g.b,
            binding.lora_u.a, binding.lora_u.b,
            binding.lora_d.a, binding.lora_d.b,
            None, None, binding, _reference_attn_callable,
            tier, 8, seeds, None, 3, False, False, None, False, res_tiles,
        )
        g0 = torch.autograd.grad(out, (x_in, *params), cotangents[0], retain_graph=True)
        g1 = torch.autograd.grad(out, (x_in, *params), cotangents[1], retain_graph=False)
        # Re-run fresh with cotangents[1] alone to confirm retain_graph=True did not mutate gate_up/res_tiles.
        x_fresh = x.detach().clone().requires_grad_(True)
        out_fresh = _MuseGlimmerFusedLayerFn.apply(
            x_fresh,
            binding.lora_q.a, binding.lora_q.b,
            binding.lora_k.a, binding.lora_k.b,
            binding.lora_v.a, binding.lora_v.b,
            binding.lora_o.a, binding.lora_o.b,
            binding.lora_g.a, binding.lora_g.b,
            binding.lora_u.a, binding.lora_u.b,
            binding.lora_d.a, binding.lora_d.b,
            None, None, binding, _reference_attn_callable,
            tier, 8, seeds, None, 3, False, False, None, False, res_tiles,
        )
        g1_ref = torch.autograd.grad(out_fresh, (x_fresh, *params), cotangents[1], retain_graph=False)
        assert len(g0) == len(g1) == len(g1_ref)
        for a, b in zip(g1, g1_ref, strict=True):
            torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)


def test_b128_int8_swiglu_codec_exact_forward_and_tight_backward():
    rows, inter = 13, 256
    assert b128_int8_packed_tile_bytes(rows, inter) == rows * (2 * inter + 2 * (inter // 128) * 4)
    torch.manual_seed(31)
    gu = torch.randn(rows, 2 * inter, dtype=torch.bfloat16)
    gu[0].zero_()
    dsw = torch.randn(rows, inter, dtype=torch.bfloat16)

    sw_q, packed = fused_glu_fwd_and_quant_b128(gu)
    sw_ref = (gu[:, :inter].float() * torch.sigmoid(gu[:, :inter].float()) * gu[:, inter:].float()).to(torch.bfloat16)
    assert packed.dtype == torch.uint8
    assert packed.numel() == b128_int8_packed_tile_bytes(rows, inter)
    torch.testing.assert_close(sw_q, sw_ref, atol=0.0, rtol=0.0)

    packed_before = packed.clone()
    dsw_q = dsw.clone()
    dsw_ref = dsw.clone()
    dgu_q = fused_b128_swiglu_packed_bwd_with_out(packed, dsw_q, drop_p=0.1, drop_seed=41, base_row=16)
    dgu_ref = fused_swiglu_packed_bwd_with_out(gu, dsw_ref, drop_p=0.1, drop_seed=41, base_row=16)

    assert torch.equal(packed, packed_before)
    assert torch.isfinite(dgu_q).all() and torch.isfinite(dsw_q).all()
    assert torch.equal(dgu_q[0], torch.zeros_like(dgu_q[0]))
    dgu_rel = float((dgu_q.float() - dgu_ref.float()).norm() / dgu_ref.float().norm())
    sw_rel = float((dsw_q.float() - dsw_ref.float()).norm() / dsw_ref.float().norm())
    assert dgu_rel < 0.015
    assert sw_rel < 0.015


def test_b128_int8_planner_eliminates_32k_replays_and_restores_swa_outputs():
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
    budget = int(111.1 * 1024**3)
    inv = frozenset(range(51))
    tiers = resolve_layer_tiers(
        52,
        layer_types,
        available_bytes=budget,
        invertible_post_mlp=inv,
        swa_fa_recompute=True,
        max_tier0=0,
        **kwargs,
    )
    used_base = used_tier_bytes(tiers, layer_types, invertible_post_mlp=inv, swa_fa_recompute=True, **kwargs)
    spare = budget - used_base
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    session = TileOffloadSession(
        pool,
        list(range(52)),
        tokens=32768,
        tile_rows=8192,
        cols=2 * 19968,
        dtype=torch.bfloat16,
        keep_terminal_tiles=True,
        host_tail_only=True,
        pair_forward_tiles=True,
        three_tile_layers=frozenset(i for i in range(52) if layer_types[i] == "full_attention"),
        swa_host_first=True,
    )
    raw_bytes = 8192 * 2 * 19968 * 2
    int8_bytes = b128_int8_packed_tile_bytes(8192, 19968)
    total_replayed = sum(sum(session.replays_tile(ti, li) for ti in range(4)) for li in range(52))
    assert total_replayed == 91
    assert spare < total_replayed * raw_bytes

    assigned = resolve_partial_resident_tiles(
        tiers,
        tokens=32768,
        tile_rows=8192,
        tile_bytes=int8_bytes,
        spare_bytes=spare,
        offload_session=session,
    )
    assert sum(len(ts) for ts in assigned) == total_replayed
    leftover = spare - total_replayed * int8_bytes
    swa_cost = 32768 * 4096 * 2 + 4 * 32768 * 32
    swa_flags = resolve_swa_fa_recompute_flags(
        tiers,
        layer_types,
        swa_fa_recompute=True,
        swa_attn_out_bytes=swa_cost,
        spare_bytes=leftover,
    )
    n_restored = 39 - sum(swa_flags)
    assert n_restored >= 28
    assert not any(swa_flags[i] for i in range(52) if layer_types[i] == "full_attention")
    assert used_base + total_replayed * int8_bytes + n_restored * swa_cost <= budget


def test_int8_partial_resident_layer_forward_exact_and_retain_graph_safe():
    model = _build_peft_tiny_model(lora_dropout=0.1)
    layer = model.base_model.model.model.language_model.layers[3]
    hidden = model.config.text_config.hidden_size
    torch.manual_seed(37)
    x = torch.randn(1, 24, hidden, requires_grad=True)
    cotangents = (torch.randn_like(x), torch.randn_like(x))
    seeds = (11, 11, 11, 22, 33, 33, 44)
    binding = _bind_layer(layer, x.dtype)
    assert binding is not None
    _sync_lora_caches((binding.lora_cache,))
    params = tuple(p for p in layer.parameters() if p.requires_grad)

    def _apply(x_in: torch.Tensor, use_int8: bool) -> torch.Tensor:
        return _MuseGlimmerFusedLayerFn.apply(
            x_in,
            binding.lora_q.a, binding.lora_q.b,
            binding.lora_k.a, binding.lora_k.b,
            binding.lora_v.a, binding.lora_v.b,
            binding.lora_o.a, binding.lora_o.b,
            binding.lora_g.a, binding.lora_g.b,
            binding.lora_u.a, binding.lora_u.b,
            binding.lora_d.a, binding.lora_d.b,
            None, None, binding, _reference_attn_callable,
            TIER_ATTN_KEPT_DOWN_EXEMPT, 8, seeds, None, 3, False, False, None, False, (0, 2), use_int8,
        )

    x_bf = x.detach().clone().requires_grad_(True)
    out_bf = _apply(x_bf, False)
    g_bf = torch.autograd.grad(out_bf, (x_bf, *params), cotangents[0], retain_graph=False)

    x_q = x.detach().clone().requires_grad_(True)
    out_q = _apply(x_q, True)
    torch.testing.assert_close(out_q, out_bf, atol=1e-5, rtol=1e-5)
    g_q0 = torch.autograd.grad(out_q, (x_q, *params), cotangents[0], retain_graph=True)
    g_q1 = torch.autograd.grad(out_q, (x_q, *params), cotangents[1], retain_graph=False)

    for a, b in zip(g_q0, g_bf, strict=True):
        if b.norm().item() > 1e-6:
            assert float((a - b).norm() / b.norm()) < 0.02

    x_fresh = x.detach().clone().requires_grad_(True)
    out_fresh = _apply(x_fresh, True)
    g_q1_ref = torch.autograd.grad(out_fresh, (x_fresh, *params), cotangents[1], retain_graph=False)
    for a, b in zip(g_q1, g_q1_ref, strict=True):
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""CPU contract checks for sub-layer partial-tile resident MLP planning and exact Tier-1 gradient parity."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.lora_epilogues import (
    b32_int4_packed_row_bytes,
    b32_int4_packed_tile_bytes,
    b128_int8_packed_row_bytes,
    b128_int8_packed_tile_bytes,
    fused_b32_int4_swiglu_packed_bwd_with_out,
    fused_b128_swiglu_packed_bwd_with_out,
    fused_glu_fwd_and_quant_b32_int4,
    fused_glu_fwd_and_quant_b128,
    fused_lora_b_swiglu_quant_b32_int4,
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
    mlp_tile_tokens_pref,
    resolve_adaptive_mlp_tile_tokens,
    resolve_layer_tiers,
    resolve_mixed_int8_tier0_cap,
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
            binding.lora_q.a,
            binding.lora_q.b,
            binding.lora_k.a,
            binding.lora_k.b,
            binding.lora_v.a,
            binding.lora_v.b,
            binding.lora_o.a,
            binding.lora_o.b,
            binding.lora_g.a,
            binding.lora_g.b,
            binding.lora_u.a,
            binding.lora_u.b,
            binding.lora_d.a,
            binding.lora_d.b,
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
            binding.lora_q.a,
            binding.lora_q.b,
            binding.lora_k.a,
            binding.lora_k.b,
            binding.lora_v.a,
            binding.lora_v.b,
            binding.lora_o.a,
            binding.lora_o.b,
            binding.lora_g.a,
            binding.lora_g.b,
            binding.lora_u.a,
            binding.lora_u.b,
            binding.lora_d.a,
            binding.lora_d.b,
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
        g0 = torch.autograd.grad(out, (x_in, *params), cotangents[0], retain_graph=True)
        g1 = torch.autograd.grad(out, (x_in, *params), cotangents[1], retain_graph=False)
        # Re-run fresh with cotangents[1] alone to confirm retain_graph=True did not mutate gate_up/res_tiles.
        x_fresh = x.detach().clone().requires_grad_(True)
        out_fresh = _MuseGlimmerFusedLayerFn.apply(
            x_fresh,
            binding.lora_q.a,
            binding.lora_q.b,
            binding.lora_k.a,
            binding.lora_k.b,
            binding.lora_v.a,
            binding.lora_v.b,
            binding.lora_o.a,
            binding.lora_o.b,
            binding.lora_g.a,
            binding.lora_g.b,
            binding.lora_u.a,
            binding.lora_u.b,
            binding.lora_d.a,
            binding.lora_d.b,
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

    sw_amax = torch.full((rows,), -1, dtype=torch.int32)
    sw_q, packed = fused_glu_fwd_and_quant_b128(gu, row_amax_out=sw_amax)
    sw_ref = (gu[:, :inter].float() * torch.sigmoid(gu[:, :inter].float()) * gu[:, inter:].float()).to(torch.bfloat16)
    assert packed.dtype == torch.uint8
    assert packed.numel() == b128_int8_packed_tile_bytes(rows, inter)
    torch.testing.assert_close(sw_q, sw_ref, atol=0.0, rtol=0.0)
    assert torch.equal(sw_amax, sw_q.abs().amax(dim=-1).float().view(torch.int32))
    assert int(sw_amax[0].item()) == 0

    packed_before = packed.clone()
    dsw_q = dsw.clone()
    dsw_ref = dsw.clone()
    dgu_amax = torch.full((rows,), -1, dtype=torch.int32)
    dgu_q = fused_b128_swiglu_packed_bwd_with_out(
        packed, dsw_q, drop_p=0.1, drop_seed=41, base_row=16, row_amax_out=dgu_amax
    )
    dgu_ref = fused_swiglu_packed_bwd_with_out(gu, dsw_ref, drop_p=0.1, drop_seed=41, base_row=16)

    assert torch.equal(packed, packed_before)
    assert torch.isfinite(dgu_q).all() and torch.isfinite(dsw_q).all()
    assert torch.equal(dgu_q[0], torch.zeros_like(dgu_q[0]))
    assert torch.equal(dgu_amax, dgu_q.abs().amax(dim=-1).float().view(torch.int32))
    assert int(dgu_amax[0].item()) == 0
    dgu_rel = float((dgu_q.float() - dgu_ref.float()).norm() / dgu_ref.float().norm())
    sw_rel = float((dsw_q.float() - dsw_ref.float()).norm() / dsw_ref.float().norm())
    assert dgu_rel < 0.015
    assert sw_rel < 0.015

    # Rule 3(b) R14: empty-row inputs must fast-return without launching zero-grid kernels.
    empty_amax = torch.empty((0,), dtype=torch.int32)
    empty_sw, empty_packed = fused_glu_fwd_and_quant_b128(
        torch.empty((0, 2 * inter), dtype=torch.bfloat16), row_amax_out=empty_amax
    )
    assert empty_sw.shape == (0, inter) and empty_packed.shape == (0, b128_int8_packed_tile_bytes(1, inter))
    empty_dgu = fused_b128_swiglu_packed_bwd_with_out(
        empty_packed, torch.empty((0, inter), dtype=torch.bfloat16), row_amax_out=empty_amax
    )
    assert empty_dgu.shape == (0, 2 * inter)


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
            binding.lora_q.a,
            binding.lora_q.b,
            binding.lora_k.a,
            binding.lora_k.b,
            binding.lora_v.a,
            binding.lora_v.b,
            binding.lora_o.a,
            binding.lora_o.b,
            binding.lora_g.a,
            binding.lora_g.b,
            binding.lora_u.a,
            binding.lora_u.b,
            binding.lora_d.a,
            binding.lora_d.b,
            None,
            None,
            binding,
            _reference_attn_callable,
            TIER_ATTN_KEPT_DOWN_EXEMPT,
            8,
            seeds,
            None,
            3,
            False,
            False,
            None,
            False,
            (0, 2),
            use_int8,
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


def test_b128_int8_packed_out_row_slicing_and_host_offload_layer():
    rows_max, sub_rows, inter = 8, 5, 256
    row_bytes = b128_int8_packed_row_bytes(inter)
    assert row_bytes * rows_max == b128_int8_packed_tile_bytes(rows_max, inter)
    torch.manual_seed(53)
    gu = torch.randn(sub_rows, 2 * inter, dtype=torch.bfloat16)
    dsw = torch.randn(sub_rows, inter, dtype=torch.bfloat16)
    stage = torch.empty((rows_max, row_bytes), dtype=torch.uint8)
    sw_direct, packed_direct = fused_glu_fwd_and_quant_b128(gu)
    sw_staged, packed_staged = fused_glu_fwd_and_quant_b128(gu, packed_out=stage[:sub_rows])
    assert packed_staged.data_ptr() == stage.data_ptr()
    assert torch.equal(sw_direct, sw_staged)
    assert torch.equal(packed_direct, packed_staged)
    dsw_a, dsw_b = dsw.clone(), dsw.clone()
    dgu_a = fused_b128_swiglu_packed_bwd_with_out(packed_direct, dsw_a)
    dgu_b = fused_b128_swiglu_packed_bwd_with_out(stage[:sub_rows], dsw_b)
    assert torch.equal(dgu_a, dgu_b) and torch.equal(dsw_a, dsw_b)

    # Full layer end-to-end with 2-tile INT8 host offload + 1 resident INT8 tile + 1 replayed tile.
    model = _build_peft_tiny_model(lora_dropout=0.05)
    layer = model.base_model.model.model.language_model.layers[3]
    hidden = model.config.text_config.hidden_size
    inter_dim = model.config.text_config.intermediate_size
    torch.manual_seed(59)
    x = torch.randn(1, 30, hidden, requires_grad=True)
    cotangent = torch.randn_like(x)
    seeds = (11, 11, 11, 22, 33, 33, 44)
    binding = _bind_layer(layer, x.dtype)
    assert binding is not None
    _sync_lora_caches((binding.lora_cache,))
    params = tuple(p for p in layer.parameters() if p.requires_grad)

    x_ref = x.detach().clone().requires_grad_(True)
    out_ref = _MuseGlimmerFusedLayerFn.apply(
        x_ref,
        binding.lora_q.a,
        binding.lora_q.b,
        binding.lora_k.a,
        binding.lora_k.b,
        binding.lora_v.a,
        binding.lora_v.b,
        binding.lora_o.a,
        binding.lora_o.b,
        binding.lora_g.a,
        binding.lora_g.b,
        binding.lora_u.a,
        binding.lora_u.b,
        binding.lora_d.a,
        binding.lora_d.b,
        None,
        None,
        binding,
        _reference_attn_callable,
        TIER_ATTN_KEPT_DOWN_EXEMPT,
        8,
        seeds,
        None,
        3,
        False,
        False,
        None,
        False,
        (),
        False,
    )
    g_ref = torch.autograd.grad(out_ref, (x_ref, *params), cotangent, retain_graph=False)

    pool = PinnedTileOffloadPool(torch.device("cpu"))
    session = TileOffloadSession(
        pool,
        [3],
        tokens=30,
        tile_rows=8,
        cols=b128_int8_packed_row_bytes(inter_dim),
        dtype=torch.uint8,
        host_first_two_tiles=True,
        max_host_bytes=1 << 20,
    )
    x_off = x.detach().clone().requires_grad_(True)
    out_off = _MuseGlimmerFusedLayerFn.apply(
        x_off,
        binding.lora_q.a,
        binding.lora_q.b,
        binding.lora_k.a,
        binding.lora_k.b,
        binding.lora_v.a,
        binding.lora_v.b,
        binding.lora_o.a,
        binding.lora_o.b,
        binding.lora_g.a,
        binding.lora_g.b,
        binding.lora_u.a,
        binding.lora_u.b,
        binding.lora_d.a,
        binding.lora_d.b,
        None,
        None,
        binding,
        _reference_attn_callable,
        TIER_ATTN_KEPT_DOWN_EXEMPT,
        8,
        seeds,
        session,
        3,
        False,
        False,
        None,
        False,
        (2,),
        True,
    )
    session.start_backward_prefetch()
    g_off = torch.autograd.grad(out_off, (x_off, *params), cotangent, retain_graph=False)
    session.release_all()
    assert not pool._stage_in_use
    torch.testing.assert_close(out_off, out_ref, atol=1e-5, rtol=1e-5)
    for a, b in zip(g_off, g_ref, strict=True):
        if b.norm().item() > 1e-6:
            assert float((a - b).norm() / b.norm()) < 0.02

    # Also verify full-coverage 2-host + 2-resident INT8 (triggers fused backward h2_already_dropped=True path).
    session_all = TileOffloadSession(
        pool,
        [3],
        tokens=30,
        tile_rows=8,
        cols=b128_int8_packed_row_bytes(inter_dim),
        dtype=torch.uint8,
        host_first_two_tiles=True,
        max_host_bytes=1 << 20,
    )
    x_all = x.detach().clone().requires_grad_(True)
    out_all = _MuseGlimmerFusedLayerFn.apply(
        x_all,
        binding.lora_q.a,
        binding.lora_q.b,
        binding.lora_k.a,
        binding.lora_k.b,
        binding.lora_v.a,
        binding.lora_v.b,
        binding.lora_o.a,
        binding.lora_o.b,
        binding.lora_g.a,
        binding.lora_g.b,
        binding.lora_u.a,
        binding.lora_u.b,
        binding.lora_d.a,
        binding.lora_d.b,
        None,
        None,
        binding,
        _reference_attn_callable,
        TIER_ATTN_KEPT_DOWN_EXEMPT,
        8,
        seeds,
        session_all,
        3,
        False,
        False,
        None,
        False,
        (2, 3),
        True,
    )
    session_all.start_backward_prefetch()
    g_all = torch.autograd.grad(out_all, (x_all, *params), cotangent, retain_graph=False)
    session_all.release_all()
    assert not pool._stage_in_use
    torch.testing.assert_close(out_all, out_ref, atol=1e-5, rtol=1e-5)
    for a, b in zip(g_all, g_ref, strict=True):
        if b.norm().item() > 1e-6:
            assert float((a - b).norm() / b.norm()) < 0.02

    # Exact (non-INT8) full-tile coverage proves fused h2_already_dropped=True matches exact reference gradients.
    x_exact = x.detach().clone().requires_grad_(True)
    out_exact = _MuseGlimmerFusedLayerFn.apply(
        x_exact,
        binding.lora_q.a,
        binding.lora_q.b,
        binding.lora_k.a,
        binding.lora_k.b,
        binding.lora_v.a,
        binding.lora_v.b,
        binding.lora_o.a,
        binding.lora_o.b,
        binding.lora_g.a,
        binding.lora_g.b,
        binding.lora_u.a,
        binding.lora_u.b,
        binding.lora_d.a,
        binding.lora_d.b,
        None,
        None,
        binding,
        _reference_attn_callable,
        TIER_ATTN_KEPT_DOWN_EXEMPT,
        8,
        seeds,
        None,
        3,
        False,
        False,
        None,
        False,
        (0, 1, 2, 3),
        False,
    )
    g_exact = torch.autograd.grad(out_exact, (x_exact, *params), cotangent, retain_graph=False)
    torch.testing.assert_close(out_exact, out_ref, atol=1e-5, rtol=1e-5)
    for a, b in zip(g_exact, g_ref, strict=True):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    # Reject legacy 1D planar buffers so they cannot silently alias row-packed 2D buffers.
    legacy_1d = torch.zeros((b128_int8_packed_tile_bytes(4, 256),), dtype=torch.uint8)
    with pytest.raises(ValueError, match="2D"):
        fused_b128_swiglu_packed_bwd_with_out(legacy_1d, torch.zeros((4, 256), dtype=torch.bfloat16))

    # Reject non-CUDA / mutually-exclusive nvfp4_plan requests on CPU cleanly.
    packed_16 = torch.zeros((16, b128_int8_packed_tile_bytes(1, 256)), dtype=torch.uint8)
    dsw_16 = torch.zeros((16, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="mutually exclusive"):
        fused_b128_swiglu_packed_bwd_with_out(
            packed_16,
            dsw_16,
            row_amax_out=torch.zeros((16,), dtype=torch.int32),
            nvfp4_plan=object(),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="CUDA"):
        fused_b128_swiglu_packed_bwd_with_out(packed_16, dsw_16, nvfp4_plan=object())  # type: ignore[arg-type]


def test_f9c2_tiled_hoisting_cpu_bf16_nonzero_lora_b():
    """Verify F9-C2 hoisted tiled forward/backward in CPU BF16 with nonzero LoRA-B, drop_p=0/0.05, mixed tiles."""
    for drop_p in (0.0, 0.05):
        model = _build_peft_tiny_model(lora_dropout=drop_p).to(torch.bfloat16)
        layer = model.base_model.model.model.language_model.layers[3]
        torch.manual_seed(73 if drop_p > 0 else 71)
        with torch.no_grad():
            for n, p in layer.named_parameters():
                if "lora_B" in n and p.requires_grad:
                    p.normal_(0.0, 0.05)
        hidden = model.config.text_config.hidden_size
        x = torch.randn(1, 30, hidden, dtype=torch.bfloat16, requires_grad=True)
        cotangent = torch.randn_like(x)
        seeds = (11, 11, 11, 17, 23, 23, 29)
        binding = _bind_layer(layer, x.dtype)
        assert binding is not None
        _sync_lora_caches((binding.lora_cache,))
        params = tuple(p for p in layer.parameters() if p.requires_grad)

        x_ref = x.detach().clone().requires_grad_(True)
        out_ref = _MuseGlimmerFusedLayerFn.apply(
            x_ref,
            binding.lora_q.a,
            binding.lora_q.b,
            binding.lora_k.a,
            binding.lora_k.b,
            binding.lora_v.a,
            binding.lora_v.b,
            binding.lora_o.a,
            binding.lora_o.b,
            binding.lora_g.a,
            binding.lora_g.b,
            binding.lora_u.a,
            binding.lora_u.b,
            binding.lora_d.a,
            binding.lora_d.b,
            None,
            None,
            binding,
            _reference_attn_callable,
            TIER_FULL_SAVE,
            8,
            seeds,
            None,
            3,
            False,
            False,
            None,
            False,
            (),
            False,
        )
        g_ref = torch.autograd.grad(out_ref, (x_ref, *params), cotangent, retain_graph=False)

        pool = PinnedTileOffloadPool(torch.device("cpu"))
        session = TileOffloadSession(
            pool,
            [3],
            tokens=30,
            tile_rows=8,
            cols=2 * binding.inter_dim,
            dtype=torch.bfloat16,
            host_first_two_tiles=True,
            max_host_bytes=1 << 20,
        )
        x_tiled = x.detach().clone().requires_grad_(True)
        out_tiled = _MuseGlimmerFusedLayerFn.apply(
            x_tiled,
            binding.lora_q.a,
            binding.lora_q.b,
            binding.lora_k.a,
            binding.lora_k.b,
            binding.lora_v.a,
            binding.lora_v.b,
            binding.lora_o.a,
            binding.lora_o.b,
            binding.lora_g.a,
            binding.lora_g.b,
            binding.lora_u.a,
            binding.lora_u.b,
            binding.lora_d.a,
            binding.lora_d.b,
            None,
            None,
            binding,
            _reference_attn_callable,
            TIER_ATTN_KEPT_DOWN_EXEMPT,
            8,
            seeds,
            session,
            3,
            False,
            False,
            None,
            False,
            (2,),
            False,
        )
        session.start_backward_prefetch()
        g_tiled = torch.autograd.grad(out_tiled, (x_tiled, *params), cotangent, retain_graph=False)
        session.release_all()
        torch.testing.assert_close(out_tiled, out_ref, atol=2e-2, rtol=2e-2)
        for a, b in zip(g_tiled, g_ref, strict=True):
            if b.float().norm().item() > 1e-4:
                assert float((a.float() - b.float()).norm() / b.float().norm()) < 2e-2


def test_resolve_mixed_int8_tier0_cap_eliminates_h200_16k_and_b200_hidden_pcie():
    layer_types = ["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(52)]
    inv = frozenset(range(51))
    base_kw = {
        "hidden_size": 6656,
        "q_dim": 4096,
        "kv_dim": 256,
        "inter_dim": 19968,
        "n_q_heads": 32,
        "element_size": 2,
        "lora_rank": 64,
        "invertible_post_mlp": inv,
    }
    raw_tile = 8192 * 2 * 19968 * 2
    int8_tile = b128_int8_packed_tile_bytes(8192, 19968)

    # 1) H200 16384x1 (Hybrid ~82.7 GiB & Pure-BF16 ~76.7 GiB): 100% HBM residency, 0 PCIe layers.
    for avail_gib, expected_min_bf16 in ((82.7, 10), (76.7, 1)):
        avail = int(avail_gib * 1024**3)
        tiers_greedy = resolve_layer_tiers(52, layer_types, tokens=16384, available_bytes=avail, **base_kw)
        assert not all(t == TIER_FULL_SAVE for t in tiers_greedy)
        cap, max_off = resolve_mixed_int8_tier0_cap(
            tiers_greedy,
            layer_types,
            tokens=16384,
            tile_rows=8192,
            available_bytes=avail,
            raw_tile_bytes=raw_tile,
            int8_tile_bytes=int8_tile,
            stage_deduct_bytes=2 * int8_tile,
            **base_kw,
        )
        assert cap is not None and cap >= expected_min_bf16
        assert max_off == 0
        tiers_mix = resolve_layer_tiers(52, layer_types, tokens=16384, available_bytes=avail, max_tier0=cap, **base_kw)
        used = used_tier_bytes(tiers_mix, layer_types, tokens=16384, **base_kw)
        spare = avail - used - raw_tile
        assigned = resolve_partial_resident_tiles(
            tiers_mix, tokens=16384, tile_rows=8192, tile_bytes=int8_tile, spare_bytes=spare, offload_session=None
        )
        n_t1 = sum(1 for t in tiers_mix if t == TIER_ATTN_KEPT_DOWN_EXEMPT)
        assert sum(len(ts) for ts in assigned) == n_t1 * 2
        assert used + raw_tile + sum(len(ts) for ts in assigned) * int8_tile <= avail

    # 2) Tight H200 16384x1 (70.0 GiB): Case 2 keeps deepest INT8 layers in HBM, offloads strictly fewer layers.
    avail_tight = int(70.0 * 1024**3)
    tiers_tight = resolve_layer_tiers(52, layer_types, tokens=16384, available_bytes=avail_tight, **base_kw)
    n_t0_greedy = sum(1 for t in tiers_tight if t == TIER_FULL_SAVE)
    cap_t, max_off_t = resolve_mixed_int8_tier0_cap(
        tiers_tight,
        layer_types,
        tokens=16384,
        tile_rows=8192,
        available_bytes=avail_tight,
        raw_tile_bytes=raw_tile,
        int8_tile_bytes=int8_tile,
        stage_deduct_bytes=2 * int8_tile,
        **base_kw,
    )
    assert cap_t == 0 and max_off_t is not None and 0 < max_off_t < (52 - n_t0_greedy)

    # 3) B200 16384x1 (121.2 GiB): BF16 Tier-0 already fits -> untouched no-op.
    avail_b200 = int(121.2 * 1024**3)
    tiers_b200 = resolve_layer_tiers(52, layer_types, tokens=16384, available_bytes=avail_b200, **base_kw)
    assert all(t == TIER_FULL_SAVE for t in tiers_b200)
    assert resolve_mixed_int8_tier0_cap(
        tiers_b200,
        layer_types,
        tokens=16384,
        tile_rows=8192,
        available_bytes=avail_b200,
        raw_tile_bytes=raw_tile,
        int8_tile_bytes=int8_tile,
        **base_kw,
    ) == (None, None)

    # 4) B200 hidden shape 24576x1 (121.0 GiB): overflows BF16 Tier-0 -> Case 1 achieves 0 PCIe layers.
    tiers_24k = resolve_layer_tiers(52, layer_types, tokens=24576, available_bytes=avail_b200, **base_kw)
    assert not all(t == TIER_FULL_SAVE for t in tiers_24k)
    cap_24k, max_off_24k = resolve_mixed_int8_tier0_cap(
        tiers_24k,
        layer_types,
        tokens=24576,
        tile_rows=8192,
        available_bytes=avail_b200,
        raw_tile_bytes=raw_tile,
        int8_tile_bytes=int8_tile,
        **base_kw,
    )
    assert cap_24k is not None and cap_24k >= 5 and max_off_24k == 0

    # 5) Trailing 1-row tile (8193): 2 full INT8 tiles exceed BF16 layer cost -> clean no-op.
    tiers_8193 = resolve_layer_tiers(52, layer_types, tokens=8193, available_bytes=int(45.0 * 1024**3), **base_kw)
    assert resolve_mixed_int8_tier0_cap(
        tiers_8193,
        layer_types,
        tokens=8193,
        tile_rows=8192,
        available_bytes=int(45.0 * 1024**3),
        raw_tile_bytes=raw_tile,
        int8_tile_bytes=int8_tile,
        **base_kw,
    ) == (None, None)


def test_b32_int4_swiglu_codec_exact_forward_and_tight_backward():
    rows, inter = 13, 256
    row_bytes = b32_int4_packed_row_bytes(inter)
    assert row_bytes == inter + 2 * (inter // 32) * 2
    assert b32_int4_packed_tile_bytes(rows, inter) == rows * row_bytes
    assert row_bytes != b128_int8_packed_row_bytes(inter)
    torch.manual_seed(61)
    gu = torch.randn(rows, 2 * inter, dtype=torch.bfloat16)
    gu[0].zero_()
    dsw = torch.randn(rows, inter, dtype=torch.bfloat16)

    sw_amax = torch.full((rows,), -1, dtype=torch.int32)
    sw_q, packed = fused_glu_fwd_and_quant_b32_int4(gu, row_amax_out=sw_amax)
    sw_ref = (gu[:, :inter].float() * torch.sigmoid(gu[:, :inter].float()) * gu[:, inter:].float()).to(torch.bfloat16)
    assert packed.dtype == torch.uint8
    assert packed.shape == (rows, row_bytes)
    torch.testing.assert_close(sw_q, sw_ref, atol=0.0, rtol=0.0)
    assert torch.equal(sw_amax, sw_q.abs().amax(dim=-1).float().view(torch.int32))
    assert int(sw_amax[0].item()) == 0

    # Row-slicing packed_out parity and out= buffer capture parity.
    stage = torch.empty((rows + 3, row_bytes), dtype=torch.uint8)
    sw_staged, packed_staged = fused_glu_fwd_and_quant_b32_int4(gu, packed_out=stage[:rows])
    assert packed_staged.data_ptr() == stage.data_ptr()
    assert torch.equal(sw_q, sw_staged) and torch.equal(packed, packed_staged)

    packed_before = packed.clone()
    dsw_q = dsw.clone()
    dsw_ref = dsw.clone()
    dgu_amax = torch.full((rows,), -1, dtype=torch.int32)
    dgu_buf = torch.empty((rows, 2 * inter), dtype=torch.bfloat16)
    dgu_q = fused_b32_int4_swiglu_packed_bwd_with_out(
        packed, dsw_q, drop_p=0.1, drop_seed=41, base_row=16, row_amax_out=dgu_amax, out=dgu_buf
    )
    assert dgu_q.data_ptr() == dgu_buf.data_ptr()
    dgu_ref = fused_swiglu_packed_bwd_with_out(gu, dsw_ref, drop_p=0.1, drop_seed=41, base_row=16)

    assert torch.equal(packed, packed_before)
    assert torch.isfinite(dgu_q).all() and torch.isfinite(dsw_q).all()
    assert torch.equal(dgu_q[0], torch.zeros_like(dgu_q[0]))
    assert torch.equal(dgu_amax, dgu_q.abs().amax(dim=-1).float().view(torch.int32))
    assert int(dgu_amax[0].item()) == 0
    assert float((dgu_q.float() - dgu_ref.float()).norm() / dgu_ref.float().norm()) < 0.15
    assert float((dsw_q.float() - dsw_ref.float()).norm() / dsw_ref.float().norm()) < 0.15
    assert (
        float(torch.nn.functional.cosine_similarity(dgu_q.float().flatten(), dgu_ref.float().flatten(), dim=0)) > 0.985
    )
    assert (
        float(torch.nn.functional.cosine_similarity(dsw_q.float().flatten(), dsw_ref.float().flatten(), dim=0)) > 0.985
    )

    # Hopper LoRA-B + SwiGLU + B32 INT4 CPU fallback parity.
    h_g = torch.randn(rows, 16, dtype=torch.bfloat16)
    b_g = torch.randn(inter, 16, dtype=torch.bfloat16) * 0.05
    h_u = torch.randn(rows, 16, dtype=torch.bfloat16)
    b_u = torch.randn(inter, 16, dtype=torch.bfloat16) * 0.05
    sw_lb, pk_lb = fused_lora_b_swiglu_quant_b32_int4(gu, h_g, b_g, 0.5, h_u, b_u, 0.5)
    gu_lb = gu.clone()
    gu_lb[:, :inter] = (gu_lb[:, :inter].float() + (h_g.float() @ b_g.float().t()) * 0.5).to(torch.bfloat16)
    gu_lb[:, inter:] = (gu_lb[:, inter:].float() + (h_u.float() @ b_u.float().t()) * 0.5).to(torch.bfloat16)
    sw_lb_ref, pk_lb_ref = fused_glu_fwd_and_quant_b32_int4(gu_lb)
    assert torch.equal(sw_lb, sw_lb_ref) and torch.equal(pk_lb, pk_lb_ref)

    # Empty-row R14 fast-return + guard checks.
    empty_amax = torch.empty((0,), dtype=torch.int32)
    empty_sw, empty_pk = fused_glu_fwd_and_quant_b32_int4(
        torch.empty((0, 2 * inter), dtype=torch.bfloat16), row_amax_out=empty_amax
    )
    assert empty_sw.shape == (0, inter) and empty_pk.shape == (0, row_bytes)
    assert fused_b32_int4_swiglu_packed_bwd_with_out(
        empty_pk, torch.empty((0, inter), dtype=torch.bfloat16), row_amax_out=empty_amax
    ).shape == (0, 2 * inter)

    with pytest.raises(ValueError, match="2D"):
        fused_b32_int4_swiglu_packed_bwd_with_out(
            torch.zeros((b32_int4_packed_tile_bytes(4, 256),), dtype=torch.uint8),
            torch.zeros((4, 256), dtype=torch.bfloat16),
        )
    packed_16 = torch.zeros((16, row_bytes), dtype=torch.uint8)
    dsw_16 = torch.zeros((16, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="mutually exclusive"):
        fused_b32_int4_swiglu_packed_bwd_with_out(
            packed_16,
            dsw_16,
            row_amax_out=torch.zeros((16,), dtype=torch.int32),
            nvfp4_plan=object(),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="CUDA"):
        fused_b32_int4_swiglu_packed_bwd_with_out(packed_16, dsw_16, nvfp4_plan=object())  # type: ignore[arg-type]


def test_b32_int4_layer_resident_and_host_offload_autograd():
    model = _build_peft_tiny_model(lora_dropout=0.05)
    layer = model.base_model.model.model.language_model.layers[3]
    hidden = model.config.text_config.hidden_size
    inter_dim = model.config.text_config.intermediate_size
    torch.manual_seed(67)
    x = torch.randn(1, 30, hidden, requires_grad=True)
    cotangent = torch.randn_like(x)
    seeds = (11, 11, 11, 22, 33, 33, 44)
    binding = _bind_layer(layer, x.dtype)
    assert binding is not None
    _sync_lora_caches((binding.lora_cache,))
    params = tuple(p for p in layer.parameters() if p.requires_grad)

    x_ref = x.detach().clone().requires_grad_(True)
    out_ref = _MuseGlimmerFusedLayerFn.apply(
        x_ref,
        binding.lora_q.a,
        binding.lora_q.b,
        binding.lora_k.a,
        binding.lora_k.b,
        binding.lora_v.a,
        binding.lora_v.b,
        binding.lora_o.a,
        binding.lora_o.b,
        binding.lora_g.a,
        binding.lora_g.b,
        binding.lora_u.a,
        binding.lora_u.b,
        binding.lora_d.a,
        binding.lora_d.b,
        None,
        None,
        binding,
        _reference_attn_callable,
        TIER_ATTN_KEPT_DOWN_EXEMPT,
        8,
        seeds,
        None,
        3,
        False,
        False,
        None,
        False,
        (),
        False,
        True,
        None,
        False,
    )
    g_ref = torch.autograd.grad(out_ref, (x_ref, *params), cotangent, retain_graph=False)

    # Full-coverage 2-host + 2-resident B32 INT4 tiles through TileOffloadSession + _MuseGlimmerFusedLayerFn.
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    session = TileOffloadSession(
        pool,
        [3],
        tokens=30,
        tile_rows=8,
        cols=b32_int4_packed_row_bytes(inter_dim),
        dtype=torch.uint8,
        host_first_two_tiles=True,
        max_host_bytes=1 << 20,
    )
    x_q = x.detach().clone().requires_grad_(True)
    out_q = _MuseGlimmerFusedLayerFn.apply(
        x_q,
        binding.lora_q.a,
        binding.lora_q.b,
        binding.lora_k.a,
        binding.lora_k.b,
        binding.lora_v.a,
        binding.lora_v.b,
        binding.lora_o.a,
        binding.lora_o.b,
        binding.lora_g.a,
        binding.lora_g.b,
        binding.lora_u.a,
        binding.lora_u.b,
        binding.lora_d.a,
        binding.lora_d.b,
        None,
        None,
        binding,
        _reference_attn_callable,
        TIER_ATTN_KEPT_DOWN_EXEMPT,
        8,
        seeds,
        session,
        3,
        False,
        False,
        None,
        False,
        (2, 3),
        True,
        True,
        None,
        True,
    )
    session.start_backward_prefetch()
    retained = torch.autograd.grad(out_q, (x_q, *params), cotangent, retain_graph=True)
    assert session.has_layer(3)
    g_q = torch.autograd.grad(out_q, (x_q, *params), cotangent, retain_graph=False)
    for first, last in zip(retained, g_q, strict=True):
        torch.testing.assert_close(first, last, atol=0, rtol=0)
    assert not pool._stage_in_use
    torch.testing.assert_close(out_q, out_ref, atol=1e-5, rtol=1e-5)
    for a, b in zip(g_q, g_ref, strict=True):
        if b.norm().item() > 1e-6:
            assert float((a - b).norm() / b.norm()) < 0.18
            assert float(torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0)) > 0.98


def test_b32_int4_planner_eliminates_b200_32k_and_h200_16k_pcie():
    layer_types = ["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(52)]
    inv = frozenset(range(51))
    base_kw = {
        "hidden_size": 6656,
        "q_dim": 4096,
        "kv_dim": 256,
        "inter_dim": 19968,
        "n_q_heads": 32,
        "element_size": 2,
        "lora_rank": 64,
        "invertible_post_mlp": inv,
    }
    raw_tile = 8192 * 2 * 19968 * 2
    b32_tile = b32_int4_packed_tile_bytes(8192, 19968)
    assert b32_tile == 184_025_088

    # 1) B200 32768x1 (c28dad6b warm 122.57 GiB): 100% HBM-resident (208/208 tiles), 0 PCIe, 0 SWA recompute.
    avail_b200_32k = int(122.57 * 1024**3)
    tiers_32k = resolve_layer_tiers(52, layer_types, tokens=32768, available_bytes=avail_b200_32k, **base_kw)
    cap_32k, off_32k = resolve_mixed_int8_tier0_cap(
        tiers_32k,
        layer_types,
        tokens=32768,
        tile_rows=8192,
        available_bytes=avail_b200_32k,
        raw_tile_bytes=raw_tile,
        int8_tile_bytes=b32_tile,
        stage_deduct_bytes=2 * b32_tile,
        **base_kw,
    )
    assert cap_32k == 0 and off_32k == 0
    tiers_t1 = resolve_layer_tiers(
        52, layer_types, tokens=32768, available_bytes=avail_b200_32k, max_tier0=cap_32k, **base_kw
    )
    used_32k = used_tier_bytes(tiers_t1, layer_types, tokens=32768, **base_kw)
    assigned_32k = resolve_partial_resident_tiles(
        tiers_t1,
        tokens=32768,
        tile_rows=8192,
        tile_bytes=b32_tile,
        spare_bytes=avail_b200_32k - used_32k - raw_tile,
        offload_session=None,
    )
    assert sum(len(ts) for ts in assigned_32k) == 208

    # 2) Tight B200 32768x1 (120.0 GiB): smoothly offloads only 3 layers while keeping 49 layers in HBM.
    avail_tight = int(120.0 * 1024**3)
    tiers_tight = resolve_layer_tiers(52, layer_types, tokens=32768, available_bytes=avail_tight, **base_kw)
    cap_tight, off_tight = resolve_mixed_int8_tier0_cap(
        tiers_tight,
        layer_types,
        tokens=32768,
        tile_rows=8192,
        available_bytes=avail_tight,
        raw_tile_bytes=raw_tile,
        int8_tile_bytes=b32_tile,
        stage_deduct_bytes=2 * b32_tile,
        **base_kw,
    )
    assert cap_tight == 0 and off_tight == 3

    # 3) H200 16384x1 (82.7 GiB): 24 exact BF16 Tier-0 + 28 HBM-resident B32 INT4 layers, 0 PCIe offload.
    avail_h200_16k = int(82.7 * 1024**3)
    tiers_16k = resolve_layer_tiers(52, layer_types, tokens=16384, available_bytes=avail_h200_16k, **base_kw)
    cap_16k, off_16k = resolve_mixed_int8_tier0_cap(
        tiers_16k,
        layer_types,
        tokens=16384,
        tile_rows=8192,
        available_bytes=avail_h200_16k,
        raw_tile_bytes=raw_tile,
        int8_tile_bytes=b32_tile,
        stage_deduct_bytes=2 * b32_tile,
        **base_kw,
    )
    assert cap_16k == 24 and off_16k == 0


def test_adaptive_mlp_tile_16k_b200_32k_h200_16k_and_fail_closed_fallbacks(monkeypatch):
    monkeypatch.delenv("HALO_MUSE_GLIMMER_MLP_TILE_TOKENS", raising=False)
    assert mlp_tile_tokens_pref() == 8192
    monkeypatch.setenv("HALO_MUSE_GLIMMER_MLP_TILE_TOKENS", "16384")
    assert mlp_tile_tokens_pref() == 16384
    monkeypatch.setenv("HALO_MUSE_GLIMMER_MLP_TILE_TOKENS", "invalid")
    with pytest.raises(ValueError, match="HALO_MUSE_GLIMMER_MLP_TILE_TOKENS"):
        mlp_tile_tokens_pref()
    monkeypatch.delenv("HALO_MUSE_GLIMMER_MLP_TILE_TOKENS", raising=False)

    layer_types = ["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(52)]
    inv = frozenset(range(51))
    base_kw = {
        "hidden_size": 6656,
        "q_dim": 4096,
        "kv_dim": 512,
        "inter_dim": 19968,
        "n_q_heads": 32,
        "element_size": 2,
        "lora_rank": 64,
        "invertible_post_mlp": inv,
    }
    b32_16k = b32_int4_packed_tile_bytes(16384, 19968)
    raw_16k = 16384 * 2 * 19968 * 2

    # 1) B200 32768x1 (~124.4 GiB post-arena): promotes to 16384 -> 104 tiles (2/layer), 0 offload.
    avail_b200_32k = int(124.4 * 1024**3)
    assert (
        resolve_adaptive_mlp_tile_tokens(
            16384,
            n_layers=52,
            layer_types=layer_types,
            tokens=32768,
            available_bytes_for_tile=avail_b200_32k,
            packed_tile_bytes=b32_16k,
            use_int4_gu=True,
            **base_kw,
        )
        == 16384
    )
    tiers_32k = resolve_layer_tiers(52, layer_types, tokens=32768, available_bytes=avail_b200_32k, **base_kw)
    cap_32k, off_32k = resolve_mixed_int8_tier0_cap(
        tiers_32k,
        layer_types,
        tokens=32768,
        tile_rows=16384,
        available_bytes=avail_b200_32k,
        raw_tile_bytes=raw_16k,
        int8_tile_bytes=b32_16k,
        stage_deduct_bytes=2 * b32_16k,
        allow_single_tile=True,
        **base_kw,
    )
    assert cap_32k == 0 and off_32k == 0
    tiers_t1 = resolve_layer_tiers(
        52, layer_types, tokens=32768, available_bytes=avail_b200_32k, max_tier0=cap_32k, **base_kw
    )
    used_32k = used_tier_bytes(tiers_t1, layer_types, tokens=32768, **base_kw)
    assigned_32k = resolve_partial_resident_tiles(
        tiers_t1,
        tokens=32768,
        tile_rows=16384,
        tile_bytes=b32_16k,
        spare_bytes=avail_b200_32k - used_32k - raw_16k,
        offload_session=None,
        allow_single_tile=True,
    )
    assert sum(len(ts) for ts in assigned_32k) == 104

    # 2) H200 16384x1 (98.0 GiB): promotes to single-tile 16384 -> 40 BF16 Tier-0 + 12 B32 Tier-1, 0 offload.
    avail_h200_16k = int(98.0 * 1024**3)
    assert (
        resolve_adaptive_mlp_tile_tokens(
            16384,
            n_layers=52,
            layer_types=layer_types,
            tokens=16384,
            available_bytes_for_tile=avail_h200_16k,
            packed_tile_bytes=b32_16k,
            use_int4_gu=True,
            **base_kw,
        )
        == 16384
    )
    tiers_16k = resolve_layer_tiers(52, layer_types, tokens=16384, available_bytes=avail_h200_16k, **base_kw)
    cap_16k, off_16k = resolve_mixed_int8_tier0_cap(
        tiers_16k,
        layer_types,
        tokens=16384,
        tile_rows=16384,
        available_bytes=avail_h200_16k,
        raw_tile_bytes=raw_16k,
        int8_tile_bytes=b32_16k,
        stage_deduct_bytes=2 * b32_16k,
        allow_single_tile=True,
        **base_kw,
    )
    assert cap_16k == 40 and off_16k == 0
    tiers_h200 = resolve_layer_tiers(
        52, layer_types, tokens=16384, available_bytes=avail_h200_16k, max_tier0=cap_16k, **base_kw
    )
    used_h200 = used_tier_bytes(tiers_h200, layer_types, tokens=16384, **base_kw)
    assigned_h200 = resolve_partial_resident_tiles(
        tiers_h200,
        tokens=16384,
        tile_rows=16384,
        tile_bytes=b32_16k,
        spare_bytes=avail_h200_16k - used_h200 - raw_16k,
        offload_session=None,
        allow_single_tile=True,
    )
    assert sum(len(ts) for ts in assigned_h200) == 12

    # 3) Fail-closed fallbacks: H200 32768x1 (insufficient VRAM) and uneven 24576 stay on 8192.
    assert (
        resolve_adaptive_mlp_tile_tokens(
            16384,
            n_layers=52,
            layer_types=layer_types,
            tokens=32768,
            available_bytes_for_tile=avail_h200_16k,
            packed_tile_bytes=b32_16k,
            use_int4_gu=True,
            **base_kw,
        )
        == 8192
    )
    assert (
        resolve_adaptive_mlp_tile_tokens(
            16384,
            n_layers=52,
            layer_types=layer_types,
            tokens=24576,
            available_bytes_for_tile=avail_b200_32k,
            packed_tile_bytes=b32_16k,
            use_int4_gu=True,
            **base_kw,
        )
        == 8192
    )


def test_single_tile_resident_tier1_matches_full_save_gradients_on_cpu():
    model = _build_peft_tiny_model(lora_dropout=0.1)
    layer = model.base_model.model.model.language_model.layers[3]
    hidden = model.config.text_config.hidden_size
    torch.manual_seed(41)
    x = torch.randn(1, 24, hidden, requires_grad=True)
    cotangent = torch.randn_like(x)
    seeds = (11, 11, 11, 22, 33, 33, 44)
    binding = _bind_layer(layer, x.dtype)
    assert binding is not None
    _sync_lora_caches((binding.lora_cache,))

    def _run(tier: int, tile: int, res_tiles: tuple[int, ...]):
        layer.zero_grad(set_to_none=True)
        x_in = x.detach().clone().requires_grad_(True)
        out = _MuseGlimmerFusedLayerFn.apply(
            x_in,
            binding.lora_q.a,
            binding.lora_q.b,
            binding.lora_k.a,
            binding.lora_k.b,
            binding.lora_v.a,
            binding.lora_v.b,
            binding.lora_o.a,
            binding.lora_o.b,
            binding.lora_g.a,
            binding.lora_g.b,
            binding.lora_u.a,
            binding.lora_u.b,
            binding.lora_d.a,
            binding.lora_d.b,
            None,
            None,
            binding,
            _reference_attn_callable,
            tier,
            tile,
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

    out_ref, dx_ref, g_ref = _run(TIER_FULL_SAVE, 24, ())
    out_single, dx_single, g_single = _run(TIER_ATTN_KEPT_DOWN_EXEMPT, 24, (0,))
    torch.testing.assert_close(out_single, out_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dx_single, dx_ref, atol=1e-4, rtol=1e-4)
    for name in g_ref:
        torch.testing.assert_close(g_single[name], g_ref[name], atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

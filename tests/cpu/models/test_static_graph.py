"""Model-agnostic CPU unit tests for StaticGradSlab, StaticCompiledDecoderGraph, and device-seed dropout ABI."""

from __future__ import annotations

import gc
import weakref

import pytest
import torch
from torch import nn

from halo.kernels.lora_epilogues import fused_add_dropout_mm_, fused_drop_mm_fwd, stateless_dropout, stateless_dropout_
from halo.kernels.lowp.frozen_fp8 import frozen_weight_version_key
from halo.kernels.lowp.nvfp4_adjoint import (
    Nvfp4GraphPhaseTable,
    _seed_warmup_slot_to_step0,
    _WeightSlotState,
)
from halo.kernels.masked_lora import scalar_seed_int, split_drop_seed
from halo.kernels.muse_glimmer import (
    centered_rmsnorm_bwd_dx,
    centered_rmsnorm_fwd,
    fused_attn_sigmoid_gate_bwd,
    fused_attn_sigmoid_gate_fwd,
    fused_post_norm_res_pre_norm_fwd,
    fused_sandwich_bwd,
    fused_swiglu_packed_bwd_with_out,
)
from halo.models.static_graph import (
    StaticCompiledDecoderGraph,
    StaticDecoderGraphCache,
    StaticGradSlab,
    contiguous_grad_slab_if_exact,
    select_static_graph_overlap_mode,
)
from halo.trainers.parallelism.grad_clipping import local_grad_norm_sq


def test_static_grad_slab_alignment_and_accumulation_modes():
    p1 = nn.Parameter(torch.randn(7, 13, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(64, 32, dtype=torch.bfloat16))
    slab = StaticGradSlab([p1, p2])
    assert slab.slab.dtype == torch.bfloat16
    assert (slab.views[1].storage_offset() * slab.slab.element_size()) % 512 == 0

    # Mode 1: zero_grad(set_to_none=True) -> microbatch 1 zeros & attaches.
    p1.grad = None
    p2.grad = None
    slab.prepare_for_backward()
    assert p1.grad is slab.views[0] and p2.grad is slab.views[1]
    assert torch.count_nonzero(slab.slab) == 0

    p1.grad.fill_(2.0)
    p2.grad.fill_(3.0)
    # Mode 2: microbatch 2 sees p.grad is view -> preserves values for beta=1.0 accumulation.
    slab.prepare_for_backward()
    assert torch.all(p1.grad == 2.0) and torch.all(p2.grad == 3.0)

    # Mode 3: external pre-populated p.grad (e.g. eager MB1 before graph capture on MB2) merges cleanly.
    p1.grad = torch.full_like(p1, 5.0)
    p2.grad = None
    slab.prepare_for_backward()
    assert p1.grad is slab.views[0] and p2.grad is slab.views[1]
    assert torch.all(p1.grad == 5.0) and torch.all(p2.grad == 0.0)

    slab.detach_params()
    assert p1.grad is None and p2.grad is None


def test_static_compiled_decoder_graph_autograd_and_multi_microbatch():
    torch.manual_seed(0)
    w1 = nn.Parameter(torch.randn(8, 8))
    w2 = nn.Parameter(torch.randn(8, 8))

    def make_graph(needs_dx: bool) -> StaticCompiledDecoderGraph:
        x_sample = torch.zeros(2, 4, 8)

        def run_fwd(x_in, _cos, _sin, seeds_dev):
            s = scalar_seed_int(seeds_dev[0, 0])
            scale = 1.0 + (s % 7) * 0.1
            h1 = (x_in @ w1.t()) * scale
            h2 = h1 @ w2.t()
            return h2, [(x_in.clone(), h1.clone(), scale)]

        def run_bwd(dy, saves, _cos, _sin, _seeds_dev, _dw_stream, _ov):
            x_in, h1, scale = saves[0]
            w2.grad.addmm_(dy.reshape(-1, 8).t(), h1.reshape(-1, 8))
            dh1 = dy @ w2
            w1.grad.addmm_((dh1 * scale).reshape(-1, 8).t(), x_in.reshape(-1, 8))
            return (dh1 * scale) @ w1 if needs_dx else None

        return StaticCompiledDecoderGraph(
            params=[w1, w2],
            x_sample=x_sample,
            cos_sample=None,
            sin_sample=None,
            num_layers=1,
            seeds_per_layer=1,
            overlap_mode="none",
            needs_dx_in=needs_dx,
            run_fwd_layers=run_fwd,
            run_bwd_layers=run_bwd,
        )

    # Compare 2-microbatch accumulated gradients against eager PyTorch autograd across changing seeds.
    x_mb1 = torch.randn(2, 4, 8, requires_grad=True)
    x_mb2 = torch.randn(2, 4, 8, requires_grad=True)
    w1_ref = w1.detach().clone().requires_grad_(True)
    w2_ref = w2.detach().clone().requires_grad_(True)

    loss_ref = (((x_mb1 @ w1_ref.t()) * 1.3) @ w2_ref.t()).sum() + (((x_mb2 @ w1_ref.t()) * 1.5) @ w2_ref.t()).sum()
    loss_ref.backward()

    g = make_graph(needs_dx=True)
    x1_g = x_mb1.detach().clone().requires_grad_(True)
    x2_g = x_mb2.detach().clone().requires_grad_(True)
    w1.grad = None
    w2.grad = None

    y1 = g.apply(x1_g, None, None, [[3]])
    y1.sum().backward()
    y2 = g.apply(x2_g, None, None, [[5]])
    y2.sum().backward()

    torch.testing.assert_close(w1.grad, w1_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w2.grad, w2_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x1_g.grad, x_mb1.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x2_g.grad, x_mb2.grad, atol=1e-5, rtol=1e-5)

    # Verify frozen-embedding mode (hidden_states.requires_grad=False) still populates LoRA grads.
    g_frozen = make_graph(needs_dx=False)
    w1.grad = None
    w2.grad = None
    out = g_frozen.apply(x_mb1.detach(), None, None, [[3]])
    assert out.requires_grad
    out.sum().backward()
    assert w1.grad is not None and w2.grad is not None
    assert torch.count_nonzero(w1.grad) > 0


def test_static_decoder_graph_cache_warmup_eviction_and_failure(monkeypatch):
    monkeypatch.setenv("HALO_STATIC_GRAPH_WARMUP_CALLS", "1")
    cache = StaticDecoderGraphCache()
    builds = 0
    w = nn.Parameter(torch.randn(4, 4))

    def builder():
        nonlocal builds
        builds += 1
        return StaticCompiledDecoderGraph(
            params=[w],
            x_sample=torch.zeros(1, 2, 4),
            cos_sample=None,
            sin_sample=None,
            num_layers=1,
            seeds_per_layer=1,
            overlap_mode="none",
            needs_dx_in=False,
            run_fwd_layers=lambda x, c, s, sd: (x @ w.t(), [x]),
            run_bwd_layers=lambda dy, sv, c, s, sd, ds, ov: None,
        )

    assert cache.get_or_build(("k1",), builder) is None  # warmup call
    assert builds == 0
    g1 = cache.get_or_build(("k1",), builder)
    assert g1 is not None and builds == 1
    assert cache.get_or_build(("k1",), builder) is g1

    # In-flight guard returns None rather than clobbering active forward state.
    g1.in_flight = True
    assert cache.get_or_build(("k1",), builder) is None
    g1.in_flight = False

    # Shape change evicts old graph cleanly.
    assert cache.get_or_build(("k2",), builder) is None  # warmup for k2
    g2 = cache.get_or_build(("k2",), builder)
    assert g2 is not None and g2 is not g1 and builds == 2

    # Failing builder marks key failed and does not retry.
    fails = 0

    def bad_builder():
        nonlocal fails
        fails += 1
        raise RuntimeError("capture unsupported")

    monkeypatch.setenv("HALO_STATIC_GRAPH_WARMUP_CALLS", "0")
    assert cache.get_or_build(("bad",), bad_builder) is None
    assert cache.get_or_build(("bad",), bad_builder) is None
    assert fails == 1
    assert select_static_graph_overlap_mode(torch.device("cpu"), 4096) == "none"


def test_device_seed_tensor_parity_across_cpu_kernels():
    torch.manual_seed(7)
    seed_int = 1234567
    seed_t = torch.tensor(seed_int, dtype=torch.int32)
    s_i, s_ptr, has_ptr = split_drop_seed(seed_t, torch.device("cpu"))
    assert s_i == 0 and s_ptr is seed_t and has_ptr is True
    assert scalar_seed_int(seed_t) == seed_int

    x = torch.randn(4, 16)
    w = torch.randn(16)
    torch.testing.assert_close(stateless_dropout(x, 0.1, seed_int), stateless_dropout(x, 0.1, seed_t))
    x1, x2 = x.clone(), x.clone()
    stateless_dropout_(x1, 0.1, seed_int)
    stateless_dropout_(x2, 0.1, seed_t)
    torch.testing.assert_close(x1, x2)

    d1, d2 = torch.empty_like(x), torch.empty_like(x)
    y1, r1 = centered_rmsnorm_fwd(x, w, 1e-6, drop_out=d1, drop_p=0.1, drop_seed=seed_int)
    y2, r2 = centered_rmsnorm_fwd(x, w, 1e-6, drop_out=d2, drop_p=0.1, drop_seed=seed_t)
    torch.testing.assert_close(y1, y2)
    torch.testing.assert_close(d1, d2)

    xm1, h1, rp1, rf1 = fused_post_norm_res_pre_norm_fwd(
        x, y1, w, 1e-6, w, 1e-6, h_next_drop_out=d1, drop_p=0.1, drop_seed=seed_int
    )
    xm2, h2, rp2, rf2 = fused_post_norm_res_pre_norm_fwd(
        x, y2, w, 1e-6, w, 1e-6, h_next_drop_out=d2, drop_p=0.1, drop_seed=seed_t
    )
    torch.testing.assert_close(xm1, xm2)
    torch.testing.assert_close(d1, d2)

    dx1, dyo1 = fused_sandwich_bwd(x, y1, xm1, y1, w, rf1, w, rp1, h_pre_drop_out=d1, drop_p=0.1, drop_seed=seed_int)
    dx2, dyo2 = fused_sandwich_bwd(x, y2, xm2, y2, w, rf2, w, rp2, h_pre_drop_out=d2, drop_p=0.1, drop_seed=seed_t)
    torch.testing.assert_close(dx1, dx2)
    torch.testing.assert_close(d1, d2)

    dy_add = torch.randn_like(x)
    b1 = centered_rmsnorm_bwd_dx(y1, x, w, r1, dy_add=dy_add, dy_add_drop_p=0.1, dy_add_seed=seed_int, h_drop_out=d1)
    b2 = centered_rmsnorm_bwd_dx(y2, x, w, r2, dy_add=dy_add, dy_add_drop_p=0.1, dy_add_seed=seed_t, h_drop_out=d2)
    torch.testing.assert_close(b1, b2)
    torch.testing.assert_close(d1, d2)

    a_mat = torch.randn(4, 16)
    torch.testing.assert_close(fused_drop_mm_fwd(x, a_mat, 0.1, seed_int), fused_drop_mm_fwd(x, a_mat, 0.1, seed_t))
    dst1, dst2 = x.clone(), x.clone()
    dh = torch.randn(4, 4)
    fused_add_dropout_mm_(dst1, dh, a_mat, 0.1, seed_int)
    fused_add_dropout_mm_(dst2, dh, a_mat, 0.1, seed_t)
    torch.testing.assert_close(dst1, dst2)

    g1, _ = fused_attn_sigmoid_gate_fwd(x, y1, drop_out=d1, drop_p=0.1, drop_seed=seed_int)
    g2, _ = fused_attn_sigmoid_gate_fwd(x, y1, drop_out=d2, drop_p=0.1, drop_seed=seed_t)
    torch.testing.assert_close(g1, g2)
    torch.testing.assert_close(d1, d2)

    dg1, dg2 = torch.empty_like(x), torch.empty_like(x)
    da1 = fused_attn_sigmoid_gate_bwd(d1.clone(), x, y1, dg1, drop_p=0.1, drop_seed=seed_int)
    da2 = fused_attn_sigmoid_gate_bwd(d2.clone(), x, y1, dg2, drop_p=0.1, drop_seed=seed_t)
    torch.testing.assert_close(da1, da2)
    torch.testing.assert_close(dg1, dg2)

    gu = torch.randn(4, 32)
    s1, s2 = x.clone(), x.clone()
    dgu1 = fused_swiglu_packed_bwd_with_out(gu, s1, write_swiglu_inplace=True, drop_p=0.1, drop_seed=seed_int)
    dgu2 = fused_swiglu_packed_bwd_with_out(gu, s2, write_swiglu_inplace=True, drop_p=0.1, drop_seed=seed_t)
    torch.testing.assert_close(dgu1, dgu2)
    torch.testing.assert_close(s1, s2)


def test_contiguous_grad_slab_norm_matches_exact():
    params = [nn.Parameter(torch.randn(5, 7, dtype=torch.bfloat16)), nn.Parameter(torch.randn(13, dtype=torch.bfloat16))]
    slab = StaticGradSlab(params)
    slab.attach_and_zero()
    params[0].grad.copy_(torch.randn_like(params[0]))
    params[1].grad.copy_(torch.randn_like(params[1]))

    shards = [params[0].grad, params[1].grad]
    assert contiguous_grad_slab_if_exact(shards) is slab.slab
    assert contiguous_grad_slab_if_exact(list(reversed(shards))) is slab.slab
    assert contiguous_grad_slab_if_exact([shards[0]]) is None
    assert contiguous_grad_slab_if_exact([shards[0], shards[1].clone()]) is None

    expected = sum(s.float().pow(2).sum() for s in shards)
    actual = local_grad_norm_sq(shards, device=torch.device("cpu"))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    slab.detach_params()
    assert contiguous_grad_slab_if_exact(shards) is None


def test_update_inputs_refreshes_cos_sin_on_address_reuse():
    p = nn.Parameter(torch.randn(4, 4))
    x = torch.randn(1, 4, 4)
    c0 = torch.ones(1, 4, 4)
    s0 = torch.zeros(1, 4, 4)
    graph = StaticCompiledDecoderGraph(
        params=[p],
        x_sample=x,
        cos_sample=c0,
        sin_sample=s0,
        num_layers=1,
        seeds_per_layer=0,
        overlap_mode="none",
        needs_dx_in=False,
        run_fwd_layers=lambda h, c, s, sd: (h, []),
        run_bwd_layers=lambda dy, sv, c, s, sd, st, ov: None,
    )
    backing = torch.full((1, 4, 4), 2.0)
    cos_a = backing.view(1, 4, 4)
    sin_a = backing.view(1, 4, 4)
    ptr_a, ver_a = cos_a.data_ptr(), cos_a._version
    graph.update_inputs(cos_a, sin_a, [])
    assert torch.all(graph.static_cos == 2.0)
    # Simulate caching-allocator ABA address reuse: old tensors GC'd, new tensors at identical data_ptr & _version.
    del cos_a, sin_a
    backing.data.fill_(3.0)
    cos_b = backing.view(1, 4, 4)
    sin_b = backing.view(1, 4, 4)
    assert cos_b.data_ptr() == ptr_a and cos_b._version == ver_a
    graph.update_inputs(cos_b, sin_b, [])
    assert torch.all(graph.static_cos == 3.0)
    assert torch.all(graph.static_sin == 3.0)
    # Inference-mode RoPE tensors have no _version counter and must still refresh cleanly without RuntimeError.
    with torch.inference_mode():
        cos_inf = torch.full((1, 4, 4), 4.0)
        sin_inf = torch.full((1, 4, 4), 5.0)
    graph.update_inputs(cos_inf, sin_inf, [])
    assert torch.all(graph.static_cos == 4.0)
    assert torch.all(graph.static_sin == 5.0)
    with torch.inference_mode():
        cos_inf.fill_(6.0)
        sin_inf.fill_(7.0)
    graph.update_inputs(cos_inf, sin_inf, [])
    assert torch.all(graph.static_cos == 6.0)
    assert torch.all(graph.static_sin == 7.0)
    graph.release()


def test_static_grad_slab_detach_preserves_mid_step_grads():
    """Bug R1: mid-step graph eviction clones live slab grads; post-zero_grad leaves None."""
    p1 = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
    slab = StaticGradSlab([p1, p2])
    slab.prepare_for_backward()
    p1.grad.fill_(1.5)
    p2.grad.fill_(2.5)

    slab.detach_params(preserve_grads=True)
    assert p1.grad is not None and p1.grad is not slab.views[0]
    assert p2.grad is not None and p2.grad is not slab.views[1]
    assert torch.all(p1.grad == 1.5) and torch.all(p2.grad == 2.5)
    slab.slab.zero_()
    assert torch.all(p1.grad == 1.5) and torch.all(p2.grad == 2.5)

    slab2 = StaticGradSlab([p1, p2])
    p1.grad = None
    p2.grad = None
    slab2.detach_params(preserve_grads=True)
    assert p1.grad is None and p2.grad is None


def test_static_decoder_graph_cache_h200_4k5_no_recapture_thrash(monkeypatch):
    """Bug R6: alternating [8192, 8192, 4096] (official H200 4096x5) triggers 0 graph captures."""
    monkeypatch.setenv("HALO_STATIC_GRAPH_WARMUP_CALLS", "1")
    cache = StaticDecoderGraphCache()
    builds = 0
    w = nn.Parameter(torch.randn(4, 4))

    def builder():
        nonlocal builds
        builds += 1
        return StaticCompiledDecoderGraph(
            params=[w],
            x_sample=torch.zeros(1, 2, 4),
            cos_sample=None,
            sin_sample=None,
            num_layers=1,
            seeds_per_layer=1,
            overlap_mode="none",
            needs_dx_in=False,
            run_fwd_layers=lambda x, c, s, sd: (x @ w.t(), [x]),
            run_bwd_layers=lambda dy, sv, c, s, sd, ds, ov: None,
        )

    for _ in range(10):
        cache.observe_key(("8192",))
        cache.observe_key(("8192",))
        cache.observe_key(("4096",))
        assert cache.get_or_build(("4096",), builder) is None
    assert builds == 0

    cache2 = StaticDecoderGraphCache()
    builds2 = 0

    def builder2():
        nonlocal builds2
        builds2 += 1
        return builder()

    for _ in range(10):
        cache2.observe_key(("2048",))
        cache2.get_or_build(("2048",), builder2)
        cache2.observe_key(("2048",))
        cache2.get_or_build(("2048",), builder2)
        cache2.observe_key(("1024",))
        cache2.get_or_build(("1024",), builder2)
    assert builds2 <= 1


def test_static_graph_update_inputs_weakref_beats_aba_reuse():
    """Bug R7: fresh ephemeral cos/sin tensors always copy even if allocator reuses data_ptr."""
    w = nn.Parameter(torch.randn(4, 4))
    cos0 = torch.full((1, 2, 4), 1.0)
    sin0 = torch.full((1, 2, 4), 2.0)
    g = StaticCompiledDecoderGraph(
        params=[w],
        x_sample=torch.zeros(1, 2, 4),
        cos_sample=cos0,
        sin_sample=sin0,
        num_layers=1,
        seeds_per_layer=1,
        overlap_mode="none",
        needs_dx_in=False,
        run_fwd_layers=lambda x, c, s, sd: (x @ w.t(), [x]),
        run_bwd_layers=lambda dy, sv, c, s, sd, ds, ov: None,
    )
    for step in range(1, 5):
        c_tmp = torch.full((1, 2, 4), float(step))
        s_tmp = torch.full((1, 2, 4), float(step + 10))
        g.update_inputs(c_tmp, s_tmp, [[step]])
        assert torch.all(g.static_cos == float(step))
        assert torch.all(g.static_sin == float(step + 10))
        del c_tmp, s_tmp
        gc.collect()


def test_static_graph_update_inputs_inference_mode_safe():
    """Bug R8: inference_mode() cos/sin tensors without _version never raise RuntimeError."""
    w = nn.Parameter(torch.randn(4, 4))
    g = StaticCompiledDecoderGraph(
        params=[w],
        x_sample=torch.zeros(1, 2, 4),
        cos_sample=torch.zeros(1, 2, 4),
        sin_sample=torch.zeros(1, 2, 4),
        num_layers=1,
        seeds_per_layer=1,
        overlap_mode="none",
        needs_dx_in=False,
        run_fwd_layers=lambda x, c, s, sd: (x @ w.t(), [x]),
        run_bwd_layers=lambda dy, sv, c, s, sd, ds, ov: None,
    )
    with torch.inference_mode():
        c_inf = torch.full((1, 2, 4), 3.5)
        s_inf = torch.full((1, 2, 4), 4.5)
    g.update_inputs(c_inf, s_inf, [[7]])
    assert torch.all(g.static_cos == 3.5)
    assert torch.all(g.static_sin == 4.5)


def test_static_graph_in_flight_resets_when_forward_discarded():
    """Bug R10: discarding forward output without calling .backward() resets runner.in_flight."""
    w = nn.Parameter(torch.randn(4, 4))
    g = StaticCompiledDecoderGraph(
        params=[w],
        x_sample=torch.zeros(1, 2, 4),
        cos_sample=None,
        sin_sample=None,
        num_layers=1,
        seeds_per_layer=1,
        overlap_mode="none",
        needs_dx_in=False,
        run_fwd_layers=lambda x, c, s, sd: (x @ w.t(), [x]),
        run_bwd_layers=lambda dy, sv, c, s, sd, ds, ov: None,
    )
    x = torch.randn(1, 2, 4)
    out = g.apply(x, None, None, [[1]])
    assert g.in_flight is True
    del out
    gc.collect()
    assert g.in_flight is False


def test_static_graph_seed_host_ring_rotates_distinct_slots():
    """Async pinned seed host ring uses distinct slots across consecutive queued microbatches."""
    w = nn.Parameter(torch.randn(4, 4))
    g = StaticCompiledDecoderGraph(
        params=[w],
        x_sample=torch.zeros(1, 2, 4),
        cos_sample=None,
        sin_sample=None,
        num_layers=2,
        seeds_per_layer=2,
        overlap_mode="none",
        needs_dx_in=False,
        run_fwd_layers=lambda x, c, s, sd: (x @ w.t(), [x]),
        run_bwd_layers=lambda dy, sv, c, s, sd, ds, ov: None,
    )
    ptrs = []
    for step in range(70):
        g.update_inputs(None, None, [[step, step + 1], [step + 2, step + 3]])
        ptrs.append(g.static_seeds_host.data_ptr())
        assert int(g.static_seeds_dev[0, 0].item()) == step
    assert len(set(ptrs[:64])) == 64
    assert ptrs[64] == ptrs[0]


def test_nvfp4_graph_phase_table_multi_occurrence_and_warmup_reset():
    """Bug R2-Ext: multi-occurrence tiled slots stay periodic and warmup reset preserves newest amax."""
    owner = torch.zeros(4)
    s_attn = _WeightSlotState(
        owner_ref=weakref.ref(owner),
        owner_version=0,
        src_version=0,
        weight_global_scale=torch.tensor(1.0),
        amax_ring=torch.tensor([0, 0, 1065353216, 1056964608], dtype=torch.int32),
        s_glob_a_buf=torch.empty(()),
        ring_step=2,
        ring_initialized=True,
    )
    s_mlp = _WeightSlotState(
        owner_ref=weakref.ref(owner),
        owner_version=0,
        src_version=0,
        weight_global_scale=torch.tensor(1.0),
        amax_ring=torch.zeros((4,), dtype=torch.int32),
        s_glob_a_buf=torch.empty(()),
        ring_step=0,
        ring_initialized=True,
    )
    _seed_warmup_slot_to_step0(s_attn)
    assert s_attn.ring_step == 0 and int(s_attn.amax_ring[0].item()) == 1065353216
    assert int(s_attn.amax_ring[3].item()) == 1065353216

    tbl = Nvfp4GraphPhaseTable(torch.device("cpu"))
    p_attn = tbl.record_occurrence(s_attn)
    p_mlp0 = tbl.record_occurrence(s_mlp)
    p_mlp1 = tbl.record_occurrence(s_mlp)
    tbl.finalize()

    expected = [(0, 0, 1), (1, 2, 0), (2, 1, 2), (0, 0, 1)]
    for exp in expected:
        tbl.prepare_replay()
        assert (int(p_attn.item()), int(p_mlp0.item()), int(p_mlp1.item())) == exp
        tbl.commit_replay()
    assert len(tbl._phase_cache) == 3


def test_frozen_weight_version_key_same_address_rebind_and_inference_mode():
    """Bug R18: same-address weight.data rebind and inference_mode() tensors never hit stale FP8 packs."""
    backing = bytearray(128)
    w = nn.Parameter(torch.frombuffer(backing, dtype=torch.float32).view(8, 4), requires_grad=False)
    w.fill_(3.0)
    k0 = frozen_weight_version_key(w)
    other = torch.frombuffer(backing, dtype=torch.float32).view(8, 4)
    other.fill_(7.0)
    w.data = other
    k1 = frozen_weight_version_key(w)
    assert k1 != k0
    with torch.inference_mode():
        inf_w = w.clone()
        ki0 = frozen_weight_version_key(inf_w)
        ki1 = frozen_weight_version_key(inf_w)
    assert ki0 != ki1


def test_static_graph_update_inputs_aba_and_mutation_safety():
    p = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
    x0 = torch.randn(1, 4, 4, dtype=torch.bfloat16)
    c0 = torch.ones(1, 4, 4, dtype=torch.bfloat16)
    s0 = torch.zeros(1, 4, 4, dtype=torch.bfloat16)
    graph = StaticCompiledDecoderGraph(
        params=[p],
        x_sample=x0,
        cos_sample=c0,
        sin_sample=s0,
        num_layers=1,
        seeds_per_layer=4,
        overlap_mode="none",
        needs_dx_in=False,
        run_fwd_layers=lambda x, c, s, sd: (x, []),
        run_bwd_layers=lambda dy, sv, c, s, sd, st, ov: None,
    )
    c1 = torch.full((1, 4, 4), 2.0, dtype=torch.bfloat16)
    s1 = torch.full((1, 4, 4), 3.0, dtype=torch.bfloat16)
    graph.update_inputs(c1, s1, [[1, 2, 3, 4]])
    torch.testing.assert_close(graph.static_cos, c1)
    torch.testing.assert_close(graph.static_sin, s1)
    # In-place mutation bumps _version and must refresh static_cos/static_sin.
    c1.fill_(5.0)
    s1.fill_(6.0)
    graph.update_inputs(c1, s1, [[1, 2, 3, 4]])
    torch.testing.assert_close(graph.static_cos, c1)
    torch.testing.assert_close(graph.static_sin, s1)
    # Deleting c1/s1 and allocating fresh tensors must refresh even if allocator reuses storage addresses.
    del c1, s1
    c2 = torch.full((1, 4, 4), 7.0, dtype=torch.bfloat16)
    s2 = torch.full((1, 4, 4), 8.0, dtype=torch.bfloat16)
    graph.update_inputs(c2, s2, [[1, 2, 3, 4]])
    torch.testing.assert_close(graph.static_cos, c2)
    torch.testing.assert_close(graph.static_sin, s2)
    graph.release()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""Model-agnostic CPU unit tests for StaticGradSlab, StaticCompiledDecoderGraph, and device-seed dropout ABI."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from halo.kernels.lora_epilogues import fused_add_dropout_mm_, fused_drop_mm_fwd, stateless_dropout, stateless_dropout_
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

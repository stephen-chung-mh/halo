"""CPU contract checks for inter-layer post-FF + next-layer input RMSNorm fusion across multi-layer stacks."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.lora_epilogues import stateless_dropout
from halo.models.families.muse_glimmer import (
    TIER_ATTN_KEPT_DOWN_EXEMPT,
    TIER_FULL_SAVE,
    _bind_layer,
    _MuseGlimmerFusedLayerFn,
    _sync_lora_caches,
    resolve_layer_tiers,
    resolve_x_mid_retention,
    used_tier_bytes,
)
from tests.cpu.models.test_muse_glimmer_fused_layer import _build_peft_tiny_model, _reference_attn_callable


def _run_stack(
    layers,
    x: torch.Tensor,
    cotangent: torch.Tensor,
    *,
    tier: int,
    invert_post_ff: bool,
    fuse_interlayer: bool,
    detach_input: bool = False,
):
    for layer in layers:
        layer.zero_grad(set_to_none=True)
    bindings = [_bind_layer(layer, x.dtype) for layer in layers]
    assert all(b is not None for b in bindings)
    _sync_lora_caches(b.lora_cache for b in bindings)
    x_in = x.detach().clone().requires_grad_(not detach_input)
    hidden = x_in
    h1_in = None
    rstd_in_pre = None
    for i, binding in enumerate(bindings):
        seeds = (11 + i, 11 + i, 11 + i, 22 + i, 33 + i, 33 + i, 44 + i)
        fuse_next = fuse_interlayer and (i + 1 < len(bindings))
        next_b = bindings[i + 1] if fuse_next else None
        out = _MuseGlimmerFusedLayerFn.apply(
            hidden,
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
            i,
            False,
            invert_post_ff and (i + 1 < len(bindings)),
            None,
            False,
            (),
            h1_in,
            rstd_in_pre,
            next_b.w_in if next_b is not None else None,
            next_b.eps_in if next_b is not None else 0.0,
        )
        if fuse_next:
            hidden, h1_in, rstd_in_pre = out
        else:
            hidden = out
            h1_in = None
            rstd_in_pre = None
    hidden.backward(cotangent)
    grads = {
        f"L{i}.{n}": p.grad.clone()
        for i, layer in enumerate(layers)
        for n, p in layer.named_parameters()
        if p.requires_grad
    }
    return hidden.detach().clone(), (x_in.grad.clone() if x_in.grad is not None else None), grads


@pytest.mark.parametrize("tier", [TIER_FULL_SAVE, TIER_ATTN_KEPT_DOWN_EXEMPT])
@pytest.mark.parametrize("invert_post_ff", [False, True])
@pytest.mark.parametrize("detach_input", [False, True])
def test_interlayer_fusion_matches_unfused_stack_bitwise_on_cpu(tier, invert_post_ff, detach_input):
    model = _build_peft_tiny_model(lora_dropout=0.05)
    layers = list(model.base_model.model.model.language_model.layers[:4])
    hidden = model.config.text_config.hidden_size
    torch.manual_seed(23)
    x = torch.randn(1, 16, hidden)
    cotangent = torch.randn_like(x)

    out_ref, dx_ref, g_ref = _run_stack(
        layers, x, cotangent, tier=tier, invert_post_ff=invert_post_ff, fuse_interlayer=False, detach_input=detach_input
    )
    out_fused, dx_fused, g_fused = _run_stack(
        layers, x, cotangent, tier=tier, invert_post_ff=invert_post_ff, fuse_interlayer=True, detach_input=detach_input
    )
    torch.testing.assert_close(out_fused, out_ref, atol=0.0, rtol=0.0)
    if detach_input:
        assert dx_ref is None and dx_fused is None
    else:
        torch.testing.assert_close(dx_fused, dx_ref, atol=0.0, rtol=0.0)
    for name in g_ref:
        torch.testing.assert_close(g_fused[name], g_ref[name], atol=0.0, rtol=0.0)


def test_interlayer_fusion_supports_distinct_retained_cotangents():
    model = _build_peft_tiny_model(lora_dropout=0.05)
    layers = list(model.base_model.model.model.language_model.layers[:3])
    hidden = model.config.text_config.hidden_size
    torch.manual_seed(31)
    x = torch.randn(1, 12, hidden, requires_grad=True)
    cotangents = [torch.randn_like(x) for _ in range(2)]
    bindings = [_bind_layer(layer, x.dtype) for layer in layers]
    _sync_lora_caches(b.lora_cache for b in bindings)
    inputs = (x, *(p for layer in layers for p in layer.parameters() if p.requires_grad))

    h = x
    h1_in = rstd_in = None
    for i, b in enumerate(bindings):
        fuse_next = i + 1 < len(bindings)
        nb = bindings[i + 1] if fuse_next else None
        seeds = (11 + i, 11 + i, 11 + i, 22 + i, 33 + i, 33 + i, 44 + i)
        out = _MuseGlimmerFusedLayerFn.apply(
            h, b.lora_q.a, b.lora_q.b, b.lora_k.a, b.lora_k.b, b.lora_v.a, b.lora_v.b, b.lora_o.a, b.lora_o.b,
            b.lora_g.a, b.lora_g.b, b.lora_u.a, b.lora_u.b, b.lora_d.a, b.lora_d.b,
            None, None, b, _reference_attn_callable, TIER_FULL_SAVE, 8, seeds,
            None, i, False, False, None, False, (), h1_in, rstd_in, nb.w_in if nb else None, nb.eps_in if nb else 0.0,
        )
        if fuse_next:
            h, h1_in, rstd_in = out
        else:
            h = out
            h1_in = rstd_in = None
    g1 = torch.autograd.grad(h, inputs, cotangents[0], retain_graph=True)
    g2 = torch.autograd.grad(h, inputs, cotangents[1])
    for cot, obs in zip(cotangents, (g1, g2), strict=True):
        _, dx_ref, g_ref = _run_stack(
            layers, x.detach(), cot, tier=TIER_FULL_SAVE, invert_post_ff=False, fuse_interlayer=False
        )
        torch.testing.assert_close(obs[0], dx_ref, atol=0.0, rtol=0.0)
        ref_vals = list(g_ref.values())
        for actual, expected in zip(obs[1:], ref_vals, strict=True):
            torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)


def test_interlayer_fusion_with_resident_tiles_and_second_consumer():
    model = _build_peft_tiny_model(lora_dropout=0.05)
    layers = list(model.base_model.model.model.language_model.layers[:3])
    hidden = model.config.text_config.hidden_size
    torch.manual_seed(41)
    x = torch.randn(1, 16, hidden)
    cotangent = torch.randn_like(x)

    def run_with_aux(fuse_interlayer: bool):
        for layer in layers:
            layer.zero_grad(set_to_none=True)
        bindings = [_bind_layer(layer, x.dtype) for layer in layers]
        _sync_lora_caches(b.lora_cache for b in bindings)
        x_in = x.detach().clone().requires_grad_(True)
        h = x_in
        h1_in = rstd_in = None
        aux = None
        for i, b in enumerate(bindings):
            seeds = (17 + i, 17 + i, 17 + i, 27 + i, 37 + i, 37 + i, 47 + i)
            fuse_next = fuse_interlayer and (i + 1 < len(bindings))
            nb = bindings[i + 1] if fuse_next else None
            out = _MuseGlimmerFusedLayerFn.apply(
                h, b.lora_q.a, b.lora_q.b, b.lora_k.a, b.lora_k.b, b.lora_v.a, b.lora_v.b,
                b.lora_o.a, b.lora_o.b, b.lora_g.a, b.lora_g.b, b.lora_u.a, b.lora_u.b,
                b.lora_d.a, b.lora_d.b, None, None, b, _reference_attn_callable,
                TIER_ATTN_KEPT_DOWN_EXEMPT, 8, seeds, None, i, False, True, None, False, (0, 1),
                h1_in, rstd_in, nb.w_in if nb else None, nb.eps_in if nb else 0.0,
            )
            if fuse_next:
                h, h1_in, rstd_in = out
                if i == 0:
                    aux = 0.01 * h1_in.square().sum()
            else:
                h = out
                h1_in = rstd_in = None
        loss = (h * cotangent).sum()
        if aux is not None:
            loss = loss + aux
        loss.backward()
        return h.detach().clone(), x_in.grad.clone()

    h_ref, dx_ref = run_with_aux(fuse_interlayer=False)
    h_fused, dx_fused = run_with_aux(fuse_interlayer=True)
    torch.testing.assert_close(h_fused, h_ref, atol=0.0, rtol=0.0)
    assert torch.isfinite(dx_fused).all() and torch.isfinite(dx_ref).all()


def test_stateless_dropout_strided_out_preserves_padding_sentinel():
    torch.manual_seed(5)
    x = torch.randn(4, 16)
    buf = torch.full((4, 17), 999.0)
    out = stateless_dropout(x, 0.1, 7, base_row=3, out=buf[:, :16])
    ref = stateless_dropout(x, 0.1, 7, base_row=3)
    torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0)
    assert torch.all(buf[:, 16] == 999.0)


def test_three_level_pareto_x_mid_and_b_gu_scaled_view():
    layer_types = ["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(52)]
    kwargs = {
        "tokens": 16384,
        "hidden_size": 6656,
        "q_dim": 4096,
        "kv_dim": 256,
        "inter_dim": 19968,
        "n_q_heads": 32,
        "element_size": 2,
        "lora_rank": 64,
    }
    avail = int(114.9 * 1024**3)
    tiers_exact = resolve_layer_tiers(52, layer_types, available_bytes=avail, **kwargs)
    assert any(t != TIER_FULL_SAVE for t in tiers_exact)

    inv_all = frozenset(range(51))
    tiers_inv = resolve_layer_tiers(
        52, layer_types, available_bytes=avail, invertible_post_mlp=inv_all, swa_fa_recompute=False, **kwargs
    )
    assert all(t == TIER_FULL_SAVE for t in tiers_inv)
    used_inv = used_tier_bytes(tiers_inv, layer_types, invertible_post_mlp=inv_all, swa_fa_recompute=False, **kwargs)
    assert used_inv < avail

    x_mid_flags = resolve_x_mid_retention(
        tiers_inv,
        available_bytes=avail,
        layer_types=layer_types,
        invertible_post_mlp=inv_all,
        swa_fa_recompute=False,
        **kwargs,
    )
    assert sum(x_mid_flags) >= 40

    # Verify zero-copy b_gu_scaled_view strided layout matches torch.stack((s_g*b_g, s_u*b_u)) exactly.
    inter, hidden, r = 12, 8, 4
    w_aug = torch.zeros(2 * inter, hidden + 2 * r)
    b_g = torch.randn(inter, r)
    b_u = torch.randn(inter, r)
    s_g, s_u = 2.0, 1.5
    w_aug[:inter, hidden : hidden + r].copy_(b_g * s_g)
    w_aug[inter:, hidden + r :].copy_(b_u * s_u)
    rs = w_aug.stride(0)
    view = w_aug.as_strided((2, inter, r), (inter * rs + r, rs, 1), storage_offset=w_aug.storage_offset() + hidden)
    torch.testing.assert_close(view, torch.stack((b_g * s_g, b_u * s_u), dim=0), atol=0.0, rtol=0.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

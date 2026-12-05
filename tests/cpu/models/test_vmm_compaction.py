"""Unit tests for VMM compaction and phase-segregated initialization planners."""

from __future__ import annotations

from fractions import Fraction

import pytest

from halo.models.vmm_compaction import (
    K_LARGE_VMM_CHUNK_BYTES,
    K_MIN_ALIGN_BYTES,
    LayerWeightSpec,
    check_two_slab_alignment,
    multistream_record_stream_debt_bytes,
    plan_domino_pack_order,
    vmm_expected_trapped_bytes,
)

MIB = 1024 * 1024


def test_vmm_expected_trapped_bytes_exact_identities():
    c = K_LARGE_VMM_CHUNK_BYTES
    a = K_MIN_ALIGN_BYTES

    # Sub-page hole (< 20 MiB): 0 pages unmappable, trapped == W deterministically.
    m_sub, v_sub, m_tail = vmm_expected_trapped_bytes(10 * MIB)
    assert m_sub == Fraction(10 * MIB, 1)
    assert v_sub == Fraction(0, 1)
    assert m_tail == Fraction(c - a, 2)

    # Super-page holes (>= 20 MiB): mean identically C - a independent of W; var == (r + a)(C - r - a).
    for w in (20 * MIB, 30 * MIB, int(55.25 * MIB), 507 * MIB, 40 * MIB - a):
        m_int, v_int, t_mean = vmm_expected_trapped_bytes(w)
        r = w % c
        assert m_int == Fraction(c - a, 1)
        assert v_int == Fraction((r + a) * (c - r - a), 1)
        assert t_mean == Fraction(c - a, 2)


def test_order_agnostic_domino_plan_muse_glimmer_both_orders():
    h, q, kv, g, inter = 6656, 4096, 256, 4096, 19968
    bpe = 2
    specs = {
        "input_layernorm": LayerWeightSpec("input_layernorm", h * bpe, None),
        "wq": LayerWeightSpec("q_proj", q * h * bpe, "qkvg"),
        "wk": LayerWeightSpec("k_proj", kv * h * bpe, "qkvg"),
        "wv": LayerWeightSpec("v_proj", kv * h * bpe, "qkvg"),
        "wg": LayerWeightSpec("attn_gate", g * h * bpe, "qkvg"),
        "wo": LayerWeightSpec("o_proj", h * q * bpe, None),
        "post_attn_norm": LayerWeightSpec("post_attn_norm", h * bpe, None),
        "w_gate": LayerWeightSpec("mlp_gate", inter * h * bpe, "gu"),
        "w_up": LayerWeightSpec("mlp_up", inter * h * bpe, "gu"),
        "w_down": LayerWeightSpec("mlp_down", h * inter * bpe, None),
    }
    init_keys = ("input_layernorm", "wq", "wk", "wv", "wg", "wo", "post_attn_norm", "w_gate", "w_up", "w_down")
    alpha_keys = ("input_layernorm", "w_down", "w_gate", "w_up", "post_attn_norm", "wg", "wk", "wo", "wq", "wv")
    module_init = [specs[k] for k in init_keys]
    alpha_order = [specs[k] for k in alpha_keys]

    # Without o_proj relocation: module_init closes with k=2 (< 5C), but safetensors_alpha FAILS!
    p_init_no = plan_domino_pack_order(module_init, relocate_intervening_barriers=False)
    p_alpha_no = plan_domino_pack_order(alpha_order, relocate_intervening_barriers=False)
    assert p_init_no.order_agnostic_closed is True
    assert p_init_no.post_empty_cache_upper_bound_bytes == 5 * K_LARGE_VMM_CHUNK_BYTES
    assert p_alpha_no.order_agnostic_closed is False

    # With o_proj relocation: BOTH orders close into ONE 669.5 MiB cavity (< 3C clean, < 5C after embed offload)!
    for order in (module_init, alpha_order):
        plan = plan_domino_pack_order(order, relocate_intervening_barriers=True)
        assert plan.order_agnostic_closed is True
        assert plan.relocated_barriers == ("o_proj",)
        assert plan.coalesced_cavity_bytes == int(669.5 * MIB)
        assert plan.post_empty_cache_upper_bound_bytes == 3 * K_LARGE_VMM_CHUNK_BYTES
        plan_emb = plan_domino_pack_order(order, relocate_intervening_barriers=True, has_prior_freed_hole=True)
        assert plan_emb.post_empty_cache_upper_bound_bytes == 5 * K_LARGE_VMM_CHUNK_BYTES


def test_two_slab_muse_glimmer_lora_alignment_and_multistream_debt():
    h, q, kv, inter = 6656, 4096, 256, 19968
    r = 64
    per_layer = [
        r * h, q * r, r * h, kv * r, r * h, kv * r, r * q, h * r, r * h, inter * r, r * h, inter * r, r * inter, h * r
    ]
    all_728 = per_layer * 52
    assert len(all_728) == 728
    zero_pad, slab_bytes = check_two_slab_alignment(all_728, elem_bytes=2, align_bytes=512)
    assert zero_pad is True
    assert slab_bytes == sum(all_728) * 2
    assert slab_bytes == 766_771_200  # 731.25 MiB per moment slab -> 1.428 GiB for (m, v)

    # Non-multiple triggers padding detection cleanly.
    zero_pad_bad, padded = check_two_slab_alignment([100], elem_bytes=2, align_bytes=512)
    assert zero_pad_bad is False and padded == 512

    # Theorem 4 lower bounds at 2496 MiB, k=4, S1=2: Case B = 5*B (12.1875 GiB), Case A = 4*B (9.75 GiB).
    assert multistream_record_stream_debt_bytes(2496 * MIB, 4, stream1_prefetch_slots=2) == 5 * 2496 * MIB
    assert (
        multistream_record_stream_debt_bytes(2496 * MIB, 4, stream1_prefetch_slots=2, symmetric_record_stream=False)
        == 4 * 2496 * MIB
    )


def test_vmm_compaction_edge_cases_and_validation():
    empty_plan = plan_domino_pack_order([])
    assert empty_plan.order_agnostic_closed is True and empty_plan.coalesced_cavity_bytes == 0

    for bad_call in (
        lambda: vmm_expected_trapped_bytes(0),
        lambda: vmm_expected_trapped_bytes(513),
        lambda: vmm_expected_trapped_bytes(MIB, chunk_bytes=1000, align_bytes=512),
        lambda: check_two_slab_alignment([-1]),
        lambda: multistream_record_stream_debt_bytes(MIB, 0),
    ):
        with pytest.raises(ValueError):
            bad_call()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))



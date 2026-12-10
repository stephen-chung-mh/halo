"""CPU unit tests for ``halo.kernels.lowp.nvfp4_adjoint`` (packing, SWIZZLE_32_4_4, cache invalidation, fallbacks)."""

from __future__ import annotations

import pytest
import torch

from halo.env import env_pinned
from halo.kernels.lowp.nvfp4_adjoint import (
    NVFP4_W_AUG_GAUGE,
    NVFP4_W_AUG_GAUGE_INV,
    _allocate_nvfp4_activation,
    _encode_e2m1_ties_to_even,
    _nvfp4_frobenius_energy_ratio,
    _nvfp4_scaled_mm,
    clear_nvfp4_bwd_cache,
    estimate_nvfp4_weight_bytes,
    get_or_pack_nvfp4_weight,
    nvfp4_bwd_mode,
    nvfp4_bwd_uses,
    nvfp4_frozen_bwd_mm,
    nvfp4_w_aug_enabled,
    nvfp4_w_bwd_aug_enabled,
    pack_nvfp4_bwd_lora_b_slice_ref,
    pack_nvfp4_tail_slice,
    pack_nvfp4_weight_mse,
    set_nvfp4_bwd_cache_limit,
    supports_nvfp4_adjoint,
    swizzle_nvfp4_scales,
)

_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _unswizzle_nvfp4_scales(sf_swizzled: torch.Tensor) -> torch.Tensor:
    r_pad, k_sf_pad = sf_swizzled.shape
    return (
        sf_swizzled.reshape(r_pad // 128, k_sf_pad // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(r_pad, k_sf_pad)
    )


def _dequantize_packed_nvfp4(q_u8: torch.Tensor, scales_swiz: torch.Tensor, s_glob: torch.Tensor) -> torch.Tensor:
    n_dim, half_k = q_u8.shape
    k_dim = half_k * 2
    low = (q_u8 & 0x0F).to(torch.long)
    high = ((q_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((_E2M1_LUT[low], _E2M1_LUT[high]), dim=-1).reshape(n_dim, k_dim // 16, 16)
    sf_lin = _unswizzle_nvfp4_scales(scales_swiz)[:n_dim, : k_dim // 16].float()
    return (vals * (sf_lin * s_glob.float()).unsqueeze(-1)).reshape(n_dim, k_dim)


def test_env_mode_parsing_and_cpu_support():
    assert not supports_nvfp4_adjoint(torch.device("cpu"))
    with env_pinned("HALO_NVFP4_FROZEN_BWD", ""):
        assert nvfp4_bwd_mode() == "auto"
    for raw, expected in [
        ("off", "off"),
        ("0", "off"),
        ("false", "off"),
        ("auto", "auto"),
        ("1", "all"),
        ("on", "all"),
        ("all", "all"),
        ("mlp", "mlp"),
        ("down", "down"),
        ("mlp_dyn", "mlp_dyn"),
        ("all_dyn", "all_dyn"),
        ("down_dyn", "down_dyn"),
        ("invalid_spelling", "off"),
    ]:
        with env_pinned("HALO_NVFP4_FROZEN_BWD", raw):
            assert nvfp4_bwd_mode() == expected
    with env_pinned("HALO_NVFP4_FROZEN_BWD", "all"):
        assert not nvfp4_bwd_uses("down", torch.device("cpu"))


def test_swizzle_matches_triton_direct_formula():
    r_pad, k_sf_pad = 256, 12
    sf = torch.arange(r_pad * k_sf_pad, dtype=torch.int32).reshape(r_pad, k_sf_pad)
    swiz = swizzle_nvfp4_scales(sf).reshape(-1)
    assert torch.equal(_unswizzle_nvfp4_scales(swiz.reshape(r_pad, k_sf_pad)), sf)
    for pid_m in range(r_pad // 32):
        for pid_k in range(k_sf_pad // 4):
            tile_base = ((pid_m // 4) * (k_sf_pad // 4) + pid_k) * 512 + (pid_m % 4) * 4
            for m_local in range(32):
                for g_local in range(4):
                    idx = tile_base + m_local * 16 + g_local
                    assert int(swiz[idx]) == int(sf[pid_m * 32 + m_local, pid_k * 4 + g_local])

    with pytest.raises(ValueError, match="SWIZZLE_32_4_4"):
        swizzle_nvfp4_scales(torch.zeros((64, 4), dtype=torch.float8_e4m3fn))


def test_e2m1_ties_to_even_and_mse_packing_beats_absmax():
    midpoints = torch.tensor([0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, -5.0])
    _, vals = _encode_e2m1_ties_to_even(midpoints)
    expected = torch.tensor([0.0, -0.0, 1.0, -1.0, 1.0, -1.0, 2.0, -2.0, 2.0, -2.0, 4.0, -4.0, 4.0, -4.0])
    assert torch.equal(vals, expected)

    torch.manual_seed(0)
    weight_kn = torch.randn(128, 192, dtype=torch.bfloat16) * 0.05
    q_mse, sf_mse, sg_mse = pack_nvfp4_weight_mse(weight_kn)
    q_abs, sf_abs, sg_abs = pack_nvfp4_weight_mse(weight_kn, alphas=(1.0,))
    assert q_mse.shape == (192, 64)
    assert sf_mse.shape == (256, 8)
    assert sg_mse.shape == ()

    ref = weight_kn.t().float()
    err_mse = float((_dequantize_packed_nvfp4(q_mse, sf_mse, sg_mse) - ref).norm() / ref.norm())
    err_abs = float((_dequantize_packed_nvfp4(q_abs, sf_abs, sg_abs) - ref).norm() / ref.norm())
    assert err_mse < err_abs
    assert err_mse < 0.11


def test_dual_side_version_invalidation_and_cpu_mm_fallback():
    clear_nvfp4_bwd_cache()
    torch.manual_seed(1)
    base = torch.randn(128, 64, dtype=torch.bfloat16)
    weight_kn = base.t()

    e1 = get_or_pack_nvfp4_weight(weight_kn)
    e2 = get_or_pack_nvfp4_weight(weight_kn)
    assert e1 is e2

    # Source mutation invalidates cached payload.
    base.mul_(0.5)
    e3 = get_or_pack_nvfp4_weight(weight_kn)
    assert e3 is not e1

    # Packed-side mutation also invalidates cached payload.
    e3.scales.zero_()
    e4 = get_or_pack_nvfp4_weight(weight_kn)
    assert e4 is not e3

    clear_nvfp4_bwd_cache()
    e5 = get_or_pack_nvfp4_weight(weight_kn)
    assert e5 is not e4
    clear_nvfp4_bwd_cache()

    grad_out = torch.randn(32, 64, dtype=torch.bfloat16)
    expected = torch.mm(grad_out, weight_kn)
    with env_pinned("HALO_NVFP4_FROZEN_BWD", "all"):
        actual = nvfp4_frozen_bwd_mm(grad_out, weight_kn, role="down")
        out_buf = torch.empty_like(expected)
        returned = nvfp4_frozen_bwd_mm(grad_out, weight_kn, role="down", out=out_buf)
    assert torch.equal(actual, expected)
    assert returned is out_buf
    assert torch.equal(out_buf, expected)


def test_bounded_lru_evicts_payloads_while_preserving_slot_state():
    clear_nvfp4_bwd_cache()
    torch.manual_seed(2)
    w1 = torch.randn(64, 128, dtype=torch.bfloat16)
    w2 = torch.randn(64, 128, dtype=torch.bfloat16)
    w3 = torch.randn(64, 128, dtype=torch.bfloat16)
    assert estimate_nvfp4_weight_bytes(w1) == 128 * 32 + 128 * 4

    set_nvfp4_bwd_cache_limit(2)
    e1 = get_or_pack_nvfp4_weight(w1)
    e2 = get_or_pack_nvfp4_weight(w2)
    # Re-touch w1 so w2 becomes least-recently-used.
    assert get_or_pack_nvfp4_weight(w1) is e1
    e3 = get_or_pack_nvfp4_weight(w3)
    assert get_or_pack_nvfp4_weight(w1) is e1
    assert get_or_pack_nvfp4_weight(w3) is e3
    # w2 payload was evicted and repacked, while its lightweight slot state (ring + weight global scale) survived.
    e2_repacked = get_or_pack_nvfp4_weight(w2)
    assert e2_repacked is not e2
    assert e2_repacked.slot is e2.slot
    clear_nvfp4_bwd_cache()


def test_nvfp4_non_multiple_of_16_rows_falls_back_to_exact_mm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule 3(b): non-multiple-of-16 hidden shapes must fall back to exact ``torch.mm`` before NVFP4 quantization."""
    monkeypatch.setenv("HALO_NVFP4_FROZEN_BWD", "all")
    monkeypatch.setattr("halo.kernels.lowp.nvfp4_adjoint.supports_nvfp4_adjoint", lambda _dev: True)
    dy = torch.randn(20, 64, dtype=torch.bfloat16)
    w_kn = torch.randn(64, 32, dtype=torch.bfloat16)
    out = nvfp4_frozen_bwd_mm(dy, w_kn, role="down")
    assert torch.equal(out, torch.mm(dy, w_kn))


def test_non_multiple_of_16_rows_fallback_cleanly():
    """Non-multiple-of-16 hidden test shapes must fall back cleanly when BF16 weights are resident."""
    torch.manual_seed(4)
    w = torch.randn(64, 32, dtype=torch.bfloat16)
    with env_pinned("HALO_NVFP4_FROZEN_BWD", "all"):
        for m in (7, 17, 25, 31):
            g = torch.randn(m, 64, dtype=torch.bfloat16)
            assert torch.equal(nvfp4_frozen_bwd_mm(g, w, role="down"), torch.mm(g, w))


def test_prepare_nvfp4_delayed_prequant_guards_and_swizzle_identity():
    """Pre-quantization plan rejects CPU/uninitialized/unaligned shapes and 1D SWIZZLE_32_4_4 matches 2D exactly."""
    from halo.kernels.lowp.nvfp4_adjoint import prepare_nvfp4_delayed_prequant  # noqa: PLC0415

    assert prepare_nvfp4_delayed_prequant(None, 128, device=torch.device("cpu")) is None
    w = torch.randn(64, 32, dtype=torch.bfloat16)
    entry = get_or_pack_nvfp4_weight(w)
    assert prepare_nvfp4_delayed_prequant(entry, 128, device=torch.device("cpu")) is None
    assert prepare_nvfp4_delayed_prequant(entry, 17, device=torch.device("cpu")) is None

    # Exact algebraic equivalence between pointwise 1D SWIZZLE_32_4_4 and 2D BLOCK_M=32 tiled SWIZZLE_32_4_4.
    for m_dim, k_dim in ((16, 64), (128, 4096), (256, 6656), (128, 8704)):
        k_sf_pad = ((k_dim // 16 + 3) // 4) * 4
        for r in (0, 1, 15, 31, 32, 63, 64, 95, 96, 127, m_dim - 1):
            if r >= m_dim:
                continue
            pid_m, m_local = r // 32, r % 32
            for g in (0, 1, 3, 4, 7, k_dim // 16 - 1):
                g_tile, g_in = g // 4, g % 4
                idx_2d = ((pid_m // 4) * (k_sf_pad // 4) + g_tile) * 512 + (pid_m % 4) * 4 + m_local * 16 + g_in
                idx_1d = ((r // 128) * (k_sf_pad // 4) + g_tile) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + g_in
                assert idx_1d == idx_2d


def test_quantize_nvfp4_prefix_and_gate_bwd_guards():
    """Split-producer prefix quantizer and gate-only NVFP4/Layer-0 backward validate shapes and match CPU ref."""
    from halo.kernels.lowp.nvfp4_adjoint import Nvfp4DelayedPrequantPlan, quantize_nvfp4_prefix  # noqa: PLC0415
    from halo.kernels.muse_glimmer import fused_attn_sigmoid_gate_bwd  # noqa: PLC0415

    plan = Nvfp4DelayedPrequantPlan(
        out_q=torch.empty((16, 128), dtype=torch.uint8),
        out_sf=torch.zeros((128, 16), dtype=torch.float8_e4m3fn),
        ring=torch.zeros((4,), dtype=torch.int32),
        s_glob_buf=torch.empty((), dtype=torch.float32),
        step_ptr=torch.zeros((1,), dtype=torch.int32),
        k_sf_pad=16,
        headroom=16.0,
        advance_step=False,
    )
    with pytest.raises(ValueError, match="quantize_nvfp4_prefix"):
        quantize_nvfp4_prefix(torch.randn(16, 128, dtype=torch.bfloat16), plan)

    torch.manual_seed(7)
    d_gated = torch.randn(8, 64, dtype=torch.bfloat16)
    attn_out = torch.randn(8, 64, dtype=torch.bfloat16)
    gate_pre = torch.randn(8, 64, dtype=torch.bfloat16)
    dg_dest = torch.empty_like(d_gated)
    d1, d2 = d_gated.clone(), d_gated.clone()
    da_full = fused_attn_sigmoid_gate_bwd(
        d1, attn_out, gate_pre, dg_dest, recompute_gated_inplace=True, drop_p=0.1, drop_seed=3
    )
    da_nodg = fused_attn_sigmoid_gate_bwd(
        d2, attn_out, gate_pre, None, recompute_gated_inplace=True, drop_p=0.1, drop_seed=3
    )
    assert torch.equal(da_nodg, da_full)
    assert torch.equal(d2, d1)
    with pytest.raises(ValueError, match="nvfp4_plan gate backward"):
        fused_attn_sigmoid_gate_bwd(d_gated.clone(), attn_out, gate_pre, None, nvfp4_plan=plan, nvfp4_col_offset=128)

    from halo.kernels.lowp.nvfp4_adjoint import Nvfp4GraphPhaseTable, _const_step_ptr  # noqa: PLC0415

    # Regression guard: phase table must pre-allocate outside CUDA Graph capture with 16 B-aligned step_ptr rows.
    tbl = Nvfp4GraphPhaseTable(torch.device("cpu"))
    assert len(tbl._slabs) == 1 and tbl._slabs[0].numel() >= 512
    slot = get_or_pack_nvfp4_weight(torch.randn(64, 32, dtype=torch.bfloat16)).slot
    p0 = tbl.record_occurrence(slot)
    p1 = tbl.record_occurrence(slot)
    assert p0.data_ptr() == tbl._slabs[0].data_ptr()
    assert p0.data_ptr() % 16 == 0 and p1.data_ptr() % 16 == 0
    for mod3 in (0, 1, 2):
        assert _const_step_ptr(torch.device("cpu"), mod3).data_ptr() % 16 == 0


def test_nvfp4_fwd_mode_prefix_and_guards():
    """Forward NVFP4 env parsing, early-depth prefix scaling, and CPU non-Blackwell fallback guards."""
    from halo.kernels.lowp.nvfp4_adjoint import (  # noqa: PLC0415
        nvfp4_fwd_enabled,
        nvfp4_fwd_mode,
        nvfp4_fwd_prefix_layers,
        nvfp4_fwd_uses,
        nvfp4_weight_pack_mode,
        pack_nvfp4_fwd_weight,
    )

    with env_pinned("HALO_NVFP4_WEIGHT_PACK", ""):
        assert nvfp4_weight_pack_mode() == "bi8"
    with env_pinned("HALO_NVFP4_WEIGHT_PACK", "prod5"):
        assert nvfp4_weight_pack_mode() == "prod5"
    with env_pinned("HALO_NVFP4_FROZEN_FWD", ""):
        assert nvfp4_fwd_mode() == "auto"
    for raw, expected in (
        ("off", "off"),
        ("0", "off"),
        ("auto", "auto"),
        ("gu_prefix", "gu_prefix"),
        ("mlp_prefix", "mlp_prefix"),
        ("all", "mlp_prefix"),
        ("1", "mlp_prefix"),
        ("bogus", "off"),
    ):
        with env_pinned("HALO_NVFP4_FROZEN_FWD", raw):
            assert nvfp4_fwd_mode() == expected
    assert nvfp4_fwd_prefix_layers(0) == 0
    assert nvfp4_fwd_prefix_layers(4) == 1
    assert nvfp4_fwd_prefix_layers(52) == 16
    with env_pinned("HALO_NVFP4_FROZEN_FWD", "mlp_prefix"):
        assert not nvfp4_fwd_enabled(torch.device("cpu"))
        assert not nvfp4_fwd_uses("gu", 0, 52, torch.device("cpu"))
    assert pack_nvfp4_fwd_weight(torch.randn(32, 64, dtype=torch.bfloat16)) is None

    # Offloading changes the data address. A live layer must still find its own slot afterwards.
    from halo.kernels.lowp.nvfp4_adjoint import _cache_key  # noqa: PLC0415

    w1 = torch.empty((32, 64), dtype=torch.bfloat16)
    w2 = torch.empty((32, 64), dtype=torch.bfloat16)
    original_key = _cache_key(w1)
    w1.untyped_storage().resize_(0)
    w2.untyped_storage().resize_(0)
    assert w1.untyped_storage().data_ptr() == 0 and w2.untyped_storage().data_ptr() == 0
    assert _cache_key(w1) == original_key
    assert _cache_key(w1) != _cache_key(w2)

    # Data-free spherical energy conservation ratio restores MMSE weight clipping norm shrinkage (g_glob > 1.0).
    from halo.kernels.lowp.nvfp4_adjoint import _nvfp4_frobenius_energy_ratio, pack_nvfp4_weight_mse  # noqa: PLC0415

    torch.manual_seed(11)
    w_kn = torch.randn((64, 128), dtype=torch.bfloat16)
    q_u8, scales, s_glob = pack_nvfp4_weight_mse(w_kn)
    g_glob = _nvfp4_frobenius_energy_ratio(w_kn, q_u8, scales, s_glob)
    assert g_glob.ndim == 0 and 1.001 <= float(g_glob.item()) <= 1.05

    # Small-token sticky guard + 16-alignment guard in _resolve_effective_nvfp4_fwd_mode.
    from types import SimpleNamespace  # noqa: PLC0415

    import halo.models.families.muse_glimmer as mg  # noqa: PLC0415

    dummy_layers = [SimpleNamespace()]
    orig_en = mg.nvfp4_fwd_enabled
    try:
        mg.nvfp4_fwd_enabled = lambda _dev: True
        with env_pinned("HALO_NVFP4_FROZEN_FWD", "mlp_prefix"):
            assert (
                mg._resolve_effective_nvfp4_fwd_mode(
                    dummy_layers, fp8_mode="all", tokens=512, device=torch.device("cpu")
                )
                == "off"
            )
            assert (
                mg._resolve_effective_nvfp4_fwd_mode(
                    dummy_layers, fp8_mode="all", tokens=1000, device=torch.device("cpu")
                )
                == "off"
            )
            assert (
                mg._resolve_effective_nvfp4_fwd_mode(
                    dummy_layers, fp8_mode="all", tokens=1024, device=torch.device("cpu")
                )
                == "mlp_prefix"
            )
            assert (
                mg._resolve_effective_nvfp4_fwd_mode(
                    dummy_layers, fp8_mode="all", tokens=4096, device=torch.device("cpu")
                )
                == "mlp_prefix"
            )
            with env_pinned("HALO_NVFP4_FWD_MIN_TOKENS", "1536"):
                assert (
                    mg._resolve_effective_nvfp4_fwd_mode(
                        dummy_layers, fp8_mode="all", tokens=1024, device=torch.device("cpu")
                    )
                    == "off"
                )
                setattr(dummy_layers[0], mg._FP8_PACK_ATTR, (None, SimpleNamespace(nvfp4_fwd_mode="mlp_prefix")))
                assert (
                    mg._resolve_effective_nvfp4_fwd_mode(
                        dummy_layers, fp8_mode="all", tokens=1024, device=torch.device("cpu")
                    )
                    == "mlp_prefix"
                )
            assert (
                mg._resolve_effective_nvfp4_fwd_mode(
                    dummy_layers, fp8_mode="all", tokens=512, device=torch.device("cpu")
                )
                == "mlp_prefix"
            )
            assert (
                mg._resolve_effective_nvfp4_fwd_mode(
                    dummy_layers, fp8_mode="all", tokens=1000, device=torch.device("cpu")
                )
                == "off"
            )
    finally:
        mg.nvfp4_fwd_enabled = orig_en


def test_nvfp4_scaled_mm_direct_out_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero-alloc ``aten._scaled_mm_v2.out`` runs for matching contiguous ``out`` and falls back cleanly otherwise."""
    import torch.nn.functional as F  # noqa: PLC0415

    w = torch.randn(64, 32, dtype=torch.bfloat16)
    entry = get_or_pack_nvfp4_weight(w)
    q_a = torch.zeros((16, 32), dtype=torch.uint8)
    sf_a = torch.zeros((128, 4), dtype=torch.float8_e4m3fn)
    s_glob_a = torch.tensor(1.0, dtype=torch.float32)

    out_calls: list[dict] = []
    f_calls: list[dict] = []

    class _FakeScaledMMv2:
        @staticmethod
        def overloads() -> list[str]:
            return ["default", "out"]

        @staticmethod
        def out(*args, out: torch.Tensor):
            out_calls.append({"args": args, "out": out})
            out.fill_(3.0)
            return out

    def _fake_f_scaled_mm(*args, **kwargs):
        f_calls.append({"args": args, "kwargs": kwargs})
        return torch.full((16, 32), 5.0, dtype=kwargs["output_dtype"])

    monkeypatch.setattr(torch.ops.aten, "_scaled_mm_v2", _FakeScaledMMv2, raising=False)
    monkeypatch.setattr(F, "scaled_mm", _fake_f_scaled_mm)

    # 1) Contiguous matching out -> zero-alloc aten._scaled_mm_v2.out with exact 2-element NVFP4 recipes/swizzles.
    out_contig = torch.empty((16, 32), dtype=torch.bfloat16)
    ret = _nvfp4_scaled_mm(q_a, sf_a, s_glob_a, entry, dtype=torch.bfloat16, out=out_contig)
    assert ret is out_contig
    assert len(out_calls) == 1 and len(f_calls) == 0
    assert torch.all(out_contig == 3.0)
    args = out_calls[0]["args"]
    expected_recipes = [int(F.ScalingType.BlockWise1x16.value), int(F.ScalingType.TensorWise.value)]
    expected_swizzles = [int(F.SwizzleType.SWIZZLE_32_4_4.value), int(F.SwizzleType.NO_SWIZZLE.value)]
    assert args[3] == expected_recipes and args[6] == expected_recipes
    assert args[4] == expected_swizzles and args[7] == expected_swizzles

    # 2) out=None -> F.scaled_mm fallback.
    ret_none = _nvfp4_scaled_mm(q_a, sf_a, s_glob_a, entry, dtype=torch.bfloat16, out=None)
    assert len(out_calls) == 1 and len(f_calls) == 1
    assert torch.all(ret_none == 5.0)

    # 3) Non-contiguous out -> F.scaled_mm + copy_ fallback.
    out_nc = torch.empty((32, 16), dtype=torch.bfloat16).t()
    assert not out_nc.is_contiguous()
    ret_nc = _nvfp4_scaled_mm(q_a, sf_a, s_glob_a, entry, dtype=torch.bfloat16, out=out_nc)
    assert ret_nc is out_nc
    assert len(out_calls) == 1 and len(f_calls) == 2
    assert torch.all(out_nc == 5.0)


@pytest.mark.parametrize("rows", [16, 128, 256])
@pytest.mark.parametrize("pack_tail", [False, True])
def test_nvfp4_unused_activation_border(rows, pack_tail, monkeypatch):
    # A zero nibble times an uninitialized E4M3 NaN can contaminate the whole product.
    empty = torch.empty

    def poisoned_empty(*args, **kwargs):
        t = empty(*args, **kwargs)
        t.view(torch.uint8).fill_(0x7F)
        return t

    monkeypatch.setattr(torch, "empty", poisoned_empty)
    k, tail = 256, 128
    q, sf, k_sf = _allocate_nvfp4_activation(rows, k, tail, torch.device("cpu"), pack_tail=pack_tail)
    assert k_sf == (k + tail) // 16
    assert q.shape == (rows, (k + tail) // 2)
    assert (q[:, : k // 2] == 0x7F).all()
    assert (q[:, k // 2 :] == (0x7F if pack_tail else 0)).all()
    scales = _unswizzle_nvfp4_scales(sf).view(torch.uint8)
    assert (scales[rows:] == 0).all()
    assert (scales[:rows, k // 16 :] == (0x7F if pack_tail and rows % 128 == 0 else 0)).all()


def test_nvfp4_w_aug_base_invariance_g_glob_cancellation_and_step1_parity() -> None:
    """Bi-scaled NVFP4 W_aug keeps base codes/scales/g_glob bit-identical and cancels g_glob on LoRA borders."""
    with env_pinned("HALO_NVFP4_W_AUG", ""):
        assert nvfp4_w_aug_enabled()
    with env_pinned("HALO_NVFP4_W_AUG", "0"):
        assert not nvfp4_w_aug_enabled()
    with env_pinned("HALO_NVFP4_W_AUG", "1"):
        assert nvfp4_w_aug_enabled()

    torch.manual_seed(17)
    n_dim, k_base, r_pad, m_dim = 128, 256, 128, 32
    w_kn = torch.randn((k_base, n_dim), dtype=torch.bfloat16) * 0.04

    q0, sf0, sg0 = pack_nvfp4_weight_mse(w_kn)
    qa, sfa, sga = pack_nvfp4_weight_mse(w_kn, k_aug_tail=r_pad)
    assert qa.shape == (n_dim, (k_base + r_pad) // 2)
    assert sfa.shape == (128, (k_base + r_pad) // 16)
    assert torch.equal(sg0, sga)
    assert torch.equal(qa[:, : k_base // 2], q0)
    assert torch.equal(qa[:, k_base // 2 :], torch.zeros((n_dim, r_pad // 2), dtype=torch.uint8))

    # Unswizzled base scales and g_glob must be bit-identical between un-augmented and augmented packs.
    sf0_lin = _unswizzle_nvfp4_scales(sf0)
    sfa_lin = _unswizzle_nvfp4_scales(sfa)
    assert torch.equal(sfa_lin[:, : k_base // 16], sf0_lin)
    assert torch.equal(sfa_lin[:, k_base // 16 :], torch.zeros((128, r_pad // 16), dtype=torch.float8_e4m3fn))
    g0 = _nvfp4_frobenius_energy_ratio(w_kn, q0, sf0, sg0)
    ga = _nvfp4_frobenius_energy_ratio(w_kn, qa, sfa, sga)
    assert torch.equal(g0, ga)
    s_w_eff = (sga * ga).reshape(())

    # Pack activation base + disjoint bi-scaled tail; verify base columns & scales remain untouched.
    x_base = torch.randn((m_dim, k_base), dtype=torch.bfloat16)
    s_x = (x_base.abs().amax().float() * 4.0 / (6.0 * 448.0)).reshape(())
    xq_aug = torch.randint(0, 255, (m_dim, (k_base + r_pad) // 2), dtype=torch.uint8)
    xsf_aug = torch.zeros((128, (k_base + r_pad) // 16), dtype=torch.float8_e4m3fn)
    xq_base_snap = xq_aug[:, : k_base // 2].clone()
    xsf_base_snap = _unswizzle_nvfp4_scales(xsf_aug)[:, : k_base // 16].clone()

    h_act = torch.randn((m_dim, 64), dtype=torch.bfloat16)
    pack_nvfp4_tail_slice(h_act, xq_aug, xsf_aug, s_x, k_base=k_base, r_pad=r_pad)
    assert torch.equal(xq_aug[:, : k_base // 2], xq_base_snap)
    assert torch.equal(_unswizzle_nvfp4_scales(xsf_aug)[:, : k_base // 16], xsf_base_snap)

    # Step 1 (B = 0): tail weight is exact zero -> augmented matmul equals base matmul bit-for-bit.
    w_deq_step1 = _dequantize_packed_nvfp4(qa, sfa, s_w_eff)
    x_deq = _dequantize_packed_nvfp4(xq_aug, xsf_aug, s_x)
    y_step1 = x_deq @ w_deq_step1.t()
    y_base_only = x_deq[:, :k_base] @ w_deq_step1[:, :k_base].t()
    assert torch.equal(y_step1, y_base_only)

    # Step 25 (B != 0): packing gauge * (alpha/r) * B directly against s_w_eff cancels g_glob on LoRA branch.
    b_lora = torch.randn((n_dim, 64), dtype=torch.bfloat16) * 0.002
    pack_nvfp4_tail_slice(
        b_lora,
        qa,
        sfa,
        s_w_eff,
        k_base=k_base,
        r_pad=r_pad,
        gauge_inv=NVFP4_W_AUG_GAUGE,
    )
    assert torch.equal(qa[:, : k_base // 2], q0)
    assert torch.equal(_unswizzle_nvfp4_scales(sfa)[:, : k_base // 16], sf0_lin)
    w_deq_s25 = _dequantize_packed_nvfp4(qa, sfa, s_w_eff)
    y_lora_nv = x_deq[:, k_base : k_base + 64] @ w_deq_s25[:, k_base : k_base + 64].t()
    y_lora_exact = h_act.float() @ b_lora.float().t()
    # Gauge product NVFP4_W_AUG_GAUGE_INV * NVFP4_W_AUG_GAUGE == 1.0 and g_glob cancels cleanly.
    assert NVFP4_W_AUG_GAUGE_INV * NVFP4_W_AUG_GAUGE == 1.0
    rel_lora = float((y_lora_nv - y_lora_exact).norm() / y_lora_exact.norm())
    assert rel_lora < 0.16


def test_nvfp4_w_bwd_aug_n_disjoint_base_invariance_and_block_diag(monkeypatch: pytest.MonkeyPatch) -> None:
    """N-augmented NVFP4 backward ``W_bwd_aug`` keeps base rows/scales bit-exact, zeros Step 1, and packs ``B_blkdiag``."""
    monkeypatch.delenv("HALO_NVFP4_W_BWD_AUG", raising=False)
    assert nvfp4_w_bwd_aug_enabled() is True
    monkeypatch.setenv("HALO_NVFP4_W_BWD_AUG", "0")
    assert nvfp4_w_bwd_aug_enabled() is False
    monkeypatch.setenv("HALO_NVFP4_W_BWD_AUG", "1")
    assert nvfp4_w_bwd_aug_enabled() is True

    torch.manual_seed(13)
    k_dim, n_base, n_tail = 256, 128, 128
    w_kn = torch.randn((k_dim, n_base), dtype=torch.bfloat16) * 0.02

    q0, sf0, sg0 = pack_nvfp4_weight_mse(w_kn)
    qa, sfa, sga = pack_nvfp4_weight_mse(w_kn, n_aug_tail=n_tail)
    assert torch.equal(sg0, sga)
    assert qa.shape == (n_base + n_tail, k_dim // 2)
    assert sfa.shape == (n_base + n_tail, k_dim // 16)
    assert torch.equal(qa[:n_base], q0)
    sf0_lin = _unswizzle_nvfp4_scales(sf0)
    sfa_lin = _unswizzle_nvfp4_scales(sfa)
    assert torch.equal(sfa_lin[:n_base], sf0_lin)
    # Step 1 (B = 0): trailing rows and scales are exact zero.
    assert int(qa[n_base:].sum().item()) == 0
    assert float(sfa_lin[n_base:].float().abs().max().item()) == 0.0

    # Step 25 (block-diagonal gu: B_g in cols 0..128 rows 128..192, B_u in cols 128..256 rows 192..256)
    b_g = torch.randn((128, 64), dtype=torch.bfloat16) * 0.002
    b_u = torch.randn((128, 64), dtype=torch.bfloat16) * 0.002
    pack_nvfp4_bwd_lora_b_slice_ref(b_g, qa, sfa, sga, row_off=n_base, col_off=0, scaling=2.0)
    pack_nvfp4_bwd_lora_b_slice_ref(b_u, qa, sfa, sga, row_off=n_base + 64, col_off=128, scaling=2.0)

    # Frozen base rows and scales remain 100% bit-exact untouched.
    assert torch.equal(qa[:n_base], q0)
    assert torch.equal(_unswizzle_nvfp4_scales(sfa)[:n_base], sf0_lin)

    w_deq = _dequantize_packed_nvfp4(qa, sfa, sga)
    # Off-diagonal zero quadrants remain exact zero.
    assert float(w_deq[n_base : n_base + 64, 128:].abs().max().item()) == 0.0
    assert float(w_deq[n_base + 64 :, :128].abs().max().item()) == 0.0
    dy = torch.randn((32, k_dim), dtype=torch.float32)
    dh_got = dy @ w_deq[n_base:].t()
    dh_ref = torch.cat([dy[:, :128] @ (2.0 * b_g.float()), dy[:, 128:] @ (2.0 * b_u.float())], dim=1)
    cos = float(torch.nn.functional.cosine_similarity(dh_got.flatten(), dh_ref.flatten(), dim=0).item())
    assert cos > 0.99


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

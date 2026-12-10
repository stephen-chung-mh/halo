"""CPU contract tests for Stage-4 Wave-A zero-drift optimizations:
- scale-free uint8 attention gate storage (fwd/bwd parity & remat byte accounting),
- time-disjoint forward arena credit in remat_planner,
- 1-pass NVFP4 weight packing with fused sq & Frobenius energy gain parity.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import halo.kernels.lowp.nvfp4_adjoint as na
import halo.trainers.sft as sft_mod
from halo.kernels.lowp.nvfp4_adjoint import (
    _nvfp4_frobenius_energy_ratio,
    pack_nvfp4_fwd_weight,
    pack_nvfp4_weight_mse,
)
from halo.kernels.muse_glimmer import fused_attn_sigmoid_gate_bwd, fused_attn_sigmoid_gate_fwd
from halo.models.direct_flash import _want_blackwell_cudnn_sdpa
from halo.models.remat_planner import (
    TIER_ATTN_KEPT_DOWN_EXEMPT,
    TIER_FULL_SAVE,
    _available_activation_bytes,
    _prefix_liveness_workspace_bytes,
    resolve_layer_tiers,
    used_tier_bytes,
)


def test_gate_pre_u8_cpu_fwd_bwd_parity() -> None:
    torch.manual_seed(42)
    attn = torch.randn((32, 64), dtype=torch.bfloat16)
    gate = torch.randn((32, 64), dtype=torch.bfloat16) * 2.0
    dy = torch.randn((32, 64), dtype=torch.bfloat16)

    gated_bf16, gp_bf16 = fused_attn_sigmoid_gate_fwd(attn, gate, save_gate=True, gate_u8=False)
    gated_u8, gp_u8 = fused_attn_sigmoid_gate_fwd(attn, gate, save_gate=True, gate_u8=True)
    assert gp_bf16 is not None and gp_bf16.dtype == torch.bfloat16
    assert gp_u8 is not None and gp_u8.dtype == torch.uint8
    assert torch.equal(gated_bf16, gated_u8)

    dg_bf16 = torch.empty_like(attn)
    dg_u8 = torch.empty_like(attn)
    dy_bf = dy.clone()
    dy_u8 = dy.clone()
    da_bf16 = fused_attn_sigmoid_gate_bwd(dy_bf, attn, gp_bf16, dg_bf16, recompute_gated_inplace=True)
    da_u8 = fused_attn_sigmoid_gate_bwd(dy_u8, attn, gp_u8, dg_u8, recompute_gated_inplace=True)

    for ref, got in ((da_bf16, da_u8), (dg_bf16, dg_u8), (dy_bf, dy_u8)):
        cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item()
        assert cos > 0.9999, f"Expected cosine > 0.9999 for uint8 gate_pre, got {cos:.6f}"


def test_remat_planner_gate_pre_u8_saves_exact_q_bytes() -> None:
    layer_types = ("sliding_attention", "sliding_attention", "sliding_attention", "full_attention") * 13
    tiers = [TIER_ATTN_KEPT_DOWN_EXEMPT] * 52
    tokens, hidden, q_dim, kv_dim, inter, n_heads = 32768, 6656, 4096, 512, 19968, 32
    b_bf16 = used_tier_bytes(
        tiers,
        layer_types,
        tokens=tokens,
        hidden_size=hidden,
        q_dim=q_dim,
        kv_dim=kv_dim,
        inter_dim=inter,
        n_q_heads=n_heads,
        element_size=2,
        gate_pre_u8=False,
    )
    b_u8 = used_tier_bytes(
        tiers,
        layer_types,
        tokens=tokens,
        hidden_size=hidden,
        q_dim=q_dim,
        kv_dim=kv_dim,
        inter_dim=inter,
        n_q_heads=n_heads,
        element_size=2,
        gate_pre_u8=True,
    )
    assert b_bf16 - b_u8 == 52 * tokens * q_dim  # Exact 6.50 GiB at 32k

    # Verify extra budget unlocks additional Tier-0 layers cleanly
    budget = b_u8 + 2 * (tokens * 2 * inter * 2)
    t_bf = resolve_layer_tiers(
        52,
        layer_types,
        tokens=tokens,
        hidden_size=hidden,
        q_dim=q_dim,
        kv_dim=kv_dim,
        inter_dim=inter,
        n_q_heads=n_heads,
        element_size=2,
        available_bytes=budget,
        gate_pre_u8=False,
    )
    t_u8 = resolve_layer_tiers(
        52,
        layer_types,
        tokens=tokens,
        hidden_size=hidden,
        q_dim=q_dim,
        kv_dim=kv_dim,
        inter_dim=inter,
        n_q_heads=n_heads,
        element_size=2,
        available_bytes=budget,
        gate_pre_u8=True,
    )
    assert sum(t == TIER_FULL_SAVE for t in t_u8) > sum(t == TIER_FULL_SAVE for t in t_bf)


def test_remat_planner_fwd_arena_time_disjoint_algebra(monkeypatch) -> None:
    total_mem = 180 * 1024**3
    static_alloc = 60 * 1024**3
    arena_bytes = 2 * 1024**3
    state = {"allocated": static_alloc}

    class _FakeProps:
        total_memory = total_mem

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: _FakeProps())
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: state["allocated"])

    kw = {
        "tokens": 16384,
        "hidden_size": 6656,
        "q_dim": 4096,
        "kv_dim": 512,
        "inter_dim": 19968,
        "vocab_size": 202048,
        "element_size": 2,
        "compact_margin": True,
        "tile_rows": 8192,
    }
    dev = torch.device("cuda", 0)
    peak_scratch = _prefix_liveness_workspace_bytes(
        tokens=kw["tokens"],
        hidden_size=kw["hidden_size"],
        q_dim=kw["q_dim"],
        kv_dim=kw["kv_dim"],
        inter_dim=kw["inter_dim"],
        vocab_size=kw["vocab_size"],
        element_size=kw["element_size"],
        device=dev,
        tile_rows=kw["tile_rows"],
    )
    b_before = _available_activation_bytes(dev, **kw, fwd_arena_bytes=arena_bytes, arena_allocated=False)
    state["allocated"] = static_alloc + arena_bytes
    b_after = _available_activation_bytes(dev, **kw, fwd_arena_bytes=arena_bytes, arena_allocated=True)
    b_legacy = _available_activation_bytes(dev, **kw, fwd_arena_bytes=0, arena_allocated=False)
    assert b_before == b_after
    assert b_after - b_legacy == min(arena_bytes // 2, peak_scratch)


def test_pack_nvfp4_weight_mse_fused_sq_and_frob_gain_cpu() -> None:
    torch.manual_seed(7)
    w_nk = torch.randn((32, 64), dtype=torch.bfloat16) * 0.05
    sq = torch.linspace(0.5, 2.0, 64, dtype=torch.float32)
    w_scaled_kn = (w_nk.float() * sq).to(torch.bfloat16).t()

    q_ref, sf_ref, sg_ref = pack_nvfp4_weight_mse(w_scaled_kn)
    sg_ref_frob = (sg_ref * _nvfp4_frobenius_energy_ratio(w_scaled_kn, q_ref, sf_ref, sg_ref)).reshape(())

    w_amax = torch.maximum(w_nk.amax(dim=0).abs(), w_nk.amin(dim=0).abs()).float()
    scaled_absmax = (w_amax * sq).to(torch.bfloat16).float().amax().clamp(min=1e-12)
    s_glob_raw = (scaled_absmax * (1.0 / (6.0 * 448.0))).reshape(())
    q_new, sf_new, sg_new = pack_nvfp4_weight_mse(w_nk.t(), global_scale=s_glob_raw, sq=sq, compute_frob_gain=True)

    assert torch.equal(q_ref, q_new)
    assert torch.equal(sf_ref, sf_new)
    assert torch.allclose(sg_ref_frob, sg_new, rtol=1e-5, atol=1e-7)


def test_blackwell_cudnn_sdpa_regime_predicate_cpu() -> None:
    def _mk(b: int, s: int, hq: int = 32, hkv: int = 2, d: int = 128, dtype: torch.dtype = torch.bfloat16):
        return (
            torch.empty((b, s, hq, d), dtype=dtype),
            torch.empty((b, s, hkv, d), dtype=dtype),
            torch.empty((b, s, hkv, d), dtype=dtype),
        )

    assert _want_blackwell_cudnn_sdpa(*_mk(1, 1024), (-1, -1), False, sm_major=10)
    assert _want_blackwell_cudnn_sdpa(*_mk(1, 4096), (-1, -1), False, sm_major=10)
    assert _want_blackwell_cudnn_sdpa(*_mk(8, 4096), (-1, -1), False, sm_major=10)
    assert _want_blackwell_cudnn_sdpa(*_mk(4, 8192), (-1, -1), False, sm_major=10)
    assert not _want_blackwell_cudnn_sdpa(*_mk(1, 4096), (-1, -1), False, sm_major=9)
    assert not _want_blackwell_cudnn_sdpa(*_mk(1, 4096), (2047, 2047), False, sm_major=10)
    assert not _want_blackwell_cudnn_sdpa(*_mk(1, 4096), (-1, -1), True, sm_major=10)
    assert not _want_blackwell_cudnn_sdpa(*_mk(1, 16384), (-1, -1), False, sm_major=10)
    assert not _want_blackwell_cudnn_sdpa(*_mk(32, 1024), (-1, -1), False, sm_major=10)
    assert not _want_blackwell_cudnn_sdpa(*_mk(1, 1024, d=256), (-1, -1), False, sm_major=10)


def test_pack_nvfp4_fwd_weight_smooth_corr_rms_gauge_cpu(monkeypatch) -> None:
    na.clear_nvfp4_bwd_cache()
    monkeypatch.setattr(na, "supports_nvfp4_adjoint", lambda _dev: True)
    real_mse = na.pack_nvfp4_weight_mse

    def _cpu_mse(*args, **kwargs):
        with monkeypatch.context() as ctx:
            ctx.setattr(na, "supports_nvfp4_adjoint", lambda _dev: False)
            return real_mse(*args, **kwargs)

    monkeypatch.setattr(na, "pack_nvfp4_weight_mse", _cpu_mse)
    torch.manual_seed(11)
    col_scales = torch.linspace(0.4, 2.5, 64)
    w_nk = (torch.randn((32, 64)) * 0.05 * col_scales[None, :]).to(torch.bfloat16)
    # Absorbed norm (r_gw ~ +1.0): alpha_g -> 0.0, pure median-centered w_rms^-0.5 (no clamp saturation).
    norm_absorbed = (col_scales - 1.0).to(torch.bfloat16)
    p_abs = pack_nvfp4_fwd_weight(w_nk, norm_weight=norm_absorbed)
    assert p_abs is not None and p_abs.inv_sq is not None
    sq_abs = 1.0 / p_abs.inv_sq.float()
    assert 0.90 <= float(sq_abs.median()) <= 1.10
    assert float((sq_abs >= 3.99).float().mean()) < 0.05
    # Anti-correlated norm (r_gw ~ -1.0): alpha_g -> 0.5, distinct inv_sq from absorbed regime.
    norm_anti = ((1.0 / col_scales) - 1.0).to(torch.bfloat16)
    p_anti = pack_nvfp4_fwd_weight(w_nk, norm_weight=norm_anti)
    assert p_anti is not None and p_anti.inv_sq is not None
    assert not torch.equal(p_abs.inv_sq, p_anti.inv_sq)
    # Un-normed projection (down_proj, norm_weight=None): pure median-centered w_rms^-0.5.
    p_down = pack_nvfp4_fwd_weight(w_nk, norm_weight=None)
    assert p_down is not None and p_down.inv_sq is not None
    sq_down = 1.0 / p_down.inv_sq.float()
    assert 0.90 <= float(sq_down.median()) <= 1.10
    assert float((sq_down >= 3.99).float().mean()) < 0.05
    na.clear_nvfp4_bwd_cache()


def test_warm_fused_sft_head_runs_on_single_gpu_cpu(monkeypatch) -> None:
    calls: list[tuple] = []
    fake_weight = SimpleNamespace(is_cuda=True, device=torch.device("cpu"), dtype=torch.bfloat16, shape=(202048, 64))
    fake_projected = SimpleNamespace(
        head=SimpleNamespace(
            linear=SimpleNamespace(weight=fake_weight, bias=None),
            transform=SimpleNamespace(vocab_size=202048, logit_scale=0.196, softcap=20.0),
        )
    )
    trainer = SimpleNamespace(model=object(), _resolve_fused_sft_projected=lambda _m: fake_projected)
    monkeypatch.setattr(sft_mod, "get_global_world_size", lambda: 1)
    monkeypatch.setattr(sft_mod, "warm_fused_linear_ce_kernel", lambda *a, **kw: calls.append((a, kw)))
    sft_mod.DistributedSFTTrainer._warm_fused_sft_head(trainer)
    assert len(calls) == 1
    assert calls[0][0] == (torch.device("cpu"), torch.bfloat16, 202048)
    assert calls[0][1] == {"has_bias": False, "logit_scale": 0.196, "softcap": 20.0, "return_acc": True}


def test_deferred_seq_cls_registration_skips_fla_on_sft_imports() -> None:
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    from tests.common.repo import REPO_ROOT  # noqa: PLC0415

    probe = (
        "import sys\n"
        "import halo.model_loading.dtype\n"
        "assert 'pandas' not in sys.modules\n"
        "import halo.entrypoints.model_setup\n"
        "import halo.model_loading.parallel.loader\n"
        "import scripts.training.sft\n"
        "mods = set(sys.modules)\n"
        "for name in (\n"
        "    'fla',\n"
        "    'causal_conv1d',\n"
        "    'clearml',\n"
        "    'liger_kernel',\n"
        "    'halo.models.upstream.seq_cls_heads',\n"
        "    'transformers.models.qwen3_5_moe.modeling_qwen3_5_moe',\n"
        "    'transformers.models.glm5_next.modeling_glm5_next',\n"
        "    'transformers.models.inkling2.modeling_inkling2',\n"
        "):\n"
        "    assert name not in mods, f'{name} unexpectedly imported at SFT startup'\n"
        "from transformers import AutoModelForSequenceClassification as A\n"
        "expected = {'gemma4', 'gemma4_text', 'muse_glimmer', 'qwen3_5_moe', 'qwen3_5_moe_text'}\n"
        "assert expected <= {c.model_type for c in A._model_mapping._extra_content}\n"
        "from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig\n"
        "cls = A._model_mapping[MuseGlimmerConfig]\n"
        "assert cls.__name__ == 'MuseGlimmerForSequenceClassification'\n"
        "assert 'halo.models.upstream.seq_cls_heads' in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

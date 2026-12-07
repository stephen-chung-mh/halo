"""CPU contract tests for ``ResolvedPrecisionPlan``, two-model isolation, and B128-INT8 capture purity."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from halo.kernels.lora_epilogues import (
    b128_int8_packed_tile_bytes,
    fused_b128_swiglu_packed_bwd_with_out,
    fused_glu_fwd_and_quant_b128,
)
from halo.kernels.lowp import frozen_fp8, fused_linear_ce_lowp, nvfp4_adjoint
from halo.kernels.lowp.precision_plan import (
    PrecisionGraphKey,
    ResolvedPrecisionPlan,
    resolve_ce_mode,
    resolve_precision_plan,
)


def _fake_cuda_device(index: int = 0) -> SimpleNamespace:
    return SimpleNamespace(type="cuda", index=index)


def test_supports_nvfp4_adjoint_admits_sm100_sm103_and_rejects_sm90_sm120(monkeypatch: pytest.MonkeyPatch) -> None:
    """SM100/SM103 datacenter Blackwell supports SWIZZLE_32_4_4 NVFP4; SM80, SM90, and SM120 must be rejected."""
    monkeypatch.setattr(nvfp4_adjoint, "_device_support_cache", {})
    monkeypatch.setattr(torch, "float4_e2m1fn_x2", object(), raising=False)
    fake_scaling = SimpleNamespace(BlockWise1x16="b16", TensorWise="tw")
    fake_swizzle = SimpleNamespace(SWIZZLE_32_4_4="s32", NO_SWIZZLE="ns")
    monkeypatch.setattr(nvfp4_adjoint.F, "scaled_mm", object(), raising=False)
    monkeypatch.setattr(nvfp4_adjoint.F, "ScalingType", fake_scaling, raising=False)
    monkeypatch.setattr(nvfp4_adjoint.F, "SwizzleType", fake_swizzle, raising=False)

    dev = _fake_cuda_device(0)
    for cap, expected in (
        ((8, 0), False),
        ((9, 0), False),
        ((10, 0), True),
        ((10, 3), True),
        ((12, 0), False),
    ):
        nvfp4_adjoint._device_support_cache.clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d, c=cap: c)
        assert nvfp4_adjoint.supports_nvfp4_adjoint(dev) is expected, f"capability {cap}"


def test_resolve_precision_plan_capability_projection_and_min_m_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unsupported device capabilities collapse cleanly to 'off', and tokens < min_m match empty fp8 backend key."""
    dev = _fake_cuda_device(0)
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "all")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8_BACKEND", "auto")
    monkeypatch.delenv("HALO_MUSE_GLIMMER_FROZEN_FP8_MIN_M", raising=False)
    monkeypatch.setenv("HALO_NVFP4_FROZEN_BWD", "all")
    monkeypatch.setattr(frozen_fp8, "_sm_cap_cache", {})
    monkeypatch.setattr(nvfp4_adjoint, "_device_support_cache", {})
    monkeypatch.setattr(frozen_fp8, "_mxfp8_available", lambda: True)
    monkeypatch.setattr(frozen_fp8, "_deep_gemm_dense", lambda: object())
    monkeypatch.setattr(torch, "_scaled_mm", object(), raising=False)
    monkeypatch.setattr(torch, "float4_e2m1fn_x2", object(), raising=False)
    monkeypatch.setattr(nvfp4_adjoint.F, "scaled_mm", object(), raising=False)
    monkeypatch.setattr(
        nvfp4_adjoint.F, "ScalingType", SimpleNamespace(BlockWise1x16="b16", TensorWise="tw"), raising=False
    )
    monkeypatch.setattr(
        nvfp4_adjoint.F, "SwizzleType", SimpleNamespace(SWIZZLE_32_4_4="s32", NO_SWIZZLE="ns"), raising=False
    )

    # Hopper SM90 (R20): FP8 resolves to scaled_mm while NVFP4 must collapse to effective "off".
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (9, 0))
    plan_sm90 = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024, ce_pref="auto")
    assert plan_sm90.sm_capability == (9, 0)
    assert plan_sm90.fp8_mode == "all"
    assert plan_sm90.fp8_backend == "scaled_mm"
    assert plan_sm90.nvfp4_mode == "off"
    assert not plan_sm90.nvfp4_enabled
    assert plan_sm90.nvfp4_roles == frozenset()
    assert plan_sm90.ce_mode == "fp8"
    assert plan_sm90.graph_cache_key_for_tokens(4096) == ("all", "scaled_mm", "off")
    assert plan_sm90.graph_cache_key_for_tokens(512) == ("all", "", "off")

    # GeForce Blackwell SM120: must never admit SM100-only mxfp8/deepgemm/nvfp4.
    frozen_fp8._sm_cap_cache.clear()
    nvfp4_adjoint._device_support_cache.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))
    plan_sm120 = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024, ce_pref="auto")
    assert plan_sm120.fp8_backend == "scaled_mm"
    assert plan_sm120.nvfp4_mode == "off"
    assert not plan_sm120.nvfp4_enabled
    assert not plan_sm120.use_1k_deepgemm_sub

    # Datacenter Blackwell SM100: admits MXFP8 + NVFP4 + sticky R19 1k DeepGEMM routing.
    frozen_fp8._sm_cap_cache.clear()
    nvfp4_adjoint._device_support_cache.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (10, 0))
    plan_1k_fresh = resolve_precision_plan(dev, tokens=1024, auto_min_m=1024, ce_pref="auto")
    assert plan_1k_fresh.fp8_backend == "mxfp8"
    assert plan_1k_fresh.nvfp4_mode == "all"
    assert plan_1k_fresh.nvfp4_uses("down")
    assert plan_1k_fresh.use_1k_deepgemm_sub is True
    assert plan_1k_fresh.graph_cache_key_for_tokens(1024) == ("all", "mxfp8", "all")
    assert plan_1k_fresh.graph_cache_key_for_tokens(512) == ("all", "", "all")

    # R19 sticky guard: uneven tail microbatch (<= 1024) stays full MXFP8 once a wider MXFP8 pack is resident.
    plan_1k_sticky = resolve_precision_plan(
        dev, tokens=1024, auto_min_m=1024, existing_mxfp8_pack_mode="all", ce_pref="auto"
    )
    assert plan_1k_sticky.use_1k_deepgemm_sub is False

    # Ampere SM80: both FP8 and NVFP4 collapse to effective "off" and is_lowp_active stays False.
    frozen_fp8._sm_cap_cache.clear()
    nvfp4_adjoint._device_support_cache.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 0))
    plan_sm80 = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024, ce_pref="auto")
    assert plan_sm80.fp8_mode == "off"
    assert plan_sm80.fp8_backend is None
    assert plan_sm80.nvfp4_mode == "off"
    assert plan_sm80.ce_mode == "off"
    assert not plan_sm80.is_lowp_active


def test_two_model_same_process_isolation_for_lowp_head_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unqualified model in the same process stays exact BF16 even when global low-precision envs are active."""
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "all")
    monkeypatch.setenv("HALO_NVFP4_FROZEN_BWD", "all")
    monkeypatch.setenv("HALO_FUSED_CE_LOWP", "auto")

    assert resolve_ce_mode("auto", fp8_mode="all", fp8_backend="mxfp8", nvfp4_enabled=True, model_qualified=True) == "fp8"
    assert resolve_ce_mode("auto", fp8_mode="all", fp8_backend="mxfp8", nvfp4_enabled=True, model_qualified=False) == "off"
    assert resolve_ce_mode("off", fp8_mode="all", fp8_backend="mxfp8", nvfp4_enabled=True, model_qualified=True) == "off"

    unqualified_plan = resolve_precision_plan(torch.device("cpu"), tokens=4096, ce_pref="auto", model_qualified=False)
    assert not unqualified_plan.model_qualified
    assert unqualified_plan.fp8_mode == "off"
    assert unqualified_plan.nvfp4_mode == "off"
    assert unqualified_plan.ce_mode == "off"

    # Simulate a CUDA-like call into resolve_lowp_head_plan to ensure unqualified plan returns None before packing.
    class _FakeCudaTensor:
        is_cuda = True
        dtype = torch.bfloat16
        device = torch.device("cpu")
        shape = (256, 128)
        data = torch.empty(1)

        @staticmethod
        def stride(dim: int) -> int:
            return 128 if dim == 0 else 1

    fake_t = _FakeCudaTensor()
    called_pack = False

    def _forbid_pack(*_a, **_kw):
        nonlocal called_pack
        called_pack = True
        raise AssertionError("unqualified model must never pack low-precision head weights")

    monkeypatch.setattr(fused_linear_ce_lowp, "_get_or_pack_head_weights", _forbid_pack)
    res = fused_linear_ce_lowp.resolve_lowp_head_plan(
        fake_t,  # type: ignore[arg-type]
        fake_t,  # type: ignore[arg-type]
        need_x_grad=True,
        need_w_grad=False,
        need_b_grad=False,
        n_active=256,
        precision_plan=ResolvedPrecisionPlan(
            sm_capability=(10, 0),
            requested_fp8_mode="all",
            fp8_mode="off",
            fp8_backend=None,
            fp8_backend_pref="auto",
            fp8_min_m=1024,
            requested_nvfp4_mode="all",
            nvfp4_mode="off",
            nvfp4_roles=frozenset(),
            use_1k_deepgemm_sub=False,
            ce_mode="off",
            model_qualified=False,
        ),
    )
    assert res is None
    assert not called_pack


def test_b128_swiglu_bwd_tensor_seed_and_out_buffer_reuse_cpu() -> None:
    """B128-INT8 SwiGLU backward accepts tensor drop_seed (capture-pure API) and reuses preallocated ``out=``."""
    torch.manual_seed(11)
    rows, inter = 8, 256
    gate_up = torch.randn((rows, 2 * inter), dtype=torch.bfloat16)
    _, packed = fused_glu_fwd_and_quant_b128(gate_up)
    assert packed.numel() == b128_int8_packed_tile_bytes(rows, inter)

    d_sw_int = torch.randn((rows, inter), dtype=torch.bfloat16)
    d_sw_tensor = d_sw_int.clone()
    d_sw_out = d_sw_int.clone()

    dgu_int = fused_b128_swiglu_packed_bwd_with_out(
        packed, d_sw_int, write_swiglu_inplace=True, drop_p=0.1, drop_seed=4242, base_row=16
    )
    seed_t = torch.tensor(4242, dtype=torch.int32)
    dgu_tensor = fused_b128_swiglu_packed_bwd_with_out(
        packed, d_sw_tensor, write_swiglu_inplace=True, drop_p=0.1, drop_seed=seed_t, base_row=16
    )
    assert torch.equal(dgu_tensor, dgu_int)
    assert torch.equal(d_sw_tensor, d_sw_int)

    prealloc = torch.empty((rows, 2 * inter), dtype=torch.bfloat16)
    dgu_reused = fused_b128_swiglu_packed_bwd_with_out(
        packed, d_sw_out, write_swiglu_inplace=True, drop_p=0.1, drop_seed=seed_t, base_row=16, out=prealloc
    )
    assert dgu_reused is prealloc
    assert torch.equal(prealloc, dgu_int)
    assert torch.equal(d_sw_out, d_sw_int)

    with pytest.raises(ValueError, match="out must be"):
        fused_b128_swiglu_packed_bwd_with_out(
            packed, d_sw_int.clone(), out=torch.empty((rows, inter), dtype=torch.bfloat16)
        )


def test_dead_ho_fwd_kernel_removed_and_device_sm_cpu() -> None:
    """Dead unreachable fused_attn_sigmoid_gate_fp8_ho_fwd is pruned and device_sm_capability returns (0, 0) on CPU."""
    assert not hasattr(frozen_fp8, "fused_attn_sigmoid_gate_fp8_ho_fwd")
    assert frozen_fp8.device_sm_capability(torch.device("cpu")) == (0, 0)


def test_nvfp4_cache_key_disjoint_after_zero_byte_shadowing() -> None:
    """Two distinct weights whose storages are resized to 0 bytes (data_ptr()==0) must keep identity and not collide."""
    from torch.multiprocessing.reductions import StorageWeakRef  # noqa: PLC0415

    w1 = torch.randn((64, 32), dtype=torch.bfloat16)
    w2 = torch.randn((64, 32), dtype=torch.bfloat16)
    k1_before = nvfp4_adjoint._cache_key(w1)
    w1.untyped_storage().resize_(0)
    w2.untyped_storage().resize_(0)
    assert w1.untyped_storage().data_ptr() == 0
    assert w2.untyped_storage().data_ptr() == 0
    k1_a = nvfp4_adjoint._cache_key(w1)
    k1_b = nvfp4_adjoint._cache_key(w1)
    k2 = nvfp4_adjoint._cache_key(w2)
    assert k1_before == k1_a == k1_b
    assert isinstance(k1_a[0], StorageWeakRef) and isinstance(k2[0], StorageWeakRef)
    assert k1_a != k2


def test_extract_lora_slot_rejects_tensor_subclass_weights() -> None:
    """Wrapper-subclass parameter payloads (e.g. single-rank FSDP2 DTensor) must route to fallback cleanly."""
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    from halo.models.lora_cache import _extract_lora_slot  # noqa: PLC0415

    class _FakeShardedTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, elem: torch.Tensor):
            obj = torch.Tensor._make_wrapper_subclass(cls, elem.shape, dtype=elem.dtype, device=elem.device)
            obj._elem = elem
            return obj

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.detach.default:
                return cls(args[0]._elem)
            return NotImplemented

    class _TinyProj(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(16, 16, bias=False)

    model = get_peft_model(_TinyProj(), LoraConfig(r=4, lora_alpha=8, bias="none", target_modules=["proj"]))
    lora_mod = model.base_model.model.proj
    assert _extract_lora_slot(lora_mod) is not None

    wrapped = nn.Parameter(_FakeShardedTensor(torch.zeros((16, 16))), requires_grad=False)
    assert isinstance(wrapped, nn.Parameter) and type(wrapped.data) is _FakeShardedTensor
    lora_mod.base_layer.weight = wrapped
    assert _extract_lora_slot(lora_mod) is None
    assert frozen_fp8.apply_frozen_fp8_to_peft_model(model, mode="all") == 0


def test_pre_backbone_warm_plan_tracks_mid_run_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Freshly resolving warm_plan from last_plan.model_qualified prevents 1-step-lagged head warming after all->off."""
    dev = _fake_cuda_device(0)
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "all")
    monkeypatch.setenv("HALO_NVFP4_FROZEN_BWD", "off")
    monkeypatch.setenv("HALO_FUSED_CE_LOWP", "auto")
    monkeypatch.setattr(frozen_fp8, "_sm_cap_cache", {})
    monkeypatch.setattr(frozen_fp8, "_mxfp8_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (10, 0))

    step1_plan = resolve_precision_plan(dev, tokens=4096, ce_pref="auto", model_qualified=True)
    assert step1_plan.ce_mode == "fp8"

    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "off")
    step2_warm_plan = resolve_precision_plan(
        dev, ce_pref=fused_linear_ce_lowp.fused_ce_lowp_mode(), model_qualified=step1_plan.model_qualified
    )
    assert step2_warm_plan.ce_mode == "off"

    # Unqualified fallback plan stays exact BF16 even when env is flipped back to all.
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "all")
    unqual_warm = resolve_precision_plan(
        dev, ce_pref=fused_linear_ce_lowp.fused_ce_lowp_mode(), model_qualified=False
    )
    assert unqual_warm.ce_mode == "off"


def test_precision_graph_key_and_extended_plan_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    """Named PrecisionGraphKey invalidates cleanly across merged features and projects nvfp4_fwd/mxfp8_w_aug/int4_gu."""
    dev = _fake_cuda_device(0)
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "all")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8_BACKEND", "auto")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_MXFP8_W_AUG", "1")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_INT4_GU", "auto")
    monkeypatch.setenv("HALO_NVFP4_FROZEN_BWD", "all")
    monkeypatch.setenv("HALO_NVFP4_FROZEN_FWD", "mlp_prefix")
    monkeypatch.setattr(frozen_fp8, "_sm_cap_cache", {})
    monkeypatch.setattr(nvfp4_adjoint, "_device_support_cache", {})
    monkeypatch.setattr(frozen_fp8, "_mxfp8_available", lambda: True)
    monkeypatch.setattr(frozen_fp8, "_deep_gemm_dense", lambda: object())
    monkeypatch.setattr(torch, "_scaled_mm", object(), raising=False)
    monkeypatch.setattr(torch, "float4_e2m1fn_x2", object(), raising=False)
    monkeypatch.setattr(nvfp4_adjoint.F, "scaled_mm", object(), raising=False)
    monkeypatch.setattr(
        nvfp4_adjoint.F, "ScalingType", SimpleNamespace(BlockWise1x16="b16", TensorWise="tw"), raising=False
    )
    monkeypatch.setattr(
        nvfp4_adjoint.F, "SwizzleType", SimpleNamespace(SWIZZLE_32_4_4="s32", NO_SWIZZLE="ns"), raising=False
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (10, 0))

    # Standalone 1024x1 keeps nvfp4_fwd='off' while 4096x1 enables 'mlp_prefix'; sticky R19 preserves pack on 1024x1.
    plan_1k = resolve_precision_plan(dev, tokens=1024, auto_min_m=1024)
    assert plan_1k.nvfp4_fwd_mode == "off"
    assert plan_1k.mxfp8_w_aug is True
    assert plan_1k.int4_gu is True

    plan_4k = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024)
    assert plan_4k.nvfp4_fwd_mode == "mlp_prefix"
    assert plan_4k.nvfp4_fwd_enabled is True
    assert plan_4k.nvfp4_w_aug is False

    monkeypatch.setenv("HALO_NVFP4_W_AUG", "1")
    monkeypatch.setenv("HALO_NVFP4_BWD_W_AUG", "1")
    monkeypatch.setenv("HALO_FUSED_O_GATE_NVFP4_BWD", "1")
    assert resolve_precision_plan(dev, tokens=1024, auto_min_m=1024).nvfp4_w_aug is False
    plan_4k_waug = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024)
    assert plan_4k_waug.nvfp4_w_aug is True
    assert plan_4k_waug.nvfp4_bwd_w_aug is True
    assert plan_4k_waug.fused_swiglu_lora_bwd is False
    assert plan_4k_waug.fused_o_gate_nvfp4_bwd is True
    assert plan_4k_waug.nvfp4_w_aug_for_tokens(4096) is True
    assert plan_4k_waug.nvfp4_w_aug_for_tokens(512) is False

    plan_1k_sticky = resolve_precision_plan(dev, tokens=1024, auto_min_m=1024, existing_nvfp4_fwd_mode="mlp_prefix")
    assert plan_1k_sticky.nvfp4_fwd_mode == "mlp_prefix"
    assert plan_1k_sticky.nvfp4_w_aug is True
    assert resolve_precision_plan(dev, tokens=1000, auto_min_m=1024, existing_nvfp4_fwd_mode="mlp_prefix").nvfp4_fwd_mode == "off"

    # Pure exact BF16 (off/off/off) disables auto INT4 gate_up, MXFP8 W_aug, NVFP4 W_aug, and NVFP4 forward cleanly.
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "off")
    monkeypatch.setenv("HALO_NVFP4_FROZEN_BWD", "off")
    plan_exact = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024)
    assert (
        not plan_exact.int4_gu
        and not plan_exact.mxfp8_w_aug
        and not plan_exact.nvfp4_w_aug
        and not plan_exact.nvfp4_bwd_w_aug
        and not plan_exact.fused_swiglu_lora_bwd
        and not plan_exact.fused_o_gate_nvfp4_bwd
        and plan_exact.nvfp4_fwd_mode == "off"
    )

    # Named PrecisionGraphKey catches single-axis flips and does not thrash tiny models (w_aug_active=False).
    k = PrecisionGraphKey(
        fp8_mode="all",
        fp8_backend="mxfp8",
        sub_backends=("mxfp8", "mxfp8", "mxfp8", "mxfp8"),
        nvfp4_bwd_mode="all",
        nvfp4_fwd_mode="mlp_prefix",
        mxfp8_w_aug_requested=True,
        mxfp8_w_aug_active=False,
        nvfp4_w_aug_requested=True,
        nvfp4_w_aug_active=False,
    )
    assert not k.needs_pre_pack_clear(
        fp8_mode="all",
        fp8_backend="mxfp8",
        nvfp4_bwd_mode="all",
        nvfp4_fwd_mode="mlp_prefix",
        mxfp8_w_aug_requested=True,
        nvfp4_w_aug_requested=True,
    )
    assert k.needs_pre_pack_clear(
        fp8_mode="all",
        fp8_backend="mxfp8",
        nvfp4_bwd_mode="all",
        nvfp4_fwd_mode="mlp_prefix",
        mxfp8_w_aug_requested=True,
        nvfp4_w_aug_requested=False,
    )
    assert k.needs_pre_pack_clear(
        fp8_mode="all", fp8_backend="mxfp8", nvfp4_bwd_mode="all", nvfp4_fwd_mode="off", mxfp8_w_aug_requested=True
    )
    assert k.needs_pre_pack_clear(
        fp8_mode="all", fp8_backend="mxfp8", nvfp4_bwd_mode="all", nvfp4_fwd_mode="mlp_prefix", mxfp8_w_aug_requested=False
    )
    assert k.needs_pre_pack_clear(
        fp8_mode="all", fp8_backend="deepgemm", nvfp4_bwd_mode="all", nvfp4_fwd_mode="mlp_prefix", mxfp8_w_aug_requested=True
    )
    k_bf16 = PrecisionGraphKey(fp8_mode="off", fp8_backend="", nvfp4_bwd_mode="off")
    assert k_bf16.needs_pre_pack_clear(
        fp8_mode="off", fp8_backend="", nvfp4_bwd_mode="all", nvfp4_fwd_mode="off", mxfp8_w_aug_requested=False
    )
    assert k.needs_pre_pack_clear(
        fp8_mode="all",
        fp8_backend="mxfp8",
        nvfp4_bwd_mode="all",
        nvfp4_fwd_mode="mlp_prefix",
        mxfp8_w_aug_requested=True,
        nvfp4_w_aug_requested=True,
        nvfp4_bwd_w_aug_requested=True,
    )
    assert k.needs_pre_pack_clear(
        fp8_mode="all",
        fp8_backend="mxfp8",
        nvfp4_bwd_mode="all",
        nvfp4_fwd_mode="mlp_prefix",
        mxfp8_w_aug_requested=True,
        nvfp4_w_aug_requested=True,
        fused_swiglu_lora_bwd=True,
    )
    assert k.needs_pre_pack_clear(
        fp8_mode="all",
        fp8_backend="mxfp8",
        nvfp4_bwd_mode="all",
        nvfp4_fwd_mode="mlp_prefix",
        mxfp8_w_aug_requested=True,
        nvfp4_w_aug_requested=True,
        fused_o_gate_nvfp4_bwd=True,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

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
from halo.models.families import muse_glimmer as muse_glimmer_family
from halo.models.head_transform import HeadTransform
from halo.trainers import sft as sft_mod
from halo.trainers.hidden_state_forward import ProjectedModel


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

    assert (
        resolve_ce_mode("auto", fp8_mode="all", fp8_backend="mxfp8", nvfp4_enabled=True, model_qualified=True) == "fp8"
    )
    assert (
        resolve_ce_mode("auto", fp8_mode="all", fp8_backend="mxfp8", nvfp4_enabled=True, model_qualified=False)
        == "off"
    )
    assert (
        resolve_ce_mode("off", fp8_mode="all", fp8_backend="mxfp8", nvfp4_enabled=True, model_qualified=True) == "off"
    )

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
    unqual_warm = resolve_precision_plan(dev, ce_pref=fused_linear_ce_lowp.fused_ce_lowp_mode(), model_qualified=False)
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
    monkeypatch.setenv("HALO_NVFP4_W_AUG", "0")
    monkeypatch.setenv("HALO_NVFP4_W_BWD_AUG", "0")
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

    # Default HALO_NVFP4_FWD_MIN_TOKENS=512 enables 'mlp_prefix' at 1024x1 and 4096x1 while keeping <=512 'off';
    # explicit override HALO_NVFP4_FWD_MIN_TOKENS=1536 gates 1024x1 unless sticky R19 preserves an existing pack.
    plan_1k = resolve_precision_plan(dev, tokens=1024, auto_min_m=1024)
    assert plan_1k.nvfp4_fwd_mode == "mlp_prefix"
    assert plan_1k.mxfp8_w_aug is True
    assert plan_1k.int4_gu is True
    assert resolve_precision_plan(dev, tokens=512, auto_min_m=512).nvfp4_fwd_mode == "off"

    plan_4k = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024)
    assert plan_4k.nvfp4_fwd_mode == "mlp_prefix"
    assert plan_4k.nvfp4_fwd_enabled is True
    assert plan_4k.nvfp4_w_aug is False

    monkeypatch.setenv("HALO_NVFP4_W_AUG", "1")
    assert resolve_precision_plan(dev, tokens=1024, auto_min_m=1024).nvfp4_w_aug is True
    assert resolve_precision_plan(dev, tokens=512, auto_min_m=512).nvfp4_w_aug is False
    monkeypatch.setenv("HALO_NVFP4_FWD_MIN_TOKENS", "1536")
    assert resolve_precision_plan(dev, tokens=1024, auto_min_m=1024).nvfp4_fwd_mode == "off"
    assert resolve_precision_plan(dev, tokens=1024, auto_min_m=1024).nvfp4_w_aug is False
    plan_1k_sticky_1536 = resolve_precision_plan(
        dev, tokens=1024, auto_min_m=1024, existing_nvfp4_fwd_mode="mlp_prefix"
    )
    assert plan_1k_sticky_1536.nvfp4_fwd_mode == "mlp_prefix" and plan_1k_sticky_1536.nvfp4_w_aug is True
    monkeypatch.delenv("HALO_NVFP4_FWD_MIN_TOKENS", raising=False)
    plan_4k_waug = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024)
    assert plan_4k_waug.nvfp4_w_aug is True
    assert plan_4k_waug.nvfp4_w_aug_for_tokens(4096) is True
    assert plan_4k_waug.nvfp4_w_aug_for_tokens(512) is False
    assert plan_4k_waug.nvfp4_w_bwd_aug is False

    monkeypatch.setenv("HALO_NVFP4_W_BWD_AUG", "1")
    # Default HALO_NVFP4_BWD_AUG_MIN_TOKENS=512 enables W_bwd_aug at 1024x1 (Pareto win) and disables at <=512.
    assert resolve_precision_plan(dev, tokens=1024, auto_min_m=1024).nvfp4_w_bwd_aug is True
    assert resolve_precision_plan(dev, tokens=512, auto_min_m=512).nvfp4_w_bwd_aug is False
    monkeypatch.setenv("HALO_NVFP4_BWD_AUG_MIN_TOKENS", "1536")
    assert resolve_precision_plan(dev, tokens=1024, auto_min_m=1024).nvfp4_w_bwd_aug is False
    assert (
        resolve_precision_plan(dev, tokens=1024, auto_min_m=1024, existing_nvfp4_w_bwd_aug=True).nvfp4_w_bwd_aug
        is True
    )
    monkeypatch.delenv("HALO_NVFP4_BWD_AUG_MIN_TOKENS", raising=False)
    plan_4k_bwd = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024)
    assert plan_4k_bwd.nvfp4_w_bwd_aug is True
    assert plan_4k_bwd.nvfp4_w_bwd_aug_for_tokens(4096) is True
    assert plan_4k_bwd.nvfp4_w_bwd_aug_for_tokens(512) is False

    plan_1k_sticky = resolve_precision_plan(dev, tokens=1024, auto_min_m=1024, existing_nvfp4_fwd_mode="mlp_prefix")
    assert plan_1k_sticky.nvfp4_fwd_mode == "mlp_prefix"
    assert plan_1k_sticky.nvfp4_w_aug is True
    assert (
        resolve_precision_plan(dev, tokens=1000, auto_min_m=1024, existing_nvfp4_fwd_mode="mlp_prefix").nvfp4_fwd_mode
        == "off"
    )

    # Pure exact BF16 (off/off/off) disables auto INT4 gate_up, MXFP8 W_aug, NVFP4 W_aug, and NVFP4 forward cleanly.
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "off")
    monkeypatch.setenv("HALO_NVFP4_FROZEN_BWD", "off")
    plan_exact = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024)
    assert (
        not plan_exact.int4_gu
        and not plan_exact.mxfp8_w_aug
        and not plan_exact.nvfp4_w_aug
        and not plan_exact.nvfp4_w_bwd_aug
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
        nvfp4_w_bwd_aug_requested=True,
        nvfp4_w_bwd_aug_active=False,
    )
    assert not k.needs_pre_pack_clear(
        fp8_mode="all",
        fp8_backend="mxfp8",
        nvfp4_bwd_mode="all",
        nvfp4_fwd_mode="mlp_prefix",
        mxfp8_w_aug_requested=True,
        nvfp4_w_aug_requested=True,
        nvfp4_w_bwd_aug_requested=True,
    )
    assert k.needs_pre_pack_clear(
        fp8_mode="all",
        fp8_backend="mxfp8",
        nvfp4_bwd_mode="all",
        nvfp4_fwd_mode="mlp_prefix",
        mxfp8_w_aug_requested=True,
        nvfp4_w_aug_requested=True,
        nvfp4_w_bwd_aug_requested=False,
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
        fp8_mode="all",
        fp8_backend="mxfp8",
        nvfp4_bwd_mode="all",
        nvfp4_fwd_mode="mlp_prefix",
        mxfp8_w_aug_requested=False,
    )
    assert k.needs_pre_pack_clear(
        fp8_mode="all",
        fp8_backend="deepgemm",
        nvfp4_bwd_mode="all",
        nvfp4_fwd_mode="mlp_prefix",
        mxfp8_w_aug_requested=True,
    )
    k_bf16 = PrecisionGraphKey(fp8_mode="off", fp8_backend="", nvfp4_bwd_mode="off")
    assert k_bf16.needs_pre_pack_clear(
        fp8_mode="off", fp8_backend="", nvfp4_bwd_mode="all", nvfp4_fwd_mode="off", mxfp8_w_aug_requested=False
    )


def test_auto_mode_isolates_small_tokens_multi_gpu_non_muse_and_standalone_callers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``auto`` activates only on qualified single-GPU runs with tokens >= min_m and stays exact BF16 elsewhere."""
    dev = _fake_cuda_device(0)
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "auto")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8_BACKEND", "auto")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_MXFP8_W_AUG", "1")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_INT4_GU", "auto")
    monkeypatch.setenv("HALO_NVFP4_FROZEN_BWD", "auto")
    monkeypatch.setenv("HALO_NVFP4_FROZEN_FWD", "auto")
    monkeypatch.setenv("HALO_FUSED_CE_LOWP", "auto")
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

    assert frozen_fp8.frozen_fp8_mode() == "auto"
    assert nvfp4_adjoint.nvfp4_bwd_mode() == "auto"
    assert nvfp4_adjoint.nvfp4_fwd_mode() == "auto"

    # Standalone callers without a resolved plan remain exact BF16 under ``auto``.
    assert not nvfp4_adjoint.nvfp4_bwd_enabled(dev)
    assert not nvfp4_adjoint.nvfp4_bwd_uses("down", dev)
    assert not nvfp4_adjoint.nvfp4_fwd_enabled(dev)
    assert not nvfp4_adjoint.nvfp4_fwd_uses("gu", 0, 52, dev)
    assert fused_linear_ce_lowp._resolve_effective_mode(dev) == "off"
    assert nvfp4_adjoint.nvfp4_bwd_uses("down", dev, mode_override="all")
    assert nvfp4_adjoint.nvfp4_fwd_uses("gu", 0, 52, dev, mode_override="mlp_prefix")

    # Qualified single-GPU Blackwell at 4096 and 1024 activates expected modes; small-token (64, 512) stays exact BF16.
    p4k = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024, model_qualified=True, single_gpu=True)
    assert p4k.fp8_mode == "all" and p4k.fp8_backend == "mxfp8"
    assert p4k.nvfp4_mode == "all" and p4k.nvfp4_fwd_mode == "mlp_prefix"
    assert p4k.ce_mode == "fp8" and p4k.mxfp8_w_aug and p4k.int4_gu

    p1k = resolve_precision_plan(dev, tokens=1024, auto_min_m=1024, model_qualified=True, single_gpu=True)
    assert p1k.fp8_mode == "all" and p1k.nvfp4_mode == "all"
    assert p1k.nvfp4_fwd_mode == "mlp_prefix" and p1k.ce_mode == "fp8"

    full_tile = resolve_precision_plan(dev, tokens=8192)
    assert full_tile.nvfp4_fwd_mode == "mlp_half_gu"
    assert resolve_precision_plan(dev, tokens=8176).nvfp4_fwd_mode == "mlp_prefix"
    assert resolve_precision_plan(dev, tokens=4096, tile_rows=4096).nvfp4_fwd_mode == "mlp_half_gu"
    assert resolve_precision_plan(dev, tokens=8192, tile_rows=0).nvfp4_fwd_mode == "mlp_prefix"
    for start, next_rows, gate_count in ((full_tile, 1024, 26), (p4k, 16384, 16)):
        reused = resolve_precision_plan(
            dev, tokens=next_rows, auto_min_m=1024, existing_nvfp4_fwd_mode=start.nvfp4_fwd_mode
        )
        assert reused.nvfp4_fwd_mode == start.nvfp4_fwd_mode
        for role, count in (("gu", gate_count), ("down", 16), ("qkvg", 0), ("o", 0)):
            selected = [
                i
                for i in range(52)
                if nvfp4_adjoint.nvfp4_fwd_uses(role, i, 52, dev, mode_override=reused.nvfp4_fwd_mode)
            ]
            assert selected == list(range(count))
    with monkeypatch.context() as override:
        override.setenv("HALO_NVFP4_FWD_PREFIX_LAYERS", "10")
        assert nvfp4_adjoint.nvfp4_fwd_role_layers("gu", 52, mode=full_tile.nvfp4_fwd_mode) == 10
        override.setenv("HALO_NVFP4_FWD_GU_LAYERS", "19")
        assert nvfp4_adjoint.nvfp4_fwd_role_layers("gu", 52, mode=full_tile.nvfp4_fwd_mode) == 19
        override.setenv("HALO_NVFP4_FROZEN_FWD", "mlp_prefix")
        assert (
            resolve_precision_plan(dev, tokens=16384, existing_nvfp4_fwd_mode=full_tile.nvfp4_fwd_mode).nvfp4_fwd_mode
            == "mlp_prefix"
        )

    for tiny in (64, 82, 512):
        pt = resolve_precision_plan(dev, tokens=tiny, auto_min_m=1024, model_qualified=True, single_gpu=True)
        assert pt.fp8_mode == "off" and pt.fp8_backend is None
        assert pt.nvfp4_mode == "off" and pt.nvfp4_fwd_mode == "off"
        assert pt.ce_mode == "off" and not pt.mxfp8_w_aug and not pt.int4_gu

    # Multi-GPU (single_gpu=False) and non-Muse (model_qualified=False) stay 100% pure exact BF16 under ``auto``.
    pmg = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024, model_qualified=True, single_gpu=False)
    assert pmg.fp8_mode == "off" and pmg.nvfp4_mode == "off" and pmg.nvfp4_fwd_mode == "off" and pmg.ce_mode == "off"
    assert not pmg.int4_gu and not pmg.mxfp8_w_aug

    pnm = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024, model_qualified=False, single_gpu=True)
    assert pnm.fp8_mode == "off" and pnm.nvfp4_mode == "off" and pnm.nvfp4_fwd_mode == "off" and pnm.ce_mode == "off"

    # Hopper SM90 under ``auto`` activates rowwise scaled_mm FP8 at >= 2048, uses tolerance-safe
    # bwd + BF16 CE on standalone short shapes <= 1536 (sticky-preserved when an ``all`` pack exists),
    # and collapses NVFP4 to off everywhere.
    monkeypatch.setattr(frozen_fp8, "_sm_cap_cache", {})
    monkeypatch.setattr(nvfp4_adjoint, "_device_support_cache", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (9, 0))
    ph4k = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024, model_qualified=True, single_gpu=True)
    assert ph4k.fp8_mode == "all" and ph4k.fp8_backend == "scaled_mm"
    assert ph4k.nvfp4_mode == "off" and ph4k.nvfp4_fwd_mode == "off" and ph4k.ce_mode == "fp8"
    ph2k = resolve_precision_plan(dev, tokens=2048, auto_min_m=1024, model_qualified=True, single_gpu=True)
    assert ph2k.fp8_mode == "all" and ph2k.ce_mode == "fp8"
    for short_tok in (1024, 1536):
        phs = resolve_precision_plan(dev, tokens=short_tok, auto_min_m=1024, model_qualified=True, single_gpu=True)
        assert (
            phs.fp8_mode == "all"
            and phs.fp8_backend == "scaled_mm"
            and phs.bf16_fwd_roles == frozenset({"o"})
            and phs.ce_mode == "off"
        )
    monkeypatch.setenv("HALO_SM90_OPROJ_BF16_MAX_TOKENS", "0")
    for short_tok in (1024, 1536):
        phs_bwd = resolve_precision_plan(dev, tokens=short_tok, auto_min_m=1024, model_qualified=True, single_gpu=True)
        assert phs_bwd.fp8_mode == "bwd" and phs_bwd.fp8_backend == "scaled_mm" and phs_bwd.ce_mode == "off"
    monkeypatch.delenv("HALO_SM90_OPROJ_BF16_MAX_TOKENS", raising=False)
    # Sticky R19: existing 'all' pack from a wider microbatch must not thrash back to 'bwd' on a 1024 tail.
    ph1k_sticky = resolve_precision_plan(
        dev, tokens=1024, auto_min_m=1024, model_qualified=True, single_gpu=True, existing_fp8_pack_mode="all"
    )
    assert ph1k_sticky.fp8_mode == "all" and ph1k_sticky.ce_mode == "fp8"
    ph512 = resolve_precision_plan(dev, tokens=512, auto_min_m=1024, model_qualified=True, single_gpu=True)
    assert ph512.fp8_mode == "off" and ph512.ce_mode == "off"


def test_composite_muse_glimmer_propagates_precision_plan_and_marks_qualified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MuseGlimmerModel propagates language_model._halo_last_precision_plan for SFT head isolation (Catch D)."""
    muse_glimmer_family.apply_muse_glimmer_patches()
    assert (
        getattr(muse_glimmer_family.muse_glimmer_modeling.MuseGlimmerTextModel, "_halo_lowp_qualified", False) is True
    )
    assert getattr(muse_glimmer_family.muse_glimmer_modeling.MuseGlimmerModel, "_halo_lowp_qualified", False) is True

    sentinel_plan = resolve_precision_plan(torch.device("cpu"), model_qualified=False)

    class _FakeLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._halo_last_precision_plan = None

    class _FakeComposite(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _FakeLM()
            self.config = SimpleNamespace(image_token_id=-1, video_token_id=-2)

    def _orig_forward(self, **_kw):
        self.language_model._halo_last_precision_plan = sentinel_plan
        return SimpleNamespace(last_hidden_state=torch.zeros((1, 4, 8)))

    wrapped = muse_glimmer_family._build_composite_model_forward(_orig_forward)
    comp = _FakeComposite()
    comp.eval()
    wrapped(comp, input_ids=None, inputs_embeds=torch.zeros((1, 4, 8)))
    assert getattr(comp, "_halo_last_precision_plan", None) is sentinel_plan


def test_sft_fused_head_isolates_non_muse_backbones_from_lowp_ce(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-Muse backbones in SFTTrainer always receive an explicit model_qualified=False plan (Catch A)."""
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "all")
    monkeypatch.setenv("HALO_NVFP4_FROZEN_BWD", "all")
    monkeypatch.setenv("HALO_FUSED_CE_LOWP", "auto")

    captured: list[ResolvedPrecisionPlan | None] = []

    def _fake_ce(hidden, weight, labels, **kw):
        captured.append(kw.get("precision_plan"))
        return torch.tensor(1.0, requires_grad=True), torch.tensor(0.5)

    monkeypatch.setattr(sft_mod, "fused_linear_cross_entropy", _fake_ce)
    monkeypatch.setattr(sft_mod, "get_global_world_size", lambda: 1)

    class _NonMuseBackbone(torch.nn.Module):
        def forward(self, **_kw):
            return SimpleNamespace(last_hidden_state=torch.zeros((1, 4, 8), dtype=torch.bfloat16))

    head_lin = torch.nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
    head_lin.weight.requires_grad_(False)
    head_obj = SimpleNamespace(
        linear=head_lin,
        transform=HeadTransform(),
        projector=lambda: SimpleNamespace(weight=head_lin.weight, bias=None, transform=HeadTransform()),
    )
    projected = ProjectedModel(backbone=_NonMuseBackbone(), head=head_obj)
    fake_trainer = SimpleNamespace(
        model_accepts_loss_kwargs=False,
        args=SimpleNamespace(average_tokens_across_devices=False),
    )
    labels = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    sft_mod.DistributedSFTTrainer._fused_sft_head_forward(
        fake_trainer, projected, labels, num_items_in_batch=None, input_ids=labels
    )
    assert len(captured) == 1
    assert captured[0] is not None
    assert captured[0].model_qualified is False
    assert captured[0].ce_mode == "off"


def test_auto_mode_nvfp4_w_bwd_aug_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """HALO_NVFP4_W_BWD_AUG under auto mode activates only on qualified single-GPU SM100 tokens >= min_m."""
    dev = _fake_cuda_device(0)
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "auto")
    monkeypatch.setenv("HALO_NVFP4_FROZEN_BWD", "auto")
    monkeypatch.setenv("HALO_NVFP4_FROZEN_FWD", "auto")
    monkeypatch.setenv("HALO_NVFP4_W_BWD_AUG", "1")
    monkeypatch.setattr(frozen_fp8, "_sm_cap_cache", {})
    monkeypatch.setattr(nvfp4_adjoint, "_device_support_cache", {})
    monkeypatch.setattr(frozen_fp8, "_mxfp8_available", lambda: True)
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

    p_1k = resolve_precision_plan(dev, tokens=1024, auto_min_m=1024, single_gpu=True, model_qualified=True)
    assert p_1k.nvfp4_mode == "all" and p_1k.nvfp4_w_bwd_aug is True
    monkeypatch.setenv("HALO_NVFP4_BWD_AUG_MIN_TOKENS", "1536")
    p_1k_gated = resolve_precision_plan(dev, tokens=1024, auto_min_m=1024, single_gpu=True, model_qualified=True)
    assert p_1k_gated.nvfp4_mode == "all" and p_1k_gated.nvfp4_w_bwd_aug is False
    p_1k_sticky = resolve_precision_plan(
        dev, tokens=1024, auto_min_m=1024, single_gpu=True, model_qualified=True, existing_nvfp4_w_bwd_aug=True
    )
    assert p_1k_sticky.nvfp4_w_bwd_aug is True and p_1k_sticky.nvfp4_w_bwd_aug_for_tokens(1024) is True
    monkeypatch.delenv("HALO_NVFP4_BWD_AUG_MIN_TOKENS", raising=False)
    p_4k = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024, single_gpu=True, model_qualified=True)
    assert p_4k.nvfp4_mode == "all" and p_4k.nvfp4_w_bwd_aug is True and p_4k.nvfp4_w_bwd_aug_for_tokens(4096) is True

    # Extreme Rule 3(b) LoRA scaling outside [0.25, 4.0] falls back cleanly from W_bwd_aug.
    w_fake = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(256, 256), device=dev)
    b_fake = SimpleNamespace(device=dev, dtype=torch.bfloat16, ndim=2, shape=(256, 64), is_contiguous=lambda: True)
    assert muse_glimmer_family._nvfp4_bwd_aug_slot_tail(w_fake, (b_fake,), enabled=True, scalings=(2.0,)) == 128
    assert muse_glimmer_family._nvfp4_bwd_aug_slot_tail(w_fake, (b_fake,), enabled=True, scalings=(0.125,)) == 0
    assert muse_glimmer_family._nvfp4_bwd_aug_slot_tail(w_fake, (b_fake,), enabled=True, scalings=(8.0,)) == 0

    p_small = resolve_precision_plan(dev, tokens=512, auto_min_m=1024, single_gpu=True, model_qualified=True)
    assert p_small.nvfp4_mode == "off" and p_small.nvfp4_w_bwd_aug is False

    p_multi = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024, single_gpu=False, model_qualified=True)
    assert p_multi.nvfp4_mode == "off" and p_multi.nvfp4_w_bwd_aug is False

    p_unqual = resolve_precision_plan(dev, tokens=4096, auto_min_m=1024, single_gpu=True, model_qualified=False)
    assert p_unqual.nvfp4_mode == "off" and p_unqual.nvfp4_w_bwd_aug is False


def test_quantize_nvfp4_delayed_with_tail_rejects_uninitialized_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture-time delayed tail quantization fails loudly if the ring was never warmed outside graph capture."""
    slot = SimpleNamespace(ring_initialized=False)
    entry = SimpleNamespace(inv_sq=None, k_aug_tail=64, slot=slot)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="initialized delayed ring"):
        nvfp4_adjoint.quantize_nvfp4_delayed_with_tail(torch.zeros((32, 64), dtype=torch.bfloat16), entry)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""CPU contract tests for cross-family single-GPU exact-BF16 PEFT LoRA & adaptive GC accelerator."""

from __future__ import annotations

import functools
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.models import generic_lora_accel as gla


def _fake_ck_non_reentrant(fn, *args, use_reentrant: bool = False, **kwargs):
    return fn(*args, **kwargs)


def _fake_ck_reentrant(fn, *args, use_reentrant: bool = True, **kwargs):
    return fn(*args, **kwargs)


class _DummyLayer(nn.Module):
    def __init__(self, *, gc: bool = True, non_reentrant: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=False)
        self.gradient_checkpointing = gc
        self._gradient_checkpointing_func = functools.partial(
            _fake_ck_non_reentrant if non_reentrant else _fake_ck_reentrant,
            use_reentrant=(not non_reentrant),
        )


class _DummyBackbone(nn.Module):
    def __init__(self, num_layers: int, cfg: SimpleNamespace, *, gc: bool = True, non_reentrant: bool = True) -> None:
        super().__init__()
        self.config = cfg
        self.layers = nn.ModuleList([_DummyLayer(gc=gc, non_reentrant=non_reentrant) for _ in range(num_layers)])


class _DummyComposite(nn.Module):
    def __init__(self, lm: _DummyBackbone) -> None:
        super().__init__()
        self.language_model = lm
        self.config = SimpleNamespace(text_config=lm.config)


def test_estimate_and_plan_adaptive_uncheckpointed_layers_cpu() -> None:
    qwen_cfg = SimpleNamespace(
        hidden_size=2560,
        intermediate_size=9728,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=151936,
    )
    est_4k = gla.estimate_dense_decoder_layer_act_bytes(qwen_cfg, 4096)
    est_64k = gla.estimate_dense_decoder_layer_act_bytes(qwen_cfg, 65536)
    assert abs(est_64k - 16 * est_4k) <= 16
    # CE workspace uses c_cap = min(tokens, 4096) covering B200 single-row 4095-target cap.
    ce_4k = gla.estimate_fused_ce_head_workspace_bytes(qwen_cfg, 4096)
    ce_64k = gla.estimate_fused_ce_head_workspace_bytes(qwen_cfg, 65536)
    assert ce_4k == 4096 * (151936 + 2560) * 4
    assert ce_64k == ce_4k
    # Dense hidden-grad floor (2*T*H) activates when vocab is small and T is huge.
    tiny_vocab_cfg = SimpleNamespace(hidden_size=2560, vocab_size=128)
    assert gla.estimate_fused_ce_head_workspace_bytes(tiny_vocab_cfg, 65536) == 2 * 65536 * 2560

    assert gla.plan_adaptive_uncheckpointed_layers(36, est_4k, 168 * 1024**3, 178 * 1024**3, ce_4k) == 36
    assert gla.plan_adaptive_uncheckpointed_layers(36, est_4k, 130 * 1024**3, 141 * 1024**3, ce_4k) == 36
    k_64k = gla.plan_adaptive_uncheckpointed_layers(36, est_64k, 155 * 1024**3, 178 * 1024**3, ce_64k)
    assert 10 <= k_64k < 36
    assert gla.plan_adaptive_uncheckpointed_layers(36, est_4k * 8, 16 * 1024**3, 24 * 1024**3, ce_4k) == 0


def test_generic_single_gpu_lora_context_guards_and_exception_safety_cpu(monkeypatch) -> None:
    cfg = SimpleNamespace(
        hidden_size=2560,
        intermediate_size=9728,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=151936,
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (30 * 1024**3, 178 * 1024**3))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 148 * 1024**3)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 10 * 1024**3)
    fake_cuda = torch.device("cuda", 0)

    # 1. Eligible dense backbone relaxes all layers during forward and restores even on exception.
    bb = _DummyBackbone(8, cfg)
    bb.train()
    with pytest.raises(RuntimeError, match="boom"):
        with gla.generic_single_gpu_lora_context(bb, tokens=4096, device=fake_cuda, enabled=True):
            assert all(not layer.gradient_checkpointing for layer in bb.layers)
            raise RuntimeError("boom")
    assert all(layer.gradient_checkpointing for layer in bb.layers)

    # 2. Composite VLM (Muse-Glimmer) with _halo_lowp_qualified on language_model is strictly excluded
    #    even when nested inside PEFT-like PeftModel -> LoraModel -> ConditionalGeneration wrappers.
    lm_muse = _DummyBackbone(4, cfg)
    lm_muse._halo_lowp_qualified = True
    comp_muse = _DummyComposite(lm_muse)
    comp_muse.train()
    with gla.generic_single_gpu_lora_context(comp_muse, tokens=4096, device=fake_cuda, enabled=True):
        assert all(layer.gradient_checkpointing for layer in lm_muse.layers)
    assert getattr(comp_muse, "_halo_generic_lora_skip", False) is True

    class _PeftLikeWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.base_model = nn.Module()
            self.base_model.model = inner

        def get_base_model(self) -> nn.Module:
            return self.base_model.model

    lm_muse2 = _DummyBackbone(4, SimpleNamespace(**vars(cfg), model_type="muse_glimmer_text"))
    comp_muse2 = _DummyComposite(lm_muse2)
    peft_muse = _PeftLikeWrapper(comp_muse2)
    peft_muse.train()
    with gla.generic_single_gpu_lora_context(peft_muse, tokens=4096, device=fake_cuda, enabled=True):
        assert all(layer.gradient_checkpointing for layer in lm_muse2.layers)
    assert getattr(peft_muse, "_halo_generic_lora_skip", False) is True

    # 3. Composite VLM (Inkling-2-Mini) without _halo_lowp_qualified relaxes cleanly and restores.
    lm_ink = _DummyBackbone(4, cfg)
    comp_ink = _DummyComposite(lm_ink)
    comp_ink.train()
    with gla.generic_single_gpu_lora_context(comp_ink, tokens=4096, device=fake_cuda, enabled=True):
        assert all(not layer.gradient_checkpointing for layer in lm_ink.layers)
    assert all(layer.gradient_checkpointing for layer in lm_ink.layers)

    # 4. Reentrant checkpointing, mixed every_n_layers schedules, and looped models are never overridden.
    bb_re = _DummyBackbone(4, cfg, non_reentrant=False)
    bb_re.train()
    with gla.generic_single_gpu_lora_context(bb_re, tokens=4096, device=fake_cuda, enabled=True):
        assert all(layer.gradient_checkpointing for layer in bb_re.layers)

    bb_mix = _DummyBackbone(4, cfg)
    bb_mix.layers[1].gradient_checkpointing = False
    bb_mix.train()
    with gla.generic_single_gpu_lora_context(bb_mix, tokens=4096, device=fake_cuda, enabled=True):
        assert [layer.gradient_checkpointing for layer in bb_mix.layers] == [True, False, True, True]

    looped_cfg = SimpleNamespace(
        **vars(cfg),
        num_hidden_layers=4,
        loop_num_passes=2,
        loop_layer_index_start=1,
        loop_layer_index_end=3,
    )
    bb_loop = _DummyBackbone(4, looped_cfg)
    bb_loop.train()
    with gla.generic_single_gpu_lora_context(bb_loop, tokens=4096, device=fake_cuda, enabled=True):
        assert all(layer.gradient_checkpointing for layer in bb_loop.layers)


def test_fast_bf16_lora_linear_fn_autograd_parity_cpu() -> None:
    torch.manual_seed(7)
    x = torch.randn((2, 6, 16), dtype=torch.float32, requires_grad=True)
    w = torch.randn((12, 16), dtype=torch.float32)
    a = torch.randn((4, 16), dtype=torch.float32, requires_grad=True)
    b = torch.randn((12, 4), dtype=torch.float32, requires_grad=True)
    scaling = 2.0

    y_fast = gla._FastBf16LoraLinearFn.apply(x, w, a, b, a.detach(), b.detach(), scaling, 0.0, 0)
    dy = torch.randn_like(y_fast)
    y_fast.backward(dy)
    gx_fast, ga_fast, gb_fast = x.grad.clone(), a.grad.clone(), b.grad.clone()

    x2 = x.detach().clone().requires_grad_(True)
    a2 = a.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    y_ref = x2 @ w.t() + scaling * ((x2 @ a2.t()) @ b2.t())
    y_ref.backward(dy)

    torch.testing.assert_close(y_fast, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gx_fast, x2.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ga_fast, a2.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gb_fast, b2.grad, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

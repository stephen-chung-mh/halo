"""CPU unit tests for SFT automatic intra-batch microbatching guards and slicing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import halo.trainers.sft as sft_mod
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.trainers.sft import DistributedSFTTrainer, _resolve_auto_microbatch_size, _slice_batch_inputs


def test_resolve_auto_microbatch_size_splits_large_batches() -> None:
    batch = {
        "input_ids": torch.zeros((8, 4096), dtype=torch.long),
        "labels": torch.zeros((8, 4096), dtype=torch.long),
        "attention_mask": torch.ones((8, 4096), dtype=torch.long),
        "use_cache": False,
    }
    assert _resolve_auto_microbatch_size(batch, 8192) == 2

    batch_16k2 = {
        "input_ids": torch.zeros((2, 16384), dtype=torch.long),
        "labels": torch.zeros((2, 16384), dtype=torch.long),
    }
    assert _resolve_auto_microbatch_size(batch_16k2, 8192) == 1

    # B=1 or B*S <= max_tokens should not split
    batch_1 = {
        "input_ids": torch.zeros((1, 16384), dtype=torch.long),
        "labels": torch.zeros((1, 16384), dtype=torch.long),
    }
    assert _resolve_auto_microbatch_size(batch_1, 8192) is None

    batch_small = {
        "input_ids": torch.zeros((2, 4096), dtype=torch.long),
        "labels": torch.zeros((2, 4096), dtype=torch.long),
    }
    assert _resolve_auto_microbatch_size(batch_small, 8192) is None


def test_resolve_auto_microbatch_size_skips_forbidden_and_mismatched_inputs() -> None:
    base = {
        "input_ids": torch.zeros((4, 4096), dtype=torch.long),
        "labels": torch.zeros((4, 4096), dtype=torch.long),
    }
    for key in (TREE_ATTENTION_KEY, "pixel_values", "cu_seq_lens_q"):
        bad = {**base, key: torch.zeros((4, 1))}
        assert _resolve_auto_microbatch_size(bad, 8192) is None

    mismatched = {**base, "extra": torch.zeros((2, 4096))}
    assert _resolve_auto_microbatch_size(mismatched, 8192) is None


def test_slice_batch_inputs_preserves_scalars_and_slices_tensors() -> None:
    batch = {
        "input_ids": torch.arange(24).reshape(6, 4),
        "labels": torch.arange(24).reshape(6, 4),
        "use_cache": False,
    }
    s = _slice_batch_inputs(batch, 2, 4)
    assert s["use_cache"] is False
    assert torch.equal(s["input_ids"], batch["input_ids"][2:4])
    assert torch.equal(s["labels"], batch["labels"][2:4])


def test_auto_microbatch_loss_and_grad_match_unsplit_with_unequal_active_tokens() -> None:
    """Verify exact logical-batch active-token denominator parity even when model_accepts_loss_kwargs is False."""
    torch.manual_seed(0)
    vocab, hidden = 19, 8
    emb = torch.nn.Embedding(vocab, hidden)
    head = torch.nn.Linear(hidden, vocab, bias=False)
    input_ids = torch.randint(0, vocab, (4, 6))
    labels = input_ids.clone()
    # Unequal active token counts across the two microbatches (rows 0..1 vs 2..3)
    labels[0, 1:4] = -100
    labels[2, 1:2] = -100

    # Reference unsplit loss & gradients
    logits_full = head(emb(input_ids))
    loss_full = torch.nn.functional.cross_entropy(
        logits_full[:, :-1].reshape(-1, vocab), labels[:, 1:].reshape(-1), ignore_index=-100, reduction="mean"
    )
    loss_full.backward()
    ref_emb_grad = emb.weight.grad.clone()
    ref_head_grad = head.weight.grad.clone()

    # Microbatched with logical-batch active-token denominator (2 slices of B=2)
    emb.weight.grad = None
    head.weight.grad = None
    full_active = (labels[:, 1:] != -100).sum().clamp_min(1)
    total_loss = torch.zeros((), dtype=loss_full.dtype)
    for start in (0, 2):
        sub_ids = input_ids[start : start + 2]
        sub_lbl = labels[start : start + 2]
        sub_logits = head(emb(sub_ids))
        sub_sum = torch.nn.functional.cross_entropy(
            sub_logits[:, :-1].reshape(-1, vocab), sub_lbl[:, 1:].reshape(-1), ignore_index=-100, reduction="sum"
        )
        sub_loss = sub_sum / full_active
        sub_loss.backward()
        total_loss = total_loss + sub_loss.detach()

    assert torch.allclose(total_loss, loss_full.detach(), atol=1e-6, rtol=1e-6)
    assert torch.allclose(emb.weight.grad, ref_emb_grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(head.weight.grad, ref_head_grad, atol=1e-6, rtol=1e-6)


def test_resolve_fused_sft_entry_caches_unwrapping_and_respects_hooks(monkeypatch) -> None:
    """Wrapper resolution must run once per (model, accelerator) while honoring dynamically attached forward hooks."""
    base = torch.nn.Linear(4, 4)
    wrapper = torch.nn.Sequential(base)
    unwrap_calls = 0
    base_calls = 0

    class _FakeAccelerator:
        def unwrap_model(self, model):
            nonlocal unwrap_calls
            unwrap_calls += 1
            return base

    def _fake_base(model):
        nonlocal base_calls
        base_calls += 1
        return base

    fake_head = SimpleNamespace(tuner=None)
    monkeypatch.setattr(sft_mod, "base_transformers_model", _fake_base)
    monkeypatch.setattr(sft_mod, "reject_backbone_without_image_inputs", lambda _m: None)
    monkeypatch.setattr(sft_mod, "hidden_state_backbone", lambda _m: base)
    monkeypatch.setattr(sft_mod, "resolve_head_transform", lambda _b: SimpleNamespace())
    monkeypatch.setattr(sft_mod, "resolve_output_embedding", lambda _m, _t: fake_head)

    trainer = object.__new__(DistributedSFTTrainer)
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False, is_tp_mode=False, is_pp_mode=False)
    trainer.args = SimpleNamespace(use_liger_kernel=False, loss_type="nll")
    trainer.accelerator = _FakeAccelerator()
    trainer.aux_loss_enabled = False
    trainer.label_smoother = None
    trainer.compute_loss_func = None
    trainer.compute_metrics = None
    trainer.preprocess_logits_for_metrics = None
    trainer._fused_sft_projected_cache = {}
    trainer._fused_head_transforms = {}

    inputs = {"input_ids": torch.zeros((1, 4), dtype=torch.long)}
    labels = torch.zeros((1, 4), dtype=torch.long)

    first = trainer._can_use_fused_sft_head(wrapper, inputs, labels, return_outputs=False, prediction_loss_only=None)
    second = trainer._can_use_fused_sft_head(wrapper, inputs, labels, return_outputs=False, prediction_loss_only=None)
    third = trainer._resolve_fused_sft_projected(wrapper)

    assert first is not None and second is not None
    assert first[0] is base and second[0] is base
    assert first[1] is second[1] is third
    assert base_calls == 1
    assert unwrap_calls == 1

    handle = base.register_forward_hook(lambda _m, _i, _o: None)
    try:
        assert trainer._resolve_fused_sft_entry(wrapper) is None
        assert base_calls == 1
        assert unwrap_calls == 1
    finally:
        handle.remove()

    assert trainer._resolve_fused_sft_entry(wrapper) is not None
    assert base_calls == 1

    # Replacing accelerator invalidates cached unwrap
    trainer.accelerator = _FakeAccelerator()
    assert trainer._resolve_fused_sft_entry(wrapper) is not None
    assert base_calls == 2
    assert unwrap_calls == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

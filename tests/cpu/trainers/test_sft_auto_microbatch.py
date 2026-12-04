"""CPU unit tests for SFT automatic intra-batch microbatching guards and slicing."""

from __future__ import annotations

import pytest
import torch

from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.trainers.sft import _resolve_auto_microbatch_size, _slice_batch_inputs

pytestmark = pytest.mark.cpu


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

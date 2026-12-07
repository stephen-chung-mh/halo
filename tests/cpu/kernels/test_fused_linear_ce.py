#!/usr/bin/env python
"""CPU equivalence tests for active-token-compacted single-pass fused softcapped linear cross-entropy."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import fused_linear_ce
from halo.kernels.fused_linear_ce import fused_linear_cross_entropy


def _eager_reference(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    num_items_in_batch: int | None = None,
    hidden_scale: float | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    vocab_cut: int | None = None,
):
    h = hidden if hidden_scale is None else hidden * hidden_scale
    w = weight if vocab_cut is None else weight[:vocab_cut]
    b = None if bias is None else (bias if vocab_cut is None else bias[:vocab_cut])
    logits = F.linear(h, w, b).float()
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    mask = shift_labels != -100
    if not mask.any():
        return (logits.sum() * 0.0), torch.zeros(())
    if num_items_in_batch is not None:
        loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="sum") / float(
            num_items_in_batch
        )
    else:
        loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="mean")
    acc = ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum().float() / mask.sum().float()
    return loss, acc


@pytest.mark.parametrize(
    ("logit_scale", "softcap", "hidden_scale", "vocab_cut", "use_bias", "train_weight", "num_items"),
    [
        (0.196, 20.0, None, None, False, False, None),
        (0.196, 20.0, None, None, False, True, 40),
        (None, None, 0.5, 96, True, True, None),
        (0.5, None, None, None, False, False, None),
    ],
)
def test_fused_linear_ce_matches_eager_forward_and_backward(
    logit_scale, softcap, hidden_scale, vocab_cut, use_bias, train_weight, num_items
):
    torch.manual_seed(7)
    batch, seq_len, hidden_dim, vocab = 2, 19, 32, 128
    h_ref = torch.randn(batch, seq_len, hidden_dim, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(vocab, hidden_dim, dtype=torch.float32, requires_grad=train_weight)
    b_ref = torch.randn(vocab, dtype=torch.float32, requires_grad=train_weight) if use_bias else None

    h_fused = h_ref.detach().clone().requires_grad_(True)
    w_fused = w_ref.detach().clone().requires_grad_(train_weight)
    b_fused = b_ref.detach().clone().requires_grad_(train_weight) if use_bias else None

    eff_vocab = vocab if vocab_cut is None else vocab_cut
    labels = torch.randint(0, eff_vocab, (batch, seq_len))
    labels[:, :5] = -100
    labels[1, 12:15] = -100

    loss_ref, acc_ref = _eager_reference(
        h_ref,
        w_ref,
        labels,
        bias=b_ref,
        num_items_in_batch=num_items,
        hidden_scale=hidden_scale,
        logit_scale=logit_scale,
        softcap=softcap,
        vocab_cut=vocab_cut,
    )
    loss_ref.backward()

    loss_fused, acc_fused = fused_linear_cross_entropy(
        h_fused,
        w_fused,
        labels,
        bias=b_fused,
        num_items_in_batch=num_items,
        hidden_scale=hidden_scale,
        logit_scale=logit_scale,
        softcap=softcap,
        vocab_cut=vocab_cut,
    )
    loss_fused.backward()

    torch.testing.assert_close(loss_fused, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(acc_fused, acc_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(h_fused.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    if train_weight:
        torch.testing.assert_close(w_fused.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
        if use_bias:
            torch.testing.assert_close(b_fused.grad, b_ref.grad, atol=1e-5, rtol=1e-5)


def test_fused_linear_ce_handles_all_masked_labels():
    h = torch.randn(2, 8, 16, requires_grad=True)
    w = torch.randn(32, 16, requires_grad=False)
    labels = torch.full((2, 8), -100, dtype=torch.long)
    loss, acc = fused_linear_cross_entropy(h, w, labels, logit_scale=0.196, softcap=20.0)
    loss.backward()
    assert float(loss.detach()) == 0.0
    assert float(acc.detach()) == 0.0
    assert torch.equal(h.grad, torch.zeros_like(h))


def test_fused_linear_ce_saturated_softcap_precomputed_active_and_grad_scale():
    torch.manual_seed(41)
    batch, seq_len, hidden_dim, vocab = 2, 16, 32, 128
    # Scale inputs so |raw * logit_scale / softcap| reaches >= 3.0 (saturated tanh regime).
    h_ref = (torch.randn(batch, seq_len, hidden_dim) * 8.0).requires_grad_(True)
    w_ref = (torch.randn(vocab, hidden_dim) * 1.5).requires_grad_(True)
    h_fus = h_ref.detach().clone().requires_grad_(True)
    w_fus = w_ref.detach().clone().requires_grad_(True)
    labels = torch.randint(0, vocab, (batch, seq_len))
    labels[:, :4] = -100
    active_idx = torch.nonzero(labels[:, 1:].reshape(-1) != -100, as_tuple=False).squeeze(-1)

    loss_r, acc_r = _eager_reference(h_ref, w_ref, labels, logit_scale=0.196, softcap=20.0)
    (loss_r * 3.5).backward()

    loss_f, acc_f = fused_linear_cross_entropy(
        h_fus, w_fus, labels, logit_scale=0.196, softcap=20.0, active_indices=active_idx
    )
    (loss_f * 3.5).backward()

    torch.testing.assert_close(loss_f, loss_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(acc_f, acc_r, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(h_fus.grad, h_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w_fus.grad, w_ref.grad, atol=1e-4, rtol=1e-4)


def test_multiple_tiles_and_repeated_first_derivatives(monkeypatch):
    monkeypatch.setattr(fused_linear_ce, "_MAX_CHUNK_ROWS", 3)
    torch.manual_seed(71)
    hidden = torch.randn(2, 9, 16).transpose(0, 1).contiguous().transpose(0, 1).requires_grad_()
    weight = torch.randn(31, 16, requires_grad=True)
    bias = torch.randn(31, requires_grad=True)
    labels = torch.randint(31, (2, 9))
    labels[:, 2::3] = -100
    args = {"bias": bias, "hidden_scale": 0.5, "logit_scale": 0.196, "softcap": 20.0}
    reference, accuracy = _eager_reference(hidden, weight, labels, **args)
    loss, measured_accuracy = fused_linear_cross_entropy(hidden, weight, labels, **args)
    torch.testing.assert_close(loss, reference)
    assert torch.equal(measured_accuracy, accuracy)
    params = (hidden, weight, bias)
    for scale in (0.25, -2.0, 0.0, 1.0):
        keep = scale != 1.0
        expected = torch.autograd.grad(reference * scale, params, retain_graph=keep)
        actual = torch.autograd.grad(loss * scale, params, retain_graph=keep)
        for x, y in zip(actual, expected, strict=True):
            torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    ("active", "reverse", "expected_writes"),
    [(10, False, 4), (9, False, 3), (8, False, 3), (1, False, 1), (10, True, 0)],
)
@pytest.mark.parametrize(("width", "vocab"), [(3, 5), (64, 129), (64, 769)])
def test_frozen_head_gradient_workspace_scatter(monkeypatch, active, reverse, expected_writes, width, vocab):
    class Rows:
        def __getitem__(self, grid):
            def run(logits, bias, targets, losses, correct, *args, **kwargs):
                logits.copy_(targets[:, None].expand_as(logits))
                losses.fill_(1)
                correct.zero_()

            return run

    monkeypatch.setattr(fused_linear_ce, "_MAX_CHUNK_ROWS", 3)
    monkeypatch.setattr(fused_linear_ce, "_softcapped_ce_inplace_bwd_kernel", Rows())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda tensor: True))
    hidden = torch.ones(2, 6, width, requires_grad=True)
    weight = (torch.arange(vocab * width, dtype=torch.float32) % 17).view(vocab, width)
    labels = torch.arange(12).view(2, 6) % 4 + 1
    indices = torch.arange(10 - active, 10)
    expected = torch.zeros_like(hidden).view(-1, width)
    physical = indices + indices // 5
    expected[physical] = labels[:, 1:].reshape(-1)[indices, None] * weight.sum(0)
    if reverse:
        indices = indices.flip(0)
    writes = []
    mm = torch.mm

    def observed_mm(left, right, *, out):
        writes.append(out.untyped_storage().nbytes() // (width * out.element_size()))
        return mm(left, right, out=out)

    monkeypatch.setattr(torch, "mm", observed_mm)
    loss, _ = fused_linear_cross_entropy(
        hidden, weight, labels, active_indices=indices, active_indices_strictly_increasing=not reverse
    )
    compact = width == 64 and vocab == 769
    assert writes == [active if compact else 12] * expected_writes
    for coefficient in (1.0, -0.5):
        (grad,) = torch.autograd.grad(loss * coefficient, hidden, retain_graph=coefficient == 1)
        assert torch.equal(grad.view(-1, width), expected * coefficient)


def test_chunk_rows_mxfp8_b200_uses_3584_while_bf16_keeps_2560(monkeypatch):
    """On >=150 GiB B200, MXFP8 CE selects 3584 rows at 16k/32k (avoiding 2560 wave trough) while BF16 keeps 2560."""
    fake_cuda = torch.device("cuda", 0)
    monkeypatch.setattr(fused_linear_ce, "_device_total_memory", lambda _dev: 180 * (1024**3))
    for total_tokens in (16384, 32768):
        assert (
            fused_linear_ce._chunk_rows(
                total_tokens, 202048, total_tokens=total_tokens, device=fake_cuda, prefer_mxfp8_chunk=True
            )
            == 3584
        )
        assert (
            fused_linear_ce._chunk_rows(
                total_tokens, 202048, total_tokens=total_tokens, device=fake_cuda, prefer_mxfp8_chunk=False
            )
            == 2560
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

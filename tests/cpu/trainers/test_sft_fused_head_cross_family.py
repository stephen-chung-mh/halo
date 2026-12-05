"""CPU parity tests verifying DistributedSFTTrainer's fused linear-CE head across non-Muse HeadTransform families."""

from __future__ import annotations

import types
from collections import defaultdict

import pytest
import torch
import transformers
from peft import LoraConfig, get_peft_model

import halo.kernels.fused_linear_ce as fused_linear_ce
import halo.trainers.sft as sft_mod
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.models import TINY_INKLING_CONFIG, TINY_MINICPM3_CONFIG
from tests.common.tiny_models import (
    TINY_DENSE_ATTENTION_FAMILIES,
    TINY_DENSE_FAMILY,
    TINY_MOE_FAMILIES,
    TinyFamily,
    tiny_family_model,
)

TINY = {"num_hidden_layers": 2}
RAGGED = [list(range(3, 16)), list(range(7, 16))]
MINICPM3 = TinyFamily(
    lambda overrides: transformers.MiniCPM3ForCausalLM(
        transformers.MiniCPM3Config(**{**TINY_MINICPM3_CONFIG, **overrides})
    )
)


def _bare_sft_trainer(model: torch.nn.Module) -> DistributedSFTTrainer:
    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = model
    trainer.cp_config = types.SimpleNamespace(cp_rank=0)
    trainer.parallelism_config = types.SimpleNamespace(
        cp_size=1,
        is_cp_mode=False,
        is_tp_mode=False,
        is_pp_mode=False,
        non_dp_replication_factor=1,
    )
    trainer.args = types.SimpleNamespace(
        use_liger_kernel=False,
        use_cpu=False,
        loss_type="nll",
        average_tokens_across_devices=False,
        n_gpu=1,
    )
    trainer.model_accepts_loss_kwargs = False
    trainer.aux_loss_enabled = False
    trainer.label_smoother = None
    trainer.compute_loss_func = None
    trainer.compute_metrics = None
    trainer.preprocess_logits_for_metrics = None
    trainer.accelerator = types.SimpleNamespace(
        device=torch.device("cpu"),
        unwrap_model=lambda m: m,
        num_processes=1,
    )
    trainer._warned_empty_labels = True
    trainer._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    trainer._total_train_tokens = 0
    trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    trainer._fused_sft_projected_cache = {}
    trainer._fused_head_transforms = {}
    return trainer


def _batch(vocab: int, supervised: list[list[int]]) -> dict[str, torch.Tensor]:
    input_ids = torch.randint(0, vocab, (2, 16), generator=torch.Generator().manual_seed(11))
    labels = torch.full_like(input_ids, LABEL_IGNORE_INDEX)
    for row, positions in enumerate(supervised):
        labels[row, positions] = input_ids[row, positions]
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}


def _run_step(
    monkeypatch,
    trainer: DistributedSFTTrainer,
    batch: dict[str, torch.Tensor],
    *,
    fused: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | None], float]:
    monkeypatch.setattr(sft_mod, "fused_sft_head_enabled", lambda: fused)
    trainer._fused_sft_projected_cache.clear()
    trainer._loss_metrics["train"] = WorldMetrics()
    trainer.model.zero_grad(set_to_none=True)
    torch.manual_seed(17)
    loss = trainer.compute_loss(trainer.model, dict(batch))
    loss.backward()
    grads = {
        name: None if p.grad is None else p.grad.detach().clone()
        for name, p in trainer.model.named_parameters()
        if p.requires_grad
    }
    flushed = trainer._loss_metrics["train"].flush()
    acc = float(flushed.get("mean_token_accuracy", 0.0))
    return loss.detach().clone(), grads, acc


def _assert_fused_matches_eager(
    monkeypatch,
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> tuple[DistributedSFTTrainer, dict[str, torch.Tensor | None]]:
    monkeypatch.setattr(fused_linear_ce, "_MAX_CHUNK_ROWS", 5)
    trainer = _bare_sft_trainer(model)
    eager_loss, eager_grads, eager_acc = _run_step(monkeypatch, trainer, batch, fused=False)
    fused_loss, fused_grads, fused_acc = _run_step(monkeypatch, trainer, batch, fused=True)

    torch.testing.assert_close(fused_loss, eager_loss, rtol=rtol, atol=atol)
    assert fused_acc == pytest.approx(eager_acc, rel=1e-6, abs=1e-6)
    assert fused_grads.keys() == eager_grads.keys()
    for name, grad in fused_grads.items():
        ref = eager_grads[name]
        if ref is None:
            assert grad is None, f"{name} received a gradient only on the fused path"
            continue
        assert grad is not None, f"{name} missed its gradient on the fused path"
        rel_err = (grad - ref).norm() / ref.norm().clamp_min(1e-12)
        assert rel_err < 10 * rtol, f"{name}: relative gradient error {rel_err:.3g}"
    return trainer, fused_grads


def test_fused_sft_head_matches_eager_across_dense_softcap_and_hidden_scale_families(monkeypatch) -> None:
    """Identity (Qwen3), logit softcap (Gemma 2), and hidden-state scaling (MiniCPM3) all match eager SFT."""
    cases = [
        ("qwen3_identity", TINY_DENSE_FAMILY, {}, None),
        ("gemma2_softcap", TINY_DENSE_ATTENTION_FAMILIES["gemma2"], {}, "softcap"),
        ("minicpm3_hidden_scale", MINICPM3, {}, "hidden_scale"),
    ]
    for _name, family, overrides, expected_attr in cases:
        torch.manual_seed(0)
        model = tiny_family_model(family, overrides={**TINY, **overrides}).to(torch.float32).train()
        trainer, _ = _assert_fused_matches_eager(monkeypatch, model, _batch(model.config.vocab_size, RAGGED))
        projected = trainer._resolve_fused_sft_projected(model)
        assert projected is not None
        if expected_attr is not None:
            assert getattr(projected.head.transform, expected_attr) is not None


def test_fused_sft_head_matches_eager_with_inkling_padded_vocab_cut(monkeypatch) -> None:
    """Inkling applies both hidden_scale and vocab_cut; padded tail rows of lm_head receive zero gradient."""
    inkling = TINY_MOE_FAMILIES["inkling_text"]
    cut = TINY_INKLING_CONFIG["vocab_size"] - 12
    torch.manual_seed(0)
    model = tiny_family_model(inkling, overrides={**TINY, "unpadded_vocab_size": cut}).to(torch.float32).train()
    trainer, grads = _assert_fused_matches_eager(monkeypatch, model, _batch(cut, RAGGED), rtol=2e-4, atol=2e-5)
    projected = trainer._resolve_fused_sft_projected(model)
    assert projected is not None
    assert projected.head.transform.vocab_size == cut
    assert projected.head.transform.hidden_scale is not None
    head_grad = next(g for name, g in grads.items() if name.endswith("lm_head.weight"))
    assert head_grad is not None
    assert torch.equal(head_grad[cut:], torch.zeros_like(head_grad[cut:]))


def test_fused_sft_head_skips_when_lora_targets_lm_head(monkeypatch) -> None:
    """A LoRA adapter directly on lm_head must bypass the fused head path and retain exact eager gradients."""
    torch.manual_seed(0)
    base = tiny_family_model(TINY_DENSE_FAMILY, overrides=TINY).to(torch.float32)
    peft_model = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj", "lm_head"]),
    ).train()
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.25)
    trainer, grads = _assert_fused_matches_eager(monkeypatch, peft_model, _batch(base.config.vocab_size, RAGGED))
    assert trainer._resolve_fused_sft_projected(peft_model) is None
    assert any(
        "lm_head" in name and "lora_B" in name and g is not None and g.abs().sum() > 0
        for name, g in grads.items()
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

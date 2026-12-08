"""The EP clip applies its coefficient once: a pending scale on AdamWBF16, or in place elsewhere, equal to
clip-then-step. A coefficient never handed over trains unclipped with no other symptom."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, clip_coefficient

MAX_NORM = 0.5


class _EPTrainer(GradientClippingMixin):
    """On one rank with EP layers and no TP."""

    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.accelerator = SimpleNamespace(clip_grad_norm_=None)
        self.parallelism_config = SimpleNamespace(is_tp_mode=False)
        self._ep_layers = lambda: [object()]
        self._ep_config = SimpleNamespace()
        self._install_ep_clip()

    def _run_deferred_grad_sweep(self) -> None:
        pass

    def _compute_global_grad_norm(self, params) -> torch.Tensor:
        return torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(p.grad, dtype=torch.float32) for p in params])
        )


def _params(dtype: torch.dtype = torch.float32, seed: int = 0) -> list[nn.Parameter]:
    generator = torch.Generator().manual_seed(seed)
    params = [nn.Parameter(torch.randn(8, 4, generator=generator).to(dtype)) for _ in range(3)]
    for p in params:
        p.grad = (torch.randn(p.shape, generator=generator) * 3).to(dtype)  # Well past MAX_NORM.
    return params


def _named(params: list[nn.Parameter]) -> list[tuple[str, nn.Parameter]]:
    return [(f"p{i}", p) for i, p in enumerate(params)]


def _clip_then_step(optimizer_cls, dtype: torch.dtype = torch.float32) -> torch.optim.Optimizer:
    params = _params(dtype)
    norm = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(p.grad, dtype=torch.float32) for p in params])
    )
    for p in params:
        p.grad.mul_(clip_coefficient(MAX_NORM, norm))
    optimizer = optimizer_cls(_named(params), lr=1e-2)
    optimizer.step()
    return optimizer


def _assert_steps_match(optimizer: torch.optim.Optimizer, reference: torch.optim.Optimizer) -> None:
    """A first Adam step is nearly scale-invariant (``m / sqrt(v)``), so the moment shows the scale applied."""
    got, want = optimizer.param_groups[0]["params"], reference.param_groups[0]["params"]
    for p, ref in zip(got, want, strict=True):
        assert torch.equal(p.detach(), ref.detach()), "the step did not apply the clip coefficient as the clip would"
        if "exp_avg" in reference.state[ref]:
            assert torch.equal(optimizer.state[p]["exp_avg"], reference.state[ref]["exp_avg"])


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16), ids=("fp32", "bf16"))
def test_adamw_bf16_takes_the_scale_and_steps_as_if_clipped_first(dtype):
    """For bf16 the in-place multiply rounds to bf16, and the deferred scale must round the same way."""
    params = _params(dtype)
    grads_before = [p.grad.clone() for p in params]
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    trainer = _EPTrainer(optimizer)

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    assert torch.equal(optimizer._grad_scale, clip_coefficient(MAX_NORM, norm).reshape(()))
    for p, before in zip(params, grads_before, strict=True):
        assert torch.equal(p.grad, before), "the deferred path must leave the gradients unscaled"
    assert optimizer._grad_scale.bfloat16().float() != optimizer._grad_scale  # Premise: rounding matters.
    optimizer.step()
    _assert_steps_match(optimizer, _clip_then_step(AdamWBF16, dtype))


@pytest.mark.parametrize("optimizer_cls", (torch.optim.AdamW, torch.optim.SGD))
def test_another_optimizer_gets_the_gradients_scaled_in_place(optimizer_cls):
    params = _params()
    grads_before = [p.grad.clone() for p in params]
    optimizer = optimizer_cls(_named(params), lr=1e-2)
    trainer = _EPTrainer(optimizer)

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    coefficient = clip_coefficient(MAX_NORM, norm)
    for p, before in zip(params, grads_before, strict=True):
        torch.testing.assert_close(p.grad, before * coefficient, rtol=0, atol=0)
    optimizer.step()
    _assert_steps_match(optimizer, _clip_then_step(optimizer_cls))


def test_a_non_l2_norm_is_refused_rather_than_ignored():
    """The clip sums squared L2 shard norms, so an L1 or inf request would come back as L2."""
    params = _params()
    trainer = _EPTrainer(torch.optim.SGD(params, lr=1e-2))

    with pytest.raises(ValueError, match="norm_type=2 only"):
        trainer.accelerator.clip_grad_norm_(params, MAX_NORM, norm_type=1)


def test_installing_the_clip_on_a_model_without_ep_layers_raises():
    """A model without EP layers there has no expert grad sync at all."""

    class _NoEPLayers(_EPTrainer):
        def __init__(self):
            self.accelerator = SimpleNamespace(clip_grad_norm_=None)
            self._ep_layers = list
            self._install_ep_clip()

    with pytest.raises(RuntimeError, match="no EP-patched layers"):
        _NoEPLayers()


def test_installing_the_clip_without_an_ep_config_raises():
    """The expert legs reduce over its groups; without it they would drop silently."""

    class _NoEPConfig(_EPTrainer):
        def __init__(self):
            self.accelerator = SimpleNamespace(clip_grad_norm_=None)
            self._ep_layers = lambda: [object()]
            self._ep_config = None
            self._install_ep_clip()

    with pytest.raises(RuntimeError, match="no EPConfig was captured"):
        _NoEPConfig()


def test_local_deferred_clip_matches_clip_then_step_for_adamw_bf16():
    """Single-device runs hand the L2 clip scale directly to AdamWBF16 with bit-exact results."""
    params = _params(torch.bfloat16)
    grads_before = [p.grad.clone() for p in params]
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    fallback_calls = []

    class _LocalTrainer(GradientClippingMixin):
        def __init__(self):
            self.optimizer = optimizer
            self.accelerator = SimpleNamespace(
                clip_grad_norm_=lambda ps, mn, nt=2: fallback_calls.append((len(list(ps)), mn, nt))
                or torch.tensor(0.0)
            )
            self._install_single_gpu_clip()

    trainer = _LocalTrainer()
    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)
    assert not fallback_calls
    assert torch.equal(optimizer._grad_scale, clip_coefficient(MAX_NORM, norm).reshape(()))
    for p, before in zip(params, grads_before, strict=True):
        assert torch.equal(p.grad, before), "gradients should remain untouched until AdamWBF16 reads them"
    optimizer.step()
    _assert_steps_match(optimizer, _clip_then_step(AdamWBF16, torch.bfloat16))

    # Non-L2 norm delegates cleanly to the underlying clip callable.
    trainer.accelerator.clip_grad_norm_(params, MAX_NORM, norm_type=float("inf"))
    assert len(fallback_calls) == 1


def test_fast_module_train_preserves_pytorch_semantics():
    """Fast non-recursive model.train() preserves child evals, live edits, custom train(), and shared children."""

    class _Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.1))

    net = _Net()

    class _Trainer(GradientClippingMixin):
        def __init__(self, model):
            self.model = model
            self._install_fast_module_train()

    _Trainer(net)
    assert getattr(net, "_halo_fast_train_installed", False)

    # Child-only eval() and direct attribute flip are restored on net.train(True).
    net.block[1].eval()
    assert not net.block[1].training
    assert net.train(True) is net
    assert net.block[1].training

    # Whole-model eval() propagates to all descendants, and live module additions are picked up.
    net.eval()
    assert not net.training and not net.block[0].training and not net.block[1].training
    added = torch.nn.Dropout(0.2).eval()
    net.extra = added
    net.train(True)
    assert net.training and net.block[0].training and net.block[1].training and added.training

    # Custom train() override on a shared child delegates cleanly with single sibling invocation.
    custom_calls: list[bool] = []

    class _Custom(torch.nn.Module):
        def train(self, mode: bool = True):
            custom_calls.append(mode)
            return super().train(mode)

    shared = _Custom().eval()
    custom_calls.clear()
    net.c1 = shared
    net.c2 = shared
    net.train(True)
    assert custom_calls == [True] and shared.training

    with pytest.raises(ValueError, match="boolean"):
        net.train(1)  # type: ignore[arg-type]

    # Outer wrapper with custom train() still runs its hook while inner ModuleList container gets fast_train.
    outer_calls: list[bool] = []

    class _Outer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(10)])

        def train(self, mode: bool = True):
            outer_calls.append(mode)
            return super().train(mode)

    outer = _Outer()
    _Trainer(outer)
    assert getattr(outer.layers, "_halo_fast_train_installed", False)
    assert not getattr(outer, "_halo_fast_train_installed", False)
    outer.layers[9].eval()
    outer.train(True)
    assert outer_calls == [True] and outer.layers[9].training

    # Late class-level monkey-patch to train() on a child class is respected immediately.
    class _Late(torch.nn.Module):
        pass

    late_calls: list[bool] = []
    late_mod = _Late().eval()
    outer.layers.append(late_mod)
    _Late.train = lambda self, mode=True: (late_calls.append(mode), torch.nn.Module.train(self, mode))[1]
    outer.train(True)
    assert late_calls == [True] and late_mod.training


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

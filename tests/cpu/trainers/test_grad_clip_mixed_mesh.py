#!/usr/bin/env python
"""HF's mixed-mesh gradient norm must never replace the toolkit's clip.
It would skip the global norm over EP/TP/FSDP groups, the deferred EP sweep and the TP-replicated sync."""

from types import SimpleNamespace

import pytest
import torch
import transformers.trainer
from transformers import Trainer

from halo.models.static_graph import StaticGradSlab
from halo.trainers.parallelism.grad_clipping import (
    GradientClippingMixin,
    clip_coefficient,
    local_grad_norm_sq,
    scale_shards_to_max_norm_,
)


class _Accelerator:
    distributed_type = "MULTI_GPU"

    def __init__(self):
        self.clip_calls = []

    def clip_grad_norm_(self, parameters, max_norm, norm_type=2):
        self.clip_calls.append(max_norm)
        return torch.tensor(2.0)


class _HFBase:
    _clip_grad_norm = Trainer._clip_grad_norm
    _get_grad_norm = Trainer._get_grad_norm
    _has_mixed_mesh_grads = Trainer._has_mixed_mesh_grads
    _mixed_mesh_grad_norm = Trainer._mixed_mesh_grad_norm


class _Composed(GradientClippingMixin, _HFBase):
    pass


def _trainer(cls):
    me = object.__new__(cls)
    me.accelerator = _Accelerator()
    me.model = torch.nn.Linear(2, 2)
    for param in me.model.parameters():
        param.grad = torch.ones_like(param)
    me._mixed_mesh_grads = None
    me.args = SimpleNamespace(max_grad_norm=1.0)
    return me


@pytest.fixture
def mixed_grads(monkeypatch):
    monkeypatch.setattr(transformers.trainer, "has_mixed_dtensor", lambda tensors: True)


def test_the_clip_goes_through_the_patched_accelerator_clip(mixed_grads):
    me = _trainer(_Composed)

    me._clip_grad_norm(me.model)

    assert me.accelerator.clip_calls == [1.0], "HF's per-mesh norm ran instead of the toolkit clip"


def test_the_unclipped_norm_goes_through_the_patched_accelerator_clip(mixed_grads):
    me = _trainer(_Composed)

    me._get_grad_norm(me.model, grad_norm=None)

    assert me.accelerator.clip_calls == [float("inf")], "HF's per-mesh norm ran instead of the toolkit clip"


def test_premise_hf_alone_takes_its_own_branch_on_mixed_grads(mixed_grads):
    me = _trainer(_HFBase)

    me._clip_grad_norm(me.model)

    assert me.accelerator.clip_calls == []


def test_scale_shards_static_grad_slab_parity_and_subset_isolation():
    torch.manual_seed(7)
    p1 = torch.nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16))
    p2 = torch.nn.Parameter(torch.randn(12, 8, dtype=torch.bfloat16))
    p3 = torch.nn.Parameter(torch.randn(4, 8, dtype=torch.bfloat16))
    slab = StaticGradSlab([p1, p2, p3])
    slab.attach_and_zero()
    g1_init = torch.randn_like(p1) * 3.0
    g2_init = torch.randn_like(p2) * 3.0
    g3_init = torch.randn_like(p3) * 3.0
    p1.grad.copy_(g1_init)
    p2.grad.copy_(g2_init)
    p3.grad.copy_(g3_init)

    # Complete slab fast path must match _foreach_mul_ bit-for-bit
    shards_full = [p1.grad, p2.grad, p3.grad]
    ref_full = [g1_init.clone(), g2_init.clone(), g3_init.clone()]
    total_norm = local_grad_norm_sq(shards_full, device=torch.device("cpu")).sqrt()
    scale_shards_to_max_norm_(shards_full, 1.0, total_norm)
    torch._foreach_mul_(ref_full, clip_coefficient(1.0, total_norm))
    for got, ref in zip(shards_full, ref_full, strict=True):
        assert torch.equal(got, ref)

    # Strict subset must fall back cleanly without modifying excluded slab views
    p1.grad.copy_(g1_init)
    p2.grad.copy_(g2_init)
    p3.grad.copy_(g3_init)
    shards_sub = [p1.grad, p2.grad]
    ref_sub = [g1_init.clone(), g2_init.clone()]
    sub_norm = local_grad_norm_sq(shards_sub, device=torch.device("cpu")).sqrt()
    scale_shards_to_max_norm_(shards_sub, 1.0, sub_norm)
    torch._foreach_mul_(ref_sub, clip_coefficient(1.0, sub_norm))
    assert torch.equal(p1.grad, ref_sub[0])
    assert torch.equal(p2.grad, ref_sub[1])
    assert torch.equal(p3.grad, g3_init), "Strict-subset clip must not mutate excluded slab views"
    assert slab.slab.numel() > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

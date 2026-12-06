"""CPU unit tests for cross-family frozen-base FP8 LoRA utilities (``halo/kernels/lowp/frozen_fp8.py``)."""

from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from halo.kernels.lowp.frozen_fp8 import (
    FrozenFP8Weight,
    apply_frozen_fp8_to_peft_model,
    frozen_fp8_backend,
    frozen_fp8_min_m,
    frozen_fp8_mm_nn,
    frozen_fp8_mm_nt,
    frozen_fp8_mode,
    frozen_weight_version_key,
    pack_frozen_weight_fp8,
)


class _TinyDenseMLP(nn.Module):
    """Non-Muse dense transformer-style MLP verifying cross-family PEFT generality."""

    def __init__(self, hidden: int = 32, inter: int = 64) -> None:
        super().__init__()
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.up_proj(x)))


def test_frozen_fp8_mode_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_MUSE_GLIMMER_FROZEN_FP8", raising=False)
    assert frozen_fp8_mode() == "off"
    for val, expected in (("0", "off"), ("off", "off"), ("bwd", "bwd"), ("ALL", "all")):
        monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", val)
        assert frozen_fp8_mode() == expected
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "invalid_mode")
    with pytest.raises(ValueError, match="HALO_MUSE_GLIMMER_FROZEN_FP8"):
        frozen_fp8_mode()


def test_frozen_fp8_min_m_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_MUSE_GLIMMER_FROZEN_FP8_MIN_M", raising=False)
    assert frozen_fp8_min_m() == 2048
    assert frozen_fp8_min_m(default=1024) == 1024
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8_MIN_M", "0")
    assert frozen_fp8_min_m(default=1024) == 1024
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8_MIN_M", "512")
    assert frozen_fp8_min_m(default=1024) == 512
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8_MIN_M", "64")
    with pytest.raises(ValueError, match="HALO_MUSE_GLIMMER_FROZEN_FP8_MIN_M"):
        frozen_fp8_min_m()


def test_cpu_fallback_and_dual_side_version_key() -> None:
    assert frozen_fp8_backend(torch.device("cpu")) is None
    src_a = nn.Parameter(torch.randn(16, 32, dtype=torch.bfloat16), requires_grad=False)
    src_b = nn.Parameter(torch.randn(16, 32, dtype=torch.bfloat16), requires_grad=False)
    packed = torch.cat((src_a.data, src_b.data), dim=0)
    assert pack_frozen_weight_fp8(packed, sources=(src_a, src_b)) is None

    k0 = frozen_weight_version_key(packed, (src_a, src_b))
    # Mutating a source parameter (e.g. checkpoint reload) must invalidate the key.
    with torch.no_grad():
        src_a.add_(1.0)
    k1 = frozen_weight_version_key(packed, (src_a, src_b))
    assert k1 != k0
    # Mutating the packed tensor directly must also invalidate the key.
    packed.add_(1.0)
    k2 = frozen_weight_version_key(packed, (src_a, src_b))
    assert k2 != k1

    x = torch.randn(8, 32, dtype=torch.bfloat16)
    dy = torch.randn(8, 32, dtype=torch.bfloat16)
    assert torch.equal(frozen_fp8_mm_nt(x, None, packed), torch.mm(x, packed.t()))
    assert torch.equal(frozen_fp8_mm_nn(dy, None, packed), torch.mm(dy, packed))
    out = torch.empty((8, 32), dtype=torch.bfloat16)
    frozen_fp8_mm_nt(x, None, packed, out=out)
    assert torch.equal(out, torch.mm(x, packed.t()))


def test_apply_frozen_fp8_to_non_muse_peft_model_parity_and_merge() -> None:
    torch.manual_seed(0)
    base = _TinyDenseMLP(hidden=32, inter=64)
    lora_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none", target_modules=["up_proj", "down_proj"])
    ref_model = get_peft_model(base, lora_cfg)
    for p in ref_model.parameters():
        if p.requires_grad:
            with torch.no_grad():
                p.normal_(0.0, 0.05)

    cand_base = _TinyDenseMLP(hidden=32, inter=64)
    cand_model = get_peft_model(cand_base, lora_cfg)
    cand_model.load_state_dict(ref_model.state_dict())

    patched = apply_frozen_fp8_to_peft_model(cand_model, mode="all")
    assert patched == 2
    assert apply_frozen_fp8_to_peft_model(cand_model, mode="off") == 0

    x = torch.randn(4, 8, 32)
    x_ref = x.clone().requires_grad_(True)
    x_cand = x.clone().requires_grad_(True)
    y_ref = ref_model(x_ref)
    y_cand = cand_model(x_cand)
    assert torch.allclose(y_ref, y_cand, atol=1e-6, rtol=1e-6)
    y_ref.sum().backward()
    y_cand.sum().backward()
    assert torch.allclose(x_ref.grad, x_cand.grad, atol=1e-6, rtol=1e-6)
    for (n1, p1), (n2, p2) in zip(ref_model.named_parameters(), cand_model.named_parameters(), strict=True):
        assert n1 == n2
        if p1.requires_grad:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-6)

    # Checkpoint reload and PEFT merge/unmerge must remain lossless.
    sd = cand_model.state_dict()
    assert any("up_proj.base_layer.weight" in k for k in sd)
    cand_model.merge_adapter()
    with torch.no_grad():
        y_merged = cand_model(x)
    assert torch.allclose(y_merged, y_ref.detach(), atol=1e-5, rtol=1e-5)
    cand_model.unmerge_adapter()


def test_scaled_mm_non_multiple_of_16_rows_falls_back_to_exact_mm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule 3(b): non-multiple-of-16 hidden shapes must fall back cleanly without invoking Hopper ``_scaled_mm``."""
    called_scaled = False

    def _forbid_scaled(*_args, **_kwargs):
        nonlocal called_scaled
        called_scaled = True
        raise AssertionError("_scaled_mm must not run when m % 16 != 0")

    monkeypatch.setattr(torch, "_scaled_mm", _forbid_scaled)
    x = torch.randn(20, 64, dtype=torch.bfloat16)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    dy = torch.randn(20, 32, dtype=torch.bfloat16)
    fake_pack = FrozenFP8Weight(
        backend="scaled_mm",
        data_nt=torch.empty((32, 64), dtype=torch.int8),
        sf_nt=torch.ones((1, 32), dtype=torch.float32),
        data_nn=torch.empty((64, 32), dtype=torch.int8),
        sf_nn=torch.ones((1, 64), dtype=torch.float32),
        n=32,
        k=64,
        version_key=(),
    )
    y = frozen_fp8_mm_nt(x, fake_pack, w, min_m=16)
    dx = frozen_fp8_mm_nn(dy, fake_pack, w, min_m=16)
    assert not called_scaled
    assert torch.equal(y, torch.mm(x, w.t()))
    assert torch.equal(dx, torch.mm(dy, w))


def test_non_multiple_of_16_fallback_for_hidden_shapes() -> None:
    """Non-multiple-of-16 hidden test shapes must fall back cleanly to exact BF16 matmul without alignment crashes."""
    torch.manual_seed(3)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    for m in (7, 17, 25, 31):
        x = torch.randn(m, 64, dtype=torch.bfloat16)
        dy = torch.randn(m, 32, dtype=torch.bfloat16)
        assert torch.equal(frozen_fp8_mm_nt(x, None, w, min_m=1), torch.mm(x, w.t()))
        assert torch.equal(frozen_fp8_mm_nn(dy, None, w, min_m=1), torch.mm(dy, w))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

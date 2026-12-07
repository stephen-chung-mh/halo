"""CPU unit tests for cross-family frozen-base FP8 LoRA utilities (``halo/kernels/lowp/frozen_fp8.py``)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from halo.kernels.lora_epilogues import b32_int4_packed_row_bytes, fused_add_dropout_mm_
from halo.kernels.lowp.frozen_fp8 import (
    FrozenFP8Weight,
    apply_frozen_fp8_to_peft_model,
    frozen_fp8_backend,
    frozen_fp8_backend_pref,
    frozen_fp8_min_m,
    frozen_fp8_mm_nn,
    frozen_fp8_mm_nt,
    frozen_fp8_mode,
    frozen_fp8_mxfp8_w_aug_enabled,
    frozen_fp8_reconstruct_bwd_mode,
    frozen_fp8_w_bwd_aug_enabled,
    frozen_weight_version_key,
    fused_swiglu_fwd_nvfp4_drop,
    pack_frozen_weight_fp8,
    pack_hopper_fp8_bwd_lora_b_slice_ref,
    release_frozen_fp8_scratch,
)
from halo.kernels.muse_glimmer import fused_attn_sigmoid_gate_bwd, fused_o_dx_sigmoid_gate_dao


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


def test_frozen_fp8_backend_pref_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_MUSE_GLIMMER_FROZEN_FP8_BACKEND", raising=False)
    assert frozen_fp8_backend_pref() == "auto"
    for val, expected in (
        ("auto", "auto"),
        ("DEEPGEMM", "deepgemm"),
        ("mxfp8", "mxfp8"),
        ("scaled_mm", "scaled_mm"),
    ):
        monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8_BACKEND", val)
        assert frozen_fp8_backend_pref() == expected
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8_BACKEND", "bogus_backend")
    with pytest.raises(ValueError, match="HALO_MUSE_GLIMMER_FROZEN_FP8_BACKEND"):
        frozen_fp8_backend_pref()


def test_fused_o_dx_sigmoid_gate_dao_cpu_fallback_parity() -> None:
    """Verify fused o_proj LoRA-A dX + sigmoid-gate bwd + dA_o CPU fallback across drop/accum/rows==0."""
    torch.manual_seed(7)
    rows, q_dim, rank = 19, 64, 8
    d_gated = torch.randn((rows, q_dim), dtype=torch.bfloat16)
    d_h_o = torch.randn((rows, rank), dtype=torch.bfloat16)
    a_o = torch.randn((rank, q_dim), dtype=torch.bfloat16)
    attn_out = torch.randn((rows, q_dim), dtype=torch.bfloat16)
    gate_pre = torch.randn((rows, q_dim), dtype=torch.bfloat16)
    for drop_p, accum in ((0.0, False), (0.05, True), (0.05, False)):
        dg_ref = d_gated.clone()
        fused_add_dropout_mm_(dg_ref, d_h_o, a_o, drop_p, 12345)
        d_gate_ref = torch.empty_like(d_gated)
        d_attn_ref = fused_attn_sigmoid_gate_bwd(
            dg_ref, attn_out, gate_pre, d_gate_ref, recompute_gated_inplace=True, drop_p=drop_p, drop_seed=12345
        )
        init_dao = torch.randn((rank, q_dim), dtype=torch.bfloat16)
        dao_ref = (init_dao + torch.mm(d_h_o.float().t(), dg_ref.float()).to(torch.bfloat16)) if accum else torch.mm(
            d_h_o.float().t(), dg_ref.float()
        ).to(torch.bfloat16)

        d_gate_got = torch.empty_like(d_gated)
        dao_got = init_dao.clone()
        d_attn_got = fused_o_dx_sigmoid_gate_dao(
            d_gated,
            d_h_o,
            a_o,
            attn_out,
            gate_pre,
            d_gate_got,
            dao_got,
            accum_dao=accum,
            drop_p=drop_p,
            drop_seed=12345,
        )
        assert torch.equal(d_attn_got, d_attn_ref)
        assert torch.equal(d_gate_got, d_gate_ref)
        assert torch.equal(dao_got, dao_ref)

    # rows == 0 edge case must zero dao_out when accum_dao=False and preserve it when accum_dao=True.
    empty_q = torch.empty((0, q_dim), dtype=torch.bfloat16)
    empty_r = torch.empty((0, rank), dtype=torch.bfloat16)
    dao_keep = torch.ones((rank, q_dim), dtype=torch.bfloat16)
    d_attn_0 = fused_o_dx_sigmoid_gate_dao(
        empty_q, empty_r, a_o, empty_q, empty_q, torch.empty_like(empty_q), dao_keep, accum_dao=True
    )
    assert tuple(d_attn_0.shape) == (0, q_dim)
    assert torch.all(dao_keep == 1.0)
    fused_o_dx_sigmoid_gate_dao(
        empty_q, empty_r, a_o, empty_q, empty_q, torch.empty_like(empty_q), dao_keep, accum_dao=False
    )
    assert torch.all(dao_keep == 0.0)


def test_frozen_fp8_reconstruct_bwd_mode_and_has_bwd(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_MUSE_GLIMMER_FROZEN_FP8_RECONSTRUCT_BWD", raising=False)
    assert frozen_fp8_reconstruct_bwd_mode() == "auto"
    for val, expected in (("auto", "auto"), ("1", "on"), ("ON", "on"), ("0", "off"), ("off", "off")):
        monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8_RECONSTRUCT_BWD", val)
        assert frozen_fp8_reconstruct_bwd_mode() == expected
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8_RECONSTRUCT_BWD", "bogus")
    with pytest.raises(ValueError, match="HALO_MUSE_GLIMMER_FROZEN_FP8_RECONSTRUCT_BWD"):
        frozen_fp8_reconstruct_bwd_mode()

    monkeypatch.delenv("HALO_MUSE_GLIMMER_MXFP8_W_AUG", raising=False)
    assert frozen_fp8_mxfp8_w_aug_enabled() is True
    monkeypatch.setenv("HALO_MUSE_GLIMMER_MXFP8_W_AUG", "0")
    assert frozen_fp8_mxfp8_w_aug_enabled() is False
    monkeypatch.setenv("HALO_MUSE_GLIMMER_MXFP8_W_AUG", "1")
    assert frozen_fp8_mxfp8_w_aug_enabled() is True

    recon_pack = FrozenFP8Weight(
        backend="scaled_mm",
        data_nt=torch.empty((32, 64), dtype=torch.int8),
        sf_nt=torch.ones((1, 32), dtype=torch.float32),
        data_nn=None,
        sf_nn=torch.ones((1, 64), dtype=torch.float32),
        n=32,
        k=64,
        version_key=(),
        inv_sf_nn=torch.ones((64,), dtype=torch.float32),
    )
    assert recon_pack.has_bwd()
    no_bwd_pack = FrozenFP8Weight(
        backend="scaled_mm",
        data_nt=torch.empty((32, 64), dtype=torch.int8),
        sf_nt=torch.ones((1, 32), dtype=torch.float32),
        data_nn=None,
        sf_nn=torch.ones((1, 64), dtype=torch.float32),
        n=32,
        k=64,
        version_key=(),
        inv_sf_nn=None,
    )
    assert not no_bwd_pack.has_bwd()
    release_frozen_fp8_scratch()


def test_fused_swiglu_fwd_nvfp4_drop_b32_int4_contract() -> None:
    """Verify 4-in-1 SwiGLU NVFP4+B32-INT4 mutual-exclusion and zero-row packed layout contract."""
    inter = 256
    gu0 = torch.empty((0, 2 * inter), dtype=torch.bfloat16)
    dummy_plan = SimpleNamespace(k_sf_pad=16, headroom=4.0)
    with pytest.raises(ValueError, match="mutually exclusive"):
        fused_swiglu_fwd_nvfp4_drop(gu0, plan=dummy_plan, save_b128=True, save_b32_int4=True)  # type: ignore[arg-type]
    sw0, pk0 = fused_swiglu_fwd_nvfp4_drop(gu0, plan=dummy_plan, save_b32_int4=True)  # type: ignore[arg-type]
    assert tuple(sw0.shape) == (0, inter)
    assert pk0 is not None and pk0.dtype == torch.uint8
    assert tuple(pk0.shape) == (0, b32_int4_packed_row_bytes(inter))


def test_hopper_fp8_w_bwd_aug_ref_packing_and_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Hopper per-column-exact FP8 W_bwd_aug toggle, zero/extreme-scaling stability, and base bit-invariance."""
    monkeypatch.delenv("HALO_MUSE_GLIMMER_FP8_W_BWD_AUG", raising=False)
    assert frozen_fp8_w_bwd_aug_enabled() is False
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FP8_W_BWD_AUG", "1")
    assert frozen_fp8_w_bwd_aug_enabled() is True

    gen = torch.Generator().manual_seed(42)
    m, k_base, q_cols, k_cols = 32, 64, 48, 16
    n_total = q_cols + 2 * k_cols + q_cols  # Q + K + V + attn_gate layout
    r_q, r_k, r_v = 12, 8, 8  # non-16-aligned total = 28 -> tail = 32
    tail = 32
    base_q = (torch.randn((k_base, n_total), generator=gen) * 10.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    base_sf = torch.rand((1, k_base), generator=gen) + 0.1
    dst_q = torch.zeros((k_base + tail, n_total), dtype=torch.float8_e4m3fn)
    dst_sf = torch.ones((1, k_base + tail), dtype=torch.float32)
    dst_q[:k_base].copy_(base_q)
    dst_sf[:, :k_base].copy_(base_sf)

    # Mix extreme scalings (1e-4, 100.0) and an exact all-zero Step-1 LoRA-B matrix.
    b_q = torch.randn((q_cols, r_q), generator=gen, dtype=torch.bfloat16) * 0.05
    b_k = torch.zeros((k_cols, r_k), dtype=torch.bfloat16)
    b_v = torch.randn((k_cols, r_v), generator=gen, dtype=torch.bfloat16) * 0.02
    pack_hopper_fp8_bwd_lora_b_slice_ref(b_q, dst_q, dst_sf, row_off=k_base, sf_off=k_base, col_off=0, scaling=100.0)
    pack_hopper_fp8_bwd_lora_b_slice_ref(
        b_k, dst_q, dst_sf, row_off=k_base + r_q, sf_off=k_base + r_q, col_off=q_cols, scaling=2.0
    )
    pack_hopper_fp8_bwd_lora_b_slice_ref(
        b_v, dst_q, dst_sf, row_off=k_base + r_q + r_k, sf_off=k_base + r_q + r_k, col_off=q_cols + k_cols, scaling=1e-4
    )

    # Frozen base rows/scales and zero-padded trailing rows must remain bit-exact.
    assert torch.equal(dst_q[:k_base], base_q)
    assert torch.equal(dst_sf[:, :k_base], base_sf)
    assert torch.isfinite(dst_sf).all() and (dst_sf > 0).all()
    assert torch.equal(dst_sf[0, k_base + r_q : k_base + r_q + r_k], torch.ones(r_k))
    assert (dst_q[k_base + r_q + r_k + r_v :].float() == 0).all()

    dy = torch.randn((m, n_total), generator=gen, dtype=torch.bfloat16)
    w_aug = dst_q.float() * dst_sf.t()
    out = dy.float() @ w_aug.t()
    ref_base = dy.float() @ (base_q.float() * base_sf.t()).t()
    ref_q = dy[:, :q_cols].float() @ (b_q.float() * 100.0)
    ref_k = torch.zeros((m, r_k), dtype=torch.float32)
    ref_v = dy[:, q_cols + k_cols : q_cols + 2 * k_cols].float() @ (b_v.float() * 1e-4)

    assert torch.equal(out[:, :k_base], ref_base)
    assert (out[:, k_base : k_base + r_q] - ref_q).norm() / ref_q.norm() < 0.04
    assert torch.equal(out[:, k_base + r_q : k_base + r_q + r_k], ref_k)
    assert (out[:, k_base + r_q + r_k : k_base + r_q + r_k + r_v] - ref_v).norm() / ref_v.norm() < 0.04
    assert (out[:, k_base + r_q + r_k + r_v :] == 0).all()

    # Verify FrozenFP8Weight carries n_bwd_aug_tail + bwd_aug_q cleanly under reconstruct_bwd.
    recon_aug = FrozenFP8Weight(
        backend="scaled_mm",
        data_nt=torch.zeros((n_total, k_base), dtype=torch.float8_e4m3fn),
        sf_nt=torch.ones((1, n_total), dtype=torch.float32),
        data_nn=None,
        sf_nn=dst_sf,
        n=n_total,
        k=k_base,
        version_key=(),
        inv_sf_nn=torch.ones((k_base,), dtype=torch.float32),
        n_bwd_aug_tail=tail,
        bwd_aug_q=dst_q[k_base:].contiguous(),
    )
    assert recon_aug.has_bwd() and recon_aug.bwd_aug_q is not None and recon_aug.bwd_aug_q.shape == (tail, n_total)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

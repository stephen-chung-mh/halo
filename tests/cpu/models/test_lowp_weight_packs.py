"""Cross-family CPU unit tests for halo.models.lowp_weight_packs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.models.lora_cache import _bump_lora_optim_epoch
from halo.models.lowp_weight_packs import (
    PACK_ATTR,
    LayerLowpPack,
    attach_frozen_lowp_packs,
    existing_fp8_pack_mode,
    existing_mxfp8_pack_mode,
    existing_nvfp4_fwd_mode,
    existing_nvfp4_w_bwd_aug,
    mxfp8_aug_tail,
    mxfp8_w_aug_slot_tail,
    nvfp4_aug_tail,
    nvfp4_bwd_aug_slot_tail,
    nvfp4_w_aug_slot_tail,
    sync_w_aug_packs,
    w_aug_fast_cache,
    w_aug_plan_cache,
    w_aug_sync_stamp,
)


class _FakeCudaTensor:
    """Minimal stand-in to test CUDA shape/alignment guards on CPU hosts."""

    def __init__(self, shape: tuple[int, ...], *, dtype=torch.bfloat16, contiguous: bool = True, dev: str = "cuda:0"):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = dev
        self.is_cuda = dev.startswith("cuda")
        self._contiguous = contiguous

    def is_contiguous(self) -> bool:
        return self._contiguous


def test_w_aug_slot_tail_alignment_and_bounds():
    w_ok = _FakeCudaTensor((256, 256))
    b64 = _FakeCudaTensor((256, 64))
    b128 = _FakeCudaTensor((256, 128))
    b_noncontig = _FakeCudaTensor((256, 64), contiguous=False)

    assert mxfp8_w_aug_slot_tail(w_ok, (b64,), backend="mxfp8", enabled=True) == 128
    assert mxfp8_w_aug_slot_tail(w_ok, (b64, b64, b64), backend="mxfp8", enabled=True) == 256
    assert mxfp8_w_aug_slot_tail(w_ok, (b128, b128, b64), backend="mxfp8", enabled=True) == 0  # > 256 cap
    assert mxfp8_w_aug_slot_tail(w_ok, (b64,), backend="deepgemm", enabled=True) == 0
    assert mxfp8_w_aug_slot_tail(w_ok, (b_noncontig,), backend="mxfp8", enabled=True) == 0

    assert nvfp4_w_aug_slot_tail(w_ok, (b64,), enabled=True) == 64
    assert nvfp4_w_aug_slot_tail(w_ok, (b64, b64), enabled=True) == 128
    assert nvfp4_w_aug_slot_tail(w_ok, (b64,), enabled=False) == 0

    assert nvfp4_bwd_aug_slot_tail(w_ok, (b64,), enabled=True, scalings=(2.0,)) == 128
    assert nvfp4_bwd_aug_slot_tail(w_ok, (b64,), enabled=True, scalings=(0.25,)) == 128
    assert nvfp4_bwd_aug_slot_tail(w_ok, (b64,), enabled=True, scalings=(4.0,)) == 128
    assert nvfp4_bwd_aug_slot_tail(w_ok, (b64,), enabled=True, scalings=(0.125,)) == 0
    assert nvfp4_bwd_aug_slot_tail(w_ok, (b64,), enabled=True, scalings=(8.0,)) == 0


def test_pack_metadata_and_sticky_inspectors():
    p1 = LayerLowpPack(
        mode="all",
        backend="mxfp8",
        sub_backends=("mxfp8", "mxfp8", "mxfp8", "mxfp8"),
        nvfp4_fwd_mode="mlp_prefix",
        nvfp4_w_bwd_aug=True,
    )
    p2 = LayerLowpPack(mode="all", backend="deepgemm", sub_backends=("deepgemm", "deepgemm", "deepgemm", "deepgemm"))
    assert p2.pack_gen > p1.pack_gen
    assert p1.graph_token is not p2.graph_token

    layer = nn.Linear(16, 16, bias=False)
    assert existing_fp8_pack_mode([layer]) is None
    assert existing_mxfp8_pack_mode([layer]) is None
    assert existing_nvfp4_fwd_mode([layer]) is None
    assert existing_nvfp4_w_bwd_aug([layer]) is False

    setattr(layer, PACK_ATTR, (("key",), p1))
    assert existing_fp8_pack_mode([layer]) == "all"
    assert existing_mxfp8_pack_mode([layer]) == "all"
    assert existing_nvfp4_fwd_mode([layer]) == "mlp_prefix"
    assert existing_nvfp4_w_bwd_aug([layer]) is True

    setattr(layer, PACK_ATTR, (("key",), p2))
    assert existing_fp8_pack_mode([layer]) == "all"
    assert existing_mxfp8_pack_mode([layer]) is None
    assert existing_nvfp4_fwd_mode([layer]) is None
    assert existing_nvfp4_w_bwd_aug([layer]) is False


def test_aug_tail_accessors():
    wf = SimpleNamespace(backend="mxfp8", data_nt=torch.empty((4, 4), dtype=torch.uint8), k_aug_tail=128)
    nf = SimpleNamespace(k_aug_tail=64)
    pack = LayerLowpPack(mode="all", min_m=1024, gu=wf, nvfp4_fwd_gu=nf, mxfp8_w_aug=True, nvfp4_w_aug=True)
    assert mxfp8_aug_tail(pack, "gu", 1024) == 128
    assert mxfp8_aug_tail(pack, "gu", 512) == 0
    assert nvfp4_aug_tail(pack, "gu", 1024) == 64
    assert nvfp4_aug_tail(pack, "down", 1024) == 0


def test_sync_w_aug_packs_invalidates_on_lora_optim_epoch():
    """Advancing logical lora_optim_epoch() triggers border refresh even when Tensor._version is unchanged."""
    w_aug_plan_cache.clear()
    w_aug_sync_stamp.clear()
    w_aug_fast_cache.clear()

    calls: list[int] = []

    def _fake_mxfp8(sp, qp, sfp, ro, co, rl, sc, *, sub_rows, k_base, r_pad):
        calls.append(len(sc))

    def _mk_slot(rows: int, r: int = 8, scaling: float = 2.0):
        t = torch.zeros((rows, r), dtype=torch.bfloat16)
        return SimpleNamespace(b=t, scaling=scaling), t

    lg, bg = _mk_slot(32)
    lu, bu = _mk_slot(32)
    ld, bd = _mk_slot(16)
    lo, bo = _mk_slot(16)
    lq, bq = _mk_slot(16)
    lk, bk = _mk_slot(16)
    lv, bv = _mk_slot(16)
    lc = SimpleNamespace(b_g=bg, b_u=bu, b_d=bd, b_o=bo, b_q=bq, b_k=bk, b_v=bv)
    wf = SimpleNamespace(
        n=64,
        k=16,
        k_aug_tail=128,
        data_nt=torch.empty((8, 8), dtype=torch.uint8),
        sf_nt=torch.empty((8, 8), dtype=torch.uint8),
    )
    pack = LayerLowpPack(mode="all", gu=wf, mxfp8_w_aug=True)
    binding = SimpleNamespace(
        fp8=pack,
        lora_cache=lc,
        n_q_heads=2,
        n_kv_heads=2,
        head_dim=8,
        inter_dim=32,
        lora_g=lg,
        lora_u=lu,
        lora_d=ld,
        lora_o=lo,
        lora_q=lq,
        lora_k=lk,
        lora_v=lv,
    )

    sync_w_aug_packs([binding], batched_pack_mxfp8_fn=_fake_mxfp8)
    assert len(calls) == 1

    # Unchanged state hits fast cache (0 extra launches)
    sync_w_aug_packs([binding], batched_pack_mxfp8_fn=_fake_mxfp8)
    assert len(calls) == 1

    # Simulated fused AdamW step: Tensor._version stays 0, logical epoch increments -> MUST refresh!
    _bump_lora_optim_epoch()
    sync_w_aug_packs([binding], batched_pack_mxfp8_fn=_fake_mxfp8)
    assert len(calls) == 2

    # Swapping callback function must bypass fast cache instead of invoking stale callback
    alt_calls: list[int] = []
    _bump_lora_optim_epoch()
    sync_w_aug_packs([binding], batched_pack_mxfp8_fn=lambda *args, **kwargs: alt_calls.append(1))
    assert len(calls) == 2 and len(alt_calls) == 1

    # Replacing pack_gen must evict prior binding/pack strong references immediately (preventing 33 GiB repack leaks)
    import gc  # noqa: PLC0415
    import weakref  # noqa: PLC0415

    old_ref = weakref.ref(pack)
    pack2 = LayerLowpPack(mode="all", gu=wf, mxfp8_w_aug=True, pack_gen=pack.pack_gen + 1)
    binding2 = SimpleNamespace(**{**binding.__dict__, "fp8": pack2})
    del pack, binding
    sync_w_aug_packs([binding2], batched_pack_mxfp8_fn=_fake_mxfp8)
    gc.collect()
    assert old_ref() is None


def test_attach_frozen_lowp_packs_cross_family_off_mode_restores_shadows():
    """Generic non-Muse decoder layers pass through attach_frozen_lowp_packs cleanly when mode='off'."""
    layers = [nn.Linear(16, 16, bias=False), nn.Linear(16, 16, bias=False)]
    bindings = [SimpleNamespace(id=i) for i in range(2)]
    restored = []

    out = attach_frozen_lowp_packs(
        layers,
        bindings,
        mode="off",
        tokens=1024,
        device=torch.device("cpu"),
        tile_rows=8192,
        base_sources_fn=lambda lyr: ((), (), (), ()),
        restore_all_fn=lambda ls: (restored.append(len(ls)), False)[1],
        restore_layer_fn=lambda lyr: False,
        offload_layer_fn=lambda lyr, b: False,
        rebuild_binding_fn=lambda b, p: SimpleNamespace(id=b.id, fp8=p),
        norm_add_one=False,
    )
    assert out is bindings
    assert restored == [2]


def test_sm90_short_oproj_bf16_role_contract_and_sticky_guard(monkeypatch):
    """SM90 o_proj-only BF16 forward stays sticky across Step 1->2 and yields to wider full-FP8 packs."""
    from halo.kernels.lowp import frozen_fp8, nvfp4_adjoint  # noqa: PLC0415
    from halo.kernels.lowp.precision_plan import PrecisionGraphKey, resolve_precision_plan  # noqa: PLC0415

    dev = SimpleNamespace(type="cuda", index=0)
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "auto")
    monkeypatch.setenv("HALO_SM90_OPROJ_BF16_MAX_TOKENS", "2048")
    monkeypatch.setattr(frozen_fp8, "_sm_cap_cache", {})
    monkeypatch.setattr(nvfp4_adjoint, "_device_support_cache", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (9, 0))
    monkeypatch.setattr(torch, "_scaled_mm", object(), raising=False)

    # Step 1 @ 1024: fp8_mode='all', bf16_fwd_roles={'o'}, ce_mode='off'
    p1k = resolve_precision_plan(dev, tokens=1024, auto_min_m=1024, ce_pref="auto")
    assert p1k.fp8_mode == "all"
    assert p1k.bf16_fwd_roles == frozenset({"o"})
    assert p1k.ce_mode == "off"

    # Step 2 @ 1024 (existing_fp8_pack_mode='all' with existing_bf16_fwd_roles={'o'}) stays identical!
    p1k_s2 = resolve_precision_plan(
        dev,
        tokens=1024,
        auto_min_m=1024,
        ce_pref="auto",
        existing_fp8_pack_mode="all",
        existing_bf16_fwd_roles=frozenset({"o"}),
    )
    assert p1k_s2.fp8_mode == "all"
    assert p1k_s2.bf16_fwd_roles == frozenset({"o"})
    assert p1k_s2.ce_mode == "off"

    # 2048 gets bf16_fwd_roles={'o'} with ce_mode='fp8'
    p2k = resolve_precision_plan(dev, tokens=2048, auto_min_m=1024, ce_pref="auto")
    assert p2k.fp8_mode == "all"
    assert p2k.bf16_fwd_roles == frozenset({"o"})
    assert p2k.ce_mode == "fp8"

    # Sticky R19: wider 4k full-FP8 pack (existing_bf16_fwd_roles=empty) does not thrash back on 1k tail.
    p1k_after_4k = resolve_precision_plan(
        dev, tokens=1024, auto_min_m=1024, ce_pref="auto", existing_fp8_pack_mode="all"
    )
    assert p1k_after_4k.bf16_fwd_roles == frozenset()
    assert p1k_after_4k.ce_mode == "fp8"

    # PrecisionGraphKey detects bf16_fwd_roles change before repacking
    k_o = PrecisionGraphKey(fp8_mode="all", fp8_backend="scaled_mm", bf16_fwd_roles=("o",))
    assert k_o.needs_pre_pack_clear(
        fp8_mode="all",
        fp8_backend="scaled_mm",
        nvfp4_bwd_mode="off",
        nvfp4_fwd_mode="off",
        mxfp8_w_aug_requested=False,
        bf16_fwd_roles=(),
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

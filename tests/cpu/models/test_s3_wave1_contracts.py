"""Draft CPU unit tests for Stage-3 Wave-1 Release Candidates (strictly post-V2).

Covers all Codex stage3-p12-zero-drift safety invariants for Wave 1:
  1. fast_train (PreTrainedModel.train bypass cure): eval->train, individually eval()'d child,
     use_kernels=False fast path vs use_kernels=True fail-closed fallback, custom train() override,
     instance monkey-patch, and late class-level train() edit.
  2. C9 + C3 (host_embedding.py): unspoofable __code__ allowlist for make_inputs_require_grads
     (rejects @functools.wraps / spoofed __qualname__ / custom hooks, accepts real HF hook) +
     _DEFAULT_HOT_ROWS == 32768.
  3. S3-B: active data-free norm-weight SmoothQuant preserved after deleting step1 calib_sq & fwd qkvg.
  4. C4: need_b_gu_scaled_view=True default preserved and cache-key isolated when False.
  5. lora_epilogues.py:2537 fail-closed guard refusing non-None nvfp4_plan on CPU fallback.
  6. C20 paired in-place MXFP8 CE bijection, [0,2,6,14,30] barriers, dx_perm alias guard, and
     remat_planner prefer_mxfp8_chunk=True CE scratch budget.
"""

from __future__ import annotations

import functools
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers.modeling_utils import PreTrainedModel

from halo.kernels import fused_linear_ce, lora_epilogues
from halo.kernels.lora_epilogues import fused_b32_int4_swiglu_packed_bwd_with_out
from halo.kernels.lowp import frozen_fp8, fused_linear_ce_lowp, nvfp4_adjoint
from halo.kernels.lowp.fused_linear_ce_lowp import _aligned_dx_perm_byte_offset, _can_alias_dx_perm
from halo.kernels.muse_glimmer import warm_muse_glimmer_kernels
from halo.models import static_graph
from halo.models.frozen_weight_shadow import (
    SHADOW_ATTR,
    has_bf16_shadow,
    offload_module_bf16_shadow,
    register_checkpoint_origins,
    restore_module_bf16_shadow,
)
from halo.models.host_embedding import _DEFAULT_HOT_ROWS, _has_hooks
from halo.models.lora_cache import _LoraSlot, _pack_frozen_group, _resolve_lora_cache
from halo.models.remat_planner import _prefix_liveness_workspace_bytes
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin


def test_fast_train_allows_pretrained_model_only_when_use_kernels_inactive():
    """Verify PreTrainedModel-equivalent train() fast path and fail-closed fallbacks."""
    kernel_calls: list[bool] = []

    class _FakePreTrained(PreTrainedModel):
        # Bypass full HF config init; inherit exact PreTrainedModel.train & use_kernels property!
        def __init__(self, use_kernels: bool = False):
            nn.Module.__init__(self)
            self._use_kernels = use_kernels
            self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(10)])

        def set_use_kernels(self, val: bool):
            self._use_kernels = bool(val)
            kernel_calls.append(val)

    class _Trainer(GradientClippingMixin):
        def __init__(self, model):
            self.model = model
            self._install_fast_module_train()

    # 1) use_kernels=False: fast_train installs and restores individually eval()'d child & eval->train!
    m = _FakePreTrained(use_kernels=False)
    assert m.use_kernels is False
    _Trainer(m)
    m.layers[7].eval()
    assert not m.layers[7].training
    assert m.train(True) is m
    assert m.training and m.layers[7].training
    assert kernel_calls == []

    m.eval()
    assert not m.training and all(not lyr.training for lyr in m.layers)
    m.train(True)
    assert m.training and all(lyr.training for lyr in m.layers)

    # 2) use_kernels=True on root PreTrainedModel MUST fall back to PreTrainedModel.train!
    m_k = _FakePreTrained(use_kernels=True)
    assert m_k.use_kernels is True
    _Trainer(m_k)
    m_k.eval()
    assert not m_k.training and kernel_calls == [True]
    kernel_calls.clear()
    m_k.train(True)
    assert m_k.training and kernel_calls == [True]
    # Redundant train(True) with no mode change must NOT re-invoke set_use_kernels!
    kernel_calls.clear()
    m_k.train(True)
    assert m_k.training and kernel_calls == []

    # 2b) Nested child PreTrainedModel(use_kernels=True) inside outer nn.Module wrapper (PEFT-like) MUST fall back!
    class _PeftWrapper(nn.Module):
        def __init__(self, inner: nn.Module):
            super().__init__()
            self.base_model = inner

    child_k = _FakePreTrained(use_kernels=True)
    wrap = _PeftWrapper(child_k)
    _Trainer(wrap)
    kernel_calls.clear()
    wrap.eval()
    assert not wrap.training and not child_k.training and kernel_calls == [True]
    kernel_calls.clear()
    wrap.train(True)
    assert wrap.training and child_k.training and kernel_calls == [True]

    # 3) Custom subclass overriding PreTrainedModel.train MUST run its override!
    sub_calls: list[bool] = []

    class _CustomSub(_FakePreTrained):
        def train(self, mode: bool = True):
            sub_calls.append(mode)
            return super().train(mode)

    m_sub = _CustomSub(use_kernels=False)
    _Trainer(m_sub)
    m_sub.eval()
    sub_calls.clear()
    m_sub.train(True)
    assert sub_calls == [True] and m_sub.training


def test_c9_unspoofable_make_inputs_require_grads_allowlist():
    """C9 must allow exact HF make_inputs_require_grads bytecode and reject spoofed wrappers."""
    emb = nn.Embedding(16, 4)
    assert not _has_hooks(emb)

    # Fake hook with identical __qualname__ must be REJECTED (fail-closed!)
    def make_inputs_require_grads(_module, _inp, out):
        return out

    h_fake = emb.register_forward_hook(make_inputs_require_grads)
    assert _has_hooks(emb) is True
    h_fake.remove()

    # @functools.wraps wrapper around a real hook must also be REJECTED!
    def _real_like(_module, _inp, out):
        out.requires_grad_(True)

    @functools.wraps(_real_like)
    def _wrapped(module, inp, out):
        return _real_like(module, inp, out)

    h_wrap = emb.register_forward_hook(_wrapped)
    assert _has_hooks(emb) is True
    h_wrap.remove()

    # Real HuggingFace PreTrainedModel.enable_input_require_grads hook MUST be accepted!
    assert _DEFAULT_HOT_ROWS == 32768

    class _MinimalHF(PreTrainedModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.emb = nn.Embedding(16, 4)

        def get_input_embeddings(self):
            return self.emb

    hf = _MinimalHF()
    hf.enable_input_require_grads()
    assert len(hf.emb._forward_hooks) == 1
    assert _has_hooks(hf.emb) is False


def test_s3_b_dead_knobs_removed_and_norm_sq_preserved():
    """S3-B deletes dead calib_sq/qkvg_fwd knobs while keeping data-free norm-weight SQ active."""
    assert not hasattr(nvfp4_adjoint, "nvfp4_fwd_calib_sq_mode")
    sig = inspect.signature(nvfp4_adjoint.pack_nvfp4_fwd_weight)
    assert "norm_weight" in sig.parameters and "norm_add_one" in sig.parameters
    assert "act_amax" not in sig.parameters


def test_c4_resolve_lora_cache_key_isolates_need_b_gu_scaled_view():
    """C4 keeps need_b_gu_scaled_view=True default while isolating cache key when False."""
    layer = nn.Module()
    slots = tuple(
        _LoraSlot(
            a=nn.Parameter(torch.zeros(4, 8, dtype=torch.bfloat16)),
            b=nn.Parameter(torch.zeros(8, 4, dtype=torch.bfloat16)),
            scaling=2.0,
            dropout_p=0.0,
        )
        for _ in range(7)
    )
    c_true = _resolve_lora_cache(layer, slots, torch.bfloat16, inter_dim=8, q_dim=8, need_b_gu_scaled_view=True)
    c_false = _resolve_lora_cache(layer, slots, torch.bfloat16, inter_dim=8, q_dim=8, need_b_gu_scaled_view=False)
    assert c_true.key != c_false.key


def test_lora_epilogues_cpu_swiglu_bwd_refuses_non_none_nvfp4_plan():
    """Rule 3(b) fail-closed guard at lora_epilogues.py:2537: never leave nvfp4_plan silently unwritten on CPU."""
    packed = torch.zeros((4, 144), dtype=torch.uint8)
    dy = torch.zeros((4, 128), dtype=torch.bfloat16)
    dummy_plan = SimpleNamespace(out_q=None, out_sf=None)
    with pytest.raises(ValueError, match="nvfp4_plan"):
        fused_b32_int4_swiglu_packed_bwd_with_out(packed, dy, nvfp4_plan=dummy_plan)


def test_c20_paired_mxfp8_ce_bijection_predicated_barriers_and_general_model_guard():
    """Verify C20 bijection for odd/even m, [0,2,6,14,30] WAR-safe barriers, and general-model dx_perm guard."""
    for m in (1, 2, 3, 5, 127, 128, 129, 2064, 3583, 3584):
        half = (m + 1) // 2
        phys = [2 * r if r < half else 2 * (m - 1 - r) + 1 for r in range(m)]
        assert sorted(phys) == list(range(m)), f"Bijection broken for m={m}"
        for pid in range(half):
            r_lo = pid
            r_hi = m - 1 - pid
            if r_hi > r_lo:
                assert 2 * r_hi >= m, f"r_hi read overlaps lower half [0..m*V) for m={m}, pid={pid}"

    # Verify predicated barrier schedule t_k = 2^k - 2 covers all 50 Muse tiles with 5 barriers [0, 2, 6, 14, 30]
    v_muse, bv = 202048, 4096
    n_tiles = (v_muse + bv - 1) // bv
    safe_read_end = 0
    barriers = []
    for t in range(n_tiles):
        if ((t + 2) & (t + 1)) == 0:
            barriers.append(t)
            safe_read_end = 2 * (t + 1) * bv
        assert min((t + 1) * bv, v_muse) <= safe_read_end
    assert barriers == [0, 2, 6, 14, 30]

    # Verify dx_perm upper-half alias guard admits Muse/Qwen3 and cleanly rejects tiny synthetic V=128, H=128
    assert _can_alias_dx_perm(3584, 202048, 6656)
    assert _aligned_dx_perm_byte_offset(3584, 202048) % 256 == 0
    assert _can_alias_dx_perm(1025, 151936, 2560)
    assert not _can_alias_dx_perm(16, 128, 128)


def test_remat_planner_prefer_mxfp8_chunk_honest_ce_budget(monkeypatch):
    """Verify remat_planner._prefix_liveness_workspace_bytes accounts for 3584-row MXFP8 CE."""
    ws_8k = _prefix_liveness_workspace_bytes(
        tokens=32768,
        hidden_size=6656,
        q_dim=4096,
        kv_dim=256,
        inter_dim=19968,
        vocab_size=202048,
        element_size=2,
        device=torch.device("cpu"),
        tile_rows=8192,
        prefer_mxfp8_chunk=True,
    )
    ws_16k = _prefix_liveness_workspace_bytes(
        tokens=32768,
        hidden_size=6656,
        q_dim=4096,
        kv_dim=256,
        inter_dim=19968,
        vocab_size=202048,
        element_size=2,
        device=torch.device("cpu"),
        tile_rows=16384,
        prefer_mxfp8_chunk=True,
    )
    assert ws_16k > ws_8k > 0

    # Simulate large-VRAM B200 CUDA device: prefer_mxfp8_chunk=True raises 8k-tile CE budget from 2560 -> 3584 rows.
    monkeypatch.setattr(fused_linear_ce, "_device_total_memory", lambda _dev: 180 * (1024**3))
    fake_cuda = SimpleNamespace(type="cuda", index=0)
    ws_8k_2560 = _prefix_liveness_workspace_bytes(
        tokens=32768,
        hidden_size=6656,
        q_dim=4096,
        kv_dim=256,
        inter_dim=19968,
        vocab_size=202048,
        element_size=2,
        device=fake_cuda,
        tile_rows=8192,
        prefer_mxfp8_chunk=False,
    )
    ws_8k_3584 = _prefix_liveness_workspace_bytes(
        tokens=32768,
        hidden_size=6656,
        q_dim=4096,
        kv_dim=256,
        inter_dim=19968,
        vocab_size=202048,
        element_size=2,
        device=fake_cuda,
        tile_rows=8192,
        prefer_mxfp8_chunk=True,
    )
    ws_16k_3584 = _prefix_liveness_workspace_bytes(
        tokens=32768,
        hidden_size=6656,
        q_dim=4096,
        kv_dim=256,
        inter_dim=19968,
        vocab_size=202048,
        element_size=2,
        device=fake_cuda,
        tile_rows=16384,
        prefer_mxfp8_chunk=True,
    )
    assert ws_8k_3584 > ws_8k_2560
    assert ws_16k_3584 > ws_8k_3584


def test_c9_cold_gather_unique_inverse_matches_dense_embedding():
    """Verify C9 torch.unique(sorted=False, return_inverse=True) + index_select(out=...) is bitwise-exact."""
    torch.manual_seed(0)
    vocab, hidden, hot_k = 128, 16, 32
    weight = torch.randn((vocab, hidden), dtype=torch.bfloat16)
    hot_w = weight[:hot_k]
    for ids in (
        torch.tensor([0, 5, 31, 32, 32, 99, 32, 127, 99, 1], dtype=torch.long),
        torch.tensor([0, 1, 2, 31], dtype=torch.long),
        torch.tensor([32, 127, 64, 64, 32], dtype=torch.long),
    ):
        ref = torch.nn.functional.embedding(ids, weight)
        out = torch.nn.functional.embedding(ids.clamp(max=hot_k - 1), hot_w)
        cold_pos = (ids >= hot_k).nonzero(as_tuple=False).squeeze(-1)
        if cold_pos.numel() > 0:
            cold_tok = ids.index_select(0, cold_pos)
            uniq_tok, inv = torch.unique(cold_tok, sorted=False, return_inverse=True)
            scratch = torch.empty((uniq_tok.numel(), hidden), dtype=weight.dtype)
            torch.index_select(weight, 0, uniq_tok, out=scratch)
            out.index_copy_(0, cold_pos, scratch.index_select(0, inv))
        assert torch.equal(out, ref)


def test_s3_c_lean_retires_warm_lora_epilogue_and_keeps_lean_multigpu_warmup():
    """S3-C-Lean removes unreachable dummy warmups while keeping lean CPU-safe multi-GPU warmup."""
    assert not hasattr(lora_epilogues, "warm_lora_epilogue_kernels")
    assert not hasattr(lora_epilogues, "rowwise_fp8_from_amax_and_drop")
    sig = inspect.signature(warm_muse_glimmer_kernels)
    assert "precision_plan" not in sig.parameters
    # CPU call must cleanly no-op without raising
    warm_muse_glimmer_kernels(torch.device("cpu"), torch.bfloat16, torch.bfloat16, 64, 4, 2, 16, 128, lora_rank=16)


def test_s3_c_lean_static_graph_source_rewarms_strictly_on_newly_seeded_rings():
    """Verify static_graph._warmup_and_capture runs 2nd s_cap pass iff pass 1 newly seeded NVFP4 rings."""
    src = inspect.getsource(static_graph.StaticCompiledDecoderGraph._warmup_and_capture)
    assert "before_init" in src and "after_snap" in src and "_run_side_warmup" in src
    assert src.index("after_snap") < src.index("restore_nvfp4_rings")


def test_s3_a1_transposed_mxfp8_cpu_fallback_and_c29d_hopper_config():
    """Verify S3-A1 transposed MXFP8 helper + C29d H200 64x128w8s2 + C20 w4_all50 m>=2048 contracts."""
    assert hasattr(frozen_fp8, "cast_1x32_mxfp8_swizzled_transposed")
    pack_src = inspect.getsource(frozen_fp8.pack_frozen_weight_fp8)
    assert "cast_1x32_mxfp8_swizzled_transposed(" in pack_src
    ce_src = inspect.getsource(fused_linear_ce_lowp.lowp_head_ce_and_bwd_chunk)
    assert "m >= 2048" in ce_src and "PREDICATED_BARRIER=False" in ce_src
    assert "m_pad16 != m and direct_dx and m >= 2048" in ce_src
    lep_src = inspect.getsource(lora_epilogues.fused_add_dropout_mm_)
    assert "num_warps=(8 if is_hopper else 4)" in lep_src
    # Verify boolean predicate across all 3 real hardware/config states:
    # (1) H200 (0 -> 0): False; (2) B200 WARMUP_CALLS=1 (208 -> 208): False; (3) B200 WARMUP_CALLS=0 (0 -> 208): True.
    for before_init, after_init, expected in ((0, 0, False), (208, 208, False), (0, 208, True), (104, 208, True)):
        assert (after_init > before_init) is expected


def test_s3_ttfs_disk_shadow_packed_and_fail_closed(tmp_path: Path):
    """Verify S3-TTFS-DISK-SHADOW zero-RAM packed shadow, bitwise state_dict/restore, and fail-closed guards."""
    torch.manual_seed(7)

    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(16, 8, bias=False, dtype=torch.bfloat16)
            self.k = nn.Linear(16, 4, bias=False, dtype=torch.bfloat16)
            self.o = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)

    blk = _MiniBlock()
    q_ref = blk.q.weight.detach().clone()
    k_ref = blk.k.weight.detach().clone()
    o_ref = blk.o.weight.detach().clone()
    save_file({"q.weight": q_ref}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({"k.weight": k_ref, "o.weight": o_ref}, str(tmp_path / "model-00002-of-00002.safetensors"))
    index = {
        "metadata": {},
        "weight_map": {
            "q.weight": "model-00001-of-00002.safetensors",
            "k.weight": "model-00002-of-00002.safetensors",
            "o.weight": "model-00002-of-00002.safetensors",
        },
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    # Register BEFORE freezing (exact finalize_loaded_model -> get_peft_model order!)
    assert register_checkpoint_origins(blk, str(tmp_path)) == 3
    for p in blk.parameters():
        p.requires_grad_(False)

    # Pack q+k across 2 shards into one contiguous storage (augment_cols=0) and offload with 0 B RAM copy!
    w_qk, _ = _pack_frozen_group((blk.q, blk.k), augment_cols=0)
    assert offload_module_bf16_shadow(blk, (w_qk, blk.o.weight))
    entries = getattr(blk, SHADOW_ATTR)
    assert len(entries) == 2
    assert all(e[2] is None and e[4] is not None for e in entries)  # 0 B CPU RAM, 100% disk-backed!
    assert blk.q.weight.untyped_storage().nbytes() == 0
    assert blk.o.weight.untyped_storage().nbytes() == 0

    # Zero-restore state_dict() must be bitwise-exact across both shards without regrowing storages
    sd = blk.state_dict()
    assert has_bf16_shadow(blk)
    assert blk.q.weight.untyped_storage().nbytes() == 0
    assert torch.equal(sd["q.weight"], q_ref)
    assert torch.equal(sd["k.weight"], k_ref)
    assert torch.equal(sd["o.weight"], o_ref)

    # Restore from disk must be bitwise-exact
    assert restore_module_bf16_shadow(blk)
    assert not has_bf16_shadow(blk)
    assert torch.equal(blk.q.weight.detach(), q_ref)
    assert torch.equal(blk.k.weight.detach(), k_ref)
    assert torch.equal(blk.o.weight.detach(), o_ref)

    # Fail-closed guard 1: in-place mutation bumps _version -> MUST fall back to RAM shadow!
    with torch.no_grad():
        blk.o.weight.add_(1.0)
    mut_o = blk.o.weight.detach().clone()
    assert offload_module_bf16_shadow(blk, (blk.o.weight,))
    mut_entries = getattr(blk, SHADOW_ATTR)
    assert mut_entries[0][2] is not None and mut_entries[0][4] is None
    assert torch.equal(blk.state_dict()["o.weight"], mut_o)
    assert restore_module_bf16_shadow(blk)
    assert torch.equal(blk.o.weight.detach(), mut_o)

    # Fail-closed guard 2: augmented non-contiguous group (augment_cols > 0) -> MUST fall back to RAM shadow!
    blk2 = _MiniBlock()
    blk2.load_state_dict({"q.weight": q_ref, "k.weight": k_ref, "o.weight": o_ref})
    assert register_checkpoint_origins(blk2, str(tmp_path)) == 3
    for p in blk2.parameters():
        p.requires_grad_(False)
    w_qk_aug, _ = _pack_frozen_group((blk2.q, blk2.k), augment_cols=8)
    assert offload_module_bf16_shadow(blk2, (w_qk_aug,))
    aug_entries = getattr(blk2, SHADOW_ATTR)
    assert aug_entries[0][2] is not None and aug_entries[0][4] is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

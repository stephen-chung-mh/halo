#!/usr/bin/env python
"""CPU equivalence tests for Muse Glimmer's fused whole-layer LoRA autograd, horizontal weight packing, and adaptive
multi-tier rematerialization across all four tiers and both RoPE/NoPE layer kinds."""

import copy

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from torch.multiprocessing.reductions import StorageWeakRef
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.lora_epilogues import (
    fused_add_dropout_mm_,
    fused_drop_mm_fwd,
    fused_glu_fwd_and_quant_b128,
    fused_lora_b_add_,
    fused_lora_b_swiglu_quant_b128,
    fused_qkv_lora_b_add_,
    stateless_dropout,
    stateless_dropout_add_,
)
from halo.kernels.lowp import nvfp4_adjoint
from halo.kernels.lowp.precision_plan import PrecisionGraphKey, resolve_precision_plan
from halo.kernels.muse_glimmer import (
    centered_rmsnorm_bwd_dx,
    centered_rmsnorm_fwd,
    expand_swiglu_derivative_,
    fused_post_norm_res_pre_norm_fwd,
)
from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import (
    _is_unpadded_contiguous_batch,
    _offloadable_vision_submodules,
    apply_muse_glimmer_patches,
    run_fused_decoder_layer,
)
from halo.models.lora_cache import _LoraSlot, _pack_frozen_group, _resolve_lora_cache, _sync_lora_caches
from halo.models.remat_planner import (
    TIER_ATTN_KEPT_DOWN_EXEMPT,
    TIER_DOWN_EXEMPT_CKPT,
    TIER_FULL_CKPT,
    TIER_FULL_SAVE,
    resolve_layer_tiers,
    resolve_x_mid_retention,
    used_tier_bytes,
)
from halo.models.segment_markers import single_row_varlen_kwargs
from halo.models.static_graph import StaticCompiledDecoderGraph
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.equivalence.cp_equivalence import reference_flash_attn
from tests.common.offline_grpo import make_offline_tokenizer
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

_FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]
_LORA_REGEX = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


def _reference_attn_callable(q, k, v, scaling, window_size):
    return reference_flash_attn(q, k, v, softmax_scale=scaling, causal=True, window_size=window_size)


def _build_peft_tiny_model(lora_dropout: float = 0.0):
    torch.manual_seed(11)
    base = tiny_family_model(_FAMILY).float().train()
    base.config._attn_implementation = base.config.text_config._attn_implementation = "eager"
    cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=lora_dropout, target_modules=_LORA_REGEX, bias="none")
    model = get_peft_model(base, cfg)
    # Give lora_B non-zero values so every LoRA backward term (dA, dB, dX_lora) is strictly exercised.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(mean=0.0, std=0.05)
    return model


@pytest.mark.parametrize("tier", [TIER_FULL_SAVE, TIER_ATTN_KEPT_DOWN_EXEMPT, TIER_DOWN_EXEMPT_CKPT, TIER_FULL_CKPT])
@pytest.mark.parametrize("layer_idx", [0, 3])
def test_fused_layer_matches_stock_forward_and_all_lora_gradients(tier, layer_idx):
    ref_model = _build_peft_tiny_model()
    fused_model = copy.deepcopy(ref_model)

    ref_lm = ref_model.base_model.model.model.language_model
    fused_lm = fused_model.base_model.model.model.language_model
    ref_layer = ref_lm.layers[layer_idx]
    fused_layer = fused_lm.layers[layer_idx]
    use_rope = bool(ref_lm.config.layer_rope_theta[layer_idx])

    torch.manual_seed(19)
    batch, seq_len, hidden = 2, 16, ref_lm.config.hidden_size
    x_ref = torch.randn(batch, seq_len, hidden, requires_grad=True)
    x_fused = x_ref.detach().clone().requires_grad_(True)
    pos_ids = torch.arange(seq_len).unsqueeze(0)
    pos_emb = ref_lm.rotary_emb(x_ref, pos_ids) if use_rope else None

    # Build exact causal / sliding-window mask for stock SDPA reference.
    idx = torch.arange(seq_len)
    mask = idx[None, :] <= idx[:, None]
    if ref_layer.self_attn.sliding_window is not None:
        mask = mask & ((idx[:, None] - idx[None, :]) < ref_layer.self_attn.sliding_window)
    attn_mask = torch.where(mask, 0.0, torch.finfo(torch.float32).min).view(1, 1, seq_len, seq_len)

    out_ref = ref_layer(x_ref, position_embeddings=pos_emb, attention_mask=attn_mask, position_ids=pos_ids)
    out_fused = run_fused_decoder_layer(fused_layer, x_fused, pos_emb, _reference_attn_callable, tier)
    assert out_fused is not None

    torch.testing.assert_close(out_fused, out_ref, atol=2e-5, rtol=2e-5)

    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_fused.backward(grad_out)

    torch.testing.assert_close(x_fused.grad, x_ref.grad, atol=3e-5, rtol=3e-5)
    checked = 0
    for (name_r, p_r), (name_f, p_f) in zip(ref_layer.named_parameters(), fused_layer.named_parameters(), strict=True):
        assert name_r == name_f
        if p_r.requires_grad:
            assert p_f.grad is not None, f"missing grad on {name_f}"
            torch.testing.assert_close(p_f.grad, p_r.grad, atol=5e-4, rtol=3e-4, msg=lambda m: f"{name_f}: {m}")
            cos = torch.nn.functional.cosine_similarity(p_f.grad.flatten(), p_r.grad.flatten(), dim=0).item()
            assert cos >= 0.999999, f"{name_f}: grad cosine {cos} < 0.999999"
            checked += 1
        else:
            assert p_f.grad is None
            # Verify zero-copy packed views retain bit-identical base weights for state_dict/save.
            assert torch.equal(p_f.data, p_r.data), f"base weight mismatch on {name_f}"
    assert checked == 14


def test_final_backward_releases_resident_gate_up_before_attention(monkeypatch):
    lm = _build_peft_tiny_model().get_base_model().model.language_model
    x = torch.randn(1, 19, lm.config.hidden_size, requires_grad=True)
    out = run_fused_decoder_layer(lm.layers[3], x, None, _reference_attn_callable, TIER_FULL_SAVE, mlp_tile=8)
    (gate_up,) = (
        StorageWeakRef(t.untyped_storage())
        for t in out.grad_fn.saved_tensors
        if t is not None and t.shape == (19, 2 * lm.config.intermediate_size)
    )
    released = []
    sandwich = muse_glimmer.fused_sandwich_bwd

    def observe(*args, **kwargs):
        released.append(gate_up.expired())
        return sandwich(*args, **kwargs)

    monkeypatch.setattr(muse_glimmer, "fused_sandwich_bwd", observe)
    dy = torch.randn_like(out)
    (first,) = torch.autograd.grad(out, x, dy, retain_graph=True)
    (final,) = torch.autograd.grad(out, x, dy)
    assert torch.equal(first, final)
    assert released == [False, True]


@pytest.mark.parametrize("tier", [0, 1, 2, 3])
def test_post_mlp_residual_shares_output_and_falls_back(monkeypatch, tier):
    lm = _build_peft_tiny_model(lora_dropout=0.05).bfloat16().get_base_model().model.language_model
    layer = lm.layers[3]
    hidden = lm.config.hidden_size
    x = torch.randn(2, 7, 2 * hidden, dtype=torch.bfloat16)[..., ::2].requires_grad_()
    dy = torch.randn(7, 2, hidden, dtype=x.dtype).transpose(0, 1)
    assert not x.is_contiguous() and not dy.is_contiguous()
    params = tuple(p for p in layer.parameters() if p.requires_grad)

    def run(enabled, invert):
        monkeypatch.setenv("HALO_MUSE_GLIMMER_INVERT_POST_MLP", str(int(enabled)))
        out = run_fused_decoder_layer(
            layer, x, None, _reference_attn_callable, tier, mlp_tile=8, dropout_seeds=(1, 2, 3, 4, 5, 6, 7)
        )
        assert out.grad_fn.invert_post_ff is invert
        if tier <= 1:
            state = out.grad_fn.saved_tensors[19]
            assert (state.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()) is invert
        first = torch.autograd.grad(out, (x, *params), dy, retain_graph=True)
        last = torch.autograd.grad(out, (x, *params), dy)
        assert all(torch.equal(a, b) for a, b in zip(first, last, strict=True))
        return out.detach(), first

    ref, exact = run(False, False)
    candidate, observed = run(True, tier <= 1)
    assert torch.equal(candidate, ref)
    assert all(g.isfinite().all() for g in observed)
    if tier >= 2:
        assert all(torch.equal(a, b) for a, b in zip(exact, observed, strict=True))
    with torch.no_grad():
        layer.post_feedforward_layernorm.weight[0] = -1.0
    ref, exact = run(False, False)
    candidate, observed = run(True, False)
    assert torch.equal(ref, candidate)
    assert all(torch.equal(a, b) for a, b in zip(exact, observed, strict=True))


def test_residual_adjoint_matches_dense_rank_one_jacobian():
    torch.manual_seed(79)
    hidden = 9
    w = torch.linspace(-0.5, 0.5, hidden)
    mid, dy = torch.randn(2, 3, hidden, dtype=torch.bfloat16).unbind()
    output = (mid + 2 * torch.randn_like(mid)).bfloat16()
    rstd = torch.tensor([0.5, 1.0, 2.0])
    grad = muse_glimmer.centered_rmsnorm_bwd_dx(dy, output, w, rstd, residual=mid)
    u = (output.double() - mid.double()) / (1 + w.double())
    u /= u.square().mean(-1, keepdim=True).clamp_min(1).sqrt()
    jacobian = torch.eye(hidden) - u.unsqueeze(2) * u.unsqueeze(1) / hidden
    expected = (jacobian @ ((1 + w) * dy.double()).unsqueeze(2)).squeeze(2) * rstd[:, None]
    assert torch.equal(grad, expected.to(grad.dtype))


def test_post_mlp_gain_cache_and_saved_version(monkeypatch):
    monkeypatch.setenv("HALO_MUSE_GLIMMER_INVERT_POST_MLP", "1")
    lm = _build_peft_tiny_model().bfloat16().get_base_model().model.language_model
    layer = lm.layers[3]
    w = layer.post_feedforward_layernorm.weight
    for value, expected in ((-0.96, False), (-0.94, True), (float("inf"), False), (float("nan"), False), (0.0, True)):
        w[0] = value
        assert muse_glimmer._invert_post_mlp(w, w.dtype) is expected
    x = torch.randn(1, 7, lm.config.hidden_size, dtype=w.dtype, requires_grad=True)
    out = run_fused_decoder_layer(layer, x, None, _reference_attn_callable, TIER_FULL_SAVE)
    w.add_(0.25)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(out.sum(), x)
    replacement = torch.nn.Parameter(w.clone(), requires_grad=False)
    replacement[0] = -1
    layer.post_feedforward_layernorm.weight = replacement
    out = run_fused_decoder_layer(layer, x, None, _reference_attn_callable, TIER_FULL_SAVE)
    assert out.grad_fn.invert_post_ff is False
    replacement.requires_grad_()
    assert run_fused_decoder_layer(layer, x, None, _reference_attn_callable, TIER_FULL_SAVE) is None


def test_tier_planner_credits_only_shared_interior_residuals():
    sizes = {
        "tokens": 8,
        "hidden_size": 64,
        "q_dim": 32,
        "kv_dim": 8,
        "inter_dim": 128,
        "n_q_heads": 4,
        "element_size": 2,
        "lora_rank": 4,
    }
    hidden = 8 * 64 * 2
    # Three input/projection saves, three query-width tensors, two KV tensors, statistics and seven LoRA ranks.
    tier1 = 3 * hidden + 3 * 8 * 32 * 2 + 2 * 8 * 8 * 2 + 4 * 8 * (2 * 4 + 1 + 4) + 7 * 8 * 4 * 2

    def plan(eligible, budget):
        return resolve_layer_tiers(
            2, ["sliding_attention"] * 2, **sizes, available_bytes=budget, invertible_post_mlp=frozenset(eligible)
        )

    assert plan((0,), 2 * tier1 - hidden) == [1, 1]
    assert plan((0, 1), 2 * tier1 - hidden - 1) == [1, 2]
    assert plan((1,), 2 * tier1 - hidden) == plan((), 2 * tier1 - hidden) == [1, 2]


def test_resolve_layer_tiers_prioritizes_nope_and_respects_budget():
    layer_types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 13
    kwargs = {
        "hidden_size": 6656,
        "q_dim": 4096,
        "kv_dim": 256,
        "inter_dim": 19968,
        "n_q_heads": 32,
        "element_size": 2,
    }
    # 4096x1 with 62 GiB budget: all 52 layers fit in Tier 0 (0% recompute).
    tiers_4k = resolve_layer_tiers(52, layer_types, tokens=4096, available_bytes=62 * 1024**3, **kwargs)
    assert all(t == TIER_FULL_SAVE for t in tiers_4k)

    # 16384x1 with 62 GiB budget: all 52 fit in Tier 1, plus some upgraded to Tier 0 (NoPE first).
    tiers_16k = resolve_layer_tiers(52, layer_types, tokens=16384, available_bytes=62 * 1024**3, **kwargs)
    assert max(tiers_16k) <= TIER_ATTN_KEPT_DOWN_EXEMPT
    assert any(t == TIER_FULL_SAVE for t in tiers_16k)

    # 32768x1 with 62 GiB budget: all 13 NoPE full-attention layers get Tier 1 before SWA layers.
    tiers_32k = resolve_layer_tiers(52, layer_types, tokens=32768, available_bytes=62 * 1024**3, **kwargs)
    nope_tiers = [tiers_32k[i] for i, kind in enumerate(layer_types) if kind == "full_attention"]
    swa_tiers = [tiers_32k[i] for i, kind in enumerate(layer_types) if kind != "full_attention"]
    assert all(t <= TIER_ATTN_KEPT_DOWN_EXEMPT for t in nope_tiers)
    assert max(nope_tiers) <= max(swa_tiers)


@pytest.mark.parametrize(("q_heads", "kv_heads", "head_dim"), [(32, 2, 128), (8, 8, 64)])
def test_attention_tier_charges_saved_head_statistics(q_heads, kv_heads, head_dim):
    tokens, hidden, rank = 16, 256, 8
    q_dim, kv_dim = q_heads * head_dim, kv_heads * head_dim
    # x, two residual projections, Q, K, V, O, gate, and seven LoRA-A results.
    bf16_bytes = 2 * tokens * (3 * hidden + 3 * q_dim + 2 * kv_dim + 7 * rank)
    # Four residual norms, one query and one key norm per head, and attention LSE.
    fp32_bytes = 4 * tokens * (4 + q_heads + kv_heads + q_heads)
    config = {
        "tokens": tokens,
        "hidden_size": hidden,
        "q_dim": q_dim,
        "kv_dim": kv_dim,
        "inter_dim": 512,
        "n_q_heads": q_heads,
        "element_size": 2,
        "lora_rank": rank,
    }
    threshold = bf16_bytes + fp32_bytes
    for budget, tier in ((threshold - 1, TIER_DOWN_EXEMPT_CKPT), (threshold, TIER_ATTN_KEPT_DOWN_EXEMPT)):
        assert resolve_layer_tiers(1, ["full_attention"], available_bytes=budget, **config) == [tier]


def test_distributed_sft_trainer_fused_head_matches_stock_on_tiny_muse_glimmer(tmp_path, monkeypatch):
    ref_model = _build_peft_tiny_model()
    fused_model = copy.deepcopy(ref_model)
    vocab = ref_model.config.text_config.vocab_size
    torch.manual_seed(23)
    input_ids = torch.randint(0, vocab, (2, 16))
    labels = input_ids.clone()
    labels[:, :5] = -100
    attention_mask = torch.ones_like(input_ids)
    stand_in = Dataset.from_dict({"input_ids": input_ids.tolist(), "labels": labels.tolist()})

    def _make_trainer(model, flag: str):
        monkeypatch.setenv("HALO_FUSED_SFT_HEAD", flag)
        args = SFTConfig(
            output_dir=str(tmp_path / f"run_{flag}"),
            use_cpu=True,
            bf16=False,
            report_to="none",
            use_liger_kernel=False,
            dataset_kwargs={"skip_prepare_dataset": True},
        )
        return DistributedSFTTrainer(
            model=model,
            args=args,
            train_dataset=stand_in,
            processing_class=make_offline_tokenizer(),
            parallelism_config=ParallelismConfig(),
        )

    ref_trainer = _make_trainer(ref_model, "0")
    assert ref_trainer._resolve_fused_sft_projected(ref_model) is None
    batch_ref = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    num_items = (labels[:, 1:] != -100).sum()
    loss_ref = ref_trainer.compute_loss(ref_model, batch_ref, num_items_in_batch=num_items)
    loss_ref.backward()

    fused_trainer = _make_trainer(fused_model, "1")
    assert fused_trainer._resolve_fused_sft_projected(fused_model) is not None
    batch_fused = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    loss_fused = fused_trainer.compute_loss(fused_model, batch_fused, num_items_in_batch=num_items)
    loss_fused.backward()

    torch.testing.assert_close(loss_fused, loss_ref, atol=1e-5, rtol=1e-5)
    for (n_r, p_r), (n_f, p_f) in zip(ref_model.named_parameters(), fused_model.named_parameters(), strict=True):
        assert n_r == n_f
        if p_r.requires_grad:
            assert p_f.grad is not None, f"missing grad on {n_f}"
            torch.testing.assert_close(p_f.grad, p_r.grad, atol=2e-5, rtol=2e-5, msg=lambda m: f"{n_f}: {m}")


@pytest.mark.parametrize("tier", [TIER_ATTN_KEPT_DOWN_EXEMPT, TIER_DOWN_EXEMPT_CKPT, TIER_FULL_CKPT])
def test_token_tiled_mlp_matches_stock_and_two_adamw_steps_invalidate_lora_cache(tier):
    ref_model = _build_peft_tiny_model()
    fused_model = copy.deepcopy(ref_model)
    ref_lm = ref_model.base_model.model.model.language_model
    fused_lm = fused_model.base_model.model.model.language_model
    ref_layer, fused_layer = ref_lm.layers[0], fused_lm.layers[0]
    opt_ref = torch.optim.AdamW([p for p in ref_layer.parameters() if p.requires_grad], lr=1e-2)
    opt_fus = torch.optim.AdamW([p for p in fused_layer.parameters() if p.requires_grad], lr=1e-2)

    batch, seq_len, hidden = 2, 16, ref_lm.config.hidden_size
    pos_ids = torch.arange(seq_len).unsqueeze(0)
    idx = torch.arange(seq_len)
    mask = idx[None, :] <= idx[:, None]
    if ref_layer.self_attn.sliding_window is not None:
        mask = mask & ((idx[:, None] - idx[None, :]) < ref_layer.self_attn.sliding_window)
    attn_mask = torch.where(mask, 0.0, torch.finfo(torch.float32).min).view(1, 1, seq_len, seq_len)

    for step in range(2):
        torch.manual_seed(31 + step)
        x_ref = torch.randn(batch, seq_len, hidden, requires_grad=True)
        x_fus = x_ref.detach().clone().requires_grad_(True)
        pos_emb = ref_lm.rotary_emb(x_ref, pos_ids)
        opt_ref.zero_grad()
        opt_fus.zero_grad()
        out_r = ref_layer(x_ref, position_embeddings=pos_emb, attention_mask=attn_mask, position_ids=pos_ids)
        out_f = run_fused_decoder_layer(fused_layer, x_fus, pos_emb, _reference_attn_callable, tier, mlp_tile=8)
        torch.testing.assert_close(out_f, out_r, atol=5e-5, rtol=5e-5)
        go = torch.randn_like(out_r)
        out_r.backward(go)
        out_f.backward(go)
        torch.testing.assert_close(x_fus.grad, x_ref.grad, atol=5e-5, rtol=5e-5)
        opt_ref.step()
        opt_fus.step()

    for (nr, pr), (nf, pf) in zip(ref_layer.named_parameters(), fused_layer.named_parameters(), strict=True):
        if pr.requires_grad:
            torch.testing.assert_close(pf, pr, atol=2e-4, rtol=2e-4, msg=lambda m: f"{nf}: {m}")


def test_apply_patches_idempotent_and_vision_submodules_keep_first_param():
    apply_muse_glimmer_patches()
    apply_muse_glimmer_patches()
    model = _build_peft_tiny_model()
    composite = model.base_model.model.model
    mods = _offloadable_vision_submodules(composite)
    assert mods is not None and len(mods) >= 1
    first_param = next(model.parameters())
    offload_param_ids = {id(p) for mod in mods for p in mod.parameters()}
    assert id(first_param) not in offload_param_ids


def _drop_with_mask(x: torch.Tensor, p: float, seed: int, *, base_row: int = 0) -> torch.Tensor:
    mask = stateless_dropout(torch.ones_like(x), p, seed, base_row=base_row)
    return x * mask


def _eager_layer_with_stateless_dropout(
    layer, x, pos_emb, attn_fn, p: float, seeds: tuple[int, int, int, int, int, int, int]
):
    seed_q, seed_k, seed_v, seed_o, seed_g, seed_u, seed_d = seeds
    batch, seq_len, hidden = x.shape
    tokens = batch * seq_len
    attn, mlp = layer.self_attn, layer.mlp
    h1 = layer.input_layernorm(x).reshape(tokens, hidden)

    def _lora(mod, base_in, lora_in):
        ad = mod.active_adapters[0]
        return mod.base_layer(base_in) + mod.lora_B[ad](mod.lora_A[ad](lora_in)) * mod.scaling[ad]

    q = _lora(attn.q_proj, h1, _drop_with_mask(h1, p, seed_q)).view(batch, seq_len, -1, attn.head_dim)
    k = _lora(attn.k_proj, h1, _drop_with_mask(h1, p, seed_k)).view(batch, seq_len, -1, attn.head_dim)
    v = _lora(attn.v_proj, h1, _drop_with_mask(h1, p, seed_v)).view(batch, seq_len, -1, attn.head_dim)
    q = attn.qk_norm(q) * attn.qk_scale_factor
    k = attn.qk_norm(k)
    if pos_emb is not None:
        cos, sin = pos_emb
        half = attn.head_dim // 2
        c = cos.unsqueeze(2)[..., :half]
        s = sin.unsqueeze(2)[..., :half]
        q = torch.cat((q[..., :half] * c - q[..., half:] * s, q[..., half:] * c + q[..., :half] * s), dim=-1)
        k = torch.cat((k[..., :half] * c - k[..., half:] * s, k[..., half:] * c + k[..., :half] * s), dim=-1)
    win = (
        (attn.sliding_window - 1, attn.sliding_window - 1)
        if (attn.sliding_window and seq_len > attn.sliding_window)
        else (-1, -1)
    )
    a_out = attn_fn(q, k, v, attn.scaling, win).reshape(tokens, -1)
    gated = a_out * torch.sigmoid(attn.gate_proj(h1))
    y_o = _lora(attn.o_proj, gated, _drop_with_mask(gated, p, seed_o)).view(batch, seq_len, hidden)
    x_mid = x + layer.post_attention_layernorm(y_o)
    h2 = layer.pre_feedforward_layernorm(x_mid).reshape(tokens, hidden)
    g = _lora(mlp.gate_proj, h2, _drop_with_mask(h2, p, seed_g))
    u = _lora(mlp.up_proj, h2, _drop_with_mask(h2, p, seed_u))
    sw = torch.nn.functional.silu(g) * u
    y_down = _lora(mlp.down_proj, sw, _drop_with_mask(sw, p, seed_d)).view(batch, seq_len, hidden)
    return x_mid + layer.post_feedforward_layernorm(y_down)


@pytest.mark.parametrize("tier", [TIER_FULL_SAVE, TIER_ATTN_KEPT_DOWN_EXEMPT, TIER_DOWN_EXEMPT_CKPT, TIER_FULL_CKPT])
@pytest.mark.parametrize("layer_idx", [0, 3])
def test_lora_dropout_exact_autograd_and_tier_equivalence(tier, layer_idx):
    p = 0.25
    seeds = (101, 202, 303, 404, 505, 606, 707)
    ref_model = _build_peft_tiny_model(lora_dropout=p)
    fused_model = copy.deepcopy(ref_model)
    ref_lm = ref_model.base_model.model.model.language_model
    fused_lm = fused_model.base_model.model.model.language_model
    use_rope = bool(ref_lm.config.layer_rope_theta[layer_idx])

    torch.manual_seed(77)
    x_ref = torch.randn(2, 12, ref_lm.config.hidden_size, requires_grad=True)
    x_fus = x_ref.detach().clone().requires_grad_(True)
    pos_ids = torch.arange(12).unsqueeze(0)
    pos_emb = ref_lm.rotary_emb(x_ref, pos_ids) if use_rope else None

    out_r = _eager_layer_with_stateless_dropout(
        ref_lm.layers[layer_idx], x_ref, pos_emb, _reference_attn_callable, p, seeds
    )
    out_f = run_fused_decoder_layer(
        fused_lm.layers[layer_idx], x_fus, pos_emb, _reference_attn_callable, tier, dropout_seeds=seeds
    )
    assert out_f is not None
    torch.testing.assert_close(out_f, out_r, atol=5e-5, rtol=5e-5)

    go = torch.randn_like(out_r)
    out_r.backward(go)
    out_f.backward(go)
    torch.testing.assert_close(x_fus.grad, x_ref.grad, atol=5e-5, rtol=5e-5)
    for (nr, pr), (nf, pf) in zip(
        ref_lm.layers[layer_idx].named_parameters(), fused_lm.layers[layer_idx].named_parameters(), strict=True
    ):
        assert nr == nf
        if pr.requires_grad:
            assert pf.grad is not None, f"missing grad on {nf}"
            torch.testing.assert_close(pf.grad, pr.grad, atol=6e-4, rtol=5e-4, msg=lambda m: f"{nf}: {m}")
            rel_l2 = (pf.grad - pr.grad).norm().item() / (pr.grad.norm().item() + 1e-12)
            assert rel_l2 < 2e-4, f"{nf}: grad rel_l2 {rel_l2} >= 2e-4"
            cos = torch.nn.functional.cosine_similarity(pf.grad.flatten(), pr.grad.flatten(), dim=0).item()
            assert cos >= 0.999999, f"{nf}: grad cosine {cos} < 0.999999"


def test_lora_dropout_tiled_mlp_matches_untiled_across_all_tiers():
    p = 0.25
    seeds = (17, 29, 43, 61, 79, 97, 113)
    base_model = _build_peft_tiny_model(lora_dropout=p)
    torch.manual_seed(88)
    x0 = torch.randn(2, 16, base_model.base_model.model.model.language_model.config.hidden_size)
    pos_ids = torch.arange(16).unsqueeze(0)
    pos_emb = base_model.base_model.model.model.language_model.rotary_emb(x0, pos_ids)
    go = torch.randn_like(x0)

    results = {}
    for tier in (TIER_FULL_SAVE, TIER_ATTN_KEPT_DOWN_EXEMPT, TIER_DOWN_EXEMPT_CKPT, TIER_FULL_CKPT):
        m = copy.deepcopy(base_model)
        layer = m.base_model.model.model.language_model.layers[0]
        x = x0.detach().clone().requires_grad_(True)
        out = run_fused_decoder_layer(
            layer, x, pos_emb, _reference_attn_callable, tier, mlp_tile=8, dropout_seeds=seeds
        )
        assert out is not None
        out.backward(go)
        grads = {n: p_.grad.clone() for n, p_ in layer.named_parameters() if p_.requires_grad}
        results[tier] = (out.detach(), x.grad.clone(), grads)

    out_ref, dx_ref, grads_ref = results[TIER_FULL_SAVE]
    for tier in (TIER_ATTN_KEPT_DOWN_EXEMPT, TIER_DOWN_EXEMPT_CKPT, TIER_FULL_CKPT):
        out_t, dx_t, grads_t = results[tier]
        torch.testing.assert_close(out_t, out_ref, atol=5e-5, rtol=5e-5)
        torch.testing.assert_close(dx_t, dx_ref, atol=5e-5, rtol=5e-5)
        for name, g_ref in grads_ref.items():
            torch.testing.assert_close(
                grads_t[name], g_ref, atol=1e-4, rtol=1e-4, msg=lambda m: f"tier {tier} {name}: {m}"
            )


def test_bf16_gate_and_up_adapter_gradients_across_an_uneven_token_tile():
    model = _build_peft_tiny_model(lora_dropout=0.05).bfloat16()
    layer = model.base_model.model.model.language_model.layers[3]
    hidden_size = model.config.text_config.hidden_size
    x = torch.randn(1, 31, hidden_size, dtype=torch.bfloat16)
    cotangent = torch.randn_like(x)
    seeds = (17, 29, 43, 61, 79, 97, 113)
    gradients = []
    for tier in (TIER_FULL_SAVE, TIER_ATTN_KEPT_DOWN_EXEMPT):
        layer.zero_grad(set_to_none=True)
        out = run_fused_decoder_layer(layer, x, None, _reference_attn_callable, tier, mlp_tile=8, dropout_seeds=seeds)
        assert out is not None
        out.backward(cotangent)
        gradients.append(
            [proj.lora_B.default.weight.grad.clone() for proj in (layer.mlp.gate_proj, layer.mlp.up_proj)]
        )

    for tiled, full in zip(gradients[1], gradients[0], strict=True):
        # FP32 accumulation across 4 tiles vs 1 BLAS call can differ by ~1e-7 before final bf16 cast,
        # flipping a single half-ULP midpoint by at most 1 bf16 ULP (2**-7 rel) depending on CPU SIMD width.
        torch.testing.assert_close(tiled, full, atol=2**-8, rtol=2**-7)


@pytest.mark.parametrize("tier", [TIER_FULL_SAVE, TIER_ATTN_KEPT_DOWN_EXEMPT])
def test_saved_attention_supports_distinct_retained_cotangents(tier):
    model = _build_peft_tiny_model()
    layer = model.base_model.model.model.language_model.layers[3]
    x = torch.randn(1, 15, model.config.text_config.hidden_size, requires_grad=True)
    inputs = (x, *(p for p in layer.parameters() if p.requires_grad))
    cotangents = [torch.randn_like(x) for _ in range(2)]
    out = run_fused_decoder_layer(layer, x, None, _reference_attn_callable, tier, mlp_tile=8)
    first = torch.autograd.grad(out, inputs, cotangents[0], retain_graph=True)
    second = torch.autograd.grad(out, inputs, cotangents[1])
    for cotangent, observed in zip(cotangents, (first, second), strict=True):
        fresh = run_fused_decoder_layer(layer, x, None, _reference_attn_callable, tier, mlp_tile=8)
        for actual, expected in zip(observed, torch.autograd.grad(fresh, inputs, cotangent), strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_unpadded_contiguous_batch_accepts_single_doc_varlen_and_rejects_packed():
    batch_dict = {
        "input_ids": torch.ones(1, 16, dtype=torch.long),
        "attention_mask": torch.ones(1, 16, dtype=torch.long),
    }
    varlen = single_row_varlen_kwargs(batch_dict)
    ok, reason = _is_unpadded_contiguous_batch(batch_dict["attention_mask"], None, varlen, batch=1, seq_len=16)
    assert ok and reason is None

    # Multi-document packed row must be rejected.
    packed = {"cu_seq_lens_q": torch.tensor([0, 8, 16], dtype=torch.int32), "max_length_q": 8}
    ok_p, _ = _is_unpadded_contiguous_batch(None, None, packed, batch=1, seq_len=16)
    assert not ok_p

    # Truncated single document must be rejected.
    trunc = {"cu_seq_lens_q": torch.tensor([0, 14], dtype=torch.int32), "max_length_q": 14}
    ok_t, _ = _is_unpadded_contiguous_batch(None, None, trunc, batch=1, seq_len=16)
    assert not ok_t

    # Batch > 1 with varlen must be rejected.
    ok_b2, _ = _is_unpadded_contiguous_batch(None, None, varlen, batch=2, seq_len=16)
    assert not ok_b2


@pytest.mark.parametrize("tier", [TIER_FULL_SAVE, TIER_ATTN_KEPT_DOWN_EXEMPT, TIER_DOWN_EXEMPT_CKPT, TIER_FULL_CKPT])
@pytest.mark.parametrize("save_x_mid", [False, True])
def test_shared_input_4seed_lora_matches_eager_and_tiled_across_tiers(tier, save_x_mid):
    if save_x_mid and tier != TIER_FULL_SAVE:
        pytest.skip("save_x_mid only applies to Tier 0")
    p = 0.25
    seeds = (111, 111, 111, 222, 333, 333, 444)
    ref_model = _build_peft_tiny_model(lora_dropout=p)
    fused_model = copy.deepcopy(ref_model)
    ref_lm = ref_model.base_model.model.model.language_model
    fused_lm = fused_model.base_model.model.model.language_model

    torch.manual_seed(91)
    x_ref = torch.randn(2, 16, ref_lm.config.hidden_size, requires_grad=True)
    x_fus = x_ref.detach().clone().requires_grad_(True)
    pos_ids = torch.arange(16).unsqueeze(0)
    pos_emb = ref_lm.rotary_emb(x_ref, pos_ids)

    out_r = _eager_layer_with_stateless_dropout(ref_lm.layers[0], x_ref, pos_emb, _reference_attn_callable, p, seeds)
    out_f = run_fused_decoder_layer(
        fused_lm.layers[0],
        x_fus,
        pos_emb,
        _reference_attn_callable,
        tier,
        mlp_tile=8,
        dropout_seeds=seeds,
        save_x_mid=save_x_mid,
    )
    assert out_f is not None
    torch.testing.assert_close(out_f, out_r, atol=5e-5, rtol=5e-5)

    go = torch.randn_like(out_r)
    out_r.backward(go)
    out_f.backward(go)
    torch.testing.assert_close(x_fus.grad, x_ref.grad, atol=5e-5, rtol=5e-5)
    for (nr, pr), (nf, pf) in zip(
        ref_lm.layers[0].named_parameters(), fused_lm.layers[0].named_parameters(), strict=True
    ):
        assert nr == nf
        if pr.requires_grad:
            assert pf.grad is not None, f"missing grad on {nf}"
            torch.testing.assert_close(pf.grad, pr.grad, atol=6e-4, rtol=5e-4, msg=lambda m: f"{nf}: {m}")
            cos = torch.nn.functional.cosine_similarity(pf.grad.flatten(), pr.grad.flatten(), dim=0).item()
            assert cos >= 0.999999, f"{nf}: grad cosine {cos} < 0.999999"


def test_shared_4seed_two_step_adamw_refreshes_concatenated_a_cache_and_retain_graph_x_mid():
    p = 0.25
    seeds = (19, 19, 19, 37, 53, 53, 71)
    ref_model = _build_peft_tiny_model(lora_dropout=p)
    fus_model = copy.deepcopy(ref_model)
    ref_layer = ref_model.base_model.model.model.language_model.layers[0]
    fus_layer = fus_model.base_model.model.model.language_model.layers[0]
    opt_ref = torch.optim.AdamW([p_ for p_ in ref_layer.parameters() if p_.requires_grad], lr=1e-2)
    opt_fus = torch.optim.AdamW([p_ for p_ in fus_layer.parameters() if p_.requires_grad], lr=1e-2)
    pos_ids = torch.arange(16).unsqueeze(0)
    hidden = ref_model.config.text_config.hidden_size

    for step in range(2):
        torch.manual_seed(120 + step)
        xr = torch.randn(2, 16, hidden, requires_grad=True)
        xf = xr.detach().clone().requires_grad_(True)
        pos_emb = ref_model.base_model.model.model.language_model.rotary_emb(xr, pos_ids)
        opt_ref.zero_grad()
        opt_fus.zero_grad()
        out_r = _eager_layer_with_stateless_dropout(ref_layer, xr, pos_emb, _reference_attn_callable, p, seeds)
        out_f = run_fused_decoder_layer(
            fus_layer, xf, pos_emb, _reference_attn_callable, TIER_FULL_SAVE, dropout_seeds=seeds, save_x_mid=True
        )
        torch.testing.assert_close(out_f, out_r, atol=5e-5, rtol=5e-5)
        go = torch.randn_like(out_r)
        out_r.backward(go)
        out_f.backward(go)
        opt_ref.step()
        opt_fus.step()

    for (nr, pr), (nf, pf) in zip(ref_layer.named_parameters(), fus_layer.named_parameters(), strict=True):
        if pr.requires_grad:
            torch.testing.assert_close(pf, pr, atol=3e-4, rtol=3e-4, msg=lambda m: f"{nf}: {m}")

    # Verify saved x_mid stays immutable under retain_graph=True with two distinct cotangents.
    x_rg = torch.randn(1, 15, hidden, requires_grad=True)
    inputs = (x_rg, *(p_ for p_ in fus_layer.parameters() if p_.requires_grad))
    cotangents = [torch.randn_like(x_rg) for _ in range(2)]
    out_rg = run_fused_decoder_layer(
        fus_layer, x_rg, None, _reference_attn_callable, TIER_FULL_SAVE, dropout_seeds=seeds, save_x_mid=True
    )
    g0 = torch.autograd.grad(out_rg, inputs, cotangents[0], retain_graph=True)
    g1 = torch.autograd.grad(out_rg, inputs, cotangents[1])
    for cot, obs in zip(cotangents, (g0, g1), strict=True):
        fresh = run_fused_decoder_layer(
            fus_layer, x_rg, None, _reference_attn_callable, TIER_FULL_SAVE, dropout_seeds=seeds, save_x_mid=True
        )
        for act, exp in zip(obs, torch.autograd.grad(fresh, inputs, cot), strict=True):
            torch.testing.assert_close(act, exp, atol=0, rtol=0)


def test_resolve_x_mid_retention_uses_only_spare_tier0_budget():
    layer_types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 13
    kwargs = {
        "hidden_size": 6656,
        "q_dim": 4096,
        "kv_dim": 256,
        "inter_dim": 19968,
        "n_q_heads": 32,
        "element_size": 2,
    }
    tiers_4k = resolve_layer_tiers(52, layer_types, tokens=4096, available_bytes=62 * 1024**3, **kwargs)
    x_mid_4k = resolve_x_mid_retention(tiers_4k, tokens=4096, available_bytes=62 * 1024**3, **kwargs)
    assert all(x_mid_4k)

    # Tight budget fitting only Tier 1/2/3 must retain zero x_mid buffers.
    tiers_32k = resolve_layer_tiers(52, layer_types, tokens=32768, available_bytes=62 * 1024**3, **kwargs)
    x_mid_32k = resolve_x_mid_retention(tiers_32k, tokens=32768, available_bytes=62 * 1024**3, **kwargs)
    assert not any(x_mid_32k)


def test_fused_lora_epilogue_helpers_cpu_exactness():
    torch.manual_seed(77)
    rows, q_cols, k_cols, r = 19, 32, 16, 8
    qkvg = torch.randn(rows, q_cols + 2 * k_cols + q_cols)
    qkvg_ref = qkvg.clone()
    hq, hk, hv = torch.randn(rows, r), torch.randn(rows, r), torch.randn(rows, r)
    bq, bk, bv = torch.randn(q_cols, r), torch.randn(k_cols, r), torch.randn(k_cols, r)
    fused_qkv_lora_b_add_(qkvg, hq, bq, 2.0, hk, bk, 1.5, hv, bv, 0.5, q_cols, k_cols)
    qkvg_ref[:, :q_cols].addmm_(hq, bq.t(), alpha=2.0)
    qkvg_ref[:, q_cols : q_cols + k_cols].addmm_(hk, bk.t(), alpha=1.5)
    qkvg_ref[:, q_cols + k_cols : q_cols + 2 * k_cols].addmm_(hv, bv.t(), alpha=0.5)
    torch.testing.assert_close(qkvg, qkvg_ref, atol=1e-5, rtol=1e-5)

    y = torch.randn(rows, q_cols)
    y_ref = y.clone()
    fused_lora_b_add_(y, hq, bq, 2.0)
    y_ref.addmm_(hq, bq.t(), alpha=2.0)
    torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)

    x = torch.randn(rows, q_cols)
    a = torch.randn(r, q_cols)
    h_out = fused_drop_mm_fwd(x.clone(), a, 0.25, 1234, base_row=7, inplace_x=True)
    h_ref = torch.mm(stateless_dropout(x, 0.25, 1234, base_row=7), a.t())
    torch.testing.assert_close(h_out, h_ref, atol=1e-5, rtol=1e-5)

    dst = torch.randn(rows, q_cols)
    dst_ref = dst.clone()
    fused_add_dropout_mm_(dst, hq, a, 0.25, 1234, base_row=7)
    dst_ref.add_(stateless_dropout(torch.mm(hq, a), 0.25, 1234, base_row=7))
    torch.testing.assert_close(dst, dst_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("lora_dropout", [0.0, 0.25])
@pytest.mark.parametrize("tier", [TIER_FULL_SAVE, TIER_ATTN_KEPT_DOWN_EXEMPT, TIER_DOWN_EXEMPT_CKPT, TIER_FULL_CKPT])
def test_gate_up_forward_w_aug_matches_reference_across_all_tiers(monkeypatch, lora_dropout, tier):
    monkeypatch.setattr(muse_glimmer, "_force_w_aug_override", True)
    seeds = (19, 19, 19, 37, 53, 53, 71)
    ref_model = _build_peft_tiny_model(lora_dropout=lora_dropout)
    fus_model = copy.deepcopy(ref_model)
    ref_layer = ref_model.base_model.model.model.language_model.layers[0]
    fus_layer = fus_model.base_model.model.model.language_model.layers[0]
    opt_ref = torch.optim.AdamW([p for p in ref_layer.parameters() if p.requires_grad], lr=1e-2)
    opt_fus = torch.optim.AdamW([p for p in fus_layer.parameters() if p.requires_grad], lr=1e-2)
    pos_ids = torch.arange(15).unsqueeze(0)
    hidden = ref_model.config.text_config.hidden_size

    for step in range(2):
        torch.manual_seed(210 + step)
        xr = torch.randn(1, 15, hidden, requires_grad=True)
        xf = xr.detach().clone().requires_grad_(True)
        pos_emb = ref_model.base_model.model.model.language_model.rotary_emb(xr, pos_ids)
        opt_ref.zero_grad()
        opt_fus.zero_grad()
        out_r = _eager_layer_with_stateless_dropout(
            ref_layer, xr, pos_emb, _reference_attn_callable, lora_dropout, seeds
        )
        out_f = run_fused_decoder_layer(
            fus_layer, xf, pos_emb, _reference_attn_callable, tier, mlp_tile=7, dropout_seeds=seeds
        )
        assert out_f is not None
        torch.testing.assert_close(out_f, out_r, atol=5e-5, rtol=5e-5)
        go = torch.randn_like(out_r)
        out_r.backward(go)
        out_f.backward(go)
        torch.testing.assert_close(xf.grad, xr.grad, atol=5e-5, rtol=5e-5)
        for (nr, pr), (nf, pf) in zip(ref_layer.named_parameters(), fus_layer.named_parameters(), strict=True):
            assert nr == nf
            if pr.requires_grad:
                torch.testing.assert_close(pf.grad, pr.grad, atol=5e-4, rtol=3e-4, msg=lambda m: f"{nf}: {m}")
        opt_ref.step()
        opt_fus.step()

    binding = muse_glimmer._bind_layer(fus_layer, torch.float32)
    assert binding is not None and binding.lora_cache.w_gu_aug is not None and binding.lora_cache.w_o_aug is not None
    sd = fus_layer.state_dict()
    ptrs = [v.untyped_storage().data_ptr() for v in sd.values() if torch.is_tensor(v)]
    assert len(ptrs) == len(set(ptrs))
    assert all(v.is_contiguous() for v in sd.values() if torch.is_tensor(v))

    # Exercise ForwardTransientArena with gu_aug_cols > 0 and o_aug_cols > 0.
    for sw_rows in (7, 15):
        arena = muse_glimmer._ForwardTransientArena(
            tokens=15,
            hidden=hidden,
            q_cols=binding.n_q_heads * binding.head_dim,
            qkvg_cols=2 * binding.n_q_heads * binding.head_dim + 2 * binding.n_kv_heads * binding.head_dim,
            inter=binding.inter_dim,
            sw_rows=sw_rows,
            device=torch.device("cpu"),
            dtype=torch.float32,
            gu_aug_cols=binding.lora_cache.gu_aug_cols,
            o_aug_cols=binding.lora_cache.o_aug_cols,
        )
        assert arena.h2.shape == (15, hidden) and arena.h2_aug.shape == (15, hidden + binding.lora_cache.gu_aug_cols)
        assert arena.gated_aug.shape == (15, binding.n_q_heads * binding.head_dim + binding.lora_cache.o_aug_cols)
        assert arena.y_down.shape == (15, hidden)


def test_centered_rmsnorm_bwd_fused_dy_add_and_disjoint_swiglu_expand():
    torch.manual_seed(91)
    x = torch.randn(17, 64, dtype=torch.bfloat16)
    w = torch.randn(64, dtype=torch.bfloat16) * 0.1
    y_ref, rstd = centered_rmsnorm_fwd(x, w, 1e-6)
    y_drop_out = torch.empty_like(x)
    y_dual, rstd_dual = centered_rmsnorm_fwd(x, w, 1e-6, drop_out=y_drop_out, drop_p=0.05, drop_seed=321)
    assert torch.equal(y_dual, y_ref) and torch.equal(rstd_dual, rstd)
    assert torch.equal(y_drop_out, stateless_dropout(y_ref, 0.05, 321))
    dy = torch.randn_like(x)
    dy_add = torch.randn_like(x) * 0.2
    res_add = torch.randn_like(x)
    dy_ref = dy.clone()
    stateless_dropout_add_(dy_ref, dy_add, 0.05, 777)
    dx_ref = centered_rmsnorm_bwd_dx(dy_ref, x, w, rstd, add_to=res_add)
    dx_fus = centered_rmsnorm_bwd_dx(
        dy, x, w, rstd, add_to=res_add, dy_add=dy_add, dy_add_drop_p=0.05, dy_add_seed=777
    )
    assert torch.equal(dx_fus, dx_ref)

    for rows in (1, 3, 64, 65, 129):
        gu = torch.randn(rows, 32, dtype=torch.bfloat16)
        dy_in = torch.randn(rows, 16, dtype=torch.bfloat16)
        packed = torch.empty((rows, 32), dtype=torch.bfloat16)
        packed.view(-1)[: rows * 16].copy_(dy_in.view(-1))
        expand_swiglu_derivative_(gu, packed, tile_rows=64)
        g = gu[:, :16].float()
        u = gu[:, 16:].float()
        sig = torch.sigmoid(g)
        ref_dg = (dy_in.float() * u * sig * (1.0 + g * (1.0 - sig))).to(torch.bfloat16)
        ref_du = (dy_in.float() * g * sig).to(torch.bfloat16)
        torch.testing.assert_close(packed[:, :16], ref_dg, atol=0, rtol=0)
        torch.testing.assert_close(packed[:, 16:], ref_du, atol=0, rtol=0)


def test_stateless_dropout_strided_out_preserves_padding_sentinel():
    torch.manual_seed(5)
    x = torch.randn(4, 16)
    buf = torch.full((4, 17), 999.0)
    out = stateless_dropout(x, 0.1, 7, base_row=3, out=buf[:, :16])
    ref = stateless_dropout(x, 0.1, 7, base_row=3)
    torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0)
    assert torch.all(buf[:, 16] == 999.0)


def test_three_level_pareto_x_mid_and_b_gu_scaled_view():
    layer_types = ["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(52)]
    kwargs = {
        "tokens": 16384,
        "hidden_size": 6656,
        "q_dim": 4096,
        "kv_dim": 256,
        "inter_dim": 19968,
        "n_q_heads": 32,
        "element_size": 2,
        "lora_rank": 64,
    }
    avail = int(114.9 * 1024**3)
    tiers_exact = resolve_layer_tiers(52, layer_types, available_bytes=avail, **kwargs)
    assert any(t != TIER_FULL_SAVE for t in tiers_exact)

    inv_all = frozenset(range(51))
    tiers_inv = resolve_layer_tiers(
        52, layer_types, available_bytes=avail, invertible_post_mlp=inv_all, swa_fa_recompute=False, **kwargs
    )
    assert all(t == TIER_FULL_SAVE for t in tiers_inv)
    used_inv = used_tier_bytes(tiers_inv, layer_types, invertible_post_mlp=inv_all, swa_fa_recompute=False, **kwargs)
    assert used_inv < avail

    x_mid_flags = resolve_x_mid_retention(
        tiers_inv,
        available_bytes=avail,
        layer_types=layer_types,
        invertible_post_mlp=inv_all,
        swa_fa_recompute=False,
        **kwargs,
    )
    assert sum(x_mid_flags) >= 40

    inter, hidden, r = 12, 8, 4
    w_aug = torch.zeros(2 * inter, hidden + 2 * r)
    b_g = torch.randn(inter, r)
    b_u = torch.randn(inter, r)
    s_g, s_u = 2.0, 1.5
    w_aug[:inter, hidden : hidden + r].copy_(b_g * s_g)
    w_aug[inter:, hidden + r :].copy_(b_u * s_u)
    rs = w_aug.stride(0)
    view = w_aug.as_strided((2, inter, r), (inter * rs + r, rs, 1), storage_offset=w_aug.storage_offset() + hidden)
    torch.testing.assert_close(view, torch.stack((b_g * s_g, b_u * s_u), dim=0), atol=0.0, rtol=0.0)


def test_dual_output_post_norm_res_pre_norm_and_arena_h2_drop_layout():
    torch.manual_seed(7)
    res = torch.randn(16, 64, dtype=torch.bfloat16)
    y = torch.randn(16, 64, dtype=torch.bfloat16)
    w_post = torch.randn(64, dtype=torch.bfloat16) * 0.1
    w_pre = torch.randn(64, dtype=torch.bfloat16) * 0.1
    x_ref, h_ref, r1_ref, r2_ref = fused_post_norm_res_pre_norm_fwd(res, y, w_post, 1e-6, w_pre, 1e-6)
    drop_ref = stateless_dropout(h_ref, 0.05, 137)

    drop_out = torch.empty_like(h_ref)
    x_dual, h_dual, r1_dual, r2_dual = fused_post_norm_res_pre_norm_fwd(
        res, y, w_post, 1e-6, w_pre, 1e-6, h_next_drop_out=drop_out, drop_p=0.05, drop_seed=137
    )
    torch.testing.assert_close(x_dual, x_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(h_dual, h_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(r1_dual, r1_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(r2_dual, r2_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(drop_out, drop_ref, atol=0.0, rtol=0.0)

    # Verify h2_drop_full sits strictly past sw_buf[:mlp_tile] at 16k-equivalent geometry (inter == 3 * hidden),
    # and o_drop_buf is disjoint from gated_aug when W_o_aug and W_gu_aug borders are active.
    arena = muse_glimmer._ForwardTransientArena(
        tokens=16,
        hidden=8,
        q_cols=6,
        qkvg_cols=16,
        inter=24,
        sw_rows=16,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        gu_aug_cols=4,
        o_aug_cols=2,
    )
    assert arena.h2_drop_full is not None and arena.h2_drop_full.shape == (16, 8)
    sw_tile_end = arena.sw_buf.storage_offset() + 8 * 24
    assert arena.h2_drop_full.storage_offset() >= sw_tile_end
    assert arena.o_drop_buf is not None and arena.o_drop_buf.shape == (16, 6)
    assert arena.o_drop_buf.storage_offset() >= arena.gated_aug.storage_offset() + arena.gated_aug.numel()


def test_strided_sandwich_bwd_and_dual_h2_drop_with_w_aug():
    torch.manual_seed(17)
    rows, hidden, pad = 12, 64, 16
    dh2_aug = torch.randn(rows, hidden + pad, dtype=torch.bfloat16)
    dh2_strided = dh2_aug[:, :hidden]
    assert not dh2_strided.is_contiguous()
    dx_res = torch.randn(rows, hidden, dtype=torch.bfloat16)
    x_mid = torch.randn(rows, hidden, dtype=torch.bfloat16)
    y_o = torch.randn(rows, hidden, dtype=torch.bfloat16)
    w_pre = torch.randn(hidden, dtype=torch.bfloat16) * 0.1
    w_post = torch.randn(hidden, dtype=torch.bfloat16) * 0.1
    rstd_pre = torch.rand(rows, dtype=torch.float32) + 0.5
    rstd_post = torch.rand(rows, dtype=torch.float32) + 0.5
    dx_ref, dyo_ref = muse_glimmer.fused_sandwich_bwd(
        dh2_strided.contiguous(), dx_res, x_mid, y_o, w_pre, rstd_pre, w_post, rstd_post
    )
    dx_str, dyo_str = muse_glimmer.fused_sandwich_bwd(
        dh2_strided, dx_res, x_mid, y_o, w_pre, rstd_pre, w_post, rstd_post
    )
    torch.testing.assert_close(dx_str, dx_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(dyo_str, dyo_ref, atol=0.0, rtol=0.0)


def test_interlayer_forward_sandwich_and_save_tier1_lora_h_false(monkeypatch):
    monkeypatch.setattr(muse_glimmer, "_force_w_aug_override", True)
    ref_model = _build_peft_tiny_model(lora_dropout=0.25)
    fus_model = copy.deepcopy(ref_model)
    ref_layers = ref_model.base_model.model.model.language_model.layers
    fus_layers = fus_model.base_model.model.model.language_model.layers
    hidden = ref_model.config.text_config.hidden_size
    seq_len = 16
    pos_ids = torch.arange(seq_len).unsqueeze(0)
    seeds = [(11, 11, 11, 23, 31, 31, 41), (13, 13, 13, 29, 37, 37, 43)]

    torch.manual_seed(77)
    xr = torch.randn(1, seq_len, hidden, requires_grad=True)
    xf = xr.detach().clone().requires_grad_(True)
    pos_emb = ref_model.base_model.model.model.language_model.rotary_emb(xr, pos_ids)

    hr = xr
    for idx, layer in enumerate(ref_layers[:2]):
        hr = _eager_layer_with_stateless_dropout(layer, hr, pos_emb, _reference_attn_callable, 0.25, seeds[idx])

    bindings = [muse_glimmer._bind_layer(layer, torch.float32) for layer in fus_layers[:2]]
    assert all(b is not None for b in bindings)
    muse_glimmer._sync_lora_caches(b.lora_cache for b in bindings)
    b0 = bindings[0]
    q_cols = b0.n_q_heads * b0.head_dim
    k_cols = b0.n_kv_heads * b0.head_dim
    arena = muse_glimmer._ForwardTransientArena(
        tokens=seq_len,
        hidden=hidden,
        q_cols=q_cols,
        qkvg_cols=2 * q_cols + 2 * k_cols,
        inter=b0.inter_dim,
        sw_rows=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
        gu_aug_cols=b0.lora_cache.gu_aug_cols,
        o_aug_cols=b0.lora_cache.o_aug_cols,
    )
    hf = xf
    for idx, b in enumerate(bindings):
        nb = bindings[idx + 1] if idx + 1 < len(bindings) else None
        ns = seeds[idx + 1] if idx + 1 < len(bindings) else None
        next_in = (nb.w_in, nb.eps_in, ns[0], nb.drop_qkv, True) if nb is not None else None
        hf = muse_glimmer._MuseGlimmerFusedLayerFn.apply(
            hf,
            b.lora_q.a,
            b.lora_q.b,
            b.lora_k.a,
            b.lora_k.b,
            b.lora_v.a,
            b.lora_v.b,
            b.lora_o.a,
            b.lora_o.b,
            b.lora_g.a,
            b.lora_g.b,
            b.lora_u.a,
            b.lora_u.b,
            b.lora_d.a,
            b.lora_d.b,
            pos_emb[0],
            pos_emb[1],
            b,
            _reference_attn_callable,
            TIER_ATTN_KEPT_DOWN_EXEMPT,
            8,
            seeds[idx],
            None,
            idx,
            False,
            idx == 0,
            arena,
            False,
            (),
            False,
            False,
            next_in,
        )
    assert arena.prefetched_h1 is None
    # Verify real-ratio 32k arena (inter == 3*hidden, sw_rows == tokens//4) drops disjoint y_down bloat,
    # and 16k-ratio arena (sw_rows == tokens) exposes disjoint h1_drop for inter-layer dual-output fusion.
    arena_32k_ratio = muse_glimmer._ForwardTransientArena(
        tokens=32,
        hidden=64,
        q_cols=40,
        qkvg_cols=84,
        inter=192,
        sw_rows=8,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        gu_aug_cols=8,
        o_aug_cols=4,
    )
    assert not arena_32k_ratio.y_down_disjoint
    arena_16k_ratio = muse_glimmer._ForwardTransientArena(
        tokens=16,
        hidden=64,
        q_cols=40,
        qkvg_cols=84,
        inter=192,
        sw_rows=16,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        gu_aug_cols=8,
        o_aug_cols=4,
    )
    assert not arena_16k_ratio.y_down_disjoint and arena_16k_ratio.h1_drop_disjoint_from_ydown
    torch.testing.assert_close(hf, hr, atol=1e-4, rtol=1e-4)
    go = torch.randn_like(hr)
    hr.backward(go)
    hf.backward(go)
    torch.testing.assert_close(xf.grad, xr.grad, atol=2e-4, rtol=2e-4)
    for (nr, pr), (nf, pf) in zip(ref_layers[:2].named_parameters(), fus_layers[:2].named_parameters(), strict=True):
        if pr.requires_grad:
            torch.testing.assert_close(pf.grad, pr.grad, atol=5e-4, rtol=5e-4, msg=lambda m: f"{nf}: {m}")

    # Verify save_tier1_lora_h=False reduces Tier-1 cost by exact 3 * bytes_r per layer.
    t_with = muse_glimmer.used_tier_bytes(
        [TIER_ATTN_KEPT_DOWN_EXEMPT] * 4,
        ["sliding_attention"] * 4,
        tokens=1024,
        hidden_size=64,
        q_dim=64,
        kv_dim=16,
        inter_dim=128,
        n_q_heads=4,
        element_size=2,
        lora_rank=16,
        save_tier1_lora_h=True,
    )
    t_without = muse_glimmer.used_tier_bytes(
        [TIER_ATTN_KEPT_DOWN_EXEMPT] * 4,
        ["sliding_attention"] * 4,
        tokens=1024,
        hidden_size=64,
        q_dim=64,
        kv_dim=16,
        inter_dim=128,
        n_q_heads=4,
        element_size=2,
        lora_rank=16,
        save_tier1_lora_h=False,
    )
    assert t_with - t_without == 4 * 3 * 1024 * 16 * 2


def test_strided_stateless_dropout_add_parity():
    torch.manual_seed(99)
    rows, width, pad = 16, 64, 16
    base = torch.randn(rows, width, dtype=torch.bfloat16)
    src = torch.randn(rows, width, dtype=torch.bfloat16)
    for base_row in (0, 7):
        for p in (0.0, 0.05):
            dst_c = base.clone()
            dst_s_buf = torch.randn(rows, width + pad, dtype=torch.bfloat16)
            dst_s_buf[:, :width].copy_(base)
            sentinel = dst_s_buf[:, width:].clone()
            stateless_dropout_add_(dst_c, src, p, 42, base_row=base_row)
            stateless_dropout_add_(dst_s_buf[:, :width], src, p, 42, base_row=base_row)
            torch.testing.assert_close(dst_s_buf[:, :width], dst_c, atol=0.0, rtol=0.0)
            torch.testing.assert_close(dst_s_buf[:, width:], sentinel, atol=0.0, rtol=0.0)


def test_inplace_backward_dual_output_h1_and_h2_drop_parity():
    torch.manual_seed(123)
    rows, hidden, pad = 12, 64, 16
    x = torch.randn(rows, hidden, dtype=torch.bfloat16)
    y = torch.randn(rows, hidden, dtype=torch.bfloat16)
    dy = torch.randn(rows, hidden, dtype=torch.bfloat16)
    da = torch.randn(rows, hidden, dtype=torch.bfloat16)
    add_t = torch.randn(rows, hidden, dtype=torch.bfloat16)
    w1 = torch.randn(hidden, dtype=torch.bfloat16) * 0.1
    w2 = torch.randn(hidden, dtype=torch.bfloat16) * 0.1
    r1 = torch.rand(rows, dtype=torch.float32) + 0.5
    r2 = torch.rand(rows, dtype=torch.float32) + 0.5

    # H1: centered_rmsnorm_bwd_dx emitting h1_drop in-place over dy_add
    h1_ref = muse_glimmer.centered_rmsnorm_recompute(x, w1, r1, drop_p=0.05, drop_seed=55)
    dx_ref = muse_glimmer.centered_rmsnorm_bwd_dx(
        dy, x, w1, r1, add_to=add_t, dy_add=da, dy_add_drop_p=0.05, dy_add_seed=55
    )
    da_ip = da.clone()
    dx_ip = muse_glimmer.centered_rmsnorm_bwd_dx(
        dy, x, w1, r1, add_to=add_t, dy_add=da_ip, dy_add_drop_p=0.05, dy_add_seed=55, h_drop_out=da_ip
    )
    torch.testing.assert_close(dx_ip, dx_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(da_ip, h1_ref, atol=0.0, rtol=0.0)

    # H2: fused_sandwich_bwd emitting h2_drop in-place over strided dh2 while preserving border sentinel
    dh2_aug = torch.randn(rows, hidden + pad, dtype=torch.bfloat16)
    dh2_aug[:, :hidden].copy_(dy)
    sentinel = dh2_aug[:, hidden:].clone()
    dxm_ref, dyo_ref = muse_glimmer.fused_sandwich_bwd(dy, add_t, x, y, w1, r1, w2, r2)
    dxm_ip, dyo_ip = muse_glimmer.fused_sandwich_bwd(
        dh2_aug[:, :hidden], add_t, x, y, w1, r1, w2, r2, h_pre_drop_out=dh2_aug[:, :hidden], drop_p=0.05, drop_seed=55
    )
    torch.testing.assert_close(dxm_ip, dxm_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(dyo_ip, dyo_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(dh2_aug[:, :hidden], h1_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(dh2_aug[:, hidden:], sentinel, atol=0.0, rtol=0.0)


def test_forward_transient_arena_interval_disjointness_across_geometries():
    """Verify non-overlapping slab element spans for every simultaneously live buffer pair across 1k-32k layouts."""

    def _span(tensor: torch.Tensor) -> tuple[int, int]:
        start = tensor.storage_offset()
        max_off = sum((s - 1) * st for s, st in zip(tensor.shape, tensor.stride(), strict=True))
        return start, start + max_off + 1

    def _disjoint(a: torch.Tensor, b: torch.Tensor) -> bool:
        a0, a1 = _span(a)
        b0, b1 = _span(b)
        return a1 <= b0 or b1 <= a0

    # Exact Muse-Glimmer proportions scaled 1/64 in width and 1/64 in token count (H=104, Q=64, QKVG=136, I=312, r=2).
    hidden, q_cols, qkvg_cols, inter = 104, 64, 136, 312
    cases = [
        (16, 16, 0, 0),  # 1k untiled Hopper
        (64, 64, 4, 2),  # 4k untiled Blackwell W_aug
        (256, 128, 4, 2),  # 16k tiled Blackwell W_aug (mlp_tile=128)
        (512, 128, 4, 2),  # 32k tiled Blackwell W_aug (host-first (0,1,3,2) requires disjoint y_down!)
        (512, 128, 0, 0),  # 32k tiled Hopper non-augmented
    ]
    for tokens, sw_rows, gu_aug, o_aug in cases:
        arena = muse_glimmer._ForwardTransientArena(
            tokens=tokens,
            hidden=hidden,
            q_cols=q_cols,
            qkvg_cols=qkvg_cols,
            inter=inter,
            sw_rows=sw_rows,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            gu_aug_cols=gu_aug,
            o_aug_cols=o_aug,
        )
        # Attention phase: h1, qkvg, and optional h1_drop are simultaneously live; gated_aug never overlaps qkvg.
        assert _disjoint(arena.h1, arena.qkvg)
        if arena.h1_drop is not None:
            assert _disjoint(arena.h1, arena.h1_drop)
            assert _disjoint(arena.qkvg, arena.h1_drop)
        assert _disjoint(arena.qkvg, arena.gated_aug)
        if arena.o_drop_buf is not None:
            assert _disjoint(arena.o_drop_buf, arena.gated_aug)
            if arena.o_drop_disjoint_from_qkvg:
                assert _disjoint(arena.o_drop_buf, arena.h1)
                assert _disjoint(arena.o_drop_buf, arena.qkvg)
            if arena.o_drop_disjoint_from_gate:
                gate_view = arena.qkvg[:, qkvg_cols - q_cols :]
                for r in range(tokens):
                    assert _disjoint(arena.o_drop_buf[r], gate_view[r])
                if o_aug == 0:
                    q_alias = muse_glimmer._alloc_fp8_q_buf(
                        tokens,
                        q_cols,
                        torch.device("cpu"),
                        alias_buf=arena.gated_attn,
                        forbidden=(gate_view, arena.o_drop_buf),
                    )
                    assert q_alias.data_ptr() == arena.gated_attn.data_ptr()
        if tokens == 512 and sw_rows == 128 and gu_aug == 0 and o_aug == 0:
            assert arena.o_drop_disjoint_from_gate and not arena.o_drop_disjoint_from_qkvg
        # MLP phase: x_mid, h2_aug, sw_buf are pairwise disjoint.
        assert _disjoint(arena.x_mid, arena.h2_aug)
        assert _disjoint(arena.x_mid, arena.sw_buf)
        assert _disjoint(arena.h2_aug, arena.sw_buf)
        assert _disjoint(arena.y_down, arena.x_mid)
        assert _disjoint(arena.y_down, arena.sw_buf)
        # Tiled W_aug: disjoint y_down is unconditionally safe; aliased y_down must stay strictly behind unread
        # h2_aug tiles in monotonic (0, 1, ...) order (out-of-order schedules skip arena.y_down via is_monotonic_tiles).
        if gu_aug > 0 and tokens > sw_rows:
            if arena.y_down_disjoint:
                assert _disjoint(arena.y_down, arena.h2_aug)
                if arena.h2_drop_tiled is not None:
                    assert _disjoint(arena.h2_drop_tiled, arena.y_down)
            else:
                for t1 in range(sw_rows, tokens, sw_rows):
                    assert _disjoint(arena.y_down[:t1], arena.h2_aug[t1:])
        # Dual-output h2_drop_full sits strictly inside sw_buf and never overlaps x_mid or h2_aug.
        if arena.h2_drop_full is not None:
            assert _disjoint(arena.h2_drop_full, arena.x_mid)
            assert _disjoint(arena.h2_drop_full, arena.h2_aug)


def test_fused_attn_sigmoid_gate_fwd_dual_drop_parity():
    torch.manual_seed(31)
    attn = torch.randn(16, 64, dtype=torch.bfloat16)
    qkvg = torch.randn(16, 136, dtype=torch.bfloat16)
    gate_view = qkvg[:, 72:]
    gated_ref, gate_save_ref = muse_glimmer.fused_attn_sigmoid_gate_fwd(attn, gate_view, save_gate=True)
    drop_ref = stateless_dropout(gated_ref, 0.05, 777)

    gated_aug = torch.empty((16, 72), dtype=torch.bfloat16)
    drop_out = torch.empty((16, 64), dtype=torch.bfloat16)
    gated_dual, gate_save_dual = muse_glimmer.fused_attn_sigmoid_gate_fwd(
        attn, gate_view, save_gate=True, gated_out=gated_aug[:, :64], drop_out=drop_out, drop_p=0.05, drop_seed=777
    )
    assert torch.equal(gated_dual, gated_ref)
    assert torch.equal(gate_save_dual, gate_save_ref)
    assert torch.equal(drop_out, drop_ref)


def test_recompute_write_x_mid_false_and_tiled_inplace_d_h2_parity():
    torch.manual_seed(43)
    res = torch.randn(16, 64, dtype=torch.bfloat16)
    y = torch.randn(16, 64, dtype=torch.bfloat16)
    w_post = torch.randn(64, dtype=torch.bfloat16) * 0.1
    w_pre = torch.randn(64, dtype=torch.bfloat16) * 0.1
    x_mid_ref, h_next_ref, r_post, r_pre = muse_glimmer.fused_post_norm_res_pre_norm_fwd(
        res, y, w_post, 1e-8, w_pre, 1e-5, write_x_mid=True
    )
    x_none, h_only = muse_glimmer.fused_post_norm_res_pre_norm_recompute(
        res, y, w_post, r_post, w_pre, r_pre, write_x_mid=False, write_h_next=True
    )
    x_only, h_none = muse_glimmer.fused_post_norm_res_pre_norm_recompute(
        res, y, w_post, r_post, w_pre, r_pre, write_x_mid=True, write_h_next=False
    )
    assert x_none is None and h_none is None
    assert torch.equal(h_only, h_next_ref)
    assert torch.equal(x_only, x_mid_ref)


@pytest.mark.parametrize("offload", [False, True], ids=["resident", "shadow"])
@pytest.mark.parametrize(
    "update", ["inplace", "norm_load", "assign_norm", "norm_and_gate", "assign_gate", "assign_up"]
)
@torch.no_grad()
def test_nvfp4_smoothquant_pack_tracks_norm_and_projection(monkeypatch, offload, update):
    # Use the native packer's eager CPU implementation for both directions. Only the FP8
    # attention packs are placeholders; they trigger the ordinary BF16 shadow lifecycle.
    nvfp4_adjoint.clear_nvfp4_bwd_cache()
    monkeypatch.setattr(nvfp4_adjoint, "supports_nvfp4_adjoint", lambda device: True)
    real_mse = nvfp4_adjoint.pack_nvfp4_weight_mse

    def cpu_mse(*args, **kwargs):
        with monkeypatch.context() as cpu:
            cpu.setattr(nvfp4_adjoint, "supports_nvfp4_adjoint", lambda device: False)
            return real_mse(*args, **kwargs)

    monkeypatch.setattr(nvfp4_adjoint, "pack_nvfp4_weight_mse", cpu_mse)
    monkeypatch.setattr(muse_glimmer, "frozen_fp8_backend", lambda device: "mxfp8")
    monkeypatch.setattr(muse_glimmer, "pack_frozen_weight_fp8", lambda *args, **kwargs: object())
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "all")
    monkeypatch.setenv("HALO_NVFP4_FROZEN_BWD", "all")
    monkeypatch.setenv("HALO_NVFP4_FROZEN_FWD", "mlp_prefix")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8_OFFLOAD_BASE", str(int(offload)))
    layers = _build_peft_tiny_model().bfloat16().base_model.model.model.language_model.layers[:2]
    device = torch.device("cpu")

    def resolve():
        bindings = [muse_glimmer._bind_layer(layer, torch.bfloat16) for layer in layers]
        return muse_glimmer._attach_frozen_fp8_packs(layers, bindings, mode="all", tokens=4096, device=device)

    layer = layers[0]
    raw = torch.cat([p.base_layer.weight for p in (layer.mlp.gate_proj, layer.mlp.up_proj)])
    first, other = resolve()
    assert resolve()[0] is first
    assert (first.w_gu.untyped_storage().nbytes() == 0) == offload
    norm = layer.pre_feedforward_layernorm.weight
    changed = norm.clone()
    changed[::2] = -1
    if update == "inplace":
        norm.copy_(changed)
    else:
        state = {"0.pre_feedforward_layernorm.weight": changed}
        if update in ("norm_and_gate", "assign_gate", "assign_up"):
            projection = "up_proj" if update == "assign_up" else "gate_proj"
            halves = raw.split(layer.mlp.gate_proj.out_features)
            weight = halves[1] if projection == "up_proj" else halves[0]
            state[f"0.mlp.{projection}.base_layer.weight"] = weight.mul_(-2).clone()
        layers.load_state_dict(state, strict=False, assign=update.startswith("assign"))

    refreshed, same = resolve()
    assert refreshed.w_pre_ff is layer.pre_feedforward_layernorm.weight
    assert same is other
    assert resolve()[0] is refreshed
    assert any(slot is other.fp8.nvfp4_gu.slot for slot, *_ in nvfp4_adjoint.snapshot_nvfp4_rings(device)[1])
    fresh_fwd = nvfp4_adjoint.pack_nvfp4_fwd_weight(raw, norm_weight=changed)
    fresh_bwd = nvfp4_adjoint.pack_nvfp4_adjoint_weight(raw)
    assert not torch.equal(first.fp8.nvfp4_fwd_gu.inv_sq, fresh_fwd.inv_sq)
    for actual, expected, fields in (
        (refreshed.fp8.nvfp4_fwd_gu, fresh_fwd, ("q_data", "scales", "global_scale", "inv_sq")),
        (refreshed.fp8.nvfp4_gu, fresh_bwd, ("q_data", "scales", "global_scale")),
    ):
        for name in fields:
            a = getattr(actual, name).reshape(-1).view(torch.uint8)
            b = getattr(expected, name).reshape(-1).view(torch.uint8)
            assert torch.equal(a, b), name
    assert refreshed.fp8.graph_token is not first.fp8.graph_token
    nvfp4_adjoint.clear_nvfp4_bwd_cache()


@pytest.mark.parametrize(
    "state_key",
    [
        "self_attn.k_proj.base_layer.weight",
        "self_attn.v_proj.base_layer.weight",
        "self_attn.gate_proj.weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
    ],
)
@torch.no_grad()
def test_bind_layer_invalidates_on_qkvg_subprojection_and_norm_assign(state_key):
    layer = _build_peft_tiny_model().bfloat16().base_model.model.model.language_model.layers[0]
    first = muse_glimmer._bind_layer(layer, torch.bfloat16)
    assert first is not None
    assert muse_glimmer._bind_layer(layer, torch.bfloat16) is first

    cur = layer.state_dict()[state_key]
    replacement = cur.mul(-2).clone()
    layer.load_state_dict({state_key: replacement}, strict=False, assign=True)
    refreshed = muse_glimmer._bind_layer(layer, torch.bfloat16)
    assert refreshed is not None and refreshed is not first
    if state_key == "input_layernorm.weight":
        assert refreshed.w_in is layer.input_layernorm.weight
    elif state_key == "post_attention_layernorm.weight":
        assert refreshed.w_post_attn is layer.post_attention_layernorm.weight
    else:
        assert muse_glimmer._packed_views_match(
            refreshed.w_qkvg,
            layer.self_attn.q_proj.base_layer.weight,
            layer.self_attn.k_proj.base_layer.weight,
            layer.self_attn.v_proj.base_layer.weight,
            layer.self_attn.gate_proj.weight,
        )


@pytest.mark.parametrize("update", ["copy", "assign", "same_address", "strided", "dtype"])
@pytest.mark.parametrize("factor", ["lora_A", "lora_B"])
def test_live_adapter_weight_rebinds_gradient_and_compute_view(factor, update):
    lm = _build_peft_tiny_model().bfloat16().get_base_model().model.language_model
    layer = lm.layers[3]
    proj = layer.self_attn.k_proj
    linear = getattr(proj, factor)["default"]
    old = linear.weight
    binding = muse_glimmer._bind_layer(layer, torch.bfloat16)
    state = muse_glimmer._WholeModelPreludeState.build(
        [layer],
        [binding],
        x_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        plan_sig=(),
        use_gu_aug=False,
        use_o_aug=False,
        fp8_key=PrecisionGraphKey(fp8_mode="off", fp8_backend=""),
        layer_weight_sig=(),
        any_drop=False,
        has_fp8_shadows=False,
    )
    _sync_lora_caches([binding.lora_cache])
    with torch.no_grad():
        if update == "copy":
            linear.load_state_dict({"weight": old + 0.125})
        elif update == "assign":
            linear.load_state_dict({"weight": old + 0.125}, assign=True)
        elif update == "same_address":
            linear.load_state_dict({"weight": old.detach()}, assign=True)
            assert linear.weight is not old and linear.weight.data_ptr() == old.data_ptr()
        elif update == "strided":
            ptr = old.data_ptr()
            old.set_(old.untyped_storage(), old.storage_offset(), old.shape, (1, old.size(0)))
            assert old.data_ptr() == ptr
        else:
            old.data = old.data.view(torch.float16)
            old.fill_(0.125)

    assert state.matches([layer], torch.bfloat16, torch.device("cpu"), (), False, False) == (update == "copy")
    active = muse_glimmer._bind_layer(layer, torch.bfloat16)
    assert (active is binding) == (update == "copy")
    assert (active.graph_token is binding.graph_token) == (update == "copy")
    _sync_lora_caches([active.lora_cache])
    reader = active.lora_cache.a_k if factor == "lora_A" else active.lora_cache.b_k
    torch.testing.assert_close(reader, linear.weight.to(torch.bfloat16), atol=0, rtol=0)
    x = torch.randn(1, 9, lm.config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    y = run_fused_decoder_layer(layer, x, None, _reference_attn_callable, TIER_FULL_SAVE)
    y.float().square().sum().backward()
    assert linear.weight.grad is not None and linear.weight.grad.count_nonzero() > 0
    if linear.weight is not old:
        assert old.grad is None
    assert muse_glimmer._bind_layer(layer, torch.bfloat16) is active


def test_sync_mxfp8_w_aug_fast_cache_rebuilds_on_scaling_change(monkeypatch):
    """Mutating LoRA scaling invalidates _mxfp8_w_aug_fast_cache and passes updated scaling into batched pack."""
    from types import SimpleNamespace  # noqa: PLC0415

    muse_glimmer._mxfp8_w_aug_plan_cache.clear()
    muse_glimmer._mxfp8_w_aug_sync_stamp.clear()
    muse_glimmer._mxfp8_w_aug_fast_cache.clear()
    packed_scalings: list[list[float]] = []

    def _fake_pack(sp, qp, sfp, ro, co, rl, sc, *, sub_rows, k_base, r_pad):
        packed_scalings.append([float(x) for x in sc.tolist()])

    monkeypatch.setattr(muse_glimmer, "batched_pack_mxfp8_lora_b", _fake_pack)
    layer = _build_peft_tiny_model().bfloat16().base_model.model.model.language_model.layers[0]
    binding = muse_glimmer._bind_layer(layer, torch.bfloat16)
    assert binding is not None
    dummy_wf = SimpleNamespace(
        k=binding.w_gu.shape[1],
        k_aug_tail=128,
        data_nt=torch.empty((8, 8), dtype=torch.uint8),
        sf_nt=torch.empty((8, 8), dtype=torch.uint8),
    )
    fp8_pack = muse_glimmer._FrozenFP8Pack(mode="all", gu=dummy_wf, mxfp8_w_aug=True)
    b1 = muse_glimmer._LayerBinding(**{**binding.__dict__, "fp8": fp8_pack})

    muse_glimmer._sync_mxfp8_w_aug_packs([b1])
    assert len(packed_scalings) == 1
    assert packed_scalings[-1] == [float(b1.lora_g.scaling), float(b1.lora_u.scaling)]

    # Unchanged state hits fast cache with zero extra launches.
    muse_glimmer._sync_mxfp8_w_aug_packs([b1])
    assert len(packed_scalings) == 1

    # Scaling mutation misses fast cache and rebuilds plan with the updated scaling.
    new_lora_g = muse_glimmer._LoraSlot(
        a=b1.lora_g.a, b=b1.lora_g.b, scaling=float(b1.lora_g.scaling) * 3.0, dropout_p=b1.lora_g.dropout_p
    )
    b2 = muse_glimmer._LayerBinding(**{**b1.__dict__, "lora_g": new_lora_g})
    muse_glimmer._sync_mxfp8_w_aug_packs([b2])
    assert len(packed_scalings) == 2
    assert packed_scalings[-1] == [float(new_lora_g.scaling), float(b2.lora_u.scaling)]


def test_sync_mxfp8_w_aug_layer_selective_when_layer0_disabled(monkeypatch):
    """Layer-selective MXFP8 W_aug packs later layers even when layer 0 has mxfp8_w_aug=False or fp8=None."""
    from types import SimpleNamespace  # noqa: PLC0415

    muse_glimmer._mxfp8_w_aug_plan_cache.clear()
    muse_glimmer._mxfp8_w_aug_sync_stamp.clear()
    muse_glimmer._mxfp8_w_aug_fast_cache.clear()
    packed_scalings: list[list[float]] = []

    def _fake_pack(sp, qp, sfp, ro, co, rl, sc, *, sub_rows, k_base, r_pad):
        packed_scalings.append([float(x) for x in sc.tolist()])

    monkeypatch.setattr(muse_glimmer, "batched_pack_mxfp8_lora_b", _fake_pack)
    layers = _build_peft_tiny_model().bfloat16().base_model.model.model.language_model.layers
    b_l0 = muse_glimmer._bind_layer(layers[0], torch.bfloat16)
    b_l1 = muse_glimmer._bind_layer(layers[1], torch.bfloat16)
    assert b_l0 is not None and b_l1 is not None
    dummy_wf = SimpleNamespace(
        k=b_l1.w_gu.shape[1],
        k_aug_tail=128,
        data_nt=torch.empty((8, 8), dtype=torch.uint8),
        sf_nt=torch.empty((8, 8), dtype=torch.uint8),
    )
    b0_off = muse_glimmer._LayerBinding(
        **{**b_l0.__dict__, "fp8": muse_glimmer._FrozenFP8Pack(mode="all", mxfp8_w_aug=False)}
    )
    b0_none = muse_glimmer._LayerBinding(**{**b_l0.__dict__, "fp8": None})
    b1_on = muse_glimmer._LayerBinding(
        **{**b_l1.__dict__, "fp8": muse_glimmer._FrozenFP8Pack(mode="all", gu=dummy_wf, mxfp8_w_aug=True)}
    )

    muse_glimmer._sync_mxfp8_w_aug_packs([b0_off, b1_on])
    assert len(packed_scalings) == 1
    assert packed_scalings[-1] == [float(b1_on.lora_g.scaling), float(b1_on.lora_u.scaling)]

    # Repeat call hits fast cache with zero extra launches.
    muse_glimmer._sync_mxfp8_w_aug_packs([b0_off, b1_on])
    assert len(packed_scalings) == 1

    # Also handles b0.fp8=None cleanly without short-circuiting or crashing on pack_gen.
    muse_glimmer._mxfp8_w_aug_sync_stamp.clear()
    muse_glimmer._sync_mxfp8_w_aug_packs([b0_none, b1_on])
    assert len(packed_scalings) == 2
    assert packed_scalings[-1] == [float(b1_on.lora_g.scaling), float(b1_on.lora_u.scaling)]
    muse_glimmer._sync_mxfp8_w_aug_packs([b0_none, b1_on])
    assert len(packed_scalings) == 2


def test_cpu_shadow_offload_serves_state_dict_zero_restore_and_lifecycle():
    layer = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    w_orig = layer.weight.detach().clone()

    class _DummyBinding:
        def __init__(self, w: torch.Tensor) -> None:
            self.w_qkvg = self.w_o = self.w_gu = self.w_down = w

    binding = _DummyBinding(layer.weight)
    setattr(layer, muse_glimmer._FP8_PACK_ATTR, ("dummy_key", "dummy_pack"))
    assert muse_glimmer._offload_layer_bf16_shadow(layer, binding) is True
    assert layer.weight.untyped_storage().nbytes() == 0
    # Second call must report False so callers never trigger repeated empty_cache() flushes per step.
    assert muse_glimmer._offload_layer_bf16_shadow(layer, binding) is False

    # Ordinary state_dict() must serve exact CPU shadow views with zero storage restoration and keep cached packs hot.
    sd = layer.state_dict()
    assert layer.weight.untyped_storage().nbytes() == 0
    assert getattr(layer, muse_glimmer._FP8_PACK_ATTR, None) == ("dummy_key", "dummy_pack")
    assert torch.equal(sd["weight"], w_orig)

    # state_dict(keep_vars=True) must release cached lowp packs before regrowing BF16 storage.
    sd_kv = layer.state_dict(keep_vars=True)
    assert layer.weight.untyped_storage().nbytes() > 0
    assert getattr(layer, muse_glimmer._FP8_PACK_ATTR, None) is None
    assert isinstance(sd_kv["weight"], torch.nn.Parameter)
    assert torch.equal(sd_kv["weight"].detach(), w_orig)

    # Re-offload and verify load_state_dict() restores storage before copying.
    assert muse_glimmer._offload_layer_bf16_shadow(layer, binding) is True
    assert layer.weight.untyped_storage().nbytes() == 0
    w_new = w_orig + 1.0
    layer.load_state_dict({"weight": w_new})
    assert layer.weight.untyped_storage().nbytes() > 0
    assert torch.equal(layer.weight.detach(), w_new)


def test_bf16_shadow_peft_save_zero_restore_and_direct_merge(tmp_path):
    from peft.utils import get_peft_model_state_dict  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    model = _build_peft_tiny_model().to(torch.bfloat16)
    ref_dir = tmp_path / "ref_adapter"
    model.save_pretrained(ref_dir)
    ref_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ref_adapter = load_file(str(ref_dir / "adapter_model.safetensors"))

    lm = model.base_model.model.model.language_model
    offloaded_layers = []
    for layer in lm.layers:
        binding = muse_glimmer._bind_layer(layer, torch.bfloat16)
        assert binding is not None
        setattr(layer, muse_glimmer._FP8_PACK_ATTR, ("dummy_key", "dummy_pack"))
        assert muse_glimmer._offload_layer_bf16_shadow(layer, binding) is True
        offloaded_layers.append((layer, binding))

    def _frozen_bytes() -> int:
        total = 0
        seen: set[int] = set()
        for _, b in offloaded_layers:
            for w in (b.w_qkvg, b.w_o, b.w_gu, b.w_down):
                st = w.untyped_storage()
                if st._cdata not in seen:
                    seen.add(st._cdata)
                    total += st.nbytes()
        return total

    assert _frozen_bytes() == 0

    # Ordinary PEFT adapter selection and safetensors export must restore 0 frozen bytes and match bit-for-bit.
    peft_sd = get_peft_model_state_dict(model)
    assert _frozen_bytes() == 0
    cand_dir = tmp_path / "cand_adapter"
    model.save_pretrained(cand_dir)
    assert _frozen_bytes() == 0
    assert all(
        getattr(layer, muse_glimmer._FP8_PACK_ATTR, None) == ("dummy_key", "dummy_pack")
        for layer, _ in offloaded_layers
    )
    cand_adapter = load_file(str(cand_dir / "adapter_model.safetensors"))
    assert set(cand_adapter) == set(ref_adapter) == set(peft_sd)
    for k in ref_adapter:
        assert torch.equal(cand_adapter[k], ref_adapter[k])

    # Adapter-only load_state_dict(strict=False) must also restore 0 frozen bytes and keep packs hot.
    model.load_state_dict(peft_sd, strict=False)
    assert _frozen_bytes() == 0
    assert all(
        getattr(layer, muse_glimmer._FP8_PACK_ATTR, None) == ("dummy_key", "dummy_pack")
        for layer, _ in offloaded_layers
    )

    # Full model.state_dict() must also restore 0 bytes while matching every base and adapter tensor bit-for-bit.
    full_sd = model.state_dict()
    assert _frozen_bytes() == 0
    assert set(full_sd) == set(ref_sd)
    for k in ref_sd:
        assert torch.equal(full_sd[k], ref_sd[k])

    # Direct merge_adapter() without prior restore must restore peak-safely (clearing FP8 pack first) and match ref.
    model.merge_adapter()
    assert _frozen_bytes() > 0
    assert all(getattr(layer, muse_glimmer._FP8_PACK_ATTR, None) is None for layer, _ in offloaded_layers)
    model.unmerge_adapter()
    post_sd = model.state_dict()
    for k in ref_sd:
        assert torch.allclose(post_sd[k].float(), ref_sd[k].float(), atol=5e-2, rtol=5e-2)


def test_alloc_rowfp8_buf_zero_byte_arena_aliasing_and_overlap_guard():
    """Verify zero-byte arena FP8 aliasing fires when disjoint and rejects overlapping slabs (e.g. h1 vs x_mid)."""
    tokens, hidden, q_cols, qkvg_cols, inter = 64, 104, 64, 136, 312
    arena = muse_glimmer._ForwardTransientArena(
        tokens=tokens,
        hidden=hidden,
        q_cols=q_cols,
        qkvg_cols=qkvg_cols,
        inter=inter,
        sw_rows=tokens,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    # Disjoint slots alias directly into the BF16 arena storage with zero extra allocation.
    q_o, s_o = muse_glimmer._alloc_rowfp8_buf(
        tokens, q_cols, torch.device("cpu"), alias_buf=arena.gated_attn, forbidden=(arena.qkvg, arena.o_drop_buf)
    )
    assert q_o.shape == (tokens, q_cols) and q_o.dtype == torch.float8_e4m3fn and s_o.shape == (tokens, 1)
    assert q_o.data_ptr() == arena.gated_attn.data_ptr()

    q_h2, _ = muse_glimmer._alloc_rowfp8_buf(
        tokens, hidden, torch.device("cpu"), alias_buf=arena.h2, forbidden=(arena.x_mid, arena.h2_drop_full)
    )
    assert q_h2.data_ptr() == arena.h2.data_ptr()

    # Fresh x_mid (save_x_mid=True) allows zero-byte aliasing of h1; arena.x_mid (save_x_mid=False) MUST reject it.
    x_mid_fresh = torch.empty((tokens, hidden), dtype=torch.bfloat16)
    q_h1_ok, _ = muse_glimmer._alloc_rowfp8_buf(
        tokens,
        hidden,
        torch.device("cpu"),
        alias_buf=arena.h1,
        forbidden=(x_mid_fresh, arena.y_down, arena.h1_drop, arena.qkvg),
    )
    assert q_h1_ok.data_ptr() == arena.h1.data_ptr()

    q_h1_safe, _ = muse_glimmer._alloc_rowfp8_buf(
        tokens,
        hidden,
        torch.device("cpu"),
        alias_buf=arena.h1,
        forbidden=(arena.x_mid, arena.y_down, arena.h1_drop, arena.qkvg),
    )
    assert q_h1_safe.data_ptr() != arena.h1.data_ptr()
    assert not muse_glimmer._tensors_overlap(q_h1_safe, arena.x_mid)


def test_producer_fp8_fallback_rejects_cpu_unsupported():
    """Verify CPU fallback raises ValueError instead of leaving producer row_fp8_out uninitialized."""
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    y = torch.randn(4, 32, dtype=torch.bfloat16)
    w = torch.randn(32, dtype=torch.bfloat16)
    rstd = torch.ones(4, dtype=torch.float32)
    q = torch.empty((4, 32), dtype=torch.float8_e4m3fn)
    s = torch.empty((4, 1), dtype=torch.float32)
    with pytest.raises(ValueError, match="row_fp8_out"):
        muse_glimmer.centered_rmsnorm_bwd_dx(y, x, w, rstd, row_fp8_out=(q, s))
    with pytest.raises(ValueError, match="row_fp8_out"):
        muse_glimmer.fused_post_norm_res_pre_norm_fwd(x, y, w, 1e-6, w, 1e-6, row_fp8_out=(q, s))
    with pytest.raises(ValueError, match="row_fp8_out"):
        muse_glimmer.fused_attn_sigmoid_gate_fwd(x, y, row_fp8_out=(q, s))


def test_fused_lora_b_swiglu_quant_b128_cpu_parity():
    """Verify fused_lora_b_swiglu_quant_b128 matches explicit LoRA-B addition + fused_glu_fwd_and_quant_b128."""
    torch.manual_seed(7)
    rows, inter, rank = 20, 256, 16
    gu = torch.randn(rows, 2 * inter, dtype=torch.bfloat16)
    h_g = torch.randn(rows, rank, dtype=torch.bfloat16) * 0.1
    h_u = torch.randn(rows, rank, dtype=torch.bfloat16) * 0.1
    b_g = torch.randn(inter, rank, dtype=torch.bfloat16) * 0.05
    b_u = torch.randn(inter, rank, dtype=torch.bfloat16) * 0.05
    s_g, s_u = 1.5, 0.75

    gu_ref = gu.clone()
    gu_ref[:, :inter] = (gu_ref[:, :inter].float() + (h_g.float() @ b_g.float().t()) * s_g).to(torch.bfloat16)
    gu_ref[:, inter:] = (gu_ref[:, inter:].float() + (h_u.float() @ b_u.float().t()) * s_u).to(torch.bfloat16)
    sw_ref, packed_ref = fused_glu_fwd_and_quant_b128(gu_ref)

    gu_in = gu.clone()
    sw_got, packed_got = fused_lora_b_swiglu_quant_b128(gu_in, h_g, b_g, s_g, h_u, b_u, s_u)
    assert torch.equal(sw_got, sw_ref)
    assert torch.equal(packed_got, packed_ref)
    assert torch.equal(gu_in, gu)


def test_aug_ver_box_tracks_external_base_mutation_vs_lora_refresh():
    """Verify _sync_lora_caches fallback distinguishes normal LoRA-B border refreshes from external base mutations."""
    hidden, q_dim, kv_dim, inter, rank = 32, 32, 16, 64, 12
    layer = torch.nn.Module()
    lin_o = torch.nn.Linear(q_dim, hidden, bias=False, dtype=torch.bfloat16)
    lin_g = torch.nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
    lin_u = torch.nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
    for lin in (lin_o, lin_g, lin_u):
        lin.weight.requires_grad_(False)
    w_o, w_o_aug = _pack_frozen_group((lin_o,), augment_cols=rank)
    w_gu, w_gu_aug = _pack_frozen_group((lin_g, lin_u), augment_cols=2 * rank)
    assert w_o_aug is not None and w_gu_aug is not None

    def _slot(in_f: int, out_f: int) -> _LoraSlot:
        return _LoraSlot(
            a=torch.nn.Parameter(torch.randn(rank, in_f, dtype=torch.bfloat16)),
            b=torch.nn.Parameter(torch.randn(out_f, rank, dtype=torch.bfloat16)),
            scaling=2.0,
        )

    slots = (
        _slot(hidden, q_dim),
        _slot(hidden, kv_dim),
        _slot(hidden, kv_dim),
        _slot(q_dim, hidden),
        _slot(hidden, inter),
        _slot(hidden, inter),
        _slot(inter, hidden),
    )
    cache = _resolve_lora_cache(
        layer, slots, torch.bfloat16, w_gu_aug=w_gu_aug, w_o_aug=w_o_aug, inter_dim=inter, q_dim=q_dim
    )
    assert cache.aug_ver_box is not None
    _sync_lora_caches([cache], force_cat=True)
    assert cache.aug_ver_box[1] == 0 and cache.aug_ver_box[3] == 0
    assert int(w_o._version) == cache.aug_ver_box[0] and int(w_gu._version) == cache.aug_ver_box[2]

    # Normal LoRA-B update + refresh bumps underlying storage version without incrementing external epoch.
    with torch.no_grad():
        slots[3].b.add_(0.01)
        slots[4].b.add_(0.01)
    _sync_lora_caches([cache], force_cat=True)
    assert cache.aug_ver_box[1] == 0 and cache.aug_ver_box[3] == 0
    assert int(w_o._version) == cache.aug_ver_box[0] and int(w_gu._version) == cache.aug_ver_box[2]

    # External base mutation bumps _version outside _sync_lora_caches -> detected immediately & on next sync.
    with torch.no_grad():
        w_o.add_(0.05)
    assert int(w_o._version) != cache.aug_ver_box[0]
    _sync_lora_caches([cache], force_cat=True)
    assert cache.aug_ver_box[1] == 1 and cache.aug_ver_box[3] == 0


def test_r19_uneven_tail_keeps_mxfp8_sub_backends_without_repack(monkeypatch):
    """Rule 3(b) R19: sticky full-MXFP8 guard prevents 1k DeepGEMM thrash on uneven tails while keeping 1k fast."""
    from types import SimpleNamespace  # noqa: PLC0415

    import halo.models.families.muse_glimmer as mg_mod  # noqa: PLC0415

    monkeypatch.setattr(mg_mod, "frozen_fp8_backend_pref", lambda: "auto")
    monkeypatch.setattr(mg_mod, "frozen_fp8_deepgemm_available", lambda _dev: True)
    dev = torch.device("cpu")
    lyr = SimpleNamespace()

    # Fixed 1024x1 starts uncached -> routes o/down to DeepGEMM and stays DeepGEMM on subsequent 1024 calls.
    assert mg_mod._use_1k_deepgemm_sub_backend([lyr], backend="mxfp8", mode="all", tokens=1024, device=dev)
    dg_pack = mg_mod._FrozenFP8Pack(
        mode="all", backend="mxfp8", sub_backends=("mxfp8", "deepgemm", "mxfp8", "deepgemm")
    )
    setattr(lyr, mg_mod._FP8_PACK_ATTR, (("k",), dg_pack))
    assert mg_mod._use_1k_deepgemm_sub_backend([lyr], backend="mxfp8", mode="all", tokens=1024, device=dev)

    # Once any >1024 microbatch packs full MXFP8, uneven <=1024 tails must stay full MXFP8 (no shadow thrashing).
    mx_pack = mg_mod._FrozenFP8Pack(mode="all", backend="mxfp8", sub_backends=("mxfp8", "mxfp8", "mxfp8", "mxfp8"))
    setattr(lyr, mg_mod._FP8_PACK_ATTR, (("k2",), mx_pack))
    assert not mg_mod._use_1k_deepgemm_sub_backend([lyr], backend="mxfp8", mode="all", tokens=1024, device=dev)
    assert not mg_mod._use_1k_deepgemm_sub_backend([lyr], backend="mxfp8", mode="all", tokens=2048, device=dev)


@pytest.mark.parametrize("offload", [False, True], ids=["resident", "shadow"])
@pytest.mark.parametrize("update", ["assign_key", "swap_key_value", "transpose_query"])
@torch.no_grad()
def test_attention_pack_tracks_reassigned_projection_slices(offload, update):
    layer = _build_peft_tiny_model().bfloat16().base_model.model.model.language_model.layers[0]
    binding = muse_glimmer._bind_layer(layer, torch.bfloat16)
    attn = layer.self_attn
    q, k, v = (p.base_layer.weight for p in (attn.q_proj, attn.k_proj, attn.v_proj))
    if update == "assign_key":
        state = {"self_attn.k_proj.base_layer.weight": -k}
    elif update == "swap_key_value":
        state = {"self_attn.k_proj.base_layer.weight": v.detach(), "self_attn.v_proj.base_layer.weight": k.detach()}
    else:
        state = {"self_attn.q_proj.base_layer.weight": q.T}
    if offload:
        assert muse_glimmer._offload_layer_bf16_shadow(layer, binding)
    layer.load_state_dict(state, strict=False, assign=True)
    expected = torch.cat(
        [p.base_layer.weight for p in (attn.q_proj, attn.k_proj, attn.v_proj)] + [attn.gate_proj.weight]
    )
    actual = muse_glimmer._bind_layer(layer, torch.bfloat16)
    assert torch.equal(actual.w_qkvg, expected)
    assert muse_glimmer._bind_layer(layer, torch.bfloat16) is actual


@pytest.mark.parametrize("offload", [False, True], ids=["resident", "shadow"])
@torch.no_grad()
def test_unwrapped_query_uses_unfused_path(offload):
    layer = _build_peft_tiny_model().bfloat16().base_model.model.model.language_model.layers[0]
    binding = muse_glimmer._bind_layer(layer, torch.bfloat16)
    if offload:
        assert muse_glimmer._offload_layer_bf16_shadow(layer, binding)
    layer.self_attn.q_proj = layer.self_attn.q_proj.base_layer
    assert muse_glimmer._bind_layer(layer, torch.bfloat16) is None
    assert layer.self_attn.q_proj.weight.untyped_storage().nbytes() > 0


def test_mlp_tiled_backward_sliced_down_nvfp4_plan_contract(monkeypatch):
    """Verify 128-row-aligned sliced down_nvfp4_plan feeds exact contiguous tiles and advances ring_step once."""
    from types import SimpleNamespace  # noqa: PLC0415

    import halo.models.families.muse_glimmer as mg_mod  # noqa: PLC0415
    from halo.kernels.lowp.nvfp4_adjoint import Nvfp4DelayedPrequantPlan  # noqa: PLC0415

    torch.manual_seed(42)
    model = _build_peft_tiny_model(lora_dropout=0.05).to(torch.bfloat16)
    layer = model.base_model.model.model.language_model.layers[0]
    binding = mg_mod._bind_layer(layer, torch.bfloat16)
    assert binding is not None
    mg_mod._sync_lora_caches([binding.lora_cache], force_cat=True)
    tokens, hidden, inter = 256, binding.w_down.shape[0], binding.w_down.shape[1]
    tile = 128
    h2 = torch.randn((tokens, hidden), dtype=torch.bfloat16) * 0.25
    d_y_down = torch.randn((tokens, hidden), dtype=torch.bfloat16) * 0.25

    ref = mg_mod._mlp_tiled_backward(
        h2.clone(),
        d_y_down.clone(),
        binding,
        inter,
        tile,
        binding.lora_g.a.dtype,
        binding.lora_g.b.dtype,
        binding.lora_u.a.dtype,
        binding.lora_u.b.dtype,
        binding.lora_d.a.dtype,
        binding.lora_d.b.dtype,
        seeds_gu=(11, 11),
        seed_d=23,
        reuse_d_y_down=True,
    )

    slot = SimpleNamespace(ring_step=5)
    dummy_down = SimpleNamespace(slot=slot, n_dim=inter, n_aug_tail=0, k_aug_tail=0)
    plan = Nvfp4DelayedPrequantPlan(
        out_q=torch.arange(tokens * (hidden // 2), dtype=torch.int64)
        .remainder(251)
        .to(torch.uint8)
        .view(tokens, hidden // 2),
        out_sf=torch.zeros((tokens, max(4, hidden // 16)), dtype=torch.float8_e4m3fn),
        ring=torch.zeros((4,), dtype=torch.int32),
        s_glob_buf=torch.ones((1,), dtype=torch.float32),
        step_ptr=torch.zeros((1,), dtype=torch.int32),
        k_sf_pad=max(4, hidden // 16),
        headroom=16.0,
        advance_step=True,
    )
    seen_slices: list[tuple[tuple[int, int], tuple[int, int], bool, bool]] = []
    dyd_ref_copy = d_y_down.clone()
    cursor = [0]

    def _fake_prequant_slice(q_sl, sf_sl, s_glob, entry, *, dtype=torch.bfloat16, out=None):
        assert entry is dummy_down and s_glob is plan.s_glob_buf
        seen_slices.append((tuple(q_sl.shape), tuple(sf_sl.shape), q_sl.is_contiguous(), sf_sl.is_contiguous()))
        t0 = cursor[0]
        t1 = t0 + q_sl.shape[0]
        cursor[0] = t1
        assert torch.equal(q_sl, plan.out_q[t0:t1])
        return torch.mm(dyd_ref_copy[t0:t1], binding.w_down).to(dtype)

    monkeypatch.setattr(mg_mod, "nvfp4_frozen_prequant_mm_slice", _fake_prequant_slice)
    binding_nv = binding.__class__(
        **{**binding.__dict__, "fp8": mg_mod._FrozenFP8Pack(mode="all", nvfp4_down=dummy_down)}
    )
    cand = mg_mod._mlp_tiled_backward(
        h2.clone(),
        d_y_down.clone(),
        binding_nv,
        inter,
        tile,
        binding.lora_g.a.dtype,
        binding.lora_g.b.dtype,
        binding.lora_u.a.dtype,
        binding.lora_u.b.dtype,
        binding.lora_d.a.dtype,
        binding.lora_d.b.dtype,
        seeds_gu=(11, 11),
        seed_d=23,
        reuse_d_y_down=True,
        dyd_nvfp4_plan=plan,
    )
    assert len(seen_slices) == 2
    assert all(q_sh == (128, hidden // 2) and q_c and sf_c for q_sh, _sf_sh, q_c, sf_c in seen_slices)
    assert slot.ring_step == 6
    for r_t, c_t in zip(ref[:7], cand[:7], strict=True):
        assert torch.equal(r_t, c_t)

    cursor[0] = 0
    plan_cap = Nvfp4DelayedPrequantPlan(**{**plan.__dict__, "advance_step": False})
    mg_mod._mlp_tiled_backward(
        h2.clone(),
        d_y_down.clone(),
        binding_nv,
        inter,
        tile,
        binding.lora_g.a.dtype,
        binding.lora_g.b.dtype,
        binding.lora_u.a.dtype,
        binding.lora_u.b.dtype,
        binding.lora_d.a.dtype,
        binding.lora_d.b.dtype,
        seeds_gu=(11, 11),
        seed_d=23,
        reuse_d_y_down=True,
        dyd_nvfp4_plan=plan_cap,
    )
    assert slot.ring_step == 6


def test_whole_model_prelude_cache_invalidation_and_lora_sync_fast_path():
    """Whole-model prelude cache must match unchanged models and invalidate on structural/weight/hook/role mutations."""
    model = _build_peft_tiny_model(lora_dropout=0.05).to(torch.bfloat16)
    lm = model.base_model.model.model.language_model
    layers = list(lm.layers)
    bindings = []
    for lyr in layers:
        b, reason = muse_glimmer._bind_layer_or_reason(
            lyr, torch.bfloat16, fp8_mode_hint="off", use_gu_aug_hint=False, use_o_aug_hint=False
        )
        assert b is not None, reason
        bindings.append(b)
    lora_caches = tuple(b.lora_cache for b in bindings)
    _sync_lora_caches(lora_caches, force_cat=True)

    before_cat = lora_caches[0].a_qkv_cat.clone()
    _sync_lora_caches(lora_caches)
    assert torch.equal(lora_caches[0].a_qkv_cat, before_cat)
    with torch.no_grad():
        bindings[0].lora_q.a.add_(0.25)
    _sync_lora_caches(lora_caches)
    assert not torch.equal(lora_caches[0].a_qkv_cat, before_cat)
    assert torch.equal(lora_caches[0].a_qkv_cat[: bindings[0].lora_q.a.shape[0]], bindings[0].lora_q.a)

    plan_cpu = resolve_precision_plan(torch.device("cpu"), tokens=1024, auto_min_m=1024)
    plan_sig = muse_glimmer._build_prelude_plan_sig(
        plan_cpu, num_layers=len(layers), tokens=1024, align_safe=True, single_gpu=True
    )
    fp8_key = PrecisionGraphKey(fp8_mode="off", fp8_backend="")
    state = muse_glimmer._WholeModelPreludeState.build(
        layers,
        bindings,
        x_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        plan_sig=plan_sig,
        use_gu_aug=False,
        use_o_aug=False,
        fp8_key=fp8_key,
        layer_weight_sig=(),
        any_drop=True,
        has_fp8_shadows=False,
    )
    assert state is not None
    assert state.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)

    # 1) dtype / plan_sig (including bf16_fwd_roles flip) / aug hint mismatch
    assert not state.matches(layers, torch.float16, torch.device("cpu"), plan_sig, False, False)
    assert not state.matches(layers, torch.bfloat16, torch.device("cpu"), ("all",) + plan_sig[1:], False, False)
    sig_o_bf16 = plan_sig[:13] + (("o",),) + plan_sig[14:]
    assert not state.matches(layers, torch.bfloat16, torch.device("cpu"), sig_o_bf16, False, False)
    assert not state.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, True, False)

    # 2) forward hook registration
    h_fwd = layers[0].self_attn.register_forward_hook(lambda _m, _i, o: o)
    try:
        assert not state.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)
    finally:
        h_fwd.remove()
    assert state.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)

    # 3) adapter disable
    layers[0].self_attn.q_proj.enable_adapters(False)
    assert not state.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)
    layers[0].self_attn.q_proj.enable_adapters(True)
    assert state.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)

    # 4) LoRA scaling mutation
    ad = layers[0].self_attn.q_proj.active_adapters[0]
    orig_sc = layers[0].self_attn.q_proj.scaling[ad]
    layers[0].self_attn.q_proj.scaling[ad] = orig_sc * 2.0
    assert not state.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)
    layers[0].self_attn.q_proj.scaling[ad] = orig_sc
    assert state.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)

    # 5) dropout probability mutation
    d_mod = layers[0].self_attn.q_proj.lora_dropout[ad]
    if isinstance(d_mod, torch.nn.Dropout):
        orig_p = d_mod.p
        d_mod.p = 0.25
        assert not state.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)
        d_mod.p = orig_p
        assert state.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)

    # 6) norm weight in-place mutation
    with torch.no_grad():
        layers[-1].pre_feedforward_layernorm.weight.add_(0.0)
    assert not state.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)

    # 7) LoRA weight in-place mutation must STILL hit
    state2 = muse_glimmer._WholeModelPreludeState.build(
        layers,
        bindings,
        x_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        plan_sig=plan_sig,
        use_gu_aug=False,
        use_o_aug=False,
        fp8_key=fp8_key,
        layer_weight_sig=(),
        any_drop=True,
        has_fp8_shadows=False,
    )
    assert state2 is not None
    with torch.no_grad():
        bindings[0].lora_d.b.add_(0.1)
    assert state2.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)

    # 8) frozen base weight in-place mutation invalidates unshadowed cache
    with torch.no_grad():
        layers[0].mlp.down_proj.base_layer.weight.add_(0.0)
    assert not state2.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)

    # 9) non-q LoRA parameter requires_grad toggle and parameter swap both invalidate cache
    state3 = muse_glimmer._WholeModelPreludeState.build(
        layers,
        bindings,
        x_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        plan_sig=plan_sig,
        use_gu_aug=False,
        use_o_aug=False,
        fp8_key=fp8_key,
        layer_weight_sig=(),
        any_drop=True,
        has_fp8_shadows=False,
    )
    assert state3 is not None
    k_a = layers[0].self_attn.k_proj.lora_A[ad]
    orig_k_w = k_a.weight
    orig_k_w.requires_grad_(False)
    assert not state3.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)
    orig_k_w.requires_grad_(True)
    assert state3.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)
    k_a.weight = torch.nn.Parameter(orig_k_w.detach().clone())
    assert not state3.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)
    k_a.weight = orig_k_w
    assert state3.matches(layers, torch.bfloat16, torch.device("cpu"), plan_sig, False, False)

    # 10) Partial shadow (skip_roles={"o"}) keeps tracking resident o_proj base weight in-place mutations
    assert muse_glimmer._offload_layer_bf16_shadow(layers[0], bindings[0], skip_roles=frozenset({"o"}))
    state_part = muse_glimmer._WholeModelPreludeState.build(
        layers,
        bindings,
        x_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        plan_sig=sig_o_bf16,
        use_gu_aug=False,
        use_o_aug=False,
        fp8_key=PrecisionGraphKey(fp8_mode="all", fp8_backend="scaled_mm", bf16_fwd_roles=("o",)),
        layer_weight_sig=(),
        any_drop=True,
        has_fp8_shadows=True,
    )
    assert state_part is not None
    assert state_part.matches(layers, torch.bfloat16, torch.device("cpu"), sig_o_bf16, False, False)
    with torch.no_grad():
        layers[0].self_attn.o_proj.base_layer.weight.add_(0.0)
    assert not state_part.matches(layers, torch.bfloat16, torch.device("cpu"), sig_o_bf16, False, False)


def test_static_graph_sample_dropout_seeds_bit_exact():
    """Direct in-place seed ring sampling must match _sample_layer_dropout_seeds bit-for-bit."""
    x = torch.zeros((1, 4, 8), dtype=torch.bfloat16)
    p = torch.nn.Parameter(torch.zeros((8, 8), dtype=torch.bfloat16))
    g = StaticCompiledDecoderGraph(
        params=[p],
        x_sample=x,
        cos_sample=None,
        sin_sample=None,
        num_layers=6,
        seeds_per_layer=4,
        run_fwd_layers=lambda h, *_a: (h, []),
        run_bwd_layers=lambda dy, *_a: dy,
        overlap_mode="none",
        needs_dx_in=False,
    )
    torch.manual_seed(12345)
    seeds_ref = muse_glimmer._sample_layer_dropout_seeds(6, True)
    seeds_4_ref = torch.tensor([(s[0], s[3], s[4], s[6]) for s in seeds_ref], dtype=torch.int32)
    rng_after_ref = torch.get_rng_state()

    torch.manual_seed(12345)
    g.update_inputs(None, None, sample_dropout_seeds=True)
    rng_after_fast = torch.get_rng_state()

    assert torch.equal(g.static_seeds_dev, seeds_4_ref)
    assert torch.equal(rng_after_fast, rng_after_ref)

    g.update_inputs(None, None, sample_dropout_seeds=False)
    assert torch.equal(g.static_seeds_dev, torch.zeros((6, 4), dtype=torch.int32))


def test_mlp_tiled_backward_arm4b_tile_interleaved_producer_parity():
    """Arm 4b tile-interleaved post_ff_producer must match eager full-sequence d_y_down and respect retain_graph."""
    torch.manual_seed(77)
    model = _build_peft_tiny_model(lora_dropout=0.05).to(torch.float32)
    layer = model.base_model.model.model.language_model.layers[0]
    binding, reason = muse_glimmer._bind_layer_or_reason(
        layer, torch.float32, fp8_mode_hint="off", use_gu_aug_hint=False, use_o_aug_hint=False
    )
    assert binding is not None, reason
    _sync_lora_caches([binding.lora_cache], force_cat=True)

    tokens, hidden = 16, binding.w_in.numel()
    inter = binding.w_down.shape[1]
    tile = 8
    h2 = torch.randn((tokens, hidden), dtype=torch.float32)
    dx_out = torch.randn((tokens, hidden), dtype=torch.float32)
    x_2d = torch.randn((tokens, hidden), dtype=torch.float32)
    y_o = torch.randn((tokens, hidden), dtype=torch.float32)
    x_mid, rstd_post_attn = centered_rmsnorm_fwd(y_o, binding.w_post_attn, binding.eps_post_attn)
    x_mid = x_2d + x_mid
    y_down = torch.randn((tokens, hidden), dtype=torch.float32)
    _, rstd_post_ff = centered_rmsnorm_fwd(y_down, binding.w_post_ff, binding.eps_post_ff)
    down_state = x_mid + y_down * (1.0 + binding.w_post_ff) * rstd_post_ff.unsqueeze(-1)
    saved_h_d = torch.randn((tokens, binding.lora_d.a.shape[0]), dtype=torch.float32)
    res_src = (x_2d, y_o, binding.w_post_attn, rstd_post_attn)

    d_y_down_ref = centered_rmsnorm_bwd_dx(
        dx_out, down_state, binding.w_post_ff, rstd_post_ff, residual=None, residual_sources=res_src
    )
    for use_saved_hd in (False, True):
        ref = muse_glimmer._mlp_tiled_backward(
            h2.clone(),
            d_y_down_ref.clone(),
            binding,
            inter,
            tile,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            seeds_gu=(11, 11),
            seed_d=23,
            saved_h_d=(saved_h_d if use_saved_hd else None),
            reuse_d_y_down=False,
        )

        ds_inv = down_state.clone()
        ds_orig = down_state.clone()
        prod_box = [dx_out, ds_inv, binding.w_post_ff, rstd_post_ff, None, res_src]
        cand = muse_glimmer._mlp_tiled_backward(
            h2.clone(),
            None,
            binding,
            inter,
            tile,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            seeds_gu=(11, 11),
            seed_d=23,
            saved_h_d=(saved_h_d if use_saved_hd else None),
            reuse_d_y_down=True,
            retain_graph=False,
            post_ff_producer=prod_box,
        )
        assert prod_box == []
        assert cand[0].data_ptr() != ds_inv.data_ptr()
        assert torch.equal(ds_inv, ds_orig)
        for r_t, c_t in zip(ref[:7], cand[:7], strict=True):
            if r_t is None:
                assert c_t is None
            else:
                torch.testing.assert_close(c_t, r_t, atol=1e-4, rtol=1e-4)

        y_down_priv = y_down.clone()
        ref_plain = muse_glimmer._mlp_tiled_backward(
            h2.clone(),
            centered_rmsnorm_bwd_dx(dx_out, y_down_priv, binding.w_post_ff, rstd_post_ff),
            binding,
            inter,
            tile,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            seeds_gu=(11, 11),
            seed_d=23,
            saved_h_d=(saved_h_d if use_saved_hd else None),
            reuse_d_y_down=False,
        )
        prod_priv = [dx_out, y_down_priv, binding.w_post_ff, rstd_post_ff, None, None]
        cand_priv = muse_glimmer._mlp_tiled_backward(
            h2.clone(),
            None,
            binding,
            inter,
            tile,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            seeds_gu=(11, 11),
            seed_d=23,
            saved_h_d=(saved_h_d if use_saved_hd else None),
            reuse_d_y_down=True,
            retain_graph=False,
            post_ff_producer=prod_priv,
        )
        assert prod_priv == []
        assert cand_priv[0].data_ptr() == y_down_priv.data_ptr()
        for r_t, c_t in zip(ref_plain[:7], cand_priv[:7], strict=True):
            if r_t is None:
                assert c_t is None
            else:
                torch.testing.assert_close(c_t, r_t, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

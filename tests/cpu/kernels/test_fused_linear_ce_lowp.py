#!/usr/bin/env python
"""CPU mathematical and contract tests for low-precision 2-spike frozen-head fused linear cross-entropy."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.lowp import fused_linear_ce_lowp as lowp_ce
from halo.kernels.muse_glimmer import centered_rmsnorm_bwd_dx, fused_post_norm_res_pre_norm_fwd, fused_sandwich_bwd


def _two_spike_decomposition_ref(
    logits: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    logit_scale: float = 0.196,
    softcap: float = 20.0,
    inv_denom: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for zero-cancellation 2-spike decomposition and its analytical bound."""
    m, vocab = logits.shape
    rows = torch.arange(m, device=logits.device)
    eff = (1.0 / m) if inv_denom is None else inv_denom
    raw = logits.float() * logit_scale
    t = torch.tanh(raw / softcap)
    z = softcap * t
    p = F.softmax(z, dim=-1)
    gamma = eff * (1.0 - t * t) * logit_scale

    p_t = p[rows, targets]
    g_t = gamma[rows, targets]
    argmax = z.argmax(dim=-1)
    p_a = p[rows, argmax]
    g_a = gamma[rows, argmax]
    is_wrong = argmax != targets

    c_t = -(1.0 - p_t) * g_t
    c_a = torch.where(is_wrong, p_a * g_a, torch.zeros_like(p_a))

    hat_dz = p * gamma
    hat_dz[rows, targets] = 0.0
    hat_dz[rows[is_wrong], argmax[is_wrong]] = 0.0

    dx = hat_dz @ weight.float() + c_t[:, None] * weight[targets].float() + c_a[:, None] * weight[argmax].float()
    return dx, hat_dz, c_t, argmax, c_a


@pytest.mark.parametrize("regime", ["typical", "confident_correct", "extreme_p99", "confident_wrong"])
def test_two_spike_decomposition_exact_identity_and_analytical_bound(regime: str):
    """2-spike decomposition matches exact CE gradient identically and satisfies 0 <= hat_dz <= 0.5*s/D."""
    torch.manual_seed(29)
    m, vocab, hidden = 16, 256, 32
    l_scale, s_cap = 0.196, 20.0
    raw = torch.randn((m, vocab), dtype=torch.float32) * 14.0
    targets = torch.randint(0, vocab, (m,), dtype=torch.long)
    rows = torch.arange(m)
    if regime == "typical":
        raw[rows, targets] = 55.0
    elif regime == "confident_correct":
        raw[rows, targets] = 90.0
    elif regime == "extreme_p99":
        raw[rows, targets] = 125.0
    elif regime == "confident_wrong":
        raw[rows, (targets + 5) % vocab] = 95.0
        raw[rows, targets] = 40.0
    w = torch.randn((vocab, hidden), dtype=torch.float32) * 0.02

    # Exact autograd gradient
    x_logits = raw.clone().requires_grad_(True)
    z = s_cap * torch.tanh((x_logits * l_scale) / s_cap)
    loss = F.cross_entropy(z, targets, reduction="mean")
    (dz_exact,) = torch.autograd.grad(loss, x_logits)
    dx_exact = dz_exact @ w

    dx_split, hat_dz, _, _, _ = _two_spike_decomposition_ref(raw, w, targets, logit_scale=l_scale, softcap=s_cap)
    torch.testing.assert_close(dx_split, dx_exact, atol=1e-6, rtol=1e-5)

    # Analytical closed-form non-negativity & upper bound: 0 <= hat_dz <= 0.5 * inv_denom * logit_scale.
    assert float(hat_dz.min().item()) >= 0.0
    upper_bound = 0.5 * (1.0 / m) * l_scale
    assert float(hat_dz.max().item()) <= upper_bound * (1.0 + 1e-6)


def test_online_top2_scaled_gradient_monoid_matches_exact_row_amax():
    """Chunked Pass-1 online top-2 monoid recovers exact rowwise amax of spike-excised residual across tiles & ties."""
    torch.manual_seed(43)
    m, vocab, block_v = 12, 160, 32
    l_scale, s_cap = 0.196, 20.0
    raw = torch.randn((m, vocab), dtype=torch.float32) * 12.0
    # Inject cross-block tie and wrong argmax cases.
    raw[0, 10] = 60.0
    raw[0, 95] = 60.0
    raw[1, 3] = 85.0
    raw[1, 130] = 84.0
    targets = torch.randint(0, vocab, (m,), dtype=torch.long)
    targets[0] = 5
    targets[1] = 130

    _, hat_dz, _, _, _ = _two_spike_decomposition_ref(
        raw, torch.eye(vocab)[:, :4], targets, logit_scale=l_scale, softcap=s_cap
    )
    exact_row_amax = hat_dz.abs().amax(dim=-1)

    t_all = torch.tanh((raw * l_scale) / s_cap)
    z_all = s_cap * t_all
    inv_denom = 1.0 / m

    for r in range(m):
        tgt = int(targets[r].item())
        row_max = float("-inf")
        row_sum = 0.0
        best_val = float("-inf")
        best_idx = 0
        v1 = 0.0
        v2 = 0.0
        i1 = -1
        for v_start in range(0, vocab, block_v):
            end = min(v_start + block_v, vocab)
            cols = torch.arange(v_start, end)
            z_blk = z_all[r, v_start:end]
            t_blk = t_all[r, v_start:end]
            b_max = float(z_blk.max().item())
            new_max = max(row_max, b_max)
            alpha = 0.0 if row_max == float("-inf") else float(torch.exp(torch.tensor(row_max - new_max)).item())
            e_blk = torch.exp(z_blk - new_max)
            row_sum = row_sum * alpha + float(e_blk.sum().item())
            row_max = new_max
            b_arg = v_start + int(z_blk.argmax().item())
            if b_max > best_val:
                best_val = b_max
                best_idx = b_arg

            g_blk = torch.where(cols != tgt, e_blk * (1.0 - t_blk * t_blk), torch.zeros_like(e_blk))
            v1 *= alpha
            v2 *= alpha
            b_v1 = float(g_blk.max().item())
            b_i1 = v_start + int(g_blk.argmax().item())
            b_v2 = float(torch.where(cols == b_i1, torch.zeros_like(g_blk), g_blk).max().item())
            if b_v1 > v1:
                v2 = max(v1, b_v2)
                v1 = b_v1
                i1 = b_i1
            else:
                v2 = max(v2, b_v1)

        max_g_no_spikes = v2 if i1 == best_idx else v1
        est_amax = (max_g_no_spikes / row_sum) * inv_denom * l_scale
        assert abs(est_amax - float(exact_row_amax[r].item())) <= 1e-6 * max(1.0, float(exact_row_amax[r].item()))


def test_fused_ce_lowp_mode_parsing_and_auto_coupling(monkeypatch):
    """Default auto mode keeps pure BF16 untouched when decoder lowp is off and couples cleanly when enabled."""
    dev = torch.device("cpu")
    monkeypatch.delenv("HALO_FUSED_CE_LOWP", raising=False)
    monkeypatch.delenv("HALO_MUSE_GLIMMER_FROZEN_FP8", raising=False)
    monkeypatch.delenv("HALO_NVFP4_FROZEN_BWD", raising=False)
    assert lowp_ce.fused_ce_lowp_mode() == "auto"
    assert lowp_ce._resolve_effective_mode(dev) == "off"

    monkeypatch.setenv("HALO_FUSED_CE_LOWP", "off")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "all")
    assert lowp_ce._resolve_effective_mode(dev) == "off"

    monkeypatch.setenv("HALO_FUSED_CE_LOWP", "auto")
    monkeypatch.setattr(lowp_ce, "frozen_fp8_backend", lambda _d: "scaled_mm")
    monkeypatch.setattr(lowp_ce, "nvfp4_bwd_enabled", lambda _d: False)
    assert lowp_ce._resolve_effective_mode(dev) == "fp8"

    # Even when NVFP4 backward is active in the decoder, auto keeps 2-spike FP8 on the head to avoid E2M1 tail bias.
    monkeypatch.setattr(lowp_ce, "nvfp4_bwd_enabled", lambda _d: True)
    assert lowp_ce._resolve_effective_mode(dev) == "fp8"

    monkeypatch.setenv("HALO_FUSED_CE_LOWP", "nvfp4")
    assert lowp_ce._resolve_effective_mode(dev) == "nvfp4"

    monkeypatch.setenv("HALO_FUSED_CE_LOWP", "auto")
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FROZEN_FP8", "bwd")
    assert lowp_ce._resolve_effective_mode(dev) == "fp8_bwd"

    monkeypatch.setenv("HALO_FUSED_CE_LOWP", "invalid_mode")
    with pytest.raises(ValueError, match="HALO_FUSED_CE_LOWP"):
        lowp_ce.fused_ce_lowp_mode()

    monkeypatch.setenv("HALO_FUSED_CE_LOWP", "off")
    lowp_ce.warm_lowp_head_weights(torch.randn((32, 16), dtype=torch.bfloat16))

    assert lowp_ce.deepgemm_head_bucket(128) == 256
    assert lowp_ce.deepgemm_head_bucket(742) == 1024
    assert lowp_ce.deepgemm_head_bucket(2560) == 2560
    assert lowp_ce.deepgemm_head_bucket(3055) == 3584
    assert lowp_ce.deepgemm_head_bucket(3600) == 3840
    assert lowp_ce._round_up(1, 16) == 16
    assert lowp_ce._round_up(12, 16) == 16
    assert lowp_ce._round_up(17, 16) == 32
    assert lowp_ce._round_up(763, 16) == 768


def test_sandwich_bwd_recompute_x_mid_cpu_exact():
    """fused_sandwich_bwd(..., recompute_x_mid=True) matches saved-x_mid on CPU and rejects from_residual=True."""
    torch.manual_seed(17)
    rows, hidden = 8, 64
    x_in = torch.randn((rows, hidden), dtype=torch.bfloat16)
    y_o = torch.randn((rows, hidden), dtype=torch.bfloat16)
    dh2 = torch.randn((rows, hidden), dtype=torch.bfloat16)
    dx_res = torch.randn((rows, hidden), dtype=torch.bfloat16)
    w_post = torch.randn(hidden, dtype=torch.bfloat16) * 0.1
    w_pre = torch.randn(hidden, dtype=torch.bfloat16) * 0.1
    x_mid, _, r_post, r_pre = fused_post_norm_res_pre_norm_fwd(x_in, y_o, w_post, 1e-6, w_pre, 1e-6)

    dx_ref, dy_ref = fused_sandwich_bwd(dh2, dx_res, x_mid, y_o, w_pre, r_pre, w_post, r_post)
    dx_rc, dy_rc = fused_sandwich_bwd(dh2, dx_res, x_in, y_o, w_pre, r_pre, w_post, r_post, recompute_x_mid=True)
    assert torch.equal(dx_rc, dx_ref)
    assert torch.equal(dy_rc, dy_ref)
    with pytest.raises(ValueError, match="recompute_x_mid"):
        fused_sandwich_bwd(
            dh2, dx_res, x_in, y_o, w_pre, r_pre, w_post, r_post, from_residual=True, recompute_x_mid=True
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_inverted_gradient_produces_rounded_midpoint(dtype):
    rng = torch.Generator().manual_seed(17)
    skip, y, output, dy = torch.randn((4, 13, 129), generator=rng).to(dtype)
    w_att, w_ff = (0.1 * torch.randn((2, 129), generator=rng)).to(dtype)
    r_att, r_ff = torch.rand((2, 13), generator=rng)
    normed = ((y.float() * r_att[:, None]) * (1 + w_att.float())).to(dtype)
    expected_mid = skip + normed
    expected_dx = centered_rmsnorm_bwd_dx(dy, output, w_ff, r_ff, residual=expected_mid)
    mid = torch.empty_like(expected_mid)
    dx = centered_rmsnorm_bwd_dx(dy, output, w_ff, r_ff, residual=mid, residual_sources=(skip, y, w_att, r_att))
    dx_recomputed = centered_rmsnorm_bwd_dx(dy, output, w_ff, r_ff, residual_sources=(skip, y, w_att, r_att))
    assert torch.equal(mid.view(torch.int16), expected_mid.view(torch.int16))
    assert torch.equal(dx.view(torch.int16), expected_dx.view(torch.int16))
    assert torch.equal(dx_recomputed.view(torch.int16), expected_dx.view(torch.int16))


def test_tail_alias_slice_and_4way_bijection_contracts():
    """Tail-aliasing returns disjoint 256B-aligned slices inside logits_buf and 4-way mapping is bijective."""
    buf = torch.empty((3584, 256), dtype=torch.bfloat16)
    c_fit = buf[:2048]
    tail_mx = lowp_ce._tail_alias_slice(c_fit, buf, 2048 * 256)
    assert tail_mx is not None and tail_mx.numel() == 2048 * 256
    assert tail_mx.storage_offset() % 256 == 0
    assert tail_mx.storage_offset() >= c_fit.numel() * c_fit.element_size()

    # Full chunk has zero tail bytes -> must return None
    assert lowp_ce._tail_alias_slice(buf, buf, 16) is None
    # Separate storage or non-zero offset -> must return None
    assert lowp_ce._tail_alias_slice(c_fit.clone(), buf, 256) is None
    assert lowp_ce._tail_alias_slice(buf[1:513], buf, 256) is None

    for m in (16, 17, 53, 128, 512, 1024, 1536, 2048, 3584, 3637):
        m_pad16 = lowp_ce._round_up(m, 16)
        q_cnt = m_pad16 // 4
        phys = [(r % q_cnt) * 4 + (r // q_cnt) for r in range(m)]
        assert len(set(phys)) == m
        assert max(phys) < m_pad16
        assert min(phys) >= 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

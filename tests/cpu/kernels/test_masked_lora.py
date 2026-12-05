#!/usr/bin/env python
"""CPU equivalence tests for ``halo.kernels.masked_lora`` covering 1..3 projections, independent per-projection Philox
dropout, ``base_row`` tile invariance, register-fused centered RMSNorm backward ``dA``, and empty-row guards."""

import pytest
import torch

from halo.kernels.masked_lora import (
    cpu_philox_mask,
    drop_threshold_u16,
    fused_masked_lora_a_fwd,
    fused_masked_lora_dx_add_,
    fused_rmsnorm_masked_lora_da,
)


@pytest.mark.parametrize("n_proj", [1, 2, 3])
@pytest.mark.parametrize("drop_p", [0.0, 0.25])
def test_masked_lora_fwd_dx_da_exact_and_tile_invariant(n_proj, drop_p):
    torch.manual_seed(13 + n_proj)
    rows, width = 24, 32
    ranks = (4, 6, 8)[:n_proj]
    scalings = (2.0, 1.5, 0.5)[:n_proj]
    seeds = (101, 202, 303)[:n_proj]

    x = torch.randn(rows, width, dtype=torch.float32)
    weights_a = tuple(torch.randn(r, width, dtype=torch.float32) for r in ranks)
    dhs = tuple(torch.randn(rows, r, dtype=torch.float32) for r in ranks)
    dst_full = torch.randn(rows, width, dtype=torch.float32)
    dst_tiled = dst_full.clone()

    # Forward full vs tiled with base_row
    h_full = fused_masked_lora_a_fwd(x, weights_a, drop_p=drop_p, seeds=seeds, base_row=0)
    h_t0 = fused_masked_lora_a_fwd(x[:10], weights_a, drop_p=drop_p, seeds=seeds, base_row=0)
    h_t1 = fused_masked_lora_a_fwd(x[10:], weights_a, drop_p=drop_p, seeds=seeds, base_row=10)
    for i in range(n_proj):
        torch.testing.assert_close(torch.cat((h_t0[i], h_t1[i]), dim=0), h_full[i], atol=1e-5, rtol=1e-5)

    # Backward dX full vs tiled with base_row
    fused_masked_lora_dx_add_(dst_full, dhs, weights_a, scalings, drop_p=drop_p, seeds=seeds, base_row=0)
    fused_masked_lora_dx_add_(
        dst_tiled[:10], tuple(dh[:10] for dh in dhs), weights_a, scalings, drop_p=drop_p, seeds=seeds, base_row=0
    )
    fused_masked_lora_dx_add_(
        dst_tiled[10:], tuple(dh[10:] for dh in dhs), weights_a, scalings, drop_p=drop_p, seeds=seeds, base_row=10
    )
    torch.testing.assert_close(dst_tiled, dst_full, atol=1e-5, rtol=1e-5)

    # Backward dA with and without fused centered RMSNorm, full vs tiled
    norm_w = torch.randn(width, dtype=torch.float32) * 0.1
    rstd = torch.rsqrt(x.pow(2).mean(-1) + 1e-6)
    h_norm = (x * rstd[:, None]) * (1.0 + norm_w[None, :])
    da_fused = fused_rmsnorm_masked_lora_da(
        x, dhs, scalings, norm_weight=norm_w, rstd=rstd, norm_offset=1.0, drop_p=drop_p, seeds=seeds
    )
    da_direct = fused_rmsnorm_masked_lora_da(h_norm, dhs, scalings, drop_p=drop_p, seeds=seeds)
    da_t0 = fused_rmsnorm_masked_lora_da(
        x[:10],
        tuple(dh[:10] for dh in dhs),
        scalings,
        norm_weight=norm_w,
        rstd=rstd[:10],
        norm_offset=1.0,
        drop_p=drop_p,
        seeds=seeds,
        base_row=0,
    )
    da_t1 = fused_rmsnorm_masked_lora_da(
        x[10:],
        tuple(dh[10:] for dh in dhs),
        scalings,
        norm_weight=norm_w,
        rstd=rstd[10:],
        norm_offset=1.0,
        drop_p=drop_p,
        seeds=seeds,
        base_row=10,
    )
    for i in range(n_proj):
        torch.testing.assert_close(da_fused[i], da_direct[i], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(da_t0[i] + da_t1[i], da_fused[i], atol=1e-5, rtol=1e-5)


def test_masked_lora_empty_rows_and_independent_seeds():
    x0 = torch.empty((0, 16), dtype=torch.float32)
    a0 = torch.randn(4, 16)
    dh0 = torch.empty((0, 4), dtype=torch.float32)
    (h0,) = fused_masked_lora_a_fwd(x0, (a0,), drop_p=0.1, seeds=(1,))
    assert h0.shape == (0, 4)
    dst0 = torch.empty((0, 16), dtype=torch.float32)
    assert fused_masked_lora_dx_add_(dst0, (dh0,), (a0,), (2.0,), drop_p=0.1, seeds=(1,)).shape == (0, 16)
    (da0,) = fused_rmsnorm_masked_lora_da(x0, (dh0,), (2.0,), drop_p=0.1, seeds=(1,))
    assert da0.shape == (4, 16) and torch.equal(da0, torch.zeros(4, 16))

    m1 = cpu_philox_mask(8, 32, 0.25, 11)
    m2 = cpu_philox_mask(8, 32, 0.25, 22)
    assert not torch.equal(m1, m2)


def test_paired_lane_mask_odd_width_and_threshold():
    assert drop_threshold_u16(0.0) == 0
    assert drop_threshold_u16(1.0) == 0x10000
    assert drop_threshold_u16(0.05) == 3277
    for width in (32, 37):
        full = cpu_philox_mask(15, width, 0.05, 4242, base_row=0)
        top = cpu_philox_mask(7, width, 0.05, 4242, base_row=0)
        bot = cpu_philox_mask(8, width, 0.05, 4242, base_row=7)
        assert torch.equal(torch.cat((top, bot), dim=0), full)
    big = cpu_philox_mask(128, 256, 0.05, 999)
    drop_rate = 1.0 - big.float().mean().item()
    assert abs(drop_rate - 0.05) < 0.01


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

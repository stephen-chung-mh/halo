"""CPU unit tests for the unified L1/SMEM spill-containment compile-time guard."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from halo.kernels.compile_guard import (
    compute_sm_launch_metrics,
    realized_l1_bytes,
    select_l1_safe_config,
    select_l1_safe_triton_config,
)


@pytest.mark.parametrize(
    ("sm_major", "regs", "nw", "stack_b", "smem_b", "exp_ncta", "exp_wocc", "exp_phi", "exp_phase"),
    [
        # Phase II: AdamWBF16 LIVE mr32 (B200 & H200) and Hopper lora_b_swiglu_b32 LIVE mr128
        (10, 32, 8, 120, 4096, 8, 64, 1.0625, "Phase_II_L1_Overflow"),
        (9, 32, 8, 152, 4096, 8, 64, 1.3125, "Phase_II_L1_Overflow"),
        (9, 128, 8, 864, 32768, 2, 16, 1.9375, "Phase_II_L1_Overflow"),
        # Phase I: L1-contained spills (B200 b32_int4 bwd, dual-arch fused_add_dropout_mm)
        (10, 64, 2, 112, 128, 16, 32, 0.4453, "Phase_I_L1_Contained"),
        (10, 255, 4, 96, 32768, 2, 8, 0.3438, "Phase_I_L1_Contained"),
        # Phase III: zero-spill occupancy starvation (H200 norm_fp8_fwd_1pass LIVE nw8)
        (9, 247, 8, 0, 16384, 1, 8, 0.0625, "Phase_III_Occ_Starved"),
        # Healthy: AdamWBF16 mr64 (B200 & H200)
        (10, 64, 8, 0, 4096, 4, 32, 0.0625, "Healthy_ZeroSpill"),
        (9, 64, 8, 0, 4096, 4, 32, 0.0625, "Healthy_ZeroSpill"),
    ],
)
def test_compute_sm_launch_metrics_exact_phases(
    sm_major: int,
    regs: int,
    nw: int,
    stack_b: int,
    smem_b: int,
    exp_ncta: int,
    exp_wocc: int,
    exp_phi: float,
    exp_phase: str,
) -> None:
    m = compute_sm_launch_metrics(
        regs_per_thread=regs,
        num_warps=nw,
        stack_bytes=stack_b,
        smem_cta_bytes=smem_b,
        sm_major=sm_major,
    )
    assert m.n_cta_per_sm == exp_ncta
    assert m.warps_per_sm == exp_wocc
    assert abs(m.phi_l1 - exp_phi) < 2e-4
    assert m.phase == exp_phase


def test_select_l1_safe_config_rejects_phase2_without_arch_branches() -> None:
    cands = [
        {"name": "LIVE_mr32", "regs": 32, "nw": 8, "stack": 120, "smem": 4096},
        {"name": "mr48", "regs": 48, "nw": 8, "stack": 40, "smem": 4096},
        {"name": "mr64", "regs": 64, "nw": 8, "stack": 0, "smem": 4096},
        {"name": "free", "regs": 72, "nw": 8, "stack": 0, "smem": 4096},
    ]
    best, m = select_l1_safe_config(
        cands,
        lambda c: compute_sm_launch_metrics(
            regs_per_thread=c["regs"],
            num_warps=c["nw"],
            stack_bytes=c["stack"],
            smem_cta_bytes=c["smem"],
            sm_major=10,
        ),
    )
    assert best["name"] == "mr64"
    assert m.stack_bytes == 0
    assert m.warps_per_sm == 32


def test_select_l1_safe_triton_config_early_exit() -> None:
    calls: list[int | None] = []

    class _CountingKernel:
        def warmup(self, *_args, **kw):
            mr = kw.get("maxnreg")
            calls.append(mr)
            if mr == 32:
                return SimpleNamespace(n_regs=32, n_spills=30, metadata=SimpleNamespace(shared=4096), function=None)
            return SimpleNamespace(n_regs=64, n_spills=0, metadata=SimpleNamespace(shared=4096), function=None)

    best_fast, _ = select_l1_safe_triton_config(
        _CountingKernel(),
        (),
        [{"num_warps": 8, "maxnreg": 64}, {"num_warps": 8}],
        sm_major=10,
        early_exit=True,
    )
    assert best_fast == {"num_warps": 8, "maxnreg": 64}
    assert calls == [64]

    calls.clear()
    best_fb, _ = select_l1_safe_triton_config(
        _CountingKernel(),
        (),
        [{"num_warps": 8, "maxnreg": 32}, {"num_warps": 8, "maxnreg": 64}],
        sm_major=10,
        early_exit=True,
    )
    assert best_fb == {"num_warps": 8, "maxnreg": 64}
    assert calls == [32, 64]


def test_discrete_carveout_overflow() -> None:
    m_def = compute_sm_launch_metrics(32, 8, stack_bytes=24, smem_cta_bytes=0, sm_major=10)
    m_c100 = compute_sm_launch_metrics(32, 8, stack_bytes=24, smem_cta_bytes=0, sm_major=10, forced_carveout_pct=100)
    m_ctrl = compute_sm_launch_metrics(48, 8, stack_bytes=0, smem_cta_bytes=0, sm_major=10, forced_carveout_pct=100)
    assert m_def.phase == "Phase_I_L1_Contained"
    assert m_c100.phase == "Phase_II_L1_Overflow"
    assert abs(m_c100.phi_l1_discrete - 49152 / 28672) < 1e-5
    assert m_ctrl.phase == "Healthy_ZeroSpill"
    assert m_ctrl.phi_l1_discrete == 0.0
    assert realized_l1_bytes(168 * 1024, sm_major=10) == 60 * 1024


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

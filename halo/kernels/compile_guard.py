"""Compile-time L1 spill-containment and SM occupancy guard for Triton kernels.

Selects L1-safe launch configs via live cuFuncGetAttribute inspection at warmup with zero steady-state overhead.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

# Tuple fields: reg_file_per_sm, max_warps_per_sm, max_ctas_per_sm, l1_smem_bytes, max_smem_cta_bytes.
_SM_ARCH_SPECS: dict[int, tuple[int, int, int, int, int]] = {
    8: (65536, 48, 32, 196608, 166912),
    9: (65536, 64, 32, 262144, 232448),
    10: (65536, 64, 32, 262144, 232448),
    12: (65536, 48, 24, 131072, 101376),
}
_DEFAULT_SM_SPEC = (65536, 64, 32, 262144, 232448)

# Discrete SM shared-memory carveout steps (KiB) on Hopper/Blackwell (sm_90/sm_100) and Ampere/sm_120.
_SM_CARVEOUT_STEPS_KIB: dict[int, tuple[int, ...]] = {
    8: (0, 8, 16, 32, 64, 100, 132, 164),
    9: (0, 8, 16, 32, 64, 100, 132, 164, 196, 228),
    10: (0, 8, 16, 32, 64, 100, 132, 164, 196, 228),
    12: (0, 8, 16, 32, 64, 100),
}
_MIN_RESERVED_L1_BYTES = 28672  # 28 KiB L1 floor at 100% SMEM carveout on sm_90/sm_100.

_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
_CU_FUNC_ATTRIBUTE_NUM_REGS = 4
_libcuda_cache: list[Any] = []


def realized_l1_bytes(total_smem_bytes: int, *, sm_major: int = 10, forced_carveout_pct: int | None = None) -> int:
    """Return available L1 cache bytes after rounding SMEM to discrete hardware carveout steps."""
    _, _, _, l1_smem_bytes, _ = _SM_ARCH_SPECS.get(sm_major, _DEFAULT_SM_SPEC)
    steps_kib = _SM_CARVEOUT_STEPS_KIB.get(sm_major, _SM_CARVEOUT_STEPS_KIB[10])
    req_bytes = max(0, int(total_smem_bytes))
    if forced_carveout_pct is not None and forced_carveout_pct > 0:
        pct = min(100, max(0, int(forced_carveout_pct)))
        req_bytes = max(req_bytes, (steps_kib[-1] * 1024 * pct) // 100)
    snapped_smem = steps_kib[-1] * 1024
    for step_kib in steps_kib:
        step_b = step_kib * 1024
        if step_b >= req_bytes:
            snapped_smem = step_b
            break
    return max(_MIN_RESERVED_L1_BYTES, l1_smem_bytes - snapped_smem)


@dataclass(frozen=True)
class SmLaunchMetrics:
    """Exact compile-time SM occupancy and unified L1/SMEM pressure metrics for one cubin."""

    num_warps: int
    regs_per_thread: int
    stack_bytes: int
    smem_cta_bytes: int
    n_cta_per_sm: int
    warps_per_sm: int
    phi_l1: float
    phase: str
    phi_l1_discrete: float = 0.0


def compute_sm_launch_metrics(
    regs_per_thread: int,
    num_warps: int,
    stack_bytes: int = 0,
    smem_cta_bytes: int = 0,
    *,
    sm_major: int = 10,
    forced_carveout_pct: int | None = None,
) -> SmLaunchMetrics:
    """Compute exact warp-granular SM occupancy and Phi_L1 without GPU execution."""
    if regs_per_thread <= 0 or num_warps <= 0:
        raise ValueError(f"regs_per_thread ({regs_per_thread}) and num_warps ({num_warps}) must be positive")
    reg_file, max_warps, max_ctas, l1_bytes, max_smem_cta = _SM_ARCH_SPECS.get(sm_major, _DEFAULT_SM_SPEC)
    regs_per_warp = ((regs_per_thread * 32 + 255) // 256) * 256
    warps_by_reg = min(max_warps, reg_file // regs_per_warp)
    ctas_by_reg = min(max_ctas, warps_by_reg // num_warps)
    ctas_by_smem = (max_smem_cta // smem_cta_bytes) if smem_cta_bytes > 0 else max_ctas
    n_cta = max(1, min(ctas_by_reg, ctas_by_smem))
    w_occ = n_cta * num_warps
    stack_sm_bytes = 32 * w_occ * max(0, stack_bytes)
    smem_sm_bytes = n_cta * max(0, smem_cta_bytes)
    phi_l1 = (stack_sm_bytes + smem_sm_bytes) / float(l1_bytes)
    avail_l1 = realized_l1_bytes(smem_sm_bytes, sm_major=sm_major, forced_carveout_pct=forced_carveout_pct)
    phi_l1_discrete = (stack_sm_bytes / float(avail_l1)) if stack_sm_bytes > 0 else 0.0
    phi_eff = max(phi_l1, phi_l1_discrete)
    if stack_bytes > 0 and phi_eff >= 0.90:
        phase = "Phase_II_L1_Overflow"
    elif stack_bytes > 0 and phi_eff > 0.55:
        phase = "Phase_I_II_Transition"
    elif stack_bytes > 0:
        phase = "Phase_I_L1_Contained"
    elif w_occ <= 12:
        phase = "Phase_III_Occ_Starved"
    else:
        phase = "Healthy_ZeroSpill"
    return SmLaunchMetrics(
        num_warps=num_warps,
        regs_per_thread=regs_per_thread,
        stack_bytes=max(0, stack_bytes),
        smem_cta_bytes=max(0, smem_cta_bytes),
        n_cta_per_sm=n_cta,
        warps_per_sm=w_occ,
        phi_l1=round(phi_l1, 6),
        phase=phase,
        phi_l1_discrete=round(phi_l1_discrete, 6),
    )


def _get_libcuda() -> Any | None:
    if not _libcuda_cache:
        try:
            _libcuda_cache.append(ctypes.CDLL("libcuda.so.1"))
        except OSError:
            _libcuda_cache.append(None)
    return _libcuda_cache[0]


def inspect_compiled_kernel(compiled: Any, num_warps: int, *, sm_major: int = 10) -> SmLaunchMetrics:
    """Extract exact register, local-stack, and SMEM metrics from a compiled Triton kernel."""
    regs = int(getattr(compiled, "n_regs", 0) or 0)
    stack_b = int(getattr(compiled, "n_spills", 0) or 0) * 4
    meta = getattr(compiled, "metadata", None)
    smem_b = int(getattr(meta, "shared", 0) or 0) if meta is not None else 0

    fn_handle = getattr(compiled, "function", None)
    if fn_handle is not None:
        libcuda = _get_libcuda()
        if libcuda is not None:
            for attr_id, target in (
                (_CU_FUNC_ATTRIBUTE_NUM_REGS, "regs"),
                (_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, "stack"),
                (_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, "smem"),
            ):
                val = ctypes.c_int()
                rc = libcuda.cuFuncGetAttribute(ctypes.byref(val), attr_id, ctypes.c_void_p(int(fn_handle)))
                if rc == 0:
                    if target == "regs" and val.value > 0:
                        regs = int(val.value)
                    elif target == "stack":
                        stack_b = int(val.value)
                    elif target == "smem":
                        smem_b = max(smem_b, int(val.value))
    return compute_sm_launch_metrics(regs, num_warps, stack_b, smem_b, sm_major=sm_major)


def rank_l1_safe_candidate(
    metrics: SmLaunchMetrics,
    *,
    max_phi_l1: float = 0.60,
    min_warps_per_sm: int = 16,
    target_warps_per_sm: int = 32,
) -> tuple[int, int, int, float]:
    """Deterministic lexicographic rank key (smaller is strictly better).

    Safety tiers:
      0: zero-spill AND Phi_L1 <= max_phi_l1 AND warps_per_sm >= min_warps_per_sm (Healthy)
      1: Phi_L1 <= max_phi_l1 AND stack_bytes == 0 (Phase III, zero-spill but occ-limited)
      2: Phi_L1 <= max_phi_l1 AND stack_bytes > 0 (Phase I, L1-contained spill)
      3: Phi_L1 > max_phi_l1 (Phase II hard L1/SMEM overflow — rejected whenever tiers 0..2 exist)

    Within a tier, prefers higher occupancy up to ``target_warps_per_sm`` (avoiding diminishing-returns
    register-capping thrash), then smaller stack frame, then lower Phi_L1.
    """
    phi_eff = max(metrics.phi_l1, metrics.phi_l1_discrete)
    if phi_eff > max_phi_l1:
        tier = 3
    elif metrics.stack_bytes == 0 and metrics.warps_per_sm >= min_warps_per_sm:
        tier = 0
    elif metrics.stack_bytes == 0:
        tier = 1
    else:
        tier = 2
    eff_occ = min(metrics.warps_per_sm, target_warps_per_sm)
    return (tier, -eff_occ, metrics.stack_bytes, phi_eff)


def select_l1_safe_config(
    candidates: Sequence[Any],
    measure_fn: Callable[[Any], SmLaunchMetrics],
    *,
    max_phi_l1: float = 0.60,
    min_warps_per_sm: int = 16,
    target_warps_per_sm: int = 32,
    early_exit: bool = False,
) -> tuple[Any, SmLaunchMetrics]:
    """Select the highest-ranked L1-safe launch configuration across any GPU architecture.

    When ``early_exit=True``, returns immediately on the first Tier-0 zero-spill candidate
    meeting ``target_warps_per_sm`` and ``phi_l1 <= max_phi_l1`` to avoid compiling fallback arms.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    scored: list[tuple[tuple[int, int, int, float, int], Any, SmLaunchMetrics]] = []
    for idx, cand in enumerate(candidates):
        m = measure_fn(cand)
        rank = rank_l1_safe_candidate(
            m,
            max_phi_l1=max_phi_l1,
            min_warps_per_sm=min_warps_per_sm,
            target_warps_per_sm=target_warps_per_sm,
        )
        if early_exit and rank[0] == 0 and m.warps_per_sm >= target_warps_per_sm:
            return cand, m
        scored.append(((*rank, idx), cand, m))
    scored.sort(key=lambda item: item[0])
    _, best_cand, best_metrics = scored[0]
    return best_cand, best_metrics


def select_l1_safe_triton_config(
    kernel_fn: Any,
    warmup_args: Sequence[Any],
    candidates: Sequence[dict[str, Any]],
    *,
    warmup_kwargs: dict[str, Any] | None = None,
    sm_major: int = 10,
    max_phi_l1: float = 0.60,
    min_warps_per_sm: int = 16,
    target_warps_per_sm: int = 32,
    early_exit: bool = False,
) -> tuple[dict[str, Any], SmLaunchMetrics]:
    """Warm up candidate Triton launch dicts once and pick the highest-ranked L1-safe config."""
    base_kw = dict(warmup_kwargs) if warmup_kwargs else {}

    def _measure(cand: dict[str, Any]) -> SmLaunchMetrics:
        nw = int(cand.get("num_warps", 4))
        compiled = kernel_fn.warmup(*warmup_args, grid=(1,), **base_kw, **cand)
        return inspect_compiled_kernel(compiled, nw, sm_major=sm_major)

    return select_l1_safe_config(
        candidates,
        _measure,
        max_phi_l1=max_phi_l1,
        min_warps_per_sm=min_warps_per_sm,
        target_warps_per_sm=target_warps_per_sm,
        early_exit=early_exit,
    )

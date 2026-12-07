"""Single-point capability-projected low-precision execution contract for frozen-base LoRA training.

Projects environment overrides, GPU SM capability, model qualification, and batch geometry once into an immutable
``ResolvedPrecisionPlan`` shared by decoder dispatch, graph caches, weight shadows, and frozen-head cross-entropy."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from halo.kernels.lowp.frozen_fp8 import (
    device_sm_capability,
    frozen_fp8_backend,
    frozen_fp8_backend_pref,
    frozen_fp8_deepgemm_available,
    frozen_fp8_min_m,
    frozen_fp8_mode,
)
from halo.kernels.lowp.nvfp4_adjoint import (
    nvfp4_bwd_mode,
    nvfp4_roles_for_mode,
    supports_nvfp4_adjoint,
)

__all__ = [
    "ResolvedPrecisionPlan",
    "resolve_ce_mode",
    "resolve_precision_plan",
    "should_use_1k_deepgemm_sub",
]


@dataclass(frozen=True)
class ResolvedPrecisionPlan:
    """Immutable effective precision contract after projecting env knobs onto device capability and model scope."""

    sm_capability: tuple[int, int]
    requested_fp8_mode: str
    fp8_mode: str
    fp8_backend: str | None
    fp8_backend_pref: str
    fp8_min_m: int
    requested_nvfp4_mode: str
    nvfp4_mode: str
    nvfp4_roles: frozenset[str]
    use_1k_deepgemm_sub: bool
    ce_mode: str
    model_qualified: bool = True

    @property
    def fp8_enabled(self) -> bool:
        return self.fp8_mode != "off" and self.fp8_backend is not None

    @property
    def nvfp4_enabled(self) -> bool:
        return self.nvfp4_mode != "off"

    @property
    def is_lowp_active(self) -> bool:
        return self.fp8_mode == "all" or self.nvfp4_enabled

    def graph_cache_key_for_tokens(self, tokens: int) -> tuple[str, str, str]:
        """Batch- and device-effective precision key matching ``fp8_key`` even when ``tokens < fp8_min_m``."""
        eff_be = (self.fp8_backend or "") if self.fp8_active_for_tokens(tokens) else ""
        return (self.fp8_mode, eff_be, self.nvfp4_mode)

    def fp8_active_for_tokens(self, tokens: int) -> bool:
        return self.fp8_enabled and tokens >= self.fp8_min_m

    def nvfp4_uses(self, role: str) -> bool:
        return role in self.nvfp4_roles


def should_use_1k_deepgemm_sub(
    *,
    backend: str | None,
    tokens: int | None,
    backend_pref: str,
    deepgemm_available: bool,
    has_existing_mxfp8_pack: bool = False,
) -> bool:
    """Route fixed ``<= 1024`` MXFP8 ``o_proj``/``down_proj`` GEMMs to DeepGEMM unless a wider MXFP8 pack is cached.

    Keeping an already-packed full-MXFP8 cache avoids shadow restore/repack thrashing on uneven tail microbatches.
    """
    return (
        backend == "mxfp8"
        and tokens is not None
        and tokens <= 1024
        and backend_pref == "auto"
        and deepgemm_available
        and not has_existing_mxfp8_pack
    )


def resolve_ce_mode(
    requested_ce_mode: str,
    *,
    fp8_mode: str,
    fp8_backend: str | None,
    nvfp4_enabled: bool,
    model_qualified: bool = True,
) -> str:
    """Couple ``HALO_FUSED_CE_LOWP='auto'`` to effective decoder precision without leaking across unqualified models.

    Prefers 2-spike E4M3 FP8 over E2M1 NVFP4 under ``auto`` to avoid one-sided E2M1 zero-dead-zone tail bias.
    """
    if requested_ce_mode != "auto":
        return requested_ce_mode
    if not model_qualified:
        return "off"
    has_fp8 = fp8_backend is not None
    if fp8_mode == "all" and has_fp8:
        return "fp8"
    if fp8_mode == "bwd" and has_fp8:
        return "fp8_bwd"
    if nvfp4_enabled:
        return "fp8_bwd" if has_fp8 else "nvfp4_bwd"
    return "off"


def resolve_precision_plan(
    device: torch.device,
    *,
    tokens: int | None = None,
    auto_min_m: int = 2048,
    has_existing_mxfp8_pack: bool = False,
    existing_mxfp8_pack_mode: str | None = None,
    ce_pref: str = "auto",
    model_qualified: bool = True,
) -> ResolvedPrecisionPlan:
    """Project raw low-precision flags onto ``device`` capabilities once per forward lifecycle boundary.

    Guarantees capability-projection idempotence: unsupported backends (for example, Hopper SM90 or GeForce SM120
    under ``HALO_NVFP4_FROZEN_BWD=all``) collapse to ``'off'`` everywhere rather than splitting raw vs effective checks.
    """
    sm_cap = device_sm_capability(device)
    req_fp8 = frozen_fp8_mode()
    fp8_pref = frozen_fp8_backend_pref()
    min_m = frozen_fp8_min_m(default=auto_min_m)
    req_nvfp4 = nvfp4_bwd_mode()

    if not model_qualified:
        ce_mode = resolve_ce_mode(
            ce_pref, fp8_mode="off", fp8_backend=None, nvfp4_enabled=False, model_qualified=False
        )
        return ResolvedPrecisionPlan(
            sm_capability=sm_cap,
            requested_fp8_mode=req_fp8,
            fp8_mode="off",
            fp8_backend=None,
            fp8_backend_pref=fp8_pref,
            fp8_min_m=min_m,
            requested_nvfp4_mode=req_nvfp4,
            nvfp4_mode="off",
            nvfp4_roles=frozenset(),
            use_1k_deepgemm_sub=False,
            ce_mode=ce_mode,
            model_qualified=False,
        )

    fp8_be = frozen_fp8_backend(device) if req_fp8 != "off" else None
    eff_fp8 = req_fp8 if fp8_be is not None else "off"
    has_nvfp4 = req_nvfp4 != "off" and supports_nvfp4_adjoint(device)
    eff_nvfp4 = req_nvfp4 if has_nvfp4 else "off"
    nvfp4_roles = nvfp4_roles_for_mode(eff_nvfp4) if has_nvfp4 else frozenset()

    sticky_mxfp8 = has_existing_mxfp8_pack or (
        existing_mxfp8_pack_mode is not None and existing_mxfp8_pack_mode == eff_fp8
    )
    use_1k_dg = should_use_1k_deepgemm_sub(
        backend=fp8_be,
        tokens=tokens,
        backend_pref=fp8_pref,
        deepgemm_available=(fp8_be == "mxfp8" and frozen_fp8_deepgemm_available(device)),
        has_existing_mxfp8_pack=sticky_mxfp8,
    )

    ce_fp8_be = fp8_be if eff_fp8 != "off" else (frozen_fp8_backend(device) if has_nvfp4 else None)
    ce_mode = resolve_ce_mode(
        ce_pref,
        fp8_mode=eff_fp8,
        fp8_backend=ce_fp8_be,
        nvfp4_enabled=has_nvfp4,
        model_qualified=True,
    )

    return ResolvedPrecisionPlan(
        sm_capability=sm_cap,
        requested_fp8_mode=req_fp8,
        fp8_mode=eff_fp8,
        fp8_backend=fp8_be,
        fp8_backend_pref=fp8_pref,
        fp8_min_m=min_m,
        requested_nvfp4_mode=req_nvfp4,
        nvfp4_mode=eff_nvfp4,
        nvfp4_roles=nvfp4_roles,
        use_1k_deepgemm_sub=use_1k_dg,
        ce_mode=ce_mode,
        model_qualified=True,
    )

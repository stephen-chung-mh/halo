"""Single-point capability-projected low-precision execution contract for frozen-base LoRA training.

Projects environment overrides, GPU SM capability, model qualification, and batch geometry once into an immutable
``ResolvedPrecisionPlan`` and named ``PrecisionGraphKey`` shared by decoder dispatch, graph caches, weight shadows,
compressed tile storage, and frozen-head cross-entropy."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from halo.env import env_flag, env_int, env_str
from halo.kernels.lowp import frozen_fp8, nvfp4_adjoint

__all__ = [
    "NVFP4_FWD_MIN_TOKENS",
    "PrecisionGraphKey",
    "ResolvedPrecisionPlan",
    "SM90_SHORT_AUTO_MAX_TOKENS",
    "resolve_ce_mode",
    "resolve_effective_nvfp4_fwd_mode",
    "resolve_int4_gu_enabled",
    "resolve_precision_plan",
    "should_use_1k_deepgemm_sub",
]

NVFP4_FWD_MIN_TOKENS = 512
SM90_SHORT_AUTO_MAX_TOKENS = 1536


def _nvfp4_fwd_min_tokens() -> int:
    return env_int("HALO_NVFP4_FWD_MIN_TOKENS", NVFP4_FWD_MIN_TOKENS)


def _nvfp4_bwd_aug_min_tokens() -> int:
    # Live B200 1024x1 verification showed nvfp4_w_bwd_aug=ON improves both throughput (-0.41 ms) and loss_mean.
    return env_int("HALO_NVFP4_BWD_AUG_MIN_TOKENS", 512)


@dataclass(frozen=True)
class PrecisionGraphKey:
    """Named, immutable precision component of CUDA-graph keys (replaces fragile positional tuples).

    Fields separate high-durability execution mode/capability controls from low-durability packed storage pointers so
    pre-pack graph-pool invalidation and exact replay-key matching cannot drift across merged branches.
    """

    fp8_mode: str
    fp8_backend: str
    sub_backends: tuple[str, str, str, str] = ("", "", "", "")
    nvfp4_bwd_mode: str = "off"
    nvfp4_fwd_mode: str = "off"
    mxfp8_w_aug_requested: bool = False
    mxfp8_w_aug_active: bool = False
    nvfp4_w_aug_requested: bool = False
    nvfp4_w_aug_active: bool = False
    nvfp4_w_bwd_aug_requested: bool = False
    nvfp4_w_bwd_aug_active: bool = False
    bf16_fwd_roles: tuple[str, ...] = ()
    reconstruct_bwd: bool = False
    qkvg_nt_ptr: int = 0
    qkvg_nn_ptr: int = 0
    o_nt_ptr: int = 0
    down_nt_ptr: int = 0
    nvfp4_qkvg_ptr: int = 0

    def needs_pre_pack_clear(
        self,
        *,
        fp8_mode: str,
        fp8_backend: str,
        nvfp4_bwd_mode: str,
        nvfp4_fwd_mode: str,
        mxfp8_w_aug_requested: bool,
        nvfp4_w_aug_requested: bool = False,
        nvfp4_w_bwd_aug_requested: bool = False,
        bf16_fwd_roles: tuple[str, ...] = (),
    ) -> bool:
        """Return True when the captured precision mode diverges from the upcoming step before repacking."""
        if (
            self.fp8_mode != fp8_mode
            or self.nvfp4_bwd_mode != nvfp4_bwd_mode
            or self.nvfp4_w_bwd_aug_requested != nvfp4_w_bwd_aug_requested
            or self.bf16_fwd_roles != bf16_fwd_roles
        ):
            return True
        if fp8_mode != "off":
            return (
                self.fp8_backend != fp8_backend
                or self.nvfp4_fwd_mode != nvfp4_fwd_mode
                or self.mxfp8_w_aug_requested != mxfp8_w_aug_requested
                or self.nvfp4_w_aug_requested != nvfp4_w_aug_requested
            )
        return False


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
    requested_nvfp4_fwd_mode: str = "off"
    nvfp4_fwd_mode: str = "off"
    mxfp8_w_aug: bool = False
    nvfp4_w_aug: bool = False
    nvfp4_w_bwd_aug: bool = False
    int4_gu: bool = False
    bf16_fwd_roles: frozenset[str] = frozenset()

    @property
    def fp8_enabled(self) -> bool:
        return self.fp8_mode != "off" and self.fp8_backend is not None

    @property
    def nvfp4_enabled(self) -> bool:
        return self.nvfp4_mode != "off"

    @property
    def nvfp4_fwd_enabled(self) -> bool:
        return self.nvfp4_fwd_mode != "off"

    @property
    def is_lowp_active(self) -> bool:
        return self.fp8_mode == "all" or self.nvfp4_enabled

    def graph_cache_key_for_tokens(self, tokens: int) -> tuple[str, str, str]:
        """Batch- and device-effective precision triple ``(fp8_mode, fp8_backend, nvfp4_bwd_mode)``."""
        eff_be = (self.fp8_backend or "") if self.fp8_active_for_tokens(tokens) else ""
        return (self.fp8_mode, eff_be, self.nvfp4_mode)

    def mxfp8_w_aug_for_tokens(self, tokens: int) -> bool:
        """Whether MXFP8 W_aug is requested and eligible at ``tokens``."""
        return self.mxfp8_w_aug and self.fp8_active_for_tokens(tokens)

    def nvfp4_w_aug_for_tokens(self, tokens: int) -> bool:
        """Whether bi-scaled NVFP4 W_aug is requested and eligible at ``tokens``."""
        return self.nvfp4_w_aug and self.nvfp4_fwd_enabled and self.fp8_active_for_tokens(tokens)

    def nvfp4_w_bwd_aug_for_tokens(self, tokens: int) -> bool:
        """Whether N-augmented NVFP4 backward adjoint W_bwd_aug is requested and eligible at ``tokens``."""
        return self.nvfp4_w_bwd_aug and self.nvfp4_enabled and self.fp8_active_for_tokens(tokens)

    def fp8_active_for_tokens(self, tokens: int) -> bool:
        return self.fp8_enabled and tokens >= self.fp8_min_m

    def nvfp4_uses(self, role: str) -> bool:
        return role in self.nvfp4_roles


def resolve_effective_nvfp4_fwd_mode(
    *,
    requested_mode: str,
    fp8_mode: str,
    nvfp4_supported: bool,
    tokens: int | None,
    tile_rows: int = 8192,
    existing_nvfp4_fwd_mode: str | None = None,
) -> str:
    """Resolve effective forward NVFP4 mode with 16-alignment and small-token sticky R19 guard.

    Standalone small-token steps (``tokens <= HALO_NVFP4_FWD_MIN_TOKENS``, default ``512``) stay on FP8 to preserve
    ``loss_mean`` headroom unless layers already hold matching shadowed NVFP4-fwd packs from a larger-token step.
    """
    if requested_mode == "off" or fp8_mode != "all" or not nvfp4_supported:
        return "off"
    if tokens is None:
        return requested_mode
    tail_rows = tokens % tile_rows if tile_rows > 0 else 0
    if (tokens % 16 != 0) or (tail_rows % 16 != 0):
        return "off"
    if tokens <= _nvfp4_fwd_min_tokens():
        if existing_nvfp4_fwd_mode == requested_mode:
            return requested_mode
        return "off"
    return requested_mode


def resolve_int4_gu_enabled(
    *,
    fp8_mode: str,
    nvfp4_enabled: bool,
    int8_partial_tiles: bool | None = None,
) -> bool:
    """Resolve Block-32 symmetric INT4 saved ``gate_up`` compression (``auto`` activates only under lowp)."""
    if int8_partial_tiles is None:
        int8_partial_tiles = env_flag("HALO_MUSE_GLIMMER_INT8_PARTIAL_TILES", True)
    if not int8_partial_tiles:
        return False
    raw = (env_str("HALO_MUSE_GLIMMER_INT4_GU", "auto") or "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw == "auto":
        return fp8_mode != "off" or nvfp4_enabled
    raise ValueError(f"Unsupported HALO_MUSE_GLIMMER_INT4_GU={raw!r}; expected auto|0|1")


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
        env_flag("HALO_1K_DEEPGEMM_SUB", True)
        and backend == "mxfp8"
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
    existing_fp8_pack_mode: str | None = None,
    existing_nvfp4_fwd_mode: str | None = None,
    existing_nvfp4_w_bwd_aug: bool = False,
    existing_bf16_fwd_roles: frozenset[str] = frozenset(),
    tile_rows: int = 8192,
    ce_pref: str = "auto",
    model_qualified: bool = True,
    single_gpu: bool = True,
    fp8_backend_override: str | None = None,
) -> ResolvedPrecisionPlan:
    """Project raw low-precision flags onto ``device`` capabilities once per forward lifecycle boundary.

    Guarantees capability-projection idempotence: unsupported backends (for example, Hopper SM90 or GeForce SM120
    under ``HALO_NVFP4_FROZEN_BWD=all``) collapse to ``'off'`` everywhere rather than splitting raw vs effective checks.
    When any flag is ``'auto'``, activation is restricted to qualified single-GPU runs with ``tokens >= fp8_min_m`` so
    non-Muse models, multi-GPU runs, and small-token parity/VLM paths remain exact BF16.
    """
    sm_cap = frozen_fp8.device_sm_capability(device)
    req_fp8 = frozen_fp8.frozen_fp8_mode()
    fp8_pref = frozen_fp8.frozen_fp8_backend_pref()
    min_m = frozen_fp8.frozen_fp8_min_m(default=auto_min_m)
    req_nvfp4 = nvfp4_adjoint.nvfp4_bwd_mode()
    req_nvfp4_fwd = nvfp4_adjoint.nvfp4_fwd_mode()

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
            requested_nvfp4_fwd_mode=req_nvfp4_fwd,
            nvfp4_fwd_mode="off",
            mxfp8_w_aug=False,
            int4_gu=False,
        )

    auto_eligible = single_gpu and (tokens is None or tokens >= min_m)
    sm90_oproj_max_tok = env_int("HALO_SM90_OPROJ_BF16_MAX_TOKENS", SM90_SHORT_AUTO_MAX_TOKENS)
    sticky_full_fp8_no_bf16 = (
        (existing_fp8_pack_mode == "all" and not existing_bf16_fwd_roles)
        or existing_mxfp8_pack_mode == "all"
        or has_existing_mxfp8_pack
    )
    sm90_oproj_bf16_active = bool(
        sm_cap[0] == 9
        and req_fp8 == "auto"
        and auto_eligible
        and sm90_oproj_max_tok > 0
        and tokens is not None
        and tokens <= sm90_oproj_max_tok
        and not sticky_full_fp8_no_bf16
    )
    sm90_short_auto = bool(
        sm_cap[0] == 9
        and req_fp8 == "auto"
        and auto_eligible
        and tokens is not None
        and tokens <= SM90_SHORT_AUTO_MAX_TOKENS
        and not sticky_full_fp8_no_bf16
    )
    if req_fp8 == "auto":
        if sm90_oproj_bf16_active:
            proj_fp8 = "all"
            bf16_fwd_roles: frozenset[str] = frozenset({"o"})
        elif sm90_short_auto:
            proj_fp8 = "bwd"
            bf16_fwd_roles = frozenset()
        else:
            proj_fp8 = "all" if auto_eligible else "off"
            bf16_fwd_roles = frozenset()
    else:
        proj_fp8 = req_fp8
        bf16_fwd_roles = frozenset()
    if fp8_backend_override is not None:
        fp8_be = fp8_backend_override if proj_fp8 != "off" else None
    else:
        fp8_be = frozen_fp8.frozen_fp8_backend(device) if proj_fp8 != "off" else None
    eff_fp8 = proj_fp8 if fp8_be is not None else "off"

    nvfp4_supported = nvfp4_adjoint.supports_nvfp4_adjoint(device)
    proj_nvfp4 = ("all" if auto_eligible else "off") if req_nvfp4 == "auto" else req_nvfp4
    has_nvfp4 = proj_nvfp4 != "off" and nvfp4_supported
    eff_nvfp4 = proj_nvfp4 if has_nvfp4 else "off"
    nvfp4_roles = nvfp4_adjoint.nvfp4_roles_for_mode(eff_nvfp4) if has_nvfp4 else frozenset()

    proj_nvfp4_fwd = req_nvfp4_fwd
    if req_nvfp4_fwd == "auto":
        if not auto_eligible:
            proj_nvfp4_fwd = "off"
        elif existing_nvfp4_fwd_mode in ("mlp_prefix", "mlp_half_gu"):
            # Ragged batches reuse the weight packs chosen on their first eligible pass.
            proj_nvfp4_fwd = existing_nvfp4_fwd_mode
        else:
            full_tile = tokens is not None and 0 < tile_rows <= tokens
            proj_nvfp4_fwd = "mlp_half_gu" if full_tile else "mlp_prefix"
    eff_nvfp4_fwd = resolve_effective_nvfp4_fwd_mode(
        requested_mode=proj_nvfp4_fwd,
        fp8_mode=eff_fp8,
        nvfp4_supported=nvfp4_supported,
        tokens=tokens,
        tile_rows=tile_rows,
        existing_nvfp4_fwd_mode=existing_nvfp4_fwd_mode,
    )
    mxfp8_w_aug = bool(fp8_be == "mxfp8" and eff_fp8 == "all" and frozen_fp8.frozen_fp8_mxfp8_w_aug_enabled())
    nvfp4_w_aug = bool(eff_nvfp4_fwd != "off" and nvfp4_adjoint.nvfp4_w_aug_enabled())
    nvfp4_w_bwd_aug_shape_ok = tokens is None or tokens > _nvfp4_bwd_aug_min_tokens() or existing_nvfp4_w_bwd_aug
    nvfp4_w_bwd_aug = bool(has_nvfp4 and nvfp4_w_bwd_aug_shape_ok and nvfp4_adjoint.nvfp4_w_bwd_aug_enabled())
    int4_gu = resolve_int4_gu_enabled(fp8_mode=eff_fp8, nvfp4_enabled=has_nvfp4)

    sticky_mxfp8 = has_existing_mxfp8_pack or (
        existing_mxfp8_pack_mode is not None and existing_mxfp8_pack_mode == eff_fp8
    )
    use_1k_dg = should_use_1k_deepgemm_sub(
        backend=fp8_be,
        tokens=tokens,
        backend_pref=fp8_pref,
        deepgemm_available=(fp8_be == "mxfp8" and frozen_fp8.frozen_fp8_deepgemm_available(device)),
        has_existing_mxfp8_pack=sticky_mxfp8,
    )

    ce_fp8_be = fp8_be if eff_fp8 != "off" else (frozen_fp8.frozen_fp8_backend(device) if has_nvfp4 else None)
    eff_ce_pref = "off" if (sm90_short_auto and ce_pref == "auto") else ce_pref
    ce_mode = resolve_ce_mode(
        eff_ce_pref,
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
        requested_nvfp4_fwd_mode=req_nvfp4_fwd,
        nvfp4_fwd_mode=eff_nvfp4_fwd,
        mxfp8_w_aug=mxfp8_w_aug,
        nvfp4_w_aug=nvfp4_w_aug,
        nvfp4_w_bwd_aug=nvfp4_w_bwd_aug,
        int4_gu=int4_gu,
        bf16_fwd_roles=(bf16_fwd_roles if eff_fp8 == "all" else frozenset()),
    )

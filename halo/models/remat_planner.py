"""Architecture-agnostic multi-tier activation rematerialization planner and single-slab transient forward arena
for fused transformer decoder layers."""

from __future__ import annotations

import math

import torch

from halo.env import env_str
from halo.kernels.fused_linear_ce import _chunk_rows
from halo.models.activation_offload import TileOffloadSession

# Rematerialization tiers ordered from least to most recomputation:
# 0: save all minimal activations (0% recompute);
# 1: keep attention + o_proj + down_proj, recompute only MLP gate+up;
# 2: full layer recompute except MLP down_proj (saves only x_in + y_down);
# 3: full layer recompute (saves only x_in).
TIER_FULL_SAVE = 0
TIER_ATTN_KEPT_DOWN_EXEMPT = 1
TIER_DOWN_EXEMPT_CKPT = 2
TIER_FULL_CKPT = 3

_MIN_HEADROOM_BYTES = 12 * 1024**3
_HEADROOM_FRACTION = 0.085
_COMPACT_MIN_HEADROOM_BYTES = 4 * 1024**3
_COMPACT_HEADROOM_FRACTION = 0.025
_LARGE_VRAM_BYTES = 150 * 1024**3
_MLP_TILE_TOKENS = 8192


def mlp_tile_tokens_pref(*, default_tile: int = _MLP_TILE_TOKENS) -> int:
    """Return configured MLP tile height (default ``16384`` on Blackwell SM100, ``8192`` elsewhere; explicit overrides)."""
    raw = (env_str("HALO_MUSE_GLIMMER_MLP_TILE_TOKENS", "auto") or "auto").strip().lower()
    if raw in ("", "auto", "0"):
        return default_tile
    if raw == "8192":
        return _MLP_TILE_TOKENS
    if raw == "16384":
        return 16384
    raise ValueError(f"Unsupported HALO_MUSE_GLIMMER_MLP_TILE_TOKENS={raw!r}; expected auto|8192|16384")


class _ForwardTransientArena:
    """Single-slab Gen-0 transient arena reused across all decoder layers during forward and freed before CE.

    Eliminates per-layer ephemeral Default-Pool cavities (``h1``, ``qkvg``, ``gated_attn``, ``x_mid``, ``h2``,
    ``swiglu_out``) inside PyTorch's ``expandable_segments`` allocator. No view of this slab is ever saved for backward.
    """

    @staticmethod
    def estimate_nbytes(
        *,
        tokens: int,
        hidden: int,
        q_cols: int,
        qkvg_cols: int,
        inter: int,
        sw_rows: int,
        element_size: int,
        gu_aug_cols: int = 0,
        o_aug_cols: int = 0,
    ) -> int:
        o_elems = tokens * (q_cols + o_aug_cols)
        qkvg_end = tokens * (hidden + qkvg_cols)
        gated_after_qkvg = (q_cols + o_aug_cols) > hidden
        n_attn = (qkvg_end + o_elems) if gated_after_qkvg else max(qkvg_end, o_elems)
        h2_elems = tokens * (hidden + gu_aug_cols)
        n_mlp = tokens * hidden + h2_elems + sw_rows * inter
        return max(n_attn, n_mlp) * element_size

    def __init__(
        self,
        *,
        tokens: int,
        hidden: int,
        q_cols: int,
        qkvg_cols: int,
        inter: int,
        sw_rows: int,
        device: torch.device,
        dtype: torch.dtype,
        gu_aug_cols: int = 0,
        o_aug_cols: int = 0,
    ) -> None:
        o_elems = tokens * (q_cols + o_aug_cols)
        qkvg_end = tokens * (hidden + qkvg_cols)
        gated_after_qkvg = (q_cols + o_aug_cols) > hidden
        n_attn = (qkvg_end + o_elems) if gated_after_qkvg else max(qkvg_end, o_elems)
        h2_elems = tokens * (hidden + gu_aug_cols)
        n_mlp = tokens * hidden + h2_elems + sw_rows * inter
        total_elems = max(n_attn, n_mlp)
        self.slab = torch.empty((total_elems,), device=device, dtype=dtype)
        self.nbytes = int(self.slab.numel() * self.slab.element_size())
        self.h1 = self.slab[: tokens * hidden].view(tokens, hidden)
        self.qkvg = self.slab[tokens * hidden : qkvg_end].view(tokens, qkvg_cols)
        self.h1_drop = (
            self.slab[qkvg_end : qkvg_end + tokens * hidden].view(tokens, hidden)
            if qkvg_end + tokens * hidden <= total_elems
            else None
        )
        self.prefetched_h1: (
            tuple[
                torch.Tensor | tuple[torch.Tensor, torch.Tensor],
                torch.Tensor | None,
                torch.Tensor,
                tuple[torch.Tensor, torch.Tensor] | None,
            ]
            | None
        ) = None
        self.h1_drop_disjoint_from_ydown = self.h1_drop is not None and qkvg_cols >= hidden
        self.o_aug_cols = o_aug_cols
        gated_start = qkvg_end if gated_after_qkvg else 0
        self.gated_aug = self.slab[gated_start : gated_start + o_elems].view(tokens, q_cols + o_aug_cols)
        self.gated_attn = self.gated_aug[:, :q_cols] if o_aug_cols > 0 else self.gated_aug
        if not gated_after_qkvg and qkvg_end + tokens * q_cols <= total_elems:
            self.o_drop_buf = self.slab[qkvg_end : qkvg_end + tokens * q_cols].view(tokens, q_cols)
            self.o_drop_disjoint_from_qkvg = True
            self.o_drop_disjoint_from_gate = True
        elif not gated_after_qkvg and qkvg_cols >= 2 * q_cols:
            # Dead Q prefix of qkvg: row-for-row byte-disjoint from trailing gate_view = qkvg[:, qkvg_cols - q_cols:]
            # and bounding-box disjoint from gated_attn at slab offset 0 (0 extra HBM bytes at 32k / 16kx2).
            self.o_drop_buf = self.qkvg[:, :q_cols]
            self.o_drop_disjoint_from_qkvg = False
            self.o_drop_disjoint_from_gate = True
        elif not gated_after_qkvg and tokens * hidden + tokens * q_cols <= total_elems:
            self.o_drop_buf = self.slab[tokens * hidden : tokens * hidden + tokens * q_cols].view(tokens, q_cols)
            self.o_drop_disjoint_from_qkvg = False
            self.o_drop_disjoint_from_gate = False
        else:
            self.o_drop_buf = None
            self.o_drop_disjoint_from_qkvg = False
            self.o_drop_disjoint_from_gate = False
        self.x_mid = self.slab[: tokens * hidden].view(tokens, hidden)
        self.gu_aug_cols = gu_aug_cols
        self.h2_aug = self.slab[tokens * hidden : tokens * hidden + h2_elems].view(tokens, hidden + gu_aug_cols)
        self.h2 = self.h2_aug[:, :hidden] if gu_aug_cols > 0 else self.h2_aug
        self.sw_rows = sw_rows
        sw_start = tokens * hidden + h2_elems
        sw_end = sw_start + sw_rows * inter
        self.sw_buf = self.slab[sw_start:sw_end].view(sw_rows, inter)
        y_down_tail_start = sw_end
        if y_down_tail_start + tokens * hidden <= total_elems:
            self.y_down = self.slab[y_down_tail_start : y_down_tail_start + tokens * hidden].view(tokens, hidden)
            self.y_down_disjoint = True
        else:
            self.y_down = self.slab[tokens * hidden : 2 * tokens * hidden].view(tokens, hidden)
            self.y_down_disjoint = False
        # Tail of sw_buf holds full-sequence h2_drop with zero extra bytes, disjoint from sw_buf[:mlp_tile] at 16k.
        self.h2_drop_full = (
            self.slab[sw_end - tokens * hidden : sw_end].view(tokens, hidden)
            if sw_rows * inter >= tokens * hidden
            else None
        )
        h2_drop_rows = min(tokens, max(0, (total_elems - sw_start) // hidden))
        self.h2_drop = (
            self.slab[sw_start : sw_start + h2_drop_rows * hidden].view(h2_drop_rows, hidden)
            if h2_drop_rows > 0
            else None
        )
        tiled_drop_cap = (y_down_tail_start - sw_start) // hidden if self.y_down_disjoint else h2_drop_rows
        tiled_drop_rows = min(h2_drop_rows, max(0, tiled_drop_cap))
        self.h2_drop_tiled = (
            self.h2_drop[:tiled_drop_rows] if (self.h2_drop is not None and tiled_drop_rows > 0) else None
        )


def _tier_cost_components(
    *,
    tokens: int,
    hidden_size: int,
    q_dim: int,
    kv_dim: int,
    inter_dim: int,
    n_q_heads: int,
    element_size: int,
    lora_rank: int,
    swa_fa_recompute: bool,
    save_tier1_lora_h: bool = True,
    gate_pre_u8: bool = False,
) -> tuple[int, int, int, int, int, int]:
    bytes_h = tokens * hidden_size * element_size
    bytes_q = tokens * q_dim * element_size
    bytes_gate = tokens * q_dim if gate_pre_u8 else bytes_q
    bytes_kv = tokens * kv_dim * element_size
    bytes_i = tokens * inter_dim * element_size
    bytes_r = tokens * lora_rank * element_size
    b3 = bytes_h
    b2 = 2 * bytes_h
    n_kv_heads = kv_dim * n_q_heads // q_dim
    stats_bytes = 4 * tokens * (2 * n_q_heads + n_kv_heads + 4)
    base_attn = 3 * bytes_h + 2 * bytes_q + bytes_gate + 2 * bytes_kv + stats_bytes
    b1 = base_attn + (7 if save_tier1_lora_h else 4) * bytes_r
    b0 = base_attn + 7 * bytes_r + 2 * bytes_i
    swa_attn_out_savings = (bytes_q + 4 * tokens * n_q_heads) if swa_fa_recompute else 0
    return bytes_h, b3, b2, b1, b0, swa_attn_out_savings


def used_tier_bytes(
    tiers: list[int],
    layer_types: tuple[str, ...] | list[str],
    *,
    tokens: int,
    hidden_size: int,
    q_dim: int,
    kv_dim: int,
    inter_dim: int,
    n_q_heads: int,
    element_size: int,
    lora_rank: int = 64,
    invertible_post_mlp: frozenset[int] = frozenset(),
    swa_fa_recompute: bool = False,
    save_tier1_lora_h: bool = True,
    gate_pre_u8: bool = False,
) -> int:
    """Return exact activation bytes charged by ``resolve_layer_tiers`` for ``tiers``."""
    bytes_h, b3, b2, b1, b0, swa_attn_out_savings = _tier_cost_components(
        tokens=tokens,
        hidden_size=hidden_size,
        q_dim=q_dim,
        kv_dim=kv_dim,
        inter_dim=inter_dim,
        n_q_heads=n_q_heads,
        element_size=element_size,
        lora_rank=lora_rank,
        swa_fa_recompute=swa_fa_recompute,
        save_tier1_lora_h=save_tier1_lora_h,
        gate_pre_u8=gate_pre_u8,
    )
    num_layers = len(tiers)
    base_costs = (b0, b1, b2, b3)
    used = 0
    for i, t in enumerate(tiers):
        used += base_costs[t]
        if t <= TIER_ATTN_KEPT_DOWN_EXEMPT:
            if i + 1 < num_layers and i in invertible_post_mlp:
                used -= bytes_h
            if layer_types[i] != "full_attention":
                used -= swa_attn_out_savings
    return used


def resolve_layer_tiers(
    num_layers: int,
    layer_types: tuple[str, ...] | list[str],
    *,
    tokens: int,
    hidden_size: int,
    q_dim: int,
    kv_dim: int,
    inter_dim: int,
    n_q_heads: int,
    element_size: int,
    available_bytes: int,
    lora_rank: int = 64,
    override: int | None = None,
    invertible_post_mlp: frozenset[int] = frozenset(),
    swa_fa_recompute: bool = False,
    prefer_local_tier0: bool = False,
    max_tier0: int | None = None,
    save_tier1_lora_h: bool = True,
    gate_pre_u8: bool = False,
) -> list[int]:
    """Select per-layer rematerialization tier (0..3) maximizing FLOPs saved per activation byte within
    ``available_bytes``, prioritizing full-attention (NoPE) layers for attention retention."""
    if override is not None:
        return [override] * num_layers
    bytes_h, b3, b2, b1, b0, swa_attn_out_savings = _tier_cost_components(
        tokens=tokens,
        hidden_size=hidden_size,
        q_dim=q_dim,
        kv_dim=kv_dim,
        inter_dim=inter_dim,
        n_q_heads=n_q_heads,
        element_size=element_size,
        lora_rank=lora_rank,
        swa_fa_recompute=swa_fa_recompute,
        save_tier1_lora_h=save_tier1_lora_h,
        gate_pre_u8=gate_pre_u8,
    )

    tiers = [TIER_FULL_CKPT] * num_layers
    used = num_layers * b3
    if used >= available_bytes:
        return tiers

    # Step 1: upgrade all layers to Tier 2 (down_proj-exempt, highest FLOPs/byte).
    delta_32 = b2 - b3
    for i in range(num_layers):
        if used + delta_32 <= available_bytes:
            tiers[i] = TIER_DOWN_EXEMPT_CKPT
            used += delta_32

    # Step 2: upgrade to Tier 1 (attention-kept + down_proj-exempt), full-attention layers first.
    delta_21 = b1 - b2
    full_indices = [i for i in range(num_layers) if layer_types[i] == "full_attention"]
    local_indices = [i for i in range(num_layers) if layer_types[i] != "full_attention"]
    for i in (*full_indices, *local_indices):
        # Every next fused layer saves its input. The final output has no guaranteed decoder owner.
        inv_save = bytes_h if i + 1 < num_layers and i in invertible_post_mlp else 0
        swa_save = swa_attn_out_savings if layer_types[i] != "full_attention" else 0
        cost = delta_21 - inv_save - swa_save
        if tiers[i] == TIER_DOWN_EXEMPT_CKPT and used + cost <= available_bytes:
            tiers[i] = TIER_ATTN_KEPT_DOWN_EXEMPT
            used += cost

    # Step 3: upgrade to Tier 0 (0% recomputation) while headroom remains.
    # Under paired 3-tile Full / 2-tile SWA offload, keep the terminal layer resident first (peak backward reuse)
    # and upgrade SWA layers before earlier Full layers (2 tile replays saved vs 1 per layer).
    delta_10 = b0 - b1
    if prefer_local_tier0 and num_layers > 0:
        last = num_layers - 1
        tier0_order = (
            last,
            *(i for i in local_indices if i != last),
            *(i for i in full_indices if i != last),
        )
    else:
        tier0_order = (*full_indices, *local_indices)
    n_t0 = 0
    for i in tier0_order:
        if max_tier0 is not None and n_t0 >= max_tier0:
            break
        if tiers[i] == TIER_ATTN_KEPT_DOWN_EXEMPT and used + delta_10 <= available_bytes:
            tiers[i] = TIER_FULL_SAVE
            used += delta_10
            n_t0 += 1

    return tiers


def resolve_partial_resident_tiles(
    tiers: list[int],
    *,
    tokens: int,
    tile_rows: int,
    tile_bytes: int,
    spare_bytes: int,
    offload_session: TileOffloadSession | None,
    allow_single_tile: bool = False,
) -> list[tuple[int, ...]]:
    """Assign spare HBM tile slots directly to uncovered (replayed) MLP tiles on Tier-1 layers.

    Spreads slots round-robin deepest-layer-first and highest-tile-index-first so every HBM tile eliminates
    one full MLP tile replay without overlapping any PCIe-offloaded tile."""
    num_layers = len(tiers)
    assigned: list[list[int]] = [[] for _ in range(num_layers)]
    too_few_tokens = tokens < tile_rows if allow_single_tile else tokens <= tile_rows
    if spare_bytes < tile_bytes or tile_bytes <= 0 or too_few_tokens:
        return [() for _ in range(num_layers)]
    n_tiles = math.ceil(tokens / tile_rows)
    slots = spare_bytes // tile_bytes
    tile_order = (*range(2, n_tiles), *range(min(2, n_tiles) - 1, -1, -1))
    uncovered: list[tuple[int, list[int]]] = []
    for li in range(num_layers - 1, -1, -1):
        if tiers[li] != TIER_ATTN_KEPT_DOWN_EXEMPT:
            continue
        has_off = offload_session is not None and offload_session.has_layer(li)
        tiles = [ti for ti in tile_order if (not has_off) or offload_session.replays_tile(ti, li)]
        if tiles:
            uncovered.append((li, tiles))
    while slots > 0 and uncovered:
        next_round: list[tuple[int, list[int]]] = []
        for li, tiles in uncovered:
            if slots <= 0:
                break
            assigned[li].append(tiles.pop(0))
            slots -= 1
            if tiles:
                next_round.append((li, tiles))
        uncovered = next_round
    return [tuple(sorted(ts)) for ts in assigned]


def resolve_mixed_int8_tier0_cap(
    tiers: list[int],
    layer_types: tuple[str, ...] | list[str],
    *,
    tokens: int,
    tile_rows: int,
    hidden_size: int,
    q_dim: int,
    kv_dim: int,
    inter_dim: int,
    n_q_heads: int,
    element_size: int,
    available_bytes: int,
    raw_tile_bytes: int,
    int8_tile_bytes: int,
    stage_deduct_bytes: int = 0,
    lora_rank: int = 64,
    invertible_post_mlp: frozenset[int] = frozenset(),
    save_tier1_lora_h: bool = True,
    allow_single_tile: bool = False,
    gate_pre_u8: bool = False,
) -> tuple[int | None, int | None]:
    """Solve the HBM-first mixed-precision ``(tier0_cap, max_offload_layers)`` allocation on BF16 Tier-0 overflow.

    When all layers fit Tier 1 without SWA replay but overflow uncompressed BF16 Tier 0 (e.g. ``16384`` tokens on
    141 GiB Hopper or ``20480``/``24576`` on 180 GiB Blackwell), keeping as many layers as possible resident in HBM
    via Block-128 INT8 tiles eliminates PCIe offload first, then upgrades remaining headroom to exact BF16 Tier 0.
    Returns ``(None, None)`` when greedy BF16 Tier 0 already fits or cannot be strictly improved.
    """
    n_layers = len(tiers)
    too_few_tokens = tokens < tile_rows if allow_single_tile else tokens <= tile_rows
    if (
        n_layers <= 0
        or too_few_tokens
        or all(t == TIER_FULL_SAVE for t in tiers)
        or any(t > TIER_ATTN_KEPT_DOWN_EXEMPT for t in tiers)
    ):
        return None, None
    n_tiles = math.ceil(tokens / tile_rows)
    layer_bf16_bytes = tokens * 2 * inter_dim * element_size
    layer_int8_bytes = n_tiles * int8_tile_bytes
    if layer_int8_bytes <= 0 or layer_int8_bytes >= layer_bf16_bytes:
        return None, None
    used_t1_all = used_tier_bytes(
        [TIER_ATTN_KEPT_DOWN_EXEMPT] * n_layers,
        layer_types,
        tokens=tokens,
        hidden_size=hidden_size,
        q_dim=q_dim,
        kv_dim=kv_dim,
        inter_dim=inter_dim,
        n_q_heads=n_q_heads,
        element_size=element_size,
        lora_rank=lora_rank,
        invertible_post_mlp=invertible_post_mlp,
        swa_fa_recompute=False,
        save_tier1_lora_h=save_tier1_lora_h,
        gate_pre_u8=gate_pre_u8,
    )
    spare_from_t1 = available_bytes - used_t1_all - raw_tile_bytes
    if spare_from_t1 >= n_layers * layer_int8_bytes:
        k_bf16 = min(n_layers, (spare_from_t1 - n_layers * layer_int8_bytes) // (layer_bf16_bytes - layer_int8_bytes))
        return k_bf16, 0
    n_t0_bf16 = sum(1 for t in tiers if t == TIER_FULL_SAVE)
    n_hbm_int8 = max(0, (spare_from_t1 - max(0, stage_deduct_bytes)) // layer_int8_bytes)
    if n_hbm_int8 > n_t0_bf16:
        return 0, n_layers - n_hbm_int8
    return None, None


def resolve_swa_fa_recompute_flags(
    tiers: list[int],
    layer_types: tuple[str, ...] | list[str],
    *,
    swa_fa_recompute: bool,
    swa_attn_out_bytes: int,
    spare_bytes: int,
) -> list[bool]:
    """Restore saved ``attn_out``/``attn_lse`` on sliding-window layers from spare headroom after tile planning,
    deepest layers first, keeping FlashAttention replay only on remaining SWA layers."""
    flags = [
        swa_fa_recompute and (t <= TIER_ATTN_KEPT_DOWN_EXEMPT) and (layer_types[i] != "full_attention")
        for i, t in enumerate(tiers)
    ]
    if not swa_fa_recompute or swa_attn_out_bytes <= 0 or spare_bytes < swa_attn_out_bytes:
        return flags
    rem = spare_bytes
    for i in range(len(tiers) - 1, -1, -1):
        if flags[i] and rem >= swa_attn_out_bytes:
            flags[i] = False
            rem -= swa_attn_out_bytes
    return flags


def resolve_x_mid_retention(
    tiers: list[int],
    *,
    tokens: int,
    hidden_size: int,
    q_dim: int,
    kv_dim: int,
    inter_dim: int,
    n_q_heads: int,
    element_size: int,
    available_bytes: int,
    lora_rank: int = 64,
    layer_types: tuple[str, ...] | list[str] | None = None,
    invertible_post_mlp: frozenset[int] = frozenset(),
    swa_fa_recompute: bool = False,
    gate_pre_u8: bool = False,
) -> list[bool]:
    """Pareto Step 4: retain ``x_mid`` on Tier-0 layers strictly from spare headroom left after all higher-value
    attention/MLP tier upgrades (never downgrading any layer's ``gate_up`` or attention tier)."""
    save_x_mid = [False] * len(tiers)
    if not any(t == TIER_FULL_SAVE for t in tiers):
        return save_x_mid
    bytes_h = tokens * hidden_size * element_size
    used = used_tier_bytes(
        tiers,
        layer_types if layer_types is not None else ("full_attention",) * len(tiers),
        tokens=tokens,
        hidden_size=hidden_size,
        q_dim=q_dim,
        kv_dim=kv_dim,
        inter_dim=inter_dim,
        n_q_heads=n_q_heads,
        element_size=element_size,
        lora_rank=lora_rank,
        invertible_post_mlp=invertible_post_mlp,
        swa_fa_recompute=swa_fa_recompute,
        gate_pre_u8=gate_pre_u8,
    )
    for i, t in enumerate(tiers):
        if t == TIER_FULL_SAVE and used + bytes_h <= available_bytes:
            save_x_mid[i] = True
            used += bytes_h
    return save_x_mid


def _prefix_liveness_workspace_bytes(
    *,
    tokens: int,
    hidden_size: int,
    q_dim: int,
    kv_dim: int,
    inter_dim: int,
    vocab_size: int,
    element_size: int,
    device: torch.device | None = None,
    tile_rows: int = _MLP_TILE_TOKENS,
    prefer_mxfp8_chunk: bool = False,
) -> int:
    """Peak transient scratch across time-disjoint CE, attention-backward, and tiled-MLP-backward phases."""
    ce_rows = _chunk_rows(
        tokens, vocab_size, total_tokens=tokens, device=device, prefer_mxfp8_chunk=prefer_mxfp8_chunk
    )
    ce_scratch = ce_rows * vocab_size * element_size + 2 * tokens * hidden_size * element_size
    attn_bwd_scratch = tokens * (5 * q_dim + 2 * kv_dim) * element_size
    # With in-place d_h2=d_y_down and deferred terminal x_mid, peak tiled MLP holds tile d_sw+d_gu plus 2 hidden slabs.
    mlp_tile_scratch = min(tokens, tile_rows) * 3 * inter_dim * element_size + 2 * tokens * hidden_size * element_size
    return max(ce_scratch, attn_bwd_scratch, mlp_tile_scratch)


def _available_activation_bytes(
    device: torch.device,
    *,
    tokens: int,
    hidden_size: int,
    q_dim: int,
    kv_dim: int,
    inter_dim: int,
    vocab_size: int,
    element_size: int,
    compact_margin: bool = False,
    tile_rows: int = _MLP_TILE_TOKENS,
    prefer_mxfp8_chunk: bool = False,
    fwd_arena_bytes: int = 0,
    arena_allocated: bool = False,
) -> int:
    if device.type != "cuda":
        return 1 << 60
    total = torch.cuda.get_device_properties(device).total_memory
    allocated = torch.cuda.memory_allocated(device)
    peak_scratch = _prefix_liveness_workspace_bytes(
        tokens=tokens,
        hidden_size=hidden_size,
        q_dim=q_dim,
        kv_dim=kv_dim,
        inter_dim=inter_dim,
        vocab_size=vocab_size,
        element_size=element_size,
        device=device,
        tile_rows=tile_rows,
        prefer_mxfp8_chunk=prefer_mxfp8_chunk,
    )
    if compact_margin:
        base_margin = max(_COMPACT_MIN_HEADROOM_BYTES, int(total * _COMPACT_HEADROOM_FRACTION))
    else:
        base_margin = max(_MIN_HEADROOM_BYTES, int(total * _HEADROOM_FRACTION))
    # Forward transient arena is freed before CE and backward; credit half to leave slack for caching-allocator
    # size-class fragmentation while keeping pre/post-allocation budgets strictly identical.
    if fwd_arena_bytes > 0:
        credit = min(fwd_arena_bytes // 2, peak_scratch)
        effective_scratch = peak_scratch - credit if arena_allocated else fwd_arena_bytes + peak_scratch - credit
    else:
        effective_scratch = peak_scratch
    headroom = base_margin + effective_scratch
    return max(0, total - allocated - headroom)


def resolve_adaptive_mlp_tile_tokens(
    requested_tile: int,
    *,
    n_layers: int,
    layer_types: tuple[str, ...] | list[str],
    tokens: int,
    hidden_size: int,
    q_dim: int,
    kv_dim: int,
    inter_dim: int,
    n_q_heads: int,
    element_size: int,
    available_bytes_for_tile: int,
    packed_tile_bytes: int,
    lora_rank: int = 64,
    invertible_post_mlp: frozenset[int] = frozenset(),
    use_int4_gu: bool = False,
    gate_pre_u8: bool = False,
) -> int:
    """Promote ``mlp_tile`` to ``requested_tile`` (e.g. ``16384``) only when all layers fit resident in HBM with zero
    PCIe offload and zero uneven tail tiles; otherwise fall back cleanly to ``_MLP_TILE_TOKENS`` (``8192``)."""
    if (
        requested_tile <= _MLP_TILE_TOKENS
        or not use_int4_gu
        or n_layers <= 0
        or tokens < requested_tile
        or tokens % requested_tile != 0
        or packed_tile_bytes <= 0
    ):
        return _MLP_TILE_TOKENS
    used_t1_all = used_tier_bytes(
        [TIER_ATTN_KEPT_DOWN_EXEMPT] * n_layers,
        layer_types,
        tokens=tokens,
        hidden_size=hidden_size,
        q_dim=q_dim,
        kv_dim=kv_dim,
        inter_dim=inter_dim,
        n_q_heads=n_q_heads,
        element_size=element_size,
        lora_rank=lora_rank,
        invertible_post_mlp=invertible_post_mlp,
        swa_fa_recompute=False,
        save_tier1_lora_h=True,
        gate_pre_u8=gate_pre_u8,
    )
    raw_tile_bytes = requested_tile * 2 * inter_dim * element_size
    n_tiles = tokens // requested_tile
    total_needed = used_t1_all + raw_tile_bytes + n_layers * n_tiles * packed_tile_bytes
    return requested_tile if available_bytes_for_tile >= total_needed else _MLP_TILE_TOKENS

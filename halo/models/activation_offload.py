"""Pooled, bandwidth- and memory-budgeted double-buffered async PCIe tile offload for decoder activation streaming."""

from __future__ import annotations

import logging
import math
import threading
from bisect import bisect_right
from collections.abc import Iterable
from contextlib import nullcontext
from itertools import chain

import torch

from halo.env import env_flag, env_str

logger = logging.getLogger(__name__)

_DEFAULT_MAX_HOST_GIB = 130.0
_MAX_HOST_BLOCK_BYTES = 8 << 30
_HOST_AVAIL_FRACTION = 0.50
_POOL_LOCK = threading.Lock()
_device_pools: dict[int, PinnedTileOffloadPool] = {}


def activation_offload_enabled() -> bool:
    """Toggle pooled async PCIe activation tile streaming via ``HALO_MUSE_GLIMMER_ACTIVATION_OFFLOAD``."""
    return env_flag("HALO_MUSE_GLIMMER_ACTIVATION_OFFLOAD", True)


def _max_host_offload_bytes() -> int:
    raw = (env_str("HALO_OFFLOAD_MAX_HOST_GIB", "") or "").strip()
    cap_gib = _DEFAULT_MAX_HOST_GIB
    if raw:
        try:
            cap_gib = max(0.0, float(raw))
        except ValueError:
            cap_gib = _DEFAULT_MAX_HOST_GIB
    cap_bytes = int(cap_gib * (1024**3))
    avail = _available_host_ram_bytes()
    if avail is not None:
        cap_bytes = min(cap_bytes, int(avail * _HOST_AVAIL_FRACTION))
    return max(0, cap_bytes)


def _available_host_ram_bytes() -> int | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        return None
    return None


def _pinned_slab_blocks(count: int, slab_bytes: int, budget: int) -> list[tuple[int, int]]:
    """Pack as many tiles as fit into PyTorch's power-of-two pinned host blocks."""
    smallest = 1 << (slab_bytes - 1).bit_length()
    size = max(smallest, _MAX_HOST_BLOCK_BYTES)
    bins = []
    while size >= smallest:
        bins.append((size // smallest, size // slab_bytes))
        size //= 2

    def capacity(units: int) -> int:
        # Combining two equal-sized blocks never reduces the number of contiguous tiles they hold.
        tiles = 0
        for block_units, per_block in bins:
            number, units = divmod(units, block_units)
            tiles += number * per_block
        return tiles

    high = min(count, budget // smallest)
    if high <= 0:
        return []
    target = min(count, capacity(high))
    low = (target * slab_bytes + smallest - 1) // smallest
    while low < high:
        mid = (low + high) // 2
        if capacity(mid) >= target:
            high = mid
        else:
            low = mid + 1

    blocks = []
    for block_units, per_block in bins:
        number, low = divmod(low, block_units)
        for _ in range(number):
            tiles = min(target, per_block)
            blocks.append((tiles, block_units * smallest))
            target -= tiles
    return blocks


class PinnedTileOffloadPool:
    """Device-owned pool of reusable pinned host tile slabs and a 2-slot GPU staging ring.

    Charges the rounded backing blocks against the host-memory cap and reuses their contiguous tile slices.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.copy_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self._lock = threading.Lock()
        self._stage_in_use = False
        self._clear_pending = False
        self._free_slabs: dict[tuple[int, int, torch.dtype], list[torch.Tensor]] = {}
        self._total_pinned_bytes: int = 0
        self._gpu_stage_key: tuple[int, int, torch.dtype] | None = None
        self._gpu_stage: tuple[torch.Tensor, torch.Tensor] | None = None
        self._gpu_extra_slot: torch.Tensor | None = None
        self._gpu_consumed: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        self._gpu_d2h_slot: list[torch.cuda.Event | None] = [None, None]

    @property
    def total_pinned_bytes(self) -> int:
        return self._total_pinned_bytes

    def has_gpu_stage(self, tile_rows: int, cols: int, dtype: torch.dtype) -> bool:
        return self._gpu_stage is not None and self._gpu_stage_key == (tile_rows, cols, dtype)

    def ensure_gpu_stage(
        self, tile_rows: int, cols: int, dtype: torch.dtype
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.cuda.Event, torch.cuda.Event]]:
        if not self.has_gpu_stage(tile_rows, cols, dtype):
            self._gpu_stage = (
                torch.empty((tile_rows, cols), device=self.device, dtype=dtype),
                torch.empty((tile_rows, cols), device=self.device, dtype=dtype),
            )
            self._gpu_extra_slot = None
            self._gpu_stage_key = (tile_rows, cols, dtype)
            if self.device.type == "cuda":
                e0 = torch.cuda.Event()
                e1 = torch.cuda.Event()
                cur = torch.cuda.current_stream(self.device)
                e0.record(cur)
                e1.record(cur)
                self._gpu_consumed = (e0, e1)
            else:
                self._gpu_consumed = None  # type: ignore[assignment]
            self._gpu_d2h_slot = [None, None]
        return self._gpu_stage, self._gpu_consumed  # type: ignore[return-value]

    def ensure_extra_gpu_slot(self, tile_rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
        """Return a persistent third Stream-0 staging slot so writer-3 never leaks via per-step ``record_stream``."""
        self.ensure_gpu_stage(tile_rows, cols, dtype)
        if self._gpu_extra_slot is None:
            assert self._gpu_stage is not None
            self._gpu_extra_slot = torch.empty_like(self._gpu_stage[0])
        if len(self._gpu_d2h_slot) == 2:
            self._gpu_d2h_slot.append(None)
        return self._gpu_extra_slot

    def release_gpu_stage(self) -> None:
        """Free idle GPU staging buffers when a step transitions back to 100% resident layers."""
        with self._lock:
            if self._stage_in_use or self._gpu_stage is None:
                return
            if self.copy_stream is not None:
                self.copy_stream.synchronize()
            self._gpu_stage = None
            self._gpu_extra_slot = None
            self._gpu_stage_key = None
            self._gpu_consumed = None
            self._gpu_d2h_slot = [None, None]

    def lease_host_slabs(
        self, count: int, tile_rows: int, cols: int, dtype: torch.dtype, *, max_host_bytes: int | None = None
    ) -> list[torch.Tensor]:
        """Lease up to ``count`` pinned host slabs of shape ``(tile_rows, cols)``, growing within ``max_host_bytes``."""
        if count <= 0:
            return []
        key = (tile_rows, cols, dtype)
        slab_bytes = tile_rows * cols * torch.empty((), dtype=dtype).element_size()
        budget = _max_host_offload_bytes() if max_host_bytes is None else max_host_bytes
        leased: list[torch.Tensor] = []
        pin = self.device.type == "cuda"
        with self._lock:
            bucket = self._free_slabs.setdefault(key, [])
            reused = min(count, len(bucket))
            missing = count - reused
            available = max(0, budget - self._total_pinned_bytes)
            if not missing:
                blocks = []
            elif not slab_bytes:
                blocks = [(missing, 0)]
            elif pin:
                blocks = _pinned_slab_blocks(missing, slab_bytes, available)
            else:
                blocks = [(1, slab_bytes)] * min(missing, available // slab_bytes)
            try:
                for _ in range(reused):
                    leased.append(bucket.pop())
                for tiles, charge in blocks:
                    backing = torch.empty((tiles, tile_rows, cols), dtype=dtype, pin_memory=pin)
                    leased.extend(backing.unbind(0))
                    self._total_pinned_bytes += charge
            except BaseException:
                bucket.extend(leased)
                raise
        return leased

    def return_host_slabs(self, tile_rows: int, cols: int, dtype: torch.dtype, slabs: list[torch.Tensor]) -> None:
        if not slabs:
            return
        key = (tile_rows, cols, dtype)
        with self._lock:
            self._free_slabs.setdefault(key, []).extend(slabs)

    def try_lease_stage(self) -> bool:
        with self._lock:
            if self._stage_in_use:
                return False
            self._stage_in_use = True
            return True

    def return_stage(self) -> None:
        with self._lock:
            self._stage_in_use = False
            if self._clear_pending:
                self._clear_idle()

    def _clear_idle(self) -> None:
        self._free_slabs.clear()
        self._total_pinned_bytes = 0
        self._gpu_stage = None
        self._gpu_extra_slot = None
        self._gpu_stage_key = None
        self._gpu_consumed = None
        self._gpu_d2h_slot = [None, None]
        self._clear_pending = False

    def clear(self) -> None:
        with self._lock:
            if self._stage_in_use:
                self._clear_pending = True
            else:
                self._clear_idle()


def get_offload_pool(device: torch.device) -> PinnedTileOffloadPool:
    dev_idx = (
        -1 if device.type != "cuda" else (device.index if device.index is not None else torch.cuda.current_device())
    )
    with _POOL_LOCK:
        pool = _device_pools.get(dev_idx)
        if pool is None:
            pool = PinnedTileOffloadPool(device)
            _device_pools[dev_idx] = pool
        return pool


class TileOffloadSession:
    """Lease the stage for one graph. Backward consumes tiles in increasing token order.

    With tail-only host backing, backward reconstructs the preceding tiles. With terminal retention,
    producers traverse layers in model order and each layer's tiles in `forward_tiles` order.
    """

    def __init__(
        self,
        pool: PinnedTileOffloadPool,
        offloaded_layers: list[int],
        *,
        tokens: int,
        tile_rows: int,
        cols: int,
        dtype: torch.dtype,
        max_host_bytes: int | None = None,
        keep_terminal_tiles: bool = False,
        host_tail_only: bool = False,
        replay_before_streamed: bool = False,
        pair_forward_tiles: bool = False,
        three_tile_layers: frozenset[int] = frozenset(),
        swa_host_first: bool = False,
        host_first_tile_only: bool = False,
        host_first_two_tiles: bool = False,
    ) -> None:
        self.pool = pool
        self.device = pool.device
        self.tokens = tokens
        self.tile_rows = tile_rows
        self.cols = cols
        self.dtype = dtype
        self.n_tiles = math.ceil(tokens / tile_rows)
        self._host_first_two_tiles = host_first_two_tiles and self.n_tiles >= 3
        self._host_first_tile_only = (not self._host_first_two_tiles) and host_first_tile_only and self.n_tiles >= 2
        self._pair_forward_tiles = (
            (not self._host_first_two_tiles)
            and (not self._host_first_tile_only)
            and pair_forward_tiles
            and self.n_tiles == 4
        )
        self._swa_host_first = swa_host_first and self._pair_forward_tiles
        if self._host_first_two_tiles:
            # Double-buffer tiles 0 and 1 on host (slots 0 and 1) so both D2H and H2D hide behind tiles 2..n-1 + attn.
            self._host_tiles = range(0, 2)
        elif self._host_first_tile_only:
            # Back only tile 0 on host in slot 0 while tiles 1..n-1 share slot 1, giving full-layer D2H/H2D overlap.
            self._host_tiles = range(0, 1)
        elif self._pair_forward_tiles:
            # Tiles 1 and 3 can use host backing. Each pair of writers shares an outgoing staging address.
            self._host_tiles = range(1, 4, 2)
        else:
            start = max(0, self.n_tiles - 1) if host_tail_only else 0
            self._host_tiles = range(start, self.n_tiles)
        self._layer_host_tiles: dict[int, range | tuple[int, ...]] = {}
        self._gpu_stage: tuple[torch.Tensor, ...] = ()
        self._gpu_consumed: tuple[torch.cuda.Event, ...] | None = None
        self._next_writer_slot: int | None = None
        all_host = len(self._host_tiles) == self.n_tiles
        self._resident_count = min(2, self.n_tiles) if keep_terminal_tiles and all_host else 0
        self._resident_layer: int | None = None
        self._saved_stage_tiles: tuple[torch.Tensor, ...] = ()
        self._layer_slabs: dict[int, list[torch.Tensor]] = {}
        self._d2h_events: dict[tuple[int, int], torch.cuda.Event] = {}
        self._h2d_events: dict[tuple[int, int], torch.cuda.Event] = {}
        self._slot_keys: list[tuple[int, int] | None] = [None, None]
        self._last_restore: list[torch.cuda.Event | None] = [None, None]
        self._bwd_order: list[int] = []

        self.active_layers: frozenset[int] = frozenset()
        self._owns_stage = False
        self._compute_stream: torch.cuda.Stream | None = None
        if not offloaded_layers or self.n_tiles <= 0 or not pool.try_lease_stage():
            return
        self._owns_stage = True
        try:
            self._prepare(
                offloaded_layers,
                max_host_bytes,
                replay_before_streamed
                and self.n_tiles == 2
                and not host_tail_only
                and not self._host_first_tile_only
                and not self._host_first_two_tiles,
                three_tile_layers if self._pair_forward_tiles else frozenset(),
            )
        except BaseException:
            self.release_all()
            raise
        if not self.active_layers:
            self._return_stage()

    def _prepare(
        self,
        offloaded_layers: list[int],
        max_host_bytes: int | None,
        replay_before_streamed: bool,
        three_tile_layers: frozenset[int],
    ) -> None:
        pool = self.pool
        tile_rows, cols, dtype = self.tile_rows, self.cols, self.dtype
        per_layer = len(self._host_tiles)
        # A newly admitted layer can create a replay opportunity on either side. Preserve the caller's priority.
        costs = [0]
        required = -self._resident_count
        seen: set[int] = set()
        for layer in offloaded_layers:
            required += per_layer
            if replay_before_streamed:
                required -= (layer - 1 in seen) + (layer + 1 in seen)
                seen.add(layer)
            costs.append(required)
        extra_layers = [layer for layer in offloaded_layers if layer in three_tile_layers]
        slabs = pool.lease_host_slabs(
            costs[-1] + len(extra_layers), tile_rows, cols, dtype, max_host_bytes=max_host_bytes
        )
        skip_first: set[int] = set()
        if self._pair_forward_tiles:
            admitted_layers = min(len(offloaded_layers), len(slabs))
            extra = len(slabs) - costs[-1]
            if extra > 0:
                # Rotate only when every layer has two slabs and at least one can use a third.
                self._next_writer_slot = 0
                base_pair = (0, 1) if self._swa_host_first else (0, 2)
                self._layer_host_tiles = dict.fromkeys(offloaded_layers, base_pair)
                for rank, layer in enumerate(extra_layers):
                    self._layer_host_tiles[layer] = (0, 1, 3) if rank < extra else (0, 1)
            else:
                upgraded = len(slabs) - admitted_layers
                skip_first = set(offloaded_layers[upgraded:admitted_layers])
        else:
            admitted_layers = bisect_right(costs, len(slabs)) - 1
            remainder = slabs[costs[admitted_layers] :]
            if remainder:
                pool.return_host_slabs(tile_rows, cols, dtype, remainder)
        admitted = sorted(offloaded_layers[:admitted_layers])
        if replay_before_streamed:
            skip_first = {a for a, b in zip(admitted, admitted[1:], strict=False) if b == a + 1}
        if self._resident_count and admitted:
            self._resident_layer = admitted[-1]
        start = 0
        for li in admitted:
            tiles = self._layer_host_tiles.setdefault(
                li, self._host_tiles[1:] if li in skip_first else self._host_tiles
            )
            count = len(tiles)
            if li == self._resident_layer:
                count -= self._resident_count
            self._layer_slabs[li] = slabs[start : start + count]
            start += count
        self._bwd_order = list(reversed(admitted))
        self.active_layers = frozenset(admitted)
        if self.active_layers:
            if pool.copy_stream is not None:
                self._compute_stream = torch.cuda.current_stream(self.device)
                self._compute_stream.wait_stream(pool.copy_stream)
            stage, self._gpu_consumed = pool.ensure_gpu_stage(tile_rows, cols, dtype)
            self._gpu_stage = stage
            if self._next_writer_slot is not None:
                self._gpu_stage = (*stage, pool.ensure_extra_gpu_slot(tile_rows, cols, dtype))
            if self._compute_stream is not None:
                for slot in self._gpu_stage:
                    slot.record_stream(self._compute_stream)
                    slot.record_stream(pool.copy_stream)

    def has_layer(self, layer_idx: int) -> bool:
        return layer_idx in self._layer_slabs

    def replays_tile(self, tile_idx: int, layer_idx: int | None = None) -> bool:
        tiles = self._host_tiles if layer_idx is None else self._layer_host_tiles.get(layer_idx, self._host_tiles)
        return tile_idx not in tiles

    def forward_tiles(self, layer_idx: int) -> Iterable[int]:
        """Produce the first backward tiles last so they can remain in the two stage slots."""
        if layer_idx == self._resident_layer:
            kept = range(self._resident_count)
            return chain(range(self._resident_count, self.n_tiles), reversed(kept) if self.n_tiles % 2 else kept)
        if (
            self.n_tiles == 2
            and len(self.active_layers) == 2
            and self._resident_layer == layer_idx + 1
            and self.replays_tile(0, layer_idx)
        ):
            # Start the only host copy before computing the tile that backward will replay.
            return (1, 0)
        return range(self.n_tiles)

    def _host_slab(self, layer_idx: int, tile_idx: int) -> torch.Tensor:
        if layer_idx == self._resident_layer:
            tile_idx -= self._resident_count
            if tile_idx < 0:
                raise RuntimeError("The resident activation tile has not been produced")
        return self._layer_slabs[layer_idx][self._layer_host_tiles[layer_idx].index(tile_idx)]

    def _forward_slot(self, tile_idx: int) -> int:
        if self._next_writer_slot is not None:
            return self._next_writer_slot
        if self._host_first_tile_only:
            return 0 if tile_idx == 0 else 1
        return tile_idx // 2 if self._pair_forward_tiles else tile_idx & 1

    def acquire_fwd_slot(self, layer_idx: int, tile_idx: int, rows: int) -> torch.Tensor:
        """Wait for any prior D2H reading ``gpu_stage[slot]`` and return the slice view for writing."""
        return self._acquire_write_slot(self._forward_slot(tile_idx), rows)

    def _acquire_write_slot(self, slot: int, rows: int) -> torch.Tensor:
        if self._resident_layer is not None and self._slot_keys[slot] == (self._resident_layer, slot):
            raise RuntimeError("A forward write would overwrite a resident activation tile")
        if self.device.type == "cuda":
            prev_d2h = self.pool._gpu_d2h_slot[slot]
            if prev_d2h is not None:
                torch.cuda.current_stream(self.device).wait_event(prev_d2h)
        return self._gpu_stage[slot][:rows]

    def commit_fwd_tile(self, layer_idx: int, tile_idx: int, rows: int) -> None:
        """Queue async D2H copy of ``gpu_stage[slot][:rows]`` to its leased pinned host slab."""
        if self.replays_tile(tile_idx, layer_idx):
            return
        slot = self._forward_slot(tile_idx)
        if layer_idx == self._resident_layer and tile_idx < self._resident_count:
            key = (layer_idx, tile_idx)
            self._slot_keys[slot] = key
            if self.device.type == "cuda":
                self._h2d_events[key] = torch.cuda.current_stream(self.device).record_event()
            return
        host_dst = self._host_slab(layer_idx, tile_idx)[:rows]
        gpu_src = self._gpu_stage[slot][:rows]
        if self._next_writer_slot is not None:
            self._next_writer_slot = (slot + 1) % 3
        if self.device.type != "cuda":
            host_dst.copy_(gpu_src)
            return
        main_stream = torch.cuda.current_stream(self.device)
        copy_stream = self.pool.copy_stream
        produced = torch.cuda.Event()
        produced.record(main_stream)
        d2h_done = torch.cuda.Event()
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(produced)
            host_dst.copy_(gpu_src, non_blocking=True)
            d2h_done.record(copy_stream)
        self._d2h_events[(layer_idx, tile_idx)] = d2h_done
        self.pool._gpu_d2h_slot[slot] = d2h_done

    def _tile_rows_for(self, tile_idx: int) -> int:
        t0 = tile_idx * self.tile_rows
        return min(self.tile_rows, self.tokens - t0)

    def _backward_slot(self, layer_idx: int, tile_idx: int) -> int:
        if tile_idx == 3 and len(self._slot_keys) == 3 and not self.replays_tile(tile_idx, layer_idx):
            return 2
        return tile_idx & 1

    def _enqueue_h2d(self, layer_idx: int, tile_idx: int) -> None:
        if self.replays_tile(tile_idx, layer_idx):
            return
        key = (layer_idx, tile_idx)
        slot = self._backward_slot(layer_idx, tile_idx)
        if self._slot_keys[slot] == key or layer_idx not in self._layer_slabs:
            return
        rows = self._tile_rows_for(tile_idx)
        if layer_idx == self._resident_layer and tile_idx < self._resident_count and self._saved_stage_tiles:
            source = self._saved_stage_tiles[tile_idx]
        else:
            source = self._host_slab(layer_idx, tile_idx)[:rows]
        self._slot_keys[slot] = key
        gpu_dst = self._gpu_stage[slot][:rows]
        if self.device.type != "cuda":
            gpu_dst.copy_(source)
            return
        copy_stream = self.pool.copy_stream
        d2h_done = self._d2h_events.get(key)
        consumed = self._gpu_consumed[slot]
        h2d_ready = torch.cuda.Event()
        with torch.cuda.stream(copy_stream):
            if d2h_done is not None:
                copy_stream.wait_event(d2h_done)
            if consumed is not None:
                copy_stream.wait_event(consumed)
            gpu_dst.copy_(source, non_blocking=True)
            h2d_ready.record(copy_stream)
        self._h2d_events[key] = h2d_ready
        self._last_restore[slot] = h2d_ready

    def preserve_terminal_tiles(self) -> None:
        """Give the stage-only tiles backing storage before a traversal can displace them."""
        layer = self._resident_layer
        if layer is None or self._saved_stage_tiles:
            return
        slots = range(self._resident_count)
        stream = self.pool.copy_stream
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            if stream is not None:
                for slot in slots:
                    stream.wait_event(self._h2d_events[layer, slot])
            self._saved_stage_tiles = tuple(
                self._gpu_stage[slot][: self._tile_rows_for(slot)].clone() for slot in slots
            )
            if stream is not None:
                # Restores share the copy stream. Replay writers on the compute stream wait on _last_restore.
                self._last_restore[: self._resident_count] = [stream.record_event()] * self._resident_count

    def acquire_replay_slot(self, layer_idx: int, tile_idx: int, rows: int) -> torch.Tensor:
        """Take a slot for backward recomputation after any outstanding copy using it."""
        if self._resident_layer is not None and layer_idx < self._resident_layer:
            self.preserve_terminal_tiles()
        slot = tile_idx & 1
        ready = self._last_restore[slot]
        if self.device.type == "cuda":
            current = torch.cuda.current_stream(self.device)
            current.wait_event(self._gpu_consumed[slot])
            if ready is not None:
                current.wait_event(ready)
        self._slot_keys[slot] = None
        return self._acquire_write_slot(slot, rows)

    def start_backward_prefetch(self) -> None:
        """Called at decoder exit so the first offloaded tiles stream H2D behind the LM head + CE."""
        if self._next_writer_slot is not None:
            # The copy stream retains the forward writer order. Give its third slot a backward reader event.
            self._next_writer_slot = None
            self._slot_keys.append(None)
            self._last_restore.append(None)
            if self.device.type == "cuda":
                self._gpu_consumed = (*self._gpu_consumed, torch.cuda.Event())
        if not self._layer_slabs:
            return
        if self._resident_layer is not None and any(
            self._slot_keys[slot] != (self._resident_layer, slot) for slot in range(self._resident_count)
        ):
            self.release_layer(self._resident_layer)
            if not self._layer_slabs:
                return
        if self.device.type == "cuda":
            main_stream = torch.cuda.current_stream(self.device)
            for consumed in self._gpu_consumed:
                consumed.record(main_stream)
            if self._resident_layer is not None:
                for slot in range(self._resident_count):
                    self._h2d_events[self._resident_layer, slot] = self._gpu_consumed[slot]
        first_layer = next(layer for layer in self._bwd_order if self.has_layer(layer))
        self._enqueue_h2d(first_layer, 0)
        if self.n_tiles > 1:
            self._enqueue_h2d(first_layer, 1)

    def prefetch_bwd_tile(self, layer_idx: int, tile_idx: int) -> None:
        """Queue the requested tile, including a first read after a partial backward."""
        if self._resident_layer is not None and layer_idx < self._resident_layer:
            self.preserve_terminal_tiles()
        self._enqueue_h2d(layer_idx, tile_idx)

    def acquire_bwd_tile(self, layer_idx: int, tile_idx: int, rows: int) -> torch.Tensor:
        """Wait for H2D readiness of ``(layer_idx, tile_idx)`` and return the GPU staging slice."""
        self.prefetch_bwd_tile(layer_idx, tile_idx)
        if self.device.type == "cuda":
            ready = self._h2d_events.get((layer_idx, tile_idx))
            if ready is not None:
                torch.cuda.current_stream(self.device).wait_event(ready)
        return self._gpu_stage[self._backward_slot(layer_idx, tile_idx)][:rows]

    def release_bwd_tile(self, layer_idx: int, tile_idx: int, *, next_slot_free: bool = False) -> None:
        """Record consumption of ``gpu_stage[slot]`` and prefetch the next tile in backward order."""
        slot = self._backward_slot(layer_idx, tile_idx)
        if self.device.type == "cuda":
            self._gpu_consumed[slot].record(torch.cuda.current_stream(self.device))
        if next_slot_free and tile_idx + 4 == self.n_tiles and not self.replays_tile(tile_idx + 3, layer_idx):
            if len(self._slot_keys) == 2:
                return
            # Slot 2 can take the terminal restore while slot 1 still holds this layer's next reader.
            self._enqueue_h2d(layer_idx, tile_idx + 3)
        self._prefetch_next_for_slot(layer_idx, tile_idx, skip_same_layer=next_slot_free)

    def prefetch_after_resident_tile(self, layer_idx: int, tile_idx: int) -> None:
        """Prefetch the next host-backed tile for ``tile_idx & 1`` after a device-resident partial tile."""
        if self._resident_layer is not None and layer_idx < self._resident_layer:
            self.preserve_terminal_tiles()
        self._prefetch_next_for_slot(layer_idx, tile_idx)

    def _prefetch_next_for_slot(self, layer_idx: int, tile_idx: int, *, skip_same_layer: bool = False) -> None:
        """Prefetch either ``tile_idx + 2`` in this layer or ``tile_idx & 1`` in the next backward layer."""
        if not skip_same_layer and tile_idx + 2 < self.n_tiles:
            self._enqueue_h2d(layer_idx, tile_idx + 2)
            return
        try:
            pos = self._bwd_order.index(layer_idx)
        except ValueError:
            return
        if pos + 1 < len(self._bwd_order):
            next_layer = self._bwd_order[pos + 1]
            next_tile = tile_idx & 1
            if next_tile < self.n_tiles:
                self._enqueue_h2d(next_layer, next_tile)

    def release_layer(self, layer_idx: int) -> None:
        """Return a layer's pinned host slabs to the pool once its backward has consumed all tiles.
        Safe without host sync because all D2H/H2D transfers execute sequentially on ``self.pool.copy_stream``."""
        slabs = self._layer_slabs.pop(layer_idx, None)
        if layer_idx == self._resident_layer:
            self._resident_layer = None
            self._saved_stage_tiles = ()
        if slabs is not None:
            for ti in range(self.n_tiles):
                self._h2d_events.pop((layer_idx, ti), None)
                self._d2h_events.pop((layer_idx, ti), None)
            self.pool.return_host_slabs(self.tile_rows, self.cols, self.dtype, slabs)

        if not self._layer_slabs:
            self._return_stage()

    def _return_stage(self) -> None:
        if self._owns_stage:
            if len(self.pool._gpu_d2h_slot) > 2:
                # A forward-only pass can return the lease before backward prefetch starts.
                del self.pool._gpu_d2h_slot[2:]
                self._gpu_stage = self._gpu_stage[:2]
                self._next_writer_slot = None
            if self._compute_stream is not None:
                # Cover both the last compute reader and any copies queued by an abandoned forward.
                self.pool.copy_stream.wait_stream(self._compute_stream)
                for consumed in self._gpu_consumed or ():
                    self.pool.copy_stream.wait_event(consumed)
            self.pool.return_stage()
            self._owns_stage = False

    def release_all(self) -> None:
        for li in list(self._layer_slabs):
            self.release_layer(li)
        self._return_stage()

    def __del__(self) -> None:
        if getattr(self, "_owns_stage", False):
            self.release_all()

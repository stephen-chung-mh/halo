"""CPU unit tests for the pooled double-buffered activation tile offload helper."""

from __future__ import annotations

import pytest
import torch

from halo.models import activation_offload
from halo.models.activation_offload import PinnedTileOffloadPool, TileOffloadSession


def test_pinned_pool_charges_rounded_blocks_and_reuses_disjoint_views(monkeypatch) -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    pool.device = torch.device("cuda")
    empty = torch.empty
    blocks = []

    def cpu_backing(*args, **kwargs):
        if kwargs.pop("pin_memory", False):
            blocks.append(args[0])
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_backing)
    monkeypatch.setattr(activation_offload, "_MAX_HOST_BLOCK_BYTES", 8192)
    spec = (8, 39, torch.bfloat16)
    slabs = pool.lease_host_slabs(208, *spec, max_host_bytes=130 * 1024)
    assert len(slabs) == 208
    assert blocks == [(13, 8, 39)] * 16
    assert pool.total_pinned_bytes == 128 * 1024
    for index, slab in enumerate(slabs):
        assert slab.is_contiguous()
        slab.fill_(index)
    assert all(torch.all(slab == index) for index, slab in enumerate(slabs))

    pool.return_host_slabs(*spec, slabs)
    extra = pool.lease_host_slabs(212, *spec, max_host_bytes=130 * 1024)
    assert len(extra) == 211
    assert len(blocks) == 17 and blocks[-1] == (3, 8, 39)
    assert pool.total_pinned_bytes == 130 * 1024
    assert {s.data_ptr() for s in slabs} <= {s.data_ptr() for s in extra}


def test_tile_offload_session_roundtrip_partial_tile_and_pool_reuse() -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    # 10 tokens with tile_rows=4 -> 3 tiles (rows: 4, 4, 2)
    tokens, tile_rows, cols = 10, 4, 16
    layers = [1, 3, 5]
    session = TileOffloadSession(
        pool,
        layers,
        tokens=tokens,
        tile_rows=tile_rows,
        cols=cols,
        dtype=torch.float32,
        max_host_bytes=1024 * 1024,
    )
    assert session.active_layers == frozenset(layers)
    expected: dict[tuple[int, int], torch.Tensor] = {}

    for li in layers:
        for ti, t0 in enumerate(range(0, tokens, tile_rows)):
            rows = min(tile_rows, tokens - t0)
            src = torch.randn(rows, cols)
            expected[(li, ti)] = src.clone()
            slot = session.acquire_fwd_slot(li, ti, rows)
            slot.copy_(src)
            session.commit_fwd_tile(li, ti, rows)

    session.start_backward_prefetch()
    for li in reversed(layers):
        for ti, t0 in enumerate(range(0, tokens, tile_rows)):
            rows = min(tile_rows, tokens - t0)
            restored = session.acquire_bwd_tile(li, ti, rows)
            assert torch.equal(restored, expected[(li, ti)])
            session.release_bwd_tile(li, ti)
        session.release_layer(li)

    pinned_after_step1 = pool.total_pinned_bytes
    assert pinned_after_step1 == len(layers) * 3 * tile_rows * cols * 4

    # Step 2 reuses exact same slabs without growing pool allocation.
    session2 = TileOffloadSession(
        pool,
        layers,
        tokens=tokens,
        tile_rows=tile_rows,
        cols=cols,
        dtype=torch.float32,
        max_host_bytes=1024 * 1024,
    )
    assert session2.active_layers == frozenset(layers)
    assert pool.total_pinned_bytes == pinned_after_step1
    session2.release_all()


def test_tile_offload_session_respects_host_budget() -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    # Each tile is 4 * 8 * 4 = 128 B; 2 tiles/layer = 256 B/layer. Budget 600 B admits 2 of 4 layers.
    session = TileOffloadSession(
        pool,
        [0, 1, 2, 3],
        tokens=8,
        tile_rows=4,
        cols=8,
        dtype=torch.float32,
        max_host_bytes=600,
    )
    assert len(session.active_layers) == 2
    assert session.active_layers == frozenset({0, 1})
    assert pool.total_pinned_bytes == 512
    session.release_all()


@pytest.mark.parametrize(("tokens", "slabs", "admitted"), [(7, 0, {3}), (9, 4, {1, 3}), (16, 10, {1, 3, 5})])
def test_terminal_tiles_preserve_backward_order_with_a_bounded_host_pool(tokens, slabs, admitted) -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    spec = {"tokens": tokens, "tile_rows": 4, "cols": 8, "dtype": torch.float32, "max_host_bytes": slabs * 128}
    session = TileOffloadSession(pool, [3, 1, 5], keep_terminal_tiles=True, **spec)
    assert session.active_layers == admitted
    expected = {}
    for layer in sorted(admitted):
        order = list(session.forward_tiles(layer))
        assert sorted(order) == list(range(session.n_tiles))
        if layer == max(admitted):
            assert set(order[-2:]) == {0, 1}
            assert all(a % 2 != b % 2 for a, b in zip(order, order[1:], strict=False))
        for index in order:
            rows = min(tokens - 4 * index, 4)
            tile = torch.full((rows, 8), 100 * layer + index, dtype=torch.float32)
            expected[layer, index] = tile
            session.acquire_fwd_slot(layer, index, rows).copy_(tile)
            session.commit_fwd_tile(layer, index, rows)
    assert not TileOffloadSession(pool, [0], keep_terminal_tiles=True, **spec).active_layers
    session.start_backward_prefetch()
    for layer in sorted(admitted, reverse=True):
        for index in range(session.n_tiles):
            tile = expected[layer, index]
            assert torch.equal(session.acquire_bwd_tile(layer, index, len(tile)), tile)
            session.release_bwd_tile(layer, index)
        session.release_layer(layer)
    assert pool.total_pinned_bytes == (len(admitted) * session.n_tiles - 2) * 128
    assert not pool._stage_in_use


@pytest.mark.parametrize("produce_last_layer", [False, True])
def test_partial_backward_preserves_the_skipped_resident_layer_if_produced(produce_last_layer) -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    spec = {"tokens": 7, "tile_rows": 4, "cols": 3, "dtype": torch.float32, "max_host_bytes": 96}
    session = TileOffloadSession(pool, [0, 1], keep_terminal_tiles=True, **spec)
    assert session.active_layers == {0, 1}
    for layer in range(2 if produce_last_layer else 1):
        for index in session.forward_tiles(layer):
            rows = min(7 - index * 4, 4)
            session.acquire_fwd_slot(layer, index, rows).fill_(layer * 10 + index)
            session.commit_fwd_tile(layer, index, rows)
    session.start_backward_prefetch()
    for index in (0, 1):
        tile = session.acquire_bwd_tile(0, index, min(7 - index * 4, 4))
        assert torch.all(tile == index)
        session.release_bwd_tile(0, index)
    session.release_layer(0)
    assert session.has_layer(1) == produce_last_layer
    if produce_last_layer:
        assert pool._stage_in_use
        for index, rows in enumerate((4, 3)):
            tile = session.acquire_bwd_tile(1, index, rows)
            assert torch.all(tile == 10 + index)
            session.release_bwd_tile(1, index)
        session.release_layer(1)
    assert not pool._stage_in_use


@pytest.mark.parametrize("keep_terminal", [False, True])
def test_partial_backward_reloads_a_displaced_prefetch(keep_terminal) -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    session = TileOffloadSession(
        pool, [0, 1, 2], tokens=7, tile_rows=4, cols=3, dtype=torch.float32, keep_terminal_tiles=keep_terminal
    )
    for layer in range(3):
        for tile in session.forward_tiles(layer):
            rows = 4 if tile == 0 else 3
            session.acquire_fwd_slot(layer, tile, rows).fill_(10 * layer + tile)
            session.commit_fwd_tile(layer, tile, rows)
    session.start_backward_prefetch()
    # The top derivative prefetches layer 1. A derivative attached to layer 0 displaces both of its tiles.
    for layer in (2, 0, 1):
        for tile, rows in enumerate((4, 3)):
            if layer == 0:
                session.prefetch_bwd_tile(0, tile)
                session.prefetch_bwd_tile(1, tile)
            assert torch.all(session.acquire_bwd_tile(layer, tile, rows) == 10 * layer + tile)
            session.release_bwd_tile(layer, tile)
        session.release_layer(layer)
    assert not pool._stage_in_use


def test_gpu_stage_residency_follows_admission_and_storage_geometry() -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    args = {"tokens": 16, "tile_rows": 8, "cols": 4, "dtype": torch.bfloat16}
    denied = TileOffloadSession(pool, [0], max_host_bytes=64, **args)
    assert not denied.active_layers
    assert not pool.has_gpu_stage(8, 4, torch.bfloat16)

    admitted = TileOffloadSession(pool, [0], max_host_bytes=128, **args)
    assert admitted.active_layers == {0}
    admitted.release_all()
    assert pool.has_gpu_stage(8, 4, torch.bfloat16)
    assert not pool.has_gpu_stage(4, 8, torch.bfloat16)
    assert not pool.has_gpu_stage(8, 4, torch.float16)
    pool.clear()
    assert not pool.has_gpu_stage(8, 4, torch.bfloat16)


@pytest.mark.parametrize("tokens", [15, 17])
def test_tail_backing_keeps_one_slab_per_layer_across_partial_traversals(tokens: int) -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    session = TileOffloadSession(
        pool,
        [0, 1, 2],
        tokens=tokens,
        tile_rows=4,
        cols=8,
        dtype=torch.float32,
        host_tail_only=True,
        keep_terminal_tiles=True,
        max_host_bytes=3 * 4 * 8 * 4,
    )
    assert session.active_layers == {0, 1, 2}
    assert pool.total_pinned_bytes == 3 * 4 * 8 * 4
    for layer in range(3):
        for tile in session.forward_tiles(layer):
            rows = min(4, tokens - 4 * tile)
            session.acquire_fwd_slot(layer, tile, rows).fill_(10 * layer + tile)
            session.commit_fwd_tile(layer, tile, rows)
    session.start_backward_prefetch()
    for layer in (2, 0, 1):
        for tile in range(session.n_tiles):
            rows = min(4, tokens - 4 * tile)
            assert session.replays_tile(tile) == (tile < session.n_tiles - 1)
            if session.replays_tile(tile):
                slot = session.acquire_replay_slot(layer, tile, rows)
                slot.fill_(10 * layer + tile)
            else:
                slot = session.acquire_bwd_tile(layer, tile, rows)
                assert torch.all(slot == 10 * layer + tile)
            session.release_bwd_tile(layer, tile)
        session.release_layer(layer)
    assert not pool._stage_in_use


def test_pending_forward_exclusively_owns_prefetched_tiles() -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    spec = {"tokens": 7, "tile_rows": 4, "cols": 3, "dtype": torch.float32, "max_host_bytes": 1024}
    first = TileOffloadSession(pool, [0], **spec)
    for i, rows in enumerate((4, 3)):
        first.acquire_fwd_slot(0, i, rows).fill_(i + 1)
        first.commit_fwd_tile(0, i, rows)
    first.start_backward_prefetch()
    second = TileOffloadSession(pool, [0], **spec)
    assert not second.active_layers
    assert pool.total_pinned_bytes == 96
    second.release_all()
    for i, rows in enumerate((4, 3)):
        assert torch.all(first.acquire_bwd_tile(0, i, rows) == i + 1)
        first.release_bwd_tile(0, i)
    first.release_layer(0)
    assert not first.has_layer(0)
    third = TileOffloadSession(pool, [0], **spec)
    assert third.has_layer(0)
    assert pool.total_pinned_bytes == 96
    pool.clear()
    assert pool.has_gpu_stage(4, 3, torch.float32)
    del third
    assert not pool.has_gpu_stage(4, 3, torch.float32)
    assert pool.total_pinned_bytes == 0


@pytest.mark.parametrize("tokens", [14, 16])
@pytest.mark.parametrize("slabs", range(7))
def test_paired_writers_restore_to_backward_slots(tokens: int, slabs: int) -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    priority = [2, 0, 1]
    session = TileOffloadSession(
        pool,
        priority,
        tokens=tokens,
        tile_rows=4,
        cols=4,
        dtype=torch.float32,
        pair_forward_tiles=True,
        keep_terminal_tiles=True,
        max_host_bytes=64 * slabs,
    )
    admitted = sorted(priority[:slabs])
    upgraded = priority[: max(0, slabs - len(priority))]
    assert session.active_layers == set(admitted)
    assert pool.total_pinned_bytes == 64 * slabs
    for layer in admitted:
        writers = []
        for tile in session.forward_tiles(layer):
            rows = min(4, tokens - 4 * tile)
            slot = session.acquire_fwd_slot(layer, tile, rows)
            writers.append(slot.data_ptr())
            slot.fill_(10 * layer + tile)
            session.commit_fwd_tile(layer, tile, rows)
        assert writers[0] == writers[1] and writers[2] == writers[3] and writers[0] != writers[2]

    session.start_backward_prefetch()
    # Consume in forward layer order, displacing the prefetch for the top layer.
    for layer in admitted:
        for tile in range(4):
            rows = min(4, tokens - 4 * tile)
            assert session.replays_tile(tile, layer) == (tile % 2 == 0 or (tile == 1 and layer not in upgraded))
            if session.replays_tile(tile, layer):
                stage = session.acquire_replay_slot(layer, tile, rows)
                assert stage.data_ptr() == writers[0 if tile % 2 == 0 else 3]
                stage.fill_(-1)
            else:
                restored = session.acquire_bwd_tile(layer, tile, rows)
                assert restored.data_ptr() == writers[3]
                assert torch.all(restored == 10 * layer + tile)
            session.release_bwd_tile(layer, tile)
        session.release_layer(layer)
    assert not pool._stage_in_use


@pytest.mark.parametrize("tokens", [7, 8])
def test_host_backed_tile_precedes_replayed_tile_before_the_resident_layer(tokens: int) -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    session = TileOffloadSession(
        pool,
        [3, 2],
        tokens=tokens,
        tile_rows=4,
        cols=8,
        dtype=torch.float32,
        keep_terminal_tiles=True,
        replay_before_streamed=True,
        max_host_bytes=128,
    )
    for layer, expected in ((2, (1, 0)), (3, (0, 1))):
        assert tuple(session.forward_tiles(layer)) == expected
        for tile in expected:
            rows = min(4, tokens - 4 * tile)
            session.acquire_fwd_slot(layer, tile, rows).fill_(10 * layer + tile)
            session.commit_fwd_tile(layer, tile, rows)
    session.start_backward_prefetch()
    for layer in (3, 2):
        for tile in (0, 1):
            rows = min(4, tokens - 4 * tile)
            if session.replays_tile(tile, layer):
                assert (layer, tile) == (2, 0)
                session.acquire_replay_slot(layer, tile, rows).fill_(-1)
            else:
                assert torch.all(session.acquire_bwd_tile(layer, tile, rows) == 10 * layer + tile)
            session.release_bwd_tile(layer, tile)
        session.release_layer(layer)
    assert pool.total_pinned_bytes == 128
    assert not pool._stage_in_use


def test_adjacent_layers_can_complete_a_chain_at_the_host_limit() -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    session = TileOffloadSession(
        pool,
        [4, 2, 3, 0],
        tokens=7,
        tile_rows=4,
        cols=8,
        dtype=torch.float32,
        keep_terminal_tiles=True,
        replay_before_streamed=True,
        max_host_bytes=256,
    )
    assert session.active_layers == {2, 3, 4}
    assert pool.total_pinned_bytes == 256
    for layer in sorted(session.active_layers):
        for tile in session.forward_tiles(layer):
            rows = min(4, 7 - 4 * tile)
            session.acquire_fwd_slot(layer, tile, rows).fill_(10 * layer + tile)
            session.commit_fwd_tile(layer, tile, rows)
    session.start_backward_prefetch()
    for layer in (2, 3):
        assert session.replays_tile(0, layer) and not session.replays_tile(1, layer)
        session.acquire_replay_slot(layer, 0, 4).fill_(10 * layer)
        assert session.has_layer(4)
        session.release_bwd_tile(layer, 0)
        assert torch.all(session.acquire_bwd_tile(layer, 1, 3) == 10 * layer + 1)
        session.release_bwd_tile(layer, 1)
        session.release_layer(layer)
    for tile, rows in enumerate((4, 3)):
        assert torch.all(session.acquire_bwd_tile(4, tile, rows) == 40 + tile)
        session.release_bwd_tile(4, tile)
    session.release_layer(4)
    assert not pool._stage_in_use


@pytest.mark.parametrize("slabs", [5, 8, 9, 10, 12])
def test_optional_forward_slot_uses_only_surplus_host_slabs(slabs: int) -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    priority = [3, 0, 2, 1]
    session = TileOffloadSession(
        pool,
        priority,
        tokens=15,
        tile_rows=4,
        cols=4,
        dtype=torch.float32,
        max_host_bytes=64 * slabs,
        pair_forward_tiles=True,
        three_tile_layers=frozenset({0, 3}),
    )
    assert pool.total_pinned_bytes == 64 * min(10, slabs)
    assert session.active_layers == set(priority)
    addresses = [s.data_ptr() for s in session._gpu_stage]
    assert len(set(addresses)) == (3 if slabs > 8 else 2)
    sent = 0
    for layer in sorted(priority):
        if slabs > 8:
            backed = {0, 1} if layer in (0, 3) else {0, 2}
            if layer == 3 or (layer == 0 and slabs >= 10):
                backed.add(3)
        else:
            backed = {1, 3} if priority.index(layer) < slabs - 4 else {3}
        for tile in session.forward_tiles(layer):
            assert session.replays_tile(tile, layer) == (tile not in backed)
            rows = min(4, 15 - tile * 4)
            out = session.acquire_fwd_slot(layer, tile, rows)
            assert out.data_ptr() == addresses[sent % 3 if slabs > 8 else tile // 2]
            out.fill_(10 * layer + tile)
            session.commit_fwd_tile(layer, tile, rows)
            sent += tile in backed
    session.start_backward_prefetch()
    assert [s.data_ptr() for s in session._gpu_stage] == addresses
    for layer in (2, 0, 3, 1):
        for tile in range(4):
            rows = min(4, 15 - tile * 4)
            if session.replays_tile(tile, layer):
                view = session.acquire_replay_slot(layer, tile, rows)
                view.fill_(-1)
            else:
                view = session.acquire_bwd_tile(layer, tile, rows)
                assert torch.all(view == 10 * layer + tile)
            slot = 2 if len(addresses) == 3 and tile == 3 and not session.replays_tile(tile, layer) else tile % 2
            assert view.data_ptr() == addresses[slot]
            session.release_bwd_tile(layer, tile)
        session.release_layer(layer)
    assert len(pool._gpu_d2h_slot) == 2 and not pool._stage_in_use


@pytest.mark.parametrize("interrupt", [False, True])
def test_third_slot_restores_consecutive_layers_across_partial_backward(interrupt: bool) -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    session = TileOffloadSession(
        pool,
        [1, 0],
        tokens=15,
        tile_rows=4,
        cols=4,
        dtype=torch.float32,
        max_host_bytes=6 * 64,
        pair_forward_tiles=True,
        three_tile_layers=frozenset({0, 1}),
    )
    third = pool._gpu_extra_slot
    assert third is not None
    for layer in (0, 1):
        for tile in (0, 1, 3):
            rows = 3 if tile == 3 else 4
            session.acquire_fwd_slot(layer, tile, rows).fill_(10 * layer + tile)
            session.commit_fwd_tile(layer, tile, rows)
    session.start_backward_prefetch()
    traversal = ((1, (0, 1, 3)), (0, (0, 1, 3)))
    if interrupt:
        # Displace the upper layer's terminal prefetch before its consumer runs.
        traversal = ((1, (0,)), (0, (0, 1, 3)), (1, (1, 3)))
    for layer, tiles in traversal:
        for tile in tiles:
            if tile == 3:
                session.prefetch_after_resident_tile(layer, 2)
            rows = 3 if tile == 3 else 4
            restored = session.acquire_bwd_tile(layer, tile, rows)
            assert torch.all(restored == 10 * layer + tile)
            if tile == 3:
                assert restored.data_ptr() == third.data_ptr()
            session.release_bwd_tile(layer, tile, next_slot_free=tile == 0)
            if tile == 0:
                assert session._slot_keys[2] == (layer, 3)
    session.release_all()
    assert pool._gpu_extra_slot is third and not pool._stage_in_use


def test_third_writer_allocation_failure_and_abandoned_forward(monkeypatch) -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    args = {
        "tokens": 16,
        "tile_rows": 4,
        "cols": 4,
        "dtype": torch.float32,
        "pair_forward_tiles": True,
        "three_tile_layers": frozenset({0}),
        "max_host_bytes": 192,
    }

    def fail(*args):
        raise RuntimeError("no third writer")

    with monkeypatch.context() as patcher:
        patcher.setattr(torch, "empty_like", fail)
        with pytest.raises(RuntimeError, match="no third writer"):
            TileOffloadSession(pool, [0], **args)
    for _ in range(2):
        session = TileOffloadSession(pool, [0], **args)
        assert len(session._gpu_stage) == 3 and pool.total_pinned_bytes == 192
        session.release_all()
        assert len(session._gpu_stage) == 2 and not pool._stage_in_use


def test_setup_failure_releases_stage_and_host_slabs(monkeypatch) -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    spec = {"tokens": 7, "tile_rows": 4, "cols": 3, "dtype": torch.float32, "max_host_bytes": 96}

    def fail_stage(*args):
        raise RuntimeError("allocation failed")

    with monkeypatch.context() as patcher:
        patcher.setattr(pool, "ensure_gpu_stage", fail_stage)
        with pytest.raises(RuntimeError, match="allocation failed"):
            TileOffloadSession(pool, [0], **spec)
    again = TileOffloadSession(pool, [0], **spec)
    assert again.has_layer(0)
    assert pool.total_pinned_bytes == 96


def test_partial_host_allocation_is_reusable_after_failure(monkeypatch) -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    spec = {"tokens": 7, "tile_rows": 4, "cols": 3, "dtype": torch.float32, "max_host_bytes": 96}
    empty = torch.empty
    allocation_count = 0

    def fail_second_slab(*args, **kwargs):
        nonlocal allocation_count
        if "pin_memory" in kwargs:
            allocation_count += 1
            if allocation_count == 2:
                raise RuntimeError("host allocation failed")
        return empty(*args, **kwargs)

    with monkeypatch.context() as patcher:
        patcher.setattr(torch, "empty", fail_second_slab)
        with pytest.raises(RuntimeError, match="host allocation failed"):
            TileOffloadSession(pool, [0], **spec)
    assert pool.total_pinned_bytes == 48
    assert TileOffloadSession(pool, [0], **spec).active_layers == {0}
    assert pool.total_pinned_bytes == 96


@pytest.mark.parametrize("tile2_resident", [True, False])
def test_host_first_tile_only_isolates_slot0_and_prefetches_full_layer(tile2_resident: bool) -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    layers = [0, 1, 2]
    session = TileOffloadSession(
        pool,
        layers,
        tokens=16,
        tile_rows=4,
        cols=4,
        dtype=torch.float32,
        pair_forward_tiles=True,
        keep_terminal_tiles=True,
        host_first_tile_only=True,
        max_host_bytes=1024,
    )
    assert session.active_layers == {0, 1, 2}
    # Exactly 1 host slab per layer (tile 0 only).
    assert pool.total_pinned_bytes == 3 * 4 * 4 * 4
    for layer in layers:
        writers = []
        for tile in session.forward_tiles(layer):
            assert session.replays_tile(tile, layer) == (tile != 0)
            slot = session.acquire_fwd_slot(layer, tile, 4)
            writers.append(slot.data_ptr())
            slot.fill_(10 * layer + tile)
            session.commit_fwd_tile(layer, tile, 4)
        # Tile 0 owns slot 0 exclusively while tiles 1..3 share slot 1.
        assert writers[0] != writers[1] and writers[1] == writers[2] == writers[3]

    session.start_backward_prefetch()
    assert session._slot_keys[0] == (2, 0)
    for layer in reversed(layers):
        restored = session.acquire_bwd_tile(layer, 0, 4)
        assert torch.all(restored == 10 * layer)
        session.release_bwd_tile(layer, 0, next_slot_free=tile2_resident)
        if tile2_resident and layer > 0:
            # Immediately prefetches previous layer's tile 0 behind tiles 1..3 + attention backward.
            assert session._slot_keys[0] == (layer - 1, 0)
        for tile in (1, 2, 3):
            if tile2_resident:
                session.prefetch_after_resident_tile(layer, tile)
            else:
                stage = session.acquire_replay_slot(layer, tile, 4)
                stage.fill_(-1)
                session.release_bwd_tile(layer, tile)
        session.release_layer(layer)
    assert not pool._stage_in_use


def test_host_first_two_tiles_double_buffers_uint8_and_prefetches_next_layer() -> None:
    pool = PinnedTileOffloadPool(torch.device("cpu"))
    layers = [0, 1, 2]
    row_bytes = 24
    session = TileOffloadSession(
        pool,
        layers,
        tokens=15,
        tile_rows=4,
        cols=row_bytes,
        dtype=torch.uint8,
        pair_forward_tiles=True,
        keep_terminal_tiles=True,
        host_first_two_tiles=True,
        max_host_bytes=4096,
    )
    assert session.active_layers == {0, 1, 2}
    # Exactly 2 host slabs per layer (tiles 0 and 1).
    assert pool.total_pinned_bytes == 3 * 2 * 4 * row_bytes
    for layer in layers:
        writers = {}
        for tile in session.forward_tiles(layer):
            assert session.replays_tile(tile, layer) == (tile >= 2)
            if not session.replays_tile(tile, layer):
                slot = session.acquire_fwd_slot(layer, tile, 4)
                writers[tile] = slot.data_ptr()
                slot.fill_(10 * layer + tile)
                session.commit_fwd_tile(layer, tile, 4)
        assert writers[0] != writers[1]

    session.start_backward_prefetch()
    assert session._slot_keys == [(2, 0), (2, 1)]
    for layer in reversed(layers):
        for tile in (0, 1):
            restored = session.acquire_bwd_tile(layer, tile, 4)
            assert restored.dtype == torch.uint8 and restored.shape == (4, row_bytes)
            assert torch.all(restored == 10 * layer + tile)
            session.release_bwd_tile(layer, tile, next_slot_free=True)
            if layer > 0:
                assert session._slot_keys[tile] == (layer - 1, tile)
        session.release_layer(layer)
    assert not pool._stage_in_use


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

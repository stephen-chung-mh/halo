"""CPU unit tests for the pooled double-buffered activation tile offload helper."""

from __future__ import annotations

import pytest
import torch

from halo.models.activation_offload import PinnedTileOffloadPool, TileOffloadSession

pytestmark = pytest.mark.cpu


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

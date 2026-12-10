"""Compiled shared-pool CUDA-Graph decoder execution with device-parameterized dropout seeds,
512-byte-aligned contiguous gradient slabs, and architecture-aware 2-stream dA/dB DAG overlap."""

from __future__ import annotations

import gc
import logging
import weakref
from collections.abc import Callable, Sequence

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag, env_int, env_str
from halo.kernels.lowp.nvfp4_adjoint import (
    Nvfp4GraphPhaseTable,
    capture_nvfp4_graph_slots,
    restore_nvfp4_rings,
    snapshot_nvfp4_rings,
)

logger = logging.getLogger(__name__)

_GRAD_SLAB_ALIGN_BYTES = 512
_SEED_HOST_RING_SLOTS = 64
_active_grad_slabs: weakref.WeakSet[StaticGradSlab] = weakref.WeakSet()


def _tensor_version_safe(tensor: torch.Tensor) -> int | None:
    """Return ``tensor._version`` or ``None`` for ``inference_mode()`` tensors without a counter."""
    if tensor.is_inference():
        return None
    try:
        return int(tensor._version)
    except RuntimeError:
        return None


def contiguous_grad_slab_if_exact(shards: Sequence[torch.Tensor]) -> torch.Tensor | None:
    """Return the underlying zero-padded ``StaticGradSlab`` tensor when ``shards`` match its views exactly."""
    if not shards or not _active_grad_slabs:
        return None
    n = len(shards)
    s0 = shards[0]
    for slab in tuple(_active_grad_slabs):
        views = slab.views
        if len(views) != n:
            continue
        if s0 is views[0] and all(s is v for s, v in zip(shards, views, strict=True)):
            return slab.slab
        if (
            id(s0) in slab._view_ids
            and len({id(s) for s in shards}) == n
            and all(id(s) in slab._view_ids for s in shards)
        ):
            return slab.slab
    return None


def static_decoder_graph_enabled() -> bool:
    """Return True when compiled static decoder CUDA Graphs are enabled."""
    return env_flag("HALO_STATIC_DECODER_GRAPH", True)


def static_graph_warmup_calls() -> int:
    """Number of eager calls per shape before capturing (default 1: warms Triton/cuBLASLt/optimizer slabs)."""
    return max(0, env_int("HALO_STATIC_GRAPH_WARMUP_CALLS", 1))


def select_static_graph_overlap_mode(device: torch.device, tokens: int) -> str:
    """Select 2-stream LoRA weight-gradient overlap schedule for ``(device, tokens)``.

    Empirical 30B B200/H200 phase boundary: 2-stream ``"all"`` wins for ``M <= 2048`` on both Hopper and
    Blackwell (``+2.2%`` over single-stream graph on B200 ``1024x1``), while ``M >= 4096`` peaks with
    single-stream ``"none"`` to avoid HBM/L2 contention under cold 26 GiB/step weight streaming.
    """
    override = (env_str("HALO_STATIC_GRAPH_OVERLAP", "auto") or "auto").strip().lower()
    if override in ("none", "attn_only", "all"):
        return override
    if device.type != "cuda":
        return "none"
    major = torch.cuda.get_device_capability(device)[0]
    if major >= 9:
        return "all" if tokens <= 2048 else "none"
    return "none"


def static_graph_max_tokens(device: torch.device) -> int:
    """Maximum microbatch token count eligible for full-save CUDA Graph capture on ``device``.

    Empirical 30B B200/H200 crossover: launch elimination wins across ``1k..4k`` tokens while ``>= 8k`` is
    compute-bound with async host dispatch fully hidden, so capping at ``4096`` captures all speedups with
    zero extra VRAM or contention on capacity-bound shapes.
    """
    override = env_int("HALO_STATIC_GRAPH_MAX_TOKENS", 0)
    if override > 0:
        return override
    return 4096


class StaticGradSlab:
    """Single 512-byte-aligned contiguous gradient slab serving all trainable parameters of a compiled graph.

    Eliminates per-parameter ``AccumulateGrad`` launches and allocator fragmentation while preserving
    exact ``optimizer.zero_grad(set_to_none=True/False)`` and multi-microbatch accumulation semantics.
    """

    def __init__(self, params: Sequence[nn.Parameter]) -> None:
        if not params:
            raise ValueError("StaticGradSlab requires at least one trainable parameter")
        self.params: tuple[nn.Parameter, ...] = tuple(params)
        device = self.params[0].device
        dtype = self.params[0].dtype
        elem_size = self.params[0].element_size()
        if any(p.device != device or p.dtype != dtype for p in self.params):
            raise ValueError("StaticGradSlab requires uniform parameter device and dtype")
        align_elems = max(1, _GRAD_SLAB_ALIGN_BYTES // elem_size)
        offsets: list[int] = []
        cursor = 0
        for p in self.params:
            offsets.append(cursor)
            n = p.numel()
            cursor += ((n + align_elems - 1) // align_elems) * align_elems
        self.slab = torch.zeros((cursor,), device=device, dtype=dtype)
        self.views: tuple[torch.Tensor, ...] = tuple(
            self.slab[off : off + p.numel()].view_as(p) for p, off in zip(self.params, offsets, strict=True)
        )
        self._view_ids: frozenset[int] = frozenset(id(v) for v in self.views)
        _active_grad_slabs.add(self)

    def attach_and_zero(self) -> None:
        """Zero the slab in one memset and bind every ``p.grad`` to its static aligned view."""
        self.slab.zero_()
        for p, v in zip(self.params, self.views, strict=True):
            p.grad = v

    def prepare_for_backward(self) -> None:
        """Prepare static gradient views prior to ``beta=1.0`` graph replay.

        - If all ``p.grad is None`` (standard ``zero_grad(set_to_none=True)`` on microbatch 1): zero slab
          once and re-attach all views.
        - If all ``p.grad is view`` (microbatches 2..K or ``zero_grad(set_to_none=False)``): keep existing
          values so ``Graph_Bwd`` accumulates in place.
        - Otherwise (caller supplied external custom ``p.grad``): copy into views and re-attach.
        """
        p0 = self.params[0]
        v0 = self.views[0]
        if p0.grad is None and all(p.grad is None for p in self.params):
            self.attach_and_zero()
            return
        if p0.grad is v0 and all(p.grad is v for p, v in zip(self.params, self.views, strict=True)):
            return
        for p, v in zip(self.params, self.views, strict=True):
            if p.grad is None:
                v.zero_()
            elif p.grad is not v:
                v.copy_(p.grad)
            p.grad = v

    def detach_params(self, *, preserve_grads: bool = False) -> None:
        """Detach ``p.grad`` views from this slab; clone live grads when ``preserve_grads=True``."""
        _active_grad_slabs.discard(self)
        for p, v in zip(self.params, self.views, strict=True):
            if p.grad is v:
                p.grad = v.detach().clone() if preserve_grads else None


class _InFlightGuard:
    """Auto-clears ``runner.in_flight`` if a forward autograd context is GC-ed without backward."""

    def __init__(self, runner: StaticCompiledDecoderGraph, flight_id: int) -> None:
        self._runner = runner
        self._flight_id = flight_id
        self._armed = True

    def disarm(self) -> None:
        self._armed = False

    def __del__(self) -> None:
        if self._armed and self._runner._flight_id == self._flight_id:
            self._runner.in_flight = False


class _StaticCompiledDecoderFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        runner: StaticCompiledDecoderGraph,
        grad_anchor: torch.Tensor,
    ) -> torch.Tensor:
        ctx.runner = runner
        ctx.needs_dx_in = bool(ctx.needs_input_grad[0])
        out = runner._replay_forward(hidden_states)
        ctx._in_flight_guard = _InFlightGuard(runner, runner._flight_id)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        guard: _InFlightGuard | None = getattr(ctx, "_in_flight_guard", None)
        if guard is not None:
            guard.disarm()
        runner: StaticCompiledDecoderGraph = ctx.runner
        dx_in = runner._replay_backward(grad_out, return_dx_in=ctx.needs_dx_in)
        return dx_in, None, None


class StaticCompiledDecoderGraph:
    """Shared-pool ``(Graph_Fwd, Graph_Bwd)`` execution engine for a static-topology decoder stack."""

    def __init__(
        self,
        *,
        params: Sequence[nn.Parameter],
        x_sample: torch.Tensor,
        cos_sample: torch.Tensor | None,
        sin_sample: torch.Tensor | None,
        num_layers: int,
        seeds_per_layer: int,
        overlap_mode: str,
        needs_dx_in: bool,
        run_fwd_layers: Callable[
            [torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor],
            tuple[torch.Tensor, list],
        ],
        run_bwd_layers: Callable[
            [
                torch.Tensor,
                list,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor,
                torch.cuda.Stream | None,
                str,
            ],
            torch.Tensor | None,
        ],
    ) -> None:
        device = x_sample.device
        dtype = x_sample.dtype
        self.device = device
        self.dtype = dtype
        self.num_layers = num_layers
        self.seeds_per_layer = seeds_per_layer
        self.overlap_mode = overlap_mode
        self.needs_dx_in = needs_dx_in
        self.in_flight = False
        self._flight_id = 0
        self._last_cos_ref: weakref.ReferenceType[torch.Tensor] | None = None
        self._last_cos_ver: int | None = None
        self._last_sin_ref: weakref.ReferenceType[torch.Tensor] | None = None
        self._last_sin_ver: int | None = None
        self._nvfp4_fwd_phase_table: Nvfp4GraphPhaseTable | None = None
        self._nvfp4_phase_table: Nvfp4GraphPhaseTable | None = None

        self.grad_slab = StaticGradSlab(params)
        self.grad_anchor = torch.zeros((1,), device=device, dtype=dtype, requires_grad=True)
        self.static_x = x_sample.detach().clone()
        self.static_cos = cos_sample.detach().clone() if cos_sample is not None else None
        self.static_sin = sin_sample.detach().clone() if sin_sample is not None else None
        self.static_dy = torch.zeros_like(self.static_x)
        # Pad each int32 seed slot to 16 B (stride 4) so every per-slot view preserves Triton tt.divisibility=16.
        self._static_seeds_backing = torch.zeros((num_layers, seeds_per_layer, 4), device=device, dtype=torch.int32)
        self.static_seeds_dev = self._static_seeds_backing[..., 0]
        # Ring of pinned host slots avoids CPU overwrite races across deeply queued async microbatches.
        self._seed_host_ring = torch.zeros(
            (_SEED_HOST_RING_SLOTS, num_layers, seeds_per_layer, 4), device="cpu", dtype=torch.int32
        )
        if device.type == "cuda":
            self._seed_host_ring = self._seed_host_ring.pin_memory()
        self._seed_host_idx = 0
        self.static_seeds_host = self._seed_host_ring[0, ..., 0]
        self._seed_i64_scratch = torch.empty((num_layers, seeds_per_layer), device="cpu", dtype=torch.int64)

        self._pool = torch.cuda.graph_pool_handle() if device.type == "cuda" else None
        self._dw_stream = (
            torch.cuda.Stream(device=device) if (device.type == "cuda" and overlap_mode != "none") else None
        )
        self._g_fwd: torch.cuda.CUDAGraph | None = None
        self._g_bwd: torch.cuda.CUDAGraph | None = None
        self._saves_cap: list = []
        self.static_h_out: torch.Tensor | None = None
        self.static_dx_in: torch.Tensor | None = None
        self._cpu_fwd = run_fwd_layers if device.type != "cuda" else None
        self._cpu_bwd = run_bwd_layers if device.type != "cuda" else None

        if device.type == "cuda":
            self._warmup_and_capture(run_fwd_layers, run_bwd_layers)

    def _warmup_and_capture(self, run_fwd_layers, run_bwd_layers) -> None:
        device = self.device
        # Preserve any already-accumulated p.grad (e.g. microbatch 1 of a multi-microbatch step) across capture.
        saved_grads = [p.grad for p in self.grad_slab.params]
        nvfp4_snap = None
        nvfp4_restored = False
        succeeded = False
        try:
            # Flush cached blocks from prior eager step(s) on default stream before side-stream warmup
            # so s_cap reuses freed pages instead of doubling peak_mem_reserved_gib.
            torch.cuda.synchronize(device)
            gc.collect()
            torch.cuda.empty_cache()

            # Warmup on side stream to compile HAS_SEED_PTR=True kernels and initialize allocator/cuBLASLt state.
            nvfp4_snap = snapshot_nvfp4_rings(device)
            before_init = sum(1 for _, _, _, init_v in nvfp4_snap[1] if init_v)
            s_cap = torch.cuda.Stream(device=device)
            s_cap.wait_stream(torch.cuda.current_stream(device))

            def _run_side_warmup(stream: torch.cuda.Stream) -> None:
                with torch.cuda.stream(stream):
                    self.grad_slab.attach_and_zero()
                    h_tmp, saves_tmp = run_fwd_layers(
                        self.static_x, self.static_cos, self.static_sin, self.static_seeds_dev
                    )
                    dx_tmp = run_bwd_layers(
                        self.static_dy,
                        saves_tmp,
                        self.static_cos,
                        self.static_sin,
                        self.static_seeds_dev,
                        self._dw_stream,
                        self.overlap_mode,
                    )
                    if self._dw_stream is not None:
                        ev_end = torch.cuda.Event()
                        ev_end.record(self._dw_stream)
                        stream.wait_event(ev_end)
                    del saves_tmp, h_tmp, dx_tmp
                torch.cuda.current_stream(device).wait_stream(stream)
                torch.cuda.synchronize(device)

            _run_side_warmup(s_cap)
            # If pass 1 newly seeded uninitialized NVFP4 rings (e.g. WARMUP_CALLS=0), run a 2nd side-stream pass
            # BEFORE restoring nvfp4_snap so seeded delayed-scale Triton kernels compile while rings stay pristine.
            after_snap = snapshot_nvfp4_rings(device)
            if sum(1 for _, _, _, init_v in after_snap[1] if init_v) > before_init:
                _run_side_warmup(s_cap)
            restore_nvfp4_rings(nvfp4_snap)
            nvfp4_restored = True
            del s_cap
            gc.collect()
            torch.cuda.empty_cache()

            # Capture Graph_Fwd and Graph_Bwd sharing ONE graph pool so Graph_Bwd reuses fwd_arena pages.
            self.grad_slab.attach_and_zero()
            g_fwd = torch.cuda.CUDAGraph()
            g_bwd = torch.cuda.CUDAGraph()
            with (
                capture_nvfp4_graph_slots(device) as fwd_phase_table,
                torch.cuda.graph(g_fwd, pool=self._pool, capture_error_mode="thread_local"),
            ):
                h_out, saves_cap = run_fwd_layers(
                    self.static_x, self.static_cos, self.static_sin, self.static_seeds_dev
                )
            with (
                capture_nvfp4_graph_slots(device) as phase_table,
                torch.cuda.graph(g_bwd, pool=self._pool, capture_error_mode="thread_local"),
            ):
                dx_in = run_bwd_layers(
                    self.static_dy,
                    saves_cap,
                    self.static_cos,
                    self.static_sin,
                    self.static_seeds_dev,
                    self._dw_stream,
                    self.overlap_mode,
                )
                if self._dw_stream is not None:
                    ev_end = torch.cuda.Event()
                    ev_end.record(self._dw_stream)
                    torch.cuda.current_stream(device).wait_event(ev_end)
            torch.cuda.synchronize(device)
            succeeded = True
        finally:
            if nvfp4_snap is not None and not nvfp4_restored:
                restore_nvfp4_rings(nvfp4_snap)
            if not succeeded:
                self.grad_slab.detach_params(preserve_grads=False)
            for p, g in zip(self.grad_slab.params, saved_grads, strict=True):
                p.grad = g
        self._g_fwd = g_fwd
        self._g_bwd = g_bwd
        self._nvfp4_fwd_phase_table = fwd_phase_table
        self._nvfp4_phase_table = phase_table
        self._saves_cap = saves_cap
        self.static_h_out = h_out
        self.static_dx_in = dx_in

    def update_inputs(
        self,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        seeds_2d: Sequence[Sequence[int]] | None = None,
        *,
        sample_dropout_seeds: bool = False,
    ) -> None:
        if self.static_cos is not None and cos is not None:
            cver = _tensor_version_safe(cos)
            if not (
                cver is not None
                and self._last_cos_ref is not None
                and self._last_cos_ref() is cos
                and self._last_cos_ver == cver
            ):
                self.static_cos.copy_(cos)
                self._last_cos_ref = weakref.ref(cos) if cver is not None else None
                self._last_cos_ver = cver
        if self.static_sin is not None and sin is not None:
            sver = _tensor_version_safe(sin)
            if not (
                sver is not None
                and self._last_sin_ref is not None
                and self._last_sin_ref() is sin
                and self._last_sin_ver == sver
            ):
                self.static_sin.copy_(sin)
                self._last_sin_ref = weakref.ref(sin) if sver is not None else None
                self._last_sin_ver = sver
        if self.seeds_per_layer > 0:
            host_backing = self._seed_host_ring[self._seed_host_idx]
            host_slot = host_backing[..., 0]
            self._seed_host_idx = (self._seed_host_idx + 1) % _SEED_HOST_RING_SLOTS
            self.static_seeds_host = host_slot
            if sample_dropout_seeds:
                torch.randint(
                    0, 0x7FFFFFFF, self._seed_i64_scratch.shape, dtype=torch.int64, out=self._seed_i64_scratch
                )
                host_slot.copy_(self._seed_i64_scratch)
            elif seeds_2d is not None:
                host_slot.copy_(torch.tensor(seeds_2d, dtype=torch.int32))
            else:
                host_slot.zero_()
            self._static_seeds_backing.copy_(host_backing, non_blocking=self.device.type == "cuda")

    def _replay_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self._flight_id += 1
        self.in_flight = True
        if hidden_states.data_ptr() != self.static_x.data_ptr():
            self.static_x.copy_(hidden_states.detach())
        if self._g_fwd is not None:
            fwd_table = self._nvfp4_fwd_phase_table
            if fwd_table is not None:
                fwd_table.prepare_replay()
            self._g_fwd.replay()
            if fwd_table is not None:
                fwd_table.commit_replay()
            assert self.static_h_out is not None
            return self.static_h_out.detach()
        assert self._cpu_fwd is not None
        h_out, saves = self._cpu_fwd(self.static_x, self.static_cos, self.static_sin, self.static_seeds_dev)
        self._saves_cap = saves
        self.static_h_out = h_out
        return h_out.detach()

    def _replay_backward(self, grad_out: torch.Tensor, *, return_dx_in: bool) -> torch.Tensor | None:
        self.in_flight = False
        self.static_dy.copy_(grad_out.detach())
        self.grad_slab.prepare_for_backward()
        if self._g_bwd is not None:
            phase_table = self._nvfp4_phase_table
            if phase_table is not None:
                phase_table.prepare_replay()
            self._g_bwd.replay()
            if phase_table is not None:
                phase_table.commit_replay()
            if return_dx_in and self.static_dx_in is not None:
                return self.static_dx_in.clone()
            return None
        assert self._cpu_bwd is not None
        dx_in = self._cpu_bwd(
            self.static_dy,
            self._saves_cap,
            self.static_cos,
            self.static_sin,
            self.static_seeds_dev,
            None,
            "none",
        )
        return dx_in.clone() if (return_dx_in and dx_in is not None) else None

    def apply(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        seeds_2d: Sequence[Sequence[int]] | None = None,
        *,
        sample_dropout_seeds: bool = False,
    ) -> torch.Tensor:
        self.update_inputs(cos, sin, seeds_2d, sample_dropout_seeds=sample_dropout_seeds)
        return _StaticCompiledDecoderFn.apply(hidden_states, self, self.grad_anchor)

    def release(self) -> None:
        """Release CUDA graph executable, private pool references, and slabs (preserving live grads)."""
        self.grad_slab.detach_params(preserve_grads=True)
        self._g_fwd = None
        self._g_bwd = None
        self._nvfp4_fwd_phase_table = None
        self._nvfp4_phase_table = None
        self._saves_cap = []
        self.static_h_out = None
        self.static_dx_in = None
        self._pool = None
        self._dw_stream = None


class StaticDecoderGraphCache:
    """Single-entry VRAM-safe cache holding at most one compiled decoder graph per model."""

    def __init__(self) -> None:
        self._key: tuple | None = None
        self._graph: StaticCompiledDecoderGraph | None = None
        self._seen_calls: dict[tuple, int] = {}
        self._last_seen_key: tuple | None = None
        self._consecutive_seen: int = 0
        self._failed_keys: set[tuple] = set()

    def observe_key(self, key: tuple) -> None:
        """Track consecutive shape stability across forwards and block recapture thrash on eviction."""
        if self._graph is not None and self._key != key:
            if self._key is not None:
                self._failed_keys.add(self._key)
            self.clear()
        if key != self._last_seen_key:
            self._last_seen_key = key
            self._consecutive_seen = 1
        else:
            self._consecutive_seen += 1

    def get_or_build(
        self,
        key: tuple,
        builder: Callable[[], StaticCompiledDecoderGraph],
    ) -> StaticCompiledDecoderGraph | None:
        if key in self._failed_keys:
            return None
        if self._graph is not None and self._key == key:
            return None if self._graph.in_flight else self._graph
        warmup = static_graph_warmup_calls()
        if self._last_seen_key == key:
            if self._consecutive_seen <= warmup:
                return None
        else:
            seen = self._seen_calls.get(key, 0)
            if seen < warmup:
                self._seen_calls[key] = seen + 1
                return None
        if self._graph is not None:
            if self._key is not None:
                self._failed_keys.add(self._key)
            self.clear()
        try:
            graph = builder()
        except Exception as exc:
            logger.warning("StaticCompiledDecoderGraph capture failed (%s); falling back to eager.", exc)
            self._failed_keys.add(key)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None
        self._key = key
        self._graph = graph
        return graph

    def clear(self) -> None:
        if self._graph is not None:
            dev = self._graph.device
            self._graph.release()
            self._graph = None
            self._key = None
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

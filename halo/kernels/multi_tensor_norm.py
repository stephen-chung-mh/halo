"""Multi-tensor fused Triton L2 squared-norm reduction avoiding per-tensor allocations and ``torch.stack``."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from torch import Tensor

_MAX_TENSORS_PER_LAUNCH = 512
_BLOCK_SIZE = 2048
_BLOCKS_PER_PROGRAM = 16
_ELEMENTS_PER_PROGRAM = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
_NUM_WARPS = 8
_RING_SLOTS = 16

_ROW_FIRST_PROG = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_OFFSET = tl.constexpr(2)


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit(do_not_specialize=["num_tensors"])
def _multi_tensor_l2_sq_kernel(
    base_ptr,
    table_ptr,
    partial_ptr,
    num_tensors,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Each CTA sums squared elements over up to ``BLOCKS_PER_PROGRAM`` contiguous tiles of one tensor."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(table_ptr + probe) <= pid, probe, tensor)

    first_prog = tl.load(table_ptr + _ROW_FIRST_PROG * num_tensors + tensor)
    n_elements = tl.load(table_ptr + _ROW_NUMEL * num_tensors + tensor)
    elem_off = tl.load(table_ptr + _ROW_OFFSET * num_tensors + tensor)

    first_block = (pid - first_prog).to(tl.int64) * BLOCKS_PER_PROGRAM
    total_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
    end_block = tl.minimum(first_block + BLOCKS_PER_PROGRAM, total_blocks)

    ptr = base_ptr + elem_off
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    cols = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    for blk in range(first_block, end_block):
        offs = blk * BLOCK_SIZE + cols
        mask = offs < n_elements
        vals = tl.load(ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc += vals * vals
    tl.store(partial_ptr + pid, tl.sum(acc, axis=0))


class _PinnedTableRing:
    """Circular pool of event-fenced pinned ``(3, _MAX_TENSORS_PER_LAUNCH)`` int64 staging buffers."""

    def __init__(self, device: torch.device):
        self.device = device
        self.bufs = [
            torch.empty((3 * _MAX_TENSORS_PER_LAUNCH,), dtype=torch.int64, pin_memory=True)
            for _ in range(_RING_SLOTS)
        ]
        self.events = [torch.cuda.Event() for _ in range(_RING_SLOTS)]
        self.used = [False] * _RING_SLOTS
        self.cursor = 0

    def stage(self, first_progs: list[int], numels: list[int], offsets: list[int]) -> Tensor:
        slot = self.cursor
        self.cursor = (slot + 1) % _RING_SLOTS
        if self.used[slot]:
            self.events[slot].synchronize()
        n = len(first_progs)
        buf = self.bufs[slot][: 3 * n].view(3, n)
        buf.copy_(torch.tensor((first_progs, numels, offsets), dtype=torch.int64))
        gpu_table = buf.to(self.device, non_blocking=True)
        self.events[slot].record(torch.cuda.current_stream(self.device))
        self.used[slot] = True
        return gpu_table


_rings: dict[int, _PinnedTableRing] = {}


def _get_ring(device: torch.device) -> _PinnedTableRing:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ring = _rings.get(idx)
    if ring is None:
        ring = _PinnedTableRing(torch.device("cuda", idx))
        _rings[idx] = ring
    return ring


def _launch_batch_l2_sq(batch: Sequence[Tensor], device: torch.device) -> Tensor:
    base_tensor = batch[0]
    base_ptr = base_tensor.data_ptr()
    elem_size = base_tensor.element_size()
    first_progs: list[int] = []
    numels: list[int] = []
    offsets: list[int] = []
    num_programs = 0
    for t in batch:
        n = t.numel()
        if n == 0:
            continue
        byte_off = t.data_ptr() - base_ptr
        first_progs.append(num_programs)
        numels.append(n)
        offsets.append(byte_off // elem_size)
        num_programs += (n + _ELEMENTS_PER_PROGRAM - 1) // _ELEMENTS_PER_PROGRAM
    if num_programs == 0:
        return torch.zeros((), device=device, dtype=torch.float32)

    table = _get_ring(device).stage(first_progs, numels, offsets)
    partial = torch.empty((num_programs,), device=device, dtype=torch.float32)
    _multi_tensor_l2_sq_kernel[(num_programs,)](
        base_tensor,
        table,
        partial,
        len(first_progs),
        TABLE_SIZE=_MAX_TENSORS_PER_LAUNCH,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
    )
    return partial.sum()


def multi_tensor_l2_norm_sq(shards: Sequence[Tensor], *, device: torch.device) -> Tensor | None:
    """Compute summed squared L2 norm of CUDA contiguous ``shards`` in fp32, or ``None`` if fallback is needed."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    grouped: dict[tuple[torch.device, torch.dtype], list[Tensor]] = defaultdict(list)
    for t in shards:
        if (
            not t.is_cuda
            or t.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or not t.is_contiguous()
        ):
            return None
        grouped[(t.device, t.dtype)].append(t)

    # Validate element alignment against each group's base pointer (guaranteed for CUDA allocations, checked safely).
    for tensors in grouped.values():
        base_ptr = tensors[0].data_ptr()
        elem_size = tensors[0].element_size()
        if any((t.data_ptr() - base_ptr) % elem_size != 0 for t in tensors):
            return None

    total: Tensor | None = None
    for (t_dev, _), tensors in grouped.items():
        for start in range(0, len(tensors), _MAX_TENSORS_PER_LAUNCH):
            batch_sum = _launch_batch_l2_sq(tensors[start : start + _MAX_TENSORS_PER_LAUNCH], t_dev).to(device)
            total = batch_sum if total is None else total + batch_sum
    return total if total is not None else torch.zeros((), device=device, dtype=torch.float32)


def warm_multi_tensor_norm(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the multi-tensor L2 squared-norm Triton binary once at load time."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return
    t = torch.zeros((64,), device=device, dtype=dtype)
    multi_tensor_l2_norm_sq((t,), device=device)

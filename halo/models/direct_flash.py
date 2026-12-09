"""Direct FlashAttention-3/4 forward/backward adapters and causal window helpers for custom autograd decoder layers."""

from __future__ import annotations

import functools
import heapq
import importlib
import inspect
import math
import os

import torch

from halo.env import env_flag
from halo.models.attention.selection import (
    flash_attention_deterministic,
    flash_kernel,
    is_flash_attn_implementation,
)

_flash_adapter_cache: dict[str, object] = {}
_device_sm_major_cache: dict[int, int] = {}
_cudnn_zero_i64_cache: dict[int, torch.Tensor] = {}


def _device_sm_major(device: torch.device) -> int:
    idx = 0 if device.index is None else int(device.index)
    major = _device_sm_major_cache.get(idx)
    if major is None:
        major = int(torch.cuda.get_device_capability(device)[0])
        _device_sm_major_cache[idx] = major
    return major


def _cudnn_zero_i64(device: torch.device) -> torch.Tensor:
    idx = 0 if device.index is None else int(device.index)
    buf = _cudnn_zero_i64_cache.get(idx)
    if buf is None:
        buf = torch.zeros((), dtype=torch.int64, device=device)
        _cudnn_zero_i64_cache[idx] = buf
    return buf


def _want_blackwell_cudnn_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: tuple[int, int],
    deterministic: bool,
    *,
    sm_major: int | None = None,
) -> bool:
    """Route full-causal Blackwell attention to zero-copy cuDNN SDPA where cuDNN beats FA4.

    Measured on SM100 (180 GiB B200, ``H_q=32, H_kv=2, D=128``): zero-copy ``transpose(1, 2)`` cuDNN SDPA
    beats FA4 by ``1.44x`` at ``1024x1``, ``1.07x`` at ``4096x1`` / ``4096x8`` / ``2048x16``, and ``1.025x``
    at ``8192x4``, while FA4 leads at ``seq_len >= 16384`` and high-batch short sequences (``1024x32``).
    """
    if deterministic or window_size != (-1, -1):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        return False
    batch, seq_len, n_qh, head_dim = (int(x) for x in q.shape)
    if (
        k.shape[0] != batch
        or v.shape[0] != batch
        or k.shape[1] != seq_len
        or v.shape[1] != seq_len
        or k.shape[2] <= 0
        or v.shape[2] != k.shape[2]
        or n_qh % int(k.shape[2]) != 0
        or k.shape[3] != head_dim
        or v.shape[3] != head_dim
    ):
        return False
    if head_dim <= 0 or head_dim > 128 or head_dim % 8 != 0:
        return False
    if seq_len > 8192 or (seq_len <= 1024 and batch >= 16):
        return False
    if sm_major is None:
        if q.device.type != "cuda":
            return False
        sm_major = _device_sm_major(q.device)
    return sm_major >= 10 and hasattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention")


class _DirectFlashAttn3:
    """Direct ``flash_attn_3::_flash_attn_forward/_backward`` adapter bypassing nested ``torch.autograd.grad``."""

    def __init__(self, fwd_op, bwd_op) -> None:
        self._fwd_op = fwd_op
        self._bwd_op = bwd_op

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
        window_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, lse, *_ = self._fwd_op(
            q,
            k,
            v,
            softmax_scale=scaling,
            causal=True,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
        )
        return out, lse

    def backward(
        self,
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        scaling: float,
        window_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        self._bwd_op(
            dout.contiguous(),
            q,
            k,
            v,
            out,
            lse,
            dq=dq,
            dk=dk,
            dv=dv,
            softmax_scale=scaling,
            is_causal=True,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            deterministic=flash_attention_deterministic(),
        )
        return dq, dk, dv

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float, window_size: tuple[int, int]
    ) -> torch.Tensor:
        return self.forward(q, k, v, scaling, window_size)[0]


@functools.lru_cache(maxsize=256)
def _fa4_bwd_lpt_imbalance(batch: int, seq_len: int, kv_heads: int, win_eff: int, sm_count: int) -> tuple[float, int]:
    """Return ``(lpt_makespan / mean_sm_work, packed_ctas)`` for causal sliding-window KV tiles on ``sm_count`` SMs."""
    n_tiles = math.ceil(seq_len / 128)
    packed_ctas = batch * n_tiles * kv_heads
    if packed_ctas == 0 or sm_count <= 0:
        return float("inf"), 0
    tiles = sorted(
        (min(win_eff, seq_len - j * 128) for j in range(n_tiles) for _ in range(batch * kv_heads)),
        reverse=True,
    )
    sm_loads = [0.0] * sm_count
    for work in tiles:
        heapq.heappush(sm_loads, heapq.heappop(sm_loads) + work)
    mean_work = sum(tiles) / sm_count
    return max(sm_loads) / max(mean_work, 1e-12), packed_ctas


def _want_fa4_bwd_pack_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    window_size: tuple[int, int],
    deterministic: bool,
    *,
    sm_count: int | None = None,
) -> bool:
    """Enable FA4 backward GQA packing on sliding-window layers when packing beats SM wave-quantization imbalance.

    Packing groups ``G = H_q / H_kv`` query heads per KV-tile CTA, reducing K/V HBM traffic and ``dK/dV``
    reductions by ``O(1/W)`` while dividing total CTAs by ``G``. Using the exact cached longest-processing-
    time (LPT) makespan imbalance ``rho = LPT_makespan / mean_sm_work`` on ``sm_count`` SMs selects the
    profitable ``(B, S, H_kv, W)`` regime across arbitrary SWA GQA models and avoids wave-cliff troughs.
    """
    if deterministic or window_size[0] < 0 or "FLASH_ATTENTION_BWD_PACK_GQA" in os.environ:
        return False
    if not env_flag("HALO_FA4_BWD_PACK_GQA_SWA", default=True):
        return False
    if q.ndim != 4 or k.ndim != 4 or k.shape[2] <= 0:
        return False
    gqa = q.shape[2] // k.shape[2]
    if gqa < 2:
        return False
    batch, seq_len = int(q.shape[0]), int(q.shape[1])
    win_eff = int(window_size[0]) + 1
    if win_eff <= 0 or win_eff >= seq_len:
        return False
    sms = (
        sm_count
        if sm_count is not None
        else (
            int(torch.cuda.get_device_properties(q.device).multi_processor_count) if q.device.type == "cuda" else 148
        )
    )
    rho, packed_ctas = _fa4_bwd_lpt_imbalance(batch, seq_len, int(k.shape[2]), win_eff, sms)
    return packed_ctas >= 128 and rho <= 1.06 + 0.16 * (512.0 / max(win_eff, 128))


class _DirectFlashAttn4:
    """Direct ``flash_attn.cute.interface._flash_attn_fwd/_bwd`` adapter bypassing nested ``torch.autograd.grad``."""

    def __init__(self, fwd_op, bwd_op) -> None:
        self._fwd_op = fwd_op
        self._bwd_op = bwd_op
        self._fwd_params = set(inspect.signature(fwd_op).parameters)
        bwd_params = list(inspect.signature(bwd_op).parameters)
        self._bwd_params = set(bwd_params)
        self._bwd_dout_first = bool(bwd_params and bwd_params[0] in ("dout", "do"))

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
        window_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _want_blackwell_cudnn_sdpa(q, k, v, window_size, flash_attention_deterministic()):
            out_bhsd, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                None,
                True,
                0.0,
                True,
                False,
                scale=scaling,
            )
            return out_bhsd.transpose(1, 2), lse
        kwargs: dict[str, object] = {"softmax_scale": scaling, "causal": True}
        if "return_lse" in self._fwd_params:
            kwargs["return_lse"] = True
        if "window_size" in self._fwd_params:
            kwargs["window_size"] = window_size
        elif "window_size_left" in self._fwd_params:
            kwargs["window_size_left"] = window_size[0]
            kwargs["window_size_right"] = window_size[1]
        out, lse, *_ = self._fwd_op(q, k, v, **kwargs)
        return out, lse

    def backward(
        self,
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        scaling: float,
        window_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dout_c = dout.contiguous()
        if lse.ndim == 4:
            seq_len = int(q.shape[1])
            zero = _cudnn_zero_i64(q.device)
            dq_bhsd, dk_bhsd, dv_bhsd = torch.ops.aten._scaled_dot_product_cudnn_attention_backward(
                dout_c.transpose(1, 2),
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                out.transpose(1, 2),
                lse,
                zero,
                zero,
                None,
                None,
                None,
                seq_len,
                seq_len,
                0.0,
                True,
                scale=scaling,
            )
            return dq_bhsd.transpose(1, 2), dk_bhsd.transpose(1, 2), dv_bhsd.transpose(1, 2)
        kwargs: dict[str, object] = {"softmax_scale": scaling, "causal": True}
        if "window_size" in self._bwd_params:
            kwargs["window_size"] = window_size
        elif "window_size_left" in self._bwd_params:
            kwargs["window_size_left"] = window_size[0]
            kwargs["window_size_right"] = window_size[1]
        deterministic = flash_attention_deterministic()
        if "deterministic" in self._bwd_params:
            kwargs["deterministic"] = deterministic
        use_pack_gqa = _want_fa4_bwd_pack_gqa(q, k, window_size, deterministic)
        if use_pack_gqa:
            os.environ["FLASH_ATTENTION_BWD_PACK_GQA"] = "1"
        try:
            res = (
                self._bwd_op(dout_c, q, k, v, out, lse, **kwargs)
                if self._bwd_dout_first
                else self._bwd_op(q, k, v, out, dout_c, lse, **kwargs)
            )
        finally:
            if use_pack_gqa:
                os.environ.pop("FLASH_ATTENTION_BWD_PACK_GQA", None)
        return res[0], res[1], res[2]

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float, window_size: tuple[int, int]
    ) -> torch.Tensor:
        return self.forward(q, k, v, scaling, window_size)[0]


def _adapt_flash_func(func):
    params = set(inspect.signature(func).parameters)
    has_dropout = "dropout_p" in params
    has_window = "window_size" in params
    has_deterministic = "deterministic" in params

    def call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float, window_size: tuple[int, int]):
        kwargs = {"softmax_scale": scaling, "causal": True}
        if has_dropout:
            kwargs["dropout_p"] = 0.0
        if has_window:
            kwargs["window_size"] = window_size
        elif window_size != (-1, -1):
            raise ValueError(
                f"Flash kernel {func.__module__}.{func.__name__} does not accept window_size={window_size}"
            )
        if has_deterministic:
            kwargs["deterministic"] = flash_attention_deterministic()
        out = func(q, k, v, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    return call


def _resolve_flash_callable(attn_impl: str | None):
    if not attn_impl or not is_flash_attn_implementation(attn_impl):
        return None
    cached = _flash_adapter_cache.get(attn_impl)
    if cached is not None:
        return cached
    if attn_impl == "flash_attention_4":
        try:
            fa4_ci = importlib.import_module("flash_attn.cute.interface")
            fwd_op = getattr(fa4_ci, "_flash_attn_fwd", None)
            bwd_op = getattr(fa4_ci, "_flash_attn_bwd", None)
            if fwd_op is not None and bwd_op is not None:
                fn = _DirectFlashAttn4(fwd_op, bwd_op)
                _flash_adapter_cache[attn_impl] = fn
                return fn
        except ImportError:
            pass
    if attn_impl == "flash_attention_3":
        try:
            fai = importlib.import_module("flash_attn_interface")

            fwd_op = getattr(fai, "_flash_attn_forward", None)
            bwd_op = getattr(fai, "_flash_attn_backward", None)
            if fwd_op is not None and bwd_op is not None:
                fn = _DirectFlashAttn3(fwd_op, bwd_op)
                _flash_adapter_cache[attn_impl] = fn
                return fn
        except ImportError:
            pass
    try:
        fn = _adapt_flash_func(flash_kernel(attn_impl, varlen=False))
    except ImportError:
        return None
    _flash_adapter_cache[attn_impl] = fn
    return fn


def _layer_window_size(sliding_window: int | None, seq_len: int) -> tuple[int, int]:
    if sliding_window and seq_len > sliding_window:
        return (sliding_window - 1, sliding_window - 1)
    return (-1, -1)

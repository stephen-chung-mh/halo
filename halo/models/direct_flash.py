"""Direct FlashAttention-3/4 forward/backward adapters and causal window helpers for custom autograd decoder layers."""

from __future__ import annotations

import importlib
import inspect
import os

import torch

from halo.models.attention.selection import (
    flash_attention_deterministic,
    flash_kernel,
    is_flash_attn_implementation,
)

_flash_adapter_cache: dict[str, object] = {}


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


def _want_fa4_bwd_pack_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    window_size: tuple[int, int],
    deterministic: bool,
) -> bool:
    """Enable FA4 backward GQA packing on large-token sliding-window layers with high GQA ratio.

    Sliding-window layers have uniform O(W) per-KV-tile work so packing GQA heads cuts K/V HBM traffic
    without triangular causal load imbalance, whereas full-causal layers and small-token shapes regress.
    """
    if deterministic or window_size[0] < 0 or "FLASH_ATTENTION_BWD_PACK_GQA" in os.environ:
        return False
    if os.environ.get("HALO_FA4_BWD_PACK_GQA_SWA", "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    if q.ndim != 4 or k.ndim != 4 or k.shape[2] <= 0:
        return False
    return (q.shape[2] // k.shape[2]) >= 4 and (q.shape[0] * q.shape[1]) >= 8192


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
        kwargs: dict[str, object] = {"softmax_scale": scaling, "causal": True}
        if "window_size" in self._bwd_params:
            kwargs["window_size"] = window_size
        elif "window_size_left" in self._bwd_params:
            kwargs["window_size_left"] = window_size[0]
            kwargs["window_size_right"] = window_size[1]
        deterministic = flash_attention_deterministic()
        if "deterministic" in self._bwd_params:
            kwargs["deterministic"] = deterministic
        dout_c = dout.contiguous()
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
            raise ValueError(f"Flash kernel {func.__module__}.{func.__name__} does not accept window_size={window_size}")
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

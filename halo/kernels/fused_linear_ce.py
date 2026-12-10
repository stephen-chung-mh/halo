"""Active-token-compacted, token-chunked single-pass fused linear cross-entropy with optional logit scaling and tanh
softcapping. Computes loss, token accuracy, and input/weight gradients in one pass without materializing full
``[B, S, V]`` logits or recomputing the output projection during backward."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from halo.env import env_flag, env_str
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp.fused_linear_ce_lowp import (
    deepgemm_head_bucket,
    lowp_head_ce_and_bwd_chunk,
    lowp_head_forward_chunk,
    resolve_lowp_head_plan,
)
from halo.kernels.lowp.fused_linear_ce_lowp import (
    warm_lowp_head_weights as warm_lowp_head_weights,
)
from halo.kernels.lowp.precision_plan import ResolvedPrecisionPlan

# Regime-adaptive wave-aligned chunk logit budgets at V=202k:
# - Capacity regime (T > 16k on <150 GiB, or T > 8k on <150 GiB): 1152 rows (~444 MiB).
# - B200 32k capacity (T > 16k on >=150 GiB): 2560 rows (10x256 2-CTA wave-aligned, ~987 MiB after fwd_arena release).
# - Mid-high capacity (8k < T <= 16k on >=150 GiB): 2560 rows (~987 MiB, 5 exact chunks for 12.8k active tokens).
# - Non-capacity (T <= 8k): 3584 rows on >=150 GiB or 2560 on <150 GiB (20x128, 98.5% Hopper SM wave efficiency).
_CHUNK_ELEMENTS_BUDGET = 1152 * 204800
_CHUNK_ELEMENTS_32K_B200 = 2560 * 204800
_CHUNK_ELEMENTS_MID_B200 = 2560 * 204800
_CHUNK_ELEMENTS_FAST_B200 = 3584 * 204800
_CHUNK_ELEMENTS_FAST_H200 = 2560 * 204800
_LARGE_VRAM_BYTES = 150 * (1024**3)
_MIN_CHUNK_ROWS = 512
_MAX_CHUNK_ROWS = 4096
_BLOCK_V = 4096
_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
_fast_ptx_device_cache: dict[int, bool] = {}
_device_total_mem_cache: dict[int, int] = {}


def _device_total_memory(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    idx = 0 if device.index is None else int(device.index)
    cached = _device_total_mem_cache.get(idx)
    if cached is not None:
        return cached
    total = int(torch.cuda.get_device_properties(device).total_memory)
    _device_total_mem_cache[idx] = total
    return total


def _supports_fast_ptx(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = 0 if device.index is None else int(device.index)
    cached = _fast_ptx_device_cache.get(idx)
    if cached is not None:
        return cached
    ok = torch.cuda.get_device_capability(device)[0] >= 9
    _fast_ptx_device_cache[idx] = ok
    return ok


def fused_sft_head_enabled() -> bool:
    """Whether ``DistributedSFTTrainer`` uses the active-token single-pass fused head when Liger is off."""
    return env_flag("HALO_FUSED_SFT_HEAD", True)


def _chunk_rows(
    n_active: int,
    vocab_size: int,
    *,
    total_tokens: int | None = None,
    device: torch.device | None = None,
    prefer_mxfp8_chunk: bool = False,
) -> int:
    if n_active <= 0:
        return 1
    raw = (env_str("HALO_FUSED_CE_CHUNK_SIZE", "") or "").strip()
    if raw:
        try:
            forced = int(raw)
            if forced > 0:
                return min(n_active, forced)
        except ValueError:
            pass
    budget = _CHUNK_ELEMENTS_BUDGET
    if device is not None and device.type == "cuda":
        t_ref = n_active if total_tokens is None else total_tokens
        large_vram = _device_total_memory(device) >= _LARGE_VRAM_BYTES
        wave_chunks = env_flag("HALO_FUSED_CE_WAVE_CHUNKS", True)
        if t_ref <= 8192:
            if large_vram:
                budget = _CHUNK_ELEMENTS_FAST_B200
            else:
                budget = _CHUNK_ELEMENTS_FAST_H200 if wave_chunks else (2048 * 204800)
        elif large_vram and prefer_mxfp8_chunk and wave_chunks:
            # 3584 rows (14x256) avoids cuBLASLt MXFP8's 2560-row wave trough and cuts W_lm reads (~1.8-3.5 ms).
            budget = _CHUNK_ELEMENTS_FAST_B200
        elif t_ref <= 16384 and large_vram:
            budget = _CHUNK_ELEMENTS_MID_B200
        elif large_vram and wave_chunks:
            budget = _CHUNK_ELEMENTS_32K_B200
    by_budget = max(_MIN_CHUNK_ROWS, budget // max(vocab_size, 1))
    # Snap down to a 128-row Tensor-Core tile multiple when above _MIN_CHUNK_ROWS.
    if by_budget >= 128:
        by_budget = (by_budget // 128) * 128
    return min(n_active, _MAX_CHUNK_ROWS, max(_MIN_CHUNK_ROWS, by_budget))


@triton.jit(do_not_specialize=["inv_denom_scalar"])
def _softcapped_ce_inplace_bwd_kernel(
    logits_ptr,
    bias_ptr,
    targets_ptr,
    losses_ptr,
    correct_ptr,
    inv_denom_ptr,
    inv_denom_scalar,
    stride_row,
    vocab_size,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_BIAS: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_DENOM_PTR: tl.constexpr,
    USE_FAST_PTX: tl.constexpr,
    RETURN_ACC: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_offset = row * stride_row
    target_idx = tl.load(targets_ptr + row).to(tl.int64)
    valid_t = (target_idx >= 0) & (target_idx < vocab_size)

    raw_t = tl.load(logits_ptr + row_offset + target_idx, mask=valid_t, other=0.0).to(tl.float32)
    if HAS_BIAS:
        raw_t += tl.load(bias_ptr + target_idx, mask=valid_t, other=0.0).to(tl.float32)
    if HAS_LOGIT_SCALE:
        raw_t = raw_t * logit_scale
    if HAS_SOFTCAP:  # noqa: SIM108
        z_t = softcap * libdevice.tanh(raw_t * inv_softcap)
    else:
        z_t = raw_t

    row_max = -float("inf")
    row_sum = 0.0
    best_val = -float("inf")
    best_idx = tl.full((), -1, dtype=tl.int64)

    for v_start in range(0, vocab_size, BLOCK_V):
        cols = v_start + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        raw = tl.load(logits_ptr + row_offset + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            raw += tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_LOGIT_SCALE:
            raw = raw * logit_scale
        if HAS_SOFTCAP:
            arg = raw * inv_softcap
            if USE_FAST_PTX:
                t_val = tl.inline_asm_elementwise(
                    "tanh.approx.f32 $0, $1;", "=f,f", [arg], dtype=tl.float32, is_pure=True, pack=1
                )
            else:
                t_val = libdevice.tanh(arg)
            z = softcap * t_val
        else:
            z = raw
        z_masked = tl.where(mask, z, -float("inf"))
        b_max = tl.max(z_masked, axis=0)
        new_max = tl.maximum(row_max, b_max)
        if USE_FAST_PTX:
            row_sum = row_sum * tl.math.exp2((row_max - new_max) * 1.4426950408889634) + tl.sum(
                tl.where(mask, tl.math.exp2((z_masked - new_max) * 1.4426950408889634), 0.0), axis=0
            )
        else:
            row_sum = row_sum * tl.exp(row_max - new_max) + tl.sum(
                tl.where(mask, tl.exp(z_masked - new_max), 0.0), axis=0
            )
        row_max = new_max
        if RETURN_ACC:
            block_argmax = v_start + tl.argmax(z_masked, axis=0).to(tl.int64)
            take = b_max > best_val
            best_val = tl.where(take, b_max, best_val)
            best_idx = tl.where(take, block_argmax, best_idx)

    lse = row_max + tl.log(row_sum)
    tl.store(losses_ptr + row, tl.where(valid_t, lse - z_t, 0.0))
    if RETURN_ACC:
        tl.store(correct_ptr + row, (valid_t & (best_idx == target_idx)).to(tl.int32))

    if COMPUTE_GRAD:
        inv_denom = tl.load(inv_denom_ptr).to(tl.float32) if HAS_INV_DENOM_PTR else inv_denom_scalar
        eff_scale = tl.where(valid_t, inv_denom, 0.0)
        for v_start in range(0, vocab_size, BLOCK_V):
            cols = v_start + tl.arange(0, BLOCK_V)
            mask = cols < vocab_size
            raw = tl.load(logits_ptr + row_offset + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                raw += tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_LOGIT_SCALE:
                raw = raw * logit_scale
            if HAS_SOFTCAP:
                arg = raw * inv_softcap
                if USE_FAST_PTX:
                    t = tl.inline_asm_elementwise(
                        "tanh.approx.f32 $0, $1;", "=f,f", [arg], dtype=tl.float32, is_pure=True, pack=1
                    )
                else:
                    t = libdevice.tanh(arg)
                z = softcap * t
            else:
                t = raw
                z = raw
            p = tl.math.exp2((z - lse) * 1.4426950408889634) if USE_FAST_PTX else tl.exp(z - lse)
            dz = tl.where(cols.to(tl.int64) == target_idx, p - 1.0, p) * eff_scale
            if HAS_SOFTCAP:
                dz = dz * (1.0 - t * t)
            if HAS_LOGIT_SCALE:
                dz = dz * logit_scale
            tl.store(logits_ptr + row_offset + cols, dz.to(logits_ptr.dtype.element_ty), mask=mask)


def _chunk_ce_and_grad_eager(
    logits_c: torch.Tensor,
    bias: torch.Tensor | None,
    targets_c: torch.Tensor,
    *,
    logit_scale: float | None,
    softcap: float | None,
    inv_denom: float,
    compute_grad: bool,
    return_acc: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Reference eager path for CPU or non-CUDA tensors."""
    raw = logits_c.float()
    if bias is not None:
        raw = raw + bias.float()
    if logit_scale is not None:
        raw = raw * logit_scale
    if softcap is not None:
        tanh = torch.tanh(raw / softcap)
        z = tanh * softcap
    else:
        tanh = None
        z = raw
    log_probs = F.log_softmax(z, dim=-1)
    nll = -log_probs.gather(1, targets_c.unsqueeze(1)).squeeze(1)
    correct = (z.argmax(dim=-1) == targets_c).to(torch.int32) if return_acc else None
    if not compute_grad:
        return nll, correct, None
    probs = log_probs.exp()
    probs.scatter_add_(1, targets_c.unsqueeze(1), torch.full_like(targets_c, -1.0, dtype=torch.float32).unsqueeze(1))
    dz = probs * inv_denom
    if tanh is not None:
        dz = dz * (1.0 - tanh.square())
    if logit_scale is not None:
        dz = dz * logit_scale
    return nll, correct, dz.to(logits_c.dtype)


class _FusedSoftcappedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        labels: torch.Tensor,
        num_items_in_batch: float | None,
        hidden_scale: float | None,
        logit_scale: float | None,
        softcap: float | None,
        vocab_cut: int | None,
        ignore_index: int,
        return_acc: bool,
        active_indices: torch.Tensor | None,
        active_indices_strictly_increasing: bool,
        precision_plan: ResolvedPrecisionPlan | None,
    ):
        batch, seq_len, hidden_dim = hidden_states.shape
        device = hidden_states.device
        w_eff = weight if vocab_cut is None else weight[:vocab_cut]
        b_eff = None if bias is None else (bias if vocab_cut is None else bias[:vocab_cut])
        vocab_size = w_eff.shape[0]
        need_x_grad = ctx.needs_input_grad[0]
        need_w_grad = ctx.needs_input_grad[1]
        need_b_grad = b_eff is not None and ctx.needs_input_grad[2]
        compute_grad = need_x_grad or need_w_grad or need_b_grad

        if seq_len <= 1:
            ctx.save_for_backward()
            ctx.has_grad = False
            ctx.input_shapes = (hidden_states.shape, weight.shape, None if bias is None else bias.shape)
            ctx.input_dtypes = (hidden_states.dtype, weight.dtype, None if bias is None else bias.dtype)
            ctx.input_device = device
            ctx.needs = (need_x_grad, need_w_grad, need_b_grad)
            zero_loss = torch.zeros((), device=device, dtype=torch.float32)
            zero_acc = torch.zeros((), device=device, dtype=torch.float32)
            ctx.mark_non_differentiable(zero_acc)
            return zero_loss, zero_acc

        shift_labels = labels[:, 1:].reshape(-1)
        if active_indices is not None:
            active_idx = active_indices.to(device=device, non_blocking=True)
        else:
            active_idx = torch.nonzero(shift_labels != ignore_index, as_tuple=False).squeeze(-1)
        n_active = int(active_idx.numel())
        if n_active == 0:
            ctx.save_for_backward()
            ctx.has_grad = False
            ctx.input_shapes = (hidden_states.shape, weight.shape, None if bias is None else bias.shape)
            ctx.input_dtypes = (hidden_states.dtype, weight.dtype, None if bias is None else bias.dtype)
            ctx.input_device = device
            ctx.needs = (need_x_grad, need_w_grad, need_b_grad)
            zero_loss = torch.zeros((), device=device, dtype=torch.float32)
            zero_acc = torch.zeros((), device=device, dtype=torch.float32)
            ctx.mark_non_differentiable(zero_acc)
            return zero_loss, zero_acc

        if isinstance(num_items_in_batch, torch.Tensor):
            inv_denom = num_items_in_batch.to(device=device, dtype=torch.float32).reciprocal()
            inv_denom_scalar = 1.0
            has_inv_denom_ptr = True
        else:
            denom = float(num_items_in_batch) if num_items_in_batch is not None else float(n_active)
            inv_denom_scalar = 1.0 / denom
            inv_denom = inv_denom_scalar
            has_inv_denom_ptr = False

        # Shift within each example before mapping the supervised positions into the full hidden tensor.
        shift_len = seq_len - 1
        full_idx = active_idx + active_idx // shift_len
        flat_hidden = hidden_states.reshape(-1, hidden_dim)

        use_triton = hidden_states.is_cuda
        lowp_plan = (
            resolve_lowp_head_plan(
                hidden_states,
                w_eff,
                need_x_grad=need_x_grad,
                need_w_grad=need_w_grad,
                need_b_grad=need_b_grad,
                n_active=n_active,
                precision_plan=precision_plan,
            )
            if use_triton
            else None
        )
        chunk = _chunk_rows(
            n_active,
            vocab_size,
            total_tokens=batch * seq_len,
            device=device,
            prefer_mxfp8_chunk=(lowp_plan is not None and lowp_plan.bwd_backend == "mxfp8"),
        )
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        correct_sum = torch.zeros((), device=device, dtype=torch.int64)
        dw_eff = torch.zeros_like(w_eff, dtype=torch.float32) if need_w_grad else None
        db_eff = torch.zeros_like(b_eff, dtype=torch.float32) if need_b_grad else None

        flat_grad_workspace = None
        grad_hidden = None
        use_grad_workspace = (
            use_triton
            and need_x_grad
            and not need_w_grad
            and not need_b_grad
            and (active_indices is None or active_indices_strictly_increasing)
            and hidden_scale is None
            and hidden_states.dtype == w_eff.dtype
            and vocab_size >= hidden_dim
            and (not torch.is_autocast_enabled(device.type) or torch.get_autocast_dtype(device.type) == w_eff.dtype)
        )
        # The dense expansion must fit in the expired logits. Aligned rows preserve GEMM pointer alignment.
        compact_rows = (
            use_grad_workspace
            and hidden_states.numel() <= min(n_active, chunk) * vocab_size
            and hidden_dim * hidden_states.element_size() % 256 == 0
        )
        if compact_rows:
            flat_grad_workspace = hidden_states.new_empty((n_active, hidden_dim))
        elif need_x_grad:
            grad_hidden = hidden_states.new_zeros(hidden_states.shape)
            if use_grad_workspace:
                flat_grad_workspace = grad_hidden.view(-1, hidden_dim)
        dirty_rows = 0
        has_bias = b_eff is not None
        has_scale = logit_scale is not None
        has_cap = softcap is not None
        l_scale = 1.0 if logit_scale is None else float(logit_scale)
        s_cap = 1.0 if softcap is None else float(softcap)
        inv_cap = 1.0 / s_cap
        bias_arg = b_eff.contiguous() if has_bias else w_eff

        use_fast_ptx = _supports_fast_ptx(device)
        inv_denom_arg = inv_denom if has_inv_denom_ptr else w_eff
        logits_width = lowp_plan.logits_width if lowp_plan is not None else vocab_size
        use_logits_buf = use_triton and (
            not torch.is_autocast_enabled(device.type) or torch.get_autocast_dtype(device.type) == w_eff.dtype
        )
        logits_rows = min(n_active, chunk)
        if lowp_plan is not None and lowp_plan.fwd_backend == "deepgemm":
            logits_rows = deepgemm_head_bucket(logits_rows)
        elif lowp_plan is not None and lowp_plan.fwd_backend == "scaled_mm":
            logits_rows = ((logits_rows + 15) // 16) * 16
        logits_buf = w_eff.new_empty((logits_rows, logits_width)) if use_logits_buf else None
        sf_mx_pool = (
            torch.empty(
                (
                    (((min(n_active, chunk) + 15) // 16) * 16 + 127) // 128 * 128,
                    ((vocab_size // (16 if lowp_plan.bwd_backend == "nvfp4" else 32) + 3) // 4) * 4,
                ),
                device=device,
                dtype=torch.uint8,
            )
            if (lowp_plan is not None and lowp_plan.bwd_backend in ("mxfp8", "nvfp4"))
            else None
        )
        for start in range(0, n_active, chunk):
            end = min(start + chunk, n_active)
            positions = full_idx[start:end]
            m = end - start
            if flat_grad_workspace is None:
                x_c = flat_hidden.index_select(0, positions)
            else:
                # The dense fallback can borrow its last m rows while at least m sorted targets remain.
                chunk_grad = flat_grad_workspace[start:end] if compact_rows else flat_grad_workspace[-m:]
                x_c = torch.index_select(flat_hidden, 0, positions, out=chunk_grad)
            if hidden_scale is not None:
                x_c = x_c * hidden_scale
            if x_c.dtype != w_eff.dtype:
                x_c = x_c.to(w_eff.dtype)
            y_c = shift_labels.index_select(0, active_idx[start:end])
            use_lowp_chunk = lowp_plan is not None and m >= 128
            if use_lowp_chunk:
                assert lowp_plan is not None
                logits_c = lowp_head_forward_chunk(x_c, w_eff, lowp_plan, logits_buf)
                del x_c
                losses_c, correct_c, dx_c = lowp_head_ce_and_bwd_chunk(
                    logits_c,
                    w_eff,
                    bias_arg,
                    y_c,
                    plan=lowp_plan,
                    inv_denom_arg=inv_denom_arg,
                    inv_denom_scalar=inv_denom_scalar,
                    has_inv_denom_ptr=has_inv_denom_ptr,
                    has_bias=has_bias,
                    has_scale=has_scale,
                    has_cap=has_cap,
                    l_scale=l_scale,
                    s_cap=s_cap,
                    inv_cap=inv_cap,
                    use_fast_ptx=use_fast_ptx,
                    return_acc=return_acc,
                    block_v=_BLOCK_V,
                    dx_out=(chunk_grad if flat_grad_workspace is not None else None),
                    sf_mx_pool=sf_mx_pool,
                    logits_buf=logits_buf,
                )
                loss_sum += losses_c.sum()
                if return_acc:
                    correct_sum += correct_c.sum()
                if flat_grad_workspace is not None:
                    if compact_rows:
                        del logits_c, dx_c, chunk_grad
                        continue
                    dirty_rows = max(m, dirty_rows)
                    if n_active - end < dirty_rows - 1:
                        dx_c = logits_c.view(-1)[: dx_c.numel()].view_as(dx_c).copy_(dx_c)
                        flat_grad_workspace[-dirty_rows:].zero_()
                        dirty_rows = 0
                    del logits_c
                    dest = flat_grad_workspace[:-dirty_rows] if dirty_rows else flat_grad_workspace
                    dest.index_copy_(0, positions, dx_c)
                    del dx_c
                    continue
                if hidden_scale is not None:
                    dx_c = dx_c * hidden_scale
                grad_hidden.view(-1, hidden_dim).index_copy_(0, positions, dx_c.to(hidden_states.dtype))
                del logits_c, dx_c
                continue
            if logits_buf is not None and logits_buf.shape[1] == vocab_size:
                logits_c = torch.matmul(x_c, w_eff.t(), out=logits_buf[:m])
            else:
                logits_c = torch.matmul(x_c, w_eff.t())
            if not need_w_grad:
                del x_c
            if use_triton:
                losses_c = torch.empty(m, device=device, dtype=torch.float32)
                correct_c = torch.empty(m, device=device, dtype=torch.int32) if return_acc else losses_c
                _softcapped_ce_inplace_bwd_kernel[(m,)](
                    logits_c,
                    bias_arg,
                    y_c,
                    losses_c,
                    correct_c,
                    inv_denom_arg,
                    inv_denom_scalar,
                    logits_c.stride(0),
                    vocab_size,
                    l_scale,
                    s_cap,
                    inv_cap,
                    HAS_BIAS=has_bias,
                    HAS_LOGIT_SCALE=has_scale,
                    HAS_SOFTCAP=has_cap,
                    HAS_INV_DENOM_PTR=has_inv_denom_ptr,
                    USE_FAST_PTX=use_fast_ptx,
                    RETURN_ACC=return_acc,
                    COMPUTE_GRAD=compute_grad,
                    BLOCK_V=_BLOCK_V,
                    num_warps=8,
                )
                dz_c = logits_c
            else:
                losses_c, correct_c, dz_c = _chunk_ce_and_grad_eager(
                    logits_c,
                    b_eff,
                    y_c,
                    logit_scale=logit_scale,
                    softcap=softcap,
                    inv_denom=inv_denom,
                    compute_grad=compute_grad,
                    return_acc=return_acc,
                )
            loss_sum += losses_c.sum()
            if return_acc:
                correct_sum += correct_c.sum()
            if flat_grad_workspace is not None:
                dx_c = torch.mm(dz_c, w_eff, out=chunk_grad)
                if compact_rows:
                    del logits_c, dz_c, dx_c, chunk_grad
                    continue
                dirty_rows = max(m, dirty_rows)
                # The final physical row has no target. R remaining targets leave at least R+1 rows past this chunk.
                if n_active - end < dirty_rows - 1:
                    # The GEMM has finished reading the logits, whose storage can now hold the overlapping source.
                    dx_c = logits_c.view(-1)[: dx_c.numel()].view_as(dx_c).copy_(dx_c)
                    flat_grad_workspace[-dirty_rows:].zero_()
                    dirty_rows = 0
                del logits_c, dz_c
                dest = flat_grad_workspace[:-dirty_rows] if dirty_rows else flat_grad_workspace
                dest.index_copy_(0, positions, dx_c)
                del dx_c
                continue
            if compute_grad:
                if need_x_grad:
                    dx_c = torch.matmul(dz_c, w_eff)
                    if hidden_scale is not None:
                        dx_c = dx_c * hidden_scale
                    grad_hidden.view(-1, hidden_dim).index_copy_(0, positions, dx_c.to(hidden_states.dtype))
                    del dx_c
                if need_w_grad:
                    dw_eff += torch.matmul(dz_c.t(), x_c).float()
                if need_b_grad:
                    db_eff += dz_c.float().sum(dim=0)
            del logits_c, dz_c

        del logits_buf, sf_mx_pool
        if compact_rows:
            grad_hidden = hidden_states.new_zeros(hidden_states.shape)
            grad_hidden.view(-1, hidden_dim).index_copy_(0, full_idx, flat_grad_workspace)
            del flat_grad_workspace
        elif dirty_rows:
            flat_grad_workspace[-dirty_rows:].zero_()
        loss = loss_sum * inv_denom
        token_acc = (correct_sum.float() / float(n_active)) if return_acc else torch.zeros((), device=device)

        grad_weight = None
        if need_w_grad:
            if vocab_cut is None:
                grad_weight = dw_eff.to(weight.dtype)
            else:
                grad_weight = torch.zeros_like(weight)
                grad_weight[:vocab_cut] = dw_eff.to(weight.dtype)

        grad_bias = None
        if need_b_grad:
            if vocab_cut is None:
                grad_bias = db_eff.to(bias.dtype)
            else:
                grad_bias = torch.zeros_like(bias)
                grad_bias[:vocab_cut] = db_eff.to(bias.dtype)

        ctx.has_grad = True
        ctx.save_for_backward(
            grad_hidden if grad_hidden is not None else torch.empty(0, device=device),
            grad_weight if grad_weight is not None else torch.empty(0, device=device),
            grad_bias if grad_bias is not None else torch.empty(0, device=device),
        )
        ctx.needs = (need_x_grad, need_w_grad, need_b_grad)
        ctx.mark_non_differentiable(token_acc)
        return loss, token_acc

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        if not ctx.has_grad:
            need_x, need_w, need_b = getattr(ctx, "needs", (False, False, False))
            if not (need_x or need_w or need_b):
                return (None,) * 14
            shapes, dtypes, dev = ctx.input_shapes, ctx.input_dtypes, ctx.input_device
            return (
                torch.zeros(shapes[0], device=dev, dtype=dtypes[0]) if need_x else None,
                torch.zeros(shapes[1], device=dev, dtype=dtypes[1]) if need_w else None,
                torch.zeros(shapes[2], device=dev, dtype=dtypes[2]) if need_b else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        grad_hidden, grad_weight, grad_bias = ctx.saved_tensors
        need_x, need_w, need_b = ctx.needs
        # Another first derivative of a retained graph must start from the original unit gradients.
        scale = torch.mul if torch._C._autograd._get_current_graph_task_keep_graph() else torch.Tensor.mul_
        gx = scale(grad_hidden, grad_loss.to(grad_hidden.dtype)) if need_x else None
        gw = scale(grad_weight, grad_loss.to(grad_weight.dtype)) if need_w else None
        gb = scale(grad_bias, grad_loss.to(grad_bias.dtype)) if need_b else None
        return gx, gw, gb, None, None, None, None, None, None, None, None, None, None, None


def fused_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    hidden_scale: float | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    vocab_cut: int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_token_accuracy: bool = True,
    active_indices: torch.Tensor | None = None,
    active_indices_strictly_increasing: bool = False,
    precision_plan: ResolvedPrecisionPlan | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal next-token cross-entropy over active positions without materializing ``[B, S, V]`` logits.

    Set ``active_indices_strictly_increasing`` when the supplied indices are known to be sorted and unique.
    """
    denom = (
        num_items_in_batch
        if isinstance(num_items_in_batch, torch.Tensor)
        else (None if num_items_in_batch is None else float(num_items_in_batch))
    )
    return _FusedSoftcappedLinearCE.apply(
        hidden_states,
        weight,
        bias,
        labels,
        denom,
        hidden_scale,
        logit_scale,
        softcap,
        vocab_cut,
        ignore_index,
        return_token_accuracy,
        active_indices,
        active_indices_strictly_increasing,
        precision_plan,
    )


def warm_fused_linear_ce_kernel(
    device: torch.device,
    dtype: torch.dtype,
    vocab_size: int,
    *,
    has_bias: bool = False,
    logit_scale: float | None = None,
    softcap: float | None = None,
    return_acc: bool = True,
) -> None:
    """Compile the Triton softcapped linear-CE kernel once on a 1-row dummy buffer at model load."""
    if device.type != "cuda":
        return
    logits = torch.zeros((1, vocab_size), device=device, dtype=dtype)
    bias = torch.zeros(vocab_size, device=device, dtype=dtype) if has_bias else logits
    targets = torch.zeros(1, device=device, dtype=torch.long)
    losses = torch.empty(1, device=device, dtype=torch.float32)
    correct = torch.empty(1, device=device, dtype=torch.int32)
    inv_denom = torch.ones((), device=device, dtype=torch.float32)
    s_cap = 1.0 if softcap is None else float(softcap)
    use_fast_ptx = _supports_fast_ptx(device)
    for has_ptr in (False, True):
        _softcapped_ce_inplace_bwd_kernel[(1,)](
            logits,
            bias,
            targets,
            losses,
            correct,
            inv_denom if has_ptr else logits,
            1.0,
            logits.stride(0),
            vocab_size,
            1.0 if logit_scale is None else float(logit_scale),
            s_cap,
            1.0 / s_cap,
            HAS_BIAS=has_bias,
            HAS_LOGIT_SCALE=logit_scale is not None,
            HAS_SOFTCAP=softcap is not None,
            HAS_INV_DENOM_PTR=has_ptr,
            USE_FAST_PTX=use_fast_ptx,
            RETURN_ACC=return_acc,
            COMPUTE_GRAD=True,
            BLOCK_V=_BLOCK_V,
            num_warps=8,
        )

"""TRL's SFTTrainer under the trainer spine, with tree packing, router aux-loss weighting, the CP loss and its own loss
metrics, folded across the world once per log."""

import functools
import inspect
import logging
import math
from collections.abc import Mapping
from functools import cached_property
from types import SimpleNamespace
from typing import ClassVar

import datasets
import torch
from transformers import Trainer
from trl import SFTTrainer
from trl.models.utils import _ForwardRedirection
from trl.trainer.utils import entropy_from_logits

from halo.distributed.context_parallel.sequence_chunks import cp_local_targets, cp_shift_against_full_labels
from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.env import env_flag, env_str
from halo.kernels.fused_linear_ce import (
    fused_linear_cross_entropy,
    fused_sft_head_enabled,
    warm_fused_linear_ce_kernel,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp.fused_linear_ce_lowp import fused_ce_lowp_mode, warm_lowp_head_weights
from halo.kernels.lowp.precision_plan import resolve_precision_plan
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.packed_position_ids import no_position_restart_context
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.generic_lora_accel import generic_single_gpu_lora_context
from halo.models.head_transform import HeadTransform, resolve_head_transform
from halo.models.host_embedding import stage_cpu_input_ids
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.balancing import expert_load_token_weights
from halo.models.moe.config_fields import require_router_aux_loss_coef
from halo.models.mtp.acceptance import MTP_ACCEPTANCE_GREEDY, MTP_ACCEPTANCE_TV, MTP_SCORED_POSITIONS, MTP_TOP1
from halo.runtime.ranks import get_global_world_size, is_global_main_process
from halo.trainers.construction.ctor_slots import get_ctor_arg, get_ctor_config, resolve_ctor_positions
from halo.trainers.construction.trainer_rules import reject_cp_packed_collator, reject_multi_document_collator
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.head_projection import resolve_output_embedding
from halo.trainers.hidden_state_forward import ProjectedModel, reject_backbone_without_image_inputs
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)

_CTOR_POSITIONS = resolve_ctor_positions(SFTTrainer, "model", "args", "data_collator", "train_dataset")


def _hand_trl_a_row_stand_in(ctor_args: tuple, kwargs: dict) -> tuple[tuple, dict, torch.utils.data.Dataset | None]:
    """``(ctor_args, kwargs, rows)``: a map-style torch dataset of collated rows (the token mix) swapped for a one-row
    ``datasets.Dataset`` of its first row, and the dataset to restore after the base init, else ``rows`` None. TRL
    type-checks ``train_dataset`` against the ``datasets`` classes before it reads ``skip_prepare_dataset``, under
    which it reads only the first row's keys."""
    rows = get_ctor_arg(ctor_args, kwargs, "train_dataset", _CTOR_POSITIONS)
    if not isinstance(rows, torch.utils.data.Dataset) or isinstance(
        rows, datasets.Dataset | torch.utils.data.IterableDataset
    ):
        return ctor_args, kwargs, None
    training_args = get_ctor_config(ctor_args, kwargs, _CTOR_POSITIONS)
    if not (getattr(training_args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"):
        raise ValueError(
            f"train_dataset is a map-style {type(rows).__name__} of collated rows, which TRL's dataset preparation "
            "cannot map over. Pass it with dataset_kwargs={'skip_prepare_dataset': True}, as disable_trl_dataset_prep "
            "sets."
        )
    stand_in = datasets.Dataset.from_list([rows[0]])
    if "train_dataset" in kwargs:
        return ctor_args, {**kwargs, "train_dataset": stand_in}, rows
    slot = _CTOR_POSITIONS["train_dataset"]
    return (*ctor_args[:slot], stand_in, *ctor_args[slot + 1 :]), kwargs, rows


def _replace_chunked_nll_loss_type(training_args) -> None:
    """TRL defaults an unset ``loss_type`` to ``chunked_nll`` when ``use_liger_kernel`` is off, whose forward projects
    ``lm_head`` itself: it skips the family's head transform, the router aux loss and the logits a subclass's loss
    reads."""
    if training_args is None or getattr(training_args, "loss_type", None) != "chunked_nll":
        return
    if is_global_main_process():
        logger.warning(
            "Setting loss_type to 'nll': TRL's 'chunked_nll' replaces the model's forward with its own lm_head "
            "projection, which skips the family's head transform and the router aux loss."
        )
    training_args.loss_type = "nll"


@torch.no_grad()
def _record_loss_metrics(
    metrics: WorldMetrics,
    outputs,
    inputs,
    labels,
    cp_shard: tuple[int, int] | None,
    *,
    training: bool,
    valid_tokens_hint: int | None = None,
    attended_tokens_hint: int | None = None,
) -> None:
    """No collective and no host read. ``cp_shard`` is ``(cp_rank, cp_size)`` when the forward covers its chunk alone;
    a non-final rank's last position then predicts the next chunk's first token, as in the loss."""
    logits = getattr(outputs, "logits", None)
    if labels is not None and logits is not None:
        if cp_shard is not None:
            shift_logits, shift_labels = cp_shift_against_full_labels(logits, labels, *cp_shard)
        else:
            # Prompt-learning adapters prepend virtual-token logits the labels do not cover.
            shift_logits, shift_labels = logits[:, logits.size(1) - labels.size(1) : -1], labels[:, 1:]
        mask = shift_labels != LABEL_IGNORE_INDEX
        tokens = mask.sum()
        metrics.fraction("mean_token_accuracy", ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum(), tokens)
        metrics.fraction("entropy", (entropy_from_logits(shift_logits) * mask).sum(), tokens)
    elif labels is not None and getattr(outputs, "token_accuracy", None) is not None:
        if valid_tokens_hint is not None and cp_shard is None:
            tokens = valid_tokens_hint
        else:
            targets = labels[:, 1:] if cp_shard is None else cp_local_targets(labels, *cp_shard)
            tokens = (targets != LABEL_IGNORE_INDEX).sum()
        metrics.fraction("mean_token_accuracy", outputs.token_accuracy * tokens, tokens)
    # The whole batch on every rank, padding-free rows by their length: the flush divides the world sum by the ranks
    # sharing a batch. Only train advances the run's counter; eval contributes a structural zero.
    if attended_tokens_hint is not None:
        attended = attended_tokens_hint
    else:
        attention_mask = inputs.get("attention_mask")
        attended = attention_mask.sum() if attention_mask is not None else inputs["input_ids"].numel()
    metrics.sum("attended_tokens", attended * int(training))

    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss is not None:
        # mean(): a family whose aux loss arrives per layer must still record one value.
        metrics.fraction("aux_loss", aux_loss.detach().mean(), 1)

    mtp_split = getattr(outputs, "mtp_loss_split", None)
    if mtp_split is not None:
        metrics.fraction("ntp_ce", mtp_split.next_token_sum, mtp_split.next_token_targets)
        metrics.fraction("mtp_ce", mtp_split.head_sum, mtp_split.head_targets)

    acceptance = getattr(outputs, "mtp_acceptance", None)
    if acceptance is not None:
        metrics.fraction(MTP_ACCEPTANCE_TV, acceptance.overlap_sum, acceptance.positions)
        metrics.fraction(MTP_ACCEPTANCE_GREEDY, acceptance.greedy_sum, acceptance.positions)
        metrics.fraction(MTP_TOP1, acceptance.top1_sum, acceptance.positions)
        metrics.sum(MTP_SCORED_POSITIONS, acceptance.positions)


_AUTO_MICROBATCH_DEFAULT_MAX_TOKENS = 8192
_AUTO_MICROBATCH_LARGE_VRAM_MAX_TOKENS = 16384
_AUTO_MICROBATCH_LARGE_VRAM_BYTES = 150 * (1024**3)
_AUTO_MICROBATCH_FORBIDDEN_KEYS = frozenset(
    {
        TREE_ATTENTION_KEY,
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
        "mm_encoder_outputs",
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "cu_seqlens_q",
        "cu_seqlens_k",
    }
)


def _auto_microbatch_max_tokens(device: torch.device | None = None) -> int | None:
    if not env_flag("HALO_SFT_AUTO_MICROBATCH", True):
        return None
    raw = (env_str("HALO_SFT_AUTO_MICROBATCH_MAX_TOKENS", "") or "").strip()
    if raw:
        try:
            val = int(raw)
            return val if val > 0 else None
        except ValueError:
            pass
    if (
        device is not None
        and device.type == "cuda"
        and torch.cuda.get_device_properties(device).total_memory >= _AUTO_MICROBATCH_LARGE_VRAM_BYTES
    ):
        return _AUTO_MICROBATCH_LARGE_VRAM_MAX_TOKENS
    return _AUTO_MICROBATCH_DEFAULT_MAX_TOKENS


def _resolve_auto_microbatch_size(inputs: dict, max_tokens: int) -> int | None:
    """Return ``micro_bs < B`` when a standard 2D batch ``[B, S]`` exceeds ``max_tokens`` and every tensor input slices
    cleanly along dim 0, else ``None``."""
    input_ids = inputs.get("input_ids")
    labels = inputs.get("labels")
    if not isinstance(input_ids, torch.Tensor) or not isinstance(labels, torch.Tensor):
        return None
    if input_ids.ndim != 2 or labels.ndim != 2 or input_ids.shape != labels.shape:
        return None
    batch, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if batch <= 1 or batch * seq_len <= max_tokens:
        return None
    if any(k in inputs and inputs[k] is not None for k in _AUTO_MICROBATCH_FORBIDDEN_KEYS):
        return None
    for v in inputs.values():
        if isinstance(v, torch.Tensor) and (v.ndim < 1 or int(v.shape[0]) != batch):
            return None
    micro_bs = max(1, max_tokens // seq_len)
    return micro_bs if micro_bs < batch else None


def _balanced_microbatch_spans(batch: int, micro_bs: int) -> list[tuple[int, int]]:
    """Partition ``batch`` into the minimum number of chunks ``<= micro_bs`` in large-first balanced order."""
    n_micro = math.ceil(batch / micro_bs)
    base, rem = divmod(batch, n_micro)
    spans: list[tuple[int, int]] = []
    pos = 0
    for idx in range(n_micro):
        sz = base + (1 if idx < rem else 0)
        spans.append((pos, pos + sz))
        pos += sz
    return spans


def _slice_batch_inputs(inputs: dict, start: int, end: int) -> dict:
    return {k: (v[start:end] if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}


class DistributedSFTTrainer(DistributedTrainerMixin, SFTTrainer):
    SUPPORTS_CP = True
    SUPPORTS_HYBRID_CP = True
    # Canonical last-stage loss; the PP-incompatible knobs are rejected in _split_pipeline_stage.
    PP_REFUSAL = None
    SUPPORTS_LOWP_PRECISION = True
    SUPPORTS_NATIVE_LOWP = True
    # Forwards with ``labels``, so ``*ForCausalLM.forward`` folds the router aux loss into outputs.loss.
    ROUTER_AUX_LOSS_ADDED_BY = "model_forward"
    # False lets loss-only eval take Liger's fused-CE ``skip_logits`` path; a subclass whose loss reads
    # ``outputs.logits`` must flip it (lce_forward returns None there, and raises without labels).
    LOSS_READS_LOGITS: ClassVar[bool] = False
    # False for a subclass whose own loss records none of the loss metrics below: their per-log flush would be a
    # world collective carrying nothing.
    RECORDS_LOSS_METRICS: ClassVar[bool] = True

    def __init__(self, *args, **kwargs):
        _replace_chunked_nll_loss_type(get_ctor_config(args, kwargs, _CTOR_POSITIONS))
        kwargs = self._init_distributed_config(kwargs, ctor_args=args, ctor_positions=_CTOR_POSITIONS)
        collator = get_ctor_arg(args, kwargs, "data_collator", _CTOR_POSITIONS)
        reject_cp_packed_collator(collator, is_cp_mode=self.parallelism_config.is_cp_mode)
        args, kwargs, rows = _hand_trl_a_row_stand_in(args, kwargs)
        super().__init__(*args, **kwargs)
        if rows is not None:
            # Every loader reads the dataset from here at train time; the base init kept the stand-in.
            self.train_dataset = rows
        # On the model the base built, so a model id handed to the constructor is checked too.
        reject_multi_document_collator(collator, getattr(self.model, "config", None))
        if self.parallelism_config.is_cp_mode:
            # The CP loss is its own mean: HF's num_items_in_batch scaling would inflate it cp_size x.
            self.model_accepts_loss_kwargs = False
        self._configure_distributed_modes()

        self._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
        self._cpu_sft_prep_cache = None
        self._cpu_sft_prep_ring: list[tuple[torch.Tensor, torch.cuda.Event]] = []
        self._fused_sft_projected_cache: dict[
            int, tuple[torch.nn.Module, object, torch.nn.Module, torch.nn.Module, ProjectedModel | None]
        ] = {}
        self._fused_head_transforms: dict[int, HeadTransform] = {}
        self._warm_fused_sft_head()

    def get_train_dataloader(self):
        loader = super().get_train_dataloader()
        args = getattr(self, "args", None)
        if (
            fused_sft_head_enabled()
            and torch.cuda.is_available()
            and not getattr(args, "use_cpu", False)
            and not getattr(args, "use_liger_kernel", False)
            and not getattr(args, "torch_compile", False)
            and not self.parallelism_config.is_cp_mode
            and not self.parallelism_config.is_pp_mode
            and not self.LOSS_READS_LOGITS
            and getattr(loader, "device", None) is not None
        ):
            # Defer H2D to ``_prepare_inputs`` so token metrics, auto-microbatch slicing, active-label indexing,
            # and all-ones mask verification run on CPU with zero GPU->CPU syncs.
            loader.device = None
        return loader

    def _stage_cpu_active_indices(self, dev: torch.device, active_cpu: torch.Tensor) -> torch.Tensor:
        """Transfer precomputed 1D active shifted indices to ``dev`` via one async pinned DMA on CUDA."""
        n = int(active_cpu.numel())
        if n == 0:
            return torch.empty(0, dtype=torch.long, device=dev)
        if dev.type != "cuda":
            return active_cpu.to(dev)
        ring = getattr(self, "_cpu_sft_prep_ring", None)
        if ring is None:
            ring = self._cpu_sft_prep_ring = []
        chosen = next((idx for idx, (_, done_event) in enumerate(ring) if done_event.query()), None)
        if chosen is None:
            if len(ring) < 8:
                ring.append((torch.empty(max(n, 16384), dtype=torch.long, pin_memory=True), torch.cuda.Event()))
                chosen = len(ring) - 1
            else:
                chosen = 0
                ring[0][1].synchronize()
        pinned, done_event = ring[chosen]
        if pinned.numel() < n:
            pinned = torch.empty(max(n, pinned.numel() * 2), dtype=torch.long, pin_memory=True)
            ring[chosen] = (pinned, done_event)
        view = pinned[:n]
        view.copy_(active_cpu)
        active_dev = view.to(dev, non_blocking=True)
        done_event.record(torch.cuda.current_stream(dev))
        if chosen != len(ring) - 1:
            ring.append(ring.pop(chosen))
        return active_dev

    def _prepare_inputs(self, inputs):
        """Precompute supervised indices and mask metadata on CPU before H2D to avoid GPU ``nonzero``/.all() syncs."""
        cpu_meta = None
        args = getattr(self, "args", None)
        if (
            fused_sft_head_enabled()
            and torch.cuda.is_available()
            and not getattr(args, "use_cpu", False)
            and not getattr(args, "use_liger_kernel", False)
            and not getattr(args, "torch_compile", False)
            and not self.parallelism_config.is_cp_mode
            and not self.LOSS_READS_LOGITS
            and isinstance(inputs, Mapping)
            and inputs.get(TREE_ATTENTION_KEY) is None
        ):
            labels_cpu = inputs.get("labels")
            if (
                isinstance(labels_cpu, torch.Tensor)
                and labels_cpu.device.type == "cpu"
                and labels_cpu.ndim == 2
                and labels_cpu.size(1) >= 2
            ):
                active_cpu = (labels_cpu[:, 1:].reshape(-1) != LABEL_IGNORE_INDEX).nonzero(as_tuple=False).squeeze(-1)
                attn_cpu = inputs.get("attention_mask")
                all_ones_mask = False
                attended_int = None
                if (
                    isinstance(attn_cpu, torch.Tensor)
                    and attn_cpu.device.type == "cpu"
                    and attn_cpu.ndim == 2
                    and (attn_cpu.dtype == torch.bool or not attn_cpu.is_floating_point())
                    and (attn_cpu != 1).nonzero(as_tuple=False).size(0) == 0
                ):
                    all_ones_mask = True
                    attended_int = int(attn_cpu.numel())
                cpu_meta = (labels_cpu.shape, active_cpu, int(active_cpu.numel()), attended_int, all_ones_mask)

        raw_input_ids_cpu = inputs.get("input_ids") if isinstance(inputs, Mapping) else None
        prepared = super()._prepare_inputs(inputs)
        if (
            isinstance(prepared, Mapping)
            and isinstance(raw_input_ids_cpu, torch.Tensor)
            and raw_input_ids_cpu.device.type == "cpu"
        ):
            input_ids_dev = prepared.get("input_ids")
            if isinstance(input_ids_dev, torch.Tensor) and input_ids_dev.is_cuda:
                stage_cpu_input_ids(input_ids_dev, raw_input_ids_cpu)
        if cpu_meta is not None and isinstance(prepared, Mapping):
            labels_shape, active_cpu, valid_int, attended_int, all_ones_mask = cpu_meta
            labels_dev = prepared.get("labels")
            if isinstance(labels_dev, torch.Tensor) and labels_dev.shape == labels_shape:
                active_dev = self._stage_cpu_active_indices(labels_dev.device, active_cpu)
                attn_dev = prepared.get("attention_mask")
                self._cpu_sft_prep_cache = (
                    labels_dev,
                    None if labels_dev.is_inference() else labels_dev._version,
                    attn_dev,
                    (
                        None
                        if (not isinstance(attn_dev, torch.Tensor) or attn_dev.is_inference())
                        else attn_dev._version
                    ),
                    active_dev,
                    valid_int,
                    attended_int,
                    all_ones_mask,
                )
            else:
                self._cpu_sft_prep_cache = None
        else:
            self._cpu_sft_prep_cache = None
        return prepared

    @property
    def _fused_forward_redirection(self) -> _ForwardRedirection:
        fr = getattr(self, "_forward_redirection", None)
        if fr is None:
            fr = _ForwardRedirection()
            self._forward_redirection = fr
        return fr

    def _warm_fused_sft_head(self) -> None:
        if self.model is None:
            return
        projected = self._resolve_fused_sft_projected(self.model)
        if projected is None:
            return
        weight = projected.head.linear.weight
        if not weight.is_cuda:
            return
        transform = projected.head.transform
        vocab_size = transform.vocab_size if transform.vocab_size is not None else weight.shape[0]
        warm_fused_linear_ce_kernel(
            weight.device,
            weight.dtype,
            vocab_size,
            has_bias=getattr(projected.head.linear, "bias", None) is not None,
            logit_scale=transform.logit_scale,
            softcap=transform.softcap,
            return_acc=True,
        )

    def _resolve_fused_sft_entry(self, model) -> tuple[torch.nn.Module, torch.nn.Module, ProjectedModel | None] | None:
        if model is None:
            return None
        config = self.parallelism_config
        args = getattr(self, "args", None)
        if (
            not fused_sft_head_enabled()
            or args is None
            or (getattr(args, "use_cpu", False) and env_str("HALO_FUSED_SFT_HEAD", "") == "")
            or getattr(args, "use_liger_kernel", False)
            or self.LOSS_READS_LOGITS
            or getattr(self, "aux_loss_enabled", False)
            or getattr(self, "label_smoother", None) is not None
            or getattr(self, "compute_loss_func", None) is not None
            or getattr(args, "loss_type", "nll") != "nll"
            or getattr(config, "is_cp_mode", False)
            or getattr(config, "is_tp_mode", False)
            or getattr(config, "is_pp_mode", False)
        ):
            return None
        cache = getattr(self, "_fused_sft_projected_cache", None)
        if cache is None:
            cache = {}
            self._fused_sft_projected_cache = cache
        key = id(model)
        accelerator = getattr(self, "accelerator", None)
        cached = cache.get(key)
        if cached is not None and cached[0] is model and cached[1] is accelerator:
            _, _, base, unwrapped, projected = cached
            if base._forward_hooks:
                return None
            return base, unwrapped, projected

        # Resolve wrappers once per (model, accelerator): recursive extract_model_from_parallel walks every submodule.
        base = base_transformers_model(model)
        unwrapped = accelerator.unwrap_model(model) if accelerator is not None else model
        transforms = getattr(self, "_fused_head_transforms", None)
        if transforms is None:
            transforms = {}
            self._fused_head_transforms = transforms
        base_key = id(base)
        try:
            reject_backbone_without_image_inputs(model)
            backbone = hidden_state_backbone(model)
            if base_key not in transforms:
                transforms[base_key] = resolve_head_transform(base)
            head = resolve_output_embedding(model, transforms[base_key])
            projected = None if (backbone is None or head.tuner is not None) else ProjectedModel(backbone, head)
        except (TypeError, ValueError):
            projected = None
        cache[key] = (model, accelerator, base, unwrapped, projected)
        if base._forward_hooks:
            return None
        return base, unwrapped, projected

    def _resolve_fused_sft_projected(self, model) -> ProjectedModel | None:
        entry = self._resolve_fused_sft_entry(model)
        return None if entry is None else entry[2]

    def _fused_sft_head_forward(
        self,
        projected: ProjectedModel,
        labels: torch.Tensor,
        num_items_in_batch,
        *,
        cached_active_indices: torch.Tensor | None = None,
        no_pos_restart: bool = False,
        **backbone_inputs,
    ):
        bump_forward_generation()
        # Reuse CPU-staged active indices when available; else precompute before backbone launch queue.
        if cached_active_indices is not None:
            active_indices = cached_active_indices
        else:
            active_indices = (
                torch.nonzero(labels[:, 1:].reshape(-1) != LABEL_IGNORE_INDEX, as_tuple=False).squeeze(-1)
                if labels.ndim == 2 and labels.shape[1] > 1
                else None
            )
        single_gpu = get_global_world_size() == 1
        ce_pref = fused_ce_lowp_mode()
        if torch.is_grad_enabled():
            head_w = getattr(projected.head.linear, "weight", None)
            if (
                isinstance(head_w, torch.Tensor)
                and head_w.is_cuda
                and not head_w.requires_grad
                and type(head_w.data) is torch.Tensor
            ):
                v_cut = projected.head.transform.vocab_size
                last_plan = getattr(projected.backbone, "_halo_last_precision_plan", None)
                backbone_qualified = bool(getattr(projected.backbone, "_halo_lowp_qualified", False))
                warm_qualified = last_plan.model_qualified if last_plan is not None else backbone_qualified
                step_tokens = int(labels.numel()) if isinstance(labels, torch.Tensor) else None
                warm_plan = resolve_precision_plan(
                    head_w.device,
                    tokens=step_tokens,
                    auto_min_m=1024 if single_gpu else 2048,
                    ce_pref=ce_pref,
                    model_qualified=warm_qualified,
                    single_gpu=single_gpu,
                )
                warm_lowp_head_weights(
                    head_w if v_cut is None else head_w[:v_cut],
                    n_active=active_indices.numel() if active_indices is not None else 0,
                    precision_plan=warm_plan,
                )
        with no_position_restart_context(enabled=no_pos_restart):
            hidden = projected.backbone(**{**backbone_inputs, "use_cache": False}).last_hidden_state
        head_proj = projected.head.projector()
        ce_plan = getattr(projected.backbone, "_halo_last_precision_plan", None)
        if ce_plan is None:
            ce_plan = resolve_precision_plan(
                hidden.device,
                ce_pref=ce_pref,
                model_qualified=False,
                single_gpu=single_gpu,
            )
        loss, token_acc = fused_linear_cross_entropy(
            hidden,
            head_proj.weight,
            labels,
            bias=head_proj.bias,
            num_items_in_batch=num_items_in_batch,
            hidden_scale=head_proj.transform.hidden_scale,
            logit_scale=head_proj.transform.logit_scale,
            softcap=head_proj.transform.softcap,
            vocab_cut=head_proj.transform.vocab_size,
            return_token_accuracy=True,
            active_indices=active_indices,
            active_indices_strictly_increasing=True,
            precision_plan=ce_plan,
        )
        if (
            self.model_accepts_loss_kwargs
            and num_items_in_batch is not None
            and self.args.average_tokens_across_devices
        ):
            if self.args.n_gpu > 1:
                loss = loss * self.args.n_gpu
            else:
                loss = loss * (self.accelerator.num_processes // self.get_tp_size())
        return SimpleNamespace(loss=loss, logits=None, token_accuracy=token_acc)

    def _can_use_fused_sft_head(
        self, model, inputs, labels, *, return_outputs: bool, prediction_loss_only: bool | None
    ) -> tuple[torch.nn.Module, ProjectedModel] | None:
        if labels is None or inputs.get("output_hidden_states") or inputs.get("output_attentions"):
            return None
        if return_outputs and not (
            prediction_loss_only is True
            and self.compute_metrics is None
            and self.preprocess_logits_for_metrics is None
        ):
            return None
        entry = self._resolve_fused_sft_entry(model)
        if entry is None or entry[2] is None:
            return None
        return entry[1], entry[2]

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Under CP, the wrapper's loss on this rank's chunk. Metrics are recorded for the once-per-log flush, where
        TRL gathers and reads them per micro-batch."""
        self._warn_once_on_empty_labels(inputs)
        prediction_loss_only = inputs.pop("_prediction_loss_only", None)
        inputs["use_cache"] = False
        config = self.parallelism_config
        cp_shard = (self.cp_config.cp_rank, config.cp_size) if config.is_cp_mode else None
        if cp_shard is not None:
            self._pad_to_cp_multiple(inputs)
        # Set aside: HF pops the labels under a label smoother or a compute_loss_func.
        labels = inputs.get("labels")
        prep = getattr(self, "_cpu_sft_prep_cache", None)
        self._cpu_sft_prep_cache = None
        cached_active = None
        valid_hint = None
        attended_hint = None
        all_ones_mask = False
        labels_ver = None if (labels is None or labels.is_inference()) else labels._version
        if prep is not None and labels_ver is not None and prep[0] is labels and prep[1] == labels_ver:
            cached_active = prep[4]
            valid_hint = prep[5]
            attn_now = inputs.get("attention_mask")
            attn_ver = (
                None if (not isinstance(attn_now, torch.Tensor) or attn_now.is_inference()) else attn_now._version
            )
            if attn_now is prep[2] and attn_ver is not None and attn_ver == prep[3]:
                attended_hint = prep[6]
                all_ones_mask = bool(prep[7])
        tok_src = labels if isinstance(labels, torch.Tensor) else inputs.get("input_ids")
        step_tokens = int(tok_src.numel()) if isinstance(tok_src, torch.Tensor) else 0
        single_gpu_generic = (
            cp_shard is None
            and get_global_world_size() == 1
            and getattr(getattr(self, "args", None), "n_gpu", 1) <= 1
            and getattr(self, "_pp_runner", None) is None
            and not getattr(config, "is_tp_mode", False)
            and not getattr(config, "is_pp_mode", False)
            and not getattr(config, "has_ep_group", False)
        )
        opt_stepped = getattr(getattr(self, "state", None), "global_step", 0) > 0
        with generic_single_gpu_lora_context(
            model,
            tokens=step_tokens,
            enabled=single_gpu_generic,
            optimizer_stepped=opt_stepped,
        ):
            if cp_shard is not None:
                # No num_items_in_batch: per-token loss scaling is wrong under CP.
                loss, outputs = Trainer.compute_loss(self, model, inputs, return_outputs=True)
            elif (
                fused_target := self._can_use_fused_sft_head(
                    model, inputs, labels, return_outputs=return_outputs, prediction_loss_only=prediction_loss_only
                )
            ) is not None:
                unwrapped_model, projected = fused_target
                tree_plan = inputs.get(TREE_ATTENTION_KEY)
                backbone_inputs = {k: v for k, v in inputs.items() if k != "labels"}
                drop_mask = (
                    all_ones_mask
                    and backbone_inputs.get("position_ids") is None
                    and backbone_inputs.get("pixel_values") is None
                    and backbone_inputs.get("pixel_values_videos") is None
                    and backbone_inputs.get("mm_encoder_outputs") is None
                )
                if drop_mask:
                    backbone_inputs["attention_mask"] = None
                effective_num_items = (
                    num_items_in_batch
                    if (self.model_accepts_loss_kwargs or getattr(self, "_auto_microbatch_active", False))
                    else None
                )
                if isinstance(effective_num_items, torch.Tensor) and effective_num_items.device.type == "cpu":
                    effective_num_items = float(effective_num_items)
                fused_fn = functools.partial(
                    self._fused_sft_head_forward,
                    projected=projected,
                    labels=labels,
                    num_items_in_batch=effective_num_items,
                    cached_active_indices=cached_active,
                    no_pos_restart=drop_mask or backbone_inputs.get("position_ids") is None,
                )
                with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
                    outputs = self._fused_forward_redirection(
                        model,
                        unwrapped_model,
                        fused_fn,
                        **backbone_inputs,
                    )
                loss = outputs.loss
            else:
                self._add_trl_forward_inputs(inputs, prediction_loss_only)
                tree_plan = inputs.get(TREE_ATTENTION_KEY)
                with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
                    loss, outputs = Trainer.compute_loss(
                        self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
                    )
                loss = self._weigh_router_aux_loss(model, loss, outputs, num_items_in_batch)
        training = self.model.training
        _record_loss_metrics(
            self._loss_metrics["train" if training else "eval"],
            outputs,
            inputs,
            labels,
            cp_shard,
            training=training,
            valid_tokens_hint=valid_hint,
            attended_tokens_hint=attended_hint,
        )
        return (loss, outputs) if return_outputs else loss

    def _can_auto_microbatch(self, model, inputs: dict) -> tuple[int, int] | None:
        if model is None:
            return None
        device = getattr(getattr(self, "accelerator", None), "device", None)
        max_tokens = _auto_microbatch_max_tokens(device)
        if max_tokens is None:
            return None
        config = self.parallelism_config
        args = getattr(self, "args", None)
        if (
            args is None
            or getattr(self, "_pp_runner", None) is not None
            or self.accelerator.num_processes > 1
            or getattr(args, "n_gpu", 1) > 1
            or getattr(config, "is_cp_mode", False)
            or getattr(config, "is_tp_mode", False)
            or getattr(config, "is_pp_mode", False)
            or getattr(config, "has_ep_group", False)
            or getattr(self, "aux_loss_enabled", False)
            or getattr(self, "label_smoother", None) is not None
            or getattr(self, "compute_loss_func", None) is not None
            or getattr(args, "loss_type", "nll") != "nll"
        ):
            return None
        micro_bs = _resolve_auto_microbatch_size(inputs, max_tokens)
        if micro_bs is None:
            return None
        if not (self.model_accepts_loss_kwargs or self._resolve_fused_sft_projected(model) is not None):
            return None
        return micro_bs, int(inputs["input_ids"].shape[0])

    def _run_training_step(self, model, inputs, num_items_in_batch=None):
        plan = self._can_auto_microbatch(model, inputs)
        if plan is None:
            return super()._run_training_step(model, inputs, num_items_in_batch)
        micro_bs, batch = plan
        model.train()
        raw_labels = inputs["labels"]
        slice_on_cpu = isinstance(raw_labels, torch.Tensor) and raw_labels.device.type == "cpu"
        if slice_on_cpu:
            full_active_int = max(1, int((raw_labels[:, 1:] != LABEL_IGNORE_INDEX).nonzero(as_tuple=False).size(0)))
            full_active = float(full_active_int)
        else:
            inputs = self._prepare_inputs(inputs)
            full_labels = inputs["labels"]
            full_active = (full_labels[:, 1:] != LABEL_IGNORE_INDEX).sum().clamp_min(1)
        if num_items_in_batch is not None and self.model_accepts_loss_kwargs:
            effective_num_items = num_items_in_batch
            scale_by_grad_accum = False
        else:
            effective_num_items = full_active
            scale_by_grad_accum = self.current_gradient_accumulation_steps > 1
        use_fused = self._resolve_fused_sft_projected(model) is not None

        total_loss: torch.Tensor | None = None
        self._auto_microbatch_active = True
        try:
            for start, end in _balanced_microbatch_spans(batch, micro_bs):
                micro_inputs = _slice_batch_inputs(inputs, start, end)
                if slice_on_cpu:
                    micro_inputs = self._prepare_inputs(micro_inputs)
                with self.compute_loss_context_manager():
                    if use_fused or self.model_accepts_loss_kwargs:
                        micro_loss = self.compute_loss(model, micro_inputs, num_items_in_batch=effective_num_items)
                    else:
                        micro_loss = self.compute_loss(model, micro_inputs, num_items_in_batch=None)
                        micro_active = (micro_inputs["labels"][:, 1:] != LABEL_IGNORE_INDEX).sum()
                        denom_t = (
                            full_active
                            if isinstance(full_active, torch.Tensor)
                            else torch.tensor(full_active, device=micro_loss.device, dtype=micro_loss.dtype)
                        )
                        micro_loss = micro_loss * (micro_active.to(micro_loss.dtype) / denom_t.to(micro_loss.dtype))
                if scale_by_grad_accum:
                    micro_loss = micro_loss / self.current_gradient_accumulation_steps
                self.accelerator.backward(micro_loss)
                detached = micro_loss.detach()
                total_loss = detached if total_loss is None else total_loss + detached
                del micro_loss
        finally:
            self._auto_microbatch_active = False

        assert total_loss is not None
        return total_loss

    def _add_trl_forward_inputs(self, inputs, prediction_loss_only: bool | None) -> None:
        """The forward inputs ``SFTTrainer.compute_loss`` adds: router logits where TRL weighs the aux loss and, under
        Liger, the skip-logits verdict, token accuracy and DFT's token scaling."""
        if self.aux_loss_enabled:
            inputs["output_router_logits"] = True
        if self.args.use_liger_kernel:
            inputs["skip_logits"] = (
                self.model.training
                or self.args.prediction_loss_only
                or (
                    self.compute_metrics is None
                    and self.preprocess_logits_for_metrics is None
                    and prediction_loss_only is not False
                )
            )
            inputs["return_token_accuracy"] = True
            inputs["use_token_scaling"] = self.args.loss_type == "dft"

    def _pad_to_cp_multiple(self, inputs) -> None:
        """Pad sequence columns in place to a multiple of ``cp_size``, with the tokenizer's pad id (never vocabulary
        token 0) on ``input_ids`` and the ignore index on ``labels``."""
        cp_size = self.parallelism_config.cp_size
        labels = inputs.get("labels")
        if labels is None or labels.shape[1] % cp_size == 0:
            return
        pad_len = cp_size - labels.shape[1] % cp_size
        pad_token_id = resolve_tokenizer(self.processing_class).pad_token_id
        if pad_token_id is None:
            raise ValueError(
                "Context parallelism pads every sequence to a multiple of "
                "context_parallel_size and needs the tokenizer's pad_token_id; the "
                "processing_class passed to the trainer has none. Set one (commonly the "
                "EOS token) rather than padding with vocabulary token 0."
            )
        fills = {"input_ids": pad_token_id, "labels": LABEL_IGNORE_INDEX, "attention_mask": 0, "position_ids": 0}
        for key, fill in fills.items():
            if key in inputs:
                inputs[key] = torch.nn.functional.pad(inputs[key], (0, pad_len), value=fill)

    def _weigh_router_aux_loss(self, model, loss, outputs, num_items_in_batch):
        """``coef x mean(aux)`` per optimizer step, ``coef x aux`` in an eval batch; HF's ``num_items_in_batch`` path
        would weigh the aux mean ``processes x accumulation`` times. The forward adds the term only when handed labels,
        which HF withholds under a label smoother or ``compute_loss_func``; it is then added here alone."""
        aux = outputs.get("aux_loss") if isinstance(outputs, dict) else None
        if aux is None or num_items_in_batch is None:
            return loss
        weighted = require_router_aux_loss_coef(base_transformers_model(model).config) * aux.to(loss.dtype)
        forward_added = weighted if self.label_smoother is None and self.compute_loss_func is None else 0.0
        target = weighted / self.current_gradient_accumulation_steps if model.training else weighted
        # The factor Trainer.compute_loss multiplies a loss by on the num_items_in_batch path.
        if not self.args.average_tokens_across_devices:
            hf_loss_scale = 1
        elif self.args.n_gpu > 1:
            hf_loss_scale = self.args.n_gpu
        else:
            hf_loss_scale = self.accelerator.num_processes // self.get_tp_size()
        return loss - forward_added * hf_loss_scale + target

    def log(self, logs: dict[str, float], start_time: float | None = None):
        """Fold the deferred loss-metric sums into ``_metrics`` before the base trainer averages them."""
        self._drain_loss_metrics()
        super().log(logs, start_time)

    def _drain_loss_metrics(self):
        """COLLECTIVE outside PP. A window with no loss forward anywhere emits nothing rather than a 0.0 accuracy. PP
        records nothing here, so it skips the flush, as does a subclass with :attr:`RECORDS_LOSS_METRICS` off."""
        if self._pp_runner is not None or not self.RECORDS_LOSS_METRICS:
            return
        mode = "train" if self.model.training else "eval"
        world = self._loss_metrics[mode].flush()
        if not world:
            return
        # Every rank records its whole batch, which the ranks of a TP/ETP/CP group share.
        attended = int(world.pop("attended_tokens")) // self.parallelism_config.non_dp_replication_factor
        self._total_train_tokens += attended
        self._metrics[mode]["num_attended_tokens_seen"] = [self._total_train_tokens]
        for key, value in world.items():
            self._metrics[mode][key].append(value)

    @cached_property
    def _forward_accepts_skip_logits(self) -> bool:
        """Whether forward was patched with Liger ``lce_forward``; read at the first eval step, so both the class-level
        patch and TRL's instance-level re-application are visible."""
        model = self._top_level_model()
        try:
            return "skip_logits" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            return False

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Route loss-only eval through Liger's fused CE rather than materialize full ``[B, S, vocab]`` fp32 logits;
        every other clause names a consumer that still needs real logits."""
        if (
            prediction_loss_only
            and not self.LOSS_READS_LOGITS
            and not self.parallelism_config.is_cp_mode
            and self.args.use_liger_kernel
            and "skip_logits" not in inputs
            and inputs.get("labels") is not None
            and self._forward_accepts_skip_logits
        ):
            inputs = {**inputs, "skip_logits": True}
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)

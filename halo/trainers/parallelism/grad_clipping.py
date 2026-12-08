"""Gradient clipping: the ``clip_grad_norm_`` each parallel mode installs, the true global L2 norm they reduce across
EP/TP/FSDP/PP shards, and the primitives every clip path shares."""

from __future__ import annotations

import math
import types
from collections import OrderedDict
from collections.abc import Callable
from operator import attrgetter

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor
from transformers.modeling_utils import PreTrainedModel

from halo.distributed.mesh import MeshDim, dp_group, mesh_dim_names, tp_group
from halo.hardware import current_device
from halo.kernels.multi_tensor_norm import multi_tensor_l2_norm_sq
from halo.models.static_graph import contiguous_grad_slab_if_exact
from halo.trainers.parallelism.ep_layers import require_ep_config


def require_l2(norm_type, path: str) -> None:
    """Every distributed clip sums squared L2 shard norms across ranks, so any other norm would come back silently
    wrong."""
    if norm_type != 2:
        raise ValueError(
            f"{path} gradient clipping sums squared L2 norms across shards and supports norm_type=2 only, "
            f"got {norm_type}."
        )


def trainable_clip_params(parameters) -> list[nn.Parameter]:
    """``parameters`` may be a module or a one-shot iterable. Returns empty rather than short-circuit: the distributed
    clips issue collectives, so the caller answers with a zero norm."""
    if hasattr(parameters, "parameters"):
        parameters = parameters.parameters()
    return [p for p in parameters if p.requires_grad]


def is_clipping_enabled(max_norm) -> bool:
    """``max_grad_norm <= 0`` or unset disables clipping (HF's convention), where scaling by ``0 / norm`` would zero
    every gradient. transformers' infinite threshold at ``<= 0`` clips nothing either, so it skips the pass."""
    return bool(max_norm) and 0 < max_norm < math.inf


def local_grad_shards(params) -> list[torch.Tensor]:
    """``_foreach`` ops refuse DTensors and plain tensors together."""
    return [g.to_local() if isinstance(g, DTensor) else g for g in (p.grad for p in params) if g is not None]


def local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
    """This rank's summed squared L2 norms, 0-dim on ``device``, accumulated in fp32 rather than the shard's bf16. An
    empty list returns a zero, since every caller reduces the result across ranks."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    slab = contiguous_grad_slab_if_exact(shards)
    if slab is not None:
        return torch.linalg.vector_norm(slab, dtype=torch.float32).pow(2).to(device)
    if len(shards) >= 8:
        fused = multi_tensor_l2_norm_sq(shards, device=device)
        if fused is not None:
            return fused
    norms = torch._foreach_norm(shards, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)


def clip_coefficient(max_norm: float | torch.Tensor, total_norm: torch.Tensor) -> torch.Tensor:
    """``min(1, max_norm / total_norm)``, device-resident. ``nan_to_num`` before the clamp leaves gradients untouched
    on a NaN norm; the epsilon guards an all-zero step, as torch's own clip does."""
    return torch.nan_to_num(max_norm / (total_norm + 1e-6), nan=1.0).clamp(max=1.0)


def scale_shards_to_max_norm_(
    shards: list[torch.Tensor], max_norm: float | torch.Tensor, total_norm: torch.Tensor
) -> None:
    """Scale unconditionally, so no path pays a host sync to decide whether to clip; ``max_norm`` is taken as given for
    the same reason."""
    if not shards:
        return
    coeff = clip_coefficient(max_norm, total_norm)
    slab = contiguous_grad_slab_if_exact(shards)
    if slab is not None:
        slab.mul_(coeff)
        return
    torch._foreach_mul_(shards, coeff)


def pp_clip_grad_norm(parameters, max_norm, norm_type=2) -> torch.Tensor:
    """For a stage whose every parameter is a DTensor, each sharded across exactly one stage's DP group, so the world
    sum of local squared norms is the global one."""
    require_l2(norm_type, "Pipeline-parallel")
    shards = local_grad_shards(trainable_clip_params(parameters))
    local = local_grad_norm_sq(shards, device=current_device())
    dist.all_reduce(local, op=dist.ReduceOp.SUM)
    total_norm = local.sqrt()
    if is_clipping_enabled(max_norm):
        scale_shards_to_max_norm_(shards, max_norm, total_norm)
    return total_norm


def _attach_fast_module_train(target: nn.Module) -> bool:
    """Attach a live non-recursive ``train()`` fast path to ``target`` with deferred writes and full fallback.

    Preserves all PyTorch and HuggingFace ``PreTrainedModel`` semantics: per-call type validation (detects late
    class edits to ``train``, ``children``, ``named_children``, ``__setattr__``, or ``training`` descriptors),
    fail-closed delegation whenever ``use_kernels`` is active on any ``PreTrainedModel`` node, plain-dict/OrderedDict
    ``_modules`` checks, hash-free traversal, and zero partial mutations before delegating to
    ``type(target).train(target, mode)`` on any custom override."""
    base_train = nn.Module.train
    pt_train = PreTrainedModel.train
    allowed_trains = (base_train, pt_train)
    base_children = nn.Module.children
    base_named_children = nn.Module.named_children
    base_setattr = nn.Module.__setattr__
    plain_dict_types = (dict, OrderedDict)
    if type(target).train not in allowed_trains:
        return False
    if "train" in target.__dict__ or getattr(target, "_halo_fast_train_installed", False):
        return False

    def fast_train(mode: bool = True):
        if not isinstance(mode, bool):
            raise ValueError("training mode is expected to be boolean")
        tcls = type(target)
        td = target.__dict__
        t_train = tcls.train
        if (
            t_train not in allowed_trains
            or (pt_train is not None and t_train is pt_train and getattr(target, "use_kernels", False))
            or tcls.children is not base_children
            or tcls.named_children is not base_named_children
            or "children" in td
            or "named_children" in td
            or "training" not in td
        ):
            return tcls.train(target, mode)
        tmods = td.get("_modules")
        if type(tmods) not in plain_dict_types:
            return tcls.train(target, mode)
        to_flip: list[dict] = []
        setattr_nodes: list[nn.Module] = []
        if tcls.__setattr__ is not base_setattr or any("training" in c.__dict__ for c in tcls.__mro__):
            setattr_nodes.append(target)
        elif td["training"] is not mode:
            to_flip.append(td)
        stack = list(tmods.values())
        pop = stack.pop
        extend = stack.extend
        append_flip = to_flip.append
        append_setattr = setattr_nodes.append
        fast_types: set[type] = set()
        pt_fast_types: set[type] = set()
        setattr_types: set[type] = set()
        pt_setattr_types: set[type] = set()
        while stack:
            m = pop()
            if m is None:
                continue
            cls = type(m)
            d = m.__dict__
            if "train" in d or "children" in d or "named_children" in d or "training" not in d:
                return tcls.train(target, mode)
            if cls in fast_types:
                if d["training"] is not mode:
                    append_flip(d)
            elif cls in pt_fast_types:
                if getattr(m, "use_kernels", False):
                    return tcls.train(target, mode)
                if d["training"] is not mode:
                    append_flip(d)
            elif cls in setattr_types:
                append_setattr(m)
            elif cls in pt_setattr_types:
                if getattr(m, "use_kernels", False):
                    return tcls.train(target, mode)
                append_setattr(m)
            else:
                c_train = cls.train
                if (
                    c_train not in allowed_trains
                    or cls.children is not base_children
                    or cls.named_children is not base_named_children
                ):
                    return tcls.train(target, mode)
                is_pt = pt_train is not None and c_train is pt_train
                if is_pt and getattr(m, "use_kernels", False):
                    return tcls.train(target, mode)
                if cls.__setattr__ is base_setattr and not any("training" in c.__dict__ for c in cls.__mro__):
                    (pt_fast_types if is_pt else fast_types).add(cls)
                    if d["training"] is not mode:
                        append_flip(d)
                else:
                    (pt_setattr_types if is_pt else setattr_types).add(cls)
                    append_setattr(m)
            mods = d.get("_modules")
            if mods is not None:
                if type(mods) not in plain_dict_types:
                    return tcls.train(target, mode)
                if mods:
                    extend(mods.values())
        for d in to_flip:
            d["training"] = mode
        for m in setattr_nodes:
            m.training = mode
        return target

    target.train = fast_train  # type: ignore[method-assign]
    target._halo_fast_train_installed = True
    return True


class GradientClippingMixin:
    def _install_ep_clip(self) -> None:
        """A model without EP layers here skipped EP patching and its experts would drift apart silently, so it raises
        at install, as does a missing EP config."""
        if not self._ep_layers():
            raise RuntimeError(
                "EP gradient clipping is being installed on a model with no EP-patched layers, so expert "
                "gradient synchronization will not work and experts on different ranks would silently "
                "diverge. Load the model with EP patching (via load_distributed_model), or drop "
                "expert_parallel_size for a dense model."
            )
        require_ep_config(self._ep_config)

        def sync(params: list) -> None:
            # Before the norm, so the clip runs on fully-synced grads and matches on every rank.
            self._run_deferred_grad_sweep()
            # EP+TP: TP-average replicated grads first, else norms / the shared expert drift across the TP axis.
            if self.parallelism_config.is_tp_mode:
                self._sync_tp_replicated_grads(self._non_expert_params(params))

        self.accelerator.clip_grad_norm_ = self._global_norm_clip("Expert-parallel", sync, defer_to_optimizer=True)

    def _install_tp_clip(self) -> None:
        """TP mixes DTensor params with plain replicated ones, which accelerate's ``torch._foreach_norm`` refuses
        together. Replicated grads are TP-averaged first, else the weights and the norm diverge across the TP group."""
        self.accelerator.clip_grad_norm_ = self._global_norm_clip(
            "Tensor-parallel", self._sync_tp_replicated_grads, defer_to_optimizer=False
        )

    def _install_qlora_clip(self) -> None:
        """Run the QLoRA DP average, a post-backward sweep, ahead of the norm, so every rank clips by the
        same coefficient instead of its own local one."""
        base_clip = self.accelerator.clip_grad_norm_

        def qlora_clip_grad_norm_(parameters, max_norm, norm_type=2):
            self._sync_qlora_grads()
            return base_clip(parameters, max_norm, norm_type)

        self.accelerator.clip_grad_norm_ = qlora_clip_grad_norm_

    def _install_single_gpu_clip(self) -> None:
        """Defer single-GPU L2 gradient scaling into ``AdamWBF16.step`` to eliminate the separate ``_foreach_mul_``
        pass over every gradient while matching clip-then-step bit for bit, and cache trainable parameter lists
        to avoid walking thousands of frozen PEFT/vision submodules every step."""
        accelerator = getattr(self, "accelerator", None)
        if accelerator is None:
            return
        base_clip = accelerator.clip_grad_norm_
        self._single_gpu_trainable_cache: tuple[nn.Module, list[nn.Parameter], tuple[nn.Parameter, ...]] | None = None
        self._single_gpu_defer_opt_cache: tuple[object, int, tuple[int, ...]] | None = None

        def _resolve_params(parameters) -> list[nn.Parameter]:
            model = getattr(self, "model", None)
            if (
                model is not None
                and isinstance(parameters, types.GeneratorType)
                and parameters.gi_frame is not None
                and parameters.gi_frame.f_code is nn.Module.parameters.__code__
                and parameters.gi_frame.f_locals.get("self") is model
                and parameters.gi_frame.f_locals.get("recurse", True)
            ):
                cached = self._single_gpu_trainable_cache
                if (
                    cached is not None
                    and cached[0] is model
                    and all(p.requires_grad for p in cached[1])
                    and not any(p.requires_grad for p in cached[2])
                ):
                    parameters.close()
                    return cached[1]
                all_params = list(parameters)
                params = [p for p in all_params if p.requires_grad]
                frozen = tuple(p for p in all_params if not p.requires_grad)
                self._single_gpu_trainable_cache = (model, params, frozen)
                self._single_gpu_defer_opt_cache = None
                self._install_fast_trainable_zero_grad()
                self._install_fast_module_train()
                return params
            return trainable_clip_params(parameters)

        def single_gpu_clip_grad_norm_(parameters, max_norm, norm_type=2):
            if norm_type != 2 or getattr(accelerator, "scaler", None) is not None:
                return base_clip(parameters, max_norm, norm_type)
            params = _resolve_params(parameters)
            if not params:
                return torch.tensor(0.0, device=current_device())
            deferred = self._grad_scale_deferring_optimizer(params) if is_clipping_enabled(max_norm) else None
            if deferred is None:
                return base_clip(params, max_norm, norm_type)
            shards = local_grad_shards(params)
            if not shards:
                return torch.tensor(0.0, device=current_device())
            total_norm = local_grad_norm_sq(shards, device=shards[0].device).sqrt()
            deferred.defer_grad_scale(clip_coefficient(float(max_norm), total_norm))
            return total_norm

        accelerator.clip_grad_norm_ = single_gpu_clip_grad_norm_
        self._install_fast_trainable_zero_grad()
        self._install_fast_module_train()

    def _install_fast_trainable_zero_grad(self) -> None:
        """Avoid walking thousands of frozen submodules in ``model.zero_grad()`` during single-GPU LoRA training."""
        model = getattr(self, "model", None)
        if not isinstance(model, nn.Module) or type(model).zero_grad is not nn.Module.zero_grad:
            return
        if "zero_grad" in model.__dict__ or getattr(model, "_halo_fast_zero_grad_installed", False):
            return
        orig_zero_grad = model.zero_grad
        get_rg = attrgetter("requires_grad")
        state: dict[str, object] = {"trainable": None, "all_params": (), "grad_flags": ()}

        def fast_zero_grad(set_to_none: bool = True) -> None:
            trainable: tuple[nn.Parameter, ...] | None = state["trainable"]  # type: ignore[assignment]
            if trainable is None:
                all_params = tuple(model.parameters())
                tr = tuple(p for p in all_params if p.requires_grad)
                if tr:
                    state["trainable"] = tr
                    state["all_params"] = all_params
                    state["grad_flags"] = tuple(map(get_rg, all_params))
                else:
                    state["trainable"] = ()
                    state["all_params"] = ()
                    state["grad_flags"] = ()
                orig_zero_grad(set_to_none=set_to_none)
                return
            if not trainable or tuple(map(get_rg, state["all_params"])) != state["grad_flags"]:  # type: ignore[arg-type]
                state["trainable"] = None
                state["all_params"] = ()
                state["grad_flags"] = ()
                orig_zero_grad(set_to_none=set_to_none)
                return
            for p in trainable:
                g = p.grad
                if g is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        if g.grad_fn is not None:
                            g.detach_()
                        else:
                            g.requires_grad_(False)
                        g.zero_()

        model.zero_grad = fast_zero_grad  # type: ignore[method-assign]
        model._halo_fast_zero_grad_installed = True

    def _install_fast_module_train(self) -> None:
        """Install live non-recursive ``train()`` on root (accelerating HuggingFace ``PreTrainedModel`` and PEFT
        model trees in one flat walk while delegating fail-closed on ``use_kernels`` or custom overrides), falling
        back to patching large inner layer containers if root itself carries a custom ``train()`` override."""
        model = getattr(self, "model", None)
        if not isinstance(model, nn.Module):
            return
        if _attach_fast_module_train(model):
            return
        seen: set[int] = set()
        stack: list[nn.Module] = [model]
        while stack:
            m = stack.pop()
            mid = id(m)
            if mid in seen:
                continue
            seen.add(mid)
            mods = m.__dict__.get("_modules")
            if type(mods) not in (dict, OrderedDict):
                continue
            if m is not model and isinstance(m, nn.ModuleList | nn.ModuleDict | nn.Sequential) and len(mods) >= 8:
                _attach_fast_module_train(m)
                continue
            for child in mods.values():
                if child is not None:
                    stack.append(child)

    def _global_norm_clip(self, path: str, sync: Callable[[list], None], *, defer_to_optimizer: bool):
        """A ``clip_grad_norm_`` that runs ``sync``, then clips to the global L2 norm; with ``defer_to_optimizer`` the
        coefficient goes to :meth:`_grad_scale_deferring_optimizer` instead of a pass over the grads."""

        def clip_grad_norm_(parameters, max_norm, norm_type=2) -> torch.Tensor:
            require_l2(norm_type, path)
            params = trainable_clip_params(parameters)
            # Structural, never grad-presence: the sync and the norm issue collectives.
            if not params:
                return torch.tensor(0.0, device=current_device())
            sync(params)
            global_norm = self._compute_global_grad_norm(params)
            # Device-resident: reading the norm back stalls the launch queue.
            if not is_clipping_enabled(max_norm):
                return global_norm
            deferred = self._grad_scale_deferring_optimizer(params) if defer_to_optimizer else None
            if deferred is not None:
                deferred.defer_grad_scale(clip_coefficient(float(max_norm), global_norm))
            else:
                scale_shards_to_max_norm_(local_grad_shards(params), float(max_norm), global_norm)
            return global_norm

        return clip_grad_norm_

    def _grad_scale_deferring_optimizer(self, params: list):
        """Only an optimizer exposing ``defer_grad_scale`` (AdamWBF16) whose parameters with gradients are exactly the
        clipped ones qualifies; any other set would leave a clipped parameter unclipped or scale one the clip did not
        select."""
        optimizer = getattr(self, "optimizer", None)
        optimizer = getattr(optimizer, "optimizer", optimizer)  # accelerate's AcceleratedOptimizer wrapper
        if optimizer is None or not hasattr(optimizer, "defer_grad_scale"):
            return None
        group_lens = tuple(len(group["params"]) for group in optimizer.param_groups)
        cache_key = (optimizer, id(params), group_lens)
        if getattr(self, "_single_gpu_defer_opt_cache", None) == cache_key and all(p.grad is not None for p in params):
            return optimizer
        clipped = {id(p) for p in params if p.grad is not None}
        stepped = {id(p) for group in optimizer.param_groups for p in group["params"] if p.grad is not None}
        if clipped != stepped:
            return None
        if len(clipped) == len(params) == sum(group_lens):
            self._single_gpu_defer_opt_cache = cache_key
        return optimizer

    def _compute_global_grad_norm(self, params: list[nn.Parameter]) -> torch.Tensor:
        """COLLECTIVE. Each bucket reduces over the group that tiles its shards once. Every reduce is gated on config,
        never on which grads exist; under PP each is stage-scoped and the chain sum adds the disjoint stages."""
        device = current_device()
        norm_sq = {
            name: local_grad_norm_sq(shards, device=device)
            for name, shards in self._bucket_grad_shards(params).items()
        }
        total_norm_sq = norm_sq["other"]
        if self._device_mesh is not None:
            total_norm_sq = total_norm_sq + self._reduce_shard_norm_buckets(
                norm_sq["tp1d"], norm_sq["tp2d"], norm_sq["dp"]
            )
        elif self._fsdp_wrapped:
            # Off the first non-expert DTensor *parameter*, which exists in identical order on every rank
            # (unlike the first non-None grad); without one, the stage group, never a cross-stage reduce.
            expert_ids = self._get_sharded_expert_param_ids()
            sharded = next(
                (
                    p
                    for p in self._top_level_model().parameters()
                    if id(p) not in expert_ids and isinstance(p, DTensor)
                ),
                None,
            )
            group = self._pp_stage_group if sharded is None else self._fsdp_shard_group(sharded.device_mesh)
            dist.all_reduce(norm_sq["fsdp_full"], op=dist.ReduceOp.SUM, group=group)
            total_norm_sq = total_norm_sq + norm_sq["fsdp_full"]

        # The EP config holds the expert groups; a dense TP run has none and no expert bucket.
        ep_cfg = self._ep_config
        if ep_cfg is not None:
            expert_norm_sq = norm_sq["expert"]
            if ep_cfg.expert_tp_size > 1 and ep_cfg.expert_tp_group is not None:
                dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.expert_tp_group)
            if ep_cfg.dispatch_ep_group is not None:
                dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.dispatch_ep_group)
            total_norm_sq = total_norm_sq + expert_norm_sq

        if self._pp_chain_group is not None:
            dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=self._pp_chain_group)
        return total_norm_sq.sqrt()

    def _bucket_grad_shards(self, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
        """Every bucket is declared so an empty one still joins its reduce: ``expert`` (EP/ETP-distributed shards),
        ``fsdp_full`` (EP-only / EP+CP FSDP2, no device mesh), the TP buckets, ``other`` (replicated)."""
        expert_ids = self._get_sharded_expert_param_ids()
        # Plain tensors the TP plan sharded by hand (GptOss sinks): disjoint slices, not replicas.
        tp_sharded_plain_ids = self._tp_sharded_plain_param_ids()
        shards: dict[str, list[torch.Tensor]] = {
            name: [] for name in ("expert", "fsdp_full", "tp1d", "tp2d", "dp", "other")
        }
        for param in params:
            grad = param.grad
            if grad is None:
                continue
            is_dtensor = isinstance(grad, DTensor)
            tp_disjoint = id(param) in tp_sharded_plain_ids
            if id(param) in expert_ids:
                bucket = "expert"
            elif is_dtensor and self._device_mesh is None:
                bucket = "fsdp_full"
            elif is_dtensor or tp_disjoint:
                bucket = self._sharded_grad_bucket(grad, tp_disjoint)
            else:
                bucket = "other"
            shards[bucket].append(grad._local_tensor if is_dtensor else grad)
        return shards

    @staticmethod
    def _sharded_grad_bucket(grad: torch.Tensor, tp_disjoint: bool) -> str:
        """``"tp1d"`` (1D ``tp`` mesh, or a plain TP-disjoint slice under pure TP), ``"tp2d"`` (2D ``(dp, tp)`` mesh,
        or a hand-sliced sink FSDP-sharded over ``dp``), ``"dp"`` (a 1D ``dp`` shard replicated across TP);
        ``tp_disjoint`` separates the last two."""
        dims = mesh_dim_names(getattr(grad, "device_mesh", None))
        if MeshDim.TP in dims:
            return "tp2d" if len(dims) > 1 else "tp1d"
        if tp_disjoint:
            return "tp2d" if dims else "tp1d"
        return "dp"

    def _reduce_shard_norm_buckets(
        self, tp1d_sq: torch.Tensor, tp2d_sq: torch.Tensor, dp_sq: torch.Tensor
    ) -> torch.Tensor:
        """COLLECTIVE. Each bucket summed over the ranks that tile it, and their total: ``tp1d`` over TP, ``dp`` over
        DP, ``tp2d`` over the ``(dp, tp)`` plane, which is the pipeline stage since other stages hold other layers."""
        if (group := tp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp1d_sq, op=dist.ReduceOp.SUM, group=group)
        if (group := dp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp2d_sq, op=dist.ReduceOp.SUM, group=self._pp_stage_group)
            dist.all_reduce(dp_sq, op=dist.ReduceOp.SUM, group=group)
        return tp1d_sq + tp2d_sq + dp_sq

    @staticmethod
    def _fsdp_shard_group(mesh) -> dist.ProcessGroup:
        """The DP group of a 1D full-shard mesh, the ``dp_shard`` sub-group of a 2D HSDP mesh. Any other shape raises
        rather than fall back to the world group, which under PP spans every stage."""
        if mesh.ndim == 1:
            return mesh.get_group()
        dim_names = mesh_dim_names(mesh)
        if MeshDim.DP_SHARD in dim_names:
            return mesh[MeshDim.DP_SHARD].get_group()
        raise RuntimeError(
            f"Cannot pick an FSDP shard group from a {mesh.ndim}D mesh with dims {dim_names}: "
            f"expected a 1D full-shard mesh or a 2D HSDP mesh carrying {MeshDim.DP_SHARD!r}."
        )

    def _has_mixed_mesh_grads(self, model) -> bool:
        """Always ``False``: HF would send mixed DTensor/plain gradients to its own per-mesh norm, bypassing the
        EP/TP/QLoRA clips that carry the global norm and the grad sweeps."""
        return False

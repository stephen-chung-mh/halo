# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @stephen-chung-mh
- Branch of the public fork that holds the final code: work

## What changed and why

We built a capability-projected single-GPU LoRA SFT engine across shared Halo infrastructure (`halo/kernels/lowp/`, `halo/kernels/lora_epilogues.py`, `halo/kernels/fused_linear_ce.py`, `halo/models/{activation_offload,host_embedding,lora_cache,remat_planner,static_graph,vmm_compaction}.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/sft.py`) and the Muse Glimmer family module (`halo/models/families/muse_glimmer.py`, `halo/kernels/muse_glimmer.py`). First, we eliminate frozen-weight bandwidth and activation-capacity walls via capability-gated low-precision frozen projections (`MXFP8` forward + `NVFP4` backward with delayed scaling and zero-allocation `aten._scaled_mm_v2.out` on SM100, rowwise `FP8` on SM90, selective early-layer `NVFP4` forward with data-free SmoothQuant and Frobenius scaling on SM100, and FP8 chunked softcapped cross-entropy), plus scale-isolated augmented-weight LoRA-B fusion keyed on monotonic optimizer epochs (`lora_optim_epoch()`). Second, we fuse attention/MLP norm-residual-dropout-SwiGLU boundaries (stateless `fmix32` dropout, guarded post-FF residual midpoint inversion, and EO-paired Block-32 symmetric 4-bit saved MLP pre-activation compression with HBM-first residency policy). Third, we add static CUDA-graph decoder capture keyed by immutable `PrecisionGraphKey`, host-resident frozen embeddings, VMM compaction, single-pass multi-tensor clipping, and single-launch BF16 AdamW.

**Numerical Differences Disclosure (Rule 3(c)):** Relative to unmodified BF16 `base_commit 2e91de0e3aab1387d608845ecc3ec119c7924775`, the default capability-gated execution path introduces (1) *low-precision frozen-projection and saved-activation quantization* (`MXFP8` / rowwise `FP8` frozen GEMMs and chunked FP8 `lm_head`, quantized scaled LoRA-B borders in augmented contractions, SM100 `NVFP4` frozen backward adjoints and selective early-layer forward MLP projections with SmoothQuant + Frobenius scaling, and backward-only Block-32 INT4 saved tiled SwiGLU pre-activations — disabled via `HALO_MUSE_GLIMMER_FROZEN_FP8=off HALO_NVFP4_FROZEN_BWD=off HALO_NVFP4_FROZEN_FWD=off HALO_FUSED_CE_LOWP=off HALO_MUSE_GLIMMER_INT4_GU=0`), and (2) *independent BF16-path algorithmic/reduction differences* (stateless `fmix32` dropout RNG with sibling mask sharing, guarded post-FF residual midpoint inversion, Block-128 INT8 overflow tile storage, balanced intra-step microbatching, fused Triton reduction order, and deferred L2 clip scaling inside BF16 AdamW). All LoRA weights, master weights, optimizer states, RMSNorm reductions, attention, and CE log-sum-exp remain in BF16/FP32. Every scored point passes all `compare.py` correctness gates.

## Result

- **Headline (NVIDIA B200, 1×, commit `f50432de` vs `2e91de0e`):** `3,758.4` → `18,173.8` tokens/s/GPU (**`4.8355×`**, `+383.55%` geometric-mean speedup across all measured row points; `meta-models/Muse-Glimmer-30B`, `seed=42`, `repeats=3`, `verdict.pass=True`).
  - `seq 1k, batch 1`: `1,893.0` → `14,135.9` tok/s/GPU (**`7.467×`**)
  - `seq 1k, batch 32`: `4,116.3` → `21,131.5` tok/s/GPU (**`5.134×`**)
  - `seq 2k, batch 1`: `3,271.6` → `17,008.3` tok/s/GPU (**`5.199×`**)
  - `seq 2k, batch 16`: `4,081.1` → `20,375.3` tok/s/GPU (**`4.993×`**)
  - `seq 4k, batch 1`: `4,002.9` → `17,960.6` tok/s/GPU (**`4.487×`**)
  - `seq 4k, batch 8`: `4,048.7` → `19,818.1` tok/s/GPU (**`4.895×`**)
  - `seq 8k, batch 1`: `4,131.0` → `18,368.7` tok/s/GPU (**`4.446×`**)
  - `seq 8k, batch 4`: `4,232.6` → `19,209.5` tok/s/GPU (**`4.539×`**)
  - `seq 16k, batch 1`: `4,187.9` → `18,190.4` tok/s/GPU (**`4.344×`**)
  - `seq 16k, batch 2`: `4,214.1` → `18,323.3` tok/s/GPU (**`4.348×`**)
  - `seq 32k, batch 1`: `4,062.5` → `16,484.0` tok/s/GPU (**`4.058×`**)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Requires `1` GPU (`NVIDIA B200`) and runs in approximately `3` minutes (matching `run.gpus`, `run.hardware`, and `run.minutes` in `competition/submission.yaml`). Uses only public model weights, canonical row data, and zero extra packages or tokens.

## What it builds on

- Nothing outside the base Halo repository (`whitecircle/halo`, `base_commit 2e91de0e3aab1387d608845ecc3ec119c7924775`) and libraries pre-installed in the public Halo container image (`PyTorch`, `Triton`, `FlashAttention`), matching `builds_on: []` in `competition/submission.yaml`.

## Limits

- `MXFP8` and `NVFP4` paths require NVIDIA Blackwell (SM100); Hopper (SM90) automatically falls back via `ResolvedPrecisionPlan` to rowwise `FP8` + `B32-INT4` + fused norms/CE, and pre-SM90, multi-GPU, non-aligned, or unqualified models fall back cleanly to standard BF16.
- Static CUDA-graph capture targets single-GPU (`world_size == 1`) training without host offload; multi-GPU FSDP2 rows and vision-tower training were not benchmarked.

## Acknowledgment

- Rules read and accepted by: @stephen-chung-mh, 2026-12-03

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

We built a capability-projected single-GPU LoRA SFT engine across shared Halo modules and the Muse Glimmer family. Shared code covers `halo/kernels/lowp/`, `halo/kernels/{lora_epilogues,fused_linear_ce,masked_lora,uncentered_rmsnorm,multi_tensor_norm}.py`, `halo/models/{lowp_weight_packs,frozen_weight_shadow,activation_offload,host_embedding,lora_cache,remat_planner,static_graph,direct_flash,vmm_compaction}.py`, `halo/optimizers/adamw_bf16.py`, and `halo/trainers/sft.py`. Family-specific glue stays in `halo/models/families/muse_glimmer.py` and `halo/kernels/muse_glimmer.py`.

`ResolvedPrecisionPlan` projects one canonical contract onto each GPU. On Blackwell, frozen backward contractions run in zero-allocation `aten._scaled_mm_v2.out` delayed-scale `NVFP4`, and early-layer MLP forwards run in bimodal `bi8` Frobenius-restored `NVFP4`. Remaining Blackwell forwards use shape-dependent `MXFP8` or `DeepGEMM` with scale-isolated augmented LoRA-B borders keyed on `lora_optim_epoch()`. On Hopper, frozen GEMMs use `use_fast_accum` rowwise `FP8` with a short-step `o_proj` BF16 guard. Both architectures use chunked FP8 softcapped cross-entropy.

Fused Triton norm, residual, stateless `fmix32` dropout, and SwiGLU kernels pair with guarded post-FF residual midpoint inversion and even/odd-paired block-quantized INT4 saved MLP pre-activations. Together they remove activation capacity walls and PCIe offload on B200 while unlocking `32768x1` on H200. Thread-local static CUDA-graph decoder capture, single-slab gradient and arena buffers, deferred-clip single-launch BF16 AdamW, host-staged embeddings, and lazy vision-tower offload remove launch and allocator overhead. The shared stack generalizes to `Qwen3-4B` with zero family-code edits.

Numerical Differences Disclosure (Rule 3(c)): Relative to unmodified BF16 `base_commit 2e91de0e3aab1387d608845ecc3ec119c7924775`, the default zero-env path introduces two groups of numerical changes. First, low-precision frozen projections use `MXFP8`, `DeepGEMM`, or rowwise `FP8` (with Hopper `use_fast_accum` and a short-step `o_proj` BF16 guard), quantized scaled LoRA-B augmented borders, and chunked FP8 `lm_head`. Blackwell adds `NVFP4` frozen backward adjoints and selective early-layer `bi8` plus SmoothQuant and Frobenius-scaled forward MLP projections, while saved tiled SwiGLU pre-activations use backward-only block-quantized INT4. Every low-precision path can be disabled via `HALO_MUSE_GLIMMER_FROZEN_FP8=off HALO_NVFP4_FROZEN_BWD=off HALO_NVFP4_FROZEN_FWD=off HALO_FUSED_CE_LOWP=off HALO_MUSE_GLIMMER_INT4_GU=0`.

Second, the BF16 path changes reduction and RNG details. It uses stateless `fmix32` dropout with sibling mask sharing, guarded post-FF residual midpoint inversion, and block-quantized INT8 overflow tile storage. It also uses balanced intra-step microbatching, fused Triton reduction order, and deferred L2 clip scaling inside BF16 AdamW. Trainable LoRA weights, optimizer states, RMSNorm reductions, attention, and CE log-sum-exp stay in BF16 or FP32. Every scored point passes all `compare.py` correctness gates.

## Result

- **Headline (NVIDIA B200, `1`x, commit `086de9bf` vs `2e91de0e`):** `3,782.1` -> `18,556.8` tokens/s/GPU (**`4.9065x`**, `+390.65%` geometric-mean speedup across all measured row points; `meta-models/Muse-Glimmer-30B`, `seed=42`, `repeats=3`, `verdict.pass=True`).
  - `seq 1k, batch 1`: `1,890.3` -> `14,953.7` tok/s/GPU (**`7.911x`**)
  - `seq 1k, batch 32`: `4,097.1` -> `21,504.9` tok/s/GPU (**`5.249x`**)
  - `seq 2k, batch 1`: `3,597.1` -> `17,924.2` tok/s/GPU (**`4.983x`**)
  - `seq 2k, batch 16`: `4,096.0` -> `20,679.1` tok/s/GPU (**`5.049x`**)
  - `seq 4k, batch 1`: `3,979.6` -> `18,231.1` tok/s/GPU (**`4.581x`**)
  - `seq 4k, batch 8`: `4,093.4` -> `20,066.4` tok/s/GPU (**`4.902x`**)
  - `seq 8k, batch 1`: `4,130.4` -> `18,862.6` tok/s/GPU (**`4.567x`**)
  - `seq 8k, batch 4`: `4,215.1` -> `19,421.1` tok/s/GPU (**`4.608x`**)
  - `seq 16k, batch 1`: `4,156.7` -> `18,403.1` tok/s/GPU (**`4.427x`**)
  - `seq 16k, batch 2`: `4,173.8` -> `18,440.7` tok/s/GPU (**`4.418x`**)
  - `seq 32k, batch 1`: `4,033.7` -> `16,575.3` tok/s/GPU (**`4.109x`**)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Requires `1` GPU (`NVIDIA B200`) and runs in about `3` minutes, matching `run.gpus`, `run.hardware`, and `run.minutes` in `competition/submission.yaml`. Uses only public model weights, canonical row data, and zero extra packages, environment variables, or tokens.

## What it builds on

- Nothing outside the base Halo repository (`whitecircle/halo`, `base_commit 2e91de0e3aab1387d608845ecc3ec119c7924775`) and pre-installed image libraries (`PyTorch`, `Triton`, `FlashAttention`), matching `builds_on: []` in `competition/submission.yaml`; verification used single-GPU Modal containers (`modal`) and an interactive public writeup and roofline explorer (`lovable`).

## Limits

- `MXFP8` and `NVFP4` paths require NVIDIA Blackwell; Hopper automatically falls back via `ResolvedPrecisionPlan` to rowwise `FP8`, block-quantized INT4 saved activations, and fused norms and cross-entropy, while older GPUs, multi-GPU runs, non-aligned shapes, and unqualified models fall back cleanly to standard BF16.
- Static CUDA-graph capture targets single-GPU training without host offload; multi-GPU FSDP and vision-tower training were not benchmarked.

## Acknowledgment

- Rules read and accepted by: @stephen-chung-mh, 2026-12-03

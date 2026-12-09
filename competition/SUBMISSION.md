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

We built a capability-projected single-GPU LoRA SFT engine across shared Halo modules (`halo/kernels/lowp/`, `halo/kernels/{compile_guard,lora_epilogues,fused_linear_ce,masked_lora,uncentered_rmsnorm,multi_tensor_norm}.py`, `halo/models/{lowp_weight_packs,frozen_weight_shadow,activation_offload,host_embedding,lora_cache,remat_planner,static_graph,direct_flash,vmm_compaction}.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/sft.py`) plus Muse Glimmer glue (`halo/{models/families,kernels}/muse_glimmer.py`).

`ResolvedPrecisionPlan` projects one contract onto each GPU. On Blackwell, frozen backward contractions run in zero-alloc `aten._scaled_mm_v2.out` delayed-scale `NVFP4`, early-layer MLP forwards use bimodal `bi8` Frobenius-restored `NVFP4`, and remaining forwards use `MXFP8` or `DeepGEMM` with active-tile-pruned augmented LoRA-B borders keyed on `lora_optim_epoch()`. On Hopper, frozen GEMMs use `use_fast_accum` rowwise `FP8` with a short-step `o_proj` BF16 guard. Both use chunked FP8 softcapped CE and live `cuFuncGetAttribute` L1 spill screening (`compile_guard.py`) inside BF16 AdamW.

Fused Triton norm, residual, `fmix32` dropout, Hopper/Blackwell SwiGLU, L1-tiled NVFP4 RMSNorm backward, and register-resident QK-RoPE NVFP4 backward kernels pair with guarded post-FF residual inversion and even/odd-paired `B32-INT4` saved MLP pre-activations. Read-only `safetensors` disk-backed shadows skip Step-1 host DtoH copies using zero GPU or CPU RAM alongside static CUDA-graph decoder capture, single-slab arenas, host-staged embeddings, and pruned active-architecture warmups. The shared stack generalizes to `Qwen3-4B` with zero family-code edits.

Numerical Differences Disclosure, Rule 3(c): Relative to BF16 `base_commit 2e91de0e3aab1387d608845ecc3ec119c7924775`, the default zero-env path introduces two groups of numerical changes. First, low-precision frozen paths use `MXFP8`/`DeepGEMM`/rowwise `FP8` (Hopper `use_fast_accum`, short-step `o_proj` BF16 guard) plus quantized scaled LoRA-B borders and chunked FP8 `lm_head` with exact FP32 `2-spike` excision and short BF16 tail chunks. Blackwell also uses `NVFP4` backward adjoints via `cvt.rn.satfinite` casts, early-layer `bi8` SmoothQuant/Frobenius MLP forwards, and backward-only `B32-INT4` saved SwiGLU pre-activations.

Second, the BF16 path uses SM90+ `USE_FAST_PTX` (`tanh.approx.f32`, `exp2` backward probs, also active in `Qwen3-4B`), `preferred_blas_library("cublaslt")`, SWA FA4 backward GQA packing with non-deterministic `dK/dV` order, and `fmix32` sibling-shared dropout. It also adds guarded post-FF inversion, `B128-INT8` overflow tiles, balanced microbatching, fused Triton norm `(x * rstd) * w` and `MultiTensor` L2 clip order, and deferred clip scaling in BF16 AdamW. Disable flags: `HALO_MUSE_GLIMMER_FROZEN_FP8=off HALO_NVFP4_FROZEN_BWD=off HALO_NVFP4_FROZEN_FWD=off HALO_FUSED_CE_LOWP=off HALO_MUSE_GLIMMER_INT4_GU=0 HALO_MUSE_GLIMMER_GU_W_AUG=0 HALO_MUSE_GLIMMER_O_W_AUG=0 HALO_MUSE_GLIMMER_INT8_PARTIAL_TILES=0 HALO_FUSED_SFT_HEAD=0 HALO_MUSE_GLIMMER_CUBLASLT=0 HALO_FA4_BWD_PACK_GQA_SWA=0`. Trainable LoRA weights, optimizer states, RMSNorm reductions, attention, and CE LSE stay BF16/FP32; every point passes all `compare.py` gates.

## Result

- Headline on `1`x NVIDIA B200, commit `c6b5cd65` vs `2e91de0e`: `3,749.4` -> `18,533.3` tokens/s/GPU, `4.9429x` or `+394.29%` geometric-mean speedup across all measured row points; `meta-models/Muse-Glimmer-30B`, `seed=42`, `repeats=3`, `verdict.pass=True`.
  - `seq 1k, batch 1`: `1,793.7` -> `15,072.9` tok/s/GPU, `8.403x`
  - `seq 1k, batch 32`: `4,135.1` -> `21,426.0` tok/s/GPU, `5.182x`
  - `seq 2k, batch 1`: `3,536.8` -> `17,816.7` tok/s/GPU, `5.037x`
  - `seq 2k, batch 16`: `4,086.4` -> `20,574.1` tok/s/GPU, `5.035x`
  - `seq 4k, batch 1`: `3,956.8` -> `18,275.8` tok/s/GPU, `4.619x`
  - `seq 4k, batch 8`: `4,067.1` -> `20,057.6` tok/s/GPU, `4.932x`
  - `seq 8k, batch 1`: `4,104.7` -> `18,769.1` tok/s/GPU, `4.573x`
  - `seq 8k, batch 4`: `4,201.2` -> `19,360.2` tok/s/GPU, `4.608x`
  - `seq 16k, batch 1`: `4,138.1` -> `18,425.7` tok/s/GPU, `4.453x`
  - `seq 16k, batch 2`: `4,164.7` -> `18,416.9` tok/s/GPU, `4.422x`
  - `seq 32k, batch 1`: `4,015.9` -> `16,559.6` tok/s/GPU, `4.124x`

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Requires `1` GPU of type `NVIDIA B200` and completes within `10` minutes including cold download or cache staging, matching `run.gpus`, `run.hardware`, and `run.minutes` in `competition/submission.yaml`. Uses only public model weights, canonical row data, and zero extra packages, environment variables, or tokens.

## What it builds on

- Nothing outside the base Halo repository `whitecircle/halo` at `base_commit 2e91de0e3aab1387d608845ecc3ec119c7924775` and pre-installed image libraries `PyTorch`, `Triton`, `FlashAttention`, and `DeepGEMM`, matching `builds_on: []` in `competition/submission.yaml`.

## Platforms used

- `modal`: Single-GPU B200 and H200 profiling, cold-L2 microbenchmarks, and clean-tree interleaved `compare.py run` certification backed by a shared Modal Volume.
- `lovable`: Interactive public roofline, speedup, first-step latency, and kernel-census explorer populated directly from verified JSON receipts.

## Limits

- `MXFP8` and `NVFP4` paths require NVIDIA Blackwell; Hopper falls back automatically via `ResolvedPrecisionPlan` to rowwise `FP8`, block-quantized INT4 saved activations, and fused norms and cross-entropy, while older GPUs, multi-GPU runs, non-aligned shapes, and unqualified models fall back cleanly to standard BF16.
- Static CUDA-graph capture targets single-GPU training without host offload; multi-GPU FSDP and vision-tower training were not benchmarked.

## Acknowledgment

- Rules read and accepted by: @stephen-chung-mh, 2026-12-03

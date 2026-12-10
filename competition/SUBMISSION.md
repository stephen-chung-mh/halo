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

We add a modular cross-family Halo optimization stack driven by single-point capability-projected precision planning. Zero-env-var auto defaults apply only to qualified single-GPU MuseGlimmer runs, leaving non-Muse models, multi-GPU FSDP2, and small-token paths in exact BF16. Core components combine block-isolated MXFP8 forward and native Blackwell NVFP4 backward or prefix-forward contractions, checkpoint-backed zero-copy CPU BF16 weight shadowing, compile-time L1 spill-guarded producer-to-low-precision kernels, and 2-spike FP8 softcapped cross-entropy. Shared-pool static decoder CUDA graphs with per-occurrence NVFP4 phase tables, Block-32 INT4 tile compression, and allocator-cavity-free activation planning cover all 12 reference shapes.

## Result

On 1x NVIDIA B200, geometric-mean throughput across 11 reference-row points rises from 3737.4 to 18505.4 tokens/s/GPU, a 4.9514x speedup (+395.14%) over 3 interleaved repeats with seed 42. Every point passes `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`.

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup |
| --- | ---: | ---: | ---: |
| seq 1k, batch 1 | 1820.9 | 15078.4 | 8.281x |
| seq 1k, largest batch that fits (32) | 4031.3 | 21339.1 | 5.293x |
| seq 2k, batch 1 | 3591.7 | 17998.4 | 5.011x |
| seq 2k, largest batch that fits (16) | 4059.6 | 20530.1 | 5.057x |
| seq 4k, batch 1 | 3965.2 | 18278.2 | 4.610x |
| seq 4k, largest batch that fits (8) | 4013.3 | 19994.2 | 4.982x |
| seq 8k, batch 1 | 4096.6 | 18701.6 | 4.565x |
| seq 8k, largest batch that fits (4) | 4179.6 | 19293.0 | 4.616x |
| seq 16k, batch 1 | 4114.4 | 18328.3 | 4.455x |
| seq 16k, largest batch that fits (2) | 4140.9 | 18344.1 | 4.430x |
| seq 32k, batch 1 | 3999.5 | 16534.5 | 4.134x |
| seq 32k, largest batch that fits (1) | 3999.5 | 16534.5 | 4.134x |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Runs on 1x NVIDIA B200 in about 10 min from empty cache including model download and data build, matching `competition/submission.yaml`.

## Platforms used

Modal provided over 120 single-GPU serverless NVIDIA B200 and H200 hours backed by a persistent weight and dataset Volume. We used Modal inside pinned Halo ECR images for kernel profiling, 75-check dual-hardware Rule 3(b) freeze gates, CPU convention suites, and multiple full 11-point B200 and 9+1-point H200 interleaved compare.py runs. Lovable hosts the interactive technical writeup, 12-shape roofline explorer, and AST-synced 112-state ResolvedPrecisionPlan and Rule 3(c) inspector.

## Numerical differences from base

All numerical differences vs base `2e91de0e3aab` are listed below; ablations are in the writeup. LoRA weights, masters, optimizer states, RMSNorm reductions, attention, and CE log-sum-exp stay BF16 or FP32.

- **Low-precision frozen contractions and activation compression:** Active via SM100/SM90 `auto` on qualified single-GPU `MuseGlimmer` runs, while non-Muse, multi-GPU, and unaligned paths stay BF16. Includes E4M3 FP8 (`MXFP8 BlockWise1x32` with `1k` `o`/`down` DeepGEMM on SM100; rowwise `torch._scaled_mm` with `use_fast_accum`, on-the-fly backward weight reconstruction, and short-step `o_proj`-BF16 on SM90), SM100 `1x16` NVFP4 (`cvt.rn.satfinite`) backward adjoints and early-prefix forward MLP with `bi8` E4M3FN packing, Norm-Weight SmoothQuant, Frobenius rescaling, and delayed-scale rings, scale-isolated `MXFP8`/`NVFP4` LoRA-B borders, 2-spike FP8 `lm_head` CE keeping exact FP32 `c_target`/`c_argmax` spikes and `< 128`-row BF16 tails, and Block-32 INT4 or adaptive SM100-tiled `gate_up` saves. Toggles: `HALO_MUSE_GLIMMER_FROZEN_FP8=off`, `HALO_NVFP4_FROZEN_BWD=off`, `HALO_FUSED_CE_LOWP=off`, `HALO_1K_DEEPGEMM_SUB=0`, `HALO_NVFP4_FROZEN_FWD=off`, `HALO_MUSE_GLIMMER_MXFP8_W_AUG=0`, `HALO_NVFP4_W_AUG=0`, `HALO_NVFP4_W_BWD_AUG=0`, `HALO_MUSE_GLIMMER_INT4_GU=0`, `HALO_MUSE_GLIMMER_MLP_TILE_TOKENS=8192`, `HALO_SM90_FP8_FAST_ACCUM=0`, `HALO_SM90_OPROJ_BF16_MAX_TOKENS=0`, `HALO_MUSE_GLIMMER_FROZEN_FP8_RECONSTRUCT_BWD=off`, `HALO_NVFP4_WEIGHT_PACK=prod5`, `HALO_NVFP4_FWD_MIN_TOKENS=1536`.
- **BF16-path algorithmic and reduction differences:** Active even with low-precision off. Includes `cublaslt` preferred BLAS on SM90+, fused BF16 Triton FP32 reductions including `uncentered_rmsnorm` `(x*rstd)*w` cast order, `USE_FAST_PTX` (`tl.math.exp2` plus `tanh.approx.f32`) in the SM90+ CE sweep with exact `libdevice.tanh` on target/argmax, single-rounding BF16 LoRA-B borders, balanced auto-microbatching, stateless `fmix32` 4-seed shared LoRA dropout, vectorized `splitmix64` stochastic rounding with `MultiTensor` Triton L2 clip norm and deferred clip scaling in `AdamWBF16`, `uint8` attention-gate storage for `tokens >= 8192` (`min(sig*255+0.5,255)`), guarded residual midpoint inversion, Block-128 INT8 overflow saves, and LPT FA4 SWA backward packing with non-deterministic `dK`/`dV` reduction order. Toggles: `HALO_MUSE_GLIMMER_CUBLASLT=0`, `HALO_MUSE_GLIMMER_FUSED_LAYER=0`, `HALO_FUSED_SFT_HEAD=0`, `HALO_SFT_AUTO_MICROBATCH=0`, `HALO_MUSE_GLIMMER_SHARED_DROPOUT=0`, `HALO_MUSE_GLIMMER_GU_W_AUG=0`, `HALO_MUSE_GLIMMER_O_W_AUG=0`, `HALO_MUSE_GLIMMER_INVERT_POST_MLP=0`, `HALO_MUSE_GLIMMER_INT8_PARTIAL_TILES=0`, `HALO_MUSE_GLIMMER_INT8_OFFLOAD=0`, `HALO_FA4_BWD_PACK_GQA_SWA=0`.

## What it builds on

Built strictly on `whitecircle/halo` (`base 2e91de0e3aab`) and container libraries `PyTorch`, `Triton`, `FlashAttention`, and `DeepGEMM` (`builds_on: []`); literature cited in writeup.

## Limits

Single-GPU paths target `world_size=1` and fall back to stock Halo under FSDP2, TP, CP, and EP. Low-precision modes are verified on Halo's canonical SFT horizon and held-out BF16 adapter transfer; multi-GPU rows and vision-tower training were not benchmarked.

## Acknowledgment

- Rules read and accepted by: @stephen-chung-mh, 2026-12-03

# OrbitX2V (`orbit-x2v`) · `v0.3.0`

> **Expert-Granularity Tiered VRAM / Host-RAM Streaming + Hardware-Adaptive Triton Fusion Engine for Video & Audio-Video DiT-MoE Models**

**OrbitX2V** (Anything-to-Video / Audio-Video) keeps hot experts inside inner GPU VRAM (**Tier-1**) while asynchronously streaming cold experts along an outer page-locked host-memory ring (**Tier-2 Exact `cudaHostRegister` PinnedArena**) directly into zero-copy fused Triton MoE & DiT kernels — with no C++/CUDA source compilation or checkpoint repacking.

- **Consumer `< 12 GiB / < 16 GiB` (`LingBot-Video-MoE-30B-A3B` UINT4, `48 × 128 = 6,144` experts)**:
  - With the new **Hardware-Adaptive Triton Fusion Stack (Opt A/B/C)** on **real 16 GB Blackwell (`RTX 5060 Ti 16GB` + `30 GiB` Host RAM, `73f @ 832×480`, 20 steps, `StepCache=0.1`)**, end-to-end denoising drops **`460.99 s → 284.32 s` (`1.621×` faster / `-38.3%`)**, single DiT forward speeds up **`1.543×`** (`1.238×` in exact BF16 mode), reclaimed activation VRAM doubles Tier-1 slots **`1,655 → 3,301 / 6,144` (`2.0×`)**, and cold PCIe DMA drops **`-36.7%`** (`14,950 MiB` NVML peak, `13.46 GB` host cgroup peak, `0` swap).
  - Supports **continuous 3-shot storytelling** under real 16 GB (`219` frames, `9.125 s @ 24fps`, `553.98 s`/shot amortized).
  - **Exact 4 KiB `cudaHostRegister` + `POSIX_FADV_DONTNEED` + Shard Streaming** (`orbit_x2v/pinned_memory.py`): Eliminates PyTorch `CachingHostAllocator` power-of-2 block rounding bloat (`23.5 GiB → 12.3 GiB` host footprint).
- **Single-GPU `24G / 48G` & Dual-GPU `PP=2` (`sand-ai/MAGI-2-preview` 114B NVFP4, `36 × 3,072 = 110,592` experts + 4 dense blocks)**:
  - Community NVFP4 workflows require **96 GB VRAM (`90.2 GiB` peak)**; OrbitX2V runs lossless **`272p` on a single `24 GiB` GPU** (`19.99 GiB` alloc / `20.66 GiB` reserved, `10.32 s/step`) and full **`540p` (`896×512`, `125f` + `44.1 kHz` audio) on a single `48 GiB` RTX 4090**: **`43.85 s/step` (`1.26×`) lossless** via Deferred DMA Wait (`0.001 ms` H2D stall), **`29.84 s/step` (`1.86×`)** with CPU-offloaded `AdaptiveStepCache`, **`29.94 s/step` with `-65%` Host RAM (`12.99 GiB`)** via Cold-Tail Pruning, and **`23.01 s/step` (`2.41×`)** with Dual-GPU `PP=2` + Overlapped CFG.

---

## 1. Key Architecture

1. **General Triton Fusion Stack (`orbit_x2v/fusion_kernels.py`)**:
   - **Opt A (lossless)**: Scalar `temb6` broadcast + `triton_rmsnorm_adaln_to_bf16` + in-place `triton_residual_gate_rmsnorm_` (`8.30×` faster layer norm/AdaLN, `-4.29 GiB` redundant activation memory).
   - **Opt B (lossless)**: In-place `triton_rmsnorm_rope_inplace` fusing QK-RMSNorm + complex RoPE (`8.00×` faster, `0` extra VRAM).
   - **Opt C (`sm_89+` conditional FP8)**: `triton_sage_fp8_full_attn` (Smooth-K + Smooth-V + per-block FP8 `QK^T` + per-channel FP8 `PV`, auto-selected in `fast` mode when hardware probe measures `>= 1.15×` speedup over Flash/cuDNN).
2. **Hardware-Adaptive Planner (`orbit_x2v/hardware.py`)**: Measures GPU capability, cgroup v2 memory limits, PCIe H2D bandwidth, and Flash/cuDNN/SageFP8 attention timings at startup; reclaims scalar-`temb6` activation VRAM directly into `gpu_cache_slots` and gates Strata hot-expert placement by DMA-hiding ratio `rho_dma`.
3. **Zero-Unpack Ada NVFP4 Triton Kernel (`orbit_x2v/kernels_nvfp4.py`)**: Lossless packed `uint8` unswizzle + fused W_gate/W_up/SwiGLU7/W_down kernel + Deferred DMA Wait (`dma_done` synced right before `run_moe`) + trajectory-aware non-uniform placement & cold-tail pruning (`orbit_x2v/adapters/magi2.py`).
4. **Exact Page-Aligned Pinned Arena (`orbit_x2v/pinned_memory.py`)**: `ExactPinnedPool` allocates 4 KiB-aligned exact byte slabs and calls `cudaHostRegister` directly, preventing power-of-2 padding OOMs on 16–32 GB host RAM hosts.
5. **Fused Tiered W4A16 Triton Grouped GEMM (`orbit_x2v/kernels.py`)** & **CPU-Offloaded `AdaptiveStepCache` (`orbit_x2v/step_cache.py`)**: Cuts MAGI-2 single-GPU peak VRAM by `3.15 GiB` while accelerating both models by `1.6–1.9×`.

---

## 2. Verified Benchmarks (`v0.3.0-preview`)

### A. MAGI-2-preview (114B NVFP4) · RTX 4090 48G Ada (`896×512`, `10s / 125f @ 12.5fps`, `Wan2.2_VAE`, `seed=42`)

| Configuration | Paradigm | Load (s) | Denoise / Step | Speedup | Tier-1 / Host Pinned | StepCache Skipped | Peak Alloc (GPU0 / GPU1) | Quality / Visual Grid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Community 96GB Ref (`colinb83`, 100s) | 1× 96GB Blackwell | — | `1,967s` / `19.67s` | Ref (96G) | `100%` / `0G` | `0` | `90.2 GiB` peak VRAM | Reference |
| **`magi2_single_48g_lossless`** (`s1`, 30s) | **1× RTX 4090 48G** | `52.98` | `1,662.75s` / `55.42s` | `1.00×` | `40.6%` / `33.82 GiB` | `0` | `46.46 GiB` / — | [3-Way Compare MP4](assets/demos/magi2_540p_single48g_3way_compare.mp4) |
| **`p1` Deferred DMA Lossless** (4s profile) | **1× RTX 4090 48G** | `131.6` | `175.39s` / **`43.85s`** *(warm `42.96s`)* | **`1.26×`** | `34.5%` / `37.15 GiB` | `0` | **`43.31 GiB`** / — | `0.001 ms` H2D stall (`0.0%`); Attn hides PCIe DMA |
| **`magi2_single_48g_stepcache`** (`s2`, 30s) | **1× RTX 4090 48G** | `176.95` *(cold NVMe)* | `895.20s` / **`29.84s`** | **`1.86×`** | `34.8%` / `37.15 GiB` | `22/60` (`36.7%`) | **`43.31 GiB`** / — | `24.84 dB` PSNR / `0.9890` Cos · [Single SC Grid](assets/grids/magi2_540p_single48g_stepcache_30s.jpg) |
| **`s3` NonUnif + DefDMA + SC** (30s) | **1× RTX 4090 48G** | `91.56` | `922.44s` / **`30.75s`** *(w/ profile)* | **`1.80×`** | `53.8%` *(full 30s: `70.8%`)* / `37.22 GiB` | `22/60` (`36.7%`) | `43.51 GiB` / — | `24.16 dB` PSNR / `0.9871` Cos *(trajectory baseline)* |
| **`magi2_single_48g_pruned60_stepcache`** (`s4`, 30s) | **1× RTX 4090 48G** | **`49.33`** | `898.28s` / **`29.94s`** | **`1.85×`** | `73.3%` *(91.1% mass)* / **`12.99 GiB` (-65%)** | `22/60` (`36.7%`) | `43.51 GiB` / — | `19.79 dB` PSNR / `0.9663` Cos · [3-Way Compare MP4](assets/demos/magi2_540p_single48g_3way_compare.mp4) |
| **`s5` Tier-1-Only + SC** (`0 GiB` Host RAM, 30s) | **1× RTX 4090 48G** | **`14.81`** | `864.14s` / **`28.80s`** | **`1.92×`** | `38.7%` active (`74.9%` mass) / **`0.0 GiB`** | `22/60` (`36.7%`) | `43.51 GiB` / — | `17.19 dB` PSNR / `0.9385` Cos *(ultra-fast load, zero Tier-2 RAM)* |
| **`magi2_single_24g_272p_lossless`** (`p5`, `448×256`, 4s) | **1× 24G Budget Lossless** | `57.07` | `41.29s` / **`10.32s`** *(warm `9.80s`)* | — | `33.9%` *(vs `7.05%` unif)* / `52.90 GiB` | `0` | **`19.99 GiB`** *(res `20.66G`)* | Consumer `<24G` lossless 114B validated |
| **`d1` Dual PP=2 Lossless** (50s, `task-3964` denoise) | **2× RTX 4090 PP=2** | **`28.50`** | `1,701.83s` / **`34.04s`** | **`1.63×`** | `81.6%` / `82.8%` | `0` | `43.20 GiB` / `33.97 GiB` | Clean Stage-1 50-step denoise |
| **`magi2_dual_pp2_48g_stepcache`** (50s, `0.10`) | **2× RTX 4090 PP=2** | `62.18` | `1,150.63s` / **`23.01s`** | **`2.41×`** | `81.6%` / `82.8%` | `42/100` (`42.0%`) | `43.20 GiB` / `33.91 GiB` | `audio_rms=0.000921` · [Dual PP=2 SC Grid](assets/grids/magi2_540p_dual48g_pp2_stepcache_50s.jpg) |

### B. LingBot-Video-MoE-30B-A3B (`832×480 @ 24fps`, 20 steps)

| Hardware / Config | Frames | Peak NVML | Peak Alloc | Stage-2 Denoise | Total Wall Time | Notes / Grid |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| RTX 4090 Full-VRAM Ref | `25f` | `37,458 MiB` | `35,141 MiB` | — | `79.67 s` | Ref |
| RTX 4090 `v0.2.0` `fused_w4a16` `12G` | `25f` | **`10,230 MiB` (`9.99G`)** | `9,671 MiB` | — | `79.54 s` | `SSIM 0.9682` · [25f Grid](assets/grids/arctic_25f_lossless_12g_vs_orig.png) |
| RTX 4090 `v0.2.0` `fused_w4a16` + SC `16G` | `73f` | `14,632 MiB` (`14.29G`) | `13,335 MiB` | — | `169.42 s` (`-26.1%`) | [Lanterns Grid](assets/grids/lanterns_73f_fastcache_16g_vs_orig.png) |
| **RTX 5060 Ti 16G** (`30G` RAM) Lossless `16G` | `73f` | **`12,838 MiB` (`12.54G`)** | `12,379 MiB` | `685.49 s` | `990.47 s` | `ExactPinnedPool` `17.76 GiB` cgroup |
| **RTX 5060 Ti 16G** (`30G` RAM) `v0.2.0` FastCache `16G` | `73f` | `14,058 MiB` (`13.73G`) | `12,749 MiB` | `461.20 s` (`-32.7%`) | `765.99 s` | `14/40` skipped, `PSNR 25.94 dB`, `Cos 0.9772` |
| **RTX 5060 Ti 16G** (`30G` RAM) **`v0.3.0` Opt A/B/C** (`fast`) | `73f` | **`14,950 MiB` (`14.60G`)** | — | **`284.32 s` (`1.621×`)** | — | Tier-1 `3,301/6,144` (`2.0×`), DMA `-36.7%`, Cgroup `13.46G` |
| **RTX 5060 Ti 16G** 3-Shot Lighthouse Demo | `219f` (`9.13s`) | `14,038 MiB` (`13.71G`) | `12,784 MiB` | `1,295.17 s` | `1,661.94 s` | `553.98 s`/shot · [3-Shot MP4](assets/demos/lingbot_5060ti_16g_3shot_lighthouse.mp4) · [Storyboard](assets/grids/lingbot_5060ti_16g_3shot_storyboard.jpg) |

*(Full JSON records in [`benchmarks/v0.3.0_baselines.json`](benchmarks/v0.3.0_baselines.json).)*

---

## 3. Demo Showcase & Release Docs

- **MAGI-2-preview (114B NVFP4 · Audio+Video `896×512 @ 12.5fps`, `10.0s`)**:
  - [Single-GPU 48G 3-Way Comparison (`s1` Lossless vs `s2` StepCache vs `s4` Pruned60 `-65%` RAM)](assets/demos/magi2_540p_single48g_3way_compare.mp4) · [Single SC Grid](assets/grids/magi2_540p_single48g_stepcache_30s.jpg)
  - [Dual-GPU `PP=2` StepCache (`23.01 s/step`, `2.41×`)](assets/demos/magi2_540p_dual48g_pp2_stepcache_50s.mp4) · [Dual PP=2 Grid](assets/grids/magi2_540p_dual48g_pp2_stepcache_50s.jpg)
- **LingBot-Video-MoE-30B-A3B (`832×480 @ 24fps`)**:
  - [3-Shot Continuous Storytelling on `RTX 5060 Ti 16GB` (`demo_3shot_lighthouse`, `219f`, `9.125s`)](assets/demos/lingbot_5060ti_16g_3shot_lighthouse.mp4) · [Arctic 73f 3-Way](assets/demos/arctic_73f_3way_vs_orig.mp4) · [Lanterns 73f](assets/demos/lanterns_73f_vs_orig.mp4) · [Arctic 25f `<12G`](assets/demos/arctic_25f_12g_vs_orig.mp4)
- **Catalog & Release Docs**: [`docs/DEMO_ARCHIVE.md`](docs/DEMO_ARCHIVE.md) · [`docs/RELEASE_NOTES_v0.3.0.md`](docs/RELEASE_NOTES_v0.3.0.md) · [`CHANGELOG.md`](CHANGELOG.md)

---

## 4. Quick Start

```bash
pip install -e .

# Inspect presets & hardware
orbit-x2v info

# Pure-CPU capacity planning for MAGI-2-preview 114B
orbit-x2v magi2-plan --paradigm single --vram-budget-gb 44 --activation-reserve-gb 12.0
orbit-x2v magi2-plan --paradigm dual_pp --split-layer 22 --vram-budget-gb 44 --vram-budget-gb-gpu1 38 --activation-reserve-gb 12.0

# Run LingBot-30B (<12G or <16G)
orbit-x2v run --preset configs/lingbot_lossless_12g.json --prompt-file prompt.json --output outputs/out.mp4
```

---

## 4. Known Constraints & Engineering Notes

- **Stage-2 Refiner Scope**: `v0.3.0-preview` targets Stage-1 Preview (`540p @ 12.5fps` audio-video output). Unoffloaded `1920×1088` Stage-2 Refiner activations exceed a single 48 GB GPU (`>52.5 GiB` OOM); downscaled `1280×720` Refiner introduces mild high-contrast edge haloing on fast motion and is **not** included in published demos.
- **Intel i9-14900K Host Stability**: On Raptor Lake CPUs boosting favored P-cores to `6.0 GHz`, long multi-threaded Python workloads may observe sporadic P-core segfaults (`exit 139`). Pinning to E-cores (`taskset -c 16-31`) eliminates these crashes cleanly.
- **Host RAM Requirement**: Non-resident Tier-2 experts are exact-pinned in host RAM (`~34–37 GiB` for MAGI-2 single-GPU `48G`, `~12.3 GiB` for LingBot `16G`). Recommend `>= 64 GiB` RAM for MAGI-2 and `>= 32 GiB` RAM for LingBot.

---

## 5. Single-GPU + Host RAM Roadmap (`v0.4.0`)

`v0.3.0` lands offline routing profiling & non-uniform placement primitives (`Magi2StreamingEngine(..., enable_routing_stats=True)` and `allocate_magi2_tier1_from_priority(...)`):
1. **Dynamic Hot-Expert Re-placement**: Redistribute Tier-1 slots non-uniformly per layer using measured routing histograms to raise token-weighted Tier-1 hit rates.
2. **Demand-Only Cold DMA**: Skip transferring `0`-token cold experts on the fly before PCIe H2D staging.
3. **Cold-Tail Expert Pruning & Rerouting**: Drop extreme long-tail cold routes (`bottom-1/2` of `top-6` when falling into Tier-2 cold slots) and renormalize onto resident hot experts.

See [`docs/DENSE_AND_SPARSE_OVERVIEW.md`](docs/DENSE_AND_SPARSE_OVERVIEW.md) for the complete summary across both Dense (`MiniMax-H3 V2-SVD <16G`) and Sparse (`OrbitX2V v0.3.0-preview`) routes.

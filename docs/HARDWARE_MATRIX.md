# OrbitX2V Model & Hardware Support Matrix (`v0.8.0`)

**English** | [简体中文](HARDWARE_MATRIX_zh.md)

This matrix summarizes verified **complete single-machine end-to-end generation workflows** (text/image encoding -> DiT denoising -> video/audio decode), peak VRAM/host-memory footprints, and relative speedups sorted strictly in ascending VRAM order (`10 GB -> 12 GB* -> 16 GB -> 20 GB -> 24 GB -> 48 GB -> 128 GB+`). Single-module or load-only microbenchmarks are intentionally omitted.

---

## 1. Consumer Discrete GPUs (`10–16 GB` VRAM)

### 10 GB Physical Discrete GPUs (`sm_86`)

| Model & Preset | Complete E2E Workload | Strategy & Auto Decision | Peak NVML VRAM | Host Memory & E2E Notes | Status |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **`MiniMini-H3-FL2VA SVDQ`** + **`pi-H3 4-Step DWD`** | `640×384 × 22f` (`0.9s` T2V A+V short clip, 4 steps + `Qwen3-VL-8B` NF4/INT8 encoder) | `keep=-1` auto-rebalanced **`18 → 9/50`** (deducted DWD head); skips Video VAE (`0.020s` DWD decode) | Stage-1 **`5.47–6.33 GiB`**<br>Stage-2 **`8.40 GiB`** | `21.9 GiB` RSS peak, `50.73s` total (`38.43s` sample), `[22,384,640,3]` + 32 kHz stereo *(full 5s / I2V needs `16 GB+`)* | **E2E Verified** |
| **`Wan2.2 A14B Dual-Expert FP8`** (`high_noise` + `low_noise`) | `832×480 × 33f`, 20 steps (`CFG 3.5`, `shift 8.0`, 16-ch `wan_2.1_vae`) | Auto `keep=12/40` (`orbit_x2v_2slot_streamer`), stage-isolated sequential experts (`0→10` / `10→20`) | Stage-2 **`7.02 GiB`**<br>S1 `7.48` / S3 `4.48 GiB` | `14.04 GiB` `VmHWM`, `477.1s` total (`4.81s` untiled VAE); supports `keep=0` zero-swap streaming (`2.17 GiB`) | **E2E Verified** |
| **`HunyuanVideo 1.5 480p T2V FP8`** (`7.8 GiB`, `54` blocks) | `832×480 × 33f`, 30 steps (`CFG 1.0`, `shift 7.0`, `qwen_2.5_vl_7b_fp8` + `byt5`) | Auto `keep=32/54` (`orbit_x2v_2slot_streamer`), stage-isolated | Stage-2 **`6.33 GiB`**<br>S1 `9.32` / S3 `9.44 GiB` | `16.50 GiB` `VmHWM`, `159.8s` total (`113.8s` sample); S1/S3 leave ~`576–700 MiB` margin on `10 GB` | **E2E Verified** |
| **`HunyuanVideo 1.5 480p T2V FP8`** (`v0.7.0` `FastVAEDecode`, `CMP 90HX`) | `832×480 × 33f`, 12 steps (`qwen_2.5_vl_7b_fp8` + `byt5`) | Auto `keep=32/54` (`orbit_streamer`) + `OrbitX2VFastVAEDecode` auto-tiling (`512px`, `temporal=64`, `0` OOM retries) | Stage-2 **`5.57 GiB`**<br>Stage-3 VAE **`6.71 GiB`** | `83.02s` total (`-2.73 GiB` VAE vs untiled `9.44 GiB`); post-unload `9.12 MiB` CUDA alloc / `2.05 GiB` RSS | **v0.7.0 Verified** |
| **`MiniMini-H3-FL2VA SVDQ v1.0`** (`v0.7.0` Streamed 20-Step + Handoff, `CMP 90HX`) | `832×480 × 56f` A+V, 20 steps (`Plato's Key` `Qwen3-VL-8B INT8`) | Auto `keep=24/50` (`orbit_streamer`) + `step_cache_thresh=0.10` + `sage_fp8_attention=True` (`sm_86` safe fallback `unsupported_device_or_dtype`) | Stage-2 **`7.46 GiB`**<br>Video VAE **`5.40 GiB`** | Skips `7/20` steps (`2` audio vetoes), saving **`34,211 MiB` (`33.41 GiB`) H2D transfer** (`182` blocks suppressed), `241.13s` total; same-process handoff to `HunyuanVideo 1.5` (`5.30 GiB`, clean `9.67 MiB` release) | **v0.7.0 Verified** |

> On `10 GB` discrete GPUs, `Plato's Key` lightweight encoder is recommended; `fidelity_32b` with `preserve_fidelity=True` refuses silent downgrade and raises `OrbitBudgetExceededError` when combined VRAM + available host RAM cannot satisfy Stage-1 admission (hosts with ample free host RAM such as `27 GiB+` are admitted via CPU offload by `enforce_stage1_mode_policy`).

### 12 GB Simulated VRAM Tier (`*`)

| Model & Preset | Complete E2E Workload | Strategy | Peak VRAM | Host Memory / Notes | Status |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **`MiniMini-H3-FL2VA SVDQ`** | `1024×576 × 124f` A+V, 20 steps | Streaming `keep=37/50`, `SageFP8` | **`11.44 GiB`** | `20.0 GiB` host RAM | **E2E Verified\*** |
| **`LingBot-30B`** (`lingbot_lossless_12g.json`) | `832×480`, 20 steps | Tiered async DMA (`exact`) | **`10.0 GiB`** | `~12.3 GiB` host RAM (`SSIM 0.968`) | **E2E Verified\*** |

### 16 GB Physical Discrete GPUs

| Model & Preset | Complete E2E Workload | Peak VRAM | Host Memory / Notes | Speedup & Status |
| :--- | :--- | :---: | :--- | :--- |
| **`MiniMini-H3-Ref2VA v1.0`** (`minimini_h3_ref2va_svdq_16g.json`) | `1024×576 × 124f`, 20 steps (multi-image/audio) | **`15.19 GiB`** | Zero swap (`12.16 GiB` min host free) | **E2E Verified** |
| **`MiniMini-H3-FL2VA v1.0`** (SDPA baseline) | `1024×576 × 124f`, 20 steps | `15.50 GiB` | Stage-isolated (`0` swap) | **E2E Verified** |
| **`MiniMini-H3-FL2VA v1.0`** (`--step-cache-thresh 0.08`) | `1024×576 × 124f`, 20 steps (`7/20` skipped) | `15.50 GiB` | Zero extra VRAM | **`1.37×`** E2E / **`1.42×`** Stage-2 (`32.34 dB` PSNR) |
| **`MiniMini-H3-FL2VA v1.0`** (`--sage-fp8 --step-cache-thresh 0.08`) | `1024×576 × 124f`, 20 steps (`7/20` skipped) | `15.50 GiB` | `0` NaN, `0` extra growth | **`1.61×`** E2E / **`1.70×`** Stage-2 (`28.73 dB` PSNR) |
| **`MiniMini-H3-FL2VA v1.0`** (+ `Fast 24L BF16 VAE`) | `1024×576` / `1080p` decode | **`15.18 GiB`** | Saves `-318 MiB` peak VRAM (`8.32 GiB` alloc at `1080p`) | **E2E Verified** |
| **`MiniMini-H3-Regen2K v1.0`** (ComfyUI `keep_gpu_blocks=32`) | `1920×1088 × 124f`, 3 steps | **`12.68 GiB`** | Frees streamer cache before decode (`5.98 GiB` `VAEDecode`) | **E2E Verified** |
| **`LingBot-30B`** (`lingbot_lossless_16g.json`) | `832×480 × 73f`, 20 steps | `12.5 GiB` | Strict 3-stage isolation, `0` swap on tight RAM | Lossless baseline |
| **`LingBot-30B`** (`lingbot_fastcache_16g.json`) | `832×480 × 73f`, 20 steps (`sage_fp8`) | `14.6 GiB` | `13.5 GiB` host peak | **`1.62×`** faster |
| **`LingBot-30B`** (3-Shot Storyboard) | `832×480 × 219f` | `13.7 GiB` | `17.5 GiB` host peak (`44/120` skipped) | **E2E Verified** |
| **`MiniMini-H3-FL2VA / Ref2VA NVFP4`** (`RTX 5060 Ti`) | `832×480 × 124f`, 20 steps (`SageFP8 + AV StepCache + FastVAEDecode INT8-ConvRot`) | DiT `12.60–12.69 GiB`<br>VAE `2.47–2.49 GiB` | `0` `SageFP8` fallbacks; `Ref2VA` triggers `6` audio drift vetoes (English dialogue `RMS 0.1442`) | **`1.70×`** E2E (`164.09s`, `23.83 dB` PSNR / `MAE 0.033`, moving bridge-truss phase offset) / **`1.67×`** `Ref2VA` (`166.07s`) |
| **`LTX-2.5 22B Mixed-W6W4`** (`v0.7.0`, `RTX 5060 Ti`) | `1536×896 × 97f` 2-stage A+V | VAE **`8.63 GiB`** (`-41.6%`) | `SageFP8` Stage-2b `-19.6%` (`28.36 dB` PSNR); `FastVAEDecode` slashes decode peak VRAM | **`111.42s`** E2E (`v0.7.0 Verified`) |

> \* Measured under simulated VRAM caps.
> - **LoRA Bypass**: Native ComfyUI `LoraLoaderModelOnly` + `OrbitX2VLoRALoader` support zero-repack dynamic `LoRA / LoCon / LoHa / LoKr / DoRA` bypasses (`0` dropped layers across 4-way clone/remove/reload regressions on `MiniMini-H3 SVDQ`).
> - Upstream ComfyUI `MiniMaxH3VideoVAE.decode_tiled` currently ignores tiling on long frames on `≤20 GB` GPUs; enable `pi-H3 DWD` via `OrbitX2VApplyPiH3Adapter` to bypass Video VAE cleanly.

---

## 2. Workstation GPUs (`20–48 GB` Single & Multi-GPU)

### 20 GB Physical Discrete GPUs (`sm_86`)

| Model & Preset | Complete E2E Workload | Strategy & Auto Decision | Peak NVML VRAM | Timing & Notes | Status |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **`MiniMini-H3-FL2VA SVDQ`** + **`pi-H3 4-Step DWD`** | `1024×576 × 124f` A+V, 4 steps (`32B` encoder + stock `MiniMaxH3ImageToVideo`) | Stage-1 auto CLIP unload (`16.86 → 0.73 GiB`) before `7.77 GiB` VAE; live `comfy_kitchen` probe + DWD rebalance **`50 → 26/50`** | **`16.86 GiB`** (Stage-1)<br>**`15.52 GiB`** (Stage-2) | `sample=178.70s`, `dwd_decode=0.066s`, `total=250.71s`, `4.48 GiB` Stage-2 margin | **E2E Verified** |
| **`MiniMini-H3-FL2VA SVDQ v1.0`** (`v0.7.0` 20-Step + 3-Round Lifecycle, `RTX 3080`) | `832×480 × 124f` A+V, 20 steps (`32B` FL2VA) | `sage_fp8_attention=True` safe SM86 fallback to `exact_sdpa` (`0` fast / `657` fallback) + `step_cache_thresh=0.10` (`7/20` skipped, `2` audio vetoes) + `OrbitX2VFastVAEDecode` | DiT **`13.11 GiB`**<br>VAE **`5.40 GiB`** | **`1.505×` DiT / `1.462×` E2E** (`575.83s → 393.75s`), **`41.59 dB` PSNR** (`MAE 0.0037`), audio corr **`0.984`**; 3-round cross-family lifecycle (`H3 → Hy1.5 → H3`) verified `100%` `weakref` GC and `0.0 MiB` CUDA alloc drift (`9.67 MiB`) | **v0.7.0 Verified** |

> All `10 GB` and `16 GB` workflows above (`MiniMini-H3`, `Wan2.2 A14B`, `HunyuanVideo 1.5`, `LingBot-30B`) also execute cleanly on `20 GB` GPUs with larger block residency (`Wan2.2` / `HunyuanVideo 1.5` automatically hand off to `comfy_aimdo` or run resident).

### 24–48 GB Single & Multi-GPU Workstations

| GPU Tier | Model & Preset | Complete E2E Workload | Peak VRAM | Host Memory / Mode | Speedup & Status |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **`24 GB` Physical** (`sm_89`, `RTX 4090 D`) | **`MiniMini-H3-FL2VA SVDQ v1.0`** (`v0.7.0` `SageFP8 + StepCache + FastVAEDecode`) | `832×480 × 124f` A+V, 20 steps (Scene D) | DiT **`13.29 GiB`**<br>VAE **`7.40 GiB`** | `VmHWM=23.33 GiB` (`31 GiB RAM / 0 Swap`); **first physical `sm_89 SageFP8` `755/755`, `0` fallbacks**, `StepCache 5/20` (`2` audio vetoes) | **`1.634×` DiT / `1.688×` VAE / `1.629×` E2E** (`121.84s → 74.81s`, `28.15 dB` PSNR, `aud_corr=0.979`) · **v0.7.0 Verified** |
| **`24 GB` Physical** (`sm_89`, `RTX 4090 D`) | **`TriPrism` 8-Step** + **`Regen2K` 1080p 3-Step** | `960×544 × 73f` → `1920×1088 × 73f` A+V | TriPrism **`16.85 GiB`**<br>Regen2K **`15.77 GiB`** (VAE `10.06 GiB`) | `VmHWM=27.40 GiB`; `distilled_short_step_guard` (`0/8` skip), `SageFP8 400/400` + `150/150` (`0` fallbacks) | TriPrism `38.96s` / Regen2K `78.93s` + Fast24L VAE `6.53s` (`0` OOM retries) · **v0.7.0 Verified** |
| **`24 GB` Physical** (`sm_89`, `RTX 4090 D`) | **`TriPrism` 8-Step** (headless CLI) | `960×544 × 65f`, 8-step A+V | **`15.17 GiB`** | Isolated worker, `VmHWM≈22.5 GiB` (`recovered=true`) | **`92.89–98.77 s`** · **v0.8.0 Verified** |
| **`24 GB` Physical** (`sm_89`, `RTX 4090 D`) | **`HunyuanVideo 1.5` 480p distilled** (Playbook) | `832×480 × 49f`, 8 steps | **`9.26 GiB`** | Isolated worker (`hunyuan15_t2v.json`) | **`59.05 s`** · **v0.8.0 Verified** |
| **`24 GB` Physical** (`sm_89`, `RTX 4090 D`) | **`LTX-2.5 22B INT8-ConvRot`** (Playbook) | `768×448 × 65f`, 8-step A+V | **`20.32 GiB`** | Isolated worker (`ltx25_av.json`) | **`83.86 s`** · **v0.8.0 Verified** |
| **`24 GB` Physical** (`sm_89`, `RTX 4090 D`) | **`ComfyUI` · `OrbitX2VFastVAEDecode`** | `640×384 × 22f`, `whole_clip` | **`3.50 GiB`** | 12 public nodes registered, `0` OOM retries | Decode **`1.03–1.06 s`** · **v0.8.0 Verified** |
| **`24 GB` Physical** (`sm_89`, `RTX 4090 D`) | **`LTX-2.5 22B INT8-ConvRot`** | `768×448 × 65f`, 8 distilled steps (`Gemma4-12B`) | DiT **`17.65 GiB`**<br>VAE **`7.22 GiB`** | `orbit_streamer` auto `keep=35/48`, `VmHWM=24.19 GiB` (`0 Swap` safe) | DiT `35.52s` + FastVAE `1.72s` (`0` OOM retries) · **v0.7.0 Verified** |
| **`24 GB*` Single** | Official `MiniMax-H3` `19.5G INT8` (auto-gated StepCache) | `1024×576 × 124f`, 20 steps | **`23.77 GiB`** | `25.57 GiB` | **E2E Verified\*** |
| **`48 GB` Single** | `LTX-2.5-22B INT8-ConvRot` + `Gemma4-12B` | `768×512 × 49f @ 24 fps` + `48 kHz` audio (`8` distilled steps) | **`20.29 GiB`** | Resident `48/48` (`OrbitX2VLoadDiT(auto, -1)`), Stage-1 `15.79 GiB` | **E2E Verified** (`2.30s` denoise / `3.47 it/s`) |
| **`48 GB` Single** | `MiniMini-H3-FL2VA` (Resident + `SageFP8 + StepCache + Fast 24L`) | `1024×576 × 124f`, 20 steps | `35.71 GiB` | Resident zero-reload | **`2.18×`** vs `v0.4.0` baseline |
| **`2× 48 GB` (`DP=2`)** | `MiniMini-H3-FL2VA` (`MultiGPUDenseWorkerPool`) | 4× `1024×576 × 124f` jobs | `35.71 / 35.70 GiB` | Per-GPU resident | **`1.994×`** DP scaling (**`4.36×`** vs `v0.4.0`) |
| **`48 GB` Single** | `MAGI-2-114B NVFP4` (`magi2_single_48g_lossless.json`) | `896×512 × 125f` A+V | `46.5 GiB` | `37.2 GiB` | **`1.26×`** lossless baseline (deferred DMA sync) |
| **`48 GB` Single** | `MAGI-2-114B NVFP4` (`magi2_single_48g_stepcache.json`) | `896×512 × 125f` A+V | `43.3 GiB` | `37.2 GiB` | **`1.86×`** (`24.84 dB / SSIM 0.976`) |
| **`48 GB` Single** | `MAGI-2-114B NVFP4` (60% pruned `pruned60_stepcache`) | `896×512 × 125f` A+V | `43.5 GiB` | **`13.0 GiB`** (-65%) | **`1.85×`** |
| **`2× 48 GB` (`PP=2`)** | `MAGI-2-114B NVFP4` (`magi2_dual_pp2_48g_stepcache.json`) | `896×512 × 125f` A+V | `43.2 / 33.9 GiB` | `10.0 GiB` | **`2.41×`** |

> \* Measured under simulated VRAM cap (`MAGI-2-114B` requires `48 GB` for full `540p` generation).
> **`31 GiB RAM / 0 Swap` Cross-Family Host RSS Note (`RTX 4090 D`)**: Across 3 sequential rounds (`MiniMini-H3 → Hunyuan 1.5 → MiniMini-H3`), Python `weakref`s reached `100%` GC in every mode, yet in-process `Private_Dirty` RSS remained **`15.39 GiB`** (`MemAvailable` dropped to `13.79 GiB`); `libc.malloc_trim(0)` capped RSS at **`12.09 GiB`** (`MemAvailable 17.40 GiB`); isolated subprocess worker exit restored host RSS to **`631 MiB`** (`cuda_alloc=0`, `MemAvailable 28.95 GiB`, reclaiming `~14.8 GiB`).

---

## 3. Unified Memory Platforms (`128 GB+` UMA)

| Model & Configuration | Workload | Measured Speedup & Behavior |
| :--- | :--- | :--- |
| **`MiniMini-H3-FL2VA`** (`uma_128g_h3_nvfp4_resident.json` / ComfyUI) | `1024×576 × 124f`, 20 steps | Full zero-swap resident (`5.72×` cold load, `-12.4 GiB` RSS, `49×` warm Stage-1); Stacked + Fast 24L **`1.84×`** E2E (`28.01 dB`, `MR=0.953`) |
| **`MiniMini-H3-Ref2VA`** + **`Turbo-Fusion` 4-Step LoRA** | `1024×576 × 124f`, 4 steps | **`259/259`** LoRA keys attached cleanly |
| **`MiniMini-H3-Regen2K`** (Untiled `1080p` / Native `2K`) | `1080p` / `2560×1440`, 3 steps | Warm `SageFP8`: **`1.10×`** E2E vs SDPA (`1.20–1.23×` Attn, eliminates recompilation stalls) with crisp CJK signage (`30.54–30.64 dB`) |
| **`MiniMini-H3-FL2VA / Ref2VA NVFP4`** (`v0.7.0`, `DGX Spark GB10 sm_121`) | `832×480 × 124f` A+V, 20 steps (`121 GiB UMA`) | `SageFP8` **`706/706` (`0` fallbacks)**, `StepCache 6/20` (`2` audio vetoes); `FL2VA` **`1.425×` DiT / `1.165×` E2E** (`337.28s → 289.40s`, `26.76 dB` PSNR, `14.56 GiB`); `Ref2VA` English dialogue `265.93s` (`RMS 0.1799`) |
| **`MiniMini-H3 SVDQ v1.1` + `4-Step Turbo-Fusion LoRA`** (`v0.7.0`, `sm_121`) | `832×480`, 4 steps | **`259/259`** LoRA keys matched (`0` unmatched), `distilled_short_step_guard` (`0/4` skip), `SageFP8 200/200`, `29.7s @ 11.80 GiB` |
| **`Wan2.2-Fun-VACE-A14B W4A8`** (`v0.7.0`, `sm_121`) | Dual-expert E2E | `hi 63.0s @ 13.40 GiB`, `lo 126.8s @ 13.40 GiB`, FastVAE `5.40s`, `330.4s` total |
| **`LingBot-30B`** (`uma_128g_moe_zero_swap_cache.json`) | `832×480 × 25f` | `6,144/6,144` experts zero-swap resident (`14/40` passes skipped); 3-stage CLI peak RSS `6.42 GiB` |

> **Notes**: On unified-memory hosts, `orbit_x2v.uma` automatically activates `uma_resident` clamped to effective host RAM and `cgroup v2` headroom (disabling block offloading, pinned copies, `SequenceChunkedMLP`, and `Tiled VAE`).
> **UMA Unload Note**: On `DGX Spark`, upstream ComfyUI `mm.unload_all_models() -> .to("cpu")` is slow on large checkpoints (`clip_32b` `113.7–121.8s`, `wan_lo` `21.3–23.6s`); `v0.8.0` provides isolated subprocess workers so process exit reclaims host and CUDA allocations directly via the OS.

---

## 4. Heterogeneous Multi-GPU & Cross-Node Disaggregated Execution

| Topology | Model & Workload | Strategy | Status & Metrics |
| :--- | :--- | :--- | :--- |
| **Heterogeneous `10 GB + 24 GB*`** | `8.75G SVDQ` / `19.5G INT8` + `4.85G VAE` | Auto `stage_split` or `weighted_pp` (`[0,39)` / `[39,50)`) | Primary `7.22–11.51 GiB` / Aux `4.85 GiB`, **—** (PASS, `0.0 MiB` after release) |
| **Cross-Machine UMA Hub ↔ GPU RPC** | `uma_128g_disagg_hub.json` | Proxy-bypass (`bypass_proxy=True`) HTTP + safetensors RPC | Loopback `1.29 ms` overhead; WAN Tailscale link verified (`18.21 GiB` hub resident) |

> \* Measured under simulated VRAM cap; heterogeneous topologies skip symmetric collective sync to avoid straggler stalls.

---

## 5. Planned Support & Platform Boundaries

| Backend / Subsystem / Model | Status in `v0.8.0` | Scope & Notes |
| :--- | :---: | :--- |
| **CUDA (`sm_80+` / `sm_86` / `sm_89` / `sm_120` / `sm_121`)** | **Supported (Primary)** | Full E2E execution, `comfy_kitchen` live backend probing, CUDA OOM adaptive block backoff, and `comfy_aimdo` collaboration |
| **`LTX-2.5-22B`** (`Mixed-W6W4` / `INT8-ConvRot`) | **`16 GB` / `24 GB` / `48 GB` Verified** | `Mixed-W6W4` `1536×896×97f` 2-stage A+V E2E verified on `16 GB` (`111.42s`, VAE `8.63 GiB`); `INT8-ConvRot` verified on `24 GB` RTX 4090 D (Playbook `83.86s @ 20.32 GiB` and `keep=35/48` `17.65 GiB`) and `48 GB` (`20.29 GiB`, `3.47 it/s`) |
| **Non-CUDA (`ROCm` / `NPU` / `MPS` / `XPU`)** | **Unavailable (Roadmap)** | Standardized `DeviceRuntime` / `HostMemoryManager` / `KernelDispatcher` contracts only; live execution targets CUDA |
| **`UlyssesSP` (`SP=2`, physical 2× `48 GB`)** | **2-GPU NCCL Verified** | Exact parity (`max_abs_diff=0.0`, incl. non-divisible seq); non-P2P PCIe scaling: **`1.125×`** (`32k`), **`1.431×`** (`65k`), **`1.671×`** (`131k` tokens); `StageRPC` `cuda:1↔cuda:0` `0.0` diff |

---

## 6. `v0.9.0` Sparse Attention Addendum (`DiT only` · `832×480 · 124f · 20 steps`)

| GPU | Weight | SDPA Baseline | `Sol-Attn (tau=1.0)` | Peak VRAM | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `RTX 5060 Ti 16 GB` (`sm_120`) | `FL2VA NVFP4` | `249.89 s` | **`117.05 s`** (`2.13×`) | `13.11 GiB` | `dense_blocks=0–1`, `20.72 dB` PSNR |
| `RTX 4090 D 24 GB` (`sm_89`) | `FL2VA SVDQ` | `89.35 s` | **`42.82 s`** (`2.09×`) | `11.36 GiB` | `12.83 dB` PSNR (framing/trajectory drift) |
| `RTX 3080 20 GB` (`sm_86`, harness) | `FL2VA SVDQ` | `571.79 s` | **`106.35 s`** (`5.38×`) | `11.50 GiB` | Harness baseline |

Also verified: `FastH3-Omni` + `VSA2` on `RTX 5060 Ti` (`cu130`, `64.51 s`, `1.68×`) and 42-block pruned `FL2VA v2` on physical `10 GB CMP 90HX` (`8.97 GiB` DiT peak, unpinned streaming fallback).

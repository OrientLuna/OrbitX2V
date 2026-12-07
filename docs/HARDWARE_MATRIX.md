# OrbitX2V Hardware Compatibility & Benchmark Matrix

**English** | [简体中文](HARDWARE_MATRIX_zh.md)

This document records verified hardware measurements and target deployment presets across **Dense (`MiniMini-H3`)**, **Sparse MoE (`LingBot-30B`, `MAGI-2-114B`)**, and **Unified Memory (`SM_121` UMA)** workloads. Performance figures are grouped strictly by VRAM, host memory, compute capability, and memory architecture tier.

---

## 1. Consumer Discrete GPUs (`8–16 GB` VRAM + `≥32 GB` System RAM)

### 1.1 Physical `16 GB` Discrete GPU (`sm_120`, `15.48 GiB` CUDA / `16,311 MiB` NVML, Tight Host Memory `20 GiB` cgroup, `0` Swap)

| Model & Preset | Workload | Peak VRAM (`NVML`) | Host Memory / Runtime Note | Measured Speed & Quality |
| :--- | :--- | :---: | :--- | :--- |
| **`MiniMini-H3-Ref2VA v1.0`** (`minimini_h3_ref2va_svdq_16g.json`, auto reserve) | `1024×576 × 124f`, 20 steps (multi-image) | **`15.19 GiB`** (`11.73 / 11.29 / 14.66 GiB` alloc) | `comfy-kitchen>=0.2.42` (`w3a8_int8`); `0` swap (`20 GiB` cgroup safe, min `12.16 GiB` host free after page-cache guard) | **`633.4–638.0 s`** total (`Stage 1: 20.6–22.9 s / Stage 2: 577.9–585.2 s / Stage 3: 29.6–29.9 s`); with `--ref-audio` + `--stage1-vram-budget-gb 12.0`: `646.3 s` (`11.22 GiB` S1 alloc) |
| **`MiniMini-H3-FL2VA v1.0`** (SDPA baseline) | `1024×576 × 124f`, 20 steps | `15.50 GiB` (`14.99 GiB` alloc) | Non-resident stage isolation (`0` swap) | `598.3 s` total (`17.8 / 550.0 / 30.5 s`) |
| **`MiniMini-H3-FL2VA v1.0`** (`--step-cache-thresh 0.08`) | `1024×576 × 124f`, 20 steps (`7/20` skipped) | `15.50 GiB` (`14.95 GiB` alloc) | Zero extra VRAM | `436.4 s` total (`388.0 s` S2) → **`1.37×` E2E / `1.42×` Stage-2**, `32.34 dB` PSNR |
| **`MiniMini-H3-FL2VA v1.0`** (`--sage-fp8 --step-cache-thresh 0.08`) | `1024×576 × 124f`, 20 steps (`7/20` skipped) | `15.50 GiB` (`14.94 GiB` alloc) | Triton `sm_120` FP8 (`0` NaN, `0` extra NVML overhead) | **`371.4 s`** total (`322.9 s` S2) → **`1.61×` E2E / `1.70×` Stage-2**, `28.73 dB` PSNR |
| **`MiniMini-H3-FL2VA v1.0`** (+ `Fast 24L BF16 VAE`) | `1024×576 × 124f` / `1080p` Stage-3 decode | **`15.18 GiB`** (`-318 MiB`) | BF16 Fast 24L decode VAE | `576p` decode `35.6 s` (vs `31.0 s` Std FP16); `1080p` decode `29.6 s` (`8.32 GiB` alloc) |
| **`MiniMini-H3-Regen2K v1.0`** (ComfyUI `OrbitX2VLoadH3UNET`, `keep_gpu_blocks=32`, `aimdo` `is_dynamic=False`) | `1920×1088 × 124f`, Stage-2 `3 steps`, `mlp_chunk_size=16384` | **`12.68 GiB`** (`12.12 GiB` sampler / **`5.98 GiB`** `VAEDecode` CUDA) | Streamer cleanly releases before `VAEDecode` (`-5,254 MiB` CUDA / `-1,984 MiB` NVML vs prior); `0.009 GiB` after decode | **`743.7 s`** executor (`672.1 s` sampler, `46.2 s` decode) |
| **`sm_120` Linear Microbench** (`NVFP4` vs `w3a8_int8` vs `BF16`, R&D) | `(M=4k..32k, K=3072/7168, N=9216/14336)` | — | Pure GEMM vs online dynamic quant | `NVFP4` GEMM up to **`326.86 TFLOPS`** (`1.48×–1.72×` online vs `w3a8_int8`; `0.95×` tile cliff observed at `M=16384,K=7168,N=14336`) |
| **`LingBot-30B`** (`configs/lingbot_lossless_16g.json`, exact) | `832×480 × 73f`, 20 steps | `12.5 GiB` | `17.8 GiB` cgroup peak (`4.1 GiB` min free) | `685.5 s` denoise (`100%` lossless vs orig) |
| **`LingBot-30B`** (`configs/lingbot_fastcache_16g.json`, fast) | `832×480 × 73f`, 20 steps (`sage_fp8`) | `14.6 GiB` | `13.5 GiB` cgroup peak | **`284.3 s`** denoise (`1.62×` faster) |
| **`LingBot-30B`** (3-Shot Storyboard) | `832×480 × 219f` (`9.125 s`) | `13.7 GiB` | `17.5 GiB` cgroup peak | `554.0 s` / shot amortized (`44/120` skipped) |

> **Physical `16 GB` Host-RAM & ComfyUI UI Guidance**:
> - For multi-image `MiniMaxH3ReferenceToVideo` inside ComfyUI without `comfy_aimdo` DynamicVRAM enabled, start ComfyUI with `--reserve-vram 3.0`–`3.5` (or `--lowvram`); the `orbit-x2v` CLI sets Stage-1 headroom automatically.
> - The single-process two-UNET `Regen2K` UI workflow (`minimini_h3_regen2k_1080p_balanced.json`) holds Qwen3-VL + VAEs + both UNETs in one process and requires **`>32 GB` host RAM** (or swap); on `≤32 GB` / `20 GiB` cgroup setups, split Stage 1 (save latent) and Stage 2 into separate graphs or use `orbit-x2v dense` CLI.
> - `2K` (`2560×1440`) `keep_gpu_blocks=8` offloading `42` blocks builds `~7.5 GiB` `host_packed` alongside `orig_refs` and requires `≥24 GB` available host RAM (not constrained to `20 GiB` cgroup without swap).

### 1.2 Budget-Simulated `8–16 GB` Runs on `48 GB` Reference GPU (`--vram-budget-gb` / `FixedSlotBlockStreamer`)

Note: `--vram-budget-gb` tunes ComfyUI `reserve_vram` and `keep_gpu_blocks` to match `8G/12G/16G` VRAM allocations on test hardware; run `orbit-x2v probe --human` or `orbit-x2v probe --scan-dir <models_dir> --human` to inspect local hardware & checkpoints directly.

#### A. End-to-End Generation (`1024×576 × 124f` 20 steps `FL2VA`/`Ref2VA`; `1080p`/`2K` 3 steps `Regen2K`; `832×480` `LingBot-30B`)

| Model & Preset | Block / Stream Strategy | Peak VRAM | Host / Pinned RAM | Denoise Time | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`MiniMini-H3-FL2VA v1.0`** (`minimini_h3_fl2va_svdq_16g.json`) | All `50` blocks resident | **`12.10–12.16 GiB`** NVML | Standard load | `147.4–161.3 s` | `5–15%` single-stream delta vs `20 GiB` W4A8 (`keep=24`, `140–152 s`); 4 scenes verified |
| **`MiniMini-H3-Ref2VA v1.0`** (`minimini_h3_ref2va_svdq_16g.json`) | All `50` blocks resident | **`11.50–11.52 GiB`** NVML | Standard load | `144.3–153.9 s` | 33B multimodal base; ambient & English speech checked across 3 scenes |
| **`MiniMini-H3-Regen2K v1.0`** (`creative t=0.909`, `1080p`) | Streaming `keep=32` | **`12.92 GiB`** NVML | Host offloaded tail | `175.8 s` (+`9.7 s` decode) | Under `16 GiB` budget (`regen2k_benchmark_summary.json`) |
| **`MiniMini-H3-Regen2K v1.0`** (`balanced t=0.50` / `text_preserve t=0.30`, `1080p`) | All `50` blocks resident | **`18.07 GiB`** NVML | Resident | `176.0 s` (+`10.5 s` decode) | Keeps CJK/English signage crisp (`b2_hanzi_ablation_summary.json`) |
| **`MiniMini-H3-Regen2K v1.0`** (`2560×1440` `2K`) | Streaming `keep=8` / `window3 keep=36` | **`14.06 GiB`** / **`13.08 GiB`** | Host offloaded tail | `514.8 s` / `308.4 s` | `regen2k_benchmark_summary.json` |
| **`LingBot-30B`** (`lingbot_lossless_12g.json`) | Tiered async DMA (`exact`) | **`10.0 GiB`** NVML | `~12.3 GiB` pinned | `46.1 s` (`25f`) | `SSIM 0.968` |
| **`LingBot-30B`** (`lingbot_fastcache_16g.json`, `16G` budget) | Tiered DMA + StepCache (`fast`) | **`14.7 GiB`** NVML | `16.6 GiB` RSS | `108.4 s` (`73f`) | `20.2 GiB` peak under `30 GiB / 0 swap` cgroup |

#### B. `FixedSlotBlockStreamer` Single-Step Sweep (`MiniMini-H3-Ref2VA`, heavy RefVideo+Audio payload, `~10.8–11.0 s/step`)

| Weights | `keep_gpu_blocks` | Peak VRAM (`NVML`) | PyTorch Peak Alloc |
| :--- | :--- | :---: | :---: |
| **`MiniMini-H3-Ref2VA v1.0`** (`8.8 GiB` SVDQ) | `keep=50` (Resident) | `11.84 GiB` | `10.99 GiB` |
| **`MiniMini-H3-Ref2VA v1.0`** (`8.8 GiB` SVDQ) | `keep=0` (Full 2-slot ring) | **`3.89 GiB`** | `3.12 GiB` |
| **`Ref2VA W4A8 Control`** (`dense_h3_ref2va_*.json`) | `keep=50` / `20` / `0` | `14.70 GiB` / **`9.02 GiB`** / **`4.89 GiB`** | `13.92` / `8.22` / `4.14 GiB` |

#### C. Few-Step LoRA Compatibility Note (`lightx2v/Minimax-H3-Turbo-Fusion` `pruned lite_r32` & `SVDQuantBypassLinear` Runtime LoRA)

- Verified on a `48 GB` reference GPU against `ref2va_ctrl_w4a8.safetensors`: all `310/310` LoRA keys attach directly, achieving **`34.90 s`** warm 4-step (`4.35×` speedup vs 20-step teacher, `16.92 GiB`) and **`77.77 s`** warm 8-step (`1.95×`, `17.38 GiB`) with clear English dialogue and ambient preservation.
- Against `MiniMini-H3-* v1.0` SVDQuant checkpoints, stock ComfyUI `load_lora_for_models` matches `210/310` keys directly (`100` `qkv_proj`/`out_proj` layers wrapped in `SVDQuantBypassLinear` move `.weight` to `.base.weight`). `orbit_x2v.dense.loader` now includes `apply_lora_to_svdquant_model()` (plus fail-fast shape checks, `clear_svdquant_lora_adapters()`, and `_apply()` device tracking), verified to match **`312/312`** Diffusers/native keys zero-repack against real `SVDQuant` H3 weights + `open_h3_regenerate_2k_ic_lora`, and **`259/259`** keys on `Turbo-Fusion` 4-step LoRA (`82.0 s` 4-step sampling on `SM_121` UMA).

### 1.3 Physical VRAM-Capped & `cgroup v2` Hard-Cap Matrix (`8–24 GB` & Heterogeneous Dual-GPU)

Validated on physical `48 GB sm_89` reference GPUs under hard driver-level VRAM capacity locks and `systemd-run --user --scope -p MemoryMax=... -p MemorySwapMax=0` kernel cgroup ceilings, using parameters solved automatically by `orbit_x2v.plugins`:

| Physical Cap (Free VRAM / cgroup RAM) | Model & Task (`1024×576×124f`, 20 steps) | Plugin-Resolved Plan | Peak CUDA Alloc / Reserved | Peak cgroup RAM | Result / Latency |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`8 GB` VRAM / `16 GiB` RAM** (`7.62 GiB` cap) | `8.75 GiB SVDQ` 50-block forward | `discrete_block_stream` (`keep=15/50`, `chunk=16384`, `parallel=False`) | **`5.025 GiB`** / `5.080 GiB` | `8.43–16.0 GiB` (kernel reclaim, `0` OOM) | **PASS** (`0.0 MiB` after release) |
| **`12 GB` VRAM / `20 GiB` RAM** (`11.62 GiB` cap) | `9.29 GiB SVDQ` E2E MP4+Audio (`Fast 24L VAE`, `SageFP8`) | `discrete_block_stream` (`keep=37/50`, `chunk=16384`, `step_cache=0.0`) | **`11.436 GiB`** / `11.634 GiB` | `20.0 GiB` | **PASS** (`184.19 s` E2E, `24fps` + `32 kHz` audio) |
| **`16 GB` VRAM / `20 GiB` RAM** (`15.62 GiB` cap) | `9.29 GiB SVDQ` E2E MP4+Audio (`Fast 24L VAE`, `SageFP8 + StepCache`) | `discrete_resident_staged` (`keep=50/50`, `step_cache=0.08`, `7/20` skipped) | **`14.679 GiB`** / `14.908 GiB` | `20.0 GiB` | **PASS** (**`150.60 s`** E2E, `76.70 s` S2) |
| **`24 GB` VRAM / `32 GiB` RAM** (`23.62 GiB` cap) | `19.53 GiB INT8` Pruned E2E MP4+Audio (`Fast 24L VAE`, `SageFP8`) | `discrete_resident_staged` (`keep=50/50`, `chunk=16384`, **auto-gated `step_cache=0.0`**) | **`23.767 GiB`** / `23.880 GiB` | `25.570 GiB` | **PASS** (`180.27 s` E2E; `1.2 GiB` margin guard prevented OOM) |
| **Heterogeneous Dual-GPU (`10 GB` + `24 GB`, `32 GiB` RAM)** | `8.75 GiB SVDQ` + `4.85 GiB VideoVAE` (multi-GPU `cuda:1` ctx) | `multi_gpu_heterogeneous_stage_split` (`cuda:0` VAE, `cuda:1` DiT `keep=30..50`); switches to `weighted_pp` (`[0,39)` / `[39,50)`) for `19.53 GiB INT8` | Primary `7.22–11.51 GiB` / Aux `4.85 GiB` | `10.46–20.87 GiB` | **PASS** (`0.0 MiB` on both GPUs after release) |

---

## 2. Workstation Discrete GPUs (`24–48 GB` VRAM / Dual-GPU `PP=2` & `DP=2`, `sm_89`)

| Model & Setup | Resolution & Audio | GPU Peak Alloc (`VRAM`) | Host Pinned RAM | Speed |
| :--- | :--- | :---: | :---: | :--- |
| **`MAGI-2-114B NVFP4`** · Single `24G` Probe (`magi2_single_24g_272p_lossless.json`)* | `448×256` A+V | `20.0 GiB` | `52.9 GiB` | `10.3 s/step` |
| **`MAGI-2-114B NVFP4`** · Single `48G` Lossless (`magi2_single_48g_lossless.json`) | `896×512` (`125f`) A+V | `46.5 GiB` | `37.2 GiB` | `43.9 s/step` (`p1` deferred DMA) / `55.4 s/step` (`s1`) |
| **`MAGI-2-114B NVFP4`** · Single `48G` StepCache (`magi2_single_48g_stepcache.json`) | `896×512` (`125f`) A+V | `43.3 GiB` | `37.2 GiB` | **`29.8 s/step` (`1.86×` vs `s1`)**, `24.84 dB / SSIM 0.976` |
| **`MAGI-2-114B NVFP4`** · Single `48G` Pruned-60% (`magi2_single_48g_pruned60_stepcache.json`) | `896×512` (`125f`) A+V | `43.5 GiB` | **`13.0 GiB` (-65%)** | `29.9 s/step` (`1.85×`) |
| **`MAGI-2-114B NVFP4`** · Dual `48G PP=2` StepCache (`magi2_dual_pp2_48g_stepcache.json`) | `896×512` (`125f`) A+V | `43.2 / 33.9 GiB` | `10.0 GiB` (`5.7 + 4.4`) | **`23.0 s/step` (`2.41×`)** vs `90.2 GiB` `96G` ref |
| **`SharedWeightInferencePool`** (`33B` H3 base, `K=2` streams on `48G`) | Concurrent DiT forward | `-43%` vs serial duplicate | Shared read-only | Functional multi-stream parity verified (`1.007×` on SM-saturated single GPU) |
| **`MiniMini-H3-FL2VA` End-to-End** (`1× 48G`, `v0.4.0` baseline) | `1024×576 × 124f` A+V (20 steps) | `19.53 GiB` | Stage-isolated reload | `174.94 s` (`20.58 videos/hr`) |
| **`MiniMini-H3-FL2VA` End-to-End** (`1× 48G` Optimized Resident) | `resident` + Fast 24L VAE + Zero-Copy SageFP8 + StepCache(`0.08`) | `35.71 GiB` | Resident zero-reload | **`80.10 s`** (`44.95 videos/hr`, **`2.184×`** vs `v0.4.0`) |
| **`MiniMini-H3-FL2VA` End-to-End** (`2× 48G DP=2`, `MultiGPUDenseWorkerPool`) | 4 distinct `1024×576×124f` A+V jobs (`160.64 s` wall) | `35.71 / 35.70 GiB` | Resident per-GPU (optional CPU affinity) | **`89.64 videos/hr`** (`3.088 fps`, **`1.994×`** DP scaling, **`4.356×`** vs `v0.4.0`) |

*\*Notes: `MAGI-2` `24G / 272p` (`448×256`) is a VRAM boundary probe only (practical `114B` A+V generation starts at `48 GB` `540p`). Single/dual `48 GB` `MiniMini-H3-FL2VA` throughput runs use warm OS page-cache steady-state timing (excluding one-time cold disk reads); `SageFP8 + StepCache(0.08)` targets maximum throughput, whereas `StepCache(0.08)` alone preserves higher pixel-trajectory fidelity (~`1.5×` DiT speedup).*

---

## 3. Unified Memory Architecture (`SM_121` UMA, `121.63 GiB` Shared Memory)

`orbit_x2v.uma` automatically detects integrated/unified memory and activates **`uma_resident`** (offloading off, `pin_memory=False`, `reserve_vram=0.0`, `install_uma_mem_info_patch` + `--highvram`, `SequenceChunkedMLP` & `Tiled VAE` disabled).

| Verified Benchmark | Workload / Preset / Module | Measured Result |
| :--- | :--- | :--- |
| **`uma_resident` Full Residency** | `configs/uma_spark_h3_nvfp4_resident.json` verbatim (`resident=True`, `sage_fp8=True`, `step_cache=0.08`, `Fast 24L VAE`) + cross-run cache | `9.29 GiB` FL2VA cold load **`6.842 s → 1.197 s` (`5.716×`)**, **`-12.407 GiB`** RSS; warm Stage-1 **`49×`**; preset verbatim **`357.32 s`** (`0` swap, `0` major page faults); ComfyUI default `DynamicVRAM` (`NORMAL_VRAM`) **`276.95 s`** (`FL2VA` accel), `414.29 s` (forced `keep=32`), `483.32 s` (`Ref2VA`) |
| **`LingBot-30B` Zero-Swap Resident** | `configs/uma_spark_moe_zero_swap_cache.json` (`prompts.json[0]`) | All `6,144` experts resident (`0` DMA / `0` swap); FastCache completes `25f` in **`204.19 s`** (`14/40` skipped) |
| **`Turbo-Fusion` 4-Step LoRA** | `ref2va_ctrl_w4a8` + `Turbo-Fusion 4-step` (`1024×576×124f`) | **`259/259`** LoRA keys attached cleanly; **4-step sampling in `82.0 s`** (`352.05 s` total incl. encode/decode) |
| **`576p` FL2VA Matrix** (`124f`, 20 steps, `seq_len=22,967`) | Baseline SDPA (`520.7 s` E2E / `422.2 s` S2) vs `StepCache(0.08)` vs `SageFP8` vs **`SageFP8 + StepCache(0.08) + Fast 24L VAE`** | `StepCache(0.08)`: `339.6 s` (`1.533×` E2E / `1.585×` S2, `30.25 dB`); `SageFP8`: `423.5 s` (`1.229×` / `1.121×`, `27.47 dB`); **Stacked + Fast 24L: `283.18 s` E2E / `251.63 s` S2 (`1.839×` E2E, `28.01 dB`, `MR=0.953`)** |
| **Untiled `1080p` Regen2K** (`seq_len=75,946`, 3 steps, Fast 24L untiled) | Baseline SDPA vs warm **`SageFP8`** (with `S_bucket` Triton autotune) | Baseline `398.91 s` (`373.21 s` refine, `20.4 GiB` alloc) → warm `SageFP8`: **`369.83 s` (`339.09 s` refine, `1.101×`, `30.54 dB`, `21.2 GiB` alloc)**; isolated Attention `1.208×–1.231×` |
| **Untiled Native `2K` (`2560×1440`) Regen2K** (`seq_len=133,666`, 3 steps, Fast 24L untiled) | Baseline SDPA vs warm **`SageFP8`** (crisp `居酒屋 / RAMEN / ラーメン` signage) | Baseline `1075.99 s` (`1019.51 s` refine, `26.8 GiB` alloc) → warm `SageFP8`: **`982.05 s` (`925.87 s` refine, `1.101×`, `30.64 dB`, `28.2 GiB` alloc)**; isolated Attention `1.201×–1.221×`, `S_bucket` eliminates `59–187 s` recompilation stalls |
| **`StageRPCServer` + Proxy-Bypass Client** | `configs/uma_spark_disagg_hub.json` (loopback & Tailscale mesh) | Loopback `qwen3vl_encode` P50 **`1502 ms`** (`1.29 ms` wire overhead); Tailscale direct RPC with `bypass_proxy=True`: `qwen3vl_encode` `1344.7 ms`, `fast_vae_decode` `6862.7 ms` (`31.63 MB/s`, `18.21 GiB` hub resident) |
| **Blackwell `SM_121` NVFP4 Hybrid Edge** *(R&D)* | Experimental `nvfp4_hybrid_edge_w4a8` | **`300.4–301.4 s`** vs `362.0–364.7 s` W4A8 (`1.20–1.21×`, `14.84 GiB`), sharp Hanzi, retained for future Blackwell distilled release |

---

## 4. Target Presets & Experimental Scope

### Target Hardware Presets by Tier

| Target Tier | Recommended Preset / Flags | Expected Behavior |
| :--- | :--- | :--- |
| **`16 GB` Consumer Discrete GPUs** | `minimini_h3_fl2va_svdq_16g.json` (`keep_gpu_blocks: "auto"`) | All 50 FL2VA blocks resident on GPU; verify plan via `orbit-x2v probe --human` |
| **`12 GB` Consumer Discrete GPUs** | `minimini_h3_fl2va_svdq_16g.json --vram-budget-gb 12.0` or `lingbot_lossless_12g.json` | Auto-resolves `keep_gpu_blocks=20` with 2-slot `FixedSlotBlockStreamer` (`dense_h3_ref2va_12g.json` peaked at `9.02 GiB`) |
| **`8 GB` Entry Discrete GPUs** | `minimini_h3_fl2va_svdq_16g.json --vram-budget-gb 8.0` | Auto-resolves `keep_gpu_blocks=0` full streaming (`dense_h3_ref2va_8g.json` peaked at `4.89 GiB`) |
| **`32–48 GB+` Workstation GPUs** | `minimini_h3_*_svdq_16g.json --resident --sage-fp8 --step-cache-thresh 0.08` + `orbit-x2v topology` | Full resident pipeline + `SharedWeightInferencePool` / `MultiGPUDenseWorkerPool` multi-GPU concurrency |

### Experimental Module Status

| Module | Location | Verified | Pending |
| :--- | :--- | :--- | :--- |
| **`Wan22DualExpertAdapter`** | `orbit_x2v/adapters/wan22.py` | CPU boundary switching (`max_abs_diff = 0.0`) & config presets (`wan22_a14b_*.json`) | End-to-end 14B weight CLI wiring & timing (`orbit-x2v run` guards against direct invocation) |
| **`UlyssesSP` (`SP=2/4`)** | `orbit_x2v/parallel/ulysses.py` | Single-process All-to-All SDPA functional parity on arbitrary sequence lengths (`test_engine_core.py`) | Multi-node physical NVLink/PCIe All-to-All wall-clock scaling |

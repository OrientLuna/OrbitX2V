# OrbitX2V Model & Hardware Support Matrix

**English** | [简体中文](HARDWARE_MATRIX_zh.md)

This matrix summarizes supported model workloads, verified measurements, recommended presets, and operational notes grouped by GPU VRAM and host memory topology.

---

## 1. Consumer Discrete GPUs (`8–16 GB` VRAM)

### 16 GB Discrete GPUs

| Model & Preset | Workload | Peak VRAM | Host Memory | Measured Latency & Notes |
| :--- | :--- | :---: | :---: | :--- |
| **`MiniMini-H3-Ref2VA v1.0`** (`minimini_h3_ref2va_svdq_16g.json`) | `1024×576 × 124f`, 20 steps (multi-image) | **`15.19 GiB`** | Zero swap (`12.16 GiB` min free) | **`633.4–638.0 s`** E2E (`646.3 s` with `--ref-audio`) |
| **`MiniMini-H3-FL2VA v1.0`** (SDPA baseline) | `1024×576 × 124f`, 20 steps | `15.50 GiB` | Stage-isolated (`0` swap) | `598.3 s` E2E |
| **`MiniMini-H3-FL2VA v1.0`** (`--step-cache-thresh 0.08`) | `1024×576 × 124f`, 20 steps (`7/20` skipped) | `15.50 GiB` | Zero extra RAM | `436.4 s` (**`1.37×`** E2E, `32.34 dB` PSNR) |
| **`MiniMini-H3-FL2VA v1.0`** (`--sage-fp8 --step-cache-thresh 0.08`) | `1024×576 × 124f`, 20 steps (`7/20` skipped) | `15.50 GiB` | `0` NaN, `0` extra growth | **`371.4 s`** (**`1.61×`** E2E / `1.70×` Stage-2) |
| **`MiniMini-H3-FL2VA v1.0`** (+ `Fast 24L BF16 VAE`) | `1024×576` / `1080p` decode | **`15.18 GiB`** | BF16 Fast 24L VAE | `576p` decode `35.6 s`; `1080p` decode `29.6 s` |
| **`MiniMini-H3-Regen2K v1.0`** (ComfyUI `keep_gpu_blocks=32`) | `1920×1088 × 124f`, 3 steps | **`12.68 GiB`** | Frees cache before decode | **`743.7 s`** (`VAEDecode` CUDA peak **`5.98 GiB`**) |
| **`LingBot-30B`** (`lingbot_lossless_16g.json`) | `832×480 × 73f`, 20 steps | `12.5 GiB` | `17.8 GiB` | `685.5 s` denoise (`100%` lossless) |
| **`LingBot-30B`** (`lingbot_fastcache_16g.json`) | `832×480 × 73f`, 20 steps (`sage_fp8`) | `14.6 GiB` | `13.5 GiB` | **`284.3 s`** denoise (**`1.62×`** faster) |
| **`LingBot-30B`** (3-Shot Storyboard) | `832×480 × 219f` | `13.7 GiB` | `17.5 GiB` | `554.0 s` / shot amortized (`44/120` skipped) |

> **Notes**:
> - Physical `16 GB` benchmarks were measured on `sm_120` (`15.48 GiB` CUDA visible) under a strict `20 GiB` `cgroup v2` limit with `0` swap.
> - `MiniMini-H3-Ref2VA` requires a `w3a8_int8`-capable ComfyUI release and `comfy-kitchen>=0.2.42`. Without `comfy_aimdo` DynamicVRAM enabled on `16 GB` GPUs, start ComfyUI with `--reserve-vram 3.0`–`3.5` for multi-image `MiniMaxH3ReferenceToVideo`.
> - The single-process two-UNET `Regen2K` UI workflow (`minimini_h3_regen2k_1080p_balanced.json`) needs **`>32 GB` host RAM**; on `≤32 GB` hosts, split Stage 1 (save latent) and Stage 2 or use the staged `orbit-x2v dense` CLI.

### 8–12 GB Discrete GPUs & Streaming Tiers

| VRAM Tier | Model & Workload | Strategy | Peak VRAM | Host Memory | Result / Latency |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`12 GB` GPU** | `MiniMini-H3` SVDQ (`1024×576×124f`, 20 steps) | Streaming `keep=37/50`, `SageFP8` | **`11.44 GiB`** | `20.0 GiB` | **`184.19 s`** E2E MP4+Audio (PASS) |
| **`12 GB` GPU** | `Ref2VA W4A8 Control` (`keep=20`) | 2-slot async streaming | **`9.02 GiB`** | Offloaded tail | `~10.8–11.0 s/step` (PASS) |
| **`12 GB` GPU** | `LingBot-30B` (`lingbot_lossless_12g.json`) | Tiered async DMA (`exact`) | **`10.0 GiB`** | `~12.3 GiB` | `46.1 s` (`25f`, `SSIM 0.968`) |
| **`8 GB` GPU** | `MiniMini-H3` SVDQ (50-block forward) | Streaming `keep=15/50`, `chunk=16384` | **`5.03 GiB`** | `8.4–16.0 GiB` | **PASS** (`0` OOM, `0.0 MiB` after release) |
| **`8 GB` GPU** | `MiniMini-H3-Ref2VA` / `W4A8` (`keep=0`) | Full 2-slot ring | **`3.89 GiB`** / `4.89 GiB` | Full streaming | Verified **PASS** |

> **Notes**:
> - Covers hard driver-capped VRAM tests (paired with `20 GiB / 16 GiB` zero-swap `cgroup v2` limits) and `--vram-budget-gb` tier simulations; run `orbit-x2v probe --human` to generate tailored parameters for your host.
> - Native `2K` (`2560×1440`) `MiniMini-H3-Regen2K` streaming peaks at **`14.06 GiB`** VRAM (`keep=8`) or `13.08 GiB` (`window3 keep=36`), and recommends **`≥24 GB` available host RAM** for packed offloaded blocks.
> - **LoRA Compatibility**: `apply_lora_to_svdquant_model()` supports zero-repack dynamic LoRA patching onto `SVDQuantBypassLinear` layers (**`312/312`** key match on real SVDQuant weights + `open_h3_regenerate_2k_ic_lora`).

---

## 2. Workstation GPUs (`24–48 GB` Single & Multi-GPU)

| GPU Setup | Model & Preset | Workload | Peak VRAM | Host / Pinned RAM | Latency & Throughput |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`24 GB` Single** | Official `MiniMax-H3` `19.5G INT8` (auto-gated StepCache) | `1024×576 × 124f`, 20 steps | **`23.77 GiB`** | `25.57 GiB` | **`180.27 s`** E2E MP4+Audio (PASS) |
| **`48 GB` Single** | `MiniMini-H3-FL2VA` (Resident + `SageFP8 + StepCache + Fast 24L`) | `1024×576 × 124f`, 20 steps | `35.71 GiB` | Resident zero-reload | **`80.10 s`** (`44.95 videos/hr`, `2.18×` vs `v0.4.0`) |
| **`2× 48 GB` (`DP=2`)** | `MiniMini-H3-FL2VA` (`MultiGPUDenseWorkerPool`) | 4× `1024×576 × 124f` jobs | `35.71 / 35.70 GiB` | Per-GPU resident | **`89.64 videos/hr`** (`160.64 s` wall, **`4.36×`**) |
| **`48 GB` Single** | `MAGI-2-114B NVFP4` (`magi2_single_48g_lossless.json`) | `896×512 × 125f` A+V | `46.5 GiB` | `37.2 GiB` | `43.9 s/step` (lossless) |
| **`48 GB` Single** | `MAGI-2-114B NVFP4` (`magi2_single_48g_stepcache.json`) | `896×512 × 125f` A+V | `43.3 GiB` | `37.2 GiB` | **`29.8 s/step`** (`1.86×`, `SSIM 0.976`) |
| **`48 GB` Single** | `MAGI-2-114B NVFP4` (60% pruned `pruned60_stepcache`) | `896×512 × 125f` A+V | `43.5 GiB` | **`13.0 GiB`** (-65%) | `29.9 s/step` |
| **`2× 48 GB` (`PP=2`)** | `MAGI-2-114B NVFP4` (`magi2_dual_pp2_48g_stepcache.json`) | `896×512 × 125f` A+V | `43.2 / 33.9 GiB` | `10.0 GiB` | **`23.0 s/step`** (`2.41×` vs `96G` baseline) |

> **Notes**:
> - `24 GB` results ran on `sm_89` under a `32 GiB` zero-swap `cgroup v2` cap, where the planner auto-gates `step_cache=0.0` (`1.2 GiB` margin guard) to prevent OOM.
> - Single/dual `48 GB` `MiniMini-H3-FL2VA` throughput figures reflect warm OS page-cache steady-state timing; use `StepCache(0.08)` alone (~`1.5×` DiT speedup) when maximum pixel fidelity is preferred over peak throughput.
> - On `24 GB`, `MAGI-2-114B` only supports low-resolution boundary probing (`448×256`, `10.3 s/step`); practical `540p` generation starts at `48 GB`.

---

## 3. Unified Memory Platforms (`128 GB+` UMA)

| Model & Configuration | Workload | Measured Result |
| :--- | :--- | :--- |
| **`MiniMini-H3-FL2VA`** (`uma_128g_h3_nvfp4_resident.json` / ComfyUI) | `1024×576 × 124f`, 20 steps | CLI preset **`357.32 s`** (`0` swap); Stacked + Fast 24L **`283.18 s` (`1.84×`)**; ComfyUI DynamicVRAM **`276.95 s`**; `49×` warm Stage-1 |
| **`MiniMini-H3-Ref2VA`** + **`Turbo-Fusion` 4-Step LoRA** | `1024×576 × 124f`, 4 steps | **`259/259`** LoRA keys attached; **4-step sampling in `82.0 s`** (`352.05 s` E2E); standard `Ref2VA` `483.32 s` |
| **`MiniMini-H3-Regen2K`** (Untiled `1080p` / Native `2K`) | `1080p` / `2560×1440`, 3 steps | Warm `SageFP8`: **`369.83 s`** (`1080p`) & **`982.05 s`** (native `2K`), **`1.10×`** E2E vs SDPA (`1.20–1.23×` Attn) with crisp CJK signage |
| **`LingBot-30B`** (`uma_128g_moe_zero_swap_cache.json`) | `832×480 × 25f` | `6,144/6,144` experts zero-swap resident; completes in **`204.19 s`** |

> **Notes**: Measured on `SM_121` (`121.63 GiB` shared memory); `orbit_x2v.uma` automatically enables `uma_resident` clamped to effective host RAM and `cgroup v2` headroom (disabling block offloading, pinned copies, `SequenceChunkedMLP`, and `Tiled VAE`).

---

## 4. Heterogeneous Multi-GPU & Cross-Node Disaggregated Execution

| Topology | Model & Workload | Strategy | Measured Result |
| :--- | :--- | :--- | :--- |
| **Heterogeneous `10 GB + 24 GB` (`32 GiB` RAM)** | `8.75G SVDQ` / `19.5G INT8` + `4.85G VAE` | Auto `stage_split` (`cuda:0` VAE, `cuda:1` DiT) or `weighted_pp` (`[0,39)` / `[39,50)`) | Primary `7.22–11.51 GiB` / Aux `4.85 GiB`, **PASS** (`0.0 MiB` after release) |
| **Cross-Machine UMA Hub ↔ GPU RPC (Tailscale)** | `uma_128g_disagg_hub.json` | Proxy-bypass (`bypass_proxy=True`) HTTP + safetensors RPC | Loopback `1.29 ms` overhead; WAN `qwen3vl_encode` **`1344.7 ms`**, `fast_vae_decode` **`6862.7 ms`** |

> **Notes**: Heterogeneous GPU topologies skip symmetric collective sync to eliminate straggler stalls and isolate `torch.cuda.device` contexts per card.

---

## 5. Target Presets & Experimental Scope

### Recommended Presets by Tier

| Target Tier | Recommended Preset / Flags | Expected Behavior |
| :--- | :--- | :--- |
| **`16 GB` Discrete GPU** | `minimini_h3_fl2va_svdq_16g.json` (`keep_gpu_blocks: "auto"`) | All 50 FL2VA blocks resident; verify via `orbit-x2v probe --human` |
| **`12 GB` Discrete GPU** | `minimini_h3_fl2va_svdq_16g.json --vram-budget-gb 12.0` or `lingbot_lossless_12g.json` | Auto-resolves `keep_gpu_blocks=20` dual-slot streaming |
| **`8 GB` Entry GPU** | `minimini_h3_fl2va_svdq_16g.json --vram-budget-gb 8.0` | Auto-resolves `keep_gpu_blocks=0` full block streaming |
| **`32–48 GB+` Workstation** | `minimini_h3_*_svdq_16g.json --resident --sage-fp8 --step-cache-thresh 0.08` | Full resident pipeline + multi-GPU scaling |

### Experimental Modules

| Module | Location | Verified | Pending |
| :--- | :--- | :--- | :--- |
| **`Wan22DualExpertAdapter`** | `orbit_x2v/adapters/wan22.py` | CPU boundary switching & presets (`wan22_a14b_*.json`) | End-to-end 14B CLI wiring & timing |
| **`UlyssesSP` (`SP=2/4`)** | `orbit_x2v/parallel/ulysses.py` | Single-process All-to-All SDPA numeric parity | Physical multi-node NVLink/PCIe scaling |

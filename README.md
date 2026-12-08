# OrbitX2V (`orbit-x2v`) · `v0.4.3`

**English** | [简体中文](README_zh.md)

> Video and audio-video diffusion inference engine built for consumer GPUs, desktop workstations, high-memory unified systems, and homogeneous / heterogeneous multi-GPU deployments.

- **Plugin-Based Hardware Probing & Analytical Pre-Flight Recommender (`orbit-x2v probe`)**: Vendor-agnostic `AcceleratorProbePlugin` (`cuda`, `rocm`, `mps`, `cpu` probes + `DeviceRuntime`/`HostMemoryManager`/`KernelDispatcher`/`CommBackend` contracts) classifies `single_discrete`, `single_uma`, `multi_homogeneous`, and `multi_heterogeneous` topologies, clamps UMA feasibility by live effective memory & cgroup headroom, and scans checkpoint directories via `O(header)` structural `ModelFamilyPlugin` / `LoRAMapperPlugin` inspection with **zero checkpoint filename or SHA256 hardcoding** (note: probe/planning support ROCm/MPS/CPU, while end-to-end non-CUDA generation kernels are targeted for `v0.5.0`).
- **Co-Designed Compression, Community Ecosystem & HDD Protection**: Combines engine co-designed `MiniMini-H3` (`W3A8/W4A8 + SVDQuant`) weights and zero-unpack Triton `UINT4`/`NVFP4` kernels with structural detection & loader guards for community H3 derivatives (`MiniMax-H3-Image`, `P-H3`, `INT8 ConvRot`, `16G-HiFi`, `Sulphur`) plus named planning profiles & explicit Comfy loader path overrides (`H3-VAE-MT` via `--video-vae-path`, `Qwen3.5-9B TE-PK` via `--clip-path` / `--te-profile`), alongside automatic rotational HDD detection (`detect_storage_kind()`) constraining spinning disks to sequential loading.
- **Zero-Swap Streaming, `aimdo` Coexistence & Strict Three-Stage Isolation**: Prefetches cold blocks/experts via 4 KiB pinned rings (stacking `DenseStepCache` with `FixedSlotBlockStreamer`), enforces strict 3-stage isolation in `orbit-x2v run` (releasing `text_encoder` + OS page cache before Stage 2 and lazily loading VAE in Stage 3 for tight `20–32 GiB` host RAM), and safely discards runner-owned ComfyUI models without slow UMA `.to("cpu")` spills.
- **Multi-GPU & Unified-Memory Throughput Stack + Full LoRA Support**: Zero-copy `SageFP8` (`S_bucket` autotune) + `StepCache` + `Fast 24L VAE` deliver **`1.61×` E2E (`1.70×` Stage-2)** on `16 GB sm_120`, **`1.84×` E2E** at `576p` (`357.32 s` preset / **`276.95 s`** ComfyUI DynamicVRAM) and untiled `1080p`/`2K` under `128 GB` `SM_121` UMA, **`89.64 videos/hr` (`4.36×`)** on dual `48 GB` workstation GPUs, thread-safe secondary-GPU `cuda:1..N` context binding for Stage-Split / Weighted-PP heterogeneous clusters, and **`312/312`** zero-repack runtime LoRA support on `SVDQuantBypassLinear` (including `82.0 s` 4-step `Turbo-Fusion` sampling).

---

## Supported Models

OrbitX2V inspects tensor structure and metadata dynamically (`ModelFamilyPlugin`), supporting official upstream checkpoints, arbitrarily renamed community fine-tunes / LoRAs, and engine co-designed derivative checkpoints:

| Architecture Family | Representative Checkpoints & Compatibility | Supported Tasks | Entry Point |
| :--- | :--- | :--- | :--- |
| **`MiniMax-H3` Family** *(Dense Audio-Video & Image)* | **Co-designed derivatives** (HF + ModelScope): **`MiniMini-H3-FL2VA`**, **`MiniMini-H3-Ref2VA`**, **`MiniMini-H3-Regen2K`** (E2E verified on CUDA `8–48 GB` & `128 GB` UMA)<br>**Official & Community Ecosystem**: official `MiniMax-H3` (`FL2VA` / `Ref2VA` INT8, E2E verified), `MiniMax-H3-Image` / `P-H3` (`--task image --is-ph3`), `H3-VAE-MT` (`--video-vae-path`), `Qwen3.5-9B TE-PK` (`--clip-path`), `Open-H3-Regenerate-2K`, `Turbo-Fusion` LoRAs (E2E verified); community `INT8 ConvRot` / `16G-HiFi` (`adaln_curve_grid`) / `Sulphur` asymmetric W4A8 *(header detection + loader guards validated; end-to-end generation requires matching ComfyUI operators)* | T2V / I2V / First-Last-Frame, Multi-Image & Audio Reference, Image / P-H3 PNG generation (`--task image`), 1080p/2K Stage-2 Refinement (`--regen-profile`), 32 kHz stereo audio | `orbit-x2v dense` · [`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VLoadH3UNET`) |
| **`LingBot-Video-MoE` Family** *(Sparse Video MoE)* | `WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static` and same-architecture MoE fine-tunes / merged LoRAs | Text-to-Video & continuous multi-shot generation (`832×480`, up to `219f`) | `orbit-x2v run` · [`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VLingBotLoader`) |
| **`MAGI-2` Family** *(Audio-Video MoE)* | `MAGI-2-preview` (`NVFP4`) and same-architecture audio-video MoE checkpoints | Single-GPU and dual-GPU `540p` synchronized audio-video generation (`125f`) | `Magi2MoEAdapter`, `orbit-x2v magi2-plan` · [`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VMagi2Planner`) |
| **`Wan2.2` / `GenericDiT`** *(Experimental & Third-Party)* | Dual High/Low-Noise Expert checkpoints (`configs/wan22_a14b_*.json`) & fallback `GenericDiTFamilyPlugin` / `GenericNativeLoRAMapper` | Timestep-boundary single-expert switching & structural hardware/VRAM fit probing | Python API (`Wan22DualExpertAdapter`) & `orbit-x2v probe` |

---

## Supported Hardware Types

| Hardware Class | Recommended Models & Measured Performance Highlights |
| :--- | :--- |
| **Consumer Discrete GPUs (`8–16 GB` VRAM + `16–32 GB` RAM)** | **Co-designed `MiniMini-H3` (`FL2VA` / `Ref2VA` / `Regen2K`)** (`12 GB / 20 GiB` cgroup verified `1024×576` E2E MP4 in `184.19 s` at `11.44 GiB` CUDA; `16 GB / 20 GiB` cgroup **`150.60 s`** E2E with `SageFP8 + StepCache`; `1080p` Stage-2 `keep=32` under `aimdo` at **`12.68 GiB`** NVML; scales down to `8 GB VRAM / 16 GiB RAM`) and **`LingBot-Video-MoE`** (`480p` single & 3-shot) |
| **Workstation Single / Multi-GPU (`24–48 GB+` VRAM)** | **Official `MiniMax-H3`** (`19.5 GiB` `INT8` verified on `24 GB / 32 GiB` in `180.27 s` with auto StepCache headroom gate), full-resident **`MiniMini-H3`** (`1080p/2K`, `80.1 s/video` single-GPU, **`89.64 videos/hr` `4.36×`** dual-GPU `DP=2`), **`LingBot-Video-MoE`**, and **`MAGI-2`** (`48 GB`, `23–30 s/step`) |
| **Unified-Memory Systems (`128 GB+` Shared Memory)** | Zero-reload full-resident **`MiniMax-H3` / `MiniMini-H3`** (`49×` warm Stage-1 speedup; `configs/uma_128g_h3_nvfp4_resident.json` `357.32 s` zero-swap, ComfyUI DynamicVRAM **`276.95 s`** FL2VA; untiled `1080p` & native `2K` Regen2K **`1.10×` E2E / `1.20–1.23×` Attn**) and zero-swap **`LingBot-Video-MoE`** (`204.19 s`, `6,144/6,144` experts resident) |
| **Heterogeneous Multi-GPU & Multi-Machine Clusters** | Asymmetric VRAM/compute GPUs automatically choose **Stage-Split** (auxiliary card holds encoder/VAE, primary `cuda:1..N` executes DiT with isolated CUDA device context) or capacity/compute **Weighted Pipeline Parallel**, paired with proxy-bypass `StageRPCServer` / `StageRPCClient` across LAN |

For exact measurements, per-GPU VRAM/RAM budgets, and plugin internals, see [`docs/HARDWARE_MATRIX.md`](docs/HARDWARE_MATRIX.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Quick Start

```bash
# Install core engine (+ optional dense or lingbot dependencies; Ref2VA `w3a8_int8` requires `comfy-kitchen>=0.2.42` + ComfyUI supporting `w3a8_int8`)
pip install -e ".[dense]"
# Or with full LingBot Triton stack + required SDNQ runtime:
# pip install -e ".[lingbot]" && pip install git+https://github.com/Disty0/sdnq.git

# 1. Probe hardware plugins, topology (single/homogeneous/heterogeneous/UMA), and OOM-safe recommendations
orbit-x2v probe --human
# Scan a directory of arbitrarily named .safetensors weights (pass --te-profile qwen35_9b_te_pk for H3-Image compact TE):
orbit-x2v probe --scan-dir /path/to/models/minimax-h3 --human
# Run verification checks (`pytest` from a source checkout, or packaged 5-check `_selftest` when installed via wheel):
orbit-x2v probe --backend cpu --run-tests --human

# 2. Run Dense MiniMini-H3 / MiniMax-H3 checkpoints (FL2VA / Ref2VA / Regen2K / Image)
orbit-x2v dense \
  --preset configs/minimini_h3_fl2va_svdq_16g.json \
  --models-dir /path/to/models/minimax-h3 \
  --comfyui-root /path/to/ComfyUI \
  --first-frame keyframe.png \
  --prompt "Steady medium cinematic shot inside a dimly lit blacksmith forge." \
  --output outputs/fl2va_out.mp4

# Image / P-H3 generation + custom TE-PK / image VAE paths (image suffix required; P-H3 requires its Qwen3-VL-4B TE + matching VAE):
# orbit-x2v dense --unet minimax_h3_image.safetensors --task image --clip-path qwen35_9b_te_pk.safetensors --video-vae-path minimax_h3_image_vae_fp16.safetensors --ref-image ref.png --prompt "..." --output outputs/h3_image.png
# orbit-x2v dense --unet p_h3_image.safetensors --task image --is-ph3 --clip-path qwen3vl_4b_ph3_image_te.safetensors --video-vae-path p_h3_image_vae_fp16.safetensors --ref-image ref.png --prompt "..." --output outputs/ph3_image.png
# Custom H3-VAE-MT override on FL2VA (standard encode+decode) and Regen2K sigma schedule (--regen-profile balanced|text_preserve|creative|none):
# orbit-x2v dense --preset configs/minimini_h3_fl2va_svdq_16g.json --video-vae-path h3_vae_mt.safetensors --first-frame keyframe.png --prompt "..." --output outputs/fl2va_mt_out.mp4
# orbit-x2v dense --preset configs/minimini_h3_regen2k_svdq_16g.json --regen-profile balanced --prompt "..." --output outputs/regen2k_out.mp4
# Native Ref2VA CLI (maps repeatable --ref-image to <Picture 1..N> and --ref-audio to <Audio 1..N>):
# orbit-x2v dense --preset configs/minimini_h3_ref2va_svdq_16g.json --models-dir /path/to/models/minimax-h3 --comfyui-root /path/to/ComfyUI --ref-image char.png --ref-image scene.png --prompt "<Picture 1> enters <Picture 2>..." --output outputs/ref2va_out.mp4

# 3. Run LingBot-Video-MoE (strict 3-stage host-RAM isolation in CLI; ComfyUI node retains VAE/encoder for fast re-runs)
orbit-x2v run --preset configs/lingbot_fastcache_16g.json --prompt-file prompt.json --output outputs/lingbot_out.mp4

# 4. List presets + entry-point routes, or run CPU capacity & cluster topology planners (`uma_spark_*` renamed to `uma_128g_*` with CLI alias retained)
orbit-x2v info
orbit-x2v magi2-plan --paradigm single --vram-budget-gb 44 --activation-reserve-gb 12.0
orbit-x2v topology --profile unified_128g_uma --workload h3_576p
```

For ComfyUI drag-and-drop workflows (`MiniMini-H3 FL2VA / Ref2VA / Regen2K` and `LingBot-30B`), install [`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V).

---

## Demos

| Model & Scenario | Preview | Video & Highlights |
| :--- | :---: | :--- |
| **`MiniMini-H3-FL2VA`** (`1024×576 × 124f` A+V, `<16G`) | ![MiniMini-H3-FL2VA Blacksmith](assets/grids/minimini_h3_fl2va_blacksmith_strip.jpg) | [FL2VA vs Teacher MP4](assets/demos/minimini_h3_fl2va_blacksmith_compare.mp4) (`2.4 MB`) — Full-motion hammer & sparks in `12.1 GiB` VRAM |
| **`MiniMini-H3-Ref2VA`** (`1024×576 × 124f` Multi-Image Speech) | ![MiniMini-H3-Ref2VA Speech](assets/grids/minimini_h3_ref2va_speech_strip.jpg) | [Ref2VA vs Teacher MP4](assets/demos/minimini_h3_ref2va_speech_compare.mp4) (`1.4 MB`) — 33B multimodal reference in `11.5 GiB` VRAM |
| **`MiniMini-H3-Regen2K`** (`1080p` CJK/Hanzi Signage Refine) | ![MiniMini-H3-Regen2K Hanzi](assets/grids/minimini_h3_regen2k_hanzi_strip.jpg) | [Regen2K Schedule Compare MP4](assets/demos/minimini_h3_regen2k_hanzi_compare.mp4) (`3.8 MB`) — Preserves `居酒屋 / ラーメン / RAMEN` signage |
| **`LingBot-30B`** (`16 GB` VRAM, zero-swap tight RAM, 3-Shot) | ![LingBot 3-Shot](assets/grids/lingbot_5060ti_16g_3shot_storyboard.jpg) | [3-Shot Lighthouse MP4](assets/demos/lingbot_5060ti_16g_3shot_lighthouse.mp4) (`2.6 MB`) · [Arctic 73f](assets/demos/arctic_73f_3way_vs_orig.mp4) · [Arctic 25f](assets/demos/arctic_25f_12g_vs_orig.mp4) |
| **`MAGI-2-114B`** (`1×` & `2× 48 GB` GPUs, `540p` A+V) | ![MAGI-2 Dual PP=2](assets/grids/magi2_540p_dual48g_pp2_stepcache_50s.jpg) | [Single 48G 3-Way MP4](assets/demos/magi2_540p_single48g_3way_compare.mp4) · [Dual PP=2 StepCache MP4](assets/demos/magi2_540p_dual48g_pp2_stepcache_50s.mp4) |

See [`docs/DEMO_ARCHIVE.md`](docs/DEMO_ARCHIVE.md) for the complete asset catalog.

---

## Technical Documentation & License

- [`docs/HARDWARE_MATRIX.md`](docs/HARDWARE_MATRIX.md) — Complete hardware compatibility & measured benchmark matrix (including physical-cap `8–24 GB` & heterogeneous dual-GPU runs)
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Package layout, plugin architecture, execution paradigms, and multi-GPU safety
- [`docs/FRAMEWORK_COMPARISON.md`](docs/FRAMEWORK_COMPARISON.md) — Controlled engine comparison methodology and metrics
- [`docs/RELEASE_NOTES_v0.4.0.md`](docs/RELEASE_NOTES_v0.4.0.md) & [`CHANGELOG.md`](CHANGELOG.md) — Release history & engineering highlights
- [`docs/DEMO_ARCHIVE.md`](docs/DEMO_ARCHIVE.md) · [`benchmarks/v0.3.0_baselines.json`](benchmarks/v0.3.0_baselines.json)

**License**: Source code is licensed under [Apache-2.0](LICENSE); loaded upstream checkpoints and community derivatives remain subject to their respective model licenses.

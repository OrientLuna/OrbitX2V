# OrbitX2V (`orbit-x2v`) · `v0.4.1`

**English** | [简体中文](README_zh.md)

> Video and audio-video diffusion inference engine built for consumer GPUs, desktop workstations, high-memory unified systems, and multi-GPU deployments.

- **Co-Designed Compression & Zero-Unpack Quantization**: Combines engine co-designed `MiniMini-H3` (`W3A8/W4A8 + SVDQuant`) weights with zero-unpack Triton `UINT4`/`NVFP4` kernels and fused operators—no C++/CUDA build required.
- **Zero-Swap Streaming & Non-Resident Stage Isolation**: Prefetches cold blocks/experts via 4 KiB pinned rings and cleanly discards unloaded stage weights & file caches between stages, staying zero-swap inside tight `≤20–32 GB` host memory envelopes.
- **Discrete-GPU & Unified-Memory Dual-Paradigm Runtime**: Automatically adapts between block-streaming offload and full UMA residency (`5.7×` faster cold load, `-12.4 GiB` RSS, `49×` warm Stage-1 speedup, zero model reload across runs).
- **Throughput Stack & LoRA Compatibility**: Zero-copy `SageFP8` (`S_bucket` autotune eliminating multi-minute recompilation stalls) + CPU-offloaded `StepCache` + `Fast 24L VAE` deliver **`1.61×` E2E (`1.70×` Stage-2)** on `16 GB sm_120` GPUs, **`1.84×` E2E** at `576p` and **`1.10×` E2E / `1.20–1.23×` Attention** on untiled `1080p`/`2K` under `SM_121` UMA, and **`89.64 videos/hr` (`4.36×`)** on dual `48 GB` workstation GPUs; includes **`312/312`** zero-repack runtime LoRA support on `SVDQuantBypassLinear` and proxy-bypass `StageRPCClient` direct RPC.

---

## Supported Models

OrbitX2V supports compatible upstream checkpoints, same-architecture community fine-tunes / merged LoRAs, and engine co-designed derivative checkpoints:

| Architecture Family | Representative Checkpoints & Compatibility | Supported Tasks | Entry Point |
| :--- | :--- | :--- | :--- |
| **`MiniMax-H3` Family** *(Dense Audio-Video)* | **Co-designed derivatives** (HF + ModelScope): **`MiniMini-H3-FL2VA`** ([HF](https://huggingface.co/OrientLuna/MiniMini-H3-FL2VA) / [MS](https://modelscope.cn/models/OrientLuna/MiniMini-H3-FL2VA)), **`MiniMini-H3-Ref2VA`** ([HF](https://huggingface.co/OrientLuna/MiniMini-H3-Ref2VA) / [MS](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Ref2VA)), **`MiniMini-H3-Regen2K`** ([HF](https://huggingface.co/OrientLuna/MiniMini-H3-Regen2K) / [MS](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Regen2K))<br>**Compatible upstream & same-arch weights**: official `MiniMax-H3` (`FL2VA` / `Ref2VA` INT8), `Open-H3-Regenerate-2K`, and same-architecture community fine-tunes | T2V / I2V / First-Last-Frame, Multi-Image & Audio Reference, 1080p/2K Stage-2 Refinement (+ 32 kHz stereo audio) | `orbit-x2v dense` · [`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VLoadH3UNET`) |
| **`LingBot-Video-MoE` Family** *(Sparse Video MoE)* | `WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static` and same-architecture MoE fine-tunes / merged LoRAs | Text-to-Video & continuous multi-shot generation (`832×480`, up to `219f`) | `orbit-x2v run` · [`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VLingBotLoader`) |
| **`MAGI-2` Family** *(Audio-Video MoE)* | `MAGI-2-preview` (`NVFP4`) and same-architecture audio-video MoE checkpoints | Single-GPU and dual-GPU `540p` synchronized audio-video generation (`125f`) | `Magi2MoEAdapter`, `orbit-x2v magi2-plan` · [`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VMagi2Planner`) |
| **`Wan2.2` Family** *(Dual-Expert MoE, Experimental)* | Dual High/Low-Noise Expert checkpoints (`configs/wan22_a14b_*.json`) | Timestep-boundary single-expert GPU switching | Python API (`orbit_x2v.adapters.Wan22DualExpertAdapter`) |

---

## Supported Hardware Types

| Hardware Class | Recommended Models & Measured Performance Highlights |
| :--- | :--- |
| **Consumer Discrete GPUs (`8–16 GB` VRAM + `≥32 GB` RAM)** | **Co-designed `MiniMini-H3` (`FL2VA` / `Ref2VA` / `Regen2K`)** (`1024×576` A+V at `11.5–15.5 GiB` peak VRAM, **`1.61×` E2E / `1.70×` Stage-2** with `SageFP8 + StepCache(0.08)` at `28.73 dB` PSNR; `1080p` Stage-2 `keep=32` at `~13.1 GiB` NVML; scales to `8–12 GB`) and **`LingBot-Video-MoE`** (`480p` single & 3-shot) |
| **Workstation Single / Multi-GPU (`24–48 GB+` VRAM)** | **Official `MiniMax-H3`**, full-resident **`MiniMini-H3`** (`1080p/2K` & `80.1 s/video` single-GPU / **`89.64 videos/hr` `4.36×` dual-GPU `DP=2`**), and **`LingBot-Video-MoE`** (`48 GB` setups also run **`MAGI-2`** `540p` at `23–30 s/step`) |
| **Unified-Memory Systems (`128 GB+` Shared Memory)** | Zero-reload full-resident **`MiniMax-H3` / `MiniMini-H3`** (`49×` warm Stage-1 speedup; **`1.84×` `576p` E2E** with `SageFP8 + StepCache + Fast 24L VAE`; untiled `1080p` & native `2K` Regen2K **`1.10×` E2E / `1.20–1.23×` Attention** at `30.5–30.6 dB` PSNR) and zero-swap **`LingBot-Video-MoE`** |
| **Heterogeneous Multi-Machine / Cluster Setups** | Large-memory hub hosting persistent encoders & VAEs (`StageRPCServer`, proxy-bypass `StageRPCClient` direct RPC) paired with discrete GPU compute workers (`orbit-x2v topology`) |

For exact measurements, per-GPU VRAM/RAM budgets, and scheduling internals, see [`docs/HARDWARE_MATRIX.md`](docs/HARDWARE_MATRIX.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Quick Start

```bash
# Install core engine (+ optional dense or lingbot dependencies; Ref2VA `w3a8_int8` requires `comfy-kitchen>=0.2.42` + ComfyUI supporting `w3a8_int8`)
pip install -e ".[dense]"
# Or with full LingBot Triton stack:
# pip install -e ".[lingbot]"

# 1. Inspect detected hardware, runtime policy, and built-in presets
orbit-x2v info

# 2. Run Dense MiniMini-H3 / MiniMax-H3 checkpoints (FL2VA / Ref2VA; add --resident --sage-fp8 --step-cache-thresh 0.08 on >=32G GPUs)
orbit-x2v dense \
  --preset configs/minimini_h3_fl2va_svdq_16g.json \
  --models-dir /path/to/models/minimax-h3 \
  --comfyui-root /path/to/ComfyUI \
  --first-frame keyframe.png \
  --prompt "Steady medium cinematic shot inside a dimly lit blacksmith forge." \
  --output outputs/fl2va_out.mp4

# Native Ref2VA CLI (maps repeatable --ref-image to <Picture 1..N> and --ref-audio to <Audio 1..N>):
# orbit-x2v dense --preset configs/minimini_h3_ref2va_svdq_16g.json --models-dir /path/to/models/minimax-h3 --comfyui-root /path/to/ComfyUI --ref-image char.png --ref-image scene.png --prompt "<Picture 1> enters <Picture 2>..." --output outputs/ref2va_out.mp4

# 3. Run LingBot-Video-MoE
orbit-x2v run --preset configs/lingbot_fastcache_16g.json --prompt-file prompt.json --output outputs/lingbot_out.mp4

# 4. CPU capacity & multi-GPU topology planners
orbit-x2v magi2-plan --paradigm single --vram-budget-gb 44 --activation-reserve-gb 12.0
orbit-x2v topology --profile dgx_spark_unified --workload h3_576p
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

- [`docs/HARDWARE_MATRIX.md`](docs/HARDWARE_MATRIX.md) — Complete hardware compatibility & measured benchmark matrix
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Package layout, execution paradigms, and system design
- [`docs/FRAMEWORK_COMPARISON.md`](docs/FRAMEWORK_COMPARISON.md) — Controlled engine comparison methodology and metrics
- [`docs/RELEASE_NOTES_v0.4.0.md`](docs/RELEASE_NOTES_v0.4.0.md) & [`CHANGELOG.md`](CHANGELOG.md) — Release history & engineering highlights
- [`docs/DEMO_ARCHIVE.md`](docs/DEMO_ARCHIVE.md) · [`benchmarks/v0.3.0_baselines.json`](benchmarks/v0.3.0_baselines.json)

**License**: Source code is licensed under [Apache-2.0](LICENSE); loaded upstream checkpoints and community derivatives remain subject to their respective model licenses.

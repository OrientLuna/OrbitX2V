# OrbitX2V (`orbit-x2v`) · `v0.4.3`

**English** | [简体中文](README_zh.md)

> Video and audio-video diffusion inference engine for consumer GPUs, workstations, high-memory unified systems, and multi-GPU deployments.

- **Zero-Config Hardware & Weight Adaptation**: `orbit-x2v probe` inspects accelerators, live memory headroom, and storage media (`HDD`/`SSD`) to select resident, block-streamed, three-stage, or multi-GPU plans—with zero checkpoint filename or SHA256 hardcoding.
- **High-Throughput Consumer & Unified-Memory Execution**: Covers engine co-designed `MiniMini-H3`, `LingBot-30B`, and `MAGI-2-114B`, running HD audio-video inside `~5–15 GiB` VRAM (`8–16 GB` GPUs), `1.61×` E2E on `16 GB`, and `1.84×` E2E on `128 GB` unified memory via `SageFP8 + StepCache + Fast 24L VAE`.
- **Extensible Ecosystem**: Includes `CUDA` / `ROCm` / `MPS` / `CPU` probing and planning contracts, `312/312` dynamic runtime LoRA attachment, and tight integration with `ComfyUI-OrbitX2V`. For full `v0.4.3` release details, see [`docs/RELEASE_NOTES_v0.4.3.md`](docs/RELEASE_NOTES_v0.4.3.md) and [`CHANGELOG.md`](CHANGELOG.md).

---

## Supported Models

OrbitX2V classifies model families dynamically from tensor structure and metadata (supporting renamed community fine-tunes and LoRAs):

| Architecture Family | Representative Checkpoints & Compatibility | Supported Tasks | Entry Point |
| :--- | :--- | :--- | :--- |
| **`MiniMax-H3` Family** *(Dense Audio-Video & Image)* | **Co-designed** (HF + ModelScope): **`MiniMini-H3-FL2VA`**, **`MiniMini-H3-Ref2VA`**, **`MiniMini-H3-Regen2K`** (E2E verified)<br>**Official & Community Ecosystem**: official `MiniMax-H3` (`FL2VA` / `Ref2VA` INT8, E2E verified), `MiniMax-H3-Image` / `P-H3`, `H3-VAE-MT`, `Qwen3.5-9B TE-PK`, `Open-H3-Regenerate-2K`, `Turbo-Fusion` LoRAs (E2E verified); community `INT8 ConvRot` / `16G-HiFi` / `Sulphur` W4A8 *(header probing + loader guards validated; E2E depends on matching ComfyUI kernels)* | T2V / I2V / First-Last-Frame, Multi-Image & Audio Reference, Image & P-H3 (`--task image`), `1080p`/`2K` Refinement (`--regen-profile`), 32 kHz stereo audio | `orbit-x2v dense`<br>[`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VLoadH3UNET`) |
| **`LingBot-Video-MoE` Family** *(Sparse Video MoE)* | `WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static` and compatible MoE fine-tunes / merged LoRAs | T2V & continuous 3-shot generation (`832×480`, up to `219f`) | `orbit-x2v run`<br>[`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VLingBotLoader`) |
| **`MAGI-2` Family** *(Audio-Video MoE)* | `MAGI-2-preview` (`NVFP4`) and compatible audio-video MoE checkpoints | Single-GPU & dual-GPU `540p` synced A+V (`125f` + 44.1 kHz audio) | `orbit-x2v magi2-plan`<br>[`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VMagi2Planner`) |
| **`Wan2.2` / `GenericDiT`** *(Experimental & Third-Party)* | Dual High/Low-Noise Experts (`configs/wan22_a14b_*.json`) & fallback `GenericDiT` planner | Timestep-boundary expert switching & third-party DiT sizing | Python API (`Wan22DualExpertAdapter`) & `orbit-x2v probe` |

---

## Supported Hardware Types

| Hardware Tier | Supported Models | Typical Performance & Behavior |
| :--- | :--- | :--- |
| **Consumer Discrete GPUs (`8–16 GB` VRAM + `16–32 GB` RAM)** | `MiniMini-H3` (`FL2VA` / `Ref2VA` / `Regen2K`), `LingBot-30B` | `1.61×` E2E (`150.6 s`) at `576p` on `16 GB`; `12.68 GiB` peak in `1080p` Stage-2; scales down to `8 GB` VRAM / `16 GB` RAM via streaming |
| **Workstation GPUs (`24–48 GB+` VRAM, Single / Multi-GPU)** | Official `MiniMax-H3`, `MiniMini-H3`, `LingBot-30B`, `MAGI-2-114B` | `24 GB` runs official `19.5G INT8` (`180.3 s`); `48 GB` resident reaches `80.1 s/video` (1× GPU) and **`89.64 videos/hr` (`4.36×`)** (`DP=2`); `MAGI-2` hits `23.0 s/step` on `2× 48 GB` |
| **Unified-Memory Systems (`128 GB+` UMA)** | `MiniMax-H3` / `MiniMini-H3` (incl. untiled native `2K`), `LingBot-30B` | Automatic zero-reload `uma_resident` (`49×` warm Stage-1, `1.84×` at `576p`, **`276.95 s`** in ComfyUI DynamicVRAM); `LingBot-30B` holds all `6,144` experts zero-swap (`204.2 s`) |
| **Heterogeneous Multi-GPU & Multi-Node** | `MiniMini-H3` / Official `MiniMax-H3` / Cross-node Stage RPC | Automatically picks cross-GPU Stage-Split (aux VAE, primary DiT) or Weighted PP without collective stalls; supports proxy-bypass LAN HTTP RPC |

See [`docs/HARDWARE_MATRIX.md`](docs/HARDWARE_MATRIX.md) ([简体中文](docs/HARDWARE_MATRIX_zh.md)) for full measurements and preset tuning.

---

## Quick Start

```bash
# 1. Install core package (Ref2VA w3a8_int8 requires comfy-kitchen>=0.2.42 + w3a8_int8-capable ComfyUI)
pip install -e ".[dense]"
# For LingBot-30B, also install the SDNQ runtime:
# pip install -e ".[lingbot]" && pip install git+https://github.com/Disty0/sdnq.git

# 2. Hardware/model inspection & self-tests (`pytest` in source checkout, or 5-check `_selftest` on wheel)
orbit-x2v probe --human
orbit-x2v probe --scan-dir /path/to/models/minimax-h3 --human
orbit-x2v probe --backend cpu --run-tests --human

# 3. Run MiniMini-H3 / MiniMax-H3 (add --resident --sage-fp8 --step-cache-thresh 0.08 on >=32G GPUs)
orbit-x2v dense \
  --preset configs/minimini_h3_fl2va_svdq_16g.json \
  --models-dir /path/to/models/minimax-h3 \
  --comfyui-root /path/to/ComfyUI \
  --first-frame keyframe.png \
  --prompt "Steady medium cinematic shot inside a dimly lit blacksmith forge." \
  --output outputs/fl2va_out.mp4

# 3.1 H3-Image / P-H3 image generation (use image suffix e.g. .png; explicit --clip-path / --video-vae-path)
# orbit-x2v dense --unet minimax_h3_image.safetensors --task image --clip-path qwen35_9b_te_pk.safetensors --video-vae-path minimax_h3_image_vae_fp16.safetensors --ref-image ref.png --prompt "..." --output outputs/h3_image.png
# orbit-x2v dense --unet p_h3_image.safetensors --task image --is-ph3 --clip-path qwen3vl_4b_ph3_image_te.safetensors --video-vae-path p_h3_image_vae_fp16.safetensors --ref-image ref.png --prompt "..." --output outputs/ph3_image.png

# 3.2 Ref2VA multi-image/audio CLI & Regen2K schedule profiles
# orbit-x2v dense --preset configs/minimini_h3_ref2va_svdq_16g.json --models-dir /path/to/models/minimax-h3 --comfyui-root /path/to/ComfyUI --ref-image char.png --ref-image scene.png --prompt "<Picture 1> enters <Picture 2>..." --output outputs/ref2va_out.mp4
# orbit-x2v dense --preset configs/minimini_h3_regen2k_svdq_16g.json --regen-profile balanced --prompt "..." --output outputs/regen2k_out.mp4

# 4. Run LingBot-Video-MoE (strict 3-stage RAM isolation in CLI for 20–32 GiB hosts)
orbit-x2v run --preset configs/lingbot_fastcache_16g.json --prompt-file prompt.json --output outputs/lingbot_out.mp4

# 5. List all presets and planners
orbit-x2v info
orbit-x2v magi2-plan --paradigm single --vram-budget-gb 44 --activation-reserve-gb 12.0
orbit-x2v topology --profile unified_128g_uma --workload h3_576p
```

For ComfyUI drag-and-drop nodes and workflows, install [`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V).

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

- [`docs/HARDWARE_MATRIX.md`](docs/HARDWARE_MATRIX.md) — Hardware support & measured benchmark matrix
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Package layout, plugin contracts, and execution paradigms
- [`docs/RELEASE_NOTES_v0.4.3.md`](docs/RELEASE_NOTES_v0.4.3.md) · [`docs/RELEASE_NOTES_v0.4.0.md`](docs/RELEASE_NOTES_v0.4.0.md) · [`CHANGELOG.md`](CHANGELOG.md) — Release notes & changelog
- [`docs/FRAMEWORK_COMPARISON.md`](docs/FRAMEWORK_COMPARISON.md) — Third-party inference engine benchmark comparisons
- [`docs/DEMO_ARCHIVE.md`](docs/DEMO_ARCHIVE.md) · [`benchmarks/v0.3.0_baselines.json`](benchmarks/v0.3.0_baselines.json)

**License**: Source code is licensed under [Apache-2.0](LICENSE); loaded upstream and community checkpoints remain subject to their respective model licenses.

# OrbitX2V (`orbit-x2v`) · `v0.5.0.1`

**English** | [简体中文](README_zh.md)

> Video and audio-video diffusion inference engine for consumer GPUs, workstations, high-memory unified systems, and multi-GPU deployments.

- **Zero-Config Hardware & Backend Adaptation**: `orbit-x2v probe` inspects accelerators, live memory/cgroup headroom, and storage media (`HDD`/`SSD`), while live `comfy_kitchen` backend probing and CUDA OOM backoff checkpoints pick resident, single-copy block-streamed, `comfy_aimdo`-deferred, or multi-GPU plans automatically.
- **Broad Model & Tight-VRAM Support**: Runs co-designed `MiniMini-H3` (plus `pi-H3` 2/4-step + `DWD` and `Qwen3-VL-8B` NF4/INT8 lightweight text encoding), `Wan2.2 A14B` dual-expert, `HunyuanVideo 1.5`, `LTX-2.5 22B INT8`, `LingBot-30B`, and `MAGI-2-114B` end-to-end across physical `10–20 GB` consumer GPUs, `24–48 GB` workstations, and `128 GB+` unified memory.
- **Scope & Ecosystem**: Primary execution targets **CUDA**. Non-CUDA accelerator backends (`ROCm` / `NPU` / `MPS` / `XPU`) are currently unavailable (abstraction contracts only on the long-term roadmap); MoE support covers validated model adapters rather than universal zero-code MoE execution. Supports universal zero-repack `LoRA / LoCon / LoHa / LoKr / DoRA` bypasses and [`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V). See [`docs/RELEASE_NOTES_v0.5.0.md`](docs/RELEASE_NOTES_v0.5.0.md) and [`CHANGELOG.md`](CHANGELOG.md).

---

## Supported Models

OrbitX2V classifies model families dynamically from tensor structure and metadata (supporting renamed community checkpoints, adapters, and LoRAs):

| Architecture Family | Representative Checkpoints & Compatibility | Supported Tasks & Verification Scope | Entry Point |
| :--- | :--- | :--- | :--- |
| **`MiniMax-H3` Family** *(Dense A+V & Image)* | **`MiniMini-H3-FL2VA`**, **`MiniMini-H3-Ref2VA`**, **`MiniMini-H3-Regen2K`**; **`pi-H3`** (`2/4-step + DWD`); `MiniMax-H3` (`FL2VA` / `Ref2VA` INT8), `MiniMax-H3-Image` / `P-H3`, `H3-VAE-MT`, `Qwen3.5-9B TE-PK`, `Qwen3-VL-8B + ClipProj`, `Turbo-Fusion`, community `INT8 ConvRot` / `16G-HiFi` / `Sulphur` W4A8 | E2E T2V / I2V / FL2V / Multi-Image & AV Reference, Image & P-H3 (`--task image`), `1080p`/`2K` Refine, `pi-H3 DWD` pixel decode (`10G`/`20G` real GPUs), tight-VRAM NF4/INT8 Stage-1, zero-repack LoRA/LoCon/LoHa/LoKr/DoRA | `orbit-x2v dense`<br>[`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VLoadDiT` / `OrbitX2VApplyPiH3Adapter`) |
| **`Wan2.2` Family** *(Dense Dual-Expert)* | `Wan2.2 A14B FP8` high/low-noise experts (`configs/wan22_a14b_*.json` + 16-ch `wan_2.1_vae`) | Full E2E `832×480×33f` (`20 steps`, sequential dual-expert `keep=12/40`, `7.02 GiB` Stage-2 NVML / `14.04 GiB` RSS) verified on physical `10 GB` GPU; `20 GB+` auto-handoff to `comfy_aimdo` | `OrbitX2VLoadDiT`<br>`Wan22DualExpertAdapter` |
| **`HunyuanVideo 1.5` Family** *(Dense FP8)* | `hunyuanvideo1.5_480p_t2v_cfg_distilled_fp8_scaled` (`7.8 GiB`, `54` blocks) | Full E2E `832×480×33f` (`30 steps`, `CFG 1.0`, `keep=32/54`, `6.33 GiB` Stage-2 / `9.44 GiB` VAE NVML, `159.8s`) verified on physical `10 GB` GPU; runs resident on `20 GB+` | `OrbitX2VLoadDiT`<br>Plugin `hunyuan` |
| **`LTX-2.5` Family** *(INT8-ConvRot A+V DiT)* | `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot` (`21 GiB`, `48` blocks) + Gemma4-12B INT8 | Full A+V E2E `768×512×49f @ 24 fps` + `48 kHz` stereo audio (`8` distilled steps = `2.30s` / `3.47 it/s`, `20.29 GiB` Stage-2 peak, `keep=48/48`) verified on `48 GB` GPU | `OrbitX2VLoadDiT`<br>Plugin `ltx2` |
| **`LingBot-Video-MoE` Family** *(Sparse Video MoE)* | `WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static` and compatible MoE checkpoints / merged LoRAs | E2E T2V & continuous 3-shot generation (`832×480`, up to `219f`) on `16 GB` GPU & `128 GB` UMA | `orbit-x2v run`<br>`OrbitX2VLingBotLoader` |
| **`MAGI-2` Family** *(Audio-Video MoE)* | `MAGI-2-preview` (`NVFP4`) | E2E `540p` synced A+V (`125f` + 44.1 kHz audio) on `1×`/`2× 48 GB` GPUs + CPU slot planner | `orbit-x2v magi2-plan`<br>`OrbitX2VMagi2Planner` |

---

## Supported Hardware Types

| Hardware Tier | Supported Models | Typical Behavior & Verified Highlights |
| :--- | :--- | :--- |
| **Consumer GPUs (`10–16 GB` VRAM)** | `MiniMini-H3` (+ `pi-H3 DWD`), `Wan2.2 A14B FP8`, `HunyuanVideo 1.5 FP8`, `LingBot-30B` (`12 GB*+`) | **`10 GB`**: `MiniMini-H3 + pi-H3 DWD` T2V short clip (`0.9s` A+V, `8.40 GiB` auto `9/50`), `Wan2.2 A14B` `480p×33f` dual-expert (`7.02 GiB` Stage-2), `HunyuanVideo 1.5` `480p×33f` (`6.33 GiB` Stage-2 / `159.8s`); **`12 GB*`**: `MiniMini-H3 576p×124f` (`11.44 GiB`), `LingBot-30B` (`10.0 GiB`); **`16 GB`**: `MiniMini-H3 576p` `5s`/I2V in `11.5–15.5 GiB` (`1.61×` E2E), `1080p` Stage-2 `12.68 GiB`, `LingBot-30B` 3-shot `219f` |
| **Workstations (`20–48 GB+` VRAM)** | `MiniMini-H3` (+ `pi-H3 DWD`), Official `MiniMax-H3`, `HunyuanVideo 1.5`, `Wan2.2 A14B`, `LTX-2.5 22B` (`48 GB`), `LingBot-30B`, `MAGI-2-114B` | **`20 GB`**: `MiniMini-H3 576p×124f + pi-H3 DWD` auto Stage-1 `32B` unload (`16.86 GiB`) + Stage-2 (`26/50`, `15.52 GiB`) plus all `10–16 GB` E2E workflows; **`24 GB*`**: Official `MiniMax-H3` (`23.77 GiB`); **`48 GB`**: `MiniMini-H3` **`2.18×`** (`4.36×` `DP=2`), `LTX-2.5 22B` A+V E2E (`20.29 GiB`, `3.47 it/s`), `UlyssesSP SP=2` **`1.671×`**, `MAGI-2` **`2.41×`** (`PP=2`) |
| **Unified-Memory Systems (`128 GB+` UMA)** | `MiniMax-H3` / `MiniMini-H3` (incl. untiled native `2K`), `LingBot-30B` | Automatic zero-reload `uma_resident` (`49×` warm Stage-1, `1.84×` at `576p`, `1.10×` untiled `1080p`/`2K`); `LingBot-30B` holds `6,144/6,144` experts zero-swap (`6.42 GiB` RSS with 3-stage CLI) |
| **Heterogeneous Multi-GPU & Multi-Node** | `MiniMini-H3` / Official `MiniMax-H3` / Cross-node Stage RPC | Automatically selects cross-GPU Stage-Split or Weighted PP; supports proxy-bypass LAN HTTP RPC (`1.29 ms` loopback) |

\* Tiers marked with `*` were measured under simulated VRAM caps. See [`docs/HARDWARE_MATRIX.md`](docs/HARDWARE_MATRIX.md) ([简体中文](docs/HARDWARE_MATRIX_zh.md)) for the full matrix.

### Planned Support (Roadmap)
- **`LTX-2.5 22B` on `20 GB` GPUs**: Full A+V E2E is verified on `48 GB`; `20 GB` full E2E workflow verification is queued for upcoming tests.
- **Non-CUDA Accelerators (`ROCm` / `NPU` / `MPS` / `XPU`)**: Long-term abstraction contracts only (`DeviceRuntime` / `HostMemoryManager` / `KernelDispatcher`); runtime execution currently requires CUDA.

---

## Quick Start

```bash
# 1. Install core package (`Ref2VA w3a8_int8` requires comfy-kitchen>=0.2.42 + w3a8_int8-capable ComfyUI)
pip install -e ".[dense]"
# Optional: enable bitsandbytes NF4 for tight-VRAM Stage-1 encoders (auto-falls back to zero-dep INT8 otherwise):
# pip install -e ".[bnb]"
# For LingBot-30B, also install the SDNQ runtime:
# pip install -e ".[lingbot]" && pip install git+https://github.com/Disty0/sdnq.git

# 2. Hardware/model inspection & self-tests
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

# 4. Run LingBot-Video-MoE (strict 3-stage RAM isolation in CLI for 20–32 GiB hosts)
orbit-x2v run --preset configs/lingbot_fastcache_16g.json --prompt-file prompt.json --output outputs/lingbot_out.mp4

# 5. Inspect presets & planners
orbit-x2v info
orbit-x2v magi2-plan --paradigm single --vram-budget-gb 44 --activation-reserve-gb 12.0
```

For ComfyUI drag-and-drop nodes, automatic companion-weight discovery (`pi-H3` from `Lakonik/pi-H3`, `Qwen3-VL-8B` + `ClipProj` from `NicoLab28/ClipProj-MiniMax-H3`), compatibility hints (`Wan2.2 A14B` 16-ch `wan_2.1_vae.safetensors`), and native LoRA bypasses, install [`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V).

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
- [`docs/RELEASE_NOTES_v0.5.0.md`](docs/RELEASE_NOTES_v0.5.0.md) · [`docs/RELEASE_NOTES_v0.4.3.md`](docs/RELEASE_NOTES_v0.4.3.md) · [`CHANGELOG.md`](CHANGELOG.md) — Release notes & changelog
- [`docs/FRAMEWORK_COMPARISON.md`](docs/FRAMEWORK_COMPARISON.md) — Third-party inference engine benchmark comparisons
- [`docs/DEMO_ARCHIVE.md`](docs/DEMO_ARCHIVE.md) · [`benchmarks/v0.3.0_baselines.json`](benchmarks/v0.3.0_baselines.json)

**License**: Source code is licensed under [Apache-2.0](LICENSE); loaded upstream and community checkpoints remain subject to their respective model licenses.

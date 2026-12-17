# OrbitX2V (`orbit-x2v`) · `v0.6.0`

**English** | [简体中文](README_zh.md)

> Video and audio-video diffusion inference engine for consumer GPUs, workstations, high-memory unified systems, and multi-GPU deployments.

- **Zero-Config Hardware & Ownership Adaptation**: `orbit-x2v probe` inspects accelerators, live memory/cgroup headroom, and storage media (`HDD`/`SSD`), while explicit `ownership_mode` routing (`"auto"`, `"native"`, `"streamed"`), split VRAM/host-RAM budgeting, and header-first single weight-load detection pick native ComfyUI `ModelPatcher`/`aimdo`, single-copy 2-slot block streaming, or multi-GPU plans automatically.
- **Models and hardware**  The tables below list tested configurations by model. VRAM use varies with the checkpoint, resolution, frame count and offload settings.
- **Runtime**  Inference uses **CUDA**. MoE models use family-specific adapters. Supported quantized layers can apply LoRAs without repacking weights. See the [ComfyUI nodes](https://github.com/OrientLuna/ComfyUI-OrbitX2V), [compatibility matrix](docs/COMPATIBILITY_MATRIX.md) and [v0.6.0 release notes](docs/RELEASE_NOTES_v0.6.0.md).

---

## Supported Models

OrbitX2V identifies the following model families from tensor structure and metadata, so checkpoints can usually be renamed.

| Architecture Family | Representative Checkpoints & Compatibility | Supported Tasks & Verification Scope | Entry Point |
| :--- | :--- | :--- | :--- |
| **`MiniMax-H3` Family** *(Dense A+V & Image)* | **`MiniMini-H3-FL2VA`**, **`MiniMini-H3-Ref2VA`** (Full-Width `v1.1` + Pruned), **`MiniMini-H3-Regen2K`**; **`pi-H3`** (`2/4-step + DWD`); **`FastH3-Omni`** (`8-step` NVFP4/GPTQ/Mixed); **`Sulphur-3`** + **`TriPrism`**; `MiniMax-H3-Image` / `P-H3`, **`Plato's Key` (`Qwen3.5-9B/2B + pk_lora_vision` INT8 Streaming)**, `Qwen3-VL-8B + ClipProj` | E2E T2V / I2V / FL2V / Multi-Image & `--ref-video`, Image & P-H3 (`--task image`), `1080p`/`2K` Refine, `pi-H3 DWD` pixel decode (`10G`/`20G` real GPUs), tight-VRAM Plato's Key / INT8 Stage-1, zero-repack LoRA/LoCon/LoHa/LoKr/DoRA (`s3_raw_lora` `200/200`) | `orbit-x2v dense`<br>[`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VLoadDiT` / `OrbitX2VApplyFastH3Preset`) |
| **`Wan2.2` Family** *(Dense Dual-Expert)* | `Wan2.2 A14B FP8` high/low-noise experts & **`Wan2.2-VACE-Fun-A14B`** (`configs/wan22_a14b_*.json` + 16-ch `wan_2.1_vae`) | Full E2E `832×480×33f` (`20 steps`, `keep=12/40`, `7.02 GiB` Stage-2 NVML) on physical `10 GB` GPU ([`HARDWARE_MATRIX`](docs/HARDWARE_MATRIX.md)); `Wan2.2-VACE` co-resident `6+14` steps `VaceHintStepCache` **`1.192×`** on `48 GB` ([`COMPATIBILITY_MATRIX`](docs/COMPATIBILITY_MATRIX.md); `2.27×` v0.5.7 `c_skip` cache on `48 GB` `21f` SVDQ in [v0.5.7 notes](docs/RELEASE_NOTES_v0.5.7.md)) | `OrbitX2VLoadDiT`<br>`Wan22DualExpertAdapter` |
| **`HunyuanVideo 1.5` Family** *(Dense FP8)* | `hunyuanvideo1.5_480p_t2v_cfg_distilled_fp8_scaled` (`7.8 GiB`, `54` blocks) | Full E2E `832×480×33f` (`30 steps`, `CFG 1.0`, `keep=32/54`, `6.33 GiB` Stage-2 / `9.44 GiB` VAE NVML, `159.8s`) verified on physical `10 GB` GPU; runs resident on `20 GB+` | `OrbitX2VLoadDiT`<br>Plugin `hunyuan` |
| **`LTX-2.5` Family** *(Mixed-W6W4-SVDQ32 & INT8-ConvRot A+V DiT)* | `ltx-2.5-22b-distilled-mixed-w6w4-svdq32` (`13.71 GiB`) & official `INT8-ConvRot` (`21 GiB`, `48` blocks) + Gemma4-12B INT8 | Physical **`16 GB`** (RTX 5060 Ti) 2-stage E2E (`768×512×97` Base `14.51 GiB` + `x2 Spatial Upscaler` + `1536×1024×97` Refine `13.95 GiB` + Tiled VAE `4.35 GiB`, `17.01 GiB` RSS); `48 GB` resident (`2.30s` / `20.29 GiB`) | `OrbitX2VLoadDiT`<br>Plugin `ltx2` |
| **`LingBot-Video-MoE` Family** *(Sparse Video MoE)* | `WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static` and compatible MoE checkpoints / merged LoRAs | E2E T2V & continuous 3-shot generation (`832×480`, up to `219f`) on `16 GB` GPU & `128 GB` UMA | `orbit-x2v run`<br>`OrbitX2VLingBotLoader` |
| **`MAGI-2` Family** *(Audio-Video MoE)* | `MAGI-2-preview` (`NVFP4`) | E2E `540p` synced A+V (`125f` + 44.1 kHz audio) on `1×`/`2× 48 GB` GPUs + CPU slot planner | `orbit-x2v magi2-plan`<br>`OrbitX2VMagi2Planner` |

---

## Supported Hardware Types

| Hardware Tier | Supported Models | Typical Behavior & Verified Highlights |
| :--- | :--- | :--- |
| **Consumer GPUs (`10–16 GB` VRAM)** | `MiniMini-H3` (+ `pi-H3 DWD`), `FastH3-Omni`, `Sulphur-3`, **`LTX-2.5 22B` (`16 GB`)**, `Wan2.2 A14B FP8`, `HunyuanVideo 1.5 FP8`, `LingBot-30B` (`12 GB*+`) | **`10 GB` physical**: `MiniMini-H3 + pi-H3 DWD` (`640×384×22f`, `8.40 GiB`), `Wan2.2 A14B FP8` (`480p×33f`, Stage-2 `7.02 GiB`), `HunyuanVideo 1.5 FP8` (`480p×33f`, Stage-2 `6.33 GiB`); **`12 GB*`**: `MiniMini-H3 576p×124f` (`11.44 GiB`), `LingBot-30B` (`10.0 GiB`); **`16 GB`**: `LTX-2.5` `768×512×97` Base (`14.51 GiB`) -> x2 `1024p` Refine (`13.95 GiB`), `FastH3-Omni` (`13.92–14.00 GiB`), `MiniMini-H3 576p` (`11.5–15.5 GiB`, `1.61×` E2E), `1080p` Stage-2 (`12.68 GiB`) |
| **Workstations (`20–48 GB+` VRAM)** | `MiniMini-H3`, Official `MiniMax-H3` (`24 GB*`), `TriPrism` Upstream `INT8` (`48 GB`), `HunyuanVideo 1.5`, `Wan2.2 A14B/VACE`, `LTX-2.5 22B`, `LingBot-30B`, `MAGI-2-114B` | **`20 GB`**: `MiniMini-H3 576p×124f + pi-H3 DWD` (`15.52 GiB`); **`24 GB*`**: Official `MiniMax-H3` (`23.77 GiB`); **`48 GB`**: `TriPrism` Upstream `INT8` (`20.52 GiB`), `MiniMini-H3` **`2.18×`** (`4.36×` `DP=2`), `Wan2.2-VACE` **`1.192×`** (`6+14` steps co-resident; `2.27×` on `21f` SVDQ), `UlyssesSP SP=2` **`1.671×`**, `MAGI-2` **`2.41×`** (`PP=2`) |
| **Unified-Memory Systems (`128 GB+` UMA)** | `MiniMax-H3` / `MiniMini-H3` (incl. untiled native `2K`), `LingBot-30B` | Automatic zero-reload `uma_resident` (`49×` warm Stage-1, `1.84×` at `576p`, `1.10×` untiled `1080p`/`2K`); `LingBot-30B` holds `6,144/6,144` experts zero-swap (`6.42 GiB` RSS with 3-stage CLI) |
| **Heterogeneous Multi-GPU & Multi-Node** | `MiniMini-H3` / Official `MiniMax-H3` / Cross-node Stage RPC | Automatically selects cross-GPU Stage-Split or Weighted PP; supports proxy-bypass LAN HTTP RPC (`1.29 ms` loopback) |

\* Tiers marked with `*` were measured under simulated VRAM caps. See [`docs/HARDWARE_MATRIX.md`](docs/HARDWARE_MATRIX.md) ([简体中文](docs/HARDWARE_MATRIX_zh.md)) for the full matrix.

### Planned Support (Roadmap)
- **Non-CUDA Accelerators (`ROCm` / `NPU` / `MPS` / `XPU`)**: Long-term abstraction contracts only (`DeviceRuntime` / `HostMemoryManager` / `KernelDispatcher`); runtime execution currently requires CUDA.

---

## Quick Start

```bash
# 1. Install release package (or editable source: pip install -e ".[dense]")
pip install -U orbit-x2v
# Optional extras: [bnb] for 4-bit Stage-1 encoders, [lingbot] + sdnq for LingBot-30B:
# pip install -U "orbit-x2v[bnb]"
# pip install -U "orbit-x2v[lingbot]" && pip install git+https://github.com/Disty0/sdnq.git

# 2. Hardware/model inspection & self-tests
orbit-x2v probe --human
orbit-x2v probe --scan-dir /path/to/models/minimax-h3 --human
orbit-x2v probe --backend cpu --run-tests --human

# 3. Run MiniMini-H3 / MiniMax-H3 (additional configs: minimini_h3_nvfp4_16g.json,
#    minimini_h3_fastomni_16g.json, minimini_h3_triprism_16g.json, wan22_a14b_16g.json / 12g.json,
#    uma_128g_h3_nvfp4_resident.json)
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

- **Residency Ownership & Telemetry (`v0.6.0`)**: Loaders expose `ownership_mode` (`"auto"`, `"native"`, `"streamed"`; env override `ORBIT_COMFY_OWNERSHIP_MODE`). In `"auto"`, header-first inspection picks native ComfyUI `ModelPatcher`/`aimdo` delegation or OrbitX2V 2-slot block streaming in a single weight load, reporting `residency_owner`, `estimated_vram_peak_mib`, and `estimated_host_peak_mib` (`schema_version = 3`).
- For ComfyUI drag-and-drop nodes, companion-weight discovery (`pi-H3`, `Qwen3-VL-8B` + `ClipProj`), VAE reminders, and native LoRA bypasses, install [`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V).

---

## Demos

> Archived `v0.4.0` comparison MP4s remain in `assets/demos/`, while `v0.6.0` additions store lightweight keyframe contact sheets in `assets/grids/` with full videos hosted on public model cards and GitHub Release assets to keep Git lean.

| Model & Scenario | Preview | Video & Highlights |
| :--- | :---: | :--- |
| **`MiniMini-H3-NVFP4`** (`12.0–12.3 GiB`, Blackwell 2-Shot) | ![MiniMini-H3-NVFP4 2-Shot](assets/grids/minimini_h3_nvfp4_2shot_strip.jpg) | [HF `OrientLuna/MiniMini-H3-NVFP4`](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4) — Native TensorCore NVFP4 (`16 GB` RTX 5060 Ti, `scaled_mm` zero dequant fallback) |
| **`LTX-2.5 22B`** (`1536×896` 2-Stage `x2` on `16 GB` GPU) | ![LTX-2.5 22B 1024p](assets/grids/ltx25_22b_16g_1024p_strip.jpg) | [Release Notes](docs/RELEASE_NOTES_v0.6.0.md) — Mixed/W4A8 `keep=22/48` streamed Base + `x2` Spatial Upscale + Refine (`11.04–11.11 GiB` sampled E2E) |
| **`HunyuanVideo 1.5 FP8`** (`1280×720` I2V, `16 GB` streamed) | ![HunyuanVideo 1.5 720p I2V](assets/grids/hunyuan15_720p_i2v_stream16g_strip.jpg) | [`HARDWARE_MATRIX`](docs/HARDWARE_MATRIX.md) — Single-load block streaming; `auto` delegates `native` cleanly on `20 GB+` GPUs |
| **`Wan2.2 A14B FP8`** (`832×480` T2V Dual-Expert, `16 GB` / `10 GB`) | ![Wan2.2 A14B 480p T2V](assets/grids/wan22_a14b_t2v_stream16g_strip.jpg) | [`COMPATIBILITY_MATRIX`](docs/COMPATIBILITY_MATRIX.md) — `host_evictions=1` + `VaceHintStepCache("auto")` verified down to physical `10 GB` & `16 GB` |
| **`MiniMini-H3-FL2VA`** (`1024×576 × 124f` A+V, `<16G`) | ![MiniMini-H3-FL2VA Blacksmith](assets/grids/minimini_h3_fl2va_blacksmith_strip.jpg) | [FL2VA vs Teacher MP4](assets/demos/minimini_h3_fl2va_blacksmith_compare.mp4) (`2.4 MB`) · [HF Model](https://huggingface.co/OrientLuna/MiniMini-H3-FL2VA) |
| **`MiniMini-H3-Ref2VA`** (`1024×576 × 124f` Multi-Image Speech) | ![MiniMini-H3-Ref2VA Speech](assets/grids/minimini_h3_ref2va_speech_strip.jpg) | [Ref2VA vs Teacher MP4](assets/demos/minimini_h3_ref2va_speech_compare.mp4) (`1.4 MB`) · [HF Model](https://huggingface.co/OrientLuna/MiniMini-H3-Ref2VA) |
| **`MiniMini-H3-Regen2K`** (`1080p` CJK/Hanzi Signage Refine) | ![MiniMini-H3-Regen2K Hanzi](assets/grids/minimini_h3_regen2k_hanzi_strip.jpg) | [Regen2K Schedule Compare MP4](assets/demos/minimini_h3_regen2k_hanzi_compare.mp4) (`3.8 MB`) · [HF Model](https://huggingface.co/OrientLuna/MiniMini-H3-Regen2K) |
| **`LingBot-30B`** (`16 GB` VRAM, zero-swap tight RAM, 3-Shot) | ![LingBot 3-Shot](assets/grids/lingbot_5060ti_16g_3shot_storyboard.jpg) | [3-Shot Lighthouse MP4](assets/demos/lingbot_5060ti_16g_3shot_lighthouse.mp4) (`2.6 MB`) · [Arctic 73f](assets/demos/arctic_73f_3way_vs_orig.mp4) · [Arctic 25f](assets/demos/arctic_25f_12g_vs_orig.mp4) |
| **`MAGI-2-114B`** (`1×` & `2× 48 GB` GPUs, `540p` A+V) | ![MAGI-2 Dual PP=2](assets/grids/magi2_540p_dual48g_pp2_stepcache_50s.jpg) | [Single 48G 3-Way MP4](assets/demos/magi2_540p_single48g_3way_compare.mp4) · [Dual PP=2 StepCache MP4](assets/demos/magi2_540p_dual48g_pp2_stepcache_50s.mp4) |

See [`docs/DEMO_ARCHIVE.md`](docs/DEMO_ARCHIVE.md) for the complete asset catalog.

---

## Technical Documentation & License

- [`docs/COMPATIBILITY_MATRIX.md`](docs/COMPATIBILITY_MATRIX.md) ([简体中文](docs/COMPATIBILITY_MATRIX_zh.md)) — E2E verified checkpoint, Stage-1 encoder & feature matrix
- [`docs/HARDWARE_MATRIX.md`](docs/HARDWARE_MATRIX.md) — Hardware support & measured benchmark matrix
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Package layout, plugin contracts, and execution paradigms
- [v0.6.0 release notes](docs/RELEASE_NOTES_v0.6.0.md) · [v0.5.8 release notes](docs/RELEASE_NOTES_v0.5.8.md) · [v0.5.7 release notes](docs/RELEASE_NOTES_v0.5.7.md) · [`docs/RELEASE_NOTES_v0.5.5.md`](docs/RELEASE_NOTES_v0.5.5.md) · [`docs/RELEASE_NOTES_v0.5.0.md`](docs/RELEASE_NOTES_v0.5.0.md) · [`docs/RELEASE_NOTES_v0.4.3.md`](docs/RELEASE_NOTES_v0.4.3.md) · [`CHANGELOG.md`](CHANGELOG.md) — Release notes & changelog
- [`docs/FRAMEWORK_COMPARISON.md`](docs/FRAMEWORK_COMPARISON.md) — Third-party inference engine benchmark comparisons
- [`docs/DEMO_ARCHIVE.md`](docs/DEMO_ARCHIVE.md) · [`benchmarks/v0.3.0_baselines.json`](benchmarks/v0.3.0_baselines.json)

**License**: Source code is licensed under [Apache-2.0](LICENSE); loaded upstream and community checkpoints remain subject to their respective model licenses.

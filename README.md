<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbitx2v_logo_light.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbitx2v_logo_dark.png">
    <img alt="OrbitX2V" src="assets/brand/orbitx2v_logo_dark.png" width="420">
  </picture>

  <p><strong>Run large video and audio-video models fast on consumer GPUs.</strong></p>

  <p>
    <a href="docs/RELEASE_NOTES_v0.8.0.md">v0.8.0</a>
    &nbsp;·&nbsp;
    <a href="#quickstart">Quick Start</a>
    &nbsp;·&nbsp;
    <a href="https://github.com/OrientLuna/ComfyUI-OrbitX2V">ComfyUI Nodes</a>
    &nbsp;·&nbsp;
    <a href="README_zh.md">简体中文</a>
  </p>
</div>

- **Generates video down to 10 GB physical VRAM.** Verified on a physical 10 GB CMP 90HX across HunyuanVideo 1.5 FP8, Wan2.2 A14B FP8, and MiniMini-H3 + DWD, with automatic block streaming when memory is tight.
- **Engine and quantized weights co-optimized across RTX 30 / 40 / 50 series and CUDA UMA platforms.** On a 16 GB RTX 5060 Ti, 124-frame MiniMini-H3 FL2VA end-to-end latency is **41.0% shorter** (278.27 s → **164.09 s**, 1.70× speedup); in a separate 90-frame FastVAE decode test, peak VRAM drops from 5.40 GiB to **2.47 GiB**.

## Demos

### RTX 5060 Ti · 16 GB

832 × 480 · 124 frames · 20 steps

| Coastal Viaduct at Dawn (FL2VA) | Morning Terminal Arrival (Ref2VA A+V) |
| :---: | :---: |
| <img src="assets/gifs/v070_scene_d_dawn_bridge.gif" width="400" alt="Scene D MiniMini-H3-FL2VA NVFP4 preview"> | <img src="assets/gifs/v070_scene_e_sunrise_terminal.gif" width="400" alt="Scene E MiniMini-H3-Ref2VA NVFP4 English dialogue preview"> |
| **164.09 s** (−41.0% latency · 1.70× E2E) | **166.07 s** (spoken English lip-sync A+V) |

GIF previews omit audio. Full videos with audio are hosted on [Hugging Face](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4).

<a id="models-hardware"></a>

## Supported Models &amp; Hardware

MiniMax-H3, LTX-2.5, HunyuanVideo 1.5, and Wan2.2 all support both ComfyUI nodes and the headless CLI / TUI. LingBot-30B and MAGI-2-114B run via ComfyUI or staged CLI workflows.

| Model Family | Verified VRAM &amp; Memory | Tasks |
| :--- | :--- | :--- |
| MiniMax-H3 / MiniMini-H3 | 10 GB, 12 GB (simulated cap), 16 GB, 20 GB, 24 GB | Video, A+V, reference &amp; refine |
| LTX-2.5 22B | 16 GB, 24 GB, 48 GB | Audio-video, two-stage video |
| HunyuanVideo 1.5 | 10 GB, 16 GB, 24 GB | Text-to-video, image-to-video |
| Wan2.2 A14B | 10 GB, 16 GB | Dual-expert video |
| LingBot-30B | 16 GB, 128 GB unified memory | Multi-shot video |
| MAGI-2-114B | 1 × 48 GB, 2 × 48 GB | Audio-video |

Listed tiers reflect verified checkpoint configurations. Inference currently requires CUDA.

[Compatibility matrix](docs/COMPATIBILITY_MATRIX.md) · [Full hardware matrix](docs/HARDWARE_MATRIX.md)

<a id="quickstart"></a>

## Quick Start

Requires NVIDIA CUDA, ComfyUI, and model weights:

```bash
pip install -U orbit-x2v
orbit-x2v probe --human

export ORBIT_MODELS_DIR=/path/to/models
export ORBIT_COMFYUI_DIR=/path/to/ComfyUI
```

**ComfyUI Nodes**

Install the official [ComfyUI-OrbitX2V](https://github.com/OrientLuna/ComfyUI-OrbitX2V) plugin and select checkpoints and acceleration options directly in your workflow.

**CLI (Model &amp; Prompt)**

```bash
orbit-x2v job quick \
  --model "$ORBIT_MODELS_DIR/patch055/triprism_fullwidth_mixed_w6_w4_svdq32_distilled.safetensors" \
  --prompt "A coastal commuter train crossing a sunlit steel viaduct above turquoise morning waves." \
  --no-stay
```

Press `Ctrl+C` during inference to cancel. See the [Playbooks guide](playbooks/README.md) for reusable JSON templates.

**Pixel TUI**

```bash
orbit-x2v tui
```

<p align="center">
  <img src="assets/tui/v080_tui_preview.png" width="760" alt="OrbitX2V pixel TUI console with live preview"><br>
  <sub>Live diffusion preview, sampling progress, and hardware telemetry in the terminal</sub>
</p>

## Benchmarks

### Physical 10 GB VRAM (Lowest Verified Capacity · CMP 90HX, comparable to RTX 3080 10 GB)

| Model &amp; Setup | Peak Metric &amp; Result |
| :--- | :--- |
| HunyuanVideo 1.5 FP8 · 832 × 480 · 33f | **6.33 GiB** sampling peak, 159.8 s E2E pass |
| Wan2.2 A14B FP8 · 832 × 480 · 33f | **7.02 GiB** sampling peak, dual-expert E2E pass |
| MiniMini-H3 SVDQ + pi-H3 DWD · 640 × 384 · 22f | **8.40 GiB** sampling peak, 50.73 s E2E pass |
| MiniMini-H3 FL2VA SVDQ · 832 × 480 · 56f | **7.46 GiB** sampling peak, 241.13 s E2E pass |

### 16 GB End-to-End and Decode Benchmarks (RTX 5060 Ti · 16 GB)

| Workload | Baseline | Optimized | Measured Gain |
| :--- | ---: | ---: | :--- |
| MiniMini-H3 FL2VA (832 × 480, 124f, 20 steps) | 278.27 s | **164.09 s** | **41.0% shorter latency** (1.70× speedup · 0 fallbacks) |
| MiniMini-H3 Ref2VA A+V (832 × 480, 124f) | 276.93 s | **166.07 s** | **40.0% shorter latency** (1.67× speedup) |
| MiniMax-H3 FastVAE Decode (832 × 480, 90f) | 13.85 s (5.40 GiB) | **3.85 s (2.47 GiB)** | **3.60× speedup** (34.11 dB PSNR) |
| LTX-2.5 22B VAE Decode (1536 × 896, 97f) | 39.93 s (14.77 GiB) | **28.40 s (8.63 GiB)** | **28.9% shorter latency** (−41.6% VRAM) |

### 24 GB Benchmarks (RTX 4090 D · 24 GB)

| Workload | Setup | Latency &amp; Peak VRAM |
| :--- | :--- | :--- |
| TriPrism 8-step (CLI) | 960 × 544 · 65f | **98.77 s** · 15.17 GiB |
| LTX-2.5 22B A+V (Playbook) | 768 × 448 · 65f · 8 steps | **83.86 s** · 20.32 GiB |
| HunyuanVideo 1.5 480p distilled (Playbook) | 832 × 480 · 49f | **59.05 s** · 9.26 GiB |
| ComfyUI · `OrbitX2VFastVAEDecode` | 640 × 384 · 22f | Decode **1.06 s** · 3.50 GiB (0 OOM retries) |

See the [full hardware matrix](docs/HARDWARE_MATRIX.md) for simulated VRAM caps and tight host RAM results. See the [v0.8.0 release notes](docs/RELEASE_NOTES_v0.8.0.md) for headless runtime and cancellation details.

<a id="docs"></a>

## Documentation

| Usage | Internals |
| :--- | :--- |
| [ComfyUI Nodes &amp; Workflows](https://github.com/OrientLuna/ComfyUI-OrbitX2V) | [Architecture](docs/ARCHITECTURE.md) |
| [Playbooks Guide](playbooks/README.md) | [Hardware Matrix](docs/HARDWARE_MATRIX.md) |
| [Compatibility Matrix](docs/COMPATIBILITY_MATRIX.md) | [Changelog](CHANGELOG.md) |

Source code is licensed under [Apache-2.0](LICENSE). Loaded checkpoints remain subject to their upstream licenses.

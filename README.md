<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbitx2v_logo_light.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbitx2v_logo_dark.png">
    <img alt="OrbitX2V" src="assets/brand/orbitx2v_logo_dark.png" width="420">
  </picture>

  <p><strong>Run large video models on consumer GPUs.</strong></p>

  <p>
    <a href="docs/RELEASE_NOTES_v0.6.1.md">v0.6.1</a>
    &nbsp;·&nbsp;
    <a href="#quickstart">Quick Start</a>
    &nbsp;·&nbsp;
    <a href="https://github.com/OrientLuna/ComfyUI-OrbitX2V">ComfyUI Nodes</a>
    &nbsp;·&nbsp;
    <a href="README_zh.md">简体中文</a>
  </p>

  <a href="#benchmarks">
    <picture>
      <source media="(prefers-color-scheme: light)" srcset="assets/brand/hero_v061_light.png">
      <source media="(prefers-color-scheme: dark)" srcset="assets/brand/hero_v061_dark.png">
      <img src="assets/brand/hero_v061_dark.png"
           width="900"
           alt="Physical 10 GB GPU floor verified on HunyuanVideo 1.5 (6.33 GiB), Wan2.2 A14B (7.02 GiB), and MiniMini-H3 + DWD (8.40 GiB); OrbitX2VFastVAEDecode delivers 28.9% faster decode and 41.6% less peak VRAM on LTX-2.5 22B without swapping weights">
    </picture>
  </a>
</div>

OrbitX2V is a video and audio-video diffusion inference engine for ComfyUI and the command line.

- **Automatic VRAM management.** `ownership_mode="auto"` lets ComfyUI manage weights when they fit and switches to block streaming when memory is tight, tested down to 10 GB physical GPUs.
- **Adaptive VAE decoding.** `OrbitX2VFastVAEDecode` picks full-spatial temporal chunking over tiny spatial tiles based on live free VRAM and backs off safely on OOM.

<a id="demos"></a>

## Demos

**One RTX 5060 Ti. 16 GB VRAM.**

| LTX-2.5 22B | MiniMini-H3 FL2VA |
| :---: | :---: |
| <img src="assets/gifs/v061_ltx25_16g_1536p.gif" width="400" alt="LTX-2.5 22B two-stage video generation"> | <img src="assets/gifs/v061_h3_blacksmith_16g.gif" width="400" alt="MiniMini-H3 blacksmith audio-video preview"> |
| 1536 × 896 · 97 frames | 1024 × 576 · 124 frames |
| Two-stage video generation | 5 s audio-video clip (silent GIF preview) |

### MiniMax-H3 quantized VAE fidelity &amp; memory

832 × 480 · 90 frames

| FP16 Baseline | INT8-ConvRot |
| :---: | :---: |
| <img src="assets/grids/v061_vae_fp16.jpg" width="400" alt="FP16 VAE decoded frame"> | <img src="assets/grids/v061_vae_int8.jpg" width="400" alt="INT8-ConvRot VAE decoded frame"> |
| 13.85 s · 5.40 GiB | **3.85 s · 2.47 GiB** |

INT8-ConvRot measures **34.11 dB** PSNR against the FP16 baseline.

[Full demo & video archive →](docs/DEMO_ARCHIVE.md)

<a id="quickstart"></a>

## Quick Start

Using ComfyUI? Install the [official custom nodes](https://github.com/OrientLuna/ComfyUI-OrbitX2V) and drop an example workflow onto your canvas.

### CLI

Requires NVIDIA CUDA, ComfyUI, and model weights:

```bash
pip install -U orbit-x2v
orbit-x2v probe --human
```

Run from a repository checkout using the included `--preset` configs (replace paths for [MiniMini-H3 FL2VA](https://huggingface.co/OrientLuna/MiniMini-H3-FL2VA)):

```bash
orbit-x2v dense \
  --preset configs/minimini_h3_fl2va_svdq_16g.json \
  --models-dir /path/to/models/minimax-h3 \
  --comfyui-root /path/to/ComfyUI \
  --first-frame keyframe.png \
  --prompt "A blacksmith strikes glowing iron in a dimly lit forge." \
  --output outputs/fl2va_out.mp4
```

Output is saved to `outputs/fl2va_out.mp4`. Search `[orbit:perf]` in stdout if you need to trace decode backends or fallback events.

<a id="models-hardware"></a>

## Supported Models & Hardware

| Model Family | Verified Hardware Examples | Tasks |
| :--- | :--- | :--- |
| MiniMax-H3 / MiniMini-H3 | 10 GB, 16 GB, 20 GB | T2V, A+V, Reference & Refine |
| LTX-2.5 22B | 16 GB, 48 GB | Two-stage video generation |
| Wan2.2 A14B | 10 GB, 16 GB | Dual-expert video generation |
| HunyuanVideo 1.5 | 10 GB, 16 GB | Text-to-video, Image-to-video |
| LingBot-30B | 16 GB, 128 GB unified memory | Multi-shot video generation |
| MAGI-2-114B | 1 × 48 GB, 2 × 48 GB | Audio-video generation |

Listed hardware reflects verified checkpoint configurations. Actual VRAM depends on quantization, resolution, and frame count. Inference currently requires CUDA.

[Compatibility matrix](docs/COMPATIBILITY_MATRIX.md) · [Hardware matrix](docs/HARDWARE_MATRIX.md)

<a id="benchmarks"></a>

## Benchmarks

### Low-VRAM &amp; Tight-RAM Floor (Physical 10 GB · Simulated 12 GB* · Tight Host RAM)

| Hardware / Pressure Tier | Model &amp; Setup | Measured Peak / Result |
| :--- | :--- | :--- |
| Physical 10 GB GPU (CMP 90HX) | HunyuanVideo 1.5 FP8 · 832 × 480 · 33 frames | **6.33 GiB** sampling peak, 159.8 s E2E pass |
| Physical 10 GB GPU (CMP 90HX) | Wan2.2 A14B FP8 · 832 × 480 · 33 frames | **7.02 GiB** sampling peak, dual-expert E2E pass |
| Physical 10 GB GPU (CMP 90HX) | MiniMini-H3 SVDQ + pi-H3 DWD | **8.40 GiB** E2E; FL2VA SVDQ auto-routed to streaming (5.00 GiB, 0 MiB leak) |
| Simulated 12 GB* / 10 GB* VRAM | `VramOccupierGuard` lifecycle &amp; OOM-backoff matrix | **33/33 cases passed**; FL2VA **8.08 GiB** &amp; NVFP4 E2E passed under 12 GB* |
| Tight 20–32 GB Host RAM | LTX-2.5 22B (1536 × 896) &amp; LingBot-30B 3-stage CLI | LTX **17.01 GiB** peak host RSS; LingBot **6.42 GiB** RSS with zero swap |

\* Tiers marked `*` were measured under simulated VRAM caps via `VramOccupierGuard` on physical 16 GB hardware.

### Adaptive VAE decoding (RTX 5060 Ti · 16 GB)

| Model &amp; Mode | Warm Decode Time | Peak Alloc VRAM | Speedup |
| :--- | ---: | ---: | ---: |
| LTX-2.5 22B · Whole-clip | 39.93 s | 14.77 GiB | Baseline |
| **LTX-2.5 22B · Adaptive tiled** | **28.40 s** | **8.63 GiB** | **1.41×** |
| MiniMax-H3 · FP16 | 13.85 s | 5.40 GiB | Baseline |
| MiniMax-H3 · Fast 24L BF16 | 3.73 s | 3.94 GiB | 3.72× |
| **MiniMax-H3 · INT8-ConvRot** | **3.85 s** | **2.47 GiB** | **3.60×** |

MiniMax-H3 ran at 832 × 480, 90 frames; LTX-2.5 ran at 1536 × 896, 97 frames. Same-checkpoint adaptive tiling reduces LTX-2.5 decode time by **28.9%** and peak allocated VRAM by **41.6%**.

### Stack LoRAs directly on 4-bit models (no OOM, no slowdown)

Stacking LoRAs on quantized checkpoints typically forces dequantization back to BF16 (spiking VRAM until OOM) or requires slow offline weight merging. OrbitX2V applies multiple LoRAs dynamically on quantized layers with virtually unchanged VRAM and only **3.7%** latency overhead for two stacked LoRAs:

| Configuration (MiniMini-H3-NVFP4 · RTX 5060 Ti) | Sample Time | Peak Alloc VRAM | Overhead |
| :--- | ---: | ---: | ---: |
| Base model | 246.37 s | 12.11 GiB | — |
| +1 LoRA | 255.05 s | 12.11 GiB | +3.5% |
| **+2 Stacked LoRAs** | **255.46 s** | **12.03 GiB** | **+3.7%** |

[MiniMini-H3-NVFP4 weights &amp; samples](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4) · [Full v0.6.1 benchmarks &amp; release notes →](docs/RELEASE_NOTES_v0.6.1.md)

<a id="docs"></a>

## Documentation

| Usage | Internals |
| :--- | :--- |
| [ComfyUI Nodes &amp; Workflows](https://github.com/OrientLuna/ComfyUI-OrbitX2V) | [Architecture](docs/ARCHITECTURE.md) |
| [Compatibility Matrix](docs/COMPATIBILITY_MATRIX.md) | [Hardware Matrix](docs/HARDWARE_MATRIX.md) |
| [Demo &amp; Video Archive](docs/DEMO_ARCHIVE.md) | [Changelog](CHANGELOG.md) |

Source code is licensed under [Apache-2.0](LICENSE). Loaded checkpoints remain subject to their upstream model licenses.

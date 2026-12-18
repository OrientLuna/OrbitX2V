<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbitx2v_logo_light.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbitx2v_logo_dark.png">
    <img alt="OrbitX2V" src="assets/brand/orbitx2v_logo_dark.png" width="420">
  </picture>

  <p><strong>Run large video models on consumer GPUs — fast.</strong></p>

  <p>
    <a href="docs/RELEASE_NOTES_v0.7.0.md">v0.7.0</a>
    &nbsp;·&nbsp;
    <a href="#quickstart">Quick Start</a>
    &nbsp;·&nbsp;
    <a href="https://github.com/OrientLuna/ComfyUI-OrbitX2V">ComfyUI Nodes</a>
    &nbsp;·&nbsp;
    <a href="README_zh.md">简体中文</a>
  </p>

  <a href="#benchmarks">
    <picture>
      <source media="(prefers-color-scheme: light)" srcset="assets/brand/hero_v070_light.png">
      <source media="(prefers-color-scheme: dark)" srcset="assets/brand/hero_v070_dark.png">
      <img src="assets/brand/hero_v070_dark.png"
           width="900"
           alt="Physical 10 GB GPU floor verified on HunyuanVideo 1.5 (6.33 GiB), Wan2.2 A14B (7.02 GiB), and MiniMini-H3 + DWD (8.40 GiB); v0.7.0 Blackwell SageFP8, audio-guarded StepCache, and FastVAEDecode cut MiniMini-H3 E2E generation time by 41.8% (1.72x speedup, 28.4 dB PSNR)">
    </picture>
  </a>
</div>

OrbitX2V is a video and audio-video diffusion inference engine for ComfyUI and the command line.

- **Runs end-to-end down to 10 GB physical VRAM.** `ownership_mode="auto"` lets ComfyUI manage weights when they fit and switches to block streaming when memory is tight, verified across multiple model families on physical 10 GB GPUs.
- **Works across RTX 30 / 40 / 50 series &amp; UMA, up to 41.8% faster E2E.** All CUDA GPUs share prefetch-coupled audio-guarded StepCache and adaptive VAE decoding (`OrbitX2VFastVAEDecode`), with SM120 FP8 attention layered on RTX 50 series while automatically shielding 4–8 step distilled checkpoints.

<a id="demos"></a>

## Demos

**One RTX 5060 Ti. 16 GB VRAM. 41.8% faster end-to-end.**

| Coastal Viaduct at Dawn (FL2VA) | Morning Terminal Arrival (Ref2VA A+V) |
| :---: | :---: |
| <img src="assets/gifs/v070_scene_d_dawn_bridge.gif" width="400" alt="Last Train Scene D MiniMini-H3-FL2VA NVFP4 preview"> | <img src="assets/gifs/v070_scene_e_sunrise_terminal.gif" width="400" alt="Last Train Scene E MiniMini-H3-Ref2VA NVFP4 spoken dialogue preview"> |
| 832 × 480 · 124 frames | 832 × 480 · 124 frames |
| **161.28 s (1.72× E2E)** · 28.42 dB PSNR | **166.07 s (1.67× E2E)** · Spoken English A+V |

### Visual parity at 1.72× speedup (`MiniMini-H3-FL2VA NVFP4`, 20 steps)

832 × 480 · 124 frames · Identical seed, prompt & keyframe

| Baseline (Exact SDPA + FP16 VAE) | v0.7.0 (SageFP8 + AV-Cache + FastVAE) |
| :---: | :---: |
| <img src="assets/grids/v070_scene_d_base.jpg" width="400" alt="Scene D Baseline Exact SDPA + FP16 VAE"> | <img src="assets/grids/v070_scene_d_v070.jpg" width="400" alt="Scene D v0.7.0 Combined Fast Stack"> |
| 276.89 s E2E | **161.28 s E2E (−41.8%)** |

v0.7.0 matches the baseline at **28.42 dB** PSNR (`MAE 0.0217`) while cutting VAE peak VRAM to **2.47 GiB**.

[Full demo & video archive →](docs/DEMO_ARCHIVE.md)

<a id="quickstart"></a>

## Quick Start

Using ComfyUI? Install the [official custom nodes](https://github.com/OrientLuna/ComfyUI-OrbitX2V) and toggle `sage_fp8_attention` / `step_cache_thresh` directly in `OrbitX2VLoadDiT`.

### CLI

Requires NVIDIA CUDA, ComfyUI, and model weights:

```bash
pip install -U orbit-x2v
orbit-x2v probe --human
```

Run from a repository checkout using the included presets (replace paths for [MiniMini-H3-NVFP4](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4)):

```bash
orbit-x2v dense \
  --preset configs/minimini_h3_fl2va_svdq_16g.json \
  --models-dir /path/to/models/minimax-h3 \
  --comfyui-root /path/to/ComfyUI \
  --first-frame keyframe.png \
  --prompt "A train conductor looks over a coastal viaduct at dawn." \
  --output outputs/fl2va_out.mp4
```

Output is saved to `outputs/fl2va_out.mp4`. Search `[orbit:perf]` in stdout only if you need low-level execution-path traces or fallback diagnostics.

<a id="models-hardware"></a>

## Supported Models & Hardware

| Model Family | Verified Hardware Examples | Tasks |
| :--- | :--- | :--- |
| MiniMax-H3 / MiniMini-H3 | 10 GB, 12 GB*, 16 GB, 20 GB | T2V, A+V, Reference & Refine |
| LTX-2.5 22B | 16 GB, 48 GB | Two-stage video generation |
| Wan2.2 A14B | 10 GB, 16 GB | Dual-expert video generation |
| HunyuanVideo 1.5 | 10 GB, 16 GB | Text-to-video, Image-to-video |
| LingBot-30B | 16 GB, 128 GB unified memory | Multi-shot video generation |
| MAGI-2-114B | 1 × 48 GB, 2 × 48 GB | Audio-video generation |

Listed hardware reflects verified checkpoint configurations. Inference currently requires CUDA.

[Compatibility matrix](docs/COMPATIBILITY_MATRIX.md) · [Hardware matrix](docs/HARDWARE_MATRIX.md)

<a id="benchmarks"></a>

## Benchmarks

### Low-VRAM &amp; Tight-RAM Floor (Physical 10 GB · Simulated 12 GB* · Tight Host RAM)

| Hardware / Pressure Tier | Model &amp; Setup | Measured Peak / Result |
| :--- | :--- | :--- |
| Physical 10 GB GPU (CMP 90HX) | HunyuanVideo 1.5 FP8 · 832 × 480 · 33 frames | **6.33 GiB** sampling peak, 159.8 s E2E pass |
| Physical 10 GB GPU (CMP 90HX) | Wan2.2 A14B FP8 · 832 × 480 · 33 frames | **7.02 GiB** sampling peak, dual-expert E2E pass |
| Physical 10 GB GPU (CMP 90HX) | MiniMini-H3 SVDQ + pi-H3 DWD | **8.40 GiB** E2E; FL2VA SVDQ auto-streamed (5.00 GiB, 0 MiB leak) |
| Simulated 12 GB* / 10 GB* VRAM | VRAM-cap lifecycle &amp; OOM-backoff matrix | **33/33 cases passed**; FL2VA **8.08 GiB** &amp; NVFP4 E2E passed under 12 GB* |
| Tight 20–32 GB Host RAM | LTX-2.5 22B (1536 × 896) &amp; LingBot-30B 3-stage CLI | LTX **17.01 GiB** peak host RSS; LingBot **6.42 GiB** RSS with zero swap |

\* Tiers marked `*` were measured under simulated VRAM caps on physical 16 GB hardware.

### v0.7.0 Attention + AV-Guarded StepCache + FastVAE (RTX 5060 Ti · 16 GB)

| Benchmark (MiniMini-H3 NVFP4 · 832 × 480) | Baseline | Optimized | Measured Gain |
| :--- | :---: | :---: | :--- |
| Coastal Viaduct (FL2VA · 124f · 20 steps) | 276.89 s | **161.28 s** | **1.72× E2E** (DiT **1.67×**, VAE **3.48×**, **28.42 dB** PSNR) |
| Terminal Arrival (Ref2VA A+V · 124f · 20 steps) | 276.93 s | **166.07 s** | **1.67× E2E** (6 audio vetoes, `RMS 0.1442` speech preserved) |
| Streamed Prefetch Coupling (`keep=16/50` · 10 steps) | 121.47 s | **50.61 s** | **2.40×** (**42.65 GiB** H2D saved, +0.98% miss penalty) |
| Distilled Guard Check (FastH3-Omni 8-step) | — | **108.25 s** | `vsa_gate_active` + short-step guard (`0` skipped steps) |

### Adaptive VAE Decoding &amp; Zero-Repack Multi-LoRA (RTX 5060 Ti · 16 GB)

| Workload | Baseline | Optimized | Result |
| :--- | ---: | ---: | :--- |
| LTX-2.5 22B VAE (`1536 × 896`, 97f) | 39.93 s (14.77 GiB) | **28.40 s (8.63 GiB)** | **28.9% faster**, **41.6% less VRAM** |
| MiniMax-H3 VAE (`832 × 480`, 90f, INT8-ConvRot) | 13.85 s (5.40 GiB) | **3.85 s (2.47 GiB)** | **3.60× faster**, **34.11 dB** PSNR |
| NVFP4 2-LoRA Stacking (no BF16 dequant) | 246.37 s (12.11 GiB) | **255.46 s (12.03 GiB)** | **+3.7% latency**, `0` dequantize calls |

[MiniMini-H3-NVFP4 weights &amp; samples](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4) · [Full v0.7.0 release notes &amp; cross-family findings →](docs/RELEASE_NOTES_v0.7.0.md)

<a id="docs"></a>

## Documentation

| Usage | Internals |
| :--- | :--- |
| [ComfyUI Nodes &amp; Workflows](https://github.com/OrientLuna/ComfyUI-OrbitX2V) | [Architecture](docs/ARCHITECTURE.md) |
| [Compatibility Matrix](docs/COMPATIBILITY_MATRIX.md) | [Hardware Matrix](docs/HARDWARE_MATRIX.md) |
| [Demo &amp; Video Archive](docs/DEMO_ARCHIVE.md) | [Changelog](CHANGELOG.md) |

Source code is licensed under [Apache-2.0](LICENSE). Loaded checkpoints remain subject to their upstream model licenses.

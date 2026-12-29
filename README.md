<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbitx2v_logo_light.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbitx2v_logo_dark.png">
    <img alt="OrbitX2V" src="assets/brand/orbitx2v_logo_dark.png" width="420">
  </picture>

  <p><strong>Run video and audio-video generation models on consumer GPUs.</strong></p>

  <p>
    <a href="docs/RELEASE_NOTES_v0.9.2.md">v0.9.2</a>
    &nbsp;·&nbsp;
    <a href="#quickstart">Quick Start</a>
    &nbsp;·&nbsp;
    <a href="https://github.com/OrientLuna/ComfyUI-OrbitX2V">ComfyUI Nodes</a>
    &nbsp;·&nbsp;
    <a href="README_zh.md">简体中文</a>
  </p>

  <a href="#benchmarks">
    <picture>
      <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbit_hero_v090_light.png">
      <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbit_hero_v090_dark.png">
      <img src="assets/brand/orbit_hero_v090_dark.png"
           width="840"
           alt="OrbitX2V v0.9.0 Sol-Attn DiT-only benchmarks: RTX 5060 Ti 16 GB 249.89 s to 117.05 s, RTX 4090 D 24 GB 89.35 s to 42.82 s">
    </picture>
  </a>
</div>

- **Adds a ComfyUI-free streaming quantization engine (`v0.9.1–v0.9.2`).** Convert large DiT checkpoints (`MiniMax-H3`, `LTX-2.5 22B`, `Wan2.2 14B`, `HunyuanVideo 1.5`) into stock-ComfyUI `W4A8`/`W6A8`/`NVFP4` weights on consumer GPUs and 31–32 GiB RAM with zero-`mmap` I/O, zero-copy padded header writing, GPU ConvRot + Triton LDLQ, **3-tier `VRAM → RAM → SSD` caching**, **single-pass sequential replay (`5.86×` faster, `9.4×` less SSD read on `LTX-2.5 22B`)**, RAM-first zero-spill state buffers, and transparent `io_estimate` preflight. See the [Quantization Engine guide](docs/QUANTIZATION_ENGINE.md).
- **Adds `Sol-Attn`, `SLA`, and `VSA2` sparse attention (`DiT only`).** Same weights, `832×480`, 124 frames, 20 steps: `RTX 5060 Ti` `249.89 s → 117.05 s`, `RTX 4090 D` `89.35 s → 42.82 s`, `RTX 3080 20 GB` (harness) `571.79 s → 106.35 s`. Note: sparse attention can change composition and motion trajectories.
- **Generate video on a GPU with 10 GB of physical VRAM.** Block streaming ran HunyuanVideo 1.5, Wan2.2 A14B, and MiniMini-H3 FL2VA workflows end to end on a 10 GB CMP 90HX.
- **Run multiple model families from ComfyUI, the CLI, or the terminal UI.** OrbitX2V supports the MiniMax-H3 family, LTX-2.5, HunyuanVideo 1.5, and Wan2.2. Community checkpoints work with supported architectures and checkpoint formats.

## Demos

### RTX 5060 Ti · 16 GB

832 × 480 · 124 frames · 20 steps

| Coastal Viaduct at Dawn (FL2VA) | Morning Terminal Arrival (Ref2VA A+V) |
| :---: | :---: |
| <img src="assets/gifs/v070_scene_d_dawn_bridge.gif" width="400" alt="Scene D MiniMini-H3-FL2VA NVFP4 preview"> | <img src="assets/gifs/v070_scene_e_sunrise_terminal.gif" width="400" alt="Scene E MiniMini-H3-Ref2VA NVFP4 English dialogue preview"> |
| **164.09 s** · SageFP8 + AV StepCache + Comfy-Org INT8-ConvRot VAE | **166.07 s** · English lip-sync; audio guard vetoed 6 skips |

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

**Streaming Quantization (`v0.9.1`)**

```bash
orbit-x2v quantize plan model_bf16.safetensors --solver rtn --format w4a8 --output-dir ./out
orbit-x2v quantize run model_bf16.safetensors -o ./out/model_w4a8.safetensors --solver rtn --format w4a8 --resume --emit-card ./out/MODEL_CARD_SNIPPET.md
```

*Built and published a quantized model with OrbitX2V? Feel free to add the `orbit-x2v` tag or the badge below so others can reproduce and discover it ([browse community models](https://huggingface.co/models?other=orbit-x2v)) — completely optional under Apache-2.0:*

```markdown
[![Quantized with OrbitX2V](https://img.shields.io/badge/Quantized%20with-OrbitX2V-0F172A?style=flat-square)](https://github.com/OrientLuna/OrbitX2V)
```

<p align="center">
  <img src="assets/tui/v080_tui_preview.png" width="760" alt="OrbitX2V pixel TUI console with live preview"><br>
  <sub>Live diffusion preview, sampling progress, and hardware telemetry in the terminal</sub>
</p>

<a id="benchmarks"></a>

## Benchmarks

### `v0.9.1` Streaming Quantization (Zero-`mmap` · Consumer GPUs & 31 GiB RAM)

| Workload & Host | Baseline | Optimized / Result | Memory & Notes |
| :--- | ---: | ---: | :--- |
| `LTX-2.5 22B BF16` (`39.13 → 14.36 GiB`, `rtn w4a8`) · `RTX 3080 20 GB + 31 GiB RAM` | `write_s 33.43 s` | **`115.87 s` total** (`write_s 4.293 s`, `7.8×` NVMe) | `copied_body=false`, `1.38 GiB` RSS / `0.91 GiB` VRAM, `22.732 dB` SQNR |
| `LTX-2.5 22B BF16` (`39.13 GiB`, `NVMe Tier-3` 1-step smoke, `prefetch=1`) · `31 GiB RAM` | OOM (`> 40 GiB` RAM) | **`54.82 s`** (`48` blocks, `35.30 GiB` read) | `VmHWM 9.37 GiB`, `VmSwap 0 kB`, `5.48 GiB` VRAM, `checkpoint_mmaps=0` |
| `Wan2.2 Fun-VACE 14B` FP8 (zero-`mmap` A/B) · `RTX 5060 Ti 16 GB` | `17.24 GiB` RSS | **`1.10 GiB` RSS** (`-93.6%`) | `0.0 MiB` swap, byte-identical `10.44 GiB` output |
| GPU ConvRot + Triton group-16 LDLQ + FP32 Cholesky · `RTX 3080 20 GB` (single-layer) | `2.88 s` / `12.26 s` | **`0.215 s`** (`4096×4096`) / **`1.640 s`** (`4096×16384`) | `13.3×` / `7.5×`, `ΔSQNR = 0.00001 dB` |

### `v0.9.0` Sparse Attention (Same Weights, `DiT only` · 832×480 · 124f · 20 steps)

| GPU &amp; Weight | SDPA Baseline | `Sol-Attn (tau=1.0)` | Peak VRAM | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `RTX 5060 Ti 16 GB` · `FL2VA NVFP4` | 249.89 s | **117.05 s** | 13.11 GiB | `dense_blocks=0–1`, `20.72 dB` PSNR |
| `RTX 4090 D 24 GB` · `FL2VA SVDQ` | 89.35 s | **42.82 s** | 11.36 GiB | `12.83 dB` PSNR (framing/trajectory drift) |
| `RTX 3080 20 GB` · `FL2VA SVDQ` (harness) | 571.79 s | **106.35 s** | 11.50 GiB | Harness baseline |

### Physical 10 GB VRAM (CMP 90HX 10 GB)

| Model &amp; Setup | Peak Metric &amp; Result |
| :--- | :--- |
| HunyuanVideo 1.5 FP8 · 832 × 480 · 33f | **6.33 GiB** sampling peak · 159.8 s E2E |
| Wan2.2 A14B FP8 · 832 × 480 · 33f | **7.02 GiB** sampling peak · dual-expert E2E pass |
| MiniMini-H3 FL2VA SVDQ · 832 × 480 · 56f | **7.46 GiB** sampling peak · 241.13 s E2E |
| MiniMini-H3 FL2VA SVDQ + pi-H3 DWD · 640 × 384 · 22f | **8.40 GiB** sampling peak · 50.73 s E2E |

### LoRA Attach, DiT Sampling, and VAE Decode (RTX 5060 Ti · 16 GB)

| Test | Config A | Config B | Scope |
| :--- | ---: | ---: | :--- |
| MiniMini-H3 FL2VA NVFP4 (832×480, 124f, 20 steps) | 249.89 s (SDPA) | **197.02 s** (SageFP8) | DiT sampling only, same weights |
| MiniMini-H3 FL2VA v1.0 (1024×576, 124f, 20 steps) | Baseline | **1.61×** (SageFP8 + AV StepCache) | End to end, same weights (28.73 dB PSNR) |
| LTX-2.5 22B tiled VAE decode (1536×896, 97f) | 39.93 s (14.77 GiB) | **28.40 s (8.63 GiB)** | VAE decode only (−28.9% time, −41.6% decode VRAM) |

### MiniMini-H3 NVFP4 End-to-End Time (RTX 5060 Ti · 16 GB)

| Test | FP16 VAE Baseline | SageFP8 + AV StepCache + Comfy-Org INT8-ConvRot VAE | Notes |
| :--- | ---: | ---: | :--- |
| Scene D (FL2VA, 832×480, 124f, 20 steps) | 278.27 s | **164.09 s** | End to end |
| Scene E (Ref2VA, 832×480, 124f, 20 steps) | 276.93 s | **166.07 s** | End to end, audio guard vetoed 6 skips |

*H3, 90 frames, VAE decode only*: FP16 VAE takes 13.85 s / 5.40 GiB; Comfy-Org INT8-ConvRot VAE takes 3.85 s / 2.47 GiB.

### 24 GB Benchmarks (RTX 4090 D · 24 GB)

| Workload | Setup | Latency &amp; Peak VRAM |
| :--- | :--- | :--- |
| TriPrism 8-step (CLI) | 960 × 544 · 65f | **98.77 s** · 15.17 GiB |
| LTX-2.5 22B A+V (Playbook) | 768 × 448 · 65f · 8 steps | **83.86 s** · 20.32 GiB |
| HunyuanVideo 1.5 480p distilled (Playbook) | 832 × 480 · 49f | **59.05 s** · 9.26 GiB |
| ComfyUI · `OrbitX2VFastVAEDecode` | 640 × 384 · 22f | Decode **1.06 s** · 3.50 GiB (0 OOM retries) |

See the [v0.9.1 release notes](docs/RELEASE_NOTES_v0.9.1.md) and [Quantization Engine guide](docs/QUANTIZATION_ENGINE.md) for full quantization/calibration metrics and honest negative results, the [full hardware matrix](docs/HARDWARE_MATRIX.md) for simulated VRAM caps and tight host RAM results, and the [v0.8.0 release notes](docs/RELEASE_NOTES_v0.8.0.md) for headless runtime and cancellation details.

<a id="docs"></a>

## Documentation

| Usage | Internals |
| :--- | :--- |
| [ComfyUI Nodes &amp; Workflows](https://github.com/OrientLuna/ComfyUI-OrbitX2V) | [Architecture](docs/ARCHITECTURE.md) |
| [Playbooks Guide](playbooks/README.md) | [Hardware Matrix](docs/HARDWARE_MATRIX.md) |
| [Compatibility Matrix](docs/COMPATIBILITY_MATRIX.md) | [Quantization Engine](docs/QUANTIZATION_ENGINE.md) |
| [v0.9.1 Release Notes](docs/RELEASE_NOTES_v0.9.1.md) | [Changelog](CHANGELOG.md) |

Source code is licensed under [Apache-2.0](LICENSE). Loaded checkpoints remain subject to their upstream licenses; browse companion checkpoints on [OrientLuna on Hugging Face](https://huggingface.co/OrientLuna).

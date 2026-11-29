# OrbitX2V (`orbit-x2v`)

> **Expert-Granularity Tiered VRAM/Host-RAM Streaming Engine for Generative Video & Audio-Video DiT-MoE Models (`< 12 GiB` / `< 16 GiB`)**

Like planets and satellites along inner and outer orbital rings, **OrbitX2V** (Anything-to-Video / Audio-Video) keeps hot experts in inner GPU VRAM (**Tier-1**) while asynchronously streaming cold experts along an outer page-locked host-memory ring (**Tier-2 PinnedArena**) directly into zero-copy fused Triton dequantization kernels.

Unlike block-level or phase-level CPU offload engines built for coarse dual-expert DiTs (such as Wan2.2), **OrbitX2V** targets **fine-grained token-level MoE video transformers** (e.g., **LingBot-Video-MoE-30B-A3B** with `128` experts/layer across `48` layers = `6,144` INT4 experts) without altering a single weight bit:

- **`< 12 GiB` Lossless Mode (`10,390 MiB = 10.15 GiB`)**: Achieves **`latent_max_abs = 0.0` (exact bit-for-bit DiT latent equivalence)** vs `37,458 MiB` Full-VRAM BF16/SDNQ baseline in `94.41s` (`3.92×` faster than `sequential_offload`).
- **`< 16 GiB` Full-73-Frame Accelerated Mode (`15,072 MiB = 14.72 GiB`)**: Completes full 73-frame (`3.04s @ 24fps`) generation in **`177.07–177.28 s`** — **`22.9%` faster than `37,526 MiB` Full-VRAM execution (`229.34–230.25 s`)** via `AdaptiveStepCache`, while preserving fine facial and rigid-body details on both seen and held-out prompts.

---

## 1. Key Architecture

1. **Inner Orbit (GPU Tier-1 Cache) + Pin-Layer-0**: Keeps all `128` experts of Layer 0 plus greedy-allocated static/warm expert slots resident in GPU VRAM (`~3,494 / 6,144` at `16 GiB`; `~2,037 / 6,144` at `12 GiB`).
2. **Outer Orbit (Coalesced `PinnedArena` + 2-Layer Async Ring)**: Non-resident UINT4 experts stay contiguous in page-locked host RAM; missed experts for layer `l+1` prefetch asynchronously into a 2-slot GPU staging ring overlapped with attention + shared MLP compute.
3. **Zero-Copy Hybrid Tiered Triton Dequantization**: Custom Triton kernels ([`orbit_x2v/kernels.py`](orbit_x2v/kernels.py)) read directly from both the Tier-1 GPU resident pool and the Tier-2 ring staging buffer in a single launch (`0.0` numerical diff verified against upstream SDNQ BF16).
4. **AdaptiveStepCache (`Layer 0` Residual Probe)** + **Stage-Isolated Lifecycle** (Stage-1 Qwen3-VL Text Encode → Stage-2 MoE DiT Denoise → Stage-3 Tiled Wan-VAE Decode).

---

## 2. Verified Benchmarks (RTX 4090, `832×480 @ 24fps`, 20 steps)

> Tested unmodified against [`WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static`](https://huggingface.co/WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static) (`robbyant/lingbot-video-moe-30b-a3b`).

| Configuration | Frames | Peak `nvidia-smi` | Generation Time | DiT `latent_max_abs` vs Full-VRAM | Pixel `PSNR` / `SSIM` | Visual Grid |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Full-VRAM Baseline | `25f` | `37,458 MiB` (`36.6G`) | `79.67 s` | Ref | Ref | — |
| **OrbitX2V Lossless `12G`** | `25f` | **`10,390 MiB` (`10.15G`)** | `94.41 s` | **`0.0`** (Exact) | **`52.33 dB` / `0.9994`** | [25f 12G Grid](assets/grids/arctic_25f_lossless_12g_vs_orig.png) |
| **OrbitX2V StepCache `16G`** | `25f` | **`14,710 MiB` (`14.37G`)** | **`70.86 s`** (`-11.1%`) | `2.124` (`cos 0.9834`) | `26.44 dB` / `0.8976` | — |
| Full-VRAM (`arctic`) | `73f` | `37,526 MiB` (`36.65G`) | `229.34 s` | Ref | Ref | — |
| **OrbitX2V Lossless `16G`** | `73f` | **`14,092 MiB` (`13.76G`)** | `252.00 s` | **`0.0`** (Exact) | **`56.23 dB` / `0.9996`** | [73f Arctic Grid](assets/grids/arctic_73f_lossless_16g_vs_orig.png) |
| **OrbitX2V StepCache `16G`** | `73f` | **`15,072 MiB` (`14.72G`)** | **`177.28 s`** (`-22.7%`) | `2.622` (`cos 0.9789`) | `24.84 dB` / `0.8884` | — |
| Full-VRAM (`lanterns`) | `73f` | `37,526 MiB` (`36.65G`) | `230.25 s` | Ref | Ref | — |
| **OrbitX2V StepCache `16G`** | `73f` | **`15,072 MiB` (`14.72G`)** | **`177.07 s`** (`-23.1%`) | `3.160` (`cos 0.9528`) | `20.92 dB` / `0.7102` | [73f Lanterns Grid](assets/grids/lanterns_73f_fastcache_16g_vs_orig.png) |

Side-by-side comparison videos:
- [`assets/demos/arctic_25f_12g_vs_orig.mp4`](assets/demos/arctic_25f_12g_vs_orig.mp4)
- [`assets/demos/arctic_73f_3way_vs_orig.mp4`](assets/demos/arctic_73f_3way_vs_orig.mp4)
- [`assets/demos/lanterns_73f_vs_orig.mp4`](assets/demos/lanterns_73f_vs_orig.mp4)

---

## 3. Quick Start

### Install
```bash
git clone https://github.com/<your-org>/orbit-x2v.git
cd orbit-x2v
pip install -e .
# Requires PyTorch, Triton, diffusers, transformers, sdnq (for WaveCut SDNQ checkpoints), huggingface_hub
```

### Run CLI
```bash
# 12 GiB lossless (<10.2 GiB, exact DiT latent parity)
orbit-x2v run \
  --preset configs/lingbot_lossless_12g.json \
  --prompt "An arctic research rover driving across glowing aurora snowfields." \
  --output outputs/arctic_12g.mp4

# 16 GiB full 73-frame accelerated (~177s)
orbit-x2v run \
  --preset configs/lingbot_fastcache_16g.json \
  --prompt "Lantern-lit rainy street noodle stall at night, rising steam..." \
  --output outputs/lanterns_73f_16g.mp4
```

> Pass `--model-root /path/to/local/model` to use a pre-downloaded snapshot, or omit it to fetch `WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static` via `huggingface_hub`.

### Optional ComfyUI Node
Copy [`comfyui_node/`](comfyui_node) into `ComfyUI/custom_nodes/orbit_x2v_node` (ensure `orbit-x2v` is installed in ComfyUI's Python environment) and use **`OrbitX2V LingBot Generate (<12G / <16G)`**.

---

## 4. Known Constraints & Roadmap

- **Host RAM Requirement**: Non-resident UINT4 experts remain page-locked in system RAM (`~17 GiB` transformer footprint + OS overhead); **`32 GiB+` host RAM** is recommended.
- **8-Step DMD Support (Planned)**: Zero-modification integration with official 8-step `LingBot-Video-MoE-DMD` checkpoints quantized to static UINT4.
- **Dynamic Orbit Migration & LightX2V Integration (Planned)**: Dynamic per-prompt Tier-1 slot promotion and proposing an `"expert"` granularity offload backend to `ModelTC/LightX2V`.

---

## 5. License & Attributions

- Released under **Apache-2.0** ([`LICENSE`](LICENSE)).
- Supports upstream Apache-2.0 weights from [`robbyant/lingbot-video-moe-30b-a3b`](https://huggingface.co/robbyant/lingbot-video-moe-30b-a3b) and static UINT4 packaging from [`WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static`](https://huggingface.co/WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static).

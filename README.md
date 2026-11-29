# OrbitX2V (`orbit-x2v`) · `v0.2.0`

> **Expert-Granularity Tiered VRAM/Host-RAM Streaming Engine for Generative Video & Audio-Video DiT-MoE Models (`< 12 GiB` / `< 16 GiB`)**

Like planets and satellites along inner and outer orbital rings, **OrbitX2V** (Anything-to-Video / Audio-Video) keeps hot experts in inner GPU VRAM (**Tier-1**) while asynchronously streaming cold experts along an outer page-locked host-memory ring (**Tier-2 PinnedArena**) directly into **zero-copy Fused Tiered `W4A16` Triton Grouped GEMM** kernels — requiring zero C++/CUDA compilation.

Unlike block-level or phase-level CPU offload engines built for coarse dual-expert DiTs (such as Wan2.2), **OrbitX2V** targets **fine-grained token-level MoE video transformers** (e.g., **LingBot-Video-MoE-30B-A3B** with `128` experts/layer across `48` layers = `6,144` INT4 experts) without modifying upstream weights:

- **NEW in `v0.2.0` (`--kernel-mode fused_w4a16`, default)**:
  - Replaces `384` per-layer Python `torch.mm(...)` kernel launches, `counts.tolist()` CPU-GPU synchronizations, and `192 MiB` intermediate `bf16_scratch` weight materialization with **GPU-side zero-sync tile scheduling** (`_build_moe_tile_schedule_kernel`) and **in-register UINT4->BF16 L2-swizzled Triton Grouped GEMM** (`_tiered_w4a16_grouped_gemm_kernel`).
  - **12 GiB (`< 10 GiB` peak!)**: `25f` generation drops from `88.37s -> 79.54s` (`-10.0%` at **`10,230 MiB = 9.99 GiB`**), matching the `37,458 MiB` Full-VRAM baseline (`79.67s`) while using **`72.7%` less VRAM**.
  - **16 GiB Full-73-Frame (`14.3 GiB`)**: Completes full 73-frame (`3.04s @ 24fps`) generation in **`167.92–169.42 s`** (`14,592–14,632 MiB` peak `nvidia-smi`, saving `340–488 MiB` VRAM vs `v0.1.0` and **`~26.5%` faster than `37,526 MiB` Full-VRAM**).
- **Exact Bit-Parity Verification Mode (`--kernel-mode cublas_exact`)**: Preserves **`latent_max_abs = 0.0`** bit-for-bit DiT equivalence vs Full-VRAM (`94.41s @ 10,390 MiB` / `88.37s` on warm cache).

---

## 1. Key Architecture

1. **Inner Orbit (GPU Tier-1 Cache) + Pin-Layer-0**: Keeps all `128` experts of Layer 0 plus greedy-allocated static/warm expert slots resident in GPU VRAM (`~3,494 / 6,144` at `16 GiB`; `~2,037 / 6,144` at `12 GiB`).
2. **Outer Orbit (Coalesced `PinnedArena` + 2-Layer Async Ring)**: Non-resident UINT4 experts stay contiguous in page-locked host RAM; missed experts for layer `l+1` prefetch asynchronously into a 2-slot GPU staging ring overlapped with attention + shared MLP compute.
3. **Fused Tiered W4A16 Triton Grouped GEMM (`orbit_x2v/kernels.py`)**: Reads UINT4 `group_size=32` weights directly from both Tier-1 GPU memory and Tier-2 Ring staging in a single autotuned launch (`BLOCK_M=64`, L2 swizzling `GROUP_M=8`), eliminating `192 MiB` of BF16 dequantized weight scratch and per-expert Python `torch.mm` loops.
4. **AdaptiveStepCache (`Layer 0` Residual Probe)** + **Stage-Isolated Lifecycle** (Stage-1 Text Encode → Stage-2 MoE DiT Denoise → Stage-3 Tiled Wan-VAE Decode).

---

## 2. Verified Benchmarks (RTX 4090 Ada, `832×480 @ 24fps`, 20 steps)

> Tested unmodified against [`WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static`](https://huggingface.co/WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static) (`robbyant/lingbot-video-moe-30b-a3b`).

### A. Microbenchmarks (Real Layer-1 50/50 Tier-1/Ring Split, Masked Skewed Routing)
- Single-layer `11,264`-token MoE (`test_orbit_x2v.py`): **`25.962 ms -> 22.083 ms` (`1.18×`)**, `cos = 0.999991`
- Synthetic realistic routing FFN scaling: `small (3,072 tok)` up to **`5.3×`** (`4.95 ms -> 0.93 ms`), `25f (90,112 tok)` **`1.53×`** (`11.23 ms -> 7.32 ms`, `cos = 0.999993`), `73f (244,608 tok)` **`1.11×`** (`21.22 ms -> 19.17 ms`, `cos = 0.999995`).

### B. End-to-End Controlled A/B Benchmarks (vs Full-VRAM `orig_std_*`)

| Configuration | Frames | Peak `nvidia-smi` | Alloc VRAM | Gen Time | vs Full-VRAM Quality | Visual Grid |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| Full-VRAM Baseline | `25f` | `37,458 MiB` (`36.6G`) | `35,141 MiB` | `79.67 s` | Ref | — |
| `v0.1.0` `cublas_exact` `12G` | `25f` | `10,350 MiB` (`10.1G`) | `9,727 MiB` | `88.37 s` | `latent_max_abs = 0.0`, `PSNR 52.33 dB` | [25f 12G Grid](assets/grids/arctic_25f_lossless_12g_vs_orig.png) |
| **`v0.2.0` `fused_w4a16` `12G`** | `25f` | **`10,230 MiB` (`9.99G`)** | **`9,671 MiB`** | **`79.54 s`** (`-10.0%`) | `PSNR 22.88 dB`, `SSIM 0.9682`, `cos 0.9945` | — |
| Full-VRAM (`arctic`) | `73f` | `37,526 MiB` (`36.65G`) | `35,402 MiB` | `229.34 s` | Ref | — |
| `v0.1.0` Lossless `16G` (`arctic`) | `73f` | `14,092 MiB` (`13.76G`) | `13,241 MiB` | `252.00 s` | `latent_max_abs = 0.0`, `PSNR 56.23 dB` | [73f Arctic Grid](assets/grids/arctic_73f_lossless_16g_vs_orig.png) |
| `v0.1.0` StepCache `16G` (`arctic`) | `73f` | `14,972 MiB` (`14.62G`) | `13,823 MiB` | `170.60 s` | `PSNR 24.84 dB`, `SSIM 0.9827`, `cos 0.9933` | — |
| **`v0.2.0` `fused_w4a16` + SC `16G` (`arctic`)** | `73f` | **`14,632 MiB` (`14.29G`)** | **`13,335 MiB`** | **`169.42 s`** | `PSNR 20.68 dB`, `SSIM 0.9545`, `cos 0.9878` | — |
| Full-VRAM (`lanterns`, held-out) | `73f` | `37,526 MiB` (`36.65G`) | `35,402 MiB` | `230.25 s` | Ref | — |
| `v0.1.0` StepCache `16G` (`lanterns`) | `73f` | `15,072 MiB` (`14.72G`) | `13,886 MiB` | `177.07 s` | `PSNR 20.92 dB`, `cos 0.9881` | [73f Lanterns Grid](assets/grids/lanterns_73f_fastcache_16g_vs_orig.png) |
| **`v0.2.0` `fused_w4a16` + SC `16G` (`lanterns`)** | `73f` | **`14,592 MiB` (`14.25G`)** | **`13,349 MiB`** | **`167.92 s`** (`-27.1%`) | `PSNR 16.28 dB`, `frame_cos 0.8512` (crisp detail) | — |

Side-by-side comparison videos (`v0.1.0` parity demos):
- [`assets/demos/arctic_25f_12g_vs_orig.mp4`](assets/demos/arctic_25f_12g_vs_orig.mp4)
- [`assets/demos/arctic_73f_3way_vs_orig.mp4`](assets/demos/arctic_73f_3way_vs_orig.mp4)
- [`assets/demos/lanterns_73f_vs_orig.mp4`](assets/demos/lanterns_73f_vs_orig.mp4)

---

## 3. Quick Start

### Install
```bash
git clone https://github.com/OrientLuna/OrbitX2V.git
cd OrbitX2V
pip install -e .
# Requires PyTorch, Triton >= 3.2, diffusers, transformers, sdnq, huggingface_hub
```

### Run CLI
```bash
# 12 GiB mode (<10 GiB peak, ~79.5s with default fused_w4a16 kernel)
orbit-x2v run \
  --preset configs/lingbot_lossless_12g.json \
  --prompt "An arctic research rover driving across glowing aurora snowfields." \
  --output outputs/arctic_12g.mp4

# Strict bit-exact DiT equivalence mode (latent_max_abs = 0.0)
orbit-x2v run \
  --preset configs/lingbot_lossless_12g.json \
  --kernel-mode cublas_exact \
  --prompt "An arctic research rover driving across glowing aurora snowfields." \
  --output outputs/arctic_12g_exact.mp4

# 16 GiB full 73-frame accelerated (~168-169s)
orbit-x2v run \
  --preset configs/lingbot_fastcache_16g.json \
  --prompt "Lantern-lit rainy street noodle stall at night, rising steam..." \
  --output outputs/lanterns_73f_16g.mp4
```

> Pass `--model-root /path/to/local/model` to use a pre-downloaded snapshot, or omit it to fetch `WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static` via `huggingface_hub`.

### Optional ComfyUI Node
Copy [`comfyui_node/`](comfyui_node) into `ComfyUI/custom_nodes/orbit_x2v_node` (ensure `orbit-x2v` is installed in ComfyUI's Python environment) and use **`OrbitX2VLingBotGenerate (<12G / <16G)`**.

---

## 4. Known Constraints & Roadmap

- **Host RAM Requirement**: Non-resident UINT4 experts remain page-locked in system RAM (`~17 GiB` transformer footprint + OS overhead); **`32 GiB+` host RAM** is recommended.
- **8-Step DMD Support (Planned)**: Zero-modification integration with official 8-step `LingBot-Video-MoE-DMD` checkpoints quantized to static UINT4 (where `fused_w4a16` cuts per-step MoE latency further).
- **Dynamic Orbit Migration & LightX2V Integration (Planned)**: Dynamic per-prompt Tier-1 slot promotion and proposing an `"expert"` granularity offload backend to `ModelTC/LightX2V`.

---

## 5. License & Attributions

- Released under **Apache-2.0** ([`LICENSE`](LICENSE)).
- Supports upstream Apache-2.0 weights from [`robbyant/lingbot-video-moe-30b-a3b`](https://huggingface.co/robbyant/lingbot-video-moe-30b-a3b) and static UINT4 packaging from [`WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static`](https://huggingface.co/WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static).

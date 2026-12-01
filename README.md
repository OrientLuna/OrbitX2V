# OrbitX2V (`orbit-x2v`) · `v0.3.0`

**English** | [简体中文](README_zh.md)

> Run 30B–114B Video & Audio-Video MoE diffusion models on consumer and single-workstation **GPU + Host RAM** setups via expert-granularity tiered streaming and Triton acceleration.

- **30B Video-MoE (`LingBot-Video-MoE-30B-A3B`) on `12–16 GB GPU + 30–32 GB Host RAM`**: Runs `73f @ 832×480` on a real **RTX 5060 Ti 16GB + 30 GiB RAM** (`284.3 s` denoise, `1.62×` faster in `v0.3.0`) and supports continuous **3-shot storytelling** (`219f`, `9.1 s`).
- **114B Audio-Video MoE (`MAGI-2-preview` NVFP4) on `1× or 2× 48 GB GPU + 32–64 GB Host RAM`**: Practical `540p` (`125f` + `44.1 kHz` audio) on **1× 48 GB** (`29.8 s/step`, or **`13.0 GiB` pinned RAM** with `-65%` pruning) and **2× 48 GB `PP=2`** (`23.0 s/step`, `2.41×`) — vs. the `90.2 GiB` community 96 GB baseline.
- **Zero-Build Runtime & ComfyUI Integration**: Pure Python + PyTorch + Triton (no C++/CUDA compilation or checkpoint repacking), with standalone ComfyUI nodes at [`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V).

---

## Demos

| Model & Verified Hardware (`GPU + Host RAM`) | Visual Preview | Video & Highlights |
| :--- | :---: | :--- |
| **LingBot-30B** · `RTX 5060 Ti 16GB + 30 GiB RAM` (`3-Shot`, `219f`) | ![3-Shot Lighthouse](assets/grids/lingbot_5060ti_16g_3shot_storyboard.jpg) | [3-Shot Lighthouse MP4](assets/demos/lingbot_5060ti_16g_3shot_lighthouse.mp4) (`2.6 MB`) · [Arctic 73f](assets/demos/arctic_73f_3way_vs_orig.mp4) · [Arctic 25f `<12G`](assets/demos/arctic_25f_12g_vs_orig.mp4) |
| **MAGI-2-114B** · `1× RTX 4090 48GB + 64 GiB+ RAM` (`540p` A+V) | ![Single 48G StepCache](assets/grids/magi2_540p_single48g_stepcache_30s.jpg) | [Single 48G 3-Way Compare MP4](assets/demos/magi2_540p_single48g_3way_compare.mp4) (`s1` Lossless vs `s2` StepCache vs `s4` `-65%` RAM) |
| **MAGI-2-114B** · `2× RTX 4090 48GB PP=2 + 64 GiB+ RAM` (`540p` A+V) | ![Dual PP=2 StepCache](assets/grids/magi2_540p_dual48g_pp2_stepcache_50s.jpg) | [Dual PP=2 StepCache MP4](assets/demos/magi2_540p_dual48g_pp2_stepcache_50s.mp4) (`50` steps @ `23.0 s/step`, `2.41×`) |

See [`docs/DEMO_ARCHIVE.md`](docs/DEMO_ARCHIVE.md) for the full catalog.

---

## Why OrbitX2V? (Measured Head-to-Head on `LingBot-30B`)

Controlled RTX 4090 benchmark on identical `LingBot-Video-MoE-30B-A3B` (`SDNQ UINT4`, `832×480`, `20` steps, `CFG=3.0`) comparing **OrbitX2V `v0.3.0`** against **`deepbeepmeep/mmgp` (`3.8.2`)** and **`ModelTC/LightX2V`** (`ContiguousBlockTransfer`):

| Engine | `25f @ 12G` Denoise | `73f @ 16G` Denoise | `73f` Peak NVML | Host RSS Peak | `30 GiB / 0 swap` RAM Cap (`73f`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full-VRAM Baseline (`48G`) | `85.3 s` | `228.1 s` | `26.1 GiB` | `20.5 GiB` | — |
| `mmgp` (`pinnedMemory=True`)* | `129.5 s` | `262.0 s` | `19.0 GiB` *(>16G)* | `23.1 GiB` | Pass (`30.0 GiB` ceiling, `255.4 s`) |
| `LightX2V` (`block` offload)* | `83.0 s` | `223.3 s` | **`9.4 GiB`** | `44.3 GiB` | **OOM Killed (`exit 137`)** |
| **OrbitX2V (`exact`, no StepCache)** | **`46.1 s` (`1.80×–2.81×`)** | **`160.4 s` (`1.39×–1.63×`)** | **`13.7 GiB`** | **`16.6 GiB`** | **Pass (`20.2 GiB` peak, `9.8 GiB` free)** |
| **OrbitX2V (`fast` + StepCache)** | — | **`108.4 s` (`2.06×–2.42×`)** | **`14.7 GiB`** | **`16.6 GiB`** | — |

*\*`mmgp` required a `_lock_dtype=None` shim for mixed-dtype SDNQ UINT4; upstream `LightX2V` raises `NotImplementedError` for LingBot CPU offload/SDNQ, so we attached its real `ContiguousBlockTransfer` directly. OrbitX2V's current trade-off is slower cold shard-streaming load (`53–69 s` vs. `10–14 s`). Full methodology & data: [`docs/FRAMEWORK_COMPARISON.md`](docs/FRAMEWORK_COMPARISON.md).*

### When Should You Choose OrbitX2V?
- **Choose `OrbitX2V`** when running **30B–114B fine-grained Video / Audio-Video MoE models** on **1× `12–48 GB` GPU + `30–64 GB` Host RAM** (native `UINT4`/`NVFP4`, zero C++ build, strict VRAM + Host RAM safety).
- **Choose `mmgp` (`Wan2GP`)** for one-line drop-in offloading on **general dense Diffusers pipelines** without model-specific MoE adapters.
- **Choose `LightX2V` / `vLLM-Omni` / `SGLang`** for **multi-GPU serving clusters** (TP/SP/Ulysses) or full-VRAM 4-step distilled dense models.

---

## Core Technical Highlights

1. **Expert-Granularity Tiered Streaming & Deferred DMA**: Keeps hot experts resident in GPU Tier-1 VRAM while prefetching cold experts asynchronously from a double-buffered Tier-2 pinned host ring and overlapping H2D copies behind Self-Attention (`0.001 ms` measured stall on single RTX 4090 `540p`).
2. **Zero-Unpack Quantized Triton Engine + Hardware-Adaptive Fusion**: Executes packed `UINT4` and `NVFP4` grouped MoE GEMMs directly in Triton, probes GPU architecture/cgroup/attention speed at startup (`exact` BF16 or conditional FP8 `fast` mode), and reclaims eliminated DiT activation buffers directly back into Tier-1 expert slots (`2.0×` slots on RTX 5060 Ti 16GB).
3. **Exact 4 KiB Page-Aligned Pinned Host Arena**: Calls `cudaHostRegister` on exact 4 KiB-aligned slabs instead of PyTorch's power-of-2 `CachingHostAllocator`, preventing host RAM OOMs on `30–32 GiB` consumer machines.
4. **Diffusion-Native StepCache & Cold-Tail Pruning**: Skips redundant denoising evaluations cleanly with zero extra VRAM (states offloaded to CPU) and supports trajectory-aware pruning of low-traffic cold experts (`13.0 GiB` Tier-2 RAM on MAGI-2).

---

## Headline Benchmarks & Hardware Matrix

| Model & Setup | Resolution | GPU Peak VRAM | Host RAM (Pinned / Cgroup Peak) | Speed |
| :--- | :---: | :---: | :---: | :--- |
| `LingBot-30B` · RTX 4090 `<12G` | `25f @ 832×480` | `10.0 GiB` NVML | `~12.3 GiB` pinned | `79.5 s` (`SSIM 0.968`) |
| `LingBot-30B` · Real `RTX 5060 Ti 16G` (`v0.3.0` fast) | `73f @ 832×480` | `14.6 GiB` NVML | `13.5 GiB` cgroup (`30 GiB` host) | **`284.3 s` denoise** (`1.62×` faster) |
| `LingBot-30B` · Real `RTX 5060 Ti 16G` (`3-Shot`) | `219f @ 832×480` | `13.7 GiB` NVML | `17.5 GiB` cgroup (`30 GiB` host) | `554.0 s` / shot amortized |
| `MAGI-2-114B` · Single `24G` Probe (`272p`, 4-step VRAM test only)* | `448×256` A+V | `20.0 GiB` alloc | `52.9 GiB` pinned | `10.3 s/step` |
| `MAGI-2-114B` · Single `48G` StepCache (`540p`) | `896×512` A+V | `43.3 GiB` alloc | `37.2 GiB` pinned | `29.8 s/step` (`1.86×` vs `55.4s` lossless) |
| `MAGI-2-114B` · Single `48G` Pruned-60% (`540p`) | `896×512` A+V | `43.5 GiB` alloc | **`13.0 GiB` pinned (-65%)** | `29.9 s/step` (`1.85×`) |
| `MAGI-2-114B` · Dual `48G PP=2` StepCache (`540p`) | `896×512` A+V | `43.2 / 33.9 GiB` | `10.0 GiB` pinned (`5.7 + 4.4 GiB`) | **`23.0 s/step` (`2.41×`)** vs `90.2 GiB` `96G` ref |

**Minimum & Recommended Hardware (`GPU VRAM + System RAM`)**:
- **LingBot-30B (`12–24 GB VRAM + >= 32 GB System RAM`)**: Runs reliably on `12–16 GB` GPUs (`30 GiB` host, zero swap); `24 GB` GPUs (RTX 3090 / 4090) benefit from higher Tier-1 hot-expert residency for faster generation.
- **MAGI-2-114B (`1× / 2× 48 GB VRAM`)**: Practical `540p` generation needs `48 GB VRAM` + **`>= 64 GB` System RAM** for lossless, or **`>= 32 GB` System RAM** with `Pruned-60%` (`13.0 GiB` pinned Tier-2).
- **Known Limitations**:
  - *\*`MAGI-2` `24G / 272p` (`448×256`) is a **4-step VRAM feasibility probe only** — native `MAGI-2-preview` `272p` outputs are dark/blurry and **not suitable for production**; practical `MAGI-2` generation requires **`48 GB` VRAM (`540p`)**.*
  - *Cold shard-streaming load for LingBot-30B takes `53–69 s` on tight `30 GiB` hosts (slower than high-RAM `mmgp` / `LightX2V` preloads of `10–14 s`).*
  - *Both LingBot-30B and MAGI-2-114B currently require `>= 32 GB` System RAM (minimum with `Pruned-60%` on MAGI-2) for Tier-2 pinned expert storage.*

---

## Quick Start

```bash
pip install -e .

# Inspect presets and detected GPU + Host RAM capacity
orbit-x2v info

# Run LingBot-30B (<12 GB or <16 GB VRAM)
orbit-x2v run --preset configs/lingbot_fastcache_16g.json --prompt-file prompt.json --output outputs/out.mp4

# Pure-CPU capacity planning for MAGI-2-114B (single 48G or dual PP=2)
orbit-x2v magi2-plan --paradigm single --vram-budget-gb 44 --activation-reserve-gb 12.0
orbit-x2v magi2-plan --paradigm dual_pp --split-layer 22 --vram-budget-gb 44 --vram-budget-gb-gpu1 38
```

For ComfyUI integration, use the standalone custom node repository: [`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V).

**Third-Party Checkpoints & Extensibility**:
- **Same-architecture weights**: Community fine-tunes, merged LoRAs, and third-party `safetensors` / `SDNQ-UINT4` / `NVFP4` checkpoints on supported backbones run out of the box with no repacking.
- **New MoE architectures**: Import model-agnostic primitives directly from `orbit_x2v` (`TieredExpertStore`, `LayerStreamingEngine`, `ExactPinnedPool`, `AdaptiveStepCache`, Triton fusion kernels) via a lightweight adapter (~150–300 LOC).

---

## Roadmap (`v0.4.0+`)

1. **Declarative `GenericSafetensorsMoEAdapter`**: Config-driven expert tensor & router mapping for third-party BF16/FP8/INT4/NVFP4 `safetensors` MoE checkpoints with zero custom Python adapter code.
2. **Online Dynamic Hot-Expert Re-placement**: Adapt Tier-1 slot assignments per layer at runtime from live routing histograms, eliminating timestep/prompt drift without offline profiling.
3. **Demand-Only Cold DMA**: Skip transferring `0`-token cold experts dynamically prior to PCIe H2D staging to slash bus traffic further.
4. **Dynamic Cold-Tail Pruning & Re-routing**: Drop extreme long-tail cold expert routes on the fly and renormalize weights onto resident hot experts for tighter Host RAM budgets and faster MoE steps.
5. **1080p Stage-2 Refiner Offloading**: Bring MAGI-2 `1920×1088` Stage-2 Refiner within single `48 GB` VRAM and expand unified support to additional Video & Audio-Video MoE architectures.

**Detailed Docs**: [`FRAMEWORK_COMPARISON.md`](docs/FRAMEWORK_COMPARISON.md) · [`RELEASE_NOTES_v0.3.0.md`](docs/RELEASE_NOTES_v0.3.0.md) · [`DEMO_ARCHIVE.md`](docs/DEMO_ARCHIVE.md) · [`DENSE_AND_SPARSE_OVERVIEW.md`](docs/DENSE_AND_SPARSE_OVERVIEW.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`v0.3.0_baselines.json`](benchmarks/v0.3.0_baselines.json)

**License**: Source code is licensed under [Apache-2.0](LICENSE); third-party model weights remain subject to their respective upstream licenses.

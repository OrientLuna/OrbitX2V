# Dense + Sparse Video/AV Diffusion Convergence Summary (`v0.3.0-preview`)

This note freezes the validated baselines, runtime deliverables, and next-stage optimization plans across both the **Dense** and **Sparse MoE** routes.

---

## Route A · Dense Route (`MiniMax-H3 FL2VA`, `< 16 GiB`)

- **Model Deliverable**: `MiniMax-H3-FL2VA-Pruned-MixPrec-SVDQuant` (`8.661 GiB` diffusion backbone).
- **Method**: Layer-sensitivity mixed precision (`30/50` `W4A8` + `20/50` `W3A8` Attention), middle-block FFN width pruning (`blocks 10..24`, `14336 -> 8960`), and `100` sparse `rank=16` SVDQuant bypasses (`attn.qkv_proj` + `mlp.fc1`), preserving native fused `SwiGLU+INT8` CUDA kernels on `out_proj` / `fc2`.
- **Headless Runtime & ComfyUI Node**:
  - Standalone CLI runtime (`orient-video-infer`, preset `configs/dense_h3_v2_svd_16g.json`, `orient-video dense`) isolating Stage-1 (Qwen3-VL) → Stage-2 (DiT) → Stage-3 (Video/Audio VAE).
  - ComfyUI custom node `LoadPrunedH3UNET` + ready workflow `minimax_h3_fl2va_16g_i2v.json`.
- **Verified `1024×576 × 124f (5.17s)` Performance (`20` steps `euler`)**:
  - Peak physical VRAM: **`15,726–15,728 MiB`** (down from `26,798–26,800 MiB` `Orig INT8`, **`-41.3%`**).
  - End-to-end latency: **`180.70–191.99 s`** (vs `202.78–211.86 s` original INT8).
- **Archived Negative Lesson (`V3-12G / V3-8G`)**: Pushing `36/50` layers down to `W3A8` + head pruning collapsed rigid-body motion and physics (`PSNR 18.1–18.6 dB` masked by static backgrounds). Future `< 12 GiB` dense inference must offload full `V2-SVD` blocks asynchronously rather than cutting model capacity further.

---

## Route B · Sparse MoE Route (`OrbitX2V v0.3.0-preview`)

### B.1 Consumer `< 12 GiB / < 16 GiB` (`LingBot-Video-MoE-30B-A3B-UINT4`)
- **Verified Hardware**: RTX 4090 (budgeted `12G`/`16G`) and **RTX 5060 Ti 16GB (`sm_120`, `30 GiB` Host RAM)**.
- **Key Low-RAM Fixes Integrated in `v0.3.0`**:
  - `orbit_x2v/pinned_memory.py`: 4 KiB-aligned `ExactPinnedPool` using `cudaHostRegister` (eliminating `23.5 GiB -> 12.3 GiB` power-of-2 `CachingHostAllocator` bloat), `fadvise_dontneed`, and `malloc_trim(0)`.
  - `LingBotMoEAdapter.from_pretrained(..., low_ram_streaming=True)`: `init_empty_weights()` backbone-first load + shard-by-shard expert streaming + `POSIX_FADV_DONTNEED`.
- **Verified Real 16G Results (`5060 Ti 16G`, `832×480 @ 24fps`, `73f`)**:
  - Lossless: `12,838 MiB` peak NVML, `685.49s` Stage-2 denoise, `17.76 GiB` cgroup peak, `4.14 GiB` min host free (`0` swap).
  - FastCache: `14,058 MiB` peak NVML, `461.20s` Stage-2 denoise (`-32.7%`, `14/40` skipped, `PSNR 25.94 dB`, `SSIM 0.8864`).
  - 3-Shot Storyboard (`219f`, `9.125s`): `1,661.94s` total (`553.98s`/shot amortized, `44/120` skipped, `14,038 MiB` peak NVML).

### B.2 `48 GiB` Single-GPU & Dual-GPU `PP=2` (`MAGI-2-preview` 114B NVFP4)
- **Key Innovations**:
  - Zero-unpack nibble-transpose NVFP4 loader (`0` bit-diff) + Ada (`sm_89`) fused Tiered NVFP4 Triton Grouped GEMM (`orbit_x2v/kernels_nvfp4.py`).
  - Parallel CPU unswizzle & shard loading (**`185s -> 28.5–62.2s`**).
  - CPU-offloaded `AdaptiveStepCache` (`orbit_x2v/step_cache.py`, `-3.15 GiB` VRAM on single GPU at `540p`).
  - Dual-GPU `PP=2` + Overlapped CFG (`split_layer=22`, asymmetric per-GPU VRAM budgets, per-thread `@torch.inference_mode()`, isolated `Magi2DataProxy`, sequential Step-0 warmup).
- **Verified `540p` (`896×512`, `10s / 125f`) Baselines**:
  - Single 48G Lossless (`30` steps): `55.42 s/step`, `46.46 GiB` peak alloc (`40.6%` Tier-1 experts).
  - Single 48G StepCache (`30` steps, `0.08`): **`29.84 s/step` (`1.86×` speedup)**, **`43.31 GiB`** peak alloc, `22/60` (`36.7%`) skipped, **`24.835 dB` PSNR / `0.97625` SSIM / `0.98896` Cosine** vs lossless.
  - Dual 48G PP=2 Lossless (`50` steps denoise): **`34.04 s/step` (`1.63×` speedup)**, `43.20 GiB` / `33.97 GiB` peak alloc (`81.6%` / `82.8%` Tier-1).
  - Dual 48G PP=2 StepCache (`50` steps, `0.10`): **`23.01 s/step` (`2.41×` speedup)**, `43.20 GiB` / `33.91 GiB` peak alloc, `42/100` (`42.0%`) skipped, `audio_rms = 0.000921`.
- **Stage-2 Refiner Constraint (Known Limitation)**:
  - Official `1920×1088` Refiner OOMs single 48G (`>52.5 GiB` activation peak); downscaled `1280×720` Refiner succeeds (`496.36s`, `43.50 GiB`) but shows slight high-contrast edge haloing and is excluded from demos.

---

## Single-GPU + Host RAM Deep Optimization Results (`v0.3.0` -> `v0.4.0` Preview)

Empirical hardware profiling & Pareto sweep on `1× RTX 4090 48G` (`MAGI-2-preview` 114B, `SDPA`, `deterministic=True`):
1. **Deferred DMA Wait (`on_layer_start` → `run_moe`)**: Waiting on `dma_done` immediately before the Triton MoE kernel lets `357.0 ms` of Attention + Router completely hide PCIe H2D streaming (`0.001 ms` / `0.0%` stall), cutting single-GPU lossless `540p` latency from `55.42 s/step` (`s1`) → **`43.85 s/step`** (`p1`, **`1.26×` lossless speedup**). Note: FP32 `atomicAdd` scatter (`deterministic=False`) was tested and **rejected** (`moe` slowed by `+57.6 ms/layer` due to `sm_89` hot-expert atomic contention).
2. **Trajectory-Aware Non-Uniform Hot Placement (`plan_magi2_pruned_placement`)**: Using full 30-step routing statistics raises trajectory-wide Tier-1 hit rate from `34.71%` → **`70.76%` (`2.04×`)** (`s3` with 4-step prior achieved `53.84%`, `24.16 dB PSNR`, `0.9871 Cosine`).
3. **Cold-Tail Pruning (`keep_expert_fraction=0.60`, `s4`)**: Covers `91.13%` of full-trajectory tokens while dropping Tier-2 pinned RAM **`-65%` (`37.15 GiB → 12.99 GiB`)**, load time **`49.33s`** (`23.6s` warm), denoise **`29.94 s/step`** (`1.85×`), `19.79 dB PSNR / 0.9663 Cosine` with clean visual frames.
4. **Tier-1-Only Zero-Offload (`tier1_only=True`, `s5`)**: Cold load **`14.81s`**, **`0.0 GiB` Tier-2 RAM**, `0` PCIe DMA, denoise **`28.80 s/step`** (`1.92×`), `17.19 dB PSNR / 0.9385 Cosine`.
5. **Single-24G Consumer Lossless (`p5`, `448×256`, budget `22G`)**: **`19.99 GiB` alloc / `20.66 GiB` reserved**, `10.32 s/step` (`9.80s` warm), and cross-resolution (`540p → 272p`) Tier-1 hit rate jumps **`4.81×`** (`7.05% → 33.89%`).

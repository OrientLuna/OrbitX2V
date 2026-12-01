# OrbitX2V `v0.3.0` Release Notes

**OrbitX2V `v0.3.0`** expands from `<12G / <16G` LingBot-Video-MoE streaming into a unified **hardware-adaptive DiT-MoE acceleration + tiered streaming engine** covering both **`LingBot-Video-MoE-30B-A3B`** (`UINT4`, `6,144` experts) and **`MAGI-2-preview-114B`** (`NVFP4`, `110,592` experts + audio-video joint generation), validated end-to-end on real consumer hardware (`RTX 5060 Ti 16GB` + `30 GiB` Host RAM) and workstation Ada GPUs (`RTX 4090 48GB` Single & Dual `PP=2`).

---

## Highlights

### 1. LingBot-Video-MoE-30B-A3B (`832×480 @ 24fps`, Real `RTX 5060 Ti 16GB` + `30 GiB` RAM)
- **Hardware-Adaptive + Triton Fusion Stack (Opt A / B / C)** (`orbit_x2v/fusion_kernels.py`, `hardware.py`, `adapters/lingbot.py`):
  - **Single DiT Forward**: `16,632.1 ms → 10,781.66 ms` (**`1.543×`** in `fast` mode; **`1.238×`** / `13,432.11 ms` in exact BF16 mode; FP8 vs exact single-step cosine **`0.999603`**).
  - **20-Step 73f Denoising (`StepCache=0.1`, `14/40` skips)**: `460.993 s → 284.316 s` (**`1.621×` faster / `-38.3%`**).
  - **Memory & Bus Relief**: Scalar `temb6` reclaims `~4.29 GiB` redundant activation VRAM, doubling Tier-1 GPU expert residency **`1,655 → 3,301 / 6,144` (`2.0×`)** and cutting cold PCIe DMA **`320.56 GB → 203.02 GB` (`-36.7%`)**, peaking at **`14,950 MiB` NVML** and **`13.46 GB` host cgroup** (`0` swap, `0` OOM).
- **Exact 4 KiB Pinned Memory (`ExactPinnedPool`) + Continuous 3-Shot Storytelling**:
  - Eliminates PyTorch `CachingHostAllocator` power-of-2 padding bloat (`23.5 GiB → 12.3 GiB`), enabling a full **3-shot causal lighthouse sequence (`219` frames, `9.125 s`)** in `1,661.94 s` (`553.98 s`/shot amortized) on a real `16 GB` GPU (`14,038 MiB` NVML peak).

### 2. MAGI-2-preview-114B NVFP4 (`896×512 @ 12.5fps` Audio+Video, vs `90.2 GiB` Community 96GB Ref)
- **Single-GPU `24G` Lossless Support (`272p`, `vram_budget=22G`)**: Runs 114B MAGI-2 end-to-end at **`19.99 GiB` alloc / `20.66 GiB` reserved** (`10.32 s/step`), proving `<24 GiB` consumer GPU viability. Cross-resolution (`540p → 272p`) hot placement improves Tier-1 hit rate **4.81×** (`7.05% → 33.89%`).
- **Single-GPU `48G` (`540p`, `125f` + `44.1 kHz` audio)**:
  - **Deferred DMA Wait (`on_layer_start → run_moe`)**: Hides PCIe H2D transfer completely behind `357.0 ms` Attention (`0.001 ms` / `0.0%` stall), improving lossless speed from `55.42 s/step → 43.85 s/step` (**`1.26×` lossless**).
  - **CPU-Offloaded `AdaptiveStepCache`**: `29.84 s/step` (**`1.86×`**, `43.31 GiB` peak alloc, **`24.84 dB` PSNR / `0.9890` Cosine**).
  - **Trajectory-Aware Cold-Tail Pruning (`keep_expert_fraction=0.60`)**: Cuts Tier-2 Host RAM by **`-65%` (`37.15 GiB → 12.99 GiB`)**, loads in `49.33 s` (`23.6 s` warm), denoises at **`29.94 s/step` (`1.85×`)** with clean visual output (`19.79 dB` PSNR / `0.9663` Cosine).
- **Dual-GPU `PP=2` + Overlapped CFG (`2× RTX 4090 48G`)**:
  - `34.04 s/step` lossless (`1.63×`) and **`23.01 s/step` (`2.41×`)** with `StepCache=0.10` (`28.5–62.2 s` parallel shard load vs `185 s` sequential).

---

## Known Constraints & Verified Trade-offs
1. **MAGI-2 Stage-2 Refiner**: Unoffloaded `1920×1088` Refiner exceeds a single `48 GB` GPU (`>52.5 GiB` OOM); downscaled `1280×720` Refiner exhibits mild high-contrast edge haloing on fast motion and is omitted from public demos.
2. **Tier-1-Only Zero-Offload (`s5`)**: Achieved `14.81 s` load and `0.0 GiB` Host RAM at `28.80 s/step`, but dropped pixel fidelity (`17.19 dB` PSNR / `0.9385` Cosine) and is excluded from public visual demos; **`prune60` (`12.99 GiB` RAM)** is recommended when host RAM is constrained.
3. **Empirically Rejected Optimizations**: BF16 pre-dequantization of SDNQ linear layers (`+1.4 GiB`, `~1.00×`), dual-gate `w1+w3` SwiGLU fusion (`0.999×`), and FP32 `atomicAdd` MoE scatter (`+57.6 ms/layer` slower on `sm_89`).
4. **Raptor Lake (i9-14900K) Stability**: Pinning long multi-threaded CPU/GPU runs to E-cores (`taskset -c 16-31`) avoids favored P-core boost segfaults.

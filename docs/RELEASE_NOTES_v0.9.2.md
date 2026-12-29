# OrbitX2V `v0.9.2` Release Notes

**English** | [简体中文](RELEASE_NOTES_v0.9.2_zh.md)

> This release upgrades the streaming quantization calibration pipeline to a **3-tier `VRAM -> Host RAM -> SSD` caching hierarchy**, adds **single-pass sequential block replay** (`--calibration-strategy {auto,multipass,sequential}`), introduces a **RAM-first `BoundedStateStore`** that eliminates intermediate state disk writes when host RAM suffices, exposes **transparent disk I/O preflight estimates (`io_estimate`)**, and fixes `MiniMax-H3` NVMe Tier-3 resident/AdaLN dtype alignment. Real-GPU end-to-end validations are reported honestly across both `MiniMax-H3` (`SingularityV3-x-10ErosMax-Ref2VA`) and `LTX-2.5 22B` (6-scene calibration on physical `RTX 3080 20 GiB + 31 GiB RAM` + `RTX 5060 Ti 16 GiB` inference check).

---

## What's New

### 1. 3-Tier Calibration Caching (`VRAM -> Host RAM -> SSD`) & Hybrid Hessian Pool
- **`NVMeBlockStreamer` (`orbit_x2v/comfy_bridge/nvme_calibration.py`)**: Upgraded from single-block streaming to a bounded 3-tier hierarchy:
  - **Tier-1 GPU VRAM prefix pinning (`pinned_vram_bytes`)**: keeps leading blocks resident on GPU with zero I/O, H2D, or release overhead across steps/passes.
  - **Tier-2 Host-RAM block cache (`pinned_ram_bytes`)**: caches overflow blocks in host RAM before falling back to Tier-3 SSD streaming; lookahead prefetch automatically skips already-cached Tier-1/Tier-2 blocks.
  - **Tier-3 SSD streaming**: used only when combined VRAM + host RAM cannot hold all blocks.
- **`plan_tier3_calibration_budget(...)` & `GenericBlockHessianCollector`**: Removes the hardcoded `force_cpu_accum=True` limit under `nvme` calibration and assigns per-block Hessian accumulators across GPU VRAM and host RAM (with automatic CUDA OOM fallback to CPU).

### 2. Single-Pass Sequential Block Replay (`--calibration-strategy`)
- Added `--calibration-strategy {auto,multipass,sequential}` (default `auto`) to `orbit-x2v quantize run`.
- When eligible (`is_sequential_replay_eligible`: contiguous homogeneous blocks), Stage 1 captures inputs at `block[start_b]` using Tier-1 VRAM + Tier-2 Host-RAM caching, and Stage 2 replays each block `start_b..end_b` once synchronously with `weights_only=True`-safe state serialization (supporting `CompressedTimestep`, `.clone()` protection against in-place tuple mutations, `transformer_options` sanitization with automatic fallback to hybrid multi-pass, and partial cache resume).
- **Real-GPU Benchmark (`RTX 3080 20 GiB + 31 GiB RAM`, `39.13 GiB LTX-2.5 22B BF16`, 6 scenes × 4 steps, 12-block slice `0..11` vs `7`-pass baseline `task-17680`):**

| Metric | Prior `NVMe Tier-3` (7-pass, 48 blk) | `v0.9.2` `sequential` + Tier-1 Pinning (12 blk measured / 48 blk extrap.) | Delta |
| :--- | ---: | ---: | :---: |
| Calibration wall-clock | `7,309.1 s` (`2h 01m 49s`) | `692.5 + 138.9 s` → **`1,248.1 s` (`20.8 min`)** extrap. | **`5.86×` faster (`-82.9%`)** |
| NVMe read volume | `5,810.2 GiB` (`8,065` loads) | `590.7 GiB` → **`~618 GiB`** extrap. | **`9.4×` less read** |
| Stage-1 step speed (`BF16`) | `42.5 s/it` (`0` pinned) | **`28.2 s/it`** (`15` pinned / `10.81 GiB` VRAM) | **`1.51×` faster** |
| Stage-2 Hessian device | CPU RAM + D2H | **`12 / 12` blocks on GPU** (`11.6 s/blk`) | zero D2H stall |
| Peak host RAM (`VmHWM` / `VmSwap`) | `19.63 GiB` / `~0` | **`4.786 GiB`** / `0.911 GiB` (residual OS pages) | `-75.6%` peak RAM |
| **Hessian parity** (`0, 3, 6, 9, 11`) | baseline | **`min_cos = 1.00000000`**, **`max_rel_l2 = 1.9e-06`** | exact match |

### 3. RAM-First `BoundedStateStore` & Transparent I/O Preflight (`io_estimate`)
- Added `BoundedStateStore` shared by `quantize_calibrate.py` and `quantize_h3.py`: keeps intermediate activation states in host RAM (`mode="ram"`, **`disk_write_gib=0.0`**, zero spill directory created) when RAM headroom suffices, and spills atomically to disk (cleaned up on exit) only under tight memory.
- Added `io_estimate` to `estimate_quantize_plan(...)` and `orbit-x2v quantize plan` CLI output (plus startup info logs on `run`). On `LTX-2.5 22B BF16`, `quantize plan` reports **`hessian_cache_write=91.50 GiB`** (vs `92 GiB` actual, `<0.6%` error), `output_write=14.35 GiB`, and notes that streaming SSD reads do not consume TBW while reusing `--hessian-cache-dir` avoids rewriting Hessian caches.

### 4. `MiniMax-H3` NVMe Tier-3 Alignment & Real Consumer-GPU Validations
- Fixed `build_nvme_calibration_model()` resident tensor materialization to match ComfyUI `copy_()` dtype semantics (`video_patch_proj` / `audio_patch_proj` `float32`) and preserved `t_emb` dtype aligned to `blk.adaln_proj.linear.weight.dtype` during `MiniMax-H3` replay.
- **`SingularityV3-x-10ErosMax-Ref2VA` (`37.54 GiB BF16`, `RTX 5060 Ti 16 GiB + 30 GiB RAM`)**:
  - All 4 variants quantized with `200/200` layers, `0` skipped, `verify --compare-source` `PASS`, `swap_delta=0.0 MiB` (`convrot_ldlq w4a8` peak RSS `5.81 GiB`, peak VRAM `3.27 GiB`).
  - 3 unseen Ref2VA scenes (`832×480×124f`, 20 steps vs `INT8 ConvRot` teacher, `12/12` `nonfinite=0`, `clip=0.0`):
    - `kagura_yorozuya`: `convrot_ldlq_hybrid_w6` **`24.32 dB / v_corr 0.9621 / aEnv 0.9524`** (`243.6 s`), `convrot_ldlq_w4a8` **`21.28 dB`** (`243.7 s`), vs zero-calib `rtn_w4a8` `14.86 dB` (`243.7 s`) and uncalibrated-mid `hybrid_nvfp4_w6` `14.57 dB` (`235.2 s`, `scaled_mm_nvfp4=4560`, `dequant=0`).
    - `scene_d_v4`: `hybrid_nvfp4_w6` **`22.40 dB`** (`rms=1.589`), `convrot_ldlq_w4a8` `21.27 dB` (`aEnv=0.9626`), `convrot_ldlq_hybrid_w6` `21.21 dB` (`aEnv=0.9847`), `rtn_w4a8` `20.54 dB`.
    - `scene_d_bridge`: wide-shot perspective bifurcation across all 4 variants (`14.00–14.23 dB`, crisp visual outputs).
- **`LTX-2.5 22B BF16` 6-Scene (`RTX 3080 20 GiB + 31 GiB RAM` → `RTX 5060 Ti 16 GiB`)**:
  - Unseen holdout vs `BF16` teacher (streamed via Tier-1 pinning: `15` blocks / `10.81 GiB`, `VmHWM=16.84 GiB` vs stock `79.36 GiB`):
    - `holdout_02_platform`: flipped from 2-scene `-1.63 dB` to **`+3.75 dB` (`23.79 dB` W4A8)** and **`+4.68 dB` (`24.72 dB` hybrid_w6)** vs `rtn_w4a8` `20.04 dB`.
    - `holdout_01_robot` (honest mixed delta): `convrot_ldlq_w4a8` `17.63 dB` / `hybrid_w6` `18.40 dB` vs `rtn_w4a8` `19.33 dB` (visual shift in background layout and motion phase; RTN collapsed quiet audio `teacher_rms=0.00228` to `rms_ratio=0.485` while `ldlq` kept `1.18–1.24`).
  - Stock-ComfyUI `RTX 5060 Ti 16 GiB` inference check (`768×448×65f`, 8 steps, zero OOM, `nonfinite=(0,0)`):
    - `w4a8` (`14.36 GiB`): **`1.11 s/it`** (`14.06 s / 9.29 s`), `peak_vram_alloc=14.97 GiB / reserved=15.08 GiB`.
    - `hybrid_w6` (`15.44 GiB`): **`1.17 s/it`** (`14.61 s / 9.50 s`), `peak_vram_alloc=14.34 GiB / reserved=14.57 GiB`.

### 5. End-to-End `prep-calib` Pipeline & `--emit-card` Model-Card Helper
- **`orbit-x2v quantize prep-calib` (`orbit_x2v/comfy_bridge/quantize_prep_calib.py`)**: Wired end-to-end calibration pack generation with automatic model family detection, pure-CPU `--dry-run`, MiniMax-H3 `t2va` support, and ComfyUI auto-bootstrap inside `orbit-x2v quantize run`.
- **`--emit-card` (`orbit_x2v/quantize/model_card.py`)**: Pure-stdlib (zero `torch` dependency) helper available on both `orbit-x2v quantize run` and `orbit-x2v quantize verify` that writes a copy-ready Markdown model-card snippet containing suggested `orbit-x2v` YAML tags, an optional `Quantized with OrbitX2V` badge, measured layer formats/size/FP64 SQNR metrics, reproduce commands, and a polite optional Apache-2.0 attribution note.

---

## Verification & Known Limits
- **Local GPU tests**: `35 passed` (0 failed, 0 skipped) across `test_v091_quantize_{nvme,calibrate,engine,multifamily}.py` on `RTX 3080`.
- **Honest limits**: Uncalibrated-mid `hybrid_nvfp4_w6` (`four_over_six_ulp` RTN mid layers + calibrated W6 edge/tail) achieves native Blackwell FP4 speed (`+5%`) with zero dequantization, but exhibits arm-motion divergence on `kagura_yorozuya` and louder audio (`rms_ratio=1.52–1.59`); calibrated `convrot_ldlq_hybrid_w6` remains recommended for cross-GPU fidelity.
- See [docs/QUANTIZATION_ENGINE.md](QUANTIZATION_ENGINE.md) for updated flags and benchmark details.

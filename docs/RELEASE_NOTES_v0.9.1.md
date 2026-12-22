# OrbitX2V `v0.9.1` Release Notes

**English** | [简体中文](RELEASE_NOTES_v0.9.1_zh.md)

> This release introduces the ComfyUI-free streaming quantization engine (`orbit_x2v/quantize/`, `orbit-x2v quantize {solvers,plan,run,verify}`) for consumer GPUs and 31–32 GiB host RAM, together with zero-`mmap` streaming I/O, a zero-copy pre-reserved padded safetensors writer, GPU ConvRot + fused Triton group-16 LDLQ + bounded-tile FP32 Cholesky, multi-family Hessian calibration (`MiniMax-H3`, `LTX-2.5 22B`, `Wan2.2 14B`, `HunyuanVideo 1.5`), and explicit NVMe Tier-3 block-streaming calibration. All measurements below report exact hardware, commit scope, and negative results honestly.

---

## What's New

### 1. ComfyUI-Free Streaming Quantization Engine (`orbit_x2v/quantize/`)
- Added `orbit-x2v quantize {solvers,plan,run,verify}` with **zero ComfyUI dependency** in the core package and **zero `torch` import** in `plan` mode.
- **Solvers & formats**:
  - `ConvRotLDLQSolver` (`w3a8` / `w4a8` / `w5a8` / `w6a8`) with Apache-2.0 `NOTICE` attribution for `ComfyUI-FITQ` / `Morrowmake/fitq` (excluding `CC-BY-4.0` `FORMAT.md`/vectors and GPL `QuIP#`).
  - `RTNGroupedSolver` (`w3a8`–`w6a8`), stock-ComfyUI `NVFP4RTNSolver` / `NVFP4LDLQSolver` (`standard`, `four_over_six`, `four_over_six_ulp` with `±1 ULP` E4M3 search and `group_act_order` 16-column permutation; zero `SVDQ32` bypass).
  - `hybrid_w6` / `hybrid_nvfp4_w6` mixed-format dispatch, shared-input Cholesky `u_cache` reuse, and H-weighted W4 vs W6 sensitivity profiler + greedy budget allocator (`allocator.py`).
- **4-family profiles (`orbit_x2v/quantize/profiles.py`)**: `MiniMax-H3` (50 blocks, dual-stream A/V), `LTX-2.5 22B` (48 blocks, 1,344 layers, BF16 & `int8_tensorwise` ConvRot sources), `Wan2.2 14B` (40 blocks, 400 layers, FP8-Scaled & BF16), and `HunyuanVideo 1.5` (monotonic global `block_idx` across `double_blocks.` and `single_blocks.`, passing `byt5_in`/`*_mod` through verbatim).
- **Atomic resume & provenance**: `QuantizeCheckpointJournal` fingerprints `source_content_id`, per-format `effective_solvers`, and `source_dtype` (`auto`/`fp32`/`bf16`). Output headers carry `"_orbit_quant_engine"` with `"w4a8_pack_layout": "comfy_bitplane_v2"`.
- **Verification CLI**: `quantize verify --compare-source` computes exact FP64 SQNR/cosine checks against source checkpoints, checks truncation/unknown formats, and flags legacy pre-`2b90a27` non-4-bit fallback bitstreams.

### 2. Zero-`mmap` Streaming Reader & Zero-Copy Pre-Reserved Header Writer
- **`SafetensorsStreamReader`**: Replaced full-file `safetensors.safe_open()` `mmap()` with bounded `seek()`/`readinto()` reads (`POSIX_FADV_DONTNEED` for tensors ≥ 4 MiB, strict byte-offset validation) plus thread-safe `os.preadv()` `read_range_into()` / `read_tensor_into()` helpers. This eliminates Linux `CommitLimit` `ENOMEM` failures on 39+ GiB checkpoints on physical 31 GiB RAM hosts.
  - On `RTX 5060 Ti 16 GB` (`Wan2.2 Fun-VACE 14B` FP8-Scaled → `10.439 GiB` `rtn w4a8`, byte-identical output), `peak_rss` dropped **93.6%** (`17.237 → 1.104 GiB`, `swap_delta=0.0 MiB`, `45.77 s` vs `37.34 s`).
- **`IncrementalSafetensorsWriter`**: Pre-reserves a 64-byte aligned ASCII-space-padded JSON header (capped at aligned `99,999,992 B` matching ComfyUI) and writes tensor memoryviews straight to disk with **zero `.body.tmp` secondary copy** (`copied_body=false`; rare header overflow falls back cleanly to a checked copy-rewrite). Disk preflight tightened from `2×/3×` to **`1×/2× + header + 1 GiB`**.
  - On local `RTX 3080 20 GiB + 31 GiB RAM` (`39.13 GiB LTX-2.5 22B BF16` → `14.36 GiB` `rtn w4a8`, `9,725` keys, `113dfef`), `write_s` dropped **`33.43 → 4.293 s` (`7.8×` on NVMe)** with `copied_body=false` (`header=1,459,806 B`, `reserved=4,194,360 B`), `total_s=115.87 s`, `peak_rss=1.381 GiB`, `peak_vram=0.91 GiB`, `safe_open()` OK, and `verify --compare-source` **`22.732 dB / cos 0.997331`**.
- **Low-VRAM `CMP 90HX 10 GB` check**: Full `39.13 GiB LTX-2.5 22B BF16` quantized with `nvfp4_rtn` (`4/6+ULP`, interrupted after block 8 + `--resume` `resumed=9/48`) completed in `207.78 s`, `14.336 GiB`, `peak_rss=1.378 GiB`, `peak_vram=1.282 GiB`, `swap_delta=0.1 MiB`, `21.731 dB / cos 0.996639`.

### 3. GPU ConvRot, Fused Triton Group-16 LDLQ & Tiled FP32 Cholesky
- Moved Hadamard rotation, device-native W3/W4/W5/W6 packing, chunked FP64 SQNR, and cached Hadamard/codebook tensors onto the active GPU device (byte-identical CPU vs CUDA packing).
- Replaced the per-column Python LDLQ loop with a fused Triton group-16 kernel (`stride_u_c` column-major safe for CUDA `solve_triangular`, `s_channel.stride(0)==1` guard, strict `<` tie-breaking, duplicate-level exact) plus group-level trailing `addmm_`.
- Added bounded-tile `_prepare_hessian_fp32` (`cholesky_ex` + `info` check, `5×` panel workspace estimate) and FP32 GPU shared `u_cache` with last-consumer eviction.

#### Single-Layer Real-Dimension Parity (`RTX 3080 20 GiB`, `113dfef`)

| Layer Shape | Baseline | Optimized | LDLQ Kernel vs Fallback | SQNR Parity | Peak VRAM |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `4096×4096` (`attn1.to_q`) | `2.88 s` | **`0.215 s`** (`13.3×`) | `0.138 s` vs `0.463 s` | `22.5557` vs `22.5557` (`Δ=0.00001 dB`) | `0.572 GiB` |
| `4096×16384` (`ff.net.2`) | `12.26 s` | **`1.640 s`** (`7.5×`) | `0.550 s` vs `2.331 s` | `22.7554` vs `22.7554` (`Δ=0.00001 dB`) | `3.008 GiB` |

### 4. Generic Multi-Family Hessian Calibration & Real `LTX-2.5 22B` Holdout (`eeea7c0`)
- Added hook-based `GenericBlockHessianCollector` (`orbit_x2v/comfy_bridge/quantize_calibrate.py`) across all 4 families with `shared_input_group` deduplication, compact `"shared_groups_v1"` caches (backward-compatible with legacy per-layer caches), `weights_only=True` plain-tensor A/V latent reconstruction (`LTXVConcatAVLatent`), bounded/validated custom `sigmas` (`<= 4096`), `cfg=1.0` `BasicGuider` fast path, `"calib_semantics": "comfy_calib_v2"`, and bounded-VRAM tiled GPU-Gram → CPU accumulation (`tile_k=4096`, TF32 disabled, per-tile OOM fallback).
- Real end-to-end **`39.13 GiB LTX-2.5 22B BF16`** ComfyUI calibration on `workstation-3080` (`RTX 3080 20 GiB + 123 GiB DDR3 + SATA SSD`, `comfy-kitchen==0.2.44`, 2 approved indoor scenes: `pottery` + `coffee`):
  - Tiled GPU-Gram eliminated DDR3 CPU throttling: `32–100+ s/it` (12 blk) → flat **`24.16–24.90 s/it`** (16 blk, 3 passes, `collect_s=2,577.5 s`, `92 GiB` cache, `swap_delta=0.0 MiB`).
  - Paired 48/48-block runs (`1,344/1,344` layers, `0` skipped, `verify --compare-source` `24` layers `ok=true`, `swap_delta=0.0 MiB`):

| Variant | Size | Cache | `read / solve / write / total` | Peak RSS / VRAM | 24-Layer Weight SQNR / cos |
| :--- | ---: | :--- | :--- | :--- | :--- |
| `rtn` (`w4a8`) | `14.354 GiB` | none | `146.8 / 71.0 / 557.1 / 827.9 s` | `1.25 / 2.66 GiB` | **`22.728 dB`** / `0.997329` |
| `convrot_ldlq` (`w4a8`) | `14.354 GiB` | `0 hit / 48 miss` | `122.8 / 3,496.4 / 525.4 / 4,572.7 s` (`7,253.8 s` w/ calib) | `7.06 / 4.82 GiB` | `19.704 dB` / `0.994611` |
| `convrot_ldlq` (`hybrid_w6`, `edge=2, tail=10`) | `15.432 GiB` | **`48 hit / 0 miss / 0 pass`** | `126.9 / 3,412.7 / 538.6 / 4,514.6 s` | `4.25 / 4.76 GiB` | `22.406 dB` / `0.995744` |

  - Unseen-holdout E2E A/V (`RTX 3080 20 GiB`, `768×448×65f`, `8` distilled steps, `euler`, `cfg=1.0`, `48 kHz`, `0` NaN/Inf). Warm denoise dropped **`4.0×`** (`BF16 28.81 s / 18.43 GiB` → `W4A8 7.16–7.17 s / 14.83 GiB`, `hybrid_w6 7.18 s / 15.97 GiB`):
    - `holdout_01_robot` (`t_rms=0.002043`): `rtn` `PSNR 19.21 dB / v_corr 0.8758 / aEnv 0.8235 / rms 0.519` vs `convrot_ldlq` **`19.24 dB / 0.8818 / 0.8741 / 0.749`** vs `hybrid_w6` `19.19 dB / 0.8804 /` **`0.9407 / 0.792`** (`clip=0.0`).
    - `holdout_02_platform` (`t_rms=0.097065`, honest negative pixel delta): `rtn` **`PSNR 18.86 dB / MAE 18.01 / v_corr 0.8832`** (`aEnv 0.9229 / rms 0.953`) vs `convrot_ldlq` `17.23 dB (-1.63 dB) / 21.91 / 0.8311` (**`aEnv 0.9312 / rms 0.960`**) vs `hybrid_w6` `17.33 dB (-1.53 dB) / 21.29 / 0.8304` (`aEnv 0.9159 / rms 1.038`, `clip=0.0`). Visual inspection confirmed all renders are sharp and artifact-free; the `-1.63 dB` delta reflects minor train-perspective/mist layout shift from calibrating on only 2 indoor scenes.

### 5. Explicit NVMe Tier-3 Block-Streaming Calibration (`nvme_calibration.py`)
- Added `--calibration-loading {comfy,nvme}` and `--calibration-prefetch {0,1}` (`"calib_semantics": "nvme_tier3_v1"`).
- Builds a real ComfyUI model on `device="meta"`, runs pre-materialization RAM/VRAM preflight, filters non-diffusion prefixes with leftover-meta checks, streams block tensors through bounded host staging (`prefetch=0` sync or `prefetch=1` double-buffered worker thread with confirmed join and CUDA H2D/compute events), and guards `ModelPatcher.detach()` + `current_loaded_models` cleanup.
- Fresh-process **`39.13 GiB LTX-2.5 22B BF16`** smoke on physical **`31 GiB RAM`** (`1` step, `48` streamed blocks, `35.301 GiB` read, `prefetch=1`, `113dfef`): **`54.82 s` (`42.28 s/it`)**, **`VmHWM=9.369 GiB`**, **`VmSwap=0 kB`**, **`peak_vram=5.475 GiB`**, **`checkpoint_mmaps=0`**, `block_0/1` `28/28` finite & non-zero.

See [docs/QUANTIZATION_ENGINE.md](QUANTIZATION_ENGINE.md) for CLI recipes, flags, and full benchmark tables.

---

## Verification & Known Limits
- **Unit tests & CI verification**: `orbit-x2v` local pytest **`359 passed, 2 skipped`** (after all Codex review fixes); `ci/v0.9.1-precheck` green across `CI / Fast` (`5/5`) and `Compatibility / Extended` (`7/7`: `ubuntu-24.04` & `windows-2025` `py3.11–3.13` + Windows Portable `py3.13`, `350 passed, 9 skipped` on CPU-only Windows); `ci/check_platform_imports.py --mode full` passed (`modules=14 ast_violations=0`); `ComfyUI-OrbitX2V` unchanged at `v0.9.0`.
- **Commit-level verification scope**:
  - `113dfef` verified the zero-copy header writer on full `39.13 GiB LTX-2.5 22B BF16` `rtn w4a8`, Triton group-16 LDLQ + FP32 Cholesky via real-dimension single-layer parity (`Δ=0.00001 dB`), and NVMe Tier-3 calibration via a 48-block 1-step smoke (`block_0/1` finite & non-zero).
  - Full 48-block E2E ComfyUI Hessian calibration, `convrot_ldlq` / `hybrid_w6` quantization, and 2-scene unseen A/V holdout evaluation completed on `eeea7c0` (`workstation-3080`).
- **Honest negative results (`Singularity-V3 Ref2VA`, `4090 D sm_89` & `RTX 5060 Ti sm_120`)**:
  - Hybrid unrotated `nvfp4_46_rtn_ulp` (`12.745 GiB`: `152` uncalibrated RTN NVFP4 + `48` calibrated W6) dispatched `4,560` native `ck.scaled_mm_nvfp4` calls (`0` dequant) and ran `2.3%–4.0%` faster than paired `r2` W4A8 on Blackwell `RTX 5060 Ti`, but on non-Blackwell `4090 D` (`sm_89`) NVFP4 remained `~47%` slower (`144.4 s` vs `98.1 s`) due to dequant fallback.
  - On deterministic 4-step teacher-state (`4090 D`), unrotated `nvfp4_46_rtn_ulp` had `2.6–5×` higher video MSE on `s0_4208`/`s6`/`s19`, **`31.9×`** on `s0_4207` (`1.42159` vs `0.04461`), and `2×` higher `aud_rel` (`0.1740` vs `0.0875`) than calibrated `ConvRot W4A8` (`r2`).
  - Bidirectional swaps isolated `blocks[20..39]` as explaining most of the `seed=4207` Step-0 gap (`v91+r2[20..39]` recovered `97.8%`); equal-byte sensitivity W6 allocation (`70` layers) did not consistently outperform `edge2+tail10` (`48` layers).
- **Calibration diversity caveat**: Only 2 indoor calibration scenes were used in the `LTX-2.5 22B` holdout above; calibrating on a broader, domain-matched scene set is recommended before publishing quantized derivatives.
- **Legacy pre-`2b90a27` fallback**: Non-4-bit `w3a8`/`w5a8`/`w6a8` files exported via the old pure-PyTorch contiguous bitstream fallback must be re-exported (`w4a8` is unaffected).

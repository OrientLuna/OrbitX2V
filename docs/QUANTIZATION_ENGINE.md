# OrbitX2V Streaming Quantization Engine (`v0.9.2`)

The OrbitX2V streaming quantization engine (`orbit_x2v/quantize/`) converts large DiT checkpoints into **stock-ComfyUI** quantized weights (`asym_w4a8_int8`, `w6a8_int8`, `w5a8_int8`, `w3a8_int8`, `nvfp4`, and mixed `hybrid_w6` / `hybrid_nvfp4_w6`) on consumer GPUs and **31–32 GiB host RAM** — with **zero ComfyUI dependency** in the core package and **zero `torch` import** in planning mode.

## Key Design Guarantees

1. **Zero-`mmap` Streaming I/O (`SafetensorsStreamReader` + `IncrementalSafetensorsWriter`)**:
   - Standard `safetensors.safe_open()` memory-maps the entire checkpoint; on Linux PCs with `MemTotal=31 GiB` and default `CommitLimit=23.5 GiB` (`vm.overcommit_memory=0`), `mmap()` on a 39.13 GiB `LTX-2.5 22B BF16` file fails immediately with `ENOMEM (12)`.
   - `SafetensorsStreamReader` reads one tensor at a time using bounded `seek()` + `readinto()` with strict offset/byte-size checks and best-effort `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` for tensors ≥ 4 MiB.
   - `IncrementalSafetensorsWriter` uses a pre-reserved 64-byte aligned space-padded JSON header (`0x20` padding, capped at ComfyUI's aligned `99,999,992 B` limit), streaming tensor bytes straight from memoryviews with zero `.body.tmp` secondary copy (`copied_body=False`) and atomic `fsync` + `os.replace`. Rare header overflow falls back cleanly to a checked copy-rewrite.
   - `SafetensorsStreamReader` provides thread-safe `os.preadv()` `read_range_into()` / `read_tensor_into()` helpers (zero intermediate `bytes` copy on POSIX).
2. **Disk & Memory Safety Preflight**:
   - `orbit-x2v quantize plan --output-dir <dir> [--with-work-dir]` checks free disk space (`1× est_out + header + 1 GiB`, or `2× est_out + header + 1 GiB` with journal shards) without importing `torch`.
   - `StreamingBlockQuantizer.quantize()` enforces the disk check before writing, guards host RAM (`min_free_ram_gib`) between blocks, and emits `timings` (`read_s`, `solve_s`, `write_s`, `passthrough_s`, `total_s`) and `memory` (`peak_rss_gib`, `min_mem_avail_gib`, `swap_delta_mib`, `peak_vram_gib`).
   - `run_h3_streaming_ldlq()` guards simultaneous per-block `HessianAccumulator` footprint against **live** `min(max_vram_gib, torch.cuda.mem_get_info()[0])` and spills to CPU only after checking live `psutil.virtual_memory().available`.
3. **Atomic Per-Block Resume & Provenance**:
   - `QuantizeCheckpointJournal` commits each block atomically with content-hashed `source_content_id`, per-format `effective_solvers`, and `source_dtype` in its fingerprint (preventing silent mismatched resume).
   - Output headers carry `"_orbit_quant_engine"` JSON provenance including `"w4a8_pack_layout": "comfy_bitplane_v2"`. `verify_quantized_checkpoint()` warns when non-4-bit `w3a8`/`w5a8`/`w6a8` checkpoints lack this tag (pre-`2b90a27` pure-PyTorch fallback bitstreams must be re-exported; W4 is unaffected).
4. **Supported Model Profiles (`orbit_x2v/quantize/profiles.py`)**:
   - `MiniMax-H3` (50 blocks, dual-stream audio/video, `hybrid_w6` / `hybrid_nvfp4_w6`)
   - `LTX-2.5 22B` (48 blocks, 1,344 layers, video/audio/cross, `int8_tensorwise` ConvRot & BF16 sources)
   - `Wan2.2 14B` (40 blocks, 400 layers, FP8-Scaled & BF16 sources)
   - `HunyuanVideo 1.5` (monotonic global `block_idx` across `double_blocks.` and `single_blocks.`, preserving exact key names and passing through `byt5_in`/`*_mod` verbatim)

## CLI Quickstart

```bash
# 1. Pure-CPU capacity & disk preflight (zero torch import)
orbit-x2v quantize plan model_bf16.safetensors \
  --solver nvfp4_rtn --format nvfp4 --scale-rule four_over_six_ulp \
  --max-vram 9.5 --max-ram 28.0 --output-dir ./out --with-work-dir

# 2. Zero-calibration streaming quantization with atomic resume & telemetry JSON
orbit-x2v quantize run model_bf16.safetensors -o ./out/model_w4a8.safetensors \
  --solver rtn --format w4a8 --max-vram 9.5 --max-ram 28.0 \
  --work-dir ./out/journal --resume --report-json ./out/report.json

# 3. Verify integrity + sample exact FP64 SQNR/cosine + emit copy-ready model card snippet
orbit-x2v quantize verify ./out/model_w4a8.safetensors \
  --compare-source model_bf16.safetensors --sample-layers 16 \
  --emit-card ./out/MODEL_CARD_SNIPPET.md --json
```

*Built and published a quantized model with OrbitX2V? Feel free to add the `orbit-x2v` tag or the badge below so others can reproduce and discover it ([browse community models](https://huggingface.co/models?other=orbit-x2v)) — completely optional under Apache-2.0:*

```markdown
[![Quantized with OrbitX2V](https://img.shields.io/badge/Quantized%20with-OrbitX2V-0F172A?style=flat-square)](https://github.com/OrientLuna/OrbitX2V)
```

### Calibrated Quantization Quickstart (`prep-calib` → `run` → `verify`)

For Hessian-guided solvers (`convrot_ldlq` / `hybrid_w6` / `nvfp4_ldlq`), use `orbit-x2v quantize prep-calib` to build calibration `.pt` packs from a built-in starter prompt set, your own `--prompts-file` (`.json` / `.txt`), or reference images (`--refs-dir`):

```bash
# 0. Pure-CPU dry-run plan (zero torch / ComfyUI import)
orbit-x2v quantize prep-calib model_bf16.safetensors -o ./calib --dry-run

# 1. Encode calibration packs (auto-discovers ORBIT_COMFYUI_DIR & ORBIT_MODELS_DIR)
orbit-x2v quantize prep-calib model_bf16.safetensors -o ./calib --num-scenes 4

# 2. Run calibrated streaming quantization (auto-bootstraps ComfyUI)
orbit-x2v quantize run model_bf16.safetensors -o ./out/model_hybrid_w6.safetensors \
  --solver convrot_ldlq --format hybrid_w6 --calib-dir ./calib --resume

# 3. Verify integrity + FP64 SQNR/cosine
orbit-x2v quantize verify ./out/model_hybrid_w6.safetensors \
  --compare-source model_bf16.safetensors --sample-layers 16 --json
```

Useful flags:
- `--source-dtype {auto,fp32,bf16}`: optional rounding of dequantized source weights before solving (`auto`/`fp32` preserve exact `fp32`; `bf16` matches `bf16`-rounded reference workflows).
- `--scale-rule {standard,four_over_six,four_over_six_ulp}`: NVFP4 per-16-element micro-block scaling (`four_over_six_ulp` searches `{amax/6, amax/4}` and their `±1 ULP` finite E4M3 neighbors using `float64` squared error).
- `--group-act-order`: permutes 16-column NVFP4 groups by descending `diag(H)` sum during `NVFP4LDLQSolver` (unpermuted prior to packing).
- `--hessian-cache-dir <dir>`: caches/reuses per-block FP32 Hessians for `convrot_ldlq` / `nvfp4_ldlq` ablations.

## Measured Consumer-GPU Benchmarks (`v0.9.1`, Zero-Calibration RTN)

| Model (Source) | Host / GPU | Solver / Format | Output | Total Time (`read / solve / write / pt`) | Peak RSS | Min Avail RAM | Swap Δ | Peak VRAM | 16-Layer `fp64` SQNR (mean / min / cos) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `LTX-2.5 22B` (`39.13 GiB` BF16, 48 blk / 1,344 lyr) | `31 GiB` / `CMP 90HX 10 GB` (`resumed=9/48`) | `nvfp4_rtn` (`4/6+ULP`) | `14.336 GiB` | `207.78 s` (`35.26 / 91.12 / 64.69 / 9.22`) | **`1.378 GiB`** | `23.625 GiB` | `0.1 MiB` | `1.282 GiB` | `21.731 dB` / `21.543 dB` / `0.996639` |
| `LTX-2.5 22B` (`39.13 GiB` BF16, 48 blk / 1,344 lyr) | `31 GiB` / `RTX 3080 20 GB` | `rtn` (`ConvRot W4A8`) | `14.354 GiB` | **`127.72 s`** (`49.19 / 25.73 / 33.43 / 8.96`) | **`1.101 GiB`** | `24.413 GiB` | **`0.0 MiB`** | `2.660 GiB` | **`22.732 dB`** / `22.719 dB` / `0.997331` |
| `Wan2.2 Fun-VACE 14B` (`17 GiB` FP8, 40 blk / 400 lyr) | `30 GiB` / `RTX 5060 Ti 16 GB` (`mmap` pre-fix) | `nvfp4_rtn` (`4/6+ULP`) | `10.430 GiB` | `128.54 s` (`11.01 / 106.13 / 6.89 / 1.85`) | `17.117 GiB` | `23.530 GiB` | `0.0 MiB` | `1.082 GiB` | `21.793 dB` / `21.752 dB` / `0.996691` |
| `Wan2.2 Fun-VACE 14B` (`17 GiB` FP8, 40 blk / 400 lyr) | `30 GiB` / `RTX 5060 Ti 16 GB` (`mmap` pre-fix) | `rtn` (`ConvRot W4A8`) | `10.439 GiB` | **`37.34 s`** (`8.17 / 17.34 / 7.04 / 1.12`) | `17.237 GiB` | `22.843 GiB` | `0.0 MiB` | `2.806 GiB` | **`22.711 dB`** / `22.707 dB` / `0.997318` |
| `Wan2.2 Fun-VACE 14B` (`17 GiB` FP8, 40 blk / 400 lyr) | `30 GiB` / `RTX 5060 Ti 16 GB` (zero-`mmap` A/B) | `rtn` (`ConvRot W4A8`) | `10.439 GiB` | `45.77 s` (`15.70 / 15.03 / 7.00 / 3.73`) | **`1.104 GiB`** (**`-93.6%`**) | `23.729 GiB` | `0.0 MiB` | `2.806 GiB` | _(identical `11,208,576,952 B` output)_ |

> *Blackwell `sm_120` native dispatch check (`Wan2.2` `blocks.0.cross_attn.k [5120×5120]`)*: `ck.scaled_mm_nvfp4=1`, `finite=true`, `SQNR=55.601 dB`, `cosine=0.999999` vs `dequantize_nvfp4_reference`.

## Generic Multi-Family Hessian Calibration (`quantize_calibrate.py`)

In addition to the H3-specific capture path (`orbit_x2v/comfy_bridge/quantize_h3.py`), `orbit_x2v/comfy_bridge/quantize_calibrate.py` provides a hook-based calibration bridge across **all 4 families** (`LTX-2.5`, `Wan2.2`, `HunyuanVideo 1.5`, and cache-only `MiniMax-H3`):

- Uses `diffusion_model.get_submodule(layer.name)` forward pre-hooks deduplicated by `shared_input_group`.
- Stores compact `"_schema": "shared_groups_v1"` block caches (sharing one tensor object per group on load) while remaining backward-compatible with legacy per-layer `block_{b:02d}_hess.pt` caches; unknown schemas or missing layers raise `ValueError`.
- Auto-computes `--blocks-per-pass` (default `0` = auto) from live `min(avail_ram, max_ram_gib)` minus 4 GiB headroom and runs CUDA accumulators when `chunk_bytes + 1.5 GiB <= min(max_vram_gib, live_free_vram)`.

```bash
# Generic multi-family LDLQ calibration (auto-routes LTX-2.5 / Wan2.2 / Hunyuan1.5)
orbit-x2v quantize run model.safetensors -o out_w4a8_ldlq.safetensors \
  --solver convrot_ldlq --format w4a8 \
  --calib-dir ./calib_packs --hessian-cache-dir ./hess_cache \
  --blocks-per-pass 0 --steps-per-scene 4 \
  --max-vram 19.0 --max-ram 100.0 --report-json report.json
```

**Real-dimension GPU calibration smoke (`workstation-3080`, `RTX 3080 20 GiB + 123 GiB RAM`, synthetic `Wan2.2` block `dim=5120`, `ffn=13824`, `comfy-kitchen==0.2.44`):**
- `convrot_ldlq` (`w4a8`): `collect=2.10 s`, `total=52.72 s`, `peak_rss=3.303 GiB`, `min_avail=105.673 GiB`, `swap_delta=0.0 MiB`, `peak_vram=4.051 GiB`, `10/10` layers `ok=true`, `mean_sqnr=20.958 dB` (`cos=0.995976`).
- `nvfp4_ldlq` (`four_over_six_ulp`, `group_act_order=True`, cache hit): `total=80.57 s`, `peak_rss=3.432 GiB`, `min_avail=106.684 GiB`, `swap_delta=0.0 MiB`, `peak_vram=4.051 GiB`, `10/10` layers `ok=true`, `mean_sqnr=18.936 dB` (`cos=0.993630`).

**Real End-to-End `LTX-2.5 22B BF16` ComfyUI Calibration & Unseen-Holdout A/V Validation (`workstation-3080`, `RTX 3080 20 GiB + 123 GiB DDR3`, `SATA SSD`, `comfy-kitchen==0.2.44`):**
- Calibration packs: `2` approved text-to-A/V scenes (`calib_01_pottery.pt`, `calib_02_coffee.pt`, `768×448×65f`, `8` distilled steps, `cfg=1.0`, `weights_only=True` plain-tensor `video_latent`/`audio_latent`).
- Tiled GPU-Gram → CPU-accumulate (`tile_k=4096`, `<= 128 MiB` transient scratch, TF32 disabled, per-tile OOM fallback) eliminated DDR3 CPU throttling (`32 → 100+ s/it` at `12` blocks → flat **`24.16–24.90 s/it`** at `16` blocks, `3` passes, `collect_s=2,577.5 s`, `92 GiB` `shared_groups_v1` cache, `swap_delta=0.0 MiB`).
- Streaming quantization runs (all `48/48` blocks, `1,344/1,344` layers, `0` skipped, `swap_delta=0.0 MiB`, `verify --compare-source` `24` layers `ok=true`):

| Variant | Size | Cache | `read / solve / write / total` | Peak RSS / VRAM | 24-Layer Weight SQNR / cos |
|---|---:|---|---|---|---|
| `rtn` (`w4a8`) | `14.354 GiB` | none | `146.8 / 71.0 / 557.1 / 827.9 s` | `1.25 / 2.66 GiB` | **`22.728 dB`** / `0.997329` |
| `convrot_ldlq` (`w4a8`) | `14.354 GiB` | `0 hit / 48 miss` | `122.8 / 3,496.4 / 525.4 / 4,572.7 s` (`7,253.8 s` w/ calib) | `7.06 / 4.82 GiB` | `19.704 dB` / `0.994611` |
| `convrot_ldlq` (`hybrid_w6`, `edge=2, tail=10`) | `15.432 GiB` | **`48 hit / 0 miss / 0 pass`** | `126.9 / 3,412.7 / 538.6 / 4,514.6 s` | `4.25 / 4.76 GiB` | `22.406 dB` / `0.995744` |

- Unseen-holdout E2E A/V generation (`RTX 3080 20 GiB`, `768×448×65f`, `8` distilled steps, `euler`, `cfg=1.0`, shared BF16 VAEs, `0` NaN/Inf). Warm denoise dropped **`4.0×`** (`BF16` `28.81 s`, `18.43 GiB` VRAM alloc → `W4A8` **`7.16–7.17 s`**, **`14.83 GiB`**; `hybrid_w6` **`7.18 s`**, **`15.97 GiB`**):
  - `holdout_01_robot` (`teacher_audio_rms=0.002043`, `48 kHz`): `rtn_w4a8` `PSNR 19.21 dB / v_corr 0.8758 / aEnv 0.8235 / rms 0.519` vs `convrot_ldlq_w4a8` **`19.24 dB / 0.8818 / 0.8741 / 0.749`** vs `convrot_ldlq_hybrid_w6` `19.19 dB / 0.8804 /` **`0.9407 / 0.792`** (`clip=0.0`).
  - `holdout_02_platform` (`teacher_audio_rms=0.097065`, `48 kHz`, honest negative pixel PSNR delta): `rtn_w4a8` **`PSNR 18.86 dB / MAE 18.01 / v_corr 0.8832`** (`aEnv 0.9229 / rms 0.953`) vs `convrot_ldlq_w4a8` `17.23 dB (-1.63 dB) / 21.91 / 0.8311` (**`aEnv 0.9312 / rms 0.960`**) vs `convrot_ldlq_hybrid_w6` `17.33 dB / 21.29 / 0.8304` (`aEnv 0.9159 / rms 1.038`; `clip=0.0`). Visual inspection confirmed all 3 quantized renders are sharp and artifact-free; the `-1.63 dB` pixel delta comes from minor train-perspective/mist layout shift induced by calibrating on only `2` indoor scenes (`pottery` + `coffee`).
- Measured bottlenecks for next iteration: (1) `IncrementalSafetensorsWriter` secondary `.body.tmp` → `.tmp` copy drove `write_s=525–557 s` on SATA SSD (67% of `rtn` total time; fixable via pre-reserved padded header + in-place header write); (2) `k=16384` `ff.net.2` Cholesky FP64 fallback + CPU rotation/packing drove `solve_s=3,413–3,496 s` on DDR3 Xeon; (3) ComfyUI full-model calibration requires `~64+ GiB` RAM for `40 GiB` BF16 checkpoints (explicit NVMe Tier-3 block-streaming calibration is needed for `32 GiB` hosts).

- **Measured Performance & Tier-3 Upgrades (local `RTX 3080 20 GiB + 31 GiB RAM`, `LTX-2.5 22B BF16` `39.13 GiB`):**
  1. *Zero-copy pre-reserved padded header (`IncrementalSafetensorsWriter`)*: full `LTX-2.5 22B` `rtn w4a8` (`14.36 GiB`, `9,725` keys) wrote with **`copied_body=false`** (`header=1,459,806 B`, `reserved=4,194,360 B`), cutting `write_s` **`33.43 s → 4.293 s` (`7.8×` faster on NVMe; removes the full secondary copy that took `557 s` on SATA SSD)**, `total_s=115.87 s`, `peak_rss=1.381 GiB`, `peak_vram=0.91 GiB`, `safe_open()` OK, `verify --compare-source` **`22.732 dB / cos 0.997331`** (exact match).
  2. *GPU ConvRot + fused Triton group-16 LDLQ + bounded-tile FP32 Cholesky (`math_convrot.py`, `solvers.py`)*: `4096×4096` dropped **`2.88 s → 0.215 s` (`13.3×`)**, `ldlq_s=0.138 s` vs PyTorch fallback `0.463 s`, `sqnr=22.5557` vs `22.5557` (`Δ=0.00001 dB`), `peak_vram=0.572 GiB`; `4096×16384` (`ff.net.2`) dropped **`12.26 s → 1.640 s` (`7.5×`)**, `factor_s=1.026 s` (`cuda/float32`, zero fallback), `ldlq_s=0.550 s` vs `2.331 s`, `sqnr=22.7554` vs `22.7554` (`Δ=0.00001 dB`), `peak_vram=3.008 GiB`.
  3. *Explicit NVMe Tier-3 block-streaming calibration (`--calibration-loading nvme --calibration-prefetch {0,1}`, `nvme_calibration.py`, `"calib_semantics": "nvme_tier3_v1"`)*: fresh-process `39.13 GiB LTX-2.5 22B BF16` smoke on **physical `31 GiB RAM`** (`1` step, `48` streamed blocks, `35.301 GiB` read, `prefetch=1`) ran in `54.82 s` (`42.28 s/it`), **`VmHWM=9.369 GiB`**, **`VmSwap=0 kB`**, **`peak_vram=5.475 GiB`**, **`checkpoint_mmaps=0`**, `block_0/1` `28/28` finite & non-zero.

## Limitations & Guidance

- **ConvRot W4A8 vs unrotated NVFP4**: On the same `RTX 5060 Ti` host (`Wan2.2 14B`), `ConvRot W4A8` RTN is `3.4×` faster to quantize (`37.34 s` vs `128.54 s`) and achieves higher weight SQNR (`+0.92 dB`); on `LTX-2.5 22B` (`3080` vs resumed `90HX` — different GPUs and block counts, so not a controlled timing ratio), `ConvRot W4A8` achieved `+1.00 dB` higher weight SQNR (`22.732` vs `21.731 dB`). On `Singularity-V3` (`RTX 5060 Ti sm_120`), hybrid `nvfp4_46_rtn_ulp` (`152` uncalibrated RTN + `48` calibrated W6) runs `2.3%–4.0%` faster at inference via native FP4 Tensor Cores, while non-Blackwell GPUs (`sm_89` / `sm_86`) fall back to slower dequantization.
- **Telemetry note**: `memory.peak_rss_gib` reports the sampled maximum across read/solve/write/passthrough checkpoints (`RSS` sampled after tensor read, solve, and during passthrough); it excludes instantaneous temporary spikes inside third-party CUDA/allocator calls.
- **Disk preflight**: `quantize plan --output-dir` probes the output filesystem (`1× est_out + header + 1 GiB`, or `2× est_out + header + 1 GiB` with `--with-work-dir`). If `--work-dir` resides on a separate mount or already contains resumed shards, check that mount independently.
- **Calibration packs**: Generic ComfyUI calibration expects `weights_only=True`-safe `.pt` dicts containing either `latent` or plain-tensor `('video_latent','audio_latent')` (`av_concat="ltxv"`), plus `('positive','negative')` or `'cond'`, optional validated `'sigmas'` (`<= 4096`, finite non-increasing positive nonterminal values), `'cfg'` (`1.0` uses `BasicGuider`), and `'seed'`. Zero-calibration `rtn` and `nvfp4_rtn` work standalone with no ComfyUI runtime.
- **3-Tier Caching, Sequential Replay & I/O Preflight (`v0.9.2`)**:
  - `--calibration-strategy {auto,multipass,sequential}` (default `auto`): when blocks are contiguous and homogeneous, captures inputs at `block[start_b]` using Tier-1 VRAM prefix pinning + Tier-2 Host-RAM block caching and replays each block `start_b..end_b` once synchronously (automatic fallback to hybrid VRAM+RAM multi-pass if block arguments are ineligible).
  - `BoundedStateStore`: keeps intermediate activation states in host RAM (`disk_write_gib=0.0`) when RAM suffices and spills atomically to disk only under memory pressure (auto-cleaned on exit).
  - `quantize plan` reports `io_estimate` (`hessian_cache_write`, `output_write`, `projected_write`, noting that streaming SSD reads do not consume TBW and advising reuse of `--hessian-cache-dir`).
  - Measured `RTX 3080 20 GiB + 31 GiB RAM` (`LTX-2.5 22B BF16`, 6 scenes × 4 steps, 12-block slice `0..11` vs 7-pass baseline `7,309.1 s` / `5,810.2 GiB`): Stage-1 `692.5 s` (`15` pinned blocks / `10.81 GiB`, `28.2 s/it`) + Stage-2 `138.9 s` (`12/12` GPU Hessian blocks) → extrapolated 48-block **`1,248.1 s` (`5.86×` faster)**, **`~618 GiB` read (`9.4×` less)**, `VmHWM=4.786 GiB`, **`min_cos=1.00000000` / `max_rel_l2=1.9e-06`**.
- **Legacy pre-`2b90a27` fallback**: Non-4-bit `w3a8`/`w5a8`/`w6a8` files written via the old pure-PyTorch contiguous bitstream fallback must be re-exported.

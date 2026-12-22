# OrbitX2V Streaming Quantization Engine (`v0.9.1`)

The OrbitX2V streaming quantization engine (`orbit_x2v/quantize/`) converts large DiT checkpoints into **stock-ComfyUI** quantized weights (`asym_w4a8_int8`, `w6a8_int8`, `w5a8_int8`, `w3a8_int8`, `nvfp4`, and mixed `hybrid_w6` / `hybrid_nvfp4_w6`) on consumer GPUs and **31–32 GiB host RAM** — with **zero ComfyUI dependency** in the core package and **zero `torch` import** in planning mode.

## Key Design Guarantees

1. **Zero-`mmap` Streaming I/O (`SafetensorsStreamReader` + `IncrementalSafetensorsWriter`)**:
   - Standard `safetensors.safe_open()` memory-maps the entire checkpoint; on Linux PCs with `MemTotal=31 GiB` and default `CommitLimit=23.5 GiB` (`vm.overcommit_memory=0`), `mmap()` on a 39.13 GiB `LTX-2.5 22B BF16` file fails immediately with `ENOMEM (12)`.
   - `SafetensorsStreamReader` reads one tensor at a time using bounded `seek()` + `readinto()` with strict offset/byte-size checks and best-effort `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` for tensors ≥ 4 MiB.
   - `IncrementalSafetensorsWriter` streams encoded tensors sequentially to `.body.tmp`, then assembles the final safetensors header atomically via `os.replace`.
2. **Disk & Memory Safety Preflight**:
   - `orbit-x2v quantize plan --output-dir <dir> [--with-work-dir]` checks free disk space (`2× est_out + 1 GiB`, or `3× est_out + 1 GiB` with journal shards) without importing `torch`.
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

# 3. Verify integrity + sample exact FP64 SQNR/cosine against the source checkpoint
orbit-x2v quantize verify ./out/model_w4a8.safetensors \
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

## Limitations & Guidance

- **ConvRot W4A8 vs unrotated NVFP4**: On the same `RTX 5060 Ti` host (`Wan2.2 14B`), `ConvRot W4A8` RTN is `3.4×` faster to quantize (`37.34 s` vs `128.54 s`) and achieves higher weight SQNR (`+0.92 dB`); on `LTX-2.5 22B` (`3080` vs resumed `90HX` — different GPUs and block counts, so not a controlled timing ratio), `ConvRot W4A8` achieved `+1.00 dB` higher weight SQNR (`22.732` vs `21.731 dB`). On `Singularity-V3` (`RTX 5060 Ti sm_120`), hybrid `nvfp4_46_rtn_ulp` (`152` uncalibrated RTN + `48` calibrated W6) runs `2.3%–4.0%` faster at inference via native FP4 Tensor Cores, while non-Blackwell GPUs (`sm_89` / `sm_86`) fall back to slower dequantization.
- **Telemetry note**: `memory.peak_rss_gib` reports the sampled maximum across read/solve/write/passthrough checkpoints (`RSS` sampled after tensor read, solve, and during passthrough); it excludes instantaneous temporary spikes inside third-party CUDA/allocator calls.
- **Disk preflight**: `quantize plan --output-dir` probes the output filesystem (`2× est_out + 1 GiB`, or `3×` with `--with-work-dir`). If `--work-dir` resides on a separate mount or already contains resumed shards, check that mount independently.
- **Calibration packs**: Generic ComfyUI calibration expects `.pt` dicts containing `latent` plus `('positive','negative')` or `'cond'` (with optional `'cfg'` / `'seed'`). Zero-calibration `rtn` and `nvfp4_rtn` work standalone with no ComfyUI runtime.
- **Hessian calibration**: `convrot_ldlq` / `nvfp4_ldlq` currently integrate with MiniMax-H3 conditioning capture (`orbit_x2v/comfy_bridge/quantize_h3.py`). Zero-calibration `rtn` and `nvfp4_rtn` work standalone across all 4 model families.
- **Legacy pre-`2b90a27` fallback**: Non-4-bit `w3a8`/`w5a8`/`w6a8` files written via the old pure-PyTorch contiguous bitstream fallback must be re-exported.

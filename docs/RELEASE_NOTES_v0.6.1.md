# OrbitX2V v0.6.1

[简体中文](RELEASE_NOTES_v0.6.1_zh.md)

Release `0.6.1` introduces **`OrbitX2VFastVAEDecode`** (budget-aware adaptive VAE decoding with bounded OOM backoff), unified single-line **`[orbit:perf]`** telemetry (zero silent fallbacks), a physical RTX 5060 Ti **Zero-Repack Multi-LoRA on NVFP4** showcase, and the **Swiss Aperture** brand & README refresh.

### Key Highlights
- **Budget-Aware Adaptive VAE Scheduler (`orbit_x2v/vae_scheduler.py`, `ComfyUI-OrbitX2V/OrbitX2VFastVAEDecode`)**:
  - Inspects VAE family capabilities (`LTX-2.5` vs `MiniMax-H3`), live free VRAM, and `vram_reserve_gb` to choose whole-clip decode when safe or full-spatial temporal chunking before falling back to spatial tiles (`prefer_full_spatial`, `auto`, `whole_clip`, `low_vram`).
  - Handles real `CUDA out of memory` errors outside the traceback frame, frees stale buffers, steps down cleanly (`max_retries`), and detects when an adapter's `decode_tiled` ignores tiling constraints so fallbacks are never silent.
  - Ships with `ComfyUI-OrbitX2V` node `OrbitX2VFastVAEDecode` and `example_workflows/ui/orbitx2v_fast_vae_dual_preview.json`.
- **Unified `[orbit:perf]` Single-Line Telemetry (`orbit_x2v/perf_telemetry.py`)**:
  - Emits compact single-line records declaring exact `fast_path=ON/OFF`, `backend`, `fallback` reason, `tile_px`, `temporal_frames`, `oom_retries`, `peak_vram_gib`, and `elapsed_s` (controlled via `ORBIT_PERF_LOG=1`).
- **Swiss Aperture Brand Kit & Visual Demo Showcase**:
  - Refreshes `README.md` / `README_zh.md` across `orbit-x2v` and `ComfyUI-OrbitX2V` with pure-path dark/light SVG `<picture>` heroes, real `[orbit:perf]` logs, crisp comparison strips (`assets/grids/v061_*.jpg`), and a 2-column visual demo showcase.

### RTX 5060 Ti 16 GB Measured Benchmarks
- **`OrbitX2VFastVAEDecode` — `LTX-2.5 22B` VAE (`1536×896`, 97 frames)**:
  - `native_whole`: `39.93s` warm mean (`14.77 GiB` peak alloc)
  - `tiled_512_t64`: `35.27s` warm mean (`4.32 GiB` peak alloc)
  - `tiled_1536_t64`: OOM (`14.62 GiB` active / `+2.34 GiB` requested, avoided by budget planner)
  - **`tiled_1536_t32` (adaptive full-spatial)**: **`28.40s`** warm mean (**`-28.9%`** vs `native_whole`, **`-19.5%`** vs `tiled_512_t64`, **`8.63 GiB`** peak alloc, **`PSNR 35.03 dB`** vs `tiled_512_t64`, `MAE 0.0105`)
- **`OrbitX2VFastVAEDecode` — `MiniMax-H3` VAE (`832×480`, 90 frames)**:
  - `fp16` reference: `13.85s` warm mean (`5.40 GiB`)
  - **`fast24l_bf16`**: **`3.73s`** warm mean (**`3.72×`**, `3.94 GiB`, `PSNR 29.46 dB` vs `fp16`)
  - **`int8_convrot`**: **`3.85s`** warm mean (**`3.60×`**, **`2.47 GiB`**, **`PSNR 34.11 dB`** vs `fp16`, `MAE 0.0101`)
- **NVFP4 SVDQuant Zero-Repack Multi-LoRA (`MiniMini-H3-NVFP4`, `disable_dynamic=True`)**:
  - `Base (0 LoRA)`: `246.37s`, `12.11 GiB` peak alloc
  - `+1 LoRA`: `255.05s`, `12.11 GiB`, `152` SVDQuant wrapped hits, `0` fallback keys
  - **`+2 Stacked LoRAs`**: **`255.46s`** (**`+3.7%`** vs base), **`12.03 GiB`**, `152 + 92` wrapped hits, `6,000 scaled_mm_nvfp4` calls, **`0 dequantize_nvfp4`**, `0` fallback keys

### Queued for `v0.7.0` (Not Included in `v0.6.1`)
- Cross-family SM120 `SageFP8` attention override and Prefetch-Coupled / AV-Guarded `StepCache` remain staged on the development branch for `v0.7.0`.

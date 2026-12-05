# OrbitX2V `v0.4.0` Release Notes

**English** | [简体中文](RELEASE_NOTES_v0.4.0_zh.md)

**Release Date**: 2026-12-04  
**Scope**: Unified engine release adding **Dense `MiniMini-H3`** support (`FL2VA`, `Ref2VA`, `Regen2K`), automatic **Unified Memory (`uma_resident`)** scheduling for DGX Spark GB10, **`parallel/` & `backends/`** concurrency/RPC primitives, experimental **`Wan22DualExpertAdapter`**, and consolidated single-repo packaging alongside **`ComfyUI-OrbitX2V v0.4.0`**.

---

## Highlights

### 1. Dense `MiniMini-H3` Stack (`orbit_x2v/dense/`) & CLI (`orbit-x2v dense`)
- **`load_pruned_diffusion_model` + `SVDQuantBypassLinear`** (`orbit_x2v/dense/loader.py`): Supports heterogeneous block FFN widths, mixed W3A8/W4A8 packed quantization, and rank-32 SVDQuant low-rank bypass branches directly on disk checkpoints.
- **`load_safetensors_parallel`** (`orbit_x2v/dense/parallel_loader.py`): Multi-threaded read-only `mmap` loader (`~9.0 GiB/s` verified on 8.75 GiB / 1,356 tensors, bit-exact).
- **`FixedSlotBlockStreamer` + `SequenceChunkedMLP`** (`orbit_x2v/dense/streaming.py`): 2-slot fixed-address pinned host→device ring buffer (`rel_l2 = 0.0`) bringing 33B Ref2VA down to **`9.02 GiB`** (`keep=20`, `<12G`) and **`4.89 GiB`** (`keep=0`, `<8G`), and Regen2K 1080p/2K down to **`12.92–14.06 GiB`**.
- **Headless 3-Stage Runner & Presets**: Added `orbit-x2v dense` CLI, `scripts/verify_16g.py`, and presets `configs/minimini_h3_{fl2va,ref2va,regen2k}_svdq_16g.json` (`keep_gpu_blocks: "auto"`, `mlp_chunk_size: null`) and `configs/dense_h3_ref2va_{16g,12g,8g}.json`.

### 2. Automatic Unified Memory (`uma_resident`) Paradigm (`orbit_x2v/uma.py`)
- Detects integrated/unified memory hardware cleanly with lazy `torch` import (safe for torch-less CPU inspection in `orbit-x2v info`).
- Integrates into `orbit_x2v.hardware.auto_tune_plan(..., uma_resident=...)` and `MiniMaxH3Runner`, disabling redundant `pin_memory` double-copies (**`6.842 s → 1.197 s` / `5.716×` cold load**, **`-12.407 GiB` RSS** on DGX Spark GB10), block offload, expert swap, draft offload, chunked MLP, and tiled VAE.
- Ships dedicated UMA presets: `uma_spark_h3_nvfp4_resident.json`, `uma_spark_moe_zero_swap_cache.json`, and `uma_spark_disagg_hub.json`.

### 3. Concurrency, Disaggregated RPC & Backends (`orbit_x2v/parallel/`, `orbit_x2v/backends/`)
- **`StageRPCServer` / `StageRPCClient`** (`orbit_x2v/parallel/disaggregated_rpc.py`): Zero-temp-file HTTP + safetensors wire RPC verified under Spark GB10 loopback concurrency (`K=1/2/4`, `1.29 ms` loopback wire overhead across `Qwen3-VL` + `Fast/Std/Audio VAE`).
- **`SharedWeightInferencePool`** (`orbit_x2v/parallel/shared_weight_pool.py`): Intra-GPU multi-CUDA-stream worker pool sharing one resident copy of read-only DiT weights.
- **`UlyssesSP` Primitives & `orbit-x2v topology`** (`orbit_x2v/parallel/ulysses.py`, `orbit_x2v/backends/base.py`): Sequence-parallel All-to-All helpers and hardware-aware cluster planner.
- **`ExecutionBackend` & `ComfyKitchenBackend`**: 7-stage execution lifecycle contract with guaranteed cleanup.

### 4. Repository Architecture Consolidation
- Removed duplicate legacy ComfyUI folders (`comfyui_node/`, `comfyui_orbitx2v/`) from `OrbitX2V`; ComfyUI nodes and workflows live cleanly in [`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`v0.4.0`), adding `OrbitX2VLoadH3UNET` and three `MiniMini-H3` workflows.
- Consolidated scattered notes into [`docs/HARDWARE_MATRIX.md`](HARDWARE_MATRIX.md) and [`docs/ARCHITECTURE.md`](ARCHITECTURE.md).
- Implemented PEP 562 lazy top-level imports in `orbit_x2v/__init__.py` so `orbit-x2v info` and `orbit-x2v topology` work even before installing `torch`.

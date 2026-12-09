# OrbitX2V `v0.4.3` Release Notes

**English** | [简体中文](RELEASE_NOTES_v0.4.3_zh.md)

**Release Date**: 2026-12-09  
**Focus**: Broaden compatibility for community MiniMax-H3 derivatives & image generation, add rotational HDD loading protection, establish vendor-agnostic non-CUDA backend contracts, and harden tight-RAM isolation, UMA memory accounting, and ComfyUI dynamic patching lifecycles.

---

## Highlights

### 1. Community MiniMax-H3 Ecosystem & Image / P-H3 Support
- **Structural Detection & Loader Guards** (`orbit_x2v/plugins/model_registry.py`, `orbit_x2v/dense/loader.py`): Added structural tensor/metadata inspection and fail-fast loader guards for **`MiniMax-H3-Image`**, **`P-H3`**, **`INT8 ConvRot`**, **`16G-HiFi`** (`adaln_curve_grid`), and **`Sulphur`** asymmetric W4A8 with zero checkpoint filename or SHA256 coupling.
- **Explicit Overrides & CLI Routing** (`orbit_x2v/cli.py`, `orbit_x2v/dense/runner.py`):
  - Added `--task image`, `--is-ph3`, `--clip-path` / `--te-profile qwen35_9b_te_pk` (`Qwen3.5-9B TE-PK`), `--video-vae-path` (`H3-VAE-MT`), and `--regen-profile {balanced,text_preserve,creative,none}`.
  - Renamed `configs/uma_spark_*.json` presets to `configs/uma_128g_*.json` (with CLI aliases retained) and separated encode/decode VAEs cleanly in `configs/minimini_h3_regen2k_svdq_16g.json`.

### 2. Storage Protection & Vendor-Agnostic Backend Contracts
- **Rotational Storage Guard (`detect_storage_kind()`)**: Automatically detects spinning HDDs or unknown storage media and constrains checkpoint loading to sequential single-worker reads (`parallel_workers=1`) to avoid seek thrashing.
- **Standardized Non-CUDA Contracts** (`orbit_x2v/backends/runtime.py`, `orbit_x2v/_selftest.py`): Added `DeviceRuntime` (`cuda`, `rocm`, `mps`, `cpu`), `HostMemoryManager`, `KernelDispatcher`, `CommBackend`, and a `python -O`-safe `_selftest` runner (`v0.4.3` completes ROCm/MPS/CPU probing & planning; full non-CUDA execution kernels are scheduled for `v0.5.0`).

### 3. Tight-RAM Isolation, UMA Accuracy & Lifecycle Hardening
- **Strict Three-Stage `orbit-x2v run` Isolation**: Frees `text_encoder` and OS page caches immediately after Stage 1, allocates Tier-1 hot experts directly on GPU before loading Stage 2, and lazily loads the VAE in Stage 3—cutting peak RSS on 128 GB UMA from `21.04 GiB` to `6.42 GiB` and eliminating host OOM kills under `20 GiB` cgroup limits.
- **Effective UMA Pool Clamping & Fast Discard**: Aligns `UmaResidentStrategy`, `resolve_runtime_policy()`, and `auto_tune_plan()` with live effective host RAM and `cgroup v2` limits; `MiniMaxH3Runner.close()` discards runner-owned models cleanly without ~`60 s` `.to("cpu")` UMA stalls or unintended eviction across repeated `close()` calls.
- **ComfyUI Patcher, LoRA, StepCache & RPC Hardening**: Added GPU single-key LoRA patching with CPU OOM fallback, clean `ModelPatcherDynamic` clone hook isolation & `cached_hook_patches` reset, bounded-chunk raw-bit `DenseStepCache` weight fingerprinting across `inference_mode()` buffers, local trust-root validation + stale runtime module eviction for `LingBot`, and strict read deadlines + bounded buffering on `StageRPCServer`.

# Changelog

All notable changes to **OrbitX2V (`orbit-x2v`)** are documented in this file.

## [0.4.1] - 2026-12-06

### Added
- **Dense Throughput & Dual-GPU Data-Parallel Stack (`orbit_x2v/dense/`, `orbit_x2v/parallel/`)**:
  - Upgraded `triton_sage_fp8_full_attn` in `orbit_x2v/fusion_kernels.py` with zero-copy strided QKV quantization and `mean(dim=1, dtype=torch.float32)` (`1.507×–1.559×` kernel speedup with `>50%` lower extra workspace VRAM) + `install_dense_sage_fp8` (`orbit_x2v/dense/fast_attention.py`).
  - Added `DenseStepCache` (`orbit_x2v/dense/step_cache.py`) with explicit `b0_out.detach().clone()` anti-`_mod_gate`-aliasing guard (`1.49×–1.52×` standalone DiT speedup; `1.95×–2.30×` stacked with SageFP8).
  - Extended `MiniMaxH3Runner` & `orbit-x2v dense` with persistent `resident=True`, Fast 24L BF16 VAE decode (`--fast-vae`), `--sage-fp8`, `--step-cache-thresh`, and `--ffmpeg-preset`.
  - Added `MultiGPUDenseWorkerPool` (`orbit_x2v/parallel/multi_gpu_pool.py`), reaching **`89.64 videos/hr`** (`3.088 effective fps`, `1.994×` DP scaling, **`4.356×`** vs `v0.4.0` steady-state) across `2× RTX 4090 48 GiB`.
- **Native `Ref2VA` CLI Routing**:
  - Added `--task {auto,fl2va,ref2va}`, repeatable `--ref-image` / `--ref-audio`, and `--ref-image-size` to `orbit-x2v dense` and `MiniMaxH3Runner`, and updated `configs/*ref2va*.json` presets with `"task": "ref2va"`.

### Fixed
- **Pre-load `w3a8_int8` Dependency Guard (`orbit_x2v/dense/loader.py`)**: Fails fast with bilingual upgrade guidance before tensor loading when `MiniMini-H3-Ref2VA` (`w3a8_int8`) is loaded without `comfy-kitchen>=0.2.42` or a `w3a8_int8`-capable ComfyUI release; declared `comfy-kitchen>=0.2.42` under `[project.optional-dependencies].dense`.
- **Physical `16 GB` GPU Stage-1 (`Qwen3-VL 32B`) Headroom (`orbit_x2v/dense/runner.py`)**: Automatically reserves `>= 3.5 GiB` during Stage 1 on physical 16G cards, enables `--fast-disk` on `<= 20 GiB` devices, and trims freed host heap pages via Linux `malloc_trim(0)`.

## [0.4.0] - 2026-12-04

### Added
- **Dense `MiniMini-H3` Engine (`orbit_x2v/dense/`, `orbit-x2v dense`)**:
  - `load_pruned_diffusion_model()` & `SVDQuantBypassLinear` (`orbit_x2v/dense/loader.py`) supporting heterogeneous block FFN widths, mixed W3A8/W4A8 layers, and rank-32 SVDQuant bypasses.
  - `load_safetensors_parallel()` (`orbit_x2v/dense/parallel_loader.py`): multi-threaded `mmap` checkpoint loader (`~9.0 GiB/s`, bit-exact).
  - `FixedSlotBlockStreamer`, `MmapHostPinnedRegion`, & `SequenceChunkedMLP` (`orbit_x2v/dense/streaming.py`): 2-slot fixed-address async H2D double-buffered block streamer (`rel_l2 = 0.0`, fitting 33B Ref2VA down to `9.02 GiB` / `4.89 GiB` and Regen2K 1080p/2K in `12.92–14.06 GiB`).
  - Headless 3-stage `MiniMaxH3Runner`, `scripts/verify_16g.py`, and presets `minimini_h3_{fl2va,ref2va,regen2k}_svdq_16g.json` + `dense_h3_ref2va_{16g,12g,8g}.json`.
- **Unified Memory (`uma_resident`) Support (`orbit_x2v/uma.py`, `orbit_x2v/hardware.py`)**:
  - Torch-optional UMA hardware detection + `resolve_runtime_policy()` + `auto_tune_plan(..., uma_resident=...)`.
  - Verified on DGX Spark GB10 (`pin_memory=False` `6.842 s → 1.197 s` / `5.716×`, `-12.407 GiB` RSS; zero-swap `LingBot-30B`; DiT Step-Cache `1.517–1.779×`; untiled 2K Regen2K Hanzi).
  - Dedicated presets `uma_spark_h3_nvfp4_resident.json`, `uma_spark_moe_zero_swap_cache.json`, and `uma_spark_disagg_hub.json`.
- **Parallel, Disaggregated RPC & Backend Primitives (`orbit_x2v/parallel/`, `orbit_x2v/backends/`)**:
  - `SharedWeightInferencePool`, `StageRPCServer`/`StageRPCClient` (HTTP + safetensors wire RPC verified on Spark loopback `K=1/2/4`), `UlyssesSP` primitives, `ExecutionBackend` (`ComfyKitchenBackend`), `orbit-x2v topology`, `DraftGuidedRouterHint`, and experimental `Wan22DualExpertAdapter` (`configs/wan22_a14b_*.json`).

### Changed
- Consolidated package exports in `orbit_x2v/__init__.py` via PEP 562 lazy loading so CLI inspection works cleanly without eager `torch` import.
- Removed redundant bundled ComfyUI folders (`comfyui_node/`, `comfyui_orbitx2v/`) in favor of the canonical [`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) repository (`v0.4.0`).
- Unified hardware benchmarks and repository documentation under `docs/HARDWARE_MATRIX.md` and `docs/ARCHITECTURE.md` (replacing `docs/DENSE_AND_SPARSE_OVERVIEW.md`).

## [0.3.0] - 2026-12-01

### Added
- **General Triton Fusion Stack (`orbit_x2v/fusion_kernels.py`)**:
  - **Opt A (lossless)**: Scalar `temb6` broadcast, `triton_rmsnorm_adaln_to_bf16`, and in-place `triton_residual_gate_rmsnorm_` (`8.30×` faster RMSNorm/AdaLN, `-4.29 GiB` redundant activation memory on LingBot 73f).
  - **Opt B (lossless)**: In-place `triton_rmsnorm_rope_inplace` fusing Q/K RMSNorm and complex RoPE (`8.00×` faster, zero extra VRAM).
  - **Opt C (`sm_89+` conditional FP8)**: `triton_sage_fp8_full_attn` (Smooth-K + Smooth-V + per-block FP8 `QK^T` + per-channel FP8 `PV`).
- **Hardware-Adaptive Probing & Auto-Tuner (`orbit_x2v/hardware.py`)**:
  - `read_cgroup_available_mb()` and `probe_attention_backends()` (Flash vs cuDNN vs SageFP8 benchmark at startup).
  - `scalar_temb6`-aware `estimate_activation_workspace_mb()` reclaiming saved activation VRAM directly into `gpu_cache_slots`.
  - `rho_dma`-gated Strata hot-expert placement (`use_strata_hot_placement`) and `use_exact_page_pinning` host-RAM guard.
- **MAGI-2-preview (114B NVFP4) Support (`orbit_x2v/adapters/magi2.py`, `orbit_x2v/kernels_nvfp4.py`)**:
  - Lossless packed-nibble NVFP4 unswizzle + Ada `sm_89` fused Tiered Triton Grouped GEMM (`deterministic=True`).
  - Single-GPU (`24G` at `272p` lossless `<20.7 GiB`, `48G` at `540p`) and Dual-GPU `PP=2` + Overlapped CFG (`split_layer=22`, per-thread `@torch.inference_mode()`, sequential Step-0 kernel warmup).
  - Deferred `dma_done` sync before `run_moe` (`0.001 ms` / `0.0%` H2D stall on `540p`, `-20.9%` lossless speedup), CUDA event timing probe, trajectory routing profiler, and `plan_magi2_pruned_placement()` supporting non-uniform hot placement and cold-tail pruning (`-65%` Host RAM at `keep_expert_fraction=0.60`).
  - `orbit-x2v magi2-plan` pure-CPU capacity planner subcommand.
- **Exact Page-Aligned Pinned Memory & Low-RAM Streaming (`orbit_x2v/pinned_memory.py`, `orbit_x2v/tiers.py`, `orbit_x2v/adapters/lingbot.py`)**:
  - `ExactPinnedPool` (4 KiB `cudaHostRegister` / `cudaHostUnregister`), `POSIX_FADV_DONTNEED`, `malloc_trim(0)`, and `TieredExpertStore.close()`.
  - CPU-offloaded `AdaptiveStepCache(offload_to_cpu=True)` (`-3.15 GiB` VRAM on MAGI-2 `540p`) and Layer-0 `clone()` aliasing guard for in-place Opt A residual updates.
- **Verified Demo & Config Archive**:
  - Added presets in `configs/` (`magi2_single_*`, `magi2_dual_pp2_*`, updated `lingbot_*` with `precision_mode` / `attn_backend` / `fuse_*`).
  - Archived clean MP4 demos and visual grids in `assets/demos/`, `assets/grids/`, `docs/DEMO_ARCHIVE.md`, and `benchmarks/v0.3.0_baselines.json`.

### Rejected / Documented Negative Lessons
- **No BF16 pre-dequantization** of non-expert SDNQ linear layers (`+1,414.5 MiB` VRAM, `~1.00×` speedup).
- **No `w1+w3` dual-gate kernel fusion** inside `kernels.py` (`0.999×` speedup, `0 MiB` peak savings).
- **No `atomicAdd` MoE scatter (`deterministic=False`)** for MAGI-2 (`+57.6 ms/layer` slower on `sm_89` due to hot-expert FP32 atomic contention).

## [0.2.0] - 2026-11-29
- Added fused Tiered W4A16 Triton Grouped GEMM (`orbit_x2v/kernels.py`), zero-sync GPU scheduler, and `AdaptiveStepCache`.

## [0.1.0] - 2026-11-28
- Initial release of the OrbitX2V expert-granularity tiered VRAM / Host-RAM streaming engine for generative video MoE models.

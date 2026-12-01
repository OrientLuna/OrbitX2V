# Changelog

All notable changes to **OrbitX2V (`orbit-x2v`)** are documented in this file.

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

# OrbitX2V Architecture & Repository Guide (`v0.4.3`)

**English** | [简体中文](ARCHITECTURE_zh.md)

`OrbitX2V` unifies **Dense (`MiniMini-H3`)**, **Sparse MoE (`LingBot-30B`, `MAGI-2-114B`)**, **Unified Memory (`uma_resident`)**, and **Plugin-Driven Hardware Probing / Model Discovery** under one canonical package (`orbit-x2v` / `orbit_x2v`) and one companion ComfyUI repository ([`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)).

---

## 1. Repository Map

| Repository / Release Unit | Role | Version |
| :--- | :--- | :---: |
| **`OrientLuna/OrbitX2V`** (`orbit-x2v` on PyPI) | Core inference engine, plugin framework (`orbit_x2v/plugins/`), hardware/UMA policy, CLI (`orbit-x2v`), presets (`configs/`), and CPU/GPU test suites | `v0.4.3` |
| **`OrientLuna/ComfyUI-OrbitX2V`** | Standalone ComfyUI custom nodes (`OrbitX2VLingBotLoader`, `OrbitX2VLingBotSampler`, `OrbitX2VLoadH3UNET`, `OrbitX2VMagi2Planner`, `OrbitX2VHardwareProbe`) and ready-to-drag `example_workflows/` | `v0.4.3` |
| **`MiniMini-H3-FL2VA`**, **`MiniMini-H3-Ref2VA`**, **`MiniMini-H3-Regen2K`** | Co-designed `8.8–9.29 GiB` mixed W3A8/W4A8 + SVDQuant dense H3 checkpoints dual-hosted on **HuggingFace** (`OrientLuna/MiniMini-H3-*`) and **ModelScope** (`OrientLuna/MiniMini-H3-*`) | `v1.0` |

> Legacy duplicate node folders previously bundled inside `OrbitX2V` (`comfyui_node/` and `comfyui_orbitx2v/`) have been removed; `OrientLuna/ComfyUI-OrbitX2V` is the single source of truth for ComfyUI integration, and legacy `scripts/verify_16g.py` has been superseded by `orbit-x2v probe`.

---

## 2. Package Layout (`orbit_x2v/`)

```text
orbit-x2v/
├── orbit_x2v/
│   ├── __init__.py               # PEP 562 lazy exports (__version__ = "0.4.3"); safe without torch
│   ├── _selftest.py              # Packaged 5-check CPU self-test suite (python -O safe)
│   ├── uma.py                    # UMA detection & UMARuntimePolicy (effective-pool & cgroup clamped)
│   ├── hardware.py               # GPU/cgroup/attention/DMA probing + UMA-aware auto_tune_plan()
│   ├── cli.py                    # `orbit-x2v` CLI: info, probe, dense, run, magi2-plan, topology
│   ├── fusion_kernels.py         # Triton RMSNorm+AdaLN, RMSNorm+RoPE, SageFP8 (S_bucket)
│   ├── kernels.py                # Tiered W4A16 Triton Grouped GEMM
│   ├── kernels_nvfp4.py          # Zero-unpack NVFP4 Triton Grouped GEMM (MAGI-2)
│   ├── pinned_memory.py          # Exact 4 KiB cudaHostRegister pool, fadvise_dontneed, malloc_trim
│   ├── scheduler.py              # StageIsolatedPipeline, MoEDenoiseRunner, DraftGuidedRouterHint
│   ├── step_cache.py             # CPU-offloaded AdaptiveStepCache
│   ├── streamer.py               # Async double-buffered LayerStreamingEngine
│   ├── tiers.py                  # 3-tier VRAM / Pinned-RAM / Disk expert store
│   ├── plugins/
│   │   ├── hardware_probe.py     # Vendor-agnostic AcceleratorProbePlugin (cuda/rocm/mps/cpu) + topology classifier
│   │   ├── model_registry.py     # O(Header) CheckpointSignature, ModelFamilyPlugin & LoRAMapperPlugin registries
│   │   └── recommender.py        # Analytical OOM-safe memory & StepCache recommender + PolicyStrategyPlugin
│   ├── adapters/
│   │   ├── lingbot.py            # LingBot-Video-MoE-30B-A3B adapter
│   │   ├── magi2.py              # MAGI-2-preview-114B NVFP4 single & Dual-GPU PP=2 adapter
│   │   └── wan22.py              # Wan2.2-A14B dual-expert boundary adapter (experimental)
│   ├── dense/
│   │   ├── loader.py             # Structural ModelFamilyPlugin loader + rotational HDD guard + LoRA/w3a8/ConvRot checks + aimdo guard
│   │   ├── parallel_loader.py    # Thread-pooled mmap safetensors loader (~9.0 GiB/s) + header parser
│   │   ├── fast_attention.py     # Zero-copy Dense SageFP8 runtime hook (secondary-GPU context-safe)
│   │   ├── step_cache.py         # DenseStepCache hook (anti-aliasing gate clone + FixedSlotBlockStreamer stacking)
│   │   ├── streaming.py          # SequenceChunkedMLP, MmapHostPinnedRegion, FixedSlotBlockStreamer
│   │   └── runner.py             # Headless 3-stage MiniMaxH3Runner (Video + Image/P-H3 + owned-model discard)
│   ├── parallel/
│   │   ├── shared_weight_pool.py # Intra-GPU multi-CUDA-stream concurrent pool (context-safe)
│   │   ├── multi_gpu_pool.py     # Persistent DP multi-GPU worker pool with CPU affinity pinning
│   │   ├── disaggregated_rpc.py  # HTTP + safetensors wire StageRPCServer / proxy-bypass StageRPCClient
│   │   └── ulysses.py            # Ulysses Sequence Parallelism All-to-All & overhead estimator
│   └── backends/
│       ├── __init__.py           # PEP 562 lazy exports for runtime abstractions + backend registry
│       ├── base.py               # 7-stage ExecutionBackend contract & recommend_topology_from_snapshot()
│       ├── comfy_kitchen_backend.py # PyTorch / Comfy-Kitchen concrete ExecutionBackend
│       └── runtime.py            # DeviceRuntime (CUDA/ROCm/MPS/CPU), HostMemoryManager, KernelDispatcher, CommBackend
├── configs/                      # Named presets packaged via share/orbit-x2v/configs
├── docs/                         # HARDWARE_MATRIX.md, ARCHITECTURE.md, FRAMEWORK_COMPARISON.md, ...
└── tests/                        # CPU-offline, plugins, UMA, streaming, loader, engine core, and fusion test suites
```

---

## 3. Execution Paradigms & Plugin Architecture

### Core Execution Paradigms
1. **`discrete_offload`** *(Consumer `8–16 GB` GPUs & `24–48 GB` PCIe Workstations)*:
   - **Sparse MoE**: Tier-1 GPU hot-expert cache + 4 KiB-aligned `ExactPinnedPool` Tier-2 host ring + deferred `dma_done` sync behind attention + Triton zero-unpack INT4/NVFP4 kernels. Under tight RAM, `orbit-x2v run` strictly isolates Stage-1 `text_encoder` (dropping OS page cache cleanly before Stage 2), Stage-2 MoE adapter, and lazily loaded Stage-3 `AutoencoderKLWan`.
   - **Dense DiT**: `FixedSlotBlockStreamer` 2-slot fixed-address pinned host→device ring buffer (`rel_l2 = 0.0`, stackable with `DenseStepCache` by executing block 0 and tail blocks via the streamer) + `SequenceChunkedMLP` + rotational HDD sequential loading guard (`detect_storage_kind()`) + `aimdo` `ModelMMAP` / DynamicVBAR-safe cleanup.
2. **`uma_resident`** *(`128 GB+` Unified Memory Systems)*:
   - Detected automatically by `detect_unified_memory()` / `resolve_runtime_policy()` (`is_integrated=True`, SoC/APU fallback hints, cgroup ceiling, and live `host_available_gib`), dropping back to `uma_staged_resident` / `uma_staged_moe` under external memory pressure. Note: probe & runtime abstractions support `cuda`/`rocm`/`mps`/`cpu`, while full non-CUDA generation kernels are scheduled for `v0.5.0`.
3. **`hybrid_disaggregated` & Heterogeneous Multi-GPU**:
   - Pair a high-memory UMA node running `StageRPCServer` with discrete GPU compute workers, or schedule asymmetric multi-GPU rigs via `HeterogeneousMultiGpuStrategy` (**Stage-Split** assigning Stage-2 DiT to the stronger GPU and Stage-1/3 to auxiliary GPUs, or **Weighted Pipeline Parallel** proportional to `min(VRAM headroom, relative compute)`).

### Plugin Registries & Multi-GPU Context Safety (`orbit_x2v/plugins/`)
- **Hardware Probes (`AcceleratorProbePlugin`)**: Pluggable backend probing (`CudaProbePlugin`, `RocmProbePlugin`, `MpsProbePlugin`, `CpuFallbackProbePlugin`, plus custom vendor probes) outputs `HardwareSnapshot` and distinguishes `single_discrete`, `single_uma`, `multi_homogeneous`, and `multi_heterogeneous` (checking both VRAM ratio `< 0.85` and compute/arch asymmetry `< 0.78`).
- **Analytical Policy Recommender (`PolicyStrategyPlugin`)**: Computes latent token counts, Stage-2 activation footprints, `solve_dense_keep_gpu_blocks()`, `estimate_step_cache_vram_gib()` headroom gates (`1.2 GiB` margin floor), and host/cgroup RAM bounds without per-device hardcoding.
- **Structural Model & LoRA Plugins (`ModelFamilyPlugin`, `LoRAMapperPlugin`)**: Classifies checkpoints solely from `O(header)` tensor shapes, dtypes, and quantization metadata (ignoring filenames and hashes), enables fail-fast shape checks on pruned vs unpruned LoRA pairs, and delegates block rebuilds and key aliasing through pluggable registries.
- **Secondary-GPU Context Isolation**: `SVDQuantBypassLinear.forward()`, `SequenceChunkedMLP.forward()`, `FixedSlotBlockStreamer`, `DenseSageFP8`, and `SharedWeightInferencePool` automatically bind `torch.cuda.device(target_dev)` when executing on non-default devices (`cuda:1..N`), eliminating `comfy_kitchen` `__dlpack__` and Triton device-index mismatches.

---

## 4. Preset Naming Convention (`configs/`)

- `minimini_h3_*_svdq_16g.json` — Production `MiniMini-H3 v1.0` (`FL2VA`, `Ref2VA`, `Regen2K`) presets (`keep_gpu_blocks: "auto"`, `mlp_chunk_size: null` so CLI overrides and UMA detection work dynamically).
- `dense_h3_ref2va_{16g,12g,8g}.json` — Explicit W4A8 Reference-to-Audio-Video block-streaming presets (`keep=50 / 20 / 0`).
- `lingbot_*.json` — `LingBot-Video-MoE-30B-A3B` (`12g` / `16g` lossless & FastCache presets).
- `magi2_*.json` — `MAGI-2-preview-114B NVFP4` single-GPU (`24g` probe / `48g` lossless / StepCache / Pruned-60%) and dual-GPU `PP=2` presets.
- `uma_128g_*.json` — Explicit `uma_resident` presets for `128 GB+` unified-memory platforms (`h3_nvfp4_resident`, `moe_zero_swap_cache`, `disagg_hub`).
- `wan22_a14b_{16g,12g}.json` — Experimental `Wan2.2-A14B` configuration templates (surfaced under `experimental_presets` in `orbit-x2v info`).

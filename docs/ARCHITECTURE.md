# OrbitX2V Architecture & Repository Guide (`v0.4.0`)

**English** | [简体中文](ARCHITECTURE_zh.md)

`v0.4.0` unifies **Dense (`MiniMini-H3`)**, **Sparse MoE (`LingBot-30B`, `MAGI-2-114B`)**, and **Unified Memory (`uma_resident`)** execution under one canonical package (`orbit-x2v` / `orbit_x2v`) and one companion ComfyUI repository ([`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)).

---

## 1. Repository Map

| Repository / Release Unit | Role | Version |
| :--- | :--- | :---: |
| **`OrientLuna/OrbitX2V`** (`orbit-x2v` on PyPI) | Core inference engine, hardware/UMA policy, CLI (`orbit-x2v`), presets (`configs/`), verification scripts (`scripts/`), and CPU/GPU test suites | `v0.4.0` |
| **`OrientLuna/ComfyUI-OrbitX2V`** | Standalone ComfyUI custom nodes (`OrbitX2VLingBotLoader`, `OrbitX2VLingBotSampler`, `OrbitX2VLoadH3UNET`, `OrbitX2VMagi2Planner`, `OrbitX2VHardwareProbe`) and ready-to-drag `example_workflows/` | `v0.4.0` |
| **`MiniMini-H3-FL2VA`**, **`MiniMini-H3-Ref2VA`**, **`MiniMini-H3-Regen2K`** | Co-designed `8.8–9.29 GiB` mixed W3A8/W4A8 + SVDQuant dense H3 checkpoints dual-hosted on **HuggingFace** (`OrientLuna/MiniMini-H3-*`) and **ModelScope** (`OrientLuna/MiniMini-H3-*`) | `v1.0` |

> Legacy duplicate node folders previously bundled inside `OrbitX2V` (`comfyui_node/` and `comfyui_orbitx2v/`) have been removed in `v0.4.0`; `OrientLuna/ComfyUI-OrbitX2V` is the single source of truth for ComfyUI integration.

---

## 2. Package Layout (`orbit_x2v/`)

```text
orbit-x2v/
├── orbit_x2v/
│   ├── __init__.py               # PEP 562 lazy exports (__version__ = "0.4.0"); safe without torch
│   ├── uma.py                    # UMA detection & UMARuntimePolicy (discrete_offload vs uma_resident)
│   ├── hardware.py               # GPU/cgroup/attention/DMA probing + UMA-aware auto_tune_plan()
│   ├── cli.py                    # `orbit-x2v` CLI: info, dense, run, magi2-plan, topology
│   ├── fusion_kernels.py         # Triton RMSNorm+AdaLN (Opt A), RMSNorm+RoPE (Opt B), SageFP8 (Opt C)
│   ├── kernels.py                # Tiered W4A16 Triton Grouped GEMM
│   ├── kernels_nvfp4.py          # Zero-unpack NVFP4 Triton Grouped GEMM (MAGI-2)
│   ├── pinned_memory.py          # Exact 4 KiB cudaHostRegister pool, fadvise_dontneed, malloc_trim
│   ├── scheduler.py              # StageIsolatedPipeline, MoEDenoiseRunner, DraftGuidedRouterHint
│   ├── step_cache.py             # CPU-offloaded AdaptiveStepCache
│   ├── streamer.py               # Async double-buffered LayerStreamingEngine
│   ├── tiers.py                  # 3-tier VRAM / Pinned-RAM / Disk expert store
│   ├── adapters/
│   │   ├── lingbot.py            # LingBot-Video-MoE-30B-A3B adapter
│   │   ├── magi2.py              # MAGI-2-preview-114B NVFP4 single & Dual-GPU PP=2 adapter
│   │   └── wan22.py              # Wan2.2-A14B dual-expert boundary adapter (experimental)
│   ├── dense/
│   │   ├── loader.py             # Heterogeneous block-pruned + SVDQuantBypassLinear H3 loader
│   │   ├── parallel_loader.py    # Thread-pooled mmap safetensors loader (~9.0 GiB/s)
│   │   ├── streaming.py          # SequenceChunkedMLP, MmapHostPinnedRegion, FixedSlotBlockStreamer
│   │   └── runner.py             # Headless 3-stage MiniMaxH3Runner (Stage1->Stage2->Stage3)
│   ├── parallel/
│   │   ├── shared_weight_pool.py # Intra-GPU multi-CUDA-stream concurrent pool
│   │   ├── disaggregated_rpc.py  # HTTP + safetensors wire StageRPCServer / StageRPCClient
│   │   └── ulysses.py            # Ulysses Sequence Parallelism All-to-All & overhead estimator
│   └── backends/
│       ├── base.py               # 7-stage ExecutionBackend contract & recommend_topology()
│       └── comfy_kitchen_backend.py # PyTorch / Comfy-Kitchen concrete ExecutionBackend
├── configs/                      # Named presets packaged via share/orbit-x2v/configs
├── orbit_x2v/plugins/            # Hardware probe, model family, LoRA mapper & policy plugins
├── docs/                         # HARDWARE_MATRIX.md, ARCHITECTURE.md, FRAMEWORK_COMPARISON.md, ...
└── tests/                        # CPU-offline, UMA, streaming, engine core, and fusion test suites
```

---

## 3. Three First-Class Execution Paradigms

1. **`discrete_offload`** *(Consumer 8–16 GB GPUs & 24–48 GB PCIe Workstations)*:
   - **Sparse MoE**: Tier-1 GPU hot-expert cache + 4 KiB-aligned `ExactPinnedPool` Tier-2 host ring + deferred `dma_done` sync behind attention + Triton zero-unpack INT4/NVFP4 kernels.
   - **Dense DiT**: `FixedSlotBlockStreamer` 2-slot fixed-address pinned host→device ring buffer (`rel_l2 = 0.0`) + `SequenceChunkedMLP` to keep `1080p`/`2K` peaks under `12–16 GiB`.
2. **`uma_resident`** *(Unified Memory Systems such as NVIDIA DGX Spark GB10)*:
   - Detected automatically by `detect_unified_memory()` / `resolve_runtime_policy()` (`is_integrated=True`, name signatures, or mirrored GPU/RAM pool `>= 64 GiB`).
   - Disables block offload, MoE expert swap (`ring_layers = 0`, `pinned_ram_slots = 0`), draft offload, `pin_memory` double-copy overhead, `SequenceChunkedMLP`, and `Tiled VAE`.
3. **`hybrid_disaggregated`** *(Cluster & LAN Disaggregation)*:
   - Pair a high-capacity UMA node running `StageRPCServer` (resident `Qwen3-VL 32B` + Fast/Std VAEs over HTTP+safetensors) with discrete GPU workers, or plan intra-node multi-GPU `PP=2`, `SharedWeightInferencePool`, and `UlyssesSP` (`SP=2/4`) topologies via `orbit-x2v topology`.

---

## 4. Preset Naming Convention (`configs/`)

- `minimini_h3_*_svdq_16g.json` — Production `MiniMini-H3 v1.0` (`FL2VA`, `Ref2VA`, `Regen2K`) presets (`keep_gpu_blocks: "auto"`, `mlp_chunk_size: null` so CLI overrides and UMA detection work dynamically).
- `dense_h3_ref2va_{16g,12g,8g}.json` — Explicit W4A8 Reference-to-Audio-Video block-streaming presets (`keep=50 / 20 / 0`).
- `lingbot_*.json` — `LingBot-Video-MoE-30B-A3B` (`12g` / `16g` lossless & FastCache presets).
- `magi2_*.json` — `MAGI-2-preview-114B NVFP4` single-GPU (`24g` probe / `48g` lossless / StepCache / Pruned-60%) and dual-GPU `PP=2` presets.
- `uma_spark_*.json` — Explicit `uma_resident` presets for DGX Spark (`h3_nvfp4_resident`, `moe_zero_swap_cache`, `disagg_hub`).
- `wan22_a14b_{16g,12g}.json` — Experimental `Wan2.2-A14B` configuration templates (surfaced under `experimental_presets` in `orbit-x2v info`).

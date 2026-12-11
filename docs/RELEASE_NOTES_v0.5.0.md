# OrbitX2V `v0.5.0` Release Notes

**English** | [简体中文](RELEASE_NOTES_v0.5.0_zh.md)

**Release Date**: 2026-12-11  
**Focus**: Multi-family dense architecture decoupling, unified tight-VRAM (`8–20 GB`) encoder & adapter runtime, full native ComfyUI LoRA zero-repack bypasses, `pi-H3` (`2/4-step + DWD`) end-to-end execution, live `comfy_kitchen` backend probing with CUDA OOM backoff checkpoints, physical `10 GB` / `20 GB` / `48 GB` E2E verification across `Wan2.2 A14B`, `HunyuanVideo 1.5`, and `LTX-2.5 22B`, plus physical 2-GPU `UlyssesSP SP=2` scaling.

---

## Highlights

### 1. Multi-Family Architecture Decoupling & Plugin Discovery
- **`BlockSequenceProtocol` (`orbit_x2v/dense/block_protocol.py`) & Entry-Point Discovery (`orbit_x2v/plugins/discovery.py`)**: Decoupled `FixedSlotBlockStreamer`, `DenseStepCache`, and `SequenceChunkedMLP` from MiniMax-H3 assumptions; added built-in structural model-family plugins for **`Wan2.2`**, **`HunyuanVideo 1.5`**, and **`LTX-2` / `LTX-2.5`**.
- **Runtime Primitives & Scope Transparency (`orbit_x2v/runtime_primitives.py`, `orbit_x2v/cli.py`)**: Consolidated admission checks, single-copy pinned streaming (`SingleCopyPinnedStreamer`), EN/ZH budget-exceeded actionable error formatting (`format_budget_error_guidance`), and explicit CLI/runtime notices stating that non-CUDA accelerator backends are currently unavailable (abstraction contracts only) and MoE support covers validated model adapters.

### 2. Unified Tight-VRAM Stage-1 Encoder & `pi-H3` DWD Support
- **`orbit_x2v/encoder_runtime.py` & `orbit_x2v/dense/text_encoder.py`**: Unified the `Qwen3-VL-8B + ClipProj` lightweight encoder (`encoding_mode="lightweight_plato"`) with automatic `bitsandbytes` NF4 (`orbit-x2v[bnb]`) and zero-dependency INT8 fallback to unlock full `10 GB` `MiniMini-H3` E2E generation, plus strict `32B` encoder fail-fast budget validation (refusing silent quality downgrades).
- **`orbit_x2v/dense/pi_h3.py`**: Added contract validation (`validate_pi_h3_contract`), DX sigma scheduling, DWD pixel decoding (`decode_pi_h3_video_pixels` bypassing `4.9 GiB` Video VAE), and full `dwd_size_gib` + `adapter_patch_size_gib` metering so `keep_gpu_blocks=-1` automatically accounts for the entire `3.55 GiB` DWD adapter footprint (`9/50` on `10 GB`, `26/50` on `20 GB`, `50/50` on `24 GB`).

### 3. Universal Native LoRA Zero-Repack Bypass & CUDA Safety Checkpoints
- **Universal LoRA/LoCon/LoHa/LoKr/DoRA Runtime Bypass (`orbit_x2v/dense/loader.py`)**: Eliminates dropped layers and >3 min CPU eager requantization when attaching native ComfyUI LoRAs to SVDQuant/W4A8 layers (`0` dropped layers across 4-way clone/remove/reload regressions). Hardened `SVDQuantBypassLinear._apply()` against PyTorch `swap_tensors` errors during OOM unwind.
- **`comfy_aimdo` & Live CUDA Checkpoints (`ComfyUI-OrbitX2V`)**: Exempts standard `TensorCoreFP8*` layouts (`Wan2.2`) so unquantized dense models defer cleanly to `comfy_aimdo` on `20 GB+` GPUs while staying under `orbit_x2v_2slot_streamer` on `<11.5 GiB` GPUs and protecting quantized layers (`SVDQuant`, etc.). Added live `comfy_kitchen` backend capability probing, non-double-deducting external VRAM pressure awareness, and bounded CUDA OOM adaptive block backoff (`40 → 27` verified live on `20 GB`), plus Stage-1 `_AutoUnloadClipProxy` for `≤20 GB` GPUs.
- **Rotational HDD Optimization (`orbit_x2v/dense/parallel_loader.py`)**: Added `posix_fadvise(POSIX_FADV_SEQUENTIAL)` and single-worker serialization on spinning disks.

### 4. Real-Hardware Verification Highlights
- **Physical `10 GB` (`sm_86`)**:
  - `MiniMini-H3 + pi-H3 DWD` (`640×384×22f`) passed A+V E2E at `8.40 GiB` Stage-2 NVML (`50.73s` total).
  - `Wan2.2 A14B Dual-Expert FP8` (`832×480×33f`, 20 steps sequential high/low-noise + 16-ch `wan_2.1_vae`) passed E2E at `keep=12/40` (`7.02 GiB` Stage-2 NVML / `14.04 GiB` RSS / `477.1s`).
  - `HunyuanVideo 1.5 480p T2V FP8` (`832×480×33f`, 30 steps, `CFG 1.0`) passed E2E at `keep=32/54` (`6.33 GiB` Stage-2 NVML / `159.8s` total).
- **Physical `20 GB` (`sm_86`)**: `MiniMini-H3 + 32B encoder + pi-H3 DWD` (`1024×576×124f`) passed E2E with zero manual overrides (`16.86 GiB` Stage-1 auto-unloaded to `0.73 GiB`, `26/50` Stage-2 at `15.52 GiB`, `dwd_decode=0.066s`). All `10–16 GB` E2E workflows also run with wider headroom.
- **Physical `48 GB` & Dual `48 GB`**: `LTX-2.5-22B INT8-ConvRot` (`768×512×49f @ 24 fps` + `48 kHz` stereo audio, 8 distilled steps) passed full A+V E2E cleanly (`20.29 GiB` Stage-2 peak, `2.30s` denoise / `3.47 it/s`); physical 2-GPU `UlyssesSP` (`SP=2` NCCL, non-P2P PCIe) achieved exact `0.0` numeric diff and **`1.125×`** (`32k`), **`1.431×`** (`65k`), and **`1.671×`** (`131k` tokens) speedup, alongside `DP=2` (`MultiGPUDenseWorkerPool`) and `StageRPC` `cuda:1↔cuda:0` (`0.0` diff) regressions.

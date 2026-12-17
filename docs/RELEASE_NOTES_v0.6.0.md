# OrbitX2V v0.6.0

[简体中文](RELEASE_NOTES_v0.6.0_zh.md)

Release `0.6.0` establishes a clean residency ownership boundary between OrbitX2V and ComfyUI's native memory management (`ModelPatcher` / `aimdo`), splits VRAM and host-RAM budget planning, eliminates duplicate checkpoint loads during `auto` routing, and reports honest schema `v3` memory diagnostics.

### Key Architectural Changes
- **Explicit Residency Ownership (`dense/residency.py`, `dense/stage_admission.py`)**: Added `ownership_mode` (`"auto"`, `"native"`, `"streamed"`), `resolve_residency_ownership()`, and honest `residency_owner` telemetry (`comfy_model_patcher`, `comfy_aimdo`, or `orbit_streamer`). Models that fit natively delegate cleanly to ComfyUI without redundant Orbit streamer overhead; tight-VRAM workloads engage OrbitX2V's 2-slot async block streamer (`disable_dynamic=True`).
- **Separate VRAM & Host-RAM Budgeting (`dense/residency.py`)**: Added dedicated host-memory estimation and tight-RAM admission helpers (`plan_host_ram_budget()`, `measure_host_memory()`, `estimate_streamed_host_peak_bytes()`, `estimate_full_model_bytes()`), reporting `estimated_vram_peak_mib`, `estimated_host_peak_mib`, and `orbit_streamer_host_peak_mib` (`estimated_host_peak_mib` is `null` when delegated to native ComfyUI offload).
- **Single-Load Header Routing (`dense/residency.py`)**: `inspect_checkpoint_residency_header()` inspects checkpoint metadata before instantiating weights so `auto` routing resolves ownership in a single weight load (`load_calls == 1`).
- **Native Patcher & Error Cleanup Probe (`dense/residency.py`)**: `probe_native_patcher_layout()` verifies ComfyUI `ModelPatcher` compatibility across `bfloat16`, `TensorCoreFP8Layout`, and `AsymW4A8Int8Layout` (`max_diff = 0.0`) and confirms zero retained CUDA bytes on forward exception cleanup (`post_unload_alloc_delta_bytes = 0`).

### Multi-GPU Physical Verification
- **Physical RTX 5060 Ti 16 GB (native 16 GB + simulated 12 GB / 10 GB VRAM pressure via `VramOccupierGuard`)**:
  - `33/33` L1 lifecycle smoke cases passed (`S1–S11` × `native16`, simulated `pressure12`, simulated `pressure10`), including recoverable OOM backoff (`S10`) and Stacked Orbit+Native LoRA interplay (`S9`).
  - Native Blackwell TensorCore NVFP4 (`F1_nvfp4_fl2va`) passed at both `native16` and simulated `pressure12` (`scaled_mm_nvfp4_calls = 6000`, `dequantize_nvfp4_calls = 0`).
  - 33-frame Wan2.2 Fun-VACE 14B W4A8 dual-expert E2E with `VaceHintStepCache("auto")` (`cpu_pinned`) passed at `11.671 GiB` peak allocated VRAM (`378.33 s` sampling, `PSNR 37.786 dB` and `SSIM 0.99845` vs FP8 teacher).
  - Multi-family `ownership_mode` routing probes (MiniMini-H3 FL2VA SVDQ, LTX-2.5 22B SVDQ, Wan2.2 Fun-VACE 14B FP8) all resolved in 1 load (`load_calls == 1`) with `0.0 MiB` post-detach CUDA residual.
- **Physical RTX 3080 20 GB & CMP 90HX 10 GB**:
  - `probe_native_patcher_layout(use_comfy_patcher=True)` passed (`max_diff = 0.0`) across `bfloat16`, `TensorCoreFP8Layout`, `AsymW4A8Int8Layout`, and CUDA forward-error cleanup on both GPUs.
  - Physical `20 GB` routed HunyuanVideo 1.5 FP8 and MiniMini-H3 FL2VA SVDQ to `native` (`comfy_model_patcher`) in `auto` mode (`0.0 MiB` post-detach residual), while physical `10 GB` routed MiniMini-H3 FL2VA SVDQ to `streamed` (`orbit_streamer`, `24/50` blocks, `5123.56 MiB` loaded, `0.0 MiB` post-detach residual).

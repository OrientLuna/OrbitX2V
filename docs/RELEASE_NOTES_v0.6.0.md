# OrbitX2V v0.6.0

[简体中文](RELEASE_NOTES_v0.6.0_zh.md)

Release `0.6.0` establishes a clean residency ownership boundary between OrbitX2V and ComfyUI's native memory management (`ModelPatcher` / `aimdo`), splits VRAM and host-RAM budget planning, eliminates duplicate checkpoint loads during `auto` routing, and upgrades memory diagnostics to `schema_version = 3`.

### Key Architectural Changes
- **Explicit Residency Ownership (`dense/residency.py`, `dense/stage_admission.py`, `dense/__init__.py`)**: Added `ownership_mode` (`"auto"`, `"native"`, `"streamed"`), `resolve_residency_ownership()`, and honest `residency_owner` telemetry (`comfy_model_patcher`, `comfy_aimdo`, or `orbit_streamer`). Checkpoints that fit natively delegate cleanly to ComfyUI without redundant Orbit streamer overhead; tight-VRAM workloads engage OrbitX2V's 2-slot async block streamer (`disable_dynamic=True`).
- **Separate VRAM & Host-RAM Budgeting (`dense/residency.py`)**: Added dedicated host-memory estimation and tight-RAM admission helpers (`plan_host_ram_budget()`, `measure_host_memory()`, `estimate_streamed_host_peak_bytes()`, `estimate_full_model_bytes()`), reporting `estimated_vram_peak_mib`, `estimated_host_peak_mib`, and `orbit_streamer_host_peak_mib` (`estimated_host_peak_mib` is `null` when delegated to native ComfyUI offload).
- **Single-Load Header Routing (`dense/residency.py`)**: `inspect_checkpoint_residency_header()` inspects checkpoint metadata before instantiating weights so `auto` routing resolves ownership in a single weight load (`load_calls == 1`).
- **Native Patcher & Error Cleanup Probe (`dense/residency.py`)**: `probe_native_patcher_layout()` verifies ComfyUI `ModelPatcher` compatibility across `bfloat16`, `TensorCoreFP8Layout`, and `AsymW4A8Int8Layout` (`max_diff = 0.0`), rejects broadcastable output shape mismatches, and confirms zero retained CUDA bytes on forward exception cleanup (`post_unload_alloc_delta_bytes = 0`).

### Multi-GPU Physical Verification
- **Physical RTX 5060 Ti 16 GB (native 16 GB + simulated `12 GB*` / `10 GB*` VRAM pressure via `VramOccupierGuard`)**:
  - `33/33` L1 lifecycle smoke cases passed (`S1–S11` × `native16`, simulated `pressure12`, simulated `pressure10`), covering recoverable OOM backoff (`S10`) and stacked Orbit+Native LoRA interplay (`S9`).
  - Blackwell native TensorCore NVFP4 passed E2E without fallback (`scaled_mm_nvfp4_calls = 6000`, `dequantize_nvfp4_calls = 0` on MiniMini-H3 FL2VA at both `native16` and `pressure12`, and on MiniMini-H3 Ref2VA at `native16`; `scaled_mm_nvfp4_calls = 1600`, `dequantize_nvfp4_calls = 0` on FastH3-OmniRef QAD NVFP4 at `11.059 GiB` peak).
  - Full E2E passes across 6 model families: TriPrism -> ReGen2K 2-stage (`832×480×56f`), MiniMini-H3 FL2VA SVDQ + StepCache at simulated `pressure12` (`8.077 GiB` peak, `reclaim=True`), MiniMini-H3 Ref2VA SVDQ (`9.173 GiB`), FastH3-Omni 8-step (`11.289 GiB`), LTX-2.5 22B distilled W4A8 (`11.036 GiB`) and Mixed-W6W4 (`11.114 GiB`) 25f AV (`owner=streamed`, `load_calls=1`), and 33-frame Wan2.2 Fun-VACE 14B W4A8 dual-expert E2E with `VaceHintStepCache("auto")` (`cpu_pinned`, `11.671 GiB` peak, `PSNR 37.786 dB` / `SSIM 0.99845` vs FP8 teacher).
  - Multi-family `ownership_mode` routing probes (`ComfyUI v0.49.0`) resolved in 1 weight load (`load_calls == 1`) with `0.0 MiB` post-detach CUDA residual: MiniMini-H3 FL2VA SVDQ `auto -> native`; LTX-2.5 22B Mixed-W6W4 `auto -> streamed` (`34/48`); Wan2.2 Fun-VACE 14B FP8 `auto -> streamed` (`21/40`), `native -> native`, `streamed -> streamed`.
- **Physical RTX 3080 20 GB & CMP 90HX 10 GB**:
  - `probe_native_patcher_layout(use_comfy_patcher=True)` passed all 4 probes (`bf16`, `TensorCoreFP8Layout`, `AsymW4A8Int8Layout` with `max_diff = 0.0`, and CUDA forward-error cleanup with `0` leaked bytes) on both GPUs.
  - Physical `20 GB` routed HunyuanVideo 1.5 FP8 (`54/54`) and MiniMini-H3 FL2VA SVDQ (`50/50`) to `native` (`comfy_model_patcher`, `0.0 MiB` post-detach residual); physical `10 GB` routed MiniMini-H3 FL2VA SVDQ to `streamed` (`orbit_streamer`, `24/50`, `5123.56 MiB` loaded, `0.0 MiB` post-detach residual).

### Cross-Platform CI
- Verified locally (`238 passed, 2 skipped`, strict semver, full AST platform-import check, wheel build) and via GitHub Actions precheck across Ubuntu 24.04 & Windows 2025 (`Python 3.11–3.13`), Windows Embeddable `Python 3.13`, `ComfyUI v0.49.0` contracts, and `min-engine-floor` (`orbit-x2v == 0.5.4.1`).

\* Tiers marked with `*` were tested under simulated VRAM caps on physical 16 GB hardware.

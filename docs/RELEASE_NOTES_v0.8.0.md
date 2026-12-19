# OrbitX2V `v0.8.0` Release Notes

**English** | [简体中文](RELEASE_NOTES_v0.8.0_zh.md)

> This release preserves the `v0.7.0` lowest verified capacity (10 GB physical VRAM) and quantized co-optimization stack while adding a decoupled headless runtime, a persistent pixel TUI, agent-friendly Playbooks, and unified `[orbit:perf]` telemetry. Baseline 10 GB / 16 GB benchmarks remain in [README](../README.md).

---

## What's New

### 1. Decoupled Headless CLI &amp; Playbooks (Zero-`torch` Parent)
- Extracted the `JobSpec v1` contract layer and zero-`torch` / zero-ComfyUI `core/discovery.py` auto-discovery module.
- **`orbit-x2v validate`**: Batch-validates one or more `JobSpec` JSON files offline (e.g. `playbooks/*.json`).
- **`orbit-x2v job quick`**: Pass `--model` and `--prompt` to auto-infer family, default steps, resolution, frame count, and `ORBIT_MODELS_DIR` / `ORBIT_COMFYUI_DIR`.
- **`orbit-x2v job run`**: Executes a single JSON job, writing structured `events.jsonl`, atomic `result.json`, and standard exit codes (`0` succeeded / `1` failed / `2` validation or admission rejection / `130` `SIGINT` cancelled / `143` `SIGTERM` cancelled).
- Added 4 reusable JSON job templates under `playbooks/{h3_t2v,h3_i2v_fastvae,ltx25_av,hunyuan15_t2v}.json` (`h3_i2v_fastvae.json` runs T2V by default; add `input.first_frame` for I2V) — see [playbooks/README.md](../playbooks/README.md).

### 2. Persistent Pixel TUI (`orbit-x2v tui`)
- Single-screen persistent console with **live diffusion preview** (auto-detects Kitty Graphics Protocol with half-block fallback).
- Defaults to English with live `L` switching between **EN / ZH / JA**.
- Auto-discovers local checkpoints and applies sensible defaults per family/derivative (TriPrism 8s / 4s, Ref2VA, Regen2K), with post-run `[R]` retry, `[N]` Seed+1, and `Tab` fullscreen HUD.

### 3. Multi-Family Headless Runners &amp; Unified `[orbit:perf]` Telemetry
- Unified headless worker dispatch across 4 video families: `MiniMax-H3` (including TriPrism, FastVAE, Ref2VA, Regen2K), `LTX-2.5 22B`, `HunyuanVideo 1.5`, and `Wan2.2 A14B` dual-expert.
- Instrumented headless runners and ComfyUI fast paths record `fast_path`, backend name, fallback reason (e.g. distilled short-step guard), stage timings, and peak VRAM, visible via `"perf"` events in `events.jsonl`, `outputs.perf_lines` in `result.json`, or the TUI status line.

### 4. Process-Group Isolation &amp; Clean Cancellation Fix
- Each job runs in an isolated process group. Fixed parent `SIGINT` / `SIGTERM` handling to immediately write `cancel.request` and forward `SIGTERM` (escalating to `SIGKILL`) to the worker process group.
- **Test boundary &amp; single-run result (Linux / POSIX process group)**: Sending `SIGINT` mid-run to the CLI process group of a MiniMini-H3 job on `RTX 4090 D 24 GB` exited in **0.32 s** with exit code **`130`**, `result.json` status `CANCELLED`, **`0 MiB`** VRAM residue, `+0.012 GiB` host RAM delta, and zero surviving worker processes.

---

## Compatibility &amp; Matrix Updates

- **ComfyUI compatibility**: `ComfyUI-OrbitX2V` preserves the existing **12 public node** contract with registration and snapshot tests passing; live `RTX 4090 D 24 GB` E2E verified `OrbitX2VFastVAEDecode` in **`1.034–1.058 s`**, `3.502 GiB`, `oom_retries=0`.
- **Hardware matrix**: Added `RTX 4090 D 24 GB (sm_89)` multi-family headless and ComfyUI verification results (see [HARDWARE_MATRIX.md](HARDWARE_MATRIX.md)).
- **Unit tests**: `orbit-x2v` `317 passed, 2 skipped`; `ComfyUI-OrbitX2V` `83 passed`.

---

## Deferred / Not Included
- Training-free coarse-to-fine `Spectral Tracing` (`c2f_no_lora`) is deferred pending I2V face-consistency evaluation.

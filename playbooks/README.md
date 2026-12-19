# OrbitX2V Agent-First Playbooks (v0.8)

Ready-to-run `JobSpec v1` JSON templates designed for both humans and coding agents.

## Environment Placeholders

Playbooks use two optional placeholders that expand automatically inside `JobSpec.load_json(...)`:

- `${ORBIT_MODELS_DIR}` — resolved from `ORBIT_MODELS_DIR`, `./models`, `../models`, `~/models`, or `~/external/orvideo/models`.
- `${ORBIT_COMFYUI_DIR}` — resolved from `ORBIT_COMFYUI_DIR`, `./ComfyUI`, `../ComfyUI`, `~/ComfyUI`, or `~/external/orvideo/ComfyUI`.

If a directory is not found locally, placeholders remain untouched so offline `orbit-x2v validate playbooks/*.json` stays green with zero `torch` / CUDA imports.

## One-Line Commands

```bash
# Offline zero-torch validation
orbit-x2v validate playbooks/*.json

# Run a playbook headless (no TTY / no persistent TUI)
ORBIT_MODELS_DIR=/path/to/models ORBIT_COMFYUI_DIR=/path/to/ComfyUI \
  orbit-x2v job run playbooks/hunyuan15_t2v.json --no-stay --preview off

# Minimal 2-flag CLI (auto-infers family, steps, size, frames, models_dir, comfyui_dir)
orbit-x2v job quick \
  --model /path/to/models/patch055/triprism_fullwidth_mixed_w6_w4_svdq32_distilled.safetensors \
  --prompt "A coastal commuter train crossing a steel viaduct at sunrise" \
  --no-stay
```

## Playbooks

| File | Family | Highlights |
| --- | --- | --- |
| `h3_t2v.json` | `minimini-h3` | Base 20-step audio-video T2V (`832×480`, 56f, SageFP8 + StepCache `0.15`) |
| `h3_i2v_fastvae.json` | `minimini-h3` | TriPrism 8-step distilled + `fast_h3_vae_noncausal_24l_bf16` (add `input.first_frame` for I2V) |
| `ltx25_av.json` | `ltx25` | LTX-2.5 22B INT8-ConvRot distilled 8-step audio-video (`768×448`, 65f) |
| `hunyuan15_t2v.json` | `hunyuan15` | HunyuanVideo 1.5 480p distilled 8-step T2V (`832×480`, 49f) |

## Machine-Readable Output Contract

Every job writes to `output.directory`:

- `events.jsonl` — streaming lifecycle events (`queued`, `admission`, `spawn`, `cuda_ready`, `stage_start`, `step_preview`, `perf`, `stage_end`, `process_exited`, `memory_recovered`).
- `result.json` — atomic final summary including `status`, `exit_code`, `outputs` (with `outputs.perf_lines`), and `metrics`.
- `validate` checks `JobSpec` JSON schema offline only; local checkpoint presence and memory admission are checked at runtime.
- `[orbit:perf]` — single-line non-silent telemetry declaring `fast_path=ON|OFF`, `backend=...`, `fallback=...`, timings, and peak VRAM.

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | `SUCCEEDED` |
| `1` | Worker generation failure (`FAILED`) |
| `2` | Invalid spec, preflight/admission rejection, or `OOM` guard refusal |
| `130` | Clean cancellation via `SIGINT` or `cancel.request` (`CANCELLED`) |
| `143` | Clean cancellation via `SIGTERM` (`CANCELLED`) |

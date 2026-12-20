# OrbitX2V `v0.9.0` Release Notes

**English** | [简体中文](RELEASE_NOTES_v0.9.0_zh.md)

> This release adds `Sol-Attn`, `SLA`, and `VSA2` sparse attention backends with unified `[orbit:perf]` telemetry, atomic mixed-adapter SVDQuant LoRA attachment, 42-block pruned MiniMax-H3 compatibility, unpinned streaming copy hardening, and the ComfyUI decoupling blueprint. All measurements below separate DiT-only runs from end-to-end timings and note sparse-attention trajectory drift honestly.

---

## What's New

### 1. Sparse Attention Backends (`Sol-Attn` / `SLA` / `VSA2`)
- Integrated `comfy_kitchen.sol_attn`, `sla`, and `vsa2_attn` via `orbit_x2v/dense/fast_attention.py` with `dense_blocks=(0, 1)` protection, `Path-1` VSA2 gate/sequence checks (`vsa2_gate_unavailable`, `vsa2_seq_mismatch`), and refcounted block-index tracking (`_orbit_bidx_tracker`).
- Exposed `sparse_attention` and FastH3 `vsa2` preset options in `ComfyUI-OrbitX2V` (with automatic `cu128`/CPU fallback guards).

#### Same-Weight DiT-Only Benchmarks (`832×480 · 124 frames · 20 steps`)

| GPU & Weight | SDPA Baseline (DiT) | `Sol-Attn (tau=1.0)` (DiT) | Peak VRAM | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `RTX 5060 Ti 16 GB` · `FL2VA NVFP4` | `249.89 s` | **`117.05 s`** (`2.13×`) | `13.11 GiB` | `960/1000` fast (`dense_blocks=0–1`), `20.72 dB` PSNR vs SDPA |
| `RTX 4090 D 24 GB` · `FL2VA SVDQ` | `89.35 s` | **`42.82 s`** (`2.09×`) | `11.36 GiB` | `960/1000` fast, `12.83 dB` PSNR (framing/trajectory drift) |
| `RTX 3080 20 GB` · `FL2VA SVDQ` (harness) | `571.79 s` | **`106.35 s`** (`5.38×`) | `11.50 GiB` | `960/1000` fast, harness baseline |

- **Honest Caveat**: Sparse attention can alter camera framing and motion trajectories compared with exact SDPA. Keep exact SDPA or `SageFP8` for pixel-parity regression gates.
- **`SLA` Note**: Using `kof=None` avoids the `kof=0` kernel slowdown (`RTX 4090 D`: `43.74 s`, `2.04×`, `15.68 dB`; `RTX 5060 Ti`: `~119 s`).
- **`FastH3-Omni` + `VSA2`**: Verified on Blackwell `cu130` (`64.51 s`, `1.68×` on `RTX 5060 Ti`).

### 2. Atomic Mixed-Adapter LoRA Helper & Community Ecosystem Validation
- Hardened `apply_lora_to_svdquant_model` (`orbit_x2v/dense/loader.py`) with overlap rejection, `meta` tensor pre-checks, atomic Phase 4 rollback, and unpinned host-stream `wait_event` safety (`orbit_x2v/dense/streaming.py`).
- Verified against real community adapters without full-base dequantization on attach:
  - `CodecOPSD-H3-Ref2VA`: `296/296` matched, `0` unmatched (`RTX 4090 D`: `50.61 s` DiT with `Sol-Attn`).
  - `lightx2v/Minimax-h3-Turbo` (`4step v1.3` / `8step v1.2` / `ref2v_turbo_8step_v1.1`): `208/208` block + refiner modules matched (`0.013–0.025 s` in-memory attach). **Pruned-base note**: `fl2v_turbo_8step_v1.2` (`153` tensors) and `DWD_Ultraframe` (`102` tensors) ship unpruned `.adaln_proj.` keys (`in=2688` vs pruned `in=8`); skip `.adaln_proj.` when attaching to pruned `adaln_curve_grid` checkpoints.
  - `Character-Swap-LoRA v1.5`: `208/208` matched (`0.013 s` in-memory attach on `Singularity V3`; scenic stability tested only, not human identity-swap fidelity).

### 3. 42-Block Pruned MiniMax-H3 Compatibility & Companion Checkpoints
- Added pure-CPU unit tests (`tests/test_v09_h3_42b.py`) and verified 42-block real-BI pruned H3 checkpoints end to end across `RTX 4090 D 24 GB`, `RTX 5060 Ti 16 GB` (`resident_mode=true`, `99.24 s` DiT), and physical `10 GB CMP 90HX` (`8.97 GiB` DiT peak, unpinned streaming fallback).
- Companion quantized weights adapted from existing **GPTAQ + SVDQuant (`r=32`)** methods are staged privately on Hugging Face / ModelScope (`OrientLuna/MiniMini-H3-Realita` and `OrientLuna/MiniMini-H3-Singularity-V3-4-bit` — ModelScope slug `MiniMini-H3-Singularity-V3` with display alias; `W4A8` `12.97 GiB` / `NVFP4` `11.94–11.95 GiB`). See their model cards for full ablations and MiniMax H3 Community License terms.
- Verified `MiniMini-H3-Singularity-V3-4-bit` **`NVFP4`** end to end (`832×480 · 124 frames · 20 steps`, `0` NaN, `strict_ok=true`):
  - `RTX 5060 Ti 16 GB (sm_120)` · Scene B: native exact `248.57 s` DiT (`12.29 s/it`, `290.68 s` total, `12.12 GiB` DiT peak / `14.67 GiB` overall peak, `audio_rms=0.05507` / `clip=0.0`); **`Sol-Attn (tau=1.0)` `117.33 s` DiT (`5.71 s/it`, `2.12×`, `13.11 GiB` DiT peak, `960/1000` fast calls)**.
  - `DGX Spark GB10 UMA (sm_121)` · Scene E (co-resident with `llama-server`): `191.33 s` DiT (`9.43 s/it`), `574.58 s` total (subprocess-isolated stages), `14.09 GiB` CUDA peak (min `MemAvailable 12.18 GiB` during 32B TE / `19.58 GiB` during DiT), `audio_rms=0.00669` / `peak=0.2865` / `clip=0.0`.
- Documented the external ComfyUI decoupling blueprint in [V09_COMFYUI_DECOUPLING_PLAN.md](V09_COMFYUI_DECOUPLING_PLAN.md).

---

## Verification & Known Limits
- **Unit tests**: `orbit-x2v` `332 passed` (locally) / full `ci/v0.9.0-precheck` matrix green (`py3.11–3.13` Linux/Windows + portable); `ComfyUI-OrbitX2V` `87 passed`; `check_platform_imports.py --mode full` passed (`modules=14 ast_violations=0`).
- **Companion weight status**: `MiniMini-H3-Singularity-V3-4-bit` (`W4A8` + `NVFP4`) is verified on `4090 D`, `RTX 5060 Ti`, and `DGX Spark` and staged with `demos/5060ti_nvfp4_ref2va.mp4` for manual public release. `MiniMini-H3-Realita` `NVFP4` remains pending Blackwell `5060 Ti` E2E smoke testing before public weight release.
- **Not included / deferred**: `FITQ` trellis checkpoints require external custom `comfyui-fitq` kernels (unsupported in stock `comfy_kitchen` / `orbit-x2v`). The experimental 42-block Wave 3 recovery LoRA remains on hold pending multi-prompt generalization testing.

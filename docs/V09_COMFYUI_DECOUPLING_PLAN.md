# OrbitX2V External ComfyUI Decoupling Blueprint (`v0.9.x` → `v1.0`)

> Status: Design blueprint (low priority — does NOT block `v0.9.0` sparse attention or H3 ecosystem support)  
> Scope: Live AST audit of `orbit_x2v/` on branch `dev/v0.9.0` (excluding standalone pip package `comfy_kitchen`).

---

## 1. Current Boundary Audit (Live AST Count: **85** Lazy Import Sites)

| File | Sites | Primary Category |
| :--- | :---: | :--- |
| `orbit_x2v/dense/runner.py` | 40 | `nodes`, `comfy_extras.*`, `folder_paths`, `comfy.sd`, `comfy.model_management`, `comfy.ldm.minimax.latent_upscaler` |
| `orbit_x2v/comfy_bridge/runners.py` | 15 | `nodes`, `comfy_extras.*`, `folder_paths`, `comfy.sample`, `comfy.model_management` |
| `orbit_x2v/dense/loader.py` | 12 | `comfy.model_detection`, `comfy.model_patcher`, `comfy.ops`, `comfy.quant_ops`, `comfy.storage`, `comfy.ldm.minimax.model` |
| `orbit_x2v/comfy_bridge/runtime.py` | 4 | `comfy.model_management` |
| `orbit_x2v/dense/step_cache.py` | 4 | `comfy.model_prefetch`, `comfy.ldm.minimax.model` |
| `orbit_x2v/dense/fast_attention.py` | 2 | `comfy.model_management`, `comfy.quant_ops` |
| `orbit_x2v/dense/pi_h3.py` | 2 | `folder_paths`, `comfy.utils` |
| `orbit_x2v/dense/residency.py` | 2 | `comfy.model_management`, `comfy.model_patcher` |
| `orbit_x2v/dense/streaming.py` | 1 | `comfy.ldm.minimax.model` |
| `orbit_x2v/plugins/model_registry.py` | 1 | `comfy.ldm.minimax.model` |
| `orbit_x2v/vae_scheduler.py` | 1 | `comfy.model_management` |
| `orbit_x2v/worker/entrypoint.py` | 1 | Lazy dispatch to `comfy_bridge.runners` |

**Core zero-`comfy` invariant already enforced**: `orbit_x2v.core`, `orbit_x2v.backends.torch_runtime`, `orbit_x2v.worker` (except lazy runner dispatch), `orbit_x2v.dense.loader_core`, and `orbit_x2v.dense.runner_core` have **0** static and **0** runtime ComfyUI imports (`tests/test_v08_import_boundary.py`).

---

## 2. Three-Tier Incremental Decoupling Roadmap

Keep `comfy-kitchen` as a standalone pip dependency (`torch` + `comfy-kitchen` kernels: `sol_attn`, `vsa2_attn`, `scaled_mm_nvfp4`, `int8`, `rms_rope_split_half_`). Decouple the remaining 85 sites strictly in ascending maintenance cost:

### Tier 1 — Path & Orchestration Wrappers (**Low Risk · ~2–4 days**)
- **Targets**: `folder_paths` (7 sites), `comfy.cli_args` (2), `comfy.utils` (4), `comfy_extras.nodes_custom_sampler` (4), `nodes` model/VAE loaders (6).
- **Design**:
  1. Introduce `orbit_x2v/core/paths.py` (`ModelPathResolver`) supporting `ORBIT_MODELS_DIR` directly and reading ComfyUI `extra_model_paths.yaml` only when present.
  2. Replace `BasicGuider` / `KSamplerSelect` / `RandomNoise` / `SamplerCustomAdvanced` in headless mode with a minimal pure-PyTorch Euler/LCM/Flow-Match loop in `orbit_x2v/core/sampler.py` (~180 LoC, deterministic seeded noise, cancellation callback built in).
- **Benefit**: Eliminates ~23–28 sites with zero model-architecture drift risk.

### Tier 2 — Weight Loading, Memory & Ops Shims (**Medium Risk · ~1–2 weeks**)
- **Targets**: `comfy.model_management` (12 sites), `comfy.model_patcher` (2), `comfy.memory_management` (1), `comfy.model_prefetch` (3), `comfy.storage` (1), `comfy.ops` (2), `comfy.quant_ops` (3), `comfy.nested_tensor` (1), `comfy.sd` (4).
- **Design**:
  1. Define a minimal `ExecutionContext` protocol in `orbit_x2v/backends/exec_ctx.py` exposing `get_free_vram()`, `soft_empty_cache()`, `cast_to(tensor, device, dtype)`, and `is_training=False`.
     - `ComfyUI-OrbitX2V` binds `ComfyExecutionContext` (preserving 100% native `ModelPatcher` ownership).
     - Headless worker binds `StandaloneExecutionContext` (direct `torch.cuda` / `psutil` calls, zero ComfyUI import).
  2. Extract safetensors header detection & `QuantizedTensor` dispatch wrappers directly against `comfy_kitchen` (already decoupled from `ComfyUI/`).
  3. Keep `comfy_bridge/runners.py` intact as the thin multi-family adapter for `LTX-2.5` / `HunyuanVideo 1.5` / `Wan2.2` while validating standalone MiniMax-H3 first.
- **Benefit**: Reduces non-architecture coupling to nearly zero for `MiniMax-H3`.

### Tier 3 — Model Forward Definitions (`comfy.ldm.*`) (**Highest Maintenance · Defer to `v1.0+`**)
- **Targets**: `comfy.ldm.minimax.model` (4 sites across `loader.py`, `step_cache.py`, `streaming.py`, `model_registry.py`) and `comfy.ldm.minimax.latent_upscaler` (1 site in `runner.py`).
- **Trade-off**:
  - Re-implementing H3 DiT + Video/Audio VAE + Qwen3-VL text encoder standalone (`~3–5k LoC`) would allow `pip install orbit-x2v && orbit-x2v tui` with **zero ComfyUI directory**.
  - **Cost**: Every upstream/community change (e.g., `H3-Tiny 42b`, `SenseNova-Realita` causal attention, `DWD-UltraFrame` head, `CodecOPSD` token pruning) must be ported manually.
- **Recommended Gate before starting Tier 3**: Complete Tier 1 + Tier 2 and validate a single standalone `MiniMax-H3` DiT forward parity script (`max_abs_diff < 1e-3`, `PSNR > 45 dB` vs ComfyUI reference) before deciding to own `VAE` and `TextEncoder` standalone.

---

## 3. Non-Goals
- No general DAG node execution engine (ComfyUI already owns that).
- No multi-family rewrite of `LingBot-30B` / `MAGI-2-114B` standalone forward passes (`P3` maintenance priority).
- No full C++/Rust rewrite of DiT/VAE graphs (reserve native extensions strictly for hot streaming/I/O or fused kernels where profiling justifies them).

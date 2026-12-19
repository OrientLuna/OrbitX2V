# OrbitX2V `v0.8.0` Architecture Decomposition Design

> Status: Active implementation baseline on local branch `dev/v0.8.0`  
> Advisor review: Codex `gpt-6.3-astra` (`30f97bcce9b84ad59120f1292d20f668`, `high`)

## 1. Guiding Principle & Scope

**Separate shared compute from memory ownership.**  
Both frontends share the Python/PyTorch inference logic while retaining distinct, explicit resource lifecycles:

| Frontend | Ownership | Memory & Unload Contract |
| :--- | :--- | :--- |
| **`ComfyUI-OrbitX2V` thin adapter** | `Ownership.COMFY_MANAGED` | Preserves native ComfyUI `ModelPatcher` cache, clone, and `model_management` contracts (`v0.6/v0.7` compatible) |
| **Standalone Headless CLI + Job Worker** | `Ownership.WORKER_OWNED` / `Ownership.STANDALONE_OWNED` | One-shot isolated subprocess per job by default; process exit guarantees full CUDA + glibc/Python arena reclamation |

### Explicit Non-Goals (`v0.8.0`)
- No general-purpose DAG workflow engine.
- No full C/Rust runtime rewrite (defer targeted native modules to `v0.9+` only if profiling justifies them).
- No global monkey-patching of `comfy.model_management.unload_all_models`.
- No destructive `to_empty(device="meta")` or `storage().resize_(0)` on `COMFY_MANAGED` models.
- No cross-process pickle / `ModelPatcher` / CUDA IPC tensor passing.

## 2. Empirical Evidence Driving `v0.8.0`

1. **Clean Bare-Metal Boundary Audit (`4090d`, zero ComfyUI installed)**:
   - Core footprint: `.venv = 6.3 GiB`, `orbit-x2v = 49 MiB` (`253 passed, 2 skipped` in `28.48s`).
   - All 26 core/adapter/dense modules import cleanly without ComfyUI; **0** top-level non-`comfy_kitchen` ComfyUI imports.
   - All **72** lazy import sites classified:

| Category | Count | Files |
| :--- | :---: | :--- |
| `comfy_nodes_ui` (`nodes`, `comfy_extras.*`, `comfy.cli_args`) | 18 | `dense/runner.py` (18) |
| `comfy_loader_ops` (`comfy.sd`, `comfy.ops`, `comfy.utils`, `comfy.quant_ops`, etc.) | 18 | `dense/runner.py` (9), `dense/loader.py` (7), `dense/fast_attention.py` (1), `dense/pi_h3.py` (1) |
| `comfy_memory_mgmt` (`model_management`, `memory_management`, `model_patcher`, `model_prefetch`, `storage`) | 15 | `dense/loader.py` (4), `dense/runner.py` (4), `dense/step_cache.py` (3), `dense/residency.py` (2), `dense/fast_attention.py` (1), `vae_scheduler.py` (1) |
| `comfy_kitchen_quant_kernel` (`comfy_kitchen.*`) | 10 | `kernels_nvfp4.py` (4), `backends/runtime.py` (2), `dense/loader.py` (2), `dense/streaming.py` (2) |
| `folder_paths` | 6 | `dense/runner.py` (5), `dense/pi_h3.py` (1) |
| `comfy_model_arch` (`comfy.ldm.*`) | 5 | `dense/loader.py` (1), `dense/runner.py` (1), `dense/step_cache.py` (1), `dense/streaming.py` (1), `plugins/model_registry.py` (1) |

   `dense/runner.py` (37) + `dense/loader.py` (14) hold **70.8%** of all boundary sites.

2. **`0 Swap` Cross-Family RSS Attribution (`RTX 4090 D · 31 GiB RAM · 0 B Swap`, D4)**:
   - Python `weakref`s reached `100%` GC and `VmLck=0` in every mode, yet:
     - `inproc_baseline`: R3 unloaded `VmRSS = 15,386.70 MiB` (`Private_Dirty = 15,204.46 MiB`, `MemAvailable = 13,792.36 MiB`).
     - `inproc_malloc_trim`: R3 unloaded `VmRSS = 12,090.39 MiB` (`MemAvailable = 17,401.63 MiB`, `-3.3 GiB`).
     - `subprocess_worker`: Host `VmRSS = 630.98 MiB`, `cuda_alloc = 0.0 MiB`, `MemAvailable = 28,949.45 MiB` (`+14.8 GiB` reclaimed).
   - **Important nuance**: Process exit guarantees inter-job recovery, NOT intra-job peak safety (`H3` worker `VmHWM ~ 22.0 GiB`). Intra-job `0-Swap` admission guards remain mandatory.

3. **DGX Spark `GB10 (sm_121 · 121 GiB UMA)` Unload Root Cause (`diag_uma_unload.json`)**:
   - Stock `mm.unload_all_models() -> .to("cpu")`: `clip_32b` **`121.81s` (watchdog stall)** under `expandable_segments:True` and `113.725s` under default allocator; `wan_lo` `21.31–23.56s`.
   - Skipping `.to("cpu")` drops return time to **`0.228s` / `0.245s`**, but leaves `14,992 / 9,646 MiB` `cuda_alloc` retained because ComfyUI/Python still hold storage references.
   - **Two-path decision**: Path A (isolated Worker exit) is the primary `< 2s` clean-reclaim path for headless/batch jobs; Path B (`COMFY_MANAGED`) keeps native semantics until upstream provides non-copy cache eviction.

## 3. Package Decomposition & Dependency Direction

```text
ComfyUI nodes ──→ orbit_x2v.comfy_bridge ──┐
                                           ▼
                                  orbit_x2v.core / dense
                                           ▲
                                           │
CLI ──→ orbit_x2v.worker.supervisor ──→ worker.entrypoint ──→ backends.torch_runtime
```

Hard invariants (enforced by static AST + runtime `sys.meta_path` import blocker in `tests/test_v08_import_boundary.py`):
- `orbit_x2v.core`, `orbit_x2v.backends.torch_runtime`, `orbit_x2v.worker`, `orbit_x2v.dense.loader_core`, and `orbit_x2v.dense.runner_core` MUST have **0** static and **0** runtime imports of `comfy`, `folder_paths`, `nodes`, `comfy_extras`, or `comfy_aimdo`.
- CLI parent process MUST NOT eagerly import `torch` or initialize CUDA before spawning a worker.
- Legacy `dense/loader.py` and `dense/runner.py` preserve existing signatures, defaults, and re-exports while delegating extracted pure helpers to `loader_core.py` and `runner_core.py`.

## 4. Isolated Worker Protocol (`JobSpec v1`)

- Job directory layout:
  `job.json`, `resolved.json`, `events.jsonl`, `stderr.log`, `metrics.json`, `cancel.request`, `artifacts/*.safetensors`, `result.json` (committed atomically via `tmp -> os.replace`).
- Default isolation: `isolation="job"` (one fresh `sys.executable -m orbit_x2v.worker.entrypoint` per job with `start_new_session=True`, GPU UUID binding, exclusive device lock).
- Cancellation state machine: `cancel.request` -> 5s grace -> `SIGTERM` process group -> 5s grace -> `SIGKILL` process group -> `wait()` -> external memory recovery check -> lock release.
- Strict tensor handoff: JSON metadata + `safetensors` only; forbids `ModelPatcher`, Python model objects, CUDA tensors, and pickle.

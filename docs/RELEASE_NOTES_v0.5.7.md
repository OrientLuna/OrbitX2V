# OrbitX2V v0.5.7

[简体中文](RELEASE_NOTES_v0.5.7_zh.md)

Release `0.5.7` hardens checkpoint auditing, tight host-RAM unload behavior, Wan2.2 VACE acceleration, and multi-LoRA runtime compatibility across Linux, Windows, and ComfyUI `v0.47.0` / `v0.49.0` / `master` (`d01a947`).

### Key Changes
- **Canonical Keys & Two-Stage Strict Load Audit (`dense/canonical_keys.py`, `checkpoint_inspection.py`, `checkpoint_audit.py`, `dense/loader.py`, `plugins/model_registry.py`)**:
  - Unified checkpoint header inspection, family identification, and canonical key normalization across Dense and Wan2.2 checkpoints.
  - Added header-level and post-load tensor consumption auditing (`audit_status`, `strict_ok`, `missing_keys`, `unexpected_keys`) attached to both `diffusion_model` and `ModelPatcher`.
- **Tight Host-RAM Weight Eviction & Teardown Fixes (`dense/streaming.py`, `adapters/wan22.py`)**:
  - Added `should_evict_weights_on_unload` and `evict_module_weights_to_meta` to release CPU weight storage cleanly under constrained host RAM while keeping clean re-hydration contracts.
  - Made `FixedSlotBlockStreamer.close()` idempotent and cleared strong model/spec references on teardown; deduplicated persistent tensors/storages.
  - Added dual-expert host-RAM eviction guard (`host_ram_budget_gb` with `high_noise_loader` / `low_noise_loader`) for `Wan22DualExpertAdapter`.
- **Wan2.2 VACE 3-Tier Adaptive `VaceHintStepCache` (`adapters/wan22.py`)**:
  - Switched VACE hint caching to `c_skip`-only with 3-tier preallocated storage selection (`gpu` / `cpu_pinned` / `bypass`), async CUDA event synchronization, and skipped dead warmup/cooldown stores (`2.27×` measured E2E speedup on RTX 4090 `48 GB` `21f` SVDQ with `PSNR 36.79 dB` / `SSIM 0.9987`).
- **Multi-LoRA `exact_concat`, Token Chunking & QR-SVD Compression (`dense/loader.py`, `dense/streaming.py`)**:
  - Added automatic `exact_concat` compilation for stacked `SVDQuantBypassLinear` LoRA branches, token-chunked forward paths, QR-SVD rank compression (`40` layers `6400 -> 640`, `fwd_rel_l2_diff=0.000506`), and adapter VRAM overhead accounting (`measure_multilora_overhead_bytes`).
- **Cross-Platform & ComfyUI Verification**:
  - Verified on Ubuntu 24.04 (Python 3.12), Windows 2025 (Python 3.13), ComfyUI `v0.47.0` / `v0.49.0` / `master` (`d01a947`) loader/lifecycle checks on RTX 5060 Ti `16 GB` (native `16G` and simulated `~12/10 GiB` VRAM-cap checks), and Dual RTX 4090 (`2×48 GB`).

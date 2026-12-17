# OrbitX2V v0.5.8

[简体中文](RELEASE_NOTES_v0.5.8_zh.md)

Release `0.5.8` resolves the `SVDQuantBypassLinear` meta-eviction GPU retention leak uncovered on physical 16 GB RTX 5060 Ti testing, closes sibling `_base_mod` / buffer synchronization gaps, makes `VaceHintStepCache("auto")` budget-aware, and stabilizes consecutive forwards under grouped streaming.

### Key Fixes
- **Meta-Eviction `_base_mod` Synchronization (`dense/streaming.py`)**: `evict_module_weights_to_meta()` now invokes `sub._sync_base_tensors()` before `_invalidate_bypass_caches()` and clears `_lora_sources`, `_delta_sources`, and `_weight_override_source`, ensuring old GPU/CPU storages on wrapped layers release immediately once evicted (verified to eliminate 16 GB OOMs during Wan2.2 dual-expert handoff on RTX 5060 Ti 16 GB).
- **Buffer-Only Sync Guard (`dense/loader.py`)**: `SVDQuantBypassLinear._sync_base_tensors_if_needed()` now checks registered `_buffers` object identity in addition to `weight`/`bias`, preventing stale base buffer reads on buffer-only modules such as fallback `BlackwellNVFP4Linear`.
- **Budget-Aware `VaceHintStepCache("auto")` & Safe Async Pinning (`adapters/wan22.py`)**: Caps physical free-VRAM probing with `vram_budget_gb - memory_allocated`, syncs pinned host tensors to `_base_mod` inside `_schedule_prefetch_other()`, and avoids marking an expert pinned when any pin attempt fails.
- **Grouped Streaming Residency (`dense/streaming.py`)**: Syncs ungrouped subtree moves to `_base_mod` and preserves ungrouped scaffolding on the compute device across back-to-back forwards while keeping full host reference restoration in `close()`.

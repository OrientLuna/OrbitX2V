# Changelog

All notable changes to **OrbitX2V (`orbit-x2v`)** are documented in this file.

## [0.9.2] - 2026-12-29

[Release notes](docs/RELEASE_NOTES_v0.9.2.md) · [中文说明](docs/RELEASE_NOTES_v0.9.2_zh.md)

### Added & Improved
- **3-Tier Calibration Caching (`VRAM -> Host RAM -> SSD`) & Hybrid Hessian Pool (`orbit_x2v/comfy_bridge/nvme_calibration.py`, `quantize_calibrate.py`)**: Upgraded `NVMeBlockStreamer` with Tier-1 GPU VRAM prefix pinning (`pinned_vram_bytes`) and Tier-2 Host-RAM block caching (`pinned_ram_bytes`), falling back to Tier-3 SSD streaming only for overflow blocks. Added `plan_tier3_calibration_budget(...)`, `is_sequential_replay_eligible(...)`, and per-block hybrid GPU/CPU assignment with CUDA OOM fallback in `GenericBlockHessianCollector`.
- **Single-Pass Sequential Block Replay (`--calibration-strategy {auto,multipass,sequential}`)**: Added `weights_only=True`-safe state capture/replay (`CompressedTimestep`, `.clone()` protection against in-place mutations, `transformer_options` sanitization with auto fallback to multi-pass, and partial cache resume). On `RTX 3080 20 GiB + 31 GiB RAM` (`LTX-2.5 22B BF16`, 6-scene 12-block slice `0..11` vs `7`-pass baseline `7,309.1 s` / `5,810.2 GiB`): extrapolated **`1,248.1 s` (`5.86×` faster)**, **`~618 GiB` NVMe read (`9.4×` less)**, `VmHWM=4.786 GiB`, **`min_cos=1.00000000` / `max_rel_l2=1.9e-06`**.
- **RAM-First `BoundedStateStore` & Transparent `io_estimate` Preflight (`nvme_calibration.py`, `quantize_h3.py`, `streaming.py`, `cli.py`)**: Keeps intermediate states in host RAM (`disk_write_gib=0.0`) when RAM suffices and spills atomically only when tight. `orbit-x2v quantize plan` now reports `hessian_cache_write`, `output_write`, and `projected_write` (`LTX-2.5 22B`: `91.50 GiB` predicted vs `92 GiB` actual) and clarifies that streaming reads do not consume SSD TBW.
- **`MiniMax-H3` NVMe Tier-3 Alignment & Real Consumer-GPU Validations**: Fixed resident tensor dtype alignment (`video_patch_proj`/`audio_patch_proj` `float32`) and pruned AdaLN `t_emb` replay dtype. Validated full `SingularityV3-x-10ErosMax-Ref2VA` (`37.54 GiB BF16`) -> 4 variants on `RTX 5060 Ti 16 GiB` (`kagura_yorozuya`: `convrot_ldlq_hybrid_w6` **`24.32 dB`**, `w4a8` **`21.28 dB`** vs `rtn` `14.86 dB` & uncalibrated-mid `hybrid_nvfp4_w6` `14.57 dB`) and full 6-scene `LTX-2.5 22B` on `RTX 3080` (`holdout_02_platform` **`+3.75 / +4.68 dB`** vs RTN) + `5060 Ti 16 GiB` stock ComfyUI (`w4a8` **`1.11 s/it`**, `hybrid_w6` **`1.17 s/it`**, zero OOM).
- **End-to-End `prep-calib` Pipeline & `--emit-card` Model-Card Helper (`orbit_x2v/comfy_bridge/quantize_prep_calib.py`, `orbit_x2v/quantize/model_card.py`, `cli.py`)**: Added `orbit-x2v quantize prep-calib` with auto family detection, pure-CPU `--dry-run`, MiniMax-H3 `t2va` support, and ComfyUI auto-bootstrap inside `quantize run`. Added `--emit-card` (pure stdlib, zero `torch` dependency) to `quantize run` and `quantize verify` to emit copy-ready Markdown model-card snippets with `orbit-x2v` tag, optional Shields.io badge, and measured verification metrics.

## [0.9.1] - 2026-12-22

[Release notes](docs/RELEASE_NOTES_v0.9.1.md) · [中文说明](docs/RELEASE_NOTES_v0.9.1_zh.md)

### Added & Improved
- **ComfyUI-Free Streaming Quantization Engine (`orbit_x2v/quantize/`, `orbit-x2v quantize {solvers,plan,run,verify}`)**: Added pure-PyTorch `ConvRotLDLQSolver` (`w3a8`/`w4a8`/`w5a8`/`w6a8`, Apache-2.0 `NOTICE` for `ComfyUI-FITQ`/`Morrowmake/fitq`, excluding `CC-BY-4.0` `FORMAT.md`/vectors & GPL `QuIP#`), `RTNGroupedSolver`, native stock-ComfyUI `NVFP4RTNSolver` / `NVFP4LDLQSolver` (`standard` and MIT `mit-han-lab/fouroversix`-inspired `four_over_six` micro-block scaling, zero `SVDQ32` bypass), `IncrementalSafetensorsWriter`, atomic per-block `QuantizeCheckpointJournal` resume, `hybrid_w6` / `hybrid_nvfp4_w6` mixed-format dispatch, shared-input Cholesky `u_cache` reuse, and exact H-weighted W4 vs W6 sensitivity profiler + greedy budget allocator (`allocator.py`).
- **4-Family Profiles & Consumer-GPU Verification (`orbit_x2v/quantize/profiles.py`, `orbit_x2v/comfy_bridge/quantize_h3.py`)**: Verified zero-`torch` planning and streaming quantization across `MiniMax-H3`, `LTX-2.5 22B` (`int8_tensorwise` ConvRot, 48 blocks / 1344 layers, interrupted after block 10 -> resumed `resumed_blocks=11`, `12.481 GiB`, `verify=PASS`), `Wan2.2 14B` FP8-Scaled (`7.596 GiB`, `verify=PASS`), and `HunyuanVideo 1.5` FP8-Scaled (`double_blocks.` preserved, 432 layers, `5.551 GiB`, `verify=PASS`, 132 unquantized `byt5_in`/`*_mod` keys passed through verbatim). Physical `10 GB CMP 90HX` vs `RTX 3080 20 GB` solver parity matched within `<= 0.0001 dB` SQNR (`< 1 GiB` peak VRAM). `RTX 5060 Ti 16 GB` 3-block `Realita` resume smoke passed (`resumed_blocks=2`, `swap_delta_mib=0.0`, `min_mem_avail=14.58 GiB`).
- **Scientific Holdout & Codex Review Hardening (`e531538`)**: Fixed `int8_tensorwise` ConvRot source dequantization (`fp32` direct path), H3 `SamplerCustomAdvanced` capture & disk-backed Hessian cache manifest validation (`weights_only=True`), content-hashed resume fingerprinting (`source_content_id` + per-format `effective_solvers`), stateful `on_resumed_block` replay, header/truncation/unknown-format verification, strict non-fallback decode errors, IEEE E2M1 ties-to-even rounding, and unique temp writer paths.
- **Generic Multi-Family Hessian Calibration Bridge & `workstation-3080` Onboarding (`orbit_x2v/comfy_bridge/quantize_calibrate.py`)**: Added hook-based `GenericBlockHessianCollector` (`get_submodule` + `shared_input_group` deduplication + auto `--blocks-per-pass` bounded by live VRAM/RAM), compact `"shared_groups_v1"` block Hessian cache (backward-compatible with legacy per-layer caches in both `quantize_calibrate.py` and `quantize_h3.py`), `weights_only=True` plain-tensor A/V latent reconstruction (`LTXVConcatAVLatent`), bounded/validated custom `sigmas` with `cfg=1.0` `BasicGuider` fast path, `"calib_semantics": "comfy_calib_v2"` manifest versioning, and bounded-VRAM tiled GPU-Gram → CPU-accumulate in `HessianAccumulator` (`tile_k=4096`, TF32 disabled, per-tile OOM fallback, `allow_gpu_gram` budget guard). Verified real-dimension `Wan2.2` block (`dim=5120`, `ffn=13824`) smoke (`52.72 s`, `20.958 dB`) and full end-to-end **`39.13 GiB LTX-2.5 22B BF16`** ComfyUI calibration on `workstation-3080` (`RTX 3080 20 GiB + 123 GiB DDR3`): tiled GPU-Gram cut per-step time from `32–100+ s/it` (12 blk, DDR3 CPU thrashing) to flat **`24.16–24.90 s/it`** (16 blk, `3` passes, `collect_s=2,577.5 s`, `92 GiB` cache, `swap_delta=0.0 MiB`); paired `convrot_ldlq w4a8` (`14.354 GiB`, `4,572.7 s` solve+IO, `19.704 dB` weight SQNR), `rtn w4a8` (`14.354 GiB`, `827.9 s`, `22.728 dB`), and 100% cache-hit `convrot_ldlq hybrid_w6` (`15.432 GiB`, `48 hit / 0 miss / 0 pass`, `4,514.6 s`, `22.406 dB`) all passed `verify --compare-source` (`errors=0`, `swap_delta=0.0 MiB`). On 2 unseen holdout A/V scenes (`768×448×65f`, `8` distilled steps, `4.0×` faster warm denoise `28.81 → 7.16–7.18 s`, `18.43 → 14.83–15.97 GiB` VRAM alloc, `0` NaN/Inf): `holdout_01_robot` audio jumped from `rtn` `aEnv 0.8235 / rms 0.519` to `convrot_ldlq` **`0.8741 / 0.749`** and `hybrid_w6` **`0.9407 / 0.792`** (`PSNR 19.19–19.24 dB`); on `holdout_02_platform` (`convrot_ldlq` `aEnv 0.9312 / rms 0.960` vs `rtn` `0.9229 / 0.953`), `convrot_ldlq` showed an honest `-1.63 dB` pixel PSNR delta (`17.23` vs `18.86 dB`) caused by minor train-perspective/mist layout shift from only 2 indoor calibration scenes (visual inspection confirmed all renders sharp and artifact-free). Also logged next-iteration bottlenecks: SATA SSD secondary `.body.tmp` copy (`write_s=525–557 s`), `k=16384` FP64 Cholesky/CPU packing (`solve_s=3,413–3,496 s`), and `~64+ GiB` RAM requirement for full-model ComfyUI calibration of 40 GiB BF16 checkpoints.
- **Performance & Tier-3 Low-RAM Calibration Suite (`writer.py`, `math_convrot.py`, `solvers.py`, `nvme_calibration.py`)**:
  - *Zero-copy pre-reserved padded header (`IncrementalSafetensorsWriter`)*: Pre-reserves a 64-byte aligned ASCII-space-padded JSON header (capped at `99,999,992 B` matching ComfyUI) and writes tensor memoryviews sequentially without `.body.tmp` secondary copy (rare overflow falls back cleanly); disk preflight tightened from `2×/3×` to **`1×/2×` + header + 1 GiB**. On full `39.13 GiB LTX-2.5 22B BF16` (`rtn w4a8` → `14.36 GiB`), `write_s` dropped **`33.43 → 4.293 s` (`7.8×`)** with `copied_body=false`, `peak_rss=1.381 GiB`, `peak_vram=0.91 GiB`, `safe_open()` OK, and exact **`22.732 dB`** SQNR parity. Added thread-safe `os.preadv()` `read_range_into()` / `read_tensor_into()` on `SafetensorsStreamReader`.
  - *GPU ConvRot + fused Triton group-16 LDLQ + bounded-tile FP32 Cholesky*: Moved rotation, device-native W3/W4/W5/W6 packing, chunked FP64 SQNR, and cached Hadamard/codebook tensors onto `run_dev`; replaced the per-column Python loop with a fused Triton kernel (`stride_u_c` column-major safe, strict `<` tie-breaking, duplicate-level exact) + group-level trailing `addmm_`; added bounded-tile `_prepare_hessian_fp32` (`cholesky_ex` + `info` check) and FP32 GPU shared `u_cache` with last-consumer eviction. On local `RTX 3080 20 GiB`: `4096×4096` **`2.88 → 0.215 s` (`13.3×`, `Δ=0.00001 dB`)**, `4096×16384` **`12.26 → 1.640 s` (`7.5×`, `cuda/float32`, `Δ=0.00001 dB`, `peak_vram=3.008 GiB`)**.
  - *Explicit NVMe Tier-3 block-streaming ComfyUI calibration (`--calibration-loading nvme --calibration-prefetch {0,1}`, `"calib_semantics": "nvme_tier3_v1"`)*: Constructs a real ComfyUI model on `device="meta"`, materializes only non-block tensors after RAM/VRAM preflight, streams block tensors via bounded host staging (`prefetch=0` sync or `prefetch=1` double-buffered worker thread + CUDA H2D/compute events), and protects `ModelPatcher` lifecycle including `detach()` and `current_loaded_models` cleanup. Fresh-process **`39.13 GiB LTX-2.5 22B BF16`** smoke on physical **`31 GiB RAM`**: **`VmHWM=9.369 GiB`**, **`VmSwap=0 kB`**, **`peak_vram=5.475 GiB`**, **`checkpoint_mmaps=0`**, `54.82 s` (`35.301 GiB` read across `48` blocks), `block_0/1` `28/28` finite & non-zero.
- **Zero-`mmap` Streaming Reader, Safety Preflight & Telemetry (`SafetensorsStreamReader`, `docs/QUANTIZATION_ENGINE.md`)**: Replaced full-file `safetensors.safe_open()` `mmap()` across `orbit_x2v/quantize/` and `quantize_h3.py` with bounded `seek()`/`readinto()` `SafetensorsStreamReader` (`POSIX_FADV_DONTNEED` for tensors `>= 4 MiB`, strict byte-offset validation), eliminating Linux `CommitLimit` `ENOMEM` crashes on 39+ GiB BF16 checkpoints on physical 31 GiB RAM hosts and cutting `Wan2.2 14B` `peak_rss` on `RTX 5060 Ti` **`93.6%`** (`17.237 → 1.104 GiB`, `swap_delta=0.0 MiB`, `45.77 s` vs `37.34 s`). Added `fp64` error selection in `_pick_nvfp4_block_scale`, live `cuda.mem_get_info()` + host `MemAvailable` guard on simultaneous `HessianAccumulator`s, zero-`torch` disk preflight (`quantize plan --output-dir [--with-work-dir]`), `source_dtype` (`auto`/`fp32`/`bf16`) control with journal fingerprint isolation, `"_orbit_quant_engine"` provenance (`w4a8_pack_layout="comfy_bitplane_v2"`), phase `timings` / `memory` telemetry (`--report-json`), and `quantize verify --compare-source` FP64 SQNR/cosine checks. Verified end-to-end on physical `31 GiB RAM`: full **`39.13 GiB LTX-2.5 22B BF16`** (`48` blocks, `1,344` layers, `0` skipped) quantized on `CMP 90HX 10 GB` (`nvfp4_rtn 4/6+ULP`, interrupted after block 8 + CLI `--resume` `resumed=9`, `207.78 s`, `peak_rss=1.378 GiB`, `peak_vram=1.282 GiB`, `swap_delta=0.1 MiB`, `mean_sqnr=21.731 dB`) and `RTX 3080 20 GB` (`ConvRot W4A8`, `127.72 s`, `peak_rss=1.101 GiB`, `peak_vram=2.660 GiB`, `swap_delta=0.0 MiB`, `mean_sqnr=22.732 dB`). Verified `Wan2.2 Fun-VACE 14B FP8-Scaled` (`40/40` blocks, `400/400` layers) on `RTX 5060 Ti 16 GB` (`nvfp4_rtn` `128.54 s` / `21.793 dB`, native `ck.scaled_mm_nvfp4=1` `SQNR=55.601 dB` vs ref dequant; `ConvRot W4A8` `22.711 dB`).
- **Empirical `Singularity-V3 Ref2VA` Findings (`4090 D sm_89` & `RTX 5060 Ti sm_120`, 3 Approved Scenes)**:
  - *Single-layer parity & NVFP4 hardening (`2b90a27` + Codex review fixes)*: Added monotonic global block IDs for HunyuanVideo (`double_blocks` -> `0..D-1`, `single_blocks` -> `D..D+S-1`, preserving exact `name`), exact `comfy_kitchen` bit-plane layout with strict alignment/width checks in pure-PyTorch `pack_w4a8_codes_pure`/`unpack_w4a8_codes` (`bits` 3–6; note: any pre-`2b90a27` W3/W5/W6 exported via the old pure-PyTorch fallback bitstream must be re-exported; W4 is unaffected), `four_over_six_ulp` (`±1 ULP` finite E4M3 search), row-chunked `NVFP4RTNSolver` (`row_chunk=1024`, non-finite chunk guard), `group_act_order` 16-col micro-block permutation on `NVFP4LDLQSolver`, `zero_dead_channels=True`, metadata- and permutation-validated `u_cache`, and simultaneous `HessianAccumulator` VRAM spill guard. On physical `10 GB CMP 90HX` (`Wan2.2 [13824×5120]` outlier-heavy probe), `rtn_46_ulp` gained **`+1.360 dB`** (`20.433 → 21.793 dB`, `H_err -26.9%`) and the `ULP + GAO` combination (`ldlq_46_ulp_gao`) cut `H_err` **`-97.3%`** vs `ldlq_46` (`20,073 → 548`, `21.456 dB`).
  - *Step-0 MSE gap diagnosis (`seed=4207`, `4090 D`)*: On measured repeat runs, teacher repeat MSE was `0.0`, `332/332` passthrough tensors were bit-identical, and dead-channel count was `0/200`. Bidirectional block-range swaps isolated `blocks[20..39]` as explaining most of the `seed=4207` Step-0 video MSE gap (`v91+r2[20..39]` dropped `0.47902 → 0.05436`, recovering `97.8%`; `r2+v91[20..39]` spiked `0.04461 → 0.30144`). Whole-model `bf16` source rounding (`v91_bf16_d001`) reduced `s0_4207` to `0.05216` (`16.9%` above `r2` `0.04461`) and achieved lowest mean teacher-state `aud_rel=0.0814`, `s6=0.00605`, and `s19=0.00149` (tied with `fp32`), supporting rounding sensitivity (`20..39`-only rounding was not isolated separately; dual-ref H-err indicates proximity to each reference).
  - *Multi-scene unseen holdouts (`4090 D sm_89`, 2 unseen scenes at `seed=4207`)*: Human inspection of the 7 outputs found no framing bifurcations. On `scene_d_bridge_s4207` (train phase shift), `r2` `21.769 dB / aEnv 0.9819 / aMAE 0.01162`, `v91_fp32_d001` `21.069 dB / aEnv 0.9857 / aMAE 0.00557`, `v91_bf16_d001` `20.701 dB / aEnv 0.9580 / aMAE 0.00956`, `nvfp4_46_rtn_ulp` `20.532 dB / aEnv 0.9867 / aMAE 0.01549`. On `kagura_yorozuya_s4207` (pose/gesture shift), `v91_fp32_d001` `20.522 dB / MAE 0.04650 / v_corr 0.8585` vs `r2` `20.305 dB / 0.05564 / 0.8580` (`aEnv 0.8716` vs `0.9414`), while `v91_bf16_d001` reached `aEnv 0.9672` (`17.180 dB`, raised-arms pose shift). Paired `v91_fp32_d001` vs `r2`: `1W / 0T / 1L`, mean PSNR `20.795` vs `21.037 dB` (`-0.24 dB`).
  - *Native Blackwell `sm_120` NVFP4 (`RTX 5060 Ti 16 GB`)*: Hybrid `nvfp4_46_rtn_ulp` (`12.745 GiB`: `152` uncalibrated `four_over_six_ulp` RTN NVFP4 layers + `48` calibrated W6 layers) dispatched **`4,560` counted `ck.scaled_mm_nvfp4` calls per run (`0` `dequantize_nvfp4`)** across all 3 scenes and ran **`2.3%–4.0%` faster than paired `r2` W4A8** (`239.85 vs 248.00 s` on `v4`, `235.39 vs 245.07 s` on `bridge`, `237.74 vs 243.31 s` on `kagura`; peak `12.885–12.896 GiB`), with no visible blur or corruption in inspected `4×|diff|` sheets (cross-arch `sm_120` vs `sm_89` teacher: `v4_s4207` `11.380 dB` vs old `sing_published_gptaq_nvfp4` `10.591 dB`; `bridge_s4207` `19.710 dB` vs `r2` `22.203 dB`; `kagura_s4207` `13.116 dB` vs `r2` `19.464 dB`, tighter room framing).
  - *Honest negative results*: On deterministic 4-step teacher-state (`4090 D`), unrotated `nvfp4_46_rtn_ulp` showed `2.6–5×` higher video MSE on `s0_4208`/`s6`/`s19` and **`31.9×`** on `s0_4207` (`1.42159` vs `0.04461`), plus `2×` higher `aud_rel` (`0.1740` vs `0.0875`), than calibrated `ConvRot W4A8` (`r2`). Equal-byte sensitivity W6 allocation (`v91_sens_eqbyte`, `70` layers) vs `v91_fp32_d001` (`edge2+tail10`, `48` layers, same `fp32` source) was slightly better on `s0_4207` (`0.46831` vs `0.47902`), slightly worse on `s0_4208` (`0.01838` vs `0.01716`), and worse on mean audio (`0.0992` vs `0.0842`); vs `r2` (`bf16`-equivalent `edge2+tail10`), both `s0_4207` and audio regressed. On non-Blackwell `4090 D` (`sm_89`), NVFP4 remained `~47%` slower due to dequantization fallback (`144.4 s` vs `98.1 s`).

## [0.9.0] - 2026-12-20

### Added & Improved
- **Sparse Attention Backends (`orbit_x2v/dense/fast_attention.py`, `orbit_x2v/kernels_vsa.py`)**: Integrated `Sol-Attn`, `SLA` (`kof=None`), and `VSA2` (`comfy_kitchen.sol_attn` / `vsa2_attn`) with `dense_blocks=(0, 1)` protection, `Path-1` VSA2 gate/sequence checks, refcounted `_orbit_bidx_tracker`, and unified `[orbit:perf]` telemetry. Verified `DiT only` (`832×480×124f`, 20 steps): `RTX 5060 Ti` `249.89 s → 117.05 s`, `RTX 4090 D` `89.35 s → 42.82 s`, `RTX 3080 20 GB` (harness) `571.79 s → 106.35 s` (sparse attention can change composition and motion trajectories).
- **Atomic Mixed-Adapter LoRA Helper & Unpinned Streaming Safety (`orbit_x2v/dense/loader.py`, `orbit_x2v/dense/streaming.py`)**: Added key-overlap rejection, `meta` tensor pre-checks, atomic Phase 4 rollback, and unpinned host-stream `wait_event` guards; verified against `CodecOPSD` (`296/296`), `lightx2v/Minimax-h3-Turbo` (`208/208`), `DWD_Ultraframe`, and `Character-Swap v1.5` (`208/208`).
- **42-Block Pruned MiniMax-H3 & Decoupling Blueprint (`tests/test_v09_h3_42b.py`, `docs/V09_COMFYUI_DECOUPLING_PLAN.md`)**: Verified 42-block real-BI pruned checkpoints across `RTX 4090 D`, `RTX 5060 Ti` (`resident_mode=true`, `99.24 s` DiT), and physical `10 GB CMP 90HX` (`8.97 GiB` DiT peak).

[Release notes](docs/RELEASE_NOTES_v0.9.0.md) · [中文说明](docs/RELEASE_NOTES_v0.9.0_zh.md)

## [0.8.0] - 2026-12-20

### Added & Improved
- **Decoupled Headless CLI & Playbooks (`orbit_x2v/core/discovery.py`, `playbooks/*.json`)**: Added a zero-`torch` / zero-ComfyUI `JobSpec v1` contract layer and auto-discovery module powering `orbit-x2v validate` (multi-file batch validation), `orbit-x2v job quick` (`--model` + `--prompt`), `orbit-x2v job run`, and 4 reusable Playbook templates (`h3_t2v`, `h3_i2v_fastvae`, `ltx25_av`, `hunyuan15_t2v`).
- **Persistent Pixel TUI (`orbit_x2v/tui/`)**: Added `orbit-x2v tui` with live diffusion preview (Kitty Graphics Protocol with half-block fallback), EN / ZH / JA runtime switching (`L`), checkpoint auto-discovery, and `[R]` Retry / `[N]` Seed+1 / `Tab` fullscreen HUD.
- **Multi-Family Headless Dispatch, Unified `[orbit:perf]` & Clean Cancellation (`orbit_x2v/worker/`)**: Connected `MiniMax-H3`, `LTX-2.5 22B`, `HunyuanVideo 1.5`, and `Wan2.2 A14B` dual-expert headless runners with unified `[orbit:perf]` telemetry (`events.jsonl` `"perf"` events and `outputs.perf_lines`), process-group isolation, cross-platform locking/cleanup hardening (`fcntl`/`msvcrt`, Windows `os.fsync` fix), and clean `SIGINT`/`SIGTERM` cancellation (`0.32 s`, exit `130`, `0 MiB` VRAM residue on RTX 4090 D 24 GB).
- **Hardware Matrix, Docs & Repository Slim-Down**: Added verified `RTX 4090 D 24 GB (sm_89)` multi-family headless and ComfyUI results; retired legacy `assets/demos/` MP4 archives and `docs/DEMO_ARCHIVE*.md` (~25 MB trimmed) in favor of Hugging Face hosted videos with audio.

[Release notes](docs/RELEASE_NOTES_v0.8.0.md) · [中文说明](docs/RELEASE_NOTES_v0.8.0_zh.md)

## [0.7.0] - 2026-12-18

### Added & Improved
- **Cross-Family SM120 `SageFP8` & Opt-In Block-Sparse Attention (`orbit_x2v/dense/fast_attention.py`)**: Added native Blackwell (`sm_120`) FP8 attention override across `ModelPatcher` (`optimized_attention_override`) and `dm.blocks[i].attn` paths with automatic `vsa_gate_active`, `cross_attn`, `short_seq`, and dtype/head-dim fallback telemetry (`[orbit:perf] stage=attention`). Kept `block_sparse` strictly opt-in (`19.73 dB` fine edge degradation when forced at 50% sparsity).
- **Prefetch-Coupled, Dual-Stream AV `StepCache` (`orbit_x2v/dense/step_cache.py`, `orbit_x2v/dense/streaming.py`)**: Coupled StepCache skip probes directly with `BlockStreamer._run_block()` to suppress H2D block streaming on cache hits (`2.40×` speedup / `42.65 GiB` H2D saved under streamed `keep=16/50`), added independent audio-stream drift protection (`audio_drift_guard`), and enforced automatic short-step distilled model gating (`distilled_short_step_guard`) on ComfyUI loader paths.
- **Full RTX 5060 Ti `v0.7.0` End-to-End Verification & Last Train Scene D/E Showcases**: Combined `SageFP8 + AV-Guarded StepCache + OrbitX2VFastVAEDecode` cuts `MiniMini-H3-FL2VA NVFP4` (`832×480×124f`) E2E latency by **41.8%** (`276.89 s → 161.28 s`, **`1.72×`**, `PSNR 28.42 dB`) and `Ref2VA` spoken A+V (`Scene E`) by **`1.67×`** (`276.93 s → 166.07 s`, `6 audio_vetoes`); verified both `vsa_gate_active` and `distilled_short_step_guard` (`0` skipped steps) on `FastH3-Omni`, and documented honest cross-family `LTX-2.5 22B` findings (`Stage 2b -19.6%`, `1.13×` DiT overall, conservative ComfyUI default).

[Release notes](docs/RELEASE_NOTES_v0.7.0.md) · [中文说明](docs/RELEASE_NOTES_v0.7.0_zh.md)

## [0.6.1] - 2026-12-18

### Added & Improved
- **Budget-Aware Adaptive VAE Decode Scheduler (`orbit_x2v/vae_scheduler.py`, `orbit_x2v/perf_telemetry.py`)**: Added `OrbitX2VFastVAEDecode` capability discovery (`LTX-2.5` vs `MiniMax-H3`), VRAM budget planning preferring whole-clip or full-spatial temporal chunking over unnecessary spatial tiles, frame-safe `max_retries` CUDA OOM backoff, and explicit detection when `decode_tiled` ignores tiling hints.
- **Unified Single-Line `[orbit:perf]` Telemetry (`orbit_x2v/perf_telemetry.py`)**: Added `format_perf_line()` and `emit_perf_line()` declaring explicit `fast_path=ON/OFF`, `backend`, `fallback` reason, `peak_vram_gib`, and `elapsed_s` so no optimization path degrades silently.
- **Swiss Aperture Brand Assets & README Showcase (`assets/brand/`, `assets/grids/v061_*.jpg`)**: Added light/dark SVG `<picture>` brand assets and refreshed EN/ZH README showcases with verified RTX 5060 Ti `OrbitX2VFastVAEDecode` (`-28.9%` on LTX-2.5 `1536×896×97f`; H3 90f `Comfy-Org int8_convrot` VAE `3.85 s / 2.47 GiB` vs FP16 VAE `13.85 s / 5.40 GiB`) and 4-bit Multi-LoRA NVFP4 (`246.37 s → 255.46 s`, `+3.7%`, no full-base dequantization on attach) comparisons.

[Release notes](docs/RELEASE_NOTES_v0.6.1.md) · [中文说明](docs/RELEASE_NOTES_v0.6.1_zh.md)

## [0.6.0] - 2026-12-17

### Added & Changed
- **Explicit Residency Ownership & VRAM/Host-RAM Budget Split (`dense/residency.py`, `dense/stage_admission.py`, `dense/__init__.py`)**: Introduced explicit `ownership_mode` routing (`"auto"`, `"native"`, `"streamed"`), `resolve_residency_ownership()`, and dedicated host-RAM budget helpers (`plan_host_ram_budget()`, `measure_host_memory()`, `estimate_streamed_host_peak_bytes()`, `estimate_full_model_bytes()`), reporting honest `residency_owner`, `estimated_vram_peak_mib`, `estimated_host_peak_mib`, and `orbit_streamer_host_peak_mib` metrics in `schema_version = 3`.
- **Single-Load Header Routing & Native Patcher Probes (`dense/residency.py`)**: Added header-based residency planning (`inspect_checkpoint_residency_header()`) so loaders resolve `native` vs `streamed` ownership before full weight materialization in a single weight load (`load_calls == 1`), plus `probe_native_patcher_layout()` covering `bfloat16`, `TensorCoreFP8Layout`, `AsymW4A8Int8Layout`, and exception-safe CUDA frame cleanup (`post_unload_alloc_delta_bytes == 0`).
- **Verification**: Physical multi-GPU matrix verified across RTX 5060 Ti 16 GB (native 16 GB + simulated `12 GB*` / `10 GB*` VRAM pressure via `VramOccupierGuard`: `33/33` L1 lifecycle smoke cases passed; Blackwell native TensorCore NVFP4 E2E passed on FL2VA/Ref2VA `scaled_mm=6000` and FastH3-OmniRef `scaled_mm=1600` with `dequantize=0`; TriPrism -> ReGen2K 2-stage, FL2VA SVDQ + StepCache @ simulated `12 GB*` (`8.077 GiB`), Ref2VA SVDQ (`9.173 GiB`), FastH3-Omni 8-step (`11.289 GiB`), LTX-2.5 22B W4A8/Mixed (`11.036–11.114 GiB`), and `33f` Wan2.2 Fun-VACE 14B W4A8 (`11.671 GiB`, `PSNR 37.786 dB` / `SSIM 0.99845` vs FP8 teacher) all passed E2E; multi-family `ownership_mode` probes resolved in 1 weight load with `0.0 MiB` post-detach residual), RTX 3080 20 GiB, and CMP 90HX 10 GiB, plus Ubuntu/Windows (`py3.11–3.13`) and Windows Portable (`py3.13`) cloud CI prechecks.

[Release notes](docs/RELEASE_NOTES_v0.6.0.md) · [中文说明](docs/RELEASE_NOTES_v0.6.0_zh.md)

## [0.5.8] - 2026-12-17

### Fixed & Hardened
- **`SVDQuantBypassLinear` Meta-Eviction Leak & Buffer Desync (`dense/streaming.py`, `dense/loader.py`)**: Updated `evict_module_weights_to_meta()` to clear `_lora_sources`/`_delta_sources`/`_weight_override_source` and invoke `sub._sync_base_tensors()` before cache invalidation—fixing a 6–8 GiB GPU `QuantizedTensor` retention leak across tight-RAM unload/handoff. Extended `_sync_base_tensors_if_needed()` to compare registered buffer object identity (covering buffer-only `BlackwellNVFP4Linear` fallback updates).
- **Budget-Aware `VaceHintStepCache("auto")` & Safe Async Host Pinning (`adapters/wan22.py`)**: Capped `VaceHintStepCache("auto")` free-VRAM detection using `config.vram_budget_gb` and current allocated CUDA bytes; updated `_schedule_prefetch_other()` to sync `_base_mod` tensors when CPU weights are pinned and avoid marking failed pin attempts as pinned.
- **Grouped Streaming Residency Consistency (`dense/streaming.py`)**: Synced `_base_mod` tensors during `_move_ungrouped_subtree_to_device()`, and updated end-of-forward `restore_host_refs(include_unpartitioned=False)` so ungrouped scaffolding remains on target device across consecutive forwards while `close()` still restores all host references.

[Release notes](docs/RELEASE_NOTES_v0.5.8.md) · [中文说明](docs/RELEASE_NOTES_v0.5.8_zh.md)

## [0.5.7] - 2026-12-16

### Added & Improved
- Unified canonical key resolution, checkpoint inspection, and two-stage strict load auditing (`audit_status`, `strict_ok`, `missing_keys`, `unexpected_keys`).
- Added tight host-RAM unload eviction helpers (`should_evict_weights_on_unload`, `evict_module_weights_to_meta`), persistent tensor/storage deduplication, idempotent `FixedSlotBlockStreamer.close()`, and Wan2.2 dual-expert host-eviction guard.
- Upgraded `VaceHintStepCache` to `c_skip`-only 3-tier preallocated storage (`gpu` / `cpu_pinned` / `bypass`) with async CUDA events and skipped warmup/cooldown stores (`2.27×` measured E2E speedup on `21f` Wan2.2 Fun-VACE SVDQ).
- Added multi-LoRA `exact_concat` compilation, token-chunking, QR-SVD rank compression, and adapter VRAM overhead accounting.

[Release notes](docs/RELEASE_NOTES_v0.5.7.md) · [中文说明](docs/RELEASE_NOTES_v0.5.7_zh.md)

## [0.5.5] - 2026-12-15

Aligned the PyPI version with ComfyUI-OrbitX2V 0.5.5. Runtime behavior and dependencies are unchanged from 0.5.4.1.

[Release notes](docs/RELEASE_NOTES_v0.5.5.md) · [中文说明](docs/RELEASE_NOTES_v0.5.5_zh.md)

## [0.5.4.1] - 2026-12-15

- Fixed Windows loading paths that assumed POSIX cache hints, page fault counters or positional reads were available.
- Fixed SVDQuant prefetch failures in ComfyUI and shared prefetch state with runtime LoRA wrappers.

[Release notes](docs/RELEASE_NOTES_v0.5.4.1.md) · [中文说明](docs/RELEASE_NOTES_v0.5.4.1_zh.md)

## [0.5.4] - 2026-12-14

### Fixed & Hardened
- **`SVDQuantBypassLinear` `QuantizedTensor` Parameter Preservation (`dense/loader.py`)**: Preserved `comfy_kitchen` `QuantizedTensor` weights directly inside `_parameters["weight"]` instead of casting through `register_parameter`, resolving `TypeError` across `W4A8+SVDQ32`, `Mixed-W6W4+SVDQ32`, and `NVFP4+SVDQ32` checkpoints.
- **`FixedSlotBlockStreamer` Residency Recovery (`dense/streaming.py`)**: Enabled `auto_rebind=True` by default with a `register_forward_pre_hook(ensure_resident)`, `_first_module_device()` checks, and `_sync_base_tensors()` / `_invalidate_bypass_caches()` during device moves so multi-stage unload/reload cycles in 16 GB ComfyUI never hit stale CPU/CUDA slot bindings.
- **Standalone DiT Guard Against Mis-Loaded LoRA / PTD Files (`dense/loader.py`)**: Added `_raise_if_adapter_checkpoint` to fail fast at header inspection before heavy weight allocation when a LoRA or PTD step-indexed adapter file is mistakenly passed as a base DiT checkpoint.

### Added
- **Wave-4 Verified Derivatives & Compatibility Matrix (`docs/COMPATIBILITY_MATRIX.md`, `configs/`)**:
  - Added validated CLI presets (`minimini_h3_fastomni_16g.json`, `minimini_h3_triprism_16g.json`, `minimini_h3_nvfp4_16g.json`) and updated E2E metrics for **`OrientLuna/MiniMini-H3-FastOmni`** (`12.09 GiB` W4A8+SVDQ32 Distilled, `13.19–14.16 GiB` on 16G), **`OrientLuna/MiniMini-H3-TriPrism`** (`13.05 GiB` Mixed-W6W4+SVDQ32 Distilled, `14.03–14.32 GiB` on 16G), **`OrientLuna/MiniMini-H3-NVFP4`** (Blackwell `5060 Ti 16G` `12.00–13.78 GiB`), and **`OrientLuna/MiniMini-LTX2.5-22B`** (`8.70–14.51 GiB` on `5060 Ti 16G` at `1024p`).
- **`DenseStepCache` Residual Damping & Disaggregated Pipeline Primitives (`dense/step_cache.py`, `parallel/disaggregated_pipeline.py`)**: Added `step_cache_mode`, `video_damping`, `audio_damping`, and `offload_cache_to_cpu` options in `MiniMaxH3Runner` plus multi-GPU `UlyssesSP` / disaggregated pipeline helpers.

## [0.5.3] - 2026-12-13

### Added
- **Stage-2 Dynamic VRAM Admission (`dense/stage_admission.py`, `ComfyUI-OrbitX2V`)**: Added `StageMemorySnapshot`, `StageAdmissionPlan`, `plan_stage2_admission`, and `should_eager_unload_stage1_clip` to replace hardcoded `<24 GiB` / `11.5` / `20.0` cutoffs; prevents 24 GB Stage-1 32B-CLIP + resident DiT overlaps via targeted eviction while co-hosting lightweight `<=4 GiB` encoders and preventing CFG pos/neg double reloads.
- **`FastH3-Omni` / `Sulphur-3` / `TriPrism` & `StrictLoadAudit` (`dense/fasth3.py`, `dense/loader.py`)**: Added decoupled video/audio shift sigma generation (`build_fasth3_sigmas` with `multiplier=1000` alignment), `to_gate_compress` VSA-to-Dense fallback detection, `dm._orbit_ckpt_metadata` attachment, and strict zero-drop header/block/AdaLN auditing; verified E2E on `Sulphur-3` (+ `s3_raw_lora` `200/200`), `TriPrism int8_convrot` (`20.52 GiB`), and `FastH3-Omni` (`13.92–15.42 GiB`).
- **Community `Plato's Key` + Vision LoRA INT8 Streaming (`dense/text_encoder.py`)**: Added CPU-merged `128` TE + `110` Vision LoRA support before INT8 weight-only streaming for **`Qwen3.5-9B` (`8.55–8.90 GiB` VRAM, `5.84 GiB` RSS, `median_cos=0.953`)** and `Qwen3.5-2B` (`3.53–4.18 GiB`, `median_cos=0.9397`), E2E verified with 4-step `pi-H3`.
- **Verification Compatibility Matrix (`docs/COMPATIBILITY_MATRIX.md`, `docs/COMPATIBILITY_MATRIX_zh.md`)**: Published bilingual E2E-only compatibility matrix across `10 GB`–`128 GB+ UMA`, `sm_86`/`sm_89`/`sm_120`, and Stage-1 encoders.

### Optimized & Fixed
- **`SVDQuantBypassLinear` Zero-Copy Bypass & Workspace Reuse (`dense/loader.py`)**: Added matching-device/dtype zero-copy `.t()` views (no duplicate VRAM copies and no pinned offloaded CUDA tensors), `comfy_force_forward` empty-bypass skip, and `<=16 MiB` per-stream/inference-mode reusable `_SVDQ_LOW_WORKSPACE` with `torch.mm(out=...)` + `addmm_` (`1.79×–2.66×` over naive pre-`addmm` residual on RTX 4090, `0.0 MiB` steady delta VRAM, `max_abs_diff=0.0` across `sm_89` & `sm_120`).
- **`LTX-2.5 22B` 16 GB 2-Stage Pipeline Fix (`dense/loader.py`)**: Stripped `model.diffusion_model.` prefix from `_quantization_metadata.layers` before `convert_old_quants`, enabling full `768×512×97` Base (`14.51 GiB`) -> `x2 Spatial Upscaler` -> `1536×1024×97` 3-step Refine (`13.95 GiB`) -> Tiled VAE decode (`4.35 GiB`, `17.01 GiB` global peak RSS) on physical RTX 5060 Ti 16G.

## [0.5.2] - 2026-12-13

### Added
- **Full-Width `Ref2VA v1.1` Preset (`configs/minimini_h3_ref2va_svdq_16g.json`)**: Aligned `Ref2VA` preset to `minimini-h3-ref2va-fullwidth-svdq-v1.1.safetensors` (`14336` FFN width across all 50 blocks, `0` skipped LoRA/`pi-H3` keys).
- **`linear_2slot` Sub-Block & Linear-Group Streaming (`dense/streaming.py`)**: Added `StreamingGranularity` (`BLOCK`, `SUBBLOCK`, `LINEAR_GROUP`), `partition_block_submodules`, `FixedSlotBlockStreamer(..., granularity=..., linear_group_size=...)`, and `memory_summary` (cutting 2-slot GPU arena bytes by `22.2%–48.2%` on H3 blocks with `0.0` forward error).
- **3-Tier Weight Residency, File-Backed Safetensors Reader & Wan2.2 Host RAM Eviction (`residency.py`, `adapters/wan22.py`)**: Added `ResidencyBudget`, `plan_weight_residency`, `SafetensorsShardIndex`, `FileBackedWeightReader` (`pread`/`mmap`), `BoundedHostStagingPool`, `VaceHintStepCache` (`cpu_offload=True` + ComfyUI `VaceWanModel.vace_blocks` hook), auto dual-expert co-residency, and lazy single-expert Host RAM eviction for `Wan22DualExpertAdapter`.
- **Blackwell `NVFP4` & Experimental `NVFP4A8` (`kernels_nvfp4.py`)**: Added `BlackwellNVFP4Linear`, `nvfp4_linear`, `convert_linear_modules_to_nvfp4`, `validate_nvfp4_runtime`, `QuantizationPolicy`, `quantize_mxfp8_e4m3`, `dequantize_mxfp8_e4m3`, `supports_blackwell_nvfp4a8`, and `nvfp4a8_linear` (FP4 weights × MXFP8 activations without persistent FP8 weight copies).
- **Bounded CPU LRU Conditioning Cache (`conditioning_cache.py`, `dense/runner.py`)**: Added thread-safe byte-capped Stage-1 conditioning reuse keyed by encoder/media fingerprints and conditioning parameters (`conditioning_cache_hit`).

### Fixed
- **Concurrency, `pi-H3` Resident Restore & `--ref-video` Hardening**: Resolved Codex P0/P1/P2 audit items (`SharedWeightInferencePool` event/stream sync, `VaceHintStepCache` signature dedup + 2-slot LRU + `close()`, `pi-H3` resident UNET restoration via `restore_pi_h3_materialized_patches`, `ContextVar`-isolated `LoRARequestContext`, and FFmpeg `-map 0:<idx>` / rotation / `-t` audio duration cap in `dense/runner.py`).

## [0.5.1] - 2026-12-12

### Added
- **2-Stage `Regen2K` CLI Pipeline (`dense/runner.py`, `cli.py`, `configs/minimini_h3_regen2k_svdq_16g.json`)**:
  - Added native `Stage-1 FL2VA -> MiniMaxH3LatentUpscaler -> Stage-2 Regen2K -> Fast 24L VAE` end-to-end execution via `--regen-unet`, `--latent-upscaler`, `--regen-width`, `--regen-height`, and `--regen-seed`, with automatic border center-cropping (`1088 -> 1080`).
  - Real-machine verified on **RTX 3080 20GB** (`1920×1080×124f`, `pi-H3` 4-step Stage-1 + 3-step `Regen2K v1.1`, `943.66 s`, `peak_nvidia_smi_gib=19.355 GiB`, `zero_skipped_lora=true`).
- **`v1.1` Presets**: Aligned `configs/minimini_h3_fl2va_svdq_16g.json` and `configs/minimini_h3_regen2k_svdq_16g.json` to `v1.1` checkpoints.

### Fixed
- **`pi-H3 DWD` `'set'` Weight Patch Materialization (`dense/pi_h3.py`)**:
  - Fixed `_materialize_runner_set_patches` to route `SVDQuantBypassLinear` layers via `set_weight_override(..., source="pi_h3_set")` and replace `QuantizedTensor`-backed `MixedPrecisionOp` parameters with dense `bfloat16` `nn.Parameter` without triggering `NotImplementedError: QuantizedTensor.copy_`.
  - Real-GPU verified end-to-end (`1024×576×124f`, `zero_skipped_lora=true`) on **RTX 3080 20GB** (`207.03 s`, `18.301 GiB`) and **RTX 5060 Ti 16GB (Blackwell `cu130`)** (`235.07 s`, `11.12 GiB` peak reserved).

## [0.5.0.1] - 2026-12-12

### Added
- **CLI & Runner `--ref-video` Support (`dense/runner.py`, `cli.py`)**:
  - Added repeatable `--ref-video` (1–3 clips, mapped to `<Video 1..3>` and indexed `<Audio j>`), `--no-ref-video-audio`, and aligned `MiniMaxH3Runner.generate(ref_videos=..., include_ref_video_audio=...)`.
- **Direct CLI `pi-H3` Support (`dense/pi_h3.py`, `dense/runner.py`, `cli.py`)**:
  - Wired `--pi-h3-adapter`, `--pi-h3-strength`, `--no-pi-h3-dwd`, `--pi-h3-final-step-scale` (default `0.5` for `pi-H3 1.5`), and experimental `--pi-h3-skip-mismatched-lora` directly into `orbit-x2v dense` and `MiniMaxH3Runner` (materializing `"set"` patches and routing Diffusers LoRA weights through `apply_lora_to_svdquant_model`).
  - Added strict fail-fast bilingual guard in `apply_pi_h3_adapter` when full-width (`ffn_dim=14336`) `pi-H3` LoRA weights are paired with pruned MLP blocks (e.g. `ffn_dim=8960` across blocks 10–24).

### Fixed & Verified
- **Reference Video / Audio Duration Synchronization (`dense/runner.py`)**:
  - Added MiniMax-H3 `17k+5` frame-grid alignment (`_align_h3_ref_frame_count`, `_align_h3_target_frame_count`) and trimmed extracted 32 kHz reference audio to the exact aligned video clip duration, preventing DiT RoPE cursor gaps when truncating longer reference videos.
  - Real-GPU verified on `RTX 5060 Ti 16 GB`: synced 20-step Ref2VA (`1024×576×56f`, `11.64 GiB`), 20-step `--no-ref-video-audio` (`11.65 GiB`), strict pruned-MLP fail-fast, experimental partial `pi-H3` 4-step Ref2VA (`224.06 s`), and full-width `MiniMini-H3-FL2VA` + `pi-H3` 4-step (`1024×576×124f`, `229.15 s`, `12.37 GiB`).

## [0.5.0] - 2026-12-11

### Added
- **Multi-Family Architecture Decoupling & Built-in Model Plugins (`dense/block_protocol.py`, `plugins/discovery.py`, `plugins/model_registry.py`)**:
  - Extracted `BlockSequenceProtocol` cleanly from Dense streaming/StepCache/MLP chunking and added entry-point plugin discovery plus built-in adapters for **`Wan2.2`** (E2E verified on physical `10 GB` GPU at `832×480×33f`, `7.02 GiB` Stage-2 NVML), **`HunyuanVideo 1.5`** (E2E verified on physical `10 GB` GPU at `832×480×33f`, `6.33 GiB` Stage-2 NVML), and **`LTX-2` / `LTX-2.5`** (full A+V E2E verified on `48 GB` at `20.29 GiB` peak / `3.47 it/s`, `20 GB` `32/48` streamed load verified at `15.64 GiB`). Also verified physical 2-GPU `UlyssesSP` (`SP=2` NCCL `max_abs_diff=0.0`, `1.671×` speedup at `131k` tokens).
- **Unified Runtime Primitives & Tight-VRAM Stage-1 Encoder (`runtime_primitives.py`, `encoder_runtime.py`, `dense/text_encoder.py`)**:
  - Consolidated `OrbitBudgetExceededError` + bilingual guidance (`format_budget_error_guidance`), `SingleCopyPinnedStreamer`, and explicit CLI/probe notices for non-CUDA roadmap status and validated MoE scope.
  - Unified `lightweight_plato` (`Qwen3-VL-8B + ClipProj`) with automatic `bitsandbytes` NF4 (`orbit-x2v[bnb]`) and zero-dependency INT8 fallback (`5.47–6.33 GiB` NVML on `10 GB`, `8.1×–40.8×` warm INT8 speedup on `24 GB`), plus optional dual-head modality routing helpers.
- **`pi-H3` 2/4-Step + DWD Support & Full Patch Footprint Metering (`dense/pi_h3.py`, `dense/loader.py`)**:
  - Added `validate_pi_h3_contract` (measuring both `dwd_size_gib` and `adapter_patch_size_gib`), DX sigma scheduling, `decode_pi_h3_video_pixels` (skipping `4.9 GiB` Video VAE), universal LoRA/LoCon/LoHa/LoKr/DoRA runtime bypass mapping, and `SVDQuantBypassLinear._apply()` OOM unwind hardening.

### Fixed & Optimized
- **Rotational HDD Optimization (`dense/parallel_loader.py`)**: Added `POSIX_FADV_SEQUENTIAL` and single-worker sequential loading on rotational storage.
- **Live ComfyUI Compatibility (`ComfyUI-OrbitX2V` v0.5.0)**: Added `comfy_aimdo` FP8 exemption, live `comfy_kitchen` backend overhead probing, non-double-deducting external VRAM checkpoint, CUDA OOM adaptive block backoff (`40 -> 27` verified on GPU), and Stage-1 `_AutoUnloadClipProxy` (verified E2E on physical `10 GB` at `8.40 GiB` and physical `20 GB` `1024×576×124f` at `15.52 GiB`).

## [0.4.3] - 2026-12-08

### Added
- **Community MiniMax-H3 Derivative Ecosystem & Image / P-H3 Support (`model_registry.py`, `dense/loader.py`, `dense/runner.py`, `cli.py`, `backends/comfy_kitchen_backend.py`)**:
  - Structural detection and loader guards for **`MiniMax-H3-Image`** / **`P-H3-Image`** (`--task image`, `--is-ph3`), **`INT8 ConvRot`** (`int8_convrot`), **`16G-HiFi` mixed BF16/ConvRot** (`adaln_curve_grid` check), and **`Sulphur` asymmetric W4A8**, plus named planning profiles & explicit Comfy loader path overrides for **`H3-VAE-MT`** (`--video-vae-path`) and **`Qwen3.5-9B TE-PK`** (`--clip-path`, `orbit-x2v probe --te-profile qwen35_9b_te_pk`).
  - Added `--regen-profile {balanced,text_preserve,creative,none}` to `orbit-x2v dense` and task/suffix fail-fast validation for Image outputs.
- **Rotational Storage Protection (`dense/loader.py`, `dense/runner.py`)**:
  - Added `detect_storage_kind()` automatically constraining Linux rotational HDD or unknown storage paths to `parallel_workers=1` sequential mmap loading to prevent disk head thrashing.
- **Standardized Non-CUDA Backend Contracts (`orbit_x2v/backends/runtime.py`, `orbit_x2v/_selftest.py`)**:
  - Added `DeviceRuntime` (`cuda`, `rocm`, `mps`, `cpu`), `HostMemoryManager`, `KernelDispatcher`, `CommBackend` (`nccl`/`rccl`/`hccl`/`cncl`/`mccl`/`gloo`), and package-embedded `_selftest.py` (safe under `python -O`). Note: end-to-end MoE/ComfyUI kernel wiring across non-CUDA accelerators remains scoped for `v0.5.0`.

### Fixed & Hardened
- **Tight-RAM Three-Stage `orbit-x2v run` Isolation (`cli.py`, `scheduler.py`)**: Releases `text_encoder` + OS page cache directly after Stage 1 (`keep_text_encoder_on_cpu=False, free_text_encoder=True`), places Tier-1 hot experts directly on GPU (`defer_gpu_alloc=False`), closes the MoE adapter before Stage 3, and lazily loads `AutoencoderKLWan` for decoding (~`6.4 GiB` RSS on Spark UMA, zero OOM under `20 GiB` cgroup).
- **UMA Effective-Pool & Cgroup Budget Alignment (`uma.py`, `hardware.py`, `plugins/recommender.py`)**: Enforces effective available host RAM + `cgroup v2/v1` ceilings across both `UmaResidentStrategy`, `resolve_runtime_policy()`, `auto_tune_plan()`, and `_uma_mem_get_info()`.
- **Safe Runner & DynamicPatcher Lifecycles (`dense/runner.py`, `adapters/lingbot.py`, `tiers.py`, `dense/fast_attention.py`, `adapters/wan22.py`)**:
  - `MiniMaxH3Runner.close()` now strictly discards runner-owned models (`discard_models=True`, avoiding ~60s UMA `.to("cpu")` spills and never passing `owned_model_ids=None`).
  - Syncs `tier_plan.attn_backend` after deferred `probe_attention_backends`, gates `sage_fp8` off ROCm, guards `TieredExpertStore.place_experts` on CPU devices, guards `DenseSageFP8` against missing H3 attributes/`ck`, and passes `unet_size_gib` in `Wan22DualExpertAdapter`.
- **Presets & CLI Guards (`configs/`, `cli.py`)**: Updated `configs/minimini_h3_regen2k_svdq_16g.json` to separate `encode_video_vae_name` from `fast_video_vae_path`; added `route` / `name` to `magi2_*.json`, `preset_routes` in `orbit-x2v info`, `--version` / `-V`, and strict `route` validation in `dense` / `run`.

## [0.4.2] - 2026-12-07

### Added
- **Plugin Architecture & Pre-Flight Recommender (`orbit_x2v/plugins/`, `orbit-x2v probe`)**:
  - Added vendor-agnostic `AcceleratorProbePlugin` registry (`cuda`, `rocm`, `mps`, `cpu`) and topology classifier (`single_discrete`, `single_uma`, `multi_homogeneous`, `multi_heterogeneous`).
  - Added analytical OOM-safe `PolicyStrategyPlugin` recommender solving `keep_gpu_blocks`, `mlp_chunk_size`, `pin_memory`, `parallel_mmap_copy`, and `estimate_step_cache_vram_gib()` headroom gates without hardware model hardcoding, plus `HeterogeneousMultiGpuStrategy` (Stage-Split and Weighted Pipeline Parallel).
  - Added `O(header)` structural `ModelFamilyPlugin` (`minimax_h3_dense`, `lingbot_moe`, `magi2_moe`, fallback `generic_dit`) and `LoRAMapperPlugin` registries (zero filename or SHA256 coupling).
  - Added `orbit-x2v probe` CLI supporting `--scan-dir` directory discovery and `--run-tests` (`pytest` runner preserving external `PYTHONPATH` overlays), superseding the legacy hardcoded `scripts/verify_16g.py`.

### Fixed
- **Multi-GPU Non-Zero Device Context Binding (`loader.py`, `streaming.py`, `fast_attention.py`, `shared_weight_pool.py`)**: Automatically binds `torch.cuda.device(target_dev)` via `_cuda_device_ctx` when executing operators, streams, or events on secondary GPUs (`cuda:1..N`), eliminating `comfy_kitchen` `__dlpack__` device mismatch `BufferError`.
- **`comfy_aimdo` & Tight-RAM Coexistence (`loader.py`, `runner.py`)**: Disabled anonymous parallel mmap copy when `aimdo_enabled=True` or RAM is constrained to preserve `ModelMMAP`; released `ModelPatcherDynamic` VBAR allocations via `unpatch_model(..., unpatch_weights=True)` on discard; guarded all `fadvise_dontneed()` calls with `_should_drop_page_cache()` to preserve hot page caches on high-RAM/UMA hosts.
- **Fail-Fast Header & LoRA Guards (`loader.py`, `cli.py`)**: Unpacked `read_safetensors_header()` tuple so `w3a8_int8` runtime checks fail fast before tensor reads; added fail-fast shape checks in `SVDQuantBypassLinear.add_lora_adapter()` and `apply_lora_to_svdquant_model()`; fixed UMA CLI Video VAE & `resident=True` preset resolution.

## [0.4.1] - 2026-12-06

### Added
- **Dense Throughput & Dual-GPU Data-Parallel Stack (`orbit_x2v/dense/`, `orbit_x2v/parallel/`)**:
  - Upgraded `triton_sage_fp8_full_attn` in `orbit_x2v/fusion_kernels.py` with zero-copy strided QKV quantization and `mean(dim=1, dtype=torch.float32)` (`1.507×–1.559×` kernel speedup with `>50%` lower extra workspace VRAM) + `install_dense_sage_fp8` (`orbit_x2v/dense/fast_attention.py`).
  - Added `DenseStepCache` (`orbit_x2v/dense/step_cache.py`) with explicit `b0_out.detach().clone()` anti-`_mod_gate`-aliasing guard (`1.49×–1.52×` standalone DiT speedup; `1.95×–2.30×` stacked with SageFP8).
  - Extended `MiniMaxH3Runner` & `orbit-x2v dense` with persistent `resident=True`, Fast 24L BF16 VAE decode (`--fast-vae`), `--sage-fp8`, `--step-cache-thresh`, and `--ffmpeg-preset`.
  - Added `MultiGPUDenseWorkerPool` (`orbit_x2v/parallel/multi_gpu_pool.py`), reaching **`89.64 videos/hr`** (`3.088 effective fps`, `1.994×` DP scaling, **`4.356×`** vs `v0.4.0` steady-state) across `2× 48 GiB` workstation GPUs.
- **Native `Ref2VA` CLI Routing**:
  - Added `--task {auto,fl2va,ref2va}`, repeatable `--ref-image` / `--ref-audio`, and `--ref-image-size` to `orbit-x2v dense` and `MiniMaxH3Runner`, and updated `configs/*ref2va*.json` presets with `"task": "ref2va"`.

### Fixed
- **Pre-load `w3a8_int8` Dependency Guard (`orbit_x2v/dense/loader.py`)**: Fails fast with bilingual upgrade guidance before tensor loading when `MiniMini-H3-Ref2VA` (`w3a8_int8`) is loaded without `comfy-kitchen>=0.2.42` or a `w3a8_int8`-capable ComfyUI release; declared `comfy-kitchen>=0.2.42` under `[project.optional-dependencies].dense`.
- **Physical `16 GB` GPU Stage-1 (`Qwen3-VL 32B`) Headroom (`orbit_x2v/dense/runner.py`)**: Automatically reserves `>= 3.5 GiB` during Stage 1 on physical 16G cards, enables `--fast-disk` on `<= 20 GiB` devices, and trims freed host heap pages via Linux `malloc_trim(0)`.

## [0.4.0] - 2026-12-04

### Added
- **Dense `MiniMini-H3` Engine (`orbit_x2v/dense/`, `orbit-x2v dense`)**:
  - `load_pruned_diffusion_model()` & `SVDQuantBypassLinear` (`orbit_x2v/dense/loader.py`) supporting heterogeneous block FFN widths, mixed W3A8/W4A8 layers, and rank-32 SVDQuant bypasses.
  - `load_safetensors_parallel()` (`orbit_x2v/dense/parallel_loader.py`): multi-threaded `mmap` checkpoint loader (`~9.0 GiB/s`, bit-exact).
  - `FixedSlotBlockStreamer`, `MmapHostPinnedRegion`, & `SequenceChunkedMLP` (`orbit_x2v/dense/streaming.py`): 2-slot fixed-address async H2D double-buffered block streamer (`rel_l2 = 0.0`, fitting 33B Ref2VA down to `9.02 GiB` / `4.89 GiB` and Regen2K 1080p/2K in `12.92–14.06 GiB`).
  - Headless 3-stage `MiniMaxH3Runner`, `scripts/verify_16g.py`, and presets `minimini_h3_{fl2va,ref2va,regen2k}_svdq_16g.json` + `dense_h3_ref2va_{16g,12g,8g}.json`.
- **Unified Memory (`uma_resident`) Support (`orbit_x2v/uma.py`, `orbit_x2v/hardware.py`)**:
  - Torch-optional UMA hardware detection + `resolve_runtime_policy()` + `auto_tune_plan(..., uma_resident=...)`.
  - Verified on `128 GB` `SM_121` UMA (`pin_memory=False` `6.842 s → 1.197 s` / `5.716×`, `-12.407 GiB` RSS; zero-swap `LingBot-30B`; DiT Step-Cache `1.517–1.779×`; untiled 2K Regen2K Hanzi).
  - Dedicated presets `uma_spark_h3_nvfp4_resident.json`, `uma_spark_moe_zero_swap_cache.json`, and `uma_spark_disagg_hub.json`.
- **Parallel, Disaggregated RPC & Backend Primitives (`orbit_x2v/parallel/`, `orbit_x2v/backends/`)**:
  - `SharedWeightInferencePool`, `StageRPCServer`/`StageRPCClient` (HTTP + safetensors wire RPC verified on UMA loopback `K=1/2/4`), `UlyssesSP` primitives, `ExecutionBackend` (`ComfyKitchenBackend`), `orbit-x2v topology`, `DraftGuidedRouterHint`, and experimental `Wan22DualExpertAdapter` (`configs/wan22_a14b_*.json`).

### Changed
- Consolidated package exports in `orbit_x2v/__init__.py` via PEP 562 lazy loading so CLI inspection works cleanly without eager `torch` import.
- Removed redundant bundled ComfyUI folders (`comfyui_node/`, `comfyui_orbitx2v/`) in favor of the canonical [`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) repository (`v0.4.0`).
- Unified hardware benchmarks and repository documentation under `docs/HARDWARE_MATRIX.md` and `docs/ARCHITECTURE.md` (replacing `docs/DENSE_AND_SPARSE_OVERVIEW.md`).

## [0.3.0] - 2026-12-01

### Added
- **General Triton Fusion Stack (`orbit_x2v/fusion_kernels.py`)**:
  - **Opt A (lossless)**: Scalar `temb6` broadcast, `triton_rmsnorm_adaln_to_bf16`, and in-place `triton_residual_gate_rmsnorm_` (`8.30×` faster RMSNorm/AdaLN, `-4.29 GiB` redundant activation memory on LingBot 73f).
  - **Opt B (lossless)**: In-place `triton_rmsnorm_rope_inplace` fusing Q/K RMSNorm and complex RoPE (`8.00×` faster, zero extra VRAM).
  - **Opt C (`sm_89+` conditional FP8)**: `triton_sage_fp8_full_attn` (Smooth-K + Smooth-V + per-block FP8 `QK^T` + per-channel FP8 `PV`).
- **Hardware-Adaptive Probing & Auto-Tuner (`orbit_x2v/hardware.py`)**:
  - `read_cgroup_available_mb()` and `probe_attention_backends()` (Flash vs cuDNN vs SageFP8 benchmark at startup).
  - `scalar_temb6`-aware `estimate_activation_workspace_mb()` reclaiming saved activation VRAM directly into `gpu_cache_slots`.
  - `rho_dma`-gated Strata hot-expert placement (`use_strata_hot_placement`) and `use_exact_page_pinning` host-RAM guard.
- **MAGI-2-preview (114B NVFP4) Support (`orbit_x2v/adapters/magi2.py`, `orbit_x2v/kernels_nvfp4.py`)**:
  - Lossless packed-nibble NVFP4 unswizzle + Ada `sm_89` fused Tiered Triton Grouped GEMM (`deterministic=True`).
  - Single-GPU (`24G` at `272p` lossless `<20.7 GiB`, `48G` at `540p`) and Dual-GPU `PP=2` + Overlapped CFG (`split_layer=22`, per-thread `@torch.inference_mode()`, sequential Step-0 kernel warmup).
  - Deferred `dma_done` sync before `run_moe` (`0.001 ms` / `0.0%` H2D stall on `540p`, `-20.9%` lossless speedup), CUDA event timing probe, trajectory routing profiler, and `plan_magi2_pruned_placement()` supporting non-uniform hot placement and cold-tail pruning (`-65%` Host RAM at `keep_expert_fraction=0.60`).
  - `orbit-x2v magi2-plan` pure-CPU capacity planner subcommand.
- **Exact Page-Aligned Pinned Memory & Low-RAM Streaming (`orbit_x2v/pinned_memory.py`, `orbit_x2v/tiers.py`, `orbit_x2v/adapters/lingbot.py`)**:
  - `ExactPinnedPool` (4 KiB `cudaHostRegister` / `cudaHostUnregister`), `POSIX_FADV_DONTNEED`, `malloc_trim(0)`, and `TieredExpertStore.close()`.
  - CPU-offloaded `AdaptiveStepCache(offload_to_cpu=True)` (`-3.15 GiB` VRAM on MAGI-2 `540p`) and Layer-0 `clone()` aliasing guard for in-place Opt A residual updates.
- **Verified Demo & Config Archive**:
  - Added presets in `configs/` (`magi2_single_*`, `magi2_dual_pp2_*`, updated `lingbot_*` with `precision_mode` / `attn_backend` / `fuse_*`).
  - Archived clean MP4 demos and visual grids in `assets/demos/`, `assets/grids/`, `docs/DEMO_ARCHIVE.md`, and `benchmarks/v0.3.0_baselines.json`.

### Rejected / Documented Negative Lessons
- **No BF16 pre-dequantization** of non-expert SDNQ linear layers (`+1,414.5 MiB` VRAM, `~1.00×` speedup).
- **No `w1+w3` dual-gate kernel fusion** inside `kernels.py` (`0.999×` speedup, `0 MiB` peak savings).
- **No `atomicAdd` MoE scatter (`deterministic=False`)** for MAGI-2 (`+57.6 ms/layer` slower on `sm_89` due to hot-expert FP32 atomic contention).

## [0.2.0] - 2026-11-29
- Added fused Tiered W4A16 Triton Grouped GEMM (`orbit_x2v/kernels.py`), zero-sync GPU scheduler, and `AdaptiveStepCache`.

## [0.1.0] - 2026-11-28
- Initial release of the OrbitX2V expert-granularity tiered VRAM / Host-RAM streaming engine for generative video MoE models.

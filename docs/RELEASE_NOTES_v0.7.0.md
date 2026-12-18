# OrbitX2V v0.7.0

[简体中文](RELEASE_NOTES_v0.7.0_zh.md)

Release `0.7.0` graduates **cross-family SM120 Blackwell `SageFP8` attention** and **Prefetch-Coupled, Audio-Video Guarded `StepCache`** into the default `v0.7.x` inference stack alongside `OrbitX2VFastVAEDecode`, cutting end-to-end generation time by **41.8%** (**`1.72×`**) on RTX 5060 Ti while strictly protecting distilled checkpoints (`FastH3-Omni` / VSA gates) and multi-block spoken-dialogue dynamics.

### Key Highlights
- **Cross-Family SM120 `SageFP8` & Opt-In Block-Sparse Attention (`orbit_x2v/dense/fast_attention.py`)**:
  - Hooks both native ComfyUI `ModelPatcher` (`optimized_attention_override`) and raw `dm.blocks[i].attn` modules for Blackwell (`sm_120`) FP8 quantized attention (`fast_calls`, `fallback_calls`, explicit `fallback_reasons`).
  - Automatically backs off on checkpoints carrying VSA gates (`vsa_gate_active`), short sequences (`< min_seq_len`), unsupported dtypes/head dims, or cross-attention layers—eliminating silent quality drops (`11.80 dB` prevented on `FastH3-Omni`).
  - **`block_sparse` remains strictly opt-in** (default off): real RTX 5060 Ti tests measured `1.30×` (`188.19 s`) speedup at 50% sparsity on 20-step H3, but visual PSNR dropped to `19.73 dB` with fine edge softness, so exact or `SageFP8` remains default.
  - Wired into `ComfyUI-OrbitX2V` (`OrbitX2VLoadDiT` & `OrbitX2VLoadH3UNET`) via the `sage_fp8_attention` toggle.
- **Prefetch-Coupled, Dual-Stream AV `StepCache` (`orbit_x2v/dense/step_cache.py`, `dense/streaming.py`)**:
  - Registers cache decisions cleanly inside `BlockStreamer._run_block()` via a skip-probe (`begin_step_blocks()`), suppressing upcoming H2D block streaming transfers on cache hits without stale prefetch contention or host-pinned races.
  - Independently tracks audio-stream residuals (`audio_thresh`, `audio_denom_floor`), automatically issuing `audio_drift_guard` vetoes when voice/ambient articulation diverges.
  - Enforces `auto_distilled_guard` (`distilled_short_step_guard`) on ComfyUI loader paths so 4–8 step distilled checkpoints (such as `FastH3-Omni`) run all full steps (`steps_cached == 0`).
- **Unified `[orbit:perf]` Single-Line Telemetry (`orbit_x2v/perf_telemetry.py`)**:
  - Extended across all three optimization stages (`attention`, `step_cache`, and `vae_decode`), printing `fast_path=ON/OFF`, `backend`, `fallback` reason, `streamed_blocks`, `h2d_saved_mib`, `peak_vram_gib`, and `elapsed_s` with zero silent fallbacks.

### RTX 5060 Ti 16 GB Full Verification Suite (`v0.7.0`)
| Benchmark & Scene | Baseline | `v0.7.0` Combined Stack | Speedup & Telemetry |
| :--- | :---: | :---: | :--- |
| **Last Train Scene D** · `MiniMini-H3-FL2VA NVFP4` (`832×480`, 124f, 20 steps) | DiT `248.30 s` (`12.12 GiB`) · VAE `21.74 s` (`5.40 GiB`) · **E2E `276.89 s`** | DiT **`149.17 s`** (`12.67 GiB`) · VAE **`6.25 s`** (`2.47 GiB`) · **E2E `161.28 s`** | DiT **`1.67×`** · VAE **`3.48×`** · E2E **`1.72×`** (**−41.8%**); `755` SageFP8 calls (`0` fallbacks), `5` cached steps, `5` audio vetoes, `7,493 MiB` H2D saved, **`PSNR 28.42 dB`** (`MAE 0.0217`) |
| **Last Train Scene E** · `MiniMini-H3-Ref2VA NVFP4` (`832×480`, 124f, 20 steps, English A+V dialogue) | DiT `248.78 s` · VAE `21.36 s` · **E2E `276.93 s`** | DiT **`153.92 s`** (`12.60 GiB`) · VAE **`6.21 s`** (`2.47 GiB`) · **E2E `166.07 s`** | DiT **`1.62×`** · VAE **`3.44×`** · E2E **`1.67×`**; `804` SageFP8 calls, `4` cached steps, `6` `audio_drift_guard` vetoes, `5,995 MiB` H2D saved, spoken dialogue preserved (`RMS 0.1457 → 0.1442`)* |
| **Streamed Coupling Microbench** (`keep=16/50`, 10 steps) | Uncoupled `121.47 s` | Coupled **`50.61 s`** | **`2.40×` speedup**, **`42.65 GiB`** H2D suppressed (`+0.98%` miss penalty) |
| **Distilled Guard Verification** (`FastH3-Omni` 8-step via `OrbitX2VLoadDiT`) | Forced `SageFP8` (`skip_vsa_distilled=False` history): `11.80 dB` collapse | Guarded defaults (`sage_fp8_attention=True`, `step_cache_thresh=0.10`) | Both `vsa_gate_active` and `distilled_short_step_guard` fired (`fast_path=OFF`, `fast_calls=0`, `steps_cached=0`), clean 124f output |
| **Cross-Family Check** · `LTX-2.5 22B Mixed-W6W4` (`1536×896`, 97f, 2-stage) | Exact SDPA + FastVAE: DiT `68.09 s` (`s2a 23.06s`, `s2b 45.03s`) · **E2E `119.34 s`** | `SageFP8` + FastVAE: DiT `60.45 s` (`s2a 24.24s`, `s2b 36.22s`) · **E2E `111.42 s`** | DiT `1.13×` (Stage 2b high-res **−19.6%** at `28.36 dB` PSNR; Stage 2a `−5.1%` slower at `768×448`; `fallback=partial:cross_attn`) · **E2E `1.07×`** (kept opt-in on `ltx2_av_dit`) |

\* *Note on Scene E (`Ref2VA`): Because `Ref2VA` does not pin frame-0 background coordinates, small numerical differences shifted background platform camera framing slightly (`16.55 dB` whole-frame PSNR vs baseline), while frame-by-frame inspection confirms both 124-frame clips remain crisp with natural salute motion and synchronized English speech.*

### Packaging & ComfyUI Notes
- **`OrbitX2VLoadDiT` Lifecycle**: verified clean `unload` (`+0.000 MiB` residual delta across H3 and LTX-2.5 probes).
- **Compatibility Floor**: `ComfyUI-OrbitX2V` unifies its minimum engine floor at **`orbit-x2v >= 0.6.1`** (guaranteeing `OrbitX2VFastVAEDecode` and `[orbit:perf]` telemetry), and recommends **`orbit-x2v >= 0.7.0`** to unlock `sage_fp8_attention`, `audio_drift_guard`, and automatic distilled guards in ComfyUI.

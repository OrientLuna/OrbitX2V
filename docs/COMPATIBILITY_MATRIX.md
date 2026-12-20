# OrbitX2V Engine & Model Compatibility Matrix (`v0.7.0`)

**English** | [简体中文](COMPATIBILITY_MATRIX_zh.md)

This matrix documents **only checkpoints, adapters, encoders, and hardware configurations that passed real-weight, real-GPU end-to-end generation verification** (Stage-1 encode -> Stage-2 denoise -> Stage-3 video/audio decode). Unverified models or header-only checks are intentionally excluded.

> **VRAM Reading Rule (Stage-1 vs Stage-2)**: Peak workflow VRAM is the **maximum** of Stage-1 (Text/Vision Encoder), Stage-2 (DiT Denoising), and Stage-3 (VAE Decode) — assuming sequential stage isolation. **`ComfyUI-OrbitX2V` (`v0.5.4+`) enforces Stage-2 dynamic VRAM admission** (`_admit_stage2_vram` / `plan_stage2_admission`) plus `FixedSlotBlockStreamer(auto_rebind=True)` residency recovery.

---

## 1. Supported Model Families & Checkpoints (E2E Verified)

| Model / Variant | Quant / Precision Format | Required Runtime / Dependency | Minimum Verified GPU Tier | Peak Stage-2 VRAM (Measured) | Verified Workload & Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`MiniMini-H3-FL2VA v1.1`** (Pruned `9.29 GiB`) | `w3a8_int8` / `asym_w4a8_int8` + `SVDQuant r=32` | `orbit-x2v >= 0.5.1` + `comfy-kitchen >= 0.2.42` + `ComfyUI >= 0.47.0` | `10 GB` (`pi-H3`) / `16 GB` (`124f`) | **`7.46 GiB`** (`10G`) / **`13.11–13.29 GiB`** (`20–24G`) | Full 5s A+V; **`v0.7.0`** verified on `10G` (`CMP 90HX`, `-33.41 GiB` H2D), `20G` (`RTX 3080`, `1.462×` E2E, `41.59 dB`), `24G` (`RTX 4090 D sm_89`, first `SageFP8 755/755` `0` fallbacks, `1.629×` E2E, `28.15 dB`, `aud_corr=0.979`), and `48G` |
| **`MiniMini-H3-Regen2K v1.1`** (Pruned `8.75 GiB` / Full-Width `10.32 GiB`) | `w3a8_int8` / `w4a8` + `SVDQuant r=32` | `orbit-x2v >= 0.5.1` + `comfy-kitchen >= 0.2.42` | `16 GB` (Pruned) / `20 GB` (2-Stage `1080p`) | **`12.68 GiB`** (`16G`) / **`15.77 GiB`** (`24G` `4090 D`) / **`19.355 GiB`** (`20G`) | `1920×1080×124f` (3-step refine); **`v0.7.0`** physical `24 GB RTX 4090 D (sm_89)` verified `TriPrism → Regen2K 1080p` (`SageFP8 150/150` `0` fallbacks, Fast24L VAE `6.53s @ 10.06 GiB`) |
| **`MiniMini-H3-Ref2VA v1.1`** (Full-Width `50B` `14336` + Pruned) | Mixed `W4A8` + `SVDQuant r=32` (zero skipped `pi-H3`/LoRA) | `orbit-x2v >= 0.5.2` + `comfy-kitchen >= 0.2.42` | `16 GB` | **`15.19 GiB`** (`16G`) / **`16.71 GiB`** (`48G` full-width `pi-H3`) | Multi-image / audio / `--ref-video` (`1–3` clips, `17k+5` frame-grid audio sync); `Turbo-Fusion` (`259/259`) & full-width `pi-H3 4-step DWD` verified (`zero_skipped_lora=true`) |
| **`MiniMax-H3` Official INT8 / ConvRot** (`19.5 GiB`) | ComfyUI `int8_tensorwise` (`ConvRot`) | ComfyUI `>= 0.27.0` + `orbit-x2v` (optional speedup) | `24 GB*` | **`23.77 GiB`** | Standard 20-step resident execution on `24 GB+` (`sm_86`/`sm_89`); pairs cleanly with `DenseStepCache` |
| **`SulphurAI/Sulphur-3`** (`10.65 GiB` + `4.44 GiB` `s3_raw_lora`) | `asym_w4a8_int8` (`adaln_t_table` 50B) | `orbit-x2v >= 0.5.2` + `comfy-kitchen` | `16–24 GB` (`20`-step `CFG=4.5`) | **`16.586 GiB`** (`48G` E2E; `832×480×64`) | `StrictLoadAudit` `0` dropped layers; `s3_raw_lora` dynamic mount **`200/200`** matched (`unmatched=0`); crisp A+V generation (`wav_rms=0.16909`) |
| **`FastH3-Omni` (`MiniMini-H3-FastOmni` + Upstream)** | **`W4A8+SVDQ32 Distilled`** (`12.09 GiB`, `OrientLuna/MiniMini-H3-FastOmni`), `QAD-NVFP4` (`12.83 GiB`), `W4A8-GPTQ` (`13.70 GiB`), `BF16` (`41.20 GiB`) | `orbit-x2v >= 0.5.4` (`fasth3.py` `multiplier=1000` sigma + `QuantizedTensor` bypass) | `12 GB*` (w/ `Plato's Key`) / **`16 GB`** (Physical) / `48 GB` (`BF16`) | **`13.19–14.16 GiB`** (`MiniMini` on `16G`), **`13.923 GiB`** (`QAD-NVFP4` on `16G`), **`42.346 GiB`** (`BF16`) | Physical E2E verified (`22.31/20.55 dB` vs `42G BF16` FL2VA, cleaner Ref2VA 90f, superior high-motion stability vs QAD NVFP4); on **`12 GB`** VRAM streams `keep=23–24/50` blocks when paired with `Plato's Key` Stage-1 (`Qwen3.5-9B INT8` `8.55–8.90 GiB` + `≥24–32 GB` RAM) |
| **`TriPrism` (`MiniMini-H3-TriPrism` + Upstream)** | **`Mixed-W6W4+SVDQ32 Distilled`** (`13.05 GiB`, `OrientLuna/MiniMini-H3-TriPrism`), `int8_convrot` (`19.61 GiB`) | `orbit-x2v >= 0.5.4` + `comfy-kitchen >= 0.2.42` | `12 GB*` (w/ `Plato's Key`) / **`16 GB`** / **`24 GB`** (`4090 D`) | **`14.03–14.32 GiB`** (`16G`) / **`16.85 GiB`** (`24G` `4090 D`) | `StrictLoadAudit` `strict_ok=true`; **`v0.7.0`** physical `24G RTX 4090 D (sm_89)` verified `distilled_short_step_guard` (`0/8` skip) and `SageFP8 400/400` (`0` fallbacks, `38.96s`) |
| **`MiniMini-H3-NVFP4` (`FL2VA` + `Ref2VA`)** | Blackwell native `NVFP4+SVDQ32` (`11.95 GiB` each, `OrientLuna/MiniMini-H3-NVFP4`) | `orbit-x2v >= 0.5.4` + `Blackwell` (`sm_120/121`) + `comfy-kitchen >= 0.2.42` | **`16 GB`** (`sm_120`) / **`121 GiB UMA`** (`sm_121`) | **`12.60–12.67 GiB`** (`5060 Ti`) / **`14.56 GiB`** (`Spark`) | **`v0.7.0`** verified on physical `RTX 5060 Ti 16G` (`1.72×` E2E, `28.42 dB`) and `DGX Spark sm_121` (`SageFP8 706/706` `0` fallbacks, `1.425×` DiT / `1.165×` E2E, `26.76 dB`; `Ref2VA` English dialogue `RMS 0.1799`) |
| **`MiniMini-LTX2.5-22B` (`mixed_w6_w4_svdq32`)** | `w6a8_int8` (684) + `asym_w4a8_int8 + SVDQ r=32` (336) + `w4` audio (420), `13.71 GiB` | `orbit-x2v >= 0.5.4` + `OrientLuna/MiniMini-LTX2.5-22B` (`Gemma-4-12B INT8-ConvRot`, `14.32 GiB`) | **`16 GB`** (stage-isolated) / `48 GB` / `121 GiB UMA` | **`14.506 GiB`** (Base) / **`8.63 GiB`** (VAE) | Full 2-stage pipeline on physical `RTX 5060 Ti 16G` (`111.42s`); `DGX Spark sm_121` strict audit `48` blocks `strict_ok=True` + FastVAE `3.96s @ 4.17 GiB` |
| **`LTX-2.5 22B` Official `INT8-ConvRot`** (`20.03 GiB`) | `int8_tensorwise` (`ConvRot`) | ComfyUI + `orbit-x2v >= 0.5.0` | **`24 GB`** (`4090 D` streamed) / `48 GB` (resident) | **`17.65 GiB`** (`24G`) / **`20.29 GiB`** (`48G`) | **`v0.7.0`** physical `24 GB RTX 4090 D (0 Swap)` streamed `keep=35/48` (`35.52s` DiT + `1.72s` FastVAE, `0` OOM); `48 GB` resident `2.30s` |
| **`Wan2.2 A14B` Dual-Expert & `Wan2.2-VACE-Fun-A14B`** | `FP8` / `W4A8` (`SVDQuant`) | `orbit-x2v >= 0.5.2` + 16-ch `wan_2.1_vae` | `10 GB` (`FP8`) / `16 GB` / `48 GB` / `121 GiB UMA` | **`7.02 GiB`** (`10G`) / **`13.40 GiB`** (`Spark`) / **`25.17 GiB`** (`48G`) | **`v0.7.0`** verified `DGX Spark sm_121` `Wan2.2-Fun-VACE-A14B W4A8` (`hi 63.0s`, `lo 126.8s`, FastVAE `5.40s`) |
| **`HunyuanVideo 1.5 480p T2V`** (`7.8 GiB`, 54B) | `FP8` (`qwen_2.5_vl_7b_fp8` + `byt5`) | `orbit-x2v >= 0.5.0` | `10 GB` (`keep=32/54`) | **`6.33 GiB`** (`S1 9.32` / `S3 9.44 GiB`) | `832×480×33f`, 30 steps (`159.8s` total, `16.50 GiB` `VmHWM`) |
| **`LingBot-Video 30B-A3B MoE`** | `Q4` / Sparse MoE | `orbit-x2v >= 0.4.3` | `12 GB*` / `16 GB` / `128 GB+ UMA` | **`10.0 GiB*`** / **`12.5–14.6 GiB`** (`16G`) | Lossless tiered DMA (`SSIM 0.968` at `12 GB*`), `1.62×` FastCache (`14.6 GiB`), 3-shot `219f` storyboard (`13.7 GiB`), and `6,144/6,144` zero-swap UMA (`6.42 GiB` RSS) |
| **`MAGI-2 114B MoE`** | `NVFP4` | `orbit-x2v >= 0.4.3` | `48 GB` / `2× 48 GB (PP=2)` | **`43.3–46.5 GiB`** (`48G`) / **`43.2+33.9 GiB`** (`PP=2`) | `896×512×125f` A+V (`1.86×` StepCache `24.84 dB / SSIM 0.976`; `pruned60` cuts RAM to `13.0 GiB`; `2.41×` `PP=2`) |

---

## 2. Stage-1 Text / Vision Encoders (MiniMax-H3 & LTX-2.5, E2E Verified)

| Encoder Route | Weight Footprint | Peak Stage-1 VRAM | Host RSS | Alignment vs 32B Teacher | Recommended Use |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`Qwen3-VL-32B NVFP4-AWQ`** (`fidelity_32b`) | `14.61 GiB` | **`15.19–22.44 GiB`** | `~17–22 GiB` | `1.000` (Reference) | `16 GB+` (`Ref2VA`, dialogue `<d>…</d>`, Japanese/CJK text); `unload_after_encode="auto"` eagerly unloads via `_AutoUnloadClipProxy` when `clip+VAE > VRAM` (e.g. `16 GB`) and defers to Stage-2 admission on `24 GB+` so CFG pos/neg shares one TE load without Stage-2 overlap |
| **`Plato's Key`: `Qwen3.5-9B + pk_lora_vision` (`int8` streaming)** | `~18 GB` disk + `0.59 GiB` key | **`8.55 GiB`** (text)<br>**`8.90 GiB`** (vision+text) | **`5.84 GiB`** | **`median_cos=0.953`** (`mean=0.932`) | **Best fidelity-per-VRAM replacement (`12–16 GB` GPUs)**: CPU-merges `128` TE + `110` Vision LoRA layers before INT8 streaming; E2E `pi-H3` verified (`15.82 GiB` Stage-2) |
| **`Plato's Key`: `Qwen3.5-9B + pk_lora_vision` (`bf16`)** | `~18 GB` + `0.59 GiB` | `14.82 GiB` (text) / `15.71 GiB` (vis) | `5.42 GiB` | `median_cos=0.953` (`mean=0.9319`) | `16–24 GB+` GPUs wanting faster 9B encode (`9.78s` vs `23.45s` INT8) |
| **`Plato's Key`: `Qwen3.5-2B + pk_lora_vision` (`bf16`)** | `4.3 GiB` + `0.29 GiB` | **`3.53–4.18 GiB`** | `3.16–6.18 GiB` | `median_cos=0.9397` (`mean=0.9174`) | Ultra-fast tight-RAM/VRAM Stage-1 (`0.79–2.62s`, `96` TE + `98` Vis LoRA layers); fits alongside `24 GB` DiT without eviction |
| **`Plato's Key`: `Qwen3-VL-2B` (`kamahara`)** | `4.2 GiB` + `42 MB` | **`2.47 GiB`** | `4.03 GiB` | `median_cos=0.8866` (`mean=0.8632`) | Pure zero-training ridge projection on `8–12 GB` GPUs |
| **`LTX-2.5 Gemma-4-12B INT8-ConvRot`** (Official) | `14.32 GiB` | **`14.48 GiB`** (`5060`) / `15.88 GiB` (`4090`) | **`13.66 GiB`** (`5060`) | Reference | Direct official weight from `Lightricks/LTX-2.5`; fits cleanly inside `16 GB` VRAM + `19 GiB` available RAM (`9.31s` encode on `5060`) |

---

## 3. Feature & Quantization Format Matrix

| Feature / Format | `sm_86` (Ampere 30xx) | `sm_89` (Ada 4090) | `sm_120/121` (Blackwell 50xx / Spark UMA) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`w3a8_int8` / `asym_w4a8_int8` / `w6a8_int8` + `SVDQuantBypassLinear`** | Supported (`kitchen >= 0.2.42`) | Supported | Supported (`cu130`) | Zero-repack dynamic `LoRA / LoCon / LoHa / LoKr / DoRA` + `fuse_svdquant_bypass_lora`; uses zero-copy `.t()` + fused `addmm_` with `<=16 MiB` per-stream workspace (`24G+` bare 20-step prefers native `int8_convrot` if resident) |
| **`int8_tensorwise` (`ConvRot`)** | Fast Native INT8 | Fast Native INT8 | Supported | Used by official INT8 H3, `TriPrism`, `Gemma-4-12B` LTX-2.5 TE |
| **`NVFP4` / `QAD-NVFP4` / `NVFP4A8`** | Fallback / Emulated | Emulated | **Native Blackwell FP4** | Verified on `5060 Ti 16G` (`FastH3-Omni QAD-NVFP4` `13.92 GiB`) and `Spark UMA` (`MAGI-2` / `H3`) |
| **`DenseStepCache` & `VaceHintStepCache`** | Supported (`cpu_offload=True`) | Supported | Supported | `1.19×` (`Wan2.2 VACE`) to `1.42×` (`H3` Stage-2); anti-aliased gate cloning |
| **`Dense SageFP8 Attention`** | Safe fallback to `exact_sdpa` (`unsupported_device_or_dtype`) | **Verified `0` fallbacks (`755/755`, `1.629×` E2E)** | **Verified `0` fallbacks (`5060 Ti 1.72×` / `Spark 1.425×` DiT)** | Uses `triton_sage_fp8_attn` on `cc >= (8, 9)` and falls back losslessly on `sm_86`; stacks cleanly with `StepCache` + `FastVAEDecode` |
| **`linear_2slot` Streaming (`BLOCK` / `SUBBLOCK` / `LINEAR_GROUP`)** | Supported (`22–48%` arena cut) | Supported | Bypassed on `uma_resident` | Allows heavy blocks on `8–16 GB` discrete cards without OOM |
| **`UlyssesSP` (`SP=2` / Multi-GPU `DP=2` / `PP=2`)** | Supported | **Verified (`4.36×` DP / `1.671×` SP)** | Supported | Physical 2-GPU NCCL `max_abs_diff=0.0` |
| **`Sol-Attn` / `SLA` / `VSA2` (`v0.9.0`)** | `Sol-Attn` verified (`3080 20G` harness) | `Sol-Attn` / `SLA` verified (`4090 D`) | `Sol-Attn` / `SLA` / `VSA2` verified (`5060 Ti cu130`) | `dense_blocks=(0,1)` & `cu128`/CPU fallback guards; sparse attention can alter composition and trajectories |
| **Community Adapters (`v0.9.0`)** | — | `CodecOPSD` (`296/296`), `Turbo` (`208/208`), `DWD`, `CharSwap` (`208/208`) | `CodecOPSD`, `DWD` verified | Skip unpruned `.adaln_proj.` keys when attaching `fl2v_turbo_8step_v1.2` / `DWD_Ultraframe` to pruned bases |

> See [HARDWARE_MATRIX.md](HARDWARE_MATRIX.md) for per-tier hardware breakdown (`10 GB` to `128 GB+ UMA`).

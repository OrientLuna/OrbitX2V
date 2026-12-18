# OrbitX2V `v0.6.0` Demo Showcase & Verification Archive

**English** | [简体中文](DEMO_ARCHIVE_zh.md)

All archived demo videos (`assets/demos/`) and keyframe contact-sheet grids (`assets/grids/`) below were generated on verified consumer (`10 GB`–`16 GB` discrete GPU) and workstation (`20 GB`–`48 GB` GPU) hardware and inspected frame-by-frame for visual and audio integrity. To keep the Git repository lean, post-`v0.4.0` model additions store lightweight JPEG contact sheets in `assets/grids/`, while standalone MP4 comparisons are hosted on public HuggingFace/ModelScope model cards and GitHub Release assets.

---

## 1. Demo Videos (`assets/demos/`, 9 core clips)

### A. `MiniMini-H3 v1.0` Dense Audio-Video (`FL2VA` / `Ref2VA` / `Regen2K`)

| File | Resolution / FPS | Frames / Audio | Size | Config & Verified Highlight |
| :--- | :---: | :---: | :---: | :--- |
| [`minimini_h3_fl2va_blacksmith_compare.mp4`](../assets/demos/minimini_h3_fl2va_blacksmith_compare.mp4) | Side-by-side (`1024×576` base) | `124f` + `32 kHz` AAC | `2.4 MiB` | **Official INT8 vs `MiniMini-H3-FL2VA v1.0`**: `12.12 GiB` full-block resident VRAM, `1.099×` motion ratio, `21.38 dB` PSNR with intact anvil sparks |
| [`minimini_h3_ref2va_speech_compare.mp4`](../assets/demos/minimini_h3_ref2va_speech_compare.mp4) | Side-by-side (`1024×576` base) | `124f` + `32 kHz` AAC | `1.4 MiB` | **Official INT8 vs `MiniMini-H3-Ref2VA v1.0`**: `11.52 GiB` resident 33B multimodal reference with clear spoken English & matching lip sync |
| [`minimini_h3_regen2k_hanzi_compare.mp4`](../assets/demos/minimini_h3_regen2k_hanzi_compare.mp4) | 3-way `1080p` comparison | `124f` / `3 steps` | `3.8 MiB` | **Regen2K Signage Schedule Comparison**: `creative t=0.909` vs `balanced t=0.500` vs `text_preserve t=0.300` preserving `居酒屋 / ラーメン / RAMEN` |

### B. LingBot-Video-MoE-30B-A3B (`832×480 @ 24fps`)

| File | Resolution / FPS | Frames / Duration | Size | Config & Verified Highlight |
| :--- | :---: | :---: | :---: | :--- |
| [`lingbot_5060ti_16g_3shot_lighthouse.mp4`](../assets/demos/lingbot_5060ti_16g_3shot_lighthouse.mp4) | `832×480 @ 24fps` | `219f` / `9.125s` | `2.59 MiB` | Physical `16 GB` discrete GPU 3-shot storytelling (*Lighting the Storm Lighthouse*: Extinguished → Fresnel Ignition → Beacon sweep); `14,038 MiB` NVML peak, `553.98 s`/shot amortized |
| [`arctic_73f_3way_vs_orig.mp4`](../assets/demos/arctic_73f_3way_vs_orig.mp4) | `1664×540 @ 24fps` | `73f` / `3.04s` | `1.23 MiB` | Legacy `v0.1.0`/`v0.2.0` Full-VRAM reference vs Lossless `16G` vs `v0.2.0` StepCache `16G` (`169.4s`) |
| [`lanterns_73f_vs_orig.mp4`](../assets/demos/lanterns_73f_vs_orig.mp4) | `1664×540 @ 24fps` | `73f` / `3.04s` | `3.02 MiB` | Legacy `v0.2.0` side-by-side dense/fast-motion lantern scene (`167.9s`, `14,592 MiB` NVML) |
| [`arctic_25f_12g_vs_orig.mp4`](../assets/demos/arctic_25f_12g_vs_orig.mp4) | `1664×540 @ 24fps` | `25f` / `1.04s` | `0.58 MiB` | Legacy `v0.2.0` `<12 GiB` consumer budget (`10,230 MiB` NVML peak, `SSIM 0.9682`) |

### C. MAGI-2-preview-114B NVFP4 (`896×512 @ 12.5fps` Audio+Video, `48 GB` Workstation GPU)

| File | Resolution / FPS | Frames / Duration | Audio | Size | Config & Verified Highlight |
| :--- | :---: | :---: | :---: | :---: | :--- |
| [`magi2_540p_single48g_3way_compare.mp4`](../assets/demos/magi2_540p_single48g_3way_compare.mp4) | `1920×366 @ 12.5fps` | `125f` / `10.00s` | `AAC` | `1.90 MiB` | **3-Way Single-GPU 48G Comparison**: `s1` Lossless (`55.4s/step`, `33.8G` RAM) vs `s2` StepCache (`29.8s/step`, `24.84 dB` PSNR) vs `s4` Pruned-60% + StepCache (`29.9s/step`, **`13.0G` RAM `-65%`**) |
| [`magi2_540p_dual48g_pp2_stepcache_50s.mp4`](../assets/demos/magi2_540p_dual48g_pp2_stepcache_50s.mp4) | `896×512 @ 12.5fps` | `125f` / `10.00s` | `AAC` | `7.68 MiB` | Dual-GPU `PP=2` + Overlapped CFG (`50` steps at **`23.01 s/step`**, **`2.41×` speedup**, `audio_rms=0.000921`) |

> Note: To keep the Git repository lean, individual uncombined single-GPU MP4s (`s1` / `s2` / `s3` / `s4` / `lingbot_5060ti_16g_arctic_73f` / uncropped single `MiniMini-H3` clips) are summarized via comparison videos inside Git (`assets/demos/`), while standalone clips are hosted in the HuggingFace model repos and GitHub Release assets for `v0.4.0`.

---

## 2. Keyframe Contact Sheets (`assets/grids/`) &amp; Looping Previews (`assets/gifs/`)

- **`v0.7.0` Last Train Conductor Continuations &amp; `SageFP8 + StepCache + FastVAE` Stack (`RTX 5060 Ti · 16 GB`)**:
  - `assets/gifs/`: [`v070_scene_d_dawn_bridge.gif`](../assets/gifs/v070_scene_d_dawn_bridge.gif) (`MiniMini-H3-FL2VA NVFP4`, `832×480 × 124f`, `161.28 s` / **`1.72×`**, `28.42 dB` PSNR), [`v070_scene_e_sunrise_terminal.gif`](../assets/gifs/v070_scene_e_sunrise_terminal.gif) (`MiniMini-H3-Ref2VA NVFP4` English dialogue A+V, `166.07 s` / **`1.67×`**, `6 audio_vetoes`, `RMS 0.1442`)
  - `assets/grids/`: [`v070_scene_d_base.jpg`](../assets/grids/v070_scene_d_base.jpg) vs [`v070_scene_d_v070.jpg`](../assets/grids/v070_scene_d_v070.jpg) (`28.42 dB` PSNR), [`v070_scene_e_base.jpg`](../assets/grids/v070_scene_e_base.jpg) vs [`v070_scene_e_v070.jpg`](../assets/grids/v070_scene_e_v070.jpg)
- **`v0.6.1` Animated Previews &amp; Per-Column Verification Panels**:
  - `assets/gifs/`: [`v061_h3_nvfp4_base.gif`](../assets/gifs/v061_h3_nvfp4_base.gif), [`v061_h3_nvfp4_2lora.gif`](../assets/gifs/v061_h3_nvfp4_2lora.gif), [`v061_ltx25_16g_1536p.gif`](../assets/gifs/v061_ltx25_16g_1536p.gif), [`v061_h3_blacksmith_16g.gif`](../assets/gifs/v061_h3_blacksmith_16g.gif)
  - `assets/grids/` (`v061_vae_*` / `v061_lora_*` per-column panels + strips): [`v061_vae_fp16.jpg`](../assets/grids/v061_vae_fp16.jpg), [`v061_vae_fast24l.jpg`](../assets/grids/v061_vae_fast24l.jpg), [`v061_vae_int8.jpg`](../assets/grids/v061_vae_int8.jpg), [`v061_lora_0.jpg`](../assets/grids/v061_lora_0.jpg), [`v061_lora_1.jpg`](../assets/grids/v061_lora_1.jpg), [`v061_lora_2.jpg`](../assets/grids/v061_lora_2.jpg), [`v061_fast_vae_decode_compare.jpg`](../assets/grids/v061_fast_vae_decode_compare.jpg), [`v061_multilora_nvfp4_zero_repack.jpg`](../assets/grids/v061_multilora_nvfp4_zero_repack.jpg)
- **`v0.6.0` Lightweight Additions (videos on public model cards / Release assets)**:
  - [`minimini_h3_nvfp4_2shot_strip.jpg`](../assets/grids/minimini_h3_nvfp4_2shot_strip.jpg) (`153 KB`) — Blackwell native NVFP4 FL2VA 2-Shot vs Official INT8-ConvRot (`12.00–12.27 GiB` on `16 GB` RTX 5060 Ti; [HF `OrientLuna/MiniMini-H3-NVFP4`](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4))
  - [`ltx25_22b_16g_1024p_strip.jpg`](../assets/grids/ltx25_22b_16g_1024p_strip.jpg) (`171 KB`) — `LTX-2.5 22B` 2-stage `x2` (`1536×896`) on `16 GB` RTX 5060 Ti (`keep=22/48`, `12G*` budget)
  - [`hunyuan15_720p_i2v_stream16g_strip.jpg`](../assets/grids/hunyuan15_720p_i2v_stream16g_strip.jpg) (`82 KB`) — `HunyuanVideo 1.5 FP8` `1280×720 × 25f` I2V streamed under `16G`
  - [`wan22_a14b_t2v_stream16g_strip.jpg`](../assets/grids/wan22_a14b_t2v_stream16g_strip.jpg) (`56 KB`) — `Wan2.2 A14B FP8` `832×480 × 21f` T2V dual-expert streamed under `16G`
- **`MiniMini-H3 v1.0`**:
  - [`minimini_h3_fl2va_blacksmith_strip.jpg`](../assets/grids/minimini_h3_fl2va_blacksmith_strip.jpg) (`368 KB`) — Blacksmith forge comparison (`FL2VA v1.0` vs Official INT8)
  - [`minimini_h3_ref2va_speech_strip.jpg`](../assets/grids/minimini_h3_ref2va_speech_strip.jpg) (`205 KB`) — Multi-image dialogue comparison (`Ref2VA v1.0` vs Official INT8)
  - [`minimini_h3_regen2k_hanzi_strip.jpg`](../assets/grids/minimini_h3_regen2k_hanzi_strip.jpg) (`813 KB`) — 2× zoomed CJK/English signage crop (`creative` vs `balanced` vs `text_preserve`)
- **LingBot-30B**:
  - [`lingbot_5060ti_16g_3shot_storyboard.jpg`](../assets/grids/lingbot_5060ti_16g_3shot_storyboard.jpg) (`159 KB`) — 3-shot Lighthouse storyboards on physical `16 GB` discrete GPU
  - [`arctic_73f_lossless_16g_vs_orig.png`](../assets/grids/arctic_73f_lossless_16g_vs_orig.png) (`882 KB`) · [`lanterns_73f_fastcache_16g_vs_orig.png`](../assets/grids/lanterns_73f_fastcache_16g_vs_orig.png) (`1.7 MiB`) · [`arctic_25f_lossless_12g_vs_orig.png`](../assets/grids/arctic_25f_lossless_12g_vs_orig.png) (`1.1 MiB`)
- **MAGI-2-114B**:
  - [`magi2_540p_single48g_stepcache_30s.jpg`](../assets/grids/magi2_540p_single48g_stepcache_30s.jpg) (`543 KB`) — Single-GPU 48G (`30` steps, `29.84 s/step`, `24.84 dB` PSNR / `0.9890` Cosine)
  - [`magi2_540p_dual48g_pp2_stepcache_50s.jpg`](../assets/grids/magi2_540p_dual48g_pp2_stepcache_50s.jpg) (`504 KB`) — Dual-GPU `PP=2` (`50` steps, `23.01 s/step`, `2.41×` speedup)

---

## 3. Excluded Artifacts (Quality Gate Policy)
Per release quality standards, two exploratory outputs are intentionally excluded from `assets/`:
- **`d2_pp2_720p_refined.mp4`** (`1280×720`): Downscaling the `1080p` Stage-2 Refiner introduces mild high-contrast edge haloing on fast motion.
- **`s5_gpu0_540p_30s_tier1only_sc008.mp4`** (`tier1-only`, `0 GiB` Host RAM): Cuts cold load to `14.81 s`, but exhibits pixel/pose drift (`17.19 dB` PSNR vs `s1` lossless). Preserved in raw benchmark JSON (`benchmarks/v0.3.0_baselines.json`) for transparency only.

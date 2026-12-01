# OrbitX2V `v0.3.0` Demo Showcase & Verification Archive

All archived demo videos (`assets/demos/`) and keyframe contact-sheet grids (`assets/grids/`) below were generated on verified consumer (`RTX 5060 Ti 16GB`) and workstation (`RTX 4090 48GB`) hardware and inspected frame-by-frame for visual integrity.

---

## 1. Demo Videos (`assets/demos/`, 6 core clips)

### A. LingBot-Video-MoE-30B-A3B (`832×480 @ 24fps`)

| File | Resolution / FPS | Frames / Duration | Size | Config & Verified Highlight |
| :--- | :---: | :---: | :---: | :--- |
| [`lingbot_5060ti_16g_3shot_lighthouse.mp4`](../assets/demos/lingbot_5060ti_16g_3shot_lighthouse.mp4) | `832×480 @ 24fps` | `219f` / `9.125s` | `2.59 MiB` | Real `RTX 5060 Ti 16GB` 3-shot storytelling (*Lighting the Storm Lighthouse*: Extinguished → Fresnel Ignition → Beacon sweep); `14,038 MiB` NVML peak, `553.98 s`/shot amortized |
| [`arctic_73f_3way_vs_orig.mp4`](../assets/demos/arctic_73f_3way_vs_orig.mp4) | `1664×540 @ 24fps` | `73f` / `3.04s` | `1.23 MiB` | Legacy `v0.1.0`/`v0.2.0` Full-VRAM reference vs Lossless `16G` vs `v0.2.0` StepCache `16G` (`169.4s`) |
| [`lanterns_73f_vs_orig.mp4`](../assets/demos/lanterns_73f_vs_orig.mp4) | `1664×540 @ 24fps` | `73f` / `3.04s` | `3.02 MiB` | Legacy `v0.2.0` side-by-side dense/fast-motion lantern scene (`167.9s`, `14,592 MiB` NVML) |
| [`arctic_25f_12g_vs_orig.mp4`](../assets/demos/arctic_25f_12g_vs_orig.mp4) | `1664×540 @ 24fps` | `25f` / `1.04s` | `0.58 MiB` | Legacy `v0.2.0` `<12 GiB` consumer budget (`10,230 MiB` NVML peak, `SSIM 0.9682`) |

### B. MAGI-2-preview-114B NVFP4 (`896×512 @ 12.5fps` Audio+Video, `RTX 4090 48GB`)

| File | Resolution / FPS | Frames / Duration | Audio | Size | Config & Verified Highlight |
| :--- | :---: | :---: | :---: | :---: | :--- |
| [`magi2_540p_single48g_3way_compare.mp4`](../assets/demos/magi2_540p_single48g_3way_compare.mp4) | `1920×366 @ 12.5fps` | `125f` / `10.00s` | `AAC` | `1.90 MiB` | **3-Way Single-GPU 48G Comparison**: `s1` Lossless (`55.4s/step`, `33.8G` RAM) vs `s2` StepCache (`29.8s/step`, `24.84 dB` PSNR) vs `s4` Pruned-60% + StepCache (`29.9s/step`, **`13.0G` RAM `-65%`**) |
| [`magi2_540p_dual48g_pp2_stepcache_50s.mp4`](../assets/demos/magi2_540p_dual48g_pp2_stepcache_50s.mp4) | `896×512 @ 12.5fps` | `125f` / `10.00s` | `AAC` | `7.68 MiB` | Dual-GPU `PP=2` + Overlapped CFG (`50` steps at **`23.01 s/step`**, **`2.41×` speedup**, `audio_rms=0.000921`) |

> Note: To keep the Git repository lean (`~12 MiB` new assets for `v0.3.0`), individual standalone single-GPU MP4s (`s1` / `s2` / `s3` / `s4` / `lingbot_5060ti_16g_arctic_73f`) are consolidated into `magi2_540p_single48g_3way_compare.mp4` inside Git, while full standalone MP4 files can be uploaded as **GitHub Release assets** on the `v0.3.0` tag.

---

## 2. Keyframe Contact Sheets (`assets/grids/`, 6 sheets)

- **LingBot-30B**:
  - [`lingbot_5060ti_16g_3shot_storyboard.jpg`](../assets/grids/lingbot_5060ti_16g_3shot_storyboard.jpg) (`159 KB`) — 3-shot Lighthouse storyboards on real `RTX 5060 Ti 16GB`
  - [`arctic_73f_lossless_16g_vs_orig.png`](../assets/grids/arctic_73f_lossless_16g_vs_orig.png) (`882 KB`) · [`lanterns_73f_fastcache_16g_vs_orig.png`](../assets/grids/lanterns_73f_fastcache_16g_vs_orig.png) (`1.7 MiB`) · [`arctic_25f_lossless_12g_vs_orig.png`](../assets/grids/arctic_25f_lossless_12g_vs_orig.png) (`1.1 MiB`)
- **MAGI-2-114B**:
  - [`magi2_540p_single48g_stepcache_30s.jpg`](../assets/grids/magi2_540p_single48g_stepcache_30s.jpg) (`543 KB`) — Single-GPU 48G (`30` steps, `29.84 s/step`, `24.84 dB` PSNR / `0.9890` Cosine)
  - [`magi2_540p_dual48g_pp2_stepcache_50s.jpg`](../assets/grids/magi2_540p_dual48g_pp2_stepcache_50s.jpg) (`504 KB`) — Dual-GPU `PP=2` (`50` steps, `23.01 s/step`, `2.41×` speedup)

---

## 3. Excluded Artifacts (Quality Gate Policy)
Per release quality standards, two exploratory outputs are intentionally excluded from `assets/`:
- **`d2_pp2_720p_refined.mp4`** (`1280×720`): Downscaling the `1080p` Stage-2 Refiner introduces mild high-contrast edge haloing on fast motion.
- **`s5_gpu0_540p_30s_tier1only_sc008.mp4`** (`tier1-only`, `0 GiB` Host RAM): Cuts cold load to `14.81 s`, but exhibits pixel/pose drift (`17.19 dB` PSNR vs `s1` lossless). Preserved in raw benchmark JSON (`benchmarks/v0.3.0_baselines.json`) for transparency only.

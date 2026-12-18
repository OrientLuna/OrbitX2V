# OrbitX2V `v0.6.0` 演示素材与校验归档

[English](DEMO_ARCHIVE.md) | **简体中文**

本归档中的全部对比视频（`assets/demos/`）与关键帧预览图（`assets/grids/`）均在消费级显卡（`10 GB`–`16 GB` 独显）与工作站（`20 GB`–`48 GB` 显存显卡）实机生成并经逐帧与音频人工检查。为控制 Git 仓库体积，`v0.4.0` 之后新增模型仅保留轻量 JPG 关键帧拼图于 `assets/grids/`，完整独立对比 MP4 托管在公开 HuggingFace / ModelScope 模型卡与 GitHub Release 附件中。

---

## 1. 演示视频（`assets/demos/`，共 9 条）

### A. `MiniMini-H3 v1.0` 稠密音视频系列（`FL2VA` / `Ref2VA` / `Regen2K`）

| 文件 | 分辨率 / 规格 | 帧数与音频 | 体积 | 实测配置与看点 |
| :--- | :---: | :---: | :---: | :--- |
| [`minimini_h3_fl2va_blacksmith_compare.mp4`](../assets/demos/minimini_h3_fl2va_blacksmith_compare.mp4) | 并排对比（基准 `1024×576`） | `124f` + `32 kHz` AAC | `2.4 MiB` | **原版 INT8 vs `MiniMini-H3-FL2VA v1.0`**：全块常驻 `12.12 GiB` 显存，动作比 `1.099×`，`21.38 dB` PSNR，打铁锤击与火星飞溅完整保留 |
| [`minimini_h3_ref2va_speech_compare.mp4`](../assets/demos/minimini_h3_ref2va_speech_compare.mp4) | 并排对比（基准 `1024×576`） | `124f` + `32 kHz` AAC | `1.4 MiB` | **原版 INT8 vs `MiniMini-H3-Ref2VA v1.0`**：`11.52 GiB` 常驻运行 33B 多图参考，英文对话清晰且口型匹配 |
| [`minimini_h3_regen2k_hanzi_compare.mp4`](../assets/demos/minimini_h3_regen2k_hanzi_compare.mp4) | 三路 `1080p` 对比 | `124f` / `3 步` | `3.8 MiB` | **Regen2K 调度对比**：`creative t=0.909` vs `balanced t=0.500` vs `text_preserve t=0.300`，清晰保留 `居酒屋 / ラーメン / RAMEN` |

### B. `LingBot-Video-MoE-30B-A3B`（`832×480 @ 24fps`）

| 文件 | 分辨率 / 帧率 | 帧数 / 时长 | 体积 | 实测配置与看点 |
| :--- | :---: | :---: | :---: | :--- |
| [`lingbot_5060ti_16g_3shot_lighthouse.mp4`](../assets/demos/lingbot_5060ti_16g_3shot_lighthouse.mp4) | `832×480 @ 24fps` | `219f` / `9.125s` | `2.59 MiB` | 物理 `16 GB` 独显连续 3 镜头（熄灯 → 菲涅尔点亮 → 扫描海面）；`14,038 MiB` NVML，均摊 `553.98 s`/镜头 |
| [`arctic_73f_3way_vs_orig.mp4`](../assets/demos/arctic_73f_3way_vs_orig.mp4) | `1664×540 @ 24fps` | `73f` / `3.04s` | `1.23 MiB` | 全显存原版 vs `16G` 无损 vs `StepCache 16G` 三路对比 |
| [`lanterns_73f_vs_orig.mp4`](../assets/demos/lanterns_73f_vs_orig.mp4) | `1664×540 @ 24fps` | `73f` / `3.04s` | `3.02 MiB` | 高动态花灯密集运动对比 |
| [`arctic_25f_12g_vs_orig.mp4`](../assets/demos/arctic_25f_12g_vs_orig.mp4) | `1664×540 @ 24fps` | `25f` / `1.04s` | `0.58 MiB` | `<12 GiB` 消费级显存预算对比（`10,230 MiB` NVML，`SSIM 0.9682`） |

### C. `MAGI-2-preview-114B NVFP4`（`896×512 @ 12.5fps` 音画一体，`48 GB` 工作站显卡）

| 文件 | 分辨率 / 帧率 | 帧数与音频 | 体积 | 实测配置与看点 |
| :--- | :---: | :---: | :---: | :--- |
| [`magi2_540p_single48g_3way_compare.mp4`](../assets/demos/magi2_540p_single48g_3way_compare.mp4) | `1920×366 @ 12.5fps` | `125f` + `AAC` | `1.90 MiB` | **单卡 48G 三路对比**：`s1` 无损（`55.4s/step`）vs `s2` StepCache（`29.8s/step`，`24.84 dB`）vs `s4` 裁剪 60%（`29.9s/step`，`13.0G` RAM） |
| [`magi2_540p_dual48g_pp2_stepcache_50s.mp4`](../assets/demos/magi2_540p_dual48g_pp2_stepcache_50s.mp4) | `896×512 @ 12.5fps` | `125f` + `AAC` | `7.68 MiB` | 双卡 `PP=2` + 重叠 CFG（`50` 步 `23.01 s/step`，`2.41×` 提速） |

> 注：为控制 Git 仓库体积，单条未拼接成片的原始独立 MP4 分别存放在对应 HuggingFace / ModelScope 模型仓与 `v0.4.0` GitHub Release 附件中。

---

## 2. 关键帧对比拼图（`assets/grids/`）与循环动图（`assets/gifs/`）

- **`v0.7.0` 末班车列车员后续剧情与 `SageFP8 + StepCache + FastVAE` 实测（`RTX 5060 Ti · 16 GB`）**：
  - `assets/gifs/`：[`v070_scene_d_dawn_bridge.gif`](../assets/gifs/v070_scene_d_dawn_bridge.gif)（`MiniMini-H3-FL2VA NVFP4`，`832×480 × 124 帧`，`161.28 s` / **`1.72×`**，`28.42 dB` PSNR）、[`v070_scene_e_sunrise_terminal.gif`](../assets/gifs/v070_scene_e_sunrise_terminal.gif)（`MiniMini-H3-Ref2VA NVFP4` 英文对话音画，`166.07 s` / **`1.67×`**，`6` 次音频否决，`RMS 0.1442`）
  - `assets/grids/`：[`v070_scene_d_base.jpg`](../assets/grids/v070_scene_d_base.jpg) vs [`v070_scene_d_v070.jpg`](../assets/grids/v070_scene_d_v070.jpg)（`28.42 dB` PSNR）、[`v070_scene_e_base.jpg`](../assets/grids/v070_scene_e_base.jpg) vs [`v070_scene_e_v070.jpg`](../assets/grids/v070_scene_e_v070.jpg)
- **`v0.6.1` 动态循环展示与分栏对照图**：
  - `assets/gifs/`：[`v061_h3_nvfp4_base.gif`](../assets/gifs/v061_h3_nvfp4_base.gif)、[`v061_h3_nvfp4_2lora.gif`](../assets/gifs/v061_h3_nvfp4_2lora.gif)、[`v061_ltx25_16g_1536p.gif`](../assets/gifs/v061_ltx25_16g_1536p.gif)、[`v061_h3_blacksmith_16g.gif`](../assets/gifs/v061_h3_blacksmith_16g.gif)
  - `assets/grids/`（分栏图 + 拼接条）：[`v061_vae_fp16.jpg`](../assets/grids/v061_vae_fp16.jpg)、[`v061_vae_fast24l.jpg`](../assets/grids/v061_vae_fast24l.jpg)、[`v061_vae_int8.jpg`](../assets/grids/v061_vae_int8.jpg)、[`v061_lora_0.jpg`](../assets/grids/v061_lora_0.jpg)、[`v061_lora_1.jpg`](../assets/grids/v061_lora_1.jpg)、[`v061_lora_2.jpg`](../assets/grids/v061_lora_2.jpg)、[`v061_fast_vae_decode_compare.jpg`](../assets/grids/v061_fast_vae_decode_compare.jpg)、[`v061_multilora_nvfp4_zero_repack.jpg`](../assets/grids/v061_multilora_nvfp4_zero_repack.jpg)
- **`v0.6.0` 新增轻量拼图（完整 MP4 见公开模型卡 / Release 附件）**：
  - [`minimini_h3_nvfp4_2shot_strip.jpg`](../assets/grids/minimini_h3_nvfp4_2shot_strip.jpg)（`153 KB`）— Blackwell 原生 NVFP4 双镜头对比原版 INT8-ConvRot（`16 GB` RTX 5060 Ti 上 `12.00–12.27 GiB`；[HF `OrientLuna/MiniMini-H3-NVFP4`](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4)）
  - [`ltx25_22b_16g_1024p_strip.jpg`](../assets/grids/ltx25_22b_16g_1024p_strip.jpg)（`171 KB`）— `LTX-2.5 22B` 两阶段 `x2`（`1536×896`）于物理 `16 GB` RTX 5060 Ti（`keep=22/48`、`12G*` 预算）
  - [`hunyuan15_720p_i2v_stream16g_strip.jpg`](../assets/grids/hunyuan15_720p_i2v_stream16g_strip.jpg)（`82 KB`）— `HunyuanVideo 1.5 FP8` `1280×720 × 25f` 图生视频 `16G` 流式生成
  - [`wan22_a14b_t2v_stream16g_strip.jpg`](../assets/grids/wan22_a14b_t2v_stream16g_strip.jpg)（`56 KB`）— `Wan2.2 A14B FP8` `832×480 × 21f` 文生双专家 `16G` 流式生成
- **`MiniMini-H3 v1.0`**：
  - [`minimini_h3_fl2va_blacksmith_strip.jpg`](../assets/grids/minimini_h3_fl2va_blacksmith_strip.jpg)（`368 KB`）— 打铁场景（`FL2VA v1.0` vs 原版 INT8）
  - [`minimini_h3_ref2va_speech_strip.jpg`](../assets/grids/minimini_h3_ref2va_speech_strip.jpg)（`205 KB`）— 多图人声参考对比（`Ref2VA v1.0` vs 原版 INT8）
  - [`minimini_h3_regen2k_hanzi_strip.jpg`](../assets/grids/minimini_h3_regen2k_hanzi_strip.jpg)（`813 KB`）— 2× 放大中日英招牌对比（`creative` vs `balanced` vs `text_preserve`）
- **`LingBot-30B`**：
  - [`lingbot_5060ti_16g_3shot_storyboard.jpg`](../assets/grids/lingbot_5060ti_16g_3shot_storyboard.jpg)（`159 KB`）
  - [`arctic_73f_lossless_16g_vs_orig.png`](../assets/grids/arctic_73f_lossless_16g_vs_orig.png) · [`lanterns_73f_fastcache_16g_vs_orig.png`](../assets/grids/lanterns_73f_fastcache_16g_vs_orig.png) · [`arctic_25f_lossless_12g_vs_orig.png`](../assets/grids/arctic_25f_lossless_12g_vs_orig.png)
- **`MAGI-2-114B`**：
  - [`magi2_540p_single48g_stepcache_30s.jpg`](../assets/grids/magi2_540p_single48g_stepcache_30s.jpg) · [`magi2_540p_dual48g_pp2_stepcache_50s.jpg`](../assets/grids/magi2_540p_dual48g_pp2_stepcache_50s.jpg)

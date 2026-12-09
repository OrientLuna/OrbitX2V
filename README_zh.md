# OrbitX2V (`orbit-x2v`) · `v0.4.3`

[English](README.md) | **简体中文**

> 面向消费级显卡、工作站、大容量统一内存及多卡环境的视频与音视频扩散推理引擎。

- **开箱即用的显存/内存自适应**：内置硬件探针（`orbit-x2v probe`）与权重头扫描，按实时可用显存、宿主内存与硬盘类型自动匹配常驻、流式卸载、三阶段释放或多卡方案，权重命名完全解耦。
- **低显存极限压缩与加速**：覆盖联合定制 `MiniMini-H3`、`LingBot-30B` 与 `MAGI-2-114B`，在 `8–16 GB` 消费级独显上低至 `~5–15 GiB` 显存完成高清音视频出片；`SageFP8 + StepCache + Fast 24L VAE` 在 `16 GB` 显卡达成 `1.61×` 端到端提速，在 `128 GB` 统一内存实现 `1.84×` 加速。
- **跨生态标准演进**：已接入 `CUDA` / `ROCm` / `MPS` / `CPU` 硬件探测与统一规划契约，支持 `312/312` 动态 LoRA 与 ComfyUI 无缝联动。`v0.4.3` 详细更新内容见 [`docs/RELEASE_NOTES_v0.4.3_zh.md`](docs/RELEASE_NOTES_v0.4.3_zh.md) 与 [`CHANGELOG.md`](CHANGELOG.md)。

---

## 支持的模型列表

OrbitX2V 按权重结构签名与元数据自动识别模型族（兼容任意重命名的第三方微调与 LoRA）：

| 架构家族 | 代表权重与兼容范围 | 支持任务 | 使用方式 |
| :--- | :--- | :--- | :--- |
| **`MiniMax-H3` 系列** *(稠密音视频与图像)* | **引擎联合定制**（HF + 魔搭）：**`MiniMini-H3-FL2VA`**、**`MiniMini-H3-Ref2VA`**、**`MiniMini-H3-Regen2K`**（实机全流程已验）<br>**官方与社区生态**：官方 `MiniMax-H3`（`FL2VA` / `Ref2VA` INT8，实机已验）、`MiniMax-H3-Image` / `P-H3`、`H3-VAE-MT`、`Qwen3.5-9B TE-PK`、`Open-H3-Regenerate-2K`、`Turbo-Fusion` LoRA（实机已验）；社区 `INT8 ConvRot` / `16G-HiFi` / `Sulphur` W4A8 *(已完成结构探测与加载守卫，完整出片需配套量化算子)* | 文生 / 图生 / 首尾帧、多图/音视频参考、图像与 P-H3 生成（`--task image`）、`1080p`/`2K` 精修（`--regen-profile`）、32 kHz 立体声 | `orbit-x2v dense`<br>[`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VLoadH3UNET`) |
| **`LingBot-Video-MoE` 系列** *(稀疏视频 MoE)* | `WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static` 及同架构微调 / 合并 LoRA | 文生视频与连续 3 镜头生成（`832×480`，最长 `219` 帧） | `orbit-x2v run`<br>[`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VLingBotLoader`) |
| **`MAGI-2` 系列** *(音视频 MoE)* | `MAGI-2-preview`（`NVFP4`）及同架构音视频 MoE | 单卡 / 双卡 `540p` 音画同步（`125` 帧 + 44.1 kHz 音频） | `orbit-x2v magi2-plan`<br>[`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VMagi2Planner`) |
| **`Wan2.2` / `GenericDiT`** *(实验性与第三方)* | 高/低噪声双专家（`configs/wan22_a14b_*.json`）与通用 DiT 兜底识别 | 时间步边界双专家切换与第三方 DiT 显存规划 | Python API（`Wan22DualExpertAdapter`）与 `orbit-x2v probe` |

---

## 支持的硬件类型

| 硬件类型 | 适用模型 | 典型表现与说明 |
| :--- | :--- | :--- |
| **消费级独显（`8–16 GB` 显存 + `16–32 GB` 内存）** | `MiniMini-H3`（`FL2VA` / `Ref2VA` / `Regen2K`）、`LingBot-30B` | `16 GB` 显卡 `576p` 提速 **`1.61×`（`150.6 s`）**，`1080p` Stage-2 峰值 **`12.68 GiB`**；可流式向下兼容 **`8 GB` 显存 / `16 GB` 内存** |
| **桌面工作站（`24–48 GB+` 显存，单卡 / 多卡）** | 官方 `MiniMax-H3`、`MiniMini-H3`、`LingBot-30B`、`MAGI-2-114B` | `24 GB` 跑官方 `19.5G INT8`（`180.3 s`）；`48 GB` 全常驻 `MiniMini-H3` 单卡 `80.1 s/条`、双卡 `DP=2` **`89.64 videos/hr`（`4.36×`）**；`48 GB` `MAGI-2` 双卡 `23.0 s/step` |
| **大容量统一内存（`128 GB+` UMA）** | `MiniMax-H3` / `MiniMini-H3`（含无分块原生 `2K`）、`LingBot-30B` | 自动全常驻零重载（热态 Stage-1 `49×`、`576p` **`1.84×`** / ComfyUI DynamicVRAM **`276.95 s`**）；`LingBot-30B` `6,144` 专家零 Swap 常驻（`204.2 s`） |
| **异构多卡 / 多机协同** | `MiniMini-H3` / 官方 `MiniMax-H3` / 跨机解码编码 | 自动选择跨卡 Stage-Split（副卡 VAE、主卡 DiT）或按算力加权流水线，避免拖尾；支持跨机 HTTP 二进制直连 RPC |

完整实测数据与显存分档预设见 [`docs/HARDWARE_MATRIX_zh.md`](docs/HARDWARE_MATRIX_zh.md)（[English](docs/HARDWARE_MATRIX.md)）。

---

## 快速上手

```bash
# 1. 安装核心引擎（Ref2VA 的 w3a8_int8 需配套支持 w3a8_int8 的 ComfyUI 与 comfy-kitchen>=0.2.42）
pip install -e ".[dense]"
# 如需运行 LingBot-30B，请补充安装 sdnq：
# pip install -e ".[lingbot]" && pip install git+https://github.com/Disty0/sdnq.git

# 2. 硬件与模型探测 / 运行自检
orbit-x2v probe --human
orbit-x2v probe --scan-dir /path/to/models/minimax-h3 --human
orbit-x2v probe --backend cpu --run-tests --human

# 3. 运行 MiniMini-H3 / MiniMax-H3（>=32G 显卡可加 --resident --sage-fp8 --step-cache-thresh 0.08 加速）
orbit-x2v dense \
  --preset configs/minimini_h3_fl2va_svdq_16g.json \
  --models-dir /path/to/models/minimax-h3 \
  --comfyui-root /path/to/ComfyUI \
  --first-frame keyframe.png \
  --prompt "Steady medium cinematic shot inside a dimly lit blacksmith forge." \
  --output outputs/fl2va_out.mp4

# 3.1 H3-Image / P-H3 生图（需图像后缀如 .png；可显式指定 --clip-path 与 --video-vae-path）
# orbit-x2v dense --unet minimax_h3_image.safetensors --task image --clip-path qwen35_9b_te_pk.safetensors --video-vae-path minimax_h3_image_vae_fp16.safetensors --ref-image ref.png --prompt "..." --output outputs/h3_image.png
# orbit-x2v dense --unet p_h3_image.safetensors --task image --is-ph3 --clip-path qwen3vl_4b_ph3_image_te.safetensors --video-vae-path p_h3_image_vae_fp16.safetensors --ref-image ref.png --prompt "..." --output outputs/ph3_image.png

# 3.2 Ref2VA 多图/音频参考、外挂 H3-VAE-MT 与 Regen2K 精修档位
# orbit-x2v dense --preset configs/minimini_h3_ref2va_svdq_16g.json --models-dir /path/to/models/minimax-h3 --comfyui-root /path/to/ComfyUI --ref-image char.png --ref-image scene.png --prompt "<Picture 1> enters <Picture 2>..." --output outputs/ref2va_out.mp4
# orbit-x2v dense --preset configs/minimini_h3_regen2k_svdq_16g.json --regen-profile balanced --prompt "..." --output outputs/regen2k_out.mp4

# 4. 运行 LingBot-Video-MoE（CLI 采用三阶段严格释放；适合 20–32 GiB 紧内存）
orbit-x2v run --preset configs/lingbot_fastcache_16g.json --prompt-file prompt.json --output outputs/lingbot_out.mp4

# 5. 查看全部预设与规划工具
orbit-x2v info
orbit-x2v magi2-plan --paradigm single --vram-budget-gb 44 --activation-reserve-gb 12.0
orbit-x2v topology --profile unified_128g_uma --workload h3_576p
```

ComfyUI 画布节点与工作流请安装：[`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)。

---

## 效果演示

| 模型与场景 | 预览图 | 对比视频与亮点 |
| :--- | :---: | :--- |
| **`MiniMini-H3-FL2VA`**（`1024×576 × 124f` 音画，`<16G`） | ![MiniMini-H3-FL2VA 打铁场景](assets/grids/minimini_h3_fl2va_blacksmith_strip.jpg) | [FL2VA vs 原版对比 MP4](assets/demos/minimini_h3_fl2va_blacksmith_compare.mp4)（`2.4 MB`）— `12.1 GiB` 显存保真锤击与火星飞溅 |
| **`MiniMini-H3-Ref2VA`**（`1024×576 × 124f` 多图参考人声） | ![MiniMini-H3-Ref2VA 多图人声](assets/grids/minimini_h3_ref2va_speech_strip.jpg) | [Ref2VA vs 原版对比 MP4](assets/demos/minimini_h3_ref2va_speech_compare.mp4)（`1.4 MB`）— `11.5 GiB` 显存运行 33B 多图音画参考 |
| **`MiniMini-H3-Regen2K`**（`1080p` 汉字招牌保真精修） | ![MiniMini-H3-Regen2K 汉字对比](assets/grids/minimini_h3_regen2k_hanzi_strip.jpg) | [Regen2K 三档调度对比 MP4](assets/demos/minimini_h3_regen2k_hanzi_compare.mp4)（`3.8 MB`）— 清晰保留 `居酒屋 / ラーメン / RAMEN` |
| **`LingBot-30B`**（`16 GB` 显存 + 零 Swap 紧内存，3 镜头） | ![LingBot 3 镜头灯塔](assets/grids/lingbot_5060ti_16g_3shot_storyboard.jpg) | [3 镜头灯塔 MP4](assets/demos/lingbot_5060ti_16g_3shot_lighthouse.mp4)（`2.6 MB`）· [Arctic 73f](assets/demos/arctic_73f_3way_vs_orig.mp4) · [Arctic 25f](assets/demos/arctic_25f_12g_vs_orig.mp4) |
| **`MAGI-2-114B`**（`单卡 / 双卡 48 GB` 显存，`540p` 音画） | ![MAGI-2 双卡 PP=2 网格](assets/grids/magi2_540p_dual48g_pp2_stepcache_50s.jpg) | [单卡 48G 三路对比 MP4](assets/demos/magi2_540p_single48g_3way_compare.mp4) · [双卡 PP=2 StepCache MP4](assets/demos/magi2_540p_dual48g_pp2_stepcache_50s.mp4) |

完整演示归档见 [`docs/DEMO_ARCHIVE_zh.md`](docs/DEMO_ARCHIVE_zh.md)（[English](docs/DEMO_ARCHIVE.md)）。

---

## 技术文档与开源协议

- [`docs/HARDWARE_MATRIX_zh.md`](docs/HARDWARE_MATRIX_zh.md)（[EN](docs/HARDWARE_MATRIX.md)）— 硬件支持列表与实测性能矩阵
- [`docs/ARCHITECTURE_zh.md`](docs/ARCHITECTURE_zh.md)（[EN](docs/ARCHITECTURE.md)）— 引擎架构、插件机制与执行范式设计
- [`docs/RELEASE_NOTES_v0.4.3_zh.md`](docs/RELEASE_NOTES_v0.4.3_zh.md)（[EN](docs/RELEASE_NOTES_v0.4.3.md)）· [`docs/RELEASE_NOTES_v0.4.0_zh.md`](docs/RELEASE_NOTES_v0.4.0_zh.md) · [`CHANGELOG.md`](CHANGELOG.md) — 发布说明与更新日志
- [`docs/FRAMEWORK_COMPARISON.md`](docs/FRAMEWORK_COMPARISON.md) — 第三方推理框架同口径对标测试报告
- [`docs/DEMO_ARCHIVE_zh.md`](docs/DEMO_ARCHIVE_zh.md)（[EN](docs/DEMO_ARCHIVE.md)）· [`benchmarks/v0.3.0_baselines.json`](benchmarks/v0.3.0_baselines.json)

**开源协议**：源码基于 [Apache-2.0](LICENSE) 开源；所加载的原版及社区衍生模型权重须分别遵守各自上游许可证。

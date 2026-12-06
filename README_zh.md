# OrbitX2V (`orbit-x2v`) · `v0.4.1`

[English](README.md) | **简体中文**

> 面向消费级显卡、桌面工作站、大容量统一内存设备以及多卡部署的视频与音视频扩散推理引擎。

- **联合压缩与零解包量化**：结合引擎联合定制的 `MiniMini-H3`（`W3A8/W4A8 + SVDQuant`）权重与零解包 Triton `UINT4`/`NVFP4` 融合算子，免 C++ 编译开箱即用。
- **零 Swap 流式卸载与非驻留阶段隔离**：后台固定双缓冲环与自注意力计算重叠预取，并在非驻留阶段切换时直接丢弃卸载权重与超大文件页缓存，配合 4 KiB 精确锁页在紧张宿主内存下零 swap 稳定运行。
- **离散显卡 / 统一内存双范式自动切换**：一套运行时自动适配离线卸载与统一内存全常驻（`5.7×` 冷加载提速、RSS 降 `12.4 GiB`、热态 Stage 1 提速 `49×`、多组件连续推理零重载）。
- **吞吐加速栈与全量 LoRA 兼容**：零拷贝 `SageFP8`（`S_bucket` 分桶自动调优消除长序列重编译毛刺）+ CPU 卸载 `StepCache` + `Fast 24L VAE` 在 `16 GB sm_120` 显卡实现 **`1.61×` 端到端（Stage-2 `1.70×`）**、在 `128 GB SM_121` 统一内存上实现 `576p` **`1.84×` 端到端**与无分块 `1080p`/`2K` **`1.10×` 端到端（Attention `1.20–1.23×`）**、在双 `48 GB` 显卡达到 **`89.64 videos/hr`（`4.36×`）**；支持 `SVDQuantBypassLinear` **`312/312`** 零重打包动态 LoRA 与直连绕过代理的 `StageRPCClient`。

---

## 支持的模型列表

OrbitX2V 支持与已适配架构同构的官方原生权重、社区微调/合并 LoRA 权重，以及与引擎联合定制的轻量化衍生权重：

| 架构家族 | 代表权重与兼容范围 | 支持任务 | 使用方式 |
| :--- | :--- | :--- | :--- |
| **`MiniMax-H3` 系列** *(稠密音视频)* | **引擎联合定制权重**（HuggingFace + 魔搭 ModelScope 双托管）：**`MiniMini-H3-FL2VA`**（[HF](https://huggingface.co/OrientLuna/MiniMini-H3-FL2VA) / [魔搭](https://modelscope.cn/models/OrientLuna/MiniMini-H3-FL2VA)）、**`MiniMini-H3-Ref2VA`**（[HF](https://huggingface.co/OrientLuna/MiniMini-H3-Ref2VA) / [魔搭](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Ref2VA)）、**`MiniMini-H3-Regen2K`**（[HF](https://huggingface.co/OrientLuna/MiniMini-H3-Regen2K) / [魔搭](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Regen2K)）<br>**兼容原生与同构权重**：官方 `MiniMax-H3`（`FL2VA` / `Ref2VA` INT8）、`Open-H3-Regenerate-2K` 及同架构微调衍生版本 | 文生 / 图生 / 首尾帧生成、多图/音视频全参考、1080p/2K 二阶段精修（均含 32 kHz 立体声） | `orbit-x2v dense` · [`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)（`OrbitX2VLoadH3UNET`） |
| **`LingBot-Video-MoE` 系列** *(稀疏视频 MoE)* | `WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static` 及同架构社区微调 / 合并 LoRA 权重 | 文生视频与连续多镜头（3-Shot）生成（`832×480`，支持长达 `219` 帧） | `orbit-x2v run` · [`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)（`OrbitX2VLingBotLoader`） |
| **`MAGI-2` 系列** *(音视频 MoE)* | `MAGI-2-preview`（`NVFP4`）及同架构音视频 MoE 权重 | 单卡 / 双卡 `540p` 音画同步生成（`125` 帧 + 44.1 kHz 音频） | `Magi2MoEAdapter`、`orbit-x2v magi2-plan` · [`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)（`OrbitX2VMagi2Planner`） |
| **`Wan2.2` 系列** *(双专家 MoE，实验性)* | 高/低噪声双专家权重（`configs/wan22_a14b_*.json`） | 按时间步边界自动切换单专家常驻 | Python API（`orbit_x2v.adapters.Wan22DualExpertAdapter`） |

---

## 支持的硬件类型与推荐搭配

| 硬件类型 | 推荐模型与实测性能指标 |
| :--- | :--- |
| **消费级离散显卡（`8–16 GB` 显存 + `≥32 GB` 内存）** | **引擎联合定制 `MiniMini-H3`（`FL2VA` / `Ref2VA` / `Regen2K`）**（`576p` 音画峰值 `11.5–15.5 GiB`，`SageFP8 + StepCache(0.08)` 达 **`1.61×` 端到端 / `1.70×` Stage-2**、`28.73 dB` PSNR；`1080p` Stage-2 `keep=32` 峰值 `~13.1 GiB`；可向下扩展至 `8–12 GB`）以及 **`LingBot-Video-MoE`**（`480p` 单镜头与 3 镜头） |
| **桌面工作站单卡 / 多卡（`24–48 GB+` 显存）** | 推荐运行 **官方 `MiniMax-H3`**、全常驻 **`MiniMini-H3`**（`1080p/2K` 精修、单卡 `80.1 s/条`、双卡 `DP=2` **`89.64 videos/hr` `4.36×`**）以及 **`LingBot-Video-MoE`**（`48 GB` 环境亦可选跑 **`MAGI-2`** `540p`，`23–30 s/step`） |
| **大容量统一内存设备（`128 GB+` 共享内存）** | 全常驻零重载运行 **`MiniMax-H3` / `MiniMini-H3`**（热态 Stage 1 提速 `49×`；`576p` 叠加 `SageFP8 + StepCache + Fast 24L VAE` 达 **`1.84×`**；无分块 `1080p` 与原生 `2K` Regen2K **`1.10×` 端到端 / `1.20–1.23×` Attention**、`30.5–30.6 dB` PSNR）与零 Swap **`LingBot-Video-MoE`** |
| **异构多机 / 集群部署** | 由大内存节点常驻编码器与 VAE（`StageRPCServer`，`StageRPCClient` 默认绕过 HTTP 代理直连），向离散显卡节点分发去噪计算（可用 `orbit-x2v topology` 规划） |

完整硬件实测数据、显存/内存分档表与底层调度技术细节见 [`docs/HARDWARE_MATRIX_zh.md`](docs/HARDWARE_MATRIX_zh.md)（[English](docs/HARDWARE_MATRIX.md)）与 [`docs/ARCHITECTURE_zh.md`](docs/ARCHITECTURE_zh.md)（[English](docs/ARCHITECTURE.md)）。

---

## 快速上手

```bash
# 安装核心包（Ref2VA 的 8 项 codebook `w3a8_int8` 需搭配支持 `w3a8_int8` 的 ComfyUI 与 `comfy-kitchen>=0.2.42`）
pip install -e ".[dense]"
# 如需完整 LingBot MoE Triton 算子栈：
# pip install -e ".[lingbot]"

# 1. 查看本机硬件探测策略与全部内置预设
orbit-x2v info

# 2. 运行 MiniMini-H3 / 同构 MiniMax-H3 稠密权重（>=32G 显卡可加 --resident --sage-fp8 --step-cache-thresh 0.08 加速）
orbit-x2v dense \
  --preset configs/minimini_h3_fl2va_svdq_16g.json \
  --models-dir /path/to/models/minimax-h3 \
  --comfyui-root /path/to/ComfyUI \
  --first-frame keyframe.png \
  --prompt "Steady medium cinematic shot inside a dimly lit blacksmith forge." \
  --output outputs/fl2va_out.mp4

# 原生多图/音频参考 Ref2VA 命令行（可重复传入 --ref-image 映射 <Picture 1..N> 与 --ref-audio 映射 <Audio 1..N>）：
# orbit-x2v dense --preset configs/minimini_h3_ref2va_svdq_16g.json --models-dir /path/to/models/minimax-h3 --comfyui-root /path/to/ComfyUI --ref-image char.png --ref-image scene.png --prompt "<Picture 1> enters <Picture 2>..." --output outputs/ref2va_out.mp4

# 3. 运行 LingBot-Video-MoE
orbit-x2v run --preset configs/lingbot_fastcache_16g.json --prompt-file prompt.json --output outputs/lingbot_out.mp4

# 4. 纯 CPU 容量规划与多卡拓扑推荐
orbit-x2v magi2-plan --paradigm single --vram-budget-gb 44 --activation-reserve-gb 12.0
orbit-x2v topology --profile dgx_spark_unified --workload h3_576p
```

ComfyUI 画布节点与预设工作流（含 `MiniMini-H3 FL2VA / Ref2VA / Regen2K` 与 `LingBot-30B`）请安装：[`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)。

---

## 效果演示

| 模型与场景 | 预览图 | 对比视频与亮点 |
| :--- | :---: | :--- |
| **`MiniMini-H3-FL2VA`**（`1024×576 × 124f` 音画，`<16G`） | ![MiniMini-H3-FL2VA 打铁场景](assets/grids/minimini_h3_fl2va_blacksmith_strip.jpg) | [FL2VA vs 原版对比 MP4](assets/demos/minimini_h3_fl2va_blacksmith_compare.mp4)（`2.4 MB`）— `12.1 GiB` 显存保真锤击与火星飞溅 |
| **`MiniMini-H3-Ref2VA`**（`1024×576 × 124f` 多图参考人声） | ![MiniMini-H3-Ref2VA 多图人声](assets/grids/minimini_h3_ref2va_speech_strip.jpg) | [Ref2VA vs 原版对比 MP4](assets/demos/minimini_h3_ref2va_speech_compare.mp4)（`1.4 MB`）— `11.5 GiB` 显存运行 33B 多图音画参考 |
| **`MiniMini-H3-Regen2K`**（`1080p` 汉字招牌保真精修） | ![MiniMini-H3-Regen2K 汉字对比](assets/grids/minimini_h3_regen2k_hanzi_strip.jpg) | [Regen2K 三档调度对比 MP4](assets/demos/minimini_h3_regen2k_hanzi_compare.mp4)（`3.8 MB`）— 清晰保留 `居酒屋 / ラーメン / RAMEN` |
| **`LingBot-30B`**（`16 GB` 显存 + 零 Swap 紧内存，3 镜头） | ![LingBot 3 镜头灯塔](assets/grids/lingbot_5060ti_16g_3shot_storyboard.jpg) | [3 镜头灯塔 MP4](assets/demos/lingbot_5060ti_16g_3shot_lighthouse.mp4)（`2.6 MB`）· [Arctic 73f](assets/demos/arctic_73f_3way_vs_orig.mp4) · [Arctic 25f](assets/demos/arctic_25f_12g_vs_orig.mp4) |
| **`MAGI-2-114B`**（`单卡 / 双卡 48 GB` 显存，`540p` 音画） | ![MAGI-2 双卡 PP=2 网格](assets/grids/magi2_540p_dual48g_pp2_stepcache_50s.jpg) | [单卡 48G 三路对比 MP4](assets/demos/magi2_540p_single48g_3way_compare.mp4) · [双卡 PP=2 StepCache MP4](assets/demos/magi2_540p_dual48g_pp2_stepcache_50s.mp4) |

完整演示素材归档见 [`docs/DEMO_ARCHIVE_zh.md`](docs/DEMO_ARCHIVE_zh.md)（[English](docs/DEMO_ARCHIVE.md)）。

---

## 技术文档与开源协议

- [`docs/HARDWARE_MATRIX_zh.md`](docs/HARDWARE_MATRIX_zh.md)（[EN](docs/HARDWARE_MATRIX.md)）— 完整硬件兼容性与实测性能矩阵
- [`docs/ARCHITECTURE_zh.md`](docs/ARCHITECTURE_zh.md)（[EN](docs/ARCHITECTURE.md)）— 仓库架构、执行范式与核心调度设计说明
- [`docs/RELEASE_NOTES_v0.4.0_zh.md`](docs/RELEASE_NOTES_v0.4.0_zh.md)（[EN](docs/RELEASE_NOTES_v0.4.0.md)）· [`CHANGELOG.md`](CHANGELOG.md) — `v0.4.0` 发布说明与更新日志
- [`docs/FRAMEWORK_COMPARISON.md`](docs/FRAMEWORK_COMPARISON.md) — 第三方推理框架同口径对标测试报告
- [`docs/DEMO_ARCHIVE_zh.md`](docs/DEMO_ARCHIVE_zh.md)（[EN](docs/DEMO_ARCHIVE.md)）· [`benchmarks/v0.3.0_baselines.json`](benchmarks/v0.3.0_baselines.json)

**开源协议**：本项目源码基于 [Apache-2.0](LICENSE) 开源；所加载的原版及社区衍生模型权重须分别遵守各自上游许可证。

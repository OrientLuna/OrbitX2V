# OrbitX2V (`orbit-x2v`) · `v0.4.1`

[English](README.md) | **简体中文**

> 面向消费级显卡、桌面工作站、大容量统一内存设备以及同构/异构多卡部署的视频与音视频扩散推理引擎。

- **插件化硬件探测与解析公式推荐引擎（`orbit-x2v probe`）**：通过跨生态 `AcceleratorProbePlugin`（内置 `cuda`、`rocm`、`mps`、`cpu` 并支持第三方加速器热插拔）自动识别 `single_discrete`、`single_uma`、`multi_homogeneous` 与 `multi_heterogeneous` 拓扑，结合显存、序列 Token 数与 `cgroup v2` 余量解析解算最优 `keep_gpu_blocks`、`mlp_chunk_size`、`pin_memory` 与 `StepCache` 安全上限；配合基于张量头结构与元数据（`O(Header)`）的 `ModelFamilyPlugin` / `LoRAMapperPlugin`，**零文件名硬编码、零 SHA256 绑定**。
- **联合压缩与零解包量化**：结合引擎联合定制的 `MiniMini-H3`（`W3A8/W4A8 + SVDQuant`）权重与零解包 Triton `UINT4`/`NVFP4` 融合算子，免 C++ 编译开箱即用。
- **零 Swap 流式卸载、`aimdo` 共存与非驻留阶段隔离**：后台固定双缓冲环与自注意力计算重叠预取，并在 `comfy_aimdo` DynamicVRAM 下自动关闭流式模型 `is_dynamic` 及时归还 VBAR 显存（`16 GB` 跑 `1080p` Regen2K 时 `VAEDecode` CUDA 峰值直降 `-5.25 GiB`，NVML 峰值降至 **`12.68 GiB`**），配合页缓存智能门控在 `16–20 GiB` 紧内存 `cgroup` 下零 swap 稳跑。
- **全场景多卡协同与完整 LoRA 兼容**：零拷贝 `SageFP8`（`S_bucket` 分桶调优）+ `StepCache` + `Fast 24L VAE` 在 `16 GB sm_120` 达成 **`1.61×` 端到端（Stage-2 `1.70×`）**、在 `128 GB SM_121` 统一内存实现 `576p` **`1.84×`**（预设直跑 `357.32 s` / ComfyUI DynamicVRAM **`276.95 s`**）与无分块 `1080p`/`2K` **`1.10×`**、双 `48 GB` 达 **`89.64 videos/hr`（`4.36×`）**；支持非零号 GPU（`cuda:1..N`）全链路设备上下文绑定及 **`312/312`** 零重打包动态 LoRA（含 4 步 `Turbo-Fusion` `82.0 s` 采样）。

---

## 支持的模型列表

OrbitX2V 通过 `ModelFamilyPlugin` 按权重结构签名与元数据自动识别模型族（兼容任意重命名的第三方微调与 LoRA）：

| 架构家族 | 代表权重与兼容范围 | 支持任务 | 使用方式 |
| :--- | :--- | :--- | :--- |
| **`MiniMax-H3` 系列** *(稠密音视频)* | **引擎联合定制权重**（HuggingFace + 魔搭 ModelScope 双托管）：**`MiniMini-H3-FL2VA`**（[HF](https://huggingface.co/OrientLuna/MiniMini-H3-FL2VA) / [魔搭](https://modelscope.cn/models/OrientLuna/MiniMini-H3-FL2VA)）、**`MiniMini-H3-Ref2VA`**（[HF](https://huggingface.co/OrientLuna/MiniMini-H3-Ref2VA) / [魔搭](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Ref2VA)）、**`MiniMini-H3-Regen2K`**（[HF](https://huggingface.co/OrientLuna/MiniMini-H3-Regen2K) / [魔搭](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Regen2K)）<br>**兼容原生与同构权重**：官方 `MiniMax-H3`（`FL2VA` / `Ref2VA` INT8）、`Open-H3-Regenerate-2K`、`Turbo-Fusion` 4 步 LoRA 及同架构微调衍生版本 | 文生 / 图生 / 首尾帧生成、多图/音视频全参考、1080p/2K 二阶段精修（均含 32 kHz 立体声） | `orbit-x2v dense` · [`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)（`OrbitX2VLoadH3UNET`） |
| **`LingBot-Video-MoE` 系列** *(稀疏视频 MoE)* | `WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static` 及同架构社区微调 / 合并 LoRA 权重 | 文生视频与连续多镜头（3-Shot）生成（`832×480`，支持长达 `219` 帧） | `orbit-x2v run` · [`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)（`OrbitX2VLingBotLoader`） |
| **`MAGI-2` 系列** *(音视频 MoE)* | `MAGI-2-preview`（`NVFP4`）及同架构音视频 MoE 权重 | 单卡 / 双卡 `540p` 音画同步生成（`125` 帧 + 44.1 kHz 音频） | `Magi2MoEAdapter`、`orbit-x2v magi2-plan` · [`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)（`OrbitX2VMagi2Planner`） |
| **`Wan2.2` / `GenericDiT`** *(实验性与第三方)* | 高/低噪声双专家权重（`configs/wan22_a14b_*.json`）及通用 `GenericDiTFamilyPlugin` / `GenericNativeLoRAMapper` 兜底 | 时间步边界双专家切换与任意第三方 DiT 探测规划 | Python API（`Wan22DualExpertAdapter`）与 `orbit-x2v probe` |

---

## 支持的硬件类型与推荐搭配

| 硬件类型 | 推荐模型与实测性能指标 |
| :--- | :--- |
| **消费级离散显卡（`8–16 GB` 显存 + `16–32 GB` 内存）** | **引擎联合定制 `MiniMini-H3`（`FL2VA` / `Ref2VA` / `Regen2K`）**：`12 GB / 20 GiB` cgroup 硬限下 `576p` 完整出片 `184.19 s`（CUDA 峰 `11.44 GiB`）；`16 GB / 20 GiB` cgroup 达 **`150.60 s`**（`SageFP8 + StepCache`），`1080p` Stage-2 `keep=32` 在 `aimdo` 下 NVML 峰降至 **`12.68 GiB`**；可向下适配至 **`8 GB` 显存 + `16 GB` 内存**；另支持 **`LingBot-Video-MoE`**（`480p` 单镜头与 3 镜头） |
| **桌面工作站单卡 / 多卡（`24–48 GB+` 显存）** | 支持 **官方 `MiniMax-H3`**（`19.5 GiB INT8` 在 `24 GB / 32 GiB` 硬限下自动门控 StepCache 并在 `180.27 s` 完整出片）、全常驻 **`MiniMini-H3`**（单卡 `80.1 s/条`、双卡 `DP=2` **`89.64 videos/hr` `4.36×`**）、**`LingBot-Video-MoE`** 与 **`MAGI-2`**（`48 GB`，`23–30 s/step`） |
| **大容量统一内存设备（`128 GB+` 共享内存）** | 全常驻零重载运行 **`MiniMax-H3` / `MiniMini-H3`**（热态 Stage 1 提速 `49×`；`configs/uma_spark_h3_nvfp4_resident.json` 零参数 `357.32 s` 零 swap；ComfyUI DynamicVRAM **`276.95 s`**；无分块 `1080p` 与原生 `2K` Regen2K **`1.10×`**）及零 Swap **`LingBot-Video-MoE`**（`204.19 s`，`6,144/6,144` 专家全常驻） |
| **异构双卡 / 异构多机集群** | 显存或算力不对称的多卡拓扑自动规避对称 Collective 同步拖尾，优先选用 **分阶段隔离（Stage-Split：副卡常驻 Encoder/VAE、主卡专攻 DiT 并自动切换 CUDA 设备上下文）** 或 **按容量与算力比例加权的流水线并行（Weighted PP）**；跨机搭配绕过 HTTP 代理直连的 `StageRPCServer` / `StageRPCClient` |

完整硬件实测数据（含 `8–24 GB` 物理显存与 `cgroup` 硬限压测）、显存分档表与插件设计细节见 [`docs/HARDWARE_MATRIX_zh.md`](docs/HARDWARE_MATRIX_zh.md)（[English](docs/HARDWARE_MATRIX.md)）与 [`docs/ARCHITECTURE_zh.md`](docs/ARCHITECTURE_zh.md)（[English](docs/ARCHITECTURE.md)）。

---

## 快速上手

```bash
# 安装核心包（Ref2VA 的 8 项 codebook `w3a8_int8` 需搭配支持 `w3a8_int8` 的 ComfyUI 与 `comfy-kitchen>=0.2.42`）
pip install -e ".[dense]"
# 如需完整 LingBot MoE Triton 算子栈：
# pip install -e ".[lingbot]"

# 1. 插件化探测本机硬件拓扑（单卡/同构多卡/异构多卡/UMA）并输出 OOM 安全执行推荐
orbit-x2v probe --human
# 扫描任意目录的 .safetensors 权重头部，自动识别模型族与量化子变体并给出推荐方案：
orbit-x2v probe --scan-dir /path/to/models/minimax-h3 --human
# 一键运行通用 CPU 全量单测（保留外部 PYTHONPATH overlay）：
orbit-x2v probe --backend cpu --run-tests --human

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

# 4. 硬件概览、CPU 容量规划与集群拓扑推荐
orbit-x2v info
orbit-x2v magi2-plan --paradigm single --vram-budget-gb 44 --activation-reserve-gb 12.0
orbit-x2v topology --profile unified_128g_uma --workload h3_576p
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

- [`docs/HARDWARE_MATRIX_zh.md`](docs/HARDWARE_MATRIX_zh.md)（[EN](docs/HARDWARE_MATRIX.md)）— 完整硬件兼容性与实测性能矩阵（含物理显存/cgroup 硬限与异构双卡实测）
- [`docs/ARCHITECTURE_zh.md`](docs/ARCHITECTURE_zh.md)（[EN](docs/ARCHITECTURE.md)）— 仓库架构、插件体系、执行范式与多卡上下文安全设计
- [`docs/RELEASE_NOTES_v0.4.0_zh.md`](docs/RELEASE_NOTES_v0.4.0_zh.md)（[EN](docs/RELEASE_NOTES_v0.4.0.md)）· [`CHANGELOG.md`](CHANGELOG.md) — 发布说明与更新日志
- [`docs/FRAMEWORK_COMPARISON.md`](docs/FRAMEWORK_COMPARISON.md) — 第三方推理框架同口径对标测试报告
- [`docs/DEMO_ARCHIVE_zh.md`](docs/DEMO_ARCHIVE_zh.md)（[EN](docs/DEMO_ARCHIVE.md)）· [`benchmarks/v0.3.0_baselines.json`](benchmarks/v0.3.0_baselines.json)

**开源协议**：本项目源码基于 [Apache-2.0](LICENSE) 开源；所加载的原版及社区衍生模型权重须分别遵守各自上游许可证。

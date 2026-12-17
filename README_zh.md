# OrbitX2V (`orbit-x2v`) · `v0.6.0`

[English](README.md) | **简体中文**

> 面向消费级显卡、工作站、大容量统一内存及多卡环境的视频与音视频扩散推理引擎。

- **开箱即用的硬件与所有权自适应**：`orbit-x2v probe` 自动探测加速卡、实时可用显存/`cgroup` 余量与存储介质（`HDD`/`SSD`），配合显式 `ownership_mode` 路由（`auto` / `native` / `streamed`）、显存与宿主内存拆分预算及文件头单次完整权重加载旁路，自动匹配 ComfyUI 原生 `ModelPatcher`/`aimdo` 托管、单拷贝 2 槽流式或异构多卡策略。
- **模型与硬件**  下表按模型列出实测配置。显存需求随权重、分辨率、帧数和卸载策略变化。
- **运行环境**  推理使用 **CUDA**。MoE 通过对应模型的适配器运行。支持的量化层可直接挂载 LoRA，无需重新打包权重。参见 [ComfyUI 节点](https://github.com/OrientLuna/ComfyUI-OrbitX2V)、[兼容矩阵](docs/COMPATIBILITY_MATRIX_zh.md)和 [v0.6.0 更新说明](docs/RELEASE_NOTES_v0.6.0_zh.md)。

---

## 支持的模型列表

OrbitX2V 根据张量结构和元数据识别下列模型家族，通常无需保留原始文件名。

| 架构家族 | 代表权重与兼容范围 | 支持任务与已验证边界 | 使用入口 |
| :--- | :--- | :--- | :--- |
| **`MiniMax-H3` 系列** *(稠密音视频与图像)* | **`MiniMini-H3-FL2VA`** / **`Ref2VA`**（全宽 `v1.1` + 剪枝）/ **`Regen2K`**；**`pi-H3`**（`2/4-step + DWD`）；**`FastH3-Omni`**（8 步）；**`Sulphur-3`** + **`TriPrism`**；`MiniMax-H3-Image` / `P-H3`、**`Plato's Key`（`Qwen3.5-9B/2B + pk_lora_vision` INT8 流式）**、`Qwen3-VL-8B + ClipProj` | 端到端 T2V / I2V / 首尾帧 / 多图与 `--ref-video`、图像与 P-H3（`--task image`）、`1080p`/`2K` 精修、`pi-H3 DWD` 跳过 Video VAE（`10G`/`20G` 真机）、`Plato's Key` / INT8 紧显存编码、零重打包全家族 LoRA（`s3_raw_lora` `200/200`） | `orbit-x2v dense`<br>[`ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) (`OrbitX2VLoadDiT` / `OrbitX2VApplyFastH3Preset`) |
| **`Wan2.2` 系列** *(高/低噪声双专家)* | `Wan2.2 A14B FP8` 双专家权重 & **`Wan2.2-VACE-Fun-A14B`**（`configs/wan22_a14b_*.json` + 16 通道 `wan_2.1_vae`） | 物理 `10 GB` 独显端到端通过 `832×480×33f`（20 步、`keep=12/40`、Stage-2 `7.02 GiB`，见[`硬件矩阵`](docs/HARDWARE_MATRIX_zh.md)）；`48 GB` 下 `Wan2.2-VACE` 双专家常驻 `6+14` 步启用 `VaceHintStepCache` **`1.192×`**（见[`兼容矩阵`](docs/COMPATIBILITY_MATRIX_zh.md)；v0.5.7 `48 GB` `21f` SVDQ 见[发布说明](docs/RELEASE_NOTES_v0.5.7_zh.md) `2.27×`） | `OrbitX2VLoadDiT`<br>`Wan22DualExpertAdapter` |
| **`HunyuanVideo 1.5` 系列** *(稠密 FP8)* | `hunyuanvideo1.5_480p_t2v_cfg_distilled_fp8_scaled`（`7.8 GiB`，`54` 块） | 物理 `10 GB` 独显完整端到端通过 `832×480×33f`（30 步、`CFG 1.0`、`keep=32/54`，Stage-2 `6.33 GiB` / Stage-3 VAE `9.44 GiB`、总 `159.8s`）；`20 GB+` 常驻运行 | `OrbitX2VLoadDiT`<br>`hunyuan` 插件 |
| **`LTX-2.5` 系列** *(Mixed-W6W4-SVDQ32 与 INT8-ConvRot 音画 DiT)* | `ltx-2.5-22b-distilled-mixed-w6w4-svdq32`（`13.71 GiB`）与官方 `INT8-ConvRot`（`21 GiB`，`48` 块）+ Gemma4-12B INT8 | 物理 **`16 GB`**（RTX 5060 Ti）完整两阶段 E2E（`768×512×97` Base `14.51 GiB` + `x2` 超分 + `1536×1024×97` Refine `13.95 GiB` + 分块 VAE `4.35 GiB`，RSS 峰 `17.01 GiB`）；`48 GB` 常驻 `2.30s` | `OrbitX2VLoadDiT`<br>`ltx2` 插件 |
| **`LingBot-Video-MoE` 系列** *(稀疏视频 MoE)* | `WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static` 及兼容微调 / 合并 LoRA | `16 GB` 独显与 `128 GB` UMA 端到端文生视频与 3 镜头连续生成（`832×480`，最长 `219f`） | `orbit-x2v run`<br>`OrbitX2VLingBotLoader` |
| **`MAGI-2` 系列** *(音视频 MoE)* | `MAGI-2-preview`（`NVFP4`） | `1×`/`2× 48 GB` 端到端 `540p` 音画同步（`125f` + 44.1 kHz 音频）与纯 CPU 槽位规划 | `orbit-x2v magi2-plan`<br>`OrbitX2VMagi2Planner` |

---

## 支持的硬件类型

| 硬件档位 | 适用模型 | 典型表现与实测亮点 |
| :--- | :--- | :--- |
| **消费级独显（`10–16 GB` 显存）** | `MiniMini-H3`（+ `pi-H3 DWD`）、`FastH3-Omni`、`Sulphur-3`、**`LTX-2.5 22B`（`16 GB`）**、`Wan2.2 A14B FP8`、`HunyuanVideo 1.5 FP8`、`LingBot-30B`（`12 GB*+`） | **物理 `10 GB`**：`MiniMini-H3 + pi-H3 DWD`（`640×384×22f`，`8.40 GiB`）、`Wan2.2 A14B FP8`（`480p×33f`，Stage-2 `7.02 GiB`）、`HunyuanVideo 1.5 FP8`（`480p×33f`，Stage-2 `6.33 GiB`）；**`12 GB*`**：`MiniMini-H3 576p×124f`（`11.44 GiB`）、`LingBot-30B`（`10.0 GiB`）；**`16 GB`**：`LTX-2.5` `768×512×97` Base（`14.51 GiB`）-> x2 `1024p` Refine（`13.95 GiB`）、`FastH3-Omni`（`13.92–14.00 GiB`）、`MiniMini-H3 576p`（`11.5–15.5 GiB`，`1.61×`）、`1080p` Stage-2（`12.68 GiB`） |
| **工作站与大显存独显（`20–48 GB+` 显存）** | `MiniMini-H3`、官方 `MiniMax-H3`（`24 GB*`）、`TriPrism` 原版 `INT8`（`48 GB`）、`HunyuanVideo 1.5`、`Wan2.2 A14B/VACE`、`LTX-2.5 22B`、`LingBot-30B`、`MAGI-2-114B` | **`20 GB`**：`MiniMini-H3 576p×124f + pi-H3 DWD`（`15.52 GiB`）；**`24 GB*`**：官方 `MiniMax-H3`（`23.77 GiB`）；**`48 GB`**：`TriPrism` 原版 `INT8`（`20.52 GiB`）、`MiniMini-H3` **`2.18×`**（双卡 **`4.36×`**）、`Wan2.2-VACE` **`1.192×`**（`6+14` 步常驻；`21f` SVDQ 见 `v0.5.7` 说明 `2.27×`）、`UlyssesSP SP=2` **`1.671×`**、`MAGI-2` 双卡 **`2.41×`** |
| **大容量统一内存（`128 GB+` UMA）** | `MiniMax-H3` / `MiniMini-H3`（含无分块原生 `2K`）、`LingBot-30B` | 自动 `uma_resident` 零重载（热态 Stage-1 **`49×`**、`576p` **`1.84×`**、无分块 `1080p`/`2K` **`1.10×`**）；`LingBot-30B` `6,144` 全专家零 Swap 常驻（三阶段 CLI 宿主峰值 `6.42 GiB`） |
| **异构多卡 / 跨机协同** | `MiniMini-H3` / 官方 `MiniMax-H3` / 跨机 RPC | 自动选择跨卡 Stage-Split 或 Weighted PP；支持绕过代理的局域网 HTTP RPC（`1.29 ms` 回环开销） |

\* 标记档位在模拟显存上限条件下测得；完整矩阵见 [`docs/HARDWARE_MATRIX_zh.md`](docs/HARDWARE_MATRIX_zh.md)（[English](docs/HARDWARE_MATRIX.md)）。

### 支持计划（Roadmap）
- **非 CUDA 加速后端（`ROCm` / `NPU` / `MPS` / `XPU`）**：目前暂不可用，仅保留 `DeviceRuntime` / `HostMemoryManager` / `KernelDispatcher` 抽象接口作远期规划。

---

## 快速上手

```bash
# 1. 安装 PyPI 正式版（源码开发可选：pip install -e ".[dense]"）
pip install -U orbit-x2v
# 可选扩展：[bnb] 为紧显存 Stage-1 启用 NF4，[lingbot] + sdnq 用于 LingBot-30B：
# pip install -U "orbit-x2v[bnb]"
# pip install -U "orbit-x2v[lingbot]" && pip install git+https://github.com/Disty0/sdnq.git

# 2. 硬件探测、模型扫描与自检
orbit-x2v probe --human
orbit-x2v probe --scan-dir /path/to/models/minimax-h3 --human
orbit-x2v probe --backend cpu --run-tests --human

# 3. 运行 MiniMini-H3 / MiniMax-H3（常用预设还包含 minimini_h3_nvfp4_16g.json、
#    minimini_h3_fastomni_16g.json、minimini_h3_triprism_16g.json、wan22_a14b_16g.json / 12g.json、
#    uma_128g_h3_nvfp4_resident.json）
orbit-x2v dense \
  --preset configs/minimini_h3_fl2va_svdq_16g.json \
  --models-dir /path/to/models/minimax-h3 \
  --comfyui-root /path/to/ComfyUI \
  --first-frame keyframe.png \
  --prompt "Steady medium cinematic shot inside a dimly lit blacksmith forge." \
  --output outputs/fl2va_out.mp4

# 4. 运行 LingBot-Video-MoE（CLI 三阶段严格释放；适合 20–32 GiB 紧内存）
orbit-x2v run --preset configs/lingbot_fastcache_16g.json --prompt-file prompt.json --output outputs/lingbot_out.mp4

# 5. 查看全部预设与规划工具
orbit-x2v info
orbit-x2v magi2-plan --paradigm single --vram-budget-gb 44 --activation-reserve-gb 12.0
```

- **显存所有权与诊断（`v0.6.0`）**：加载接口提供 `ownership_mode`（`auto` / `native` / `streamed`，或环境变量 `ORBIT_COMFY_OWNERSHIP_MODE`）。`auto` 模式下通过文件头预判，仅加载一次完整权重即可自动委托 ComfyUI 原生 `ModelPatcher`/`aimdo` 或切换至 OrbitX2V 2-slot 流式引擎，并在 `schema_version = 3` 中真实上报 `residency_owner`、`estimated_vram_peak_mib` 与 `estimated_host_peak_mib`。
- ComfyUI 画布节点、配套公开权重自动发现（`pi-H3`、`Qwen3-VL-8B` + `ClipProj`）、VAE 提醒与原生 LoRA 无损旁路请安装：[`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)。

---

## 效果演示

> 为控制 Git 仓库体积，`assets/demos/` 保留历史核心对比 MP4；`v0.6.0` 新增模型以轻量 JPG 关键帧拼图收录于 `assets/grids/`，完整视频托管在公开模型卡与 GitHub Release 附件。

| 模型与场景 | 预览图 | 对比视频 / 模型卡与亮点 |
| :--- | :---: | :--- |
| **`MiniMini-H3-NVFP4`**（`12.0–12.3 GiB`，Blackwell 双镜头） | ![MiniMini-H3-NVFP4 双镜头](assets/grids/minimini_h3_nvfp4_2shot_strip.jpg) | [HF `OrientLuna/MiniMini-H3-NVFP4`](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4) — RTX 5060 Ti 16G 原生 TensorCore `scaled_mm` 零回退直推 |
| **`LTX-2.5 22B`**（`1536×896` 两阶段 `x2`，`16 GB` 独显） | ![LTX-2.5 22B 1024p](assets/grids/ltx25_22b_16g_1024p_strip.jpg) | [发布说明](docs/RELEASE_NOTES_v0.6.0_zh.md) — `keep=22/48` 两阶段超分精修端到端闭环（`11.04–11.11 GiB` 采样峰显存） |
| **`HunyuanVideo 1.5 FP8`**（`1280×720` 图生，`16 GB` 流式） | ![HunyuanVideo 1.5 720p I2V](assets/grids/hunyuan15_720p_i2v_stream16g_strip.jpg) | [`硬件矩阵`](docs/HARDWARE_MATRIX_zh.md) — 单次加载分块流式；`20 GB+` 卡 `auto` 自动切回 `native` 原生托管 |
| **`Wan2.2 A14B FP8`**（`832×480` 文生双专家，`16 GB` / `10 GB`） | ![Wan2.2 A14B 480p T2V](assets/grids/wan22_a14b_t2v_stream16g_strip.jpg) | [`兼容矩阵`](docs/COMPATIBILITY_MATRIX_zh.md) — 双专家卸载重加载 + `VaceHintStepCache("auto")` 实测通过物理 `10 GB` 与 `16 GB` |
| **`MiniMini-H3-FL2VA`**（`1024×576 × 124f` 音画，`<16G`） | ![MiniMini-H3-FL2VA 打铁场景](assets/grids/minimini_h3_fl2va_blacksmith_strip.jpg) | [FL2VA vs 原版对比 MP4](assets/demos/minimini_h3_fl2va_blacksmith_compare.mp4)（`2.4 MB`）· [HF 模型](https://huggingface.co/OrientLuna/MiniMini-H3-FL2VA) |
| **`MiniMini-H3-Ref2VA`**（`1024×576 × 124f` 多图参考人声） | ![MiniMini-H3-Ref2VA 多图人声](assets/grids/minimini_h3_ref2va_speech_strip.jpg) | [Ref2VA vs 原版对比 MP4](assets/demos/minimini_h3_ref2va_speech_compare.mp4)（`1.4 MB`）· [HF 模型](https://huggingface.co/OrientLuna/MiniMini-H3-Ref2VA) |
| **`MiniMini-H3-Regen2K`**（`1080p` 汉字招牌保真精修） | ![MiniMini-H3-Regen2K 汉字对比](assets/grids/minimini_h3_regen2k_hanzi_strip.jpg) | [Regen2K 三档调度对比 MP4](assets/demos/minimini_h3_regen2k_hanzi_compare.mp4)（`3.8 MB`）· [HF 模型](https://huggingface.co/OrientLuna/MiniMini-H3-Regen2K) |
| **`LingBot-30B`**（`16 GB` 显存 + 零 Swap 紧内存，3 镜头） | ![LingBot 3 镜头灯塔](assets/grids/lingbot_5060ti_16g_3shot_storyboard.jpg) | [3 镜头灯塔 MP4](assets/demos/lingbot_5060ti_16g_3shot_lighthouse.mp4)（`2.6 MB`）· [Arctic 73f](assets/demos/arctic_73f_3way_vs_orig.mp4) · [Arctic 25f](assets/demos/arctic_25f_12g_vs_orig.mp4) |
| **`MAGI-2-114B`**（`单卡 / 双卡 48 GB` 显存，`540p` 音画） | ![MAGI-2 双卡 PP=2 网格](assets/grids/magi2_540p_dual48g_pp2_stepcache_50s.jpg) | [单卡 48G 三路对比 MP4](assets/demos/magi2_540p_single48g_3way_compare.mp4) · [双卡 PP=2 StepCache MP4](assets/demos/magi2_540p_dual48g_pp2_stepcache_50s.mp4) |

完整演示归档见 [`docs/DEMO_ARCHIVE_zh.md`](docs/DEMO_ARCHIVE_zh.md)（[English](docs/DEMO_ARCHIVE.md)）。

---

## 技术文档与开源协议

- [`docs/COMPATIBILITY_MATRIX_zh.md`](docs/COMPATIBILITY_MATRIX_zh.md)（[EN](docs/COMPATIBILITY_MATRIX.md)）— 真实显卡 E2E 已闭环模型、编码器与算子兼容矩阵
- [`docs/HARDWARE_MATRIX_zh.md`](docs/HARDWARE_MATRIX_zh.md)（[EN](docs/HARDWARE_MATRIX.md)）— 硬件支持列表与实测性能矩阵
- [`docs/ARCHITECTURE_zh.md`](docs/ARCHITECTURE_zh.md)（[EN](docs/ARCHITECTURE.md)）— 引擎架构、插件机制与执行范式设计
- [v0.6.0 更新说明](docs/RELEASE_NOTES_v0.6.0_zh.md) · [v0.5.8 更新说明](docs/RELEASE_NOTES_v0.5.8_zh.md) · [v0.5.7 更新说明](docs/RELEASE_NOTES_v0.5.7_zh.md) · [`docs/RELEASE_NOTES_v0.5.5_zh.md`](docs/RELEASE_NOTES_v0.5.5_zh.md) · [`docs/RELEASE_NOTES_v0.5.0_zh.md`](docs/RELEASE_NOTES_v0.5.0_zh.md)（[EN](docs/RELEASE_NOTES_v0.5.0.md)）· [`docs/RELEASE_NOTES_v0.4.3_zh.md`](docs/RELEASE_NOTES_v0.4.3_zh.md) · [`CHANGELOG.md`](CHANGELOG.md) — 发布说明与更新日志
- [`docs/FRAMEWORK_COMPARISON.md`](docs/FRAMEWORK_COMPARISON.md) — 第三方推理框架同口径对标测试报告
- [`docs/DEMO_ARCHIVE_zh.md`](docs/DEMO_ARCHIVE_zh.md)（[EN](docs/DEMO_ARCHIVE.md)）· [`benchmarks/v0.3.0_baselines.json`](benchmarks/v0.3.0_baselines.json)

**开源协议**：源码基于 [Apache-2.0](LICENSE) 开源；所加载的原版及社区衍生模型权重须分别遵守各自上游许可证。

# OrbitX2V (`orbit-x2v`) · `v0.3.0`

[English](README.md) | **简体中文**

> 基于专家级显存/宿主内存分层流式调度与 Triton 融合加速的视频及音视频 DiT-MoE 推理引擎，让 30B–114B 大模型稳定运行在消费级和单卡工作站 **GPU + 内存** 上。

- **30B 视频 MoE（`LingBot-Video-MoE-30B-A3B`）跑在 `12–16 GB 显卡 + 30–32 GB 内存`**：在真实 **RTX 5060 Ti 16GB + 30 GiB RAM** 上跑通 `73f @ 832×480`（`v0.3.0` 去噪耗时 `284.3 s`，提速 `1.62×`），支持 **连续 3 镜头（3-Shot）长视频生成**（`219f`，`9.1 s`）。
- **114B 音视频 MoE（`MAGI-2-preview` NVFP4）跑在 `单卡/双卡 48 GB 显卡 + 32–64 GB 内存`**：对比社区 `96 GB` 基线（峰值 `90.2 GiB`），支持 **单卡 48 GB 完整 `540p` 音画同步**（`29.8 s/step`，启用冷尾裁剪后宿主锁页内存仅需 **`13.0 GiB` / `-65%`**），以及 **双卡 48 GB `PP=2`**（`23.0 s/step`，`2.41×`）。
- **零编译开箱即用 & ComfyUI 原生节点**：纯 Python + PyTorch + Triton 实现（免编译 C++/CUDA 扩展与重打包权重），ComfyUI 独立节点仓库见 [`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)。

---

## 效果演示

| 模型与实测硬件（`GPU 显存 + 宿主内存`） | 关键帧预览 | 演示视频与亮点 |
| :--- | :---: | :--- |
| **LingBot-30B** · `RTX 5060 Ti 16GB + 30 GiB RAM` (`3-Shot`, `219f`) | ![3-Shot 灯塔故事板](assets/grids/lingbot_5060ti_16g_3shot_storyboard.jpg) | [3 镜头灯塔长演示 MP4](assets/demos/lingbot_5060ti_16g_3shot_lighthouse.mp4) (`2.6 MB`) · [Arctic 73f](assets/demos/arctic_73f_3way_vs_orig.mp4) · [Arctic 25f `<12G`](assets/demos/arctic_25f_12g_vs_orig.mp4) |
| **MAGI-2-114B** · `单卡 RTX 4090 48GB + 64 GiB+ RAM` (`540p` 音画) | ![单卡 48G StepCache 网格](assets/grids/magi2_540p_single48g_stepcache_30s.jpg) | [单卡 48G 三路对比 MP4](assets/demos/magi2_540p_single48g_3way_compare.mp4)（`s1` 无损 vs `s2` StepCache vs `s4` `-65%` 内存） |
| **MAGI-2-114B** · `双卡 RTX 4090 48GB PP=2 + 64 GiB+ RAM` (`540p` 音画) | ![双卡 PP=2 StepCache 网格](assets/grids/magi2_540p_dual48g_pp2_stepcache_50s.jpg) | [双卡 PP=2 StepCache MP4](assets/demos/magi2_540p_dual48g_pp2_stepcache_50s.mp4)（`50` 步 `23.0 s/step`，`2.41×` 提速） |

完整演示归档见 [`docs/DEMO_ARCHIVE.md`](docs/DEMO_ARCHIVE.md)。

---

## 同口径框架实测对比（`LingBot-30B`）

在 RTX 4090 上使用完全相同的 `LingBot-Video-MoE-30B-A3B`（`SDNQ UINT4`，`832×480`，`20` 步，`CFG=3.0`）实测对比 **OrbitX2V `v0.3.0`**、**`deepbeepmeep/mmgp` (`3.8.2`)** 与 **`ModelTC/LightX2V`**（`ContiguousBlockTransfer`）：

| 框架方案 | `25f @ 12G` 去噪耗时 | `73f @ 16G` 去噪耗时 | `73f` 峰值 NVML | 宿主 RSS 峰值 | `30 GiB / 0 swap` 内存硬限 (`73f`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 全显存基线 (`48G`) | `85.3 s` | `228.1 s` | `26.1 GiB` | `20.5 GiB` | — |
| `mmgp` (`pinnedMemory=True`)* | `129.5 s` | `262.0 s` | `19.0 GiB` *（超 16G）* | `23.1 GiB` | 通过（`30.0 GiB` 贴顶，`255.4 s`） |
| `LightX2V` (`block` 卸载)* | `83.0 s` | `223.3 s` | **`9.4 GiB`** | `44.3 GiB` | **OOM 被杀 (`exit 137`)** |
| **OrbitX2V (`exact`，关 StepCache)** | **`46.1 s` (`1.80×–2.81×`)** | **`160.4 s` (`1.39×–1.63×`)** | **`13.7 GiB`** | **`16.6 GiB`** | **通过（峰值 `20.2 GiB`，余量 `9.8G`）** |
| **OrbitX2V (`fast` + StepCache)** | — | **`108.4 s` (`2.06×–2.42×`)** | **`14.7 GiB`** | **`16.6 GiB`** | — |

*\*`mmgp` 面对混合精度 SDNQ UINT4 需加 `_lock_dtype=None` 兼容补丁；`LightX2V` 上游对 LingBot CPU offload/SDNQ 抛 `NotImplementedError`，此处直接挂载其原生 `ContiguousBlockTransfer` 测试。OrbitX2V 当前代价是流式分片加载偏慢（`53–69 s` vs `10–14 s`）。完整测试口径与数据见 [`docs/FRAMEWORK_COMPARISON.md`](docs/FRAMEWORK_COMPARISON.md)。*

### 选型建议：什么场景该选 OrbitX2V？
- **优先选 `OrbitX2V`**：在 **单卡 `12–48 GB` 显存 + `30–64 GB` 有限宿主内存** 上运行 **30B–114B 细粒度视频/音视频 MoE 模型**（原生 `UINT4`/`NVFP4` 零编译，严守显存与内存双预算）。
- **优先选 `mmgp` (`Wan2GP`)**：需要对**通用稠密 Diffusers 管线**（Flux、Wan、Hunyuan 等）一行代码快速接入卸载、且不想写模型专属 MoE 适配器的场景。
- **优先选 `LightX2V` / `vLLM-Omni` / `SGLang`**：**多卡集群 Serving**（TP/SP/Ulysses）或全显存运行 4 步蒸馏稠密模型的场景。

---

## 核心技术点

1. **专家粒度分层流式与延迟 DMA 等待**：热专家常驻 GPU Tier-1 显存，冷专家通过双缓冲 Tier-2 锁页内存环异步预取，并将拷贝同步点后移至 Attention 之后、MoE 之前（单卡 RTX 4090 `540p` 下 H2D 等待仅 `0.001 ms`）。
2. **零解包原生量化 Triton 算子栈与硬件自适应融合**：无需预先反量化即可直接执行 `UINT4` / `NVFP4` 分组矩阵乘；启动时自动探测显卡算力、cgroup 内存上限与注意力后端速度（支持完全无损 `exact` 与条件 FP8 `fast` 模式），并将融合算子省下的 DiT 激活显存直接回补给 Tier-1 专家缓存槽（`RTX 5060 Ti 16GB` 上槽位翻倍 `2.0×`）。
3. **精确 4 KiB 页对齐锁页内存池**：绕开 PyTorch 锁页分配器的 2 的幂次向上取整膨胀，直接调用 `cudaHostRegister` 锁定精确大小的 4 KiB 对齐内存页块，防止 `30–32 GiB` 小内存机器在模型加载或运行期 OOM。
4. **Diffusion 原生 StepCache 与轨迹感知冷尾裁剪**：将 StepCache 历史状态卸载至宿主内存实现零显存增量跳步（`1.6–1.9×` 加速），并支持按路由热力分布裁剪极低频冷专家，将 MAGI-2 宿主锁页内存压低 `65%`。

---

## 核心性能指标与硬件需求

| 模型与配置 | 分辨率 | GPU 峰值显存 | 宿主内存（锁页 / Cgroup 峰值） | 推理速度 |
| :--- | :---: | :---: | :---: | :--- |
| `LingBot-30B` · RTX 4090 `<12G` | `25f @ 832×480` | `10.0 GiB` NVML | `~12.3 GiB` 锁页 | `79.5 s`（`SSIM 0.968`） |
| `LingBot-30B` · 真实 `RTX 5060 Ti 16G`（`v0.3.0` fast） | `73f @ 832×480` | `14.6 GiB` NVML | `13.5 GiB` cgroup（`30 GiB` 主机） | **`284.3 s` 去噪**（提速 `1.62×`） |
| `LingBot-30B` · 真实 `RTX 5060 Ti 16G`（3 镜头） | `219f @ 832×480` | `13.7 GiB` NVML | `17.5 GiB` cgroup（`30 GiB` 主机） | `554.0 s` / 镜头（均摊） |
| `MAGI-2-114B` · 单卡 `24G` 显存探针 (`272p`，仅 4 步显存可行性测试)* | `448×256` 音画 | `20.0 GiB` alloc | `52.9 GiB` 锁页 | `10.3 s/step` |
| `MAGI-2-114B` · 单卡 `48G` StepCache (`540p`) | `896×512` 音画 | `43.3 GiB` alloc | `37.2 GiB` 锁页 | `29.8 s/step`（相对无损 `1.86×`） |
| `MAGI-2-114B` · 单卡 `48G` 裁剪 60% (`540p`) | `896×512` 音画 | `43.5 GiB` alloc | **`13.0 GiB` 锁页 (-65%)** | `29.9 s/step`（`1.85×`） |
| `MAGI-2-114B` · 双卡 `48G PP=2` StepCache (`540p`) | `896×512` 音画 | `43.2 / 33.9 GiB` | `10.0 GiB` 锁页（`5.7 + 4.4 GiB`） | **`23.0 s/step`（`2.41×`）** vs `96G` 基线 |

**推荐硬件配置（`GPU 显存 + 宿主内存 RAM`）**：
- **LingBot-30B（`12–24 GB 显存 + >= 32 GB 宿主内存`）**：`12–16 GB` 卡已在 `30 GiB` 内存机器 `0` swap 跑通；`24 GB` 卡（RTX 3090 / 4090）可分配更大 Tier-1 热专家槽位，出片速度更快。
- **MAGI-2-114B（`单卡 / 双卡 48 GB 显存`）**：无损 `540p` 需 `48 GB 显存` + **`>= 64 GB` 宿主内存**；开启 `Pruned-60%`（`13.0 GiB` Tier-2 锁页）后 **`>= 32 GB` 宿主内存**即可运行。
- **已知局限性（实事求是说明）**：
  - *\*`MAGI-2` `24G / 272p`（`448×256`）仅作 **4 步显存边界探针**验证：`MAGI-2-preview` 原生 `272p` 分辨率实片偏暗模糊、**不具备实用出片画质**，因此不推荐 24G 卡强跑 MAGI-2；`114B` 实用画质门限是 **单卡 / 双卡 `48 GB` 跑 `540p`**。*
  - *`30 GiB` 小内存宿主上，LingBot-30B 的单线程分片流式加载需 `53–69 s`（比高内存机器下 `mmgp` / `LightX2V` 预加载的 `10–14 s` 慢）。*
  - *目前两个模型均需 `>= 32 GB` 系统内存（MAGI-2 需启用 `Pruned-60%`）以存放 Tier-2 锁页冷专家。*

---

## 快速开始

```bash
pip install -e .

# 查看内置预设与本机 GPU + 宿主内存容量探测
orbit-x2v info

# 在 <12 GB 或 <16 GB 显存上运行 LingBot-30B
orbit-x2v run --preset configs/lingbot_fastcache_16g.json --prompt-file prompt.json --output outputs/out.mp4

# 纯 CPU 规划 MAGI-2-114B 单卡 48G / 双卡 PP=2 显存与宿主内存预算
orbit-x2v magi2-plan --paradigm single --vram-budget-gb 44 --activation-reserve-gb 12.0
orbit-x2v magi2-plan --paradigm dual_pp --split-layer 22 --vram-budget-gb 44 --vram-budget-gb-gpu1 38
```

如需在 ComfyUI 中拖拽使用，请安装独立节点仓库：[`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)。

**第三方权重兼容性与扩展方式**：
- **同架构第三方权重**：基于已支持底座的社区微调版、LoRA 合并权重及第三方 `safetensors` / `SDNQ-UINT4` / `NVFP4` 权重均可**直接开箱运行**，无需重打包。
- **新 MoE 架构接入**：可直接复用 `orbit_x2v` 导出的通用运行时原语（`TieredExpertStore`、`LayerStreamingEngine`、`ExactPinnedPool`、`AdaptiveStepCache` 及 Triton 融合算子），仅需编写轻量 Adapter（约 `150–300` 行）即可接入。

---

## 后续优化计划与路线图（`v0.4.0+`）

1. **声明式通用 `GenericSafetensorsMoEAdapter`**：通过配置文件模板直接映射第三方 BF16/FP8/INT4/NVFP4 `safetensors` MoE 权重与 Router，做到新模型免写 Python 适配代码即可接入分层卸载。
2. **在线动态热点专家重排**：基于运行时实时路由统计动态调整各层 Tier-1 显存驻留专家，无需离线跑轨迹画像即可消除时间步/提示词漂移带来的命中率下降。
3. **按需冷专家 DMA**：在发起 PCIe H2D 传输前动态过滤本层/本步 `0`-token 冷专家，进一步降低总线传输流量。
4. **动态冷尾裁剪与重路由**：在线丢弃极低频长尾冷专家路由并将门控权重重归一化至已驻留热专家，在更严苛的宿主内存预算下兼顾速度与画质。
5. **1080p Stage-2 精修卸载**：将 MAGI-2 `1920×1088` Stage-2 Refiner 显存峰值压入单卡 `48 GB` 预算内，并持续扩展对更多视频/音视频 MoE 架构的支持。

**详细技术报告与数据**：[`FRAMEWORK_COMPARISON.md`](docs/FRAMEWORK_COMPARISON.md) · [`RELEASE_NOTES_v0.3.0.md`](docs/RELEASE_NOTES_v0.3.0.md) · [`DEMO_ARCHIVE.md`](docs/DEMO_ARCHIVE.md) · [`DENSE_AND_SPARSE_OVERVIEW.md`](docs/DENSE_AND_SPARSE_OVERVIEW.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`v0.3.0_baselines.json`](benchmarks/v0.3.0_baselines.json)

**开源协议**：本项目源码基于 [Apache-2.0](LICENSE) 开源；所加载的第三方模型权重须分别遵守各自上游许可证。

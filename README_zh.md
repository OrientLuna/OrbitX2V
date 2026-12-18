<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbitx2v_logo_light.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbitx2v_logo_dark.png">
    <img alt="OrbitX2V" src="assets/brand/orbitx2v_logo_dark.png" width="420">
  </picture>

  <p><strong>在消费级显卡上运行大型视频生成模型。</strong></p>

  <p>
    <a href="docs/RELEASE_NOTES_v0.6.1_zh.md">v0.6.1</a>
    &nbsp;·&nbsp;
    <a href="#quickstart">快速开始</a>
    &nbsp;·&nbsp;
    <a href="https://github.com/OrientLuna/ComfyUI-OrbitX2V">ComfyUI 节点</a>
    &nbsp;·&nbsp;
    <a href="README.md">English</a>
  </p>

  <a href="#benchmarks">
    <picture>
      <source media="(prefers-color-scheme: light)" srcset="assets/brand/hero_v061_light.png">
      <source media="(prefers-color-scheme: dark)" srcset="assets/brand/hero_v061_dark.png">
      <img src="assets/brand/hero_v061_dark.png"
           width="900"
           alt="物理 10 GB 显卡端到端跑通 HunyuanVideo 1.5（6.33 GiB）、Wan2.2 A14B（7.02 GiB）、MiniMini-H3 + DWD（8.40 GiB）；同一 LTX-2.5 22B 模型自适应解码提速 28.9%、峰值显存降低 41.6%">
    </picture>
  </a>
</div>

OrbitX2V 是面向 ComfyUI 的视频与音视频生成推理引擎，也支持通过命令行运行。

- **按显存自动加载。** `ownership_mode="auto"` 在显存充裕时交给 ComfyUI 原生管理，显存紧张时自动切换到流式加载，最低支持物理 10 GB 显卡。
- **按显存自适应解码。** `OrbitX2VFastVAEDecode` 根据实时可用显存优先选择全空间时间分块而非小空间碎块，遇到显存不足时逐级安全退避。

<a id="demos"></a>

## 效果演示

**一张 RTX 5060 Ti，16 GB 显存。**

| LTX-2.5 22B | MiniMini-H3 FL2VA |
| :---: | :---: |
| <img src="assets/gifs/v061_ltx25_16g_1536p.gif" width="400" alt="LTX-2.5 22B 两阶段视频生成"> | <img src="assets/gifs/v061_h3_blacksmith_16g.gif" width="400" alt="MiniMini-H3 打铁音视频生成预览"> |
| 1536 × 896 · 97 帧 | 1024 × 576 · 124 帧 |
| 两阶段视频生成 | 5 秒音视频生成，GIF 为无声预览 |

### MiniMax-H3 量化 VAE 画质与显存对照

832 × 480 · 90 帧

| FP16 参考 | INT8-ConvRot |
| :---: | :---: |
| <img src="assets/grids/v061_vae_fp16.jpg" width="400" alt="FP16 VAE 参考画面"> | <img src="assets/grids/v061_vae_int8.jpg" width="400" alt="INT8-ConvRot VAE 解码画面"> |
| 13.85 s · 5.40 GiB | **3.85 s · 2.47 GiB** |

INT8-ConvRot 相对 FP16 参考画面的 PSNR 为 34.11 dB。

[查看完整演示与原始视频 →](docs/DEMO_ARCHIVE_zh.md)

<a id="quickstart"></a>

## 快速开始

使用 ComfyUI？直接安装 [官方节点插件](https://github.com/OrientLuna/ComfyUI-OrbitX2V)，导入示例工作流即可开始。

### 命令行

需要 NVIDIA CUDA 环境、ComfyUI 和对应模型权重：

```bash
pip install -U orbit-x2v
orbit-x2v probe --human
```

在仓库根目录执行以下命令（以 [MiniMini-H3 FL2VA](https://huggingface.co/OrientLuna/MiniMini-H3-FL2VA) 为例，替换权重与工作目录路径）：

```bash
orbit-x2v dense \
  --preset configs/minimini_h3_fl2va_svdq_16g.json \
  --models-dir /path/to/models/minimax-h3 \
  --comfyui-root /path/to/ComfyUI \
  --first-frame keyframe.png \
  --prompt "A blacksmith strikes glowing iron in a dimly lit forge." \
  --output outputs/fl2va_out.mp4
```

生成结果保存至 `outputs/fl2va_out.mp4`；如需排查回退行为，可在控制台日志中搜索 `[orbit:perf]`。

<a id="models-hardware"></a>

## 支持的模型与硬件

| 模型家族 | 已验证硬件示例 | 生成任务 |
| :--- | :--- | :--- |
| MiniMax-H3 / MiniMini-H3 | 10 GB、16 GB、20 GB | 视频、音视频、参考生成与精修 |
| LTX-2.5 22B | 16 GB、48 GB | 两阶段视频生成 |
| Wan2.2 A14B | 10 GB、16 GB | 双专家视频生成 |
| HunyuanVideo 1.5 | 10 GB、16 GB | 文生视频、图生视频 |
| LingBot-30B | 16 GB、128 GB 统一内存 | 多镜头视频生成 |
| MAGI-2-114B | 1 × 48 GB、2 × 48 GB | 音视频生成 |

表中为特定权重与配置下的实测示例。显存需求随量化方式、分辨率和帧数变化；模型推理目前需要 CUDA。

[模型兼容性](docs/COMPATIBILITY_MATRIX_zh.md) · [完整硬件矩阵](docs/HARDWARE_MATRIX_zh.md)

<a id="benchmarks"></a>

## 实测性能

### 低显存与紧内存下限实测（物理 10 GB · 模拟 12 GB* · 紧主机内存）

| 环境与测试项 | 配置与模型 | 实测峰值 / 结果 |
| :--- | :--- | :--- |
| 物理 10 GB 独显（CMP 90HX） | HunyuanVideo 1.5 FP8 · 832 × 480 · 33 帧 | **6.33 GiB** 采样峰值，159.8 s 端到端通过 |
| 物理 10 GB 独显（CMP 90HX） | Wan2.2 A14B FP8 · 832 × 480 · 33 帧 | **7.02 GiB** 采样峰值，双专家端到端通过 |
| 物理 10 GB 独显（CMP 90HX） | MiniMini-H3 SVDQ + pi-H3 DWD | **8.40 GiB** 端到端；FL2VA SVDQ 自动流式（5.00 GiB，0 MiB 残留） |
| 模拟 12 GB* / 10 GB* 显存压测 | `VramOccupierGuard` 生命周期与 OOM 退避矩阵 | **33/33 项全通过**；12 GB* 下 FL2VA 峰值 **8.08 GiB**，NVFP4 端到端通过 |
| 20–32 GB 紧主机内存 | LTX-2.5 22B（1536 × 896）& LingBot-30B 3 阶段 CLI | LTX 宿主峰 **17.01 GiB** RSS；LingBot **6.42 GiB** RSS 零 Swap |

\* 标有 `*` 的档位通过 `VramOccupierGuard` 在物理 16 GB 显卡上模拟显存上限测得。

### 自适应 VAE 解码（RTX 5060 Ti · 16 GB）

| 模型与配置 | 热态解码耗时 | 峰值分配显存 | 相对基线 |
| :--- | ---: | ---: | ---: |
| LTX-2.5 22B · 整段解码 | 39.93 s | 14.77 GiB | 基线 |
| **LTX-2.5 22B · 自适应分块** | **28.40 s** | **8.63 GiB** | **1.41×** |
| MiniMax-H3 · FP16 | 13.85 s | 5.40 GiB | 基线 |
| MiniMax-H3 · Fast 24L BF16 | 3.73 s | 3.94 GiB | 3.72× |
| **MiniMax-H3 · INT8-ConvRot** | **3.85 s** | **2.47 GiB** | **3.60×** |

MiniMax-H3 为 832 × 480、90 帧；LTX-2.5 为 1536 × 896、97 帧。LTX-2.5 自适应分块（同权重无换模）相对整段解码耗时减少 **28.9%**、峰值分配显存降低 **41.6%**。

### 量化模型直接叠加多 LoRA（不爆显存、不掉速）

常规方案在 4-bit / NVFP4 模型上挂载多个 LoRA 往往需要先反量化回 BF16（导致显存暴涨甚至 OOM），或进行耗时的离线权重合并；OrbitX2V 直接在量化层上动态叠加多个 LoRA，显存基本不变、不触发反量化。

| 配置（MiniMini-H3-NVFP4 · RTX 5060 Ti） | 采样耗时 | 峰值分配显存 | 额外耗时 |
| :--- | ---: | ---: | ---: |
| 原始底座 | 246.37 s | 12.11 GiB | — |
| 叠加 1 个 LoRA | 255.05 s | 12.11 GiB | +3.5% |
| **叠加 2 个 LoRA** | **255.46 s** | **12.03 GiB** | **+3.7%** |

[查看 NVFP4 模型与样例](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4) · [查看 v0.6.1 完整实测报告 →](docs/RELEASE_NOTES_v0.6.1_zh.md)

<a id="docs"></a>

## 文档

| 使用 | 技术 |
| :--- | :--- |
| [ComfyUI 节点与工作流](https://github.com/OrientLuna/ComfyUI-OrbitX2V) | [引擎架构](docs/ARCHITECTURE_zh.md) |
| [模型兼容性](docs/COMPATIBILITY_MATRIX_zh.md) | [硬件矩阵](docs/HARDWARE_MATRIX_zh.md) |
| [演示与视频归档](docs/DEMO_ARCHIVE_zh.md) | [更新日志](CHANGELOG.md) |

源码采用 [Apache-2.0](LICENSE) 许可证。模型权重遵循各自的上游许可证。

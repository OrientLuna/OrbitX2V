<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbitx2v_logo_light.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbitx2v_logo_dark.png">
    <img alt="OrbitX2V" src="assets/brand/orbitx2v_logo_dark.png" width="420">
  </picture>

  <p><strong>在消费级显卡上高速运行大型视频生成模型。</strong></p>

  <p>
    <a href="docs/RELEASE_NOTES_v0.7.0_zh.md">v0.7.0</a>
    &nbsp;·&nbsp;
    <a href="#quickstart">快速开始</a>
    &nbsp;·&nbsp;
    <a href="https://github.com/OrientLuna/ComfyUI-OrbitX2V">ComfyUI 节点</a>
    &nbsp;·&nbsp;
    <a href="README.md">English</a>
  </p>

  <a href="#benchmarks">
    <picture>
      <source media="(prefers-color-scheme: light)" srcset="assets/brand/hero_v070_light.png">
      <source media="(prefers-color-scheme: dark)" srcset="assets/brand/hero_v070_dark.png">
      <img src="assets/brand/hero_v070_dark.png"
           width="900"
           alt="物理 10 GB 显卡端到端跑通 HunyuanVideo 1.5（6.33 GiB）、Wan2.2 A14B（7.02 GiB）、MiniMini-H3 + DWD（8.40 GiB）；v0.7.0 通过 Blackwell SageFP8、音画双流保护 StepCache 与自适应 VAE 解码，将 MiniMini-H3 端到端生成耗时缩短 41.8%（1.72 倍提速，28.4 dB PSNR）">
    </picture>
  </a>
</div>

OrbitX2V 是面向 ComfyUI 的视频与音视频生成推理引擎，也支持通过命令行运行。

- **最低 10 GB 物理显存端到端跑通。** `ownership_mode="auto"` 在显存充裕时交给 ComfyUI 原生管理，显存紧张时自动切至流式加载，已在物理 10 GB 显卡验证多家族端到端生成。
- **覆盖 RTX 30 / 40 / 50 系显卡与统一内存，端到端最高提速 41.8%。** 全系显卡共享预取耦合音画保护 StepCache 与自适应 VAE 解码（`OrbitX2VFastVAEDecode`），RTX 50 系可叠加 SM120 FP8 注意力；4–8 步蒸馏权重自动受保护屏蔽以保障画质。

<a id="demos"></a>

## 效果演示

**单张 RTX 5060 Ti，16 GB 显存，端到端耗时减少 41.8%。**

| 晨曦海岸高架桥（FL2VA） | 旭日站台抵达（Ref2VA 音画对话） |
| :---: | :---: |
| <img src="assets/gifs/v070_scene_d_dawn_bridge.gif" width="400" alt="末班车后续 Scene D MiniMini-H3-FL2VA NVFP4 预览"> | <img src="assets/gifs/v070_scene_e_sunrise_terminal.gif" width="400" alt="末班车后续 Scene E MiniMini-H3-Ref2VA NVFP4 英文对话预览"> |
| 832 × 480 · 124 帧 | 832 × 480 · 124 帧 |
| **161.28 s（1.72× 端到端）** · 28.42 dB PSNR | **166.07 s（1.67× 端到端）** · 英文语音唇形同步 |

### 1.72× 提速下的画质保真对照（`MiniMini-H3-FL2VA NVFP4`，20 步）

832 × 480 · 124 帧 · 同种子、同提示词与同首帧

| 基线（精确 SDPA + FP16 VAE） | v0.7.0（SageFP8 + AV 保护缓存 + FastVAE） |
| :---: | :---: |
| <img src="assets/grids/v070_scene_d_base.jpg" width="400" alt="Scene D 基线渲染画面"> | <img src="assets/grids/v070_scene_d_v070.jpg" width="400" alt="Scene D v0.7.0 组合加速渲染画面"> |
| 276.89 s 端到端 | **161.28 s 端到端（−41.8%）** |

相对基线画面保持 **28.42 dB** PSNR（`MAE 0.0217`），同时解码峰值显存降至 **2.47 GiB**。

[查看完整演示与原始视频 →](docs/DEMO_ARCHIVE_zh.md)

<a id="quickstart"></a>

## 快速开始

使用 ComfyUI？直接安装 [官方节点插件](https://github.com/OrientLuna/ComfyUI-OrbitX2V)，并在 `OrbitX2VLoadDiT` 中按需开启 `sage_fp8_attention` 与 `step_cache_thresh`。

### 命令行

需要 NVIDIA CUDA 环境、ComfyUI 和对应模型权重：

```bash
pip install -U orbit-x2v
orbit-x2v probe --human
```

在仓库根目录执行以下命令（以 [MiniMini-H3-NVFP4](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4) 为例，替换权重与路径）：

```bash
orbit-x2v dense \
  --preset configs/minimini_h3_fl2va_svdq_16g.json \
  --models-dir /path/to/models/minimax-h3 \
  --comfyui-root /path/to/ComfyUI \
  --first-frame keyframe.png \
  --prompt "A train conductor looks over a coastal viaduct at dawn." \
  --output outputs/fl2va_out.mp4
```

生成结果保存至 `outputs/fl2va_out.mp4`；如需排查底层执行路径或回退原因，可在控制台日志中搜索 `[orbit:perf]`。

<a id="models-hardware"></a>

## 支持的模型与硬件

| 模型家族 | 已验证硬件示例 | 生成任务 |
| :--- | :--- | :--- |
| MiniMax-H3 / MiniMini-H3 | 10 GB、12 GB*、16 GB、20 GB | 视频、音视频、参考生成与精修 |
| LTX-2.5 22B | 16 GB、48 GB | 两阶段视频生成 |
| Wan2.2 A14B | 10 GB、16 GB | 双专家视频生成 |
| HunyuanVideo 1.5 | 10 GB、16 GB | 文生视频、图生视频 |
| LingBot-30B | 16 GB、128 GB 统一内存 | 多镜头视频生成 |
| MAGI-2-114B | 1 × 48 GB、2 × 48 GB | 音视频生成 |

表中为特定权重与配置下的实测示例；模型推理目前需要 CUDA。

[模型兼容性](docs/COMPATIBILITY_MATRIX_zh.md) · [完整硬件矩阵](docs/HARDWARE_MATRIX_zh.md)

<a id="benchmarks"></a>

## 实测性能

### 低显存与紧内存下限实测（物理 10 GB · 模拟 12 GB* · 紧主机内存）

| 环境与测试项 | 配置与模型 | 实测峰值 / 结果 |
| :--- | :--- | :--- |
| 物理 10 GB 独显（CMP 90HX） | HunyuanVideo 1.5 FP8 · 832 × 480 · 33 帧 | **6.33 GiB** 采样峰值，159.8 s 端到端通过 |
| 物理 10 GB 独显（CMP 90HX） | Wan2.2 A14B FP8 · 832 × 480 · 33 帧 | **7.02 GiB** 采样峰值，双专家端到端通过 |
| 物理 10 GB 独显（CMP 90HX） | MiniMini-H3 SVDQ + pi-H3 DWD | **8.40 GiB** 端到端；FL2VA SVDQ 自动流式（5.00 GiB，0 MiB 残留） |
| 模拟 12 GB* / 10 GB* 显存压测 | 显存上限生命周期与 OOM 退避矩阵 | **33/33 项全通过**；12 GB* 下 FL2VA 峰值 **8.08 GiB**，NVFP4 端到端通过 |
| 20–32 GB 紧主机内存 | LTX-2.5 22B（1536 × 896）& LingBot-30B 3 阶段 CLI | LTX 宿主峰 **17.01 GiB** RSS；LingBot **6.42 GiB** RSS 零 Swap |

\* 标有 `*` 的档位在物理 16 GB 显卡上模拟显存上限测得。

### v0.7.0 注意力 + AV 保护 StepCache + 快速解码（RTX 5060 Ti · 16 GB）

| 实测场景（MiniMini-H3 NVFP4 · 832 × 480） | 基线 | 优化后 | 实测收益 |
| :--- | :---: | :---: | :--- |
| 晨曦高架桥（FL2VA · 124 帧 · 20 步） | 276.89 s | **161.28 s** | **端到端 1.72×**（DiT **1.67×**，VAE **3.48×**，**28.42 dB** PSNR） |
| 旭日站台（Ref2VA 音画 · 124 帧 · 20 步） | 276.93 s | **166.07 s** | **端到端 1.67×**（触发 6 次音频否决，`RMS 0.1442` 对话清晰） |
| 流式预取耦合微基准（`keep=16/50` · 10 步） | 121.47 s | **50.61 s** | **2.40×**（节省 **42.65 GiB** H2D 搬运，未命中开销 +0.98%） |
| 蒸馏模型防误触发校验（FastH3-Omni 8 步） | — | **108.25 s** | `vsa_gate_active` 与短步保护同时生效（`0` 步跳过） |

### 自适应 VAE 解码与量化多 LoRA 叠加（RTX 5060 Ti · 16 GB）

| 实测项目 | 基线 | 优化后 | 结果 |
| :--- | ---: | ---: | :--- |
| LTX-2.5 22B VAE 解码（1536 × 896，97 帧） | 39.93 s（14.77 GiB） | **28.40 s（8.63 GiB）** | **提速 28.9%**，**峰值显存 −41.6%** |
| MiniMax-H3 VAE 解码（832 × 480，90 帧） | 13.85 s（5.40 GiB） | **3.85 s（2.47 GiB）** | **3.60× 提速**，**34.11 dB** PSNR |
| NVFP4 叠加 2 个 LoRA（零反量化） | 246.37 s（12.11 GiB） | **255.46 s（12.03 GiB）** | **耗时仅增 3.7%**，`0` 次权重反量化 |

[获取 MiniMini-H3-NVFP4 模型与样例](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4) · [查看 v0.7.0 完整更新说明与跨家族实测 →](docs/RELEASE_NOTES_v0.7.0_zh.md)

<a id="docs"></a>

## 文档

| 使用 | 技术 |
| :--- | :--- |
| [ComfyUI 节点与工作流](https://github.com/OrientLuna/ComfyUI-OrbitX2V) | [引擎架构](docs/ARCHITECTURE_zh.md) |
| [模型兼容性](docs/COMPATIBILITY_MATRIX_zh.md) | [硬件矩阵](docs/HARDWARE_MATRIX_zh.md) |
| [演示与视频归档](docs/DEMO_ARCHIVE_zh.md) | [更新日志](CHANGELOG.md) |

源码采用 [Apache-2.0](LICENSE) 许可证。模型权重遵循各自的上游许可证。

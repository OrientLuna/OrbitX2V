<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbitx2v_logo_light.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbitx2v_logo_dark.png">
    <img alt="OrbitX2V" src="assets/brand/orbitx2v_logo_dark.png" width="420">
  </picture>

  <p><strong>在消费级显卡上运行视频与音视频生成模型。</strong></p>

  <p>
    <a href="docs/RELEASE_NOTES_v0.9.2_zh.md">v0.9.2</a>
    &nbsp;·&nbsp;
    <a href="#quickstart">快速开始</a>
    &nbsp;·&nbsp;
    <a href="https://github.com/OrientLuna/ComfyUI-OrbitX2V">ComfyUI 节点</a>
    &nbsp;·&nbsp;
    <a href="README.md">English</a>
  </p>

  <a href="#benchmarks">
    <picture>
      <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbit_hero_v090_light.png">
      <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbit_hero_v090_dark.png">
      <img src="assets/brand/orbit_hero_v090_dark.png"
           width="840"
           alt="OrbitX2V v0.9.0 Sol-Attn DiT 仅采样耗时对比：RTX 5060 Ti 16 GB 249.89 s → 117.05 s，RTX 4090 D 24 GB 89.35 s → 42.82 s">
    </picture>
  </a>
</div>

- **新增零 ComfyUI 依赖流式量化引擎（`v0.9.1–v0.9.2`）。** 支持在消费级显卡与 31–32 GiB 内存上将 `MiniMax-H3`、`LTX-2.5 22B`、`Wan2.2 14B`、`HunyuanVideo 1.5` 量化为原生 ComfyUI 兼容的 `W4A8`/`W6A8`/`NVFP4` 权重，具备零 `mmap` 读取、零拷贝预留对齐写入、GPU ConvRot + 融合 Triton LDLQ、**`VRAM → 内存 → SSD` 三级缓存**、**单次顺序逐块回放（`LTX-2.5 22B` 外推 `5.86×` 提速、`9.4×` 降读盘）**、RAM 优先零落盘状态存储与透明 `io_estimate` 读写预估。详见 [量化引擎指南](docs/QUANTIZATION_ENGINE.md)。
- **新增 `Sol-Attn` / `SLA` / `VSA2` 稀疏注意力（`DiT only`）。** 同权重 `832×480`、124 帧、20 步：`RTX 5060 Ti` `249.89 s → 117.05 s`、`RTX 4090 D` `89.35 s → 42.82 s`、`RTX 3080 20 GB`（Harness）`571.79 s → 106.35 s`（注意：稀疏注意力可能改变构图与运动轨迹）。
- **10 GB 物理显存也能生成视频。** 按块流式加载已在 10 GB 物理显存显卡（CMP 90HX）上跑通 HunyuanVideo 1.5、Wan2.2 A14B 和 MiniMini-H3 FL2VA 的指定工作流。
- **一个引擎，多种模型和入口。** 在 ComfyUI、命令行或终端界面（TUI）运行 MiniMax-H3 家族、LTX-2.5、HunyuanVideo 1.5 和 Wan2.2。社区权重在架构与格式受支持时也可直接使用。

<a id="demos"></a>

## 效果演示

### RTX 5060 Ti · 16 GB

832 × 480 · 124 帧 · 20 步

| 晨曦海岸高架桥（FL2VA 首尾帧） | 旭日站台抵达（Ref2VA 角色参考音画） |
| :---: | :---: |
| <img src="assets/gifs/v070_scene_d_dawn_bridge.gif" width="400" alt="Scene D MiniMini-H3-FL2VA NVFP4 预览"> | <img src="assets/gifs/v070_scene_e_sunrise_terminal.gif" width="400" alt="Scene E MiniMini-H3-Ref2VA NVFP4 英文对话预览"> |
| **164.09 s** · SageFP8 + AV StepCache + Comfy-Org INT8-ConvRot VAE | **166.07 s** · 英文对白与口型同步；音频保护阻止了 6 次跳步 |

GIF 不包含音轨，带声原片可前往 [Hugging Face 模型仓](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4) 查看。

<a id="models-hardware"></a>

## 支持的模型与硬件

MiniMax-H3、LTX-2.5、HunyuanVideo 1.5 与 Wan2.2 均同时支持 ComfyUI 节点与无头 CLI / TUI；LingBot-30B 与 MAGI-2-114B 通过 ComfyUI 或分阶段 CLI 接入。

| 模型家族 | 已验证显存与内存 | 生成任务 |
| :--- | :--- | :--- |
| MiniMax-H3 / MiniMini-H3 | 10 GB、12 GB（模拟限额）、16 GB、20 GB、24 GB | 视频、音视频、参考生成与精修 |
| LTX-2.5 22B | 16 GB、24 GB、48 GB | 音画同出、两阶段视频生成 |
| HunyuanVideo 1.5 | 10 GB、16 GB、24 GB | 文生视频、图生视频 |
| Wan2.2 A14B | 10 GB、16 GB | 双专家视频生成 |
| LingBot-30B | 16 GB、128 GB 统一内存 | 多镜头视频生成 |
| MAGI-2-114B | 1 × 48 GB、2 × 48 GB | 音视频生成 |

表中为特定权重与配置下的实测示例；模型推理目前需要 CUDA。

[模型兼容性](docs/COMPATIBILITY_MATRIX_zh.md) · [完整硬件矩阵](docs/HARDWARE_MATRIX_zh.md)

<a id="quickstart"></a>

## 快速开始

需要 NVIDIA CUDA 环境、ComfyUI 与对应模型权重：

```bash
pip install -U orbit-x2v
orbit-x2v probe --human

export ORBIT_MODELS_DIR=/path/to/models
export ORBIT_COMFYUI_DIR=/path/to/ComfyUI
```

**ComfyUI 节点**

安装官方插件 [ComfyUI-OrbitX2V](https://github.com/OrientLuna/ComfyUI-OrbitX2V)，按工作流选择模型权重与加速选项即可。

**命令行（指定模型与提示词）**

```bash
orbit-x2v job quick \
  --model "$ORBIT_MODELS_DIR/patch055/triprism_fullwidth_mixed_w6_w4_svdq32_distilled.safetensors" \
  --prompt "A coastal commuter train crossing a sunlit steel viaduct above turquoise morning waves." \
  --no-stay
```

推理中可按 `Ctrl+C` 取消；可复用的 JSON 任务模板见 [Playbooks 指南](playbooks/README.md)。

**像素风 TUI**

```bash
orbit-x2v tui
```

**流式量化（`v0.9.1`）**

```bash
orbit-x2v quantize plan model_bf16.safetensors --solver rtn --format w4a8 --output-dir ./out
orbit-x2v quantize run model_bf16.safetensors -o ./out/model_w4a8.safetensors --solver rtn --format w4a8 --resume --emit-card ./out/MODEL_CARD_SNIPPET.md
```

*使用 OrbitX2V 制作并公开发布量化模型时，欢迎在模型卡中顺手添加 `orbit-x2v` 标签或下方徽章，方便社区复现与检索（[浏览社区量化模型](https://huggingface.co/models?other=orbit-x2v)）——完全自愿，遵循 Apache-2.0：*

```markdown
[![Quantized with OrbitX2V](https://img.shields.io/badge/Quantized%20with-OrbitX2V-0F172A?style=flat-square)](https://github.com/OrientLuna/OrbitX2V)
```

<p align="center">
  <img src="assets/tui/v080_tui_preview.png" width="760" alt="OrbitX2V 像素风 TUI 实时预览界面"><br>
  <sub>终端内实时扩散预览、采样进度与硬件状态</sub>
</p>

<a id="benchmarks"></a>

## 实测性能

### `v0.9.1` 流式量化引擎（零 `mmap` · 消费级显卡与 31 GiB 内存）

| 负载与环境 | 基线 | 优化后 / 实测 | 内存与说明 |
| :--- | ---: | ---: | :--- |
| `LTX-2.5 22B BF16`（`39.13 → 14.36 GiB`，`rtn w4a8`）· `RTX 3080 20 GB + 31 GiB RAM` | `write_s 33.43 s` | **总计 `115.87 s`**（`write_s 4.293 s`，NVMe `7.8×`） | `copied_body=false`，`1.38 GiB` RSS / `0.91 GiB` 显存，`22.732 dB` SQNR |
| `LTX-2.5 22B BF16`（`39.13 GiB`，`NVMe Tier-3` 单步校准冒烟，`prefetch=1`）· `31 GiB RAM` | OOM（需 `> 40 GiB` RAM） | **`54.82 s`**（`48` 块，读取 `35.30 GiB`） | `VmHWM 9.37 GiB`，`VmSwap 0 kB`，`5.48 GiB` 显存，`checkpoint_mmaps=0` |
| `Wan2.2 Fun-VACE 14B` FP8（零 `mmap` A/B）· `RTX 5060 Ti 16 GB` | `17.24 GiB` RSS | **`1.10 GiB` RSS**（`-93.6%`） | `0.0 MiB` swap，输出逐字节一致（`10.44 GiB`） |
| GPU ConvRot + 融合 Triton group-16 LDLQ + FP32 Cholesky · `RTX 3080 20 GB`（单层） | `2.88 s` / `12.26 s` | **`0.215 s`**（`4096×4096`）/ **`1.640 s`**（`4096×16384`） | `13.3×` / `7.5×`，`ΔSQNR = 0.00001 dB` |

### `v0.9.0` 稀疏注意力同权重实测（`DiT only` · 832×480 · 124 帧 · 20 步）

| 显卡与权重 | SDPA 基线 | `Sol-Attn (tau=1.0)` | 峰值显存 | 备注 |
| :--- | ---: | ---: | ---: | :--- |
| `RTX 5060 Ti 16 GB` · `FL2VA NVFP4` | 249.89 s | **117.05 s** | 13.11 GiB | `dense_blocks=0–1`，`20.72 dB` PSNR |
| `RTX 4090 D 24 GB` · `FL2VA SVDQ` | 89.35 s | **42.82 s** | 11.36 GiB | `12.83 dB` PSNR（存在构图/轨迹漂移） |
| `RTX 3080 20 GB` · `FL2VA SVDQ`（Harness） | 571.79 s | **106.35 s** | 11.50 GiB | Harness 对照 |

### 物理 10 GB 显卡实测（CMP 90HX 10 GB）

| 模型与配置 | 采样峰值与端到端耗时 |
| :--- | :--- |
| HunyuanVideo 1.5 FP8 · 832 × 480 · 33 帧 | **6.33 GiB** 采样峰值 · 159.8 s 端到端 |
| Wan2.2 A14B FP8 · 832 × 480 · 33 帧 | **7.02 GiB** 采样峰值 · 双专家端到端通过 |
| MiniMini-H3 FL2VA SVDQ · 832 × 480 · 56 帧 | **7.46 GiB** 采样峰值 · 241.13 s 端到端 |
| MiniMini-H3 FL2VA SVDQ + pi-H3 DWD · 640 × 384 · 22 帧 | **8.40 GiB** 采样峰值 · 50.73 s 端到端 |

### LoRA 挂载、DiT 采样与 VAE 解码（RTX 5060 Ti · 16 GB）

| 测试项 | 配置 A | 配置 B | 测量范围 |
| :--- | ---: | ---: | :--- |
| MiniMini-H3 FL2VA NVFP4（832×480，124 帧，20 步） | 249.89 s（SDPA） | **197.02 s**（SageFP8） | 仅 DiT 采样阶段，同权重对照 |
| MiniMini-H3 FL2VA v1.0（1024×576，124 帧，20 步） | 基线 | **1.61×**（SageFP8 + AV StepCache） | 端到端，同权重对照（28.73 dB PSNR） |
| LTX-2.5 22B 分块 VAE 解码（1536×896，97 帧） | 39.93 s（14.77 GiB） | **28.40 s（8.63 GiB）** | 仅 VAE 解码（耗时 −28.9%，解码阶段显存 −41.6%） |

### MiniMini-H3 NVFP4 端到端耗时（RTX 5060 Ti · 16 GB）

| 测试项 | FP16 VAE 基线 | SageFP8 + AV StepCache + Comfy-Org INT8-ConvRot VAE | 备注 |
| :--- | ---: | ---: | :--- |
| Scene D（FL2VA，832×480，124 帧，20 步） | 278.27 s | **164.09 s** | 端到端 |
| Scene E（Ref2VA，832×480，124 帧，20 步） | 276.93 s | **166.07 s** | 端到端，音频保护阻止了 6 次跳步 |

*H3，90 帧，仅 VAE 解码*：FP16 VAE 为 13.85 s / 5.40 GiB；Comfy-Org INT8-ConvRot VAE 为 3.85 s / 2.47 GiB。

### 24 GB 实测（RTX 4090 D · 24 GB）

| 实测项 | 配置 | 耗时与峰值显存 |
| :--- | :--- | :--- |
| TriPrism 8 步（命令行） | 960 × 544 · 65 帧 | **98.77 s** · 15.17 GiB |
| LTX-2.5 22B 音画（Playbook） | 768 × 448 · 65 帧 · 8 步 | **83.86 s** · 20.32 GiB |
| HunyuanVideo 1.5 480p 蒸馏（Playbook） | 832 × 480 · 49 帧 | **59.05 s** · 9.26 GiB |
| ComfyUI · `OrbitX2VFastVAEDecode` | 640 × 384 · 22 帧 | 解码 **1.06 s** · 3.50 GiB（0 OOM 重试） |

完整量化/校准数据与如实负向结果见 [v0.9.1 更新说明](docs/RELEASE_NOTES_v0.9.1_zh.md) 与 [量化引擎指南](docs/QUANTIZATION_ENGINE.md)；模拟限额压测与紧主机内存数据见 [完整硬件矩阵](docs/HARDWARE_MATRIX_zh.md)；`v0.8.0` 新增的无头内核与中断回收说明见 [v0.8.0 更新说明](docs/RELEASE_NOTES_v0.8.0_zh.md)。

<a id="docs"></a>

## 文档

| 使用 | 技术 |
| :--- | :--- |
| [ComfyUI 节点与工作流](https://github.com/OrientLuna/ComfyUI-OrbitX2V) | [引擎架构](docs/ARCHITECTURE_zh.md) |
| [Playbooks 指南](playbooks/README.md) | [硬件矩阵](docs/HARDWARE_MATRIX_zh.md) |
| [模型兼容性](docs/COMPATIBILITY_MATRIX_zh.md) | [量化引擎指南](docs/QUANTIZATION_ENGINE.md) |
| [v0.9.1 更新说明](docs/RELEASE_NOTES_v0.9.1_zh.md) | [更新日志](CHANGELOG.md) |

源码采用 [Apache-2.0](LICENSE) 许可证。模型权重遵循各自的上游许可证，配套量化权重见 [OrientLuna 模型页](https://huggingface.co/OrientLuna)。

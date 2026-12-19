<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbitx2v_logo_light.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbitx2v_logo_dark.png">
    <img alt="OrbitX2V" src="assets/brand/orbitx2v_logo_dark.png" width="420">
  </picture>

  <p><strong>在消费级显卡上高速运行大型视频与音视频生成模型。</strong></p>

  <p>
    <a href="docs/RELEASE_NOTES_v0.8.0_zh.md">v0.8.0</a>
    &nbsp;·&nbsp;
    <a href="#quickstart">快速开始</a>
    &nbsp;·&nbsp;
    <a href="https://github.com/OrientLuna/ComfyUI-OrbitX2V">ComfyUI 节点</a>
    &nbsp;·&nbsp;
    <a href="README.md">English</a>
  </p>
</div>

- **最低 10 GB 物理显存即可生成视频。** 已在 10 GB 的 CMP 90HX 上跑通 HunyuanVideo 1.5 FP8、Wan2.2 A14B FP8 与 MiniMini-H3 + DWD，显存紧张时引擎可自动启用流式加载。
- **推理引擎与量化模型权重联合优化，覆盖 RTX 30 / 40 / 50 系及 CUDA 统一内存平台。** 在 16 GB RTX 5060 Ti 上，124 帧 MiniMini-H3 FL2VA 端到端耗时缩短 **41.0%**（278.27 s → **164.09 s**，加速比 1.70×）；另在 90 帧 FastVAE 解码测试中，峰值显存由 5.40 GiB 降至 **2.47 GiB**。

<a id="demos"></a>

## 效果演示

### RTX 5060 Ti · 16 GB

832 × 480 · 124 帧 · 20 步

| 晨曦海岸高架桥（FL2VA） | 旭日站台抵达（Ref2VA 音画对话） |
| :---: | :---: |
| <img src="assets/gifs/v070_scene_d_dawn_bridge.gif" width="400" alt="Scene D MiniMini-H3-FL2VA NVFP4 预览"> | <img src="assets/gifs/v070_scene_e_sunrise_terminal.gif" width="400" alt="Scene E MiniMini-H3-Ref2VA NVFP4 英文对话预览"> |
| **164.09 s**（耗时 −41.0% · 1.70× 端到端） | **166.07 s**（英文语音唇形同步） |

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

<p align="center">
  <img src="assets/tui/v080_tui_preview.png" width="760" alt="OrbitX2V 像素风 TUI 实时预览界面"><br>
  <sub>终端内实时扩散预览、采样进度与硬件状态</sub>
</p>

<a id="benchmarks"></a>

## 实测性能

### 物理 10 GB 显存实测（最低已验证容量 · CMP 90HX，约等于 RTX 3080 10 GB）

| 模型与配置 | 峰值口径与结果 |
| :--- | :--- |
| HunyuanVideo 1.5 FP8 · 832 × 480 · 33 帧 | **6.33 GiB** 采样峰值，159.8 s 端到端通过 |
| Wan2.2 A14B FP8 · 832 × 480 · 33 帧 | **7.02 GiB** 采样峰值，双专家端到端通过 |
| MiniMini-H3 SVDQ + pi-H3 DWD · 640 × 384 · 22 帧 | **8.40 GiB** 采样峰值，50.73 s 端到端通过 |
| MiniMini-H3 FL2VA SVDQ · 832 × 480 · 56 帧 | **7.46 GiB** 采样峰值，241.13 s 端到端通过 |

### 16 GB 端到端与解码性能（RTX 5060 Ti · 16 GB）

| 实测项目 | 基线 | 优化后 | 实测收益 |
| :--- | ---: | ---: | :--- |
| MiniMini-H3 FL2VA（832 × 480，124 帧，20 步） | 278.27 s | **164.09 s** | **耗时缩短 41.0%**（加速比 1.70× · 0 回退） |
| MiniMini-H3 Ref2VA 音画（832 × 480，124 帧） | 276.93 s | **166.07 s** | **耗时缩短 40.0%**（加速比 1.67×） |
| MiniMax-H3 FastVAE 解码（832 × 480，90 帧） | 13.85 s（5.40 GiB） | **3.85 s（2.47 GiB）** | **加速比 3.60×**（34.11 dB PSNR） |
| LTX-2.5 22B VAE 解码（1536 × 896，97 帧） | 39.93 s（14.77 GiB） | **28.40 s（8.63 GiB）** | **耗时缩短 28.9%**（显存 −41.6%） |

### 24 GB 实测（RTX 4090 D · 24 GB）

| 实测项 | 配置 | 耗时与峰值显存 |
| :--- | :--- | :--- |
| TriPrism 8 步（命令行） | 960 × 544 · 65 帧 | **98.77 s** · 15.17 GiB |
| LTX-2.5 22B 音画（Playbook） | 768 × 448 · 65 帧 · 8 步 | **83.86 s** · 20.32 GiB |
| HunyuanVideo 1.5 480p 蒸馏（Playbook） | 832 × 480 · 49 帧 | **59.05 s** · 9.26 GiB |
| ComfyUI · `OrbitX2VFastVAEDecode` | 640 × 384 · 22 帧 | 解码 **1.06 s** · 3.50 GiB（0 OOM 重试） |

模拟限额压测与紧主机内存数据见 [完整硬件矩阵](docs/HARDWARE_MATRIX_zh.md)；`v0.8.0` 新增的无头内核与中断回收说明见 [v0.8.0 更新说明](docs/RELEASE_NOTES_v0.8.0_zh.md)。

<a id="docs"></a>

## 文档

| 使用 | 技术 |
| :--- | :--- |
| [ComfyUI 节点与工作流](https://github.com/OrientLuna/ComfyUI-OrbitX2V) | [引擎架构](docs/ARCHITECTURE_zh.md) |
| [Playbooks 指南](playbooks/README.md) | [硬件矩阵](docs/HARDWARE_MATRIX_zh.md) |
| [模型兼容性](docs/COMPATIBILITY_MATRIX_zh.md) | [更新日志](CHANGELOG.md) |

源码采用 [Apache-2.0](LICENSE) 许可证。模型权重遵循各自的上游许可证。

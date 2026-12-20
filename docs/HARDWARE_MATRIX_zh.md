# OrbitX2V 模型与硬件支持矩阵（`v0.8.0`）

[English](HARDWARE_MATRIX.md) | **简体中文**

本文仅收录**可在单机或明确拓扑下完整端到端出图/出音**的工作流实测数据，并严格按显存档位由低到高排列（**`10 GB` → `12 GB*` → `16 GB` → `20 GB` → `24 GB` → `48 GB` → `128 GB+` 统一内存**）；仅跑通单模块前向或空载加卸载的微基准不列入支持矩阵。

---

## 1. 消费级独显（`10–16 GB` 显存）

### 10 GB 物理独显（`sm_86`）

| 模型与配置 | 完整端到端工作流 | 调度策略与自动决策 | NVML 峰值显存 | 宿主内存与实测细节 | 状态 |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **`MiniMini-H3-FL2VA SVDQ`** + **`pi-H3 4 步 DWD`** | `640×384 × 22f`（`0.9s` 文生音画短片，4 步 + `Qwen3-VL-8B` NF4/INT8 编码） | `keep=-1` 自动扣减 DWD 头重平衡 **`18 → 9/50`**；跳过 Video VAE（DWD 解码 `0.020s`） | Stage-1 **`5.47–6.33 GiB`**<br>Stage-2 **`8.40 GiB`** | 进程 RSS 峰 `21.9 GiB`，总计 `50.73s`（采样 `38.43s`），输出 32 kHz 立体声 *（完整 5 秒或图生/首尾帧建议 `16 GB+`）* | **端到端已验** |
| **`Wan2.2 A14B 双专家 FP8`**（`high_noise` + `low_noise`） | `832×480 × 33f`，20 步（`CFG 3.5`，`shift 8.0`，16 通道 `wan_2.1_vae`） | 自动 `keep=12/40`（`orbit_x2v_2slot_streamer`），阶段隔离双专家接力（`0→10` / `10→20`） | Stage-2 **`7.02 GiB`**<br>S1 `7.48` / S3 `4.48 GiB` | **`VmHWM=14.04 GiB`**，总 `477.1s`（未分块 VAE `4.81s`）；另支持 `keep=0` 零 Swap（`2.17 GiB`） | **端到端已验** |
| **`HunyuanVideo 1.5 480p T2V FP8`**（`7.8 GiB`，`54` 块） | `832×480 × 33f`，30 步（`CFG 1.0`，`shift 7.0`，`qwen_2.5_vl_7b_fp8` + `byt5`） | 自动 `keep=32/54`（`orbit_x2v_2slot_streamer`），三阶段进程隔离 | Stage-2 **`6.33 GiB`**<br>S1 `9.32` / S3 `9.44 GiB` | **`VmHWM=16.50 GiB`**，总 `159.8s`（采样 `113.8s`）；S1/S3 在 10G 卡剩余约 `576–700 MiB` 余量 | **端到端已验** |
| **`HunyuanVideo 1.5 480p T2V FP8`**（`v0.7.0` `FastVAEDecode` · `CMP 90HX`） | `832×480 × 33f`，12 步（`qwen_2.5_vl_7b_fp8` + `byt5`） | 自动 `keep=32/54`（`orbit_streamer`）+ `OrbitX2VFastVAEDecode` 自动分块（`512px`，`temporal=64`，`0` 次 OOM 重试） | Stage-2 **`5.57 GiB`**<br>Stage-3 VAE **`6.71 GiB`** | 总计 `83.02s`（Stage-3 较未分块 `9.44 GiB` 下降 `2.73 GiB`）；卸载后 `9.12 MiB` CUDA / `2.05 GiB` RSS | **v0.7.0 已验** |
| **`MiniMini-H3-FL2VA SVDQ v1.0`**（`v0.7.0` 流式 20 步 + 跨模型切换 · `CMP 90HX`） | `832×480 × 56f` 音画，20 步（`Plato's Key` `Qwen3-VL-8B INT8`） | 自动 `keep=24/50`（`orbit_streamer`）+ `step_cache_thresh=0.10` + `sage_fp8_attention=True`（`sm_86` 安全回退 `unsupported_device_or_dtype`） | Stage-2 **`7.46 GiB`**<br>Video VAE **`5.40 GiB`** | 跳过 `7/20` 步（`2` 次音频否决），**省去 `34,211 MiB`（`33.41 GiB`）H2D 传输**（抑制 `182` 块），总 `241.13s`；同进程接力 `HunyuanVideo 1.5`（`5.30 GiB`，卸载归位 `9.67 MiB`） | **v0.7.0 已验** |

> 提示：`10 GB` 独显下推荐配合 `Plato's Key` 轻量编码器跑完整工作流；启用 `fidelity_32b` 且 `preserve_fidelity=True` 时，引擎拒绝静默降级画质，仅当 `VRAM + 可用宿主 RAM` 联合不足以满足 Stage-1 准入时抛出 `OrbitBudgetExceededError`（若主机可用内存充裕如 `27 GiB+`，`enforce_stage1_mode_policy` 允许通过 CPU offload 准入）。

### 12 GB 模拟显存上限档（`*`）

| 模型与配置 | 完整端到端工作流 | 调度策略 | 峰值显存 | 宿主内存 / 说明 | 状态 |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **`MiniMini-H3-FL2VA SVDQ`** | `1024×576 × 124f` 音画，20 步 | 流式 `keep=37/50`、`SageFP8` | **`11.44 GiB`** | `20.0 GiB` 宿主内存 | **端到端已验\*** |
| **`LingBot-30B`**（`lingbot_lossless_12g.json`） | `832×480`，20 步 | 分层异步 DMA | **`10.0 GiB`** | `~12.3 GiB` 内存（`SSIM 0.968`） | **端到端已验\*** |

### 16 GB 物理独显

| 模型与预设 | 完整端到端工作流 | 峰值显存 | 宿主内存 / 运行说明 | 加速比与支持状态 |
| :--- | :--- | :---: | :--- | :--- |
| **`MiniMini-H3-Ref2VA v1.0`**（`minimini_h3_ref2va_svdq_16g.json`） | `1024×576 × 124f`，20 步（多图/音频参考） | **`15.19 GiB`** | 紧内存 `0` Swap 实测通过（最低余量 `12.16 GiB`） | **端到端已验** |
| **`MiniMini-H3-FL2VA v1.0`**（SDPA 基线） | `1024×576 × 124f`，20 步 | `15.50 GiB` | 阶段隔离（`0` Swap） | **端到端已验** |
| **`MiniMini-H3-FL2VA v1.0`**（`--step-cache-thresh 0.08`） | `1024×576 × 124f`，20 步（跳过 `7/20`） | `15.50 GiB` | 零额外显存开销 | **`1.37×`** 端到端 / **`1.42×`** Stage-2（`32.34 dB` PSNR） |
| **`MiniMini-H3-FL2VA v1.0`**（`--sage-fp8 --step-cache-thresh 0.08`） | `1024×576 × 124f`，20 步（跳过 `7/20`） | `15.50 GiB` | `0` NaN、峰值显存保持 `15.50 GiB` | **`1.61×`** 端到端 / **`1.70×`** Stage-2（`28.73 dB` PSNR） |
| **`MiniMini-H3-FL2VA v1.0`**（+ `Fast 24L BF16 VAE`） | `1024×576` / `1080p` 解码 | **`15.18 GiB`** | 显存再省 `-318 MiB`（`1080p` 分配 `8.32 GiB`） | **端到端已验** |
| **`MiniMini-H3-Regen2K v1.0`**（ComfyUI `keep_gpu_blocks=32`） | `1920×1088 × 124f`，3 步 | **`12.68 GiB`** | 解码前彻底释放流式缓存（解码 CUDA 峰 **`5.98 GiB`**） | **端到端已验** |
| **`LingBot-30B`**（`lingbot_lossless_16g.json`） | `832×480 × 73f`，20 步 | `12.5 GiB` | 严格三阶段释放，兼容紧内存 `0` Swap | 严格无损基线 |
| **`LingBot-30B`**（`lingbot_fastcache_16g.json`） | `832×480 × 73f`，20 步（`sage_fp8`） | `14.6 GiB` | `13.5 GiB` 宿主峰值 | **`1.62×`** 提速 |
| **`LingBot-30B`**（连续 3 镜头） | `832×480 × 219f` | `13.7 GiB` | `17.5 GiB` 宿主峰值（跳过 `44/120` 步） | **端到端已验** |
| **`MiniMini-H3-FL2VA / Ref2VA NVFP4`**（`RTX 5060 Ti`） | `832×480 × 124f`，20 步（`SageFP8 + AV StepCache + FastVAEDecode INT8-ConvRot`） | DiT `12.60–12.69 GiB`<br>VAE `2.47–2.49 GiB` | `SageFP8` 全程 `0` 回退；`Ref2VA` 触发 `6` 次音频否决（英文对白 `RMS 0.1442`） | **`1.70×`** 端到端（`164.09s`，`23.83 dB` PSNR / `MAE 0.033`，窗外桥架高速位移相位差）/ **`1.67×`** `Ref2VA`（`166.07s`） |
| **`LTX-2.5 22B Mixed-W6W4`**（`v0.7.0` · `RTX 5060 Ti`） | `1536×896 × 97f` 两阶段音画 | VAE **`8.63 GiB`**（`−41.6%`） | `Stage-2b` 开启 `SageFP8` 耗时缩短 `19.6%`（`28.36 dB` PSNR）；`FastVAEDecode` 较 `v0.6.x` 显著降显存 | **`111.42s`** 端到端（`v0.7.0 已验`） |

> \* 标记档位在模拟显存上限条件下测得。
> - **原生 LoRA 旁路**：ComfyUI 原生 `LoraLoaderModelOnly` 与 `OrbitX2VLoRALoader` 支持 `LoRA / LoCon / LoHa / LoKr / DoRA` 零重打包动态挂载，四组克隆/卸载/重载回归 `0` 丢键。
> - `≤20 GB` 显卡跑长帧率时，上游 ComfyUI `MiniMaxH3VideoVAE.decode_tiled` 暂未实际分块，推荐通过 `OrbitX2VApplyPiH3Adapter` 开启 `pi-H3 DWD` 绕过 Video VAE。

---

## 2. 桌面与工作站独显（`20–48 GB` 单卡 / 多卡）

### 20 GB 物理独显（`sm_86`）

| 模型与负载 | 完整端到端工作流 | 调度策略与自动决策 | NVML 峰值显存 | 实测耗时与备注 | 状态 |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **`MiniMini-H3-FL2VA SVDQ`** + **`pi-H3 4 步 DWD`** | `1024×576 × 124f` 音画，4 步（全量 `32B` 编码 + 原生 `MiniMaxH3ImageToVideo`） | Stage-1 自动卸载 CLIP（`16.86 → 0.73 GiB`）后再编 `7.77 GiB` VAE；实时 `comfy_kitchen` 探针 + DWD 重平衡 **`50 → 26/50`** | Stage-1 **`16.86 GiB`**<br>Stage-2 **`15.52 GiB`** | 采样 `178.70s`、DWD 解码 `0.066s`、总计 `250.71s`，Stage-2 余量 `4.48 GiB` | **端到端已验** |
| **`MiniMini-H3-FL2VA SVDQ v1.0`**（`v0.7.0` 20 步 + 3 轮跨家族生命周期 · `RTX 3080`） | `832×480 × 124f` 音画，20 步（全量 `32B` FL2VA） | `sage_fp8_attention=True` 在 `sm_86` 安全回退至 `exact_sdpa`（`0` fast / `657` fallback）+ `step_cache_thresh=0.10`（跳过 `7/20` 步、`2` 次音频否决）+ `OrbitX2VFastVAEDecode` | DiT **`13.11 GiB`**<br>VAE **`5.40 GiB`** | **`1.505×`** DiT / **`1.462×`** 端到端（`575.83s → 393.75s`），**`41.59 dB` PSNR**（`MAE 0.0037`），音频相关性 **`0.984`**；同进程 3 轮切换（`H3 → Hy1.5 → H3`）全部 `weakref` `100%` GC 回收且 CUDA 已分配归位恒定 `9.67 MiB`（`0.0 MiB` 漂移） | **v0.7.0 已验** |

> 说明：上方 `10 GB` 与 `16 GB` 档的全部完整端到端工作流（`MiniMini-H3`、`Wan2.2 A14B`、`HunyuanVideo 1.5`、`LingBot-30B`）同样可在 `20 GB` 显卡上更宽松运行。

### 24–48 GB 单卡 / 多卡工作站

| 硬件档位 | 模型与预设 | 完整端到端工作流 | 峰值显存 | 宿主内存 / 模式 | 加速比与支持状态 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **`24 GB` 物理独显**（`sm_89` · `RTX 4090 D`） | **`MiniMini-H3-FL2VA SVDQ v1.0`**（`v0.7.0` `SageFP8 + StepCache + FastVAEDecode`） | `832×480 × 124f` 音画，20 步（Scene D） | DiT **`13.29 GiB`**<br>VAE **`7.40 GiB`** | `VmHWM=23.33 GiB`（`31 GiB RAM / 0 Swap`）；**首次物理 `sm_89 SageFP8` `755/755` 零回退**、`StepCache 5/20`（`2` 次音频否决） | **`1.634×`** DiT / **`1.688×`** VAE / **`1.629×`** E2E（`121.84s → 74.81s`，`28.15 dB` PSNR，`aud_corr=0.979`）· **v0.7.0 已验** |
| **`24 GB` 物理独显**（`sm_89` · `RTX 4090 D`） | **`TriPrism` 8 步** + **`Regen2K` 1080p 3 步** | `960×544 × 73f` → `1920×1088 × 73f` 音画 | TriPrism **`16.85 GiB`**<br>Regen2K **`15.77 GiB`**（VAE `10.06 GiB`） | `VmHWM=27.40 GiB`；TriPrism 命中 `distilled_short_step_guard`（`0/8` 跳步），`SageFP8 400/400` + `150/150` 零回退 | TriPrism `38.96s` / Regen2K `78.93s` + Fast24L VAE `6.53s`（`0` OOM 重试）· **v0.7.0 已验** |
| **`24 GB` 物理独显**（`sm_89` · `RTX 4090 D`） | **`TriPrism` 8 步**（无头 CLI） | `960×544 × 65f`，8 步音画 | **`15.17 GiB`** | 独立子进程 Worker，`VmHWM≈22.5 GiB`（`recovered=true`） | **`92.89–98.77 s`** · **v0.8.0 已验** |
| **`24 GB` 物理独显**（`sm_89` · `RTX 4090 D`） | **`HunyuanVideo 1.5` 480p 蒸馏**（Playbook） | `832×480 × 49f`，8 步 | **`9.26 GiB`** | 独立子进程 Worker（`hunyuan15_t2v.json`） | **`59.05 s`** · **v0.8.0 已验** |
| **`24 GB` 物理独显**（`sm_89` · `RTX 4090 D`） | **`LTX-2.5 22B INT8-ConvRot`**（Playbook） | `768×448 × 65f`，8 步音画 | **`20.32 GiB`** | 独立子进程 Worker（`ltx25_av.json`） | **`83.86 s`** · **v0.8.0 已验** |
| **`24 GB` 物理独显**（`sm_89` · `RTX 4090 D`） | **`ComfyUI` · `OrbitX2VFastVAEDecode`** | `640×384 × 22f`，`whole_clip` | **`3.50 GiB`** | 12 个公开节点注册通过，零 OOM 重试 | 解码 **`1.03–1.06 s`** · **v0.8.0 已验** |
| **`24 GB` 物理独显**（`sm_89` · `RTX 4090 D`） | **`LTX-2.5 22B INT8-ConvRot`** | `768×448 × 65f`，8 步蒸馏（`Gemma4-12B`） | DiT **`17.65 GiB`**<br>VAE **`7.22 GiB`** | `orbit_streamer` 自动 `keep=35/48`，`VmHWM=24.19 GiB`（`0 Swap` 安全通过） | DiT `35.52s` + FastVAE `1.72s`（`0` OOM 重试）· **v0.7.0 已验** |
| **`24 GB*` 单卡** | 官方 `MiniMax-H3` `19.5G INT8`（自动门控 StepCache） | `1024×576 × 124f`，20 步 | **`23.77 GiB`** | `25.57 GiB` | **端到端已验\*** |
| **`48 GB` 单卡** | `LTX-2.5-22B INT8-ConvRot` + `Gemma4-12B` | `768×512 × 49f @ 24 fps` + `48 kHz` 立体声（8 步蒸馏） | **`20.29 GiB`** | 自动全常驻 `48/48`，Stage-1 `15.79 GiB` | **端到端已验**（去噪 `2.30s` / `3.47 it/s`） |
| **`48 GB` 单卡** | `MiniMini-H3-FL2VA`（常驻 + `SageFP8 + StepCache + Fast 24L`） | `1024×576 × 124f`，20 步 | `35.71 GiB` | 全常驻零重载 | 较 `v0.4.0` 基线 **`2.18×`** |
| **`2× 48 GB`（DP=2）** | `MiniMini-H3-FL2VA`（`MultiGPUDenseWorkerPool`） | 4 条 `1024×576 × 124f` 并发 | `35.71 / 35.70 GiB` | 双卡独立常驻 | 双卡扩展比 **`1.994×`**，较 `v0.4.0` **`4.36×`** |
| **`48 GB` 单卡** | `MAGI-2-114B NVFP4`（`magi2_single_48g_lossless.json`） | `896×512 × 125f` 音画 | `46.5 GiB` | `37.2 GiB` | 无损基准 **`1.26×`**（延迟 DMA 同步） |
| **`48 GB` 单卡** | `MAGI-2-114B NVFP4`（`magi2_single_48g_stepcache.json`） | `896×512 × 125f` 音画 | `43.3 GiB` | `37.2 GiB` | **`1.86×`**（`24.84 dB / SSIM 0.976`） |
| **`48 GB` 单卡** | `MAGI-2-114B NVFP4`（裁剪 60% `pruned60_stepcache`） | `896×512 × 125f` 音画 | `43.5 GiB` | **`13.0 GiB`（-65%）** | **`1.85×`** |
| **`2× 48 GB`（PP=2）** | `MAGI-2-114B NVFP4`（`magi2_dual_pp2_48g_stepcache.json`） | `896×512 × 125f` 音画 | `43.2 / 33.9 GiB` | `10.0 GiB` | **`2.41×`** |

> \* 模拟显存上限条件下测得；`MAGI-2-114B` 完整 `540p` 生成需 `48 GB` 起。
> **提示（`31 GiB RAM / 0 Swap` 跨家族内存归因实测，`RTX 4090 D`）**：3 轮同进程跨家族切换（`MiniMini-H3 → Hunyuan 1.5 → MiniMini-H3`）中 Python 对象均 `100%` GC（`weakref` 归零），但原生同进程 `Private_Dirty` RSS 仍滞留至 **`15.39 GiB`**（`MemAvailable` 跌至 `13.79 GiB`）；调用 `libc.malloc_trim(0)` 可压至 **`12.09 GiB`**（`MemAvailable 17.40 GiB`）；采用独立子进程 Worker 退出回收可将宿主 RSS 稳定压回 **`631 MiB`**（`cuda_alloc=0`，`MemAvailable 28.95 GiB`，多保住 `~14.8 GiB` 可用内存）。

---

## 3. 统一内存平台（`128 GB+` UMA）

| 模型与配置 | 负载规模 | 实测效果与加速比 |
| :--- | :--- | :--- |
| **`MiniMini-H3-FL2VA`**（`uma_128g_h3_nvfp4_resident.json` / ComfyUI） | `1024×576 × 124f`，20 步 | 全组件常驻零 swap（冷加载 **`5.72×`**、RSS `-12.4 GiB`；热态 Stage-1 **`49×`**）；全叠加 + Fast 24L **`1.84×`** 端到端（`28.01 dB`，`MR=0.953`） |
| **`MiniMini-H3-Ref2VA`** + **`Turbo-Fusion` 4 步 LoRA** | `1024×576 × 124f`，4 步 | **`259/259`** LoRA 键完整命中，音画保真 |
| **`MiniMini-H3-Regen2K`**（无分块 `1080p` / 原生 `2K`） | `1080p` / `2560×1440`，3 步 | `SageFP8` 端到端 **`1.10×`**（Attention **`1.20–1.23×`**），中英日笔画锐利（`30.54–30.64 dB`） |
| **`MiniMini-H3-FL2VA / Ref2VA NVFP4`**（`v0.7.0` · `DGX Spark GB10 sm_121`） | `832×480 × 124f` 音画，20 步（`121 GiB UMA`） | `SageFP8` 全程 **`706/706` 零回退**、`StepCache 6/20`（`2` 次音频否决）；`FL2VA` **`1.425×`** DiT / **`1.165×`** E2E（`337.28s → 289.40s`，`26.76 dB` PSNR，`14.56 GiB`）；`Ref2VA` 英文对白 `265.93s`（`RMS 0.1799`） |
| **`MiniMini-H3 SVDQ v1.1` + `4 步 Turbo-Fusion LoRA`**（`v0.7.0` · `sm_121`） | `832×480`，4 步 | **`259/259`** LoRA 键零丢键，`distilled_short_step_guard`（`0/4` 跳步），`SageFP8 200/200` 零回退，`29.7s @ 11.80 GiB` |
| **`Wan2.2-Fun-VACE-A14B W4A8`**（`v0.7.0` · `sm_121`） | 双专家音画/视频端到端 | `hi 63.0s @ 13.40 GiB`、`lo 126.8s @ 13.40 GiB`、FastVAE `5.40s`，总计 `330.4s` |
| **`LingBot-30B`**（`uma_128g_moe_zero_swap_cache.json`） | `832×480 × 25f` | `6,144/6,144` 全专家零 Swap 常驻；三阶段 CLI 宿主峰值 `6.42 GiB` |

> **UMA 释放说明**：在 `DGX Spark` 统一内存上，ComfyUI 原生 `mm.unload_all_models() -> .to("cpu")` 对大权重耗时较高（`clip_32b` `113.7–121.8s`、`wan_lo` `21.3–23.6s`）；`v0.8.0` 已提供独立子进程 Worker 执行模式，可通过进程退出直接交由操作系统回收宿主与 CUDA 引用。

---

## 4. 异构多卡与跨机协同

| 拓扑类型 | 模型与负载 | 自动策略 | 支持状态与指标 |
| :--- | :--- | :--- | :--- |
| **异构双卡（`10 GB + 24 GB*`）** | `8.75G SVDQ` / `19.5G INT8` + `4.85G VAE` | 自动切换跨卡 Stage-Split 或 Weighted PP（`[0,39)` / `[39,50)`） | 主卡 `7.22–11.51 GiB` / 副卡 `4.85 GiB`（通过，释放归零） |
| **跨机 UMA Hub ↔ GPU 协同** | `uma_128g_disagg_hub.json` | 绕过代理直连（`bypass_proxy=True`）HTTP + safetensors RPC | 本机回环 `1.29 ms`，Tailscale 跨机链路通过（hub 常驻 `18.21 GiB`） |

---

## 5. 支持计划与能力边界

| 模块 / 后端 / 模型 | `v0.8.0` 状态 | 说明与边界 |
| :--- | :---: | :--- |
| **CUDA（`sm_80+` / `sm_86` / `sm_89` / `sm_120` / `sm_121`）** | **主支持（生产可用）** | 完整端到端推理、`comfy_kitchen` 实时后端探测、CUDA OOM 自适应降块、与 `comfy_aimdo` 自动协同 |
| **`LTX-2.5-22B`**（`Mixed-W6W4` / `INT8-ConvRot`） | **`16 GB` / `24 GB` / `48 GB` 已验** | `Mixed-W6W4` 已在 `16 GB` RTX 5060 Ti 完成 `1536×896 × 97f` 两阶段端到端（`111.42s`，VAE `8.63 GiB`）；`INT8-ConvRot` 已在 `24 GB` RTX 4090 D（Playbook `83.86s @ 20.32 GiB` 及 `keep=35/48` `17.65 GiB`）与 `48 GB`（`20.29 GiB`，`3.47 it/s`）通过端到端 |
| **非 CUDA 加速卡（`ROCm` / `NPU` / `MPS` / `XPU`）** | **暂不可用（远期路线图）** | 仅保留 `DeviceRuntime` / `HostMemoryManager` / `KernelDispatcher` 抽象接口与探针 |
| **`UlyssesSP`（`SP=2`，物理双 `48 GB`）** | **物理双卡 NCCL 已验** | 可整除与非整除序列数值误差均 `0.0`；无 P2P PCIe 实测加速 **`1.125×`**（`32k`）、**`1.431×`**（`65k`）、**`1.671×`**（`131k` tokens）；`StageRPC` `cuda:1↔cuda:0` 误差 `0.0` |

---

## 6. `v0.9.0` 稀疏注意力实测增补（`DiT only` · `832×480 · 124 帧 · 20 步`）

| 显卡 | 权重 | SDPA 基线 | `Sol-Attn (tau=1.0)` | 峰值显存 | 备注 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `RTX 5060 Ti 16 GB`（`sm_120`） | `FL2VA NVFP4` | `249.89 s` | **`117.05 s`**（`2.13×`） | `13.11 GiB` | `dense_blocks=0–1`，`20.72 dB` PSNR |
| `RTX 4090 D 24 GB`（`sm_89`） | `FL2VA SVDQ` | `89.35 s` | **`42.82 s`**（`2.09×`） | `11.36 GiB` | `12.83 dB` PSNR（构图/轨迹漂移） |
| `RTX 3080 20 GB`（`sm_86`，Harness） | `FL2VA SVDQ` | `571.79 s` | **`106.35 s`**（`5.38×`） | `11.50 GiB` | Harness 基线 |

另：`FastH3-Omni` + `VSA2` 在 `RTX 5060 Ti`（`cu130`）测得 `64.51 s`（`1.68×`）；42 块剪枝 `FL2VA v2` 在物理 `10 GB CMP 90HX` 测得 `8.97 GiB` DiT 峰值（未锁页流式回退通过）。

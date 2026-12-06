# OrbitX2V 硬件适配与实测性能矩阵（`v0.4.0`）

[English](HARDWARE_MATRIX.md) | **简体中文**

本文汇总 **稠密模型（`MiniMini-H3`）**、**稀疏 MoE（`LingBot-30B`、`MAGI-2-114B`）** 与 **统一内存设备（`DGX Spark GB10`）** 下的实测数据与目标硬件预设说明。

---

## 1. 消费级离散独显（`8–16 GB` 显存 + `>= 32 GB` 宿主内存）

### 1.1 真实物理卡 `RTX 5060 Ti 16GB`（`sm_120`，`30 GiB` 宿主内存，`0` swap）

| 模型与预设 | 负载规模 | 峰值显存 (`NVML`) | 宿主内存 / 依赖说明 | 实测速度 / 运行要点 |
| :--- | :--- | :---: | :---: | :--- |
| **`MiniMini-H3-Ref2VA v1.0`**（多图全参考 `Ref2VA`） | `1024×576 × 124f`，20 步 | Stage 1 峰值 `10.93 GiB` | 需 `comfy-kitchen>=0.2.42`（`w3a8_int8`） | 物理 `15.48 GiB` 卡未开 `comfy_aimdo` 时 Stage 1 需预留 `>= 3.5 GiB`（`orbit-x2v` 已自动预留；ComfyUI 启动加 `--reserve-vram 3.5`） |
| **`LingBot-30B`**（`configs/lingbot_lossless_16g.json`，无损） | `832×480 × 73f`，20 步 | `12.5 GiB` | `17.8 GiB` cgroup 峰值（最低余量 `4.1 GiB`） | `685.5 s` 去噪（相对原版 `100%` 无损） |
| **`LingBot-30B`**（`configs/lingbot_fastcache_16g.json`，加速） | `832×480 × 73f`，20 步（`sage_fp8`） | `14.6 GiB` | `13.5 GiB` cgroup 峰值 | **`284.3 s`** 去噪（提速 `1.62×`） |
| **`LingBot-30B`**（连续 3 镜头故事板） | `832×480 × 219f`（`9.125 s`） | `13.7 GiB` | `17.5 GiB` cgroup 峰值 | `554.0 s` / 镜头（均摊，跳过 `44/120` 步） |

### 1.2 基于 `RTX 4090` 的 `8–16 GB` 显存预算模拟（`--vram-budget-gb` / `FixedSlotBlockStreamer`）

说明：`--vram-budget-gb` 通过 ComfyUI `reserve_vram` 与 `keep_gpu_blocks` 约束活跃权重与缓存规模；物理 16G 显卡可使用 `python scripts/verify_16g.py --run-fl2va` 一键完成实机验收。

#### A. 端到端完整生成（`FL2VA` / `Ref2VA` 为 `1024×576 × 124f` 20 步；`Regen2K` 为 `1080p`/`2K` 3 步；`LingBot-30B` 为 `832×480`）

| 模型与预设 | 常驻 / 流式策略 | 峰值显存 | 宿主 / 锁页内存 | 去噪耗时 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`MiniMini-H3-FL2VA v1.0`**（`minimini_h3_fl2va_svdq_16g.json`） | 全 `50` 块常驻 | **`12.10–12.16 GiB`** `nvidia-smi` | 标准加载 | `147.4–161.3 s` | 单流较 `20 GiB` 原版 W4A8（`keep=24`，`140–152 s`）约慢 **`5–15%`**；4 场景完整验证 |
| **`MiniMini-H3-Ref2VA v1.0`**（`minimini_h3_ref2va_svdq_16g.json`） | 全 `50` 块常驻 | **`11.50–11.52 GiB`** `nvidia-smi` | 标准加载 | `144.3–153.9 s` | 33B 多模态全参考底座；纯环境音与英文对白 3 场景实测通过 |
| **`MiniMini-H3-Regen2K v1.0`**（`creative t=0.909`，`1080p`） | 流式 `keep=32` | **`12.92 GiB`** `nvidia-smi` | 尾部块卸载 | `175.8 s`（+`9.7 s` 解码） | 稳定落入 `< 16 GiB` 预算（`regen2k_benchmark_summary.json`） |
| **`MiniMini-H3-Regen2K v1.0`**（`balanced t=0.50` / `text_preserve t=0.30`，`1080p`） | 全 `50` 块常驻 | **`18.07 GiB`** `nvidia-smi` | 全常驻 | `176.0 s`（+`10.5 s` 解码） | 完整保留中日英招牌笔画（`b2_hanzi_ablation_summary.json`） |
| **`MiniMini-H3-Regen2K v1.0`**（`2560×1440` 原生 `2K`） | 流式 `keep=8` / `window3 keep=36` | **`14.06 GiB`** / **`13.08 GiB`** | 尾部块卸载 | `514.8 s` / `308.4 s` | `regen2k_benchmark_summary.json` |
| **`LingBot-30B`**（`lingbot_lossless_12g.json`） | 分层异步 DMA（`exact`） | **`10.0 GiB`** NVML | `~12.3 GiB` 锁页 | `46.1 s`（`25f`） | `SSIM 0.968` |
| **`LingBot-30B`**（`lingbot_fastcache_16g.json`，4090 `16G` 预算） | 分层 DMA + StepCache（`fast`） | **`14.7 GiB`** NVML | `16.6 GiB` RSS | `108.4 s`（`73f`） | `30 GiB / 0 swap` 限额下 cgroup 峰值 `20.2 GiB` |

#### B. `FixedSlotBlockStreamer` 单步显存扫频（`MiniMini-H3-Ref2VA` 重负载音视频参考，`~10.8–11.0 s/step`）

| 权重 | `keep_gpu_blocks` | 峰值显存 (`nvidia-smi`) | PyTorch 峰值分配 |
| :--- | :--- | :---: | :---: |
| **`MiniMini-H3-Ref2VA v1.0`**（`8.8 GiB` SVDQ） | `keep=50`（全常驻） | `11.84 GiB` | `10.99 GiB` |
| **`MiniMini-H3-Ref2VA v1.0`**（`8.8 GiB` SVDQ） | `keep=0`（2-slot 全流式环） | **`3.89 GiB`** | `3.12 GiB` |
| **`Ref2VA W4A8 Control`**（`dense_h3_ref2va_*.json`） | `keep=50` / `20` / `0` | `14.70 GiB` / **`9.02 GiB`** / **`4.89 GiB`** | `13.92` / `8.22` / `4.14 GiB` |

#### C. 少步 LoRA 兼容性实测（`lightx2v/Minimax-H3-Turbo-Fusion` `pruned lite_r32`）

- 在 RTX 4090 GPU 1 上基于 `ref2va_ctrl_w4a8.safetensors` 实测：`310/310` 个 LoRA 键完整挂载，热启 4 步耗时 **`34.90 s`**（相对 20 步提速 `4.35×`，`16.92 GiB`），热启 8 步耗时 **`77.77 s`**（提速 `1.95×`，`17.38 GiB`），人声口型与环境音保真。
- 对于 `MiniMini-H3-* v1.0` SVDQuant 权重，原生 ComfyUI `load_lora_for_models` 可直接匹配 `210/310` 个键（其余 `100` 处 `qkv_proj`/`mlp.fc1` 因注入旁路包装在 `.base.weight` 下）；针对 SVDQuant 旁路路径的 `310/310` 全量 LoRA 融合将在 `v1.1` 跟进。

---

## 2. 桌面工作站（`24–48 GB` 单卡 / 双卡 `PP=2`）

| 模型与配置 | 分辨率与音频 | GPU 峰值分配 (`VRAM`) | 宿主锁页内存 | 推理速度 |
| :--- | :--- | :---: | :---: | :--- |
| **`MAGI-2-114B NVFP4`** · 单卡 `24G` 显存探针（`magi2_single_24g_272p_lossless.json`）* | `448×256` 音画 | `20.0 GiB` | `52.9 GiB` | `10.3 s/step` |
| **`MAGI-2-114B NVFP4`** · 单卡 `48G` 无损（`magi2_single_48g_lossless.json`） | `896×512`（`125f`）音画 | `46.5 GiB` | `37.2 GiB` | `43.9 s/step`（延迟等待 DMA）/ `55.4 s/step`（基础） |
| **`MAGI-2-114B NVFP4`** · 单卡 `48G` StepCache（`magi2_single_48g_stepcache.json`） | `896×512`（`125f`）音画 | `43.3 GiB` | `37.2 GiB` | **`29.8 s/step`（`1.86×`）**，`24.84 dB / SSIM 0.976` |
| **`MAGI-2-114B NVFP4`** · 单卡 `48G` 裁剪 60%（`magi2_single_48g_pruned60_stepcache.json`） | `896×512`（`125f`）音画 | `43.5 GiB` | **`13.0 GiB`（`-65%`）** | `29.9 s/step`（`1.85×`） |
| **`MAGI-2-114B NVFP4`** · 双卡 `48G PP=2`（`magi2_dual_pp2_48g_stepcache.json`） | `896×512`（`125f`）音画 | `43.2 / 33.9 GiB` | `10.0 GiB`（`5.7 + 4.4`） | **`23.0 s/step`（`2.41×`）**（对比 `90.2 GiB` `96G` 基线） |
| **`SharedWeightInferencePool`**（33B H3 底座，`48G` 上 `K=2` 并发流） | 多流共享只读 DiT | 相对串行双份省 **`43%`** | 共享只读 | 并发前向一致性通过（4090 SM 已打满，总吞吐 `1.007×`） |
| **`MiniMini-H3-FL2VA` 端到端**（单卡 4090，`v0.4.0` 基线） | `1024×576 × 124f` 音画（20 步） | `19.53 GiB` | 阶段隔离重载 | `174.94 s`（`20.58 videos/hr`） |
| **`MiniMini-H3-FL2VA` 端到端**（单卡 4090 稳态常驻优化） | `resident` + Fast 24L VAE + 零拷贝 SageFP8 + StepCache(`0.08`) | `35.71 GiB` | 全常驻零重载 | **`80.10 s`**（`44.95 videos/hr`，较 `v0.4.0` **`2.184×`**） |
| **`MiniMini-H3-FL2VA` 端到端**（双卡 4090 `DP=2` `MultiGPUDenseWorkerPool`） | 4 条独立 `1024×576×124f` 音画任务（总耗时 `160.64 s`） | `35.71 / 35.70 GiB` | 双卡独立常驻（支持可选 CPU 亲和隔离） | **`89.64 videos/hr`**（`3.088 fps`，双卡扩展比 **`1.994×`**，较 `v0.4.0` **`4.356×`**） |

*\*注：`MAGI-2` `24G / 272p`（`448×256`）仅用于 4 步显存上限验证，114B 实际画质使用需 `48 GB`（`540p`）起。RTX 4090 `MiniMini-H3-FL2VA` 吞吐阶梯均基于 OS 页缓存预热后的稳态口径实测（已剔除首次冷盘读取开销）；`SageFP8 + StepCache(0.08)` 为吞吐优先组合，若需更高像素级轨迹保真可仅启用 `StepCache(0.08)`（DiT 约提速 `1.5×`）。*

---

## 3. 统一内存设备（`NVIDIA DGX Spark GB10 SM_121`，`121.63 GiB` UMA）

`orbit_x2v.uma` 自动识别集成/统一内存设备并激活 **`uma_resident`** 策略（关闭块卸载、关闭专家与草稿 swap、关闭 `pin_memory`、关闭分段 `SequenceChunkedMLP` 与 `Tiled VAE`）。

| 实测项目 | 对应预设 / 模块 | Spark GB10 实测数据 |
| :--- | :--- | :--- |
| **`uma_resident`（`pin_memory=False`）** | `orbit_x2v/uma.py` | `9.29 GiB` FL2VA 冷加载 **`6.842 s → 1.197 s`（`5.716×` 提速）**，峰值 RSS 省 **`12.407 GiB`**，系统总峰值降 **`5.056 GiB`** |
| **`LingBot-30B` 全专家零 Swap 常驻** | `configs/uma_spark_moe_zero_swap_cache.json` | `6,144` 个专家零 Swap 全常驻；开启 FastCache 去噪提速 `32.6%` |
| **DiT First-Block 残差 Step-Cache** | `MiniMini-H3-FL2VA`（`1024×576×124f`，20 步） | `th=0.08` 跳过 `7/20` 步 → **`1.517×`**（`248.6 s`，`30.48 dB`，`MR=0.983`）；`th=0.12` 跳过 `9/20` 步 → **`1.779×`**（`211.9 s`，`27.83 dB`，`MR=0.989`） |
| **原生 `2K`（`2560×1440`）Regen2K 汉字保真** | `MiniMini-H3-Regen2K`（`balanced` / `text_preserve`） | 无切窗跑通 `2K` 3 步精修（系统内存峰值 `70.73 GiB`），`居酒屋 / RAMEN / ラーメン` 笔画锐利 |
| **`StageRPCServer` 本机回环并发压测** | `configs/uma_spark_disagg_hub.json`（`127.0.0.1:18920`） | 4 个模型常驻占用 `23.07 GiB`（系统总峰值 `38.22 GiB`）；`qwen3vl_encode` `K=1/2/4` P50 为 **`1502 / 2895 / 5913 ms`**（回环传输开销 `1.29 ms`）；`fast_vae_decode` P50 为 **`7532 / 10648 / 18189 ms`** |
| **Blackwell `SM_121` NVFP4 混合边保护** *（研发候选项）* | `nvfp4_hybrid_edge_w4a8` | 较 `W4A8` 基线提速 **`1.20–1.21×`**（`300.4–301.4 s` vs `362.0–364.7 s`，`14.84 GiB`），待后续蒸馏版发版合入 |

---

## 4. 目标硬件推荐预设与实验模块边界

### 目标物理显卡预设（可按需用 `scripts/verify_16g.py` 在目标卡直接验收）

| 目标硬件 | 推荐配置 / 命令参数 | 预期行为 |
| :--- | :--- | :--- |
| **RTX 5060 Ti 16G / 4060 Ti 16G** | `minimini_h3_fl2va_svdq_16g.json`（`keep_gpu_blocks: "auto"`） | FL2VA 全 50 块常驻显存；执行 `python scripts/verify_16g.py --run-fl2va` 实机检查 |
| **RTX 3060 12G / 4070 12G** | `minimini_h3_fl2va_svdq_16g.json --vram-budget-gb 12.0` 或 `lingbot_lossless_12g.json` | 自动切换 `keep_gpu_blocks=20` 双缓冲流式（`dense_h3_ref2va_12g.json` 实测 `9.02 GiB`） |
| **8G 入门级独显** | `minimini_h3_fl2va_svdq_16g.json --vram-budget-gb 8.0` | 自动切换 `keep_gpu_blocks=0` 全块双槽位流式（`dense_h3_ref2va_8g.json` 实测 `4.89 GiB`） |
| **RTX 5090 32G / Pro 5500 / 6000** | `minimini_h3_*_svdq_16g.json` + `orbit-x2v topology` | 全常驻管线 + `SharedWeightInferencePool` 多流并发 |

### 实验模块完成度边界

| 模块 | 代码路径 | 已验证部分 | 待完成部分 |
| :--- | :--- | :--- | :--- |
| **`Wan22DualExpertAdapter`** | `orbit_x2v/adapters/wan22.py` | CPU 状态切换与时间步边界 hook 单测（`max_abs_diff = 0.0`）与预设模板 | 暂未接入 `orbit-x2v run` CLI 实跑 14B 权重计时 |
| **`UlyssesSP`（`SP=2/4`）** | `orbit_x2v/parallel/ulysses.py` | 单进程 All-to-All SDPA 对任意序列长度数值一致性通过 | 多卡物理 NVLink / PCIe 实际通信扩展比测试 |

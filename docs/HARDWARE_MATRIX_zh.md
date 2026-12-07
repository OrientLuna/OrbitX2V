# OrbitX2V 硬件适配与实测性能矩阵

[English](HARDWARE_MATRIX.md) | **简体中文**

本文汇总 **稠密模型（`MiniMini-H3`）**、**稀疏 MoE（`LingBot-30B`、`MAGI-2-114B`）** 与 **统一内存平台（`SM_121` UMA）** 下的实测数据与目标分档预设说明。所有性能口径严格按显存容量、宿主内存、计算架构与内存拓扑分档归类。

---

## 1. 消费级离散独显（`8–16 GB` 显存 + `≥32 GB` 宿主内存）

### 1.1 物理 `16 GB` 离散独显（`sm_120`，CUDA 可见 `15.48 GiB` / NVML `16,311 MiB`，紧内存 `20 GiB` cgroup，`0` Swap）

| 模型与预设 | 负载规模 | 峰值显存 (`NVML`) | 宿主内存 / 运行说明 | 实测速度与画质 |
| :--- | :--- | :---: | :--- | :--- |
| **`MiniMini-H3-Ref2VA v1.0`**（`minimini_h3_ref2va_svdq_16g.json`，无手工参数） | `1024×576 × 124f`，20 步（多图参考） | **`15.19 GiB`**（Alloc：`S1 11.73 / S2 11.29 / S3 14.66 GiB`） | 需 `comfy-kitchen>=0.2.42`（`w3a8_int8`）；`0` swap（页缓存门控 + 非驻留丢弃后最低余量提至 **`12.16 GiB`**） | **`633.4–638.0 s`**（`Stage 1: 20.6–22.9s / Stage 2: 577.9–585.2s / Stage 3: 29.6–29.9s`）；叠加 `--ref-audio` 耗时 `646.3 s` |
| **`MiniMini-H3-FL2VA v1.0`**（SDPA 基线） | `1024×576 × 124f`，20 步 | `15.50 GiB`（`14.99 GiB` alloc） | 非驻留阶段隔离（`0` swap） | `598.3 s`（`17.8 / 550.0 / 30.5 s`） |
| **`MiniMini-H3-FL2VA v1.0`**（`--step-cache-thresh 0.08`） | `1024×576 × 124f`，20 步（跳过 `7/20`） | `15.50 GiB`（`14.95 GiB` alloc） | 零额外显存增量 | `436.4 s`（S2 `388.0 s`）→ **`1.37×` 端到端 / `1.42×` Stage-2**，`32.34 dB` PSNR |
| **`MiniMini-H3-FL2VA v1.0`**（`--sage-fp8 --step-cache-thresh 0.08`） | `1024×576 × 124f`，20 步（跳过 `7/20`） | `15.50 GiB`（`14.94 GiB` alloc） | Triton `sm_120` FP8（`0` NaN、`0` 额外显存增长） | **`371.4 s`**（S2 `322.9 s`）→ **`1.61×` 端到端 / `1.70×` Stage-2**，`28.73 dB` PSNR |
| **`MiniMini-H3-FL2VA v1.0`**（+ `Fast 24L BF16 VAE`） | `1024×576 × 124f` / `1080p` Stage-3 解码 | **`15.18 GiB`**（`-318 MiB`） | BF16 Fast 24L 解码 VAE | `576p` 解码 `35.6 s`（对比 Std FP16 `31.0 s`）；`1080p` 解码 `29.6 s`（`8.32 GiB` alloc） |
| **`MiniMini-H3-Regen2K v1.0`**（ComfyUI `OrbitX2VLoadH3UNET`，`keep_gpu_blocks=32`，`aimdo` `is_dynamic=False`） | `1920×1088 × 124f`，Stage-2 `3 步`，`mlp_chunk_size=16384` | **`12.68 GiB`**（采样 `12.12 GiB` / **`VAEDecode` `5.98 GiB`**） | 进入 `VAEDecode` 前立即释放流式块缓存（CUDA 峰直降 **`-5,254 MiB`**，NVML 降 **`-1,984 MiB`**），解码后仅 `9.6 MiB` | **`743.7 s`**（采样 `672.1 s`，解码 `46.2 s`） |
| **`sm_120` 单层 Linear 微基准**（`NVFP4` vs `w3a8_int8` vs `BF16`，研发数据） | `(M=4k..32k, K=3072/7168, N=9216/14336)` | — | 纯 GEMM vs 含在线动态量化 | `NVFP4` 纯 GEMM 峰 **`326.86 TFLOPS`**（在线较 `w3a8_int8` **`1.48×–1.72×`**；`(16384,7168,14336)` 存在 `0.95×` cuBLASLt tile 悬崖） |
| **`LingBot-30B`**（`configs/lingbot_lossless_16g.json`，无损） | `832×480 × 73f`，20 步 | `12.5 GiB` | `17.8 GiB` cgroup 峰值（最低余量 `4.1 GiB`） | `685.5 s` 去噪（相对原版 `100%` 无损） |
| **`LingBot-30B`**（`configs/lingbot_fastcache_16g.json`，加速） | `832×480 × 73f`，20 步（`sage_fp8`） | `14.6 GiB` | `13.5 GiB` cgroup 峰值 | **`284.3 s`** 去噪（提速 `1.62×`） |
| **`LingBot-30B`**（连续 3 镜头故事板） | `832×480 × 219f`（`9.125 s`） | `13.7 GiB` | `17.5 GiB` cgroup 峰值 | `554.0 s` / 镜头（均摊，跳过 `44/120` 步） |

> **物理 `16 GB` 宿主内存与 ComfyUI 使用要点**：
> - 未开启 `comfy_aimdo` DynamicVRAM 时，在 ComfyUI 中跑多图参考 `MiniMaxH3ReferenceToVideo` 建议启动参数加上 `--reserve-vram 3.0`–`3.5`（或 `--lowvram`）；命令行版 `orbit-x2v` 已自动在 Stage 1 预留。
> - 一站式双 UNET UI 工作流（`minimini_h3_regen2k_1080p_balanced.json`）在单进程内同时滞留 Qwen3-VL、VAE 与双阶段模型，需要 **`>32 GB` 宿主内存**（或开启 swap）；`≤32 GB` / `20 GiB` cgroup 主机建议拆为 Stage 1 保存潜空间 + Stage 2 两段工作流，或改用分段 CLI `orbit-x2v dense`。
> - `2K`（`2560×1440`）`keep_gpu_blocks=8` 卸载 42 个块需构建约 `7.5 GiB` `host_packed`（外加原张量引用），建议宿主可用内存 **`≥24 GB`**。

### 1.2 基于 `48 GB` 参考卡的 `8–16 GB` 显存预算模拟（`--vram-budget-gb` / `FixedSlotBlockStreamer`）

说明：`--vram-budget-gb` 通过 ComfyUI `reserve_vram` 与 `keep_gpu_blocks` 约束活跃权重与缓存规模；各档位设备可直接运行 `orbit-x2v probe --human` 或 `orbit-x2v probe --scan-dir <models_dir> --human` 探测本机拓扑、识别模型结构并获取 OOM 安全建议。

#### A. 端到端完整生成（`FL2VA` / `Ref2VA` 为 `1024×576 × 124f` 20 步；`Regen2K` 为 `1080p`/`2K` 3 步；`LingBot-30B` 为 `832×480`）

| 模型与预设 | 常驻 / 流式策略 | 峰值显存 (`NVML`) | 宿主 / 锁页内存 | 去噪耗时 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`MiniMini-H3-FL2VA v1.0`**（`minimini_h3_fl2va_svdq_16g.json`） | 全 `50` 块常驻 | **`12.10–12.16 GiB`** | 标准加载 | `147.4–161.3 s` | 单流较 `20 GiB` 原版 W4A8（`keep=24`，`140–152 s`）约慢 **`5–15%`**；4 场景完整验证 |
| **`MiniMini-H3-Ref2VA v1.0`**（`minimini_h3_ref2va_svdq_16g.json`） | 全 `50` 块常驻 | **`11.50–11.52 GiB`** | 标准加载 | `144.3–153.9 s` | 33B 多模态全参考底座；纯环境音与英文对白 3 场景实测通过 |
| **`MiniMini-H3-Regen2K v1.0`**（`creative t=0.909`，`1080p`） | 流式 `keep=32` | **`12.92 GiB`** | 尾部块卸载 | `175.8 s`（+`9.7 s` 解码） | 稳定落入 `< 16 GiB` 预算（`regen2k_benchmark_summary.json`） |
| **`MiniMini-H3-Regen2K v1.0`**（`balanced t=0.50` / `text_preserve t=0.30`，`1080p`） | 全 `50` 块常驻 | **`18.07 GiB`** | 全常驻 | `176.0 s`（+`10.5 s` 解码） | 完整保留中日英招牌笔画（`b2_hanzi_ablation_summary.json`） |
| **`MiniMini-H3-Regen2K v1.0`**（`2560×1440` 原生 `2K`） | 流式 `keep=8` / `window3 keep=36` | **`14.06 GiB`** / **`13.08 GiB`** | 尾部块卸载 | `514.8 s` / `308.4 s` | `regen2k_benchmark_summary.json` |
| **`LingBot-30B`**（`lingbot_lossless_12g.json`） | 分层异步 DMA（`exact`） | **`10.0 GiB`** | `~12.3 GiB` 锁页 | `46.1 s`（`25f`） | `SSIM 0.968` |
| **`LingBot-30B`**（`lingbot_fastcache_16g.json`，`16G` 预算） | 分层异步 DMA + StepCache（`fast`） | **`14.7 GiB`** | `16.6 GiB` RSS | `108.4 s`（`73f`） | `30 GiB / 0 swap` 限额下 cgroup 峰值 `20.2 GiB` |

#### B. `FixedSlotBlockStreamer` 单步显存扫频（`MiniMini-H3-Ref2VA` 重负载音视频参考，`~10.8–11.0 s/step`）

| 权重 | `keep_gpu_blocks` | 峰值显存 (`NVML`) | PyTorch 峰值分配 |
| :--- | :--- | :---: | :---: |
| **`MiniMini-H3-Ref2VA v1.0`**（`8.8 GiB` SVDQ） | `keep=50`（全常驻） | `11.84 GiB` | `10.99 GiB` |
| **`MiniMini-H3-Ref2VA v1.0`**（`8.8 GiB` SVDQ） | `keep=0`（2-slot 全流式环） | **`3.89 GiB`** | `3.12 GiB` |
| **`Ref2VA W4A8 Control`**（`dense_h3_ref2va_*.json`） | `keep=50` / `20` / `0` | `14.70 GiB` / **`9.02 GiB`** / **`4.89 GiB`** | `13.92` / `8.22` / `4.14 GiB` |

#### C. 少步与全量 LoRA 兼容性实测（`lightx2v/Minimax-H3-Turbo-Fusion` `lite_r32` 与 `SVDQuantBypassLinear` 动态分支）

- 在 `48 GB` 参考卡基于 `ref2va_ctrl_w4a8.safetensors` 实测：`310/310` 个 LoRA 键完整挂载，热启 4 步耗时 **`34.90 s`**（相对 20 步提速 `4.35×`，`16.92 GiB`），热启 8 步耗时 **`77.77 s`**（提速 `1.95×`，`17.38 GiB`），人声口型与环境音保真。
- 对于 `MiniMini-H3-* v1.0` SVDQuant 权重，原生 ComfyUI `load_lora_for_models` 可直接匹配 `210/310` 键（`100` 处包装在 `SVDQuantBypassLinear` `.base.weight` 下的层会漏挂）。`orbit_x2v.dense.loader` 现已合入 `apply_lora_to_svdquant_model()`（含 LoRA 形状前置快失败校验、`clear_svdquant_lora_adapters()` 与随 `.to(device)` 迁移的 `_apply()`），在真实 SVDQuant 权重 + `open_h3_regenerate_2k_ic_lora` 上实现零重打包 **`312/312`** 完整命中，并在 `SM_121` UMA 上实测 `Turbo-Fusion` 4 步 LoRA **`259/259`** 全中（4 步采样 **`82.0 s`**）。

### 1.3 物理显存上限与 `cgroup v2` 内存硬限矩阵（`8–24 GB` 与异构双卡实测）

在 `48 GB sm_89` 参考平台上通过独立进程物理锁死剩余显存，并叠加 `systemd-run --user --scope -p MemoryMax=... -p MemorySwapMax=0` 内核级内存硬限，全程采用 `orbit_x2v.plugins` 自动解算配置实测：

| 物理硬限（可用显存 / cgroup RAM） | 验证模型与负载（`1024×576×124f`，20 步） | 插件推荐策略 | 实测 CUDA 峰值（Alloc / Reserved） | cgroup 内存峰值 | 状态 / 端到端耗时 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`8 GB` 显存 / `16 GiB` 内存**（`7.62 GiB` 上限） | `8.75 GiB SVDQ` 全 50 块前向 | `discrete_block_stream`（`keep=15/50`、`chunk=16384`、`parallel=False`） | **`5.025 GiB`** / `5.080 GiB` | `8.43–16.0 GiB`（内核页回收零 OOM） | **PASS**（释放后 `0.0 MiB`） |
| **`12 GB` 显存 / `20 GiB` 内存**（`11.62 GiB` 上限） | `9.29 GiB SVDQ` 端到端 MP4+音频（`Fast 24L VAE`、`SageFP8`） | `discrete_block_stream`（`keep=37/50`、`chunk=16384`、`step_cache=0.0`） | **`11.436 GiB`** / `11.634 GiB` | `20.0 GiB` | **PASS**（**`184.19 s`**，`24fps` + `32 kHz` 音频） |
| **`16 GB` 显存 / `20 GiB` 内存**（`15.62 GiB` 上限） | `9.29 GiB SVDQ` 端到端 MP4+音频（`Fast 24L VAE`、`SageFP8 + StepCache`） | `discrete_resident_staged`（`keep=50/50`、`step_cache=0.08`，跳过 `7/20`） | **`14.679 GiB`** / `14.908 GiB` | `20.0 GiB` | **PASS**（**`150.60 s`**，S2 `76.70 s`） |
| **`24 GB` 显存 / `32 GiB` 内存**（`23.62 GiB` 上限） | `19.53 GiB INT8` 剪枝权重端到端 MP4+音频（`Fast 24L VAE`、`SageFP8`） | `discrete_resident_staged`（`keep=50/50`、`chunk=16384`、**自动门控 `step_cache=0.0`**） | **`23.767 GiB`** / `23.880 GiB` | `25.570 GiB` | **PASS**（**`180.27 s`**，`1.2 GiB` 门控防爆显存） |
| **异构双卡（`10 GB` + `24 GB`，`32 GiB` 内存）** | `8.75 GiB SVDQ` + `4.85 GiB VideoVAE`（副卡 `cuda:0` + 主卡 `cuda:1`） | `multi_gpu_heterogeneous_stage_split`（`cuda:0` 驻留 VAE，`cuda:1` 跑 DiT）；面对 `19.53 GiB INT8` 自动切 `weighted_pp`（`[0,39)` / `[39,50)`） | 主卡 `7.22–11.51 GiB` / 副卡 `4.85 GiB` | `10.46–20.87 GiB` | **PASS**（释放后双卡均 `0.0 MiB`） |

---

## 2. 桌面工作站（`24–48 GB` 单卡 / 双卡 `PP=2` & `DP=2`，`sm_89`）

| 模型与配置 | 分辨率与音频 | GPU 峰值分配 (`VRAM`) | 宿主锁页内存 | 推理速度 |
| :--- | :--- | :---: | :---: | :--- |
| **`MAGI-2-114B NVFP4`** · 单卡 `24G` 显存探针（`magi2_single_24g_272p_lossless.json`）* | `448×256` 音画 | `20.0 GiB` | `52.9 GiB` | `10.3 s/step` |
| **`MAGI-2-114B NVFP4`** · 单卡 `48G` 无损（`magi2_single_48g_lossless.json`） | `896×512`（`125f`）音画 | `46.5 GiB` | `37.2 GiB` | `43.9 s/step`（延迟等待 DMA）/ `55.4 s/step`（基础） |
| **`MAGI-2-114B NVFP4`** · 单卡 `48G` StepCache（`magi2_single_48g_stepcache.json`） | `896×512`（`125f`）音画 | `43.3 GiB` | `37.2 GiB` | **`29.8 s/step`（`1.86×`）**，`24.84 dB / SSIM 0.976` |
| **`MAGI-2-114B NVFP4`** · 单卡 `48G` 裁剪 60%（`magi2_single_48g_pruned60_stepcache.json`） | `896×512`（`125f`）音画 | `43.5 GiB` | **`13.0 GiB`（`-65%`）** | `29.9 s/step`（`1.85×`） |
| **`MAGI-2-114B NVFP4`** · 双卡 `48G PP=2`（`magi2_dual_pp2_48g_stepcache.json`） | `896×512`（`125f`）音画 | `43.2 / 33.9 GiB` | `10.0 GiB`（`5.7 + 4.4`） | **`23.0 s/step`（`2.41×`）**（对比 `90.2 GiB` `96G` 基线） |
| **`SharedWeightInferencePool`**（33B H3 底座，`48G` 上 `K=2` 并发流） | 多流共享只读 DiT | 相对串行双份省 **`43%`** | 共享只读 | 并发前向一致性通过（单卡 SM 已打满，总吞吐 `1.007×`） |
| **`MiniMini-H3-FL2VA` 端到端**（单卡 `48G`，`v0.4.0` 基线） | `1024×576 × 124f` 音画（20 步） | `19.53 GiB` | 阶段隔离重载 | `174.94 s`（`20.58 videos/hr`） |
| **`MiniMini-H3-FL2VA` 端到端**（单卡 `48G` 稳态常驻优化） | `resident` + Fast 24L VAE + 零拷贝 SageFP8 + StepCache(`0.08`) | `35.71 GiB` | 全常驻零重载 | **`80.10 s`**（`44.95 videos/hr`，较 `v0.4.0` **`2.184×`**） |
| **`MiniMini-H3-FL2VA` 端到端**（双卡 `48G DP=2` `MultiGPUDenseWorkerPool`） | 4 条独立 `1024×576×124f` 音画任务（总耗时 `160.64 s`） | `35.71 / 35.70 GiB` | 双卡独立常驻（支持可选 CPU 亲和隔离） | **`89.64 videos/hr`**（`3.088 fps`，双卡扩展比 **`1.994×`**，较 `v0.4.0` **`4.356×`**） |

*\*注：`MAGI-2` `24G / 272p`（`448×256`）仅用于 4 步显存上限验证，114B 实际画质使用需 `48 GB`（`540p`）起。单卡与双卡 `48 GB` `MiniMini-H3-FL2VA` 吞吐阶梯均基于 OS 页缓存预热后的稳态口径实测（已剔除首次冷盘读取开销）；`SageFP8 + StepCache(0.08)` 为吞吐优先组合，若需更高像素级轨迹保真可仅启用 `StepCache(0.08)`（DiT 约提速 `1.5×`）。*

---

## 3. 统一内存平台（`SM_121` UMA，`121.63 GiB` 共享内存）

`orbit_x2v.uma` 自动识别集成/统一内存平台并激活 **`uma_resident`** 策略（关闭块卸载与专家 swap、`pin_memory=False`、`reserve_vram=0.0`、注入 `install_uma_mem_info_patch` + `--highvram`，并关闭分段 `SequenceChunkedMLP` 与 `Tiled VAE`）。

| 实测项目 | 负载 / 预设 / 模块 | 实测数据 |
| :--- | :--- | :--- |
| **`uma_resident` 全组件常驻** | `configs/uma_spark_h3_nvfp4_resident.json` 原样直跑（`resident=True`、`sage_fp8=True`、`step_cache=0.08`、`Fast 24L VAE`）与跨组件复用 | `9.29 GiB` FL2VA 冷加载 **`6.842 s → 1.197 s`（`5.716×` 提速）**，峰值 RSS 省 **`12.407 GiB`**；热态 Stage 1 **`49×`**；预设直跑 **`357.32 s`**（`0` swap、`0` 次缺页）；ComfyUI 默认 `DynamicVRAM`（`NORMAL_VRAM`）下 **`276.95 s`**（`FL2VA` 加速）、`414.29 s`（强制 `keep=32`）、`483.32 s`（`Ref2VA`） |
| **`LingBot-30B` 全专家零 Swap 常驻** | `configs/uma_spark_moe_zero_swap_cache.json`（`prompts.json[0]`） | `6,144` 个专家零 DMA / 零 Swap 全常驻；`25f` 生成 **`204.19 s`**（跳过 `14/40` pass） |
| **`Turbo-Fusion` 4 步 LoRA** | `ref2va_ctrl_w4a8` + `Turbo-Fusion 4-step`（`1024×576×124f`） | **`259/259`** LoRA 键完整命中；**4 步采样仅 `82.0 s`**（含编码解码总计 `352.05 s`） |
| **`576p` FL2VA 加速矩阵**（`124f`，20 步，`seq_len=22,967`） | Baseline SDPA（`520.7 s` E2E / `422.2 s` S2）对比 `StepCache(0.08)`、`SageFP8` 与 **`SageFP8 + StepCache(0.08) + Fast 24L VAE`** | `StepCache(0.08)`：`339.6 s`（`1.533×` E2E / `1.585×` S2，`30.25 dB`）；`SageFP8`：`423.5 s`（`1.229×` / `1.121×`，`27.47 dB`）；**全叠加 + Fast 24L：`283.18 s` 端到端 / `251.63 s` S2（`1.839×` 端到端，`28.01 dB`，`MR=0.953`）** |
| **无分块 `1080p` Regen2K**（`seq_len=75,946`，3 步，Fast 24L 无分块） | Baseline SDPA 对比热态 **`SageFP8`**（启用 `S_bucket` Triton 自动调优） | Baseline `398.91 s`（精修 `373.21 s`，`20.4 GiB` alloc）→ 热态 `SageFP8`：**`369.83 s`（精修 `339.09 s`，`1.101×`，`30.54 dB`，`21.2 GiB` alloc）**；孤立 Attention **`1.208×–1.231×`** |
| **无分块原生 `2K`（`2560×1440`）Regen2K**（`seq_len=133,666`，3 步，Fast 24L 无分块） | Baseline SDPA 对比热态 **`SageFP8`**（清晰保留 `居酒屋 / RAMEN / ラーメン` 笔画） | Baseline `1075.99 s`（精修 `1019.51 s`，`26.8 GiB` alloc）→ 热态 `SageFP8`：**`982.05 s`（精修 `925.87 s`，`1.101×`，`30.64 dB`，`28.2 GiB` alloc）**；孤立 Attention `1.201×–1.221×`，`S_bucket` 彻底消除 `59–187 s` 重复编译毛刺 |
| **`StageRPCServer` + 绕过代理直连客户端** | `configs/uma_spark_disagg_hub.json`（回环与 Tailscale 跨机） | 本机回环 `qwen3vl_encode` P50 **`1502 ms`**（传输开销 `1.29 ms`）；`bypass_proxy=True` 跨机直连：`qwen3vl_encode` `1344.7 ms`、`fast_vae_decode` `6862.7 ms`（`31.63 MB/s`，hub 常驻 `18.21 GiB`） |
| **Blackwell `SM_121` NVFP4 混合边保护** *（研发候选项）* | `nvfp4_hybrid_edge_w4a8` | 较 `W4A8` 基线提速 **`1.20–1.21×`**（`300.4–301.4 s` vs `362.0–364.7 s`，`14.84 GiB`），汉字锐利，待后续蒸馏版合入 |

---

## 4. 目标硬件分档预设与实验模块边界

### 按显存分档的推荐预设

| 目标分档 | 推荐配置 / 命令参数 | 预期行为 |
| :--- | :--- | :--- |
| **`16 GB` 消费级独显** | `minimini_h3_fl2va_svdq_16g.json`（`keep_gpu_blocks: "auto"`） | FL2VA 全 50 块常驻显存；可执行 `orbit-x2v probe --human` 探测本机最优策略 |
| **`12 GB` 消费级独显** | `minimini_h3_fl2va_svdq_16g.json --vram-budget-gb 12.0` 或 `lingbot_lossless_12g.json` | 自动切换 `keep_gpu_blocks=20` 双缓冲流式（`dense_h3_ref2va_12g.json` 实测 `9.02 GiB`） |
| **`8 GB` 入门级独显** | `minimini_h3_fl2va_svdq_16g.json --vram-budget-gb 8.0` | 自动切换 `keep_gpu_blocks=0` 全块双槽位流式（`dense_h3_ref2va_8g.json` 实测 `4.89 GiB`） |
| **`32–48 GB+` 工作站显卡** | `minimini_h3_*_svdq_16g.json --resident --sage-fp8 --step-cache-thresh 0.08` + `orbit-x2v topology` | 全常驻管线 + `SharedWeightInferencePool` / `MultiGPUDenseWorkerPool` 多卡并发 |

### 实验模块完成度边界

| 模块 | 代码路径 | 已验证部分 | 待完成部分 |
| :--- | :--- | :--- | :--- |
| **`Wan22DualExpertAdapter`** | `orbit_x2v/adapters/wan22.py` | CPU 状态切换与时间步边界 hook 单测（`max_abs_diff = 0.0`）与预设模板 | 暂未接入 `orbit-x2v run` CLI 实跑 14B 权重计时 |
| **`UlyssesSP`（`SP=2/4`）** | `orbit_x2v/parallel/ulysses.py` | 单进程 All-to-All SDPA 对任意序列长度数值一致性通过 | 多卡物理 NVLink / PCIe 实际通信扩展比测试 |

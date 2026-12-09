# OrbitX2V 模型与硬件支持矩阵

[English](HARDWARE_MATRIX.md) | **简体中文**

本文按设备显存与内存拓扑汇总 OrbitX2V 支持的模型表现、推荐预设及关键注意事项。

---

## 1. 消费级独显（`8–16 GB` 显存）

### 16 GB 独显

| 模型与配置 | 负载规模 | 峰值显存 | 宿主内存占用 | 实测速度与说明 |
| :--- | :--- | :---: | :---: | :--- |
| **`MiniMini-H3-Ref2VA v1.0`**（`minimini_h3_ref2va_svdq_16g.json`） | `1024×576 × 124f`，20 步（多图参考） | **`15.19 GiB`** | 紧内存 `0` Swap（最低余量 `12.16 GiB`） | **`633.4–638.0 s`**（叠加 `--ref-audio` `646.3 s`） |
| **`MiniMini-H3-FL2VA v1.0`**（SDPA 基线） | `1024×576 × 124f`，20 步 | `15.50 GiB` | 阶段隔离（`0` Swap） | `598.3 s` |
| **`MiniMini-H3-FL2VA v1.0`**（`--step-cache-thresh 0.08`） | `1024×576 × 124f`，20 步（跳过 `7/20`） | `15.50 GiB` | 零额外开销 | `436.4 s`（**`1.37×`** 端到端，`32.34 dB` PSNR） |
| **`MiniMini-H3-FL2VA v1.0`**（`--sage-fp8 --step-cache-thresh 0.08`） | `1024×576 × 124f`，20 步（跳过 `7/20`） | `15.50 GiB` | `0` NaN、`0` 额外增长 | **`371.4 s`**（**`1.61×`** 端到端 / `1.70×` Stage-2） |
| **`MiniMini-H3-FL2VA v1.0`**（+ `Fast 24L BF16 VAE`） | `1024×576` / `1080p` 解码 | **`15.18 GiB`** | BF16 Fast 24L 解码 | `576p` 解码 `35.6 s`；`1080p` 解码 `29.6 s` |
| **`MiniMini-H3-Regen2K v1.0`**（ComfyUI `keep_gpu_blocks=32`） | `1920×1088 × 124f`，3 步 | **`12.68 GiB`** | 解码前释放流式缓存 | **`743.7 s`**（解码峰降 **`5.98 GiB`**） |
| **`LingBot-30B`**（`lingbot_lossless_16g.json`） | `832×480 × 73f`，20 步 | `12.5 GiB` | `17.8 GiB` | `685.5 s` 去噪（100% 无损） |
| **`LingBot-30B`**（`lingbot_fastcache_16g.json`） | `832×480 × 73f`，20 步（`sage_fp8`） | `14.6 GiB` | `13.5 GiB` | **`284.3 s`** 去噪（**`1.62×`** 提速） |
| **`LingBot-30B`**（连续 3 镜头） | `832×480 × 219f` | `13.7 GiB` | `17.5 GiB` | `554.0 s` / 镜头（均摊，跳过 `44/120` 步） |

> **备注**：
> - 上表物理 16 GB 实测平台为 `sm_120`（CUDA 可见 `15.48 GiB`，宿主 `20 GiB cgroup v2` 无 Swap）。
> - 运行 `MiniMini-H3-Ref2VA` 需搭配支持 `w3a8_int8` 的 ComfyUI 与 `comfy-kitchen>=0.2.42`；物理 16 GB 显卡未开 `aimdo` DynamicVRAM 跑多图参考时，建议加启动参数 `--reserve-vram 3.0`–`3.5`。
> - ComfyUI 一站式双 UNET 工作流（`minimini_h3_regen2k_1080p_balanced.json`）需 **`>32 GB` 宿主内存**；`≤32 GB` 主机请拆为两段工作流或改用分段 CLI `orbit-x2v dense`。

### 8–12 GB 独显与显存分档

| 显存分档 | 验证模型与负载 | 调度策略 | 峰值显存 | 宿主内存 | 耗时与状态 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`12 GB` 独显** | `MiniMini-H3` SVDQ（`1024×576×124f`，20 步） | 流式 `keep=37/50`、`SageFP8` | **`11.44 GiB`** | `20.0 GiB` | **`184.19 s`** 端到端 MP4+音频（PASS） |
| **`12 GB` 独显** | `Ref2VA W4A8 Control`（`keep=20`） | 2-slot 流式卸载 | **`9.02 GiB`** | 尾部卸载 | 单步 `~10.8–11.0 s`（PASS） |
| **`12 GB` 独显** | `LingBot-30B`（`lingbot_lossless_12g.json`） | 分层异步 DMA | **`10.0 GiB`** | `~12.3 GiB` | `46.1 s`（`25f`，`SSIM 0.968`） |
| **`8 GB` 独显** | `MiniMini-H3` SVDQ（`50` 块全前向） | 流式 `keep=15/50`、`chunk=16384` | **`5.03 GiB`** | `8.4–16.0 GiB` | **PASS**（零 OOM，释放归零） |
| **`8 GB` 独显** | `MiniMini-H3-Ref2VA` / `W4A8`（`keep=0`） | 2-slot 全流式环 | **`3.89 GiB`** / `4.89 GiB` | 全块流式 | 单步功能与数值验证 **PASS** |

> **备注**：
> - 本表涵盖驱动级物理显存锁死（搭配 `20 GiB / 16 GiB` `cgroup v2` 无 Swap 硬限）及 `--vram-budget-gb` 分档实测；执行 `orbit-x2v probe --human` 可直接针对本机生成推荐配置。
> - `MiniMini-H3-Regen2K` 原生 `2K`（`2560×1440`）在 `keep=8` 流式下的显存峰为 **`14.06 GiB`**（`window3 keep=36` 为 `13.08 GiB`），构建打包块缓存建议宿主可用内存 **`≥24 GB`**。
> - **LoRA 兼容性**：`apply_lora_to_svdquant_model()` 现已支持向 `SVDQuantBypassLinear` 动态注入 LoRA，在真实 SVDQuant 权重与 `open_h3_regenerate_2k_ic_lora` 上实现 **`312/312`** 零重打包完整命中。

---

## 2. 桌面工作站（`24–48 GB` 单卡 / 多卡）

| 硬件档位 | 模型与预设 | 负载规模 | 峰值显存 | 宿主锁页 / 内存 | 实测速度与画质 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`24 GB` 单卡** | 官方 `MiniMax-H3` `19.5G INT8`（自动门控 StepCache） | `1024×576 × 124f`，20 步 | **`23.77 GiB`** | `25.57 GiB` | **`180.27 s`** 端到端 MP4+音频（PASS） |
| **`48 GB` 单卡** | `MiniMini-H3-FL2VA`（常驻 + `SageFP8 + StepCache + Fast 24L`） | `1024×576 × 124f`，20 步 | `35.71 GiB` | 全常驻零重载 | **`80.10 s`**（`44.95 videos/hr`，较 `v0.4.0` `2.18×`） |
| **`2× 48 GB`（DP=2）** | `MiniMini-H3-FL2VA`（`MultiGPUDenseWorkerPool`） | `1024×576 × 124f` × 4 条 | `35.71 / 35.70 GiB` | 双卡独立常驻 | **`89.64 videos/hr`**（`160.64 s` 完成 4 条，**`4.36×`**） |
| **`48 GB` 单卡** | `MAGI-2-114B NVFP4`（`magi2_single_48g_lossless.json`） | `896×512 × 125f` 音画 | `46.5 GiB` | `37.2 GiB` | `43.9 s/step`（无损） |
| **`48 GB` 单卡** | `MAGI-2-114B NVFP4`（`magi2_single_48g_stepcache.json`） | `896×512 × 125f` 音画 | `43.3 GiB` | `37.2 GiB` | **`29.8 s/step`**（`1.86×`，`SSIM 0.976`） |
| **`48 GB` 单卡** | `MAGI-2-114B NVFP4`（裁剪 60% `pruned60_stepcache`） | `896×512 × 125f` 音画 | `43.5 GiB` | **`13.0 GiB`（-65%）** | `29.9 s/step` |
| **`2× 48 GB`（PP=2）** | `MAGI-2-114B NVFP4`（`magi2_dual_pp2_48g_stepcache.json`） | `896×512 × 125f` 音画 | `43.2 / 33.9 GiB` | `10.0 GiB` | **`23.0 s/step`**（较 `96G` 基线 `2.41×`） |

> **备注**：
> - `24 GB` 实测基于 `sm_89` 平台叠加 `32 GiB` `cgroup v2` 无 Swap 硬限，插件因剩 `1.2 GiB` 余量自动门控关闭 StepCache 防 OOM。
> - `48 GB` `MiniMini-H3-FL2VA` 单卡与双卡吞吐为页缓存预热后稳态实测；如需更强像素级细节保真，可单独开启 `StepCache(0.08)`（DiT 提速约 `1.5×`）。
> - `MAGI-2-114B` 在 `24 GB` 下仅支持低分辨率显存上限探针（`448×256`、`10.3 s/step`），实际 `540p` 音画生成需 `48 GB` 起。

---

## 3. 统一内存平台（`128 GB+` UMA）

| 模型与配置 | 负载规模 | 实测速度与指标 |
| :--- | :--- | :--- |
| **`MiniMini-H3-FL2VA`**（`uma_128g_h3_nvfp4_resident.json` / ComfyUI） | `1024×576 × 124f`，20 步 | CLI 预设直跑 **`357.32 s`**（`0` swap）；全叠加 + Fast 24L **`283.18 s`（`1.84×`）**；ComfyUI DynamicVRAM **`276.95 s`**；热态 S1 提速 `49×` |
| **`MiniMini-H3-Ref2VA`** + **`Turbo-Fusion` 4 步 LoRA** | `1024×576 × 124f`，4 步 | **`259/259`** LoRA 键完整命中，**4 步采样仅 `82.0 s`**（端到端 `352.05 s`）；常规 `Ref2VA` `483.32 s` |
| **`MiniMini-H3-Regen2K`**（无分块 `1080p` / 原生 `2K`） | `1080p` / `2560×1440`，3 步 | `SageFP8` 端到端 **`369.83 s`**（`1080p`）与 **`982.05 s`**（原生 `2K`），较 SDPA 均提速 **`1.10×`**（Attention **`1.20–1.23×`**），笔画锐利 |
| **`LingBot-30B`**（`uma_128g_moe_zero_swap_cache.json`） | `832×480 × 25f` | `6,144/6,144` 全专家零 Swap 常驻，FastCache 完成耗时 **`204.19 s`** |

> **备注**：在 `SM_121`（`121.63 GiB` 共享内存）上，`orbit_x2v.uma` 自动按有效可用内存与 `cgroup` 余量激活 `uma_resident`（关闭卸载、双份锁页、`SequenceChunkedMLP` 与 `Tiled VAE`）。

---

## 4. 异构多卡与跨机协同

| 拓扑类型 | 验证模型与负载 | 自动策略 | 实测表现 |
| :--- | :--- | :--- | :--- |
| **异构双卡（`10 GB + 24 GB`，`32 GiB` RAM）** | `8.75G SVDQ` / `19.5G INT8` + `4.85G VAE` | 自动切换跨卡 Stage-Split（`cuda:0` VAE、`cuda:1` DiT）或 Weighted PP（`[0,39)` / `[39,50)`） | 主卡 `7.22–11.51 GiB` / 副卡 `4.85 GiB`，**PASS**（释放归零） |
| **跨机 UMA Hub ↔ GPU 协同（Tailscale）** | `uma_128g_disagg_hub.json`（Encoder + VAE 远程驻留） | 绕过代理直连（`bypass_proxy=True`）HTTP + safetensors RPC | 本机回环 `1.29 ms` 传输开销；跨机 `qwen3vl_encode` **`1344.7 ms`**、`fast_vae_decode` **`6862.7 ms`** |

> **备注**：异构多卡自动跳过对称 Collective 通讯（避免慢卡拖尾）并隔离每张卡的 `torch.cuda.device` 上下文。

---

## 5. 推荐预设与实验特性边界

### 常用预设速查

| 硬件档位 | 推荐配置 / 参数 | 预期行为 |
| :--- | :--- | :--- |
| **`16 GB` 独显** | `minimini_h3_fl2va_svdq_16g.json`（`keep_gpu_blocks: "auto"`） | FL2VA 全 50 块常驻；`orbit-x2v probe --human` 自动确认最优方案 |
| **`12 GB` 独显** | `minimini_h3_fl2va_svdq_16g.json --vram-budget-gb 12.0` 或 `lingbot_lossless_12g.json` | 自动切换 `keep_gpu_blocks=20` 双缓冲流式 |
| **`8 GB` 独显** | `minimini_h3_fl2va_svdq_16g.json --vram-budget-gb 8.0` | 自动切换 `keep_gpu_blocks=0` 全块流式 |
| **`32–48 GB+` 工作站** | `minimini_h3_*_svdq_16g.json --resident --sage-fp8 --step-cache-thresh 0.08` | 全常驻管线 + 多卡并行 |

### 实验模块边界

| 模块 | 代码路径 | 已验证 | 待补充 |
| :--- | :--- | :--- | :--- |
| **`Wan22DualExpertAdapter`** | `orbit_x2v/adapters/wan22.py` | CPU 状态切换与时间步边界 single-expert 单测与预设模板 | 暂未接入 `orbit-x2v run` CLI 实跑 14B 计时 |
| **`UlyssesSP`（`SP=2/4`）** | `orbit_x2v/parallel/ulysses.py` | 单进程 All-to-All SDPA 对任意序列长度数值一致性通过 | 多卡物理 NVLink / PCIe 实际扩展比实测 |

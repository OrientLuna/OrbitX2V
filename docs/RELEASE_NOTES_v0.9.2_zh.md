# OrbitX2V `v0.9.2` 发布说明

[English](RELEASE_NOTES_v0.9.2.md) | **简体中文**

> 本版本将流式量化校准升级为 **`VRAM → 主机内存 → SSD` 三级缓存架构**，新增**单次顺序逐块回放**（`--calibration-strategy {auto,multipass,sequential}`）与 **RAM 优先零落盘状态存储（`BoundedStateStore`）**，在 `plan` / `run` 中暴露**透明读写量预估（`io_estimate`）**，并修复 `MiniMax-H3` NVMe Tier-3 常驻张量与 AdaLN `t_emb` 回放 dtype 对齐。以下数据均如实报告实测硬件、精度与局限。

---

## 核心更新

### 1. 三级校准缓存（`VRAM → 主机内存 → SSD`）与混合 Hessian 池
- **`NVMeBlockStreamer`（`orbit_x2v/comfy_bridge/nvme_calibration.py`）**：升级为有界三级缓存：
  - **Tier-1 显存前缀常驻（`pinned_vram_bytes`）**：将前部 block 常驻显存，跨步/跨 pass 零读盘、零 H2D、零释放。
  - **Tier-2 主机内存块缓存（`pinned_ram_bytes`）**：剩余内存优先缓存更多 block，异步预取自动跳过已常驻的 Tier-1/Tier-2 块。
  - **Tier-3 SSD 流式**：仅在显存 + 主机内存均不足时对溢出块启用。
- **`plan_tier3_calibration_budget(...)` 与 `GenericBlockHessianCollector`**：解除 `nvme` 模式下 `force_cpu_accum=True` 硬编码，按块自动分配 GPU/CPU Hessian 累加器（CUDA OOM 时自动安全回退 CPU）。

### 2. 单次顺序逐块回放（`--calibration-strategy`）
- `orbit-x2v quantize run` 新增 `--calibration-strategy {auto,multipass,sequential}`（默认 `auto`）。
- 块结构合格时，Stage 1 借助三级缓存捕获 `block[start_b]` 输入，Stage 2 同步逐块 `start_b..end_b` 单次前向回放（`weights_only=True` 安全序列化，支持 `CompressedTimestep`、原地修改 `tuple` 状态克隆、`transformer_options` 安全校验与自动回退 multi-pass，以及断点局部续跑）。
- **真实 GPU 实测（`RTX 3080 20 GiB + 31 GiB RAM`，`39.13 GiB LTX-2.5 22B BF16`，6 场景 × 4 步，12-block 切片 `0..11` 对照 `7`-pass 旧基线 `task-17680`）：**

| 指标 | 旧版 `NVMe Tier-3`（7-pass，48 blk） | `v0.9.2` `sequential` + Tier-1 常驻（12 blk 实测 / 48 blk 外推） | 对比 |
| :--- | ---: | ---: | :---: |
| 校准采集耗时 | `7,309.1 s`（`2h 01m 49s`） | `692.5 + 138.9 s` → **外推 `1,248.1 s`（`20.8 min`）** | **`5.86×` 更快（`-82.9%`）** |
| NVMe 读盘总量 | `5,810.2 GiB`（`8,065` 次 load） | `590.7 GiB` → **外推 `~618 GiB`** | **`9.4×` 更少读盘** |
| Stage 1 单步速度（`BF16`） | `42.5 s/it`（`0` 常驻） | **`28.2 s/it`**（`15` 块常驻 / `10.81 GiB` VRAM） | **`1.51×` 更快** |
| Stage 2 Hessian 设备 | 全 CPU RAM + D2H | **`12 / 12` blocks 全 GPU 原地累加**（`11.6 s/blk`） | 零 D2H 停顿 |
| 峰值内存 `VmHWM` / `VmSwap` | `19.63 GiB` / `~0` | **`4.786 GiB`** / `0.911 GiB`（OS 残留页） | 峰值 RAM 显著下降 |
| **Hessian 数值一致性**（`0,3,6,9,11`） | 基准 | **`min_cos = 1.00000000`**，**`max_rel_l2 = 1.9e-06`** | 数学级等价 |

### 3. RAM 优先 `BoundedStateStore` 与透明读写预估（`io_estimate`）
- 新增共享 `BoundedStateStore`（接入 `quantize_calibrate.py` 与 `quantize_h3.py`）：内存充裕时中间状态全程驻留 RAM（`mode="ram"`、**`disk_write_gib=0.0`**、不创建临时目录）；仅内存紧张时原子溢写磁盘并在退出时自动清理。
- `estimate_quantize_plan(...)` 与 `orbit-x2v quantize plan` 新增 `io_estimate` 输出（`run` 启动时同步日志提示）。在 `LTX-2.5 22B BF16` 上预估 `hessian_cache_write=91.50 GiB`（与实测 `92 GiB` 误差 `<0.6%`），明确说明顺序读不消耗 SSD TBW 并建议复用 `--hessian-cache-dir`。

### 4. `MiniMax-H3` NVMe Tier-3 修复与消费卡端到端实测
- 修复 `build_nvme_calibration_model()` 常驻张量与 ComfyUI `copy_()` dtype 一致性（`video_patch_proj` / `audio_patch_proj` `float32`），以及剪枝 AdaLN `t_emb` 回放 dtype 对齐。
- **`SingularityV3-x-10ErosMax-Ref2VA`（`37.54 GiB BF16`，`RTX 5060 Ti 16 GiB + 30 GiB RAM`）**：
  - 4 个变体全部 `200/200` 层、`0` 跳过、`verify --compare-source` `PASS`、`swap_delta=0.0 MiB`（`convrot_ldlq w4a8` 峰值 RSS `5.81 GiB`、VRAM `3.27 GiB`）。
  - 3 个未见 Ref2VA 场景（`832×480×124f`，20 步对比 `INT8 ConvRot` teacher，`12/12` `nonfinite=0`、`clip=0.0`）：
    - `kagura_yorozuya`：`convrot_ldlq_hybrid_w6` **`24.32 dB / v_corr 0.9621 / aEnv 0.9524`**（`243.6 s`），`convrot_ldlq_w4a8` **`21.28 dB`**（`243.7 s`），对比零校准 `rtn_w4a8` `14.86 dB` 与中段未校准 `hybrid_nvfp4_w6` `14.57 dB`（`235.2 s`，原生 `scaled_mm_nvfp4=4560`、`dequant=0`）。
    - `scene_d_v4`：`hybrid_nvfp4_w6` **`22.40 dB`**（`rms=1.589`），`convrot_ldlq_w4a8` `21.27 dB`（`aEnv=0.9626`），`convrot_ldlq_hybrid_w6` `21.21 dB`（`aEnv=0.9847`），`rtn_w4a8` `20.54 dB`。
    - `scene_d_bridge`：全部 4 变体均出现长焦机位构图分叉（`14.00–14.23 dB`，主观画质锐利连贯）。
- **`LTX-2.5 22B BF16` 6 场景（`RTX 3080 20 GiB + 31 GiB RAM` → `RTX 5060 Ti 16 GiB`）**：
  - 未见留出对比 `BF16` teacher（Tier-1 常驻 `15` blocks / `10.81 GiB`，`VmHWM=16.84 GiB` vs 原生 `79.36 GiB`）：
    - `holdout_02_platform`：从 2 场景的 `-1.63 dB` 逆转为 **`+3.75 dB`（`23.79 dB` W4A8）** 与 **`+4.68 dB`（`24.72 dB` hybrid_w6）**（`rtn_w4a8` `20.04 dB`）。
    - `holdout_01_robot`（诚实记录混合差距）：`convrot_ldlq_w4a8` `17.63 dB` / `hybrid_w6` `18.40 dB` 对 `rtn_w4a8` `19.33 dB`（差异源自背景家具与动作相位偏移；RTN 在极安静音频 `teacher_rms=0.00228` 下音量减半至 `rms_ratio=0.485`，而 `ldlq` 保持 `1.18–1.24`）。
  - 原生 ComfyUI `RTX 5060 Ti 16 GiB` 推理验证（`768×448×65f`，8 步，零 OOM，`nonfinite=(0,0)`）：
    - `w4a8`（`14.36 GiB`）：**`1.11 s/it`**（`14.06 s / 9.29 s`），`peak_vram_alloc=14.97 GiB / reserved=15.08 GiB`。
    - `hybrid_w6`（`15.44 GiB`）：**`1.17 s/it`**（`14.61 s / 9.50 s`），`peak_vram_alloc=14.34 GiB / reserved=14.57 GiB`。

### 5. 端到端 `prep-calib` 校准链路与 `--emit-card` 模型卡生成
- **`orbit-x2v quantize prep-calib`（`orbit_x2v/comfy_bridge/quantize_prep_calib.py`）**：打通校准包生成链路，支持自动模型族识别、纯 CPU `--dry-run`、MiniMax-H3 `t2va`，并在 `orbit-x2v quantize run` 中自动引导 ComfyUI 环境。
- **`--emit-card`（`orbit_x2v/quantize/model_card.py`）**：纯标准库实现（零 `torch` 依赖），接入 `quantize run` 与 `quantize verify`，一键生成可直接复制的 Markdown 模型卡片段（含 `orbit-x2v` YAML 标签、可选徽章、实测体积/层数/FP64 SQNR 校验表、复现命令及自愿 Apache-2.0 署名倡议）。

---

## 验证与已知局限
- **实机 GPU 单测**：`RTX 3080` 上 `test_v091_quantize_{nvme,calibrate,engine,multifamily}.py` **`35 passed`（0 failed, 0 skipped）**。
- **诚实局限**：中段未校准的 `hybrid_nvfp4_w6`（`four_over_six_ulp` RTN 中段 + 校准 W6 首尾）在 Blackwell 上可原生零反量化提速约 `5%`，但 `kagura_yorozuya` 出现手臂动作分叉且音频偏响（`rms_ratio=1.52–1.59`）；跨显卡高保真演示仍推荐已校准的 `convrot_ldlq_hybrid_w6`。
- 完整参数与实测表格见 [docs/QUANTIZATION_ENGINE.md](QUANTIZATION_ENGINE.md)。

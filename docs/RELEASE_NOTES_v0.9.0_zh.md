# OrbitX2V `v0.9.0` 更新说明

[English](RELEASE_NOTES_v0.9.0.md) | **简体中文**

> 本版本合入 `Sol-Attn`、`SLA` 与 `VSA2` 稀疏注意力后端及统一 `[orbit:perf]` 遥测，强化混合 SVDQ LoRA 原子挂载与未锁页流式拷贝安全性，补齐 42 块剪枝 MiniMax-H3 兼容性，并发布外部 ComfyUI 解耦蓝图。下文严格区分 `DiT only` 与端到端耗时，并如实标注稀疏注意力的构图/轨迹漂移边界。

---

## 核心新增

### 1. 稀疏注意力后端（`Sol-Attn` / `SLA` / `VSA2`）
- 在 `orbit_x2v/dense/fast_attention.py` 接入 `comfy_kitchen.sol_attn`、`sla` 与 `vsa2_attn`，内置 `dense_blocks=(0, 1)` 保护、`Path-1` VSA2 门控/序列检查（`vsa2_gate_unavailable`、`vsa2_seq_mismatch`）与引用计数块索引跟踪器（`_orbit_bidx_tracker`）。
- 在 `ComfyUI-OrbitX2V` 暴露 `sparse_attention` 下拉选项与 FastH3 `vsa2` 预设（含 `cu128`/CPU 回退守卫）。

#### 同权重 `DiT only` 实测（`832×480 · 124 帧 · 20 步`）

| 显卡与权重 | SDPA 基线（DiT） | `Sol-Attn (tau=1.0)`（DiT） | 峰值显存 | 备注 |
| :--- | ---: | ---: | ---: | :--- |
| `RTX 5060 Ti 16 GB` · `FL2VA NVFP4` | `249.89 s` | **`117.05 s`**（`2.13×`） | `13.11 GiB` | `960/1000` 加速（`dense_blocks=0–1`），`20.72 dB` PSNR |
| `RTX 4090 D 24 GB` · `FL2VA SVDQ` | `89.35 s` | **`42.82 s`**（`2.09×`） | `11.36 GiB` | `960/1000` 加速，`12.83 dB` PSNR（存在构图/轨迹漂移） |
| `RTX 3080 20 GB` · `FL2VA SVDQ`（Harness） | `571.79 s` | **`106.35 s`**（`5.38×`） | `11.50 GiB` | `960/1000` 加速，Harness 对照 |

- **如实限制**：稀疏注意力可能改变机位构图与运动轨迹；追求与教师逐像素对齐的回归门禁请继续使用 `exact_sdpa` 或 `SageFP8`。
- **`SLA` 说明**：使用 `kof=None` 可避免 `kof=0` 导致的退化（`RTX 4090 D`：`43.74 s` / `2.04×` / `15.68 dB`；`RTX 5060 Ti`：`~119 s`）。
- **`FastH3-Omni` + `VSA2`**：Blackwell `cu130` 实测通过（`RTX 5060 Ti`：`64.51 s` / `1.68×`）。

### 2. 混合 SVDQ LoRA 原子挂载与社区生态验证
- 加固 `apply_lora_to_svdquant_model`（`orbit_x2v/dense/loader.py`）：增加键重叠拒绝、`meta` 张量预检、Phase 4 原子回滚，以及未锁页流拷贝前 `wait_event` 保护（`orbit_x2v/dense/streaming.py`）。
- 已完成多款社区适配器挂载与稳定性验证（挂载时无需将整个底模反量化）：
  - `CodecOPSD-H3-Ref2VA`：`296/296` 匹配、`0` 未匹配（`RTX 4090 D` + `Sol-Attn` DiT `50.61 s`）。
  - `lightx2v/Minimax-h3-Turbo`（`4step v1.3` / `8step v1.2` / `ref2v_turbo_8step_v1.1`）：`208/208` 模块匹配（内存挂载步骤 `0.013–0.025 s`）。**剪枝底座提醒**：`fl2v_turbo_8step_v1.2`（`153` 个张量）与 `DWD_Ultraframe`（`102` 个张量）包含未剪枝 `.adaln_proj.` 键（`in=2688` vs 剪枝 `in=8`），挂接剪枝 `adaln_curve_grid` 底座时需跳过 `.adaln_proj.`。
  - `Character-Swap-LoRA v1.5`：`208/208` 匹配（`Singularity V3` 上验证稳定性，未做人物身份替换保真度测试）。

### 3. 42 块剪枝 MiniMax-H3 兼容与配套量化权重
- 新增纯 CPU 单测（`tests/test_v09_h3_42b.py`），并在 `RTX 4090 D 24 GB`、`RTX 5060 Ti 16 GB`（常驻 `99.24 s` DiT）与物理 `10 GB CMP 90HX`（`8.97 GiB` DiT 峰值，未锁页流式回退）跑通 42 块真实 BI 剪枝权重。
- 将已有 **GPTAQ + SVDQuant (`r=32`)** 方法适配至 MiniMax-H3 产出的配套权重（`OrientLuna/MiniMini-H3-Realita` 与 `OrientLuna/MiniMini-H3-Singularity-V3-4-bit`——ModelScope 沿用 `MiniMini-H3-Singularity-V3` 仓库名并配显示别名；`W4A8` `12.97 GiB` / `NVFP4` `11.94–11.95 GiB`）已暂存私有 Hugging Face / ModelScope 仓库，详细消融数据与 MiniMax H3 社区协议见对应模型卡。
- 已完成 `MiniMini-H3-Singularity-V3-4-bit` **`NVFP4`** Blackwell 双平台端到端实测（`832×480 · 124 帧 · 20 步`，`0` NaN，`strict_ok=true`）：
  - `RTX 5060 Ti 16 GB (sm_120)` · Scene B：原生精确注意力 DiT `248.57 s`（`12.29 s/it`，总计 `290.68 s`，DiT 峰值 `12.12 GiB` / 总峰值 `14.67 GiB`，`audio_rms=0.05507` / `clip=0.0`）；**`Sol-Attn (tau=1.0)` DiT `117.33 s`（`5.71 s/it`，`2.12×`，DiT 峰值 `13.11 GiB`，`960/1000` fast calls）**。
  - `DGX Spark GB10 UMA (sm_121)` · Scene E（与 `llama-server` 共驻）：DiT **`191.33 s`**（`9.43 s/it`），总计 `574.58 s`（三阶段子进程隔离），CUDA 峰值 `14.09 GiB`（最低可用内存 `12.18 GiB` @ 32B TE / `19.58 GiB` @ DiT），`audio_rms=0.00669` / `peak=0.2865` / `clip=0.0`。
- 新增外部 ComfyUI 解耦蓝图 [V09_COMFYUI_DECOUPLING_PLAN.md](V09_COMFYUI_DECOUPLING_PLAN.md)。

---

## 验证与已知限制
- **测试状态**：`orbit-x2v` 本地 `332 passed`、`ci/v0.9.0-precheck` 扩展矩阵全绿（`py3.11–3.13` Linux/Windows + portable）；`ComfyUI-OrbitX2V` `87 passed`；`check_platform_imports.py --mode full` 通过（`modules=14 ast_violations=0`）。
- **配套权重状态**：`MiniMini-H3-Singularity-V3-4-bit`（`W4A8` + `NVFP4`）已完成 `4090 D` / `RTX 5060 Ti` / `DGX Spark` 三平台实测并备齐 `demos/5060ti_nvfp4_ref2va.mp4` 与双语模型卡（待手动公开）；`MiniMini-H3-Realita` 的 `NVFP4` 权重在公开前仍待补做 `RTX 5060 Ti` 端到端冒烟。
- **未纳入 / 暂缓项**：`FITQ` trellis 权重依赖外部自定义 `comfyui-fitq` 算子（原生 `comfy_kitchen` 与 `orbit-x2v` 均不支持）；Wave 3 的 42 块恢复 LoRA 仍待多提示词泛化验证后再决定是否公开。

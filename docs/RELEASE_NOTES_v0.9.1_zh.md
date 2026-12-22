# OrbitX2V `v0.9.1` 更新说明

[English](RELEASE_NOTES_v0.9.1.md) | **简体中文**

> 本版本引入面向消费级显卡与 31–32 GiB 主机内存的 **零 ComfyUI 依赖流式量化引擎**（`orbit_x2v/quantize/`、`orbit-x2v quantize {solvers,plan,run,verify}`），包含零 `mmap` 流式读写、零拷贝预留对齐 safetensors 写入器、GPU ConvRot + 融合 Triton group-16 LDLQ + 分块 FP32 Cholesky、多家族通用 Hessian 校准（`MiniMax-H3`、`LTX-2.5 22B`、`Wan2.2 14B`、`HunyuanVideo 1.5`），以及显式 NVMe Tier-3 分块流式校准。下文严格区分验证范围与提交号，并如实记录所有负向结果。

---

## 核心新增

### 1. 零 ComfyUI 依赖流式量化引擎（`orbit_x2v/quantize/`）
- 新增 `orbit-x2v quantize {solvers,plan,run,verify}` CLI：核心包不依赖 ComfyUI，`plan` 模式不导入 `torch`。
- **求解器与格式**：
  - `ConvRotLDLQSolver`（`w3a8` / `w4a8` / `w5a8` / `w6a8`），按 Apache-2.0 `NOTICE` 致谢 `ComfyUI-FITQ` / `Morrowmake/fitq`（不包含 `CC-BY-4.0` 的 `FORMAT.md`/向量与 GPL `QuIP#`）。
  - `RTNGroupedSolver`（`w3a8`–`w6a8`），以及原生 ComfyUI 兼容的 `NVFP4RTNSolver` / `NVFP4LDLQSolver`（支持 `standard`、`four_over_six`、`four_over_six_ulp` `±1 ULP` 搜索与 `group_act_order` 16 列置换，无 `SVDQ32` 旁路）。
  - `hybrid_w6` / `hybrid_nvfp4_w6` 混合格式调度、共享输入 Cholesky `u_cache` 复用，以及基于 H 加权误差的 W4 vs W6 敏感度分析与贪心预算分配器（`allocator.py`）。
- **四家族 Profile（`orbit_x2v/quantize/profiles.py`）**：`MiniMax-H3`（50 块，双流音画）、`LTX-2.5 22B`（48 块、1,344 层，BF16 与 `int8_tensorwise` ConvRot 源）、`Wan2.2 14B`（40 块、400 层，FP8-Scaled 与 BF16）、`HunyuanVideo 1.5`（跨 `double_blocks.` 与 `single_blocks.` 单调全局块号，原样透传 `byt5_in`/`*_mod`）。
- **原子断点续跑与溯源**：`QuantizeCheckpointJournal` 对 `source_content_id`、各格式 `effective_solvers` 与 `source_dtype`（`auto`/`fp32`/`bf16`）做指纹绑定；输出文件头写入 `"_orbit_quant_engine"` 与 `"w4a8_pack_layout": "comfy_bitplane_v2"`。
- **校验 CLI**：`quantize verify --compare-source` 对源权重计算精确 FP64 SQNR/余弦，检测截断与未知格式，并标记 `2b90a27` 之前旧纯 PyTorch 回退位流导出的非 4-bit 文件。

### 2. 零 `mmap` 流式读取与零拷贝预留对齐写入器
- **`SafetensorsStreamReader`**：将全文件 `safetensors.safe_open()` `mmap()` 替换为有界 `seek()`/`readinto()` 读取（≥ 4 MiB 张量执行 `POSIX_FADV_DONTNEED`，严格校验字节偏移），并提供线程安全的 `os.preadv()` `read_range_into()` / `read_tensor_into()`，消除 31 GiB 内存 Linux 主机上 39+ GiB 权重的 `CommitLimit` `ENOMEM` 报错。
  - 在 `RTX 5060 Ti 16 GB` 上（`Wan2.2 Fun-VACE 14B` FP8-Scaled → `10.439 GiB` `rtn w4a8`，输出逐字节一致），`peak_rss` 下降 **93.6%**（`17.237 → 1.104 GiB`，`swap_delta=0.0 MiB`，`45.77 s` vs `37.34 s`）。
- **`IncrementalSafetensorsWriter`**：预留 64 字节对齐的 ASCII 空格填充 JSON 文件头（上限对齐至 `99,999,992 B`，与 ComfyUI 一致），通过 memoryview 顺序直写张量，**消除 `.body.tmp` 二次整包拷贝**（`copied_body=false`；罕见头溢出时安全回退拷贝重写）。磁盘预检从 `2×/3×` 收紧至 **`1×/2× + header + 1 GiB`**。
  - 本机 `RTX 3080 20 GiB + 31 GiB RAM`（`39.13 GiB LTX-2.5 22B BF16` → `14.36 GiB` `rtn w4a8`，`9,725` 个键，`113dfef`）：`write_s` 从 **`33.43 → 4.293 s`（NVMe 上 `7.8×`）**，`copied_body=false`（`header=1,459,806 B`，`reserved=4,194,360 B`），`total_s=115.87 s`，`peak_rss=1.381 GiB`，`peak_vram=0.91 GiB`，`safe_open()` 通过，`verify --compare-source` **`22.732 dB / cos 0.997331`**。
- **物理 10 GB `CMP 90HX` 实测**：完整 `39.13 GiB LTX-2.5 22B BF16`（`nvfp4_rtn 4/6+ULP`，第 8 块中断后 `--resume` 恢复 `9/48`）耗时 `207.78 s`，输出 `14.336 GiB`，`peak_rss=1.378 GiB`，`peak_vram=1.282 GiB`，`swap_delta=0.1 MiB`，`21.731 dB / cos 0.996639`。

### 3. GPU ConvRot、融合 Triton group-16 LDLQ 与分块 FP32 Cholesky
- 将 Hadamard 旋转、设备原生 W3/W4/W5/W6 打包、分块 FP64 SQNR 与缓存旋转/码本张量迁移至 `run_dev`（CPU 与 CUDA 打包逐字节一致）。
- 用融合 Triton group-16 核（支持 `stride_u_c` 列主序 CUDA `solve_triangular`、`s_channel.stride(0)==1` 守卫、严格 `<`  tie-break、重复量化级精确匹配）加组级尾部 `addmm_` 替代逐列 Python 循环。
- 新增分块有界 `_prepare_hessian_fp32`（`cholesky_ex` + `info` 校验，`5×` 面板工作区估算）及带最后消费者回收的 GPU FP32 共享 `u_cache`。

#### 真实维度单层对拍（`RTX 3080 20 GiB`，`113dfef`）

| 张量形状 | 优化前 | 优化后 | LDLQ 核 vs 回退 | SQNR 对齐 | 峰值显存 |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `4096×4096`（`attn1.to_q`） | `2.88 s` | **`0.215 s`**（`13.3×`） | `0.138 s` vs `0.463 s` | `22.5557` vs `22.5557`（`Δ=0.00001 dB`） | `0.572 GiB` |
| `4096×16384`（`ff.net.2`） | `12.26 s` | **`1.640 s`**（`7.5×`） | `0.550 s` vs `2.331 s` | `22.7554` vs `22.7554`（`Δ=0.00001 dB`） | `3.008 GiB` |

### 4. 多家族通用 Hessian 校准与真实 `LTX-2.5 22B` 留出验证（`eeea7c0`）
- 新增基于 forward hook 的 `GenericBlockHessianCollector`（`orbit_x2v/comfy_bridge/quantize_calibrate.py`），支持四大家族、`shared_input_group` 去重、紧凑 `"shared_groups_v1"` 缓存（向后兼容旧逐层缓存）、`weights_only=True` 纯张量音画 latent 重建（`LTXVConcatAVLatent`）、有界校验 `sigmas`（`<= 4096`）、`cfg=1.0` `BasicGuider` 快速路径、`"calib_semantics": "comfy_calib_v2"`，以及有界显存分块 GPU-Gram → CPU 累加（`tile_k=4096`，关闭 TF32，单块 OOM 回退）。
- **`workstation-3080`**（`RTX 3080 20 GiB + 123 GiB DDR3 + SATA SSD`，`comfy-kitchen==0.2.44`）真实 `39.13 GiB LTX-2.5 22B BF16` 端到端校准（2 个获批室内场景：`pottery` + `coffee`）：
  - 分块 GPU-Gram 消除 DDR3 CPU 节流：`32–100+ s/it`（12 块）降至平稳 **`24.16–24.90 s/it`**（16 块，3 pass，`collect_s=2,577.5 s`，`92 GiB` 缓存，`swap_delta=0.0 MiB`）。
  - 配对 48/48 块全量量化（`1,344/1,344` 层、`0` 跳过、`verify --compare-source` `24` 层 `ok=true`、`swap_delta=0.0 MiB`）：

| 变体 | 体积 | 缓存 | `read / solve / write / total` | 峰值 RSS / 显存 | 24 层权重 SQNR / cos |
| :--- | ---: | :--- | :--- | :--- | :--- |
| `rtn`（`w4a8`） | `14.354 GiB` | 无 | `146.8 / 71.0 / 557.1 / 827.9 s` | `1.25 / 2.66 GiB` | **`22.728 dB`** / `0.997329` |
| `convrot_ldlq`（`w4a8`） | `14.354 GiB` | `0 hit / 48 miss` | `122.8 / 3,496.4 / 525.4 / 4,572.7 s`（含校准 `7,253.8 s`） | `7.06 / 4.82 GiB` | `19.704 dB` / `0.994611` |
| `convrot_ldlq`（`hybrid_w6`，`edge=2, tail=10`） | `15.432 GiB` | **`48 hit / 0 miss / 0 pass`** | `126.9 / 3,412.7 / 538.6 / 4,514.6 s` | `4.25 / 4.76 GiB` | `22.406 dB` / `0.995744` |

  - 未见留出集端到端音画实测（`RTX 3080 20 GiB`，`768×448×65f`，`8` 步蒸馏，`euler`，`cfg=1.0`，`48 kHz`，`0` NaN/Inf）。热态降噪提速 **`4.0×`**（`BF16 28.81 s / 18.43 GiB` → `W4A8 7.16–7.17 s / 14.83 GiB`，`hybrid_w6 7.18 s / 15.97 GiB`）：
    - `holdout_01_robot`（`t_rms=0.002043`）：`rtn` `PSNR 19.21 dB / v_corr 0.8758 / aEnv 0.8235 / rms 0.519` vs `convrot_ldlq` **`19.24 dB / 0.8818 / 0.8741 / 0.749`** vs `hybrid_w6` `19.19 dB / 0.8804 /` **`0.9407 / 0.792`**（`clip=0.0`）。
    - `holdout_02_platform`（`t_rms=0.097065`，如实记录像素负向差值）：`rtn` **`PSNR 18.86 dB / MAE 18.01 / v_corr 0.8832`**（`aEnv 0.9229 / rms 0.953`）vs `convrot_ldlq` `17.23 dB (-1.63 dB) / 21.91 / 0.8311`（**`aEnv 0.9312 / rms 0.960`**）vs `hybrid_w6` `17.33 dB (-1.53 dB) / 21.29 / 0.8304`（`aEnv 0.9159 / rms 1.038`，`clip=0.0`）。人工目视确认三组渲染均清晰无伪影，`-1.63 dB` 像素差来自仅用 2 个室内场景校准导致的轻微列车透视/薄雾构图偏移。

### 5. 显式 NVMe Tier-3 分块流式校准（`nvme_calibration.py`）
- 新增 `--calibration-loading {comfy,nvme}` 与 `--calibration-prefetch {0,1}`（`"calib_semantics": "nvme_tier3_v1"`）。
- 在 `device="meta"` 上构建真实 ComfyUI 模型，物化前执行 RAM/VRAM 预检并过滤非扩散前缀/检查残留 meta 张量；通过有界主机暂存流式加载块（`prefetch=0` 同步或 `prefetch=1` 双缓冲工作线程 + 确认 join 与 CUDA H2D/计算事件），并在退出时安全清理 `ModelPatcher.detach()` 与 `current_loaded_models`。
- 物理 **`31 GiB RAM`** 上独立子进程 **`39.13 GiB LTX-2.5 22B BF16`** 冒烟（`1` 步，`48` 块流式加载，读取 `35.301 GiB`，`prefetch=1`，`113dfef`）：**`54.82 s`（`42.28 s/it`）**，**`VmHWM=9.369 GiB`**，**`VmSwap=0 kB`**，**`peak_vram=5.475 GiB`**，**`checkpoint_mmaps=0`**，`block_0/1` `28/28` 有限且非零。

完整 CLI 用法、参数说明与实测表见 [docs/QUANTIZATION_ENGINE.md](QUANTIZATION_ENGINE.md)。

---

## 验证与已知限制
- **单元测试与 CI 验证**：`orbit-x2v` 本地 pytest **`359 passed, 2 skipped`**（含全部 Codex 审查修复）；`ci/v0.9.1-precheck` 云端矩阵全绿——`CI / Fast`（`5/5`）与 `Compatibility / Extended`（`7/7`：`ubuntu-24.04` 与 `windows-2025` `py3.11–3.13` 及 Windows Portable `py3.13`，CPU-only Windows 为 `350 passed, 9 skipped`）；`ci/check_platform_imports.py --mode full` 通过（`modules=14 ast_violations=0`）；`ComfyUI-OrbitX2V` 保持 `v0.9.0` 无需发版。
- **验证提交范围说明**：
  - `113dfef` 完成了完整 `39.13 GiB LTX-2.5 22B BF16` `rtn w4a8` 零拷贝写入器验证、真实维度单层 Triton group-16 LDLQ + FP32 Cholesky 对拍（`Δ=0.00001 dB`），以及 48 块 1 步 NVMe Tier-3 冒烟（`block_0/1` 有限且非零）。
  - 完整 48 块 ComfyUI Hessian 校准、`convrot_ldlq` / `hybrid_w6` 全量量化与 2 场景未见音画留出评测完成于 `eeea7c0`（`workstation-3080`）。
- **如实负向结果（`Singularity-V3 Ref2VA`，`4090 D sm_89` 与 `RTX 5060 Ti sm_120`）**：
  - 混合未旋转 `nvfp4_46_rtn_ulp`（`12.745 GiB`：`152` 层未校准 RTN NVFP4 + `48` 层校准 W6）在 Blackwell `RTX 5060 Ti` 触发 `4,560` 次原生 `ck.scaled_mm_nvfp4`（`0` 反量化），较配对 `r2` W4A8 快 `2.3%–4.0%`；但在非 Blackwell `4090 D`（`sm_89`）上因反量化回退慢约 `47%`（`144.4 s` vs `98.1 s`）。
  - 在 `4090 D` 确定性 4 步教师状态测试中，未旋转 `nvfp4_46_rtn_ulp` 较校准 `ConvRot W4A8`（`r2`）在 `s0_4208`/`s6`/`s19` 上视频 MSE 高 `2.6–5×`，在 `s0_4207` 上高 **`31.9×`**（`1.42159` vs `0.04461`），`aud_rel` 高 `2×`（`0.1740` vs `0.0875`）。
  - 双向块区间交换定位 `seed=4207` Step-0 误差主要来自 `blocks[20..39]`（`v91+r2[20..39]` 恢复 `97.8%`）；等字节敏感度 W6 分配（`70` 层）未能稳定优于 `edge2+tail10`（`48` 层）。
- **校准语料多样性提示**：上述 `LTX-2.5 22B` 留出验证仅使用了 2 个室内校准场景；建议对外发布量化衍生权重前使用更丰富且域匹配的校准集。
- **旧回退位流提示**：`2b90a27` 之前通过旧纯 PyTorch 连续位流回退导出的非 4-bit `w3a8`/`w5a8`/`w6a8` 文件需重新导出（`w4a8` 不受影响）。

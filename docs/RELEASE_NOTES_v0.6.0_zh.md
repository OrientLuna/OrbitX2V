# OrbitX2V v0.6.0

[English](RELEASE_NOTES_v0.6.0.md)

`v0.6.0` 建立了 OrbitX2V 与 ComfyUI 原生显存管理框架（`ModelPatcher` / `aimdo`）之间的清晰所有权边界，将显存预算与宿主内存预算拆分规划，消除 `auto` 路由阶段的双重完整权重加载，并将节点与核心诊断升级至 `schema_version = 3`。

### 核心架构变更
- **显式驻留所有权与路由（`dense/residency.py`、`dense/stage_admission.py`、`dense/__init__.py`）**：新增 `ownership_mode`（`"auto"` / `"native"` / `"streamed"`）、`resolve_residency_ownership()` 及真实的 `residency_owner` 上报（`comfy_model_patcher`、`comfy_aimdo` 或 `orbit_streamer`）。显存充裕时直接委托 ComfyUI 原生托管；显存受限时再启用 OrbitX2V 2-slot 异步块流式引擎（`disable_dynamic=True`）。
- **显存 / 宿主内存独立预算（`dense/residency.py`）**：新增宿主内存预算与紧凑 RAM 准入工具（`plan_host_ram_budget()`、`measure_host_memory()`、`estimate_streamed_host_peak_bytes()`、`estimate_full_model_bytes()`），输出 `estimated_vram_peak_mib`、`estimated_host_peak_mib` 与 `orbit_streamer_host_peak_mib`（原生 ComfyUI 托管路径下 `estimated_host_peak_mib` 为 `null`，避免混淆）。
- **单次完整权重加载旁路（`dense/residency.py`）**：`inspect_checkpoint_residency_header()` 在实例化权重前通过文件头预判需求，使 `auto` 路由仅加载一次完整权重即可完成决策（`load_calls == 1`）。
- **原生 Patcher 与异常清理探针（`dense/residency.py`）**：`probe_native_patcher_layout()` 实测覆盖 `bfloat16`、`TensorCoreFP8Layout`、`AsymW4A8Int8Layout`（`max_diff = 0.0`），拒绝可广播输出维度错配，并验证 forward 抛出异常后的零残留清理（`post_unload_alloc_delta_bytes = 0`）。

### 多显卡真机实测结果
- **物理 RTX 5060 Ti 16 GB（原生 16 GB 及通过 `VramOccupierGuard` 模拟的 `12 GB*` / `10 GB*` 显存受压档位）**：
  - `33/33` L1 生命周期烟测全部通过（`S1–S11` × `native16` / 模拟 `pressure12` / 模拟 `pressure10`），包含可恢复 OOM 回退（`S10`）与 Orbit + 原生 LoRA 混叠（`S9`）。
  - Blackwell 原生 TensorCore NVFP4 零回退通过（MiniMini-H3 FL2VA 在 `native16` 与模拟 `pressure12` 均 `scaled_mm_nvfp4_calls = 6000`、`dequantize = 0`；MiniMini-H3 Ref2VA 在 `native16` 通过 `scaled_mm_nvfp4_calls = 6000`、`dequantize = 0`；FastH3-OmniRef QAD NVFP4 通过 `scaled_mm_nvfp4_calls = 1600`、`dequantize = 0`，峰显存 `11.059 GiB`）。
  - 6 大家族全量端到端生成通过：TriPrism -> ReGen2K 两阶段精修（`832×480×56f`）、MiniMini-H3 FL2VA SVDQ + StepCache 模拟 `pressure12`（峰显存 `8.077 GiB`，`reclaim=True`）、MiniMini-H3 Ref2VA SVDQ（`9.173 GiB`）、FastH3-Omni 8 步（`11.289 GiB`）、LTX-2.5 22B 蒸馏 W4A8（`11.036 GiB`）与 Mixed-W6W4（`11.114 GiB`）25f 音画端到端（`owner=streamed`、`load_calls=1`），以及 33 帧 Wan2.2 Fun-VACE 14B W4A8 双专家端到端 + `VaceHintStepCache("auto")`（`cpu_pinned`，峰显存 `11.671 GiB`，相对 FP8 teacher `PSNR 37.786 dB`、`SSIM 0.99845`）。
  - 多家族 `ownership_mode` 路由探测（`ComfyUI v0.49.0`）全部单次完整权重加载完成（`load_calls == 1`）且卸载残留 `0.0 MiB`：MiniMini-H3 FL2VA SVDQ `auto -> native`；LTX-2.5 22B Mixed-W6W4 `auto -> streamed`（`34/48`）；Wan2.2 Fun-VACE 14B FP8 `auto -> streamed`（`21/40`）、`native -> native`、`streamed -> streamed`。
- **物理 RTX 3080 20 GB 与 CMP 90HX 10 GB**：
  - 两张显卡均通过 `probe_native_patcher_layout(use_comfy_patcher=True)` 全部 4 项探针（`max_diff = 0.0`，异常帧后 CUDA 增量为 `0`）。
  - 物理 `20 GB` 卡在 `auto` 模式下将 HunyuanVideo 1.5 FP8（`54/54`）与 MiniMini-H3 FL2VA SVDQ（`50/50`）均路由至 `native`（`comfy_model_patcher`，卸载残留 `0.0 MiB`）；物理 `10 GB` 卡在 `auto` 模式下将 MiniMini-H3 FL2VA SVDQ 自动路由至 `streamed`（`orbit_streamer`，保留 `24/50` 块，加载显存 `5123.56 MiB`，卸载残留 `0.0 MiB`）。

### 跨平台与云端 CI 预检
- 本地通过严格版本检查、全量平台导入 AST 检查、`238 passed, 2 skipped` 单测与 wheel 构建烟测；GitHub Actions `ci/v0.6.0-precheck` 全矩阵通过 Ubuntu 24.04 / Windows 2025（`Python 3.11–3.13`）、Windows Embeddable `Python 3.13`、最低引擎兼容下限（`orbit-x2v == 0.5.4.1`）及 `ComfyUI v0.49.0` 双端验证。

\* 标有 `*` 的档位是在物理 16 GB 显卡上通过 `VramOccupierGuard` 模拟显存上限测得。

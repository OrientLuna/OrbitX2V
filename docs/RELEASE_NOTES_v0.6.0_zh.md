# OrbitX2V v0.6.0

[English](RELEASE_NOTES_v0.6.0.md)

`v0.6.0` 建立了 OrbitX2V 与 ComfyUI 原生显存管理框架（`ModelPatcher` / `aimdo`）之间的清晰所有权边界，将显存预算与宿主内存预算拆分规划，消除 `auto` 路由阶段的双重磁盘加载，并将节点与核心诊断升级至 `schema_version = 3`。

### 核心架构变更
- **显式驻留所有权与路由（`dense/residency.py`、`dense/stage_admission.py`）**：新增 `ownership_mode`（`"auto"` / `"native"` / `"streamed"`）、`resolve_residency_ownership()` 及真实的 `residency_owner` 上报（`comfy_model_patcher`、`comfy_aimdo` 或 `orbit_streamer`）。显存充裕时直接委托 ComfyUI 原生托管；显存受限时再启用 OrbitX2V 2-slot 异步块流式引擎（`disable_dynamic=True`）。
- **显存 / 宿主内存独立预算（`dense/residency.py`）**：新增宿主内存预算与紧凑 RAM 准入工具（`plan_host_ram_budget()`、`measure_host_memory()`、`estimate_streamed_host_peak_bytes()`、`estimate_full_model_bytes()`），输出 `estimated_vram_peak_mib`、`estimated_host_peak_mib` 与 `orbit_streamer_host_peak_mib`（原生 ComfyUI 托管路径下 `estimated_host_peak_mib` 为 `null`，避免混淆）。
- **单次完整权重加载旁路（`dense/residency.py`）**：`inspect_checkpoint_residency_header()` 在实例化权重前通过文件头预判需求，使 `auto` 路由仅加载一次完整权重即可完成决策（`load_calls == 1`）。
- **原生 Patcher 与异常清理探针（`dense/residency.py`）**：`probe_native_patcher_layout()` 实测覆盖 `bfloat16`、`TensorCoreFP8Layout`、`AsymW4A8Int8Layout`（`max_diff = 0.0`）以及 forward 抛出异常后的零残留清理（`post_unload_alloc_delta_bytes = 0`）。

### 多显卡真机实测结果
- **物理 RTX 5060 Ti 16 GB（原生 16 GB 及通过 `VramOccupierGuard` 模拟的 12 GB / 10 GB 显存受压档位）**：
  - `33/33` L1 生命周期烟测全部通过（`S1–S11` × `native16` / 模拟 `pressure12` / 模拟 `pressure10`），包含可恢复 OOM 回退（`S10`）与 Orbit + 原生 LoRA 混叠（`S9`）。
  - Blackwell 原生 TensorCore NVFP4（`F1_nvfp4_fl2va`）在 `native16` 与模拟 `pressure12` 档均原生通过（`scaled_mm_nvfp4_calls = 6000`，`dequantize_nvfp4_calls = 0`）。
  - 33 帧 Wan2.2 Fun-VACE 14B W4A8 双专家端到端生成 + `VaceHintStepCache("auto")`（`cpu_pinned`）通过验证，峰值分配显存 `11.671 GiB`（采样 `378.33 s`，相对 FP8 teacher `PSNR 37.786 dB`、`SSIM 0.99845`）。
  - 多家族 `ownership_mode` 路由探测（MiniMini-H3 FL2VA SVDQ、LTX-2.5 22B SVDQ、Wan2.2 Fun-VACE 14B FP8）均保持单次加载（`load_calls == 1`）且卸载后 CUDA 残留 `0.0 MiB`。
- **物理 RTX 3080 20 GB 与 CMP 90HX 10 GB**：
  - 两张显卡均通过 `probe_native_patcher_layout(use_comfy_patcher=True)` 全部 4 项探针（`max_diff = 0.0`，异常帧后 CUDA 增量为 `0`）。
  - 物理 `20 GB` 卡在 `auto` 模式下将 HunyuanVideo 1.5 FP8 与 MiniMini-H3 FL2VA SVDQ 均路由至 `native`（`comfy_model_patcher`，卸载残留 `0.0 MiB`）；物理 `10 GB` 卡在 `auto` 模式下将 MiniMini-H3 FL2VA SVDQ 自动路由至 `streamed`（`orbit_streamer`，保留 `24/50` 块，加载显存 `5123.56 MiB`，卸载残留 `0.0 MiB`）。

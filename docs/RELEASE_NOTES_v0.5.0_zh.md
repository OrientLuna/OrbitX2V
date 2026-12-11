# OrbitX2V `v0.5.0` 发布说明

[English](RELEASE_NOTES_v0.5.0.md) | **简体中文**

**发布日期**：2026-12-11  
**版本主线**：多家族稠密模型架构解耦、统一紧显存（`8–20 GB`）编码与适配器运行时、全家族原生 ComfyUI LoRA 零重打包旁路、`pi-H3`（`2/4 步 + DWD`）端到端闭环、基于实时 `comfy_kitchen` 探针与 CUDA OOM 安全检查点的自适应调度，以及物理 `10 GB` / `20 GB` / `48 GB`（`Wan2.2 A14B`、`HunyuanVideo 1.5`、`LTX-2.5 22B`）与物理双卡 `UlyssesSP SP=2` 实测验收。

---

## 核心更新

### 1. 多模型架构解耦与自动发现
- **`BlockSequenceProtocol`（`orbit_x2v/dense/block_protocol.py`）与入口发现（`orbit_x2v/plugins/discovery.py`）**：将 2 槽块流式、`StepCache` 与 `SequenceChunkedMLP` 从单一家系假设中彻底解耦，内置 **`Wan2.2`**、**`HunyuanVideo 1.5`** 与 **`LTX-2` / `LTX-2.5`** 结构化模型插件。
- **统一原语与能力边界声明（`orbit_x2v/runtime_primitives.py`、`orbit_x2v/cli.py`）**：收敛准入判定、`SingleCopyPinnedStreamer` 零 Swap 引擎与中英双语越界提示；在 CLI 与探测输出中显式声明**非 CUDA 加速卡暂不可用（仅保留抽象契约）**，且 MoE 支持定位于经验证家系适配器而非全家族零代码通用执行。

### 2. 统一紧显存 Stage-1 编码器与 `pi-H3` DWD 完整支持
- **`orbit_x2v/encoder_runtime.py` 与 `orbit_x2v/dense/text_encoder.py`**：将 `Qwen3-VL-8B + ClipProj` 轻量编码路径收敛至统一运行时，支持 `bitsandbytes` NF4（`orbit-x2v[bnb]`）与零依赖 INT8 自动回退以打通 `10 GB` 显存 `MiniMini-H3` 完整端到端出图；同时坚持重型 `32B` 编码器显存越界快速拒绝静默降级。
- **`orbit_x2v/dense/pi_h3.py`**：支持 2/4 步 DX 调度与 DWD 像素直出（跳过 `4.9 GiB` Video VAE），并在 `PiH3Contract` 中精确计量完整适配器体积（`dwd_size_gib` + `adapter_patch_size_gib` 共 `3.55 GiB`），让 `keep_gpu_blocks=-1` 在 `10G`/`20G`/`24G` 显卡上自动计算安全常驻块数。

### 3. 全家族原生 LoRA 零重打包旁路与 CUDA 安全检查点
- **原生 LoRA 旁路与异常加固（`orbit_x2v/dense/loader.py`）**：补齐 `LoRA / LoCon / LoHa / LoKr / DoRA` 映射与旁路，彻底消除 SVDQuant/W4A8 层挂载原生 LoRA 时的丢键与 CPU 重量化长卡顿；加固 `SVDQuantBypassLinear._apply()` 防止 OOM 回滚二次崩溃。
- **实时后端探针、外部显存感知与 OOM 自适应降块（`ComfyUI-OrbitX2V`）**：
  - 在 `20 GB+` 显卡豁免标准 `TensorCoreFP8*`（`Wan2.2`）交还 `comfy_aimdo`，在 `<11.5 GiB` 显存下主动接入 `orbit_x2v_2slot_streamer`，同时保护各类量化模型不误交还。
  - 新增 `OrbitX2VLoadTextEncoder(unload_after_encode="auto")` 解决 `≤20 GB` Stage-1 CLIP+VAE 共存 OOM；新增实时 `comfy_kitchen` 后端/算子探针、非双重扣减的外部显存检查点、以及受控 CUDA OOM 降块重试（20G 真机 `40 → 27` 一次拉起并通过 `clone`/重载一致性验证）。
- **机械盘连续加载优化（`orbit_x2v/dense/parallel_loader.py`）**：HDD 自动启用 `POSIX_FADV_SEQUENTIAL` 与单线程串行加载。

### 4. 真机拓展验收汇总
- **物理 `10 GB`（`sm_86`）**：
  - `MiniMini-H3 + pi-H3 DWD`（`640×384×22f`）音画完整端到端通过（Stage-2 峰 **`8.40 GiB`**，`50.73s`）。
  - `Wan2.2 A14B 双专家 FP8`（`832×480×33f`，20 步高/低噪分段接力 + 16 通道 `wan_2.1_vae`）完整端到端出图通过（`keep=12/40`，Stage-2 峰 **`7.02 GiB`** NVML / `14.04 GiB` 内存 / `477.1s`）。
  - `HunyuanVideo 1.5 480p T2V FP8`（`832×480×33f`，30 步，`CFG 1.0`）完整端到端出图通过（`keep=32/54`，Stage-2 峰 **`6.33 GiB`** NVML / 总 `159.8s`）。
- **物理 `20 GB`（`sm_86`）**：`MiniMini-H3 + 32B 编码 + pi-H3 DWD`（`1024×576×124f`）零手动参数全自动端到端通过（Stage-1 `16.86 GiB` 自动释放至 `0.73 GiB`，Stage-2 自动 `26/50` 峰值 **`15.52 GiB`**），且兼容上述全部 `10–16 GB` 端到端工作流。
- **物理 `48 GB` 与双 `48 GB`**：`LTX-2.5-22B INT8-ConvRot`（`768×512×49f @ 24 fps` + `48 kHz` 立体声，8 步蒸馏）端到端出图通过（Stage-2 峰 **`20.29 GiB`**，去噪仅 `2.30s` / `3.47 it/s`）；物理双 `48 GB` 上 `UlyssesSP`（`SP=2` NCCL，无 P2P）实现 `0.0` 误差与 **`1.125×`**（`32k`）/ **`1.431×`**（`65k`）/ **`1.671×`**（`131k` tokens）加速，并通过 `DP=2` 并发池与 `StageRPC` `cuda:1↔cuda:0`（误差 `0.0`）回归。

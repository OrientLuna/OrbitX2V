# OrbitX2V `v0.4.0` 版本发布说明

[English](RELEASE_NOTES_v0.4.0.md) | **简体中文**

**发布日期**：2026-12-04  
**版本主旨**：在保留 `LingBot-30B`、`MAGI-2-114B NVFP4` 与 Triton 融合算子栈的基础上，合入 **稠密 `MiniMini-H3` 推理栈**（`FL2VA` / `Ref2VA` / `Regen2K`）、**DGX Spark 统一内存（`uma_resident`）自动调度**、**并发与异构 RPC 原语**、**实验性 `Wan2.2` 双专家适配器**，并与 [`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V) **`v0.4.0`** 完成单一真源架构整合。

---

## 核心更新内容

### 1. 稠密 `MiniMini-H3` 引擎（`orbit_x2v/dense/` 与 `orbit-x2v dense`）
- **`load_pruned_diffusion_model` 与 `SVDQuantBypassLinear`**：原生加载异构剪枝宽度、混合 `W3A8/W4A8` 量化与 Rank-32 SVDQuant 低秩旁路权重。
- **`load_safetensors_parallel`**：多线程只读 `mmap` safetensors 加载器（8.75 GiB / 1,356 张量实测 `~9.0 GiB/s`，逐字节无损）。
- **`FixedSlotBlockStreamer` 与 `SequenceChunkedMLP`**：双槽固定地址异步预取环（`rel_l2 = 0.0`），将 33B Ref2VA 峰值压入 `9.02 GiB`（`keep=20`，`<12G`）与 `4.89 GiB`（`keep=0`，`<8G`），并使 Regen2K `1080p/2K` 落入 `12.92–14.06 GiB`。
- **无头 CLI 与预设模板**：新增 `orbit-x2v dense`、[scripts/verify_16g.py](../scripts/verify_16g.py)，以及 `configs/minimini_h3_*_svdq_16g.json` 与 `configs/dense_h3_ref2va_{16g,12g,8g}.json`。

### 2. 统一内存（`uma_resident`）自动支持（`orbit_x2v/uma.py`、`orbit_x2v/hardware.py`）
- `torch` 延迟导入探测统一内存设备（确保未安装 PyTorch 时 `orbit-x2v info` 与 `orbit-x2v topology` 仍可运行）。
- 与 `hardware.auto_tune_plan(..., uma_resident=...)` 及 `MiniMaxH3Runner` 联动：在 DGX Spark GB10 上自动关闭 `pin_memory` 双份拷贝（冷加载 **`6.842 s → 1.197 s` / `5.716×`**，RSS 降低 **`12.407 GiB`**），并关闭块卸载、专家 swap、分段 MLP 与 VAE tiling。
- 随包提供 `uma_spark_h3_nvfp4_resident.json`、`uma_spark_moe_zero_swap_cache.json`、`uma_spark_disagg_hub.json`。

### 3. 并发、异构分离式 RPC 与后端抽象（`orbit_x2v/parallel/`、`orbit_x2v/backends/`）
- **`StageRPCServer` / `StageRPCClient`**：零临时文件的 HTTP + safetensors 二进制传输（已在 Spark 本机回环 `K=1/2/4` 并发下实测 `Qwen3-VL` + 多版本 VAE 驻留服务，回环开销仅 `1.29 ms`）。
- **`SharedWeightInferencePool`**：单卡多 CUDA Stream 共享只读模型并发推理池。
- **`UlyssesSP` 与 `orbit-x2v topology`**：提供任意序列长度 `All-to-All` SDPA 功能原语及多卡互连通信估算工具。
- **`ExecutionBackend`（`ComfyKitchenBackend`）**：7 阶段统一后端契约与资源自动回收。

### 4. 仓库与文档体系升级
- 移除主仓重复的历史 ComfyUI 目录（`comfyui_node/`、`comfyui_orbitx2v/`）与过时说明文件（`DENSE_AND_SPARSE_OVERVIEW.md`、`RELEASE_NOTES_v0.3.0.md`），ComfyUI 插件全面统一至 `OrientLuna/ComfyUI-OrbitX2V` (`v0.4.0`)。
- `orbit_x2v/__init__.py` 全面改为 PEP 562 延迟导出，中英文文档同步提供双语完整矩阵、架构指南与演示归档。

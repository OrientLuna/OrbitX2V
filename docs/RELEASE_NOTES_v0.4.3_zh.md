# OrbitX2V `v0.4.3` 版本发布说明

[English](RELEASE_NOTES_v0.4.3.md) | **简体中文**

**发布日期**：2026-12-09  
**版本主旨**：在保持 `MiniMini-H3`、`LingBot-30B` 与 `MAGI-2-114B` 高效推理的同时，重点补全 **社区 H3 衍生生态兼容性与图像模态**、**机械硬盘顺序加载保护**、**跨生态非 CUDA 标准后端抽象**，并全面加固低内存隔离、UMA 有效池判断及 ComfyUI 动态卸载与 LoRA 生命周期稳定性。

---

## 核心更新内容

### 1. 社区 MiniMax-H3 衍生生态与图像 / P-H3 支持
- **结构探测与加载守卫**（`orbit_x2v/plugins/model_registry.py`、`orbit_x2v/dense/loader.py`）：新增 **`MiniMax-H3-Image`**、**`P-H3`**、**`INT8 ConvRot`**、**`16G-HiFi`（`adaln_curve_grid` 混合精度）** 与 **`Sulphur` 非对称 W4A8** 的结构指纹识别与前置加载守卫（零文件名、零 SHA256 绑定）。
- **显式路径与规划扩展**（`orbit_x2v/cli.py`、`orbit_x2v/dense/runner.py`）：
  - 新增 `--task image`、`--is-ph3`、`--clip-path` / `--te-profile qwen35_9b_te_pk`（`Qwen3.5-9B TE-PK`）及 `--video-vae-path`（`H3-VAE-MT`）；
  - 为 `Regen2K` 补充 `--regen-profile {balanced,text_preserve,creative,none}`；
  - 将 `configs/uma_spark_*.json` 更名为 `configs/uma_128g_*.json` 并保留 CLI 兼容别名，拆清 `configs/minimini_h3_regen2k_svdq_16g.json` 中编码 VAE 与解码 Fast 24L VAE 字段。

### 2. 存储保护与跨生态非 CUDA 标准组件
- **机械硬盘（HDD）顺序加载保护**（`detect_storage_kind()`）：自动识别 Linux 旋转机械盘（rotational）或未知存储介质，强制降为 `parallel_workers=1` 顺序加载，避免并发 mmap 读取引发磁头抖动。
- **标准化跨生态后端契约**（`orbit_x2v/backends/runtime.py`、`orbit_x2v/_selftest.py`）：新增 `DeviceRuntime`（`cuda` / `rocm` / `mps` / `cpu`）、`HostMemoryManager`、`KernelDispatcher` 与 `CommBackend` 标准抽象，以及支持 `python -O` 的内置自检模块 `_selftest.py`（注：`v0.4.3` 已完成 ROCm/MPS/CPU 探测与规划闭环，全量非 CUDA 生成内核计划于 `v0.5.0` 完成）。

### 3. 紧内存隔离、UMA 策略与稳定性加固
- **LingBot CLI 三阶段严格隔离**（`cli.py`、`scheduler.py`、`adapters/lingbot.py`）：Stage-1 编码完成后立即释放 `text_encoder` 与页缓存，Stage-2 直接落显存 Tier-1 热专家并关闭 `defer_gpu_alloc`，Stage-3 按需加载 VAE，将 128G UMA 上 LingBot 峰值 RSS 从 `21.04 GiB` 压降至 `6.42 GiB`，并在 `20 GiB` cgroup 硬限下消除 OOM Kill。
- **UMA 有效内存池与零回拷退出**（`uma.py`、`recommender.py`、`dense/runner.py`）：统一按宿主机真实可用内存（含外部常驻进程占用）与 `cgroup v2` 上限共同判定可行性与常驻策略；`MiniMaxH3Runner.close()` 安全丢弃自持模型，消除 UMA 卸载阶段约 `60 s` 的 CPU 回拷停顿并阻断重复关闭误驱逐第三方模型。
- **ComfyUI 动态补丁、LoRA 与安全加固**（`ComfyUI-OrbitX2V/nodes.py`、`parallel/disaggregated_rpc.py`、`dense/step_cache.py`）：
  - 流式 `OrbitX2VLoadH3UNET` 在 CUDA 可用时优先走 GPU 单键打 LoRA（OOM 自动回退 CPU），隔离 `ModelPatcherDynamic` 跨克隆 `hook_backup` / `cached_hook_patches` 并完善 `detach()` / `partially_load()` 生命周期，释放前严格清理 `DenseStepCache` 状态；
  - `OrbitX2VLingBotLoader` / `Sampler` 增加受信任模型路径白名单、多根目录切换模块驱逐与异常路径资源回收；
  - 加固 `StageRPCServer` 慢速上传总截止时间与多并发缓冲内存上限。

# OrbitX2V v0.5.7

[English](RELEASE_NOTES_v0.5.7.md)

`0.5.7` 版本全面强化了模型加载严格审计、紧宿主内存卸载生命周期、Wan2.2 VACE 缓存加速与多 LoRA 运行时兼容，并完成 Linux、Windows 及 ComfyUI `v0.47.0` / `v0.49.0` / `master`（`d01a947`）跨平台验证。

### 核心更新
- **统一规范键名与两阶段严格加载审计（`dense/canonical_keys.py`、`checkpoint_inspection.py`、`checkpoint_audit.py`、`dense/loader.py`、`plugins/model_registry.py`）**：
  - 统一权重文件头探测、家族识别与规范键名重映射。
  - 增加头检查与消费阶段双重审计（`audit_status`、`strict_ok`、`missing_keys`、`unexpected_keys`），并将审计状态同时挂载到 `diffusion_model` 与 `ModelPatcher`。
- **紧宿主内存驱逐与生命周期清理（`dense/streaming.py`、`adapters/wan22.py`）**：
  - 新增 `should_evict_weights_on_unload` 与 `evict_module_weights_to_meta`，在宿主可用内存受限时安全释放卸载权重并支持按需无感重建。
  - 修复并强化 `FixedSlotBlockStreamer.close()` 幂等清理与强引用释放，并对持久张量/存储去重。
  - 在 `Wan22DualExpertAdapter` 中支持双专家切换时的宿主 RAM 驱逐保护（配合 `host_ram_budget_gb` 与 `high_noise_loader` / `low_noise_loader`）。
- **Wan2.2 VACE 三档自适应 `VaceHintStepCache`（`adapters/wan22.py`）**：
  - 改为仅缓存 `c_skip` 提示并支持三档预分配存储自动选择（`gpu` / `cpu_pinned` / `bypass`）、异步 CUDA Event 同步，以及跳过预热/冷却期无效写入（RTX 4090 `48 GB` `21f` SVDQ 实测提速 `2.27×`，`PSNR 36.79 dB` / `SSIM 0.9987`）。
- **多 LoRA 合并编译、Token 分块与 QR-SVD 压缩（`dense/loader.py`、`dense/streaming.py`）**：
  - 为 `SVDQuantBypassLinear` 多分支叠加增加 `exact_concat` 自动合并编译、Token 分块前向、QR-SVD 秩压缩（实测 40 层总秩 `6400 -> 640`，相对误差 `0.000506`）及适配器额外显存核算（`measure_multilora_overhead_bytes`）。
- **跨平台与版本兼容验证**：
  - 已通过 Ubuntu 24.04（Python 3.12）、Windows 2025（Python 3.13）云端双仓联测，RTX 5060 Ti `16 GB`（原生 `16G` 与模拟 `~12/10 GiB` 显存压测）上的 ComfyUI `v0.47.0` / `v0.49.0` / `master`（`d01a947`）生命周期实测，以及 Dual RTX 4090（`2×48 GB`）验证。

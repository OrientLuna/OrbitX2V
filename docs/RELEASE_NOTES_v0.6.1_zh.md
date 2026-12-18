# OrbitX2V v0.6.1 更新说明

[English](RELEASE_NOTES_v0.6.1.md)

`0.6.1` 版本重点交付 **`OrbitX2VFastVAEDecode`**（预算感知的自适应 VAE 解码调度器与边界 OOM 阶梯退避）、统一单行 **`[orbit:perf]` 零静默回退遥测**、RTX 5060 Ti 真机 **NVFP4 零重打包多 LoRA 叠加实测**，以及全新的 **瑞士工业镜头风（Swiss Aperture）** 品牌视觉与双语 README 展示体系。

### 核心更新
- **预算感知自适应 VAE 解码调度（`orbit_x2v/vae_scheduler.py`、`ComfyUI-OrbitX2V/OrbitX2VFastVAEDecode`）**：
  - 自动探测 VAE 家族能力（`LTX-2.5` vs `MiniMax-H3`）、实时可用显存与 `vram_reserve_gb`，在预算允许时优先使用整段无分块解码，否则自动切换为全空间 + 最大安全时间块，最后才退避至空间分块（支持 `auto` / `prefer_full_spatial` / `whole_clip` / `low_vram`）。
  - 在异常帧外安全清理引用与 CUDA 缓存后执行 `max_retries` 阶梯退避，并识别 `decode_tiled` 内部静默忽略分块的边界情况。
  - 配套在 `ComfyUI-OrbitX2V` 新增 `OrbitX2VFastVAEDecode` 节点与 `example_workflows/ui/orbitx2v_fast_vae_dual_preview.json` 双预览工作流。
- **统一 `[orbit:perf]` 单行遥测（`orbit_x2v/perf_telemetry.py`）**：
  - 以紧凑单行日志明确上报 `fast_path=ON/OFF`、`backend`、`fallback` 原因、`tile_px`、`temporal_frames`、`oom_retries`、`peak_vram_gib` 与 `elapsed_s`（可通过 `ORBIT_PERF_LOG=1` 控制标准输出）。
- **瑞士工业镜头风品牌套件与效果展示改版**：
  - 为 `orbit-x2v` 与 `ComfyUI-OrbitX2V` 的中英文 README 升级明暗自适应 SVG `<picture>` 主视觉、真实 `[orbit:perf]` 控制台日志、`v0.6.1` 对比长图（`assets/grids/v061_*.jpg`）与双栏多家族演示画廊。

### RTX 5060 Ti 16 GB 真机实测数据
- **`OrbitX2VFastVAEDecode` — `LTX-2.5 22B` VAE（`1536×896`, 97 帧）**：
  - `native_whole`：`39.93s` 热态均值（峰值分配 `14.77 GiB`）
  - `tiled_512_t64`：`35.27s` 热态均值（峰值分配 `4.32 GiB`）
  - `tiled_1536_t64`：OOM（触发边界：请求 `+2.34 GiB`，已被预算规划器自动规避）
  - **`tiled_1536_t32`（自适应全空间时间块）**：**`28.40s`** 热态均值（较全片快 **`-28.9%`**、较 `512×512` 常规分块快 **`-19.5%`**，峰值 **`8.63 GiB`**，相对 `tiled_512_t64` **`PSNR 35.03 dB`**、`MAE 0.0105`）
- **`OrbitX2VFastVAEDecode` — `MiniMax-H3` VAE（`832×480`, 90 帧）**：
  - `fp16` 原版参考：`13.85s` 热态均值（`5.40 GiB`）
  - **`fast24l_bf16`**：**`3.73s`** 热态均值（**`3.72×`**，`3.94 GiB`，相对 FP16 `PSNR 29.46 dB`）
  - **`int8_convrot`**：**`3.85s`** 热态均值（**`3.60×`**，**`2.47 GiB`**，相对 FP16 **`PSNR 34.11 dB`**、`MAE 0.0101`）
- **NVFP4 SVDQuant 零重打包多 LoRA 叠加（`MiniMini-H3-NVFP4`, `disable_dynamic=True`）**：
  - `Base (0 LoRA)`：`246.37s`，`12.11 GiB`
  - `+1 LoRA`：`255.05s`，`12.11 GiB`，`152` 处 SVDQuant 旁路直接命中，`0` 处回退
  - **`+2 Stacked LoRAs`**：**`255.46s`**（相对基线仅增 **`+3.7%`**），**`12.03 GiB`**，`152 + 92` 处旁路命中，全程 `6,000` 次 `scaled_mm_nvfp4`、`0` 次 `dequantize_nvfp4`、`0` 处回退

### 下一里程碑（`v0.7.0` 排队中，暂未纳入本版）
- 跨家族 SM120 `SageFP8` 注意力路由与预取耦合 + AV 双流保护 `StepCache` 仍保留在开发分支，待下一里程碑 `v0.7.0` 统一合入。

# OrbitX2V v0.7.0 更新说明

[English](RELEASE_NOTES_v0.7.0.md)

`0.7.0` 版本正式将**跨家族 Blackwell（SM120）`SageFP8` 注意力加速**与**预取耦合 / 音画双流保护 `StepCache`** 纳入默认 `v0.7.x` 推理栈，并与 `OrbitX2VFastVAEDecode` 协同发力——在 RTX 5060 Ti 16 GB 上将端到端生成耗时缩短 **41.8%**（**`1.72×`**），同时严格拦截蒸馏模型的误加速与人声/动态画面的音画漂移。

### 核心更新
- **跨家族 SM120 `SageFP8` 与可选块稀疏注意力（`orbit_x2v/dense/fast_attention.py`）**：
  - 同时兼容 ComfyUI 原生 `ModelPatcher`（`optimized_attention_override`）与直连 `dm.blocks[i].attn` 模块，在 Blackwell（`sm_120`）硬件启用 FP8 量化注意力并精确统计 `fast_calls` / `fallback_calls` / `fallback_reasons`。
  - 遇到携带 VSA 门控（`vsa_gate_active`）、短序列（`< min_seq_len`）、交叉注意力（`cross_attn`）或非支持精度时自动安全回退，避免如 `FastH3-Omni` 强开导致的画质坍塌（已拦截 `11.80 dB` 退化）。
  - **`block_sparse` 坚持严格手动开启（默认关闭）**：50% 稀疏度虽在 20 步 H3 上测得 `1.30×`（`188.19 s`），但 PSNR 降至 `19.73 dB` 且边缘细节偏软，因此默认保持精确注意力或 `SageFP8`。
  - 已接入 `ComfyUI-OrbitX2V`（`OrbitX2VLoadDiT` / `OrbitX2VLoadH3UNET` 的 `sage_fp8_attention` 开关）。
- **预取耦合、音画双流保护 `StepCache`（`orbit_x2v/dense/step_cache.py`、`dense/streaming.py`）**：
  - 在 `BlockStreamer._run_block()` 内以统一跳步探测接口（`begin_step_blocks()`）触发缓存命中，直接在宿主传输侧抑制整块 H2D 权重搬运，消除过期预取与并发竞争。
  - 独立监测音频残差变化（`audio_thresh`、`audio_denom_floor`），在人声/动态声音变化显著时自动触发 `audio_drift_guard` 否决跳过。
  - 在 ComfyUI 加载器开启 `auto_distilled_guard`（`distilled_short_step_guard`），确保 `FastH3-Omni` 等 4–8 步蒸馏权重全步完整执行（`steps_cached == 0`）。
- **全链路单行 `[orbit:perf]` 零静默回退遥测（`orbit_x2v/perf_telemetry.py`）**：
  - 全面覆盖 `attention`、`step_cache` 与 `vae_decode` 三大优化阶段，明确上报 `fast_path=ON/OFF`、`backend`、`fallback` 原因、`streamed_blocks`、`h2d_saved_mib`、`peak_vram_gib` 与阶段耗时。

### RTX 5060 Ti 16 GB 端到端实测对照（`v0.7.0`）
| 测试项目与场景 | 基线 | `v0.7.0` 组合栈 | 实测提速与遥测 |
| :--- | :---: | :---: | :--- |
| **末班车 Scene D** · `MiniMini-H3-FL2VA NVFP4`（`832×480`, 124 帧, 20 步） | DiT `248.30 s`（`12.12 GiB`）· VAE `21.74 s`（`5.40 GiB`）· **端到端 `276.89 s`** | DiT **`149.17 s`**（`12.67 GiB`）· VAE **`6.25 s`**（`2.47 GiB`）· **端到端 `161.28 s`** | DiT **`1.67×`** · VAE **`3.48×`** · 端到端 **`1.72×`**（**耗时减少 41.8%**）；`755` 次 `SageFP8` 命中（`0` 次回退）、缓存 `5` 步、音频保护否决 `5` 次、节省 `7,493 MiB` H2D，**`PSNR 28.42 dB`**（`MAE 0.0217`） |
| **末班车 Scene E** · `MiniMini-H3-Ref2VA NVFP4`（`832×480`, 124 帧, 20 步, 英文音画对话） | DiT `248.78 s` · VAE `21.36 s` · **端到端 `276.93 s`** | DiT **`153.92 s`**（`12.60 GiB`）· VAE **`6.21 s`**（`2.47 GiB`）· **端到端 `166.07 s`** | DiT **`1.62×`** · VAE **`3.44×`** · 端到端 **`1.67×`**；`804` 次 `SageFP8` 命中、缓存 `4` 步、触发 `6` 次 `audio_drift_guard` 否决、节省 `5,995 MiB` H2D，英文语音饱满自然（`RMS 0.1457 → 0.1442`）* |
| **流式预取耦合专项测试**（`keep=16/50`, 10 步） | 未耦合 `121.47 s` | 预取耦合 **`50.61 s`** | **`2.40×` 提速**，抑制 **`42.65 GiB`** H2D 传输（未命中开销仅 `+0.98%`） |
| **蒸馏模型防误触发校验**（`FastH3-Omni` 8 步 via `OrbitX2VLoadDiT`） | 历史强开 `SageFP8`（关闭防护）：`11.80 dB` 崩溃 | 默认防护（`sage_fp8_attention=True`, `step_cache_thresh=0.10`） | 同时触发 `vsa_gate_active` 与 `distilled_short_step_guard`（`fast_path=OFF`、`fast_calls=0`、`steps_cached=0`），124 帧正常成片 |
| **跨家族实测** · `LTX-2.5 22B Mixed-W6W4`（`1536×896`, 97 帧两阶段） | 精确 SDPA + FastVAE：DiT `68.09 s`（`s2a 23.06s`, `s2b 45.03s`）· **端到端 `119.34 s`** | `SageFP8` + FastVAE：DiT `60.45 s`（`s2a 24.24s`, `s2b 36.22s`）· **端到端 `111.42 s`** | DiT `1.13×`（Stage 2b 高清阶段 **`-19.6%`**，`28.36 dB` PSNR；Stage 2a `768×448` 慢 `-5.1%`，`fallback=partial:cross_attn`）· 端到端 `1.07×`（`ComfyUI` 默认保持保守关闭，按需开启） |

\* *Scene E（`Ref2VA`）说明：`Ref2VA` 仅约束人物参考而不锁定首帧背景坐标，浮点轨迹微差使背景站台镜位小幅拉远（整帧对基线 `PSNR` 为 `16.55 dB`），经全 124 帧视觉检查，角色敬礼动作、口型及站台背景均清晰自然、无撕裂或伪影。*

### 封装与兼容性说明
- **`OrbitX2VLoadDiT` 卸载残余**：H3 与 LTX-2.5 连续加载卸载实测显存增量 **`+0.000 MiB`**。
- **统一引擎依赖下限**：`ComfyUI-OrbitX2V` 同步将最低依赖下限提升并统一至 **`orbit-x2v >= 0.6.1`**（确保 `OrbitX2VFastVAEDecode` 与 `[orbit:perf]` 遥测开箱可用），建议搭配 **`orbit-x2v >= 0.7.0`** 获取完整 SM120 `SageFP8`、`audio_drift_guard` 与蒸馏模型自动保护特性。

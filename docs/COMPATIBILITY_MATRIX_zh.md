# OrbitX2V 引擎与模型兼容性矩阵（`v0.7.0`）

[English](COMPATIBILITY_MATRIX.md) | **简体中文**

本矩阵**仅收录已在真实权重 + 真实显卡端到端闭环（Stage-1 编码 -> Stage-2 去噪 -> Stage-3 视频/音频解码）验收通过的模型、适配器与硬件组合**；未完成完整 E2E 实测的模型或仅头文件探测项一律不列入对外宣称。

> **显存口径说明（分阶段隔离与动态准入）**：单机整条工作流的显存峰值取决于 `max(Stage-1 编码, Stage-2 DiT 去噪, Stage-3 VAE 解码)`。**`ComfyUI-OrbitX2V`（`v0.5.4+`）已在 Stage-2 入口落地动态显存准入（`_admit_stage2_vram` / `plan_stage2_admission`）与 `FixedSlotBlockStreamer(auto_rebind=True)` 驻留恢复**：无论是流式还是非流式常驻 DiT（如 `9.29 GiB` MiniMini-H3），加载前均动态计算 `loaded_other + dit_resident + activation_reserve` 与可用显存差值，仅当预算不足时按缺口精准驱逐旧 Stage-1 CLIP（包括原生 `CLIPLoader` 缓存），从而避免 `24 GB` 显卡上 32B 编码器与 UNet 重叠顶到 `23.3–23.9 GiB`，同时对 `<=4 GiB` 轻量编码器免驱逐共存并避免 CFG 正/负提示词二次重载。`OrbitX2VLoadTextEncoder` 的 `unload_after_encode` 提供 `auto` / `stage_end` / `always` / `never` 四档策略。

---

## 1. 已闭环模型与衍生版本兼容列表（真机 E2E 实测）

| 模型 / 衍生版本 | 量化 / 精度格式 | 最低运行时依赖 | 最低已验显卡档位 | 实测 Stage-2 峰值显存 | 已验工作流与实测备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`MiniMini-H3-FL2VA v1.1`**（剪枝版 `9.29 GiB`） | `w3a8_int8` / `asym_w4a8_int8` + `SVDQuant r=32` | `orbit-x2v >= 0.5.1` + `comfy-kitchen >= 0.2.42` + `ComfyUI >= 0.47.0` | `10 GB`（`pi-H3`）/ `16 GB`（`124f`） | **`7.46 GiB`**（`10G`）/ **`13.11–13.29 GiB`**（`20–24G`） | 完整 5 秒音画；**`v0.7.0`** 已在 `10G`（`CMP 90HX`，省 `33.41 GiB` H2D）、`20G`（`RTX 3080`，`1.462×` E2E、`41.59 dB`）、`24G`（`RTX 4090 D sm_89`，首次 `SageFP8 755/755` 零回退、`1.629×` E2E、`28.15 dB`、`aud_corr=0.979`）与 `48G` 验通 |
| **`MiniMini-H3-Regen2K v1.1`**（剪枝 `8.75 GiB` / 全宽 `10.32 GiB`） | `w3a8_int8` / `w4a8` + `SVDQuant r=32` | `orbit-x2v >= 0.5.1` + `comfy-kitchen >= 0.2.42` | `16 GB`（剪枝版）/ `20 GB`（两阶段 `1080p`） | **`12.68 GiB`**（`16G`）/ **`15.77 GiB`**（`24G` `4090 D`）/ **`19.355 GiB`**（`20G`） | `1920×1080×124f`（3 步精修）；**`v0.7.0`** 在物理 `24 GB RTX 4090 D (sm_89)` 完成 `TriPrism → Regen2K 1080p`（`SageFP8 150/150` 零回退，Fast24L VAE `6.53s @ 10.06 GiB`） |
| **`MiniMini-H3-Ref2VA v1.1`**（全宽 `50B` `14336` + 剪枝版） | 混合 `W4A8` + `SVDQuant r=32`（`pi-H3`/LoRA 零丢键） | `orbit-x2v >= 0.5.2` + `comfy-kitchen >= 0.2.42` | `16 GB` | **`15.19 GiB`**（`16G`）/ **`16.71 GiB`**（`48G` 全宽 `pi-H3`） | 多图 / 音频 / `--ref-video`（1–3 段参考视频，`17k+5` 帧格声画严格对齐）；`Turbo-Fusion`（`259/259`）与全宽 `pi-H3 4 步 DWD` 全量通过 |
| **`MiniMax-H3` 官方 INT8 / ConvRot**（`19.5 GiB`） | ComfyUI `int8_tensorwise`（`ConvRot`） | ComfyUI `>= 0.27.0` + `orbit-x2v`（加速可选） | `24 GB*` | **`23.77 GiB`** | `24 GB+` 卡全常驻 20 步原生 INT8 TensorCore，配合 `DenseStepCache` 可免换页提速 |
| **`SulphurAI/Sulphur-3`**（`10.65 GiB` + `4.44 GiB` `s3_raw_lora`） | `asym_w4a8_int8`（50 层 `adaln_t_table`） | `orbit-x2v >= 0.5.2` + `comfy-kitchen` | `16–24 GB`（20 步 `CFG=4.5`） | **`16.586 GiB`**（`48G` 实测 `832×480×64`） | `StrictLoadAudit` 零丢层；`s3_raw_lora` 动态挂载 **`200/200`** 键完整命中（`unmatched=0`），音画正常（`wav_rms=0.16909`） |
| **`FastH3-Omni`（`MiniMini-H3-FastOmni` + 原版）** | **`W4A8+SVDQ32 蒸馏版`**（`12.09 GiB`，`OrientLuna/MiniMini-H3-FastOmni`）、`QAD-NVFP4`（`12.83 GiB`）、`BF16`（`41.20 GiB`） | `orbit-x2v >= 0.5.4`（含 `fasth3.py` + `QuantizedTensor` 旁路修复） | `12 GB*`（需 `Plato's Key`）/ **`16 GB`**（真机）/ `48 GB` | **`13.19–14.16 GiB`**（`MiniMini` `16G`）、**`13.923 GiB`**（`QAD-NVFP4`）、**`42.346 GiB`**（`BF16`） | 真机验证通过（FL2VA `22.31/20.55 dB` vs 42G BF16、Ref2VA 无多余路人、高动态优于 QAD NVFP4）；**`12 GB`** 显存可按 `keep=23–24/50` 流式运行，前提 Stage-1 改用 `Plato's Key`（`Qwen3.5-9B INT8` `8.55–8.90 GiB`）且内存 `≥24–32 GB` |
| **`TriPrism`（`MiniMini-H3-TriPrism` + 原版）** | **`Mixed-W6W4+SVDQ32 蒸馏版`**（`13.05 GiB`，`OrientLuna/MiniMini-H3-TriPrism`）、`int8_convrot`（`19.61 GiB`） | `orbit-x2v >= 0.5.4` + `comfy-kitchen >= 0.2.42` | `12 GB*`（需 `Plato's Key`）/ **`16 GB`**（真机）/ **`24 GB`**（`4090 D`） | **`14.03–14.32 GiB`**（`16G`）/ **`16.85 GiB`**（`24G` `4090 D`） | `StrictLoadAudit` 零丢层；**`v0.7.0`** 物理 `24G RTX 4090 D (sm_89)` 实测 `distilled_short_step_guard`（`0/8` 跳步）与 `SageFP8 400/400` 零回退（`38.96s`） |
| **`MiniMini-H3-NVFP4`（`FL2VA` + `Ref2VA`）** | Blackwell 原生 `NVFP4+SVDQ32`（各 `11.95 GiB`，`OrientLuna/MiniMini-H3-NVFP4`） | `orbit-x2v >= 0.5.4` + `Blackwell`（`sm_120/121`）+ `comfy-kitchen >= 0.2.42` | **`16 GB`**（`sm_120`）/ **`121 GiB UMA`**（`sm_121`） | **`12.60–12.67 GiB`**（`5060 Ti`）/ **`14.56 GiB`**（`Spark`） | **`v0.7.0`** 物理 `RTX 5060 Ti 16G`（`1.72×` E2E，`28.42 dB`）与 `DGX Spark sm_121`（`SageFP8 706/706` 零回退、`1.425×` DiT / `1.165×` E2E、`26.76 dB`；`Ref2VA` 英文对白 `RMS 0.1799`）双验通 |
| **`MiniMini-LTX2.5-22B`（`mixed_w6_w4_svdq32`）** | `w6a8_int8`（684）+ `asym_w4a8_int8 + SVDQ r=32`（336）+ `w4` 音频（420），`13.71 GiB` | `orbit-x2v >= 0.5.4` + `OrientLuna/MiniMini-LTX2.5-22B`（含官方 `Gemma-4-12B INT8-ConvRot`，`14.32 GiB`） | **`16 GB`**（分阶段）/ `48 GB` / `121 GiB UMA` | **`14.506 GiB`**（Base）/ **`8.63 GiB`**（VAE） | 物理 `RTX 5060 Ti 16G` 完整闭环（`111.42s`）；`DGX Spark sm_121` 严格审计 `48` 块 `strict_ok=True` + FastVAE `3.96s @ 4.17 GiB` |
| **`LTX-2.5 22B` 官方 `INT8-ConvRot`**（`20.03 GiB`） | `int8_tensorwise`（`ConvRot`） | ComfyUI + `orbit-x2v >= 0.5.0` | **`24 GB`**（`4090 D` 流式）/ `48 GB`（常驻） | **`17.65 GiB`**（`24G`）/ **`20.29 GiB`**（`48G`） | **`v0.7.0`** 在物理 `24 GB RTX 4090 D (0 Swap)` 流式 `keep=35/48` 跑通（DiT `35.52s` + FastVAE `1.72s`，`0` OOM）；`48 GB` 全常驻 `2.30s` |
| **`Wan2.2 A14B` 双专家 & `Wan2.2-VACE-Fun-A14B`** | `FP8` / `W4A8`（`SVDQuant`） | `orbit-x2v >= 0.5.2` + 16 通道 `wan_2.1_vae` | `10 GB`（`FP8`）/ `16 GB` / `48 GB` / `121 GiB UMA` | **`7.02 GiB`**（`10G`）/ **`13.40 GiB`**（`Spark`）/ **`25.17 GiB`**（`48G`） | **`v0.7.0`** 补验 `DGX Spark sm_121` `Wan2.2-Fun-VACE-A14B W4A8`（`hi 63.0s` / `lo 126.8s` / FastVAE `5.40s`） |
| **`HunyuanVideo 1.5 480p T2V`**（`7.8 GiB`, 54 层） | `FP8`（`qwen_2.5_vl_7b_fp8` + `byt5`） | `orbit-x2v >= 0.5.0` | `10 GB`（`keep=32/54`） | **`6.33 GiB`**（S1 `9.32` / S3 `9.44 GiB`） | `832×480×33f`，30 步完整闭环（总 `159.8s`，`VmHWM 16.50 GiB`） |
| **`LingBot-Video 30B-A3B MoE`** | `Q4` / 稀疏 MoE | `orbit-x2v >= 0.4.3` | `12 GB*` / `16 GB` / `128 GB+ UMA` | **`10.0 GiB*`** / **`12.5–14.6 GiB`**（`16G`） | 分层异步 DMA 无损（`SSIM 0.968`）、`FastCache 1.62×`、3 镜头 `219f`、`128G+ UMA` `6,144/6,144` 全专家零 Swap（`6.42 GiB` RSS） |
| **`MAGI-2 114B MoE`** | `NVFP4` | `orbit-x2v >= 0.4.3` | `48 GB` / 双卡 `48 GB (PP=2)` | **`43.3–46.5 GiB`**（`48G`）/ **`43.2+33.9 GiB`**（`PP=2`） | `896×512×125f` 音画（`StepCache 1.86×` `24.84 dB`；60% 裁剪后宿主内存降至 `13.0 GiB`；`PP=2` `2.41×`） |

---

## 2. Stage-1 文本 / 视觉编码器兼容与精度实测（H3 & LTX-2.5）

| 编码器路线 | 权重体积 | Stage-1 峰值 VRAM | 宿主 RSS | 与 32B 教师余弦对齐度 | 适用建议 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`Qwen3-VL-32B NVFP4-AWQ`**（`fidelity_32b`） | `14.61 GiB` | **`15.19–22.44 GiB`** | `~17–22 GiB` | `1.000`（全保真基准） | `16 GB+`（重点对白 `<d>…</d>`、多图 `Ref2VA`、中日繁杂文字）；`unload_after_encode="auto"` 在 `clip+VAE > VRAM`（如 `16 GB`）时立即释放，在 `24 GB+` 时延迟至 Stage-2 动态准入卸载，兼顾单次加载防 CFG 重载与防重叠 |
| **`Plato's Key`：`Qwen3.5-9B + pk_lora_vision`（`int8` 流式）** | `~18 GB` + `0.59 GiB` | **`8.55 GiB`**（纯文本）<br>**`8.90 GiB`**（图+文多模态） | **`5.84 GiB`** | **`median_cos=0.953`**（`mean=0.932`） | **`12–16 GB` 最强替代方案**：先 CPU 合并 `128` 文本 + `110` 视觉 LoRA 再 INT8 流式，对齐度不掉点且适配消费卡 |
| **`Plato's Key`：`Qwen3.5-9B + pk_lora_vision`（`bf16`）** | `~18 GB` + `0.59 GiB` | `14.82 GiB`（文）/ `15.71 GiB`（图+文） | `5.42 GiB` | `median_cos=0.953`（`mean=0.9319`） | `16–24 GB+` 追求更低 Stage-1 耗时（`9.78s` vs INT8 `23.45s`） |
| **`Plato's Key`：`Qwen3.5-2B + pk_lora_vision`（`bf16`）** | `4.3 GiB` + `0.29 GiB` | **`3.53–4.18 GiB`** | `3.16–6.18 GiB` | `median_cos=0.9397`（`mean=0.9174`） | 极速紧内存/显存路线（`0.79–2.62s`，`96`+`98` LoRA 全命中）；在 24G 卡上可与 DiT 长期共存免重载 |
| **`Plato's Key`：`Qwen3-VL-2B`（`kamahara`）** | `4.2 GiB` + `42 MB` | **`2.47 GiB`** | `4.03 GiB` | `median_cos=0.8866`（`mean=0.8632`） | `8–12 GB` 零训练线性投影轻量入口 |
| **`LTX-2.5 Gemma-4-12B INT8-ConvRot`**（官方原仓） | `14.32 GiB` | **`14.48 GiB`**（`5060`）/ `15.88 GiB`（`4090`） | **`13.66 GiB`**（`5060`） | 官方基准 | 无需自建镜像，直接指引下载官方 `Lightricks/LTX-2.5` 文件，16G 卡实测 `9.31s` 完成编码 |

---

## 3. 硬件架构与算子 / 加速特性兼容表

| 特性 / 量化格式 | `sm_86`（Ampere 30xx） | `sm_89`（Ada 4090） | `sm_120/121`（Blackwell 50xx / Spark UMA） | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| **`w3a8_int8` / `asym_w4a8_int8` / `w6a8_int8` + `SVDQuantBypassLinear`** | 支持（`kitchen >= 0.2.42`） | 支持 | 支持（`cu130`） | 零重打包 `LoRA / LoCon / LoHa / LoKr / DoRA` 动态旁路 + `fuse_svdquant_bypass_lora`；已合入同设备/同精度零拷贝 `.t()` + 融合 `addmm_` 与 `<=16 MiB` 按流复用 workspace（24G 卡不缺显存时裸跑 20 步优先原生 `int8_convrot`） |
| **`int8_tensorwise`（`ConvRot`）** | 原生 INT8 TensorCore | 原生 INT8 TensorCore | 支持 | 适用官方 INT8 H3、`TriPrism`、`Gemma-4-12B` |
| **`NVFP4` / `QAD-NVFP4` / `NVFP4A8`** | 回退 / 模拟 | 模拟 | **Blackwell 原生 FP4** | 已在 `5060 Ti 16G`（`FastH3-Omni QAD-NVFP4` `13.92 GiB`）与 `Spark UMA` 验通 |
| **`DenseStepCache` & `VaceHintStepCache`** | 支持（`cpu_offload=True`） | 支持 | 支持 | H3 提速 `1.37–1.42×`，`Wan2.2 VACE` 提速 `1.192×` |
| **`Dense SageFP8 Attention`** | 安全回退 `exact_sdpa`（`unsupported_device_or_dtype`） | **已验零回退（`755/755`，`1.629×` E2E）** | **已验零回退（`5060 Ti 1.72×` / `Spark 1.425×` DiT）** | `cc >= (8, 9)` 启用 `triton_sage_fp8_attn`，`sm_86` 自动无损回退；叠加 `StepCache` 与 `FastVAEDecode` 实测显著提速 |
| **`linear_2slot` 细粒度流式（`SUBBLOCK` / `LINEAR_GROUP`）** | 支持（Arena 降 `22–48%`） | 支持 | `uma_resident` 自动直通 | 保证紧显存离散卡稳定驻留不 OOM |
| **`UlyssesSP`（`SP=2` / 多卡 `DP=2` / `PP=2`）** | 支持 | **实测（`4.36×` DP / `1.671×` SP）** | 支持 | 物理双卡 NCCL 误差 `0.0` |
| **`Sol-Attn` / `SLA` / `VSA2`（`v0.9.0`）** | `Sol-Attn` 已验（`3080 20G` Harness） | `Sol-Attn` / `SLA` 已验（`4090 D`） | `Sol-Attn` / `SLA` / `VSA2` 已验（`5060 Ti cu130`） | 内置 `dense_blocks=(0,1)` 与 `cu128`/CPU 回退守卫；稀疏注意力可能改变构图与运动轨迹 |
| **社区适配器挂接（`v0.9.0`）** | — | `CodecOPSD` (`296/296`)、`Turbo` (`208/208`)、`DWD`、`CharSwap` (`208/208`) | `CodecOPSD`、`DWD` 已验 | 剪枝底座挂接 `fl2v_turbo_8step_v1.2` / `DWD_Ultraframe` 时需跳过未剪枝 `.adaln_proj.` |

> 各档位显卡详细硬件指标见 [HARDWARE_MATRIX_zh.md](HARDWARE_MATRIX_zh.md)。

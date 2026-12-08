# OrbitX2V 仓库架构与代码布局指南（`v0.4.3`）

[English](ARCHITECTURE.md) | **简体中文**

`OrbitX2V` 将 **稠密剪枝模型（`MiniMini-H3`）**、**稀疏 MoE（`LingBot-30B`、`MAGI-2-114B`）**、**统一内存常驻模式（`uma_resident`）** 与 **插件化硬件探测/模型发现体系** 整合进统一的引擎包（`orbit-x2v` / `orbit_x2v`）及独立的 ComfyUI 节点仓库（[`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)）。

---

## 1. 多仓库发布架构

| 仓库 / 发布单元 | 职责 | 版本 |
| :--- | :--- | :---: |
| **`OrientLuna/OrbitX2V`**（PyPI 包名 `orbit-x2v`） | 核心推理引擎、插件体系（`orbit_x2v/plugins/`）、硬件/UMA 策略、`orbit-x2v` CLI、内置预设（`configs/`）与全套单测 | `v0.4.3` |
| **`OrientLuna/ComfyUI-OrbitX2V`** | 官方独立 ComfyUI 插件仓库，提供 `OrbitX2VLoadH3UNET`、`OrbitX2VLingBotLoader`、`OrbitX2VLingBotSampler`、`OrbitX2VMagi2Planner`、`OrbitX2VHardwareProbe` 与 `example_workflows/` | `v0.4.3` |
| **`MiniMini-H3-FL2VA`**、**`MiniMini-H3-Ref2VA`**、**`MiniMini-H3-Regen2K`** | 与引擎联合定制的 `8.8–9.29 GiB` 混合精度 + SVDQuant 稠密权重仓，**HuggingFace 与 魔搭 ModelScope 双平台托管**（`OrientLuna/MiniMini-H3-*`） | `v1.0` |

> `OrbitX2V` 主仓已清除早期并存的重复插件目录（`comfyui_node/`、`comfyui_orbitx2v/`）及硬编码脚本 `scripts/verify_16g.py`；ComfyUI 节点统一维护在 `OrientLuna/ComfyUI-OrbitX2V`，通用硬件与资产校验统一收口至 `orbit-x2v probe`。

---

## 2. 源码目录职责（`orbit_x2v/`）

```text
orbit-x2v/
├── orbit_x2v/
│   ├── __init__.py               # PEP 562 延迟导出（__version__ = "0.4.3"），未安装 torch 时仍可导入
│   ├── _selftest.py              # 包内嵌入式 5 项 CPU 自检（python -O 安全）
│   ├── uma.py                    # 统一内存（UMA）探测与有效主存池/cgroup 钳制策略
│   ├── hardware.py               # GPU / cgroup / Attention / DMA 探测与 UMA 感知 auto_tune_plan()
│   ├── cli.py                    # `orbit-x2v` 命令行入口：info, probe, dense, run, magi2-plan, topology
│   ├── fusion_kernels.py         # Triton 融合算子：RMSNorm+AdaLN, RMSNorm+RoPE, SageFP8 (S_bucket)
│   ├── kernels.py                # Tiered W4A16 Triton 分组矩阵乘
│   ├── kernels_nvfp4.py          # 零解包 NVFP4 Triton 分组矩阵乘（MAGI-2）
│   ├── pinned_memory.py          # 精确 4 KiB cudaHostRegister 内存池、fadvise_dontneed、malloc_trim
│   ├── scheduler.py              # 阶段隔离管线、MoE 去噪调度器与 DraftGuidedRouterHint
│   ├── step_cache.py             # 历史状态可卸载至 CPU 的自适应 StepCache
│   ├── streamer.py               # 异步双缓冲专家流式调度引擎
│   ├── tiers.py                  # 三级存储（GPU Tier-1 / Pinned RAM Tier-2 / Disk Tier-3）
│   ├── plugins/
│   │   ├── hardware_probe.py     # 跨生态 AcceleratorProbePlugin（cuda/rocm/mps/cpu）与同构/异构拓扑分类
│   │   ├── model_registry.py     # O(Header) CheckpointSignature、ModelFamilyPlugin 与 LoRAMapperPlugin 注册表
│   │   └── recommender.py        # 解析公式显存与 StepCache 余量推荐引擎及 PolicyStrategyPlugin
│   ├── adapters/
│   │   ├── lingbot.py            # LingBot-Video-MoE-30B-A3B 适配器
│   │   ├── magi2.py              # MAGI-2-preview-114B NVFP4 单卡与双卡 PP=2 适配器
│   │   └── wan22.py              # Wan2.2-A14B 高/低噪声双专家边界切换适配器（实验性）
│   ├── dense/
│   │   ├── loader.py             # ModelFamilyPlugin 驱动加载器、机械硬盘顺序加载保护、LoRA/w3a8/ConvRot 校验与 aimdo 保护
│   │   ├── parallel_loader.py    # 多线程只读 mmap safetensors 加载器（~9.0 GiB/s）与 Header 读取器
│   │   ├── fast_attention.py     # 零拷贝 Dense SageFP8 hook（含非零号 GPU 设备上下文隔离）
│   │   ├── step_cache.py         # DenseStepCache hook（防 `_mod_gate` 别名覆盖，支持与 BlockStreamer 叠加）
│   │   ├── streaming.py          # SequenceChunkedMLP、MmapHostPinnedRegion、2-slot FixedSlotBlockStreamer
│   │   └── runner.py             # 无头三阶段隔离推理器 MiniMaxH3Runner（含 Image/P-H3 与自持模型安全释放）
│   ├── parallel/
│   │   ├── shared_weight_pool.py # 单卡只读权重多 CUDA Stream 并发推理池（跨卡设备上下文安全）
│   │   ├── multi_gpu_pool.py     # 多卡数据并行常驻 Worker 池与 CPU 亲和绑核
│   │   ├── disaggregated_rpc.py  # 基于 HTTP + safetensors 的 StageRPCServer / 绕代理 StageRPCClient
│   │   └── ulysses.py            # Ulysses 序列并行 All-to-All 原语与通信开销估算
│   └── backends/
│       ├── __init__.py           # PEP 562 延迟导出后端寄存器与运行时抽象
│       ├── base.py               # 7 阶段 ExecutionBackend 生命周期接口与快照拓扑推荐
│       ├── comfy_kitchen_backend.py # PyTorch / Comfy-Kitchen 后端实现
│       └── runtime.py            # DeviceRuntime (CUDA/ROCm/MPS/CPU)、HostMemoryManager、KernelDispatcher、CommBackend
├── configs/                      # 内置配置预设（随包安装至 share/orbit-x2v/configs）
├── docs/                         # 中英文文档、硬件矩阵、框架对标报告与演示归档
└── tests/                        # 纯 CPU、插件体系、UMA、流式调度、加载器、核心原语及融合算子测试集
```

---

## 3. 执行范式与插件体系设计

### 三大核心执行范式
1. **`discrete_offload`** *（8–16 GB 消费级独显 & 24–48 GB PCIe 工作站）*：
   - **稀疏 MoE**：热专家常驻 Tier-1 显存，冷专家由精确 4 KiB 锁页内存环异步预取并在 Self-Attention 后同步 DMA；`orbit-x2v run` 在紧内存下严格分三阶段隔离（Stage-1 编码后立即销毁 `text_encoder` 并清理页缓存，Stage-2 常驻热专家并结束后关闭 Adapter，Stage-3 再按需加载 VAE）。
   - **稠密 DiT**：使用双槽固定显存缓冲区（`FixedSlotBlockStreamer`）流式切换整块 Transformer Block（可与 `DenseStepCache` 叠加），配合 `SequenceChunkedMLP`、机械硬盘顺序加载保护（`detect_storage_kind()`）、页缓存智能门控与 `aimdo` `ModelMMAP`/DynamicVBAR 兼容保护。
2. **`uma_resident`** *（`128 GB+` 大容量统一内存设备）*：
   - 由 `detect_unified_memory()` / `resolve_runtime_policy()` 结合物理整合特性、cgroup 余量与当前 `host_available_gib` 自动触发，在外部进程占用大量主存时自动降级为分阶段 UMA 策略（非 CUDA 后端目前支持探测/规划/运行时抽象，完整跨厂商生成内核规划于 `v0.5.0`）。
3. **`hybrid_disaggregated` 与异构多卡协同**：
   - 大容量统一内存节点运行 `StageRPCServer` 对外提供常驻编码与 VAE 服务，或由 `HeterogeneousMultiGpuStrategy` 为显存/算力不对称多卡自动规划 **Stage-Split**（强卡跑 Stage-2 DiT、副卡常驻编码/VAE）或 **加权流水线并行（Weighted PP）**。

### 插件机制与跨卡上下文安全（`orbit_x2v/plugins/`）
- **跨生态硬件探测（`AcceleratorProbePlugin`）**：内置 `cuda`、`rocm`、`mps`、`cpu` 四个探针并支持自定义加速器注册，输出 `HardwareSnapshot`，自动甄别 `multi_homogeneous` 与 `multi_heterogeneous`（同时判定显存比 `< 0.85` 与算力/架构不对称 `< 0.78`）。
- **解析公式推荐引擎（`PolicyStrategyPlugin`）**：通过 `estimate_latent_tokens()`、`solve_dense_keep_gpu_blocks()`、`estimate_step_cache_vram_gib()`（严格要求 StepCache 后保留 `>= 1.2 GiB` 显存余量）与 `cgroup` 内存上限纯解析解算安全策略，无任何显卡型号硬编码。
- **结构签名与动态映射（`ModelFamilyPlugin`、`LoRAMapperPlugin`）**：基于 `O(Header)` 张量名、形状和量化元信息识别模型家族（支持 `--scan-dir` 扫描任意命名权重），在注入 LoRA 时先做维度匹配拦截避免剪枝权重延迟报错。
- **非零号 GPU（`cuda:1..N`）设备上下文安全**：`SVDQuantBypassLinear`、`SequenceChunkedMLP`、`FixedSlotBlockStreamer`、`DenseSageFP8` 与 `SharedWeightInferencePool` 在跨卡执行前统一经 `_cuda_device_ctx` 切入目标设备上下文，避免 `comfy_kitchen` `__dlpack__` 与 Triton 默认卡索引错配。

---

## 4. 预设文件命名规范（`configs/`）

- `minimini_h3_*_svdq_16g.json` — `MiniMini-H3 v1.0` 正式预设（`keep_gpu_blocks: "auto"`、`mlp_chunk_size: null`，可被 `--vram-budget-gb` 与 UMA 探测自动覆写）。
- `dense_h3_ref2va_{16g,12g,8g}.json` — Ref2VA W4A8 显式三档分流预设（`keep=50 / 20 / 0`）。
- `lingbot_*.json` — `LingBot-Video-MoE-30B-A3B` 12G/16G 无损与 FastCache 预设。
- `magi2_*.json` — `MAGI-2-preview-114B NVFP4` 单卡 24G 探针、单卡 48G 无损/StepCache/裁剪 60% 及双卡 `PP=2` 预设。
- `uma_128g_*.json` — 大容量统一内存平台专用 `uma_resident` 预设（`h3_nvfp4_resident`、`moe_zero_swap_cache`、`disagg_hub`）。
- `wan22_a14b_{16g,12g}.json` — 实验性 `Wan2.2-A14B` 预设（在 `orbit-x2v info` 中归入 `experimental_presets`）。

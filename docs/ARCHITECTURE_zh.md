# OrbitX2V 仓库架构与代码布局指南（`v0.4.0`）

[English](ARCHITECTURE.md) | **简体中文**

`v0.4.0` 将 **稠密剪枝模型（`MiniMini-H3`）**、**稀疏 MoE（`LingBot-30B`、`MAGI-2-114B`）** 与 **统一内存常驻模式（`uma_resident`）** 整合进统一的引擎包（`orbit-x2v` / `orbit_x2v`）及独立的 ComfyUI 节点仓库（[`OrientLuna/ComfyUI-OrbitX2V`](https://github.com/OrientLuna/ComfyUI-OrbitX2V)）。

---

## 1. 多仓库发布架构

| 仓库 / 发布单元 | 职责 | 版本 |
| :--- | :--- | :---: |
| **`OrientLuna/OrbitX2V`**（PyPI 包名 `orbit-x2v`） | 核心推理引擎、硬件/UMA 策略探测、`orbit-x2v` CLI、内置预设（`configs/`）、验收脚本（`scripts/`）与全套单测 | `v0.4.0` |
| **`OrientLuna/ComfyUI-OrbitX2V`** | 官方独立 ComfyUI 插件仓库，提供 `OrbitX2VLoadH3UNET`、`OrbitX2VLingBotLoader`、`OrbitX2VLingBotSampler`、`OrbitX2VMagi2Planner`、`OrbitX2VHardwareProbe` 与 `example_workflows/` | `v0.4.0` |
| **`MiniMini-H3-FL2VA`**、**`MiniMini-H3-Ref2VA`**、**`MiniMini-H3-Regen2K`** | 与引擎联合定制的 `8.8–9.29 GiB` 混合精度 + SVDQuant 稠密权重仓，**HuggingFace 与 魔搭 ModelScope 双平台托管**（`OrientLuna/MiniMini-H3-*`） | `v1.0` |

> `OrbitX2V` 主仓在 `v0.4.0` 已清除早期并存的重复插件目录（`comfyui_node/`、`comfyui_orbitx2v/`），后续 ComfyUI 节点统一维护在 `OrientLuna/ComfyUI-OrbitX2V`。

---

## 2. 源码目录职责（`orbit_x2v/`）

```text
orbit-x2v/
├── orbit_x2v/
│   ├── __init__.py               # PEP 562 延迟导出（__version__ = "0.4.0"），未安装 torch 时仍可导入
│   ├── uma.py                    # 统一内存（UMA）探测与 UMARuntimePolicy 策略解析
│   ├── hardware.py               # GPU / cgroup / Attention / DMA 探测与 UMA 感知 auto_tune_plan()
│   ├── cli.py                    # `orbit-x2v` 命令行入口：info, dense, run, magi2-plan, topology
│   ├── fusion_kernels.py         # Triton 融合算子：RMSNorm+AdaLN (Opt A), RMSNorm+RoPE (Opt B), SageFP8 (Opt C)
│   ├── kernels.py                # Tiered W4A16 Triton 分组矩阵乘
│   ├── kernels_nvfp4.py          # 零解包 NVFP4 Triton 分组矩阵乘（MAGI-2）
│   ├── pinned_memory.py          # 精确 4 KiB cudaHostRegister 内存池、fadvise_dontneed、malloc_trim
│   ├── scheduler.py              # 阶段隔离管线、MoE 去噪调度器与 DraftGuidedRouterHint
│   ├── step_cache.py             # 历史状态可卸载至 CPU 的自适应 StepCache
│   ├── streamer.py               # 异步双缓冲专家流式调度引擎
│   ├── tiers.py                  # 三级存储（GPU Tier-1 / Pinned RAM Tier-2 / Disk Tier-3）
│   ├── adapters/
│   │   ├── lingbot.py            # LingBot-Video-MoE-30B-A3B 适配器
│   │   ├── magi2.py              # MAGI-2-preview-114B NVFP4 单卡与双卡 PP=2 适配器
│   │   └── wan22.py              # Wan2.2-A14B 高/低噪声双专家边界切换适配器（实验性）
│   ├── dense/
│   │   ├── loader.py             # 异构剪枝与混合精度 + SVDQuantBypassLinear H3 加载器
│   │   ├── parallel_loader.py    # 多线程只读 mmap safetensors 加载器（~9.0 GiB/s）
│   │   ├── streaming.py          # SequenceChunkedMLP、MmapHostPinnedRegion、2-slot FixedSlotBlockStreamer
│   │   └── runner.py             # 无头三阶段隔离推理器 MiniMaxH3Runner（Stage1->Stage2->Stage3）
│   ├── parallel/
│   │   ├── shared_weight_pool.py # 单卡只读权重多 CUDA Stream 并发推理池
│   │   ├── disaggregated_rpc.py  # 基于 HTTP + safetensors 的 StageRPCServer / StageRPCClient
│   │   └── ulysses.py            # Ulysses 序列并行 All-to-All 原语与通信开销估算
│   └── backends/
│       ├── base.py               # 7 阶段 ExecutionBackend 生命周期接口与拓扑推荐
│       └── comfy_kitchen_backend.py # PyTorch / Comfy-Kitchen 后端实现
├── configs/                      # 内置配置预设（随包安装至 share/orbit-x2v/configs）
├── orbit_x2v/plugins/            # 硬件探测、模型家族、LoRA 映射与策略推荐插件体系
├── docs/                         # 中英文文档、硬件矩阵、框架对标报告与演示归档
└── tests/                        # 纯 CPU、UMA 策略、流式调度、核心原语及融合算子测试集
```

---

## 3. 三大执行范式

1. **`discrete_offload`** *（8–16 GB 消费级独显 & 24–48 GB PCIe 工作站）*：
   - **稀疏 MoE**：热专家常驻 Tier-1 显存，冷专家由精确 4 KiB 锁页内存环异步预取并在 Self-Attention 后才同步 DMA；通过零解包 Triton 算子直接计算量化权重。
   - **稠密 DiT**：使用双槽固定显存缓冲区（`FixedSlotBlockStreamer`）流式切换整块 Transformer Block，配合分段 MLP 激活分块使 1080p/2K 峰值控制在 `12–16 GiB` 内。
2. **`uma_resident`** *（NVIDIA DGX Spark GB10 等统一内存设备）*：
   - 由 `detect_unified_memory()` / `resolve_runtime_policy()` 自动触发；关闭块卸载、专家 swap（`ring_layers=0`、`pinned_ram_slots=0`）、草稿模型卸载、`pin_memory` 双份拷贝、分段 MLP 与 VAE tiling。
3. **`hybrid_disaggregated`** *（异构局域网协同与多卡并行）*：
   - 由大容量统一内存节点通过 `StageRPCServer` 常驻 `Qwen3-VL 32B` 与多版本 VAE 对外提供 HTTP + safetensors 服务，配合离散显卡算力节点执行 DiT 去噪；集群拓扑可通过 `orbit-x2v topology` 快速估算。

---

## 4. 预设文件命名规范（`configs/`）

- `minimini_h3_*_svdq_16g.json` — `MiniMini-H3 v1.0` 正式预设（`keep_gpu_blocks: "auto"`、`mlp_chunk_size: null`，可被 `--vram-budget-gb` 与 UMA 探测自动覆写）。
- `dense_h3_ref2va_{16g,12g,8g}.json` — Ref2VA W4A8 显式三档分流预设（`keep=50 / 20 / 0`）。
- `lingbot_*.json` — `LingBot-Video-MoE-30B-A3B` 12G/16G 无损与 FastCache 预设。
- `magi2_*.json` — `MAGI-2-preview-114B NVFP4` 单卡 24G 探针、单卡 48G 无损/StepCache/裁剪 60% 及双卡 `PP=2` 预设。
- `uma_spark_*.json` — DGX Spark `uma_resident` 专用预设（`h3_nvfp4_resident`、`moe_zero_swap_cache`、`disagg_hub`）。
- `wan22_a14b_{16g,12g}.json` — 实验性 `Wan2.2-A14B` 预设（在 `orbit-x2v info` 中归入 `experimental_presets`）。

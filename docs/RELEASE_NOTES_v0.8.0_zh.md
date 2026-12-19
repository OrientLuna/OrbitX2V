# OrbitX2V `v0.8.0` 更新说明

[English](RELEASE_NOTES_v0.8.0.md) | **简体中文**

> 本版在保留 `v0.7.0` 已验证的 10 GB 物理显存容量与量化联合加速能力的前提下，新增独立无头推理内核、像素风常驻 TUI、Agent 友好型 Playbooks 与统一性能遥测。沿用的 10 GB / 16 GB 性能基准见 [README](../README_zh.md)。

---

## 核心新增

### 1. 独立无头 CLI 与 Playbooks（零 `torch` 主进程）
- 拆出独立 `JobSpec v1` 契约层与 `core/discovery.py` 自动发现模块，主进程不导入 `torch` 或 ComfyUI。
- **`orbit-x2v validate`**：支持一次批量离线校验多个 `JobSpec` JSON（如 `playbooks/*.json`）。
- **`orbit-x2v job quick`**：指定 `--model` 与 `--prompt` 即可自动推断模型家族、默认步数、分辨率、帧数以及 `ORBIT_MODELS_DIR` / `ORBIT_COMFYUI_DIR`。
- **`orbit-x2v job run`**：执行单个 JSON 任务并输出结构化 `events.jsonl`、原子写入 `result.json` 与标准退出码（`0` 成功 / `1` 失败 / `2` 校验或准入拒绝 / `130` `SIGINT` 取消 / `143` `SIGTERM` 取消）。
- 新增 4 个可复用 JSON 任务模板：`playbooks/{h3_t2v,h3_i2v_fastvae,ltx25_av,hunyuan15_t2v}.json`（`h3_i2v_fastvae.json` 默认跑 T2V，添加 `input.first_frame` 可跑 I2V），完整参数与字段说明见 [playbooks/README.md](../playbooks/README.md)。

### 2. 像素风常驻 TUI（`orbit-x2v tui`）
- 单屏常驻控制台，支持**实时扩散预览**（自动识别 Kitty Graphics Protocol，不支持时回退半块字符渲染）。
- 默认英文界面，支持运行中按 `L` 实时切换 **EN / ZH / JA**。
- 自动扫描本地模型权重并按家族与衍生版（如 TriPrism 8s / 4s、Ref2VA、Regen2K）填充建议参数，生成完成后支持 `[R]` 重试、`[N]` Seed+1 与 `Tab` 全屏 HUD。

### 3. 多家族无头直出扩展与统一 `[orbit:perf]` 遥测
- 无头 worker 现已统一接通 4 大视频家族：`MiniMax-H3`（含 TriPrism、FastVAE、Ref2VA、Regen2K）、`LTX-2.5 22B`、`HunyuanVideo 1.5` 与 `Wan2.2 A14B` 双专家。
- 已接入的无头运行器与 ComfyUI 加速路径均记录 `fast_path`、后端名称、回退原因（如蒸馏短步保护）、各阶段耗时与峰值显存，可通过 `events.jsonl` 的 `"perf"` 事件、`result.json` 的 `outputs.perf_lines` 或 TUI 状态栏查看。

### 4. 子进程隔离与干净取消修复
- 每个任务运行在独立子进程组内，修复了父进程收到 `SIGINT` / `SIGTERM` 后子进程残留的问题，现会立即写入 `cancel.request` 并向子进程组发送 `SIGTERM`（超时升级 `SIGKILL`）。
- **测试边界与单次实测结果（Linux / POSIX 进程组）**：在 `RTX 4090 D 24 GB` 上运行 MiniMini-H3 推理任务期间向 CLI 进程组发送 `SIGINT`，该次实测 **0.32 s** 完成退出、退出码 **`130`**、`result.json` 状态为 `CANCELLED`、显存残留 **`0 MiB`**、主机内存波动 `+0.012 GiB`、无残留 worker 进程。

---

## 兼容性与矩阵更新

- **ComfyUI 兼容性**：`ComfyUI-OrbitX2V` 保持现有 **12 个公开节点**契约不变，注册与契约快照回归全部通过；在 `RTX 4090 D 24 GB` 实机端到端回归中，`OrbitX2VFastVAEDecode` 解码耗时 **`1.034–1.058 s`**、`3.502 GiB`、`oom_retries=0`。
- **硬件矩阵新增**：补齐 `RTX 4090 D 24 GB (sm_89)` 多家族无头与 ComfyUI 实测数据（详见 [HARDWARE_MATRIX_zh.md](HARDWARE_MATRIX_zh.md)）。
- **单元测试**：`orbit-x2v` `317 passed, 2 skipped`，`ComfyUI-OrbitX2V` `83 passed`。

---

## 暂缓 / 未纳入本版
- 无训练粗到细 `Spectral Tracing`（`c2f_no_lora`）暂缓，待补完 I2V 人脸测试后再评估合入。

# OrbitX2V v0.5.8

[English](RELEASE_NOTES_v0.5.8.md)

`v0.5.8` 修复了在物理 16 GB RTX 5060 Ti 实测中发现的 `SVDQuantBypassLinear` meta 驱逐显存滞留漏洞，补齐了同类 `_base_mod` / buffer 同步边界，使 `VaceHintStepCache("auto")` 感知 `vram_budget_gb` 约束，并修复了分组流式模式下连续两次 forward 的未分组参数设备一致性。

### 核心修复
- **Meta 驱逐 `_base_mod` 同步释放（`dense/streaming.py`）**：`evict_module_weights_to_meta()` 现在会在失效派生缓存前调用 `sub._sync_base_tensors()` 并同步清空 `_lora_sources` / `_delta_sources` / `_weight_override_source`，消除封装层在紧宿主内存驱逐或双专家切换时仍通过 `_base_mod` 死锁 6–8 GiB 显存的问题。
- **Buffer 身份变化检测（`dense/loader.py`）**：`SVDQuantBypassLinear._sync_base_tensors_if_needed()` 在比较 `weight`/`bias` 外新增同名 `_buffers` 对象身份校验，消除仅替换 buffer（如回退模式 `BlackwellNVFP4Linear`）时 forward 读回旧值的问题。
- **预算感知的 `VaceHintStepCache("auto")` 与异步 Pin 安全同步（`adapters/wan22.py`）**：`auto` 存储模式选择现受 `vram_budget_gb` 封顶保护；`_schedule_prefetch_other()` 在 CPU 张量完成 `pin_memory()` 后同步 `_base_mod`，并在单个张量异常时不误标专家已 pin。
- **分组流式模式连续推理一致性（`dense/streaming.py`）**：未分组子树搬运同步触发 `_sync_base_tensors()`，单步 forward 结束仅恢复槽位绑定（保留固定未分组骨架在目标设备上），`close()` 时再完整恢复所有宿主机引用。

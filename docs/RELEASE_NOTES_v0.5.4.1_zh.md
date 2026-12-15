# OrbitX2V v0.5.4.1 · Windows 加载与 ComfyUI 预取修复

[English](RELEASE_NOTES_v0.5.4.1.md)

- **Windows** 加载权重时跳过不可用的系统缓存优化。文本编码器可在缺少 `resource` 时导入，分片权重读取器在没有 `os.pread` 时改用二进制文件读取。
- **ComfyUI** 修复 SVDQuant 模型采样时可能出现的 `_combined_linear` 属性错误。内嵌 SVDQuant 旁路的权重使用标准 `ModelPatcher`，仍可按显存余量分块加载。运行时添加 LoRA 时，包装层与底层算子共享预取状态。

## 升级建议

在 ComfyUI 使用的 Python 环境中更新引擎和节点插件，然后完全重启 ComfyUI。已有工作流和权重可继续使用。10 GB 显卡建议保留 `keep_gpu_blocks = -1`（自动），强制所有块常驻可能耗尽显存。

## 验证范围

在 Linux、ComfyUI 0.48.0 和 CMP 90HX 10 GB 上，使用已有文本条件完成 TriPrism 8 步采样、潜空间放大（256×160 → 512×320）和 Regen2K v1.1 3 步采样。卸载重载后，重复采样的音视频潜变量逐元素一致。Windows 相关分支通过模拟测试，Windows GPU 和 ComfyUI 0.49 尚待实测。

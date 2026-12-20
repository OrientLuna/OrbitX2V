"""OrbitX2V: Finite-VRAM & Unified-Memory Streaming Engine for Dense & MoE Video DiT Models."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.9.1"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # UMA hardware detection & resident policy
    "UMARuntimePolicy": (".uma", "UMARuntimePolicy"),
    "classify_uma_hardware": (".uma", "classify_uma_hardware"),
    "detect_unified_memory": (".uma", "detect_unified_memory"),
    "resolve_runtime_policy": (".uma", "resolve_runtime_policy"),
    "effective_uma_free_bytes": (".uma", "effective_uma_free_bytes"),
    "install_uma_mem_info_patch": (".uma", "install_uma_mem_info_patch"),
    # Hardware detection & auto-tuner
    "HardwareProfile": (".hardware", "HardwareProfile"),
    "TierPlan": (".hardware", "TierPlan"),
    "auto_tune_plan": (".hardware", "auto_tune_plan"),
    "detect_hardware": (".hardware", "detect_hardware"),
    "probe_attention_backends": (".hardware", "probe_attention_backends"),
    "read_cgroup_available_mb": (".hardware", "read_cgroup_available_mb"),
    # General Triton fusion stack
    "triton_rmsnorm_adaln_to_bf16": (".fusion_kernels", "triton_rmsnorm_adaln_to_bf16"),
    "triton_residual_gate_rmsnorm_": (".fusion_kernels", "triton_residual_gate_rmsnorm_"),
    "triton_rmsnorm_rope_inplace": (".fusion_kernels", "triton_rmsnorm_rope_inplace"),
    "triton_sage_fp8_full_attn": (".fusion_kernels", "triton_sage_fp8_full_attn"),
    # Pinned memory & expert-tiered streaming core
    "ExactPinnedPool": (".pinned_memory", "ExactPinnedPool"),
    "align_page": (".pinned_memory", "align_page"),
    "fadvise_dontneed": (".pinned_memory", "fadvise_dontneed"),
    "malloc_trim": (".pinned_memory", "malloc_trim"),
    "AdaptiveStepCache": (".step_cache", "AdaptiveStepCache"),
    "LayerStreamingEngine": (".streamer", "LayerStreamingEngine"),
    "TieredExpertStore": (".tiers", "TieredExpertStore"),
    # Adapters & NVFP4 kernels
    "Magi2DualGPUPipelineAdapter": (".adapters.magi2", "Magi2DualGPUPipelineAdapter"),
    "Magi2MoEAdapter": (".adapters.magi2", "Magi2MoEAdapter"),
    "Magi2NVFP4Store": (".adapters.magi2", "Magi2NVFP4Store"),
    "Magi2StreamingEngine": (".adapters.magi2", "Magi2StreamingEngine"),
    "allocate_magi2_tier1_from_priority": (".adapters.magi2", "allocate_magi2_tier1_from_priority"),
    "compute_magi2_tier1_slots_per_layer": (".adapters.magi2", "compute_magi2_tier1_slots_per_layer"),
    "plan_magi2_pruned_placement": (".adapters.magi2", "plan_magi2_pruned_placement"),
    "Wan22DualExpertAdapter": (".adapters.wan22", "Wan22DualExpertAdapter"),
    "StreamingGranularity": (".dense.streaming", "StreamingGranularity"),
    "partition_block_submodules": (".dense.streaming", "partition_block_submodules"),
    # 3-tier weight residency, file-backed safetensors reader, and bounded conditioning cache
    "BoundedHostStagingPool": (".residency", "BoundedHostStagingPool"),
    "FileBackedWeightReader": (".residency", "FileBackedWeightReader"),
    "ResidencyBudget": (".residency", "ResidencyBudget"),
    "ResidencyTier": (".residency", "ResidencyTier"),
    "SafetensorsShardIndex": (".residency", "SafetensorsShardIndex"),
    "SafetensorsTensorMeta": (".residency", "SafetensorsTensorMeta"),
    "WeightReaderBackend": (".residency", "WeightReaderBackend"),
    "WeightResidencyPlan": (".residency", "WeightResidencyPlan"),
    "WeightUnitSpec": (".residency", "WeightUnitSpec"),
    "detect_available_host_ram_gib": (".residency", "detect_available_host_ram_gib"),
    "plan_weight_residency": (".residency", "plan_weight_residency"),
    "BoundedConditioningCache": (".conditioning_cache", "BoundedConditioningCache"),
    "build_conditioning_cache_key": (".conditioning_cache", "build_conditioning_cache_key"),
    "fingerprint_file": (".conditioning_cache", "fingerprint_file"),
    # NVFP4 / experimental NVFP4A8 kernels
    "BlackwellNVFP4Linear": (".kernels_nvfp4", "BlackwellNVFP4Linear"),
    "MXFP8_BLOCK": (".kernels_nvfp4", "MXFP8_BLOCK"),
    "QuantizationPolicy": (".kernels_nvfp4", "QuantizationPolicy"),
    "convert_linear_modules_to_nvfp4": (".kernels_nvfp4", "convert_linear_modules_to_nvfp4"),
    "dequantize_mxfp8_e4m3": (".kernels_nvfp4", "dequantize_mxfp8_e4m3"),
    "nvfp4_linear": (".kernels_nvfp4", "nvfp4_linear"),
    "nvfp4a8_linear": (".kernels_nvfp4", "nvfp4a8_linear"),
    "quantize_mxfp8_e4m3": (".kernels_nvfp4", "quantize_mxfp8_e4m3"),
    "supports_blackwell_nvfp4": (".kernels_nvfp4", "supports_blackwell_nvfp4"),
    "supports_blackwell_nvfp4a8": (".kernels_nvfp4", "supports_blackwell_nvfp4a8"),
    "triton_tiered_nvfp4_mh_moe_fwd": (".kernels_nvfp4", "triton_tiered_nvfp4_mh_moe_fwd"),
    "unswizzle_nvfp4_to_device_layout": (".kernels_nvfp4", "unswizzle_nvfp4_to_device_layout"),
    # Hardware probe, model family, LoRA mapper, and policy recommender plugins
    "AcceleratorDevice": (".plugins", "AcceleratorDevice"),
    "AcceleratorProbePlugin": (".plugins", "AcceleratorProbePlugin"),
    "HardwareSnapshot": (".plugins", "HardwareSnapshot"),
    "HostMemorySnapshot": (".plugins", "HostMemorySnapshot"),
    "probe_hardware": (".plugins", "probe_hardware"),
    "register_accelerator_probe": (".plugins", "register_accelerator_probe"),
    "ModelFamilyPlugin": (".plugins", "ModelFamilyPlugin"),
    "ModelWorkloadSpec": (".plugins", "ModelWorkloadSpec"),
    "CheckpointSignature": (".plugins", "CheckpointSignature"),
    "register_model_family": (".plugins", "register_model_family"),
    "detect_model_family": (".plugins", "detect_model_family"),
    "inspect_safetensors_signature": (".plugins", "inspect_safetensors_signature"),
    "LoRAMapperPlugin": (".plugins", "LoRAMapperPlugin"),
    "register_lora_mapper": (".plugins", "register_lora_mapper"),
    "PolicyStrategyPlugin": (".plugins", "PolicyStrategyPlugin"),
    "ExecutionRecommendation": (".plugins", "ExecutionRecommendation"),
    "register_policy_strategy": (".plugins", "register_policy_strategy"),
    "recommend_execution_plan": (".plugins", "recommend_execution_plan"),
    "recommend_best_plan": (".plugins", "recommend_best_plan"),
    # Standardized multi-backend runtime abstractions & admission primitives
    "DeviceRuntime": (".backends", "DeviceRuntime"),
    "HostMemoryManager": (".backends", "HostMemoryManager"),
    "KernelDispatcher": (".backends", "KernelDispatcher"),
    "CommBackend": (".backends", "CommBackend"),
    "get_device_runtime": (".backends", "get_device_runtime"),
    "get_host_memory_manager": (".backends", "get_host_memory_manager"),
    "AdmissionState": (".runtime_primitives", "AdmissionState"),
    "AdmissionDecision": (".runtime_primitives", "AdmissionDecision"),
    "ClampedBudgetLimits": (".runtime_primitives", "ClampedBudgetLimits"),
    "OrbitBudgetExceededError": (".runtime_primitives", "OrbitBudgetExceededError"),
    "ProgressThrashMonitor": (".runtime_primitives", "ProgressThrashMonitor"),
    "StageAdmissionPlan": (".runtime_primitives", "StageAdmissionPlan"),
    "StageFootprint": (".runtime_primitives", "StageFootprint"),
    "WorkloadBudgetContract": (".runtime_primitives", "WorkloadBudgetContract"),
    "evaluate_pipeline_admission": (".runtime_primitives", "evaluate_pipeline_admission"),
    "Int8WeightOnlyLinear": (".encoder_runtime", "Int8WeightOnlyLinear"),
    "TightVramEncoderStreamer": (".encoder_runtime", "TightVramEncoderStreamer"),
    "probe_bitsandbytes_support": (".encoder_runtime", "probe_bitsandbytes_support"),
    "resolve_encoder_quant_mode": (".encoder_runtime", "resolve_encoder_quant_mode"),
    "quantize_module_int8_weight_only": (".encoder_runtime", "quantize_module_int8_weight_only"),
    "recommend_stage1_encoder": (".dense.text_encoder", "recommend_stage1_encoder"),
    # Unified structured telemetry
    "format_perf_line": (".perf_telemetry", "format_perf_line"),
    "emit_perf_line": (".perf_telemetry", "emit_perf_line"),
    "get_last_perf_line": (".perf_telemetry", "get_last_perf_line"),
    "get_all_last_perf_lines": (".perf_telemetry", "get_all_last_perf_lines"),
    "clear_perf_history": (".perf_telemetry", "clear_perf_history"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted([*globals().keys(), *_LAZY_EXPORTS.keys()])


__all__ = ["__version__", *_LAZY_EXPORTS.keys()]

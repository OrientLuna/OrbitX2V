"""Multi-GPU Ulysses SP, SharedWeightInferencePool, and Disaggregated Stage RPC primitives."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "pad_and_split_sequence": (".ulysses", "pad_and_split_sequence"),
    "gather_and_unpad_sequence": (".ulysses", "gather_and_unpad_sequence"),
    "ulysses_all_to_all_qkv": (".ulysses", "ulysses_all_to_all_qkv"),
    "ulysses_all_to_all_out": (".ulysses", "ulysses_all_to_all_out"),
    "simulate_ulysses_sdpa": (".ulysses", "simulate_ulysses_sdpa"),
    "estimate_sp_comm_overhead_ms": (".ulysses", "estimate_sp_comm_overhead_ms"),
    "should_enable_ulysses_sp": (".ulysses", "should_enable_ulysses_sp"),
    "SharedWeightInferencePool": (".shared_weight_pool", "SharedWeightInferencePool"),
    "LoRARequestContext": ("..dense.loader", "LoRARequestContext"),
    "get_active_lora_request_context": ("..dense.loader", "get_active_lora_request_context"),
    "DenseJob": (".multi_gpu_pool", "DenseJob"),
    "MultiGPUJobOutcome": (".multi_gpu_pool", "MultiGPUJobOutcome"),
    "MultiGPUBatchSummary": (".multi_gpu_pool", "MultiGPUBatchSummary"),
    "MultiGPUDenseWorkerPool": (".multi_gpu_pool", "MultiGPUDenseWorkerPool"),
    "DisaggregatedBatchSummary": (".disaggregated_pipeline", "DisaggregatedBatchSummary"),
    "DisaggregatedDualGPUPipeline": (".disaggregated_pipeline", "DisaggregatedDualGPUPipeline"),
    "DisaggregatedSceneJob": (".disaggregated_pipeline", "DisaggregatedSceneJob"),
    "DisaggregatedSceneOutcome": (".disaggregated_pipeline", "DisaggregatedSceneOutcome"),
    "DisaggregatedStageConfig": (".disaggregated_pipeline", "DisaggregatedStageConfig"),
    "StageRPCServer": (".disaggregated_rpc", "StageRPCServer"),
    "StageRPCClient": (".disaggregated_rpc", "StageRPCClient"),
    "pack_tensor_bundle": (".disaggregated_rpc", "pack_tensor_bundle"),
    "unpack_tensor_bundle": (".disaggregated_rpc", "unpack_tensor_bundle"),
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


__all__ = [*_LAZY_EXPORTS.keys()]

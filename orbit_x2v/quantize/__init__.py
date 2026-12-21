"""OrbitX2V consumer-GPU streaming quantization engine (ComfyUI-free, lazy-torch).

Exports standard stock-ComfyUI checkpoints (``AsymW4A8Int8Layout``, ``w6a8_int8``,
``w5a8_int8``, ``w3a8_int8``) with zero custom runtime dependencies.
"""

from __future__ import annotations

from .contracts import (
    FORMAT_TO_BITS,
    GROUPED_W_A8_FORMATS,
    SUPPORTED_TARGET_FORMATS,
    HessianStats,
    LayerDescriptor,
    MemoryBudget,
    QuantSink,
    QuantSolver,
    QuantizedLayerPayload,
    SolvePlan,
    SolveReport,
    TargetSpec,
    get_solver,
    list_solvers,
    normalize_target_format,
    register_solver,
)
from .allocator import AllocationResult, LayerSensitivity, allocate_w6_budget, estimate_w6_extra_bytes
from .profiles import detect_dit_family, discover_model_layers
from .streaming import estimate_quantize_plan, verify_quantized_checkpoint
from .writer import SafetensorsStreamReader

__all__ = [
    "FORMAT_TO_BITS",
    "GROUPED_W_A8_FORMATS",
    "SUPPORTED_TARGET_FORMATS",
    "AllocationResult",
    "HessianStats",
    "LayerDescriptor",
    "LayerSensitivity",
    "MemoryBudget",
    "QuantSink",
    "QuantSolver",
    "QuantizedLayerPayload",
    "SafetensorsStreamReader",
    "SolvePlan",
    "SolveReport",
    "TargetSpec",
    "allocate_w6_budget",
    "detect_dit_family",
    "discover_model_layers",
    "estimate_quantize_plan",
    "estimate_w6_extra_bytes",
    "get_solver",
    "list_solvers",
    "normalize_target_format",
    "register_solver",
    "verify_quantized_checkpoint",
]

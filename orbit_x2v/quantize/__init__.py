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
from .streaming import estimate_quantize_plan

__all__ = [
    "FORMAT_TO_BITS",
    "GROUPED_W_A8_FORMATS",
    "SUPPORTED_TARGET_FORMATS",
    "HessianStats",
    "LayerDescriptor",
    "MemoryBudget",
    "QuantSink",
    "QuantSolver",
    "QuantizedLayerPayload",
    "SolvePlan",
    "SolveReport",
    "TargetSpec",
    "estimate_quantize_plan",
    "get_solver",
    "list_solvers",
    "normalize_target_format",
    "register_solver",
]

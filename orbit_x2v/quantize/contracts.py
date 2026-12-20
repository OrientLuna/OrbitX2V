"""Core contracts and explicit solver registry for OrbitX2V streaming quantization.

This module is strictly ComfyUI-free and performs zero top-level ``torch`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

GROUPED_W_A8_FORMATS: tuple[str, ...] = (
    "w3a8_int8",
    "asym_w4a8_int8",
    "w5a8_int8",
    "w6a8_int8",
)

SUPPORTED_TARGET_FORMATS: tuple[str, ...] = (
    *GROUPED_W_A8_FORMATS,
    "nvfp4",
)

_FORMAT_ALIASES: dict[str, str] = {
    "w3a8": "w3a8_int8",
    "w3a8_int8": "w3a8_int8",
    "w4a8": "asym_w4a8_int8",
    "w4a8_int8": "asym_w4a8_int8",
    "asym_w4a8": "asym_w4a8_int8",
    "asym_w4a8_int8": "asym_w4a8_int8",
    "w5a8": "w5a8_int8",
    "w5a8_int8": "w5a8_int8",
    "w6a8": "w6a8_int8",
    "w6a8_int8": "w6a8_int8",
    "nvfp4": "nvfp4",
}

FORMAT_TO_BITS: dict[str, int] = {
    "w3a8_int8": 3,
    "asym_w4a8_int8": 4,
    "w5a8_int8": 5,
    "w6a8_int8": 6,
    "nvfp4": 4,
}


def normalize_target_format(fmt: str) -> str:
    """Normalize format aliases to canonical ComfyUI quantization layout names."""
    key = str(fmt or "").strip().lower()
    if key not in _FORMAT_ALIASES:
        raise ValueError(
            f"Unsupported target format {fmt!r}; expected one of {sorted(set(_FORMAT_ALIASES.values()))}"
        )
    return _FORMAT_ALIASES[key]


@dataclass(frozen=True)
class LayerDescriptor:
    """Metadata describing a single linear weight matrix scheduled for quantization."""

    name: str
    out_features: int
    in_features: int
    source_dtype: str = "BF16"
    block_idx: int | None = None
    modality: str = "shared"
    shared_input_group: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def num_elements(self) -> int:
        return int(self.out_features) * int(self.in_features)


@dataclass(frozen=True)
class TargetSpec:
    """Target stock-ComfyUI quantization format specification for a layer."""

    fmt: str = "asym_w4a8_int8"
    group_size: int = 16
    convrot: bool = True
    convrot_groupsize: int = 256
    damp: float = 0.01
    preferred_panel_size: int = 128

    def __post_init__(self) -> None:
        canonical = normalize_target_format(self.fmt)
        object.__setattr__(self, "fmt", canonical)
        if self.group_size <= 0:
            raise ValueError(f"group_size must be positive, got {self.group_size}")
        if self.convrot and (
            self.convrot_groupsize < 4
            or (self.convrot_groupsize & (self.convrot_groupsize - 1)) != 0
            or (self.convrot_groupsize.bit_length() - 1) % 2 != 0
        ):
            raise ValueError(
                f"convrot_groupsize must be a power of 4 (>=4), got {self.convrot_groupsize}"
            )
        if self.damp < 0:
            raise ValueError(f"damp must be non-negative, got {self.damp}")

    @property
    def bits(self) -> int:
        return FORMAT_TO_BITS[self.fmt]

    def to_comfy_quant_dict(self) -> dict[str, Any]:
        """Build the exact ``comfy_quant`` JSON metadata dict for stock ComfyUI."""
        if self.fmt in GROUPED_W_A8_FORMATS:
            return {
                "format": self.fmt,
                "group_size": int(self.group_size),
                "convrot": bool(self.convrot),
                "convrot_groupsize": int(self.convrot_groupsize),
            }
        return {"format": self.fmt}

    def signature(self) -> dict[str, Any]:
        return {
            "fmt": self.fmt,
            "bits": self.bits,
            "group_size": int(self.group_size),
            "convrot": bool(self.convrot),
            "convrot_groupsize": int(self.convrot_groupsize),
            "damp": float(self.damp),
        }


@dataclass(frozen=True)
class MemoryBudget:
    """Host and device memory ceiling for streaming quantization planning."""

    max_vram_gib: float = 16.0
    max_ram_gib: float = 30.0
    safety_headroom_gib: float = 1.5

    @property
    def usable_vram_bytes(self) -> int:
        return max(0, int((self.max_vram_gib - self.safety_headroom_gib) * (1024**3)))

    @property
    def usable_ram_bytes(self) -> int:
        return max(0, int((self.max_ram_gib - self.safety_headroom_gib) * (1024**3)))


@dataclass(frozen=True)
class SolvePlan:
    """Per-layer execution plan returned by ``QuantSolver.plan``."""

    layer: LayerDescriptor
    target: TargetSpec
    solver_name: str
    solver_version: str
    requires_hessian: bool
    panel_size: int
    factor_device: str
    run_device: str
    estimated_vram_bytes: int
    estimated_ram_bytes: int
    basis: str = "original"
    notes: str = ""


@dataclass
class HessianStats:
    """Normalized input second-moment statistics ``H = sum(w_i x_i x_i^T) / sum(w_i)``."""

    matrix: Any
    n_tokens: int
    basis: str = "original"
    normalization: str = "mean_token_outer_v1"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class QuantizedLayerPayload:
    """Already-quantized discrete codes and scales handed directly to a lossless sink."""

    layer_name: str
    fmt: str
    tensors: dict[str, Any]
    layer_meta: dict[str, Any]
    comfy_quant: dict[str, Any]
    sqnr_db: float | None = None


@dataclass
class SolveReport:
    """Diagnostics returned by ``QuantSolver.solve`` after emitting to sink."""

    layer_name: str
    solver_name: str
    solver_version: str
    fmt: str
    sqnr_db: float | None
    dead_channels: int = 0
    damp: float = 0.0
    elapsed_s: float = 0.0
    factor_device: str = "cpu"
    run_device: str = "cpu"
    panel_size: int = 128
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_name": self.layer_name,
            "solver_name": self.solver_name,
            "solver_version": self.solver_version,
            "fmt": self.fmt,
            "sqnr_db": (round(float(self.sqnr_db), 4) if self.sqnr_db is not None else None),
            "dead_channels": int(self.dead_channels),
            "damp": float(self.damp),
            "elapsed_s": round(float(self.elapsed_s), 4),
            "factor_device": self.factor_device,
            "run_device": self.run_device,
            "panel_size": int(self.panel_size),
            **self.extra,
        }


class QuantSink(Protocol):
    """Receives discrete quantized tensors without re-quantizing reconstructed floats."""

    def emit(self, payload: QuantizedLayerPayload) -> None: ...


class QuantSolver(Protocol):
    """Protocol implemented by all OrbitX2V quantization solvers."""

    name: str
    version: str
    requires_hessian: bool

    def plan(self, layer: LayerDescriptor, target: TargetSpec, budget: MemoryBudget) -> SolvePlan: ...

    def solve(
        self,
        weights: Any,
        stats: HessianStats | None,
        plan: SolvePlan,
        sink: QuantSink,
    ) -> SolveReport: ...


_SOLVER_REGISTRY: dict[str, type[Any]] = {}
_BUILTINS_LOADED = False


def _ensure_builtin_solvers() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    from . import solvers as _solvers  # noqa: F401
    from . import solvers_nvfp4 as _solvers_nvfp4  # noqa: F401


def register_solver(name: str, cls: type[Any]) -> None:
    """Register a ``QuantSolver`` implementation explicitly by canonical name."""
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("Solver name must be non-empty")
    _SOLVER_REGISTRY[key] = cls


def get_solver(name: str, **kwargs: Any) -> QuantSolver:
    """Instantiate a registered solver by name."""
    _ensure_builtin_solvers()
    key = str(name or "").strip().lower()
    if key not in _SOLVER_REGISTRY:
        raise KeyError(
            f"Unknown quantization solver {name!r}; registered: {sorted(_SOLVER_REGISTRY)}"
        )
    return _SOLVER_REGISTRY[key](**kwargs)


def list_solvers() -> list[dict[str, Any]]:
    """Return metadata for all registered solvers without importing ``torch``."""
    _ensure_builtin_solvers()
    out: list[dict[str, Any]] = []
    for key in sorted(_SOLVER_REGISTRY):
        cls = _SOLVER_REGISTRY[key]
        out.append(
            {
                "name": getattr(cls, "name", key),
                "version": getattr(cls, "version", "1.0.0"),
                "requires_hessian": bool(getattr(cls, "requires_hessian", False)),
                "supported_formats": list(getattr(cls, "supported_formats", ())),
                "description": (getattr(cls, "__doc__", "") or "").strip().splitlines()[0]
                if (getattr(cls, "__doc__", "") or "").strip()
                else "",
            }
        )
    return out

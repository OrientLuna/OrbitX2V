"""Sensitivity-guided mixed-bit W6/W4 budget allocator (pure Python, zero torch)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

DEFAULT_MODALITY_WEIGHTS: dict[str, float] = {
    "audio": 1.25,
    "cross": 1.10,
    "video": 1.00,
    "shared": 1.00,
}


@dataclass(frozen=True)
class LayerSensitivity:
    """Measured or proxy quantization error delta between W4 and W6 for a single layer."""

    layer_name: str
    block_idx: int | None
    modality: str
    num_elements: int
    err_w4: float
    err_w6: float
    extra_bytes: int

    @property
    def error_recovered(self) -> float:
        return max(0.0, float(self.err_w4) - float(self.err_w6))


@dataclass(frozen=True)
class AllocationResult:
    """Outcome of greedy error-reduction-per-byte W6 promotion."""

    promoted_layers: set[str]
    total_extra_bytes: int
    total_error_recovered: float
    modality_counts: dict[str, int]


def estimate_w6_extra_bytes(num_elements: int) -> int:
    """Approximate byte overhead of promoting one layer from 4-bit to 6-bit packed storage."""
    return max(0, int((int(num_elements) * 2 + 7) // 8))


def allocate_w6_budget(
    sensitivities: Sequence[LayerSensitivity],
    *,
    max_extra_bytes: int | None = None,
    max_w6_layers: int | None = None,
    modality_weights: Mapping[str, float] | None = None,
) -> AllocationResult:
    """Greedily promote layers from W4 to W6 by weighted error-reduction-per-byte.

    Promotes strictly within ``max_extra_bytes`` and/or ``max_w6_layers``. If neither
    cap is provided, promotes no layers.
    """
    if max_extra_bytes is None and max_w6_layers is None:
        return AllocationResult(
            promoted_layers=set(),
            total_extra_bytes=0,
            total_error_recovered=0.0,
            modality_counts={},
        )

    weights = dict(DEFAULT_MODALITY_WEIGHTS)
    if modality_weights:
        weights.update({str(k): float(v) for k, v in modality_weights.items()})

    ranked: list[tuple[float, LayerSensitivity]] = []
    for item in sensitivities:
        gain = item.error_recovered * float(weights.get(item.modality, 1.0))
        if gain <= 0.0:
            continue
        cost = max(1, int(item.extra_bytes))
        ranked.append((gain / float(cost), item))
    ranked.sort(key=lambda pair: (-pair[0], pair[1].layer_name))

    promoted: set[str] = set()
    used_bytes = 0
    recovered = 0.0
    mod_counts: dict[str, int] = {}

    for _score, item in ranked:
        if max_w6_layers is not None and len(promoted) >= int(max_w6_layers):
            break
        if max_extra_bytes is not None and used_bytes + int(item.extra_bytes) > int(max_extra_bytes):
            continue
        promoted.add(item.layer_name)
        used_bytes += int(item.extra_bytes)
        recovered += item.error_recovered
        mod_counts[item.modality] = mod_counts.get(item.modality, 0) + 1

    return AllocationResult(
        promoted_layers=promoted,
        total_extra_bytes=used_bytes,
        total_error_recovered=recovered,
        modality_counts=mod_counts,
    )

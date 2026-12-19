"""Explicit legacy v0.7 forwarding bridge for ComfyUI-managed execution paths."""

from __future__ import annotations

from typing import Any


def load_pruned_diffusion_model_v07(*args: Any, **kwargs: Any) -> Any:
    """Delegate directly to the preserved v0.7 ComfyUI ModelPatcher loader."""
    from ..dense.loader import load_pruned_diffusion_model

    return load_pruned_diffusion_model(*args, **kwargs)


def create_h3_runner_v07(*args: Any, **kwargs: Any) -> Any:
    """Delegate directly to the preserved v0.7 ComfyUI-backed MiniMaxH3Runner."""
    from ..dense.runner import MiniMaxH3Runner

    return MiniMaxH3Runner(*args, **kwargs)

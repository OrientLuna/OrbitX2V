"""Unified block-sequence protocol decoupling DiT streaming and StepCache from MiniMax-H3 specifics."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class BlockSequenceProtocol(Protocol):
    """Contract describing sequential transformer blocks for streaming, chunking, and step caching."""

    family_hint: str
    container_attrs: tuple[str, ...]
    uses_run_blocks_hook: bool

    def block_count(self) -> int:
        ...

    def all_blocks(self) -> list[torch.nn.Module]:
        ...

    def child_container_attrs(self) -> set[str]:
        ...


class MiniMaxH3BlockAdapter:
    """Adapter for MiniMax-H3 models using `blocks` / `transformer_blocks` + 5-arg `_run_blocks`."""

    family_hint = "minimax_h3"
    uses_run_blocks_hook = True

    def __init__(self, dm: torch.nn.Module, container_attr: str = "blocks") -> None:
        self.dm = dm
        self.container_attrs = (str(container_attr),)

    def block_count(self) -> int:
        return len(getattr(self.dm, self.container_attrs[0], ()))

    def all_blocks(self) -> list[torch.nn.Module]:
        return list(getattr(self.dm, self.container_attrs[0], ()))

    def child_container_attrs(self) -> set[str]:
        return {self.container_attrs[0]}


class DualStreamBlockAdapter:
    """Adapter for dual-stream + single-stream DiTs (`double_blocks` + optional `single_blocks`, e.g. HunyuanVideo/Flux)."""

    family_hint = "dual_stream_dit"
    uses_run_blocks_hook = False

    def __init__(self, dm: torch.nn.Module) -> None:
        self.dm = dm
        attrs: list[str] = ["double_blocks"]
        if getattr(dm, "single_blocks", None) is not None:
            attrs.append("single_blocks")
        self.container_attrs = tuple(attrs)

    def block_count(self) -> int:
        return len(self.all_blocks())

    def all_blocks(self) -> list[torch.nn.Module]:
        blocks: list[torch.nn.Module] = []
        for attr in self.container_attrs:
            seq = getattr(self.dm, attr, None)
            if seq is not None:
                blocks.extend(list(seq))
        return blocks

    def child_container_attrs(self) -> set[str]:
        return set(self.container_attrs)


class SingleStreamBlockAdapter:
    """Adapter for generic single-stream DiTs (`blocks`, `transformer_blocks`, `layers`, e.g. Wan2.2/LTX-2.5)."""

    family_hint = "single_stream_dit"
    uses_run_blocks_hook = False

    def __init__(self, dm: torch.nn.Module, container_attr: str) -> None:
        self.dm = dm
        self.container_attrs = (str(container_attr),)

    def block_count(self) -> int:
        return len(getattr(self.dm, self.container_attrs[0], ()))

    def all_blocks(self) -> list[torch.nn.Module]:
        return list(getattr(self.dm, self.container_attrs[0], ()))

    def child_container_attrs(self) -> set[str]:
        return {self.container_attrs[0]}


def _is_minimax_h3_run_blocks(dm: Any) -> bool:
    rb = getattr(dm, "_run_blocks", None)
    if not callable(rb):
        return False
    if callable(getattr(dm, "rope_freqs", None)) or hasattr(dm, "_orbit_step_cache_orig_run_blocks"):
        return True
    try:
        import inspect

        sig = inspect.signature(rb)
        pos = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        return has_varargs or len(pos) >= 5
    except (TypeError, ValueError):
        return getattr(dm, "blocks", None) is not None


def resolve_block_sequence_adapter(dm: Any) -> BlockSequenceProtocol:
    """Resolve the matching `BlockSequenceProtocol` adapter for `dm` without hardcoding a model class."""
    if dm is None:
        raise ValueError("resolve_block_sequence_adapter requires a non-None diffusion_model")
    if _is_minimax_h3_run_blocks(dm):
        for attr in ("blocks", "transformer_blocks"):
            if getattr(dm, attr, None) is not None:
                return MiniMaxH3BlockAdapter(dm, attr)
    if getattr(dm, "double_blocks", None) is not None:
        return DualStreamBlockAdapter(dm)
    for attr in ("blocks", "transformer_blocks", "layers"):
        if getattr(dm, attr, None) is not None:
            return SingleStreamBlockAdapter(dm, attr)
    raise ValueError(
        f"BlockSequenceProtocol requires double_blocks/blocks/transformer_blocks/layers on {type(dm).__name__}"
    )


def find_block_containers(dm: Any) -> tuple[tuple[str, ...], list[torch.nn.Module]]:
    """Return `(container_attrs, flat_blocks)` for single- or dual-stream DiT modules."""
    if dm is None:
        return (), []
    try:
        adapter = resolve_block_sequence_adapter(dm)
        return adapter.container_attrs, adapter.all_blocks()
    except ValueError:
        return (), []

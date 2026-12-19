"""Explicit runtime & model-handle ownership ports (zero ComfyUI / torch imports)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .contracts import Ownership, OwnershipError


@dataclass
class ModelHandle:
    """Wrapper binding a loaded model object to its explicit memory owner."""

    name: str
    model: Any
    ownership: Ownership
    device: str = "cpu"
    metadata: dict[str, Any] = field(default_factory=dict)
    _release_cb: Callable[["ModelHandle"], None] | None = None
    _disposed: bool = False

    @property
    def is_disposed(self) -> bool:
        return self._disposed

    def invalidate(self) -> None:
        self._disposed = True
        self.model = None

    def release(self) -> None:
        if self._disposed:
            return
        cb = self._release_cb
        self._release_cb = None
        if cb is not None:
            cb(self)
        if self.ownership != Ownership.COMFY_MANAGED:
            self.invalidate()

    def require_destructive_ownership(self) -> None:
        if self.ownership == Ownership.COMFY_MANAGED:
            raise OwnershipError(
                f"Refusing destructive disposal of COMFY_MANAGED model {self.name!r}; "
                "ComfyUI retains exclusive cache/clone/unload ownership."
            )

    def __enter__(self) -> "ModelHandle":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.release()
        return False


class Runtime(Protocol):
    """Minimal runtime port shared by ComfyRuntime and TorchRuntime."""

    ownership: Ownership

    def resolve_device(self, spec: dict[str, Any]) -> str: ...

    def resolve_dtype(self, spec: dict[str, Any]) -> str: ...

    def acquire_model(self, spec: dict[str, Any], loader: Callable[[], Any] | None = None) -> ModelHandle: ...

    def activate_model(self, handle: ModelHandle, budget_bytes: int | None = None) -> None: ...

    def release_model(self, handle: ModelHandle) -> None: ...

    def check_cancelled(self) -> None: ...

    def report_progress(self, event: dict[str, Any]) -> None: ...

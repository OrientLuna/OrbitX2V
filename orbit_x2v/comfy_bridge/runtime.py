"""ComfyRuntime adapter implementing OrbitX2V Runtime port without seizing ownership."""

from __future__ import annotations

from typing import Any, Callable

from ..core.contracts import Ownership
from ..core.ports import ModelHandle


class ComfyRuntime:
    """Thin bridge delegating residency, caching, and interrupts to ComfyUI.

    All handles created here carry ``Ownership.COMFY_MANAGED`` so core/standalone
    helpers are strictly prevented from performing destructive meta/storage disposal.
    """

    ownership: Ownership = Ownership.COMFY_MANAGED

    def __init__(self, progress_cb: Callable[[dict[str, Any]], None] | None = None) -> None:
        self._progress_cb = progress_cb

    def resolve_device(self, spec: dict[str, Any]) -> str:
        explicit = str(spec.get("device", "")).strip()
        if explicit:
            return explicit
        import comfy.model_management as mm

        return str(mm.get_torch_device())

    def resolve_dtype(self, spec: dict[str, Any]) -> str:
        return str(spec.get("dtype", "default")).strip().lower() or "default"

    def acquire_model(self, spec: dict[str, Any], loader: Callable[[], Any] | None = None) -> ModelHandle:
        if loader is None:
            raise ValueError("ComfyRuntime.acquire_model requires an explicit loader callable")
        obj = loader()
        name = str(spec.get("name") or spec.get("checkpoint") or "comfy_model")
        return ModelHandle(
            name=name,
            model=obj,
            ownership=Ownership.COMFY_MANAGED,
            device=self.resolve_device(spec),
            metadata={"spec": dict(spec)},
            _release_cb=self.release_model,
        )

    def activate_model(self, handle: ModelHandle, budget_bytes: int | None = None) -> None:
        import comfy.model_management as mm

        if handle.model is None:
            return
        kwargs = {"memory_required": int(budget_bytes)} if budget_bytes else {}
        mm.load_models_gpu([handle.model], **kwargs)

    def release_model(self, handle: ModelHandle) -> None:
        # Preserve native ComfyUI ModelPatcher cache/clone contract: never run to_empty("meta").
        del handle
        import comfy.model_management as mm

        mm.soft_empty_cache()

    def check_cancelled(self) -> None:
        import comfy.model_management as mm

        mm.throw_exception_if_processing_interrupted()

    def report_progress(self, event: dict[str, Any]) -> None:
        if self._progress_cb is not None:
            self._progress_cb(event)

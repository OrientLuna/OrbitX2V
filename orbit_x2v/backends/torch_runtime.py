"""Standalone PyTorch runtime implementation (zero ComfyUI imports)."""

from __future__ import annotations

import ctypes
import gc
import os
import sys
from pathlib import Path
from typing import Any, Callable

from ..core.contracts import Ownership
from ..core.ports import ModelHandle


def malloc_trim_if_supported() -> bool:
    """Invoke glibc malloc_trim(0) on Linux if available; never raises."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        gc.collect()
        libc = ctypes.CDLL("libc.so.6")
        fn = getattr(libc, "malloc_trim", None)
        if fn is None:
            return False
        fn(0)
        return True
    except Exception:
        return False


def dispose_owned_model(handle: ModelHandle, *, use_meta: bool = True, malloc_trim: bool = False) -> dict[str, Any]:
    """Safely release a WORKER_OWNED / STANDALONE_OWNED model.

    Strictly refuses COMFY_MANAGED handles by raising OwnershipError.
    """
    handle.require_destructive_ownership()
    model = handle.model
    meta_applied = False
    if model is not None and use_meta and hasattr(model, "to_empty"):
        try:
            model.to_empty(device="meta")
            meta_applied = True
        except Exception:
            meta_applied = False
    handle.invalidate()
    del model
    gc.collect()
    gc.collect()

    trimmed = malloc_trim_if_supported() if malloc_trim else False
    cuda_cleared = False
    if "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        if torch_mod.cuda.is_available():
            try:
                torch_mod.cuda.empty_cache()
                torch_mod.cuda.ipc_collect()
                cuda_cleared = True
            except Exception:
                pass
    return {
        "meta_applied": meta_applied,
        "malloc_trimmed": trimmed,
        "cuda_cleared": cuda_cleared,
    }


def read_host_mem_available_bytes() -> int | None:
    """Read MemAvailable from /proc/meminfo, clamped by all ancestor cgroup v2 limits."""
    avail: int | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
        except Exception:
            avail = None

    cg_root = Path("/sys/fs/cgroup")
    if cg_root.is_dir():
        dirs: list[Path] = []
        proc_cg = Path("/proc/self/cgroup")
        rel = ""
        if proc_cg.is_file():
            try:
                for line in proc_cg.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.split(":", 2)
                    if len(parts) == 3 and parts[0] == "0":
                        rel = parts[2].strip().lstrip("/")
                        break
            except Exception:
                rel = ""
        cur_dir = (cg_root / rel).resolve() if rel else cg_root
        if cg_root in cur_dir.parents or cur_dir == cg_root:
            d = cur_dir
            while True:
                dirs.append(d)
                if d == cg_root:
                    break
                d = d.parent
        else:
            dirs.append(cg_root)

        for d in dirs:
            cg_max = d / "memory.max"
            cg_cur = d / "memory.current"
            if cg_max.is_file() and cg_cur.is_file():
                try:
                    raw_max = cg_max.read_text(encoding="utf-8").strip()
                    if raw_max.isdigit():
                        lim = int(raw_max)
                        cur = int(cg_cur.read_text(encoding="utf-8").strip())
                        cg_avail = max(0, lim - cur)
                        avail = cg_avail if avail is None else min(avail, cg_avail)
                except Exception:
                    pass
    if avail is None:
        try:
            import psutil

            avail = int(psutil.virtual_memory().available)
        except Exception:
            avail = None
    return avail


def query_memory_snapshot(device_index: int = 0) -> dict[str, Any]:
    """Return host + GPU memory snapshot without double-counting UMA pools."""
    host_avail = read_host_mem_available_bytes()
    is_uma = False
    cuda_free: int | None = None
    cuda_total: int | None = None
    if "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        if torch_mod.cuda.is_available():
            try:
                free_b, total_b = torch_mod.cuda.mem_get_info(device_index)
                cuda_free, cuda_total = int(free_b), int(total_b)
            except Exception:
                pass
            try:
                from ..uma import detect_unified_memory

                is_uma, _ = detect_unified_memory(device_index)
            except Exception:
                is_uma = False

    if is_uma:
        # On UMA (e.g. DGX Spark GB10), CUDA free and MemAvailable draw from the same pool.
        effective_pool = min(x for x in (host_avail, cuda_free) if x is not None) if (host_avail is not None or cuda_free is not None) else None
    else:
        effective_pool = cuda_free

    return {
        "is_uma": is_uma,
        "host_avail_bytes": host_avail,
        "cuda_free_bytes": cuda_free,
        "cuda_total_bytes": cuda_total,
        "effective_device_pool_bytes": effective_pool,
    }


class TorchRuntime:
    """ComfyUI-free PyTorch runtime for standalone CLI and isolated workers."""

    def __init__(
        self,
        *,
        ownership: Ownership = Ownership.STANDALONE_OWNED,
        cancel_check: Callable[[], None] | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
        use_meta_on_release: bool = True,
        malloc_trim_on_release: bool = False,
    ) -> None:
        if ownership == Ownership.COMFY_MANAGED:
            raise ValueError("TorchRuntime cannot own COMFY_MANAGED models; use ComfyRuntime instead.")
        self.ownership = ownership
        self._cancel_check = cancel_check
        self._progress_cb = progress_cb
        self._use_meta_on_release = bool(use_meta_on_release)
        self._malloc_trim_on_release = bool(malloc_trim_on_release)

    def resolve_device(self, spec: dict[str, Any]) -> str:
        dev = str(spec.get("device", "")).strip()
        if dev:
            return dev
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
            return "cuda:0"
        return "cpu"

    def resolve_dtype(self, spec: dict[str, Any]) -> str:
        return str(spec.get("dtype", "bf16")).strip().lower() or "bf16"

    def acquire_model(self, spec: dict[str, Any], loader: Callable[[], Any] | None = None) -> ModelHandle:
        if loader is None:
            raise ValueError("TorchRuntime.acquire_model requires an explicit loader callable")
        obj = loader()
        name = str(spec.get("name") or spec.get("checkpoint") or "unnamed")
        device = self.resolve_device(spec)
        return ModelHandle(
            name=name,
            model=obj,
            ownership=self.ownership,
            device=device,
            metadata={"spec": dict(spec)},
            _release_cb=self.release_model,
        )

    def activate_model(self, handle: ModelHandle, budget_bytes: int | None = None) -> None:
        del budget_bytes
        if handle.model is None:
            raise RuntimeError(f"Cannot activate disposed model {handle.name!r}")
        if hasattr(handle.model, "to") and handle.device:
            handle.model.to(handle.device)

    def release_model(self, handle: ModelHandle) -> dict[str, Any]:
        return dispose_owned_model(
            handle,
            use_meta=self._use_meta_on_release,
            malloc_trim=self._malloc_trim_on_release,
        )

    def check_cancelled(self) -> None:
        if self._cancel_check is not None:
            self._cancel_check()
        cancel_file = os.environ.get("ORBIT_CANCEL_FILE", "")
        if cancel_file and Path(cancel_file).is_file():
            raise InterruptedError(f"Cancelled via {cancel_file}")

    def report_progress(self, event: dict[str, Any]) -> None:
        if self._progress_cb is not None:
            self._progress_cb(event)

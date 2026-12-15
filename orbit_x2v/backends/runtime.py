"""Backend-agnostic runtime abstractions for accelerators, host pinning, kernel dispatch, and collectives.

Provides standardized interfaces so execution components (block streamers, shared-weight pools,
attention adapters, and multi-device schedulers) avoid direct ``torch.cuda`` coupling and can cleanly
extend to ROCm/HIP, Apple MPS, Intel XPU, Huawei Ascend NPU, Vulkan, or CPU runtimes.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import mmap
import os
import threading
from abc import ABC, abstractmethod
from contextlib import nullcontext
from typing import Any, Callable

import psutil
import torch

PAGE_SIZE = mmap.PAGESIZE


def align_page_bytes(nbytes: int, alignment: int = PAGE_SIZE) -> int:
    """Round byte length up to a multiple of ``alignment`` (0 stays 0)."""
    if nbytes <= 0:
        return 0
    return ((int(nbytes) + alignment - 1) // alignment) * alignment


def _coerce_device_index(device: int | str | torch.device | None, current_fn: Callable[[], int]) -> int:
    if device is None:
        return int(current_fn())
    if isinstance(device, int):
        return int(device)
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.index is not None:
        return int(dev.index)
    return int(current_fn())


class DeviceRuntime(ABC):
    """Unified accelerator runtime interface (device context, streams, events, memory stats)."""

    backend_name: str = "cpu"
    torch_device_type: str = "cpu"
    visible_devices_env_var: str = ""
    fp8_dtype: torch.dtype | None = None
    priority: int = 0

    def supports_streams(self) -> bool:
        return False

    @abstractmethod
    def is_available(self) -> bool:
        """Return True when this runtime is active in the current process."""

    @abstractmethod
    def device_count(self) -> int:
        """Return number of visible accelerator devices."""

    def current_device(self) -> int:
        return 0

    def normalize_device(self, device: int | str | torch.device | None = None) -> torch.device:
        if device is None:
            idx = self.current_device() if self.is_available() else 0
            return torch.device(self.torch_device_type, idx) if self.torch_device_type != "cpu" else torch.device("cpu")
        if isinstance(device, int):
            return torch.device(self.torch_device_type, device)
        dev = torch.device(device) if isinstance(device, str) else device
        if dev.type == self.torch_device_type and dev.index is None and self.torch_device_type != "cpu":
            return torch.device(self.torch_device_type, self.current_device())
        return dev

    def device_context(self, device: int | str | torch.device | None = None):
        """Return a thread-local active-device context manager (handling index=None safely)."""
        return nullcontext()

    def create_stream(self, device: int | str | torch.device | None = None) -> Any:
        return None

    def current_stream(self, device: int | str | torch.device | None = None) -> Any:
        return None

    def stream_context(self, stream: Any):
        return nullcontext()

    def create_event(self, *, enable_timing: bool = False) -> Any:
        return None

    def synchronize(self, device: int | str | torch.device | None = None) -> None:
        return None

    def mem_get_info(self, device: int | str | torch.device | None = None) -> tuple[int, int]:
        vm = psutil.virtual_memory()
        return int(vm.available), int(vm.total)

    def max_memory_allocated(self, device: int | str | torch.device | None = None) -> int:
        return 0

    def max_memory_reserved(self, device: int | str | torch.device | None = None) -> int:
        return 0

    def reset_peak_memory_stats(self, device: int | str | torch.device | None = None) -> None:
        return None

    def empty_cache(self) -> None:
        return None

    def supports_device_graph(self) -> bool:
        return False


class _TorchCudaBaseRuntime(DeviceRuntime):
    """Shared implementation for CUDA and HIP/ROCm runtimes exposed via torch.cuda."""

    torch_device_type = "cuda"

    def device_count(self) -> int:
        return int(torch.cuda.device_count()) if self.is_available() else 0

    def current_device(self) -> int:
        if not self.is_available():
            return 0
        return int(torch.cuda.current_device())

    def device_context(self, device: int | str | torch.device | None = None):
        if not self.is_available():
            return nullcontext()
        dev = self.normalize_device(device)
        if dev.type != "cuda":
            return nullcontext()
        idx = _coerce_device_index(dev, torch.cuda.current_device)
        if int(torch.cuda.current_device()) != idx:
            return torch.cuda.device(torch.device("cuda", idx))
        return nullcontext()

    def create_stream(self, device: int | str | torch.device | None = None) -> Any:
        if not self.is_available():
            return None
        dev = self.normalize_device(device)
        with self.device_context(dev):
            return torch.cuda.Stream(device=dev)

    def current_stream(self, device: int | str | torch.device | None = None) -> Any:
        if not self.is_available():
            return None
        return torch.cuda.current_stream(self.normalize_device(device))

    def stream_context(self, stream: Any):
        if stream is None or not self.is_available():
            return nullcontext()
        return torch.cuda.stream(stream)

    def create_event(self, *, enable_timing: bool = False) -> Any:
        if not self.is_available():
            return None
        return torch.cuda.Event(enable_timing=enable_timing)

    def synchronize(self, device: int | str | torch.device | None = None) -> None:
        if self.is_available():
            if device is None:
                torch.cuda.synchronize()
            else:
                torch.cuda.synchronize(self.normalize_device(device))

    def mem_get_info(self, device: int | str | torch.device | None = None) -> tuple[int, int]:
        if not self.is_available():
            return super().mem_get_info(device)
        idx = _coerce_device_index(device, torch.cuda.current_device)
        free_b, total_b = torch.cuda.mem_get_info(idx)
        return int(free_b), int(total_b)

    def max_memory_allocated(self, device: int | str | torch.device | None = None) -> int:
        if not self.is_available():
            return 0
        return int(torch.cuda.max_memory_allocated(self.normalize_device(device)))

    def max_memory_reserved(self, device: int | str | torch.device | None = None) -> int:
        if not self.is_available():
            return 0
        return int(torch.cuda.max_memory_reserved(self.normalize_device(device)))

    def reset_peak_memory_stats(self, device: int | str | torch.device | None = None) -> None:
        if self.is_available():
            if device is None:
                torch.cuda.reset_peak_memory_stats()
            else:
                torch.cuda.reset_peak_memory_stats(self.normalize_device(device))

    def empty_cache(self) -> None:
        if self.is_available():
            torch.cuda.empty_cache()

    def supports_device_graph(self) -> bool:
        return self.is_available()

    def supports_streams(self) -> bool:
        return self.is_available()


class CudaDeviceRuntime(_TorchCudaBaseRuntime):
    """NVIDIA CUDA accelerator runtime."""

    backend_name = "cuda"
    visible_devices_env_var = "CUDA_VISIBLE_DEVICES"
    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    priority = 100

    def is_available(self) -> bool:
        return bool(torch.cuda.is_available() and getattr(torch.version, "hip", None) is None)


class RocmDeviceRuntime(_TorchCudaBaseRuntime):
    """AMD ROCm/HIP runtime (uses float8_e4m3fnuz on CDNA3 and HIP_VISIBLE_DEVICES)."""

    backend_name = "rocm"
    visible_devices_env_var = "HIP_VISIBLE_DEVICES"
    fp8_dtype = getattr(torch, "float8_e4m3fnuz", getattr(torch, "float8_e4m3fn", None))
    priority = 95

    def is_available(self) -> bool:
        return bool(torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None)


class MpsDeviceRuntime(DeviceRuntime):
    """Apple Metal (MPS) unified-memory accelerator runtime."""

    backend_name = "mps"
    torch_device_type = "mps"
    visible_devices_env_var = ""
    fp8_dtype = None
    priority = 80

    def is_available(self) -> bool:
        mps_mod = getattr(torch.backends, "mps", None)
        return bool(mps_mod is not None and mps_mod.is_available())

    def device_count(self) -> int:
        return 1 if self.is_available() else 0

    def synchronize(self, device: int | str | torch.device | None = None) -> None:
        if self.is_available() and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()

    def empty_cache(self) -> None:
        if self.is_available() and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()


class CpuDeviceRuntime(DeviceRuntime):
    """Host CPU fallback runtime."""

    backend_name = "cpu"
    torch_device_type = "cpu"
    visible_devices_env_var = ""
    fp8_dtype = None
    priority = 0

    def normalize_device(self, device: int | str | torch.device | None = None) -> torch.device:
        return torch.device("cpu")

    def is_available(self) -> bool:
        return True

    def device_count(self) -> int:
        return 1


class HostMemoryManager(ABC):
    """Abstract host-memory allocator / page-registration manager across accelerator backends."""

    backend_name: str = "cpu"

    @staticmethod
    def effective_host_available_bytes() -> int:
        """Return ``min(psutil.virtual_memory().available, cgroup_available_bytes)``."""
        avail = int(psutil.virtual_memory().available)
        try:
            from ..hardware import read_cgroup_available_mb

            cg_mb = read_cgroup_available_mb()
            if cg_mb is not None:
                avail = min(avail, int(float(cg_mb) * (1024**2)))
        except Exception:
            pass
        return max(0, avail)

    def can_pin(self, nbytes: int, *, headroom_bytes: int = 4 * (1024**3)) -> bool:
        return self.effective_host_available_bytes() >= (max(0, int(nbytes)) + max(0, int(headroom_bytes)))

    @abstractmethod
    def alloc_pinned(self, nbytes: int, *, pin: bool = True) -> torch.Tensor:
        """Allocate a contiguous uint8 CPU buffer (page-locked when supported and safe)."""

    def alloc(self, nbytes: int, *, pin: bool = True) -> torch.Tensor:
        """Backwards-compatible alias for ``alloc_pinned``."""
        return self.alloc_pinned(nbytes, pin=pin)

    @abstractmethod
    def register_existing(
        self,
        buf: torch.Tensor,
        *,
        pin: bool = True,
        backing: torch.Tensor | None = None,
        exact_bytes: int | None = None,
    ) -> torch.Tensor:
        """Register an existing contiguous CPU buffer for DMA when supported."""

    def pin_tensor(self, tensor: torch.Tensor, *, headroom_bytes: int = 4 * (1024**3)) -> tuple[torch.Tensor, bool]:
        """Optionally pin ``tensor`` if headroom permits; returns ``(tensor, is_pinned)``."""
        return tensor, False

    def unregister_all(self) -> int:
        return 0


class PageableHostMemoryManager(HostMemoryManager):
    """Portable non-CUDA host memory manager (ROCm/MPS/XPU/NPU/CPU fallback without cudaHostRegister)."""

    def __init__(self, backend_name: str = "cpu") -> None:
        self.backend_name = str(backend_name)

    def alloc_pinned(self, nbytes: int, *, pin: bool = True) -> torch.Tensor:
        nbytes = int(nbytes)
        if nbytes <= 0:
            return torch.empty((0,), dtype=torch.uint8)
        return torch.empty((nbytes,), dtype=torch.uint8)

    def register_existing(
        self,
        buf: torch.Tensor,
        *,
        pin: bool = True,
        backing: torch.Tensor | None = None,
        exact_bytes: int | None = None,
    ) -> torch.Tensor:
        return buf


class CudaHostMemoryManager(HostMemoryManager):
    """CUDA host memory manager with exact 4 KiB ``cudaHostRegister`` + ctypes fallback + cgroup guard."""

    backend_name = "cuda"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[tuple[int, torch.Tensor, int]] = []
        self._registered_bytes = 0

    @property
    def registered_bytes(self) -> int:
        with self._lock:
            return self._registered_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @staticmethod
    def _get_cudart() -> Any | None:
        try:
            if not torch.cuda.is_available():
                return None
            if hasattr(torch.cuda, "cudart"):
                rt = torch.cuda.cudart()
                if hasattr(rt, "cudaHostRegister") and hasattr(rt, "cudaHostUnregister"):
                    return rt
        except Exception:
            pass
        if os.name != "posix":
            return None
        try:
            lib_name = ctypes.util.find_library("cudart")
        except (OSError, TypeError, ValueError):
            lib_name = None
        for cand in ([lib_name] if lib_name else []) + ["libcudart.so", "libcudart.so.12", "libcudart.so.13"]:
            if not cand:
                continue
            try:
                rt = ctypes.CDLL(cand)
                if hasattr(rt, "cudaHostRegister") and hasattr(rt, "cudaHostUnregister"):
                    return rt
            except (OSError, TypeError, ValueError):
                continue
        return None

    @staticmethod
    def _can_register() -> bool:
        try:
            return bool(
                getattr(torch.version, "hip", None) is None
                and torch.cuda.is_available()
                and CudaHostMemoryManager._get_cudart() is not None
            )
        except Exception:
            return False

    @staticmethod
    def host_call(rt: Any, ptr: int, size: int | None = None, flags: int = 0) -> int:
        """Keep pointers full-width for ctypes and use integers for torch's pybind API."""
        try:
            fn = rt.cudaHostUnregister if size is None else rt.cudaHostRegister
            args = () if size is None else (ctypes.c_size_t(size), ctypes.c_uint(flags))
            try:
                rc = fn(ctypes.c_void_p(ptr), *args)
            except TypeError:
                rc = fn(ptr) if size is None else fn(ptr, size, flags)
            return 0 if rc is None else int(rc)
        except (AttributeError, TypeError, ValueError, OSError, RuntimeError, ctypes.ArgumentError):
            return -1

    def _register_buffer(self, view: torch.Tensor, backing: torch.Tensor, reg_bytes: int) -> bool:
        ptr = int(view.data_ptr())
        if ptr == 0 or reg_bytes <= 0:
            return False
        cudart = self._get_cudart()
        if cudart is None or not hasattr(cudart, "cudaHostRegister"):
            return False
        err = self.host_call(cudart, ptr, reg_bytes, 0)
        if err != 0:
            return False
        with self._lock:
            self._entries.append((ptr, backing, reg_bytes))
            self._registered_bytes += reg_bytes
        return True

    def alloc_pinned(self, nbytes: int, *, pin: bool = True) -> torch.Tensor:
        nbytes = int(nbytes)
        if nbytes <= 0:
            return torch.empty((0,), dtype=torch.uint8)
        aligned = align_page_bytes(nbytes, PAGE_SIZE)
        raw = torch.empty((aligned + PAGE_SIZE,), dtype=torch.uint8)
        misalign = int(raw.data_ptr()) % PAGE_SIZE
        offset = (PAGE_SIZE - misalign) if misalign else 0
        aligned_view = raw[offset : offset + aligned]
        if pin and self._can_register():
            self._register_buffer(aligned_view, raw, aligned)
        return aligned_view[:nbytes]

    def register_existing(
        self,
        buf: torch.Tensor,
        *,
        pin: bool = True,
        backing: torch.Tensor | None = None,
        exact_bytes: int | None = None,
    ) -> torch.Tensor:
        if not pin or buf.numel() == 0 or not self._can_register():
            return buf
        if buf.device.type != "cpu" or not buf.is_contiguous() or buf.is_pinned():
            return buf
        nbytes = int(buf.numel()) * int(buf.element_size())
        if exact_bytes is not None:
            reg_bytes = int(exact_bytes)
        elif nbytes % PAGE_SIZE == 0:
            reg_bytes = nbytes
        else:
            # Do not over-register past the actual tensor backing buffer length.
            return buf
        if reg_bytes <= 0 or reg_bytes > nbytes:
            return buf
        self._register_buffer(buf, backing if backing is not None else buf, reg_bytes)
        return buf

    def pin_tensor(self, tensor: torch.Tensor, *, headroom_bytes: int = 4 * (1024**3)) -> tuple[torch.Tensor, bool]:
        if not torch.cuda.is_available():
            return tensor, False
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        if not self.can_pin(nbytes, headroom_bytes=headroom_bytes):
            return tensor, False
        try:
            pinned = tensor.pin_memory()
            return pinned, bool(pinned.is_pinned())
        except Exception:
            return tensor, False

    def unregister_all(self) -> int:
        with self._lock:
            entries = self._entries
            self._entries = []
            self._registered_bytes = 0
        if not entries:
            return 0
        cudart = self._get_cudart()
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                # A failed fence does not establish that queued copies finished.
                with self._lock:
                    self._entries.extend(entries)
                    self._registered_bytes += sum(size for _, _, size in entries)
                raise
        unregistered = 0
        for ptr, backing, reg_bytes in entries:
            if self.host_call(cudart, ptr) == 0:
                unregistered += 1
            else:
                # A registered pointer still owns its storage. Retain it for retry.
                with self._lock:
                    self._entries.append((ptr, backing, reg_bytes))
                    self._registered_bytes += reg_bytes
        return unregistered


class KernelDispatcher:
    """Backend- and architecture-aware kernel registry with PyTorch reference fallbacks."""

    _registry: dict[tuple[str, str], dict[str, Any]] = {}

    @classmethod
    def register(
        cls,
        op_name: str,
        backend: str,
        fn: Callable[..., Any] | None,
        *,
        fallback: Callable[..., Any] | None = None,
        predicate: Callable[[torch.device], bool] | None = None,
    ) -> None:
        cls._registry[(op_name.strip().lower(), backend.strip().lower())] = {
            "fn": fn,
            "fallback": fallback,
            "predicate": predicate,
        }

    @staticmethod
    def _cuda_compute_capability(device: torch.device | str | int | None = None) -> tuple[int, int] | None:
        if getattr(torch.version, "hip", None) is not None or not torch.cuda.is_available():
            return None
        if device is not None and not isinstance(device, int):
            if isinstance(device, str) and device.strip().lower().split(":", 1)[0] in (
                "rocm", "hip", "mps", "xpu", "npu", "cpu",
            ):
                return None
            dev = torch.device(device) if isinstance(device, str) else device
            if dev.type != "cuda":
                return None
            idx = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
        else:
            idx = int(device) if isinstance(device, int) else int(torch.cuda.current_device())
        try:
            major, minor = torch.cuda.get_device_capability(idx)
            return (int(major), int(minor))
        except Exception:
            return None

    @classmethod
    def supports_sage_fp8(cls, device: torch.device | str | int | None = None) -> bool:
        """Return True only for NVIDIA CUDA sm89+ GPUs with Triton installed (excludes ROCm & CPU/MPS)."""
        try:
            from ..fusion_kernels import HAS_TRITON

            if not HAS_TRITON:
                return False
        except Exception:
            return False
        cc = cls._cuda_compute_capability(device)
        return cc is not None and cc >= (8, 9)

    @classmethod
    def supports_nvfp4(cls, device: torch.device | str | int | None = None) -> bool:
        """Return True only for NVIDIA Blackwell (SM 10.0+) GPUs with comfy-kitchen NVFP4 layout installed."""
        cc = cls._cuda_compute_capability(device)
        if cc is None or cc < (10, 0):
            return False
        try:
            from comfy_kitchen.tensor import QuantizedTensor  # noqa: F401
            from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout  # noqa: F401

            return True
        except Exception:
            return False

    @classmethod
    def detect_backend_for_device(cls, device: torch.device | str | int | None = None) -> str:
        if isinstance(device, str):
            low = device.strip().lower()
            prefix = low.split(":", 1)[0]
            if prefix == "hip":
                return "rocm"
            if prefix == "cuda":
                return "rocm" if getattr(torch.version, "hip", None) is not None else "cuda"
            if prefix in _DEVICE_RUNTIMES or prefix in ("rocm", "mps", "xpu", "npu", "mlu", "musa", "cpu"):
                return prefix
            raise KeyError(f"Unknown accelerator backend in device specification: {device!r}")
        if isinstance(device, torch.device):
            dev = device
        elif isinstance(device, int):
            return get_device_runtime("auto").backend_name
        else:
            return get_device_runtime("auto").backend_name

        if dev.type == "cuda":
            return "rocm" if getattr(torch.version, "hip", None) is not None else "cuda"
        return str(dev.type)

    @classmethod
    def supports_kernel(cls, op_name: str, device: torch.device | str | int | None = None) -> bool:
        op = op_name.strip().lower()
        backend = cls.detect_backend_for_device(device)
        if op == "sage_fp8_attention":
            return backend == "cuda" and cls.supports_sage_fp8(device)
        if op == "nvfp4_linear":
            return backend == "cuda" and cls.supports_nvfp4(device)
        entry = cls._registry.get((op, backend))
        if entry is None:
            return False
        pred = entry.get("predicate")
        if pred is not None:
            dev = get_device_runtime(backend).normalize_device(device)
            return bool(pred(dev))
        return entry.get("fn") is not None

    @classmethod
    def select_kernel(
        cls,
        op_name: str,
        device: torch.device | str | int | None = None,
        *,
        default_fallback: Callable[..., Any] | None = None,
    ) -> Callable[..., Any] | None:
        op = op_name.strip().lower()
        backend = cls.detect_backend_for_device(device)
        entry = cls._registry.get((op, backend))
        if entry is not None and cls.supports_kernel(op, device):
            if entry.get("fn") is not None:
                return entry["fn"]
        if entry is not None and entry.get("fallback") is not None:
            return entry["fallback"]
        fb_entry = cls._registry.get((op, "cpu"))
        if fb_entry is not None:
            fn = fb_entry.get("fn") or fb_entry.get("fallback")
            if fn is not None:
                return fn
        return default_fallback


class CommBackend:
    """Distributed collective backend negotiation across accelerator vendors."""

    _BACKEND_MAP = {
        "cuda": "nccl",
        "rocm": "nccl",
        "hip": "nccl",
        "npu": "hccl",
        "ascend": "hccl",
        "xpu": "xccl",
        "mlu": "cncl",
        "musa": "mccl",
        "mps": "gloo",
        "cpu": "gloo",
    }

    @classmethod
    def resolve_dist_backend(cls, accelerator_backend: str) -> str:
        return cls._BACKEND_MAP.get(accelerator_backend.strip().lower(), "gloo")

    @classmethod
    def can_p2p(cls, dev_a: int, dev_b: int, *, accelerator_backend: str = "auto") -> bool:
        if int(dev_a) == int(dev_b):
            return True
        rt = get_device_runtime(accelerator_backend)
        if rt.backend_name in ("cuda", "rocm") and rt.is_available():
            try:
                return bool(torch.cuda.can_device_access_peer(int(dev_a), int(dev_b)))
            except Exception:
                return False
        return False


_DEVICE_RUNTIMES: dict[str, DeviceRuntime] = {}
_HOST_MANAGERS: dict[str, HostMemoryManager] = {}


def register_device_runtime(runtime: DeviceRuntime) -> None:
    key = runtime.backend_name.strip().lower()
    if not key:
        raise ValueError("DeviceRuntime.backend_name must be non-empty")
    _DEVICE_RUNTIMES[key] = runtime


def list_device_runtimes() -> list[str]:
    return sorted(_DEVICE_RUNTIMES.keys())


def register_host_memory_manager(manager: HostMemoryManager) -> None:
    key = manager.backend_name.strip().lower()
    if not key:
        raise ValueError("HostMemoryManager.backend_name must be non-empty")
    _HOST_MANAGERS[key] = manager


def _ensure_backend_plugins() -> None:
    from ..plugins.discovery import ensure_plugins_discovered

    ensure_plugins_discovered()


def get_device_runtime(backend_or_device: int | str | torch.device | None = None) -> DeviceRuntime:
    """Resolve active or named DeviceRuntime ('auto', 'cuda:1', 'rocm:0', 'mps', 'cpu', int, or torch.device)."""
    _ensure_backend_plugins()
    if backend_or_device is None or (isinstance(backend_or_device, str) and backend_or_device.strip().lower() == "auto"):
        ordered = sorted(_DEVICE_RUNTIMES.values(), key=lambda r: (-int(r.priority), r.backend_name))
        for rt in ordered:
            if rt.is_available():
                return rt
        return CpuDeviceRuntime()

    key = KernelDispatcher.detect_backend_for_device(backend_or_device)
    rt = _DEVICE_RUNTIMES.get(key)
    if rt is None:
        raise KeyError(f"Unknown device runtime {backend_or_device!r}; registered: {list_device_runtimes()}")
    return rt


def get_host_memory_manager(backend_or_device: str | torch.device | None = None) -> HostMemoryManager:
    """Resolve the HostMemoryManager matching a device or backend."""
    _ensure_backend_plugins()
    rt = get_device_runtime(backend_or_device)
    mgr = _HOST_MANAGERS.get(rt.backend_name)
    if mgr is not None:
        return mgr
    return PageableHostMemoryManager(rt.backend_name)


for _rt in (CudaDeviceRuntime(), RocmDeviceRuntime(), MpsDeviceRuntime(), CpuDeviceRuntime()):
    register_device_runtime(_rt)

for _hm in (
    CudaHostMemoryManager(),
    PageableHostMemoryManager("rocm"),
    PageableHostMemoryManager("mps"),
    PageableHostMemoryManager("cpu"),
):
    register_host_memory_manager(_hm)


def _init_builtin_kernels() -> None:
    def _sdpa_fallback(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        # Match triton_sage_fp8_full_attn [B, S, H, D] layout by transposing S <-> H around SDPA [B, H, S, D].
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        out = torch.nn.functional.scaled_dot_product_attention(qt, kt, vt, **kwargs)
        return out.transpose(1, 2).contiguous()

    KernelDispatcher.register("sage_fp8_attention", "cpu", None, fallback=_sdpa_fallback)
    KernelDispatcher.register("sage_fp8_attention", "rocm", None, fallback=_sdpa_fallback)
    KernelDispatcher.register("sage_fp8_attention", "mps", None, fallback=_sdpa_fallback)
    KernelDispatcher.register(
        "sage_fp8_attention",
        "cuda",
        lambda *args, **kwargs: __import__("orbit_x2v.fusion_kernels", fromlist=["triton_sage_fp8_full_attn"]).triton_sage_fp8_full_attn(*args, **kwargs),
        fallback=_sdpa_fallback,
        predicate=lambda dev: KernelDispatcher.supports_sage_fp8(dev),
    )

    def _nvfp4_linear_dispatch(*args: Any, **kwargs: Any) -> torch.Tensor:
        from ..kernels_nvfp4 import nvfp4_linear

        return nvfp4_linear(*args, **kwargs)

    for be_name in ("cpu", "rocm", "mps"):
        KernelDispatcher.register("nvfp4_linear", be_name, _nvfp4_linear_dispatch, fallback=_nvfp4_linear_dispatch)
    KernelDispatcher.register(
        "nvfp4_linear",
        "cuda",
        _nvfp4_linear_dispatch,
        fallback=_nvfp4_linear_dispatch,
        predicate=lambda dev: KernelDispatcher.supports_nvfp4(dev),
    )


_init_builtin_kernels()

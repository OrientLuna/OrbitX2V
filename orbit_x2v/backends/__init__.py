"""Backend plugin registry for OrbitX2V execution engines."""

from __future__ import annotations

from typing import Type

from .base import (
    BackendCapabilities,
    ExecutionBackend,
    ParallelTopology,
    RuntimeParadigm,
    SharedWeightWorkerPool,
    UMARuntimePolicy,
    detect_unified_memory,
    recommend_topology,
    recommend_topology_from_snapshot,
    resolve_runtime_policy,
)
from .comfy_kitchen_backend import ComfyKitchenBackend
from .runtime import (
    CommBackend,
    CpuDeviceRuntime,
    CudaDeviceRuntime,
    CudaHostMemoryManager,
    DeviceRuntime,
    HostMemoryManager,
    KernelDispatcher,
    MpsDeviceRuntime,
    PageableHostMemoryManager,
    RocmDeviceRuntime,
    get_device_runtime,
    get_host_memory_manager,
    list_device_runtimes,
    register_device_runtime,
    register_host_memory_manager,
)

_BACKENDS: dict[str, Type[ExecutionBackend]] = {}


def register_backend(name: str, cls: Type[ExecutionBackend]) -> None:
    _BACKENDS[name.strip().lower()] = cls


def get_backend(name: str) -> ExecutionBackend:
    key = name.strip().lower()
    if key not in _BACKENDS:
        raise KeyError(f"Unknown ExecutionBackend {name!r}; registered: {sorted(_BACKENDS)}")
    return _BACKENDS[key]()


def list_backends() -> dict[str, BackendCapabilities]:
    return {k: cls.capabilities for k, cls in sorted(_BACKENDS.items())}


register_backend("comfy_kitchen", ComfyKitchenBackend)

__all__ = [
    "BackendCapabilities",
    "ExecutionBackend",
    "ParallelTopology",
    "RuntimeParadigm",
    "SharedWeightWorkerPool",
    "UMARuntimePolicy",
    "detect_unified_memory",
    "recommend_topology",
    "recommend_topology_from_snapshot",
    "resolve_runtime_policy",
    "ComfyKitchenBackend",
    "CommBackend",
    "CpuDeviceRuntime",
    "CudaDeviceRuntime",
    "CudaHostMemoryManager",
    "DeviceRuntime",
    "HostMemoryManager",
    "KernelDispatcher",
    "MpsDeviceRuntime",
    "PageableHostMemoryManager",
    "RocmDeviceRuntime",
    "get_device_runtime",
    "get_host_memory_manager",
    "list_device_runtimes",
    "register_backend",
    "register_device_runtime",
    "register_host_memory_manager",
    "get_backend",
    "list_backends",
]

"""Vendor-agnostic hardware probe plugins and multi-accelerator topology classification."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import psutil
import torch

HardwareTopologyKind = Literal[
    "cpu_only",
    "single_discrete",
    "single_uma",
    "multi_homogeneous",
    "multi_heterogeneous",
]


@dataclass(frozen=True)
class AcceleratorDevice:
    """Vendor-agnostic hardware descriptor for a compute accelerator."""

    vendor: str
    backend: str
    index: int
    name: str
    vram_total_gib: float
    vram_free_gib: float | None = None
    is_unified_memory: bool = False
    arch_version: tuple[int, int] = (0, 0)
    fp8_supported: bool = False
    bf16_supported: bool = True
    nvfp4_supported: bool = False
    sm_count: int = 0
    relative_perf_score: float = 1.0
    interconnect: str = "pcie"
    h2d_gbps: float | None = None
    torch_device_type: str = "cuda"
    fp8_dtype: str | None = None
    visible_devices_env_var: str = "CUDA_VISIBLE_DEVICES"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HostMemorySnapshot:
    """Host RAM, cgroup v2 headroom, and logical CPU telemetry."""

    ram_total_gib: float
    ram_available_gib: float
    cgroup_available_gib: float | None = None
    effective_available_gib: float = 0.0
    cpu_count_logical: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HardwareSnapshot:
    """Unified multi-accelerator hardware snapshot produced by an AcceleratorProbePlugin."""

    backend: str
    vendor: str
    topology_kind: HardwareTopologyKind
    devices: tuple[AcceleratorDevice, ...]
    host: HostMemorySnapshot
    p2p_matrix: tuple[tuple[bool, ...], ...] | None = None
    heterogeneity_reason: str = ""
    probe_plugin: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_host_memory() -> HostMemorySnapshot:
    """Read host RAM, logical CPU count, and effective cgroup v2 available memory."""
    from ..hardware import read_cgroup_available_mb

    vm = psutil.virtual_memory()
    ram_total_gib = round(vm.total / (1024.0**3), 3)
    ram_avail_gib = round(vm.available / (1024.0**3), 3)
    cg_avail_mb = read_cgroup_available_mb()
    cg_avail_gib = round(cg_avail_mb / 1024.0, 3) if cg_avail_mb is not None else None
    effective_gib = min(ram_avail_gib, cg_avail_gib) if cg_avail_gib is not None else ram_avail_gib
    return HostMemorySnapshot(
        ram_total_gib=ram_total_gib,
        ram_available_gib=ram_avail_gib,
        cgroup_available_gib=cg_avail_gib,
        effective_available_gib=round(max(0.0, effective_gib), 3),
        cpu_count_logical=max(1, int(os.cpu_count() or 1)),
    )


def estimate_cuda_relative_perf(
    arch_version: tuple[int, int],
    sm_count: int,
    is_unified_memory: bool = False,
) -> float:
    """Purely analytical compute/bandwidth proxy from SM architecture and SM count (no product-name rules)."""
    major, minor = int(arch_version[0]), int(arch_version[1])
    if (major, minor) >= (12, 0):
        weight = 0.70 if is_unified_memory else 1.45
    elif (major, minor) >= (10, 0):
        weight = 1.50
    elif (major, minor) >= (9, 0):
        weight = 1.40
    elif (major, minor) >= (8, 9):
        weight = 1.25
    elif (major, minor) >= (8, 0):
        weight = 1.00
    elif (major, minor) >= (7, 5):
        weight = 0.60
    else:
        weight = 0.40
    return round(weight * (max(1, int(sm_count)) / 68.0), 3)


def classify_hardware_topology(devices: Sequence[AcceleratorDevice]) -> tuple[HardwareTopologyKind, str]:
    """Classify accelerator devices into single/multi homogeneous vs heterogeneous topologies."""
    active = [d for d in devices if d.backend != "cpu"]
    if not active:
        return "cpu_only", "No accelerator devices detected"
    if len(active) == 1:
        if active[0].is_unified_memory:
            return "single_uma", "Single unified-memory accelerator"
        return "single_discrete", "Single discrete accelerator"

    vrams = [max(0.0, float(d.vram_total_gib)) for d in active]
    max_vram = max(vrams)
    min_vram = min(vrams)
    vram_ratio = (min_vram / max_vram) if max_vram > 0.0 else 1.0

    archs = {tuple(d.arch_version) for d in active}
    uma_flags = {bool(d.is_unified_memory) for d in active}
    perfs = [max(1e-6, float(d.relative_perf_score)) for d in active]
    perf_ratio = min(perfs) / max(perfs)

    reasons: list[str] = []
    if vram_ratio < 0.85:
        reasons.append(f"VRAM asymmetry ({min_vram:.1f} vs {max_vram:.1f} GiB, ratio={vram_ratio:.2f})")
    if len(archs) > 1:
        reasons.append(f"architecture mismatch ({sorted(archs)})")
    if len(uma_flags) > 1:
        reasons.append("mixed unified/discrete memory pools")
    if perf_ratio < 0.78:
        reasons.append(f"compute asymmetry (relative_perf ratio={perf_ratio:.2f})")

    if reasons:
        return "multi_heterogeneous", "; ".join(reasons)
    return "multi_homogeneous", f"{len(active)} homogeneous accelerators"


class AcceleratorProbePlugin(ABC):
    """Plugin interface for detecting local compute accelerators across hardware ecosystems."""

    name: str = ""
    vendor: str = "generic"
    backend: str = "cpu"
    priority: int = 50

    @abstractmethod
    def is_available(self) -> bool:
        """Return True when this hardware ecosystem runtime is available on the current host."""

    @abstractmethod
    def probe(
        self,
        *,
        measure_bandwidth: bool = False,
        device_indices: Sequence[int] | None = None,
    ) -> HardwareSnapshot:
        """Probe available devices and return a unified HardwareSnapshot."""


class CudaProbePlugin(AcceleratorProbePlugin):
    """NVIDIA CUDA probe plugin supporting single/multi discrete GPUs and unified-memory APUs."""

    name = "cuda"
    vendor = "nvidia"
    backend = "cuda"
    priority = 100

    def is_available(self) -> bool:
        return bool(torch.cuda.is_available() and getattr(torch.version, "hip", None) is None)

    def probe(
        self,
        *,
        measure_bandwidth: bool = False,
        device_indices: Sequence[int] | None = None,
    ) -> HardwareSnapshot:
        from ..hardware import probe_h2d_bandwidth
        from ..uma import classify_uma_hardware

        host = probe_host_memory()
        count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        if device_indices is None:
            indices = list(range(count))
        else:
            indices = [int(i) for i in device_indices if 0 <= int(i) < count]

        devices: list[AcceleratorDevice] = []
        for idx in indices:
            props = torch.cuda.get_device_properties(idx)
            cc = (int(props.major), int(props.minor))
            total_bytes = int(props.total_memory)
            is_int = bool(getattr(props, "integrated", getattr(props, "is_integrated", False)))
            is_uma, uma_reason = classify_uma_hardware(
                gpu_name=str(props.name),
                is_integrated=is_int,
                gpu_total_bytes=total_bytes,
                host_total_bytes=int(host.ram_total_gib * (1024.0**3)),
                sm_major=cc[0],
                sm_minor=cc[1],
            )
            free_gib: float | None = None
            try:
                free_b, _ = torch.cuda.mem_get_info(idx)
                free_gib = round(float(free_b) / (1024.0**3), 3)
            except Exception:
                free_gib = None

            sm_count = int(getattr(props, "multi_processor_count", 0))
            bw_gbps: float | None = None
            if measure_bandwidth and not is_uma:
                try:
                    bw_gbps = round(float(probe_h2d_bandwidth(idx)), 2)
                except Exception:
                    bw_gbps = None

            perf = estimate_cuda_relative_perf(cc, sm_count, is_unified_memory=is_uma)
            devices.append(
                AcceleratorDevice(
                    vendor="nvidia",
                    backend="cuda",
                    index=idx,
                    name=str(props.name),
                    vram_total_gib=round(total_bytes / (1024.0**3), 3),
                    vram_free_gib=free_gib,
                    is_unified_memory=is_uma,
                    arch_version=cc,
                    fp8_supported=(cc >= (8, 9)),
                    bf16_supported=(cc >= (8, 0)),
                    nvfp4_supported=(cc >= (10, 0)),
                    sm_count=sm_count,
                    relative_perf_score=perf,
                    interconnect="unified" if is_uma else "pcie",
                    h2d_gbps=bw_gbps,
                    torch_device_type="cuda",
                    fp8_dtype="float8_e4m3fn" if (cc >= (8, 9)) else None,
                    visible_devices_env_var="CUDA_VISIBLE_DEVICES",
                    extra={"uma_reason": uma_reason, "is_integrated": is_int},
                )
            )

        p2p_matrix: tuple[tuple[bool, ...], ...] | None = None
        if len(devices) >= 2:
            rows: list[tuple[bool, ...]] = []
            for d_i in devices:
                row: list[bool] = []
                for d_j in devices:
                    if d_i.index == d_j.index:
                        row.append(True)
                    else:
                        try:
                            can_peer = bool(torch.cuda.can_device_access_peer(d_i.index, d_j.index))
                        except Exception:
                            can_peer = False
                        row.append(can_peer)
                rows.append(tuple(row))
            p2p_matrix = tuple(rows)
            devices = [
                AcceleratorDevice(
                    **{
                        **d.to_dict(),
                        "interconnect": (
                            "nvlink_or_p2p"
                            if (not d.is_unified_memory and any(p2p_matrix[idx][j] for j in range(len(devices)) if j != idx))
                            else d.interconnect
                        ),
                    }
                )
                for idx, d in enumerate(devices)
            ]

        topo_kind, topo_reason = classify_hardware_topology(devices)
        return HardwareSnapshot(
            backend="cuda",
            vendor="nvidia",
            topology_kind=topo_kind,
            devices=tuple(devices),
            host=host,
            p2p_matrix=p2p_matrix,
            heterogeneity_reason=topo_reason,
            probe_plugin=self.name,
        )


class RocmProbePlugin(AcceleratorProbePlugin):
    """AMD ROCm/HIP probe plugin using HIP-compatible torch.cuda device properties."""

    name = "rocm"
    vendor = "amd"
    backend = "rocm"
    priority = 95

    def is_available(self) -> bool:
        return bool(torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None)

    def probe(
        self,
        *,
        measure_bandwidth: bool = False,
        device_indices: Sequence[int] | None = None,
    ) -> HardwareSnapshot:
        host = probe_host_memory()
        count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        indices = list(range(count)) if device_indices is None else [int(i) for i in device_indices if 0 <= int(i) < count]

        devices: list[AcceleratorDevice] = []
        for idx in indices:
            props = torch.cuda.get_device_properties(idx)
            arch = (int(getattr(props, "major", 0)), int(getattr(props, "minor", 0)))
            cu_count = int(getattr(props, "multi_processor_count", 0))
            total_gib = round(float(props.total_memory) / (1024.0**3), 3)
            free_gib: float | None = None
            try:
                free_b, _ = torch.cuda.mem_get_info(idx)
                free_gib = round(float(free_b) / (1024.0**3), 3)
            except Exception:
                free_gib = None

            is_uma = bool(getattr(props, "integrated", getattr(props, "is_integrated", False)))
            perf = round(max(0.25, cu_count / 64.0), 3)
            # CDNA3 (gfx94x -> e4m3fnuz), CDNA3+/MI350 (gfx95x) & RDNA4+ (gfx12xx) use OCP e4m3fn; RDNA3 (gfx11xx) lacks FP8.
            fp8_ok = arch in ((9, 4), (9, 5)) or arch >= (12, 0)
            fp8_dtype = ("float8_e4m3fnuz" if arch == (9, 4) else "float8_e4m3fn") if fp8_ok else None
            devices.append(
                AcceleratorDevice(
                    vendor="amd",
                    backend="rocm",
                    index=idx,
                    name=str(props.name),
                    vram_total_gib=total_gib,
                    vram_free_gib=free_gib,
                    is_unified_memory=is_uma,
                    arch_version=arch,
                    fp8_supported=fp8_ok,
                    bf16_supported=True,
                    nvfp4_supported=False,
                    sm_count=cu_count,
                    relative_perf_score=perf,
                    interconnect="unified" if is_uma else "pcie",
                    h2d_gbps=None,
                    torch_device_type="cuda",
                    fp8_dtype=fp8_dtype,
                    visible_devices_env_var="HIP_VISIBLE_DEVICES",
                    extra={"hip_version": str(getattr(torch.version, "hip", ""))},
                )
            )

        p2p_matrix: tuple[tuple[bool, ...], ...] | None = None
        if len(devices) >= 2:
            rows: list[tuple[bool, ...]] = []
            for d_i in devices:
                row: list[bool] = []
                for d_j in devices:
                    if d_i.index == d_j.index:
                        row.append(True)
                    else:
                        try:
                            can_peer = bool(torch.cuda.can_device_access_peer(d_i.index, d_j.index))
                        except Exception:
                            can_peer = False
                        row.append(can_peer)
                rows.append(tuple(row))
            p2p_matrix = tuple(rows)
            devices = [
                AcceleratorDevice(
                    **{
                        **d.to_dict(),
                        "interconnect": (
                            "xgmi"
                            if (not d.is_unified_memory and any(p2p_matrix[idx][j] for j in range(len(devices)) if j != idx))
                            else d.interconnect
                        ),
                    }
                )
                for idx, d in enumerate(devices)
            ]

        topo_kind, topo_reason = classify_hardware_topology(devices)
        return HardwareSnapshot(
            backend="rocm",
            vendor="amd",
            topology_kind=topo_kind,
            devices=tuple(devices),
            host=host,
            p2p_matrix=p2p_matrix,
            heterogeneity_reason=topo_reason,
            probe_plugin=self.name,
        )


class MpsProbePlugin(AcceleratorProbePlugin):
    """Apple Metal (MPS) unified-memory probe plugin."""

    name = "mps"
    vendor = "apple"
    backend = "mps"
    priority = 80

    def is_available(self) -> bool:
        mps_mod = getattr(torch.backends, "mps", None)
        return bool(mps_mod is not None and mps_mod.is_available())

    def probe(
        self,
        *,
        measure_bandwidth: bool = False,
        device_indices: Sequence[int] | None = None,
    ) -> HardwareSnapshot:
        host = probe_host_memory()
        dev = AcceleratorDevice(
            vendor="apple",
            backend="mps",
            index=0,
            name="Unified Metal GPU",
            vram_total_gib=host.ram_total_gib,
            vram_free_gib=host.effective_available_gib,
            is_unified_memory=True,
            arch_version=(1, 0),
            fp8_supported=False,
            bf16_supported=True,
            nvfp4_supported=False,
            sm_count=0,
            relative_perf_score=0.5,
            interconnect="unified",
            h2d_gbps=None,
            torch_device_type="mps",
            fp8_dtype=None,
            visible_devices_env_var="",
        )
        topo_kind, topo_reason = classify_hardware_topology([dev])
        return HardwareSnapshot(
            backend="mps",
            vendor="apple",
            topology_kind=topo_kind,
            devices=(dev,),
            host=host,
            p2p_matrix=None,
            heterogeneity_reason=topo_reason,
            probe_plugin=self.name,
        )


class CpuFallbackProbePlugin(AcceleratorProbePlugin):
    """Fallback CPU probe plugin when no GPU/NPU ecosystem runtime is active."""

    name = "cpu"
    vendor = "generic"
    backend = "cpu"
    priority = 0

    def is_available(self) -> bool:
        return True

    def probe(
        self,
        *,
        measure_bandwidth: bool = False,
        device_indices: Sequence[int] | None = None,
    ) -> HardwareSnapshot:
        host = probe_host_memory()
        return HardwareSnapshot(
            backend="cpu",
            vendor="generic",
            topology_kind="cpu_only",
            devices=(),
            host=host,
            p2p_matrix=None,
            heterogeneity_reason="No accelerator runtime available",
            probe_plugin=self.name,
        )


_ACCELERATOR_PROBES: dict[str, AcceleratorProbePlugin] = {}


def register_accelerator_probe(plugin: AcceleratorProbePlugin) -> None:
    """Register or replace an AcceleratorProbePlugin by its lowercase name."""
    key = plugin.name.strip().lower()
    if not key:
        raise ValueError("AcceleratorProbePlugin.name must be non-empty")
    _ACCELERATOR_PROBES[key] = plugin


def unregister_accelerator_probe(name: str) -> bool:
    """Unregister a probe plugin by name. Returns True if removed."""
    return _ACCELERATOR_PROBES.pop(name.strip().lower(), None) is not None


def list_accelerator_probes() -> list[str]:
    """List registered probe plugin names ordered by descending priority."""
    from .discovery import ensure_plugins_discovered

    ensure_plugins_discovered()
    ordered = sorted(_ACCELERATOR_PROBES.values(), key=lambda p: (-int(p.priority), p.name))
    return [p.name for p in ordered]


def probe_hardware(
    *,
    preferred_backend: str | None = None,
    measure_bandwidth: bool = False,
    device_indices: Sequence[int] | None = None,
) -> HardwareSnapshot:
    """Detect active hardware using registered AcceleratorProbePlugin implementations."""
    from .discovery import ensure_plugins_discovered

    ensure_plugins_discovered()
    if preferred_backend is not None and preferred_backend.strip().lower() != "auto":
        key = preferred_backend.strip().lower()
        plugin = _ACCELERATOR_PROBES.get(key)
        if plugin is None:
            raise KeyError(f"Unknown hardware probe plugin {preferred_backend!r}; registered: {list_accelerator_probes()}")
        if not plugin.is_available():
            raise RuntimeError(f"Requested hardware backend {preferred_backend!r} is not available on this host")
        return plugin.probe(measure_bandwidth=measure_bandwidth, device_indices=device_indices)

    ordered = sorted(_ACCELERATOR_PROBES.values(), key=lambda p: (-int(p.priority), p.name))
    for plugin in ordered:
        try:
            if plugin.is_available():
                return plugin.probe(measure_bandwidth=measure_bandwidth, device_indices=device_indices)
        except Exception:
            continue
    return CpuFallbackProbePlugin().probe(measure_bandwidth=measure_bandwidth, device_indices=device_indices)


for _builtin_probe in (
    CudaProbePlugin(),
    RocmProbePlugin(),
    MpsProbePlugin(),
    CpuFallbackProbePlugin(),
):
    register_accelerator_probe(_builtin_probe)

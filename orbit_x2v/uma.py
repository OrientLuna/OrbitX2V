"""Unified Memory Architecture (UMA) hardware detection & execution policy across shared-memory systems."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

import psutil

if TYPE_CHECKING:
    import torch

RuntimeParadigm = Literal["discrete_offload", "uma_resident", "uma_staged_resident"]

_UMA_NAME_HINTS = (
    "gb10",
    "dgx spark",
    "grace hopper",
    "gh200",
    "jetson",
    "tegra",
    "orin",
    "thor",
    "mi300a",
    "strix halo",
    "ryzen ai max",
    "apple",
)

_UMA_PATCHED_DEVICES: dict[int, float] = {}


@dataclass(frozen=True)
class UMARuntimePolicy:
    """Execution policy distinguishing UMA shared-bus devices from discrete PCIe GPUs."""

    paradigm: RuntimeParadigm
    is_unified_memory: bool
    offload: bool
    keep_gpu_blocks: int | str
    enable_expert_swap: bool
    enable_draft_offload: bool
    pin_memory: bool
    sequence_chunked_mlp: bool
    tiled_vae: bool
    memory_pool_headroom_gib: float = 4.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_uma_hardware(
    *,
    gpu_name: str,
    is_integrated: bool,
    gpu_total_bytes: int,
    host_total_bytes: int,
    sm_major: int = 0,
    sm_minor: int = 0,
) -> tuple[bool, str]:
    """Pure classification logic for UMA vs discrete GPU without misclassifying 64G-96G discrete cards."""
    del host_total_bytes
    name_l = gpu_name.lower()
    if is_integrated:
        return True, f"Accelerator device {gpu_name!r} reports is_integrated=1"
    if any(tok in name_l for tok in _UMA_NAME_HINTS):
        return True, f"UMA SoC/APU signature matched in device name {gpu_name!r} (SM_{sm_major}{sm_minor})"
    return False, f"Discrete GPU topology ({gpu_name!r}, {gpu_total_bytes / 1024**3:.1f} GiB VRAM)"


def _resolve_cuda_index(device: Any) -> int:
    import torch

    if device is None:
        return int(torch.cuda.current_device())
    if isinstance(device, int):
        return int(device)
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.index is not None:
        return int(dev.index)
    return int(torch.cuda.current_device())


def detect_unified_memory(device: torch.device | int = 0) -> tuple[bool, dict[str, Any]]:
    """Probe accelerator properties and host VM to detect Unified Memory Architecture (UMA)."""
    vm = psutil.virtual_memory()
    try:
        import torch
    except ImportError:
        return False, {
            "cuda_available": False,
            "is_uma": False,
            "host_total_gib": round(vm.total / (1024.0**3), 3),
            "host_available_gib": round(vm.available / (1024.0**3), 3),
            "reason": "PyTorch is not installed",
        }
    if not torch.cuda.is_available():
        return False, {
            "cuda_available": False,
            "is_uma": False,
            "host_total_gib": round(vm.total / (1024.0**3), 3),
            "host_available_gib": round(vm.available / (1024.0**3), 3),
            "reason": "CUDA unavailable",
        }

    idx = _resolve_cuda_index(device)
    props = torch.cuda.get_device_properties(idx)
    is_int = bool(getattr(props, "integrated", getattr(props, "is_integrated", False)))
    is_uma, reason = classify_uma_hardware(
        gpu_name=props.name,
        is_integrated=is_int,
        gpu_total_bytes=int(props.total_memory),
        host_total_bytes=int(vm.total),
        sm_major=int(props.major),
        sm_minor=int(props.minor),
    )
    info = {
        "cuda_available": True,
        "device_index": idx,
        "gpu_name": props.name,
        "compute_capability": [int(props.major), int(props.minor)],
        "is_integrated": is_int,
        "gpu_total_gib": round(props.total_memory / (1024.0**3), 3),
        "host_total_gib": round(vm.total / (1024.0**3), 3),
        "host_available_gib": round(vm.available / (1024.0**3), 3),
        "is_uma": is_uma,
        "reason": reason,
    }
    return is_uma, info


def resolve_runtime_policy(
    device: torch.device | int = 0,
    *,
    override_paradigm: str | None = None,
    uma_headroom_gib: float = 4.0,
) -> UMARuntimePolicy:
    """Resolve ``uma_resident``, ``uma_staged_resident``, or ``discrete_offload`` runtime policy."""
    if override_paradigm is not None:
        key = override_paradigm.strip().lower()
        if key not in ("discrete_offload", "uma_resident", "uma_staged_resident", "uma_staged_moe"):
            raise ValueError(f"Unknown runtime paradigm: {override_paradigm!r}")
        if key == "uma_resident":
            return UMARuntimePolicy(
                paradigm="uma_resident",
                is_unified_memory=True,
                offload=False,
                keep_gpu_blocks="all",
                enable_expert_swap=False,
                enable_draft_offload=False,
                pin_memory=False,
                sequence_chunked_mlp=False,
                tiled_vae=False,
                memory_pool_headroom_gib=float(uma_headroom_gib),
                reason="Explicit uma_resident override",
            )
        if key in ("uma_staged_resident", "uma_staged_moe"):
            return UMARuntimePolicy(
                paradigm=key,
                is_unified_memory=True,
                offload=True,
                keep_gpu_blocks="auto",
                enable_expert_swap=True,
                enable_draft_offload=False,
                pin_memory=False,
                sequence_chunked_mlp=True,
                tiled_vae=True,
                memory_pool_headroom_gib=float(uma_headroom_gib),
                reason=f"Explicit {key} override",
            )
        return UMARuntimePolicy(
            paradigm="discrete_offload",
            is_unified_memory=False,
            offload=True,
            keep_gpu_blocks="auto",
            enable_expert_swap=True,
            enable_draft_offload=True,
            pin_memory=True,
            sequence_chunked_mlp=True,
            tiled_vae=True,
            memory_pool_headroom_gib=1.25,
            reason="Explicit discrete_offload override",
        )

    is_uma, info = detect_unified_memory(device)
    if is_uma:
        pool_gib = float(info.get("gpu_total_gib") or info.get("host_total_gib") or 0.0)
        cg_gib: float | None = None
        try:
            from .hardware import read_cgroup_available_mb

            cg_mb = read_cgroup_available_mb()
            if cg_mb is not None:
                cg_gib = float(cg_mb) / 1024.0
        except Exception:
            cg_gib = None
        eff_pool_gib = min(pool_gib, cg_gib) if (pool_gib > 0.0 and cg_gib is not None) else (cg_gib if cg_gib is not None else pool_gib)
        raw_host_avail = info.get("host_available_gib")
        if raw_host_avail is not None:
            host_avail_gib = max(0.0, float(raw_host_avail))
            eff_pool_gib = min(eff_pool_gib, host_avail_gib) if eff_pool_gib > 0.0 else host_avail_gib
        if (cg_gib is not None and eff_pool_gib < 64.0) or (raw_host_avail is not None and eff_pool_gib < 64.0) or (eff_pool_gib > 0.0 and eff_pool_gib < 64.0):
            return UMARuntimePolicy(
                paradigm="uma_staged_resident",
                is_unified_memory=True,
                offload=True,
                keep_gpu_blocks="auto",
                enable_expert_swap=True,
                enable_draft_offload=False,
                pin_memory=False,
                sequence_chunked_mlp=True,
                tiled_vae=True,
                memory_pool_headroom_gib=float(uma_headroom_gib),
                reason=f"{info['reason']} (effective unified pool {eff_pool_gib:.1f} GiB -> staged UMA)",
            )
        return UMARuntimePolicy(
            paradigm="uma_resident",
            is_unified_memory=True,
            offload=False,
            keep_gpu_blocks="all",
            enable_expert_swap=False,
            enable_draft_offload=False,
            pin_memory=False,
            sequence_chunked_mlp=False,
            tiled_vae=False,
            memory_pool_headroom_gib=float(uma_headroom_gib),
            reason=str(info["reason"]),
        )
    return UMARuntimePolicy(
        paradigm="discrete_offload",
        is_unified_memory=False,
        offload=True,
        keep_gpu_blocks="auto",
        enable_expert_swap=True,
        enable_draft_offload=True,
        pin_memory=True,
        sequence_chunked_mlp=True,
        tiled_vae=True,
        memory_pool_headroom_gib=1.25,
        reason=str(info["reason"]),
    )


def effective_uma_free_bytes(device: torch.device | int = 0, headroom_gib: float = 4.0) -> int:
    """Return reclaimable unified memory budget (min(MemAvailable, cgroup_avail) - OS headroom) in bytes."""
    vm = psutil.virtual_memory()
    host_avail_b = int(vm.available)
    try:
        from .hardware import read_cgroup_available_mb

        cg_mb = read_cgroup_available_mb()
        if cg_mb is not None:
            host_avail_b = min(host_avail_b, int(float(cg_mb) * (1024**2)))
    except Exception:
        pass
    avail = max(0, host_avail_b - int(headroom_gib * (1024**3)))
    try:
        import torch
    except ImportError:
        return avail
    if torch.cuda.is_available():
        idx = _resolve_cuda_index(device)
        stats = torch.cuda.memory_stats(idx)
        cached_free = max(
            0,
            stats.get("reserved_bytes.all.current", 0) - stats.get("allocated_bytes.all.current", 0),
        )
        return avail + cached_free
    return avail


def install_uma_mem_info_patch(device: torch.device | int = 0, *, headroom_gib: float = 4.0) -> bool:
    """Wrap ``torch.cuda.mem_get_info`` ONLY for registered UMA device index(es).

    Discrete PCIe GPUs in mixed systems are never modified when queried directly or when active.
    """
    is_uma, info = detect_unified_memory(device)
    if not is_uma:
        return False
    try:
        import torch
    except ImportError:
        return False
    if not torch.cuda.is_available():
        return False

    target_idx = int(info.get("device_index", _resolve_cuda_index(device)))
    _UMA_PATCHED_DEVICES[target_idx] = float(headroom_gib)

    if getattr(torch.cuda.mem_get_info, "_orbit_uma_patched", False) is True:
        return True

    orig_fn = torch.cuda.mem_get_info

    def _uma_mem_get_info(dev: Any = None) -> tuple[int, int]:
        free_raw, total = orig_fn(dev)
        try:
            q_idx = _resolve_cuda_index(dev)
        except Exception:
            q_idx = 0
        if q_idx not in _UMA_PATCHED_DEVICES:
            return int(free_raw), int(total)
        avail_uma = effective_uma_free_bytes(q_idx, headroom_gib=_UMA_PATCHED_DEVICES[q_idx])
        eff_free = min(int(total), int(avail_uma))
        return int(eff_free), int(total)

    _uma_mem_get_info._orbit_uma_patched = True  # type: ignore[attr-defined]
    _uma_mem_get_info._orbit_orig_mem_get_info = orig_fn  # type: ignore[attr-defined]
    torch.cuda.mem_get_info = _uma_mem_get_info  # type: ignore[assignment]
    return True


def uninstall_uma_mem_info_patch(device: torch.device | int | None = None) -> bool:
    """Unregister a UMA device (or all devices) and restore original ``torch.cuda.mem_get_info``."""
    if device is None:
        _UMA_PATCHED_DEVICES.clear()
    else:
        try:
            idx = _resolve_cuda_index(device)
        except Exception:
            idx = int(device) if isinstance(device, int) else 0
        _UMA_PATCHED_DEVICES.pop(idx, None)

    if _UMA_PATCHED_DEVICES:
        return True
    try:
        import torch
    except ImportError:
        return True
    orig_fn = getattr(torch.cuda.mem_get_info, "_orbit_orig_mem_get_info", None)
    if orig_fn is not None:
        torch.cuda.mem_get_info = orig_fn  # type: ignore[assignment]
    return True

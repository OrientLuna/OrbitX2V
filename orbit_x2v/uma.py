"""Unified Memory Architecture (UMA) hardware detection & resident execution policy for DGX Spark (GB10)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

import psutil

if TYPE_CHECKING:
    import torch

RuntimeParadigm = Literal["discrete_offload", "uma_resident"]

_UMA_NAME_HINTS = ("gb10", "grace", "tegra", "orin", "spark", "unified")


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
    """Pure classification logic for UMA vs discrete GPU without hardcoding CUDA state."""
    name_l = gpu_name.lower()
    if is_integrated:
        return True, f"CUDA device {gpu_name!r} reports is_integrated=1"
    if any(tok in name_l for tok in _UMA_NAME_HINTS):
        return True, f"UMA device signature matched in GPU name {gpu_name!r} (SM_{sm_major}{sm_minor})"
    if host_total_bytes > 0 and gpu_total_bytes > 0:
        ratio = gpu_total_bytes / float(host_total_bytes)
        if 0.85 <= ratio <= 1.15 and gpu_total_bytes >= 64 * (1024**3):
            return True, f"GPU pool ({gpu_total_bytes / 1024**3:.1f} GiB) mirrors host RAM ({host_total_bytes / 1024**3:.1f} GiB)"
    return False, f"Discrete GPU topology ({gpu_name!r}, {gpu_total_bytes / 1024**3:.1f} GiB VRAM)"


def detect_unified_memory(device: torch.device | int = 0) -> tuple[bool, dict[str, Any]]:
    """Probe CUDA device properties and host VM to detect Unified Memory Architecture (UMA)."""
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

    idx = device.index if isinstance(device, torch.device) else int(device)
    if idx is None:
        idx = torch.cuda.current_device()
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
    """Resolve ``uma_resident`` vs ``discrete_offload`` runtime policy."""
    if override_paradigm is not None:
        key = override_paradigm.strip().lower()
        if key not in ("discrete_offload", "uma_resident"):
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
    """Return reclaimable unified memory budget (MemAvailable - OS headroom) in bytes."""
    vm = psutil.virtual_memory()
    avail = max(0, int(vm.available) - int(headroom_gib * (1024**3)))
    try:
        import torch
    except ImportError:
        return avail
    if torch.cuda.is_available():
        idx = device.index if isinstance(device, torch.device) else int(device)
        if idx is None:
            idx = torch.cuda.current_device()
        stats = torch.cuda.memory_stats(idx)
        cached_free = max(
            0,
            stats.get("reserved_bytes.all.current", 0) - stats.get("allocated_bytes.all.current", 0),
        )
        return avail + cached_free
    return avail


def install_uma_mem_info_patch(device: torch.device | int = 0, *, headroom_gib: float = 4.0) -> bool:
    """Wrap ``torch.cuda.mem_get_info`` on UMA so Linux page cache counts as available memory.

    Discrete PCIe GPUs are left untouched. Returns True if the patch is active.
    """
    is_uma, _ = detect_unified_memory(device)
    if not is_uma:
        return False
    try:
        import torch
    except ImportError:
        return False
    if not torch.cuda.is_available():
        return False

    orig_fn = getattr(torch.cuda.mem_get_info, "_orbit_orig_mem_get_info", torch.cuda.mem_get_info)
    if getattr(torch.cuda.mem_get_info, "_orbit_uma_patched", False):
        return True

    def _uma_mem_get_info(dev: Any = None) -> tuple[int, int]:
        free_raw, total = orig_fn(dev)
        target_dev = 0 if dev is None else dev
        avail_uma = effective_uma_free_bytes(target_dev, headroom_gib=headroom_gib)
        return min(int(total), max(int(free_raw), int(avail_uma))), int(total)

    _uma_mem_get_info._orbit_uma_patched = True  # type: ignore[attr-defined]
    _uma_mem_get_info._orbit_orig_mem_get_info = orig_fn  # type: ignore[attr-defined]
    torch.cuda.mem_get_info = _uma_mem_get_info  # type: ignore[assignment]
    return True

"""Zero-Swap host RAM / VRAM / UMA admission checks and process-tree RSS sampling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import sys
from typing import Any

from ..backends.torch_runtime import query_memory_snapshot, read_host_mem_available_bytes
from ..core.contracts import JobSpec, MemoryAdmissionError

GIB = 1024**3


@dataclass
class AdmissionDecision:
    ok: bool
    reason: str
    is_uma: bool
    host_avail_gib: float | None
    vram_free_gib: float | None
    estimated_host_peak_gib: float
    estimated_vram_peak_gib: float
    host_margin_gib: float
    vram_margin_gib: float
    tmpfs_warning: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_tmpfs_path(path: str | Path) -> bool:
    """Return True if path resides on a RAM-backed tmpfs/ramfs filesystem."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        target = Path(path).resolve()
        while not target.exists() and target != target.parent:
            target = target.parent
        dev_id = f"{os.major(os.stat(target).st_dev)}:{os.minor(os.stat(target).st_dev)}"
        mi = Path("/proc/self/mountinfo")
        if not mi.is_file():
            return False
        for line in mi.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[2] == dev_id and "-" in parts:
                fstype = parts[parts.index("-") + 1]
                return fstype in ("tmpfs", "ramfs")
    except OSError:
        return False
    return False


def check_job_admission(
    spec: JobSpec,
    *,
    device_index: int = 0,
    host_avail_bytes_override: int | None = None,
    vram_free_bytes_override: int | None = None,
    is_uma_override: bool | None = None,
    require_cuda_snapshot: bool = False,
) -> AdmissionDecision:
    """Check host RAM + VRAM / UMA unified headroom before spawning or running a job."""
    snap = query_memory_snapshot(device_index=device_index)
    is_uma = bool(snap["is_uma"]) if is_uma_override is None else bool(is_uma_override)
    host_avail = snap["host_avail_bytes"] if host_avail_bytes_override is None else host_avail_bytes_override
    vram_free = snap["cuda_free_bytes"] if vram_free_bytes_override is None else vram_free_bytes_override
    device_str = str(spec.execution.get("device", "cuda:0")).strip().lower()

    host_margin = float(spec.execution.get("host_margin_gib", 4.0))
    vram_margin = float(spec.execution.get("vram_margin_gib", 2.0))
    est_host = float(spec.execution.get("estimated_host_peak_gib", 0.0))
    est_vram = float(spec.execution.get("estimated_vram_peak_gib", 0.0))
    if spec.operation == "probe" or spec.operation == "synthetic_smoke":
        host_margin = float(spec.execution.get("host_margin_gib", 0.25))
        vram_margin = float(spec.execution.get("vram_margin_gib", 0.0))

    host_gib = (host_avail / GIB) if host_avail is not None else None
    vram_gib = (vram_free / GIB) if vram_free is not None else None

    out_dir = str(spec.output.get("directory", "."))
    tmpfs_warn = bool(spec.operation == "generate" and is_tmpfs_path(out_dir))

    if (
        require_cuda_snapshot
        and device_str != "cpu"
        and (est_vram > 0.0 or spec.operation == "generate")
        and vram_gib is None
    ):
        return AdmissionDecision(
            ok=False,
            reason=f"CUDA VRAM snapshot unavailable for estimated_vram_peak_gib={est_vram:.2f} GiB",
            is_uma=is_uma,
            host_avail_gib=round(host_gib, 3) if host_gib is not None else None,
            vram_free_gib=None,
            estimated_host_peak_gib=est_host,
            estimated_vram_peak_gib=est_vram,
            host_margin_gib=host_margin,
            vram_margin_gib=vram_margin,
            tmpfs_warning=tmpfs_warn,
        )

    if is_uma and host_gib is not None:
        # Never add CUDA free + MemAvailable on UMA; enforce unified pool check.
        eff_gib = min(host_gib, vram_gib) if vram_gib is not None else host_gib
        req_gib = max(est_host, est_vram) + max(host_margin, vram_margin)
        if eff_gib < req_gib:
            return AdmissionDecision(
                ok=False,
                reason=f"UMA unified pool {eff_gib:.2f} GiB < required {req_gib:.2f} GiB",
                is_uma=True,
                host_avail_gib=round(host_gib, 3),
                vram_free_gib=round(vram_gib, 3) if vram_gib is not None else None,
                estimated_host_peak_gib=est_host,
                estimated_vram_peak_gib=est_vram,
                host_margin_gib=host_margin,
                vram_margin_gib=vram_margin,
                tmpfs_warning=tmpfs_warn,
            )
    else:
        if host_gib is not None and host_gib < (est_host + host_margin):
            return AdmissionDecision(
                ok=False,
                reason=f"Host MemAvailable {host_gib:.2f} GiB < required {est_host + host_margin:.2f} GiB",
                is_uma=False,
                host_avail_gib=round(host_gib, 3),
                vram_free_gib=round(vram_gib, 3) if vram_gib is not None else None,
                estimated_host_peak_gib=est_host,
                estimated_vram_peak_gib=est_vram,
                host_margin_gib=host_margin,
                vram_margin_gib=vram_margin,
                tmpfs_warning=tmpfs_warn,
            )
        if (
            device_str != "cpu"
            and (est_vram > 0.0 or (spec.operation == "generate" and vram_margin > 0.0))
            and vram_gib is not None
            and vram_gib < (est_vram + vram_margin)
        ):
            return AdmissionDecision(
                ok=False,
                reason=f"GPU free VRAM {vram_gib:.2f} GiB < required {est_vram + vram_margin:.2f} GiB",
                is_uma=False,
                host_avail_gib=round(host_gib, 3) if host_gib is not None else None,
                vram_free_gib=round(vram_gib, 3),
                estimated_host_peak_gib=est_host,
                estimated_vram_peak_gib=est_vram,
                host_margin_gib=host_margin,
                vram_margin_gib=vram_margin,
                tmpfs_warning=tmpfs_warn,
            )

    return AdmissionDecision(
        ok=True,
        reason="admitted",
        is_uma=is_uma,
        host_avail_gib=round(host_gib, 3) if host_gib is not None else None,
        vram_free_gib=round(vram_gib, 3) if vram_gib is not None else None,
        estimated_host_peak_gib=est_host,
        estimated_vram_peak_gib=est_vram,
        host_margin_gib=host_margin,
        vram_margin_gib=vram_margin,
        tmpfs_warning=tmpfs_warn,
    )


def require_job_admission(spec: JobSpec, **kwargs: Any) -> AdmissionDecision:
    dec = check_job_admission(spec, **kwargs)
    if not dec.ok:
        raise MemoryAdmissionError(dec.reason)
    return dec


def read_proc_rss_mib(pid: int) -> float:
    status = Path(f"/proc/{int(pid)}/status")
    if not status.is_file():
        return 0.0
    try:
        for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def sample_process_tree_rss_mib(root_pid: int) -> tuple[float, float | None]:
    """Return ``(tree_rss_mib, host_mem_avail_gib)`` for root_pid and descendants."""
    total_mib = 0.0
    try:
        import psutil

        proc = psutil.Process(int(root_pid))
        total_mib += proc.memory_info().rss / (1024**2)
        for child in proc.children(recursive=True):
            try:
                total_mib += child.memory_info().rss / (1024**2)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except Exception:
        total_mib = read_proc_rss_mib(root_pid)
    avail_b = read_host_mem_available_bytes()
    avail_gib = (avail_b / GIB) if avail_b is not None else None
    return round(total_mib, 2), (round(avail_gib, 3) if avail_gib is not None else None)

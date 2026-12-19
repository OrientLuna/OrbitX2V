"""ComfyUI-free pure helpers extracted from orbit_x2v.dense.loader."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Literal

import psutil


def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    nums = [int(m) for m in re.findall(r"\d+", ver.split("+", 1)[0].split("-", 1)[0])]
    return tuple(nums[:3]) if nums else (0, 0, 0)


def _metadata_uses_w3a8_int8(metadata: dict[str, Any] | None) -> bool:
    if not metadata:
        return False
    qmeta_raw = metadata.get("_quantization_metadata")
    if isinstance(qmeta_raw, str):
        try:
            qmeta = json.loads(qmeta_raw)
        except Exception:
            qmeta = None
        if isinstance(qmeta, dict):
            layers = qmeta.get("layers", {})
            if isinstance(layers, dict) and any(
                isinstance(spec, dict) and spec.get("format") == "w3a8_int8"
                for spec in layers.values()
            ):
                return True
    elif isinstance(qmeta_raw, dict):
        layers = qmeta_raw.get("layers", {})
        if isinstance(layers, dict) and any(
            isinstance(spec, dict) and spec.get("format") == "w3a8_int8"
            for spec in layers.values()
        ):
            return True

    quant_raw = metadata.get("quantization")
    if isinstance(quant_raw, str) and "w3a8_int8" in quant_raw:
        return True
    return False


def _resolve_mountinfo_device(dev_id: str) -> tuple[str | None, str | None]:
    """Return ``(fstype, mount_source)`` for an anonymous device ID (major==0) via /proc/self/mountinfo."""
    mi = Path("/proc/self/mountinfo")
    if not mi.is_file():
        return None, None
    try:
        for line in mi.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 3 or parts[2] != dev_id:
                continue
            if "-" in parts:
                sep = parts.index("-")
                fstype = parts[sep + 1] if sep + 1 < len(parts) else None
                source = parts[sep + 2] if sep + 2 < len(parts) else None
                return fstype, source
    except OSError:
        pass
    return None, None


def detect_storage_kind(file_path: str | Path) -> Literal["rotational", "non_rotational", "unknown"]:
    """Classify backing block storage as ``rotational``, ``non_rotational``, or ``unknown``."""
    if not sys.platform.startswith("linux"):
        return "unknown"
    try:
        resolved_path = Path(file_path).resolve()
        st = os.stat(resolved_path)
    except OSError:
        return "unknown"

    maj, min_ = int(os.major(st.st_dev)), int(os.minor(st.st_dev))
    dev_id = f"{maj}:{min_}"
    if maj == 0:
        fstype, msrc = _resolve_mountinfo_device(dev_id)
        if fstype in ("tmpfs", "ramfs"):
            return "non_rotational"
        if msrc and msrc.startswith("/dev/"):
            try:
                mst = os.stat(msrc)
                rdev = mst.st_rdev if mst.st_rdev else mst.st_dev
                dev_id = f"{os.major(rdev)}:{os.minor(rdev)}"
            except OSError:
                return "unknown"
        else:
            return "unknown"

    root_blk = Path("/sys/dev/block") / dev_id
    if not root_blk.exists():
        return "unknown"

    queue: list[tuple[Path, int]] = [(root_blk, 0)]
    visited: set[Path] = set()
    saw_non_rotational = False
    saw_usb = False

    while queue:
        blk_dir, depth = queue.pop(0)
        try:
            real_blk = blk_dir.resolve()
        except OSError:
            real_blk = blk_dir
        if real_blk in visited:
            continue
        visited.add(real_blk)

        if "/usb" in str(real_blk):
            saw_usb = True

        for rot_p in (real_blk / "queue" / "rotational", real_blk.parent / "queue" / "rotational"):
            try:
                if rot_p.is_file():
                    val = rot_p.read_text(encoding="utf-8").strip()
                    if val == "1":
                        return "rotational"
                    if val == "0":
                        saw_non_rotational = True
            except OSError:
                continue

        if depth < 4:
            slaves_dir = real_blk / "slaves"
            if slaves_dir.is_dir():
                try:
                    for slave in sorted(slaves_dir.iterdir()):
                        queue.append((slave, depth + 1))
                except OSError:
                    pass

    if saw_usb:
        return "unknown"
    if saw_non_rotational:
        return "non_rotational"
    return "unknown"


def _is_rotational_storage(file_path: str | Path) -> bool:
    """Return True when file_path resides on a rotational HDD (sysfs queue/rotational == 1)."""
    return detect_storage_kind(file_path) == "rotational"


def _should_drop_page_cache(file_path: str | Path) -> bool:
    """Drop safetensors OS page cache on tight-memory / cgroup hosts while preserving warm cache on high-RAM hosts."""
    try:
        file_bytes = os.path.getsize(file_path)
    except OSError:
        return False
    avail_bytes = int(psutil.virtual_memory().available)
    try:
        from ..hardware import read_cgroup_available_mb

        cg_avail_mb = read_cgroup_available_mb()
        if cg_avail_mb is not None:
            avail_bytes = min(avail_bytes, int(float(cg_avail_mb) * (1024**2)))
    except Exception:
        pass
    if detect_storage_kind(file_path) != "non_rotational":
        return avail_bytes < (file_bytes + 4 * (1024**3))
    return avail_bytes < (file_bytes * 2 + 8 * (1024**3))

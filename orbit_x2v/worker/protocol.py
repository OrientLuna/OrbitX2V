"""Atomic JSON commit and monotonic event logging for OrbitX2V worker jobs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import threading
import time
from typing import Any


def atomic_write_json(path: str | Path, payload: dict[str, Any], *, indent: int = 2) -> Path:
    dst = Path(path)
    if dst.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=indent, ensure_ascii=False, default=str)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


class EventLog:
    """Append-only JSONL telemetry stream with wall-clock + monotonic timestamps."""

    def __init__(self, path: str | Path, *, origin_monotonic: float | None = None) -> None:
        self.path = Path(path)
        if self.path.is_symlink():
            raise ValueError(f"Refusing to append to symlink EventLog: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._t0 = time.monotonic() if origin_monotonic is None else float(origin_monotonic)
        self._lock = threading.Lock()

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        now_mono = time.monotonic()
        rec: dict[str, Any] = {
            "event": str(event),
            "ts_wall": round(time.time(), 4),
            "t_mono": round(now_mono, 6),
            "elapsed_s": round(now_mono - self._t0, 4),
        }
        rec.update(fields)
        line = (json.dumps(rec, ensure_ascii=False, default=str) + "\n").encode("utf-8")
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        with self._lock:
            fd = os.open(self.path, flags, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        return rec


def build_resolved_record(spec_dict: dict[str, Any], *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Capture reproducibility metadata in resolved.json without importing torch eagerly."""
    from .. import __version__

    env_versions: dict[str, str] = {}
    for pkg in ("torch", "triton", "comfy-kitchen", "safetensors"):
        try:
            import importlib.metadata as md

            env_versions[pkg] = md.version(pkg)
        except Exception:
            env_versions[pkg] = "unavailable"

    rec: dict[str, Any] = {
        "orbit_x2v_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
        "pid": os.getpid(),
        "packages": env_versions,
        "spec": spec_dict,
    }
    if extra:
        rec.update(extra)
    return rec

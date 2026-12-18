"""Unified structured single-line ``[orbit:perf]`` telemetry helpers (zero silent fallback)."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

_LOCK = threading.Lock()
_LAST_LINES: dict[str, str] = {}


def _sanitize_token(val: Any) -> str:
    s = str(val).strip()
    if not s:
        return "none"
    return s.replace("\n", "_").replace("\r", "_").replace("\t", "_").replace(" ", "_")


def _format_metric(val: Any) -> str:
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, float):
        return f"{val:.3f}"
    if isinstance(val, int):
        return str(val)
    return _sanitize_token(val)


def format_perf_line(
    stage: str,
    *,
    fast_path: bool,
    backend: str,
    fallback: str = "none",
    **metrics: Any,
) -> str:
    """Format one compact ``[orbit:perf]`` line explicitly declaring fast-path ON/OFF & fallback reason."""
    fb = _sanitize_token(fallback if fallback else "none")
    if not fast_path and fb == "none":
        fb = "unspecified"
    parts = [
        "[orbit:perf]",
        f"stage={_sanitize_token(stage)}",
        f"fast_path={'ON' if fast_path else 'OFF'}",
        f"backend={_sanitize_token(backend)}",
        f"fallback={fb}",
    ]
    for k, v in metrics.items():
        if v is None:
            continue
        parts.append(f"{_sanitize_token(k)}={_format_metric(v)}")
    return " ".join(parts)


def emit_perf_line(
    stage: str,
    *,
    fast_path: bool,
    backend: str,
    fallback: str = "none",
    logger_name: str = "orbit_x2v.perf",
    stdout: bool | None = None,
    **metrics: Any,
) -> str:
    """Format, record, log, and optionally print one ``[orbit:perf]`` diagnostic line."""
    line = format_perf_line(
        stage,
        fast_path=fast_path,
        backend=backend,
        fallback=fallback,
        **metrics,
    )
    key = _sanitize_token(stage)
    with _LOCK:
        _LAST_LINES[key] = line
    logging.getLogger(logger_name).info(line)
    should_print = (os.environ.get("ORBIT_PERF_LOG", "1") != "0") if stdout is None else bool(stdout)
    if should_print:
        print(line, flush=True)
    return line


def get_last_perf_line(stage: str) -> str | None:
    """Return the most recently emitted ``[orbit:perf]`` line for a given stage."""
    with _LOCK:
        return _LAST_LINES.get(_sanitize_token(stage))


def get_all_last_perf_lines() -> dict[str, str]:
    """Return a copy of the latest ``[orbit:perf]`` line per stage."""
    with _LOCK:
        return dict(_LAST_LINES)


def clear_perf_history() -> None:
    """Clear recorded in-memory telemetry lines (mainly for unit tests)."""
    with _LOCK:
        _LAST_LINES.clear()

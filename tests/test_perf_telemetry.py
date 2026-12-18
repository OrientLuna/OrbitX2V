"""Unit tests for unified structured [orbit:perf] single-line telemetry."""

from __future__ import annotations

import io
import logging
from contextlib import redirect_stdout

import orbit_x2v
from orbit_x2v.perf_telemetry import (
    clear_perf_history,
    emit_perf_line,
    format_perf_line,
    get_all_last_perf_lines,
    get_last_perf_line,
)


def test_format_perf_line_explicit_fallback_and_sanitization() -> None:
    line_on = format_perf_line(
        "vae_decode",
        fast_path=True,
        backend="video_3d_tileable:tiled",
        fallback="none",
        tile_px=1536,
        elapsed_s=28.7468,
    )
    assert line_on.startswith("[orbit:perf] stage=vae_decode fast_path=ON backend=video_3d_tileable:tiled fallback=none")
    assert "tile_px=1536" in line_on
    assert "elapsed_s=28.747" in line_on

    line_off = format_perf_line(
        "attention",
        fast_path=False,
        backend="cudnn",
        fallback="short seq\nlimit",
        patched_blocks=32,
    )
    assert "fast_path=OFF" in line_off
    assert "fallback=short_seq_limit" in line_off
    assert "\n" not in line_off

    # Even if fallback="none" was accidentally passed with fast_path=False, enforce explicit non-none marker.
    forced_fb = format_perf_line("step_cache", fast_path=False, backend="residual_k0", fallback="none")
    assert "fast_path=OFF" in forced_fb
    assert "fallback=unspecified" in forced_fb


def test_emit_perf_line_records_history_logs_and_prints(caplog) -> None:
    clear_perf_history()
    buf = io.StringIO()
    with caplog.at_level(logging.INFO, logger="orbit_x2v.perf"), redirect_stdout(buf):
        out = emit_perf_line(
            "step_cache",
            fast_path=True,
            backend="taylorseer_r1",
            fallback="none",
            streamed_blocks=192,
            h2d_saved_mib=1024.5,
            stdout=True,
        )
    assert out == get_last_perf_line("step_cache")
    assert "step_cache" in get_all_last_perf_lines()
    assert "streamed_blocks=192" in buf.getvalue()
    assert "h2d_saved_mib=1024.500" in caplog.text
    assert hasattr(orbit_x2v, "emit_perf_line")

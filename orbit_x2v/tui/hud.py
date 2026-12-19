"""Retro pixel-art live diffusion preview HUD (zero torch / zero ComfyUI imports)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import select
import signal
import sys
import threading
import time
from typing import Any
import unicodedata

from PIL import Image

from ..backends.torch_runtime import read_host_mem_available_bytes
from ..core.contracts import JobResult, JobSpec, JobStatus
from ..worker.admission import GIB, sample_process_tree_rss_mib
from ..worker.supervisor import WorkerSupervisor
from .i18n import next_lang, normalize_lang, tr
from .preview import (
    detect_graphics_protocol,
    encode_kitty_png,
    fit_image_cells,
    kitty_clear_sequence,
    render_rgb_halfblocks,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# Retro pixel / CRT phosphor palette
C_RESET = "\x1b[0m"
C_BOLD = "\x1b[1m"
C_DIM = "\x1b[38;2;120;132;150m"
C_FRAME = "\x1b[38;2;76;224;210m"     # terminal cyan
C_AMBER = "\x1b[38;2;255;176;0m"      # phosphor amber
C_MINT = "\x1b[38;2;126;231;135m"     # CRT mint
C_CORAL = "\x1b[38;2;255;107;107m"    # alert coral
C_TEXT = "\x1b[38;2;230;236;245m"
C_SEL_BG = "\x1b[48;2;36;54;68m"


def char_display_width(ch: str) -> int:
    cat = unicodedata.category(ch)
    if cat in ("Mn", "Me", "Cf"):
        return 0
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    return 1


def visible_len(text: str) -> int:
    plain = _ANSI_RE.sub("", text)
    return sum(char_display_width(ch) for ch in plain)


def pad_ansi(text: str, width: int) -> str:
    w = max(0, int(width))
    vis = visible_len(text)
    if vis == w:
        return text
    if vis < w:
        return text + (" " * (w - vis))
    # ANSI-safe clipping by terminal display columns
    out: list[str] = []
    cur = 0
    i = 0
    n = len(text)
    while i < n and cur < w:
        if text[i] == "\x1b":
            m = _ANSI_RE.match(text, i)
            if m:
                out.append(m.group(0))
                i = m.end()
                continue
        ch = text[i]
        cw = char_display_width(ch)
        if cur + cw > w:
            break
        out.append(ch)
        cur += cw
        i += 1
    out.append(C_RESET)
    if cur < w:
        out.append(" " * (w - cur))
    return "".join(out)


def clip_plain(text: str, max_len: int) -> str:
    s = str(text)
    limit = max(0, int(max_len))
    if visible_len(s) <= limit:
        return s
    if limit == 0:
        return ""
    if limit == 1:
        return "…"
    out: list[str] = []
    cur = 0
    for ch in s:
        cw = char_display_width(ch)
        if cur + cw > limit - 1:
            break
        out.append(ch)
        cur += cw
    out.append("…")
    return "".join(out)


def pixel_bar(ratio: float, width: int = 16, *, color: str = C_MINT) -> str:
    w = max(4, int(width))
    r = max(0.0, min(1.0, float(ratio)))
    filled = int(round(r * w))
    return f"{color}{'█' * filled}{C_DIM}{'░' * (w - filled)}{C_RESET}"


def make_standby_pixel_image(cols: int, rows_px: int, *, phase: int = 0, label: str = "ORBIT") -> Image.Image:
    """Generate a retro pixel-art orbital standby animation frame when no preview.png exists yet."""
    del label
    w = max(16, int(cols))
    h = max(12, int(rows_px))
    img = Image.new("RGB", (w, h), (16, 20, 28))
    px = img.load()
    assert px is not None
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    rx = max(4.0, w * 0.28)
    ry = max(3.0, h * 0.34)
    p = float(phase) * 0.35
    import math

    sat_x = cx + math.cos(p) * rx
    sat_y = cy + math.sin(p) * ry
    for y in range(h):
        for x in range(w):
            # Subtle CRT scanline dither background
            bg = 18 if (y % 2 == 0) else 13
            if (x + y + phase // 2) % 9 == 0:
                bg += 4
            r, g, b = bg, bg + 4, bg + 12
            dx, dy = (x - cx) / rx, (y - cy) / ry
            d_ring = abs((dx * dx + dy * dy) - 1.0)
            d_core = dx * dx + dy * dy
            if d_ring < 0.14:
                r, g, b = 46, 152, 160
            elif d_core < 0.10:
                r, g, b = 255, 176, 24
            elif ((x - sat_x) ** 2 + (y - sat_y) ** 2) < 2.2:
                r, g, b = 126, 231, 135
            px[x, y] = (r, g, b)
    return img


@dataclass
class JobTelemetryState:
    job_dir: Path
    job_id: str = ""
    family: str = ""
    operation: str = ""
    status: str = "QUEUED"
    stage: str = "queued"
    step: int = 0
    total_steps: int = 0
    started_mono: float = field(default_factory=time.monotonic)
    last_step_mono: float | None = None
    step_s: float | None = None
    elapsed_s: float = 0.0
    host_avail_gib: float | None = None
    vram_free_gib: float | None = None
    is_uma: bool = False
    rss_mib: float | None = None
    worker_pid: int | None = None
    perf_line: str = ""
    output_mp4: str = ""
    error: str = ""
    preview_final: bool = False
    preview_path: Path | None = None
    preview_mtime: float = 0.0
    events_offset: int = 0
    result: dict[str, Any] | None = None
    frame_tick: int = 0


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


def poll_job_dir(job_dir: str | Path, state: JobTelemetryState | None = None) -> JobTelemetryState:
    """Incrementally read events.jsonl, job.json, metrics.json, result.json, and host RAM."""
    jd = Path(job_dir)
    if state is None:
        state = JobTelemetryState(job_dir=jd)
    state.frame_tick += 1

    if not state.job_id:
        j = _read_json_safe(jd / "job.json")
        if j is not None:
            state.job_id = str(j.get("job_id", jd.name))
            state.operation = str(j.get("operation", ""))
            state.family = str((j.get("model") or {}).get("family", state.operation))
            steps_val = (j.get("sampling") or {}).get("steps")
            if isinstance(steps_val, int) and steps_val > 0 and state.total_steps == 0:
                state.total_steps = steps_val

    ev_path = jd / "events.jsonl"
    if ev_path.is_file() and not ev_path.is_symlink():
        try:
            with open(ev_path, "r", encoding="utf-8", errors="ignore") as fh:
                fh.seek(state.events_offset)
                chunk = fh.read()
                state.events_offset = fh.tell()
            for line in chunk.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                name = str(ev.get("event", ""))
                el = ev.get("elapsed_s")
                if isinstance(el, (int, float)):
                    state.elapsed_s = max(state.elapsed_s, float(el))
                if name == "queued":
                    state.status = "QUEUED"
                    state.stage = "queued"
                    if ev.get("job_id"):
                        state.job_id = str(ev["job_id"])
                elif name == "admission":
                    if ev.get("host_avail_gib") is not None:
                        state.host_avail_gib = float(ev["host_avail_gib"])
                    if ev.get("vram_free_gib") is not None:
                        state.vram_free_gib = float(ev["vram_free_gib"])
                    if "is_uma" in ev:
                        state.is_uma = bool(ev["is_uma"])
                    if not ev.get("ok", True):
                        state.status = "OOM"
                        state.error = str(ev.get("reason", "admission_denied"))
                elif name in ("spawn", "python_ready", "torch_imported", "cuda_ready"):
                    if state.status == "QUEUED":
                        state.status = "RUNNING"
                    state.stage = "starting" if state.stage == "queued" else state.stage
                    if name == "python_ready" and isinstance(ev.get("pid"), int):
                        state.worker_pid = int(ev["pid"])
                elif name == "stage_start":
                    state.status = "RUNNING"
                    st = str(ev.get("stage", ""))
                    if st in ("encode", "denoise", "decode", "complete", "h3_generate", "minimini-h3_generate", "ltx25_generate", "hunyuan15_generate", "wan22_generate"):
                        state.stage = "denoise" if st.endswith("_generate") else st
                    if isinstance(ev.get("steps"), int) and ev["steps"] > 0:
                        state.total_steps = int(ev["steps"])
                elif name == "step_preview":
                    state.status = "RUNNING"
                    if isinstance(ev.get("step"), int):
                        now_m = time.monotonic()
                        if state.last_step_mono is not None and int(ev["step"]) > state.step:
                            dt = now_m - state.last_step_mono
                            delta = max(1, int(ev["step"]) - state.step)
                            state.step_s = dt / delta
                        state.last_step_mono = now_m
                        state.step = int(ev["step"])
                    if isinstance(ev.get("total"), int) and ev["total"] > 0:
                        state.total_steps = int(ev["total"])
                    if ev.get("stage"):
                        state.stage = str(ev["stage"])
                    if ev.get("final"):
                        state.preview_final = True
                    rel = str(ev.get("preview", "preview.png"))
                    if Path(rel).name == rel:
                        cand = jd / rel
                        if cand.is_file() and not cand.is_symlink():
                            state.preview_path = cand
                            state.preview_mtime = cand.stat().st_mtime
                elif name == "stage_end":
                    if ev.get("output_mp4"):
                        state.output_mp4 = str(ev["output_mp4"])
                elif name == "perf":
                    txt = str(ev.get("line", ""))
                    if txt:
                        state.perf_line = txt
                elif name == "worker_stdout":
                    txt = str(ev.get("line", ""))
                    if "[orbit:perf]" in txt or "SageFP8" in txt or "StepCache" in txt or "FastVAE" in txt:
                        state.perf_line = txt
                elif name in ("cancelling", "emergency_cancel"):
                    state.status = "CANCELLING"
                elif name == "process_exited":
                    rc = ev.get("returncode")
                    if rc not in (0, None) and state.status not in ("CANCELLED", "OOM"):
                        state.status = "FAILED"
        except OSError:
            pass

    prev_file = jd / "preview.png"
    if prev_file.is_file() and not prev_file.is_symlink():
        try:
            mt = prev_file.stat().st_mtime
            if mt >= state.preview_mtime:
                state.preview_path = prev_file
                state.preview_mtime = mt
        except OSError:
            pass

    m = _read_json_safe(jd / "metrics.json")
    if m is not None:
        if m.get("peak_tree_rss_mib") is not None:
            state.rss_mib = float(m["peak_tree_rss_mib"])
        if m.get("post_host_mem_avail_gib") is not None:
            state.host_avail_gib = float(m["post_host_mem_avail_gib"])
        if m.get("total_wall_s") is not None:
            state.elapsed_s = max(state.elapsed_s, float(m["total_wall_s"]))

    r = _read_json_safe(jd / "result.json")
    if r is not None:
        state.result = r
        state.status = str(r.get("status", state.status))
        if state.status == "SUCCEEDED":
            state.stage = "complete"
        if r.get("error"):
            state.error = str(r["error"])
        outs = r.get("outputs") or {}
        if outs.get("output_mp4"):
            state.output_mp4 = str(outs["output_mp4"])
        if outs.get("peak_vram_gb") is not None:
            state.vram_free_gib = float(outs["peak_vram_gb"])
        if not state.perf_line and isinstance(outs.get("perf_lines"), list) and outs["perf_lines"]:
            state.perf_line = str(outs["perf_lines"][-1])

    if state.status not in ("SUCCEEDED", "FAILED", "OOM", "CANCELLED"):
        if state.worker_pid is not None:
            rss_now, avail_gib = sample_process_tree_rss_mib(state.worker_pid)
            if rss_now > 0.0:
                state.rss_mib = rss_now
            if avail_gib is not None:
                state.host_avail_gib = round(avail_gib, 2)
        else:
            avail_b = read_host_mem_available_bytes()
            if avail_b is not None:
                state.host_avail_gib = round(avail_b / GIB, 2)
        state.elapsed_s = max(state.elapsed_s, round(time.monotonic() - state.started_mono, 1))
    return state


def load_preview_image(state: JobTelemetryState) -> Image.Image | None:
    p = state.preview_path
    if p is None or not p.is_file() or p.is_symlink():
        return None
    try:
        with Image.open(p) as im:
            return im.convert("RGB").copy()
    except Exception:
        return None


def _status_badge(status: str) -> str:
    st = status.upper()
    if st == "SUCCEEDED":
        return f"{C_MINT}[■ DONE]{C_RESET}"
    if st in ("FAILED", "OOM"):
        return f"{C_CORAL}[✖ {st}]{C_RESET}"
    if st in ("CANCELLED", "CANCELLING"):
        return f"{C_AMBER}[▲ {st}]{C_RESET}"
    if st == "RUNNING":
        return f"{C_FRAME}[▶ RUN]{C_RESET}"
    return f"{C_DIM}[· {st}]{C_RESET}"


def hud_canvas_rect(width: int, height: int) -> tuple[int, int, int, int]:
    """Return ``(top_row_1based, left_col_1based, canvas_cols, canvas_rows)`` for HUD preview."""
    w = max(40, int(width))
    h = max(16, int(height))
    inner = w - 2
    canvas_rows = max(4, h - 12)
    canvas_cols = max(24, inner - 2)
    # Rows 1..4 are top border, title, meta, sep -> canvas starts at row 5, col 3 (║ + space).
    return 5, 3, canvas_cols, canvas_rows


def render_hud_frame(
    state: JobTelemetryState,
    width: int = 100,
    height: int = 30,
    *,
    preview_img: Image.Image | None = None,
    footer_hint: str | None = None,
    blank_canvas: bool = False,
    lang: str = "en",
) -> str:
    """Render a complete retro pixel-art HUD frame as an ANSI string (pure, testable)."""
    eff_lang = normalize_lang(lang)
    w = max(40, int(width))
    h = max(16, int(height))
    inner = w - 2

    top_b = f"{C_FRAME}╔{'═' * inner}╗{C_RESET}"
    sep_b = f"{C_FRAME}╠{'═' * inner}╣{C_RESET}"
    bot_b = f"{C_FRAME}╚{'═' * inner}╝{C_RESET}"

    def box_line(content: str) -> str:
        return f"{C_FRAME}║{C_RESET}{pad_ansi(content, inner)}{C_FRAME}║{C_RESET}"

    lines: list[str] = [top_b]
    title_l = f" {C_AMBER}█▓▒░{C_RESET} {C_BOLD}{C_TEXT}ORBIT·X2V{C_RESET} {C_DIM}// PIXEL HUD{C_RESET}"
    title_r = f"{_status_badge(state.status)} {C_AMBER}{state.elapsed_s:5.1f}s{C_RESET} "
    gap = max(1, inner - visible_len(title_l) - visible_len(title_r))
    lines.append(box_line(title_l + (" " * gap) + title_r))

    meta = f" {C_DIM}JOB:{C_RESET} {C_TEXT}{clip_plain(state.job_id or state.job_dir.name, 26)}{C_RESET}"
    if state.family:
        meta += f"  {C_DIM}MODEL:{C_RESET} {C_FRAME}{clip_plain(state.family, 20)}{C_RESET}"
    lines.append(box_line(meta))
    lines.append(sep_b)

    # Fixed chrome = 12 lines (top, title, meta, sep, cap, sep, prog, hw, perf/dir, sep, footer, bot).
    # Keep canvas_rows = h - 12 so total output lines == h exactly (no terminal scroll / flicker).
    canvas_rows = max(4, h - 12)
    canvas_cols = max(24, inner - 2)
    if blank_canvas:
        for _ in range(canvas_rows):
            lines.append(box_line(" " * (canvas_cols + 2)))
    else:
        img = preview_img if preview_img is not None else make_standby_pixel_image(canvas_cols, canvas_rows * 2, phase=state.frame_tick)
        art_lines = render_rgb_halfblocks(
            img,
            canvas_cols,
            canvas_rows,
            pixelated=not state.preview_final,
            preserve_aspect=True,
        )
        for ln in art_lines:
            lines.append(box_line(f" {ln} "))

    if state.preview_final:
        cap = f" {C_MINT}■ {tr(eff_lang, 'hud_final')}{C_RESET}"
    elif preview_img is not None:
        nd = tr(eff_lang, "hud_noise_detail", step=state.step, total=state.total_steps or "?")
        cap = f" {C_AMBER}▓ {tr(eff_lang, 'hud_live')}{C_RESET}  {C_DIM}{nd}{C_RESET}"
    else:
        cap = f" {C_DIM}░ {tr(eff_lang, 'hud_waiting', stage=state.stage.upper())}{C_RESET}"
    lines.append(box_line(cap))
    lines.append(sep_b)

    # Stage progress bar
    ratio = (state.step / state.total_steps) if (state.total_steps > 0) else (1.0 if state.status == "SUCCEEDED" else 0.0)
    bar_w = max(10, min(28, inner - 44))
    eta_txt = ""
    if state.step_s is not None and state.total_steps > state.step and state.status == "RUNNING":
        rem = (state.total_steps - state.step) * state.step_s
        eta_txt = f" · {state.step_s:.1f}s/it · ETA {rem:.0f}s"
    elif state.step_s is not None:
        eta_txt = f" · {state.step_s:.1f}s/it"

    st_tag = state.stage.upper()
    prog_line = f" {C_FRAME}[{clip_plain(st_tag, 8):<8}]{C_RESET} {pixel_bar(ratio, bar_w)} {C_TEXT}{int(ratio * 100):3d}%{C_RESET}{C_DIM}{eta_txt}{C_RESET}"
    lines.append(box_line(prog_line))

    # Hardware & perf line
    ram_s = f"{state.host_avail_gib:.1f}G" if state.host_avail_gib is not None else "--"
    rss_s = f"{state.rss_mib:.0f}M" if state.rss_mib is not None else "--"
    mem_lbl = "UMA" if state.is_uma else "VRAM"
    vram_s = f"{state.vram_free_gib:.1f}G" if state.vram_free_gib is not None else "--"
    hw_line = f" {C_DIM}RAM:{C_RESET} {C_MINT}{ram_s}{C_RESET}  {C_DIM}RSS:{C_RESET} {C_TEXT}{rss_s}{C_RESET}  {C_DIM}{mem_lbl}:{C_RESET} {C_AMBER}{vram_s}{C_RESET}"
    lines.append(box_line(hw_line))

    if state.error:
        lines.append(box_line(f" {C_CORAL}ERR: {clip_plain(state.error, inner - 7)}{C_RESET}"))
    elif state.perf_line:
        lines.append(box_line(f" {C_DIM}{clip_plain(state.perf_line, inner - 3)}{C_RESET}"))
    elif state.output_mp4:
        lines.append(box_line(f" {C_MINT}OUT:{C_RESET} {C_TEXT}{clip_plain(state.output_mp4, inner - 7)}{C_RESET}"))
    else:
        lines.append(box_line(f" {C_DIM}DIR: {clip_plain(str(state.job_dir), inner - 7)}{C_RESET}"))

    lines.append(sep_b)
    default_foot = f" {C_DIM}{tr(eff_lang, 'hud_footer')}{C_RESET}"
    lines.append(box_line(footer_hint if footer_hint is not None else default_foot))
    lines.append(bot_b)
    return "\n".join(lines)


def write_cancel_request(job_dir: Path, reason: str = "tui_cancel") -> bool:
    cancel_path = job_dir / "cancel.request"
    if job_dir.is_symlink() or cancel_path.is_symlink():
        return False
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(cancel_path, flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(f"{reason}\n")
        return True
    except OSError:
        return False


class TerminalScreen:
    """Context manager for alternate-screen, hidden-cursor, non-blocking keyboard input."""

    def __init__(self) -> None:
        self._is_tty = sys.stdin.isatty() and sys.stdout.isatty()
        self._old_term: Any = None
        self._resized = False
        self._old_winch: Any = None
        self._last_frame: str | None = None
        self._kitty_active: bool = False
        self._last_kitty_sig: Any = None

    def _on_winch(self, signum: int, frame: Any) -> None:
        del signum, frame
        self._resized = True

    def __enter__(self) -> "TerminalScreen":
        if self._is_tty:
            try:
                import termios
                import tty

                self._old_term = termios.tcgetattr(sys.stdin.fileno())
                tty.setcbreak(sys.stdin.fileno())
            except (ImportError, OSError):
                self._old_term = None
            if hasattr(signal, "SIGWINCH"):
                self._old_winch = signal.getsignal(signal.SIGWINCH)
                signal.signal(signal.SIGWINCH, self._on_winch)
            sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
            sys.stdout.flush()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        if self._is_tty:
            try:
                clear = kitty_clear_sequence() if self._kitty_active else ""
                sys.stdout.write(f"{clear}\x1b[0m\x1b[?25h\x1b[?1049l")
                sys.stdout.flush()
            except Exception:
                pass
            if self._old_term is not None:
                try:
                    import termios

                    termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old_term)
                except Exception:
                    pass
            if self._old_winch is not None and hasattr(signal, "SIGWINCH"):
                signal.signal(signal.SIGWINCH, self._old_winch)

    def size(self) -> tuple[int, int]:
        try:
            sz = os.get_terminal_size()
            return max(40, sz.columns), max(16, sz.lines)
        except OSError:
            return 100, 30

    def cell_aspect(self) -> float:
        """Return ``cell_height_px / cell_width_px`` via TIOCGWINSZ when available."""
        if not self._is_tty:
            return 2.0
        try:
            import fcntl
            import struct
            import termios

            raw = fcntl.ioctl(sys.stdout.fileno(), termios.TIOCGWINSZ, b"\x00" * 8)
            rows, cols, xpx, ypx = struct.unpack("HHHH", raw)
            if rows > 0 and cols > 0 and xpx > 0 and ypx > 0:
                ca = (ypx / float(rows)) / (xpx / float(cols))
                return max(1.2, min(3.0, ca))
        except Exception:
            pass
        return 2.0

    def draw(
        self,
        frame: str,
        *,
        kitty_overlay: tuple[Image.Image, int, int, int, int, Any] | None = None,
    ) -> None:
        kitty_sig = None
        if kitty_overlay is not None:
            img, top_r, left_c, box_c, box_r, cache_key = kitty_overlay
            off_c, off_r, fit_c, fit_r = fit_image_cells(
                img.width, img.height, box_c, box_r, cell_aspect=self.cell_aspect()
            )
            kitty_sig = (cache_key, top_r + off_r, left_c + off_c, fit_c, fit_r)

        frame_changed = (frame != self._last_frame) or self._resized
        kitty_changed = (kitty_sig != self._last_kitty_sig) or (kitty_overlay is None and self._kitty_active)
        if not frame_changed and not kitty_changed:
            return

        buf: list[str] = ["\x1b[?2026h"]
        if frame_changed:
            self._last_frame = frame
            _, rows = self.size()
            lines = frame.splitlines()[:rows]
            if self._resized:
                self._resized = False
                buf.append("\x1b[2J")
                if self._kitty_active:
                    buf.append(kitty_clear_sequence(1))
                    self._last_kitty_sig = None
            for idx, line in enumerate(lines):
                buf.append(f"\x1b[{idx + 1};1H{line}\x1b[0m\x1b[K")

        if kitty_overlay is None:
            if self._kitty_active:
                buf.append(kitty_clear_sequence(1))
                self._kitty_active = False
                self._last_kitty_sig = None
        elif frame_changed or kitty_changed:
            img, top_r, left_c, box_c, box_r, cache_key = kitty_overlay
            off_c, off_r, fit_c, fit_r = fit_image_cells(
                img.width, img.height, box_c, box_r, cell_aspect=self.cell_aspect()
            )
            buf.append(kitty_clear_sequence(1))
            buf.append(f"\x1b[{top_r + off_r};{left_c + off_c}H")
            buf.append(encode_kitty_png(img, cols=fit_c, rows=fit_r, image_id=1))
            self._kitty_active = True
            self._last_kitty_sig = (cache_key, top_r + off_r, left_c + off_c, fit_c, fit_r)

        buf.append("\x1b[?2026l")
        sys.stdout.write("".join(buf))
        sys.stdout.flush()

    @staticmethod
    def _utf8_expected_len(b0: int) -> int:
        if b0 < 0x80:
            return 1
        if 0xC2 <= b0 <= 0xDF:
            return 2
        if 0xE0 <= b0 <= 0xEF:
            return 3
        if 0xF0 <= b0 <= 0xF4:
            return 4
        return 1

    def read_key(self, timeout_s: float = 0.1) -> str | None:
        if not self._is_tty:
            time.sleep(timeout_s)
            return None
        fd = sys.stdin.fileno()
        r, _, _ = select.select([sys.stdin], [], [], timeout_s)
        if not r:
            return None
        first = os.read(fd, 1)
        if not first:
            return None
        b0 = first[0]
        if b0 == 0x1B:
            seq = first
            while select.select([sys.stdin], [], [], 0.01)[0]:
                more = os.read(fd, 1)
                if not more:
                    break
                seq += more
                if len(seq) >= 6:
                    break
            return seq.decode("latin1", errors="ignore")

        buf = bytearray(first)
        need = self._utf8_expected_len(b0) - 1
        for _ in range(need):
            if select.select([sys.stdin], [], [], 0.02)[0]:
                nxt = os.read(fd, 1)
                if nxt:
                    buf.extend(nxt)
        # Drain multi-character Chinese IME commits or clipboard paste bursts cleanly.
        if b0 >= 0x20 and b0 != 0x7F:
            while len(buf) < 256 and select.select([sys.stdin], [], [], 0.005)[0]:
                nxt = os.read(fd, 1)
                if not nxt:
                    break
                nb = nxt[0]
                if nb < 0x20 or nb == 0x7F:
                    # Preserve trailing control byte? Avoid swallowing Enter/Esc in short burst.
                    if nb in (0x0D, 0x0A):
                        break
                    break
                buf.extend(nxt)
                extra = self._utf8_expected_len(nb) - 1
                for _ in range(extra):
                    if select.select([sys.stdin], [], [], 0.02)[0]:
                        c2 = os.read(fd, 1)
                        if c2:
                            buf.extend(c2)
        return buf.decode("utf-8", errors="ignore")


def watch_job_dir(
    job_dir: str | Path,
    *,
    follow: bool = True,
    refresh_hz: float = 6.0,
    graphics_mode: str = "auto",
    lang: str = "en",
) -> dict[str, Any] | None:
    """Display the retro pixel HUD for an existing or running job directory."""
    jd = Path(job_dir).expanduser().resolve()
    state = poll_job_dir(jd)
    preview_img = load_preview_image(state)
    last_mtime = state.preview_mtime
    active_gfx = detect_graphics_protocol(graphics_mode)
    eff_lang = normalize_lang(lang)

    if not follow or not (sys.stdin.isatty() and sys.stdout.isatty()):
        cols, rows = (100, 30)
        try:
            sz = os.get_terminal_size()
            cols, rows = sz.columns, sz.lines
        except OSError:
            pass
        sys.stdout.write(render_hud_frame(state, cols, rows, preview_img=preview_img, lang=eff_lang) + "\n")
        sys.stdout.flush()
        return state.result

    interval = max(0.05, 1.0 / max(1.0, float(refresh_hz)))
    with TerminalScreen() as scr:
        while True:
            state = poll_job_dir(jd, state)
            if state.preview_mtime > last_mtime or (preview_img is None and state.preview_path is not None):
                preview_img = load_preview_image(state)
                last_mtime = state.preview_mtime
            cols, rows = scr.size()
            use_kitty = active_gfx == "kitty" and preview_img is not None
            overlay = None
            if use_kitty:
                tr_r, lc, bc, br = hud_canvas_rect(cols, rows)
                overlay = (preview_img, tr_r, lc, bc, br, (str(state.preview_path), state.preview_mtime))
            scr.draw(
                render_hud_frame(state, cols, rows, preview_img=preview_img, blank_canvas=use_kitty, lang=eff_lang),
                kitty_overlay=overlay,
            )
            key = scr.read_key(interval)
            if key in ("q", "Q"):
                break
            if key in ("g", "G"):
                active_gfx = "halfblock" if active_gfx == "kitty" else "kitty"
            if key in ("l", "L"):
                eff_lang = next_lang(eff_lang)
            if key in ("c", "C"):
                write_cancel_request(jd, "watch_cancel")
            if state.status in ("SUCCEEDED", "FAILED", "OOM", "CANCELLED") and key is None:
                continue
    return state.result


def run_job_with_hud(
    supervisor: WorkerSupervisor,
    spec: JobSpec,
    *,
    refresh_hz: float = 6.0,
    hold_on_finish_s: float = 0.0,
    stay_on_finish: bool = False,
    graphics_mode: str = "auto",
    lang: str = "en",
    **run_kwargs: Any,
) -> JobResult:
    """Execute a job via WorkerSupervisor while rendering the live retro pixel HUD."""
    jd = Path(spec.output["directory"]).expanduser().resolve()
    box: dict[str, Any] = {"result": None, "error": None}
    done = threading.Event()
    active_gfx = detect_graphics_protocol(graphics_mode)
    eff_lang = normalize_lang(lang)

    def _runner() -> None:
        try:
            box["result"] = supervisor.run_job(spec, **run_kwargs)
        except Exception as exc:
            box["error"] = exc
        finally:
            done.set()

    th = threading.Thread(target=_runner, daemon=True)
    th.start()

    state = JobTelemetryState(
        job_dir=jd,
        job_id=spec.job_id,
        operation=spec.operation,
        family=str(spec.model.get("family", spec.operation)),
        total_steps=int(spec.sampling.get("steps", 0) or 0),
    )
    preview_img: Image.Image | None = None
    last_mtime = 0.0
    interval = max(0.05, 1.0 / max(1.0, float(refresh_hz)))

    with TerminalScreen() as scr:
        while not done.is_set():
            state = poll_job_dir(jd, state)
            if state.preview_mtime > last_mtime or (preview_img is None and state.preview_path is not None):
                preview_img = load_preview_image(state)
                last_mtime = state.preview_mtime
            cols, rows = scr.size()
            use_kitty = active_gfx == "kitty" and preview_img is not None
            overlay = None
            if use_kitty:
                tr_r, lc, bc, br = hud_canvas_rect(cols, rows)
                overlay = (preview_img, tr_r, lc, bc, br, (str(state.preview_path), state.preview_mtime))
            scr.draw(
                render_hud_frame(state, cols, rows, preview_img=preview_img, blank_canvas=use_kitty, lang=eff_lang),
                kitty_overlay=overlay,
            )
            key = scr.read_key(interval)
            if key in ("g", "G"):
                active_gfx = "halfblock" if active_gfx == "kitty" else "kitty"
            elif key in ("l", "L"):
                eff_lang = next_lang(eff_lang)
            elif key in ("c", "C"):
                write_cancel_request(jd, "hud_cancel")
            elif key in ("q", "Q"):
                write_cancel_request(jd, "hud_quit_cancel")
        th.join(timeout=2.0)
        state = poll_job_dir(jd, state)
        preview_img = load_preview_image(state) or preview_img
        done_hint = f" {C_MINT}{tr(eff_lang, 'hud_done_footer')}{C_RESET}" if stay_on_finish else None
        cols, rows = scr.size()
        use_kitty = active_gfx == "kitty" and preview_img is not None
        overlay = None
        if use_kitty:
            tr_r, lc, bc, br = hud_canvas_rect(cols, rows)
            overlay = (preview_img, tr_r, lc, bc, br, (str(state.preview_path), state.preview_mtime))
        scr.draw(
            render_hud_frame(
                state,
                cols,
                rows,
                preview_img=preview_img,
                footer_hint=done_hint,
                blank_canvas=use_kitty,
                lang=eff_lang,
            ),
            kitty_overlay=overlay,
        )
        if stay_on_finish:
            while True:
                key = scr.read_key(0.25)
                if key in ("g", "G") or key in ("l", "L"):
                    if key in ("g", "G"):
                        active_gfx = "halfblock" if active_gfx == "kitty" else "kitty"
                    else:
                        eff_lang = next_lang(eff_lang)
                    done_hint = f" {C_MINT}{tr(eff_lang, 'hud_done_footer')}{C_RESET}"
                    cols, rows = scr.size()
                    use_kitty = active_gfx == "kitty" and preview_img is not None
                    overlay = (
                        (preview_img, *hud_canvas_rect(cols, rows), (str(state.preview_path), state.preview_mtime))
                        if use_kitty
                        else None
                    )
                    scr.draw(
                        render_hud_frame(
                            state,
                            cols,
                            rows,
                            preview_img=preview_img,
                            footer_hint=done_hint,
                            blank_canvas=use_kitty,
                            lang=eff_lang,
                        ),
                        kitty_overlay=overlay,
                    )
                elif key in ("q", "Q", "\r", "\n"):
                    break
        elif hold_on_finish_s > 0.0:
            scr.read_key(hold_on_finish_s)

    if box["error"] is not None:
        raise box["error"]
    assert isinstance(box["result"], JobResult)
    return box["result"]

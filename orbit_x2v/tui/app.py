"""Unified single-screen OrbitX2V TUI console (EN/ZH/JA, multi-family, Kitty Graphics)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from typing import Any

from PIL import Image

from ..core.contracts import JobResult, JobSpec
from ..worker.supervisor import WorkerSupervisor
from .hud import (
    C_AMBER,
    C_BOLD,
    C_CORAL,
    C_DIM,
    C_FRAME,
    C_MINT,
    C_RESET,
    C_SEL_BG,
    C_TEXT,
    JobTelemetryState,
    TerminalScreen,
    char_display_width,
    clip_plain,
    load_preview_image,
    make_standby_pixel_image,
    pad_ansi,
    pixel_bar,
    poll_job_dir,
    render_hud_frame,
    visible_len,
    write_cancel_request,
)
from .i18n import next_lang, normalize_lang, tr
from .preview import detect_graphics_protocol, render_rgb_halfblocks

SIZE_PRESETS: list[tuple[int, int]] = [
    (832, 480),
    (960, 544),
    (1024, 576),
    (1280, 720),
    (1920, 1088),
]
FRAME_PRESETS: list[int] = [25, 49, 56, 73, 97, 124]
STEP_PRESETS: list[int] = [4, 6, 8, 12, 20, 30]
VRAM_PRESETS: list[float] = [10.0, 12.0, 16.0, 18.0, 20.0, 22.0, 24.0, 32.0, 48.0]
CACHE_PRESETS: list[float] = [0.0, 0.10, 0.15, 0.20, 0.25]
PREVIEW_MODES: list[str] = ["single", "strip"]

# (family_id, display_name, headless_worker_ready, supports_audio)
MODEL_FAMILIES: list[tuple[str, str, bool, bool]] = [
    ("minimini-h3", "MiniMax-H3", True, True),
    ("ltx25", "LTX-2.5", True, True),
    ("hunyuan15", "Hunyuan1.5", True, False),
    ("wan22", "Wan2.2", True, False),
]
FAMILY_MAP: dict[str, tuple[str, bool, bool]] = {fid: (name, ready, av) for fid, name, ready, av in MODEL_FAMILIES}

TASK_USER: list[str] = ["t2v", "i2v"]
TASK_DEV: list[str] = ["t2v", "i2v", "dev_smoke", "dev_probe"]

ROW_LABELS = [
    "FAMILY",
    "TASK",
    "CKPT",
    "PROMPT",
    "FRAME0",
    "SIZE",
    "FRAMES",
    "STEPS",
    "SEED",
    "GPU",
    "VRAM",
    "SAGE",
    "CACHE",
    "VIEW",
    "COMFY",
    "RUN",
]
RUN_ROW_IDX = len(ROW_LABELS) - 1  # 15


def detect_checkpoint_profile(path: str) -> dict[str, Any] | None:
    """Infer family, derivative variant tag, and sensible default steps/size from filename."""
    name = Path(str(path)).name.lower()
    if not name:
        return None
    if "triprism" in name or "fasth3" in name or "fast_h3" in name:
        is_4s = ("4step" in name or "4-step" in name or "preview" in name) and "omni" not in name
        return {
            "family": "minimini-h3",
            "variant": "TriPrism 4s" if is_4s else "TriPrism 8s",
            "steps": 4 if is_4s else 8,
            "size": (960, 544),
            "frames": 65,
        }
    if "ref2va" in name:
        return {"family": "minimini-h3", "variant": "Ref2VA", "steps": 20, "task": "i2v"}
    if "regen" in name:
        return {"family": "minimini-h3", "variant": "Regen2K", "steps": 4}
    if any(k in name for k in ("minimax", "minimini", "h3")):
        return {"family": "minimini-h3", "variant": "FL2VA/T2VA", "steps": 20, "size": (832, 480), "frames": 56}
    if "ltx" in name:
        is_dist = "distilled" in name
        return {
            "family": "ltx25",
            "variant": "22B Distilled" if is_dist else "22B",
            "steps": 8 if is_dist else 20,
            "size": (768, 448),
            "frames": 65,
        }
    if "hunyuan" in name or "hy15" in name or "hy1.5" in name:
        is_dist = "distilled" in name
        return {
            "family": "hunyuan15",
            "variant": "480p Distilled" if is_dist else "480p",
            "steps": 8 if is_dist else 20,
            "size": (832, 480),
            "frames": 49,
        }
    if "wan" in name:
        return {
            "family": "wan22",
            "variant": "14B Dual-Expert" if ("high_noise" in name or "low_noise" in name) else "14B",
            "steps": 12,
            "size": (832, 480),
            "frames": 49,
        }
    return None


def detect_checkpoint_family(path: str) -> str | None:
    """Infer model family id from checkpoint filename."""
    prof = detect_checkpoint_profile(path)
    return str(prof["family"]) if prof is not None else None


def _family_display(family_id: str, checkpoint: str = "") -> str:
    info = FAMILY_MAP.get(family_id)
    if info is None:
        return family_id
    name = info[0]
    prof = detect_checkpoint_profile(checkpoint) if checkpoint else None
    if prof is not None and prof["family"] == family_id and prof.get("variant"):
        return f"{name} · {prof['variant']}"
    return name


def _family_ready(family_id: str) -> bool:
    info = FAMILY_MAP.get(family_id)
    return bool(info and info[1])


def _task_display(state: "LauncherState") -> str:
    if state.task == "dev_smoke":
        return tr(state.lang, "task_dev_smoke")
    if state.task == "dev_probe":
        return tr(state.lang, "task_dev_probe")
    info = FAMILY_MAP.get(state.family)
    is_av = bool(info and info[2])
    if state.task == "i2v":
        return tr(state.lang, "task_fl2va" if is_av else "task_i2v")
    return tr(state.lang, "task_t2va" if is_av else "task_t2v")


def discover_local_gpus() -> list[tuple[str, str]]:
    """Discover physical GPUs via nvidia-smi without importing torch."""
    gpus: list[tuple[str, str]] = []
    if shutil.which("nvidia-smi") is not None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue
                idx_s, name, mem_mib = parts[0], parts[1], parts[2]
                short_name = name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
                try:
                    gb = int(round(float(mem_mib) / 1024.0))
                    label = f"cuda:{idx_s} ({short_name} {gb}G)"
                except ValueError:
                    label = f"cuda:{idx_s} ({short_name})"
                gpus.append((f"cuda:{idx_s}", label))
        except Exception:
            gpus = []
    if not gpus:
        gpus.append(("cuda:0", "cuda:0"))
    gpus.append(("cpu", "__CPU__"))
    return gpus


def discover_local_checkpoints(search_dirs: list[str | Path] | None = None) -> list[str]:
    """Find candidate ``.safetensors`` checkpoints in common model directories."""
    roots: list[Path] = []
    if search_dirs:
        roots.extend(Path(d).expanduser() for d in search_dirs if d)
    env_dir = os.environ.get("ORBIT_MODELS_DIR", "").strip()
    if env_dir:
        roots.append(Path(env_dir).expanduser())
    cwd = Path.cwd()
    roots.extend([cwd / "models", cwd / "models_nvme", Path.home() / "models"])

    found: list[str] = []
    seen: set[str] = set()
    subdirs = ("", "diffusion_models", "diffusion_models_pruned", "patch055", "checkpoints")
    for root in roots:
        if not root.is_dir():
            continue
        for sub in subdirs:
            d = root / sub if sub else root
            if not d.is_dir():
                continue
            try:
                for p in sorted(d.iterdir()):
                    if p.is_file() and p.suffix == ".safetensors":
                        sp = str(p.resolve())
                        if sp not in seen:
                            seen.add(sp)
                            found.append(sp)
            except OSError:
                continue
        if len(found) >= 32:
            break
    return found[:32]


def detect_comfyui_dir(explicit: str | None = None) -> str:
    if explicit:
        return str(Path(explicit).expanduser())
    env_c = os.environ.get("ORBIT_COMFYUI_DIR", "").strip()
    if env_c:
        return env_c
    for cand in (Path.cwd() / "ComfyUI", Path.cwd().parent / "ComfyUI"):
        if cand.is_dir():
            return str(cand.resolve())
    return ""


@dataclass
class LauncherState:
    checkpoints: list[str] = field(default_factory=list)
    gpus: list[tuple[str, str]] = field(default_factory=lambda: [("cuda:0", "cuda:0"), ("cpu", "__CPU__")])
    dev_mode: bool = False
    family: str = "minimini-h3"
    task: str = "t2v"
    checkpoint: str = ""
    prompt: str = "A quiet night train station platform under warm glowing amber lanterns, soft mist, anime style."
    first_frame: str = ""
    width: int = 832
    height: int = 480
    frames: int = 56
    steps_val: int = 20
    seed: int = 42
    device: str = "cuda:0"
    vram_gb: float = 24.0
    sage_fp8: bool = True
    step_cache: float = 0.0
    preview_mode: str = "single"
    graphics_mode: str = "auto"
    lang: str = "en"
    comfyui_dir: str = ""
    models_dir: str = ""
    clip_name: str = ""
    video_vae: str = ""
    audio_vae: str = ""
    save_preview_history: bool = False
    out_root: str = "./outputs/orbit_tui"
    cursor: int = 0
    editing: bool = False
    edit_buffer: str = ""
    edit_cursor: int = 0
    fullscreen_hud: bool = False
    notice: str = ""
    last_job_summary: str = ""
    running_job_dir: Path | None = None

    def __post_init__(self) -> None:
        self.lang = normalize_lang(self.lang)
        if not self.notice:
            self.notice = tr(self.lang, "ready")

    @property
    def fields_count(self) -> int:
        return len(ROW_LABELS)

    def available_tasks(self) -> list[str]:
        return TASK_DEV if self.dev_mode else TASK_USER

    def gpu_label(self) -> str:
        for dev, lbl in self.gpus:
            if dev == self.device:
                return tr(self.lang, "cpu_label") if lbl == "__CPU__" else lbl
        return tr(self.lang, "cpu_label") if self.device == "cpu" else self.device

    def res_tuple(self) -> tuple[int, int, int]:
        return (int(self.width), int(self.height), int(self.frames))

    def steps(self) -> int:
        return int(self.steps_val)

    def vram_budget(self) -> float:
        return float(self.vram_gb)


def _sync_family_from_checkpoint(state: LauncherState) -> None:
    prof = detect_checkpoint_profile(state.checkpoint)
    if prof is None:
        return
    state.family = str(prof["family"])
    if prof.get("steps") is not None:
        state.steps_val = int(prof["steps"])
    if prof.get("task") in ("t2v", "i2v"):
        state.task = str(prof["task"])
    if prof.get("size") is not None:
        state.width, state.height = int(prof["size"][0]), int(prof["size"][1])
    if prof.get("frames") is not None:
        state.frames = int(prof["frames"])
    label = _family_display(state.family, state.checkpoint)
    state.notice = f"Detected: {label} (steps={state.steps_val})"


def launcher_state_from_job_spec(
    spec: JobSpec,
    *,
    models_dir: str | None = None,
    comfyui_dir: str | None = None,
    out_root: str | None = None,
    graphics_mode: str = "auto",
    lang: str = "en",
    dev_mode: bool = False,
) -> LauncherState:
    """Pre-fill the persistent TUI launcher form from an existing JobSpec v1."""
    eff_models = str(models_dir or spec.model.get("models_dir") or "").strip()
    eff_comfy = detect_comfyui_dir(comfyui_dir or spec.execution.get("comfyui_dir"))
    ckpts = discover_local_checkpoints([eff_models] if eff_models else None)
    spec_ckpt = str(spec.model.get("checkpoint", "")).strip()
    if spec_ckpt and spec_ckpt not in ckpts:
        ckpts.insert(0, spec_ckpt)

    gpus = discover_local_gpus()
    spec_dev = str(spec.execution.get("device", "cuda:0"))
    if all(d != spec_dev for d, _ in gpus):
        gpus.insert(0, (spec_dev, spec_dev))

    raw_fam = str(spec.model.get("family", "")).strip().lower()
    if raw_fam in ("h3", "minimax-h3", "minimini-h3"):
        family = "minimini-h3"
    elif raw_fam in FAMILY_MAP:
        family = raw_fam
    else:
        family = detect_checkpoint_family(spec_ckpt) or "minimini-h3"

    eff_dev_mode = bool(dev_mode)
    if spec.operation == "probe":
        task = "dev_probe"
        eff_dev_mode = True
    elif spec.operation == "synthetic_smoke":
        task = "dev_smoke"
        eff_dev_mode = True
    else:
        raw_task = str(spec.model.get("task", "")).strip().lower()
        has_ff = bool(str(spec.input.get("first_frame") or "").strip())
        task = "i2v" if (raw_task in ("fl2va", "i2v") or has_ff) else "t2v"

    eff_out_root = out_root
    if not eff_out_root:
        jd = Path(str(spec.output.get("directory", "./outputs/orbit_tui"))).expanduser()
        eff_out_root = str(jd.parent if jd.name == spec.job_id else jd)

    pm = str(spec.execution.get("preview_mode", "single")).strip().lower()
    if pm not in PREVIEW_MODES:
        pm = "single"

    return LauncherState(
        checkpoints=ckpts,
        gpus=gpus,
        dev_mode=eff_dev_mode,
        family=family,
        task=task,
        checkpoint=spec_ckpt or (ckpts[0] if ckpts else ""),
        prompt=str(spec.input.get("prompt", "")),
        first_frame=str(spec.input.get("first_frame") or ""),
        width=int(spec.sampling.get("width", 832)),
        height=int(spec.sampling.get("height", 480)),
        frames=int(spec.sampling.get("frames", 56)),
        steps_val=int(spec.sampling.get("steps", 20)),
        seed=int(spec.input.get("seed", 42)),
        device=spec_dev,
        vram_gb=float(spec.execution.get("vram_budget_gb", 24.0)),
        sage_fp8=bool(spec.execution.get("sage_fp8_attention", False)),
        step_cache=float(spec.execution.get("step_cache_thresh", 0.0)),
        preview_mode=pm,
        graphics_mode=str(graphics_mode or "auto"),
        lang=normalize_lang(lang),
        comfyui_dir=eff_comfy,
        models_dir=eff_models,
        clip_name=str(spec.model.get("clip_name") or ""),
        video_vae=str(spec.model.get("video_vae") or ""),
        audio_vae=str(spec.model.get("audio_vae") or ""),
        save_preview_history=bool(spec.execution.get("save_preview_history", False)),
        out_root=eff_out_root,
        cursor=RUN_ROW_IDX,
    )


def build_job_spec(state: LauncherState, *, job_id: str | None = None) -> JobSpec:
    """Build a validated JobSpec v1 from the single-screen launcher form."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
    jid = job_id or f"tui-{state.family}-{state.task}-{ts}"
    out_dir = Path(state.out_root).expanduser() / jid

    if state.task == "dev_probe":
        return JobSpec(
            job_id=jid,
            operation="probe",
            execution={"device": state.device, "preview": "on", "preview_mode": state.preview_mode},
            output={"directory": str(out_dir)},
        )
    if state.task == "dev_smoke":
        return JobSpec(
            job_id=jid,
            operation="synthetic_smoke",
            input={"seed": int(state.seed), "preview_demo_delay_s": 0.18},
            execution={"device": state.device, "preview": "on", "preview_mode": state.preview_mode},
            output={"directory": str(out_dir)},
        )

    info = FAMILY_MAP.get(state.family)
    is_av = bool(info and info[2])
    has_ff = state.task == "i2v" or bool(state.first_frame.strip())
    eff_model_task = ("fl2va" if has_ff else "t2va") if is_av else ("i2v" if has_ff else "t2v")
    model_cfg: dict[str, Any] = {
        "family": state.family,
        "checkpoint": state.checkpoint.strip(),
        "task": eff_model_task,
    }
    if state.models_dir.strip():
        model_cfg["models_dir"] = state.models_dir.strip()
    if state.clip_name.strip():
        model_cfg["clip_name"] = state.clip_name.strip()
    if state.video_vae.strip():
        model_cfg["video_vae"] = state.video_vae.strip()
    if state.audio_vae.strip():
        model_cfg["audio_vae"] = state.audio_vae.strip()

    inp: dict[str, Any] = {"prompt": state.prompt, "seed": int(state.seed)}
    if state.first_frame.strip():
        inp["first_frame"] = state.first_frame.strip()

    exec_cfg: dict[str, Any] = {
        "device": state.device,
        "vram_budget_gb": float(state.vram_gb),
        "sage_fp8_attention": bool(state.sage_fp8),
        "step_cache_thresh": float(state.step_cache),
        "preview": "on",
        "preview_mode": state.preview_mode,
        "save_preview_history": bool(state.save_preview_history),
    }
    if state.comfyui_dir.strip():
        exec_cfg["comfyui_dir"] = state.comfyui_dir.strip()

    return JobSpec(
        job_id=jid,
        operation="generate",
        model=model_cfg,
        input=inp,
        sampling={
            "width": int(state.width),
            "height": int(state.height),
            "frames": int(state.frames),
            "steps": int(state.steps_val),
        },
        execution=exec_cfg,
        output={"directory": str(out_dir), "filename": "output.mp4"},
    )


def _form_rows(state: LauncherState) -> list[tuple[str, str]]:
    lg = state.lang
    ckpt_lbl = Path(state.checkpoint).name if state.checkpoint else tr(lg, "ckpt_none")
    ff_lbl = Path(state.first_frame).name if state.first_frame else tr(lg, "frame0_none")
    comfy_lbl = Path(state.comfyui_dir).name if state.comfyui_dir else tr(lg, "comfy_none")
    sc_lbl = f"{state.step_cache:.2f}" if state.step_cache > 0 else "OFF"
    gfx_lbl = "KITTY HD" if detect_graphics_protocol(state.graphics_mode) == "kitty" else "PIXEL"
    return [
        ("FAMILY", _family_display(state.family, state.checkpoint)),
        ("TASK", _task_display(state)),
        ("CKPT", ckpt_lbl),
        ("PROMPT", state.prompt or tr(lg, "prompt_none")),
        ("FRAME0", ff_lbl),
        ("SIZE", f"{state.width}x{state.height}"),
        ("FRAMES", f"{state.frames}"),
        ("STEPS", f"{state.steps_val}  {tr(lg, 'steps_suffix')}"),
        ("SEED", f"{state.seed}"),
        ("GPU", state.gpu_label()),
        ("VRAM", f"{state.vram_gb:g}G"),
        ("SAGE", "ON" if state.sage_fp8 else "OFF"),
        ("CACHE", sc_lbl),
        ("VIEW", f"{state.preview_mode} · {gfx_lbl}"),
        ("COMFY", comfy_lbl),
        ("RUN", "[ ▶ LAUNCH JOB ]"),
    ]


def _render_edit_bar(state: LauncherState, max_cols: int) -> str:
    """Render full-width CJK-safe inline editor bar horizontally scrolled around cursor."""
    lbl = ROW_LABELS[state.cursor]
    prefix = f" [EDIT {lbl}] "
    avail = max(8, max_cols - visible_len(prefix) - 1)
    buf = state.edit_buffer
    cur = max(0, min(len(buf), int(state.edit_cursor)))

    left_chars = list(buf[:cur])
    right_chars = list(buf[cur:])
    shown_left: list[str] = []
    used = 1
    for ch in reversed(left_chars):
        cw = char_display_width(ch)
        if used + cw > avail:
            break
        shown_left.append(ch)
        used += cw
    shown_left.reverse()
    shown_right: list[str] = []
    for ch in right_chars:
        cw = char_display_width(ch)
        if used + cw > avail:
            break
        shown_right.append(ch)
        used += cw
    left_s = "".join(shown_left)
    right_s = "".join(shown_right)
    return f"{C_SEL_BG}{C_AMBER}{prefix}{C_RESET}{C_SEL_BG}{C_TEXT}{left_s}{C_AMBER}█{C_TEXT}{right_s}{C_RESET}"


def launcher_canvas_rect(width: int, height: int, *, fullscreen_hud: bool = False) -> tuple[int, int, int, int]:
    """Return ``(top_row_1based, left_col_1based, canvas_cols, canvas_rows)`` for console preview."""
    if fullscreen_hud:
        from .hud import hud_canvas_rect

        return hud_canvas_rect(width, height)
    w = max(60, int(width))
    h = max(18, int(height))
    left_w = max(30, min(46, w // 2 - 4))
    right_w = w - left_w - 3
    body_h = max(12, h - 6)
    canvas_h = max(4, body_h - 6)
    canvas_w = max(20, right_w - 2)
    return 5, left_w + 4, canvas_w, canvas_h


def render_launcher_frame(
    state: LauncherState,
    hud_state: JobTelemetryState | None = None,
    width: int = 112,
    height: int = 32,
    *,
    preview_img: Image.Image | None = None,
    blank_canvas: bool = False,
) -> str:
    """Render the unified persistent console frame (pure string builder, testable headless)."""
    lg = normalize_lang(state.lang)
    if state.fullscreen_hud and hud_state is not None:
        fs_foot = f" {C_DIM}{tr(lg, 'console_fs_footer')}{C_RESET}"
        return render_hud_frame(
            hud_state,
            width,
            height,
            preview_img=preview_img,
            footer_hint=fs_foot,
            blank_canvas=blank_canvas,
            lang=lg,
        )

    w = max(60, int(width))
    h = max(18, int(height))
    left_w = max(30, min(46, w // 2 - 4))
    right_w = w - left_w - 3
    span = w - 2

    hdr_sep = f"{C_FRAME}╠{'═' * left_w}╩{'═' * right_w}╣{C_RESET}"
    mid_top = f"{C_FRAME}╠{'═' * left_w}╦{'═' * right_w}╣{C_RESET}"
    bot_b = f"{C_FRAME}╚{'═' * span}╝{C_RESET}"

    lines: list[str] = [f"{C_FRAME}╔{'═' * span}╗{C_RESET}"]
    gfx_tag = "KITTY" if detect_graphics_protocol(state.graphics_mode) == "kitty" else "PIXEL"
    title_l = f" {C_AMBER}█▓▒░{C_RESET} {C_BOLD}{C_TEXT}ORBIT·X2V{C_RESET} {C_FRAME}CONSOLE{C_RESET} {C_DIM}[{lg.upper()}|{gfx_tag}]{C_RESET}"
    status_txt = hud_state.status if hud_state is not None else "IDLE"
    title_r = f"{C_MINT}[{status_txt}]{C_RESET} {C_DIM}seed={state.seed}{C_RESET} "
    gap = max(1, span - visible_len(title_l) - visible_len(title_r))
    lines.append(f"{C_FRAME}║{C_RESET}{pad_ansi(title_l + (' ' * gap) + title_r, span)}{C_FRAME}║{C_RESET}")
    lines.append(mid_top)

    rows = _form_rows(state)
    body_h = max(12, h - 6)
    canvas_h = max(4, body_h - 6)
    canvas_w = max(20, right_w - 2)
    tick = hud_state.frame_tick if hud_state is not None else 0

    right_lines: list[str] = [f" {C_AMBER}▓ {tr(lg, 'preview')} ({state.preview_mode.upper()} · {gfx_tag}){C_RESET}"]
    if blank_canvas:
        for _ in range(canvas_h):
            right_lines.append(" " * right_w)
    else:
        img = preview_img if preview_img is not None else make_standby_pixel_image(canvas_w, canvas_h * 2, phase=tick)
        is_final = bool(hud_state is not None and hud_state.preview_final)
        art = render_rgb_halfblocks(img, canvas_w, canvas_h, pixelated=not is_final, preserve_aspect=True)
        for ln in art:
            right_lines.append(f" {ln}")

    if hud_state is not None:
        ratio = (hud_state.step / hud_state.total_steps) if hud_state.total_steps > 0 else (1.0 if hud_state.status == "SUCCEEDED" else 0.0)
        bw = max(8, min(20, right_w - 28))
        right_lines.append(f" {C_FRAME}{clip_plain(hud_state.stage.upper(), 8):<8}{C_RESET} {pixel_bar(ratio, bw)} {hud_state.step}/{hud_state.total_steps or '?'}")
        ram_s = f"{hud_state.host_avail_gib:.1f}G" if hud_state.host_avail_gib is not None else "--"
        rss_s = f"{hud_state.rss_mib:.0f}M" if hud_state.rss_mib is not None else "--"
        right_lines.append(f" {C_DIM}RAM:{C_RESET} {C_MINT}{ram_s}{C_RESET}  {C_DIM}RSS:{C_RESET} {C_TEXT}{rss_s}{C_RESET}  {C_AMBER}{hud_state.elapsed_s:.1f}s{C_RESET}")
        if hud_state.error:
            right_lines.append(f" {C_CORAL}ERR: {clip_plain(hud_state.error, right_w - 7)}{C_RESET}")
        elif hud_state.perf_line:
            right_lines.append(f" {C_DIM}{clip_plain(hud_state.perf_line, right_w - 3)}{C_RESET}")
        elif hud_state.output_mp4:
            right_lines.append(f" {C_MINT}OUT: {clip_plain(hud_state.output_mp4, right_w - 7)}{C_RESET}")
    else:
        right_lines.append(f" {C_DIM}{clip_plain(tr(lg, 'idle_hint'), right_w - 2)}{C_RESET}")
        if state.last_job_summary:
            right_lines.append(f" {C_MINT}{clip_plain(state.last_job_summary, right_w - 3)}{C_RESET}")

    left_lines: list[str] = [f" {C_AMBER}▓ {tr(lg, 'params')}{C_RESET}"]
    max_form_slots = max(3, body_h - 3)
    if len(rows) > max_form_slots:
        start = max(0, min(state.cursor - max_form_slots + 2, len(rows) - max_form_slots))
        visible_rows = list(enumerate(rows))[start : start + max_form_slots]
    else:
        visible_rows = list(enumerate(rows))

    for idx, (label, val) in visible_rows:
        selected = idx == state.cursor
        if label == "RUN":
            color = C_MINT if selected else C_FRAME
            prefix = "▶ " if selected else "  "
            txt = f" {color}{C_BOLD}{prefix}{val}{C_RESET}"
            left_lines.append(f"{C_SEL_BG if selected else ''}{pad_ansi(txt, left_w)}{C_RESET}")
        else:
            prefix = "▶" if selected else " "
            lbl_c = C_AMBER if selected else C_DIM
            val_s = clip_plain(val, left_w - 11)
            txt = f" {lbl_c}{prefix} {label:<6}{C_RESET} {C_TEXT}{val_s}{C_RESET}"
            left_lines.append(f"{C_SEL_BG if selected else ''}{pad_ansi(txt, left_w)}{C_RESET}")
    if len(left_lines) < body_h:
        left_lines.append("")
    if len(left_lines) < body_h:
        left_lines.append(f" {C_DIM}{clip_plain(state.notice, left_w - 2)}{C_RESET}")

    for i in range(body_h):
        lc = left_lines[i] if i < len(left_lines) else ""
        rc = right_lines[i] if i < len(right_lines) else ""
        lines.append(f"{C_FRAME}║{C_RESET}{pad_ansi(lc, left_w)}{C_FRAME}║{C_RESET}{pad_ansi(rc, right_w)}{C_FRAME}║{C_RESET}")

    lines.append(hdr_sep)
    if state.editing:
        foot = _render_edit_bar(state, span)
    else:
        foot = f" {C_DIM}{tr(lg, 'console_footer')}{C_RESET}"
    lines.append(f"{C_FRAME}║{C_RESET}{pad_ansi(foot, span)}{C_FRAME}║{C_RESET}")
    lines.append(bot_b)
    return "\n".join(lines)


def _step_list_index(items: list[Any], cur: Any, delta: int) -> Any:
    if not items:
        return cur
    if cur in items:
        return items[(items.index(cur) + delta) % len(items)]
    if delta > 0:
        for it in items:
            if it > cur:
                return it
        return items[0]
    for it in reversed(items):
        if it < cur:
            return it
    return items[-1]


def _apply_cycle(state: LauncherState, delta: int) -> None:
    idx = state.cursor
    if idx == 0:  # FAMILY
        fids = [fid for fid, _, _, _ in MODEL_FAMILIES]
        cur = fids.index(state.family) if state.family in fids else 0
        state.family = fids[(cur + delta) % len(fids)]
        if not _family_ready(state.family):
            name = FAMILY_MAP[state.family][0]
            key = "family_lingbot_cli" if state.family == "lingbot" else "family_comfy_only"
            state.notice = tr(state.lang, key, name=name)
        else:
            state.notice = tr(state.lang, "ready")
    elif idx == 1:  # TASK
        tasks = state.available_tasks()
        cur = tasks.index(state.task) if state.task in tasks else 0
        state.task = tasks[(cur + delta) % len(tasks)]
    elif idx == 2 and state.checkpoints:  # CKPT
        cur = state.checkpoints.index(state.checkpoint) if state.checkpoint in state.checkpoints else 0
        state.checkpoint = state.checkpoints[(cur + delta) % len(state.checkpoints)]
        _sync_family_from_checkpoint(state)
    elif idx == 5:  # SIZE
        w, h = _step_list_index(SIZE_PRESETS, (state.width, state.height), delta)
        state.width, state.height = int(w), int(h)
    elif idx == 6:  # FRAMES
        state.frames = int(_step_list_index(FRAME_PRESETS, state.frames, delta))
    elif idx == 7:  # STEPS
        state.steps_val = max(1, min(100, int(state.steps_val) + delta))
    elif idx == 8:  # SEED
        state.seed = max(0, int(state.seed) + delta)
    elif idx == 9 and state.gpus:  # GPU
        devs = [d for d, _ in state.gpus]
        cur = devs.index(state.device) if state.device in devs else 0
        state.device = devs[(cur + delta) % len(devs)]
    elif idx == 10:  # VRAM
        state.vram_gb = float(_step_list_index(VRAM_PRESETS, state.vram_gb, delta))
    elif idx == 11:  # SAGE
        state.sage_fp8 = not state.sage_fp8
    elif idx == 12:  # CACHE
        state.step_cache = float(_step_list_index(CACHE_PRESETS, round(state.step_cache, 2), delta))
    elif idx == 13:  # VIEW
        cur = PREVIEW_MODES.index(state.preview_mode) if state.preview_mode in PREVIEW_MODES else 0
        state.preview_mode = PREVIEW_MODES[(cur + delta) % len(PREVIEW_MODES)]


def _editable_field(idx: int) -> str | None:
    return {
        2: "checkpoint",
        3: "prompt",
        4: "first_frame",
        5: "size",
        6: "frames",
        7: "steps_val",
        8: "seed",
        10: "vram_gb",
        12: "step_cache",
        14: "comfyui_dir",
    }.get(idx)


def _current_edit_value(state: LauncherState, attr: str) -> str:
    if attr == "size":
        return f"{state.width}x{state.height}"
    if attr == "vram_gb":
        return f"{state.vram_gb:g}"
    if attr == "step_cache":
        return f"{state.step_cache:g}"
    return str(getattr(state, attr))


def _commit_edit_value(state: LauncherState, attr: str, raw: str) -> None:
    val = raw.strip()
    lg = state.lang
    if attr == "size":
        sep = "x" if "x" in val.lower() else ("*" if "*" in val else ",")
        parts = [p.strip() for p in val.lower().split(sep)]
        if len(parts) != 2:
            state.notice = tr(lg, "size_fmt_err")
            return
        try:
            w, h = int(parts[0]), int(parts[1])
            if w < 64 or h < 64:
                raise ValueError("too small")
            state.width, state.height = w, h
            state.notice = tr(lg, "updated_val", field="SIZE", val=f"{w}x{h}")
        except ValueError:
            state.notice = tr(lg, "size_int_err")
        return
    if attr in ("frames", "steps_val", "seed"):
        try:
            num = int(val)
            if attr == "seed" and num < 0:
                raise ValueError("neg")
            if attr in ("frames", "steps_val") and num <= 0:
                raise ValueError("nonpos")
            setattr(state, attr, num)
            state.notice = tr(lg, "updated_val", field=attr, val=num)
        except ValueError:
            state.notice = tr(lg, "int_err", field=attr)
        return
    if attr in ("vram_gb", "step_cache"):
        try:
            num_f = float(val)
            if attr == "vram_gb" and num_f <= 0:
                raise ValueError("nonpos")
            if attr == "step_cache" and num_f < 0:
                raise ValueError("neg")
            setattr(state, attr, num_f)
            state.notice = tr(lg, "updated_val", field=attr, val=f"{num_f:g}")
        except ValueError:
            state.notice = tr(lg, "num_err", field=attr)
        return
    setattr(state, attr, raw)
    if attr == "checkpoint":
        _sync_family_from_checkpoint(state)
    elif attr == "first_frame" and raw.strip() and state.task == "t2v":
        state.task = "i2v"
        state.notice = tr(lg, "updated", field=attr)
    else:
        state.notice = tr(lg, "updated", field=attr)


def _handle_edit_key(state: LauncherState, key: str) -> None:
    """Process a single key/IME burst while editing any text or numeric field."""
    if key in ("\r", "\n"):
        attr = _editable_field(state.cursor)
        if attr is not None:
            _commit_edit_value(state, attr, state.edit_buffer)
        state.editing = False
        return
    if key == "\x1b":
        state.editing = False
        state.notice = tr(state.lang, "edit_cancel")
        return
    if key == "\x15":  # Ctrl+U clear line
        state.edit_buffer = ""
        state.edit_cursor = 0
        return
    if key in ("\x7f", "\b"):
        if state.edit_cursor > 0:
            state.edit_buffer = state.edit_buffer[: state.edit_cursor - 1] + state.edit_buffer[state.edit_cursor :]
            state.edit_cursor -= 1
        return
    if key == "\x1b[3~":  # Delete
        if state.edit_cursor < len(state.edit_buffer):
            state.edit_buffer = state.edit_buffer[: state.edit_cursor] + state.edit_buffer[state.edit_cursor + 1 :]
        return
    if key == "\x1b[D":  # Left
        state.edit_cursor = max(0, state.edit_cursor - 1)
        return
    if key == "\x1b[C":  # Right
        state.edit_cursor = min(len(state.edit_buffer), state.edit_cursor + 1)
        return
    if key in ("\x1b[H", "\x1b[1~", "\x01"):  # Home / Ctrl+A
        state.edit_cursor = 0
        return
    if key in ("\x1b[F", "\x1b[4~", "\x05"):  # End / Ctrl+E
        state.edit_cursor = len(state.edit_buffer)
        return
    if key.startswith("\x1b"):
        return
    clean = "".join(ch for ch in key if ch.isprintable())
    if clean:
        state.edit_buffer = state.edit_buffer[: state.edit_cursor] + clean + state.edit_buffer[state.edit_cursor :]
        state.edit_cursor += len(clean)


def run_persistent_tui(
    *,
    models_dir: str | None = None,
    comfyui_dir: str | None = None,
    out_root: str = "./outputs/orbit_tui",
    refresh_hz: float = 8.0,
    initial_spec: JobSpec | None = None,
    auto_start: bool = False,
    malloc_trim: bool = False,
    graphics_mode: str = "auto",
    lang: str = "en",
    dev_mode: bool = False,
) -> JobResult | None:
    """Run the unified persistent console and return the last JobResult."""
    if initial_spec is not None:
        state = launcher_state_from_job_spec(
            initial_spec,
            models_dir=models_dir,
            comfyui_dir=comfyui_dir,
            out_root=out_root if out_root != "./outputs/orbit_tui" else None,
            graphics_mode=graphics_mode,
            lang=lang,
            dev_mode=dev_mode,
        )
    else:
        ckpts = discover_local_checkpoints([models_dir] if models_dir else None)
        gpus = discover_local_gpus()
        init_ckpt = ckpts[0] if ckpts else ""
        init_fam = detect_checkpoint_family(init_ckpt) or "minimini-h3"
        state = LauncherState(
            checkpoints=ckpts,
            gpus=gpus,
            dev_mode=bool(dev_mode),
            family=init_fam,
            task="t2v",
            checkpoint=init_ckpt,
            device=gpus[0][0],
            comfyui_dir=detect_comfyui_dir(comfyui_dir),
            models_dir=str(models_dir or ""),
            graphics_mode=str(graphics_mode or "auto"),
            lang=normalize_lang(lang),
            out_root=out_root,
        )
    supervisor = WorkerSupervisor()
    hud_state: JobTelemetryState | None = None
    preview_img: Image.Image | None = None
    last_mtime = 0.0
    active_thread: threading.Thread | None = None
    last_result: JobResult | None = None
    pending_initial = initial_spec if (initial_spec is not None and auto_start) else None

    def _launch(spec_override: JobSpec | None = None) -> None:
        nonlocal active_thread, hud_state, preview_img, last_mtime, last_result
        if active_thread is not None and active_thread.is_alive():
            state.notice = tr(state.lang, "running_busy")
            return
        if spec_override is None and state.task in ("t2v", "i2v") and not _family_ready(state.family):
            name = FAMILY_MAP.get(state.family, (state.family, False, False))[0]
            key = "family_lingbot_cli" if state.family == "lingbot" else "family_comfy_only"
            state.notice = tr(state.lang, key, name=name)
            return
        spec = spec_override if spec_override is not None else build_job_spec(state)
        errs = spec.validate()
        if errs:
            state.notice = tr(state.lang, "invalid_param", err=errs[0])
            return
        jd = Path(spec.output["directory"]).expanduser().resolve()
        state.running_job_dir = jd
        state.notice = tr(state.lang, "running_id", job_id=spec.job_id)
        preview_img = None
        last_mtime = 0.0
        hud_state = JobTelemetryState(
            job_dir=jd,
            job_id=spec.job_id,
            operation=spec.operation,
            family=str(spec.model.get("family", spec.operation)),
            total_steps=int(spec.sampling.get("steps", 0) or 0),
        )

        def _bg() -> None:
            nonlocal last_result
            try:
                res = supervisor.run_job(
                    spec,
                    comfyui_dir=state.comfyui_dir or None,
                    malloc_trim=bool(malloc_trim),
                )
                last_result = res
                state.last_job_summary = f"{tr(state.lang, 'last_prefix')} {res.status} ({res.job_id})"
                state.notice = tr(state.lang, "finished", status=res.status)
            except Exception as exc:
                last_result = JobResult(job_id=spec.job_id, status="FAILED", exit_code=2, error=str(exc))
                state.last_job_summary = f"{tr(state.lang, 'last_prefix')} ERROR ({exc})"
                state.notice = clip_plain(f"Error: {exc}", 38)

        active_thread = threading.Thread(target=_bg, daemon=True)
        active_thread.start()

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(render_launcher_frame(state, hud_state, 112, 32))
        return last_result

    interval = max(0.05, 1.0 / max(1.0, float(refresh_hz)))
    with TerminalScreen() as scr:
        if pending_initial is not None:
            _launch(pending_initial)
            pending_initial = None
        while True:
            if state.running_job_dir is not None and hud_state is not None:
                hud_state = poll_job_dir(state.running_job_dir, hud_state)
                if hud_state.preview_mtime > last_mtime or (preview_img is None and hud_state.preview_path is not None):
                    preview_img = load_preview_image(hud_state)
                    last_mtime = hud_state.preview_mtime

            cols, rows = scr.size()
            active_gfx = detect_graphics_protocol(state.graphics_mode)
            use_kitty = active_gfx == "kitty" and preview_img is not None
            overlay = None
            if use_kitty:
                tr_r, lc, bc, br = launcher_canvas_rect(cols, rows, fullscreen_hud=state.fullscreen_hud and hud_state is not None)
                ck = (str(hud_state.preview_path) if hud_state else "", last_mtime, state.fullscreen_hud)
                overlay = (preview_img, tr_r, lc, bc, br, ck)

            scr.draw(
                render_launcher_frame(state, hud_state, cols, rows, preview_img=preview_img, blank_canvas=use_kitty),
                kitty_overlay=overlay,
            )
            key = scr.read_key(interval)
            if key is None:
                continue

            if state.editing:
                _handle_edit_key(state, key)
                continue

            if key in ("q", "Q"):
                if active_thread is not None and active_thread.is_alive() and state.running_job_dir is not None:
                    write_cancel_request(state.running_job_dir, "tui_quit")
                    active_thread.join(timeout=2.0)
                break
            elif key == "\t":
                if hud_state is not None:
                    state.fullscreen_hud = not state.fullscreen_hud
                else:
                    state.notice = tr(state.lang, "need_job_fs")
            elif key in ("l", "L"):
                state.lang = next_lang(state.lang)
                state.notice = tr(state.lang, "lang_switched")
            elif key in ("g", "G"):
                cur_gfx = detect_graphics_protocol(state.graphics_mode)
                state.graphics_mode = "halfblock" if cur_gfx == "kitty" else "kitty"
                state.notice = tr(state.lang, "gfx_switched", mode=state.graphics_mode.upper())
            elif key in ("c", "C"):
                if state.running_job_dir is not None:
                    write_cancel_request(state.running_job_dir, "tui_cancel")
                    state.notice = tr(state.lang, "cancel_sent")
            elif key in ("r", "R"):
                _launch()
            elif key in ("n", "N"):
                state.seed = max(0, int(state.seed) + 1)
                _launch()
            elif key in ("[", "]"):
                if state.cursor == 7:
                    delta = -1 if key == "[" else +1
                    state.steps_val = int(_step_list_index(STEP_PRESETS, state.steps_val, delta))
            elif key in ("\x1b[A", "k", "K"):
                state.cursor = (state.cursor - 1) % state.fields_count
            elif key in ("\x1b[B", "j", "J"):
                state.cursor = (state.cursor + 1) % state.fields_count
            elif key in ("\x1b[D", "h", "H"):
                _apply_cycle(state, -1)
            elif key in ("\x1b[C", " "):
                _apply_cycle(state, +1)
            elif key in ("\r", "\n"):
                if state.cursor == RUN_ROW_IDX:
                    _launch()
                else:
                    attr = _editable_field(state.cursor)
                    if attr is not None:
                        state.edit_buffer = _current_edit_value(state, attr)
                        state.edit_cursor = len(state.edit_buffer)
                        state.editing = True
                        state.notice = tr(state.lang, "edit_prompt_hint", field=ROW_LABELS[state.cursor])
                    else:
                        _apply_cycle(state, +1)
    return last_result


def run_pixel_tui(
    *,
    models_dir: str | None = None,
    comfyui_dir: str | None = None,
    out_root: str = "./outputs/orbit_tui",
    refresh_hz: float = 8.0,
    graphics_mode: str = "auto",
    lang: str = "en",
    dev_mode: bool = False,
) -> int:
    """Backward-compatible wrapper returning integer exit status."""
    run_persistent_tui(
        models_dir=models_dir,
        comfyui_dir=comfyui_dir,
        out_root=out_root,
        refresh_hz=refresh_hz,
        graphics_mode=graphics_mode,
        lang=lang,
        dev_mode=dev_mode,
    )
    return 0

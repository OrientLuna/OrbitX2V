"""Unit and end-to-end tests for OrbitX2V v0.8 TUI, CJK editing, Kitty Graphics & latent preview."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import pytest

from orbit_x2v.core.contracts import JobSpec, JobStatus
from orbit_x2v.tui.app import (
    RUN_ROW_IDX,
    LauncherState,
    _apply_cycle,
    _handle_edit_key,
    build_job_spec,
    launcher_canvas_rect,
    launcher_state_from_job_spec,
    render_launcher_frame,
)
from orbit_x2v.tui.hud import JobTelemetryState, hud_canvas_rect, poll_job_dir, render_hud_frame, visible_len
from orbit_x2v.tui.preview import (
    detect_graphics_protocol,
    encode_kitty_png,
    fit_image_cells,
    kitty_clear_sequence,
    project_latent_to_rgb,
    render_rgb_halfblocks,
    save_preview_png_atomic,
)
from orbit_x2v.worker.supervisor import WorkerSupervisor


class _FakeNested:
    is_nested = True

    def __init__(self, video_arr: np.ndarray, audio_arr: np.ndarray) -> None:
        self._parts = (video_arr, audio_arr)

    def unbind(self):
        return self._parts


@pytest.mark.parametrize(
    ("family", "channels"),
    [
        ("minimini-h3", 24),
        ("wan22", 16),
        ("hunyuan15", 32),
        ("ltx25", 128),
        ("synthetic", 8),
    ],
)
def test_project_latent_to_rgb_families_and_speed(family: str, channels: int):
    rng = np.random.default_rng(7)
    x0 = rng.normal(0.0, 1.0, size=(1, channels, 5, 16, 24)).astype(np.float32)

    # Warm up once to avoid shared-runner cold-start jitter dominating the timing check.
    project_latent_to_rgb(x0, family=family, mode="single", target_width=64)

    t0 = time.perf_counter()
    img_single = project_latent_to_rgb(x0, family=family, mode="single", target_width=64)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert img_single.mode == "RGB"
    assert img_single.width == 64
    assert img_single.height % 2 == 0
    max_ms = 2000.0 if os.environ.get("CI") else 500.0
    assert dt_ms < max_ms

    img_strip = project_latent_to_rgb(x0, family=family, mode="strip", target_width=96)
    assert img_strip.mode == "RGB"
    assert img_strip.width > img_single.width


def test_project_latent_nested_av_tuple():
    rng = np.random.default_rng(42)
    vid = rng.normal(0.0, 1.0, size=(1, 24, 4, 12, 20)).astype(np.float32)
    aud = rng.normal(0.0, 1.0, size=(1, 32, 2, 20)).astype(np.float32)
    nested = _FakeNested(vid, aud)
    img = project_latent_to_rgb({"samples": nested}, family="minimini-h3", mode="single", target_width=60)
    assert img.mode == "RGB" and img.width == 60


def test_save_preview_atomic_symlink_and_halfblocks(tmp_path: Path):
    img = Image.new("RGB", (24, 16), (255, 176, 0))
    out = save_preview_png_atomic(img, tmp_path / "preview.png")
    assert out.is_file()

    victim = tmp_path / "victim.png"
    victim.write_bytes(b"keep")
    sym = tmp_path / "sym.png"
    sym.symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        save_preview_png_atomic(img, sym)
    assert victim.read_bytes() == b"keep"

    lines = render_rgb_halfblocks(img, 12, 6, pixelated=True)
    assert len(lines) == 6
    assert all("\x1b[38;2;" in ln and "▀" in ln and ln.endswith("\x1b[0m") for ln in lines)


def test_kitty_graphics_protocol_encoder_and_detection(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ORBIT_TUI_GRAPHICS", raising=False)
    monkeypatch.delenv("KITTY_WINDOW_ID", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("TERM_PROGRAM", raising=False)
    assert detect_graphics_protocol("auto") == "halfblock"
    assert detect_graphics_protocol("kitty") == "kitty"
    assert detect_graphics_protocol("halfblock") == "halfblock"

    monkeypatch.setenv("TERM", "xterm-kitty")
    assert detect_graphics_protocol("auto") == "kitty"

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("TERM_PROGRAM", "ghostty")
    assert detect_graphics_protocol("auto") == "kitty"

    off_c, off_r, fit_c, fit_r = fit_image_cells(832, 480, 80, 30, cell_aspect=2.0)
    assert 0 <= off_c < 80 and 0 <= off_r < 30
    assert 1 <= fit_c <= 80 and 1 <= fit_r <= 30

    # Large random image forces multi-chunk APC transmission (m=1 ... m=0).
    rng = np.random.default_rng(1)
    noisy = Image.fromarray(rng.integers(0, 255, size=(120, 200, 3), dtype=np.uint8), mode="RGB")
    seq = encode_kitty_png(noisy, cols=fit_c, rows=fit_r, image_id=7)
    assert seq.startswith("\x1b_Ga=T,f=100,i=7,q=2,")
    assert "C=1" in seq
    assert "m=1;" in seq and "m=0;" in seq
    assert seq.endswith("\x1b\\")
    assert kitty_clear_sequence(7) == "\x1b_Ga=d,d=i,i=7,q=2\x1b\\"
    assert kitty_clear_sequence() == "\x1b_Ga=d,d=A,q=2\x1b\\"


def test_task_list_hides_dev_modes_and_cjk_editing(tmp_path: Path):
    from orbit_x2v.tui.app import MODEL_FAMILIES, detect_checkpoint_family, detect_checkpoint_profile, discover_local_checkpoints

    assert all(ready for _, _, ready, _ in MODEL_FAMILIES)
    assert len(MODEL_FAMILIES) == 4
    assert detect_checkpoint_family("/models/minimini-h3-fl2va-svdq-v1.0.safetensors") == "minimini-h3"
    assert detect_checkpoint_family("/models/ltx-2.5-22b-distilled.safetensors") == "ltx25"
    assert detect_checkpoint_family("/models/wan2.2_t2v_high_noise_14B.safetensors") == "wan22"
    assert detect_checkpoint_family("/models/hunyuanvideo1.5_480p.safetensors") == "hunyuan15"
    assert detect_checkpoint_profile("/models/triprism_fullwidth_mixed_w6_w4_svdq32_distilled.safetensors")["steps"] == 8
    assert detect_checkpoint_profile("/models/orient_h3_ref2va_v101_pruned_patch.safetensors")["task"] == "i2v"

    # Discover patch055/ derivatives automatically
    p055 = tmp_path / "patch055"
    p055.mkdir()
    (p055 / "triprism_fullwidth_mixed_w6_w4_svdq32_distilled.safetensors").write_bytes(b"")
    found = discover_local_checkpoints([tmp_path])
    assert any("triprism" in f for f in found)

    ls = LauncherState(
        checkpoints=[
            str(tmp_path / "minimini-h3.safetensors"),
            str(tmp_path / "wan2.2_t2v_high_noise_14B.safetensors"),
        ],
        checkpoint=str(tmp_path / "minimini-h3.safetensors"),
        dev_mode=False,
        lang="en",
        out_root=str(tmp_path / "out"),
    )
    assert ls.available_tasks() == ["t2v", "i2v"]
    ls.dev_mode = True
    assert "dev_smoke" in ls.available_tasks() and "dev_probe" in ls.available_tasks()
    ls.dev_mode = False

    # Switching CKPT (index 2) to wan2.2 auto-updates FAMILY to wan22 & variant label & steps.
    ls.cursor = 2
    _apply_cycle(ls, +1)
    assert ls.family == "wan22"
    assert ls.steps_val == 12
    assert "Wan2.2 · 14B Dual-Expert" in render_launcher_frame(ls, None, 112, 32)
    # Switch back to minimini-h3 for build_job_spec check.
    _apply_cycle(ls, -1)
    assert ls.family == "minimini-h3"

    # Edit PROMPT (index 3) with multi-char Chinese IME burst, cursor move, delete, backspace.
    ls.cursor = 3
    ls.editing = True
    ls.edit_buffer = ""
    ls.edit_cursor = 0
    _handle_edit_key(ls, "末班车月台")
    assert ls.edit_buffer == "末班车月台" and ls.edit_cursor == 5
    _handle_edit_key(ls, "\x1b[D")  # before 台
    _handle_edit_key(ls, "暖灯")
    assert ls.edit_buffer == "末班车月暖灯台"
    _handle_edit_key(ls, "\x7f")  # backspace 灯
    assert ls.edit_buffer == "末班车月暖台"
    _handle_edit_key(ls, "\x1b[3~")  # delete 台
    assert ls.edit_buffer == "末班车月暖"
    _handle_edit_key(ls, "\r")
    assert ls.editing is False and ls.prompt == "末班车月暖"

    # Numeric direct edit on STEPS (index 7) and SIZE (index 5).
    ls.cursor = 7
    ls.editing = True
    ls.edit_buffer = "15"
    ls.edit_cursor = 2
    _handle_edit_key(ls, "\r")
    assert ls.steps_val == 15
    _apply_cycle(ls, +1)  # fine ±1
    assert ls.steps_val == 16

    ls.cursor = 5
    ls.editing = True
    ls.edit_buffer = "768x448"
    ls.edit_cursor = 7
    _handle_edit_key(ls, "\r")
    assert (ls.width, ls.height) == (768, 448)

    spec = build_job_spec(ls)
    assert spec.validate() == []
    assert spec.sampling["steps"] == 16
    assert spec.sampling["width"] == 768 and spec.sampling["height"] == 448
    assert spec.input["prompt"] == "末班车月暖"


def test_launcher_prefill_from_job_spec_and_fullscreen_toggle(tmp_path: Path):
    ckpt = tmp_path / "minimini-h3-test.safetensors"
    ckpt.write_bytes(b"")
    cli_spec = JobSpec(
        job_id="quick-h3-orig",
        operation="generate",
        model={
            "family": "minimini-h3",
            "checkpoint": str(ckpt),
            "models_dir": str(tmp_path),
            "clip_name": "custom_clip.safetensors",
        },
        input={"prompt": "夜间月台与列车", "seed": 77},
        sampling={"width": 768, "height": 448, "frames": 49, "steps": 14},
        execution={
            "device": "cuda:1",
            "vram_budget_gb": 18.0,
            "sage_fp8_attention": False,
            "step_cache_thresh": 0.15,
            "preview": "on",
            "preview_mode": "strip",
            "save_preview_history": True,
        },
        output={"directory": str(tmp_path / "quick-h3-orig"), "filename": "output.mp4"},
    )
    ls = launcher_state_from_job_spec(cli_spec, graphics_mode="kitty")
    assert ls.family == "minimini-h3"
    assert ls.task == "t2v"
    assert ls.lang == "en"
    assert ls.checkpoint == str(ckpt)
    assert ls.res_tuple() == (768, 448, 49)
    assert ls.steps() == 14
    assert ls.seed == 77
    assert ls.device == "cuda:1"
    assert ls.vram_budget() == 18.0
    assert ls.preview_mode == "strip"
    assert ls.save_preview_history is True
    assert ls.clip_name == "custom_clip.safetensors"
    assert ls.cursor == RUN_ROW_IDX

    retry_spec = build_job_spec(ls)
    assert retry_spec.validate() == []
    assert retry_spec.job_id != cli_spec.job_id
    assert retry_spec.sampling["steps"] == 14
    assert retry_spec.execution["vram_budget_gb"] == 18.0

    # SEED row (index 8) cycles +/-1
    ls.cursor = 8
    _apply_cycle(ls, +1)
    assert ls.seed == 78
    _apply_cycle(ls, -1)
    assert ls.seed == 77

    # Fullscreen HUD toggle (Tab)
    st = JobTelemetryState(job_dir=tmp_path, job_id="quick-h3-orig", family="minimini-h3", status="SUCCEEDED", step=14, total_steps=14)
    ls.fullscreen_hud = True
    fs = render_launcher_frame(ls, st, 100, 28, blank_canvas=True)
    assert "PIXEL HUD" in fs and "[Tab]" in fs
    assert hud_canvas_rect(100, 28) == launcher_canvas_rect(100, 28, fullscreen_hud=True)


def test_worker_synthetic_smoke_emits_live_preview(tmp_path: Path):
    sup = WorkerSupervisor(sample_interval_s=0.05)
    jd = tmp_path / "smoke_prev"
    res = sup.run_job(
        JobSpec(
            job_id="smoke-prev-01",
            operation="synthetic_smoke",
            input={"seed": 9},
            execution={"device": "cpu", "use_device_lock": False, "preview": "on", "preview_mode": "single"},
            output={"directory": str(jd)},
        )
    )
    assert res.status == JobStatus.SUCCEEDED.value
    assert (jd / "preview.png").is_file()
    evs = [json.loads(ln) for ln in (jd / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    prev_evs = [e for e in evs if e.get("event") == "step_preview"]
    assert len(prev_evs) == 6
    assert prev_evs[-1]["step"] == 6 and prev_evs[-1]["total"] == 6

    st = poll_job_dir(jd)
    assert st.step == 6 and st.total_steps == 6 and st.preview_path is not None


@pytest.mark.parametrize(("width", "height"), [(80, 20), (80, 24), (112, 32), (220, 58)])
def test_hud_and_launcher_exact_terminal_geometry_no_scroll_or_wrap(tmp_path: Path, width: int, height: int):
    st = JobTelemetryState(
        job_dir=tmp_path,
        job_id="中文测试-long-job-id-0123456789",
        family="minimini-h3",
        status="RUNNING",
        stage="denoise",
        step=3,
        total_steps=6,
        host_avail_gib=22.4,
        vram_free_gib=15.1,
        rss_mib=18400.0,
        perf_line="[orbit:perf] 中文日志测试 stage=attention fast_path=ON backend=sage_fp8 very_long_token=" + ("x" * 120),
    )
    img = Image.new("RGB", (832, 480), (255, 176, 0))
    for lg in ("en", "zh", "ja"):
        for blank in (False, True):
            hud_lines = render_hud_frame(st, width, height, preview_img=img, blank_canvas=blank, lang=lg).splitlines()
            assert len(hud_lines) == height
            assert all(visible_len(ln) == width for ln in hud_lines)

    ls = LauncherState(
        checkpoints=[str(tmp_path / "minimini-h3-中文模型.safetensors")],
        checkpoint=str(tmp_path / "minimini-h3-中文模型.safetensors"),
        prompt="末班车月台上的暖黄灯笼与薄雾，电影感动画风格。",
        family="minimini-h3",
        task="t2v",
        graphics_mode="kitty",
        out_root=str(tmp_path / "out"),
    )
    for lg in ("en", "zh", "ja"):
        ls.lang = lg
        for editing, blank in ((False, False), (True, True)):
            ls.editing = editing
            ls.cursor = 3
            ls.edit_buffer = "末班车月台上的暖黄灯笼与薄雾，这是一段非常长的中文提示词用于测试横向滚动与边框宽度"
            ls.edit_cursor = 18
            app_lines = render_launcher_frame(ls, st, width, height, preview_img=img, blank_canvas=blank).splitlines()
            assert len(app_lines) == height
            assert all(visible_len(ln) == width for ln in app_lines)


@pytest.mark.parametrize(
    "argv",
    [
        ["orbit-x2v", "job", "run", "--help"],
        ["orbit-x2v", "job", "quick", "--help"],
        ["orbit-x2v", "watch", "--help"],
        ["orbit-x2v", "tui", "--help"],
    ],
)
def test_cli_tui_commands_do_not_import_torch(argv: list[str]):
    code = (
        f"import sys; sys.argv={argv!r}; import orbit_x2v.cli as c; "
        "\ntry:\n c.main()\nexcept SystemExit as e:\n assert e.code == 0\n"
        "assert 'torch' not in sys.modules"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert p.returncode == 0, f"stdout={p.stdout}\nstderr={p.stderr}"
    assert "--graphics" in p.stdout
    assert "--lang" in p.stdout
    if "tui" in argv:
        assert "--dev" in p.stdout
    if "job" in argv:
        assert "--stay" in p.stdout and "--no-stay" in p.stdout


@pytest.mark.parametrize(
    ("family", "runner_name"),
    [
        ("minimini-h3", "run_h3_family"),
        ("ltx25", "run_ltx25_family"),
        ("hunyuan15", "run_hunyuan15_family"),
        ("wan22", "run_wan22_family"),
    ],
)
def test_worker_entrypoint_dispatches_all_four_families(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str, runner_name: str
):
    from orbit_x2v.backends.torch_runtime import TorchRuntime
    from orbit_x2v.comfy_bridge import runners as runners_mod
    from orbit_x2v.core.contracts import Ownership
    from orbit_x2v.worker.entrypoint import _run_generate
    from orbit_x2v.worker.protocol import EventLog

    called = {}

    def _fake(spec, job_dir, out_mp4, **kwargs):
        called["family"] = family
        return {"output_mp4": str(out_mp4), "family": family, "peak_vram_gb": 12.3, "total_time_s": 4.5}

    monkeypatch.setattr(runners_mod, runner_name, _fake)
    spec = JobSpec(
        job_id=f"disp-{family}",
        operation="generate",
        model={"family": family, "checkpoint": str(tmp_path / "m.safetensors")},
        execution={"comfyui_dir": str(tmp_path)},
        output={"directory": str(tmp_path), "filename": "out.mp4"},
    )
    out = _run_generate(spec, tmp_path, EventLog(tmp_path / "events.jsonl"), TorchRuntime(ownership=Ownership.WORKER_OWNED))
    assert called["family"] == family
    assert out["family"] == family


def test_run_h3_family_routes_fast_video_vae_to_decode_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace
    from orbit_x2v.comfy_bridge import legacy as legacy_mod
    from orbit_x2v.comfy_bridge.runners import run_h3_family

    models_dir = tmp_path / "models"
    (models_dir / "diffusion_models").mkdir(parents=True)
    fast_dir = models_dir / "regen_2k" / "vae_fast"
    fast_dir.mkdir(parents=True)
    ckpt = models_dir / "diffusion_models" / "minimini-h3-fl2va-svdq-v1.0.safetensors"
    ckpt.write_bytes(b"")
    fast_vae = fast_dir / "fast_h3_vae_noncausal_24l_bf16.safetensors"
    fast_vae.write_bytes(b"")

    captured: dict[str, object] = {}

    class _FakeRunner:
        def generate(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                torch_peak_allocated_mb=10240.0,
                torch_peak_reserved_mb=11264.0,
                total_seconds=12.3,
                stage1_encode_s=1.0,
                stage2_denoise_s=9.0,
                stage3_decode_s=2.3,
                cache_skipped_steps=0,
                cache_total_steps=20,
                sage_fp8=True,
            )

    monkeypatch.setattr(legacy_mod, "create_h3_runner_v07", lambda **kwargs: _FakeRunner())

    spec = JobSpec(
        job_id="fastvae-route",
        operation="generate",
        model={
            "family": "minimini-h3",
            "checkpoint": str(ckpt),
            "models_dir": str(models_dir),
            "video_vae": "fast_h3_vae_noncausal_24l_bf16.safetensors",
        },
        input={"prompt": "test", "seed": 42},
        sampling={"width": 832, "height": 480, "frames": 25, "steps": 12},
        execution={"comfyui_dir": str(tmp_path), "sage_fp8_attention": True},
        output={"directory": str(tmp_path), "filename": "out.mp4"},
    )
    out = run_h3_family(spec, tmp_path, tmp_path / "out.mp4", comfyui_dir=str(tmp_path))
    assert captured["video_vae_name"] == "minimax_h3_video_vae_fp16.safetensors"
    assert captured["fast_video_vae_path"] == str(fast_vae)
    assert out["perf_line"].startswith("[orbit:perf] stage=headless_run fast_path=ON")
    assert "fast_vae=1" in out["perf_line"]
    assert "sage_fp8=1" in out["perf_line"]


def test_emit_headless_perf_line_declares_baseline_fallback():
    from orbit_x2v.comfy_bridge.runners import _emit_headless_perf_line
    from orbit_x2v.perf_telemetry import clear_perf_history

    clear_perf_history()
    line = _emit_headless_perf_line(
        family="hunyuan15",
        variant="480p_distilled",
        sage_fp8=False,
        step_cache_thresh=0.0,
        fast_vae=False,
        peak_vram_gib=11.5,
        enc_s=2.0,
        den_s=10.0,
        dec_s=3.0,
        total_s=15.0,
    )
    assert "fast_path=OFF" in line
    assert "backend=dense_sdpa" in line
    assert "fallback=baseline_dense" in line
    assert "family=hunyuan15" in line
    assert "peak_vram_gib=11.500" in line


def test_worker_entrypoint_captures_perf_lines_and_emits_perf_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from orbit_x2v.backends.torch_runtime import TorchRuntime
    from orbit_x2v.comfy_bridge import runners as runners_mod
    from orbit_x2v.core.contracts import Ownership
    from orbit_x2v.perf_telemetry import emit_perf_line
    from orbit_x2v.worker.entrypoint import _run_generate
    from orbit_x2v.worker.protocol import EventLog

    def _fake(spec, job_dir, out_mp4, **kwargs):
        emit_perf_line("attention", fast_path=True, backend="sage_fp8", fallback="none", patched_blocks=32)
        pl = emit_perf_line("headless_run", fast_path=True, backend="sage_fp8", fallback="none", family="minimini-h3")
        return {"output_mp4": str(out_mp4), "family": "minimini-h3", "perf_line": pl}

    monkeypatch.setattr(runners_mod, "run_h3_family", _fake)
    spec = JobSpec(
        job_id="perf-cap-01",
        operation="generate",
        model={"family": "minimini-h3", "checkpoint": str(tmp_path / "m.safetensors")},
        execution={"comfyui_dir": str(tmp_path)},
        output={"directory": str(tmp_path), "filename": "out.mp4"},
    )
    out = _run_generate(spec, tmp_path, EventLog(tmp_path / "events.jsonl"), TorchRuntime(ownership=Ownership.WORKER_OWNED))
    assert isinstance(out.get("perf_lines"), list) and len(out["perf_lines"]) == 2
    assert any("stage=attention" in pl for pl in out["perf_lines"])
    assert any("stage=headless_run" in pl for pl in out["perf_lines"])
    evs = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    perf_evs = [e for e in evs if e.get("event") == "perf"]
    assert len(perf_evs) == 2


def test_hud_poll_reads_perf_event_and_result_fallback(tmp_path: Path):
    from orbit_x2v.tui.hud import JobTelemetryState, poll_job_dir

    ev_path = tmp_path / "events.jsonl"
    pl = "[orbit:perf] stage=headless_run fast_path=ON backend=sage_fp8+fast_vae fallback=none family=minimini-h3"
    ev_path.write_text(json.dumps({"event": "perf", "line": pl}) + "\n", encoding="utf-8")
    st = JobTelemetryState(job_dir=tmp_path)
    poll_job_dir(tmp_path, st)
    assert st.perf_line == pl

    # Fallback to result.json outputs.perf_lines when no perf event exists
    jd2 = tmp_path / "fallback"
    jd2.mkdir()
    pl2 = "[orbit:perf] stage=headless_run fast_path=OFF backend=dense_sdpa fallback=baseline_dense family=ltx25"
    (jd2 / "result.json").write_text(
        json.dumps({"job_id": "x", "status": "SUCCEEDED", "exit_code": 0, "outputs": {"perf_lines": [pl2]}}),
        encoding="utf-8",
    )
    st2 = JobTelemetryState(job_dir=jd2)
    poll_job_dir(jd2, st2)
    assert st2.perf_line == pl2

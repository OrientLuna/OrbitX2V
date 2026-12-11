from __future__ import annotations

import shutil
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from orbit_x2v import cli
from orbit_x2v.dense import runner as runner_mod


def _make_test_mp4(path: Path, *, duration_s: float = 1.0, with_audio: bool = True) -> Path:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe unavailable")
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-v", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=128x96:rate=24:duration={duration_s}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={duration_s}"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-shortest"])
    else:
        cmd.append("-an")
    cmd.append(str(path))
    subprocess.check_call(cmd)
    return path


def test_load_video_tensor_and_audio_roundtrip(tmp_path: Path) -> None:
    vid_av = _make_test_mp4(tmp_path / "ref_av.mp4", duration_s=1.0, with_audio=True)
    frames, aud = runner_mod._load_video_tensor_and_audio(vid_av, target_fps=24, target_sr=32000)
    # 24 frames snaps down to MiniMax-H3 17k+5 grid -> 22 frames, audio trimmed to 22/24 s
    assert tuple(frames.shape) == (22, 96, 128, 3)
    assert frames.dtype == torch.float32
    assert float(frames.min()) >= 0.0 and float(frames.max()) <= 1.0
    assert aud is not None
    assert aud["sample_rate"] == 32000
    assert aud["waveform"].ndim == 3 and aud["waveform"].shape[:2] == (1, 2)
    expected_samples = int(round((22.0 / 24.0) * 32000.0))
    assert abs(int(aud["waveform"].shape[2]) - expected_samples) <= 16

    frames_raw, aud_raw = runner_mod._load_video_tensor_and_audio(
        vid_av, target_fps=24, target_sr=32000, align_h3_grid=False
    )
    assert tuple(frames_raw.shape) == (24, 96, 128, 3)
    assert aud_raw is not None and abs(int(aud_raw["waveform"].shape[2]) - 32000) <= 64

    frames_no_aud, no_aud = runner_mod._load_video_tensor_and_audio(
        vid_av, target_fps=24, max_frames=10, include_audio=False
    )
    assert tuple(frames_no_aud.shape) == (5, 96, 128, 3)
    assert no_aud is None

    vid_silent = _make_test_mp4(tmp_path / "ref_silent.mp4", duration_s=1.0, with_audio=False)
    frames_s, aud_s = runner_mod._load_video_tensor_and_audio(vid_silent, target_fps=24)
    assert tuple(frames_s.shape) == (22, 96, 128, 3)
    assert aud_s is None

    vid_short = _make_test_mp4(tmp_path / "ref_short.mp4", duration_s=0.1, with_audio=False)
    with pytest.raises(ValueError, match="at least 5 frames"):
        runner_mod._load_video_tensor_and_audio(vid_short, target_fps=24)


def test_load_video_truncates_audio_to_aligned_video_duration(tmp_path: Path) -> None:
    vid_3s = _make_test_mp4(tmp_path / "ref_3s.mp4", duration_s=3.0, with_audio=True)
    frames, aud = runner_mod._load_video_tensor_and_audio(
        vid_3s, target_fps=24, target_sr=32000, max_frames=22, include_audio=True
    )
    assert tuple(frames.shape) == (22, 96, 128, 3)
    assert aud is not None
    expected_samples = int(round((22.0 / 24.0) * 32000.0))
    assert abs(int(aud["waveform"].shape[2]) - expected_samples) <= 16


def test_cli_dense_ref_video_flags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    class _FakeRunner:
        def __init__(self, **_kw):
            pass

        def generate(self, **kwargs):
            captured["generate"] = kwargs

            @dataclass
            class _DummyResult:
                output_mp4: str
                task: str

            return _DummyResult(
                output_mp4=str(kwargs["output_mp4"]),
                task=str(kwargs["task"]),
            )

        def close(self):
            pass

    monkeypatch.setattr(runner_mod, "MiniMaxH3Runner", _FakeRunner)

    ref1 = tmp_path / "v1.mp4"
    ref1.write_bytes(b"stub")
    out_mp4 = tmp_path / "out.mp4"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "orbit-x2v",
            "dense",
            "--unet", str(tmp_path / "u.safetensors"),
            "--ref-video", str(ref1),
            "--no-ref-video-audio",
            "--prompt", "<Video 1> walks through neon rain.",
            "--output", str(out_mp4),
        ],
    )
    cli.main()
    gen_kw = captured["generate"]
    assert gen_kw["task"] == "ref2va"
    assert gen_kw["ref_videos"] == [str(ref1)]
    assert gen_kw["include_ref_video_audio"] is False

    pi_path = tmp_path / "pi_h3.safetensors"
    pi_path.write_bytes(b"stub")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "orbit-x2v",
            "dense",
            "--unet", str(tmp_path / "u.safetensors"),
            "--ref-video", str(ref1),
            "--pi-h3-adapter", str(pi_path),
            "--no-pi-h3-dwd",
            "--pi-h3-skip-mismatched-lora",
            "--steps", "4",
            "--prompt", "<Video 1> runs.",
            "--output", str(out_mp4),
        ],
    )
    cli.main()
    pi_kw = captured["generate"]
    assert pi_kw["pi_h3_adapter"] == str(pi_path)
    assert pi_kw["pi_h3_dwd"] is False
    assert pi_kw["pi_h3_skip_mismatched_lora"] is True
    assert pi_kw["steps"] == 4

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "orbit-x2v",
            "dense",
            "--unet", str(tmp_path / "u.safetensors"),
            "--task", "image",
            "--ref-video", str(ref1),
            "--prompt", "test",
            "--output", str(tmp_path / "out.png"),
        ],
    )
    with pytest.raises(ValueError, match="--ref-video"):
        cli.main()


def test_runner_generate_forwards_ref_videos_and_audio(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    vid_av = _make_test_mp4(tmp_path / "clip.mp4", duration_s=1.0, with_audio=True)

    sentinel = RuntimeError("stop_after_stage1_ref2va_execute")
    recorded: dict[str, object] = {}

    class _FakeRef2VA:
        @classmethod
        def execute(cls, *args, **kwargs):
            recorded["args"] = args
            recorded["kwargs"] = kwargs
            raise sentinel

    comfy_cli_args = SimpleNamespace(args=SimpleNamespace(reserve_vram=0.0))
    comfy_mm = SimpleNamespace(
        EXTRA_RESERVED_VRAM=0,
        soft_empty_cache=lambda: None,
        unload_all_models=lambda: None,
    )
    comfy_pkg = SimpleNamespace(cli_args=comfy_cli_args, model_management=comfy_mm)
    nodes_audio = SimpleNamespace(vae_decode_audio=object())
    nodes_cs = SimpleNamespace(
        BasicGuider=object(),
        BasicScheduler=object(),
        KSamplerSelect=object(),
        RandomNoise=object(),
        SamplerCustomAdvanced=object(),
    )
    nodes_h3 = SimpleNamespace(
        MiniMaxH3ImageToVideo=object(),
        MiniMaxH3ReferenceToVideo=_FakeRef2VA,
    )
    comfy_extras_pkg = SimpleNamespace(
        nodes_audio=nodes_audio,
        nodes_custom_sampler=nodes_cs,
        nodes_minimax_h3=nodes_h3,
    )
    fake_modules = {
        "folder_paths": SimpleNamespace(get_full_path=lambda *_a, **_kw: None),
        "nodes": SimpleNamespace(),
        "comfy": comfy_pkg,
        "comfy.cli_args": comfy_cli_args,
        "comfy.model_management": comfy_mm,
        "comfy_extras": comfy_extras_pkg,
        "comfy_extras.nodes_audio": nodes_audio,
        "comfy_extras.nodes_custom_sampler": nodes_cs,
        "comfy_extras.nodes_minimax_h3": nodes_h3,
    }
    for mod_name, mod_obj in fake_modules.items():
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    fake_uma = types.ModuleType("orbit_x2v.uma")
    fake_uma.resolve_runtime_policy = lambda *_a, **_kw: SimpleNamespace(
        paradigm="discrete_offload",
        sequence_chunked_mlp=True,
    )
    monkeypatch.setitem(sys.modules, "orbit_x2v.uma", fake_uma)
    for sub_name in ("orbit_x2v.dense.fast_attention", "orbit_x2v.dense.step_cache", "orbit_x2v.dense.streaming"):
        sub_mod = types.ModuleType(sub_name)
        sub_mod.install_dense_sage_fp8 = lambda *a, **kw: None
        sub_mod.install_dense_step_cache = lambda *a, **kw: None
        sub_mod.FixedSlotBlockStreamer = object
        sub_mod.install_sequence_chunked_mlp = lambda *a, **kw: None
        monkeypatch.setitem(sys.modules, sub_name, sub_mod)

    r = runner_mod.MiniMaxH3Runner(comfyui_root=tmp_path, models_dir=tmp_path, vram_budget_gb=16.0)
    r.runtime = SimpleNamespace(
        is_available=lambda: False,
        backend_name="cpu",
        reset_peak_memory_stats=lambda *_a: None,
        max_memory_allocated=lambda *_a: 0,
        max_memory_reserved=lambda *_a: 0,
        empty_cache=lambda *_a: None,
    )
    r.device = "cpu"
    r.device_index = 0
    r._total_vram_gb = 16.0
    r._bootstrap = lambda: None
    r._clear_vram = lambda **_kw: None
    r._get_clip = lambda *_a, **_kw: "fake_clip"
    r._get_std_video_vae = lambda *_a, **_kw: "fake_vvae"
    r._get_audio_vae = lambda *_a, **_kw: recorded.setdefault("loaded_audio_vae", "fake_avae")

    with pytest.raises(RuntimeError, match="stop_after_stage1_ref2va_execute"):
        r.generate(
            unet_path=tmp_path / "ref2va.safetensors",
            prompt="<Video 1> runs forward.",
            output_mp4=tmp_path / "out.mp4",
            ref_videos=[vid_av],
            length=24,
        )

    assert recorded.get("loaded_audio_vae") == "fake_avae"
    kw = recorded["kwargs"]
    assert kw["audio_vae"] == "fake_avae"
    assert list(kw["ref_videos"].keys()) == ["ref_video_1"]
    assert tuple(kw["ref_videos"]["ref_video_1"].shape) == (22, 96, 128, 3)
    assert list(kw["ref_video_audios"].keys()) == ["ref_video_audio_1"]
    assert kw["ref_video_audios"]["ref_video_audio_1"]["sample_rate"] == 32000
    exp_samps = int(round((22.0 / 24.0) * 32000.0))
    assert abs(int(kw["ref_video_audios"]["ref_video_audio_1"]["waveform"].shape[2]) - exp_samps) <= 16

    with pytest.raises(ValueError, match="at most 3"):
        r.generate(
            unet_path=tmp_path / "ref2va.safetensors",
            prompt="test",
            output_mp4=tmp_path / "out.mp4",
            ref_videos=[vid_av, vid_av, vid_av, vid_av],
        )

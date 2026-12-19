"""Unit tests for v0.8 zero-torch discovery, placeholders, and agent-first playbooks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import pytest

from orbit_x2v.core.contracts import JobSpec
from orbit_x2v.core.discovery import (
    discover_comfyui_dir,
    discover_models_dir,
    expand_spec_placeholders,
    infer_checkpoint_defaults,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAYBOOKS_DIR = REPO_ROOT / "playbooks"


def test_discovery_module_is_zero_torch_zero_comfy():
    code = (
        "import sys; import orbit_x2v.core.discovery as d; "
        "assert 'torch' not in sys.modules; "
        "assert 'comfy' not in sys.modules; "
        "assert 'folder_paths' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"


def test_discover_dirs_env_and_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    models_d = tmp_path / "models"
    models_d.mkdir()
    comfy_d = tmp_path / "ComfyUI"
    (comfy_d / "comfy").mkdir(parents=True)

    monkeypatch.setenv("ORBIT_MODELS_DIR", str(models_d))
    monkeypatch.setenv("ORBIT_COMFYUI_DIR", str(comfy_d))

    assert discover_models_dir() == str(models_d.resolve())
    assert discover_comfyui_dir() == str(comfy_d.resolve())

    other_d = tmp_path / "other"
    other_d.mkdir()
    assert discover_models_dir(other_d) == str(other_d.resolve())
    assert discover_comfyui_dir(other_d) == str(other_d.resolve())


@pytest.mark.parametrize(
    ("name", "expected_family", "expected_steps"),
    [
        ("minimini-h3-fl2va-svdq-v1.0.safetensors", "minimini-h3", 20),
        ("triprism_fullwidth_mixed_w6_w4_svdq32_distilled.safetensors", "minimini-h3", 8),
        ("fasth3_preview_4step.safetensors", "minimini-h3", 4),
        ("orient_h3_regen2k_v101_pruned_patch.safetensors", "minimini-h3", 4),
        ("ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "ltx25", 8),
        ("ltx-2.5-22b-transformer.safetensors", "ltx25", 20),
        ("hunyuanvideo1.5_480p_t2v_cfg_distilled_fp8_scaled.safetensors", "hunyuan15", 8),
        ("wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors", "wan22", 12),
    ],
)
def test_infer_checkpoint_defaults(name: str, expected_family: str, expected_steps: int):
    info = infer_checkpoint_defaults(name)
    assert info["family"] == expected_family
    assert info["steps"] == expected_steps
    assert info["width"] > 0 and info["height"] > 0 and info["frames"] > 0


def test_expand_spec_placeholders_keeps_unknown_untouched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ORBIT_MODELS_DIR", raising=False)
    monkeypatch.delenv("ORBIT_COMFYUI_DIR", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "empty_home"))
    monkeypatch.chdir(tmp_path)

    raw = {
        "model": {"checkpoint": "${ORBIT_MODELS_DIR}/a.safetensors", "list": ["${ORBIT_COMFYUI_DIR}/x"]},
        "execution": {"comfyui_dir": "${ORBIT_COMFYUI_DIR}"},
    }
    untouched = expand_spec_placeholders(raw)
    assert untouched == raw

    md = tmp_path / "models"
    cd = tmp_path / "ComfyUI"
    md.mkdir()
    (cd / "comfy").mkdir(parents=True)
    expanded = expand_spec_placeholders(raw, models_dir=md, comfyui_dir=cd)
    assert expanded["model"]["checkpoint"] == f"{md.resolve()}/a.safetensors"
    assert expanded["model"]["list"] == [f"{cd.resolve()}/x"]
    assert expanded["execution"]["comfyui_dir"] == str(cd.resolve())


def test_all_playbooks_validate_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ORBIT_MODELS_DIR", raising=False)
    monkeypatch.delenv("ORBIT_COMFYUI_DIR", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "no_home"))
    monkeypatch.chdir(tmp_path)

    pb_files = sorted(PLAYBOOKS_DIR.glob("*.json"))
    expected = {"h3_t2v.json", "h3_i2v_fastvae.json", "ltx25_av.json", "hunyuan15_t2v.json"}
    assert {p.name for p in pb_files} == expected

    for pb in pb_files:
        spec = JobSpec.load_json(pb)
        errs = spec.validate()
        assert errs == [], f"{pb.name} validation errors: {errs}"
        assert "${ORBIT_MODELS_DIR}" in spec.model["checkpoint"]


def test_playbook_expands_placeholders_via_load_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    md = tmp_path / "models"
    cd = tmp_path / "ComfyUI"
    md.mkdir()
    (cd / "comfy").mkdir(parents=True)
    monkeypatch.setenv("ORBIT_MODELS_DIR", str(md))
    monkeypatch.setenv("ORBIT_COMFYUI_DIR", str(cd))

    spec = JobSpec.load_json(PLAYBOOKS_DIR / "ltx25_av.json")
    assert spec.model["checkpoint"].startswith(str(md.resolve()))
    assert spec.execution["comfyui_dir"] == str(cd.resolve())
    assert spec.validate() == []


def test_cli_job_quick_auto_infers_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import orbit_x2v.cli as cli_mod

    captured: dict[str, JobSpec] = {}

    def _fake_job_run(ns: argparse.Namespace) -> None:
        captured["spec"] = JobSpec.load_json(ns.job_file)

    monkeypatch.setattr(cli_mod, "_cmd_job_run", _fake_job_run)
    ns = argparse.Namespace(
        family="auto",
        model="/fake/triprism_fullwidth_mixed_w6_w4_svdq32_distilled.safetensors",
        prompt="test",
        first_frame=None,
        width=None,
        height=None,
        frames=None,
        steps=None,
        seed=42,
        device="cuda:0",
        vram_budget=24.0,
        sage_fp8=False,
        step_cache=0.0,
        models_dir=None,
        comfyui_dir=None,
        clip_name=None,
        video_vae=None,
        audio_vae=None,
        out_dir=str(tmp_path / "quick_out"),
        job_id=None,
        filename="output.mp4",
        preview="off",
        preview_mode="single",
        stay=False,
        graphics="auto",
        lang="en",
        save_preview_history=False,
        isolation="job",
        malloc_trim=False,
    )
    cli_mod._cmd_job_quick(ns)
    spec = captured["spec"]
    assert spec.model["family"] == "minimini-h3"
    assert spec.sampling["steps"] == 8
    assert spec.sampling["width"] == 960
    assert spec.sampling["height"] == 544
    assert spec.sampling["frames"] == 65
    saved = json.loads((tmp_path / "quick_out" / "job.json").read_text(encoding="utf-8"))
    assert saved["sampling"]["steps"] == 8


def test_cli_validate_multiple_playbooks_zero_torch():
    pb_files = [str(p) for p in sorted(PLAYBOOKS_DIR.glob("*.json"))]
    assert len(pb_files) == 4
    code = (
        f"import sys; sys.argv=['orbit-x2v', 'validate', *{pb_files!r}]; "
        "import orbit_x2v.cli as c; c.main(); "
        "assert 'torch' not in sys.modules; assert 'comfy' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert len(payload["results"]) == 4
    assert all(r["ok"] is True for r in payload["results"])

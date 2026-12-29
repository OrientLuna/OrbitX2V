"""Tests for ``orbit-x2v quantize prep-calib`` and CLI auto-bootstrap wiring."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from orbit_x2v.comfy_bridge import quantize_prep_calib as qpc


def _write_fake_safetensors(path: Path, header: dict[str, Any]) -> Path:
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes)
    return path


def test_resolve_calib_scenes_sources_and_exclude(tmp_path: Path) -> None:
    starter = qpc.resolve_calib_scenes(num_scenes=3)
    assert len(starter) == 3
    assert [s["id"] for s in starter] == ["01", "02", "03"]

    txt_p = tmp_path / "prompts.txt"
    txt_p.write_text("# comment\nFirst prompt\n\nSecond prompt\n", encoding="utf-8")
    from_txt = qpc.resolve_calib_scenes(prompts_file=txt_p)
    assert [s["prompt"] for s in from_txt] == ["First prompt", "Second prompt"]

    refs_d = tmp_path / "refs"
    refs_d.mkdir()
    (refs_d / "a_hero.png").write_bytes(b"")
    (refs_d / "b_scene.jpg").write_bytes(b"")
    from_refs = qpc.resolve_calib_scenes(refs_dir=refs_d, num_scenes=2, prompt_override="Custom prompt")
    assert len(from_refs) == 2
    assert from_refs[0]["prompt"] == "Custom prompt"
    assert Path(from_refs[0]["ref_image"]).name == "a_hero.png"

    json_p = tmp_path / "prompts.json"
    json_p.write_text(
        json.dumps([{"id": "scene_d_01", "prompt": "Should be blocked", "ref_image": "a_hero.png"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Excluded pattern"):
        qpc.resolve_calib_scenes(prompts_file=json_p, refs_dir=refs_d, exclude_patterns=["scene_d"])


def test_plan_calib_prep_autodetect_and_zero_torch_cli_dry_run(tmp_path: Path) -> None:
    h3_ckpt = _write_fake_safetensors(
        tmp_path / "h3_bf16.safetensors",
        {"blocks.0.attn.qkv_proj.weight": {"dtype": "BF16", "shape": [21504, 5376], "data_offsets": [0, 0]}},
    )
    plan = qpc.plan_calib_prep(h3_ckpt, tmp_path / "calib_out", num_scenes=2)
    assert plan["family"] == "minimax_h3"
    assert plan["task"] == "t2va"
    assert plan["width"] == 832 and plan["height"] == 480 and plan["frames"] == 124
    assert len(plan["planned_files"]) == 2
    assert plan["planned_files"][0].endswith("t2va_scene_01_cond.pt")
    assert "--task t2va" in plan["next_command"]

    # Subprocess dry-run must NOT import torch or comfy
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from orbit_x2v.cli import main; "
                "sys.argv=['orbit-x2v','quantize','prep-calib',sys.argv[1],'-o',sys.argv[2],'--num-scenes','2','--dry-run','--json']; "
                "main(); "
                "assert 'torch' not in sys.modules, 'torch must not load on dry-run'; "
                "assert 'comfy' not in sys.modules, 'comfy must not load on dry-run'"
            ),
            str(h3_ckpt),
            str(tmp_path / "c2"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["family"] == "minimax_h3"
    assert out["dry_run"] is True


def test_auto_select_model_file_full_path_and_pattern(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    added: list[tuple[str, str]] = []
    fake_fp = types.ModuleType("folder_paths")
    fake_fp.add_model_folder_path = lambda cat, path: added.append((cat, path))
    fake_fp.get_filename_list = lambda cat: ["other.safetensors", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"]
    monkeypatch.setitem(sys.modules, "folder_paths", fake_fp)

    assert qpc.auto_select_model_file("text_encoders", None, ("qwen3vl",)) == "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"

    direct = tmp_path / "custom_clip.safetensors"
    direct.write_bytes(b"ok")
    assert qpc.auto_select_model_file("text_encoders", str(direct), ("ignored",)) == "custom_clip.safetensors"
    assert added == [("text_encoders", str(tmp_path.resolve()))]

    with pytest.raises(FileNotFoundError, match="No matching file"):
        qpc.auto_select_model_file("text_encoders", None, ("gemma4",))


def _install_mock_comfy(monkeypatch: pytest.MonkeyPatch) -> None:
    comfy_mod = types.ModuleType("comfy")
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.unload_all_models = lambda: None
    mm_mod.soft_empty_cache = lambda: None
    comfy_mod.model_management = mm_mod

    class _FakeClip:
        def tokenize(self, text: str) -> str:
            return text

        def encode_from_tokens_scheduled(self, tokens: str) -> list[list[Any]]:
            return [[torch.ones((1, 4, 8), dtype=torch.float32), {"pooled_output": torch.zeros((1, 8))}]]

    class _CLIPLoader:
        def load_clip(self, _name: str, type: str = "") -> tuple[_FakeClip]:
            return (_FakeClip(),)

    class _VAELoader:
        def load_vae(self, _name: str) -> tuple[object]:
            return (object(),)

    nodes_mod = types.ModuleType("nodes")
    nodes_mod.CLIPLoader = _CLIPLoader
    nodes_mod.VAELoader = _VAELoader

    fp_mod = types.ModuleType("folder_paths")
    fp_mod.add_model_folder_path = lambda _cat, _p: None
    fp_mod.get_filename_list = lambda cat: {
        "text_encoders": ["qwen3vl_32b_minimax_h3.safetensors", "gemma4_ltx25.safetensors", "umt5_wan.safetensors"],
        "vae": ["minimax_h3_video_vae_fp16.safetensors"],
        "checkpoints": ["ltx-2.5-audio-vae-bf16.safetensors"],
    }.get(cat, [])

    extras_mod = types.ModuleType("comfy_extras")
    h3_mod = types.ModuleType("comfy_extras.nodes_minimax_h3")

    class _H3I2V:
        @classmethod
        def execute(cls, clip, vae, prompt, width, height, length, first_frame=None, last_frame=None):
            return ([[torch.zeros((1, 2, 4))]], {"samples": torch.zeros((1, 24, 2, 2, 2))})

    class _H3R2V:
        @classmethod
        def execute(cls, clip, vae, prompt, width, height, length, ref_image_size="match", ref_images=None):
            assert ref_images and "ref_image_1" in ref_images
            return ([[torch.ones((1, 2, 4))]], {"samples": torch.ones((1, 24, 2, 2, 2))})

    h3_mod.MiniMaxH3ImageToVideo = _H3I2V
    h3_mod.MiniMaxH3ReferenceToVideo = _H3R2V

    lt_mod = types.ModuleType("comfy_extras.nodes_lt")

    class _EmptyLTX:
        @classmethod
        def execute(cls, width, height, length, batch_size=1):
            return ({"samples": torch.zeros((batch_size, 128, 3, 2, 2))},)

    class _LTXCond:
        @classmethod
        def execute(cls, pos, neg, frame_rate=24.0):
            return (pos, neg)

    lt_mod.EmptyLTXVLatentVideo = _EmptyLTX
    lt_mod.LTXVConditioning = _LTXCond

    lta_mod = types.ModuleType("comfy_extras.nodes_lt_audio")

    class _LTXAudioLoader:
        @classmethod
        def execute(cls, _name):
            return (object(),)

    class _LTXEmptyAudio:
        @classmethod
        def execute(cls, frames_number, frame_rate, batch_size=1, audio_vae=None):
            return ({"samples": torch.zeros((batch_size, 8, 4, 2))},)

    lta_mod.LTXVAudioVAELoader = _LTXAudioLoader
    lta_mod.LTXVEmptyLatentAudio = _LTXEmptyAudio

    hy_mod = types.ModuleType("comfy_extras.nodes_hunyuan")

    class _EmptyHY:
        @classmethod
        def execute(cls, width, height, length, batch_size=1):
            return ({"samples": torch.zeros((batch_size, 16, 3, 4, 4))},)

    hy_mod.EmptyHunyuanLatentVideo = _EmptyHY

    monkeypatch.setitem(sys.modules, "comfy", comfy_mod)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm_mod)
    monkeypatch.setitem(sys.modules, "nodes", nodes_mod)
    monkeypatch.setitem(sys.modules, "folder_paths", fp_mod)
    monkeypatch.setitem(sys.modules, "comfy_extras", extras_mod)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_minimax_h3", h3_mod)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_lt", lt_mod)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_lt_audio", lta_mod)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_hunyuan", hy_mod)


def test_prepare_calib_corpus_all_families_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mock_comfy(monkeypatch)
    fake_comfy = tmp_path / "ComfyUI"
    fake_comfy.mkdir()
    monkeypatch.setattr(qpc, "discover_comfyui_dir", lambda explicit=None: str(fake_comfy))
    monkeypatch.setattr(qpc, "discover_models_dir", lambda explicit=None: None)
    monkeypatch.setattr(qpc, "_load_image_tensor", lambda _p: torch.zeros((1, 64, 64, 3)))

    # 1) MiniMax-H3 t2va + skip_existing resume
    h3_out = tmp_path / "h3_t2va"
    r1 = qpc.prepare_calib_corpus(None, h3_out, family="minimax_h3", num_scenes=2)
    assert r1["task"] == "t2va" and r1["written_count"] == 2 and r1["skipped_count"] == 0
    assert (h3_out / "t2va_scene_01_cond.pt").is_file()
    assert (h3_out / "calib_manifest.json").is_file()
    r2 = qpc.prepare_calib_corpus(None, h3_out, family="minimax_h3", num_scenes=2, skip_existing=True)
    assert r2["written_count"] == 0 and r2["skipped_count"] == 2

    # 2) MiniMax-H3 ref2va
    refs = tmp_path / "refs"
    refs.mkdir()
    (refs / "ref1.png").write_bytes(b"png")
    h3_ref = qpc.prepare_calib_corpus(None, tmp_path / "h3_ref", family="minimax_h3", refs_dir=refs, num_scenes=1)
    assert h3_ref["task"] == "ref2va" and (tmp_path / "h3_ref" / "ref2va_scene_01_cond.pt").is_file()

    # 3) LTX-2.5 weights_only=True round-trip
    ltx_out = tmp_path / "ltx"
    rl = qpc.prepare_calib_corpus(None, ltx_out, family="ltx25", num_scenes=1)
    pack_ltx = torch.load(Path(rl["written"][0]), map_location="cpu", weights_only=True)
    assert pack_ltx["av_concat"] == "ltxv"
    assert "positive" in pack_ltx and "video_latent" in pack_ltx and "audio_latent" in pack_ltx and "sigmas" in pack_ltx

    # 4) Wan2.2 with CFG > 1.0 includes negative prompt & weights_only=True
    wan_out = tmp_path / "wan"
    rw = qpc.prepare_calib_corpus(None, wan_out, family="wan22", num_scenes=1, cfg=3.5)
    pack_wan = torch.load(Path(rw["written"][0]), map_location="cpu", weights_only=True)
    assert "positive" in pack_wan and "negative" in pack_wan and "latent" in pack_wan
    assert pack_wan["cfg"] == 3.5


def test_cli_quantize_run_missing_calib_mentions_prep_calib(tmp_path: Path) -> None:
    ckpt = _write_fake_safetensors(
        tmp_path / "m.safetensors",
        {"blocks.0.attn.qkv_proj.weight": {"dtype": "BF16", "shape": [21504, 5376], "data_offsets": [0, 0]}},
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "orbit_x2v.cli",
            "quantize",
            "run",
            str(ckpt),
            "-o",
            str(tmp_path / "out.safetensors"),
            "--solver",
            "convrot_ldlq",
            "--task",
            "t2va",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "quantize prep-calib" in proc.stderr

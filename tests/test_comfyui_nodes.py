"""Offline CPU tests for OrbitX2V ComfyUI custom nodes."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

from comfyui_orbitx2v import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    OrbitLingBotHandle,
    OrbitX2VHardwareProbe,
    OrbitX2VLingBotSampler,
    OrbitX2VMagi2Planner,
)


def test_node_mappings_and_schemas() -> None:
    expected = {
        "OrbitX2VLingBotLoader",
        "OrbitX2VLingBotSampler",
        "OrbitX2VMagi2Planner",
        "OrbitX2VHardwareProbe",
    }
    assert set(NODE_CLASS_MAPPINGS.keys()) == expected
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == expected

    for name, cls in NODE_CLASS_MAPPINGS.items():
        assert cls.CATEGORY == "OrbitX2V"
        schema = cls.INPUT_TYPES()
        assert "required" in schema
        assert hasattr(cls, cls.FUNCTION), f"{name} missing function {cls.FUNCTION}"
        assert len(cls.RETURN_TYPES) >= 1


def test_magi2_planner_single_and_dual_cpu() -> None:
    planner = OrbitX2VMagi2Planner()

    plan_json, k_single, tier2_gb = planner.plan_capacity(
        paradigm="single",
        vram_budget_gb=44.0,
        vram_budget_gb_gpu1=44.0,
        split_layer=22,
        activation_reserve_gb=12.0,
    )
    data = json.loads(plan_json)
    assert data["paradigm"] == "single"
    assert k_single > 0
    assert tier2_gb >= 0.0

    dual_json, k_dual, tier2_dual = planner.plan_capacity(
        paradigm="dual_pp",
        vram_budget_gb=44.0,
        vram_budget_gb_gpu1=44.0,
        split_layer=22,
        activation_reserve_gb=12.0,
    )
    dual = json.loads(dual_json)
    assert dual["paradigm"] == "dual_pp"
    assert dual["stage0"]["tier1_experts_per_layer"] > 0
    assert dual["stage1"]["tier1_experts_per_layer"] > 0
    assert k_dual > 0
    assert tier2_dual >= 0.0


def test_hardware_probe_cpu_safe() -> None:
    probe = OrbitX2VHardwareProbe()
    (telemetry_json,) = probe.probe(gpu_index=0)
    data = json.loads(telemetry_json)
    assert data["host_total_gb"] > 0
    assert data["host_available_gb"] > 0
    assert "gpu_hardware" in data


def test_lingbot_sampler_mocked_cpu(monkeypatch) -> None:
    class _FakeStagePipe:
        device = torch.device("cpu")

        def encode_prompts(self, prompt: str, neg: str, keep_text_encoder_on_cpu: bool = True):
            return (
                torch.zeros((1, 4, 8)),
                torch.ones((1, 4), dtype=torch.long),
                torch.zeros((1, 4, 8)),
                torch.ones((1, 4), dtype=torch.long),
            )

        def decode_latents(self, latents: torch.Tensor, offload_vae_after: bool = True):
            # [1, T=5, H=16, W=16, C=3] uint8 array
            return np.full((1, 5, 16, 16, 3), 128, dtype=np.uint8)

    class _FakeAdapter:
        engine = types.SimpleNamespace(stats={"h2d_ms": 0.0})
        step_cache = types.SimpleNamespace(stats={"skipped_steps": 1})

        def close(self) -> None:
            pass

    class _FakeRunner:
        def __init__(self, scheduler):
            self.scheduler = scheduler

        def run(self, **kwargs):
            return kwargs["latents"], {"moe_steps": kwargs["num_inference_steps"]}

    fake_lingbot_video = types.ModuleType("lingbot_video")
    fake_pipeline_mod = types.ModuleType("lingbot_video.pipeline_lingbot_video")
    fake_pipeline_mod.DEFAULT_NEGATIVE_PROMPT = "bad quality"
    fake_pipeline_mod._module_dtype = lambda m: torch.bfloat16
    fake_pipeline_mod._transformer_autocast = lambda d, dt: None
    fake_pipeline_mod._transformer_timestep = lambda t, dt: t
    monkeypatch.setitem(sys.modules, "lingbot_video", fake_lingbot_video)
    monkeypatch.setitem(sys.modules, "lingbot_video.pipeline_lingbot_video", fake_pipeline_mod)

    import orbit_x2v.scheduler as sched_mod

    monkeypatch.setattr(sched_mod, "MoEDenoiseRunner", _FakeRunner)

    handle = OrbitLingBotHandle(
        stage_pipe=_FakeStagePipe(),
        adapter=_FakeAdapter(),
        scheduler=object(),
        model_root="dummy",
    )
    sampler = OrbitX2VLingBotSampler()
    images, mp4_path, metrics_json = sampler.generate(
        orbit_pipe=handle,
        prompt="test prompt",
        negative_prompt="",
        width=64,
        height=64,
        num_frames=5,
        steps=4,
        guidance_scale=3.0,
        shift=3.0,
        seed=42,
        batch_cfg=False,
        save_mp4=False,
        output_filename_prefix="test",
        fps=24,
        release_after=False,
    )
    assert isinstance(images, torch.Tensor)
    assert images.dtype == torch.float32
    assert images.shape == (5, 16, 16, 3)
    assert float(images.min()) >= 0.0 and float(images.max()) <= 1.0
    assert mp4_path == ""
    metrics = json.loads(metrics_json)
    assert metrics["num_frames"] == 5
    assert metrics["step_counts"]["moe_steps"] == 4


def test_workflow_json_valid() -> None:
    wf_path = (
        Path(__file__).resolve().parent.parent
        / "comfyui_orbitx2v"
        / "workflows"
        / "lingbot_30b_16g_t2v.json"
    )
    data = json.loads(wf_path.read_text(encoding="utf-8"))
    types_in_wf = {n["type"] for n in data["nodes"]}
    assert "OrbitX2VLingBotLoader" in types_in_wf
    assert "OrbitX2VLingBotSampler" in types_in_wf
    assert "OrbitX2VHardwareProbe" in types_in_wf

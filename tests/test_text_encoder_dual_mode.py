from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from orbit_x2v.dense.text_encoder import (
    Stage1EncodeConfig,
    compute_h3_token_tags,
    enforce_stage1_mode_policy,
    evaluate_modality_alignment,
    fit_vision_ridge_projector,
    format_untemplated_h3_prompt,
    load_projection_artifact,
    project_donor_hidden_states,
    recommend_stage1_encoder,
    save_dual_head_projection_artifact,
)
from orbit_x2v.plugins.hardware_probe import (
    AcceleratorDevice,
    HardwareSnapshot,
    HostMemorySnapshot,
)
from orbit_x2v.runtime_primitives import OrbitBudgetExceededError


def _hw(vram_gib: float, ram_gib: float = 32.0) -> HardwareSnapshot:
    return HardwareSnapshot(
        backend="cuda",
        vendor="nvidia",
        topology_kind="single_discrete",
        devices=(AcceleratorDevice(vendor="nvidia", backend="cuda", index=0, name="RTX", vram_total_gib=vram_gib),),
        host=HostMemorySnapshot(
            ram_total_gib=ram_gib,
            ram_available_gib=ram_gib,
            effective_available_gib=ram_gib,
            cpu_count_logical=16,
        ),
    )


def test_clipproj_ridge_and_mlp_validation_and_projection(tmp_path: Path) -> None:
    d_in, d_out, hidden = 16, 5120, 32
    ridge_path = tmp_path / "ridge.safetensors"
    save_file(
        {
            "W": torch.randn((d_in, d_out), dtype=torch.float16) * 0.05,
            "mean_in": torch.zeros((d_in,), dtype=torch.float16),
            "std_in": torch.ones((d_in,), dtype=torch.float16),
            "mean_out": torch.zeros((d_out,), dtype=torch.float16),
            "std_out": torch.ones((d_out,), dtype=torch.float16),
            "sink_out": torch.full((d_out,), 3.25, dtype=torch.float16),
        },
        str(ridge_path),
        metadata={"tap": "24"},
    )
    p_ridge = load_projection_artifact(ridge_path)
    assert p_ridge.kind == "clip_proj_ridge"
    assert p_ridge.tap_layer == 24
    x = torch.randn((1, 5, d_in), dtype=torch.bfloat16)
    out = project_donor_hidden_states(x, p_ridge)
    assert tuple(out.shape) == (1, 5, 5120)
    assert out.dtype == torch.bfloat16
    assert torch.all(torch.isfinite(out))
    assert torch.allclose(out[0, 0], torch.full((5120,), 3.25, dtype=torch.bfloat16))

    mlp_path = tmp_path / "mlp.safetensors"
    save_file(
        {
            "mean_in": torch.zeros((d_in,), dtype=torch.float16),
            "std_in": torch.ones((d_in,), dtype=torch.float16),
            "mean_out": torch.zeros((d_out,), dtype=torch.float16),
            "std_out": torch.ones((d_out,), dtype=torch.float16),
            "mlp.0.weight": torch.randn((hidden, d_in), dtype=torch.float16) * 0.05,
            "mlp.0.bias": torch.zeros((hidden,), dtype=torch.float16),
            "mlp.2.weight": torch.randn((d_out, hidden), dtype=torch.float16) * 0.05,
            "mlp.2.bias": torch.zeros((d_out,), dtype=torch.float16),
        },
        str(mlp_path),
        metadata={"tap": "24"},
    )
    p_mlp = load_projection_artifact(mlp_path)
    assert p_mlp.kind == "clip_proj_mlp"
    out_mlp = project_donor_hidden_states(x, p_mlp, mlp_act="silu")
    assert tuple(out_mlp.shape) == (1, 5, 5120)
    assert torch.all(torch.isfinite(out_mlp))


def test_preserve_fidelity_refuses_silent_downgrade_under_tight_budget() -> None:
    cfg = Stage1EncodeConfig(mode="fidelity_32b", preserve_fidelity=True, vram_budget_gib=6.0)
    with pytest.raises(OrbitBudgetExceededError, match="refusing silent downgrade"):
        enforce_stage1_mode_policy(cfg, hw=_hw(vram_gib=6.0, ram_gib=32.0))

    # Explicit lightweight_plato succeeds under tight 8G card
    cfg_light = Stage1EncodeConfig(mode="lightweight_plato", preserve_fidelity=False, vram_budget_gib=8.0)
    dec = enforce_stage1_mode_policy(cfg_light, hw=_hw(vram_gib=8.0, ram_gib=16.0))
    assert dec.feasible is True


def test_untemplated_prompt_and_token_tags() -> None:
    assert format_untemplated_h3_prompt("a cat", num_images=0) == "a cat"
    s = format_untemplated_h3_prompt("walks", num_images=1)
    assert s == "<Picture 1>: <|vision_start|><|image_pad|><|vision_end|>walks"
    ids = torch.tensor([[10, 151652, 151655, 151653, 20, 21]], dtype=torch.long)
    tags = compute_h3_token_tags(ids)
    assert tags.tolist() == [1, 0, 0, 0, 1, 1]


def test_dual_head_vision_ridge_routing_and_alignment(tmp_path: Path) -> None:
    torch.manual_seed(11)
    d_in, d_out = 16, 5120
    base_path = tmp_path / "base_ridge.safetensors"
    save_file(
        {
            "W": torch.zeros((d_in, d_out), dtype=torch.float16),
            "mean_in": torch.zeros((d_in,), dtype=torch.float16),
            "std_in": torch.ones((d_in,), dtype=torch.float16),
            "mean_out": torch.ones((d_out,), dtype=torch.float16),
            "std_out": torch.ones((d_out,), dtype=torch.float16),
            "sink_out": torch.full((d_out,), 2.0, dtype=torch.float16),
        },
        str(base_path),
        metadata={"tap": "24"},
    )

    # Create synthetic linear ground-truth mapping on vision tokens and fit Ridge projector
    gt_proj = torch.randn((d_in, d_out), dtype=torch.float32) * 0.2
    donor_vis = torch.randn((64, d_in), dtype=torch.float32)
    target_vis = donor_vis @ gt_proj + 0.5
    vis_tensors = fit_vision_ridge_projector(donor_vis, target_vis, reg_lambda=1e-3)

    dual_path = tmp_path / "dual_head.safetensors"
    save_dual_head_projection_artifact(base_path, vis_tensors, dual_path, extra_metadata={"vision_head": "ridge"})
    proj = load_projection_artifact(dual_path)
    assert proj.has_vision_head is True
    assert proj.vision_kind == "clip_proj_ridge"

    # Mixed sequence: token 0 is text sink (=2.0), tokens 1..3 are vision, token 4 is text (=1.0)
    seq_donor = torch.cat([torch.randn((1, 1, d_in)), donor_vis[:3].unsqueeze(0), torch.randn((1, 1, d_in))], dim=1)
    tags = torch.tensor([[1, 0, 0, 0, 1]], dtype=torch.long)
    out = project_donor_hidden_states(seq_donor.bfloat16(), proj, token_tags=tags)
    assert torch.allclose(out[0, 0], torch.full((d_out,), 2.0, dtype=torch.bfloat16))
    assert torch.allclose(out[0, 4], torch.ones((d_out,), dtype=torch.bfloat16))

    ref = out.clone()
    ref[0, 1:4] = target_vis[:3].to(dtype=torch.bfloat16)
    metrics = evaluate_modality_alignment(out, ref, tags)
    assert metrics["vision_tokens"] == 3
    assert metrics["text_tokens"] == 2
    assert float(metrics["cos_vision_mean"]) > 0.99
    assert float(metrics["cos_text_mean"]) > 0.99


def test_recommend_stage1_encoder_for_12g_16g_and_uma() -> None:
    rec_12 = recommend_stage1_encoder(_hw(12.0, ram_gib=32.0))
    assert rec_12["recommended_mode"] == "lightweight_plato"
    assert rec_12["preserve_fidelity"] is False
    assert "minimini_h3_platos_key_qwen35_9b_12g.json" in rec_12["comfyui_workflow"]

    rec_16 = recommend_stage1_encoder(_hw(16.0, ram_gib=32.0))
    assert rec_16["recommended_mode"] == "fidelity_32b"
    assert rec_16["preserve_fidelity"] is True

    hw_uma = HardwareSnapshot(
        backend="cuda",
        vendor="nvidia",
        topology_kind="single_uma",
        devices=(
            AcceleratorDevice(
                vendor="nvidia",
                backend="cuda",
                index=0,
                name="GB10",
                vram_total_gib=120.0,
                is_unified_memory=True,
            ),
        ),
        host=HostMemorySnapshot(
            ram_total_gib=128.0,
            ram_available_gib=115.0,
            effective_available_gib=115.0,
            cpu_count_logical=20,
        ),
    )
    rec_uma = recommend_stage1_encoder(hw_uma)
    assert rec_uma["recommended_mode"] == "fidelity_32b"

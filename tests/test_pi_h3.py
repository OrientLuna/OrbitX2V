from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from orbit_x2v.dense.pi_h3 import _check_and_filter_lora_shapes, build_pi_h3_sigmas, validate_pi_h3_contract


def _make_synth_pi_h3_adapter(tmp_path: Path, *, dwd: bool = False, bad_hidden: bool = False) -> Path:
    sub = tmp_path / ("pi_h3_dwd" if dwd else "pi_h3_std")
    sub.mkdir(parents=True, exist_ok=True)
    cfg = {
        "hidden_size": 4096 if bad_hidden else 5376,
        "num_layers": 50,
    }
    (sub / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {
        "transformer_blocks.0.attn.to_out.0.lora_A.weight": torch.zeros((4, 16), dtype=torch.float16),
        "transformer_blocks.0.attn.to_out.0.lora_B.weight": torch.zeros((16, 4), dtype=torch.float16),
        "transformer_blocks.0.adaln_proj.linear.weight": torch.zeros((16, 8), dtype=torch.float16),
        "norm_out.norm.weight": torch.ones((16,), dtype=torch.float16),
    }
    if dwd:
        tensors["dwd_norm_out.linear.weight"] = torch.zeros((32, 16), dtype=torch.float16)
        tensors["dwd_pixel_refiner.register_tokens"] = torch.zeros((1, 4, 16), dtype=torch.float16)
    sf_path = sub / "diffusion_pytorch_model.safetensors"
    save_file(
        tensors,
        str(sf_path),
        metadata={"policy_config": json.dumps({"image": {"mode": "grid", "type": "DX"}})},
    )
    return sf_path


def test_validate_pi_h3_contract_std_and_dwd(tmp_path: Path) -> None:
    std_path = _make_synth_pi_h3_adapter(tmp_path, dwd=False)
    c_std = validate_pi_h3_contract(std_path, steps=4)
    assert c_std.is_dwd is False
    assert c_std.steps == 4
    assert c_std.policy_type == "DX"
    assert c_std.lora_key_count == 2
    assert c_std.set_key_count == 2
    assert c_std.dwd_key_count == 0
    assert c_std.dwd_size_gib == 0.0
    assert c_std.adapter_patch_bytes > 0
    assert c_std.adapter_total_bytes == c_std.adapter_patch_bytes
    assert c_std.hidden_size == 5376
    assert c_std.num_layers == 50

    dwd_path = _make_synth_pi_h3_adapter(tmp_path, dwd=True)
    c_dwd = validate_pi_h3_contract(dwd_path, steps=2)
    assert c_dwd.is_dwd is True
    assert c_dwd.steps == 2
    assert c_dwd.dwd_key_count == 2
    assert c_dwd.dwd_bytes > 0
    assert c_dwd.adapter_patch_bytes > 0
    assert c_dwd.adapter_total_bytes == c_dwd.dwd_bytes + c_dwd.adapter_patch_bytes

    with pytest.raises(ValueError, match="2 or 4"):
        validate_pi_h3_contract(std_path, steps=8)

    bad_path = _make_synth_pi_h3_adapter(tmp_path / "bad", bad_hidden=True)
    with pytest.raises(ValueError, match="5376"):
        validate_pi_h3_contract(bad_path, steps=4)


def test_build_pi_h3_sigmas_schedule() -> None:
    sampling = types.SimpleNamespace(percent_to_sigma=lambda x: float(1.0 - x))
    s4 = build_pi_h3_sigmas(sampling, steps=4, min_raw_t=0.0, max_raw_t=1.0, final_step_size_scale=1.0)
    assert tuple(s4.shape) == (5,)
    assert float(s4[0]) == pytest.approx(1.0)
    assert float(s4[-1]) == pytest.approx(0.0)
    # Monotonically decreasing from 1.0 to 0.0
    assert torch.all(s4[:-1] > s4[1:])


def test_pi_h3_pruned_mlp_shape_guard_and_filter() -> None:
    class _FakeBlock:
        def __init__(self, ffn_dim: int) -> None:
            self.mlp = types.SimpleNamespace(
                fc1=types.SimpleNamespace(in_features=5376, out_features=ffn_dim * 2),
                fc2=types.SimpleNamespace(in_features=ffn_dim, out_features=5376),
            )
            self.attn = types.SimpleNamespace(
                out_proj=types.SimpleNamespace(in_features=7168, out_features=5376),
            )

    class _FakeDM:
        def __init__(self) -> None:
            self.blocks = [_FakeBlock(8960 if 10 <= i <= 24 else 14336) for i in range(50)]

    dm = _FakeDM()
    adapter_sd = {
        "transformer_blocks.10.ff.net.0.proj.lora_A.weight": torch.zeros((64, 5376)),
        "transformer_blocks.10.ff.net.0.proj.lora_B.weight": torch.zeros((28672, 64)),
        "transformer_blocks.10.ff.net.2.lora_A.weight": torch.zeros((64, 14336)),
        "transformer_blocks.10.ff.net.2.lora_B.weight": torch.zeros((5376, 64)),
        "transformer_blocks.10.attn.to_out.0.lora_A.weight": torch.zeros((64, 7168)),
        "transformer_blocks.10.attn.to_out.0.lora_B.weight": torch.zeros((5376, 64)),
        "transformer_blocks.0.ff.net.0.proj.lora_A.weight": torch.zeros((64, 5376)),
        "transformer_blocks.0.ff.net.0.proj.lora_B.weight": torch.zeros((28672, 64)),
        "transformer_blocks.10.adaln_proj.linear.weight": torch.zeros((96768, 8)),
    }

    with pytest.raises(ValueError, match="ffn_dim=14336"):
        _check_and_filter_lora_shapes(adapter_sd, dm, skip_mismatched_lora=False)

    filtered, warns = _check_and_filter_lora_shapes(adapter_sd, dm, skip_mismatched_lora=True)
    assert len(warns) == 1
    assert "blocks 10..10" in warns[0]
    assert "transformer_blocks.10.ff.net.0.proj.lora_A.weight" not in filtered
    assert "transformer_blocks.10.ff.net.2.lora_A.weight" not in filtered
    assert "transformer_blocks.10.attn.to_out.0.lora_A.weight" in filtered
    assert "transformer_blocks.0.ff.net.0.proj.lora_A.weight" in filtered
    assert "transformer_blocks.10.adaln_proj.linear.weight" in filtered

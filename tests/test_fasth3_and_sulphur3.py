"""Unit tests for Sulphur-3 / Tri-PRISM strict loading audit and FastH3 4-step / Omni 8-step contracts."""

from __future__ import annotations

import json
import torch
import pytest

from orbit_x2v.dense.fasth3 import (
    build_fasth3_sigmas,
    detect_fasth3_checkpoint,
    resolve_fasth3_attention_backend,
)
from orbit_x2v.dense.loader import audit_h3_state_dict_compatibility, validate_h3_checkpoint_runtime
from orbit_x2v.plugins.model_registry import CheckpointSignature, MiniMaxH3FamilyPlugin


def _fake_h3_keys(num_blocks: int = 50, extra: tuple[str, ...] = ()) -> dict[str, dict]:
    d: dict[str, dict] = {
        "token_refiner.blocks.0.attn.qkv_proj.weight": {"dtype": "BF16", "shape": [21504, 5376]},
        "final_layer.video_out.weight": {"dtype": "BF16", "shape": [96, 5376]},
        "final_layer.audio_out.weight": {"dtype": "BF16", "shape": [32, 5376]},
    }
    for i in range(num_blocks):
        d[f"blocks.{i}.attn.qkv_proj.weight"] = {"dtype": "I8", "shape": [21504, 5376]}
        d[f"blocks.{i}.mlp.fc1.weight"] = {"dtype": "I8", "shape": [28672, 5376]}
    for ek in extra:
        d[ek] = {"dtype": "F32", "shape": [1025, 8]}
    return d


def test_detect_fasth3_4step_preview_and_omni_8step() -> None:
    c4 = detect_fasth3_checkpoint(
        _fake_h3_keys(50, extra=("blocks.0.attn.vsa_gate.weight",)),
        {"fastvideo": "FastH3-4-step-Preview-v1-VSA"},
        "FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree.safetensors",
    )
    assert c4 is not None
    assert c4.variant == "preview_4step"
    assert c4.steps == 4
    assert c4.guidance_scale == 1.0
    assert c4.has_vsa_gates is True
    assert c4.num_blocks == 50
    assert c4.attention_backend in ("vsa", "dense")

    c8 = detect_fasth3_checkpoint(
        _fake_h3_keys(50, extra=("adaln_t_table",)),
        {"adaln_curve_grid": "1025"},
        "fasth3_omniref_8step_pruned_int8_convrot.safetensors",
    )
    assert c8 is not None
    assert c8.variant == "omni_8step"
    assert c8.steps == 8
    assert c8.video_shift == 12.0
    assert c8.audio_shift == 3.0
    assert c8.uses_adaln_curves is True

    assert detect_fasth3_checkpoint(_fake_h3_keys(50), {}, "minimax_h3_fl2va_bf16.safetensors") is None


def test_build_fasth3_sigmas_and_attention_fallback() -> None:
    vid_s4, aud_s4 = build_fasth3_sigmas(variant="preview_4step")
    assert len(vid_s4) == 5 and len(aud_s4) == 5
    assert float(vid_s4[0]) == pytest.approx(1.0)
    assert float(vid_s4[-1]) == pytest.approx(0.0)
    assert float(aud_s4[-1]) == pytest.approx(0.0)
    # Higher flow shift concentrates sigmas closer to 1.0
    assert float(vid_s4[2]) > float(aud_s4[2])
    assert torch.all(vid_s4[:-1] > vid_s4[1:])
    assert torch.all(aud_s4[:-1] > aud_s4[1:])

    vid_s8, aud_s8 = build_fasth3_sigmas(variant="omni_8step")
    assert len(vid_s8) == 9 and len(aud_s8) == 9

    class _FakeDiscreteFlowSampling:
        multiplier = 1000.0
        shift = 12.0

        def sigma(self, timestep: torch.Tensor) -> torch.Tensor:
            t = timestep / self.multiplier
            return (self.shift * t) / (1.0 + (self.shift - 1.0) * t)

    vid_ms, aud_ms = build_fasth3_sigmas(_FakeDiscreteFlowSampling(), variant="omni_8step")
    assert float(vid_ms[0]) == pytest.approx(1.0)
    assert float(vid_ms[1]) == pytest.approx(0.988235, rel=1e-3)
    assert float(vid_ms[7]) == pytest.approx(0.631579, rel=1e-3)
    assert float(vid_ms[-1]) == pytest.approx(0.0)
    assert float(aud_ms[0]) == pytest.approx(1.0) and float(aud_ms[-1]) == pytest.approx(0.0)

    backend, warn = resolve_fasth3_attention_backend("dense")
    assert backend == "dense" and warn == ""

    b_auto, w_auto = resolve_fasth3_attention_backend("vsa", has_vsa_gates=True)
    assert b_auto in ("vsa", "dense")
    if b_auto == "dense":
        assert "falling back" in w_auto.lower()


def test_audit_h3_state_dict_42b_50b_s3_and_unrecognized_quant() -> None:
    # 42-block H3-Tiny + AdaLN curve table + s3_corrector
    keys_42 = _fake_h3_keys(42, extra=("adaln_t_table", "s3_corrector.proj.weight"))
    qmeta_ok = {"_quantization_metadata": json.dumps({"layers": {"blocks.0.mlp.fc1": {"format": "asym_w4a8_int8"}}})}
    audit_ok = audit_h3_state_dict_compatibility(keys_42, qmeta_ok, "s3_tiny_42b.safetensors")
    assert audit_ok.strict_ok is True
    assert audit_ok.num_blocks == 42
    assert audit_ok.uses_adaln_curves is True
    assert audit_ok.adaln_curve_grid == 1025
    assert audit_ok.time_embed_dim == 8
    assert audit_ok.has_s3_corrector is True
    assert audit_ok.quant_formats == ("asym_w4a8_int8",)

    # Unrecognized quant metadata MUST fail strict_ok and fail fast in validate_h3_checkpoint_runtime
    qmeta_bad = {"_quantization_metadata": json.dumps({"layers": {"blocks.0.mlp.fc1": {"format": "weird_int3_exotic"}}})}
    audit_bad = audit_h3_state_dict_compatibility(_fake_h3_keys(50), qmeta_bad, "bad_quant.safetensors")
    assert audit_bad.strict_ok is False
    assert audit_bad.unrecognized_quant_keys == ("blocks.0.mlp.fc1:weird_int3_exotic",)
    with pytest.raises(RuntimeError, match="Unrecognized quantization metadata"):
        validate_h3_checkpoint_runtime(_fake_h3_keys(50), qmeta_bad, "bad_quant.safetensors")

    # MiniMaxH3FamilyPlugin detects 42b + fasth3_omni_8step without breaking standard w4a8
    fam = MiniMaxH3FamilyPlugin()
    sig_42 = CheckpointSignature(
        keys=frozenset(keys_42.keys()),
        shapes={k: tuple(v["shape"]) for k, v in keys_42.items()},
        dtypes={k: v["dtype"] for k, v in keys_42.items()},
        metadata={"fastvideo": "FastH3-Omni"},
        total_bytes=1024**3,
        num_blocks=42,
        quant_formats=("w4a8", "adaln_curve_grid"),
        has_svdquant_bypass=False,
        has_heterogeneous_blocks=False,
    )
    assert fam.detect_subvariant(sig_42) == "fasth3_omni_8step_w4a8_42b"


def test_quant_metadata_prefix_stripping_for_ltx() -> None:
    import json
    prefix = "model.diffusion_model."
    qm = {"format_version": "1.0", "layers": {f"{prefix}transformer_blocks.0.ff.net.0.proj": {"format": "asym_w4a8_int8"}}}
    stripped = {
        (k[len(prefix) :] if k.startswith(prefix) else k): v
        for k, v in qm["layers"].items()
    }
    assert "transformer_blocks.0.ff.net.0.proj" in stripped
    assert json.dumps({"layers": stripped}).find("model.diffusion_model.") == -1

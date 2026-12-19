"""Pure-CPU unit tests for `apply_mixed_adapter_to_svdquant_model`."""

from __future__ import annotations

import types

import pytest
import torch
from torch import nn

from orbit_x2v.dense.loader import apply_mixed_adapter_to_svdquant_model


class _FakePackedQuantLinear(nn.Module):
    """Minimal stand-in for a packed 4-bit SVDQuant layer whose `.weight` is half-width."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.zeros((out_features, in_features // 2), dtype=torch.uint8), requires_grad=False)
        self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise AssertionError("Should have been replaced by dense nn.Linear")


class _FakeBlock(nn.Module):
    def __init__(self, hidden: int = 16, tail_quant: bool = False) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.out_proj = _FakePackedQuantLinear(hidden, hidden) if tail_quant else nn.Linear(hidden, hidden, bias=False)
        self.adaln_proj = nn.Module()
        self.adaln_proj.linear = nn.Linear(4, hidden, bias=True)


class _FakeMiniH3(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_FakeBlock(16, tail_quant=False), _FakeBlock(16, tail_quant=True)])
        self.final_layer = nn.Module()
        self.final_layer.norm = nn.LayerNorm(16)


def test_apply_mixed_adapter_replaces_packed_tail_and_attaches_lora():
    dm = _FakeMiniH3()
    mp = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dm))

    expected_w = torch.randn((16, 16), dtype=torch.float32)
    adaln_w = torch.randn((16, 4), dtype=torch.float16)
    adaln_b = torch.randn((16,), dtype=torch.float16)

    full_sd = {
        "blocks.1.attn.out_proj.comfy_quant": torch.tensor([123, 125], dtype=torch.uint8),
        "blocks.1.attn.out_proj.weight": torch.zeros((16, 16), dtype=torch.int8),
        "blocks.0.adaln_proj.linear.weight": adaln_w,
        "blocks.0.adaln_proj.linear.bias": adaln_b,
        "unknown.extra.tensor": torch.ones(2),
    }
    lora_sd = {
        "blocks.0.attn.out_proj.lora_A.weight": torch.full((4, 16), 0.1, dtype=torch.float32),
        "blocks.0.attn.out_proj.lora_B.weight": torch.full((16, 4), 0.2, dtype=torch.float32),
    }

    rep = apply_mixed_adapter_to_svdquant_model(
        mp,
        full_sd=full_sd,
        lora_sd=lora_sd,
        dequantize_full_fn=lambda _name, _bundle, _old: expected_w,
        target_dtype=torch.bfloat16,
        source="unit_test",
    )

    assert rep.replaced_layers == ["blocks.1.attn.out_proj"]
    assert isinstance(dm.blocks[1].attn.out_proj, nn.Linear)
    assert dm.blocks[1].attn.out_proj.weight.dtype == torch.bfloat16
    assert torch.allclose(dm.blocks[1].attn.out_proj.weight.float(), expected_w.to(torch.bfloat16).float())
    assert rep.updated_full_tensors == 2
    assert rep.skipped_full_tensors == ["unknown.extra.tensor"]
    assert rep.lora_report is not None
    assert rep.lora_report.matched_keys == 1
    assert rep.lora_report.unmatched_keys == []
    assert int(getattr(dm, "_orbit_weight_epoch", 0)) >= 1

    # Verify replaced tail linear actually runs forward cleanly including dtype cast
    y = dm.blocks[1].attn.out_proj(torch.randn(2, 16, dtype=torch.bfloat16))
    assert y.shape == (2, 16)
    y_fp32 = dm.blocks[1].attn.out_proj(torch.randn(2, 16, dtype=torch.float32))
    assert y_fp32.shape == (2, 16) and y_fp32.dtype == torch.float32


def test_apply_mixed_adapter_rejects_bad_replacement_shape():
    dm = _FakeMiniH3()
    mp = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dm))
    full_sd = {
        "blocks.1.attn.out_proj.comfy_quant": torch.tensor([123, 125], dtype=torch.uint8),
        "blocks.1.attn.out_proj.weight": torch.zeros((8, 16), dtype=torch.float32),
    }
    with pytest.raises(ValueError, match="shape mismatch"):
        apply_mixed_adapter_to_svdquant_model(
            mp,
            full_sd=full_sd,
            dequantize_full_fn=lambda _n, b, _o: b["weight"],
        )


def test_apply_mixed_adapter_requires_decoder_for_quantized_bundle():
    dm = _FakeMiniH3()
    mp = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dm))
    full_sd = {
        "blocks.1.attn.out_proj.comfy_quant": torch.tensor([123, 125], dtype=torch.uint8),
        "blocks.1.attn.out_proj.weight": torch.zeros((16, 16), dtype=torch.int8),
    }
    with pytest.raises(ValueError, match="requires dequantize_full_fn"):
        apply_mixed_adapter_to_svdquant_model(mp, full_sd=full_sd)


def test_apply_mixed_adapter_is_atomic_on_bad_lora():
    dm = _FakeMiniH3()
    orig_tail = dm.blocks[1].attn.out_proj
    orig_adaln_w = dm.blocks[0].adaln_proj.linear.weight.clone()
    mp = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dm))
    full_sd = {
        "blocks.1.attn.out_proj.comfy_quant": torch.tensor([123, 125], dtype=torch.uint8),
        "blocks.1.attn.out_proj.weight": torch.zeros((16, 16), dtype=torch.int8),
        "blocks.0.adaln_proj.linear.weight": torch.full((16, 4), 9.0, dtype=torch.float16),
    }
    bad_lora_sd = {
        "blocks.0.attn.out_proj.lora_A.weight": torch.zeros((4, 8), dtype=torch.float32),
        "blocks.0.attn.out_proj.lora_B.weight": torch.zeros((16, 4), dtype=torch.float32),
    }
    with pytest.raises(ValueError, match="shape mismatch"):
        apply_mixed_adapter_to_svdquant_model(
            mp,
            full_sd=full_sd,
            lora_sd=bad_lora_sd,
            dequantize_full_fn=lambda _n, _b, _o: torch.ones((16, 16), dtype=torch.float32),
        )
    # Neither tail replacement nor adaln copy should have occurred!
    assert dm.blocks[1].attn.out_proj is orig_tail
    assert torch.equal(dm.blocks[0].adaln_proj.linear.weight, orig_adaln_w)


def test_apply_mixed_adapter_rejects_overlap_between_replace_and_lora():
    dm = _FakeMiniH3()
    orig_tail = dm.blocks[1].attn.out_proj
    mp = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dm))
    full_sd = {
        "blocks.1.attn.out_proj.comfy_quant": torch.tensor([123, 125], dtype=torch.uint8),
        "blocks.1.attn.out_proj.weight": torch.zeros((16, 16), dtype=torch.int8),
    }
    overlap_lora_sd = {
        "blocks.1.attn.out_proj.lora_A.weight": torch.full((4, 16), 0.1, dtype=torch.float32),
        "blocks.1.attn.out_proj.lora_B.weight": torch.full((16, 4), 0.2, dtype=torch.float32),
    }
    with pytest.raises(ValueError, match="Mixed adapter conflict"):
        apply_mixed_adapter_to_svdquant_model(
            mp,
            full_sd=full_sd,
            lora_sd=overlap_lora_sd,
            dequantize_full_fn=lambda _n, _b, _o: torch.ones((16, 16), dtype=torch.float32),
        )
    assert dm.blocks[1].attn.out_proj is orig_tail
    assert int(getattr(dm, "_orbit_weight_epoch", 0)) == 0


def test_apply_mixed_adapter_is_atomic_on_meta_source():
    dm = _FakeMiniH3()
    orig_tail = dm.blocks[1].attn.out_proj
    orig_adaln_w = dm.blocks[0].adaln_proj.linear.weight.clone()
    orig_epoch = int(getattr(dm, "_orbit_weight_epoch", 0))
    mp = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dm))
    full_sd = {
        "blocks.1.attn.out_proj.comfy_quant": torch.tensor([123, 125], dtype=torch.uint8),
        "blocks.1.attn.out_proj.weight": torch.zeros((16, 16), dtype=torch.int8),
        "blocks.0.adaln_proj.linear.weight": torch.empty((16, 4), dtype=torch.float16, device="meta"),
    }
    lora_sd = {
        "blocks.0.attn.out_proj.lora_A.weight": torch.full((4, 16), 0.1, dtype=torch.float32),
        "blocks.0.attn.out_proj.lora_B.weight": torch.full((16, 4), 0.2, dtype=torch.float32),
    }
    with pytest.raises(ValueError, match="meta tensor"):
        apply_mixed_adapter_to_svdquant_model(
            mp,
            full_sd=full_sd,
            lora_sd=lora_sd,
            dequantize_full_fn=lambda _n, _b, _o: torch.ones((16, 16), dtype=torch.float32),
        )
    assert dm.blocks[1].attn.out_proj is orig_tail
    assert torch.equal(dm.blocks[0].adaln_proj.linear.weight, orig_adaln_w)
    assert int(getattr(dm, "_orbit_weight_epoch", 0)) == orig_epoch
    assert not hasattr(dm.blocks[0].attn.out_proj, "_lora_adapters")

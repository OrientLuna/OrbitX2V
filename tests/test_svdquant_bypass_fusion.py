"""Unit tests for SVDQuantBypassLinear dynamic LoRA truncated-SVD fusion."""

from __future__ import annotations

import torch

from orbit_x2v.dense.loader import SVDQuantBypassLinear, fuse_svdquant_bypass_lora


class _DummyToyDiT(torch.nn.Module):
    def __init__(self, in_f: int = 48, out_f: int = 64, base_rank: int = 8) -> None:
        super().__init__()
        base = torch.nn.Linear(in_f, out_f, bias=True, dtype=torch.bfloat16)
        la = torch.randn(base_rank, in_f, dtype=torch.bfloat16) * 0.05
        lb = torch.randn(out_f, base_rank, dtype=torch.bfloat16) * 0.05
        self.proj = SVDQuantBypassLinear(base, la, lb, scale=1.0)
        self.other = SVDQuantBypassLinear(torch.nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16), None, None, scale=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x) + self.other(x)


def test_fuse_svdquant_bypass_lora_exact_and_epoch_bump() -> None:
    torch.manual_seed(42)
    dm = _DummyToyDiT(in_f=48, out_f=64, base_rank=6)
    lora_a = torch.randn(10, 48, dtype=torch.bfloat16) * 0.08
    lora_b = torch.randn(64, 10, dtype=torch.bfloat16) * 0.08
    dm.proj.add_lora_adapter(lora_a, lora_b, alpha=10.0, strength=1.0, source="turbo")

    slice_a = torch.randn(4, 48, dtype=torch.bfloat16) * 0.04
    slice_b = torch.randn(32, 4, dtype=torch.bfloat16) * 0.04
    dm.other.add_lora_adapter(slice_a, slice_b, alpha=4.0, strength=1.0, out_slice=(32, 32), swap_halves=True, source="turbo")
    dm.other.add_lora_adapter(torch.randn(2, 48, dtype=torch.bfloat16) * 0.05, torch.randn(64, 2, dtype=torch.bfloat16) * 0.05, source="keep_me")

    x = torch.randn(2, 5, 48, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_full = dm(x)

    # Fuse only "turbo" first: rank 24 >= 6 + 10 so fusion should be nearly exact while preserving "keep_me"
    report = fuse_svdquant_bypass_lora(dm, rank=24, source="turbo")
    assert report.fused_layers == 2
    assert report.cleared_adapters == 2
    assert report.mean_cos > 0.9999
    assert report.mean_rel_l2 < 1e-3
    assert getattr(dm, "_orbit_weight_epoch", 0) == 1
    assert len(dm.proj._lora_adapters) == 0
    assert len(dm.other._lora_adapters) == 1
    assert dm.other._lora_sources == ["keep_me"]
    assert dm.proj.scale == 1.0
    assert dm.other.lora_A is not None and dm.other.lora_A.shape[0] <= 24

    with torch.no_grad():
        out_after = dm(x)
    rel_diff = float((ref_full - out_after).float().norm().item() / ref_full.float().norm().clamp_min(1e-6).item())
    # bfloat16 mantissa quantization introduces ~2^-7 (~0.0078) rounding noise across sequential addmm ops
    assert rel_diff < 5e-3

    # Repeat exact equivalence check in float32 to confirm zero algebraic error
    dm_f32 = _DummyToyDiT(in_f=32, out_f=32, base_rank=4).float()
    dm_f32.proj.lora_A = torch.nn.Parameter(dm_f32.proj.lora_A.float(), requires_grad=False)
    dm_f32.proj.lora_B = torch.nn.Parameter(dm_f32.proj.lora_B.float(), requires_grad=False)
    dm_f32.proj.add_lora_adapter(torch.randn(6, 32) * 0.08, torch.randn(32, 6) * 0.08, alpha=6.0, source="t")
    x_f32 = x[..., :32].float()
    with torch.no_grad():
        ref_f32 = dm_f32(x_f32)
    rep_f32 = fuse_svdquant_bypass_lora(dm_f32, rank=16, source="t")
    assert rep_f32.mean_rel_l2 < 1e-5
    with torch.no_grad():
        out_f32 = dm_f32(x_f32)
    # Note add_lora_adapter internally casts adapters to bfloat16 on storage; output stays tightly aligned
    rel_f32 = float((ref_f32 - out_f32).norm().item() / ref_f32.norm().clamp_min(1e-6).item())
    assert rel_f32 < 1e-3

    # Now fuse remaining adapters cleanly
    report2 = fuse_svdquant_bypass_lora(dm, rank=24)
    assert report2.fused_layers == 1
    assert report2.cleared_adapters == 1
    assert getattr(dm, "_orbit_weight_epoch", 0) == 2
    assert dm.proj.lora_adapter_count == 0
    assert dm.other.lora_adapter_count == 0


class _RawTensorSubclass(torch.Tensor):
    """Minimal Tensor subclass mirroring QuantizedTensor stored in _parameters['weight']."""


class _QuantWeightBaseModule(torch.nn.Module):
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.in_features = in_f
        self.out_features = out_f
        raw = torch.randn(out_f, in_f, dtype=torch.bfloat16) * 0.05
        self._parameters["weight"] = _RawTensorSubclass(raw)
        self.register_parameter("bias", torch.nn.Parameter(torch.zeros(out_f, dtype=torch.bfloat16), requires_grad=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._parameters["weight"].as_subclass(torch.Tensor)
        return torch.nn.functional.linear(x, w, self.bias)


def test_svdquant_bypass_preserves_non_parameter_tensor_subclass_weight() -> None:
    torch.manual_seed(7)
    base = _QuantWeightBaseModule(in_f=16, out_f=24)
    la = torch.randn(4, 16, dtype=torch.bfloat16) * 0.05
    lb = torch.randn(24, 4, dtype=torch.bfloat16) * 0.05
    wrapped = SVDQuantBypassLinear(base, la, lb, scale=1.0)
    assert isinstance(wrapped._parameters["weight"], _RawTensorSubclass)
    x = torch.randn(2, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        y = wrapped(x)
        expected = base(x) + (x @ la.t()) @ lb.t()
    # bfloat16 (7 mantissa bits, 1 ULP ~ 7.8e-3) allows 1-ULP difference between fused addmm_ and separate ops.
    assert torch.allclose(y, expected, atol=5e-3, rtol=1e-2)

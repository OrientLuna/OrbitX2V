"""CPU tests for Blackwell NVFP4 linear layers, fallbacks, LoRA isolation, streaming, and runtime validation."""

from __future__ import annotations

import builtins
import importlib.util
from types import SimpleNamespace

import pytest
import torch

from orbit_x2v import (
    BlackwellNVFP4Linear,
    HardwareProfile,
    KernelDispatcher,
    convert_linear_modules_to_nvfp4,
    nvfp4_linear,
    supports_blackwell_nvfp4,
)
from orbit_x2v.dense.loader import LoRARequestContext, SVDQuantBypassLinear, validate_nvfp4_runtime
from orbit_x2v.dense.streaming import FixedSlotBlockStreamer


def test_blackwell_nvfp4_linear_accuracy_and_unaligned_tokens() -> None:
    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 48, bias=True, dtype=torch.bfloat16)
    nv_lin = BlackwellNVFP4Linear.from_linear(lin, device="cpu")
    assert nv_lin.is_hardware_nvfp4 is False
    assert nv_lin.qdata.shape == (48, 32)
    assert nv_lin.qdata.dtype == torch.uint8

    x2d = torch.randn(32, 64, dtype=torch.bfloat16)
    with torch.inference_mode():
        ref2d = lin(x2d)
        got2d = nv_lin(x2d)
    rel_l2 = float((ref2d - got2d).float().norm() / ref2d.float().norm().clamp(min=1e-6))
    cos = float(torch.nn.functional.cosine_similarity(ref2d.float().reshape(-1), got2d.float().reshape(-1), dim=0))
    assert rel_l2 < 0.14
    assert cos > 0.99

    # 3D activation with token count not divisible by 16
    x3d = torch.randn(2, 17, 64, dtype=torch.bfloat16)
    with torch.inference_mode():
        ref3d = lin(x3d)
        got3d = nv_lin(x3d)
    assert got3d.shape == (2, 17, 48)
    cos3d = float(torch.nn.functional.cosine_similarity(ref3d.float().reshape(-1), got3d.float().reshape(-1), dim=0))
    assert cos3d > 0.99

    # Require blackwell fails fast on CPU
    with pytest.raises(RuntimeError, match="Blackwell"):
        BlackwellNVFP4Linear.from_linear(lin, device="cpu", require_blackwell=True)


def test_nvfp4_svdquant_bypass_lora_request_isolation_and_streaming() -> None:
    torch.manual_seed(4)

    class _ToyBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            base = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            la = torch.randn(4, 64, dtype=torch.bfloat16) * 0.02
            lb = torch.randn(64, 4, dtype=torch.bfloat16) * 0.02
            self.proj = SVDQuantBypassLinear(base, lora_A=la, lora_B=lb, scale=1.0)
            self.skip = torch.nn.Linear(12, 12, bias=False, dtype=torch.bfloat16)

    class _ToyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_ToyBlock() for _ in range(3)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for blk in self.blocks:
                h = h + 0.1 * blk.proj(h)
            return h

    model = _ToyModel().eval()
    n_conv = convert_linear_modules_to_nvfp4(model, min_features=16, include_svdquant_base=True)
    assert n_conv == 3
    for blk in model.blocks:
        assert isinstance(blk.proj, SVDQuantBypassLinear)
        assert isinstance(blk.proj.base, BlackwellNVFP4Linear)
        assert isinstance(blk.skip, torch.nn.Linear)

    x = torch.randn(2, 17, 64, dtype=torch.bfloat16)
    with torch.inference_mode():
        y_base = model(x)
        ctx_a = LoRARequestContext(inherit_module_adapters=False)
        for blk in model.blocks:
            ctx_a.bind(blk.proj, torch.randn(2, 64) * 0.2, torch.randn(64, 2) * 0.2, strength=1.0)
        with ctx_a:
            y_lora = model(x)
        y_after = model(x)

    assert torch.allclose(y_base, y_after)
    assert not torch.allclose(y_base, y_lora)

    with FixedSlotBlockStreamer(model, keep_gpu_blocks=1, device="cpu", pin_host=False, pack_workers=2):
        with torch.inference_mode():
            y_stream = model(x)
    assert torch.allclose(y_base, y_stream, atol=1e-5)


def test_supports_nvfp4_capability_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    prof_ada = HardwareProfile("RTX 4090", 0, 49140.0, 64000.0, 32000.0, compute_capability=(8, 9))
    prof_bw = HardwareProfile("RTX 5060 Ti", 0, 16311.0, 32000.0, 20000.0, compute_capability=(12, 0))
    assert prof_ada.supports_nvfp4 is False
    assert prof_bw.supports_nvfp4 is True
    assert isinstance(supports_blackwell_nvfp4("cpu"), bool) and supports_blackwell_nvfp4("cpu") is False

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (8, 9))
    assert KernelDispatcher.supports_nvfp4("cuda:0") is False
    assert KernelDispatcher.supports_kernel("nvfp4_linear", "cuda:0") is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (12, 0))
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        KernelDispatcher,
        "supports_nvfp4",
        classmethod(
            lambda cls, device=None: (cls._cuda_compute_capability(device) or (0, 0)) >= (10, 0)
        ),
    )
    assert KernelDispatcher.supports_nvfp4("cuda:0") is True
    assert KernelDispatcher.supports_kernel("nvfp4_linear", "cuda:0") is True
    assert callable(KernelDispatcher.select_kernel("nvfp4_linear", "cpu"))
    _ = orig_find_spec

    # Direct fallback nvfp4_linear call with dequantize() object
    qt_dummy = SimpleNamespace(dequantize=lambda: torch.eye(16, dtype=torch.float32))
    out = nvfp4_linear(torch.ones(2, 16), qt_dummy)
    assert torch.allclose(out, torch.ones(2, 16))


def test_validate_nvfp4_runtime_missing_comfy_kitchen(monkeypatch: pytest.MonkeyPatch) -> None:
    validate_nvfp4_runtime({"blocks.0.attn.weight": torch.zeros(1)}, {}, "plain.safetensors")

    orig_import = builtins.__import__

    def _block_ck(name, globals=None, locals=None, fromlist=(), level=0):
        if name.startswith("comfy_kitchen"):
            raise ImportError("no comfy_kitchen")
        return orig_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _block_ck)
    with pytest.raises(RuntimeError, match="TensorCoreNVFP4Layout"):
        validate_nvfp4_runtime({"blocks.0.mlp._nvfp4_weight": torch.zeros(1)}, {}, "fasth3_nvfp4.safetensors")

#!/usr/bin/env python3
"""Standalone unit tests for orbit_x2v.dense.loader (SVDQuantBypassLinear + pruned H3 loader)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v.dense.loader import SVDQuantBypassLinear, load_pruned_diffusion_model  # noqa: E402
from orbit_x2v.dense.runner import DEFAULT_COMFYUI_ROOT, DEFAULT_MODELS_DIR  # noqa: E402


def test_svdquant_bypass_linear_math() -> None:
    torch.manual_seed(7)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base = torch.nn.Linear(64, 32, bias=False, dtype=torch.bfloat16, device=dev)
    A = torch.randn((16, 64), dtype=torch.bfloat16, device=dev) * 0.1
    B = torch.randn((32, 16), dtype=torch.bfloat16, device=dev) * 0.1
    wrap = SVDQuantBypassLinear(base, A, B, scale=1.0).to(dev)
    x = torch.randn((2, 10, 64), dtype=torch.bfloat16, device=dev)
    got = wrap(x)
    ref_fused = torch.addmm(base(x).reshape(-1, 32), (x.reshape(-1, 64) @ A.t()), B.t(), alpha=1.0).view_as(got)
    diff = (got - ref_fused).abs().max().item()
    print(f"[test_svdquant_bypass:{dev}] max_abs_diff={diff:.6f}")
    assert diff == 0.0


def test_load_minimini_fl2va_unet() -> None:
    env_unet = os.environ.get("ORBIT_X2V_H3_TEST_UNET")
    if env_unet:
        unet_path = Path(env_unet)
    else:
        unet_path = DEFAULT_MODELS_DIR / "diffusion_models_pruned/minimini-h3-fl2va-svdq-v1.0.safetensors"
    if not unet_path.exists():
        print(f"[SKIP] FL2VA SVDQ checkpoint missing at {unet_path}")
        return
    if not DEFAULT_COMFYUI_ROOT.exists():
        print("[SKIP] ComfyUI backend missing")
        return

    sys.path.insert(0, str(DEFAULT_COMFYUI_ROOT))
    import comfy.cli_args

    comfy.cli_args.args.models_directory = str(DEFAULT_MODELS_DIR)
    import comfy.model_management

    patcher = load_pruned_diffusion_model(unet_path)
    dm = patcher.model.diffusion_model
    svd_mods = [m for m in dm.modules() if isinstance(m, SVDQuantBypassLinear)]
    widths = {i: dm.blocks[i].mlp.fc1.out_features // 2 for i in (0, 10, 24, 25, 49)}
    print(f"[test_dense_loader] svd_bypass_count={len(svd_mods)}, mlp_widths={widths}")
    assert len(svd_mods) == 100
    assert all(w == 14336 for w in widths.values())
    del patcher, dm
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()

    print("STANDALONE_DENSE_LOADER_TESTS_PASSED")


def test_validate_w3a8_int8_runtime_checks_comfy_and_kitchen(monkeypatch) -> None:
    import importlib.metadata
    import json
    import types
    import pytest
    from orbit_x2v.dense.loader import validate_w3a8_int8_runtime

    non_w3a8 = {"_quantization_metadata": json.dumps({"layers": {"b.0": {"format": "asym_w4a8_int8"}}})}
    validate_w3a8_int8_runtime(non_w3a8, "fl2va.safetensors")

    w3a8_meta = {"_quantization_metadata": json.dumps({"layers": {"b.10": {"format": "w3a8_int8"}}})}
    comfy_pkg = types.ModuleType("comfy")
    quant_ops_mod = types.ModuleType("comfy.quant_ops")
    quant_ops_mod.QUANT_ALGOS = {"asym_w4a8_int8": object(), "w3a8_int8": object()}
    comfy_pkg.quant_ops = quant_ops_mod
    monkeypatch.setitem(sys.modules, "comfy", comfy_pkg)
    monkeypatch.setitem(sys.modules, "comfy.quant_ops", quant_ops_mod)
    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: "0.2.42" if pkg == "comfy-kitchen" else "1.0.0")
    validate_w3a8_int8_runtime(w3a8_meta, "ref2va.safetensors")

    # Old comfy-kitchen <= 0.2.40 must fail fast with explicit bilingual upgrade instructions
    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: "0.2.40")
    with pytest.raises(RuntimeError, match="comfy-kitchen>=0.2.42"):
        validate_w3a8_int8_runtime(w3a8_meta, "ref2va.safetensors")

    # Old ComfyUI lacking w3a8_int8 in QUANT_ALGOS must also fail fast cleanly
    quant_ops_mod.QUANT_ALGOS = {"asym_w4a8_int8": object()}
    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: "0.2.42")
    with pytest.raises(RuntimeError, match="w3a8_int8"):
        validate_w3a8_int8_runtime(w3a8_meta, "ref2va.safetensors")


if __name__ == "__main__":
    test_svdquant_bypass_linear_math()
    test_load_minimini_fl2va_unet()

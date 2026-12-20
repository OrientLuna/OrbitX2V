"""Unit and integration tests for v0.9.1 OrbitX2V streaming quantization engine."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


def _make_synthetic_ckpt(path: Path, *, in_features: int = 256, out_features: int = 64, n_blocks: int = 2) -> Path:
    import torch
    from safetensors.torch import save_file

    gen = torch.Generator(device="cpu").manual_seed(1234)
    tensors: dict[str, torch.Tensor] = {}
    for b in range(n_blocks):
        tensors[f"blocks.{b}.attn.qkv_proj.weight"] = torch.randn((out_features, in_features), generator=gen, dtype=torch.bfloat16) * 0.05
        tensors[f"blocks.{b}.attn.out_proj.weight"] = torch.randn((out_features, in_features), generator=gen, dtype=torch.bfloat16) * 0.05
        tensors[f"blocks.{b}.attn.comfy_attention.config"] = torch.tensor(
            list(b'{"attention":"comfy_kitchen_int8"}'), dtype=torch.uint8
        )
        tensors[f"blocks.{b}.norm1.weight"] = torch.ones((out_features,), dtype=torch.bfloat16)
    save_file(tensors, str(path), metadata={"source": "synthetic_test"})
    return path


def test_cli_solvers_and_plan_zero_torch(tmp_path: Path) -> None:
    ckpt = _make_synthetic_ckpt(tmp_path / "syn.safetensors")

    # Verify CLI `solvers --json` runs without importing torch or comfy.
    code_solvers = (
        "import sys; from orbit_x2v.cli import main; "
        "sys.argv = ['orbit-x2v', 'quantize', 'solvers', '--json']; "
        "main(); "
        "assert 'torch' not in sys.modules, 'torch imported by quantize solvers!'; "
        "assert 'comfy' not in sys.modules, 'comfy imported by quantize solvers!'"
    )
    r1 = subprocess.run([sys.executable, "-c", code_solvers], capture_output=True, text=True, check=True)
    data1 = json.loads(r1.stdout)
    names = {s["name"] for s in data1["solvers"]}
    assert {"convrot_ldlq", "rtn"} <= names

    # Verify CLI `plan --json` runs without importing torch or comfy.
    code_plan = (
        "import sys; from orbit_x2v.cli import main; "
        f"sys.argv = ['orbit-x2v', 'quantize', 'plan', {str(ckpt)!r}, '--format', 'hybrid_w6', "
        "'--w6-edge', '1', '--w6-tail', '0', '--json']; "
        "main(); "
        "assert 'torch' not in sys.modules, 'torch imported by quantize plan!'; "
        "assert 'comfy' not in sys.modules, 'comfy imported by quantize plan!'"
    )
    r2 = subprocess.run([sys.executable, "-c", code_plan], capture_output=True, text=True, check=True)
    data2 = json.loads(r2.stdout)
    assert data2["n_blocks"] == 2
    assert data2["n_target_layers"] == 4
    assert data2["format_counts"] == {"w6a8_int8": 2, "asym_w4a8_int8": 2}
    assert data2["requires_hessian"] is True
    assert data2["budget"]["fits_ram"] is True


def test_regular_hadamard_and_convrot_dequant() -> None:
    import torch
    from orbit_x2v.quantize.math_convrot import (
        convrot_rotate_cols,
        dequantize_int8_convrot,
        regular_hadamard,
    )

    h = regular_hadamard(256, dtype=torch.float64, device="cpu")
    eye = torch.eye(256, dtype=torch.float64)
    assert torch.allclose(h, h.T, atol=1e-12)
    assert torch.allclose(h @ h, eye, atol=1e-12)

    gen = torch.Generator(device="cpu").manual_seed(7)
    w = torch.randn((32, 256), generator=gen, dtype=torch.float32)
    h32 = regular_hadamard(256, dtype=torch.float32, device="cpu")
    w_rot = convrot_rotate_cols(w, h32, 256)
    sc = (w_rot.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
    q = (w_rot / sc).round().clamp(-127, 127).to(torch.int8)
    rec = dequantize_int8_convrot(q, sc, group_size=256, dtype=torch.float32, device="cpu")
    assert float((w - rec).abs().max().item()) < 0.05


def test_prepare_hessian_dead_channels_and_damping() -> None:
    import torch
    from orbit_x2v.quantize.math_convrot import prepare_hessian

    x = torch.randn((32, 16), dtype=torch.float32)
    x[:, 3] = 0.0  # dead channel
    h = x.T @ x
    h_d, dead = prepare_hessian(h, damp=0.01, device="cpu")
    assert h_d.dtype == torch.float64
    assert bool(dead[3].item()) is True
    assert float(h_d[3, 3].item()) == pytest.approx(1.0)
    assert float(h_d[3, :].abs().sum().item()) == pytest.approx(1.0)
    assert torch.allclose(h_d, h_d.T, atol=1e-12)


def _unpack_codes_for_test(qdata_i8, k: int, bits: int):
    import torch

    u8 = qdata_i8.view(torch.uint8).to(torch.int64)
    n = u8.shape[0]
    if bits == 4:
        lo = u8 & 0xF
        hi = (u8 >> 4) & 0xF
        return torch.stack([lo, hi], dim=-1).reshape(n, k).to(torch.int32)
    raise NotImplementedError(f"test unpack not implemented for bits={bits}")


def test_convrot_ldlq_hessian_scale_invariance_and_beats_rtn() -> None:
    import torch
    from orbit_x2v.quantize.contracts import (
        HessianStats,
        LayerDescriptor,
        MemoryBudget,
        TargetSpec,
        get_solver,
    )
    from orbit_x2v.quantize.math_convrot import default_asym_codebook, dequantize_grouped_w4a8_reference
    from orbit_x2v.quantize.writer import MemoryCollectingSink

    gen = torch.Generator(device="cpu").manual_seed(2026)
    n, k = 64, 256
    # Strongly correlated inputs so Hessian-aware LDLQ clearly outperforms RTN.
    z = torch.randn((1024, 32), generator=gen, dtype=torch.float32)
    proj = torch.randn((32, k), generator=gen, dtype=torch.float32)
    x = z @ proj + 0.05 * torch.randn((1024, k), generator=gen, dtype=torch.float32)
    # Add channel outliers along a subset of input coordinates.
    outlier = torch.ones((k,), dtype=torch.float32)
    outlier[:16] = 8.0
    x = x * outlier
    h = (x.T @ x) / float(x.shape[0])
    w = torch.randn((n, k), generator=gen, dtype=torch.float32) * 0.1

    layer = LayerDescriptor(name="blocks.0.attn.qkv_proj", out_features=n, in_features=k)
    target = TargetSpec(fmt="asym_w4a8_int8", group_size=16, convrot=True, convrot_groupsize=256, damp=0.01)
    budget = MemoryBudget(max_vram_gib=0.0, max_ram_gib=8.0)

    ldlq = get_solver("convrot_ldlq")
    rtn = get_solver("rtn")
    p_ldlq = ldlq.plan(layer, target, budget)
    p_rtn = rtn.plan(layer, target, budget)

    s1, s2, sr = MemoryCollectingSink(), MemoryCollectingSink(), MemoryCollectingSink()
    ldlq.solve(w, HessianStats(matrix=h, n_tokens=1024), p_ldlq, s1)
    ldlq.solve(w, HessianStats(matrix=h * 100.0, n_tokens=1024), p_ldlq, s2)
    rtn.solve(w, None, p_rtn, sr)

    # Exact Hessian scale invariance: H vs 100 * H produces identical codes and scales.
    for key in ("weight", "weight_s_rel", "weight_s_channel"):
        t1 = s1.payloads[0].tensors[key][0]
        t2 = s2.payloads[0].tensors[key][0]
        assert torch.equal(t1.view(torch.uint8), t2.view(torch.uint8)), f"Mismatch on {key}"

    lv, _ = default_asym_codebook(4, device="cpu")

    def _h_weighted_err(payload) -> float:
        q_i8 = payload.tensors["weight"][0]
        sr_fp8 = payload.tensors["weight_s_rel"][0]
        sch = payload.tensors["weight_s_channel"][0]
        try:
            from comfy_kitchen.tensor import AsymW4A8Int8Layout, TensorCoreAsymW4A8Params

            cb = payload.tensors["weight_codebook"][0]
            params = TensorCoreAsymW4A8Params(
                scale=sr_fp8,
                orig_dtype=torch.float32,
                orig_shape=(n, k),
                s_channel=sch,
                codebook=cb,
                group_size=16,
                convrot_groupsize=256,
                symmetric=True,
                bits=4,
            )
            w_hat = AsymW4A8Int8Layout.dequantize(q_i8, params).float()
        except Exception:
            u = _unpack_codes_for_test(q_i8, k, 4)
            w_hat = dequantize_grouped_w4a8_reference(
                u, sr_fp8, sch, lv, bits=4, group_size=16, convrot_groupsize=256
            )
        diff = w - w_hat
        return float(((diff @ h) * diff).sum().item())

    err_ldlq = _h_weighted_err(s1.payloads[0])
    err_rtn = _h_weighted_err(sr.payloads[0])
    assert err_ldlq < 0.85 * err_rtn, f"Expected LDLQ to cut H-weighted error >=15%, got ldlq={err_ldlq:.6f} vs rtn={err_rtn:.6f}"


def test_streaming_quantizer_resume_and_stock_decode(tmp_path: Path) -> None:
    import torch
    from safetensors import safe_open
    from orbit_x2v.quantize.contracts import MemoryBudget, get_solver
    from orbit_x2v.quantize.streaming import StreamingBlockQuantizer
    from orbit_x2v.quantize.writer import QuantizeCheckpointJournal

    src = _make_synthetic_ckpt(tmp_path / "src.safetensors", in_features=256, out_features=64, n_blocks=2)
    work = tmp_path / "work"
    out_full = tmp_path / "out_full.safetensors"
    out_resumed = tmp_path / "out_resumed.safetensors"

    solver = get_solver("rtn")
    budget = MemoryBudget(max_vram_gib=0.0, max_ram_gib=8.0)
    q = StreamingBlockQuantizer(
        solver, budget, target_format="w4a8", group_size=16, convrot_groupsize=256, panel_size=128
    )

    # Full run baseline.
    rep_full = q.quantize(src, out_full)
    assert rep_full["n_blocks"] == 2
    assert rep_full["n_quantized_layers"] == 4

    # Simulated crash after block 0 committed.
    def _boom(b_idx: int) -> None:
        if b_idx == 0:
            raise RuntimeError("simulated interruption")

    with pytest.raises(RuntimeError, match="simulated interruption"):
        q.quantize(src, out_resumed, work_dir=work, resume=False, after_block_hook=_boom)

    # Stale fingerprint must be refused on resume.
    with pytest.raises(ValueError, match="Resume fingerprint mismatch"):
        QuantizeCheckpointJournal(work, "deadbeef" * 8, resume=True)

    # Valid resume finishes block 1 and matches full output verbatim.
    rep_res = q.quantize(src, out_resumed, work_dir=work, resume=True)
    assert rep_res["resumed_blocks"] == 1
    assert rep_res["n_quantized_layers"] == 4

    with safe_open(str(out_full), framework="pt", device="cpu") as f1, safe_open(str(out_resumed), framework="pt", device="cpu") as f2:
        k1, k2 = sorted(f1.keys()), sorted(f2.keys())
        assert k1 == k2
        # Untouched passthrough tensors (including comfy_attention.config) preserved verbatim.
        assert "blocks.0.attn.comfy_attention.config" in k2
        raw_cfg = bytes(f2.get_tensor("blocks.0.attn.comfy_attention.config").tolist()).decode("utf-8")
        assert json.loads(raw_cfg) == {"attention": "comfy_kitchen_int8"}
        for k in k1:
            assert torch.equal(f1.get_tensor(k).view(torch.uint8), f2.get_tensor(k).view(torch.uint8)), k

    # Stock comfy_kitchen decode check (when installed in this environment).
    ck = pytest.importorskip("comfy_kitchen.tensor")
    with safe_open(str(out_resumed), framework="pt", device="cpu") as f:
        meta = json.loads(f.metadata()["_quantization_metadata"])
        assert "blocks.0.attn.qkv_proj" in meta["layers"]
        qdata = f.get_tensor("blocks.0.attn.qkv_proj.weight")
        sr = f.get_tensor("blocks.0.attn.qkv_proj.weight_s_rel")
        sch = f.get_tensor("blocks.0.attn.qkv_proj.weight_s_channel")
        cb = f.get_tensor("blocks.0.attn.qkv_proj.weight_codebook")
        assert sr.dtype == torch.float8_e4m3fn
        if hasattr(ck, "AsymW4A8Int8Layout") and hasattr(ck, "TensorCoreAsymW4A8Params"):
            params = ck.TensorCoreAsymW4A8Params(
                scale=sr,
                orig_dtype=torch.bfloat16,
                orig_shape=(64, 256),
                s_channel=sch,
                codebook=cb,
                group_size=16,
                convrot_groupsize=256,
                symmetric=True,
                bits=4,
            )
            w_dec = ck.AsymW4A8Int8Layout.dequantize(qdata, params)
            assert w_dec.shape == (64, 256)
            assert torch.isfinite(w_dec).all()

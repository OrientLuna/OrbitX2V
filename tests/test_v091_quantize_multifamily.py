"""Additional unit tests for v0.9.1 multi-family profiles, allocator, NVFP4 Four-Over-Six, and verifier."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_multifamily_profile_discovery_preserves_prefixes() -> None:
    from orbit_x2v.quantize.profiles import discover_model_layers

    # 1) MiniMax-H3
    h3_hdr = {
        "blocks.0.attn.qkv_proj.weight": {"dtype": "BF16", "shape": [16128, 5376]},
        "blocks.0.mlp.fc2.weight": {"dtype": "BF16", "shape": [5376, 14336]},
        "blocks.0.norm1.weight": {"dtype": "BF16", "shape": [5376]},
    }
    fam, pfx, layers = discover_model_layers(h3_hdr)
    assert fam == "minimax_h3" and pfx == "" and len(layers) == 2

    # 2) LTX-2.5 (preserves transformer_blocks., tags audio/video/cross, QKV shared group)
    ltx_hdr = {
        "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight": {"dtype": "I8", "shape": [4096, 4096]},
        "model.diffusion_model.transformer_blocks.0.attn1.to_k.weight": {"dtype": "I8", "shape": [4096, 4096]},
        "model.diffusion_model.transformer_blocks.0.attn1.to_v.weight": {"dtype": "I8", "shape": [4096, 4096]},
        "model.diffusion_model.transformer_blocks.0.audio_attn1.to_out.0.weight": {"dtype": "I8", "shape": [2048, 2048]},
        "model.diffusion_model.transformer_blocks.0.audio_to_video_attn.to_q.weight": {"dtype": "I8", "shape": [2048, 4096]},
        "model.diffusion_model.transformer_blocks.0.attn1.to_gate_logits.weight": {"dtype": "BF16", "shape": [32, 4096]},
    }
    fam, pfx, layers = discover_model_layers(ltx_hdr)
    assert fam == "ltx25" and pfx == "model.diffusion_model."
    assert len(layers) == 5  # gate_logits skipped (out_features=32 < 64)
    by_name = {l.name: l for l in layers}
    assert by_name["transformer_blocks.0.audio_attn1.to_out.0"].modality == "audio"
    assert by_name["transformer_blocks.0.audio_to_video_attn.to_q"].modality == "cross"
    assert (
        by_name["transformer_blocks.0.attn1.to_q"].shared_input_group
        == by_name["transformer_blocks.0.attn1.to_k"].shared_input_group
        == by_name["transformer_blocks.0.attn1.to_v"].shared_input_group
    )

    # 3) Wan2.2 (QKV shared input group + cross K/V shared group)
    wan_hdr = {
        "blocks.0.self_attn.q.weight": {"dtype": "F8_E4M3", "shape": [5120, 5120]},
        "blocks.0.self_attn.k.weight": {"dtype": "F8_E4M3", "shape": [5120, 5120]},
        "blocks.0.self_attn.v.weight": {"dtype": "F8_E4M3", "shape": [5120, 5120]},
        "blocks.0.cross_attn.k.weight": {"dtype": "F8_E4M3", "shape": [5120, 5120]},
        "blocks.0.cross_attn.v.weight": {"dtype": "F8_E4M3", "shape": [5120, 5120]},
        "blocks.0.ffn.0.weight": {"dtype": "F8_E4M3", "shape": [13824, 5120]},
    }
    fam, pfx, layers = discover_model_layers(wan_hdr)
    assert fam == "wan22" and pfx == "" and len(layers) == 6
    by_name = {l.name: l for l in layers}
    assert by_name["blocks.0.self_attn.q"].shared_input_group == by_name["blocks.0.self_attn.v"].shared_input_group
    assert by_name["blocks.0.cross_attn.k"].shared_input_group == by_name["blocks.0.cross_attn.v"].shared_input_group

    # 4) HunyuanVideo 1.5 (MUST preserve double_blocks. prefix!)
    hy_hdr = {
        "double_blocks.0.img_attn_qkv.weight": {"dtype": "F8_E4M3", "shape": [6144, 2048]},
        "double_blocks.0.txt_mlp.fc1.weight": {"dtype": "F8_E4M3", "shape": [8192, 2048]},
    }
    fam, pfx, layers = discover_model_layers(hy_hdr)
    assert fam == "hunyuan15" and pfx == "" and len(layers) == 2
    assert layers[0].name.startswith("double_blocks.0.")
    assert {l.name: l.modality for l in layers} == {
        "double_blocks.0.img_attn_qkv": "video",
        "double_blocks.0.txt_mlp.fc1": "cross",
    }


def test_sensitivity_allocator_budget_and_modality_weights() -> None:
    from orbit_x2v.quantize.allocator import LayerSensitivity, allocate_w6_budget

    items = [
        LayerSensitivity("vid_low", 0, "video", 1000, err_w4=1.0, err_w6=0.9, extra_bytes=100),
        LayerSensitivity("aud_mid", 1, "audio", 1000, err_w4=2.0, err_w6=1.0, extra_bytes=100),
        LayerSensitivity("vid_mid", 2, "video", 1000, err_w4=2.1, err_w6=1.0, extra_bytes=100),
        LayerSensitivity("huge", 3, "video", 5000, err_w4=5.0, err_w6=1.0, extra_bytes=500),
    ]
    # Audio 1.25x weight lifts aud_mid (1.0*1.25=1.25) above vid_mid (1.1).
    res = allocate_w6_budget(items, max_extra_bytes=200)
    assert res.promoted_layers == {"aud_mid", "vid_mid"}
    assert res.total_extra_bytes == 200
    assert res.modality_counts == {"audio": 1, "video": 1}


def test_fp8_scaled_wan22_roundtrip_and_verify_cli(tmp_path: Path) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from orbit_x2v.quantize.streaming import quantize_safetensors_standalone, verify_quantized_checkpoint

    gen = torch.Generator(device="cpu").manual_seed(99)
    tensors = {}
    for b in range(2):
        for sub, shape in [
            ("self_attn.q", (128, 256)),
            ("self_attn.k", (128, 256)),
            ("ffn.0", (128, 256)),
        ]:
            w_f = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.1
            scale = w_f.abs().amax() / 448.0
            w_fp8 = (w_f / scale).to(torch.float8_e4m3fn)
            tensors[f"blocks.{b}.{sub}.weight"] = w_fp8
            tensors[f"blocks.{b}.{sub}.scale_weight"] = scale.reshape(())
            tensors[f"blocks.{b}.{sub}.scale_input"] = torch.tensor(0.5, dtype=torch.float32)
    src = tmp_path / "wan_fp8.safetensors"
    out = tmp_path / "wan_w4a8.safetensors"
    save_file(tensors, str(src))

    rep = quantize_safetensors_standalone(src, out, solver_name="rtn", target_format="w4a8")
    assert rep["family"] == "wan22"
    assert rep["n_quantized_layers"] == 6

    # Verify stale FP8 scale_weight/scale_input were stripped.
    with safe_open(str(out), framework="pt", device="cpu") as sf:
        ks = set(sf.keys())
        assert not any(k.endswith(".scale_weight") for k in ks)
        assert not any(k.endswith(".scale_input") for k in ks)

    v = verify_quantized_checkpoint(out, sample_layers=3, check_dequant=True)
    assert v["ok"] is True
    assert v["n_quantized_layers"] == 6
    assert all(d["finite"] for d in v["dequant_checked"])

    r = subprocess.run(
        [sys.executable, "-c", f"import sys; from orbit_x2v.cli import main; sys.argv=['orbit-x2v','quantize','verify',{str(out)!r},'--json']; main()"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(r.stdout)["ok"] is True


def test_nvfp4_four_over_six_ldlq_scale_invariance_and_stock_decode() -> None:
    import torch
    from orbit_x2v.quantize.contracts import HessianStats, LayerDescriptor, MemoryBudget, TargetSpec, get_solver
    from orbit_x2v.quantize.solvers_nvfp4 import (
        dequantize_nvfp4_reference,
        pack_e2m1_nibbles,
        to_blocked_scale_layout,
        unpack_e2m1_nibbles,
        from_blocked_scale_layout,
    )
    from orbit_x2v.quantize.writer import MemoryCollectingSink

    # 1) Pack/unpack & cuBLAS swizzle roundtrip
    c = torch.randint(0, 16, (128, 256), dtype=torch.uint8)
    assert torch.equal(unpack_e2m1_nibbles(pack_e2m1_nibbles(c), 256), c)
    s = torch.randn((128, 16), dtype=torch.float32)
    assert torch.equal(from_blocked_scale_layout(to_blocked_scale_layout(s), 128, 16), s)

    # 2) Correlated-input NVFP4 LDLQ beats RTN and is invariant to 100x H scaling
    gen = torch.Generator(device="cpu").manual_seed(314)
    n, k = 128, 256
    z = torch.randn((1024, 32), generator=gen, dtype=torch.float32)
    x = z @ torch.randn((32, k), generator=gen, dtype=torch.float32) + 0.05 * torch.randn((1024, k), generator=gen)
    h = (x.T @ x) / 1024.0
    w = torch.randn((n, k), generator=gen, dtype=torch.float32) * 0.2
    # Inject a few heavy-tailed elements where 4/6 scale choice matters.
    w[:, :8] *= 4.0

    layer = LayerDescriptor("blocks.0.attn.qkv_proj", n, k)
    target = TargetSpec(fmt="nvfp4", convrot=False, damp=0.01)
    budget = MemoryBudget(max_vram_gib=0.0, max_ram_gib=8.0)

    s_rtn_std = get_solver("nvfp4_rtn", scale_rule="standard")
    s_rtn_46 = get_solver("nvfp4_rtn", scale_rule="four_over_six")
    s_ldlq_46 = get_solver("nvfp4_ldlq", scale_rule="four_over_six")

    o_std, o_46, o_l1, o_l2 = (MemoryCollectingSink() for _ in range(4))
    s_rtn_std.solve(w, None, s_rtn_std.plan(layer, target, budget), o_std)
    s_rtn_46.solve(w, None, s_rtn_46.plan(layer, target, budget), o_46)
    p_l = s_ldlq_46.plan(layer, target, budget)
    s_ldlq_46.solve(w, HessianStats(h, 1024), p_l, o_l1)
    s_ldlq_46.solve(w, HessianStats(h * 100.0, 1024), p_l, o_l2)

    # Exact Hessian scale invariance: H vs 100*H
    for key in ("weight", "weight_scale", "weight_scale_2"):
        assert torch.equal(
            o_l1.payloads[0].tensors[key][0].reshape(-1).view(torch.uint8),
            o_l2.payloads[0].tensors[key][0].reshape(-1).view(torch.uint8),
        ), key

    def _decode_err(sink):
        t = sink.payloads[0].tensors
        w_ref = dequantize_nvfp4_reference(t["weight"][0], t["weight_scale"][0], t["weight_scale_2"][0], n, k)
        try:
            from comfy_kitchen.tensor import TensorCoreNVFP4Layout

            params = TensorCoreNVFP4Layout.Params(
                scale=t["weight_scale_2"][0],
                orig_dtype=torch.bfloat16,
                orig_shape=(n, k),
                block_scale=t["weight_scale"][0],
            )
            w_ck = TensorCoreNVFP4Layout.dequantize(t["weight"][0], params).float()
            assert torch.allclose(w_ref, w_ck, atol=1e-3, rtol=1e-2)
        except ImportError:
            pass
        d = w - w_ref
        return float(((d @ h) * d).sum().item()), float((d * d).sum().item())

    h_std, w_std = _decode_err(o_std)
    h_46, w_46 = _decode_err(o_46)
    h_ldlq, _ = _decode_err(o_l1)
    assert w_46 <= w_std * 1.0001, f"4/6 should never worsen per-block MSE: {w_46} vs {w_std}"
    assert h_ldlq < 0.85 * h_46, f"NVFP4 LDLQ should cut H-weighted error >=15%: {h_ldlq} vs {h_46}"


def test_int8_tensorwise_convrot_and_plain_source_dequant(tmp_path: Path) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from orbit_x2v.quantize.math_convrot import convrot_rotate_cols, regular_hadamard
    from orbit_x2v.quantize.streaming import _load_source_weight_float

    gen = torch.Generator(device="cpu").manual_seed(7)
    w_rot_orig = torch.randn((128, 256), generator=gen, dtype=torch.float32) * 0.2
    w_plain_orig = torch.randn((128, 256), generator=gen, dtype=torch.float32) * 0.2

    h_reg = regular_hadamard(256, dtype=torch.float32, device="cpu")
    w_rot = convrot_rotate_cols(w_rot_orig, h_reg, 256)
    s_rot = (w_rot.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
    q_rot = (w_rot / s_rot).round().clamp(-127, 127).to(torch.int8)

    s_plain = (w_plain_orig.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
    q_plain = (w_plain_orig / s_plain).round().clamp(-127, 127).to(torch.int8)

    cq_rot = torch.tensor(
        list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode("utf-8")),
        dtype=torch.uint8,
    )
    cq_plain = torch.tensor(
        list(json.dumps({"format": "int8_tensorwise", "convrot": False}).encode("utf-8")),
        dtype=torch.uint8,
    )

    p = tmp_path / "src_int8.safetensors"
    save_file(
        {
            "model.diffusion_model.blocks.0.attn.qkv_proj.weight": q_rot,
            "model.diffusion_model.blocks.0.attn.qkv_proj.weight_scale": s_rot,
            "model.diffusion_model.blocks.0.attn.qkv_proj.comfy_quant": cq_rot,
            "model.diffusion_model.blocks.0.attn.out_proj.weight": q_plain,
            "model.diffusion_model.blocks.0.attn.out_proj.weight_scale": s_plain,
            "model.diffusion_model.blocks.0.attn.out_proj.comfy_quant": cq_plain,
        },
        str(p),
    )

    with safe_open(str(p), framework="pt", device="cpu") as sf:
        ks = set(sf.keys())
        got_rot = _load_source_weight_float(sf, ks, "model.diffusion_model.blocks.0.attn.qkv_proj", 256)
        got_plain = _load_source_weight_float(sf, ks, "model.diffusion_model.blocks.0.attn.out_proj", 256)

    # Must match dequantized floats (~0.002), NOT raw INT8 integers (~0.2-127)!
    assert (got_rot - w_rot_orig).abs().max().item() < 0.02
    assert (got_plain - w_plain_orig).abs().max().item() < 0.02
    assert got_rot.std().item() < 0.5
    assert got_plain.std().item() < 0.5


def test_hybrid_nvfp4_w6_streaming_ucache_and_sensitivity(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file
    from orbit_x2v.quantize.allocator import LayerSensitivity, allocate_w6_budget
    from orbit_x2v.quantize.contracts import HessianStats, LayerDescriptor, MemoryBudget, get_solver
    from orbit_x2v.quantize.solvers_nvfp4 import _original_basis_reverse_cholesky
    from orbit_x2v.quantize.streaming import (
        StreamingBlockQuantizer,
        compute_layer_w4_w6_sensitivity,
        estimate_quantize_plan,
        verify_quantized_checkpoint,
    )

    gen = torch.Generator(device="cpu").manual_seed(123)
    tensors = {}
    hess_by_block: dict[int, dict[str, HessianStats]] = {}
    for b in range(3):
        z = torch.randn((512, 32), generator=gen, dtype=torch.float32)
        x = z @ torch.randn((32, 256), generator=gen, dtype=torch.float32) + 0.05 * torch.randn((512, 256), generator=gen)
        h = (x.T @ x) / 512.0
        hess_by_block[b] = {}
        for sub in ("self_attn.q", "self_attn.k"):
            w = torch.randn((128, 256), generator=gen, dtype=torch.float32) * 0.1
            tensors[f"blocks.{b}.{sub}.weight"] = w.to(torch.bfloat16)
            hess_by_block[b][f"blocks.{b}.{sub}"] = HessianStats(h, 512, basis="original")

    src = tmp_path / "mini_wan_bf16.safetensors"
    out = tmp_path / "mini_wan_hybrid_nvfp4_w6.safetensors"
    save_file(tensors, str(src))

    # Plan check with hybrid_nvfp4_w6 + w6_layer_names override
    w6_override = {"blocks.0.self_attn.q", "blocks.2.self_attn.k"}
    plan = estimate_quantize_plan(
        src,
        target_format="hybrid_nvfp4_w6",
        solver_name="nvfp4_ldlq",
        scale_rule="standard",
        w6_layer_names=w6_override,
        max_vram_gib=0.0,
        max_ram_gib=8.0,
    )
    assert plan["n_skipped_incompatible"] == 0
    assert plan["format_counts"] == {"w6a8_int8": 2, "nvfp4": 4}

    # E2E streaming quantize with shared-input U cache for BOTH nvfp4_ldlq & convrot_ldlq
    call_count = 0
    orig_fn = __import__("orbit_x2v.quantize.solvers_nvfp4", fromlist=["_original_basis_reverse_cholesky"])._original_basis_reverse_cholesky

    def _counting_chol(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_fn(*args, **kwargs)

    import orbit_x2v.quantize.solvers_nvfp4 as snv

    old_chol = snv._original_basis_reverse_cholesky
    snv._original_basis_reverse_cholesky = _counting_chol
    try:
        q = StreamingBlockQuantizer(
            get_solver("nvfp4_ldlq", scale_rule="four_over_six"),
            MemoryBudget(max_vram_gib=0.0, max_ram_gib=8.0),
            target_format="hybrid_nvfp4_w6",
            w6_layer_names=w6_override,
            scale_rule="four_over_six",
        )
        rep = q.quantize(
            src,
            out,
            stats_provider=lambda b_idx, _layers: hess_by_block[b_idx],
            calib_signature={"test": "hybrid"},
        )
    finally:
        snv._original_basis_reverse_cholesky = old_chol

    assert rep["n_quantized_layers"] == 6
    # Blocks 0 and 2 have 1 NVFP4 layer each; block 1 has 2 NVFP4 layers sharing 1 U => total 3 calls, not 4.
    assert call_count == 3, f"Expected shared-input U cache reuse (3 calls), got {call_count}"

    v = verify_quantized_checkpoint(out, sample_layers=2, check_dequant=True)
    assert v["ok"] is True
    assert v["format_counts"] == {"nvfp4": 4, "w6a8_int8": 2}
    # Verifier MUST decode at least one layer of each distinct format in a hybrid checkpoint.
    checked_fmts = {d["fmt"] for d in v["dequant_checked"]}
    assert checked_fmts == {"nvfp4", "w6a8_int8"}
    assert all(d["finite"] for d in v["dequant_checked"])

    # Sensitivity profiling + allocator roundtrip
    sens_items = []
    for b in range(2):
        ld = LayerDescriptor(f"blocks.{b}.self_attn.q", 128, 256, block_idx=b, modality="video")
        w_f = tensors[f"blocks.{b}.self_attn.q.weight"].float()
        rec = compute_layer_w4_w6_sensitivity(
            w_f,
            hess_by_block[b][ld.name].matrix,
            ld,
            budget=MemoryBudget(max_vram_gib=0.0, max_ram_gib=8.0),
        )
        assert rec["err_w6"] < rec["err_w4"]
        sens_items.append(
            LayerSensitivity(
                layer_name=rec["layer_name"],
                block_idx=rec["block_idx"],
                modality=rec["modality"],
                num_elements=rec["num_elements"],
                err_w4=rec["err_w4"],
                err_w6=rec["err_w6"],
                extra_bytes=rec["extra_bytes"],
            )
        )
    alloc = allocate_w6_budget(sens_items, max_w6_layers=1)
    assert len(alloc.promoted_layers) == 1
    assert alloc.total_error_recovered > 0.0

    # Zero-torch CLI plan check for hybrid_nvfp4_w6
    w6_json = tmp_path / "w6.json"
    w6_json.write_text(json.dumps({"promoted_layers": sorted(w6_override)}), encoding="utf-8")
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from orbit_x2v.cli import main; "
                f"sys.argv=['orbit-x2v','quantize','plan',{str(src)!r},"
                "'--format','hybrid_nvfp4_w6','--solver','nvfp4_ldlq','--scale-rule','standard',"
                f"'--w6-layers-json',{str(w6_json)!r},'--json']; main()"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    pj = json.loads(r.stdout)
    assert pj["format_counts"] == {"w6a8_int8": 2, "nvfp4": 4}
    assert pj["n_skipped_incompatible"] == 0

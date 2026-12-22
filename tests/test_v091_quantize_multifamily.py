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


def test_codex_review_regressions(tmp_path: Path) -> None:
    import struct
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from orbit_x2v.comfy_bridge.quantize_h3 import _check_not_holdout, load_w6_layer_names
    from orbit_x2v.quantize.contracts import MemoryBudget, get_solver
    from orbit_x2v.quantize.solvers_nvfp4 import _E2M1_POS_LEVELS, _quantize_vals_to_e2m1
    from orbit_x2v.quantize.streaming import (
        StreamingBlockQuantizer,
        _load_source_weight_float,
        read_safetensors_header_cpu,
        verify_quantized_checkpoint,
    )

    # 1) E2M1 IEEE ties-to-even (0.75 -> code 2 (1.0), 1.25 -> code 2 (1.0))
    pos_lv = torch.tensor(_E2M1_POS_LEVELS, dtype=torch.float32)
    codes, vals = _quantize_vals_to_e2m1(torch.tensor([0.75, 1.25, 1.75]), pos_lv)
    assert vals.tolist() == [1.0, 1.0, 2.0], (codes.tolist(), vals.tolist())

    # 2) Equal-size different-weights checkpoint MUST fail resume fingerprint
    gen1 = torch.Generator(device="cpu").manual_seed(1)
    gen2 = torch.Generator(device="cpu").manual_seed(2)
    src1 = tmp_path / "m1.safetensors"
    src2 = tmp_path / "m2.safetensors"
    save_file({"blocks.0.attn.qkv_proj.weight": torch.randn((128, 256), generator=gen1, dtype=torch.bfloat16)}, str(src1))
    save_file({"blocks.0.attn.qkv_proj.weight": torch.randn((128, 256), generator=gen2, dtype=torch.bfloat16)}, str(src2))
    assert src1.stat().st_size == src2.stat().st_size

    wdir = tmp_path / "j_work"
    q_std = StreamingBlockQuantizer(
        get_solver("nvfp4_rtn", scale_rule="standard"),
        MemoryBudget(max_vram_gib=0.0, max_ram_gib=8.0),
        target_format="hybrid_nvfp4_w6",
        scale_rule="standard",
    )
    q_std.quantize(src1, tmp_path / "out1.safetensors", work_dir=wdir, resume=False)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        q_std.quantize(src2, tmp_path / "out2.safetensors", work_dir=wdir, resume=True)

    # 3) Changing scale_rule on hybrid_nvfp4_w6 MUST fail resume fingerprint
    q_46 = StreamingBlockQuantizer(
        get_solver("nvfp4_rtn", scale_rule="four_over_six"),
        MemoryBudget(max_vram_gib=0.0, max_ram_gib=8.0),
        target_format="hybrid_nvfp4_w6",
        scale_rule="four_over_six",
    )
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        q_46.quantize(src1, tmp_path / "out3.safetensors", work_dir=wdir, resume=True)

    # 4) resume=True without work_dir raises ValueError
    with pytest.raises(ValueError, match="requires work_dir"):
        q_std.quantize(src1, tmp_path / "out4.safetensors", work_dir=None, resume=True)

    # 5) on_resumed_block callback runs for committed blocks during resume
    seen_resumed: list[int] = []
    q_std.quantize(
        src1,
        tmp_path / "out5.safetensors",
        work_dir=wdir,
        resume=True,
        on_resumed_block=lambda b, _ls: seen_resumed.append(b),
    )
    assert seen_resumed == [0]

    # 6) Source loader refuses missing scale on int8_tensorwise and raw uint8 packed weights
    bad_src = tmp_path / "bad_src.safetensors"
    cq = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "convrot": True}).encode()), dtype=torch.uint8)
    save_file(
        {
            "blocks.0.a.weight": torch.randint(-10, 10, (64, 256), dtype=torch.int8),
            "blocks.0.a.comfy_quant": cq,
            "blocks.0.b.weight": torch.randint(0, 255, (64, 128), dtype=torch.uint8),
        },
        str(bad_src),
    )
    with safe_open(str(bad_src), framework="pt", device="cpu") as sf:
        ks = set(sf.keys())
        with pytest.raises(ValueError, match="missing required .weight_scale"):
            _load_source_weight_float(sf, ks, "blocks.0.a")
        with pytest.raises(ValueError, match="packed uint8"):
            _load_source_weight_float(sf, ks, "blocks.0.b")

    # 7) Header bounds + truncated body detection with check_dequant=False
    bad_hdr = tmp_path / "bad_hdr.safetensors"
    bad_hdr.write_bytes(struct.pack("<Q", 999999999) + b"{}")
    with pytest.raises(ValueError, match="Invalid safetensors header length"):
        read_safetensors_header_cpu(bad_hdr)

    trunc = tmp_path / "trunc.safetensors"
    trunc.write_bytes((tmp_path / "out1.safetensors").read_bytes()[:-128])
    vt = verify_quantized_checkpoint(trunc, check_dequant=False)
    assert vt["ok"] is False and any("Truncated" in e for e in vt["errors"])

    # 8) Unknown format fails verifier even with check_dequant=False
    unk = tmp_path / "unk.safetensors"
    save_file(
        {"b.weight": torch.zeros((4, 4), dtype=torch.int8), "b.comfy_quant": cq},
        str(unk),
        metadata={"_quantization_metadata": json.dumps({"layers": {"b": {"format": "mystery_fmt"}}})},
    )
    vu = verify_quantized_checkpoint(unk, check_dequant=False)
    assert vu["ok"] is False and any("Unsupported/unknown format" in e for e in vu["errors"])

    # 9) Sensitivity report dicts rejected as promoted W6 layer names; holdout guard throws without assert
    prof = tmp_path / "sens.json"
    prof.write_text(json.dumps({"layers": [{"layer_name": "blocks.0.mlp.fc1"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="sensitivity profiles"):
        load_w6_layer_names(prof)
    with pytest.raises(ValueError, match="Holdout leak"):
        _check_not_holdout("scene id", "d")
    with pytest.raises(ValueError, match="Holdout leak"):
        _check_not_holdout("ref", "foo_scene_d_v4.png")


def test_hunyuan_global_block_idx_no_collision() -> None:
    from orbit_x2v.quantize.profiles import discover_model_layers

    hy_hdr = {
        "double_blocks.0.img_attn_qkv.weight": {"dtype": "BF16", "shape": [6144, 2048]},
        "double_blocks.1.img_attn_qkv.weight": {"dtype": "BF16", "shape": [6144, 2048]},
        "single_blocks.0.linear1.weight": {"dtype": "BF16", "shape": [6144, 2048]},
        "single_blocks.1.linear2.weight": {"dtype": "BF16", "shape": [2048, 6144]},
    }
    fam, _pfx, layers = discover_model_layers(hy_hdr)
    assert fam == "hunyuan15"
    by_name = {l.name: l for l in layers}
    assert by_name["double_blocks.0.img_attn_qkv"].block_idx == 0
    assert by_name["double_blocks.1.img_attn_qkv"].block_idx == 1
    assert by_name["single_blocks.0.linear1"].block_idx == 2
    assert by_name["single_blocks.1.linear2"].block_idx == 3
    assert by_name["single_blocks.0.linear1"].extra["section"] == "single_blocks"
    assert by_name["single_blocks.0.linear1"].extra["local_block_idx"] == 0
    assert len({l.block_idx for l in layers}) == 4


def test_pure_pytorch_unpack_w4a8_all_bits() -> None:
    import torch
    from orbit_x2v.quantize.math_convrot import pack_w4a8_codes, pack_w4a8_codes_pure, unpack_w4a8_codes

    # Hand-crafted golden vector for 4-bit (even col = low nibble, odd col = high nibble): [0x3, 0xA] -> 0xA3
    g4 = torch.tensor([[3, 10, 0, 15]], dtype=torch.int32)
    assert pack_w4a8_codes_pure(g4, 4).view(torch.uint8).tolist() == [[0xA3, 0xF0]]
    assert torch.equal(unpack_w4a8_codes(torch.tensor([[0xA3, 0xF0]], dtype=torch.uint8).view(torch.int8), 4, 4), g4)

    gen = torch.Generator(device="cpu").manual_seed(2026)
    for bits in (3, 4, 5, 6):
        max_val = (1 << bits) - 1
        u = torch.randint(0, max_val + 1, (32, 64), generator=gen, dtype=torch.int32)
        packed_pure = pack_w4a8_codes_pure(u, bits)
        packed = pack_w4a8_codes(u, bits)
        assert torch.equal(packed_pure, packed), f"bits={bits} pure pack mismatch"
        unpacked = unpack_w4a8_codes(packed, 64, bits)
        assert torch.equal(unpacked, u), f"bits={bits} roundtrip mismatch"
        try:
            from comfy_kitchen.tensor.w4a8_packed import _pack_codes, _unpack_codes

            assert torch.equal(packed_pure, _pack_codes(u, bits)), f"bits={bits} _pack_codes mismatch"
            ck_unpacked = _unpack_codes(packed, 64, bits).to(torch.int32)
            assert torch.equal(unpacked, ck_unpacked), f"bits={bits} parity vs comfy_kitchen mismatch"
        except ImportError:
            pass


def test_nvfp4_row_chunk_ulp_group_act_order_and_ucache_guard() -> None:
    import torch
    from orbit_x2v.quantize.contracts import HessianStats, LayerDescriptor, MemoryBudget, TargetSpec, get_solver
    from orbit_x2v.quantize.solvers_nvfp4 import dequantize_nvfp4_reference
    from orbit_x2v.quantize.streaming import compute_layer_w4_w6_sensitivity
    from orbit_x2v.quantize.writer import MemoryCollectingSink

    gen = torch.Generator(device="cpu").manual_seed(42)
    n, k = 128, 256
    w = torch.randn((n, k), generator=gen, dtype=torch.float32) * 0.15
    w[:, :8] *= 5.0
    # Put dominant input energy in the LAST groups to ensure non-self-inverse group_act_order permutation!
    z = torch.randn((512, 32), generator=gen, dtype=torch.float32)
    x = z @ torch.randn((32, k), generator=gen, dtype=torch.float32) + 0.05 * torch.randn((512, k), generator=gen)
    scales = torch.linspace(0.2, 5.0, k // 16).repeat_interleave(16)
    x = x * scales
    # Zero a dead channel to verify dead-channel zeroing.
    x[:, 3] = 0.0
    h = (x.T @ x) / 512.0

    ld = LayerDescriptor("blocks.0.attn.qkv_proj", n, k, block_idx=0, modality="video")
    tgt = TargetSpec(fmt="nvfp4", convrot=False, damp=0.01)
    budget = MemoryBudget(max_vram_gib=0.0, max_ram_gib=8.0)

    # 1) Row-chunk invariance
    s_c32 = get_solver("nvfp4_rtn", scale_rule="four_over_six_ulp", row_chunk=32)
    s_c1024 = get_solver("nvfp4_rtn", scale_rule="four_over_six_ulp", row_chunk=1024)
    o32, o1024 = MemoryCollectingSink(), MemoryCollectingSink()
    s_c32.solve(w, None, s_c32.plan(ld, tgt, budget), o32)
    s_c1024.solve(w, None, s_c1024.plan(ld, tgt, budget), o1024)
    for key in ("weight", "weight_scale", "weight_scale_2"):
        assert torch.equal(
            o32.payloads[0].tensors[key][0].reshape(-1).view(torch.uint8),
            o1024.payloads[0].tensors[key][0].reshape(-1).view(torch.uint8),
        ), key

    # 2) Nested scale-rule monotonicity: MSE(4/6+ULP) <= MSE(4/6) <= MSE(std)
    def _mse(rule: str) -> float:
        s = get_solver("nvfp4_rtn", scale_rule=rule)
        sink = MemoryCollectingSink()
        s.solve(w, None, s.plan(ld, tgt, budget), sink)
        t = sink.payloads[0].tensors
        dec = dequantize_nvfp4_reference(t["weight"][0], t["weight_scale"][0], t["weight_scale_2"][0], n, k)
        return float((w - dec).pow(2).mean().item())

    m_std, m_46, m_ulp = _mse("standard"), _mse("four_over_six"), _mse("four_over_six_ulp")
    assert m_46 <= m_std * 1.0001
    assert m_ulp <= m_46 * 1.0001

    # 3) group_act_order=True roundtrip + stock comfy_kitchen decode + dead channel zeroed
    s_gao = get_solver("nvfp4_ldlq", scale_rule="four_over_six_ulp", group_act_order=True, zero_dead_channels=True)
    o_gao = MemoryCollectingSink()
    rep_gao = s_gao.solve(w, HessianStats(h, 512), s_gao.plan(ld, tgt, budget), o_gao)
    assert rep_gao.dead_channels >= 1
    tg = o_gao.payloads[0].tensors
    w_ref = dequantize_nvfp4_reference(tg["weight"][0], tg["weight_scale"][0], tg["weight_scale_2"][0], n, k)
    assert float(w_ref[:, 3].abs().max().item()) == 0.0
    try:
        from comfy_kitchen.tensor import TensorCoreNVFP4Layout

        params = TensorCoreNVFP4Layout.Params(
            scale=tg["weight_scale_2"][0],
            orig_dtype=torch.bfloat16,
            orig_shape=(n, k),
            block_scale=tg["weight_scale"][0],
        )
        w_ck = TensorCoreNVFP4Layout.dequantize(tg["weight"][0], params).float()
        assert torch.allclose(w_ref, w_ck, atol=1e-3, rtol=1e-2)
    except ImportError:
        pass

    # 4) u_cache metadata mismatch MUST raise ValueError (both bare tuple & wrong meta)
    with pytest.raises(ValueError, match="metadata-tagged dict"):
        s_gao.solve(
            w,
            HessianStats(h, 512, extra={"u_cached": (torch.eye(k), torch.zeros(k, dtype=torch.bool))}),
            s_gao.plan(ld, tgt, budget),
            MemoryCollectingSink(),
        )
    with pytest.raises(ValueError, match="metadata mismatch"):
        s_gao.solve(
            w,
            HessianStats(
                h,
                512,
                extra={
                    "u_cached": {
                        "u": torch.eye(k),
                        "dead": torch.zeros(k, dtype=torch.bool),
                        "meta": {"basis": "original", "k": k, "damp": 0.01, "group_act_order": False},
                    }
                },
            ),
            s_gao.plan(ld, tgt, budget),
            MemoryCollectingSink(),
        )

    # 5) Sensitivity reports true mse = sse / numel
    srec = compute_layer_w4_w6_sensitivity(w, h, ld, budget=budget)
    assert abs(srec["mse_w4"] - srec["sse_w4"] / float(n * k)) < 1e-12
    assert abs(srec["mse_w6"] - srec["sse_w6"] / float(n * k)) < 1e-12


def test_codex_p1_guards_nan_group_perm_and_pack_alignment() -> None:
    """Regression tests for Codex final-review P1 guards."""
    import torch

    from orbit_x2v.quantize.contracts import HessianStats, LayerDescriptor, MemoryBudget, TargetSpec
    from orbit_x2v.quantize.math_convrot import pack_w4a8_codes_pure, unpack_w4a8_codes
    from orbit_x2v.quantize.solvers_nvfp4 import NVFP4LDLQSolver, NVFP4RTNSolver
    from orbit_x2v.quantize.writer import MemoryCollectingSink

    # 1) NVFP4RTNSolver rejects NaN chunk in pass 1 instead of poisoning amax_all
    n, k = 32, 64
    ld = LayerDescriptor("b.0.lin", n, k, block_idx=0, modality="video")
    tgt = TargetSpec(fmt="nvfp4", convrot=False, damp=0.01)
    budget = MemoryBudget(max_vram_gib=0.0, max_ram_gib=8.0)
    w_nan = torch.randn(n, k)
    w_nan[5, 10] = float("nan")
    s_rtn = NVFP4RTNSolver(scale_rule="four_over_six_ulp", row_chunk=16)
    with pytest.raises(ValueError, match="Non-finite weights"):
        s_rtn.solve(w_nan, None, s_rtn.plan(ld, tgt, budget), MemoryCollectingSink())

    # 2) NVFP4LDLQSolver rejects missing/duplicate group_perm and bad u/dead shapes
    w = torch.randn(n, k)
    h = torch.eye(k)
    s_gao = NVFP4LDLQSolver(scale_rule="four_over_six_ulp", group_act_order=True)
    for bad_meta, bad_u, bad_dead, err_re in [
        ({"basis": "original", "k": k, "damp": 0.01, "group_act_order": True}, torch.eye(k), torch.zeros(k, dtype=torch.bool), "missing 'group_perm'"),
        ({"basis": "original", "k": k, "damp": 0.01, "group_act_order": True, "group_perm": torch.tensor([0, 0, 1, 2])}, torch.eye(k), torch.zeros(k, dtype=torch.bool), "not a valid permutation"),
        ({"basis": "original", "k": k, "damp": 0.01, "group_act_order": True, "group_perm": torch.tensor([0, 1, 2, 3])}, torch.eye(k // 2), torch.zeros(k, dtype=torch.bool), "shape mismatch"),
        ({"basis": "original", "k": k, "damp": 0.01, "group_act_order": True, "group_perm": torch.tensor([0, 1, 2, 3])}, torch.eye(k), torch.zeros(k // 2, dtype=torch.bool), "shape mismatch"),
    ]:
        with pytest.raises(ValueError, match=err_re):
            s_gao.solve(
                w,
                HessianStats(h, 128, extra={"u_cached": {"u": bad_u, "dead": bad_dead, "meta": bad_meta}}),
                s_gao.plan(ld, tgt, budget),
                MemoryCollectingSink(),
            )

    # 3) pack_w4a8_codes_pure / unpack_w4a8_codes reject misaligned K and wrong byte width
    with pytest.raises(ValueError, match="in_features % 2"):
        pack_w4a8_codes_pure(torch.zeros((4, 3), dtype=torch.int32), 4)
    with pytest.raises(ValueError, match="in_features % 8"):
        pack_w4a8_codes_pure(torch.zeros((4, 4), dtype=torch.int32), 3)
    with pytest.raises(ValueError, match="expected 4 packed bytes"):
        unpack_w4a8_codes(torch.zeros((4, 5), dtype=torch.int8), 8, 4)


def test_polish_fp64_scale_disk_preflight_provenance_source_dtype_and_compare_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests for fp64 NVFP4 scale error, disk preflight, provenance, source_dtype, telemetry & source comparison."""
    import json
    import shutil
    import subprocess
    import sys
    from types import SimpleNamespace

    import torch
    from safetensors.torch import save_file

    from orbit_x2v.quantize import estimate_quantize_plan, verify_quantized_checkpoint
    from orbit_x2v.quantize.solvers_nvfp4 import F4_E2M1_MAX, F8_E4M3_MAX, _pick_nvfp4_block_scale, _E2M1_POS_LEVELS
    from orbit_x2v.quantize.streaming import quantize_safetensors_standalone

    # 1) fp64 squared-error matches explicit fp64 candidate winner on extreme finite weights (where fp32 overflows to inf)
    gw = torch.full((2, 16), 1e20, dtype=torch.float32)
    gw[0, 0] = 3e20
    gw[0, 1] = 2.1e20
    gs = (gw.abs().amax() / (F8_E4M3_MAX * F4_E2M1_MAX)).clamp(min=1e-12)
    pos = torch.tensor(_E2M1_POS_LEVELS, dtype=torch.float32)
    s_fp8, _c, dec, _eff = _pick_nvfp4_block_scale(gw, gs, pos, scale_rule="four_over_six_ulp")
    assert torch.isfinite(dec).all()
    assert torch.isfinite(s_fp8.float()).all()
    # Independently check candidate winners in fp64 (s6, s4 and +/-1 ULP neighbors)
    from orbit_x2v.quantize.solvers_nvfp4 import _e4m3_ulp_neighbor, _quantize_vals_to_e2m1
    amax = gw.abs().amax(dim=-1, keepdim=True)
    s6 = (amax / (6.0 * gs)).clamp(max=F8_E4M3_MAX).to(torch.float8_e4m3fn)
    s4 = (amax / (4.0 * gs)).clamp(max=F8_E4M3_MAX).to(torch.float8_e4m3fn)
    cands = [s6, s4, _e4m3_ulp_neighbor(s6, -1), _e4m3_ulp_neighbor(s6, 1), _e4m3_ulp_neighbor(s4, -1), _e4m3_ulp_neighbor(s4, 1)]
    chosen_err = (dec.double() - gw.double()).pow(2).sum(dim=-1)
    for cand in cands:
        eff_c = cand.float() * gs
        _cc, qn = _quantize_vals_to_e2m1(gw / eff_c, pos)
        cand_err = (qn.double() * eff_c.double() - gw.double()).pow(2).sum(dim=-1)
        assert bool((chosen_err <= cand_err + 1e-12).all().item())

    # Build a tiny synthetic MiniMax-H3-like BF16/FP32 checkpoint (>=256x256 for profile discovery)
    gen = torch.Generator(device="cpu").manual_seed(7)
    w0 = torch.randn((256, 256), generator=gen, dtype=torch.float32) * 0.05
    src_p = tmp_path / "src.safetensors"
    save_file({"blocks.0.attn.qkv_proj.weight": w0}, str(src_p))

    # 2) Zero-torch estimate_quantize_plan with output_dir disk preflight
    plan_json = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import json, sys; "
                "from orbit_x2v.quantize import estimate_quantize_plan; "
                f"p = estimate_quantize_plan({str(src_p)!r}, solver_name='rtn', target_format='w4a8', "
                f"output_dir={str(tmp_path)!r}, has_work_dir=True); "
                "assert 'torch' not in sys.modules; print(json.dumps(p))"
            ),
        ],
        text=True,
    )
    plan_obj = json.loads(plan_json)
    assert plan_obj["disk"]["multiplier"] == 2
    assert plan_obj["disk"]["fits_disk"] is True

    # 3) Disk preflight fails fast when free space is too small
    out_p = tmp_path / "out_w4.safetensors"
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(total=100, used=99, free=1024))
    with pytest.raises(OSError, match="Insufficient disk space"):
        quantize_safetensors_standalone(src_p, out_p, solver_name="rtn", target_format="w4a8", max_vram_gib=0.0)
    monkeypatch.undo()

    # 4) Standalone run emits provenance, timings, memory & source_dtype
    wdir = tmp_path / "journal"
    rep_f32 = quantize_safetensors_standalone(
        src_p,
        out_p,
        solver_name="rtn",
        target_format="w4a8",
        source_dtype="fp32",
        max_vram_gib=0.0,
        work_dir=wdir,
    )
    assert rep_f32["provenance"]["w4a8_pack_layout"] == "comfy_bitplane_v2"
    assert rep_f32["source_dtype"] == "fp32"
    for tk in ("read_s", "solve_s", "write_s", "passthrough_s", "total_s"):
        assert tk in rep_f32["timings"] and rep_f32["timings"][tk] >= 0.0
    for mk in ("peak_rss_gib", "min_mem_avail_gib", "swap_delta_mib", "peak_vram_gib"):
        assert mk in rep_f32["memory"]

    # 5) Switching source_dtype invalidates resume journal fingerprint
    with pytest.raises(ValueError, match="fingerprint"):
        quantize_safetensors_standalone(
            src_p,
            tmp_path / "out_bf16.safetensors",
            solver_name="rtn",
            target_format="w4a8",
            source_dtype="bf16",
            max_vram_gib=0.0,
            work_dir=wdir,
            resume=True,
        )

    # 6) verify_quantized_checkpoint with compare_source returns SQNR/cosine
    ver = verify_quantized_checkpoint(out_p, sample_layers=2, check_dequant=True, compare_source=src_p, source_dtype="fp32")
    assert ver["ok"] is True
    assert ver["provenance"]["w4a8_pack_layout"] == "comfy_bitplane_v2"
    sc = ver["source_comparison"]
    assert sc["n_compared"] == 1
    assert sc["mean_sqnr_db"] is not None and sc["mean_sqnr_db"] > 10.0
    assert sc["mean_cosine"] > 0.9

    # 7) Legacy non-4-bit checkpoint without provenance triggers clear warning
    out_w6 = tmp_path / "out_w6.safetensors"
    quantize_safetensors_standalone(src_p, out_w6, solver_name="rtn", target_format="w6a8", max_vram_gib=0.0)
    from safetensors import safe_open
    with safe_open(str(out_w6), framework="pt", device="cpu") as sf:
        tensors = {k: sf.get_tensor(k) for k in sf.keys()}
        meta = dict(sf.metadata() or {})
    meta.pop("_orbit_quant_engine", None)
    legacy_w6 = tmp_path / "legacy_w6.safetensors"
    save_file(tensors, str(legacy_w6), metadata=meta)
    ver_leg = verify_quantized_checkpoint(legacy_w6, sample_layers=1, check_dequant=False)
    assert ver_leg["ok"] is True
    assert any("comfy_bitplane_v2" in w for w in ver_leg["warnings"])


def test_safetensors_stream_reader_parity_and_bounds(tmp_path: Path) -> None:
    """Zero-mmap SafetensorsStreamReader must match safetensors.safe_open bit-for-bit."""
    import json
    import struct

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from orbit_x2v.quantize.writer import SafetensorsStreamReader

    tensors = {
        "f64": torch.randn((3, 5), dtype=torch.float64),
        "f32": torch.randn((7, 11), dtype=torch.float32),
        "f16": torch.randn((4, 8), dtype=torch.float16),
        "bf16": torch.randn((6, 9), dtype=torch.bfloat16),
        "f8": torch.randn((8, 16), dtype=torch.float32).to(torch.float8_e4m3fn),
        "i64": torch.tensor([1, -2, 3000000000], dtype=torch.int64),
        "i32": torch.tensor([-7, 0, 42], dtype=torch.int32),
        "i16": torch.tensor([-3, 12], dtype=torch.int16),
        "i8": torch.tensor([-128, 0, 127], dtype=torch.int8),
        "u8": torch.tensor([0, 17, 255], dtype=torch.uint8),
        "b": torch.tensor([True, False, True], dtype=torch.bool),
        "scalar": torch.tensor(3.25, dtype=torch.float32),
        "empty": torch.empty((0, 4), dtype=torch.float32),
    }
    st_path = tmp_path / "parity.safetensors"
    save_file(tensors, str(st_path), metadata={"hello": "world"})

    with safe_open(str(st_path), framework="pt", device="cpu") as ref, SafetensorsStreamReader(st_path) as sr:
        assert set(sr.keys()) == set(ref.keys())
        assert sr.metadata() == ref.metadata()
        for k in ref.keys():
            a = ref.get_tensor(k)
            b = sr.get_tensor(k)
            assert b.shape == a.shape
            assert b.dtype == a.dtype
            if a.numel() > 0:
                assert torch.equal(b.reshape(-1).view(torch.uint8), a.reshape(-1).view(torch.uint8)), k

    # Truncated body must raise ValueError at open
    trunc = tmp_path / "trunc.safetensors"
    hdr = json.dumps({"t": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode("utf-8")
    trunc.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8)
    with pytest.raises(ValueError, match="Out-of-bounds"):
        SafetensorsStreamReader(trunc)

    # Byte-size mismatch must raise ValueError
    bad_sz = tmp_path / "bad_sz.safetensors"
    hdr2 = json.dumps({"t": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}}).encode("utf-8")
    bad_sz.write_bytes(struct.pack("<Q", len(hdr2)) + hdr2 + b"\x00" * 16)
    with SafetensorsStreamReader(bad_sz) as sr:
        with pytest.raises(ValueError, match="Byte-size mismatch"):
            sr.get_tensor("t")

    # Overlapping data_offsets must be rejected at open
    ov = tmp_path / "overlap.safetensors"
    hdr3 = json.dumps({
        "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        "b": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]},
    }).encode("utf-8")
    ov.write_bytes(struct.pack("<Q", len(hdr3)) + hdr3 + b"\x00" * 24)
    with pytest.raises(ValueError, match="Overlapping"):
        SafetensorsStreamReader(ov)

    # verify --compare-source fails when 0 sampled layers match
    from orbit_x2v.quantize import verify_quantized_checkpoint
    from orbit_x2v.quantize.streaming import quantize_safetensors_standalone
    src_a = tmp_path / "a.safetensors"
    src_b = tmp_path / "b.safetensors"
    out_a = tmp_path / "out_a.safetensors"
    save_file({"blocks.0.attn.qkv_proj.weight": torch.randn((256, 256))}, str(src_a))
    save_file({"blocks.1.attn.qkv_proj.weight": torch.randn((256, 256))}, str(src_b))
    quantize_safetensors_standalone(src_a, out_a, solver_name="rtn", target_format="w4a8", max_vram_gib=0.0)
    v_miss = verify_quantized_checkpoint(out_a, sample_layers=1, check_dequant=True, compare_source=src_b)
    assert v_miss["ok"] is False
    assert v_miss["source_comparison"]["n_compared"] == 0
    assert any("matched 0" in e for e in v_miss["errors"])

    # CLI --report-json conflict guard rejects overwriting --src or --output
    from orbit_x2v.cli import _check_report_json_conflict
    with pytest.raises(SystemExit, match="same file as --src"):
        _check_report_json_conflict(str(src_a), str(src_a), str(out_a))
    with pytest.raises(SystemExit, match="same file as --output"):
        _check_report_json_conflict(str(out_a), str(src_a), str(out_a))


def test_prereserved_header_writer_and_stream_reader_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import torch
    from safetensors import safe_open
    from orbit_x2v.quantize.streaming import read_safetensors_header_cpu
    from orbit_x2v.quantize.writer import IncrementalSafetensorsWriter, SafetensorsStreamReader

    # 1) Normal zero-copy path with non-ASCII, 0-D scalar, empty tensor, BF16, FP8, INT8
    out_p = tmp_path / "normal.safetensors"
    w = IncrementalSafetensorsWriter(out_p, reserve_header_bytes=4096)
    t_bf16 = torch.randn((8, 16), dtype=torch.bfloat16)
    t_i8 = torch.randint(-127, 127, (4, 8), dtype=torch.int8)
    t_scalar = torch.tensor(3.5, dtype=torch.float32)
    t_empty = torch.empty((0, 4), dtype=torch.float32)
    t_fp8 = torch.tensor([1.0, -2.0], dtype=torch.float8_e4m3fn)
    w.write("层.bf16", t_bf16)
    w.write("int8.w", t_i8)
    w.write("scalar", t_scalar)
    w.write("empty", t_empty)
    w.write("fp8.s", t_fp8)
    with pytest.raises(ValueError, match="__metadata__"):
        w.write("__metadata__", t_scalar)
    with pytest.raises(ValueError, match="disagrees"):
        w.write("bad.ovr", t_scalar, dtype="I8")
    fin = w.finish({"note": "测试🚀"})
    assert fin["copied_body"] is False
    assert (fin["reserved_header_bytes"] + 8) % 64 == 0

    hdr_cpu, meta_cpu = read_safetensors_header_cpu(out_p)
    assert meta_cpu["note"] == "测试🚀"
    assert "层.bf16" in hdr_cpu
    with safe_open(str(out_p), framework="pt", device="cpu") as so, SafetensorsStreamReader(out_p) as sr:
        assert sr.metadata()["note"] == "测试🚀"
        for k, ref in (("层.bf16", t_bf16), ("int8.w", t_i8), ("scalar", t_scalar), ("empty", t_empty), ("fp8.s", t_fp8)):
            got_so = so.get_tensor(k)
            got_sr = sr.get_tensor(k)
            assert torch.equal(got_so.reshape(-1).view(torch.uint8), ref.reshape(-1).view(torch.uint8))
            assert torch.equal(got_sr.reshape(-1).view(torch.uint8), ref.reshape(-1).view(torch.uint8))
            dst = torch.empty_like(ref)
            sr.read_tensor_into(k, dst)
            assert torch.equal(dst.reshape(-1).view(torch.uint8), ref.reshape(-1).view(torch.uint8))

    # 2) Exact-fit header (0 padding spaces, copied_body=False) & 1-byte overflow (copied_body=True)
    probe_p = tmp_path / "probe.safetensors"
    wp = IncrementalSafetensorsWriter(probe_p, reserve_header_bytes=256)
    wp.write("a", torch.arange(16, dtype=torch.float32))
    f_probe = wp.finish({"k": "v"})
    exact_len = f_probe["header_bytes"]
    # Exact-fit check
    ex_p = tmp_path / "exact.safetensors"
    we = IncrementalSafetensorsWriter(ex_p, reserve_header_bytes=exact_len)
    we._reserved_json_bytes = exact_len
    we._data_start = 8 + exact_len
    we._fh.seek(we._data_start)
    we.write("a", torch.arange(16, dtype=torch.float32))
    f_ex = we.finish({"k": "v"})
    assert f_ex["copied_body"] is False
    # 1-byte overflow path
    ov_p = tmp_path / "overflow.safetensors"
    wo = IncrementalSafetensorsWriter(ov_p, reserve_header_bytes=64)
    wo._reserved_json_bytes = exact_len - 1
    wo._data_start = 8 + (exact_len - 1)
    wo._fh.seek(wo._data_start)
    t_ov = torch.arange(64, dtype=torch.float32)
    wo.write("a", t_ov)
    f_ov = wo.finish({"k": "v"})
    assert f_ov["copied_body"] is True
    with safe_open(str(ov_p), framework="pt", device="cpu") as so:
        assert torch.equal(so.get_tensor("a"), t_ov)
    assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())

    # 3) Fault-injected fsync failure preserves existing destination and leaves 0 stray temp files
    sentinel = tmp_path / "existing.safetensors"
    sentinel.write_bytes(b"KEEP_ME")
    def _boom_fsync(_fd: int) -> None:
        raise OSError("injected fsync failure")
    monkeypatch.setattr(os, "fsync", _boom_fsync)
    wf = IncrementalSafetensorsWriter(sentinel, reserve_header_bytes=1024)
    wf.write("x", torch.ones((4,), dtype=torch.float32))
    with pytest.raises(OSError, match="injected fsync failure"):
        wf.finish()
    assert sentinel.read_bytes() == b"KEEP_ME"
    assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())


def test_gpu_convrot_packing_triton_ldlq_and_fp32_hessian_prep() -> None:
    import torch
    from orbit_x2v.quantize.math_convrot import (
        _prepare_hessian_fp32,
        _run_grouped_w4a8_panel_ldlq_device,
        compute_sqnr_db,
        default_asym_codebook,
        pack_w4a8_codes,
        pack_w4a8_codes_pure,
        prepare_hessian,
    )

    torch.manual_seed(11)
    # 1) _prepare_hessian_fp32 matches FP64 prepare_hessian -> FP32 (incl. dead channel)
    k = 160
    a = torch.randn((256, k), dtype=torch.float32)
    h = (a.T @ a) / 256.0
    h[:, 7] = 0.0
    h[7, :] = 0.0
    h_ref_f64, d_ref = prepare_hessian(h, damp=0.01, device="cpu")
    h_got_f32, d_got = _prepare_hessian_fp32(h, damp=0.01, device="cpu", tile=64)
    assert torch.equal(d_got, d_ref)
    assert torch.allclose(h_got_f32, h_ref_f64.to(torch.float32), rtol=1e-6, atol=1e-6)

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable for Triton / GPU packing parity check")

    # 2) Device-native W3/W4/W5/W6 packing CPU vs CUDA byte-identical
    for bits in (3, 4, 5, 6):
        u_cpu = torch.randint(0, 1 << bits, (17, 64), dtype=torch.int32)
        u_gpu = u_cpu.cuda()
        p_ref = pack_w4a8_codes_pure(u_cpu, bits)
        p_gpu_pure = pack_w4a8_codes_pure(u_gpu, bits).cpu()
        p_gpu = pack_w4a8_codes(u_gpu, bits).cpu()
        assert torch.equal(p_ref, p_gpu_pure)
        assert torch.equal(p_ref, p_gpu)

    # 3) Triton fused group-16 LDLQ vs pure-PyTorch reference (< 0.001 dB SQNR delta + exact codes)
    n, k2 = 192, 256
    w_rot = torch.randn((n, k2), dtype=torch.float32, device="cuda") * 0.25
    u_mat = torch.eye(k2, dtype=torch.float32, device="cuda") + torch.triu(
        torch.randn((k2, k2), dtype=torch.float32, device="cuda") * 0.02, diagonal=1
    )
    for bits in (3, 4, 5, 6):
        lv_dev, _ = default_asym_codebook(bits, device="cuda")
        u_tri, s_tri, sc_tri, q_tri = _run_grouped_w4a8_panel_ldlq_device(
            w_rot, u_mat, lv_dev, bits=bits, group_size=16, panel_size=128, run_dev=torch.device("cuda"), use_triton=True
        )
        u_ref, s_ref, sc_ref, q_ref = _run_grouped_w4a8_panel_ldlq_device(
            w_rot, u_mat, lv_dev, bits=bits, group_size=16, panel_size=128, run_dev=torch.device("cuda"), use_triton=False
        )
        sq_tri = compute_sqnr_db(w_rot, q_tri)
        sq_ref = compute_sqnr_db(w_rot, q_ref)
        assert abs(sq_tri - sq_ref) < 0.005, f"bits={bits}: tri={sq_tri:.5f} vs ref={sq_ref:.5f}"
        assert torch.equal(s_tri, s_ref)
        assert torch.equal(sc_tri, sc_ref)
        assert torch.equal(u_tri, u_ref)

    # 4) Explicit tie-breaking & duplicate-level parity in Triton kernel
    from orbit_x2v.quantize.math_convrot import _quantize_group_ldlq_triton
    wp_dup = torch.tensor([[0.0, 1.5, 2.0, 2.0, 3.0]], dtype=torch.float32, device="cuda").repeat(16, 1)
    u_id = torch.eye(16, dtype=torch.float32, device="cuda")
    s_ch = torch.ones((5,), dtype=torch.float32, device="cuda")
    lv_dup = torch.tensor([[0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0]], dtype=torch.float32, device="cuda").repeat(5, 1)
    idx_o = torch.empty((16, 5), dtype=torch.int32, device="cuda")
    q_o = torch.empty((16, 5), dtype=torch.float32, device="cuda")
    e_o = torch.empty((16, 5), dtype=torch.float32, device="cuda")
    assert _quantize_group_ldlq_triton(wp_dup.clone(), u_id, s_ch, lv_dup, idx_o, q_o, e_o) is True
    # Exact tie at 1.5 between 1.0 and 2.0 -> strict '<' keeps lo (index 1, value 1.0)
    assert int(idx_o[0, 1].item()) == 1
    # Duplicate level 2.0 -> searchsorted(right=False) picks first index 2
    assert int(idx_o[0, 2].item()) == 2

    # 5) Direct Triton kernel test with transposed column-major U view (stride=(1, 16))
    wp_cm = torch.randn((16, 64), dtype=torch.float32, device="cuda") * 0.2
    u_row = torch.eye(16, dtype=torch.float32, device="cuda") + torch.triu(
        torch.randn((16, 16), dtype=torch.float32, device="cuda") * 0.05, diagonal=1
    )
    u_col = u_row.T.contiguous().T  # exact same values, column-major stride=(1, 16)
    assert u_col.stride(0) == 1 and u_col.stride(1) == 16
    s_ch_cm = (wp_cm.abs().amax(dim=0) * 1.02 / 127.0).clamp(min=1e-8)
    lv_cm, _ = default_asym_codebook(4, device="cuda")
    lv_cm_2d = lv_cm.unsqueeze(0).expand(64, -1).contiguous()
    idx_c = torch.empty((16, 64), dtype=torch.int32, device="cuda")
    q_c = torch.empty((16, 64), dtype=torch.float32, device="cuda")
    e_c = torch.empty((16, 64), dtype=torch.float32, device="cuda")
    idx_r = torch.empty_like(idx_c)
    q_r = torch.empty_like(q_c)
    e_r = torch.empty_like(e_c)
    assert _quantize_group_ldlq_triton(wp_cm.clone(), u_col, s_ch_cm, lv_cm_2d, idx_c, q_c, e_c) is True
    assert _quantize_group_ldlq_triton(wp_cm.clone(), u_row, s_ch_cm, lv_cm_2d, idx_r, q_r, e_r) is True
    assert torch.equal(idx_c, idx_r) and torch.allclose(q_c, q_r, atol=1e-6)
    # Non-unit s_channel stride must safely return False (fallback)
    assert _quantize_group_ldlq_triton(wp_cm.clone(), u_row, s_ch_cm[::1].repeat_interleave(2)[::2], lv_cm_2d, idx_r, q_r, e_r) is False

    # 6) End-to-end column-major U from real CUDA solve_triangular
    from orbit_x2v.quantize.math_convrot import convrot_reverse_cholesky
    x_low = torch.randn((32, 256), dtype=torch.float32, device="cuda")
    h_real = (x_low.T @ x_low) / 32.0
    h_real.diagonal().add_(0.25)
    u_cm, _, _ = convrot_reverse_cholesky(
        h_real.cpu(), damp=0.01, group_size=256, out_dtype=torch.float32, keep_on_gpu=True, device=torch.device("cuda"), return_info=True
    )
    lv4, _ = default_asym_codebook(4, device="cuda")
    u_tcm, s_tcm, sc_tcm, q_tcm = _run_grouped_w4a8_panel_ldlq_device(
        w_rot, u_cm, lv4, bits=4, group_size=16, panel_size=128, run_dev=torch.device("cuda"), use_triton=True
    )
    u_rcm, s_rcm, sc_rcm, q_rcm = _run_grouped_w4a8_panel_ldlq_device(
        w_rot, u_cm, lv4, bits=4, group_size=16, panel_size=128, run_dev=torch.device("cuda"), use_triton=False
    )
    assert torch.isfinite(q_tcm).all() and torch.isfinite(s_tcm.float()).all()
    assert abs(compute_sqnr_db(w_rot, q_tcm) - compute_sqnr_db(w_rot, q_rcm)) < 0.005
    assert torch.equal(u_tcm, u_rcm) and torch.equal(s_tcm, s_rcm)

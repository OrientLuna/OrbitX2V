#!/usr/bin/env python3
"""Standalone GPU unit tests for OrbitX2V (tiered Triton dequant + ring DMA equivalence)."""

from __future__ import annotations

import os
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _get_model_root() -> Path:
    raw = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ORBIT_X2V_MODEL_ROOT", "")
    if not raw:
        raise RuntimeError(
            "Set ORBIT_X2V_MODEL_ROOT or pass path to LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static as argv[1]."
        )
    p = Path(raw).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Model root not found: {p}")
    return p


if __name__ != "__main__":
    import pytest

    @pytest.fixture
    def model_root(monkeypatch):
        raw = os.environ.get("ORBIT_X2V_MODEL_ROOT")
        if not raw or not torch.cuda.is_available():
            pytest.skip("Requires CUDA and ORBIT_X2V_MODEL_ROOT pointing to the LingBot checkpoint")
        root = Path(raw).resolve(strict=True)
        monkeypatch.syspath_prepend(str(root))
        return root


def test_tiered_dequant_exact(model_root: Path) -> None:
    import lingbot_sdnq_runtime
    from orbit_x2v.kernels import triton_dequantize_uint4, triton_dequantize_uint4_tiered
    from orbit_x2v.tiers import slice_expert_tensors

    expert_manifest = lingbot_sdnq_runtime.load_expert_manifest(model_root / "transformer")
    entry0 = expert_manifest["entries"][0]
    shard1 = model_root / "transformer/diffusion_pytorch_model-00001-of-00005.safetensors"
    with safe_open(str(shard1), framework="pt", device="cpu") as f:
        for name in ("w1", "w2", "w3"):
            meta = entry0["weights"][name]
            prefix = f"blocks.0.ffn.experts.{name}_sdnq"
            w = f.get_tensor(f"{prefix}.weight").cuda()
            s = f.get_tensor(f"{prefix}.scale").cuda()
            zp = f.get_tensor(f"{prefix}.zero_point").cuda()
            sdnq_mod = lingbot_sdnq_runtime.SDNQExpertWeight(meta, weight=w, scale=s, zero_point=zp)
            ref_bf16 = sdnq_mod.forward(torch.bfloat16)

            E, out_dim, in_dim = meta["original_shape"]
            gs_val = int(meta["group_size"])
            w_v, s_v, zp_v = slice_expert_tensors(w, s, zp, E)

            subset = torch.tensor([0, 7, 31, 64, 127], device="cuda", dtype=torch.int64)
            tri_bf16 = triton_dequantize_uint4(
                w_v[subset], s_v[subset], zp_v[subset], out_dim=out_dim, in_dim=in_dim, group_size=gs_val
            )
            assert (tri_bf16 - ref_bf16[subset]).abs().max().item() == 0.0

            gpu_idx = torch.tensor([0, 31, 64], device="cuda", dtype=torch.int64)
            cold_idx = torch.tensor([7, 99, 127], device="cuda", dtype=torch.int64)
            gw, gs_t, gzp = w_v[gpu_idx].contiguous(), s_v[gpu_idx].contiguous(), zp_v[gpu_idx].contiguous()
            cw, cs_t, czp = w_v[cold_idx].contiguous(), s_v[cold_idx].contiguous(), zp_v[cold_idx].contiguous()
            is_cold_t = torch.tensor([0, 1, 0, 1, 1, 0], device="cuda", dtype=torch.int32)
            src_row_t = torch.tensor([0, 0, 2, 2, 1, 1], device="cuda", dtype=torch.int32)
            expected_eids = torch.tensor([0, 7, 64, 127, 99, 31], device="cuda", dtype=torch.int64)
            tiered_out = triton_dequantize_uint4_tiered(
                gw, gs_t, gzp, cw, cs_t, czp, is_cold_t, src_row_t,
                out_dim=out_dim, in_dim=in_dim, group_size=gs_val,
            )
            diff = (tiered_out - ref_bf16[expected_eids]).abs().max().item()
            print(f"[test_tiered_dequant] blocks.0.{name}: max_abs_diff={diff}")
            assert diff == 0.0


def test_streaming_block_equivalence(model_root: Path) -> None:
    import lingbot_sdnq_runtime
    from lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock
    from orbit_x2v.streamer import LayerStreamingEngine
    from orbit_x2v.tiers import TieredExpertStore

    lingbot_sdnq_runtime.install_runtime_patch()
    if torch.cuda.get_device_capability()[0] < 9:
        LingBotVideoSparseMoeBlock._run_grouped_experts = LingBotVideoSparseMoeBlock._run_experts_for_loop

    expert_manifest = lingbot_sdnq_runtime.load_expert_manifest(model_root / "transformer")
    shard1 = model_root / "transformer/diffusion_pytorch_model-00001-of-00005.safetensors"

    def load_blk(li: int):
        moe = LingBotVideoSparseMoeBlock(2048, 6144, 128, 8, 768, "sigmoid", True, 4, 2, 2.5, 1)
        entry = expert_manifest["entries"][li]
        with safe_open(str(shard1), framework="pt", device="cpu") as f:
            moe.router.weight.data.copy_(f.get_tensor(f"blocks.{li}.ffn.router.weight").float())
            moe.router.e_score_correction_bias.data.copy_(
                f.get_tensor(f"blocks.{li}.ffn.router.e_score_correction_bias").float()
            )
            for name in ("w1", "w2", "w3"):
                prefix = f"blocks.{li}.ffn.experts.{name}_sdnq"
                mod = lingbot_sdnq_runtime.SDNQExpertWeight(
                    entry["weights"][name],
                    weight=f.get_tensor(f"{prefix}.weight"),
                    scale=f.get_tensor(f"{prefix}.scale"),
                    zero_point=f.get_tensor(f"{prefix}.zero_point"),
                )
                delattr(moe.experts, name)
                moe.experts.add_module(f"{name}_sdnq", mod)
        return moe.eval().bfloat16()

    moe0, moe1 = load_blk(0).cuda(), load_blk(1).cuda()
    moe0.router.float()
    moe1.router.float()
    torch.manual_seed(1234)
    x0 = torch.randn((1, 384, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
    x1 = torch.randn((1, 384, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
    with torch.no_grad():
        ref0, ref1 = moe0(x0), moe1(x1)

    moe0.cpu()
    moe1.cpu()
    torch.cuda.empty_cache()

    store = TieredExpertStore.from_moe_blocks([(0, moe0), (1, moe1)], device="cuda", pin_all=False, pin_cold_memory=True)
    for m in (moe0, moe1):
        for p in ("w1_sdnq", "w2_sdnq", "w3_sdnq"):
            delattr(m.experts, p)
    store.place_experts(192, pin_layer0_full=True)
    assert store.layers[1].cold_flat_host.is_pinned(), "cold_flat_host must be page-locked!"
    store.release_full_host_copies()
    engine = LayerStreamingEngine(store, ring_layers=2, dequant_chunk_experts=32, kernel_mode="cublas_exact")

    moe0.cuda().router.float()
    moe1.cuda().router.float()
    for li, m in enumerate((moe0, moe1)):
        def make_rs(idx: int):
            def rs(self_m, tokens, top_scores, top_indices):
                pt, cnt, sp, ss, nt, tk = self_m._reorder_tokens(
                    tokens, top_scores, top_indices, self_m.router.num_experts
                )
                return self_m._restore_tokens(engine.run_moe_experts(idx, pt, cnt), sp, ss, nt, tk)

            return rs

        m._run_selected_experts = types.MethodType(make_rs(li), m)

    with torch.no_grad():
        engine.begin_forward()
        engine.on_block_start(0)
        got0 = moe0(x0)
        engine.on_block_end(0)
        engine.on_block_start(1)
        got1 = moe1(x1)
        engine.on_block_end(1)

    for li, (ref, got) in enumerate([(ref0, got0), (ref1, got1)]):
        diff = (ref - got).abs().max().item()
        cos = F.cosine_similarity(ref.float().reshape(1, -1), got.float().reshape(1, -1)).item()
        print(f"[test_moe_equiv_cublas_exact] layer {li}: max_abs_diff={diff:.6f}, cosine_sim={cos:.6f}")
        assert diff == 0.0 and cos >= 0.999999

    # Verify Fused Tiered W4A16 Triton Grouped GEMM mode (zero bf16_scratch + speedup vs cublas_exact)
    engine_fused = LayerStreamingEngine(store, ring_layers=2, dequant_chunk_experts=64, kernel_mode="fused_w4a16")
    assert engine_fused.bf16_scratch.numel() == 0

    for li, m in enumerate((moe0, moe1)):
        def make_rs_f(idx: int):
            def rs(self_m, tokens, top_scores, top_indices):
                pt, cnt, sp, ss, nt, tk = self_m._reorder_tokens(
                    tokens, top_scores, top_indices, self_m.router.num_experts
                )
                return self_m._restore_tokens(engine_fused.run_moe_experts(idx, pt, cnt), sp, ss, nt, tk)

            return rs

        m._run_selected_experts = types.MethodType(make_rs_f(li), m)

    with torch.no_grad():
        engine_fused.begin_forward()
        engine_fused.on_block_start(0)
        got0_f = moe0(x0)
        engine_fused.on_block_end(0)
        engine_fused.on_block_start(1)
        got1_f = moe1(x1)
        engine_fused.on_block_end(1)

    for li, (ref, got) in enumerate([(ref0, got0_f), (ref1, got1_f)]):
        assert torch.isfinite(got).all()
        cos = F.cosine_similarity(ref.float().reshape(1, -1), got.float().reshape(1, -1)).item()
        diff = (ref - got).abs().max().item()
        print(f"[test_moe_fused_w4a16] layer {li}: max_abs_diff={diff:.6f}, cosine_sim={cos:.6f}")
        assert cos >= 0.9995

    # Speed comparison on realistic 11,264-token 25f layer call
    x_big = torch.randn((1, 11264, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
    pt_b, cnt_b, _, _, _, _ = moe1._reorder_tokens(
        x_big.view(-1, 2048),
        torch.ones((11264, 8), dtype=torch.bfloat16, device="cuda") / 8.0,
        moe1.router(x_big.view(-1, 2048))[0],
        128,
    )

    def _bench(eng):
        for _ in range(2):
            eng.begin_forward()
            eng.on_block_start(1)
            out = eng.run_moe_experts(1, pt_b, cnt_b)
            eng.on_block_end(1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(6):
            eng.begin_forward()
            eng.on_block_start(1)
            out = eng.run_moe_experts(1, pt_b, cnt_b)
            eng.on_block_end(1)
        torch.cuda.synchronize()
        return ((time.perf_counter() - t0) / 6.0) * 1000.0, out

    with torch.no_grad():
        ms_exact, out_e = _bench(engine)
        ms_fused, out_f = _bench(engine_fused)
    cos_b = F.cosine_similarity(out_e.float().reshape(1, -1), out_f.float().reshape(1, -1)).item()
    print(f"[test_speed_11264tok] cublas_exact={ms_exact:.3f}ms, fused_w4a16={ms_fused:.3f}ms ({ms_exact/ms_fused:.2f}x), cos={cos_b:.6f}")
    assert cos_b >= 0.9995

    print("ORBIT_X2V_UNIT_TESTS_PASSED")


if __name__ == "__main__":
    mr = _get_model_root()
    sys.path.insert(0, str(mr))
    test_tiered_dequant_exact(mr)
    test_streaming_block_equivalence(mr)

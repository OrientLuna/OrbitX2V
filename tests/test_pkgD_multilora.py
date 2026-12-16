"""CPU unit tests for Package D Multi-LoRA exact concat, token chunking, QR-SVD error guard, and accounting."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v.dense.loader import (  # noqa: E402
    SVDQuantBypassLinear,
    compile_model_multilora,
    compress_lowrank_pair_qr_svd,
)
from orbit_x2v.dense.streaming import (  # noqa: E402
    FixedSlotBlockStreamer,
    measure_model_block_bytes,
    measure_multilora_overhead_bytes,
)


class _TinyQBase(nn.Module):
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.in_features = in_f
        self.out_features = out_f
        self.linear = nn.Linear(in_f, out_f, bias=True, dtype=torch.float32)
        self.weight = self.linear.weight
        self.bias = self.linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _TinyModel(nn.Module):
    def __init__(self, n_blocks: int = 3, dim: int = 32) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(SVDQuantBypassLinear(_TinyQBase(dim, dim)))
                for _ in range(n_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return h


def _attach_k_loras(
    mod: SVDQuantBypassLinear,
    *,
    k: int,
    rank: int,
    in_f: int,
    out_f: int,
    seed: int = 0,
    correlated: bool = False,
    out_slice: tuple[int, int] | None = None,
) -> None:
    g = torch.Generator().manual_seed(seed)
    base_d = torch.randn((rank, in_f), generator=g, dtype=torch.float32) * 0.05
    base_u = torch.randn((out_slice[1] if out_slice else out_f, rank), generator=g, dtype=torch.float32) * 0.05
    for idx in range(k):
        if correlated:
            s = (0.3 + 0.1 * (idx + 1)) * (-1.0 if idx % 3 == 2 else 1.0)
            d = (base_d * (1.0 + 0.05 * idx)).contiguous()
            u = (base_u * s).contiguous()
            mod.add_lora_adapter(d, u, alpha=float(rank), strength=1.0, out_slice=out_slice, source=f"lora_{idx}")
        else:
            d = torch.randn((rank, in_f), generator=g, dtype=torch.float32) * 0.05
            u = torch.randn((out_slice[1] if out_slice else out_f, rank), generator=g, dtype=torch.float32) * 0.05
            strength = 0.0 if idx == k - 1 and k >= 6 else (0.75 * (-1.0 if idx % 2 == 1 else 1.0))
            mod.add_lora_adapter(d, u, alpha=float(rank * 2), strength=strength, out_slice=out_slice, source=f"lora_{idx}")


def test_pkgD_exact_concat_matches_uncompiled_and_token_chunked() -> None:
    torch.manual_seed(11)
    dim = 32
    ref_mod = SVDQuantBypassLinear(_TinyQBase(dim, dim))
    cand_mod = SVDQuantBypassLinear(_TinyQBase(dim, dim))
    cand_mod.load_state_dict(ref_mod.state_dict())

    for m in (ref_mod, cand_mod):
        _attach_k_loras(m, k=5, rank=4, in_f=dim, out_f=dim, seed=101, out_slice=None)
        _attach_k_loras(m, k=3, rank=4, in_f=dim, out_f=dim, seed=202, out_slice=(0, 16))
        _attach_k_loras(m, k=2, rank=4, in_f=dim, out_f=dim, seed=303, out_slice=(16, 16))

    x = torch.randn((16, dim), dtype=torch.float32)
    with torch.inference_mode():
        # Reference: manual per-branch accumulation
        y_manual = ref_mod.base(x).clone()
        for d, u, eff_scale, slc in ref_mod._lora_adapters:
            if eff_scale == 0.0:
                continue
            delta = (x @ d.to(dtype=x.dtype).t()) @ u.to(dtype=x.dtype).t() * eff_scale
            if slc is None:
                y_manual.add_(delta)
            else:
                y_manual[:, slc[0] : slc[0] + slc[1]].add_(delta)

        # Uncompiled grouped cached-concat forward
        y_cached = cand_mod(x)
        assert torch.allclose(y_cached, y_manual, atol=1e-5, rtol=1e-5)
        assert len(cand_mod._compiled_lora_cache) == 3

        # Explicit compile_model_multilora exact_concat (heterogeneous scales fold into BF16 up_cat)
        rep = compile_model_multilora(nn.Sequential(cand_mod), mode="exact_concat")
        assert rep.layers_visited == 1
        assert rep.layers_compiled == 1
        assert rep.total_adapters_after == 3
        y_compiled = cand_mod(x)
        assert torch.allclose(y_compiled, y_manual, atol=2e-3, rtol=2e-3)

        # Force token-chunked path on >4096 tokens and >16 MiB temporary workspace
        big_in, big_out, big_r = 64, 64, 512
        chunk_mod = SVDQuantBypassLinear(_TinyQBase(big_in, big_out))
        d_big = torch.randn((big_r, big_in), dtype=torch.float32) * 0.02
        u_big = torch.randn((big_out, big_r), dtype=torch.float32) * 0.02
        chunk_mod.add_lora_adapter(d_big, u_big, alpha=float(big_r), strength=0.8)
        x_big = torch.randn((10000, big_in), dtype=torch.float32)
        y_ref_big = chunk_mod.base(x_big) + (
            (x_big @ chunk_mod._lora_adapters[0][0].to(dtype=x_big.dtype).t())
            @ chunk_mod._lora_adapters[0][1].to(dtype=x_big.dtype).t()
        ) * 0.8
        y_chunk_big = chunk_mod(x_big)
        assert torch.allclose(y_chunk_big, y_ref_big, atol=1e-4, rtol=1e-4)


def test_pkgD_qr_svd_compress_redundant_vs_error_guard() -> None:
    # 1. Correlated / rank-deficient K=8 x rank=8 -> sum_rank=64 collapses cleanly to rank<=8
    m_corr = _TinyModel(n_blocks=2, dim=128)
    for idx, blk in enumerate(m_corr.blocks):
        _attach_k_loras(blk[0], k=8, rank=8, in_f=128, out_f=128, seed=400 + idx, correlated=True)

    x = torch.randn((8, 128), dtype=torch.float32)
    with torch.inference_mode():
        y_before = m_corr(x)
        rep = compile_model_multilora(m_corr, mode="qr_svd_compress", max_rel_error=1e-3)
        y_after = m_corr(x)

    assert rep.layers_visited == 2
    assert rep.layers_compressed == 2
    assert rep.layers_skipped_error_guard == 0
    assert rep.total_rank_before == 128
    assert rep.total_rank_after <= 16
    assert rep.total_bytes_after <= rep.total_bytes_before // 4
    assert rep.max_rel_error < 1e-3
    # Compressed factors are re-quantized to stored BF16, so tolerance accounts for BF16 rounding
    assert torch.allclose(y_after, y_before, atol=1e-2, rtol=1e-2)

    # Direct FP32 QR-SVD helper is near-exact (<1e-5)
    g_fp = torch.Generator().manual_seed(123)
    b_d = torch.randn((8, 64), generator=g_fp, dtype=torch.float32) * 0.05
    b_u = torch.randn((64, 8), generator=g_fp, dtype=torch.float32) * 0.05
    d_fp, u_fp, rel_fp, ok_fp = compress_lowrank_pair_qr_svd(
        torch.cat([b_d * (1.0 + 0.1 * i) for i in range(6)], dim=0),
        torch.cat([b_u * (0.2 + 0.1 * i) for i in range(6)], dim=1),
        max_rel_error=1e-4,
    )
    assert ok_fp is True and int(d_fp.shape[0]) <= 8 and rel_fp < 1e-5

    # 2. Full-rank independent stacked LoRAs with tight error guard must NOT degrade quality
    m_indep = _TinyModel(n_blocks=1, dim=64)
    _attach_k_loras(m_indep.blocks[0][0], k=4, rank=12, in_f=64, out_f=64, seed=777, correlated=False)
    x_ind = torch.randn((8, 64), dtype=torch.float32)
    with torch.inference_mode():
        y_ind_before = m_indep(x_ind)
        rep_ind = compile_model_multilora(m_indep, mode="qr_svd_compress", max_rel_error=1e-3)
        y_ind_after = m_indep(x_ind)

    assert rep_ind.layers_visited == 1
    assert rep_ind.layers_compressed == 0
    assert rep_ind.layers_skipped_error_guard == 1
    assert rep_ind.total_rank_after == rep_ind.total_rank_before
    assert torch.allclose(y_ind_after, y_ind_before, atol=2e-3, rtol=2e-3)

    # Zero-norm factors compress cleanly to rank 1
    zd, zu, zerr, zok = compress_lowrank_pair_qr_svd(torch.zeros(8, 32), torch.zeros(32, 8))
    assert zok is True
    assert zd.shape == (1, 32) and zu.shape == (32, 1) and zerr == 0.0


def test_pkgD_accounting_includes_all_adapters_and_streamed_slot_safety() -> None:
    m = _TinyModel(n_blocks=3, dim=32)
    b0_before, blks_before = measure_model_block_bytes(m)
    assert b0_before == 0 and len(blks_before) == 3

    for idx, blk in enumerate(m.blocks):
        _attach_k_loras(blk[0], k=4, rank=4, in_f=32, out_f=32, seed=500 + idx)
    m.blocks[0][0].add_delta_adapter(torch.ones(32, 32, dtype=torch.float32), None, strength=0.5)
    m.blocks[1][0].set_weight_override(torch.ones(32, 32, dtype=torch.float32) * 0.25)

    ov = measure_multilora_overhead_bytes(m)
    assert ov["adapter_layers"] == 3
    assert ov["total_lora_branches"] == 12
    # SVDQuantBypassLinear stores runtime LoRA, delta, and override weights in bfloat16 (2 bytes/elem)
    assert ov["lora_bytes"] == 3 * 4 * (4 * 32 + 32 * 4) * 2
    assert ov["delta_bytes"] == 32 * 32 * 2
    assert ov["override_bytes"] == 32 * 32 * 2
    assert ov["total_adapter_bytes"] == ov["lora_bytes"] + ov["delta_bytes"] + ov["override_bytes"]

    _, blks_after = measure_model_block_bytes(m)
    assert sum(blks_after) - sum(blks_before) == ov["total_adapter_bytes"]

    # Streamed blocks with compiled & uncompiled stacked LoRAs: forward match & slot flag cleared on close
    m_stream = _TinyModel(n_blocks=3, dim=32).eval()
    for idx, blk in enumerate(m_stream.blocks):
        _attach_k_loras(blk[0], k=3, rank=4, in_f=32, out_f=32, seed=900 + idx)
    x = torch.randn((4, 32), dtype=torch.float32)
    with torch.inference_mode():
        y_ref = m_stream(x)
        compile_model_multilora(m_stream, mode="exact_concat")
        y_compiled = m_stream(x)
        assert torch.allclose(y_compiled, y_ref, atol=2e-3, rtol=2e-3)

        streamer = FixedSlotBlockStreamer(m_stream, keep_gpu_blocks=1, device="cpu", pin_host=False)
        try:
            def _run_blk(_i: int, blk: nn.Module) -> None:
                nonlocal x_cur
                x_cur = blk(x_cur)

            x_cur = x
            streamer.step_blocks(_run_blk)
            assert torch.allclose(x_cur, y_compiled, atol=1e-5, rtol=1e-5)
            # After step_blocks restores host refs, no layer may remain marked slot-bound
            for blk in m_stream.blocks:
                assert not getattr(blk[0], "_orbit_streamed_slot_bound", False)
        finally:
            streamer.close()

"""Unit tests for v0.9.0 Sol-Attn, SLA, and VSA2 sparse attention integration."""

from __future__ import annotations

import types

import pytest
import torch

import orbit_x2v.dense.fast_attention as fa
from orbit_x2v.dense.fasth3 import resolve_fasth3_attention_backend
from orbit_x2v.kernels_vsa import (
    is_sol_attn_available,
    is_vsa2_attn_available,
    run_sol_attn,
    run_vsa2_attn,
)
from orbit_x2v.perf_telemetry import clear_perf_history, get_last_perf_line


def test_supported_backends_and_validation() -> None:
    assert set(("sage_fp8", "block_sparse", "sol_attn", "sla", "vsa2")) <= set(fa.SUPPORTED_FAST_ATTN_BACKENDS)
    mp = types.SimpleNamespace(model_options={})
    with pytest.raises(ValueError, match="Unsupported attention backend"):
        fa.install_dense_fast_attention(mp, backend="invalid_backend")

    with pytest.raises(ValueError, match="topk_ratio"):
        run_sol_attn(torch.zeros((1, 64, 2, 128)), torch.zeros((1, 64, 2, 128)), torch.zeros((1, 64, 2, 128)), topk_ratio=1.5)
    with pytest.raises(ValueError, match="tau"):
        run_sol_attn(torch.zeros((1, 64, 2, 128)), torch.zeros((1, 64, 2, 128)), torch.zeros((1, 64, 2, 128)), tau=-0.1)
    with pytest.raises(ValueError, match="sequence mismatch"):
        run_vsa2_attn(
            torch.zeros((1, 64, 2, 128)),
            torch.zeros((1, 64, 2, 128)),
            torch.zeros((1, 64, 2, 128)),
            thw=(2, 4, 4),
            text_len=0,
            topk=4,
        )
    with pytest.raises(ValueError, match="topk"):
        run_vsa2_attn(
            torch.zeros((1, 32, 2, 128)),
            torch.zeros((1, 32, 2, 128)),
            torch.zeros((1, 32, 2, 128)),
            thw=(2, 4, 4),
            text_len=0,
            topk=0,
        )


def test_sol_attn_and_sla_override_with_dense_blocks_guard(monkeypatch) -> None:
    clear_perf_history()
    calls: list[dict] = []

    def _fake_sol_attn(q, k, v, *, tau=1.0, topk_ratio=0.0, scale=None, key_order_from=None, **_kw):
        calls.append({"shape": tuple(q.shape), "tau": tau, "topk_ratio": topk_ratio, "key_order_from": key_order_from})
        return q + 2.0

    monkeypatch.setattr(fa, "_supports_sol_attn", lambda dev, dtype, d: True)
    monkeypatch.setattr("orbit_x2v.kernels_vsa.run_sol_attn", _fake_sol_attn)

    def _orig_attn(q, k, v, heads, **_kw):
        return q - 1.0

    class _FakeBlock:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def forward(self, q, override_fn):
            return override_fn(_orig_attn, q, q, q, heads=2, skip_reshape=True, skip_output_reshape=True)

    blocks = [_FakeBlock(i) for i in range(4)]
    mp = types.SimpleNamespace(
        model_options={},
        model=types.SimpleNamespace(diffusion_model=types.SimpleNamespace(blocks=blocks)),
    )

    with fa.install_dense_fast_attention(mp, min_seq_len=64, backend="sol_attn", sol_tau=1.2, dense_blocks=(0, 1)) as h:
        ov = mp.model_options["transformer_options"]["optimized_attention_override"]
        q = torch.zeros((1, 2, 128, 128), dtype=torch.bfloat16)
        outs = [b.forward(q, ov) for b in blocks]
        # Blocks 0 & 1 stay dense (q - 1.0); blocks 2 & 3 use sol_attn (q + 2.0).
        assert torch.equal(outs[0], q - 1.0)
        assert torch.equal(outs[1], q - 1.0)
        assert torch.equal(outs[2], q + 2.0)
        assert torch.equal(outs[3], q + 2.0)
        assert h.fast_calls == 2
        assert h.fallback_reasons.get("dense_block_guard") == 2
        assert len(calls) == 2 and calls[0]["shape"] == (1, 128, 2, 128) and calls[0]["tau"] == 1.2
    # Confirm block.forward hooks were restored on uninstall.
    assert "optimized_attention_override" not in mp.model_options["transformer_options"]
    line = get_last_perf_line("attention") or ""
    assert "backend=sol_attn" in line and "fast_path=ON" in line

    # SLA mode sets tau=0.0, topk_ratio=sla_topk_ratio, key_order_from=None by default (opt-in Spark regrouping)
    calls.clear()
    with fa.install_dense_fast_attention(mp, min_seq_len=64, backend="sla", sla_topk_ratio=0.2, dense_blocks=()) as h2:
        ov2 = mp.model_options["transformer_options"]["optimized_attention_override"]
        q = torch.zeros((1, 2, 128, 128), dtype=torch.bfloat16)
        ov2(_orig_attn, q, q, q, heads=2, skip_reshape=True, skip_output_reshape=True)
        assert h2.fast_calls == 1
        assert calls[0]["tau"] == 0.0 and calls[0]["topk_ratio"] == 0.2 and calls[0]["key_order_from"] is None


def test_vsa2_routing_and_guards(monkeypatch) -> None:
    clear_perf_history()
    mp = types.SimpleNamespace(model_options={})
    h_no_thw = fa.install_dense_fast_attention(mp, min_seq_len=64, backend="vsa2")
    h_no_thw.emit_perf_summary()
    assert h_no_thw.static_fallback == "vsa2_requires_thw"
    assert "fallback=vsa2_requires_thw" in (get_last_perf_line("attention") or "")

    # VSA-gated model refuses sol_attn/sage_fp8 when skip_vsa_distilled=True, allows vsa2 explicitly.
    class _VSAAttn:
        to_gate_compress = object()

    mp_vsa = types.SimpleNamespace(
        model_options={},
        model=types.SimpleNamespace(diffusion_model=types.SimpleNamespace(blocks=[types.SimpleNamespace(attn=_VSAAttn())])),
    )
    h_sol_guard = fa.install_dense_fast_attention(mp_vsa, min_seq_len=64, backend="sol_attn")
    assert h_sol_guard.static_fallback == "vsa_gate_active"

    monkeypatch.setattr(fa, "_supports_vsa2", lambda dev, dtype, d: True)
    seen: list[dict] = []
    monkeypatch.setattr(
        "orbit_x2v.kernels_vsa.run_vsa2_attn",
        lambda q, k, v, **kw: (seen.append(kw), q + 3.0)[1],
    )
    with fa.install_dense_fast_attention(mp_vsa, min_seq_len=64, backend="vsa2", vsa_thw=(2, 8, 8), vsa_text_len=0, vsa_topk=12) as h_vsa2_guard:
        ov_g = mp_vsa.model_options["transformer_options"]["optimized_attention_override"]
        q = torch.zeros((1, 2, 128, 128), dtype=torch.bfloat16)
        out_g = ov_g(lambda *a, **kw: q, q, q, q, heads=2, skip_reshape=True, skip_output_reshape=True)
        assert torch.equal(out_g, q)
        assert h_vsa2_guard.fallback_reasons.get("unknown_block_index_guard") == 1

    with fa.install_dense_fast_attention(mp_vsa, min_seq_len=64, backend="vsa2", vsa_thw=(2, 8, 8), vsa_text_len=0, vsa_topk=12, dense_blocks=()) as h_vsa2:
        ov = mp_vsa.model_options["transformer_options"]["optimized_attention_override"]
        q = torch.zeros((1, 2, 128, 128), dtype=torch.bfloat16)
        out = ov(lambda *a, **kw: q, q, q, q, heads=2, skip_reshape=True, skip_output_reshape=True)
        assert torch.equal(out, q + 3.0)
        assert h_vsa2.fast_calls == 1
        assert seen[0]["thw"] == (2, 8, 8) and seen[0]["topk"] == 12

    # resolve_fasth3_attention_backend("vsa2")
    monkeypatch.setattr("orbit_x2v.kernels_vsa.is_vsa2_attn_available", lambda: True)
    assert resolve_fasth3_attention_backend("vsa2", has_vsa_gates=True) == ("vsa2", "")
    monkeypatch.setattr("orbit_x2v.kernels_vsa.is_vsa2_attn_available", lambda: False)
    b, w = resolve_fasth3_attention_backend("vsa2", has_vsa_gates=True)
    assert b == "dense" and "unavailable" in w.lower()


def test_availability_probes_never_crash() -> None:
    assert isinstance(is_sol_attn_available("cpu"), bool)
    assert is_sol_attn_available("cpu") is False
    assert isinstance(is_vsa2_attn_available("cpu"), bool)
    assert is_vsa2_attn_available("cpu") is False

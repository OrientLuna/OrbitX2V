"""Unit tests for Phase 2 SM120 attention selection, cross-family override, VSA wrapper, and telemetry."""

from __future__ import annotations

import gc
import types
import weakref
import torch
import pytest

from orbit_x2v.dense import fast_attention as fa
from orbit_x2v.dense.fasth3 import resolve_fasth3_attention_backend
from orbit_x2v.fusion_kernels import triton_block_sparse_bf16_attn
from orbit_x2v.hardware import HardwareProfile, _resolve_attn_backend
from orbit_x2v.kernels_vsa import is_vsa_block_sparse_available, vsa_block_sparse_attn
from orbit_x2v.perf_telemetry import clear_perf_history, get_last_perf_line


def test_resolve_attn_backend_requires_probe_win_on_sm120() -> None:
    # Unprobed SM120 (best_fast == "native", attn_fp8_speedup=None) must NOT blindly force sage_fp8.
    unprobed = HardwareProfile(
        "NVIDIA GeForce RTX 5060 Ti",
        0,
        15691.0,
        32000.0,
        24000.0,
        compute_capability=(12, 0),
        best_exact_attn_backend="cudnn",
        best_fast_attn_backend="native",
        attn_fp8_speedup=None,
    )
    assert _resolve_attn_backend(unprobed, precision_mode="fast", attn_backend="auto") == "cudnn"

    # Low speedup < 1.15 must fall back to best exact backend even if best_fast tag was stale.
    slow_fp8 = HardwareProfile(
        "NVIDIA GeForce RTX 5060 Ti",
        0,
        15691.0,
        32000.0,
        24000.0,
        compute_capability=(12, 0),
        best_exact_attn_backend="cudnn",
        best_fast_attn_backend="sage_fp8",
        attn_fp8_speedup=1.05,
    )
    assert _resolve_attn_backend(slow_fp8, precision_mode="fast", attn_backend="auto") == "cudnn"

    # Proven win >= 1.15 selects sage_fp8 cleanly.
    fast_fp8 = HardwareProfile(
        "NVIDIA GeForce RTX 5060 Ti",
        0,
        15691.0,
        32000.0,
        24000.0,
        compute_capability=(12, 0),
        best_exact_attn_backend="cudnn",
        best_fast_attn_backend="sage_fp8",
        attn_fp8_speedup=1.48,
    )
    assert _resolve_attn_backend(fast_fp8, precision_mode="fast", attn_backend="auto") == "sage_fp8"
    assert _resolve_attn_backend(fast_fp8, precision_mode="exact", attn_backend="auto") == "cudnn"


def test_cross_family_override_handles_skip_reshape_and_fallbacks(monkeypatch) -> None:
    clear_perf_history()
    monkeypatch.setattr(fa, "_supports_sage_fp8", lambda dev, dt, d: True)
    seen_shapes: list[tuple[int, ...]] = []

    def _fake_op(q_bshd, k_bshd, v_bshd, *, backend, keep_ratio):
        seen_shapes.append(tuple(q_bshd.shape))
        return v_bshd.clone()

    monkeypatch.setattr(fa, "_run_fast_attn_op", _fake_op)

    class _FakeMP:
        def __init__(self) -> None:
            self.model_options: dict = {}
            blk = types.SimpleNamespace(attn=types.SimpleNamespace())
            self.model = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(blocks=[blk, blk]))

    mp = _FakeMP()
    calls_orig: list[str] = []

    def _orig_func(q, k, v, heads, **kwargs):
        calls_orig.append("orig")
        return q * 0.0

    with fa.install_dense_sage_fp8(mp, min_seq_len=64, backend="sage_fp8") as h:
        ov = mp.model_options["transformer_options"]["optimized_attention_override"]
        # 1. H3 / Wan style: skip_reshape=True -> [B, H, S, D], skip_output_reshape=False -> [B, S, H*D]
        q4 = torch.randn((1, 4, 128, 64), dtype=torch.bfloat16)
        out1 = ov(_orig_func, q4, q4, q4, 4, skip_reshape=True, skip_output_reshape=False)
        assert out1.shape == (1, 128, 256)

        # 2. LTX style: skip_reshape=False -> [B, S, H*D]
        q3 = torch.randn((1, 128, 256), dtype=torch.bfloat16)
        out2 = ov(_orig_func, q3, q3, q3, 4, skip_reshape=False, skip_output_reshape=False)
        assert out2.shape == (1, 128, 256)

        # 3. Short seq, causal, masked, and patches_replace -> cleanly delegate and record fallback reason.
        q_short = torch.randn((1, 16, 256), dtype=torch.bfloat16)
        ov(_orig_func, q_short, q_short, q_short, 4, skip_reshape=False)
        ov(_orig_func, q3, q3, q3, 4, mask=torch.ones((1, 128)), skip_reshape=False)
        ov(_orig_func, q3, q3, q3, 4, is_causal=True, skip_reshape=False)
        ov(_orig_func, q3, q3, q3, 4, transformer_options={"patches_replace": {"attn1": {"x": 1}}})

        assert h.fast_calls == 2
        assert h.fallback_calls == 4
        assert "causal_attn" in h.fallback_reasons
        assert len(seen_shapes) == 2

    # Re-installing on same ModelPatcher replaces cleanly without nesting stale Orbit closures.
    h1 = fa.install_dense_sage_fp8(mp, min_seq_len=64, backend="sage_fp8")
    h2 = fa.install_dense_sage_fp8(mp, min_seq_len=64, backend="block_sparse")
    assert h1.override_active if hasattr(h1, "override_active") else mp.model_options["transformer_options"]["optimized_attention_override"] is h2._override_fn
    assert h2.uninstall() > 0
    assert "optimized_attention_override" not in mp.model_options["transformer_options"]

    line = get_last_perf_line("attention") or ""
    assert "[orbit:perf] stage=attention fast_path=ON" in line
    assert "fast_calls=2" in line
    assert "fallback_calls=4" in line
    assert "patches_replace" not in mp.model_options.get("transformer_options", {})
    assert "optimized_attention_override" not in mp.model_options.get("transformer_options", {})


def test_legacy_block_hook_vsa_gate_active_and_vsa_contracts(monkeypatch) -> None:
    clear_perf_history()

    class _FakeAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv_proj = torch.nn.Linear(64, 192, bias=False)
            self.q_norm = torch.nn.Identity()
            self.k_norm = torch.nn.Identity()
            self.out_proj = torch.nn.Linear(64, 64, bias=False)
            self.heads = 1
            self.head_dim = 64
            self.to_gate_compress = torch.nn.Linear(64, 64, bias=False)

        def forward(self, x, rope_freqs=None, transformer_options=None):
            return x

    dm = types.SimpleNamespace(blocks=[types.SimpleNamespace(attn=_FakeAttn())])
    with fa.install_dense_sage_fp8(dm, min_seq_len=64, backend="sage_fp8") as h:
        out = dm.blocks[0].attn(torch.randn(128, 64, dtype=torch.bfloat16))
        assert out.shape == (128, 64)
        assert h.fast_calls == 0
        assert h.fallback_calls == 1
        assert h.num_blocks == 1
    assert not hasattr(dm.blocks[0].attn, "_orbit_sage_orig_forward")

    line = get_last_perf_line("attention") or ""
    assert "fast_path=OFF" in line
    assert "fallback=vsa_gate_active" in line

    # Path 1 cross-family ModelPatcher also guards VSA-distilled checkpoints unless explicitly bypassed.
    clear_perf_history()
    mp_vsa = types.SimpleNamespace(
        model_options={},
        model=types.SimpleNamespace(diffusion_model=types.SimpleNamespace(blocks=[types.SimpleNamespace(attn=_FakeAttn())])),
    )
    h_guard = fa.install_dense_sage_fp8(mp_vsa, min_seq_len=64, backend="sage_fp8")
    h_guard.emit_perf_summary()
    assert "optimized_attention_override" not in mp_vsa.model_options.get("transformer_options", {})
    assert "fallback=vsa_gate_active" in (get_last_perf_line("attention") or "")

    # VSA wrapper validation + top-level Triton kernel exposure + conservative auto routing.
    import orbit_x2v.fusion_kernels as fk

    if fk.HAS_TRITON:
        assert hasattr(fk, "_block_sparse_bf16_fwd_kernel")
    assert callable(vsa_block_sparse_attn)
    vsa_ok = is_vsa_block_sparse_available()
    assert isinstance(vsa_ok, bool)
    backend_auto, warn_auto = resolve_fasth3_attention_backend("auto", has_vsa_gates=True)
    assert backend_auto == "dense" and warn_auto
    backend_vsa, warn_vsa = resolve_fasth3_attention_backend("vsa", has_vsa_gates=True)
    if vsa_ok:
        assert backend_vsa == "vsa" and warn_vsa == ""
    else:
        assert backend_vsa == "dense" and warn_vsa
    monkeypatch.setattr("orbit_x2v.kernels_vsa.is_vsa_block_sparse_available", lambda: False)
    b_auto_no_vsa, w_auto_no_vsa = resolve_fasth3_attention_backend("auto", has_vsa_gates=True)
    assert b_auto_no_vsa == "dense" and w_auto_no_vsa
    b_vsa_no_vsa, w_vsa_no_vsa = resolve_fasth3_attention_backend("vsa", has_vsa_gates=True)
    assert b_vsa_no_vsa == "dense" and w_vsa_no_vsa
    with pytest.raises(ValueError, match="keep_ratio"):
        triton_block_sparse_bf16_attn(torch.zeros((1, 64, 1, 64)), torch.zeros((1, 64, 1, 64)), torch.zeros((1, 64, 1, 64)), keep_ratio=1.5)
    monkeypatch.setattr(fk, "HAS_TRITON", False)
    with pytest.raises(ValueError, match="keep_ratio"):
        triton_block_sparse_bf16_attn(torch.zeros((1, 64, 1, 64)), torch.zeros((1, 64, 1, 64)), torch.zeros((1, 64, 1, 64)), keep_ratio=1.5)
    with pytest.raises(RuntimeError, match="Triton is required"):
        triton_block_sparse_bf16_attn(torch.zeros((1, 64, 1, 64)), torch.zeros((1, 64, 1, 64)), torch.zeros((1, 64, 1, 64)), keep_ratio=0.5)


def test_uninstall_clears_prev_override_and_survives_telemetry_error(monkeypatch) -> None:
    """Verify SageFP8 uninstall releases _prev_override via finally and raw block_sparse respects VSA gates."""

    class _PrevFn:
        def __call__(self, *args, **kwargs):
            return None

    prev_fn = _PrevFn()
    prev_ref = weakref.ref(prev_fn)
    mp = types.SimpleNamespace(model_options={"transformer_options": {"optimized_attention_override": prev_fn}})
    handle = fa.install_dense_sage_fp8(mp, min_seq_len=64, backend="sage_fp8")
    del prev_fn

    def _boom(*_a, **_kw):
        raise RuntimeError("telemetry exploded")

    monkeypatch.setattr(handle, "emit_perf_summary", _boom)
    handle.fast_calls = 1
    with pytest.raises(RuntimeError, match="telemetry exploded"):
        handle.uninstall()
    # Even when telemetry raises, override target is restored and _prev_override is released.
    assert mp.model_options["transformer_options"]["optimized_attention_override"] is prev_ref()

    mp.model_options["transformer_options"].clear()
    gc.collect()
    assert prev_ref() is None

    # Raw block_sparse on VSA-gated block must still run original forward (never bypass gate).
    called_orig: list[str] = []

    class _FakeAttnVSA:
        heads = 2
        head_dim = 64
        qkv_proj = object()
        q_norm = object()
        k_norm = object()
        out_proj = object()
        to_gate_compress = object()

        def forward(self, x, rope_freqs=None, transformer_options=None):
            called_orig.append("orig")
            return x + 1.0

    dm_raw = types.SimpleNamespace(blocks=[types.SimpleNamespace(attn=_FakeAttnVSA())])
    h_raw = fa.install_dense_sage_fp8(dm_raw, min_seq_len=64, backend="block_sparse", skip_vsa_distilled=True)
    out = dm_raw.blocks[0].attn.forward(torch.zeros((64, 128)))
    assert called_orig == ["orig"]
    assert torch.equal(out, torch.ones((64, 128)))
    h_raw.uninstall()

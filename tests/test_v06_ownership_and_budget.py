"""v0.6.0 Phase 2 unit & simulation tests for ownership routing, separate VRAM/RAM budgets, and native capability probing."""

from __future__ import annotations

import sys

import pytest
import torch

from orbit_x2v.dense.residency import (
    ModelResidencyHandle,
    OwnershipDecision,
    decide_comfy_ownership,
    header_requires_static_patcher,
    probe_native_patcher_layout,
)
from orbit_x2v.dense.stage_admission import GIB, MIB, MemoryBudgetPlan, plan_memory_budget


def test_decide_comfy_ownership_matrix() -> None:
    """Verify full decision matrix across auto/native/streamed, quantized vs FP8, aimdo, budget, and UMA."""
    # auto + quantized + aimdo active -> stay streamed when budget streams, unless aimdo_verified is explicitly True
    d1 = decide_comfy_ownership(
        "auto",
        is_quantized=True,
        will_stream_by_budget=True,
        aimdo_active=True,
        aimdo_verified=False,
    )
    assert isinstance(d1, OwnershipDecision)
    assert d1.resolved_mode == "streamed"
    assert d1.attach_streamer is True
    assert d1.delegate_aimdo is False
    assert d1.reason == "auto_streamed_budget"

    # auto + unquantized/FP8 + aimdo_active + aimdo_verified -> delegate to native aimdo
    d2 = decide_comfy_ownership(
        "auto",
        is_quantized=False,
        will_stream_by_budget=True,
        aimdo_active=True,
        aimdo_verified=True,
    )
    assert d2.resolved_mode == "native"
    assert d2.attach_streamer is False
    assert d2.delegate_aimdo is True
    assert d2.reason == "auto_native_aimdo_verified"

    # auto + resident (fits VRAM) without aimdo_verified -> native resident (no streamer)
    d3 = decide_comfy_ownership(
        "auto",
        is_quantized=True,
        will_stream_by_budget=False,
        aimdo_active=False,
    )
    assert d3.resolved_mode == "native"
    assert d3.attach_streamer is False
    assert d3.delegate_aimdo is False
    assert d3.reason == "auto_native_resident"

    # explicit native always avoids streamer, even when budget would stream or quantized
    d4 = decide_comfy_ownership(
        "native",
        is_quantized=True,
        will_stream_by_budget=True,
        aimdo_active=True,
        aimdo_verified=False,
    )
    assert d4.resolved_mode == "native"
    assert d4.attach_streamer is False
    assert d4.delegate_aimdo is True
    assert d4.reason == "explicit_native_aimdo"

    d5 = decide_comfy_ownership(
        "native",
        is_quantized=False,
        will_stream_by_budget=True,
        aimdo_active=False,
    )
    assert d5.resolved_mode == "native"
    assert d5.attach_streamer is False
    assert d5.delegate_aimdo is False
    assert d5.reason == "explicit_native_model_patcher"

    # explicit streamed attaches streamer even if aimdo active and unquantized fit budget
    d6 = decide_comfy_ownership(
        "streamed",
        is_quantized=False,
        will_stream_by_budget=False,
        aimdo_active=True,
        aimdo_verified=True,
        has_blocks=True,
        policy_offload=True,
    )
    assert d6.resolved_mode == "streamed"
    assert d6.attach_streamer is True
    assert d6.delegate_aimdo is False
    assert d6.reason == "explicit_streamed"

    # UMA never delegates aimdo or attaches discrete streamer
    d7 = decide_comfy_ownership(
        "streamed",
        is_quantized=True,
        will_stream_by_budget=True,
        aimdo_active=True,
        has_blocks=True,
        policy_offload=True,
        is_unified_memory=True,
    )
    assert d7.resolved_mode == "native"
    assert d7.attach_streamer is False
    assert d7.delegate_aimdo is False
    assert d7.reason == "explicit_streamed_no_offload_blocks"


def test_header_requires_static_patcher_rules() -> None:
    """Verify header-time single-load bypass detects non-FP8 quantized layouts and respects native/streamed."""
    assert header_requires_static_patcher({"formats": ["w3a8_int8"], "mixed": True}) is True
    assert header_requires_static_patcher({"formats": ["asym_w4a8_int8"]}) is True
    assert header_requires_static_patcher({"quant_type": "nvfp4_svdq"}) is True
    assert header_requires_static_patcher({"layer_counts": {"int8_convrot": 12}}) is True
    assert header_requires_static_patcher({"layer_counts": {"int8_convrot": 0, "fp8_e4m3fn": 12}}) is False

    # Plain BF16 / standard scaled FP8 do not force static patcher in auto mode
    assert header_requires_static_patcher({"formats": ["fp8_e4m3fn"], "mixed": False}) is False
    assert header_requires_static_patcher({"formats": ["bf16"]}) is False
    assert header_requires_static_patcher(None) is False

    # Explicit overrides take priority
    assert header_requires_static_patcher({"formats": ["fp8_e4m3fn"]}, requested_mode="streamed") is True
    assert header_requires_static_patcher({"formats": ["w3a8_int8"]}, requested_mode="native") is False
    assert header_requires_static_patcher({"formats": ["w3a8_int8"]}, policy_offload=False) is False
    assert (
        header_requires_static_patcher(
            {"formats": ["fp8_e4m3fn"]},
            requested_mode="auto",
            explicit_keep_or_paradigm=True,
        )
        is True
    )


def test_plan_memory_budget_scenarios_and_defensive_inputs() -> None:
    """Verify separate device VRAM and host RAM budget calculations across device & pressure scenarios."""
    blk = 200 * MIB
    blocks = [blk] * 20  # 4000 MiB blocks + 512 MiB fixed = 4512 MiB total

    # 1. 10 GiB tight VRAM, generous 32 GiB host RAM -> fits partial blocks + 2-slot ring, allows pinned staging
    p10 = plan_memory_budget(
        fixed_bytes=512 * MIB,
        block_bytes=blocks,
        vram_available_bytes=6 * GIB,
        host_available_bytes=24 * GIB,
        activation_reserve_bytes=1536 * MIB,
        workspace_reserve_bytes=512 * MIB,
    )
    assert isinstance(p10, MemoryBudgetPlan)
    assert 0 < p10.recommended_keep_gpu_blocks < 20
    assert p10.estimated_vram_peak_bytes <= 6 * GIB
    assert p10.allow_pinned_staging is True
    assert p10.host_tight_evict_on_unload is False
    assert p10.reason == "streamed_budget_fit"

    # 2. Tight 16 GiB VRAM + tight 30 GiB host RAM cgroup headroom -> disables pinned staging & flags evict on unload
    big_blocks = [700 * MIB] * 20  # 14,000 MiB
    p_tight_host = plan_memory_budget(
        fixed_bytes=1 * GIB,
        block_bytes=big_blocks,
        vram_available_bytes=12 * GIB,
        host_available_bytes=9 * GIB,
        activation_reserve_bytes=2 * GIB,
        host_headroom_bytes=4 * GIB,
        dual_expert_overlap_bytes=2 * GIB,
    )
    assert p_tight_host.recommended_keep_gpu_blocks < 20
    assert p_tight_host.host_tight_evict_on_unload is True
    assert p_tight_host.allow_pinned_staging is False

    # 3. 48 GiB workstation co-resident -> fits all blocks cleanly in VRAM without streaming
    p48 = plan_memory_budget(
        fixed_bytes=1 * GIB,
        block_bytes=big_blocks,
        vram_available_bytes=44 * GIB,
        host_available_bytes=64 * GIB,
        activation_reserve_bytes=2 * GIB,
    )
    assert p48.recommended_keep_gpu_blocks == 20
    assert p48.estimated_host_peak_bytes == 0
    assert p48.reason == "resident_fits_vram"

    # 4. 128 GiB UMA -> uma_resident keeps all blocks and does not flag discrete evict
    p_uma = plan_memory_budget(
        fixed_bytes=1 * GIB,
        block_bytes=big_blocks,
        vram_available_bytes=0,
        host_available_bytes=100 * GIB,
        activation_reserve_bytes=4 * GIB,
        is_unified_memory=True,
    )
    assert p_uma.recommended_keep_gpu_blocks == 20
    assert p_uma.host_tight_evict_on_unload is False
    assert p_uma.reason == "uma_resident"

    # 5. Defensive zero / negative inputs
    p_zero = plan_memory_budget(
        fixed_bytes=-100,
        block_bytes=[],
        vram_available_bytes=-1,
        host_available_bytes=-1,
        activation_reserve_bytes=-5,
        requested_keep_gpu_blocks=99,
    )
    assert p_zero.recommended_keep_gpu_blocks == 0
    assert p_zero.vram_budget_bytes == 0
    assert p_zero.estimated_vram_peak_bytes >= 0
    assert p_zero.reason == "no_partitioned_blocks"

    # 6. Known exhausted vram_available_bytes=0 must NEVER be overwritten by vram_cap_bytes
    p_exhausted = plan_memory_budget(
        fixed_bytes=0,
        block_bytes=[1 * GIB],
        vram_available_bytes=0,
        host_available_bytes=16 * GIB,
        activation_reserve_bytes=512 * MIB,
        vram_cap_bytes=10 * GIB,
    )
    assert p_exhausted.vram_budget_bytes == 0
    assert p_exhausted.recommended_keep_gpu_blocks == 0
    assert p_exhausted.reason == "minimal_keep_exceeds_vram"

    p_unknown = plan_memory_budget(
        fixed_bytes=0,
        block_bytes=[1 * GIB],
        vram_available_bytes=None,
        host_available_bytes=None,
        activation_reserve_bytes=512 * MIB,
        vram_cap_bytes=10 * GIB,
    )
    assert p_unknown.vram_budget_bytes == 10 * GIB
    assert p_unknown.recommended_keep_gpu_blocks == 1
    assert p_unknown.reason == "resident_fits_vram"
    assert p_unknown.allow_pinned_staging is True
    assert p_unknown.host_tight_evict_on_unload is False


def test_probe_native_patcher_layout_cpu_parity_and_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify isolated single-block native capability probe detects parity, handles random factories, and rejects unavailable Comfy."""
    ok_res = probe_native_patcher_layout(
        lambda: torch.nn.Linear(8, 8),
        lambda: torch.randn(2, 8),
        device="cpu",
    )
    assert ok_res["ok"] is True
    assert ok_res["max_diff"] == 0.0
    assert ok_res["error"] is None

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "comfy", None)
        mp.setitem(sys.modules, "comfy.model_patcher", None)
        unavail_res = probe_native_patcher_layout(
            lambda: torch.nn.Linear(4, 4),
            lambda: torch.randn(1, 4),
            device="cpu",
            use_comfy_patcher=True,
        )
    assert unavail_res["ok"] is False
    assert unavail_res["patcher"] == "unavailable"
    assert "ImportError" in str(unavail_res["error"])

    class _CorruptOnCpuReload(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(8, 8)
            self._moves = 0

        def to(self, *args, **kwargs):
            self._moves += 1
            if self._moves >= 2:
                with torch.no_grad():
                    self.lin.weight.add_(5.0)
            return super().to(*args, **kwargs)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    bad_res = probe_native_patcher_layout(
        _CorruptOnCpuReload,
        lambda: torch.randn(2, 8),
        device="cpu",
    )
    assert bad_res["ok"] is False
    assert bad_res["error"] is not None

    class _ReusedBufferMutatesOnReload(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.buf = torch.nn.Parameter(torch.zeros(2, 4, dtype=torch.float32), requires_grad=False)
            self._calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self._calls += 1
            with torch.no_grad():
                self.buf.fill_(float(self._calls))
            return self.buf

    buf_res = probe_native_patcher_layout(
        _ReusedBufferMutatesOnReload,
        lambda: torch.ones(2, 4),
        device="cpu",
    )
    assert buf_res["ok"] is False
    assert "allclose_failed" in str(buf_res["error"])

    class _ErrorForward(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("boom in forward")

    err_res = probe_native_patcher_layout(
        _ErrorForward,
        lambda: torch.randn(1, 4),
        device="cpu",
    )
    assert err_res["ok"] is False
    assert "boom in forward" in str(err_res["error"])

    class _ShapeMismatchOnReload(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self._calls += 1
            return torch.ones((1, 4) if self._calls == 1 else (4,), dtype=torch.float32)

    mismatch_res = probe_native_patcher_layout(
        _ShapeMismatchOnReload,
        lambda: torch.randn(1, 4),
        device="cpu",
    )
    assert mismatch_res["ok"] is False
    assert mismatch_res["max_diff"] is None
    assert "Output shape mismatch:" in str(mismatch_res["error"])


def test_deterministic_residency_and_fault_simulation_sequence() -> None:
    """Simulate deterministic budget underflow, lease deferral, failed rehydrate retry, and repeat eviction."""
    h = ModelResidencyHandle(torch.nn.Linear(4, 4), weight_source="mock://dit.safetensors", ownership_mode="auto")
    h.commit_load("resident_streamed", vram_bytes=512, host_bytes=1024)

    # Deferred evict while active lease holds compute, then retry succeeds after lease exits
    with h.lease():
        assert h.request_evict() is False
        assert h.evict_deferred is True
        assert h.begin_evict() is False

    assert h.request_evict() is True
    assert h.begin_evict() is True
    h.commit_evict(to_meta=True, vram_bytes=0, host_bytes=0)
    assert h.phase == "evicted_meta"

    # Rehydration failure keeps evicted_meta recoverable for retry
    tok1 = h.begin_rehydrate()
    assert tok1 is not None
    h.fail_rehydrate(token=tok1)
    assert h.phase == "evicted_meta"

    tok2 = h.begin_rehydrate()
    assert tok2 is not None and tok2 > tok1
    gen = h.commit_rehydrate(torch.nn.Linear(4, 4), host_bytes=1024, token=tok2)
    assert gen >= 1
    assert h.phase == "unloaded"

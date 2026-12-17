"""CPU unit tests for Package B-min unload eviction helpers and Package C adaptive VaceHintStepCache."""

from __future__ import annotations

import dataclasses
import gc
import sys
import weakref
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v.adapters.wan22 import (  # noqa: E402
    VaceHintStepCache,
    Wan22DualExpertAdapter,
    Wan22DualExpertConfig,
    _PinnedHintPool,
    _tree_tensor_bytes,
)
from orbit_x2v.dense.streaming import (  # noqa: E402
    evict_module_weights_to_meta,
    measure_module_device_bytes,
    should_evict_weights_on_unload,
)


class _MiniModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 32)
        self.register_buffer("scale_buf", torch.ones(4, dtype=torch.float32))
        self.proj._lora_adapters = [(torch.ones(2, 16), torch.ones(32, 2), 1.0, None)]


def test_pkgB_measure_should_evict_and_evict_to_meta(monkeypatch, tmp_path: Path) -> None:
    ckpt = tmp_path / "dummy.safetensors"
    ckpt.write_bytes(b"hdr")
    mod = _MiniModel()
    mod._orbit_ckpt_path = str(ckpt)

    dev_bytes = measure_module_device_bytes(mod)
    assert dev_bytes.get("cpu", 0) > 0
    assert dev_bytes.get("meta", 0) == 0

    # Without any CUDA bytes, should_evict returns False by default
    evict_flag, diag = should_evict_weights_on_unload(mod)
    assert evict_flag is False
    assert diag["ckpt_exists"] is True

    # Simulate GPU-resident bytes + tight RAM vs ample RAM by patching measure_module_device_bytes & host mem
    import orbit_x2v.dense.streaming as streaming_mod

    monkeypatch.setattr(streaming_mod, "measure_module_device_bytes", lambda _m: {"cuda": 6 * (1024**3), "cpu": 0})
    monkeypatch.setattr(
        streaming_mod,
        "get_host_memory_manager",
        lambda: type("_HM", (), {"effective_host_available_bytes": staticmethod(lambda: 8 * (1024**3))})(),
    )
    do_tight, d_tight = should_evict_weights_on_unload(mod, min_headroom_bytes=4 * (1024**3))
    assert do_tight is True
    assert d_tight["host_avail_bytes"] == 8 * (1024**3)

    # Ample host RAM (120 GiB) keeps fast CPU offload instead of disk re-hydration
    monkeypatch.setattr(
        streaming_mod,
        "get_host_memory_manager",
        lambda: type("_HM", (), {"effective_host_available_bytes": staticmethod(lambda: 120 * (1024**3))})(),
    )
    do_ample, _ = should_evict_weights_on_unload(mod, min_headroom_bytes=4 * (1024**3))
    assert do_ample is False

    # Env override forces / disables eviction
    monkeypatch.setenv("ORBIT_EVICT_ON_UNLOAD", "1")
    assert should_evict_weights_on_unload(mod)[0] is True
    monkeypatch.setenv("ORBIT_EVICT_ON_UNLOAD", "0")
    assert should_evict_weights_on_unload(mod)[0] is False
    monkeypatch.delenv("ORBIT_EVICT_ON_UNLOAD")

    # Restore real measurer and evict to meta
    monkeypatch.undo()
    freed = evict_module_weights_to_meta(mod)
    assert freed == dev_bytes["cpu"]
    assert getattr(mod, "_orbit_weights_evicted", False) is True
    after = measure_module_device_bytes(mod)
    assert after.get("cpu", 0) == 0
    assert after.get("cuda", 0) == 0
    assert mod.proj.weight.device.type == "meta"
    assert mod.proj.weight.numel() == 0
    assert mod.scale_buf.device.type == "meta"
    assert mod.proj._lora_adapters == []


def test_pkgC_pinned_hint_pool_and_adaptive_three_tier_policy(monkeypatch) -> None:
    pool = _PinnedHintPool(use_pin=False)
    t0 = torch.randn(2, 8, 16)
    t1 = torch.randn(2, 8, 16)
    assert _tree_tensor_bytes((t0, t1)) == (t0.numel() + t1.numel()) * 4

    stored0 = pool.store(("high", ("b",)), 0, (t0, t1))
    buf_id_0 = id(stored0[0])
    # Re-storing matching shape reuses exact buffer object in-place
    t0_new = t0 + 1.0
    stored1 = pool.store(("high", ("b",)), 0, (t0_new, t1))
    assert id(stored1[0]) == buf_id_0
    restored = pool.restore(("high", ("b",)), 0, torch.device("cpu"))
    assert torch.allclose(restored[0], t0_new)

    pool.evict(("high", ("b",)))
    assert pool.restore(("high", ("b",)), 0, torch.device("cpu")) is None

    # Test VaceHintStepCache 3-tier auto selection across 21f / 81f ample RAM / 81f tight RAM
    import orbit_x2v.adapters.wan22 as wan22_mod

    cache = VaceHintStepCache(threshold=0.08, storage_mode="auto", max_entries=2)
    gib = 1024**3
    cuda_dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    # 1. Small 21f (~1.43 GiB total across 8 blocks) with 24 GiB free VRAM -> "gpu"
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _idx=0: (int(24 * gib), int(48 * gib)))
    monkeypatch.setattr(
        wan22_mod,
        "get_host_memory_manager",
        lambda: type("_HM", (), {"effective_host_available_bytes": staticmethod(lambda: int(100 * gib))})(),
    )
    m_gpu, cap_gpu, _ = cache._resolve_effective_mode(int(180 * (1024**2)), total_blocks=8, device=cuda_dev)
    assert m_gpu == "gpu"
    assert cap_gpu == 2

    # 2. Large 81f (~5.0 GiB total across 8 blocks) with only 6 GiB free VRAM + 80 GiB host RAM -> "cpu_pinned"
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _idx=0: (int(6 * gib), int(48 * gib)))
    m_pin, cap_pin, _ = cache._resolve_effective_mode(int(640 * (1024**2)), total_blocks=8, device=cuda_dev)
    assert m_pin == "cpu_pinned"
    assert cap_pin == 2

    # 3. Large 81f (~5.0 GiB) with tight 6 GiB VRAM AND tight 9 GiB host RAM -> "bypass" (0 entries)
    monkeypatch.setattr(
        wan22_mod,
        "get_host_memory_manager",
        lambda: type("_HM", (), {"effective_host_available_bytes": staticmethod(lambda: int(9 * gib))})(),
    )
    m_byp, cap_byp, reason_byp = cache._resolve_effective_mode(int(640 * (1024**2)), total_blocks=8, device=cuda_dev)
    assert m_byp == "bypass"
    assert cap_byp == 0
    assert "insufficient_vram_and_host_ram" in reason_byp

    # Verify bypass increments stats.bypasses without storing entries cleanly
    class _ToyVaceOnly(nn.Module):
        def forward_vace(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0

    toy = _ToyVaceOnly()
    c_byp = VaceHintStepCache(threshold=0.08, warmup_steps=1, cooldown_steps=0, storage_mode="bypass")
    assert c_byp.wrap_vace_forward(toy, expert_name="high") is True
    _ = toy.forward_vace(torch.ones(2, 4))
    _ = toy.forward_vace(torch.ones(2, 4))
    st = c_byp.stats_dict()
    assert st["active_storage_mode"] == "bypass"
    assert st["bypasses"] == 2
    assert st["hits"] == 0
    assert len(c_byp._entries) == 0
    VaceHintStepCache.restore_vace_forward(toy)


def test_pkgB_measure_module_device_bytes_does_not_recycle_temporary_param_data_ids() -> None:
    """Ensure 64 distinct Linears do not suffer p.data wrapper address recycling inside seen_storages."""
    big = nn.Sequential(*[nn.Linear(64, 64, bias=True) for _ in range(64)])
    expected_cpu = 64 * (64 * 64 + 64) * 4
    measured = measure_module_device_bytes(big)
    assert measured.get("cpu", 0) == expected_cpu


def test_pkgC_skips_store_during_cooldown_steps() -> None:
    class _ToyVaceOnly(nn.Module):
        def forward_vace(self, vace_context: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return x * 3.0 + vace_context * 0.0

    toy = _ToyVaceOnly()
    c = VaceHintStepCache(threshold=0.10, warmup_steps=1, cooldown_steps=2, total_steps=4, storage_mode="gpu")
    c.wrap_vace_forward(toy, expert_name="high")
    vctx = torch.ones(2, 4)
    x = torch.ones(2, 4)
    _ = toy.forward_vace(vctx, x=x)          # step 0 (warmup): misses=1, stores
    _ = toy.forward_vace(vctx, x=x * 1.01)   # step 1 (hit): hits=1
    _ = toy.forward_vace(vctx, x=x * 1.02)   # step 2 (cooldown): misses=2, must NOT overwrite stored entry
    _ = toy.forward_vace(vctx, x=x * 1.03)   # step 3 (cooldown): misses=3, must NOT store
    assert c.hits == 1
    assert c.misses == 3
    # Cached tensor should remain step 0's output (3.0 * 1.0), not overwritten by step 2/3
    assert float(c._cached_hints[0, 0].item()) == pytest.approx(3.0)
    VaceHintStepCache.restore_vace_forward(toy)


def test_pkgC_vace_blocks_caches_c_skip_only_halving_observed_bytes() -> None:
    class _VaceTupleBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, c: torch.Tensor, *, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            self.calls += 1
            return (c * 2.0 + x, c + 1.0)

    class _VaceTupleModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vace_blocks = nn.ModuleList([_VaceTupleBlock(), _VaceTupleBlock()])

        def run(self, c: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            c_cur = c
            skip_sum = torch.zeros_like(x)
            for vb in self.vace_blocks:
                c_skip, c_cur = vb(c_cur, x=x)
                skip_sum = skip_sum + c_skip
            return skip_sum, c_cur

    m = _VaceTupleModel()
    c = VaceHintStepCache(threshold=0.10, warmup_steps=1, cooldown_steps=0, storage_mode="gpu")
    assert c.wrap_vace_forward(m, expert_name="high") is True

    c_in = torch.ones(2, 4, dtype=torch.float32)
    x0 = torch.full((2, 4), 3.0, dtype=torch.float32)
    ref_sum0, _ = m.run(c_in, x0)
    got_sum1, c_out1 = m.run(c_in, x0 * 1.01)

    assert c.misses == 1
    assert c.hits == 1
    assert m.vace_blocks[0].calls == 1
    assert m.vace_blocks[1].calls == 1
    # Must count c_skip only (2 blocks * 2*4*4B = 64B), not (c_skip, c_out) 128B
    expected_bytes = c_in.numel() * c_in.element_size() * len(m.vace_blocks)
    assert c.observed_hint_bytes == expected_bytes
    assert torch.allclose(got_sum1, ref_sum0, atol=0.0, rtol=0.0)
    assert torch.allclose(c_out1, c_in, atol=0.0, rtol=0.0)
    VaceHintStepCache.restore_vace_forward(m)


def test_pkgC_skips_early_warmup_stores() -> None:
    class _ToyVaceOnly(nn.Module):
        def forward_vace(self, vace_context: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return x * 5.0 + vace_context * 0.0

    toy = _ToyVaceOnly()
    c = VaceHintStepCache(threshold=0.10, warmup_steps=3, cooldown_steps=0, total_steps=5, storage_mode="gpu")
    c.wrap_vace_forward(toy, expert_name="high")
    vctx = torch.ones(2, 4)
    x = torch.ones(2, 4)

    _ = toy.forward_vace(vctx, x=x)          # step 0 (warmup < warmup_steps-1): skip store
    assert len(c._entries) == 0
    assert c.total_store_ms == 0.0
    _ = toy.forward_vace(vctx, x=x * 1.01)   # step 1 (warmup < warmup_steps-1): skip store
    assert len(c._entries) == 0
    assert c.total_store_ms == 0.0
    _ = toy.forward_vace(vctx, x=x * 1.02)   # step 2 (warmup_steps - 1): stores!
    assert len(c._entries) == 1
    got_hit = toy.forward_vace(vctx, x=x * 1.03)  # step 3: hits step 2!
    assert c.misses == 3
    assert c.hits == 1
    assert float(got_hit[0, 0].item()) == pytest.approx(5.10)
    VaceHintStepCache.restore_vace_forward(toy)


def test_wan22_adapter_stats_exposes_vace_cache_stats() -> None:
    class _MiniExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(4, 4)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.blocks[0](x)

    hi = _MiniExpert()
    lo = _MiniExpert()
    cfg = Wan22DualExpertConfig(vram_budget_gb=16.0, mlp_chunk_size=0, vace_stepcache_enabled=True)
    with Wan22DualExpertAdapter(hi, lo, cfg, device="cpu", pin_host=False) as adp:
        st = adp.stats
        assert "vace_cache_stats" in st
        assert st["vace_cache_stats"]["requested_storage_mode"] == "auto"
        assert "active_storage_mode" in st["vace_cache_stats"]
        assert "observed_hint_bytes" in st["vace_cache_stats"]
        assert "bypasses" in st["vace_cache_stats"]


@pytest.mark.parametrize("use_bias", [True, False])
@pytest.mark.parametrize("with_lora", [True, False])
def test_evict_module_weights_to_meta_syncs_svdquant_base_and_releases_weakrefs(
    use_bias: bool,
    with_lora: bool,
) -> None:
    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    base = nn.Linear(4, 4, bias=use_bias)
    base.register_buffer("scale_buf", torch.ones(4, dtype=torch.float32))
    lora_a = torch.randn(2, 4) if with_lora else None
    lora_b = torch.randn(4, 2) if with_lora else None
    wrapper = SVDQuantBypassLinear(base, lora_A=lora_a, lora_B=lora_b, scale=1.0)
    wrapper._lora_adapters = [(torch.ones(2, 4), torch.ones(4, 2), 1.0, None)]
    wrapper._lora_sources = ["dummy_lora.safetensors"]
    wrapper._delta_sources = ["dummy_delta.safetensors"]
    wrapper._weight_override = torch.ones(4, 4)
    wrapper._weight_override_source = "dummy_override.safetensors"

    w_ref = weakref.ref(wrapper._parameters["weight"].data)
    b_ref = weakref.ref(wrapper._parameters["bias"].data) if use_bias else None
    buf_ref = weakref.ref(wrapper._buffers["scale_buf"])

    freed = evict_module_weights_to_meta(wrapper)
    assert freed > 0
    gc.collect()

    assert base._parameters["weight"] is wrapper._parameters["weight"]
    assert wrapper._parameters["weight"].device.type == "meta"
    assert wrapper._parameters["weight"].numel() == 0
    assert base._parameters["bias"] is wrapper._parameters["bias"]
    if use_bias:
        assert wrapper._parameters["bias"].device.type == "meta"
        assert wrapper._parameters["bias"].numel() == 0
    else:
        assert base._parameters["bias"] is None
    assert base._buffers["scale_buf"] is wrapper._buffers["scale_buf"]
    assert wrapper._buffers["scale_buf"].device.type == "meta"
    assert wrapper._buffers["scale_buf"].numel() == 0

    assert w_ref() is None
    if b_ref is not None:
        assert b_ref() is None
    assert buf_ref() is None

    assert wrapper._lora_adapters == []
    assert wrapper._delta_adapters == []
    assert wrapper._lora_sources == []
    assert wrapper._delta_sources == []
    assert wrapper._weight_override is None
    assert wrapper._weight_override_source is None
    assert evict_module_weights_to_meta(wrapper) == 0


def test_evict_module_weights_to_meta_quantized_tensor_and_nvfp4_buffer_sync() -> None:
    from orbit_x2v.dense.loader import SVDQuantBypassLinear
    from orbit_x2v.kernels_nvfp4 import BlackwellNVFP4Linear

    @dataclasses.dataclass
    class _FakeQTParams:
        scale: torch.Tensor

    class _FakeQT(torch.Tensor):
        @staticmethod
        def __new__(cls, qdata: torch.Tensor, scale: torch.Tensor):
            obj = torch.Tensor._make_subclass(cls, qdata, require_grad=False)
            obj._qdata = qdata
            obj._layout_cls = object
            obj._params = _FakeQTParams(scale=scale)
            return obj

    # Part A: Hardware-style QuantizedTensor inside _parameters["weight"]
    qdata = torch.randint(0, 127, (4, 4), dtype=torch.int8)
    scale = torch.ones(4, dtype=torch.float32)
    qt = _FakeQT(qdata, scale)
    qt_base = nn.Module()
    qt_base._parameters["weight"] = qt
    qt_base._parameters["bias"] = None
    qt_wrapper = SVDQuantBypassLinear(qt_base)

    qt_ref = weakref.ref(qt)
    qdata_ref = weakref.ref(qdata)
    scale_ref = weakref.ref(scale)
    del qt, qdata, scale

    freed_qt = evict_module_weights_to_meta(qt_wrapper)
    assert freed_qt > 0
    gc.collect()
    assert qt_base._parameters["weight"] is qt_wrapper._parameters["weight"]
    assert qt_wrapper._parameters["weight"].device.type == "meta"
    assert qt_wrapper._parameters["weight"].numel() == 0
    assert qt_ref() is None
    assert qdata_ref() is None
    assert scale_ref() is None

    # Part B: Real fallback BlackwellNVFP4Linear (bias=None, buffer-only weights)
    nv_base = BlackwellNVFP4Linear(
        16,
        16,
        qdata=torch.zeros((16, 8), dtype=torch.uint8),
        block_scale=torch.ones((16, 1), dtype=torch.float32),
        tensor_scale=torch.ones((1,), dtype=torch.float32),
        bias=None,
        is_hardware_nvfp4=False,
    )
    nv_wrapper = SVDQuantBypassLinear(nv_base)

    new_bs = torch.full((16, 1), 2.5, dtype=torch.float32)
    nv_wrapper._buffers["block_scale"] = new_bs
    nv_wrapper._sync_base_tensors_if_needed()
    assert nv_base._buffers["block_scale"] is new_bs

    q_ref = weakref.ref(nv_wrapper._buffers["qdata"])
    bs_ref = weakref.ref(nv_wrapper._buffers["block_scale"])
    ts_ref = weakref.ref(nv_wrapper._buffers["tensor_scale"])
    del new_bs

    freed_nv = evict_module_weights_to_meta(nv_wrapper)
    assert freed_nv > 0
    gc.collect()
    for bname in ("qdata", "block_scale", "tensor_scale"):
        assert nv_base._buffers[bname] is nv_wrapper._buffers[bname]
        assert nv_wrapper._buffers[bname].device.type == "meta"
        assert nv_wrapper._buffers[bname].numel() == 0
    assert q_ref() is None
    assert bs_ref() is None
    assert ts_ref() is None


def test_vace_stepcache_auto_respects_vram_budget_gb(monkeypatch) -> None:
    import orbit_x2v.adapters.wan22 as wan22_mod

    gib = 1024**3
    cuda_dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    # Physical 48G card reports 36 GiB free, but 12 GiB allocated inside a 15 GiB planned budget leaves 3 GiB.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _idx=0: (int(36 * gib), int(48 * gib)))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _idx=0: int(12 * gib))
    monkeypatch.setattr(
        wan22_mod,
        "get_host_memory_manager",
        lambda: type("_HM", (), {"effective_host_available_bytes": staticmethod(lambda: int(100 * gib))})(),
    )

    uncapped = VaceHintStepCache(threshold=0.08, storage_mode="auto", max_entries=2)
    m_uncapped, _, _ = uncapped._resolve_effective_mode(int(180 * (1024**2)), total_blocks=8, device=cuda_dev)
    assert m_uncapped == "gpu"

    capped = VaceHintStepCache(threshold=0.08, storage_mode="auto", max_entries=2, vram_budget_gb=15.0)
    m_capped, _, reason_capped = capped._resolve_effective_mode(int(180 * (1024**2)), total_blocks=8, device=cuda_dev)
    assert m_capped == "cpu_pinned"
    assert reason_capped == "pinned_pool_budgeted"


def test_wan22_async_pin_syncs_svdquant_base_and_tracks_pin_errors(monkeypatch) -> None:
    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    class _MiniExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            b0 = nn.Linear(4, 4, bias=True)
            b0.register_buffer("scale_buf", torch.ones(4, dtype=torch.float32))
            self.blocks = nn.ModuleList([SVDQuantBypassLinear(b0)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.blocks[0](x)

    hi = _MiniExpert()
    lo = _MiniExpert()
    # Patch pin_memory to return a distinct tensor object on CPU
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self.clone(), raising=False)

    cfg = Wan22DualExpertConfig(vram_budget_gb=16.0, mlp_chunk_size=0, prefetch_next_expert_pinned=True)
    with Wan22DualExpertAdapter(hi, lo, cfg, device="cpu", pin_host=False) as adp:
        adp.pin_host = True  # force _schedule_prefetch_other on CPU mock
        orig_w = lo.blocks[0]._parameters["weight"]
        orig_buf = lo.blocks[0]._buffers["scale_buf"]
        adp._schedule_prefetch_other("high")
        assert adp._prefetch_future is not None
        adp._prefetch_future.result(timeout=5.0)

        assert "low" in adp._pinned_experts
        assert lo.blocks[0]._parameters["weight"] is not orig_w
        assert lo.blocks[0].base._parameters["weight"] is lo.blocks[0]._parameters["weight"]
        assert lo.blocks[0]._buffers["scale_buf"] is not orig_buf
        assert lo.blocks[0].base._buffers["scale_buf"] is lo.blocks[0]._buffers["scale_buf"]

    # Now verify partial failure in pin_memory does NOT mark expert as pinned
    lo2 = _MiniExpert()
    calls = {"n": 0}

    def _flaky_pin(self: torch.Tensor) -> torch.Tensor:
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("simulated pin failure")
        return self.clone()

    monkeypatch.setattr(torch.Tensor, "pin_memory", _flaky_pin, raising=False)
    with Wan22DualExpertAdapter(_MiniExpert(), lo2, cfg, device="cpu", pin_host=False) as adp2:
        adp2.pin_host = True
        adp2._schedule_prefetch_other("high")
        assert adp2._prefetch_future is not None
        adp2._prefetch_future.result(timeout=5.0)

        assert "low" not in adp2._pinned_experts
        # First successful tensor still synced to _base_mod
        assert lo2.blocks[0].base._parameters["weight"] is lo2.blocks[0]._parameters["weight"]


def test_grouped_streaming_keeps_unpartitioned_scaffolding_across_forwards(monkeypatch) -> None:
    import orbit_x2v.dense.streaming as streaming_mod
    from orbit_x2v.dense.loader import SVDQuantBypassLinear
    from orbit_x2v.dense.streaming import FixedSlotBlockStreamer, StreamingGranularity

    class _GroupBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(4, 4, bias=False)
            self.l2 = nn.Linear(4, 4, bias=False)
            self.gate_wrap = SVDQuantBypassLinear(nn.Linear(4, 4, bias=False).requires_grad_(False))
            # Direct parameter on block root stays outside leaf groups (_unpartitioned_orig_refs)
            self.gate_scale = nn.Parameter(torch.full((4,), 2.0), requires_grad=False)
            self.sync_calls = 0

        def _sync_base_tensors(self) -> None:
            self.sync_calls += 1

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l2(self.l1(x)) * self.gate_scale

    class _ToyGroupedDM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_GroupBlock(), _GroupBlock()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for blk in self.blocks:
                x = blk(x)
            return x

    dm = _ToyGroupedDM()
    orig_scale0 = dm.blocks[0].gate_scale
    orig_unpart_w0 = dm.blocks[0].gate_wrap._parameters["weight"]

    orig_move = streaming_mod._move_tensor_obj

    def _clone_on_move(obj, device):
        if torch.is_tensor(obj):
            return obj.clone().to(device=device)
        return orig_move(obj, device)

    monkeypatch.setattr(streaming_mod, "_move_tensor_obj", _clone_on_move)

    streamer = FixedSlotBlockStreamer(
        dm,
        keep_gpu_blocks=0,
        device="cpu",
        pin_host=False,
        granularity=StreamingGranularity.LINEAR_GROUP,
        linear_group_size=1,
        auto_rebind=False,
    )
    try:
        # _move_ungrouped_subtree_to_device must move scaffolding AND sync it
        assert len(streamer._unpartitioned_orig_refs) == 2
        assert dm.blocks[0].gate_scale is not orig_scale0
        assert dm.blocks[0].sync_calls >= 1
        assert dm.blocks[0].gate_wrap.base._parameters["weight"] is dm.blocks[0].gate_wrap._parameters["weight"]

        moved_scale0 = dm.blocks[0].gate_scale
        x = torch.randn(2, 4)
        y1 = dm(x)
        # End-of-forward restore_host_refs(include_unpartitioned=False) must NOT revert unpartitioned scaffolding
        assert dm.blocks[0].gate_scale is moved_scale0
        y2 = dm(x)
        assert torch.allclose(y1, y2)
        assert dm.blocks[0].gate_scale is moved_scale0
    finally:
        streamer.close()

    # After close(), full restore_host_refs() restores unpartitioned originals and grouped host storage
    assert dm.blocks[0].gate_scale is orig_scale0
    assert torch.allclose(dm.blocks[0].gate_wrap._parameters["weight"], orig_unpart_w0)
    assert dm.blocks[0].gate_wrap.base._parameters["weight"] is dm.blocks[0].gate_wrap._parameters["weight"]

"""CPU unit tests for Package B-min unload eviction helpers and Package C adaptive VaceHintStepCache."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v.adapters.wan22 import (  # noqa: E402
    VaceHintStepCache,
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

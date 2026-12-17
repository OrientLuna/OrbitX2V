"""v0.6.0 Phase 1 CPU unit tests for single-owner residency and zero-leak SVDQuantBypassLinear storage sync."""

from __future__ import annotations

import gc
import weakref

import pytest
import torch


def test_svdquant_bypass_apply_and_evict_release_old_storage() -> None:
    """Verify `.to()`, parameter swap, and meta eviction sync `_base_mod`, release storage, and update forward."""
    from orbit_x2v.dense.loader import SVDQuantBypassLinear
    from orbit_x2v.dense.streaming import evict_module_weights_to_meta

    base = torch.nn.Linear(4, 4, bias=True)
    with torch.no_grad():
        base.weight.fill_(1.0)
        base.bias.fill_(0.0)
    base.register_buffer("scale_buf", torch.ones(4, dtype=torch.float32))

    wrap = SVDQuantBypassLinear(base)
    x = torch.ones(1, 4, dtype=torch.float32)
    assert torch.allclose(wrap(x), torch.full((1, 4), 4.0))

    # Moving to a transformed dtype creates new storage; _apply must release the old storage (incl. _base_mod).
    old_w_stor = weakref.ref(wrap._parameters["weight"].untyped_storage())
    old_b_stor = weakref.ref(wrap._parameters["bias"].untyped_storage())
    old_buf_stor = weakref.ref(wrap._buffers["scale_buf"].untyped_storage())

    wrap.to(dtype=torch.float64)
    gc.collect()
    assert old_w_stor() is None
    assert old_b_stor() is None
    assert old_buf_stor() is None
    assert wrap.base._parameters["weight"] is wrap._parameters["weight"]
    assert wrap.base._buffers["scale_buf"] is wrap._buffers["scale_buf"]
    assert wrap(x.double()).dtype == torch.float64

    # Dropping a wrapper buffer must also prune stale keys from _base_mod._buffers.
    wrap._buffers.pop("scale_buf")
    wrap._sync_base_tensors()
    assert "scale_buf" not in wrap.base._buffers

    # Replacing a non-Parameter tensor directly (e.g. QuantizedTensor layout) via _apply releases the old object & storage.
    raw_t = torch.full((4, 4), 2.0, dtype=torch.float64)
    wrap._parameters["weight"] = raw_t
    wrap._sync_base_tensors()
    raw_ref = weakref.ref(raw_t)
    raw_stor_ref = weakref.ref(raw_t.untyped_storage())
    del raw_t

    wrap.to(dtype=torch.float32)
    gc.collect()
    assert raw_stor_ref() is None
    assert wrap.base._parameters["weight"] is wrap._parameters["weight"]
    assert torch.allclose(wrap(x), torch.full((1, 4), 8.0))

    # Direct weight swap followed by _sync_base_tensors updates forward output (no stale _base_mod).
    new_w = torch.nn.Parameter(torch.full((4, 4), 3.0, dtype=torch.float32), requires_grad=False)
    wrap._parameters["weight"] = new_w
    wrap._sync_base_tensors()
    gc.collect()
    assert raw_ref() is None  # old Tensor wrapper itself is gone too, not held by _base_mod
    assert torch.allclose(wrap(x), torch.full((1, 4), 12.0))

    # Meta eviction must also clear _base_mod references and drop storage.
    root = torch.nn.Module()
    root.layer = wrap
    evict_w_stor = weakref.ref(wrap._parameters["weight"].untyped_storage())
    del new_w
    evict_module_weights_to_meta(root)
    gc.collect()
    assert evict_w_stor() is None
    assert wrap.base._parameters["weight"].device.type == "meta"


def test_model_residency_handle_state_machine_and_leases() -> None:
    """Verify single-owner lease deferral, honest failure bytes, and retryable rehydration."""
    from orbit_x2v.dense.residency import ModelResidencyHandle, resolve_ownership_mode

    class _DummyDM:
        pass

    dm1 = _DummyDM()
    handle = ModelResidencyHandle(dm1, weight_source="/tmp/model.safetensors", ownership_mode="auto")
    assert handle.current_dm() is dm1
    assert handle.generation == 0

    handle.commit_load("resident_streamed", vram_bytes=6 * (1024**3), host_bytes=3 * (1024**3))
    assert handle.reported_vram_bytes == 6 * (1024**3)

    # Eviction requested during an active forward/copy lease must defer rather than yank live weights.
    with handle.lease():
        assert handle.request_evict() is False
        assert handle.evict_deferred is True
    assert handle.request_evict() is True

    # Failed offload preserves honest non-zero reported bytes.
    handle.fail_evict(vram_bytes=4 * (1024**3), host_bytes=2 * (1024**3))
    assert handle.phase == "offload_failed"
    assert handle.reported_vram_bytes == 4 * (1024**3)

    # Complete meta eviction must release old dm weakref once external refs drop.
    dm1_ref = weakref.ref(dm1)
    handle.commit_evict(to_meta=True, host_bytes=0)
    del dm1
    gc.collect()
    assert dm1_ref() is None
    assert handle.begin_rehydrate() is True

    # Failed rehydration leaves retryable evicted_meta state.
    handle.fail_rehydrate()
    assert handle.phase == "evicted_meta"
    assert handle.begin_rehydrate() is True

    dm2 = _DummyDM()
    gen = handle.commit_rehydrate(dm2, host_bytes=512 * (1024**2))
    assert gen == 1
    assert handle.current_dm() is dm2
    assert handle.reported_vram_bytes == 0

    # Ownership routing decisions.
    assert resolve_ownership_mode("auto", is_quantized=False, will_stream=False) == "native"
    assert resolve_ownership_mode("auto", is_quantized=True, will_stream=False, aimdo_verified=False) == "streamed"
    assert resolve_ownership_mode("auto", is_quantized=True, will_stream=False, aimdo_verified=True) == "native"
    assert resolve_ownership_mode("native", is_quantized=True, will_stream=True) == "streamed"
    assert resolve_ownership_mode("native", is_quantized=True, will_stream=False) == "native"
    with pytest.raises(ValueError):
        resolve_ownership_mode("bogus", is_quantized=False, will_stream=False)

    # Deepcopy compatibility (no threading.RLock pickle error under ModelPatcher.clone(force_deepcopy=True)).
    import copy
    copied = copy.deepcopy(handle)
    assert copied is not handle
    assert copied.current_dm() is None
    assert copied.generation == handle.generation

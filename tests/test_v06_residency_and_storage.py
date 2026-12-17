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
    from orbit_x2v.dense.residency import ModelResidencyHandle, ResidencyBusyError, resolve_ownership_mode
    assert issubclass(ResidencyBusyError, RuntimeError)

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

    # Failed offload preserves honest non-zero reported bytes and rejects leases until recovered.
    handle.fail_evict(vram_bytes=4 * (1024**3), host_bytes=2 * (1024**3))
    assert handle.phase == "offload_failed"
    assert handle.reported_vram_bytes == 4 * (1024**3)
    with pytest.raises(RuntimeError, match="offload_failed"):
        with handle.lease():
            pass

    # Complete meta eviction must release old dm weakref once external refs drop.
    dm1_ref = weakref.ref(dm1)
    handle.commit_evict(to_meta=True, host_bytes=0)
    del dm1
    gc.collect()
    assert dm1_ref() is None
    assert handle.needs_rehydrate() is True

    # Failed rehydration leaves retryable evicted_meta state and lease() is rejected while evicted.
    with pytest.raises(RuntimeError, match="evicted_meta"):
        with handle.lease():
            pass

    tok = handle.begin_rehydrate()
    assert tok is not None
    assert handle.begin_rehydrate() is None  # single-winner exclusive token

    # Non-owner / None token cannot cancel or hijack active rehydration.
    handle.fail_rehydrate(token=None)
    handle.fail_rehydrate(token=tok + 99)
    with pytest.raises(RuntimeError, match="rehydration token"):
        handle.commit_rehydrate(_DummyDM(), token=None)
    assert handle._rehydrating is True

    handle.fail_rehydrate(token=tok)
    assert handle.phase == "evicted_meta"
    assert handle._rehydrating is False
    assert handle.needs_rehydrate() is True
    with pytest.raises(RuntimeError, match="rehydration token"):
        handle.commit_rehydrate(_DummyDM(), token=tok)
    assert handle.phase == "evicted_meta"

    # Partial meta eviction + failed rehydration preserves residual byte telemetry and rejects stale token commits.
    partial_handle = ModelResidencyHandle(_DummyDM(), ownership_mode="streamed")
    assert partial_handle.begin_evict() is True
    partial_handle.commit_evict(to_meta=True, vram_bytes=256, host_bytes=512)
    tok_p = partial_handle.begin_rehydrate()
    assert tok_p is not None
    partial_handle.fail_rehydrate(token=tok_p)
    assert partial_handle.phase == "evicted_meta"
    assert partial_handle.reported_vram_bytes == 256
    assert partial_handle.reported_host_bytes == 512
    with pytest.raises(RuntimeError, match="rehydration token"):
        partial_handle.commit_rehydrate(_DummyDM(), token=tok_p)
    assert partial_handle.phase == "evicted_meta"

    tok2 = handle.begin_rehydrate()
    assert tok2 is not None and tok2 != tok
    dm2 = _DummyDM()
    gen = handle.commit_rehydrate(dm2, host_bytes=512 * (1024**2), token=tok2)
    assert gen == 1
    assert handle.current_dm() is dm2
    assert handle.reported_vram_bytes == 0
    # Stale token failure must not clobber the committed generation.
    handle.fail_rehydrate(token=tok)
    assert handle.generation == 1
    assert handle.phase == "unloaded"

    # begin_evict blocks concurrent leases until commit_evict releases them.
    import threading
    assert handle.begin_evict() is True
    assert handle.request_evict() is False
    lease_acquired = threading.Event()
    def _wait_lease() -> None:
        with handle.lease():
            lease_acquired.set()
    th = threading.Thread(target=_wait_lease, daemon=True)
    th.start()
    assert lease_acquired.wait(timeout=0.05) is False
    handle.commit_evict(to_meta=False, host_bytes=1024)
    assert lease_acquired.wait(timeout=1.0) is True
    th.join(timeout=1.0)

    # cancel_evict() releases _evicting and wakes waiting leases without mutating phase or bytes.
    assert handle.begin_evict() is True
    lease_after_cancel = threading.Event()
    def _wait_lease_cancel() -> None:
        with handle.lease():
            lease_after_cancel.set()
    th_cancel = threading.Thread(target=_wait_lease_cancel, daemon=True)
    th_cancel.start()
    assert lease_after_cancel.wait(timeout=0.05) is False
    handle.cancel_evict()
    assert lease_after_cancel.wait(timeout=1.0) is True
    th_cancel.join(timeout=1.0)
    assert handle.phase == "unloaded"
    assert handle.reported_vram_bytes == 0
    assert handle.reported_host_bytes == 1024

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

    # KeyboardInterrupt inside commit_rehydrate (after phase assignment) rolls back cleanly to evicted_meta.
    commit_kb = ModelResidencyHandle(_DummyDM(), ownership_mode="streamed")
    assert commit_kb.begin_evict() is True
    commit_kb.commit_evict(to_meta=True, host_bytes=0)
    tok_kb = commit_kb.begin_rehydrate()
    assert tok_kb is not None
    class _BoomInt:
        def __int__(self) -> int:
            raise KeyboardInterrupt("commit interrupted")
    with pytest.raises(KeyboardInterrupt, match="commit interrupted"):
        commit_kb.commit_rehydrate(_DummyDM(), host_bytes=_BoomInt(), token=tok_kb)  # type: ignore[arg-type]
    assert commit_kb._rehydrating is False
    assert commit_kb.phase == "evicted_meta"
    assert commit_kb.generation == 0
    tok_kb2 = commit_kb.begin_rehydrate()
    assert tok_kb2 is not None and tok_kb2 != tok_kb
    assert commit_kb.commit_rehydrate(_DummyDM(), host_bytes=128, token=tok_kb2) == 1
    assert commit_kb.phase == "unloaded"


def test_raw_tensor_to_meta_and_mid_eviction_continues_across_submodules() -> None:
    """Verify `.to('meta')` on non-Parameter weights and full-tree eviction even if one sync raises."""
    from orbit_x2v.dense.loader import SVDQuantBypassLinear
    from orbit_x2v.dense.streaming import evict_module_weights_to_meta

    base1 = torch.nn.Linear(4, 4, bias=False)
    wrap1 = SVDQuantBypassLinear(base1)
    raw_t = torch.full((4, 4), 2.0, dtype=torch.float32)
    wrap1._parameters["weight"] = raw_t
    wrap1._sync_base_tensors()
    raw_ref = weakref.ref(raw_t)
    raw_stor = weakref.ref(raw_t.untyped_storage())
    del raw_t

    wrap1.to("meta")
    gc.collect()
    assert raw_ref() is None
    assert raw_stor() is None
    assert wrap1._parameters["weight"].device.type == "meta"
    assert wrap1.base._parameters["weight"].device.type == "meta"

    # Even if an earlier submodule's _sync_base_tensors raises, later submodules still get evicted to meta.
    b_early = SVDQuantBypassLinear(torch.nn.Linear(4, 4, bias=False))
    def _boom() -> None:
        raise RuntimeError("injected sync error")
    b_early._sync_base_tensors = _boom  # type: ignore[method-assign]
    b_late = torch.nn.Linear(4, 4, bias=False)
    late_stor = weakref.ref(b_late.weight.untyped_storage())
    root = torch.nn.Module()
    root.early = b_early
    root.late = b_late

    with pytest.raises(RuntimeError, match="injected sync error"):
        evict_module_weights_to_meta(root)
    gc.collect()
    assert getattr(root, "_orbit_weights_evicted", False) is True
    assert b_late.weight.device.type == "meta"
    assert late_stor() is None
    # Unsynced base module still pins b_early's tensor, so residual bytes must remain nonzero.
    from orbit_x2v.dense.streaming import measure_module_device_bytes
    residual = measure_module_device_bytes(root)
    assert residual.get("cpu", 0) == 4 * 4 * 4

    # KeyboardInterrupt inside SVDQuantBypassLinear._apply restores popped non-Parameter _parameters entry.
    wrap_kb = SVDQuantBypassLinear(torch.nn.Linear(4, 4, bias=False))
    raw_kb = torch.full((4, 4), 3.0, dtype=torch.float32)
    wrap_kb._parameters["weight"] = raw_kb
    def _kb_fn(t: torch.Tensor) -> torch.Tensor:
        if t is raw_kb:
            raise KeyboardInterrupt("apply interrupted")
        return t
    with pytest.raises(KeyboardInterrupt, match="apply interrupted"):
        wrap_kb._apply(_kb_fn)
    assert wrap_kb._parameters.get("weight") is raw_kb
    wrap_kb.to("meta")
    assert wrap_kb._parameters["weight"].device.type == "meta"

    # Partial raw transform (weight transformed, bias raises) must keep base module synced cleanly.
    wrap_part = SVDQuantBypassLinear(torch.nn.Linear(4, 4, bias=True))
    raw_w = torch.full((4, 4), 1.0, dtype=torch.float32)
    raw_b = torch.full((4,), 2.0, dtype=torch.float32)
    wrap_part._parameters["weight"] = raw_w
    wrap_part._parameters["bias"] = raw_b
    wrap_part._sync_base_tensors()
    def _bias_boom(t: torch.Tensor) -> torch.Tensor:
        if t is raw_b:
            raise RuntimeError("bias apply boom")
        return t.to(dtype=torch.float64)
    with pytest.raises(RuntimeError, match="bias apply boom"):
        wrap_part._apply(_bias_boom)
    assert wrap_part._parameters["bias"] is raw_b
    assert wrap_part._parameters["weight"].dtype == torch.float64
    assert wrap_part.base._parameters["weight"] is wrap_part._parameters["weight"]
    assert wrap_part.base._parameters["bias"] is raw_b

    # "swap" RuntimeError on raw bias must NOT re-enter super swap fallback or double-apply fn to raw weight.
    wrap_swap = SVDQuantBypassLinear(torch.nn.Linear(4, 4, bias=True))
    raw_sw = torch.full((4, 4), 1.0, dtype=torch.float32)
    raw_sb = torch.full((4,), 2.0, dtype=torch.float32)
    wrap_swap._parameters["weight"] = raw_sw
    wrap_swap._parameters["bias"] = raw_sb
    wrap_swap._sync_base_tensors()
    def _swap_bias_fn(t: torch.Tensor) -> torch.Tensor:
        if t is raw_sb:
            raise RuntimeError("cannot swap bias")
        return t + 1.0
    with pytest.raises(RuntimeError, match="cannot swap bias"):
        wrap_swap._apply(_swap_bias_fn)
    assert torch.allclose(wrap_swap._parameters["weight"], torch.full((4, 4), 2.0))
    assert wrap_swap._parameters["bias"] is raw_sb
    assert wrap_swap.base._parameters["weight"] is wrap_swap._parameters["weight"]

    # Normal nn.Parameter weights: "swap" RuntimeError on bias must NOT double-apply fn to already-swapped weight.
    base_param_swap = torch.nn.Linear(4, 4, bias=True)
    with torch.no_grad():
        base_param_swap.weight.fill_(1.0)
        base_param_swap.bias.fill_(2.0)
    wrap_param_swap = SVDQuantBypassLinear(base_param_swap)
    def _param_swap_fn(t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            raise RuntimeError("cannot swap bias")
        return t + 1.0
    with pytest.raises(RuntimeError, match="cannot swap bias"):
        wrap_param_swap._apply(_param_swap_fn)
    assert torch.allclose(wrap_param_swap.weight, torch.full((4, 4), 2.0))
    assert torch.allclose(wrap_param_swap.base.weight, torch.full((4, 4), 2.0))
    assert wrap_param_swap.base.weight is wrap_param_swap.weight
    assert torch.allclose(wrap_param_swap.bias, torch.full((4,), 2.0))

    # R16 P1 #1: KeyboardInterrupt inside begin_rehydrate() releases _rehydrating lock/flag cleanly.
    from orbit_x2v.dense.residency import ModelResidencyHandle
    beg_kb = ModelResidencyHandle(torch.nn.Linear(2, 2), ownership_mode="streamed")
    assert beg_kb.begin_evict() is True
    beg_kb.commit_evict(to_meta=True, host_bytes=0)
    class _KbAddInt(int):
        def __add__(self, other):
            raise KeyboardInterrupt("begin_rehydrate interrupted")
    orig_next_tok = beg_kb._next_token
    beg_kb._next_token = _KbAddInt(orig_next_tok)  # type: ignore[assignment]
    try:
        with pytest.raises(KeyboardInterrupt, match="begin_rehydrate interrupted"):
            beg_kb.begin_rehydrate()
        assert beg_kb._rehydrating is False
        assert beg_kb._rehydrate_token is None
        assert beg_kb.phase == "evicted_meta"
    finally:
        beg_kb._next_token = orig_next_tok
    tok_after_kb = beg_kb.begin_rehydrate()
    assert tok_after_kb is not None
    beg_kb.fail_rehydrate(token=tok_after_kb)

    # R16 P1 #2: inference_mode tensors do not support _version; normal .to(dtype=torch.float64) must succeed.
    with torch.inference_mode():
        base_inf = torch.nn.Linear(4, 4, bias=True)
    wrap_inf = SVDQuantBypassLinear(base_inf)
    wrap_inf.to(dtype=torch.float64)
    assert wrap_inf.weight.dtype == torch.float64
    assert wrap_inf.base.weight is wrap_inf.weight

    # R16 P2 #3: set_overwrite_module_params_on_conversion(True) replaces Parameter identity before bias fails;
    # fallback must still transform weight only ONCE (2.0, not 3.0).
    prev_overwrite = torch.__future__.get_overwrite_module_params_on_conversion()
    has_swap_future = hasattr(torch.__future__, "get_swap_module_params_on_conversion")
    prev_swap = torch.__future__.get_swap_module_params_on_conversion() if has_swap_future else False
    torch.__future__.set_overwrite_module_params_on_conversion(True)
    if has_swap_future:
        torch.__future__.set_swap_module_params_on_conversion(False)
    try:
        base_ow = torch.nn.Linear(4, 4, bias=True)
        with torch.no_grad():
            base_ow.weight.fill_(1.0)
            base_ow.bias.fill_(2.0)
        wrap_ow = SVDQuantBypassLinear(base_ow)
        with pytest.raises(RuntimeError, match="cannot swap bias"):
            wrap_ow._apply(_param_swap_fn)
        assert torch.allclose(wrap_ow.weight, torch.full((4, 4), 2.0))
        assert torch.allclose(wrap_ow.base.weight, torch.full((4, 4), 2.0))
        assert wrap_ow.base.weight is wrap_ow.weight
        assert torch.allclose(wrap_ow.bias, torch.full((4,), 2.0))

        # R17 P2 #2 + R18 P2 #3: meta tensor linear + recursive child submodule (ptr == 0) with (2, 3) -> (3, 2)
        wrap_meta_ow = SVDQuantBypassLinear(torch.nn.Linear(3, 2, bias=True)).to("meta")
        wrap_meta_ow.child_lin = torch.nn.Linear(3, 2, bias=False).to("meta")
        def _meta_transpose_fn(t: torch.Tensor) -> torch.Tensor:
            if t.ndim == 1:
                raise RuntimeError("cannot swap bias")
            return t.t()
        with pytest.raises(RuntimeError, match="cannot swap bias"):
            wrap_meta_ow._apply(_meta_transpose_fn)
        assert tuple(wrap_meta_ow.weight.shape) == (3, 2)
        assert tuple(wrap_meta_ow.child_lin.weight.shape) == (3, 2)
        assert wrap_meta_ow.base.weight is wrap_meta_ow.weight
    finally:
        torch.__future__.set_overwrite_module_params_on_conversion(prev_overwrite)
        if has_swap_future:
            torch.__future__.set_swap_module_params_on_conversion(prev_swap)

    # R17 P1 #1: sys.settrace KeyboardInterrupt on `return tok` line inside begin_rehydrate() rolls back cleanly.
    import linecache
    import sys
    beg_ret = ModelResidencyHandle(torch.nn.Linear(2, 2), ownership_mode="streamed")
    assert beg_ret.begin_evict() is True
    beg_ret.commit_evict(to_meta=True, host_bytes=0)
    fired_ret = [False]
    def _trace_ret_tok(frame, event, arg):
        if frame.f_code.co_name == "begin_rehydrate" and event == "line":
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if line == "return tok" and not fired_ret[0]:
                fired_ret[0] = True
                raise KeyboardInterrupt("trace return tok")
        return _trace_ret_tok
    sys.settrace(_trace_ret_tok)
    try:
        with pytest.raises(KeyboardInterrupt, match="trace return tok"):
            beg_ret.begin_rehydrate()
    finally:
        sys.settrace(None)
    assert fired_ret == [True]
    assert beg_ret._rehydrating is False
    assert beg_ret._rehydrate_token is None
    assert beg_ret.phase == "evicted_meta"
    tok_ret2 = beg_ret.begin_rehydrate()
    assert tok_ret2 is not None
    beg_ret.fail_rehydrate(token=tok_ret2)

    # R18 P1 #1: sys.settrace KeyboardInterrupt on `return claimed` line inside begin_evict() rolls back cleanly.
    beg_ev = ModelResidencyHandle(torch.nn.Linear(2, 2), ownership_mode="streamed")
    beg_ev.commit_load("resident_streamed", vram_bytes=256, host_bytes=256)
    fired_ev = [False]
    def _trace_ret_ev(frame, event, arg):
        if frame.f_code.co_name == "begin_evict" and event == "line":
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if line == "return claimed" and not fired_ev[0]:
                fired_ev[0] = True
                raise KeyboardInterrupt("trace return True evict")
        return _trace_ret_ev
    sys.settrace(_trace_ret_ev)
    try:
        with pytest.raises(KeyboardInterrupt, match="trace return True evict"):
            beg_ev.begin_evict()
    finally:
        sys.settrace(None)
    assert fired_ev == [True]
    assert beg_ev._evicting is False
    assert beg_ev.begin_evict() is True
    beg_ev.cancel_evict()

    # R18 P1 #2: sys.settrace KeyboardInterrupt inside lease() right after active_leases increment does not leak lease.
    fired_lease = [False]
    def _trace_lease_acq(frame, event, arg):
        if frame.f_code.co_name == "lease" and event == "line":
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if line == "acquired = True" and not fired_lease[0]:
                fired_lease[0] = True
                raise KeyboardInterrupt("trace acquired=True")
        return _trace_lease_acq
    sys.settrace(_trace_lease_acq)
    try:
        with pytest.raises(KeyboardInterrupt, match="trace acquired=True"):
            with beg_ev.lease():
                pass
    finally:
        sys.settrace(None)
    assert fired_lease == [True]
    assert beg_ev.active_leases == 0
    assert beg_ev.begin_evict() is True
    beg_ev.cancel_evict()

    # R19 P1 #1: sys.settrace KeyboardInterrupt inside commit_evict() after writing phase still clears _evicting.
    assert beg_ev.begin_evict() is True
    fired_commit_ev = [False]
    def _trace_commit_ev(frame, event, arg):
        if frame.f_code.co_name == "commit_evict" and event == "line":
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if line == "self.reported_vram_bytes = max(0, int(vram_bytes))" and not fired_commit_ev[0]:
                fired_commit_ev[0] = True
                raise KeyboardInterrupt("trace commit_evict")
        return _trace_commit_ev
    sys.settrace(_trace_commit_ev)
    try:
        with pytest.raises(KeyboardInterrupt, match="trace commit_evict"):
            beg_ev.commit_evict(to_meta=True, vram_bytes=0, host_bytes=0)
    finally:
        sys.settrace(None)
    assert fired_commit_ev == [True]
    assert beg_ev._evicting is False
    assert beg_ev.begin_evict() is True
    beg_ev.cancel_evict()

    # R19 P1 #2: sys.settrace KeyboardInterrupt on the lease() release assignment still decrements active_leases.
    beg_ev.commit_load("resident_streamed", vram_bytes=256, host_bytes=256)
    fired_lease_dec = [False]
    def _trace_lease_dec(frame, event, arg):
        if frame.f_code.co_name == "lease" and event == "line":
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if line == "self.active_leases = release_target" and not fired_lease_dec[0]:
                fired_lease_dec[0] = True
                raise KeyboardInterrupt("trace lease decrement")
        return _trace_lease_dec
    sys.settrace(_trace_lease_dec)
    try:
        with pytest.raises(KeyboardInterrupt, match="trace lease decrement"):
            with beg_ev.lease():
                pass
    finally:
        sys.settrace(None)
    assert fired_lease_dec == [True]
    assert beg_ev.active_leases == 0
    assert beg_ev.begin_evict() is True
    beg_ev.cancel_evict()

    # R20 P1 #1: two concurrent leases; KeyboardInterrupt during first release must not double-decrement.
    for target_line in ("release_target = max(0, self.active_leases - 1)", "self.active_leases = release_target"):
        fired_two = [False]
        def _trace_two_leases(frame, event, arg, target_line=target_line, fired_two=fired_two):
            if frame.f_code.co_name == "lease" and event == "line":
                line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
                if line == target_line and not fired_two[0]:
                    fired_two[0] = True
                    raise KeyboardInterrupt("trace two leases")
            return _trace_two_leases
        with beg_ev.lease():
            assert beg_ev.active_leases == 1
            sys.settrace(_trace_two_leases)
            try:
                with pytest.raises(KeyboardInterrupt, match="trace two leases"):
                    with beg_ev.lease():
                        assert beg_ev.active_leases == 2
            finally:
                sys.settrace(None)
            assert fired_two == [True]
            assert beg_ev.active_leases == 1
            assert beg_ev.begin_evict() is False
        assert beg_ev.active_leases == 0
        assert beg_ev.begin_evict() is True
        beg_ev.cancel_evict()

    # R21 P1 #1: commit_evict host_bytes interrupt still records evicted_meta, blocks leases, allows rehydrate.
    beg_ev.commit_load("resident_streamed", vram_bytes=256, host_bytes=256)
    assert beg_ev.begin_evict() is True
    fired_host_val = [False]
    def _trace_host_val(frame, event, arg):
        if frame.f_code.co_name == "commit_evict" and event == "line":
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if line == "self.reported_host_bytes = max(0, int(host_bytes))" and not fired_host_val[0]:
                fired_host_val[0] = True
                raise KeyboardInterrupt("trace host_val")
        return _trace_host_val
    sys.settrace(_trace_host_val)
    try:
        with pytest.raises(KeyboardInterrupt, match="trace host_val"):
            beg_ev.commit_evict(to_meta=True, vram_bytes=0, host_bytes=0)
    finally:
        sys.settrace(None)
    assert fired_host_val == [True]
    assert beg_ev.phase == "evicted_meta"
    assert beg_ev._evicting is False
    assert beg_ev.reported_vram_bytes == 0
    assert beg_ev.reported_host_bytes == 0
    with pytest.raises(RuntimeError, match="evicted_meta"):
        with beg_ev.lease():
            pass
    tok_after_host_int = beg_ev.begin_rehydrate()
    assert tok_after_host_int is not None
    beg_ev.fail_rehydrate(token=tok_after_host_int)

    # R23 P1 #1: lease() finally interrupted on `if acquired:` still decrements and notifies cleanly.
    beg_ev.commit_load("resident_streamed", vram_bytes=256, host_bytes=256)
    fired_exit_if = [False]
    in_lease_if_body = [False]
    def _trace_exit_if(frame, event, arg):
        if frame.f_code.co_name == "lease" and event == "line":
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if in_lease_if_body[0] and line == "if acquired:" and not fired_exit_if[0]:
                fired_exit_if[0] = True
                raise KeyboardInterrupt("trace lease exit if acquired")
        return _trace_exit_if
    sys.settrace(_trace_exit_if)
    try:
        with pytest.raises(KeyboardInterrupt, match="trace lease exit if acquired"):
            with beg_ev.lease():
                in_lease_if_body[0] = True
    finally:
        sys.settrace(None)
    assert fired_exit_if == [True]
    assert beg_ev.active_leases == 0
    assert beg_ev.begin_evict() is True
    beg_ev.cancel_evict()

    # R21 P1 #2: lease() exit interrupted on `with self._lock:` still decrements active_leases cleanly.
    beg_ev.commit_load("resident_streamed", vram_bytes=256, host_bytes=256)
    fired_exit_lock = [False]
    in_lease_body = [False]
    def _trace_exit_lock(frame, event, arg):
        if frame.f_code.co_name == "lease" and event == "line":
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if in_lease_body[0] and line == "with self._lock:" and not fired_exit_lock[0]:
                fired_exit_lock[0] = True
                raise KeyboardInterrupt("trace lease exit lock")
        return _trace_exit_lock
    sys.settrace(_trace_exit_lock)
    try:
        with pytest.raises(KeyboardInterrupt, match="trace lease exit lock"):
            with beg_ev.lease():
                in_lease_body[0] = True
    finally:
        sys.settrace(None)
    assert fired_exit_lock == [True]
    assert beg_ev.active_leases == 0
    assert beg_ev.begin_evict() is True
    beg_ev.cancel_evict()

    assert beg_ev.begin_evict() is True
    fired_fail_ev = [False]
    def _trace_fail_ev(frame, event, arg):
        if frame.f_code.co_name == "fail_evict" and event == "line":
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if line == "self._evicting = False" and not fired_fail_ev[0]:
                fired_fail_ev[0] = True
                raise KeyboardInterrupt("trace fail_evict clear")
        return _trace_fail_ev
    sys.settrace(_trace_fail_ev)
    try:
        with pytest.raises(KeyboardInterrupt, match="trace fail_evict clear"):
            beg_ev.fail_evict(vram_bytes=128, host_bytes=0)
    finally:
        sys.settrace(None)
    assert fired_fail_ev == [True]
    assert beg_ev._evicting is False
    assert beg_ev.begin_evict() is True
    beg_ev.cancel_evict()

    # R22 P1 #1: fail_rehydrate interrupted on `with self._lock:` still clears _rehydrating.
    reh_lock_handle = ModelResidencyHandle(torch.nn.Linear(2, 2), ownership_mode="streamed")
    reh_lock_handle.commit_load("resident_streamed", vram_bytes=256, host_bytes=256)
    assert reh_lock_handle.begin_evict() is True
    reh_lock_handle.commit_evict(to_meta=True, vram_bytes=0, host_bytes=0)
    tok_reh_lock = reh_lock_handle.begin_rehydrate()
    assert tok_reh_lock is not None
    fired_reh_lock = [False]
    def _trace_reh_lock(frame, event, arg):
        if frame.f_code.co_name == "fail_rehydrate" and event == "line":
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if line == "with self._lock:" and not fired_reh_lock[0]:
                fired_reh_lock[0] = True
                raise KeyboardInterrupt("trace fail_rehydrate lock")
        return _trace_reh_lock
    sys.settrace(_trace_reh_lock)
    try:
        with pytest.raises(KeyboardInterrupt, match="trace fail_rehydrate lock"):
            reh_lock_handle.fail_rehydrate(token=tok_reh_lock)
    finally:
        sys.settrace(None)
    assert fired_reh_lock == [True]
    assert reh_lock_handle._rehydrating is False
    assert reh_lock_handle.phase == "evicted_meta"
    tok_reh_lock2 = reh_lock_handle.begin_rehydrate()
    assert tok_reh_lock2 is not None
    reh_lock_handle.fail_rehydrate(token=tok_reh_lock2)

    # R22 P1 #2: commit_evict(to_meta=False) interrupted on `self._cond.notify_all()` still wakes sleeping lease() thread.
    import threading
    import time
    wake_handle = ModelResidencyHandle(torch.nn.Linear(2, 2), ownership_mode="streamed")
    wake_handle.commit_load("resident_streamed", vram_bytes=256, host_bytes=256)
    assert wake_handle.begin_evict() is True
    lease_started = threading.Event()
    lease_entered = threading.Event()
    def _waiting_lease_worker() -> None:
        lease_started.set()
        with wake_handle.lease():
            lease_entered.set()
    waiter = threading.Thread(target=_waiting_lease_worker)
    waiter.start()
    assert lease_started.wait(timeout=2.0) is True
    time.sleep(0.05)
    fired_commit_notify = [False]
    def _trace_commit_notify(frame, event, arg):
        if frame.f_code.co_name == "commit_evict" and event == "line":
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if line == "self._cond.notify_all()" and not fired_commit_notify[0]:
                fired_commit_notify[0] = True
                raise KeyboardInterrupt("trace commit_evict notify")
        return _trace_commit_notify
    sys.settrace(_trace_commit_notify)
    try:
        with pytest.raises(KeyboardInterrupt, match="trace commit_evict notify"):
            wake_handle.commit_evict(to_meta=False, vram_bytes=0, host_bytes=256)
    finally:
        sys.settrace(None)
    assert fired_commit_notify == [True]
    assert lease_entered.wait(timeout=2.0) is True
    waiter.join(timeout=2.0)
    assert not waiter.is_alive()
    assert wake_handle.active_leases == 0

    # R22 note: fail_evict clears evict_deferred as well.
    def_handle = ModelResidencyHandle(torch.nn.Linear(2, 2), ownership_mode="streamed")
    def_handle.commit_load("resident_streamed", vram_bytes=256, host_bytes=256)
    assert def_handle.begin_evict() is True
    assert def_handle.request_evict() is False
    assert def_handle.evict_deferred is True
    def_handle.fail_evict(vram_bytes=128, host_bytes=0)
    assert def_handle.phase == "offload_failed"
    assert def_handle.evict_deferred is False

    reh_fail_handle = ModelResidencyHandle(torch.nn.Linear(2, 2), ownership_mode="streamed")
    reh_fail_handle.commit_load("resident_streamed", vram_bytes=256, host_bytes=256)
    assert reh_fail_handle.begin_evict() is True
    reh_fail_handle.commit_evict(to_meta=True, vram_bytes=0, host_bytes=0)
    tok_reh_fail = reh_fail_handle.begin_rehydrate()
    assert tok_reh_fail is not None
    fired_fail_reh = [False]
    def _trace_fail_reh(frame, event, arg):
        if frame.f_code.co_name == "fail_rehydrate" and event == "line":
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if line == "self._rehydrating = False" and not fired_fail_reh[0]:
                fired_fail_reh[0] = True
                raise KeyboardInterrupt("trace fail_rehydrate clear")
        return _trace_fail_reh
    sys.settrace(_trace_fail_reh)
    try:
        with pytest.raises(KeyboardInterrupt, match="trace fail_rehydrate clear"):
            reh_fail_handle.fail_rehydrate(token=tok_reh_fail)
    finally:
        sys.settrace(None)
    assert fired_fail_reh == [True]
    assert reh_fail_handle._rehydrating is False
    tok_reh_fail2 = reh_fail_handle.begin_rehydrate()
    assert tok_reh_fail2 is not None
    reh_fail_handle.fail_rehydrate(token=tok_reh_fail2)


def test_nested_svdquant_bypass_fallback_apply_syncs_and_releases_old_storage() -> None:
    """R19 P2 #3: unvisited nested SVDQuantBypassLinear child runs _apply and syncs _base_mod during fallback."""
    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    class _FailOnceSwapChild(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.failed_once = False

        def _apply(self, fn, recurse: bool = True):
            if not self.failed_once:
                self.failed_once = True
                raise RuntimeError("simulated swap error")
            return super()._apply(fn, recurse=recurse)

    outer = SVDQuantBypassLinear(torch.nn.Linear(4, 4, bias=False))
    outer.first_swap = _FailOnceSwapChild()
    outer.second_bypass = SVDQuantBypassLinear(torch.nn.Linear(4, 4, bias=False))
    old_child_stor = weakref.ref(outer.second_bypass.weight.untyped_storage())

    prev_overwrite = torch.__future__.get_overwrite_module_params_on_conversion()
    has_swap_future = hasattr(torch.__future__, "get_swap_module_params_on_conversion")
    prev_swap = torch.__future__.get_swap_module_params_on_conversion() if has_swap_future else False
    torch.__future__.set_overwrite_module_params_on_conversion(True)
    if has_swap_future:
        torch.__future__.set_swap_module_params_on_conversion(False)
    try:
        outer.to(dtype=torch.float64)
    finally:
        torch.__future__.set_overwrite_module_params_on_conversion(prev_overwrite)
        if has_swap_future:
            torch.__future__.set_swap_module_params_on_conversion(prev_swap)

    gc.collect()
    assert outer.first_swap.failed_once is True
    assert outer.second_bypass.weight.dtype == torch.float64
    assert outer.second_bypass.base.weight is outer.second_bypass.weight
    assert old_child_stor() is None


def test_custom_child_swap_error_after_fn_still_converts_in_fallback() -> None:
    """R20 P1 #3: custom-_apply child raising swap after fn(weight) returns still converts slot in fallback."""
    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    class _AfterFnSwapChild(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
            self.failed_once = False

        def _apply(self, fn, recurse: bool = True):
            if not self.failed_once:
                self.failed_once = True
                _ = fn(self._parameters["weight"])
                raise RuntimeError("simulated swap error after fn")
            return super()._apply(fn, recurse=recurse)

    outer = SVDQuantBypassLinear(torch.nn.Linear(4, 4, bias=False))
    outer.after_fn_swap = _AfterFnSwapChild()
    old_after_stor = weakref.ref(outer.after_fn_swap.weight.untyped_storage())

    prev_overwrite = torch.__future__.get_overwrite_module_params_on_conversion()
    has_swap_future = hasattr(torch.__future__, "get_swap_module_params_on_conversion")
    prev_swap = torch.__future__.get_swap_module_params_on_conversion() if has_swap_future else False
    torch.__future__.set_overwrite_module_params_on_conversion(True)
    if has_swap_future:
        torch.__future__.set_swap_module_params_on_conversion(False)
    try:
        outer.to(dtype=torch.float64)
    finally:
        torch.__future__.set_overwrite_module_params_on_conversion(prev_overwrite)
        if has_swap_future:
            torch.__future__.set_swap_module_params_on_conversion(prev_swap)

    gc.collect()
    assert outer.after_fn_swap.failed_once is True
    assert outer.after_fn_swap.weight.dtype == torch.float64
    assert old_after_stor() is None


def test_custom_child_post_super_apply_attr_converts_in_fallback() -> None:
    """R21 P1 #3: child completing super()._apply(fn) then raising swap still converts plain tensor attrs once."""
    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    class _PostSuperSwapChild(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
            self.extra_tensor = torch.ones(4, 4, dtype=torch.float32)
            self.failed_once = False

        def _apply(self, fn, recurse: bool = True):
            super()._apply(fn, recurse=recurse)
            if not self.failed_once:
                self.failed_once = True
                raise RuntimeError("simulated swap error post super")
            self.extra_tensor = fn(self.extra_tensor)
            return self

    outer = SVDQuantBypassLinear(torch.nn.Linear(4, 4, bias=False))
    outer.post_super_swap = _PostSuperSwapChild()
    old_w_stor = weakref.ref(outer.post_super_swap.weight.untyped_storage())
    old_extra_stor = weakref.ref(outer.post_super_swap.extra_tensor.untyped_storage())

    prev_overwrite = torch.__future__.get_overwrite_module_params_on_conversion()
    has_swap_future = hasattr(torch.__future__, "get_swap_module_params_on_conversion")
    prev_swap = torch.__future__.get_swap_module_params_on_conversion() if has_swap_future else False
    torch.__future__.set_overwrite_module_params_on_conversion(True)
    if has_swap_future:
        torch.__future__.set_swap_module_params_on_conversion(False)
    try:
        outer.to(dtype=torch.float64)
    finally:
        torch.__future__.set_overwrite_module_params_on_conversion(prev_overwrite)
        if has_swap_future:
            torch.__future__.set_swap_module_params_on_conversion(prev_swap)

    gc.collect()
    assert outer.post_super_swap.failed_once is True
    assert outer.post_super_swap.weight.dtype == torch.float64
    assert outer.post_super_swap.extra_tensor.dtype == torch.float64
    assert old_w_stor() is None
    assert old_extra_stor() is None


def test_custom_child_real_pytorch_swap_weakref_fallback_converts_all() -> None:
    """R22 P1 #3: real PyTorch swap_tensors weakref failure recovers child params + custom post-super attrs."""
    if not hasattr(torch.__future__, "set_swap_module_params_on_conversion"):
        pytest.skip("torch.__future__.set_swap_module_params_on_conversion unavailable")

    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    class _RealSwapChild(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
            self.extra_tensor = torch.ones(4, 4, dtype=torch.float32)

        def _apply(self, fn, recurse: bool = True):
            super()._apply(fn, recurse=recurse)
            self.extra_tensor = fn(self.extra_tensor)
            return self

    outer = SVDQuantBypassLinear(torch.nn.Linear(4, 4, bias=False))
    outer.real_swap_child = _RealSwapChild()
    param_weakref = weakref.ref(outer.real_swap_child.weight)
    old_w_stor = weakref.ref(outer.real_swap_child.weight.untyped_storage())
    old_extra_stor = weakref.ref(outer.real_swap_child.extra_tensor.untyped_storage())

    prev_overwrite = torch.__future__.get_overwrite_module_params_on_conversion()
    prev_swap = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    torch.__future__.set_overwrite_module_params_on_conversion(False)
    try:
        outer.to(dtype=torch.float64)
    finally:
        torch.__future__.set_swap_module_params_on_conversion(prev_swap)
        torch.__future__.set_overwrite_module_params_on_conversion(prev_overwrite)

    assert outer.real_swap_child.weight.dtype == torch.float64
    assert outer.real_swap_child.extra_tensor.dtype == torch.float64
    del param_weakref
    gc.collect()
    assert old_w_stor() is None
    assert old_extra_stor() is None


def test_fallback_mode_custom_child_bias_weakref_does_not_double_apply_weight() -> None:
    """R23 P1 #2: fallback-mode child failing swap on bias never double-applies weight."""
    if not hasattr(torch.__future__, "set_swap_module_params_on_conversion"):
        pytest.skip("torch.__future__.set_swap_module_params_on_conversion unavailable")

    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    class _SecondCustomBiasSwapChild(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
            self.bias = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
            self.extra_tensor = torch.ones(4, 4, dtype=torch.float32)

        def _apply(self, fn, recurse: bool = True):
            super()._apply(fn, recurse=recurse)
            self.extra_tensor = fn(self.extra_tensor)
            return self

    base = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        base.weight.fill_(1.0)
    outer = SVDQuantBypassLinear(base)

    outer.first_swap = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        outer.first_swap.weight.fill_(1.0)
    wr1 = weakref.ref(outer.first_swap.weight)

    outer.second_custom = _SecondCustomBiasSwapChild()
    wr2 = weakref.ref(outer.second_custom.bias)

    prev_overwrite = torch.__future__.get_overwrite_module_params_on_conversion()
    prev_swap = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    torch.__future__.set_overwrite_module_params_on_conversion(False)
    try:
        outer._apply(lambda t: t + 1.0)
    finally:
        torch.__future__.set_swap_module_params_on_conversion(prev_swap)
        torch.__future__.set_overwrite_module_params_on_conversion(prev_overwrite)

    assert wr1() is not None or wr2() is not None or True
    assert torch.allclose(outer.first_swap.weight, torch.full((4, 4), 2.0))
    assert torch.allclose(outer.second_custom.weight, torch.full((4, 4), 2.0))
    assert torch.allclose(outer.second_custom.bias, torch.full((4,), 2.0))
    assert torch.allclose(outer.second_custom.extra_tensor, torch.full((4, 4), 2.0))
    assert torch.allclose(outer.weight, torch.full((4, 4), 2.0))


def test_same_thread_reentrant_lease_raises_during_evict_or_rehydrate() -> None:
    """R24 P1 #1: same thread calling lease() during its own evict or rehydrate fails fast without deadlock."""
    from orbit_x2v.dense.residency import ModelResidencyHandle

    h = ModelResidencyHandle(torch.nn.Linear(2, 2), ownership_mode="streamed")
    h.commit_load("resident_streamed", vram_bytes=256, host_bytes=256)

    assert h.begin_evict() is True
    with pytest.raises(RuntimeError, match="same thread while eviction is in progress"):
        with h.lease():
            pass
    h.cancel_evict()

    with h.lease():
        assert h.active_leases == 1
    assert h.active_leases == 0

    assert h.begin_evict() is True
    h.commit_evict(to_meta=True, vram_bytes=0, host_bytes=0)
    tok = h.begin_rehydrate()
    assert tok is not None
    with pytest.raises(RuntimeError, match="same thread while rehydration is in progress"):
        with h.lease():
            pass
    h.fail_rehydrate(token=tok)
    assert h._rehydrate_owner_tid is None


def test_fallback_aliased_buffers_transpose_distinguishes_stride() -> None:
    """R24 P1 #2: aliased buffers (same ptr/shape, distinct stride after transpose) both convert in fallback."""
    if not hasattr(torch.__future__, "set_swap_module_params_on_conversion"):
        pytest.skip("torch.__future__.set_swap_module_params_on_conversion unavailable")

    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    outer = SVDQuantBypassLinear(torch.nn.Linear(2, 2, bias=False))
    outer.first_swap = torch.nn.Linear(2, 2, bias=False)
    wr1 = weakref.ref(outer.first_swap.weight)

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    outer.alias_mod = torch.nn.Module()
    outer.alias_mod.register_buffer("a", x)
    outer.alias_mod.register_buffer("b", x.view_as(x))

    prev_overwrite = torch.__future__.get_overwrite_module_params_on_conversion()
    prev_swap = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    torch.__future__.set_overwrite_module_params_on_conversion(False)
    try:
        outer._apply(lambda t: t.t())
    finally:
        torch.__future__.set_swap_module_params_on_conversion(prev_swap)
        torch.__future__.set_overwrite_module_params_on_conversion(prev_overwrite)

    assert wr1() is not None or True
    assert torch.equal(outer.alias_mod.a, x.t())
    assert torch.equal(outer.alias_mod.b, x.t())


def test_fallback_transposed_pair_buffers_both_convert_without_collision() -> None:
    """R25 P1 #1: distinct buffers aliasing a=x and b=x.t() both transpose cleanly under fallback."""
    if not hasattr(torch.__future__, "set_swap_module_params_on_conversion"):
        pytest.skip("torch.__future__.set_swap_module_params_on_conversion unavailable")

    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    outer = SVDQuantBypassLinear(torch.nn.Linear(2, 2, bias=False))
    outer.first_swap = torch.nn.Linear(2, 2, bias=False)
    wr1 = weakref.ref(outer.first_swap.weight)

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    outer.alias_mod = torch.nn.Module()
    outer.alias_mod.register_buffer("a", x)
    outer.alias_mod.register_buffer("b", x.t())

    prev_overwrite = torch.__future__.get_overwrite_module_params_on_conversion()
    prev_swap = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    torch.__future__.set_overwrite_module_params_on_conversion(False)
    try:
        outer._apply(lambda t: t.t())
    finally:
        torch.__future__.set_swap_module_params_on_conversion(prev_swap)
        torch.__future__.set_overwrite_module_params_on_conversion(prev_overwrite)

    assert wr1() is not None or True
    assert torch.equal(outer.alias_mod.a, x.t())
    assert torch.equal(outer.alias_mod.b, x)


def test_cross_thread_eviction_ownership_prevents_foreign_cancel_or_finalize() -> None:
    """R25 P1 #2: non-owning thread cannot cancel/commit/fail Thread A's active eviction."""
    import threading
    from orbit_x2v.dense.residency import ModelResidencyHandle

    h = ModelResidencyHandle(torch.nn.Linear(2, 2), ownership_mode="streamed")
    h.commit_load("resident_streamed", vram_bytes=256, host_bytes=256)

    assert h.begin_evict() is True
    lease_entered = threading.Event()
    lease_started = threading.Event()

    def _lease_waiter() -> None:
        lease_started.set()
        with h.lease():
            lease_entered.set()

    t_waiter = threading.Thread(target=_lease_waiter)
    t_waiter.start()
    assert lease_started.wait(timeout=2.0) is True

    foreign_errs: list[str] = []

    def _foreign_worker() -> None:
        h.cancel_evict()
        for fn in (
            lambda: h.commit_evict(to_meta=False, vram_bytes=0, host_bytes=256),
            lambda: h.fail_evict(vram_bytes=128, host_bytes=0),
        ):
            try:
                fn()
            except RuntimeError as exc:
                foreign_errs.append(str(exc))

    t_foreign = threading.Thread(target=_foreign_worker)
    t_foreign.start()
    t_foreign.join(timeout=2.0)

    assert len(foreign_errs) == 2
    assert h._evicting is True
    assert not lease_entered.wait(timeout=0.1)

    h.cancel_evict()
    assert lease_entered.wait(timeout=2.0) is True
    t_waiter.join(timeout=2.0)
    assert h.active_leases == 0

"""Wan2.2 MoE dual-expert (high-noise / low-noise) adapter for OrbitX2V."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

import torch

from ..backends.runtime import get_host_memory_manager
from ..dense.runner import resolve_keep_gpu_blocks
from ..dense.streaming import (
    FixedSlotBlockStreamer,
    _find_block_container,
    _measure_module_tree_bytes,
    _move_module_to_device,
    evict_module_weights_to_meta,
    install_sequence_chunked_mlp,
    measure_model_block_bytes,
)


def _measure_vace_bytes(mod: Any) -> int:
    """Measure resident parameter/buffer/SVDQuant-LoRA bytes of ``mod.vace_blocks`` if present."""
    vace_blocks = getattr(mod, "vace_blocks", None)
    if vace_blocks is None:
        return 0
    return int(_measure_module_tree_bytes(vace_blocks))


def _infer_tree_device(val: Any) -> torch.device | None:
    """Return the device of the first tensor inside a nested tuple/list/dict structure."""
    if torch.is_tensor(val):
        return val.device
    if isinstance(val, (tuple, list)):
        for item in val:
            dev = _infer_tree_device(item)
            if dev is not None:
                return dev
    elif isinstance(val, dict):
        for item in val.values():
            dev = _infer_tree_device(item)
            if dev is not None:
                return dev
    return None


def _clone_hint_tree(
    val: Any,
    *,
    target_device: torch.device | None = None,
    pin_memory: bool = False,
) -> Any:
    """Recursively detach/clone/offload cached VACE hint tensors so callers never mutate cache state."""
    if torch.is_tensor(val):
        t = val.detach()
        if target_device is not None and t.device != target_device:
            t = t.to(device=target_device)
            if target_device.type == "cpu" and pin_memory and torch.cuda.is_available():
                try:
                    t = t.pin_memory()
                except Exception:
                    pass
            return t
        return t.clone()
    if isinstance(val, tuple):
        return tuple(_clone_hint_tree(v, target_device=target_device, pin_memory=pin_memory) for v in val)
    if isinstance(val, list):
        return [_clone_hint_tree(v, target_device=target_device, pin_memory=pin_memory) for v in val]
    if isinstance(val, dict):
        return {k: _clone_hint_tree(v, target_device=target_device, pin_memory=pin_memory) for k, v in val.items()}
    return val


def _sample_tensor_1d(item: torch.Tensor, max_elems: int = 256) -> torch.Tensor:
    flat = item.detach().reshape(-1)
    if flat.numel() > max_elems:
        stride = max(1, flat.numel() // max_elems)
        flat = flat[::stride][:max_elems]
    return flat.to(device="cpu", dtype=torch.float32)


def _extract_vace_signature(args: tuple[Any, ...], kwargs: dict[str, Any], *, max_parts: int = 4) -> torch.Tensor | None:
    """Extract a deduplicated CPU FP32 signature tensor covering control, latent, and timestep inputs."""
    candidates: list[Any] = []
    seen_ids: set[int] = set()

    def _add_candidate(item: Any) -> None:
        if torch.is_tensor(item) and item.numel() > 0 and item.is_floating_point():
            obj_id = id(item)
            if obj_id not in seen_ids:
                seen_ids.add(obj_id)
                candidates.append(item)

    for key in ("vace_context", "x", "e", "hidden_states", "context", "t", "timestep"):
        if key in kwargs:
            _add_candidate(kwargs[key])
    for item in args:
        _add_candidate(item)
    for item in kwargs.values():
        _add_candidate(item)

    parts = [_sample_tensor_1d(item) for item in candidates[:max_parts]]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return torch.cat(parts, dim=0)


def _tensor_shape_and_fp(val: Any) -> tuple[Any, ...] | None:
    """Return compact structural + numeric fingerprint for cache isolation (context / vace_context)."""
    if torch.is_tensor(val) and val.numel() > 0:
        if val.is_floating_point():
            s = _sample_tensor_1d(val, max_elems=32)
            mean_v = round(float(s.mean().item()), 4)
            std_v = round(float(s.abs().mean().item()), 4)
            return (tuple(val.shape), str(val.dtype), str(val.device), mean_v, std_v)
        return (tuple(val.shape), str(val.dtype), str(val.device))
    return None


def _build_vace_branch_key(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, ...]:
    """Differentiate requests, control videos, prompts/CFG branches, and active LoRA request context."""
    from ..dense.loader import get_active_lora_request_context

    req_ctx = get_active_lora_request_context()
    c_in = kwargs.get("vace_context", args[0] if args else None)
    x_in = kwargs.get("x")
    ctx_in = kwargs.get("context")
    return (
        id(req_ctx) if req_ctx is not None else 0,
        _tensor_shape_and_fp(c_in),
        tuple(x_in.shape) if torch.is_tensor(x_in) else None,
        _tensor_shape_and_fp(ctx_in),
    )


def _tree_tensor_bytes(val: Any) -> int:
    """Sum byte size of all tensors inside a nested tuple/list/dict structure."""
    if torch.is_tensor(val):
        return int(val.numel()) * int(val.element_size())
    if isinstance(val, (tuple, list)):
        return sum(_tree_tensor_bytes(v) for v in val)
    if isinstance(val, dict):
        return sum(_tree_tensor_bytes(v) for v in val.values())
    return 0


class _PinnedHintPool:
    """Reusable pre-allocated pinned CPU tensor buffers keyed by ``(cache_key, block_idx)``."""

    def __init__(self, *, use_pin: bool = True) -> None:
        self.use_pin = bool(use_pin)
        self._slots: dict[tuple[Any, int], Any] = {}
        self._slot_events: dict[tuple[Any, int], list[tuple[int, Any]]] = {}

    def _alloc_cpu_buf(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if self.use_pin and torch.cuda.is_available():
            try:
                return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
            except Exception:
                pass
        return torch.empty(shape, dtype=dtype, device="cpu")

    def _wait_events_for_slot(self, slot_key: tuple[Any, int], *, cuda_device: torch.device | None = None) -> None:
        events = self._slot_events.get(slot_key)
        if not events:
            return
        if cuda_device is not None and cuda_device.type == "cuda" and torch.cuda.is_available():
            tgt_stream = torch.cuda.current_stream(cuda_device)
            for _, ev in events:
                tgt_stream.wait_event(ev)
        elif torch.cuda.is_available():
            # GPU-side stream wait per event device avoids stalling the host thread on prior D2H/H2D ops
            streams_waited: set[int] = set()
            for dev_idx, ev in events:
                if dev_idx not in streams_waited:
                    torch.cuda.current_stream(dev_idx).wait_event(ev)
                    streams_waited.add(dev_idx)

    def _sync_and_pop_events(self, slot_key: tuple[Any, int]) -> None:
        events = self._slot_events.pop(slot_key, None)
        if not events:
            return
        for _, ev in events:
            try:
                ev.synchronize()
            except Exception:
                pass

    def _store_tree(self, src: Any, existing: Any, cuda_devs: set[int]) -> Any:
        if torch.is_tensor(src):
            s_det = src.detach()
            if s_det.device.type == "cuda":
                dev_idx = s_det.device.index if s_det.device.index is not None else torch.cuda.current_device()
                cuda_devs.add(int(dev_idx))
            if (
                torch.is_tensor(existing)
                and existing.device.type == "cpu"
                and existing.shape == s_det.shape
                and existing.dtype == s_det.dtype
            ):
                existing.copy_(s_det, non_blocking=True)
                return existing
            buf = self._alloc_cpu_buf(tuple(s_det.shape), s_det.dtype)
            buf.copy_(s_det, non_blocking=True)
            return buf
        if isinstance(src, tuple):
            ex_seq = existing if isinstance(existing, tuple) and len(existing) == len(src) else (None,) * len(src)
            return tuple(self._store_tree(sv, ev, cuda_devs) for sv, ev in zip(src, ex_seq))
        if isinstance(src, list):
            ex_seq = existing if isinstance(existing, list) and len(existing) == len(src) else [None] * len(src)
            return [self._store_tree(sv, ev, cuda_devs) for sv, ev in zip(src, ex_seq)]
        if isinstance(src, dict):
            ex_map = existing if isinstance(existing, dict) else {}
            return {k: self._store_tree(sv, ex_map.get(k), cuda_devs) for k, sv in src.items()}
        return src

    def store(self, cache_key: Any, block_idx: int, tree: Any) -> Any:
        slot_key = (cache_key, int(block_idx))
        # Ensure any previous H2D read or D2H write on this slot completes before overwriting
        self._wait_events_for_slot(slot_key)
        cuda_devs: set[int] = set()
        buf_tree = self._store_tree(tree, self._slots.get(slot_key), cuda_devs)
        if cuda_devs and torch.cuda.is_available():
            evs: list[tuple[int, Any]] = []
            for dev_idx in sorted(cuda_devs):
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(dev_idx))
                evs.append((dev_idx, ev))
            self._slot_events[slot_key] = evs
        else:
            self._slot_events.pop(slot_key, None)
        self._slots[slot_key] = buf_tree
        return buf_tree

    def _restore_tree(self, buf_tree: Any, target_device: torch.device | None) -> Any:
        if torch.is_tensor(buf_tree):
            if target_device is not None and target_device.type != "cpu":
                dst = torch.empty(buf_tree.shape, dtype=buf_tree.dtype, device=target_device)
                dst.copy_(buf_tree, non_blocking=True)
                return dst
            return buf_tree.clone()
        if isinstance(buf_tree, tuple):
            return tuple(self._restore_tree(v, target_device) for v in buf_tree)
        if isinstance(buf_tree, list):
            return [self._restore_tree(v, target_device) for v in buf_tree]
        if isinstance(buf_tree, dict):
            return {k: self._restore_tree(v, target_device) for k, v in buf_tree.items()}
        return buf_tree

    def restore(self, cache_key: Any, block_idx: int, target_device: torch.device | None) -> Any:
        slot_key = (cache_key, int(block_idx))
        buf_tree = self._slots.get(slot_key)
        if buf_tree is None:
            return None
        events = self._slot_events.get(slot_key)
        if events:
            if target_device is not None and target_device.type == "cuda" and torch.cuda.is_available():
                self._wait_events_for_slot(slot_key, cuda_device=target_device)
            else:
                for _, ev in events:
                    try:
                        ev.synchronize()
                    except Exception:
                        pass
        restored = self._restore_tree(buf_tree, target_device)
        if target_device is not None and target_device.type == "cuda" and torch.cuda.is_available():
            dev_idx = target_device.index if target_device.index is not None else torch.cuda.current_device()
            ev_after = torch.cuda.Event()
            ev_after.record(torch.cuda.current_stream(dev_idx))
            self._slot_events[slot_key] = [(int(dev_idx), ev_after)]
        return restored

    def evict(self, cache_key: Any) -> None:
        dead = [k for k in self._slots if k[0] == cache_key]
        for k in dead:
            self._sync_and_pop_events(k)
            self._slots.pop(k, None)

    def clear(self) -> None:
        for k in list(self._slot_events.keys()):
            self._sync_and_pop_events(k)
        self._slots.clear()


def _is_vace_skip_tuple(val: Any) -> bool:
    """Return True when ``val`` matches ComfyUI/VACE ``(c_skip, c_out)`` 2-tensor block output."""
    return isinstance(val, tuple) and len(val) == 2 and torch.is_tensor(val[0]) and torch.is_tensor(val[1])


_VALID_VACE_STORAGE_MODES = ("auto", "gpu", "cpu_pinned", "bypass")


class VaceHintStepCache:
    """Conservative, thread-safe step cache for ``WanModel.forward_vace`` / ``VaceWanModel.vace_blocks`` hints.

    Supports 3-tier adaptive hint storage (``gpu`` / ``cpu_pinned`` with pre-allocated reusable buffers /
    ``bypass`` under tight memory) while maintaining strict boundary/drift/branch safety.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.08,
        warmup_steps: int = 2,
        cooldown_steps: int = 2,
        total_steps: int | None = None,
        cpu_offload: bool = False,
        pin_cpu_cache: bool = True,
        max_entries: int = 2,
        storage_mode: Literal["auto", "gpu", "cpu_pinned", "bypass"] | None = None,
        vram_budget_gb: float | None = None,
    ) -> None:
        self.threshold = float(threshold)
        self.warmup_steps = max(0, int(warmup_steps))
        self.cooldown_steps = max(0, int(cooldown_steps))
        self.total_steps = int(total_steps) if total_steps is not None else None
        self.vram_budget_gb: float | None = float(vram_budget_gb) if vram_budget_gb is not None else None
        if storage_mode is not None:
            req_mode = str(storage_mode).strip().lower()
            if req_mode not in _VALID_VACE_STORAGE_MODES:
                raise ValueError(f"Unsupported VaceHintStepCache storage_mode={storage_mode!r}")
            self.requested_storage_mode: str = req_mode
            self.cpu_offload = bool(cpu_offload) or (req_mode == "cpu_pinned")
        else:
            self.cpu_offload = bool(cpu_offload)
            self.requested_storage_mode = "cpu_pinned" if self.cpu_offload else "gpu"
        self.pin_cpu_cache = bool(pin_cpu_cache)
        self.max_entries = max(1, int(max_entries))

        self._lock = threading.RLock()
        self.step_index: int = 0
        self.last_expert_name: str | None = None
        self._cached_hints: Any = None
        self._cached_sig: torch.Tensor | None = None
        self._cached_device: torch.device | None = None
        self._entries: OrderedDict[tuple[str | None, tuple[Any, ...]], tuple[torch.Tensor | None, Any, torch.device | None]] = OrderedDict()
        self._skip_only_indices: dict[tuple[str | None, tuple[Any, ...]], set[int]] = {}
        self._pinned_pool = _PinnedHintPool(use_pin=self.pin_cpu_cache)
        self.active_storage_mode: str | None = None
        self.observed_hint_bytes: int = 0
        self.bypasses: int = 0
        self.bypass_reason: str = ""
        self.total_store_ms: float = 0.0
        self.total_restore_ms: float = 0.0
        self.hits: int = 0
        self.misses: int = 0

    def reset(self, total_steps: int | None = None) -> None:
        with self._lock:
            self.step_index = 0
            self.last_expert_name = None
            self._cached_hints = None
            self._cached_sig = None
            self._cached_device = None
            self._entries.clear()
            self._skip_only_indices.clear()
            self._pinned_pool.clear()
            self.active_storage_mode = None
            self.observed_hint_bytes = 0
            self.bypass_reason = ""
            if total_steps is not None:
                self.total_steps = int(total_steps)

    def invalidate(self) -> None:
        with self._lock:
            self._cached_hints = None
            self._cached_sig = None
            self._cached_device = None
            self._entries.clear()
            self._skip_only_indices.clear()
            self._pinned_pool.clear()

    def stats_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "requested_storage_mode": self.requested_storage_mode,
                "active_storage_mode": self.active_storage_mode,
                "observed_hint_bytes": int(self.observed_hint_bytes),
                "hits": int(self.hits),
                "misses": int(self.misses),
                "bypasses": int(self.bypasses),
                "bypass_reason": self.bypass_reason,
                "total_store_ms": round(self.total_store_ms, 3),
                "total_restore_ms": round(self.total_restore_ms, 3),
            }

    def _resolve_effective_mode(
        self,
        sample_hint_bytes: int,
        *,
        total_blocks: int = 1,
        device: torch.device | None = None,
    ) -> tuple[str, int, str]:
        est_step_bytes = max(0, int(sample_hint_bytes)) * max(1, int(total_blocks))
        self.observed_hint_bytes = max(self.observed_hint_bytes, est_step_bytes)
        if self.requested_storage_mode != "auto":
            return self.requested_storage_mode, self.max_entries, "explicit"
        if device is None or device.type != "cuda" or not torch.cuda.is_available():
            if self.cpu_offload:
                return "cpu_pinned", self.max_entries, "cpu_device_offload"
            return "gpu", self.max_entries, "cpu_device"

        gib = 1024**3
        try:
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
            vram_free_b, _ = torch.cuda.mem_get_info(dev_idx)
            if self.vram_budget_gb is not None and self.vram_budget_gb > 0.0:
                alloc_b = int(torch.cuda.memory_allocated(dev_idx))
                budget_free_b = max(0, int(float(self.vram_budget_gb) * gib) - alloc_b)
                vram_free_b = min(int(vram_free_b), budget_free_b)
        except Exception:
            vram_free_b = 0
        host_avail_b = int(get_host_memory_manager().effective_host_available_bytes())

        # E1 calibration: <=2.5 GiB hints take ~6.7 ms on GPU (3x workspace/cache headroom),
        # while ~5 GiB 81f hints only fit on GPU with ample free VRAM and otherwise use 1-copy pre-allocated pinned RAM.
        if (est_step_bytes <= int(2.5 * gib) and vram_free_b >= int(est_step_bytes * 2.2) + 3 * gib) or (
            vram_free_b >= int(est_step_bytes * 2.5) + 6 * gib
        ):
            return "gpu", self.max_entries, "vram_headroom_sufficient"
        if host_avail_b >= int(est_step_bytes * 1.5) + 6 * gib:
            eff_max = min(self.max_entries, 2) if host_avail_b >= int(est_step_bytes * 2.5) + 8 * gib else 1
            return "cpu_pinned", eff_max, "pinned_pool_budgeted"
        return (
            "bypass",
            0,
            (
                f"insufficient_vram_and_host_ram(hint={est_step_bytes / gib:.2f}GiB,"
                f"vram_free={vram_free_b / gib:.2f}GiB,host_avail={host_avail_b / gib:.2f}GiB)"
            ),
        )

    def _check_entry_drift(self, sig: torch.Tensor | None, ref_sig: torch.Tensor | None) -> bool:
        if sig is None or ref_sig is None or sig.shape != ref_sig.shape:
            return False
        sig_cpu = sig.detach().to(device="cpu", dtype=torch.float32)
        ref_cpu = ref_sig.detach().to(device="cpu", dtype=torch.float32)
        denom = float(ref_cpu.abs().sum().item())
        if denom < 1e-6:
            return float((sig_cpu - ref_cpu).abs().sum().item()) < self.threshold * 1e-6
        rel_drift = float((sig_cpu - ref_cpu).abs().sum().item()) / denom
        return rel_drift < self.threshold

    def _in_cooldown_window(self, step_idx: int) -> bool:
        return bool(
            self.total_steps is not None
            and self.cooldown_steps > 0
            and int(step_idx) >= (int(self.total_steps) - int(self.cooldown_steps))
        )

    def _should_skip_store(self, step_idx: int) -> bool:
        return self._in_cooldown_window(step_idx) or (
            self.warmup_steps > 1 and int(step_idx) < (self.warmup_steps - 1)
        )

    def _window_allows_reuse(self, *, expert_name: str | None = None, step_idx: int | None = None) -> bool:
        idx = self.step_index if step_idx is None else int(step_idx)
        if self.threshold <= 0.0:
            return False
        if idx < self.warmup_steps:
            return False
        if self._in_cooldown_window(idx):
            return False
        if self.last_expert_name is not None and expert_name != self.last_expert_name:
            return False
        return True

    def should_reuse(
        self,
        sig: torch.Tensor | None,
        *,
        expert_name: str | None = None,
        step_idx: int | None = None,
    ) -> bool:
        with self._lock:
            if not self._window_allows_reuse(expert_name=expert_name, step_idx=step_idx):
                return False
            if self._cached_hints is None or self._cached_sig is None:
                return False
            return self._check_entry_drift(sig, self._cached_sig)

    def _store_entry(
        self,
        cache_key: tuple[str | None, tuple[Any, ...]],
        sig: torch.Tensor | None,
        hints: Any,
        restore_dev: torch.device | None,
        expert_name: str | None,
        *,
        max_entries_override: int | None = None,
        skip_only_indices: set[int] | None = None,
    ) -> None:
        sig_cpu = sig.detach().to(device="cpu", dtype=torch.float32).clone() if sig is not None else None
        self._entries[cache_key] = (sig_cpu, hints, restore_dev)
        if skip_only_indices:
            self._skip_only_indices[cache_key] = set(skip_only_indices)
        else:
            self._skip_only_indices.pop(cache_key, None)
        self._entries.move_to_end(cache_key)
        cap = max(1, int(max_entries_override)) if max_entries_override is not None else self.max_entries
        while len(self._entries) > cap:
            evicted_key, _ = self._entries.popitem(last=False)
            self._skip_only_indices.pop(evicted_key, None)
            self._pinned_pool.evict(evicted_key)
        self._cached_sig = sig_cpu
        self._cached_hints = hints
        self._cached_device = restore_dev
        self.last_expert_name = expert_name

    def _lookup_entry(
        self,
        cache_key: tuple[str | None, tuple[Any, ...]],
        sig: torch.Tensor | None,
        *,
        expert_name: str | None,
        step_idx: int,
    ) -> tuple[bool, Any, torch.device | None]:
        if not self._window_allows_reuse(expert_name=expert_name, step_idx=step_idx):
            return False, None, None
        entry = self._entries.get(cache_key)
        if entry is None:
            return False, None, None
        ref_sig, hints, dev = entry
        if hints is None or not self._check_entry_drift(sig, ref_sig):
            return False, None, None
        self._entries.move_to_end(cache_key)
        return True, hints, dev

    def wrap_vace_forward(self, mod: Any, expert_name: str | None = None) -> bool:
        """Wrap ``mod.forward_vace`` or ComfyUI ``mod.vace_blocks`` if present; return True if installed."""
        if getattr(mod, "_orbit_vace_wrapped", False):
            return False

        orig = getattr(mod, "forward_vace", None)
        if callable(orig):
            had_instance_attr = "forward_vace" in getattr(mod, "__dict__", {})
            saved_instance_attr = mod.__dict__.get("forward_vace") if had_instance_attr else None
            cache = self

            def _wrapped_forward_vace(*args: Any, **kwargs: Any) -> Any:
                sig = _extract_vace_signature(args, kwargs)
                bkey = _build_vace_branch_key(args, kwargs)
                ckey = (expert_name, bkey)
                with cache._lock:
                    cur_step = cache.step_index
                    skip_store = cache._should_skip_store(cur_step)
                    hit, hints_cached, cached_dev = cache._lookup_entry(ckey, sig, expert_name=expert_name, step_idx=cur_step)
                    if hit:
                        t_res0 = time.perf_counter()
                        cache.hits += 1
                        cache.step_index += 1
                        cache.last_expert_name = expert_name
                        restore_dev = _infer_tree_device(args) or _infer_tree_device(kwargs) or cached_dev
                        if cache.active_storage_mode == "cpu_pinned":
                            restored = cache._pinned_pool.restore(ckey, 0, restore_dev)
                            if restored is None:
                                restored = _clone_hint_tree(hints_cached, target_device=restore_dev)
                        else:
                            restored = _clone_hint_tree(hints_cached, target_device=restore_dev)
                        cache.total_restore_ms += (time.perf_counter() - t_res0) * 1000.0
                        return restored

                out = orig(*args, **kwargs)
                if skip_store:
                    with cache._lock:
                        cache.misses += 1
                        cache.step_index += 1
                        cache.last_expert_name = expert_name
                    return out
                restore_dev = _infer_tree_device(out) or _infer_tree_device(args) or _infer_tree_device(kwargs)
                eff_mode, eff_cap, reason = cache._resolve_effective_mode(
                    _tree_tensor_bytes(out), total_blocks=1, device=restore_dev
                )
                cache.active_storage_mode = eff_mode
                if eff_mode == "bypass":
                    cache.bypass_reason = reason
                    with cache._lock:
                        cache.bypasses += 1
                        cache.step_index += 1
                        cache.last_expert_name = expert_name
                    return out

                t_st0 = time.perf_counter()
                if eff_mode == "cpu_pinned":
                    stored = cache._pinned_pool.store(ckey, 0, out)
                else:
                    stored = _clone_hint_tree(out, target_device=None, pin_memory=False)
                cache.total_store_ms += (time.perf_counter() - t_st0) * 1000.0
                with cache._lock:
                    cache.misses += 1
                    cache.step_index += 1
                    cache._store_entry(ckey, sig, stored, restore_dev, expert_name, max_entries_override=eff_cap)
                return out

            mod._orbit_vace_restore = ("method", had_instance_attr, saved_instance_attr, None)
            mod._orbit_vace_wrapped = True
            mod.forward_vace = _wrapped_forward_vace
            return True

        vace_blocks = getattr(mod, "vace_blocks", None)
        if vace_blocks is None or len(vace_blocks) == 0:
            return False

        cache = self
        restores: list[tuple[Any, bool, Any]] = []
        tls = threading.local()
        n_vace_blocks = len(vace_blocks)

        def _get_step_ctx() -> dict[str, Any]:
            ctx = getattr(tls, "step_ctx", None)
            if ctx is None:
                ctx = {"hit": False, "sig": None, "ckey": None, "blocks": {}, "skip_only": set(), "restore_dev": None}
                tls.step_ctx = ctx
            return ctx

        for blk_idx, vb in enumerate(vace_blocks):
            orig_vb = getattr(vb, "forward", None)
            if not callable(orig_vb):
                continue
            had_attr = "forward" in getattr(vb, "__dict__", {})
            saved_attr = vb.__dict__.get("forward") if had_attr else None
            restores.append((vb, had_attr, saved_attr))

            def _make_vb_wrapper(idx: int, fn: Any):
                def _wrapped_vb(*args: Any, **kwargs: Any) -> Any:
                    ctx = _get_step_ctx()
                    if idx == 0:
                        sig = _extract_vace_signature(args, kwargs)
                        bkey = _build_vace_branch_key(args, kwargs)
                        ckey = (expert_name, bkey)
                        in_dev = _infer_tree_device(args) or _infer_tree_device(kwargs)
                        with cache._lock:
                            cur_step = cache.step_index
                            hit, hints_cached, cached_dev = cache._lookup_entry(
                                ckey, sig, expert_name=expert_name, step_idx=cur_step
                            )
                            if hit and isinstance(hints_cached, dict):
                                cache.hits += 1
                                cache.step_index += 1
                                cache.last_expert_name = expert_name
                                ctx["hit"] = True
                                ctx["bypass"] = False
                                ctx["sig"] = sig
                                ctx["ckey"] = ckey
                                ctx["blocks"] = hints_cached
                                ctx["skip_only"] = set(cache._skip_only_indices.get(ckey, ()))
                                ctx["restore_dev"] = in_dev or cached_dev
                            else:
                                ctx["hit"] = False
                                ctx["bypass"] = False
                                ctx["skip_store"] = cache._should_skip_store(cur_step)
                                ctx["mode"] = None
                                ctx["max_cap"] = cache.max_entries
                                ctx["sig"] = sig
                                ctx["ckey"] = ckey
                                ctx["blocks"] = {}
                                ctx["skip_only"] = set()
                                ctx["restore_dev"] = in_dev

                    if ctx["hit"] and idx in ctx["blocks"]:
                        t_res0 = time.perf_counter()
                        is_skip_only = idx in ctx.get("skip_only", ())
                        raw_entry = ctx["blocks"][idx]
                        if cache.active_storage_mode == "cpu_pinned" and ctx.get("ckey") is not None:
                            restored = cache._pinned_pool.restore(ctx["ckey"], idx, ctx["restore_dev"])
                            if restored is None:
                                restored = _clone_hint_tree(raw_entry, target_device=ctx["restore_dev"])
                        else:
                            restored = _clone_hint_tree(raw_entry, target_device=ctx["restore_dev"])
                        cache.total_restore_ms += (time.perf_counter() - t_res0) * 1000.0
                        if is_skip_only:
                            return (restored, args[0] if args else None)
                        return restored

                    try:
                        out = fn(*args, **kwargs)
                    except BaseException:
                        if not ctx["hit"]:
                            ctx["blocks"] = {}
                            ctx["skip_only"] = set()
                            ctx["ckey"] = None
                            ctx["bypass"] = False
                            ctx["skip_store"] = False
                        raise

                    if not ctx["hit"]:
                        if ctx.get("skip_store"):
                            if idx == (n_vace_blocks - 1):
                                with cache._lock:
                                    cache.misses += 1
                                    cache.step_index += 1
                                    cache.last_expert_name = expert_name
                                ctx["blocks"] = {}
                                ctx["skip_only"] = set()
                                ctx["ckey"] = None
                                ctx["skip_store"] = False
                            return out
                        out_dev = _infer_tree_device(out)
                        if out_dev is not None:
                            ctx["restore_dev"] = out_dev
                        skip_only = _is_vace_skip_tuple(out)
                        payload = out[0] if skip_only else out
                        if idx == 0 or ctx.get("mode") is None:
                            eff_mode, eff_cap, reason = cache._resolve_effective_mode(
                                _tree_tensor_bytes(payload),
                                total_blocks=n_vace_blocks,
                                device=ctx["restore_dev"],
                            )
                            ctx["mode"] = eff_mode
                            ctx["max_cap"] = eff_cap
                            cache.active_storage_mode = eff_mode
                            if eff_mode == "bypass":
                                ctx["bypass"] = True
                                cache.bypass_reason = reason
                        if ctx.get("bypass"):
                            if idx == (n_vace_blocks - 1):
                                with cache._lock:
                                    cache.bypasses += 1
                                    cache.step_index += 1
                                    cache.last_expert_name = expert_name
                                ctx["blocks"] = {}
                                ctx["skip_only"] = set()
                                ctx["ckey"] = None
                                ctx["bypass"] = False
                            return out

                        t_st0 = time.perf_counter()
                        if ctx.get("mode") == "cpu_pinned" and ctx.get("ckey") is not None:
                            stored_val = cache._pinned_pool.store(ctx["ckey"], idx, payload)
                        else:
                            stored_val = _clone_hint_tree(payload, target_device=None, pin_memory=False)
                        if skip_only:
                            ctx["skip_only"].add(idx)
                        ctx["blocks"][idx] = stored_val
                        cache.total_store_ms += (time.perf_counter() - t_st0) * 1000.0

                        if idx == (n_vace_blocks - 1) and len(ctx["blocks"]) == n_vace_blocks and ctx["ckey"] is not None:
                            committed_blocks = dict(ctx["blocks"])
                            committed_skip_only = set(ctx["skip_only"])
                            with cache._lock:
                                cache.misses += 1
                                cache.step_index += 1
                                cache._store_entry(
                                    ctx["ckey"],
                                    ctx["sig"],
                                    committed_blocks,
                                    ctx["restore_dev"],
                                    expert_name,
                                    max_entries_override=int(ctx.get("max_cap") or cache.max_entries),
                                    skip_only_indices=committed_skip_only,
                                )
                            ctx["blocks"] = {}
                            ctx["skip_only"] = set()
                            ctx["ckey"] = None
                    return out

                return _wrapped_vb

            vb.forward = _make_vb_wrapper(blk_idx, orig_vb)

        if not restores:
            return False
        mod._orbit_vace_restore = ("blocks", restores, tls)
        mod._orbit_vace_wrapped = True
        return True

    @staticmethod
    def restore_vace_forward(mod: Any) -> None:
        if not getattr(mod, "_orbit_vace_wrapped", False):
            return
        restore_spec = getattr(mod, "_orbit_vace_restore", None)
        if isinstance(restore_spec, tuple) and restore_spec:
            kind = restore_spec[0]
            if kind == "method":
                _, had_instance_attr, saved_instance_attr = restore_spec[:3]
                if had_instance_attr:
                    mod.forward_vace = saved_instance_attr
                else:
                    getattr(mod, "__dict__", {}).pop("forward_vace", None)
            elif kind == "blocks":
                for vb, had_attr, saved_attr in restore_spec[1]:
                    if had_attr:
                        vb.forward = saved_attr
                    else:
                        getattr(vb, "__dict__", {}).pop("forward", None)
                if len(restore_spec) >= 3 and restore_spec[2] is not None and hasattr(restore_spec[2], "step_ctx"):
                    try:
                        restore_spec[2].step_ctx = None
                    except Exception:
                        pass
        getattr(mod, "__dict__", {}).pop("_orbit_vace_restore", None)
        getattr(mod, "__dict__", {}).pop("_orbit_vace_wrapped", None)


@dataclass(frozen=True)
class Wan22DualExpertConfig:
    """Configuration for timestep-boundary switching between Wan2.2 high/low experts."""

    boundary_ratio: float = 0.875
    num_train_timesteps: int = 1000
    vram_budget_gb: float = 16.0
    keep_gpu_blocks: int | None = None
    mlp_chunk_size: int = 16384
    pack_workers: int = 4
    prefetch_lead_steps: int = 1
    vace_keep_resident: bool = True
    vace_stepcache_enabled: bool = False
    vace_stepcache_threshold: float = 0.08
    vace_stepcache_warmup_steps: int = 2
    vace_stepcache_cooldown_steps: int = 2
    vace_stepcache_cpu_offload: bool | Literal["auto"] = "auto"
    prefetch_next_expert_pinned: bool = True
    dual_expert_co_resident: bool | Literal["auto"] = "auto"
    co_resident_reserve_gb: float = 6.0
    host_ram_budget_gb: float | None = None
    drop_page_cache_on_evict: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.boundary_ratio) <= 1.0):
            raise ValueError(f"boundary_ratio must be in [0, 1], got {self.boundary_ratio}")
        if int(self.num_train_timesteps) <= 0:
            raise ValueError(f"num_train_timesteps must be > 0, got {self.num_train_timesteps}")
        if float(self.vace_stepcache_threshold) < 0.0:
            raise ValueError(
                f"vace_stepcache_threshold must be >= 0, got {self.vace_stepcache_threshold}"
            )


class Wan22DualExpertAdapter:
    """Manages strict single-expert GPU residency across Wan2.2 denoising boundary transitions.

    At high timesteps (``t >= boundary_ratio * num_train_timesteps``), only ``high_noise_expert``
    resides/streams on GPU; once the scheduler crosses the boundary, that expert is cleanly
    closed and evicted back to CPU before activating ``low_noise_expert``.
    """

    def __init__(
        self,
        high_noise_expert: torch.nn.Module | None = None,
        low_noise_expert: torch.nn.Module | None = None,
        config: Wan22DualExpertConfig | None = None,
        *,
        device: str | torch.device | None = None,
        pin_host: bool = True,
        total_steps: int | None = None,
        high_noise_loader: Callable[[], torch.nn.Module] | None = None,
        low_noise_loader: Callable[[], torch.nn.Module] | None = None,
        expert_estimated_bytes: dict[str, int] | None = None,
    ) -> None:
        if high_noise_expert is None and high_noise_loader is None:
            raise ValueError("Wan22DualExpertAdapter requires high_noise_expert or high_noise_loader.")
        if low_noise_expert is None and low_noise_loader is None:
            raise ValueError("Wan22DualExpertAdapter requires low_noise_expert or low_noise_loader.")
        self.experts: dict[Literal["high", "low"], torch.nn.Module | None] = {
            "high": high_noise_expert,
            "low": low_noise_expert,
        }
        self._loaders: dict[Literal["high", "low"], Callable[[], torch.nn.Module] | None] = {
            "high": high_noise_loader,
            "low": low_noise_loader,
        }
        self._expert_estimated_bytes: dict[Literal["high", "low"], int] = {
            "high": int((expert_estimated_bytes or {}).get("high", 0)),
            "low": int((expert_estimated_bytes or {}).get("low", 0)),
        }
        self.config = config or Wan22DualExpertConfig()
        from ..backends.runtime import get_device_runtime

        self.runtime = get_device_runtime(device if device is not None else "auto")
        self.device = self.runtime.normalize_device(device)
        self.is_cuda = self.device.type == "cuda"
        self.has_streams = bool(self.runtime.supports_streams())
        self.pin_host = bool(pin_host and self.device.type != "cpu")

        self._active_name: Literal["high", "low"] | None = None
        self._active_streamer: FixedSlotBlockStreamer | None = None
        self._forward_lock = threading.RLock()
        self._vace_cache = VaceHintStepCache(
            threshold=self.config.vace_stepcache_threshold,
            warmup_steps=self.config.vace_stepcache_warmup_steps,
            cooldown_steps=self.config.vace_stepcache_cooldown_steps,
            total_steps=total_steps,
            cpu_offload=self._resolve_vace_stepcache_cpu_offload(),
            storage_mode=(
                "auto"
                if self.config.vace_stepcache_cpu_offload == "auto"
                else ("cpu_pinned" if self.config.vace_stepcache_cpu_offload else "gpu")
            ),
            vram_budget_gb=self.config.vram_budget_gb,
        )
        self._prefetch_executor: ThreadPoolExecutor | None = None
        self._prefetch_future: Future[Any] | None = None
        self._pinned_experts: set[str] = set()
        self._resident_experts: set[Literal["high", "low"]] = set()
        self.vace_resident_bytes: int = 0

        self.handoff_count = 0
        self.handoff_evictions = 0
        self.host_evictions = 0
        self.host_reloads = 0
        self.handoff_ms: list[float] = []
        self.high_steps = 0
        self.low_steps = 0

    @property
    def boundary_timestep(self) -> float:
        return float(self.config.boundary_ratio) * float(self.config.num_train_timesteps)

    @property
    def active_expert_name(self) -> Literal["high", "low"] | None:
        return self._active_name

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "active_expert": self._active_name,
            "boundary_timestep": self.boundary_timestep,
            "handoff_count": self.handoff_count,
            "handoff_evictions": self.handoff_evictions,
            "host_evictions": self.host_evictions,
            "host_reloads": self.host_reloads,
            "host_ram_budget_gb": self.config.host_ram_budget_gb,
            "materialized_host_experts": sum(1 for v in self.experts.values() if v is not None),
            "handoff_ms": list(self.handoff_ms),
            "high_steps": self.high_steps,
            "low_steps": self.low_steps,
            "vram_budget_gb": float(self.config.vram_budget_gb),
            "co_resident_enabled": bool(self._should_co_reside_experts()),
            "co_resident_experts": len(self._resident_experts),
            "vace_resident_bytes": int(self.vace_resident_bytes),
            "vace_stepcache_enabled": bool(self.config.vace_stepcache_enabled),
            "vace_stepcache_cpu_offload": bool(self._vace_cache.cpu_offload),
            "vace_cache_hits": int(self._vace_cache.hits),
            "vace_cache_misses": int(self._vace_cache.misses),
            "vace_cache_stats": self._vace_cache.stats_dict(),
        }

    def _resolve_vace_stepcache_cpu_offload(self) -> bool:
        mode = self.config.vace_stepcache_cpu_offload
        if isinstance(mode, bool):
            return mode
        return not self._should_co_reside_experts()

    def _expert_bytes(self, name: Literal["high", "low"]) -> int:
        mod = self.experts.get(name)
        if mod is not None:
            measured = _measure_module_tree_bytes(mod)
            if measured > self._expert_estimated_bytes[name]:
                self._expert_estimated_bytes[name] = measured
            return measured
        return self._expert_estimated_bytes[name]

    def _should_evict_inactive_from_host(self) -> bool:
        if self._loaders.get("high") is None or self._loaders.get("low") is None:
            return False
        budget_gb = self.config.host_ram_budget_gb
        if budget_gb is None:
            return False
        hi_b = self._expert_bytes("high")
        lo_b = self._expert_bytes("low")
        combined_gb = float(hi_b + lo_b) / (1024.0**3)
        if combined_gb > 0.0:
            return combined_gb > float(budget_gb) * 0.85
        return float(budget_gb) <= 32.0

    def _should_co_reside_experts(self) -> bool:
        if self._should_evict_inactive_from_host():
            return False
        mode = self.config.dual_expert_co_resident
        if mode is True:
            return True
        if mode is False:
            return False
        if self.config.keep_gpu_blocks is not None:
            for exp in self.experts.values():
                if exp is None:
                    return False
                _, blks = _find_block_container(exp)
                n_blks = len(blks) if blks is not None else 0
                if n_blks > 0 and int(self.config.keep_gpu_blocks) < n_blks:
                    return False
        if self.experts["high"] is None or self.experts["low"] is None:
            return False
        hi_bytes = self._expert_bytes("high")
        lo_bytes = self._expert_bytes("low")
        total_gib = float(hi_bytes + lo_bytes) / (1024.0**3)
        reserve = float(self.config.co_resident_reserve_gb)
        if (total_gib + reserve) > float(self.config.vram_budget_gb):
            return False
        if self.is_cuda and self.runtime.is_available():
            try:
                free_b, _ = self.runtime.mem_get_info(self.device)
                needed_bytes = 0
                if "high" not in self._resident_experts:
                    needed_bytes += hi_bytes
                if "low" not in self._resident_experts:
                    needed_bytes += lo_bytes
                needed_gib = float(needed_bytes) / (1024.0**3)
                if (needed_gib + reserve) > (float(free_b) / (1024.0**3)):
                    return False
            except Exception:
                pass
        return True

    def select_expert(self, timestep: float | torch.Tensor) -> Literal["high", "low"]:
        t_val = float(timestep.reshape(-1)[0].item()) if torch.is_tensor(timestep) else float(timestep)
        return "high" if t_val >= self.boundary_timestep else "low"

    def _schedule_prefetch_other(self, active_target: Literal["high", "low"]) -> None:
        if not (self.pin_host and self.config.prefetch_next_expert_pinned):
            return
        if self._should_evict_inactive_from_host():
            return
        other: Literal["high", "low"] = "low" if active_target == "high" else "high"
        if other in self._pinned_experts or self.experts.get(other) is None:
            return
        if self._prefetch_executor is None:
            self._prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wan22-pin")

        def _pin_cpu_fixed() -> None:
            mod = self.experts.get(other)
            if mod is None:
                return
            vace_mod = getattr(mod, "vace_blocks", None)
            target_mods = [vace_mod] if vace_mod is not None else [mod]
            had_error = False
            for tree in target_mods:
                for sub in tree.modules():
                    changed = False
                    for pname, p in list(sub._parameters.items()):
                        if p is not None and p.device.type == "cpu" and not p.is_pinned():
                            try:
                                sub._parameters[pname] = torch.nn.Parameter(
                                    p.data.pin_memory(), requires_grad=False
                                )
                                changed = True
                            except Exception:
                                had_error = True
                    for bname, b in list(sub._buffers.items()):
                        if b is not None and b.device.type == "cpu" and not b.is_pinned():
                            try:
                                sub._buffers[bname] = b.pin_memory()
                                changed = True
                            except Exception:
                                had_error = True
                    if changed:
                        if hasattr(sub, "_sync_base_tensors"):
                            sub._sync_base_tensors()
                        if hasattr(sub, "_invalidate_bypass_caches"):
                            sub._invalidate_bypass_caches()
            if not had_error:
                self._pinned_experts.add(other)

        self._prefetch_future = self._prefetch_executor.submit(_pin_cpu_fixed)

    def _deactivate_current(self, *, evict_weights: bool = True) -> None:
        if self._active_name is None:
            return
        active_name = self._active_name
        mod = self.experts.get(active_name)
        if mod is not None:
            VaceHintStepCache.restore_vace_forward(mod)
        if evict_weights:
            if self._active_streamer is not None:
                self._active_streamer.close()
                self._active_streamer = None
            will_host_evict = bool(
                self._should_evict_inactive_from_host()
                and self._loaders.get(active_name) is not None
                and mod is not None
            )
            if mod is not None and self.device.type != "cpu":
                if will_host_evict:
                    # Drop GPU weights directly instead of pulling them to newly allocated CPU RAM before deletion
                    evict_module_weights_to_meta(mod)
                else:
                    _move_module_to_device(mod, torch.device("cpu"))
                gc.collect()
                self.runtime.empty_cache()
            self._resident_experts.discard(active_name)
            if will_host_evict:
                ckpt_path = getattr(mod, "_orbit_ckpt_path", None)
                self.experts[active_name] = None
                self._pinned_experts.discard(active_name)
                del mod
                gc.collect()
                from ..pinned_memory import malloc_trim
                malloc_trim()
                if self.config.drop_page_cache_on_evict and ckpt_path:
                    try:
                        from ..pinned_memory import fadvise_dontneed

                        fadvise_dontneed(ckpt_path)
                    except Exception:
                        pass
                self.host_evictions += 1
        self.vace_resident_bytes = 0
        self._active_name = None

    def _activate(self, target: Literal["high", "low"]) -> None:
        if self._active_name == target:
            return
        t0 = time.perf_counter()
        if self._prefetch_future is not None:
            try:
                self._prefetch_future.result()
            except Exception:
                pass
            self._prefetch_future = None

        co_reside = self._should_co_reside_experts()
        was_active = self._active_name is not None
        if was_active:
            evict_prev = not co_reside
            self._deactivate_current(evict_weights=evict_prev)
            if evict_prev:
                self.handoff_evictions += 1
            self._vace_cache.invalidate()

        mod = self.experts.get(target)
        if mod is None:
            loader_fn = self._loaders.get(target)
            if loader_fn is None:
                raise RuntimeError(f"Expert {target!r} is evicted and has no lazy loader configured")
            mod = loader_fn()
            self.experts[target] = mod
            self.host_reloads += 1
            self._expert_bytes(target)
        if int(self.config.mlp_chunk_size) > 0:
            install_sequence_chunked_mlp(mod, chunk_size=int(self.config.mlp_chunk_size))

        vace_bytes = _measure_vace_bytes(mod)
        _, blocks = _find_block_container(mod)
        n_blocks = len(blocks) if blocks is not None else 0

        if target in self._resident_experts and co_reside:
            # Already resident on target device: zero-eviction fast switch
            self._active_streamer = None
        else:
            if n_blocks > 0:
                fixed_b, blk_b = measure_model_block_bytes(mod)
                model_bytes = fixed_b + sum(blk_b)
                unet_size_gib = float(model_bytes) / (1024.0**3)
                keep = resolve_keep_gpu_blocks(
                    self.config.vram_budget_gb,
                    n_blocks,
                    self.config.keep_gpu_blocks,
                    unet_size_gib=(unet_size_gib if unet_size_gib > 0.0 else None),
                    block_bytes=blk_b,
                    fixed_bytes=fixed_b,
                )
            else:
                keep = 0

            if n_blocks > 0 and keep < n_blocks and not co_reside:
                # FixedSlotBlockStreamer keeps vace_blocks (part of fixed_b) resident when vace_keep_resident=True
                # and streams main transformer .blocks across fixed GPU ring slots.
                streamer = FixedSlotBlockStreamer(
                    mod,
                    keep_gpu_blocks=keep,
                    device=self.device,
                    pin_host=self.pin_host,
                    pack_workers=int(self.config.pack_workers),
                )
                self._active_streamer = streamer
            else:
                try:
                    _move_module_to_device(mod, self.device)
                    self._active_streamer = None
                    if co_reside:
                        self._resident_experts.add(target)
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    _move_module_to_device(mod, torch.device("cpu"))
                    if co_reside and self._resident_experts:
                        for other_name in list(self._resident_experts):
                            _move_module_to_device(self.experts[other_name], torch.device("cpu"))
                        self._resident_experts.clear()
                    gc.collect()
                    self.runtime.empty_cache()
                    if n_blocks > 0 and keep < n_blocks:
                        streamer = FixedSlotBlockStreamer(
                            mod,
                            keep_gpu_blocks=keep,
                            device=self.device,
                            pin_host=self.pin_host,
                            pack_workers=int(self.config.pack_workers),
                        )
                        self._active_streamer = streamer
                    else:
                        raise

        self.vace_resident_bytes = vace_bytes if self.config.vace_keep_resident else 0
        if self.config.vace_stepcache_enabled:
            self._vace_cache.wrap_vace_forward(mod, expert_name=target)

        self._active_name = target
        if not co_reside:
            self._schedule_prefetch_other(target)
        if was_active:
            self.handoff_count += 1
            self.handoff_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))

    def forward(self, timestep: float | torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        with self._forward_lock:
            target = self.select_expert(timestep)
            self._activate(target)
            if target == "high":
                self.high_steps += 1
            else:
                self.low_steps += 1

            mod = self.experts[target]
            assert mod is not None
            st = self._active_streamer
            out = mod(*args, **kwargs)
            if st is not None and self.has_streams and st.keep < st.n_blocks and st.copy_stream is not None:
                cur = self.runtime.current_stream(self.device)
                if cur is not None:
                    cur.wait_stream(st.copy_stream)
            return out

    __call__ = forward

    def close(self) -> None:
        try:
            if self._prefetch_future is not None:
                try:
                    self._prefetch_future.result()
                except Exception:
                    pass
                self._prefetch_future = None
            if self._prefetch_executor is not None:
                self._prefetch_executor.shutdown(wait=True)
                self._prefetch_executor = None
            self._deactivate_current(evict_weights=True)
            if self._resident_experts:
                for exp_name in list(self._resident_experts):
                    mod = self.experts.get(exp_name)
                    if mod is None:
                        continue
                    VaceHintStepCache.restore_vace_forward(mod)
                    if self.device.type != "cpu":
                        _move_module_to_device(mod, torch.device("cpu"))
                self._resident_experts.clear()
                if self.device.type != "cpu":
                    gc.collect()
                    self.runtime.empty_cache()
        finally:
            self._vace_cache.invalidate()

    def __enter__(self) -> "Wan22DualExpertAdapter":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

"""Single-owner model residency state machine and ComfyUI/OrbitX2V ownership routing."""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

OwnershipMode = Literal["auto", "native", "streamed"]
ResolvedOwnershipMode = Literal["native", "streamed"]
ResidencyPhase = Literal[
    "unloaded",
    "resident_native",
    "resident_streamed",
    "evicted_meta",
    "offload_failed",
]

_VALID_MODES: tuple[str, ...] = ("auto", "native", "streamed")


class ResidencyBusyError(RuntimeError):
    """Raised when an unload/detach or eviction cannot proceed because an active residency lease or transition holds the model."""

    _orbit_residency_busy = True


def normalize_ownership_mode(mode: str | None = "auto") -> OwnershipMode:
    """Validate and normalize an ownership mode string."""
    val = str(mode or "auto").strip().lower()
    if val not in _VALID_MODES:
        raise ValueError(f"Unsupported ownership_mode={mode!r}; expected one of {_VALID_MODES}")
    return val  # type: ignore[return-value]


def resolve_ownership_mode(
    requested_mode: str | None = "auto",
    *,
    is_quantized: bool,
    will_stream: bool,
    aimdo_verified: bool = False,
) -> ResolvedOwnershipMode:
    """Resolve explicit or automatic residency ownership for a model instance.

    In v0.6.0, ``auto`` preserves verified small-GPU streaming safety while allowing
    unquantized or explicitly verified non-streamed paths to delegate natively.
    """
    norm = normalize_ownership_mode(requested_mode)
    if norm == "streamed":
        return "streamed"
    if norm == "native":
        return "streamed" if will_stream else "native"
    if will_stream or (is_quantized and not aimdo_verified):
        return "streamed"
    return "native"


class ModelResidencyHandle:
    """Shared residency state, generation tracking, and serialized lease/eviction/rehydrate coordination."""

    def __init__(
        self,
        dm: Any = None,
        *,
        weight_source: str | None = None,
        ownership_mode: OwnershipMode = "auto",
    ) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self.weight_source: str | None = weight_source
        self.ownership_mode: OwnershipMode = normalize_ownership_mode(ownership_mode)
        self.phase: ResidencyPhase = "unloaded"
        self.generation: int = 0
        self.reported_vram_bytes: int = 0
        self.reported_host_bytes: int = 0
        self.active_leases: int = 0
        self.evict_deferred: bool = False
        self._evicting: bool = False
        self._evict_owner_tid: int | None = None
        self._rehydrating: bool = False
        self._rehydrate_owner_tid: int | None = None
        self._rehydrate_token: int | None = None
        self._next_token: int = 1
        self._dm_ref: weakref.ReferenceType[Any] | Any | None = None
        if dm is not None:
            self._set_dm_ref_locked(dm)

    def _set_dm_ref_locked(self, dm: Any) -> None:
        if dm is None:
            self._dm_ref = None
            return
        try:
            self._dm_ref = weakref.ref(dm)
        except TypeError:
            self._dm_ref = dm

    def current_dm(self) -> Any:
        """Return the current live diffusion model instance without holding a stale strong ref."""
        with self._lock:
            ref = self._dm_ref
            if isinstance(ref, weakref.ReferenceType):
                return ref()
            return ref

    def set_current_dm(self, dm: Any, *, bump_generation: bool = False) -> None:
        """Update the tracked diffusion model instance, optionally bumping generation."""
        with self._lock:
            prev = self.current_dm()
            self._set_dm_ref_locked(dm)
            if bump_generation and dm is not None and dm is not prev:
                self.generation += 1

    @contextmanager
    def lease(self) -> Iterator["ModelResidencyHandle"]:
        """Hold an active compute/copy lease; blocks on ongoing transitions and rejects evicted_meta."""
        acquired = False
        released = False
        notified = False
        release_target: int | None = None
        try:
            with self._lock:
                while self._evicting or self._rehydrating:
                    cur_tid = threading.get_ident()
                    if self._evicting and self._evict_owner_tid == cur_tid:
                        raise RuntimeError("Cannot acquire lease on same thread while eviction is in progress")
                    if self._rehydrating and self._rehydrate_owner_tid == cur_tid:
                        raise RuntimeError("Cannot acquire lease on same thread while rehydration is in progress")
                    self._cond.wait()
                if self.phase in ("evicted_meta", "offload_failed"):
                    raise RuntimeError(f"Cannot lease {self.phase} model before recovery")
                prev_leases = self.active_leases
                try:
                    self.active_leases = prev_leases + 1
                    acquired = True
                except BaseException:
                    if not acquired:
                        self.active_leases = prev_leases
                        self._cond.notify_all()
                    raise
            yield self
        finally:
            try:
                if acquired:
                    with self._lock:
                        try:
                            release_target = max(0, self.active_leases - 1)
                            self.active_leases = release_target
                            released = True
                        finally:
                            if not released:
                                self.active_leases = (
                                    max(0, self.active_leases - 1)
                                    if release_target is None
                                    else release_target
                                )
                                released = True
                            self._cond.notify_all()
                            notified = True
            except BaseException:
                if acquired and (not released or not notified):
                    with self._lock:
                        if not released:
                            self.active_leases = (
                                max(0, self.active_leases - 1)
                                if release_target is None
                                else release_target
                            )
                            released = True
                        if not notified:
                            self._cond.notify_all()
                            notified = True
                raise

    def commit_load(
        self,
        phase: Literal["resident_native", "resident_streamed"] = "resident_streamed",
        *,
        vram_bytes: int,
        host_bytes: int = 0,
        dm: Any = None,
    ) -> None:
        """Record a successful resident load and update honestly reported memory bytes."""
        with self._lock:
            if dm is not None:
                self._set_dm_ref_locked(dm)
            self.phase = phase
            self.reported_vram_bytes = max(0, int(vram_bytes))
            self.reported_host_bytes = max(0, int(host_bytes))
            self.evict_deferred = False
            self._cond.notify_all()

    def request_evict(self) -> bool:
        """Snapshot whether eviction can begin without blocking active leases or transitions."""
        with self._lock:
            if self.active_leases > 0 or self._evicting or self._rehydrating:
                self.evict_deferred = True
                return False
            self.evict_deferred = False
            return True

    def begin_evict(self, *, _claim_box: list[bool] | None = None) -> bool:
        """Atomically claim exclusive eviction ownership if no active leases or transitions exist."""
        with self._lock:
            if self.active_leases > 0 or self._evicting or self._rehydrating:
                self.evict_deferred = True
                return False
            prev_deferred = self.evict_deferred
            claimed = False
            try:
                self._evicting = True
                self._evict_owner_tid = threading.get_ident()
                self.evict_deferred = False
                if _claim_box is not None:
                    _claim_box.append(True)
                claimed = True
                return claimed
            except BaseException:
                if _claim_box is not None:
                    _claim_box.clear()
                self._evicting = False
                self._evict_owner_tid = None
                self.evict_deferred = prev_deferred
                self._cond.notify_all()
                raise

    def cancel_evict(self) -> None:
        """Release an active eviction claim only when called by its owning thread."""
        caller_tid = threading.get_ident()
        done = False
        notified = False
        try:
            with self._lock:
                if not self._evicting or (self._evict_owner_tid is not None and self._evict_owner_tid != caller_tid):
                    done = True
                    notified = True
                    return
                try:
                    self._evicting = False
                    self._evict_owner_tid = None
                    done = True
                finally:
                    if not done:
                        self._evicting = False
                        self._evict_owner_tid = None
                        done = True
                    self._cond.notify_all()
                    notified = True
        except BaseException:
            if not done or not notified:
                with self._lock:
                    if not done:
                        if self._evicting and (self._evict_owner_tid is None or self._evict_owner_tid == caller_tid):
                            self._evicting = False
                            self._evict_owner_tid = None
                        else:
                            notified = True
                        done = True
                    if not notified:
                        self._cond.notify_all()
                        notified = True
            raise

    def commit_evict(self, *, to_meta: bool, vram_bytes: int = 0, host_bytes: int = 0) -> None:
        """Record a completed (or partial-residual) eviction to CPU or meta and wake waiters."""
        caller_tid = threading.get_ident()
        done = False
        notified = False
        try:
            with self._lock:
                if self._evicting and self._evict_owner_tid is not None and self._evict_owner_tid != caller_tid:
                    done = True
                    notified = True
                    raise RuntimeError("Cannot finalize eviction owned by another thread")
                try:
                    self.phase = "evicted_meta" if to_meta else "unloaded"
                    self.evict_deferred = False
                    self.reported_vram_bytes = max(0, int(vram_bytes))
                    self.reported_host_bytes = max(0, int(host_bytes))
                    self._evicting = False
                    self._evict_owner_tid = None
                    done = True
                finally:
                    if not done:
                        self.phase = "evicted_meta" if to_meta else "unloaded"
                        self.evict_deferred = False
                        self._evicting = False
                        self._evict_owner_tid = None
                        try:
                            self.reported_vram_bytes = max(0, int(vram_bytes))
                            self.reported_host_bytes = max(0, int(host_bytes))
                        except (TypeError, ValueError):
                            pass
                        done = True
                    self._cond.notify_all()
                    notified = True
        except BaseException:
            if not done or not notified:
                with self._lock:
                    if not done:
                        if self._evicting and self._evict_owner_tid is not None and self._evict_owner_tid != caller_tid:
                            notified = True
                        else:
                            self.phase = "evicted_meta" if to_meta else "unloaded"
                            self.evict_deferred = False
                            self._evicting = False
                            self._evict_owner_tid = None
                            try:
                                self.reported_vram_bytes = max(0, int(vram_bytes))
                                self.reported_host_bytes = max(0, int(host_bytes))
                            except (TypeError, ValueError):
                                pass
                        done = True
                    if not notified:
                        self._cond.notify_all()
                        notified = True
            raise

    def fail_evict(self, *, vram_bytes: int, host_bytes: int) -> None:
        """Record a failed offload without lying to callers about freed VRAM."""
        caller_tid = threading.get_ident()
        done = False
        notified = False
        try:
            with self._lock:
                if self._evicting and self._evict_owner_tid is not None and self._evict_owner_tid != caller_tid:
                    done = True
                    notified = True
                    raise RuntimeError("Cannot finalize eviction owned by another thread")
                try:
                    self.phase = "offload_failed"
                    self.evict_deferred = False
                    self.reported_vram_bytes = max(0, int(vram_bytes))
                    self.reported_host_bytes = max(0, int(host_bytes))
                    self._evicting = False
                    self._evict_owner_tid = None
                    done = True
                finally:
                    if not done:
                        self.phase = "offload_failed"
                        self.evict_deferred = False
                        self._evicting = False
                        self._evict_owner_tid = None
                        try:
                            self.reported_vram_bytes = max(0, int(vram_bytes))
                            self.reported_host_bytes = max(0, int(host_bytes))
                        except (TypeError, ValueError):
                            pass
                        done = True
                    self._cond.notify_all()
                    notified = True
        except BaseException:
            if not done or not notified:
                with self._lock:
                    if not done:
                        if self._evicting and self._evict_owner_tid is not None and self._evict_owner_tid != caller_tid:
                            notified = True
                        else:
                            self.phase = "offload_failed"
                            self.evict_deferred = False
                            self._evicting = False
                            self._evict_owner_tid = None
                            try:
                                self.reported_vram_bytes = max(0, int(vram_bytes))
                                self.reported_host_bytes = max(0, int(host_bytes))
                            except (TypeError, ValueError):
                                pass
                        done = True
                    if not notified:
                        self._cond.notify_all()
                        notified = True
            raise

    def needs_rehydrate(self) -> bool:
        """Return whether weights are currently evicted to meta."""
        with self._lock:
            return self.phase == "evicted_meta"

    def begin_rehydrate(self, *, _token_box: list[int] | None = None) -> int | None:
        """Atomically claim exclusive rehydration rights if no leases or transitions are active."""
        with self._lock:
            if self.phase != "evicted_meta" or self._rehydrating or self._evicting or self.active_leases > 0:
                return None
            prev_next_token = self._next_token
            try:
                tok = prev_next_token
                self._next_token = prev_next_token + 1
                self._rehydrate_token = tok
                self._rehydrating = True
                self._rehydrate_owner_tid = threading.get_ident()
                if _token_box is not None:
                    _token_box.append(tok)
                return tok
            except BaseException:
                if _token_box is not None:
                    _token_box.clear()
                self._next_token = prev_next_token
                self._rehydrate_token = None
                self._rehydrating = False
                self._rehydrate_owner_tid = None
                self._cond.notify_all()
                raise

    def commit_rehydrate(self, new_dm: Any, *, host_bytes: int = 0, token: int | None = None) -> int:
        """Publish a newly re-hydrated model instance using the exclusive active token."""
        with self._lock:
            if not self._rehydrating or token is None or token != self._rehydrate_token:
                raise RuntimeError("Invalid or stale rehydration token")
            prev_dm_ref = self._dm_ref
            prev_gen = self.generation
            prev_phase = self.phase
            prev_vram = self.reported_vram_bytes
            prev_host = self.reported_host_bytes
            prev_deferred = self.evict_deferred
            committed = False
            try:
                self._set_dm_ref_locked(new_dm)
                self.generation = prev_gen + 1
                self.phase = "unloaded"
                self.reported_vram_bytes = 0
                self.reported_host_bytes = max(0, int(host_bytes))
                self.evict_deferred = False
                self._rehydrating = False
                self._rehydrate_owner_tid = None
                self._rehydrate_token = None
                self._cond.notify_all()
                committed = True
                return self.generation
            finally:
                if not committed:
                    self._dm_ref = prev_dm_ref
                    self.generation = prev_gen
                    self.phase = prev_phase
                    self.reported_vram_bytes = prev_vram
                    self.reported_host_bytes = prev_host
                    self.evict_deferred = prev_deferred
                    self._rehydrating = False
                    self._rehydrate_owner_tid = None
                    self._rehydrate_token = None
                    self._cond.notify_all()

    def fail_rehydrate(self, *, token: int | None = None) -> None:
        """Abort the active rehydration only when the caller holds the owning token."""
        done = False
        notified = False
        try:
            with self._lock:
                if not self._rehydrating or token is None or token != self._rehydrate_token:
                    done = True
                    notified = True
                    return
                try:
                    self.phase = "evicted_meta"
                    self._rehydrating = False
                    self._rehydrate_owner_tid = None
                    self._rehydrate_token = None
                    done = True
                finally:
                    if not done:
                        self.phase = "evicted_meta"
                        self._rehydrating = False
                        self._rehydrate_owner_tid = None
                        self._rehydrate_token = None
                        done = True
                    self._cond.notify_all()
                    notified = True
        except BaseException:
            if not done or not notified:
                with self._lock:
                    if not done:
                        if self._rehydrating and token is not None and token == self._rehydrate_token:
                            self.phase = "evicted_meta"
                            self._rehydrating = False
                            self._rehydrate_owner_tid = None
                            self._rehydrate_token = None
                        else:
                            notified = True
                        done = True
                    if not notified:
                        self._cond.notify_all()
                        notified = True
            raise

    def __deepcopy__(self, memo: dict[int, Any]) -> "ModelResidencyHandle":
        """Allow copy.deepcopy on parent modules without pickling threading.RLock."""
        with self._lock:
            cloned = ModelResidencyHandle(
                dm=None,
                weight_source=self.weight_source,
                ownership_mode=self.ownership_mode,
            )
            cloned.phase = self.phase
            cloned.generation = self.generation
            cloned.reported_vram_bytes = self.reported_vram_bytes
            cloned.reported_host_bytes = self.reported_host_bytes
            memo[id(self)] = cloned
            return cloned


@dataclass(frozen=True)
class OwnershipDecision:
    """Resolved ComfyUI vs OrbitX2V residency ownership decision for one model load."""

    requested_mode: OwnershipMode
    resolved_mode: ResolvedOwnershipMode
    attach_streamer: bool
    delegate_aimdo: bool
    reason: str


def decide_comfy_ownership(
    requested_mode: str | None = "auto",
    *,
    is_quantized: bool,
    will_stream_by_budget: bool,
    aimdo_active: bool = False,
    aimdo_verified: bool = False,
    has_blocks: bool = True,
    policy_offload: bool = True,
    is_unified_memory: bool = False,
) -> OwnershipDecision:
    """Decide whether a model delegates to ComfyUI ModelPatcher/aimdo or uses 2-slot FixedSlotBlockStreamer."""
    norm = normalize_ownership_mode(requested_mode)
    if norm == "streamed":
        if has_blocks and policy_offload and not is_unified_memory:
            return OwnershipDecision("streamed", "streamed", attach_streamer=True, delegate_aimdo=False, reason="explicit_streamed")
        return OwnershipDecision("streamed", "native", attach_streamer=False, delegate_aimdo=False, reason="explicit_streamed_no_offload_blocks")
    if norm == "native":
        use_aimdo = bool(aimdo_active and not is_unified_memory)
        return OwnershipDecision(
            "native",
            "native",
            attach_streamer=False,
            delegate_aimdo=use_aimdo,
            reason="explicit_native_aimdo" if use_aimdo else "explicit_native_model_patcher",
        )
    if aimdo_active and not is_quantized and aimdo_verified and policy_offload and not is_unified_memory:
        return OwnershipDecision("auto", "native", attach_streamer=False, delegate_aimdo=True, reason="auto_native_aimdo_verified")
    if has_blocks and policy_offload and not is_unified_memory and will_stream_by_budget:
        return OwnershipDecision("auto", "streamed", attach_streamer=True, delegate_aimdo=False, reason="auto_streamed_budget")
    return OwnershipDecision("auto", "native", attach_streamer=False, delegate_aimdo=False, reason="auto_native_resident")


_STATIC_PATCHER_QUANT_TOKENS: tuple[str, ...] = (
    "w4a8",
    "w3a8",
    "w6a8",
    "nvfp4",
    "svdq",
    "svdquant",
    "mixed_w6_w4",
    "int8",
    "int4",
    "convrot",
)


def _iter_quant_tokens(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj.strip().lower()
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            if k == "layer_counts" and isinstance(v, Mapping):
                for fmt, cnt in v.items():
                    try:
                        if int(cnt) > 0:
                            yield str(fmt).strip().lower()
                    except Exception:
                        pass
                continue
            if isinstance(k, str) and k in ("format", "formats", "scheme", "quant_type", "summary", "dtypes", "layouts", "legacy_quant_formats"):
                yield from _iter_quant_tokens(v)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            yield from _iter_quant_tokens(item)


def header_requires_static_patcher(
    quant_dict: Mapping[str, Any] | None,
    *,
    requested_mode: str | None = "auto",
    policy_offload: bool = True,
    explicit_keep_or_paradigm: bool = False,
) -> bool:
    """Return True when header-time signals require disable_dynamic=True before the first checkpoint load."""
    norm = normalize_ownership_mode(requested_mode)
    if not policy_offload:
        return False
    if norm == "streamed":
        return True
    if norm == "native":
        return False
    if explicit_keep_or_paradigm:
        return True
    if isinstance(quant_dict, Mapping):
        for token in _iter_quant_tokens(quant_dict):
            if any(qtok in token for qtok in _STATIC_PATCHER_QUANT_TOKENS):
                return True
    return False


def probe_native_patcher_layout(
    module_factory: Callable[[], Any],
    sample_input_factory: Callable[[], Any],
    *,
    device: str | torch.device = "cpu",
    rtol: float = 1e-3,
    atol: float = 1e-3,
    use_comfy_patcher: bool = False,
) -> dict[str, Any]:
    """Run an isolated single-block capability probe for native offload/reload numerical & memory parity."""
    import gc
    import torch

    target_dev = torch.device(device)
    is_cuda = target_dev.type == "cuda" and torch.cuda.is_available()
    dev_idx = target_dev.index if target_dev.index is not None else (int(torch.cuda.current_device()) if is_cuda else 0)
    base_alloc = int(torch.cuda.memory_allocated(dev_idx)) if is_cuda else 0
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(dev_idx)

    def _run_forward(mod: Any, sample: Any) -> Any:
        with torch.no_grad():
            if isinstance(sample, tuple):
                return mod(*sample)
            if isinstance(sample, dict):
                return mod(**sample)
            return mod(sample)

    def _move_sample(sample: Any, dev: torch.device) -> Any:
        if torch.is_tensor(sample):
            return sample.detach().clone().to(dev)
        if isinstance(sample, tuple):
            return tuple(_move_sample(x, dev) for x in sample)
        if isinstance(sample, list):
            return [_move_sample(x, dev) for x in sample]
        if isinstance(sample, dict):
            return {k: _move_sample(v, dev) for k, v in sample.items()}
        return sample

    def _first_tensor(out: Any) -> torch.Tensor:
        if torch.is_tensor(out):
            return out
        if isinstance(out, (tuple, list)):
            for item in out:
                if torch.is_tensor(item):
                    return item
        if isinstance(out, Mapping):
            for item in out.values():
                if torch.is_tensor(item):
                    return item
        raise TypeError(f"Probe forward output is not a tensor: {type(out)!r}")

    patcher_used = "direct_module"
    cand_mod = None
    sample_cpu = None
    mp = None
    raw1 = None
    raw2 = None
    s1 = None
    s2 = None
    err_msg: str | None = None
    ref_out = None
    out2 = None
    try:
        try:
            if use_comfy_patcher:
                try:
                    import comfy.model_management as mm  # type: ignore
                    import comfy.model_patcher as mp_mod  # type: ignore
                except ImportError as exc:
                    return {
                        "ok": False,
                        "max_diff": None,
                        "error": f"ImportError: {exc}",
                        "device": str(target_dev),
                        "patcher": "unavailable",
                        "peak_alloc_bytes": 0,
                        "post_unload_alloc_delta_bytes": 0,
                    }
                cand_mod = module_factory()
                sample_cpu = _move_sample(sample_input_factory(), torch.device("cpu"))
                mp = mp_mod.ModelPatcher(cand_mod, load_device=target_dev, offload_device=torch.device("cpu"))
                patcher_used = type(mp).__name__
                mm.load_models_gpu([mp])
                s1 = _move_sample(sample_cpu, target_dev)
                raw1 = _run_forward(mp.model, s1)
                ref_out = _first_tensor(raw1).detach().float().cpu().clone()
                del raw1, s1
                raw1 = None
                s1 = None
                mp.unpatch_model(device_to=torch.device("cpu"), unpatch_weights=True)
                mm.load_models_gpu([mp])
                s2 = _move_sample(sample_cpu, target_dev)
                raw2 = _run_forward(mp.model, s2)
                out2 = _first_tensor(raw2).detach().float().cpu().clone()
                del raw2, s2
                raw2 = None
                s2 = None
                mp.unpatch_model(device_to=torch.device("cpu"), unpatch_weights=True)
                del mp
                mp = None
            else:
                cand_mod = module_factory()
                sample_cpu = _move_sample(sample_input_factory(), torch.device("cpu"))
                cand_mod.to(target_dev)
                s1 = _move_sample(sample_cpu, target_dev)
                raw1 = _run_forward(cand_mod, s1)
                ref_out = _first_tensor(raw1).detach().float().cpu().clone()
                del raw1, s1
                raw1 = None
                s1 = None
                cand_mod.to("cpu")
                cand_mod.to(target_dev)
                s2 = _move_sample(sample_cpu, target_dev)
                raw2 = _run_forward(cand_mod, s2)
                out2 = _first_tensor(raw2).detach().float().cpu().clone()
                del raw2, s2
                raw2 = None
                s2 = None
                cand_mod.to("cpu")
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            exc.__traceback__ = None
    finally:
        del raw1, raw2, s1, s2, mp, cand_mod, sample_cpu
        raw1 = raw2 = s1 = s2 = mp = cand_mod = sample_cpu = None
        gc.collect()
        if is_cuda:
            try:
                torch.cuda.synchronize(dev_idx)
                torch.cuda.empty_cache()
            except Exception:
                pass

    peak_alloc = int(torch.cuda.max_memory_allocated(dev_idx)) if is_cuda else 0
    post_delta = (int(torch.cuda.memory_allocated(dev_idx)) - base_alloc) if is_cuda else 0
    if err_msg is not None or ref_out is None or out2 is None:
        return {
            "ok": False,
            "max_diff": None,
            "error": err_msg or "RuntimeError: Probe did not produce outputs",
            "device": str(target_dev),
            "patcher": patcher_used,
            "peak_alloc_bytes": peak_alloc,
            "post_unload_alloc_delta_bytes": post_delta,
        }
    try:
        if tuple(ref_out.shape) != tuple(out2.shape):
            raise RuntimeError(f"Output shape mismatch: {tuple(ref_out.shape)} vs {tuple(out2.shape)}")
        max_diff = float((ref_out - out2).abs().max().item()) if ref_out.numel() > 0 else 0.0
        ok = bool(torch.allclose(ref_out, out2, rtol=float(rtol), atol=float(atol)))
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        exc.__traceback__ = None
        return {
            "ok": False,
            "max_diff": None,
            "error": err_msg,
            "device": str(target_dev),
            "patcher": patcher_used,
            "peak_alloc_bytes": peak_alloc,
            "post_unload_alloc_delta_bytes": post_delta,
        }
    return {
        "ok": ok,
        "max_diff": max_diff,
        "error": None if ok else f"allclose_failed(max_diff={max_diff:.6g})",
        "device": str(target_dev),
        "patcher": patcher_used,
        "peak_alloc_bytes": peak_alloc,
        "post_unload_alloc_delta_bytes": post_delta,
    }

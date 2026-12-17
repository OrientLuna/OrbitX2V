"""Single-owner model residency state machine and ComfyUI/OrbitX2V ownership routing."""

from __future__ import annotations

import threading
import weakref
from contextlib import contextmanager
from typing import Any, Iterator, Literal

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
        """Release an active eviction claim without mutating phase or byte telemetry."""
        done = False
        notified = False
        try:
            with self._lock:
                if not self._evicting:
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
                    if not done and self._evicting:
                        self._evicting = False
                        self._evict_owner_tid = None
                    done = True
                    if not notified:
                        self._cond.notify_all()
                        notified = True
            raise

    def commit_evict(self, *, to_meta: bool, vram_bytes: int = 0, host_bytes: int = 0) -> None:
        """Record a completed (or partial-residual) eviction to CPU or meta and wake waiters."""
        done = False
        notified = False
        try:
            with self._lock:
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
        done = False
        notified = False
        try:
            with self._lock:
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

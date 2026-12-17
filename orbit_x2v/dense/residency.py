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
    """Shared residency state, generation tracking, and lease/eviction coordination across clones."""

    def __init__(
        self,
        dm: Any = None,
        *,
        weight_source: str | None = None,
        ownership_mode: OwnershipMode = "auto",
    ) -> None:
        self._lock = threading.RLock()
        self.weight_source: str | None = weight_source
        self.ownership_mode: OwnershipMode = normalize_ownership_mode(ownership_mode)
        self.phase: ResidencyPhase = "unloaded"
        self.generation: int = 0
        self.reported_vram_bytes: int = 0
        self.reported_host_bytes: int = 0
        self.active_leases: int = 0
        self.evict_deferred: bool = False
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
        """Hold an active compute/copy lease so concurrent unload defers eviction safely."""
        with self._lock:
            self.active_leases += 1
        try:
            yield self
        finally:
            with self._lock:
                self.active_leases = max(0, self.active_leases - 1)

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

    def request_evict(self) -> bool:
        """Request eviction permission; defers when active compute/copy leases remain."""
        with self._lock:
            if self.active_leases > 0:
                self.evict_deferred = True
                return False
            self.evict_deferred = False
            return True

    def commit_evict(self, *, to_meta: bool, host_bytes: int = 0) -> None:
        """Record a completed unload/eviction to CPU or meta."""
        with self._lock:
            self.phase = "evicted_meta" if to_meta else "unloaded"
            self.reported_vram_bytes = 0
            self.reported_host_bytes = max(0, int(host_bytes))
            self.evict_deferred = False

    def fail_evict(self, *, vram_bytes: int, host_bytes: int) -> None:
        """Record a failed offload without lying to callers about freed VRAM."""
        with self._lock:
            self.phase = "offload_failed"
            self.reported_vram_bytes = max(0, int(vram_bytes))
            self.reported_host_bytes = max(0, int(host_bytes))

    def begin_rehydrate(self) -> bool:
        """Return whether a fresh disk re-hydration is needed for the current phase."""
        with self._lock:
            return self.phase == "evicted_meta"

    def commit_rehydrate(self, new_dm: Any, *, host_bytes: int = 0) -> int:
        """Publish a newly re-hydrated model instance, bump generation, and return generation."""
        with self._lock:
            self._set_dm_ref_locked(new_dm)
            self.generation += 1
            self.phase = "unloaded"
            self.reported_vram_bytes = 0
            self.reported_host_bytes = max(0, int(host_bytes))
            self.evict_deferred = False
            return self.generation

    def fail_rehydrate(self) -> None:
        """Leave residency cleanly retryable in evicted_meta when re-hydration fails."""
        with self._lock:
            self.phase = "evicted_meta"
            self.reported_vram_bytes = 0
            self.reported_host_bytes = 0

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

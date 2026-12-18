"""First-Block Residual DiT Step-Cache for Dense MiniMax-H3 (in-place _mod_gate safe)."""

from __future__ import annotations

import hashlib
import struct
import sys
import threading
import time
import types
import weakref
from dataclasses import dataclass
from typing import Any

import torch

from .block_protocol import BlockSequenceProtocol, find_block_containers, resolve_block_sequence_adapter


_SM_C1 = -7046029254386353131
_SM_C2 = -4658895280553007687
_SM_C3 = -7723592293110705685


def _normalize_1d_unit_stride(c: torch.Tensor) -> torch.Tensor:
    c = c.contiguous().reshape(-1)
    if c.numel() > 0 and c.stride(-1) != 1:
        c = c.clone(memory_format=torch.contiguous_format).reshape(-1)
    return c


def _iter_bounded_chunks(t: torch.Tensor, max_elems: int = 65536):
    """Yield 1-D unit-stride tensor slices of at most `max_elems` without copying whole non-contiguous tensors."""
    n = int(t.numel())
    if n == 0:
        return
    if t.is_contiguous() and (t.ndim == 0 or t.stride(-1) == 1):
        flat = t.view(-1)
        for off in range(0, n, max_elems):
            yield flat[off : off + max_elems]
        return
    if n <= max_elems:
        yield _normalize_1d_unit_stride(t)
        return
    for d, sz in enumerate(t.shape):
        if sz > 1:
            sub = n // sz
            if sub <= max_elems:
                step = max(1, max_elems // sub)
                for i in range(0, sz, step):
                    yield _normalize_1d_unit_stride(t.narrow(d, i, min(step, sz - i)))
            else:
                for i in range(sz):
                    yield from _iter_bounded_chunks(t.select(d, i), max_elems)
            return


def _update_cpu_tensor_blake2b(hasher: "hashlib._Hash", idx: int, t: torch.Tensor) -> None:
    """Hash raw element bytes of a CPU inference tensor in bounded chunks with zero whole-tensor copies."""
    with torch.no_grad():
        hasher.update(struct.pack("<I", idx))
        hasher.update(f"{t.dtype}:{tuple(t.shape)}".encode("ascii"))
        for chunk in _iter_bounded_chunks(t):
            if chunk.is_complex():
                chunk = torch.view_as_real(chunk).reshape(-1)
            raw = chunk.view(torch.uint8)
            hasher.update(memoryview(raw.numpy()))


def _to_i64(val: int) -> int:
    val &= 0xFFFFFFFFFFFFFFFF
    return val - 0x10000000000000000 if val >= 0x8000000000000000 else val


def _accum_splitmix(
    h1: torch.Tensor,
    h2: torch.Tensor,
    vals: torch.Tensor,
    off: int,
    idx_mix_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    m = int(vals.numel())
    if m == 0:
        return h1, h2, off
    pos = torch.arange(off + 1, off + m + 1, device=vals.device, dtype=torch.int64)
    mix1 = torch.bitwise_xor(vals, pos * _SM_C1 + idx_mix_t) * _SM_C2
    mix1 = torch.bitwise_xor(mix1, torch.bitwise_right_shift(mix1, 30))
    h1 = h1 + mix1.sum(dtype=torch.int64)
    mix2 = torch.bitwise_xor((vals + pos) * _SM_C3, pos * _SM_C1 - idx_mix_t)
    h2 = h2 + mix2.sum(dtype=torch.int64)
    return h1, h2, off + m


def _inference_device_bit_fingerprint(t: torch.Tensor, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a pair of 64-bit SplitMix integer bit-fingerprints on the tensor's own device in bounded chunks."""
    with torch.no_grad():
        dev = t.device
        h1 = torch.zeros((), dtype=torch.int64, device=dev)
        h2 = torch.zeros((), dtype=torch.int64, device=dev)
        off = 0
        idx_mix = _to_i64(idx * _SM_C1)
        idx_mix_t = torch.tensor(idx_mix, dtype=torch.int64, device=dev)

        # Fast zero-copy path for contiguous non-complex CUDA tensors: hash packed 64-bit words in 16 MiB chunks.
        if dev.type == "cuda" and t.is_contiguous() and (t.ndim == 0 or t.stride(-1) == 1) and not t.is_complex():
            raw_u8 = t.reshape(-1).view(torch.uint8)
            if raw_u8.data_ptr() % 8 == 0:
                n_bytes = int(raw_u8.numel())
                n_words = n_bytes // 8
                if n_words > 0:
                    words = raw_u8[: n_words * 8].view(torch.int64)
                    max_words = 2_097_152
                    for w_off in range(0, n_words, max_words):
                        chunk_w = words[w_off : w_off + max_words]
                        h1, h2, off = _accum_splitmix(h1, h2, chunk_w, off, idx_mix_t)
                rem = n_bytes % 8
                if rem > 0:
                    tail_vals = raw_u8[n_words * 8 :].to(torch.int64)
                    h1, h2, off = _accum_splitmix(h1, h2, tail_vals, off, idx_mix_t)
                return h1, h2

        for chunk in _iter_bounded_chunks(t):
            if chunk.is_complex():
                chunk = torch.view_as_real(chunk).reshape(-1)
            es = chunk.element_size()
            if es == 1:
                vals = chunk.view(torch.uint8).to(torch.int64)
            elif es == 2:
                vals = torch.bitwise_and(chunk.view(torch.int16).to(torch.int64), 0xFFFF)
            elif es == 4:
                vals = torch.bitwise_and(chunk.view(torch.int32).to(torch.int64), 0xFFFFFFFF)
            else:
                vals = chunk.view(torch.int64)
            h1, h2, off = _accum_splitmix(h1, h2, vals, off, idx_mix_t)
        return h1, h2


def _safe_version(t: Any) -> int:
    if t is None:
        return 0
    is_inf = getattr(t, "is_inference", None)
    if callable(is_inf) and is_inf():
        return 0
    try:
        return int(getattr(t, "_version", 0))
    except RuntimeError:
        return 0


_COMFY_MP_EPOCH_PATCHED_IDS: set[int] = set()


def _ensure_comfy_hook_epoch_bump() -> None:
    """Idempotently bump dm._orbit_weight_epoch across all ModelPatcher siblings/clones without holding refs."""
    mod = sys.modules.get("comfy.model_patcher")
    if mod is None:
        return
    cls = getattr(mod, "ModelPatcher", None)
    if cls is None or id(cls) in _COMFY_MP_EPOCH_PATCHED_IDS:
        return

    for attr_name in ("patch_hooks", "unpatch_hooks"):
        orig_fn = getattr(cls, attr_name, None)
        if not callable(orig_fn) or getattr(orig_fn, "_orbit_cls_epoch_wrapped", False):
            continue

        def _make_cls_wrapper(_attr: str, _fn: Any):
            def _orbit_cls_hook_wrapper(self_mp: Any, *args: Any, **kwargs: Any):
                had_backup = bool(getattr(self_mp, "hook_backup", None))
                try:
                    return _fn(self_mp, *args, **kwargs)
                finally:
                    has_backup = bool(getattr(self_mp, "hook_backup", None))
                    noop = (_attr == "unpatch_hooks" and not had_backup and not has_backup) or (
                        _attr == "patch_hooks"
                        and (kwargs.get("hooks", args[0] if len(args) > 0 else None) is None)
                        and not had_backup
                        and not has_backup
                    )
                    if not noop:
                        dm_obj = getattr(getattr(self_mp, "model", None), "diffusion_model", None)
                        if dm_obj is not None and hasattr(dm_obj, "_orbit_weight_epoch"):
                            dm_obj._orbit_weight_epoch = int(getattr(dm_obj, "_orbit_weight_epoch", 0)) + 1

            _orbit_cls_hook_wrapper._orbit_cls_epoch_wrapped = True
            return _orbit_cls_hook_wrapper

        setattr(cls, attr_name, _make_cls_wrapper(attr_name, orig_fn))

    _COMFY_MP_EPOCH_PATCHED_IDS.add(id(cls))


@dataclass
class StepCacheStats:
    steps_total: int = 0
    steps_cached: int = 0
    skip_hits: int = 0
    skip_misses: int = 0
    audio_veto_misses: int = 0
    streamed_blocks: int = 0
    streamed_blocks_suppressed: int = 0
    h2d_bytes_committed: int = 0
    h2d_bytes_suppressed: int = 0
    miss_sync_ms: float = 0.0
    fallback_reason: str = "none"
    perf_line: str = ""

    @property
    def skip_rate(self) -> float:
        return (self.steps_cached / self.steps_total) if self.steps_total > 0 else 0.0


class DenseStepCache:
    """First-block residual DiT step cache with explicit `_mod_gate` in-place anti-aliasing clone.

    Optional `mode="liteca_experimental"` adapts AdaLN low-rank gate basis projection and
    regularized Test-Time Correction (TTC) ideas from `samynhn/LiteCa` (arXiv:2612.06318,
    Apache-2.0) while preserving `mode="residual_k0"` as the unchanged default.
    Optional `mode="taylorseer_r1"` adds non-uniform sigma-coordinate damped first-order
    residual extrapolation (`history_from_full_steps_only=True`) with independent video
    and audio damping while preserving `mode="residual_k0"` as the unchanged default.
    """

    def __init__(
        self,
        model_patcher: Any,
        *,
        thresh: float = 0.08,
        warmup_steps: int = 4,
        tail_steps: int = 3,
        max_consecutive_skips: int = 2,
        total_steps: int | None = None,
        mode: str = "residual_k0",
        video_rank: int = 1,
        audio_rank: int = 0,
        ttc: bool = True,
        ridge_lambda: float = 1e-3,
        offload_cache_to_cpu: bool | None = None,
        video_damping: float = 0.5,
        audio_damping: float = 0.25,
        audio_thresh: float | None = None,
        audio_denom_floor: float = 1e-3,
        distilled_min_steps_guard: int = 8,
        auto_distilled_guard: bool = False,
    ) -> None:
        self.dm = model_patcher.model.diffusion_model if hasattr(model_patcher, "model") else model_patcher
        self._adapter: BlockSequenceProtocol = resolve_block_sequence_adapter(self.dm)
        if self._adapter.block_count() <= 0:
            raise ValueError(f"DenseStepCache requires non-empty transformer blocks on {type(self.dm).__name__}")

        if mode not in ("residual_k0", "liteca_experimental", "taylorseer_r1"):
            raise ValueError(
                f"Unsupported DenseStepCache mode {mode!r}; expected 'residual_k0', 'liteca_experimental', or 'taylorseer_r1'"
            )
        if float(ridge_lambda) <= 0.0:
            raise ValueError(f"ridge_lambda must be > 0, got {ridge_lambda}")

        self.thresh = float(thresh)
        self.warmup_steps = max(1, int(warmup_steps))
        self.tail_steps = max(0, int(tail_steps))
        self.max_consecutive_skips = max(0, int(max_consecutive_skips))
        self.default_total_steps = int(total_steps) if total_steps is not None else None
        self.mode = str(mode)
        self.video_rank = max(0, int(video_rank))
        self.audio_rank = max(0, int(audio_rank))
        self.ttc = bool(ttc)
        self.ridge_lambda = float(ridge_lambda)
        self.offload_cache_to_cpu = None if offload_cache_to_cpu is None else bool(offload_cache_to_cpu)
        self.video_damping = float(video_damping)
        self.audio_damping = float(audio_damping)
        self.audio_thresh = None if audio_thresh is None else float(audio_thresh)
        self.audio_denom_floor = max(1e-6, float(audio_denom_floor))
        self.distilled_min_steps_guard = max(0, int(distilled_min_steps_guard))
        self.auto_distilled_guard = bool(auto_distilled_guard)
        self._run_t0: float | None = None
        self._last_device: torch.device | None = None
        self._perf_emitted: bool = False

        model_obj = getattr(model_patcher, "model", None)
        try:
            self._model_ref = weakref.ref(model_obj) if model_obj is not None else None
        except TypeError:
            self._model_ref = None
        try:
            self._mp_ref = weakref.ref(model_patcher) if model_patcher is not None and model_patcher is not self.dm else None
        except TypeError:
            self._mp_ref = None

        self._max_branch_states = 4
        self._orig_run_blocks = getattr(
            self.dm,
            "_orbit_step_cache_orig_run_blocks",
            getattr(self.dm, "_run_blocks", None),
        )
        self._tls = threading.local()
        self._stats = StepCacheStats()
        self._lock = threading.RLock()
        self._installed = False

    def _current_weight_sig(self, dm_self: Any) -> tuple[Any, ...]:
        m_obj = self._model_ref() if self._model_ref is not None else None
        streamer = getattr(dm_self, "_orbit_block_streamer", None)
        blocks_all = self._adapter.all_blocks() if dm_self is self.dm else find_block_containers(dm_self)[1]
        if streamer is not None:
            keep_n = max(1, int(getattr(streamer, "keep", 0)))
            blocks_to_check = blocks_all[1:keep_n]
        else:
            blocks_to_check = blocks_all[1:]
        tail_versions: list[tuple[int, int, int, int, int, int]] = []
        cpu_hasher: Any = None
        inf_acc: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        inf_idx = 0

        def _record_tensor_obj(t_obj: Any) -> None:
            nonlocal inf_idx, cpu_hasher
            if not isinstance(t_obj, torch.Tensor):
                return
            is_inf = getattr(t_obj, "is_inference", None)
            if callable(is_inf) and is_inf():
                inf_idx += 1
                if t_obj.device.type == "cpu":
                    if cpu_hasher is None:
                        cpu_hasher = hashlib.blake2b(digest_size=16)
                    _update_cpu_tensor_blake2b(cpu_hasher, inf_idx, t_obj)
                else:
                    h1, h2 = _inference_device_bit_fingerprint(t_obj, inf_idx)
                    dk = str(t_obj.device)
                    if dk not in inf_acc:
                        inf_acc[dk] = (h1, h2)
                    else:
                        prev1, prev2 = inf_acc[dk]
                        inf_acc[dk] = (prev1 + h1, prev2 + h2)

        for blk in blocks_to_check:
            params_fn = getattr(blk, "parameters", None)
            if callable(params_fn):
                for p in params_fn():
                    q = getattr(p, "_qdata", None)
                    s = getattr(getattr(p, "_params", None), "scale", None)
                    tail_versions.append(
                        (
                            id(p),
                            _safe_version(p),
                            id(q) if q is not None else 0,
                            _safe_version(q),
                            id(s) if s is not None else 0,
                            _safe_version(s),
                        )
                    )
                    _record_tensor_obj(q if isinstance(q, torch.Tensor) else p)
                    _record_tensor_obj(s)
            bufs_fn = getattr(blk, "buffers", None)
            if callable(bufs_fn):
                for b in bufs_fn():
                    q = getattr(b, "_qdata", None)
                    s = getattr(getattr(b, "_params", None), "scale", None)
                    tail_versions.append(
                        (
                            id(b),
                            _safe_version(b),
                            id(q) if q is not None else 0,
                            _safe_version(q),
                            id(s) if s is not None else 0,
                            _safe_version(s),
                        )
                    )
                    _record_tensor_obj(q if isinstance(q, torch.Tensor) else b)
                    _record_tensor_obj(s)
            mods_fn = getattr(blk, "modules", None)
            if callable(mods_fn):
                for sub in mods_fn():
                    for attr_adp in ("_lora_adapters", "_delta_adapters"):
                        adps = getattr(sub, attr_adp, None)
                        if isinstance(adps, list) and adps:
                            for t0_raw, t1_raw, s_val, slc in adps:
                                tail_versions.append(
                                    (
                                        id(t0_raw) if t0_raw is not None else 0,
                                        _safe_version(t0_raw),
                                        id(t1_raw) if t1_raw is not None else 0,
                                        _safe_version(t1_raw),
                                        hash((attr_adp, float(s_val), slc)),
                                        len(adps),
                                    )
                                )
                                if t0_raw is not None:
                                    _record_tensor_obj(t0_raw)
                                if t1_raw is not None:
                                    _record_tensor_obj(t1_raw)
        inf_sig_parts: list[Any] = []
        if cpu_hasher is not None:
            inf_sig_parts.append(("cpu", cpu_hasher.digest()))
        for dk in sorted(inf_acc.keys()):
            h1, h2 = inf_acc[dk]
            inf_sig_parts.append((dk, int(h1.item()), int(h2.item())))
        inf_sig = tuple(inf_sig_parts)
        return (
            id(dm_self),
            int(getattr(dm_self, "_orbit_weight_epoch", 0)),
            getattr(m_obj, "current_weight_patches_uuid", None) if m_obj is not None else None,
            tuple(tail_versions),
            inf_sig,
        )

    def _state(self, branch_key: Any = "__default__") -> dict[str, Any]:
        states = getattr(self._tls, "states", None)
        if states is None:
            states = {}
            self._tls.states = states
        st = states.pop(branch_key, None)
        if st is None:
            st = {
                "prev_b0": None,
                "cached_residual": None,
                "consec_skips": 0,
                "call_idx": 0,
                "prev_sigma": None,
                "steps_total": 0,
                "steps_cached": 0,
                "weight_sig": None,
                "liteca": None,
                "taylor": None,
            }
        states[branch_key] = st
        while len(states) > self._max_branch_states:
            old_k = next(iter(states))
            if old_k == branch_key:
                break
            old_st = states.pop(old_k)
            old_st["prev_b0"] = None
            old_st["cached_residual"] = None
            old_st["liteca"] = None
            old_st["taylor"] = None
        return st

    def _resolve_branch_key(self, transformer_options: dict[str, Any] | None) -> Any:
        opts = transformer_options or {}
        uuids_raw = opts.get("uuids")
        uuid_key = tuple(str(u) for u in uuids_raw) if isinstance(uuids_raw, (list, tuple)) else (str(uuids_raw) if uuids_raw is not None else ())
        if "cond_or_uncond" in opts and opts["cond_or_uncond"] is not None:
            val = opts["cond_or_uncond"]
            base_cfg = tuple(int(x) for x in val) if isinstance(val, (list, tuple)) else str(val)
            base_key = ("cfg", base_cfg, uuid_key)
        else:
            base_key = ("anon", uuid_key)

        cur_sigma_t = opts.get("sigmas")
        if cur_sigma_t is not None and hasattr(cur_sigma_t, "numel") and cur_sigma_t.numel() >= 1:
            cur_s = round(float(cur_sigma_t.flatten()[0].item()), 6)
            last_s = getattr(self._tls, "last_call_sigma", None)
            counts = getattr(self._tls, "same_sigma_counts", None)
            if last_s is not None and cur_s > last_s + 1e-6:
                states = getattr(self._tls, "states", None)
                if isinstance(states, dict):
                    states.clear()
            if last_s is None or abs(cur_s - last_s) > 1e-6 or counts is None:
                counts = {}
                self._tls.last_call_sigma = cur_s
                self._tls.same_sigma_counts = counts
            occ = counts.get(base_key, 0)
            counts[base_key] = occ + 1
            return (base_key, occ)
        return base_key

    def reset(self) -> None:
        states = getattr(self._tls, "states", None)
        if isinstance(states, dict):
            states.clear()
        self._tls.last_call_sigma = None
        self._tls.same_sigma_counts = {}
        self._tls.last_weight_sig = None

    def reset_stats(self) -> None:
        with self._lock:
            self._stats = StepCacheStats()
            self._run_t0 = None
            self._perf_emitted = False

    @property
    def stats(self) -> StepCacheStats:
        with self._lock:
            return StepCacheStats(
                steps_total=self._stats.steps_total,
                steps_cached=self._stats.steps_cached,
                skip_hits=self._stats.skip_hits,
                skip_misses=self._stats.skip_misses,
                audio_veto_misses=self._stats.audio_veto_misses,
                streamed_blocks=self._stats.streamed_blocks,
                streamed_blocks_suppressed=self._stats.streamed_blocks_suppressed,
                h2d_bytes_committed=self._stats.h2d_bytes_committed,
                h2d_bytes_suppressed=self._stats.h2d_bytes_suppressed,
                miss_sync_ms=self._stats.miss_sync_ms,
                fallback_reason=self._stats.fallback_reason,
                perf_line=self._stats.perf_line,
            )

    def emit_perf_summary(self, *, stdout: bool | None = None) -> str:
        from ..perf_telemetry import emit_perf_line

        with self._lock:
            s = StepCacheStats(
                steps_total=self._stats.steps_total,
                steps_cached=self._stats.steps_cached,
                skip_hits=self._stats.skip_hits,
                skip_misses=self._stats.skip_misses,
                audio_veto_misses=self._stats.audio_veto_misses,
                streamed_blocks=self._stats.streamed_blocks,
                streamed_blocks_suppressed=self._stats.streamed_blocks_suppressed,
                h2d_bytes_committed=self._stats.h2d_bytes_committed,
                h2d_bytes_suppressed=self._stats.h2d_bytes_suppressed,
                miss_sync_ms=self._stats.miss_sync_ms,
                fallback_reason=self._stats.fallback_reason,
                perf_line=self._stats.perf_line,
            )
            elapsed_s = round(max(0.0, time.perf_counter() - self._run_t0), 3) if self._run_t0 is not None else 0.0
            fast_path = s.steps_cached > 0 and s.fallback_reason not in ("distilled_short_step_guard", "disabled_thresh")
            if s.fallback_reason != "none":
                fb = f"partial:{s.fallback_reason}" if (s.steps_cached > 0 and s.fallback_reason == "audio_drift_guard") else s.fallback_reason
            elif s.audio_veto_misses > 0:
                fb = "partial:audio_drift_guard" if s.steps_cached > 0 else "audio_drift_guard"
            elif s.steps_cached == 0:
                fb = "threshold_no_hits"
            else:
                fb = "none"
            dev = self._last_device
            peak_gib = 0.0
            if torch.cuda.is_available() and dev is not None and getattr(dev, "type", None) == "cuda":
                try:
                    peak_gib = round(
                        max(torch.cuda.max_memory_allocated(dev), torch.cuda.memory_allocated(dev)) / float(1024**3),
                        3,
                    )
                except Exception:
                    peak_gib = 0.0
            line = emit_perf_line(
                "step_cache",
                fast_path=fast_path,
                backend=self.mode,
                fallback=fb,
                steps_total=s.steps_total,
                steps_cached=s.steps_cached,
                skip_rate=round(s.skip_rate * 100.0, 1),
                audio_vetoes=s.audio_veto_misses,
                streamed_blocks=s.streamed_blocks,
                blocks_suppressed=s.streamed_blocks_suppressed,
                h2d_committed_mib=round(s.h2d_bytes_committed / float(1024**2), 2),
                h2d_saved_mib=round(s.h2d_bytes_suppressed / float(1024**2), 2),
                miss_sync_ms=round(s.miss_sync_ms, 3),
                peak_vram_gib=peak_gib,
                elapsed_s=elapsed_s,
                stdout=stdout,
            )
            self._stats.perf_line = line
            self._perf_emitted = True
            return line

    @staticmethod
    def _resolve_step_progress(
        transformer_options: dict[str, Any] | None,
        st: dict[str, Any],
        default_total_steps: int | None,
    ) -> tuple[int, int | None]:
        opts = transformer_options or {}
        sigmas = opts.get("sample_sigmas")
        cur_sigma_t = opts.get("sigmas")
        if sigmas is not None and cur_sigma_t is not None and sigmas.numel() >= 2 and cur_sigma_t.numel() >= 1:
            cur_sigma = float(cur_sigma_t.flatten()[0].item())
            if st["prev_sigma"] is not None and cur_sigma > st["prev_sigma"] + 1e-6:
                # New sampling trajectory started with a higher noise level -> clear stale residuals.
                st["prev_b0"] = None
                st["cached_residual"] = None
                st["consec_skips"] = 0
                st["liteca"] = None
                st["taylor"] = None
            st["prev_sigma"] = cur_sigma
            idx = int((sigmas.float().to(cur_sigma_t.device) - cur_sigma).abs().argmin().item())
            total = int(sigmas.numel()) - 1
            if idx == 0:
                st["prev_b0"] = None
                st["cached_residual"] = None
                st["consec_skips"] = 0
                st["liteca"] = None
                st["taylor"] = None
            return idx, total

        idx = int(st["call_idx"])
        st["call_idx"] = idx + 1
        return idx, default_total_steps

    def _run_block_single(
        self,
        block: Any,
        idx: int,
        h: Any,
        t_emb: Any,
        mod_segments: Any,
        rope_freqs: Any,
        transformer_options: dict[str, Any],
        layout: Any = None,
        gate_sink: dict[str, list[torch.Tensor]] | None = None,
    ):
        opts = transformer_options if transformer_options is not None else {}
        patches_replace = opts.get("patches_replace", {})
        blocks_replace = patches_replace.get("dit", {})
        opts["block_index"] = idx
        hook_handle = None
        if gate_sink is not None and hasattr(block, "adaln_proj") and isinstance(getattr(block, "adaln_proj", None), torch.nn.Module):
            v_row = gate_sink.get("_v_row")
            a_row = gate_sink.get("_a_row")

            def _adaln_gate_hook(_mod: Any, _inp: Any, out: Any) -> None:
                if not isinstance(out, (tuple, list)) or len(out) < 6:
                    return
                g_msa, g_mlp = out[2], out[5]
                if not isinstance(g_msa, torch.Tensor) or not isinstance(g_mlp, torch.Tensor):
                    return
                if v_row is not None:
                    gv_msa = g_msa[v_row.long()].float().mean(dim=0) if isinstance(v_row, torch.Tensor) else g_msa[int(v_row)].float()
                    gv_mlp = g_mlp[v_row.long()].float().mean(dim=0) if isinstance(v_row, torch.Tensor) else g_mlp[int(v_row)].float()
                    gate_sink["video"].append(gv_msa.detach())
                    gate_sink["video"].append(gv_mlp.detach())
                if a_row is not None:
                    ga_msa = g_msa[a_row.long()].float().mean(dim=0) if isinstance(a_row, torch.Tensor) else g_msa[int(a_row)].float()
                    ga_mlp = g_mlp[a_row.long()].float().mean(dim=0) if isinstance(a_row, torch.Tensor) else g_mlp[int(a_row)].float()
                    gate_sink["audio"].append(ga_msa.detach())
                    gate_sink["audio"].append(ga_mlp.detach())

            hook_handle = block.adaln_proj.register_forward_hook(_adaln_gate_hook)
        try:
            if ("double_block", idx) in blocks_replace:
                def block_wrap(args):
                    return {
                        "img": block(
                            args["img"],
                            args["t_emb"],
                            args["mod_segments"],
                            args["rope_freqs"],
                            transformer_options=args["transformer_options"],
                            attention=args.get("attention"),
                        )
                    }

                return blocks_replace[("double_block", idx)](
                    {
                        "img": h,
                        "t_emb": t_emb,
                        "mod_segments": mod_segments,
                        "rope_freqs": rope_freqs,
                        "layout": layout if layout is not None else opts.get("minimax_h3_layout"),
                        "transformer_options": opts,
                    },
                    {"original_block": block_wrap},
                )["img"]
            return block(h, t_emb, mod_segments, rope_freqs, transformer_options=opts)
        finally:
            if hook_handle is not None:
                hook_handle.remove()

    @staticmethod
    def _extract_stream_meta(
        layout: Any,
        mod_segments: Any,
        seq_len: int,
    ) -> tuple[dict[str, tuple[int, int]], dict[str, Any]]:
        spans: dict[str, tuple[int, int]] = {}
        rows: dict[str, Any] = {}
        segs = getattr(layout, "segments", None) if layout is not None else None
        if segs:
            for a, b, kind in segs:
                if kind in ("video", "audio") and kind not in spans:
                    spans[kind] = (int(a), int(b))
                    if mod_segments:
                        for ma, mb, row in mod_segments:
                            if ma == a and mb == b:
                                rows[kind] = row
                                break
        if not spans:
            spans["video"] = (0, int(seq_len))
        return spans, rows

    @staticmethod
    def _fit_stream_liteca(
        b0_slice: torch.Tensor,
        res_slice: torch.Tensor,
        gates: list[torch.Tensor] | None,
        prev_res_slice: torch.Tensor | None,
        *,
        rank: int,
        ttc: bool,
        ridge_lambda: float,
        store_on_cpu: bool = False,
    ) -> dict[str, Any] | None:
        if rank <= 0 or b0_slice.ndim < 2 or res_slice.shape != b0_slice.shape:
            return None
        b0_2d = b0_slice.reshape(-1, b0_slice.shape[-1]).float()
        res_2d = res_slice.reshape(-1, res_slice.shape[-1]).float()
        n_tok, d_hid = b0_2d.shape
        if n_tok <= 0 or d_hid <= 0:
            return None
        if not (torch.isfinite(b0_2d).all() and torch.isfinite(res_2d).all()):
            return None

        if gates:
            g_mat = torch.stack([g.float().reshape(-1) for g in gates], dim=0).to(device=res_2d.device)
        else:
            step = max(1, n_tok // 256)
            g_mat = res_2d[::step]
        if not torch.isfinite(g_mat).all():
            return None

        k_eff = min(int(rank), g_mat.shape[0], g_mat.shape[1])
        if k_eff <= 0:
            return None
        try:
            _, _, vh = torch.linalg.svd(g_mat, full_matrices=False)
        except RuntimeError:
            return None
        vk = vh[:k_eff].contiguous()  # [K, D] FP32
        if not torch.isfinite(vk).all():
            return None

        z_a = b0_2d @ vk.T  # [N, K]
        y_a = res_2d @ vk.T  # [N, K]
        y_a_norm = float(y_a.norm().item())

        w_slope: torch.Tensor | None = None
        if ttc:
            ones = torch.ones((n_tok, 1), dtype=torch.float32, device=z_a.device)
            z_aug = torch.cat([z_a, ones], dim=1)  # [N, K+1]
            eye = torch.eye(k_eff + 1, dtype=torch.float32, device=z_a.device)
            gram = z_aug.T @ z_aug + float(ridge_lambda) * eye
            rhs = z_aug.T @ y_a
            try:
                w_aug = torch.linalg.solve(gram, rhs)  # [K+1, K]
            except RuntimeError:
                w_aug = None
            if w_aug is not None and torch.isfinite(w_aug).all():
                w_slope = w_aug[:k_eff].contiguous()

        delta_rk_proj: torch.Tensor | None = None
        if prev_res_slice is not None and prev_res_slice.shape == res_slice.shape:
            prev_2d = prev_res_slice.reshape(-1, res_slice.shape[-1]).float().to(device=res_2d.device)
            if torch.isfinite(prev_2d).all():
                delta_rk_proj = ((res_2d - prev_2d) @ vk.T).detach().clone()

        target_dev = torch.device("cpu") if store_on_cpu else res_2d.device
        return {
            "vk": vk.detach().to(device=target_dev).clone(),
            "z_a": z_a.detach().to(device=target_dev).clone(),
            "y_a_norm": y_a_norm,
            "w_slope": w_slope.detach().to(device=target_dev).clone() if w_slope is not None else None,
            "delta_rk_proj": delta_rk_proj.detach().to(device=target_dev).clone() if delta_rk_proj is not None else None,
            "n_tok": n_tok,
            "d_hid": d_hid,
        }

    def _should_offload_cache_to_cpu(self, dm_self: Any) -> bool:
        if self.offload_cache_to_cpu is not None:
            return self.offload_cache_to_cpu
        return getattr(dm_self, "_orbit_block_streamer", None) is not None

    def _apply_liteca_correction(
        self,
        st: dict[str, Any],
        b0_snap: torch.Tensor,
        base_res: torch.Tensor,
    ) -> torch.Tensor:
        liteca_state = st.get("liteca")
        prev_b0 = st.get("prev_b0")
        if not isinstance(liteca_state, dict) or prev_b0 is None or prev_b0.shape != b0_snap.shape:
            return b0_snap + base_res
        if not torch.isfinite(b0_snap).all():
            return b0_snap + base_res

        spans: dict[str, tuple[int, int]] = liteca_state.get("spans", {})
        streams: dict[str, dict[str, Any]] = liteca_state.get("streams", {})
        if not streams:
            return b0_snap + base_res

        corr_res = base_res.clone()
        seq_axis = 0 if b0_snap.ndim == 2 else 1
        for stream_name, meta in streams.items():
            span = spans.get(stream_name)
            if span is None:
                continue
            a, b = span
            slc = (slice(a, b),) if seq_axis == 0 else (slice(None), slice(a, b))
            b0_sub = b0_snap[slc]
            b0_2d = b0_sub.reshape(-1, b0_sub.shape[-1]).float()
            if b0_2d.shape[0] != meta["n_tok"] or b0_2d.shape[1] != meta["d_hid"]:
                continue

            vk = meta["vk"].to(device=b0_2d.device, dtype=torch.float32)
            delta_y: torch.Tensor | None = None
            w_slope = meta.get("w_slope")
            if self.ttc and w_slope is not None:
                z_a = meta["z_a"].to(device=b0_2d.device, dtype=torch.float32)
                w_dev = w_slope.to(device=b0_2d.device, dtype=torch.float32)
                z_t = b0_2d @ vk.T
                delta_y = (z_t - z_a) @ w_dev
            elif not self.ttc and meta.get("delta_rk_proj") is not None:
                # K>0 without TTC: first-order rank-K trajectory advance in AdaLN gate subspace
                delta_y = 0.5 * meta["delta_rk_proj"].to(device=b0_2d.device, dtype=torch.float32)

            if delta_y is None or not torch.isfinite(delta_y).all():
                continue
            max_allow = max(1e-3, 2.0 * float(meta.get("y_a_norm", 0.0)))
            if float(delta_y.norm().item()) > max_allow:
                continue

            delta_full = (delta_y @ vk).reshape(b0_sub.shape).to(dtype=corr_res.dtype, device=corr_res.device)
            if torch.isfinite(delta_full).all():
                corr_res[slc] = corr_res[slc] + delta_full

        return b0_snap + corr_res

    def _apply_taylorseer_r1(
        self,
        st: dict[str, Any],
        b0_snap: torch.Tensor,
        base_res: torch.Tensor,
        cur_sigma: float,
    ) -> torch.Tensor:
        t_st = st.get("taylor")
        if not isinstance(t_st, dict):
            return b0_snap + base_res
        prev_res = t_st.get("prev_res")
        prev_sigma = t_st.get("prev_sigma")
        last_sigma = t_st.get("last_sigma")
        spans: dict[str, tuple[int, int]] = t_st.get("spans", {})
        if (
            prev_res is None
            or prev_sigma is None
            or last_sigma is None
            or not spans
            or not torch.isfinite(b0_snap).all()
        ):
            return b0_snap + base_res
        denom = float(last_sigma) - float(prev_sigma)
        if abs(denom) < 1e-8:
            return b0_snap + base_res
        ratio = max(-1.0, min(1.0, (float(cur_sigma) - float(last_sigma)) / denom))
        if ratio == 0.0:
            return b0_snap + base_res

        seq_axis = 0 if base_res.ndim == 2 else 1
        active: list[tuple[str, float, int, int, torch.Tensor]] = []
        for stream_name, damp in (("video", self.video_damping), ("audio", self.audio_damping)):
            if damp == 0.0 or stream_name not in spans:
                continue
            a, b = spans[stream_name]
            if b <= a:
                continue
            if isinstance(prev_res, dict):
                prev_sub = prev_res.get(stream_name)
            elif isinstance(prev_res, torch.Tensor) and prev_res.shape == base_res.shape:
                slc = (slice(a, b),) if seq_axis == 0 else (slice(None), slice(a, b))
                prev_sub = prev_res[slc]
            else:
                prev_sub = None
            if prev_sub is None or int(prev_sub.shape[seq_axis]) != (b - a):
                continue
            active.append((stream_name, float(damp), a, b, prev_sub))

        if not active:
            return b0_snap + base_res

        out = b0_snap + base_res
        chunk_tokens = 1024
        for _stream_name, damp, a, b, prev_sub in active:
            coef = damp * ratio
            for off in range(0, b - a, chunk_tokens):
                end = min(b - a, off + chunk_tokens)
                out_slc = (slice(a + off, a + end),) if seq_axis == 0 else (slice(None), slice(a + off, a + end))
                loc_slc = (slice(off, end),) if seq_axis == 0 else (slice(None), slice(off, end))
                prev_c = prev_sub[loc_slc].to(device=base_res.device, dtype=torch.float32)
                base_c = base_res[out_slc].float()
                b0_c = b0_snap[out_slc].float()
                if not (torch.isfinite(prev_c).all() and torch.isfinite(base_c).all()):
                    return b0_snap + base_res
                corr_c = base_c + coef * (base_c - prev_c)
                if not torch.isfinite(corr_c).all():
                    return b0_snap + base_res
                out[out_slc] = (b0_c + corr_c).to(dtype=base_res.dtype)
        return out

    def _prepare_step_state(
        self,
        dm_self: Any,
        transformer_options: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], int, int | None, bool, tuple[Any, ...]]:
        cur_weight_sig = self._current_weight_sig(dm_self)
        last_weight_sig = getattr(self._tls, "last_weight_sig", None)
        if last_weight_sig is not None and cur_weight_sig != last_weight_sig:
            states = getattr(self._tls, "states", None)
            if isinstance(states, dict):
                for _st in states.values():
                    _st["prev_b0"] = None
                    _st["cached_residual"] = None
                    _st["consec_skips"] = 0
                    _st["weight_sig"] = None
                    _st["liteca"] = None
                    _st["taylor"] = None
        self._tls.last_weight_sig = cur_weight_sig

        branch_key = self._resolve_branch_key(transformer_options)
        st = self._state(branch_key)
        step_idx, total_steps = self._resolve_step_progress(transformer_options, st, self.default_total_steps)
        in_tail = total_steps is not None and step_idx >= max(0, total_steps - self.tail_steps)
        return st, step_idx, total_steps, in_tail, cur_weight_sig

    def _try_reuse_cached(
        self,
        st: dict[str, Any],
        b0_snap: torch.Tensor,
        step_idx: int,
        in_tail: bool,
        cur_weight_sig: tuple[Any, ...],
        *,
        layout: Any = None,
        mod_segments: Any = None,
    ) -> torch.Tensor | None:
        can_skip = (
            step_idx >= self.warmup_steps
            and not in_tail
            and st["prev_b0"] is not None
            and st["cached_residual"] is not None
            and st.get("weight_sig") == cur_weight_sig
            and st["consec_skips"] < self.max_consecutive_skips
            and st["prev_b0"].shape == b0_snap.shape
        )
        if not can_skip:
            with self._lock:
                self._stats.skip_misses += 1
            return None

        t_probe0 = time.perf_counter()
        prev_b0 = st["prev_b0"].to(device=b0_snap.device, dtype=b0_snap.dtype)
        seq_axis = 0 if b0_snap.ndim == 2 else 1
        spans: dict[str, tuple[int, int]] = {}
        if b0_snap.ndim >= 2 and (layout is not None or mod_segments is not None):
            spans, _ = self._extract_stream_meta(layout, mod_segments, int(b0_snap.shape[seq_axis]))

        if "video" in spans and "audio" in spans:
            va, vb = spans["video"]
            aa, ab = spans["audio"]
            v_slc = (slice(va, vb),) if seq_axis == 0 else (slice(None), slice(va, vb))
            a_slc = (slice(aa, ab),) if seq_axis == 0 else (slice(None), slice(aa, ab))
            b0_v = b0_snap[v_slc].float()
            prev_v = prev_b0[v_slc].float()
            b0_a = b0_snap[a_slc].float()
            prev_a = prev_b0[a_slc].float()
            rel_v_t = (b0_v - prev_v).abs().mean() / b0_v.abs().mean().clamp(min=1e-6)
            rel_a_t = (b0_a - prev_a).abs().mean() / b0_a.abs().mean().clamp(min=self.audio_denom_floor)
            rel_v = float(rel_v_t.item())
            rel_a = float(rel_a_t.item())
            probe_ms = (time.perf_counter() - t_probe0) * 1000.0
            eff_a_thresh = self.audio_thresh if self.audio_thresh is not None else self.thresh
            if not (rel_v < self.thresh):
                with self._lock:
                    self._stats.skip_misses += 1
                    self._stats.miss_sync_ms += probe_ms
                return None
            if not (rel_a < eff_a_thresh):
                with self._lock:
                    self._stats.skip_misses += 1
                    self._stats.audio_veto_misses += 1
                    self._stats.miss_sync_ms += probe_ms
                    if self._stats.fallback_reason == "none":
                        self._stats.fallback_reason = "audio_drift_guard"
                return None
        else:
            diff = (b0_snap - prev_b0).float().abs().mean()
            denom = b0_snap.float().abs().mean().clamp(min=1e-6)
            rel_diff = float((diff / denom).item())
            probe_ms = (time.perf_counter() - t_probe0) * 1000.0
            if not (rel_diff < self.thresh):
                with self._lock:
                    self._stats.skip_misses += 1
                    self._stats.miss_sync_ms += probe_ms
                return None

        st["consec_skips"] += 1
        with self._lock:
            self._stats.steps_total += 1
            self._stats.steps_cached += 1
            self._stats.skip_hits += 1
        base_res = st["cached_residual"].to(device=b0_snap.device, dtype=b0_snap.dtype)
        if self.mode == "liteca_experimental":
            return self._apply_liteca_correction(st, b0_snap, base_res)
        if self.mode == "taylorseer_r1":
            cur_sigma = float(st["prev_sigma"]) if st.get("prev_sigma") is not None else -float(step_idx)
            return self._apply_taylorseer_r1(st, b0_snap, base_res, cur_sigma)
        return b0_snap + base_res

    def _commit_step(
        self,
        st: dict[str, Any],
        b0_snap: torch.Tensor,
        h_tail: torch.Tensor,
        step_idx: int,
        total_steps: int | None,
        cur_weight_sig: tuple[Any, ...],
        *,
        layout: Any = None,
        mod_segments: Any = None,
        gate_sink: dict[str, Any] | None = None,
        offload_to_cpu: bool | None = None,
    ) -> torch.Tensor:
        is_final_step = total_steps is not None and step_idx >= max(0, total_steps - 1)
        if is_final_step:
            st["prev_b0"] = None
            st["cached_residual"] = None
            st["weight_sig"] = None
            st["liteca"] = None
            st["taylor"] = None
        else:
            prev_res = st.get("cached_residual")
            res_full = (h_tail - b0_snap).detach().clone()
            do_offload = self._should_offload_cache_to_cpu(self.dm) if offload_to_cpu is None else bool(offload_to_cpu)
            if self.mode == "liteca_experimental":
                seq_axis = 0 if res_full.ndim == 2 else 1
                seq_len = int(res_full.shape[seq_axis])
                spans, _ = self._extract_stream_meta(layout, mod_segments, seq_len)
                streams: dict[str, dict[str, Any]] = {}
                for stream_name, rank_val in (("video", self.video_rank), ("audio", self.audio_rank)):
                    if rank_val <= 0 or stream_name not in spans:
                        continue
                    a, b = spans[stream_name]
                    slc = (slice(a, b),) if seq_axis == 0 else (slice(None), slice(a, b))
                    prev_sub = prev_res[slc] if (prev_res is not None and prev_res.shape == res_full.shape) else None
                    meta = self._fit_stream_liteca(
                        b0_snap[slc],
                        res_full[slc],
                        gate_sink.get(stream_name) if gate_sink else None,
                        prev_sub,
                        rank=rank_val,
                        ttc=self.ttc,
                        ridge_lambda=self.ridge_lambda,
                        store_on_cpu=do_offload,
                    )
                    if meta is not None:
                        streams[stream_name] = meta
                st["liteca"] = {"spans": spans, "streams": streams}
                st["taylor"] = None
            elif self.mode == "taylorseer_r1":
                st["liteca"] = None
                seq_axis = 0 if res_full.ndim == 2 else 1
                seq_len = int(res_full.shape[seq_axis])
                spans, _ = self._extract_stream_meta(layout, mod_segments, seq_len)
                cur_sigma = float(st["prev_sigma"]) if st.get("prev_sigma") is not None else -float(step_idx)
                prev_t = st.get("taylor")
                prev_anchor_sigma = prev_t.get("last_sigma") if isinstance(prev_t, dict) else None
                prev_slices: dict[str, torch.Tensor] | None = None
                if prev_res is not None and prev_res.shape == res_full.shape and spans:
                    prev_slices = {}
                    for stream_name, damp in (("video", self.video_damping), ("audio", self.audio_damping)):
                        if damp == 0.0 or stream_name not in spans:
                            continue
                        a, b = spans[stream_name]
                        if b <= a:
                            continue
                        slc = (slice(a, b),) if seq_axis == 0 else (slice(None), slice(a, b))
                        sub = prev_res[slc].detach().clone()
                        if do_offload and sub.device.type != "cpu":
                            sub = sub.cpu()
                        prev_slices[stream_name] = sub
                st["taylor"] = {
                    "prev_res": prev_slices,
                    "prev_sigma": prev_anchor_sigma,
                    "last_sigma": cur_sigma,
                    "spans": spans,
                }
            else:
                st["liteca"] = None
                st["taylor"] = None
            st["prev_b0"] = b0_snap.detach().cpu() if (do_offload and b0_snap.device.type != "cpu") else b0_snap
            st["cached_residual"] = res_full.detach().cpu() if (do_offload and res_full.device.type != "cpu") else res_full
            st["weight_sig"] = cur_weight_sig
        st["consec_skips"] = 0
        with self._lock:
            self._stats.steps_total += 1
        return h_tail

    def step_forward(
        self,
        h: torch.Tensor,
        run_block0_fn: Any,
        run_tail_fn: Any,
        *,
        transformer_options: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Generic DiT step-cache entry point usable by Wan2.2, HunyuanVideo, LTX-2.5, or custom pipelines."""
        opts = transformer_options if transformer_options is not None else {}
        if self.thresh <= 0.0 or self._adapter.block_count() <= 1:
            with self._lock:
                self._stats.fallback_reason = "disabled_thresh" if self.thresh <= 0.0 else "insufficient_blocks"
            b0 = run_block0_fn(h)
            return run_tail_fn(b0)

        st, step_idx, total_steps, in_tail, cur_weight_sig = self._prepare_step_state(self.dm, opts)
        if step_idx == 0 and self._perf_emitted:
            self.reset_stats()
        if self._run_t0 is None:
            self._run_t0 = time.perf_counter()
        if isinstance(h, torch.Tensor) and h.device.type == "cuda":
            self._last_device = h.device
        if self.auto_distilled_guard and total_steps is not None and total_steps <= self.distilled_min_steps_guard:
            with self._lock:
                self._stats.fallback_reason = "distilled_short_step_guard"
                self._stats.steps_total += 1
            b0 = run_block0_fn(h)
            out = run_tail_fn(b0)
            if step_idx >= max(0, total_steps - 1):
                self.emit_perf_summary()
            return out

        b0_out = run_block0_fn(h)
        b0_snap = b0_out.detach().clone()
        cached_out = self._try_reuse_cached(
            st,
            b0_snap,
            step_idx,
            in_tail,
            cur_weight_sig,
            layout=opts.get("minimax_h3_layout"),
        )
        if cached_out is not None:
            if total_steps is not None and step_idx >= max(0, total_steps - 1):
                st["prev_b0"] = None
                st["cached_residual"] = None
                st["weight_sig"] = None
                st["liteca"] = None
                st["taylor"] = None
                self.emit_perf_summary()
            return cached_out
        h_tail = run_tail_fn(b0_out)
        res = self._commit_step(
            st,
            b0_snap,
            h_tail,
            step_idx,
            total_steps,
            cur_weight_sig,
            offload_to_cpu=self._should_offload_cache_to_cpu(self.dm),
        )
        if total_steps is not None and step_idx >= max(0, total_steps - 1):
            self.emit_perf_summary()
        return res

    def _wrapped_run_blocks(self, dm_self: Any, h: Any, t_emb: Any, mod_segments: Any, layout: Any, transformer_options: dict[str, Any]):
        blocks_list = self._adapter.all_blocks() if dm_self is self.dm else find_block_containers(dm_self)[1]
        if self.thresh <= 0.0 or len(blocks_list) <= 1:
            with self._lock:
                self._stats.fallback_reason = "disabled_thresh" if self.thresh <= 0.0 else "insufficient_blocks"
            orig_fn = getattr(dm_self, "_orbit_step_cache_orig_run_blocks", self._orig_run_blocks)
            return orig_fn(h, t_emb, mod_segments, layout, transformer_options)

        import comfy.ldm.minimax.model as mm_model
        from .streaming import _cuda_device_ctx

        st, step_idx, total_steps, in_tail, cur_weight_sig = self._prepare_step_state(dm_self, transformer_options)
        if step_idx == 0 and self._perf_emitted:
            self.reset_stats()
        if self._run_t0 is None:
            self._run_t0 = time.perf_counter()
        if isinstance(h, torch.Tensor) and h.device.type == "cuda":
            self._last_device = h.device

        streamer = getattr(dm_self, "_orbit_block_streamer", None)
        if streamer is not None and step_idx == 0 and not getattr(self, "_streamer_reset_at_step0", False) and callable(getattr(streamer, "reset_transfer_stats", None)):
            streamer.reset_transfer_stats()
            self._streamer_reset_at_step0 = True
        if step_idx > 0:
            self._streamer_reset_at_step0 = False

        if self.auto_distilled_guard and total_steps is not None and total_steps <= self.distilled_min_steps_guard:
            with self._lock:
                self._stats.fallback_reason = "distilled_short_step_guard"
                self._stats.steps_total += 1
            orig_fn = getattr(dm_self, "_orbit_step_cache_orig_run_blocks", self._orig_run_blocks)
            out = orig_fn(h, t_emb, mod_segments, layout, transformer_options)
            if streamer is not None and callable(getattr(streamer, "transfer_stats", None)):
                tstats = streamer.transfer_stats()
                with self._lock:
                    self._stats.h2d_bytes_committed = max(self._stats.h2d_bytes_committed, tstats["h2d_bytes_committed"])
                    self._stats.streamed_blocks = max(self._stats.streamed_blocks, tstats["streamed_blocks_executed"])
            if step_idx >= max(0, total_steps - 1):
                self.emit_perf_summary()
            return out
        dev_ctx = (
            _cuda_device_ctx(streamer.device if getattr(streamer, "is_cuda", False) else None)
            if streamer is not None
            else _cuda_device_ctx(h.device if h.is_cuda else None)
        )

        with dev_ctx:
            device = h.device
            rope_freqs = mm_model.rope_rotation_table(dm_self.rope_freqs(layout.position_ids, device), h.dtype)
            gate_sink: dict[str, Any] | None = None
            if self.mode == "liteca_experimental":
                seq_len = int(h.shape[0] if h.ndim == 2 else h.shape[1])
                _, stream_rows = self._extract_stream_meta(layout, mod_segments, seq_len)
                gate_sink = {
                    "video": [],
                    "audio": [],
                    "_v_row": stream_rows.get("video"),
                    "_a_row": stream_rows.get("audio"),
                }

            if streamer is not None:
                b0_out = streamer.run_single_block(
                    0,
                    lambda idx, blk: self._run_block_single(
                        blk, idx, h, t_emb, mod_segments, rope_freqs, transformer_options, layout=layout, gate_sink=gate_sink
                    ),
                )
                prefetch_queue = None
            else:
                import comfy.model_prefetch

                prefetch_queue = comfy.model_prefetch.make_prefetch_queue(blocks_list, device, transformer_options)
                # Always run block 0 faithfully to measure relative dynamics
                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, blocks_list[0], malloc_scope="block")
                b0_out = self._run_block_single(
                    blocks_list[0], 0, h, t_emb, mod_segments, rope_freqs, transformer_options, layout=layout, gate_sink=gate_sink
                )

            # CRITICAL: `_mod_gate` mutates `h` in place across blocks[1:]. Clone b0_out NOW before tail executes!
            b0_snap = b0_out.detach().clone()
            cached_out = self._try_reuse_cached(
                st,
                b0_snap,
                step_idx,
                in_tail,
                cur_weight_sig,
                layout=layout,
                mod_segments=mod_segments,
            )
            if cached_out is not None:
                if streamer is None:
                    import comfy.model_prefetch

                    if isinstance(prefetch_queue, list) and len(prefetch_queue) > 1:
                        prefetch_queue[:] = [prefetch_queue[0], None]
                    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
                else:
                    if callable(getattr(streamer, "record_suppressed_tail", None)):
                        streamer.record_suppressed_tail(start_idx=1)
                    if callable(getattr(streamer, "transfer_stats", None)):
                        tstats = streamer.transfer_stats()
                        with self._lock:
                            self._stats.h2d_bytes_committed = max(self._stats.h2d_bytes_committed, tstats["h2d_bytes_committed"])
                            self._stats.h2d_bytes_suppressed = max(self._stats.h2d_bytes_suppressed, tstats["h2d_bytes_suppressed"])
                            self._stats.streamed_blocks = max(self._stats.streamed_blocks, tstats["streamed_blocks_executed"])
                            self._stats.streamed_blocks_suppressed = max(self._stats.streamed_blocks_suppressed, tstats["streamed_blocks_suppressed"])
                return cached_out

            # Cache miss / warmup / tail: run blocks[1:] cleanly (streamed when active) and store fresh residual
            h_tail = b0_out
            if streamer is not None:
                def _run_tail(idx: int, blk: Any) -> None:
                    nonlocal h_tail
                    h_tail = self._run_block_single(
                        blk, idx, h_tail, t_emb, mod_segments, rope_freqs, transformer_options, layout=layout, gate_sink=gate_sink
                    )

                streamer.step_blocks(_run_tail, start_idx=1)
                if callable(getattr(streamer, "transfer_stats", None)):
                    tstats = streamer.transfer_stats()
                    with self._lock:
                        self._stats.h2d_bytes_committed = max(self._stats.h2d_bytes_committed, tstats["h2d_bytes_committed"])
                        self._stats.h2d_bytes_suppressed = max(self._stats.h2d_bytes_suppressed, tstats["h2d_bytes_suppressed"])
                        self._stats.streamed_blocks = max(self._stats.streamed_blocks, tstats["streamed_blocks_executed"])
                        self._stats.streamed_blocks_suppressed = max(self._stats.streamed_blocks_suppressed, tstats["streamed_blocks_suppressed"])
            else:
                import comfy.model_prefetch

                for idx in range(1, len(blocks_list)):
                    blk = blocks_list[idx]
                    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, blk, malloc_scope="block")
                    h_tail = self._run_block_single(
                        blk, idx, h_tail, t_emb, mod_segments, rope_freqs, transformer_options, layout=layout, gate_sink=gate_sink
                    )
                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")

            out_final = self._commit_step(
                st,
                b0_snap,
                h_tail,
                step_idx,
                total_steps,
                cur_weight_sig,
                layout=layout,
                mod_segments=mod_segments,
                gate_sink=gate_sink,
                offload_to_cpu=self._should_offload_cache_to_cpu(dm_self),
            )
            if total_steps is not None and step_idx >= max(0, total_steps - 1):
                self.emit_perf_summary()
            return out_final

    def install(self) -> "DenseStepCache":
        if not self._installed:
            self.dm._orbit_weight_epoch = int(getattr(self.dm, "_orbit_weight_epoch", 0))
            _ensure_comfy_hook_epoch_bump()
            if self._adapter.uses_run_blocks_hook and callable(self._orig_run_blocks):
                cache = self

                def _bound_run(dm_self: Any, h: Any, t_emb: Any, mod_segments: Any, layout: Any, transformer_options: dict[str, Any]):
                    return cache._wrapped_run_blocks(dm_self, h, t_emb, mod_segments, layout, transformer_options)

                self.dm._orbit_step_cache_orig_run_blocks = self._orig_run_blocks
                self.dm._run_blocks = types.MethodType(_bound_run, self.dm)
            self._installed = True
        return self

    def uninstall(self) -> None:
        if self._installed:
            try:
                if not self._perf_emitted and (self._stats.steps_total > 0 or self._stats.fallback_reason != "none"):
                    self.emit_perf_summary()
            finally:
                if self._adapter.uses_run_blocks_hook:
                    restore_fn = getattr(self.dm, "_orbit_step_cache_orig_run_blocks", self._orig_run_blocks)
                    if hasattr(self.dm, "_orbit_step_cache_orig_run_blocks"):
                        delattr(self.dm, "_orbit_step_cache_orig_run_blocks")
                    if restore_fn is not None:
                        self.dm._run_blocks = restore_fn
                self.reset()
                self._installed = False

    def __enter__(self) -> "DenseStepCache":
        return self.install()

    def __exit__(self, *_: Any) -> None:
        self.uninstall()


def install_dense_step_cache(
    model_patcher: Any,
    *,
    thresh: float = 0.08,
    warmup_steps: int = 4,
    tail_steps: int = 3,
    max_consecutive_skips: int = 2,
    total_steps: int | None = None,
    mode: str = "residual_k0",
    video_rank: int = 1,
    audio_rank: int = 0,
    ttc: bool = True,
    ridge_lambda: float = 1e-3,
    offload_cache_to_cpu: bool | None = None,
    video_damping: float = 0.5,
    audio_damping: float = 0.25,
    audio_thresh: float | None = None,
    audio_denom_floor: float = 1e-3,
    distilled_min_steps_guard: int = 8,
    auto_distilled_guard: bool = False,
) -> DenseStepCache:
    """Install and return an active `DenseStepCache` handle on `model_patcher`."""
    return DenseStepCache(
        model_patcher,
        thresh=thresh,
        warmup_steps=warmup_steps,
        tail_steps=tail_steps,
        max_consecutive_skips=max_consecutive_skips,
        total_steps=total_steps,
        mode=mode,
        video_rank=video_rank,
        audio_rank=audio_rank,
        ttc=ttc,
        ridge_lambda=ridge_lambda,
        offload_cache_to_cpu=offload_cache_to_cpu,
        video_damping=video_damping,
        audio_damping=audio_damping,
        audio_thresh=audio_thresh,
        audio_denom_floor=audio_denom_floor,
        distilled_min_steps_guard=distilled_min_steps_guard,
        auto_distilled_guard=auto_distilled_guard,
    ).install()

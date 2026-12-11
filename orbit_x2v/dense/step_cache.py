"""First-Block Residual DiT Step-Cache for Dense MiniMax-H3 (in-place _mod_gate safe)."""

from __future__ import annotations

import hashlib
import struct
import sys
import threading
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


def _inference_device_bit_fingerprint(t: torch.Tensor, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a pair of 64-bit SplitMix integer bit-fingerprints on the tensor's own device in bounded chunks."""
    with torch.no_grad():
        dev = t.device
        h1 = torch.zeros((), dtype=torch.int64, device=dev)
        h2 = torch.zeros((), dtype=torch.int64, device=dev)
        off = 0
        idx_mix = _to_i64(idx * _SM_C1)
        idx_mix_t = torch.tensor(idx_mix, dtype=torch.int64, device=dev)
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
            m = int(vals.numel())
            pos = torch.arange(off + 1, off + m + 1, device=dev, dtype=torch.int64)
            mix1 = torch.bitwise_xor(vals, pos * _SM_C1 + idx_mix_t) * _SM_C2
            mix1 = torch.bitwise_xor(mix1, torch.bitwise_right_shift(mix1, 30))
            h1 = h1 + mix1.sum(dtype=torch.int64)
            mix2 = torch.bitwise_xor((vals + pos) * _SM_C3, pos * _SM_C1 - idx_mix_t)
            h2 = h2 + mix2.sum(dtype=torch.int64)
            off += m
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

    @property
    def skip_rate(self) -> float:
        return (self.steps_cached / self.steps_total) if self.steps_total > 0 else 0.0


class DenseStepCache:
    """First-block residual DiT step cache with explicit `_mod_gate` in-place anti-aliasing clone."""

    def __init__(
        self,
        model_patcher: Any,
        *,
        thresh: float = 0.08,
        warmup_steps: int = 4,
        tail_steps: int = 3,
        max_consecutive_skips: int = 2,
        total_steps: int | None = None,
    ) -> None:
        self.dm = model_patcher.model.diffusion_model if hasattr(model_patcher, "model") else model_patcher
        self._adapter: BlockSequenceProtocol = resolve_block_sequence_adapter(self.dm)
        if self._adapter.block_count() <= 0:
            raise ValueError(f"DenseStepCache requires non-empty transformer blocks on {type(self.dm).__name__}")

        self.thresh = float(thresh)
        self.warmup_steps = max(1, int(warmup_steps))
        self.tail_steps = max(0, int(tail_steps))
        self.max_consecutive_skips = max(0, int(max_consecutive_skips))
        self.default_total_steps = int(total_steps) if total_steps is not None else None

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
        self._lock = threading.Lock()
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
            }
        states[branch_key] = st
        while len(states) > self._max_branch_states:
            old_k = next(iter(states))
            if old_k == branch_key:
                break
            old_st = states.pop(old_k)
            old_st["prev_b0"] = None
            old_st["cached_residual"] = None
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

    @property
    def stats(self) -> StepCacheStats:
        with self._lock:
            return StepCacheStats(steps_total=self._stats.steps_total, steps_cached=self._stats.steps_cached)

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
            st["prev_sigma"] = cur_sigma
            idx = int((sigmas.float().to(cur_sigma_t.device) - cur_sigma).abs().argmin().item())
            total = int(sigmas.numel()) - 1
            if idx == 0:
                st["prev_b0"] = None
                st["cached_residual"] = None
                st["consec_skips"] = 0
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
    ):
        opts = transformer_options if transformer_options is not None else {}
        patches_replace = opts.get("patches_replace", {})
        blocks_replace = patches_replace.get("dit", {})
        opts["block_index"] = idx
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
            return None
        prev_b0 = st["prev_b0"].to(device=b0_snap.device, dtype=b0_snap.dtype)
        diff = (b0_snap - prev_b0).float().abs().mean()
        denom = b0_snap.float().abs().mean().clamp(min=1e-6)
        rel_diff = float((diff / denom).item())
        if rel_diff >= self.thresh:
            return None
        st["consec_skips"] += 1
        with self._lock:
            self._stats.steps_total += 1
            self._stats.steps_cached += 1
        return b0_snap + st["cached_residual"].to(device=b0_snap.device, dtype=b0_snap.dtype)

    def _commit_step(
        self,
        st: dict[str, Any],
        b0_snap: torch.Tensor,
        h_tail: torch.Tensor,
        step_idx: int,
        total_steps: int | None,
        cur_weight_sig: tuple[Any, ...],
    ) -> torch.Tensor:
        is_final_step = total_steps is not None and step_idx >= max(0, total_steps - 1)
        if is_final_step:
            st["prev_b0"] = None
            st["cached_residual"] = None
            st["weight_sig"] = None
        else:
            st["prev_b0"] = b0_snap
            st["cached_residual"] = (h_tail - b0_snap).detach().clone()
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
            b0 = run_block0_fn(h)
            return run_tail_fn(b0)

        st, step_idx, total_steps, in_tail, cur_weight_sig = self._prepare_step_state(self.dm, opts)
        b0_out = run_block0_fn(h)
        b0_snap = b0_out.detach().clone()
        cached_out = self._try_reuse_cached(st, b0_snap, step_idx, in_tail, cur_weight_sig)
        if cached_out is not None:
            return cached_out
        h_tail = run_tail_fn(b0_out)
        return self._commit_step(st, b0_snap, h_tail, step_idx, total_steps, cur_weight_sig)

    def _wrapped_run_blocks(self, dm_self: Any, h: Any, t_emb: Any, mod_segments: Any, layout: Any, transformer_options: dict[str, Any]):
        blocks_list = self._adapter.all_blocks() if dm_self is self.dm else find_block_containers(dm_self)[1]
        if self.thresh <= 0.0 or len(blocks_list) <= 1:
            orig_fn = getattr(dm_self, "_orbit_step_cache_orig_run_blocks", self._orig_run_blocks)
            return orig_fn(h, t_emb, mod_segments, layout, transformer_options)

        import comfy.ldm.minimax.model as mm_model
        from .streaming import _cuda_device_ctx

        st, step_idx, total_steps, in_tail, cur_weight_sig = self._prepare_step_state(dm_self, transformer_options)

        streamer = getattr(dm_self, "_orbit_block_streamer", None)
        dev_ctx = (
            _cuda_device_ctx(streamer.device if getattr(streamer, "is_cuda", False) else None)
            if streamer is not None
            else _cuda_device_ctx(h.device if h.is_cuda else None)
        )

        with dev_ctx:
            device = h.device
            rope_freqs = mm_model.rope_rotation_table(dm_self.rope_freqs(layout.position_ids, device), h.dtype)
            if streamer is not None:
                b0_out = streamer.run_single_block(
                    0,
                    lambda idx, blk: self._run_block_single(
                        blk, idx, h, t_emb, mod_segments, rope_freqs, transformer_options, layout=layout
                    ),
                )
                prefetch_queue = None
            else:
                import comfy.model_prefetch

                prefetch_queue = comfy.model_prefetch.make_prefetch_queue(blocks_list, device, transformer_options)
                # Always run block 0 faithfully to measure relative dynamics
                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, blocks_list[0], malloc_scope="block")
                b0_out = self._run_block_single(
                    blocks_list[0], 0, h, t_emb, mod_segments, rope_freqs, transformer_options, layout=layout
                )

            # CRITICAL: `_mod_gate` mutates `h` in place across blocks[1:]. Clone b0_out NOW before tail executes!
            b0_snap = b0_out.detach().clone()
            cached_out = self._try_reuse_cached(st, b0_snap, step_idx, in_tail, cur_weight_sig)
            if cached_out is not None:
                if streamer is None:
                    import comfy.model_prefetch

                    if isinstance(prefetch_queue, list) and len(prefetch_queue) > 1:
                        prefetch_queue[:] = [prefetch_queue[0], None]
                    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
                return cached_out

            # Cache miss / warmup / tail: run blocks[1:] cleanly (streamed when active) and store fresh residual
            h_tail = b0_out
            if streamer is not None:
                def _run_tail(idx: int, blk: Any) -> None:
                    nonlocal h_tail
                    h_tail = self._run_block_single(
                        blk, idx, h_tail, t_emb, mod_segments, rope_freqs, transformer_options, layout=layout
                    )

                streamer.step_blocks(_run_tail, start_idx=1)
            else:
                import comfy.model_prefetch

                for idx in range(1, len(blocks_list)):
                    blk = blocks_list[idx]
                    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, blk, malloc_scope="block")
                    h_tail = self._run_block_single(
                        blk, idx, h_tail, t_emb, mod_segments, rope_freqs, transformer_options, layout=layout
                    )
                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")

            return self._commit_step(st, b0_snap, h_tail, step_idx, total_steps, cur_weight_sig)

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
) -> DenseStepCache:
    """Install and return an active `DenseStepCache` handle on `model_patcher`."""
    return DenseStepCache(
        model_patcher,
        thresh=thresh,
        warmup_steps=warmup_steps,
        tail_steps=tail_steps,
        max_consecutive_skips=max_consecutive_skips,
        total_steps=total_steps,
    ).install()

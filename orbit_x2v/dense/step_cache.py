"""First-Block Residual DiT Step-Cache for Dense MiniMax-H3 (in-place _mod_gate safe)."""

from __future__ import annotations

import sys
import threading
import types
import weakref
from dataclasses import dataclass
from typing import Any

import torch


def _inference_full_checksum(t: torch.Tensor) -> torch.Tensor:
    """Position-weighted full-tensor checksum with O(n/1024) auxiliary memory."""
    with torch.no_grad():
        flat = t.reshape(-1)
        if flat.is_complex():
            flat = torch.view_as_real(flat).reshape(-1)
        elif flat.dtype.is_floating_point and flat.element_size() == 1:
            flat = flat.contiguous().view(torch.uint8)
        n = int(flat.numel())
        if n == 0:
            return torch.zeros((), dtype=torch.float64, device=t.device)

        total = torch.zeros((), dtype=torch.float64, device=t.device)
        cols = 1024
        rows = n // cols
        main_n = rows * cols
        if rows > 0:
            mat = flat[:main_n].reshape(rows, cols)
            row_sums = mat.sum(dim=1, dtype=torch.float64)
            col_sums = mat.sum(dim=0, dtype=torch.float64)
            row_weights = torch.arange(rows, device=t.device, dtype=torch.float64) * float(cols)
            col_weights = torch.arange(1, cols + 1, device=t.device, dtype=torch.float64)
            total = total + (row_sums * row_weights).sum() + (col_sums * col_weights).sum()
        if main_n < n:
            rem = flat[main_n:]
            rem_weights = torch.arange(main_n + 1, n + 1, device=t.device, dtype=torch.float64)
            total = total + (rem.to(dtype=torch.float64) * rem_weights).sum()
        return total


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
        if not hasattr(self.dm, "_run_blocks") or not hasattr(self.dm, "blocks"):
            raise ValueError("DenseStepCache requires a MiniMax-H3 diffusion_model with _run_blocks and blocks")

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
        self._orig_run_blocks = getattr(self.dm, "_orbit_step_cache_orig_run_blocks", self.dm._run_blocks)
        self._tls = threading.local()
        self._stats = StepCacheStats()
        self._lock = threading.Lock()
        self._installed = False

    def _current_weight_sig(self, dm_self: Any) -> tuple[Any, ...]:
        m_obj = self._model_ref() if self._model_ref is not None else None
        streamer = getattr(dm_self, "_orbit_block_streamer", None)
        blocks_all = getattr(dm_self, "blocks", ())
        if streamer is not None:
            keep_n = max(1, int(getattr(streamer, "keep", 0)))
            blocks_to_check = blocks_all[1:keep_n]
        else:
            blocks_to_check = blocks_all[1:]
        tail_versions: list[tuple[int, int, int, int, int, int]] = []
        inf_acc: dict[str, torch.Tensor] = {}
        inf_idx = 0

        def _record_tensor_obj(t_obj: Any) -> None:
            nonlocal inf_idx
            if not isinstance(t_obj, torch.Tensor):
                return
            is_inf = getattr(t_obj, "is_inference", None)
            if callable(is_inf) and is_inf():
                inf_idx += 1
                contrib = _inference_full_checksum(t_obj) * float(inf_idx)
                dk = str(t_obj.device)
                inf_acc[dk] = contrib if dk not in inf_acc else (inf_acc[dk] + contrib)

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
        inf_sig = tuple((dk, float(inf_acc[dk].item())) for dk in sorted(inf_acc.keys())) if inf_acc else ()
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

    def _wrapped_run_blocks(self, dm_self: Any, h: Any, t_emb: Any, mod_segments: Any, layout: Any, transformer_options: dict[str, Any]):
        if self.thresh <= 0.0 or len(dm_self.blocks) <= 1:
            orig_fn = getattr(dm_self, "_orbit_step_cache_orig_run_blocks", self._orig_run_blocks)
            return orig_fn(h, t_emb, mod_segments, layout, transformer_options)

        import comfy.ldm.minimax.model as mm_model
        from .streaming import _cuda_device_ctx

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

        streamer = getattr(dm_self, "_orbit_block_streamer", None)
        dev_ctx = (
            _cuda_device_ctx(streamer.device if getattr(streamer, "is_cuda", False) else None)
            if streamer is not None
            else _cuda_device_ctx(h.device if h.is_cuda else None)
        )

        with dev_ctx:
            device = h.device
            rope_freqs = mm_model.rope_rotation_table(dm_self.rope_freqs(layout.position_ids, device), h.dtype)
            blocks_list = list(dm_self.blocks)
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

            can_skip = (
                step_idx >= self.warmup_steps
                and not in_tail
                and st["prev_b0"] is not None
                and st["cached_residual"] is not None
                and st.get("weight_sig") == cur_weight_sig
                and st["consec_skips"] < self.max_consecutive_skips
                and st["prev_b0"].shape == b0_snap.shape
            )

            if can_skip:
                prev_b0 = st["prev_b0"].to(device=b0_snap.device, dtype=b0_snap.dtype)
                diff = (b0_snap - prev_b0).float().abs().mean()
                denom = b0_snap.float().abs().mean().clamp(min=1e-6)
                rel_diff = float((diff / denom).item())
                if rel_diff < self.thresh:
                    st["consec_skips"] += 1
                    if streamer is None:
                        import comfy.model_prefetch

                        if isinstance(prefetch_queue, list) and len(prefetch_queue) > 1:
                            prefetch_queue[:] = [prefetch_queue[0], None]
                        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
                    out = b0_snap + st["cached_residual"].to(device=b0_snap.device, dtype=b0_snap.dtype)
                    with self._lock:
                        self._stats.steps_total += 1
                        self._stats.steps_cached += 1
                    return out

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

    def install(self) -> "DenseStepCache":
        if not self._installed:
            cache = self

            def _bound_run(dm_self: Any, h: Any, t_emb: Any, mod_segments: Any, layout: Any, transformer_options: dict[str, Any]):
                return cache._wrapped_run_blocks(dm_self, h, t_emb, mod_segments, layout, transformer_options)

            self.dm._orbit_weight_epoch = int(getattr(self.dm, "_orbit_weight_epoch", 0))
            _ensure_comfy_hook_epoch_bump()
            self.dm._orbit_step_cache_orig_run_blocks = self._orig_run_blocks
            self.dm._run_blocks = types.MethodType(_bound_run, self.dm)
            self._installed = True
        return self

    def uninstall(self) -> None:
        if self._installed:
            restore_fn = getattr(self.dm, "_orbit_step_cache_orig_run_blocks", self._orig_run_blocks)
            if hasattr(self.dm, "_orbit_step_cache_orig_run_blocks"):
                delattr(self.dm, "_orbit_step_cache_orig_run_blocks")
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

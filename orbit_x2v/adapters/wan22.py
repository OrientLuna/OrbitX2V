"""Wan2.2 MoE dual-expert (high-noise / low-noise) adapter for OrbitX2V."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import gc
import time
from dataclasses import dataclass
from typing import Any, Literal

import torch

from ..dense.runner import resolve_keep_gpu_blocks
from ..dense.streaming import (
    FixedSlotBlockStreamer,
    _find_block_container,
    _measure_module_tree_bytes,
    _move_module_to_device,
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


def _extract_vace_signature(args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor | None:
    """Extract a lightweight FP32 CPU/device signature tensor from VACE forward inputs."""
    candidates: list[Any] = []
    for key in ("vace_context", "x", "hidden_states", "context", "t", "timestep"):
        if key in kwargs:
            candidates.append(kwargs[key])
    candidates.extend(args)
    candidates.extend(kwargs.values())

    parts: list[torch.Tensor] = []
    for item in candidates:
        if torch.is_tensor(item) and item.numel() > 0:
            flat = item.detach().reshape(-1)
            if flat.is_floating_point():
                if flat.numel() > 256:
                    stride = max(1, flat.numel() // 256)
                    flat = flat[::stride][:256]
                parts.append(flat.to(dtype=torch.float32))
                if len(parts) >= 2:
                    break
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return torch.cat([p.to(device=parts[0].device) for p in parts], dim=0)


class VaceHintStepCache:
    """Conservative step cache for ``WanModel.forward_vace`` / ``VaceWanModel.forward_vace`` control hints.

    Guarantees full recomputation during warmup steps, cooldown steps, immediately after an
    expert boundary switch, or whenever input relative-L1 drift meets/exceeds ``threshold``.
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
    ) -> None:
        self.threshold = float(threshold)
        self.warmup_steps = max(0, int(warmup_steps))
        self.cooldown_steps = max(0, int(cooldown_steps))
        self.total_steps = int(total_steps) if total_steps is not None else None
        self.cpu_offload = bool(cpu_offload)
        self.pin_cpu_cache = bool(pin_cpu_cache)

        self.step_index: int = 0
        self.last_expert_name: str | None = None
        self._cached_hints: Any = None
        self._cached_sig: torch.Tensor | None = None
        self._cached_device: torch.device | None = None
        self.hits: int = 0
        self.misses: int = 0

    def reset(self, total_steps: int | None = None) -> None:
        self.step_index = 0
        self.last_expert_name = None
        self._cached_hints = None
        self._cached_sig = None
        self._cached_device = None
        if total_steps is not None:
            self.total_steps = int(total_steps)

    def invalidate(self) -> None:
        self._cached_hints = None
        self._cached_sig = None
        self._cached_device = None

    def should_reuse(
        self,
        sig: torch.Tensor | None,
        *,
        expert_name: str | None = None,
        step_idx: int | None = None,
    ) -> bool:
        idx = self.step_index if step_idx is None else int(step_idx)
        if self.threshold <= 0.0:
            return False
        if idx < self.warmup_steps:
            return False
        if self.total_steps is not None and self.cooldown_steps > 0 and idx >= (self.total_steps - self.cooldown_steps):
            return False
        if self.last_expert_name is not None and expert_name != self.last_expert_name:
            return False
        if self._cached_hints is None or self._cached_sig is None or sig is None:
            return False
        if sig.shape != self._cached_sig.shape:
            return False
        sig_cpu = sig.detach().to(device="cpu", dtype=torch.float32)
        ref_cpu = self._cached_sig.detach().to(device="cpu", dtype=torch.float32)
        denom = float(ref_cpu.abs().sum().item())
        if denom < 1e-6:
            return float((sig_cpu - ref_cpu).abs().sum().item()) < self.threshold * 1e-6
        rel_drift = float((sig_cpu - ref_cpu).abs().sum().item()) / denom
        return rel_drift < self.threshold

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
                cur_step = cache.step_index
                if cache.should_reuse(sig, expert_name=expert_name, step_idx=cur_step):
                    cache.hits += 1
                    cache.step_index += 1
                    cache.last_expert_name = expert_name
                    restore_dev = _infer_tree_device(args) or _infer_tree_device(kwargs) or cache._cached_device
                    return _clone_hint_tree(cache._cached_hints, target_device=restore_dev)

                cache.misses += 1
                out = orig(*args, **kwargs)
                cache._cached_device = _infer_tree_device(out) or _infer_tree_device(args) or _infer_tree_device(kwargs)
                store_dev = torch.device("cpu") if cache.cpu_offload else None
                cache._cached_hints = _clone_hint_tree(
                    out,
                    target_device=store_dev,
                    pin_memory=cache.pin_cpu_cache,
                )
                cache._cached_sig = sig.detach().to(device="cpu", dtype=torch.float32).clone() if sig is not None else None
                cache.last_expert_name = expert_name
                cache.step_index += 1
                return out

            mod._orbit_vace_restore = ("method", had_instance_attr, saved_instance_attr)
            mod._orbit_vace_wrapped = True
            mod.forward_vace = _wrapped_forward_vace
            return True

        vace_blocks = getattr(mod, "vace_blocks", None)
        if vace_blocks is None or len(vace_blocks) == 0:
            return False

        cache = self
        restores: list[tuple[Any, bool, Any]] = []
        step_ctx: dict[str, Any] = {"hit": False, "sig": None, "blocks": {}, "restore_dev": None}

        for blk_idx, vb in enumerate(vace_blocks):
            orig_vb = getattr(vb, "forward", None)
            if not callable(orig_vb):
                continue
            had_attr = "forward" in getattr(vb, "__dict__", {})
            saved_attr = vb.__dict__.get("forward") if had_attr else None
            restores.append((vb, had_attr, saved_attr))

            def _make_vb_wrapper(idx: int, fn: Any):
                def _wrapped_vb(*args: Any, **kwargs: Any) -> Any:
                    if idx == 0:
                        # Prefer latent/timestep signature (x, e) for drift detection across steps.
                        sig = _extract_vace_signature((), {k: kwargs[k] for k in ("x", "e") if k in kwargs})
                        if sig is None:
                            sig = _extract_vace_signature(args, kwargs)
                        cur_step = cache.step_index
                        if cache.should_reuse(sig, expert_name=expert_name, step_idx=cur_step) and isinstance(
                            cache._cached_hints, dict
                        ):
                            cache.hits += 1
                            cache.step_index += 1
                            cache.last_expert_name = expert_name
                            step_ctx["hit"] = True
                            step_ctx["sig"] = sig
                            step_ctx["blocks"] = cache._cached_hints
                            step_ctx["restore_dev"] = (
                                _infer_tree_device(args) or _infer_tree_device(kwargs) or cache._cached_device
                            )
                        else:
                            cache.misses += 1
                            cache.step_index += 1
                            cache.last_expert_name = expert_name
                            step_ctx["hit"] = False
                            step_ctx["sig"] = (
                                sig.detach().to(device="cpu", dtype=torch.float32).clone() if sig is not None else None
                            )
                            step_ctx["blocks"] = {}
                            step_ctx["restore_dev"] = _infer_tree_device(args) or _infer_tree_device(kwargs)
                            cache._cached_hints = step_ctx["blocks"]
                            cache._cached_sig = step_ctx["sig"]

                    if step_ctx["hit"] and idx in step_ctx["blocks"]:
                        return _clone_hint_tree(step_ctx["blocks"][idx], target_device=step_ctx["restore_dev"])

                    out = fn(*args, **kwargs)
                    out_dev = _infer_tree_device(out)
                    if out_dev is not None:
                        cache._cached_device = out_dev
                    elif cache._cached_device is None:
                        cache._cached_device = step_ctx["restore_dev"]
                    store_dev = torch.device("cpu") if cache.cpu_offload else None
                    step_ctx["blocks"][idx] = _clone_hint_tree(
                        out,
                        target_device=store_dev,
                        pin_memory=cache.pin_cpu_cache,
                    )
                    return out

                return _wrapped_vb

            vb.forward = _make_vb_wrapper(blk_idx, orig_vb)

        if not restores:
            return False
        mod._orbit_vace_restore = ("blocks", restores)
        mod._orbit_vace_wrapped = True
        return True

    @staticmethod
    def restore_vace_forward(mod: Any) -> None:
        if not getattr(mod, "_orbit_vace_wrapped", False):
            return
        restore_spec = getattr(mod, "_orbit_vace_restore", None)
        if isinstance(restore_spec, tuple) and restore_spec:
            kind = restore_spec[0]
            if kind == "method" and len(restore_spec) == 3:
                _, had_instance_attr, saved_instance_attr = restore_spec
                if had_instance_attr:
                    mod.forward_vace = saved_instance_attr
                else:
                    getattr(mod, "__dict__", {}).pop("forward_vace", None)
            elif kind == "blocks" and len(restore_spec) == 2:
                for vb, had_attr, saved_attr in restore_spec[1]:
                    if had_attr:
                        vb.forward = saved_attr
                    else:
                        getattr(vb, "__dict__", {}).pop("forward", None)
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
        high_noise_expert: torch.nn.Module,
        low_noise_expert: torch.nn.Module,
        config: Wan22DualExpertConfig | None = None,
        *,
        device: str | torch.device | None = None,
        pin_host: bool = True,
        total_steps: int | None = None,
    ) -> None:
        self.experts: dict[Literal["high", "low"], torch.nn.Module] = {
            "high": high_noise_expert,
            "low": low_noise_expert,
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
        self._vace_cache = VaceHintStepCache(
            threshold=self.config.vace_stepcache_threshold,
            warmup_steps=self.config.vace_stepcache_warmup_steps,
            cooldown_steps=self.config.vace_stepcache_cooldown_steps,
            total_steps=total_steps,
            cpu_offload=self._resolve_vace_stepcache_cpu_offload(),
        )
        self._prefetch_executor: ThreadPoolExecutor | None = None
        self._prefetch_future: Future[Any] | None = None
        self._pinned_experts: set[str] = set()
        self._resident_experts: set[Literal["high", "low"]] = set()
        self.vace_resident_bytes: int = 0

        self.handoff_count = 0
        self.handoff_evictions = 0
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
        }

    def _resolve_vace_stepcache_cpu_offload(self) -> bool:
        mode = self.config.vace_stepcache_cpu_offload
        if isinstance(mode, bool):
            return mode
        return not self._should_co_reside_experts()

    def _should_co_reside_experts(self) -> bool:
        mode = self.config.dual_expert_co_resident
        if mode is True:
            return True
        if mode is False:
            return False
        if self.config.keep_gpu_blocks is not None:
            for exp in self.experts.values():
                _, blks = _find_block_container(exp)
                n_blks = len(blks) if blks is not None else 0
                if n_blks > 0 and int(self.config.keep_gpu_blocks) < n_blks:
                    return False
        hi_bytes = _measure_module_tree_bytes(self.experts["high"])
        lo_bytes = _measure_module_tree_bytes(self.experts["low"])
        total_gib = float(hi_bytes + lo_bytes) / (1024.0**3)
        return (total_gib + float(self.config.co_resident_reserve_gb)) <= float(self.config.vram_budget_gb)

    def select_expert(self, timestep: float | torch.Tensor) -> Literal["high", "low"]:
        t_val = float(timestep.reshape(-1)[0].item()) if torch.is_tensor(timestep) else float(timestep)
        return "high" if t_val >= self.boundary_timestep else "low"

    def _schedule_prefetch_other(self, active_target: Literal["high", "low"]) -> None:
        if not (self.pin_host and self.config.prefetch_next_expert_pinned):
            return
        other: Literal["high", "low"] = "low" if active_target == "high" else "high"
        if other in self._pinned_experts:
            return
        if self._prefetch_executor is None:
            self._prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wan22-pin")

        def _pin_cpu_fixed() -> None:
            mod = self.experts[other]
            vace_mod = getattr(mod, "vace_blocks", None)
            target_mods = [vace_mod] if vace_mod is not None else [mod]
            for tree in target_mods:
                for sub in tree.modules():
                    for pname, p in list(sub._parameters.items()):
                        if p is not None and p.device.type == "cpu" and not p.is_pinned():
                            try:
                                sub._parameters[pname] = torch.nn.Parameter(
                                    p.data.pin_memory(), requires_grad=False
                                )
                            except Exception:
                                pass
                    for bname, b in list(sub._buffers.items()):
                        if b is not None and b.device.type == "cpu" and not b.is_pinned():
                            try:
                                sub._buffers[bname] = b.pin_memory()
                            except Exception:
                                pass
            self._pinned_experts.add(other)

        self._prefetch_future = self._prefetch_executor.submit(_pin_cpu_fixed)

    def _deactivate_current(self, *, evict_weights: bool = True) -> None:
        if self._active_name is None:
            return
        mod = self.experts[self._active_name]
        VaceHintStepCache.restore_vace_forward(mod)
        if evict_weights:
            if self._active_streamer is not None:
                self._active_streamer.close()
                self._active_streamer = None
            if self.device.type != "cpu":
                _move_module_to_device(mod, torch.device("cpu"))
                gc.collect()
                self.runtime.empty_cache()
            self._resident_experts.discard(self._active_name)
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

        mod = self.experts[target]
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
                _move_module_to_device(mod, self.device)
                self._active_streamer = None
                if co_reside:
                    self._resident_experts.add(target)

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
        target = self.select_expert(timestep)
        self._activate(target)
        if target == "high":
            self.high_steps += 1
        else:
            self.low_steps += 1

        mod = self.experts[target]
        st = self._active_streamer
        out = mod(*args, **kwargs)
        if st is not None and self.has_streams and st.keep < st.n_blocks and st.copy_stream is not None:
            cur = self.runtime.current_stream(self.device)
            if cur is not None:
                cur.wait_stream(st.copy_stream)
        return out

    __call__ = forward

    def close(self) -> None:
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
                mod = self.experts[exp_name]
                VaceHintStepCache.restore_vace_forward(mod)
                if self.device.type != "cpu":
                    _move_module_to_device(mod, torch.device("cpu"))
            self._resident_experts.clear()
            if self.device.type != "cpu":
                gc.collect()
                self.runtime.empty_cache()

    def __enter__(self) -> "Wan22DualExpertAdapter":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

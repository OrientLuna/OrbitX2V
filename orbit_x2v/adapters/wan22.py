"""Wan2.2 MoE dual-expert (high-noise / low-noise) adapter for OrbitX2V."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Any, Literal

import torch

from ..dense.runner import resolve_keep_gpu_blocks
from ..dense.streaming import (
    FixedSlotBlockStreamer,
    _find_block_container,
    _move_module_to_device,
    install_sequence_chunked_mlp,
    measure_model_block_bytes,
)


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

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.boundary_ratio) <= 1.0):
            raise ValueError(f"boundary_ratio must be in [0, 1], got {self.boundary_ratio}")
        if int(self.num_train_timesteps) <= 0:
            raise ValueError(f"num_train_timesteps must be > 0, got {self.num_train_timesteps}")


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

        self.handoff_count = 0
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
            "handoff_ms": list(self.handoff_ms),
            "high_steps": self.high_steps,
            "low_steps": self.low_steps,
            "vram_budget_gb": float(self.config.vram_budget_gb),
        }

    def select_expert(self, timestep: float | torch.Tensor) -> Literal["high", "low"]:
        t_val = float(timestep.reshape(-1)[0].item()) if torch.is_tensor(timestep) else float(timestep)
        return "high" if t_val >= self.boundary_timestep else "low"

    def _deactivate_current(self) -> None:
        if self._active_name is None:
            return
        mod = self.experts[self._active_name]
        if self._active_streamer is not None:
            self._active_streamer.close()
            self._active_streamer = None
        if self.device.type != "cpu":
            _move_module_to_device(mod, torch.device("cpu"))
            gc.collect()
            self.runtime.empty_cache()
        self._active_name = None

    def _activate(self, target: Literal["high", "low"]) -> None:
        if self._active_name == target:
            return
        t0 = time.perf_counter()
        was_active = self._active_name is not None
        if was_active:
            self._deactivate_current()

        mod = self.experts[target]
        if int(self.config.mlp_chunk_size) > 0:
            install_sequence_chunked_mlp(mod, chunk_size=int(self.config.mlp_chunk_size))

        _, blocks = _find_block_container(mod)
        n_blocks = len(blocks) if blocks is not None else 0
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

        if n_blocks > 0 and keep < n_blocks:
            # FixedSlotBlockStreamer installs generic forward pre/post hooks automatically for non-_run_blocks DiTs.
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

        self._active_name = target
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
        self._deactivate_current()

    def __enter__(self) -> "Wan22DualExpertAdapter":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

"""Adaptive First-Block Residual Step Cache tailored to Video DiT-MoE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass
class _BranchCacheState:
    prev_b0_out: Optional[torch.Tensor] = None
    cached_residual: Optional[torch.Tensor] = None
    accum_delta: float = 0.0
    consecutive_skips: int = 0


class AdaptiveStepCache:
    """First-block temporal residual cache across diffusion timesteps (TeaCache/FBCache style).

    Runs Block 0 at every step to observe feature-velocity drift `rel_l1`. Inside the stable
    middle diffusion window `[warmup_steps, total_steps - tail_steps)`, if cumulative drift
    stays below `thresh` and `consecutive_skips < max_consecutive_skips`, reuses the cached
    post-Block-0 residual `out_48 - b0_out` and skips Blocks 1..47 (eliminating both cold
    PCIe expert streaming and 47 MoE/Attention blocks). Separate states are kept per CFG branch
    (`cond` vs `uncond`).
    """

    def __init__(
        self,
        *,
        thresh: float = 0.0,
        warmup_steps: int = 4,
        tail_steps: int = 3,
        max_consecutive_skips: int = 2,
        offload_to_cpu: bool = False,
    ) -> None:
        self.thresh = float(thresh)
        self.warmup_steps = int(warmup_steps)
        self.tail_steps = int(tail_steps)
        self.max_consecutive_skips = int(max_consecutive_skips)
        self.offload_to_cpu = bool(offload_to_cpu)
        self.total_steps = 0
        self.num_branches = 1
        self._call_idx = 0
        self._branches: dict[int, _BranchCacheState] = {}
        self.reset(total_steps=0, num_branches=1)

    @property
    def enabled(self) -> bool:
        return self.thresh > 0.0

    def reset(self, *, total_steps: int, num_branches: int = 1) -> None:
        self.total_steps = int(total_steps)
        self.num_branches = max(1, int(num_branches))
        self._call_idx = 0
        self._branches = {b: _BranchCacheState() for b in range(self.num_branches)}
        self.stats: dict[str, Any] = {
            "total_passes": 0,
            "skipped_passes": 0,
            "computed_passes": 0,
            "rel_l1_trace": [],
        }

    def begin_forward(self) -> tuple[int, int]:
        step_idx = self._call_idx // self.num_branches
        branch_id = self._call_idx % self.num_branches
        self._call_idx += 1
        self.stats["total_passes"] += 1
        return step_idx, branch_id

    def should_skip(self, step_idx: int, branch_id: int, b0_out: torch.Tensor) -> bool:
        if not self.enabled:
            return False
        st = self._branches[branch_id]
        if st.prev_b0_out is None or st.cached_residual is None:
            return False

        in_window = self.warmup_steps <= step_idx < max(self.warmup_steps, self.total_steps - self.tail_steps)
        if self.offload_to_cpu and st.prev_b0_out.device != b0_out.device:
            prev_cmp = st.prev_b0_out.to(device=b0_out.device)
            denom = float(prev_cmp.abs().mean().item()) + 1e-6
            rel_l1 = float((b0_out - prev_cmp).abs().mean().item()) / denom
            del prev_cmp
        else:
            denom = float(st.prev_b0_out.abs().mean().item()) + 1e-6
            rel_l1 = float((b0_out - st.prev_b0_out).abs().mean().item()) / denom
        self.stats["rel_l1_trace"].append(
            {"step": step_idx, "branch": branch_id, "rel_l1": round(rel_l1, 5)}
        )

        can_skip = (
            in_window
            and (st.accum_delta + rel_l1) < self.thresh
            and st.consecutive_skips < self.max_consecutive_skips
        )
        if can_skip:
            st.accum_delta += rel_l1
            st.consecutive_skips += 1
            st.prev_b0_out = b0_out.detach().cpu() if self.offload_to_cpu else b0_out.detach()
            self.stats["skipped_passes"] += 1
            return True
        return False

    def get_cached_output(self, branch_id: int, b0_out: torch.Tensor) -> torch.Tensor:
        res = self._branches[branch_id].cached_residual
        assert res is not None
        if self.offload_to_cpu and res.device != b0_out.device:
            res = res.to(device=b0_out.device, dtype=b0_out.dtype)
        return b0_out + res

    def update(self, branch_id: int, b0_out: torch.Tensor, final_out: torch.Tensor) -> None:
        st = self._branches[branch_id]
        if self.offload_to_cpu:
            b0_cpu = b0_out.detach().cpu()
            fin_cpu = final_out.detach().cpu()
            st.prev_b0_out = b0_cpu
            st.cached_residual = fin_cpu - b0_cpu
        else:
            st.prev_b0_out = b0_out.detach()
            st.cached_residual = (final_out - b0_out).detach()
        st.accum_delta = 0.0
        st.consecutive_skips = 0
        self.stats["computed_passes"] += 1

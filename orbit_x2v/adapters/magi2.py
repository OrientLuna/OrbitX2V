"""MAGI-2 Multi-Head Latent MoE (NVFP4) single-GPU & dual-GPU pipeline adapters for OrbitX2V."""

from __future__ import annotations

import gc
import json
import os
import threading
import types
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import psutil
import torch
import torch.nn as nn

try:
    from safetensors import safe_open
except ImportError:
    safe_open = None  # type: ignore[assignment]


def _require_safe_open():
    if safe_open is None:
        raise ImportError(
            "safetensors is required to load MAGI-2 checkpoints. Install it via `pip install safetensors`."
        )
    return safe_open

from ..kernels_nvfp4 import triton_tiered_nvfp4_mh_moe_fwd, unswizzle_nvfp4_to_device_layout
from ..pinned_memory import ExactPinnedPool, fadvise_dontneed, malloc_trim
from ..step_cache import AdaptiveStepCache


def _release_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_EXPERT_NAMES = ("W_gate", "W_up", "W_down")
_EXPERT_SUFFIXES = tuple(f"moe_mlp.{n}" for n in _EXPERT_NAMES)


def _align16(nbytes: int) -> int:
    return (nbytes + 15) & ~15


@dataclass(frozen=True)
class NVFP4SliceSpec:
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: torch.dtype


class Magi2NVFP4LayerPayload:
    """Split Tier-1 (GPU) + Tier-2 (Pinned Host Flat Buffer) payload for one MoE layer."""

    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        gpu_w: dict[str, torch.Tensor],
        gpu_bs: dict[str, torch.Tensor],
        gpu_s: dict[str, torch.Tensor],
        host_flat: torch.Tensor,
        cold_layout: dict[str, dict[str, NVFP4SliceSpec]],
        cold_flat_bytes: int,
        is_cold: torch.Tensor,
        src_row: torch.Tensor,
        gpu_bytes: int,
        is_active: Optional[torch.Tensor] = None,
        has_pruned_experts: bool = False,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.num_experts = int(num_experts)
        self.gpu_w = gpu_w
        self.gpu_bs = gpu_bs
        self.gpu_s = gpu_s
        self.host_flat = host_flat
        self.cold_layout = cold_layout
        self.cold_flat_bytes = int(cold_flat_bytes)
        self.is_cold = is_cold
        self.src_row = src_row
        self.gpu_bytes = int(gpu_bytes)
        self.is_active = is_active
        self.has_pruned_experts = bool(has_pruned_experts)


class Magi2NVFP4Store:
    """Manages per-layer Tier-1 GPU and Tier-2 PinnedArena NVFP4 expert storage for MAGI-2."""

    def __init__(
        self,
        layers: list[Magi2NVFP4LayerPayload],
        *,
        device: torch.device,
        moe_layer_indices: list[int],
        pinned_pool: Optional[ExactPinnedPool] = None,
    ) -> None:
        self.layers = layers
        self.device = device
        self.moe_layer_indices = moe_layer_indices
        self.layer_to_pos = {li: pos for pos, li in enumerate(moe_layer_indices)}
        self._pinned_pool = pinned_pool if pinned_pool is not None else ExactPinnedPool()

    @property
    def total_tier1_bytes(self) -> int:
        return sum(p.gpu_bytes for p in self.layers)

    @property
    def total_tier2_bytes(self) -> int:
        return sum(p.cold_flat_bytes for p in self.layers)

    def clear_tier1(self) -> None:
        for p in self.layers:
            for d in (p.gpu_w, p.gpu_bs, p.gpu_s):
                d.clear()
            p.gpu_bytes = 0
        _release_cuda_cache()

    def release_host(self) -> None:
        """Unregister exact-pinned Tier-2 host buffers and drop host references."""
        self._pinned_pool.unregister_all()
        for p in self.layers:
            p.host_flat = torch.empty((0,), dtype=torch.uint8)
            p.cold_flat_bytes = 0
        gc.collect()
        malloc_trim(0)


class Magi2StreamingEngine:
    """2-slot coalesced async H2D DMA ring + Fused Tiered NVFP4 Triton executor for MAGI-2."""

    def __init__(
        self,
        store: Magi2NVFP4Store,
        *,
        ring_layers: int = 2,
        deterministic: bool = True,
        block_t: int = 64,
        num_warps: int = 4,
        enable_routing_stats: bool = False,
        enable_timing: bool = False,
    ) -> None:
        self.store = store
        self.device = store.device
        self.deterministic = bool(deterministic)
        self.block_t = int(block_t)
        self.num_warps = int(num_warps)
        self.enable_routing_stats = bool(enable_routing_stats)
        self.enable_timing = bool(enable_timing)

        self._layer_start_events: dict[int, torch.cuda.Event] = {}
        self._pending_timing: list[
            tuple[int, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]
        ] = []
        self._accum_attn_ms: float = 0.0
        self._accum_h2d_stall_ms: float = 0.0
        self._accum_moe_ms: float = 0.0
        self._timed_layer_calls: int = 0

        self.num_moe_layers = len(store.layers)
        num_exp = store.layers[0].num_experts if store.layers else 0
        self.routing_counts: Optional[torch.Tensor] = (
            torch.zeros((self.num_moe_layers, num_exp), dtype=torch.int64)
            if (self.enable_routing_stats and num_exp > 0)
            else None
        )
        self.routing_calls = 0
        self.needs_cold_dma = [p.cold_flat_bytes > 0 for p in store.layers]
        self.max_cold_bytes = max((p.cold_flat_bytes for p in store.layers), default=0)
        self.ring_layers = int(ring_layers) if self.max_cold_bytes > 0 else 0
        self.copy_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=self.device) if self.ring_layers > 0 else None
        )

        self.ring_bufs: list[torch.Tensor] = []
        self.dma_done: list[torch.cuda.Event] = []
        self.compute_done: list[torch.cuda.Event] = []
        self._prefetched = [False for _ in store.layers]
        self._layer_views: list[
            tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]
        ] = []

        if self.ring_layers > 0:
            for _ in range(self.ring_layers):
                self.ring_bufs.append(
                    torch.empty((self.max_cold_bytes,), dtype=torch.uint8, device=self.device)
                )
                self.dma_done.append(torch.cuda.Event(enable_timing=False))
                self.compute_done.append(torch.cuda.Event(enable_timing=False))

            for pos, payload in enumerate(store.layers):
                if payload.cold_flat_bytes == 0:
                    self._layer_views.append(({}, {}, {}))
                    continue
                buf = self.ring_bufs[pos % self.ring_layers]
                cw: dict[str, torch.Tensor] = {}
                cbs: dict[str, torch.Tensor] = {}
                cs: dict[str, torch.Tensor] = {}
                for ename, parts in payload.cold_layout.items():
                    sp_q = parts["q"]
                    sp_bs = parts["bs"]
                    sp_s = parts["s"]
                    cw[ename] = buf[sp_q.offset : sp_q.offset + sp_q.nbytes].view(sp_q.dtype).view(sp_q.shape)
                    cbs[ename] = buf[sp_bs.offset : sp_bs.offset + sp_bs.nbytes].view(sp_bs.dtype).view(sp_bs.shape)
                    cs[ename] = buf[sp_s.offset : sp_s.offset + sp_s.nbytes].view(sp_s.dtype).view(sp_s.shape)
                self._layer_views.append((cw, cbs, cs))
        else:
            self._layer_views = [({}, {}, {}) for _ in store.layers]

    def reset_prefetch_state(self) -> None:
        self._prefetched = [False for _ in self.store.layers]
        self._layer_start_events.clear()

    def prefetch_pos(self, moe_pos: int) -> None:
        if moe_pos < 0 or moe_pos >= self.num_moe_layers:
            return
        if not self.needs_cold_dma[moe_pos] or self._prefetched[moe_pos]:
            return
        assert self.copy_stream is not None
        slot = moe_pos % self.ring_layers
        payload = self.store.layers[moe_pos]
        self.copy_stream.wait_event(self.compute_done[slot])
        with torch.cuda.stream(self.copy_stream):
            self.ring_bufs[slot][: payload.cold_flat_bytes].copy_(payload.host_flat, non_blocking=True)
            self.dma_done[slot].record(self.copy_stream)
        self._prefetched[moe_pos] = True

    def on_layer_start(self, moe_pos: int) -> None:
        if self.enable_timing and self.device.type == "cuda":
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_start.record(torch.cuda.current_stream(self.device))
            self._layer_start_events[moe_pos] = ev_start
        if self.ring_layers > 0 and self.needs_cold_dma[moe_pos] and not self._prefetched[moe_pos]:
            self.prefetch_pos(moe_pos)
        if moe_pos + 1 < self.num_moe_layers and self.ring_layers >= 2:
            self.prefetch_pos(moe_pos + 1)

    def on_layer_end(self, moe_pos: int) -> None:
        if self.ring_layers > 0 and self.needs_cold_dma[moe_pos] and self._prefetched[moe_pos]:
            slot = moe_pos % self.ring_layers
            self.compute_done[slot].record(torch.cuda.current_stream(self.device))
            self._prefetched[moe_pos] = False

    def run_moe(
        self,
        moe_pos: int,
        x_heads: torch.Tensor,
        gather_ids: torch.Tensor,
        probs: torch.Tensor,
        expert_offsets: torch.Tensor,
    ) -> torch.Tensor:
        use_cuda_timing = self.enable_timing and self.device.type == "cuda"
        cur_stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        ev_arrive: Optional[torch.cuda.Event] = None
        ev_dma_ready: Optional[torch.cuda.Event] = None
        if use_cuda_timing:
            assert cur_stream is not None
            ev_arrive = torch.cuda.Event(enable_timing=True)
            ev_arrive.record(cur_stream)

        if self.ring_layers > 0 and self.needs_cold_dma[moe_pos]:
            if not self._prefetched[moe_pos]:
                self.prefetch_pos(moe_pos)
            slot = moe_pos % self.ring_layers
            assert cur_stream is not None
            cur_stream.wait_event(self.dma_done[slot])

        if use_cuda_timing:
            assert cur_stream is not None
            ev_dma_ready = torch.cuda.Event(enable_timing=True)
            ev_dma_ready.record(cur_stream)

        payload = self.store.layers[moe_pos]
        if self.routing_counts is not None:
            self.routing_counts[moe_pos].add_(expert_offsets.diff().detach().to(device="cpu", dtype=torch.int64))
            self.routing_calls += 1
        cw, cbs, cs = self._layer_views[moe_pos]
        out = triton_tiered_nvfp4_mh_moe_fwd(
            x_heads,
            gather_ids,
            probs,
            expert_offsets,
            payload.gpu_w,
            payload.gpu_bs,
            payload.gpu_s,
            cw if cw else None,
            cbs if cbs else None,
            cs if cs else None,
            payload.is_cold,
            payload.src_row,
            deterministic=self.deterministic,
            block_t=self.block_t,
            num_warps=self.num_warps,
        )

        if self.ring_layers > 0 and self.needs_cold_dma[moe_pos]:
            slot = moe_pos % self.ring_layers
            assert cur_stream is not None
            self.compute_done[slot].record(cur_stream)
            self._prefetched[moe_pos] = False

        if use_cuda_timing:
            assert cur_stream is not None and ev_arrive is not None and ev_dma_ready is not None
            ev_done = torch.cuda.Event(enable_timing=True)
            ev_done.record(cur_stream)
            ev_start = self._layer_start_events.pop(moe_pos, None)
            if ev_start is not None:
                self._pending_timing.append((moe_pos, ev_start, ev_arrive, ev_dma_ready, ev_done))

        return out

    def _flush_timing(self) -> None:
        if not self._pending_timing or self.device.type != "cuda":
            return
        torch.cuda.synchronize(self.device)
        for _, ev_start, ev_arrive, ev_dma_ready, ev_done in self._pending_timing:
            self._accum_attn_ms += float(ev_start.elapsed_time(ev_arrive))
            self._accum_h2d_stall_ms += float(ev_arrive.elapsed_time(ev_dma_ready))
            self._accum_moe_ms += float(ev_dma_ready.elapsed_time(ev_done))
            self._timed_layer_calls += 1
        self._pending_timing.clear()

    def timing_summary(self) -> dict[str, Any]:
        """Return per-layer Attention / H2D stall / MoE compute CUDA event timing summary."""
        if not self.enable_timing:
            return {"enabled": False}
        self._flush_timing()
        calls = self._timed_layer_calls
        total_ms = self._accum_attn_ms + self._accum_h2d_stall_ms + self._accum_moe_ms
        return {
            "enabled": True,
            "timed_layer_calls": calls,
            "total_attn_ms": round(self._accum_attn_ms, 2),
            "total_h2d_stall_ms": round(self._accum_h2d_stall_ms, 2),
            "total_moe_ms": round(self._accum_moe_ms, 2),
            "avg_layer_attn_ms": round(self._accum_attn_ms / max(calls, 1), 3),
            "avg_layer_h2d_stall_ms": round(self._accum_h2d_stall_ms / max(calls, 1), 3),
            "avg_layer_moe_ms": round(self._accum_moe_ms / max(calls, 1), 3),
            "h2d_stall_fraction": round(self._accum_h2d_stall_ms / max(total_ms, 1e-6), 4),
        }

    def routing_summary(self) -> dict[str, Any]:
        """Compute token-weighted Tier-1 hit rate and zero-activation cold fraction."""
        if self.routing_counts is None or self.num_moe_layers == 0:
            return {"enabled": False}
        counts = self.routing_counts.to(dtype=torch.float64)
        total_tokens = float(counts.sum().item())
        if total_tokens <= 0.0:
            return {"enabled": True, "total_routed_tokens": 0, "token_weighted_tier1_hit_rate": 0.0}

        cold_mask = torch.stack([(p.is_cold > 0).cpu() for p in self.store.layers], dim=0)
        resident_mask = ~cold_mask
        resident_tokens = float((counts * resident_mask.to(dtype=torch.float64)).sum().item())
        cold_count = int(cold_mask.sum().item())
        zero_cold = int(((counts == 0) & cold_mask).sum().item())
        per_layer_denom = counts.sum(dim=1).clamp_min(1.0)
        per_layer_hits = ((counts * resident_mask.to(dtype=torch.float64)).sum(dim=1) / per_layer_denom).tolist()
        return {
            "enabled": True,
            "routing_calls": self.routing_calls,
            "total_routed_tokens": int(total_tokens),
            "token_weighted_tier1_hit_rate": round(resident_tokens / total_tokens, 5),
            "zero_token_cold_fraction": round(zero_cold / max(cold_count, 1), 5),
            "per_layer_tier1_hit_rates": [round(float(x), 4) for x in per_layer_hits],
        }

    def export_routing_profile(self, path: str | Path) -> None:
        """Persist raw [num_moe_layers, num_experts] routing histogram to disk."""
        if self.routing_counts is None:
            raise RuntimeError("Routing stats were not enabled (set enable_routing_stats=True).")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "routing_counts": self.routing_counts.clone(),
                "moe_layer_indices": list(self.store.moe_layer_indices),
                "summary": self.routing_summary(),
            },
            out_path,
        )

    def release_ring(self) -> None:
        self.ring_bufs.clear()
        self._layer_views = [({}, {}, {}) for _ in self.store.layers]
        self.ring_layers = 0
        self.reset_prefetch_state()
        _release_cuda_cache()


def compute_magi2_tier1_slots_per_layer(
    *,
    vram_budget_gb: float,
    num_moe_layers: int = 36,
    experts_per_layer: int = 3072,
    num_heads: int = 12,
    backbone_gb: float = 9.942,
    activation_reserve_gb: Optional[float] = None,
    ring_layers: int = 2,
    bytes_per_expert: int = 552972,
) -> tuple[int, dict[str, float]]:
    """Solve for per-layer Tier-1 GPU resident expert count respecting ring + activation budget."""
    if activation_reserve_gb is None:
        activation_reserve_gb = 9.0 if vram_budget_gb >= 32.0 else 7.0
    gib = float(1024**3)
    budget_bytes = vram_budget_gb * gib
    base_non_expert = (backbone_gb + activation_reserve_gb) * gib
    full_layer_bytes = experts_per_layer * bytes_per_expert
    baseline_0_tier1 = base_non_expert + min(ring_layers, num_moe_layers) * full_layer_bytes
    avail_for_tier1 = max(0.0, budget_bytes - baseline_0_tier1)
    effective_layers = max(1, num_moe_layers - ring_layers)
    k_raw = int(avail_for_tier1 // (effective_layers * bytes_per_expert))
    k_clamped = max(0, min(experts_per_layer, k_raw))
    k_per_layer = (k_clamped // num_heads) * num_heads
    if k_per_layer == experts_per_layer:
        cold_per_layer = 0
        ring_gb = 0.0
    else:
        cold_per_layer = experts_per_layer - k_per_layer
        ring_gb = (ring_layers * cold_per_layer * bytes_per_expert) / gib
    tier1_gb = (num_moe_layers * k_per_layer * bytes_per_expert) / gib
    tier2_gb = (num_moe_layers * cold_per_layer * bytes_per_expert) / gib
    summary = {
        "vram_budget_gb": round(vram_budget_gb, 2),
        "backbone_gb": round(backbone_gb, 3),
        "activation_reserve_gb": round(activation_reserve_gb, 2),
        "tier1_experts_per_layer": k_per_layer,
        "cold_experts_per_layer": cold_per_layer,
        "tier1_gb": round(tier1_gb, 3),
        "ring_gb": round(ring_gb, 3),
        "tier2_pinned_gb": round(tier2_gb, 3),
        "projected_peak_vram_gb": round(backbone_gb + tier1_gb + ring_gb + activation_reserve_gb, 2),
    }
    return k_per_layer, summary


def plan_magi2_pruned_placement(
    priority_scores: torch.Tensor,
    *,
    vram_budget_gb: float,
    backbone_gb: float = 9.941,
    activation_reserve_gb: float = 12.0,
    num_heads: int = 12,
    ring_layers: int = 2,
    bytes_per_expert: int = 552972,
    keep_expert_fraction: float = 1.0,
    tier1_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Plan non-uniform Tier-1 placement with optional cold-tail expert pruning or Tier1-only mode."""
    if priority_scores.ndim != 2:
        raise ValueError(f"Expected 2D priority_scores [L, E], got shape {tuple(priority_scores.shape)}")
    L, E = int(priority_scores.shape[0]), int(priority_scores.shape[1])
    if L <= 0 or E <= 0:
        raise ValueError(f"Empty priority_scores shape: {(L, E)}")
    if not (0.0 < float(keep_expert_fraction) <= 1.0):
        raise ValueError(f"keep_expert_fraction must be in (0, 1], got {keep_expert_fraction}")

    gib = float(1024**3)
    avail_bytes = max(0.0, (float(vram_budget_gb) - float(backbone_gb) - float(activation_reserve_gb)) * gib)
    max_units = int(avail_bytes // bytes_per_expert)
    scores_f = priority_scores.detach().to(device="cpu", dtype=torch.float64).clamp_min(0.0)
    flat_scores = scores_f.reshape(-1)
    sorted_idx = torch.argsort(flat_scores, descending=True, stable=True)
    layer_of_sorted = torch.div(sorted_idx, E, rounding_mode="floor")

    if tier1_only:
        best_n = max(0, min(L * E, max_units))
        mask_flat = torch.zeros((L * E,), dtype=torch.bool)
        if best_n > 0:
            mask_flat[sorted_idx[:best_n]] = True
        resident_mask = mask_flat.view(L, E)
        active_mask = resident_mask.clone()
        max_cold = 0
        effective_ring = 0
    else:
        n_keep = (
            L * E
            if float(keep_expert_fraction) >= 1.0
            else max(1, min(L * E, int(round(L * E * float(keep_expert_fraction)))))
        )
        active_flat = torch.zeros((L * E,), dtype=torch.bool)
        active_flat[sorted_idx[:n_keep]] = True
        active_mask = active_flat.view(L, E)
        active_per_layer = active_mask.sum(dim=1)

        def _eval_mask_for_n(n_slots: int) -> tuple[torch.Tensor, int]:
            n_clamped = max(0, min(n_keep, int(n_slots)))
            mask = torch.zeros((L * E,), dtype=torch.bool)
            if n_clamped > 0:
                mask[sorted_idx[:n_clamped]] = True
            mask_2d = mask.view(L, E)
            max_cold_l = int((active_mask & ~mask_2d).sum(dim=1).max().item())
            return mask_2d, max_cold_l

        def _fits(n_slots: int) -> bool:
            if n_slots <= 0:
                max_cold_0 = int(active_per_layer.max().item())
                eff_r = ring_layers if max_cold_0 > 0 else 0
                return eff_r * max_cold_0 <= max_units
            counts = torch.bincount(layer_of_sorted[:n_slots], minlength=L)
            max_cold_l = int((active_per_layer - counts).max().item())
            eff_r = ring_layers if max_cold_l > 0 else 0
            return (n_slots + eff_r * max_cold_l) <= max_units

        if n_keep <= max_units:
            best_n = n_keep
        else:
            lo, hi = 0, min(n_keep, max_units)
            best_n = 0
            while lo <= hi:
                mid = (lo + hi) // 2
                if _fits(mid):
                    best_n = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            upper_check = min(n_keep, best_n + ring_layers + 2)
            for cand in range(best_n + 1, upper_check + 1):
                if _fits(cand):
                    best_n = cand

        resident_mask, max_cold = _eval_mask_for_n(best_n)
        effective_ring = ring_layers if max_cold > 0 else 0

    per_layer_res = resident_mask.sum(dim=1)
    cold_active_mask = active_mask & ~resident_mask
    total_cold = int(cold_active_mask.sum().item())
    tier1_gb = (best_n * bytes_per_expert) / gib
    ring_gb = (effective_ring * max_cold * bytes_per_expert) / gib
    tier2_gb = (total_cold * bytes_per_expert) / gib

    total_mass = float(scores_f.sum().item())
    if total_mass > 0.0:
        token_hit = float(scores_f[resident_mask].sum().item()) / total_mass
        active_mass = float(scores_f[active_mask].sum().item()) / total_mass
        k_unif, _ = compute_magi2_tier1_slots_per_layer(
            vram_budget_gb=vram_budget_gb,
            num_moe_layers=L,
            experts_per_layer=E,
            num_heads=num_heads,
            backbone_gb=backbone_gb,
            activation_reserve_gb=activation_reserve_gb,
            ring_layers=ring_layers,
            bytes_per_expert=bytes_per_expert,
        )
        uniform_hit = float(scores_f[:, :k_unif].sum().item()) / total_mass
    else:
        token_hit = 0.0
        active_mass = 0.0
        uniform_hit = 0.0

    summary: dict[str, Any] = {
        "vram_budget_gb": round(float(vram_budget_gb), 2),
        "backbone_gb": round(float(backbone_gb), 3),
        "activation_reserve_gb": round(float(activation_reserve_gb), 2),
        "total_tier1_experts": int(best_n),
        "active_experts": int(active_mask.sum().item()),
        "active_token_mass": round(active_mass, 5),
        "keep_expert_fraction": round(float(keep_expert_fraction), 4),
        "tier1_only": bool(tier1_only),
        "min_per_layer": int(per_layer_res.min().item()),
        "max_per_layer": int(per_layer_res.max().item()),
        "mean_per_layer": round(float(per_layer_res.float().mean().item()), 1),
        "token_weighted_hit_rate": round(token_hit, 5),
        "uniform_baseline_hit_rate": round(uniform_hit, 5),
        "tier1_gb": round(tier1_gb, 3),
        "ring_gb": round(ring_gb, 3),
        "tier2_pinned_gb": round(tier2_gb, 3),
        "projected_peak_vram_gb": round(float(backbone_gb) + tier1_gb + ring_gb + float(activation_reserve_gb), 2),
    }
    return resident_mask, active_mask, summary


def allocate_magi2_tier1_from_priority(
    priority_scores: torch.Tensor,
    *,
    vram_budget_gb: float,
    backbone_gb: float = 9.941,
    activation_reserve_gb: float = 12.0,
    num_heads: int = 12,
    ring_layers: int = 2,
    bytes_per_expert: int = 552972,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Allocate non-uniform global top-priority Tier-1 slots across MoE layers within VRAM budget."""
    resident_mask, _, summary = plan_magi2_pruned_placement(
        priority_scores,
        vram_budget_gb=vram_budget_gb,
        backbone_gb=backbone_gb,
        activation_reserve_gb=activation_reserve_gb,
        num_heads=num_heads,
        ring_layers=ring_layers,
        bytes_per_expert=bytes_per_expert,
        keep_expert_fraction=1.0,
        tier1_only=False,
    )
    return resident_mask, summary


def _resolve_preview_ckpt_dir(preview_ckpt_dir: str | Path) -> Path:
    ckpt_dir = Path(preview_ckpt_dir).resolve()
    if (ckpt_dir / "preview" / "model.safetensors.index.json").exists():
        ckpt_dir = ckpt_dir / "preview"
    index_path = ckpt_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing {index_path}")
    return ckpt_dir


def _parallel_load_tier0(
    ckpt_dir: Path,
    weight_map: dict[str, str],
    key_to_device: dict[str, torch.device],
    *,
    num_workers: int,
) -> dict[str, torch.Tensor]:
    """Load all non-expert Tier-0 tensors across shards in parallel."""
    by_shard: dict[str, list[str]] = defaultdict(list)
    for k in key_to_device:
        if k not in weight_map:
            raise KeyError(f"Missing non-expert key in checkpoint: {k}")
        by_shard[weight_map[k]].append(k)

    def _read_one_shard(item: tuple[str, list[str]]) -> dict[str, torch.Tensor]:
        shard_name, keys = item
        shard_path = ckpt_dir / shard_name
        out: dict[str, torch.Tensor] = {}
        with _require_safe_open()(str(shard_path), framework="pt") as handle:
            for k in keys:
                out[k] = handle.get_tensor(k).to(device=key_to_device[k])
        return out

    non_exp_state: dict[str, torch.Tensor] = {}
    workers = max(1, min(len(by_shard), int(num_workers)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_read_one_shard, sorted(by_shard.items())):
            non_exp_state.update(part)

    expert_shards = {sh for k, sh in weight_map.items() if any(suf in k for suf in _EXPERT_SUFFIXES)}
    if psutil.virtual_memory().available < 48 * (1024**3):
        for shard_name in by_shard:
            if shard_name not in expert_shards:
                fadvise_dontneed(ckpt_dir / shard_name)
    malloc_trim(0)

    use_ema_bias = (os.environ.get("MAGI2_ROUTER_BIAS_SOURCE") or "ema").strip().lower() != "main"
    if use_ema_bias:
        for k, val in list(non_exp_state.items()):
            if k.endswith("moe_mlp.router.expert_bias_ema"):
                bias_k = k[: -len("_ema")]
                if bias_k in non_exp_state:
                    non_exp_state[bias_k] = val.clone()
    return non_exp_state


def _prepare_one_moe_layer_cpu(
    *,
    ckpt_dir: Path,
    weight_map: dict[str, str],
    layer_idx: int,
    experts_per_layer: int,
    num_heads: int,
    k_tier1: int,
    priority: Optional[torch.Tensor],
    layer_resident_mask: Optional[torch.Tensor] = None,
    layer_active_mask: Optional[torch.Tensor] = None,
    pinned_pool: Optional[ExactPinnedPool] = None,
    pin_cold: bool = False,
) -> tuple[
    int,
    torch.Tensor,
    torch.Tensor,
    dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    torch.Tensor,
    dict[str, dict[str, NVFP4SliceSpec]],
    int,
    int,
]:
    """Read raw shard once, split Tier-1 vs Tier-2 BEFORE unswizzle, and unswizzle on CPU."""
    num_experts_per_head = experts_per_layer // num_heads
    if layer_resident_mask is not None:
        if layer_resident_mask.shape != (experts_per_layer,):
            raise ValueError(
                f"Expected layer_resident_mask shape {(experts_per_layer,)}, got {tuple(layer_resident_mask.shape)}"
            )
        gpu_mask = layer_resident_mask.detach().to(device="cpu", dtype=torch.bool).clone()
    else:
        gpu_mask = torch.zeros((experts_per_layer,), dtype=torch.bool)
        if k_tier1 >= experts_per_layer:
            gpu_mask.fill_(True)
        elif k_tier1 > 0:
            if priority is not None:
                _, top_idx = torch.topk(priority.float(), k=k_tier1, largest=True, sorted=True)
                gpu_mask[top_idx.cpu()] = True
            else:
                k_per_h = k_tier1 // num_heads
                for h in range(num_heads):
                    base = h * num_experts_per_head
                    gpu_mask[base : base + k_per_h] = True

    if layer_active_mask is not None:
        if layer_active_mask.shape != (experts_per_layer,):
            raise ValueError(
                f"Expected layer_active_mask shape {(experts_per_layer,)}, got {tuple(layer_active_mask.shape)}"
            )
        active = layer_active_mask.detach().to(device="cpu", dtype=torch.bool).clone()
        gpu_mask = gpu_mask & active
        cold_mask = (~gpu_mask) & active
    else:
        cold_mask = ~gpu_mask

    gpu_idx = torch.nonzero(gpu_mask, as_tuple=False).flatten()
    cold_idx = torch.nonzero(cold_mask, as_tuple=False).flatten()
    src_row = torch.zeros((experts_per_layer,), dtype=torch.int32)
    if gpu_idx.numel() > 0:
        src_row[gpu_idx] = torch.arange(gpu_idx.numel(), dtype=torch.int32)
    if cold_idx.numel() > 0:
        src_row[cold_idx] = torch.arange(cold_idx.numel(), dtype=torch.int32)

    prefix = f"block.layers.{layer_idx}.mlp.moe_mlp"
    shard_cache: dict[str, Any] = {}
    gpu_cpu: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    cold_tmp: dict[str, dict[str, torch.Tensor]] = {}
    gpu_bytes = 0

    try:
        for ename in _EXPERT_NAMES:
            w_key = f"{prefix}.{ename}.weight"
            bs_key = f"{prefix}.{ename}.weight_scale"
            s2_key = f"{prefix}.{ename}.weight_scale_2"

            def _load_key(key_name: str) -> torch.Tensor:
                sh = weight_map[key_name]
                if sh not in shard_cache:
                    shard_cache[sh] = _require_safe_open()(str(ckpt_dir / sh), framework="pt")
                return shard_cache[sh].get_tensor(key_name)

            w_f = _load_key(w_key)
            bs_f = _load_key(bs_key)
            s2_f = _load_key(s2_key)

            if gpu_idx.numel() > 0:
                if gpu_idx.numel() == experts_per_layer:
                    w_g, bs_g, s2_g = w_f, bs_f, s2_f
                else:
                    w_g = w_f.index_select(0, gpu_idx)
                    bs_g = bs_f.index_select(0, gpu_idx)
                    s2_g = s2_f.index_select(0, gpu_idx)
                gq, gbs, gs = unswizzle_nvfp4_to_device_layout(
                    w_g, bs_g, s2_g, chunk_experts=256, device="cpu"
                )
                gpu_cpu[ename] = (gq, gbs, gs)
                gpu_bytes += gq.numel() + gbs.numel() + gs.numel() * 4
                del w_g, bs_g, s2_g

            if cold_idx.numel() > 0:
                if cold_idx.numel() == experts_per_layer:
                    w_c, bs_c, s2_c = w_f, bs_f, s2_f
                else:
                    w_c = w_f.index_select(0, cold_idx)
                    bs_c = bs_f.index_select(0, cold_idx)
                    s2_c = s2_f.index_select(0, cold_idx)
                cq, cbs, cs = unswizzle_nvfp4_to_device_layout(
                    w_c, bs_c, s2_c, chunk_experts=256, device="cpu"
                )
                cold_tmp[ename] = {"q": cq, "bs": cbs, "s": cs}
                del w_c, bs_c, s2_c

            del w_f, bs_f, s2_f
    finally:
        shard_cache.clear()

    cold_layout: dict[str, dict[str, NVFP4SliceSpec]] = {}
    offset = 0
    if cold_idx.numel() > 0:
        for ename in _EXPERT_NAMES:
            cold_layout[ename] = {}
            for part in ("q", "bs", "s"):
                t = cold_tmp[ename][part]
                nb = t.numel() * t.element_size()
                cold_layout[ename][part] = NVFP4SliceSpec(
                    offset=offset, nbytes=nb, shape=tuple(t.shape), dtype=t.dtype
                )
                offset += _align16(nb)

    cold_flat_bytes = offset
    if cold_flat_bytes > 0:
        should_pin = bool(pin_cold and psutil.virtual_memory().available > cold_flat_bytes + (4 * 1024**3))
        if pinned_pool is not None:
            host_flat = pinned_pool.alloc(cold_flat_bytes, pin=should_pin)
        else:
            host_flat = torch.empty((cold_flat_bytes,), dtype=torch.uint8)
        for ename in _EXPERT_NAMES:
            for part in ("q", "bs", "s"):
                sp = cold_layout[ename][part]
                src = cold_tmp[ename][part].contiguous().view(-1).view(torch.uint8)
                host_flat[sp.offset : sp.offset + sp.nbytes].copy_(src)
        del cold_tmp
    else:
        host_flat = torch.empty((0,), dtype=torch.uint8)

    return layer_idx, gpu_mask, src_row, gpu_cpu, host_flat, cold_layout, cold_flat_bytes, gpu_bytes


def _build_store_parallel(
    *,
    ckpt_dir: Path,
    weight_map: dict[str, str],
    expert_layers: list[int],
    experts_per_layer: int,
    num_heads: int,
    k_tier1_per_layer: int,
    priority_scores: Optional[torch.Tensor],
    dev: torch.device,
    num_load_workers: int,
    pin_cold_memory: bool,
    resident_mask: Optional[torch.Tensor] = None,
    active_mask: Optional[torch.Tensor] = None,
) -> Magi2NVFP4Store:
    """Load, split, and unswizzle MoE layers in parallel across CPU workers, then place Tier-1 on dev."""
    if resident_mask is not None and resident_mask.shape != (len(expert_layers), experts_per_layer):
        raise ValueError(
            f"Expected resident_mask shape {(len(expert_layers), experts_per_layer)}, got {tuple(resident_mask.shape)}"
        )
    if active_mask is not None and active_mask.shape != (len(expert_layers), experts_per_layer):
        raise ValueError(
            f"Expected active_mask shape {(len(expert_layers), experts_per_layer)}, got {tuple(active_mask.shape)}"
        )
    layer_payloads: list[Optional[Magi2NVFP4LayerPayload]] = [None] * len(expert_layers)
    pin_active = bool(pin_cold_memory)
    pinned_pool = ExactPinnedPool()
    sem = threading.Semaphore(max(1, int(num_load_workers)))
    gpu_lock = threading.Lock()
    shard_lock = threading.Lock()

    layer_shards: dict[int, set[str]] = {}
    shard_remaining: dict[str, int] = defaultdict(int)
    for li in expert_layers:
        shs: set[str] = set()
        prefix = f"block.layers.{li}.mlp.moe_mlp"
        for ename in _EXPERT_NAMES:
            for leaf in ("weight", "weight_scale", "weight_scale_2"):
                k = f"{prefix}.{ename}.{leaf}"
                if k in weight_map:
                    shs.add(weight_map[k])
        layer_shards[li] = shs
        for sh in shs:
            shard_remaining[sh] += 1

    def _run_pos(pos: int, layer_idx: int) -> None:
        with sem:
            prio = priority_scores[pos] if priority_scores is not None else None
            layer_mask = resident_mask[pos] if resident_mask is not None else None
            layer_active = active_mask[pos] if active_mask is not None else None
            has_pruned = bool(layer_active is not None and (~layer_active).any().item())
            li, gpu_mask, src_row, gpu_cpu, host_flat, cold_layout, cold_bytes, gpu_bytes = (
                _prepare_one_moe_layer_cpu(
                    ckpt_dir=ckpt_dir,
                    weight_map=weight_map,
                    layer_idx=layer_idx,
                    experts_per_layer=experts_per_layer,
                    num_heads=num_heads,
                    k_tier1=k_tier1_per_layer,
                    priority=prio,
                    layer_resident_mask=layer_mask,
                    layer_active_mask=layer_active,
                    pinned_pool=pinned_pool,
                    pin_cold=pin_active,
                )
            )
            with shard_lock:
                for sh in layer_shards.get(li, ()):
                    shard_remaining[sh] -= 1
                    if shard_remaining[sh] == 0 and psutil.virtual_memory().available < 48 * (1024**3):
                        fadvise_dontneed(ckpt_dir / sh)

            with gpu_lock:
                is_cold = (~gpu_mask).to(dtype=torch.int32, device=dev)
                src_row_dev = src_row.to(device=dev)
                is_active_dev = (
                    layer_active.detach().to(dtype=torch.bool, device=dev) if (has_pruned and layer_active is not None) else None
                )
                gpu_w: dict[str, torch.Tensor] = {}
                gpu_bs: dict[str, torch.Tensor] = {}
                gpu_s: dict[str, torch.Tensor] = {}
                for ename in _EXPERT_NAMES:
                    if ename in gpu_cpu:
                        gq, gbs, gs = gpu_cpu[ename]
                        gpu_w[ename] = gq.to(device=dev, non_blocking=False)
                        gpu_bs[ename] = gbs.to(device=dev, non_blocking=False)
                        gpu_s[ename] = gs.to(device=dev, non_blocking=False)
                    else:
                        gpu_w[ename] = torch.empty((0,), dtype=torch.uint8, device=dev)
                        gpu_bs[ename] = torch.empty((0,), dtype=torch.uint8, device=dev)
                        gpu_s[ename] = torch.empty((0,), dtype=torch.float32, device=dev)
                del gpu_cpu

            layer_payloads[pos] = Magi2NVFP4LayerPayload(
                layer_idx=li,
                num_experts=experts_per_layer,
                gpu_w=gpu_w,
                gpu_bs=gpu_bs,
                gpu_s=gpu_s,
                host_flat=host_flat,
                cold_layout=cold_layout,
                cold_flat_bytes=cold_bytes,
                is_cold=is_cold,
                src_row=src_row_dev,
                gpu_bytes=gpu_bytes,
                is_active=is_active_dev,
                has_pruned_experts=has_pruned,
            )

    workers = max(1, min(len(expert_layers), int(num_load_workers)))
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(lambda args: _run_pos(*args), enumerate(expert_layers)))
    except Exception:
        pinned_pool.unregister_all()
        raise

    malloc_trim(0)
    final_layers = [lp for lp in layer_payloads if lp is not None]
    assert len(final_layers) == len(expert_layers)
    return Magi2NVFP4Store(final_layers, device=dev, moe_layer_indices=expert_layers, pinned_pool=pinned_pool)


class Magi2MoEAdapter:
    """Attaches OrbitX2V Tiered NVFP4 Streaming + StepCache to MAGI-2-preview's Multi-Head MoE."""

    def __init__(
        self,
        transformer: nn.Module,
        store: Magi2NVFP4Store,
        plan_summary: dict[str, Any],
        *,
        ring_layers: int = 2,
        deterministic: bool = True,
        block_t: int = 64,
        num_warps: int = 4,
        step_cache_thresh: float = 0.0,
        step_cache_warmup: int = 5,
        step_cache_tail: int = 4,
        step_cache_max_skips: int = 1,
        enable_routing_stats: bool = False,
        enable_timing: bool = False,
    ) -> None:
        self.transformer = transformer
        self.store = store
        self.device = store.device
        self.plan_summary = plan_summary
        self.engine = Magi2StreamingEngine(
            store,
            ring_layers=ring_layers,
            deterministic=deterministic,
            block_t=block_t,
            num_warps=num_warps,
            enable_routing_stats=enable_routing_stats,
            enable_timing=enable_timing,
        )
        self.step_cache = AdaptiveStepCache(
            thresh=step_cache_thresh,
            warmup_steps=step_cache_warmup,
            tail_steps=step_cache_tail,
            max_consecutive_skips=step_cache_max_skips,
            offload_to_cpu=True,
        )
        self._install_hooks()

    def reset_step_cache(self, *, total_steps: int, num_branches: int = 2) -> None:
        self.step_cache.reset(total_steps=total_steps, num_branches=num_branches)

    def step_cache_stats(self) -> dict[str, Any]:
        return dict(self.step_cache.stats)

    def routing_summary(self) -> dict[str, Any]:
        return self.engine.routing_summary()

    def export_routing_profile(self, path: str | Path) -> None:
        self.engine.export_routing_profile(path)

    def timing_summary(self) -> dict[str, Any]:
        return self.engine.timing_summary()

    @classmethod
    def from_pretrained(
        cls,
        preview_ckpt_dir: str | Path,
        arch_config: Any,
        *,
        vram_budget_gb: float = 44.0,
        activation_reserve_gb: Optional[float] = None,
        ring_layers: int = 2,
        pin_cold_memory: bool = True,
        deterministic: bool = True,
        block_t: int = 64,
        num_warps: int = 4,
        num_load_workers: int = 6,
        step_cache_thresh: float = 0.0,
        step_cache_warmup: int = 5,
        step_cache_tail: int = 4,
        step_cache_max_skips: int = 1,
        priority_scores: Optional[torch.Tensor] = None,
        non_uniform_tier1: bool = False,
        keep_expert_fraction: float = 1.0,
        tier1_only: bool = False,
        enable_routing_stats: bool = False,
        enable_timing: bool = False,
        device: torch.device | str = "cuda:0",
    ) -> "Magi2MoEAdapter":
        """Parallel stream-load MAGI-2-preview NVFP4 onto meta Transformer + TieredStore."""
        from inference.model.magi2_preview import CoreMultiHeadMoE, Transformer

        dev = torch.device(device)
        ckpt_dir = _resolve_preview_ckpt_dir(preview_ckpt_dir)
        with open(ckpt_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]

        with torch.device("meta"):
            transformer = Transformer(arch_config, ep_size=1)

        sd_keys = set(transformer.state_dict().keys())
        non_expert_keys = {k: dev for k in sd_keys if not k.endswith(_EXPERT_SUFFIXES)}
        expert_layers = sorted({int(k.split(".")[2]) for k in sd_keys if k.endswith(_EXPERT_SUFFIXES)})

        non_exp_state = _parallel_load_tier0(
            ckpt_dir, weight_map, non_expert_keys, num_workers=num_load_workers
        )
        incompat = transformer.load_state_dict(non_exp_state, strict=False, assign=True)
        bad_missing = [k for k in incompat.missing_keys if not k.endswith(_EXPERT_SUFFIXES)]
        if bad_missing or incompat.unexpected_keys:
            raise RuntimeError(
                f"Unexpected Tier-0 mismatch: missing={bad_missing[:5]}, unexpected={incompat.unexpected_keys[:5]}"
            )
        for mod in transformer.modules():
            if isinstance(mod, CoreMultiHeadMoE):
                for ename in _EXPERT_NAMES:
                    setattr(
                        mod,
                        ename,
                        nn.Parameter(torch.empty((0,), dtype=torch.bfloat16, device=dev), requires_grad=False),
                    )
        del non_exp_state
        gc.collect()
        transformer.eval()

        meta_left = [n for n, p in transformer.named_parameters() if p.is_meta] + [
            n for n, b in transformer.named_buffers() if b.is_meta
        ]
        if meta_left:
            raise RuntimeError(f"Meta tensors remained after Tier-0 load: {meta_left[:5]}")

        backbone_gb = sum(
            p.numel() * p.element_size() for p in transformer.parameters() if not p.is_meta
        ) / (1024.0**3)

        num_heads = int(arch_config.moe_config.num_heads)
        experts_per_layer = num_heads * int(arch_config.moe_config.num_experts)
        resident_mask: Optional[torch.Tensor] = None
        active_mask: Optional[torch.Tensor] = None
        if priority_scores is not None and (non_uniform_tier1 or tier1_only or keep_expert_fraction < 1.0):
            eff_act_res = activation_reserve_gb if activation_reserve_gb is not None else (9.0 if vram_budget_gb >= 32.0 else 7.0)
            resident_mask, active_mask, plan_summary = plan_magi2_pruned_placement(
                priority_scores,
                vram_budget_gb=vram_budget_gb,
                backbone_gb=backbone_gb,
                activation_reserve_gb=eff_act_res,
                num_heads=num_heads,
                ring_layers=ring_layers,
                keep_expert_fraction=keep_expert_fraction,
                tier1_only=tier1_only,
            )
            k_tier1_per_layer = int(plan_summary["min_per_layer"])
        else:
            k_tier1_per_layer, plan_summary = compute_magi2_tier1_slots_per_layer(
                vram_budget_gb=vram_budget_gb,
                num_moe_layers=len(expert_layers),
                experts_per_layer=experts_per_layer,
                num_heads=num_heads,
                backbone_gb=backbone_gb,
                activation_reserve_gb=activation_reserve_gb,
                ring_layers=ring_layers,
            )

        store = _build_store_parallel(
            ckpt_dir=ckpt_dir,
            weight_map=weight_map,
            expert_layers=expert_layers,
            experts_per_layer=experts_per_layer,
            num_heads=num_heads,
            k_tier1_per_layer=k_tier1_per_layer,
            priority_scores=priority_scores,
            dev=dev,
            num_load_workers=num_load_workers,
            pin_cold_memory=pin_cold_memory,
            resident_mask=resident_mask,
            active_mask=active_mask,
        )
        _release_cuda_cache()

        return cls(
            transformer,
            store,
            plan_summary,
            ring_layers=ring_layers,
            deterministic=deterministic,
            block_t=block_t,
            num_warps=num_warps,
            step_cache_thresh=step_cache_thresh,
            step_cache_warmup=step_cache_warmup,
            step_cache_tail=step_cache_tail,
            step_cache_max_skips=step_cache_max_skips,
            enable_routing_stats=enable_routing_stats,
            enable_timing=enable_timing,
        )

    def _install_hooks(self) -> None:
        from inference.flash_mh_moe import flash_mh_moe_global_sort
        from inference.model.magi2_preview import CoreMultiHeadMoE

        adapter = self
        first_moe_idx = self.store.moe_layer_indices[0] if self.store.moe_layer_indices else len(self.transformer.block.layers)

        def hooked_block_forward(
            self_blk,
            x: torch.Tensor,
            rope: torch.Tensor,
            varlen_handler: Any,
            modality_dispatcher: Any,
            cp_split_sizes: torch.Tensor,
        ) -> torch.Tensor:
            x = x.to(torch.bfloat16)
            x = modality_dispatcher._permute(x)
            adapter.engine.reset_prefetch_state()

            layers = self_blk.layers
            # Always run leading dense layers (0..first_moe_idx-1)
            for idx in range(first_moe_idx):
                x = layers[idx](x, rope, varlen_handler, modality_dispatcher, cp_split_sizes)

            use_cache = adapter.step_cache.enabled and adapter.step_cache.total_steps > 0
            if use_cache:
                step_idx, branch_id = adapter.step_cache.begin_forward()
                if adapter.step_cache.should_skip(step_idx, branch_id, x):
                    x = adapter.step_cache.get_cached_output(branch_id, x)
                    return modality_dispatcher._inv_permute(x)
                b_anchor = x.detach().cpu()
            else:
                branch_id = 0
                b_anchor = None

            if adapter.engine.num_moe_layers > 0:
                adapter.engine.prefetch_pos(0)

            for idx in range(first_moe_idx, len(layers)):
                x = layers[idx](x, rope, varlen_handler, modality_dispatcher, cp_split_sizes)

            if use_cache and b_anchor is not None:
                adapter.step_cache.update(branch_id, b_anchor, x)

            return modality_dispatcher._inv_permute(x)

        self.transformer.block.forward = types.MethodType(hooked_block_forward, self.transformer.block)

        for layer_idx, layer in enumerate(self.transformer.block.layers):
            if layer_idx not in self.store.layer_to_pos:
                continue
            moe_pos = self.store.layer_to_pos[layer_idx]
            orig_layer_fwd = layer.forward

            def make_layer_fwd(pos: int, fn):
                def hooked_layer_fwd(self_l, *args, **kwargs):
                    adapter.engine.on_layer_start(pos)
                    out = fn(*args, **kwargs)
                    adapter.engine.on_layer_end(pos)
                    return out

                return hooked_layer_fwd

            layer.forward = types.MethodType(make_layer_fwd(moe_pos, orig_layer_fwd), layer)

            moe_mod = layer.mlp.moe_mlp
            assert isinstance(moe_mod, CoreMultiHeadMoE)

            def make_flash_fwd(pos: int):
                payload = adapter.store.layers[pos]

                def hooked_flash_fwd(
                    self_moe,
                    x_heads: torch.Tensor,
                    topk_probs: torch.Tensor,
                    topk_indices: torch.Tensor,
                ) -> torch.Tensor:
                    if payload.has_pruned_experts and payload.is_active is not None:
                        H, S, K = topk_indices.shape
                        n_exp_per_head = int(self_moe.num_experts)
                        head_offs = (
                            torch.arange(H, device=topk_indices.device, dtype=topk_indices.dtype) * n_exp_per_head
                        ).view(H, 1, 1)
                        flat_ids = topk_indices + head_offs
                        keep = payload.is_active[flat_ids]
                        orig_sum = topk_probs.sum(dim=-1, keepdim=True)
                        masked_p = topk_probs * keep.to(topk_probs.dtype)
                        kept_sum = masked_p.sum(dim=-1, keepdim=True)
                        renorm_p = torch.where(
                            kept_sum > 1e-6, masked_p * (orig_sum / kept_sum.clamp_min(1e-6)), masked_p
                        )
                        kept_e = flat_ids[keep]
                        if kept_e.numel() == 0:
                            return torch.zeros_like(x_heads)
                        tok_ids = (
                            torch.arange(S, device=topk_indices.device, dtype=torch.int32)
                            .view(1, S, 1)
                            .expand(H, S, K)
                        )
                        kept_tok = tok_ids[keep]
                        kept_p = renorm_p[keep]
                        order = kept_e.argsort(stable=True)
                        sorted_e = kept_e[order]
                        gather_ids = kept_tok[order].to(torch.int32)
                        probs = kept_p[order].float()
                        total_exp = H * n_exp_per_head
                        counts = torch.bincount(sorted_e.to(torch.int64), minlength=total_exp)
                        expert_offsets = torch.zeros(total_exp + 1, dtype=torch.long, device=x_heads.device)
                        expert_offsets[1:] = torch.cumsum(counts, dim=0)
                        return adapter.engine.run_moe(pos, x_heads, gather_ids, probs, expert_offsets)

                    gather_ids, probs, expert_offsets = flash_mh_moe_global_sort(
                        topk_probs=topk_probs,
                        topk_indices=topk_indices,
                        num_experts=self_moe.num_experts,
                    )
                    return adapter.engine.run_moe(pos, x_heads, gather_ids, probs, expert_offsets)

                return hooked_flash_fwd

            moe_mod._flash_forward = types.MethodType(make_flash_fwd(moe_pos), moe_mod)

    def release_gpu(self, *, release_host: bool = True) -> None:
        """Free backbone, Tier-1 experts, Ring buffers, and optionally Tier-2 host buffers."""
        self.transformer.to("cpu")
        self.engine.release_ring()
        self.store.clear_tier1()
        if release_host:
            self.store.release_host()
        gc.collect()
        _release_cuda_cache()
        malloc_trim(0)


def _move_modality_dispatcher(md: Any, target_dev: torch.device) -> Any:
    """Create a shallow device copy of ModalityDispatcher without mutating the source GPU copy."""
    from inference.model.magi2_preview import ModalityDispatcher

    dup = object.__new__(ModalityDispatcher)
    dup.num_modalities = md.num_modalities
    dup.modality_mapping = md.modality_mapping.to(target_dev, non_blocking=False)
    dup.permuted_modality_mapping = md.permuted_modality_mapping.to(target_dev, non_blocking=False)
    dup.permute_mapping = md.permute_mapping.to(target_dev, non_blocking=False)
    dup.inv_permute_mapping = md.inv_permute_mapping.to(target_dev, non_blocking=False)
    dup.group_size = md.group_size.to(target_dev, non_blocking=False)
    dup.cu_group_sizes = md.cu_group_sizes.to(target_dev, non_blocking=False)
    dup.expert_ranges = md.expert_ranges
    dup._size_carrier = md._size_carrier
    return dup


def _move_varlen_handler(vh: Any, target_dev: torch.device) -> Any:
    from inference.model.magi2_preview import VarlenHandler

    return VarlenHandler(
        cu_seqlens_q=vh.cu_seqlens_q.to(target_dev, non_blocking=False),
        cu_seqlens_k=vh.cu_seqlens_k.to(target_dev, non_blocking=False),
        max_seqlen_q=vh.max_seqlen_q,
        max_seqlen_k=vh.max_seqlen_k,
    )


@dataclass
class _Stage0Packet:
    skipped: bool
    x_hidden: torch.Tensor
    b_anchor: Optional[torch.Tensor]
    branch_id: int
    rope: Optional[torch.Tensor]
    varlen_handler: Any
    modality_dispatcher: Any
    cp_split_sizes: Optional[torch.Tensor]
    video_idx: torch.Tensor
    audio_idx: torch.Tensor


class Magi2DualGPUPipelineAdapter:
    """Dual-GPU PP=2 + Overlapped CFG Micro-Batch Pipeline + StepCache for MAGI-2-preview."""

    def __init__(
        self,
        transformer: nn.Module,
        store0: Magi2NVFP4Store,
        store1: Magi2NVFP4Store,
        plan0: dict[str, float],
        plan1: dict[str, float],
        *,
        split_layer: int = 20,
        ring_layers: int = 2,
        deterministic: bool = True,
        block_t: int = 64,
        num_warps: int = 4,
        step_cache_thresh: float = 0.0,
        step_cache_warmup: int = 5,
        step_cache_tail: int = 4,
        step_cache_max_skips: int = 1,
    ) -> None:
        self.transformer = transformer
        self.store0 = store0
        self.store1 = store1
        self.dev0 = store0.device
        self.dev1 = store1.device
        self.split_layer = int(split_layer)
        self.plan_summary = {"stage0": plan0, "stage1": plan1, "split_layer": float(self.split_layer)}

        self.engine0 = Magi2StreamingEngine(
            store0, ring_layers=ring_layers, deterministic=deterministic, block_t=block_t, num_warps=num_warps
        )
        self.engine1 = Magi2StreamingEngine(
            store1, ring_layers=ring_layers, deterministic=deterministic, block_t=block_t, num_warps=num_warps
        )
        self.step_cache = AdaptiveStepCache(
            thresh=step_cache_thresh,
            warmup_steps=step_cache_warmup,
            tail_steps=step_cache_tail,
            max_consecutive_skips=step_cache_max_skips,
            offload_to_cpu=True,
        )
        self._first_moe_idx = store0.moe_layer_indices[0] if store0.moe_layer_indices else 2
        self._warmed_up = False
        self._stage1_executor = ThreadPoolExecutor(max_workers=1)
        self._install_moe_hooks()

    def reset_step_cache(self, *, total_steps: int, num_branches: int = 2) -> None:
        self.step_cache.reset(total_steps=total_steps, num_branches=num_branches)

    def step_cache_stats(self) -> dict[str, Any]:
        return dict(self.step_cache.stats)

    @classmethod
    def from_pretrained(
        cls,
        preview_ckpt_dir: str | Path,
        arch_config: Any,
        *,
        devices: tuple[str | torch.device, str | torch.device] = ("cuda:0", "cuda:1"),
        split_layer: int = 20,
        vram_budget_gb_per_gpu: float | tuple[float, float] = 44.0,
        activation_reserve_gb: Optional[float] = None,
        ring_layers: int = 2,
        pin_cold_memory: bool = True,
        deterministic: bool = True,
        block_t: int = 64,
        num_warps: int = 4,
        num_load_workers: int = 6,
        step_cache_thresh: float = 0.0,
        step_cache_warmup: int = 5,
        step_cache_tail: int = 4,
        step_cache_max_skips: int = 1,
        priority_scores: Optional[torch.Tensor] = None,
    ) -> "Magi2DualGPUPipelineAdapter":
        from inference.model.magi2_preview import CoreMultiHeadMoE, Transformer

        dev0, dev1 = torch.device(devices[0]), torch.device(devices[1])
        ckpt_dir = _resolve_preview_ckpt_dir(preview_ckpt_dir)
        with open(ckpt_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]

        with torch.device("meta"):
            transformer = Transformer(arch_config, ep_size=1)

        sd_keys = set(transformer.state_dict().keys())

        def _stage_device_for_key(key: str) -> torch.device:
            if key.startswith("pre_adapter."):
                return dev0
            if key.startswith("post_adapter."):
                return dev1
            if key.startswith("block.layers."):
                li = int(key.split(".")[2])
                return dev0 if li < split_layer else dev1
            return dev0

        non_expert_devs = {k: _stage_device_for_key(k) for k in sd_keys if not k.endswith(_EXPERT_SUFFIXES)}
        non_exp_state = _parallel_load_tier0(
            ckpt_dir, weight_map, non_expert_devs, num_workers=num_load_workers
        )
        incompat = transformer.load_state_dict(non_exp_state, strict=False, assign=True)
        bad_missing = [k for k in incompat.missing_keys if not k.endswith(_EXPERT_SUFFIXES)]
        if bad_missing or incompat.unexpected_keys:
            raise RuntimeError(
                f"Unexpected Dual-GPU Tier-0 mismatch: missing={bad_missing[:5]}, unexpected={incompat.unexpected_keys[:5]}"
            )
        for li, layer in enumerate(transformer.block.layers):
            moe = getattr(getattr(layer, "mlp", None), "moe_mlp", None)
            if isinstance(moe, CoreMultiHeadMoE):
                tdev = dev0 if li < split_layer else dev1
                for ename in _EXPERT_NAMES:
                    setattr(
                        moe,
                        ename,
                        nn.Parameter(torch.empty((0,), dtype=torch.bfloat16, device=tdev), requires_grad=False),
                    )
        del non_exp_state
        gc.collect()
        transformer.eval()

        backbone0_gb = sum(
            p.numel() * p.element_size() for p in transformer.parameters() if not p.is_meta and p.device == dev0
        ) / (1024.0**3)
        backbone1_gb = sum(
            p.numel() * p.element_size() for p in transformer.parameters() if not p.is_meta and p.device == dev1
        ) / (1024.0**3)

        all_expert_layers = sorted({int(k.split(".")[2]) for k in sd_keys if k.endswith(_EXPERT_SUFFIXES)})
        exp0 = [li for li in all_expert_layers if li < split_layer]
        exp1 = [li for li in all_expert_layers if li >= split_layer]
        num_heads = int(arch_config.moe_config.num_heads)
        experts_per_layer = num_heads * int(arch_config.moe_config.num_experts)

        if isinstance(vram_budget_gb_per_gpu, (tuple, list)):
            budget0, budget1 = float(vram_budget_gb_per_gpu[0]), float(vram_budget_gb_per_gpu[1])
        else:
            budget0 = budget1 = float(vram_budget_gb_per_gpu)

        act_res0 = activation_reserve_gb if activation_reserve_gb is not None else (9.5 if budget0 >= 32.0 else 7.0)
        act_res1 = activation_reserve_gb if activation_reserve_gb is not None else (9.5 if budget1 >= 32.0 else 7.0)
        k0, plan0 = compute_magi2_tier1_slots_per_layer(
            vram_budget_gb=budget0,
            num_moe_layers=len(exp0),
            experts_per_layer=experts_per_layer,
            num_heads=num_heads,
            backbone_gb=backbone0_gb,
            activation_reserve_gb=act_res0,
            ring_layers=ring_layers,
        )
        k1, plan1 = compute_magi2_tier1_slots_per_layer(
            vram_budget_gb=budget1,
            num_moe_layers=len(exp1),
            experts_per_layer=experts_per_layer,
            num_heads=num_heads,
            backbone_gb=backbone1_gb,
            activation_reserve_gb=act_res1,
            ring_layers=ring_layers,
        )

        half_workers = max(1, int(num_load_workers) // 2)
        with ThreadPoolExecutor(max_workers=2) as stage_ex:
            fut0 = stage_ex.submit(
                _build_store_parallel,
                ckpt_dir=ckpt_dir,
                weight_map=weight_map,
                expert_layers=exp0,
                experts_per_layer=experts_per_layer,
                num_heads=num_heads,
                k_tier1_per_layer=k0,
                priority_scores=priority_scores[: len(exp0)] if priority_scores is not None else None,
                dev=dev0,
                num_load_workers=half_workers,
                pin_cold_memory=pin_cold_memory,
            )
            fut1 = stage_ex.submit(
                _build_store_parallel,
                ckpt_dir=ckpt_dir,
                weight_map=weight_map,
                expert_layers=exp1,
                experts_per_layer=experts_per_layer,
                num_heads=num_heads,
                k_tier1_per_layer=k1,
                priority_scores=priority_scores[len(exp0) :] if priority_scores is not None else None,
                dev=dev1,
                num_load_workers=half_workers,
                pin_cold_memory=pin_cold_memory,
            )
            store0 = fut0.result()
            store1 = fut1.result()

        return cls(
            transformer,
            store0,
            store1,
            plan0,
            plan1,
            split_layer=split_layer,
            ring_layers=ring_layers,
            deterministic=deterministic,
            block_t=block_t,
            num_warps=num_warps,
            step_cache_thresh=step_cache_thresh,
            step_cache_warmup=step_cache_warmup,
            step_cache_tail=step_cache_tail,
            step_cache_max_skips=step_cache_max_skips,
        )

    def _install_moe_hooks(self) -> None:
        from inference.flash_mh_moe import flash_mh_moe_global_sort
        from inference.model.magi2_preview import CoreMultiHeadMoE

        for layer_idx, layer in enumerate(self.transformer.block.layers):
            if layer_idx in self.store0.layer_to_pos:
                engine = self.engine0
                pos = self.store0.layer_to_pos[layer_idx]
            elif layer_idx in self.store1.layer_to_pos:
                engine = self.engine1
                pos = self.store1.layer_to_pos[layer_idx]
            else:
                continue

            orig_layer_fwd = layer.forward

            def make_layer_fwd(eng: Magi2StreamingEngine, mpos: int, fn):
                def hooked_layer_fwd(self_l, *args, **kwargs):
                    eng.on_layer_start(mpos)
                    out = fn(*args, **kwargs)
                    eng.on_layer_end(mpos)
                    return out

                return hooked_layer_fwd

            layer.forward = types.MethodType(make_layer_fwd(engine, pos, orig_layer_fwd), layer)

            moe_mod = layer.mlp.moe_mlp
            assert isinstance(moe_mod, CoreMultiHeadMoE)

            def make_flash_fwd(eng: Magi2StreamingEngine, mpos: int):
                def hooked_flash_fwd(
                    self_moe,
                    x_heads: torch.Tensor,
                    topk_probs: torch.Tensor,
                    topk_indices: torch.Tensor,
                ) -> torch.Tensor:
                    gather_ids, probs, expert_offsets = flash_mh_moe_global_sort(
                        topk_probs=topk_probs,
                        topk_indices=topk_indices,
                        num_experts=self_moe.num_experts,
                    )
                    return eng.run_moe(mpos, x_heads, gather_ids, probs, expert_offsets)

                return hooked_flash_fwd

            moe_mod._flash_forward = types.MethodType(make_flash_fwd(engine, pos), moe_mod)

    @torch.inference_mode()
    def _run_stage0(self, packed_input: tuple[Any, ...], branch_id: int, step_idx: int) -> _Stage0Packet:
        from inference.infra.distributed import psm
        from inference.infra.parallelism.context_parallel import ulysses_scheduler
        from inference.model.magi2_preview import Modality, ModalityDispatcher

        x, coords_mapping, modality_mapping, varlen_handler, time_token_sequence = packed_input
        with torch.cuda.device(self.dev0):
            x = x.to(self.dev0)
            coords_mapping = coords_mapping.to(self.dev0)
            modality_mapping = modality_mapping.to(self.dev0)
            if time_token_sequence is not None:
                time_token_sequence = time_token_sequence.to(self.dev0)

            if psm.get_world_size("cp") <= 1:
                cp_split_sizes_t = torch.tensor([x.shape[0]], device=self.dev0, dtype=torch.long)
            else:
                sched = type(ulysses_scheduler())()
                x = sched.dispatch(x)
                coords_mapping = sched.dispatch(coords_mapping)
                modality_mapping = sched.dispatch(modality_mapping)
                if time_token_sequence is not None:
                    time_token_sequence = sched.dispatch(time_token_sequence)
                cp_split_sizes_t = torch.tensor(sched.cp_split_sizes, device=self.dev0, dtype=torch.long)

            time_mask = modality_mapping == Modality.TIME
            modality_mapping = modality_mapping.clone()
            modality_mapping[time_mask] = Modality.TEXT
            modality_dispatcher = ModalityDispatcher(modality_mapping, 3)
            video_idx = (modality_mapping == Modality.VIDEO).nonzero().flatten()
            audio_idx = (modality_mapping == Modality.AUDIO).nonzero().flatten()
            text_idx = (modality_mapping == Modality.TEXT).nonzero().flatten()
            time_idx = time_mask.nonzero().flatten()

            x, rope = self.transformer.pre_adapter(x, coords_mapping, video_idx, audio_idx, text_idx, time_idx)
            if time_token_sequence is not None and time_token_sequence.shape[-1] > 0:
                x[:, : time_token_sequence.shape[-1]] = time_token_sequence.to(x.dtype)

            x = x.to(torch.bfloat16)
            x = modality_dispatcher._permute(x)
            self.engine0.reset_prefetch_state()

            layers = self.transformer.block.layers
            for idx in range(self._first_moe_idx):
                x = layers[idx](x, rope, varlen_handler, modality_dispatcher, cp_split_sizes_t)

            use_cache = self.step_cache.enabled and self.step_cache.total_steps > 0
            if use_cache and self.step_cache.should_skip(step_idx, branch_id, x):
                x_cached = self.step_cache.get_cached_output(branch_id, x)
                torch.cuda.current_stream(self.dev0).synchronize()
                return _Stage0Packet(
                    skipped=True,
                    x_hidden=x_cached,
                    b_anchor=None,
                    branch_id=branch_id,
                    rope=None,
                    varlen_handler=None,
                    modality_dispatcher=modality_dispatcher,
                    cp_split_sizes=None,
                    video_idx=video_idx,
                    audio_idx=audio_idx,
                )

            b_anchor = x.detach().cpu() if use_cache else None
            if self.engine0.num_moe_layers > 0:
                self.engine0.prefetch_pos(0)

            for idx in range(self._first_moe_idx, self.split_layer):
                x = layers[idx](x, rope, varlen_handler, modality_dispatcher, cp_split_sizes_t)

            torch.cuda.current_stream(self.dev0).synchronize()
            return _Stage0Packet(
                skipped=False,
                x_hidden=x,
                b_anchor=b_anchor,
                branch_id=branch_id,
                rope=rope,
                varlen_handler=varlen_handler,
                modality_dispatcher=modality_dispatcher,
                cp_split_sizes=cp_split_sizes_t,
                video_idx=video_idx,
                audio_idx=audio_idx,
            )

    @torch.inference_mode()
    def _run_stage1(self, pkt: _Stage0Packet) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Execute Stage 1 (layers[split_layer..39] + post_adapter) on dev1; return (out_dev0, pre_post_dev0)."""
        from inference.infra.distributed import psm
        from inference.infra.parallelism.context_parallel import ulysses_scheduler

        with torch.cuda.device(self.dev1):
            x = pkt.x_hidden.to(self.dev1, non_blocking=False)
            inv_perm = pkt.modality_dispatcher.inv_permute_mapping.to(self.dev1, non_blocking=False)
            vid_idx = pkt.video_idx.to(self.dev1, non_blocking=False)
            aud_idx = pkt.audio_idx.to(self.dev1, non_blocking=False)

            if not pkt.skipped:
                assert pkt.rope is not None and pkt.cp_split_sizes is not None
                rope1 = pkt.rope.to(self.dev1, non_blocking=False)
                vh1 = _move_varlen_handler(pkt.varlen_handler, self.dev1)
                md1 = _move_modality_dispatcher(pkt.modality_dispatcher, self.dev1)
                cp1 = pkt.cp_split_sizes.to(self.dev1, non_blocking=False)
                self.engine1.reset_prefetch_state()
                if self.engine1.num_moe_layers > 0:
                    self.engine1.prefetch_pos(0)

                layers = self.transformer.block.layers
                for idx in range(self.split_layer, len(layers)):
                    x = layers[idx](x, rope1, vh1, md1, cp1)

                x_pre_inv = x.detach().cpu() if pkt.b_anchor is not None else None
            else:
                x_pre_inv = None

            x_unperm = x.index_select(0, inv_perm)
            x_out = self.transformer.post_adapter(x_unperm, vid_idx, aud_idx)
            if psm.get_world_size("cp") > 1:
                x_out = ulysses_scheduler().undispatch(x_out)
            torch.cuda.current_stream(self.dev1).synchronize()

        with torch.cuda.device(self.dev0):
            return x_out.to(self.dev0, non_blocking=False), x_pre_inv

    def forward_cfg_pair(
        self,
        packed_cond: tuple[Any, ...],
        packed_uncond: tuple[Any, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Overlapped PP=2 CFG execution: Stage-1(cond) on dev1 overlaps Stage-0(uncond) on dev0."""
        use_cache = self.step_cache.enabled and self.step_cache.total_steps > 0
        if use_cache:
            step_c, br_c = self.step_cache.begin_forward()
        else:
            step_c, br_c = 0, 0

        pkt_cond = self._run_stage0(packed_cond, br_c, step_c)
        fut_cond = self._stage1_executor.submit(self._run_stage1, pkt_cond)

        if not self._warmed_up:
            out_cond, pre_inv_cond = fut_cond.result()
            if use_cache and (not pkt_cond.skipped) and pkt_cond.b_anchor is not None and pre_inv_cond is not None:
                self.step_cache.update(pkt_cond.branch_id, pkt_cond.b_anchor, pre_inv_cond)
            del pre_inv_cond

        if use_cache:
            step_u, br_u = self.step_cache.begin_forward()
        else:
            step_u, br_u = 0, 1

        pkt_uncond = self._run_stage0(packed_uncond, br_u, step_u)
        if self._warmed_up:
            out_cond, pre_inv_cond = fut_cond.result()
            if use_cache and (not pkt_cond.skipped) and pkt_cond.b_anchor is not None and pre_inv_cond is not None:
                self.step_cache.update(pkt_cond.branch_id, pkt_cond.b_anchor, pre_inv_cond)
            del pre_inv_cond

        fut_uncond = self._stage1_executor.submit(self._run_stage1, pkt_uncond)
        out_uncond, pre_inv_uncond = fut_uncond.result()
        if use_cache and (not pkt_uncond.skipped) and pkt_uncond.b_anchor is not None and pre_inv_uncond is not None:
            self.step_cache.update(pkt_uncond.branch_id, pkt_uncond.b_anchor, pre_inv_uncond)
        del pre_inv_uncond
        self._warmed_up = True

        return out_cond, out_uncond

    def install_sampler_hook(self, sampler: Any) -> None:
        """Override Magi2PreviewSampler._forward_sequential to pipeline CFG pairs across GPU 0 + GPU 1."""
        from inference.pipeline.sampler import _slice_model_input

        pipe = self
        proxy1 = type(sampler.data_proxy)(sampler.data_proxy.config)

        def hooked_forward_sequential(self_sampler, model_input):
            batch_size = model_input.x_t.shape[0]
            if batch_size != 2:
                videos, audios = [], []
                for i in range(batch_size):
                    single = _slice_model_input(model_input, i, batch_size)
                    packed = self_sampler.data_proxy.process_input(single)
                    pkt = pipe._run_stage0(packed, i, 0)
                    out_t, _ = pipe._stage1_executor.submit(pipe._run_stage1, pkt).result()
                    v, a = self_sampler.data_proxy.process_output(out_t)
                    videos.append(v)
                    audios.append(a)
                return torch.cat(videos, dim=0), torch.cat(audios, dim=0)

            s0 = _slice_model_input(model_input, 0, 2)
            s1 = _slice_model_input(model_input, 1, 2)
            packed0 = self_sampler.data_proxy.process_input(s0)
            packed1 = proxy1.process_input(s1)
            out0, out1 = pipe.forward_cfg_pair(packed0, packed1)
            del packed0, packed1
            v0, a0 = self_sampler.data_proxy.process_output(out0)
            v1, a1 = proxy1.process_output(out1)
            return torch.cat([v0, v1], dim=0), torch.cat([a0, a1], dim=0)

        sampler._forward_sequential = types.MethodType(hooked_forward_sequential, sampler)

        def hooked_forward(self_sampler, model_input):
            if model_input.x_t.shape[0] > 1:
                return hooked_forward_sequential(self_sampler, model_input)
            packed = self_sampler.data_proxy.process_input(model_input)
            pkt = pipe._run_stage0(packed, 0, 0)
            out_t, _ = pipe._stage1_executor.submit(pipe._run_stage1, pkt).result()
            return self_sampler.data_proxy.process_output(out_t)

        sampler.forward = types.MethodType(hooked_forward, sampler)

    def release_gpu(self, *, release_host: bool = True) -> None:
        self._stage1_executor.shutdown(wait=True)
        self.transformer.to("cpu")
        self.engine0.release_ring()
        self.engine1.release_ring()
        self.store0.clear_tier1()
        self.store1.clear_tier1()
        if release_host:
            self.store0.release_host()
            self.store1.release_host()
        gc.collect()
        if torch.cuda.is_available():
            for d in (self.dev0, self.dev1):
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()
        malloc_trim(0)

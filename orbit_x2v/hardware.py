"""Hardware detection, PCIe DMA probing, and tier auto-tuning (Project Maya inspired)."""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Any

import psutil
import torch


@dataclass
class HardwareProfile:
    gpu_name: str
    gpu_index: int
    gpu_total_mb: float
    host_total_mb: float
    host_available_mb: float
    h2d_pinned_gbps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TierPlan:
    vram_budget_mb: float
    backbone_mb: float
    activation_and_workspace_mb: float
    ring_staging_mb: float
    tier1_expert_budget_mb: float
    expert_size_mb: float
    num_layers: int
    experts_per_layer: int
    total_experts: int
    gpu_cache_slots: int
    pinned_ram_slots: int
    disk_cold_slots: int
    ring_layers: int
    dequant_chunk_experts: int
    enable_tier3_disk: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_h2d_bandwidth(device: torch.device | int = 0, probe_mb: int = 128) -> float:
    """Measure pinned-host-to-GPU DMA bandwidth in GiB/s."""
    num_bytes = probe_mb * 1024 * 1024
    host_buf = torch.empty(num_bytes, dtype=torch.uint8, pin_memory=True)
    host_buf.fill_(7)
    dev_buf = torch.empty(num_bytes, dtype=torch.uint8, device=device)

    # Warmup
    dev_buf.copy_(host_buf, non_blocking=True)
    torch.cuda.synchronize(device)

    iters = 4
    t0 = time.perf_counter()
    for _ in range(iters):
        dev_buf.copy_(host_buf, non_blocking=True)
    torch.cuda.synchronize(device)
    dt = max(time.perf_counter() - t0, 1e-6)
    del dev_buf, host_buf
    return (iters * probe_mb / 1024.0) / dt


def detect_hardware(
    device: torch.device | int = 0,
    *,
    measure_pcie: bool = False,
) -> HardwareProfile:
    if not torch.cuda.is_available():
        raise RuntimeError("orbit_x2v requires a CUDA GPU.")
    idx = device.index if isinstance(device, torch.device) else int(device)
    if idx is None:
        idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    vm = psutil.virtual_memory()
    bw = probe_h2d_bandwidth(idx) if measure_pcie else None
    return HardwareProfile(
        gpu_name=props.name,
        gpu_index=idx,
        gpu_total_mb=props.total_memory / (1024.0**2),
        host_total_mb=vm.total / (1024.0**2),
        host_available_mb=vm.available / (1024.0**2),
        h2d_pinned_gbps=None if bw is None else round(bw, 2),
    )


def estimate_activation_workspace_mb(
    *,
    num_tokens: int,
    hidden_size: int = 2048,
    moe_intermediate_size: int = 768,
    top_k: int = 8,
    dequant_chunk_experts: int = 64,
    safety_margin_mb: float = 1250.0,
) -> float:
    """Estimate transient VRAM needed for activations, attention, and micro-chunked dequant."""
    # Single reusable BF16 dequant buffer (1 projection matrix at a time for `dequant_chunk_experts`)
    per_expert_bf16_mb = (hidden_size * moe_intermediate_size * 2) / (1024.0**2)
    dequant_buf_mb = dequant_chunk_experts * per_expert_bf16_mb

    # Empirically calibrated Video DiT-MoE transient slope (~0.245 MiB/token across SDPA/QKV/RoPE/MoE splits)
    token_transient_mb = num_tokens * 0.245
    return max(dequant_buf_mb + token_transient_mb + safety_margin_mb, 3850.0)


def auto_tune_plan(
    hw: HardwareProfile,
    *,
    vram_budget_gb: float,
    backbone_mb: float,
    expert_size_mb: float,
    num_layers: int,
    experts_per_layer: int,
    num_tokens: int = 12000,
    hidden_size: int = 2048,
    moe_intermediate_size: int = 768,
    top_k: int = 8,
    ring_layers: int = 2,
    dequant_chunk_experts: int = 64,
    pinned_ram_reserve_mb: float = 8192.0,
    safety_margin_mb: float = 1250.0,
    cuda_context_reserve_mb: float = 900.0,
) -> TierPlan:
    """Compute Strata-style VRAM/Pinned-RAM/Disk slot allocations inside vram_budget_gb."""
    total_experts = num_layers * experts_per_layer
    requested_mb = float(vram_budget_gb) * 1024.0
    effective_budget_mb = min(
        max(0.0, requested_mb - cuda_context_reserve_mb),
        hw.gpu_total_mb * 0.94,
    )

    ring_staging_mb = ring_layers * experts_per_layer * expert_size_mb
    act_ws_mb = estimate_activation_workspace_mb(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        moe_intermediate_size=moe_intermediate_size,
        top_k=top_k,
        dequant_chunk_experts=dequant_chunk_experts,
        safety_margin_mb=safety_margin_mb,
    )
    tier1_budget_mb = max(
        0.0,
        effective_budget_mb - backbone_mb - act_ws_mb - ring_staging_mb,
    )
    gpu_cache_slots = min(total_experts, int(tier1_budget_mb // expert_size_mb))

    # Tier-2 PinnedArena holds experts not statically resident in Tier-1
    remaining_experts = max(0, total_experts - gpu_cache_slots)
    usable_host_mb = max(0.0, hw.host_available_mb - pinned_ram_reserve_mb)
    max_pinned_slots = int(usable_host_mb // expert_size_mb)
    pinned_ram_slots = min(remaining_experts, max_pinned_slots)
    disk_cold_slots = max(0, remaining_experts - pinned_ram_slots)

    return TierPlan(
        vram_budget_mb=round(effective_budget_mb, 1),
        backbone_mb=round(backbone_mb, 1),
        activation_and_workspace_mb=round(act_ws_mb, 1),
        ring_staging_mb=round(ring_staging_mb, 1),
        tier1_expert_budget_mb=round(gpu_cache_slots * expert_size_mb, 1),
        expert_size_mb=round(expert_size_mb, 4),
        num_layers=num_layers,
        experts_per_layer=experts_per_layer,
        total_experts=total_experts,
        gpu_cache_slots=gpu_cache_slots,
        pinned_ram_slots=pinned_ram_slots,
        disk_cold_slots=disk_cold_slots,
        ring_layers=ring_layers,
        dequant_chunk_experts=dequant_chunk_experts,
        enable_tier3_disk=disk_cold_slots > 0,
    )

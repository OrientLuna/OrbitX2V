"""Tiered UINT4 expert storage across GPU Cache (Tier-1) and Pinned Host Arena (Tier-2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch


@dataclass(frozen=True)
class ExpertTensorSpec:
    """Layout metadata for one 3D grouped expert tensor (w1, w2, or w3)."""

    name: str
    num_experts: int
    out_dim: int
    in_dim: int
    group_size: int
    packed_bytes_per_expert: int
    scale_shape_per_expert: tuple[int, ...]
    zp_shape_per_expert: tuple[int, ...]
    result_dtype: torch.dtype
    scale_dtype: torch.dtype
    quantized_weight_shape_per_expert: tuple[int, ...]

    @property
    def bytes_per_expert(self) -> int:
        scale_elems = math.prod(self.scale_shape_per_expert)
        zp_elems = math.prod(self.zp_shape_per_expert)
        dtype_bytes = 2 if self.scale_dtype in (torch.bfloat16, torch.float16) else 4
        return self.packed_bytes_per_expert + (scale_elems + zp_elems) * dtype_bytes


def slice_expert_tensors(
    weight: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor | None,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """View a flat packed SDNQ 3D weight as contiguous [E, ...] per-expert tensors."""
    if weight.numel() % num_experts != 0:
        raise ValueError(f"Packed weight numel {weight.numel()} not divisible by num_experts={num_experts}")
    w_view = weight.detach().contiguous().view(num_experts, -1)
    s_view = scale.detach().contiguous()
    if zero_point is None:
        zp_view = torch.zeros_like(s_view)
    else:
        zp_view = zero_point.detach().contiguous()
    if s_view.shape[0] != num_experts or zp_view.shape[0] != num_experts:
        raise ValueError(
            f"Expected leading dim {num_experts} for scale/zp, got {tuple(s_view.shape)} / {tuple(zp_view.shape)}"
        )
    return w_view, s_view, zp_view


def dequantize_uint4_experts(
    w_packed: torch.Tensor,  # [K, P] uint8
    scale: torch.Tensor,     # [K, out, ng, 1] bf16
    zero_point: torch.Tensor,  # [K, out, ng, 1] bf16
    *,
    out_dim: int,
    in_dim: int,
    group_size: int = 32,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Lossless vectorized UINT4 asymmetric dequantization for arbitrary subset K experts.

    Exact mathematical match to sdnq's unpack_uint4 + dequantize_asymmetric:
        lo = packed & 0x0F, hi = packed >> 4
        result = addcmul(zero_point, q, scale).view(K, out_dim, in_dim)
    """
    k = int(w_packed.shape[0])
    if k == 0:
        return w_packed.new_empty((0, out_dim, in_dim), dtype=out_dtype)
    num_groups = in_dim // group_size
    if num_groups * group_size != in_dim:
        raise ValueError(f"in_dim={in_dim} must be divisible by group_size={group_size}")

    lo = torch.bitwise_and(w_packed, 0x0F)
    hi = torch.bitwise_right_shift(w_packed, 4)
    unpacked = torch.stack((lo, hi), dim=-1).view(k, out_dim, num_groups, group_size)
    bf16_q = unpacked.to(dtype=scale.dtype)
    deq = torch.addcmul(zero_point, bf16_q, scale).view(k, out_dim, in_dim)
    if deq.dtype != out_dtype:
        deq = deq.to(out_dtype)
    return deq


class LayerExpertPayload:
    """Host + Tier-1 GPU storage for one MoE layer's 128 experts across w1/w2/w3."""

    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        specs: dict[str, ExpertTensorSpec],
        host_w: dict[str, torch.Tensor],
        host_s: dict[str, torch.Tensor],
        host_zp: dict[str, torch.Tensor],
    ) -> None:
        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.specs = specs
        # Tier-2 PinnedArena tensors on CPU (pinned=True if host RAM allows)
        self.host_w = host_w
        self.host_s = host_s
        self.host_zp = host_zp

        # Tier-1 GPU resident subset (populated by TieredExpertStore.allocate_tier1)
        # Stored in compact packed order along dim-0; gpu_pos[e] gives row in gpu_* or -1 if cold
        self.gpu_pos = torch.full((num_experts,), -1, dtype=torch.int32)
        self.resident_ids: torch.Tensor = torch.empty((0,), dtype=torch.int64)
        self.gpu_w: dict[str, torch.Tensor] = {}
        self.gpu_s: dict[str, torch.Tensor] = {}
        self.gpu_zp: dict[str, torch.Tensor] = {}

        # Staging buffer index if staged cleanly
        self.cold_ids: list[int] = list(range(num_experts))
        self.cold_host_w: dict[str, torch.Tensor] = {}
        self.cold_host_s: dict[str, torch.Tensor] = {}
        self.cold_host_zp: dict[str, torch.Tensor] = {}
        # Coalesced single flat PinnedArena buffer per layer + aligned view metadata
        self.cold_flat_host: torch.Tensor = torch.empty((0,), dtype=torch.uint8)
        self.cold_flat_bytes: int = 0
        self.cold_flat_layout: dict[
            str,
            tuple[
                int, int, tuple[int, ...], torch.dtype,
                int, int, tuple[int, ...], torch.dtype,
                int, int, tuple[int, ...], torch.dtype,
            ],
        ] = {}
        # Map expert_id -> index inside cold_ids (or -1 if resident)
        self.cold_pos = torch.arange(num_experts, dtype=torch.int32)
        self.is_resident_list: list[bool] = [False] * num_experts


def compute_resident_mask(
    num_layers: int,
    experts_per_layer: int,
    gpu_slots_total: int,
    *,
    priority_scores: Optional[torch.Tensor] = None,
    pin_layer0_full: bool = True,
) -> torch.Tensor:
    """Compute the [num_layers, experts_per_layer] boolean mask of Tier-1 GPU-resident experts."""
    L = int(num_layers)
    E = int(experts_per_layer)
    slots = max(0, min(int(gpu_slots_total), L * E))
    resident_mask = torch.zeros((L, E), dtype=torch.bool)
    start_layer = 0
    rem_slots = slots
    if pin_layer0_full and L > 0 and slots >= E:
        resident_mask[0, :] = True
        start_layer = 1
        rem_slots = slots - E

    rem_layers = L - start_layer
    if rem_slots > 0 and rem_layers > 0:
        if priority_scores is not None:
            flat_scores = priority_scores[start_layer:].reshape(-1)
            k = min(rem_slots, flat_scores.numel())
            _, top_flat = torch.topk(flat_scores, k=k)
            sub_mask = torch.zeros((rem_layers * E,), dtype=torch.bool)
            sub_mask[top_flat] = True
            resident_mask[start_layer:] = sub_mask.view(rem_layers, E)
        else:
            per_layer = rem_slots // rem_layers
            rem = rem_slots % rem_layers
            for offset_li in range(rem_layers):
                li = start_layer + offset_li
                cnt = per_layer + (1 if offset_li < rem else 0)
                if cnt > 0:
                    resident_mask[li, :cnt] = True
    return resident_mask


class TieredExpertStore:
    """Two-tier expert store: Tier-1 (Accelerator VRAM Cache) + Tier-2 (Host Arena)."""

    def __init__(
        self,
        layers: list[LayerExpertPayload],
        *,
        device: torch.device | str = "cuda",
        pin_cold_memory: bool = True,
        use_exact_page_pinning: bool = True,
        pinned_pool: Any | None = None,
    ) -> None:
        self.layers = layers
        self.num_layers = len(layers)
        self.experts_per_layer = layers[0].num_experts if layers else 0
        self.device = torch.device(device)
        self.pin_cold_memory = pin_cold_memory
        self.use_exact_page_pinning = bool(use_exact_page_pinning)
        self.tier1_allocated_bytes = 0
        self.tier2_pinned_bytes = 0
        from .pinned_memory import ExactPinnedPool

        self._pinned_pool = pinned_pool if pinned_pool is not None else ExactPinnedPool()

    @property
    def expert_size_mb(self) -> float:
        """Total compressed payload size (packed weights + scales + zero_points) per expert in MiB."""
        if not self.layers:
            return 0.0
        total_b = sum(sp.bytes_per_expert for sp in self.layers[0].specs.values())
        return total_b / (1024.0**2)

    @classmethod
    def from_moe_blocks(
        cls,
        moe_blocks: Sequence[tuple[int, object]],
        *,
        device: torch.device | str = "cuda",
        pin_all: bool = False,
        pin_cold_memory: bool = True,
        use_exact_page_pinning: bool = True,
    ) -> "TieredExpertStore":
        """Extract [E, ...] contiguous per-expert slices from SDNQExpertWeight modules."""
        layers: list[LayerExpertPayload] = []
        for layer_idx, moe in moe_blocks:
            experts_mod = moe.experts
            num_experts = int(moe.num_experts)
            specs: dict[str, ExpertTensorSpec] = {}
            host_w: dict[str, torch.Tensor] = {}
            host_s: dict[str, torch.Tensor] = {}
            host_zp: dict[str, torch.Tensor] = {}
            for name in ("w1", "w2", "w3"):
                sdnq_w = getattr(experts_mod, f"{name}_sdnq")
                meta = sdnq_w.metadata
                orig_shape = meta["original_shape"]
                q_shape = meta["quantized_weight_shape"]
                group_size = int(meta["group_size"])
                w_v, s_v, zp_v = slice_expert_tensors(
                    sdnq_w.weight.cpu(),
                    sdnq_w.scale.cpu(),
                    None if sdnq_w.zero_point is None else sdnq_w.zero_point.cpu(),
                    num_experts,
                )
                if pin_all:
                    w_v = w_v.pin_memory()
                    s_v = s_v.pin_memory()
                    zp_v = zp_v.pin_memory()
                else:
                    w_v = w_v.clone()
                    s_v = s_v.clone()
                    zp_v = zp_v.clone()

                specs[name] = ExpertTensorSpec(
                    name=name,
                    num_experts=num_experts,
                    out_dim=int(orig_shape[1]),
                    in_dim=int(orig_shape[2]),
                    group_size=group_size,
                    packed_bytes_per_expert=int(w_v.shape[1]),
                    scale_shape_per_expert=tuple(int(x) for x in s_v.shape[1:]),
                    zp_shape_per_expert=tuple(int(x) for x in zp_v.shape[1:]),
                    result_dtype=sdnq_w.scale.dtype,
                    scale_dtype=sdnq_w.scale.dtype,
                    quantized_weight_shape_per_expert=tuple(int(x) for x in q_shape[1:]),
                )
                host_w[name] = w_v
                host_s[name] = s_v
                host_zp[name] = zp_v
            layers.append(
                LayerExpertPayload(
                    layer_idx=layer_idx,
                    num_experts=num_experts,
                    specs=specs,
                    host_w=host_w,
                    host_s=host_s,
                    host_zp=host_zp,
                )
            )
        return cls(
            layers,
            device=device,
            pin_cold_memory=pin_cold_memory,
            use_exact_page_pinning=use_exact_page_pinning,
        )

    def place_experts(
        self,
        gpu_slots_total: int,
        *,
        priority_scores: torch.Tensor | None = None,
        pin_layer0_full: bool = True,
    ) -> dict[str, int]:
        """Distribute Tier-1 GPU resident slots across layers by priority or uniform whole-layer cut.

        When `pin_layer0_full` is True and `gpu_slots_total >= E`, Layer 0 is kept 100% resident
        in VRAM so the Transformer begins each pass with zero Layer-0 cold H2D stalls. Remaining
        slots are distributed across Layers 1..L-1 via `priority_scores` or uniform allocation.
        """
        self.clear_tier1()
        resident_mask = compute_resident_mask(
            self.num_layers,
            self.experts_per_layer,
            gpu_slots_total,
            priority_scores=priority_scores,
            pin_layer0_full=pin_layer0_full,
        )

        total_gpu_bytes = 0
        total_pinned_bytes = 0
        total_resident = 0
        total_cold = 0

        for li, layer in enumerate(self.layers):
            res_ids = torch.where(resident_mask[li])[0].to(torch.int64)
            cold_ids = torch.where(~resident_mask[li])[0].to(torch.int64)
            layer.resident_ids = res_ids
            layer.cold_ids = cold_ids.tolist()
            layer.gpu_pos.fill_(-1)
            layer.cold_pos.fill_(-1)
            if res_ids.numel() > 0:
                layer.gpu_pos[res_ids] = torch.arange(res_ids.numel(), dtype=torch.int32)
            if cold_ids.numel() > 0:
                layer.cold_pos[cold_ids] = torch.arange(cold_ids.numel(), dtype=torch.int32)

            # Move Tier-1 resident experts to GPU VRAM; coalesce ALL cold experts into 1 flat PinnedArena buffer
            cold_chunks: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            for name in ("w1", "w2", "w3"):
                if res_ids.numel() > 0:
                    gw = layer.host_w[name][res_ids].to(self.device, non_blocking=False).contiguous()
                    gs = layer.host_s[name][res_ids].to(self.device, non_blocking=False).contiguous()
                    gzp = layer.host_zp[name][res_ids].to(self.device, non_blocking=False).contiguous()
                    layer.gpu_w[name] = gw
                    layer.gpu_s[name] = gs
                    layer.gpu_zp[name] = gzp
                    total_gpu_bytes += gw.nbytes + gs.nbytes + gzp.nbytes
                else:
                    layer.gpu_w[name] = torch.empty((0, layer.specs[name].packed_bytes_per_expert), dtype=torch.uint8, device=self.device)
                    layer.gpu_s[name] = torch.empty((0, *layer.specs[name].scale_shape_per_expert), dtype=layer.specs[name].scale_dtype, device=self.device)
                    layer.gpu_zp[name] = torch.empty((0, *layer.specs[name].zp_shape_per_expert), dtype=layer.specs[name].scale_dtype, device=self.device)

                if cold_ids.numel() > 0:
                    cw = layer.host_w[name][cold_ids].contiguous()
                    cs = layer.host_s[name][cold_ids].contiguous()
                    czp = layer.host_zp[name][cold_ids].contiguous()
                    cold_chunks.append((name, cw, cs, czp))
                else:
                    layer.cold_host_w[name] = torch.empty((0,), dtype=torch.uint8)
                    layer.cold_host_s[name] = torch.empty((0,), dtype=layer.specs[name].scale_dtype)
                    layer.cold_host_zp[name] = torch.empty((0,), dtype=layer.specs[name].scale_dtype)

            if cold_chunks:
                align = 256
                offset = 0
                layout = {}
                for name, cw, cs, czp in cold_chunks:
                    w_off = offset
                    w_len = cw.nbytes
                    offset = ((w_off + w_len + align - 1) // align) * align
                    s_off = offset
                    s_len = cs.nbytes
                    offset = ((s_off + s_len + align - 1) // align) * align
                    zp_off = offset
                    zp_len = czp.nbytes
                    offset = ((zp_off + zp_len + align - 1) // align) * align
                    layout[name] = (
                        w_off, w_len, tuple(cw.shape), cw.dtype,
                        s_off, s_len, tuple(cs.shape), cs.dtype,
                        zp_off, zp_len, tuple(czp.shape), czp.dtype,
                    )
                from .backends.runtime import HostMemoryManager

                eff_pin = bool(self.pin_cold_memory and HostMemoryManager.effective_host_available_bytes() >= offset * 2 + 2 * (1024**3))
                if self.use_exact_page_pinning:
                    reg_before = self._pinned_pool.registered_bytes
                    flat_host = self._pinned_pool.alloc(offset, pin=eff_pin)
                    did_pin = bool(self._pinned_pool.registered_bytes > reg_before)
                else:
                    use_torch_pin = bool(eff_pin and torch.cuda.is_available() and self.device.type == "cuda")
                    flat_host = torch.empty((offset,), dtype=torch.uint8, pin_memory=use_torch_pin)
                    did_pin = use_torch_pin
                for name, cw, cs, czp in cold_chunks:
                    wo, wl, ws, wd, so, sl, ss, sd, zo, zl, zs, zd = layout[name]
                    flat_host[wo : wo + wl].copy_(cw.reshape(-1).view(torch.uint8))
                    flat_host[so : so + sl].copy_(cs.reshape(-1).view(torch.uint8))
                    flat_host[zo : zo + zl].copy_(czp.reshape(-1).view(torch.uint8))
                    # Also keep view references into flat_host for compatibility
                    layer.cold_host_w[name] = flat_host[wo : wo + wl].view(wd).view(ws)
                    layer.cold_host_s[name] = flat_host[so : so + sl].view(sd).view(ss)
                    layer.cold_host_zp[name] = flat_host[zo : zo + zl].view(zd).view(zs)
                layer.cold_flat_host = flat_host
                layer.cold_flat_bytes = offset
                layer.cold_flat_layout = layout
                if did_pin:
                    total_pinned_bytes += offset
            else:
                layer.cold_flat_host = torch.empty((0,), dtype=torch.uint8)
                layer.cold_flat_bytes = 0
                layer.cold_flat_layout = {}

            layer.gpu_pos_dev = layer.gpu_pos.to(self.device)
            layer.cold_pos_dev = layer.cold_pos.to(self.device)
            layer.is_resident_list = [bool(x) for x in resident_mask[li].tolist()]
            total_resident += int(res_ids.numel())
            total_cold += int(cold_ids.numel())

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self.tier1_allocated_bytes = total_gpu_bytes
        self.tier2_pinned_bytes = total_pinned_bytes
        return {
            "resident_experts": total_resident,
            "cold_experts": total_cold,
            "tier1_mb": round(total_gpu_bytes / (1024.0**2), 2),
            "tier2_pinned_mb": round(total_pinned_bytes / (1024.0**2), 2),
        }

    def clear_tier1(self) -> None:
        from .pinned_memory import malloc_trim

        self._pinned_pool.unregister_all()
        for layer in self.layers:
            layer.gpu_w.clear()
            layer.gpu_s.clear()
            layer.gpu_zp.clear()
            layer.cold_host_w.clear()
            layer.cold_host_s.clear()
            layer.cold_host_zp.clear()
            layer.cold_flat_host = torch.empty((0,), dtype=torch.uint8)
            layer.cold_flat_bytes = 0
            layer.cold_flat_layout.clear()
            layer.is_resident_list = [False] * layer.num_experts
            if hasattr(layer, "gpu_pos_dev"):
                delattr(layer, "gpu_pos_dev")
            if hasattr(layer, "cold_pos_dev"):
                delattr(layer, "cold_pos_dev")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.tier1_allocated_bytes = 0
        self.tier2_pinned_bytes = 0
        malloc_trim(0)

    def release_full_host_copies(self) -> None:
        """Drop non-pinned full CPU master tensors after Tier-1 & Tier-2 PinnedArena are populated."""
        from .pinned_memory import malloc_trim

        for layer in self.layers:
            layer.host_w.clear()
            layer.host_s.clear()
            layer.host_zp.clear()
        malloc_trim(0)

    def close(self) -> None:
        """Unregister exact-pinned host buffers (cudaHostUnregister) and free Tier-1 GPU state."""
        self.clear_tier1()
        self.release_full_host_copies()


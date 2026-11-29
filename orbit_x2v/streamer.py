"""Async DMA Ring Streaming Engine & Micro-Chunked Active-Only UINT4 MoE Executor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .kernels import (
    FUSED_BLOCK_M,
    HAS_TRITON,
    triton_dequantize_uint4,
    triton_dequantize_uint4_tiered,
    triton_tiered_w4a16_moe_ffn,
)
from .tiers import LayerExpertPayload, TieredExpertStore


@dataclass
class RingSlot:
    flat_buf: torch.Tensor
    w: dict[str, torch.Tensor]
    s: dict[str, torch.Tensor]
    zp: dict[str, torch.Tensor]
    dma_done: torch.cuda.Event
    compute_done: torch.cuda.Event


class LayerStreamingEngine:
    """Overlaps Tier-2->GPU coalesced async H2D DMA with Layer-L Attention & MoE compute.

    Implements a 2-slot (or N-slot) flat CUDA staging ring on a dedicated copy stream:
    all cold experts + scales + zero_points for layer L transfer in ONE single H2D DMA
    copy, combined with single-pass Triton UINT4->BF16 dequantization reusing one fixed
    BF16 scratch workspace and zero-sync precomputed chunk gather tables.
    """

    def __init__(
        self,
        store: TieredExpertStore,
        *,
        ring_layers: int = 2,
        dequant_chunk_experts: int = 64,
        sparse_dequant_threshold: int | None = None,
        kernel_mode: str = "fused_w4a16",
    ) -> None:
        if kernel_mode not in ("fused_w4a16", "cublas_exact"):
            raise ValueError(f"Unsupported kernel_mode: {kernel_mode!r}")
        self.store = store
        self.device = store.device
        self.kernel_mode = kernel_mode
        self.dequant_chunk_experts = max(1, int(dequant_chunk_experts))
        n_exp0 = store.layers[0].num_experts if store.layers else 128
        self.sparse_dequant_threshold = (
            int(sparse_dequant_threshold)
            if sparse_dequant_threshold is not None
            else int(n_exp0 * 0.75)
        )
        self._layer_needs_cold_dma: list[bool] = [
            layer.cold_flat_bytes > 0 for layer in store.layers
        ]
        self._prefetched_this_step: list[bool] = [False for _ in store.layers]
        self._layer_pos_lists: list[tuple[list[int], list[int]]] = [
            (layer.gpu_pos.tolist(), layer.cold_pos.tolist()) for layer in store.layers
        ]
        self._layer_is_cold_gpu: list[torch.Tensor] = [
            (layer.gpu_pos < 0).to(dtype=torch.int32, device=self.device) for layer in store.layers
        ]
        self._layer_src_row_gpu: list[torch.Tensor] = [
            torch.where(layer.gpu_pos >= 0, layer.gpu_pos, layer.cold_pos).to(dtype=torch.int32, device=self.device)
            for layer in store.layers
        ]

        self.max_cold_per_layer = max(
            (len(layer.cold_ids) for layer in store.layers),
            default=0,
        )
        self.max_cold_flat_bytes = max(
            (layer.cold_flat_bytes for layer in store.layers),
            default=0,
        )
        self.ring_layers = int(ring_layers) if self.max_cold_flat_bytes > 0 else 0
        self.copy_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=self.device) if self.ring_layers > 0 else None
        )

        # Allocate flat staging ring buffers for coalesced single-DMA transfer per layer
        self.ring: list[RingSlot] = []
        self._layer_ring_views: list[
            dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
        ] = []
        ref_specs = store.layers[0].specs
        if self.ring_layers > 0:
            for _ in range(self.ring_layers):
                flat_buf = torch.empty(
                    (self.max_cold_flat_bytes,), dtype=torch.uint8, device=self.device
                )
                self.ring.append(
                    RingSlot(
                        flat_buf=flat_buf,
                        w={},
                        s={},
                        zp={},
                        dma_done=torch.cuda.Event(enable_timing=False),
                        compute_done=torch.cuda.Event(enable_timing=False),
                    )
                )
            for li, layer in enumerate(store.layers):
                slot = self.ring[li % self.ring_layers]
                views: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
                for name, (wo, wl, ws, wd, so, sl, ss, sd, zo, zl, zs, zd) in layer.cold_flat_layout.items():
                    vw = slot.flat_buf[wo : wo + wl].view(wd).view(ws)
                    vs = slot.flat_buf[so : so + sl].view(sd).view(ss)
                    vzp = slot.flat_buf[zo : zo + zl].view(zd).view(zs)
                    views[name] = (vw, vs, vzp)
                self._layer_ring_views.append(views)
        else:
            self._layer_ring_views = [{} for _ in store.layers]

        # BF16 weight scratch only needed in cublas_exact mode; fused_w4a16 saves ~192 MiB VRAM
        max_mat_elems = max(
            ref_specs[n].out_dim * ref_specs[n].in_dim for n in ("w1", "w2", "w3")
        )
        if self.kernel_mode == "cublas_exact":
            self.bf16_scratch = torch.empty(
                (self.dequant_chunk_experts * max_mat_elems,),
                dtype=torch.bfloat16,
                device=self.device,
            )
        else:
            self.bf16_scratch = torch.empty((0,), dtype=torch.bfloat16, device=self.device)

        # Reusable GPU tile schedule buffers for fused_w4a16 (zero per-step alloc/sync)
        self._sched_max_tiles = 0
        self._sched_tile_e = torch.empty((0,), dtype=torch.int32, device=self.device)
        self._sched_tile_m0 = torch.empty((0,), dtype=torch.int32, device=self.device)
        self._sched_tile_m1 = torch.empty((0,), dtype=torch.int32, device=self.device)
        self._sched_num_tiles = torch.empty((1,), dtype=torch.int32, device=self.device)

        # Precomputed per-layer zero-copy tiered chunk plans on GPU (zero runtime gather copies!)
        # Each entry: (e_start, e_end, is_cold_t, src_row_t, all_resident, is_identity_resident)
        self._chunk_plans: list[
            list[tuple[int, int, torch.Tensor, torch.Tensor, bool, bool]]
        ] = []
        for layer in store.layers:
            gp_list = layer.gpu_pos.tolist()
            cp_list = layer.cold_pos.tolist()
            layer_chunks = []
            for e_start in range(0, layer.num_experts, self.dequant_chunk_experts):
                e_end = min(e_start + self.dequant_chunk_experts, layer.num_experts)
                is_cold_l: list[int] = []
                src_row_l: list[int] = []
                all_res = True
                for eid in range(e_start, e_end):
                    gp = gp_list[eid]
                    if gp >= 0:
                        is_cold_l.append(0)
                        src_row_l.append(gp)
                    else:
                        is_cold_l.append(1)
                        src_row_l.append(cp_list[eid])
                        all_res = False
                is_identity_res = all_res and (src_row_l == list(range(e_start, e_end)))
                layer_chunks.append(
                    (
                        e_start,
                        e_end,
                        torch.tensor(is_cold_l, dtype=torch.int32, device=self.device),
                        torch.tensor(src_row_l, dtype=torch.int32, device=self.device),
                        all_res,
                        is_identity_res,
                    )
                )
            self._chunk_plans.append(layer_chunks)

        # Telemetry
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats = {
            "moe_calls": 0,
            "fused_w4a16_calls": 0,
            "active_expert_evals": 0,
            "total_expert_evals": 0,
            "tier1_hits": 0,
            "tier2_misses": 0,
            "dma_cold_bytes": 0,
            "cold_dma_skips": 0,
            "sparse_dequant_calls": 0,
            "dequant_experts_total": 0,
        }

    def set_layer_needs_cold_dma(self, layer_idx: int, needs_cold: bool) -> None:
        """Allow router/scheduler to disable cold DMA prefetch when S_l ⊂ Tier-1."""
        layer = self.store.layers[layer_idx]
        self._layer_needs_cold_dma[layer_idx] = bool(needs_cold) and (layer.cold_flat_bytes > 0)

    def reset_cold_dma_hints(self) -> None:
        self._layer_needs_cold_dma = [layer.cold_flat_bytes > 0 for layer in self.store.layers]

    def workspace_bytes(self) -> int:
        ring_bytes = sum(slot.flat_buf.nbytes for slot in self.ring)
        return ring_bytes + self.bf16_scratch.nbytes

    def _enqueue_prefetch(self, layer_idx: int) -> None:
        if self.ring_layers == 0 or layer_idx >= self.store.num_layers:
            return
        layer = self.store.layers[layer_idx]
        nbytes = layer.cold_flat_bytes
        if nbytes > 0 and not self._layer_needs_cold_dma[layer_idx]:
            self.stats["cold_dma_skips"] += 1
            self._prefetched_this_step[layer_idx] = False
            return
        slot = self.ring[layer_idx % self.ring_layers]
        assert self.copy_stream is not None
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(slot.compute_done)
            if nbytes > 0:
                slot.flat_buf[:nbytes].copy_(layer.cold_flat_host, non_blocking=True)
                self.stats["dma_cold_bytes"] += nbytes
                self._prefetched_this_step[layer_idx] = True
            slot.dma_done.record(self.copy_stream)

    def prefetch_layer(self, layer_idx: int) -> None:
        self._enqueue_prefetch(layer_idx)

    def begin_forward(self) -> None:
        if self.ring_layers == 0:
            return
        for i in range(len(self._prefetched_this_step)):
            self._prefetched_this_step[i] = False
        main_stream = torch.cuda.current_stream(self.device)
        for slot in self.ring:
            slot.compute_done.record(main_stream)
        if self.store.layers[0].cold_flat_bytes > 0:
            self._enqueue_prefetch(0)

    def on_block_start(self, layer_idx: int, *, defer_next_prefetch: bool = False) -> None:
        if self.ring_layers == 0 or defer_next_prefetch:
            return
        if layer_idx + 1 < self.store.num_layers:
            self._enqueue_prefetch(layer_idx + 1)

    def on_block_end(self, layer_idx: int) -> None:
        if self.ring_layers == 0:
            return
        slot = self.ring[layer_idx % self.ring_layers]
        slot.compute_done.record(torch.cuda.current_stream(self.device))

    def _dequant_chunk_direct(
        self,
        layer: LayerExpertPayload,
        cold_views: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        matrix_name: str,
        e_start: int,
        e_end: int,
        is_cold_t: torch.Tensor,
        src_row_t: torch.Tensor,
        all_resident: bool,
        is_identity_resident: bool,
    ) -> torch.Tensor:
        sp = layer.specs[matrix_name]
        if self.bf16_scratch.numel() < self.dequant_chunk_experts * sp.out_dim * sp.in_dim:
            max_mat_elems = max(
                layer.specs[n].out_dim * layer.specs[n].in_dim for n in ("w1", "w2", "w3")
            )
            self.bf16_scratch = torch.empty(
                (self.dequant_chunk_experts * max_mat_elems,),
                dtype=torch.bfloat16,
                device=self.device,
            )
        out_buf = self.bf16_scratch.view(-1, sp.out_dim, sp.in_dim)
        if is_identity_resident:
            return triton_dequantize_uint4(
                layer.gpu_w[matrix_name][e_start:e_end],
                layer.gpu_s[matrix_name][e_start:e_end],
                layer.gpu_zp[matrix_name][e_start:e_end],
                out_dim=sp.out_dim,
                in_dim=sp.in_dim,
                group_size=sp.group_size,
                out=out_buf,
            )
        if not all_resident and cold_views:
            cw, cs, czp = cold_views[matrix_name]
        else:
            cw = cs = czp = None
        return triton_dequantize_uint4_tiered(
            layer.gpu_w[matrix_name],
            layer.gpu_s[matrix_name],
            layer.gpu_zp[matrix_name],
            cw,
            cs,
            czp,
            is_cold_t,
            src_row_t,
            out_dim=sp.out_dim,
            in_dim=sp.in_dim,
            group_size=sp.group_size,
            out=out_buf,
        )

    def _pad_chunk_tokens(
        self,
        chunk_tokens: torch.Tensor,  # [N_chunk_routes, H]
        chunk_counts: list[int],
        align: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int]]]:
        """Pack active expert token groups into align=8 padded tensor for _grouped_mm."""
        aligned = [((c + align - 1) // align) * align for c in chunk_counts]
        total_padded = sum(aligned)
        padded = chunk_tokens.new_zeros((total_padded, chunk_tokens.shape[-1]))
        spans: list[tuple[int, int, int]] = []  # (src_start, dst_start, c)
        src_cur = 0
        dst_cur = 0
        for c, a in zip(chunk_counts, aligned):
            if c > 0:
                padded[dst_cur : dst_cur + c].copy_(chunk_tokens[src_cur : src_cur + c])
                spans.append((src_cur, dst_cur, c))
            src_cur += c
            dst_cur += a
        offsets = torch.cumsum(
            torch.tensor(aligned, dtype=torch.int32, device=chunk_tokens.device),
            dim=0,
            dtype=torch.int32,
        )
        return padded, offsets, spans

    def _dequant_batch(
        self,
        layer: LayerExpertPayload,
        cold_views: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        matrix_name: str,
        batch_len: int,
        is_cold_t: torch.Tensor,
        src_row_t: torch.Tensor,
        all_resident: bool,
    ) -> torch.Tensor:
        sp = layer.specs[matrix_name]
        if self.bf16_scratch.numel() < batch_len * sp.out_dim * sp.in_dim:
            max_mat_elems = max(
                layer.specs[n].out_dim * layer.specs[n].in_dim for n in ("w1", "w2", "w3")
            )
            self.bf16_scratch = torch.empty(
                (self.dequant_chunk_experts * max_mat_elems,),
                dtype=torch.bfloat16,
                device=self.device,
            )
        out_buf = self.bf16_scratch[: batch_len * sp.out_dim * sp.in_dim].view(
            batch_len, sp.out_dim, sp.in_dim
        )
        if not all_resident and cold_views:
            cw, cs, czp = cold_views[matrix_name]
        else:
            cw = cs = czp = None
        return triton_dequantize_uint4_tiered(
            layer.gpu_w[matrix_name],
            layer.gpu_s[matrix_name],
            layer.gpu_zp[matrix_name],
            cw,
            cs,
            czp,
            is_cold_t,
            src_row_t,
            out_dim=sp.out_dim,
            in_dim=sp.in_dim,
            group_size=sp.group_size,
            out=out_buf,
        )

    def _run_batch_swiglu(
        self,
        layer: LayerExpertPayload,
        cold_views: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        x_bf16: torch.Tensor,
        out_bf16: torch.Tensor,
        active_slices: list[tuple[int, int, int, int, int]],
        chunk_n_tok: int,
        batch_len: int,
        is_cold_t: torch.Tensor,
        src_row_t: torch.Tensor,
        all_res: bool,
        e_start: int = 0,
        e_end: int = 0,
        is_id_res: bool = False,
    ) -> None:
        inter_dim = layer.specs["w1"].out_dim
        h1_buf = torch.empty((chunk_n_tok, inter_dim), dtype=torch.bfloat16, device=self.device)
        h3_buf = torch.empty((chunk_n_tok, inter_dim), dtype=torch.bfloat16, device=self.device)

        if is_id_res:
            w1_bf16 = self._dequant_chunk_direct(
                layer, cold_views, "w1", e_start, e_end, is_cold_t, src_row_t, all_res, True
            )
        else:
            w1_bf16 = self._dequant_batch(layer, cold_views, "w1", batch_len, is_cold_t, src_row_t, all_res)
        for li, g0, g1, l0, l1 in active_slices:
            torch.mm(x_bf16[g0:g1], w1_bf16[li].t(), out=h1_buf[l0:l1])
        F.silu(h1_buf, inplace=True)

        if is_id_res:
            w3_bf16 = self._dequant_chunk_direct(
                layer, cold_views, "w3", e_start, e_end, is_cold_t, src_row_t, all_res, True
            )
        else:
            w3_bf16 = self._dequant_batch(layer, cold_views, "w3", batch_len, is_cold_t, src_row_t, all_res)
        for li, g0, g1, l0, l1 in active_slices:
            torch.mm(x_bf16[g0:g1], w3_bf16[li].t(), out=h3_buf[l0:l1])
        h1_buf.mul_(h3_buf)
        del h3_buf

        if is_id_res:
            w2_bf16 = self._dequant_chunk_direct(
                layer, cold_views, "w2", e_start, e_end, is_cold_t, src_row_t, all_res, True
            )
        else:
            w2_bf16 = self._dequant_batch(layer, cold_views, "w2", batch_len, is_cold_t, src_row_t, all_res)
        for li, g0, g1, l0, l1 in active_slices:
            torch.mm(h1_buf[l0:l1], w2_bf16[li].t(), out=out_bf16[g0:g1])
        del h1_buf

    def _ensure_schedule_buffers(self, n_tok: int, num_experts: int) -> None:
        need = (n_tok + FUSED_BLOCK_M - 1) // FUSED_BLOCK_M + num_experts
        if need > self._sched_max_tiles:
            cap = max(need, 2048)
            self._sched_max_tiles = cap
            self._sched_tile_e = torch.empty((cap,), dtype=torch.int32, device=self.device)
            self._sched_tile_m0 = torch.empty((cap,), dtype=torch.int32, device=self.device)
            self._sched_tile_m1 = torch.empty((cap,), dtype=torch.int32, device=self.device)

    def run_moe_experts(
        self,
        layer_idx: int,
        permuted_tokens: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        """Execute active-only zero-copy tiered UINT4 MoE over Tier-1 + Tier-2 Ring."""
        layer = self.store.layers[layer_idx]
        n_tok = int(permuted_tokens.shape[0])
        if n_tok == 0:
            return permuted_tokens.new_zeros(permuted_tokens.shape)

        # Fast Fused Tiered W4A16 Triton Grouped GEMM Path (zero counts.tolist() CPU-GPU sync!)
        sp1 = layer.specs["w1"]
        if (
            self.kernel_mode == "fused_w4a16"
            and HAS_TRITON
            and self.device.type == "cuda"
            and sp1.group_size == 32
            and (sp1.in_dim % 64 == 0)
            and (sp1.out_dim % 64 == 0)
        ):
            cold_views: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            if self.ring_layers > 0 and layer.cold_flat_bytes > 0:
                ring_slot = self.ring[layer_idx % self.ring_layers]
                if self._layer_needs_cold_dma[layer_idx] and not self._prefetched_this_step[layer_idx]:
                    assert self.copy_stream is not None
                    with torch.cuda.stream(self.copy_stream):
                        self.copy_stream.wait_event(ring_slot.compute_done)
                        ring_slot.flat_buf[: layer.cold_flat_bytes].copy_(layer.cold_flat_host, non_blocking=True)
                        self.stats["dma_cold_bytes"] += layer.cold_flat_bytes
                        ring_slot.dma_done.record(self.copy_stream)
                    self._prefetched_this_step[layer_idx] = True
                if self._prefetched_this_step[layer_idx]:
                    torch.cuda.current_stream(self.device).wait_event(ring_slot.dma_done)
                    cold_views = self._layer_ring_views[layer_idx]

            self.stats["moe_calls"] += 1
            self.stats["fused_w4a16_calls"] += 1
            self.stats["total_expert_evals"] += layer.num_experts
            x_bf16 = permuted_tokens if permuted_tokens.dtype == torch.bfloat16 else permuted_tokens.bfloat16()
            self._ensure_schedule_buffers(n_tok, layer.num_experts)
            out_bf16 = triton_tiered_w4a16_moe_ffn(
                x_bf16,
                counts,
                layer.gpu_w,
                layer.gpu_s,
                layer.gpu_zp,
                cold_views,
                self._layer_is_cold_gpu[layer_idx],
                self._layer_src_row_gpu[layer_idx],
                self._sched_tile_e,
                self._sched_tile_m0,
                self._sched_tile_m1,
                self._sched_num_tiles,
                num_experts=layer.num_experts,
                inter_dim=sp1.out_dim,
                hidden_dim=sp1.in_dim,
            )
            return out_bf16 if out_bf16.dtype == permuted_tokens.dtype else out_bf16.type_as(permuted_tokens)

        counts_list = counts.tolist()

        # Build sorted active expert spans in permuted_tokens order (zero GPU sync!)
        is_res_list = layer.is_resident_list
        active_items: list[tuple[int, int, int, int]] = []
        tok_cur = 0
        for e, c in enumerate(counts_list):
            ci = int(c)
            if ci > 0:
                active_items.append((e, tok_cur, tok_cur + ci, ci))
                tok_cur += ci

        num_active = len(active_items)
        has_cold_active = any(not is_res_list[e] for e, _, _, _ in active_items)

        cold_views: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        if self.ring_layers > 0 and layer.cold_flat_bytes > 0 and has_cold_active:
            ring_slot = self.ring[layer_idx % self.ring_layers]
            if not self._prefetched_this_step[layer_idx]:
                # Safety fallback if cold DMA was skipped via stale hint
                assert self.copy_stream is not None
                with torch.cuda.stream(self.copy_stream):
                    self.copy_stream.wait_event(ring_slot.compute_done)
                    ring_slot.flat_buf[: layer.cold_flat_bytes].copy_(layer.cold_flat_host, non_blocking=True)
                    self.stats["dma_cold_bytes"] += layer.cold_flat_bytes
                    ring_slot.dma_done.record(self.copy_stream)
                self._prefetched_this_step[layer_idx] = True
            torch.cuda.current_stream(self.device).wait_event(ring_slot.dma_done)
            cold_views = self._layer_ring_views[layer_idx]

        # Telemetry
        self.stats["moe_calls"] += 1
        self.stats["active_expert_evals"] += num_active
        self.stats["total_expert_evals"] += layer.num_experts
        res_count = sum(1 for e, _, _, _ in active_items if is_res_list[e])
        self.stats["tier1_hits"] += res_count
        self.stats["tier2_misses"] += num_active - res_count

        x_bf16 = permuted_tokens if permuted_tokens.dtype == torch.bfloat16 else permuted_tokens.bfloat16()
        out_bf16 = permuted_tokens.new_empty(permuted_tokens.shape, dtype=torch.bfloat16)

        # Fast Sparse-Active Path: dequantize ONLY active experts (e.g. K=48/64 instead of 128)
        if num_active <= self.sparse_dequant_threshold:
            self.stats["sparse_dequant_calls"] += 1
            gp_list, cp_list = self._layer_pos_lists[layer_idx]
            for b0 in range(0, num_active, self.dequant_chunk_experts):
                batch = active_items[b0 : b0 + self.dequant_chunk_experts]
                is_cold_l: list[int] = []
                src_row_l: list[int] = []
                active_slices: list[tuple[int, int, int, int, int]] = []
                batch_all_res = True
                off = 0
                for li, (eid, g0, g1, c) in enumerate(batch):
                    gp = gp_list[eid]
                    if gp >= 0:
                        is_cold_l.append(0)
                        src_row_l.append(gp)
                    else:
                        is_cold_l.append(1)
                        src_row_l.append(cp_list[eid])
                        batch_all_res = False
                    active_slices.append((li, g0, g1, off, off + c))
                    off += c
                is_cold_t = torch.tensor(is_cold_l, dtype=torch.int32, device=self.device)
                src_row_t = torch.tensor(src_row_l, dtype=torch.int32, device=self.device)
                self.stats["dequant_experts_total"] += len(batch)
                self._run_batch_swiglu(
                    layer, cold_views, x_bf16, out_bf16,
                    active_slices, off, len(batch), is_cold_t, src_row_t, batch_all_res,
                )
            return out_bf16 if out_bf16.dtype == permuted_tokens.dtype else out_bf16.type_as(permuted_tokens)

        # Standard full-chunk path (when nearly all 128 experts are active or Layer 0 is all-resident)
        tok_cursor = 0
        for e_start, e_end, is_cold_t, src_row_t, all_res, is_id_res in self._chunk_plans[layer_idx]:
            chunk_counts = [int(counts_list[e]) for e in range(e_start, e_end)]
            chunk_n_tok = sum(chunk_counts)
            if chunk_n_tok == 0:
                continue

            active_slices = []
            off = 0
            for li, c in enumerate(chunk_counts):
                if c > 0:
                    active_slices.append((li, tok_cursor + off, tok_cursor + off + c, off, off + c))
                    off += c

            self.stats["dequant_experts_total"] += (e_end - e_start)
            self._run_batch_swiglu(
                layer, cold_views, x_bf16, out_bf16,
                active_slices, chunk_n_tok, e_end - e_start,
                is_cold_t, src_row_t, all_res, e_start, e_end, is_id_res,
            )
            tok_cursor += chunk_n_tok

        return out_bf16 if out_bf16.dtype == permuted_tokens.dtype else out_bf16.type_as(permuted_tokens)

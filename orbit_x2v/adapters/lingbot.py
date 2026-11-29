"""LingBot-Video-MoE adapter plugging into OrbitX2V TieredExpertStore & LayerStreamingEngine."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Optional

import torch

from ..hardware import HardwareProfile, TierPlan, auto_tune_plan, detect_hardware
from ..scheduler import _release_cuda_cache
from ..step_cache import AdaptiveStepCache
from ..streamer import LayerStreamingEngine
from ..tiers import TieredExpertStore


class LingBotMoEAdapter:
    """Wraps LingBotVideoTransformer3DModel with expert-granularity tiered streaming."""

    def __init__(
        self,
        transformer: torch.nn.Module,
        store: TieredExpertStore,
        plan: TierPlan,
        hw: HardwareProfile,
        *,
        priority_scores: Optional[torch.Tensor] = None,
        defer_gpu_alloc: bool = False,
        step_cache_thresh: float = 0.0,
        step_cache_warmup: int = 4,
        step_cache_tail: int = 3,
        step_cache_max_skips: int = 2,
        moe_top_k: int = 0,
        pin_layer0_full: bool = True,
        kernel_mode: str = "fused_w4a16",
        device: torch.device | str = "cuda",
    ) -> None:
        self.transformer = transformer
        self.store = store
        self.plan = plan
        self.hw = hw
        self.device = torch.device(device)
        self._priority_scores = priority_scores
        self.moe_top_k = int(moe_top_k)
        self.pin_layer0_full = bool(pin_layer0_full)
        self.kernel_mode = str(kernel_mode)
        self.engine: Optional[LayerStreamingEngine] = None
        self.step_cache = AdaptiveStepCache(
            thresh=step_cache_thresh,
            warmup_steps=step_cache_warmup,
            tail_steps=step_cache_tail,
            max_consecutive_skips=step_cache_max_skips,
        )
        self._cur_step_idx = 0
        self._cur_branch_id = 0
        self._cur_b0_out: Optional[torch.Tensor] = None
        self._skip_blocks = False
        self._skipped_final_hidden: Optional[torch.Tensor] = None
        self._gpu_tiers_ready = False
        self._installed = False
        self._install_hooks()
        if not defer_gpu_alloc:
            self.prepare_gpu_tiers()

    @classmethod
    def from_pretrained(
        cls,
        model_root: str | Path,
        *,
        vram_budget_gb: float = 16.0,
        dequant_chunk_experts: int = 64,
        ring_layers: int = 2,
        expected_num_tokens: int = 12000,
        priority_scores: Optional[torch.Tensor] = None,
        measure_pcie: bool = False,
        defer_gpu_alloc: bool = False,
        step_cache_thresh: float = 0.0,
        step_cache_warmup: int = 4,
        step_cache_tail: int = 3,
        step_cache_max_skips: int = 2,
        moe_top_k: int = 0,
        pin_layer0_full: bool = True,
        kernel_mode: str = "fused_w4a16",
        device: torch.device | str = "cuda",
    ) -> "LingBotMoEAdapter":
        root_str = str(Path(model_root).resolve())
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        import lingbot_sdnq_runtime

        transformer = lingbot_sdnq_runtime.load_transformer(
            root_str,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            state_device="cpu",
        )
        return cls.from_transformer(
            transformer,
            vram_budget_gb=vram_budget_gb,
            dequant_chunk_experts=dequant_chunk_experts,
            ring_layers=ring_layers,
            expected_num_tokens=expected_num_tokens,
            priority_scores=priority_scores,
            measure_pcie=measure_pcie,
            defer_gpu_alloc=defer_gpu_alloc,
            step_cache_thresh=step_cache_thresh,
            step_cache_warmup=step_cache_warmup,
            step_cache_tail=step_cache_tail,
            step_cache_max_skips=step_cache_max_skips,
            moe_top_k=moe_top_k,
            pin_layer0_full=pin_layer0_full,
            kernel_mode=kernel_mode,
            device=device,
        )

    @classmethod
    def from_transformer(
        cls,
        transformer: torch.nn.Module,
        *,
        vram_budget_gb: float = 16.0,
        dequant_chunk_experts: int = 64,
        ring_layers: int = 2,
        expected_num_tokens: int = 12000,
        priority_scores: Optional[torch.Tensor] = None,
        measure_pcie: bool = False,
        defer_gpu_alloc: bool = False,
        step_cache_thresh: float = 0.0,
        step_cache_warmup: int = 4,
        step_cache_tail: int = 3,
        step_cache_max_skips: int = 2,
        moe_top_k: int = 0,
        pin_layer0_full: bool = True,
        kernel_mode: str = "fused_w4a16",
        device: torch.device | str = "cuda",
    ) -> "LingBotMoEAdapter":
        from lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock

        dev = torch.device(device)
        dev_idx = dev.index if dev.index is not None else 0
        hw = detect_hardware(dev_idx, measure_pcie=measure_pcie)
        if torch.cuda.get_device_capability(dev)[0] < 9 and LingBotVideoSparseMoeBlock._run_grouped_experts is not None:
            LingBotVideoSparseMoeBlock._run_grouped_experts = LingBotVideoSparseMoeBlock._run_experts_for_loop

        moe_blocks = [
            (idx, blk.ffn)
            for idx, blk in enumerate(transformer.blocks)
            if isinstance(blk.ffn, LingBotVideoSparseMoeBlock)
        ]
        if not moe_blocks:
            raise ValueError("No LingBotVideoSparseMoeBlock layers found in transformer.")

        num_layers = len(moe_blocks)
        sample_moe = moe_blocks[0][1]
        experts_per_layer = sample_moe.num_experts

        for _, blk in enumerate(transformer.blocks):
            if hasattr(blk.ffn, "router") and blk.ffn.router is not None:
                blk.ffn.router.float()

        store = TieredExpertStore.from_moe_blocks(
            moe_blocks,
            device=dev,
            pin_all=False,
            pin_cold_memory=True,
        )
        for _, moe in moe_blocks:
            for pname in ("w1_sdnq", "w2_sdnq", "w3_sdnq"):
                if hasattr(moe.experts, pname):
                    delattr(moe.experts, pname)
        _release_cuda_cache()

        backbone_mb = sum(p.numel() * p.element_size() for p in transformer.parameters()) / (1024.0**2)
        plan = auto_tune_plan(
            hw,
            vram_budget_gb=vram_budget_gb,
            backbone_mb=backbone_mb,
            expert_size_mb=store.expert_size_mb,
            num_layers=num_layers,
            experts_per_layer=experts_per_layer,
            num_tokens=expected_num_tokens,
            ring_layers=ring_layers,
            dequant_chunk_experts=dequant_chunk_experts,
        )
        return cls(
            transformer,
            store,
            plan,
            hw,
            priority_scores=priority_scores,
            defer_gpu_alloc=defer_gpu_alloc,
            step_cache_thresh=step_cache_thresh,
            step_cache_warmup=step_cache_warmup,
            step_cache_tail=step_cache_tail,
            step_cache_max_skips=step_cache_max_skips,
            moe_top_k=moe_top_k,
            pin_layer0_full=pin_layer0_full,
            kernel_mode=kernel_mode,
            device=dev,
        )

    def configure_step_cache(self, *, total_steps: int, num_branches: int = 1) -> None:
        self.step_cache.reset(total_steps=total_steps, num_branches=num_branches)

    def prepare_gpu_tiers(self) -> None:
        """Populate GPU Tier-1 Cache + Tier-2 PinnedArena + Streaming Ring (after Stage-1 encode)."""
        if self._gpu_tiers_ready:
            return
        self.store.place_experts(
            self.plan.gpu_cache_slots,
            priority_scores=self._priority_scores,
            pin_layer0_full=self.pin_layer0_full,
        )
        self.store.release_full_host_copies()
        self.engine = LayerStreamingEngine(
            self.store,
            ring_layers=self.plan.ring_layers,
            dequant_chunk_experts=self.plan.dequant_chunk_experts,
            kernel_mode=self.kernel_mode,
        )
        self._gpu_tiers_ready = True

    def _install_hooks(self) -> None:
        if self._installed:
            return
        from lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock

        adapter = self
        num_blocks = len(self.transformer.blocks)
        orig_transformer_forward = self.transformer.forward

        def wrapped_transformer_forward(tr_self, *args, **kwargs):
            adapter._cur_step_idx, adapter._cur_branch_id = adapter.step_cache.begin_forward()
            adapter._skip_blocks = False
            adapter._skipped_final_hidden = None
            adapter._cur_b0_out = None
            adapter.engine.begin_forward()
            out = orig_transformer_forward(*args, **kwargs)
            adapter._skip_blocks = False
            adapter._skipped_final_hidden = None
            adapter._cur_b0_out = None
            return out

        self.transformer.forward = types.MethodType(wrapped_transformer_forward, self.transformer)

        for idx, blk in enumerate(self.transformer.blocks):
            if not isinstance(blk.ffn, LingBotVideoSparseMoeBlock):
                continue

            def make_block_forward(layer_idx: int):
                def block_forward(
                    self_blk,
                    x,
                    temb6,
                    rotary_emb,
                    attention_mask=None,
                    moe_padding_mask=None,
                    packed_indices=None,
                    parallel_config=None,
                ):
                    if adapter._skip_blocks and layer_idx > 0:
                        if layer_idx == num_blocks - 1:
                            adapter._skip_blocks = False
                            assert adapter._skipped_final_hidden is not None
                            return adapter._skipped_final_hidden
                        return x

                    defer_next = adapter.step_cache.enabled and layer_idx == 0
                    adapter.engine.on_block_start(layer_idx, defer_next_prefetch=defer_next)
                    expected_tokens = x.shape[0] * x.shape[1]
                    if temb6.ndim != 2 or temb6.shape[0] != expected_tokens:
                        raise ValueError(
                            f"LingBotVideoBlock expects (B*S, 6D); got {tuple(temb6.shape)}."
                        )
                    mod = temb6.view(x.shape[0], x.shape[1], -1) + self_blk.scale_shift_table.unsqueeze(0)
                    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)
                    gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
                    scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp
                    to_q_dq = getattr(self_blk.attn.to_q, "sdnq_dequantizer", None)
                    bulk_dtype = (
                        to_q_dq.result_dtype if to_q_dq is not None else self_blk.attn.to_q.weight.dtype
                    )
                    attn_in = (self_blk.norm1(x) * scale_msa + shift_msa).to(bulk_dtype)
                    attn_out = self_blk.attn(
                        attn_in,
                        rotary_emb,
                        attention_mask,
                        packed_indices=packed_indices,
                        parallel_config=parallel_config,
                    )
                    x = x + (gate_msa * self_blk.norm_post_attn(attn_out)).to(x.dtype)
                    ffn_in = (self_blk.norm2(x) * scale_mlp + shift_mlp).to(bulk_dtype)
                    ffn_out = self_blk.ffn(ffn_in, padding_mask=moe_padding_mask)
                    ffn_normed = self_blk.norm_post_ffn(ffn_out)
                    out = x + (gate_mlp * ffn_normed).to(x.dtype)
                    adapter.engine.on_block_end(layer_idx)

                    if adapter.step_cache.enabled:
                        if layer_idx == 0:
                            adapter._cur_b0_out = out
                            if adapter.step_cache.should_skip(
                                adapter._cur_step_idx, adapter._cur_branch_id, out
                            ):
                                adapter._skip_blocks = True
                                adapter._skipped_final_hidden = adapter.step_cache.get_cached_output(
                                    adapter._cur_branch_id, out
                                )
                            else:
                                adapter.engine.prefetch_layer(1)
                        elif layer_idx == num_blocks - 1 and adapter._cur_b0_out is not None:
                            adapter.step_cache.update(
                                adapter._cur_branch_id, adapter._cur_b0_out, out
                            )

                    return out

                return block_forward

            blk.forward = types.MethodType(make_block_forward(idx), blk)

            def make_run_selected(layer_idx: int):
                def run_selected(self_moe, tokens: torch.Tensor, top_scores: torch.Tensor, top_indices: torch.Tensor):
                    if 0 < adapter.moe_top_k < top_scores.shape[1]:
                        orig_sum = top_scores.sum(dim=-1, keepdim=True)
                        kept_scores, keep_pos = torch.topk(
                            top_scores, k=adapter.moe_top_k, dim=-1, sorted=False
                        )
                        top_indices = top_indices.gather(1, keep_pos)
                        top_scores = kept_scores * (
                            orig_sum / (kept_scores.sum(dim=-1, keepdim=True) + 1e-12)
                        )
                    (
                        permuted_tokens,
                        counts,
                        sorted_positions,
                        sorted_scores,
                        num_tokens,
                        top_k,
                    ) = self_moe._reorder_tokens(tokens, top_scores, top_indices, self_moe.router.num_experts)
                    expert_out = adapter.engine.run_moe_experts(layer_idx, permuted_tokens, counts)
                    return self_moe._restore_tokens(
                        expert_out, sorted_positions, sorted_scores, num_tokens, top_k
                    )

                return run_selected

            blk.ffn._run_selected_experts = types.MethodType(make_run_selected(idx), blk.ffn)

        self._installed = True

    def activate_gpu(self) -> None:
        """Ensure Tier-1/Ring and Tier-0 shared backbone are on GPU."""
        self.prepare_gpu_tiers()
        self.transformer.to(self.device)

    def deactivate_gpu(self, *, release_backbone: bool = True, release_ring: bool = False) -> None:
        """Move Tier-0 shared backbone (and optionally ring scratch) off GPU before VAE."""
        if release_backbone:
            self.transformer.to("cpu")
        if release_ring and self.engine is not None:
            self.engine.ring.clear()
            self.engine.bf16_scratch = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
        if release_backbone or release_ring:
            _release_cuda_cache()

    def close(self) -> None:
        self.deactivate_gpu(release_backbone=True, release_ring=True)
        self.store.clear_tier1()
        _release_cuda_cache()

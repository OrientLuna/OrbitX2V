"""LingBot-Video-MoE adapter plugging into OrbitX2V TieredExpertStore & LayerStreamingEngine."""

from __future__ import annotations

import gc
import importlib
import json
import os
import sys
import types
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from ..fusion_kernels import (
    HAS_TRITON,
    triton_residual_gate_rmsnorm_,
    triton_rmsnorm_adaln_to_bf16,
    triton_rmsnorm_rope_inplace,
    triton_sage_fp8_full_attn,
)
from ..hardware import HardwareProfile, TierPlan, auto_tune_plan, detect_hardware
from ..pinned_memory import ExactPinnedPool, fadvise_dontneed, malloc_trim
from ..step_cache import AdaptiveStepCache
from ..streamer import LayerStreamingEngine


_ACTIVE_LINGBOT_RUNTIME_ROOT: str | None = None


def activate_lingbot_runtime_root(model_root: Path | str) -> Path:
    """Activate a local LingBot code root cleanly, evicting cached runtime modules on switch."""
    global _ACTIVE_LINGBOT_RUNTIME_ROOT
    resolved = Path(model_root).resolve()
    root_str = str(resolved)
    prev_root = _ACTIVE_LINGBOT_RUNTIME_ROOT
    if prev_root is not None and prev_root != root_str:
        while prev_root in sys.path:
            sys.path.remove(prev_root)
        for mod_name in list(sys.modules.keys()):
            if mod_name == "lingbot_sdnq_runtime" or mod_name == "lingbot_video" or mod_name.startswith("lingbot_video."):
                sys.modules.pop(mod_name, None)
        importlib.invalidate_caches()
    while root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)
    _ACTIVE_LINGBOT_RUNTIME_ROOT = root_str
    return resolved


def _release_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
from ..tiers import (
    ExpertTensorSpec,
    LayerExpertPayload,
    TieredExpertStore,
    compute_resident_mask,
    slice_expert_tensors,
)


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
        fuse_adaln: bool = True,
        fuse_qk_rope: bool = True,
        attn_backend: str = "auto",
        precision_mode: str = "fast",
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
        self.fuse_adaln = bool(fuse_adaln)
        self.fuse_qk_rope = bool(fuse_qk_rope)
        self.attn_backend = str(attn_backend)
        self.precision_mode = str(precision_mode)
        self.resolved_attn_backend = str(plan.attn_backend)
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
        self._closed = False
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
        low_ram_streaming: bool = True,
        fuse_adaln: bool = True,
        fuse_qk_rope: bool = True,
        attn_backend: str = "auto",
        precision_mode: str = "fast",
        device: torch.device | str = "cuda",
    ) -> "LingBotMoEAdapter":
        root_path = activate_lingbot_runtime_root(model_root)

        index_path = root_path / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
        if low_ram_streaming and index_path.is_file():
            return cls._from_pretrained_streaming(
                root_path,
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
                fuse_adaln=fuse_adaln,
                fuse_qk_rope=fuse_qk_rope,
                attn_backend=attn_backend,
                precision_mode=precision_mode,
                device=device,
            )

        import lingbot_sdnq_runtime

        transformer = lingbot_sdnq_runtime.load_transformer(
            str(root_path),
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
            fuse_adaln=fuse_adaln,
            fuse_qk_rope=fuse_qk_rope,
            attn_backend=attn_backend,
            precision_mode=precision_mode,
            device=device,
        )

    @classmethod
    def _from_pretrained_streaming(
        cls,
        root_path: Path,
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
        fuse_adaln: bool = True,
        fuse_qk_rope: bool = True,
        attn_backend: str = "auto",
        precision_mode: str = "fast",
        device: torch.device | str = "cuda",
    ) -> "LingBotMoEAdapter":
        """Load backbone first, then stream expert layers shard-by-shard into Tier-1 & ExactPinnedPool."""
        import lingbot_sdnq_runtime
        from accelerate import init_empty_weights
        from lingbot_video.transformer_lingbot_video import (
            LingBotVideoSparseMoeBlock,
            LingBotVideoTransformer3DModel,
        )
        from safetensors import safe_open
        from sdnq import sdnq_post_load_quant
        from sdnq.loader import apply_sdnq_options_to_model, post_process_model
        from sdnq.utils import get_quant_args_from_config

        lingbot_sdnq_runtime.install_runtime_patch()
        dev = torch.device(device)
        dev_idx = dev.index if dev.index is not None else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
        from ..uma import resolve_runtime_policy

        uma_pol = resolve_runtime_policy(dev_idx) if torch.cuda.is_available() else None
        is_uma_host = bool(uma_pol is not None and uma_pol.is_unified_memory)
        hw = detect_hardware(
            dev_idx,
            measure_pcie=(measure_pcie and not defer_gpu_alloc),
            probe_attention=(attn_backend == "auto" and not defer_gpu_alloc),
        )
        if (
            torch.cuda.is_available()
            and dev.type == "cuda"
            and torch.cuda.get_device_capability(dev)[0] < 9
            and LingBotVideoSparseMoeBlock._run_grouped_experts is not None
        ):
            LingBotVideoSparseMoeBlock._run_grouped_experts = LingBotVideoSparseMoeBlock._run_experts_for_loop

        transformer_dir = root_path / "transformer"
        config = LingBotVideoTransformer3DModel.load_config(str(transformer_dir))
        if hasattr(config, "to_dict"):
            config = config.to_dict()
        config = dict(config)
        config.pop("quantization_config", None)
        quant_config = json.loads((transformer_dir / "quantization_config.json").read_text(encoding="utf-8"))
        expert_manifest = lingbot_sdnq_runtime.load_expert_manifest(transformer_dir)
        index_data = json.loads((transformer_dir / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data["weight_map"]

        with init_empty_weights():
            transformer = LingBotVideoTransformer3DModel.from_config(config)
            lingbot_sdnq_runtime.install_prequantized_experts(transformer, expert_manifest)
            transformer = sdnq_post_load_quant(
                transformer,
                torch_dtype=torch.bfloat16,
                pre_quantized=True,
                **get_quant_args_from_config(quant_config),
            )

        shard_to_backbone_keys: dict[str, list[str]] = {}
        for k, shard_name in weight_map.items():
            if ".ffn.experts." in k:
                continue
            shard_to_backbone_keys.setdefault(shard_name, []).append(k)

        backbone_sd: dict[str, torch.Tensor] = {}
        for shard_name in sorted(shard_to_backbone_keys):
            shard_path = transformer_dir / shard_name
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for k in shard_to_backbone_keys[shard_name]:
                    backbone_sd[k] = f.get_tensor(k)
            from ..dense.loader import _should_drop_page_cache

            if _should_drop_page_cache(shard_path):
                fadvise_dontneed(shard_path)

        incompatible = transformer.load_state_dict(backbone_sd, strict=False, assign=True)
        missing_non_expert = [k for k in incompatible.missing_keys if ".ffn.experts." not in k]
        if missing_non_expert or incompatible.unexpected_keys:
            raise RuntimeError(f"Backbone load mismatch: missing={missing_non_expert}, unexpected={incompatible.unexpected_keys}")
        del backbone_sd
        gc.collect()
        malloc_trim(0)

        moe_blocks = [
            (idx, blk.ffn)
            for idx, blk in enumerate(transformer.blocks)
            if isinstance(blk.ffn, LingBotVideoSparseMoeBlock)
        ]
        if not moe_blocks:
            raise ValueError("No LingBotVideoSparseMoeBlock layers found in transformer.")

        for _, moe in moe_blocks:
            for pname in ("w1_sdnq", "w2_sdnq", "w3_sdnq"):
                if hasattr(moe.experts, pname):
                    delattr(moe.experts, pname)

        transformer = post_process_model(transformer)
        transformer = apply_sdnq_options_to_model(
            transformer,
            dtype=torch.bfloat16,
            dequantize_fp32=False,
            use_quantized_matmul=False,
        )
        transformer.register_parameter(
            "_sdnq_dtype_anchor",
            torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False),
        )
        transformer.eval()

        for _, blk in enumerate(transformer.blocks):
            if hasattr(blk.ffn, "router") and blk.ffn.router is not None:
                blk.ffn.router.float()

        backbone_mb = sum(p.numel() * p.element_size() for p in transformer.parameters()) / (1024.0**2)
        num_layers = len(moe_blocks)
        experts_per_layer = int(moe_blocks[0][1].num_experts)

        entry0_weights = expert_manifest["entries"][0]["weights"]
        expert_bytes_per_id = sum(int(w["stored_bytes"]) for w in entry0_weights.values()) / float(experts_per_layer)
        expert_size_mb = expert_bytes_per_id / (1024.0**2)

        plan = auto_tune_plan(
            hw,
            vram_budget_gb=vram_budget_gb,
            backbone_mb=backbone_mb,
            expert_size_mb=expert_size_mb,
            num_layers=num_layers,
            experts_per_layer=experts_per_layer,
            num_tokens=expected_num_tokens,
            ring_layers=ring_layers,
            dequant_chunk_experts=dequant_chunk_experts,
            scalar_temb6=fuse_adaln,
            precision_mode=precision_mode,
            attn_backend=attn_backend,
        )
        effective_priority = (
            priority_scores if (plan.rho_dma is None or plan.use_strata_hot_placement) else None
        )
        resident_mask = compute_resident_mask(
            num_layers,
            experts_per_layer,
            plan.gpu_cache_slots,
            priority_scores=effective_priority,
            pin_layer0_full=pin_layer0_full,
        )

        layers: list[LayerExpertPayload] = []
        open_shards: dict[str, Any] = {}
        shard_last_layer: dict[str, int] = {}
        for li in range(num_layers):
            for name in ("w1", "w2", "w3"):
                for leaf in ("weight", "scale", "zero_point"):
                    k = f"blocks.{li}.ffn.experts.{name}_sdnq.{leaf}"
                    if k in weight_map:
                        shard_last_layer[weight_map[k]] = max(shard_last_layer.get(weight_map[k], -1), li)

        pinned_pool = ExactPinnedPool()
        total_gpu_bytes = 0
        total_pinned_bytes = 0
        res_target_dev = torch.device("cpu") if defer_gpu_alloc else dev
        try:
            for li, _moe in moe_blocks:
                entry = expert_manifest["entries"][li]
                res_ids = torch.where(resident_mask[li])[0].to(torch.int64)
                cold_ids = torch.where(~resident_mask[li])[0].to(torch.int64)

                specs: dict[str, ExpertTensorSpec] = {}
                payload = LayerExpertPayload(
                    layer_idx=li,
                    num_experts=experts_per_layer,
                    specs=specs,
                    host_w={},
                    host_s={},
                    host_zp={},
                )
                payload.resident_ids = res_ids
                payload.cold_ids = cold_ids.tolist()
                payload.gpu_pos.fill_(-1)
                payload.cold_pos.fill_(-1)
                if res_ids.numel() > 0:
                    payload.gpu_pos[res_ids] = torch.arange(res_ids.numel(), dtype=torch.int32)
                if cold_ids.numel() > 0:
                    payload.cold_pos[cold_ids] = torch.arange(cold_ids.numel(), dtype=torch.int32)

                cold_chunks: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
                for name in ("w1", "w2", "w3"):
                    meta = entry["weights"][name]
                    orig_shape = meta["original_shape"]
                    q_shape = meta["quantized_weight_shape"]
                    group_size = int(meta["group_size"])
                    result_dtype = getattr(torch, str(meta["result_dtype"]).removeprefix("torch."))
                    scale_dtype = getattr(torch, str(meta["scale_dtype"]).removeprefix("torch."))

                    def _read_tensor(leaf: str) -> Optional[torch.Tensor]:
                        key = f"blocks.{li}.ffn.experts.{name}_sdnq.{leaf}"
                        sname = weight_map.get(key)
                        if sname is None:
                            return None
                        if sname not in open_shards:
                            open_shards[sname] = safe_open(str(transformer_dir / sname), framework="pt", device="cpu")
                        return open_shards[sname].get_tensor(key)

                    w_raw = _read_tensor("weight")
                    s_raw = _read_tensor("scale")
                    zp_raw = _read_tensor("zero_point")
                    w_v, s_v, zp_v = slice_expert_tensors(w_raw, s_raw, zp_raw, experts_per_layer)

                    specs[name] = ExpertTensorSpec(
                        name=name,
                        num_experts=experts_per_layer,
                        out_dim=int(orig_shape[1]),
                        in_dim=int(orig_shape[2]),
                        group_size=group_size,
                        packed_bytes_per_expert=int(w_v.shape[1]),
                        scale_shape_per_expert=tuple(int(x) for x in s_v.shape[1:]),
                        zp_shape_per_expert=tuple(int(x) for x in zp_v.shape[1:]),
                        result_dtype=result_dtype,
                        scale_dtype=scale_dtype,
                        quantized_weight_shape_per_expert=tuple(int(x) for x in q_shape[1:]),
                    )

                    if res_ids.numel() > 0:
                        gw = w_v[res_ids].to(res_target_dev, non_blocking=False).contiguous()
                        gs = s_v[res_ids].to(res_target_dev, non_blocking=False).contiguous()
                        gzp = zp_v[res_ids].to(res_target_dev, non_blocking=False).contiguous()
                        payload.gpu_w[name] = gw
                        payload.gpu_s[name] = gs
                        payload.gpu_zp[name] = gzp
                        if not defer_gpu_alloc:
                            total_gpu_bytes += gw.nbytes + gs.nbytes + gzp.nbytes
                    else:
                        payload.gpu_w[name] = torch.empty((0, specs[name].packed_bytes_per_expert), dtype=torch.uint8, device=res_target_dev)
                        payload.gpu_s[name] = torch.empty((0, *specs[name].scale_shape_per_expert), dtype=scale_dtype, device=res_target_dev)
                        payload.gpu_zp[name] = torch.empty((0, *specs[name].zp_shape_per_expert), dtype=scale_dtype, device=res_target_dev)

                    if cold_ids.numel() > 0:
                        cold_chunks.append((name, w_v[cold_ids].contiguous(), s_v[cold_ids].contiguous(), zp_v[cold_ids].contiguous()))
                    else:
                        payload.cold_host_w[name] = torch.empty((0,), dtype=torch.uint8)
                        payload.cold_host_s[name] = torch.empty((0,), dtype=scale_dtype)
                        payload.cold_host_zp[name] = torch.empty((0,), dtype=scale_dtype)

                    del w_raw, s_raw, zp_raw, w_v, s_v, zp_v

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
                    from ..backends.runtime import HostMemoryManager

                    eff_pin = (not is_uma_host) and (HostMemoryManager.effective_host_available_bytes() >= offset * 2 + 2 * (1024**3))
                    if plan.use_exact_page_pinning:
                        reg_before = pinned_pool.registered_bytes
                        flat_host = pinned_pool.alloc(offset, pin=eff_pin)
                        did_pin = bool(pinned_pool.registered_bytes > reg_before)
                    else:
                        use_torch_pin = bool(eff_pin and torch.cuda.is_available() and dev.type == "cuda")
                        flat_host = torch.empty((offset,), dtype=torch.uint8, pin_memory=use_torch_pin)
                        did_pin = bool(use_torch_pin and flat_host.is_pinned())
                    for name, cw, cs, czp in cold_chunks:
                        wo, wl, ws, wd, so, sl, ss, sd, zo, zl, zs, zd = layout[name]
                        flat_host[wo : wo + wl].copy_(cw.reshape(-1).view(torch.uint8))
                        flat_host[so : so + sl].copy_(cs.reshape(-1).view(torch.uint8))
                        flat_host[zo : zo + zl].copy_(czp.reshape(-1).view(torch.uint8))
                        payload.cold_host_w[name] = flat_host[wo : wo + wl].view(wd).view(ws)
                        payload.cold_host_s[name] = flat_host[so : so + sl].view(sd).view(ss)
                        payload.cold_host_zp[name] = flat_host[zo : zo + zl].view(zd).view(zs)
                    payload.cold_flat_host = flat_host
                    payload.cold_flat_bytes = offset
                    payload.cold_flat_layout = layout
                    if did_pin:
                        total_pinned_bytes += offset
                else:
                    payload.cold_flat_host = torch.empty((0,), dtype=torch.uint8)
                    payload.cold_flat_bytes = 0
                    payload.cold_flat_layout = {}

                del cold_chunks
                payload.gpu_pos_dev = payload.gpu_pos.to(res_target_dev)
                payload.cold_pos_dev = payload.cold_pos.to(res_target_dev)
                payload.is_resident_list = [bool(x) for x in resident_mask[li].tolist()]
                layers.append(payload)

                from ..dense.loader import _should_drop_page_cache

                for sname, last_li in list(shard_last_layer.items()):
                    if li == last_li and sname in open_shards:
                        open_shards.pop(sname)
                        sp = transformer_dir / sname
                        if _should_drop_page_cache(sp):
                            fadvise_dontneed(sp)
                gc.collect()
                malloc_trim(0)
        except Exception:
            pinned_pool.unregister_all()
            raise
        finally:
            open_shards.clear()

        if not defer_gpu_alloc and torch.cuda.is_available() and dev.type == "cuda":
            torch.cuda.synchronize(dev)
        store = TieredExpertStore(
            layers,
            device=dev,
            pin_cold_memory=(not is_uma_host),
            use_exact_page_pinning=(plan.use_exact_page_pinning and not is_uma_host),
            pinned_pool=pinned_pool,
        )
        store.tier1_allocated_bytes = total_gpu_bytes
        store.tier2_pinned_bytes = total_pinned_bytes

        adapter = cls(
            transformer,
            store,
            plan,
            hw,
            priority_scores=priority_scores,
            defer_gpu_alloc=True,
            step_cache_thresh=step_cache_thresh,
            step_cache_warmup=step_cache_warmup,
            step_cache_tail=step_cache_tail,
            step_cache_max_skips=step_cache_max_skips,
            moe_top_k=moe_top_k,
            pin_layer0_full=pin_layer0_full,
            kernel_mode=kernel_mode,
            fuse_adaln=fuse_adaln,
            fuse_qk_rope=fuse_qk_rope,
            attn_backend=attn_backend,
            precision_mode=precision_mode,
            device=dev,
        )
        if defer_gpu_alloc:
            adapter.engine = None
            adapter._gpu_tiers_ready = False
            adapter._deferred_streaming_store = True
            adapter._deferred_probe_attn = bool(attn_backend == "auto")
        else:
            adapter.engine = LayerStreamingEngine(
                store,
                ring_layers=plan.ring_layers,
                dequant_chunk_experts=plan.dequant_chunk_experts,
                kernel_mode=kernel_mode,
            )
            adapter._gpu_tiers_ready = True
            adapter._deferred_streaming_store = False
            adapter._deferred_probe_attn = False
            _release_cuda_cache()
        return adapter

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
        fuse_adaln: bool = True,
        fuse_qk_rope: bool = True,
        attn_backend: str = "auto",
        precision_mode: str = "fast",
        device: torch.device | str = "cuda",
    ) -> "LingBotMoEAdapter":
        try:
            from lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock
        except Exception:
            LingBotVideoSparseMoeBlock = None

        dev = torch.device(device)
        dev_idx = dev.index if (dev.type == "cuda" and dev.index is not None) else 0
        if dev.type == "cuda" and torch.cuda.is_available():
            hw = detect_hardware(
                dev_idx,
                measure_pcie=measure_pcie,
                probe_attention=(attn_backend == "auto"),
            )
            if (
                LingBotVideoSparseMoeBlock is not None
                and torch.cuda.get_device_capability(dev)[0] < 9
                and LingBotVideoSparseMoeBlock._run_grouped_experts is not None
            ):
                LingBotVideoSparseMoeBlock._run_grouped_experts = LingBotVideoSparseMoeBlock._run_experts_for_loop
        else:
            import psutil

            vm = psutil.virtual_memory()
            hw = HardwareProfile(
                gpu_name="CPU-Offline",
                gpu_index=0,
                gpu_total_mb=float(vram_budget_gb) * 1024.0,
                host_total_mb=vm.total / (1024.0**2),
                host_available_mb=vm.available / (1024.0**2),
            )

        def _is_moe(ffn: object) -> bool:
            if LingBotVideoSparseMoeBlock is not None and isinstance(ffn, LingBotVideoSparseMoeBlock):
                return True
            return hasattr(ffn, "router") and hasattr(ffn, "_reorder_tokens") and hasattr(ffn, "experts")

        moe_blocks = [
            (idx, blk.ffn)
            for idx, blk in enumerate(transformer.blocks)
            if _is_moe(blk.ffn)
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
            scalar_temb6=fuse_adaln,
            precision_mode=precision_mode,
            attn_backend=attn_backend,
        )
        store.use_exact_page_pinning = bool(plan.use_exact_page_pinning)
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
            fuse_adaln=fuse_adaln,
            fuse_qk_rope=fuse_qk_rope,
            attn_backend=attn_backend,
            precision_mode=precision_mode,
            device=dev,
        )

    def configure_step_cache(self, *, total_steps: int, num_branches: int = 1) -> None:
        self.step_cache.reset(total_steps=total_steps, num_branches=num_branches)

    def prepare_gpu_tiers(self) -> None:
        """Populate GPU Tier-1 Cache + Tier-2 PinnedArena + Streaming Ring (after Stage-1 encode)."""
        if getattr(self, "_closed", False):
            raise RuntimeError("LingBotMoEAdapter is closed; reload from checkpoint before running inference.")
        if self._gpu_tiers_ready:
            return
        if getattr(self, "_deferred_streaming_store", False):
            total_gpu_bytes = 0
            dev = self.store.device
            for layer in self.store.layers:
                for name in list(layer.gpu_w.keys()):
                    layer.gpu_w[name] = layer.gpu_w[name].to(dev, non_blocking=False).contiguous()
                    layer.gpu_s[name] = layer.gpu_s[name].to(dev, non_blocking=False).contiguous()
                    layer.gpu_zp[name] = layer.gpu_zp[name].to(dev, non_blocking=False).contiguous()
                    total_gpu_bytes += (
                        layer.gpu_w[name].nbytes + layer.gpu_s[name].nbytes + layer.gpu_zp[name].nbytes
                    )
                if layer.gpu_pos_dev is not None:
                    layer.gpu_pos_dev = layer.gpu_pos_dev.to(dev)
                if layer.cold_pos_dev is not None:
                    layer.cold_pos_dev = layer.cold_pos_dev.to(dev)
            if getattr(self, "_deferred_probe_attn", False):
                if dev.type == "cuda" and torch.cuda.is_available():
                    from ..hardware import _resolve_attn_backend, probe_attention_backends

                    probe_dev_idx = dev.index if dev.index is not None else int(torch.cuda.current_device())
                    best_exact, best_fast, fp8_speedup = probe_attention_backends(probe_dev_idx)
                    self.hw.best_exact_attn_backend = best_exact
                    self.hw.best_fast_attn_backend = best_fast
                    self.hw.attn_fp8_speedup = fp8_speedup
                    self.resolved_attn_backend = _resolve_attn_backend(
                        self.hw, precision_mode=self.precision_mode, attn_backend="auto"
                    )
                    self.plan.attn_backend = self.resolved_attn_backend
                self._deferred_probe_attn = False
            self.store.tier1_allocated_bytes = total_gpu_bytes
            self.engine = LayerStreamingEngine(
                self.store,
                ring_layers=self.plan.ring_layers,
                dequant_chunk_experts=self.plan.dequant_chunk_experts,
                kernel_mode=self.kernel_mode,
            )
            self._gpu_tiers_ready = True
            self._deferred_streaming_store = False
            _release_cuda_cache()
            return
        effective_priority = (
            self._priority_scores
            if (self.plan.rho_dma is None or self.plan.use_strata_hot_placement)
            else None
        )
        self.store.place_experts(
            self.plan.gpu_cache_slots,
            priority_scores=effective_priority,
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
        try:
            from diffusers.models.modeling_outputs import Transformer2DModelOutput
        except Exception:
            class Transformer2DModelOutput:  # type: ignore[no-redef]
                def __init__(self, sample: torch.Tensor) -> None:
                    self.sample = sample

        try:
            from lingbot_video.transformer_lingbot_video import (
                LingBotVideoSparseMoeBlock,
                apply_rotary_emb as _lb_apply_rotary_emb,
                dispatch_attention_fn as _lb_dispatch_attention_fn,
                make_joint_position_ids as _lb_make_joint_position_ids,
            )
        except Exception:
            LingBotVideoSparseMoeBlock = None
            _lb_apply_rotary_emb = None
            _lb_dispatch_attention_fn = None
            _lb_make_joint_position_ids = None

        def _fallback_apply_rotary_emb(x: torch.Tensor, rotary_emb: torch.Tensor) -> torch.Tensor:
            freqs = torch.view_as_real(rotary_emb) if rotary_emb.is_complex() else rotary_emb
            c = freqs[..., 0].unsqueeze(2)
            s = freqs[..., 1].unsqueeze(2)
            x_f = x.float()
            xe, xo = x_f[..., 0::2], x_f[..., 1::2]
            out = torch.stack((xe * c - xo * s, xe * s + xo * c), dim=-1).flatten(-2)
            return out.to(x.dtype)

        def _fallback_dispatch_attention(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            attn_mask: Optional[torch.Tensor] = None,
            parallel_config: Any = None,
        ) -> torch.Tensor:
            qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=attn_mask)
            return out.transpose(1, 2)

        def _fallback_make_pos_ids(text_len: int, gt: int, gh: int, gw: int, device: torch.device) -> torch.Tensor:
            n_vid = gt * gh * gw
            return torch.arange(text_len + n_vid, device=device, dtype=torch.long)

        apply_rotary_fn = _lb_apply_rotary_emb or _fallback_apply_rotary_emb
        dispatch_attn_fn = _lb_dispatch_attention_fn or _fallback_dispatch_attention
        make_pos_ids_fn = _lb_make_joint_position_ids or _fallback_make_pos_ids

        def _cfg_get(cfg: Any, key: str) -> Any:
            if isinstance(cfg, dict):
                return cfg[key]
            return getattr(cfg, key)

        def _is_moe(ffn: object) -> bool:
            if LingBotVideoSparseMoeBlock is not None and isinstance(ffn, LingBotVideoSparseMoeBlock):
                return True
            return hasattr(ffn, "router") and hasattr(ffn, "_reorder_tokens")

        adapter = self
        num_blocks = len(self.transformer.blocks)
        orig_transformer_forward = self.transformer.forward

        def wrapped_transformer_forward(tr_self, *args, **kwargs):
            adapter._cur_step_idx, adapter._cur_branch_id = adapter.step_cache.begin_forward()
            adapter._skip_blocks = False
            adapter._skipped_final_hidden = None
            adapter._cur_b0_out = None
            if adapter.engine is not None:
                adapter.engine.begin_forward()
            tr_self._strata_freqs_real = None
            try:
                hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                timestep = kwargs.get("timestep", args[1] if len(args) > 1 else None)
                encoder_hidden_states = kwargs.get("encoder_hidden_states", args[2] if len(args) > 2 else None)
                encoder_attention_mask = kwargs.get("encoder_attention_mask", args[3] if len(args) > 3 else None)
                return_dict = kwargs.get("return_dict", args[4] if len(args) > 4 else True)
                parallel_config = getattr(tr_self, "_parallel_config", None)
                has_padding = False
                if hidden_states is not None and encoder_hidden_states is not None and encoder_attention_mask is not None:
                    L_chk = encoder_hidden_states.shape[1]
                    has_padding = bool((encoder_attention_mask.sum(dim=-1).long() < L_chk).any())

                use_scalar_path = (
                    adapter.fuse_adaln
                    and hidden_states is not None
                    and hidden_states.shape[0] == 1
                    and parallel_config is None
                    and not has_padding
                    and hasattr(tr_self, "patch_embedder")
                    and hasattr(tr_self, "time_modulation")
                    and hasattr(tr_self, "norm_out_modulation")
                )
                if not use_scalar_path:
                    return orig_transformer_forward(*args, **kwargs)

                B, C, T, H, W = hidden_states.shape
                pF, pH, pW = _cfg_get(tr_self.config, "patch_size")
                gt, gh, gw = T // pF, H // pH, W // pW
                n_video = gt * gh * gw
                L = encoder_hidden_states.shape[1]
                device = hidden_states.device
                if encoder_attention_mask is not None:
                    text_lens = encoder_attention_mask.sum(dim=-1).long()
                else:
                    text_lens = torch.full((B,), L, dtype=torch.long, device=device)
                text_lens_list = [int(v) for v in text_lens.detach().cpu().tolist()]

                patch_tokens = hidden_states.reshape(B, C, gt, pF, gh, pH, gw, pW)
                patch_tokens = patch_tokens.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(
                    B, n_video, pF * pH * pW * C
                )
                x = tr_self.patch_embedder(patch_tokens)
                text = tr_self.text_embedder(encoder_hidden_states)
                joint = torch.cat([x, text], dim=1)

                rotary = tr_self.rope(make_pos_ids_fn(text_lens_list[0], gt, gh, gw, device)).unsqueeze(0)
                tr_self._strata_freqs_real = (
                    torch.view_as_real(rotary).contiguous() if rotary.is_complex() else rotary.contiguous()
                )

                attention_mask = None
                moe_padding_mask = None
                has_padding = encoder_attention_mask is not None and bool((text_lens < L).any())
                if has_padding:
                    key_mask = torch.cat(
                        [
                            torch.ones(B, n_video, dtype=torch.bool, device=device),
                            encoder_attention_mask.bool(),
                        ],
                        dim=1,
                    )
                    attention_mask = key_mask[:, None, None, :]
                    moe_padding_mask = key_mask.reshape(-1).float()

                t_emb = tr_self.time_embedder(tr_self.time_proj(timestep.float()))  # (1, D)
                temb6 = tr_self.time_modulation(t_emb)  # (1, 6*D)

                for block in tr_self.blocks:
                    joint = block(
                        joint,
                        temb6,
                        rotary,
                        attention_mask,
                        moe_padding_mask,
                        packed_indices=None,
                        parallel_config=None,
                    )

                final_mod = tr_self.norm_out_modulation(t_emb)  # (1, 2*D)
                shift, scale = final_mod.unsqueeze(1).chunk(2, dim=-1)
                final_hidden = tr_self.norm_out(joint) * (1.0 + scale) + shift
                proj_dq = getattr(tr_self.proj_out, "sdnq_dequantizer", None)
                proj_dtype = proj_dq.result_dtype if proj_dq is not None else tr_self.proj_out.weight.dtype
                projected = tr_self.proj_out(final_hidden.to(proj_dtype))
                x_vid = projected[:, :n_video]

                Cout = _cfg_get(tr_self.config, "out_channels")
                x_vid = x_vid.reshape(B, gt, gh, gw, pF, pH, pW, Cout)
                x_vid = x_vid.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(B, Cout, T, H, W)
                if not return_dict:
                    return (x_vid,)
                return Transformer2DModelOutput(sample=x_vid)
            finally:
                tr_self._strata_freqs_real = None
                adapter._skip_blocks = False
                adapter._skipped_final_hidden = None
                adapter._cur_b0_out = None

        self.transformer.forward = types.MethodType(wrapped_transformer_forward, self.transformer)

        tr_ref = self.transformer
        for idx, blk in enumerate(self.transformer.blocks):
            if hasattr(blk, "attn") and hasattr(blk.attn, "forward"):
                orig_attn_forward = blk.attn.forward

                def make_attn_forward(orig_fn):
                    def attn_forward(
                        self_attn,
                        x,
                        rotary_emb,
                        attention_mask=None,
                        packed_indices=None,
                        parallel_config=None,
                    ):
                        if packed_indices is not None or parallel_config is not None:
                            return orig_fn(
                                x,
                                rotary_emb,
                                attention_mask,
                                packed_indices=packed_indices,
                                parallel_config=parallel_config,
                            )

                        B, S, _ = x.shape
                        if os.environ.get("LINGBOT_FUSED_QKV_LINEAR") == "1":
                            weight = torch.cat(
                                (self_attn.to_q.weight, self_attn.to_k.weight, self_attn.to_v.weight),
                                dim=0,
                            )
                            bias = None
                            if getattr(self_attn.to_q, "bias", None) is not None:
                                bias = torch.cat(
                                    (self_attn.to_q.bias, self_attn.to_k.bias, self_attn.to_v.bias),
                                    dim=0,
                                )
                            qkv = F.linear(x, weight, bias)
                            q, k, v = qkv.view(B, S, 3, self_attn.num_heads, self_attn.head_dim).unbind(2)
                        else:
                            q = self_attn.to_q(x).unflatten(2, (self_attn.num_heads, self_attn.head_dim))
                            k = self_attn.to_k(x).unflatten(2, (self_attn.num_heads, self_attn.head_dim))
                            v = self_attn.to_v(x).unflatten(2, (self_attn.num_heads, self_attn.head_dim))

                        eps_q = getattr(self_attn.norm_q, "variance_epsilon", getattr(self_attn.norm_q, "eps", 1e-6))
                        eps_k = getattr(self_attn.norm_k, "variance_epsilon", getattr(self_attn.norm_k, "eps", 1e-6))
                        can_fuse_rope = (
                            adapter.fuse_qk_rope
                            and HAS_TRITON
                            and q.is_cuda
                            and q.dtype == torch.bfloat16
                            and q.is_contiguous()
                            and k.is_contiguous()
                            and (self_attn.head_dim & (self_attn.head_dim - 1)) == 0
                        )
                        if can_fuse_rope:
                            freqs_real = getattr(tr_ref, "_strata_freqs_real", None)
                            if freqs_real is None:
                                freqs_real = (
                                    torch.view_as_real(rotary_emb).contiguous()
                                    if rotary_emb.is_complex()
                                    else rotary_emb.contiguous()
                                )
                            triton_rmsnorm_rope_inplace(q, self_attn.norm_q.weight, freqs_real, eps=eps_q)
                            triton_rmsnorm_rope_inplace(k, self_attn.norm_k.weight, freqs_real, eps=eps_k)
                        else:
                            q = apply_rotary_fn(self_attn.norm_q(q), rotary_emb)
                            k = apply_rotary_fn(self_attn.norm_k(k), rotary_emb)

                        from ..backends.runtime import KernelDispatcher

                        be_name = adapter.resolved_attn_backend
                        if (
                            be_name == "sage_fp8"
                            and attention_mask is None
                            and KernelDispatcher.supports_sage_fp8(q.device)
                            and q.dtype == torch.bfloat16
                            and (self_attn.head_dim & (self_attn.head_dim - 1)) == 0
                        ):
                            out = triton_sage_fp8_full_attn(q, k, v)
                        elif be_name in ("cudnn", "flash") and attention_mask is None and q.is_cuda:
                            from torch.nn.attention import SDPBackend, sdpa_kernel

                            be = SDPBackend.CUDNN_ATTENTION if be_name == "cudnn" else SDPBackend.FLASH_ATTENTION
                            with sdpa_kernel([be]):
                                out = F.scaled_dot_product_attention(
                                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                                ).transpose(1, 2)
                        else:
                            out = dispatch_attn_fn(q, k, v, attn_mask=attention_mask, parallel_config=None)
                        return self_attn.to_out(out.flatten(2, 3).type_as(x))

                    return attn_forward

                blk.attn.forward = types.MethodType(make_attn_forward(orig_attn_forward), blk.attn)

            if not _is_moe(blk.ffn):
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
                    if adapter.engine is not None:
                        adapter.engine.on_block_start(layer_idx, defer_next_prefetch=defer_next)

                    B, S, D = x.shape
                    is_scalar_temb6 = temb6.ndim == 2 and temb6.shape[0] == 1 and B == 1
                    expected_tokens = B * S
                    if not is_scalar_temb6 and (temb6.ndim != 2 or temb6.shape[0] != expected_tokens):
                        raise ValueError(
                            f"LingBotVideoBlock expects (B*S, 6D) or scalar (1, 6D); got {tuple(temb6.shape)}."
                        )

                    to_q_dq = getattr(self_blk.attn.to_q, "sdnq_dequantizer", None)
                    bulk_dtype = (
                        to_q_dq.result_dtype if to_q_dq is not None else self_blk.attn.to_q.weight.dtype
                    )
                    eps_n1 = getattr(self_blk.norm1, "variance_epsilon", getattr(self_blk.norm1, "eps", 1e-6))
                    eps_pa = getattr(
                        self_blk.norm_post_attn,
                        "variance_epsilon",
                        getattr(self_blk.norm_post_attn, "eps", 1e-6),
                    )
                    eps_n2 = getattr(self_blk.norm2, "variance_epsilon", getattr(self_blk.norm2, "eps", 1e-6))
                    eps_pf = getattr(
                        self_blk.norm_post_ffn,
                        "variance_epsilon",
                        getattr(self_blk.norm_post_ffn, "eps", 1e-6),
                    )

                    can_fuse_adaln = (
                        adapter.fuse_adaln
                        and is_scalar_temb6
                        and HAS_TRITON
                        and x.is_cuda
                        and bulk_dtype == torch.bfloat16
                        and x.is_contiguous()
                        and (D & (D - 1)) == 0
                    )
                    if can_fuse_adaln:
                        mod = (temb6 + self_blk.scale_shift_table).reshape(6, -1)
                        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.unbind(0)
                        gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
                        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

                        attn_in = triton_rmsnorm_adaln_to_bf16(
                            x, self_blk.norm1.weight, scale_msa, shift_msa, eps=eps_n1
                        )
                        attn_out = self_blk.attn(
                            attn_in,
                            rotary_emb,
                            attention_mask,
                            packed_indices=packed_indices,
                            parallel_config=parallel_config,
                        )
                        triton_residual_gate_rmsnorm_(
                            x, attn_out, self_blk.norm_post_attn.weight, gate_msa, eps=eps_pa
                        )
                        ffn_in = triton_rmsnorm_adaln_to_bf16(
                            x, self_blk.norm2.weight, scale_mlp, shift_mlp, eps=eps_n2
                        )
                        ffn_out = self_blk.ffn(ffn_in, padding_mask=moe_padding_mask)
                        triton_residual_gate_rmsnorm_(
                            x, ffn_out, self_blk.norm_post_ffn.weight, gate_mlp, eps=eps_pf
                        )
                        out = x
                    else:
                        if is_scalar_temb6:
                            mod = temb6.unsqueeze(1) + self_blk.scale_shift_table.unsqueeze(0)
                        else:
                            mod = temb6.view(B, S, -1) + self_blk.scale_shift_table.unsqueeze(0)
                        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)
                        gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
                        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp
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

                    if adapter.engine is not None:
                        adapter.engine.on_block_end(layer_idx)

                    if adapter.step_cache.enabled:
                        if layer_idx == 0:
                            # Decouple _cur_b0_out from Layer 1's potential in-place residual update
                            out_snap = out.clone()
                            adapter._cur_b0_out = out_snap
                            if adapter.step_cache.should_skip(
                                adapter._cur_step_idx, adapter._cur_branch_id, out_snap
                            ):
                                adapter._skip_blocks = True
                                adapter._skipped_final_hidden = adapter.step_cache.get_cached_output(
                                    adapter._cur_branch_id, out_snap
                                )
                            elif adapter.engine is not None:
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
        self._closed = True
        self._gpu_tiers_ready = False
        self.engine = None
        self.deactivate_gpu(release_backbone=True, release_ring=True)
        self.store.close()
        _release_cuda_cache()
        malloc_trim(0)

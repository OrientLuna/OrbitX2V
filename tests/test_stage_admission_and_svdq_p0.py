"""Unit tests for Stage-2 dynamic VRAM/RAM admission planning and SVDQuantBypassLinear P0 optimizations."""

from __future__ import annotations

import torch

from orbit_x2v.dense.loader import (
    LoRARequestContext,
    SVDQuantBypassLinear,
    clear_svdquant_workspace,
    fuse_svdquant_bypass_lora,
)
from orbit_x2v.dense.stage_admission import (
    GIB,
    StageMemorySnapshot,
    plan_stage2_admission,
    should_eager_unload_stage1_clip,
)


def test_plan_stage2_admission_across_vram_tiers_and_uma() -> None:
    # 24G RTX 3090 with stock 15 GiB 32B CLIP resident + 9.29 GiB resident UNet -> evicts with targeted target_free
    snap_24g_overlap = StageMemorySnapshot(
        device_total_bytes=24 * GIB,
        driver_free_bytes=9 * GIB,
        loaded_self_bytes=0,
        loaded_other_bytes=15 * GIB,
        host_available_bytes=32 * GIB,
        aimdo_active=False,
    )
    p_evict = plan_stage2_admission(
        snap_24g_overlap,
        dit_resident_bytes=int(9.29 * GIB),
        activation_reserve_bytes=2 * GIB,
    )
    assert p_evict.needs_eviction is True
    assert p_evict.reason == "insufficient_headroom_for_co_residency"
    assert 0 < p_evict.target_free_bytes < 24 * GIB

    # 24G RTX 3090 with 4 GiB lightweight TE + 9.29 GiB UNet -> co-resides cleanly, no eviction
    snap_24g_light = StageMemorySnapshot(
        device_total_bytes=24 * GIB,
        driver_free_bytes=20 * GIB,
        loaded_self_bytes=0,
        loaded_other_bytes=4 * GIB,
        host_available_bytes=32 * GIB,
    )
    p_keep = plan_stage2_admission(
        snap_24g_light,
        dit_resident_bytes=int(9.29 * GIB),
        activation_reserve_bytes=2 * GIB,
    )
    assert p_keep.needs_eviction is False
    assert p_keep.target_free_bytes == 0
    assert p_keep.reason == "co_residency_fits_budget"

    # 128G UMA treats host RAM as single shared pool and keeps models resident unless pressure triggers
    snap_uma = StageMemorySnapshot(
        device_total_bytes=120 * GIB,
        driver_free_bytes=90 * GIB,
        loaded_self_bytes=0,
        loaded_other_bytes=16 * GIB,
        host_available_bytes=96 * GIB,
        is_unified_memory=True,
        aimdo_active=True,
    )
    p_uma = plan_stage2_admission(
        snap_uma,
        dit_resident_bytes=14 * GIB,
        activation_reserve_bytes=2 * GIB,
        is_quantized_dm=False,
    )
    assert p_uma.needs_eviction is False
    assert p_uma.delegate_aimdo is False

    # aimdo delegation allowed for unquantized dense when host RAM >= max(dit, 4G) without hardcoded 11.5/20G cutoffs
    snap_aimdo_ok = StageMemorySnapshot(
        device_total_bytes=16 * GIB,
        driver_free_bytes=15 * GIB,
        loaded_self_bytes=0,
        loaded_other_bytes=0,
        host_available_bytes=18 * GIB,
        aimdo_active=True,
    )
    p_aimdo = plan_stage2_admission(
        snap_aimdo_ok,
        dit_resident_bytes=14 * GIB,
        activation_reserve_bytes=2 * GIB,
        is_quantized_dm=False,
    )
    assert p_aimdo.delegate_aimdo is True
    p_aimdo_q = plan_stage2_admission(
        snap_aimdo_ok,
        dit_resident_bytes=14 * GIB,
        activation_reserve_bytes=2 * GIB,
        is_quantized_dm=True,
    )
    assert p_aimdo_q.delegate_aimdo is False


def test_should_eager_unload_stage1_clip_policies() -> None:
    # 24G + 15G 32B TE -> defers to Stage-2 admission so CFG pos/neg shares one TE load
    eager_24, reason_24 = should_eager_unload_stage1_clip(
        unload_mode="auto",
        clip_estimated_bytes=15 * GIB,
        effective_vram_bytes=24 * GIB,
    )
    assert eager_24 is False
    assert reason_24 == "deferred_to_stage2_admission"

    # 16G + 15G 32B TE -> eager unload active so immediate I2V VAE encode does not OOM
    eager_16_32b, reason_16 = should_eager_unload_stage1_clip(
        unload_mode="auto",
        clip_estimated_bytes=15 * GIB,
        effective_vram_bytes=16 * GIB,
    )
    assert eager_16_32b is True
    assert reason_16 == "clip_plus_stage1_vae_exceeds_vram"

    # 16G + 8.5G 9B INT8 Plato's Key -> defers cleanly
    eager_16_9b, _ = should_eager_unload_stage1_clip(
        unload_mode="auto",
        clip_estimated_bytes=int(8.5 * GIB),
        effective_vram_bytes=16 * GIB,
    )
    assert eager_16_9b is False

    # stage_end & always & never
    assert should_eager_unload_stage1_clip(unload_mode="stage_end", clip_estimated_bytes=15 * GIB, effective_vram_bytes=16 * GIB)[0] is False
    assert should_eager_unload_stage1_clip(unload_mode="always", clip_estimated_bytes=2 * GIB, effective_vram_bytes=48 * GIB)[0] is True


def _ref_forward(mod: SVDQuantBypassLinear, x: torch.Tensor) -> torch.Tensor:
    out = mod.base(x)
    x_2d = x.reshape(-1, x.shape[-1])
    out_2d = out.reshape(-1, out.shape[-1]).clone()
    if mod.lora_A is not None and mod.lora_B is not None:
        a = mod.lora_A.to(device=x.device, dtype=x.dtype)
        b = mod.lora_B.to(device=x.device, dtype=x.dtype)
        out_2d = out_2d + ((x_2d @ a.t()) @ b.t()) * mod.scale
    for d, u, s, slc in mod._lora_adapters:
        if slc is None:
            out_2d = out_2d + ((x_2d @ d.to(x.dtype).t()) @ u.to(x.dtype).t()) * s
        else:
            out_2d[:, slc[0] : slc[0] + slc[1]] = (
                out_2d[:, slc[0] : slc[0] + slc[1]] + ((x_2d @ d.to(x.dtype).t()) @ u.to(x.dtype).t()) * s
            )
    return out_2d.view_as(out)


def test_svdq_bypass_p0_parity_cache_invalidation_and_grad() -> None:
    torch.manual_seed(7)
    base = torch.nn.Linear(64, 96, bias=True, dtype=torch.float32)
    la = torch.randn(32, 64, dtype=torch.bfloat16) * 0.05
    lb = torch.randn(96, 32, dtype=torch.bfloat16) * 0.05
    mod = SVDQuantBypassLinear(base, la, lb, scale=1.25)

    # Matching BF16 inputs use zero-copy .t() views without populating _bypass_cache
    base_bf16 = torch.nn.Linear(64, 96, bias=True, dtype=torch.bfloat16)
    mod_bf16 = SVDQuantBypassLinear(base_bf16, la, lb, scale=1.25)
    x_bf16 = torch.randn(3, 17, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_bf16 = _ref_forward(mod_bf16, x_bf16)
        out_bf16 = mod_bf16(x_bf16)
    assert mod_bf16._bypass_cache is None
    assert (out_bf16 - ref_bf16).abs().max().item() < 1e-2

    x_f32 = torch.randn(3, 17, 64, dtype=torch.float32)
    with torch.no_grad():
        ref = _ref_forward(mod, x_f32)
        out1 = mod(x_f32)
        out2 = mod(x_f32)
    assert mod._bypass_cache is not None
    assert (out1 - ref).abs().max().item() < 1e-5
    assert torch.equal(out1, out2)

    # Dynamic sliced LoRA + request context bypass isolation
    mod.add_lora_adapter(
        torch.randn(8, 64, dtype=torch.bfloat16) * 0.04,
        torch.randn(48, 8, dtype=torch.bfloat16) * 0.04,
        alpha=8.0,
        out_slice=(24, 48),
        swap_halves=True,
        source="s1",
    )
    with torch.no_grad():
        ref_l = _ref_forward(mod, x_f32)
        out_l = mod(x_f32)
    assert mod._lora_cache
    assert (out_l - ref_l).abs().max().item() < 1e-5

    # LoRARequestContext must not leak transient adapters into _lora_cache
    mod._lora_cache.clear()
    ctx = LoRARequestContext(inherit_module_adapters=False)
    ctx.bind(mod, torch.randn(4, 64) * 0.05, torch.randn(96, 4) * 0.05, alpha=4.0)
    with torch.no_grad(), ctx:
        _ = mod(x_f32)
    assert len(mod._lora_cache) == 0

    # _apply + fuse_svdquant_bypass_lora + clear_lora_adapters invalidate caches cleanly
    mod._apply(lambda t: t)
    assert mod._bypass_cache is None and len(mod._lora_cache) == 0
    _ = mod(x_f32)
    assert mod._bypass_cache is not None
    rep = fuse_svdquant_bypass_lora(mod, rank=32, source="s1")
    assert rep.fused_layers == 1
    assert mod._bypass_cache is None and len(mod._lora_cache) == 0

    # Grad-enabled path remains safe (no in-place autograd violation)
    x_req = torch.randn(2, 5, 64, dtype=torch.float32, requires_grad=True)
    y = mod(x_req)
    y.sum().backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()

    clear_svdquant_workspace()

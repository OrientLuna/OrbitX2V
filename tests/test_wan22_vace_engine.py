"""CPU unit tests for Wan2.2-VACE dual-expert streaming, VACE residency accounting, and VaceHintStepCache."""

from __future__ import annotations

import torch

from orbit_x2v.adapters.wan22 import (
    VaceHintStepCache,
    Wan22DualExpertAdapter,
    Wan22DualExpertConfig,
)
from orbit_x2v.dense.loader import SVDQuantBypassLinear


class _ToyVaceBlock(torch.nn.Module):
    def __init__(self, dim: int, rank: int = 4) -> None:
        super().__init__()
        base = torch.nn.Linear(dim, dim, bias=False)
        lora_a = torch.randn(rank, dim, dtype=torch.bfloat16) * 0.01
        lora_b = torch.randn(dim, rank, dtype=torch.bfloat16) * 0.01
        self.proj = SVDQuantBypassLinear(base, lora_A=lora_a, lora_B=lora_b, scale=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.05 * self.proj(x)


class _ToyVaceWanModel(torch.nn.Module):
    """Synthetic VaceWanModel exposing ``.blocks``, ``.vace_blocks``, ``forward_vace``, and SVDQ linears."""

    def __init__(self, dim: int = 16, num_blocks: int = 4, num_vace_blocks: int = 2) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_ToyVaceBlock(dim) for _ in range(num_blocks)])
        self.vace_blocks = torch.nn.ModuleList([_ToyVaceBlock(dim) for _ in range(num_vace_blocks)])
        self.vace_call_count = 0

    def forward_vace(self, x: torch.Tensor, vace_context: torch.Tensor) -> list[torch.Tensor]:
        self.vace_call_count += 1
        h = vace_context
        hints: list[torch.Tensor] = []
        for vb in self.vace_blocks:
            h = vb(h)
            hints.append(h)
        return hints

    def forward(self, x: torch.Tensor, vace_context: torch.Tensor) -> torch.Tensor:
        hints = self.forward_vace(x, vace_context)
        h = x
        for idx, blk in enumerate(self.blocks):
            h = blk(h) + 0.1 * hints[idx % len(hints)]
        return h


def test_vace_blocks_resident_accounting_and_block_streaming() -> None:
    torch.manual_seed(0)
    hi = _ToyVaceWanModel(dim=16, num_blocks=4, num_vace_blocks=2).eval()
    lo = _ToyVaceWanModel(dim=16, num_blocks=4, num_vace_blocks=2).eval()
    cfg = Wan22DualExpertConfig(
        boundary_ratio=0.875,
        num_train_timesteps=1000,
        vram_budget_gb=6.0,
        keep_gpu_blocks=2,
        mlp_chunk_size=0,
        pack_workers=2,
        vace_keep_resident=True,
        vace_stepcache_enabled=False,
    )

    x = torch.randn(2, 16)
    vace_ctx = torch.randn(2, 16)
    with torch.inference_mode():
        ref_hi = hi(x, vace_ctx)
        ref_lo = lo(x, vace_ctx)

    with Wan22DualExpertAdapter(hi, lo, cfg, device="cpu", pin_host=False, total_steps=4) as adp:
        with torch.inference_mode():
            got_hi = adp.forward(920.0, x, vace_context=vace_ctx)
            st_hi = adp.stats
            assert st_hi["vace_resident_bytes"] > 0
            assert adp._active_streamer is not None
            assert adp._active_streamer.keep == 2

            got_lo = adp.forward(700.0, x, vace_context=vace_ctx)
            st_lo = adp.stats
            assert st_lo["handoff_count"] == 1
            assert st_lo["vace_resident_bytes"] > 0

        assert (ref_hi - got_hi).abs().max().item() < 1e-6
        assert (ref_lo - got_lo).abs().max().item() < 1e-6

    assert adp.stats["vace_resident_bytes"] == 0


def test_vace_hint_stepcache_warmup_boundary_cooldown_and_drift() -> None:
    cache = VaceHintStepCache(threshold=0.10, warmup_steps=2, cooldown_steps=2, total_steps=8)
    s0 = torch.tensor([1.0, 2.0, 3.0])

    # Warmup steps 0, 1 must miss
    assert cache.should_reuse(s0, expert_name="high", step_idx=0) is False
    cache._cached_hints = [torch.ones(2, 4)]
    cache._cached_sig = s0.clone()
    cache.last_expert_name = "high"
    assert cache.should_reuse(s0, expert_name="high", step_idx=1) is False

    # Step 2..5: low drift hits, high drift misses, expert switch misses
    s_close = s0 * 1.02
    s_far = s0 * 1.50
    assert cache.should_reuse(s_close, expert_name="high", step_idx=2) is True
    assert cache.should_reuse(s_far, expert_name="high", step_idx=2) is False
    assert cache.should_reuse(s_close, expert_name="low", step_idx=3) is False

    # Cooldown steps 6, 7 (total_steps=8, cooldown_steps=2) must miss even on identical signature
    assert cache.should_reuse(s0, expert_name="high", step_idx=6) is False
    assert cache.should_reuse(s0, expert_name="high", step_idx=7) is False


def test_dual_expert_vace_stepcache_hits_misses_and_restore() -> None:
    torch.manual_seed(7)
    hi = _ToyVaceWanModel(dim=16, num_blocks=4, num_vace_blocks=2).eval()
    lo = _ToyVaceWanModel(dim=16, num_blocks=4, num_vace_blocks=2).eval()
    orig_hi_vace = hi.forward_vace
    orig_lo_vace = lo.forward_vace

    cfg = Wan22DualExpertConfig(
        boundary_ratio=0.5,
        num_train_timesteps=1000,
        vram_budget_gb=8.0,
        keep_gpu_blocks=2,
        mlp_chunk_size=0,
        pack_workers=2,
        vace_stepcache_enabled=True,
        vace_stepcache_threshold=0.10,
        vace_stepcache_warmup_steps=2,
        vace_stepcache_cooldown_steps=1,
    )

    x_hi = torch.ones(2, 16)
    ctx_base = torch.ones(2, 16) * 2.0
    ctx_close = ctx_base * 1.01
    ctx_far = ctx_base * 2.5

    # 8 steps: steps 0,1 warmup (miss); step 2 low drift (hit); step 3 high drift (miss);
    # step 4 expert boundary switch high->low (miss); step 5 low drift (hit);
    # step 6 low drift (hit); step 7 cooldown (miss).
    schedule = [
        (900.0, ctx_base),
        (850.0, ctx_base),
        (800.0, ctx_close),
        (700.0, ctx_far),
        (450.0, ctx_base),
        (350.0, ctx_close),
        (250.0, ctx_close),
        (100.0, ctx_close),
    ]

    with Wan22DualExpertAdapter(hi, lo, cfg, device="cpu", pin_host=False, total_steps=len(schedule)) as adp:
        with torch.inference_mode():
            for t, vctx in schedule:
                adp.forward(t, x_hi, vace_context=vctx)
        st = adp.stats
        assert st["handoff_count"] == 1
        assert st["vace_stepcache_enabled"] is True
        assert st["vace_cache_hits"] == 3
        assert st["vace_cache_misses"] == 5
        assert hi.vace_call_count + lo.vace_call_count == 5

    # Clean restoration of forward_vace methods on exit
    assert "forward_vace" not in hi.__dict__
    assert "forward_vace" not in lo.__dict__
    assert hi.forward_vace == orig_hi_vace
    assert lo.forward_vace == orig_lo_vace


def test_dual_expert_auto_co_resident_vs_tight_eviction() -> None:
    torch.manual_seed(11)
    hi = _ToyVaceWanModel(dim=16, num_blocks=4, num_vace_blocks=2).eval()
    lo = _ToyVaceWanModel(dim=16, num_blocks=4, num_vace_blocks=2).eval()
    x = torch.randn(2, 16)
    vctx = torch.randn(2, 16)

    cfg_coresident = Wan22DualExpertConfig(
        boundary_ratio=0.5,
        vram_budget_gb=48.0,
        co_resident_reserve_gb=6.0,
        mlp_chunk_size=0,
        dual_expert_co_resident="auto",
    )
    with Wan22DualExpertAdapter(hi, lo, cfg_coresident, device="cpu", pin_host=False, total_steps=4) as adp:
        assert adp.stats["co_resident_enabled"] is True
        adp.forward(900.0, x, vace_context=vctx)
        adp.forward(200.0, x, vace_context=vctx)
        adp.forward(900.0, x, vace_context=vctx)
        st = adp.stats
        assert st["handoff_count"] == 2
        assert st["handoff_evictions"] == 0
        assert st["co_resident_experts"] == 2
    assert adp.stats["co_resident_experts"] == 0

    cfg_tight = Wan22DualExpertConfig(
        boundary_ratio=0.5,
        vram_budget_gb=12.0,
        keep_gpu_blocks=2,
        mlp_chunk_size=0,
        dual_expert_co_resident="auto",
    )
    with Wan22DualExpertAdapter(hi, lo, cfg_tight, device="cpu", pin_host=False, total_steps=4) as adp_tight:
        assert adp_tight.stats["co_resident_enabled"] is False
        adp_tight.forward(900.0, x, vace_context=vctx)
        adp_tight.forward(200.0, x, vace_context=vctx)
        st_tight = adp_tight.stats
        assert st_tight["handoff_count"] == 1
        assert st_tight["handoff_evictions"] == 1


class _ComfyStyleVaceBlock(torch.nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(dim, dim, bias=False)
        self.calls = 0

    def forward(self, c: torch.Tensor, x: torch.Tensor, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.calls += 1
        h = self.proj(c + 0.05 * x + 0.05 * e)
        return h, c + 0.1 * h


class _ComfyStyleVaceWanModel(torch.nn.Module):
    """ComfyUI VaceWanModel call pattern without forward_vace: calls vace_blocks[i](c, x=..., e=...)."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_ToyVaceBlock(dim) for _ in range(4)])
        self.vace_blocks = torch.nn.ModuleList([_ComfyStyleVaceBlock(dim) for _ in range(2)])

    def forward(self, x: torch.Tensor, e: torch.Tensor, vctx: torch.Tensor) -> torch.Tensor:
        c = vctx
        h = x
        for bi, blk in enumerate(self.blocks):
            h = blk(h)
            if bi < len(self.vace_blocks):
                c_skip, c = self.vace_blocks[bi](c, x=x, e=e)
                h = h + 0.1 * c_skip
        return h


def test_comfy_style_vace_blocks_stepcache_and_restore() -> None:
    torch.manual_seed(19)
    hi = _ComfyStyleVaceWanModel(dim=16).eval()
    lo = _ComfyStyleVaceWanModel(dim=16).eval()
    cfg = Wan22DualExpertConfig(
        boundary_ratio=0.5,
        vram_budget_gb=48.0,
        mlp_chunk_size=0,
        vace_stepcache_enabled=True,
        vace_stepcache_threshold=0.10,
        vace_stepcache_warmup_steps=1,
        vace_stepcache_cooldown_steps=1,
    )
    x = torch.ones(2, 16)
    e0 = torch.ones(2, 16) * 2.0
    vctx = torch.ones(2, 16)
    schedule = [(900.0, e0), (800.0, e0 * 1.01), (700.0, e0 * 1.02), (400.0, e0), (300.0, e0 * 1.01), (100.0, e0 * 1.01)]
    with Wan22DualExpertAdapter(hi, lo, cfg, device="cpu", pin_host=False, total_steps=len(schedule)) as adp:
        with torch.inference_mode():
            for t, e in schedule:
                adp.forward(t, x, e, vctx)
        st = adp.stats
        # misses: step 0 (warmup), step 3 (expert switch), step 5 (cooldown) -> 3; hits: steps 1, 2, 4 -> 3
        assert st["vace_cache_hits"] == 3
        assert st["vace_cache_misses"] == 3
        assert hi.vace_blocks[0].calls + lo.vace_blocks[0].calls == 3
    for vb in list(hi.vace_blocks) + list(lo.vace_blocks):
        assert "forward" not in vb.__dict__


def test_vace_hint_stepcache_cpu_offload_and_auto_config() -> None:
    torch.manual_seed(23)
    hi = _ComfyStyleVaceWanModel(dim=16).eval()
    lo = _ComfyStyleVaceWanModel(dim=16).eval()
    cfg_tight = Wan22DualExpertConfig(
        boundary_ratio=0.5,
        vram_budget_gb=12.0,
        keep_gpu_blocks=2,
        mlp_chunk_size=0,
        vace_stepcache_enabled=True,
        vace_stepcache_threshold=0.10,
        vace_stepcache_warmup_steps=1,
        vace_stepcache_cooldown_steps=1,
        vace_stepcache_cpu_offload="auto",
    )
    cfg_coresident = Wan22DualExpertConfig(
        boundary_ratio=0.5,
        vram_budget_gb=48.0,
        mlp_chunk_size=0,
        vace_stepcache_enabled=True,
        vace_stepcache_cpu_offload="auto",
    )
    with Wan22DualExpertAdapter(hi, lo, cfg_coresident, device="cpu", pin_host=False, total_steps=4) as adp_big:
        assert adp_big.stats["co_resident_enabled"] is True
        assert adp_big.stats["vace_stepcache_cpu_offload"] is False

    x = torch.ones(2, 16)
    e0 = torch.ones(2, 16) * 2.0
    vctx = torch.ones(2, 16)
    with Wan22DualExpertAdapter(hi, lo, cfg_tight, device="cpu", pin_host=False, total_steps=4) as adp_small:
        assert adp_small.stats["co_resident_enabled"] is False
        assert adp_small.stats["vace_stepcache_cpu_offload"] is True
        with torch.inference_mode():
            out0 = adp_small.forward(900.0, x, e0, vctx)
            out1 = adp_small.forward(800.0, x, e0 * 1.01, vctx)
        assert adp_small.stats["vace_cache_hits"] == 1
        assert adp_small.stats["vace_cache_misses"] == 1
        assert isinstance(adp_small._vace_cache._cached_hints, dict)
        assert all(t.device.type == "cpu" for tup in adp_small._vace_cache._cached_hints.values() for t in tup)
        assert torch.allclose(out0, out1, atol=1e-5)

    # Verify forward_vace explicit cpu_offload=True path as well
    fv_model = _ToyVaceWanModel(dim=16, num_blocks=2, num_vace_blocks=2).eval()
    c_explicit = VaceHintStepCache(threshold=0.10, warmup_steps=1, cooldown_steps=0, cpu_offload=True, pin_cpu_cache=False)
    assert c_explicit.wrap_vace_forward(fv_model, expert_name="high") is True
    with torch.inference_mode():
        y0 = fv_model(x, vctx)
        y1 = fv_model(x, vctx * 1.01)
    assert c_explicit.misses == 1 and c_explicit.hits == 1
    assert all(t.device.type == "cpu" for t in c_explicit._cached_hints)
    assert torch.allclose(y0, y1, atol=1e-5)
    VaceHintStepCache.restore_vace_forward(fv_model)


def test_wan22_vace_registry_and_lora_mapper() -> None:
    from orbit_x2v.plugins.model_registry import CheckpointSignature, Wan22FamilyPlugin, Wan22LoRAMapper

    sig = CheckpointSignature(
        keys=frozenset(
            {
                "blocks.0.self_attn.q.weight",
                "blocks.0.cross_attn.k.weight",
                "vace_blocks.0.self_attn.q.weight",
                "vace_patch_embedding.weight",
            }
        ),
        shapes={},
        dtypes={},
        metadata={},
        total_bytes=16 * (1024**3),
        num_blocks=40,
        quant_formats=("fp8",),
        has_svdquant_bypass=False,
        has_heterogeneous_blocks=False,
    )
    plugin = Wan22FamilyPlugin()
    assert plugin.match_signature(sig) == 0.92
    assert plugin.detect_subvariant(sig) == "wan_vace_fp8"

    # Without explicit num_blocks in signature, VACE defaults to 48 (40 main + 8 VACE)
    sig_no_cnt = CheckpointSignature(
        keys=frozenset(
            {
                "blocks.0.self_attn.q.weight",
                "blocks.0.cross_attn.k.weight",
                "vace_blocks.0.self_attn.q.weight",
            }
        ),
        shapes={},
        dtypes={},
        metadata={},
        total_bytes=16 * (1024**3),
        num_blocks=0,
        quant_formats=(),
        has_svdquant_bypass=False,
        has_heterogeneous_blocks=False,
    )
    assert plugin.build_workload_spec(sig_no_cnt).num_blocks == 48

    mapper = Wan22LoRAMapper()
    targets = {
        "blocks.0.self_attn.q": torch.nn.Linear(16, 16),
        "vace_blocks.3.self_attn.q": torch.nn.Linear(16, 16),
        "vace_blocks.3.ffn.0": torch.nn.Linear(16, 32),
    }
    kmap = mapper.build_key_map(torch.nn.Module(), targets)
    assert "vace_blocks.3.attn1.to_q" in kmap
    assert "lora_unet_vace_blocks_3_ffn_net_0" in kmap

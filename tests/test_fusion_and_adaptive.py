#!/usr/bin/env python3
"""Unit & regression tests for Triton fusion kernels, hardware-adaptive planning, and LingBotMoEAdapter."""

from __future__ import annotations

import math
import py_compile
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v import (
    HardwareProfile,
    TieredExpertStore,
    auto_tune_plan,
    triton_residual_gate_rmsnorm_,
    triton_rmsnorm_adaln_to_bf16,
    triton_rmsnorm_rope_inplace,
    triton_sage_fp8_full_attn,
)
from orbit_x2v.adapters.lingbot import LingBotMoEAdapter
from orbit_x2v.hardware import estimate_activation_workspace_mb
from orbit_x2v.tiers import ExpertTensorSpec, LayerExpertPayload


class _MockRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32) + 0.05 * torch.randn(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (xf * inv * self.weight.float()).to(torch.bfloat16)


class _MockAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.to_q = nn.Linear(dim, dim, bias=True, dtype=torch.bfloat16)
        self.to_k = nn.Linear(dim, dim, bias=True, dtype=torch.bfloat16)
        self.to_v = nn.Linear(dim, dim, bias=True, dtype=torch.bfloat16)
        self.to_out = nn.Linear(dim, dim, bias=True, dtype=torch.bfloat16)
        self.norm_q = _MockRMSNorm(self.head_dim)
        self.norm_k = _MockRMSNorm(self.head_dim)

    def forward(self, x, rotary_emb, attention_mask=None, packed_indices=None, parallel_config=None):
        B, S, _ = x.shape
        q = self.to_q(x).unflatten(2, (self.num_heads, self.head_dim))
        k = self.to_k(x).unflatten(2, (self.num_heads, self.head_dim))
        v = self.to_v(x).unflatten(2, (self.num_heads, self.head_dim))
        freqs = torch.view_as_real(rotary_emb)
        c, s = freqs[..., 0].unsqueeze(2), freqs[..., 1].unsqueeze(2)
        for t_norm, target in ((self.norm_q(q), "q"), (self.norm_k(k), "k")):
            tf = t_norm.float()
            xe, xo = tf[..., 0::2], tf[..., 1::2]
            rot = torch.stack((xe * c - xo * s, xe * s + xo * c), dim=-1).flatten(-2).to(t_norm.dtype)
            if target == "q":
                q = rot
            else:
                k = rot
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attention_mask
        ).transpose(1, 2)
        return self.to_out(out.flatten(2, 3).type_as(x))


class _MockMoEFFN(nn.Module):
    def __init__(self, dim: int, num_experts: int = 8) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.Module()
        self.proj = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)

    def _reorder_tokens(self, tokens, top_scores, top_indices, num_experts):
        return tokens, torch.zeros((num_experts,), dtype=torch.int32), None, top_scores, tokens.shape[0], top_scores.shape[1]

    def _restore_tokens(self, expert_out, *args):
        return expert_out

    def forward(self, x: torch.Tensor, padding_mask=None) -> torch.Tensor:
        out = self.proj(x)
        if padding_mask is not None:
            out = out * padding_mask.view(*x.shape[:2], 1).to(out.dtype)
        return out


class _MockBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mutate_input_inplace: bool = False) -> None:
        super().__init__()
        self.norm1 = _MockRMSNorm(dim)
        self.norm_post_attn = _MockRMSNorm(dim)
        self.norm2 = _MockRMSNorm(dim)
        self.norm_post_ffn = _MockRMSNorm(dim)
        self.attn = _MockAttn(dim, num_heads)
        self.ffn = _MockMoEFFN(dim)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 6 * dim, dtype=torch.float32) * 0.05)
        self._mutate_input_inplace = mutate_input_inplace

    def forward(
        self,
        x,
        temb6,
        rotary_emb,
        attention_mask=None,
        moe_padding_mask=None,
        packed_indices=None,
        parallel_config=None,
    ):
        B, S, _ = x.shape
        mod = temb6.view(B, S, -1) + self.scale_shift_table.unsqueeze(0)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)
        gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp
        attn_in = (self.norm1(x) * scale_msa + shift_msa).to(torch.bfloat16)
        attn_out = self.attn(attn_in, rotary_emb, attention_mask, packed_indices=packed_indices, parallel_config=parallel_config)
        x = x + (gate_msa * self.norm_post_attn(attn_out)).to(x.dtype)
        ffn_in = (self.norm2(x) * scale_mlp + shift_mlp).to(torch.bfloat16)
        ffn_out = self.ffn(ffn_in, padding_mask=moe_padding_mask)
        return x + (gate_mlp * self.norm_post_ffn(ffn_out)).to(x.dtype)


class _MockTimeProj(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(1, dim, dtype=torch.float32)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.proj(t.unsqueeze(-1))


class _MockTransformer(nn.Module):
    def __init__(self, *, dim: int = 128, num_heads: int = 4, num_blocks: int = 3, mutate_b1_inplace: bool = False) -> None:
        super().__init__()
        self.config = SimpleNamespace(patch_size=(1, 2, 2), out_channels=4)
        self.patch_embedder = nn.Linear(4 * 2 * 2, dim, dtype=torch.bfloat16)
        self.text_embedder = nn.Linear(32, dim, dtype=torch.bfloat16)
        self.time_proj = _MockTimeProj(dim)
        self.time_embedder = nn.Linear(dim, dim, dtype=torch.float32)
        self.time_modulation = nn.Linear(dim, 6 * dim, dtype=torch.float32)
        self.norm_out_modulation = nn.Linear(dim, 2 * dim, dtype=torch.float32)
        self.norm_out = _MockRMSNorm(dim)
        self.proj_out = nn.Linear(dim, 4 * 2 * 2, dtype=torch.bfloat16)
        self.head_dim = dim // num_heads
        self.blocks = nn.ModuleList([_MockBlock(dim, num_heads, mutate_input_inplace=mutate_b1_inplace) for _ in range(num_blocks)])

    def rope(self, pos_ids: torch.Tensor) -> torch.Tensor:
        s = int(pos_ids.shape[0])
        ang = torch.linspace(0.0, math.pi, s * (self.head_dim // 2)).view(s, self.head_dim // 2)
        return torch.complex(torch.cos(ang), torch.sin(ang)).to(torch.complex64)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        return_dict: bool = True,
    ):
        B, C, T, H, W = hidden_states.shape
        pF, pH, pW = self.config.patch_size
        gt, gh, gw = T // pF, H // pH, W // pW
        n_video = gt * gh * gw
        L = encoder_hidden_states.shape[1]
        if encoder_attention_mask is not None:
            text_lens = encoder_attention_mask.sum(dim=-1).long()
        else:
            text_lens = torch.full((B,), L, dtype=torch.long)
        text_lens_list = [int(v) for v in text_lens.tolist()]

        patch_tokens = (
            hidden_states.reshape(B, C, gt, pF, gh, pH, gw, pW)
            .permute(0, 2, 4, 6, 3, 5, 7, 1)
            .reshape(B, n_video, pF * pH * pW * C)
        )
        x = self.patch_embedder(patch_tokens)
        text = self.text_embedder(encoder_hidden_states)
        joint = torch.cat([x, text], dim=1)
        rotary = torch.stack([self.rope(torch.arange(n_video + L)) for _ in text_lens_list], dim=0)

        attention_mask = None
        moe_padding_mask = None
        if encoder_attention_mask is not None and bool((text_lens < L).any()):
            key_mask = torch.cat([torch.ones(B, n_video, dtype=torch.bool), encoder_attention_mask.bool()], dim=1)
            attention_mask = key_mask[:, None, None, :]
            moe_padding_mask = key_mask.reshape(-1).float()

        t_emb = self.time_embedder(self.time_proj(timestep.float()))
        joint_seq_len = joint.shape[1]
        temb_input = t_emb.unsqueeze(1).expand(B, joint_seq_len, -1)
        temb6 = self.time_modulation(temb_input.reshape(B * joint_seq_len, -1))
        for block in self.blocks:
            joint = block(joint, temb6, rotary, attention_mask, moe_padding_mask)

        final_mod = self.norm_out_modulation(temb_input.reshape(B * joint_seq_len, -1))
        shift, scale = final_mod.reshape(B, joint_seq_len, -1).chunk(2, dim=-1)
        final_hidden = self.norm_out(joint) * (1.0 + scale) + shift
        projected = self.proj_out(final_hidden.to(self.proj_out.weight.dtype))
        x_vid = projected[:, :n_video]
        Cout = self.config.out_channels
        x_vid = x_vid.reshape(B, gt, gh, gw, pF, pH, pW, Cout).permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(B, Cout, T, H, W)
        return SimpleNamespace(sample=x_vid) if return_dict else (x_vid,)


def test_hardware_adaptive_planning() -> None:
    ws_off = estimate_activation_workspace_mb(num_tokens=29896, scalar_temb6=False)
    ws_on = estimate_activation_workspace_mb(num_tokens=29896, scalar_temb6=True)
    saved_gib = (ws_off - ws_on) / 1024.0
    assert 3.5 <= saved_gib <= 4.5, f"Expected ~3.8-4.3 GiB activation savings, got {saved_gib:.2f} GiB"

    hw_5060ti = HardwareProfile(
        gpu_name="RTX 5060 Ti",
        gpu_index=0,
        gpu_total_mb=16311.0,
        host_total_mb=30720.0,
        host_available_mb=24000.0,
        h2d_pinned_gbps=24.87,
        compute_capability=(12, 0),
        host_cgroup_available_mb=20480.0,
        best_exact_attn_backend="cudnn",
        best_fast_attn_backend="sage_fp8",
        attn_fp8_speedup=1.501,
    )
    plan_off = auto_tune_plan(
        hw_5060ti,
        vram_budget_gb=16.0,
        backbone_mb=4600.0,
        expert_size_mb=4.6,
        num_layers=48,
        experts_per_layer=128,
        num_tokens=29896,
        scalar_temb6=False,
        precision_mode="exact",
        attn_backend="auto",
    )
    plan_fast = auto_tune_plan(
        hw_5060ti,
        vram_budget_gb=16.0,
        backbone_mb=4600.0,
        expert_size_mb=4.6,
        num_layers=48,
        experts_per_layer=128,
        num_tokens=29896,
        scalar_temb6=True,
        precision_mode="fast",
        attn_backend="auto",
    )
    plan_exact = auto_tune_plan(
        hw_5060ti,
        vram_budget_gb=16.0,
        backbone_mb=4600.0,
        expert_size_mb=4.6,
        num_layers=48,
        experts_per_layer=128,
        num_tokens=29896,
        scalar_temb6=True,
        precision_mode="exact",
        attn_backend="auto",
    )
    assert plan_fast.gpu_cache_slots > plan_off.gpu_cache_slots
    assert plan_fast.attn_backend == "sage_fp8"
    assert plan_exact.attn_backend == "cudnn" and plan_exact.attn_backend != "sage_fp8"
    assert plan_fast.effective_host_avail_mb == 20480.0
    assert plan_fast.use_exact_page_pinning is True
    assert plan_fast.rho_dma is not None and plan_fast.use_strata_hot_placement is False

    # Bus-bound slow PCIe machine -> rho_dma >= 0.7 enables Strata hot placement
    hw_slow_pcie = HardwareProfile(
        gpu_name="Slow-Bus-GPU",
        gpu_index=0,
        gpu_total_mb=16311.0,
        host_total_mb=65536.0,
        host_available_mb=55000.0,
        h2d_pinned_gbps=2.0,
        compute_capability=(8, 6),
        best_exact_attn_backend="flash",
        best_fast_attn_backend="flash",
    )
    plan_bus = auto_tune_plan(
        hw_slow_pcie,
        vram_budget_gb=16.0,
        backbone_mb=4600.0,
        expert_size_mb=4.6,
        num_layers=48,
        experts_per_layer=128,
        num_tokens=29896,
        scalar_temb6=True,
        precision_mode="fast",
        attn_backend="auto",
    )
    assert plan_bus.rho_dma is not None and plan_bus.rho_dma >= 0.7
    assert plan_bus.use_strata_hot_placement is True
    assert plan_bus.attn_backend == "flash"
    assert plan_bus.use_exact_page_pinning is False

    # CPU-only TieredExpertStore close() + use_exact_page_pinning flag
    sp = ExpertTensorSpec(
        name="w1",
        num_experts=4,
        out_dim=16,
        in_dim=32,
        group_size=32,
        packed_bytes_per_expert=256,
        scale_shape_per_expert=(16, 1, 1),
        zp_shape_per_expert=(16, 1, 1),
        result_dtype=torch.bfloat16,
        scale_dtype=torch.bfloat16,
        quantized_weight_shape_per_expert=(16, 16),
    )
    p = LayerExpertPayload(0, 4, {"w1": sp}, {}, {}, {})
    store = TieredExpertStore([p], device="cpu", pin_cold_memory=False, use_exact_page_pinning=False)
    store.close()
    print("[PASS] Hardware adaptive planning, cgroup capping, rho_dma & TieredExpertStore.close()")


def test_lingbot_adapter_cpu_regressions() -> None:
    torch.manual_seed(7)
    hw = HardwareProfile(
        gpu_name="CPU-Mock",
        gpu_index=0,
        gpu_total_mb=16384.0,
        host_total_mb=32768.0,
        host_available_mb=24000.0,
        compute_capability=(8, 9),
        best_exact_attn_backend="flash",
        best_fast_attn_backend="sage_fp8",
    )
    store = TieredExpertStore([], device="cpu", pin_cold_memory=False)

    # 1) Equivalence between scalar temb6 (fuse_adaln=True) and per-token temb6 (fuse_adaln=False) on B=1
    tr_base = _MockTransformer(dim=128, num_heads=4, num_blocks=3)
    tr_opt = _MockTransformer(dim=128, num_heads=4, num_blocks=3)
    tr_opt.load_state_dict(tr_base.state_dict())
    tr_exact = _MockTransformer(dim=128, num_heads=4, num_blocks=3)
    tr_exact.load_state_dict(tr_base.state_dict())

    plan_fast = auto_tune_plan(
        hw, vram_budget_gb=16.0, backbone_mb=100.0, expert_size_mb=1.0, num_layers=3, experts_per_layer=8, precision_mode="fast"
    )
    plan_exact = auto_tune_plan(
        hw, vram_budget_gb=16.0, backbone_mb=100.0, expert_size_mb=1.0, num_layers=3, experts_per_layer=8, precision_mode="exact"
    )
    assert plan_fast.attn_backend == "sage_fp8" and plan_exact.attn_backend == "flash"

    ad_base = LingBotMoEAdapter(
        tr_base, store, plan_exact, hw, defer_gpu_alloc=True, fuse_adaln=False, fuse_qk_rope=False, attn_backend="native", precision_mode="exact", device="cpu"
    )
    ad_fast = LingBotMoEAdapter(
        tr_opt, store, plan_fast, hw, defer_gpu_alloc=True, fuse_adaln=True, fuse_qk_rope=True, attn_backend="auto", precision_mode="fast", device="cpu"
    )
    ad_exact = LingBotMoEAdapter(
        tr_exact, store, plan_exact, hw, defer_gpu_alloc=True, fuse_adaln=True, fuse_qk_rope=True, attn_backend="auto", precision_mode="exact", device="cpu"
    )
    assert ad_fast.resolved_attn_backend == "sage_fp8"
    assert ad_exact.resolved_attn_backend == "flash"

    x = torch.randn((1, 4, 2, 4, 4), dtype=torch.bfloat16)
    t = torch.tensor([500.0])
    ctx = torch.randn((1, 6, 32), dtype=torch.bfloat16)
    y_base = ad_base.transformer(x, t, ctx).sample
    y_opt = ad_fast.transformer(x, t, ctx).sample
    cos = F.cosine_similarity(y_base.float().reshape(1, -1), y_opt.float().reshape(1, -1)).item()
    assert torch.isfinite(y_opt).all() and cos >= 0.99999, f"Scalar temb6 parity cos={cos}"

    # 2) B > 1 and attention_mask is not None (padded text mask)
    x_b2 = torch.randn((2, 4, 2, 4, 4), dtype=torch.bfloat16)
    t_b2 = torch.tensor([500.0, 250.0])
    ctx_b2 = torch.randn((2, 6, 32), dtype=torch.bfloat16)
    mask_b2 = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0]])
    y_b2 = ad_fast.transformer(x_b2, t_b2, ctx_b2, encoder_attention_mask=mask_b2).sample
    assert y_b2.shape == x_b2.shape and torch.isfinite(y_b2).all()

    mask_b1 = torch.tensor([[1, 1, 1, 0, 0, 0]])
    y_b1_masked = ad_fast.transformer(x, t, ctx, encoder_attention_mask=mask_b1).sample
    assert y_b1_masked.shape == x.shape and torch.isfinite(y_b1_masked).all()

    # Direct attn.forward fallback when attention_mask is not None
    attn_x = torch.randn((1, 14, 128), dtype=torch.bfloat16)
    attn_rot = ad_fast.transformer.rope(torch.arange(14)).unsqueeze(0)
    attn_mask = torch.ones((1, 1, 1, 14), dtype=torch.bool)
    attn_out = ad_fast.transformer.blocks[0].attn(attn_x, attn_rot, attention_mask=attn_mask)
    assert attn_out.shape == attn_x.shape and torch.isfinite(attn_out).all()

    # 3) AdaptiveStepCache Layer-0 _cur_b0_out immutability when Layer 1 mutates x in-place
    tr_alias = _MockTransformer(dim=128, num_heads=4, num_blocks=3)
    ad_sc = LingBotMoEAdapter(
        tr_alias,
        store,
        plan_exact,
        hw,
        defer_gpu_alloc=True,
        step_cache_thresh=0.1,
        step_cache_warmup=0,
        step_cache_tail=0,
        fuse_adaln=True,
        device="cpu",
    )
    ad_sc.configure_step_cache(total_steps=4, num_branches=1)
    ad_sc._installed = False
    # Inspect captured _cur_b0_out vs simulated in-place mutation in block 1
    orig_b1 = tr_alias.blocks[1].forward
    captured = {}

    def _wrapped_b1(*args, **kwargs):
        captured["before_clone"] = ad_sc._cur_b0_out.clone()
        out = orig_b1(*args, **kwargs)
        # Mutate the block-0 output tensor that was passed into block 1 in-place
        args[0].add_(99.0)
        captured["after_mutate"] = ad_sc._cur_b0_out.clone()
        return out

    ad_sc._install_hooks()
    orig_b1 = tr_alias.blocks[1].forward
    tr_alias.blocks[1].forward = _wrapped_b1
    _ = ad_sc.transformer(x, t, ctx)
    assert torch.equal(captured["before_clone"], captured["after_mutate"]), "StepCache _cur_b0_out aliased Layer 1 input!"
    print(f"[PASS] LingBotMoEAdapter CPU regressions passed (scalar_temb6 cos={cos:.6f}, StepCache clone safe, B>1 & mask safe)")


def test_fusion_kernels_cuda() -> None:
    if not torch.cuda.is_available():
        print("[SKIP] CUDA unavailable; skipping Triton Opt A/B/C GPU kernel parity tests.")
        return

    torch.manual_seed(42)
    dev = torch.device("cuda:0")
    S, D = 1037, 2048  # S % 64 != 0 tail coverage
    nw = torch.ones((D,), dtype=torch.float32, device=dev) + 0.05 * torch.randn((D,), device=dev)
    sc = 1.0 + 0.1 * torch.randn((D,), dtype=torch.float32, device=dev)
    sh = 0.05 * torch.randn((D,), dtype=torch.float32, device=dev)
    gt = torch.tanh(0.3 * torch.randn((D,), dtype=torch.float32, device=dev))
    br = torch.randn((1, S, D), dtype=torch.bfloat16, device=dev) * 0.2

    for x_dtype in (torch.float32, torch.bfloat16):
        x = torch.randn((1, S, D), dtype=x_dtype, device=dev) * 0.3
        # Ref AdaLN -> BF16
        xf = x.float()
        normed = ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)) * nw).to(torch.bfloat16)
        ref_adaln = (normed.float() * sc + sh).to(torch.bfloat16)
        got_adaln = triton_rmsnorm_adaln_to_bf16(x, nw, sc, sh, eps=1e-6)
        cos_a = F.cosine_similarity(ref_adaln.float().reshape(1, -1), got_adaln.float().reshape(1, -1)).item()
        assert torch.isfinite(got_adaln).all() and cos_a >= 0.99999

        # Ref Residual + Gate * RMSNorm
        bn = ((br.float() * torch.rsqrt(br.float().pow(2).mean(-1, keepdim=True) + 1e-6)) * nw).to(torch.bfloat16)
        ref_res = (x.float() + gt * bn.float()).to(x_dtype)
        x_ip = x.clone()
        triton_residual_gate_rmsnorm_(x_ip, br, nw, gt, eps=1e-6)
        cos_r = F.cosine_similarity(ref_res.float().reshape(1, -1), x_ip.float().reshape(1, -1)).item()
        assert torch.isfinite(x_ip).all() and cos_r >= 0.99999

    # Opt B: QK-RMSNorm + RoPE (S=1037)
    H, HD = 16, 128
    q = torch.randn((1, S, H, HD), dtype=torch.bfloat16, device=dev) * 0.25
    nw_qk = torch.ones((HD,), dtype=torch.float32, device=dev) + 0.05 * torch.randn((HD,), device=dev)
    ang = torch.randn((1, S, HD // 2), dtype=torch.float32, device=dev)
    freqs_c = torch.complex(torch.cos(ang), torch.sin(ang))
    freqs_r = torch.view_as_real(freqs_c).contiguous()

    qn = ((q.float() * torch.rsqrt(q.float().pow(2).mean(-1, keepdim=True) + 1e-6)) * nw_qk).to(torch.bfloat16).float()
    c, s = freqs_r[..., 0].unsqueeze(2), freqs_r[..., 1].unsqueeze(2)
    ref_rope = torch.stack((qn[..., 0::2] * c - qn[..., 1::2] * s, qn[..., 0::2] * s + qn[..., 1::2] * c), dim=-1).flatten(-2).to(torch.bfloat16)
    q_ip = q.clone()
    triton_rmsnorm_rope_inplace(q_ip, nw_qk, freqs_r, eps=1e-6)
    cos_b = F.cosine_similarity(ref_rope.float().reshape(1, -1), q_ip.float().reshape(1, -1)).item()
    assert torch.isfinite(q_ip).all() and cos_b >= 0.99999

    # Opt C: SageAttention-FP8 on sm_89+
    cc = tuple(int(v) for v in torch.cuda.get_device_capability(dev)[:2])
    if cc >= (8, 9):
        k = torch.randn((1, S, H, HD), dtype=torch.bfloat16, device=dev) * 0.25 + 0.1
        v = torch.randn((1, S, H, HD), dtype=torch.bfloat16, device=dev) * 0.25 - 0.05
        ref_attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        got_attn = triton_sage_fp8_full_attn(q, k, v)
        cos_c = F.cosine_similarity(ref_attn.float().reshape(1, -1), got_attn.float().reshape(1, -1)).item()
        max_abs = (ref_attn.float() - got_attn.float()).abs().max().item()
        assert torch.isfinite(got_attn).all() and cos_c >= 0.999 and max_abs <= 0.03
        print(f"[PASS] CUDA Opt A/B/C parity verified (S={S}, cos_c={cos_c:.6f}, max_abs={max_abs:.5f})")
    else:
        print(f"[SKIP] CUDA cc={cc} < (8, 9); skipped SageFP8 check (Opt A/B verified).")


def main() -> int:
    for py_file in sorted((REPO_ROOT / "orbit_x2v").rglob("*.py")):
        py_compile.compile(str(py_file), doraise=True)
    test_hardware_adaptive_planning()
    test_lingbot_adapter_cpu_regressions()
    test_fusion_kernels_cuda()
    print("ALL FUSION & HARDWARE-ADAPTIVE TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Concurrency and zero-contamination tests for request-scoped LoRARequestContext on shared SVDQuant models."""

from __future__ import annotations

import torch

from orbit_x2v.dense.loader import LoRARequestContext, SVDQuantBypassLinear
from orbit_x2v.parallel.shared_weight_pool import SharedWeightInferencePool


class _SharedToySVDQuantDiT(torch.nn.Module):
    def __init__(self, dim: int = 32, rank: int = 4) -> None:
        super().__init__()
        base_proj = torch.nn.Linear(dim, dim, bias=True)
        base_a = torch.randn(rank, dim, dtype=torch.bfloat16) * 0.05
        base_b = torch.randn(dim, rank, dtype=torch.bfloat16) * 0.05
        self.proj = SVDQuantBypassLinear(base_proj, lora_A=base_a, lora_B=base_b, scale=1.0)
        self.head = SVDQuantBypassLinear(torch.nn.Linear(dim, dim, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.nn.functional.silu(self.proj(x)))


def test_concurrent_shared_weight_pool_lora_request_isolation() -> None:
    torch.manual_seed(123)
    model = _SharedToySVDQuantDiT(dim=32, rank=4).eval().to(torch.bfloat16)

    x_base = torch.randn(3, 32, dtype=torch.bfloat16)
    x_a = torch.randn(3, 32, dtype=torch.bfloat16)
    x_b = torch.randn(3, 32, dtype=torch.bfloat16)

    # Distinct per-request dynamic adapters bound without touching shared model weights
    ctx_a = LoRARequestContext()
    ctx_a.bind(
        model.proj,
        torch.randn(4, 32, dtype=torch.bfloat16) * 0.25,
        torch.randn(32, 4, dtype=torch.bfloat16) * 0.25,
        alpha=8.0,
        strength=1.0,
    )
    ctx_a.bind_override(model.head, torch.randn(32, 32, dtype=torch.bfloat16) * 0.1)

    ctx_b = LoRARequestContext()
    ctx_b.bind(
        model.proj,
        torch.randn(4, 32, dtype=torch.bfloat16) * 0.35,
        torch.randn(16, 4, dtype=torch.bfloat16) * 0.35,
        alpha=4.0,
        strength=0.75,
        out_slice=(0, 16),
    )
    ctx_b.bind_delta(
        model.head,
        delta_weight=torch.randn(32, 32, dtype=torch.bfloat16) * 0.2,
        strength=0.5,
    )

    ctx_empty = LoRARequestContext()

    with torch.inference_mode():
        ref_base = model(x_base)
        with ctx_empty:
            ref_empty = model(x_base)
        with ctx_a:
            ref_a = model(x_a)
        with ctx_b:
            ref_b = model(x_b)

    assert (ref_base - ref_empty).abs().max().item() == 0.0
    assert (ref_base - model(x_base)).abs().max().item() == 0.0

    # Concurrent multi-worker stress test sharing the same read-only model
    with SharedWeightInferencePool(model, max_workers=3, device="cpu") as pool:
        futs = []
        for idx in range(18):
            mod = idx % 3
            if mod == 0:
                futs.append((ref_empty, pool.submit(lambda m, t: m(t), x_base, lora_context=ctx_empty)))
            elif mod == 1:
                futs.append((ref_a, pool.submit(lambda m, t: m(t), x_a, lora_context=ctx_a)))
            else:
                futs.append((ref_b, pool.submit(lambda m, t: m(t), x_b, lora_context=ctx_b)))
        for expected, fut in futs:
            got = fut.result()
            assert (got - expected).abs().max().item() < 1e-6

        st = pool.stats
        assert st["completed_requests"] == 18
        assert st["isolated_lora_requests"] == 18

    # Shared module attributes must remain untouched
    assert model.proj.lora_adapter_count == 0
    assert model.head.lora_adapter_count == 0
    assert model.head._weight_override is None

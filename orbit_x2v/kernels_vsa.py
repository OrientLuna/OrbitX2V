"""Opt-in Triton Block-Sparse / VSA-style attention wrapper for OrbitX2V."""

from __future__ import annotations

import torch

from .fusion_kernels import HAS_TRITON, triton_block_sparse_bf16_attn


def is_vsa_block_sparse_available() -> bool:
    """Return True when Triton block-sparse attention is available on CUDA."""
    return bool(HAS_TRITON and torch.cuda.is_available())


def vsa_block_sparse_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    keep_ratio: float = 0.5,
) -> torch.Tensor:
    """Execute top-k block-mean sparse attention on `(B, S, H, D)` BF16 tensors."""
    return triton_block_sparse_bf16_attn(q, k, v, keep_ratio=keep_ratio)

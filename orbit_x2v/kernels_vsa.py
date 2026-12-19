"""Opt-in Sparse Attention wrappers for OrbitX2V (Triton Block-Sparse, comfy-kitchen Sol-Attn/SLA, and VSA2)."""

from __future__ import annotations

from typing import Sequence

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


def is_sol_attn_available(device: torch.device | str | None = None, head_dim: int = 128) -> bool:
    """Return True when comfy-kitchen fused Sol-Attn / SLA attention is available for ``device``."""
    try:
        import comfy_kitchen as ck
    except Exception:
        return False
    fn = getattr(ck, "sol_attn_is_available", None)
    if not callable(fn):
        return False
    try:
        dev = torch.device(device) if device is not None else None
        if dev is not None and dev.type != "cuda":
            return False
        if dev is None and not torch.cuda.is_available():
            return False
        return bool(fn(dev, int(head_dim)))
    except TypeError:
        try:
            return bool(fn(dev))
        except Exception:
            return False
    except Exception:
        return False


def is_vsa2_attn_available(device: torch.device | str | None = None) -> bool:
    """Return True when comfy-kitchen VSA2 sparse attention is available for ``device``."""
    try:
        import comfy_kitchen as ck
    except Exception:
        return False
    fn = getattr(ck, "vsa2_attn_is_available", None)
    if not callable(fn):
        return False
    try:
        dev = torch.device(device) if device is not None else None
        if dev is not None and dev.type != "cuda":
            return False
        if dev is None and not torch.cuda.is_available():
            return False
        return bool(fn(dev))
    except Exception:
        return False


def run_sol_attn(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    *,
    tau: float = 1.0,
    topk_ratio: float = 0.0,
    scale: float | None = None,
    sink_blocks: list[int] | None = None,
    sink_q: list[int] | None = None,
    tail: bool = True,
    key_order_from: int | None = None,
) -> torch.Tensor:
    """Execute comfy-kitchen Sol-Attn / SLA sparse attention on `(B, T, H, D)` tensors."""
    import comfy_kitchen as ck

    if q_bshd.ndim != 4 or k_bshd.ndim != 4 or v_bshd.ndim != 4:
        raise ValueError(f"Expected 4D (B, T, H, D) tensors for sol_attn, got {q_bshd.shape}")
    if float(topk_ratio) < 0.0 or float(topk_ratio) > 1.0:
        raise ValueError(f"topk_ratio must be in [0.0, 1.0], got {topk_ratio}")
    if float(tau) < 0.0:
        raise ValueError(f"tau must be >= 0.0, got {tau}")

    q_c = q_bshd.contiguous()
    k_c = k_bshd.contiguous()
    v_c = v_bshd.contiguous()
    # Spark-Attn key grouping requires equal Q/K lengths and no incompatible optional masks.
    eff_kof = key_order_from
    if eff_kof is not None and int(k_c.shape[1]) != int(q_c.shape[1]):
        eff_kof = None
    return ck.sol_attn(
        q_c,
        k_c,
        v_c,
        tau=float(tau),
        scale=scale,
        sink_blocks=sink_blocks,
        sink_q=sink_q,
        topk_ratio=float(topk_ratio),
        tail=bool(tail),
        key_order_from=eff_kof,
    )


def run_vsa2_attn(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    thw: Sequence[int],
    text_len: int = 0,
    topk: int = 16,
    scale: float | None = None,
    token_order: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute comfy-kitchen VSA2 sparse attention on `(B, T, H, 128)` joint text+video tensors."""
    import comfy_kitchen as ck

    if q_bshd.ndim != 4 or int(q_bshd.shape[-1]) != 128:
        raise ValueError(f"Expected 4D (B, T, H, 128) tensors for vsa2_attn, got {q_bshd.shape}")
    thw_list = [int(x) for x in thw]
    if len(thw_list) != 3 or any(x <= 0 for x in thw_list):
        raise ValueError(f"Expected positive 3-tuple thw, got {thw}")
    expected_t = int(text_len) + thw_list[0] * thw_list[1] * thw_list[2]
    if int(q_bshd.shape[1]) != expected_t:
        raise ValueError(
            f"vsa2_attn sequence mismatch: got T={q_bshd.shape[1]}, expected text_len({text_len})+prod({thw_list})={expected_t}"
        )
    if int(topk) <= 0:
        raise ValueError(f"vsa2_attn topk must be positive, got {topk}")

    gate_c = gate.contiguous() if isinstance(gate, torch.Tensor) else None
    return ck.vsa2_attn(
        q_bshd.contiguous(),
        k_bshd.contiguous(),
        v_bshd.contiguous(),
        gate_c,
        thw_list,
        int(text_len),
        int(topk),
        scale=scale,
        token_order=token_order,
    )

"""Ulysses Sequence Parallelism (All-to-All) primitives and PCIe/NVLink overhead model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def pad_and_split_sequence(
    x: torch.Tensor,
    rank: int,
    world_size: int,
    seq_dim: int = 1,
) -> tuple[torch.Tensor, int]:
    """Pad ``x`` along ``seq_dim`` to a multiple of ``world_size`` and return rank's shard + original length."""
    import torch

    orig_len = int(x.shape[seq_dim])
    if world_size <= 1:
        return x, orig_len
    if not (0 <= rank < world_size):
        raise ValueError(f"rank={rank} out of bounds for world_size={world_size}")

    rem = orig_len % world_size
    if rem != 0:
        pad_len = world_size - rem
        pad_shape = list(x.shape)
        pad_shape[seq_dim] = pad_len
        pad_tensor = torch.zeros(pad_shape, dtype=x.dtype, device=x.device)
        x = torch.cat([x, pad_tensor], dim=seq_dim)

    chunks = torch.chunk(x, world_size, dim=seq_dim)
    return chunks[rank].contiguous(), orig_len


def gather_and_unpad_sequence(
    x_local: torch.Tensor,
    orig_len: int,
    *,
    group: Any = None,
    seq_dim: int = 1,
    world_size: int | None = None,
) -> torch.Tensor:
    """Gather sequence shards across ``group`` and slice back to ``orig_len``."""
    import torch
    import torch.distributed as dist

    ws = world_size if world_size is not None else (dist.get_world_size(group) if dist.is_initialized() else 1)
    if ws <= 1:
        return x_local.narrow(seq_dim, 0, orig_len)
    gathered = [torch.empty_like(x_local) for _ in range(ws)]
    dist.all_gather(gathered, x_local.contiguous(), group=group)
    full = torch.cat(gathered, dim=seq_dim)
    return full.narrow(seq_dim, 0, orig_len)


def _all_to_all_seq_to_head(x: torch.Tensor, group: Any, ws: int) -> torch.Tensor:
    """[B, S_local, H, D] -> [B, S_full, H_local, D] across ``ws`` ranks."""
    import torch
    import torch.distributed as dist

    bsz, s_local, heads, hdim = x.shape
    if heads % ws != 0:
        raise ValueError(f"heads={heads} must be divisible by sp_degree={ws}")
    h_local = heads // ws
    inp = x.view(bsz, s_local, ws, h_local, hdim).permute(2, 0, 1, 3, 4).contiguous()
    out = torch.empty_like(inp)
    dist.all_to_all_single(out, inp, group=group)
    return out.permute(1, 0, 2, 3, 4).reshape(bsz, ws * s_local, h_local, hdim)


def _all_to_all_head_to_seq(x: torch.Tensor, group: Any, ws: int) -> torch.Tensor:
    """[B, S_full, H_local, D] -> [B, S_local, H, D] across ``ws`` ranks."""
    import torch
    import torch.distributed as dist

    bsz, s_full, h_local, hdim = x.shape
    if s_full % ws != 0:
        raise ValueError(f"s_full={s_full} must be divisible by sp_degree={ws}")
    s_local = s_full // ws
    inp = x.view(bsz, ws, s_local, h_local, hdim).permute(1, 0, 2, 3, 4).contiguous()
    out = torch.empty_like(inp)
    dist.all_to_all_single(out, inp, group=group)
    return out.permute(1, 2, 0, 3, 4).reshape(bsz, s_local, ws * h_local, hdim)


def ulysses_all_to_all_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    group: Any = None,
    world_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Redistribute sequence-sharded Q/K/V ``[B, S_local, H, D]`` to head-sharded ``[B, S_full, H_local, D]``."""
    import torch.distributed as dist

    ws = world_size if world_size is not None else (dist.get_world_size(group) if dist.is_initialized() else 1)
    if ws <= 1:
        return q, k, v
    return (
        _all_to_all_seq_to_head(q, group, ws),
        _all_to_all_seq_to_head(k, group, ws),
        _all_to_all_seq_to_head(v, group, ws),
    )


def ulysses_all_to_all_out(
    out: torch.Tensor,
    *,
    group: Any = None,
    world_size: int | None = None,
) -> torch.Tensor:
    """Redistribute head-sharded attention output ``[B, S_full, H_local, D]`` back to ``[B, S_local, H, D]``."""
    import torch.distributed as dist

    ws = world_size if world_size is not None else (dist.get_world_size(group) if dist.is_initialized() else 1)
    if ws <= 1:
        return out
    return _all_to_all_head_to_seq(out, group, ws)


def simulate_ulysses_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sp_degree: int = 2,
    is_causal: bool = False,
) -> torch.Tensor:
    """Single-process exact functional simulation of Ulysses All-to-All SDPA on ``[B, S, H, D]``."""
    import torch
    import torch.nn.functional as F

    if sp_degree <= 1:
        qh, kh, vh = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
        return F.scaled_dot_product_attention(qh, kh, vh, is_causal=is_causal).permute(0, 2, 1, 3)

    bsz, orig_len, heads, hdim = q.shape
    if heads % sp_degree != 0:
        raise ValueError(f"heads={heads} must be divisible by sp_degree={sp_degree}")
    h_local = heads // sp_degree

    q_shards, k_shards, v_shards = [], [], []
    for r in range(sp_degree):
        qs, _ = pad_and_split_sequence(q, r, sp_degree, seq_dim=1)
        ks, _ = pad_and_split_sequence(k, r, sp_degree, seq_dim=1)
        vs, _ = pad_and_split_sequence(v, r, sp_degree, seq_dim=1)
        q_shards.append(qs)
        k_shards.append(ks)
        v_shards.append(vs)

    def _sim_a2a_seq_to_head(shards: list[torch.Tensor]) -> list[torch.Tensor]:
        s_local = shards[0].shape[1]
        # stacked: [sp_src, B, s_local, sp_dst, h_local, D] -> rank d receives [B, sp_src * s_local, h_local, D]
        split_per_src = [s.view(bsz, s_local, sp_degree, h_local, hdim) for s in shards]
        out_per_dst = []
        for dst_r in range(sp_degree):
            parts = [sp_t[:, :, dst_r, :, :] for sp_t in split_per_src]
            out_per_dst.append(torch.cat(parts, dim=1))
        return out_per_dst

    q_head = _sim_a2a_seq_to_head(q_shards)
    k_head = _sim_a2a_seq_to_head(k_shards)
    v_head = _sim_a2a_seq_to_head(v_shards)

    attn_head = []
    for dst_r in range(sp_degree):
        # Mask out sequence tail padding so padded Ulysses matches exact full SDPA
        qh = q_head[dst_r].narrow(1, 0, orig_len).permute(0, 2, 1, 3)
        kh = k_head[dst_r].narrow(1, 0, orig_len).permute(0, 2, 1, 3)
        vh = v_head[dst_r].narrow(1, 0, orig_len).permute(0, 2, 1, 3)
        ah_unpad = F.scaled_dot_product_attention(qh, kh, vh, is_causal=is_causal).permute(0, 2, 1, 3)
        s_pad = q_head[dst_r].shape[1]
        if s_pad > orig_len:
            pad_z = torch.zeros((bsz, s_pad - orig_len, h_local, hdim), dtype=ah_unpad.dtype, device=ah_unpad.device)
            ah = torch.cat([ah_unpad, pad_z], dim=1)
        else:
            ah = ah_unpad
        attn_head.append(ah)

    # Reverse All-to-All head -> seq shards
    s_local = q_shards[0].shape[1]
    out_shards = []
    for src_r in range(sp_degree):
        head_parts = [ah[:, src_r * s_local : (src_r + 1) * s_local, :, :] for ah in attn_head]
        out_shards.append(torch.cat(head_parts, dim=2))

    return torch.cat(out_shards, dim=1).narrow(1, 0, orig_len)


def estimate_sp_comm_overhead_ms(
    seq_len: int,
    hidden_dim: int,
    sp_degree: int,
    num_blocks: int,
    interconnect_gbps: float,
    dtype_bytes: int = 2,
) -> dict[str, float]:
    """Estimate Ulysses All-to-All traffic and latency per diffusion step (4x A2A per block: Q,K,V,Out)."""
    if sp_degree <= 1:
        return {
            "sp_degree": 1,
            "per_block_rank_mib": 0.0,
            "per_step_rank_gib": 0.0,
            "est_comm_ms_per_step": 0.0,
            "est_20step_comm_s": 0.0,
        }
    factor = (sp_degree - 1.0) / float(sp_degree)
    per_block_bytes = 4.0 * factor * float(seq_len) * float(hidden_dim) * float(dtype_bytes)
    per_step_bytes = per_block_bytes * float(num_blocks)
    bw_bytes_s = max(1e6, float(interconnect_gbps) * 1e9)
    comm_ms = (per_step_bytes / bw_bytes_s) * 1e3
    return {
        "sp_degree": int(sp_degree),
        "per_block_rank_mib": round(per_block_bytes / (1024.0**2), 3),
        "per_step_rank_gib": round(per_step_bytes / (1024.0**3), 4),
        "est_comm_ms_per_step": round(comm_ms, 2),
        "est_20step_comm_s": round((comm_ms * 20.0) / 1000.0, 3),
    }


def should_enable_ulysses_sp(
    *,
    seq_len: int,
    hidden_dim: int = 7168,
    sp_degree: int = 2,
    num_blocks: int = 50,
    interconnect_gbps: float = 6.65,
    single_gpu_step_s: float = 1.72,
    dtype_bytes: int = 2,
    min_speedup_ratio: float = 1.10,
) -> tuple[bool, dict[str, float]]:
    """Gate Ulysses SP using exact remote wire volume ``4*S*H*b*L*(P-1)/P^2`` vs compute budget.

    On Dual RTX 4090 over PCIe PHB (measured ~6.65 GB/s per direction), 832x480x64 (S=17200)
    transmits ~12.33 GB/rank/step (~1.85s comm > ~1.72s compute), so SP=2 is gated OFF.
    """
    if int(sp_degree) <= 1 or float(single_gpu_step_s) <= 0.0:
        return False, {"sp_degree": float(sp_degree), "est_remote_comm_s": 0.0, "est_sp_step_s": float(single_gpu_step_s), "est_speedup": 1.0}

    p = float(sp_degree)
    remote_bytes = 4.0 * ((p - 1.0) / (p * p)) * float(seq_len) * float(hidden_dim) * float(dtype_bytes) * float(num_blocks)
    bw_bytes_s = max(1e6, float(interconnect_gbps) * 1e9)
    est_comm_s = remote_bytes / bw_bytes_s
    est_sp_step_s = (float(single_gpu_step_s) / p) + est_comm_s
    est_speedup = float(single_gpu_step_s) / max(est_sp_step_s, 1e-6)
    allow = bool(est_speedup >= float(min_speedup_ratio))
    return allow, {
        "sp_degree": p,
        "remote_bytes_gb_per_rank": round(remote_bytes / 1e9, 3),
        "est_remote_comm_s": round(est_comm_s, 4),
        "est_sp_step_s": round(est_sp_step_s, 4),
        "est_speedup": round(est_speedup, 4),
    }

"""High-throughput fused Triton UINT4->BF16 dequantization and SM8.9 grouped GEMM kernels."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _dequant_uint4_g32_kernel(
        w_ptr,       # uint8 [num_groups * 16]
        s_ptr,       # bf16  [num_groups]
        zp_ptr,      # bf16  [num_groups]
        out_ptr,     # bf16  [num_groups * 32]
        num_groups,
        GROUPS_PER_BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_offsets = pid * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
        g_mask = g_offsets < num_groups

        s = tl.load(s_ptr + g_offsets, mask=g_mask, other=0.0).to(tl.float32)[:, None]
        zp = tl.load(zp_ptr + g_offsets, mask=g_mask, other=0.0).to(tl.float32)[:, None]

        byte_cols = tl.arange(0, 16)[None, :]
        w_offs = g_offsets[:, None] * 16 + byte_cols
        packed = tl.load(w_ptr + w_offs, mask=g_mask[:, None], other=0).to(tl.uint32)

        lo = (packed & 0x0F).to(tl.float32)
        hi = (packed >> 4).to(tl.float32)

        val_lo = (lo * s + zp).to(tl.bfloat16)
        val_hi = (hi * s + zp).to(tl.bfloat16)

        interleaved = tl.interleave(val_lo, val_hi)  # [GROUPS_PER_BLOCK, 32]
        out_cols = tl.arange(0, 32)[None, :]
        out_offs = g_offsets[:, None] * 32 + out_cols
        tl.store(out_ptr + out_offs, interleaved, mask=g_mask[:, None])

    @triton.jit
    def _dequant_uint4_g32_tiered_kernel(
        gpu_w_ptr,      # uint8 [E_gpu * groups_per_expert * 16]
        gpu_s_ptr,      # bf16  [E_gpu * groups_per_expert]
        gpu_zp_ptr,     # bf16  [E_gpu * groups_per_expert]
        cold_w_ptr,     # uint8 [E_cold * groups_per_expert * 16]
        cold_s_ptr,     # bf16  [E_cold * groups_per_expert]
        cold_zp_ptr,    # bf16  [E_cold * groups_per_expert]
        is_cold_ptr,    # int32 [M]
        src_row_ptr,    # int32 [M]
        out_ptr,        # bf16  [M * groups_per_expert * 32]
        groups_per_expert,
        total_groups,
        GROUPS_PER_BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        global_g0 = pid * GROUPS_PER_BLOCK
        local_e = global_g0 // groups_per_expert
        e_g_start = local_e * groups_per_expert
        local_g_offs = (global_g0 - e_g_start) + tl.arange(0, GROUPS_PER_BLOCK)
        out_g_offs = global_g0 + tl.arange(0, GROUPS_PER_BLOCK)
        g_mask = out_g_offs < total_groups

        is_c = tl.load(is_cold_ptr + local_e)
        src_r = tl.load(src_row_ptr + local_e).to(tl.int64)
        src_g_offs = src_r * groups_per_expert + local_g_offs
        byte_cols = tl.arange(0, 16)[None, :]
        w_offs = src_g_offs[:, None] * 16 + byte_cols

        if is_c != 0:
            s = tl.load(cold_s_ptr + src_g_offs, mask=g_mask, other=0.0).to(tl.float32)[:, None]
            zp = tl.load(cold_zp_ptr + src_g_offs, mask=g_mask, other=0.0).to(tl.float32)[:, None]
            packed = tl.load(cold_w_ptr + w_offs, mask=g_mask[:, None], other=0).to(tl.uint32)
        else:
            s = tl.load(gpu_s_ptr + src_g_offs, mask=g_mask, other=0.0).to(tl.float32)[:, None]
            zp = tl.load(gpu_zp_ptr + src_g_offs, mask=g_mask, other=0.0).to(tl.float32)[:, None]
            packed = tl.load(gpu_w_ptr + w_offs, mask=g_mask[:, None], other=0).to(tl.uint32)

        lo = (packed & 0x0F).to(tl.float32)
        hi = (packed >> 4).to(tl.float32)

        val_lo = (lo * s + zp).to(tl.bfloat16)
        val_hi = (hi * s + zp).to(tl.bfloat16)

        interleaved = tl.interleave(val_lo, val_hi)
        out_cols = tl.arange(0, 32)[None, :]
        out_offs = out_g_offs[:, None] * 32 + out_cols
        tl.store(out_ptr + out_offs, interleaved, mask=g_mask[:, None])

    @triton.jit
    def _grouped_gemm_bf16_kernel(
        x_ptr,          # bf16 [N_tok, K]
        w_ptr,          # bf16 [E_chunk, N, K]
        out_ptr,        # bf16 [N_tok, N]
        tile_e_ptr,     # int32 [num_m_tiles]
        tile_m0_ptr,    # int32 [num_m_tiles]
        tile_m1_ptr,    # int32 [num_m_tiles]
        N,
        K,
        stride_we,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        e_idx = tl.load(tile_e_ptr + pid_m)
        m_start = tl.load(tile_m0_ptr + pid_m)
        m_end = tl.load(tile_m1_ptr + pid_m)

        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < m_end
        n_mask = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        w_base = w_ptr + e_idx.to(tl.int64) * stride_we

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            a = tl.load(
                x_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            # Load w[e, offs_n, offs_k] as [BLOCK_K, BLOCK_N] for a @ w.T
            b = tl.load(
                w_base + offs_n[None, :].to(tl.int64) * K + offs_k[:, None],
                mask=n_mask[None, :] & k_mask[:, None],
                other=0.0,
            )
            acc = tl.dot(a, b, acc)

        tl.store(
            out_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def triton_dequantize_uint4(
    w_packed: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    *,
    out_dim: int,
    in_dim: int,
    group_size: int = 32,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass Triton UINT4->BF16 dequantizer for group_size=32 active experts."""
    k = int(w_packed.shape[0])
    if k == 0:
        return w_packed.new_empty((0, out_dim, in_dim), dtype=torch.bfloat16)
    if not HAS_TRITON or w_packed.device.type != "cuda" or group_size != 32:
        from .tiers import dequantize_uint4_experts

        return dequantize_uint4_experts(
            w_packed,
            scale,
            zero_point,
            out_dim=out_dim,
            in_dim=in_dim,
            group_size=group_size,
            out_dtype=torch.bfloat16,
        )

    num_groups = k * out_dim * (in_dim // 32)
    if out is None or out.shape[0] < k or out.shape[1] != out_dim or out.shape[2] != in_dim:
        out_view = torch.empty((k, out_dim, in_dim), dtype=torch.bfloat16, device=w_packed.device)
    else:
        out_view = out[:k]

    groups_per_block = 16
    grid = (triton.cdiv(num_groups, groups_per_block),)
    _dequant_uint4_g32_kernel[grid](
        w_packed.contiguous(),
        scale.contiguous(),
        zero_point.contiguous(),
        out_view,
        num_groups,
        GROUPS_PER_BLOCK=groups_per_block,
    )
    return out_view


def triton_dequantize_uint4_tiered(
    gpu_w: torch.Tensor,
    gpu_s: torch.Tensor,
    gpu_zp: torch.Tensor,
    cold_w: torch.Tensor | None,
    cold_s: torch.Tensor | None,
    cold_zp: torch.Tensor | None,
    is_cold: torch.Tensor,
    src_row: torch.Tensor,
    *,
    out_dim: int,
    in_dim: int,
    group_size: int = 32,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-copy tiered Triton UINT4->BF16 dequantizer reading directly from Tier-1 & Ring."""
    m = int(is_cold.numel())
    if m == 0:
        return gpu_w.new_empty((0, out_dim, in_dim), dtype=torch.bfloat16)

    groups_per_expert = out_dim * (in_dim // group_size)
    groups_per_block = 16
    dev = gpu_w.device if gpu_w.numel() > 0 else (cold_w.device if cold_w is not None else is_cold.device)

    if out is None or out.shape[0] < m or out.shape[1] != out_dim or out.shape[2] != in_dim:
        out_view = torch.empty((m, out_dim, in_dim), dtype=torch.bfloat16, device=dev)
    else:
        out_view = out[:m]

    has_cold = cold_w is not None and cold_w.numel() > 0
    has_gpu = gpu_w.numel() > 0

    if not HAS_TRITON or dev.type != "cuda" or group_size != 32 or (groups_per_expert % groups_per_block) != 0:
        from .tiers import dequantize_uint4_experts

        is_cold_list = is_cold.tolist()
        src_list = src_row.tolist()
        for li, (c_flag, sr) in enumerate(zip(is_cold_list, src_list)):
            if c_flag:
                assert cold_w is not None and cold_s is not None and cold_zp is not None
                out_view[li].copy_(
                    dequantize_uint4_experts(
                        cold_w[sr : sr + 1], cold_s[sr : sr + 1], cold_zp[sr : sr + 1],
                        out_dim=out_dim, in_dim=in_dim, group_size=group_size, out_dtype=torch.bfloat16,
                    )[0]
                )
            else:
                out_view[li].copy_(
                    dequantize_uint4_experts(
                        gpu_w[sr : sr + 1], gpu_s[sr : sr + 1], gpu_zp[sr : sr + 1],
                        out_dim=out_dim, in_dim=in_dim, group_size=group_size, out_dtype=torch.bfloat16,
                    )[0]
                )
        return out_view

    gw = gpu_w.contiguous() if has_gpu else cold_w.contiguous()
    gs = gpu_s.contiguous() if has_gpu else cold_s.contiguous()
    gzp = gpu_zp.contiguous() if has_gpu else cold_zp.contiguous()
    cw = cold_w.contiguous() if has_cold else gw
    cs = cold_s.contiguous() if has_cold else gs
    czp = cold_zp.contiguous() if has_cold else gzp

    total_groups = m * groups_per_expert
    grid = (triton.cdiv(total_groups, groups_per_block),)
    _dequant_uint4_g32_tiered_kernel[grid](
        gw, gs, gzp, cw, cs, czp,
        is_cold, src_row, out_view,
        groups_per_expert, total_groups,
        GROUPS_PER_BLOCK=groups_per_block,
    )
    return out_view


def build_grouped_gemm_schedule(
    expert_counts: list[int],
    device: torch.device,
    block_m: int = 64,
) -> torch.Tensor | None:
    """Build [3, num_m_tiles] int32 tile schedule (expert_id, m_start, m_end) on device."""
    tile_e: list[int] = []
    tile_m0: list[int] = []
    tile_m1: list[int] = []
    cur = 0
    for e_local, cnt in enumerate(expert_counts):
        if cnt <= 0:
            continue
        end = cur + cnt
        m0 = cur
        while m0 < end:
            m1 = min(m0 + block_m, end)
            tile_e.append(e_local)
            tile_m0.append(m0)
            tile_m1.append(m1)
            m0 = m1
        cur = end
    if not tile_e:
        return None
    return torch.tensor([tile_e, tile_m0, tile_m1], dtype=torch.int32, device=device)


def triton_grouped_gemm_bf16(
    x: torch.Tensor,
    w: torch.Tensor,
    expert_counts: list[int],
    *,
    schedule: torch.Tensor | None = None,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 64,
) -> torch.Tensor:
    """Zero-padding grouped BF16 GEMM (x_e @ w[e].T) compatible with SM 8.0/8.9/9.0 GPUs."""
    n_tok, k_dim = x.shape
    e_chunk, n_dim, k_w = w.shape
    if k_dim != k_w:
        raise ValueError(f"K mismatch: x {tuple(x.shape)} vs w {tuple(w.shape)}")
    if n_tok == 0 or e_chunk == 0:
        return x.new_empty((n_tok, n_dim), dtype=torch.bfloat16)

    if not HAS_TRITON or x.device.type != "cuda":
        splits = torch.split(x.bfloat16(), expert_counts, dim=0)
        outs = [
            tok @ w[idx].bfloat16().transpose(-2, -1)
            for idx, tok in enumerate(splits)
            if tok.shape[0] > 0
        ]
        return torch.cat(outs, dim=0) if outs else x.new_empty((0, n_dim), dtype=torch.bfloat16)

    x_c = x.contiguous().bfloat16()
    w_c = w.contiguous().bfloat16()
    if schedule is None:
        schedule = build_grouped_gemm_schedule(expert_counts, x.device, block_m=block_m)
    if schedule is None:
        return x.new_empty((0, n_dim), dtype=torch.bfloat16)

    num_m_tiles = int(schedule.shape[1])
    out = torch.empty((n_tok, n_dim), dtype=torch.bfloat16, device=x.device)
    grid = (num_m_tiles, triton.cdiv(n_dim, block_n))
    _grouped_gemm_bf16_kernel[grid](
        x_c,
        w_c,
        out,
        schedule[0],
        schedule[1],
        schedule[2],
        n_dim,
        k_dim,
        w_c.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=3,
    )
    return out

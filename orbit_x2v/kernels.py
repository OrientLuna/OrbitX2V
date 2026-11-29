"""High-throughput fused Triton UINT4->BF16 dequantization and Tiered W4A16 Grouped GEMM kernels."""

from __future__ import annotations

import torch
import torch.nn.functional as F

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
    def _build_moe_tile_schedule_kernel(
        counts_ptr,     # int32/int64 [E]
        tile_e_ptr,     # int32 [MAX_TILES]
        tile_m0_ptr,    # int32 [MAX_TILES]
        tile_m1_ptr,    # int32 [MAX_TILES]
        num_tiles_ptr,  # int32 [1]
        E: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Build GPU-side M-tile schedule in one launch with zero CPU-GPU sync."""
        tile_idx = 0
        tok_cur = 0
        for e in range(E):
            cnt = tl.load(counts_ptr + e).to(tl.int32)
            if cnt > 0:
                n_t = (cnt + BLOCK_M - 1) // BLOCK_M
                for t in range(n_t):
                    m0 = tok_cur + t * BLOCK_M
                    m1 = m0 + BLOCK_M
                    if m1 > tok_cur + cnt:
                        m1 = tok_cur + cnt
                    tl.store(tile_e_ptr + tile_idx, e)
                    tl.store(tile_m0_ptr + tile_idx, m0)
                    tl.store(tile_m1_ptr + tile_idx, m1)
                    tile_idx += 1
                tok_cur += cnt
        tl.store(num_tiles_ptr, tile_idx)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_warps=8, num_stages=2),
        ],
        key=["N", "K", "M_BUCKET"],
    )
    @triton.jit
    def _tiered_w4a16_grouped_gemm_kernel(
        x_ptr,          # bf16 [N_tok, K]
        gw_ptr,         # uint8 [E_gpu, N, K//2]
        gs_ptr,         # bf16 [E_gpu, N, G]
        gzp_ptr,        # bf16 [E_gpu, N, G]
        cw_ptr,         # uint8 [E_cold, N, K//2]
        cs_ptr,         # bf16 [E_cold, N, G]
        czp_ptr,        # bf16 [E_cold, N, G]
        is_cold_ptr,    # int32 [E]
        src_row_ptr,    # int32 [E]
        out_ptr,        # bf16 [N_tok, N]
        tile_e_ptr,     # int32 [MAX_TILES]
        tile_m0_ptr,    # int32 [MAX_TILES]
        tile_m1_ptr,    # int32 [MAX_TILES]
        num_tiles_ptr,  # int32 [1]
        N: tl.constexpr,
        K: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        M_BUCKET: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Fused Tier-1/Tier-2 UINT4->BF16 in-register dequant + grouped TensorCore GEMM."""
        num_m_tiles = tl.load(num_tiles_ptr)
        pid = tl.program_id(0)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_m_tiles - first_pid_m, GROUP_M)
        if group_size_m <= 0:
            return
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        if pid_m >= num_m_tiles or pid_n >= num_pid_n:
            return

        e_idx = tl.load(tile_e_ptr + pid_m)
        m_start = tl.load(tile_m0_ptr + pid_m)
        m_end = tl.load(tile_m1_ptr + pid_m)
        is_c = tl.load(is_cold_ptr + e_idx)
        src_r = tl.load(src_row_ptr + e_idx).to(tl.int64)

        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < m_end
        n_mask = offs_n < N

        half_k = K // 2
        row_w_stride = N * half_k
        row_s_stride = N * NUM_GROUPS
        if is_c != 0:
            w_base = cw_ptr + src_r * row_w_stride
            s_base = cs_ptr + src_r * row_s_stride
            zp_base = czp_ptr + src_r * row_s_stride
        else:
            w_base = gw_ptr + src_r * row_w_stride
            s_base = gs_ptr + src_r * row_s_stride
            zp_base = gzp_ptr + src_r * row_s_stride

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        G_PER_STEP: tl.constexpr = BLOCK_K // 32
        PACK_PER_STEP: tl.constexpr = BLOCK_K // 2
        offs_pk = tl.arange(0, PACK_PER_STEP)
        offs_k = tl.arange(0, BLOCK_K)
        offs_g = tl.arange(0, G_PER_STEP)

        for g0 in range(0, NUM_GROUPS, G_PER_STEP):
            k0 = g0 * 32
            a = tl.load(
                x_ptr + offs_m[:, None].to(tl.int64) * K + (k0 + offs_k)[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            sg_offs = offs_n[:, None].to(tl.int64) * NUM_GROUPS + (g0 + offs_g)[None, :]
            s2 = tl.load(s_base + sg_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)[:, :, None]
            zp2 = tl.load(zp_base + sg_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)[:, :, None]

            w_offs = offs_n[:, None].to(tl.int64) * half_k + (g0 * 16 + offs_pk)[None, :]
            packed = (
                tl.load(w_base + w_offs, mask=n_mask[:, None], other=0)
                .to(tl.uint32)
                .reshape((BLOCK_N, G_PER_STEP, 16))
            )
            v_lo = ((packed & 0x0F).to(tl.float32) * s2 + zp2).to(tl.bfloat16)
            v_hi = ((packed >> 4).to(tl.float32) * s2 + zp2).to(tl.bfloat16)
            w_bf16 = tl.interleave(v_lo, v_hi).reshape((BLOCK_N, BLOCK_K))
            acc = tl.dot(a, tl.trans(w_bf16), acc)

        tl.store(
            out_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=m_mask[:, None] & n_mask[None, :],
        )


FUSED_BLOCK_M = 64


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


def build_moe_tile_schedule_gpu(
    counts: torch.Tensor,
    tile_e: torch.Tensor,
    tile_m0: torch.Tensor,
    tile_m1: torch.Tensor,
    num_tiles_t: torch.Tensor,
    *,
    num_experts: int,
    block_m: int = FUSED_BLOCK_M,
) -> None:
    """Populate M-tile schedule buffers directly on GPU without host synchronization."""
    _build_moe_tile_schedule_kernel[(1,)](
        counts,
        tile_e,
        tile_m0,
        tile_m1,
        num_tiles_t,
        E=num_experts,
        BLOCK_M=block_m,
    )


def triton_tiered_w4a16_grouped_gemm(
    x: torch.Tensor,
    gpu_w: torch.Tensor,
    gpu_s: torch.Tensor,
    gpu_zp: torch.Tensor,
    cold_w: torch.Tensor | None,
    cold_s: torch.Tensor | None,
    cold_zp: torch.Tensor | None,
    is_cold: torch.Tensor,
    src_row: torch.Tensor,
    tile_e: torch.Tensor,
    tile_m0: torch.Tensor,
    tile_m1: torch.Tensor,
    num_tiles_t: torch.Tensor,
    max_tiles: int,
    *,
    out_dim: int,
    in_dim: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-copy Tiered W4A16 Grouped GEMM directly reading Tier-1 & Tier-2 UINT4 weights."""
    n_tok = int(x.shape[0])
    if n_tok == 0:
        return x.new_empty((0, out_dim), dtype=torch.bfloat16)
    if out is None or out.shape[0] != n_tok or out.shape[1] != out_dim:
        out_buf = torch.empty((n_tok, out_dim), dtype=torch.bfloat16, device=x.device)
    else:
        out_buf = out

    has_cold = cold_w is not None and cold_w.numel() > 0
    has_gpu = gpu_w.numel() > 0
    gw = gpu_w if has_gpu else cold_w
    gs = gpu_s if has_gpu else cold_s
    gzp = gpu_zp if has_gpu else cold_zp
    cw = cold_w if has_cold else gw
    cs = cold_s if has_cold else gs
    czp = cold_zp if has_cold else gzp

    x_c = x.contiguous() if x.dtype == torch.bfloat16 else x.bfloat16().contiguous()
    # Bucket token count into small / 25f / 73f regimes for autotune specialization
    m_bucket = 0 if n_tok <= 16384 else (1 if n_tok <= 131072 else 2)
    grid = lambda meta: (max_tiles * triton.cdiv(out_dim, meta["BLOCK_N"]),)
    _tiered_w4a16_grouped_gemm_kernel[grid](
        x_c,
        gw, gs, gzp,
        cw, cs, czp,
        is_cold, src_row,
        out_buf,
        tile_e, tile_m0, tile_m1, num_tiles_t,
        N=out_dim,
        K=in_dim,
        NUM_GROUPS=in_dim // 32,
        M_BUCKET=m_bucket,
        BLOCK_M=FUSED_BLOCK_M,
    )
    return out_buf


def triton_tiered_w4a16_moe_ffn(
    x: torch.Tensor,
    counts: torch.Tensor,
    gpu_w: dict[str, torch.Tensor],
    gpu_s: dict[str, torch.Tensor],
    gpu_zp: dict[str, torch.Tensor],
    cold_views: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    is_cold: torch.Tensor,
    src_row: torch.Tensor,
    tile_e: torch.Tensor,
    tile_m0: torch.Tensor,
    tile_m1: torch.Tensor,
    num_tiles_t: torch.Tensor,
    *,
    num_experts: int,
    inter_dim: int,
    hidden_dim: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute full SwiGLU MoE layer in 4 zero-sync GPU launches without BF16 weight buffers."""
    n_tok = int(x.shape[0])
    if n_tok == 0:
        return x.new_empty((0, hidden_dim), dtype=x.dtype)

    max_tiles = (n_tok + FUSED_BLOCK_M - 1) // FUSED_BLOCK_M + num_experts
    build_moe_tile_schedule_gpu(
        counts, tile_e, tile_m0, tile_m1, num_tiles_t,
        num_experts=num_experts, block_m=FUSED_BLOCK_M,
    )

    cw1, cs1, czp1 = cold_views["w1"] if "w1" in cold_views else (None, None, None)
    cw3, cs3, czp3 = cold_views["w3"] if "w3" in cold_views else (None, None, None)
    cw2, cs2, czp2 = cold_views["w2"] if "w2" in cold_views else (None, None, None)

    h1 = triton_tiered_w4a16_grouped_gemm(
        x, gpu_w["w1"], gpu_s["w1"], gpu_zp["w1"], cw1, cs1, czp1,
        is_cold, src_row, tile_e, tile_m0, tile_m1, num_tiles_t, max_tiles,
        out_dim=inter_dim, in_dim=hidden_dim,
    )
    h3 = triton_tiered_w4a16_grouped_gemm(
        x, gpu_w["w3"], gpu_s["w3"], gpu_zp["w3"], cw3, cs3, czp3,
        is_cold, src_row, tile_e, tile_m0, tile_m1, num_tiles_t, max_tiles,
        out_dim=inter_dim, in_dim=hidden_dim,
    )
    F.silu(h1, inplace=True)
    h1.mul_(h3)
    del h3

    return triton_tiered_w4a16_grouped_gemm(
        h1, gpu_w["w2"], gpu_s["w2"], gpu_zp["w2"], cw2, cs2, czp2,
        is_cold, src_row, tile_e, tile_m0, tile_m1, num_tiles_t, max_tiles,
        out_dim=hidden_dim, in_dim=inter_dim, out=out,
    )

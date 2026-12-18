"""General Triton fusion kernels (AdaLN/RMSNorm, QK-RoPE) and sm_89+ SageAttention-FP8."""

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


def _require_triton() -> None:
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for orbit_x2v.fusion_kernels.")


def _check_pow2(val: int, name: str) -> None:
    if val <= 0 or (val & (val - 1)) != 0:
        raise ValueError(f"{name} must be a positive power of 2 for Triton kernel, got {val}")


if HAS_TRITON:
    # -----------------------------------------------------------------------
    # Fused AdaLN / RMSNorm -> BF16 & In-place Residual + Gate * RMSNorm
    # -----------------------------------------------------------------------
    @triton.jit
    def _rmsnorm_adaln_to_bf16_kernel(
        x_ptr,          # [N_rows, D] fp32 or bf16
        nw_ptr,         # [D] fp32/bf16
        scale_ptr,      # [D] fp32 (already 1.0 + scale)
        shift_ptr,      # [D] fp32
        out_ptr,        # [N_rows, D] bf16
        stride_x: tl.int64,
        stride_out: tl.int64,
        eps: tl.constexpr,
        D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, D)
        x = tl.load(x_ptr + row * stride_x + offs).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        nw = tl.load(nw_ptr + offs).to(tl.float32)
        sc = tl.load(scale_ptr + offs).to(tl.float32)
        sh = tl.load(shift_ptr + offs).to(tl.float32)
        # Match LingBotVideoRMSNorm bf16 cast boundary before AdaLN modulation
        y = ((x * inv_rms) * nw).to(tl.bfloat16).to(tl.float32) * sc + sh
        tl.store(out_ptr + row * stride_out + offs, y.to(tl.bfloat16))

    @triton.jit
    def _residual_gate_rmsnorm_kernel(
        x_ptr,          # [N_rows, D] fp32 or bf16
        branch_ptr,     # [N_rows, D] bf16/fp32
        nw_ptr,         # [D] fp32/bf16
        gate_ptr,       # [D] fp32 (already tanh(gate))
        out_ptr,        # [N_rows, D] same dtype as x_ptr
        stride_x: tl.int64,
        stride_b: tl.int64,
        stride_out: tl.int64,
        eps: tl.constexpr,
        D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, D)
        b = tl.load(branch_ptr + row * stride_b + offs).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(b * b, axis=0) / D + eps)
        nw = tl.load(nw_ptr + offs).to(tl.float32)
        normed = ((b * inv_rms) * nw).to(tl.bfloat16).to(tl.float32)
        gate = tl.load(gate_ptr + offs).to(tl.float32)
        x = tl.load(x_ptr + row * stride_x + offs).to(tl.float32)
        tl.store(out_ptr + row * stride_out + offs, (x + gate * normed).to(out_ptr.dtype.element_ty))

    # -----------------------------------------------------------------------
    # In-place Fused QK-RMSNorm + Complex RoPE
    # -----------------------------------------------------------------------
    @triton.jit
    def _rmsnorm_rope_inplace_kernel(
        x_ptr,          # [N_tok, H, D] bf16
        nw_ptr,         # [D] fp32/bf16
        freqs_ptr,      # [N_tok, HALF_D, 2] fp32
        stride_tok: tl.int64,
        stride_h: tl.int64,
        stride_f_tok: tl.int64,
        eps: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        offs_h = tl.arange(0, HALF_D)
        base_x = x_ptr + tok * stride_tok + head * stride_h
        base_f = freqs_ptr + tok * stride_f_tok

        xe = tl.load(base_x + 2 * offs_h).to(tl.float32)
        xo = tl.load(base_x + 2 * offs_h + 1).to(tl.float32)
        mean_sq = (tl.sum(xe * xe, axis=0) + tl.sum(xo * xo, axis=0)) / D
        inv_rms = tl.rsqrt(mean_sq + eps)

        nwe = tl.load(nw_ptr + 2 * offs_h).to(tl.float32)
        nwo = tl.load(nw_ptr + 2 * offs_h + 1).to(tl.float32)
        re = (xe * inv_rms * nwe).to(tl.bfloat16).to(tl.float32)
        im = (xo * inv_rms * nwo).to(tl.bfloat16).to(tl.float32)

        c = tl.load(base_f + 2 * offs_h).to(tl.float32)
        s = tl.load(base_f + 2 * offs_h + 1).to(tl.float32)
        oe = (re * c - im * s).to(tl.bfloat16)
        oo = (re * s + im * c).to(tl.bfloat16)

        tl.store(base_x + 2 * offs_h, oe)
        tl.store(base_x + 2 * offs_h + 1, oo)

    # -----------------------------------------------------------------------
    # sm_89+ Triton SageAttention-FP8 Full (Smooth-K + Smooth-V + FP8 QK/PV)
    # -----------------------------------------------------------------------
    @triton.jit
    def _quant_bshd_to_bhsd_fp8_blk64_kernel(
        src_ptr,        # [B, S, H, D] bf16 (may be strided along B, S, H; D stride == 1)
        mean_ptr,       # [B, H, D] fp32 (used when SUB_MEAN=True)
        dst_ptr,        # [B, H, S_pad, D] fp8e4nv
        scale_ptr,      # [B, H, N_BLK] fp32
        S: tl.int32,
        S_pad: tl.int32,
        stride_b: tl.int64,
        stride_s: tl.int64,
        stride_h: tl.int64,
        H: tl.constexpr,
        D: tl.constexpr,
        SCALE_MULT: tl.constexpr,
        SUB_MEAN: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh % H

        offs_s = blk * 64 + tl.arange(0, 64)
        offs_d = tl.arange(0, D)
        s_mask = offs_s < S

        src_offs = b * stride_b + offs_s[:, None] * stride_s + h * stride_h + offs_d[None, :]
        x = tl.load(src_ptr + src_offs, mask=s_mask[:, None], other=0.0).to(tl.float32)
        if SUB_MEAN:
            mu = tl.load(mean_ptr + bh * D + offs_d).to(tl.float32)
            x = tl.where(s_mask[:, None], x - mu[None, :], 0.0)

        amax = tl.max(tl.abs(x))
        sc = tl.maximum(amax, 1.0e-12) / 448.0
        q = tl.where(s_mask[:, None], x / sc, 0.0).to(tl.float8e4nv)

        dst_offs = (bh * S_pad + offs_s[:, None]) * D + offs_d[None, :]
        tl.store(dst_ptr + dst_offs, q)
        n_blk = S_pad // 64
        tl.store(scale_ptr + bh * n_blk + blk, sc * SCALE_MULT)

    @triton.jit
    def _quant_v_per_channel_fp8_kernel(
        v_ptr,          # [B, S, H, D] bf16 (may be strided along B, S, H; D stride == 1)
        v_mean_ptr,     # [B, H, D] fp32
        v_fp8_ptr,      # [B, H, S_pad, D] fp8e4nv
        v_scale_ptr,    # [B, H, D] fp32
        S: tl.int32,
        S_pad: tl.int32,
        stride_b: tl.int64,
        stride_s: tl.int64,
        stride_h: tl.int64,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_S: tl.constexpr = 128,
    ):
        bh = tl.program_id(0).to(tl.int64)
        b = bh // H
        h = bh % H
        offs_d = tl.arange(0, D)
        mu = tl.load(v_mean_ptr + bh * D + offs_d).to(tl.float32)

        amax = tl.zeros((D,), dtype=tl.float32)
        for s0 in range(0, S, BLOCK_S):
            offs_s = s0 + tl.arange(0, BLOCK_S)
            s_mask = offs_s < S
            src_offs = b * stride_b + offs_s[:, None] * stride_s + h * stride_h + offs_d[None, :]
            x = tl.load(v_ptr + src_offs, mask=s_mask[:, None], other=0.0).to(tl.float32)
            x = tl.where(s_mask[:, None], x - mu[None, :], 0.0)
            amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))

        v_sc = tl.maximum(amax, 1.0e-12) / 448.0
        tl.store(v_scale_ptr + bh * D + offs_d, v_sc)

        for s0 in range(0, S_pad, BLOCK_S):
            offs_s = s0 + tl.arange(0, BLOCK_S)
            s_mask = offs_s < S
            src_offs = b * stride_b + offs_s[:, None] * stride_s + h * stride_h + offs_d[None, :]
            x = tl.load(v_ptr + src_offs, mask=s_mask[:, None], other=0.0).to(tl.float32)
            x = tl.where(s_mask[:, None], (x - mu[None, :]) / v_sc[None, :], 0.0)
            q = x.to(tl.float8e4nv)
            dst_offs = (bh * S_pad + offs_s[:, None]) * D + offs_d[None, :]
            tl.store(v_fp8_ptr + dst_offs, q)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        ],
        key=["S_bucket", "D"],
    )
    @triton.jit
    def _sage_fp8_full_fwd_kernel(
        q_ptr,          # [B, H, S_pad, D] fp8e4nv
        qs_ptr,         # [B, H, N_BLK] fp32 (pre-multiplied by sm_scale * log2e)
        k_ptr,          # [B, H, S_pad, D] fp8e4nv
        ks_ptr,         # [B, H, N_BLK] fp32
        v_ptr,          # [B, H, S_pad, D] fp8e4nv
        vs_ptr,         # [B, H, D] fp32
        vmean_ptr,      # [B, H, D] fp32
        out_ptr,        # [B, S, H, D] bf16
        S: tl.int32,
        S_pad: tl.int32,
        S_bucket: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        m_blk = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh % H

        offs_m = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)

        n_blk_64 = S_pad // 64
        q_base = q_ptr + bh * S_pad * D
        k_base = k_ptr + bh * S_pad * D
        v_base = v_ptr + bh * S_pad * D
        qs_base = qs_ptr + bh * n_blk_64
        ks_base = ks_ptr + bh * n_blk_64

        q = tl.load(q_base + offs_m[:, None] * D + offs_d[None, :])
        q_sc = tl.load(qs_base + (offs_m // 64))[:, None]

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        full_n = (S // BLOCK_N) * BLOCK_N
        for start_n in range(0, full_n, BLOCK_N):
            k_t = tl.load(k_base + (start_n + offs_n)[None, :] * D + offs_d[:, None])
            k_sc = tl.load(ks_base + (start_n // 64))
            qk = tl.dot(q, k_t, out_dtype=tl.float32) * (q_sc * k_sc)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            acc = acc * alpha[:, None]
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_ij
            p_fp8 = (p * 448.0).to(tl.float8e4nv)
            v_tile = tl.load(v_base + (start_n + offs_n)[:, None] * D + offs_d[None, :])
            acc = tl.dot(p_fp8, v_tile, acc)

        if full_n < S:
            k_t = tl.load(k_base + (full_n + offs_n)[None, :] * D + offs_d[:, None])
            k_sc = tl.load(ks_base + (full_n // 64))
            qk = tl.dot(q, k_t, out_dtype=tl.float32) * (q_sc * k_sc)
            qk = tl.where((full_n + offs_n)[None, :] < S, qk, -1.0e9)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            acc = acc * alpha[:, None]
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_ij
            p_fp8 = (p * 448.0).to(tl.float8e4nv)
            v_tile = tl.load(v_base + (full_n + offs_n)[:, None] * D + offs_d[None, :])
            acc = tl.dot(p_fp8, v_tile, acc)

        v_sc = tl.load(vs_ptr + bh * D + offs_d).to(tl.float32)
        v_mu = tl.load(vmean_ptr + bh * D + offs_d).to(tl.float32)
        out = ((acc / (l_i[:, None] * 448.0)) * v_sc[None, :] + v_mu[None, :]).to(tl.bfloat16)
        m_mask = offs_m < S
        out_offs = ((b * S + offs_m[:, None]) * H + h) * D + offs_d[None, :]
        tl.store(out_ptr + out_offs, out, mask=m_mask[:, None])

    @triton.jit
    def _block_sparse_bf16_fwd_kernel(
        q_ptr,          # [B, H, S, D] bf16
        k_ptr,          # [B, H, S, D] bf16
        v_ptr,          # [B, H, S, D] bf16
        blk_idx_ptr,    # [B*H, M_BLK, K_TOP] int32
        out_ptr,        # [B, S, H, D] bf16
        S: tl.int32,
        sm_scale_log2e: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        K_TOP: tl.constexpr,
        BLOCK_M: tl.constexpr = 64,
        BLOCK_N: tl.constexpr = 64,
    ):
        m_blk = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh % H

        offs_m = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)

        q_base = q_ptr + bh * S * D
        k_base = k_ptr + bh * S * D
        v_base = v_ptr + bh * S * D

        m_mask = offs_m < S
        q = tl.load(q_base + offs_m[:, None] * D + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        idx_base = blk_idx_ptr + (bh * tl.num_programs(0) + m_blk) * K_TOP
        for k_pos in range(K_TOP):
            n_blk = tl.load(idx_base + k_pos).to(tl.int64)
            if n_blk >= 0:
                start_n = n_blk * BLOCK_N
                n_offs = start_n + offs_n
                n_mask = n_offs < S
                k_t = tl.load(k_base + n_offs[None, :] * D + offs_d[:, None], mask=n_mask[None, :], other=0.0)
                qk = tl.dot(q, k_t, out_dtype=tl.float32) * sm_scale_log2e
                qk = tl.where(n_mask[None, :], qk, -1.0e9)
                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                p = tl.math.exp2(qk - m_ij[:, None])
                alpha = tl.math.exp2(m_i - m_ij)
                acc = acc * alpha[:, None]
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = m_ij
                v_tile = tl.load(v_base + n_offs[:, None] * D + offs_d[None, :], mask=n_mask[:, None], other=0.0)
                acc = tl.dot(p.to(tl.bfloat16), v_tile, acc)

        out = (acc / tl.maximum(l_i[:, None], 1.0e-9)).to(tl.bfloat16)
        out_offs = ((b * S + offs_m[:, None]) * H + h) * D + offs_d[None, :]
        tl.store(out_ptr + out_offs, out, mask=m_mask[:, None])


def triton_rmsnorm_adaln_to_bf16(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    scale_1d: torch.Tensor,
    shift_1d: torch.Tensor,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused RMSNorm + AdaLN scale/shift cast to BF16 without materializing [N_rows, D] FP32 buffers."""
    _require_triton()
    d = int(x.shape[-1])
    _check_pow2(d, "hidden_dim")
    n_rows = int(x.numel() // d)
    if n_rows == 0:
        return torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    x2 = x.contiguous().reshape(n_rows, d)
    if out is None or out.shape != x.shape or out.dtype != torch.bfloat16 or not out.is_contiguous():
        out_buf = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    else:
        out_buf = out
    o2 = out_buf.reshape(n_rows, d)
    _rmsnorm_adaln_to_bf16_kernel[(n_rows,)](
        x2,
        norm_w.reshape(-1).contiguous(),
        scale_1d.reshape(-1).contiguous(),
        shift_1d.reshape(-1).contiguous(),
        o2,
        x2.stride(0),
        o2.stride(0),
        eps=eps,
        D=d,
        num_warps=8,
    )
    return out_buf


def triton_residual_gate_rmsnorm_(
    x_residual: torch.Tensor,
    branch_out: torch.Tensor,
    norm_w: torch.Tensor,
    gate_1d: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """In-place `x_residual += gate * RMSNorm(branch_out)` in FP32/BF16."""
    _require_triton()
    d = int(x_residual.shape[-1])
    _check_pow2(d, "hidden_dim")
    n_rows = int(x_residual.numel() // d)
    if n_rows == 0:
        return x_residual
    if not x_residual.is_contiguous():
        raise ValueError("x_residual must be contiguous for in-place update")
    x2 = x_residual.reshape(n_rows, d)
    b2 = branch_out.contiguous().reshape(n_rows, d)
    _residual_gate_rmsnorm_kernel[(n_rows,)](
        x2,
        b2,
        norm_w.reshape(-1).contiguous(),
        gate_1d.reshape(-1).contiguous(),
        x2,
        x2.stride(0),
        b2.stride(0),
        x2.stride(0),
        eps=eps,
        D=d,
        num_warps=8,
    )
    return x_residual


def triton_rmsnorm_rope_inplace(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    freqs_cis_real: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """In-place RMSNorm(dim=-1) + complex RoPE for `(B, S, H, D)` contiguous BF16 tensors."""
    _require_triton()
    b, s, h, d = (int(v) for v in x.shape)
    _check_pow2(d, "head_dim")
    half_d = d // 2
    n_tok = b * s
    if n_tok == 0:
        return x
    if not x.is_contiguous():
        raise ValueError("x must be contiguous for in-place QK-RoPE update")
    x_v = x.reshape(n_tok, h, d)
    f_v = freqs_cis_real.contiguous().reshape(n_tok, half_d, 2)
    _rmsnorm_rope_inplace_kernel[(n_tok, h)](
        x_v,
        norm_w.reshape(-1).contiguous(),
        f_v,
        x_v.stride(0),
        x_v.stride(1),
        f_v.stride(0),
        eps=eps,
        D=d,
        HALF_D=half_d,
        num_warps=4,
    )
    return x


def triton_sage_fp8_full_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """sm_89+ SageAttention-FP8 Full: Smooth-K + Smooth-V, FP8 QK^T & FP8 PV for `(B, S, H, D)` BF16 (strided-safe)."""
    _require_triton()
    b, s, h, d = (int(v) for v in q.shape)
    _check_pow2(d, "head_dim")
    if s == 0:
        return torch.empty_like(q)
    # Only enforce innermost dim contiguous; strided split-QKV views avoid 3 extra copies & 2x VRAM.
    q_s = q if q.stride(-1) == 1 else q.contiguous()
    k_s = k if k.stride(-1) == 1 else k.contiguous()
    v_s = v if v.stride(-1) == 1 else v.contiguous()

    s_pad = ((s + 127) // 128) * 128
    n_blk_64 = s_pad // 64
    sm_scale_log2e = float((d**-0.5) * 1.4426950408889634)

    k_mean = k_s.mean(dim=1, dtype=torch.float32).contiguous()
    v_mean = v_s.mean(dim=1, dtype=torch.float32).contiguous()

    q_fp8 = torch.empty((b, h, s_pad, d), dtype=torch.float8_e4m3fn, device=q.device)
    k_fp8 = torch.empty((b, h, s_pad, d), dtype=torch.float8_e4m3fn, device=q.device)
    v_fp8 = torch.empty((b, h, s_pad, d), dtype=torch.float8_e4m3fn, device=q.device)
    q_sc = torch.empty((b, h, n_blk_64), dtype=torch.float32, device=q.device)
    k_sc = torch.empty((b, h, n_blk_64), dtype=torch.float32, device=q.device)
    v_sc = torch.empty((b, h, d), dtype=torch.float32, device=q.device)

    _quant_bshd_to_bhsd_fp8_blk64_kernel[(b * h, n_blk_64)](
        q_s, k_mean, q_fp8, q_sc, s, s_pad,
        q_s.stride(0), q_s.stride(1), q_s.stride(2),
        H=h, D=d, SCALE_MULT=sm_scale_log2e, SUB_MEAN=False, num_warps=4,
    )
    _quant_bshd_to_bhsd_fp8_blk64_kernel[(b * h, n_blk_64)](
        k_s, k_mean, k_fp8, k_sc, s, s_pad,
        k_s.stride(0), k_s.stride(1), k_s.stride(2),
        H=h, D=d, SCALE_MULT=1.0, SUB_MEAN=True, num_warps=4,
    )
    _quant_v_per_channel_fp8_kernel[(b * h,)](
        v_s, v_mean, v_fp8, v_sc, s, s_pad,
        v_s.stride(0), v_s.stride(1), v_s.stride(2),
        H=h, D=d, num_warps=4,
    )

    out = torch.empty((b, s, h, d), dtype=q.dtype, device=q.device)
    s_bucket = 0 if s <= 4096 else (1 if s <= 32768 else (2 if s <= 98304 else 3))
    grid = lambda meta: (triton.cdiv(s, meta["BLOCK_M"]), b * h)
    _sage_fp8_full_fwd_kernel[grid](
        q_fp8, q_sc, k_fp8, k_sc, v_fp8, v_sc, v_mean, out, s, s_pad, S_bucket=s_bucket, H=h, D=d,
    )
    return out


def triton_block_sparse_bf16_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    keep_ratio: float = 0.5,
    block_m: int = 64,
    block_n: int = 64,
) -> torch.Tensor:
    """Block-mean top-k sparse BF16 attention kernel for `(B, S, H, D)` tensors."""
    import torch.nn.functional as F

    b, s, h, d = (int(x) for x in q.shape)
    _check_pow2(d, "head_dim")
    if not (0.0 < float(keep_ratio) <= 1.0):
        raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
    bm = int(block_m)
    bn = int(block_n)
    _check_pow2(bm, "block_m")
    _check_pow2(bn, "block_n")
    if s == 0:
        return torch.empty_like(q)
    _require_triton()
    m_blks = (s + bm - 1) // bm
    n_blks = (s + bn - 1) // bn
    k_top = max(1, min(n_blks, int(round(n_blks * float(keep_ratio)))))

    qb = q.transpose(1, 2).contiguous()
    kb = k.transpose(1, 2).contiguous()
    vb = v.transpose(1, 2).contiguous()

    q_pad = m_blks * bm - s
    k_pad = n_blks * bn - s
    qm_sum = (F.pad(qb, (0, 0, 0, q_pad)) if q_pad else qb).view(b * h, m_blks, bm, d).sum(dim=2)
    km_sum = (F.pad(kb, (0, 0, 0, k_pad)) if k_pad else kb).view(b * h, n_blks, bn, d).sum(dim=2)
    q_cnt = torch.full((m_blks,), float(bm), device=q.device, dtype=qm_sum.dtype)
    k_cnt = torch.full((n_blks,), float(bn), device=q.device, dtype=km_sum.dtype)
    if q_pad:
        q_cnt[-1] = float(bm - q_pad)
    if k_pad:
        k_cnt[-1] = float(bn - k_pad)
    qm = qm_sum / q_cnt[None, :, None]
    km = km_sum / k_cnt[None, :, None]
    scores = torch.bmm(qm, km.transpose(1, 2))
    topk_idx = torch.topk(scores, k=k_top, dim=-1).indices.to(torch.int32).contiguous()

    out = torch.empty((b, s, h, d), dtype=q.dtype, device=q.device)
    sm_scale_log2e = float((d**-0.5) * 1.4426950408889634)
    _block_sparse_bf16_fwd_kernel[(m_blks, b * h)](
        qb,
        kb,
        vb,
        topk_idx,
        out,
        s,
        sm_scale_log2e=sm_scale_log2e,
        H=h,
        D=d,
        K_TOP=k_top,
        BLOCK_M=bm,
        BLOCK_N=bn,
        num_warps=4,
        num_stages=2,
    )
    return out

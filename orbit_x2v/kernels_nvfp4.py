"""Fused Tiered NVFP4-A16 Triton kernels and lossless layout converters for Multi-Head Latent MoE."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


NVFP4_BLOCK = 16
MXFP8_BLOCK = 32
_MXFP8_E4M3_MAX = 448.0


@dataclass(frozen=True)
class QuantizationPolicy:
    """Decoupled storage weight format, activation format, and accumulation policy."""

    weight_format: Literal["nvfp4", "bf16"] = "nvfp4"
    activation_format: Literal["nvfp4", "mxfp8", "bf16"] = "nvfp4"
    accumulation_dtype: Literal["fp32", "bf16"] = "fp32"


def quantize_mxfp8_e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize ``x[..., K]`` into OCP MXFP8 E4M3 with shared per-32 E8M0 block exponents."""
    orig_prefix = tuple(x.shape[:-1])
    orig_k = int(x.shape[-1])
    if orig_k <= 0:
        raise ValueError(f"Expected non-empty last dimension for MXFP8, got shape {tuple(x.shape)}")

    pad_k = ((orig_k + MXFP8_BLOCK - 1) // MXFP8_BLOCK) * MXFP8_BLOCK
    x_f32 = x.detach().to(torch.float32)
    if pad_k != orig_k:
        x_f32 = torch.nn.functional.pad(x_f32, (0, pad_k - orig_k), mode="constant", value=0.0)

    n_blk = pad_k // MXFP8_BLOCK
    x_blk = x_f32.reshape(*orig_prefix, n_blk, MXFP8_BLOCK)
    amax = x_blk.abs().amax(dim=-1, keepdim=True)
    is_zero = amax <= 0.0
    ratio = torch.clamp(amax / _MXFP8_E4M3_MAX, min=2.0**-126)
    exp = torch.ceil(torch.log2(ratio)).clamp(-127.0, 127.0)
    scale = torch.where(is_zero, torch.ones_like(exp), torch.pow(2.0, exp))
    e8m0_code = torch.where(
        is_zero.squeeze(-1),
        torch.zeros(amax.shape[:-1], dtype=torch.uint8, device=x.device),
        (exp.squeeze(-1).to(torch.int32) + 127).to(torch.uint8),
    )

    scaled = torch.where(is_zero, torch.zeros_like(x_blk), x_blk / scale).clamp(-_MXFP8_E4M3_MAX, _MXFP8_E4M3_MAX)
    if hasattr(torch, "float8_e4m3fn"):
        q_e4m3 = scaled.to(torch.float8_e4m3fn)
    else:
        q_e4m3 = scaled.to(torch.float16)
    return q_e4m3.reshape(*orig_prefix, pad_k), e8m0_code, orig_k


def dequantize_mxfp8_e4m3(
    q_e4m3: torch.Tensor,
    scale_e8m0: torch.Tensor,
    orig_k: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize OCP MXFP8 E4M3 codes and E8M0 block exponents back to ``dtype``."""
    prefix = tuple(q_e4m3.shape[:-1])
    pad_k = int(q_e4m3.shape[-1])
    n_blk = pad_k // MXFP8_BLOCK
    exp = scale_e8m0.to(torch.float32) - 127.0
    scale = torch.where(scale_e8m0 == 0, torch.zeros_like(exp), torch.pow(2.0, exp)).unsqueeze(-1)
    vals = q_e4m3.reshape(*prefix, n_blk, MXFP8_BLOCK).to(torch.float32) * scale
    out = vals.reshape(*prefix, pad_k)[..., :orig_k]
    return out.to(dtype=dtype)


def supports_blackwell_nvfp4a8(device: torch.device | str | int | None = None) -> bool:
    """Return True only when native hardware NVFP4xMXFP8 TensorCore layout is present."""
    if not supports_blackwell_nvfp4(device):
        return False
    try:
        import comfy_kitchen
        import comfy_kitchen.tensor as ck_tensor

        return hasattr(ck_tensor, "TensorCoreNVFP4A8Layout") or hasattr(comfy_kitchen, "nvfp4a8_mm")
    except Exception:
        return False


def unswizzle_block_scales(b: torch.Tensor, rows: int, cols_div16: int) -> torch.Tensor:
    """Invert cuBLAS tiled order ``[..., roundup(R,128), roundup(C,4)]`` -> ``[..., R, C]``."""
    *lead, pr, pc = b.shape
    exp_pr = ((rows + 127) // 128) * 128
    exp_pc = ((cols_div16 + 3) // 4) * 4
    if (pr, pc) != (exp_pr, exp_pc):
        raise ValueError(f"Expected tiled shape {(exp_pr, exp_pc)} for {(rows, cols_div16)}, got {(pr, pc)}")
    t = b.reshape(-1, pr // 128, pc // 4, 32, 4, 4)
    return t.permute(0, 1, 4, 3, 2, 5).reshape(*lead, pr, pc)[..., :rows, :cols_div16].contiguous()


def unswizzle_nvfp4_to_device_layout(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    *,
    chunk_experts: int = 256,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Losslessly convert Comfy/colinb83 NVFP4 file layout to Triton device layout.

    File layout:
      - ``weight``:       ``uint8 [E, N, K // 2]`` (high nibble = element ``2i``, low = ``2i+1``)
      - ``weight_scale``: ``F8_E4M3 [E, roundup(N,128), roundup(K//16,4)]`` (cuBLAS tiled)
      - ``weight_scale_2``: ``float32 [E]``

    Device layout:
      - ``codes_t``:  ``uint8 [E, K, N // 2]`` (high nibble = element ``2j``, low = ``2j+1`` along N)
      - ``bscale_t``: ``uint8 [E, K // 16, N]`` (raw E4M3 codes, unswizzled)
      - ``scale``:    ``float32 [E]``
    """
    n_exp, out_dim, half_in = weight.shape
    in_dim = half_in * 2
    if in_dim % NVFP4_BLOCK != 0 or out_dim % 2 != 0:
        raise ValueError(f"Invalid NVFP4 expert shape {tuple(weight.shape)}")

    target_dev = torch.device(device) if device is not None else weight.device
    codes_out = torch.empty((n_exp, in_dim, out_dim // 2), dtype=torch.uint8, device=target_dev)
    bscale_out = torch.empty((n_exp, in_dim // NVFP4_BLOCK, out_dim), dtype=torch.uint8, device=target_dev)
    scale_out = weight_scale_2.to(device=target_dev, dtype=torch.float32).reshape(n_exp).contiguous()

    step = max(1, int(chunk_experts))
    bs_raw = weight_scale.view(torch.uint8) if weight_scale.dtype != torch.uint8 else weight_scale
    use_non_blocking = target_dev.type == "cuda"

    for e0 in range(0, n_exp, step):
        e1 = min(n_exp, e0 + step)
        w_c = weight[e0:e1].to(target_dev, non_blocking=use_non_blocking)
        bs_c = bs_raw[e0:e1].to(target_dev, non_blocking=use_non_blocking)

        # Zero-unpack 2x2 nibble transpose:
        # file [g, N, K//2] (2k in hi, 2k+1 in lo) -> device [g, K, N//2] (2n in hi, 2n+1 in lo)
        w_even_n = w_c[:, 0::2, :]
        w_odd_n = w_c[:, 1::2, :]
        codes_out[e0:e1, 0::2, :].copy_(((w_even_n & 0xF0) | (w_odd_n >> 4)).transpose(1, 2))
        codes_out[e0:e1, 1::2, :].copy_((((w_even_n & 0x0F) << 4) | (w_odd_n & 0x0F)).transpose(1, 2))

        bs_unswizzled = unswizzle_block_scales(bs_c, out_dim, in_dim // NVFP4_BLOCK)
        bscale_out[e0:e1].copy_(bs_unswizzled.transpose(1, 2))

    return codes_out, bscale_out, scale_out


if HAS_TRITON:
    _SWIGLU7_ALPHA = tl.constexpr(1.702)
    _SWIGLU7_LIMIT = tl.constexpr(7.0)
    _SWIGLU7_BIAS = tl.constexpr(1.0)

    @triton.jit
    def _e2m1_decode(c):
        e = (c >> 1) & 3
        m = (c & 1).to(tl.float32)
        v = tl.where(e == 0, 0.5 * m, (1.0 + 0.5 * m) * (1 << e).to(tl.float32) * 0.5)
        return tl.where((c & 8) != 0, -v, v)

    @triton.jit
    def _swiglu7_fwd(gate, up, out_dtype: tl.constexpr):
        gate_clamped = tl.minimum(gate, _SWIGLU7_LIMIT)
        up_clamped = tl.maximum(tl.minimum(up, _SWIGLU7_LIMIT), -_SWIGLU7_LIMIT)
        sig = tl.sigmoid(_SWIGLU7_ALPHA * gate_clamped)
        swish = gate_clamped * sig
        return (swish * (up_clamped + _SWIGLU7_BIAS)).to(out_dtype)

    @triton.jit
    def _binary_search_expert_id(
        cu_expert_tile_counts_ptr,
        tile_id,
        NUM_EXPERTS: tl.constexpr,
        LOG2_NUM_EXPERTS: tl.constexpr,
    ):
        lo = 0
        hi = NUM_EXPERTS
        for _ in tl.static_range(0, LOG2_NUM_EXPERTS + 1):
            mid = (lo + hi + 1) // 2
            below = tl.load(cu_expert_tile_counts_ptr + mid) <= tile_id
            lo = tl.where(below, mid, lo)
            hi = tl.where(below, hi, mid - 1)
        return lo

    @triton.jit
    def _dequant_nvfp4_tile(
        q_ptr,
        bs_ptr,
        exp_scale,
        row_base,
        col_half_offs,
        stride_q_k,
        stride_bs_bk,
        BLOCK_K: tl.constexpr,
        HALF_N: tl.constexpr,
    ):
        """Load and decode a [BLOCK_K, 2*HALF_N] BF16 weight tile from packed NVFP4."""
        k_offs = row_base + tl.arange(0, BLOCK_K)
        q_ptrs = q_ptr + k_offs[:, None] * stride_q_k + col_half_offs[None, :]
        q_packed = tl.load(q_ptrs).to(tl.int32)

        bk_offs = (row_base // 16) + tl.arange(0, BLOCK_K // 16)
        bs_row_ptrs = bs_ptr + bk_offs[:, None] * stride_bs_bk
        n_even = 2 * col_half_offs[None, :]
        s_hi = tl.load(bs_row_ptrs + n_even).to(tl.float32) * exp_scale
        s_lo = tl.load(bs_row_ptrs + n_even + 1).to(tl.float32) * exp_scale

        s_hi_k = tl.broadcast_to(s_hi[:, None, :], [BLOCK_K // 16, 16, HALF_N]).reshape(BLOCK_K, HALF_N)
        s_lo_k = tl.broadcast_to(s_lo[:, None, :], [BLOCK_K // 16, 16, HALF_N]).reshape(BLOCK_K, HALF_N)

        v_hi = (_e2m1_decode(q_packed >> 4) * s_hi_k).to(tl.bfloat16)
        v_lo = (_e2m1_decode(q_packed & 15) * s_lo_k).to(tl.bfloat16)
        return tl.interleave(v_hi, v_lo)

    @triton.jit
    def _tiered_nvfp4_mh_moe_fwd_kernel(
        x_ptr,
        gpu_wg_q_ptr, gpu_wg_bs_ptr, gpu_wg_s_ptr,
        gpu_wu_q_ptr, gpu_wu_bs_ptr, gpu_wu_s_ptr,
        gpu_wd_q_ptr, gpu_wd_bs_ptr, gpu_wd_s_ptr,
        cold_wg_q_ptr, cold_wg_bs_ptr, cold_wg_s_ptr,
        cold_wu_q_ptr, cold_wu_bs_ptr, cold_wu_s_ptr,
        cold_wd_q_ptr, cold_wd_bs_ptr, cold_wd_s_ptr,
        is_cold_ptr,
        src_row_ptr,
        y_ptr,
        gather_ids_ptr,
        probs_ptr,
        expert_offsets_ptr,
        cu_expert_tile_counts_ptr,
        stride_x_s,
        stride_x_h,
        stride_x_dh,
        stride_wg_e,
        stride_wg_k,
        stride_wg_bs_e,
        stride_wg_bs_bk,
        stride_wu_e,
        stride_wu_k,
        stride_wu_bs_e,
        stride_wu_bs_bk,
        stride_wd_e,
        stride_wd_k,
        stride_wd_bs_e,
        stride_wd_bs_bk,
        stride_y_s,
        stride_y_h,
        stride_y_dh,
        D_HEAD: tl.constexpr,
        D_EXPERT: tl.constexpr,
        NUM_HEADS: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        LOG2_NUM_EXPERTS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_DH: tl.constexpr,
        BLOCK_DE: tl.constexpr,
        DETERMINISTIC: tl.constexpr = False,
    ):
        tile_id = tl.program_id(0)
        total_tiles = tl.load(cu_expert_tile_counts_ptr + NUM_EXPERTS)
        if tile_id >= total_tiles:
            return

        expert_id = _binary_search_expert_id(
            cu_expert_tile_counts_ptr, tile_id, NUM_EXPERTS, LOG2_NUM_EXPERTS
        )
        head_id = expert_id // (NUM_EXPERTS // NUM_HEADS)

        is_c = tl.load(is_cold_ptr + expert_id)
        sr = tl.load(src_row_ptr + expert_id).to(tl.int64)

        if is_c != 0:
            wg_q_ptr = cold_wg_q_ptr + sr * stride_wg_e
            wg_bs_ptr = cold_wg_bs_ptr + sr * stride_wg_bs_e
            wg_s = tl.load(cold_wg_s_ptr + sr)
            wu_q_ptr = cold_wu_q_ptr + sr * stride_wu_e
            wu_bs_ptr = cold_wu_bs_ptr + sr * stride_wu_bs_e
            wu_s = tl.load(cold_wu_s_ptr + sr)
            wd_q_ptr = cold_wd_q_ptr + sr * stride_wd_e
            wd_bs_ptr = cold_wd_bs_ptr + sr * stride_wd_bs_e
            wd_s = tl.load(cold_wd_s_ptr + sr)
        else:
            wg_q_ptr = gpu_wg_q_ptr + sr * stride_wg_e
            wg_bs_ptr = gpu_wg_bs_ptr + sr * stride_wg_bs_e
            wg_s = tl.load(gpu_wg_s_ptr + sr)
            wu_q_ptr = gpu_wu_q_ptr + sr * stride_wu_e
            wu_bs_ptr = gpu_wu_bs_ptr + sr * stride_wu_bs_e
            wu_s = tl.load(gpu_wu_s_ptr + sr)
            wd_q_ptr = gpu_wd_q_ptr + sr * stride_wd_e
            wd_bs_ptr = gpu_wd_bs_ptr + sr * stride_wd_bs_e
            wd_s = tl.load(gpu_wd_s_ptr + sr)

        tile_in_expert = tile_id - tl.load(cu_expert_tile_counts_ptr + expert_id)
        token_start = tl.load(expert_offsets_ptr + expert_id) + tile_in_expert * BLOCK_T
        expert_end = tl.load(expert_offsets_ptr + expert_id + 1)
        n = tl.minimum(token_start + BLOCK_T, expert_end) - token_start

        block_dh_offs = tl.arange(0, BLOCK_DH)
        block_de_half_offs = tl.arange(0, BLOCK_DE // 2)
        dh_half_offs = tl.arange(0, D_HEAD // 2)
        dh_offs = tl.arange(0, D_HEAD)
        block_t_offs = tl.arange(0, BLOCK_T)

        block_token_offs = token_start + block_t_offs
        block_token_mask = block_t_offs < n

        gather_ids = tl.load(
            gather_ids_ptr + block_token_offs, mask=block_token_mask, other=0
        )
        probs = tl.load(probs_ptr + block_token_offs, mask=block_token_mask, other=0.0)
        x_offs = gather_ids * stride_x_s + head_id * stride_x_h

        y_acc = tl.zeros([BLOCK_T, D_HEAD], dtype=tl.float32)
        for dexpert_start in tl.range(0, D_EXPERT, BLOCK_DE):
            de_half_offs = (dexpert_start // 2) + block_de_half_offs

            gate_acc = tl.zeros([BLOCK_T, BLOCK_DE], dtype=tl.float32)
            up_acc = tl.zeros([BLOCK_T, BLOCK_DE], dtype=tl.float32)
            for dhead_start in tl.static_range(0, D_HEAD, BLOCK_DH):
                dhead_block_offs = dhead_start + block_dh_offs
                x_block = tl.load(
                    x_ptr + x_offs[:, None] + dhead_block_offs[None, :] * stride_x_dh,
                    mask=block_token_mask[:, None],
                    other=0.0,
                )
                w_gate = _dequant_nvfp4_tile(
                    wg_q_ptr, wg_bs_ptr, wg_s,
                    dhead_start, de_half_offs,
                    stride_wg_k, stride_wg_bs_bk,
                    BLOCK_DH, BLOCK_DE // 2,
                )
                w_up = _dequant_nvfp4_tile(
                    wu_q_ptr, wu_bs_ptr, wu_s,
                    dhead_start, de_half_offs,
                    stride_wu_k, stride_wu_bs_bk,
                    BLOCK_DH, BLOCK_DE // 2,
                )
                gate_acc += tl.dot(x_block, w_gate)
                up_acc += tl.dot(x_block, w_up)

            hidden = _swiglu7_fwd(gate_acc, up_acc, tl.bfloat16)

            w_down = _dequant_nvfp4_tile(
                wd_q_ptr, wd_bs_ptr, wd_s,
                dexpert_start, dh_half_offs,
                stride_wd_k, stride_wd_bs_bk,
                BLOCK_DE, D_HEAD // 2,
            )
            y_acc += tl.dot(hidden, w_down)

        y_acc = y_acc * probs[:, None]

        if DETERMINISTIC:
            y_ptrs = (
                y_ptr
                + block_token_offs[:, None] * stride_y_s
                + dh_offs[None, :] * stride_y_dh
            )
            tl.store(
                y_ptrs,
                y_acc.to(y_ptr.dtype.element_ty),
                mask=block_token_mask[:, None],
            )
        else:
            y_offs = gather_ids * stride_y_s + head_id * stride_y_h
            y_ptrs = y_ptr + y_offs[:, None] + dh_offs[None, :] * stride_y_dh
            tl.atomic_add(
                y_ptrs,
                y_acc.to(y_ptr.dtype.element_ty),
                mask=block_token_mask[:, None],
            )


def _scatter_back(
    y_sorted: torch.Tensor,
    ref_y: torch.Tensor,
    gather_ids: torch.Tensor,
    expert_offsets: torch.Tensor,
    num_flatten_experts: int,
    num_heads: int,
) -> torch.Tensor:
    """Scatter prob-weighted expert outputs back to (S, H, D) deterministically."""
    dim_head = ref_y.size(2)
    y = torch.zeros_like(ref_y).view(-1, dim_head)
    num_experts_per_head = num_flatten_experts // num_heads
    expert_seqlens = expert_offsets.diff()
    head_id_values = torch.arange(num_flatten_experts, device=gather_ids.device) // num_experts_per_head
    head_ids = torch.repeat_interleave(head_id_values, expert_seqlens)

    if num_heads == 1:
        scatter_idx = gather_ids.long()
    else:
        scatter_idx = gather_ids.long() * num_heads + head_ids.long()

    scatter_idx = scatter_idx.unsqueeze(-1).expand_as(y_sorted)
    y.scatter_add_(0, scatter_idx, y_sorted.to(y.dtype))
    return y.view_as(ref_y)


def triton_tiered_nvfp4_mh_moe_fwd(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    gpu_w: dict[str, torch.Tensor],
    gpu_bs: dict[str, torch.Tensor],
    gpu_s: dict[str, torch.Tensor],
    cold_w: dict[str, torch.Tensor] | None,
    cold_bs: dict[str, torch.Tensor] | None,
    cold_s: dict[str, torch.Tensor] | None,
    is_cold: torch.Tensor,
    src_row: torch.Tensor,
    *,
    deterministic: bool = False,
    block_t: int = 64,
    block_dh: int = 64,
    block_de: int = 32,
    num_stages: int = 2,
    num_warps: int = 4,
) -> torch.Tensor:
    """Fused Tiered NVFP4-A16 Multi-Head MoE forward without BF16 weight buffers."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for triton_tiered_nvfp4_mh_moe_fwd")
    total_tokens = int(gather_ids.size(0))
    if total_tokens == 0:
        return torch.zeros_like(x)

    num_heads = int(x.size(1))
    d_head = int(x.size(2))
    ref_wg = gpu_w["W_gate"] if gpu_w["W_gate"].numel() > 0 else cold_w["W_gate"]  # type: ignore[index]
    ref_wd = gpu_w["W_down"] if gpu_w["W_down"].numel() > 0 else cold_w["W_down"]  # type: ignore[index]
    d_expert = int(ref_wd.size(1))

    assert d_head % block_dh == 0 and block_dh % NVFP4_BLOCK == 0
    assert d_expert % block_de == 0 and block_de % NVFP4_BLOCK == 0
    assert ref_wg.size(1) == d_head and ref_wg.size(2) * 2 == d_expert

    has_gpu = gpu_w["W_gate"].numel() > 0
    has_cold = cold_w is not None and cold_w["W_gate"].numel() > 0
    if not has_gpu and not has_cold:
        raise ValueError("Both Tier-1 GPU and Tier-2 Ring NVFP4 buffers are empty.")

    gw = gpu_w if has_gpu else cold_w  # type: ignore[assignment]
    gbs = gpu_bs if has_gpu else cold_bs  # type: ignore[assignment]
    gs = gpu_s if has_gpu else cold_s  # type: ignore[assignment]
    cw = cold_w if has_cold else gpu_w
    cbs = cold_bs if has_cold else gpu_bs
    cs = cold_s if has_cold else gpu_s

    def _f8(t: torch.Tensor) -> torch.Tensor:
        return t.view(torch.float8_e4m3fn) if t.dtype != torch.float8_e4m3fn else t

    if deterministic:
        y = torch.empty((total_tokens, 1, d_head), device=x.device, dtype=x.dtype)
    else:
        y = torch.zeros_like(x, dtype=torch.float32)

    num_flatten_experts = int(expert_offsets.size(0) - 1)
    num_flatten_experts_log2 = max(1, math.ceil(math.log2(max(num_flatten_experts, 1) + 1)))

    expert_token_counts = expert_offsets.diff()
    expert_tile_counts = (expert_token_counts + block_t - 1) // block_t
    cu_expert_tile_counts = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=expert_offsets.device),
            torch.cumsum(expert_tile_counts, dim=0, dtype=torch.int32),
        ]
    )
    grid_size = (total_tokens + block_t - 1) // block_t + num_flatten_experts

    _tiered_nvfp4_mh_moe_fwd_kernel[(grid_size,)](
        x,
        gw["W_gate"], _f8(gbs["W_gate"]), gs["W_gate"],
        gw["W_up"], _f8(gbs["W_up"]), gs["W_up"],
        gw["W_down"], _f8(gbs["W_down"]), gs["W_down"],
        cw["W_gate"], _f8(cbs["W_gate"]), cs["W_gate"],  # type: ignore[index]
        cw["W_up"], _f8(cbs["W_up"]), cs["W_up"],        # type: ignore[index]
        cw["W_down"], _f8(cbs["W_down"]), cs["W_down"],  # type: ignore[index]
        is_cold,
        src_row,
        y,
        gather_ids,
        probs,
        expert_offsets,
        cu_expert_tile_counts,
        x.stride(0), x.stride(1), x.stride(2),
        gw["W_gate"].stride(0), gw["W_gate"].stride(1), _f8(gbs["W_gate"]).stride(0), _f8(gbs["W_gate"]).stride(1),
        gw["W_up"].stride(0), gw["W_up"].stride(1), _f8(gbs["W_up"]).stride(0), _f8(gbs["W_up"]).stride(1),
        gw["W_down"].stride(0), gw["W_down"].stride(1), _f8(gbs["W_down"]).stride(0), _f8(gbs["W_down"]).stride(1),
        y.stride(0), y.stride(1), y.stride(2),
        D_HEAD=d_head,
        D_EXPERT=d_expert,
        NUM_HEADS=num_heads,
        NUM_EXPERTS=num_flatten_experts,
        LOG2_NUM_EXPERTS=num_flatten_experts_log2,
        BLOCK_T=block_t,
        BLOCK_DH=block_dh,
        BLOCK_DE=block_de,
        DETERMINISTIC=deterministic,
        num_stages=num_stages,
        num_warps=num_warps,
    )

    if deterministic:
        y = _scatter_back(
            y_sorted=y.view(total_tokens, d_head),
            ref_y=x,
            gather_ids=gather_ids,
            expert_offsets=expert_offsets,
            num_flatten_experts=num_flatten_experts,
            num_heads=num_heads,
        )
    else:
        y = y.to(dtype=x.dtype)
    return y


_FP4_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_E2M1_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_FP4_E2M1_TABLE = _FP4_E2M1_POS + tuple(-v for v in _FP4_E2M1_POS)


def supports_blackwell_nvfp4(device: torch.device | str | int | None = None) -> bool:
    """Return True when ``device`` is a Blackwell+ NVIDIA GPU with TensorCoreNVFP4Layout available."""
    from .backends.runtime import KernelDispatcher

    return KernelDispatcher.supports_nvfp4(device)


def quantize_nvfp4_e2m1_fallback(
    weight: torch.Tensor,
    *,
    chunk_rows: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D ``[N, K]`` weight tensor to packed uint8 E2M1 nibbles via bounded-memory row chunking."""
    if weight.ndim != 2:
        raise ValueError(f"NVFP4 quantization expects 2D weight, got {tuple(weight.shape)}")
    out_dim, in_dim = int(weight.shape[0]), int(weight.shape[1])
    if in_dim % NVFP4_BLOCK != 0 or in_dim <= 0 or out_dim <= 0:
        raise ValueError(f"NVFP4 requires K divisible by {NVFP4_BLOCK} and non-empty 2D weight, got {tuple(weight.shape)}")

    dev = weight.device
    step = max(1, int(chunk_rows))
    absmax = 0.0
    for r0 in range(0, out_dim, step):
        r1 = min(out_dim, r0 + step)
        chunk_max = float(weight[r0:r1].detach().to(torch.float32).abs().max().item())
        if chunk_max > absmax:
            absmax = chunk_max
    tensor_scale_val = (absmax / (6.0 * 448.0)) if absmax > 0.0 else 1.0
    tensor_scale = torch.tensor(tensor_scale_val, dtype=torch.float32, device=dev)

    num_blocks_k = in_dim // NVFP4_BLOCK
    qdata = torch.empty((out_dim, in_dim // 2), dtype=torch.uint8, device=dev)
    block_scales = torch.empty((out_dim, num_blocks_k), dtype=torch.float32, device=dev)
    boundaries = torch.tensor(_FP4_E2M1_BOUNDARIES, dtype=torch.float32, device=dev)
    scale_denom = max(6.0 * tensor_scale_val, 1e-12)

    for r0 in range(0, out_dim, step):
        r1 = min(out_dim, r0 + step)
        w_blk = weight[r0:r1].detach().to(torch.float32).reshape(r1 - r0, num_blocks_k, NVFP4_BLOCK)
        raw_bs = w_blk.abs().amax(dim=-1) / scale_denom
        if hasattr(torch, "float8_e4m3fn"):
            raw_bs = raw_bs.clamp(0.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
        else:
            raw_bs = raw_bs.clamp(0.0, 448.0)
        block_scales[r0:r1].copy_(raw_bs)

        eff_scale = (raw_bs * tensor_scale).clamp(min=1e-12).unsqueeze(-1)
        scaled = w_blk / eff_scale
        mag_idx = torch.bucketize(scaled.abs(), boundaries, right=False)
        sign_bit = torch.where(scaled < 0.0, 8, 0)
        codes = (mag_idx | sign_bit).to(torch.uint8).reshape(r1 - r0, in_dim)
        qdata[r0:r1].copy_((codes[:, 0::2] << 4) | codes[:, 1::2])

    return qdata, block_scales, tensor_scale


def dequantize_nvfp4_e2m1_fallback(
    qdata: torch.Tensor,
    block_scale: torch.Tensor,
    tensor_scale: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize packed ``uint8 [N, K//2]`` E2M1 codes and per-16 scales back to floating point."""
    out_dim, half_in = int(qdata.shape[0]), int(qdata.shape[1])
    in_dim = half_in * 2
    lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=qdata.device)
    hi = lut[(qdata >> 4).to(torch.long)]
    lo = lut[(qdata & 0x0F).to(torch.long)]
    vals = torch.stack((hi, lo), dim=-1).reshape(out_dim, in_dim)
    scales = (
        block_scale.to(device=qdata.device, dtype=torch.float32).unsqueeze(-1)
        * tensor_scale.to(device=qdata.device, dtype=torch.float32)
    ).expand(out_dim, in_dim // NVFP4_BLOCK, NVFP4_BLOCK).reshape(out_dim, in_dim)
    return (vals * scales).to(dtype=dtype)


def nvfp4_linear(
    x: torch.Tensor,
    weight_qt: Any,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute linear projection using Blackwell hardware NVFP4 when supported, else dequantize cleanly."""
    from contextlib import nullcontext

    dev_ctx = (
        torch.cuda.device(x.device)
        if (x.is_cuda and x.device.index is not None and torch.cuda.current_device() != x.device.index)
        else nullcontext()
    )
    layout_obj = getattr(weight_qt, "layout_cls", None) or getattr(weight_qt, "_layout_cls", None)
    layout_name = layout_obj if isinstance(layout_obj, str) else getattr(layout_obj, "__name__", "")
    with dev_ctx:
        if (
            x.is_cuda
            and layout_name == "TensorCoreNVFP4Layout"
            and x.shape[-1] % NVFP4_BLOCK == 0
            and supports_blackwell_nvfp4(x.device)
        ):
            orig_shape = tuple(x.shape)
            k_dim = int(orig_shape[-1])
            x_2d = x.reshape(-1, k_dim)
            m_rows = int(x_2d.shape[0])
            if m_rows == 0:
                out_features = int(weight_qt.shape[0])
                return torch.empty((*orig_shape[:-1], out_features), device=x.device, dtype=x.dtype)

            m_pad = ((m_rows + NVFP4_BLOCK - 1) // NVFP4_BLOCK) * NVFP4_BLOCK
            x_act = x_2d if x_2d.dtype in (torch.bfloat16, torch.float16) else x_2d.to(torch.bfloat16)
            if m_pad != m_rows:
                x_in = torch.zeros((m_pad, k_dim), device=x.device, dtype=x_act.dtype)
                x_in[:m_rows].copy_(x_act)
            else:
                x_in = x_act

            try:
                from comfy_kitchen.tensor import QuantizedTensor

                qx = QuantizedTensor.from_float(x_in, "TensorCoreNVFP4Layout")
                bias_eff = bias.to(device=x.device, dtype=x_in.dtype) if bias is not None else None
                out_2d = torch.nn.functional.linear(qx, weight_qt, bias_eff)
                out_2d = out_2d[:m_rows]
                if out_2d.dtype != x.dtype:
                    out_2d = out_2d.to(dtype=x.dtype)
                return out_2d.reshape(*orig_shape[:-1], int(out_2d.shape[-1]))
            except torch.OutOfMemoryError:
                raise
            except (NotImplementedError, RuntimeError) as exc:
                msg = str(exc).lower()
                if "out of memory" in msg or not any(
                    tok in msg for tok in ("alignment", "multiple of", "not implemented", "unsupported", "layout", "stride", "contiguous")
                ):
                    raise

        if hasattr(weight_qt, "dequantize"):
            w = weight_qt.dequantize().to(device=x.device, dtype=x.dtype)
        else:
            w = weight_qt.to(device=x.device, dtype=x.dtype) if torch.is_tensor(weight_qt) else weight_qt
        bias_eff = bias.to(device=x.device, dtype=x.dtype) if bias is not None else None
        return torch.nn.functional.linear(x, w, bias_eff)


def _resolve_fp4_weight_tensor(
    weight_src: Any,
    *,
    device: torch.device,
    dtype: torch.dtype,
    qdata: torch.Tensor | None = None,
    block_scale: torch.Tensor | None = None,
    tensor_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    if qdata is not None and block_scale is not None and tensor_scale is not None:
        w = dequantize_nvfp4_e2m1_fallback(qdata, block_scale, tensor_scale, dtype=dtype)
        return w.to(device=device) if w.device != device else w
    if hasattr(weight_src, "dequantize"):
        return weight_src.dequantize().to(device=device, dtype=dtype)
    return weight_src.to(device=device, dtype=dtype) if torch.is_tensor(weight_src) else weight_src


def nvfp4a8_linear(
    x: torch.Tensor,
    weight_src: Any,
    bias: torch.Tensor | None = None,
    *,
    qdata: torch.Tensor | None = None,
    block_scale: torch.Tensor | None = None,
    tensor_scale: torch.Tensor | None = None,
    accumulation_dtype: str = "fp32",
) -> torch.Tensor:
    """Experimental NVFP4-weight x MXFP8-activation linear without persistent FP8 weight copies."""
    qx, sc_x, orig_k = quantize_mxfp8_e4m3(x)
    acc_dt = torch.float32 if str(accumulation_dtype).lower() == "fp32" else x.dtype
    x_dq = dequantize_mxfp8_e4m3(qx, sc_x, orig_k, dtype=acc_dt)
    w_dq = _resolve_fp4_weight_tensor(
        weight_src,
        device=x.device,
        dtype=acc_dt,
        qdata=qdata,
        block_scale=block_scale,
        tensor_scale=tensor_scale,
    )
    b_eff = bias.to(device=x.device, dtype=acc_dt) if bias is not None else None
    out = torch.nn.functional.linear(x_dq, w_dq, b_eff)
    return out.to(dtype=x.dtype) if out.dtype != x.dtype else out


class BlackwellNVFP4Linear(torch.nn.Module):
    """Frozen NVFP4 linear module with selectable W4A4 (NVFP4), experimental W4A8 (MXFP8), or W4A16."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        weight_qt: Any | None = None,
        qdata: torch.Tensor | None = None,
        block_scale: torch.Tensor | None = None,
        tensor_scale: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        is_hardware_nvfp4: bool = False,
        activation_format: Literal["nvfp4", "mxfp8", "bf16"] = "nvfp4",
        accumulation_dtype: Literal["fp32", "bf16"] = "fp32",
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        if activation_format not in ("nvfp4", "mxfp8", "bf16"):
            raise ValueError(f"Unsupported activation_format={activation_format!r}")
        self.activation_format: Literal["nvfp4", "mxfp8", "bf16"] = activation_format
        self.accumulation_dtype: Literal["fp32", "bf16"] = accumulation_dtype
        if self.in_features <= 0 or self.out_features <= 0 or self.in_features % NVFP4_BLOCK != 0:
            raise ValueError(
                f"BlackwellNVFP4Linear requires positive features and in_features % {NVFP4_BLOCK} == 0, "
                f"got ({self.in_features}, {self.out_features})"
            )
        self.is_hardware_nvfp4 = bool(is_hardware_nvfp4)

        if self.is_hardware_nvfp4:
            if weight_qt is None:
                raise ValueError("Hardware BlackwellNVFP4Linear requires weight_qt")
            # Preserve QuantizedTensor subclass attributes (_qdata/_params/_layout_cls) directly.
            self._parameters["weight"] = weight_qt
        else:
            if qdata is None or block_scale is None or tensor_scale is None:
                raise ValueError("Fallback BlackwellNVFP4Linear requires qdata, block_scale, and tensor_scale")
            if qdata.dtype != torch.uint8 or tuple(qdata.shape) != (self.out_features, self.in_features // 2):
                raise ValueError(
                    f"Expected qdata uint8 shape {(self.out_features, self.in_features // 2)}, got {qdata.dtype} {tuple(qdata.shape)}"
                )
            exp_bs = (self.out_features, self.in_features // NVFP4_BLOCK)
            if tuple(block_scale.shape) != exp_bs:
                raise ValueError(f"Expected block_scale shape {exp_bs}, got {tuple(block_scale.shape)}")
            if tensor_scale.numel() != 1:
                raise ValueError(f"Expected scalar tensor_scale (numel=1), got shape {tuple(tensor_scale.shape)}")
            self.register_parameter("weight", None)
            self.register_buffer("qdata", qdata)
            self.register_buffer("block_scale", block_scale)
            self.register_buffer("tensor_scale", tensor_scale)

        if bias is not None:
            if bias.ndim != 1 or int(bias.shape[0]) != self.out_features:
                raise ValueError(f"Expected 1D bias shape ({self.out_features},), got {tuple(bias.shape)}")
            self.register_parameter("bias", torch.nn.Parameter(bias.detach().clone(), requires_grad=False))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: torch.nn.Module,
        *,
        device: torch.device | str | None = None,
        require_blackwell: bool = False,
        activation_format: Literal["nvfp4", "mxfp8", "bf16"] = "nvfp4",
        policy: QuantizationPolicy | None = None,
    ) -> "BlackwellNVFP4Linear":
        eff_act = policy.activation_format if policy is not None else activation_format
        eff_acc = policy.accumulation_dtype if policy is not None else "fp32"
        in_features = int(getattr(linear, "in_features"))
        out_features = int(getattr(linear, "out_features"))
        if in_features % NVFP4_BLOCK != 0 or out_features % NVFP4_BLOCK != 0:
            raise ValueError(
                f"BlackwellNVFP4Linear requires in_features and out_features divisible by {NVFP4_BLOCK}, "
                f"got ({in_features}, {out_features})"
            )

        raw_w = getattr(linear, "weight")
        w_base = raw_w.dequantize() if hasattr(raw_w, "dequantize") else raw_w.detach()
        raw_b = getattr(linear, "bias", None)
        b_base = raw_b.detach() if raw_b is not None else None
        target_dev = torch.device(device) if device is not None else w_base.device

        if target_dev.type == "cuda" and supports_blackwell_nvfp4(target_dev):
            from contextlib import nullcontext
            from comfy_kitchen.tensor import QuantizedTensor

            dev_ctx = (
                torch.cuda.device(target_dev)
                if (target_dev.index is not None and torch.cuda.current_device() != target_dev.index)
                else nullcontext()
            )
            with dev_ctx:
                w_bf16 = w_base.to(device=target_dev, dtype=torch.bfloat16).contiguous()
                qt_w = QuantizedTensor.from_float(w_bf16, "TensorCoreNVFP4Layout")
                b_dev = b_base.to(device=target_dev, dtype=torch.bfloat16) if b_base is not None else None
                return cls(
                    in_features,
                    out_features,
                    weight_qt=qt_w,
                    bias=b_dev,
                    is_hardware_nvfp4=True,
                    activation_format=eff_act,
                    accumulation_dtype=eff_acc,
                )

        if require_blackwell:
            raise RuntimeError(
                f"Blackwell (SM 10.0+) CUDA + comfy-kitchen TensorCoreNVFP4Layout required on device={target_dev}"
            )

        w_tgt = w_base.to(device=target_dev)
        qdata, block_scale, tensor_scale = quantize_nvfp4_e2m1_fallback(w_tgt)
        b_tgt = b_base.to(device=target_dev) if b_base is not None else None
        return cls(
            in_features,
            out_features,
            qdata=qdata,
            block_scale=block_scale,
            tensor_scale=tensor_scale,
            bias=b_tgt,
            is_hardware_nvfp4=False,
            activation_format=eff_act,
            accumulation_dtype=eff_acc,
        )

    def _apply(self, fn, recurse: bool = True):
        try:
            return super()._apply(fn, recurse=recurse)
        except RuntimeError as exc:
            if "swap" not in str(exc).lower():
                raise
            if recurse:
                for module in self.children():
                    module._apply(fn)
            for key, param in list(self._parameters.items()):
                if param is None:
                    continue
                with torch.no_grad():
                    param_applied = fn(param)
                if isinstance(param_applied, torch.nn.Parameter):
                    self._parameters[key] = param_applied
                elif isinstance(param_applied, torch.Tensor):
                    self._parameters[key] = (
                        param_applied
                        if type(param_applied) is not torch.Tensor
                        else torch.nn.Parameter(
                            param_applied, requires_grad=bool(getattr(param, "requires_grad", False))
                        )
                    )
            for key, buf in list(self._buffers.items()):
                if buf is not None:
                    self._buffers[key] = fn(buf)
            return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self._parameters.get("bias")
        weight_qt = self._parameters.get("weight") if self.is_hardware_nvfp4 else None
        qdata = None if self.is_hardware_nvfp4 else self._buffers["qdata"]
        block_scale = None if self.is_hardware_nvfp4 else self._buffers["block_scale"]
        tensor_scale = None if self.is_hardware_nvfp4 else self._buffers["tensor_scale"]

        if self.activation_format == "mxfp8":
            return nvfp4a8_linear(
                x,
                weight_qt,
                bias,
                qdata=qdata,
                block_scale=block_scale,
                tensor_scale=tensor_scale,
                accumulation_dtype=self.accumulation_dtype,
            )

        if self.activation_format == "bf16":
            acc_dt = torch.float32 if self.accumulation_dtype == "fp32" else x.dtype
            w = _resolve_fp4_weight_tensor(
                weight_qt,
                device=x.device,
                dtype=acc_dt,
                qdata=qdata,
                block_scale=block_scale,
                tensor_scale=tensor_scale,
            )
            x_in = x.to(dtype=acc_dt) if x.dtype != acc_dt else x
            bias_eff = bias.to(device=x.device, dtype=acc_dt) if bias is not None else None
            out = torch.nn.functional.linear(x_in, w, bias_eff)
            return out.to(dtype=x.dtype) if out.dtype != x.dtype else out

        if self.is_hardware_nvfp4:
            return nvfp4_linear(x, weight_qt, bias)
        w = dequantize_nvfp4_e2m1_fallback(
            qdata,  # type: ignore[arg-type]
            block_scale,  # type: ignore[arg-type]
            tensor_scale,  # type: ignore[arg-type]
            dtype=x.dtype,
        )
        if w.device != x.device:
            w = w.to(device=x.device)
        bias_eff = bias.to(device=x.device, dtype=x.dtype) if bias is not None else None
        return torch.nn.functional.linear(x, w, bias_eff)


def convert_linear_modules_to_nvfp4(
    module: torch.nn.Module,
    *,
    min_features: int = NVFP4_BLOCK,
    include_svdquant_base: bool = True,
    device: torch.device | str | None = None,
    require_blackwell: bool = False,
    activation_format: Literal["nvfp4", "mxfp8", "bf16"] = "nvfp4",
    policy: QuantizationPolicy | None = None,
    _memo: dict[int, torch.nn.Module] | None = None,
) -> int:
    """Recursively convert eligible plain ``nn.Linear`` (and ``SVDQuantBypassLinear`` bases) to ``BlackwellNVFP4Linear``."""
    from .dense.loader import SVDQuantBypassLinear

    memo = _memo if _memo is not None else {}
    converted = 0
    for attr, child in list(module._modules.items()):
        if child is None:
            continue
        if isinstance(child, SVDQuantBypassLinear):
            if include_svdquant_base and type(child.base) is torch.nn.Linear:
                orig_base = child.base
                in_f = int(orig_base.in_features)
                out_f = int(orig_base.out_features)
                if (
                    in_f >= min_features
                    and out_f >= min_features
                    and in_f % NVFP4_BLOCK == 0
                    and out_f % NVFP4_BLOCK == 0
                ):
                    new_base = memo.get(id(orig_base))
                    if new_base is None:
                        new_base = BlackwellNVFP4Linear.from_linear(
                            orig_base,
                            device=device,
                            require_blackwell=require_blackwell,
                            activation_format=activation_format,
                            policy=policy,
                        )
                        memo[id(orig_base)] = new_base
                        converted += 1
                    object.__setattr__(child, "_base_mod", new_base)
                    child._parameters["weight"] = new_base._parameters.get("weight")
                    child.register_parameter("bias", new_base._parameters.get("bias"))
                    for bname, buf in list(new_base._buffers.items()):
                        child.register_buffer(bname, buf)
                    child._sync_base_tensors()
            continue

        if isinstance(child, BlackwellNVFP4Linear):
            continue

        if type(child) is torch.nn.Linear:
            in_f = int(child.in_features)
            out_f = int(child.out_features)
            if (
                in_f >= min_features
                and out_f >= min_features
                and in_f % NVFP4_BLOCK == 0
                and out_f % NVFP4_BLOCK == 0
            ):
                rep = memo.get(id(child))
                if rep is None:
                    rep = BlackwellNVFP4Linear.from_linear(
                        child,
                        device=device,
                        require_blackwell=require_blackwell,
                        activation_format=activation_format,
                        policy=policy,
                    )
                    memo[id(child)] = rep
                    converted += 1
                setattr(module, attr, rep)
            continue

        converted += convert_linear_modules_to_nvfp4(
            child,
            min_features=min_features,
            include_svdquant_base=include_svdquant_base,
            device=device,
            require_blackwell=require_blackwell,
            activation_format=activation_format,
            policy=policy,
            _memo=memo,
        )
    return converted

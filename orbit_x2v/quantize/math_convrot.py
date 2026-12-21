"""Pure-PyTorch ConvRot Regular-Hadamard & panel-blocked LDLQ math core.

Compatible with stock ComfyUI ``AsymW4A8Int8Layout`` (``w3a8_int8``, ``asym_w4a8_int8``,
``w5a8_int8``, ``w6a8_int8``). Strictly ComfyUI-free with lazy ``torch`` imports.
No CC-BY-4.0 FITQ trellis constants or GPL QuIP# source code are included.
"""

from __future__ import annotations

import math
from typing import Any

_UNIFORM_LMAX: dict[int, int] = {5: 15, 6: 31}
_CODEBOOK_LEVELS: dict[int, int] = {3: 8, 4: 16}
_E4M3_MAX_FINITE_BITS = 0x7E


def regular_hadamard(group_size: int, dtype: Any = None, device: Any = "cpu") -> Any:
    """Return the exact symmetric orthogonal Regular Hadamard matrix ``H_g / sqrt(g)``."""
    import torch

    if group_size < 4 or (group_size & (group_size - 1)) != 0 or (group_size.bit_length() - 1) % 2 != 0:
        raise ValueError(f"ConvRot Regular Hadamard group_size must be a power of 4, got {group_size}")
    if dtype is None:
        dtype = torch.float64
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=dtype,
        device=device,
    )
    h = h4
    cur = 4
    while cur < group_size:
        h = torch.kron(h, h4)
        cur *= 4
    return h / math.sqrt(group_size)


def convrot_rotate_cols(mat: Any, h_reg: Any, group_size: int) -> Any:
    """Right-multiply each column block of size ``group_size`` by ``h_reg.T``."""
    import torch

    rows, cols = mat.shape
    return torch.matmul(mat.reshape(rows, cols // group_size, group_size), h_reg.T).reshape(rows, cols)


def dequantize_int8_convrot(
    q_i8: Any,
    scale: Any,
    *,
    group_size: int = 256,
    dtype: Any = None,
    device: Any = None,
) -> Any:
    """Inverse-rotate an INT8-ConvRot weight back to the standard linear weight basis ``[N, K]``."""
    import torch

    dev = torch.device(device) if device is not None else q_i8.device
    out_dtype = dtype if dtype is not None else torch.bfloat16
    with torch.no_grad():
        h_reg = regular_hadamard(group_size, dtype=torch.float32, device=dev)
        w_rot = q_i8.to(device=dev, dtype=torch.float32) * scale.to(device=dev, dtype=torch.float32)
        return convrot_rotate_cols(w_rot, h_reg, group_size).to(dtype=out_dtype)


def prepare_hessian(hessian: Any, damp: float = 0.01, *, device: Any = None) -> tuple[Any, Any]:
    """Symmetrize and damp an input second-moment matrix ``H`` in FP64.

    Dead channels (diagonal ``<= 0``) are zeroed off-diagonal and pinned to unit diagonal.
    Returns ``(h_damped_fp64, dead_mask_bool)``.
    """
    import torch

    if hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1] or hessian.shape[0] == 0:
        raise ValueError("Hessian must be a non-empty square 2-D matrix")
    if not math.isfinite(damp) or damp < 0:
        raise ValueError(f"damp must be finite and non-negative, got {damp}")
    h = hessian.to(device=device, dtype=torch.float64, copy=True)
    if not torch.isfinite(h).all():
        raise ValueError("Hessian contains non-finite values")
    h = (h + h.T).mul_(0.5)
    diag = h.diagonal()
    dead = diag <= 0
    live = ~dead
    mean_live = torch.where(live, diag, torch.zeros_like(diag)).sum() / live.sum().clamp_min(1)
    h.masked_fill_(dead[:, None], 0.0)
    h.masked_fill_(dead[None, :], 0.0)
    diag.copy_(torch.where(dead, torch.ones_like(diag), diag + float(damp) * mean_live))
    return h, dead


def convrot_reverse_cholesky(
    hessian: Any,
    damp: float,
    group_size: int,
    *,
    out_dtype: Any = None,
    keep_on_gpu: bool = False,
    device: Any = None,
) -> tuple[Any, Any]:
    """Compute inverse reverse Cholesky factor ``U`` in the exact ConvRot Regular-Hadamard basis.

    Uses CUDA FP32 (with TF32 explicitly disabled) when headroom permits and ``damp >= 1e-3``,
    falling back to CUDA FP64 and then CPU FP64 on OOM or numerical failure.
    """
    import torch

    if out_dtype is None:
        out_dtype = torch.float64
    if device is not None:
        gpu = torch.device(device)
    else:
        gpu = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    def _factor(dev: Any, solve_dtype: Any) -> tuple[Any, Any]:
        h, dead = prepare_hessian(hessian, damp=damp, device=dev)
        if solve_dtype != torch.float64:
            h = h.to(dtype=solve_dtype)
        prev_mm = False
        prev_cudnn = False
        toggle_tf32 = dev.type == "cuda" and solve_dtype == torch.float32
        if toggle_tf32:
            prev_mm = torch.backends.cuda.matmul.allow_tf32
            prev_cudnn = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        try:
            h_reg = regular_hadamard(group_size, dtype=solve_dtype, device=dev)
            h = convrot_rotate_cols(h, h_reg, group_size)
            h = convrot_rotate_cols(h.T, h_reg, group_size).T
            chol = torch.linalg.cholesky(h.flip((0, 1)))
            del h
            eye = torch.eye(chol.shape[0], dtype=solve_dtype, device=dev)
            inv = torch.linalg.solve_triangular(chol, eye, upper=False)
            del chol, eye
            target_dev = dev if (keep_on_gpu and dev.type == "cuda") else torch.device("cpu")
            u_out = inv.flip((0, 1)).to(device=target_dev, dtype=out_dtype)
            del inv
            if solve_dtype != torch.float64 and not torch.isfinite(u_out).all():
                raise torch.linalg.LinAlgError("FP32 convrot reverse_cholesky produced non-finite inverse")
            return u_out, dead.to(device=target_dev)
        finally:
            if toggle_tf32:
                torch.backends.cuda.matmul.allow_tf32 = prev_mm
                torch.backends.cudnn.allow_tf32 = prev_cudnn

    with torch.no_grad():
        if gpu.type == "cuda":
            free, _ = torch.cuda.mem_get_info(gpu)
            if damp >= 1e-3 and 6 * hessian.numel() * 4 + hessian.numel() * 8 + (128 << 20) <= free:
                try:
                    return _factor(gpu, torch.float32)
                except (torch.linalg.LinAlgError, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info(gpu)
            if 8 * hessian.numel() * 8 + (128 << 20) <= free:
                try:
                    return _factor(gpu, torch.float64)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
        return _factor(torch.device("cpu"), torch.float64)


def default_asym_codebook(bits: int, *, device: Any = "cpu") -> tuple[Any, Any | None]:
    """Return ``(level_table_sorted_f32, codebook_f32_or_None)`` for grouped W*A8 formats.

    Uses ``comfy_kitchen.tensor.w4a8_packed.default_w4a8_codebook`` when installed so
    codebooks match stock ComfyUI exactly; provides a clean fallback for CPU-only CI.
    """
    import torch

    if bits in _UNIFORM_LMAX:
        lmax = _UNIFORM_LMAX[bits]
        table = torch.arange(-lmax, lmax + 1, dtype=torch.float32, device=device)
        return table, None
    if bits not in _CODEBOOK_LEVELS:
        raise ValueError(f"Unsupported grouped W*A8 bit width: {bits}")

    levels = _CODEBOOK_LEVELS[bits]
    try:
        from comfy_kitchen.tensor.w4a8_packed import default_w4a8_codebook

        cb = default_w4a8_codebook(levels, device=device).to(dtype=torch.float32)
        return cb, cb
    except Exception:
        # Pure-PyTorch symmetric Gaussian-like fallback for environments without comfy_kitchen.
        half = levels // 2
        probs = torch.linspace(0.5 / levels, 0.5 - 0.5 / levels, half, dtype=torch.float64)
        z = math.sqrt(2.0) * torch.erfinv(2.0 * probs - 1.0)
        full = torch.cat([z, -z.flip(0)])
        full = (full / full.abs().max()).to(dtype=torch.float32, device=device)
        full, _ = torch.sort(full)
        return full, full


def _nearest_sorted_idx(x: Any, levels_1d: Any) -> Any:
    import torch

    pos = torch.searchsorted(levels_1d, x.contiguous())
    last = levels_1d.numel() - 1
    lo = (pos - 1).clamp(0, last)
    hi = pos.clamp(0, last)
    d_lo = (x - levels_1d[lo]).abs()
    d_hi = (x - levels_1d[hi]).abs()
    return torch.where(d_hi < d_lo, hi, lo).to(torch.int32)


def pick_group_s_rel_fp8(
    group_w: Any,
    s_channel: Any,
    level_table: Any,
    *,
    uniform: bool,
    lmax: int = 0,
) -> tuple[Any, Any]:
    """Select the best ``float8_e4m3fn`` relative group scale via 2-step ALS + +/-1 ULP search."""
    import torch

    with torch.no_grad():
        amax = group_w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        if uniform:
            g_scale = (amax / float(lmax)).clamp(min=1e-8)
            q = ((group_w / g_scale).round().clamp(-lmax, lmax) + lmax).to(torch.int32)
            for _ in range(2):
                ql = level_table[q]
                g_scale = (
                    (group_w * ql).sum(-1, keepdim=True)
                    / (ql * ql).sum(-1, keepdim=True).clamp(min=1e-8)
                ).clamp(min=1e-8)
                q = ((group_w / g_scale).round().clamp(-lmax, lmax) + lmax).to(torch.int32)
        else:
            g_scale = amax
            q = _nearest_sorted_idx(group_w / g_scale, level_table)
            for _ in range(2):
                ql = level_table[q]
                g_scale = (
                    (group_w * ql).sum(-1, keepdim=True)
                    / (ql * ql).sum(-1, keepdim=True).clamp(min=1e-8)
                ).clamp(min=1e-8)
                q = _nearest_sorted_idx(group_w / g_scale, level_table)

        s_rel_f32 = (g_scale.squeeze(-1) / s_channel).clamp(min=1e-8)
        s_rel_fp8 = s_rel_f32.to(torch.float8_e4m3fn)
        raw = s_rel_fp8.view(torch.uint8)
        cands = [
            s_rel_fp8.float(),
            (raw.to(torch.int32) - 1).clamp(min=1).to(torch.uint8).view(torch.float8_e4m3fn).float(),
            (raw.to(torch.int32) + 1).clamp(max=_E4M3_MAX_FINITE_BITS).to(torch.uint8).view(torch.float8_e4m3fn).float(),
        ]
        target = group_w / s_channel.unsqueeze(-1)
        best_s = cands[0]
        best_err = torch.full((group_w.shape[0],), float("inf"), device=group_w.device, dtype=torch.float32)
        best_lv = None
        for c in cands:
            lv = (level_table.view(1, -1) * c.unsqueeze(-1)).round_().clamp_(-127.0, 127.0)
            pos = torch.searchsorted(lv.contiguous(), target.contiguous())
            last = lv.shape[-1] - 1
            lo = (pos - 1).clamp(0, last)
            hi = pos.clamp(0, last)
            v_lo = torch.gather(lv, 1, lo)
            v_hi = torch.gather(lv, 1, hi)
            rec = torch.where((target - v_hi).abs() < (target - v_lo).abs(), v_hi, v_lo)
            err = (rec - target).pow_(2).sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, c, best_s)
            best_lv = lv if best_lv is None else torch.where(better.unsqueeze(-1), lv, best_lv)
        return best_s.to(torch.float8_e4m3fn), best_lv


def run_grouped_w4a8_panel_ldlq(
    w_rot_cpu: Any,
    u_mat: Any,
    level_table_cpu: Any,
    *,
    bits: int,
    group_size: int,
    panel_size: int,
    run_dev: Any,
) -> tuple[Any, Any, Any, Any]:
    """Run panel-blocked ConvRot-basis LDLQ on ``run_dev`` using exact int8-decoded feedback.

    Returns ``(unsigned_i32_cpu, s_rel_fp8_cpu, s_channel_f32_cpu, q_rot_hat_f32_cpu)``.
    """
    import torch

    with torch.no_grad():
        n, k = w_rot_cpu.shape
        groups = k // group_size
        uniform = bits in _UNIFORM_LMAX
        lmax = _UNIFORM_LMAX.get(bits, 0)

        work = w_rot_cpu.to(device=run_dev, dtype=torch.float32, copy=True)
        level_table = level_table_cpu.to(device=run_dev, dtype=torch.float32)
        # 2% headroom keeps LDLQ-shifted weights inside [-127, 127].
        s_channel = (work.abs().amax(dim=1) * 1.02 / 127.0).clamp(min=1e-8)

        unsigned = torch.empty((n, k), dtype=torch.int32, device=run_dev)
        s_rel = torch.empty((n, groups), dtype=torch.float8_e4m3fn, device=run_dev)
        q_rot_hat = torch.empty((n, k), dtype=torch.float32, device=run_dev)
        last_lv = level_table.numel() - 1

        for p_first in range(0, k, panel_size):
            p_end = min(p_first + panel_size, k)
            plen = p_end - p_first
            u_panel = u_mat[p_first:p_end, p_first:p_end].to(device=run_dev, dtype=torch.float32, copy=True)
            wp = work[:, p_first:p_end].T.contiguous()
            errors_t = torch.empty((plen, n), dtype=torch.float32, device=run_dev)
            idx_t = torch.empty((plen, n), dtype=torch.int32, device=run_dev)
            qhat_t = torch.empty((plen, n), dtype=torch.float32, device=run_dev)

            for off in range(0, plen, group_size):
                g_idx = (p_first + off) // group_size
                g_w = wp[off : off + group_size].T.contiguous()
                g_s_rel, lv_g = pick_group_s_rel_fp8(
                    g_w, s_channel, level_table, uniform=uniform, lmax=lmax
                )
                s_rel[:, g_idx] = g_s_rel
                lv_g_c = lv_g.contiguous()

                for jj in range(group_size):
                    j = off + jj
                    w_col = wp[j]
                    t_col = (w_col / s_channel).unsqueeze(-1).contiguous()
                    pos = torch.searchsorted(lv_g_c, t_col)
                    lo = (pos - 1).clamp(0, last_lv)
                    hi = pos.clamp(0, last_lv)
                    v_lo = torch.gather(lv_g_c, 1, lo)
                    v_hi = torch.gather(lv_g_c, 1, hi)
                    use_hi = (t_col - v_hi).abs() < (t_col - v_lo).abs()
                    idx = torch.where(use_hi, hi, lo).squeeze(-1)
                    q_int8 = torch.where(use_hi, v_hi, v_lo).squeeze(-1)
                    q_val = q_int8 * s_channel
                    idx_t[j] = idx.to(torch.int32)
                    qhat_t[j] = q_val
                    err = (w_col - q_val) / u_panel[j, j]
                    errors_t[j] = err
                    if j + 1 < plen:
                        wp[j + 1 :].addr_(u_panel[j, j + 1 :], err, alpha=-1.0)

            unsigned[:, p_first:p_end] = idx_t.T
            q_rot_hat[:, p_first:p_end] = qhat_t.T

            if p_end < k:
                if run_dev.type == "cuda" and u_mat.device == run_dev:
                    work[:, p_end:].addmm_(errors_t.T, u_mat[p_first:p_end, p_end:], alpha=-1.0)
                else:
                    for dest in range(p_end, k, 2048):
                        stop = min(dest + 2048, k)
                        cross = u_mat[p_first:p_end, dest:stop].to(device=run_dev, dtype=torch.float32)
                        work[:, dest:stop].addmm_(errors_t.T, cross, alpha=-1.0)
                        del cross
            del u_panel, wp, errors_t, idx_t, qhat_t

        if uniform:
            unsigned.add_(1)

        return (
            unsigned.to(device="cpu"),
            s_rel.to(device="cpu"),
            s_channel.float().to(device="cpu"),
            q_rot_hat.to(device="cpu"),
        )


def _pack_bit_plane(unsigned: Any, shift: int, width: int) -> Any:
    """Pack ``width`` bits starting at ``shift`` matching ``comfy_kitchen.tensor.w4a8_packed._plane``."""
    import torch

    per_byte = 8 // width
    mask = (1 << width) - 1
    u = unsigned.to(torch.int32)
    plane = (u[:, 0::per_byte] >> shift) & mask
    for j in range(1, per_byte):
        plane = plane | (((u[:, j::per_byte] >> shift) & mask) << (width * j))
    return plane.to(torch.int8)


def _unpack_bit_plane(packed_u8: Any, n: int, k: int, width: int) -> Any:
    """Inverse of ``_pack_bit_plane`` matching ``comfy_kitchen.tensor.w4a8_packed._unplane``."""
    import torch

    p = packed_u8.to(torch.int32)
    shifts = torch.arange(0, 8, width, device=p.device, dtype=torch.int32)
    return (p.unsqueeze(-1) >> shifts).bitwise_and_((1 << width) - 1).reshape(n, k)


def pack_w4a8_codes(unsigned_codes: Any, bits: int) -> Any:
    """Pack unsigned integer codes ``[N, K]`` into ComfyUI ``int8`` storage.

    Uses ``comfy_kitchen.tensor.w4a8_packed._pack_codes`` when installed, with a
    pure-PyTorch bit-plane fallback matching stock ComfyUI exactly.
    """
    try:
        from comfy_kitchen.tensor.w4a8_packed import _pack_codes
    except ImportError:
        return pack_w4a8_codes_pure(unsigned_codes, bits)
    return _pack_codes(unsigned_codes.to(device="cpu"), bits).contiguous()


def pack_w4a8_codes_pure(unsigned_codes: Any, bits: int) -> Any:
    """Pure-PyTorch bit-plane packer matching ``comfy_kitchen.tensor.w4a8_packed._pack_codes``."""
    import torch

    u = unsigned_codes.detach().to(device="cpu", dtype=torch.int32).contiguous()
    if u.ndim != 2:
        raise ValueError(f"Expected 2D unsigned_codes tensor, got shape {tuple(u.shape)}")
    k = int(u.shape[1])
    if bits == 3:
        if k % 8 != 0:
            raise ValueError(f"3-bit pack requires in_features % 8 == 0, got {k}")
        return torch.cat([_pack_bit_plane(u, 0, 2), _pack_bit_plane(u, 2, 1)], dim=1).contiguous()
    if bits not in (4, 5, 6):
        raise ValueError(f"Unsupported bit width for packing: {bits}")
    if k % 2 != 0:
        raise ValueError(f"{bits}-bit pack requires in_features % 2 == 0, got {k}")
    low = ((u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)).to(torch.int8)
    if bits == 4:
        return low.contiguous()
    if bits == 5:
        if k % 8 != 0:
            raise ValueError(f"5-bit pack requires in_features % 8 == 0, got {k}")
        return torch.cat([low, _pack_bit_plane(u, 4, 1)], dim=1).contiguous()
    if k % 4 != 0:
        raise ValueError(f"6-bit pack requires in_features % 4 == 0, got {k}")
    return torch.cat([low, _pack_bit_plane(u, 4, 2)], dim=1).contiguous()


def unpack_w4a8_codes(packed_i8: Any, in_features: int, bits: int) -> Any:
    """Pure-PyTorch bit-plane unpacker matching ``comfy_kitchen.tensor.w4a8_packed._unpack_codes``."""
    import torch

    u = packed_i8.detach().to(device="cpu").view(torch.uint8).contiguous()
    if u.ndim != 2:
        raise ValueError(f"Expected 2D packed tensor, got shape {tuple(u.shape)}")
    n = int(u.shape[0])
    k = int(in_features)
    expected_bytes = {3: (3 * k) // 8, 4: k // 2, 5: (5 * k) // 8, 6: (3 * k) // 4}
    if bits not in expected_bytes:
        raise ValueError(f"Unsupported bit width for unpacking: {bits}")
    align = {3: 8, 4: 2, 5: 8, 6: 4}[bits]
    if k % align != 0:
        raise ValueError(f"{bits}-bit unpack requires in_features % {align} == 0, got {k}")
    if int(u.shape[1]) != expected_bytes[bits]:
        raise ValueError(
            f"{bits}-bit unpack expected {expected_bytes[bits]} packed bytes for in_features={k}, got {int(u.shape[1])}"
        )
    if bits == 3:
        return _unpack_bit_plane(u[:, : k // 4], n, k, 2) | (_unpack_bit_plane(u[:, k // 4 :], n, k, 1) << 2)
    codes = _unpack_bit_plane(u[:, : k // 2], n, k, 4)
    if bits == 5:
        codes = codes | (_unpack_bit_plane(u[:, k // 2 :], n, k, 1) << 4)
    elif bits == 6:
        codes = codes | (_unpack_bit_plane(u[:, k // 2 :], n, k, 2) << 4)
    return codes


def dequantize_grouped_w4a8_reference(
    unsigned_codes: Any,
    s_rel_fp8: Any,
    s_channel_f32: Any,
    level_table: Any,
    *,
    bits: int,
    group_size: int = 16,
    convrot_groupsize: int = 256,
) -> Any:
    """Reference PyTorch decoder mapping unsigned codes back to original-basis FP32 weights."""
    import torch

    with torch.no_grad():
        idx = unsigned_codes.to(dtype=torch.long)
        if bits in _UNIFORM_LMAX:
            idx = (idx - 1).clamp(0, level_table.numel() - 1)
        lv = level_table.to(device=idx.device, dtype=torch.float32)
        n, k = idx.shape
        g = k // group_size
        vals = lv[idx].reshape(n, g, group_size)
        sr = s_rel_fp8.to(device=idx.device, dtype=torch.float32).unsqueeze(-1)
        q_int8 = (vals * sr).round().clamp(-127.0, 127.0).reshape(n, k)
        w_rot = q_int8 * s_channel_f32.to(device=idx.device, dtype=torch.float32).unsqueeze(-1)
        h_reg = regular_hadamard(convrot_groupsize, dtype=torch.float32, device=idx.device)
        return convrot_rotate_cols(w_rot, h_reg, convrot_groupsize)


def compute_sqnr_db(ref: Any, hat: Any) -> float:
    """Compute signal-to-quantization-noise ratio in dB using FP64 accumulation."""
    r = ref.detach().double()
    h = hat.detach().double()
    sig = float(r.square().sum().item())
    err = float((r - h).square().sum().item())
    if sig <= 0.0:
        return 0.0
    if err <= 0.0:
        return math.inf
    return -10.0 * math.log10(err / sig)

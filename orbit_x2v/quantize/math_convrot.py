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
_HADAMARD_CACHE: dict[tuple[int, str, str], Any] = {}
_CODEBOOK_CACHE: dict[tuple[int, str], tuple[Any, Any | None]] = {}
_CACHE_MAX_ENTRIES = 32


def regular_hadamard(group_size: int, dtype: Any = None, device: Any = "cpu") -> Any:
    """Return the exact symmetric orthogonal Regular Hadamard matrix ``H_g / sqrt(g)``."""
    import torch

    if group_size < 4 or (group_size & (group_size - 1)) != 0 or (group_size.bit_length() - 1) % 2 != 0:
        raise ValueError(f"ConvRot Regular Hadamard group_size must be a power of 4, got {group_size}")
    if dtype is None:
        dtype = torch.float64
    dev = torch.device(device)
    ckey = (int(group_size), str(dtype), str(dev))
    cached = _HADAMARD_CACHE.get(ckey)
    if cached is not None:
        return cached
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=dtype,
        device=dev,
    )
    h = h4
    cur = 4
    while cur < group_size:
        h = torch.kron(h, h4)
        cur *= 4
    out = h / math.sqrt(group_size)
    if len(_HADAMARD_CACHE) < _CACHE_MAX_ENTRIES:
        _HADAMARD_CACHE[ckey] = out
    return out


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


def _prepare_hessian_fp32(
    hessian: Any,
    damp: float = 0.01,
    *,
    device: Any = None,
    tile: int = 2048,
) -> tuple[Any, Any]:
    """Symmetrize and damp ``H`` directly into one FP32 matrix via bounded FP64 tiles.

    Avoids the ~4 GiB FP64 symmetrization spike for ``k=16384`` while preserving the
    FP64 diagonal/damping statistics and FP64->FP32 rounding of ``prepare_hessian()``.
    """
    import torch

    if hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1] or hessian.shape[0] == 0:
        raise ValueError("Hessian must be a non-empty square 2-D matrix")
    if not math.isfinite(damp) or damp < 0:
        raise ValueError(f"damp must be finite and non-negative, got {damp}")
    k = int(hessian.shape[0])
    dev = torch.device(device) if device is not None else hessian.device
    diag_f64 = hessian.diagonal().to(device="cpu", dtype=torch.float64, copy=True)
    if not bool(torch.isfinite(diag_f64).all().item()):
        raise ValueError("Hessian contains non-finite values")
    dead_cpu = diag_f64 <= 0
    live_cpu = ~dead_cpu
    mean_live = float(
        (torch.where(live_cpu, diag_f64, torch.zeros_like(diag_f64)).sum() / live_cpu.sum().clamp_min(1)).item()
    )
    h_f32 = torch.empty((k, k), device=dev, dtype=torch.float32)
    t_sz = max(1, int(tile))
    for r0 in range(0, k, t_sz):
        r1 = min(r0 + t_sz, k)
        for c0 in range(r0, k, t_sz):
            c1 = min(c0 + t_sz, k)
            a = hessian[r0:r1, c0:c1].to(device=dev, dtype=torch.float64)
            b = a.T if r0 == c0 else hessian[c0:c1, r0:r1].to(device=dev, dtype=torch.float64).T
            if not bool(torch.isfinite(a).all().item()) or (r0 != c0 and not bool(torch.isfinite(b).all().item())):
                raise ValueError("Hessian contains non-finite values")
            sym = (a + b).mul_(0.5).to(dtype=torch.float32)
            del a, b
            h_f32[r0:r1, c0:c1] = sym
            if r0 != c0:
                h_f32[c0:c1, r0:r1] = sym.T
            del sym
    dead = dead_cpu.to(device=dev)
    h_f32.masked_fill_(dead[:, None], 0.0)
    h_f32.masked_fill_(dead[None, :], 0.0)
    diag_damped = torch.where(
        dead_cpu,
        torch.ones_like(diag_f64),
        diag_f64 + float(damp) * mean_live,
    ).to(device=dev, dtype=torch.float32)
    h_f32.diagonal().copy_(diag_damped)
    return h_f32, dead


def convrot_reverse_cholesky(
    hessian: Any,
    damp: float,
    group_size: int,
    *,
    out_dtype: Any = None,
    keep_on_gpu: bool = False,
    device: Any = None,
    return_info: bool = False,
) -> Any:
    """Compute inverse reverse Cholesky factor ``U`` in the exact ConvRot Regular-Hadamard basis.

    Uses CUDA FP32 (with TF32 explicitly disabled and bounded-tile FP64 symmetrization)
    when headroom permits and ``damp >= 1e-3``, falling back to CUDA FP64 and then CPU FP64
    on OOM or numerical failure. Never silently escalates ``damp``.
    """
    import torch

    if out_dtype is None:
        out_dtype = torch.float64
    if device is not None:
        gpu = torch.device(device)
    else:
        gpu = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    def _factor(dev: Any, solve_dtype: Any) -> tuple[Any, Any]:
        if dev.type == "cuda" and solve_dtype == torch.float32:
            h, dead = _prepare_hessian_fp32(hessian, damp=damp, device=dev)
        else:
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
            h_rev = h.flip((0, 1)).contiguous()
            del h
            chol, info = torch.linalg.cholesky_ex(h_rev, check_errors=False)
            del h_rev
            if int(info.item()) != 0:
                raise torch.linalg.LinAlgError(f"cholesky_ex failed with info={int(info.item())}")
            eye = torch.eye(chol.shape[0], dtype=solve_dtype, device=dev)
            inv = torch.linalg.solve_triangular(chol, eye, upper=False)
            del chol, eye
            target_dev = dev if (keep_on_gpu and dev.type == "cuda") else torch.device("cpu")
            u_out = inv.flip((0, 1)).to(device=target_dev, dtype=out_dtype)
            del inv
            if solve_dtype != torch.float64 and not bool(torch.isfinite(u_out).all().item()):
                raise torch.linalg.LinAlgError("FP32 convrot reverse_cholesky produced non-finite inverse")
            return u_out, dead.to(device=target_dev)
        finally:
            if toggle_tf32:
                torch.backends.cuda.matmul.allow_tf32 = prev_mm
                torch.backends.cudnn.allow_tf32 = prev_cudnn

    def _ret(u_out: Any, dead_out: Any, dev_used: str, dt_used: str, reason: str) -> Any:
        if return_info:
            return u_out, dead_out, {"factor_device": dev_used, "factor_dtype": dt_used, "fallback_reason": reason}
        return u_out, dead_out

    fallback_reason = "none"
    with torch.no_grad():
        if gpu.type == "cuda":
            k_bytes_f32 = hessian.numel() * 4
            k_bytes_f64 = hessian.numel() * 8
            free, _ = torch.cuda.mem_get_info(gpu)
            if damp >= 1e-3 and 4 * k_bytes_f32 + (256 << 20) <= free:
                try:
                    u_o, d_o = _factor(gpu, torch.float32)
                    return _ret(u_o, d_o, "cuda", "float32", "none")
                except (torch.linalg.LinAlgError, torch.cuda.OutOfMemoryError) as exc:
                    fallback_reason = f"cuda_fp32:{type(exc).__name__}"
                    torch.cuda.empty_cache()
            else:
                fallback_reason = "low_damp" if damp < 1e-3 else "cuda_fp32_headroom"
            free, _ = torch.cuda.mem_get_info(gpu)
            if 6 * k_bytes_f64 + (256 << 20) <= free:
                try:
                    u_o, d_o = _factor(gpu, torch.float64)
                    return _ret(u_o, d_o, "cuda", "float64", fallback_reason)
                except (torch.linalg.LinAlgError, torch.cuda.OutOfMemoryError) as exc:
                    fallback_reason = f"{fallback_reason}|cuda_fp64:{type(exc).__name__}"
                    torch.cuda.empty_cache()
        u_o, d_o = _factor(torch.device("cpu"), torch.float64)
        return _ret(u_o, d_o, "cpu", "float64", fallback_reason)


def default_asym_codebook(bits: int, *, device: Any = "cpu") -> tuple[Any, Any | None]:
    """Return ``(level_table_sorted_f32, codebook_f32_or_None)`` for grouped W*A8 formats.

    Generates reference tables on CPU once and caches device copies to guarantee exact parity.
    """
    import torch

    dev = torch.device(device)
    ckey = (int(bits), str(dev))
    cached = _CODEBOOK_CACHE.get(ckey)
    if cached is not None:
        return cached

    if bits in _UNIFORM_LMAX:
        lmax = _UNIFORM_LMAX[bits]
        table = torch.arange(-lmax, lmax + 1, dtype=torch.float32, device=dev)
        res: tuple[Any, Any | None] = (table, None)
    elif bits in _CODEBOOK_LEVELS:
        levels = _CODEBOOK_LEVELS[bits]
        cpu_key = (int(bits), "cpu")
        if cpu_key in _CODEBOOK_CACHE:
            cb_cpu = _CODEBOOK_CACHE[cpu_key][0]
        else:
            try:
                from comfy_kitchen.tensor.w4a8_packed import default_w4a8_codebook

                cb_cpu = default_w4a8_codebook(levels, device="cpu").to(dtype=torch.float32).contiguous()
            except Exception:
                half = levels // 2
                probs = torch.linspace(0.5 / levels, 0.5 - 0.5 / levels, half, dtype=torch.float64)
                z = math.sqrt(2.0) * torch.erfinv(2.0 * probs - 1.0)
                full = torch.cat([z, -z.flip(0)])
                full = (full / full.abs().max()).to(dtype=torch.float32)
                cb_cpu, _ = torch.sort(full)
            if len(_CODEBOOK_CACHE) < _CACHE_MAX_ENTRIES:
                _CODEBOOK_CACHE[cpu_key] = (cb_cpu, cb_cpu)
        cb = cb_cpu.to(device=dev) if dev.type != "cpu" else cb_cpu
        res = (cb, cb)
    else:
        raise ValueError(f"Unsupported grouped W*A8 bit width: {bits}")

    if len(_CODEBOOK_CACHE) < _CACHE_MAX_ENTRIES:
        _CODEBOOK_CACHE[ckey] = res
    return res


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
            for it in range(2):
                ql = level_table[q]
                g_scale = (
                    (group_w * ql).sum(-1, keepdim=True)
                    / (ql * ql).sum(-1, keepdim=True).clamp(min=1e-8)
                ).clamp(min=1e-8)
                if it == 0:
                    q = ((group_w / g_scale).round().clamp(-lmax, lmax) + lmax).to(torch.int32)
        else:
            g_scale = amax
            q = _nearest_sorted_idx(group_w / g_scale, level_table)
            for it in range(2):
                ql = level_table[q]
                g_scale = (
                    (group_w * ql).sum(-1, keepdim=True)
                    / (ql * ql).sum(-1, keepdim=True).clamp(min=1e-8)
                ).clamp(min=1e-8)
                if it == 0:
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


_TRITON_LDLQ_KERNEL: Any = None


def _get_triton_ldlq_group_kernel() -> Any:
    global _TRITON_LDLQ_KERNEL
    if _TRITON_LDLQ_KERNEL is not None:
        return _TRITON_LDLQ_KERNEL
    try:
        import triton
        import triton.language as tl
    except ImportError:
        _TRITON_LDLQ_KERNEL = False
        return False

    @triton.jit
    def _ldlq_group_kernel(
        wp_ptr,
        u_ptr,
        s_ch_ptr,
        lv_ptr,
        idx_ptr,
        qhat_ptr,
        err_ptr,
        n_rows,
        stride_wp_j,
        stride_u_r,
        stride_u_c,
        stride_lv_r,
        GROUP_SIZE: tl.constexpr,
        N_LEVELS: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < n_rows
        s_ch = tl.load(s_ch_ptr + rows, mask=rmask, other=1.0).to(tl.float32)

        l_offs = tl.arange(0, BLOCK_L)
        l_mask = l_offs < N_LEVELS
        lv_vals = tl.load(
            lv_ptr + rows[:, None] * stride_lv_r + l_offs[None, :],
            mask=rmask[:, None] & l_mask[None, :],
            other=1e30,
        ).to(tl.float32)
        last_lv = N_LEVELS - 1

        for jj in tl.static_range(GROUP_SIZE):
            w_col = tl.load(wp_ptr + jj * stride_wp_j + rows, mask=rmask, other=0.0).to(tl.float32)
            t_col = w_col / s_ch
            # Exact searchsorted(right=False): count elements strictly < t_col.
            pos = tl.sum(tl.where((lv_vals < t_col[:, None]) & l_mask[None, :], 1, 0), axis=1)
            lo = tl.maximum(pos - 1, 0)
            hi = tl.minimum(pos, last_lv)
            v_lo = tl.load(lv_ptr + rows * stride_lv_r + lo, mask=rmask, other=0.0).to(tl.float32)
            v_hi = tl.load(lv_ptr + rows * stride_lv_r + hi, mask=rmask, other=0.0).to(tl.float32)
            use_hi = tl.abs(t_col - v_hi) < tl.abs(t_col - v_lo)
            idx = tl.where(use_hi, hi, lo).to(tl.int32)
            q_int8 = tl.where(use_hi, v_hi, v_lo)
            q_val = q_int8 * s_ch
            u_jj = tl.load(u_ptr + jj * stride_u_r + jj * stride_u_c).to(tl.float32)
            err = (w_col - q_val) / u_jj
            tl.store(idx_ptr + jj * stride_wp_j + rows, idx, mask=rmask)
            tl.store(qhat_ptr + jj * stride_wp_j + rows, q_val, mask=rmask)
            tl.store(err_ptr + jj * stride_wp_j + rows, err, mask=rmask)
            for kk in tl.static_range(jj + 1, GROUP_SIZE):
                u_jk = tl.load(u_ptr + jj * stride_u_r + kk * stride_u_c).to(tl.float32)
                w_k = tl.load(wp_ptr + kk * stride_wp_j + rows, mask=rmask, other=0.0).to(tl.float32)
                tl.store(wp_ptr + kk * stride_wp_j + rows, w_k - u_jk * err, mask=rmask)

    _TRITON_LDLQ_KERNEL = _ldlq_group_kernel
    return _TRITON_LDLQ_KERNEL


def _quantize_group_ldlq_triton(
    wp_g: Any,
    u_g: Any,
    s_channel: Any,
    lv_g_c: Any,
    idx_g: Any,
    qhat_g: Any,
    err_g: Any,
) -> bool:
    """Run one 16-col group LDLQ sequentially per row in a single fused Triton launch."""
    kernel = _get_triton_ldlq_group_kernel()
    if not kernel or not wp_g.is_cuda:
        return False
    group_size = int(wp_g.shape[0])
    n_rows = int(wp_g.shape[1])
    n_levels = int(lv_g_c.shape[1])
    if group_size != 16 or n_levels > 64:
        return False
    # Kernel assumes unit row-element stride on wp/idx/qhat/err/lv and identical col-stride on wp/idx/qhat/err.
    if (
        wp_g.stride(1) != 1
        or idx_g.stride(1) != 1
        or qhat_g.stride(1) != 1
        or err_g.stride(1) != 1
        or lv_g_c.stride(1) != 1
        or s_channel.stride(0) != 1
        or idx_g.stride(0) != wp_g.stride(0)
        or qhat_g.stride(0) != wp_g.stride(0)
        or err_g.stride(0) != wp_g.stride(0)
    ):
        return False
    block_l = 1 << (n_levels - 1).bit_length()
    block_n = 64
    grid = ((n_rows + block_n - 1) // block_n,)
    kernel[grid](
        wp_g,
        u_g,
        s_channel,
        lv_g_c,
        idx_g,
        qhat_g,
        err_g,
        n_rows,
        wp_g.stride(0),
        u_g.stride(0),
        u_g.stride(1),
        lv_g_c.stride(0),
        GROUP_SIZE=16,
        N_LEVELS=n_levels,
        BLOCK_L=max(8, block_l),
        BLOCK_N=block_n,
        num_warps=4,
    )
    return True


def _run_grouped_w4a8_panel_ldlq_device(
    w_rot: Any,
    u_mat: Any,
    level_table: Any,
    *,
    bits: int,
    group_size: int,
    panel_size: int,
    run_dev: Any,
    use_triton: bool = True,
) -> tuple[Any, Any, Any, Any]:
    """Run panel-blocked ConvRot-basis LDLQ on ``run_dev``, keeping outputs on ``run_dev``."""
    import torch

    with torch.no_grad():
        n, k = w_rot.shape
        groups = k // group_size
        uniform = bits in _UNIFORM_LMAX
        lmax = _UNIFORM_LMAX.get(bits, 0)

        work = w_rot.to(device=run_dev, dtype=torch.float32, copy=True)
        level_table_dev = level_table.to(device=run_dev, dtype=torch.float32)
        # 2% headroom keeps LDLQ-shifted weights inside [-127, 127].
        s_channel = (work.abs().amax(dim=1) * 1.02 / 127.0).clamp(min=1e-8)

        unsigned = torch.empty((n, k), dtype=torch.int32, device=run_dev)
        s_rel = torch.empty((n, groups), dtype=torch.float8_e4m3fn, device=run_dev)
        q_rot_hat = torch.empty((n, k), dtype=torch.float32, device=run_dev)
        last_lv = level_table_dev.numel() - 1

        prev_mm = False
        prev_cudnn = False
        toggle_tf32 = run_dev.type == "cuda"
        if toggle_tf32:
            prev_mm = torch.backends.cuda.matmul.allow_tf32
            prev_cudnn = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        try:
            for p_first in range(0, k, panel_size):
                p_end = min(p_first + panel_size, k)
                plen = p_end - p_first
                u_panel = u_mat[p_first:p_end, p_first:p_end].to(device=run_dev, dtype=torch.float32, copy=True).contiguous()
                wp = work[:, p_first:p_end].T.contiguous()
                errors_t = torch.empty((plen, n), dtype=torch.float32, device=run_dev)
                idx_t = torch.empty((plen, n), dtype=torch.int32, device=run_dev)
                qhat_t = torch.empty((plen, n), dtype=torch.float32, device=run_dev)

                for off in range(0, plen, group_size):
                    g_end = off + group_size
                    g_idx = (p_first + off) // group_size
                    g_w = wp[off:g_end].T.contiguous()
                    g_s_rel, lv_g = pick_group_s_rel_fp8(
                        g_w, s_channel, level_table_dev, uniform=uniform, lmax=lmax
                    )
                    s_rel[:, g_idx] = g_s_rel
                    lv_g_c = lv_g.contiguous()

                    ran_triton = False
                    if use_triton and run_dev.type == "cuda" and group_size == 16:
                        ran_triton = _quantize_group_ldlq_triton(
                            wp[off:g_end],
                            u_panel[off:g_end, off:g_end],
                            s_channel,
                            lv_g_c,
                            idx_t[off:g_end],
                            qhat_t[off:g_end],
                            errors_t[off:g_end],
                        )
                    if not ran_triton:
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
                            if j + 1 < g_end:
                                wp[j + 1 : g_end].addr_(u_panel[j, j + 1 : g_end], err, alpha=-1.0)

                    # One group-level GEMM replaces group_size per-column addr_ launches on the trailing panel.
                    if g_end < plen:
                        wp[g_end:].addmm_(
                            u_panel[off:g_end, g_end:].T,
                            errors_t[off:g_end],
                            alpha=-1.0,
                        )

                unsigned[:, p_first:p_end] = idx_t.T
                q_rot_hat[:, p_first:p_end] = qhat_t.T

                if p_end < k:
                    if run_dev.type == "cuda" and u_mat.device == run_dev:
                        for dest in range(p_end, k, 2048):
                            stop = min(dest + 2048, k)
                            work[:, dest:stop].addmm_(
                                errors_t.T,
                                u_mat[p_first:p_end, dest:stop].to(dtype=torch.float32),
                                alpha=-1.0,
                            )
                    else:
                        for dest in range(p_end, k, 2048):
                            stop = min(dest + 2048, k)
                            cross = u_mat[p_first:p_end, dest:stop].to(device=run_dev, dtype=torch.float32)
                            work[:, dest:stop].addmm_(errors_t.T, cross, alpha=-1.0)
                            del cross
                del u_panel, wp, errors_t, idx_t, qhat_t

            if uniform:
                unsigned.add_(1)
        finally:
            if toggle_tf32:
                torch.backends.cuda.matmul.allow_tf32 = prev_mm
                torch.backends.cudnn.allow_tf32 = prev_cudnn

        return unsigned, s_rel, s_channel.float(), q_rot_hat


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
    unsigned, s_rel, s_channel, q_rot_hat = _run_grouped_w4a8_panel_ldlq_device(
        w_rot_cpu,
        u_mat,
        level_table_cpu,
        bits=bits,
        group_size=group_size,
        panel_size=panel_size,
        run_dev=run_dev,
    )
    return (
        unsigned.to(device="cpu"),
        s_rel.to(device="cpu"),
        s_channel.to(device="cpu"),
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
    """Pack unsigned integer codes ``[N, K]`` into ComfyUI ``int8`` storage (device-native)."""
    try:
        from comfy_kitchen.tensor.w4a8_packed import _pack_codes
    except ImportError:
        return pack_w4a8_codes_pure(unsigned_codes, bits)
    return _pack_codes(unsigned_codes, bits).contiguous()


def pack_w4a8_codes_pure(unsigned_codes: Any, bits: int) -> Any:
    """Pure-PyTorch device-native bit-plane packer matching ``comfy_kitchen.tensor.w4a8_packed._pack_codes``."""
    import torch

    u = unsigned_codes.detach().to(dtype=torch.int32).contiguous()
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
    """Compute signal-to-quantization-noise ratio in dB using chunked FP64 accumulation."""
    import torch

    r0 = ref.detach()
    h0 = hat.detach()
    if r0.ndim >= 2:
        n_rows = int(r0.shape[0])
        cols = max(1, r0.numel() // max(1, n_rows))
        row_chunk = max(1, (8 << 20) // cols)
        sig_acc = torch.zeros((), dtype=torch.float64, device=r0.device)
        err_acc = torch.zeros((), dtype=torch.float64, device=r0.device)
        for s in range(0, n_rows, row_chunk):
            rc = r0[s : s + row_chunk].double()
            hc = h0[s : s + row_chunk].to(device=r0.device, dtype=torch.float64)
            sig_acc = sig_acc + rc.square().sum()
            err_acc = err_acc + (rc - hc).square().sum()
        sig = float(sig_acc.item())
        err = float(err_acc.item())
    else:
        r = r0.double()
        h = h0.to(device=r0.device, dtype=torch.float64)
        sig = float(r.square().sum().item())
        err = float((r - h).square().sum().item())
    if sig <= 0.0:
        return 0.0
    if err <= 0.0:
        return math.inf
    return -10.0 * math.log10(err / sig)

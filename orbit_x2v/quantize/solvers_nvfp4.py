"""Native stock-ComfyUI ``NVFP4`` solvers with optional Four Over Six scale selection and LDLQ.

Exports standard ComfyUI ``TensorCoreNVFP4Layout`` checkpoints (``weight`` U8 packed E2M1,
``weight_scale`` F8_E4M3 cuBLAS-swizzled block scales, ``weight_scale_2`` F32 global scalar,
``comfy_quant={"format": "nvfp4"}``) with zero custom runtime ops and zero SVDQ bypass.

Four Over Six micro-block scale rule is inspired by mit-han-lab/fouroversix (MIT License):
evaluates both ``amax / 6`` and ``amax / 4`` per 16-element micro-block *after* snapping
candidate scales to ``float8_e4m3fn``, choosing the lower squared-error candidate.

Strictly ComfyUI-free and lazy-torch.
"""

from __future__ import annotations

import math
import time
from typing import Any

from .contracts import (
    HessianStats,
    LayerDescriptor,
    MemoryBudget,
    QuantSink,
    QuantizedLayerPayload,
    SolvePlan,
    SolveReport,
    TargetSpec,
    register_solver,
)

F4_E2M1_MAX = 6.0
F8_E4M3_MAX = 448.0
NVFP4_GROUP_SIZE = 16
# Exact positive FP4 E2M1 magnitude levels (code indices 0..7; sign bit is bit 3).
_E2M1_POS_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_ALL_LEVELS = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def to_blocked_scale_layout(input_matrix: Any) -> Any:
    """Arrange ``[rows, cols]`` micro-block scales into cuBLAS 128x4 tiled layout."""
    import torch

    rows, cols = int(input_matrix.shape[0]), int(input_matrix.shape[1])
    n_rb = _ceil_div(rows, 128)
    n_cb = _ceil_div(cols, 4)
    padded_rows = n_rb * 128
    padded_cols = n_cb * 4
    padded = input_matrix
    if (rows, cols) != (padded_rows, padded_cols):
        padded = torch.zeros((padded_rows, padded_cols), device=input_matrix.device, dtype=input_matrix.dtype)
        padded[:rows, :cols] = input_matrix
    blocks = padded.view(n_rb, 128, n_cb, 4).permute(0, 2, 1, 3)
    rearranged = blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)
    return rearranged.reshape(padded_rows, padded_cols).contiguous()


def from_blocked_scale_layout(blocked_matrix: Any, num_rows: int, num_cols: int) -> Any:
    """Reverse cuBLAS 128x4 tiled block-scale layout back to ``[num_rows, num_cols]``."""
    n_rb = _ceil_div(num_rows, 128)
    n_cb = _ceil_div(num_cols, 4)
    padded_rows = n_rb * 128
    padded_cols = n_cb * 4
    step1 = blocked_matrix.reshape(-1, 32, 16)
    step2 = step1.reshape(-1, 32, 4, 4).transpose(1, 2)
    step3 = step2.reshape(n_rb, n_cb, 4, 32, 4)
    step4 = step3.reshape(n_rb, n_cb, 128, 4)
    step5 = step4.permute(0, 2, 1, 3)
    return step5.reshape(padded_rows, padded_cols)[:num_rows, :num_cols].contiguous()


def pack_e2m1_nibbles(codes_u8: Any) -> Any:
    """Pack ``[N, K]`` 4-bit E2M1 codes (values 0..15) into ``[N, K//2]`` uint8 bytes."""
    import torch

    u = codes_u8.to(dtype=torch.uint8).contiguous()
    # Matches comfy_kitchen.quantize_nvfp4(hi_first=True):
    # high nibble = even column, low nibble = odd column.
    hi = (u[:, 0::2] & 0x0F) << 4
    lo = u[:, 1::2] & 0x0F
    return (hi | lo).contiguous()


def unpack_e2m1_nibbles(packed_u8: Any, k: int) -> Any:
    """Unpack ``[N, K//2]`` uint8 bytes into ``[N, K]`` 4-bit E2M1 code indices (0..15)."""
    import torch

    p = packed_u8.view(torch.uint8).contiguous()
    hi = (p >> 4) & 0x0F
    lo = p & 0x0F
    return torch.stack([hi, lo], dim=-1).reshape(p.shape[0], k).to(torch.long)


def _quantize_vals_to_e2m1(vals: Any, pos_levels: Any) -> tuple[Any, Any]:
    """Quantize FP32 values to nearest symmetric E2M1 code indices (0..15) and decoded FP32."""
    import torch

    neg = vals < 0
    mag = vals.abs()
    # Exact tie-to-even midpoints for [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0].
    # Use searchsorted + nearest-distance compare matching IEEE round-to-nearest.
    pos = torch.searchsorted(pos_levels, mag.contiguous())
    last = pos_levels.numel() - 1
    lo = (pos - 1).clamp(0, last)
    hi = pos.clamp(0, last)
    v_lo = pos_levels[lo]
    v_hi = pos_levels[hi]
    d_lo = (mag - v_lo).abs()
    d_hi = (mag - v_hi).abs()
    # IEEE round-to-nearest ties-to-even (even code index wins on exact midpoint).
    tie = d_hi == d_lo
    use_hi = (d_hi < d_lo) | (tie & ((lo & 1) == 1))
    idx_pos = torch.where(use_hi, hi, lo).to(torch.uint8)
    val_pos = torch.where(use_hi, v_hi, v_lo)
    codes = idx_pos | (neg.to(torch.uint8) << 3)
    decoded = torch.where(neg, -val_pos, val_pos)
    return codes, decoded


def _pick_nvfp4_block_scale(
    group_w: Any,
    global_scale: Any,
    pos_levels: Any,
    *,
    scale_rule: str,
) -> tuple[Any, Any, Any, Any]:
    """Choose per-16-element ``float8_e4m3fn`` scale for ``group_w [N, 16]``.

    When ``scale_rule="four_over_six"``, tests BOTH ``amax/6`` and ``amax/4`` AFTER
    snapping each candidate scale to ``float8_e4m3fn`` (stored representation), picking
    whichever produces lower squared reconstruction error in original weight space.

    Returns ``(block_scale_fp8, codes_u8, decoded_f32, eff_scale_f32)``.
    """
    import torch

    g_s = global_scale.float().clamp(min=1e-12)
    amax = group_w.abs().amax(dim=-1, keepdim=True)  # [N, 1]

    def _eval_div(divisor: float) -> tuple[Any, Any, Any, Any, Any]:
        raw_s = (amax / (divisor * g_s)).clamp(max=F8_E4M3_MAX)
        s_fp8 = raw_s.to(torch.float8_e4m3fn)
        zero_s = s_fp8.float() == 0.0
        eff_raw = s_fp8.float() * g_s
        eff_safe = torch.where(zero_s, torch.ones_like(eff_raw), eff_raw)
        normed = group_w / eff_safe
        codes, q_norm = _quantize_vals_to_e2m1(normed, pos_levels)
        dec = q_norm * eff_raw
        dec = torch.where(zero_s, torch.zeros_like(dec), dec)
        codes = torch.where(zero_s, torch.zeros_like(codes), codes)
        err = (dec - group_w).pow_(2).sum(dim=-1)
        return s_fp8.squeeze(-1), codes, dec, eff_raw.squeeze(-1), err

    s6, c6, d6, e6, err6 = _eval_div(6.0)
    if scale_rule == "standard":
        return s6, c6, d6, e6

    if scale_rule != "four_over_six":
        raise ValueError(f"Unsupported NVFP4 scale_rule={scale_rule!r}; expected 'standard' or 'four_over_six'")

    s4, c4, d4, e4, err4 = _eval_div(4.0)
    use4 = err4 < err6
    s_best = torch.where(use4, s4, s6)
    c_best = torch.where(use4.unsqueeze(-1), c4, c6)
    d_best = torch.where(use4.unsqueeze(-1), d4, d6)
    e_best = torch.where(use4, e4, e6)
    return s_best, c_best, d_best, e_best


def _original_basis_reverse_cholesky(
    hessian: Any,
    damp: float,
    *,
    out_dtype: Any = None,
    keep_on_gpu: bool = False,
    device: Any = None,
) -> tuple[Any, Any]:
    """Compute inverse reverse Cholesky factor ``U`` in the *original* input basis."""
    import torch
    from .math_convrot import prepare_hessian

    if out_dtype is None:
        out_dtype = torch.float64
    gpu = (
        torch.device(device)
        if device is not None
        else (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
    )

    def _factor(dev: Any, solve_dtype: Any) -> tuple[Any, Any]:
        h, dead = prepare_hessian(hessian, damp=damp, device=dev)
        if solve_dtype != torch.float64:
            h = h.to(dtype=solve_dtype)
        toggle_tf32 = dev.type == "cuda" and solve_dtype == torch.float32
        prev_mm = prev_cudnn = False
        if toggle_tf32:
            prev_mm = torch.backends.cuda.matmul.allow_tf32
            prev_cudnn = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        try:
            chol = torch.linalg.cholesky(h.flip((0, 1)))
            del h
            eye = torch.eye(chol.shape[0], dtype=solve_dtype, device=dev)
            inv = torch.linalg.solve_triangular(chol, eye, upper=False)
            del chol, eye
            tdev = dev if (keep_on_gpu and dev.type == "cuda") else torch.device("cpu")
            u_out = inv.flip((0, 1)).to(device=tdev, dtype=out_dtype)
            del inv
            if solve_dtype != torch.float64 and not torch.isfinite(u_out).all():
                raise torch.linalg.LinAlgError("FP32 reverse_cholesky produced non-finite inverse")
            return u_out, dead.to(device=tdev)
        finally:
            if toggle_tf32:
                torch.backends.cuda.matmul.allow_tf32 = prev_mm
                torch.backends.cudnn.allow_tf32 = prev_cudnn

    with torch.no_grad():
        if gpu.type == "cuda":
            free, _ = torch.cuda.mem_get_info(gpu)
            if damp >= 1e-3 and 5 * hessian.numel() * 4 + hessian.numel() * 8 + (128 << 20) <= free:
                try:
                    return _factor(gpu, torch.float32)
                except (torch.linalg.LinAlgError, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info(gpu)
            if 7 * hessian.numel() * 8 + (128 << 20) <= free:
                try:
                    return _factor(gpu, torch.float64)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
        return _factor(torch.device("cpu"), torch.float64)


def dequantize_nvfp4_reference(
    qdata_u8: Any,
    block_scale_blocked: Any,
    global_scale: Any,
    out_features: int,
    in_features: int,
) -> Any:
    """Reference PyTorch NVFP4 decoder matching ``TensorCoreNVFP4Layout.dequantize``."""
    import torch

    with torch.no_grad():
        codes = unpack_e2m1_nibbles(qdata_u8, in_features)
        lut = torch.tensor(_E2M1_ALL_LEVELS, dtype=torch.float32, device=codes.device)
        vals = lut[codes].reshape(out_features, in_features // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE)
        unblocked = from_blocked_scale_layout(
            block_scale_blocked.to(device=codes.device), out_features, in_features // NVFP4_GROUP_SIZE
        ).float()
        gs = global_scale.to(device=codes.device, dtype=torch.float32).reshape(())
        return (vals * (unblocked * gs).unsqueeze(-1)).reshape(out_features, in_features)


def run_nvfp4_panel_ldlq(
    w_cpu: Any,
    u_mat: Any,
    *,
    scale_rule: str = "four_over_six",
    panel_size: int = 128,
    run_dev: Any,
) -> tuple[Any, Any, Any, Any]:
    """Run original-basis panel-blocked LDLQ on NVFP4 E2M1 using exact decoded feedback.

    Returns ``(packed_u8_cpu, blocked_scale_fp8_cpu, global_scale_f32_cpu, w_hat_f32_cpu)``.
    """
    import torch

    with torch.no_grad():
        n, k = int(w_cpu.shape[0]), int(w_cpu.shape[1])
        groups = k // NVFP4_GROUP_SIZE
        work = w_cpu.to(device=run_dev, dtype=torch.float32, copy=True)
        # Global scale computed from original weights with 2% headroom for LDLQ shifts.
        global_scale = (work.abs().amax() * 1.02 / (F8_E4M3_MAX * F4_E2M1_MAX)).clamp(min=1e-12)
        pos_levels = torch.tensor(_E2M1_POS_LEVELS, dtype=torch.float32, device=run_dev)

        codes_all = torch.empty((n, k), dtype=torch.uint8, device=run_dev)
        bscale_raw = torch.empty((n, groups), dtype=torch.float8_e4m3fn, device=run_dev)
        w_hat = torch.empty((n, k), dtype=torch.float32, device=run_dev)

        for p_first in range(0, k, panel_size):
            p_end = min(p_first + panel_size, k)
            plen = p_end - p_first
            u_panel = u_mat[p_first:p_end, p_first:p_end].to(device=run_dev, dtype=torch.float32, copy=True)
            wp = work[:, p_first:p_end].T.contiguous()  # [plen, N]
            errors_t = torch.empty((plen, n), dtype=torch.float32, device=run_dev)
            codes_t = torch.empty((plen, n), dtype=torch.uint8, device=run_dev)
            qhat_t = torch.empty((plen, n), dtype=torch.float32, device=run_dev)

            for off in range(0, plen, NVFP4_GROUP_SIZE):
                g_idx = (p_first + off) // NVFP4_GROUP_SIZE
                g_w = wp[off : off + NVFP4_GROUP_SIZE].T.contiguous()  # [N, 16]
                s_fp8, _c_init, _d_init, eff_s = _pick_nvfp4_block_scale(
                    g_w, global_scale, pos_levels, scale_rule=scale_rule
                )
                bscale_raw[:, g_idx] = s_fp8
                zero_s = s_fp8.float() == 0.0
                eff_col = torch.where(zero_s, torch.ones_like(eff_s), eff_s)

                for jj in range(NVFP4_GROUP_SIZE):
                    j = off + jj
                    w_col = wp[j]
                    c_j, q_norm = _quantize_vals_to_e2m1(w_col / eff_col, pos_levels)
                    q_val = q_norm * eff_s
                    q_val = torch.where(zero_s, torch.zeros_like(q_val), q_val)
                    c_j = torch.where(zero_s, torch.zeros_like(c_j), c_j)
                    codes_t[j] = c_j
                    qhat_t[j] = q_val
                    err = (w_col - q_val) / u_panel[j, j]
                    errors_t[j] = err
                    if j + 1 < plen:
                        wp[j + 1 :].addr_(u_panel[j, j + 1 :], err, alpha=-1.0)

            codes_all[:, p_first:p_end] = codes_t.T
            w_hat[:, p_first:p_end] = qhat_t.T

            if p_end < k:
                if run_dev.type == "cuda" and u_mat.device == run_dev:
                    work[:, p_end:].addmm_(errors_t.T, u_mat[p_first:p_end, p_end:], alpha=-1.0)
                else:
                    for dest in range(p_end, k, 2048):
                        stop = min(dest + 2048, k)
                        cross = u_mat[p_first:p_end, dest:stop].to(device=run_dev, dtype=torch.float32)
                        work[:, dest:stop].addmm_(errors_t.T, cross, alpha=-1.0)
                        del cross
            del u_panel, wp, errors_t, codes_t, qhat_t

        packed_u8 = pack_e2m1_nibbles(codes_all.cpu())
        blocked_s = to_blocked_scale_layout(bscale_raw.cpu())
        return packed_u8, blocked_s, global_scale.detach().cpu().reshape(()), w_hat.cpu()


def _nvfp4_emit(
    plan: SolvePlan,
    sink: QuantSink,
    packed_u8: Any,
    blocked_s: Any,
    global_scale: Any,
    sqnr_db: float,
) -> None:
    cq = {"format": "nvfp4"}
    sink.emit(
        QuantizedLayerPayload(
            layer_name=plan.layer.name,
            fmt="nvfp4",
            tensors={
                "weight": (packed_u8, "U8"),
                "weight_scale": (blocked_s, "F8_E4M3"),
                "weight_scale_2": (global_scale, "F32"),
            },
            layer_meta=cq,
            comfy_quant=cq,
            sqnr_db=sqnr_db,
        )
    )


class NVFP4RTNSolver:
    """Native stock-ComfyUI NVFP4 RTN solver supporting ``standard`` or ``four_over_six`` block scales."""

    name = "nvfp4_rtn"
    version = "1.0.0"
    requires_hessian = False
    supported_formats: tuple[str, ...] = ("nvfp4",)

    def __init__(self, *, scale_rule: str = "four_over_six") -> None:
        if scale_rule not in ("standard", "four_over_six"):
            raise ValueError(f"Unsupported NVFP4 scale_rule={scale_rule!r}")
        self.scale_rule = scale_rule

    def plan(self, layer: LayerDescriptor, target: TargetSpec, budget: MemoryBudget) -> SolvePlan:
        if target.fmt != "nvfp4":
            raise ValueError(f"{self.name} only supports format 'nvfp4', got {target.fmt!r}")
        if layer.in_features % NVFP4_GROUP_SIZE != 0:
            raise ValueError(f"Layer {layer.name}: in_features={layer.in_features} not divisible by 16")
        est_vram = 4 * layer.num_elements * 4 + (64 << 20)
        run_dev = "cuda" if (budget.usable_vram_bytes > 0 and est_vram <= budget.usable_vram_bytes) else "cpu"
        return SolvePlan(
            layer=layer,
            target=target,
            solver_name=self.name,
            solver_version=self.version,
            requires_hessian=False,
            panel_size=max(NVFP4_GROUP_SIZE, (target.preferred_panel_size // NVFP4_GROUP_SIZE) * NVFP4_GROUP_SIZE),
            factor_device="cpu",
            run_device=run_dev,
            estimated_vram_bytes=est_vram if run_dev == "cuda" else 0,
            estimated_ram_bytes=layer.num_elements * 4 + (64 << 20),
            basis="original",
            notes=f"scale_rule={self.scale_rule}",
        )

    def solve(
        self,
        weights: Any,
        stats: HessianStats | None,
        plan: SolvePlan,
        sink: QuantSink,
    ) -> SolveReport:
        del stats
        import torch
        from .math_convrot import compute_sqnr_db

        t0 = time.perf_counter()
        use_cuda = torch.cuda.is_available() and plan.run_device == "cuda"
        dev = torch.device("cuda", torch.cuda.current_device()) if use_cuda else torch.device("cpu")
        with torch.no_grad():
            w = weights.detach().to(device=dev, dtype=torch.float32)
            n, k = int(w.shape[0]), int(w.shape[1])
            groups = k // NVFP4_GROUP_SIZE
            global_scale = (w.abs().amax() / (F8_E4M3_MAX * F4_E2M1_MAX)).clamp(min=1e-12)
            pos_levels = torch.tensor(_E2M1_POS_LEVELS, dtype=torch.float32, device=dev)

            gw = w.reshape(n * groups, NVFP4_GROUP_SIZE)
            s_fp8, c_u8, dec, _eff = _pick_nvfp4_block_scale(
                gw, global_scale, pos_levels, scale_rule=self.scale_rule
            )
            w_hat = dec.reshape(n, k)
            sqnr_db = compute_sqnr_db(w, w_hat)
            packed_u8 = pack_e2m1_nibbles(c_u8.reshape(n, k).cpu())
            blocked_s = to_blocked_scale_layout(s_fp8.reshape(n, groups).cpu())
            gs_cpu = global_scale.detach().cpu().reshape(())

        _nvfp4_emit(plan, sink, packed_u8, blocked_s, gs_cpu, sqnr_db)
        return SolveReport(
            layer_name=plan.layer.name,
            solver_name=self.name,
            solver_version=self.version,
            fmt="nvfp4",
            sqnr_db=sqnr_db,
            elapsed_s=time.perf_counter() - t0,
            factor_device="cpu",
            run_device=dev.type,
            panel_size=plan.panel_size,
            extra={"scale_rule": self.scale_rule},
        )


class NVFP4LDLQSolver:
    """Original-basis panel-blocked LDLQ solver exporting stock-ComfyUI NVFP4 (zero SVDQ bypass)."""

    name = "nvfp4_ldlq"
    version = "1.0.0"
    requires_hessian = True
    supported_formats: tuple[str, ...] = ("nvfp4",)

    def __init__(self, *, scale_rule: str = "four_over_six") -> None:
        if scale_rule not in ("standard", "four_over_six"):
            raise ValueError(f"Unsupported NVFP4 scale_rule={scale_rule!r}")
        self.scale_rule = scale_rule

    def plan(self, layer: LayerDescriptor, target: TargetSpec, budget: MemoryBudget) -> SolvePlan:
        if target.fmt != "nvfp4":
            raise ValueError(f"{self.name} only supports format 'nvfp4', got {target.fmt!r}")
        if layer.in_features % NVFP4_GROUP_SIZE != 0:
            raise ValueError(f"Layer {layer.name}: in_features={layer.in_features} not divisible by 16")
        k, n = int(layer.in_features), int(layer.out_features)
        factor_peak = 4 * k * k * 4 + k * k * 8 + (128 << 20)
        panel_bytes = 4 * n * k * 4 + (64 << 20)
        usable_vram = budget.usable_vram_bytes
        factor_dev = "cuda" if (usable_vram > 0 and factor_peak <= usable_vram) else "cpu"
        run_dev = "cuda" if (usable_vram > 0 and panel_bytes <= usable_vram) else "cpu"
        panel_size = max(NVFP4_GROUP_SIZE, (target.preferred_panel_size // NVFP4_GROUP_SIZE) * NVFP4_GROUP_SIZE)
        panel_size = min(panel_size, k)
        return SolvePlan(
            layer=layer,
            target=target,
            solver_name=self.name,
            solver_version=self.version,
            requires_hessian=True,
            panel_size=panel_size,
            factor_device=factor_dev,
            run_device=run_dev,
            estimated_vram_bytes=max(factor_peak if factor_dev == "cuda" else 0, panel_bytes if run_dev == "cuda" else 0),
            estimated_ram_bytes=k * k * 8 + n * k * 4 + (256 << 20),
            basis="original",
            notes=f"scale_rule={self.scale_rule}, damp={target.damp}",
        )

    def solve(
        self,
        weights: Any,
        stats: HessianStats | None,
        plan: SolvePlan,
        sink: QuantSink,
    ) -> SolveReport:
        import torch
        from .math_convrot import compute_sqnr_db

        if stats is None:
            raise ValueError(f"{self.name} requires HessianStats for layer {plan.layer.name!r}")

        t0 = time.perf_counter()
        use_cuda = torch.cuda.is_available() and plan.run_device == "cuda"
        run_dev = torch.device("cuda", torch.cuda.current_device()) if use_cuda else torch.device("cpu")
        factor_dev = (
            torch.device("cuda", torch.cuda.current_device())
            if (torch.cuda.is_available() and plan.factor_device == "cuda")
            else torch.device("cpu")
        )
        u_cached = stats.extra.get("u_cached") if stats.extra else None
        if u_cached is not None:
            u_mat, dead_mask = u_cached
        else:
            keep_on_gpu = use_cuda and (stats.matrix.numel() * 8 + (512 << 20) <= torch.cuda.mem_get_info(run_dev)[0])
            u_mat, dead_mask = _original_basis_reverse_cholesky(
                stats.matrix,
                damp=plan.target.damp,
                out_dtype=torch.float32 if keep_on_gpu else torch.float64,
                keep_on_gpu=keep_on_gpu,
                device=factor_dev,
            )

        dead_count = int(dead_mask.sum().item()) if dead_mask is not None else 0
        w_cpu = weights.detach().to(device="cpu", dtype=torch.float32)
        packed_u8, blocked_s, gs_cpu, w_hat = run_nvfp4_panel_ldlq(
            w_cpu,
            u_mat,
            scale_rule=self.scale_rule,
            panel_size=plan.panel_size,
            run_dev=run_dev,
        )
        sqnr_db = compute_sqnr_db(w_cpu, w_hat)
        _nvfp4_emit(plan, sink, packed_u8, blocked_s, gs_cpu, sqnr_db)
        return SolveReport(
            layer_name=plan.layer.name,
            solver_name=self.name,
            solver_version=self.version,
            fmt="nvfp4",
            sqnr_db=sqnr_db,
            dead_channels=dead_count,
            damp=plan.target.damp,
            elapsed_s=time.perf_counter() - t0,
            factor_device=factor_dev.type,
            run_device=run_dev.type,
            panel_size=plan.panel_size,
            extra={"scale_rule": self.scale_rule},
        )


register_solver(NVFP4RTNSolver.name, NVFP4RTNSolver)
register_solver(NVFP4LDLQSolver.name, NVFP4LDLQSolver)

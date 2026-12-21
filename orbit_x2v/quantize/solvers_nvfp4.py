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


SUPPORTED_NVFP4_SCALE_RULES: tuple[str, ...] = ("standard", "four_over_six", "four_over_six_ulp")
_E4M3_MAX_FINITE_BITS = 0x7E


def _e4m3_ulp_neighbor(s_fp8: Any, delta: int) -> Any:
    """Shift non-negative ``float8_e4m3fn`` values by ``delta`` finite ULP steps."""
    import torch

    raw = s_fp8.view(torch.uint8).to(torch.int32)
    shifted = (raw + int(delta)).clamp(0, _E4M3_MAX_FINITE_BITS).to(torch.uint8)
    return shifted.view(torch.float8_e4m3fn)


def _pick_nvfp4_block_scale(
    group_w: Any,
    global_scale: Any,
    pos_levels: Any,
    *,
    scale_rule: str,
) -> tuple[Any, Any, Any, Any]:
    """Choose per-16-element ``float8_e4m3fn`` scale for ``group_w [N, 16]``.

    - ``"standard"``: ``amax / 6`` snapped to ``float8_e4m3fn``.
    - ``"four_over_six"``: lower squared error of snapped ``amax / 6`` vs ``amax / 4``.
    - ``"four_over_six_ulp"``: lower squared error across ``{amax/6, amax/4}`` and their
      ``±1 ULP`` finite ``float8_e4m3fn`` neighbors (strictly preserves both original candidates).

    Returns ``(block_scale_fp8, codes_u8, decoded_f32, eff_scale_f32)``.
    """
    import torch

    g_s = global_scale.float().clamp(min=1e-12)
    amax = group_w.abs().amax(dim=-1, keepdim=True)  # [N, 1]

    def _eval_fp8_scale(s_fp8: Any) -> tuple[Any, Any, Any, Any, Any]:
        zero_s = s_fp8.float() == 0.0
        eff_raw = s_fp8.float() * g_s
        eff_safe = torch.where(zero_s, torch.ones_like(eff_raw), eff_raw)
        normed = group_w / eff_safe
        codes, q_norm = _quantize_vals_to_e2m1(normed, pos_levels)
        dec = q_norm * eff_raw
        dec = torch.where(zero_s, torch.zeros_like(dec), dec)
        codes = torch.where(zero_s, torch.zeros_like(codes), codes)
        err = (dec.double() - group_w.double()).pow(2).sum(dim=-1)
        return s_fp8.squeeze(-1), codes, dec, eff_raw.squeeze(-1), err

    s6_fp8 = (amax / (6.0 * g_s)).clamp(max=F8_E4M3_MAX).to(torch.float8_e4m3fn)
    best_s, best_c, best_d, best_e, best_err = _eval_fp8_scale(s6_fp8)
    if scale_rule == "standard":
        return best_s, best_c, best_d, best_e

    if scale_rule not in ("four_over_six", "four_over_six_ulp"):
        raise ValueError(
            f"Unsupported NVFP4 scale_rule={scale_rule!r}; expected one of {SUPPORTED_NVFP4_SCALE_RULES}"
        )

    s4_fp8 = (amax / (4.0 * g_s)).clamp(max=F8_E4M3_MAX).to(torch.float8_e4m3fn)
    cand_list = [s4_fp8]
    if scale_rule == "four_over_six_ulp":
        cand_list.extend(
            [
                _e4m3_ulp_neighbor(s6_fp8, -1),
                _e4m3_ulp_neighbor(s6_fp8, 1),
                _e4m3_ulp_neighbor(s4_fp8, -1),
                _e4m3_ulp_neighbor(s4_fp8, 1),
            ]
        )

    for c_fp8 in cand_list:
        cs, cc, cd, ce, cerr = _eval_fp8_scale(c_fp8)
        better = cerr < best_err
        best_err = torch.where(better, cerr, best_err)
        best_s = torch.where(better, cs, best_s)
        best_c = torch.where(better.unsqueeze(-1), cc, best_c)
        best_d = torch.where(better.unsqueeze(-1), cd, best_d)
        best_e = torch.where(better, ce, best_e)
    return best_s, best_c, best_d, best_e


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
    group_perm: Any = None,
) -> tuple[Any, Any, Any, Any]:
    """Run original-basis panel-blocked LDLQ on NVFP4 E2M1 using exact decoded feedback.

    If ``group_perm`` (1-D index tensor over 16-column micro-block groups) is provided,
    ``w_cpu`` and ``u_mat`` must already be in permuted group order; codes, block scales,
    and reconstructed weights are unpermuted back to original column order before packing.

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

        codes_cpu = codes_all.cpu()
        bscale_cpu = bscale_raw.cpu()
        w_hat_cpu = w_hat.cpu()
        if group_perm is not None:
            inv_g = torch.argsort(group_perm.detach().cpu())
            inv_c = (
                inv_g.unsqueeze(-1) * NVFP4_GROUP_SIZE
                + torch.arange(NVFP4_GROUP_SIZE, dtype=inv_g.dtype)
            ).reshape(-1)
            codes_cpu = codes_cpu[:, inv_c].contiguous()
            bscale_cpu = bscale_cpu[:, inv_g].contiguous()
            w_hat_cpu = w_hat_cpu[:, inv_c].contiguous()

        packed_u8 = pack_e2m1_nibbles(codes_cpu)
        blocked_s = to_blocked_scale_layout(bscale_cpu)
        return packed_u8, blocked_s, global_scale.detach().cpu().reshape(()), w_hat_cpu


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
    """Native stock-ComfyUI row-chunked NVFP4 RTN solver with ``standard`` / ``four_over_six`` / ``four_over_six_ulp``."""

    name = "nvfp4_rtn"
    version = "1.1.0"
    requires_hessian = False
    supported_formats: tuple[str, ...] = ("nvfp4",)

    def __init__(self, *, scale_rule: str = "four_over_six", row_chunk: int = 1024) -> None:
        if scale_rule not in SUPPORTED_NVFP4_SCALE_RULES:
            raise ValueError(
                f"Unsupported NVFP4 scale_rule={scale_rule!r}; expected one of {SUPPORTED_NVFP4_SCALE_RULES}"
            )
        self.scale_rule = scale_rule
        self.row_chunk = max(1, int(row_chunk))

    def plan(self, layer: LayerDescriptor, target: TargetSpec, budget: MemoryBudget) -> SolvePlan:
        if target.fmt != "nvfp4":
            raise ValueError(f"{self.name} only supports format 'nvfp4', got {target.fmt!r}")
        if layer.in_features % NVFP4_GROUP_SIZE != 0:
            raise ValueError(f"Layer {layer.name}: in_features={layer.in_features} not divisible by 16")
        chunk_rows = min(int(layer.out_features), self.row_chunk)
        # Account for searchsorted's 3 live int64 tensors (24 B/el) + FP32 candidates/outputs.
        est_vram = chunk_rows * int(layer.in_features) * 48 + (64 << 20)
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
            estimated_ram_bytes=layer.num_elements * 4 + chunk_rows * int(layer.in_features) * 48 + (64 << 20),
            basis="original",
            notes=f"scale_rule={self.scale_rule}, row_chunk={chunk_rows}",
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

        t0 = time.perf_counter()
        use_cuda = torch.cuda.is_available() and plan.run_device == "cuda"
        dev = torch.device("cuda", torch.cuda.current_device()) if use_cuda else torch.device("cpu")
        with torch.no_grad():
            w_cpu = weights.detach().to(device="cpu", dtype=torch.float32)
            n, k = int(w_cpu.shape[0]), int(w_cpu.shape[1])
            groups = k // NVFP4_GROUP_SIZE
            # Pass 1: unique global scale over the entire matrix (chunk-invariant).
            amax_all = 0.0
            for r0 in range(0, n, self.row_chunk):
                r1 = min(r0 + self.row_chunk, n)
                chunk = w_cpu[r0:r1]
                if not bool(torch.isfinite(chunk).all().item()):
                    raise ValueError(
                        f"Non-finite weights encountered in {plan.layer.name!r} rows [{r0}:{r1})"
                    )
                val = float(chunk.abs().amax().item())
                if val > amax_all:
                    amax_all = val
            global_scale_cpu = torch.tensor(amax_all / (F8_E4M3_MAX * F4_E2M1_MAX), dtype=torch.float32).clamp(min=1e-12)
            global_scale_dev = global_scale_cpu.to(device=dev)
            pos_levels = torch.tensor(_E2M1_POS_LEVELS, dtype=torch.float32, device=dev)

            packed_u8 = torch.empty((n, k // 2), dtype=torch.uint8)
            bscale_raw = torch.empty((n, groups), dtype=torch.float8_e4m3fn)
            sig_sum = 0.0
            err_sum = 0.0

            # Pass 2: row-chunked quantization with exact FP64 SQNR accumulation.
            for r0 in range(0, n, self.row_chunk):
                r1 = min(r0 + self.row_chunk, n)
                rc = r1 - r0
                wc = w_cpu[r0:r1].to(device=dev, dtype=torch.float32)
                gw = wc.reshape(rc * groups, NVFP4_GROUP_SIZE)
                s_fp8, c_u8, dec, _eff = _pick_nvfp4_block_scale(
                    gw, global_scale_dev, pos_levels, scale_rule=self.scale_rule
                )
                w_hat_c = dec.reshape(rc, k)
                sig_sum += float(wc.double().square().sum().item())
                err_sum += float((wc - w_hat_c).double().square().sum().item())
                packed_u8[r0:r1] = pack_e2m1_nibbles(c_u8.reshape(rc, k).cpu())
                bscale_raw[r0:r1] = s_fp8.reshape(rc, groups).cpu()
                del wc, gw, s_fp8, c_u8, dec, w_hat_c

            blocked_s = to_blocked_scale_layout(bscale_raw)
            sqnr_db = (0.0 if sig_sum <= 0.0 else (math.inf if err_sum <= 0.0 else -10.0 * math.log10(err_sum / sig_sum)))

        _nvfp4_emit(plan, sink, packed_u8, blocked_s, global_scale_cpu.reshape(()), sqnr_db)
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
            extra={"scale_rule": self.scale_rule, "row_chunk": self.row_chunk},
        )


class NVFP4LDLQSolver:
    """Original-basis panel-blocked LDLQ solver exporting stock-ComfyUI NVFP4 (zero SVDQ bypass)."""

    name = "nvfp4_ldlq"
    version = "1.1.0"
    requires_hessian = True
    supported_formats: tuple[str, ...] = ("nvfp4",)

    def __init__(
        self,
        *,
        scale_rule: str = "four_over_six",
        group_act_order: bool = False,
        zero_dead_channels: bool = True,
    ) -> None:
        if scale_rule not in SUPPORTED_NVFP4_SCALE_RULES:
            raise ValueError(
                f"Unsupported NVFP4 scale_rule={scale_rule!r}; expected one of {SUPPORTED_NVFP4_SCALE_RULES}"
            )
        self.scale_rule = scale_rule
        self.group_act_order = bool(group_act_order)
        self.zero_dead_channels = bool(zero_dead_channels)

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
            notes=f"scale_rule={self.scale_rule}, group_act_order={self.group_act_order}, damp={target.damp}",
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
        w_cpu = weights.detach().to(device="cpu", dtype=torch.float32)
        k = int(w_cpu.shape[1])

        u_cached = stats.extra.get("u_cached") if stats.extra else None
        group_perm = None
        if u_cached is not None:
            if not isinstance(u_cached, dict):
                raise ValueError(
                    f"u_cached for {plan.layer.name!r} must be a metadata-tagged dict {{'u', 'dead', 'meta'}}"
                )
            meta = u_cached.get("meta") or {}
            expected = {
                "basis": "original",
                "k": k,
                "damp": float(plan.target.damp),
                "group_act_order": self.group_act_order,
            }
            for mk, mv in expected.items():
                if meta.get(mk) != mv:
                    raise ValueError(
                        f"u_cached metadata mismatch for {plan.layer.name!r}: {mk}={meta.get(mk)!r} != {mv!r}"
                    )
            u_mat, dead_mask = u_cached["u"], u_cached.get("dead")
            if tuple(u_mat.shape) != (k, k):
                raise ValueError(
                    f"u_cached['u'] shape mismatch for {plan.layer.name!r}: {tuple(u_mat.shape)} != {(k, k)}"
                )
            if dead_mask is not None and tuple(dead_mask.shape) != (k,):
                raise ValueError(
                    f"u_cached['dead'] shape mismatch for {plan.layer.name!r}: {tuple(dead_mask.shape)} != {(k,)}"
                )
            group_perm = meta.get("group_perm")
            if self.group_act_order:
                n_groups = k // NVFP4_GROUP_SIZE
                if group_perm is None:
                    raise ValueError(
                        f"u_cached missing 'group_perm' for {plan.layer.name!r} with group_act_order=True"
                    )
                gp_cpu = group_perm.detach().to(device="cpu")
                if gp_cpu.ndim != 1 or gp_cpu.numel() != n_groups or gp_cpu.is_floating_point() or gp_cpu.dtype == torch.bool:
                    raise ValueError(
                        f"u_cached['group_perm'] invalid shape/dtype for {plan.layer.name!r}: {tuple(gp_cpu.shape)} {gp_cpu.dtype}"
                    )
                if not bool(torch.equal(torch.sort(gp_cpu.to(torch.int64)).values, torch.arange(n_groups, dtype=torch.int64))):
                    raise ValueError(
                        f"u_cached['group_perm'] is not a valid permutation of 0..{n_groups - 1} for {plan.layer.name!r}"
                    )
                group_perm = gp_cpu.to(torch.int64)
        else:
            h_mat = stats.matrix
            if self.group_act_order:
                n_groups = k // NVFP4_GROUP_SIZE
                g_diag = h_mat.detach().diagonal().to(device="cpu", dtype=torch.float64).reshape(n_groups, NVFP4_GROUP_SIZE).sum(dim=1)
                group_perm = torch.argsort(g_diag, descending=True)
                col_perm = (
                    group_perm.unsqueeze(-1) * NVFP4_GROUP_SIZE
                    + torch.arange(NVFP4_GROUP_SIZE, dtype=group_perm.dtype)
                ).reshape(-1)
                h_mat = h_mat.detach().cpu()[col_perm][:, col_perm].contiguous()
            keep_on_gpu = use_cuda and (h_mat.numel() * 8 + (512 << 20) <= torch.cuda.mem_get_info(run_dev)[0])
            u_mat, dead_mask = _original_basis_reverse_cholesky(
                h_mat,
                damp=plan.target.damp,
                out_dtype=torch.float32 if keep_on_gpu else torch.float64,
                keep_on_gpu=keep_on_gpu,
                device=factor_dev,
            )

        dead_count = int(dead_mask.sum().item()) if dead_mask is not None else 0
        w_work = w_cpu
        if group_perm is not None:
            col_perm = (
                group_perm.detach().cpu().unsqueeze(-1) * NVFP4_GROUP_SIZE
                + torch.arange(NVFP4_GROUP_SIZE, dtype=group_perm.dtype)
            ).reshape(-1)
            w_work = w_cpu[:, col_perm].contiguous()
        if self.zero_dead_channels and dead_count > 0 and dead_mask is not None:
            if w_work is w_cpu:
                w_work = w_cpu.clone()
            w_work[:, dead_mask.to(device="cpu", dtype=torch.bool)] = 0.0

        packed_u8, blocked_s, gs_cpu, w_hat = run_nvfp4_panel_ldlq(
            w_work,
            u_mat,
            scale_rule=self.scale_rule,
            panel_size=plan.panel_size,
            run_dev=run_dev,
            group_perm=group_perm,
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
            extra={
                "scale_rule": self.scale_rule,
                "group_act_order": self.group_act_order,
                "zero_dead_channels": self.zero_dead_channels,
            },
        )


register_solver(NVFP4RTNSolver.name, NVFP4RTNSolver)
register_solver(NVFP4LDLQSolver.name, NVFP4LDLQSolver)

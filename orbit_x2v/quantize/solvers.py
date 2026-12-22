"""Built-in ``QuantSolver`` implementations for OrbitX2V streaming quantization.

All ``torch`` and ``comfy_kitchen`` imports remain strictly lazy so CLI planning and
registry inspection work on pure-CPU environments.
"""

from __future__ import annotations

import time
from typing import Any

from .contracts import (
    GROUPED_W_A8_FORMATS,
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


def _select_panel_size(in_features: int, group_size: int, preferred: int) -> int:
    panel = max(group_size, int(preferred))
    panel = (panel // group_size) * group_size
    return min(panel, in_features) if in_features >= group_size else group_size


def _estimate_hessian_workspace_bytes(in_features: int, out_features: int) -> tuple[int, int]:
    """Return ``(factor_peak_bytes, ldlq_panel_bytes)`` estimates for a single layer."""
    k = int(in_features)
    n = int(out_features)
    # Bounded-tile FP64->FP32 prep + FP32 H/chol/inv workspace (no full FP64 copy).
    factor_peak = 4 * k * k * 4 + (256 << 20)
    # Rotated weight + work copy + output reconstruction + optional dead-channel clone + scales.
    panel_bytes = 5 * n * k * 4 + (128 << 20)
    return factor_peak, panel_bytes


def _select_compute_devices(
    layer: LayerDescriptor,
    budget: MemoryBudget,
    *,
    needs_hessian: bool,
) -> tuple[str, str]:
    factor_peak, panel_bytes = _estimate_hessian_workspace_bytes(layer.in_features, layer.out_features)
    usable_vram = budget.usable_vram_bytes
    if usable_vram <= 0:
        return "cpu", "cpu"
    if needs_hessian:
        factor_dev = "cuda" if factor_peak <= usable_vram else "cpu"
        run_dev = "cuda" if panel_bytes <= usable_vram else "cpu"
        return factor_dev, run_dev
    run_dev = "cuda" if (4 * layer.num_elements * 4 + (64 << 20)) <= usable_vram else "cpu"
    return "cpu", run_dev


class ConvRotLDLQSolver:
    """ConvRot Regular-Hadamard panel-blocked LDLQ solver exporting stock ComfyUI W*A8."""

    name = "convrot_ldlq"
    version = "1.1.0"
    requires_hessian = True
    supported_formats: tuple[str, ...] = GROUPED_W_A8_FORMATS

    def __init__(self, *, zero_dead_channels: bool = True) -> None:
        self.zero_dead_channels = bool(zero_dead_channels)

    def plan(self, layer: LayerDescriptor, target: TargetSpec, budget: MemoryBudget) -> SolvePlan:
        if target.fmt not in self.supported_formats:
            raise ValueError(
                f"{self.name} does not support format {target.fmt!r}; "
                f"supported: {self.supported_formats}"
            )
        if not target.convrot:
            raise ValueError(f"{self.name} requires convrot=True for exact basis alignment")
        if layer.in_features % target.group_size != 0:
            raise ValueError(
                f"Layer {layer.name}: in_features={layer.in_features} not divisible by group_size={target.group_size}"
            )
        if layer.in_features % target.convrot_groupsize != 0:
            raise ValueError(
                f"Layer {layer.name}: in_features={layer.in_features} not divisible by "
                f"convrot_groupsize={target.convrot_groupsize}"
            )
        panel_size = _select_panel_size(layer.in_features, target.group_size, target.preferred_panel_size)
        factor_dev, run_dev = _select_compute_devices(layer, budget, needs_hessian=True)
        factor_peak, panel_bytes = _estimate_hessian_workspace_bytes(layer.in_features, layer.out_features)
        est_ram = layer.in_features * layer.in_features * 8 + layer.num_elements * 4 + (256 << 20)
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
            estimated_ram_bytes=est_ram,
            basis="original",
            notes=f"convrot_gs={target.convrot_groupsize}, group_size={target.group_size}, damp={target.damp}",
        )

    def solve(
        self,
        weights: Any,
        stats: HessianStats | None,
        plan: SolvePlan,
        sink: QuantSink,
    ) -> SolveReport:
        import torch
        from .math_convrot import (
            _run_grouped_w4a8_panel_ldlq_device,
            compute_sqnr_db,
            convrot_reverse_cholesky,
            convrot_rotate_cols,
            default_asym_codebook,
            pack_w4a8_codes,
            regular_hadamard,
        )

        if stats is None and not (stats and stats.extra.get("u_cached")):
            raise ValueError(f"{self.name} requires HessianStats for layer {plan.layer.name!r}")

        t0 = time.perf_counter()
        target = plan.target
        bits = target.bits
        w_cpu = weights.detach().to(device="cpu", dtype=torch.float32)

        use_cuda = torch.cuda.is_available() and plan.run_device == "cuda"
        run_dev = torch.device("cuda", torch.cuda.current_device()) if use_cuda else torch.device("cpu")
        factor_dev = (
            torch.device("cuda", torch.cuda.current_device())
            if (torch.cuda.is_available() and plan.factor_device == "cuda")
            else torch.device("cpu")
        )

        factor_info: dict[str, Any] = {"factor_device": factor_dev.type, "factor_dtype": "cached", "fallback_reason": "none"}
        t_fac0 = time.perf_counter()
        u_cached = stats.extra.get("u_cached") if (stats is not None and stats.extra) else None
        if u_cached is not None:
            if isinstance(u_cached, dict):
                meta = u_cached.get("meta") or {}
                expected = {
                    "basis": "convrot",
                    "convrot_groupsize": int(target.convrot_groupsize),
                    "k": int(w_cpu.shape[1]),
                    "damp": float(target.damp),
                }
                for mk, mv in expected.items():
                    if meta.get(mk) != mv:
                        raise ValueError(
                            f"u_cached metadata mismatch for {plan.layer.name!r}: {mk}={meta.get(mk)!r} != {mv!r}"
                        )
                u_mat, dead_mask = u_cached["u"], u_cached.get("dead")
                factor_info["factor_device"] = str(meta.get("factor_device", factor_dev.type))
                factor_info["factor_dtype"] = str(meta.get("factor_dtype", str(u_mat.dtype)))
            else:
                raise ValueError(
                    f"u_cached for {plan.layer.name!r} must be a metadata-tagged dict {{'u', 'dead', 'meta'}}"
                )
        else:
            assert stats is not None
            keep_on_gpu = use_cuda and (
                stats.matrix.numel() * 4 + (512 << 20)
                <= torch.cuda.mem_get_info(run_dev)[0]
            )
            u_mat, dead_mask, factor_info = convrot_reverse_cholesky(
                stats.matrix,
                damp=target.damp,
                group_size=target.convrot_groupsize,
                out_dtype=torch.float32 if keep_on_gpu else torch.float64,
                keep_on_gpu=keep_on_gpu,
                device=factor_dev,
                return_info=True,
            )
        factor_s = time.perf_counter() - t_fac0

        dead_count = int(dead_mask.sum().item()) if dead_mask is not None else 0

        with torch.no_grad():
            t_rot0 = time.perf_counter()
            h_reg = regular_hadamard(target.convrot_groupsize, dtype=torch.float32, device=run_dev)
            w_dev = w_cpu.to(device=run_dev, dtype=torch.float32) if use_cuda else w_cpu
            w_in = w_dev
            if self.zero_dead_channels and dead_count > 0 and dead_mask is not None:
                w_in = w_dev.clone()
                w_in[:, dead_mask.to(device=run_dev, dtype=torch.bool)] = 0.0
            prev_mm = False
            prev_cudnn = False
            if use_cuda:
                prev_mm = torch.backends.cuda.matmul.allow_tf32
                prev_cudnn = torch.backends.cudnn.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            try:
                w_rot = convrot_rotate_cols(w_in, h_reg, target.convrot_groupsize)
                ref_rot = (
                    convrot_rotate_cols(w_dev, h_reg, target.convrot_groupsize)
                    if (w_in is not w_dev)
                    else w_rot
                )
            finally:
                if use_cuda:
                    torch.backends.cuda.matmul.allow_tf32 = prev_mm
                    torch.backends.cudnn.allow_tf32 = prev_cudnn
            if w_in is not w_dev:
                del w_in
            elif use_cuda:
                del w_in
            if use_cuda:
                del w_dev
            rotate_s = time.perf_counter() - t_rot0

            level_table_dev, cb_dev = default_asym_codebook(bits, device=run_dev)

            t_ldlq0 = time.perf_counter()
            unsigned_dev, s_rel_dev, s_ch_dev, q_rot_hat_dev = _run_grouped_w4a8_panel_ldlq_device(
                w_rot,
                u_mat,
                level_table_dev,
                bits=bits,
                group_size=target.group_size,
                panel_size=plan.panel_size,
                run_dev=run_dev,
            )
            ldlq_s = time.perf_counter() - t_ldlq0

            t_sqnr0 = time.perf_counter()
            sqnr_db = compute_sqnr_db(ref_rot, q_rot_hat_dev)
            del q_rot_hat_dev
            if ref_rot is not w_rot:
                del ref_rot
            del w_rot
            sqnr_s = time.perf_counter() - t_sqnr0

            t_pk0 = time.perf_counter()
            qdata_dev = pack_w4a8_codes(unsigned_dev, bits)
            del unsigned_dev
            pack_s = time.perf_counter() - t_pk0

            t_d2h0 = time.perf_counter()
            qdata_i8 = qdata_dev.to(device="cpu").contiguous()
            s_rel_cpu = s_rel_dev.to(device="cpu").contiguous()
            s_ch_cpu = s_ch_dev.float().to(device="cpu").contiguous()
            cb_cpu = cb_dev.float().to(device="cpu").contiguous() if cb_dev is not None else None
            del qdata_dev, s_rel_dev, s_ch_dev
            d2h_s = time.perf_counter() - t_d2h0

        tensors: dict[str, Any] = {
            "weight": (qdata_i8, "I8"),
            "weight_s_rel": (s_rel_cpu, "F8_E4M3"),
            "weight_s_channel": (s_ch_cpu, "F32"),
        }
        if cb_cpu is not None:
            tensors["weight_codebook"] = (cb_cpu, "F32")

        cq = target.to_comfy_quant_dict()
        sink.emit(
            QuantizedLayerPayload(
                layer_name=plan.layer.name,
                fmt=target.fmt,
                tensors=tensors,
                layer_meta=cq,
                comfy_quant=cq,
                sqnr_db=sqnr_db,
            )
        )
        return SolveReport(
            layer_name=plan.layer.name,
            solver_name=self.name,
            solver_version=self.version,
            fmt=target.fmt,
            sqnr_db=sqnr_db,
            dead_channels=dead_count,
            damp=target.damp,
            elapsed_s=time.perf_counter() - t0,
            factor_device=str(factor_info.get("factor_device", factor_dev.type)),
            run_device=run_dev.type,
            panel_size=plan.panel_size,
            extra={
                "zero_dead_channels": self.zero_dead_channels,
                "factor_dtype": factor_info.get("factor_dtype"),
                "factor_fallback_reason": factor_info.get("fallback_reason"),
                "timings": {
                    "factor_s": round(factor_s, 4),
                    "rotate_s": round(rotate_s, 4),
                    "ldlq_s": round(ldlq_s, 4),
                    "sqnr_s": round(sqnr_s, 4),
                    "pack_s": round(pack_s, 4),
                    "d2h_s": round(d2h_s, 4),
                },
            },
        )


class RTNGroupedSolver:
    """Zero-calibration round-to-nearest grouped W*A8 baseline exporting stock ComfyUI."""

    name = "rtn"
    version = "1.0.0"
    requires_hessian = False
    supported_formats: tuple[str, ...] = GROUPED_W_A8_FORMATS

    def plan(self, layer: LayerDescriptor, target: TargetSpec, budget: MemoryBudget) -> SolvePlan:
        if target.fmt not in self.supported_formats:
            raise ValueError(
                f"{self.name} does not support format {target.fmt!r}; "
                f"supported: {self.supported_formats}"
            )
        if not target.convrot:
            raise ValueError(f"{self.name} requires convrot=True for exact layout parity")
        if layer.in_features % target.group_size != 0:
            raise ValueError(
                f"Layer {layer.name}: in_features={layer.in_features} not divisible by group_size={target.group_size}"
            )
        if target.convrot and layer.in_features % target.convrot_groupsize != 0:
            raise ValueError(
                f"Layer {layer.name}: in_features={layer.in_features} not divisible by "
                f"convrot_groupsize={target.convrot_groupsize}"
            )
        _, run_dev = _select_compute_devices(layer, budget, needs_hessian=False)
        return SolvePlan(
            layer=layer,
            target=target,
            solver_name=self.name,
            solver_version=self.version,
            requires_hessian=False,
            panel_size=_select_panel_size(layer.in_features, target.group_size, target.preferred_panel_size),
            factor_device="cpu",
            run_device=run_dev,
            estimated_vram_bytes=(4 * layer.num_elements * 4 + (64 << 20)) if run_dev == "cuda" else 0,
            estimated_ram_bytes=layer.num_elements * 4 + (64 << 20),
            basis="original",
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
        from .math_convrot import (
            _CODEBOOK_LEVELS,
            _UNIFORM_LMAX,
            compute_sqnr_db,
            convrot_rotate_cols,
            default_asym_codebook,
            dequantize_grouped_w4a8_reference,
            pack_w4a8_codes,
            pick_group_s_rel_fp8,
            regular_hadamard,
        )

        t0 = time.perf_counter()
        target = plan.target
        bits = target.bits
        use_cuda = torch.cuda.is_available() and plan.run_device == "cuda"
        dev = torch.device("cuda", torch.cuda.current_device()) if use_cuda else torch.device("cpu")

        qdata_i8 = None
        s_rel_fp8 = None
        s_ch_f32 = None
        cb_f32 = None
        sqnr_db = 0.0

        with torch.no_grad():
            try:
                from comfy_kitchen.tensor import AsymW4A8Int8Layout

                w_dev = weights.detach().to(device=dev, dtype=torch.bfloat16)
                qdata, params = AsymW4A8Int8Layout.quantize(
                    w_dev,
                    group_size=target.group_size,
                    convrot_groupsize=target.convrot_groupsize,
                    symmetric=True,
                    scale_dtype=torch.float8_e4m3fn,
                    codebook=(bits in _CODEBOOK_LEVELS),
                    bits=bits,
                    scale_search=True,
                )
                w_hat = AsymW4A8Int8Layout.dequantize(qdata, params).float()
                sqnr_db = compute_sqnr_db(w_dev.float(), w_hat)
                qdata_i8 = qdata.cpu().contiguous()
                s_rel_fp8 = params.scale.cpu().contiguous()
                s_ch_f32 = params.s_channel.float().cpu().contiguous()
                cb_f32 = None if params.codebook is None else params.codebook.float().cpu().contiguous()
            except Exception:
                w_cpu = weights.detach().to(device="cpu", dtype=torch.float32)
                n, k = w_cpu.shape
                g = k // target.group_size
                h_reg = regular_hadamard(target.convrot_groupsize, dtype=torch.float32, device="cpu")
                w_rot = convrot_rotate_cols(w_cpu, h_reg, target.convrot_groupsize)
                level_table, cb_f32 = default_asym_codebook(bits, device="cpu")
                uniform = bits in _UNIFORM_LMAX
                lmax = _UNIFORM_LMAX.get(bits, 0)
                s_ch_f32 = (w_rot.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
                gw = w_rot.reshape(n, g, target.group_size)
                s_rel_list = []
                idx_list = []
                last_lv = level_table.numel() - 1
                for gi in range(g):
                    sr_g, lv_g = pick_group_s_rel_fp8(
                        gw[:, gi, :], s_ch_f32, level_table, uniform=uniform, lmax=lmax
                    )
                    s_rel_list.append(sr_g)
                    t_g = (gw[:, gi, :] / s_ch_f32.unsqueeze(-1)).contiguous()
                    pos = torch.searchsorted(lv_g.contiguous(), t_g)
                    lo = (pos - 1).clamp(0, last_lv)
                    hi = pos.clamp(0, last_lv)
                    v_lo = torch.gather(lv_g, 1, lo)
                    v_hi = torch.gather(lv_g, 1, hi)
                    idx_g = torch.where((t_g - v_hi).abs() < (t_g - v_lo).abs(), hi, lo).to(torch.int32)
                    idx_list.append(idx_g)
                s_rel_fp8 = torch.stack(s_rel_list, dim=1).contiguous()
                unsigned = torch.cat(idx_list, dim=1).contiguous()
                if uniform:
                    unsigned.add_(1)
                w_hat = dequantize_grouped_w4a8_reference(
                    unsigned,
                    s_rel_fp8,
                    s_ch_f32,
                    level_table,
                    bits=bits,
                    group_size=target.group_size,
                    convrot_groupsize=target.convrot_groupsize,
                )
                sqnr_db = compute_sqnr_db(w_cpu, w_hat)
                qdata_i8 = pack_w4a8_codes(unsigned, bits)

        tensors: dict[str, Any] = {
            "weight": (qdata_i8, "I8"),
            "weight_s_rel": (s_rel_fp8, "F8_E4M3"),
            "weight_s_channel": (s_ch_f32.float(), "F32"),
        }
        if cb_f32 is not None:
            tensors["weight_codebook"] = (cb_f32.float().contiguous(), "F32")

        cq = target.to_comfy_quant_dict()
        sink.emit(
            QuantizedLayerPayload(
                layer_name=plan.layer.name,
                fmt=target.fmt,
                tensors=tensors,
                layer_meta=cq,
                comfy_quant=cq,
                sqnr_db=sqnr_db,
            )
        )
        return SolveReport(
            layer_name=plan.layer.name,
            solver_name=self.name,
            solver_version=self.version,
            fmt=target.fmt,
            sqnr_db=sqnr_db,
            elapsed_s=time.perf_counter() - t0,
            factor_device="cpu",
            run_device=dev.type,
            panel_size=plan.panel_size,
        )


register_solver(ConvRotLDLQSolver.name, ConvRotLDLQSolver)
register_solver(RTNGroupedSolver.name, RTNGroupedSolver)

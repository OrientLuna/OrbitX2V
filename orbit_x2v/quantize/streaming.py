"""Consumer-GPU streaming block quantizer, pure-CPU planner, verifier, and Hessian accumulator.

Strictly ComfyUI-free. ``estimate_quantize_plan`` runs with zero ``torch`` imports.
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Callable

import psutil

from .contracts import (
    FORMAT_TO_BITS,
    HessianStats,
    LayerDescriptor,
    MemoryBudget,
    QuantSolver,
    TargetSpec,
    get_solver,
    normalize_target_format,
)
from .profiles import discover_model_layers
from .writer import (
    ComfyUILosslessSink,
    IncrementalSafetensorsWriter,
    MemoryCollectingSink,
    QuantizeCheckpointJournal,
    SafetensorsStreamReader,
    compute_resume_fingerprint,
    compute_source_content_id,
)

_MAX_ST_HEADER_BYTES = 128 * 1024 * 1024

_DTYPE_BYTES = {
    "F64": 8,
    "F32": 4,
    "I32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

_SOURCE_SCALE_SUFFIXES = (
    ".weight",
    ".weight_scale",
    ".scale_weight",
    ".scale_input",
    ".comfy_quant",
)


def read_safetensors_header_cpu(path: Path | str) -> tuple[dict[str, Any], dict[str, str]]:
    """Pure-Python safetensors header reader requiring zero ``torch`` or ``safetensors``."""
    p = Path(path)
    file_size = int(p.stat().st_size)
    with open(p, "rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len > _MAX_ST_HEADER_BYTES or 8 + hdr_len > file_size:
            raise ValueError(
                f"Invalid safetensors header length {hdr_len} for file size {file_size}: {path}"
            )
        hdr_bytes = fh.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors header: {path}")
    header = json.loads(hdr_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header payload: {path}")
    meta = {str(k): str(v) for k, v in (header.pop("__metadata__", None) or {}).items()}
    return header, meta


def discover_quantizable_layers(header: dict[str, Any]) -> tuple[str, list[LayerDescriptor]]:
    """Backward-compatible wrapper returning ``(key_prefix, layers)``."""
    _family, key_prefix, layers = discover_model_layers(header)
    return key_prefix, layers


def _resolve_target_for_layer(
    layer: LayerDescriptor,
    n_blocks: int,
    target_format: str,
    *,
    w6_layer_names: set[str] | None = None,
    w6_edge: int,
    w6_tail: int,
    group_size: int,
    convrot_groupsize: int,
    damp: float,
    panel_size: int,
) -> TargetSpec:
    fmt_key = str(target_format).strip().lower()
    if fmt_key in ("hybrid_w6", "hybrid_nvfp4_w6"):
        base_fmt = "nvfp4" if fmt_key == "hybrid_nvfp4_w6" else "asym_w4a8_int8"
        if w6_layer_names is not None:
            chosen = "w6a8_int8" if layer.name in w6_layer_names else base_fmt
        else:
            w6_set = set(range(0, max(0, w6_edge))) | set(range(max(0, n_blocks - max(0, w6_tail)), n_blocks))
            chosen = "w6a8_int8" if (layer.block_idx in w6_set) else base_fmt
    else:
        chosen = normalize_target_format(fmt_key)
    convrot = chosen != "nvfp4"
    return TargetSpec(
        fmt=chosen,
        group_size=group_size,
        convrot=convrot,
        convrot_groupsize=convrot_groupsize,
        damp=damp,
        preferred_panel_size=panel_size,
    )


def _select_solver_for_target(
    primary_solver: QuantSolver,
    target: TargetSpec,
    *,
    w6_solver: QuantSolver | None = None,
    nvfp4_solver: QuantSolver | None = None,
    scale_rule: str = "four_over_six",
    group_act_order: bool = False,
    zero_dead_channels: bool = True,
) -> QuantSolver:
    supported = tuple(getattr(primary_solver, "supported_formats", ()))
    if not supported or target.fmt in supported:
        return primary_solver
    if target.fmt == "nvfp4":
        if nvfp4_solver is not None:
            return nvfp4_solver
        if primary_solver.requires_hessian:
            return get_solver(
                "nvfp4_ldlq",
                scale_rule=scale_rule,
                group_act_order=group_act_order,
                zero_dead_channels=zero_dead_channels,
            )
        return get_solver("nvfp4_rtn", scale_rule=scale_rule)
    if w6_solver is not None:
        return w6_solver
    return (
        get_solver("convrot_ldlq", zero_dead_channels=zero_dead_channels)
        if primary_solver.requires_hessian
        else get_solver("rtn")
    )


_SUPPORTED_SOURCE_DTYPES: tuple[str, ...] = ("auto", "fp32", "bf16")
_W4A8_PACK_LAYOUT_VERSION = "comfy_bitplane_v2"


def _normalize_source_dtype(source_dtype: str) -> str:
    key = str(source_dtype or "auto").strip().lower()
    if key not in _SUPPORTED_SOURCE_DTYPES:
        raise ValueError(f"Unsupported source_dtype={source_dtype!r}; expected one of {_SUPPORTED_SOURCE_DTYPES}")
    return key


def _apply_source_dtype(w_cpu: Any, source_dtype: str) -> Any:
    import torch

    sd = _normalize_source_dtype(source_dtype)
    if sd == "bf16":
        return w_cpu.to(dtype=torch.bfloat16).to(dtype=torch.float32)
    return w_cpu


def _probe_disk_free_bytes(target_path: Path | str) -> int:
    """Return free bytes on the filesystem containing ``target_path`` (walks up to existing parent)."""
    p = Path(target_path).resolve()
    probe = p if p.is_dir() else p.parent
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    return int(shutil.disk_usage(probe).free)


def _required_disk_bytes(est_out_bytes: int, *, has_work_dir: bool, reserved_header_bytes: int = 0) -> int:
    # Pre-reserved padded header writes directly to a single temp file (1x), plus journal shards if work_dir is set (2x).
    mult = 2 if has_work_dir else 1
    return int(est_out_bytes) * mult + int(reserved_header_bytes) + (1 << 30)


def estimate_quantize_plan(
    src_path: Path | str,
    *,
    target_format: str = "w4a8",
    solver_name: str = "convrot_ldlq",
    scale_rule: str = "four_over_six",
    max_vram_gib: float = 16.0,
    max_ram_gib: float = 30.0,
    w6_edge: int = 2,
    w6_tail: int = 10,
    w6_layer_names: set[str] | None = None,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    damp: float = 0.01,
    panel_size: int = 128,
    output_dir: Path | str | None = None,
    has_work_dir: bool = False,
) -> dict[str, Any]:
    """Pure-CPU preflight capacity estimate for streaming quantization (zero ``torch`` import)."""
    p = Path(src_path)
    src_bytes = int(p.stat().st_size)
    header, _meta = read_safetensors_header_cpu(p)
    family, key_prefix, layers = discover_model_layers(header)
    block_indices = sorted({l.block_idx for l in layers if l.block_idx is not None})
    n_blocks = (max(block_indices) + 1) if block_indices else 0

    solver_kwargs = {"scale_rule": scale_rule} if str(solver_name).strip().lower() in ("nvfp4_rtn", "nvfp4_ldlq") else {}
    solver = get_solver(solver_name, **solver_kwargs)
    budget = MemoryBudget(max_vram_gib=max_vram_gib, max_ram_gib=max_ram_gib)

    quant_keys: set[str] = set()
    est_quant_bytes = 0
    max_vram_bytes = 0
    max_ram_bytes = 0
    format_counts: dict[str, int] = {}
    modality_counts: dict[str, int] = {}
    shared_groups: set[str] = set()
    factor_devs: set[str] = set()
    run_devs: set[str] = set()
    skipped_layers: list[str] = []

    for layer in layers:
        target = _resolve_target_for_layer(
            layer,
            n_blocks,
            target_format,
            w6_layer_names=w6_layer_names,
            w6_edge=w6_edge,
            w6_tail=w6_tail,
            group_size=group_size,
            convrot_groupsize=convrot_groupsize,
            damp=damp,
            panel_size=panel_size,
        )
        active_solver = _select_solver_for_target(solver, target, scale_rule=scale_rule)
        try:
            sp = active_solver.plan(layer, target, budget)
        except ValueError:
            skipped_layers.append(f"{layer.name} ({layer.out_features}x{layer.in_features})")
            continue
        max_vram_bytes = max(max_vram_bytes, sp.estimated_vram_bytes)
        max_ram_bytes = max(max_ram_bytes, sp.estimated_ram_bytes)
        format_counts[target.fmt] = format_counts.get(target.fmt, 0) + 1
        modality_counts[layer.modality] = modality_counts.get(layer.modality, 0) + 1
        if layer.shared_input_group:
            shared_groups.add(layer.shared_input_group)
        factor_devs.add(sp.factor_device)
        run_devs.add(sp.run_device)

        bits = FORMAT_TO_BITS[target.fmt]
        packed_b = math.ceil(layer.num_elements * bits / 8)
        s_rel_b = layer.out_features * (layer.in_features // group_size)
        s_ch_b = 4 if target.fmt == "nvfp4" else layer.out_features * 4
        est_quant_bytes += packed_b + s_rel_b + s_ch_b + 512

        full_base = f"{key_prefix}{layer.name}"
        quant_keys.update(f"{full_base}{suf}" for suf in _SOURCE_SCALE_SUFFIXES)

    est_pass_bytes = 0
    for k, info in header.items():
        if not isinstance(info, dict) or k in quant_keys:
            continue
        offsets = info.get("data_offsets")
        if isinstance(offsets, list) and len(offsets) == 2:
            est_pass_bytes += max(0, int(offsets[1]) - int(offsets[0]))
        else:
            dt = str(info.get("dtype", "BF16"))
            el = 1
            for s in info.get("shape") or []:
                el *= int(s)
            est_pass_bytes += el * _DTYPE_BYTES.get(dt, 2)

    est_out_bytes = est_quant_bytes + est_pass_bytes
    est_hess_bytes = 0
    if solver.requires_hessian:
        seen_hess_groups: set[tuple[int | None, str]] = set()
        for layer in layers:
            gid = (layer.block_idx, layer.shared_input_group or layer.name)
            if gid not in seen_hess_groups:
                seen_hess_groups.add(gid)
                est_hess_bytes += 4 * int(layer.in_features) * int(layer.in_features)
    out_write_gib = round(est_out_bytes * (2 if has_work_dir else 1) / (1024**3), 3)
    hess_write_gib = round(est_hess_bytes / (1024**3), 3)
    usable_ram = budget.usable_ram_bytes
    fits_ram = max_ram_bytes <= usable_ram
    disk_info: dict[str, Any] | None = None
    if output_dir is not None:
        from .writer import estimate_reserved_header_bytes

        est_hdr = estimate_reserved_header_bytes(
            source_header_bytes=len(json.dumps(header)),
            n_quantized_layers=len(layers) - len(skipped_layers),
            n_passthrough=max(0, len(header) - len(quant_keys)),
            min_bytes=256 * 1024,
        )
        req_disk = _required_disk_bytes(est_out_bytes, has_work_dir=has_work_dir, reserved_header_bytes=est_hdr)
        free_disk = _probe_disk_free_bytes(output_dir)
        disk_info = {
            "path": str(output_dir),
            "free_gib": round(free_disk / (1024**3), 3),
            "required_gib": round(req_disk / (1024**3), 3),
            "multiplier": 2 if has_work_dir else 1,
            "fits_disk": free_disk >= req_disk,
        }
    plan_out: dict[str, Any] = {
        "source": str(p),
        "source_gib": round(src_bytes / (1024**3), 3),
        "family": family,
        "key_prefix": key_prefix,
        "n_blocks": n_blocks,
        "n_target_layers": len(layers) - len(skipped_layers),
        "n_skipped_incompatible": len(skipped_layers),
        "skipped_layers_sample": skipped_layers[:5],
        "modality_counts": modality_counts,
        "n_shared_input_groups": len(shared_groups),
        "solver": solver.name,
        "solver_version": solver.version,
        "requires_hessian": bool(solver.requires_hessian),
        "target_format": target_format,
        "format_counts": format_counts,
        "estimated_output_gib": round(est_out_bytes / (1024**3), 3),
        "peak_solver_vram_gib": round(max_vram_bytes / (1024**3), 3),
        "peak_solver_ram_gib": round(max_ram_bytes / (1024**3), 3),
        "recommended_factor_devices": sorted(factor_devs),
        "recommended_run_devices": sorted(run_devs),
        "budget": {
            "max_vram_gib": max_vram_gib,
            "max_ram_gib": max_ram_gib,
            "fits_ram": fits_ram,
        },
        "io_estimate": {
            "hessian_cache_gib": hess_write_gib,
            "output_write_gib": out_write_gib,
            "projected_write_gib": round(out_write_gib + hess_write_gib, 3),
            "states_mode": "ram_first_disk_spill",
            "note": "Streaming SSD reads do not consume TBW; reuse --hessian-cache-dir to avoid rewriting Hessian cache.",
        },
    }
    if disk_info is not None:
        plan_out["disk"] = disk_info
    return plan_out


def _mem_avail_gib() -> float:
    return float(psutil.virtual_memory().available) / (1024**3)


def _cleanup_device() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class HessianAccumulator:
    """Chunked FP32 input second-moment accumulator with explicit device release."""

    _GPU_GRAM_TILE_K = 4096

    def __init__(
        self,
        in_features: int,
        *,
        device: str = "cuda",
        chunk_size: int = 4096,
        allow_gpu_gram: bool = True,
    ) -> None:
        import torch

        self.in_features = int(in_features)
        self.chunk_size = max(1, int(chunk_size))
        self.allow_gpu_gram = bool(allow_gpu_gram)
        self.n_tokens = 0
        dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self._dev = dev
        self._h = torch.zeros((self.in_features, self.in_features), device=dev, dtype=torch.float32)

    def _update_cpu_via_gpu_gram(self, t: Any) -> None:
        import torch

        k = self.in_features
        n_r = int(t.shape[0])
        tile_k = max(1, int(self._GPU_GRAM_TILE_K))
        row_chunk = max(1, min(self.chunk_size, 2048))
        toggle_tf32 = bool(t.is_cuda)
        prev_mm = False
        if toggle_tf32:
            prev_mm = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for r0 in range(0, k, tile_k):
                r1 = min(r0 + tile_k, k)
                for c0 in range(r0, k, tile_k):
                    c1 = min(c0 + tile_k, k)
                    tile_cpu = None
                    try:
                        tile_g = torch.zeros((r1 - r0, c1 - c0), device=t.device, dtype=torch.float32)
                        for s in range(0, n_r, row_chunk):
                            xr = t[s : s + row_chunk, r0:r1].to(dtype=torch.float32)
                            xc = xr if r0 == c0 else t[s : s + row_chunk, c0:c1].to(dtype=torch.float32)
                            tile_g.addmm_(xr.T, xc)
                        tile_cpu = tile_g.to(device="cpu")
                        del tile_g
                    except torch.cuda.OutOfMemoryError:
                        # Safe per-tile CPU fallback: avoids double-counting and extra k*k RAM.
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        tile_cpu = torch.zeros((r1 - r0, c1 - c0), device="cpu", dtype=torch.float32)
                        for s in range(0, n_r, row_chunk):
                            xr_c = t[s : s + row_chunk, r0:r1].to(device="cpu", dtype=torch.float32)
                            xc_c = (
                                xr_c
                                if r0 == c0
                                else t[s : s + row_chunk, c0:c1].to(device="cpu", dtype=torch.float32)
                            )
                            tile_cpu.addmm_(xr_c.T, xc_c)
                    self._h[r0:r1, c0:c1].add_(tile_cpu)
                    if r0 != c0:
                        self._h[c0:c1, r0:r1].add_(tile_cpu.T)
                    del tile_cpu
        finally:
            if toggle_tf32:
                torch.backends.cuda.matmul.allow_tf32 = prev_mm
        self.n_tokens += n_r

    def update(self, x: Any) -> None:
        import torch

        with torch.no_grad():
            t = x.detach().reshape(-1, self.in_features)
            n_r = int(t.shape[0])
            if self.allow_gpu_gram and t.is_cuda and self._dev.type == "cpu":
                free_vram, _ = torch.cuda.mem_get_info(t.device)
                if int(free_vram) >= (256 << 20):
                    self._update_cpu_via_gpu_gram(t)
                    return
            for s in range(0, n_r, self.chunk_size):
                xc = t[s : s + self.chunk_size].to(device=self._dev, dtype=torch.float32)
                self._h.addmm_(xc.T, xc)
            self.n_tokens += n_r

    def finalize(self, *, to_cpu: bool = True, basis: str = "original") -> HessianStats:
        if self.n_tokens <= 0:
            raise ValueError("Cannot finalize HessianAccumulator with zero observed tokens")
        h = (self._h + self._h.T).mul_(0.5 / float(self.n_tokens))
        if to_cpu:
            h = h.detach().cpu()
        self._h = None
        return HessianStats(
            matrix=h,
            n_tokens=self.n_tokens,
            basis=basis,
            normalization="mean_token_outer_v1",
        )


def _load_source_weight_float(sf: Any, keys: set[str], full_base: str, convrot_groupsize: int = 256) -> Any:
    """Load a linear weight matrix, transparently dequantizing INT8-ConvRot or FP8-Scaled."""
    import torch
    from .math_convrot import dequantize_int8_convrot

    del convrot_groupsize  # Source INT8 layout defaults strictly to 256 independent of target config.
    wk = f"{full_base}.weight"
    w = sf.get_tensor(wk)
    sk = f"{full_base}.weight_scale"
    swk = f"{full_base}.scale_weight"
    cqk = f"{full_base}.comfy_quant"

    if cqk in keys:
        cq_raw = bytes(sf.get_tensor(cqk).tolist()).decode("utf-8", errors="strict")
        cq_obj = json.loads(cq_raw)
        cq_fmt = str(cq_obj.get("format", "")).strip().lower()
        if cq_fmt in ("int8_convrot", "int8_tensorwise"):
            if sk not in keys:
                raise ValueError(f"Source quantized layer {full_base!r} ({cq_fmt}) is missing required .weight_scale")
            sc = sf.get_tensor(sk)
            if bool(cq_obj.get("convrot", cq_fmt == "int8_convrot")):
                gs = int(cq_obj.get("convrot_groupsize", 256))
                return dequantize_int8_convrot(w, sc, group_size=gs, dtype=torch.float32, device="cpu")
            return w.detach().to(device="cpu", dtype=torch.float32) * sc.detach().to(device="cpu", dtype=torch.float32)
        if cq_fmt:
            raise ValueError(
                f"Unsupported pre-quantized source format {cq_fmt!r} for layer {full_base!r}; "
                "refusing to silently reinterpret packed codes as float weights"
            )

    if w.dtype == torch.int8:
        if sk not in keys:
            raise ValueError(f"Source INT8 layer {full_base!r} is missing .weight_scale / .comfy_quant")
        sc = sf.get_tensor(sk)
        return w.detach().to(device="cpu", dtype=torch.float32) * sc.detach().to(device="cpu", dtype=torch.float32)
    if w.dtype == torch.uint8:
        raise ValueError(
            f"Source layer {full_base!r} has packed uint8 dtype without a supported dequantizer; refusing to re-quantize raw codes"
        )

    f8 = getattr(torch, "float8_e4m3fn", None)
    f8_52 = getattr(torch, "float8_e5m2", None)
    if w.dtype in tuple(x for x in (f8, f8_52) if x is not None):
        w_f = w.detach().to(device="cpu", dtype=torch.float32)
        if swk in keys:
            sc = sf.get_tensor(swk).detach().to(device="cpu", dtype=torch.float32)
            return w_f * sc
        if sk in keys:
            sc = sf.get_tensor(sk).detach().to(device="cpu", dtype=torch.float32)
            return w_f * sc
        return w_f

    return w.detach().to(device="cpu", dtype=torch.float32)


class StreamingBlockQuantizer:
    """Model-agnostic streaming block quantizer with atomic per-block resume."""

    def __init__(
        self,
        solver: QuantSolver,
        budget: MemoryBudget | None = None,
        *,
        target_format: str = "w4a8",
        w6_edge: int = 2,
        w6_tail: int = 10,
        w6_layer_names: set[str] | None = None,
        w6_solver: QuantSolver | None = None,
        nvfp4_solver: QuantSolver | None = None,
        scale_rule: str = "four_over_six",
        group_act_order: bool = False,
        zero_dead_channels: bool = True,
        source_dtype: str = "auto",
        group_size: int = 16,
        convrot_groupsize: int = 256,
        damp: float = 0.01,
        panel_size: int = 128,
        min_free_ram_gib: float = 1.0,
    ) -> None:
        self.solver = solver
        self.budget = budget if budget is not None else MemoryBudget()
        self.target_format = target_format
        self.w6_edge = int(w6_edge)
        self.w6_tail = int(w6_tail)
        self.w6_layer_names = set(w6_layer_names) if w6_layer_names is not None else None
        self.w6_solver = w6_solver
        self.nvfp4_solver = nvfp4_solver
        self.scale_rule = str(scale_rule)
        self.group_act_order = bool(group_act_order)
        self.zero_dead_channels = bool(zero_dead_channels)
        self.source_dtype = _normalize_source_dtype(source_dtype)
        self.group_size = int(group_size)
        self.convrot_groupsize = int(convrot_groupsize)
        self.damp = float(damp)
        self.panel_size = int(panel_size)
        self.min_free_ram_gib = float(min_free_ram_gib)

    def quantize(
        self,
        src_path: Path | str,
        out_path: Path | str,
        *,
        stats_provider: Callable[[int, list[LayerDescriptor]], dict[str, HessianStats]] | None = None,
        calib_signature: dict[str, Any] | None = None,
        work_dir: Path | str | None = None,
        resume: bool = False,
        check_disk_space: bool = True,
        after_block_hook: Callable[[int], None] | None = None,
        on_resumed_block: Callable[[int, list[LayerDescriptor]], None] | None = None,
    ) -> dict[str, Any]:
        """Quantize ``src_path`` block by block into ``out_path`` via incremental streaming."""
        import torch
        from .. import __version__ as _orbit_version
        from .math_convrot import convrot_reverse_cholesky
        from .solvers_nvfp4 import _original_basis_reverse_cholesky

        if resume and work_dir is None:
            raise ValueError("resume=True requires work_dir to be specified")

        t_total0 = time.perf_counter()
        proc = psutil.Process()
        swap_start_bytes = int(psutil.swap_memory().used)
        peak_rss_bytes = int(proc.memory_info().rss)
        min_avail_bytes = int(psutil.virtual_memory().available)
        if torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

        def _sample_mem() -> None:
            nonlocal peak_rss_bytes, min_avail_bytes
            rss = int(proc.memory_info().rss)
            if rss > peak_rss_bytes:
                peak_rss_bytes = rss
            av = int(psutil.virtual_memory().available)
            if av < min_avail_bytes:
                min_avail_bytes = av

        read_s = 0.0
        solve_s = 0.0
        write_s = 0.0
        passthrough_s = 0.0

        src_p = Path(src_path)
        out_p = Path(out_path)
        if check_disk_space:
            plan_est = estimate_quantize_plan(
                src_p,
                target_format=self.target_format,
                solver_name=self.solver.name,
                scale_rule=self.scale_rule,
                max_vram_gib=self.budget.max_vram_gib,
                max_ram_gib=self.budget.max_ram_gib,
                w6_edge=self.w6_edge,
                w6_tail=self.w6_tail,
                w6_layer_names=self.w6_layer_names,
                group_size=self.group_size,
                convrot_groupsize=self.convrot_groupsize,
                damp=self.damp,
                panel_size=self.panel_size,
                output_dir=out_p,
                has_work_dir=work_dir is not None,
            )
            disk_est = plan_est.get("disk") or {}
            if not disk_est.get("fits_disk", True):
                raise OSError(
                    f"Insufficient disk space for {out_p}: free {disk_est.get('free_gib', 0):.2f} GiB < "
                    f"required {disk_est.get('required_gib', 0):.2f} GiB "
                    f"({disk_est.get('multiplier', 2)}x est_out={plan_est['estimated_output_gib']:.2f} GiB + 1 GiB headroom)"
                )

        header, orig_meta = read_safetensors_header_cpu(src_p)
        family, key_prefix, layers = discover_model_layers(header)
        if not layers:
            raise ValueError(f"No quantizable 2-D block linear layers discovered in {src_p}")

        by_block: dict[int, list[LayerDescriptor]] = {}
        for l in layers:
            b = int(l.block_idx or 0)
            by_block.setdefault(b, []).append(l)
        block_ids = sorted(by_block)
        n_blocks = max(block_ids) + 1

        if self.solver.requires_hessian and stats_provider is None:
            raise ValueError(f"Solver {self.solver.name!r} requires stats_provider for Hessian calibration")

        # Record effective per-format solvers (including hybrid secondary solver + scale_rule).
        effective_solvers: dict[str, dict[str, Any]] = {}
        for l in layers:
            tgt = _resolve_target_for_layer(
                l,
                n_blocks,
                self.target_format,
                w6_layer_names=self.w6_layer_names,
                w6_edge=self.w6_edge,
                w6_tail=self.w6_tail,
                group_size=self.group_size,
                convrot_groupsize=self.convrot_groupsize,
                damp=self.damp,
                panel_size=self.panel_size,
            )
            if tgt.fmt not in effective_solvers:
                aslv = _select_solver_for_target(
                    self.solver,
                    tgt,
                    w6_solver=self.w6_solver,
                    nvfp4_solver=self.nvfp4_solver,
                    scale_rule=self.scale_rule,
                    group_act_order=self.group_act_order,
                    zero_dead_channels=self.zero_dead_channels,
                )
                effective_solvers[tgt.fmt] = {
                    "name": aslv.name,
                    "version": aslv.version,
                    "scale_rule": getattr(aslv, "scale_rule", None),
                    "group_act_order": getattr(aslv, "group_act_order", None),
                    "zero_dead_channels": getattr(aslv, "zero_dead_channels", None),
                }

        target_sig = {
            "family": family,
            "target_format": self.target_format,
            "scale_rule": (
                self.scale_rule
                if ("nvfp4" in self.target_format or "nvfp4" in self.solver.name)
                else None
            ),
            "effective_solvers": effective_solvers,
            "w6_edge": self.w6_edge,
            "w6_tail": self.w6_tail,
            "w6_layer_names": sorted(self.w6_layer_names) if self.w6_layer_names is not None else None,
            "source_dtype": self.source_dtype,
            "group_size": self.group_size,
            "convrot_groupsize": self.convrot_groupsize,
            "damp": self.damp,
            "panel_size": self.panel_size,
        }
        fp = compute_resume_fingerprint(
            source_size=int(src_p.stat().st_size),
            source_content_id=compute_source_content_id(src_p),
            solver_name=self.solver.name,
            solver_version=self.solver.version,
            target_signature=target_sig,
            calib_signature=(calib_signature or {"mode": "none"}),
        )

        journal = (
            QuantizeCheckpointJournal(work_dir, fp, resume=resume)
            if work_dir is not None
            else None
        )

        from .writer import estimate_reserved_header_bytes

        src_hdr_est = len(json.dumps(header)) + len(json.dumps(orig_meta))
        n_pass_est = max(0, len(header) - len(layers))
        reserve_hdr = estimate_reserved_header_bytes(
            source_header_bytes=src_hdr_est,
            n_quantized_layers=len(layers),
            n_passthrough=n_pass_est,
            min_bytes=(4 * 1024 * 1024 if len(layers) >= 100 else 256 * 1024),
        )
        writer = IncrementalSafetensorsWriter(out_p, reserve_header_bytes=reserve_hdr)
        sink = ComfyUILosslessSink(writer, key_prefix="")
        replaced_keys: set[str] = set()
        block_reports: list[dict[str, Any]] = []
        resumed_blocks = 0
        skipped_layers: list[str] = []

        try:
            with SafetensorsStreamReader(src_p) as sf:
                all_keys = set(sf.keys())

                for b_idx in block_ids:
                    b_layers = by_block[b_idx]
                    if journal is not None and journal.is_block_done(b_idx):
                        tensors, layers_meta, brep = journal.load_block(b_idx)
                        if on_resumed_block is not None:
                            on_resumed_block(b_idx, b_layers)
                        for lname in layers_meta:
                            full_base = f"{key_prefix}{lname}"
                            replaced_keys.update(f"{full_base}{suf}" for suf in _SOURCE_SCALE_SUFFIXES)
                        for tk, tv in tensors.items():
                            writer.write(tk, tv)
                        sink.layers_meta.update(layers_meta)
                        block_reports.append({**brep, "resumed": True})
                        resumed_blocks += 1
                        continue

                    free_ram = _mem_avail_gib()
                    if free_ram < self.min_free_ram_gib:
                        raise MemoryError(
                            f"Available host RAM {free_ram:.2f} GiB dropped below guard "
                            f"{self.min_free_ram_gib:.2f} GiB before block {b_idx}"
                        )

                    b_stats = stats_provider(b_idx, b_layers) if stats_provider is not None else {}
                    layer_reports: list[dict[str, Any]] = []
                    collector = MemoryCollectingSink() if journal is not None else None
                    active_sink = collector if collector is not None else sink
                    # Shared-input Cholesky U cache keyed by (shared_input_group, use_rot, convrot_gs, damp, group_act_order).
                    u_cache: dict[tuple[str, bool, int, float, bool], dict[str, Any]] = {}
                    # Pre-count remaining consumers per shared_input_group so entries evict immediately after last use.
                    group_remaining: dict[str, int] = {}
                    for _gl in b_layers:
                        if _gl.shared_input_group:
                            group_remaining[_gl.shared_input_group] = group_remaining.get(_gl.shared_input_group, 0) + 1

                    for l in b_layers:
                        target = _resolve_target_for_layer(
                            l,
                            n_blocks,
                            self.target_format,
                            w6_layer_names=self.w6_layer_names,
                            w6_edge=self.w6_edge,
                            w6_tail=self.w6_tail,
                            group_size=self.group_size,
                            convrot_groupsize=self.convrot_groupsize,
                            damp=self.damp,
                            panel_size=self.panel_size,
                        )
                        active_solver = _select_solver_for_target(
                            self.solver,
                            target,
                            w6_solver=self.w6_solver,
                            nvfp4_solver=self.nvfp4_solver,
                            scale_rule=self.scale_rule,
                            group_act_order=self.group_act_order,
                            zero_dead_channels=self.zero_dead_channels,
                        )
                        try:
                            sp = active_solver.plan(l, target, self.budget)
                        except ValueError:
                            skipped_layers.append(l.name)
                            continue

                        full_base = f"{key_prefix}{l.name}"
                        replaced_keys.update(f"{full_base}{suf}" for suf in _SOURCE_SCALE_SUFFIXES)
                        t_r0 = time.perf_counter()
                        w_cpu = _load_source_weight_float(sf, all_keys, full_base, self.convrot_groupsize)
                        w_cpu = _apply_source_dtype(w_cpu, self.source_dtype)
                        read_s += time.perf_counter() - t_r0
                        _sample_mem()
                        l_stats = b_stats.get(l.name)

                        if (
                            l_stats is not None
                            and active_solver.requires_hessian
                            and l.shared_input_group
                            and active_solver.name in ("convrot_ldlq", "nvfp4_ldlq")
                            and "u_cached" not in (l_stats.extra or {})
                        ):
                            use_rot = active_solver.name == "convrot_ldlq"
                            g_ao = bool(getattr(active_solver, "group_act_order", False)) if not use_rot else False
                            ckey = (
                                l.shared_input_group,
                                use_rot,
                                target.convrot_groupsize if use_rot else 0,
                                float(target.damp),
                                g_ao,
                            )
                            if ckey not in u_cache:
                                fdev = (
                                    torch.device("cuda", torch.cuda.current_device())
                                    if (torch.cuda.is_available() and sp.factor_device == "cuda")
                                    else torch.device("cpu")
                                )
                                if use_rot:
                                    keep_u_gpu = (
                                        torch.cuda.is_available()
                                        and fdev.type == "cuda"
                                        and sp.run_device == "cuda"
                                        and l_stats.matrix.numel() * 4 + (768 << 20)
                                        <= int(torch.cuda.mem_get_info(fdev)[0])
                                    )
                                    u_m, d_m, f_info = convrot_reverse_cholesky(
                                        l_stats.matrix,
                                        damp=target.damp,
                                        group_size=target.convrot_groupsize,
                                        out_dtype=torch.float32,
                                        keep_on_gpu=keep_u_gpu,
                                        device=fdev,
                                        return_info=True,
                                    )
                                    u_cache[ckey] = {
                                        "u": u_m,
                                        "dead": d_m,
                                        "meta": {
                                            "basis": "convrot",
                                            "convrot_groupsize": int(target.convrot_groupsize),
                                            "k": int(l.in_features),
                                            "damp": float(target.damp),
                                            "factor_device": f_info.get("factor_device"),
                                            "factor_dtype": f_info.get("factor_dtype"),
                                        },
                                    }
                                    del u_m, d_m
                                else:
                                    g_perm = None
                                    h_mat = l_stats.matrix
                                    if g_ao:
                                        ng = int(l.in_features) // 16
                                        gd = h_mat.detach().diagonal().to(device="cpu", dtype=torch.float64).reshape(ng, 16).sum(dim=1)
                                        g_perm = torch.argsort(gd, descending=True)
                                        cp = (g_perm.unsqueeze(-1) * 16 + torch.arange(16, dtype=g_perm.dtype)).reshape(-1)
                                        h_mat = h_mat.detach().cpu()[cp][:, cp].contiguous()
                                    u_m, d_m = _original_basis_reverse_cholesky(
                                        h_mat,
                                        damp=target.damp,
                                        out_dtype=torch.float64,
                                        keep_on_gpu=False,
                                        device=fdev,
                                    )
                                    u_cache[ckey] = {
                                        "u": u_m,
                                        "dead": d_m,
                                        "meta": {
                                            "basis": "original",
                                            "k": int(l.in_features),
                                            "damp": float(target.damp),
                                            "group_act_order": g_ao,
                                            "group_perm": g_perm,
                                        },
                                    }
                            l_stats = HessianStats(
                                matrix=l_stats.matrix,
                                n_tokens=l_stats.n_tokens,
                                basis=l_stats.basis,
                                normalization=l_stats.normalization,
                                extra={**(l_stats.extra or {}), "u_cached": u_cache[ckey]},
                            )

                        t_s0 = time.perf_counter()
                        rep = active_solver.solve(w_cpu, l_stats, sp, active_sink)
                        solve_s += time.perf_counter() - t_s0
                        layer_reports.append(rep.to_dict())
                        del w_cpu, l_stats
                        if l.shared_input_group and l.shared_input_group in group_remaining:
                            group_remaining[l.shared_input_group] -= 1
                            if group_remaining[l.shared_input_group] <= 0:
                                for _ek in [ek for ek in u_cache if ek[0] == l.shared_input_group]:
                                    u_cache.pop(_ek, None)
                        _sample_mem()

                    u_cache.clear()
                    brep = {
                        "block": b_idx,
                        "n_layers": len(layer_reports),
                        "layers": layer_reports,
                        "mem_avail_gib": round(_mem_avail_gib(), 2),
                    }
                    if journal is not None and collector is not None:
                        t_w0 = time.perf_counter()
                        journal.commit_block(b_idx, collector.payloads, brep)
                        for p in collector.payloads:
                            sink.emit(p)
                        write_s += time.perf_counter() - t_w0
                        del collector
                    block_reports.append({**brep, "resumed": False})
                    _cleanup_device()
                    _sample_mem()

                    if after_block_hook is not None:
                        after_block_hook(b_idx)

                # Copy all untouched tensors verbatim (including comfy_attention.config, norms, biases).
                t_pt0 = time.perf_counter()
                for k in sorted(all_keys):
                    if k in replaced_keys:
                        continue
                    out_k = k[len(key_prefix) :] if (key_prefix and k.startswith(key_prefix)) else k
                    t_pass = sf.get_tensor(k)
                    _sample_mem()
                    writer.write(out_k, t_pass)
                    del t_pass
                passthrough_s += time.perf_counter() - t_pt0
                _sample_mem()

            if not sink.layers_meta:
                raise RuntimeError(f"Zero layers were quantized for {src_p}; refusing to write empty checkpoint")

            # Preserve untouched pre-quantized layer metadata when rewriting a partial checkpoint.
            preserved_layers: dict[str, Any] = {}
            if "_quantization_metadata" in orig_meta:
                try:
                    orig_qm = json.loads(orig_meta["_quantization_metadata"]).get("layers") or {}
                    for k, v in orig_qm.items():
                        out_k = k[len(key_prefix) :] if (key_prefix and k.startswith(key_prefix)) else k
                        if out_k not in sink.layers_meta and f"{out_k}.weight" not in replaced_keys:
                            preserved_layers[out_k] = v
                except Exception:
                    pass
            merged_layers = {**preserved_layers, **sink.layers_meta}
            base_meta = {k: v for k, v in orig_meta.items() if k != "_quantization_metadata"}
            provenance = {
                "engine": "orbit-x2v",
                "version": str(_orbit_version),
                "w4a8_pack_layout": _W4A8_PACK_LAYOUT_VERSION if not preserved_layers else "mixed_preserved",
                "preserved_layers": len(preserved_layers),
                "solver": self.solver.name,
                "solver_version": self.solver.version,
                "source_dtype": self.source_dtype,
            }
            out_meta = {
                **base_meta,
                "_quantization_metadata": json.dumps({"layers": merged_layers}),
                "_orbit_quant_engine": json.dumps(provenance, separators=(",", ":"), sort_keys=True),
                "orbit_x2v_quant_solver": f"{self.solver.name}@{self.solver.version}",
                "orbit_x2v_quant_family": family,
            }
            t_fin0 = time.perf_counter()
            fin = writer.finish(out_meta)
            write_s += time.perf_counter() - t_fin0
        except BaseException:
            writer.abort()
            raise

        _sample_mem()
        swap_delta_mib = (int(psutil.swap_memory().used) - swap_start_bytes) / (1024**2)
        peak_vram_gib = 0.0
        if torch.cuda.is_available():
            try:
                peak_vram_gib = float(torch.cuda.max_memory_allocated()) / (1024**3)
            except Exception:
                peak_vram_gib = 0.0
        total_s = time.perf_counter() - t_total0
        return {
            **fin,
            "family": family,
            "solver": self.solver.name,
            "solver_version": self.solver.version,
            "source_dtype": self.source_dtype,
            "target_format": self.target_format,
            "n_blocks": len(block_ids),
            "resumed_blocks": resumed_blocks,
            "n_quantized_layers": len(sink.layers_meta),
            "n_skipped_layers": len(skipped_layers),
            "provenance": provenance,
            "timings": {
                "read_s": round(read_s, 3),
                "solve_s": round(solve_s, 3),
                "write_s": round(write_s, 3),
                "passthrough_s": round(passthrough_s, 3),
                "total_s": round(total_s, 3),
            },
            "memory": {
                "peak_rss_gib": round(peak_rss_bytes / (1024**3), 3),
                "min_mem_avail_gib": round(min_avail_bytes / (1024**3), 3),
                "swap_delta_mib": round(swap_delta_mib, 2),
                "peak_vram_gib": round(peak_vram_gib, 3),
            },
            "blocks": block_reports,
        }


def verify_quantized_checkpoint(
    path: Path | str,
    *,
    sample_layers: int = 4,
    check_dequant: bool = True,
    compare_source: Path | str | None = None,
    source_dtype: str = "auto",
) -> dict[str, Any]:
    """Validate a quantized safetensors checkpoint for stock ComfyUI integrity.

    When ``compare_source`` is provided (and ``check_dequant=True``), computes exact FP64
    ``sqnr_db``, ``cosine``, and ``max_abs_err`` against the matching source layer weights.
    """
    src_dt = _normalize_source_dtype(source_dtype)
    p = Path(path)
    file_size = int(p.stat().st_size)
    header, meta = read_safetensors_header_cpu(p)
    errors: list[str] = []
    warnings: list[str] = []

    provenance: dict[str, Any] | None = None
    prov_raw = meta.get("_orbit_quant_engine")
    if prov_raw:
        try:
            parsed = json.loads(prov_raw)
            if isinstance(parsed, dict):
                provenance = parsed
        except Exception as exc:
            warnings.append(f"Malformed _orbit_quant_engine provenance JSON: {exc}")

    # Validate data_offsets against actual tensor payload size (catches truncated files even with --no-dequant).
    with open(p, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
    body_size = max(0, file_size - (8 + hdr_len))
    for tk, info in header.items():
        if not isinstance(info, dict):
            continue
        offsets = info.get("data_offsets")
        if not (isinstance(offsets, list) and len(offsets) == 2):
            errors.append(f"Invalid data_offsets for tensor {tk!r}")
            break
        s0, s1 = int(offsets[0]), int(offsets[1])
        if s0 < 0 or s1 < s0 or s1 > body_size:
            errors.append(f"Truncated/out-of-bounds tensor {tk!r}: [{s0}, {s1}] > body_size={body_size}")
            break

    qmeta_raw = meta.get("_quantization_metadata")
    if not qmeta_raw:
        errors.append("Missing _quantization_metadata in safetensors header")
        return {"ok": False, "path": str(p), "errors": errors, "warnings": warnings}

    try:
        qmeta = json.loads(qmeta_raw)
    except Exception as exc:
        errors.append(f"Malformed _quantization_metadata JSON: {exc}")
        return {"ok": False, "path": str(p), "errors": errors, "warnings": warnings}
    layers_meta = qmeta.get("layers") or {}
    if not layers_meta:
        errors.append("_quantization_metadata.layers is empty")

    format_counts: dict[str, int] = {}
    stale_scales: list[str] = []
    missing_keys: list[str] = []
    bad_dtypes: list[str] = []
    unknown_formats: list[str] = []

    for lname, linfo in sorted(layers_meta.items()):
        fmt = str(linfo.get("format", ""))
        format_counts[fmt] = format_counts.get(fmt, 0) + 1
        wk = f"{lname}.weight"
        cqk = f"{lname}.comfy_quant"
        if wk not in header:
            missing_keys.append(wk)
        if cqk not in header:
            missing_keys.append(cqk)
        if f"{lname}.scale_weight" in header:
            stale_scales.append(f"{lname}.scale_weight")
        if fmt in ("w3a8_int8", "asym_w4a8_int8", "w5a8_int8", "w6a8_int8"):
            srk = f"{lname}.weight_s_rel"
            sck = f"{lname}.weight_s_channel"
            if srk not in header:
                missing_keys.append(srk)
            elif header[srk].get("dtype") != "F8_E4M3":
                bad_dtypes.append(f"{srk}={header[srk].get('dtype')}")
            if sck not in header:
                missing_keys.append(sck)
        elif fmt == "nvfp4":
            sk = f"{lname}.weight_scale"
            s2k = f"{lname}.weight_scale_2"
            if sk not in header:
                missing_keys.append(sk)
            elif header[sk].get("dtype") != "F8_E4M3":
                bad_dtypes.append(f"{sk}={header[sk].get('dtype')}")
            if s2k not in header:
                missing_keys.append(s2k)
        else:
            unknown_formats.append(f"{lname}={fmt!r}")

    if unknown_formats:
        errors.append(f"Unsupported/unknown format entries (e.g. {unknown_formats[:4]})")

    if missing_keys:
        errors.append(f"Missing {len(missing_keys)} expected tensors (e.g. {missing_keys[:4]})")
    if stale_scales:
        errors.append(f"Found {len(stale_scales)} stale FP8 .scale_weight tensors (e.g. {stale_scales[:4]})")
    if bad_dtypes:
        errors.append(f"Unexpected scale dtypes (e.g. {bad_dtypes[:4]})")

    has_non4_wxa8 = any(format_counts.get(f, 0) > 0 for f in ("w3a8_int8", "w5a8_int8", "w6a8_int8"))
    if has_non4_wxa8 and (provenance is None or provenance.get("w4a8_pack_layout") != _W4A8_PACK_LAYOUT_VERSION):
        warnings.append(
            f"Checkpoint contains non-4-bit W*A8 layers without _orbit_quant_engine.w4a8_pack_layout="
            f"{_W4A8_PACK_LAYOUT_VERSION!r}; pre-2b90a27 pure-PyTorch fallback exports must be re-exported."
        )

    comfy_attn_count = sum(1 for k in header if isinstance(k, str) and k.endswith(".comfy_attention.config"))
    dequant_checked: list[dict[str, Any]] = []
    source_comparison: dict[str, Any] | None = None

    if check_dequant and not errors and sample_layers > 0:
        import torch
        from .math_convrot import compute_sqnr_db, default_asym_codebook, dequantize_grouped_w4a8_reference
        from .solvers_nvfp4 import dequantize_nvfp4_reference

        src_sf = None
        src_keys: set[str] = set()
        src_prefix = ""
        src_p_cmp: Path | None = None
        if compare_source is not None:
            src_p_cmp = Path(compare_source)
            src_hdr, _ = read_safetensors_header_cpu(src_p_cmp)
            _sfam, src_prefix, _sl = discover_model_layers(src_hdr)
            src_sf = SafetensorsStreamReader(src_p_cmp)
            src_sf.__enter__()
            src_keys = set(src_sf.keys())

        names = sorted(layers_meta)
        picked: list[str] = []
        seen_fmt: set[str] = set()
        # Ensure every distinct format in a hybrid checkpoint gets decoded at least once.
        for ln in names:
            fmt = str(layers_meta[ln].get("format", ""))
            if fmt not in seen_fmt:
                seen_fmt.add(fmt)
                picked.append(ln)
        step = max(1, len(names) // sample_layers)
        for i in range(0, len(names), step):
            if len(picked) >= max(sample_layers, len(seen_fmt)):
                break
            ln = names[i]
            if ln not in picked:
                picked.append(ln)

        sqnrs: list[tuple[str, float, float]] = []
        try:
          with SafetensorsStreamReader(p) as sf:
            for lname in picked:
                linfo = layers_meta[lname]
                fmt = str(linfo.get("format", ""))
                cq_bytes = bytes(sf.get_tensor(f"{lname}.comfy_quant").tolist()).decode("utf-8")
                cq_obj = json.loads(cq_bytes)
                if cq_obj.get("format") != fmt:
                    errors.append(f"comfy_quant mismatch for {lname}: {cq_obj.get('format')} vs {fmt}")
                    continue
                if fmt != "nvfp4":
                    for mk in ("group_size", "convrot_groupsize"):
                        if mk in cq_obj and mk in linfo and int(cq_obj[mk]) != int(linfo[mk]):
                            errors.append(f"comfy_quant {mk} mismatch for {lname}: {cq_obj[mk]} vs {linfo[mk]}")
                    if any(lname in e for e in errors):
                        continue
                if fmt == "nvfp4":
                    qdata = sf.get_tensor(f"{lname}.weight")
                    ws = sf.get_tensor(f"{lname}.weight_scale")
                    ws2 = sf.get_tensor(f"{lname}.weight_scale_2")
                    out_f = int(qdata.shape[0])
                    in_f = int(qdata.shape[1]) * 2
                    try:
                        from comfy_kitchen.tensor import TensorCoreNVFP4Layout
                    except ImportError:
                        w_dec = dequantize_nvfp4_reference(qdata, ws, ws2, out_f, in_f)
                        backend = "reference"
                    else:
                        params = TensorCoreNVFP4Layout.Params(
                            scale=ws2,
                            orig_dtype=torch.bfloat16,
                            orig_shape=(out_f, in_f),
                            block_scale=ws,
                        )
                        try:
                            w_dec = TensorCoreNVFP4Layout.dequantize(qdata, params).float()
                            backend = "comfy_kitchen"
                        except Exception as exc:
                            errors.append(f"comfy_kitchen NVFP4 decode failed for {lname}: {exc}")
                            continue
                else:
                    qdata = sf.get_tensor(f"{lname}.weight")
                    sr = sf.get_tensor(f"{lname}.weight_s_rel")
                    sch = sf.get_tensor(f"{lname}.weight_s_channel")
                    bits = FORMAT_TO_BITS[fmt]
                    gs = int(linfo.get("group_size", 16))
                    cgs = int(linfo.get("convrot_groupsize", 256))
                    out_f = int(qdata.shape[0])
                    in_f = int(sr.shape[1]) * gs
                    cb = sf.get_tensor(f"{lname}.weight_codebook") if f"{lname}.weight_codebook" in header else None
                    try:
                        from comfy_kitchen.tensor import AsymW4A8Int8Layout
                    except ImportError:
                        from .math_convrot import unpack_w4a8_codes

                        lv, _ = default_asym_codebook(bits, device="cpu")
                        if cb is not None:
                            lv = cb.float()
                        u_codes = unpack_w4a8_codes(qdata, in_f, bits)
                        w_dec = dequantize_grouped_w4a8_reference(
                            u_codes, sr, sch, lv, bits=bits, group_size=gs, convrot_groupsize=cgs
                        )
                        backend = "reference"
                    else:
                        params = AsymW4A8Int8Layout.Params(
                            scale=sr,
                            orig_dtype=torch.bfloat16,
                            orig_shape=(out_f, in_f),
                            s_channel=sch,
                            codebook=cb,
                            group_size=gs,
                            convrot_groupsize=cgs,
                        )
                        try:
                            w_dec = AsymW4A8Int8Layout.dequantize(qdata, params).float()
                            backend = "comfy_kitchen"
                        except Exception as exc:
                            errors.append(f"comfy_kitchen W*A8 decode failed for {lname}: {exc}")
                            continue

                finite = bool(torch.isfinite(w_dec).all().item())
                if not finite:
                    errors.append(f"Non-finite decoded weights in {lname}")
                entry: dict[str, Any] = {
                    "layer": lname,
                    "fmt": fmt,
                    "shape": [int(s) for s in w_dec.shape],
                    "finite": finite,
                    "std": round(float(w_dec.std().item()), 6),
                    "backend": backend,
                }
                if src_sf is not None:
                    full_src_base = f"{src_prefix}{lname}"
                    if f"{full_src_base}.weight" in src_keys:
                        cgs_src = int(linfo.get("convrot_groupsize", 256))
                        w_ref = _apply_source_dtype(
                            _load_source_weight_float(src_sf, src_keys, full_src_base, cgs_src),
                            src_dt,
                        )
                        sqnr = float(compute_sqnr_db(w_ref, w_dec))
                        r_flat = w_ref.double().reshape(-1)
                        d_flat = w_dec.double().reshape(-1)
                        cos = float(
                            (r_flat * d_flat).sum() / (r_flat.norm() * d_flat.norm()).clamp_min(1e-12)
                        )
                        max_abs = float((r_flat - d_flat).abs().max().item())
                        entry["sqnr_db"] = round(sqnr, 3) if math.isfinite(sqnr) else sqnr
                        entry["cosine"] = round(cos, 6)
                        entry["max_abs_err"] = round(max_abs, 6)
                        sqnrs.append((lname, sqnr, cos))
                        del w_ref, r_flat, d_flat
                    else:
                        warnings.append(f"compare_source missing layer {full_src_base!r}")
                dequant_checked.append(entry)
        finally:
            if src_sf is not None:
                src_sf.__exit__(None, None, None)

        if src_p_cmp is not None:
            if sqnrs:
                finite_sqnrs = [s for _n, s, _c in sqnrs if math.isfinite(s)]
                worst_n, worst_s, _wc = min(sqnrs, key=lambda item: item[1])
                source_comparison = {
                    "source": str(src_p_cmp),
                    "source_dtype": src_dt,
                    "n_compared": len(sqnrs),
                    "mean_sqnr_db": round(sum(finite_sqnrs) / len(finite_sqnrs), 3) if finite_sqnrs else None,
                    "min_sqnr_db": round(worst_s, 3) if math.isfinite(worst_s) else worst_s,
                    "worst_layer": worst_n,
                    "mean_cosine": round(sum(c for _n, _s, c in sqnrs) / len(sqnrs), 6),
                }
            else:
                errors.append(f"compare_source matched 0 sampled layers in {src_p_cmp}")
                source_comparison = {
                    "source": str(src_p_cmp),
                    "source_dtype": src_dt,
                    "n_compared": 0,
                    "mean_sqnr_db": None,
                    "min_sqnr_db": None,
                    "worst_layer": None,
                    "mean_cosine": None,
                }

    res_out: dict[str, Any] = {
        "ok": len(errors) == 0,
        "path": str(p),
        "bytes": int(p.stat().st_size),
        "gib": round(int(p.stat().st_size) / (1024**3), 3),
        "n_quantized_layers": len(layers_meta),
        "format_counts": format_counts,
        "comfy_attention_configs": comfy_attn_count,
        "provenance": provenance,
        "dequant_checked": dequant_checked,
        "errors": errors,
        "warnings": warnings,
    }
    if source_comparison is not None:
        res_out["source_comparison"] = source_comparison
    return res_out


def quantize_safetensors_standalone(
    src_path: Path | str,
    out_path: Path | str,
    *,
    solver_name: str = "rtn",
    target_format: str = "w4a8",
    scale_rule: str = "four_over_six",
    max_vram_gib: float = 16.0,
    max_ram_gib: float = 30.0,
    w6_edge: int = 2,
    w6_tail: int = 10,
    w6_layer_names: set[str] | None = None,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    panel_size: int = 128,
    source_dtype: str = "auto",
    work_dir: Path | str | None = None,
    resume: bool = False,
    check_disk_space: bool = True,
) -> dict[str, Any]:
    """Standalone zero-calibration streaming quantization helper (``rtn`` / ``nvfp4_rtn``)."""
    solver_kwargs = {"scale_rule": scale_rule} if str(solver_name).strip().lower() in ("nvfp4_rtn", "nvfp4_ldlq") else {}
    solver = get_solver(solver_name, **solver_kwargs)
    budget = MemoryBudget(max_vram_gib=max_vram_gib, max_ram_gib=max_ram_gib)
    q = StreamingBlockQuantizer(
        solver,
        budget,
        target_format=target_format,
        w6_edge=w6_edge,
        w6_tail=w6_tail,
        w6_layer_names=w6_layer_names,
        scale_rule=scale_rule,
        source_dtype=source_dtype,
        group_size=group_size,
        convrot_groupsize=convrot_groupsize,
        panel_size=panel_size,
    )
    return q.quantize(src_path, out_path, work_dir=work_dir, resume=resume, check_disk_space=check_disk_space)


def compute_layer_w4_w6_sensitivity(
    w_cpu: Any,
    h_cpu: Any,
    layer: LayerDescriptor,
    *,
    damp: float = 0.01,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    panel_size: int = 128,
    budget: MemoryBudget | None = None,
    u_cached: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact H-weighted W4 vs W6 ConvRot-LDLQ proxy error for ``allocate_w6_budget``."""
    import torch
    from .allocator import estimate_w6_extra_bytes
    from .math_convrot import (
        convrot_reverse_cholesky,
        convrot_rotate_cols,
        default_asym_codebook,
        regular_hadamard,
        run_grouped_w4a8_panel_ldlq,
    )

    b = budget if budget is not None else MemoryBudget()
    from .solvers import _select_panel_size

    aligned_panel = _select_panel_size(layer.in_features, group_size, panel_size)
    use_cuda = torch.cuda.is_available() and b.usable_vram_bytes > 0
    run_dev = torch.device("cuda", torch.cuda.current_device()) if use_cuda else torch.device("cpu")
    factor_dev = run_dev if (use_cuda and (4 * layer.in_features * layer.in_features * 4 + (128 << 20)) <= b.usable_vram_bytes) else torch.device("cpu")

    if u_cached is not None:
        u_mat, _dead = u_cached
    else:
        u_mat, _dead = convrot_reverse_cholesky(
            h_cpu,
            damp=damp,
            group_size=convrot_groupsize,
            out_dtype=torch.float64,
            keep_on_gpu=False,
            device=factor_dev,
        )

    with torch.no_grad():
        w_f = w_cpu.detach().to(device="cpu", dtype=torch.float32)
        h_reg = regular_hadamard(convrot_groupsize, dtype=torch.float32, device="cpu")
        w_rot = convrot_rotate_cols(w_f, h_reg, convrot_groupsize)
        h_dev = run_dev if (use_cuda and h_cpu.numel() * 4 + w_f.numel() * 8 + (128 << 20) <= torch.cuda.mem_get_info(run_dev)[0]) else torch.device("cpu")
        h_t = h_cpu.detach().to(device=h_dev, dtype=torch.float32)

        def _h_err(bits: int) -> tuple[float, float]:
            lt, _cb = default_asym_codebook(bits, device="cpu")
            _u, _sr, _sc, q_rot_hat = run_grouped_w4a8_panel_ldlq(
                w_rot,
                u_mat,
                lt,
                bits=bits,
                group_size=group_size,
                panel_size=aligned_panel,
                run_dev=run_dev,
            )
            # Symmetric orthogonal Regular Hadamard => H_reg^T = H_reg.
            d_orig = convrot_rotate_cols(w_rot - q_rot_hat, h_reg, convrot_groupsize)
            d_t = d_orig.to(device=h_dev, dtype=torch.float32)
            # tr(D H D^T) = sum((D @ H) * D)
            he = float(((d_t @ h_t) * d_t).sum(dtype=torch.float64).item())
            we = float((d_t * d_t).sum(dtype=torch.float64).item())
            return he, we

        err_w4, sse_w4 = _h_err(4)
        err_w6, sse_w6 = _h_err(6)
        del h_t

    numel = max(1, int(layer.num_elements))
    return {
        "layer_name": layer.name,
        "block_idx": layer.block_idx,
        "modality": layer.modality,
        "num_elements": layer.num_elements,
        "err_w4": err_w4,
        "err_w6": err_w6,
        "sse_w4": sse_w4,
        "sse_w6": sse_w6,
        "mse_w4": sse_w4 / float(numel),
        "mse_w6": sse_w6 / float(numel),
        "extra_bytes": estimate_w6_extra_bytes(layer.num_elements),
    }


def quantize_safetensors_rtn(
    src_path: Path | str,
    out_path: Path | str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Backward-compatible wrapper invoking ``quantize_safetensors_standalone(solver_name='rtn')``."""
    return quantize_safetensors_standalone(src_path, out_path, solver_name="rtn", **kwargs)

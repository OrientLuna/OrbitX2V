"""Consumer-GPU streaming block quantizer, pure-CPU planner, and Hessian accumulator.

Strictly ComfyUI-free. ``estimate_quantize_plan`` runs with zero ``torch`` imports.
"""

from __future__ import annotations

import gc
import json
import math
import re
import struct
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
from .writer import (
    ComfyUILosslessSink,
    IncrementalSafetensorsWriter,
    MemoryCollectingSink,
    QuantizeCheckpointJournal,
    compute_resume_fingerprint,
)

_BLOCK_RE = re.compile(r"^(?P<prefix>.*?)blocks\.(?P<idx>\d+)\.(?P<sub>.+)\.weight$")
_LINEAR_SUB_HINTS = (
    "attn.qkv_proj",
    "attn.out_proj",
    "attn.q_proj",
    "attn.k_proj",
    "attn.v_proj",
    "attn.wq",
    "attn.wk",
    "attn.wv",
    "attn.wo",
    "mlp.fc1",
    "mlp.fc2",
    "mlp.gate",
    "mlp.up",
    "mlp.down",
    "ffn.w1",
    "ffn.w2",
    "ffn.w3",
)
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


def read_safetensors_header_cpu(path: Path | str) -> tuple[dict[str, Any], dict[str, str]]:
    """Pure-Python safetensors header reader requiring zero ``torch`` or ``safetensors``."""
    with open(path, "rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        hdr_bytes = fh.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors header: {path}")
    header = json.loads(hdr_bytes.decode("utf-8"))
    meta = {str(k): str(v) for k, v in (header.pop("__metadata__", None) or {}).items()}
    return header, meta


def discover_quantizable_layers(header: dict[str, Any]) -> tuple[str, list[LayerDescriptor]]:
    """Discover block-structured 2-D linear weight layers from a safetensors header."""
    layers: list[LayerDescriptor] = []
    prefix_counts: dict[str, int] = {}
    for key, info in header.items():
        if not isinstance(info, dict):
            continue
        shape = info.get("shape") or []
        if len(shape) != 2:
            continue
        m = _BLOCK_RE.match(key)
        if not m:
            continue
        sub = m.group("sub")
        if not any(sub == h or sub.endswith(h) for h in _LINEAR_SUB_HINTS):
            continue
        prefix = m.group("prefix")
        prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1
        out_f, in_f = int(shape[0]), int(shape[1])
        clean_name = key[len(prefix) : -len(".weight")] if prefix else key[: -len(".weight")]
        layers.append(
            LayerDescriptor(
                name=clean_name,
                out_features=out_f,
                in_features=in_f,
                source_dtype=str(info.get("dtype", "BF16")),
                block_idx=int(m.group("idx")),
            )
        )
    layers.sort(key=lambda x: (x.block_idx if x.block_idx is not None else -1, x.name))
    key_prefix = max(prefix_counts, key=prefix_counts.get) if prefix_counts else ""
    return key_prefix, layers


def _resolve_target_for_block(
    block_idx: int | None,
    n_blocks: int,
    target_format: str,
    *,
    w6_edge: int,
    w6_tail: int,
    group_size: int,
    convrot_groupsize: int,
    damp: float,
    panel_size: int,
) -> TargetSpec:
    fmt_key = str(target_format).strip().lower()
    if fmt_key == "hybrid_w6":
        w6_set = set(range(0, max(0, w6_edge))) | set(range(max(0, n_blocks - max(0, w6_tail)), n_blocks))
        chosen = "w6a8_int8" if (block_idx in w6_set) else "asym_w4a8_int8"
    else:
        chosen = normalize_target_format(fmt_key)
    return TargetSpec(
        fmt=chosen,
        group_size=group_size,
        convrot=True,
        convrot_groupsize=convrot_groupsize,
        damp=damp,
        preferred_panel_size=panel_size,
    )


def estimate_quantize_plan(
    src_path: Path | str,
    *,
    target_format: str = "w4a8",
    solver_name: str = "convrot_ldlq",
    max_vram_gib: float = 16.0,
    max_ram_gib: float = 30.0,
    w6_edge: int = 2,
    w6_tail: int = 10,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    damp: float = 0.01,
    panel_size: int = 128,
) -> dict[str, Any]:
    """Pure-CPU preflight capacity estimate for streaming quantization (zero ``torch`` import)."""
    p = Path(src_path)
    src_bytes = int(p.stat().st_size)
    header, _meta = read_safetensors_header_cpu(p)
    key_prefix, layers = discover_quantizable_layers(header)
    block_indices = sorted({l.block_idx for l in layers if l.block_idx is not None})
    n_blocks = (max(block_indices) + 1) if block_indices else 0

    solver = get_solver(solver_name)
    budget = MemoryBudget(max_vram_gib=max_vram_gib, max_ram_gib=max_ram_gib)

    quant_keys: set[str] = set()
    est_quant_bytes = 0
    max_vram_bytes = 0
    max_ram_bytes = 0
    format_counts: dict[str, int] = {}
    factor_devs: set[str] = set()
    run_devs: set[str] = set()

    for layer in layers:
        target = _resolve_target_for_block(
            layer.block_idx,
            n_blocks,
            target_format,
            w6_edge=w6_edge,
            w6_tail=w6_tail,
            group_size=group_size,
            convrot_groupsize=convrot_groupsize,
            damp=damp,
            panel_size=panel_size,
        )
        sp = solver.plan(layer, target, budget)
        max_vram_bytes = max(max_vram_bytes, sp.estimated_vram_bytes)
        max_ram_bytes = max(max_ram_bytes, sp.estimated_ram_bytes)
        format_counts[target.fmt] = format_counts.get(target.fmt, 0) + 1
        factor_devs.add(sp.factor_device)
        run_devs.add(sp.run_device)

        bits = FORMAT_TO_BITS[target.fmt]
        packed_b = math.ceil(layer.num_elements * bits / 8)
        s_rel_b = layer.out_features * (layer.in_features // group_size)
        s_ch_b = layer.out_features * 4
        est_quant_bytes += packed_b + s_rel_b + s_ch_b + 512

        full_base = f"{key_prefix}{layer.name}"
        quant_keys.update({f"{full_base}.weight", f"{full_base}.weight_scale", f"{full_base}.comfy_quant"})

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
    usable_ram = budget.usable_ram_bytes
    fits_ram = max_ram_bytes <= usable_ram
    return {
        "source": str(p),
        "source_gib": round(src_bytes / (1024**3), 3),
        "key_prefix": key_prefix,
        "n_blocks": n_blocks,
        "n_target_layers": len(layers),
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
    }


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

    def __init__(self, in_features: int, *, device: str = "cuda", chunk_size: int = 4096) -> None:
        import torch

        self.in_features = int(in_features)
        self.chunk_size = max(1, int(chunk_size))
        self.n_tokens = 0
        dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self._dev = dev
        self._h = torch.zeros((self.in_features, self.in_features), device=dev, dtype=torch.float32)

    def update(self, x: Any) -> None:
        import torch

        with torch.no_grad():
            t = x.detach().reshape(-1, self.in_features)
            n_r = int(t.shape[0])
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


def _load_source_weight_float(sf: Any, keys: set[str], full_base: str, convrot_groupsize: int) -> Any:
    """Load a weight tensor from safetensors, transparently inverting INT8-ConvRot if present."""
    import torch
    from .math_convrot import dequantize_int8_convrot

    wk = f"{full_base}.weight"
    w = sf.get_tensor(wk)
    sk = f"{full_base}.weight_scale"
    cqk = f"{full_base}.comfy_quant"
    if w.dtype == torch.int8 and sk in keys and cqk in keys:
        cq_raw = bytes(sf.get_tensor(cqk).tolist()).decode("utf-8", errors="ignore")
        cq_obj = json.loads(cq_raw)
        if cq_obj.get("format") == "int8_convrot":
            gs = int(cq_obj.get("convrot_groupsize", convrot_groupsize))
            sc = sf.get_tensor(sk)
            return dequantize_int8_convrot(w, sc, group_size=gs, dtype=torch.float32, device="cpu")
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
        after_block_hook: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        """Quantize ``src_path`` block by block into ``out_path`` via incremental streaming."""
        from safetensors import safe_open

        src_p = Path(src_path)
        out_p = Path(out_path)
        header, orig_meta = read_safetensors_header_cpu(src_p)
        key_prefix, layers = discover_quantizable_layers(header)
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

        target_sig = {
            "target_format": self.target_format,
            "w6_edge": self.w6_edge,
            "w6_tail": self.w6_tail,
            "group_size": self.group_size,
            "convrot_groupsize": self.convrot_groupsize,
            "damp": self.damp,
            "panel_size": self.panel_size,
        }
        fp = compute_resume_fingerprint(
            source_size=int(src_p.stat().st_size),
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

        writer = IncrementalSafetensorsWriter(out_p)
        sink = ComfyUILosslessSink(writer, key_prefix="")
        replaced_keys: set[str] = set()
        block_reports: list[dict[str, Any]] = []
        resumed_blocks = 0

        try:
            with safe_open(str(src_p), framework="pt", device="cpu") as sf:
                all_keys = set(sf.keys())

                for b_idx in block_ids:
                    b_layers = by_block[b_idx]
                    for l in b_layers:
                        full_base = f"{key_prefix}{l.name}"
                        replaced_keys.update(
                            {f"{full_base}.weight", f"{full_base}.weight_scale", f"{full_base}.comfy_quant"}
                        )

                    if journal is not None and journal.is_block_done(b_idx):
                        tensors, layers_meta, brep = journal.load_block(b_idx)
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

                    target = _resolve_target_for_block(
                        b_idx,
                        n_blocks,
                        self.target_format,
                        w6_edge=self.w6_edge,
                        w6_tail=self.w6_tail,
                        group_size=self.group_size,
                        convrot_groupsize=self.convrot_groupsize,
                        damp=self.damp,
                        panel_size=self.panel_size,
                    )
                    b_stats = stats_provider(b_idx, b_layers) if stats_provider is not None else {}

                    layer_reports: list[dict[str, Any]] = []
                    collector = MemoryCollectingSink() if journal is not None else None
                    active_sink = collector if collector is not None else sink

                    for l in b_layers:
                        sp = self.solver.plan(l, target, self.budget)
                        full_base = f"{key_prefix}{l.name}"
                        w_cpu = _load_source_weight_float(sf, all_keys, full_base, self.convrot_groupsize)
                        l_stats = b_stats.get(l.name)
                        rep = self.solver.solve(w_cpu, l_stats, sp, active_sink)
                        layer_reports.append(rep.to_dict())
                        del w_cpu

                    brep = {
                        "block": b_idx,
                        "fmt": target.fmt,
                        "n_layers": len(b_layers),
                        "layers": layer_reports,
                        "mem_avail_gib": round(_mem_avail_gib(), 2),
                    }
                    if journal is not None and collector is not None:
                        journal.commit_block(b_idx, collector.payloads, brep)
                        for p in collector.payloads:
                            sink.emit(p)
                        del collector
                    block_reports.append({**brep, "resumed": False})
                    _cleanup_device()

                    if after_block_hook is not None:
                        after_block_hook(b_idx)

                # Copy all untouched tensors verbatim (including comfy_attention.config, norms, biases).
                for k in sorted(all_keys):
                    if k in replaced_keys:
                        continue
                    out_k = k[len(key_prefix) :] if (key_prefix and k.startswith(key_prefix)) else k
                    t_pass = sf.get_tensor(k)
                    writer.write(out_k, t_pass)
                    del t_pass

            base_meta = {k: v for k, v in orig_meta.items() if k != "_quantization_metadata"}
            out_meta = {
                **base_meta,
                "_quantization_metadata": json.dumps({"layers": sink.layers_meta}),
                "orbit_x2v_quant_solver": f"{self.solver.name}@{self.solver.version}",
            }
            fin = writer.finish(out_meta)
        except Exception:
            writer.abort()
            raise

        return {
            **fin,
            "solver": self.solver.name,
            "solver_version": self.solver.version,
            "target_format": self.target_format,
            "n_blocks": len(block_ids),
            "resumed_blocks": resumed_blocks,
            "n_quantized_layers": len(sink.layers_meta),
            "blocks": block_reports,
        }


def quantize_safetensors_rtn(
    src_path: Path | str,
    out_path: Path | str,
    *,
    target_format: str = "w4a8",
    max_vram_gib: float = 16.0,
    max_ram_gib: float = 30.0,
    w6_edge: int = 2,
    w6_tail: int = 10,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    panel_size: int = 128,
    work_dir: Path | str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Standalone zero-calibration streaming RTN quantization helper."""
    solver = get_solver("rtn")
    budget = MemoryBudget(max_vram_gib=max_vram_gib, max_ram_gib=max_ram_gib)
    q = StreamingBlockQuantizer(
        solver,
        budget,
        target_format=target_format,
        w6_edge=w6_edge,
        w6_tail=w6_tail,
        group_size=group_size,
        convrot_groupsize=convrot_groupsize,
        panel_size=panel_size,
    )
    return q.quantize(src_path, out_path, work_dir=work_dir, resume=resume)

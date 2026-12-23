"""Generic multi-family Hessian calibration bridge (LTX-2.5, Wan2.2, HunyuanVideo 1.5, MiniMax-H3).

Uses ``diffusion_model.get_submodule(layer.name)`` forward pre-hooks deduplicated by
``shared_input_group`` so zero family-specific block-call glue is required. Stores compact
``shared_groups_v1`` Hessian caches (reusing one tensor per shared input group) and
supports bounded chunked collection (``blocks_per_pass``) so large checkpoints calibrate
comfortably on 16-20 GiB VRAM + 32-128 GiB host RAM workstations.

All ``torch`` and ComfyUI imports are lazy inside functions.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import psutil

from ..quantize.contracts import HessianStats, LayerDescriptor, MemoryBudget, get_solver
from ..quantize.profiles import discover_model_layers
from ..quantize.streaming import (
    HessianAccumulator,
    StreamingBlockQuantizer,
    read_safetensors_header_cpu,
)
from ..quantize.writer import compute_source_content_id

HESSIAN_CACHE_SCHEMA = "shared_groups_v1"
HESSIAN_NORMALIZATION = "mean_token_outer_v1"
HESSIAN_CALIB_SEMANTICS = "comfy_calib_v2"
HESSIAN_CALIB_SEMANTICS_NVME = "nvme_tier3_v1"
_MAX_CUSTOM_SIGMAS_LEN = 4096


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def compute_calib_dir_id(calib_dir: Path | str) -> str:
    """Compute a deterministic content fingerprint over ``*.pt`` files in ``calib_dir``."""
    cd = Path(calib_dir)
    packs = sorted(cd.glob("*.pt"))
    if not packs:
        raise FileNotFoundError(f"No calibration .pt files found in {cd}")
    h = hashlib.sha256()
    for p in packs:
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:".encode("utf-8"))
        with open(p, "rb") as fh:
            head = fh.read(65536)
            h.update(head)
            if st.st_size > 131072:
                fh.seek(-65536, os.SEEK_END)
                h.update(fh.read(65536))
    return h.hexdigest()


def _cleanup_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def save_block_hessians(
    path: Path | str,
    group_stats: dict[str, HessianStats],
    layer_to_group: dict[str, str],
) -> Path:
    """Atomically write compact ``shared_groups_v1`` block Hessians to disk."""
    import torch

    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "_schema": HESSIAN_CACHE_SCHEMA,
        "normalization": HESSIAN_NORMALIZATION,
        "groups": {
            gid: {
                "matrix": st.matrix.detach().to(device="cpu", dtype=torch.float32).contiguous(),
                "n_tokens": int(st.n_tokens),
            }
            for gid, st in group_stats.items()
        },
        "layer_to_group": dict(layer_to_group),
    }
    tmp = out_p.with_name(f".{out_p.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, out_p)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return out_p


def load_block_hessians(
    path: Path | str,
    *,
    required_layers: list[str] | set[str] | None = None,
) -> dict[str, HessianStats]:
    """Load block Hessians from ``shared_groups_v1`` or legacy per-layer cache format.

    In ``shared_groups_v1``, layers sharing a ``shared_input_group`` reuse the exact same
    underlying ``torch.Tensor`` object. Unknown ``_schema`` values and missing required
    layers raise ``ValueError``.
    """
    import torch

    raw = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid Hessian cache payload in {path}: expected dict")

    if "_schema" in raw:
        schema = raw.get("_schema")
        if schema != HESSIAN_CACHE_SCHEMA:
            raise ValueError(
                f"Unsupported Hessian cache schema in {path}: {schema!r} != {HESSIAN_CACHE_SCHEMA!r}"
            )
        norm = str(raw.get("normalization", HESSIAN_NORMALIZATION))
        groups_raw = raw.get("groups") or {}
        l2g = raw.get("layer_to_group") or {}
        if not isinstance(groups_raw, dict) or not isinstance(l2g, dict):
            raise ValueError(f"Malformed shared_groups_v1 cache structure in {path}")
        group_objs: dict[str, HessianStats] = {
            gid: HessianStats(
                matrix=gdata["matrix"],
                n_tokens=int(gdata["n_tokens"]),
                basis="original",
                normalization=norm,
            )
            for gid, gdata in groups_raw.items()
        }
        out: dict[str, HessianStats] = {}
        for lname, gid in l2g.items():
            if gid not in group_objs:
                raise ValueError(f"Layer {lname!r} references missing group {gid!r} in {path}")
            out[lname] = group_objs[gid]
    else:
        # Legacy format: {layer_name: {"matrix": Tensor, "n_tokens": int}}
        out = {}
        for lname, entry in raw.items():
            if not isinstance(entry, dict) or "matrix" not in entry or "n_tokens" not in entry:
                raise ValueError(f"Malformed legacy Hessian entry {lname!r} in {path}")
            out[lname] = HessianStats(
                matrix=entry["matrix"],
                n_tokens=int(entry["n_tokens"]),
                basis="original",
                normalization=HESSIAN_NORMALIZATION,
            )

    if required_layers is not None:
        missing = sorted(set(required_layers) - set(out))
        if missing:
            raise ValueError(f"Hessian cache {path} missing required layers: {missing[:5]}")
    return out


def _dedup_block_groups(b_layers: list[LayerDescriptor]) -> tuple[dict[str, int], dict[str, str]]:
    group_k: dict[str, int] = {}
    layer_to_group: dict[str, str] = {}
    for ld in b_layers:
        gid = ld.shared_input_group or ld.name
        layer_to_group[ld.name] = gid
        if gid not in group_k:
            group_k[gid] = int(ld.in_features)
        elif group_k[gid] != int(ld.in_features):
            raise ValueError(
                f"Shared input group {gid!r} has mismatched in_features: "
                f"{group_k[gid]} vs {ld.in_features} ({ld.name})"
            )
    return group_k, layer_to_group


class _SequentialIneligibleError(RuntimeError):
    """Raised when a model's live block arguments cannot be replayed sequentially."""


def _atomic_save_pt(path: Path, payload: Any) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _is_compressed_timestep(obj: Any) -> bool:
    return (
        type(obj).__name__ == "CompressedTimestep"
        and hasattr(obj, "data")
        and hasattr(obj, "patches_per_frame")
    )


def _serialize_state_obj(obj: Any) -> Any:
    import torch

    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device="cpu").clone()
    if _is_compressed_timestep(obj):
        return {
            "__orbit_compressed_timestep__": True,
            "data": obj.data.detach().to(device="cpu").clone(),
            "patches_per_frame": int(obj.patches_per_frame),
        }
    if isinstance(obj, tuple):
        return {"__orbit_tuple__": True, "items": [_serialize_state_obj(x) for x in obj]}
    if isinstance(obj, list):
        return [_serialize_state_obj(x) for x in obj]
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, (str, int, float, bool)):
                raise _SequentialIneligibleError(
                    f"Unsupported non-primitive dict key type in block state: {type(k).__name__}"
                )
            out[k] = _serialize_state_obj(v)
        return out
    raise _SequentialIneligibleError(
        f"Unsupported non-serializable block argument type: {type(obj).__name__}"
    )


def _resolve_compressed_ts_cls(compressed_ts_cls: Any = None) -> Any:
    if compressed_ts_cls is not None:
        return compressed_ts_cls
    try:
        from comfy.ldm.lightricks.av_model import CompressedTimestep

        return CompressedTimestep
    except Exception as exc:
        raise _SequentialIneligibleError(
            f"CompressedTimestep class unavailable for deserialization: {exc}"
        ) from exc


def _deserialize_state_obj(obj: Any, device: Any, *, compressed_ts_cls: Any = None) -> Any:
    import torch

    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.to(device=device, non_blocking=False)
    if isinstance(obj, dict):
        if obj.get("__orbit_compressed_timestep__") is True and len(obj) == 3:
            cls = _resolve_compressed_ts_cls(compressed_ts_cls)
            data_t = obj["data"].to(device=device, non_blocking=False)
            return cls(data_t, int(obj["patches_per_frame"]), per_frame=True)
        if obj.get("__orbit_tuple__") is True and len(obj) == 2:
            return tuple(
                _deserialize_state_obj(x, device, compressed_ts_cls=compressed_ts_cls)
                for x in obj["items"]
            )
        return {
            k: _deserialize_state_obj(v, device, compressed_ts_cls=compressed_ts_cls)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [
            _deserialize_state_obj(x, device, compressed_ts_cls=compressed_ts_cls)
            for x in obj
        ]
    raise _SequentialIneligibleError(
        f"Unexpected serialized state object type: {type(obj).__name__}"
    )


def _filter_serializable_value(obj: Any) -> tuple[bool, Any]:
    import torch

    if obj is None or isinstance(obj, (bool, int, float, str)):
        return True, obj
    if isinstance(obj, torch.Tensor) or _is_compressed_timestep(obj):
        return True, obj
    if isinstance(obj, tuple):
        items = []
        for x in obj:
            ok, v = _filter_serializable_value(x)
            if not ok:
                return False, None
            items.append(v)
        return True, tuple(items)
    if isinstance(obj, list):
        items = []
        for x in obj:
            ok, v = _filter_serializable_value(x)
            if not ok:
                return False, None
            items.append(v)
        return True, items
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, (str, int, float, bool)):
                continue
            ok, fv = _filter_serializable_value(v)
            if ok:
                out[k] = fv
        return True, out
    return False, None


def _sanitize_transformer_options(opts: Any) -> dict[str, Any]:
    if opts is None:
        return {}
    if not isinstance(opts, dict):
        raise _SequentialIneligibleError(
            f"Unsupported transformer_options type: {type(opts).__name__}"
        )
    patches_replace = opts.get("patches_replace")
    if isinstance(patches_replace, dict) and patches_replace.get("dit"):
        raise _SequentialIneligibleError(
            "transformer_options['patches_replace']['dit'] is non-empty; falling back to multi-pass"
        )
    patches = opts.get("patches")
    if isinstance(patches, dict) and patches.get("double_block"):
        raise _SequentialIneligibleError(
            "transformer_options['patches']['double_block'] is non-empty; falling back to multi-pass"
        )
    if opts.get("stg_self_attn_blocks"):
        raise _SequentialIneligibleError(
            "transformer_options['stg_self_attn_blocks'] is non-empty; falling back to multi-pass"
        )
    _ok, cleaned = _filter_serializable_value(opts)
    return cleaned if isinstance(cleaned, dict) else {}


def _state_structure_sig(obj: Any) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return "tensor"
    if isinstance(obj, tuple) and obj and all(isinstance(x, torch.Tensor) for x in obj):
        return ("tuple", len(obj))
    if isinstance(obj, list) and obj and all(isinstance(x, torch.Tensor) for x in obj):
        return ("list", len(obj))
    return None


def _estimate_block_hess_bytes(b_layers: list[LayerDescriptor]) -> int:
    group_k, _ = _dedup_block_groups(b_layers)
    return sum(4 * k * k for k in group_k.values())


def _choose_blocks_per_pass(
    by_block: dict[int, list[LayerDescriptor]],
    block_ids: list[int],
    *,
    max_ram_gib: float,
    requested: int,
) -> int:
    if requested > 0:
        return min(int(requested), len(block_ids))
    max_blk_bytes = max((_estimate_block_hess_bytes(by_block[b]) for b in block_ids), default=0)
    if max_blk_bytes <= 0:
        return len(block_ids)
    live_avail = int(psutil.virtual_memory().available)
    ram_budget = min(live_avail, int(max_ram_gib * (1024**3)))
    usable = max(0, ram_budget - (4 << 30))  # reserve >= 4 GiB headroom
    bpp = usable // max_blk_bytes
    return max(1, min(len(block_ids), int(bpp)))


class GenericBlockHessianCollector:
    """Hook-based multi-family Hessian collector with shared-input deduplication."""

    def __init__(
        self,
        model: Any,
        by_block: dict[int, list[LayerDescriptor]],
        *,
        max_vram_gib: float = 16.0,
        max_ram_gib: float = 30.0,
        blocks_per_pass: int = 0,
        chunk_size: int = 4096,
        force_cpu_accum: bool = False,
        gpu_blocks_cap: int | None = None,
        vram_reserve_bytes: int | None = None,
    ) -> None:
        self.model = model
        self.by_block = by_block
        self.max_vram_gib = float(max_vram_gib)
        self.max_ram_gib = float(max_ram_gib)
        self.blocks_per_pass = int(blocks_per_pass)
        self.chunk_size = int(chunk_size)
        self.force_cpu_accum = bool(force_cpu_accum)
        self.gpu_blocks_cap = None if gpu_blocks_cap is None else max(0, int(gpu_blocks_cap))
        self.vram_reserve_bytes = None if vram_reserve_bytes is None else max(0, int(vram_reserve_bytes))

    def _assign_block_devices(self, chunk_blocks: list[int]) -> dict[int, str]:
        import torch

        block_bytes = {b: _estimate_block_hess_bytes(self.by_block[b]) for b in chunk_blocks}
        devs: dict[int, str] = {}
        if not self.force_cpu_accum and torch.cuda.is_available() and self.max_vram_gib >= 0.25:
            free_vram, _ = torch.cuda.mem_get_info()
            reserve = self.vram_reserve_bytes if self.vram_reserve_bytes is not None else (1536 << 20)
            gpu_budget = max(0, min(int(self.max_vram_gib * (1024**3)), int(free_vram)) - int(reserve))
            used_gpu = 0
            n_gpu = 0
            for b_idx in chunk_blocks:
                bb = block_bytes[b_idx]
                cap_ok = (self.gpu_blocks_cap is None) or (n_gpu < self.gpu_blocks_cap)
                if cap_ok and used_gpu + bb <= gpu_budget:
                    devs[b_idx] = "cuda"
                    used_gpu += bb
                    n_gpu += 1
        cpu_bytes = 0
        for b_idx in chunk_blocks:
            if b_idx not in devs:
                devs[b_idx] = "cpu"
                cpu_bytes += block_bytes[b_idx]
        if cpu_bytes > 0:
            avail_ram = int(psutil.virtual_memory().available)
            eff_ram_cap = min(avail_ram, int(self.max_ram_gib * (1024**3)))
            need_ram = cpu_bytes + (1024 << 20)
            if eff_ram_cap < need_ram:
                raise MemoryError(
                    f"Insufficient memory for CPU Hessian accumulator chunk: need {need_ram / (1024**3):.2f} GiB, "
                    f"effective host RAM budget {eff_ram_cap / (1024**3):.2f} GiB "
                    f"(live_avail={avail_ram / (1024**3):.2f} GiB, max_ram_gib={self.max_ram_gib:.2f})"
                )
        return devs

    def collect_chunks(
        self,
        forward_fn: Callable[[], None],
        hessian_cache_dir: Path | str,
        *,
        block_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """Collect missing blocks' Hessians in memory-bounded passes and save compactly."""
        import torch

        hess_dir = Path(hessian_cache_dir)
        hess_dir.mkdir(parents=True, exist_ok=True)
        ordered_blocks = list(block_ids) if block_ids is not None else sorted(self.by_block)
        missing = [b for b in ordered_blocks if not (hess_dir / f"block_{b:02d}_hess.pt").is_file()]
        hits = len(ordered_blocks) - len(missing)
        if not missing:
            return {
                "strategy": "multipass",
                "hits": hits,
                "misses": 0,
                "passes": 0,
                "blocks_per_pass": 0,
                "gpu_blocks_total": 0,
                "ram_blocks_total": 0,
            }

        bpp = _choose_blocks_per_pass(
            self.by_block,
            missing,
            max_ram_gib=self.max_ram_gib,
            requested=self.blocks_per_pass,
        )
        t0 = time.perf_counter()
        n_passes = 0
        gpu_blocks_total = 0
        ram_blocks_total = 0
        for i in range(0, len(missing), bpp):
            chunk_blocks = missing[i : i + bpp]
            block_devs = self._assign_block_devices(chunk_blocks)

            accums: dict[tuple[int, str], HessianAccumulator] = {}
            l2g_by_block: dict[int, dict[str, str]] = {}
            hooks: list[Any] = []
            try:
                for b_idx in chunk_blocks:
                    b_layers = self.by_block[b_idx]
                    group_k, l2g = _dedup_block_groups(b_layers)
                    l2g_by_block[b_idx] = l2g
                    seen_gid_order: list[tuple[str, str]] = []
                    seen_gid: set[str] = set()
                    for ld in b_layers:
                        gid = l2g[ld.name]
                        if gid not in seen_gid:
                            seen_gid.add(gid)
                            seen_gid_order.append((gid, ld.name))

                    dev_choice = block_devs[b_idx]
                    b_accums: dict[str, HessianAccumulator] = {}
                    try:
                        for gid, _lname in seen_gid_order:
                            b_accums[gid] = HessianAccumulator(
                                group_k[gid],
                                device=dev_choice,
                                chunk_size=self.chunk_size,
                                allow_gpu_gram=(self.max_vram_gib >= 0.25),
                            )
                    except torch.cuda.OutOfMemoryError:
                        b_accums.clear()
                        _cleanup_cuda()
                        if dev_choice != "cuda":
                            raise
                        need_cpu = _estimate_block_hess_bytes(b_layers) + (1024 << 20)
                        avail_ram = int(psutil.virtual_memory().available)
                        eff_ram_cap = min(avail_ram, int(self.max_ram_gib * (1024**3)))
                        if eff_ram_cap < need_cpu:
                            raise MemoryError(
                                f"CUDA OOM allocating Hessian for block {b_idx} and insufficient CPU RAM fallback: "
                                f"need {need_cpu / (1024**3):.2f} GiB, budget {eff_ram_cap / (1024**3):.2f} GiB"
                            )
                        dev_choice = "cpu"
                        block_devs[b_idx] = "cpu"
                        for gid, _lname in seen_gid_order:
                            b_accums[gid] = HessianAccumulator(
                                group_k[gid],
                                device="cpu",
                                chunk_size=self.chunk_size,
                                allow_gpu_gram=(self.max_vram_gib >= 0.25),
                            )

                    if dev_choice == "cuda":
                        gpu_blocks_total += 1
                    else:
                        ram_blocks_total += 1

                    for gid, lname in seen_gid_order:
                        acc = b_accums[gid]
                        accums[(b_idx, gid)] = acc
                        mod = self.model.get_submodule(lname)

                        def _make_hook(a: HessianAccumulator):
                            def _pre(_m: Any, inp: tuple[Any, ...]) -> None:
                                if inp and isinstance(inp[0], torch.Tensor):
                                    a.update(inp[0])

                            return _pre

                        hooks.append(mod.register_forward_pre_hook(_make_hook(acc)))

                with torch.inference_mode():
                    forward_fn()
            finally:
                for h in hooks:
                    h.remove()

            n_passes += 1
            for b_idx in chunk_blocks:
                l2g = l2g_by_block[b_idx]
                g_stats: dict[str, HessianStats] = {}
                for gid in sorted(set(l2g.values())):
                    g_stats[gid] = accums.pop((b_idx, gid)).finalize(to_cpu=True, basis="original")
                save_block_hessians(hess_dir / f"block_{b_idx:02d}_hess.pt", g_stats, l2g)
                del g_stats
            accums.clear()
            _cleanup_cuda()

        return {
            "strategy": "multipass",
            "hits": hits,
            "misses": len(missing),
            "passes": n_passes,
            "blocks_per_pass": bpp,
            "gpu_blocks_total": gpu_blocks_total,
            "ram_blocks_total": ram_blocks_total,
            "collect_s": round(time.perf_counter() - t0, 3),
        }


def _validate_or_init_manifest(
    hess_dir: Path,
    block_ids: list[int],
    expected_manifest: dict[str, Any],
) -> dict[str, Any]:
    hess_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = hess_dir / "manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for k in ("source_content_id", "family", "steps_per_scene", "normalization", "calib_semantics"):
            if k in ("family", "calib_semantics") and k not in existing:
                # Allow reading legacy H3 manifests without family; reject mismatched/missing calib_semantics for non-H3.
                if k == "family":
                    continue
                if existing.get("family") in (None, "h3", "minimax_h3"):
                    continue
            if existing.get(k) != expected_manifest.get(k):
                raise ValueError(
                    f"Hessian cache manifest mismatch in {hess_dir}: "
                    f"{k}={existing.get(k)!r} != expected {expected_manifest.get(k)!r}"
                )
        if expected_manifest.get("calib_content_id") is not None:
            if existing.get("calib_content_id") != expected_manifest.get("calib_content_id"):
                raise ValueError(
                    f"Hessian cache manifest mismatch in {hess_dir}: "
                    f"calib_content_id={existing.get('calib_content_id')!r} != "
                    f"expected {expected_manifest.get('calib_content_id')!r}"
                )
        return existing
    if any(hess_dir.glob("block_*_hess.pt")):
        raise ValueError(
            f"Hessian cache directory {hess_dir} contains unverified block_*_hess.pt files without manifest.json"
        )
    _atomic_write_json(manifest_path, expected_manifest)
    return dict(expected_manifest)


def _run_nvme_sequential_replay(
    *,
    mp: Any,
    dm: Any,
    nvme_index: Any,
    by_block: dict[int, list[LayerDescriptor]],
    block_ids: list[int],
    missing_blocks: list[int],
    hess_dir: Path,
    forward_fn: Callable[[], None],
    exec_dev: Any,
    prefetch_n: int,
    max_vram_gib: float,
    max_ram_gib: float,
    stage1_pinned_vram_bytes: int,
    stage1_pinned_ram_bytes: int = 0,
    compressed_ts_cls: Any = None,
) -> dict[str, Any]:
    """Single-pass NVMe Tier-3 sequential block replay: capture at start_b, replay start_b..end_b."""
    import torch
    from .nvme_calibration import (
        BoundedStateStore,
        NVMeBlockStreamer,
        calibration_patcher_context,
        preflight_hessian_cache_disk,
    )

    t0 = time.perf_counter()
    missing_set = set(missing_blocks)
    hits = len(block_ids) - len(missing_blocks)
    if not missing_blocks:
        return {
            "strategy": "sequential",
            "hits": hits,
            "misses": 0,
            "passes": 0,
            "n_samples": 0,
            "capture_s": 0.0,
            "replay_s": 0.0,
            "collect_s": 0.0,
            "stage1_pinned_blocks": 0,
            "stage1_pinned_gib": 0.0,
            "stage1_ram_cached_blocks": 0,
            "stage1_ram_cached_gib": 0.0,
            "stage2_gpu_hess_blocks": 0,
            "stage2_ram_hess_blocks": 0,
        }

    start_b = min(missing_blocks)
    end_b = max(missing_blocks)
    preflight_hessian_cache_disk(hess_dir, 1 << 30)

    n_samples = 0
    input_sig: list[Any] = []
    stage1_stats: dict[str, Any] = {}
    stage2_gpu_blocks = 0
    stage2_ram_blocks = 0

    with BoundedStateStore(
        hess_dir,
        max_ram_gib=max_ram_gib,
        weights_only=True,
        prefix=".orbit_seq_states_",
    ) as state_store:
        # Stage 1: run forward_fn once with Tier-1 VRAM + Tier-2 Host-RAM block caching.
        tc0 = time.perf_counter()
        stage1_streamer = NVMeBlockStreamer(
            dm,
            nvme_index,
            device=exec_dev,
            prefetch=prefetch_n,
            pinned_vram_bytes=stage1_pinned_vram_bytes,
            pinned_ram_bytes=stage1_pinned_ram_bytes,
        )
        start_mod = dm.get_submodule(nvme_index.block_module_paths[start_b])
        cap_err: list[BaseException] = []

        def _cap_pre(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            nonlocal n_samples
            if cap_err:
                return
            try:
                if len(args) >= 1:
                    state_target = ("pos", 0)
                    state_val = args[0]
                    rest_args = args[1:]
                    kw_copy = dict(kwargs)
                elif "x" in kwargs:
                    state_target = ("kw", "x")
                    state_val = kwargs["x"]
                    rest_args = args
                    kw_copy = {k: v for k, v in kwargs.items() if k != "x"}
                else:
                    raise _SequentialIneligibleError(
                        f"Block {start_b} forward received neither positional arg[0] nor keyword 'x'"
                    )

                sig = _state_structure_sig(state_val)
                if sig is None:
                    raise _SequentialIneligibleError(
                        f"Block {start_b} input state has unsupported structure: {type(state_val).__name__}"
                    )
                if not input_sig:
                    input_sig.append(sig)

                if "transformer_options" in kw_copy:
                    kw_copy["transformer_options"] = _sanitize_transformer_options(
                        kw_copy["transformer_options"]
                    )

                ser_state = _serialize_state_obj(state_val)
                ser_static = (
                    _serialize_state_obj(rest_args),
                    _serialize_state_obj(kw_copy),
                    state_target,
                )
                state_store.put(f"sample_{n_samples:04d}_state", ser_state)
                state_store.put(f"sample_{n_samples:04d}_static", ser_static)
                n_samples += 1
            except _SequentialIneligibleError as exc:
                cap_err.append(exc)
                raise

        post_checked = False

        def _cap_post(_mod: Any, _args: tuple[Any, ...], out: Any) -> None:
            nonlocal post_checked
            if post_checked or cap_err:
                return
            post_checked = True
            if input_sig:
                out_sig = _state_structure_sig(out)
                if out_sig != input_sig[0]:
                    err = _SequentialIneligibleError(
                        f"Block {start_b} output state signature {out_sig!r} != input signature {input_sig[0]!r}"
                    )
                    cap_err.append(err)
                    raise err

        pre_h = start_mod.register_forward_pre_hook(_cap_pre, with_kwargs=True)
        post_h = start_mod.register_forward_hook(_cap_post)
        try:
            with calibration_patcher_context(mp, stage1_streamer, device=exec_dev):
                with torch.inference_mode():
                    forward_fn()
            stage1_stats = stage1_streamer.stats()
        finally:
            pre_h.remove()
            post_h.remove()
            stage1_streamer.close()
            _cleanup_cuda()

        if cap_err:
            raise cap_err[0]
        if n_samples == 0:
            raise _SequentialIneligibleError(
                f"No input samples captured at block {start_b} for sequential replay"
            )
        capture_s = time.perf_counter() - tc0

        # Stage 2: replay each block start_b..end_b exactly once synchronously.
        tr0 = time.perf_counter()
        replay_streamer = NVMeBlockStreamer(
            dm,
            nvme_index,
            device=exec_dev,
            prefetch=0,
            pinned_vram_bytes=0,
            pinned_ram_bytes=0,
        )
        try:
            for b_idx in range(start_b, end_b + 1):
                replay_streamer.load_block_sync(b_idx)
                blk_mod = dm.get_submodule(nvme_index.block_module_paths[b_idx])
                hooks: list[Any] = []
                b_accums: dict[str, HessianAccumulator] = {}
                l2g: dict[str, str] = {}
                try:
                    if b_idx in missing_set:
                        b_layers = by_block[b_idx]
                        group_k, l2g = _dedup_block_groups(b_layers)
                        blk_hess_bytes = _estimate_block_hess_bytes(b_layers)
                        dev_choice = "cpu"
                        if exec_dev.type == "cuda" and torch.cuda.is_available() and float(max_vram_gib) >= 0.25:
                            free_vram, _ = torch.cuda.mem_get_info(exec_dev)
                            eff_vram = min(int(free_vram), int(float(max_vram_gib) * (1024**3)))
                            if blk_hess_bytes + (1536 << 20) <= eff_vram:
                                dev_choice = "cuda"

                        seen_gid_order: list[tuple[str, str]] = []
                        seen_gid: set[str] = set()
                        for ld in b_layers:
                            gid = l2g[ld.name]
                            if gid not in seen_gid:
                                seen_gid.add(gid)
                                seen_gid_order.append((gid, ld.name))

                        try:
                            for gid, _lname in seen_gid_order:
                                b_accums[gid] = HessianAccumulator(
                                    group_k[gid],
                                    device=dev_choice,
                                    allow_gpu_gram=(float(max_vram_gib) >= 0.25),
                                )
                        except torch.cuda.OutOfMemoryError:
                            b_accums.clear()
                            _cleanup_cuda()
                            if dev_choice != "cuda":
                                raise
                            dev_choice = "cpu"
                            for gid, _lname in seen_gid_order:
                                b_accums[gid] = HessianAccumulator(
                                    group_k[gid],
                                    device="cpu",
                                    allow_gpu_gram=(float(max_vram_gib) >= 0.25),
                                )

                        if dev_choice == "cuda":
                            stage2_gpu_blocks += 1
                        else:
                            stage2_ram_blocks += 1

                        for gid, lname in seen_gid_order:
                            acc = b_accums[gid]
                            mod = dm.get_submodule(lname)

                            def _make_hook(a: HessianAccumulator):
                                def _pre(_m: Any, inp: tuple[Any, ...]) -> None:
                                    if inp and isinstance(inp[0], torch.Tensor):
                                        a.update(inp[0])

                                return _pre

                            hooks.append(mod.register_forward_pre_hook(_make_hook(acc)))

                    with torch.inference_mode():
                        for k in range(n_samples):
                            st_key = f"sample_{k:04d}_state"
                            sf_key = f"sample_{k:04d}_static"
                            raw_state = state_store.get(st_key)
                            raw_args, raw_kwargs, state_target = state_store.get(sf_key)
                            state_val = _deserialize_state_obj(
                                raw_state, exec_dev, compressed_ts_cls=compressed_ts_cls
                            )
                            static_args = _deserialize_state_obj(
                                raw_args, exec_dev, compressed_ts_cls=compressed_ts_cls
                            )
                            static_kwargs = _deserialize_state_obj(
                                raw_kwargs, exec_dev, compressed_ts_cls=compressed_ts_cls
                            )
                            if (
                                isinstance(static_kwargs.get("transformer_options"), dict)
                                and "block_index" in static_kwargs["transformer_options"]
                            ):
                                static_kwargs["transformer_options"]["block_index"] = b_idx
                            if state_target == ("pos", 0):
                                out = blk_mod(state_val, *static_args, **static_kwargs)
                            else:
                                out = blk_mod(*static_args, x=state_val, **static_kwargs)
                            if b_idx < end_b:
                                state_store.put(st_key, _serialize_state_obj(out))
                            del raw_state, raw_args, raw_kwargs, state_val, static_args, static_kwargs, out
                finally:
                    for h in hooks:
                        h.remove()

                if b_idx in missing_set:
                    g_stats = {
                        gid: b_accums[gid].finalize(to_cpu=True, basis="original")
                        for gid in sorted(b_accums)
                    }
                    save_block_hessians(hess_dir / f"block_{b_idx:02d}_hess.pt", g_stats, l2g)
                    del g_stats
                b_accums.clear()
                replay_streamer.release_block_sync(b_idx)
                _cleanup_cuda()

            stage2_stats = replay_streamer.stats()
        finally:
            replay_streamer.close()
        replay_s = time.perf_counter() - tr0
        state_store_stats = state_store.stats()

    comb_bytes = int(stage1_stats.get("streamed_bytes", 0)) + int(stage2_stats.get("streamed_bytes", 0))
    comb_io_s = float(stage1_stats.get("io_s", 0.0)) + float(stage2_stats.get("io_s", 0.0))
    comb_loads = int(stage1_stats.get("n_block_loads", 0)) + int(stage2_stats.get("n_block_loads", 0))
    return {
        "strategy": "sequential",
        "hits": hits,
        "misses": len(missing_blocks),
        "passes": 1,
        "n_samples": n_samples,
        "capture_s": round(capture_s, 3),
        "replay_s": round(replay_s, 3),
        "collect_s": round(time.perf_counter() - t0, 3),
        "stage1_pinned_blocks": int(stage1_stats.get("pinned_blocks", 0)),
        "stage1_pinned_gib": float(stage1_stats.get("pinned_gib", 0.0)),
        "stage1_ram_cached_blocks": int(stage1_stats.get("ram_cached_blocks", 0)),
        "stage1_ram_cached_gib": float(stage1_stats.get("ram_cached_gib", 0.0)),
        "stage2_gpu_hess_blocks": int(stage2_gpu_blocks),
        "stage2_ram_hess_blocks": int(stage2_ram_blocks),
        "state_store": state_store_stats,
        "nvme_stream": {
            "streamed_bytes": comb_bytes,
            "streamed_gib": round(comb_bytes / (1024**3), 3),
            "io_s": round(comb_io_s, 3),
            "n_block_loads": comb_loads,
            "prefetch": int(prefetch_n),
            "pinned_blocks": int(stage1_stats.get("pinned_blocks", 0)),
            "pinned_bytes": int(stage1_stats.get("pinned_bytes", 0)),
            "pinned_gib": float(stage1_stats.get("pinned_gib", 0.0)),
            "ram_cached_blocks": int(stage1_stats.get("ram_cached_blocks", 0)),
            "ram_cached_bytes": int(stage1_stats.get("ram_cached_bytes", 0)),
            "ram_cached_gib": float(stage1_stats.get("ram_cached_gib", 0.0)),
        },
    }


def _run_comfy_calibration_forwards(
    src_path: Path,
    calib_dir: Path,
    *,
    by_block: dict[int, list[LayerDescriptor]],
    block_ids: list[int],
    hess_dir: Path,
    steps_per_scene: int,
    blocks_per_pass: int,
    max_vram_gib: float,
    max_ram_gib: float,
    calibration_loading: str = "comfy",
    calibration_prefetch: int = 0,
    calibration_strategy: str = "auto",
) -> dict[str, Any]:
    import torch
    import comfy.model_management as mm
    import comfy.samplers as comfy_samplers
    import comfy.sd
    from comfy_extras.nodes_custom_sampler import CFGGuider, BasicGuider, KSamplerSelect, RandomNoise, SamplerCustomAdvanced

    cal_log = logging.getLogger(__name__)
    load_mode = str(calibration_loading).strip().lower()
    if load_mode not in ("comfy", "nvme"):
        raise ValueError(f"Unsupported calibration_loading={calibration_loading!r}; expected 'comfy' or 'nvme'")
    strategy_mode = str(calibration_strategy).strip().lower()
    if strategy_mode not in ("auto", "multipass", "sequential"):
        raise ValueError(
            f"Unsupported calibration_strategy={calibration_strategy!r}; expected 'auto', 'multipass', or 'sequential'"
        )
    if strategy_mode == "sequential" and load_mode != "nvme":
        raise ValueError("--calibration-strategy=sequential requires --calibration-loading nvme")
    prefetch_n = max(0, min(1, int(calibration_prefetch)))

    packs = sorted(calib_dir.glob("*.pt"))
    if not packs:
        raise FileNotFoundError(f"No calibration .pt files found in {calib_dir}")

    mp = None
    nvme_reader = None
    nvme_streamer = None
    nvme_index = None
    exec_dev = None
    storage_info: dict[str, Any] | None = None
    missing_blocks: list[int] = [b for b in block_ids if not (hess_dir / f"block_{b:02d}_hess.pt").is_file()]
    try:
        if load_mode == "nvme":
            from .nvme_calibration import (
                NVMeBlockStreamer,
                build_nvme_calibration_model,
                calibration_patcher_context,
                detect_calibration_storage,
                is_sequential_replay_eligible,
                plan_tier3_calibration_budget,
                preflight_hessian_cache_disk,
            )

            if missing_blocks:
                est_cache_bytes = sum(_estimate_block_hess_bytes(by_block[b]) for b in missing_blocks)
                preflight_hessian_cache_disk(hess_dir, est_cache_bytes)

            exec_dev = (
                torch.device("cuda", torch.cuda.current_device())
                if (max_vram_gib >= 0.25 and torch.cuda.is_available())
                else torch.device("cpu")
            )
            storage_info = detect_calibration_storage(src_path)
            mp, nvme_reader, nvme_index = build_nvme_calibration_model(
                src_path,
                device=exec_dev,
                max_ram_gib=max_ram_gib,
                max_vram_gib=max_vram_gib,
                prefetch=prefetch_n,
            )
            dm = mp.model.diffusion_model
        else:
            mp = comfy.sd.load_diffusion_model(str(src_path))
            dm = getattr(getattr(mp, "model", None), "diffusion_model", None)
            if dm is None:
                raise RuntimeError(f"Loaded ComfyUI model from {src_path} has no .model.diffusion_model")

        sigmas_full = comfy_samplers.calculate_sigmas(
            mp.get_model_object("model_sampling"), "simple", max(steps_per_scene, 20)
        )
        # Keep the requested leading denoising steps (including terminal sigma for Euler).
        n_steps = max(1, min(int(steps_per_scene), sigmas_full.numel() - 1))
        sigmas = sigmas_full[: n_steps + 1]
        sampler = KSamplerSelect.execute("euler")[0]

        def _forward_all() -> None:
            for idx, pack_p in enumerate(packs):
                pack = torch.load(pack_p, map_location="cpu", weights_only=True)
                if not isinstance(pack, dict):
                    raise ValueError(f"Calibration pack {pack_p} must be a dict")
                if "latent" in pack:
                    latent = pack["latent"]
                elif "video_latent" in pack and "audio_latent" in pack:
                    av_concat = str(pack.get("av_concat", "ltxv")).strip().lower()
                    if av_concat != "ltxv":
                        raise ValueError(
                            f"Unsupported av_concat={av_concat!r} in calibration pack {pack_p}"
                        )
                    from comfy_extras.nodes_lt import LTXVConcatAVLatent

                    latent = LTXVConcatAVLatent.execute(
                        video_latent=pack["video_latent"],
                        audio_latent=pack["audio_latent"],
                    )[0]
                elif pack.get("av_concat") == "ltxv":
                    raise ValueError(
                        f"Calibration pack {pack_p} with av_concat='ltxv' must contain "
                        "'video_latent' and 'audio_latent'"
                    )
                else:
                    raise ValueError(
                        f"Calibration pack {pack_p} must contain 'latent' or "
                        "('video_latent', 'audio_latent')"
                    )

                if "positive" in pack and "negative" in pack:
                    cfg_val = float(pack.get("cfg", 3.5))
                    if cfg_val != 1.0:
                        guider = CFGGuider.execute(mp, pack["positive"], pack["negative"], cfg_val)[0]
                    else:
                        guider = BasicGuider.execute(mp, pack["positive"])[0]
                elif "cond" in pack:
                    guider = BasicGuider.execute(mp, pack["cond"])[0]
                elif "positive" in pack:
                    guider = BasicGuider.execute(mp, pack["positive"])[0]
                else:
                    raise ValueError(
                        f"Calibration pack {pack_p} must contain either ('positive','negative') or 'cond'"
                    )

                cur_sigmas = sigmas
                if pack.get("sigmas") is not None:
                    raw_sigmas = pack["sigmas"]
                    if not isinstance(raw_sigmas, torch.Tensor) or raw_sigmas.ndim != 1:
                        raise ValueError(
                            f"Calibration pack {pack_p} 'sigmas' must be a 1D Tensor with length >= 2"
                        )
                    n_raw = int(raw_sigmas.numel())
                    if n_raw < 2 or n_raw > _MAX_CUSTOM_SIGMAS_LEN:
                        raise ValueError(
                            f"Calibration pack {pack_p} 'sigmas' length {n_raw} out of bounds [2, {_MAX_CUSTOM_SIGMAS_LEN}]"
                        )
                    n_s = max(1, min(int(steps_per_scene), n_raw - 1))
                    if bool(pack.get("stride_sigmas", False)) and n_s < n_raw - 1:
                        idxs = torch.linspace(0, n_raw - 1, steps=n_s + 1).round().to(torch.long)
                        selected = raw_sigmas.index_select(0, idxs.to(device=raw_sigmas.device))
                    else:
                        selected = raw_sigmas[: n_s + 1]
                    cur_sigmas = selected.to(dtype=torch.float32, device="cpu")
                    if (
                        not bool(torch.isfinite(cur_sigmas).all().item())
                        or bool((cur_sigmas < 0.0).any().item())
                        or bool((cur_sigmas[:-1] <= 0.0).any().item())
                        or bool((cur_sigmas[1:] > cur_sigmas[:-1]).any().item())
                        or float(cur_sigmas[0].item()) <= float(cur_sigmas[-1].item())
                    ):
                        raise ValueError(
                            f"Calibration pack {pack_p} has invalid 'sigmas' schedule: "
                            f"{cur_sigmas.tolist()[:10]}"
                        )

                seed = int(pack.get("seed", 4200 + idx))
                _ = SamplerCustomAdvanced.execute(
                    RandomNoise.execute(seed)[0],
                    guider,
                    sampler,
                    cur_sigmas,
                    latent,
                )[0]
                del pack, guider, latent

        if load_mode == "nvme" and nvme_index is not None and exec_dev is not None:
            free_vram = int(torch.cuda.mem_get_info(exec_dev)[0]) if exec_dev.type == "cuda" else 0
            plan_blocks = missing_blocks or block_ids
            mp_budget = plan_tier3_calibration_budget(
                by_block,
                plan_blocks,
                max_ram_gib=max_ram_gib,
                max_vram_gib=max_vram_gib,
                free_vram_bytes=free_vram,
                resident_bytes=nvme_index.resident_bytes,
                max_block_bytes=nvme_index.max_block_bytes,
                prefetch=prefetch_n,
                requested=blocks_per_pass,
                estimate_block_hess_bytes_fn=_estimate_block_hess_bytes,
                sequential_capture=False,
            )
            seq_ok, seq_reason = is_sequential_replay_eligible(nvme_index)
            if strategy_mode == "sequential":
                if not seq_ok:
                    raise ValueError(
                        f"--calibration-strategy=sequential is not supported for this checkpoint: {seq_reason}"
                    )
                seq_plan = plan_tier3_calibration_budget(
                    by_block,
                    plan_blocks,
                    max_ram_gib=max_ram_gib,
                    max_vram_gib=max_vram_gib,
                    free_vram_bytes=free_vram,
                    resident_bytes=nvme_index.resident_bytes,
                    max_block_bytes=nvme_index.max_block_bytes,
                    prefetch=prefetch_n,
                    requested=0,
                    estimate_block_hess_bytes_fn=_estimate_block_hess_bytes,
                    sequential_capture=True,
                )
                est_hess_gib = (
                    sum(_estimate_block_hess_bytes(by_block[b]) for b in missing_blocks) / (1024**3)
                )
                cal_log.info(
                    "Tiered calibration (sequential): VRAM pin=%.2f GiB, Host-RAM cache=%.2f GiB, "
                    "est Hessian cache write=%.2f GiB (streaming reads do not consume SSD TBW; reuse --hessian-cache-dir).",
                    seq_plan["pinned_vram_bytes"] / (1024**3),
                    seq_plan["pinned_ram_bytes"] / (1024**3),
                    est_hess_gib,
                )
                rep = _run_nvme_sequential_replay(
                    mp=mp,
                    dm=dm,
                    nvme_index=nvme_index,
                    by_block=by_block,
                    block_ids=block_ids,
                    missing_blocks=missing_blocks,
                    hess_dir=hess_dir,
                    forward_fn=_forward_all,
                    exec_dev=exec_dev,
                    prefetch_n=prefetch_n,
                    max_vram_gib=max_vram_gib,
                    max_ram_gib=max_ram_gib,
                    stage1_pinned_vram_bytes=seq_plan["pinned_vram_bytes"],
                    stage1_pinned_ram_bytes=seq_plan["pinned_ram_bytes"],
                )
                rep["calibration_loading"] = "nvme"
                rep["calibration_prefetch"] = prefetch_n
                rep["storage"] = storage_info
                rep["budget_plan"] = seq_plan
                return rep

            if (
                strategy_mode == "auto"
                and seq_ok
                and int(blocks_per_pass) == 0
                and int(mp_budget["projected_passes"]) > 1
            ):
                seq_plan = plan_tier3_calibration_budget(
                    by_block,
                    plan_blocks,
                    max_ram_gib=max_ram_gib,
                    max_vram_gib=max_vram_gib,
                    free_vram_bytes=free_vram,
                    resident_bytes=nvme_index.resident_bytes,
                    max_block_bytes=nvme_index.max_block_bytes,
                    prefetch=prefetch_n,
                    requested=0,
                    estimate_block_hess_bytes_fn=_estimate_block_hess_bytes,
                    sequential_capture=True,
                )
                try:
                    est_hess_gib = (
                        sum(_estimate_block_hess_bytes(by_block[b]) for b in missing_blocks) / (1024**3)
                    )
                    cal_log.info(
                        "Tiered calibration (auto->sequential): VRAM pin=%.2f GiB, Host-RAM cache=%.2f GiB, "
                        "est Hessian cache write=%.2f GiB (streaming reads do not consume SSD TBW; reuse --hessian-cache-dir).",
                        seq_plan["pinned_vram_bytes"] / (1024**3),
                        seq_plan["pinned_ram_bytes"] / (1024**3),
                        est_hess_gib,
                    )
                    rep = _run_nvme_sequential_replay(
                        mp=mp,
                        dm=dm,
                        nvme_index=nvme_index,
                        by_block=by_block,
                        block_ids=block_ids,
                        missing_blocks=missing_blocks,
                        hess_dir=hess_dir,
                        forward_fn=_forward_all,
                        exec_dev=exec_dev,
                        prefetch_n=prefetch_n,
                        max_vram_gib=max_vram_gib,
                        max_ram_gib=max_ram_gib,
                        stage1_pinned_vram_bytes=seq_plan["pinned_vram_bytes"],
                        stage1_pinned_ram_bytes=seq_plan["pinned_ram_bytes"],
                    )
                    rep["calibration_loading"] = "nvme"
                    rep["calibration_prefetch"] = prefetch_n
                    rep["storage"] = storage_info
                    rep["budget_plan"] = seq_plan
                    return rep
                except _SequentialIneligibleError as exc:
                    cal_log.warning(
                        "Sequential replay ineligible (%s); falling back to hybrid VRAM+RAM multi-pass calibration.",
                        exc,
                    )

            n_passes_est = int(mp_budget["projected_passes"])
            proj_read_gib = (
                (nvme_index.total_block_bytes / (1024**3))
                * len(packs)
                * max(1, int(steps_per_scene))
                * n_passes_est
            )
            if storage_info is not None and not storage_info.get("is_nvme_or_tmpfs"):
                cal_log.warning(
                    "NVMe Tier-3 calibration on non-NVMe storage (transport=%s, kind=%s): "
                    "projected block read volume ~%.1f GiB across %d passes; SATA/HDD can be very slow.",
                    storage_info.get("transport"),
                    storage_info.get("storage_kind"),
                    proj_read_gib,
                    n_passes_est,
                )
            est_hess_gib = (
                sum(_estimate_block_hess_bytes(by_block[b]) for b in missing_blocks) / (1024**3)
            )
            cal_log.info(
                "Tiered calibration (multipass): passes=%d (gpu_bpp=%d, ram_bpp=%d), "
                "VRAM pin=%.2f GiB, Host-RAM cache=%.2f GiB, est Hessian cache write=%.2f GiB "
                "(streaming reads do not consume SSD TBW; reuse --hessian-cache-dir).",
                n_passes_est,
                int(mp_budget["gpu_bpp"]),
                int(mp_budget["ram_bpp_used"]),
                mp_budget["pinned_vram_bytes"] / (1024**3),
                mp_budget["pinned_ram_bytes"] / (1024**3),
                est_hess_gib,
            )
            nvme_streamer = NVMeBlockStreamer(
                dm,
                nvme_index,
                device=exec_dev,
                prefetch=prefetch_n,
                pinned_vram_bytes=mp_budget["pinned_vram_bytes"],
                pinned_ram_bytes=mp_budget["pinned_ram_bytes"],
            )
            collector = GenericBlockHessianCollector(
                dm,
                by_block,
                max_vram_gib=max_vram_gib,
                max_ram_gib=max_ram_gib,
                blocks_per_pass=int(mp_budget["total_bpp"]),
                force_cpu_accum=False,
                gpu_blocks_cap=int(mp_budget["gpu_bpp"]),
                vram_reserve_bytes=int(mp_budget["vram_reserve_bytes"]),
            )
            with calibration_patcher_context(mp, nvme_streamer, device=nvme_streamer.device):
                rep = collector.collect_chunks(_forward_all, hess_dir, block_ids=block_ids)
            rep["calibration_loading"] = "nvme"
            rep["calibration_prefetch"] = prefetch_n
            rep["storage"] = storage_info
            rep["budget_plan"] = mp_budget
            rep["nvme_stream"] = nvme_streamer.stats()
            return rep

        collector = GenericBlockHessianCollector(
            dm,
            by_block,
            max_vram_gib=max_vram_gib,
            max_ram_gib=max_ram_gib,
            blocks_per_pass=blocks_per_pass,
            force_cpu_accum=False,
        )
        rep = collector.collect_chunks(_forward_all, hess_dir, block_ids=block_ids)
        rep["calibration_loading"] = "comfy"
        return rep
    finally:
        if nvme_streamer is not None:
            nvme_streamer.close()
        if mp is not None and load_mode != "nvme":
            try:
                mp.detach(unpatch_all=True)
            except Exception:
                pass
        del mp
        if nvme_reader is not None:
            nvme_reader.close()
        if load_mode != "nvme":
            try:
                mm.unload_all_models()
                mm.soft_empty_cache()
            except Exception:
                pass
        _cleanup_cuda()


def run_generic_streaming_ldlq(
    src_path: Path | str,
    out_path: Path | str,
    calib_dir: Path | str | None = None,
    *,
    solver_name: str = "convrot_ldlq",
    target_format: str = "w4a8",
    scale_rule: str = "four_over_six",
    group_act_order: bool = False,
    zero_dead_channels: bool = True,
    source_dtype: str = "auto",
    steps_per_scene: int = 4,
    blocks_per_pass: int = 0,
    calibration_loading: str = "comfy",
    calibration_prefetch: int = 0,
    calibration_strategy: str = "auto",
    w6_edge: int = 2,
    w6_tail: int = 10,
    w6_layer_names: set[str] | None = None,
    damp: float = 0.01,
    panel_size: int = 128,
    max_vram_gib: float = 16.0,
    max_ram_gib: float = 30.0,
    work_dir: Path | str | None = None,
    resume: bool = False,
    hessian_cache_dir: Path | str | None = None,
    calib_fn: Callable[[Path, list[int]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run generic multi-family Hessian calibration + streaming LDLQ quantization."""
    import tempfile

    t0 = time.perf_counter()
    src_p = Path(src_path)
    out_p = Path(out_path)
    header, _meta = read_safetensors_header_cpu(src_p)
    family, _key_prefix, layers = discover_model_layers(header)
    if not layers:
        raise ValueError(f"No quantizable layers discovered in {src_p}")

    by_block: dict[int, list[LayerDescriptor]] = {}
    for ld in layers:
        by_block.setdefault(int(ld.block_idx or 0), []).append(ld)
    block_ids = sorted(by_block)

    src_cid = compute_source_content_id(src_p)
    calib_cid: str | None = None
    if calib_dir is not None:
        calib_cid = compute_calib_dir_id(calib_dir)
    load_mode = str(calibration_loading).strip().lower()
    if load_mode not in ("comfy", "nvme"):
        raise ValueError(f"Unsupported calibration_loading={calibration_loading!r}; expected 'comfy' or 'nvme'")
    expected_manifest = {
        "source_content_id": src_cid,
        "family": family,
        "steps_per_scene": int(steps_per_scene),
        "normalization": HESSIAN_NORMALIZATION,
        "schema": HESSIAN_CACHE_SCHEMA,
        "calib_semantics": HESSIAN_CALIB_SEMANTICS_NVME if load_mode == "nvme" else HESSIAN_CALIB_SEMANTICS,
        "calib_content_id": calib_cid,
    }

    temp_hess_ctx = None
    if hessian_cache_dir is not None:
        hess_dir = Path(hessian_cache_dir)
    else:
        base_parent = Path(work_dir) if work_dir is not None else out_p.parent
        base_parent.mkdir(parents=True, exist_ok=True)
        temp_hess_ctx = tempfile.TemporaryDirectory(prefix="orbit_hess_", dir=str(base_parent))
        hess_dir = Path(temp_hess_ctx.name)

    try:
        active_manifest = _validate_or_init_manifest(hess_dir, block_ids, expected_manifest)
        hess_cache_id = hashlib.sha256(
            json.dumps(
                {
                    "manifest": active_manifest,
                    "calib_content_id": active_manifest.get("calib_content_id") or calib_cid,
                    "dir": str(hess_dir.resolve()) if hessian_cache_dir is not None else "temp",
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        all_cached = all((hess_dir / f"block_{b:02d}_hess.pt").is_file() for b in block_ids)
        collect_rep: dict[str, Any] = {"hits": len(block_ids) if all_cached else 0, "misses": 0, "passes": 0}

        if not all_cached:
            if calib_fn is not None:
                collect_rep = calib_fn(hess_dir, block_ids)
            else:
                if calib_dir is None:
                    missing = [b for b in block_ids if not (hess_dir / f"block_{b:02d}_hess.pt").is_file()]
                    raise ValueError(
                        f"Hessian cache {hess_dir} is missing {len(missing)} blocks (e.g. {missing[:5]}) "
                        "and --calib-dir was not provided."
                    )
                collect_rep = _run_comfy_calibration_forwards(
                    src_p,
                    Path(calib_dir),
                    by_block=by_block,
                    block_ids=block_ids,
                    hess_dir=hess_dir,
                    steps_per_scene=steps_per_scene,
                    blocks_per_pass=blocks_per_pass,
                    max_vram_gib=max_vram_gib,
                    max_ram_gib=max_ram_gib,
                    calibration_loading=load_mode,
                    calibration_prefetch=calibration_prefetch,
                    calibration_strategy=calibration_strategy,
                )

        def _stats_provider(b_idx: int, b_layers: list[LayerDescriptor]) -> dict[str, HessianStats]:
            cf = hess_dir / f"block_{b_idx:02d}_hess.pt"
            if not cf.is_file():
                raise FileNotFoundError(f"Missing Hessian cache file for block {b_idx}: {cf}")
            return load_block_hessians(cf, required_layers=[ld.name for ld in b_layers])

        s_key = str(solver_name).strip().lower()
        if s_key == "nvfp4_ldlq":
            solver_kwargs: dict[str, Any] = {
                "scale_rule": scale_rule,
                "group_act_order": group_act_order,
                "zero_dead_channels": zero_dead_channels,
            }
        elif s_key == "convrot_ldlq":
            solver_kwargs = {"zero_dead_channels": zero_dead_channels}
        else:
            solver_kwargs = {}

        solver = get_solver(s_key, **solver_kwargs)
        w6_solver = (
            get_solver("convrot_ldlq", zero_dead_channels=zero_dead_channels)
            if target_format == "hybrid_nvfp4_w6"
            else None
        )
        budget = MemoryBudget(max_vram_gib=max_vram_gib, max_ram_gib=max_ram_gib)
        quantizer = StreamingBlockQuantizer(
            solver,
            budget,
            target_format=target_format,
            w6_edge=w6_edge,
            w6_tail=w6_tail,
            w6_layer_names=w6_layer_names,
            w6_solver=w6_solver,
            scale_rule=scale_rule,
            group_act_order=group_act_order,
            zero_dead_channels=zero_dead_channels,
            source_dtype=source_dtype,
            damp=damp,
            panel_size=panel_size,
        )
        calib_sig: dict[str, Any] = {
            "mode": "generic_hook_v1",
            "family": family,
            "steps_per_scene": int(steps_per_scene),
            "normalization": HESSIAN_NORMALIZATION,
            "n_blocks": len(block_ids),
            "source_content_id": src_cid,
            "hess_cache_id": hess_cache_id,
        }
        rep = quantizer.quantize(
            src_p,
            out_p,
            stats_provider=_stats_provider,
            calib_signature=calib_sig,
            work_dir=work_dir,
            resume=resume,
        )
        rep["calibration"] = collect_rep
        rep["hessian_cache_dir"] = str(hess_dir) if hessian_cache_dir is not None else None
        rep["elapsed_total_s"] = round(time.perf_counter() - t0, 3)
        return rep
    finally:
        if temp_hess_ctx is not None:
            temp_hess_ctx.cleanup()
        _cleanup_cuda()

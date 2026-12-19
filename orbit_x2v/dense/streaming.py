"""Zero-copy mmap host registration, sequence-chunked MLP, and 2-slot fixed-address ring-buffer block streaming."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import ctypes
import dataclasses
from functools import wraps
import threading
from enum import Enum
import mmap
import os
import sys
import types
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import torch

from ..pinned_memory import _get_libc
from .block_protocol import BlockSequenceProtocol, find_block_containers, resolve_block_sequence_adapter
from ..backends.runtime import (
    CudaHostMemoryManager,
    HostMemoryManager,
    get_device_runtime,
    get_host_memory_manager,
)


def _align_up(n: int, align: int) -> int:
    return (n + align - 1) // align * align


_MADV_DONTNEED = getattr(mmap, "MADV_DONTNEED", None)


def _find_file_mmap_ranges(file_path: str | Path) -> list[tuple[int, int, int]]:
    """Return Linux (vma_start, vma_end, file_offset) tuples for active mmaps of ``file_path``."""
    try:
        target = str(Path(file_path).resolve())
    except OSError:
        target = str(file_path)
    ranges: list[tuple[int, int, int]] = []
    maps_p = Path("/proc/self/maps")
    if not sys.platform.startswith("linux") or not maps_p.is_file():
        return ranges
    try:
        for line in maps_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split(maxsplit=5)
            if len(parts) < 6:
                continue
            addr_span, _perms, off_hex, _dev, _inode, path_str = parts
            path_clean = path_str.strip()
            if path_clean != target:
                continue
            lo_s, hi_s = addr_span.split("-", 1)
            ranges.append((int(lo_s, 16), int(hi_s, 16), int(off_hex, 16)))
    except Exception:
        pass
    return ranges


def _release_mmap_tensor_pages(
    ptr: int,
    nbytes: int,
    mmap_ranges: list[tuple[int, int, int]],
    fd: int | None = None,
) -> int:
    """Release strictly interior page-aligned mmap pages for one copied tensor without touching boundaries."""
    if ptr <= 0 or nbytes < mmap.PAGESIZE or not mmap_ranges:
        return 0
    end_ptr = ptr + nbytes
    for vma_start, vma_end, foff in mmap_ranges:
        if ptr >= vma_start and end_ptr <= vma_end:
            p0 = _align_up(ptr, mmap.PAGESIZE)
            p1 = end_ptr - end_ptr % mmap.PAGESIZE
            if p1 <= p0:
                return 0
            length = p1 - p0
            libc = _get_libc()
            released = False
            if _MADV_DONTNEED is not None and libc is not None and hasattr(libc, "madvise"):
                try:
                    released = libc.madvise(ctypes.c_void_p(p0), ctypes.c_size_t(length), ctypes.c_int(_MADV_DONTNEED)) == 0
                except Exception:
                    pass
            if fd is not None and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(fd, foff + (p0 - vma_start), length, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            return length if released else 0
    return 0


def _cuda_device_ctx(dev: torch.device | None):
    """Switch active thread-local accelerator device when running on a non-current device."""
    if dev is None:
        return nullcontext()
    return get_device_runtime(dev).device_context(dev)


def _find_block_container(dm: torch.nn.Module) -> tuple[str | None, Any]:
    attrs, blocks = find_block_containers(dm)
    if attrs:
        return attrs[0], blocks
    return None, None


def _measure_tensor_obj_bytes(obj: Any) -> int:
    if _is_quantized_tensor(obj):
        total = 0
        q = getattr(obj, "_qdata", None)
        if torch.is_tensor(q):
            total += int(q.numel()) * int(q.element_size())
        params = getattr(obj, "_params", None)
        if params is not None and dataclasses.is_dataclass(params):
            for f in dataclasses.fields(type(params)):
                val = getattr(params, f.name, None)
                if torch.is_tensor(val):
                    total += int(val.numel()) * int(val.element_size())
        elif params is not None:
            for attr in ("scale", "zero_point", "block_scale", "weight_scale_2"):
                val = getattr(params, attr, None)
                if torch.is_tensor(val):
                    total += int(val.numel()) * int(val.element_size())
        return total
    if torch.is_tensor(obj):
        return int(obj.numel()) * int(obj.element_size())
    return 0


def _measure_module_tree_bytes(mod: torch.nn.Module) -> int:
    total = 0
    seen: set[int] = set()
    mods_fn = getattr(mod, "modules", None)
    iterable = mods_fn() if callable(mods_fn) else (mod,)
    for sub in iterable:
        for p in getattr(sub, "_parameters", {}).values():
            if p is not None and id(p) not in seen:
                seen.add(id(p))
                total += _measure_tensor_obj_bytes(getattr(p, "data", p))
        for b in getattr(sub, "_buffers", {}).values():
            if b is not None and id(b) not in seen:
                seen.add(id(b))
                total += _measure_tensor_obj_bytes(b)
        for attr in ("_lora_adapters", "_delta_adapters"):
            items = getattr(sub, attr, None)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, tuple) and len(item) >= 2:
                        for t in item[:2]:
                            if t is not None and id(t) not in seen:
                                seen.add(id(t))
                                total += _measure_tensor_obj_bytes(t)
        w_ov = getattr(sub, "_weight_override", None)
        if torch.is_tensor(w_ov) and id(w_ov) not in seen:
            seen.add(id(w_ov))
            total += _measure_tensor_obj_bytes(w_ov)
    return total


def measure_multilora_overhead_bytes(dm: Any) -> dict[str, int]:
    """Measure stacked LoRA / delta / override adapter bytes attached across ``dm``."""
    if dm is None:
        return {
            "lora_bytes": 0,
            "delta_bytes": 0,
            "override_bytes": 0,
            "total_adapter_bytes": 0,
            "adapter_layers": 0,
            "total_lora_branches": 0,
        }
    lora_bytes = 0
    delta_bytes = 0
    override_bytes = 0
    adapter_layers = 0
    total_lora_branches = 0
    seen: set[int] = set()
    mods_fn = getattr(dm, "modules", None)
    iterable = mods_fn() if callable(mods_fn) else (dm,)
    for sub in iterable:
        has_any = False
        la = getattr(sub, "_lora_adapters", None)
        if isinstance(la, list) and la:
            has_any = True
            total_lora_branches += len(la)
            for item in la:
                if isinstance(item, tuple) and len(item) >= 2:
                    for t in item[:2]:
                        if t is not None and id(t) not in seen:
                            seen.add(id(t))
                            lora_bytes += _measure_tensor_obj_bytes(t)
        da = getattr(sub, "_delta_adapters", None)
        if isinstance(da, list) and da:
            has_any = True
            for item in da:
                if isinstance(item, tuple) and len(item) >= 2:
                    for t in item[:2]:
                        if t is not None and id(t) not in seen:
                            seen.add(id(t))
                            delta_bytes += _measure_tensor_obj_bytes(t)
        w_ov = getattr(sub, "_weight_override", None)
        if torch.is_tensor(w_ov) and id(w_ov) not in seen:
            has_any = True
            seen.add(id(w_ov))
            override_bytes += _measure_tensor_obj_bytes(w_ov)
        if has_any:
            adapter_layers += 1
    return {
        "lora_bytes": int(lora_bytes),
        "delta_bytes": int(delta_bytes),
        "override_bytes": int(override_bytes),
        "total_adapter_bytes": int(lora_bytes + delta_bytes + override_bytes),
        "adapter_layers": int(adapter_layers),
        "total_lora_branches": int(total_lora_branches),
    }


def measure_model_block_bytes(dm: Any) -> tuple[int, list[int]]:
    """Measure `(fixed_non_block_bytes, per_block_bytes)` including QuantizedTensor _qdata/_params."""
    if dm is None:
        return 0, []
    try:
        adapter = resolve_block_sequence_adapter(dm)
        container_attrs = adapter.child_container_attrs()
        blocks = adapter.all_blocks()
    except ValueError:
        container_attrs = set()
        blocks = []
    fixed = 0
    named_children = getattr(dm, "named_children", None)
    if callable(named_children):
        for name, child in named_children():
            if name not in container_attrs:
                fixed += _measure_module_tree_bytes(child)
    # Direct root parameters/buffers on dm itself
    for p in getattr(dm, "_parameters", {}).values():
        if p is not None:
            fixed += _measure_tensor_obj_bytes(getattr(p, "data", p))
    for b in getattr(dm, "_buffers", {}).values():
        if b is not None:
            fixed += _measure_tensor_obj_bytes(b)
    block_bytes = [_measure_module_tree_bytes(blk) for blk in blocks]
    return fixed, block_bytes


def _run_chunked_mlp_forward(orig_forward: Any, chunk_size: int, x: torch.Tensor) -> torch.Tensor:
    with _cuda_device_ctx(x.device):
        if chunk_size <= 0:
            return orig_forward(x)
        if x.ndim == 2:
            n = x.shape[0]
            if n <= chunk_size:
                return orig_forward(x)
            first = orig_forward(x[:chunk_size])
            out = torch.empty((n, first.shape[-1]), dtype=first.dtype, device=first.device)
            out[: first.shape[0]].copy_(first)
            del first
            for s in range(chunk_size, n, chunk_size):
                e = min(s + chunk_size, n)
                out[s:e].copy_(orig_forward(x[s:e]))
            return out
        if x.ndim == 3:
            n = x.shape[1]
            if n <= chunk_size:
                return orig_forward(x)
            first = orig_forward(x[:, :chunk_size])
            out = torch.empty((x.shape[0], n, first.shape[-1]), dtype=first.dtype, device=first.device)
            out[:, : first.shape[1]].copy_(first)
            del first
            for s in range(chunk_size, n, chunk_size):
                e = min(s + chunk_size, n)
                out[:, s:e].copy_(orig_forward(x[:, s:e]))
            return out
        return orig_forward(x)


class SequenceChunkedMLP(torch.nn.Module):
    """Exact sequence-chunked wrapper around SwiGLU MLP to bound high-res activation memory."""

    def __init__(self, mlp: torch.nn.Module, chunk_size: int = 16384) -> None:
        super().__init__()
        self.mlp = mlp
        self.chunk_size = int(chunk_size)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.mlp, name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _run_chunked_mlp_forward(self.mlp, int(self.chunk_size), x)


def _chunked_mlp_bound_forward(self: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    orig_fn = getattr(self, "_orbit_orig_mlp_fn", None)
    if callable(orig_fn):
        if getattr(self, "_orbit_orig_mlp_is_bound", False) and hasattr(orig_fn, "__get__"):
            orig_call = orig_fn.__get__(self, type(self))
        else:
            orig_call = orig_fn
    else:
        orig_call = type(self).forward.__get__(self, type(self))
    return _run_chunked_mlp_forward(orig_call, int(getattr(self, "chunk_size", 0)), x)


def install_sequence_chunked_mlp(model_patcher: Any, chunk_size: int = 16384) -> int:
    """Wrap every block MLP/FFN forward in-place for sequence chunking without altering state_dict keys."""
    dm = model_patcher.model.diffusion_model if hasattr(model_patcher, "model") else model_patcher
    _, blocks = find_block_containers(dm)
    if not blocks:
        return 0
    count = 0
    for blk in blocks:
        for attr in ("mlp", "ffn", "ff", "audio_ff", "img_mlp", "txt_mlp"):
            mod = getattr(blk, attr, None)
            if mod is None:
                continue
            if isinstance(mod, SequenceChunkedMLP) or hasattr(mod, "_orbit_orig_mlp_forward"):
                mod.chunk_size = int(chunk_size)
            else:
                orig_forward = mod.forward
                if getattr(orig_forward, "__self__", None) is mod:
                    orig_fn = orig_forward.__func__
                    mod._orbit_orig_mlp_fn = orig_fn
                    mod._orbit_orig_mlp_is_bound = True
                    mod._orbit_orig_mlp_forward = types.MethodType(orig_fn, mod)
                else:
                    mod._orbit_orig_mlp_fn = orig_forward
                    mod._orbit_orig_mlp_is_bound = False
                    mod._orbit_orig_mlp_forward = orig_forward
                mod.chunk_size = int(chunk_size)
                mod.forward = types.MethodType(_chunked_mlp_bound_forward, mod)
                count += 1
    return count


class MmapHostPinnedRegion:
    """Memory-maps a file once and optionally pins it when host/cgroup RAM headroom allows."""

    def __init__(
        self,
        path: str | Path,
        *,
        min_free_ram_gib: float = 8.0,
        read_only: bool = True,
        register_cuda: bool = True,
    ) -> None:
        import numpy as np

        self.path = Path(path)
        self.read_only = bool(read_only)
        self.pinned = False
        access = mmap.ACCESS_READ if self.read_only else mmap.ACCESS_WRITE
        with open(self.path, "rb" if self.read_only else "r+b") as fd:
            if not os.fstat(fd.fileno()).st_size:
                raise ValueError("Cannot map an empty file")
            self._mm = mmap.mmap(fd.fileno(), 0, access=access)
        self.size = len(self._mm)
        self._np_view = np.frombuffer(self._mm, dtype=np.uint8)
        self._ptr = ctypes.c_void_p(int(self._np_view.__array_interface__["data"][0]))
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self._base_u8 = torch.from_numpy(self._np_view)
        del self._np_view
        self._cudart = None
        self.pinned = False
        self.pin_reason = "disabled"

        if not register_cuda:
            self.pin_reason = "register_cuda=False"
            return
        avail_bytes = HostMemoryManager.effective_host_available_bytes()
        required_headroom = int(min_free_ram_gib * (1024**3))
        rt = get_device_runtime("auto")
        if rt.backend_name != "cuda":
            self.pin_reason = f"{rt.backend_name}_runtime_no_cudaHostRegister"
        elif avail_bytes < self.size + required_headroom:
            self.pin_reason = (
                f"insufficient_ram(avail={avail_bytes / 1024**3:.1f}G < file+headroom={(self.size + required_headroom) / 1024**3:.1f}G)"
            )
        else:
            cudart = CudaHostMemoryManager._get_cudart()
            if cudart is None or not hasattr(cudart, "cudaHostRegister"):
                self.pin_reason = "cudart_not_found"
            else:
                flags = 1 | (8 if self.read_only else 0)
                rc = CudaHostMemoryManager.host_call(cudart, self._ptr.value, self.size, flags)
                if rc == 0:
                    self._cudart = cudart
                    self.pinned = True
                    self.pin_reason = "cudaHostRegister_ok"
                else:
                    self.pin_reason = f"cudaHostRegister_rc={rc}"

    def slice_tensor(self, offset: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """Create a zero-copy PyTorch tensor view into the mapped region."""
        if self._mm is None:
            raise RuntimeError("Mapped region is closed")
        elem_size = torch.empty((), dtype=dtype).element_size()
        if offset % elem_size or any(d < 0 for d in shape):
            raise ValueError("Unaligned offset or negative dimension")
        numel = 1
        for d in shape:
            numel *= int(d)
        if offset < 0 or offset + numel * elem_size > self.size:
            raise ValueError(f"Slice out of range: offset={offset}, bytes={numel * elem_size}, size={self.size}")
        t_u8 = self._base_u8[offset : offset + numel * elem_size]
        return t_u8.view(dtype).view(shape)

    def close(self) -> None:
        if getattr(self, "_mm", None) is None:
            return
        if self.pinned:
            if CudaHostMemoryManager.host_call(self._cudart, self._ptr.value) != 0:
                raise RuntimeError("cudaHostUnregister failed; mapping retained for retry")
            self.pinned = False
        # NumPy exports the buffer for the full tensor storage lifetime, including
        # slices that escaped the context. The last storage owner unmaps it.
        self._base_u8 = None
        self._mm = None

    def __enter__(self) -> "MmapHostPinnedRegion":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except RuntimeError as exc:
            warnings.warn(str(exc), ResourceWarning)


def _is_quantized_tensor(obj: Any) -> bool:
    return hasattr(obj, "_qdata") and hasattr(obj, "_layout_cls") and hasattr(obj, "_params")


def _iter_params_fields(params_obj: Any) -> list[tuple[str, Any]]:
    if dataclasses.is_dataclass(params_obj):
        return [(f.name, getattr(params_obj, f.name)) for f in dataclasses.fields(type(params_obj))]
    try:
        return list(vars(params_obj).items())
    except TypeError:
        return []


def _module_has_tensors(mod: torch.nn.Module) -> bool:
    """Return True when ``mod`` or any descendant owns parameters, buffers, overrides, or adapters."""
    for sub in mod.modules():
        if any(p is not None for p in getattr(sub, "_parameters", {}).values()):
            return True
        if any(b is not None for b in getattr(sub, "_buffers", {}).values()):
            return True
        if getattr(sub, "_lora_adapters", None) or getattr(sub, "_delta_adapters", None):
            return True
        if torch.is_tensor(getattr(sub, "_weight_override", None)):
            return True
    return False


def _direct_module_has_tensors(mod: torch.nn.Module) -> bool:
    """Return True when ``mod`` directly (non-recursively) owns parameters, buffers, overrides, or adapters."""
    if any(p is not None for p in getattr(mod, "_parameters", {}).values()):
        return True
    if any(b is not None for b in getattr(mod, "_buffers", {}).values()):
        return True
    if getattr(mod, "_lora_adapters", None) or getattr(mod, "_delta_adapters", None):
        return True
    if torch.is_tensor(getattr(mod, "_weight_override", None)):
        return True
    return False


def _first_module_device(mod: torch.nn.Module) -> torch.device | None:
    """Return device of the first tensor (including QuantizedTensor._qdata) in ``mod``."""
    mods_fn = getattr(mod, "modules", None)
    iterable = mods_fn() if callable(mods_fn) else (mod,)
    for sub in iterable:
        for p in getattr(sub, "_parameters", {}).values():
            if p is None:
                continue
            d = getattr(p, "data", p)
            if _is_quantized_tensor(d):
                q = getattr(d, "_qdata", None)
                if torch.is_tensor(q):
                    return q.device
            elif torch.is_tensor(d):
                return d.device
        for b in getattr(sub, "_buffers", {}).values():
            if b is None:
                continue
            if _is_quantized_tensor(b):
                q = getattr(b, "_qdata", None)
                if torch.is_tensor(q):
                    return q.device
            elif torch.is_tensor(b):
                return b.device
    return None


class StreamingGranularity(str, Enum):
    """Scheduling unit granularity for :class:`FixedSlotBlockStreamer`."""

    BLOCK = "block"
    SUBBLOCK = "subblock"
    LINEAR_GROUP = "linear_group"


_ATTN_NAME_HINTS = ("attn", "qkv", "norm1", "ada", "rope", "cross", "self")
_MLP_NAME_HINTS = ("mlp", "ffn", "ff", "feed_forward", "fc", "norm2", "swiglu", "geglu")


def partition_block_submodules(
    blk: torch.nn.Module,
    granularity: StreamingGranularity | str = StreamingGranularity.BLOCK,
    *,
    linear_group_size: int = 4,
) -> list[list[torch.nn.Module]]:
    """Partition one transformer block into ordered execution groups for sub-block streaming.

    Args:
        blk: Single transformer block module.
        granularity: ``"block"``, ``"subblock"`` (attention/MLP split), or ``"linear_group"``
            (contiguous groups of up to ``linear_group_size`` parameterized leaf modules).
        linear_group_size: Maximum number of leaf modules grouped per slot in ``LINEAR_GROUP`` mode.
    """
    mode = StreamingGranularity(granularity)
    if mode == StreamingGranularity.BLOCK:
        return [[blk]]

    if mode == StreamingGranularity.SUBBLOCK:
        children = [(name, ch) for name, ch in blk.named_children() if _module_has_tensors(ch)]
        if len(children) >= 2:
            attn_grp: list[torch.nn.Module] = []
            mlp_grp: list[torch.nn.Module] = []
            other_grp: list[torch.nn.Module] = []
            for name, ch in children:
                low = name.lower()
                if any(tok in low for tok in _ATTN_NAME_HINTS):
                    attn_grp.append(ch)
                elif any(tok in low for tok in _MLP_NAME_HINTS):
                    mlp_grp.append(ch)
                else:
                    other_grp.append(ch)
            buckets = [g for g in (attn_grp, mlp_grp, other_grp) if g]
            if len(buckets) >= 2:
                return buckets
            mid = (len(children) + 1) // 2
            return [[ch for _, ch in children[:mid]], [ch for _, ch in children[mid:]]]

    # LINEAR_GROUP (and fallback for single-child containers in SUBBLOCK):
    leaves: list[torch.nn.Module] = []
    for sub in blk.modules():
        if sub is blk:
            continue
        if len(getattr(sub, "_modules", {})) == 0 and _direct_module_has_tensors(sub):
            leaves.append(sub)
    if not leaves:
        return [[blk]]
    if mode == StreamingGranularity.SUBBLOCK:
        if len(leaves) >= 2:
            mid = (len(leaves) + 1) // 2
            return [leaves[:mid], leaves[mid:]]
        return [leaves]
    g_size = max(1, int(linear_group_size))
    return [leaves[i : i + g_size] for i in range(0, len(leaves), g_size)]


def _move_tensor_obj(obj: Any, device: torch.device) -> Any:
    if _is_quantized_tensor(obj):
        from comfy_kitchen.tensor.base import QuantizedTensor

        qd = obj._qdata.to(device=device)
        pcls = type(obj._params)
        pkw = {}
        for fn, v in _iter_params_fields(obj._params):
            pkw[fn] = v.to(device=device) if torch.is_tensor(v) else v
        return QuantizedTensor(qd, obj._layout_cls, pcls(**pkw))
    if torch.is_tensor(obj) and obj.device != device:
        return obj.to(device=device)
    return obj


def _move_module_to_device(mod: torch.nn.Module, device: torch.device) -> None:
    for sub in mod.modules():
        for pname, p in list(sub._parameters.items()):
            if p is None:
                continue
            moved = _move_tensor_obj(p.data, device)
            if moved is not p.data:
                sub._parameters[pname] = torch.nn.Parameter(moved, requires_grad=False)
        for bname, b in list(sub._buffers.items()):
            if b is None:
                continue
            moved = _move_tensor_obj(b, device)
            if moved is not b:
                sub._buffers[bname] = moved
        for attr in ("_lora_adapters", "_delta_adapters"):
            adapters = getattr(sub, attr, None)
            if isinstance(adapters, list) and adapters:
                setattr(
                    sub,
                    attr,
                    [
                        (
                            t0.to(device=device) if torch.is_tensor(t0) else t0,
                            t1.to(device=device) if torch.is_tensor(t1) else t1,
                            eff_scale,
                            slc,
                        )
                        for t0, t1, eff_scale, slc in adapters
                    ],
                )
        w_ov = getattr(sub, "_weight_override", None)
        if torch.is_tensor(w_ov) and w_ov.device != device:
            sub._weight_override = w_ov.to(device=device)
        if hasattr(sub, "_sync_base_tensors"):
            sub._sync_base_tensors()
        if hasattr(sub, "_invalidate_bypass_caches"):
            sub._invalidate_bypass_caches()


def measure_module_device_bytes(mod: torch.nn.Module) -> dict[str, int]:
    """Sum unique tensor bytes owned by ``mod`` grouped by device type (``cuda``, ``cpu``, ``meta``, etc.)."""
    totals: dict[str, int] = {}
    seen_objs: set[int] = set()
    seen_storages: set[tuple[str, int, int, int]] = set()

    def _add_tensor(t: Any) -> None:
        if _is_quantized_tensor(t):
            _add_tensor(t._qdata)
            for _, val in _iter_params_fields(t._params):
                if torch.is_tensor(val):
                    _add_tensor(val)
            return
        if not torch.is_tensor(t):
            return
        dev_type = str(t.device.type)
        nel = int(t.numel())
        esz = int(t.element_size())
        if nel <= 0:
            return
        if dev_type != "meta":
            try:
                ptr = int(t.data_ptr())
            except Exception:
                ptr = 0
            if ptr != 0:
                skey = (str(t.device), ptr, nel, esz)
                if skey in seen_storages:
                    return
                seen_storages.add(skey)
        totals[dev_type] = totals.get(dev_type, 0) + (nel * esz)

    for sub in mod.modules():
        for p in sub._parameters.values():
            if p is not None and id(p) not in seen_objs:
                seen_objs.add(id(p))
                _add_tensor(getattr(p, "data", p))
        for b in sub._buffers.values():
            if b is not None and id(b) not in seen_objs:
                seen_objs.add(id(b))
                _add_tensor(b)
        for attr in ("_lora_adapters", "_delta_adapters"):
            adapters = getattr(sub, attr, None)
            if isinstance(adapters, list):
                for item in adapters:
                    if isinstance(item, tuple) and len(item) >= 2:
                        for ten in item[:2]:
                            if ten is not None and id(ten) not in seen_objs:
                                seen_objs.add(id(ten))
                                _add_tensor(ten)
        w_ov = getattr(sub, "_weight_override", None)
        if w_ov is not None and id(w_ov) not in seen_objs:
            seen_objs.add(id(w_ov))
            _add_tensor(w_ov)
        base_mod = getattr(sub, "__dict__", {}).get("_base_mod")
        if isinstance(base_mod, torch.nn.Module):
            for p in base_mod._parameters.values():
                if p is not None and id(p) not in seen_objs:
                    seen_objs.add(id(p))
                    _add_tensor(getattr(p, "data", p))
            for b in base_mod._buffers.values():
                if b is not None and id(b) not in seen_objs:
                    seen_objs.add(id(b))
                    _add_tensor(b)
    return totals


def should_evict_weights_on_unload(
    dm: torch.nn.Module,
    *,
    min_headroom_bytes: int = 4 * (1024**3),
) -> tuple[bool, dict[str, Any]]:
    """Return True when unloading GPU weights to CPU RAM would violate host headroom and disk re-hydration is available."""
    ckpt_raw = getattr(dm, "_orbit_ckpt_path", None)
    ckpt_exists = bool(ckpt_raw and Path(str(ckpt_raw)).is_file())
    dev_bytes = measure_module_device_bytes(dm)
    gpu_bytes = int(dev_bytes.get("cuda", 0))
    avail_bytes = int(get_host_memory_manager().effective_host_available_bytes())
    env_raw = os.environ.get("ORBIT_EVICT_ON_UNLOAD", "").strip().lower()
    diag: dict[str, Any] = {
        "ckpt_exists": ckpt_exists,
        "gpu_bytes": gpu_bytes,
        "cpu_bytes": int(dev_bytes.get("cpu", 0)),
        "host_avail_bytes": avail_bytes,
        "min_headroom_bytes": int(min_headroom_bytes),
        "env_override": env_raw or None,
    }
    if not ckpt_exists or gpu_bytes <= 0:
        return False, diag
    if env_raw in ("1", "true", "yes", "on"):
        return True, diag
    if env_raw in ("0", "false", "no", "off"):
        return False, diag
    if avail_bytes > 0 and avail_bytes < (gpu_bytes + int(min_headroom_bytes)):
        return True, diag
    return False, diag


def _tensor_meta_dtype(obj: Any) -> torch.dtype:
    if _is_quantized_tensor(obj):
        return obj._qdata.dtype
    if torch.is_tensor(obj):
        return obj.dtype
    return torch.float32


def evict_module_weights_to_meta(mod: torch.nn.Module) -> int:
    """Release CUDA and CPU storages of ``mod`` to 0-element ``meta`` tensors and return freed byte count."""
    before = measure_module_device_bytes(mod)
    freed_bytes = sum(int(v) for k, v in before.items() if k != "meta")
    meta_dev = torch.device("meta")
    first_exc: BaseException | None = None
    for sub in mod.modules():
        for pname, p in list(sub._parameters.items()):
            if p is None:
                continue
            dt = _tensor_meta_dtype(p.data)
            if not _is_quantized_tensor(p.data) and p.device == meta_dev and p.numel() == 0:
                continue
            sub._parameters[pname] = torch.nn.Parameter(torch.empty(0, dtype=dt, device=meta_dev), requires_grad=False)
        for bname, b in list(sub._buffers.items()):
            if b is None:
                continue
            dt = _tensor_meta_dtype(b)
            if not _is_quantized_tensor(b) and b.device == meta_dev and b.numel() == 0:
                continue
            sub._buffers[bname] = torch.empty(0, dtype=dt, device=meta_dev)
        for attr in ("_lora_adapters", "_delta_adapters", "_lora_sources", "_delta_sources"):
            if isinstance(getattr(sub, attr, None), list):
                setattr(sub, attr, [])
        if getattr(sub, "_weight_override", None) is not None:
            sub._weight_override = None
        if getattr(sub, "_weight_override_source", None) is not None:
            sub._weight_override_source = None
        for helper_name in ("_sync_base_tensors", "_invalidate_bypass_caches"):
            helper = getattr(sub, helper_name, None)
            if callable(helper):
                try:
                    helper()
                except Exception as exc:
                    if first_exc is None:
                        first_exc = exc
    try:
        mod._orbit_weights_evicted = True
    except Exception:
        pass
    if first_exc is not None:
        raise first_exc
    return freed_bytes


class _ModelGate:
    """One reentrant lock per diffusion model, independent across deep copies."""

    def __init__(self):
        self.lock = threading.RLock()

    def __deepcopy__(self, memo):
        return type(self)()


def _model_lifecycle_gate(dm) -> _ModelGate:
    gate = vars(dm).get("_orbit_lifecycle_gate")
    if gate is None:
        gate = vars(dm).setdefault("_orbit_lifecycle_gate", _ModelGate())
    return gate


def model_lifecycle_lock(dm):
    return _model_lifecycle_gate(dm).lock


def _serialized(fn):
    @wraps(fn)
    def guarded(self, *args, **kwargs):
        with self._lock:
            if self._closed:
                if fn.__name__ == "close":
                    return
                raise RuntimeError("Block streamer is closed")
            return fn(self, *args, **kwargs)
    return guarded


def _initialize_streamer(fn):
    @wraps(fn)
    def guarded(self, dm, *args, **kwargs):
        self.dm = dm
        self._gate = _model_lifecycle_gate(dm)
        self._closed = False
        self._active = 0
        with self._lock:
            if getattr(dm, "_orbit_block_streamer", None) is not None:
                raise RuntimeError("Diffusion model already has a block streamer")
            if any(getattr(m, "_v", None) is not None or getattr(m, "_prefetch", None) is not None
                   for m in dm.modules()):
                raise RuntimeError("DynamicVRAM owns this model; use a static patcher before streaming")
            try:
                fn(self, dm, *args, **kwargs)
            except BaseException:
                self._remove_hooks()
                pool = getattr(self, "_exact_pin_pool", None)
                if pool is not None:
                    pool.unregister_all()
                raise
    return guarded


def _execution(fn):
    @wraps(fn)
    @_serialized
    def guarded(self, *args, **kwargs):
        self._active += 1
        try:
            return fn(self, *args, **kwargs)
        finally:
            self._active -= 1
    return guarded


class FixedSlotBlockStreamer:
    """2-slot fixed-address arena ring-buffer streamer for blocks, sub-blocks, or linear groups."""

    @property
    def _lock(self):
        if self.dm is not None:
            gate = _model_lifecycle_gate(self.dm)
            self._gate = gate
            return gate.lock
        gate = getattr(self, "_gate", None)
        if gate is None:
            gate = _ModelGate()
            self._gate = gate
        return gate.lock

    @_initialize_streamer
    def __init__(
        self,
        dm: torch.nn.Module,
        *,
        keep_gpu_blocks: int = 24,
        align_bytes: int = 256,
        device: str | torch.device | None = None,
        pin_host: bool = True,
        pack_workers: int | None = None,
        granularity: StreamingGranularity | str = StreamingGranularity.BLOCK,
        linear_group_size: int = 4,
        auto_rebind: bool = True,
        strict_residency: bool = False,
    ) -> None:
        self.dm = dm
        self.keep = max(0, int(keep_gpu_blocks))
        self.align_bytes = int(align_bytes)
        self.granularity = StreamingGranularity(granularity)
        self.linear_group_size = max(1, int(linear_group_size))
        self.auto_rebind = bool(auto_rebind)
        self.strict_residency = bool(strict_residency)
        self._rebind_count = 0
        self.h2d_bytes_committed = 0
        self.h2d_bytes_suppressed = 0
        self.streamed_blocks_executed = 0
        self.streamed_blocks_suppressed = 0
        self._residency_hook_handle: Any = None
        self._adapter: BlockSequenceProtocol = resolve_block_sequence_adapter(dm)
        self._block_container_attrs = self._adapter.child_container_attrs()
        self._blocks_attr = self._adapter.container_attrs[0]
        self._blocks = self._adapter.all_blocks()
        self.n_blocks = len(self._blocks)
        self._generic_hook_handles: list[Any] = []
        self._prefetched_idx: int | None = None
        self._active_group_id: int | None = None
        self._prefetched_group_id: int | None = None
        self._stream_groups: list[tuple[int, list[torch.nn.Module]]] = []
        self.group_host_packed: dict[int, torch.Tensor] = {}
        self.group_nbytes: dict[int, int] = {}
        self.group_orig_refs: dict[int, list[tuple[torch.nn.Module, str, str, Any]]] = {}
        self._group_specs: dict[int, list[tuple[torch.nn.Module, str, str, dict[str, Any]]]] = {}
        self.group_slot_bindings: dict[int, list[list[tuple[torch.nn.Module, str, str, Any]]]] = {}
        self._unpartitioned_orig_refs: list[tuple[torch.nn.Module, str, str, Any]] = []
        self.max_block_bytes = 0

        rt = get_device_runtime(device if device is not None else "auto")
        self.runtime = rt
        self.device = rt.normalize_device(device)
        self.is_cuda = self.device.type == "cuda"
        self.has_streams = bool(rt.supports_streams())
        self.host_mem: HostMemoryManager = get_host_memory_manager(self.device)
        self._exact_pin_pool: CudaHostMemoryManager | None = (
            CudaHostMemoryManager() if self.device.type == "cuda" else None
        )
        if pack_workers is None:
            storage_kind = getattr(dm, "_orbit_storage_kind", None)
            self.pack_workers = 1 if storage_kind in ("rotational", "unknown") else 4
        else:
            self.pack_workers = max(1, int(pack_workers))

        # 1. Move non-block children and resident prefix blocks directly to target device
        for name, child in dm.named_children():
            if name not in self._block_container_attrs:
                _move_module_to_device(child, self.device)
        for pname, p in list(dm._parameters.items()):
            if p is not None:
                moved = _move_tensor_obj(p.data, self.device)
                if moved is not p.data:
                    dm._parameters[pname] = torch.nn.Parameter(moved, requires_grad=False)
        for bname, buf in list(dm._buffers.items()):
            if buf is not None:
                moved = _move_tensor_obj(buf, self.device)
                if moved is not buf:
                    dm._buffers[bname] = moved
        for i in range(min(self.keep, self.n_blocks)):
            _move_module_to_device(self._blocks[i], self.device)

        # 2. Estimate offloaded bytes upfront & pack each block [keep:] into a single CPU arena (zero duplicate copy)
        self.host_packed: dict[int, torch.Tensor] = {}
        self.block_nbytes: dict[int, int] = {}
        self.orig_refs: dict[int, list[tuple[torch.nn.Module, str, str, Any]]] = {}
        self._block_specs: dict[int, list[tuple[torch.nn.Module, str, str, dict[str, Any]]]] = {}
        max_bytes = 0

        offload_indices = list(range(self.keep, self.n_blocks))
        est_total_bytes = sum(
            self._estimate_block_pack_bytes(self._blocks[idx]) for idx in offload_indices
        )
        avail_bytes = self.host_mem.effective_host_available_bytes()
        can_pin = bool(
            pin_host and self.device.type != "cpu" and avail_bytes >= est_total_bytes + 4 * (1024**3)
        )
        all_pinned = bool(can_pin and offload_indices)

        # Pack and immediately rebind block-by-block so original per-tensor CPU storages are freed right away.
        # If dm originated from a monolithic safetensors mmap, also release copied interior mmap pages per block.
        ckpt_path = getattr(dm, "_orbit_ckpt_path", None)
        mmap_ranges = _find_file_mmap_ranges(ckpt_path) if ckpt_path else []
        drop_os_page_cache = bool(avail_bytes < est_total_bytes * 2 + 8 * (1024**3))
        ckpt_fd: int | None = None
        if ckpt_path and mmap_ranges and drop_os_page_cache:
            try:
                ckpt_fd = os.open(ckpt_path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            except OSError:
                ckpt_fd = None

        if self.granularity == StreamingGranularity.BLOCK:
            try:
                for i in offload_indices:
                    _, packed, blk_bytes, specs, did_pin, release_spans = self._pack_single_block(
                        i, self._blocks[i], pin_memory=can_pin, collect_mmap_spans=bool(mmap_ranges)
                    )
                    host_views = self._build_arena_bindings(packed, specs)
                    self._apply_bindings(host_views)
                    if mmap_ranges and release_spans:
                        for span_ptr, span_bytes in release_spans:
                            _release_mmap_tensor_pages(span_ptr, span_bytes, mmap_ranges, ckpt_fd)
                    self.host_packed[i] = packed
                    self.block_nbytes[i] = blk_bytes
                    self.orig_refs[i] = host_views
                    self._block_specs[i] = specs
                    all_pinned = all_pinned and did_pin
                    max_bytes = max(max_bytes, blk_bytes)
            finally:
                if ckpt_fd is not None:
                    try:
                        os.close(ckpt_fd)
                    except OSError:
                        pass
            self.max_block_bytes = max_bytes
        else:
            # Sub-block / linear_group streaming (`linear_2slot`): pack each execution group
            # independently so GPU slot arenas are sized to max(group_bytes) rather than max(block_bytes).
            try:
                gid = 0
                for i in offload_indices:
                    blk = self._blocks[i]
                    self.max_block_bytes = max(self.max_block_bytes, self._estimate_block_pack_bytes(blk))
                    groups = partition_block_submodules(
                        blk,
                        self.granularity,
                        linear_group_size=self.linear_group_size,
                    )
                    covered_subs: set[int] = set()
                    for grp in groups:
                        for root in grp:
                            for sub in root.modules():
                                covered_subs.add(id(sub))
                    # Move any direct ungrouped block-root tensors to target device and remember CPU refs.
                    self._move_ungrouped_subtree_to_device(blk, covered_subs)
                    for grp in groups:
                        self._stream_groups.append((i, grp))
                        _, packed, grp_bytes, specs, did_pin, release_spans = self._pack_modules(
                            gid, grp, pin_memory=can_pin, collect_mmap_spans=bool(mmap_ranges)
                        )
                        host_views = self._build_arena_bindings(packed, specs)
                        self._apply_bindings(host_views)
                        if mmap_ranges and release_spans:
                            for span_ptr, span_bytes in release_spans:
                                _release_mmap_tensor_pages(span_ptr, span_bytes, mmap_ranges, ckpt_fd)
                        self.group_host_packed[gid] = packed
                        self.group_nbytes[gid] = grp_bytes
                        self.group_orig_refs[gid] = host_views
                        self._group_specs[gid] = specs
                        all_pinned = all_pinned and did_pin
                        max_bytes = max(max_bytes, grp_bytes)
                        gid += 1
            finally:
                if ckpt_fd is not None:
                    try:
                        os.close(ckpt_fd)
                    except OSError:
                        pass
        self.pinned_host = bool(all_pinned)

        # 3. Allocate 2 fixed-address slot arenas & pre-carve zero-copy view bindings for streamed units
        self.slot_bytes = max_bytes
        self.slot_arenas: list[torch.Tensor] = []
        self.slot_bindings: dict[int, list[list[tuple[torch.nn.Module, str, str, Any]]]] = {}

        if self.keep < self.n_blocks and max_bytes > 0:
            self.slot_arenas = [
                torch.empty(max_bytes, dtype=torch.uint8, device=self.device),
                torch.empty(max_bytes, dtype=torch.uint8, device=self.device),
            ]
            if self.granularity == StreamingGranularity.BLOCK:
                for i in range(self.keep, self.n_blocks):
                    self.slot_bindings[i] = self._build_block_slot_bindings(self._block_specs[i])
            else:
                for gid in range(len(self._stream_groups)):
                    self.group_slot_bindings[gid] = self._build_block_slot_bindings(self._group_specs[gid])

        if self.has_streams:
            with rt.device_context(self.device):
                self.copy_stream = rt.create_stream(self.device)
                self.ev_h2d_done = [rt.create_event(), rt.create_event()]
                self.ev_compute_done = [rt.create_event(), rt.create_event()]
                cur = rt.current_stream(self.device)
                for ev in self.ev_compute_done:
                    ev.record(cur)
        else:
            self.copy_stream = None
            self.ev_h2d_done = []
            self.ev_compute_done = []

        self._install_hooks()

    @contextmanager
    def cloning(self):
        """Do not deepcopy live locks, CUDA events or hooks bound to the source."""
        with self._lock:
            if self._active or getattr(self, "_editing", False):
                raise RuntimeError("Cannot copy a streamer during forward")
            self.restore_host_refs()
            self._remove_hooks()
            state = vars(self.dm).pop("_orbit_streamer_state", None)
            try:
                yield
            finally:
                if state is not None:
                    self.dm._orbit_streamer_state = state
                self._install_hooks()

    def _install_hooks(self):
        dm = self.dm
        if self.granularity != StreamingGranularity.BLOCK:
            self._orig_run_blocks = None
            if self.keep < self.n_blocks:
                self._install_subblock_hooks()
        elif self._adapter.uses_run_blocks_hook:
            cur_rb = getattr(dm, "_run_blocks", None)
            if hasattr(dm, "_orbit_step_cache_orig_run_blocks"):
                self._orig_run_blocks = dm._orbit_step_cache_orig_run_blocks
                dm._orbit_step_cache_orig_run_blocks = self._run_blocks_streamed
            elif cur_rb is not None and getattr(cur_rb, "__self__", None) is not dm:
                # Preserve external object_patches (e.g. pi-H3 DWD decode wrapper) and stream via block hooks
                self._orig_run_blocks = None
                if self.keep < self.n_blocks:
                    self._install_generic_block_hooks()
            else:
                self._orig_run_blocks = cur_rb
                if self._orig_run_blocks is not None:
                    dm._run_blocks = self._run_blocks_streamed
        else:
            self._orig_run_blocks = None
            if self.keep < self.n_blocks:
                self._install_generic_block_hooks()
        dm._orbit_block_streamer = self
        if hasattr(dm, "register_forward_pre_hook") and callable(dm.register_forward_pre_hook):
            local = threading.local()

            def _residency_pre_hook(_mod, _inputs):
                self._lock.acquire()
                if self._closed:
                    self._lock.release()
                    raise RuntimeError("Block streamer closed before forward")
                local.depth = getattr(local, "depth", 0) + 1
                self._active += 1
                self.ensure_resident()

            def _release_after_forward(_mod, _inputs, _output):
                if getattr(local, "depth", 0):
                    try:
                        if _output is None:
                            self._prefetched_idx = None
                            self.restore_host_refs()
                    finally:
                        local.depth -= 1
                        self._active -= 1
                        self._lock.release()

            self._forward_end_handle = dm.register_forward_hook(_release_after_forward, always_call=True)
            self._residency_hook_handle = dm.register_forward_pre_hook(_residency_pre_hook, prepend=True)

    def _move_ungrouped_subtree_to_device(self, blk: torch.nn.Module, covered_subs: set[int]) -> None:
        """Move tensors on block-level scaffolding outside grouped leaves to ``self.device``."""
        for sub in blk.modules():
            if id(sub) in covered_subs:
                continue
            for pname, p in list(sub._parameters.items()):
                if p is None:
                    continue
                self._unpartitioned_orig_refs.append((sub, "param", pname, p))
                moved = _move_tensor_obj(p.data, self.device)
                if moved is not p.data:
                    sub._parameters[pname] = torch.nn.Parameter(moved, requires_grad=False)
            for bname, buf in list(sub._buffers.items()):
                if buf is None:
                    continue
                self._unpartitioned_orig_refs.append((sub, "buffer", bname, buf))
                moved = _move_tensor_obj(buf, self.device)
                if moved is not buf:
                    sub._buffers[bname] = moved
            for attr in ("_lora_adapters", "_delta_adapters"):
                adapters = getattr(sub, attr, None)
                if isinstance(adapters, list) and adapters:
                    self._unpartitioned_orig_refs.append((sub, "attr", attr, list(adapters)))
                    setattr(
                        sub,
                        attr,
                        [
                            (
                                t0.to(device=self.device) if torch.is_tensor(t0) else t0,
                                t1.to(device=self.device) if torch.is_tensor(t1) else t1,
                                eff_scale,
                                slc,
                            )
                            for t0, t1, eff_scale, slc in adapters
                        ],
                    )
            w_ov = getattr(sub, "_weight_override", None)
            if torch.is_tensor(w_ov):
                self._unpartitioned_orig_refs.append((sub, "attr", "_weight_override", w_ov))
                if w_ov.device != self.device:
                    sub._weight_override = w_ov.to(device=self.device)
            if hasattr(sub, "_sync_base_tensors"):
                sub._sync_base_tensors()
            if hasattr(sub, "_invalidate_bypass_caches"):
                sub._invalidate_bypass_caches()

    def _fill_group_slot(self, gid: int, slot: int) -> None:
        nb = self.group_nbytes[gid]
        self.h2d_bytes_committed += int(nb)
        src = self.group_host_packed[gid]
        dst = self.slot_arenas[slot][:nb]
        if self.has_streams and src.is_pinned():
            if self.copy_stream is None:
                raise RuntimeError("copy_stream is not initialized")
            self.copy_stream.wait_event(self.ev_compute_done[slot])
            with self.runtime.stream_context(self.copy_stream):
                dst.copy_(src, non_blocking=True)
            self.ev_h2d_done[slot].record(self.copy_stream)
        else:
            if self.has_streams:
                cur_stream = self.runtime.current_stream(self.device)
                cur_stream.wait_event(self.ev_compute_done[slot])
                dst.copy_(src)
                self.ev_h2d_done[slot].record(cur_stream)
            else:
                dst.copy_(src)

    def _activate_group(self, gid: int) -> None:
        if self._active_group_id == gid:
            return
        total_groups = len(self._stream_groups)
        with self.runtime.device_context(self.device):
            compute_stream = self.runtime.current_stream(self.device) if self.has_streams else None
            if self._active_group_id is not None and self.has_streams and compute_stream is not None:
                self.ev_compute_done[self._active_group_id % 2].record(compute_stream)
            slot = gid % 2
            if self._prefetched_group_id != gid:
                self._fill_group_slot(gid, slot)
            if self.has_streams and compute_stream is not None:
                compute_stream.wait_event(self.ev_h2d_done[slot])
            self._apply_bindings(self.group_slot_bindings[gid][slot], slot_bound=True)
            self._active_group_id = gid
            if gid + 1 < total_groups:
                nxt = gid + 1
                self._fill_group_slot(nxt, nxt % 2)
                self._prefetched_group_id = nxt
            else:
                self._prefetched_group_id = None

    def _install_subblock_hooks(self) -> None:
        streamer = self
        n_blocks = self.n_blocks
        keep = self.keep

        def _make_group_pre(gid: int):
            def _pre(_mod, _inputs):
                streamer._activate_group(gid)

            return _pre

        for gid, (_blk_idx, grp) in enumerate(self._stream_groups):
            pre_fn = _make_group_pre(gid)
            for mod in grp:
                self._generic_hook_handles.append(mod.register_forward_pre_hook(pre_fn))

        def _make_block_post(blk_idx: int):
            def _post(_mod, _inputs, output):
                if streamer._active_group_id is not None and streamer.has_streams:
                    with streamer.runtime.device_context(streamer.device):
                        compute_stream = streamer.runtime.current_stream(streamer.device)
                        if compute_stream is not None:
                            streamer.ev_compute_done[streamer._active_group_id % 2].record(compute_stream)
                streamer._active_group_id = None
                if blk_idx + 1 == n_blocks:
                    streamer._prefetched_group_id = None
                    streamer.restore_host_refs(include_unpartitioned=False)
                return output

            return _post

        for idx in range(keep, n_blocks):
            self._generic_hook_handles.append(self._blocks[idx].register_forward_hook(_make_block_post(idx)))

    @property
    def memory_summary(self) -> dict[str, Any]:
        """Return slot/arena sizing telemetry including savings vs full-block 2-slot mode."""
        arena_bytes = 2 * int(self.slot_bytes) if self.slot_arenas else 0
        block_mode_arena_bytes = 2 * int(self.max_block_bytes)
        return {
            "granularity": self.granularity.value,
            "linear_group_size": int(self.linear_group_size),
            "n_blocks": int(self.n_blocks),
            "keep_gpu_blocks": int(self.keep),
            "num_stream_groups": (
                len(self._stream_groups)
                if self.granularity != StreamingGranularity.BLOCK
                else max(0, int(self.n_blocks) - int(self.keep))
            ),
            "max_block_bytes": int(self.max_block_bytes),
            "slot_bytes": int(self.slot_bytes),
            "arena_total_bytes": arena_bytes,
            "block_mode_arena_bytes": block_mode_arena_bytes,
            "slot_savings_bytes": max(0, block_mode_arena_bytes - arena_bytes) if self.slot_arenas else 0,
            "pinned_host": bool(getattr(self, "pinned_host", False)),
            "rebind_count": int(getattr(self, "_rebind_count", 0)),
        }

    def reset_transfer_stats(self) -> None:
        """Reset committed/suppressed H2D byte and streamed-block counters."""
        self.h2d_bytes_committed = 0
        self.h2d_bytes_suppressed = 0
        self.streamed_blocks_executed = 0
        self.streamed_blocks_suppressed = 0

    def transfer_stats(self) -> dict[str, int]:
        """Return cumulative H2D bytes and streamed block counts for this streamer."""
        return {
            "h2d_bytes_committed": int(self.h2d_bytes_committed),
            "h2d_bytes_suppressed": int(self.h2d_bytes_suppressed),
            "streamed_blocks_executed": int(self.streamed_blocks_executed),
            "streamed_blocks_suppressed": int(self.streamed_blocks_suppressed),
        }

    def record_suppressed_tail(self, *, start_idx: int = 1) -> tuple[int, int]:
        """Record tail block streaming & H2D transfers suppressed by an active step cache hit."""
        first = max(int(self.keep), max(0, int(start_idx)))
        if first >= self.n_blocks:
            return 0, 0
        if self.granularity != StreamingGranularity.BLOCK:
            saved_bytes = 0
            saved_blocks = 0
            seen_gids: set[int] = set()
            for idx in range(first, self.n_blocks):
                saved_blocks += 1
                blk = self._blocks[idx]
                for gid, grp_mods in self._stream_groups:
                    if gid not in seen_gids and any(m is blk or m in blk.modules() for m in grp_mods):
                        seen_gids.add(gid)
                        saved_bytes += int(self.group_nbytes.get(gid, 0))
            self.h2d_bytes_suppressed += saved_bytes
            self.streamed_blocks_suppressed += saved_blocks
            return saved_bytes, saved_blocks
        saved_bytes = 0
        saved_blocks = 0
        for idx in range(first, self.n_blocks):
            saved_bytes += int(self.block_nbytes.get(idx, 0))
            saved_blocks += 1
        self.h2d_bytes_suppressed += saved_bytes
        self.streamed_blocks_suppressed += saved_blocks
        return saved_bytes, saved_blocks

    def _same_device(self, dev: torch.device | None) -> bool:
        if dev is None:
            return True
        if dev.type != self.device.type:
            return False
        if self.device.type == "cuda" and self.device.index is not None and dev.index is not None:
            return dev.index == self.device.index
        return True

    def _binding_shares_arena(self, obj: Any, arena: torch.Tensor) -> bool:
        d = getattr(obj, "data", obj)
        if _is_quantized_tensor(d):
            q = getattr(d, "_qdata", None)
            t = q if torch.is_tensor(q) else d
        else:
            t = d
        if not torch.is_tensor(t):
            return True
        if not self._same_device(t.device):
            return False
        try:
            return int(t.untyped_storage().data_ptr()) == int(arena.untyped_storage().data_ptr())
        except Exception:
            return False

    def _check_slot_bindings_ok(self, *, fast: bool = False) -> bool:
        if self.keep >= self.n_blocks or not self.slot_arenas or len(self.slot_arenas) < 2:
            return True
        bmap = self.slot_bindings if self.granularity == StreamingGranularity.BLOCK else self.group_slot_bindings
        if not bmap:
            return False
        keys = sorted(bmap.keys())
        if fast and len(keys) > 2:
            keys = [keys[0], keys[-1]]
        for key in keys:
            pair = bmap.get(key)
            if not pair or len(pair) < 2:
                return False
            for slot in (0, 1):
                for _sub, kind_slot, _name, obj in pair[slot]:
                    if kind_slot in ("param", "buffer"):
                        if not self._binding_shares_arena(obj, self.slot_arenas[slot]):
                            return False
                        if fast:
                            break
        return True

    def verify_residency(self) -> dict[str, Any]:
        """Verify non-block scaffolding, resident prefix blocks, slot arenas, and slot bindings remain valid on ``self.device``."""
        evicted_non_block: list[str] = []
        evicted_blocks: list[int] = []
        for name, child in self.dm.named_children():
            if name not in self._block_container_attrs:
                if not self._same_device(_first_module_device(child)):
                    evicted_non_block.append(name)
        for pname, p in self.dm._parameters.items():
            if p is not None and not self._same_device(getattr(getattr(p, "data", p), "device", None)):
                evicted_non_block.append(f"param:{pname}")
        for bname, buf in self.dm._buffers.items():
            if buf is not None and not self._same_device(getattr(buf, "device", None)):
                evicted_non_block.append(f"buffer:{bname}")

        res_n = min(self.keep, self.n_blocks)
        for i in range(res_n):
            if not self._same_device(_first_module_device(self._blocks[i])):
                evicted_blocks.append(i)

        slot_ok = all(self._same_device(a.device) for a in self.slot_arenas)
        slot_bindings_ok = self._check_slot_bindings_ok(fast=False)
        ok = not evicted_non_block and not evicted_blocks and slot_ok and slot_bindings_ok
        return {
            "ok": bool(ok),
            "device": str(self.device),
            "evicted_non_block": evicted_non_block,
            "evicted_blocks": evicted_blocks,
            "slot_arenas_ok": bool(slot_ok),
            "slot_bindings_ok": bool(slot_bindings_ok),
            "rebind_count": int(getattr(self, "_rebind_count", 0)),
        }

    @_serialized
    def ensure_resident(self, *, rebind: bool | None = None) -> dict[str, Any]:
        """Fast O(1) residency check; auto-rebind or raise RuntimeError if an external loader evicted blocks."""
        if self.device.type == "cpu":
            return {"ok": True, "rebound": False, "rebind_count": int(self._rebind_count)}

        res_n = min(self.keep, self.n_blocks)
        fast_evicted = False
        if res_n > 0:
            if not self._same_device(_first_module_device(self._blocks[0])) or not self._same_device(
                _first_module_device(self._blocks[res_n - 1])
            ):
                fast_evicted = True
        if not fast_evicted:
            non_blocks = [c for n, c in self.dm.named_children() if n not in self._block_container_attrs]
            if non_blocks:
                if not self._same_device(_first_module_device(non_blocks[0])) or not self._same_device(
                    _first_module_device(non_blocks[-1])
                ):
                    fast_evicted = True
        if not fast_evicted and self.slot_arenas:
            if not all(self._same_device(a.device) for a in self.slot_arenas):
                fast_evicted = True
        if not fast_evicted and not self._check_slot_bindings_ok(fast=True):
            fast_evicted = True

        if not fast_evicted:
            return {"ok": True, "rebound": False, "rebind_count": int(self._rebind_count)}

        report = self.verify_residency()
        if report["ok"]:
            return {"ok": True, "rebound": False, "rebind_count": int(self._rebind_count)}

        do_rebind = self.auto_rebind if rebind is None else bool(rebind)
        if self.strict_residency or not do_rebind:
            raise RuntimeError(
                f"FixedSlotBlockStreamer residency lost on {self.device}: "
                f"evicted_blocks={report['evicted_blocks']} evicted_non_block={report['evicted_non_block']} "
                f"slot_arenas_ok={report['slot_arenas_ok']} slot_bindings_ok={report['slot_bindings_ok']}"
            )

        with self.runtime.device_context(self.device):
            if report["evicted_non_block"]:
                for name, child in self.dm.named_children():
                    if name not in self._block_container_attrs:
                        _move_module_to_device(child, self.device)
                for pname, p in list(self.dm._parameters.items()):
                    if p is not None:
                        moved = _move_tensor_obj(p.data, self.device)
                        if moved is not p.data:
                            self.dm._parameters[pname] = torch.nn.Parameter(moved, requires_grad=False)
                for bname, buf in list(self.dm._buffers.items()):
                    if buf is not None:
                        moved = _move_tensor_obj(buf, self.device)
                        if moved is not buf:
                            self.dm._buffers[bname] = moved
            for idx in report["evicted_blocks"]:
                _move_module_to_device(self._blocks[idx], self.device)
            if self.keep < self.n_blocks and self.slot_bytes > 0:
                if not report["slot_arenas_ok"] or not self.slot_arenas:
                    self.slot_arenas = [
                        torch.empty(self.slot_bytes, dtype=torch.uint8, device=self.device),
                        torch.empty(self.slot_bytes, dtype=torch.uint8, device=self.device),
                    ]
                if self.slot_arenas and (not report["slot_arenas_ok"] or not report["slot_bindings_ok"]):
                    if self.granularity == StreamingGranularity.BLOCK:
                        for i in range(self.keep, self.n_blocks):
                            self.slot_bindings[i] = self._build_block_slot_bindings(self._block_specs[i])
                    else:
                        for gid in range(len(self._stream_groups)):
                            self.group_slot_bindings[gid] = self._build_block_slot_bindings(self._group_specs[gid])
                if report["evicted_non_block"] or report["evicted_blocks"] or not report["slot_bindings_ok"]:
                    self.restore_host_refs()
            self._prefetched_idx = None
            self._active_group_id = None
            self._prefetched_group_id = None

        self._rebind_count += 1
        warnings.warn(
            f"FixedSlotBlockStreamer auto-rebound evicted modules to {self.device} "
            f"(evicted_blocks={len(report['evicted_blocks'])}, evicted_non_block={report['evicted_non_block']}, "
            f"slot_bindings_ok={report['slot_bindings_ok']}, rebind_count={self._rebind_count}).",
            RuntimeWarning,
            stacklevel=2,
        )
        return {
            "ok": True,
            "rebound": True,
            "evicted_blocks": report["evicted_blocks"],
            "evicted_non_block": report["evicted_non_block"],
            "slot_bindings_ok": report["slot_bindings_ok"],
            "rebind_count": int(self._rebind_count),
        }

    def _install_generic_block_hooks(self) -> None:
        streamer = self
        n_blocks = self.n_blocks
        keep = self.keep

        def _make_pre(blk_idx: int):
            slot = blk_idx % 2

            def _pre(_mod, _inputs):
                with streamer.runtime.device_context(streamer.device):
                    compute_stream = (
                        streamer.runtime.current_stream(streamer.device) if streamer.has_streams else None
                    )
                    if blk_idx == keep and streamer._prefetched_idx is not None:
                        if streamer.has_streams and streamer.copy_stream is not None:
                            streamer.copy_stream.synchronize()
                        streamer._prefetched_idx = None
                    if blk_idx == keep or streamer._prefetched_idx != blk_idx:
                        streamer._fill_slot(blk_idx, slot)
                    if streamer.has_streams and compute_stream is not None:
                        compute_stream.wait_event(streamer.ev_h2d_done[slot])
                    if blk_idx + 1 < n_blocks:
                        streamer._fill_slot(blk_idx + 1, (blk_idx + 1) % 2)
                        streamer._prefetched_idx = blk_idx + 1
                    else:
                        streamer._prefetched_idx = None
                    streamer._bind_slot(blk_idx, slot)

            return _pre

        def _make_post(blk_idx: int):
            slot = blk_idx % 2

            def _post(_mod, _inputs, output):
                if streamer.has_streams:
                    with streamer.runtime.device_context(streamer.device):
                        compute_stream = streamer.runtime.current_stream(streamer.device)
                        if compute_stream is not None:
                            streamer.ev_compute_done[slot].record(compute_stream)
                if blk_idx + 1 == n_blocks:
                    streamer._prefetched_idx = None
                    streamer.restore_host_refs()
                return output

            return _post

        for idx in range(keep, n_blocks):
            blk = self._blocks[idx]
            self._generic_hook_handles.append(blk.register_forward_pre_hook(_make_pre(idx)))
            self._generic_hook_handles.append(blk.register_forward_hook(_make_post(idx), always_call=True))

    def _estimate_block_pack_bytes(self, blk: torch.nn.Module) -> int:
        cursor = 0

        def _add(t: torch.Tensor) -> None:
            nonlocal cursor
            nbytes = int(t.numel()) * int(t.element_size())
            cursor = _align_up(cursor, self.align_bytes) + nbytes

        def _measure_obj(tensor_obj: Any) -> None:
            if _is_quantized_tensor(tensor_obj):
                _add(tensor_obj._qdata)
                for _fn, val in _iter_params_fields(tensor_obj._params):
                    if torch.is_tensor(val):
                        _add(val)
            elif torch.is_tensor(tensor_obj):
                _add(tensor_obj)

        for sub in blk.modules():
            for p in sub._parameters.values():
                if p is not None:
                    t_obj = p if (_is_quantized_tensor(p) and not _is_quantized_tensor(p.data)) else p.data
                    _measure_obj(t_obj)
            for b in sub._buffers.values():
                if b is not None:
                    _measure_obj(b)
            adapters = getattr(sub, "_lora_adapters", None)
            if isinstance(adapters, list):
                for d, u, _, _ in adapters:
                    _add(d)
                    _add(u)
            deltas = getattr(sub, "_delta_adapters", None)
            if isinstance(deltas, list):
                for dw, db, _, _ in deltas:
                    if dw is not None:
                        _add(dw)
                    if db is not None:
                        _add(db)
            w_ov = getattr(sub, "_weight_override", None)
            if torch.is_tensor(w_ov):
                _add(w_ov)
        return _align_up(max(1, cursor), self.align_bytes)

    def _pack_single_block(
        self,
        blk_idx: int,
        blk: torch.nn.Module,
        *,
        pin_memory: bool = False,
        collect_mmap_spans: bool = False,
    ) -> tuple[
        int,
        torch.Tensor,
        int,
        list[tuple[torch.nn.Module, str, str, dict[str, Any]]],
        bool,
        list[tuple[int, int]],
    ]:
        return self._pack_modules(
            blk_idx,
            (blk,),
            pin_memory=pin_memory,
            collect_mmap_spans=collect_mmap_spans,
        )

    def _pack_modules(
        self,
        unit_idx: int,
        mods: Sequence[torch.nn.Module],
        *,
        pin_memory: bool = False,
        collect_mmap_spans: bool = False,
    ) -> tuple[
        int,
        torch.Tensor,
        int,
        list[tuple[torch.nn.Module, str, str, dict[str, Any]]],
        bool,
        list[tuple[int, int]],
    ]:
        cursor = 0
        entries: list[tuple[torch.Tensor, int, int]] = []
        specs: list[tuple[torch.nn.Module, str, str, dict[str, Any]]] = []

        def add_tensor(t: torch.Tensor) -> tuple[int, tuple[int, ...], torch.dtype, int]:
            nonlocal cursor
            nbytes = int(t.numel()) * int(t.element_size())
            off = _align_up(cursor, self.align_bytes)
            entries.append((t, off, nbytes))
            cursor = off + nbytes
            return off, tuple(t.shape), t.dtype, nbytes

        def collect_spec(sub: torch.nn.Module, kind_slot: str, name: str, tensor_obj: Any) -> None:
            if _is_quantized_tensor(tensor_obj):
                q_off, q_shape, q_dtype, q_nb = add_tensor(tensor_obj._qdata)
                pcls = type(tensor_obj._params)
                ptensors = []
                pstatic = {}
                for fn, val in _iter_params_fields(tensor_obj._params):
                    if torch.is_tensor(val):
                        ptensors.append((fn, add_tensor(val)))
                    else:
                        pstatic[fn] = val
                specs.append((sub, kind_slot, name, {
                    "kind": "qtensor", "q": (q_off, q_shape, q_dtype, q_nb),
                    "qtensor_cls": type(tensor_obj),
                    "layout_cls": tensor_obj._layout_cls, "pcls": pcls,
                    "ptensors": ptensors, "pstatic": pstatic,
                }))
            else:
                t_off, t_shape, t_dtype, t_nb = add_tensor(tensor_obj)
                specs.append((sub, kind_slot, name, {
                    "kind": "tensor", "t": (t_off, t_shape, t_dtype, t_nb),
                }))

        seen_subs: set[int] = set()
        for root in mods:
            for sub in root.modules():
                if id(sub) in seen_subs:
                    continue
                seen_subs.add(id(sub))
                for pname, p in list(sub._parameters.items()):
                    if p is not None:
                        t_obj = p if (_is_quantized_tensor(p) and not _is_quantized_tensor(p.data)) else p.data
                        collect_spec(sub, "param", pname, t_obj)
                for bname, b in list(sub._buffers.items()):
                    if b is not None:
                        collect_spec(sub, "buffer", bname, b)
                adapters = getattr(sub, "_lora_adapters", None)
                if isinstance(adapters, list) and adapters:
                    items = [
                        (add_tensor(d), add_tensor(u), float(eff_scale), slc)
                        for d, u, eff_scale, slc in adapters
                    ]
                    specs.append((sub, "attr", "_lora_adapters", {"kind": "lora_adapters", "items": items}))
                deltas = getattr(sub, "_delta_adapters", None)
                if isinstance(deltas, list) and deltas:
                    d_items = [
                        (
                            add_tensor(dw) if dw is not None else None,
                            add_tensor(db) if db is not None else None,
                            float(eff_scale),
                            slc,
                        )
                        for dw, db, eff_scale, slc in deltas
                    ]
                    specs.append((sub, "attr", "_delta_adapters", {"kind": "delta_adapters", "items": d_items}))
                w_ov = getattr(sub, "_weight_override", None)
                if torch.is_tensor(w_ov):
                    ov_off, ov_shape, ov_dtype, ov_nb = add_tensor(w_ov)
                    specs.append((sub, "attr", "_weight_override", {"kind": "tensor", "t": (ov_off, ov_shape, ov_dtype, ov_nb)}))

        blk_bytes = _align_up(max(1, cursor), self.align_bytes)
        did_pin = False
        if pin_memory and self._exact_pin_pool is not None:
            prev_reg = self._exact_pin_pool.registered_bytes
            packed = self._exact_pin_pool.alloc_pinned(blk_bytes, pin=True)
            did_pin = bool(self._exact_pin_pool.registered_bytes > prev_reg)
        else:
            packed = torch.empty(blk_bytes, dtype=torch.uint8, device="cpu")
        release_spans: list[tuple[int, int]] = []
        for src_t, off, nbytes in entries:
            if nbytes > 0:
                if collect_mmap_spans and src_t.device.type == "cpu" and nbytes >= mmap.PAGESIZE:
                    release_spans.append((int(src_t.data_ptr()), int(nbytes)))
                tc = src_t.detach()
                if tc.device.type != "cpu":
                    tc = tc.cpu()
                if not tc.is_contiguous():
                    tc = tc.contiguous()
                packed[off : off + nbytes].copy_(tc.reshape(-1).view(torch.uint8))
                del tc
        entries.clear()
        if pin_memory and not did_pin and self.device.type not in ("cpu", "cuda"):
            packed, did_pin = self.host_mem.pin_tensor(packed, headroom_bytes=2 * (1024**3))
        return unit_idx, packed, blk_bytes, specs, did_pin, release_spans

    def _build_arena_bindings(
        self, arena: torch.Tensor, specs_list: list[tuple[torch.nn.Module, str, str, dict[str, Any]]]
    ) -> list[tuple[torch.nn.Module, str, str, Any]]:
        bindings: list[tuple[torch.nn.Module, str, str, Any]] = []
        for sub, kind_slot, name, sp in specs_list:
            if sp["kind"] == "tensor":
                off, shape, dtype, nbytes = sp["t"]
                v = arena[off : off + nbytes].view(dtype).reshape(shape)
                obj = torch.nn.Parameter(v, requires_grad=False) if kind_slot == "param" else v
            elif sp["kind"] == "lora_adapters":
                obj = []
                for d_spec, u_spec, eff_scale, slc in sp["items"]:
                    d_off, d_shape, d_dtype, d_nb = d_spec
                    u_off, u_shape, u_dtype, u_nb = u_spec
                    dv = arena[d_off : d_off + d_nb].view(d_dtype).reshape(d_shape)
                    uv = arena[u_off : u_off + u_nb].view(u_dtype).reshape(u_shape)
                    obj.append((dv, uv, eff_scale, slc))
            elif sp["kind"] == "delta_adapters":
                obj = []
                for dw_spec, db_spec, eff_scale, slc in sp["items"]:
                    dwv = (
                        arena[dw_spec[0] : dw_spec[0] + dw_spec[3]].view(dw_spec[2]).reshape(dw_spec[1])
                        if dw_spec is not None
                        else None
                    )
                    dbv = (
                        arena[db_spec[0] : db_spec[0] + db_spec[3]].view(db_spec[2]).reshape(db_spec[1])
                        if db_spec is not None
                        else None
                    )
                    obj.append((dwv, dbv, eff_scale, slc))
            else:
                q_off, q_shape, q_dtype, q_nb = sp["q"]
                qv = arena[q_off : q_off + q_nb].view(q_dtype).reshape(q_shape)
                pkw = dict(sp["pstatic"])
                for fn, (poff, pshape, pdtype, pnb) in sp["ptensors"]:
                    pkw[fn] = arena[poff : poff + pnb].view(pdtype).reshape(pshape)
                pobj = sp["pcls"](**pkw)
                qt_cls = sp.get("qtensor_cls")
                if kind_slot == "param" and qt_cls is torch.nn.Parameter:
                    obj = torch.nn.Parameter(qv, requires_grad=False)
                    obj._qdata = qv  # type: ignore[attr-defined]
                    obj._layout_cls = sp["layout_cls"]  # type: ignore[attr-defined]
                    obj._params = pobj  # type: ignore[attr-defined]
                else:
                    if not (
                        isinstance(qt_cls, type)
                        and issubclass(qt_cls, torch.Tensor)
                        and qt_cls is not torch.Tensor
                        and qt_cls is not torch.nn.Parameter
                    ):
                        from comfy_kitchen.tensor.base import QuantizedTensor as qt_cls
                    qt = qt_cls(qv, sp["layout_cls"], pobj)
                    if kind_slot == "param":
                        obj = torch.nn.Parameter(qt, requires_grad=False)
                        obj._params = pobj
                    else:
                        obj = qt
            bindings.append((sub, kind_slot, name, obj))
        return bindings

    @staticmethod
    def _apply_bindings(
        bindings: list[tuple[torch.nn.Module, str, str, Any]],
        *,
        slot_bound: bool = False,
    ) -> None:
        wrappers = {}
        for sub, kind_slot, name, obj in bindings:
            if kind_slot == "param":
                sub._parameters[name] = (
                    obj if isinstance(obj, torch.nn.Parameter) else torch.nn.Parameter(obj, requires_grad=False)
                )
            elif kind_slot == "buffer":
                sub._buffers[name] = obj
            else:
                setattr(sub, name, list(obj) if isinstance(obj, list) else obj)
            if hasattr(sub, "_sync_base_tensors"):
                wrappers[id(sub)] = sub
        # The bias and auxiliary buffers can follow the weight in the same
        # batch. Publish only after all components point to the new arena.
        for sub in wrappers.values():
            sub._sync_base_tensors()
            sub._orbit_streamed_slot_bound = bool(slot_bound)
            if hasattr(sub, "_invalidate_bypass_caches"):
                sub._invalidate_bypass_caches()

    @contextmanager
    def edit_weights(self):
        """Repack once per outer edit, including nested loader/adapter calls."""
        with self._lock:
            if self._active or self._closed:
                raise RuntimeError("Cannot edit weights during forward or after close")
            if self.granularity != StreamingGranularity.BLOCK:
                raise RuntimeError("Apply adapters before constructing a grouped streamer")
            if getattr(self, "_editing", False):
                yield
                return
            self.restore_host_refs()
            self._editing = True
            try:
                yield
            finally:
                self._editing = False
                self.refresh_offloaded_blocks()

    def _build_block_slot_bindings(
        self, specs_list: list[tuple[torch.nn.Module, str, str, dict[str, Any]]]
    ) -> list[list[tuple[torch.nn.Module, str, str, Any]]]:
        return [self._build_arena_bindings(self.slot_arenas[s], specs_list) for s in (0, 1)]

    @_serialized
    def refresh_offloaded_blocks(self, block_indices: Any = None) -> None:
        """Repack CPU offloaded blocks into host_packed in-place after external weight mutations."""
        self.dm._orbit_weight_epoch = int(getattr(self.dm, "_orbit_weight_epoch", 0)) + 1
        self._prefetched_idx = None
        if self.keep >= self.n_blocks:
            return
        if self.has_streams:
            with self.runtime.device_context(self.device):
                if self.copy_stream is not None:
                    self.copy_stream.synchronize()
                for event in self.ev_compute_done:
                    event.synchronize()
                cur = self.runtime.current_stream(self.device)
                if cur is not None:
                    cur.synchronize()
                    for ev in self.ev_compute_done:
                        ev.record(cur)
        targets = (
            [int(i) for i in block_indices if self.keep <= int(i) < self.n_blocks]
            if block_indices is not None
            else list(range(self.keep, self.n_blocks))
        )
        if not targets:
            return
        need_recarve = False
        rebuilt_indices: set[int] = set()
        for i in targets:
            prev = self.host_packed.get(i)
            # Always stage into a single-block temp buffer so in-place host_packed views are never overwritten mid-read
            _, tmp_packed, blk_bytes, specs, did_pin, _ = self._pack_single_block(
                i, self._blocks[i], pin_memory=bool(self.pinned_host and prev is None)
            )
            if prev is not None and int(prev.numel()) == int(tmp_packed.numel()):
                prev.copy_(tmp_packed)
                del tmp_packed
                target_buf = prev
            else:
                if self.pinned_host and not did_pin and self._exact_pin_pool is not None:
                    prev_reg = self._exact_pin_pool.registered_bytes
                    pinned = self._exact_pin_pool.alloc_pinned(blk_bytes, pin=True)
                    pinned.copy_(tmp_packed)
                    del tmp_packed
                    tmp_packed = pinned
                self.host_packed[i] = tmp_packed
                target_buf = tmp_packed
            host_views = self._build_arena_bindings(target_buf, specs)
            self._apply_bindings(host_views)
            self.orig_refs[i] = host_views
            self._block_specs[i] = specs
            self.block_nbytes[i] = blk_bytes
            rebuilt_indices.add(i)
            if blk_bytes > self.slot_bytes:
                self.slot_bytes = blk_bytes
                need_recarve = True
        if self.slot_bytes > 0 and (need_recarve or not self.slot_arenas):
            self.slot_arenas = [
                torch.empty(self.slot_bytes, dtype=torch.uint8, device=self.device),
                torch.empty(self.slot_bytes, dtype=torch.uint8, device=self.device),
            ]
            for i in range(self.keep, self.n_blocks):
                if i not in self._block_specs:
                    _, _, _, specs_i, _, _ = self._pack_single_block(i, self._blocks[i], pin_memory=False)
                    self._block_specs[i] = specs_i
                rebuilt_indices.add(i)
        if self.slot_arenas:
            for i in rebuilt_indices:
                self.slot_bindings[i] = self._build_block_slot_bindings(self._block_specs[i])

    def _fill_slot(self, blk_idx: int, slot: int) -> None:
        nb = self.block_nbytes[blk_idx]
        self.h2d_bytes_committed += int(nb)
        src = self.host_packed[blk_idx]
        dst = self.slot_arenas[slot][:nb]
        if self.has_streams and src.is_pinned():
            if self.copy_stream is None:
                raise RuntimeError("copy_stream is not initialized")
            self.copy_stream.wait_event(self.ev_compute_done[slot])
            with self.runtime.stream_context(self.copy_stream):
                dst.copy_(src, non_blocking=True)
            self.ev_h2d_done[slot].record(self.copy_stream)
        else:
            if self.has_streams:
                cur_stream = self.runtime.current_stream(self.device)
                cur_stream.wait_event(self.ev_compute_done[slot])
                dst.copy_(src)
                self.ev_h2d_done[slot].record(cur_stream)
            else:
                dst.copy_(src)

    def _bind_slot(self, blk_idx: int, slot: int) -> None:
        self._apply_bindings(self.slot_bindings[blk_idx][slot], slot_bound=True)

    @_serialized
    def restore_host_refs(self, *, include_unpartitioned: bool = True) -> None:
        if include_unpartitioned and self._unpartitioned_orig_refs:
            self._apply_bindings(self._unpartitioned_orig_refs)
        for refs in self.group_orig_refs.values():
            self._apply_bindings(refs)
        for refs in self.orig_refs.values():
            self._apply_bindings(refs)

    @_execution
    def run_single_block(self, idx: int, run_fn):
        """Run a single block (streamed via slot arena when idx >= keep, or directly when resident)."""
        blk_idx = int(idx)
        block = self._blocks[blk_idx]
        if blk_idx < self.keep or self.granularity != StreamingGranularity.BLOCK:
            return run_fn(blk_idx, block)
        with self.runtime.device_context(self.device):
            compute_stream = self.runtime.current_stream(self.device) if self.has_streams else None
            slot = blk_idx % 2
            self._fill_slot(blk_idx, slot)
            if self.has_streams and compute_stream is not None:
                compute_stream.wait_event(self.ev_h2d_done[slot])
            self._bind_slot(blk_idx, slot)
            self.streamed_blocks_executed += 1
            try:
                return run_fn(blk_idx, block)
            finally:
                if self.has_streams and compute_stream is not None:
                    self.ev_compute_done[slot].record(compute_stream)
                self._apply_bindings(self.orig_refs[blk_idx])

    @_execution
    def step_blocks(self, run_fn, *, start_idx: int = 0) -> None:
        """Execute run_fn(block_idx, block) for blocks[start_idx:] with 2-slot double-buffered prefetch."""
        self.ensure_resident()
        start = max(0, int(start_idx))
        first_stream = max(self.keep, start)
        if self.granularity != StreamingGranularity.BLOCK:
            try:
                with self.runtime.device_context(self.device):
                    compute_stream = self.runtime.current_stream(self.device) if self.has_streams else None
                    for i in range(start, self.n_blocks):
                        run_fn(i, self._blocks[i])
                    if self.has_streams and compute_stream is not None:
                        if self.copy_stream is not None:
                            compute_stream.wait_stream(self.copy_stream)
                        compute_stream.synchronize()
            finally:
                if self.keep < self.n_blocks:
                    self.restore_host_refs()
            return
        with self.runtime.device_context(self.device):
            compute_stream = self.runtime.current_stream(self.device) if self.has_streams else None
            try:
                if first_stream < self.n_blocks:
                    self._fill_slot(first_stream, first_stream % 2)
                for i in range(start, self.n_blocks):
                    block = self._blocks[i]
                    if i >= self.keep:
                        slot = i % 2
                        if self.has_streams and compute_stream is not None:
                            compute_stream.wait_event(self.ev_h2d_done[slot])
                        if i + 1 < self.n_blocks:
                            self._fill_slot(i + 1, (i + 1) % 2)
                        self._bind_slot(i, slot)
                        self.streamed_blocks_executed += 1
                        try:
                            run_fn(i, block)
                        finally:
                            if self.has_streams and compute_stream is not None:
                                self.ev_compute_done[slot].record(compute_stream)
                    else:
                        run_fn(i, block)
                if self.has_streams and first_stream < self.n_blocks and compute_stream is not None:
                    compute_stream.wait_stream(self.copy_stream)
                    compute_stream.synchronize()
            except BaseException:
                if self.has_streams:
                    if self.copy_stream is not None:
                        self.copy_stream.synchronize()
                    if compute_stream is not None:
                        compute_stream.synchronize()
                raise
            finally:
                if self.keep < self.n_blocks:
                    self.restore_host_refs()

    @_execution
    def _run_blocks_streamed(self, h, t_emb, mod_segments, layout, transformer_options):
        if self._orig_run_blocks is not None and self.keep < self.n_blocks and not self.slot_arenas:
            # Closed-streamer fallback if an external object_patch closure still references this method
            return self._orig_run_blocks(h, t_emb, mod_segments, layout, transformer_options)
        import comfy.ldm.minimax.model as mm_model

        opts = transformer_options if transformer_options is not None else {}
        with self.runtime.device_context(self.device):
            rope_freqs = mm_model.rope_rotation_table(self.dm.rope_freqs(layout.position_ids, h.device), h.dtype)
            blocks_replace = opts.get("patches_replace", {}).get("dit", {})

            def run_one(i: int, block: torch.nn.Module) -> None:
                nonlocal h
                opts["block_index"] = i
                if ("double_block", i) in blocks_replace:
                    def block_wrap(args):
                        return {
                            "img": block(
                                args["img"],
                                args["t_emb"],
                                args["mod_segments"],
                                args["rope_freqs"],
                                transformer_options=args["transformer_options"],
                                attention=args.get("attention"),
                            )
                        }

                    h = blocks_replace[("double_block", i)](
                        {
                            "img": h,
                            "t_emb": t_emb,
                            "mod_segments": mod_segments,
                            "rope_freqs": rope_freqs,
                            "layout": layout,
                            "transformer_options": opts,
                        },
                        {"original_block": block_wrap},
                    )["img"]
                else:
                    h = block(h, t_emb, mod_segments, rope_freqs, transformer_options=opts)

            self.step_blocks(run_one)
            return h

    def _remove_hooks(self) -> None:
        if getattr(self, "_forward_end_handle", None) is not None:
            self._forward_end_handle.remove()
            self._forward_end_handle = None
        if getattr(self, "_residency_hook_handle", None) is not None:
            try:
                self._residency_hook_handle.remove()
            except Exception:
                pass
            self._residency_hook_handle = None
        for handle in getattr(self, "_generic_hook_handles", ()):
            try:
                handle.remove()
            except Exception:
                pass
        if hasattr(self, "_generic_hook_handles"):
            self._generic_hook_handles.clear()
        self._prefetched_idx = None
        self._active_group_id = None
        self._prefetched_group_id = None
        if getattr(self, "dm", None) is not None and getattr(self.dm, "_orbit_block_streamer", None) is self:
            delattr(self.dm, "_orbit_block_streamer")
        if getattr(self, "_orig_run_blocks", None) is not None and getattr(self, "dm", None) is not None:
            if getattr(self.dm, "_orbit_step_cache_orig_run_blocks", None) == self._run_blocks_streamed:
                self.dm._orbit_step_cache_orig_run_blocks = self._orig_run_blocks
            elif getattr(self.dm, "_run_blocks", None) == self._run_blocks_streamed:
                self.dm._run_blocks = self._orig_run_blocks
            self._orig_run_blocks = None

    @_serialized
    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        if self._active or getattr(self, "_editing", False):
            raise RuntimeError("Cannot close a streamer from its active forward or weight edit")
        if self.has_streams and self.keep < self.n_blocks:
            with self.runtime.device_context(self.device):
                if self.copy_stream is not None:
                    self.copy_stream.synchronize()
                for event in self.ev_compute_done:
                    event.synchronize()
                cur = self.runtime.current_stream(self.device)
                if cur is not None:
                    cur.synchronize()
        pin_pool = getattr(self, "_exact_pin_pool", None)
        if pin_pool is not None:
            pin_pool.unregister_all()
            if pin_pool.registered_bytes:
                raise RuntimeError("Host buffers still registered; retry streamer close")
        self.restore_host_refs()
        self._remove_hooks()
        self._closed = True
        self.slot_bindings.clear()
        self.group_slot_bindings.clear()
        self.slot_arenas.clear()
        self.host_packed.clear()
        self.group_host_packed.clear()
        self.block_nbytes.clear()
        self.group_nbytes.clear()
        self.orig_refs.clear()
        self.group_orig_refs.clear()
        self._unpartitioned_orig_refs.clear()
        self._stream_groups.clear()
        if isinstance(getattr(self, "_block_specs", None), dict):
            self._block_specs.clear()
        if isinstance(getattr(self, "_group_specs", None), dict):
            self._group_specs.clear()
        self._blocks = []
        self._adapter = None
        self.dm = None

    def __enter__(self) -> "FixedSlotBlockStreamer":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

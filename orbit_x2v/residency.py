"""3-tier weight residency planner, file-backed safetensors reader, and bounded host staging pool."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
import json
import logging
import mmap
import os
from pathlib import Path
import struct
import threading
from typing import Any, Iterable, Mapping

import torch

logger = logging.getLogger(__name__)

_GIB = float(1024**3)

_SAFETENSORS_DTYPE_MAP: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
if hasattr(torch, "float8_e4m3fn"):
    _SAFETENSORS_DTYPE_MAP["F8_E4M3"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e5m2"):
    _SAFETENSORS_DTYPE_MAP["F8_E5M2"] = torch.float8_e5m2


class ResidencyTier(str, Enum):
    """Placement tier for a model weight unit across GPU, Host RAM, and disk storage."""

    GPU_RESIDENT = "gpu_resident"
    HOST_POOL = "host_pool"
    FILE_BACKED = "file_backed"


class WeightReaderBackend(str, Enum):
    """Read strategy for file-backed safetensors weight access."""

    MMAP = "mmap"
    PREAD = "pread"
    O_DIRECT = "o_direct"


def detect_available_host_ram_gib() -> float:
    """Best-effort available Host RAM in GiB using ``/proc/meminfo`` with ``psutil`` fallback."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            avail_kib: int | None = None
            free_kib: int | None = None
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    avail_kib = int(line.split()[1])
                    break
                if line.startswith("MemFree:"):
                    free_kib = int(line.split()[1])
            chosen_kib = avail_kib if avail_kib is not None else free_kib
            if chosen_kib is not None and chosen_kib >= 0:
                return float(chosen_kib * 1024) / _GIB
        except Exception:
            pass
    try:
        import psutil

        return float(psutil.virtual_memory().available) / _GIB
    except Exception:
        return 0.0


@dataclass(frozen=True)
class ResidencyBudget:
    """Hardware memory constraints governing 3-tier weight placement."""

    vram_budget_gib: float
    host_ram_budget_gib: float | None = None
    pinned_ram_cap_gib: float | None = None
    staging_pool_gib: float | None = None

    def effective_host_budget_bytes(self) -> int:
        if self.host_ram_budget_gib is not None:
            return max(0, int(float(self.host_ram_budget_gib) * _GIB))
        avail = detect_available_host_ram_gib()
        if avail <= 0.0:
            return int(16.0 * _GIB)
        return max(0, int(max(0.0, avail - 2.0) * _GIB))


@dataclass(frozen=True)
class WeightUnitSpec:
    """Declarative footprint and priority for one weight unit (block, expert, or tensor group)."""

    name: str
    nbytes: int
    priority: int = 0
    file_backed_available: bool = True


@dataclass(frozen=True)
class WeightResidencyPlan:
    """Output of :func:`plan_weight_residency` detailing tier assignments and byte totals."""

    assignments: dict[str, ResidencyTier]
    gpu_bytes: int
    host_pool_bytes: int
    file_backed_bytes: int
    budget_gib: dict[str, float]


def plan_weight_residency(
    units: Iterable[WeightUnitSpec],
    budget: ResidencyBudget,
) -> WeightResidencyPlan:
    """Greedily place weight units into GPU, bounded Host RAM, and file-backed NVMe tiers."""
    vram_cap = max(0, int(float(budget.vram_budget_gib) * _GIB))
    host_cap = budget.effective_host_budget_bytes()
    ordered = sorted(units, key=lambda u: (-int(u.priority), u.name))

    assignments: dict[str, ResidencyTier] = {}
    gpu_used = 0
    host_used = 0
    file_used = 0

    for u in ordered:
        nb = max(0, int(u.nbytes))
        if gpu_used + nb <= vram_cap:
            assignments[u.name] = ResidencyTier.GPU_RESIDENT
            gpu_used += nb
        elif host_used + nb <= host_cap:
            assignments[u.name] = ResidencyTier.HOST_POOL
            host_used += nb
        elif u.file_backed_available:
            assignments[u.name] = ResidencyTier.FILE_BACKED
            file_used += nb
        else:
            raise MemoryError(
                f"Weight unit {u.name!r} ({nb / _GIB:.2f} GiB) exceeds GPU ({vram_cap / _GIB:.2f} GiB) "
                f"and Host RAM ({host_cap / _GIB:.2f} GiB) budgets without file-backed backing."
            )

    return WeightResidencyPlan(
        assignments=assignments,
        gpu_bytes=gpu_used,
        host_pool_bytes=host_used,
        file_backed_bytes=file_used,
        budget_gib={
            "vram_budget_gib": float(vram_cap) / _GIB,
            "host_ram_budget_gib": float(host_cap) / _GIB,
        },
    )


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    if nbytes <= 0:
        return b""
    chunks: list[bytes] = []
    remaining = int(nbytes)
    cur_off = int(offset)
    # Indexing owns a private fd and read_tensor serializes shared fd access.
    pread = getattr(os, "pread", None)
    if pread is None:
        os.lseek(fd, cur_off, os.SEEK_SET)
    while remaining > 0:
        if pread is not None:
            chunk = pread(fd, remaining, cur_off)
        else:
            chunk = os.read(fd, min(remaining, 64 * 1024 * 1024))
        if not chunk:
            raise EOFError(
                f"Unexpected EOF reading {nbytes} bytes at offset {offset} (remaining={remaining})"
            )
        chunks.append(chunk)
        got = len(chunk)
        remaining -= got
        cur_off += got
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


@dataclass(frozen=True)
class SafetensorsTensorMeta:
    """Byte-offset and shape metadata for one tensor inside a safetensors shard."""

    name: str
    shard_path: Path
    dtype_str: str
    torch_dtype: torch.dtype
    shape: tuple[int, ...]
    file_offset: int
    nbytes: int


class SafetensorsShardIndex:
    """Header-only zero-tensor-materialization index over one or more ``.safetensors`` files."""

    def __init__(self, source: str | Path | Iterable[str | Path]) -> None:
        self.shard_paths = self._discover_shards(source)
        self.tensors: dict[str, SafetensorsTensorMeta] = {}
        self.shard_metadata: dict[Path, dict[str, str]] = {}

        for sp in self.shard_paths:
            self._index_single_shard(sp)

    @staticmethod
    def _discover_shards(source: str | Path | Iterable[str | Path]) -> list[Path]:
        if isinstance(source, (str, Path)):
            p = Path(source).resolve()
            if p.is_file():
                if p.name.endswith(".safetensors.index.json"):
                    idx_data = json.loads(p.read_text(encoding="utf-8"))
                    wmap = idx_data.get("weight_map", {})
                    names = sorted(set(str(v) for v in wmap.values()))
                    if not names:
                        raise ValueError(f"Empty weight_map in safetensors index: {p}")
                    return [(p.parent / n).resolve() for n in names]
                return [p]
            if p.is_dir():
                idx_files = sorted(p.glob("*.safetensors.index.json"))
                if idx_files:
                    return SafetensorsShardIndex._discover_shards(idx_files[0])
                shards = sorted(p.glob("*.safetensors"))
                if not shards:
                    raise FileNotFoundError(f"No .safetensors files found in directory: {p}")
                return [s.resolve() for s in shards]
            raise FileNotFoundError(f"Safetensors source does not exist: {p}")

        paths = [Path(x).resolve() for x in source]
        if not paths:
            raise ValueError("SafetensorsShardIndex requires at least one shard path")
        for p in paths:
            if not p.is_file():
                raise FileNotFoundError(f"Safetensors shard not found: {p}")
        return paths

    def _index_single_shard(self, shard_path: Path) -> None:
        fd = os.open(shard_path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            raw_len = _pread_exact(fd, 8, 0)
            (header_len,) = struct.unpack("<Q", raw_len)
            if header_len <= 0 or header_len > 256 * 1024 * 1024:
                raise ValueError(f"Invalid safetensors header length {header_len} in {shard_path}")
            header_bytes = _pread_exact(fd, int(header_len), 8)
        finally:
            os.close(fd)

        header = json.loads(header_bytes.decode("utf-8"))
        data_base = 8 + int(header_len)
        meta_raw = header.pop("__metadata__", None)
        if isinstance(meta_raw, Mapping):
            self.shard_metadata[shard_path] = {str(k): str(v) for k, v in meta_raw.items()}
        else:
            self.shard_metadata[shard_path] = {}

        for name, spec in header.items():
            dtype_str = str(spec["dtype"]).upper()
            if dtype_str not in _SAFETENSORS_DTYPE_MAP:
                raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {name!r} in {shard_path}")
            shape = tuple(int(d) for d in spec["shape"])
            start_off, end_off = (int(spec["data_offsets"][0]), int(spec["data_offsets"][1]))
            if end_off < start_off:
                raise ValueError(f"Invalid data_offsets {(start_off, end_off)} for {name!r}")
            self.tensors[str(name)] = SafetensorsTensorMeta(
                name=str(name),
                shard_path=shard_path,
                dtype_str=dtype_str,
                torch_dtype=_SAFETENSORS_DTYPE_MAP[dtype_str],
                shape=shape,
                file_offset=data_base + start_off,
                nbytes=end_off - start_off,
            )

    def keys(self) -> list[str]:
        return list(self.tensors.keys())

    def tensor_meta(self, name: str) -> SafetensorsTensorMeta:
        if name not in self.tensors:
            raise KeyError(f"Tensor {name!r} not found in safetensors index")
        return self.tensors[name]

    def total_bytes(self) -> int:
        return sum(m.nbytes for m in self.tensors.values())

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.tensors.keys() if k.startswith(prefix)]


class FileBackedWeightReader:
    """On-demand tensor reader over indexed safetensors shards without full ``state_dict`` load."""

    def __init__(
        self,
        source: str | Path | Iterable[str | Path] | SafetensorsShardIndex,
        *,
        backend: WeightReaderBackend | str = WeightReaderBackend.PREAD,
        drop_page_cache: bool = False,
        allow_fallback: bool = True,
    ) -> None:
        self.index = source if isinstance(source, SafetensorsShardIndex) else SafetensorsShardIndex(source)
        req_backend = WeightReaderBackend(backend)
        self.requested_backend = req_backend
        if req_backend == WeightReaderBackend.O_DIRECT:
            if not allow_fallback:
                raise NotImplementedError(
                    "Linux O_DIRECT backend is deferred until Page Cache bottleneck evidence is established; "
                    "use backend='pread' or backend='mmap'."
                )
            logger.warning(
                "WeightReaderBackend.O_DIRECT is deferred; falling back to 'pread' with drop_page_cache=True."
            )
            self.backend = WeightReaderBackend.PREAD
            self.drop_page_cache = True
        else:
            self.backend = req_backend
            self.drop_page_cache = bool(drop_page_cache)

        self._fds: dict[Path, int] = {}
        self._mmaps: dict[Path, mmap.mmap] = {}
        self._lock = threading.RLock()
        self.bytes_read = 0
        self.tensors_read = 0

    def keys(self) -> list[str]:
        return self.index.keys()

    def tensor_meta(self, name: str) -> SafetensorsTensorMeta:
        return self.index.tensor_meta(name)

    def total_bytes(self) -> int:
        return self.index.total_bytes()

    def _get_fd(self, shard_path: Path) -> int:
        fd = self._fds.get(shard_path)
        if fd is None:
            fd = os.open(shard_path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            self._fds[shard_path] = fd
        return fd

    def _get_mmap(self, shard_path: Path) -> mmap.mmap:
        mm_obj = self._mmaps.get(shard_path)
        if mm_obj is None:
            fd = self._get_fd(shard_path)
            mm_obj = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            self._mmaps[shard_path] = mm_obj
        return mm_obj

    def read_tensor(self, name: str, *, device: str | torch.device = "cpu") -> torch.Tensor:
        """Read a single tensor by name directly from disk into CPU or target accelerator."""
        meta = self.index.tensor_meta(name)
        with self._lock:
            if meta.nbytes == 0:
                t = torch.empty(meta.shape, dtype=meta.torch_dtype)
            elif self.backend == WeightReaderBackend.MMAP:
                mm_obj = self._get_mmap(meta.shard_path)
                with memoryview(mm_obj)[meta.file_offset : meta.file_offset + meta.nbytes] as buf:
                    raw_copy = bytearray(buf)
                u8 = torch.frombuffer(raw_copy, dtype=torch.uint8)
                t = u8.view(meta.torch_dtype).reshape(meta.shape).clone()
            else:
                fd = self._get_fd(meta.shard_path)
                raw = bytearray(_pread_exact(fd, meta.nbytes, meta.file_offset))
                if self.drop_page_cache and meta.nbytes >= 4096:
                    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                        try:
                            os.posix_fadvise(fd, meta.file_offset, meta.nbytes, os.POSIX_FADV_DONTNEED)
                        except OSError:
                            pass
                u8 = torch.frombuffer(raw, dtype=torch.uint8)
                t = u8.view(meta.torch_dtype).reshape(meta.shape).clone()
            self.bytes_read += meta.nbytes
            self.tensors_read += 1

        target_dev = torch.device(device)
        if target_dev.type != "cpu":
            return t.to(device=target_dev)
        return t

    def load_tensors_by_prefix(
        self,
        prefix: str,
        *,
        device: str | torch.device = "cpu",
    ) -> dict[str, torch.Tensor]:
        """Materialize only tensors matching ``prefix``."""
        return {k: self.read_tensor(k, device=device) for k in self.index.keys_with_prefix(prefix)}

    def close(self) -> None:
        with self._lock:
            for mm_obj in self._mmaps.values():
                try:
                    mm_obj.close()
                except Exception:
                    pass
            self._mmaps.clear()
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()

    def __enter__(self) -> "FileBackedWeightReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _estimate_object_bytes(obj: Any) -> int:
    if torch.is_tensor(obj):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, torch.nn.Module):
        total = 0
        seen: set[int] = set()
        for sub in obj.modules():
            for p in getattr(sub, "_parameters", {}).values():
                if p is not None and id(p) not in seen:
                    seen.add(id(p))
                    if torch.is_tensor(p.data):
                        total += int(p.data.numel()) * int(p.data.element_size())
            for b in getattr(sub, "_buffers", {}).values():
                if b is not None and id(b) not in seen and torch.is_tensor(b):
                    seen.add(id(b))
                    total += int(b.numel()) * int(b.element_size())
        return total
    if isinstance(obj, Mapping):
        return sum(_estimate_object_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(_estimate_object_bytes(v) for v in obj)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return len(obj)
    return 0


class BoundedHostStagingPool:
    """Thread-safe strict-cap LRU Host RAM staging pool for weights, blocks, and experts."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self._current_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def put(self, key: str, obj: Any, nbytes: int | None = None) -> bool:
        size = max(0, int(nbytes)) if nbytes is not None else _estimate_object_bytes(obj)
        with self._lock:
            if size > self.max_bytes:
                return False
            if key in self._entries:
                _, old_sz = self._entries.pop(key)
                self._current_bytes -= old_sz
            while self._entries and (self._current_bytes + size > self.max_bytes):
                _k, (_old_obj, ev_sz) = self._entries.popitem(last=False)
                self._current_bytes -= ev_sz
                self.evictions += 1
            self._entries[key] = (obj, size)
            self._current_bytes += size
            return True

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key, last=True)
            self.hits += 1
            return item[0]

    def evict(self, key: str) -> bool:
        with self._lock:
            item = self._entries.pop(key, None)
            if item is None:
                return False
            self._current_bytes -= item[1]
            self.evictions += 1
            return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._current_bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "current_bytes": int(self._current_bytes),
                "max_bytes": int(self.max_bytes),
                "entry_count": len(self._entries),
                "hits": int(self.hits),
                "misses": int(self.misses),
                "evictions": int(self.evictions),
            }


__all__ = [
    "BoundedHostStagingPool",
    "FileBackedWeightReader",
    "ResidencyBudget",
    "ResidencyTier",
    "SafetensorsShardIndex",
    "SafetensorsTensorMeta",
    "WeightReaderBackend",
    "WeightResidencyPlan",
    "WeightUnitSpec",
    "detect_available_host_ram_gib",
    "plan_weight_residency",
]

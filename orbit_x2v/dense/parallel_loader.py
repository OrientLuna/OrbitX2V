"""Parallel mmap + thread-pool safetensors loader for OrbitX2V."""

from __future__ import annotations

import json
import math
import mmap
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch


def _build_dtype_map() -> dict[str, torch.dtype]:
    mapping: dict[str, torch.dtype] = {
        "F64": torch.float64,
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    for key, attr in (
        ("U16", "uint16"),
        ("U32", "uint32"),
        ("U64", "uint64"),
        ("F8_E4M3", "float8_e4m3fn"),
        ("F8_E5M2", "float8_e5m2"),
    ):
        dt = getattr(torch, attr, None)
        if dt is not None:
            mapping[key] = dt
    return mapping


_SAFETENSORS_DTYPES = _build_dtype_map()


def read_safetensors_header(path: str | Path) -> tuple[dict[str, Any], int]:
    """Read only the 8-byte header size + JSON header from a .safetensors file."""
    p = Path(path)
    with p.open("rb") as fd:
        len_bytes = fd.read(8)
        if len(len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file (truncated header length): {p}")
        hdr_len = struct.unpack("<Q", len_bytes)[0]
        if hdr_len > p.stat().st_size - 8:
            raise ValueError(f"Invalid safetensors file (truncated header JSON): {p}")
        hdr_raw = fd.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"Invalid safetensors file (truncated header JSON): {p}")
    header = json.loads(hdr_raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header type in {p}: {type(header)}")
    return header, 8 + int(hdr_len)


def load_safetensors_parallel(
    path: str | Path,
    *,
    max_workers: int = 8,
    pin_memory: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load a .safetensors checkpoint into fresh CPU tensors via read-only mmap + thread pool.

    Returns ``(state_dict, metadata)`` matching ``comfy.utils.load_torch_file(..., return_metadata=True)``.
    """
    p = Path(path)
    header, data_start = read_safetensors_header(p)
    raw_meta = header.pop("__metadata__", None) or {}
    metadata = {str(k): str(v) for k, v in raw_meta.items()}

    items = list(header.items())
    if not items:
        return {}, metadata

    # Sort by ascending file offset so mmap reads follow physical disk layout cleanly.
    items.sort(key=lambda kv: int(kv[1]["data_offsets"][0]))

    out: dict[str, torch.Tensor] = {}
    payload_size = p.stat().st_size - data_start
    need_mmap = False
    for name, info in items:
        start, end = map(int, info["data_offsets"])
        shape = tuple(map(int, info["shape"]))
        dtype = _SAFETENSORS_DTYPES.get(info["dtype"])
        if dtype is None:
            raise ValueError(f"Unsupported safetensors dtype {info['dtype']!r} for {name!r}")
        if (not 0 <= start <= end <= payload_size or any(d < 0 for d in shape)
                or end - start != math.prod(shape) * dtype.itemsize):
            raise ValueError(f"Invalid tensor offsets or shape for {name!r}")
        need_mmap |= end > start

    if not need_mmap:
        for name, info in items:
            dtype = _SAFETENSORS_DTYPES[info["dtype"]]
            shape = tuple(int(d) for d in info["shape"])
            out[name] = torch.empty(shape, dtype=dtype, device="cpu")
        return out, metadata

    from ..pinned_memory import fadvise_sequential
    from .loader import detect_storage_kind

    workers = max(1, min(int(max_workers), len(items)))
    if detect_storage_kind(p) != "non_rotational":
        workers = 1
        fadvise_sequential(p)
    with p.open("rb") as fd:
        with mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            mv = memoryview(mm)
            try:
                def _load_one(kv: tuple[str, dict[str, Any]]) -> tuple[str, torch.Tensor]:
                    name, info = kv
                    dtype = _SAFETENSORS_DTYPES[info["dtype"]]
                    shape = tuple(int(d) for d in info["shape"])
                    start_off, end_off = info["data_offsets"]
                    nbytes = int(end_off) - int(start_off)
                    if nbytes == 0:
                        return name, torch.empty(shape, dtype=dtype, device="cpu")
                    buf = torch.empty(nbytes, dtype=torch.uint8, device="cpu")
                    with mv[data_start + int(start_off) : data_start + int(end_off)] as src:
                        with memoryview(buf.numpy()) as dst:
                            dst[:] = src
                    ten = buf.view(dtype)
                    ten = ten.view(*shape) if shape else ten.view(())
                    return name, ten

                if workers == 1:
                    results = [_load_one(kv) for kv in items]
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        results = list(pool.map(_load_one, items))
            finally:
                mv.release()

    use_pin = bool(pin_memory and torch.cuda.is_available())
    for name, ten in results:
        out[name] = ten.pin_memory() if (use_pin and ten.numel() > 0) else ten
    return out, metadata

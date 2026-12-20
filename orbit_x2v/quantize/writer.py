"""Incremental streaming safetensors writer, lossless ComfyUI sink, and atomic resume journal.

This module is strictly ComfyUI-free and imports ``torch`` lazily inside tensor helpers.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any

from .contracts import QuantizedLayerPayload, QuantSink

_ST_ALIGN = 8


def _torch_dtype_map() -> dict[Any, str]:
    import torch

    mapping: dict[Any, str] = {
        torch.float32: "F32",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.int32: "I32",
        torch.int64: "I64",
        torch.bool: "BOOL",
    }
    f8 = getattr(torch, "float8_e4m3fn", None)
    if f8 is not None:
        mapping[f8] = "F8_E4M3"
    f8_52 = getattr(torch, "float8_e5m2", None)
    if f8_52 is not None:
        mapping[f8_52] = "F8_E5M2"
    return mapping


def _tensor_to_raw_bytes(tensor: Any, dtype_override: str | None = None) -> tuple[str, list[int], bytes]:
    import torch

    t = tensor.detach().contiguous().cpu()
    dmap = _torch_dtype_map()
    if dtype_override is not None:
        st_dtype = str(dtype_override)
    else:
        if t.dtype not in dmap:
            raise TypeError(f"Unsupported tensor dtype for safetensors export: {t.dtype}")
        st_dtype = dmap[t.dtype]

    shape = [int(s) for s in t.shape]
    if t.numel() == 0:
        return st_dtype, shape, b""
    # reshape(-1) supports 0-D scalar tensors cleanly when viewing as uint8.
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
    return st_dtype, shape, raw


def json_to_u8_tensor(obj: dict[str, Any]) -> Any:
    """Serialize a dict as a 1-D UTF-8 ``uint8`` tensor for ComfyUI ``comfy_quant`` keys."""
    import torch

    data = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return torch.tensor(list(data), dtype=torch.uint8)


class IncrementalSafetensorsWriter:
    """Stream tensors directly to disk without holding a full ``state_dict`` in RAM.

    Writes raw tensor payloads sequentially into ``<out_path>.body.tmp``, then writes
    the safetensors header + body into ``<out_path>.tmp`` and atomically replaces
    ``out_path`` via ``os.replace``.
    """

    def __init__(self, out_path: Path | str) -> None:
        import secrets

        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        tok = f"{os.getpid()}.{secrets.token_hex(6)}"
        self._body_path = self.out_path.with_name(f".{self.out_path.name}.{tok}.body.tmp")
        self._final_tmp = self.out_path.with_name(f".{self.out_path.name}.{tok}.tmp")
        self._body_fh = open(self._body_path, "wb")
        self._offset = 0
        self._entries: dict[str, dict[str, Any]] = {}
        self._closed = False

    def write(self, name: str, tensor: Any, *, dtype: str | None = None) -> None:
        if self._closed:
            raise RuntimeError("IncrementalSafetensorsWriter is already closed")
        if name in self._entries:
            raise ValueError(f"Duplicate tensor key written to safetensors: {name!r}")
        st_dtype, shape, raw = _tensor_to_raw_bytes(tensor, dtype_override=dtype)
        start = self._offset
        if raw:
            self._body_fh.write(raw)
        end = start + len(raw)
        self._offset = end
        self._entries[name] = {
            "dtype": st_dtype,
            "shape": shape,
            "data_offsets": [start, end],
        }

    def finish(self, metadata: dict[str, str] | None = None) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("IncrementalSafetensorsWriter is already closed")
        self._body_fh.flush()
        self._body_fh.close()
        self._closed = True

        header: dict[str, Any] = {}
        if metadata:
            header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
        for k in sorted(self._entries):
            header[k] = self._entries[k]

        hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        pad = (-len(hdr_bytes)) % _ST_ALIGN
        if pad:
            hdr_bytes += b" " * pad

        copy_chunk = 16 * 1024 * 1024
        with open(self._final_tmp, "wb") as dst, open(self._body_path, "rb") as src:
            dst.write(struct.pack("<Q", len(hdr_bytes)))
            dst.write(hdr_bytes)
            while True:
                buf = src.read(copy_chunk)
                if not buf:
                    break
                dst.write(buf)
            dst.flush()
            os.fsync(dst.fileno())

        os.replace(self._final_tmp, self.out_path)
        try:
            self._body_path.unlink(missing_ok=True)
        except OSError:
            pass
        return {
            "path": str(self.out_path),
            "bytes": int(self.out_path.stat().st_size),
            "n_tensors": len(self._entries),
        }

    def abort(self) -> None:
        if not self._closed:
            try:
                self._body_fh.close()
            except OSError:
                pass
            self._closed = True
        for p in (self._body_path, self._final_tmp):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


class ComfyUILosslessSink(QuantSink):
    """Writes discrete quantized layer payloads losslessly into an incremental safetensors file."""

    def __init__(self, writer: IncrementalSafetensorsWriter, *, key_prefix: str = "") -> None:
        self.writer = writer
        self.key_prefix = str(key_prefix or "")
        self.layers_meta: dict[str, dict[str, Any]] = {}
        self.emitted_keys: set[str] = set()

    def _full_name(self, layer_name: str, suffix: str) -> str:
        base = layer_name
        if self.key_prefix and base.startswith(self.key_prefix):
            base = base[len(self.key_prefix):]
        return f"{base}.{suffix}"

    def emit(self, payload: QuantizedLayerPayload) -> None:
        clean_name = payload.layer_name
        if self.key_prefix and clean_name.startswith(self.key_prefix):
            clean_name = clean_name[len(self.key_prefix):]

        for suffix, val in payload.tensors.items():
            if isinstance(val, tuple) and len(val) == 2:
                tensor, dtype_override = val
            else:
                tensor, dtype_override = val, None
            key = f"{clean_name}.{suffix}"
            self.writer.write(key, tensor, dtype=dtype_override)
            self.emitted_keys.add(key)

        cq_key = f"{clean_name}.comfy_quant"
        self.writer.write(cq_key, json_to_u8_tensor(payload.comfy_quant), dtype="U8")
        self.emitted_keys.add(cq_key)
        self.layers_meta[clean_name] = dict(payload.layer_meta)


class MemoryCollectingSink(QuantSink):
    """Collects a single block's discrete payloads in memory (for journaling & unit tests)."""

    def __init__(self) -> None:
        self.payloads: list[QuantizedLayerPayload] = []

    def emit(self, payload: QuantizedLayerPayload) -> None:
        self.payloads.append(payload)


def compute_source_content_id(path: Path | str, *, sample_bytes: int = 1024 * 1024) -> str:
    """Fast SHA-256 content ID over safetensors header + head/tail samples + size."""
    p = Path(path)
    sz = int(p.stat().st_size)
    h = hashlib.sha256()
    h.update(struct.pack("<Q", sz))
    with open(p, "rb") as fh:
        raw_len = fh.read(8)
        h.update(raw_len)
        if len(raw_len) == 8:
            hdr_len = struct.unpack("<Q", raw_len)[0]
            if 0 < hdr_len <= min(128 * 1024 * 1024, max(0, sz - 8)):
                h.update(fh.read(hdr_len))
        fh.seek(0)
        h.update(fh.read(min(sample_bytes, sz)))
        if sz > sample_bytes:
            fh.seek(max(0, sz - sample_bytes))
            h.update(fh.read(sample_bytes))
    return h.hexdigest()


def compute_resume_fingerprint(
    *,
    source_size: int,
    solver_name: str,
    solver_version: str,
    target_signature: dict[str, Any],
    calib_signature: dict[str, Any],
    hessian_norm_version: str = "mean_token_outer_v1",
    source_content_id: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint guarding checkpoint resume."""
    obj = {
        "source_size": int(source_size),
        "source_content_id": source_content_id,
        "solver_name": str(solver_name),
        "solver_version": str(solver_version),
        "target_signature": target_signature,
        "calib_signature": calib_signature,
        "hessian_norm_version": str(hessian_norm_version),
    }
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class QuantizeCheckpointJournal:
    """Atomic per-block resume journal storing quantized shards under ``work_dir``."""

    def __init__(self, work_dir: Path | str, fingerprint: str, *, resume: bool = False) -> None:
        self.work_dir = Path(work_dir)
        self.shards_dir = self.work_dir / "shards"
        self.journal_path = self.work_dir / "journal.json"
        self.fingerprint = str(fingerprint)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir.mkdir(parents=True, exist_ok=True)

        if self.journal_path.exists():
            data = json.loads(self.journal_path.read_text(encoding="utf-8"))
            if not resume:
                self._state: dict[str, Any] = {
                    "fingerprint": self.fingerprint,
                    "completed_blocks": {},
                }
                self._save_atomic()
            else:
                existing_fp = data.get("fingerprint")
                if existing_fp != self.fingerprint:
                    raise ValueError(
                        f"Resume fingerprint mismatch in {self.journal_path}: "
                        f"expected {self.fingerprint[:12]}..., found {str(existing_fp)[:12]}... "
                        "(source, solver, target, or calibration settings changed)"
                    )
                self._state = data
        else:
            self._state = {
                "fingerprint": self.fingerprint,
                "completed_blocks": {},
            }
            self._save_atomic()

    def _save_atomic(self) -> None:
        import secrets

        tmp = self.journal_path.with_name(f".{self.journal_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
        tmp.write_text(json.dumps(self._state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.journal_path)

    def _shard_path(self, block_idx: int) -> Path:
        return self.shards_dir / f"block_{int(block_idx):04d}.safetensors"

    def is_block_done(self, block_idx: int) -> bool:
        entry = self._state.get("completed_blocks", {}).get(str(int(block_idx)))
        if not entry:
            return False
        shard = self._shard_path(block_idx)
        return shard.is_file() and shard.stat().st_size == int(entry.get("shard_bytes", -1))

    def commit_block(
        self,
        block_idx: int,
        payloads: list[QuantizedLayerPayload],
        report: dict[str, Any],
    ) -> Path:
        shard_path = self._shard_path(block_idx)
        writer = IncrementalSafetensorsWriter(shard_path)
        layers_meta: dict[str, dict[str, Any]] = {}
        try:
            for p in payloads:
                for suffix, val in p.tensors.items():
                    if isinstance(val, tuple) and len(val) == 2:
                        tensor, dtype_override = val
                    else:
                        tensor, dtype_override = val, None
                    writer.write(f"{p.layer_name}.{suffix}", tensor, dtype=dtype_override)
                writer.write(f"{p.layer_name}.comfy_quant", json_to_u8_tensor(p.comfy_quant), dtype="U8")
                layers_meta[p.layer_name] = dict(p.layer_meta)
            fin = writer.finish({"_quantization_metadata": json.dumps({"layers": layers_meta})})
        except Exception:
            writer.abort()
            raise

        self._state["completed_blocks"][str(int(block_idx))] = {
            "shard_file": shard_path.name,
            "shard_bytes": int(fin["bytes"]),
            "n_tensors": int(fin["n_tensors"]),
            "layers_meta": layers_meta,
            "report": report,
        }
        self._save_atomic()
        return shard_path

    def load_block(self, block_idx: int) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
        """Return ``(tensors_dict, layers_meta, report)`` for a committed block."""
        from safetensors import safe_open

        key = str(int(block_idx))
        entry = self._state["completed_blocks"][key]
        shard_path = self._shard_path(block_idx)
        tensors: dict[str, Any] = {}
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                tensors[k] = sf.get_tensor(k)
        return tensors, dict(entry["layers_meta"]), dict(entry["report"])

    def committed_count(self) -> int:
        return len(self._state.get("completed_blocks", {}))

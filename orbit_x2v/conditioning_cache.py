"""Bounded CPU LRU conditioning cache for full Stage-1 prompt/media conditioning reuse."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import threading
from typing import Any, Iterable, Mapping

import torch


def fingerprint_file(path: str | Path | None) -> str:
    """Return a deterministic fingerprint (size, mtime_ns, full or head+tail SHA-256) for a file."""
    if path is None:
        return "none"
    p = Path(path)
    try:
        rp = p.resolve()
        st = rp.stat()
    except OSError:
        return f"missing:{path}"

    h = hashlib.sha256()
    h.update(str(rp).encode("utf-8"))
    h.update(f":{st.st_size}:{st.st_mtime_ns}:".encode("utf-8"))
    try:
        with rp.open("rb") as fh:
            if st.st_size <= 256 * 1024:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    h.update(chunk)
            else:
                h.update(fh.read(65536))
                fh.seek(max(0, st.st_size - 65536))
                h.update(fh.read(65536))
    except OSError:
        return f"unreadable:{rp}:{st.st_size}:{st.st_mtime_ns}"
    return h.hexdigest()


def build_conditioning_cache_key(
    *,
    encoder_identity: str,
    tokenizer_or_processor_id: str = "",
    prompt: str = "",
    negative_prompt: str = "",
    ref_media_fingerprints: Iterable[str] = (),
    chat_template: str = "",
    encoder_lora: str = "",
    quant_and_precision: str = "",
    conditioning_cfg: Mapping[str, Any] | None = None,
) -> str:
    """Build a canonical SHA-256 cache key covering all Stage-1 conditioning inputs."""
    payload = {
        "encoder_identity": str(encoder_identity),
        "tokenizer_or_processor_id": str(tokenizer_or_processor_id),
        "prompt": str(prompt),
        "negative_prompt": str(negative_prompt),
        "ref_media_fingerprints": [str(x) for x in ref_media_fingerprints],
        "chat_template": str(chat_template),
        "encoder_lora": str(encoder_lora),
        "quant_and_precision": str(quant_and_precision),
        "conditioning_cfg": dict(conditioning_cfg or {}),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


_SCALAR_TYPES = (bool, int, float, str, bytes, type(None), torch.dtype, torch.device)


def _clone_cpu_tree(obj: Any) -> Any:
    """Deep-clone a tensor/container tree onto detached CPU storage cleanly."""
    if isinstance(obj, _SCALAR_TYPES):
        return obj
    if torch.is_tensor(obj):
        if hasattr(obj, "unbind") and type(obj).__name__ == "NestedTensor":
            return type(obj)(tuple(_clone_cpu_tree(x) for x in obj.unbind()))
        return obj.detach().to(device="cpu").clone()
    if isinstance(obj, dict):
        return {k: _clone_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_cpu_tree(v) for v in obj)
    raise TypeError(f"Unsupported non-cloneable object in conditioning cache: {type(obj).__name__}")


def _estimate_tree_bytes(obj: Any, _seen: set[int] | None = None) -> int:
    seen = _seen if _seen is not None else set()
    if torch.is_tensor(obj):
        if hasattr(obj, "unbind") and type(obj).__name__ == "NestedTensor":
            return sum(_estimate_tree_bytes(x, seen) for x in obj.unbind())
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, dict):
        return sum(_estimate_tree_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_estimate_tree_bytes(v, seen) for v in obj)
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    return 0


class BoundedConditioningCache:
    """Thread-safe bounded CPU LRU cache for full Stage-1 text/multimodal conditioning outputs."""

    def __init__(self, max_bytes: int = 512 * 1024 * 1024, max_entries: int = 32) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self.max_entries = max(0, int(max_entries))
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self._current_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key, last=True)
            self.hits += 1
            return _clone_cpu_tree(item[0])

    def put(self, key: str, value: Any) -> bool:
        if self.max_bytes <= 0 or self.max_entries <= 0:
            return False
        try:
            cloned = _clone_cpu_tree(value)
        except TypeError:
            return False
        nbytes = _estimate_tree_bytes(cloned)
        if nbytes > self.max_bytes:
            return False

        with self._lock:
            if key in self._entries:
                _, old_bytes = self._entries.pop(key)
                self._current_bytes -= old_bytes
            while self._entries and (
                len(self._entries) >= self.max_entries or (self._current_bytes + nbytes > self.max_bytes)
            ):
                _ev_k, (_ev_v, ev_b) = self._entries.popitem(last=False)
                self._current_bytes -= ev_b
                self.evictions += 1
            self._entries[key] = (cloned, nbytes)
            self._current_bytes += nbytes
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
                "max_entries": int(self.max_entries),
                "entry_count": len(self._entries),
                "hits": int(self.hits),
                "misses": int(self.misses),
                "evictions": int(self.evictions),
            }


__all__ = [
    "BoundedConditioningCache",
    "build_conditioning_cache_key",
    "fingerprint_file",
]

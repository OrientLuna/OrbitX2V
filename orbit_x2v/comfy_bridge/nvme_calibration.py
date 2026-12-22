"""Explicit NVMe Tier-3 block-streaming ComfyUI calibration (zero-mmap, bounded RAM).

Allows 32 GiB RAM + 16 GiB VRAM workstations to run real ComfyUI forward-pass Hessian
calibration on 40+ GiB BF16 checkpoints (e.g. LTX-2.5 22B BF16) by keeping transformer
block weights on NVMe SSD and streaming one block at a time (sync or 1-block double-buffered
prefetch) into bounded host staging + GPU slots while keeping only non-block tensors resident.

All ``torch`` and ComfyUI imports remain lazy so pure-CPU planning never imports them.
"""

from __future__ import annotations

import logging
import os
import queue
import re
import shutil
import sys
import threading
import time
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import psutil

from ..quantize.writer import SafetensorsStreamReader

log = logging.getLogger(__name__)

_BLOCK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("transformer_blocks", re.compile(r"^transformer_blocks\.(\d+)\.(.+)$")),
    ("blocks", re.compile(r"^blocks\.(\d+)\.(.+)$")),
    ("double_blocks", re.compile(r"^double_blocks\.(\d+)\.(.+)$")),
    ("single_blocks", re.compile(r"^single_blocks\.(\d+)\.(.+)$")),
)
_QUANT_MARKERS = (".comfy_quant", ".weight_s_rel", ".weight_s_channel", ".weight_scale")
_MIN_TIER3_HEADROOM_BYTES = int(5.5 * (1024**3))  # Python/ComfyUI + activations + finalize + reserve


@dataclass(frozen=True)
class BlockTensorEntry:
    """Metadata for a single tensor in a safetensors checkpoint."""

    file_key: str
    model_key: str
    st_dtype: str
    dtype: Any
    shape: tuple[int, ...]
    file_offset: int
    nbytes: int
    block_idx: int | None
    kind: str  # "transformer_blocks" | "blocks" | "double_blocks" | "single_blocks" | "resident"


@dataclass(frozen=True)
class ReadSpan:
    """Coalesced physical byte span within a block's tensors."""

    file_offset: int
    nbytes: int
    items: tuple[tuple[int, BlockTensorEntry], ...]  # (offset_within_span, entry)


def _detect_unet_prefix(keys: list[str]) -> str:
    for pfx in ("model.diffusion_model.", "diffusion_model."):
        if any(k.startswith(pfx) for k in keys):
            return pfx
    return ""


def _build_spans(entries: list[BlockTensorEntry], *, max_gap_bytes: int = 1024 * 1024) -> tuple[list[ReadSpan], int]:
    """Sort block entries by physical file offset and coalesce near-adjacent reads."""
    if not entries:
        return [], 0
    ordered = sorted(entries, key=lambda e: (e.file_offset, e.nbytes))
    spans: list[ReadSpan] = []
    cur_start = ordered[0].file_offset
    cur_end = cur_start + ordered[0].nbytes
    cur_items: list[tuple[int, BlockTensorEntry]] = [(0, ordered[0])]
    total_buf = 0
    for e in ordered[1:]:
        if e.nbytes == 0:
            cur_items.append((0, e))
            continue
        if e.file_offset - cur_end <= max_gap_bytes and e.file_offset >= cur_end:
            rel = e.file_offset - cur_start
            cur_end = e.file_offset + e.nbytes
            cur_items.append((rel, e))
        else:
            sz = cur_end - cur_start
            spans.append(ReadSpan(file_offset=cur_start, nbytes=sz, items=tuple(cur_items)))
            total_buf += sz
            cur_start = e.file_offset
            cur_end = cur_start + e.nbytes
            cur_items = [(0, e)]
    sz = cur_end - cur_start
    spans.append(ReadSpan(file_offset=cur_start, nbytes=sz, items=tuple(cur_items)))
    total_buf += sz
    return spans, total_buf


class CheckpointTensorIndex:
    """Zero-mmap safetensors index partitioning streamed block tensors from resident tensors."""

    def __init__(self, reader: SafetensorsStreamReader) -> None:
        self.reader = reader
        keys = reader.keys()
        meta = reader.metadata()
        if "_quantization_metadata" in meta or any(k.endswith(_QUANT_MARKERS) for k in keys):
            raise ValueError(
                f"NVMe Tier-3 calibration v1 supports unquantized floating-point checkpoints only; "
                f"detected quantization metadata/keys in {reader.path}"
            )
        self.key_prefix = _detect_unet_prefix(keys)
        self.metadata = meta

        # Determine double_blocks count for HunyuanVideo monotonic global indexing.
        double_idxs: set[int] = set()
        for fk in keys:
            mk = fk[len(self.key_prefix) :] if (self.key_prefix and fk.startswith(self.key_prefix)) else fk
            m = _BLOCK_PATTERNS[2][1].match(mk)
            if m:
                double_idxs.add(int(m.group(1)))
        double_offset = (max(double_idxs) + 1) if double_idxs else 0

        self.streamed_blocks: dict[int, list[BlockTensorEntry]] = {}
        self.block_module_paths: dict[int, str] = {}
        self.resident_tensors: list[BlockTensorEntry] = []
        self.all_entries: dict[str, BlockTensorEntry] = {}

        for fk in keys:
            if self.key_prefix and not fk.startswith(self.key_prefix):
                continue  # ignore non-diffusion keys in bundled checkpoints
            mk = fk[len(self.key_prefix) :] if self.key_prefix else fk
            ti = reader.tensor_info(fk)
            kind = "resident"
            b_idx: int | None = None
            for pat_name, rx in _BLOCK_PATTERNS:
                m = rx.match(mk)
                if m:
                    raw_i = int(m.group(1))
                    kind = pat_name
                    b_idx = raw_i + double_offset if pat_name == "single_blocks" else raw_i
                    self.block_module_paths.setdefault(b_idx, f"{pat_name}.{raw_i}")
                    break
            entry = BlockTensorEntry(
                file_key=fk,
                model_key=mk,
                st_dtype=ti["st_dtype"],
                dtype=ti["dtype"],
                shape=ti["shape"],
                file_offset=ti["file_offset"],
                nbytes=ti["nbytes"],
                block_idx=b_idx,
                kind=kind,
            )
            self.all_entries[mk] = entry
            if b_idx is not None:
                self.streamed_blocks.setdefault(b_idx, []).append(entry)
            else:
                self.resident_tensors.append(entry)

        self.block_spans: dict[int, list[ReadSpan]] = {}
        self.block_buffer_bytes: dict[int, int] = {}
        for b_idx, ents in self.streamed_blocks.items():
            spans, total_b = _build_spans(ents)
            self.block_spans[b_idx] = spans
            self.block_buffer_bytes[b_idx] = total_b

        self.max_block_bytes = max(self.block_buffer_bytes.values(), default=0)
        self.resident_bytes = sum(e.nbytes for e in self.resident_tensors)
        self.total_block_bytes = sum(e.nbytes for ents in self.streamed_blocks.values() for e in ents)


def detect_calibration_storage(path: Path | str) -> dict[str, Any]:
    """Classify backing storage to distinguish NVMe from SATA SSD / HDD / unknown."""
    from ..dense.loader_core import detect_storage_kind

    base_kind = detect_storage_kind(path)
    transport = "unknown"
    if sys.platform.startswith("linux"):
        try:
            st = os.stat(Path(path).resolve())
            maj, min_ = int(os.major(st.st_dev)), int(os.minor(st.st_dev))
            if maj == 0:
                transport = "tmpfs"
            else:
                sys_dev = Path(f"/sys/dev/block/{maj}:{min_}")
                if sys_dev.exists():
                    real = sys_dev.resolve()
                    name = real.name
                    if "nvme" in name:
                        transport = "nvme"
                    elif base_kind == "rotational":
                        transport = "hdd"
                    elif base_kind == "non_rotational":
                        transport = "sata_ssd"
        except OSError:
            pass
    elif base_kind == "rotational":
        transport = "hdd"
    is_fast = transport in ("nvme", "tmpfs")
    return {"storage_kind": base_kind, "transport": transport, "is_nvme_or_tmpfs": is_fast}


def compute_tier3_blocks_per_pass(
    by_block: dict[int, list[Any]],
    block_ids: list[int],
    *,
    max_ram_gib: float,
    resident_bytes: int,
    max_block_bytes: int,
    prefetch: int,
    requested: int,
    estimate_block_hess_bytes_fn: Any,
) -> int:
    """Compute bounded Tier-3 ``blocks_per_pass`` reserving staging, resident, and safety headroom."""
    n_staging = 2 if int(prefetch) > 0 else 1
    fixed_overhead = int(resident_bytes) + n_staging * int(max_block_bytes) + _MIN_TIER3_HEADROOM_BYTES
    live_avail = int(psutil.virtual_memory().available)
    ram_budget = min(live_avail, int(float(max_ram_gib) * (1024**3)))
    usable = ram_budget - fixed_overhead
    max_blk_hess = max((int(estimate_block_hess_bytes_fn(by_block[b])) for b in block_ids), default=0)

    if int(requested) > 0:
        req = min(int(requested), len(block_ids))
        need = fixed_overhead + req * max_blk_hess
        if need > ram_budget:
            raise MemoryError(
                f"Unsafe --blocks-per-pass={req} for NVMe Tier-3 calibration: "
                f"projected peak {need / (1024**3):.2f} GiB > RAM budget {ram_budget / (1024**3):.2f} GiB "
                f"(fixed={fixed_overhead / (1024**3):.2f} GiB, per_block_hess={max_blk_hess / (1024**3):.2f} GiB)"
            )
        return req

    if max_blk_hess <= 0:
        return len(block_ids)
    if usable < max_blk_hess:
        raise MemoryError(
            f"Insufficient host RAM for NVMe Tier-3 calibration: need at least "
            f"{(fixed_overhead + max_blk_hess) / (1024**3):.2f} GiB (1 block Hessian + staging + headroom), "
            f"budget is {ram_budget / (1024**3):.2f} GiB (live_avail={live_avail / (1024**3):.2f} GiB)"
        )
    return max(1, min(len(block_ids), int(usable // max_blk_hess)))


def _resolve_owner_and_attr(root: Any, model_key: str) -> tuple[Any, str, bool]:
    """Return ``(parent_module, attr_name, is_param)`` for ``model_key`` on ``root``."""
    parts = model_key.split(".")
    cur = root
    for seg in parts[:-1]:
        cur = getattr(cur, seg)
    attr = parts[-1]
    if attr in getattr(cur, "_parameters", {}):
        return cur, attr, True
    if attr in getattr(cur, "_buffers", {}):
        return cur, attr, False
    raise KeyError(f"Key {model_key!r} does not match a registered parameter or buffer on {type(cur).__name__}")


def _set_leaf_tensor(owner: Any, attr: str, value: Any, *, is_param: bool) -> None:
    import torch

    if is_param:
        p = torch.nn.Parameter(value, requires_grad=False)
        owner._parameters[attr] = p
    else:
        owner._buffers[attr] = value


def _make_meta_placeholder(entry: BlockTensorEntry) -> Any:
    import torch

    return torch.empty(entry.shape, dtype=entry.dtype, device="meta")


class _HostBlockSlot:
    """Reusable bounded host staging buffers for one block's coalesced spans."""

    def __init__(self, max_bytes: int, *, pin_memory: bool = False) -> None:
        import torch

        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self.buf = torch.empty((max(1, int(max_bytes)),), dtype=torch.uint8, pin_memory=self.pin_memory)
        self.mv = memoryview(self.buf.numpy())
        self.spans: list[ReadSpan] = []
        self.block_idx: int | None = None
        self.h2d_event: Any = None
        self.compute_event: Any = None


def _unpack_slot_entries(slot: _HostBlockSlot, *, device: Any, non_blocking: bool = False) -> list[tuple[BlockTensorEntry, Any]]:
    import torch

    out: list[tuple[BlockTensorEntry, Any]] = []
    pos = 0
    for sp in slot.spans:
        span_t = slot.buf[pos : pos + sp.nbytes]
        if device.type == "cuda":
            span_t = span_t.to(device=device, non_blocking=non_blocking)
        for rel_off, entry in sp.items:
            if entry.nbytes == 0:
                t = torch.empty(entry.shape, dtype=entry.dtype, device=device)
            else:
                slice_u8 = span_t[rel_off : rel_off + entry.nbytes]
                if slice_u8.data_ptr() % max(1, entry.dtype.itemsize) != 0:
                    slice_u8 = slice_u8.contiguous().clone()
                t = slice_u8.view(entry.dtype).reshape(entry.shape)
            out.append((entry, t))
        pos += sp.nbytes
    return out


class NVMeBlockStreamer:
    """Zero-mmap per-block NVMe streamer for ComfyUI calibration (sync or 1-block prefetch)."""

    def __init__(
        self,
        dm: Any,
        index: CheckpointTensorIndex,
        *,
        device: Any,
        prefetch: int = 0,
    ) -> None:
        import torch

        self.dm = dm
        self.index = index
        self.device = torch.device(device)
        self.prefetch = max(0, min(1, int(prefetch)))
        self.ordered_blocks = sorted(index.streamed_blocks)
        self._next_map: dict[int, int] = {}
        for i, b in enumerate(self.ordered_blocks):
            self._next_map[b] = self.ordered_blocks[(i + 1) % len(self.ordered_blocks)]

        # Pre-resolve (owner, attr, is_param, entry) for every streamed block tensor.
        self._bindings: dict[int, list[tuple[Any, str, bool, BlockTensorEntry]]] = {}
        self._entry_to_binding: dict[str, tuple[Any, str, bool]] = {}
        for b_idx, ents in index.streamed_blocks.items():
            b_list: list[tuple[Any, str, bool, BlockTensorEntry]] = []
            for e in ents:
                owner, attr, is_p = _resolve_owner_and_attr(dm, e.model_key)
                b_list.append((owner, attr, is_p, e))
                self._entry_to_binding[e.model_key] = (owner, attr, is_p)
            self._bindings[b_idx] = b_list

        # Stats
        self._stats_lock = threading.Lock()
        self.streamed_bytes = 0
        self.io_s = 0.0
        self.n_block_loads = 0

        # Allocate bounded host staging slots (1 for sync, 2 for 1-block lookahead prefetch).
        n_slots = 2 if self.prefetch > 0 else 1
        use_pin = self.device.type == "cuda" and self.prefetch > 0
        self._slots = [_HostBlockSlot(index.max_block_bytes, pin_memory=use_pin) for _ in range(n_slots)]
        self._active_slot_idx = 0
        self._hooks: list[Any] = []
        self._closed = False

        # Background I/O worker (disk reads only; zero CUDA calls on worker thread).
        self._io_queue: queue.Queue[tuple[int, int, Future[None]] | None] = queue.Queue()
        self._io_thread: threading.Thread | None = None
        self._pending_future: tuple[int, int, Future[None]] | None = None
        self._h2d_stream: Any = None
        if self.prefetch > 0:
            if self.device.type == "cuda":
                self._h2d_stream = torch.cuda.Stream(device=self.device)
            self._io_thread = threading.Thread(target=self._io_worker_loop, name="orbit-nvme-calib-io", daemon=True)
            self._io_thread.start()

    def _read_block_into_slot(self, b_idx: int, slot: _HostBlockSlot) -> None:
        t0 = time.perf_counter()
        spans = self.index.block_spans[b_idx]
        pos = 0
        for sp in spans:
            if sp.nbytes > 0:
                self.index.reader.read_range_into(sp.file_offset, slot.mv[pos : pos + sp.nbytes], fadvise_dontneed=True)
                pos += sp.nbytes
        slot.spans = spans
        slot.block_idx = b_idx
        dt = time.perf_counter() - t0
        with self._stats_lock:
            self.io_s += dt
            self.streamed_bytes += pos
            self.n_block_loads += 1

    def _io_worker_loop(self) -> None:
        while True:
            item = self._io_queue.get()
            if item is None:
                return
            b_idx, slot_idx, fut = item
            try:
                slot = self._slots[slot_idx]
                self._read_block_into_slot(b_idx, slot)
                fut.set_result(None)
            except BaseException as exc:
                fut.set_exception(exc)

    def _schedule_prefetch(self, b_idx: int, slot_idx: int) -> None:
        fut: Future[None] = Future()
        self._pending_future = (b_idx, slot_idx, fut)
        self._io_queue.put((b_idx, slot_idx, fut))

    def _bind_block_tensors(self, b_idx: int, tensors: list[tuple[BlockTensorEntry, Any]]) -> None:
        for entry, t in tensors:
            owner, attr, is_p = self._entry_to_binding[entry.model_key]
            _set_leaf_tensor(owner, attr, t, is_param=is_p)

    def _release_block(self, b_idx: int) -> None:
        for owner, attr, is_p, entry in self._bindings[b_idx]:
            _set_leaf_tensor(owner, attr, _make_meta_placeholder(entry), is_param=is_p)

    def _on_pre_block(self, b_idx: int) -> None:
        import torch

        if self.prefetch == 0:
            slot = self._slots[0]
            self._read_block_into_slot(b_idx, slot)
            tensors = _unpack_slot_entries(slot, device=self.device, non_blocking=False)
            self._bind_block_tensors(b_idx, tensors)
            return

        # Double-buffered path: wait for pending prefetch if it matches, else read synchronously.
        cur_slot_idx = self._active_slot_idx
        if self._pending_future is not None:
            pf_b, pf_s, pf_fut = self._pending_future
            self._pending_future = None
            pf_fut.result()
            if pf_b == b_idx:
                cur_slot_idx = pf_s
            else:
                slot = self._slots[cur_slot_idx]
                if slot.h2d_event is not None:
                    slot.h2d_event.synchronize()
                self._read_block_into_slot(b_idx, slot)
        else:
            slot = self._slots[cur_slot_idx]
            if slot.h2d_event is not None:
                slot.h2d_event.synchronize()
            self._read_block_into_slot(b_idx, slot)

        cur_slot = self._slots[cur_slot_idx]
        if self.device.type == "cuda" and self._h2d_stream is not None:
            with torch.cuda.stream(self._h2d_stream):
                tensors = _unpack_slot_entries(cur_slot, device=self.device, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self._h2d_stream)
                cur_slot.h2d_event = ev
            torch.cuda.current_stream(self.device).wait_event(ev)
        else:
            tensors = _unpack_slot_entries(cur_slot, device=self.device, non_blocking=False)
        self._bind_block_tensors(b_idx, tensors)

        # Schedule lookahead for next block into the alternating slot after its H2D finished.
        nxt_b = self._next_map[b_idx]
        nxt_s = 1 - cur_slot_idx
        if self._slots[nxt_s].h2d_event is not None:
            self._slots[nxt_s].h2d_event.synchronize()
        self._active_slot_idx = cur_slot_idx
        self._schedule_prefetch(nxt_b, nxt_s)

    def _on_post_block(self, b_idx: int) -> None:
        import torch

        # Ensure GPU compute using this block's storage completes before freeing/reusing tensors.
        if self.device.type == "cuda" and self.prefetch > 0:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self._slots[self._active_slot_idx].compute_event = ev
            ev.synchronize()
        self._release_block(b_idx)

    def install(self) -> None:
        for b_idx in self.ordered_blocks:
            mod_path = self.index.block_module_paths[b_idx]
            mod = self.dm.get_submodule(mod_path)

            def _make_pre(bi: int):
                def _pre(_m: Any, _args: Any) -> None:
                    self._on_pre_block(bi)

                return _pre

            def _make_post(bi: int):
                def _post(_m: Any, _args: Any, _out: Any) -> None:
                    self._on_post_block(bi)

                return _post

            self._hooks.append(mod.register_forward_pre_hook(_make_pre(b_idx)))
            self._hooks.append(mod.register_forward_hook(_make_post(b_idx), always_call=True))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        if self._io_thread is not None:
            self._io_queue.put(None)
            self._io_thread.join()
            if self._io_thread.is_alive():
                raise RuntimeError("NVMe calibration IO worker failed to terminate cleanly")
            self._io_thread = None
        if self._pending_future is not None:
            try:
                self._pending_future[2].result()
            except Exception:
                pass
            self._pending_future = None
        for b_idx in self.ordered_blocks:
            try:
                self._release_block(b_idx)
            except Exception:
                pass
        self._slots.clear()

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            sb = int(self.streamed_bytes)
            io_s = float(self.io_s)
            nb = int(self.n_block_loads)
        return {
            "streamed_bytes": sb,
            "streamed_gib": round(sb / (1024**3), 3),
            "io_s": round(io_s, 3),
            "n_block_loads": nb,
            "prefetch": int(self.prefetch),
        }


def build_nvme_calibration_model(
    src_path: Path | str,
    *,
    device: Any,
    max_ram_gib: float = 24.0,
    max_vram_gib: float = 16.0,
    prefetch: int = 0,
) -> tuple[Any, SafetensorsStreamReader, CheckpointTensorIndex]:
    """Construct a real ComfyUI ModelPatcher on ``meta`` with only non-block tensors resident."""
    import torch
    import comfy.model_detection
    import comfy.model_patcher

    exec_dev = torch.device(device)
    reader = SafetensorsStreamReader(src_path)
    try:
        index = CheckpointTensorIndex(reader)
        # Pre-flight host RAM & VRAM BEFORE materializing resident tensors.
        n_staging = 2 if int(prefetch) > 0 else 1
        live_ram = int(psutil.virtual_memory().available)
        ram_cap = min(live_ram, int(float(max_ram_gib) * (1024**3)))
        need_ram = int(index.resident_bytes) + n_staging * int(index.max_block_bytes) + (2 << 30)
        if need_ram > ram_cap:
            raise MemoryError(
                f"Insufficient host RAM for NVMe Tier-3 resident+staging: need {need_ram / (1024**3):.2f} GiB, "
                f"budget {ram_cap / (1024**3):.2f} GiB"
            )
        if exec_dev.type == "cuda":
            free_vram, _ = torch.cuda.mem_get_info(exec_dev)
            vram_cap = min(int(free_vram), int(float(max_vram_gib) * (1024**3)))
            need_vram = int(index.resident_bytes) + int(index.max_block_bytes) + (1 << 30)
            if need_vram > vram_cap:
                raise MemoryError(
                    f"Insufficient VRAM for NVMe Tier-3 resident+block: need {need_vram / (1024**3):.2f} GiB, "
                    f"budget {vram_cap / (1024**3):.2f} GiB"
                )

        meta_sd: dict[str, Any] = {
            e.model_key: torch.empty(e.shape, dtype=e.dtype, device="meta")
            for e in index.all_entries.values()
        }
        model_config = comfy.model_detection.model_config_from_unet(
            meta_sd, "", metadata=index.metadata
        )
        if model_config is None:
            raise ValueError(f"ComfyUI could not detect model architecture from header of {src_path}")

        # Determine dominant floating-point dtype from header.
        bf16_count = sum(1 for e in index.all_entries.values() if e.st_dtype == "BF16")
        fp16_count = sum(1 for e in index.all_entries.values() if e.st_dtype == "F16")
        dom_dtype = torch.bfloat16 if bf16_count >= fp16_count else torch.float16
        model_config.set_inference_dtype(dom_dtype, None)

        model = model_config.get_model(meta_sd, "", device=torch.device("meta"))
        dm = model.diffusion_model

        # Materialize ONLY non-block resident tensors onto execution device.
        streamed_keys: set[str] = set()
        resident_keys: set[str] = set()
        for e in index.resident_tensors:
            owner, attr, is_p = _resolve_owner_and_attr(dm, e.model_key)
            if e.nbytes == 0:
                t = torch.empty(e.shape, dtype=e.dtype, device=exec_dev)
            else:
                buf = torch.empty(e.shape, dtype=e.dtype, device="cpu")
                reader.read_tensor_into(e.file_key, buf, fadvise_dontneed=True)
                t = buf.to(device=exec_dev) if exec_dev.type == "cuda" else buf
            _set_leaf_tensor(owner, attr, t, is_param=is_p)
            resident_keys.add(e.model_key)

        # Ensure every streamed block tensor resolves cleanly to a registered meta param/buffer.
        for _b_idx, ents in index.streamed_blocks.items():
            for e in ents:
                owner, attr, is_p = _resolve_owner_and_attr(dm, e.model_key)
                _set_leaf_tensor(owner, attr, _make_meta_placeholder(e), is_param=is_p)
                streamed_keys.add(e.model_key)

        # Validate no unexpected unmaterialized meta parameters/buffers remain outside streamed blocks.
        leftover_meta: list[str] = []
        for pname, p in dm.named_parameters():
            if p.device.type == "meta" and pname not in streamed_keys:
                leftover_meta.append(pname)
        for bname, b in dm.named_buffers():
            if b.device.type == "meta" and bname not in streamed_keys:
                leftover_meta.append(bname)
        if leftover_meta:
            raise ValueError(
                f"Unbound meta parameters/buffers remain outside streamed blocks ({len(leftover_meta)}): "
                f"{leftover_meta[:5]}"
            )

        mp = comfy.model_patcher.ModelPatcher(
            model,
            load_device=exec_dev,
            offload_device=torch.device("cpu"),
        )
        return mp, reader, index
    except BaseException:
        reader.close()
        raise


@contextmanager
def calibration_patcher_context(
    mp: Any,
    streamer: NVMeBlockStreamer,
    *,
    device: Any,
) -> Iterator[NVMeBlockStreamer]:
    """Scope static ModelPatcher ownership so ComfyUI never reloads/evicts meta placeholders."""
    if getattr(mp, "is_dynamic", lambda: False)():
        raise RuntimeError("NVMe Tier-3 calibration requires a static ModelPatcher")
    resident = int(streamer.index.resident_bytes) + int(streamer.index.max_block_bytes)

    def _load_objects_only(*_a: Any, **_kw: Any) -> int:
        patch = getattr(mp, "patch_model", None)
        if callable(patch):
            patch(load_weights=False)
        return 0

    overrides = {
        "load": lambda *a, **kw: None,
        "partially_load": _load_objects_only,
        "model_size": lambda: resident,
        "loaded_size": lambda: resident,
        "current_loaded_device": lambda: device,
        "partially_unload": lambda *a, **kw: 0,
        "detach": lambda *a, **kw: mp.unpatch_model(device_to=None, unpatch_weights=False) if hasattr(mp, "unpatch_model") else None,
    }
    missing = object()
    saved = {k: vars(mp).get(k, missing) for k in overrides}
    orig_opts = mp.model_options.get("prefetch_dynamic_vbars") if hasattr(mp, "model_options") else None
    vars(mp).update(overrides)
    if hasattr(mp, "model_options"):
        mp.model_options["prefetch_dynamic_vbars"] = False

    try:
        streamer.install()
        yield streamer
    finally:
        streamer.close()
        # Unregister from ComfyUI current_loaded_models without calling .to(cpu) on meta blocks.
        try:
            import comfy.model_management as mm

            clm = getattr(mm, "current_loaded_models", None)
            if isinstance(clm, list):
                for entry in list(clm):
                    if getattr(entry, "model", None) is mp or getattr(entry, "real_model", None) is mp:
                        clm.remove(entry)
        except Exception:
            pass
        if hasattr(mp, "model_options"):
            if orig_opts is None:
                mp.model_options.pop("prefetch_dynamic_vbars", None)
            else:
                mp.model_options["prefetch_dynamic_vbars"] = orig_opts
        for k, v in saved.items():
            if v is missing:
                vars(mp).pop(k, None)
            else:
                vars(mp)[k] = v


def preflight_hessian_cache_disk(hess_dir: Path, required_bytes: int) -> None:
    """Fail fast before calibration if the Hessian cache mount lacks space."""
    probe = hess_dir.resolve()
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    free_b = int(shutil.disk_usage(probe).free)
    need_b = int(required_bytes) + (1 << 30)
    if free_b < need_b:
        raise OSError(
            f"Insufficient disk space for Hessian cache at {hess_dir}: "
            f"free {free_b / (1024**3):.2f} GiB < required {need_b / (1024**3):.2f} GiB"
        )

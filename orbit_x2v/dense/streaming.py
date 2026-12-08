"""Zero-copy mmap host registration, sequence-chunked MLP, and 2-slot fixed-address ring-buffer block streaming."""

from __future__ import annotations

from contextlib import nullcontext
import ctypes
import dataclasses
import mmap
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch

from ..backends.runtime import (
    CudaHostMemoryManager,
    HostMemoryManager,
    get_device_runtime,
    get_host_memory_manager,
)


def _align_up(n: int, align: int) -> int:
    return (n + align - 1) // align * align


def _cuda_device_ctx(dev: torch.device | None):
    """Switch active thread-local accelerator device when running on a non-current device."""
    if dev is None:
        return nullcontext()
    return get_device_runtime(dev).device_context(dev)


def _find_block_container(dm: torch.nn.Module) -> tuple[str | None, Any]:
    for attr in ("blocks", "transformer_blocks", "layers"):
        val = getattr(dm, attr, None)
        if val is not None:
            return attr, val
    return None, None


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
    """Wrap every block MLP/FFN/FF forward in-place for sequence chunking without altering state_dict keys."""
    dm = model_patcher.model.diffusion_model if hasattr(model_patcher, "model") else model_patcher
    _, blocks = _find_block_container(dm)
    if blocks is None:
        return 0
    count = 0
    for blk in blocks:
        for attr in ("mlp", "ffn", "ff"):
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
            break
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
        self._fd = open(self.path, "rb" if self.read_only else "r+b")
        access = mmap.ACCESS_READ if self.read_only else mmap.ACCESS_WRITE
        self._mm = mmap.mmap(self._fd.fileno(), 0, access=access)
        self.size = len(self._mm)
        self._np_view = np.frombuffer(self._mm, dtype=np.uint8)
        self._ptr = ctypes.c_void_p(int(self._np_view.__array_interface__["data"][0]))
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self._base_u8 = torch.frombuffer(self._mm, dtype=torch.uint8)
        del self._np_view
        self._cudart = None
        self.pinned = False
        self.pin_reason = "disabled"

        avail_bytes = HostMemoryManager.effective_host_available_bytes()
        required_headroom = int(min_free_ram_gib * (1024**3))
        rt = get_device_runtime("auto")
        if not register_cuda:
            self.pin_reason = "register_cuda=False"
        elif rt.backend_name != "cuda":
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
                try:
                    rc = int(cudart.cudaHostRegister(self._ptr, ctypes.c_size_t(self.size), ctypes.c_uint(flags)))
                except TypeError:
                    rc = int(cudart.cudaHostRegister(int(self._ptr.value or 0), self.size, flags))
                if rc == 0:
                    self._cudart = cudart
                    self.pinned = True
                    self.pin_reason = "cudaHostRegister_ok"
                else:
                    self.pin_reason = f"cudaHostRegister_rc={rc}"

    def slice_tensor(self, offset: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """Create a zero-copy PyTorch tensor view into the mapped region."""
        elem_size = torch.empty((), dtype=dtype).element_size()
        numel = 1
        for d in shape:
            numel *= int(d)
        if offset < 0 or offset + numel * elem_size > self.size:
            raise ValueError(f"Slice out of range: offset={offset}, bytes={numel * elem_size}, size={self.size}")
        t_u8 = self._base_u8[offset : offset + numel * elem_size]
        return t_u8.view(dtype).view(*shape)

    def close(self) -> None:
        if getattr(self, "_mm", None) is None:
            return
        if self.pinned and self._cudart is not None and hasattr(self._cudart, "cudaHostUnregister"):
            try:
                self._cudart.cudaHostUnregister(self._ptr)
            except Exception:
                pass
            self.pinned = False
        if getattr(self, "_base_u8", None) is not None:
            del self._base_u8
        try:
            self._mm.close()
        finally:
            self._mm = None
            if getattr(self, "_fd", None) is not None:
                self._fd.close()
                self._fd = None

    def __enter__(self) -> "MmapHostPinnedRegion":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def _is_quantized_tensor(obj: Any) -> bool:
    return hasattr(obj, "_qdata") and hasattr(obj, "_layout_cls") and hasattr(obj, "_params")


def _move_tensor_obj(obj: Any, device: torch.device) -> Any:
    if _is_quantized_tensor(obj):
        from comfy_kitchen.tensor.base import QuantizedTensor

        qd = obj._qdata.to(device=device)
        pcls = type(obj._params)
        pkw = {}
        for f in dataclasses.fields(pcls):
            v = getattr(obj._params, f.name)
            pkw[f.name] = v.to(device=device) if torch.is_tensor(v) else v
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
        adapters = getattr(sub, "_lora_adapters", None)
        if isinstance(adapters, list) and adapters:
            sub._lora_adapters = [
                (
                    d.to(device=device) if torch.is_tensor(d) else d,
                    u.to(device=device) if torch.is_tensor(u) else u,
                    eff_scale,
                    slc,
                )
                for d, u, eff_scale, slc in adapters
            ]


class FixedSlotBlockStreamer:
    """2-slot fixed-address arena ring-buffer streamer for homogeneous or heterogeneous DiT blocks."""

    def __init__(
        self,
        dm: torch.nn.Module,
        *,
        keep_gpu_blocks: int = 24,
        align_bytes: int = 256,
        device: str | torch.device | None = None,
        pin_host: bool = True,
        pack_workers: int = 4,
    ) -> None:
        self.dm = dm
        self.keep = max(0, int(keep_gpu_blocks))
        self.align_bytes = int(align_bytes)
        blocks_attr, blocks_obj = _find_block_container(dm)
        if blocks_obj is None:
            raise ValueError(f"FixedSlotBlockStreamer requires blocks/transformer_blocks/layers on {type(dm).__name__}")
        self._blocks_attr = str(blocks_attr)
        self._blocks = blocks_obj
        self.n_blocks = len(blocks_obj)

        rt = get_device_runtime(device if device is not None else "auto")
        self.runtime = rt
        self.device = rt.normalize_device(device)
        self.is_cuda = self.device.type == "cuda"
        self.has_streams = bool(rt.supports_streams())
        self.host_mem: HostMemoryManager = get_host_memory_manager(self.device)
        self.pack_workers = max(1, int(pack_workers))

        # 1. Move non-block modules and resident prefix blocks directly to target device
        for name, child in dm.named_children():
            if name != self._blocks_attr:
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

        # 2. Pack each offloaded block [keep:] into one contiguous CPU arena & record tensor specs
        self.host_packed: dict[int, torch.Tensor] = {}
        self.block_nbytes: dict[int, int] = {}
        self.orig_refs: dict[int, list[tuple[torch.nn.Module, str, str, Any]]] = {}
        block_specs: dict[int, list[tuple[torch.nn.Module, str, str, dict[str, Any]]]] = {}
        max_bytes = 0

        offload_indices = list(range(self.keep, self.n_blocks))
        if self.pack_workers > 1 and len(offload_indices) > 1:
            workers = min(self.pack_workers, len(offload_indices))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                packed_results = list(pool.map(lambda idx: self._pack_single_block(idx, self._blocks[idx]), offload_indices))
        else:
            packed_results = [self._pack_single_block(idx, self._blocks[idx]) for idx in offload_indices]

        for i, packed, blk_bytes, origs, specs in packed_results:
            self.host_packed[i] = packed
            self.block_nbytes[i] = blk_bytes
            self.orig_refs[i] = origs
            block_specs[i] = specs
            max_bytes = max(max_bytes, blk_bytes)
        packed_results.clear()

        self.restore_host_refs()

        total_pack_bytes = sum(self.block_nbytes.values())
        avail_bytes = self.host_mem.effective_host_available_bytes()
        can_pin = bool(pin_host and self.device.type != "cpu" and avail_bytes >= total_pack_bytes * 2 + 4 * (1024**3))
        self.pinned_host = False
        if can_pin:
            all_pinned = True
            for i in list(self.host_packed.keys()):
                pinned_buf, did_pin = self.host_mem.pin_tensor(self.host_packed[i], headroom_bytes=2 * (1024**3))
                self.host_packed[i] = pinned_buf
                all_pinned = all_pinned and did_pin
            self.pinned_host = all_pinned

        # 3. Allocate 2 fixed-address slot arenas & pre-carve zero-copy view bindings for every streamed block
        self.slot_bytes = max_bytes
        self.slot_arenas: list[torch.Tensor] = []
        self.slot_bindings: dict[int, list[list[tuple[torch.nn.Module, str, str, Any]]]] = {}

        if self.keep < self.n_blocks and max_bytes > 0:
            self.slot_arenas = [
                torch.empty(max_bytes, dtype=torch.uint8, device=self.device),
                torch.empty(max_bytes, dtype=torch.uint8, device=self.device),
            ]
            for i in range(self.keep, self.n_blocks):
                self.slot_bindings[i] = self._build_block_slot_bindings(block_specs[i])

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

        if hasattr(dm, "_orbit_step_cache_orig_run_blocks"):
            self._orig_run_blocks = dm._orbit_step_cache_orig_run_blocks
            dm._orbit_step_cache_orig_run_blocks = self._run_blocks_streamed
        else:
            self._orig_run_blocks = getattr(dm, "_run_blocks", None)
            if self._orig_run_blocks is not None:
                dm._run_blocks = self._run_blocks_streamed
        dm._orbit_block_streamer = self

    def _pack_single_block(
        self, blk_idx: int, blk: torch.nn.Module
    ) -> tuple[
        int,
        torch.Tensor,
        int,
        list[tuple[torch.nn.Module, str, str, Any]],
        list[tuple[torch.nn.Module, str, str, dict[str, Any]]],
    ]:
        cursor = 0
        entries: list[tuple[torch.Tensor, int, int]] = []
        specs: list[tuple[torch.nn.Module, str, str, dict[str, Any]]] = []
        origs: list[tuple[torch.nn.Module, str, str, Any]] = []

        def add_tensor(t: torch.Tensor) -> tuple[int, tuple[int, ...], torch.dtype, int]:
            nonlocal cursor
            tc = t.detach().cpu().contiguous()
            nbytes = tc.numel() * tc.element_size()
            off = _align_up(cursor, self.align_bytes)
            entries.append((tc, off, nbytes))
            cursor = off + nbytes
            return off, tuple(tc.shape), tc.dtype, nbytes

        def collect_spec(sub: torch.nn.Module, kind_slot: str, name: str, raw_obj: Any, tensor_obj: Any) -> None:
            origs.append((sub, kind_slot, name, raw_obj))
            if _is_quantized_tensor(tensor_obj):
                q_off, q_shape, q_dtype, q_nb = add_tensor(tensor_obj._qdata)
                pcls = type(tensor_obj._params)
                ptensors = []
                pstatic = {}
                for f in dataclasses.fields(pcls):
                    val = getattr(tensor_obj._params, f.name)
                    if torch.is_tensor(val):
                        ptensors.append((f.name, add_tensor(val)))
                    else:
                        pstatic[f.name] = val
                specs.append((sub, kind_slot, name, {
                    "kind": "qtensor", "q": (q_off, q_shape, q_dtype, q_nb),
                    "layout_cls": tensor_obj._layout_cls, "pcls": pcls,
                    "ptensors": ptensors, "pstatic": pstatic,
                }))
            else:
                t_off, t_shape, t_dtype, t_nb = add_tensor(tensor_obj)
                specs.append((sub, kind_slot, name, {
                    "kind": "tensor", "t": (t_off, t_shape, t_dtype, t_nb),
                }))

        for sub in blk.modules():
            for pname, p in list(sub._parameters.items()):
                if p is not None:
                    collect_spec(sub, "param", pname, p, p.data)
            for bname, b in list(sub._buffers.items()):
                if b is not None:
                    collect_spec(sub, "buffer", bname, b, b)
            adapters = getattr(sub, "_lora_adapters", None)
            if isinstance(adapters, list) and adapters:
                origs.append((sub, "attr", "_lora_adapters", list(adapters)))
                items = [
                    (add_tensor(d), add_tensor(u), float(eff_scale), slc)
                    for d, u, eff_scale, slc in adapters
                ]
                specs.append((sub, "attr", "_lora_adapters", {"kind": "lora_adapters", "items": items}))

        blk_bytes = _align_up(max(1, cursor), self.align_bytes)
        packed = torch.empty(blk_bytes, dtype=torch.uint8, device="cpu")
        for tc, off, nbytes in entries:
            if nbytes > 0:
                packed[off : off + nbytes].copy_(tc.reshape(-1).view(torch.uint8))
        return blk_idx, packed, blk_bytes, origs, specs

    def _build_block_slot_bindings(
        self, specs_list: list[tuple[torch.nn.Module, str, str, dict[str, Any]]]
    ) -> list[list[tuple[torch.nn.Module, str, str, Any]]]:
        per_slot: list[list[tuple[torch.nn.Module, str, str, Any]]] = []
        for s in (0, 1):
            arena = self.slot_arenas[s]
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
                else:
                    from comfy_kitchen.tensor.base import QuantizedTensor

                    q_off, q_shape, q_dtype, q_nb = sp["q"]
                    qv = arena[q_off : q_off + q_nb].view(q_dtype).reshape(q_shape)
                    pkw = dict(sp["pstatic"])
                    for fn, (poff, pshape, pdtype, pnb) in sp["ptensors"]:
                        pkw[fn] = arena[poff : poff + pnb].view(pdtype).reshape(pshape)
                    pobj = sp["pcls"](**pkw)
                    qt = QuantizedTensor(qv, sp["layout_cls"], pobj)
                    if kind_slot == "param":
                        obj = torch.nn.Parameter(qt, requires_grad=False)
                        obj._params = pobj
                    else:
                        obj = qt
                bindings.append((sub, kind_slot, name, obj))
            per_slot.append(bindings)
        return per_slot

    def refresh_offloaded_blocks(self, block_indices: Any = None) -> None:
        """Repack CPU offloaded blocks into host_packed after external weight mutations (e.g. ComfyUI weight hooks)."""
        self.dm._orbit_weight_epoch = int(getattr(self.dm, "_orbit_weight_epoch", 0)) + 1
        if self.keep >= self.n_blocks:
            return
        if self.has_streams and self.copy_stream is not None:
            with self.runtime.device_context(self.device):
                self.copy_stream.synchronize()
        targets = (
            [int(i) for i in block_indices if self.keep <= int(i) < self.n_blocks]
            if block_indices is not None
            else list(range(self.keep, self.n_blocks))
        )
        if not targets:
            return
        need_recarve = False
        new_specs: dict[int, list[tuple[torch.nn.Module, str, str, dict[str, Any]]]] = {}
        for i in targets:
            _, packed, blk_bytes, origs, specs = self._pack_single_block(i, self._blocks[i])
            self.orig_refs[i] = origs
            prev = self.host_packed.get(i)
            if prev is not None and int(prev.numel()) == int(packed.numel()):
                prev.copy_(packed)
            else:
                if self.pinned_host and self.device.type != "cpu":
                    packed, _ = self.host_mem.pin_tensor(packed, headroom_bytes=2 * (1024**3))
                self.host_packed[i] = packed
            self.block_nbytes[i] = blk_bytes
            new_specs[i] = specs
            if blk_bytes > self.slot_bytes:
                self.slot_bytes = blk_bytes
                need_recarve = True
        self.restore_host_refs()
        if self.slot_bytes > 0 and (need_recarve or not self.slot_arenas):
            self.slot_arenas = [
                torch.empty(self.slot_bytes, dtype=torch.uint8, device=self.device),
                torch.empty(self.slot_bytes, dtype=torch.uint8, device=self.device),
            ]
            # Rebuilding slot arenas requires re-carving all streamed blocks cleanly
            for i in range(self.keep, self.n_blocks):
                if i not in new_specs:
                    _, _, _, _, specs_i = self._pack_single_block(i, self._blocks[i])
                    new_specs[i] = specs_i
            self.restore_host_refs()
        if self.slot_arenas:
            for i, specs_i in new_specs.items():
                self.slot_bindings[i] = self._build_block_slot_bindings(specs_i)

    def _fill_slot(self, blk_idx: int, slot: int) -> None:
        nb = self.block_nbytes[blk_idx]
        src = self.host_packed[blk_idx]
        dst = self.slot_arenas[slot][:nb]
        if self.has_streams:
            if self.copy_stream is None:
                raise RuntimeError("copy_stream is not initialized")
            self.copy_stream.wait_event(self.ev_compute_done[slot])
            with self.runtime.stream_context(self.copy_stream):
                dst.copy_(src, non_blocking=True)
            self.ev_h2d_done[slot].record(self.copy_stream)
        else:
            dst.copy_(src)

    def _bind_slot(self, blk_idx: int, slot: int) -> None:
        for sub, kind_slot, name, obj in self.slot_bindings[blk_idx][slot]:
            if kind_slot == "param":
                sub._parameters[name] = obj
            elif kind_slot == "buffer":
                sub._buffers[name] = obj
            else:
                setattr(sub, name, obj)

    def restore_host_refs(self) -> None:
        for _, refs in self.orig_refs.items():
            for sub, kind_slot, name, orig_obj in refs:
                if kind_slot == "param":
                    sub._parameters[name] = (
                        orig_obj if isinstance(orig_obj, torch.nn.Parameter)
                        else torch.nn.Parameter(orig_obj, requires_grad=False)
                    )
                elif kind_slot == "buffer":
                    sub._buffers[name] = orig_obj
                else:
                    setattr(sub, name, list(orig_obj) if isinstance(orig_obj, list) else orig_obj)

    def run_single_block(self, idx: int, run_fn):
        """Run a single block (streamed via slot arena when idx >= keep, or directly when resident)."""
        blk_idx = int(idx)
        block = self._blocks[blk_idx]
        if blk_idx < self.keep:
            return run_fn(blk_idx, block)
        with self.runtime.device_context(self.device):
            compute_stream = self.runtime.current_stream(self.device) if self.has_streams else None
            slot = blk_idx % 2
            self._fill_slot(blk_idx, slot)
            if self.has_streams and compute_stream is not None:
                compute_stream.wait_event(self.ev_h2d_done[slot])
            self._bind_slot(blk_idx, slot)
            out = run_fn(blk_idx, block)
            if self.has_streams and compute_stream is not None:
                self.ev_compute_done[slot].record(compute_stream)
            return out

    def step_blocks(self, run_fn, *, start_idx: int = 0) -> None:
        """Execute run_fn(block_idx, block) for blocks[start_idx:] with 2-slot double-buffered prefetch."""
        start = max(0, int(start_idx))
        first_stream = max(self.keep, start)
        with self.runtime.device_context(self.device):
            compute_stream = self.runtime.current_stream(self.device) if self.has_streams else None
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
                    run_fn(i, block)
                    if self.has_streams and compute_stream is not None:
                        self.ev_compute_done[slot].record(compute_stream)
                else:
                    run_fn(i, block)
            if self.has_streams and first_stream < self.n_blocks and compute_stream is not None:
                compute_stream.wait_stream(self.copy_stream)
                compute_stream.synchronize()

    def _run_blocks_streamed(self, h, t_emb, mod_segments, layout, transformer_options):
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

    def close(self) -> None:
        if getattr(self, "dm", None) is not None and getattr(self.dm, "_orbit_block_streamer", None) is self:
            delattr(self.dm, "_orbit_block_streamer")
        if getattr(self, "_orig_run_blocks", None) is not None and getattr(self, "dm", None) is not None:
            if getattr(self.dm, "_orbit_step_cache_orig_run_blocks", None) == self._run_blocks_streamed:
                self.dm._orbit_step_cache_orig_run_blocks = self._orig_run_blocks
            elif getattr(self.dm, "_run_blocks", None) == self._run_blocks_streamed:
                self.dm._run_blocks = self._orig_run_blocks
            self._orig_run_blocks = None
        if getattr(self, "has_streams", False) and self.keep < getattr(self, "n_blocks", 0):
            try:
                with self.runtime.device_context(self.device):
                    cur = self.runtime.current_stream(self.device)
                    if cur is not None:
                        cur.synchronize()
            except Exception:
                pass
        self.restore_host_refs()
        self.slot_bindings.clear()
        self.slot_arenas.clear()
        self.host_packed.clear()
        self.block_nbytes.clear()

    def __enter__(self) -> "FixedSlotBlockStreamer":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

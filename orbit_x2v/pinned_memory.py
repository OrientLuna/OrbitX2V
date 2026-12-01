"""Exact page-aligned host memory pinning and page-cache hygiene utilities.

Avoids PyTorch's power-of-2 CachingHostAllocator rounding bloat by registering
4 KiB page-aligned byte buffers directly with ``cudaHostRegister``, and keeps
strong backing-storage references until ``cudaHostUnregister`` runs after stream
synchronization.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path
import threading

import torch

PAGE_SIZE = 4096
POSIX_FADV_DONTNEED = 4

_LIBC_LOCK = threading.Lock()
_LIBC: ctypes.CDLL | None = None
_LIBC_INITIALIZED = False


def _get_libc() -> ctypes.CDLL | None:
    global _LIBC, _LIBC_INITIALIZED
    if _LIBC_INITIALIZED:
        return _LIBC
    with _LIBC_LOCK:
        if not _LIBC_INITIALIZED:
            try:
                libc_name = ctypes.util.find_library("c")
                _LIBC = ctypes.CDLL(libc_name) if libc_name else ctypes.CDLL(None)
            except OSError:
                _LIBC = None
            _LIBC_INITIALIZED = True
    return _LIBC


def align_page(nbytes: int, alignment: int = PAGE_SIZE) -> int:
    """Round ``nbytes`` up to a multiple of ``alignment`` (0 stays 0)."""
    if nbytes <= 0:
        return 0
    return ((int(nbytes) + alignment - 1) // alignment) * alignment


def fadvise_dontneed(path: str | Path) -> bool:
    """Advise the OS kernel to drop cached pages for ``path`` (POSIX Linux)."""
    libc = _get_libc()
    if libc is None or not hasattr(libc, "posix_fadvise"):
        return False
    fd = -1
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY)
        rc = int(libc.posix_fadvise(ctypes.c_int(fd), ctypes.c_longlong(0), ctypes.c_longlong(0), ctypes.c_int(POSIX_FADV_DONTNEED)))
        return rc == 0
    except OSError:
        return False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def malloc_trim(pad: int = 0) -> bool:
    """Ask glibc to release free top-of-heap arenas back to the OS."""
    libc = _get_libc()
    if libc is None or not hasattr(libc, "malloc_trim"):
        return False
    try:
        libc.malloc_trim(ctypes.c_size_t(max(0, int(pad))))
        return True
    except (OSError, TypeError, ctypes.ArgumentError):
        return False


def _can_cuda_register() -> bool:
    try:
        return bool(torch.cuda.is_available() and hasattr(torch.cuda, "cudart"))
    except Exception:
        return False


class ExactPinnedPool:
    """Thread-safe pool of 4 KiB-aligned, exact-size CUDA-registered host buffers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[tuple[int, torch.Tensor, int]] = []
        self._registered_bytes = 0

    @property
    def registered_bytes(self) -> int:
        with self._lock:
            return self._registered_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def alloc(self, nbytes: int, *, pin: bool = True) -> torch.Tensor:
        """Allocate a contiguous uint8 CPU tensor of exact length ``nbytes``.

        The underlying view starts on a 4 KiB boundary so ``cudaHostRegister``
        does not fail on unaligned allocations and avoids power-of-2 padding.
        """
        nbytes = int(nbytes)
        if nbytes <= 0:
            return torch.empty((0,), dtype=torch.uint8)

        aligned = align_page(nbytes, PAGE_SIZE)
        raw = torch.empty((aligned + PAGE_SIZE,), dtype=torch.uint8)
        raw_ptr = int(raw.data_ptr())
        misalign = raw_ptr % PAGE_SIZE
        offset = (PAGE_SIZE - misalign) if misalign else 0
        aligned_view = raw[offset : offset + aligned]

        if pin and _can_cuda_register():
            self._register_buffer(aligned_view, raw, aligned)

        return aligned_view[:nbytes]

    def register_existing(
        self,
        buf: torch.Tensor,
        *,
        pin: bool = True,
        backing: torch.Tensor | None = None,
        exact_bytes: int | None = None,
    ) -> torch.Tensor:
        """Register an existing contiguous CPU buffer with ``cudaHostRegister``.

        Keeps ``backing`` (or ``buf``) referenced until ``unregister_all()``.
        """
        if not pin or buf.numel() == 0 or not _can_cuda_register():
            return buf
        if buf.device.type != "cpu" or not buf.is_contiguous():
            return buf
        if buf.is_pinned():
            return buf

        nbytes = int(buf.numel() * buf.element_size())
        reg_bytes = int(exact_bytes) if exact_bytes is not None else align_page(nbytes, PAGE_SIZE)
        self._register_buffer(buf, backing if backing is not None else buf, reg_bytes)
        return buf

    def _register_buffer(self, view: torch.Tensor, backing: torch.Tensor, reg_bytes: int) -> bool:
        ptr = int(view.data_ptr())
        if ptr == 0 or reg_bytes <= 0:
            return False
        try:
            cudart = torch.cuda.cudart()
            err = int(cudart.cudaHostRegister(ptr, reg_bytes, 0))
        except Exception:
            return False
        if err != 0:
            return False
        with self._lock:
            self._entries.append((ptr, backing, reg_bytes))
            self._registered_bytes += reg_bytes
        return True

    def unregister_all(self) -> int:
        """Synchronize CUDA and unregister every buffer tracked by this pool."""
        with self._lock:
            entries = self._entries
            self._entries = []
            self._registered_bytes = 0

        if not entries:
            return 0

        if _can_cuda_register():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            try:
                cudart = torch.cuda.cudart()
                for ptr, _backing, _reg_bytes in entries:
                    try:
                        cudart.cudaHostUnregister(ptr)
                    except Exception:
                        pass
            except Exception:
                pass

        return len(entries)

    def __del__(self) -> None:
        try:
            self.unregister_all()
        except Exception:
            pass

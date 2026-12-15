"""Exact page-aligned host memory pinning and page-cache hygiene utilities.

Delegates 4 KiB page-aligned ``cudaHostRegister`` buffer pooling to
``orbit_x2v.backends.runtime.CudaHostMemoryManager`` while keeping ``fadvise_dontneed``
and ``malloc_trim`` POSIX helpers available.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path
import threading

import torch

from .backends.runtime import CudaHostMemoryManager, PAGE_SIZE, align_page_bytes as align_page

POSIX_FADV_SEQUENTIAL = 2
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
            _LIBC = None
            if os.name == "posix":
                try:
                    _LIBC = ctypes.CDLL(ctypes.util.find_library("c") or None)
                except (OSError, TypeError, ValueError):
                    pass
            _LIBC_INITIALIZED = True
    return _LIBC


def _posix_fadvise(path: str | Path, advice: int) -> bool:
    """Invoke Linux posix_fadvise(fd, 0, 0, advice) safely on ``path``."""
    libc = _get_libc()
    if libc is None or not hasattr(libc, "posix_fadvise"):
        return False
    fd = -1
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY)
        rc = int(libc.posix_fadvise(ctypes.c_int(fd), ctypes.c_longlong(0), ctypes.c_longlong(0), ctypes.c_int(int(advice))))
        return rc == 0
    except OSError:
        return False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def fadvise_dontneed(path: str | Path) -> bool:
    """Advise the OS kernel to drop cached pages for ``path`` (POSIX Linux)."""
    return _posix_fadvise(path, POSIX_FADV_DONTNEED)


def fadvise_sequential(path: str | Path) -> bool:
    """Advise the OS kernel to aggressively readahead ``path`` for sequential disk streaming."""
    return _posix_fadvise(path, POSIX_FADV_SEQUENTIAL)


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
    return CudaHostMemoryManager._can_register()


class ExactPinnedPool(CudaHostMemoryManager):
    """Thread-safe pool of 4 KiB-aligned, exact-size accelerator-registered host buffers."""

    def __init__(self) -> None:
        super().__init__()

    def __del__(self) -> None:
        try:
            self.unregister_all()
        except Exception:
            pass

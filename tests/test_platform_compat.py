"""Portable CPU checks for Windows optional APIs and ComfyUI runtime state."""
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from orbit_x2v import pinned_memory as pm
from orbit_x2v.dense.loader import SVDQuantBypassLinear
from orbit_x2v.residency import FileBackedWeightReader, _pread_exact


@pytest.mark.parametrize("error", [None, OSError, TypeError, ValueError])
def test_optional_libc(monkeypatch, error):
    monkeypatch.setattr(pm, "_LIBC_INITIALIZED", False)
    monkeypatch.setattr(pm, "_LIBC", None)
    monkeypatch.setattr(pm, "os", SimpleNamespace(name="posix" if error else "nt"))
    find = Mock(return_value=None)
    load = Mock(side_effect=error or AssertionError)
    monkeypatch.setattr(pm.ctypes.util, "find_library", find)
    monkeypatch.setattr(pm.ctypes, "CDLL", load)
    assert pm.fadvise_sequential("unused") is False
    assert pm.fadvise_dontneed("unused") is False
    assert pm.malloc_trim() is False
    assert pm._get_libc() is None
    assert load.call_count == find.call_count == int(error is not None)


def test_encoder_without_resource():
    subprocess.run([sys.executable, "-c", """
import sys
import psutil, torch  # Load platform-specific dependencies before simulating Windows.
sys.modules["resource"] = None
from orbit_x2v.dense import text_encoder
from orbit_x2v.runtime_primitives import ProgressThrashMonitor
m = ProgressThrashMonitor(max_rss_growth_gib=1)
m.begin_step()
s = m.end_step(1)
assert s.major_faults is None and not s.thrashing
assert m.end_step(2, rss_gib=m.current_rss_gib()+2).thrashing
assert m.end_step(3, major_faults=500).thrashing
"""], check=True)


@pytest.mark.parametrize("backend", ["pread", "mmap"])
def test_reader_without_pread(tmp_path, monkeypatch, backend):
    data = {"a": torch.arange(256, dtype=torch.uint8), "b": torch.arange(37)}
    path = tmp_path / "binary.safetensors"
    save_file(data, str(path))
    monkeypatch.delattr(os, "pread", raising=False)
    read = os.read
    monkeypatch.setattr(os, "read", lambda fd, size: read(fd, min(size, 7)))
    with FileBackedWeightReader(path, backend=backend) as reader, ThreadPoolExecutor(3) as pool:
        names = list(data) * 5
        for key, tensor in zip(names, pool.map(reader.read_tensor, names)):
            assert torch.equal(tensor, data[key])
    with path.open("rb") as f, pytest.raises(EOFError):
        _pread_exact(f.fileno(), 1, path.stat().st_size)


def test_late_wrapper_shares_dynamic_state():
    base = torch.nn.Linear(4, 4)
    base._v = object()
    wrapped = SVDQuantBypassLinear(base)
    assert wrapped._v is base._v
    assert wrapped._combined_linear is None
    wrapped._combined_linear = group = object()
    assert base._combined_linear is group
    for key in ("_prefetch", "_v_weight", "_v_bias", "_v_signature", "_v_relayout",
                "_pin_state", "seed_key", "weight_lowvram_function", "bias_lowvram_function"):
        assert not hasattr(wrapped, key)
        setattr(wrapped, key, object())
        assert getattr(base, key) is getattr(wrapped, key)
        delattr(wrapped, key)
        assert not hasattr(base, key)
    del wrapped._v
    assert not hasattr(wrapped, "_v") and not hasattr(base, "_v")
    assert set(wrapped.state_dict()) == {"weight", "bias"}

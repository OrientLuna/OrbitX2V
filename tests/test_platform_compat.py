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


@pytest.mark.parametrize("backend", ["pread", "mmap"])
def test_reader_binary_payload_and_handle_release(tmp_path, backend):
    payload = bytes(range(256)) + b"\x1a\x00\r\n\x1a" * 32
    data = {"raw_bytes": torch.frombuffer(bytearray(payload), dtype=torch.uint8).clone()}
    path = tmp_path / "测试_权重_0x1a.safetensors"
    save_file(data, str(path))

    with FileBackedWeightReader(path, backend=backend) as reader:
        out = reader.read_tensor("raw_bytes")
        assert torch.equal(out, data["raw_bytes"])

    # Verify no lingering file handles or open mmaps prevent rename/unlink on Windows.
    renamed = tmp_path / "测试_权重_renamed.safetensors"
    path.rename(renamed)
    renamed.unlink()
    assert not path.exists() and not renamed.exists()


def test_cold_import_subprocesses():
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    for mod in (
        "orbit_x2v",
        "orbit_x2v.cli",
        "orbit_x2v.pinned_memory",
        "orbit_x2v.residency",
        "orbit_x2v.runtime_primitives",
        "orbit_x2v.dense.loader",
        "orbit_x2v.dense.text_encoder",
    ):
        proc = subprocess.run(
            [sys.executable, "-I", "-c", f"import {mod}"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"{mod}: {proc.stderr}"


def test_w3a8_int8_runtime_truth_table(monkeypatch):
    import importlib.metadata as importlib_metadata
    import json
    import types
    from orbit_x2v.dense.loader import validate_w3a8_int8_runtime

    w3a8_meta = {"_quantization_metadata": json.dumps({"layers": {"blk.0": {"format": "w3a8_int8"}}})}
    non_w3a8_meta = {"_quantization_metadata": json.dumps({"layers": {"blk.0": {"format": "nvfp4"}}})}

    # Non-w3a8 checkpoints do not trigger the runtime check even if dependencies are absent.
    qops_empty = types.SimpleNamespace(QUANT_ALGOS={})
    monkeypatch.setitem(sys.modules, "comfy", types.SimpleNamespace(quant_ops=qops_empty))
    monkeypatch.setitem(sys.modules, "comfy.quant_ops", qops_empty)
    validate_w3a8_int8_runtime(non_w3a8_meta, "nvfp4.safetensors")

    # Missing w3a8_int8 algo in comfy.quant_ops fails fast.
    monkeypatch.setattr(importlib_metadata, "version", lambda name: "0.2.44" if name == "comfy-kitchen" else "0.0.0")
    with pytest.raises(RuntimeError, match="w3a8_int8"):
        validate_w3a8_int8_runtime(w3a8_meta, "model.safetensors")

    # Supported algo + older comfy-kitchen fails fast.
    qops_ok = types.SimpleNamespace(QUANT_ALGOS={"w3a8_int8": object()})
    monkeypatch.setitem(sys.modules, "comfy", types.SimpleNamespace(quant_ops=qops_ok))
    monkeypatch.setitem(sys.modules, "comfy.quant_ops", qops_ok)
    monkeypatch.setattr(importlib_metadata, "version", lambda name: "0.2.41" if name == "comfy-kitchen" else "0.0.0")
    with pytest.raises(RuntimeError, match="comfy-kitchen>=0.2.42"):
        validate_w3a8_int8_runtime(w3a8_meta, "model.safetensors")

    # Supported algo + comfy-kitchen>=0.2.42 passes.
    monkeypatch.setattr(importlib_metadata, "version", lambda name: "0.2.42" if name == "comfy-kitchen" else "0.0.0")
    validate_w3a8_int8_runtime(w3a8_meta, "model.safetensors")


def test_mapped_storage_outlives_context_and_releases_file(tmp_path):
    import gc
    from orbit_x2v.dense.streaming import MmapHostPinnedRegion

    path = tmp_path / "二进制.bin"
    path.touch()
    with pytest.raises(ValueError, match="empty"):
        MmapHostPinnedRegion(path, register_cuda=False)
    path.write_bytes(bytes(range(32)))
    with MmapHostPinnedRegion(path, register_cuda=False) as region:
        view = region.slice_tensor(4, (8,), torch.uint8)[1:]
        assert region.slice_tensor(3, (), torch.uint8).item() == 3
        with pytest.raises(ValueError):
            region.slice_tensor(1, (1,), torch.float32)
        with pytest.raises(ValueError):
            region.slice_tensor(0, (-1,), torch.uint8)
    region.close()
    with pytest.raises(RuntimeError, match="closed"):
        region.slice_tensor(0, (1,), torch.uint8)
    assert view.tolist() == list(range(5, 12))
    del view
    gc.collect()
    path.unlink()


def test_parallel_reader_rejects_truncation_and_unlocks(tmp_path):
    from orbit_x2v.dense.parallel_loader import load_safetensors_parallel

    path = tmp_path / "权重.safetensors"
    tensors = {"scalar": torch.tensor(3), "empty": torch.empty(0), "bin": torch.arange(256, dtype=torch.uint8)}
    save_file(tensors, str(path))
    loaded, _ = load_safetensors_parallel(path)
    assert all(torch.equal(v, loaded[k]) for k, v in tensors.items())
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="offsets"):
        load_safetensors_parallel(path)
    path.unlink()


def test_optional_cudart_and_unregister_retry(monkeypatch):
    from orbit_x2v.backends import runtime

    pool = runtime.CudaHostMemoryManager()
    rt = SimpleNamespace(cudaHostUnregister=Mock(side_effect=[1, 0]))
    monkeypatch.setattr(pool, "_get_cudart", lambda: rt)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pool._entries = [(123, torch.ones(1), 32)]
    pool._registered_bytes = 32
    assert pool.unregister_all() == 0 and pool.registered_bytes == 32
    assert pool.unregister_all() == 1 and pool.registered_bytes == 0
    rt.cudaHostRegister = Mock(side_effect=[TypeError, 0])
    assert pool.host_call(rt, 2**40, 32) == 0
    rt.cudaHostRegister.assert_called_with(2**40, 32, 0)


def test_cgroup_path_does_not_escape_root(tmp_path):
    from orbit_x2v.hardware import _iter_cgroup_ancestors
    for rel in (r"sub\..\..\escape", r"C:\host", "/x/../y"):
        assert _iter_cgroup_ancestors(tmp_path, rel) == [tmp_path]


def test_late_wrapper_rejects_identity_owned_state():
    base = torch.nn.Linear(2, 2)
    base._v = object()
    for attr, value in (("_combined_linear", object()), ("_prefetch", {}), ("_pins", {"weights": {}})):
        setattr(base, attr, value)
        with pytest.raises(RuntimeError):
            SVDQuantBypassLinear(base)
        delattr(base, attr)
    wrapper = SVDQuantBypassLinear(base)
    assert wrapper.__dict__["_pins"] is base.__dict__["_pins"]
    wrapper._combined_linear = object()
    del wrapper._combined_linear
    assert wrapper._combined_linear is None and not hasattr(base, "_combined_linear")

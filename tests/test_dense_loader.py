#!/usr/bin/env python3
"""Standalone unit tests for orbit_x2v.dense.loader (SVDQuantBypassLinear + pruned H3 loader)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v.dense.loader import SVDQuantBypassLinear, load_pruned_diffusion_model  # noqa: E402
from orbit_x2v.dense.runner import DEFAULT_COMFYUI_ROOT, DEFAULT_MODELS_DIR  # noqa: E402


def test_svdquant_bypass_linear_math() -> None:
    torch.manual_seed(7)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base = torch.nn.Linear(64, 32, bias=False, dtype=torch.bfloat16, device=dev)
    A = torch.randn((16, 64), dtype=torch.bfloat16, device=dev) * 0.1
    B = torch.randn((32, 16), dtype=torch.bfloat16, device=dev) * 0.1
    wrap = SVDQuantBypassLinear(base, A, B, scale=1.0).to(dev)
    x = torch.randn((2, 10, 64), dtype=torch.bfloat16, device=dev)
    got = wrap(x)
    ref_fused = torch.addmm(base(x).reshape(-1, 32), (x.reshape(-1, 64) @ A.t()), B.t(), alpha=1.0).view_as(got)
    diff = (got - ref_fused).abs().max().item()
    print(f"[test_svdquant_bypass:{dev}] max_abs_diff={diff:.6f}")
    assert diff == 0.0


def test_load_minimini_fl2va_unet() -> None:
    env_unet = os.environ.get("ORBIT_X2V_H3_TEST_UNET")
    if env_unet:
        unet_path = Path(env_unet)
    else:
        unet_path = DEFAULT_MODELS_DIR / "diffusion_models_pruned/minimini-h3-fl2va-svdq-v1.0.safetensors"
    if not unet_path.exists():
        print(f"[SKIP] FL2VA SVDQ checkpoint missing at {unet_path}")
        return
    if not DEFAULT_COMFYUI_ROOT.exists():
        print("[SKIP] ComfyUI backend missing")
        return

    sys.path.insert(0, str(DEFAULT_COMFYUI_ROOT))
    import comfy.cli_args

    comfy.cli_args.args.models_directory = str(DEFAULT_MODELS_DIR)
    import comfy.model_management

    patcher = load_pruned_diffusion_model(unet_path)
    dm = patcher.model.diffusion_model
    svd_mods = [m for m in dm.modules() if isinstance(m, SVDQuantBypassLinear)]
    widths = {i: dm.blocks[i].mlp.fc1.out_features // 2 for i in (0, 10, 24, 25, 49)}
    print(f"[test_dense_loader] svd_bypass_count={len(svd_mods)}, mlp_widths={widths}")
    assert len(svd_mods) == 100
    assert all(w == 14336 for w in widths.values())
    del patcher, dm
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()

    print("STANDALONE_DENSE_LOADER_TESTS_PASSED")


def test_validate_w3a8_int8_runtime_checks_comfy_and_kitchen(monkeypatch) -> None:
    import importlib.metadata
    import json
    import types
    import pytest
    from orbit_x2v.dense.loader import validate_w3a8_int8_runtime

    non_w3a8 = {"_quantization_metadata": json.dumps({"layers": {"b.0": {"format": "asym_w4a8_int8"}}})}
    validate_w3a8_int8_runtime(non_w3a8, "fl2va.safetensors")

    w3a8_meta = {"_quantization_metadata": json.dumps({"layers": {"b.10": {"format": "w3a8_int8"}}})}
    comfy_pkg = types.ModuleType("comfy")
    quant_ops_mod = types.ModuleType("comfy.quant_ops")
    quant_ops_mod.QUANT_ALGOS = {"asym_w4a8_int8": object(), "w3a8_int8": object()}
    comfy_pkg.quant_ops = quant_ops_mod
    monkeypatch.setitem(sys.modules, "comfy", comfy_pkg)
    monkeypatch.setitem(sys.modules, "comfy.quant_ops", quant_ops_mod)
    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: "0.2.42" if pkg == "comfy-kitchen" else "1.0.0")
    validate_w3a8_int8_runtime(w3a8_meta, "ref2va.safetensors")

    # Old comfy-kitchen <= 0.2.40 must fail fast with explicit bilingual upgrade instructions
    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: "0.2.40")
    with pytest.raises(RuntimeError, match="comfy-kitchen>=0.2.42"):
        validate_w3a8_int8_runtime(w3a8_meta, "ref2va.safetensors")

    # Old ComfyUI lacking w3a8_int8 in QUANT_ALGOS must also fail fast cleanly
    quant_ops_mod.QUANT_ALGOS = {"asym_w4a8_int8": object()}
    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: "0.2.42")
    with pytest.raises(RuntimeError, match="w3a8_int8"):
        validate_w3a8_int8_runtime(w3a8_meta, "ref2va.safetensors")


def test_svdquant_lora_310_full_match_and_equivalence() -> None:
    import types
    from orbit_x2v.dense.loader import (
        SVDQuantBypassLinear,
        apply_lora_to_svdquant_model,
        clear_svdquant_lora_adapters,
    )

    torch.manual_seed(17)
    H, FFN = 16, 24

    class _MiniAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = torch.nn.Linear(H, 3 * H, bias=False, dtype=torch.float32)
            self.out_proj = torch.nn.Linear(H, H, bias=False, dtype=torch.float32)

    class _MiniMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(H, 2 * FFN, bias=False, dtype=torch.float32)
            self.fc2 = torch.nn.Linear(FFN, H, bias=False, dtype=torch.float32)

    class _MiniBlock(torch.nn.Module):
        def __init__(self, wrap_svdq: bool):
            super().__init__()
            self.attn = _MiniAttn()
            self.mlp = _MiniMLP()
            if wrap_svdq:
                for parent, attr, out_d, in_d in (
                    (self.attn, "qkv_proj", 3 * H, H),
                    (self.attn, "out_proj", H, H),
                ):
                    orig = getattr(parent, attr)
                    setattr(
                        parent,
                        attr,
                        SVDQuantBypassLinear(
                            orig,
                            torch.randn(4, in_d, dtype=torch.bfloat16) * 0.05,
                            torch.randn(out_d, 4, dtype=torch.bfloat16) * 0.05,
                            scale=1.0,
                        ),
                    )

    class _MiniDM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # 50 blocks (all 50 wrapped attn qkv_proj+out_proj = 100 SVDQuantBypassLinear) + 2 token refiner blocks
            self.blocks = torch.nn.ModuleList([_MiniBlock(wrap_svdq=True) for _ in range(50)])
            self.token_refiner = types.SimpleNamespace()
            tr = torch.nn.Module()
            tr.blocks = torch.nn.ModuleList([_MiniBlock(wrap_svdq=False) for _ in range(2)])
            self.token_refiner = tr

    dm = _MiniDM().to(torch.bfloat16)

    # 1) Native ComfyUI LoRA naming across blocks 0..49
    native_lora: dict[str, torch.Tensor] = {}
    for bi in range(50):
        for leaf, in_d, out_d in (
            ("attn.qkv_proj", H, 3 * H),
            ("attn.out_proj", H, H),
            ("mlp.fc1", H, 2 * FFN),
            ("mlp.fc2", FFN, H),
        ):
            kbase = f"lora_unet_blocks_{bi}_{leaf.replace('.', '_')}"
            native_lora[f"{kbase}.lora_down.weight"] = torch.randn(4, in_d, dtype=torch.bfloat16) * 0.1
            native_lora[f"{kbase}.lora_up.weight"] = torch.randn(out_d, 4, dtype=torch.bfloat16) * 0.1
            native_lora[f"{kbase}.alpha"] = torch.tensor(8.0)

    rep_native = apply_lora_to_svdquant_model(dm, native_lora, strength_model=0.5)
    assert rep_native.total_lora_modules == 200
    assert rep_native.matched_keys == 200
    assert rep_native.svdquant_wrapped_hits == 100
    assert rep_native.standard_module_hits == 100
    assert rep_native.unmatched_keys == []
    assert clear_svdquant_lora_adapters(dm) == 200

    # 2) Full 312-key Diffusers MiniMax-H3 LoRA (100 SVDQuant wrapped + 212 unwrapped = 312/312)
    diff_lora: dict[str, torch.Tensor] = {}
    for prefix, count in (("transformer.transformer_blocks", 50), ("transformer.token_refiner.refiner_blocks", 2)):
        for bi in range(count):
            for leaf, in_d, out_d in (
                ("attn.to_q", H, H),
                ("attn.to_k", H, H),
                ("attn.to_v", H, H),
                ("attn.to_out.0", H, H),
                ("ff.net.0.proj", H, 2 * FFN),
                ("ff.net.2", FFN, H),
            ):
                kb = f"{prefix}.{bi}.{leaf}"
                diff_lora[f"{kb}.lora_A.weight"] = torch.randn(4, in_d, dtype=torch.bfloat16) * 0.1
                diff_lora[f"{kb}.lora_B.weight"] = torch.randn(out_d, 4, dtype=torch.bfloat16) * 0.1

    # Snapshot pre-LoRA weights on block 10 (SVDQuant qkv_proj + plain mlp.fc1)
    x = torch.randn(2, 5, H, dtype=torch.bfloat16)
    blk10 = dm.blocks[10]
    blk10_ref_qkv_base = blk10.attn.qkv_proj.base.weight.detach().float()
    blk10_ref_qkv_svdq = (blk10.attn.qkv_proj.lora_B.float() @ blk10.attn.qkv_proj.lora_A.float())
    blk10_ref_fc1_base = blk10.mlp.fc1.weight.detach().float()

    rep_diff = apply_lora_to_svdquant_model(dm, diff_lora, strength_model=0.75)
    assert rep_diff.total_lora_modules == 312
    assert rep_diff.matched_keys == 312
    assert rep_diff.svdquant_wrapped_hits == 200  # 50 * (to_q, to_k, to_v, to_out.0) on 100 wrapped modules!
    assert rep_diff.unmatched_keys == []

    # Check qkv_proj equivalence with independent Q/K/V LoRA deltas
    y_qkv = blk10.attn.qkv_proj(x).float()
    dq = 0.75 * (diff_lora["transformer.transformer_blocks.10.attn.to_q.lora_B.weight"].float() @ diff_lora["transformer.transformer_blocks.10.attn.to_q.lora_A.weight"].float())
    dk = 0.75 * (diff_lora["transformer.transformer_blocks.10.attn.to_k.lora_B.weight"].float() @ diff_lora["transformer.transformer_blocks.10.attn.to_k.lora_A.weight"].float())
    dv = 0.75 * (diff_lora["transformer.transformer_blocks.10.attn.to_v.lora_B.weight"].float() @ diff_lora["transformer.transformer_blocks.10.attn.to_v.lora_A.weight"].float())
    w_qkv_eff = blk10_ref_qkv_base + blk10_ref_qkv_svdq + torch.cat([dq, dk, dv], dim=0)
    ref_qkv = torch.nn.functional.linear(x.float(), w_qkv_eff)
    assert torch.allclose(y_qkv, ref_qkv, atol=2e-2, rtol=1e-2)

    # Check mlp.fc1 SwiGLU [val, gate] -> [gate, val] half-swap equivalence
    y_fc1 = blk10.mlp.fc1(x).float()
    dfc1 = 0.75 * (diff_lora["transformer.transformer_blocks.10.ff.net.0.proj.lora_B.weight"].float() @ diff_lora["transformer.transformer_blocks.10.ff.net.0.proj.lora_A.weight"].float())
    dfc1_swapped = torch.cat([dfc1[FFN:], dfc1[:FFN]], dim=0)
    ref_fc1 = torch.nn.functional.linear(x.float(), blk10_ref_fc1_base + dfc1_swapped)
    assert torch.allclose(y_fc1, ref_fc1, atol=2e-2, rtol=1e-2)

    # Verify `_apply()` migrates attached runtime LoRA adapters with `.to(...)`
    assert blk10.attn.qkv_proj.lora_adapter_count == 3
    blk10.attn.qkv_proj.to(dtype=torch.float32)
    assert all(d.dtype == torch.float32 and u.dtype == torch.float32 for d, u, _, _ in blk10.attn.qkv_proj._lora_adapters)
    blk10.attn.qkv_proj.to(dtype=torch.bfloat16)

    assert clear_svdquant_lora_adapters(dm) == 312
    assert torch.allclose(blk10.mlp.fc1(x).float(), torch.nn.functional.linear(x, blk10.mlp.fc1.base.weight).float(), atol=1e-5)


def test_should_drop_page_cache_respects_headroom(monkeypatch, tmp_path) -> None:
    import orbit_x2v.hardware as hw_mod
    from orbit_x2v.dense.loader import _should_drop_page_cache

    f = tmp_path / "dummy.safetensors"
    f.write_bytes(b"0" * 1024)
    monkeypatch.setattr(hw_mod, "read_cgroup_available_mb", lambda: 512.0)
    assert _should_drop_page_cache(f) is True
    monkeypatch.setattr(hw_mod, "read_cgroup_available_mb", lambda: 65536.0)
    import psutil as _ps
    vm = _ps.virtual_memory()
    fake_vm = vm._replace(available=64 * (1024**3))
    monkeypatch.setattr(_ps, "virtual_memory", lambda: fake_vm)
    assert _should_drop_page_cache(f) is False


def test_should_use_parallel_loader_respects_aimdo_and_headroom(monkeypatch, tmp_path) -> None:
    import types
    import psutil as _ps
    import orbit_x2v.hardware as hw_mod
    import orbit_x2v.dense.loader as loader_mod
    from orbit_x2v.dense.loader import _should_use_parallel_loader

    monkeypatch.setattr(loader_mod, "_is_rotational_storage", lambda _p: False)
    monkeypatch.setattr(loader_mod, "detect_storage_kind", lambda _p: "non_rotational")

    f = tmp_path / "dummy.safetensors"
    f.write_bytes(b"0" * 1024)

    comfy_pkg = types.ModuleType("comfy")
    mem_mod = types.ModuleType("comfy.memory_management")
    mem_mod.aimdo_enabled = False
    comfy_pkg.memory_management = mem_mod
    monkeypatch.setitem(sys.modules, "comfy", comfy_pkg)
    monkeypatch.setitem(sys.modules, "comfy.memory_management", mem_mod)

    vm = _ps.virtual_memory()
    monkeypatch.setattr(_ps, "virtual_memory", lambda: vm._replace(available=64 * (1024**3)))
    monkeypatch.setattr(hw_mod, "read_cgroup_available_mb", lambda: 65536.0)

    assert _should_use_parallel_loader(f, 1) is False

    mem_mod.aimdo_enabled = True
    assert _should_use_parallel_loader(f, 8) is False

    mem_mod.aimdo_enabled = False
    monkeypatch.setattr(hw_mod, "read_cgroup_available_mb", lambda: 512.0)
    assert _should_use_parallel_loader(f, 8) is False

    monkeypatch.setattr(hw_mod, "read_cgroup_available_mb", lambda: 65536.0)
    assert _should_use_parallel_loader(f, 8) is True


def test_runner_clear_vram_discard_models_skips_cpu_offload(monkeypatch, tmp_path) -> None:
    import types
    from orbit_x2v.dense.runner import MiniMaxH3Runner

    events: list[tuple] = []

    class _Fin:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def detach(self) -> None:
            events.append(("fin_detach", self.tag))

    class _MP:
        def cleanup(self) -> None:
            events.append(("cleanup",))

        def detach(self, unpatch_all: bool = True) -> None:
            events.append(("detach", unpatch_all))

    lm = types.SimpleNamespace(
        model=_MP(),
        model_finalizer=_Fin("m"),
        _patcher_finalizer=_Fin("p"),
        real_model=object(),
    )

    comfy_pkg = types.ModuleType("comfy")
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.current_loaded_models = [lm]
    mm_mod.unload_all_models = lambda: events.append(("unload_all",))
    mm_mod.soft_empty_cache = lambda: events.append(("soft_empty",))
    comfy_pkg.model_management = mm_mod
    monkeypatch.setitem(sys.modules, "comfy", comfy_pkg)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm_mod)

    dummy_file = tmp_path / "dummy.safetensors"
    dummy_file.write_bytes(b"1234")
    MiniMaxH3Runner._clear_vram(discard_models=True, drop_cache_paths=[dummy_file])

    assert mm_mod.current_loaded_models == []
    assert lm.real_model is None
    assert ("detach", False) in events
    assert ("detach", True) not in events
    assert ("unload_all",) not in events
    assert ("soft_empty",) in events

    # Also verify empty current_loaded_models list does not raise UnboundLocalError
    MiniMaxH3Runner._clear_vram(discard_models=True, drop_cache_paths=[dummy_file])

    # Dynamic ModelPatcher must release VBAR GPU allocations cleanly via unpatch_model(unpatch_weights=True)
    dyn_events: list[tuple] = []

    class _DynMP:
        def is_dynamic(self) -> bool:
            return True

        def unpatch_model(self, device_to=None, unpatch_weights=True) -> None:
            dyn_events.append(("unpatch_model", device_to, unpatch_weights))

        def cleanup(self) -> None:
            dyn_events.append(("cleanup",))

        def detach(self, unpatch_all: bool = True) -> None:
            dyn_events.append(("detach", unpatch_all))

    mm_mod.current_loaded_models = [
        types.SimpleNamespace(model=_DynMP(), model_finalizer=None, _patcher_finalizer=None, real_model=object())
    ]
    MiniMaxH3Runner._clear_vram(discard_models=True, drop_cache_paths=[dummy_file])
    assert mm_mod.current_loaded_models == []
    assert ("unpatch_model", None, True) in dyn_events
    assert ("cleanup",) in dyn_events
    assert ("detach", False) in dyn_events


def test_fixed_slot_streamer_skips_pinning_when_cgroup_headroom_tight(monkeypatch) -> None:
    import orbit_x2v.hardware as hw_mod
    from orbit_x2v.dense.streaming import FixedSlotBlockStreamer

    class _Blk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros((8, 8), dtype=torch.float32), requires_grad=False)

    dm = torch.nn.Module()
    dm.blocks = torch.nn.ModuleList([_Blk() for _ in range(3)])

    monkeypatch.setattr(hw_mod, "read_cgroup_available_mb", lambda: 512.0)
    streamer = FixedSlotBlockStreamer(dm, keep_gpu_blocks=1, device="cpu", pin_host=True, pack_workers=1)
    assert streamer.pinned_host is False
    streamer.close()


def test_lora_shape_mismatch_fails_fast() -> None:
    import pytest
    from orbit_x2v.dense.loader import SVDQuantBypassLinear, apply_lora_to_svdquant_model

    base = torch.nn.Linear(16, 20, bias=False, dtype=torch.bfloat16)
    wrap = SVDQuantBypassLinear(base, torch.randn(4, 16, dtype=torch.bfloat16), torch.randn(20, 4, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="out_features/rank mismatch"):
        wrap.add_lora_adapter(torch.randn(4, 16, dtype=torch.bfloat16), torch.randn(32, 4, dtype=torch.bfloat16))

    dm = torch.nn.Module()
    dm.blocks = torch.nn.ModuleList([torch.nn.Module()])
    dm.blocks[0].mlp = torch.nn.Module()
    dm.blocks[0].mlp.fc1 = torch.nn.Linear(16, 20, bias=False, dtype=torch.bfloat16)
    lora_sd = {
        "diffusion_model.blocks.0.mlp.fc1.lora_A.weight": torch.randn(4, 16, dtype=torch.bfloat16),
        "diffusion_model.blocks.0.mlp.fc1.lora_B.weight": torch.randn(32, 4, dtype=torch.bfloat16),
    }
    with pytest.raises(ValueError, match="LoRA shape mismatch"):
        apply_lora_to_svdquant_model(dm, lora_sd)


def test_clear_vram_guards_fadvise_on_high_ram(monkeypatch, tmp_path) -> None:
    import types
    import orbit_x2v.dense.loader as loader_mod
    import orbit_x2v.pinned_memory as pm_mod
    from orbit_x2v.dense.runner import MiniMaxH3Runner

    dropped: list[str] = []
    monkeypatch.setattr(pm_mod, "fadvise_dontneed", lambda p: dropped.append(str(p)))
    comfy_pkg = types.ModuleType("comfy")
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.current_loaded_models = []
    mm_mod.unload_all_models = lambda: None
    mm_mod.soft_empty_cache = lambda: None
    comfy_pkg.model_management = mm_mod
    monkeypatch.setitem(sys.modules, "comfy", comfy_pkg)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm_mod)

    dummy = tmp_path / "m.safetensors"
    dummy.write_bytes(b"1234")
    monkeypatch.setattr(loader_mod, "_should_drop_page_cache", lambda _p: False)
    MiniMaxH3Runner._clear_vram(discard_models=True, drop_cache_paths=[dummy])
    assert dropped == []

    monkeypatch.setattr(loader_mod, "_should_drop_page_cache", lambda _p: True)
    MiniMaxH3Runner._clear_vram(discard_models=True, drop_cache_paths=[dummy])
    assert dropped == [str(dummy)]


def test_load_pruned_diffusion_model_fails_fast_on_w3a8_header(monkeypatch, tmp_path) -> None:
    import importlib.metadata
    import json
    import struct
    import types
    import pytest
    import orbit_x2v.dense.parallel_loader as pl_mod

    ckpt = tmp_path / "dummy_w3a8.safetensors"
    hdr = {
        "__metadata__": {"_quantization_metadata": json.dumps({"layers": {"blocks.0.mlp.fc1": {"format": "w3a8_int8"}}})},
        "dummy": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
    }
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    with ckpt.open("wb") as fd:
        fd.write(struct.pack("<Q", len(hdr_bytes)))
        fd.write(hdr_bytes)
        fd.write(b"\x00" * 16)

    for sub in ("model_detection", "model_management", "model_patcher", "ops", "storage", "utils", "quant_ops"):
        monkeypatch.setitem(sys.modules, f"comfy.{sub}", types.ModuleType(f"comfy.{sub}"))
    monkeypatch.setitem(sys.modules, "comfy", types.ModuleType("comfy"))
    sys.modules["comfy.quant_ops"].QUANT_ALGOS = {"w3a8_int8": object()}

    def _forbid_payload(*_a, **_kw):
        raise AssertionError("must not read tensor payload before header validation")

    sys.modules["comfy.utils"].load_torch_file = _forbid_payload
    monkeypatch.setattr(pl_mod, "load_safetensors_parallel", _forbid_payload)
    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: "0.2.40" if pkg == "comfy-kitchen" else "0.0.0")

    with pytest.raises(RuntimeError, match="w3a8_int8"):
        load_pruned_diffusion_model(ckpt)


def test_validate_h3_checkpoint_runtime_guards_adaln_and_convrot(monkeypatch) -> None:
    import types
    import pytest
    from orbit_x2v.dense.loader import validate_h3_checkpoint_runtime

    comfy_pkg = types.ModuleType("comfy")
    comfy_pkg.__file__ = "/fake/comfy/__init__.py"
    mm_mod = types.ModuleType("comfy.ldm.minimax.model")

    class _OldMiniMaxH3Model:
        def __init__(self, hidden_size=5376):
            pass

    mm_mod.MiniMaxH3Model = _OldMiniMaxH3Model
    qops_mod = types.ModuleType("comfy.quant_ops")
    qops_mod.QUANT_ALGOS = {"float8_e4m3fn": object()}

    monkeypatch.setitem(sys.modules, "comfy", comfy_pkg)
    monkeypatch.setitem(sys.modules, "comfy.ldm", types.ModuleType("comfy.ldm"))
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax", types.ModuleType("comfy.ldm.minimax"))
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax.model", mm_mod)
    monkeypatch.setitem(sys.modules, "comfy.quant_ops", qops_mod)

    with pytest.raises(RuntimeError, match="adaln_curve_grid"):
        validate_h3_checkpoint_runtime({"adaln_t_table": {}}, {}, "l1ngzi_fl2va_dit_16g.safetensors")

    with pytest.raises(RuntimeError, match="int8_convrot"):
        validate_h3_checkpoint_runtime({"blocks.0.mlp.fc1.comfy_quant": {}}, {}, "matlowai_int8_convrot.safetensors")

    # Updated ComfyUI classes pass cleanly
    class _NewMiniMaxH3Model:
        def __init__(self, hidden_size=5376, adaln_curve_grid=None):
            pass

    mm_mod.MiniMaxH3Model = _NewMiniMaxH3Model
    qops_mod.QUANT_ALGOS["int8_tensorwise"] = object()
    validate_h3_checkpoint_runtime(
        {"adaln_t_table": {}, "blocks.0.mlp.fc1.comfy_quant": {}},
        {},
        "modern_h3.safetensors",
    )


def test_rotational_storage_disables_parallel_loader(monkeypatch, tmp_path) -> None:
    import orbit_x2v.dense.loader as loader_mod

    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(b"1234")
    monkeypatch.setattr(loader_mod, "_should_drop_page_cache", lambda _p: False)

    monkeypatch.setattr(loader_mod, "_is_rotational_storage", lambda _p: True)
    assert loader_mod._should_use_parallel_loader(ckpt, 8) is False

    monkeypatch.setattr(loader_mod, "_is_rotational_storage", lambda _p: False)
    monkeypatch.setattr(loader_mod, "detect_storage_kind", lambda _p: "unknown")
    assert loader_mod._should_use_parallel_loader(ckpt, 8) is False

    monkeypatch.setattr(loader_mod, "detect_storage_kind", lambda _p: "non_rotational")
    assert loader_mod._should_use_parallel_loader(ckpt, 8) is True


def test_load_pruned_diffusion_model_fails_fast_on_unresolved_svdquant_lora(monkeypatch, tmp_path) -> None:
    import types
    import pytest
    import orbit_x2v.dense.loader as loader_mod

    ckpt = tmp_path / "dummy_non_blocks.safetensors"
    ckpt.write_bytes(b"1234")

    fake_sd = {
        "custom_proj.weight": torch.zeros(4, 4),
        "missing_sub.proj.lora_A": torch.zeros(2, 4),
        "missing_sub.proj.lora_B": torch.zeros(4, 2),
    }

    comfy_pkg = types.ModuleType("comfy")
    comfy_pkg.utils = types.SimpleNamespace(
        load_torch_file=lambda _p, return_metadata=True: (dict(fake_sd), {"orbit_x2v_svdquant": '{"rank":2,"alpha":2}'}),
        convert_old_quants=lambda sd, _p, metadata=None: (sd, metadata),
        state_dict_prefix_replace=lambda sd, _m, filter_keys=True: sd,
        calculate_parameters=lambda _sd: 16,
        weight_dtype=lambda _sd: torch.bfloat16,
    )
    comfy_pkg.model_detection = types.SimpleNamespace(
        unet_prefix_from_state_dict=lambda _sd: "",
        model_config_from_unet=lambda _sd, _p, metadata=None: types.SimpleNamespace(
            supported_inference_dtypes=[torch.bfloat16],
            quant_config=None,
            unet_config={},
            optimizations={},
            custom_operations=None,
            set_inference_dtype=lambda *_a, **_kw: None,
            get_model=lambda _sd, _p: types.SimpleNamespace(
                diffusion_model=torch.nn.Module(),  # has NO .blocks and NO missing_sub
                manual_cast_dtype=None,
                to=lambda *_a, **_kw: None,
                load_model_weights=lambda sd, _p, assign=False: sd.clear(),
            ),
        ),
    )
    comfy_pkg.model_management = types.SimpleNamespace(
        get_torch_device=lambda: torch.device("cpu"),
        unet_offload_device=lambda: torch.device("cpu"),
        unet_dtype=lambda **_kw: torch.bfloat16,
        unet_manual_cast=lambda *_a, **_kw: None,
        is_device_cpu=lambda _d: True,
        archive_model_dtypes=lambda _m: None,
        module_size=lambda _m: 64,
    )
    comfy_pkg.model_patcher = types.SimpleNamespace(
        CoreModelPatcher=lambda m, **_kw: types.SimpleNamespace(model=m, is_dynamic=lambda: False),
        ModelPatcher=lambda m, **_kw: types.SimpleNamespace(model=m, is_dynamic=lambda: False),
    )
    comfy_pkg.ops = types.SimpleNamespace(pick_operations=lambda *_a, **_kw: None)
    comfy_pkg.storage = types.SimpleNamespace(state_dict_fast_disk=lambda _sd: False)

    for k, v in {
        "comfy": comfy_pkg,
        "comfy.utils": comfy_pkg.utils,
        "comfy.model_detection": comfy_pkg.model_detection,
        "comfy.model_management": comfy_pkg.model_management,
        "comfy.model_patcher": comfy_pkg.model_patcher,
        "comfy.ops": comfy_pkg.ops,
        "comfy.storage": comfy_pkg.storage,
    }.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.setattr(loader_mod, "_should_use_parallel_loader", lambda _p, _w: False)
    monkeypatch.setattr(loader_mod, "validate_h3_checkpoint_runtime", lambda *_a: None)

    with pytest.raises(RuntimeError, match="Cannot attach SVDQuant bypass module"):
        loader_mod.load_pruned_diffusion_model(ckpt, parallel_workers=1)


if __name__ == "__main__":
    test_svdquant_bypass_linear_math()
    test_load_minimini_fl2va_unet()
    test_svdquant_lora_310_full_match_and_equivalence()

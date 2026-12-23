"""Tests for NVMe Tier-3 zero-mmap block-streaming ComfyUI calibration."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest


def _make_synthetic_4block_model(dim: int = 64, n_blocks: int = 4, *, device: str = "cpu"):
    import torch
    import torch.nn as nn

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim, device=device)
            self.q = nn.Linear(dim, dim, bias=True, device=device)
            self.k = nn.Linear(dim, dim, bias=False, device=device)
            self.out = nn.Linear(dim, dim, bias=True, device=device)
            self.scale_shift = nn.Parameter(torch.zeros((1, dim), device=device))
            self.register_buffer("buf_scale", torch.ones((1, dim), device=device))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x) * self.buf_scale + self.scale_shift
            return x + self.out(self.q(h) + self.k(h))

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(dim, dim, bias=True, device=device)
            self.transformer_blocks = nn.ModuleList([_Block() for _ in range(n_blocks)])
            self.out_norm = nn.LayerNorm(dim, device=device)
            self.out_proj = nn.Linear(dim, dim, bias=False, device=device)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            for blk in self.transformer_blocks:
                h = blk(h)
            return self.out_proj(self.out_norm(h))

    return _Model()


def test_nvme_block_streamer_parity_and_zero_safe_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import safetensors
    import torch
    from safetensors.torch import save_file

    from orbit_x2v.comfy_bridge.nvme_calibration import (
        CheckpointTensorIndex,
        NVMeBlockStreamer,
        _make_meta_placeholder,
        _resolve_owner_and_attr,
        _set_leaf_tensor,
        compute_tier3_blocks_per_pass,
    )
    from orbit_x2v.comfy_bridge.quantize_calibrate import GenericBlockHessianCollector, load_block_hessians
    from orbit_x2v.quantize.contracts import LayerDescriptor
    from orbit_x2v.quantize.writer import SafetensorsStreamReader

    # Fail test immediately if safe_open is ever invoked by Tier-3
    monkeypatch.setattr(
        safetensors,
        "safe_open",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Tier-3 must never call safetensors.safe_open")),
    )

    torch.manual_seed(42)
    ref_model = _make_synthetic_4block_model(dim=64, n_blocks=4, device="cpu").eval()
    ckpt_p = tmp_path / "synth_4blk.safetensors"
    sd = {k: v.detach().cpu().contiguous() for k, v in ref_model.state_dict().items()}
    save_file(sd, str(ckpt_p))

    x = torch.randn((2, 12, 64), dtype=torch.float32)
    with torch.inference_mode():
        y_ref = ref_model(x)

    by_block: dict[int, list[LayerDescriptor]] = {}
    for b in range(4):
        by_block[b] = [
            LayerDescriptor(name=f"transformer_blocks.{b}.q", out_features=64, in_features=64, block_idx=b, shared_input_group=f"b{b}.qk"),
            LayerDescriptor(name=f"transformer_blocks.{b}.k", out_features=64, in_features=64, block_idx=b, shared_input_group=f"b{b}.qk"),
            LayerDescriptor(name=f"transformer_blocks.{b}.out", out_features=64, in_features=64, block_idx=b),
        ]

    ref_hdir = tmp_path / "hess_ref"
    GenericBlockHessianCollector(ref_model, by_block, max_vram_gib=0.0, max_ram_gib=8.0, blocks_per_pass=4, force_cpu_accum=True).collect_chunks(
        lambda: ref_model(x), ref_hdir
    )

    for prefetch in (0, 1):
        meta_model = _make_synthetic_4block_model(dim=64, n_blocks=4, device="meta").eval()
        with SafetensorsStreamReader(ckpt_p) as reader:
            idx = CheckpointTensorIndex(reader)
            assert len(idx.streamed_blocks) == 4
            assert len(idx.resident_tensors) > 0
            # Materialize resident tensors
            for e in idx.resident_tensors:
                owner, attr, is_p = _resolve_owner_and_attr(meta_model, e.model_key)
                t = torch.empty(e.shape, dtype=e.dtype, device="cpu")
                reader.read_tensor_into(e.file_key, t)
                _set_leaf_tensor(owner, attr, t, is_param=is_p)
            # Keep block tensors on meta
            for b_ents in idx.streamed_blocks.values():
                for e in b_ents:
                    owner, attr, is_p = _resolve_owner_and_attr(meta_model, e.model_key)
                    _set_leaf_tensor(owner, attr, _make_meta_placeholder(e), is_param=is_p)

            streamer = NVMeBlockStreamer(meta_model, idx, device="cpu", prefetch=prefetch)
            streamer.install()
            try:
                y_out: list[torch.Tensor] = []

                def _fwd() -> None:
                    y_out.append(meta_model(x))

                hdir = tmp_path / f"hess_pf{prefetch}"
                GenericBlockHessianCollector(
                    meta_model, by_block, max_vram_gib=0.0, max_ram_gib=8.0, blocks_per_pass=2, force_cpu_accum=True
                ).collect_chunks(_fwd, hdir)
                assert torch.allclose(y_out[0], y_ref, atol=1e-6, rtol=1e-6)
                for b in range(4):
                    h_ref = load_block_hessians(ref_hdir / f"block_{b:02d}_hess.pt")
                    h_got = load_block_hessians(hdir / f"block_{b:02d}_hess.pt")
                    for ln in h_ref:
                        assert torch.allclose(h_got[ln].matrix, h_ref[ln].matrix, atol=1e-6, rtol=1e-5)
            finally:
                streamer.close()
            # Assert stats AFTER close() so trailing prefetch future has completed deterministically.
            st = streamer.stats()
            exp_loads = 8 if prefetch == 0 else 9  # prefetch=1 issues 1 trailing circular lookahead read
            assert st["streamed_bytes"] > 0 and st["n_block_loads"] == exp_loads
            # After close(), every streamed block parameter must be restored to meta
            for b in range(4):
                assert meta_model.transformer_blocks[b].q.weight.device.type == "meta"
            assert not any(t.name == "orbit-nvme-calib-io" for t in threading.enumerate())

    # Reject unsafe manual blocks_per_pass
    with pytest.raises(MemoryError, match="Unsafe --blocks-per-pass"):
        compute_tier3_blocks_per_pass(
            by_block,
            [0, 1, 2, 3],
            max_ram_gib=6.0,
            resident_bytes=1024,
            max_block_bytes=1024,
            prefetch=0,
            requested=4,
            estimate_block_hess_bytes_fn=lambda _ls: 2 * (1024**3),
        )


def test_nvme_streamer_error_cleanup_no_dangling_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from safetensors.torch import save_file

    from orbit_x2v.comfy_bridge.nvme_calibration import (
        CheckpointTensorIndex,
        NVMeBlockStreamer,
        _make_meta_placeholder,
        _resolve_owner_and_attr,
        _set_leaf_tensor,
    )
    from orbit_x2v.quantize.writer import SafetensorsStreamReader

    ref_model = _make_synthetic_4block_model(dim=32, n_blocks=2, device="cpu").eval()
    ckpt_p = tmp_path / "err_2blk.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in ref_model.state_dict().items()}, str(ckpt_p))

    meta_model = _make_synthetic_4block_model(dim=32, n_blocks=2, device="meta").eval()
    with SafetensorsStreamReader(ckpt_p) as reader:
        idx = CheckpointTensorIndex(reader)
        for e in idx.resident_tensors:
            owner, attr, is_p = _resolve_owner_and_attr(meta_model, e.model_key)
            t = torch.empty(e.shape, dtype=e.dtype, device="cpu")
            reader.read_tensor_into(e.file_key, t)
            _set_leaf_tensor(owner, attr, t, is_param=is_p)
        for b_ents in idx.streamed_blocks.values():
            for e in b_ents:
                owner, attr, is_p = _resolve_owner_and_attr(meta_model, e.model_key)
                _set_leaf_tensor(owner, attr, _make_meta_placeholder(e), is_param=is_p)

        orig_read = reader.read_range_into
        calls = {"n": 0}

        def _boom_on_worker(file_offset: int, dst_mv: memoryview, *, fadvise_dontneed: bool = True) -> None:
            calls["n"] += 1
            if calls["n"] >= 2:
                raise OSError("injected NVMe worker read failure")
            return orig_read(file_offset, dst_mv, fadvise_dontneed=fadvise_dontneed)

        monkeypatch.setattr(reader, "read_range_into", _boom_on_worker)
        streamer = NVMeBlockStreamer(meta_model, idx, device="cpu", prefetch=1)
        streamer.install()
        try:
            with pytest.raises(OSError, match="injected NVMe worker read failure"):
                meta_model(torch.randn((1, 4, 32)))
        finally:
            streamer.close()
        assert not any(t.name == "orbit-nvme-calib-io" for t in threading.enumerate())
        assert meta_model.transformer_blocks[0].q.weight.device.type == "meta"


def test_nvme_rejects_quantized_checkpoint(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from orbit_x2v.comfy_bridge.nvme_calibration import CheckpointTensorIndex
    from orbit_x2v.quantize.writer import SafetensorsStreamReader

    qp = tmp_path / "quant.safetensors"
    save_file({"transformer_blocks.0.attn1.to_q.weight": torch.zeros((4, 4), dtype=torch.int8)}, str(qp), metadata={"_quantization_metadata": "{}"})
    with SafetensorsStreamReader(qp) as reader:
        with pytest.raises(ValueError, match="unquantized"):
            CheckpointTensorIndex(reader)


def test_h3_capture_block0_states_nvme_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    import torch
    import torch.nn as nn

    from orbit_x2v.comfy_bridge import nvme_calibration, quantize_h3

    class _FakeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = types.SimpleNamespace(qkv_proj=types.SimpleNamespace(weight=torch.empty((24, 8), device="meta")), heads=2, head_dim=4, q_norm=types.SimpleNamespace(eps=1e-6))
            self.mlp = types.SimpleNamespace(fc1=types.SimpleNamespace(weight=torch.empty((32, 8), device="meta")))
            self.adaln_proj = types.SimpleNamespace(linear=types.SimpleNamespace(weight=torch.empty((8, 4), dtype=torch.float32, device="meta")), apply_silu=True)
            self.norm1 = types.SimpleNamespace(eps=1e-6)

        def forward(self, x, t_emb, mod_segments, rope_freqs):
            return x

    class _FakeDM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_FakeBlock()])

    class _FakeMP:
        def __init__(self) -> None:
            self.model = types.SimpleNamespace(diffusion_model=_FakeDM())
            self.model_options: dict[str, Any] = {}

        def get_model_object(self, _name: str) -> Any:
            return object()

    events: list[str] = []

    class _FakeReader:
        def close(self) -> None:
            events.append("reader_close")

    class _FakeStreamer:
        def __init__(
            self,
            _dm: Any,
            _idx: Any,
            *,
            device: Any,
            prefetch: int,
            pinned_vram_bytes: int = 0,
            pinned_ram_bytes: int = 0,
        ) -> None:
            self.device = device
            self.pinned_bytes = int(pinned_vram_bytes)
            self.ram_cached_bytes = int(pinned_ram_bytes)
            self.index = types.SimpleNamespace(resident_bytes=16, max_block_bytes=16)
            events.append(f"streamer_init_pf{prefetch}")

        def install(self) -> None:
            events.append("streamer_install")

        def close(self) -> None:
            events.append("streamer_close")

    monkeypatch.setattr(nvme_calibration, "build_nvme_calibration_model", lambda *_a, **_kw: (_FakeMP(), _FakeReader(), object()))
    monkeypatch.setattr(nvme_calibration, "NVMeBlockStreamer", _FakeStreamer)

    fake_mm = types.SimpleNamespace(
        current_loaded_models=[],
        unload_all_models=lambda: events.append("mm_unload"),
        soft_empty_cache=lambda: None,
    )
    fake_cs = types.SimpleNamespace(calculate_sigmas=lambda *_a, **_kw: torch.tensor([1.0, 0.0]))
    fake_sd = types.SimpleNamespace(load_diffusion_model=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must not call load_diffusion_model in nvme mode")))
    fake_nodes = types.SimpleNamespace(
        BasicGuider=types.SimpleNamespace(execute=lambda mp, _cond: (mp,)),
        KSamplerSelect=types.SimpleNamespace(execute=lambda _name: ("euler",)),
        RandomNoise=types.SimpleNamespace(execute=lambda seed: (seed,)),
        SamplerCustomAdvanced=types.SimpleNamespace(
            execute=lambda _noise, guider, _sampler, _sigmas, _lat: (
                guider.model.diffusion_model.blocks[0](
                    torch.ones((1, 2, 8)), torch.ones((1, 4)), [], torch.ones((1, 2, 2))
                ),
                None,
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "comfy", types.SimpleNamespace(model_management=fake_mm, samplers=fake_cs, sd=fake_sd))
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)
    monkeypatch.setitem(sys.modules, "comfy.samplers", fake_cs)
    monkeypatch.setitem(sys.modules, "comfy.sd", fake_sd)
    monkeypatch.setitem(sys.modules, "comfy_extras", types.SimpleNamespace(nodes_custom_sampler=fake_nodes))
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_custom_sampler", fake_nodes)

    cond_p = tmp_path / "ref2va_scene_01_cond.pt"
    torch.save({"cond": "ok", "latent": "ok"}, cond_p)
    spec, samples = quantize_h3._capture_block0_states(
        tmp_path / "fake.safetensors",
        [cond_p],
        tmp_path / "states",
        steps_per_scene=2,
        calibration_loading="nvme",
        calibration_prefetch=1,
        max_ram_gib=24.0,
        max_vram_gib=16.0,
    )
    assert spec["n_blocks"] == 1 and spec["hidden"] == 8 and spec["adaln_dtype"] == torch.float32
    assert len(samples) == 1 and samples[0].is_file()
    assert "streamer_init_pf1" in events and "streamer_install" in events
    assert "streamer_close" in events and "reader_close" in events
    assert "mm_unload" not in events


def test_nvme_streamer_pinned_prefix_and_sync_methods(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from orbit_x2v.comfy_bridge.nvme_calibration import (
        CheckpointTensorIndex,
        NVMeBlockStreamer,
        _make_meta_placeholder,
        _resolve_owner_and_attr,
        _set_leaf_tensor,
    )
    from orbit_x2v.quantize.writer import SafetensorsStreamReader

    torch.manual_seed(7)
    ref_model = _make_synthetic_4block_model(dim=64, n_blocks=4, device="cpu").eval()
    ckpt_p = tmp_path / "pin_4blk.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in ref_model.state_dict().items()}, str(ckpt_p))

    x1 = torch.randn((2, 8, 64), dtype=torch.float32)
    x2 = torch.randn((2, 8, 64), dtype=torch.float32)
    with torch.inference_mode():
        y1_ref = ref_model(x1)
        y2_ref = ref_model(x2)

    for prefetch in (0, 1):
        meta_model = _make_synthetic_4block_model(dim=64, n_blocks=4, device="meta").eval()
        with SafetensorsStreamReader(ckpt_p) as reader:
            idx = CheckpointTensorIndex(reader)
            for e in idx.resident_tensors:
                owner, attr, is_p = _resolve_owner_and_attr(meta_model, e.model_key)
                t = torch.empty(e.shape, dtype=e.dtype, device="cpu")
                reader.read_tensor_into(e.file_key, t)
                _set_leaf_tensor(owner, attr, t, is_param=is_p)
            for b_ents in idx.streamed_blocks.values():
                for e in b_ents:
                    owner, attr, is_p = _resolve_owner_and_attr(meta_model, e.model_key)
                    _set_leaf_tensor(owner, attr, _make_meta_placeholder(e), is_param=is_p)

            blk0_bytes = sum(int(e.nbytes) for e in idx.streamed_blocks[0])
            blk1_bytes = sum(int(e.nbytes) for e in idx.streamed_blocks[1])
            pin_budget = blk0_bytes + blk1_bytes  # covers blocks 0 and 1 exactly

            streamer = NVMeBlockStreamer(meta_model, idx, device="cpu", prefetch=prefetch, pinned_vram_bytes=pin_budget)
            streamer.install()
            try:
                with torch.inference_mode():
                    y1 = meta_model(x1)
                    y2 = meta_model(x2)
                assert torch.allclose(y1, y1_ref, atol=1e-6, rtol=1e-6)
                assert torch.allclose(y2, y2_ref, atol=1e-6, rtol=1e-6)
                assert meta_model.transformer_blocks[0].q.weight.device.type == "cpu"
                assert meta_model.transformer_blocks[1].q.weight.device.type == "cpu"
                assert meta_model.transformer_blocks[2].q.weight.device.type == "meta"
                assert meta_model.transformer_blocks[3].q.weight.device.type == "meta"
            finally:
                streamer.close()

            st = streamer.stats()
            assert st["pinned_blocks"] == 2
            assert st["pinned_bytes"] == pin_budget
            # Pinned blocks 0,1 load once; unpinned 2,3 load twice (prefetch=1 adds 1 trailing lookahead on unpinned)
            exp_loads = 6 if prefetch == 0 else 7
            assert st["n_block_loads"] == exp_loads
            for b in range(4):
                assert meta_model.transformer_blocks[b].q.weight.device.type == "meta"
            assert not any(t.name == "orbit-nvme-calib-io" for t in threading.enumerate())


def test_plan_tier3_calibration_budget_and_eligibility(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    import torch
    from safetensors.torch import save_file

    from orbit_x2v.comfy_bridge import nvme_calibration
    from orbit_x2v.comfy_bridge.nvme_calibration import (
        CheckpointTensorIndex,
        is_sequential_replay_eligible,
        plan_tier3_calibration_budget,
    )
    from orbit_x2v.quantize.writer import SafetensorsStreamReader

    gib = 1024**3
    monkeypatch.setattr(
        nvme_calibration.psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(available=int(31.0 * gib)),
    )

    by_block = {b: [b] for b in range(48)}
    est_hess = lambda _ls: int(1.9 * gib)
    # 20 GiB VRAM (free 19 GiB), 31 GiB RAM, 48 LTX-2.5-like blocks
    plan = plan_tier3_calibration_budget(
        by_block,
        list(range(48)),
        max_ram_gib=27.0,
        max_vram_gib=18.0,
        free_vram_bytes=int(19.0 * gib),
        resident_bytes=int(1.2 * gib),
        max_block_bytes=int(0.8 * gib),
        prefetch=1,
        requested=0,
        estimate_block_hess_bytes_fn=est_hess,
        sequential_capture=False,
    )
    assert plan["ram_bpp"] == 9
    assert plan["max_gpu_bpp"] == 7
    assert plan["projected_passes"] == 3
    assert plan["total_bpp"] == 16
    assert plan["gpu_bpp"] == 7
    assert plan["ram_bpp_used"] == 9
    assert plan["pinned_vram_bytes"] >= 0

    # Also test tighter 16 GiB-like RAM case matching LTX-2.5 3080 scenario: ram_bpp=7, gpu_bpp=5 -> 4 passes
    monkeypatch.setattr(
        nvme_calibration.psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(available=int(21.6 * gib)),
    )
    plan_tight = plan_tier3_calibration_budget(
        by_block,
        list(range(48)),
        max_ram_gib=27.0,
        max_vram_gib=18.0,
        free_vram_bytes=int(19.0 * gib),
        resident_bytes=int(1.2 * gib),
        max_block_bytes=int(0.8 * gib),
        prefetch=1,
        requested=0,
        estimate_block_hess_bytes_fn=est_hess,
        sequential_capture=False,
    )
    assert plan_tight["ram_bpp"] == 7
    assert plan_tight["gpu_bpp"] == 5
    assert plan_tight["total_bpp"] == 12
    assert plan_tight["projected_passes"] == 4
    assert plan_tight["pinned_vram_bytes"] > gib

    seq_plan = plan_tier3_calibration_budget(
        by_block,
        list(range(48)),
        max_ram_gib=27.0,
        max_vram_gib=18.0,
        free_vram_bytes=int(19.0 * gib),
        resident_bytes=int(1.2 * gib),
        max_block_bytes=int(0.8 * gib),
        prefetch=1,
        requested=0,
        estimate_block_hess_bytes_fn=est_hess,
        sequential_capture=True,
    )
    assert seq_plan["gpu_bpp"] == 0
    assert seq_plan["projected_passes"] == 1
    assert seq_plan["pinned_vram_bytes"] == seq_plan["spare_vram_bytes"]

    with pytest.raises(MemoryError, match="Unsafe --blocks-per-pass"):
        plan_tier3_calibration_budget(
            by_block,
            list(range(48)),
            max_ram_gib=27.0,
            max_vram_gib=18.0,
            free_vram_bytes=int(19.0 * gib),
            resident_bytes=int(1.2 * gib),
            max_block_bytes=int(0.8 * gib),
            prefetch=1,
            requested=30,
            estimate_block_hess_bytes_fn=est_hess,
            sequential_capture=False,
        )

    # Heterogeneous double_blocks + single_blocks must be rejected
    het_p = tmp_path / "het.safetensors"
    save_file(
        {
            "double_blocks.0.w": torch.zeros((4, 4)),
            "single_blocks.0.w": torch.zeros((4, 4)),
        },
        str(het_p),
    )
    with SafetensorsStreamReader(het_p) as reader:
        ok, reason = is_sequential_replay_eligible(CheckpointTensorIndex(reader))
    assert not ok and "heterogeneous" in reason

    # Non-contiguous block indices must be rejected
    gap_p = tmp_path / "gap.safetensors"
    save_file(
        {
            "transformer_blocks.0.w": torch.zeros((4, 4)),
            "transformer_blocks.2.w": torch.zeros((4, 4)),
        },
        str(gap_p),
    )
    with SafetensorsStreamReader(gap_p) as reader:
        ok, reason = is_sequential_replay_eligible(CheckpointTensorIndex(reader))
    assert not ok and "non-contiguous" in reason

    # Contiguous homogeneous blocks are eligible
    hom_p = tmp_path / "hom.safetensors"
    save_file(
        {
            "transformer_blocks.0.w": torch.zeros((4, 4)),
            "transformer_blocks.1.w": torch.zeros((4, 4)),
        },
        str(hom_p),
    )
    with SafetensorsStreamReader(hom_p) as reader:
        ok, kind = is_sequential_replay_eligible(CheckpointTensorIndex(reader))
    assert ok and kind == "transformer_blocks"


def test_bounded_state_store_ram_and_disk_spill(tmp_path: Path) -> None:
    import torch
    from orbit_x2v.comfy_bridge.nvme_calibration import BoundedStateStore

    t1 = torch.randn((4, 8), dtype=torch.float32)
    t2 = torch.randn((4, 8), dtype=torch.float32)

    # 1) RAM-first: zero disk writes, zero spill dir created
    ram_parent = tmp_path / "ram_parent"
    ram_parent.mkdir()
    with BoundedStateStore(ram_parent, max_ram_gib=8.0, weights_only=True, min_live_avail_gib=0.0) as st:
        st.put("s0", {"x": t1})
        st.put("s0", {"x": t2})
        got = st.get("s0")
        assert torch.equal(got["x"], t2)
        stats = st.stats()
        assert stats["mode"] == "ram"
        assert stats["disk_write_gib"] == 0.0
        assert stats["disk_spill_count"] == 0
        assert not list(ram_parent.iterdir())

    # 2) Tight budget forces atomic spill to disk, cleans up on close()
    spill_parent = tmp_path / "spill_parent"
    spill_parent.mkdir()
    with BoundedStateStore(spill_parent, max_ram_gib=0.0, weights_only=True, min_live_avail_gib=0.0) as st:
        st.put("s0", {"x": t1})
        got = st.get("s0")
        assert torch.equal(got["x"], t1)
        stats = st.stats()
        assert stats["mode"] == "disk"
        assert stats["disk_spill_count"] == 1
        assert list(spill_parent.iterdir())
    assert not list(spill_parent.iterdir())


def test_nvme_streamer_tier2_host_ram_cache_and_io_estimate(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from orbit_x2v.comfy_bridge.nvme_calibration import (
        CheckpointTensorIndex,
        NVMeBlockStreamer,
        _make_meta_placeholder,
        _resolve_owner_and_attr,
        _set_leaf_tensor,
    )
    from orbit_x2v.quantize.streaming import estimate_quantize_plan
    from orbit_x2v.quantize.writer import SafetensorsStreamReader

    torch.manual_seed(13)
    ref_model = _make_synthetic_4block_model(dim=64, n_blocks=4, device="cpu").eval()
    ckpt_p = tmp_path / "tier2_4blk.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in ref_model.state_dict().items()}, str(ckpt_p))

    x1 = torch.randn((2, 8, 64), dtype=torch.float32)
    x2 = torch.randn((2, 8, 64), dtype=torch.float32)
    with torch.inference_mode():
        y1_ref = ref_model(x1)
        y2_ref = ref_model(x2)

    for prefetch in (0, 1):
        meta_model = _make_synthetic_4block_model(dim=64, n_blocks=4, device="meta").eval()
        with SafetensorsStreamReader(ckpt_p) as reader:
            idx = CheckpointTensorIndex(reader)
            for e in idx.resident_tensors:
                owner, attr, is_p = _resolve_owner_and_attr(meta_model, e.model_key)
                t = torch.empty(e.shape, dtype=e.dtype, device="cpu")
                reader.read_tensor_into(e.file_key, t)
                _set_leaf_tensor(owner, attr, t, is_param=is_p)
            for b_ents in idx.streamed_blocks.values():
                for e in b_ents:
                    owner, attr, is_p = _resolve_owner_and_attr(meta_model, e.model_key)
                    _set_leaf_tensor(owner, attr, _make_meta_placeholder(e), is_param=is_p)

            b0 = sum(int(e.nbytes) for e in idx.streamed_blocks[0])
            b12 = sum(int(e.nbytes) for e in idx.streamed_blocks[1]) + sum(int(e.nbytes) for e in idx.streamed_blocks[2])
            streamer = NVMeBlockStreamer(
                meta_model,
                idx,
                device="cpu",
                prefetch=prefetch,
                pinned_vram_bytes=b0,
                pinned_ram_bytes=b12,
            )
            streamer.install()
            try:
                with torch.inference_mode():
                    assert torch.allclose(meta_model(x1), y1_ref, atol=1e-6, rtol=1e-6)
                    assert torch.allclose(meta_model(x2), y2_ref, atol=1e-6, rtol=1e-6)
            finally:
                streamer.close()
            st = streamer.stats()
            assert st["pinned_blocks"] == 1
            assert st["ram_cached_blocks"] == 2
            # Blocks 0, 1, 2 loaded ONCE; block 3 loaded twice (prefetch=1 adds 1 trailing lookahead read on block 3).
            assert st["n_block_loads"] == (5 if prefetch == 0 else 6)
            for b in range(4):
                assert meta_model.transformer_blocks[b].q.weight.device.type == "meta"
            assert not streamer._ram_cache

    # estimate_quantize_plan io_estimate sanity
    plan_rtn = estimate_quantize_plan(ckpt_p, solver_name="rtn", target_format="w4a8")
    assert plan_rtn["io_estimate"]["hessian_cache_gib"] == 0.0
    assert plan_rtn["io_estimate"]["projected_write_gib"] == plan_rtn["io_estimate"]["output_write_gib"]
    plan_ldlq = estimate_quantize_plan(ckpt_p, solver_name="convrot_ldlq", target_format="w4a8")
    assert "io_estimate" in plan_ldlq and plan_ldlq["io_estimate"]["states_mode"] == "ram_first_disk_spill"
    assert plan_ldlq["io_estimate"]["projected_write_gib"] == round(
        plan_ldlq["io_estimate"]["hessian_cache_gib"] + plan_ldlq["io_estimate"]["output_write_gib"], 3
    )

#!/usr/bin/env python3
"""CPU-only unit tests for streaming.py and ExecutionBackend / ParallelTopology abstractions."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v.backends import (  # noqa: E402
    BackendCapabilities,
    ComfyKitchenBackend,
    ExecutionBackend,
    ParallelTopology,
    SharedWeightWorkerPool,
    get_backend,
    list_backends,
    recommend_topology,
)
from orbit_x2v.dense.runner import resolve_keep_gpu_blocks  # noqa: E402
from orbit_x2v.dense.streaming import (  # noqa: E402
    FixedSlotBlockStreamer,
    MmapHostPinnedRegion,
    SequenceChunkedMLP,
    install_sequence_chunked_mlp,
)


def test_sequence_chunked_mlp_exact_cpu() -> None:
    torch.manual_seed(0)

    class _SwiGLU(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = torch.nn.Linear(32, 128, bias=False)
            self.fc2 = torch.nn.Linear(64, 32, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            g, v = self.fc1(x).chunk(2, dim=-1)
            return self.fc2(torch.nn.functional.silu(g) * v)

    base = _SwiGLU().eval()
    chunked = SequenceChunkedMLP(base, chunk_size=17)
    x = torch.randn(55, 32)
    with torch.inference_mode():
        y_ref = base(x)
        y_got = chunked(x)
    assert (y_ref - y_got).abs().max().item() < 1e-6

    # Verify idempotent installation helper
    class _FakeDM:
        def __init__(self) -> None:
            self.blocks = [type("Blk", (), {"mlp": _SwiGLU()})() for _ in range(3)]

    dm = _FakeDM()
    assert install_sequence_chunked_mlp(dm, chunk_size=16) == 3
    assert install_sequence_chunked_mlp(dm, chunk_size=8) == 0
    assert dm.blocks[0].mlp.chunk_size == 8
    assert set(dm.blocks[0].mlp.state_dict().keys()) == {"fc1.weight", "fc2.weight"}

    # Round-7 P2 regression: deep-copied chunked MLP must bind forward to the copy's weights
    import copy

    with torch.no_grad():
        dm.blocks[0].mlp.fc1.weight.fill_(1.0)
        dm.blocks[0].mlp.fc2.weight.fill_(1.0)
    mlp_copy = copy.deepcopy(dm.blocks[0].mlp)
    with torch.no_grad():
        mlp_copy.fc1.weight.fill_(3.0)
    x_probe = torch.ones((2, 32))
    with torch.inference_mode():
        y_orig = dm.blocks[0].mlp(x_probe)
        y_copy = mlp_copy(x_probe)
    assert not torch.allclose(y_orig, y_copy)
    assert torch.allclose(y_copy, mlp_copy._orbit_orig_mlp_forward(x_probe), atol=1e-5)

    # Round-8 P2 regression: instance-level 1-arg wrapper must NOT fail with TypeError after chunk installation
    class _InstBlk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.forward = lambda t: t + 1.0

    dm_inst = torch.nn.Module()
    dm_inst.blocks = torch.nn.ModuleList([_InstBlk()])
    assert install_sequence_chunked_mlp(dm_inst, chunk_size=2) == 1
    out_inst = dm_inst.blocks[0].mlp(torch.ones((5, 4)))
    assert torch.allclose(out_inst, torch.full((5, 4), 2.0))


def test_mmap_host_pinned_region_cpu_slicing() -> None:
    arr = torch.arange(0, 1024, dtype=torch.float32).reshape(32, 32)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_file = Path(tmpdir) / "mmap_region.bin"
        tmp_file.write_bytes(arr.numpy().tobytes())
        with MmapHostPinnedRegion(tmp_file, register_cuda=False) as region:
            assert region.pinned is False
            assert region.pin_reason == "register_cuda=False"
            t = region.slice_tensor(offset=0, shape=(32, 32), dtype=torch.float32)
            assert torch.equal(t, arr)
            del t
            raised = False
            try:
                region.slice_tensor(offset=region.size - 8, shape=(8, 8), dtype=torch.float32)
            except ValueError:
                raised = True
            assert raised
        assert region._mm is None


def test_fixed_slot_block_streamer_heterogeneous_cpu() -> None:
    torch.manual_seed(11)

    class _HetBlock(torch.nn.Module):
        def __init__(self, hidden: int, ffn: int) -> None:
            super().__init__()
            self.norm = torch.nn.LayerNorm(hidden)
            self.fc1 = torch.nn.Linear(hidden, ffn * 2)
            self.fc2 = torch.nn.Linear(ffn, hidden)
            self.register_buffer("scale_buf", torch.ones(hidden) * 0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x) * self.scale_buf
            g, v = self.fc1(h).chunk(2, dim=-1)
            return x + self.fc2(torch.nn.functional.silu(g) * v)

    class _ToyDiT(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj_in = torch.nn.Linear(16, 32)
            self.blocks = torch.nn.ModuleList([
                _HetBlock(32, 64),
                _HetBlock(32, 40),
                _HetBlock(32, 64),
                _HetBlock(32, 48),
            ])
            self.out_gain = torch.nn.Parameter(torch.ones(32), requires_grad=False)

        def _run_blocks(self, h: torch.Tensor) -> torch.Tensor:
            for blk in self.blocks:
                h = blk(h)
            return h

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.proj_in(x)
            h = self._run_blocks(h)
            return h * self.out_gain

    model = _ToyDiT().eval()
    x = torch.randn(5, 16)
    with torch.inference_mode():
        ref = model(x)

    orig_run_blocks = model._run_blocks
    with FixedSlotBlockStreamer(model, keep_gpu_blocks=1, align_bytes=256, device="cpu", pin_host=False) as st:
        assert len(st.slot_arenas) == 2
        ptrs = (st.slot_arenas[0].data_ptr(), st.slot_arenas[1].data_ptr())
        # block 2 (ffn=64) must fit cleanly in max_bytes shared with smaller block 1 & 3
        assert st.slot_bytes == max(st.block_nbytes.values())

        def run_all(i: int, blk: torch.nn.Module) -> None:
            nonlocal h_cur
            h_cur = blk(h_cur)

        with torch.inference_mode():
            for _ in range(2):
                h_cur = model.proj_in(x)
                st.step_blocks(run_all)
                got = h_cur * model.out_gain
                assert torch.equal(ref, got)
                assert (st.slot_arenas[0].data_ptr(), st.slot_arenas[1].data_ptr()) == ptrs

    assert model._run_blocks == orig_run_blocks
    assert len(st.slot_arenas) == 0


def test_backends_registry_lifecycle_and_cluster_topologies() -> None:
    backends = list_backends()
    assert "comfy_kitchen" in backends
    assert isinstance(get_backend("comfy_kitchen"), ComfyKitchenBackend)

    # SharedWeightWorkerPool sizing check on RTX 5090 (32G) with 8.75G distilled H3
    pool_5090 = SharedWeightWorkerPool(weights_resident_gib=8.75, per_worker_activation_gib=9.5, gpu_vram_gib=32.0)
    assert pool_5090.max_concurrent_workers == 2
    pool_pro6000 = SharedWeightWorkerPool(weights_resident_gib=8.75, per_worker_activation_gib=9.5, gpu_vram_gib=96.0)
    assert pool_pro6000.max_concurrent_workers >= 8

    for prof in ("rtx5090_32g_pcie", "pro5500_pcie", "pro6000_96g_pcie", "h100_nvlink", "dgx_spark_unified"):
        topo = recommend_topology(prof, workload="h3_576p")
        assert isinstance(topo, ParallelTopology)
        assert topo.world_size >= 1

    topo_2k = recommend_topology("rtx5090_32g_pcie", workload="h3_2k")
    assert topo_2k.sp_degree == 4 and topo_2k.dp_replicas == 1

    # Verify 7-stage lifecycle ordering + guaranteed release even on error
    events: list[str] = []

    class _DummyBackend(ExecutionBackend):
        capabilities = BackendCapabilities(name="dummy", device_types=("cpu",), precisions=("fp32",))

        def resolve_assets(self, asset_spec):
            events.append("resolve_assets")
            return dict(asset_spec)

        def load_and_init(self, resolved_assets, *, topology=None):
            events.append("load_and_init")
            return {"fail": resolved_assets.get("fail", False)}

        def canonicalize_request(self, request):
            events.append("canonicalize_request")
            return dict(request)

        def prepare_profile(self, instance, canonical_req):
            events.append("prepare_profile")
            return {"ok": True}

        def execute(self, instance, profile, canonical_req):
            events.append("execute")
            if instance["fail"]:
                raise RuntimeError("boom")
            return 123

        def interpret_output(self, raw_output, canonical_req):
            events.append("interpret_output")
            return {"val": raw_output}

        def release(self, instance):
            events.append("release")

    be = _DummyBackend()
    meta: dict = {}
    out = be.run_lifecycle({"fail": False}, {"p": "hi"}, metadata_out=meta)
    assert out == {"val": 123}
    assert tuple(meta["stages_run"]) == ExecutionBackend.stage_order

    events.clear()
    failed = False
    try:
        be.run_lifecycle({"fail": True}, {"p": "hi"})
    except RuntimeError as exc:
        failed = "boom" in str(exc)
    assert failed
    assert events[-1] == "release"


def test_ref2va_presets_and_keep_blocks_policy() -> None:
    assert resolve_keep_gpu_blocks(16.0, 50) == 50
    assert resolve_keep_gpu_blocks(12.0, 50) == 20
    assert resolve_keep_gpu_blocks(8.0, 50) == 0
    assert resolve_keep_gpu_blocks(16.0, 50, "auto") == 50
    assert resolve_keep_gpu_blocks(12.0, 50, "auto") == 20
    assert resolve_keep_gpu_blocks(8.0, 50, "auto") == 0
    assert resolve_keep_gpu_blocks(8.0, 50, keep_gpu_blocks=99) == 50
    assert resolve_keep_gpu_blocks(16.0, 50, keep_gpu_blocks=-3) == 0

    expected = {
        "dense_h3_ref2va_16g.json": (16.0, 50),
        "dense_h3_ref2va_12g.json": (12.0, 20),
        "dense_h3_ref2va_8g.json": (8.0, 0),
    }
    cfg_dir = REPO_ROOT / "configs"
    for fname, (vram_gb, keep_blks) in expected.items():
        data = json.loads((cfg_dir / fname).read_text(encoding="utf-8"))
        assert data["route"] == "dense"
        assert data["vram_budget_gb"] == vram_gb
        assert data["keep_gpu_blocks"] == keep_blks
        assert data["mlp_chunk_size"] == 16384
        assert data["unet_path"].endswith("ref2va_ctrl_w4a8.safetensors")

    for h3_preset in (
        "minimini_h3_fl2va_svdq_16g.json",
        "minimini_h3_ref2va_svdq_16g.json",
        "minimini_h3_regen2k_svdq_16g.json",
    ):
        data = json.loads((cfg_dir / h3_preset).read_text(encoding="utf-8"))
        assert data["route"] == "dense"
        assert data["keep_gpu_blocks"] == "auto"
        assert data["mlp_chunk_size"] is None


def test_cuda_device_context_guard_switches_on_secondary_gpu(monkeypatch) -> None:
    import contextlib
    from orbit_x2v.dense.streaming import _cuda_device_ctx

    entered: list[int] = []

    @contextlib.contextmanager
    def _fake_dev_ctx(dev):
        entered.append(dev.index)
        yield

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", _fake_dev_ctx)

    # Matching GPU or CPU stays a no-op
    with _cuda_device_ctx(torch.device("cpu")):
        pass
    with _cuda_device_ctx(torch.device("cuda:0")):
        pass
    assert entered == []

    # Secondary GPU activates torch.cuda.device(cuda:1)
    with _cuda_device_ctx(torch.device("cuda:1")):
        pass
    assert entered == [1]


def test_analytical_keep_gpu_blocks_and_streamed_step_cache_cpu(monkeypatch) -> None:
    import types
    from orbit_x2v.dense.step_cache import DenseStepCache

    # Large 26.5G / 19.5G checkpoints must stream (<50) on 16G budget while 9.3G stays resident (50)
    assert resolve_keep_gpu_blocks(16.0, 50, unet_size_gib=26.5) < 50
    assert resolve_keep_gpu_blocks(16.0, 50, unet_size_gib=19.5) < 50
    assert resolve_keep_gpu_blocks(16.0, 50, unet_size_gib=9.3) == 50

    calls: list[int] = []

    class _ToyBlk(torch.nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            self.idx = idx
            self.lin = torch.nn.Linear(8, 8, bias=False)
            with torch.no_grad():
                self.lin.weight.copy_(torch.eye(8) * (1.0 + 0.01 * idx))

        def forward(self, h, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
            calls.append(self.idx)
            return self.lin(h)

    class _ToyStreamDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_ToyBlk(i) for i in range(4)])

        def rope_freqs(self, pos_ids, device):
            return pos_ids

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            for i, blk in enumerate(self.blocks):
                h = blk(h, t_emb, mod_segments, None, transformer_options=transformer_options)
            return h

    fake_comfy = types.ModuleType("comfy")
    fake_ldm = types.ModuleType("comfy.ldm")
    fake_mm_pkg = types.ModuleType("comfy.ldm.minimax")
    fake_mm = types.ModuleType("comfy.ldm.minimax.model")
    fake_mm.rope_rotation_table = lambda rf, dt: rf
    fake_prefetch = types.ModuleType("comfy.model_prefetch")
    fake_prefetch.make_prefetch_queue = lambda *a, **kw: None
    fake_prefetch.prefetch_queue_pop = lambda *a, **kw: None
    fake_comfy.ldm = fake_ldm
    fake_comfy.model_prefetch = fake_prefetch
    fake_ldm.minimax = fake_mm_pkg
    fake_mm_pkg.model = fake_mm
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.ldm", fake_ldm)
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax", fake_mm_pkg)
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax.model", fake_mm)
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", fake_prefetch)

    dm = _ToyStreamDM()
    layout = types.SimpleNamespace(position_ids=torch.zeros(1, 2))
    # Even keep_gpu_blocks=0 must work seamlessly with DenseStepCache stacked on top
    streamer = FixedSlotBlockStreamer(dm, keep_gpu_blocks=0, device="cpu", pin_host=False, pack_workers=1)
    cache = DenseStepCache(dm, thresh=0.5, warmup_steps=1, tail_steps=1, max_consecutive_skips=2, total_steps=4).install()
    try:
        x = torch.ones(2, 8)
        sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
        for step_idx in range(4):
            calls.clear()
            opts = {"sample_sigmas": sigmas, "sigmas": sigmas[step_idx : step_idx + 1]}
            y = dm._run_blocks(x.clone(), None, None, layout, opts)
            assert y.shape == x.shape
            if step_idx in (1, 2):
                # Cache hit runs ONLY block 0 and skips blocks 1..3 completely
                assert calls == [0]
            else:
                assert calls == [0, 1, 2, 3]
        assert cache.stats.steps_cached == 2
        assert cache.stats.steps_total == 4
    finally:
        cache.uninstall()
        streamer.close()


def test_runtime_abstractions_comfy_backend_and_edge_cases(monkeypatch, tmp_path) -> None:
    import types
    from orbit_x2v.adapters.wan22 import Wan22DualExpertAdapter, Wan22DualExpertConfig
    from orbit_x2v.backends import (
        BackendCapabilities,
        CommBackend,
        ComfyKitchenBackend,
        KernelDispatcher,
        get_device_runtime,
        get_host_memory_manager,
    )
    from orbit_x2v.dense.fast_attention import _supports_sage_fp8
    from orbit_x2v.dense.loader import SVDQuantBypassLinear
    from orbit_x2v.dense.step_cache import DenseStepCache
    from orbit_x2v.dense.streaming import FixedSlotBlockStreamer, SequenceChunkedMLP, install_sequence_chunked_mlp
    from orbit_x2v.parallel.multi_gpu_pool import MultiGPUDenseWorkerPool

    # 1. Non-CUDA Runtime abstractions & ROCm guard
    assert get_device_runtime("cpu").backend_name == "cpu"
    assert get_host_memory_manager("cpu").alloc_pinned(32, pin=False).numel() == 32
    assert CommBackend.resolve_dist_backend("rocm") == "nccl"
    assert CommBackend.resolve_dist_backend("npu") == "hccl"
    assert CommBackend.resolve_dist_backend("xpu") == "xccl"
    assert BackendCapabilities("test", ("rocm",), ("bf16",), supports_device_graph=True).supports_cuda_graph is True

    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    assert KernelDispatcher.supports_sage_fp8("cuda") is False
    assert _supports_sage_fp8(torch.device("cuda:0"), torch.bfloat16, 128) is False

    # 2. SequenceChunkedMLP handles 3D [B, S, D] tensors and generic `ffn` attribute
    class _FFNBlk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ffn = torch.nn.Linear(8, 8)

    class _GenericDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([_FFNBlk() for _ in range(2)])

    gdm = _GenericDM()
    assert install_sequence_chunked_mlp(gdm, chunk_size=3) == 2
    x3d = torch.randn(2, 7, 8)
    y3d = gdm.transformer_blocks[0].ffn(x3d)
    assert torch.allclose(y3d, gdm.transformer_blocks[0].ffn._orbit_orig_mlp_forward(x3d), atol=1e-6)
    assert set(gdm.state_dict().keys()) == {
        "transformer_blocks.0.ffn.weight",
        "transformer_blocks.0.ffn.bias",
        "transformer_blocks.1.ffn.weight",
        "transformer_blocks.1.ffn.bias",
    }

    # 3. FixedSlotBlockStreamer supports generic transformer_blocks + packs _lora_adapters + patches_replace
    lin = SVDQuantBypassLinear(torch.nn.Linear(8, 8, bias=False))
    lin._lora_adapters.append((torch.randn(2, 8), torch.randn(8, 2), 0.5, None))

    class _PatchedBlk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = lin

        def forward(self, h, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
            return self.lin(h)

    class _GenericH3(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([_PatchedBlk()])

        def rope_freqs(self, pos_ids, device):
            return pos_ids

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            return h

    fake_comfy = types.ModuleType("comfy")
    fake_ldm = types.ModuleType("comfy.ldm")
    fake_mm_pkg = types.ModuleType("comfy.ldm.minimax")
    fake_mm = types.ModuleType("comfy.ldm.minimax.model")
    fake_mm.rope_rotation_table = lambda rf, dt: rf
    fake_prefetch = types.ModuleType("comfy.model_prefetch")
    fake_prefetch.make_prefetch_queue = lambda *a, **kw: None
    fake_prefetch.prefetch_queue_pop = lambda *a, **kw: None
    fake_comfy.ldm = fake_ldm
    fake_comfy.model_prefetch = fake_prefetch
    fake_ldm.minimax = fake_mm_pkg
    fake_mm_pkg.model = fake_mm
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.ldm", fake_ldm)
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax", fake_mm_pkg)
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax.model", fake_mm)
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", fake_prefetch)

    gh3 = _GenericH3()
    st = FixedSlotBlockStreamer(gh3, keep_gpu_blocks=0, device="cpu", pin_host=False, pack_workers=1)
    assert any(kind == "attr" and name == "_lora_adapters" for _s, kind, name, _o in st.slot_bindings[0][0])
    replace_called: list[int] = []

    def _replace_blk(args, extra):
        replace_called.append(args["transformer_options"]["block_index"])
        out = extra["original_block"](args)
        out["img"] = out["img"] + 1.0
        return out

    layout = types.SimpleNamespace(position_ids=torch.zeros(1, 2))
    out_rep = gh3._run_blocks(
        torch.ones(2, 8),
        None,
        None,
        layout,
        {"patches_replace": {"dit": {("double_block", 0): _replace_blk}}},
    )
    assert replace_called == [0]
    assert torch.allclose(out_rep, lin(torch.ones(2, 8)) + 1.0, atol=1e-6)
    st.close()

    # 4. DenseStepCache CFG branch isolation (cond vs uncond never corrupt each other)
    class _DualCfgBlk(torch.nn.Module):
        def forward(self, h, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
            return h * 2.0

    class _DualDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_DualCfgBlk(), _DualCfgBlk()])

        def rope_freqs(self, pos_ids, device):
            return pos_ids

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            return h

    ddm = _DualDM()
    sc = DenseStepCache(ddm, thresh=10.0, warmup_steps=1, tail_steps=0, max_consecutive_skips=2, total_steps=4).install()
    try:
        sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
        # Step 0: cond passes x=1 -> out=4, cached_res=2; uncond passes x=10 -> out=40, cached_res=20
        y_c0 = ddm._run_blocks(torch.ones(2, 4), None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[0:1], "cond_or_uncond": [0]})
        y_u0 = ddm._run_blocks(torch.ones(2, 4) * 10.0, None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[0:1], "cond_or_uncond": [1]})
        assert torch.allclose(y_c0, torch.ones(2, 4) * 4.0)
        assert torch.allclose(y_u0, torch.ones(2, 4) * 40.0)
        # Step 1 (cached hit): each branch uses its own residual!
        y_c1 = ddm._run_blocks(torch.ones(2, 4), None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[1:2], "cond_or_uncond": [0]})
        y_u1 = ddm._run_blocks(torch.ones(2, 4) * 10.0, None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[1:2], "cond_or_uncond": [1]})
        assert torch.allclose(y_c1, torch.ones(2, 4) * 4.0)
        assert torch.allclose(y_u1, torch.ones(2, 4) * 40.0)
    finally:
        sc.uninstall()

    # 5. ComfyKitchenBackend "all", profile forwarding, truthful capabilities, release closes runner
    ckpt_dummy = tmp_path / "dummy.safetensors"
    ckpt_dummy.write_bytes(b"{}")
    ckb = ComfyKitchenBackend()
    assert ckb.capabilities.supports_ulysses_sp is False
    assets = ckb.resolve_assets({"unet_path": str(ckpt_dummy), "keep_gpu_blocks": "all", "mlp_chunk_size": 0})
    assert assets["keep_gpu_blocks"] == "all" and assets["chunk_size"] == 0
    gen_calls: list[dict] = []

    class _FakeRunner:
        def generate(self, **kw):
            gen_calls.append(kw)
            return {"ok": True}

        def close(self):
            gen_calls.append({"closed": True})

    inst = {"runner": _FakeRunner(), "assets": assets, "streamer": None}
    prof = ckb.prepare_profile(inst, ckb.canonicalize_request({"prompt": "hi", "output_mp4": "out.mp4"}))
    ckb.execute(inst, prof, ckb.canonicalize_request({"prompt": "hi", "output_mp4": "out.mp4"}))
    ckb.release(inst)
    assert gen_calls[0]["keep_gpu_blocks"] == "all" and gen_calls[0]["mlp_chunk_size"] == 0
    assert gen_calls[-1] == {"closed": True}

    # 6. MultiGPUDenseWorkerPool fails fast on dead worker instead of deadlocking
    import queue as py_queue
    pool = object.__new__(MultiGPUDenseWorkerPool)
    pool.gpu_ids = [0]
    pool._started = True
    pool._job_q = py_queue.Queue()
    pool._res_q = py_queue.Queue()
    pool._procs = [types.SimpleNamespace(pid=99999, exitcode=-9, is_alive=lambda: False, join=lambda timeout=None: None, terminate=lambda: None)]
    try:
        pool.map_jobs([{"unet_path": "a", "prompt": "p", "output_mp4": "o"}])
        assert False, "Expected RuntimeError when worker died"
    except RuntimeError as exc:
        assert "died" in str(exc).lower()

    # 7. Wan22DualExpertAdapter reads current_stream dynamically
    class _ToyMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])

        def forward(self, x):
            for b in self.blocks:
                x = b(x)
            return x

    wan = Wan22DualExpertAdapter(_ToyMod(), _ToyMod(), Wan22DualExpertConfig(vram_budget_gb=8.0, keep_gpu_blocks=1), device="cpu", pin_host=False)
    assert wan(950, torch.ones(1, 4)).shape == (1, 4)
    wan.close()


def test_round3_runtime_sdpa_scalar_and_stepcache_streamer_stack(monkeypatch, tmp_path) -> None:
    import struct
    import types
    import urllib.error
    import urllib.request
    import pytest as _pytest

    from orbit_x2v.backends.comfy_kitchen_backend import ComfyKitchenBackend
    from orbit_x2v.backends.runtime import CpuDeviceRuntime, KernelDispatcher, get_device_runtime
    from orbit_x2v.dense.step_cache import DenseStepCache
    from orbit_x2v.dense.streaming import FixedSlotBlockStreamer
    from orbit_x2v.parallel.disaggregated_rpc import StageRPCClient, StageRPCServer, unpack_tensor_bundle
    from orbit_x2v.parallel.multi_gpu_pool import MultiGPUDenseWorkerPool

    # 1. Indexed device runtime resolution & unknown backend error
    rt_c1 = get_device_runtime("cuda:1")
    assert rt_c1.backend_name in ("cuda", "rocm")
    assert rt_c1.normalize_device("cuda:1") == torch.device("cuda", 1)
    assert CpuDeviceRuntime().normalize_device("cuda:1") == torch.device("cpu")
    with _pytest.raises(KeyError):
        get_device_runtime("nonexistent_backend_xyz")

    # 2. KernelDispatcher CPU SDPA [B, S, H, D] layout matches PyTorch reference
    torch.manual_seed(0)
    q = torch.randn(1, 5, 2, 8)
    k = torch.randn(1, 5, 2, 8)
    v = torch.randn(1, 5, 2, 8)
    sdpa_fn = KernelDispatcher.select_kernel("sage_fp8_attention", "cpu")
    assert sdpa_fn is not None
    got = sdpa_fn(q, k, v)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)
    assert got.shape == q.shape
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)

    # 3. 0-D scalar packing/binding + transformer_options=None + DenseStepCache preserved across lazy streamer
    fake_comfy = types.ModuleType("comfy")
    fake_ldm = types.ModuleType("comfy.ldm")
    fake_mm_pkg = types.ModuleType("comfy.ldm.minimax")
    fake_mm = types.ModuleType("comfy.ldm.minimax.model")
    fake_mm.rope_rotation_table = lambda rf, dt: rf
    fake_prefetch = types.ModuleType("comfy.model_prefetch")
    fake_prefetch.make_prefetch_queue = lambda *a, **kw: None
    fake_prefetch.prefetch_queue_pop = lambda *a, **kw: None
    fake_comfy.ldm = fake_ldm
    fake_comfy.model_prefetch = fake_prefetch
    fake_ldm.minimax = fake_mm_pkg
    fake_mm_pkg.model = fake_mm
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.ldm", fake_ldm)
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax", fake_mm_pkg)
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax.model", fake_mm)
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", fake_prefetch)

    class _ScalarBlk(torch.nn.Module):
        def __init__(self, mult: float) -> None:
            super().__init__()
            self.gain = torch.nn.Parameter(torch.tensor(mult, dtype=torch.float32), requires_grad=False)
            self.register_buffer("bias_scalar", torch.tensor(0.5, dtype=torch.float32))

        def forward(self, h, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
            assert self.gain.shape == () and self.bias_scalar.shape == ()
            return h * self.gain + self.bias_scalar

    class _StackedDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_ScalarBlk(2.0), _ScalarBlk(1.5)])

        def rope_freqs(self, pos_ids, device):
            return pos_ids

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            return h

    dm = _StackedDM()
    orig_bound = dm._run_blocks
    layout = types.SimpleNamespace(position_ids=torch.zeros(1, 2))
    sc = DenseStepCache(dm, thresh=10.0, warmup_steps=1, tail_steps=0, max_consecutive_skips=2, total_steps=4).install()
    st = FixedSlotBlockStreamer(dm, keep_gpu_blocks=0, device="cpu", pin_host=False, pack_workers=1)
    try:
        assert dm._orbit_step_cache_orig_run_blocks == st._run_blocks_streamed
        res_direct = st._run_blocks_streamed(torch.ones(1, 4), None, None, layout, None)
        assert res_direct.shape == (1, 4)
        sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
        y0 = dm._run_blocks(torch.ones(1, 4), None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[0:1], "cond_or_uncond": [0]})
        y1 = dm._run_blocks(torch.ones(1, 4), None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[1:2], "cond_or_uncond": [0]})
        assert torch.allclose(y1, y0)
        assert sc.stats.steps_cached == 1
    finally:
        st.close()
        assert dm._orbit_step_cache_orig_run_blocks == orig_bound
        sc.uninstall()
        assert dm._run_blocks == orig_bound

    # 4. RPC bounds & max_payload_bytes (413) & corrupt payload JSON (400)
    bad_hdr = struct.pack("<Q", 99999) + b"{}"
    with _pytest.raises(ValueError, match="Corrupt safetensors header length"):
        unpack_tensor_bundle(bad_hdr)

    with StageRPCServer({"echo": lambda t, m: (t, m)}, host="127.0.0.1", port=0, max_payload_bytes=1024, max_inflight=2) as srv:
        cli = StageRPCClient(srv.base_url, bypass_proxy=True)
        big_req = urllib.request.Request(
            f"{srv.base_url}/stage/echo",
            data=b"x" * 2048,
            headers={"Content-Type": "application/octet-stream", "Content-Length": "2048"},
            method="POST",
        )
        with _pytest.raises(urllib.error.HTTPError) as exc413:
            cli._opener.open(big_req, timeout=5.0)
        assert exc413.value.code == 413

        bad_req = urllib.request.Request(
            f"{srv.base_url}/stage/echo",
            data=bad_hdr,
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(bad_hdr))},
            method="POST",
        )
        with _pytest.raises(urllib.error.HTTPError) as exc400:
            cli._opener.open(bad_req, timeout=5.0)
        assert exc400.value.code == 400

    # 5. ComfyKitchenBackend forwards ref_images/ref_audios/ref_image_size/is_ph3 & MultiGPUDenseWorkerPool preserves empty env var
    ckpt2 = tmp_path / "dummy2.safetensors"
    ckpt2.write_bytes(b"{}")
    ckb2 = ComfyKitchenBackend()
    img_calls: list[dict] = []

    class _FakeImgRunner:
        def generate_image(self, **kw):
            img_calls.append(kw)
            return {"ok": True}

    req_img = ckb2.canonicalize_request(
        {"task": "image", "prompt": "p", "output_mp4": "o.png", "ref_images": ["r1.png"], "is_ph3": True}
    )
    ckb2.execute(
        {"runner": _FakeImgRunner(), "assets": ckb2.resolve_assets({"unet_path": str(ckpt2)}), "streamer": None},
        {},
        req_img,
    )
    assert img_calls[0]["ref_images"] == ["r1.png"] and img_calls[0]["is_ph3"] is True

    monkeypatch.setattr("orbit_x2v.backends.runtime.get_device_runtime", lambda *_a, **_kw: CpuDeviceRuntime())
    pool_cpu = MultiGPUDenseWorkerPool(gpu_ids=[0])
    assert pool_cpu._visible_env_var == ""


def test_round4_fusion_kernels_bidirectional_uninstall_and_rpc_limits(monkeypatch) -> None:
    import ast
    import inspect
    import struct
    import types
    import urllib.error
    import urllib.request
    import pytest as _pytest

    import orbit_x2v.fusion_kernels as fk
    from orbit_x2v.dense.step_cache import DenseStepCache
    from orbit_x2v.dense.streaming import FixedSlotBlockStreamer
    from orbit_x2v.parallel.disaggregated_rpc import StageRPCClient, StageRPCServer, unpack_tensor_bundle

    # 1. fusion_kernels triton_rmsnorm_rope_inplace & triton_residual_gate_rmsnorm_ without NameError
    launch_records: list[tuple] = []

    class _DummyKernel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, grid):
            def _call(*args, **kwargs):
                launch_records.append((self.tag, grid, args, kwargs))

            return _call

    monkeypatch.setattr(fk, "_require_triton", lambda: None)
    monkeypatch.setattr(fk, "_rmsnorm_rope_inplace_kernel", _DummyKernel("rope"), raising=False)
    monkeypatch.setattr(fk, "_residual_gate_rmsnorm_kernel", _DummyKernel("resgate"), raising=False)

    x_nc = torch.randn(1, 2, 2, 8).transpose(1, 2)
    with _pytest.raises(ValueError, match="contiguous"):
        fk.triton_rmsnorm_rope_inplace(x_nc, torch.ones(8), torch.zeros(1, 2, 4, 2))
    with _pytest.raises(ValueError, match="contiguous"):
        fk.triton_residual_gate_rmsnorm_(x_nc, torch.ones(1, 2, 2, 8), torch.ones(8), torch.ones(1))

    x_ok = torch.randn(1, 2, 2, 8).contiguous()
    out_rope = fk.triton_rmsnorm_rope_inplace(x_ok, torch.ones(8), torch.zeros(1, 2, 4, 2))
    assert out_rope is x_ok
    assert any(rec[0] == "rope" and rec[1] == (2, 2) and rec[3]["HALF_D"] == 4 for rec in launch_records)
    x_empty = torch.empty((1, 0, 2, 8), dtype=torch.float32).contiguous()
    assert fk.triton_rmsnorm_rope_inplace(x_empty, torch.ones(8), torch.empty((1, 0, 4, 2))) is x_empty

    # Check fusion_kernels.py syntax & compile cleanliness across all functions
    fk_src = Path(fk.__file__).read_text(encoding="utf-8")
    compile(fk_src, fk.__file__, "exec")
    tree = ast.parse(fk_src)
    assert any(isinstance(n, ast.FunctionDef) and n.name == "triton_rmsnorm_rope_inplace" for n in tree.body)

    # 2. Bidirectional teardown: StepCache installed -> Streamer attached -> StepCache uninstall FIRST -> Streamer close SECOND
    fake_comfy = types.ModuleType("comfy")
    fake_ldm = types.ModuleType("comfy.ldm")
    fake_mm_pkg = types.ModuleType("comfy.ldm.minimax")
    fake_mm = types.ModuleType("comfy.ldm.minimax.model")
    fake_mm.rope_rotation_table = lambda rf, dt: rf
    fake_comfy.ldm = fake_ldm
    fake_ldm.minimax = fake_mm_pkg
    fake_mm_pkg.model = fake_mm
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.ldm", fake_ldm)
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax", fake_mm_pkg)
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax.model", fake_mm)

    class _BidirDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

        def rope_freqs(self, pos_ids, device):
            return pos_ids

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            return h

    bdm = _BidirDM()
    orig_bound = bdm._run_blocks
    sc2 = DenseStepCache(bdm, thresh=0.5, total_steps=4).install()
    st2 = FixedSlotBlockStreamer(bdm, keep_gpu_blocks=0, device="cpu", pin_host=False, pack_workers=1)
    sc2.uninstall()
    assert bdm._run_blocks == st2._run_blocks_streamed
    assert not hasattr(bdm, "_orbit_step_cache_orig_run_blocks")
    st2.close()
    assert bdm._run_blocks == orig_bound

    # 3. RPC small max_payload_bytes, non-dict JSON header -> 400, handler ValueError -> 500, rfile.read precedes semaphore
    non_dict = b"[]"
    bad_blob = struct.pack("<Q", len(non_dict)) + non_dict
    with _pytest.raises(ValueError, match="expected JSON object"):
        unpack_tensor_bundle(bad_blob)

    srv_src = inspect.getsource(StageRPCServer.__init__)
    assert srv_src.index("read1") < srv_src.index("read_fn(step)") < srv_src.index("with parent._inflight_sem:")

    def _raise_val(_t, _m):
        raise ValueError("handler_validation_error")

    with StageRPCServer({"fail_val": _raise_val}, host="127.0.0.1", port=0, max_payload_bytes=32, max_inflight=2) as srv:
        assert srv.max_payload_bytes == 32
        cli = StageRPCClient(srv.base_url, bypass_proxy=True)
        # 66-byte payload exceeds max_payload_bytes=32 -> 413
        bad_desc_hdr = b'{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,99999]}}'
        bad_desc_blob = struct.pack("<Q", len(bad_desc_hdr)) + bad_desc_hdr
        req413_small = urllib.request.Request(
            f"{srv.base_url}/stage/fail_val",
            data=bad_desc_blob,
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(bad_desc_blob))},
            method="POST",
        )
        with _pytest.raises(urllib.error.HTTPError) as e413_small:
            cli._opener.open(req413_small, timeout=5.0)
        assert e413_small.value.code == 413

        srv.max_payload_bytes = 256
        # Header non-dict -> 400
        req400 = urllib.request.Request(
            f"{srv.base_url}/stage/fail_val",
            data=bad_blob,
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(bad_blob))},
            method="POST",
        )
        with _pytest.raises(urllib.error.HTTPError) as e400:
            cli._opener.open(req400, timeout=5.0)
        assert e400.value.code == 400

        # Valid JSON header with out-of-range tensor offset (SafetensorError) -> 400 (not 500)
        req400_st = urllib.request.Request(
            f"{srv.base_url}/stage/fail_val",
            data=bad_desc_blob,
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(bad_desc_blob))},
            method="POST",
        )
        with _pytest.raises(urllib.error.HTTPError) as e400_st:
            cli._opener.open(req400_st, timeout=5.0)
        assert e400_st.value.code == 400

        # Valid empty safetensors bundle -> handler ValueError -> 500
        empty_hdr = b"{}"
        ok_blob = struct.pack("<Q", len(empty_hdr)) + empty_hdr
        req500 = urllib.request.Request(
            f"{srv.base_url}/stage/fail_val",
            data=ok_blob,
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(ok_blob))},
            method="POST",
        )
        with _pytest.raises(urllib.error.HTTPError) as e500:
            cli._opener.open(req500, timeout=5.0)
        assert e500.value.code == 500


def test_pruned_loader_sets_fp8_opt_and_cached_patcher_init(tmp_path: Path, monkeypatch) -> None:
    """Round-9 P2 regressions: fp8_optimizations feeds model_config.optimizations['fp8'] and cached_patcher_init is set."""
    import sys
    import types
    from orbit_x2v.dense import loader as loader_mod
    from orbit_x2v.plugins import model_registry as reg_mod

    seen_optimizations: list[dict] = []
    init_kwargs: list[tuple[bool, int]] = []

    class _FakeModelCfg:
        def __init__(self) -> None:
            self.supported_inference_dtypes = [torch.bfloat16]
            self.quant_config = None
            self.unet_config = {"dtype": torch.bfloat16}
            self.custom_operations = None
            self.optimizations: dict[str, bool] = {"fp8": False}

        def set_inference_dtype(self, *_a, **_kw) -> None:
            pass

        def get_model(self, _sd, _prefix=""):
            seen_optimizations.append(dict(self.optimizations))
            return types.SimpleNamespace(
                diffusion_model=torch.nn.Sequential(torch.nn.Linear(2, 2)),
                manual_cast_dtype=None,
                load_model_weights=lambda sd, *_a, **_kw: sd.clear(),
            )

    class _FakeMP:
        def __init__(self, model, load_device=None, offload_device=None, fast_disk=False):
            self.model = model
            self.load_device = load_device
            self.offload_device = offload_device
            self.fast_disk = fast_disk
            self._dyn = False
            self.cached_patcher_init = None

        def is_dynamic(self) -> bool:
            return self._dyn

    class _DynMP(_FakeMP):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._dyn = True

    comfy_mod = types.ModuleType("comfy")
    comfy_det = types.ModuleType("comfy.model_detection")
    comfy_det.model_config_from_unet = lambda *_a, **_kw: _FakeModelCfg()
    comfy_det.unet_prefix_from_state_dict = lambda _sd: ""

    comfy_mm = types.ModuleType("comfy.model_management")
    comfy_mm.get_torch_device = lambda: torch.device("cpu")
    comfy_mm.unet_offload_device = lambda: torch.device("cpu")
    comfy_mm.unet_dtype = lambda **_kw: torch.bfloat16
    comfy_mm.unet_manual_cast = lambda *_a, **_kw: None
    comfy_mm.is_device_cpu = lambda d: torch.device(d).type == "cpu"
    comfy_mm.archive_model_dtypes = lambda *_a, **_kw: None
    comfy_mm.module_size = lambda *_a, **_kw: 0

    comfy_mp = types.ModuleType("comfy.model_patcher")
    comfy_mp.ModelPatcher = _FakeMP
    comfy_mp.CoreModelPatcher = _DynMP

    comfy_ops = types.ModuleType("comfy.ops")
    comfy_ops.pick_operations = lambda *_a, **_kw: object()

    comfy_storage = types.ModuleType("comfy.storage")
    comfy_storage.state_dict_fast_disk = lambda _sd: False

    comfy_utils = types.ModuleType("comfy.utils")
    comfy_utils.load_torch_file = lambda *_a, **_kw: ({"x.weight": torch.zeros((2, 2))}, {})
    comfy_utils.convert_old_quants = lambda sd, *_a, metadata=None, **_kw: (sd, metadata)
    comfy_utils.state_dict_prefix_replace = lambda sd, *_a, **_kw: sd
    comfy_utils.calculate_parameters = lambda _sd: 4
    comfy_utils.weight_dtype = lambda _sd: torch.bfloat16

    comfy_mod.model_detection = comfy_det
    comfy_mod.model_management = comfy_mm
    comfy_mod.model_patcher = comfy_mp
    comfy_mod.ops = comfy_ops
    comfy_mod.storage = comfy_storage
    comfy_mod.utils = comfy_utils

    monkeypatch.setitem(sys.modules, "comfy", comfy_mod)
    monkeypatch.setitem(sys.modules, "comfy.model_detection", comfy_det)
    monkeypatch.setitem(sys.modules, "comfy.model_management", comfy_mm)
    monkeypatch.setitem(sys.modules, "comfy.model_patcher", comfy_mp)
    monkeypatch.setitem(sys.modules, "comfy.ops", comfy_ops)
    monkeypatch.setitem(sys.modules, "comfy.storage", comfy_storage)
    monkeypatch.setitem(sys.modules, "comfy.utils", comfy_utils)
    monkeypatch.setattr(loader_mod, "validate_h3_checkpoint_runtime", lambda *_a, **_kw: None)
    monkeypatch.setattr(loader_mod, "_should_use_parallel_loader", lambda *_a, **_kw: False)
    monkeypatch.setattr(
        reg_mod,
        "inspect_state_dict_signature",
        lambda *_a, **_kw: object(),
    )
    monkeypatch.setattr(
        reg_mod,
        "detect_model_family",
        lambda _s: (types.SimpleNamespace(rebuild_heterogeneous_blocks=lambda *_a, **_kw: 0), 1.0),
    )

    ckpt = tmp_path / "dummy_fp8.bin"
    ckpt.write_bytes(b"0")
    mp = loader_mod.load_pruned_diffusion_model(
        ckpt,
        model_options={"fp8_optimizations": True},
        parallel_workers=3,
    )
    assert seen_optimizations == [{"fp8": True}]
    assert mp.cached_patcher_init is not None
    assert mp.is_dynamic()

    # The same loader must isolate embedded bypasses, including cached rebuilds.
    def embedded(*args, **kwargs):
        return {"0.weight": torch.eye(2), "0.lora_A": torch.ones(1, 2), "0.lora_B": torch.ones(2, 1)}, {}

    with monkeypatch.context() as patch:
        patch.setattr(comfy_utils, "load_torch_file", embedded)
        static = loader_mod.load_pruned_diffusion_model(ckpt)
        assert not static.is_dynamic()
        assert isinstance(static.model.diffusion_model[0], loader_mod.SVDQuantBypassLinear)
        factory, args = static.cached_patcher_init
        assert args[-1] is True
        assert not factory(*args).is_dynamic()

    orig_loader = loader_mod.load_pruned_diffusion_model
    monkeypatch.setattr(
        loader_mod,
        "load_pruned_diffusion_model",
        lambda p, model_options=None, disable_dynamic=False, parallel_workers=8: init_kwargs.append(
            (bool(disable_dynamic), int(parallel_workers))
        ) or orig_loader(p, model_options=model_options, disable_dynamic=disable_dynamic, parallel_workers=parallel_workers),
    )
    # Invoke factory just like ComfyUI ModelPatcher.clone(disable_dynamic=True)
    rebuilt_mp = mp.cached_patcher_init[0](*mp.cached_patcher_init[1], disable_dynamic=True)
    assert init_kwargs == [(True, 3)]
    assert rebuilt_mp.is_dynamic() is False


def test_streamer_refresh_offloaded_blocks_reflects_weight_hook_in_forward() -> None:
    """Round-10 P1 regression: refresh_offloaded_blocks() updates streamed forward weights after hook mutation."""
    from orbit_x2v.dense.streaming import FixedSlotBlockStreamer

    class _ScaleBlk(torch.nn.Module):
        def __init__(self, fill_val: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((4, 4), fill_val, dtype=torch.float32), requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.weight.mean()

    class _DM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_ScaleBlk(2.0), _ScaleBlk(3.0)])

    dm = _DM()
    streamer = FixedSlotBlockStreamer(dm, keep_gpu_blocks=1, device="cpu", pin_host=False, pack_workers=1)
    try:
        x = torch.ones((4, 4), dtype=torch.float32)

        def _run(val_x: torch.Tensor) -> torch.Tensor:
            cur = val_x
            streamer.step_blocks(lambda _i, blk: _assign(blk(cur)))
            return holder[0]

        holder = [x]

        def _assign(v: torch.Tensor) -> None:
            holder[0] = v

        # Run initial streamed forward: block0 (*2.0) * block1 (*3.0) = 6.0
        streamer.step_blocks(lambda _i, blk: _assign(blk(holder[0])))
        assert torch.allclose(holder[0], torch.full((4, 4), 6.0))

        # Mutate offloaded block 1 (simulating ComfyUI patch_hooks) and refresh host_packed
        streamer.restore_host_refs()
        with torch.no_grad():
            dm.blocks[1].weight.fill_(5.0)
        streamer.refresh_offloaded_blocks()

        holder[0] = x
        streamer.step_blocks(lambda _i, blk: _assign(blk(holder[0])))
        assert torch.allclose(holder[0], torch.full((4, 4), 10.0))
    finally:
        streamer.close()


def test_step_cache_invalidates_on_weight_epoch_change(monkeypatch) -> None:
    """Round-12 P1 #2 regression: DenseStepCache invalidates cached tail residuals when weight epoch changes."""
    import sys
    import types
    from orbit_x2v.dense.step_cache import install_dense_step_cache
    from orbit_x2v.dense.streaming import FixedSlotBlockStreamer

    comfy_mod = types.ModuleType("comfy")
    comfy_ldm = types.ModuleType("comfy.ldm")
    comfy_mm_pkg = types.ModuleType("comfy.ldm.minimax")
    comfy_mm_model = types.ModuleType("comfy.ldm.minimax.model")
    comfy_mm_model.rope_rotation_table = lambda rf, _dt: rf
    comfy_prefetch = types.ModuleType("comfy.model_prefetch")
    comfy_prefetch.make_prefetch_queue = lambda *_a, **_kw: None
    comfy_prefetch.prefetch_queue_pop = lambda *_a, **_kw: None
    for mod_name, mod_obj in (
        ("comfy", comfy_mod),
        ("comfy.ldm", comfy_ldm),
        ("comfy.ldm.minimax", comfy_mm_pkg),
        ("comfy.ldm.minimax.model", comfy_mm_model),
        ("comfy.model_prefetch", comfy_prefetch),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    class _Blk(torch.nn.Module):
        def __init__(self, fill_val: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((2, 2), fill_val, dtype=torch.float32), requires_grad=False)

        def forward(self, h, *_a, **_kw):
            return h * self.weight.mean()

    class _DM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_Blk(2.0), _Blk(3.0)])

        def rope_freqs(self, pos_ids, _dev):
            return pos_ids

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            for blk in self.blocks:
                h = blk(h, t_emb, mod_segments, None, transformer_options=transformer_options)
            return h

    dm = _DM()
    mp = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dm, current_weight_patches_uuid=None))
    streamer = FixedSlotBlockStreamer(dm, keep_gpu_blocks=1, device="cpu", pin_host=False, pack_workers=1)
    cache = install_dense_step_cache(mp, thresh=0.1, warmup_steps=1, tail_steps=0, max_consecutive_skips=4, total_steps=10)
    try:
        layout = types.SimpleNamespace(position_ids=torch.zeros((1, 1)))
        x = torch.ones((2, 2), dtype=torch.float32)

        # Call 0: warmup, computes block0 (*2.0) * block1 (*3.0) = 6.0 and caches residual (+4.0)
        y0 = dm._run_blocks(x.clone(), None, None, layout, {})
        assert torch.allclose(y0, torch.full((2, 2), 6.0))
        assert cache.stats.steps_cached == 0

        # Call 1: same weight epoch & identical b0 -> skips block 1 and returns cached 6.0
        y1 = dm._run_blocks(x.clone(), None, None, layout, {})
        assert torch.allclose(y1, torch.full((2, 2), 6.0))
        assert cache.stats.steps_cached == 1

        # Mutate block 1 weight + refresh streamer (bumps dm._orbit_weight_epoch) -> MUST recompute!
        streamer.restore_host_refs()
        with torch.no_grad():
            dm.blocks[1].weight.fill_(5.0)
        streamer.refresh_offloaded_blocks()

        y2 = dm._run_blocks(x.clone(), None, None, layout, {})
        assert torch.allclose(y2, torch.full((2, 2), 10.0))
        assert cache.stats.steps_cached == 1

        # Call 3: identical b0 under new epoch -> caches new residual -> skips cleanly (10.0)
        y3 = dm._run_blocks(x.clone(), None, None, layout, {})
        assert torch.allclose(y3, torch.full((2, 2), 10.0))
        assert cache.stats.steps_cached == 2

        # Non-streamed/direct epoch bump (e.g., revert weight to 3.0 and bump _orbit_weight_epoch) -> recomputes 6.0!
        streamer.restore_host_refs()
        with torch.no_grad():
            dm.blocks[1].weight.fill_(3.0)
        streamer.refresh_offloaded_blocks()
        y4 = dm._run_blocks(x.clone(), None, None, layout, {})
        assert torch.allclose(y4, torch.full((2, 2), 6.0))
        assert cache.stats.steps_cached == 2
    finally:
        cache.uninstall()
        streamer.close()


def test_step_cache_standalone_hooks_bounded_lru_and_prefetch_pruning(monkeypatch) -> None:
    """Round-13 regressions: standalone hook invalidation, bounded LRU/trajectory clearing, and zero skipped-block prefetch pins."""
    import sys
    import types
    from orbit_x2v.dense.step_cache import install_dense_step_cache

    pinned_modules: list[Any] = []
    cleaned_modules: list[Any] = []

    def _fake_prefetch_pop(queue, device, module, *_a, **_kw):
        if queue is None:
            return
        consumed = queue.pop(0)
        if consumed is not None:
            cleaned_modules.append(consumed[1])
        nxt = queue[0]
        if nxt is not None:
            pinned_modules.append(nxt)
            queue[0] = (None, (nxt, [nxt]))

    comfy_mod = types.ModuleType("comfy")
    comfy_ldm = types.ModuleType("comfy.ldm")
    comfy_mm_pkg = types.ModuleType("comfy.ldm.minimax")
    comfy_mm_model = types.ModuleType("comfy.ldm.minimax.model")
    comfy_mm_model.rope_rotation_table = lambda rf, _dt: rf
    comfy_prefetch = types.ModuleType("comfy.model_prefetch")
    comfy_prefetch.make_prefetch_queue = lambda blks, *_a, **_kw: [None, *blks, None]
    comfy_prefetch.prefetch_queue_pop = _fake_prefetch_pop
    comfy_mod.ldm = comfy_ldm
    comfy_mod.model_prefetch = comfy_prefetch
    comfy_ldm.minimax = comfy_mm_pkg
    comfy_mm_pkg.model = comfy_mm_model
    for mod_name, mod_obj in (
        ("comfy", comfy_mod),
        ("comfy.ldm", comfy_ldm),
        ("comfy.ldm.minimax", comfy_mm_pkg),
        ("comfy.ldm.minimax.model", comfy_mm_model),
        ("comfy.model_prefetch", comfy_prefetch),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    class _Blk(torch.nn.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((2, 2), val, dtype=torch.float32), requires_grad=False)

        def forward(self, h, *_a, **_kw):
            return h * self.weight.mean()

    class _DM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_Blk(2.0), _Blk(3.0)])

        def rope_freqs(self, pos_ids, _dev):
            return pos_ids

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            for blk in self.blocks:
                h = blk(h, t_emb, mod_segments, None, transformer_options=transformer_options)
            return h

    class _StandaloneHookMP:
        def __init__(self, dm_mod) -> None:
            self.model = types.SimpleNamespace(diffusion_model=dm_mod, current_weight_patches_uuid=None)
            self.current_hooks = None
            self.hook_backup = {}

        def patch_hooks(self, hooks) -> None:
            dm_local = self.model.diffusion_model
            if hooks is not None:
                if "b1" not in self.hook_backup:
                    self.hook_backup["b1"] = dm_local.blocks[1].weight.data.clone()
                with torch.no_grad():
                    dm_local.blocks[1].weight.fill_(float(hooks))
            else:
                self.unpatch_hooks()
            self.current_hooks = hooks

        def unpatch_hooks(self) -> None:
            dm_local = self.model.diffusion_model
            if "b1" in self.hook_backup:
                with torch.no_grad():
                    dm_local.blocks[1].weight.copy_(self.hook_backup.pop("b1"))
            self.current_hooks = None

        def apply_hooks(self, hooks, force_apply: bool = False) -> dict:
            if self.current_hooks == hooks and (not force_apply or hooks is None):
                return {}
            self.patch_hooks(hooks)
            return {}

    dm = _DM()
    mp = _StandaloneHookMP(dm)
    cache = install_dense_step_cache(mp, thresh=0.1, warmup_steps=1, tail_steps=0, max_consecutive_skips=4, total_steps=10)
    try:
        layout = types.SimpleNamespace(position_ids=torch.zeros((1, 1)))
        x = torch.ones((2, 2), dtype=torch.float32)

        # Warm cache & trigger 1 cache hit; prefetch must pin ONLY block 0 on skip (NOT block 1!)
        y0 = dm._run_blocks(x.clone(), None, None, layout, {})
        assert torch.allclose(y0, torch.full((2, 2), 6.0))
        pinned_modules.clear()
        cleaned_modules.clear()
        y1 = dm._run_blocks(x.clone(), None, None, layout, {})
        assert torch.allclose(y1, torch.full((2, 2), 6.0))
        assert cache.stats.steps_cached == 1
        assert pinned_modules == [dm.blocks[0]]
        assert len(cleaned_modules) == 1 and cleaned_modules[0][0] is dm.blocks[0]

        # P1 #2: Standalone patch_hooks/apply_hooks AND pre-existing sibling changing cached weight of same hook identity (force_apply=True)
        sibling = _StandaloneHookMP(dm)
        sibling.patch_hooks(5.0)
        y2 = dm._run_blocks(x.clone(), None, None, layout, {})
        assert torch.allclose(y2, torch.full((2, 2), 10.0))
        assert cache.stats.steps_cached == 1

        # Same sibling & same hook_backup len (1), force-applied to 8.0 -> tail tensor version catches it -> 16.0!
        sibling.apply_hooks(8.0, force_apply=True)
        y2b = dm._run_blocks(x.clone(), None, None, layout, {})
        assert torch.allclose(y2b, torch.full((2, 2), 16.0))

        sibling.apply_hooks(None)
        y3 = dm._run_blocks(x.clone(), None, None, layout, {})
        assert torch.allclose(y3, torch.full((2, 2), 6.0))

        # P2 #1: Null prefetch_queue on cache hit still calls prefetch_queue_pop(None, ..., malloc_scope="block")
        null_pops: list[tuple[Any, Any]] = []
        monkeypatch.setattr(comfy_prefetch, "make_prefetch_queue", lambda *_a, **_kw: None)
        monkeypatch.setattr(
            comfy_prefetch,
            "prefetch_queue_pop",
            lambda q, _dev, mod, *_a, **_kw: null_pops.append((q, mod)),
        )
        # Warm 1 step under new sig, then hit
        dm._run_blocks(x.clone(), None, None, layout, {"uuids": "null-q"})
        null_pops.clear()
        dm._run_blocks(x.clone(), None, None, layout, {"uuids": "null-q"})
        assert null_pops == [(None, dm.blocks[0]), (None, None)]

        # P2 #3: 10 interrupted trajectories with distinct UUIDs stay bounded (<= _max_branch_states=4)
        for idx in range(10):
            dm._run_blocks(x.clone(), None, None, layout, {"uuids": f"job-{idx}"})
        assert len(cache._tls.states) <= cache._max_branch_states

        # P2 #3b: rising sigma across jobs clears previous interrupted branch states immediately
        sched = torch.tensor([10.0, 5.0, 1.0])
        dm._run_blocks(x.clone(), None, None, layout, {"uuids": "a", "sample_sigmas": sched, "sigmas": torch.tensor([10.0])})
        dm._run_blocks(x.clone(), None, None, layout, {"uuids": "a", "sample_sigmas": sched, "sigmas": torch.tensor([5.0])})
        dm._run_blocks(x.clone(), None, None, layout, {"uuids": "b", "sample_sigmas": sched, "sigmas": torch.tensor([10.0])})
        assert len(cache._tls.states) == 1
    finally:
        cache.uninstall()


def test_lingbot_adapter_closed_state_guard() -> None:
    """Round-14 P1 #5 regression: closed LingBotMoEAdapter invalidates _gpu_tiers_ready and rejects prepare_gpu_tiers()."""
    import types
    from orbit_x2v.adapters.lingbot import LingBotMoEAdapter
    from orbit_x2v.hardware import HardwareProfile

    class _DummyStore:
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.closed = False

        def release_full_host_copies(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    adapter = LingBotMoEAdapter.__new__(LingBotMoEAdapter)
    adapter.transformer = torch.nn.Linear(2, 2)
    adapter.store = _DummyStore()
    adapter.plan = types.SimpleNamespace(gpu_cache_slots=0, ring_layers=0, dequant_chunk_experts=1)
    adapter.hw = HardwareProfile(gpu_name="CPU", gpu_index=0, gpu_total_mb=1024.0, host_total_mb=4096.0, host_available_mb=2048.0)
    adapter.device = torch.device("cpu")
    adapter.engine = None
    adapter._gpu_tiers_ready = True
    adapter._closed = False
    adapter.close()
    assert adapter._closed is True
    assert adapter._gpu_tiers_ready is False
    assert adapter.store.closed is True
    try:
        adapter.prepare_gpu_tiers()
        raise AssertionError("expected RuntimeError on closed adapter")
    except RuntimeError as exc:
        assert "closed" in str(exc).lower()


def test_step_cache_inference_mode_tensors_no_version_error(monkeypatch) -> None:
    """Round-15 P1 #1 regression: inference-mode weights inside torch.inference_mode() must not raise _version RuntimeError."""
    import sys
    import types
    from orbit_x2v.dense.step_cache import install_dense_step_cache

    comfy_mod = types.ModuleType("comfy")
    comfy_ldm = types.ModuleType("comfy.ldm")
    comfy_mm_pkg = types.ModuleType("comfy.ldm.minimax")
    comfy_mm_model = types.ModuleType("comfy.ldm.minimax.model")
    comfy_mm_model.rope_rotation_table = lambda rf, _dt: rf
    comfy_prefetch = types.ModuleType("comfy.model_prefetch")
    comfy_prefetch.make_prefetch_queue = lambda *_a, **_kw: None
    comfy_prefetch.prefetch_queue_pop = lambda *_a, **_kw: None
    comfy_mod.ldm = comfy_ldm
    comfy_mod.model_prefetch = comfy_prefetch
    comfy_ldm.minimax = comfy_mm_pkg
    comfy_mm_pkg.model = comfy_mm_model
    for mod_name, mod_obj in (
        ("comfy", comfy_mod),
        ("comfy.ldm", comfy_ldm),
        ("comfy.ldm.minimax", comfy_mm_pkg),
        ("comfy.ldm.minimax.model", comfy_mm_model),
        ("comfy.model_prefetch", comfy_prefetch),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    class _Blk(torch.nn.Module):
        def __init__(self, fill_val: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((2, 2), fill_val, dtype=torch.float32), requires_grad=False)

        def forward(self, h, *_a, **_kw):
            return h * self.weight.mean()

    class _DM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_Blk(2.0), _Blk(3.0)])

        def rope_freqs(self, pos_ids, _dev):
            return pos_ids

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            for blk in self.blocks:
                h = blk(h, t_emb, mod_segments, None, transformer_options=transformer_options)
            return h

    with torch.inference_mode():
        dm = _DM()
        mp = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dm, current_weight_patches_uuid=None))
        cache = install_dense_step_cache(mp, thresh=0.1, warmup_steps=1, tail_steps=0, max_consecutive_skips=4, total_steps=10)
        try:
            layout = types.SimpleNamespace(position_ids=torch.zeros((1, 1)))
            x = torch.ones((2, 2), dtype=torch.float32)
            y0 = dm._run_blocks(x.clone(), None, None, layout, {})
            y1 = dm._run_blocks(x.clone(), None, None, layout, {})
            assert torch.allclose(y0, torch.full((2, 2), 6.0))
            assert torch.allclose(y1, torch.full((2, 2), 6.0))
            assert cache.stats.steps_cached == 1

            # Round-16 P1 #3: Direct in-place mutation of inference weights outside hook paths invalidates cache
            dm.blocks[1].weight.fill_(5.0)
            y2 = dm._run_blocks(x.clone(), None, None, layout, {})
            assert torch.allclose(y2, torch.full((2, 2), 10.0))
            assert cache.stats.steps_cached == 1

            # Round-17 P1: Full-tensor checksum catches single-element interior edit at index 777
            dm_big = _DM()
            dm_big.blocks[1].weight = torch.nn.Parameter(torch.zeros((4096,), dtype=torch.float32), requires_grad=False)
            dm_big.blocks[1].forward = lambda h, *_a, **_kw: h * dm_big.blocks[1].weight.sum()
            mp_big = types.SimpleNamespace(
                model=types.SimpleNamespace(diffusion_model=dm_big, current_weight_patches_uuid=None)
            )
            cache_big = install_dense_step_cache(
                mp_big, thresh=0.1, warmup_steps=1, tail_steps=0, max_consecutive_skips=4, total_steps=10
            )
            try:
                yb0 = dm_big._run_blocks(x.clone(), None, None, layout, {})
                yb1 = dm_big._run_blocks(x.clone(), None, None, layout, {})
                assert torch.allclose(yb0, torch.zeros((2, 2)))
                assert torch.allclose(yb1, torch.zeros((2, 2)))
                assert cache_big.stats.steps_cached == 1
                dm_big.blocks[1].weight[777] = 2.0
                yb2 = dm_big._run_blocks(x.clone(), None, None, layout, {})
                assert torch.allclose(yb2, torch.full((2, 2), 4.0))
                assert cache_big.stats.steps_cached == 1
            finally:
                cache_big.uninstall()
        finally:
            cache.uninstall()


def test_stage_rpc_stalled_upload_does_not_block_healthy_request() -> None:
    """Round-16 P2 #3 regression: stalled RPC body upload times out without holding _inflight_sem."""
    import socket
    import time
    from orbit_x2v.parallel.disaggregated_rpc import StageRPCClient, StageRPCServer

    def _echo(tensors, _meta):
        return {"y": tensors["x"] + 1.0}, {"ok": "1"}

    srv = StageRPCServer({"echo": _echo}, max_inflight=1, request_timeout_s=0.35)
    try:
        # Connect raw TCP socket, send Content-Length=4096 headers and stall (send 0 body bytes)
        stalled = socket.create_connection((srv.host, srv.port), timeout=2.0)
        stalled.sendall(
            b"POST /stage/echo HTTP/1.1\r\n"
            b"Host: localhost\r\n"
            b"Content-Length: 4096\r\n"
            b"Content-Type: application/octet-stream\r\n\r\n"
        )
        time.sleep(0.05)

        # Healthy request MUST complete quickly despite max_inflight=1 and stalled upload
        client = StageRPCClient(srv.base_url, timeout_s=1.0)
        t0 = time.perf_counter()
        out_tensors, out_meta = client.call_stage("echo", {"x": torch.tensor([2.0])})
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.25
        assert torch.allclose(out_tensors["y"], torch.tensor([3.0]))
        assert out_meta["metadata"] == {"ok": "1"}

        # Stalled socket receives 408 or closes cleanly once server request_timeout_s expires
        resp = b""
        while True:
            try:
                chunk = stalled.recv(1024)
            except OSError:
                break
            if not chunk:
                break
            resp += chunk
        stalled.close()
        assert (b"408" in resp) or (resp == b"")
    finally:
        srv.close()


def test_stage_rpc_buffered_bytes_cap_and_lingbot_runtime_eviction(tmp_path: Path) -> None:
    """Round-17 P1/P2 regressions: StageRPCServer cumulative buffer cap (503) + core LingBot module eviction."""
    import threading
    import time
    import urllib.error
    import pytest as _pytest
    from orbit_x2v.adapters.lingbot import activate_lingbot_runtime_root
    import orbit_x2v.adapters.lingbot as lingbot_mod
    import orbit_x2v.parallel.disaggregated_rpc as rpc_mod
    from orbit_x2v.parallel.disaggregated_rpc import StageRPCClient, StageRPCServer, pack_tensor_bundle

    payload = pack_tensor_bundle({"x": torch.arange(2048, dtype=torch.float32)}, {"step": "1"})
    cap = len(payload) * 2 + 256
    entered = threading.Event()
    release = threading.Event()

    def _slow(tensors, _meta):
        entered.set()
        release.wait(timeout=3.0)
        return {"y": tensors["x"][:1]}, {"ok": "1"}

    srv = StageRPCServer({"slow": _slow}, max_inflight=2, max_payload_bytes=cap, max_buffered_bytes=cap)
    try:
        cli = StageRPCClient(srv.base_url, timeout_s=3.0)
        holder: list[object] = []

        def _worker() -> None:
            holder.append(cli.call_stage("slow", {"x": torch.arange(2048, dtype=torch.float32)}, metadata={"step": "1"}))

        t1 = threading.Thread(target=_worker, daemon=True)
        t1.start()
        assert entered.wait(timeout=2.0)

        with _pytest.raises(urllib.error.HTTPError) as exc503:
            cli.call_stage("slow", {"x": torch.arange(2048, dtype=torch.float32)}, metadata={"step": "1"})
        assert exc503.value.code == 503

        release.set()
        t1.join(timeout=3.0)
        assert len(holder) == 1
        deadline = time.perf_counter() + 1.0
        while srv._buffered_bytes != 0 and time.perf_counter() < deadline:
            time.sleep(0.01)
        assert srv._buffered_bytes == 0
    finally:
        release.set()
        srv.close()

    # Core LingBot runtime eviction across two code roots
    root_a = tmp_path / "lb_a"
    root_b = tmp_path / "lb_b"
    for r, tag in ((root_a, "CORE_A"), (root_b, "CORE_B")):
        r.mkdir(parents=True)
        (r / "lingbot_sdnq_runtime.py").write_text(f"TAG = {tag!r}\n", encoding="utf-8")

    prev_path = list(sys.path)
    prev_root = lingbot_mod._ACTIVE_LINGBOT_RUNTIME_ROOT
    try:
        activate_lingbot_runtime_root(root_a)
        import lingbot_sdnq_runtime as rt_a  # type: ignore

        assert rt_a.TAG == "CORE_A"
        activate_lingbot_runtime_root(root_b)
        import lingbot_sdnq_runtime as rt_b  # type: ignore

        assert rt_b.TAG == "CORE_B"
        assert str(root_a.resolve()) not in sys.path
    finally:
        for mod_name in list(sys.modules.keys()):
            if mod_name == "lingbot_sdnq_runtime" or mod_name == "lingbot_video" or mod_name.startswith("lingbot_video."):
                sys.modules.pop(mod_name, None)
        sys.path[:] = prev_path
        lingbot_mod._ACTIVE_LINGBOT_RUNTIME_ROOT = prev_root


def test_round18_lingbot_nonstreaming_rpc_trickle_and_bit_fingerprint(monkeypatch, tmp_path: Path) -> None:
    """Round-18 P0/P1 regressions: non-streaming LingBot load, RPC trickle/multi-chunk cap, and 1-ULP bit fingerprint."""
    import select
    import socket
    import threading
    import time
    import types
    import urllib.error
    import pytest as _pytest

    import orbit_x2v.adapters.lingbot as lingbot_mod
    from orbit_x2v.adapters.lingbot import LingBotMoEAdapter
    from orbit_x2v.dense.step_cache import DenseStepCache, _inference_device_bit_fingerprint
    import orbit_x2v.parallel.disaggregated_rpc as rpc_mod
    from orbit_x2v.parallel.disaggregated_rpc import StageRPCClient, StageRPCServer, pack_tensor_bundle

    # 1. P0: LingBotMoEAdapter.from_pretrained(..., low_ram_streaming=False) passes str(root_path) cleanly
    lb_dir = tmp_path / "lingbot_nonstream"
    lb_dir.mkdir(parents=True)
    (lb_dir / "lingbot_sdnq_runtime.py").write_text(
        "CALLS = []\n"
        "def load_transformer(root, **kwargs):\n"
        "    CALLS.append((root, kwargs))\n"
        "    return {'stub_transformer': root}\n",
        encoding="utf-8",
    )
    prev_path = list(sys.path)
    prev_root = lingbot_mod._ACTIVE_LINGBOT_RUNTIME_ROOT
    sentinel = object()
    monkeypatch.setattr(LingBotMoEAdapter, "from_transformer", classmethod(lambda cls, tr, **_kw: (sentinel, tr)))
    try:
        res_adapter, res_tr = LingBotMoEAdapter.from_pretrained(lb_dir, low_ram_streaming=False)
        assert res_adapter is sentinel
        assert res_tr == {"stub_transformer": str(lb_dir.resolve())}
    finally:
        sys.modules.pop("lingbot_sdnq_runtime", None)
        sys.path[:] = prev_path
        lingbot_mod._ACTIVE_LINGBOT_RUNTIME_ROOT = prev_root

    # 2. P1: Trickle upload bypassing per-recv timeout fails 408 on total read_deadline and never runs handler;
    #    multi-chunk (>64 KiB) upload respects max_buffered_bytes across concurrent requests.
    called_counts = [0]
    entered = threading.Event()
    release = threading.Event()

    def _handler(tensors, _meta):
        called_counts[0] += 1
        entered.set()
        release.wait(timeout=3.0)
        return {"y": tensors["x"][:1]}, {"ok": "1"}

    big_tensor = {"x": torch.arange(65536, dtype=torch.float32)}  # ~256 KiB > 64 KiB
    big_payload = pack_tensor_bundle(big_tensor, {"k": "big"})
    assert len(big_payload) > 65536 * 2
    cap = len(big_payload) * 2 + 1024

    srv = StageRPCServer(
        {"echo": _handler},
        max_inflight=2,
        request_timeout_s=0.18,
        max_payload_bytes=cap,
        max_buffered_bytes=cap,
    )
    unpack_calls = [0]
    orig_unpack = rpc_mod.unpack_tensor_bundle

    def _spy_unpack(blob: bytes):
        unpack_calls[0] += 1
        return orig_unpack(blob)

    monkeypatch.setattr(rpc_mod, "unpack_tensor_bundle", _spy_unpack)
    try:
        tiny_payload = pack_tensor_bundle({"x": torch.tensor([1.0], dtype=torch.float32)}, {"t": "1"})
        parts = [tiny_payload[i : i + max(1, len(tiny_payload) // 8)] for i in range(0, len(tiny_payload), max(1, len(tiny_payload) // 8))]
        trickle = socket.create_connection((srv.host, srv.port), timeout=2.0)
        trickle.sendall(
            (
                f"POST /stage/echo HTTP/1.1\r\n"
                f"Host: localhost\r\n"
                f"Content-Length: {len(tiny_payload)}\r\n"
                f"Content-Type: application/octet-stream\r\n\r\n"
            ).encode("ascii")
        )
        for part in parts:
            readable, _, _ = select.select([trickle], [], [], 0.0)
            if readable:
                break
            try:
                trickle.sendall(part)
            except OSError:
                break
            readable, _, _ = select.select([trickle], [], [], 0.05)
            if readable:
                break
        resp = b""
        while True:
            try:
                chunk = trickle.recv(1024)
            except OSError:
                break
            if not chunk:
                break
            resp += chunk
        trickle.close()
        assert b"408" in resp
        assert unpack_calls[0] == 0
        assert called_counts[0] == 0

        # Concurrent multi-chunk (>64 KiB) request within cap succeeds while 2nd concurrent exceeds cap -> 503
        cli = StageRPCClient(srv.base_url, timeout_s=3.0)
        holder: list[object] = []

        def _bg() -> None:
            holder.append(cli.call_stage("echo", big_tensor, metadata={"k": "big"}))

        th = threading.Thread(target=_bg, daemon=True)
        th.start()
        assert entered.wait(timeout=2.0)

        with _pytest.raises(urllib.error.HTTPError) as exc503:
            cli.call_stage("echo", big_tensor, metadata={"k": "big"})
        assert exc503.value.code == 503

        release.set()
        th.join(timeout=3.0)
        assert len(holder) == 1
        deadline = time.perf_counter() + 1.0
        while srv._buffered_bytes != 0 and time.perf_counter() < deadline:
            time.sleep(0.01)
        assert srv._buffered_bytes == 0
    finally:
        release.set()
        srv.close()

    # 3. P1: DenseStepCache raw-bit fingerprint catches 1-ULP edit in 2M-element FP32 tensor + strided FP8/BF16
    class _PassBlk(torch.nn.Module):
        def forward(self, h, *_a, **_kw):
            return h

    class _BigBlk1(torch.nn.Module):
        def __init__(self, w_2m_p, bf16_p, e4_buf, e5_buf) -> None:
            super().__init__()
            self.w_2m = w_2m_p
            self.bf16_t = bf16_p
            self.register_buffer("fp8_e4", e4_buf)
            self.register_buffer("fp8_e5", e5_buf)

        def forward(self, h, *_a, **_kw):
            return h + self.w_2m[777]

    class _BigDM(torch.nn.Module):
        def __init__(self, w_2m_p, bf16_p, e4_buf, e5_buf) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_PassBlk(), _BigBlk1(w_2m_p, bf16_p, e4_buf, e5_buf)])

        def rope_freqs(self, pos_ids, _dev):
            return pos_ids

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            for blk in self.blocks:
                h = blk(h, t_emb, mod_segments, None, transformer_options=transformer_options)
            return h

    with torch.inference_mode():
        w_2m = torch.nn.Parameter(torch.ones((2097152,), dtype=torch.float32), requires_grad=False)
        bf16_t = torch.nn.Parameter(torch.ones((128, 64), dtype=torch.bfloat16).t(), requires_grad=False)
        fp8_e4 = torch.ones((64, 32), dtype=torch.float8_e4m3fn).t()
        fp8_e5 = torch.ones((64, 32), dtype=torch.float8_e5m2).t()

        # Verify device helper on CPU (and CUDA if present) for 1-ULP + non-contiguous FP8/BF16
        fp_a1, fp_a2 = _inference_device_bit_fingerprint(w_2m, 1)
        w_2m[777] = 1.0000001192092896
        fp_b1, fp_b2 = _inference_device_bit_fingerprint(w_2m, 1)
        assert (int(fp_a1.item()), int(fp_a2.item())) != (int(fp_b1.item()), int(fp_b2.item()))
        w_2m[777] = 1.0
        if torch.cuda.is_available():
            wc = w_2m.cuda()
            ca1, ca2 = _inference_device_bit_fingerprint(wc, 1)
            wc[777] = 1.0000001192092896
            cb1, cb2 = _inference_device_bit_fingerprint(wc, 1)
            assert (int(ca1.item()), int(ca2.item())) != (int(cb1.item()), int(cb2.item()))
            assert _inference_device_bit_fingerprint(fp8_e4.cuda(), 3)[0].dtype == torch.int64
        assert _inference_device_bit_fingerprint(bf16_t, 2)[0].dtype == torch.int64
        assert _inference_device_bit_fingerprint(fp8_e4, 3)[0].dtype == torch.int64
        assert _inference_device_bit_fingerprint(fp8_e5, 4)[0].dtype == torch.int64

        dm_u = _BigDM(w_2m, bf16_t, fp8_e4, fp8_e5)
        import contextlib

        fake_comfy = types.ModuleType("comfy")
        fake_ldm = types.ModuleType("comfy.ldm")
        fake_mm_pkg = types.ModuleType("comfy.ldm.minimax")
        fake_mm = types.ModuleType("comfy.ldm.minimax.model")
        fake_mm.rope_rotation_table = lambda rf, dt: rf
        fake_prefetch = types.ModuleType("comfy.model_prefetch")
        fake_prefetch.make_prefetch_queue = lambda *_a, **_kw: None
        fake_prefetch.prefetch_queue_pop = lambda *_a, **_kw: None
        fake_comfy.ldm = fake_ldm
        fake_comfy.model_prefetch = fake_prefetch
        fake_ldm.minimax = fake_mm_pkg
        fake_mm_pkg.model = fake_mm
        for m_name, m_obj in (
            ("comfy", fake_comfy),
            ("comfy.ldm", fake_ldm),
            ("comfy.ldm.minimax", fake_mm_pkg),
            ("comfy.ldm.minimax.model", fake_mm),
            ("comfy.model_prefetch", fake_prefetch),
        ):
            monkeypatch.setitem(sys.modules, m_name, m_obj)
        mp_u = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dm_u, current_weight_patches_uuid=None))
        sc_u = DenseStepCache(mp_u, thresh=0.1, warmup_steps=1, tail_steps=0, max_consecutive_skips=4, total_steps=10).install()
        try:
            x = torch.zeros((2, 2), dtype=torch.float32)
            layout = types.SimpleNamespace(position_ids=torch.zeros((1, 1)))
            sig0 = sc_u._current_weight_sig(dm_u)
            dm_u._run_blocks(x.clone(), None, None, layout, {})
            dm_u._run_blocks(x.clone(), None, None, layout, {})
            assert sc_u.stats.steps_cached == 1

            w_2m[777] = 1.0000001192092896
            sig1 = sc_u._current_weight_sig(dm_u)
            assert sig1 != sig0
            y2 = dm_u._run_blocks(x.clone(), None, None, layout, {})
            assert float(y2.flatten()[0].item()) == _pytest.approx(1.0000001192092896)
            assert sc_u.stats.steps_cached == 1

            # Singleton / strided-tail inference buffers (e.g. 65537 = 65536 + stride-2 tail, or 1-elem bf16)
            strided_tail = torch.ones(131074)[::2]
            bf16_single = torch.ones(4, dtype=torch.bfloat16)[::2][:1]
            dm_u.blocks[1].register_buffer("strided_tail", strided_tail)
            dm_u.blocks[1].register_buffer("bf16_single", bf16_single)
            sig_s0 = sc_u._current_weight_sig(dm_u)
            strided_tail[-1] = 2.0
            sig_s1 = sc_u._current_weight_sig(dm_u)
            assert sig_s1 != sig_s0
            d_s0 = _inference_device_bit_fingerprint(strided_tail, 5)
            strided_tail[-1] = 3.0
            d_s1 = _inference_device_bit_fingerprint(strided_tail, 5)
            assert (int(d_s0[0].item()), int(d_s0[1].item())) != (int(d_s1[0].item()), int(d_s1[1].item()))
            _inference_device_bit_fingerprint(bf16_single, 6)
            if torch.cuda.is_available():
                st_cuda = strided_tail.clone().cuda()
                assert _inference_device_bit_fingerprint(st_cuda, 5)[0].dtype == torch.int64
                assert _inference_device_bit_fingerprint(bf16_single.clone().cuda(), 6)[0].dtype == torch.int64
        finally:
            sc_u.uninstall()


def test_streamer_single_copy_host_storage_and_external_run_blocks_coexistence() -> None:
    """Offloaded params must alias host_packed (zero duplicate RAM) and preserve external _run_blocks wrappers."""
    from orbit_x2v.dense.streaming import FixedSlotBlockStreamer

    class _Blk(torch.nn.Module):
        def __init__(self, fill_v: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((64, 64), fill_v, dtype=torch.float32), requires_grad=False)

        def forward(self, h, *_a, **_kw):
            return h + self.weight.mean()

    class _MMDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_Blk(1.0), _Blk(2.0), _Blk(3.0)])

        def _run_blocks(self, h, *_a, **_kw):
            for blk in self.blocks:
                h = blk(h)
            return h

    dm = _MMDM()
    orig_rb = dm._run_blocks
    wrapper_calls: list[str] = []

    def _external_dwd_wrapper(h, *a, **kw):
        wrapper_calls.append("called")
        return orig_rb(h, *a, **kw) * 2.0

    dm._run_blocks = _external_dwd_wrapper  # type: ignore[method-assign]
    st = FixedSlotBlockStreamer(dm, keep_gpu_blocks=1, device="cpu", pin_host=False, pack_workers=1)
    try:
        # Verify single-copy aliasing on offloaded blocks 1 & 2
        for bi in (1, 2):
            p = dm.blocks[bi].weight
            assert p.untyped_storage().data_ptr() == st.host_packed[bi].untyped_storage().data_ptr()
        # External _run_blocks wrapper stays intact and executes while generic hooks stream blocks 1 & 2
        assert dm._run_blocks is _external_dwd_wrapper
        y = dm._run_blocks(torch.zeros((2, 2), dtype=torch.float32))
        assert wrapper_calls == ["called"]
        assert torch.allclose(y, torch.full((2, 2), (1.0 + 2.0 + 3.0) * 2.0))
    finally:
        st.close()


def test_release_mmap_tensor_pages_interior_clean(tmp_path) -> None:
    """Verify _find_file_mmap_ranges + _release_mmap_tensor_pages drops strictly interior pages safely."""
    if not sys.platform.startswith("linux"):
        import pytest as _pytest

        _pytest.skip("Linux /proc/self/maps + madvise(MADV_DONTNEED) interior page release")
    import mmap as _mmap
    import os
    from orbit_x2v.dense.streaming import (
        FixedSlotBlockStreamer,
        _find_file_mmap_ranges,
        _release_mmap_tensor_pages,
    )

    f_path = tmp_path / "mmap_weights.bin"
    raw_bytes = (torch.arange(16384, dtype=torch.float32)).numpy().tobytes()
    f_path.write_bytes(raw_bytes)
    fd = os.open(f_path, os.O_RDONLY)
    mm_obj = _mmap.mmap(fd, len(raw_bytes), flags=_mmap.MAP_PRIVATE, prot=_mmap.PROT_READ | _mmap.PROT_WRITE)
    try:
        ranges = _find_file_mmap_ranges(f_path)
        assert len(ranges) >= 1
        t = torch.frombuffer(mm_obj, dtype=torch.float32, count=16384)
        blk = torch.nn.Linear(128, 128, bias=False)
        blk.weight = torch.nn.Parameter(t.view(128, 128), requires_grad=False)
        dm = torch.nn.Module()
        dm.blocks = torch.nn.ModuleList([blk])
        dm._orbit_ckpt_path = str(f_path)

        st = FixedSlotBlockStreamer(dm, keep_gpu_blocks=0, device="cpu", pin_host=False, pack_workers=1)
        try:
            # Verify copied packed values remain exact after interior mmap pages were released
            assert torch.equal(dm.blocks[0].weight.detach().reshape(-1), torch.arange(16384, dtype=torch.float32))
            released = _release_mmap_tensor_pages(int(t.data_ptr()), int(t.numel() * 4), ranges, fd)
            assert released >= 4096
        finally:
            st.close()
    finally:
        mm_obj.close()
        os.close(fd)


if __name__ == "__main__":
    test_sequence_chunked_mlp_exact_cpu()
    test_mmap_host_pinned_region_cpu_slicing()
    test_fixed_slot_block_streamer_heterogeneous_cpu()
    test_backends_registry_lifecycle_and_cluster_topologies()
    test_ref2va_presets_and_keep_blocks_policy()
    print("ALL_CPU_STREAMING_AND_BACKEND_TESTS_PASSED")

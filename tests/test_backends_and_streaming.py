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


def test_mmap_host_pinned_region_cpu_slicing() -> None:
    arr = torch.arange(0, 1024, dtype=torch.float32).reshape(32, 32)
    with tempfile.NamedTemporaryFile() as tmp:
        tmp.write(arr.numpy().tobytes())
        tmp.flush()
        with MmapHostPinnedRegion(tmp.name, register_cuda=False) as region:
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

    fake_mm = types.ModuleType("comfy.ldm.minimax.model")
    fake_mm.rope_rotation_table = lambda rf, dt: rf
    monkeypatch.setitem(sys.modules, "comfy", types.ModuleType("comfy"))
    monkeypatch.setitem(sys.modules, "comfy.ldm", types.ModuleType("comfy.ldm"))
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax", types.ModuleType("comfy.ldm.minimax"))
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax.model", fake_mm)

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


if __name__ == "__main__":
    test_sequence_chunked_mlp_exact_cpu()
    test_mmap_host_pinned_region_cpu_slicing()
    test_fixed_slot_block_streamer_heterogeneous_cpu()
    test_backends_registry_lifecycle_and_cluster_topologies()
    test_ref2va_presets_and_keep_blocks_policy()
    print("ALL_CPU_STREAMING_AND_BACKEND_TESTS_PASSED")

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import types

import pytest
import torch
from safetensors.torch import load_file, save_file

from orbit_x2v.adapters.wan22 import Wan22DualExpertAdapter, Wan22DualExpertConfig
from orbit_x2v.conditioning_cache import (
    BoundedConditioningCache,
    build_conditioning_cache_key,
    fingerprint_file,
)
from orbit_x2v.dense.loader import SVDQuantBypassLinear
from orbit_x2v.dense.streaming import (
    FixedSlotBlockStreamer,
    StreamingGranularity,
    partition_block_submodules,
)
from orbit_x2v.kernels_nvfp4 import (
    BlackwellNVFP4Linear,
    QuantizationPolicy,
    convert_linear_modules_to_nvfp4,
    dequantize_mxfp8_e4m3,
    nvfp4a8_linear,
    quantize_mxfp8_e4m3,
    supports_blackwell_nvfp4a8,
)
from orbit_x2v.residency import (
    BoundedHostStagingPool,
    FileBackedWeightReader,
    ResidencyBudget,
    ResidencyTier,
    SafetensorsShardIndex,
    WeightReaderBackend,
    WeightUnitSpec,
    plan_weight_residency,
)


class _ToyAttn(torch.nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.qkv = torch.nn.Linear(dim, dim * 2, bias=False)
        self.proj = torch.nn.Linear(dim * 2, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.tanh(self.qkv(x)))


class _ToyMLP(torch.nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = SVDQuantBypassLinear(torch.nn.Linear(dim, hidden, bias=False))
        self.fc2 = torch.nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.nn.functional.silu(self.fc1(x)))


class _ToyBlock(torch.nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(dim)
        self.attn = _ToyAttn(dim)
        self.norm2 = torch.nn.LayerNorm(dim)
        self.mlp = _ToyMLP(dim, hidden)
        self.gate = torch.nn.Parameter(torch.ones(dim) * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x)) * self.gate
        x = x + self.mlp(self.norm2(x))
        return x


class _ToyModel(torch.nn.Module):
    def __init__(self, n_blocks: int = 3, dim: int = 64, hidden: int = 192) -> None:
        super().__init__()
        self.in_proj = torch.nn.Linear(dim, dim, bias=False)
        self.blocks = torch.nn.ModuleList([_ToyBlock(dim, hidden) for _ in range(n_blocks)])
        self.out_norm = torch.nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)


def test_subblock_and_linear_group_partition_and_streaming_parity() -> None:
    torch.manual_seed(42)
    base_model = _ToyModel(n_blocks=3, dim=64, hidden=256).eval()
    x = torch.randn(2, 8, 64)
    with torch.no_grad():
        ref_out = base_model(x)

    parts_sub = partition_block_submodules(base_model.blocks[0], StreamingGranularity.SUBBLOCK)
    assert len(parts_sub) >= 2
    parts_lg = partition_block_submodules(base_model.blocks[0], StreamingGranularity.LINEAR_GROUP, linear_group_size=2)
    assert len(parts_lg) >= 3

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    x_dev = x.to(device)
    ref_dev = ref_out.to(device)

    slot_by_mode: dict[str, int] = {}
    block_out_dev: torch.Tensor | None = None
    for gran in (StreamingGranularity.BLOCK, StreamingGranularity.SUBBLOCK, StreamingGranularity.LINEAR_GROUP):
        m = _ToyModel(n_blocks=3, dim=64, hidden=256).eval()
        m.load_state_dict(base_model.state_dict())
        streamer = FixedSlotBlockStreamer(
            m,
            keep_gpu_blocks=0,
            device=device,
            pin_host=False,
            granularity=gran,
            linear_group_size=2,
        )
        try:
            with torch.no_grad():
                out = m(x_dev)
            cpu_diff = float((out - ref_dev).abs().max().item())
            assert cpu_diff < 1e-4, f"gran={gran} cpu_diff={cpu_diff}"
            if block_out_dev is None:
                block_out_dev = out.detach().clone()
            else:
                same_dev_diff = float((out - block_out_dev).abs().max().item())
                assert same_dev_diff == 0.0, f"gran={gran} same_dev_diff={same_dev_diff}"
            summary = streamer.memory_summary
            slot_by_mode[gran.value] = summary["slot_bytes"]
            if gran != StreamingGranularity.BLOCK:
                assert summary["slot_bytes"] < summary["max_block_bytes"]
                assert summary["slot_savings_bytes"] > 0
        finally:
            streamer.close()
        assert m.blocks[0].attn.qkv.weight.device.type == "cpu"
        assert m.blocks[0].gate.device.type == "cpu"

    assert slot_by_mode["linear_group"] <= slot_by_mode["subblock"] < slot_by_mode["block"]


def test_residency_planner_three_tier_and_overflow_error() -> None:
    gib = 1024**3
    units = [
        WeightUnitSpec("blk0", int(3.0 * gib), priority=10),
        WeightUnitSpec("blk1", int(3.0 * gib), priority=9),
        WeightUnitSpec("blk2", int(6.0 * gib), priority=5),
        WeightUnitSpec("blk3", int(6.0 * gib), priority=1),
    ]
    plan = plan_weight_residency(
        units,
        ResidencyBudget(vram_budget_gib=6.0, host_ram_budget_gib=8.0),
    )
    assert plan.assignments["blk0"] == ResidencyTier.GPU_RESIDENT
    assert plan.assignments["blk1"] == ResidencyTier.GPU_RESIDENT
    assert plan.assignments["blk2"] == ResidencyTier.HOST_POOL
    assert plan.assignments["blk3"] == ResidencyTier.FILE_BACKED
    assert plan.gpu_bytes == int(6.0 * gib)
    assert plan.host_pool_bytes == int(6.0 * gib)
    assert plan.file_backed_bytes == int(6.0 * gib)

    with pytest.raises(MemoryError):
        plan_weight_residency(
            [WeightUnitSpec("pinned_only", int(4.0 * gib), file_backed_available=False)],
            ResidencyBudget(vram_budget_gib=1.0, host_ram_budget_gib=1.0),
        )


def test_file_backed_weight_reader_shards_and_backends(tmp_path: Path) -> None:
    s1 = tmp_path / "model-00001-of-00002.safetensors"
    s2 = tmp_path / "model-00002-of-00002.safetensors"
    t_a = torch.randn(32, 64, dtype=torch.bfloat16)
    t_b = torch.randint(0, 255, (16, 48), dtype=torch.uint8)
    t_c = torch.randn(64, dtype=torch.float32)
    save_file({"blk.0.weight": t_a, "blk.0.scale": t_b}, str(s1), metadata={"role": "shard1"})
    save_file({"blk.1.norm": t_c}, str(s2), metadata={"role": "shard2"})
    idx_path = tmp_path / "model.safetensors.index.json"
    idx_path.write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1},
                "weight_map": {
                    "blk.0.weight": s1.name,
                    "blk.0.scale": s1.name,
                    "blk.1.norm": s2.name,
                },
            }
        ),
        encoding="utf-8",
    )

    idx = SafetensorsShardIndex(tmp_path)
    assert set(idx.keys()) == {"blk.0.weight", "blk.0.scale", "blk.1.norm"}
    assert idx.shard_metadata[s1.resolve()]["role"] == "shard1"
    assert idx.total_bytes() == (
        t_a.numel() * t_a.element_size() + t_b.numel() * t_b.element_size() + t_c.numel() * t_c.element_size()
    )

    ref_all = {**load_file(str(s1)), **load_file(str(s2))}
    for backend in (WeightReaderBackend.PREAD, WeightReaderBackend.MMAP):
        with FileBackedWeightReader(idx_path, backend=backend, drop_page_cache=True) as reader:
            sub = reader.load_tensors_by_prefix("blk.0.")
            assert set(sub.keys()) == {"blk.0.weight", "blk.0.scale"}
            assert torch.equal(sub["blk.0.weight"], ref_all["blk.0.weight"])
            assert torch.equal(sub["blk.0.scale"], ref_all["blk.0.scale"])
            assert torch.equal(reader.read_tensor("blk.1.norm"), ref_all["blk.1.norm"])

    with pytest.raises(NotImplementedError):
        FileBackedWeightReader(idx_path, backend=WeightReaderBackend.O_DIRECT, allow_fallback=False)

    with FileBackedWeightReader(idx_path, backend=WeightReaderBackend.O_DIRECT, allow_fallback=True) as fb:
        assert fb.backend == WeightReaderBackend.PREAD
        assert torch.equal(fb.read_tensor("blk.0.weight"), ref_all["blk.0.weight"])


def test_bounded_host_staging_pool_lru_cap() -> None:
    pool = BoundedHostStagingPool(max_bytes=512)
    t1 = torch.zeros(64, dtype=torch.float32)  # 256 B
    t2 = torch.ones(64, dtype=torch.float32)   # 256 B
    t3 = torch.full((64,), 2.0, dtype=torch.float32)  # 256 B
    too_big = torch.zeros(256, dtype=torch.float32)  # 1024 B

    assert not pool.put("oversize", too_big)
    assert pool.put("k1", t1)
    assert pool.put("k2", t2)
    assert pool.get("k1") is not None  # k2 becomes LRU
    assert pool.put("k3", t3)
    assert pool.get("k2") is None
    assert pool.get("k1") is not None
    assert pool.get("k3") is not None
    st = pool.stats()
    assert st["current_bytes"] <= 512
    assert st["evictions"] >= 1


def test_wan22_dual_expert_lazy_single_host_expert_eviction() -> None:
    hi_loads = 0
    lo_loads = 0

    def load_hi() -> torch.nn.Module:
        nonlocal hi_loads
        hi_loads += 1
        return torch.nn.Linear(128, 128)  # ~66 KiB

    def load_lo() -> torch.nn.Module:
        nonlocal lo_loads
        lo_loads += 1
        return torch.nn.Linear(128, 128)

    # Set host_ram_budget_gb tiny so combined > 0.85 * budget -> strict single-expert Host RAM residency
    adapter = Wan22DualExpertAdapter(
        config=Wan22DualExpertConfig(
            vram_budget_gb=16.0,
            host_ram_budget_gb=1e-5,
            dual_expert_co_resident=False,
        ),
        device="cpu",
        pin_host=False,
        high_noise_loader=load_hi,
        low_noise_loader=load_lo,
        expert_estimated_bytes={"high": 65536, "low": 65536},
    )
    x = torch.randn(2, 128)
    with adapter:
        _ = adapter.forward(950.0, x)
        assert adapter.stats["materialized_host_experts"] == 1
        assert adapter.experts["high"] is not None
        assert adapter.experts["low"] is None

        _ = adapter.forward(500.0, x)
        assert adapter.stats["materialized_host_experts"] == 1
        assert adapter.experts["high"] is None
        assert adapter.experts["low"] is not None

        _ = adapter.forward(920.0, x)
        assert adapter.stats["materialized_host_experts"] == 1
        assert adapter.experts["high"] is not None
        assert adapter.experts["low"] is None
        assert hi_loads == 2
        assert lo_loads == 1
        assert adapter.stats["host_evictions"] >= 2
        assert adapter.stats["host_reloads"] >= 3


def test_mxfp8_and_nvfp4a8_experimental_precision_vs_w4a4() -> None:
    torch.manual_seed(7)
    x = torch.randn(4, 70, dtype=torch.bfloat16)
    x[1, 3] = 25.0  # outlier channel
    x[3, :32] = 0.0  # exact zero block stability check
    qx, sc_x, orig_k = quantize_mxfp8_e4m3(x)
    assert orig_k == 70
    assert qx.shape[-1] == 96
    x_rec = dequantize_mxfp8_e4m3(qx, sc_x, orig_k, dtype=torch.bfloat16)
    assert x_rec.shape == x.shape
    assert torch.all(x_rec[3, :32] == 0.0)
    cos_rt = float(torch.nn.functional.cosine_similarity(x.float().reshape(1, -1), x_rec.float().reshape(1, -1)).item())
    assert cos_rt > 0.998

    assert isinstance(supports_blackwell_nvfp4a8("cpu"), bool)

    lin = torch.nn.Linear(128, 64, bias=True, dtype=torch.bfloat16)
    torch.nn.init.normal_(lin.weight, std=0.04)
    act = torch.randn(8, 128, dtype=torch.bfloat16)
    act[:, 16:20] *= 14.0  # heavy-tail activation spikes where FP4 act clips/degrades more than MXFP8
    with torch.no_grad():
        ref = lin(act).float()

    mod_a4 = BlackwellNVFP4Linear.from_linear(lin, device="cpu", activation_format="nvfp4")
    mod_a8 = BlackwellNVFP4Linear.from_linear(
        lin,
        device="cpu",
        policy=QuantizationPolicy(weight_format="nvfp4", activation_format="mxfp8", accumulation_dtype="fp32"),
    )
    mod_a16 = BlackwellNVFP4Linear.from_linear(lin, device="cpu", activation_format="bf16")

    # Zero duplicate persistent FP8 weight buffers stored inside BlackwellNVFP4Linear
    assert set(mod_a8._buffers.keys()) == {"qdata", "block_scale", "tensor_scale"}

    with torch.no_grad():
        out_a4 = mod_a4(act).float()
        out_a8 = mod_a8(act).float()
        out_a16 = mod_a16(act).float()
        direct_a8 = nvfp4a8_linear(
            act,
            None,
            mod_a8._parameters.get("bias"),
            qdata=mod_a8._buffers["qdata"],
            block_scale=mod_a8._buffers["block_scale"],
            tensor_scale=mod_a8._buffers["tensor_scale"],
        ).float()

    assert torch.allclose(out_a8, direct_a8, atol=1e-5, rtol=1e-4)
    from orbit_x2v.kernels_nvfp4 import dequantize_nvfp4_e2m1_fallback, quantize_nvfp4_e2m1_fallback

    qa, bsa, tsa = quantize_nvfp4_e2m1_fallback(act)
    act_fp4 = dequantize_nvfp4_e2m1_fallback(qa, bsa, tsa, dtype=torch.bfloat16)
    out_sim_a4 = mod_a16(act_fp4).float()
    rel_l2_sim_a4 = float((torch.linalg.norm(out_sim_a4 - ref) / torch.linalg.norm(ref)).item())
    rel_l2_a8 = float((torch.linalg.norm(out_a8 - ref) / torch.linalg.norm(ref)).item())
    rel_l2_a16 = float((torch.linalg.norm(out_a16 - ref) / torch.linalg.norm(ref)).item())
    assert rel_l2_a8 < 0.15
    assert abs(rel_l2_a8 - rel_l2_a16) < 0.02
    assert rel_l2_a8 < rel_l2_sim_a4
    assert out_a4.shape == ref.shape

    parent = torch.nn.Sequential(torch.nn.Linear(128, 64))
    n_conv = convert_linear_modules_to_nvfp4(parent, device="cpu", activation_format="mxfp8")
    assert n_conv == 1
    assert isinstance(parent[0], BlackwellNVFP4Linear)
    assert parent[0].activation_format == "mxfp8"


def test_bounded_conditioning_cache_keys_isolation_and_runner_hit(tmp_path: Path) -> None:
    f1 = tmp_path / "ref1.png"
    f1.write_bytes(b"img_v1")
    fp1 = fingerprint_file(f1)
    k1 = build_conditioning_cache_key(
        encoder_identity="qwen3vl_32b",
        prompt="hello",
        ref_media_fingerprints=[fp1],
        conditioning_cfg={"width": 1024, "height": 576},
    )
    f1.write_bytes(b"img_v2_modified")
    fp2 = fingerprint_file(f1)
    k2 = build_conditioning_cache_key(
        encoder_identity="qwen3vl_32b",
        prompt="hello",
        ref_media_fingerprints=[fp2],
        conditioning_cfg={"width": 1024, "height": 576},
    )
    k3 = build_conditioning_cache_key(
        encoder_identity="qwen3vl_32b",
        prompt="hello world",
        ref_media_fingerprints=[fp2],
        conditioning_cfg={"width": 1024, "height": 576},
    )
    assert k1 != k2
    assert k2 != k3

    cache = BoundedConditioningCache(max_bytes=4096, max_entries=2)
    payload_a = ([[torch.ones(1, 4, 32), {"minimax_token_tags": torch.tensor([1, 2])}]], None)
    assert cache.put("a", payload_a)
    got_a = cache.get("a")
    assert got_a is not None
    got_a[0][0][0].zero_()
    got_a2 = cache.get("a")
    assert float(got_a2[0][0][0].sum().item()) == 128.0  # mutation-isolated

    assert cache.put("b", (torch.ones(128, dtype=torch.float32), None))
    assert cache.put("c", (torch.ones(128, dtype=torch.float32), None))
    assert cache.get("a") is None  # LRU evicted under max_entries=2
    assert not cache.put("too_big", torch.ones(4096, dtype=torch.float32))

    # Concurrent read/write stress check
    def _worker(idx: int) -> bool:
        key = f"w{idx % 3}"
        cache.put(key, [[torch.full((1, 16), float(idx)), {"k": idx}]])
        _ = cache.get(key)
        return True

    with ThreadPoolExecutor(max_workers=4) as ex:
        assert all(ex.map(_worker, range(24)))

    # End-to-end cache hit verification with MiniMaxH3Runner Stage-1 stub
    from orbit_x2v.dense.runner import MiniMaxH3Runner

    comfy_dir = tmp_path / "ComfyUI"
    (comfy_dir / "comfy_extras").mkdir(parents=True)
    models_dir = tmp_path / "models"
    (models_dir / "diffusion_models").mkdir(parents=True)
    unet_file = models_dir / "diffusion_models" / "dummy.safetensors"
    save_file({"w": torch.zeros(4, 4)}, str(unet_file))

    runner = MiniMaxH3Runner(
        comfyui_root=comfy_dir,
        models_dir=models_dir,
        vram_budget_gb=16.0,
        device="cpu",
        conditioning_cache_max_mb=64.0,
    )
    runner._bootstrapped = True

    encode_calls = 0

    class _FakeClip:
        def tokenize(self, prompt: str, **_kw):
            return {"p": prompt}

        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.ones((1, 4, 8)), {"prompt": tokens["p"]}]]

    class _FakeNestedTensor(tuple):
        @classmethod
        def __new__(cls, target_cls, elems):
            return tuple.__new__(target_cls, elems)

    def _empty_av_latent(w: int, h: int, length: int):
        return {"samples": _FakeNestedTensor((torch.zeros(1, 24, 2, h // 16, w // 16), torch.zeros(1, 32, 2, 4)))}, length

    class _FakeI2V:
        @classmethod
        def execute(cls, clip, vae, prompt, width, height, length, first_frame=None, last_frame=None):
            nonlocal encode_calls
            encode_calls += 1
            cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
            lat, _ = _empty_av_latent(width, height, length)
            return cond, lat

    import sys

    fake_nodes_mm = types.SimpleNamespace(
        MiniMaxH3ImageToVideo=_FakeI2V,
        MiniMaxH3ReferenceToVideo=_FakeI2V,
        _empty_av_latent=_empty_av_latent,
    )
    fake_nodes_aud = types.SimpleNamespace(
        vae_decode_audio=lambda _v, _lat: {"waveform": torch.zeros(1, 2, 320), "sample_rate": 32000}
    )
    fake_nodes = types.SimpleNamespace(
        VAEDecode=lambda: types.SimpleNamespace(decode=lambda _v, _lat: [torch.zeros(5, 32, 32, 3)])
    )
    fake_fp = types.SimpleNamespace(get_full_path=lambda *_a, **_kw: None)
    fake_comfy_cli = types.SimpleNamespace(args=types.SimpleNamespace(reserve_vram=0.0))
    fake_comfy_mm = types.SimpleNamespace(
        EXTRA_RESERVED_VRAM=0,
        soft_empty_cache=lambda: None,
        unload_all_models=lambda: None,
    )
    fake_comfy = types.SimpleNamespace(cli_args=fake_comfy_cli, model_management=fake_comfy_mm)

    monkey = pytest.MonkeyPatch()
    monkey.setitem(sys.modules, "comfy", fake_comfy)
    monkey.setitem(sys.modules, "comfy.cli_args", fake_comfy_cli)
    monkey.setitem(sys.modules, "comfy.model_management", fake_comfy_mm)
    monkey.setitem(sys.modules, "comfy_extras", types.SimpleNamespace(nodes_minimax_h3=fake_nodes_mm, nodes_audio=fake_nodes_aud))
    monkey.setitem(sys.modules, "comfy_extras.nodes_minimax_h3", fake_nodes_mm)
    monkey.setitem(sys.modules, "comfy_extras.nodes_audio", fake_nodes_aud)
    monkey.setitem(sys.modules, "nodes", fake_nodes)
    monkey.setitem(sys.modules, "folder_paths", fake_fp)
    monkey.setattr("orbit_x2v.dense.runner._mux_mp4", lambda *_a, **_kw: None)
    monkey.setattr(runner, "_clear_vram", lambda **_kw: None)
    monkey.setattr(runner, "_get_clip", lambda *_a, **_kw: _FakeClip())
    monkey.setattr(runner, "_get_std_video_vae", lambda *_a, **_kw: object())
    monkey.setattr(runner, "_get_decode_video_vae", lambda *_a, **_kw: object())
    monkey.setattr(runner, "_get_audio_vae", lambda *_a, **_kw: object())
    monkey.setattr(
        runner,
        "_run_dit_stage",
        lambda **_kw: ({"samples": "ok"}, None, 4, 0, 4, 1.0, 2.0),
    )
    try:
        res1 = runner.generate(unet_path=unet_file, prompt="test prompt", output_mp4=tmp_path / "o1.mp4", width=64, height=64, length=5, steps=4, seed=1)
        res2 = runner.generate(unet_path=unet_file, prompt="test prompt", output_mp4=tmp_path / "o2.mp4", width=64, height=64, length=5, steps=4, seed=2)
        assert not res1.conditioning_cache_hit
        assert res2.conditioning_cache_hit
        assert encode_calls == 1
    finally:
        monkey.undo()

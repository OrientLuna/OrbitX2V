"""Regression tests for v0.4.4 / v0.5.0-foundation architecture refactoring and family plugins."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from orbit_x2v.dense.block_protocol import (
    DualStreamBlockAdapter,
    MiniMaxH3BlockAdapter,
    SingleStreamBlockAdapter,
    find_block_containers,
    resolve_block_sequence_adapter,
)
from orbit_x2v.dense.step_cache import DenseStepCache
from orbit_x2v.dense.streaming import FixedSlotBlockStreamer, install_sequence_chunked_mlp
from orbit_x2v.plugins.discovery import discover_external_plugins
from orbit_x2v.plugins.model_registry import (
    CheckpointSignature,
    ModelFamilyPlugin,
    detect_model_family,
    get_builtin_workload_spec,
)


class _DummyMLP(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _DummyDualBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.img_mlp = _DummyMLP(dim)
        self.txt_mlp = _DummyMLP(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.img_mlp(x) + 0.5 * self.txt_mlp(x)


class _DummySingleBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.mlp = _DummyMLP(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class _DummyDualStreamDiT(nn.Module):
    def __init__(self, n_double: int = 3, n_single: int = 2, dim: int = 16) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, dim)
        self.double_blocks = nn.ModuleList([_DummyDualBlock(dim) for _ in range(n_double)])
        self.single_blocks = nn.ModuleList([_DummySingleBlock(dim) for _ in range(n_single)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.double_blocks:
            h = h + blk(h)
        for blk in self.single_blocks:
            h = h + blk(h)
        return h


class _DummyTransformerBlocksDiT(nn.Module):
    def __init__(self, n_blocks: int = 4, dim: int = 16) -> None:
        super().__init__()
        self.transformer_blocks = nn.ModuleList([_DummySingleBlock(dim) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.transformer_blocks:
            h = h + blk(h)
        return h


def test_block_sequence_protocol_adapters() -> None:
    h3_like = SimpleNamespace(blocks=[object(), object()], _run_blocks=lambda *a, **kw: None)
    a_h3 = resolve_block_sequence_adapter(h3_like)
    assert isinstance(a_h3, MiniMaxH3BlockAdapter)
    assert a_h3.uses_run_blocks_hook is True
    assert a_h3.block_count() == 2

    dual = _DummyDualStreamDiT(n_double=2, n_single=3)
    a_dual = resolve_block_sequence_adapter(dual)
    assert isinstance(a_dual, DualStreamBlockAdapter)
    assert a_dual.uses_run_blocks_hook is False
    assert a_dual.child_container_attrs() == {"double_blocks", "single_blocks"}
    assert a_dual.block_count() == 5

    single = _DummyTransformerBlocksDiT(n_blocks=4)
    a_single = resolve_block_sequence_adapter(single)
    assert isinstance(a_single, SingleStreamBlockAdapter)
    assert a_single.uses_run_blocks_hook is False
    assert a_single.container_attrs == ("transformer_blocks",)
    assert a_single.block_count() == 4
    attrs, flat = find_block_containers(dual)
    assert attrs == ("double_blocks", "single_blocks")
    assert len(flat) == 5


def test_generic_hook_streamer_dual_stream_and_chunked_mlp() -> None:
    torch.manual_seed(7)
    model = _DummyDualStreamDiT(n_double=2, n_single=2, dim=16).eval()
    x = torch.randn(2, 6, 16)
    with torch.no_grad():
        baseline = model(x)

    wrapped = install_sequence_chunked_mlp(model, chunk_size=2)
    assert wrapped == 6  # 2 * (img_mlp + txt_mlp) + 2 * mlp

    streamer = FixedSlotBlockStreamer(model, keep_gpu_blocks=1, device="cpu")
    try:
        assert streamer.n_blocks == 4
        assert len(streamer._generic_hook_handles) == 6  # 3 offloaded blocks * 2 hooks
        with torch.no_grad():
            streamed_out = model(x)
        torch.testing.assert_close(streamed_out, baseline, rtol=1e-4, atol=1e-4)
    finally:
        streamer.close()
    assert streamer._generic_hook_handles == []


def test_dense_step_cache_step_forward_and_weight_invalidation() -> None:
    torch.manual_seed(11)
    model = _DummyTransformerBlocksDiT(n_blocks=3, dim=8).eval()
    cache = DenseStepCache(model, thresh=0.5, warmup_steps=1, tail_steps=0)
    assert cache.install() is cache  # generic SingleStream without _run_blocks uses step_forward()
    assert cache._orig_run_blocks is None

    tail_calls = 0

    def _run_b0(h: torch.Tensor) -> torch.Tensor:
        return model.transformer_blocks[0](h)

    def _run_tail(h: torch.Tensor) -> torch.Tensor:
        nonlocal tail_calls
        tail_calls += 1
        for blk in model.transformer_blocks[1:]:
            h = h + blk(h)
        return h

    x = torch.randn(1, 4, 8)
    with torch.no_grad():
        out0 = cache.step_forward(x, _run_b0, _run_tail, transformer_options={"total_steps": 5})
        assert tail_calls == 1
        out1 = cache.step_forward(x, _run_b0, _run_tail, transformer_options={"total_steps": 5})
        assert tail_calls == 1
        assert cache.stats.steps_cached == 1
        assert out1.shape == out0.shape

        # Mutating a tail weight must invalidate cached residuals automatically.
        model.transformer_blocks[1].mlp.proj.weight.add_(1.0)
        cache.step_forward(x, _run_b0, _run_tail, transformer_options={"total_steps": 5})
        assert tail_calls == 2


def test_asymmetric_quantized_params_packed_in_streaming(monkeypatch) -> None:
    import importlib.util
    import sys
    import types

    if importlib.util.find_spec("comfy_kitchen") is None:
        fake_ck = types.ModuleType("comfy_kitchen")
        fake_ck_t = types.ModuleType("comfy_kitchen.tensor")
        fake_ck_b = types.ModuleType("comfy_kitchen.tensor.base")

        class _StubQT:
            def __init__(self, qdata, layout_cls, params):
                self._qdata = qdata
                self._layout_cls = layout_cls
                self._params = params

        fake_ck_b.QuantizedTensor = _StubQT  # type: ignore[attr-defined]
        fake_ck_t.base = fake_ck_b  # type: ignore[attr-defined]
        fake_ck.tensor = fake_ck_t  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "comfy_kitchen", fake_ck)
        monkeypatch.setitem(sys.modules, "comfy_kitchen.tensor", fake_ck_t)
        monkeypatch.setitem(sys.modules, "comfy_kitchen.tensor.base", fake_ck_b)

    @dataclass
    class _AsymParams:
        scale: torch.Tensor
        zero_point: torch.Tensor
        orig_dtype: torch.dtype = torch.bfloat16
        orig_shape: tuple[int, ...] = (4, 4)

    class _FakeQTensor:
        def __init__(self) -> None:
            self._qdata = torch.randint(0, 16, (4, 4), dtype=torch.uint8)
            self._layout_cls = "TensorCoreFP8Layout"
            self._params = _AsymParams(
                scale=torch.ones(4, dtype=torch.float32),
                zero_point=torch.full((4,), 7, dtype=torch.int8),
            )

    class _OneBlockDM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk._buffers["w_asym"] = _FakeQTensor()  # type: ignore[assignment]
            self.blocks = nn.ModuleList([blk])

        def _run_blocks(self, x: torch.Tensor) -> torch.Tensor:
            return x

    dm = _OneBlockDM()
    streamer = FixedSlotBlockStreamer(dm, keep_gpu_blocks=0, device="cpu")
    try:
        nb = streamer.block_nbytes[0]
        streamer.slot_arenas[0][:nb].copy_(streamer.host_packed[0])
        slot0_bindings = streamer.slot_bindings[0][0]
        bound_qt = next(obj for (_sub, _slot, name, obj) in slot0_bindings if name == "w_asym")
        assert hasattr(bound_qt._params, "zero_point")
        assert hasattr(bound_qt._params, "scale")
        assert torch.equal(bound_qt._params.scale.cpu(), torch.ones(4, dtype=torch.float32))
        assert torch.equal(bound_qt._params.zero_point.cpu(), torch.full((4,), 7, dtype=torch.int8))
    finally:
        streamer.close()


def test_entry_points_discovery_and_fault_isolation(monkeypatch) -> None:
    from orbit_x2v.plugins import model_registry

    class _PluginExt(ModelFamilyPlugin):
        family_id = "_test_ext_v044_family"
        display_name = "Test Ext"
        priority = 99

        def match_signature(self, sig: CheckpointSignature) -> float:
            return 0.0

        def detect_subvariant(self, sig: CheckpointSignature) -> str:
            return "test_ext"

        def build_workload_spec(self, sig: CheckpointSignature, *, width: int = 1024, height: int = 576, num_frames: int = 81):
            return SimpleNamespace(family_id=self.family_id, variant="test_ext")

    class _GoodEP:
        name = "good_family"

        def load(self):
            return _PluginExt

    class _BadEP:
        name = "broken_family"

        def load(self):
            raise RuntimeError("boom during plugin import")

    class _FakeEPs:
        def select(self, *, group: str):
            if group == "orbit_x2v.model_families":
                return [_GoodEP(), _BadEP()]
            return []

    monkeypatch.delenv("ORBIT_X2V_DISABLE_ENTRY_POINTS", raising=False)
    try:
        with patch("orbit_x2v.plugins.discovery.importlib.metadata.entry_points", return_value=_FakeEPs()):
            report = discover_external_plugins(force=True, groups=["model_families"])
        assert ("orbit_x2v.model_families", "good_family") in report.loaded
        assert len(report.errors) == 1 and report.errors[0][1] == "broken_family"
        assert "_test_ext_v044_family" in model_registry._MODEL_FAMILIES
    finally:
        model_registry._MODEL_FAMILIES.pop("_test_ext_v044_family", None)

    monkeypatch.setenv("ORBIT_X2V_DISABLE_ENTRY_POINTS", "1")
    disabled_report = discover_external_plugins(force=True)
    assert disabled_report.disabled is True


def test_hunyuan_and_ltx2_family_plugins_and_workloads() -> None:
    hy_sig = CheckpointSignature(
        keys=frozenset(
            {
                "double_blocks.0.img_mlp.fc1.weight",
                "single_blocks.0.linear1.weight",
                "cond_type_embedding.weight",
                "txt_in.t_embedder.mlp.0.weight",
            }
        ),
        shapes={},
        dtypes={},
        metadata={},
        total_bytes=int(8.0 * (1024**3)),
        num_blocks=54,
        quant_formats=("fp8",),
        has_svdquant_bypass=False,
        has_heterogeneous_blocks=False,
    )
    hy_fam, hy_conf = detect_model_family(hy_sig)
    assert hy_fam.family_id == "hunyuan_video_dense"
    assert hy_conf >= 0.9
    assert hy_fam.detect_subvariant(hy_sig) == "hunyuan_15_8b_fp8"
    assert get_builtin_workload_spec("hunyuan_video_15_8b").family_id == "hunyuan_video_dense"
    assert get_builtin_workload_spec("hunyuan_video_15_1080p_sr").video_vae_size_gib > 0

    ltx_sig = CheckpointSignature(
        keys=frozenset(
            {
                "transformer_blocks.0.attn1.to_q.weight",
                "transformer_blocks.0.audio_to_video_attn.to_q.weight",
                "audio_patchify_proj.weight",
            }
        ),
        shapes={},
        dtypes={},
        metadata={},
        total_bytes=int(20.0 * (1024**3)),
        num_blocks=48,
        quant_formats=("int8_convrot",),
        has_svdquant_bypass=False,
        has_heterogeneous_blocks=False,
    )
    ltx_fam, ltx_conf = detect_model_family(ltx_sig)
    assert ltx_fam.family_id == "ltx2_av_dit"
    assert ltx_conf >= 0.9
    assert ltx_fam.detect_subvariant(ltx_sig) == "ltx25_22b_int8_convrot"
    assert get_builtin_workload_spec("ltx25_22b_int8").audio_vae_size_gib > 0


def test_flux_rejected_by_hunyuan_and_1080p_sr_and_ltx_variants() -> None:
    flux_sig = CheckpointSignature(
        keys=frozenset(
            {
                "double_blocks.0.img_attn.qkv.weight",
                "single_blocks.0.linear1.weight",
                "img_in.weight",
                "txt_in.weight",
                "vector_in.in_layer.weight",
                "final_layer.linear.weight",
            }
        ),
        shapes={},
        dtypes={},
        metadata={},
        total_bytes=int(11.9 * (1024**3)),
        num_blocks=57,
        quant_formats=("fp8",),
        has_svdquant_bypass=False,
        has_heterogeneous_blocks=False,
    )
    flux_fam, _ = detect_model_family(flux_sig)
    assert flux_fam.family_id != "hunyuan_video_dense"

    hy_sr_sig = CheckpointSignature(
        keys=frozenset(
            {
                "double_blocks.0.img_mlp.fc1.weight",
                "single_blocks.0.linear1.weight",
                "cond_type_embedding.weight",
                "img_in.proj.weight",
            }
        ),
        shapes={"img_in.proj.weight": (2048, 98, 1, 2, 2)},
        dtypes={},
        metadata={},
        total_bytes=int(7.8 * (1024**3)),
        num_blocks=54,
        quant_formats=("fp8",),
        has_svdquant_bypass=False,
        has_heterogeneous_blocks=False,
    )
    sr_fam, _ = detect_model_family(hy_sr_sig)
    assert sr_fam.family_id == "hunyuan_video_dense"
    assert sr_fam.detect_subvariant(hy_sr_sig) == "hunyuan_15_1080p_sr_fp8"

    for qfmt, expected in (("fp8", "ltx25_22b_fp8"), ("w4a8", "ltx25_22b_w4a8")):
        ltx_v = CheckpointSignature(
            keys=frozenset({"transformer_blocks.0.attn1.to_q.weight", "audio_patchify_proj.weight"}),
            shapes={},
            dtypes={},
            metadata={},
            total_bytes=int(18.0 * (1024**3)),
            num_blocks=48,
            quant_formats=(qfmt,),
            has_svdquant_bypass=False,
            has_heterogeneous_blocks=False,
        )
        fam, _ = detect_model_family(ltx_v)
        assert fam.detect_subvariant(ltx_v) == expected


def test_ltx2_audio_ff_chunked_and_non_h3_run_blocks_safety() -> None:
    class _LtxAVBlk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ff = _DummyMLP(8)
            self.audio_ff = _DummyMLP(8)

    class _GenericWithTwoArgRunBlocks(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([_LtxAVBlk(), _LtxAVBlk()])

        def _run_blocks(self, vx: torch.Tensor, ax: torch.Tensor):
            for blk in self.transformer_blocks:
                vx = vx + blk.ff(vx)
                ax = ax + blk.audio_ff(ax)
            return vx, ax

    dm = _GenericWithTwoArgRunBlocks().eval()
    adapter = resolve_block_sequence_adapter(dm)
    assert isinstance(adapter, SingleStreamBlockAdapter)
    assert adapter.uses_run_blocks_hook is False  # Never mis-hook non-H3 2-arg _run_blocks

    wrapped = install_sequence_chunked_mlp(dm, chunk_size=2)
    assert wrapped == 4  # both `ff` and `audio_ff` across 2 blocks
    streamer = FixedSlotBlockStreamer(dm, keep_gpu_blocks=1, device="cpu")
    try:
        vx = torch.randn(1, 5, 8)
        ax = torch.randn(1, 5, 8)
        out_v, out_a = dm._run_blocks(vx, ax)
        assert out_v.shape == vx.shape and out_a.shape == ax.shape
    finally:
        streamer.close()


def test_wan22_single_hooks_and_dual_stream_exact_block_bytes() -> None:
    from orbit_x2v.adapters.wan22 import Wan22DualExpertAdapter, Wan22DualExpertConfig
    from orbit_x2v.dense.runner import resolve_keep_gpu_blocks
    from orbit_x2v.dense.streaming import measure_model_block_bytes

    class _Exp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_DummySingleBlock(8) for _ in range(4)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for b in self.blocks:
                x = x + b(x)
            return x

    e_hi, e_lo = _Exp(), _Exp()
    with Wan22DualExpertAdapter(
        e_hi, e_lo, Wan22DualExpertConfig(vram_budget_gb=8.0, keep_gpu_blocks=1), device="cpu", pin_host=False
    ) as wan:
        y = wan(950, torch.ones(1, 3, 8))
        assert y.shape == (1, 3, 8)
        # Only FixedSlotBlockStreamer's generic hooks on blocks[1:4] (3*2 = 6 handles), zero duplicate adapter hooks
        assert sum(len(blk._forward_pre_hooks) for blk in e_hi.blocks) == 3
        assert sum(len(blk._forward_hooks) for blk in e_hi.blocks) == 3

    # Dual-stream skewed blocks (large double_blocks followed by smaller single_blocks)
    class _HeavyDouble(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1024, 1024, dtype=torch.float32))  # 4 MiB each

    class _LightSingle(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(256, 256, dtype=torch.float32))  # 0.25 MiB each

    class _DualSkewDM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.double_blocks = nn.ModuleList([_HeavyDouble() for _ in range(4)])
            self.single_blocks = nn.ModuleList([_LightSingle() for _ in range(8)])

    skew_dm = _DualSkewDM()
    fixed_b, blk_b = measure_model_block_bytes(skew_dm)
    assert fixed_b == 0 and len(blk_b) == 12
    assert blk_b[0] == 4 * 1024 * 1024 and blk_b[-1] == 256 * 256 * 4
    # Exact solver refuses to overestimate capacity when early double_blocks + 2 arenas exceed budget
    k_exact = resolve_keep_gpu_blocks(
        1.0, 12, None, runtime_paradigm="discrete_offload", block_bytes=blk_b, fixed_bytes=fixed_b
    )
    assert k_exact == 0


def test_convrot_runtime_validation_and_atomic_lora_epoch(monkeypatch) -> None:
    import json
    import sys
    import types
    import pytest as _pytest
    from orbit_x2v.dense.loader import SVDQuantBypassLinear, apply_lora_to_svdquant_model, validate_h3_checkpoint_runtime

    fake_comfy = types.ModuleType("comfy")
    fake_qops = types.ModuleType("comfy.quant_ops")
    fake_qops.QUANT_ALGOS = {}
    fake_qops._CK_AVAILABLE = False
    fake_qops.TensorWiseINT8Layout = object  # stub present even without comfy_kitchen
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.quant_ops", fake_qops)

    # _quantization_metadata with int8_tensorwise MUST fail cleanly even without .comfy_quant tensor keys
    with _pytest.raises(RuntimeError, match="int8_convrot"):
        validate_h3_checkpoint_runtime(
            {"model.weight": torch.zeros((4, 4), dtype=torch.int8)},
            {"_quantization_metadata": json.dumps({"layers": {"l0": {"format": "int8_tensorwise"}}})},
            "ltx_convrot.safetensors",
        )

    # asym_w4a8_int8 I8 weights with .comfy_quant JSON {"format": "asym_w4a8_int8"} must NOT false-positive
    w4_tag = torch.tensor(list(b'{"format":"asym_w4a8_int8"}'), dtype=torch.uint8)
    validate_h3_checkpoint_runtime(
        {"blk.weight": torch.zeros((4, 4), dtype=torch.int8), "blk.comfy_quant": w4_tag},
        {},
        "w4a8_model.safetensors",
    )

    # Atomic LoRA shape pre-validation: mismatch on second key must leave first module unwrapped & epoch untouched
    class _TwoLinDM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l0 = nn.Linear(8, 8, bias=False)
            self.l1 = nn.Linear(8, 8, bias=False)

    dm = _TwoLinDM()
    bad_lora = {
        "l0.lora_down.weight": torch.ones(2, 8),
        "l0.lora_up.weight": torch.ones(8, 2),
        "l1.lora_down.weight": torch.ones(2, 99),  # bad in_features
        "l1.lora_up.weight": torch.ones(8, 2),
    }
    with _pytest.raises(ValueError, match="LoRA shape mismatch"):
        apply_lora_to_svdquant_model(dm, bad_lora)
    assert not isinstance(dm.l0, SVDQuantBypassLinear)
    assert getattr(dm, "_orbit_weight_epoch", 0) == 0

    good_lora = {
        "l0.lora_down.weight": torch.ones(2, 8),
        "l0.lora_up.weight": torch.ones(8, 2),
    }
    apply_lora_to_svdquant_model(dm, good_lora)
    assert isinstance(dm.l0, SVDQuantBypassLinear)
    assert getattr(dm, "_orbit_weight_epoch", 0) == 1


def test_rotational_hdd_sequential_loading_and_packing(monkeypatch, tmp_path) -> None:
    from safetensors.torch import save_file as st_save_file
    import orbit_x2v.dense.loader as dense_loader
    import orbit_x2v.dense.parallel_loader as pl
    from orbit_x2v.pinned_memory import fadvise_sequential

    # 1. Streamer adapts default pack_workers based on dm._orbit_storage_kind
    for skind, expected in (("rotational", 1), ("unknown", 1), ("non_rotational", 4), (None, 4)):
        dm = _DummyTransformerBlocksDiT(n_blocks=2, dim=8)
        if skind is not None:
            dm._orbit_storage_kind = skind
        st = FixedSlotBlockStreamer(dm, keep_gpu_blocks=2, device="cpu")
        try:
            assert st.pack_workers == expected
        finally:
            st.close()

    # Explicit override always takes precedence
    dm_exp = _DummyTransformerBlocksDiT(n_blocks=2, dim=8)
    dm_exp._orbit_storage_kind = "rotational"
    st_exp = FixedSlotBlockStreamer(dm_exp, keep_gpu_blocks=2, device="cpu", pack_workers=2)
    try:
        assert st_exp.pack_workers == 2
    finally:
        st_exp.close()

    # 2. load_safetensors_parallel clamps to 1 worker on rotational HDD & calls fadvise_sequential
    sf_path = tmp_path / "rot_test.safetensors"
    st_save_file({"b": torch.ones(4), "a": torch.zeros(4)}, str(sf_path))
    assert isinstance(fadvise_sequential(sf_path), bool)

    monkeypatch.setattr(dense_loader, "detect_storage_kind", lambda _p: "rotational")
    fadvise_calls: list[str] = []
    monkeypatch.setattr(
        "orbit_x2v.pinned_memory.fadvise_sequential",
        lambda p: (fadvise_calls.append(str(p)), True)[1],
    )
    pool_calls: list[int] = []
    orig_pool = pl.ThreadPoolExecutor

    def _rec_pool(*args, **kwargs):
        pool_calls.append(int(kwargs.get("max_workers", args[0] if args else 0)))
        return orig_pool(*args, **kwargs)

    monkeypatch.setattr(pl, "ThreadPoolExecutor", _rec_pool)
    sd, _ = pl.load_safetensors_parallel(sf_path, max_workers=8)
    assert set(sd.keys()) == {"a", "b"}
    assert pool_calls == []  # workers == 1 avoids ThreadPoolExecutor entirely
    assert len(fadvise_calls) == 1


def test_multifamily_lora_mappers_wan_hunyuan_ltx_peft_lycoris() -> None:
    from orbit_x2v.dense.loader import SVDQuantBypassLinear, apply_lora_to_svdquant_model
    from orbit_x2v.plugins import list_lora_mappers

    assert {"wan22", "hunyuan_video", "ltx2"} <= set(list_lora_mappers())

    # 1. Wan2.2 DiT: Diffusers attn1/attn2/to_out.0/ffn.net.0.proj + WanFun lora_unet__ + lycoris_
    class _WanDM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "self_attn": nn.ModuleDict(
                                {
                                    "q": nn.Linear(8, 8, bias=False),
                                    "k": nn.Linear(8, 8, bias=False),
                                    "v": nn.Linear(8, 8, bias=False),
                                    "o": nn.Linear(8, 8, bias=False),
                                }
                            ),
                            "cross_attn": nn.ModuleDict({"k": nn.Linear(8, 8, bias=False)}),
                            "ffn": nn.Sequential(nn.Linear(8, 16, bias=False), nn.GELU(), nn.Linear(16, 8, bias=False)),
                        }
                    )
                ]
            )

    wan_dm = _WanDM()
    wan_lora = {
        "diffusion_model.blocks.0.attn1.to_q.lora_A.weight": torch.ones(2, 8),
        "diffusion_model.blocks.0.attn1.to_q.lora_B.weight": torch.ones(8, 2),
        "transformer.blocks.0.attn1.to_out.0.lora_down.weight": torch.ones(2, 8),
        "transformer.blocks.0.attn1.to_out.0.lora_up.weight": torch.ones(8, 2),
        "lora_unet__blocks_0_cross_attn_k.lora_down.weight": torch.ones(2, 8),
        "lora_unet__blocks_0_cross_attn_k.lora_up.weight": torch.ones(8, 2),
        "lycoris_blocks_0_ffn_net_0_proj.lora_down.weight": torch.ones(2, 8),
        "lycoris_blocks_0_ffn_net_0_proj.lora_up.weight": torch.ones(16, 2),
    }
    rep_w = apply_lora_to_svdquant_model(wan_dm, wan_lora)
    assert rep_w.matched_keys == 4
    assert isinstance(wan_dm.blocks[0]["self_attn"]["q"], SVDQuantBypassLinear)
    assert isinstance(wan_dm.blocks[0]["self_attn"]["o"], SVDQuantBypassLinear)
    assert isinstance(wan_dm.blocks[0]["cross_attn"]["k"], SVDQuantBypassLinear)
    assert isinstance(wan_dm.blocks[0]["ffn"][0], SVDQuantBypassLinear)

    # 2. HunyuanVideo 1.5 / 13B: diffusion-pipe + split to_q/k/v -> fused img_attn.qkv + single linear1_qkv
    class _HunyuanDM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.double_blocks = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "img_attn": nn.ModuleDict({"qkv": nn.Linear(8, 24, bias=False), "proj": nn.Linear(8, 8, bias=False)}),
                            "img_mlp": nn.Sequential(nn.Linear(8, 16, bias=False), nn.GELU(), nn.Linear(16, 8, bias=False)),
                            "img_mod": nn.ModuleDict({"lin": nn.Linear(8, 16, bias=False)}),
                        }
                    )
                ]
            )
            self.single_blocks = nn.ModuleList(
                [nn.ModuleDict({"linear1": nn.Linear(8, 32, bias=False), "modulation": nn.ModuleDict({"lin": nn.Linear(8, 8, bias=False)})})]
            )

    hy_dm = _HunyuanDM()
    hy_lora = {
        "transformer.double_blocks.0.img_attn.to_q.lora_A.weight": torch.ones(2, 8),
        "transformer.double_blocks.0.img_attn.to_q.lora_B.weight": torch.ones(8, 2),
        "transformer.double_blocks.0.img_attn_proj.lora_down.weight": torch.ones(2, 8),
        "transformer.double_blocks.0.img_attn_proj.lora_up.weight": torch.ones(8, 2),
        "diffusion_model.double_blocks.0.img_mlp.fc1.lora_down.weight": torch.ones(2, 8),
        "diffusion_model.double_blocks.0.img_mlp.fc1.lora_up.weight": torch.ones(16, 2),
        "transformer.double_blocks.0.img_mod.linear.lora_A.weight": torch.ones(2, 8),
        "transformer.double_blocks.0.img_mod.linear.lora_B.weight": torch.ones(16, 2),
        "diffusion_model.single_blocks.0.linear1_qkv.lora_down.weight": torch.ones(2, 8),
        "diffusion_model.single_blocks.0.linear1_qkv.lora_up.weight": torch.ones(24, 2),
        "transformer.single_blocks.0.modulation.linear.lora_down.weight": torch.ones(2, 8),
        "transformer.single_blocks.0.modulation.linear.lora_up.weight": torch.ones(8, 2),
    }
    rep_h = apply_lora_to_svdquant_model(hy_dm, hy_lora)
    assert rep_h.matched_keys == 6
    assert hy_dm.single_blocks[0]["linear1"]._lora_adapters[0][3] == (0, 24)
    assert hy_dm.double_blocks[0]["img_attn"]["qkv"]._lora_adapters[0][3] == (0, 8)

    # 3. LTX-2 / LTX-2.5 audio-video DiT with PEFT `.default` & LyCORIS prefixes
    class _LtxDM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "audio_attn1": nn.ModuleDict({"to_out": nn.ModuleList([nn.Linear(8, 8, bias=False)])}),
                            "audio_ff": nn.ModuleDict(
                                {"net": nn.ModuleList([nn.ModuleDict({"proj": nn.Linear(8, 16, bias=False)})])}
                            ),
                        }
                    )
                ]
            )

    ltx_dm = _LtxDM()
    ltx_lora = {
        "base_model.model.transformer_blocks.0.audio_attn1.to_out.0.lora_A.default.weight": torch.ones(2, 8),
        "base_model.model.transformer_blocks.0.audio_attn1.to_out.0.lora_B.default.weight": torch.ones(8, 2),
        "lycoris_blocks_0_audio_ff_net_0_proj.lora_down.weight": torch.ones(2, 8),
        "lycoris_blocks_0_audio_ff_net_0_proj.lora_up.weight": torch.ones(16, 2),
    }
    rep_l = apply_lora_to_svdquant_model(ltx_dm, ltx_lora)
    assert rep_l.matched_keys == 2


def test_runtime_loha_lokr_locon_dora_diff_and_streamer_roundtrip() -> None:
    from orbit_x2v.dense.loader import SVDQuantBypassLinear, apply_lora_to_svdquant_model, clear_svdquant_lora_adapters

    torch.manual_seed(42)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l_loha = nn.Linear(8, 6, bias=False).to(torch.bfloat16)
            self.l_lokr = nn.Linear(8, 6, bias=False).to(torch.bfloat16)
            self.l_locon = nn.Linear(8, 6, bias=False).to(torch.bfloat16)
            self.l_dora = nn.Linear(8, 6, bias=False).to(torch.bfloat16)
            self.l_svdq_dora = SVDQuantBypassLinear(nn.Linear(8, 6, bias=False).to(torch.bfloat16), torch.randn(2, 8), torch.randn(6, 2), scale=0.5)
            self.l_diff = nn.Linear(8, 6, bias=False).to(torch.bfloat16)
            self.conv_skip = nn.Conv2d(4, 4, kernel_size=3)

        def forward(self, x):
            return (
                self.l_loha(x)
                + self.l_lokr(x)
                + self.l_locon(x)
                + self.l_dora(x)
                + self.l_svdq_dora(x)
                + self.l_diff(x)
            )

    class _DM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([_Block()])

    dm = _DM()
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    with torch.no_grad():
        y_base_loha = dm.transformer_blocks[0].l_loha(x)
        y_base_lokr = dm.transformer_blocks[0].l_lokr(x)
        y_base_locon = dm.transformer_blocks[0].l_locon(x)
        w_dora_orig = dm.transformer_blocks[0].l_dora.weight.detach().float().clone()
        y_base_diff = dm.transformer_blocks[0].l_diff(x)

    # Zero strength is a fast no-op
    rep_zero = apply_lora_to_svdquant_model(
        dm,
        {"transformer_blocks.0.l_loha.hada_w1_a": torch.ones(6, 2)},
        strength_model=0.0,
    )
    assert rep_zero.matched_keys == 0
    assert not isinstance(dm.transformer_blocks[0].l_loha, SVDQuantBypassLinear)

    w1_a, w1_b = torch.randn(6, 2) * 0.1, torch.randn(2, 8) * 0.1
    w2_a, w2_b = torch.randn(6, 2) * 0.1, torch.randn(2, 8) * 0.1
    lokr_w1 = torch.randn(2, 2) * 0.1
    lokr_w2_a, lokr_w2_b = torch.randn(3, 2) * 0.1, torch.randn(2, 4) * 0.1
    locon_d = torch.randn(2, 8, 1, 1) * 0.1
    locon_m = torch.randn(2, 2, 1, 1) * 0.1
    locon_u = torch.randn(6, 2, 1, 1) * 0.1
    dora_d, dora_u = torch.randn(2, 8) * 0.05, torch.randn(6, 2) * 0.05
    dora_scale = torch.linspace(0.8, 1.2, 6)
    svdq_d, svdq_u = torch.randn(2, 8) * 0.05, torch.randn(6, 2) * 0.05
    svdq_ds = torch.ones(6)
    diff_w, diff_b = torch.randn(6, 8) * 0.05, torch.randn(6) * 0.05

    sd = {
        "transformer_blocks.0.l_loha.hada_w1_a": w1_a,
        "transformer_blocks.0.l_loha.hada_w1_b": w1_b,
        "transformer_blocks.0.l_loha.hada_w2_a": w2_a,
        "transformer_blocks.0.l_loha.hada_w2_b": w2_b,
        "transformer_blocks.0.l_loha.alpha": torch.tensor(4.0),
        "transformer_blocks.0.l_lokr.lokr_w1": lokr_w1,
        "transformer_blocks.0.l_lokr.lokr_w2_a": lokr_w2_a,
        "transformer_blocks.0.l_lokr.lokr_w2_b": lokr_w2_b,
        "transformer_blocks.0.l_lokr.alpha": torch.tensor(4.0),
        "transformer_blocks.0.l_locon.lora_down.weight": locon_d,
        "transformer_blocks.0.l_locon.lora_mid.weight": locon_m,
        "transformer_blocks.0.l_locon.lora_up.weight": locon_u,
        "transformer_blocks.0.l_locon.alpha": torch.tensor(4.0),
        "transformer_blocks.0.l_dora.lora_A.weight": dora_d,
        "transformer_blocks.0.l_dora.lora_B.weight": dora_u,
        "transformer_blocks.0.l_dora.alpha": torch.tensor(2.0),
        "transformer_blocks.0.l_dora.dora_scale": dora_scale,
        "transformer_blocks.0.l_svdq_dora.lora_A.weight": svdq_d,
        "transformer_blocks.0.l_svdq_dora.lora_B.weight": svdq_u,
        "transformer_blocks.0.l_svdq_dora.dora_scale": svdq_ds,
        "transformer_blocks.0.l_diff.diff": diff_w,
        "transformer_blocks.0.l_diff.diff_b": diff_b,
        # 4D Conv diff must stay unmatched for hybrid fallback without raising ValueError
        "transformer_blocks.0.conv_skip.diff": torch.randn(4, 4, 3, 3),
    }

    rep = apply_lora_to_svdquant_model(dm, sd, strength_model=0.5)
    assert rep.matched_keys == 6
    assert rep.adapter_formats == {
        "loha": 1,
        "lokr": 1,
        "locon": 1,
        "dora": 1,
        "dora_lowrank_fallback": 1,
        "diff": 1,
    }
    assert set(rep.dora_keys) == {"transformer_blocks.0.l_dora", "transformer_blocks.0.l_svdq_dora"}
    assert "transformer_blocks.0.conv_skip" in rep.unmatched_keys
    assert "transformer_blocks.0.conv_skip.diff" not in set(rep.consumed_sd_keys)
    assert "transformer_blocks.0.l_loha.hada_w1_a" in set(rep.consumed_sd_keys)

    with torch.no_grad():
        blk = dm.transformer_blocks[0]
        # Verify numerical parity for LoHa, LoKr, LoCon/Tucker, DoRA, diff+diff_b
        loha_ref = y_base_loha.float() + 0.5 * (4.0 / 2.0) * (x.float() @ ((w1_a @ w1_b) * (w2_a @ w2_b)).t())
        assert torch.allclose(blk.l_loha(x).float(), loha_ref, atol=3e-2, rtol=3e-2)

        lokr_ref = y_base_lokr.float() + 0.5 * (4.0 / 2.0) * (x.float() @ torch.kron(lokr_w1, lokr_w2_a @ lokr_w2_b).t())
        assert torch.allclose(blk.l_lokr(x).float(), lokr_ref, atol=3e-2, rtol=3e-2)

        up_tucker = locon_u.squeeze(-1).squeeze(-1) @ locon_m.squeeze(-1).squeeze(-1)
        locon_ref = y_base_locon.float() + 0.5 * (4.0 / 2.0) * ((x.float() @ locon_d.squeeze(-1).squeeze(-1).t()) @ up_tucker.t())
        assert torch.allclose(blk.l_locon(x).float(), locon_ref, atol=3e-2, rtol=3e-2)

        w_eff = w_dora_orig + 0.5 * (dora_u @ dora_d)
        w_dora_expected = (dora_scale.view(-1, 1) / w_eff.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)) * w_eff
        assert torch.allclose(blk.l_dora(x).float(), x.float() @ w_dora_expected.t(), atol=3e-2, rtol=3e-2)

        diff_ref = y_base_diff.float() + 0.5 * (x.float() @ diff_w.t() + diff_b)
        assert torch.allclose(blk.l_diff(x).float(), diff_ref, atol=3e-2, rtol=3e-2)

        y_unstreamed = blk(x)

    # FixedSlotBlockStreamer roundtrip with _lora_adapters + _delta_adapters packed & restored
    host_packed_ptrs: dict[int, int] = {}
    streamer = FixedSlotBlockStreamer(dm, keep_gpu_blocks=0, device="cpu")
    try:
        host_packed_ptrs[0] = streamer.host_packed[0].untyped_storage().data_ptr()
        arena_ranges = [
            (a.data_ptr(), a.data_ptr() + a.numel() * a.element_size()) for a in streamer.slot_arenas
        ]

        def _run_and_verify_bound(_idx: int, mod: nn.Module):
            bound_ptr = mod.l_loha._delta_adapters[0][0].data_ptr()
            assert any(lo <= bound_ptr < hi for lo, hi in arena_ranges)
            return mod(x)

        y_streamed = streamer.run_single_block(0, _run_and_verify_bound)
        assert torch.allclose(y_streamed.float(), y_unstreamed.float(), atol=1e-3, rtol=1e-3)
    finally:
        streamer.close()
    assert len(dm.transformer_blocks[0].l_loha._delta_adapters) == 1
    restored_dw = dm.transformer_blocks[0].l_loha._delta_adapters[0][0]
    assert restored_dw.device.type == "cpu"
    assert restored_dw.untyped_storage().data_ptr() == host_packed_ptrs[0]
    with torch.no_grad():
        assert torch.allclose(dm.transformer_blocks[0](x).float(), y_unstreamed.float(), atol=1e-3, rtol=1e-3)
    assert clear_svdquant_lora_adapters(dm) == 6


def test_svdquant_bypass_apply_swap_fallback(monkeypatch) -> None:
    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    base = nn.Linear(8, 8, bias=True, dtype=torch.float32)
    wrap = SVDQuantBypassLinear(base, lora_A=None, lora_B=None, scale=1.0)
    wrap.add_lora_adapter(torch.ones((2, 8)), torch.ones((8, 2)), alpha=2.0, strength=0.5)
    wrap.set_weight_override(torch.eye(8), source="test_dwd")

    orig_super_apply = nn.Module._apply

    def _boom_swap(self, fn, recurse=True):
        if isinstance(self, SVDQuantBypassLinear):
            raise RuntimeError("_apply(): Couldn't swap SVDQuantBypassLinear.weight")
        return orig_super_apply(self, fn, recurse=recurse)

    monkeypatch.setattr(nn.Module, "_apply", _boom_swap)
    res = wrap.to(dtype=torch.bfloat16)
    assert res is wrap
    assert wrap._parameters["weight"].dtype == torch.bfloat16
    assert wrap._base_mod._parameters["weight"].dtype == torch.bfloat16
    assert wrap._lora_adapters[0][0].dtype == torch.bfloat16
    assert wrap._weight_override is not None and wrap._weight_override.dtype == torch.bfloat16


def test_materialize_runner_set_patches_handles_svdq_and_quantized_tensor() -> None:
    from types import SimpleNamespace
    from orbit_x2v.dense.loader import SVDQuantBypassLinear
    from orbit_x2v.dense.pi_h3 import _materialize_runner_set_patches

    class _FakeQuantizedTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, shape):
            return torch.Tensor._make_subclass(cls, torch.zeros(shape, dtype=torch.int8), require_grad=False)

        def copy_(self, *_args, **_kwargs):
            raise NotImplementedError("QuantizedTensor.copy_ unsupported")

    class _MockMixedOp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.quant_format = "asym_w4a8_int8"
            self.layout_type = "SymmW4A8"
            self.comfy_cast_weights = False
            self._parameters["weight"] = nn.Parameter(_FakeQuantizedTensor((4, 6)), requires_grad=False)

    svdq = SVDQuantBypassLinear(nn.Linear(6, 4, bias=False, dtype=torch.bfloat16))
    mixed = _MockMixedOp()
    plain = nn.Linear(6, 4, bias=False, dtype=torch.bfloat16)
    blk = nn.Module()
    blk.svdq = svdq
    blk.mixed = mixed
    blk.plain = plain
    dm = nn.Module()
    dm.transformer_blocks = nn.ModuleList([blk])

    w_svdq = torch.randn((4, 6), dtype=torch.bfloat16)
    w_mixed = torch.randn((4, 6), dtype=torch.bfloat16)
    w_plain = torch.randn((4, 6), dtype=torch.bfloat16)

    patched_mp = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=dm),
        patches={
            "diffusion_model.transformer_blocks.0.svdq.weight": [(1.0, ("set", (w_svdq,)), 0.0, None, {})],
            "diffusion_model.transformer_blocks.0.mixed.weight": [(1.0, ("set", (w_mixed,)), 0.0, None, {})],
            "diffusion_model.transformer_blocks.0.plain.weight": [(1.0, ("set", (w_plain,)), 0.0, None, {})],
        },
    )

    applied = _materialize_runner_set_patches(patched_mp)
    assert applied == 3
    assert patched_mp.patches == {}
    assert svdq._weight_override is not None
    assert torch.allclose(svdq._weight_override.float(), w_svdq.float())
    assert type(mixed._parameters["weight"].data) is torch.Tensor
    assert mixed.weight.dtype == torch.bfloat16
    assert mixed.quant_format is None
    assert mixed.layout_type is None
    assert mixed.comfy_cast_weights is True
    assert torch.allclose(mixed.weight.float(), w_mixed.float())
    assert torch.allclose(plain.weight.float(), w_plain.float())


def test_two_stage_regen2k_cli_wiring_and_center_crop(monkeypatch, tmp_path) -> None:
    import types
    from pathlib import Path
    import orbit_x2v.cli as cli
    import orbit_x2v.dense.runner as runner_mod
    from orbit_x2v.dense.runner import DenseGenerationResult, _center_crop_frames_hw

    # 1. Center crop helper strips 1088 -> 1080 cleanly from both borders
    frames = torch.arange(2 * 1088 * 1920 * 3, dtype=torch.float32).reshape(2, 1088, 1920, 3)
    cropped = _center_crop_frames_hw(frames, 1920, 1080)
    assert tuple(cropped.shape) == (2, 1080, 1920, 3)
    assert torch.equal(cropped, frames[:, 4:1084, :, :])

    # 2. _cmd_dense resolves two-stage Regen2K assets and forwards regen_sigmas instead of Stage-1 custom_sigmas
    models = tmp_path / "models"
    (models / "diffusion_models_pruned").mkdir(parents=True)
    (models / "regen_2k/latent_upsampler").mkdir(parents=True)
    (models / "regen_2k/vae_fast").mkdir(parents=True)
    stage1_u = models / "diffusion_models_pruned/minimini-h3-fl2va-svdq-v1.1.safetensors"
    regen_u = models / "diffusion_models_pruned/minimini-h3-regen2k-svdq-v1.1.safetensors"
    up_p = models / "regen_2k/latent_upsampler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
    fast_v = models / "regen_2k/vae_fast/fast_h3_vae_noncausal_24l_bf16.safetensors"
    for f in (stage1_u, regen_u, up_p, fast_v):
        f.write_bytes(b"0")

    captured: dict[str, Any] = {}

    class _FakeRunner:
        def __init__(self, **_kwargs) -> None:
            pass

        def generate(self, **kwargs):
            captured.update(kwargs)
            return DenseGenerationResult(
                output_mp4=str(kwargs["output_mp4"]),
                width=1920,
                height=1080,
                frames=124,
                steps=3,
                seed=9202,
                audio_sample_rate=32000,
                vram_budget_gb=20.0,
                stage1_encode_s=1.0,
                stage2_denoise_s=2.0,
                stage3_decode_s=1.0,
                total_seconds=4.0,
                stage1_peak_allocated_mb=100.0,
                stage2_peak_allocated_mb=100.0,
                stage3_peak_allocated_mb=100.0,
                torch_peak_allocated_mb=100.0,
                torch_peak_reserved_mb=120.0,
            )

        def close(self) -> None:
            pass

    monkeypatch.setattr(runner_mod, "MiniMaxH3Runner", _FakeRunner)
    args = types.SimpleNamespace(
        preset=str(Path(__file__).resolve().parents[1] / "configs/minimini_h3_regen2k_svdq_16g.json"),
        unet=None,
        regen_unet="minimini-h3-regen2k-svdq-v1.1.safetensors",
        latent_upscaler=None,
        regen_width=None,
        regen_height=None,
        regen_seed=None,
        comfyui_root=str(tmp_path),
        models_dir=str(models),
        vram_budget_gb=20.0,
        prompt="Test rain alley",
        prompt_file=None,
        first_frame=None,
        last_frame=None,
        task=None,
        is_ph3=False,
        regen_profile=None,
        ref_image=None,
        ref_video=None,
        no_ref_video_audio=False,
        ref_audio=None,
        ref_image_size=None,
        stage1_vram_budget_gb=None,
        fast_disk=False,
        width=None,
        height=None,
        length=None,
        steps=4,
        sampler=None,
        scheduler=None,
        seed=None,
        clip_name=None,
        clip_path=None,
        video_vae=None,
        video_vae_path=None,
        audio_vae=None,
        no_pruned_loader=False,
        keep_gpu_blocks="auto",
        mlp_chunk_size=None,
        resident=False,
        sage_fp8=False,
        step_cache_thresh=None,
        fast_vae=None,
        ffmpeg_preset=None,
        pi_h3_adapter="pi_h3.safetensors",
        pi_h3_strength=None,
        no_pi_h3_dwd=False,
        pi_h3_final_step_scale=None,
        pi_h3_skip_mismatched_lora=False,
        output=str(tmp_path / "out.mp4"),
    )
    cli._cmd_dense(args)
    assert Path(captured["unet_path"]) == stage1_u.resolve()
    assert Path(captured["regen_unet_path"]) == regen_u.resolve()
    assert Path(captured["latent_upscaler_path"]) == up_p.resolve()
    assert Path(captured["fast_video_vae_path"]) == fast_v.resolve()
    assert captured["width"] == 1024 and captured["height"] == 576
    assert captured["regen_width"] == 1920 and captured["regen_height"] == 1080
    assert captured["custom_sigmas"] is None
    assert captured["regen_sigmas"] == [0.5, 0.3, 0.12, 0.0]





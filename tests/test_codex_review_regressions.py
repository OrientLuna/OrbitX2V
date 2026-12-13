"""Regression tests for Codex P0/P1/P2 code review fixes across parallel pool, VACE, pi-H3, NVFP4, and runner."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch

from orbit_x2v import BlackwellNVFP4Linear, convert_linear_modules_to_nvfp4
from orbit_x2v.adapters.wan22 import (
    VaceHintStepCache,
    Wan22DualExpertAdapter,
    Wan22DualExpertConfig,
    _extract_vace_signature,
)
from orbit_x2v.dense.loader import (
    LoRARequestContext,
    SVDQuantBypassLinear,
    get_active_lora_request_context,
    validate_nvfp4_runtime,
)
from orbit_x2v.dense.pi_h3 import (
    _check_and_filter_lora_shapes,
    _materialize_runner_set_patches,
    restore_pi_h3_materialized_patches,
)
from orbit_x2v.dense.runner import _load_video_tensor_and_audio, _normalize_path_list
from orbit_x2v.kernels_nvfp4 import quantize_nvfp4_e2m1_fallback
from orbit_x2v.parallel.shared_weight_pool import SharedWeightInferencePool
from orbit_x2v.plugins.model_registry import CheckpointSignature, Wan22FamilyPlugin


def test_p0_01_shared_weight_pool_wait_event_and_error_sync() -> None:
    events: list[str] = []

    class _Evt:
        def __init__(self, eid: int) -> None:
            self.eid = eid

        def record(self, stream) -> None:
            events.append(f"record:{self.eid}:{stream.sid}")

    class _Stream:
        def __init__(self, sid: int) -> None:
            self.sid = sid

        def wait_event(self, evt) -> None:
            events.append(f"wait:{self.sid}:{evt.eid}")

        def synchronize(self) -> None:
            events.append(f"sync:{self.sid}")

    class _RT:
        backend_name = "cuda"

        def __init__(self) -> None:
            self._next_s = 0
            self._next_e = 0
            self._caller = _Stream(99)

        def normalize_device(self, dev):
            return torch.device("cuda:0")

        def device_context(self, dev):
            from contextlib import nullcontext

            return nullcontext()

        def stream_context(self, st):
            from contextlib import nullcontext

            return nullcontext()

        def create_stream(self, dev):
            s = _Stream(self._next_s)
            self._next_s += 1
            return s

        def current_stream(self, dev):
            return self._caller

        def create_event(self, *, enable_timing: bool = False):
            e = _Evt(self._next_e)
            self._next_e += 1
            return e

        def max_memory_allocated(self, dev) -> int:
            return 1024

    pool = SharedWeightInferencePool.__new__(SharedWeightInferencePool)
    pool.model = lambda x: x
    pool.runtime = _RT()
    pool.device = torch.device("cuda:0")
    pool.is_cuda = True
    pool.max_workers = 1
    pool._streams = [pool.runtime.create_stream(pool.device)]
    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor

    pool._slot_q = queue.Queue()
    pool._slot_q.put(0)
    pool._pool = ThreadPoolExecutor(max_workers=1)
    pool._lock = threading.Lock()
    pool._completed = 0
    pool._isolated_lora_requests = 0
    pool._total_worker_ms = 0.0
    pool._peak_alloc_bytes = 0
    pool._closed = False

    try:
        with pytest.raises(ValueError, match="boom"):
            pool.submit(lambda _m: (_ for _ in ()).throw(ValueError("boom"))).result()
        assert "record:0:99" in events
        assert "wait:0:0" in events
        assert "sync:0" in events
    finally:
        pool.close()


def test_p0_02_p1_06_vace_signature_e_isolation_atomic_and_close() -> None:
    x = torch.ones(2, 16)
    e_lo = torch.ones(2, 16) * 2.0
    e_hi = torch.ones(2, 16) * 100.0
    s_lo = _extract_vace_signature((), {"x": x, "e": e_lo})
    s_hi = _extract_vace_signature((), {"x": x, "e": e_hi})
    assert s_lo is not None and s_hi is not None
    assert float((s_lo - s_hi).abs().sum().item()) > 100.0

    class _PartialFailVB(torch.nn.Module):
        def __init__(self, idx: int, should_fail: bool = False) -> None:
            super().__init__()
            self.idx = idx
            self.should_fail = should_fail
            self.calls = 0

        def forward(self, c: torch.Tensor, x: torch.Tensor, e: torch.Tensor, context: torch.Tensor | None = None):
            self.calls += 1
            if self.should_fail and self.calls == 2:
                raise RuntimeError("injected block failure")
            shift = 0.0 if context is None else float(context.mean().item()) * 0.1
            return c + shift + 0.05 * e, c + 0.1 * x

    class _Mod(torch.nn.Module):
        def __init__(self, fail_second: bool = False) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(16, 16, bias=False)])
            self.vace_blocks = torch.nn.ModuleList([_PartialFailVB(0), _PartialFailVB(1, should_fail=fail_second)])

        def forward(self, x: torch.Tensor, e: torch.Tensor, c: torch.Tensor, context: torch.Tensor | None = None):
            c_cur = c
            acc = torch.zeros_like(x)
            for vb in self.vace_blocks:
                cs, c_cur = vb(c_cur, x=x, e=e, context=context)
                acc = acc + cs
            return acc

    m_ok = _Mod(fail_second=False).eval()
    m_fail = _Mod(fail_second=True).eval()
    cfg = Wan22DualExpertConfig(
        boundary_ratio=0.5,
        vram_budget_gb=48.0,
        mlp_chunk_size=0,
        vace_stepcache_enabled=True,
        vace_stepcache_threshold=0.10,
        vace_stepcache_warmup_steps=1,
        vace_stepcache_cooldown_steps=0,
    )
    ctx_pos = torch.ones(1, 16) * 5.0
    ctx_neg = torch.ones(1, 16) * -5.0
    c_req1 = torch.ones(2, 16)
    c_req2 = torch.ones(2, 16) * 9.0

    with Wan22DualExpertAdapter(m_ok, m_fail, cfg, device="cpu", pin_host=False, total_steps=6) as adp:
        y_pos0 = adp.forward(900.0, x, e_lo, c_req1, context=ctx_pos)
        y_neg0 = adp.forward(900.0, x, e_lo, c_req1, context=ctx_neg)
        # Same CFG branches hit cleanly without cross-contaminating pos vs neg or req2
        y_pos1 = adp.forward(800.0, x, e_lo * 1.01, c_req1, context=ctx_pos)
        y_req2 = adp.forward(800.0, x, e_lo * 1.01, c_req2, context=ctx_pos)
        assert torch.allclose(y_pos0, y_pos1, atol=1e-5)
        assert not torch.allclose(y_pos0, y_neg0, atol=1e-3)
        assert not torch.allclose(y_pos0, y_req2, atol=1e-3)

        # Atomic partial block failure must not publish corrupt partial hints
        with pytest.raises(RuntimeError, match="injected block failure"):
            adp.forward(100.0, x, e_hi, c_req1, context=ctx_pos)
            adp.forward(100.0, x, e_lo, c_req1, context=ctx_pos)

    assert adp._vace_cache._cached_hints is None
    assert len(adp._vace_cache._entries) == 0


def test_p0_03_p1_10_p2_19_pi_h3_set_patch_restore_and_guards() -> None:
    base_dense = torch.nn.Linear(16, 16, bias=False)
    orig_w = base_dense.weight.detach().clone()
    svdq_base = torch.nn.Linear(16, 16, bias=False)
    svdq = SVDQuantBypassLinear(
        svdq_base,
        lora_A=torch.randn(2, 16, dtype=torch.bfloat16) * 0.01,
        lora_B=torch.randn(16, 2, dtype=torch.bfloat16) * 0.01,
    )
    dm = torch.nn.Module()
    dm.dense = base_dense
    dm.svdq = svdq

    x = torch.randn(2, 16)
    with torch.inference_mode():
        y_before_d = dm.dense(x)
        y_before_s = dm.svdq(x)

    new_d = torch.randn(16, 16)
    new_s = torch.randn(16, 16)
    mp = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=dm),
        patches={
            "diffusion_model.dense.weight": [(1.0, ("set", (new_d,)))],
            "diffusion_model.svdq.weight": [(1.0, ("set", (new_s,)))],
            "diffusion_model.malformed.weight": [(1.0, object())],  # must not crash (P1-10)
        },
    )
    applied = _materialize_runner_set_patches(mp)
    assert applied == 2
    assert "diffusion_model.malformed.weight" in mp.patches
    with torch.inference_mode():
        assert not torch.allclose(y_before_d, dm.dense(x))
        assert not torch.allclose(y_before_s, dm.svdq(x))

    restore_pi_h3_materialized_patches(mp)
    assert torch.allclose(dm.dense.weight, orig_w)
    with torch.inference_mode():
        assert torch.allclose(y_before_d, dm.dense(x))
        assert torch.allclose(y_before_s, dm.svdq(x))

    # P2-19: internal rank mismatch between lora_A [16, 64] and lora_B [64, 32]
    fake_dm = SimpleNamespace(
        blocks=[
            SimpleNamespace(
                attn=SimpleNamespace(out_proj=SimpleNamespace(in_features=64, out_features=64)),
                mlp=SimpleNamespace(
                    fc1=SimpleNamespace(in_features=64, out_features=128),
                    fc2=SimpleNamespace(in_features=64, out_features=64),
                ),
            )
        ]
    )
    bad_rank_sd = {
        "transformer_blocks.0.attn.to_out.0.lora_A.weight": torch.zeros(16, 64),
        "transformer_blocks.0.attn.to_out.0.lora_B.weight": torch.zeros(64, 32),
    }
    with pytest.raises(ValueError, match="mismatch"):
        _check_and_filter_lora_shapes(bad_rank_sd, fake_dm, skip_mismatched_lora=False)


def test_p1_04_lora_request_context_interleaved_asyncio_tasks() -> None:
    ctx = LoRARequestContext()
    mod = SVDQuantBypassLinear(torch.nn.Linear(16, 16, bias=False))
    ctx.bind(mod, torch.ones(2, 16), torch.ones(16, 2))

    async def _run() -> None:
        entered_b = asyncio.Event()
        exited_a = asyncio.Event()

        async def task_a() -> None:
            with ctx:
                await entered_b.wait()
                assert get_active_lora_request_context() is ctx
            exited_a.set()

        async def task_b() -> None:
            with ctx:
                entered_b.set()
                await exited_a.wait()
                assert get_active_lora_request_context() is ctx

        await asyncio.gather(task_a(), task_b())

    asyncio.run(_run())
    assert get_active_lora_request_context() is None


def test_p1_08_p1_09_nvfp4_chunked_quant_and_shared_custom_linear() -> None:
    torch.manual_seed(9)
    w = torch.randn(96, 64, dtype=torch.bfloat16)
    q1, bs1, ts1 = quantize_nvfp4_e2m1_fallback(w, chunk_rows=16)
    q2, bs2, ts2 = quantize_nvfp4_e2m1_fallback(w, chunk_rows=512)
    assert torch.equal(q1, q2) and torch.allclose(bs1, bs2) and torch.allclose(ts1, ts2)

    class _CustomLinear(torch.nn.Linear):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(x) * 2.0

    shared = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    model = torch.nn.Module()
    model.a = shared
    model.b = shared
    model.custom = _CustomLinear(32, 32, bias=False, dtype=torch.bfloat16)
    n_conv = convert_linear_modules_to_nvfp4(model)
    assert n_conv == 1
    assert isinstance(model.a, BlackwellNVFP4Linear)
    assert model.a is model.b
    assert isinstance(model.custom, _CustomLinear)


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe required")
def test_p1_11_p2_20_ref_video_stream_map_and_path_norm(tmp_path) -> None:
    assert _normalize_path_list("sample.mp4") == ["sample.mp4"]
    assert _normalize_path_list(None) == []

    # Stream 0: 64x48 (not default), Stream 1: 128x96 (default) in one container
    s0 = tmp_path / "s0.mp4"
    s1 = tmp_path / "s1.mp4"
    muxed = tmp_path / "dual_stream.mkv"
    subprocess.check_call(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x48:d=0.5:r=24", "-c:v", "libx264", str(s0)]
    )
    subprocess.check_call(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=128x96:d=0.5:r=24", "-c:v", "libx264", str(s1)]
    )
    subprocess.check_call(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(s0), "-i", str(s1),
            "-map", "0:v:0", "-map", "1:v:0", "-c", "copy",
            "-disposition:v:0", "0", "-disposition:v:1", "default",
            str(muxed),
        ]
    )
    vid_t, _ = _load_video_tensor_and_audio(muxed, target_fps=24, max_frames=5, include_audio=False, align_h3_grid=True)
    assert tuple(vid_t.shape) == (5, 96, 128, 3)


def test_p2_22_strict_vace_prefix_and_nvfp4_scale2_dtype() -> None:
    sig_non = CheckpointSignature(
        keys=frozenset({"blocks.0.self_attn.q.weight", "blocks.0.cross_attn.k.weight", "non_vace_blocks.0.weight"}),
        shapes={},
        dtypes={},
        metadata={},
        total_bytes=16 * (1024**3),
        num_blocks=40,
        quant_formats=(),
        has_svdquant_bypass=False,
        has_heterogeneous_blocks=False,
    )
    plugin = Wan22FamilyPlugin()
    assert plugin.match_signature(sig_non) == 0.91
    assert plugin.detect_subvariant(sig_non) == "wan_dense_bf16"

    # FP16 weight + .weight_scale_2 without uint8 must NOT trigger NVFP4 validation
    validate_nvfp4_runtime(
        {
            "blocks.0.linear.weight": torch.zeros((16, 16), dtype=torch.float16),
            "blocks.0.linear.weight_scale_2": torch.tensor(1.0),
        },
        {},
        "non_nvfp4_dualscale.safetensors",
    )

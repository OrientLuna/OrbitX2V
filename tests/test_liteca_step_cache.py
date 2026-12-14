"""Unit tests for opt-in LiteCa experimental gate cache & TTC in DenseStepCache."""

from __future__ import annotations

import sys
import types

import torch
import pytest

from orbit_x2v.dense.step_cache import DenseStepCache, install_dense_step_cache


@pytest.fixture
def fake_comfy(monkeypatch) -> None:
    fake_comfy_pkg = types.ModuleType("comfy")
    fake_ldm = types.ModuleType("comfy.ldm")
    fake_mm_pkg = types.ModuleType("comfy.ldm.minimax")
    fake_mm = types.ModuleType("comfy.ldm.minimax.model")
    fake_mm.rope_rotation_table = lambda rf, dt: rf
    fake_prefetch = types.ModuleType("comfy.model_prefetch")
    fake_prefetch.make_prefetch_queue = lambda *a, **kw: None
    fake_prefetch.prefetch_queue_pop = lambda *a, **kw: None
    fake_comfy_pkg.ldm = fake_ldm
    fake_comfy_pkg.model_prefetch = fake_prefetch
    fake_ldm.minimax = fake_mm_pkg
    fake_mm_pkg.model = fake_mm
    for k, v in {
        "comfy": fake_comfy_pkg,
        "comfy.ldm": fake_ldm,
        "comfy.ldm.minimax": fake_mm_pkg,
        "comfy.ldm.minimax.model": fake_mm,
        "comfy.model_prefetch": fake_prefetch,
    }.items():
        monkeypatch.setitem(sys.modules, k, v)


class _FakeAdalnProj(torch.nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(hidden, hidden * 6, bias=False)
        with torch.no_grad():
            self.proj.weight.zero_()
            # Make gates rank-2 structured across rows
            self.proj.weight[hidden * 2 : hidden * 3, 0] = 1.5
            self.proj.weight[hidden * 5 : hidden * 6, 1] = -0.8

    def forward(self, t_emb: torch.Tensor):
        out = self.proj(t_emb)
        h = out.shape[-1] // 6
        return tuple(out.split(h, dim=-1))


class _FakeBlock(torch.nn.Module):
    def __init__(self, hidden: int = 16, idx: int = 0) -> None:
        super().__init__()
        self.idx = idx
        self.adaln_proj = _FakeAdalnProj(hidden)
        self.scale = torch.nn.Parameter(torch.ones(1) * (0.1 + 0.02 * idx))

    def forward(self, h, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
        _ = self.adaln_proj(t_emb)
        return h + self.scale * 0.05 * torch.tanh(h)


class _FakeLayout:
    def __init__(self, seq_len: int = 20, vid_start: int = 8) -> None:
        self.position_ids = torch.zeros(seq_len, 3)
        self.segments = [(0, 4, "text"), (4, vid_start, "audio"), (vid_start, seq_len, "video")]


class _FakeDM(torch.nn.Module):
    def __init__(self, n_blocks: int = 4, hidden: int = 16) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_FakeBlock(hidden, i) for i in range(n_blocks)])

    def rope_freqs(self, pos_ids, device):
        return pos_ids.to(device)

    def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
        for blk in self.blocks:
            h = blk(h, t_emb, mod_segments, None, transformer_options=transformer_options)
        return h


def test_liteca_mode_validation() -> None:
    dm = _FakeDM()
    with pytest.raises(ValueError, match="Unsupported DenseStepCache mode"):
        DenseStepCache(dm, mode="unknown_mode")
    with pytest.raises(ValueError, match="ridge_lambda"):
        DenseStepCache(dm, mode="liteca_experimental", ridge_lambda=0.0)


def test_liteca_gate_svd_and_ttc_skip_cycle(fake_comfy) -> None:
    torch.manual_seed(0)
    dm = _FakeDM(n_blocks=4, hidden=16)
    layout = _FakeLayout(seq_len=20, vid_start=8)
    mod_segments = [(0, 4, 0), (4, 8, 1), (8, 20, 0)]
    t_emb = torch.randn(2, 16)
    sigmas = torch.tensor([1.0, 0.85, 0.70, 0.55, 0.40, 0.25, 0.0])

    cache = install_dense_step_cache(
        dm,
        thresh=0.5,
        warmup_steps=1,
        tail_steps=1,
        max_consecutive_skips=2,
        total_steps=6,
        mode="liteca_experimental",
        video_rank=2,
        audio_rank=0,
        ttc=True,
        ridge_lambda=1e-3,
    )
    try:
        x_base = torch.randn(20, 16)
        outs = []
        for step in range(6):
            x_step = x_base + 0.02 * step
            y = dm._run_blocks(
                x_step.clone(),
                t_emb,
                mod_segments,
                layout,
                {"sample_sigmas": sigmas, "sigmas": sigmas[step : step + 1]},
            )
            assert torch.isfinite(y).all()
            outs.append(y)
        st = cache.stats
        assert st.steps_total == 6
        assert st.steps_cached >= 2

        # Verify no forward hooks leaked on adaln_proj after uninstall/run
        for blk in dm.blocks:
            assert len(blk.adaln_proj._forward_hooks) == 0
    finally:
        cache.uninstall()


def test_liteca_audio_isolation_and_weight_epoch_reset(fake_comfy) -> None:
    torch.manual_seed(1)
    dm = _FakeDM(n_blocks=3, hidden=16)
    layout = _FakeLayout(seq_len=16, vid_start=8)
    mod_segments = [(0, 4, 0), (4, 8, 1), (8, 16, 0)]
    t_emb = torch.randn(2, 16)
    sigmas = torch.tensor([1.0, 0.8, 0.6, 0.4, 0.0])

    cache_k0 = DenseStepCache(
        dm,
        thresh=1.0,
        warmup_steps=1,
        tail_steps=0,
        max_consecutive_skips=2,
        total_steps=4,
        mode="residual_k0",
    ).install()
    x0 = torch.randn(16, 16)
    x1 = x0 + 0.05
    _ = dm._run_blocks(x0.clone(), t_emb, mod_segments, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[0:1]})
    y1_k0 = dm._run_blocks(x1.clone(), t_emb, mod_segments, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[1:2]})
    cache_k0.uninstall()

    cache_lt = DenseStepCache(
        dm,
        thresh=1.0,
        warmup_steps=1,
        tail_steps=0,
        max_consecutive_skips=2,
        total_steps=4,
        mode="liteca_experimental",
        video_rank=1,
        audio_rank=0,
        ttc=True,
    ).install()
    try:
        _ = dm._run_blocks(x0.clone(), t_emb, mod_segments, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[0:1]})
        y1_lt = dm._run_blocks(x1.clone(), t_emb, mod_segments, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[1:2]})
        # audio_rank=0 guarantees audio span [4:8] matches residual_k0 bit-for-bit
        assert torch.allclose(y1_lt[4:8], y1_k0[4:8], atol=0.0, rtol=0.0)

        # Weight epoch bump must invalidate both base cache and liteca state
        dm._orbit_weight_epoch += 1
        y2_after_epoch = dm._run_blocks(x1.clone(), t_emb, mod_segments, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[2:3]})
        assert torch.isfinite(y2_after_epoch).all()
        assert cache_lt.stats.steps_cached == 1
    finally:
        cache_lt.uninstall()


def test_liteca_nan_fallback_and_generic_step_forward() -> None:
    dm = _FakeDM(n_blocks=3, hidden=12)
    cache = DenseStepCache(
        dm,
        thresh=10.0,
        warmup_steps=1,
        tail_steps=0,
        max_consecutive_skips=2,
        total_steps=4,
        mode="liteca_experimental",
        video_rank=2,
        ttc=False,
    )
    sigmas = torch.tensor([1.0, 0.8, 0.6, 0.4, 0.0])

    # Generic step_forward without layout (exercises SVD fallback on residual + K>0 no TTC)
    x0 = torch.randn(10, 12)
    y0 = cache.step_forward(
        x0,
        lambda z: z + 0.1,
        lambda z: z * 1.1,
        transformer_options={"sample_sigmas": sigmas, "sigmas": sigmas[0:1]},
    )
    assert y0.shape == x0.shape
    y1 = cache.step_forward(
        x0 + 0.01,
        lambda z: z + 0.1,
        lambda z: z * 1.1,
        transformer_options={"sample_sigmas": sigmas, "sigmas": sigmas[1:2]},
    )
    assert torch.isfinite(y1).all()
    assert cache.stats.steps_cached == 1

    # NaN in b0_out should not crash and returns safely
    y_nan = cache.step_forward(
        torch.full_like(x0, float("nan")),
        lambda z: z,
        lambda z: z,
        transformer_options={"sample_sigmas": sigmas, "sigmas": sigmas[2:3]},
    )
    assert y_nan.shape == x0.shape


def test_fingerprint_fastpath_and_cpu_cache_offload() -> None:
    from orbit_x2v.dense.step_cache import _inference_device_bit_fingerprint

    # Contiguous tensors both divisible and non-divisible by 8 bytes (CPU + CUDA if available)
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda", 0))
    with torch.inference_mode():
        for dev in devices:
            for shape in ((128, 16), (37,)):
                t = torch.ones(shape, dtype=torch.float32, device=dev)
                a1, a2 = _inference_device_bit_fingerprint(t, 1)
                t.view(-1)[-1] = 1.0000001192092896
                b1, b2 = _inference_device_bit_fingerprint(t, 1)
                assert (int(a1.item()), int(a2.item())) != (int(b1.item()), int(b2.item()))

    dm = _FakeDM(n_blocks=3, hidden=12)
    cache_off = DenseStepCache(
        dm,
        thresh=10.0,
        warmup_steps=1,
        tail_steps=0,
        max_consecutive_skips=2,
        total_steps=4,
        mode="liteca_experimental",
        video_rank=2,
        ttc=True,
        offload_cache_to_cpu=True,
    )
    sigmas = torch.tensor([1.0, 0.8, 0.6, 0.4, 0.0])
    dev_t = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    dm.to(dev_t)
    x0 = torch.randn(10, 12, device=dev_t)
    _ = cache_off.step_forward(
        x0,
        lambda z: z + 0.1,
        lambda z: z * 1.1,
        transformer_options={"sample_sigmas": sigmas, "sigmas": sigmas[0:1]},
    )
    st = next(iter(cache_off._tls.states.values()))
    assert st["prev_b0"].device.type == "cpu"
    assert st["cached_residual"].device.type == "cpu"
    assert st["liteca"]["streams"]["video"]["vk"].device.type == "cpu"
    y1 = cache_off.step_forward(
        x0 + 0.01,
        lambda z: z + 0.1,
        lambda z: z * 1.1,
        transformer_options={"sample_sigmas": sigmas, "sigmas": sigmas[1:2]},
    )
    assert y1.device == x0.device and torch.isfinite(y1).all()


def test_taylorseer_r1_extrapolation_and_full_history_only(fake_comfy) -> None:
    sigmas = torch.tensor([1.0, 0.8, 0.7, 0.5, 0.3, 0.15, 0.0])

    class _StepResBlock(torch.nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            self.idx = idx

        def forward(self, h, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
            if self.idx == 0:
                return h
            cur_s = float(transformer_options["sigmas"].flatten()[0].item())
            # Exact linear residual trajectory in sigma: R(s) = 1.0 + 2.0 * (1.0 - s)
            return h + (1.0 + 2.0 * (1.0 - cur_s))

    class _LinDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_StepResBlock(0), _StepResBlock(1)])

        def rope_freqs(self, pos_ids, device):
            return pos_ids

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            for blk in self.blocks:
                h = blk(h, t_emb, mod_segments, None, transformer_options=transformer_options)
            return h

    dm = _LinDM()
    layout = _FakeLayout(seq_len=12, vid_start=8)
    cache = install_dense_step_cache(
        dm,
        thresh=10.0,
        warmup_steps=2,
        tail_steps=1,
        max_consecutive_skips=1,
        total_steps=6,
        mode="taylorseer_r1",
        video_damping=0.5,
        audio_damping=0.25,
    )
    try:
        x = torch.zeros(12, 4)
        # Step 0 (sigma=1.0 -> R0=1.0), Step 1 (sigma=0.8 -> R1=1.4): both full
        _ = dm._run_blocks(x.clone(), None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[0:1]})
        _ = dm._run_blocks(x.clone(), None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[1:2]})
        # Step 2 (sigma=0.7): ratio = (0.7 - 0.8)/(0.8 - 1.0) = 0.5; delta_R = 0.4
        # text [0:4] -> 1.4, audio [4:8] -> 1.4 + 0.25*0.5*0.4 = 1.45, video [8:12] -> 1.4 + 0.5*0.5*0.4 = 1.5
        y2 = dm._run_blocks(x.clone(), None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[2:3]})
        assert torch.allclose(y2[0:4], torch.full((4, 4), 1.4))
        assert torch.allclose(y2[4:8], torch.full((4, 4), 1.45))
        assert torch.allclose(y2[8:12], torch.full((4, 4), 1.5))

        # Step 3 (sigma=0.5): consec_skips==1 forces full run (R3=2.0), prev anchor MUST remain sigma=0.8 (R1=1.4), NOT skipped sigma=0.7!
        _ = dm._run_blocks(x.clone(), None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[3:4]})
        st = next(iter(cache._tls.states.values()))
        assert abs(st["taylor"]["prev_sigma"] - 0.8) < 1e-6
        assert abs(st["taylor"]["last_sigma"] - 0.5) < 1e-6

        # Weight epoch bump clears taylor state on next step (step 4 -> non-final, starts fresh anchor without skipping)
        dm._orbit_weight_epoch += 1
        _ = dm._run_blocks(x.clone(), None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[4:5]})
        assert st["taylor"]["prev_res"] is None
        assert cache.stats.steps_cached == 1
    finally:
        cache.uninstall()


def test_taylorseer_r1_hybrid_audio_only_and_chunked(fake_comfy) -> None:
    sigmas = torch.tensor([1.0, 0.8, 0.7, 0.5, 0.3, 0.0])

    class _StepResBlock(torch.nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            self.idx = idx

        def forward(self, h, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
            if self.idx == 0:
                return h
            cur_s = float(transformer_options["sigmas"].flatten()[0].item())
            return h + (1.0 + 2.0 * (1.0 - cur_s))

    class _LinDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_StepResBlock(0), _StepResBlock(1)])

        def rope_freqs(self, pos_ids, device):
            return pos_ids

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            for blk in self.blocks:
                h = blk(h, t_emb, mod_segments, None, transformer_options=transformer_options)
            return h

    # Audio-only damping (video_damping=0.0): stores only audio slice and leaves text+video exact K0
    dm = _LinDM()
    layout = _FakeLayout(seq_len=1280, vid_start=12)
    cache = install_dense_step_cache(
        dm,
        thresh=10.0,
        warmup_steps=2,
        tail_steps=1,
        max_consecutive_skips=1,
        total_steps=5,
        mode="taylorseer_r1",
        video_damping=0.0,
        audio_damping=0.25,
    )
    try:
        x = torch.zeros(1280, 4)
        _ = dm._run_blocks(x.clone(), None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[0:1]})
        _ = dm._run_blocks(x.clone(), None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[1:2]})
        st = next(iter(cache._tls.states.values()))
        assert isinstance(st["taylor"]["prev_res"], dict)
        assert list(st["taylor"]["prev_res"].keys()) == ["audio"]
        y2 = dm._run_blocks(x.clone(), None, None, layout, {"sample_sigmas": sigmas, "sigmas": sigmas[2:3]})
        assert torch.allclose(y2[0:4], torch.full((4, 4), 1.4))
        assert torch.allclose(y2[4:12], torch.full((8, 4), 1.45))
        assert torch.allclose(y2[12:1280], torch.full((1268, 4), 1.4))
    finally:
        cache.uninstall()

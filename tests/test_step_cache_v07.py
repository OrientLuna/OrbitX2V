"""Unit tests for Phase 3 v0.7.0 Prefetch-Coupled Dual-Stream AV StepCache & telemetry."""

from __future__ import annotations

import sys
import types

import torch
import pytest

from orbit_x2v.dense.step_cache import DenseStepCache, install_dense_step_cache
from orbit_x2v.dense.streaming import FixedSlotBlockStreamer
from orbit_x2v.perf_telemetry import clear_perf_history, get_last_perf_line


@pytest.fixture
def fake_minimax_env(monkeypatch) -> None:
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


class _ToyBlock(torch.nn.Module):
    def __init__(self, hidden: int = 16, idx: int = 0) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(hidden) * (0.02 + 0.005 * idx))

    def forward(self, h, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
        return h + self.proj(torch.tanh(h))


class _ToyLayout:
    def __init__(self, vid_a: int = 0, vid_b: int = 12, aud_a: int = 12, aud_b: int = 16) -> None:
        self.position_ids = torch.zeros(aud_b, 3)
        self.segments = [(vid_a, vid_b, "video"), (aud_a, aud_b, "audio")]


class _ToyDM(torch.nn.Module):
    def __init__(self, n_blocks: int = 6, hidden: int = 16) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_ToyBlock(hidden, i) for i in range(n_blocks)])

    def rope_freqs(self, pos_ids, device):
        return pos_ids.to(device)

    def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
        for blk in self.blocks:
            h = blk(h, t_emb, mod_segments, None, transformer_options=transformer_options)
        return h


def test_prefetch_coupled_streamer_suppresses_h2d_and_matches_exact(fake_minimax_env) -> None:
    clear_perf_history()
    dm = _ToyDM(n_blocks=6, hidden=16)
    # CPU streamer keeping 1 block on "device" and streaming blocks[1..5]
    streamer = FixedSlotBlockStreamer(dm, keep_gpu_blocks=1, device="cpu", pin_host=False)
    layout = _ToyLayout(0, 12, 12, 16)
    sigmas = torch.linspace(1.0, 0.0, 7)

    x_in = torch.ones((1, 16, 16), dtype=torch.float32)
    t_emb = torch.zeros((1, 16))
    mod_segs = [(0, 12, 0), (12, 16, 1)]

    with install_dense_step_cache(
        dm,
        thresh=0.5,
        warmup_steps=1,
        tail_steps=0,
        max_consecutive_skips=2,
        total_steps=6,
        auto_distilled_guard=False,
    ) as sc:
        outs = []
        for s in range(6):
            opts = {"sample_sigmas": sigmas, "sigmas": sigmas[s : s + 1]}
            outs.append(dm._run_blocks(x_in.clone(), t_emb, mod_segs, layout, opts))
        stats = sc.stats

    assert stats.steps_cached >= 2
    assert stats.h2d_bytes_suppressed > 0
    assert stats.streamed_blocks_suppressed >= 5 * stats.steps_cached
    assert stats.h2d_bytes_committed > 0
    assert stats.miss_sync_ms >= 0.0
    # Static input -> cached steps match step-0 output identically (numerical equivalence)
    assert torch.max(torch.abs(outs[1] - outs[0])).item() == 0.0
    perf_line = get_last_perf_line("step_cache") or ""
    assert "[orbit:perf] stage=step_cache fast_path=ON" in perf_line
    assert "h2d_saved_mib=" in perf_line
    streamer.close()


def test_dual_stream_av_veto_and_audio_denom_floor() -> None:
    dm = _ToyDM(n_blocks=4, hidden=16)
    sc = DenseStepCache(dm, thresh=0.25, audio_thresh=0.10, audio_denom_floor=1e-2, warmup_steps=1, tail_steps=0, total_steps=10)
    layout = _ToyLayout(0, 12, 12, 16)
    sigmas = torch.linspace(1.0, 0.0, 11)

    # Step 0: prime cache with audio magnitude ~1.0
    st, step_idx, total, in_tail, wsig = sc._prepare_step_state(dm, {"sample_sigmas": sigmas, "sigmas": sigmas[0:1]})
    b0_step0 = torch.ones((1, 16, 16), dtype=torch.float32)
    tail_step0 = b0_step0 * 1.1
    sc._commit_step(st, b0_step0.clone(), tail_step0, step_idx, total, wsig, layout=layout)

    # Step 1: video identical, audio strongly mutated -> audio MUST veto!
    b0_step1 = b0_step0.clone()
    b0_step1[:, 12:16, :] = 3.0
    st1, s1, _t1, tail1, w1 = sc._prepare_step_state(dm, {"sample_sigmas": sigmas, "sigmas": sigmas[1:2]})
    reused = sc._try_reuse_cached(st1, b0_step1, s1, tail1, w1, layout=layout)
    assert reused is None
    assert sc.stats.audio_veto_misses == 1
    assert sc.stats.fallback_reason == "audio_drift_guard"

    # Quiet audio below audio_denom_floor (1e-4 jitter on silence) must NOT blow up ratio -> skips cleanly!
    sc2 = DenseStepCache(dm, thresh=0.25, audio_thresh=0.10, audio_denom_floor=1e-2, warmup_steps=1, tail_steps=0, total_steps=10)
    b0_q0 = torch.ones((1, 16, 16), dtype=torch.float32)
    b0_q0[:, 12:16, :] = 1e-5
    stq, sq0, tq0, tailq0, wq0 = sc2._prepare_step_state(dm, {"sample_sigmas": sigmas, "sigmas": sigmas[0:1]})
    sc2._commit_step(stq, b0_q0.clone(), b0_q0.clone(), sq0, tq0, wq0, layout=layout)

    b0_q1 = b0_q0.clone()
    b0_q1[:, 12:16, :] = 5e-5  # 5x ratio if raw floor, but << audio_denom_floor=1e-2
    stq1, sq1, _tq1, tailq1, wq1 = sc2._prepare_step_state(dm, {"sample_sigmas": sigmas, "sigmas": sigmas[1:2]})
    reused_q = sc2._try_reuse_cached(stq1, b0_q1, sq1, tailq1, wq1, layout=layout)
    assert reused_q is not None
    assert sc2.stats.audio_veto_misses == 0


def test_distilled_short_step_guard_and_wan22_expert_isolation(fake_minimax_env) -> None:
    clear_perf_history()
    dm = _ToyDM(n_blocks=4, hidden=16)
    layout = _ToyLayout(0, 12, 12, 16)
    sigmas8 = torch.linspace(1.0, 0.0, 9)
    x_in = torch.ones((1, 16, 16))
    t_emb = torch.zeros((1, 16))
    mod_segs = [(0, 12, 0), (12, 16, 1)]

    with install_dense_step_cache(dm, thresh=0.5, warmup_steps=1, tail_steps=0, total_steps=8, auto_distilled_guard=True) as sc:
        for s in range(8):
            opts = {"sample_sigmas": sigmas8, "sigmas": sigmas8[s : s + 1]}
            _ = dm._run_blocks(x_in.clone(), t_emb, mod_segs, layout, opts)
        st = sc.stats

    assert st.steps_cached == 0
    assert st.fallback_reason == "distilled_short_step_guard"
    line = get_last_perf_line("step_cache") or ""
    assert "fast_path=OFF" in line
    assert "fallback=distilled_short_step_guard" in line

    # Wan2.2 dual-expert isolation: different dm instances produce distinct weight_sig
    dm_hi = _ToyDM(n_blocks=4, hidden=16)
    dm_lo = _ToyDM(n_blocks=4, hidden=16)
    sc_wan = DenseStepCache(dm_hi, thresh=0.5)
    assert sc_wan._current_weight_sig(dm_hi) != sc_wan._current_weight_sig(dm_lo)

    # Reusing the same handle cleanly resets previous run's guard/counters at next run step 0.
    clear_perf_history()
    sigmas10 = torch.linspace(1.0, 0.0, 11)
    with install_dense_step_cache(
        dm, thresh=0.5, warmup_steps=1, tail_steps=0, max_consecutive_skips=2, auto_distilled_guard=True
    ) as sc_reuse:
        for s in range(8):
            dm._run_blocks(x_in.clone(), t_emb, mod_segs, layout, {"sample_sigmas": sigmas8, "sigmas": sigmas8[s : s + 1]})
        assert "fallback=distilled_short_step_guard" in (get_last_perf_line("step_cache") or "")
        for s in range(10):
            dm._run_blocks(x_in.clone(), t_emb, mod_segs, layout, {"sample_sigmas": sigmas10, "sigmas": sigmas10[s : s + 1]})
        st_second = sc_reuse.stats
    assert st_second.steps_total == 10
    assert st_second.steps_cached > 0
    assert "fast_path=ON" in (get_last_perf_line("step_cache") or "")


def test_step_cache_uninstall_finally_and_step_forward_offload_timing(monkeypatch) -> None:
    """Verify StepCache uninstall always restores hooks on telemetry error & step_forward preserves _run_t0 and CPU offload."""

    class _Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones((4,)))

    class _DM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_Block(), _Block()])

    dm = _DM()
    sc = DenseStepCache(dm, thresh=0.5, warmup_steps=1, tail_steps=0, offload_cache_to_cpu=True)

    # Trigger telemetry failure inside step_forward/uninstall and verify uninstall cleans up.
    sc.install()
    monkeypatch.setattr(sc, "emit_perf_summary", lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with sc._lock:
        sc._stats.steps_total = 2
    with pytest.raises(RuntimeError, match="boom"):
        sc.uninstall()
    assert not sc._installed
    assert not getattr(sc._tls, "states", None)

    # Back-to-back generic step_forward requests preserve non-None _run_t0 after reset_stats.
    clear_perf_history()
    sc2 = DenseStepCache(dm, thresh=0.5, warmup_steps=1, tail_steps=0, offload_cache_to_cpu=True)
    sig4 = torch.linspace(1.0, 0.0, 5)
    for req in range(2):
        for s in range(4):
            out = sc2.step_forward(
                torch.zeros((1, 4)),
                lambda x: x + 1.0,
                lambda b0: b0 + 2.0,
                transformer_options={"sample_sigmas": sig4, "sigmas": sig4[s : s + 1]},
            )
            assert torch.allclose(out, torch.full((1, 4), 3.0))
            assert sc2._run_t0 is not None
            if s == 0:
                st_cur = next(iter(sc2._tls.states.values()))
                assert st_cur["prev_b0"].device.type == "cpu"
                assert st_cur["cached_residual"].device.type == "cpu"
        assert sc2.stats.steps_total == 4
        st_end = next(iter(sc2._tls.states.values()))
        assert st_end["prev_b0"] is None
        assert st_end["cached_residual"] is None

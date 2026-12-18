"""CPU unit tests for OrbitX2VFastVAEDecode capability detection, planning, and OOM backoff."""

from __future__ import annotations

import pytest
import torch

from orbit_x2v.vae_scheduler import (
    execute_fast_vae_decode,
    inspect_vae_capabilities,
    plan_fast_vae_candidates,
    unpack_video_latent,
)


class _MiniMaxH3VideoVAE:
    pass


class _TAEHV:
    taesd_decoder_name = "taeh3"


class _VideoVAE:
    pass


class _DummyPatcher:
    def __init__(self, free_bytes: int, model_bytes: int, resident: bool = False) -> None:
        self._free = free_bytes
        self._size = model_bytes
        self.current_device = "cuda:0" if resident else "cpu"

    def get_free_memory(self, _dev: object) -> int:
        return self._free

    def model_size(self) -> int:
        return self._size


class _FakeVAE:
    def __init__(
        self,
        *,
        fsm: object,
        handles_tiling: bool,
        latent_dim: int,
        latent_channels: int,
        sp_comp: int,
        t_comp: int,
        free_bytes: int = 15 * (1024**3),
        model_bytes: int = 1400 * (1024**2),
        oom_predicate: object = None,
    ) -> None:
        self.first_stage_model = fsm
        self.handles_tiling = handles_tiling
        self.latent_dim = latent_dim
        self.latent_channels = latent_channels
        self._sp = sp_comp
        self._t = t_comp
        self.device = "cuda:0"
        self.output_device = torch.device("cpu")
        self.vae_dtype = torch.bfloat16
        self.patcher = _DummyPatcher(free_bytes=free_bytes, model_bytes=model_bytes)
        self.calls: list[dict[str, object]] = []
        self._oom_predicate = oom_predicate

    def spacial_compression_decode(self) -> int:
        return self._sp

    def temporal_compression_decode(self) -> int:
        return self._t

    def memory_used_decode(self, shape: tuple[int, ...], _dtype: torch.dtype) -> int:
        return int(1200 * shape[2] * shape[3] * shape[4] * (8 * 8 * 8) * 2)

    def decode(self, samples: torch.Tensor) -> torch.Tensor:
        self.calls.append({"fn": "decode", "shape": tuple(samples.shape)})
        if callable(self._oom_predicate) and self._oom_predicate("decode", {}):
            raise RuntimeError("CUDA out of memory during decode")
        b, _c, t, h, w = samples.shape
        return torch.zeros((b, max(1, t * self._t - 7), h * self._sp, w * self._sp, 3), dtype=torch.float32)

    def decode_tiled(self, samples: torch.Tensor, **kwargs: object) -> torch.Tensor:
        self.calls.append({"fn": "decode_tiled", "kwargs": dict(kwargs)})
        if callable(self._oom_predicate) and self._oom_predicate("decode_tiled", kwargs):
            raise RuntimeError("CUDA out of memory during tiled decode")
        b, _c, t, h, w = samples.shape
        return torch.zeros((b, max(1, t * self._t - 7), h * self._sp, w * self._sp, 3), dtype=torch.float32)


def test_h3_and_tiny_vaes_never_tile_or_shrink_tiles_on_oom() -> None:
    h3_vae = _FakeVAE(
        fsm=_MiniMaxH3VideoVAE(),
        handles_tiling=True,
        latent_dim=3,
        latent_channels=24,
        sp_comp=16,
        t_comp=4,
        oom_predicate=lambda fn, _kw: fn == "decode",
    )
    cap = inspect_vae_capabilities(h3_vae)
    assert cap.family_kind == "h3_whole_clip"
    x = torch.zeros((1, 24, 27, 30, 52))
    with pytest.raises(RuntimeError, match="out of memory"):
        execute_fast_vae_decode(h3_vae, {"samples": x}, max_retries=3)
    assert len(h3_vae.calls) == 1
    assert h3_vae.calls[0]["fn"] == "decode"

    tiny_vae = _FakeVAE(
        fsm=_TAEHV(),
        handles_tiling=False,
        latent_dim=3,
        latent_channels=24,
        sp_comp=16,
        t_comp=4,
    )
    cap_tiny = inspect_vae_capabilities(tiny_vae)
    assert cap_tiny.family_kind == "approx_tiny"
    res = execute_fast_vae_decode(tiny_vae, {"samples": x})
    assert res.selected_candidate.mode == "whole_clip"
    assert res.images.ndim == 4


def test_ltx_prefers_full_spatial_over_512_tiling_and_recovers_from_oom() -> None:
    # Mimic LTX-2.5 1536x896 97f on 16GB GPU: tile_t >= 6 OOMs, tile_t == 4 succeeds cleanly.
    def _oom_pred(fn: str, kw: dict[str, object]) -> bool:
        if fn == "decode":
            return True
        return int(kw.get("tile_t") or 99) > 4

    ltx_vae = _FakeVAE(
        fsm=_VideoVAE(),
        handles_tiling=False,
        latent_dim=3,
        latent_channels=128,
        sp_comp=32,
        t_comp=8,
        free_bytes=int(15.48 * (1024**3)),
        model_bytes=int(1.4 * (1024**3)),
        oom_predicate=_oom_pred,
    )
    x = torch.zeros((1, 128, 13, 28, 48))
    cap, cands = plan_fast_vae_candidates(ltx_vae, x, strategy="auto", vram_reserve_gb=2.0)
    assert cap.family_kind == "video_3d_tileable"
    assert cands[0].mode == "tiled"  # skips doomed 20G whole_clip automatically
    assert cands[0].tile_px == 1536
    assert cands[0].tile_xy_lat == 48

    res = execute_fast_vae_decode(ltx_vae, {"samples": x}, strategy="auto", vram_reserve_gb=2.0, max_retries=3)
    assert res.oom_retries == 1
    assert res.selected_candidate.tile_xy_lat == 48
    assert res.selected_candidate.tile_t_lat == 4
    assert res.images.shape == (97, 896, 1536, 3)


def test_non_oom_exception_is_reraised_and_nested_av_unpacks_video() -> None:
    class _Nested:
        is_nested = True

        def __init__(self, vid: torch.Tensor, aud: torch.Tensor) -> None:
            self._t = (vid, aud)

        def unbind(self):
            return self._t

    unpacked, vid, was_nested = unpack_video_latent({"samples": _Nested(torch.zeros((1, 24, 6, 8, 8)), torch.zeros((1, 8, 2, 10)))})
    assert was_nested is True
    assert tuple(vid.shape) == (1, 24, 6, 8, 8)
    assert unpacked["samples"] is vid

    bad_vae = _FakeVAE(fsm=_VideoVAE(), handles_tiling=False, latent_dim=3, latent_channels=128, sp_comp=32, t_comp=8)

    def _boom(*_a, **_kw):
        raise ValueError("shape mismatch in custom VAE")

    bad_vae.decode_tiled = _boom  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="shape mismatch"):
        execute_fast_vae_decode(bad_vae, {"samples": torch.zeros((1, 128, 13, 28, 48))})


def test_fast_vae_decode_emits_structured_perf_telemetry(capsys) -> None:
    from orbit_x2v.perf_telemetry import clear_perf_history, get_last_perf_line

    clear_perf_history()
    x = torch.zeros((1, 128, 13, 28, 48))
    ltx_ok = _FakeVAE(fsm=_VideoVAE(), handles_tiling=False, latent_dim=3, latent_channels=128, sp_comp=32, t_comp=8)
    res_ok = execute_fast_vae_decode(
        ltx_ok,
        {"samples": x},
        strategy="auto",
        vram_reserve_gb=2.0,
        free_vram_override_bytes=15 * (1024**3),
    )
    assert "[orbit:perf] stage=vae_decode fast_path=ON" in res_ok.perf_line
    assert "fallback=none" in res_ok.perf_line
    assert get_last_perf_line("vae_decode") == res_ok.perf_line

    # Simulate OOM retry + spatial fallback -> must log fast_path=OFF and explicit fallback reason.
    ltx_fb = _FakeVAE(fsm=_VideoVAE(), handles_tiling=False, latent_dim=3, latent_channels=128, sp_comp=32, t_comp=8)
    calls = {"n": 0}

    def _oom_first(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("CUDA out of memory")
        return torch.zeros((1, 97, 896, 1536, 3))

    ltx_fb.decode_tiled = _oom_first  # type: ignore[method-assign]
    res_fb = execute_fast_vae_decode(
        ltx_fb,
        {"samples": x},
        strategy="low_vram",
        free_vram_override_bytes=6 * (1024**3),
    )
    assert "[orbit:perf] stage=vae_decode fast_path=OFF" in res_fb.perf_line
    assert "oom_retry:1" in res_fb.perf_line
    assert "spatial_fallback_chunk" in res_fb.perf_line
    captured = capsys.readouterr().out
    assert "[orbit:perf] stage=vae_decode" in captured


def test_empty_budget_orders_smallest_first_and_internal_fallback_and_oom_exhausted() -> None:
    from orbit_x2v.perf_telemetry import clear_perf_history, get_last_perf_line

    x = torch.zeros((1, 128, 13, 28, 48))
    ltx_tight = _FakeVAE(fsm=_VideoVAE(), handles_tiling=False, latent_dim=3, latent_channels=128, sp_comp=32, t_comp=8)
    _cap, cands = plan_fast_vae_candidates(
        ltx_tight,
        x,
        strategy="auto",
        vram_reserve_gb=2.0,
        free_vram_override_bytes=128 * (1024**2),
    )
    ests = [c.estimated_bytes for c in cands]
    assert ests == sorted(ests)

    # Internal ComfyUI vae.decode() OOM calling vae.decode_tiled() must be surfaced as fast_path=OFF.
    clear_perf_history()
    ltx_internal = _FakeVAE(fsm=_VideoVAE(), handles_tiling=False, latent_dim=3, latent_channels=128, sp_comp=32, t_comp=8)

    def _decode_that_calls_tiled(lat):
        return ltx_internal.decode_tiled(lat, tile_x=8, tile_y=8, overlap=2, tile_t=4, overlap_t=1)

    ltx_internal.decode = _decode_that_calls_tiled  # type: ignore[method-assign]
    res_int = execute_fast_vae_decode(
        ltx_internal,
        {"samples": x},
        strategy="whole_clip",
        free_vram_override_bytes=32 * (1024**3),
    )
    assert "fast_path=OFF" in res_int.perf_line
    assert "comfy_internal_oom_tiled" in res_int.perf_line

    # Exhausting OOM retries must still emit [orbit:perf] before re-raising.
    clear_perf_history()
    ltx_oom = _FakeVAE(fsm=_VideoVAE(), handles_tiling=False, latent_dim=3, latent_channels=128, sp_comp=32, t_comp=8)

    def _always_oom(*_a, **_kw):
        raise RuntimeError("CUDA out of memory")

    ltx_oom.decode_tiled = _always_oom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="out of memory"):
        execute_fast_vae_decode(
            ltx_oom,
            {"samples": x},
            strategy="low_vram",
            max_retries=1,
            free_vram_override_bytes=6 * (1024**3),
        )
    last_line = get_last_perf_line("vae_decode") or ""
    assert "fast_path=OFF" in last_line
    assert "oom_exhausted:2" in last_line

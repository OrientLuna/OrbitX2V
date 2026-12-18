"""Budget-aware adaptive VAE decode scheduler keeping ComfyUI single VRAM ownership."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import math
import time
from typing import Any

import torch


@dataclass(frozen=True)
class VaeCapability:
    """Detected decoder capabilities and tiling semantics."""

    family_kind: str  # "h3_whole_clip" | "approx_tiny" | "video_3d_tileable" | "image_or_other"
    supports_tiling: bool
    handles_internal_tiling: bool
    spatial_compression: int
    temporal_compression: int
    model_class: str


@dataclass(frozen=True)
class DecodeCandidate:
    """One concrete decode invocation candidate for OrbitX2VFastVAEDecode."""

    mode: str  # "whole_clip" | "tiled"
    tile_px: int | None = None
    overlap_px: int | None = None
    temporal_frames: int | None = None
    temporal_overlap_frames: int | None = None
    tile_xy_lat: int | None = None
    overlap_xy_lat: int | None = None
    tile_t_lat: int | None = None
    overlap_t_lat: int | None = None
    estimated_bytes: int = 0
    reason: str = ""


@dataclass
class FastDecodeResult:
    """Decoded video frames plus structured telemetry."""

    images: torch.Tensor
    capability: VaeCapability
    selected_candidate: DecodeCandidate
    attempted_candidates: list[dict[str, Any]] = field(default_factory=list)
    oom_retries: int = 0
    elapsed_s: float = 0.0
    was_nested_av: bool = False
    peak_vram_gib: float = 0.0
    perf_line: str = ""


def unpack_video_latent(samples: Any) -> tuple[dict[str, Any], torch.Tensor, bool]:
    """Unpack ComfyUI LATENT dict (including joint AV NestedTensor) to video-only LATENT dict."""
    if not isinstance(samples, dict) or "samples" not in samples:
        raise ValueError("Expected ComfyUI LATENT dictionary containing 'samples'")
    lat = samples["samples"]
    is_nested = bool(getattr(lat, "is_nested", False))
    if is_nested:
        vid = lat.unbind()[0]
        unpacked = dict(samples)
        unpacked["samples"] = vid
        return unpacked, vid, True
    return samples, lat, False


def inspect_vae_capabilities(vae: Any) -> VaeCapability:
    """Inspect a ComfyUI VAE wrapper without mutating weights or device residency."""
    fsm = getattr(vae, "first_stage_model", None)
    cls_name = type(fsm).__name__ if fsm is not None else type(vae).__name__
    cls_low = cls_name.lower()

    sp_comp = 8
    try:
        sc = vae.spacial_compression_decode()
        if isinstance(sc, (int, float)) and sc >= 1:
            sp_comp = int(sc)
    except Exception:
        pass

    t_comp = 4
    try:
        tc = vae.temporal_compression_decode()
        if isinstance(tc, (int, float)) and tc >= 1:
            t_comp = int(tc)
    except Exception:
        t_comp = 1 if int(getattr(vae, "latent_dim", 2) or 2) == 2 else 4

    handles_internal = bool(getattr(vae, "handles_tiling", False))
    latent_dim = int(getattr(vae, "latent_dim", 2) or 2)
    latent_ch = int(getattr(vae, "latent_channels", 0) or 0)

    if (
        "taehv" in cls_low
        or "taesd" in cls_low
        or "lighttae" in cls_low
        or hasattr(fsm, "taesd_decoder_name")
        or not callable(getattr(vae, "decode_tiled", None))
    ):
        return VaeCapability(
            family_kind="approx_tiny",
            supports_tiling=False,
            handles_internal_tiling=handles_internal,
            spatial_compression=sp_comp,
            temporal_compression=t_comp,
            model_class=cls_name,
        )

    if "minimaxh3" in cls_low or (handles_internal and latent_ch == 24):
        return VaeCapability(
            family_kind="h3_whole_clip",
            supports_tiling=False,
            handles_internal_tiling=True,
            spatial_compression=sp_comp,
            temporal_compression=t_comp,
            model_class=cls_name,
        )

    if latent_dim == 3:
        return VaeCapability(
            family_kind="video_3d_tileable",
            supports_tiling=True,
            handles_internal_tiling=handles_internal,
            spatial_compression=sp_comp,
            temporal_compression=t_comp,
            model_class=cls_name,
        )

    return VaeCapability(
        family_kind="image_or_other",
        supports_tiling=callable(getattr(vae, "decode_tiled", None)),
        handles_internal_tiling=handles_internal,
        spatial_compression=sp_comp,
        temporal_compression=t_comp,
        model_class=cls_name,
    )


def _to_latent_tile_dims(
    *,
    tile_px: int,
    overlap_px: int,
    temporal_frames: int,
    temporal_overlap_frames: int,
    cap: VaeCapability,
) -> tuple[int, int, int, int]:
    """Match ComfyUI VAEDecodeTiled pixel/frame -> latent unit conversion."""
    eff_ov_px = min(overlap_px, tile_px // 4) if tile_px < overlap_px * 4 else overlap_px
    eff_ov_t = min(temporal_overlap_frames, temporal_frames // 2) if temporal_frames < temporal_overlap_frames * 2 else temporal_overlap_frames
    tile_xy_lat = max(2, int(tile_px) // max(1, cap.spatial_compression))
    overlap_xy_lat = max(1, int(eff_ov_px) // max(1, cap.spatial_compression))
    tile_t_lat = max(2, int(temporal_frames) // max(1, cap.temporal_compression))
    overlap_t_lat = max(1, min(tile_t_lat // 2, max(1, int(eff_ov_t) // max(1, cap.temporal_compression))))
    return tile_xy_lat, overlap_xy_lat, tile_t_lat, overlap_t_lat


def _estimate_decode_bytes(
    vae: Any,
    shape: tuple[int, ...],
    *,
    tile_xy_lat: int | None = None,
    tile_t_lat: int | None = None,
    cap: VaeCapability,
) -> int:
    """Estimate decode VRAM activation bytes using ComfyUI VAE heuristics with safe clamping."""
    vae_dtype = getattr(vae, "vae_dtype", torch.bfloat16)
    shape_list = list(shape)
    if len(shape_list) == 5 and (tile_xy_lat is not None or tile_t_lat is not None):
        if tile_t_lat is not None:
            shape_list[2] = min(shape_list[2], int(tile_t_lat))
        if tile_xy_lat is not None:
            shape_list[3] = min(shape_list[3], int(tile_xy_lat))
            shape_list[4] = min(shape_list[4], int(tile_xy_lat))
    bounded = tuple(shape_list)

    mem_fn = getattr(vae, "memory_used_decode", None)
    if callable(mem_fn):
        try:
            est = int(mem_fn(bounded, vae_dtype))
            if est > 0:
                return est
        except Exception:
            pass

    if len(bounded) == 5:
        b, c, t_l, h_l, w_l = bounded
        return int(max(1, b) * max(1, t_l) * max(1, h_l) * max(1, w_l) * max(1, c) * 2048)
    return int(math.prod(bounded) * 1024)


def _is_resident_on_device(vae: Any) -> bool:
    patcher = getattr(vae, "patcher", None)
    dev = getattr(vae, "device", None)
    if patcher is None or dev is None:
        return False
    return getattr(patcher, "current_device", None) == dev


def _vae_weight_bytes(vae: Any) -> int:
    patcher = getattr(vae, "patcher", None)
    if patcher is None:
        return 0
    fn = getattr(patcher, "model_size", None)
    if callable(fn):
        try:
            return max(0, int(fn()))
        except Exception:
            return 0
    return 0


def _free_device_vram_bytes(vae: Any) -> int:
    dev = getattr(vae, "device", None)
    patcher = getattr(vae, "patcher", None)
    if patcher is not None and dev is not None and callable(getattr(patcher, "get_free_memory", None)):
        try:
            return max(0, int(patcher.get_free_memory(dev)))
        except Exception:
            pass
    if torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info(dev if (dev is not None and getattr(dev, "type", None) == "cuda") else None)
            return int(free_b)
        except Exception:
            pass
    return 12 * (1024**3)


def plan_fast_vae_candidates(
    vae: Any,
    vid_tensor: torch.Tensor,
    *,
    strategy: str = "auto",
    vram_reserve_gb: float = 2.0,
    free_vram_override_bytes: int | None = None,
) -> tuple[VaeCapability, list[DecodeCandidate]]:
    """Plan ordered decode candidates favoring full-spatial temporal chunking over small spatial tiles."""
    cap = inspect_vae_capabilities(vae)
    shape = tuple(int(x) for x in vid_tensor.shape)

    if cap.family_kind in ("h3_whole_clip", "approx_tiny") or len(shape) != 5 or not cap.supports_tiling:
        est = _estimate_decode_bytes(vae, shape, cap=cap)
        return cap, [DecodeCandidate(mode="whole_clip", estimated_bytes=est, reason=f"{cap.family_kind}_native")]

    b, _c, t_lat, h_lat, w_lat = shape
    img_w = w_lat * cap.spatial_compression
    img_h = h_lat * cap.spatial_compression
    full_span = max(img_w, img_h)
    align_sp = max(32, cap.spatial_compression)
    full_tile_px = max(align_sp, math.ceil(full_span / align_sp) * align_sp)

    if strategy == "whole_clip":
        est = _estimate_decode_bytes(vae, shape, cap=cap)
        fb_xy, fb_ov_xy, fb_t, fb_ov_t = _to_latent_tile_dims(
            tile_px=min(full_tile_px, 512),
            overlap_px=64,
            temporal_frames=32,
            temporal_overlap_frames=8,
            cap=cap,
        )
        return cap, [
            DecodeCandidate(mode="whole_clip", estimated_bytes=est, reason="explicit_whole_clip"),
            DecodeCandidate(
                mode="tiled",
                tile_px=min(full_tile_px, 512),
                overlap_px=64,
                temporal_frames=32,
                temporal_overlap_frames=8,
                tile_xy_lat=fb_xy,
                overlap_xy_lat=fb_ov_xy,
                tile_t_lat=fb_t,
                overlap_t_lat=fb_ov_t,
                estimated_bytes=_estimate_decode_bytes(vae, shape, tile_xy_lat=fb_xy, tile_t_lat=fb_t, cap=cap),
                reason="whole_clip_oom_fallback",
            ),
        ]

    free_bytes = int(free_vram_override_bytes) if free_vram_override_bytes is not None else _free_device_vram_bytes(vae)
    unloaded_weights = 0 if _is_resident_on_device(vae) else _vae_weight_bytes(vae)
    out_dev = getattr(vae, "output_device", torch.device("cpu"))
    out_frames = max(1, t_lat * cap.temporal_compression)
    out_buf_bytes = (b * out_frames * img_h * img_w * 3 * 4) if str(out_dev) != "cpu" else 0
    reserve_bytes = int(max(0.5, float(vram_reserve_gb)) * (1024**3))
    usable_bytes = max(512 * (1024**2), free_bytes - unloaded_weights - out_buf_bytes - reserve_bytes)

    # Gate 1A measured ~1.20x headroom needed over ComfyUI memory_used_decode for LTX BF16 peak.
    safety_mult = 1.25
    candidates: list[DecodeCandidate] = []

    est_whole = _estimate_decode_bytes(vae, shape, cap=cap)
    if strategy in ("auto", "prefer_full_spatial") and int(est_whole * safety_mult) <= usable_bytes:
        candidates.append(DecodeCandidate(mode="whole_clip", estimated_bytes=est_whole, reason="fits_whole_clip_budget"))

    temporal_ladder = [64, 48, 32, 24, 16] if strategy != "low_vram" else [32, 24, 16]
    spatial_ladder = [full_tile_px]
    for s_px in (1024, 768, 512):
        aligned = max(align_sp, (s_px // align_sp) * align_sp)
        if aligned < full_tile_px and aligned not in spatial_ladder:
            spatial_ladder.append(aligned)
    if strategy == "low_vram":
        spatial_ladder = [s for s in spatial_ladder if s <= 1024] or [full_tile_px]

    seen_keys: set[tuple[Any, ...]] = set()
    budget_cands: list[DecodeCandidate] = []
    smaller_cands: list[DecodeCandidate] = []

    for s_px in spatial_ladder:
        ov_sp = 64 if s_px >= 512 else 32
        for t_px in temporal_ladder:
            ov_t = max(8, min(16, t_px // 4))
            xy_lat, ov_xy_lat, t_l, ov_t_l = _to_latent_tile_dims(
                tile_px=s_px,
                overlap_px=ov_sp,
                temporal_frames=t_px,
                temporal_overlap_frames=ov_t,
                cap=cap,
            )
            est = _estimate_decode_bytes(vae, shape, tile_xy_lat=xy_lat, tile_t_lat=t_l, cap=cap)
            key = ("tiled", xy_lat, ov_xy_lat, t_l, ov_t_l)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            cand = DecodeCandidate(
                mode="tiled",
                tile_px=s_px,
                overlap_px=ov_sp,
                temporal_frames=t_px,
                temporal_overlap_frames=ov_t,
                tile_xy_lat=xy_lat,
                overlap_xy_lat=ov_xy_lat,
                tile_t_lat=t_l,
                overlap_t_lat=ov_t_l,
                estimated_bytes=est,
                reason=("full_spatial_temporal_chunk" if s_px == full_tile_px else "spatial_fallback_chunk"),
            )
            if int(est * safety_mult) <= usable_bytes:
                budget_cands.append(cand)
            else:
                smaller_cands.append(cand)

    # Sort fallback strictly by decreasing estimated_bytes so OOM retries never retry a larger footprint.
    if budget_cands:
        candidates.extend(budget_cands)
        min_budget_est = min(c.estimated_bytes for c in budget_cands)
        tail = sorted((c for c in smaller_cands if c.estimated_bytes < min_budget_est), key=lambda c: -c.estimated_bytes)
        candidates.extend(tail)
    else:
        # When nothing fits usable_bytes, probe smallest-footprint candidate first so bounded retries stand a chance.
        candidates.extend(sorted(smaller_cands, key=lambda c: c.estimated_bytes))

    # Keep strictly shrinking footprints after budget candidates, or preserve ascending order if none fit budget.
    if budget_cands or any(c.mode == "whole_clip" for c in candidates):
        deduped: list[DecodeCandidate] = []
        min_seen_est: int | None = None
        for c in candidates:
            if min_seen_est is None or c.estimated_bytes < min_seen_est:
                deduped.append(c)
                min_seen_est = c.estimated_bytes
        return cap, deduped
    deduped_asc: list[DecodeCandidate] = []
    seen_est: set[int] = set()
    for c in candidates:
        if c.estimated_bytes not in seen_est:
            deduped_asc.append(c)
            seen_est.add(c.estimated_bytes)
    return cap, deduped_asc


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", MemoryError)):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def _cuda_device_for_vae(vae: Any) -> torch.device | None:
    dev = getattr(vae, "device", None)
    if isinstance(dev, str):
        try:
            dev = torch.device(dev)
        except Exception:
            return None
    if getattr(dev, "type", None) == "cuda":
        return dev
    return None


def _current_cuda_peak_gib(dev: torch.device | None) -> float:
    if not torch.cuda.is_available() or dev is None:
        return 0.0
    try:
        return round(max(torch.cuda.max_memory_allocated(dev), torch.cuda.memory_allocated(dev)) / float(1024**3), 3)
    except Exception:
        return 0.0


def _classify_vae_perf(
    cap: VaeCapability,
    cand: DecodeCandidate,
    oom_retries: int,
    *,
    internal_fallback: bool = False,
) -> tuple[bool, str]:
    """Classify whether VAE decode stayed on optimal fast-path and explain any fallback."""
    if cand.reason == "approx_tiny_native":
        if oom_retries == 0 and not internal_fallback:
            return True, "none"
        parts = [p for p in (f"oom_retry:{oom_retries}" if oom_retries > 0 else "", "comfy_internal_oom_tiled" if internal_fallback else "") if p]
        return False, "+".join(parts)
    is_fast_cand = cand.mode == "whole_clip" or cand.reason == "full_spatial_temporal_chunk"
    reasons: list[str] = []
    if oom_retries > 0:
        reasons.append(f"oom_retry:{oom_retries}")
    if internal_fallback:
        reasons.append("comfy_internal_oom_tiled")
    if cand.reason in ("spatial_fallback_chunk", "whole_clip_oom_fallback"):
        reasons.append(cand.reason)
    if is_fast_cand and not reasons:
        return True, "none"
    return False, "+".join(reasons) if reasons else (cand.reason or "fallback")


def execute_fast_vae_decode(
    vae: Any,
    samples: Any,
    *,
    strategy: str = "auto",
    vram_reserve_gb: float = 2.0,
    max_retries: int = 3,
    free_vram_override_bytes: int | None = None,
) -> FastDecodeResult:
    """Decode video latents via ComfyUI VAE public methods with bounded adaptive OOM backoff."""
    from .perf_telemetry import emit_perf_line

    t0 = time.perf_counter()
    cuda_dev = _cuda_device_for_vae(vae)
    if torch.cuda.is_available() and cuda_dev is not None:
        try:
            torch.cuda.reset_peak_memory_stats(cuda_dev)
        except Exception:
            pass
    _vid_dict, vid_tensor, was_nested = unpack_video_latent(samples)
    cap, candidates = plan_fast_vae_candidates(
        vae,
        vid_tensor,
        strategy=strategy,
        vram_reserve_gb=vram_reserve_gb,
        free_vram_override_bytes=free_vram_override_bytes,
    )

    max_attempts = 1 if cap.family_kind in ("h3_whole_clip", "approx_tiny") else max(1, int(max_retries) + 1)
    run_candidates = candidates[:max_attempts]
    attempted: list[dict[str, Any]] = []
    oom_retries = 0

    for idx, cand in enumerate(run_candidates):
        is_last = idx == len(run_candidates) - 1
        rec: dict[str, Any] = {
            "attempt": idx,
            "mode": cand.mode,
            "tile_px": cand.tile_px,
            "temporal_frames": cand.temporal_frames,
            "tile_xy_lat": cand.tile_xy_lat,
            "tile_t_lat": cand.tile_t_lat,
            "estimated_gib": round(cand.estimated_bytes / float(1024**3), 3),
            "reason": cand.reason,
        }
        internal_fallback = False
        try:
            with torch.inference_mode():
                if cand.mode == "whole_clip":
                    orig_decode_tiled = getattr(vae, "decode_tiled", None)
                    if callable(orig_decode_tiled) and cap.family_kind not in ("h3_whole_clip", "approx_tiny"):
                        def _spy_decode_tiled(*args, **kwargs):
                            nonlocal internal_fallback
                            internal_fallback = True
                            return orig_decode_tiled(*args, **kwargs)
                        vae.decode_tiled = _spy_decode_tiled  # type: ignore[method-assign]
                        try:
                            images = vae.decode(vid_tensor)
                        finally:
                            vae.decode_tiled = orig_decode_tiled  # type: ignore[method-assign]
                    else:
                        images = vae.decode(vid_tensor)
                else:
                    images = vae.decode_tiled(
                        vid_tensor,
                        tile_x=cand.tile_xy_lat,
                        tile_y=cand.tile_xy_lat,
                        overlap=cand.overlap_xy_lat,
                        tile_t=cand.tile_t_lat,
                        overlap_t=cand.overlap_t_lat,
                    )
            if images.ndim == 5:
                images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
            rec["ok"] = True
            if internal_fallback:
                rec["internal_fallback"] = True
            attempted.append(rec)
            elapsed_s = round(time.perf_counter() - t0, 3)
            peak_gib = _current_cuda_peak_gib(cuda_dev)
            fast_path, fb_reason = _classify_vae_perf(cap, cand, oom_retries, internal_fallback=internal_fallback)
            perf_line = emit_perf_line(
                "vae_decode",
                fast_path=fast_path,
                backend=f"{cap.family_kind}:{cand.mode}",
                fallback=fb_reason,
                tile_px=cand.tile_px if cand.tile_px is not None else "full",
                temporal_frames=cand.temporal_frames if cand.temporal_frames is not None else "all",
                oom_retries=oom_retries,
                peak_vram_gib=peak_gib,
                elapsed_s=elapsed_s,
            )
            return FastDecodeResult(
                images=images,
                capability=cap,
                selected_candidate=cand,
                attempted_candidates=attempted,
                oom_retries=oom_retries,
                elapsed_s=elapsed_s,
                was_nested_av=was_nested,
                peak_vram_gib=peak_gib,
                perf_line=perf_line,
            )
        except Exception as exc:
            if not _is_oom_error(exc):
                raise
            oom_retries += 1
            rec["ok"] = False
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            attempted.append(rec)
            if is_last:
                elapsed_s = round(time.perf_counter() - t0, 3)
                peak_gib = _current_cuda_peak_gib(cuda_dev)
                emit_perf_line(
                    "vae_decode",
                    fast_path=False,
                    backend=f"{cap.family_kind}:{cand.mode}",
                    fallback=f"oom_exhausted:{oom_retries}",
                    tile_px=cand.tile_px if cand.tile_px is not None else "full",
                    temporal_frames=cand.temporal_frames if cand.temporal_frames is not None else "all",
                    oom_retries=oom_retries,
                    peak_vram_gib=peak_gib,
                    elapsed_s=elapsed_s,
                )
                raise
        # Clean up outside except block so the failed frame + CUDA tensors are released before next attempt.
        try:
            import comfy.model_management as mm  # type: ignore

            mm.soft_empty_cache()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    raise RuntimeError("No VAE decode candidates generated")

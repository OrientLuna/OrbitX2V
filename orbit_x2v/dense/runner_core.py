"""ComfyUI-free pure helpers extracted from orbit_x2v.dense.runner."""

from __future__ import annotations

from typing import Any, Sequence


def _align_h3_ref_frame_count(n: int) -> int:
    """Snap a decoded reference video frame count down to MiniMax-H3's ``17k+5`` grid."""
    count = int(n)
    if count < 5:
        raise ValueError(
            f"MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps), got {count}."
        )
    while count % 17 != 5:
        count -= 1
    return count


def _align_h3_target_frame_count(length: int) -> int:
    """Snap target output frame count up to MiniMax-H3's ``17k+5`` grid."""
    count = max(5, int(length))
    while count % 17 != 5:
        count += 1
    return count


def _select_video_stream(streams: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    vid_streams = [s for s in streams if s.get("codec_type") == "video"]
    non_attached = [s for s in vid_streams if not (s.get("disposition") or {}).get("attached_pic")]
    pool = non_attached or vid_streams
    if not pool:
        return None
    for s in pool:
        if (s.get("disposition") or {}).get("default"):
            return s
    return pool[0]


def _video_rotation_swaps_dims(stream: dict[str, Any]) -> bool:
    rot = None
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            rot = int(round(float(tags["rotate"])))
        except (TypeError, ValueError):
            rot = None
    if rot is None:
        for sd in stream.get("side_data_list") or ():
            if "rotation" in sd:
                try:
                    rot = int(round(float(sd["rotation"])))
                    break
                except (TypeError, ValueError):
                    pass
    if rot is None:
        return False
    return (abs(rot) % 180) == 90


def resolve_stage_reserve_vram_gb(
    total_vram_gb: float,
    vram_budget_gb: float,
    *,
    stage: int = 2,
    stage1_vram_budget_gb: float | None = None,
    runtime_paradigm: str | None = None,
) -> float:
    """Compute ComfyUI `reserve_vram` in GiB, giving Stage-1 32B Qwen3-VL extra headroom on physical 16G GPUs."""
    if runtime_paradigm == "uma_resident":
        return 0.0
    total = float(total_vram_gb)
    budget = float(vram_budget_gb)
    if total <= 0.0:
        return 0.0

    if stage == 1:
        min_eff = min(max(2.0, total * 0.45), 8.0)
        if stage1_vram_budget_gb is not None:
            effective = max(min_eff, float(stage1_vram_budget_gb) - 0.5)
            return round(max(0.0, total - effective), 3)
        if budget >= 40.0 and total <= budget + 1.0:
            return 0.0
        effective = max(min_eff, budget - 0.8) if budget > 0 else total
        if total <= 20.0 or budget <= 18.0:
            headroom = 3.5 if total >= 12.0 else min(3.5, total * 0.25)
            effective = min(effective, max(min_eff, total - headroom))
        return round(max(0.0, total - effective), 3)

    if budget >= 40.0 and total <= budget + 1.0:
        return 0.0
    if budget <= 0.0:
        return 0.0
    min_eff = min(max(2.0, total * 0.45), 8.0)
    effective = max(min_eff, budget - 0.8)
    return round(max(0.0, total - effective), 3)

"""Dynamic memory & quantization admission planning across Stage-1/2/3 boundaries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

MIB = 1024 * 1024
GIB = 1024**3


@dataclass(frozen=True)
class StageMemorySnapshot:
    """Observed GPU and host memory state before entering a pipeline stage."""

    device_total_bytes: int
    driver_free_bytes: int
    loaded_self_bytes: int
    loaded_other_bytes: int
    host_available_bytes: int
    is_unified_memory: bool = False
    aimdo_active: bool = False


@dataclass(frozen=True)
class StageAdmissionPlan:
    """Computed admission, eviction, and delegation decision for a pipeline stage."""

    stage: str
    target_free_bytes: int
    needs_eviction: bool
    estimated_need_bytes: int
    headroom_bytes: int
    effective_budget_bytes: int
    reason: str
    delegate_aimdo: bool = False


def compute_stage_headroom_bytes(effective_budget_bytes: int, headroom_bytes: int | None = None) -> int:
    """Return bounded allocator headroom without hardcoding VRAM tier switches."""
    if headroom_bytes is not None:
        return max(0, int(headroom_bytes))
    budget = max(0, int(effective_budget_bytes))
    if budget <= 0:
        return 512 * MIB
    return int(max(512 * MIB, min(2 * GIB, int(round(0.08 * budget)))))


def plan_stage2_admission(
    snapshot: StageMemorySnapshot,
    *,
    dit_resident_bytes: int,
    activation_reserve_bytes: int,
    is_quantized_dm: bool = False,
    orbit_streamer_owns_weights: bool = False,
    policy_mode: str = "auto",
    max_vram_bytes: int | None = None,
    headroom_bytes: int | None = None,
) -> StageAdmissionPlan:
    """Decide Stage-2 co-residency, targeted eviction (`target_free_bytes`), and `aimdo` ownership."""
    req_policy = str(policy_mode or "auto").strip().lower()
    if snapshot.is_unified_memory:
        effective_budget = max(0, int(snapshot.host_available_bytes))
        if max_vram_bytes is not None and int(max_vram_bytes) > 0:
            effective_budget = min(effective_budget, int(max_vram_bytes)) if effective_budget > 0 else int(max_vram_bytes)
    else:
        effective_budget = max(0, int(snapshot.device_total_bytes))
        if max_vram_bytes is not None and int(max_vram_bytes) > 0:
            effective_budget = min(effective_budget, int(max_vram_bytes)) if effective_budget > 0 else int(max_vram_bytes)

    eff_headroom = compute_stage_headroom_bytes(effective_budget, headroom_bytes)
    dit_bytes = max(0, int(dit_resident_bytes))
    self_loaded = max(0, int(snapshot.loaded_self_bytes))
    other_loaded = max(0, int(snapshot.loaded_other_bytes))
    act_bytes = max(0, int(activation_reserve_bytes))
    delta_dit = max(0, dit_bytes - self_loaded)
    estimated_need = delta_dit + act_bytes + eff_headroom
    total_working_set = other_loaded + max(dit_bytes, self_loaded) + act_bytes + eff_headroom

    host_avail = int(snapshot.host_available_bytes)
    delegate_aimdo = bool(
        snapshot.aimdo_active
        and not is_quantized_dm
        and not orbit_streamer_owns_weights
        and not snapshot.is_unified_memory
        and (host_avail <= 0 or host_avail >= max(dit_bytes, 4 * GIB))
    )

    # free_memory() takes an absolute target, even when a policy cap is
    # smaller than the physical pool. Evict only reclaimable prior models.
    free = max(0, int(snapshot.driver_free_bytes))
    excess = max(0, total_working_set - effective_budget) if effective_budget else 0
    if snapshot.is_unified_memory and req_policy != "low_memory":
        # host_available is already net of resident allocations.
        shortage = max(0, estimated_need - host_avail) if host_avail > 0 else 0
        if max_vram_bytes and max_vram_bytes > 0:
            shortage = max(shortage, total_working_set - max_vram_bytes)
        needs_evict = other_loaded > 0 and shortage > 0
        target_free = free + min(other_loaded, shortage) if needs_evict else 0
        return StageAdmissionPlan(
            stage="stage2",
            target_free_bytes=int(target_free),
            needs_eviction=needs_evict,
            estimated_need_bytes=int(estimated_need),
            headroom_bytes=int(eff_headroom),
            effective_budget_bytes=int(effective_budget),
            reason="uma_pressure_evict" if needs_evict else "uma_single_pool_resident",
            delegate_aimdo=delegate_aimdo,
        )

    if req_policy == "low_memory":
        needs_evict = other_loaded > 0
        target_free = free + other_loaded if needs_evict else 0
        return StageAdmissionPlan(
            stage="stage2",
            target_free_bytes=int(target_free),
            needs_eviction=needs_evict,
            estimated_need_bytes=int(estimated_need),
            headroom_bytes=int(eff_headroom),
            effective_budget_bytes=int(effective_budget),
            reason="low_memory_policy_evict_prior_stage" if needs_evict else "low_memory_no_other_models",
            delegate_aimdo=delegate_aimdo,
        )

    exceeds_driver_free = estimated_need > max(0, int(snapshot.driver_free_bytes))
    exceeds_budget = effective_budget > 0 and total_working_set > effective_budget
    needs_evict = bool(other_loaded > 0 and (exceeds_driver_free or exceeds_budget))
    if needs_evict:
        target_free = max(estimated_need, free + min(other_loaded, excess))
        reason = "insufficient_headroom_for_co_residency"
    else:
        target_free = 0
        reason = "co_residency_fits_budget"

    return StageAdmissionPlan(
        stage="stage2",
        target_free_bytes=int(target_free),
        needs_eviction=needs_evict,
        estimated_need_bytes=int(estimated_need),
        headroom_bytes=int(eff_headroom),
        effective_budget_bytes=int(effective_budget),
        reason=reason,
        delegate_aimdo=delegate_aimdo,
    )


def should_eager_unload_stage1_clip(
    *,
    unload_mode: str,
    clip_estimated_bytes: int,
    effective_vram_bytes: int,
    is_unified_memory: bool = False,
    stage1_vae_headroom_bytes: int = int(2.5 * GIB),
) -> tuple[bool, str]:
    """Decide whether Stage-1 should eagerly offload CLIP immediately after each encode."""
    mode = str(unload_mode or "auto").strip().lower()
    if mode == "always":
        return True, "explicit_always_per_encode"
    if mode == "never":
        return False, "explicit_never"
    if mode == "stage_end":
        return False, "deferred_to_stage2_admission"
    if is_unified_memory:
        return False, "uma_resident_retain"

    vram_b = max(0, int(effective_vram_bytes))
    clip_b = max(0, int(clip_estimated_bytes))
    vae_headroom = max(0, int(stage1_vae_headroom_bytes))
    if vram_b > 0 and clip_b > 0 and (clip_b + vae_headroom) > vram_b:
        return True, "clip_plus_stage1_vae_exceeds_vram"
    return False, "deferred_to_stage2_admission"


@dataclass(frozen=True)
class MemoryBudgetPlan:
    """Separate device VRAM and host RAM budget plan for block residency and pinned staging."""

    recommended_keep_gpu_blocks: int
    estimated_vram_peak_bytes: int
    estimated_host_peak_bytes: int
    vram_budget_bytes: int
    host_available_bytes: int
    host_tight_evict_on_unload: bool
    allow_pinned_staging: bool
    reason: str


def plan_memory_budget(
    *,
    fixed_bytes: int,
    block_bytes: Sequence[int],
    vram_available_bytes: int | None,
    host_available_bytes: int | None,
    activation_reserve_bytes: int,
    workspace_reserve_bytes: int = 512 * MIB,
    overlap_reserve_bytes: int = 0,
    vram_cap_bytes: int | None = None,
    host_headroom_bytes: int = 4 * GIB,
    pinned_staging_bytes: int | None = None,
    dual_expert_overlap_bytes: int = 0,
    is_unified_memory: bool = False,
    requested_keep_gpu_blocks: int | None = None,
) -> MemoryBudgetPlan:
    """Compute separate device VRAM keep-blocks and host RAM peak/staging decisions."""
    fx = max(0, int(fixed_bytes))
    blk_b = [max(0, int(x)) for x in block_bytes]
    n_blocks = len(blk_b)
    vram_known = vram_available_bytes is not None
    vram_avail = 0 if not vram_known else max(0, int(vram_available_bytes))  # type: ignore[arg-type]
    host_known = host_available_bytes is not None
    host_avail = 0 if not host_known else max(0, int(host_available_bytes))  # type: ignore[arg-type]
    act_b = max(0, int(activation_reserve_bytes))
    ws_b = max(0, int(workspace_reserve_bytes))
    ov_b = max(0, int(overlap_reserve_bytes))
    host_hr = max(0, int(host_headroom_bytes))
    dual_ov = max(0, int(dual_expert_overlap_bytes))

    raw_budget = (host_avail if host_known else None) if is_unified_memory else (vram_avail if vram_known else None)
    if vram_cap_bytes is not None and int(vram_cap_bytes) > 0:
        cap = int(vram_cap_bytes)
        eff_budget = cap if raw_budget is None else min(raw_budget, cap)
    else:
        eff_budget = 0 if raw_budget is None else raw_budget

    weight_budget = max(0, eff_budget - act_b - ws_b - ov_b)
    total_model_bytes = fx + sum(blk_b)

    if n_blocks == 0:
        rec_k = 0
        est_vram = fx + act_b + ws_b + ov_b
        offloaded = 0
        eff_pinned = 0
        reason = "no_partitioned_blocks"
    else:
        if requested_keep_gpu_blocks is not None:
            rec_k = max(0, min(int(requested_keep_gpu_blocks), n_blocks))
            reason = "explicit_keep_gpu_blocks"
        elif is_unified_memory:
            rec_k = n_blocks
            reason = "uma_resident"
        elif total_model_bytes <= weight_budget:
            rec_k = n_blocks
            reason = "resident_fits_vram"
        else:
            best_k = 0
            fits_any = False
            prefix_sum = 0
            for k in range(n_blocks):
                max_tail = max(blk_b[k:])
                needed = fx + prefix_sum + 2 * max_tail
                if needed <= weight_budget:
                    best_k = k
                    fits_any = True
                prefix_sum += blk_b[k]
            rec_k = best_k
            reason = "streamed_budget_fit" if fits_any else "minimal_keep_exceeds_vram"

        is_streaming = rec_k < n_blocks
        max_stream_blk = max(blk_b[rec_k:]) if is_streaming else 0
        resident_weights = fx + sum(blk_b[:rec_k]) + (2 * max_stream_blk if is_streaming else 0)
        est_vram = resident_weights + act_b + ws_b + ov_b
        offloaded = sum(blk_b[rec_k:]) if is_streaming else 0
        if pinned_staging_bytes is not None:
            eff_pinned = max(0, int(pinned_staging_bytes))
        else:
            eff_pinned = (2 * max_stream_blk) if is_streaming else 0

    est_host = offloaded + eff_pinned + dual_ov
    allow_pinned = (not host_known) or (host_avail >= (est_host + host_hr // 2))
    host_tight = (not is_unified_memory) and host_known and ((total_model_bytes + host_hr) > host_avail)
    return MemoryBudgetPlan(
        recommended_keep_gpu_blocks=int(rec_k),
        estimated_vram_peak_bytes=int(est_vram),
        estimated_host_peak_bytes=int(est_host),
        vram_budget_bytes=int(eff_budget),
        host_available_bytes=int(host_avail),
        host_tight_evict_on_unload=bool(host_tight),
        allow_pinned_staging=bool(allow_pinned),
        reason=reason,
    )

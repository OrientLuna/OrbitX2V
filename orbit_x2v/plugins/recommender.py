"""Analytical OOM-safe memory estimation and pluggable execution policy recommender."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .hardware_probe import AcceleratorDevice, HardwareSnapshot
from .model_registry import ModelWorkloadSpec


@dataclass(frozen=True)
class ExecutionRecommendation:
    """Ranked execution plan with analytical peak VRAM/RAM estimates and OOM safety classification."""

    strategy_name: str
    paradigm: str
    feasible: bool
    oom_risk: Literal["low", "medium", "high", "infeasible"]
    score: float
    estimated_peak_vram_gib: float
    estimated_peak_ram_gib: float
    recommended_config: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_latent_tokens(width: int, height: int, num_frames: int) -> int:
    """Compute approximate DiT sequence token count from spatial/temporal dimensions."""
    latent_t = max(1, (int(num_frames) - 1) // 4 + 1)
    return latent_t * max(1, int(height) // 16) * max(1, int(width) // 16)


def estimate_dense_stage2_activation_gib(tokens: int, *, chunked_mlp: bool = False) -> float:
    """Analytical Stage-2 activation + workspace reserve in GiB (calibrated on 576P/1080P/2K)."""
    base = 1.1 + 0.000024 * float(max(0, tokens))
    if chunked_mlp:
        base = max(1.0, base * 0.72)
    return round(base, 3)


def estimate_step_cache_vram_gib(tokens: int) -> float:
    """Estimate transient GPU buffer footprint (GiB) held by residual/hidden StepCache tensors."""
    return round(max(0.25, 0.000009 * float(max(0, tokens))), 3)


def solve_dense_keep_gpu_blocks(
    usable_vram_gib: float,
    *,
    unet_size_gib: float,
    num_blocks: int,
    act_gib: float,
    cuda_ctx_gib: float = 0.9,
    safety_margin_gib: float = 1.0,
    block_skew_factor: float = 1.0,
) -> tuple[int, float]:
    """Solve analytically for OOM-safe ``keep_gpu_blocks`` and estimated peak VRAM (GiB)."""
    n_blk = max(1, int(num_blocks))
    res_peak = float(unet_size_gib) + float(act_gib) + float(cuda_ctx_gib)
    if res_peak + float(safety_margin_gib) <= float(usable_vram_gib):
        return n_blk, round(res_peak, 2)

    fixed_gib = 0.10 * float(unet_size_gib)
    per_block_gib = ((0.90 * float(unet_size_gib)) / float(n_blk)) * max(1.0, float(block_skew_factor))
    avail_for_blocks = float(usable_vram_gib) - fixed_gib - float(act_gib) - float(cuda_ctx_gib) - float(safety_margin_gib)
    raw_k = int(math.floor(avail_for_blocks / max(per_block_gib, 1e-4) - 2.5))
    k = max(0, min(n_blk - 1, raw_k))
    stream_weight = min(float(unet_size_gib), fixed_gib + (k + 2.5) * per_block_gib)
    stream_peak = stream_weight + float(act_gib) + float(cuda_ctx_gib)
    return k, round(stream_peak, 2)


def estimate_host_ram_need_gib(
    workload: ModelWorkloadSpec,
    *,
    stage_isolated: bool,
    pin_host: bool,
) -> float:
    """Estimate host RAM consumption (GiB) with/without stage isolation and page pinning."""
    if stage_isolated:
        peak_stage = max(float(workload.unet_size_gib), float(workload.text_encoder_size_gib))
        return round(peak_stage + float(workload.video_vae_size_gib) + (2.5 if pin_host else 1.5), 2)
    return round(
        float(workload.unet_size_gib)
        + float(workload.text_encoder_size_gib)
        + float(workload.video_vae_size_gib)
        + float(workload.audio_vae_size_gib)
        + 2.5,
        2,
    )


def _oom_risk_from_headroom(headroom_gib: float, *, feasible: bool) -> Literal["low", "medium", "high", "infeasible"]:
    if not feasible:
        return "infeasible"
    if headroom_gib >= 2.0:
        return "low"
    if headroom_gib >= 0.75:
        return "medium"
    return "high"


def _effective_uma_pool_gib(dev: AcceleratorDevice, hw: HardwareSnapshot) -> float:
    """Return effective unified memory pool bounded by cgroup limit and available host RAM."""
    pool = float(dev.vram_total_gib)
    if hw.host.cgroup_available_gib is not None:
        pool = min(pool, max(0.0, float(hw.host.cgroup_available_gib)))
    if hw.host.effective_available_gib > 0.0:
        pool = min(pool, float(hw.host.effective_available_gib))
    elif hw.host.ram_available_gib > 0.0:
        pool = min(pool, float(hw.host.ram_available_gib))
    return round(max(0.0, pool), 3)


def _evaluate_moe_device(
    dev: AcceleratorDevice,
    hw: HardwareSnapshot,
    workload: ModelWorkloadSpec,
    *,
    is_uma: bool,
    os_headroom_gib: float = 4.0,
) -> tuple[bool, float, float, int, int, int, list[str]]:
    tokens = estimate_latent_tokens(workload.width, workload.height, workload.num_frames)
    act_gib = round(max(2.2, 1.5 + 0.00008 * float(tokens)), 2)
    experts_total = max(1, int(workload.moe_total_experts))
    expert_gib = float(workload.moe_expert_mb) / 1024.0
    total_expert_pool_gib = experts_total * expert_gib

    if is_uma:
        eff_pool = _effective_uma_pool_gib(dev, hw)
        need = float(workload.moe_backbone_gib) + total_expert_pool_gib + float(workload.text_encoder_size_gib) + act_gib + os_headroom_gib
        feasible = need <= eff_pool
        est_ram = round(need, 2)
        warnings: list[str] = []
        if not feasible:
            warnings.append(
                f"Unified memory workload ({est_ram:.1f} GiB incl. {os_headroom_gib:.0f} GiB OS headroom) "
                f"exceeds effective available unified pool ({eff_pool:.1f}/{dev.vram_total_gib:.1f} GiB)."
            )
        return feasible, round(need - os_headroom_gib, 2), est_ram, experts_total, 0, 0, warnings

    usable_vram = max(0.0, dev.vram_total_gib - 0.9)
    avail_for_experts = max(0.0, usable_vram - float(workload.moe_backbone_gib) - act_gib)
    tier1_slots = min(experts_total, int(avail_for_experts // max(expert_gib, 1e-5)))
    remaining = max(0, experts_total - tier1_slots)
    usable_host_gib = max(0.0, hw.host.effective_available_gib - 6.0)
    tier2_slots = min(remaining, int(usable_host_gib // max(expert_gib, 1e-5)))
    tier3_slots = max(0, remaining - tier2_slots)
    peak_vram = round(float(workload.moe_backbone_gib) + act_gib + tier1_slots * expert_gib + 0.9, 2)
    cold_host_gib = remaining * expert_gib
    peak_ram = round(max(float(workload.text_encoder_size_gib), cold_host_gib) + 4.0, 2)
    warnings: list[str] = []
    if tier3_slots > 0:
        warnings.append(
            f"Host RAM headroom allows {tier2_slots}/{remaining} pinned experts, while Tier-3 NVMe paging "
            f"still allocates host RAM for all {remaining} cold experts ({cold_host_gib:.1f} GiB needed vs "
            f"{hw.host.effective_available_gib:.1f} GiB effective available)."
        )
    host_ok = (tier3_slots == 0) and (hw.host.effective_available_gib >= cold_host_gib + 2.0)
    feasible = peak_vram <= dev.vram_total_gib and tier1_slots >= 256 and host_ok
    return feasible, peak_vram, peak_ram, tier1_slots, tier2_slots, tier3_slots, warnings


class PolicyStrategyPlugin(ABC):
    """Plugin interface for hardware + model execution policy evaluation."""

    name: str = ""
    priority: int = 50

    @abstractmethod
    def supports(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec) -> bool:
        """Return True when this strategy applies to the given hardware topology & workload."""

    @abstractmethod
    def evaluate(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec) -> list[ExecutionRecommendation]:
        """Return zero or more ExecutionRecommendation candidates ordered cleanly by score."""


class UmaResidentStrategy(PolicyStrategyPlugin):
    """Unified Memory Architecture strategy: full cross-stage residency when pool allows, else staged UMA."""

    name = "uma_resident"
    priority = 100

    def supports(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec) -> bool:
        return hw.topology_kind == "single_uma" and len(hw.devices) == 1

    def evaluate(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec) -> list[ExecutionRecommendation]:
        dev = hw.devices[0]
        tokens = estimate_latent_tokens(workload.width, workload.height, workload.num_frames)
        os_headroom = 4.0

        if workload.arch_type == "moe_dit":
            feasible, peak_vram, peak_ram, t1, t2, t3, warn = _evaluate_moe_device(
                dev, hw, workload, is_uma=True, os_headroom_gib=os_headroom
            )
            eff_pool = _effective_uma_pool_gib(dev, hw)
            headroom = eff_pool - peak_ram
            eff_paradigm = "uma_resident" if feasible else "uma_staged_moe"
            reason = (
                f"Unified memory pool {eff_pool:.1f} GiB holds {t1}/{workload.moe_total_experts} experts with zero host DMA swap."
                if feasible
                else f"Effective unified memory pool {eff_pool:.1f}/{dev.vram_total_gib:.1f} GiB is insufficient for full {workload.moe_total_experts}-expert residency ({peak_ram:.1f} GiB needed)."
            )
            return [
                ExecutionRecommendation(
                    strategy_name=self.name,
                    paradigm=eff_paradigm,
                    feasible=feasible,
                    oom_risk=_oom_risk_from_headroom(headroom, feasible=feasible),
                    score=98.0 if feasible else 35.0,
                    estimated_peak_vram_gib=peak_vram,
                    estimated_peak_ram_gib=peak_ram,
                    recommended_config={
                        "runtime_paradigm": eff_paradigm,
                        "offload": not feasible,
                        "gpu_cache_slots": t1,
                        "pinned_ram_slots": t2,
                        "disk_cold_slots": t3,
                        "pin_memory": False,
                        "vae_tiling": not feasible,
                        "sage_fp8_attention": bool(dev.vendor == "nvidia" and dev.fp8_supported and workload.supports_sage_fp8),
                        "step_cache_thresh": 0.05 if workload.supports_step_cache else 0.0,
                    },
                    warnings=warn,
                    reasons=[reason],
                )
            ]

        act_gib = estimate_dense_stage2_activation_gib(tokens, chunked_mlp=False)
        eff_pool = _effective_uma_pool_gib(dev, hw)
        total_all_stages = (
            float(workload.unet_size_gib)
            + float(workload.text_encoder_size_gib)
            + float(workload.video_vae_size_gib)
            + float(workload.audio_vae_size_gib)
            + act_gib
            + os_headroom
        )
        if total_all_stages <= eff_pool:
            headroom = eff_pool - total_all_stages
            return [
                ExecutionRecommendation(
                    strategy_name=self.name,
                    paradigm="uma_resident",
                    feasible=True,
                    oom_risk=_oom_risk_from_headroom(headroom, feasible=True),
                    score=99.0,
                    estimated_peak_vram_gib=round(total_all_stages - os_headroom, 2),
                    estimated_peak_ram_gib=round(total_all_stages, 2),
                    recommended_config={
                        "runtime_paradigm": "uma_resident",
                        "resident": True,
                        "offload": False,
                        "stage_isolated": False,
                        "keep_gpu_blocks": "all",
                        "pin_memory": False,
                        "tiled_vae": False,
                        "mlp_chunk_size": 0,
                        "sage_fp8_attention": bool(dev.vendor == "nvidia" and dev.fp8_supported and workload.supports_sage_fp8),
                        "step_cache_thresh": 0.08 if workload.supports_step_cache else 0.0,
                        "parallel_mmap_copy": False,
                    },
                    reasons=[
                        f"Full pipeline + activations + {os_headroom:.0f} GiB OS headroom ({total_all_stages:.1f} GiB) fits in unified pool ({eff_pool:.1f} GiB)."
                    ],
                )
            ]

        # Smaller UMA or capped container: isolate stages instead of OOMing trying to keep all models resident
        stage2_need = float(workload.unet_size_gib) + act_gib + os_headroom
        usable_uma = max(0.0, eff_pool - os_headroom)
        if stage2_need <= eff_pool:
            keep = int(workload.num_blocks)
            est_peak = stage2_need
            offload = False
            step_thresh = 0.08 if workload.supports_step_cache else 0.0
        else:
            keep, s_peak = solve_dense_keep_gpu_blocks(
                usable_uma,
                unet_size_gib=workload.unet_size_gib,
                num_blocks=workload.num_blocks,
                act_gib=act_gib,
                cuda_ctx_gib=0.5,
                safety_margin_gib=1.0,
                block_skew_factor=(1.5 if workload.family_id == "hunyuan_video_dense" else 1.0),
            )
            est_peak = s_peak + os_headroom
            offload = keep < int(workload.num_blocks)
            step_thresh = 0.0 if offload else (0.08 if workload.supports_step_cache else 0.0)

        feasible = (est_peak <= eff_pool) and (max(float(workload.text_encoder_size_gib), workload.unet_size_gib) + os_headroom <= eff_pool + 2.0)
        headroom = eff_pool - est_peak
        return [
            ExecutionRecommendation(
                strategy_name=self.name,
                paradigm="uma_staged_resident",
                feasible=feasible,
                oom_risk=_oom_risk_from_headroom(headroom, feasible=feasible),
                score=78.0 if feasible else 20.0,
                estimated_peak_vram_gib=round(est_peak - os_headroom, 2),
                estimated_peak_ram_gib=round(est_peak, 2),
                recommended_config={
                    "runtime_paradigm": "uma_staged_resident",
                    "resident": False,
                    "offload": offload,
                    "stage_isolated": True,
                    "keep_gpu_blocks": "all" if not offload else keep,
                    "pin_memory": False,
                    "tiled_vae": True,
                    "mlp_chunk_size": 16384 if offload else 0,
                    "sage_fp8_attention": bool(dev.vendor == "nvidia" and dev.fp8_supported and workload.supports_sage_fp8),
                    "step_cache_thresh": step_thresh,
                    "parallel_mmap_copy": False,
                },
                warnings=[
                    (
                        f"All-stage residency ({total_all_stages:.1f} GiB) exceeds effective unified pool ({eff_pool:.1f}/{dev.vram_total_gib:.1f} GiB); falling back to stage-isolated UMA."
                        if eff_pool < dev.vram_total_gib - 1.0
                        else f"All-stage residency ({total_all_stages:.1f} GiB) exceeds unified pool ({eff_pool:.1f} GiB); falling back to stage-isolated UMA."
                    )
                ],
                reasons=[
                    (
                        f"Stage-isolated peak {est_peak:.1f} GiB fits inside {eff_pool:.1f}/{dev.vram_total_gib:.1f} GiB effective unified memory."
                        if feasible
                        else f"Stage-isolated peak {est_peak:.1f} GiB exceeds effective unified memory pool ({eff_pool:.1f}/{dev.vram_total_gib:.1f} GiB)."
                    )
                ],
            )
        ]


class DiscreteSingleGpuStrategy(PolicyStrategyPlugin):
    """Discrete single-GPU recommender choosing analytically between full resident vs 2-slot block streaming."""

    name = "discrete_single_gpu"
    priority = 90

    def supports(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec) -> bool:
        return hw.topology_kind in ("single_discrete", "multi_homogeneous", "multi_heterogeneous") and len(hw.devices) >= 1

    def evaluate(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec) -> list[ExecutionRecommendation]:
        # Pick best discrete card by (VRAM capacity, relative compute)
        dev = max(hw.devices, key=lambda d: (d.vram_total_gib, d.relative_perf_score, -d.index))
        tokens = estimate_latent_tokens(workload.width, workload.height, workload.num_frames)
        is_baseline = hw.topology_kind in ("multi_homogeneous", "multi_heterogeneous")

        if workload.arch_type == "moe_dit":
            feasible, peak_vram, peak_ram, t1, t2, t3, warn = _evaluate_moe_device(
                dev, hw, workload, is_uma=False
            )
            headroom = dev.vram_total_gib - peak_vram
            return [
                ExecutionRecommendation(
                    strategy_name=self.name,
                    paradigm="discrete_moe_tiered",
                    feasible=feasible,
                    oom_risk=_oom_risk_from_headroom(headroom, feasible=feasible),
                    score=(72.0 if is_baseline else 90.0) if feasible else 22.0,
                    estimated_peak_vram_gib=peak_vram,
                    estimated_peak_ram_gib=peak_ram,
                    recommended_config={
                        "runtime_paradigm": "discrete_offload",
                        "device_index": dev.index,
                        "gpu_cache_slots": t1,
                        "pinned_ram_slots": t2,
                        "disk_cold_slots": t3,
                        "pin_memory": t2 > 0,
                        "vae_tiling": dev.vram_total_gib < 28.0,
                        "sage_fp8_attention": bool(dev.vendor == "nvidia" and dev.fp8_supported and workload.supports_sage_fp8),
                        "step_cache_thresh": 0.05 if workload.supports_step_cache else 0.0,
                    },
                    warnings=warn,
                    reasons=[
                        f"Device #{dev.index} ({dev.vram_total_gib:.1f} GiB) caches {t1}/{workload.moe_total_experts} experts on GPU + {t2} in pinned RAM."
                    ],
                )
            ]

        skew = 1.5 if workload.family_id == "hunyuan_video_dense" else 1.0
        act_unchunked = estimate_dense_stage2_activation_gib(tokens, chunked_mlp=False)
        keep_raw, peak_raw = solve_dense_keep_gpu_blocks(
            dev.vram_total_gib,
            unet_size_gib=workload.unet_size_gib,
            num_blocks=workload.num_blocks,
            act_gib=act_unchunked,
            block_skew_factor=skew,
        )
        act_chunked = estimate_dense_stage2_activation_gib(tokens, chunked_mlp=True)
        keep_chk, peak_chk = solve_dense_keep_gpu_blocks(
            dev.vram_total_gib,
            unet_size_gib=workload.unet_size_gib,
            num_blocks=workload.num_blocks,
            act_gib=act_chunked,
            block_skew_factor=skew,
        )

        # Prefer full unchunked resident if it fits comfortably; otherwise pick higher keep_blocks / safer peak
        use_chunked = (keep_chk > keep_raw) or (peak_raw > dev.vram_total_gib - 0.8 and peak_chk < peak_raw)
        if keep_raw == workload.num_blocks and peak_raw <= dev.vram_total_gib - 1.0:
            use_chunked = False
        keep = keep_chk if use_chunked else keep_raw
        peak_vram = peak_chk if use_chunked else peak_raw
        mlp_chunk = 16384 if use_chunked else 0

        is_resident_stage2 = keep >= workload.num_blocks
        stage_isolated = True
        pin_host = hw.host.effective_available_gib >= (float(workload.unet_size_gib) + 6.0)
        parallel_mmap = hw.host.effective_available_gib >= (2.0 * float(workload.unet_size_gib) + 8.0)
        peak_ram = estimate_host_ram_need_gib(workload, stage_isolated=stage_isolated, pin_host=pin_host)
        min_stage_host = max(float(workload.unet_size_gib), float(workload.text_encoder_size_gib)) + float(workload.video_vae_size_gib) + 1.5
        ram_ok = hw.host.effective_available_gib >= max(peak_ram - 0.5, min_stage_host)

        warnings: list[str] = []
        step_cache_thresh = 0.0
        if is_resident_stage2 and workload.supports_step_cache:
            sc_gib = estimate_step_cache_vram_gib(tokens)
            if peak_vram + sc_gib + 1.2 <= dev.vram_total_gib:
                step_cache_thresh = 0.08
                peak_vram = round(peak_vram + sc_gib, 2)
            else:
                warnings.append(
                    f"StepCache (~{sc_gib:.2f} GiB) would tighten VRAM headroom below 1.2 GiB "
                    f"(resident peak {peak_vram:.2f}/{dev.vram_total_gib:.2f} GiB); disabled by default "
                    "(reserve headroom or stream a few blocks if enabling StepCache)."
                )

        headroom_vram = dev.vram_total_gib - peak_vram
        feasible = (peak_vram <= dev.vram_total_gib - 0.35) and ram_ok
        oom_risk = _oom_risk_from_headroom(min(headroom_vram, hw.host.effective_available_gib - peak_ram), feasible=feasible)

        if not pin_host:
            warnings.append(
                f"Effective host/cgroup RAM ({hw.host.effective_available_gib:.1f} GiB) is tight; disabling host page pinning to prevent cgroup OOM."
            )
        if not ram_ok:
            warnings.append(
                f"Effective host RAM ({hw.host.effective_available_gib:.1f} GiB) is close to checkpoint size ({workload.unet_size_gib:.1f} GiB)."
            )

        paradigm = "discrete_resident_staged" if is_resident_stage2 else "discrete_block_stream"
        score = (94.0 if is_resident_stage2 else 82.0) if feasible else 15.0
        if is_baseline and feasible:
            score -= 14.0

        return [
            ExecutionRecommendation(
                strategy_name=self.name,
                paradigm=paradigm,
                feasible=feasible,
                oom_risk=oom_risk,
                score=score,
                estimated_peak_vram_gib=peak_vram,
                estimated_peak_ram_gib=peak_ram,
                recommended_config={
                    "runtime_paradigm": "discrete_offload",
                    "device_index": dev.index,
                    "resident": False,
                    "offload": True,
                    "stage_isolated": True,
                    "keep_gpu_blocks": keep,
                    "mlp_chunk_size": mlp_chunk,
                    "pin_memory": pin_host,
                    "parallel_mmap_copy": parallel_mmap,
                    "tiled_vae": dev.vram_total_gib < 28.0 or tokens >= 90000,
                    "sage_fp8_attention": bool(dev.vendor == "nvidia" and dev.fp8_supported and workload.supports_sage_fp8),
                    "step_cache_thresh": step_cache_thresh,
                },
                warnings=warnings,
                reasons=[
                    f"Analytical fit on GPU #{dev.index} ({dev.vram_total_gib:.1f} GiB, {tokens} tokens): keep_gpu_blocks={keep}/{workload.num_blocks}, est_peak_vram={peak_vram:.2f} GiB."
                ],
            )
        ]


class HomogeneousMultiGpuStrategy(PolicyStrategyPlugin):
    """Multi-GPU strategy for homogeneous clusters: DP, Ulysses SP, or symmetric Pipeline Parallel."""

    name = "homogeneous_multi_gpu"
    priority = 95

    def supports(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec) -> bool:
        return hw.topology_kind == "multi_homogeneous" and len(hw.devices) >= 2

    def evaluate(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec) -> list[ExecutionRecommendation]:
        devs = list(hw.devices)
        n = len(devs)
        vram_each = min(d.vram_total_gib for d in devs)
        has_p2p = bool(hw.p2p_matrix and all(hw.p2p_matrix[i][j] for i in range(n) for j in range(n) if i != j))
        tokens = estimate_latent_tokens(workload.width, workload.height, workload.num_frames)
        recs: list[ExecutionRecommendation] = []

        if workload.arch_type == "moe_dit":
            exp_per_gpu = max(1, workload.moe_total_experts // n)
            expert_gib = float(workload.moe_expert_mb) / 1024.0
            peak_per_gpu = round(float(workload.moe_backbone_gib) + 3.0 + exp_per_gpu * expert_gib + 0.9, 2)
            feasible = peak_per_gpu <= vram_each
            recs.append(
                ExecutionRecommendation(
                    strategy_name=self.name,
                    paradigm="multi_gpu_homogeneous_ep",
                    feasible=feasible,
                    oom_risk=_oom_risk_from_headroom(vram_each - peak_per_gpu, feasible=feasible),
                    score=96.0 if feasible else 45.0,
                    estimated_peak_vram_gib=peak_per_gpu,
                    estimated_peak_ram_gib=round(peak_per_gpu * n, 2),
                    recommended_config={
                        "ep_degree": n,
                        "sp_degree": 1,
                        "world_size": n,
                        "experts_per_gpu": exp_per_gpu,
                        "p2p_available": has_p2p,
                    },
                    reasons=[
                        f"{n} homogeneous GPUs shard {workload.moe_total_experts} experts ({exp_per_gpu}/GPU)."
                    ],
                )
            )
            return recs

        act_gib = estimate_dense_stage2_activation_gib(tokens, chunked_mlp=False)
        keep_single, single_peak = solve_dense_keep_gpu_blocks(
            vram_each,
            unet_size_gib=workload.unet_size_gib,
            num_blocks=workload.num_blocks,
            act_gib=act_gib,
        )
        single_resident = keep_single >= workload.num_blocks

        if single_resident:
            # High-token latency-bound -> Ulysses SP; otherwise multi-replica DP + shared-weight streams
            act_sp = estimate_dense_stage2_activation_gib(max(1, tokens // n), chunked_mlp=False)
            sp_peak = round(float(workload.unet_size_gib) + act_sp + 1.0, 2)
            sp_score = 96.0 if tokens >= 120000 else (89.0 if has_p2p else 83.0)
            recs.append(
                ExecutionRecommendation(
                    strategy_name=self.name,
                    paradigm="multi_gpu_homogeneous_sp",
                    feasible=(sp_peak <= vram_each - 0.5),
                    oom_risk=_oom_risk_from_headroom(vram_each - sp_peak, feasible=(sp_peak <= vram_each - 0.5)),
                    score=sp_score,
                    estimated_peak_vram_gib=sp_peak,
                    estimated_peak_ram_gib=round(workload.unet_size_gib + workload.text_encoder_size_gib + 4.0, 2),
                    recommended_config={
                        "world_size": n,
                        "sp_degree": n,
                        "dp_replicas": 1,
                        "device_indices": [d.index for d in devs],
                        "p2p_available": has_p2p,
                        "sage_fp8_attention": all(d.vendor == "nvidia" and d.fp8_supported for d in devs) and workload.supports_sage_fp8,
                    },
                    reasons=[
                        f"All {n} homogeneous GPUs hold DiT weights resident; Ulysses SP={n} cuts attention cost for {tokens} tokens."
                    ],
                )
            )

            workers_per_gpu = max(
                1,
                int(max(0.0, vram_each - float(workload.unet_size_gib) - 2.0) // max(act_gib * 2.2, 2.5)),
            )
            dp_score = 97.0 if tokens < 120000 else 86.0
            recs.append(
                ExecutionRecommendation(
                    strategy_name=self.name,
                    paradigm="multi_gpu_homogeneous_dp",
                    feasible=True,
                    oom_risk=_oom_risk_from_headroom(vram_each - single_peak, feasible=True),
                    score=dp_score,
                    estimated_peak_vram_gib=single_peak,
                    estimated_peak_ram_gib=round(workload.unet_size_gib + workload.text_encoder_size_gib + 4.0, 2),
                    recommended_config={
                        "world_size": n,
                        "sp_degree": 1,
                        "dp_replicas": n,
                        "shared_weight_workers_per_gpu": workers_per_gpu,
                        "device_indices": [d.index for d in devs],
                    },
                    reasons=[
                        f"Zero inter-GPU communication overhead: {n} independent replicas x {workers_per_gpu} concurrent stream(s) per GPU."
                    ],
                )
            )
            return recs

        # Weight doesn't fit resident on 1 GPU -> symmetric Pipeline Parallel across N homogeneous GPUs
        blks_per_gpu = math.ceil(workload.num_blocks / n)
        pp_peak = round(
            (0.10 * float(workload.unet_size_gib))
            + (0.90 * float(workload.unet_size_gib) / n)
            + act_gib
            + 1.0,
            2,
        )
        feasible_pp = pp_peak <= vram_each - 0.35
        assignments = []
        cursor = 0
        for i, d in enumerate(devs):
            end = min(workload.num_blocks, cursor + blks_per_gpu) if i < n - 1 else workload.num_blocks
            assignments.append({"device_index": d.index, "block_range": [cursor, end]})
            cursor = end
        recs.append(
            ExecutionRecommendation(
                strategy_name=self.name,
                paradigm="multi_gpu_homogeneous_pp",
                feasible=feasible_pp,
                oom_risk=_oom_risk_from_headroom(vram_each - pp_peak, feasible=feasible_pp),
                score=92.0 if feasible_pp else 30.0,
                estimated_peak_vram_gib=pp_peak,
                estimated_peak_ram_gib=round(workload.unet_size_gib + workload.text_encoder_size_gib + 3.0, 2),
                recommended_config={
                    "world_size": n,
                    "pp_degree": n,
                    "device_assignments": assignments,
                    "sage_fp8_attention": all(d.vendor == "nvidia" and d.fp8_supported for d in devs) and workload.supports_sage_fp8,
                },
                reasons=[
                    f"Single-GPU resident peak exceeds {vram_each:.1f} GiB; symmetric {n}-stage Pipeline Parallel keeps peak ~{pp_peak:.1f} GiB/GPU."
                ],
            )
        )
        return recs


class HeterogeneousMultiGpuStrategy(PolicyStrategyPlugin):
    """Multi-GPU strategy for asymmetric compute/VRAM nodes (avoids naive symmetric TP/SP stalls)."""

    name = "heterogeneous_multi_gpu"
    priority = 98

    def supports(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec) -> bool:
        return hw.topology_kind == "multi_heterogeneous" and len(hw.devices) >= 2

    def evaluate(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec) -> list[ExecutionRecommendation]:
        ranked = sorted(
            hw.devices,
            key=lambda d: (d.relative_perf_score, d.vram_total_gib, -d.index),
            reverse=True,
        )
        primary = ranked[0]
        auxiliaries = ranked[1:]
        aux_main = max(auxiliaries, key=lambda d: (d.vram_total_gib, d.relative_perf_score))
        tokens = estimate_latent_tokens(workload.width, workload.height, workload.num_frames)
        act_gib = estimate_dense_stage2_activation_gib(tokens, chunked_mlp=False)
        recs: list[ExecutionRecommendation] = []

        # Plan A: Disaggregated Stage Split (primary DiT GPU vs auxiliary Stage-1/Stage-3 GPU)
        keep_p, peak_p = solve_dense_keep_gpu_blocks(
            primary.vram_total_gib,
            unet_size_gib=workload.unet_size_gib,
            num_blocks=workload.num_blocks,
            act_gib=act_gib,
        )
        primary_resident = keep_p >= workload.num_blocks
        aux_stage_need = min(float(workload.text_encoder_size_gib), 11.5) + 1.5
        aux_can_hold_stage13 = aux_main.vram_total_gib >= aux_stage_need
        pin_host = hw.host.effective_available_gib >= (float(workload.unet_size_gib) + 6.0)
        peak_ram = estimate_host_ram_need_gib(workload, stage_isolated=True, pin_host=pin_host)

        if primary_resident:
            split_score = 96.0 if aux_can_hold_stage13 else 84.0
        else:
            split_score = 86.0 if aux_can_hold_stage13 else 74.0
        ram_ok_split = hw.host.effective_available_gib >= (peak_ram - 0.5)
        feasible_split = (peak_p <= primary.vram_total_gib - 0.35) and aux_can_hold_stage13 and ram_ok_split

        recs.append(
            ExecutionRecommendation(
                strategy_name=self.name,
                paradigm="multi_gpu_heterogeneous_stage_split",
                feasible=feasible_split,
                oom_risk=_oom_risk_from_headroom(primary.vram_total_gib - peak_p, feasible=feasible_split),
                score=split_score if feasible_split else 30.0,
                estimated_peak_vram_gib=round(max(peak_p, min(aux_main.vram_total_gib, aux_stage_need)), 2),
                estimated_peak_ram_gib=peak_ram,
                recommended_config={
                    "dit_device_index": primary.index,
                    "stage1_stage3_device_index": aux_main.index,
                    "keep_gpu_blocks": keep_p,
                    "pin_memory": pin_host,
                    "avoid_symmetric_collective": True,
                    "sage_fp8_attention": bool(primary.vendor == "nvidia" and primary.fp8_supported and workload.supports_sage_fp8),
                    "step_cache_thresh": (0.08 if (primary_resident and workload.supports_step_cache) else 0.0),
                },
                reasons=[
                    f"Heterogeneous topology ({hw.heterogeneity_reason}): avoid symmetric SP/TP synchronization stalls.",
                    f"Assign Stage-2 DiT to primary GPU #{primary.index} (perf={primary.relative_perf_score:.2f}, {primary.vram_total_gib:.1f} GiB) "
                    f"and Stage-1/Stage-3 encoder/VAE to auxiliary GPU #{aux_main.index} ({aux_main.vram_total_gib:.1f} GiB).",
                ],
            )
        )

        # Plan B: Capacity & compute weighted Pipeline Parallelism (especially strong when 1 GPU cannot fit resident)
        usable_per_dev = [max(0.5, d.vram_total_gib - act_gib - 1.0) for d in ranked]
        total_usable = max(1e-6, sum(usable_per_dev))
        max_perf = max(1e-6, max(d.relative_perf_score for d in ranked))
        weights = [
            max(0.05, min(u / total_usable, (d.relative_perf_score / max_perf) * 0.8 + 0.2 * (u / total_usable)))
            for d, u in zip(ranked, usable_per_dev)
        ]
        w_sum = sum(weights)
        norm_w = [w / w_sum for w in weights]

        total_units = max(1, workload.moe_total_experts if workload.arch_type == "moe_dit" else workload.num_blocks)
        raw_counts = [max(1, int(round(w * total_units))) for w in norm_w]
        diff = total_units - sum(raw_counts)
        raw_counts[0] = max(1, raw_counts[0] + diff)

        total_model_gib = (
            float(workload.moe_backbone_gib) + float(workload.moe_total_experts) * float(workload.moe_expert_mb) / 1024.0
            if workload.arch_type == "moe_dit"
            else float(workload.unet_size_gib)
        )
        assignments: list[dict[str, Any]] = []
        est_peaks: list[float] = []
        cursor = 0
        feasible_pp = True
        for dev, cnt in zip(ranked, raw_counts):
            frac = cnt / float(total_units)
            dev_peak = round((total_model_gib * frac) + act_gib + 1.0, 2)
            est_peaks.append(dev_peak)
            if dev_peak > dev.vram_total_gib - 0.35:
                feasible_pp = False
            assignments.append(
                {
                    "device_index": dev.index,
                    "share_ratio": round(frac, 3),
                    "unit_range": [cursor, cursor + cnt],
                    "est_peak_vram_gib": dev_peak,
                }
            )
            cursor += cnt

        worst_headroom = min(d.vram_total_gib - pk for d, pk in zip(ranked, est_peaks))
        pp_score = 97.0 if (feasible_pp and not primary_resident) else (88.0 if feasible_pp else 25.0)
        recs.append(
            ExecutionRecommendation(
                strategy_name=self.name,
                paradigm="multi_gpu_heterogeneous_weighted_pp",
                feasible=feasible_pp,
                oom_risk=_oom_risk_from_headroom(worst_headroom, feasible=feasible_pp),
                score=pp_score,
                estimated_peak_vram_gib=max(est_peaks),
                estimated_peak_ram_gib=round(total_model_gib + float(workload.text_encoder_size_gib) + 3.0, 2),
                recommended_config={
                    "pp_degree": len(ranked),
                    "device_assignments": assignments,
                    "avoid_symmetric_collective": True,
                },
                reasons=[
                    f"Heterogeneous topology ({hw.heterogeneity_reason}): weighted pipeline partition allocates blocks proportionally to min(VRAM headroom, relative compute).",
                ],
            )
        )
        return recs


class CpuOnlyFallbackStrategy(PolicyStrategyPlugin):
    """Explicit advisory plan when only CPU is detected."""

    name = "cpu_fallback"
    priority = 10

    def supports(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec) -> bool:
        return hw.topology_kind == "cpu_only"

    def evaluate(self, hw: HardwareSnapshot, workload: ModelWorkloadSpec) -> list[ExecutionRecommendation]:
        return [
            ExecutionRecommendation(
                strategy_name=self.name,
                paradigm="cpu_unsupported",
                feasible=False,
                oom_risk="infeasible",
                score=0.0,
                estimated_peak_vram_gib=0.0,
                estimated_peak_ram_gib=estimate_host_ram_need_gib(workload, stage_isolated=True, pin_host=False),
                recommended_config={"device": "cpu"},
                warnings=["No supported GPU/NPU accelerator detected for video DiT inference."],
                reasons=["Host fallback plugin reported cpu_only topology."],
            )
        ]


_POLICY_STRATEGIES: dict[str, PolicyStrategyPlugin] = {}


def register_policy_strategy(strategy: PolicyStrategyPlugin) -> None:
    """Register or replace a PolicyStrategyPlugin by name."""
    key = strategy.name.strip().lower()
    if not key:
        raise ValueError("PolicyStrategyPlugin.name must be non-empty")
    _POLICY_STRATEGIES[key] = strategy


def unregister_policy_strategy(name: str) -> bool:
    """Unregister a PolicyStrategyPlugin by name."""
    return _POLICY_STRATEGIES.pop(name.strip().lower(), None) is not None


def list_policy_strategies() -> list[str]:
    """List registered policy strategy plugin names sorted by descending priority."""
    from .discovery import ensure_plugins_discovered

    ensure_plugins_discovered()
    ordered = sorted(_POLICY_STRATEGIES.values(), key=lambda s: (-int(s.priority), s.name))
    return [s.name for s in ordered]


def recommend_execution_plan(
    hw: HardwareSnapshot,
    workload: ModelWorkloadSpec,
) -> list[ExecutionRecommendation]:
    """Evaluate all matching PolicyStrategyPlugin instances and rank OOM-safe candidates."""
    from .discovery import ensure_plugins_discovered

    ensure_plugins_discovered()
    ordered = sorted(_POLICY_STRATEGIES.values(), key=lambda s: (-int(s.priority), s.name))
    candidates: list[ExecutionRecommendation] = []
    for strat in ordered:
        if strat.supports(hw, workload):
            candidates.extend(strat.evaluate(hw, workload))
    candidates.sort(key=lambda r: (bool(r.feasible), float(r.score)), reverse=True)
    return candidates


def recommend_best_plan(
    hw: HardwareSnapshot,
    workload: ModelWorkloadSpec,
) -> ExecutionRecommendation:
    """Return the highest-ranked ExecutionRecommendation for the given hardware and workload."""
    plans = recommend_execution_plan(hw, workload)
    if not plans:
        return CpuOnlyFallbackStrategy().evaluate(hw, workload)[0]
    return plans[0]


def evaluate_workload_admission(
    hw: HardwareSnapshot,
    workload: ModelWorkloadSpec,
    contract: Any = None,
    *,
    fail_fast: bool = False,
):
    """Evaluate a ModelWorkloadSpec against the unified 4-state admission state machine."""
    from ..runtime_primitives import StageFootprint, evaluate_pipeline_admission

    tokens = estimate_latent_tokens(workload.width, workload.height, workload.num_frames)
    act_gib = estimate_dense_stage2_activation_gib(tokens, chunked_mlp=False)
    is_moe = workload.arch_type == "moe_dit"
    dit_block_gib = None
    if not is_moe and workload.num_blocks > 0:
        dit_block_gib = float(workload.unet_size_gib) / float(workload.num_blocks)
    stages = [
        StageFootprint(
            name="text_encoder",
            weights_gib=float(workload.text_encoder_size_gib),
            activations_gib=0.6,
            scratch_gib=0.4,
            streamable=(float(workload.text_encoder_size_gib) > 10.0),
            min_resident_vram_gib=min(float(workload.text_encoder_size_gib) + 1.0, 5.5),
            supports_tier3_disk=False,
        ),
        StageFootprint(
            name="dit",
            weights_gib=float(workload.unet_size_gib),
            activations_gib=float(act_gib),
            scratch_gib=0.6,
            streamable=True,
            supports_tier3_disk=bool(is_moe or workload.unet_size_gib > 18.0),
            num_blocks=int(workload.num_blocks),
            block_size_gib=dit_block_gib,
        ),
        StageFootprint(
            name="vae",
            weights_gib=float(workload.video_vae_size_gib) + float(workload.audio_vae_size_gib),
            activations_gib=1.2,
            scratch_gib=0.4,
            streamable=False,
            supports_tier3_disk=False,
        ),
    ]
    return evaluate_pipeline_admission(hw, stages, contract, fail_fast=fail_fast)


for _builtin_strategy in (
    UmaResidentStrategy(),
    HeterogeneousMultiGpuStrategy(),
    HomogeneousMultiGpuStrategy(),
    DiscreteSingleGpuStrategy(),
    CpuOnlyFallbackStrategy(),
):
    register_policy_strategy(_builtin_strategy)

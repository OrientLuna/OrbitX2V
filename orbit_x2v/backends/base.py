"""ExecutionBackend 7-stage lifecycle contract, capability declarations, and cluster concurrency topologies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..uma import (
    RuntimeParadigm,
    UMARuntimePolicy,
    detect_unified_memory,
    resolve_runtime_policy,
)


@dataclass(frozen=True)
class BackendCapabilities:
    name: str
    device_types: tuple[str, ...]
    precisions: tuple[str, ...]
    supports_cuda_graph: bool = False
    supports_fixed_slot_streaming: bool = False
    supports_shared_weight_concurrency: bool = False
    supports_ulysses_sp: bool = False
    supports_moe_ep: bool = False
    supports_unified_memory: bool = False
    supports_device_graph: bool = False

    def __post_init__(self) -> None:
        graph_cap = bool(self.supports_cuda_graph or self.supports_device_graph)
        object.__setattr__(self, "supports_cuda_graph", graph_cap)
        object.__setattr__(self, "supports_device_graph", graph_cap)


@dataclass(frozen=True)
class ParallelTopology:
    """Cluster-level parallel & concurrency execution plan tailored to interconnect & VRAM tier."""

    profile: str
    interconnect: str
    vram_per_device_gib: float
    world_size: int
    sp_degree: int
    ep_degree: int
    dp_replicas: int
    shared_weight_workers_per_gpu: int
    disaggregated_stages: tuple[str, ...]
    notes: str


@dataclass(frozen=True)
class SharedWeightWorkerPool:
    """Describes intra-GPU shared-weight multi-stream concurrency for throughput multiplication.

    With an 8.75 GiB distilled H3 checkpoint on a 32 GiB or 48 GiB workstation/prosumer GPU,
    one copy of the read-only DiT weights can serve 2-4 independent accelerator-stream requests
    simultaneously, avoiding duplicated weight VRAM and amortizing PCIe/weight-fetch pressure.
    """

    weights_resident_gib: float
    per_worker_activation_gib: float
    gpu_vram_gib: float
    safety_headroom_gib: float = 2.0

    @property
    def max_concurrent_workers(self) -> int:
        usable = max(0.0, self.gpu_vram_gib - self.weights_resident_gib - self.safety_headroom_gib)
        if self.per_worker_activation_gib <= 0:
            return 1
        return max(1, int(usable // self.per_worker_activation_gib))


def recommend_topology(profile: str, *, workload: str = "h3_576p") -> ParallelTopology:
    """Return optimal concurrency and multi-GPU parallelism strategy for a hardware tier or legacy profile."""
    key = profile.strip().lower()
    if key in ("rtx5090_32g_pcie", "5090", "rtx5090", "discrete_32g_pcie"):
        if workload == "h3_2k":
            return ParallelTopology(
                profile=key,
                interconnect="PCIe Gen5 x16",
                vram_per_device_gib=32.0,
                world_size=4,
                sp_degree=4,
                ep_degree=1,
                dp_replicas=1,
                shared_weight_workers_per_gpu=1,
                disaggregated_stages=("qwen3vl_text_pool", "dit_sp4_2k_pool", "fast_vae_pool"),
                notes="2K (133k tokens) across 4x 32 GiB PCIe GPUs via Ulysses SP=4 (avoid TP All-Reduce).",
            )
        return ParallelTopology(
            profile=key,
            interconnect="PCIe Gen5 x16",
            vram_per_device_gib=32.0,
            world_size=4,
            sp_degree=1,
            ep_degree=4,
            dp_replicas=4,
            shared_weight_workers_per_gpu=2,
            disaggregated_stages=("shared_weight_576p_1080p_dp_x2_streams",),
            notes="32 GiB holds 8.75G H3 + 2x concurrent 576P/1080P stream workers per GPU -> 8x cluster concurrency across 4 GPUs.",
        )

    if key in ("pro5500_pcie", "pro5500", "pro6000_96g_pcie", "pro6000", "discrete_48g_pcie", "discrete_96g_pcie"):
        vram = 96.0 if ("6000" in key or "96g" in key) else 48.0
        workers = 6 if vram >= 96.0 else 3
        return ParallelTopology(
            profile=key,
            interconnect="PCIe Gen5 x16",
            vram_per_device_gib=vram,
            world_size=4,
            sp_degree=4 if workload == "h3_2k" else 1,
            ep_degree=4,
            dp_replicas=1 if workload == "h3_2k" else 4,
            shared_weight_workers_per_gpu=workers,
            disaggregated_stages=("qwen3vl_32b_resident", "pass1_draft_pool", "pass2_refiner_pool", "fast_vae_pool"),
            notes="Full pipeline resident per GPU without offload; share-weight concurrent streams boost single-card QPS on 576P/1080P.",
        )

    if key in ("h100_nvlink", "h100", "h200_nvlink", "datacenter_80g_nvlink"):
        return ParallelTopology(
            profile=key,
            interconnect="NVLink 900 GB/s",
            vram_per_device_gib=80.0,
            world_size=8,
            sp_degree=8 if workload in ("h3_2k", "h3_1080p") else 2,
            ep_degree=8,
            dp_replicas=1 if workload in ("h3_2k", "h3_1080p") else 4,
            shared_weight_workers_per_gpu=4,
            disaggregated_stages=("qwen3vl_batched", "hybrid_usp_sp_ep", "fast_vae_batched"),
            notes="NVLink enables Hybrid Ulysses SP + MoE EP All-to-All overlapped with shared attention.",
        )

    if key in ("dgx_spark_unified", "spark", "gb10", "unified_128g_uma", "uma_unified_128g"):
        return ParallelTopology(
            profile=key,
            interconnect="Unified LPDDR5X (273 GB/s) + 10GbE LAN",
            vram_per_device_gib=128.0,
            world_size=1,
            sp_degree=1,
            ep_degree=1,
            dp_replicas=1,
            shared_weight_workers_per_gpu=1,
            disaggregated_stages=("uma_128g_encoder_ref_vae_pool", "discrete_dit_compute_pool"),
            notes="Zero-offload 128G unified-memory residency; bandwidth-bound -> quantized + cached kernels yield 2-3x speedup.",
        )

    if key == "heterogeneous_dual_pcie":
        return ParallelTopology(
            profile=key,
            interconnect="PCIe (asymmetric devices)",
            vram_per_device_gib=24.0,
            world_size=2,
            sp_degree=1,
            ep_degree=1,
            dp_replicas=1,
            shared_weight_workers_per_gpu=1,
            disaggregated_stages=("stage1_stage3_auxiliary_gpu", "stage2_dit_primary_gpu"),
            notes="Avoid symmetric TP/SP across heterogeneous GPUs; isolate Stage-1/Stage-3 on auxiliary card or use weighted pipeline split.",
        )

    raise ValueError(f"Unknown cluster profile: {profile}")


def recommend_topology_from_snapshot(hw: Any, *, workload: str = "h3_576p") -> ParallelTopology:
    """Derive a ParallelTopology directly from a detected HardwareSnapshot without model-name hardcoding."""
    from ..plugins.model_registry import get_builtin_workload_spec
    from ..plugins.recommender import recommend_best_plan

    wl_map = {
        "h3_576p": ("minimax_h3_svdq_576p", {}),
        "h3_1080p": ("minimax_h3_svdq_1080p", {}),
        "h3_2k": ("minimax_h3_svdq_1080p", {"width": 2048, "height": 1152, "num_frames": 124}),
    }
    wl_key, dim_kw = wl_map.get(workload, ("minimax_h3_svdq_576p", {}))
    spec = get_builtin_workload_spec(wl_key, **dim_kw)
    best = recommend_best_plan(hw, spec)
    n_dev = len(getattr(hw, "devices", ()))
    min_vram = min((float(d.vram_total_gib) for d in hw.devices), default=0.0)
    interconnect = hw.devices[0].interconnect if n_dev >= 1 else "cpu"
    sp_deg = int(best.recommended_config.get("sp_degree", 1))
    ep_deg = int(best.recommended_config.get("ep_degree", 1))
    dp_rep = int(best.recommended_config.get("dp_replicas", 1))
    workers = int(best.recommended_config.get("shared_weight_workers_per_gpu", 1))
    return ParallelTopology(
        profile=str(hw.topology_kind),
        interconnect=str(interconnect),
        vram_per_device_gib=round(min_vram, 2),
        world_size=max(1, n_dev),
        sp_degree=sp_deg,
        ep_degree=ep_deg,
        dp_replicas=dp_rep,
        shared_weight_workers_per_gpu=workers,
        disaggregated_stages=(best.paradigm,),
        notes="; ".join(best.reasons) if best.reasons else hw.heterogeneity_reason,
    )


class ExecutionBackend(ABC):
    """Unified 7-stage execution lifecycle contract for OrbitX2V backends."""

    capabilities: BackendCapabilities
    stage_order: tuple[str, ...] = (
        "resolve_assets",
        "load_and_init",
        "canonicalize_request",
        "prepare_profile",
        "execute",
        "interpret_output",
        "release",
    )

    @abstractmethod
    def resolve_assets(self, asset_spec: dict[str, Any]) -> dict[str, Any]:
        """Stage 1: Validate paths, schemas, and quantization metadata before allocation."""

    @abstractmethod
    def load_and_init(self, resolved_assets: dict[str, Any], *, topology: ParallelTopology | None = None) -> Any:
        """Stage 2: Load weights, wrap chunked MLPs / streamers, initialize device state."""

    @abstractmethod
    def canonicalize_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Stage 3: Normalize prompt, seed, grid dimensions, and multimodal references."""

    @abstractmethod
    def prepare_profile(self, instance: Any, canonical_req: dict[str, Any]) -> dict[str, Any]:
        """Stage 4: Allocate/bind fixed-slot buffers, CUDA graphs, or workspace shapes."""

    @abstractmethod
    def execute(self, instance: Any, profile: dict[str, Any], canonical_req: dict[str, Any]) -> Any:
        """Stage 5: Execute denoising / inference forward path."""

    @abstractmethod
    def interpret_output(self, raw_output: Any, canonical_req: dict[str, Any]) -> dict[str, Any]:
        """Stage 6: Decode/unscale outputs into standardized host/media artifacts."""

    @abstractmethod
    def release(self, instance: Any) -> None:
        """Stage 7: Synchronize streams, close mmaps/arenas, and release device memory."""

    def run_lifecycle(
        self,
        asset_spec: dict[str, Any],
        request: dict[str, Any],
        *,
        topology: ParallelTopology | None = None,
        metadata_out: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run all 7 lifecycle stages end-to-end safely with guaranteed release()."""
        stages_run: list[str] = []
        assets = self.resolve_assets(asset_spec)
        stages_run.append("resolve_assets")
        instance = self.load_and_init(assets, topology=topology)
        stages_run.append("load_and_init")
        try:
            canon = self.canonicalize_request(request)
            stages_run.append("canonicalize_request")
            prof = self.prepare_profile(instance, canon)
            stages_run.append("prepare_profile")
            raw = self.execute(instance, prof, canon)
            stages_run.append("execute")
            out = self.interpret_output(raw, canon)
            stages_run.append("interpret_output")
        finally:
            self.release(instance)
            stages_run.append("release")
        if metadata_out is not None:
            metadata_out["stages_run"] = stages_run
        return out

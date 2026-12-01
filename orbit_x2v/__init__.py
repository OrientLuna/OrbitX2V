"""OrbitX2V: Expert-Granularity Tiered Streaming Engine for Fine-Grained Video DiT-MoE Models."""

from .adapters.magi2 import (
    Magi2DualGPUPipelineAdapter,
    Magi2MoEAdapter,
    Magi2NVFP4Store,
    Magi2StreamingEngine,
    allocate_magi2_tier1_from_priority,
    compute_magi2_tier1_slots_per_layer,
    plan_magi2_pruned_placement,
)
from .fusion_kernels import (
    triton_residual_gate_rmsnorm_,
    triton_rmsnorm_adaln_to_bf16,
    triton_rmsnorm_rope_inplace,
    triton_sage_fp8_full_attn,
)
from .hardware import (
    HardwareProfile,
    TierPlan,
    auto_tune_plan,
    detect_hardware,
    probe_attention_backends,
    read_cgroup_available_mb,
)
from .kernels_nvfp4 import triton_tiered_nvfp4_mh_moe_fwd, unswizzle_nvfp4_to_device_layout
from .pinned_memory import ExactPinnedPool, align_page, fadvise_dontneed, malloc_trim
from .step_cache import AdaptiveStepCache
from .streamer import LayerStreamingEngine
from .tiers import TieredExpertStore

__all__ = [
    "HardwareProfile",
    "TierPlan",
    "auto_tune_plan",
    "detect_hardware",
    "probe_attention_backends",
    "read_cgroup_available_mb",
    "triton_rmsnorm_adaln_to_bf16",
    "triton_residual_gate_rmsnorm_",
    "triton_rmsnorm_rope_inplace",
    "triton_sage_fp8_full_attn",
    "ExactPinnedPool",
    "align_page",
    "fadvise_dontneed",
    "malloc_trim",
    "AdaptiveStepCache",
    "LayerStreamingEngine",
    "TieredExpertStore",
    "Magi2DualGPUPipelineAdapter",
    "Magi2MoEAdapter",
    "Magi2NVFP4Store",
    "Magi2StreamingEngine",
    "allocate_magi2_tier1_from_priority",
    "compute_magi2_tier1_slots_per_layer",
    "plan_magi2_pruned_placement",
    "triton_tiered_nvfp4_mh_moe_fwd",
    "unswizzle_nvfp4_to_device_layout",
]

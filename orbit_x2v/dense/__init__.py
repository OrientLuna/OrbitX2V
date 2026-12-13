"""Dense Pruned+SVDQuant MiniMax-H3 inference & ComfyUI-compatible loader."""

from .block_protocol import (
    BlockSequenceProtocol,
    DualStreamBlockAdapter,
    MiniMaxH3BlockAdapter,
    SingleStreamBlockAdapter,
    find_block_containers,
    resolve_block_sequence_adapter,
)
from .fast_attention import DenseSageFP8Handle, install_dense_sage_fp8
from .fasth3 import (
    FastH3Contract,
    FastH3Variant,
    build_fasth3_sigmas,
    detect_fasth3_checkpoint,
    resolve_fasth3_attention_backend,
)
from .loader import (
    StrictLoadAudit,
    SVDQuantBypassLinear,
    SVDQuantFusionReport,
    audit_h3_state_dict_compatibility,
    clear_svdquant_lora_adapters,
    clear_svdquant_workspace,
    fuse_svdquant_bypass_lora,
    load_pruned_diffusion_model,
    validate_w3a8_int8_runtime,
)
from .parallel_loader import load_safetensors_parallel, read_safetensors_header
from .stage_admission import (
    StageAdmissionPlan,
    StageMemorySnapshot,
    compute_stage_headroom_bytes,
    plan_stage2_admission,
    should_eager_unload_stage1_clip,
)
from .step_cache import DenseStepCache, StepCacheStats, install_dense_step_cache
from .streaming import (
    FixedSlotBlockStreamer,
    MmapHostPinnedRegion,
    SequenceChunkedMLP,
    StreamingGranularity,
    install_sequence_chunked_mlp,
    measure_model_block_bytes,
    partition_block_submodules,
)

__all__ = [
    "BlockSequenceProtocol",
    "DualStreamBlockAdapter",
    "MiniMaxH3BlockAdapter",
    "SingleStreamBlockAdapter",
    "find_block_containers",
    "resolve_block_sequence_adapter",
    "FastH3Contract",
    "FastH3Variant",
    "build_fasth3_sigmas",
    "detect_fasth3_checkpoint",
    "resolve_fasth3_attention_backend",
    "StrictLoadAudit",
    "SVDQuantBypassLinear",
    "SVDQuantFusionReport",
    "audit_h3_state_dict_compatibility",
    "clear_svdquant_lora_adapters",
    "clear_svdquant_workspace",
    "fuse_svdquant_bypass_lora",
    "load_pruned_diffusion_model",
    "validate_w3a8_int8_runtime",
    "load_safetensors_parallel",
    "read_safetensors_header",
    "SequenceChunkedMLP",
    "StreamingGranularity",
    "install_sequence_chunked_mlp",
    "measure_model_block_bytes",
    "partition_block_submodules",
    "MmapHostPinnedRegion",
    "FixedSlotBlockStreamer",
    "DenseSageFP8Handle",
    "install_dense_sage_fp8",
    "DenseStepCache",
    "StepCacheStats",
    "install_dense_step_cache",
    "StageMemorySnapshot",
    "StageAdmissionPlan",
    "compute_stage_headroom_bytes",
    "plan_stage2_admission",
    "should_eager_unload_stage1_clip",
]

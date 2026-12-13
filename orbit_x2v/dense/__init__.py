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
from .loader import SVDQuantBypassLinear, load_pruned_diffusion_model, validate_w3a8_int8_runtime
from .parallel_loader import load_safetensors_parallel, read_safetensors_header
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
    "SVDQuantBypassLinear",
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
]

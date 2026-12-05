"""Dense Pruned+SVDQuant MiniMax-H3 inference & ComfyUI-compatible loader."""

from .loader import SVDQuantBypassLinear, load_pruned_diffusion_model
from .parallel_loader import load_safetensors_parallel, read_safetensors_header
from .streaming import (
    FixedSlotBlockStreamer,
    MmapHostPinnedRegion,
    SequenceChunkedMLP,
    install_sequence_chunked_mlp,
)

__all__ = [
    "SVDQuantBypassLinear",
    "load_pruned_diffusion_model",
    "load_safetensors_parallel",
    "read_safetensors_header",
    "SequenceChunkedMLP",
    "install_sequence_chunked_mlp",
    "MmapHostPinnedRegion",
    "FixedSlotBlockStreamer",
]

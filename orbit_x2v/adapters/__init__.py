"""Model adapters plugging concrete DiT-MoE architectures into OrbitX2V."""

from .lingbot import LingBotMoEAdapter
from .magi2 import Magi2DualGPUPipelineAdapter, Magi2MoEAdapter
from .wan22 import VaceHintStepCache, Wan22DualExpertAdapter, Wan22DualExpertConfig

ADAPTER_REGISTRY: dict[str, type] = {
    "lingbot": LingBotMoEAdapter,
    "magi2": Magi2MoEAdapter,
    "wan22": Wan22DualExpertAdapter,
}

__all__ = [
    "ADAPTER_REGISTRY",
    "LingBotMoEAdapter",
    "Magi2DualGPUPipelineAdapter",
    "Magi2MoEAdapter",
    "VaceHintStepCache",
    "Wan22DualExpertAdapter",
    "Wan22DualExpertConfig",
]

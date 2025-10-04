"""
AQLoRA-HRS: Adaptive Quantized Low-Rank Adaptation with Hierarchical Rank Selection

A novel fine-tuning technique for large language models that enhances QLoRA
while maintaining computational efficiency and memory efficiency.
"""

from .config import AQLoRAHRSConfig
from .model import AQLoRAHRS
from .quantization import AdaptiveQuantizer
from .rank_selection import HierarchicalRankSelector
from .stability import StabilityEnhancer
from .utils import get_optimal_ranks, compute_layer_sensitivity

__version__ = "1.0.0"
__author__ = "AQLoRA-HRS Team"

__all__ = [
    "AQLoRAHRSConfig",
    "AQLoRAHRS", 
    "AdaptiveQuantizer",
    "HierarchicalRankSelector",
    "StabilityEnhancer",
    "get_optimal_ranks",
    "compute_layer_sensitivity"
]

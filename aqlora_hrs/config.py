"""
Configuration classes for AQLoRA-HRS
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Union
from enum import Enum


class RankSelectionStrategy(Enum):
    """Strategy for hierarchical rank selection"""
    GRADIENT_NORM = "gradient_norm"
    ACTIVATION_VARIANCE = "activation_variance"
    MIXED = "mixed"
    TASK_COMPLEXITY = "task_complexity"


class QuantizationStrategy(Enum):
    """Strategy for adaptive quantization"""
    LAYER_WISE = "layer_wise"
    GROUP_WISE = "group_wise"
    ADAPTIVE = "adaptive"
    DYNAMIC = "dynamic"


@dataclass
class AQLoRAHRSConfig:
    """
    Configuration class for AQLoRA-HRS
    
    This class contains all the configuration parameters needed to set up
    the AQLoRA-HRS fine-tuning process.
    """
    
    # Basic LoRA parameters
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    bias: str = "none"  # "none", "all", "lora_only"
    
    # AQLoRA-HRS specific parameters
    task_adaptation: bool = True
    hierarchical_rank_selection: bool = True
    adaptive_quantization: bool = True
    stability_enhancement: bool = True
    
    # Rank selection parameters
    rank_selection_strategy: RankSelectionStrategy = RankSelectionStrategy.MIXED
    min_rank: int = 4
    max_rank: int = 64
    rank_update_frequency: int = 100  # Update ranks every N steps
    sensitivity_threshold: float = 0.1
    
    # Quantization parameters
    quantization_strategy: QuantizationStrategy = QuantizationStrategy.ADAPTIVE
    base_bit_width: int = 4
    min_bit_width: int = 2
    max_bit_width: int = 8
    quantization_groups: int = 8
    
    # Stability enhancement parameters
    gradient_clipping: bool = True
    max_grad_norm: float = 1.0
    mixed_precision: bool = True
    numerical_stability_check: bool = True
    stability_threshold: float = 1e-6
    
    # Memory efficiency parameters
    memory_efficient: bool = True
    checkpoint_gradients: bool = False
    gradient_accumulation_steps: int = 1
    
    # Training parameters
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_steps: int = 1000
    
    # Advanced parameters
    rank_regularization: float = 0.01
    quantization_regularization: float = 0.001
    adaptation_rate: float = 0.1
    convergence_threshold: float = 1e-4
    
    # Monitoring and logging
    log_rank_changes: bool = True
    log_quantization_stats: bool = True
    log_stability_metrics: bool = True
    
    def __post_init__(self):
        """Validate configuration parameters"""
        if self.r < self.min_rank:
            raise ValueError(f"r ({self.r}) must be >= min_rank ({self.min_rank})")
        if self.r > self.max_rank:
            raise ValueError(f"r ({self.r}) must be <= max_rank ({self.max_rank})")
        if self.min_rank >= self.max_rank:
            raise ValueError(f"min_rank ({self.min_rank}) must be < max_rank ({self.max_rank})")
        if self.base_bit_width < self.min_bit_width:
            raise ValueError(f"base_bit_width ({self.base_bit_width}) must be >= min_bit_width ({self.min_bit_width})")
        if self.base_bit_width > self.max_bit_width:
            raise ValueError(f"base_bit_width ({self.base_bit_width}) must be <= max_bit_width ({self.max_bit_width})")
        if self.min_bit_width >= self.max_bit_width:
            raise ValueError(f"min_bit_width ({self.min_bit_width}) must be < max_bit_width ({self.max_bit_width})")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return {
            field.name: getattr(self, field.name) 
            for field in self.__dataclass_fields__.values()
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "AQLoRAHRSConfig":
        """Create configuration from dictionary"""
        return cls(**config_dict)
    
    def update(self, **kwargs) -> "AQLoRAHRSConfig":
        """Update configuration with new parameters"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown parameter: {key}")
        self.__post_init__()
        return self

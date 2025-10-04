"""
Main AQLoRA-HRS model implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union, Any
import math
from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutput

from .config import AQLoRAHRSConfig
from .quantization import AdaptiveQuantizer, GroupWiseQuantizer, DynamicQuantizer, create_quantizer
from .rank_selection import HierarchicalRankSelector, RankSelectionStrategy
from .stability import StabilityEnhancer, GradientStabilizer
from .utils import compute_layer_sensitivity, get_optimal_ranks


class AQLoRALayer(nn.Module):
    """
    AQLoRA layer with adaptive quantization and hierarchical rank selection
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.1,
        bias: bool = False,
        quantizer_config: Optional[Dict[str, Any]] = None,
        rank_selector: Optional[HierarchicalRankSelector] = None,
        stability_enhancer: Optional[StabilityEnhancer] = None
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.bias = bias
        
        # LoRA matrices
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        
        # Dropout
        self.lora_dropout_layer = nn.Dropout(lora_dropout)
        
        # Bias
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.bias = None
        
        # Scaling factor
        self.scaling = lora_alpha / rank
        
        # Quantizer
        if quantizer_config is not None:
            self.quantizer = create_quantizer(**quantizer_config)
        else:
            self.quantizer = AdaptiveQuantizer(bit_width=4)
        
        # Rank selector
        self.rank_selector = rank_selector
        
        # Stability enhancer
        self.stability_enhancer = stability_enhancer
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize LoRA weights"""
        # Initialize A with normal distribution
        nn.init.normal_(self.lora_A.weight, std=0.02)
        
        # Initialize B with zeros
        nn.init.zeros_(self.lora_B.weight)
        
        # Initialize bias if present
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with adaptive quantization and rank selection"""
        # Get current rank (may be updated by rank selector)
        current_rank = self.rank
        if self.rank_selector is not None:
            current_rank = self.rank_selector(
                f"lora_layer_{id(self)}",
                self.lora_A.weight,
                x
            )
        
        # Adjust rank if needed
        if current_rank != self.rank:
            self._adjust_rank(current_rank)
        
        # Apply LoRA transformation
        lora_A_weight = self.lora_A.weight
        lora_B_weight = self.lora_B.weight
        
        # Apply quantization
        if self.quantizer is not None:
            lora_A_weight = self.quantizer(lora_A_weight)
            lora_B_weight = self.quantizer(lora_B_weight)
        
        # Apply stability enhancement
        if self.stability_enhancer is not None:
            lora_A_weight = self.stability_enhancer(
                f"lora_A_{id(self)}",
                lora_A_weight
            )
            lora_B_weight = self.stability_enhancer(
                f"lora_B_{id(self)}",
                lora_B_weight
            )
        
        # Compute LoRA output
        lora_output = self.lora_dropout_layer(x) @ lora_A_weight.T @ lora_B_weight.T
        
        # Apply scaling
        lora_output = lora_output * self.scaling
        
        # Add bias if present
        if self.bias is not None:
            lora_output = lora_output + self.bias
        
        return lora_output
    
    def _adjust_rank(self, new_rank: int):
        """Adjust rank of LoRA matrices"""
        if new_rank == self.rank:
            return
        
        # Save current weights
        old_A = self.lora_A.weight.data.clone()
        old_B = self.lora_B.weight.data.clone()
        
        # Create new layers with different rank
        new_lora_A = nn.Linear(self.in_features, new_rank, bias=False)
        new_lora_B = nn.Linear(new_rank, self.out_features, bias=False)
        
        # Initialize new weights
        nn.init.normal_(new_lora_A.weight, std=0.02)
        nn.init.zeros_(new_lora_B.weight)
        
        # Copy existing weights if possible
        if new_rank >= self.rank:
            new_lora_A.weight.data[:, :self.rank] = old_A
            new_lora_B.weight.data[:self.rank, :] = old_B
        else:
            new_lora_A.weight.data = old_A[:, :new_rank]
            new_lora_B.weight.data = old_B[:new_rank, :]
        
        # Replace layers
        self.lora_A = new_lora_A
        self.lora_B = new_lora_B
        self.rank = new_rank
        
        # Update scaling
        self.scaling = self.lora_alpha / new_rank


class AQLoRAHRS(nn.Module):
    """
    AQLoRA-HRS: Adaptive Quantized Low-Rank Adaptation with Hierarchical Rank Selection
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: AQLoRAHRSConfig,
        target_modules: Optional[List[str]] = None
    ):
        super().__init__()
        self.model = model
        self.config = config
        self.target_modules = target_modules or config.target_modules
        
        # Initialize components
        self._init_quantizer()
        self._init_rank_selector()
        self._init_stability_enhancer()
        self._init_lora_layers()
        
        # Training state
        self.training_step = 0
        self.rank_update_count = 0
        
    def _init_quantizer(self):
        """Initialize quantizer based on config"""
        quantizer_config = {
            'strategy': self.config.quantization_strategy.value,
            'bit_width': self.config.base_bit_width,
            'groups': self.config.quantization_groups,
            'learnable_scaling': True
        }
        self.quantizer = create_quantizer(**quantizer_config)
    
    def _init_rank_selector(self):
        """Initialize rank selector based on config"""
        if self.config.hierarchical_rank_selection:
            self.rank_selector = HierarchicalRankSelector(
                base_rank=self.config.r,
                min_rank=self.config.min_rank,
                max_rank=self.config.max_rank,
                strategy=self.config.rank_selection_strategy,
                update_frequency=self.config.rank_update_frequency,
                sensitivity_threshold=self.config.sensitivity_threshold,
                adaptation_rate=self.config.adaptation_rate
            )
        else:
            self.rank_selector = None
    
    def _init_stability_enhancer(self):
        """Initialize stability enhancer based on config"""
        if self.config.stability_enhancement:
            self.stability_enhancer = StabilityEnhancer(
                max_grad_norm=self.config.max_grad_norm,
                stability_threshold=self.config.stability_threshold,
                adaptation_rate=self.config.adaptation_rate,
                enable_gradient_clipping=self.config.gradient_clipping,
                enable_mixed_precision=self.config.mixed_precision,
                enable_numerical_stability_check=self.config.numerical_stability_check
            )
        else:
            self.stability_enhancer = None
    
    def _init_lora_layers(self):
        """Initialize LoRA layers for target modules"""
        self.lora_layers = nn.ModuleDict()
        
        for name, module in self.model.named_modules():
            if any(target in name for target in self.target_modules):
                if isinstance(module, nn.Linear):
                    # Create AQLoRA layer
                    lora_layer = AQLoRALayer(
                        in_features=module.in_features,
                        out_features=module.out_features,
                        rank=self.config.r,
                        lora_alpha=self.config.lora_alpha,
                        lora_dropout=self.config.lora_dropout,
                        bias=module.bias is not None,
                        quantizer_config={
                            'strategy': self.config.quantization_strategy.value,
                            'bit_width': self.config.base_bit_width,
                            'groups': self.config.quantization_groups
                        },
                        rank_selector=self.rank_selector,
                        stability_enhancer=self.stability_enhancer
                    )
                    self.lora_layers[name] = lora_layer
    
    def forward(self, *args, **kwargs):
        """Forward pass through the model with AQLoRA layers"""
        # Update ranks if needed
        if self.training and self.rank_selector is not None:
            if self.training_step % self.config.rank_update_frequency == 0:
                self._update_ranks()
        
        # Forward pass through original model
        outputs = self.model(*args, **kwargs)
        
        # Apply LoRA modifications
        if self.training:
            self.training_step += 1
        
        return outputs
    
    def _update_ranks(self):
        """Update ranks for all LoRA layers"""
        if self.rank_selector is None:
            return
        
        for name, lora_layer in self.lora_layers.items():
            # Get current rank from rank selector
            current_rank = self.rank_selector(
                name,
                lora_layer.lora_A.weight,
                None  # No activation available here
            )
            
            # Update rank if different
            if current_rank != lora_layer.rank:
                lora_layer._adjust_rank(current_rank)
                self.rank_update_count += 1
                
                if self.config.log_rank_changes:
                    print(f"Updated rank for {name}: {lora_layer.rank} -> {current_rank}")
    
    def get_lora_parameters(self) -> List[torch.Tensor]:
        """Get all LoRA parameters"""
        lora_params = []
        for lora_layer in self.lora_layers.values():
            lora_params.extend([lora_layer.lora_A.weight, lora_layer.lora_B.weight])
            if lora_layer.bias is not None:
                lora_params.append(lora_layer.bias)
        return lora_params
    
    def get_quantization_stats(self) -> Dict[str, Any]:
        """Get quantization statistics"""
        if not hasattr(self, 'quantizer'):
            return {}
        
        stats = {
            'quantization_type': type(self.quantizer).__name__,
            'bit_width': getattr(self.quantizer, 'bit_width', 'unknown'),
            'groups': getattr(self.quantizer, 'groups', 'unknown')
        }
        
        return stats
    
    def get_rank_stats(self) -> Dict[str, Any]:
        """Get rank statistics"""
        if self.rank_selector is None:
            return {}
        
        ranks = self.rank_selector.get_all_ranks()
        return {
            'layer_ranks': ranks,
            'average_rank': sum(ranks.values()) / len(ranks) if ranks else 0,
            'min_rank': min(ranks.values()) if ranks else 0,
            'max_rank': max(ranks.values()) if ranks else 0,
            'rank_updates': self.rank_update_count
        }
    
    def get_stability_stats(self) -> Dict[str, Any]:
        """Get stability statistics"""
        if self.stability_enhancer is None:
            return {}
        
        stats = {}
        for layer_name in self.lora_layers.keys():
            stability_score = self.stability_enhancer.get_stability_score(layer_name)
            stats[layer_name] = stability_score
        
        return {
            'layer_stability': stats,
            'average_stability': sum(stats.values()) / len(stats) if stats else 1.0,
            'instability_count': self.stability_enhancer.instability_count.item()
        }
    
    def save_lora_weights(self, filepath: str):
        """Save LoRA weights to file"""
        lora_state_dict = {}
        for name, lora_layer in self.lora_layers.items():
            lora_state_dict[f"{name}.lora_A.weight"] = lora_layer.lora_A.weight
            lora_state_dict[f"{name}.lora_B.weight"] = lora_layer.lora_B.weight
            if lora_layer.bias is not None:
                lora_state_dict[f"{name}.bias"] = lora_layer.bias
        
        torch.save(lora_state_dict, filepath)
    
    def load_lora_weights(self, filepath: str):
        """Load LoRA weights from file"""
        lora_state_dict = torch.load(filepath, map_location='cpu')
        
        for name, lora_layer in self.lora_layers.items():
            if f"{name}.lora_A.weight" in lora_state_dict:
                lora_layer.lora_A.weight.data = lora_state_dict[f"{name}.lora_A.weight"]
            if f"{name}.lora_B.weight" in lora_state_dict:
                lora_layer.lora_B.weight.data = lora_state_dict[f"{name}.lora_B.weight"]
            if f"{name}.bias" in lora_state_dict and lora_layer.bias is not None:
                lora_layer.bias.data = lora_state_dict[f"{name}.bias"]
    
    def merge_lora_weights(self):
        """Merge LoRA weights into the original model"""
        for name, module in self.model.named_modules():
            if name in self.lora_layers:
                lora_layer = self.lora_layers[name]
                
                # Compute LoRA delta
                lora_delta = lora_layer.lora_A.weight @ lora_layer.lora_B.weight
                lora_delta = lora_delta * lora_layer.scaling
                
                # Add to original weights
                if hasattr(module, 'weight'):
                    module.weight.data += lora_delta.T
                
                # Add bias if present
                if lora_layer.bias is not None and hasattr(module, 'bias'):
                    if module.bias is not None:
                        module.bias.data += lora_layer.bias
                    else:
                        module.bias = nn.Parameter(lora_layer.bias)
    
    def enable_lora(self):
        """Enable LoRA layers"""
        for lora_layer in self.lora_layers.values():
            lora_layer.train()
    
    def disable_lora(self):
        """Disable LoRA layers"""
        for lora_layer in self.lora_layers.values():
            lora_layer.eval()
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get comprehensive model information"""
        info = {
            'config': self.config.to_dict(),
            'target_modules': self.target_modules,
            'num_lora_layers': len(self.lora_layers),
            'lora_layer_names': list(self.lora_layers.keys()),
            'quantization_stats': self.get_quantization_stats(),
            'rank_stats': self.get_rank_stats(),
            'stability_stats': self.get_stability_stats(),
            'training_step': self.training_step,
            'rank_update_count': self.rank_update_count
        }
        
        return info

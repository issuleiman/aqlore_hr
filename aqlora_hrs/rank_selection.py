"""
Hierarchical rank selection strategies for AQLoRA-HRS
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Callable
from enum import Enum
import math
from dataclasses import dataclass


@dataclass
class RankSelectionMetrics:
    """Metrics used for rank selection"""
    gradient_norm: float
    activation_variance: float
    weight_magnitude: float
    task_complexity: float
    layer_depth: int
    parameter_count: int


class RankSelectionStrategy(Enum):
    """Strategy for hierarchical rank selection"""
    GRADIENT_NORM = "gradient_norm"
    ACTIVATION_VARIANCE = "activation_variance"
    MIXED = "mixed"
    TASK_COMPLEXITY = "task_complexity"
    ADAPTIVE = "adaptive"


class HierarchicalRankSelector(nn.Module):
    """
    Hierarchical rank selector that dynamically determines optimal ranks
    for different layers based on various sensitivity metrics.
    """
    
    def __init__(
        self,
        base_rank: int = 16,
        min_rank: int = 4,
        max_rank: int = 64,
        strategy: RankSelectionStrategy = RankSelectionStrategy.MIXED,
        update_frequency: int = 100,
        sensitivity_threshold: float = 0.1,
        adaptation_rate: float = 0.1
    ):
        super().__init__()
        self.base_rank = base_rank
        self.min_rank = min_rank
        self.max_rank = max_rank
        self.strategy = strategy
        self.update_frequency = update_frequency
        self.sensitivity_threshold = sensitivity_threshold
        self.adaptation_rate = adaptation_rate
        
        # Layer-specific rank assignments
        self.layer_ranks: Dict[str, int] = {}
        self.layer_metrics: Dict[str, RankSelectionMetrics] = {}
        
        # Rank selection history for stability
        self.rank_history: Dict[str, List[int]] = {}
        
        # Step counter
        self.register_buffer('step_count', torch.tensor(0))
        
        # Rank selection functions
        self.rank_functions = {
            RankSelectionStrategy.GRADIENT_NORM: self._select_rank_by_gradient_norm,
            RankSelectionStrategy.ACTIVATION_VARIANCE: self._select_rank_by_activation_variance,
            RankSelectionStrategy.MIXED: self._select_rank_mixed,
            RankSelectionStrategy.TASK_COMPLEXITY: self._select_rank_by_task_complexity,
            RankSelectionStrategy.ADAPTIVE: self._select_rank_adaptive
        }
    
    def forward(self, layer_name: str, weight: torch.Tensor, activation: Optional[torch.Tensor] = None) -> int:
        """
        Select optimal rank for a layer
        
        Args:
            layer_name: Name of the layer
            weight: Weight tensor of the layer
            activation: Activation tensor (optional)
        
        Returns:
            Selected rank for the layer
        """
        if layer_name not in self.layer_ranks:
            self.layer_ranks[layer_name] = self.base_rank
            self.rank_history[layer_name] = [self.base_rank]
        
        # Update metrics
        self._update_layer_metrics(layer_name, weight, activation)
        
        # Update rank if needed
        if self.step_count % self.update_frequency == 0:
            new_rank = self._select_rank(layer_name, weight, activation)
            if new_rank != self.layer_ranks[layer_name]:
                self.layer_ranks[layer_name] = new_rank
                self.rank_history[layer_name].append(new_rank)
                # Keep only recent history
                if len(self.rank_history[layer_name]) > 10:
                    self.rank_history[layer_name] = self.rank_history[layer_name][-10:]
        
        self.step_count += 1
        return self.layer_ranks[layer_name]
    
    def _update_layer_metrics(self, layer_name: str, weight: torch.Tensor, activation: Optional[torch.Tensor] = None):
        """Update metrics for a layer"""
        # Compute gradient norm (approximated by weight norm)
        gradient_norm = weight.norm().item()
        
        # Compute activation variance
        if activation is not None:
            activation_variance = activation.var().item()
        else:
            activation_variance = 0.0
        
        # Compute weight magnitude
        weight_magnitude = weight.abs().mean().item()
        
        # Compute task complexity (based on weight distribution)
        task_complexity = self._compute_task_complexity(weight)
        
        # Layer depth (inferred from layer name)
        layer_depth = self._extract_layer_depth(layer_name)
        
        # Parameter count
        parameter_count = weight.numel()
        
        self.layer_metrics[layer_name] = RankSelectionMetrics(
            gradient_norm=gradient_norm,
            activation_variance=activation_variance,
            weight_magnitude=weight_magnitude,
            task_complexity=task_complexity,
            layer_depth=layer_depth,
            parameter_count=parameter_count
        )
    
    def _compute_task_complexity(self, weight: torch.Tensor) -> float:
        """Compute task complexity based on weight distribution"""
        # Use entropy of weight distribution as complexity measure
        weight_flat = weight.flatten()
        hist, _ = torch.histogram(weight_flat, bins=50, density=True)
        hist = hist + 1e-8  # Avoid log(0)
        entropy = -(hist * torch.log(hist)).sum().item()
        return entropy
    
    def _extract_layer_depth(self, layer_name: str) -> int:
        """Extract layer depth from layer name"""
        # Simple heuristic: count number of dots or underscores
        return layer_name.count('.') + layer_name.count('_')
    
    def _select_rank(self, layer_name: str, weight: torch.Tensor, activation: Optional[torch.Tensor] = None) -> int:
        """Select rank using the configured strategy"""
        if self.strategy not in self.rank_functions:
            raise ValueError(f"Unknown rank selection strategy: {self.strategy}")
        
        return self.rank_functions[self.strategy](layer_name, weight, activation)
    
    def _select_rank_by_gradient_norm(self, layer_name: str, weight: torch.Tensor, activation: Optional[torch.Tensor] = None) -> int:
        """Select rank based on gradient norm"""
        metrics = self.layer_metrics[layer_name]
        
        # Normalize gradient norm
        normalized_grad_norm = min(metrics.gradient_norm / 10.0, 1.0)
        
        # Map to rank range
        rank = int(self.min_rank + normalized_grad_norm * (self.max_rank - self.min_rank))
        return max(self.min_rank, min(self.max_rank, rank))
    
    def _select_rank_by_activation_variance(self, layer_name: str, weight: torch.Tensor, activation: Optional[torch.Tensor] = None) -> int:
        """Select rank based on activation variance"""
        metrics = self.layer_metrics[layer_name]
        
        if metrics.activation_variance == 0.0:
            return self.base_rank
        
        # Normalize activation variance
        normalized_var = min(metrics.activation_variance / 10.0, 1.0)
        
        # Map to rank range
        rank = int(self.min_rank + normalized_var * (self.max_rank - self.min_rank))
        return max(self.min_rank, min(self.max_rank, rank))
    
    def _select_rank_mixed(self, layer_name: str, weight: torch.Tensor, activation: Optional[torch.Tensor] = None) -> int:
        """Select rank using mixed strategy (gradient norm + activation variance)"""
        metrics = self.layer_metrics[layer_name]
        
        # Normalize metrics
        normalized_grad_norm = min(metrics.gradient_norm / 10.0, 1.0)
        normalized_var = min(metrics.activation_variance / 10.0, 1.0) if metrics.activation_variance > 0 else 0.0
        
        # Weighted combination
        combined_score = 0.6 * normalized_grad_norm + 0.4 * normalized_var
        
        # Map to rank range
        rank = int(self.min_rank + combined_score * (self.max_rank - self.min_rank))
        return max(self.min_rank, min(self.max_rank, rank))
    
    def _select_rank_by_task_complexity(self, layer_name: str, weight: torch.Tensor, activation: Optional[torch.Tensor] = None) -> int:
        """Select rank based on task complexity"""
        metrics = self.layer_metrics[layer_name]
        
        # Normalize task complexity
        normalized_complexity = min(metrics.task_complexity / 10.0, 1.0)
        
        # Map to rank range
        rank = int(self.min_rank + normalized_complexity * (self.max_rank - self.min_rank))
        return max(self.min_rank, min(self.max_rank, rank))
    
    def _select_rank_adaptive(self, layer_name: str, weight: torch.Tensor, activation: Optional[torch.Tensor] = None) -> int:
        """Select rank using adaptive strategy that considers multiple factors"""
        metrics = self.layer_metrics[layer_name]
        
        # Compute multiple scores
        grad_score = min(metrics.gradient_norm / 10.0, 1.0)
        var_score = min(metrics.activation_variance / 10.0, 1.0) if metrics.activation_variance > 0 else 0.0
        complexity_score = min(metrics.task_complexity / 10.0, 1.0)
        depth_score = min(metrics.layer_depth / 20.0, 1.0)
        
        # Adaptive weighting based on layer characteristics
        if metrics.layer_depth < 5:  # Early layers
            weights = [0.3, 0.2, 0.3, 0.2]  # More weight on gradient and complexity
        elif metrics.layer_depth < 15:  # Middle layers
            weights = [0.25, 0.25, 0.25, 0.25]  # Balanced
        else:  # Late layers
            weights = [0.2, 0.3, 0.2, 0.3]  # More weight on variance and depth
        
        # Compute weighted score
        combined_score = (
            weights[0] * grad_score +
            weights[1] * var_score +
            weights[2] * complexity_score +
            weights[3] * depth_score
        )
        
        # Map to rank range with some randomness for exploration
        base_rank = int(self.min_rank + combined_score * (self.max_rank - self.min_rank))
        
        # Add small random perturbation for exploration
        if self.training:
            perturbation = torch.randn(1).item() * 0.1
            rank = int(base_rank + perturbation * (self.max_rank - self.min_rank))
        else:
            rank = base_rank
        
        return max(self.min_rank, min(self.max_rank, rank))
    
    def get_layer_rank(self, layer_name: str) -> int:
        """Get current rank for a layer"""
        return self.layer_ranks.get(layer_name, self.base_rank)
    
    def get_all_ranks(self) -> Dict[str, int]:
        """Get all layer ranks"""
        return self.layer_ranks.copy()
    
    def reset_ranks(self):
        """Reset all ranks to base rank"""
        self.layer_ranks = {}
        self.rank_history = {}
        self.step_count = 0


def compute_layer_sensitivity(
    weight: torch.Tensor,
    activation: Optional[torch.Tensor] = None,
    gradient: Optional[torch.Tensor] = None
) -> float:
    """
    Compute layer sensitivity for rank selection
    
    Args:
        weight: Weight tensor
        activation: Activation tensor (optional)
        gradient: Gradient tensor (optional)
    
    Returns:
        Sensitivity score
    """
    sensitivity = 0.0
    
    # Weight magnitude contribution
    sensitivity += weight.norm().item()
    
    # Activation variance contribution
    if activation is not None:
        sensitivity += activation.var().item() * 0.5
    
    # Gradient magnitude contribution
    if gradient is not None:
        sensitivity += gradient.norm().item() * 0.3
    
    return sensitivity


def get_optimal_ranks(
    model: nn.Module,
    target_modules: List[str],
    base_rank: int = 16,
    min_rank: int = 4,
    max_rank: int = 64,
    strategy: str = "mixed"
) -> Dict[str, int]:
    """
    Compute optimal ranks for all target modules in a model
    
    Args:
        model: PyTorch model
        target_modules: List of module names to analyze
        base_rank: Base rank for initialization
        min_rank: Minimum allowed rank
        max_rank: Maximum allowed rank
        strategy: Rank selection strategy
    
    Returns:
        Dictionary mapping module names to optimal ranks
    """
    rank_selector = HierarchicalRankSelector(
        base_rank=base_rank,
        min_rank=min_rank,
        max_rank=max_rank,
        strategy=RankSelectionStrategy(strategy)
    )
    
    optimal_ranks = {}
    
    for name, module in model.named_modules():
        if any(target in name for target in target_modules):
            if hasattr(module, 'weight') and module.weight is not None:
                # Simulate forward pass to get activations
                with torch.no_grad():
                    dummy_input = torch.randn(1, module.weight.shape[0])
                    if hasattr(module, 'forward'):
                        try:
                            activation = module(dummy_input)
                        except:
                            activation = None
                    else:
                        activation = None
                
                rank = rank_selector(name, module.weight, activation)
                optimal_ranks[name] = rank
    
    return optimal_ranks

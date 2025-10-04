"""
Stability enhancement mechanisms for AQLoRA-HRS
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Callable
import math
from dataclasses import dataclass


@dataclass
class StabilityMetrics:
    """Metrics for monitoring training stability"""
    gradient_norm: float
    weight_norm: float
    activation_norm: float
    numerical_instability: float
    convergence_rate: float
    loss_variance: float


class StabilityEnhancer(nn.Module):
    """
    Stability enhancer that monitors and improves training stability
    during low-precision training.
    """
    
    def __init__(
        self,
        max_grad_norm: float = 1.0,
        stability_threshold: float = 1e-6,
        adaptation_rate: float = 0.1,
        monitoring_window: int = 100,
        enable_gradient_clipping: bool = True,
        enable_mixed_precision: bool = True,
        enable_numerical_stability_check: bool = True
    ):
        super().__init__()
        self.max_grad_norm = max_grad_norm
        self.stability_threshold = stability_threshold
        self.adaptation_rate = adaptation_rate
        self.monitoring_window = monitoring_window
        self.enable_gradient_clipping = enable_gradient_clipping
        self.enable_mixed_precision = enable_mixed_precision
        self.enable_numerical_stability_check = enable_numerical_stability_check
        
        # Stability monitoring
        self.stability_metrics: Dict[str, StabilityMetrics] = {}
        self.metric_history: Dict[str, List[float]] = {}
        
        # Adaptive parameters
        self.adaptive_grad_norm = max_grad_norm
        self.adaptive_lr_scale = 1.0
        
        # Step counter
        self.register_buffer('step_count', torch.tensor(0))
        
        # Numerical stability detection
        self.register_buffer('instability_count', torch.tensor(0))
        self.register_buffer('convergence_count', torch.tensor(0))
    
    def forward(self, layer_name: str, weight: torch.Tensor, gradient: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply stability enhancements to a layer
        
        Args:
            layer_name: Name of the layer
            weight: Weight tensor
            gradient: Gradient tensor (optional)
        
        Returns:
            Stabilized weight tensor
        """
        # Update stability metrics
        self._update_stability_metrics(layer_name, weight, gradient)
        
        # Apply stability enhancements
        if self.enable_gradient_clipping and gradient is not None:
            gradient = self._clip_gradients(gradient)
        
        if self.enable_numerical_stability_check:
            weight = self._check_numerical_stability(layer_name, weight)
        
        if self.enable_mixed_precision:
            weight = self._apply_mixed_precision(weight)
        
        self.step_count += 1
        return weight
    
    def _update_stability_metrics(self, layer_name: str, weight: torch.Tensor, gradient: Optional[torch.Tensor] = None):
        """Update stability metrics for a layer"""
        # Compute gradient norm
        if gradient is not None:
            grad_norm = gradient.norm().item()
        else:
            grad_norm = 0.0
        
        # Compute weight norm
        weight_norm = weight.norm().item()
        
        # Compute activation norm (approximated by weight norm)
        activation_norm = weight_norm
        
        # Check for numerical instability
        numerical_instability = self._compute_numerical_instability(weight)
        
        # Compute convergence rate (simplified)
        convergence_rate = self._compute_convergence_rate(layer_name, weight_norm)
        
        # Compute loss variance (simplified)
        loss_variance = self._compute_loss_variance(layer_name, weight_norm)
        
        # Store metrics
        self.stability_metrics[layer_name] = StabilityMetrics(
            gradient_norm=grad_norm,
            weight_norm=weight_norm,
            activation_norm=activation_norm,
            numerical_instability=numerical_instability,
            convergence_rate=convergence_rate,
            loss_variance=loss_variance
        )
        
        # Update history
        if layer_name not in self.metric_history:
            self.metric_history[layer_name] = []
        
        self.metric_history[layer_name].append({
            'gradient_norm': grad_norm,
            'weight_norm': weight_norm,
            'numerical_instability': numerical_instability,
            'convergence_rate': convergence_rate
        })
        
        # Keep only recent history
        if len(self.metric_history[layer_name]) > self.monitoring_window:
            self.metric_history[layer_name] = self.metric_history[layer_name][-self.monitoring_window:]
    
    def _compute_numerical_instability(self, weight: torch.Tensor) -> float:
        """Compute numerical instability score"""
        # Check for NaN or Inf values
        if torch.isnan(weight).any() or torch.isinf(weight).any():
            return 1.0
        
        # Check for extreme values
        max_val = weight.abs().max().item()
        if max_val > 1e6 or max_val < 1e-8:
            return 0.5
        
        # Check for gradient explosion/vanishing
        weight_std = weight.std().item()
        if weight_std > 10.0 or weight_std < 1e-6:
            return 0.3
        
        return 0.0
    
    def _compute_convergence_rate(self, layer_name: str, current_norm: float) -> float:
        """Compute convergence rate for a layer"""
        if layer_name not in self.metric_history or len(self.metric_history[layer_name]) < 2:
            return 0.0
        
        history = self.metric_history[layer_name]
        recent_norms = [entry['weight_norm'] for entry in history[-10:]]
        
        if len(recent_norms) < 2:
            return 0.0
        
        # Compute rate of change
        rate = abs(recent_norms[-1] - recent_norms[0]) / len(recent_norms)
        return rate
    
    def _compute_loss_variance(self, layer_name: str, current_norm: float) -> float:
        """Compute loss variance (simplified)"""
        if layer_name not in self.metric_history or len(self.metric_history[layer_name]) < 5:
            return 0.0
        
        history = self.metric_history[layer_name]
        recent_norms = [entry['weight_norm'] for entry in history[-10:]]
        
        if len(recent_norms) < 5:
            return 0.0
        
        # Compute variance of recent norms
        variance = np.var(recent_norms)
        return variance
    
    def _clip_gradients(self, gradient: torch.Tensor) -> torch.Tensor:
        """Apply gradient clipping with adaptive threshold"""
        # Compute current gradient norm
        current_norm = gradient.norm().item()
        
        # Adapt clipping threshold based on stability
        if current_norm > self.adaptive_grad_norm * 2:
            # Increase threshold if gradients are consistently large
            self.adaptive_grad_norm = min(self.adaptive_grad_norm * 1.1, self.max_grad_norm * 2)
        elif current_norm < self.adaptive_grad_norm * 0.5:
            # Decrease threshold if gradients are consistently small
            self.adaptive_grad_norm = max(self.adaptive_grad_norm * 0.9, self.max_grad_norm * 0.1)
        
        # Apply clipping
        if current_norm > self.adaptive_grad_norm:
            gradient = gradient * (self.adaptive_grad_norm / current_norm)
        
        return gradient
    
    def _check_numerical_stability(self, layer_name: str, weight: torch.Tensor) -> torch.Tensor:
        """Check and fix numerical stability issues"""
        # Check for NaN or Inf values
        if torch.isnan(weight).any() or torch.isinf(weight).any():
            print(f"Warning: Numerical instability detected in layer {layer_name}")
            self.instability_count += 1
            
            # Replace NaN/Inf with small random values
            mask = torch.isnan(weight) | torch.isinf(weight)
            weight = torch.where(mask, torch.randn_like(weight) * 1e-6, weight)
        
        # Check for extreme values
        max_val = weight.abs().max().item()
        if max_val > 1e6:
            print(f"Warning: Extreme values detected in layer {layer_name}: {max_val}")
            weight = torch.clamp(weight, -1e6, 1e6)
        elif max_val < 1e-8:
            print(f"Warning: Vanishing values detected in layer {layer_name}: {max_val}")
            weight = torch.where(weight.abs() < 1e-8, torch.randn_like(weight) * 1e-6, weight)
        
        return weight
    
    def _apply_mixed_precision(self, weight: torch.Tensor) -> torch.Tensor:
        """Apply mixed precision for stability"""
        # Use higher precision for critical operations
        if weight.dtype == torch.float16:
            # Convert to float32 for critical computations
            weight_fp32 = weight.float()
            # Apply some operations in higher precision
            weight_fp32 = weight_fp32 * self.adaptive_lr_scale
            # Convert back to float16
            weight = weight_fp32.half()
        
        return weight
    
    def get_stability_score(self, layer_name: str) -> float:
        """Get stability score for a layer"""
        if layer_name not in self.stability_metrics:
            return 1.0
        
        metrics = self.stability_metrics[layer_name]
        
        # Compute composite stability score
        stability_score = 1.0
        
        # Penalize numerical instability
        stability_score -= metrics.numerical_instability
        
        # Penalize extreme gradient norms
        if metrics.gradient_norm > self.adaptive_grad_norm * 2:
            stability_score -= 0.2
        
        # Penalize high loss variance
        if metrics.loss_variance > 1.0:
            stability_score -= 0.1
        
        return max(0.0, min(1.0, stability_score))
    
    def get_adaptive_learning_rate(self, base_lr: float) -> float:
        """Get adaptive learning rate based on stability"""
        # Reduce learning rate if instability is detected
        if self.instability_count > 10:
            return base_lr * 0.5
        elif self.instability_count > 5:
            return base_lr * 0.8
        else:
            return base_lr
    
    def reset_stability_metrics(self):
        """Reset all stability metrics"""
        self.stability_metrics = {}
        self.metric_history = {}
        self.instability_count = 0
        self.convergence_count = 0
        self.step_count = 0


class GradientStabilizer(nn.Module):
    """
    Gradient stabilizer that applies various techniques to stabilize gradients
    during low-precision training.
    """
    
    def __init__(
        self,
        max_grad_norm: float = 1.0,
        gradient_accumulation_steps: int = 1,
        enable_gradient_checkpointing: bool = False
    ):
        super().__init__()
        self.max_grad_norm = max_grad_norm
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.enable_gradient_checkpointing = enable_gradient_checkpointing
        
        # Gradient accumulation
        self.gradient_accumulator: Dict[str, torch.Tensor] = {}
        self.accumulation_step = 0
    
    def accumulate_gradients(self, gradients: Dict[str, torch.Tensor]):
        """Accumulate gradients for stability"""
        for name, grad in gradients.items():
            if name not in self.gradient_accumulator:
                self.gradient_accumulator[name] = torch.zeros_like(grad)
            
            self.gradient_accumulator[name] += grad / self.gradient_accumulation_steps
        
        self.accumulation_step += 1
    
    def get_accumulated_gradients(self) -> Dict[str, torch.Tensor]:
        """Get accumulated gradients"""
        if self.accumulation_step < self.gradient_accumulation_steps:
            return {}
        
        # Apply gradient clipping
        clipped_gradients = {}
        for name, grad in self.gradient_accumulator.items():
            grad_norm = grad.norm().item()
            if grad_norm > self.max_grad_norm:
                grad = grad * (self.max_grad_norm / grad_norm)
            clipped_gradients[name] = grad
        
        # Reset accumulator
        self.gradient_accumulator = {}
        self.accumulation_step = 0
        
        return clipped_gradients
    
    def apply_gradient_scaling(self, gradients: Dict[str, torch.Tensor], scale: float = 1.0) -> Dict[str, torch.Tensor]:
        """Apply gradient scaling for stability"""
        scaled_gradients = {}
        for name, grad in gradients.items():
            scaled_gradients[name] = grad * scale
        return scaled_gradients


def create_stability_enhancer(
    config: Dict[str, any]
) -> StabilityEnhancer:
    """
    Create stability enhancer from configuration
    
    Args:
        config: Configuration dictionary
    
    Returns:
        StabilityEnhancer instance
    """
    return StabilityEnhancer(
        max_grad_norm=config.get('max_grad_norm', 1.0),
        stability_threshold=config.get('stability_threshold', 1e-6),
        adaptation_rate=config.get('adaptation_rate', 0.1),
        monitoring_window=config.get('monitoring_window', 100),
        enable_gradient_clipping=config.get('gradient_clipping', True),
        enable_mixed_precision=config.get('mixed_precision', True),
        enable_numerical_stability_check=config.get('numerical_stability_check', True)
    )

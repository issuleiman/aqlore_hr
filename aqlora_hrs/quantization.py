"""
Adaptive quantization strategies for AQLoRA-HRS
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from enum import Enum
import math


class QuantizationType(Enum):
    """Types of quantization supported"""
    LINEAR = "linear"
    LOGARITHMIC = "logarithmic"
    NORMALFLOAT = "normal_float"
    ADAPTIVE = "adaptive"


class AdaptiveQuantizer(nn.Module):
    """
    Adaptive quantizer that adjusts quantization parameters based on layer characteristics
    and training dynamics.
    """
    
    def __init__(
        self,
        bit_width: int = 4,
        min_bit_width: int = 2,
        max_bit_width: int = 8,
        quantization_type: QuantizationType = QuantizationType.ADAPTIVE,
        groups: int = 8,
        learnable_scaling: bool = True,
        symmetric: bool = False
    ):
        super().__init__()
        self.bit_width = bit_width
        self.min_bit_width = min_bit_width
        self.max_bit_width = max_bit_width
        self.quantization_type = quantization_type
        self.groups = groups
        self.learnable_scaling = learnable_scaling
        self.symmetric = symmetric
        
        # Learnable parameters for adaptive quantization
        if learnable_scaling:
            self.scale_factor = nn.Parameter(torch.ones(1))
            self.zero_point = nn.Parameter(torch.zeros(1))
        
        # Quantization levels
        self.register_buffer('quantization_levels', self._compute_quantization_levels())
        
    def _compute_quantization_levels(self) -> torch.Tensor:
        """Compute quantization levels based on bit width and type"""
        if self.quantization_type == QuantizationType.LINEAR:
            levels = 2 ** self.bit_width
            return torch.linspace(-1, 1, levels)
        elif self.quantization_type == QuantizationType.LOGARITHMIC:
            levels = 2 ** self.bit_width
            return torch.logspace(-2, 2, levels)
        elif self.quantization_type == QuantizationType.NORMALFLOAT:
            return self._compute_nf4_levels()
        else:  # ADAPTIVE
            levels = 2 ** self.bit_width
            return torch.linspace(-1, 1, levels)
    
    def _compute_nf4_levels(self) -> torch.Tensor:
        """Compute NormalFloat4 quantization levels"""
        # NF4 quantization levels as defined in QLoRA paper
        levels = [
            -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
            -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
            0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
            0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0
        ]
        return torch.tensor(levels, dtype=torch.float32)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize input tensor"""
        if self.training:
            return self._quantize_forward(x)
        else:
            return self._quantize_inference(x)
    
    def _quantize_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Quantization during training with straight-through estimator"""
        # Compute adaptive scaling
        if self.learnable_scaling:
            scale = self.scale_factor * x.abs().max()
            zero_point = self.zero_point
        else:
            scale = x.abs().max()
            zero_point = 0.0
        
        # Normalize to [-1, 1] range
        x_normalized = torch.clamp(x / scale, -1, 1)
        
        # Quantize
        x_quantized = self._quantize_to_levels(x_normalized)
        
        # Apply straight-through estimator
        x_quantized = x_quantized + (x_normalized - x_quantized).detach()
        
        # Denormalize
        return x_quantized * scale + zero_point
    
    def _quantize_inference(self, x: torch.Tensor) -> torch.Tensor:
        """Quantization during inference"""
        if self.learnable_scaling:
            scale = self.scale_factor * x.abs().max()
            zero_point = self.zero_point
        else:
            scale = x.abs().max()
            zero_point = 0.0
        
        x_normalized = torch.clamp(x / scale, -1, 1)
        x_quantized = self._quantize_to_levels(x_normalized)
        return x_quantized * scale + zero_point
    
    def _quantize_to_levels(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize to predefined levels"""
        levels = self.quantization_levels.to(x.device)
        
        # Find closest quantization level for each element
        distances = torch.abs(x.unsqueeze(-1) - levels.unsqueeze(0).unsqueeze(0))
        indices = torch.argmin(distances, dim=-1)
        
        return levels[indices]
    
    def update_bit_width(self, new_bit_width: int):
        """Update bit width and recompute quantization levels"""
        self.bit_width = max(self.min_bit_width, min(self.max_bit_width, new_bit_width))
        self.quantization_levels = self._compute_quantization_levels()


class GroupWiseQuantizer(nn.Module):
    """
    Group-wise quantizer that applies different quantization parameters to different groups
    of weights within the same layer.
    """
    
    def __init__(
        self,
        bit_width: int = 4,
        groups: int = 8,
        learnable_scaling: bool = True
    ):
        super().__init__()
        self.bit_width = bit_width
        self.groups = groups
        self.learnable_scaling = learnable_scaling
        
        if learnable_scaling:
            self.scale_factors = nn.Parameter(torch.ones(groups))
            self.zero_points = nn.Parameter(torch.zeros(groups))
        
        self.quantizer = AdaptiveQuantizer(bit_width=bit_width)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply group-wise quantization"""
        if x.dim() < 2:
            return self.quantizer(x)
        
        # Reshape for group-wise processing
        original_shape = x.shape
        x_flat = x.view(-1, x.shape[-1])
        
        # Split into groups
        group_size = x_flat.shape[0] // self.groups
        if group_size == 0:
            return self.quantizer(x)
        
        # Process each group
        quantized_groups = []
        for i in range(self.groups):
            start_idx = i * group_size
            end_idx = start_idx + group_size if i < self.groups - 1 else x_flat.shape[0]
            
            group_x = x_flat[start_idx:end_idx]
            
            if self.learnable_scaling:
                scale = self.scale_factors[i] * group_x.abs().max()
                zero_point = self.zero_points[i]
            else:
                scale = group_x.abs().max()
                zero_point = 0.0
            
            # Normalize and quantize
            group_normalized = torch.clamp(group_x / scale, -1, 1)
            group_quantized = self.quantizer._quantize_to_levels(group_normalized)
            
            # Apply straight-through estimator during training
            if self.training:
                group_quantized = group_quantized + (group_normalized - group_quantized).detach()
            
            # Denormalize
            group_quantized = group_quantized * scale + zero_point
            quantized_groups.append(group_quantized)
        
        # Concatenate groups
        quantized = torch.cat(quantized_groups, dim=0)
        return quantized.view(original_shape)


class DynamicQuantizer(nn.Module):
    """
    Dynamic quantizer that adjusts quantization parameters based on training progress
    and layer sensitivity.
    """
    
    def __init__(
        self,
        initial_bit_width: int = 4,
        min_bit_width: int = 2,
        max_bit_width: int = 8,
        adaptation_rate: float = 0.1,
        sensitivity_threshold: float = 0.1
    ):
        super().__init__()
        self.initial_bit_width = initial_bit_width
        self.min_bit_width = min_bit_width
        self.max_bit_width = max_bit_width
        self.adaptation_rate = adaptation_rate
        self.sensitivity_threshold = sensitivity_threshold
        
        self.current_bit_width = initial_bit_width
        self.quantizer = AdaptiveQuantizer(bit_width=initial_bit_width)
        
        # Track sensitivity metrics
        self.register_buffer('gradient_norm_history', torch.zeros(100))
        self.register_buffer('activation_variance_history', torch.zeros(100))
        self.register_buffer('step_count', torch.tensor(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply dynamic quantization"""
        if self.training:
            self._update_sensitivity_metrics(x)
            self._adapt_quantization()
        
        return self.quantizer(x)
    
    def _update_sensitivity_metrics(self, x: torch.Tensor):
        """Update sensitivity metrics for dynamic adaptation"""
        # Compute gradient norm (approximated by weight norm)
        grad_norm = x.norm().item()
        
        # Compute activation variance
        activation_var = x.var().item()
        
        # Update history
        idx = int(self.step_count % 100)
        self.gradient_norm_history[idx] = grad_norm
        self.activation_variance_history[idx] = activation_var
        self.step_count += 1
    
    def _adapt_quantization(self):
        """Adapt quantization based on sensitivity metrics"""
        if self.step_count < 10:  # Wait for some history
            return
        
        # Compute recent sensitivity
        recent_grad_norm = self.gradient_norm_history[-10:].mean()
        recent_activation_var = self.activation_variance_history[-10:].mean()
        
        # Determine if we need to adjust bit width
        sensitivity = recent_grad_norm * recent_activation_var
        
        if sensitivity > self.sensitivity_threshold and self.current_bit_width < self.max_bit_width:
            # Increase precision
            new_bit_width = min(self.max_bit_width, self.current_bit_width + 1)
        elif sensitivity < self.sensitivity_threshold / 2 and self.current_bit_width > self.min_bit_width:
            # Decrease precision
            new_bit_width = max(self.min_bit_width, self.current_bit_width - 1)
        else:
            return
        
        # Update quantizer
        if new_bit_width != self.current_bit_width:
            self.current_bit_width = new_bit_width
            self.quantizer.update_bit_width(new_bit_width)


def create_quantizer(
    strategy: str,
    bit_width: int = 4,
    groups: int = 8,
    learnable_scaling: bool = True
) -> nn.Module:
    """
    Factory function to create quantizers based on strategy
    
    Args:
        strategy: Quantization strategy ('adaptive', 'group_wise', 'dynamic')
        bit_width: Base bit width for quantization
        groups: Number of groups for group-wise quantization
        learnable_scaling: Whether to use learnable scaling parameters
    
    Returns:
        Quantizer module
    """
    if strategy == "adaptive":
        return AdaptiveQuantizer(bit_width=bit_width, learnable_scaling=learnable_scaling)
    elif strategy == "group_wise":
        return GroupWiseQuantizer(bit_width=bit_width, groups=groups, learnable_scaling=learnable_scaling)
    elif strategy == "dynamic":
        return DynamicQuantizer(initial_bit_width=bit_width)
    else:
        raise ValueError(f"Unknown quantization strategy: {strategy}")

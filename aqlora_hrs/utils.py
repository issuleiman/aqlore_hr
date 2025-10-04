"""
Utility functions for AQLoRA-HRS
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
import math
from collections import defaultdict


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
    from .rank_selection import HierarchicalRankSelector, RankSelectionStrategy
    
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


def compute_parameter_efficiency(
    original_params: int,
    lora_params: int,
    quantized_params: int
) -> Dict[str, float]:
    """
    Compute parameter efficiency metrics
    
    Args:
        original_params: Number of original parameters
        lora_params: Number of LoRA parameters
        quantized_params: Number of quantized parameters
    
    Returns:
        Dictionary of efficiency metrics
    """
    lora_efficiency = lora_params / original_params
    quantization_efficiency = quantized_params / lora_params
    overall_efficiency = quantized_params / original_params
    
    return {
        'lora_efficiency': lora_efficiency,
        'quantization_efficiency': quantization_efficiency,
        'overall_efficiency': overall_efficiency,
        'compression_ratio': 1.0 / overall_efficiency
    }


def compute_memory_usage(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    dtype: torch.dtype = torch.float32
) -> Dict[str, float]:
    """
    Compute memory usage for a model
    
    Args:
        model: PyTorch model
        input_shape: Input tensor shape
        dtype: Data type
    
    Returns:
        Dictionary of memory usage metrics
    """
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Estimate memory usage
    bytes_per_param = torch.tensor(0, dtype=dtype).element_size()
    param_memory = total_params * bytes_per_param
    
    # Estimate activation memory (simplified)
    dummy_input = torch.randn(input_shape, dtype=dtype)
    with torch.no_grad():
        try:
            _ = model(dummy_input)
            activation_memory = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        except:
            activation_memory = 0
    
    total_memory = param_memory + activation_memory
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'param_memory_mb': param_memory / (1024 * 1024),
        'activation_memory_mb': activation_memory / (1024 * 1024),
        'total_memory_mb': total_memory / (1024 * 1024)
    }


def compute_rank_utilization(
    model: nn.Module,
    target_modules: List[str]
) -> Dict[str, float]:
    """
    Compute rank utilization for LoRA layers
    
    Args:
        model: PyTorch model
        target_modules: List of target module names
    
    Returns:
        Dictionary of rank utilization metrics
    """
    utilization_metrics = {}
    
    for name, module in model.named_modules():
        if any(target in name for target in target_modules):
            if hasattr(module, 'lora_A') and hasattr(module, 'lora_B'):
                # Compute effective rank
                A = module.lora_A.weight
                B = module.lora_B.weight
                
                # SVD to get effective rank
                try:
                    U, S, V = torch.svd(A @ B)
                    effective_rank = (S > 1e-6).sum().item()
                    max_rank = min(A.shape[0], B.shape[1])
                    utilization = effective_rank / max_rank
                    utilization_metrics[name] = utilization
                except:
                    utilization_metrics[name] = 0.0
    
    return utilization_metrics


def compute_quantization_error(
    original: torch.Tensor,
    quantized: torch.Tensor
) -> Dict[str, float]:
    """
    Compute quantization error metrics
    
    Args:
        original: Original tensor
        quantized: Quantized tensor
    
    Returns:
        Dictionary of error metrics
    """
    # Mean squared error
    mse = torch.mean((original - quantized) ** 2).item()
    
    # Mean absolute error
    mae = torch.mean(torch.abs(original - quantized)).item()
    
    # Relative error
    relative_error = mae / (torch.mean(torch.abs(original)).item() + 1e-8)
    
    # Signal-to-noise ratio
    signal_power = torch.mean(original ** 2).item()
    noise_power = mse
    snr = 10 * math.log10(signal_power / (noise_power + 1e-8))
    
    return {
        'mse': mse,
        'mae': mae,
        'relative_error': relative_error,
        'snr_db': snr
    }


def create_optimizer(
    model: nn.Module,
    learning_rate: float = 2e-4,
    weight_decay: float = 0.01,
    optimizer_type: str = "adamw"
) -> torch.optim.Optimizer:
    """
    Create optimizer for AQLoRA-HRS training
    
    Args:
        model: PyTorch model
        learning_rate: Learning rate
        weight_decay: Weight decay
        optimizer_type: Type of optimizer
    
    Returns:
        Optimizer instance
    """
    # Get trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    
    if optimizer_type.lower() == "adamw":
        return torch.optim.AdamW(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
    elif optimizer_type.lower() == "adam":
        return torch.optim.Adam(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
    elif optimizer_type.lower() == "sgd":
        return torch.optim.SGD(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=0.9
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str = "cosine",
    num_training_steps: int = 1000,
    warmup_steps: int = 100
) -> torch.optim.lr_scheduler._LRScheduler:
    """
    Create learning rate scheduler
    
    Args:
        optimizer: Optimizer instance
        scheduler_type: Type of scheduler
        num_training_steps: Total number of training steps
        warmup_steps: Number of warmup steps
    
    Returns:
        Scheduler instance
    """
    if scheduler_type.lower() == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_training_steps,
            eta_min=1e-6
        )
    elif scheduler_type.lower() == "linear":
        return torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            total_iters=warmup_steps
        )
    elif scheduler_type.lower() == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=0.95
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")


def log_training_metrics(
    metrics: Dict[str, Any],
    step: int,
    log_interval: int = 100
):
    """
    Log training metrics
    
    Args:
        metrics: Dictionary of metrics to log
        step: Current training step
        log_interval: Logging interval
    """
    if step % log_interval == 0:
        print(f"Step {step}:")
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    step: int,
    filepath: str
):
    """
    Save training checkpoint
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        step: Current step
        filepath: Path to save checkpoint
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'step': step
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    torch.save(checkpoint, filepath)


def load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    filepath: str
) -> int:
    """
    Load training checkpoint
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        filepath: Path to checkpoint file
    
    Returns:
        Step number
    """
    checkpoint = torch.load(filepath, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return checkpoint['step']

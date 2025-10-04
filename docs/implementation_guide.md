# AQLoRA-HRS Implementation Guide

## Overview

This guide provides comprehensive instructions for implementing and using AQLoRA-HRS (Adaptive Quantized Low-Rank Adaptation with Hierarchical Rank Selection) in your projects.

## Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Configuration](#configuration)
4. [Advanced Usage](#advanced-usage)
5. [Training](#training)
6. [Evaluation](#evaluation)
7. [Troubleshooting](#troubleshooting)
8. [Best Practices](#best-practices)

## Installation

### Prerequisites

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- CUDA (optional, for GPU acceleration)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Verify Installation

```python
from aqlora_hrs import AQLoRAHRS, AQLoRAHRSConfig
print("AQLoRA-HRS installed successfully!")
```

## Quick Start

### Basic Usage

```python
from transformers import AutoModel, AutoTokenizer
from aqlora_hrs import AQLoRAHRS, AQLoRAHRSConfig

# Load model and tokenizer
model = AutoModel.from_pretrained("microsoft/DialoGPT-medium")
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")

# Configure AQLoRA-HRS
config = AQLoRAHRSConfig(
    r=16,
    lora_alpha=32,
    target_modules=["c_attn", "c_proj"],
    task_adaptation=True,
    hierarchical_rank_selection=True,
    adaptive_quantization=True
)

# Apply AQLoRA-HRS
aqlora_model = AQLoRAHRS(model, config)

# Use the model
sample_text = "Hello, how are you?"
inputs = tokenizer(sample_text, return_tensors="pt")
outputs = aqlora_model(**inputs)
```

### Simple Training

```python
import torch
import torch.nn as nn

# Create optimizer
optimizer = torch.optim.AdamW(aqlora_model.parameters(), lr=1e-4)

# Training loop
aqlora_model.train()
for epoch in range(10):
    # Your training data here
    for batch in dataloader:
        optimizer.zero_grad()
        
        outputs = aqlora_model(**batch)
        loss = compute_loss(outputs, batch)
        
        loss.backward()
        optimizer.step()
```

## Configuration

### AQLoRAHRSConfig Parameters

#### Basic Parameters

- `r` (int): Base rank for LoRA matrices (default: 16)
- `lora_alpha` (int): LoRA scaling factor (default: 32)
- `lora_dropout` (float): Dropout rate for LoRA layers (default: 0.1)
- `target_modules` (List[str]): List of module names to apply LoRA to
- `bias` (str): Bias handling strategy ("none", "all", "lora_only")

#### AQLoRA-HRS Specific Parameters

- `task_adaptation` (bool): Enable task-specific adaptation (default: True)
- `hierarchical_rank_selection` (bool): Enable hierarchical rank selection (default: True)
- `adaptive_quantization` (bool): Enable adaptive quantization (default: True)
- `stability_enhancement` (bool): Enable stability enhancement (default: True)

#### Rank Selection Parameters

- `rank_selection_strategy` (str): Strategy for rank selection
  - "gradient_norm": Based on gradient norms
  - "activation_variance": Based on activation variance
  - "mixed": Combined approach
  - "adaptive": Fully adaptive
- `min_rank` (int): Minimum allowed rank (default: 4)
- `max_rank` (int): Maximum allowed rank (default: 64)
- `rank_update_frequency` (int): How often to update ranks (default: 100)

#### Quantization Parameters

- `quantization_strategy` (str): Quantization strategy
  - "layer_wise": Different quantization per layer
  - "group_wise": Group-wise quantization
  - "adaptive": Adaptive quantization
  - "dynamic": Dynamic quantization
- `base_bit_width` (int): Base bit width (default: 4)
- `min_bit_width` (int): Minimum bit width (default: 2)
- `max_bit_width` (int): Maximum bit width (default: 8)
- `quantization_groups` (int): Number of quantization groups (default: 8)

#### Stability Parameters

- `gradient_clipping` (bool): Enable gradient clipping (default: True)
- `max_grad_norm` (float): Maximum gradient norm (default: 1.0)
- `mixed_precision` (bool): Enable mixed precision training (default: True)
- `numerical_stability_check` (bool): Enable numerical stability checks (default: True)

### Example Configurations

#### High Performance Configuration

```python
config = AQLoRAHRSConfig(
    r=32,
    lora_alpha=64,
    target_modules=["c_attn", "c_proj", "c_fc"],
    hierarchical_rank_selection=True,
    adaptive_quantization=True,
    stability_enhancement=True,
    rank_selection_strategy="adaptive",
    quantization_strategy="dynamic",
    base_bit_width=6,
    mixed_precision=True
)
```

#### Memory Efficient Configuration

```python
config = AQLoRAHRSConfig(
    r=8,
    lora_alpha=16,
    target_modules=["c_attn", "c_proj"],
    hierarchical_rank_selection=True,
    adaptive_quantization=True,
    base_bit_width=2,
    quantization_groups=16,
    gradient_clipping=True
)
```

#### Fast Training Configuration

```python
config = AQLoRAHRSConfig(
    r=16,
    lora_alpha=32,
    target_modules=["c_attn", "c_proj"],
    hierarchical_rank_selection=False,
    adaptive_quantization=False,
    stability_enhancement=False,
    rank_update_frequency=1000
)
```

## Advanced Usage

### Custom Quantization

```python
from aqlora_hrs.quantization import create_quantizer

# Create custom quantizer
quantizer = create_quantizer(
    strategy="group_wise",
    bit_width=4,
    groups=8,
    learnable_scaling=True
)

# Use in AQLoRA-HRS
config = AQLoRAHRSConfig(
    r=16,
    lora_alpha=32,
    target_modules=["c_attn", "c_proj"],
    quantization_strategy="group_wise"
)
```

### Custom Rank Selection

```python
from aqlora_hrs.rank_selection import HierarchicalRankSelector

# Create custom rank selector
rank_selector = HierarchicalRankSelector(
    base_rank=16,
    min_rank=4,
    max_rank=64,
    strategy="mixed",
    update_frequency=50
)

# Use in AQLoRA-HRS
config = AQLoRAHRSConfig(
    r=16,
    lora_alpha=32,
    target_modules=["c_attn", "c_proj"],
    hierarchical_rank_selection=True
)
```

### Custom Stability Enhancement

```python
from aqlora_hrs.stability import StabilityEnhancer

# Create custom stability enhancer
stability_enhancer = StabilityEnhancer(
    max_grad_norm=0.5,
    stability_threshold=1e-7,
    adaptation_rate=0.05,
    enable_gradient_clipping=True,
    enable_mixed_precision=True
)
```

## Training

### Basic Training Loop

```python
import torch
from torch.utils.data import DataLoader
from aqlora_hrs.utils import create_optimizer, create_scheduler

# Create optimizer and scheduler
optimizer = create_optimizer(
    aqlora_model,
    learning_rate=2e-4,
    weight_decay=0.01,
    optimizer_type="adamw"
)

scheduler = create_scheduler(
    optimizer,
    scheduler_type="cosine",
    num_training_steps=1000,
    warmup_steps=100
)

# Training loop
aqlora_model.train()
for step, batch in enumerate(dataloader):
    optimizer.zero_grad()
    
    outputs = aqlora_model(**batch)
    loss = compute_loss(outputs, batch)
    
    loss.backward()
    
    # Gradient clipping (if enabled)
    if config.gradient_clipping:
        torch.nn.utils.clip_grad_norm_(
            aqlora_model.parameters(),
            config.max_grad_norm
        )
    
    optimizer.step()
    scheduler.step()
    
    # Log metrics
    if step % 100 == 0:
        print(f"Step {step}, Loss: {loss.item():.4f}")
```

### Using the Training Script

```bash
python examples/train_aqlora_hrs.py \
    --model_name microsoft/DialoGPT-medium \
    --output_dir ./outputs \
    --use_wandb
```

### Custom Training Script

```python
from aqlora_hrs import AQLoRAHRS, AQLoRAHRSConfig
from aqlora_hrs.utils import save_checkpoint, load_checkpoint

# Training function
def train_model(model, dataloader, config, num_epochs=10):
    optimizer = create_optimizer(model, learning_rate=config.learning_rate)
    scheduler = create_scheduler(optimizer, num_training_steps=len(dataloader) * num_epochs)
    
    model.train()
    for epoch in range(num_epochs):
        for step, batch in enumerate(dataloader):
            optimizer.zero_grad()
            
            outputs = model(**batch)
            loss = compute_loss(outputs, batch)
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            # Save checkpoint
            if step % 500 == 0:
                save_checkpoint(model, optimizer, scheduler, step, f"checkpoint-{step}.pt")
    
    return model
```

## Evaluation

### Model Evaluation

```python
def evaluate_model(model, dataloader):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            outputs = model(**batch)
            loss = compute_loss(outputs, batch)
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0.0
```

### Performance Metrics

```python
# Get model statistics
model_info = aqlora_model.get_model_info()
print(f"Number of LoRA layers: {model_info['num_lora_layers']}")

# Get rank statistics
rank_stats = aqlora_model.get_rank_stats()
print(f"Average rank: {rank_stats['average_rank']}")

# Get quantization statistics
quant_stats = aqlora_model.get_quantization_stats()
print(f"Quantization type: {quant_stats['quantization_type']}")

# Get stability statistics
stability_stats = aqlora_model.get_stability_stats()
print(f"Average stability: {stability_stats['average_stability']}")
```

### Benchmarking

```bash
python benchmarks/benchmark_aqlora_hrs.py \
    --models microsoft/DialoGPT-medium \
    --output_dir ./benchmark_results
```

## Troubleshooting

### Common Issues

#### 1. Out of Memory

**Problem**: CUDA out of memory error

**Solutions**:
- Reduce batch size
- Use gradient accumulation
- Enable gradient checkpointing
- Use lower bit-width quantization

```python
config = AQLoRAHRSConfig(
    r=8,  # Reduce rank
    base_bit_width=2,  # Lower bit width
    gradient_accumulation_steps=4,  # Gradient accumulation
    memory_efficient=True
)
```

#### 2. Training Instability

**Problem**: Loss spikes or NaN values

**Solutions**:
- Enable stability enhancement
- Reduce learning rate
- Enable gradient clipping
- Use mixed precision training

```python
config = AQLoRAHRSConfig(
    stability_enhancement=True,
    gradient_clipping=True,
    max_grad_norm=0.5,
    mixed_precision=True,
    learning_rate=1e-5  # Lower learning rate
)
```

#### 3. Poor Performance

**Problem**: Model performance is worse than expected

**Solutions**:
- Increase rank
- Adjust quantization strategy
- Enable hierarchical rank selection
- Fine-tune hyperparameters

```python
config = AQLoRAHRSConfig(
    r=32,  # Higher rank
    hierarchical_rank_selection=True,
    adaptive_quantization=True,
    quantization_strategy="adaptive"
)
```

### Debug Mode

```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Create model with debug info
config = AQLoRAHRSConfig(
    log_rank_changes=True,
    log_quantization_stats=True,
    log_stability_metrics=True
)
```

## Best Practices

### 1. Configuration Selection

- **Small models**: Use lower ranks (8-16) and basic quantization
- **Large models**: Use higher ranks (32-64) and adaptive quantization
- **Memory constrained**: Use aggressive quantization and gradient accumulation
- **Performance critical**: Use adaptive rank selection and stability enhancement

### 2. Training Tips

- Start with a small learning rate (1e-5 to 1e-4)
- Use warmup for the first 10% of training steps
- Monitor gradient norms and adjust clipping threshold
- Save checkpoints regularly
- Use mixed precision training for speed

### 3. Hyperparameter Tuning

- **Rank**: Start with 16, adjust based on performance
- **Alpha**: Usually 2x the rank value
- **Learning rate**: Start with 1e-4, adjust based on convergence
- **Bit width**: Start with 4, reduce if memory constrained

### 4. Monitoring

- Track loss curves and convergence
- Monitor rank changes and utilization
- Check quantization error and stability metrics
- Use Weights & Biases or TensorBoard for visualization

### 5. Model Saving and Loading

```python
# Save LoRA weights
aqlora_model.save_lora_weights("lora_weights.pt")

# Load LoRA weights
aqlora_model.load_lora_weights("lora_weights.pt")

# Merge LoRA weights into original model
aqlora_model.merge_lora_weights()
```

## Examples

See the `examples/` directory for comprehensive usage examples:

- `simple_usage.py`: Basic usage examples
- `advanced_usage.py`: Advanced features and customization
- `train_aqlora_hrs.py`: Complete training script

## Support

For questions and support:

1. Check the documentation and examples
2. Review the troubleshooting section
3. Open an issue on GitHub
4. Check the theoretical foundation document

## Contributing

Contributions are welcome! Please see the contributing guidelines for details on how to contribute to the project.

"""
Advanced usage examples for AQLoRA-HRS
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoConfig
import sys
import os
import json
from typing import Dict, List, Optional, Any
import numpy as np
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aqlora_hrs import AQLoRAHRS, AQLoRAHRSConfig
from aqlora_hrs.quantization import create_quantizer
from aqlora_hrs.rank_selection import HierarchicalRankSelector
from aqlora_hrs.stability import StabilityEnhancer
from aqlora_hrs.utils import (
    compute_memory_usage, compute_parameter_efficiency,
    create_optimizer, create_scheduler
)


def example_1_custom_quantization_strategy():
    """Example 1: Custom quantization strategy"""
    print("Example 1: Custom Quantization Strategy")
    print("=" * 50)
    
    # Load model
    model_name = "microsoft/DialoGPT-medium"
    model = AutoModel.from_pretrained(model_name)
    
    # Create custom config with specific quantization strategy
    config = AQLoRAHRSConfig(
        r=16,
        lora_alpha=32,
        target_modules=["c_attn", "c_proj"],
        quantization_strategy="group_wise",
        base_bit_width=4,
        quantization_groups=8,
        adaptive_quantization=True
    )
    
    # Apply AQLoRA-HRS
    aqlora_model = AQLoRAHRS(model, config)
    
    print(f"Quantization strategy: {config.quantization_strategy}")
    print(f"Bit width: {config.base_bit_width}")
    print(f"Groups: {config.quantization_groups}")
    
    # Test with sample input
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    sample_text = "Hello, how are you today?"
    inputs = tokenizer(sample_text, return_tensors="pt", padding=True, truncation=True)
    
    with torch.no_grad():
        outputs = aqlora_model(**inputs)
    
    print(f"Output shape: {outputs.last_hidden_state.shape}")
    print("Custom quantization strategy applied successfully!\n")


def example_2_hierarchical_rank_selection():
    """Example 2: Hierarchical rank selection with different strategies"""
    print("Example 2: Hierarchical Rank Selection")
    print("=" * 50)
    
    # Load model
    model_name = "microsoft/DialoGPT-medium"
    model = AutoModel.from_pretrained(model_name)
    
    # Test different rank selection strategies
    strategies = ["gradient_norm", "activation_variance", "mixed", "adaptive"]
    
    for strategy in strategies:
        print(f"\nTesting strategy: {strategy}")
        
        config = AQLoRAHRSConfig(
            r=16,
            lora_alpha=32,
            target_modules=["c_attn", "c_proj"],
            rank_selection_strategy=strategy,
            hierarchical_rank_selection=True,
            rank_update_frequency=10
        )
        
        aqlora_model = AQLoRAHRS(model, config)
        
        # Simulate some training steps to trigger rank updates
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        sample_text = "This is a test sentence for rank selection."
        inputs = tokenizer(sample_text, return_tensors="pt", padding=True, truncation=True)
        
        aqlora_model.train()
        for step in range(20):
            with torch.no_grad():
                outputs = aqlora_model(**inputs)
        
        # Get rank statistics
        rank_stats = aqlora_model.get_rank_stats()
        print(f"  Average rank: {rank_stats['average_rank']:.2f}")
        print(f"  Rank range: {rank_stats['min_rank']} - {rank_stats['max_rank']}")
        print(f"  Rank updates: {rank_stats['rank_updates']}")
    
    print("\nHierarchical rank selection tested successfully!\n")


def example_3_stability_enhancement():
    """Example 3: Stability enhancement mechanisms"""
    print("Example 3: Stability Enhancement")
    print("=" * 50)
    
    # Load model
    model_name = "microsoft/DialoGPT-medium"
    model = AutoModel.from_pretrained(model_name)
    
    # Create config with stability enhancement
    config = AQLoRAHRSConfig(
        r=16,
        lora_alpha=32,
        target_modules=["c_attn", "c_proj"],
        stability_enhancement=True,
        gradient_clipping=True,
        max_grad_norm=1.0,
        mixed_precision=True,
        numerical_stability_check=True
    )
    
    aqlora_model = AQLoRAHRS(model, config)
    
    # Test stability during training
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    sample_text = "Testing stability enhancement mechanisms."
    inputs = tokenizer(sample_text, return_tensors="pt", padding=True, truncation=True)
    targets = inputs['input_ids'].clone()
    
    # Create optimizer
    optimizer = create_optimizer(aqlora_model, learning_rate=1e-4)
    
    aqlora_model.train()
    stability_metrics = []
    
    print("Running stability test...")
    for step in range(50):
        # Forward pass
        outputs = aqlora_model(**inputs)
        loss = nn.CrossEntropyLoss()(outputs.logits.view(-1, outputs.logits.size(-1)), targets.view(-1))
        
        # Backward pass
        loss.backward()
        
        # Get stability metrics
        stability_stats = aqlora_model.get_stability_stats()
        stability_metrics.append({
            'step': step,
            'loss': loss.item(),
            'stability_score': stability_stats['average_stability']
        })
        
        # Optimizer step
        optimizer.step()
        optimizer.zero_grad()
    
    # Analyze stability
    losses = [m['loss'] for m in stability_metrics]
    stability_scores = [m['stability_score'] for m in stability_metrics]
    
    print(f"Final loss: {losses[-1]:.4f}")
    print(f"Loss std: {np.std(losses):.4f}")
    print(f"Average stability score: {np.mean(stability_scores):.4f}")
    print("Stability enhancement tested successfully!\n")


def example_4_memory_efficiency_analysis():
    """Example 4: Memory efficiency analysis"""
    print("Example 4: Memory Efficiency Analysis")
    print("=" * 50)
    
    # Load model
    model_name = "microsoft/DialoGPT-medium"
    model = AutoModel.from_pretrained(model_name)
    
    # Test different configurations
    configs = [
        ("Base LoRA", AQLoRAHRSConfig(
            r=16,
            lora_alpha=32,
            target_modules=["c_attn", "c_proj"],
            hierarchical_rank_selection=False,
            adaptive_quantization=False,
            stability_enhancement=False
        )),
        ("AQLoRA-HRS", AQLoRAHRSConfig(
            r=16,
            lora_alpha=32,
            target_modules=["c_attn", "c_proj"],
            hierarchical_rank_selection=True,
            adaptive_quantization=True,
            stability_enhancement=True
        )),
        ("High Efficiency", AQLoRAHRSConfig(
            r=8,
            lora_alpha=16,
            target_modules=["c_attn", "c_proj"],
            hierarchical_rank_selection=True,
            adaptive_quantization=True,
            base_bit_width=2,
            stability_enhancement=True
        ))
    ]
    
    for config_name, config in configs:
        print(f"\n{config_name}:")
        
        aqlora_model = AQLoRAHRS(model, config)
        
        # Compute memory usage
        memory_info = compute_memory_usage(aqlora_model.model, (1, 128))
        
        # Compute parameter efficiency
        original_params = sum(p.numel() for p in model.parameters())
        lora_params = sum(p.numel() for p in aqlora_model.get_lora_parameters())
        param_efficiency = compute_parameter_efficiency(original_params, lora_params, lora_params // 2)
        
        print(f"  Original parameters: {original_params:,}")
        print(f"  LoRA parameters: {lora_params:,}")
        print(f"  Parameter efficiency: {param_efficiency['overall_efficiency']:.4f}")
        print(f"  Compression ratio: {param_efficiency['compression_ratio']:.2f}x")
        print(f"  Memory usage: {memory_info['total_memory_mb']:.2f} MB")
    
    print("\nMemory efficiency analysis completed!\n")


def example_5_custom_training_loop():
    """Example 5: Custom training loop with AQLoRA-HRS"""
    print("Example 5: Custom Training Loop")
    print("=" * 50)
    
    # Load model and tokenizer
    model_name = "microsoft/DialoGPT-medium"
    model = AutoModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create config
    config = AQLoRAHRSConfig(
        r=16,
        lora_alpha=32,
        target_modules=["c_attn", "c_proj"],
        hierarchical_rank_selection=True,
        adaptive_quantization=True,
        stability_enhancement=True,
        learning_rate=1e-4,
        max_steps=100
    )
    
    aqlora_model = AQLoRAHRS(model, config)
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(aqlora_model, learning_rate=config.learning_rate)
    scheduler = create_scheduler(optimizer, num_training_steps=config.max_steps)
    
    # Create sample data
    sample_texts = [
        "This is a sample text for training.",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is fascinating and powerful.",
        "Natural language processing has many applications.",
        "Deep learning models can be very large."
    ]
    
    # Tokenize data
    tokenized = tokenizer(
        sample_texts,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )
    
    # Training loop
    aqlora_model.train()
    training_metrics = []
    
    print("Starting custom training loop...")
    for step in range(config.max_steps):
        # Forward pass
        outputs = aqlora_model(**tokenized)
        loss = nn.CrossEntropyLoss()(outputs.logits.view(-1, outputs.logits.size(-1)), tokenized['input_ids'].view(-1))
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if config.gradient_clipping:
            torch.nn.utils.clip_grad_norm_(aqlora_model.parameters(), config.max_grad_norm)
        
        # Optimizer step
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        
        # Collect metrics
        if step % 10 == 0:
            rank_stats = aqlora_model.get_rank_stats()
            stability_stats = aqlora_model.get_stability_stats()
            
            metrics = {
                'step': step,
                'loss': loss.item(),
                'learning_rate': scheduler.get_last_lr()[0],
                'average_rank': rank_stats['average_rank'],
                'stability_score': stability_stats['average_stability']
            }
            
            training_metrics.append(metrics)
            print(f"Step {step}: Loss={loss.item():.4f}, LR={scheduler.get_last_lr()[0]:.6f}, "
                  f"Avg Rank={rank_stats['average_rank']:.2f}, Stability={stability_stats['average_stability']:.4f}")
    
    # Final statistics
    print(f"\nTraining completed!")
    print(f"Final loss: {training_metrics[-1]['loss']:.4f}")
    print(f"Final average rank: {training_metrics[-1]['average_rank']:.2f}")
    print(f"Final stability score: {training_metrics[-1]['stability_score']:.4f}")
    
    # Save model
    aqlora_model.save_lora_weights("custom_trained_lora.pt")
    print("Model saved to 'custom_trained_lora.pt'")
    
    print("Custom training loop completed!\n")


def example_6_model_comparison():
    """Example 6: Compare different model configurations"""
    print("Example 6: Model Configuration Comparison")
    print("=" * 50)
    
    # Load model
    model_name = "microsoft/DialoGPT-medium"
    model = AutoModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Test configurations
    configs = {
        "Original": None,
        "Basic LoRA": AQLoRAHRSConfig(
            r=16,
            lora_alpha=32,
            target_modules=["c_attn", "c_proj"],
            hierarchical_rank_selection=False,
            adaptive_quantization=False,
            stability_enhancement=False
        ),
        "AQLoRA-HRS": AQLoRAHRSConfig(
            r=16,
            lora_alpha=32,
            target_modules=["c_attn", "c_proj"],
            hierarchical_rank_selection=True,
            adaptive_quantization=True,
            stability_enhancement=True
        )
    }
    
    # Test input
    sample_text = "Compare different model configurations."
    inputs = tokenizer(sample_text, return_tensors="pt", padding=True, truncation=True)
    
    results = {}
    
    for config_name, config in configs.items():
        print(f"\nTesting {config_name}...")
        
        if config is None:
            # Original model
            test_model = model
        else:
            # AQLoRA-HRS model
            test_model = AQLoRAHRS(model, config)
        
        # Forward pass
        with torch.no_grad():
            outputs = test_model(**inputs)
        
        # Compute metrics
        output_shape = outputs.last_hidden_state.shape
        output_norm = outputs.last_hidden_state.norm().item()
        
        results[config_name] = {
            'output_shape': output_shape,
            'output_norm': output_norm,
            'num_parameters': sum(p.numel() for p in test_model.parameters()) if hasattr(test_model, 'parameters') else sum(p.numel() for p in model.parameters())
        }
        
        if hasattr(test_model, 'get_rank_stats'):
            results[config_name]['rank_stats'] = test_model.get_rank_stats()
        
        if hasattr(test_model, 'get_stability_stats'):
            results[config_name]['stability_stats'] = test_model.get_stability_stats()
    
    # Print comparison
    print("\nComparison Results:")
    print("-" * 30)
    for config_name, result in results.items():
        print(f"\n{config_name}:")
        print(f"  Output shape: {result['output_shape']}")
        print(f"  Output norm: {result['output_norm']:.4f}")
        print(f"  Parameters: {result['num_parameters']:,}")
        
        if 'rank_stats' in result:
            print(f"  Average rank: {result['rank_stats']['average_rank']:.2f}")
        
        if 'stability_stats' in result:
            print(f"  Stability score: {result['stability_stats']['average_stability']:.4f}")
    
    print("\nModel comparison completed!\n")


def main():
    """Run all examples"""
    print("AQLoRA-HRS Advanced Usage Examples")
    print("=" * 60)
    
    try:
        example_1_custom_quantization_strategy()
        example_2_hierarchical_rank_selection()
        example_3_stability_enhancement()
        example_4_memory_efficiency_analysis()
        example_5_custom_training_loop()
        example_6_model_comparison()
        
        print("All examples completed successfully!")
        
    except Exception as e:
        print(f"Error running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

"""
Simple usage example for AQLoRA-HRS
"""

import torch
from transformers import AutoModel, AutoTokenizer
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aqlora_hrs import AQLoRAHRS, AQLoRAHRSConfig


def main():
    """Simple usage example"""
    print("AQLoRA-HRS Simple Usage Example")
    print("=" * 50)
    
    # Load a pre-trained model
    model_name = "microsoft/DialoGPT-medium"
    print(f"Loading model: {model_name}")
    
    model = AutoModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Configure AQLoRA-HRS
    config = AQLoRAHRSConfig(
        r=16,  # Base rank
        lora_alpha=32,
        target_modules=["c_attn", "c_proj"],  # Target attention and projection layers
        task_adaptation=True,
        hierarchical_rank_selection=True,
        adaptive_quantization=True,
        stability_enhancement=True,
        rank_selection_strategy="mixed",
        quantization_strategy="adaptive",
        gradient_clipping=True,
        mixed_precision=True
    )
    
    print(f"Configuration: {config}")
    
    # Apply AQLoRA-HRS to the model
    print("Applying AQLoRA-HRS...")
    aqlora_model = AQLoRAHRS(model, config)
    
    # Print model information
    print("\nModel Information:")
    model_info = aqlora_model.get_model_info()
    print(f"Number of LoRA layers: {model_info['num_lora_layers']}")
    print(f"Target modules: {model_info['target_modules']}")
    print(f"LoRA layer names: {model_info['lora_layer_names']}")
    
    # Create sample input
    sample_text = "Hello, how are you today?"
    inputs = tokenizer(sample_text, return_tensors="pt", padding=True, truncation=True)
    
    print(f"\nSample input: {sample_text}")
    print(f"Input shape: {inputs['input_ids'].shape}")
    
    # Forward pass
    print("Running forward pass...")
    with torch.no_grad():
        outputs = aqlora_model(**inputs)
    
    print(f"Output shape: {outputs.last_hidden_state.shape}")
    
    # Get statistics
    print("\nAQLoRA-HRS Statistics:")
    print("Rank Statistics:")
    rank_stats = aqlora_model.get_rank_stats()
    for key, value in rank_stats.items():
        print(f"  {key}: {value}")
    
    print("\nQuantization Statistics:")
    quant_stats = aqlora_model.get_quantization_stats()
    for key, value in quant_stats.items():
        print(f"  {key}: {value}")
    
    print("\nStability Statistics:")
    stability_stats = aqlora_model.get_stability_stats()
    for key, value in stability_stats.items():
        print(f"  {key}: {value}")
    
    # Demonstrate rank adaptation
    print("\nDemonstrating rank adaptation...")
    print("Initial ranks:")
    initial_ranks = aqlora_model.get_rank_stats()['layer_ranks']
    for layer_name, rank in initial_ranks.items():
        print(f"  {layer_name}: {rank}")
    
    # Simulate some training steps to trigger rank updates
    print("\nSimulating training steps...")
    aqlora_model.train()
    
    for step in range(5):
        # Dummy forward pass
        with torch.no_grad():
            _ = aqlora_model(**inputs)
        
        if step % 2 == 0:
            print(f"Step {step}:")
            current_ranks = aqlora_model.get_rank_stats()['layer_ranks']
            for layer_name, rank in current_ranks.items():
                print(f"  {layer_name}: {rank}")
    
    # Save LoRA weights
    print("\nSaving LoRA weights...")
    aqlora_model.save_lora_weights("lora_weights.pt")
    print("LoRA weights saved to 'lora_weights.pt'")
    
    # Load LoRA weights
    print("Loading LoRA weights...")
    aqlora_model.load_lora_weights("lora_weights.pt")
    print("LoRA weights loaded successfully")
    
    # Merge LoRA weights into original model
    print("Merging LoRA weights into original model...")
    aqlora_model.merge_lora_weights()
    print("LoRA weights merged successfully")
    
    print("\nAQLoRA-HRS example completed successfully!")


if __name__ == "__main__":
    main()

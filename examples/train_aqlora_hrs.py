"""
Training script for AQLoRA-HRS
"""

import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoModel, AutoTokenizer, AutoConfig,
    TrainingArguments, Trainer, DataCollatorWithPadding
)
from datasets import Dataset
import json
from typing import Dict, List, Optional, Any
import argparse
from tqdm import tqdm
import wandb

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aqlora_hrs import AQLoRAHRS, AQLoRAHRSConfig
from aqlora_hrs.utils import (
    create_optimizer, create_scheduler, 
    compute_memory_usage, compute_parameter_efficiency,
    log_training_metrics, save_checkpoint, load_checkpoint
)


class AQLoRATrainer:
    """
    Trainer class for AQLoRA-HRS
    """
    
    def __init__(
        self,
        model_name: str,
        config: AQLoRAHRSConfig,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        use_wandb: bool = False
    ):
        self.model_name = model_name
        self.config = config
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.use_wandb = use_wandb
        
        # Initialize model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModel.from_pretrained(model_name)
        
        # Apply AQLoRA-HRS
        self.aqlora_model = AQLoRAHRS(self.model, config)
        
        # Initialize optimizer and scheduler
        self.optimizer = create_optimizer(
            self.aqlora_model,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        self.scheduler = create_scheduler(
            self.optimizer,
            num_training_steps=config.max_steps,
            warmup_steps=config.warmup_steps
        )
        
        # Initialize data collator
        self.data_collator = DataCollatorWithPadding(
            tokenizer=self.tokenizer,
            padding=True,
            return_tensors="pt"
        )
        
        # Initialize wandb if requested
        if use_wandb:
            wandb.init(
                project="aqlora-hrs",
                config=config.to_dict(),
                name=f"aqlora-hrs-{model_name.split('/')[-1]}"
            )
    
    def train(self, output_dir: str = "./outputs"):
        """Train the model"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Create data loaders
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=4,  # Small batch size for memory efficiency
            shuffle=True,
            collate_fn=self.data_collator
        )
        
        eval_loader = None
        if self.eval_dataset is not None:
            eval_loader = DataLoader(
                self.eval_dataset,
                batch_size=4,
                shuffle=False,
                collate_fn=self.data_collator
            )
        
        # Training loop
        self.aqlora_model.train()
        global_step = 0
        
        for epoch in range(self.config.max_steps // len(train_loader) + 1):
            epoch_loss = 0.0
            
            for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
                # Move to device
                batch = {k: v.to(self.aqlora_model.model.device) for k, v in batch.items()}
                
                # Forward pass
                outputs = self.aqlora_model(**batch)
                loss = outputs.loss if hasattr(outputs, 'loss') else self._compute_loss(batch, outputs)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                if self.config.gradient_clipping:
                    torch.nn.utils.clip_grad_norm_(
                        self.aqlora_model.parameters(),
                        self.config.max_grad_norm
                    )
                
                # Optimizer step
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                # Update metrics
                epoch_loss += loss.item()
                global_step += 1
                
                # Log metrics
                if global_step % 100 == 0:
                    metrics = {
                        'loss': loss.item(),
                        'learning_rate': self.scheduler.get_last_lr()[0],
                        'global_step': global_step,
                        'epoch': epoch
                    }
                    
                    # Add AQLoRA-specific metrics
                    metrics.update(self.aqlora_model.get_rank_stats())
                    metrics.update(self.aqlora_model.get_stability_stats())
                    
                    log_training_metrics(metrics, global_step)
                    
                    if self.use_wandb:
                        wandb.log(metrics)
                
                # Save checkpoint
                if global_step % 500 == 0:
                    checkpoint_path = os.path.join(output_dir, f"checkpoint-{global_step}")
                    save_checkpoint(
                        self.aqlora_model,
                        self.optimizer,
                        self.scheduler,
                        global_step,
                        checkpoint_path
                    )
                
                # Early stopping
                if global_step >= self.config.max_steps:
                    break
            
            # Evaluate
            if eval_loader is not None and epoch % 5 == 0:
                eval_loss = self.evaluate(eval_loader)
                print(f"Epoch {epoch}, Eval Loss: {eval_loss:.4f}")
                
                if self.use_wandb:
                    wandb.log({'eval_loss': eval_loss, 'epoch': epoch})
            
            if global_step >= self.config.max_steps:
                break
        
        # Save final model
        final_path = os.path.join(output_dir, "final_model")
        self.aqlora_model.save_lora_weights(os.path.join(final_path, "lora_weights.pt"))
        
        # Save config
        with open(os.path.join(final_path, "config.json"), "w") as f:
            json.dump(self.config.to_dict(), f, indent=2)
        
        print(f"Training completed. Model saved to {final_path}")
    
    def evaluate(self, eval_loader: DataLoader) -> float:
        """Evaluate the model"""
        self.aqlora_model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in eval_loader:
                batch = {k: v.to(self.aqlora_model.model.device) for k, v in batch.items()}
                outputs = self.aqlora_model(**batch)
                loss = outputs.loss if hasattr(outputs, 'loss') else self._compute_loss(batch, outputs)
                total_loss += loss.item()
                num_batches += 1
        
        self.aqlora_model.train()
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def _compute_loss(self, batch: Dict[str, torch.Tensor], outputs: Any) -> torch.Tensor:
        """Compute loss for the batch"""
        # This is a placeholder - implement based on your specific task
        if hasattr(outputs, 'loss'):
            return outputs.loss
        
        # For language modeling tasks
        if 'labels' in batch:
            shift_logits = outputs.logits[..., :-1, :].contiguous()
            shift_labels = batch['labels'][..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            return loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        # Default to MSE loss
        return nn.MSELoss()(outputs.last_hidden_state, batch.get('labels', outputs.last_hidden_state))


def create_sample_dataset(tokenizer, num_samples: int = 1000) -> Dataset:
    """Create a sample dataset for training"""
    # Sample text data
    sample_texts = [
        "This is a sample text for training.",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is fascinating and powerful.",
        "Natural language processing has many applications.",
        "Deep learning models can be very large.",
        "Fine-tuning is an important technique.",
        "Quantization reduces model size and memory usage.",
        "Low-rank adaptation is parameter efficient.",
        "Adaptive methods can improve performance.",
        "Hierarchical approaches provide flexibility."
    ] * (num_samples // 10)
    
    # Tokenize texts
    tokenized = tokenizer(
        sample_texts,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )
    
    # Create dataset
    dataset = Dataset.from_dict({
        'input_ids': tokenized['input_ids'],
        'attention_mask': tokenized['attention_mask'],
        'labels': tokenized['input_ids']  # For language modeling
    })
    
    return dataset


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description="Train AQLoRA-HRS model")
    parser.add_argument("--model_name", type=str, default="microsoft/DialoGPT-medium",
                       help="Model name or path")
    parser.add_argument("--output_dir", type=str, default="./outputs",
                       help="Output directory")
    parser.add_argument("--use_wandb", action="store_true",
                       help="Use Weights & Biases for logging")
    parser.add_argument("--config_file", type=str, default=None,
                       help="Path to config file")
    
    args = parser.parse_args()
    
    # Create config
    if args.config_file and os.path.exists(args.config_file):
        with open(args.config_file, 'r') as f:
            config_dict = json.load(f)
        config = AQLoRAHRSConfig.from_dict(config_dict)
    else:
        config = AQLoRAHRSConfig(
            r=16,
            lora_alpha=32,
            target_modules=["c_attn", "c_proj", "c_fc"],
            task_adaptation=True,
            hierarchical_rank_selection=True,
            adaptive_quantization=True,
            stability_enhancement=True,
            max_steps=1000,
            learning_rate=2e-4
        )
    
    # Create sample dataset
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    train_dataset = create_sample_dataset(tokenizer, num_samples=1000)
    eval_dataset = create_sample_dataset(tokenizer, num_samples=200)
    
    # Create trainer
    trainer = AQLoRATrainer(
        model_name=args.model_name,
        config=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        use_wandb=args.use_wandb
    )
    
    # Print model info
    print("Model Information:")
    print(json.dumps(trainer.aqlora_model.get_model_info(), indent=2))
    
    # Train
    trainer.train(output_dir=args.output_dir)
    
    # Print final statistics
    print("\nFinal Statistics:")
    print(f"Rank Stats: {trainer.aqlora_model.get_rank_stats()}")
    print(f"Stability Stats: {trainer.aqlora_model.get_stability_stats()}")
    print(f"Quantization Stats: {trainer.aqlora_model.get_quantization_stats()}")


if __name__ == "__main__":
    main()

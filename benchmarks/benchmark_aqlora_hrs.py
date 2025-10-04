"""
Comprehensive benchmark script for AQLoRA-HRS
"""

import os
import sys
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, AutoConfig
import numpy as np
import json
import argparse
from typing import Dict, List, Optional, Any, Tuple
import psutil
import GPUtil
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aqlora_hrs import AQLoRAHRS, AQLoRAHRSConfig
from aqlora_hrs.utils import (
    compute_memory_usage, compute_parameter_efficiency,
    compute_quantization_error, compute_rank_utilization
)


class BenchmarkSuite:
    """
    Comprehensive benchmark suite for AQLoRA-HRS
    """
    
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.results = {}
        
    def benchmark_model(
        self,
        model_name: str,
        config: AQLoRAHRSConfig,
        input_shapes: List[Tuple[int, ...]] = [(1, 128), (1, 256), (1, 512)],
        num_iterations: int = 100
    ) -> Dict[str, Any]:
        """
        Benchmark a model with AQLoRA-HRS
        
        Args:
            model_name: Name of the model to benchmark
            config: AQLoRAHRS configuration
            input_shapes: List of input shapes to test
            num_iterations: Number of iterations for timing
        
        Returns:
            Dictionary of benchmark results
        """
        print(f"Benchmarking {model_name} with AQLoRA-HRS...")
        
        # Load model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModel.from_pretrained(model_name).to(self.device)
        
        # Apply AQLoRA-HRS
        aqlora_model = AQLoRAHRS(model, config).to(self.device)
        
        # Benchmark results
        benchmark_results = {
            'model_name': model_name,
            'config': config.to_dict(),
            'device': self.device,
            'input_shapes': input_shapes,
            'num_iterations': num_iterations
        }
        
        # Memory usage
        print("Measuring memory usage...")
        memory_results = self._benchmark_memory(aqlora_model, input_shapes[0])
        benchmark_results['memory'] = memory_results
        
        # Parameter efficiency
        print("Computing parameter efficiency...")
        param_efficiency = self._compute_parameter_efficiency(aqlora_model)
        benchmark_results['parameter_efficiency'] = param_efficiency
        
        # Forward pass timing
        print("Benchmarking forward pass...")
        forward_times = self._benchmark_forward_pass(aqlora_model, input_shapes, num_iterations)
        benchmark_results['forward_times'] = forward_times
        
        # Backward pass timing
        print("Benchmarking backward pass...")
        backward_times = self._benchmark_backward_pass(aqlora_model, input_shapes, num_iterations)
        benchmark_results['backward_times'] = backward_times
        
        # Quantization analysis
        print("Analyzing quantization...")
        quantization_analysis = self._analyze_quantization(aqlora_model)
        benchmark_results['quantization'] = quantization_analysis
        
        # Rank utilization
        print("Computing rank utilization...")
        rank_utilization = self._compute_rank_utilization(aqlora_model)
        benchmark_results['rank_utilization'] = rank_utilization
        
        # Stability analysis
        print("Analyzing stability...")
        stability_analysis = self._analyze_stability(aqlora_model, input_shapes[0])
        benchmark_results['stability'] = stability_analysis
        
        # Accuracy comparison
        print("Comparing accuracy...")
        accuracy_comparison = self._compare_accuracy(model, aqlora_model, input_shapes[0])
        benchmark_results['accuracy'] = accuracy_comparison
        
        return benchmark_results
    
    def _benchmark_memory(self, model: AQLoRAHRS, input_shape: Tuple[int, ...]) -> Dict[str, float]:
        """Benchmark memory usage"""
        # Clear cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Measure baseline memory
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            baseline_memory = torch.cuda.memory_allocated() / 1024**2  # MB
        else:
            baseline_memory = psutil.Process().memory_info().rss / 1024**2  # MB
        
        # Create dummy input
        dummy_input = torch.randn(input_shape).to(self.device)
        
        # Measure memory after forward pass
        with torch.no_grad():
            _ = model(dummy_input)
        
        if torch.cuda.is_available():
            peak_memory = torch.cuda.max_memory_allocated() / 1024**2  # MB
            current_memory = torch.cuda.memory_allocated() / 1024**2  # MB
        else:
            current_memory = psutil.Process().memory_info().rss / 1024**2  # MB
            peak_memory = current_memory
        
        return {
            'baseline_memory_mb': baseline_memory,
            'peak_memory_mb': peak_memory,
            'current_memory_mb': current_memory,
            'memory_usage_mb': peak_memory - baseline_memory
        }
    
    def _compute_parameter_efficiency(self, model: AQLoRAHRS) -> Dict[str, float]:
        """Compute parameter efficiency metrics"""
        # Count original parameters
        original_params = sum(p.numel() for p in model.model.parameters())
        
        # Count LoRA parameters
        lora_params = sum(p.numel() for p in model.get_lora_parameters())
        
        # Estimate quantized parameters (simplified)
        quantized_params = lora_params // 2  # Assuming 4-bit quantization
        
        return compute_parameter_efficiency(original_params, lora_params, quantized_params)
    
    def _benchmark_forward_pass(
        self,
        model: AQLoRAHRS,
        input_shapes: List[Tuple[int, ...]],
        num_iterations: int
    ) -> Dict[str, List[float]]:
        """Benchmark forward pass timing"""
        model.eval()
        times = {f"shape_{shape}": [] for shape in input_shapes}
        
        with torch.no_grad():
            for shape in input_shapes:
                dummy_input = torch.randn(shape).to(self.device)
                
                # Warmup
                for _ in range(10):
                    _ = model(dummy_input)
                
                # Benchmark
                for _ in range(num_iterations):
                    start_time = time.time()
                    _ = model(dummy_input)
                    end_time = time.time()
                    times[f"shape_{shape}"].append(end_time - start_time)
        
        return times
    
    def _benchmark_backward_pass(
        self,
        model: AQLoRAHRS,
        input_shapes: List[Tuple[int, ...]],
        num_iterations: int
    ) -> Dict[str, List[float]]:
        """Benchmark backward pass timing"""
        model.train()
        times = {f"shape_{shape}": [] for shape in input_shapes}
        
        for shape in input_shapes:
            dummy_input = torch.randn(shape).to(self.device)
            dummy_target = torch.randn(shape).to(self.device)
            
            # Warmup
            for _ in range(10):
                output = model(dummy_input)
                loss = nn.MSELoss()(output.last_hidden_state, dummy_target)
                loss.backward()
                model.zero_grad()
            
            # Benchmark
            for _ in range(num_iterations):
                start_time = time.time()
                output = model(dummy_input)
                loss = nn.MSELoss()(output.last_hidden_state, dummy_target)
                loss.backward()
                model.zero_grad()
                end_time = time.time()
                times[f"shape_{shape}"].append(end_time - start_time)
        
        return times
    
    def _analyze_quantization(self, model: AQLoRAHRS) -> Dict[str, Any]:
        """Analyze quantization effects"""
        quantization_stats = model.get_quantization_stats()
        
        # Compute quantization error for each LoRA layer
        quantization_errors = {}
        for name, lora_layer in model.lora_layers.items():
            if hasattr(lora_layer, 'quantizer'):
                # Get original and quantized weights
                original_A = lora_layer.lora_A.weight.data
                quantized_A = lora_layer.quantizer(original_A)
                
                original_B = lora_layer.lora_B.weight.data
                quantized_B = lora_layer.quantizer(original_B)
                
                # Compute quantization error
                error_A = compute_quantization_error(original_A, quantized_A)
                error_B = compute_quantization_error(original_B, quantized_B)
                
                quantization_errors[name] = {
                    'A': error_A,
                    'B': error_B
                }
        
        return {
            'stats': quantization_stats,
            'errors': quantization_errors
        }
    
    def _compute_rank_utilization(self, model: AQLoRAHRS) -> Dict[str, float]:
        """Compute rank utilization for LoRA layers"""
        return compute_rank_utilization(model.model, model.target_modules)
    
    def _analyze_stability(self, model: AQLoRAHRS, input_shape: Tuple[int, ...]) -> Dict[str, Any]:
        """Analyze training stability"""
        model.train()
        stability_metrics = []
        
        dummy_input = torch.randn(input_shape).to(self.device)
        dummy_target = torch.randn(input_shape).to(self.device)
        
        # Run several training steps and collect metrics
        for step in range(50):
            output = model(dummy_input)
            loss = nn.MSELoss()(output.last_hidden_state, dummy_target)
            loss.backward()
            
            # Collect gradient norms
            grad_norms = []
            for param in model.parameters():
                if param.grad is not None:
                    grad_norms.append(param.grad.norm().item())
            
            stability_metrics.append({
                'step': step,
                'loss': loss.item(),
                'grad_norm': np.mean(grad_norms) if grad_norms else 0,
                'grad_std': np.std(grad_norms) if grad_norms else 0
            })
            
            model.zero_grad()
        
        # Compute stability statistics
        losses = [m['loss'] for m in stability_metrics]
        grad_norms = [m['grad_norm'] for m in stability_metrics]
        
        return {
            'loss_mean': np.mean(losses),
            'loss_std': np.std(losses),
            'grad_norm_mean': np.mean(grad_norms),
            'grad_norm_std': np.std(grad_norms),
            'convergence_rate': np.polyfit(range(len(losses)), losses, 1)[0],
            'stability_score': 1.0 / (1.0 + np.std(losses))  # Higher is more stable
        }
    
    def _compare_accuracy(self, original_model: nn.Module, aqlora_model: AQLoRAHRS, input_shape: Tuple[int, ...]) -> Dict[str, float]:
        """Compare accuracy between original and AQLoRA models"""
        original_model.eval()
        aqlora_model.eval()
        
        dummy_input = torch.randn(input_shape).to(self.device)
        
        with torch.no_grad():
            original_output = original_model(dummy_input)
            aqlora_output = aqlora_model(dummy_input)
        
        # Compute similarity metrics
        if hasattr(original_output, 'last_hidden_state') and hasattr(aqlora_output, 'last_hidden_state'):
            orig_hidden = original_output.last_hidden_state
            aqlora_hidden = aqlora_output.last_hidden_state
            
            # Cosine similarity
            cosine_sim = nn.functional.cosine_similarity(
                orig_hidden.flatten(), aqlora_hidden.flatten(), dim=0
            ).item()
            
            # MSE
            mse = nn.functional.mse_loss(orig_hidden, aqlora_hidden).item()
            
            # Relative error
            relative_error = mse / (orig_hidden.norm().item() ** 2 + 1e-8)
            
            return {
                'cosine_similarity': cosine_sim,
                'mse': mse,
                'relative_error': relative_error,
                'accuracy_preservation': cosine_sim
            }
        
        return {'cosine_similarity': 0.0, 'mse': 0.0, 'relative_error': 0.0, 'accuracy_preservation': 0.0}
    
    def run_comprehensive_benchmark(
        self,
        model_names: List[str],
        configs: List[AQLoRAHRSConfig],
        output_dir: str = "./benchmark_results"
    ):
        """Run comprehensive benchmark across multiple models and configurations"""
        os.makedirs(output_dir, exist_ok=True)
        
        all_results = {}
        
        for model_name in model_names:
            print(f"\n{'='*60}")
            print(f"Benchmarking {model_name}")
            print(f"{'='*60}")
            
            model_results = {}
            
            for i, config in enumerate(configs):
                print(f"\nConfiguration {i+1}/{len(configs)}")
                print(f"Config: {config}")
                
                try:
                    result = self.benchmark_model(model_name, config)
                    model_results[f"config_{i+1}"] = result
                    
                    # Save individual result
                    with open(os.path.join(output_dir, f"{model_name}_config_{i+1}.json"), "w") as f:
                        json.dump(result, f, indent=2)
                        
                except Exception as e:
                    print(f"Error benchmarking {model_name} with config {i+1}: {e}")
                    model_results[f"config_{i+1}"] = {"error": str(e)}
            
            all_results[model_name] = model_results
        
        # Save comprehensive results
        with open(os.path.join(output_dir, "comprehensive_results.json"), "w") as f:
            json.dump(all_results, f, indent=2)
        
        # Generate summary report
        self._generate_summary_report(all_results, output_dir)
        
        return all_results
    
    def _generate_summary_report(self, results: Dict[str, Any], output_dir: str):
        """Generate a summary report of benchmark results"""
        report = []
        report.append("# AQLoRA-HRS Benchmark Summary Report")
        report.append("=" * 50)
        
        for model_name, model_results in results.items():
            report.append(f"\n## {model_name}")
            report.append("-" * 30)
            
            for config_name, config_results in model_results.items():
                if "error" in config_results:
                    report.append(f"### {config_name}: ERROR - {config_results['error']}")
                    continue
                
                report.append(f"### {config_name}")
                
                # Memory usage
                if "memory" in config_results:
                    memory = config_results["memory"]
                    report.append(f"- Memory Usage: {memory['memory_usage_mb']:.2f} MB")
                
                # Parameter efficiency
                if "parameter_efficiency" in config_results:
                    eff = config_results["parameter_efficiency"]
                    report.append(f"- Parameter Efficiency: {eff['overall_efficiency']:.4f}")
                    report.append(f"- Compression Ratio: {eff['compression_ratio']:.2f}x")
                
                # Forward pass timing
                if "forward_times" in config_results:
                    forward_times = config_results["forward_times"]
                    for shape, times in forward_times.items():
                        avg_time = np.mean(times)
                        report.append(f"- Forward Pass ({shape}): {avg_time*1000:.2f} ms")
                
                # Accuracy
                if "accuracy" in config_results:
                    acc = config_results["accuracy"]
                    report.append(f"- Accuracy Preservation: {acc['accuracy_preservation']:.4f}")
                
                # Stability
                if "stability" in config_results:
                    stab = config_results["stability"]
                    report.append(f"- Stability Score: {stab['stability_score']:.4f}")
        
        # Write report
        with open(os.path.join(output_dir, "summary_report.md"), "w") as f:
            f.write("\n".join(report))
        
        print(f"Summary report saved to {output_dir}/summary_report.md")


def main():
    """Main benchmark function"""
    parser = argparse.ArgumentParser(description="Benchmark AQLoRA-HRS")
    parser.add_argument("--models", nargs="+", default=["microsoft/DialoGPT-medium"],
                       help="Models to benchmark")
    parser.add_argument("--output_dir", type=str, default="./benchmark_results",
                       help="Output directory for results")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                       help="Device to use for benchmarking")
    
    args = parser.parse_args()
    
    # Create benchmark suite
    benchmark = BenchmarkSuite(device=args.device)
    
    # Define configurations to test
    configs = [
        AQLoRAHRSConfig(
            r=8,
            lora_alpha=16,
            target_modules=["c_attn", "c_proj"],
            hierarchical_rank_selection=False,
            adaptive_quantization=False,
            stability_enhancement=False
        ),
        AQLoRAHRSConfig(
            r=16,
            lora_alpha=32,
            target_modules=["c_attn", "c_proj"],
            hierarchical_rank_selection=True,
            adaptive_quantization=True,
            stability_enhancement=True
        ),
        AQLoRAHRSConfig(
            r=32,
            lora_alpha=64,
            target_modules=["c_attn", "c_proj", "c_fc"],
            hierarchical_rank_selection=True,
            adaptive_quantization=True,
            stability_enhancement=True
        )
    ]
    
    # Run benchmark
    results = benchmark.run_comprehensive_benchmark(
        model_names=args.models,
        configs=configs,
        output_dir=args.output_dir
    )
    
    print(f"\nBenchmark completed! Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()

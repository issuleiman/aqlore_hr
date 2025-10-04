"""
Test suite for AQLoRA-HRS
"""

import unittest
import torch
import torch.nn as nn
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aqlora_hrs import AQLoRAHRS, AQLoRAHRSConfig
from aqlora_hrs.quantization import AdaptiveQuantizer, GroupWiseQuantizer, DynamicQuantizer
from aqlora_hrs.rank_selection import HierarchicalRankSelector, compute_layer_sensitivity
from aqlora_hrs.stability import StabilityEnhancer
from aqlora_hrs.utils import get_optimal_ranks, compute_parameter_efficiency


class TestAQLoRAHRSConfig(unittest.TestCase):
    """Test AQLoRAHRSConfig class"""
    
    def test_config_creation(self):
        """Test basic config creation"""
        config = AQLoRAHRSConfig()
        self.assertEqual(config.r, 16)
        self.assertEqual(config.lora_alpha, 32)
        self.assertTrue(config.task_adaptation)
        self.assertTrue(config.hierarchical_rank_selection)
    
    def test_config_validation(self):
        """Test config validation"""
        # Test invalid rank range
        with self.assertRaises(ValueError):
            AQLoRAHRSConfig(r=2, min_rank=4, max_rank=8)
        
        # Test invalid bit width range
        with self.assertRaises(ValueError):
            AQLoRAHRSConfig(base_bit_width=1, min_bit_width=2, max_bit_width=8)
    
    def test_config_to_dict(self):
        """Test config to dictionary conversion"""
        config = AQLoRAHRSConfig(r=8, lora_alpha=16)
        config_dict = config.to_dict()
        self.assertEqual(config_dict['r'], 8)
        self.assertEqual(config_dict['lora_alpha'], 16)
    
    def test_config_from_dict(self):
        """Test config creation from dictionary"""
        config_dict = {'r': 8, 'lora_alpha': 16, 'task_adaptation': False}
        config = AQLoRAHRSConfig.from_dict(config_dict)
        self.assertEqual(config.r, 8)
        self.assertEqual(config.lora_alpha, 16)
        self.assertFalse(config.task_adaptation)


class TestQuantization(unittest.TestCase):
    """Test quantization modules"""
    
    def test_adaptive_quantizer(self):
        """Test AdaptiveQuantizer"""
        quantizer = AdaptiveQuantizer(bit_width=4)
        
        # Test forward pass
        x = torch.randn(10, 20)
        quantized = quantizer(x)
        
        self.assertEqual(quantized.shape, x.shape)
        self.assertTrue(torch.isfinite(quantized).all())
    
    def test_group_wise_quantizer(self):
        """Test GroupWiseQuantizer"""
        quantizer = GroupWiseQuantizer(bit_width=4, groups=4)
        
        # Test forward pass
        x = torch.randn(16, 32)
        quantized = quantizer(x)
        
        self.assertEqual(quantized.shape, x.shape)
        self.assertTrue(torch.isfinite(quantized).all())
    
    def test_dynamic_quantizer(self):
        """Test DynamicQuantizer"""
        quantizer = DynamicQuantizer(initial_bit_width=4)
        
        # Test forward pass
        x = torch.randn(10, 20)
        quantized = quantizer(x)
        
        self.assertEqual(quantized.shape, x.shape)
        self.assertTrue(torch.isfinite(quantized).all())
    
    def test_quantization_error(self):
        """Test quantization error computation"""
        from aqlora_hrs.utils import compute_quantization_error
        
        original = torch.randn(10, 20)
        quantized = original + torch.randn(10, 20) * 0.1  # Add small noise
        
        error_metrics = compute_quantization_error(original, quantized)
        
        self.assertIn('mse', error_metrics)
        self.assertIn('mae', error_metrics)
        self.assertIn('relative_error', error_metrics)
        self.assertIn('snr_db', error_metrics)
        
        # All metrics should be finite
        for metric, value in error_metrics.items():
            self.assertTrue(np.isfinite(value))


class TestRankSelection(unittest.TestCase):
    """Test rank selection modules"""
    
    def test_hierarchical_rank_selector(self):
        """Test HierarchicalRankSelector"""
        selector = HierarchicalRankSelector(
            base_rank=16,
            min_rank=4,
            max_rank=64
        )
        
        # Test rank selection
        weight = torch.randn(100, 200)
        rank = selector("test_layer", weight)
        
        self.assertGreaterEqual(rank, 4)
        self.assertLessEqual(rank, 64)
    
    def test_layer_sensitivity(self):
        """Test layer sensitivity computation"""
        weight = torch.randn(100, 200)
        activation = torch.randn(50, 100)
        gradient = torch.randn(100, 200)
        
        sensitivity = compute_layer_sensitivity(weight, activation, gradient)
        
        self.assertIsInstance(sensitivity, float)
        self.assertGreater(sensitivity, 0)
    
    def test_get_optimal_ranks(self):
        """Test optimal rank computation"""
        # Create a simple model
        model = nn.Sequential(
            nn.Linear(100, 200),
            nn.Linear(200, 100)
        )
        
        ranks = get_optimal_ranks(
            model,
            target_modules=["Linear"],
            base_rank=16,
            min_rank=4,
            max_rank=64
        )
        
        self.assertIsInstance(ranks, dict)
        for layer_name, rank in ranks.items():
            self.assertGreaterEqual(rank, 4)
            self.assertLessEqual(rank, 64)


class TestStability(unittest.TestCase):
    """Test stability enhancement modules"""
    
    def test_stability_enhancer(self):
        """Test StabilityEnhancer"""
        enhancer = StabilityEnhancer(
            max_grad_norm=1.0,
            stability_threshold=1e-6
        )
        
        # Test forward pass
        weight = torch.randn(100, 200)
        gradient = torch.randn(100, 200)
        
        stabilized_weight = enhancer("test_layer", weight, gradient)
        
        self.assertEqual(stabilized_weight.shape, weight.shape)
        self.assertTrue(torch.isfinite(stabilized_weight).all())
    
    def test_stability_score(self):
        """Test stability score computation"""
        enhancer = StabilityEnhancer()
        
        # Test with normal weights
        weight = torch.randn(100, 200)
        gradient = torch.randn(100, 200)
        
        enhancer("test_layer", weight, gradient)
        score = enhancer.get_stability_score("test_layer")
        
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


class TestAQLoRAHRS(unittest.TestCase):
    """Test main AQLoRAHRS class"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.model = nn.Sequential(
            nn.Linear(100, 200),
            nn.ReLU(),
            nn.Linear(200, 100)
        )
        
        self.config = AQLoRAHRSConfig(
            r=16,
            lora_alpha=32,
            target_modules=["Linear"],
            task_adaptation=True,
            hierarchical_rank_selection=True,
            adaptive_quantization=True,
            stability_enhancement=True
        )
    
    def test_aqlora_hrs_creation(self):
        """Test AQLoRAHRS creation"""
        aqlora_model = AQLoRAHRS(self.model, self.config)
        
        self.assertIsInstance(aqlora_model, AQLoRAHRS)
        self.assertEqual(len(aqlora_model.lora_layers), 2)  # Two Linear layers
    
    def test_forward_pass(self):
        """Test forward pass"""
        aqlora_model = AQLoRAHRS(self.model, self.config)
        
        # Test forward pass
        x = torch.randn(10, 100)
        output = aqlora_model(x)
        
        self.assertEqual(output.shape, (10, 100))
        self.assertTrue(torch.isfinite(output).all())
    
    def test_lora_parameters(self):
        """Test LoRA parameter retrieval"""
        aqlora_model = AQLoRAHRS(self.model, self.config)
        
        lora_params = aqlora_model.get_lora_parameters()
        
        self.assertIsInstance(lora_params, list)
        self.assertGreater(len(lora_params), 0)
        
        for param in lora_params:
            self.assertIsInstance(param, torch.Tensor)
            self.assertTrue(param.requires_grad)
    
    def test_model_info(self):
        """Test model information retrieval"""
        aqlora_model = AQLoRAHRS(self.model, self.config)
        
        info = aqlora_model.get_model_info()
        
        self.assertIn('config', info)
        self.assertIn('target_modules', info)
        self.assertIn('num_lora_layers', info)
        self.assertIn('lora_layer_names', info)
        self.assertIn('quantization_stats', info)
        self.assertIn('rank_stats', info)
        self.assertIn('stability_stats', info)
    
    def test_save_load_lora_weights(self):
        """Test saving and loading LoRA weights"""
        aqlora_model = AQLoRAHRS(self.model, self.config)
        
        # Save weights
        aqlora_model.save_lora_weights("test_weights.pt")
        
        # Create new model and load weights
        new_model = nn.Sequential(
            nn.Linear(100, 200),
            nn.ReLU(),
            nn.Linear(200, 100)
        )
        new_aqlora_model = AQLoRAHRS(new_model, self.config)
        new_aqlora_model.load_lora_weights("test_weights.pt")
        
        # Clean up
        os.remove("test_weights.pt")
    
    def test_merge_lora_weights(self):
        """Test merging LoRA weights"""
        aqlora_model = AQLoRAHRS(self.model, self.config)
        
        # Get original weights
        original_weights = [layer.weight.data.clone() for layer in self.model if hasattr(layer, 'weight')]
        
        # Merge LoRA weights
        aqlora_model.merge_lora_weights()
        
        # Check that weights have changed
        for i, layer in enumerate(self.model):
            if hasattr(layer, 'weight'):
                self.assertFalse(torch.equal(layer.weight.data, original_weights[i]))


class TestUtils(unittest.TestCase):
    """Test utility functions"""
    
    def test_parameter_efficiency(self):
        """Test parameter efficiency computation"""
        original_params = 1000000
        lora_params = 100000
        quantized_params = 50000
        
        efficiency = compute_parameter_efficiency(original_params, lora_params, quantized_params)
        
        self.assertIn('lora_efficiency', efficiency)
        self.assertIn('quantization_efficiency', efficiency)
        self.assertIn('overall_efficiency', efficiency)
        self.assertIn('compression_ratio', efficiency)
        
        # Check that efficiency values are reasonable
        self.assertGreater(efficiency['lora_efficiency'], 0)
        self.assertLess(efficiency['lora_efficiency'], 1)
        self.assertGreater(efficiency['quantization_efficiency'], 0)
        self.assertLess(efficiency['quantization_efficiency'], 1)
    
    def test_memory_usage(self):
        """Test memory usage computation"""
        model = nn.Sequential(
            nn.Linear(100, 200),
            nn.ReLU(),
            nn.Linear(200, 100)
        )
        
        memory_info = compute_memory_usage(model, (10, 100))
        
        self.assertIn('total_params', memory_info)
        self.assertIn('trainable_params', memory_info)
        self.assertIn('param_memory_mb', memory_info)
        self.assertIn('activation_memory_mb', memory_info)
        self.assertIn('total_memory_mb', memory_info)
        
        # Check that all values are positive
        for key, value in memory_info.items():
            if key.endswith('_mb'):
                self.assertGreaterEqual(value, 0)


def run_tests():
    """Run all tests"""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestAQLoRAHRSConfig,
        TestQuantization,
        TestRankSelection,
        TestStability,
        TestAQLoRAHRS,
        TestUtils
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    if success:
        print("\nAll tests passed!")
    else:
        print("\nSome tests failed!")
        sys.exit(1)

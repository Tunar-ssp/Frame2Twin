"""
Nexus3D Comprehensive Test System
=================================

Tests all components with proper isolation and reporting.
"""

import sys
import os
import unittest
import tempfile
import shutil
from pathlib import Path
import numpy as np
import torch

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "Depth-Anything-3" / "src"))

from src.config_manager import ConfigManager
from src.checkpoint_manager import CheckpointManager
from src.logging_system import setup_logging, get_logger
from src.data_pipeline import ImageLoader, BatchProcessor
from src.da3_interface import DA3Model
from src.colmap_interface import COLMAPRunner


class TestLogger:
    """Simple test logger that prints to console."""
    
    @staticmethod
    def info(msg):
        print(f"  [INFO] {msg}")
    
    @staticmethod
    def error(msg):
        print(f"  [ERROR] {msg}")
    
    @staticmethod
    def success(msg):
        print(f"  [PASS] {msg}")
    
    @staticmethod
    def fail(msg):
        print(f"  [FAIL] {msg}")


logger = TestLogger()


class TestConfigManager(unittest.TestCase):
    """Test configuration management."""
    
    def test_default_config_loads(self):
        """Test default config loads without errors."""
        config = ConfigManager()
        self.assertIsNotNone(config.config)
        self.assertEqual(config.config.processing.da3_model_type, "small")
        logger.success("Default config loads correctly")
    
    def test_config_has_required_fields(self):
        """Test config has all required fields."""
        config = ConfigManager()
        
        required = [
            'processing.image_chunk_size',
            'processing.target_resolution',
            'processing.da3_model_type',
            'gpu.device_id',
            'output_dir',
            'log_dir',
        ]
        
        for field in required:
            parts = field.split('.')
            val = config.config
            for p in parts:
                val = getattr(val, p, None)
                if val is None:
                    self.fail(f"Missing config field: {field}")
        
        logger.success("Config has all required fields")


class TestCheckpointManager(unittest.TestCase):
    """Test checkpoint system."""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.config = ConfigManager()
        self.config.config.output_dir = self.temp_dir
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_checkpoint_creation(self):
        """Test checkpoint file is created."""
        cm = CheckpointManager(self.temp_dir, self.config)
        cm.start_stage('colmap')
        cm.complete_stage('colmap', ['test.txt'])
        
        checkpoint_file = Path(self.temp_dir) / '.checkpoints' / 'checkpoints.json'
        self.assertTrue(checkpoint_file.exists())
        logger.success("Checkpoint file created")
    
    def test_stage_completion_detection(self):
        """Test stage completion is detected."""
        cm = CheckpointManager(self.temp_dir, self.config)
        cm.start_stage('colmap')
        cm.complete_stage('colmap', [])
        
        self.assertTrue(cm.is_stage_complete('colmap'))
        logger.success("Stage completion detection works")
    
    def test_existing_output_scanning(self):
        """Test auto-detection of existing outputs."""
        # Create fake COLMAP outputs
        (Path(self.temp_dir) / 'colmap.db').touch()
        (Path(self.temp_dir) / 'sparse').mkdir()
        
        cm = CheckpointManager(self.temp_dir, self.config)
        stages = cm.get_stages_to_run()
        
        # COLMAP should not be in stages to run
        self.assertNotIn('colmap', stages)
        logger.success("Auto-detected existing COLMAP output")


class TestDataPipeline(unittest.TestCase):
    """Test data loading and preprocessing."""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        # Create test images
        for i in range(5):
            img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            cv2.imwrite(str(Path(self.temp_dir) / f"img_{i:03d}.png"), img)
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_image_discovery(self):
        """Test image discovery finds images."""
        loader = ImageLoader(target_size=504)
        images = loader.discover_images(self.temp_dir)
        
        self.assertEqual(len(images), 5)
        logger.success(f"Discovered {len(images)} images")
    
    def test_target_size_is_patch_multiple(self):
        """Test target size is adjusted to patch multiple (14)."""
        loader = ImageLoader(target_size=500)
        
        # Should be adjusted to multiple of 14
        self.assertEqual(loader.target_size % 14, 0)
        logger.success(f"Target size {loader.target_size} is multiple of 14")
    
    def test_image_loading(self):
        """Test image loading returns correct format."""
        loader = ImageLoader(target_size=504)
        images = loader.discover_images(self.temp_dir)
        
        img = loader.load_image(images[0].path)
        self.assertIsNotNone(img)
        self.assertEqual(img.shape, (504, 504, 3))  # Resized to target
        logger.success("Image loading and resizing works")


class TestDA3Interface(unittest.TestCase):
    """Test DA3 model interface."""
    
    @classmethod
    def setUpClass(cls):
        """Load model once for all tests."""
        cls.model = DA3Model(model_type='small', device='cuda')
        cls.loaded = cls.model.load()
    
    def test_model_loads(self):
        """Test DA3 model loads successfully."""
        self.assertTrue(self.loaded, "Model should load successfully")
        self.assertIsNotNone(self.model.model)
        logger.success("DA3 model loads")
    
    def test_infer_single_image(self):
        """Test inference on single image."""
        if not self.loaded:
            self.skipTest("Model not loaded")
        
        batch = torch.randn(1, 3, 504, 504).cuda()
        depths, meta = self.model.infer_batch(batch)
        
        self.assertIsNotNone(depths)
        self.assertEqual(depths.shape, (1, 504, 504))
        logger.success(f"Single image inference: {depths.shape}")
    
    def test_infer_batch(self):
        """Test inference on batch of 3 images."""
        if not self.loaded:
            self.skipTest("Model not loaded")
        
        batch = torch.randn(3, 3, 504, 504).cuda()
        depths, meta = self.model.infer_batch(batch)
        
        self.assertIsNotNone(depths)
        self.assertEqual(depths.shape, (3, 504, 504))
        logger.success(f"Batch inference: {depths.shape}")
    
    def test_output_has_valid_range(self):
        """Test depth output is in valid range."""
        if not self.loaded:
            self.skipTest("Model not loaded")
        
        batch = torch.randn(1, 3, 504, 504).cuda()
        depths, meta = self.model.infer_batch(batch)
        
        self.assertTrue(np.all(depths > 0), "Depth should be positive")
        self.assertTrue(np.all(np.isfinite(depths)), "Depth should be finite")
        logger.success(f"Depth range: [{depths.min():.2f}, {depths.max():.2f}]")


class TestCOLMAPInterface(unittest.TestCase):
    """Test COLMAP interface."""
    
    def test_colmap_binary_found(self):
        """Test COLMAP binary is found."""
        runner = COLMAPRunner()
        self.assertIsNotNone(runner.colmap_bin)
        logger.success(f"COLMAP found: {runner.colmap_bin}")


def run_all_tests():
    """Run all tests with detailed reporting."""
    print("=" * 70)
    print("Nexus3D Comprehensive Test Suite")
    print("=" * 70)
    
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestConfigManager))
    suite.addTests(loader.loadTestsFromTestCase(TestCheckpointManager))
    suite.addTests(loader.loadTestsFromTestCase(TestDataPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestDA3Interface))
    suite.addTests(loader.loadTestsFromTestCase(TestCOLMAPInterface))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    
    if result.wasSuccessful():
        print("\n✓ All tests passed!")
        return 0
    else:
        print("\n✗ Some tests failed!")
        return 1


if __name__ == "__main__":
    # Setup minimal logging
    setup_logging(log_dir='logs', level='ERROR')
    
    # Need cv2 for image tests
    import cv2
    
    sys.exit(run_all_tests())

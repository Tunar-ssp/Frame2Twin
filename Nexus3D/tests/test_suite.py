"""
Test Suite for Nexus3D
======================

Comprehensive unit and integration tests for all components.
"""

import unittest
import tempfile
import numpy as np
import torch
from pathlib import Path
import os
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.logging_system import setup_logging, get_logger, get_metrics
from src.config_manager import ConfigManager, PipelineConfig
from src.memory_manager import MemoryManager, MemoryStats
from src.data_pipeline import ImageLoader, BatchProcessor
from src.alignment import UmeyamaAligner, RANSACRegistration
from src.fusion import TSDFVolume, PointCloudFusion

logger = get_logger(__name__)


class TestLoggingSystem(unittest.TestCase):
    """Test logging system."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def test_logging_initialization(self):
        """Test logging setup."""
        setup_logging(log_dir=self.temp_dir, level="DEBUG")
        test_logger = get_logger(__name__)
        test_logger.info("Test message")
        # Verify log file was created
        log_files = list(Path(self.temp_dir).glob("*.log"))
        self.assertTrue(len(log_files) > 0)

    def test_metrics_recording(self):
        """Test metrics recording."""
        from src.logging_system import record_metric, increment_metric
        record_metric("test_metric", 42)
        increment_metric("counter", 5)
        metrics = get_metrics()
        self.assertEqual(metrics["test_metric"], 42)
        self.assertEqual(metrics["counter"], 5)


class TestConfigManager(unittest.TestCase):
    """Test configuration manager."""

    def test_default_config(self):
        """Test default configuration."""
        config = ConfigManager()
        self.assertIsNotNone(config.config.gpu)
        self.assertGreater(config.config.processing.image_chunk_size, 0)

    def test_config_validation(self):
        """Test configuration validation."""
        config = ConfigManager()
        # Should not raise
        config._validate()

    def test_config_dict_conversion(self):
        """Test config to dict conversion."""
        config = ConfigManager()
        config_dict = config.to_dict()
        self.assertIn("gpu", config_dict)
        self.assertIn("processing", config_dict)

    def test_config_yaml_conversion(self):
        """Test config to YAML conversion."""
        config = ConfigManager()
        yaml_str = config.to_yaml()
        self.assertIn("gpu:", yaml_str)
        self.assertIn("processing:", yaml_str)


class TestMemoryManager(unittest.TestCase):
    """Test memory management."""

    def setUp(self):
        self.mem_manager = MemoryManager(
            warning_threshold=0.7,
            critical_threshold=0.9,
        )

    def test_memory_stats(self):
        """Test memory statistics."""
        stats = self.mem_manager.get_stats()
        self.assertIsNotNone(stats.gpu_percent)
        self.assertIsNotNone(stats.cpu_percent)
        self.assertGreaterEqual(stats.gpu_percent, 0.0)
        self.assertLessEqual(stats.gpu_percent, 1.0)

    def test_batch_size_estimation(self):
        """Test batch size estimation."""
        batch_size = self.mem_manager.estimate_batch_size(item_size_mb=100)
        self.assertGreaterEqual(batch_size, 1)

    def test_context_manager(self):
        """Test context manager."""
        with self.mem_manager:
            stats = self.mem_manager.get_last_stats()
            # Should be monitoring
            self.assertIsNotNone(stats)

    def tearDown(self):
        self.mem_manager.stop_monitoring()


class TestImageLoader(unittest.TestCase):
    """Test image loading."""

    def setUp(self):
        self.loader = ImageLoader(num_threads=2)
        self.temp_dir = tempfile.mkdtemp()

    def test_image_discovery(self):
        """Test image discovery."""
        # Create dummy images
        import cv2
        for i in range(3):
            img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
            cv2.imwrite(os.path.join(self.temp_dir, f"test_{i}.png"), img)

        images = self.loader.discover_images(self.temp_dir)
        self.assertEqual(len(images), 3)

    def test_image_loading(self):
        """Test image loading."""
        import cv2
        # Create dummy image
        test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        img_path = os.path.join(self.temp_dir, "test.png")
        cv2.imwrite(img_path, test_img)

        loaded = self.loader.load_image(img_path)
        self.assertEqual(loaded.shape, (256, 256, 3))

    def test_image_to_tensor(self):
        """Test image to tensor conversion."""
        img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        tensor = self.loader.to_tensor(img)
        self.assertEqual(tensor.shape, (1, 3, 256, 256))
        self.assertLess(tensor.max(), 2.0)  # Should be normalized
        self.assertGreaterEqual(tensor.min(), 0.0)

    def tearDown(self):
        self.loader.shutdown()


class TestAlignment(unittest.TestCase):
    """Test alignment systems."""

    def test_umeyama_alignment(self):
        """Test Umeyama alignment."""
        # Create synthetic point clouds
        source = np.random.randn(100, 3)
        # Create target with known transformation
        angle = np.pi / 4
        R = np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ])
        t = np.array([1.0, 2.0, 3.0])
        target = (source @ R.T) + t

        T, scale, _ = UmeyamaAligner.align_points(source, target)

        # Check alignment quality
        transformed = (T[:3, :3] @ source.T).T + T[:3, 3]
        error = np.mean(np.linalg.norm(transformed - target, axis=1))
        self.assertLess(error, 0.1)  # Small error expected

    def test_ransac_registration(self):
        """Test RANSAC registration."""
        ransac = RANSACRegistration(max_iterations=1000)

        # Create synthetic point clouds
        source = np.random.randn(100, 3)
        target = source + np.array([0.5, 0.5, 0.5])

        T, inlier_ratio, inliers = ransac.register(source, target)

        self.assertGreater(inlier_ratio, 0.5)  # Should find many inliers
        self.assertEqual(len(inliers), len(source))


class TestFusion(unittest.TestCase):
    """Test fusion systems."""

    def test_tsdf_volume_creation(self):
        """Test TSDF volume creation."""
        tsdf = TSDFVolume(voxel_size=0.01, volume_size=1.0)
        self.assertEqual(tsdf.grid_dims, 100)

    def test_point_cloud_fusion(self):
        """Test point cloud fusion."""
        fusion = PointCloudFusion()
        
        # Create synthetic depth and pose
        depth = np.ones((256, 256), dtype=np.float32) * 2.0
        pose = np.eye(4)
        camera_matrix = np.array([
            [256, 0, 128],
            [0, 256, 128],
            [0, 0, 1],
        ])

        fusion.add_frame(depth, pose, camera_matrix)

        pc = fusion.get_point_cloud()
        self.assertGreater(len(pc), 0)


class TestIntegration(unittest.TestCase):
    """Integration tests."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def test_pipeline_initialization(self):
        """Test pipeline can be initialized."""
        from src.pipeline import Nexus3DPipeline
        config = ConfigManager()
        config.config.input_image_dir = self.temp_dir
        config.config.output_dir = os.path.join(self.temp_dir, "output")

        pipeline = Nexus3DPipeline(config)
        self.assertIsNotNone(pipeline.device)
        self.assertIsNotNone(pipeline.memory_manager)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)


def run_tests():
    """Run all tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestLoggingSystem))
    suite.addTests(loader.loadTestsFromTestCase(TestConfigManager))
    suite.addTests(loader.loadTestsFromTestCase(TestMemoryManager))
    suite.addTests(loader.loadTestsFromTestCase(TestImageLoader))
    suite.addTests(loader.loadTestsFromTestCase(TestAlignment))
    suite.addTests(loader.loadTestsFromTestCase(TestFusion))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)

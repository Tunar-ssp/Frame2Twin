"""
Nexus3D Test Configuration and Fixtures
=======================================

Shared fixtures and utilities for all tests.
"""

import sys
import os
import pytest
import tempfile
import shutil
import numpy as np
import torch
from pathlib import Path
from typing import Generator, Any
import cv2

# Add project paths
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "Depth-Anything-3" / "src"))

from src.config_manager import ConfigManager
from src.checkpoint_manager import CheckpointManager
from src.data_pipeline import ImageLoader, BatchProcessor
from src.da3_interface import DA3Model
from src.colmap_interface import COLMAPRunner
from src.memory_manager import MemoryManager


# =============================================================================
# Path Fixtures
# =============================================================================

@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return project root directory."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """Return test data directory, create if needed."""
    data_dir = PROJECT_ROOT / "tests" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


@pytest.fixture(scope="function")
def temp_dir() -> Generator[Path, None, None]:
    """Create temporary directory for test, cleanup after."""
    tmp = tempfile.mkdtemp(prefix="nexus3d_test_")
    yield Path(tmp)
    shutil.rmtree(tmp, ignore_errors=True)


# =============================================================================
# Configuration Fixtures
# =============================================================================

@pytest.fixture(scope="function")
def config() -> ConfigManager:
    """Create fresh config manager."""
    return ConfigManager()


@pytest.fixture(scope="function")
def test_config(temp_dir: Path) -> ConfigManager:
    """Create config with test-specific paths."""
    cfg = ConfigManager()
    cfg.config.output_dir = str(temp_dir / "output")
    cfg.config.log_dir = str(temp_dir / "logs")
    cfg.config.processing.target_resolution = 504
    cfg.config.processing.image_chunk_size = 5
    return cfg


# =============================================================================
# Checkpoint Fixtures
# =============================================================================

@pytest.fixture(scope="function")
def checkpoint_manager(temp_dir: Path, test_config: ConfigManager) -> CheckpointManager:
    """Create checkpoint manager with temp directory."""
    return CheckpointManager(str(temp_dir), test_config)


@pytest.fixture(scope="function")
def completed_colmap_checkpoint(temp_dir: Path, test_config: ConfigManager) -> CheckpointManager:
    """Create checkpoint manager with COLMAP already completed."""
    # Create fake COLMAP outputs
    (temp_dir / "colmap.db").touch()
    (temp_dir / "sparse").mkdir()
    (temp_dir / "sparse" / "0").mkdir()
    
    return CheckpointManager(str(temp_dir), test_config)


# =============================================================================
# Image Data Fixtures
# =============================================================================

@pytest.fixture(scope="function")
def test_images(temp_dir: Path) -> Path:
    """Create synthetic test images."""
    img_dir = temp_dir / "images"
    img_dir.mkdir()
    
    # Create 10 test images with varying sizes
    for i in range(10):
        # Random size between 480-720
        h = np.random.randint(480, 721)
        w = np.random.randint(640, 961)
        img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        
        # Add some structure (gradient + noise) for realism
        x_grad = np.linspace(0, 1, w)
        y_grad = np.linspace(0, 1, h)
        gradient = np.outer(y_grad, x_grad) * 255
        img = (img * 0.5 + gradient[:, :, None] * 0.5).astype(np.uint8)
        
        cv2.imwrite(str(img_dir / f"test_{i:03d}.jpg"), img)
    
    return img_dir


@pytest.fixture(scope="function")
def test_images_504(temp_dir: Path) -> Path:
    """Create test images that are already 504x504 (DA3 patch multiple)."""
    img_dir = temp_dir / "images_504"
    img_dir.mkdir()
    
    for i in range(5):
        img = np.random.randint(0, 255, (504, 504, 3), dtype=np.uint8)
        cv2.imwrite(str(img_dir / f"img_{i:03d}.png"), img)
    
    return img_dir


@pytest.fixture(scope="function")
def sample_tensor() -> torch.Tensor:
    """Return sample image tensor (3, 504, 504)."""
    return torch.randn(3, 504, 504)


@pytest.fixture(scope="function")
def sample_batch() -> torch.Tensor:
    """Return sample batch tensor (3, 3, 504, 504)."""
    return torch.randn(3, 3, 504, 504)


# =============================================================================
# Component Fixtures
# =============================================================================

@pytest.fixture(scope="function")
def image_loader() -> ImageLoader:
    """Create image loader with 504 target size."""
    return ImageLoader(target_size=504, num_threads=2)


@pytest.fixture(scope="function")
def memory_manager() -> MemoryManager:
    """Create memory manager for GPU 0."""
    return MemoryManager(gpu_id=0)


@pytest.fixture(scope="function")
def da3_model() -> Generator[DA3Model, None, None]:
    """Create and load DA3 model (yields None if CUDA not available)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    
    model = DA3Model(model_type="small", device="cuda")
    if not model.load():
        pytest.skip("Failed to load DA3 model")
    
    yield model
    
    # Cleanup
    del model.model
    torch.cuda.empty_cache()


@pytest.fixture(scope="function")
def colmap_runner() -> COLMAPRunner:
    """Create COLMAP runner."""
    return COLMAPRunner()


# =============================================================================
# Mock Fixtures
# =============================================================================

@pytest.fixture(scope="function")
def mock_prediction() -> dict:
    """Return mock DA3 prediction output."""
    return {
        "depth": np.random.rand(1, 504, 504).astype(np.float32),
        "conf": np.random.rand(1, 504, 504).astype(np.float32),
        "extrinsics": np.eye(4, dtype=np.float32)[None],
        "intrinsics": np.eye(3, dtype=np.float32)[None],
    }


@pytest.fixture(scope="function")
def mock_colmap_outputs(temp_dir: Path) -> Path:
    """Create mock COLMAP output structure."""
    sparse_dir = temp_dir / "sparse"
    sparse_dir.mkdir()
    
    # Create cameras.txt
    (sparse_dir / "cameras.txt").write_text("""# Camera list with one line of data per camera:
# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]
1 PINHOLE 504 504 500 500 252 252
""")
    
    # Create images.txt
    (sparse_dir / "images.txt").write_text("""# Image list with two lines of data per image:
# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
1 1 0 0 0 0 0 0 1 test_001.jpg
""")
    
    # Create points3D.txt
    (sparse_dir / "points3D.txt").write_text("""# 3D point list with one line of data per point:
# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]
1 0.1 0.2 0.3 255 128 64 0.5 1 1
""")
    
    return sparse_dir


# =============================================================================
# Pytest Hooks
# =============================================================================

def pytest_configure(config):
    """Configure pytest."""
    config.addinivalue_line("markers", "slow: marks tests as slow (deselect with '-m not slow')")
    config.addinivalue_line("markers", "gpu: marks tests that require GPU")
    config.addinivalue_line("markers", "colmap: marks tests that require COLMAP")


def pytest_collection_modifyitems(config, items):
    """Modify test collection."""
    for item in items:
        # Mark GPU tests
        if "gpu" in item.nodeid or "cuda" in item.nodeid:
            item.add_marker(pytest.mark.gpu)
        
        # Mark slow tests
        if "integration" in item.nodeid or "benchmark" in item.nodeid:
            item.add_marker(pytest.mark.slow)


# =============================================================================
# Assertion Helpers
# =============================================================================

class TensorAsserts:
    """Custom tensor assertions."""
    
    @staticmethod
    def assert_valid_depth(depth: np.ndarray, msg: str = ""):
        """Assert depth array is valid."""
        assert depth is not None, f"Depth is None {msg}"
        assert isinstance(depth, np.ndarray), f"Depth is not ndarray: {type(depth)} {msg}"
        assert np.all(np.isfinite(depth)), f"Depth contains NaN/Inf {msg}"
        assert np.all(depth > 0), f"Depth contains non-positive values {msg}"
    
    @staticmethod
    def assert_shape(actual: tuple, expected: tuple, msg: str = ""):
        """Assert tensor shape matches expected."""
        assert actual == expected, f"Shape mismatch: {actual} != {expected} {msg}"


@pytest.fixture(scope="function")
def tensor_asserts() -> TensorAsserts:
    """Return tensor assertion helpers."""
    return TensorAsserts()

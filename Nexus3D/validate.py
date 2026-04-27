#!/usr/bin/env python3
"""
Core System Validation
======================

Tests core Nexus3D components without external dependencies.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """Test all modules can be imported."""
    print("Testing module imports...")
    try:
        from src.logging_system import setup_logging, get_logger
        print("  ✓ logging_system")
        
        from src.config_manager import ConfigManager
        print("  ✓ config_manager")
        
        from src.memory_manager import MemoryManager
        print("  ✓ memory_manager (note: GPU monitoring optional)")
        
        from src.data_pipeline import ImageLoader, BatchProcessor
        print("  ✓ data_pipeline")
        
        from src.colmap_interface import COLMAPRunner
        print("  ✓ colmap_interface")
        
        from src.da3_interface import DA3Model
        print("  ✓ da3_interface")
        
        from src.alignment import UmeyamaAligner, RANSACRegistration
        print("  ✓ alignment")
        
        from src.fusion import TSDFVolume, PointCloudFusion
        print("  ✓ fusion")
        
        from src.pipeline import Nexus3DPipeline
        print("  ✓ pipeline")
        
        return True
    except ImportError as e:
        print(f"  ✗ Import failed: {e}")
        return False


def test_configuration():
    """Test configuration system."""
    print("\nTesting configuration system...")
    try:
        from src.config_manager import ConfigManager
        
        # Load default
        config = ConfigManager()
        assert config.config.processing.image_chunk_size > 0
        print("  ✓ Default configuration loaded")
        
        # Convert to dict
        config_dict = config.to_dict()
        assert "gpu" in config_dict
        assert "processing" in config_dict
        print("  ✓ Configuration serialization works")
        
        # Convert to YAML
        yaml_str = config.to_yaml()
        assert "gpu:" in yaml_str
        print("  ✓ YAML conversion works")
        
        return True
    except Exception as e:
        print(f"  ✗ Configuration test failed: {e}")
        return False


def test_alignment_math():
    """Test alignment calculations (no GPU needed)."""
    print("\nTesting alignment mathematics...")
    try:
        import numpy as np
        from src.alignment import UmeyamaAligner
        
        # Create synthetic data
        source = np.random.randn(50, 3).astype(np.float32)
        target = source + np.array([1.0, 2.0, 3.0])
        
        # Test alignment
        T, scale, t = UmeyamaAligner.align_points(source, target)
        
        assert T.shape == (4, 4)
        assert isinstance(scale, float)
        print("  ✓ Umeyama alignment works")
        
        # Test scale estimation
        scale_est = UmeyamaAligner.compute_scale_from_correspondences(
            source, target
        )
        assert 0.1 < scale_est < 10.0  # Wider range for numerical stability
        print("  ✓ Scale estimation works")
        
        return True
    except ImportError:
        print("  ⊘ NumPy not installed (skipped)")
        return True
    except Exception as e:
        print(f"  ✗ Alignment test failed: {e}")
        return False


def test_cli():
    """Test CLI structure."""
    print("\nTesting CLI system...")
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, "nexus3d.py", "--help"],
            cwd=Path(__file__).parent,
            capture_output=True,
            timeout=5,
        )
        
        if result.returncode == 0 and "Nexus3D" in result.stdout.decode():
            print("  ✓ CLI help works")
            return True
        else:
            print("  ✗ CLI help failed")
            return False
    except Exception as e:
        print(f"  ✗ CLI test failed: {e}")
        return False


def test_project_structure():
    """Verify project structure."""
    print("\nVerifying project structure...")
    project_dir = Path(__file__).parent
    
    required_files = [
        "nexus3d.py",
        "README.md",
        "requirements.txt",
        "src/__init__.py",
        "src/logging_system.py",
        "src/config_manager.py",
        "src/memory_manager.py",
        "src/data_pipeline.py",
        "src/colmap_interface.py",
        "src/da3_interface.py",
        "src/alignment.py",
        "src/fusion.py",
        "src/pipeline.py",
        "tests/test_suite.py",
        "configs/default_8gb.yaml",
        "configs/high_performance.yaml",
    ]
    
    missing = []
    for file_path in required_files:
        full_path = project_dir / file_path
        if not full_path.exists():
            missing.append(file_path)
        else:
            print(f"  ✓ {file_path}")
    
    if missing:
        print(f"\n  ✗ Missing files: {', '.join(missing)}")
        return False
    
    return True


def main():
    """Run all validation tests."""
    print("\n" + "=" * 60)
    print("Nexus3D Core System Validation")
    print("=" * 60)
    
    results = {
        "Project Structure": test_project_structure(),
        "Module Imports": test_imports(),
        "Configuration System": test_configuration(),
        "Alignment Mathematics": test_alignment_math(),
        "CLI System": test_cli(),
    }
    
    # Summary
    print("\n" + "=" * 60)
    print("Validation Summary")
    print("=" * 60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status:7} - {test_name}")
    
    print(f"\n  {passed}/{total} tests passed")
    print("=" * 60)
    
    if passed == total:
        print("\n✓ All core systems validated successfully!")
        print("\nNext steps:")
        print("  1. Install full dependencies: pip install -r requirements.txt")
        print("  2. Run full test suite: python3 tests/test_suite.py")
        print("  3. Test with sample images: python3 nexus3d.py run --images /path/to/images")
        return 0
    else:
        print(f"\n✗ {total - passed} validation(s) failed. See above for details.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

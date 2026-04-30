"""
Integration Tests
=================

End-to-end tests of the full pipeline.
"""

import pytest
import sys
from pathlib import Path

# Ensure paths
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "Depth-Anything-3" / "src"))


@pytest.mark.slow
@pytest.mark.gpu
class TestFullPipeline:
    """Test full pipeline execution."""
    
    def test_pipeline_initializes(self, test_config):
        """Pipeline should initialize without errors."""
        from src.pipeline import Nexus3DPipeline
        
        pipeline = Nexus3DPipeline(test_config)
        
        assert pipeline is not None
        assert pipeline.device is not None
    
    def test_pipeline_finds_images(self, test_config, test_images):
        """Pipeline should discover images."""
        from src.pipeline import Nexus3DPipeline
        from src.data_pipeline import ImageLoader
        
        test_config.config.input_image_dir = str(test_images)
        
        loader = ImageLoader(target_size=504)
        images = loader.discover_images(str(test_images))
        
        assert len(images) > 0


@pytest.mark.slow
class TestCheckpointIntegration:
    """Test checkpoint system with pipeline."""
    
    def test_resumes_from_checkpoint(self, temp_dir, test_config):
        """Pipeline should resume from checkpoint."""
        from src.checkpoint_manager import CheckpointManager
        
        # Simulate COLMAP completion
        (temp_dir / "colmap.db").touch()
        (temp_dir / "sparse").mkdir()
        
        cm = CheckpointManager(str(temp_dir), test_config)
        stages = cm.get_stages_to_run()
        
        # Should skip COLMAP
        assert "colmap" not in stages


@pytest.mark.slow
@pytest.mark.gpu
class TestDA3COLMAPIntegration:
    """Test DA3 with COLMAP poses."""
    
    def test_da3_uses_colmap_extrinsics(self, da3_model):
        """DA3 should accept COLMAP extrinsics."""
        import torch
        import numpy as np
        
        batch = torch.randn(1, 3, 504, 504).cuda()
        
        # Create fake COLMAP extrinsic (4x4 matrix)
        extrinsics = np.eye(4, dtype=np.float32)
        extrinsics[0, 3] = 1.0  # Translate x
        
        depths, meta = da3_model.infer_batch(batch, extrinsics=extrinsics)
        
        assert depths is not None
        assert meta["has_extrinsics"] is True

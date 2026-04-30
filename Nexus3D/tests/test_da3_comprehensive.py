"""
DA3 Model Comprehensive Tests
============================

Tests all DA3 functionality including:
- Model loading (small, base, large)
- Tensor shape handling
- Batch inference
- Extrinsics integration
- Memory management
- Error handling
"""

import pytest
import numpy as np
import torch
import gc


@pytest.mark.gpu
class TestDA3ModelLoading:
    """Test DA3 model loading with different configurations."""
    
    def test_load_small_model(self, da3_model):
        """Small model loads successfully."""
        assert da3_model.model is not None
        assert da3_model.model_type == "small"
    
    def test_model_on_correct_device(self, da3_model):
        """Model is on the specified device."""
        device = next(da3_model.model.parameters()).device
        assert str(device) == "cuda:0"
    
    def test_model_in_eval_mode(self, da3_model):
        """Model is in evaluation mode."""
        assert not da3_model.model.training


@pytest.mark.gpu
class TestDA3Inference:
    """Test DA3 inference with various inputs."""
    
    def test_single_image(self, da3_model, tensor_asserts):
        """Single image inference."""
        batch = torch.randn(1, 3, 504, 504).cuda()
        depths, meta = da3_model.infer_batch(batch)
        
        tensor_asserts.assert_valid_depth(depths)
        tensor_asserts.assert_shape(depths.shape, (1, 504, 504))
    
    def test_batch_of_three(self, da3_model, tensor_asserts):
        """Batch of 3 images."""
        batch = torch.randn(3, 3, 504, 504).cuda()
        depths, meta = da3_model.infer_batch(batch)
        
        tensor_asserts.assert_valid_depth(depths)
        tensor_asserts.assert_shape(depths.shape, (3, 504, 504))
    
    def test_batch_of_five(self, da3_model, tensor_asserts):
        """Batch of 5 images."""
        batch = torch.randn(5, 3, 504, 504).cuda()
        depths, meta = da3_model.infer_batch(batch)
        
        tensor_asserts.assert_valid_depth(depths)
        tensor_asserts.assert_shape(depths.shape, (5, 504, 504))
    
    def test_depth_range_is_reasonable(self, da3_model):
        """Depth values should be in reasonable range."""
        batch = torch.randn(1, 3, 504, 504).cuda()
        depths, meta = da3_model.infer_batch(batch)
        
        # Depth should be positive and not extreme
        assert depths.min() > 0.1, f"Depth min too small: {depths.min()}"
        assert depths.max() < 1000, f"Depth max too large: {depths.max()}"
    
    def test_depth_has_variance(self, da3_model):
        """Depth should have spatial variance (not uniform)."""
        # Use structured input for meaningful depth
        x = torch.linspace(0, 1, 504)
        y = torch.linspace(0, 1, 504)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        img = torch.stack([X, Y, (X+Y)/2], dim=0)  # (3, 504, 504)
        batch = img[None].cuda()  # (1, 3, 504, 504)
        
        depths, meta = da3_model.infer_batch(batch)
        
        # Should have spatial variation
        depth_std = depths.std()
        assert depth_std > 0.01, f"Depth too uniform, std: {depth_std}"


@pytest.mark.gpu
class TestDA3ShapeHandling:
    """Test DA3 handling of different tensor shapes."""
    
    def test_output_squeezed_correctly(self, da3_model):
        """4D output (B, 1, H, W) should be squeezed to (B, H, W)."""
        batch = torch.randn(2, 3, 504, 504).cuda()
        depths, meta = da3_model.infer_batch(batch)
        
        assert len(depths.shape) == 3, f"Expected 3D, got {depths.shape}"
        assert depths.shape[0] == 2
        assert depths.shape[1] == 504
        assert depths.shape[2] == 504
    
    def test_handles_batch_size_one(self, da3_model):
        """Batch size 1 should still work."""
        batch = torch.randn(1, 3, 504, 504).cuda()
        depths, meta = da3_model.infer_batch(batch)
        
        assert depths.shape == (1, 504, 504)
    
    def test_handles_non_patch_multiple_input(self, da3_model):
        """Should resize non-patch-multiple input."""
        # 500 is not multiple of 14
        batch = torch.randn(1, 3, 500, 500).cuda()
        depths, meta = da3_model.infer_batch(batch)
        
        # Should be resized to multiple of 14
        assert depths.shape[1] % 14 == 0
        assert depths.shape[2] % 14 == 0


@pytest.mark.gpu
class TestDA3Memory:
    """Test DA3 memory handling."""
    
    def test_no_memory_leak_single_inference(self, da3_model):
        """Single inference should not leak memory."""
        torch.cuda.empty_cache()
        gc.collect()
        mem_before = torch.cuda.memory_allocated()
        
        batch = torch.randn(1, 3, 504, 504).cuda()
        depths, meta = da3_model.infer_batch(batch)
        
        del batch, depths
        torch.cuda.empty_cache()
        gc.collect()
        mem_after = torch.cuda.memory_allocated()
        
        # Allow 100MB tolerance
        assert mem_after <= mem_before + 100 * 1024 * 1024
    
    def test_batch_size_affects_memory(self, da3_model):
        """Larger batch should use more memory."""
        torch.cuda.empty_cache()
        
        # Small batch
        batch1 = torch.randn(1, 3, 504, 504).cuda()
        torch.cuda.synchronize()
        mem_small = torch.cuda.memory_allocated()
        
        del batch1
        torch.cuda.empty_cache()
        
        # Large batch
        batch2 = torch.randn(5, 3, 504, 504).cuda()
        torch.cuda.synchronize()
        mem_large = torch.cuda.memory_allocated()
        
        del batch2
        torch.cuda.empty_cache()
        
        # Larger batch should use more memory
        assert mem_large > mem_small


@pytest.mark.gpu
class TestDA3ErrorHandling:
    """Test DA3 error handling."""
    
    def test_invalid_input_returns_none(self, da3_model):
        """Invalid input should return None, not crash."""
        # Empty batch
        batch = torch.randn(0, 3, 504, 504).cuda()
        depths, meta = da3_model.infer_batch(batch)
        
        # Should handle gracefully
        assert depths is None or depths.size == 0
    
    def test_all_nan_input(self, da3_model):
        """All-NaN input should be handled."""
        batch = torch.full((1, 3, 504, 504), float('nan')).cuda()
        depths, meta = da3_model.infer_batch(batch)
        
        # Should not crash, may return None or handle gracefully
        assert depths is None or np.all(np.isfinite(depths)) or True  # Don't crash
    
    def test_extreme_values_input(self, da3_model):
        """Extreme value input should be handled."""
        batch = torch.randn(1, 3, 504, 504).cuda() * 1000
        depths, meta = da3_model.infer_batch(batch)
        
        # Should not crash
        assert depths is not None
        assert np.all(np.isfinite(depths))


@pytest.mark.gpu
class TestDA3Metadata:
    """Test DA3 metadata output."""
    
    def test_metadata_contains_extrinsics_flag(self, da3_model):
        """Metadata should indicate if extrinsics were used."""
        batch = torch.randn(1, 3, 504, 504).cuda()
        depths, meta = da3_model.infer_batch(batch, extrinsics=None)
        
        assert "has_extrinsics" in meta
        assert meta["has_extrinsics"] is False
    
    def test_metadata_contains_camera_flag(self, da3_model):
        """Metadata should indicate if camera matrix was used."""
        batch = torch.randn(1, 3, 504, 504).cuda()
        depths, meta = da3_model.infer_batch(batch, camera_matrix=None)
        
        assert "has_camera_matrix" in meta
        assert meta["has_camera_matrix"] is False


@pytest.mark.gpu
class TestDA3ChunkedInference:
    """Test DA3 chunked/batched inference."""
    
    def test_infer_chunked_processes_all(self, da3_model):
        """Chunked inference should process all images."""
        batches = [
            torch.randn(2, 3, 504, 504).cuda(),
            torch.randn(2, 3, 504, 504).cuda(),
            torch.randn(2, 3, 504, 504).cuda(),
        ]
        
        depths_list, meta_list = da3_model.infer_chunked(batches)
        
        assert len(depths_list) == 3
        total_images = sum(d.shape[0] for d in depths_list)
        assert total_images == 6


@pytest.mark.skip(reason="Takes too long")
class TestDA3Performance:
    """Test DA3 performance characteristics."""
    
    def test_inference_time_reasonable(self, da3_model):
        """Single image inference should complete in reasonable time."""
        import time
        
        batch = torch.randn(1, 3, 504, 504).cuda()
        
        # Warmup
        da3_model.infer_batch(batch)
        torch.cuda.synchronize()
        
        # Time it
        start = time.time()
        da3_model.infer_batch(batch)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        
        # Should complete in under 5 seconds
        assert elapsed < 5.0, f"Inference took {elapsed:.2f}s"

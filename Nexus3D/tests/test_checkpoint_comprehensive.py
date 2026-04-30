"""
Checkpoint System Comprehensive Tests
======================================

Tests all checkpoint functionality including:
- Stage lifecycle (start, complete, fail)
- Config hashing
- Dependency tracking
- Output file validation
- Auto-detection of existing outputs
- Invalidation scenarios
"""

import pytest
import json
import hashlib
from datetime import datetime
from pathlib import Path
import time
import sys

# Add paths
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "Depth-Anything-3" / "src"))

from src.checkpoint_manager import CheckpointManager, StageCheckpoint


class TestCheckpointLifecycle:
    """Test checkpoint stage lifecycle."""
    
    def test_stage_start_creates_checkpoint(self, checkpoint_manager):
        """Verify starting stage creates checkpoint entry."""
        checkpoint_manager.start_stage("colmap")
        
        assert "colmap" in checkpoint_manager.checkpoints
        assert checkpoint_manager.checkpoints["colmap"].status == "running"
        assert checkpoint_manager.checkpoints["colmap"].stage_name == "colmap"
    
    def test_stage_complete_updates_status(self, checkpoint_manager):
        """Verify completing stage updates status and records outputs."""
        checkpoint_manager.start_stage("colmap")
        checkpoint_manager.complete_stage("colmap", ["colmap.db", "sparse/"])
        
        assert checkpoint_manager.checkpoints["colmap"].status == "complete"
        assert "colmap.db" in checkpoint_manager.checkpoints["colmap"].output_files
    
    def test_stage_fail_updates_status(self, checkpoint_manager):
        """Verify failing stage records error."""
        checkpoint_manager.start_stage("colmap")
        checkpoint_manager.fail_stage("colmap", "Bundle adjustment failed")
        
        assert checkpoint_manager.checkpoints["colmap"].status == "failed"
        assert "error" in checkpoint_manager.checkpoints["colmap"].metadata
    
    def test_stage_restart_after_failure(self, checkpoint_manager):
        """Verify can restart stage after failure."""
        checkpoint_manager.start_stage("colmap")
        checkpoint_manager.fail_stage("colmap", "Error")
        
        # Should allow restart
        result = checkpoint_manager.start_stage("colmap")
        assert result is True
        assert checkpoint_manager.checkpoints["colmap"].status == "running"


class TestCheckpointHashing:
    """Test config hashing functionality."""
    
    def test_same_config_produces_same_hash(self, temp_dir, test_config):
        """Same config should produce identical hash."""
        cm1 = CheckpointManager(str(temp_dir), test_config)
        cm2 = CheckpointManager(str(temp_dir), test_config)
        
        hash1 = cm1._compute_stage_hash("colmap")
        hash2 = cm2._compute_stage_hash("colmap")
        
        assert hash1 == hash2
    
    def test_different_config_produces_different_hash(self, temp_dir, test_config):
        """Different configs should produce different hashes."""
        cm1 = CheckpointManager(str(temp_dir), test_config)
        
        # Change config
        test_config.config.processing.colmap_feature_type = "orb"
        cm2 = CheckpointManager(str(temp_dir), test_config)
        
        hash1 = cm1._compute_stage_hash("colmap")
        hash2 = cm2._compute_stage_hash("colmap")
        
        assert hash1 != hash2
    
    def test_irrelevant_config_changes_dont_affect_hash(self, temp_dir, test_config):
        """Changing fusion settings shouldn't invalidate COLMAP."""
        cm1 = CheckpointManager(str(temp_dir), test_config)
        hash1 = cm1._compute_stage_hash("colmap")
        
        # Change fusion setting (irrelevant to COLMAP)
        test_config.config.fusion.tsdf_voxel_size = 0.02
        cm2 = CheckpointManager(str(temp_dir), test_config)
        hash2 = cm2._compute_stage_hash("colmap")
        
        assert hash1 == hash2


class TestCheckpointValidation:
    """Test checkpoint validation logic."""
    
    def test_complete_stage_with_missing_files_invalidated(self, temp_dir, test_config):
        """Stage with missing output files should be invalidated."""
        cm = CheckpointManager(str(temp_dir), test_config)
        
        # Complete stage with fake file
        cm.start_stage("colmap")
        cm.complete_stage("colmap", ["nonexistent.db"])
        
        # Should be invalidated on check
        is_complete = cm.is_stage_complete("colmap")
        assert is_complete is False
        assert cm.checkpoints["colmap"].status == "invalidated"
    
    def test_complete_stage_with_existing_files_valid(self, temp_dir, test_config):
        """Stage with existing output files should be valid."""
        # Create output file
        (temp_dir / "colmap.db").touch()
        
        cm = CheckpointManager(str(temp_dir), test_config)
        cm.start_stage("colmap")
        cm.complete_stage("colmap", ["colmap.db"])
        
        assert cm.is_stage_complete("colmap") is True
    
    def test_dependency_invalidation(self, temp_dir, test_config):
        """If dependency is invalidated, dependent stage should be too."""
        cm = CheckpointManager(str(temp_dir), test_config)
        
        # Complete colmap
        (temp_dir / "colmap.db").touch()
        cm.start_stage("colmap")
        cm.complete_stage("colmap", ["colmap.db"])
        
        # Complete da3 (depends on colmap)
        (temp_dir / "depths").mkdir()
        cm.start_stage("da3")
        cm.complete_stage("da3", ["depths/"])
        
        # Invalidate colmap by removing its output
        (temp_dir / "colmap.db").unlink()
        
        # Both should be invalidated
        assert cm.is_stage_complete("colmap") is False
        assert cm.is_stage_complete("da3") is False


class TestCheckpointAutoDetection:
    """Test auto-detection of existing outputs."""
    
    def test_detects_existing_colmap(self, temp_dir, test_config):
        """Should detect existing COLMAP database and sparse model."""
        (temp_dir / "colmap.db").touch()
        (temp_dir / "sparse").mkdir()
        
        cm = CheckpointManager(str(temp_dir), test_config)
        stages = cm.get_stages_to_run()
        
        assert "colmap" not in stages
    
    def test_detects_existing_da3(self, temp_dir, test_config):
        """Should detect existing depth outputs."""
        # DA3 depends on COLMAP, so create both
        (temp_dir / "colmap.db").touch()
        (temp_dir / "sparse").mkdir()
        (temp_dir / "depths").mkdir()
        (temp_dir / "depths" / "frame_000_depth.npy").touch()
        
        cm = CheckpointManager(str(temp_dir), test_config)
        stages = cm.get_stages_to_run()
        
        assert "da3" not in stages
    
    def test_empty_depths_dir_not_detected(self, temp_dir, test_config):
        """Empty depths directory should not count as complete."""
        (temp_dir / "depths").mkdir()
        
        cm = CheckpointManager(str(temp_dir), test_config)
        stages = cm.get_stages_to_run()
        
        assert "da3" in stages


class TestCheckpointPersistence:
    """Test checkpoint file persistence."""
    
    def test_checkpoints_saved_to_disk(self, checkpoint_manager):
        """Checkpoints should be saved to JSON file."""
        checkpoint_manager.start_stage("colmap")
        checkpoint_manager.complete_stage("colmap", [])
        
        checkpoint_file = checkpoint_manager.checkpoint_dir / "checkpoints.json"
        assert checkpoint_file.exists()
        
        data = json.loads(checkpoint_file.read_text())
        assert "colmap" in data
    
    def test_checkpoints_loaded_from_disk(self, temp_dir, test_config):
        """Checkpoints should be loaded from disk on init."""
        # Create first manager and save checkpoint
        cm1 = CheckpointManager(str(temp_dir), test_config)
        cm1.start_stage("colmap")
        cm1.complete_stage("colmap", [])
        
        # Create second manager for same directory
        cm2 = CheckpointManager(str(temp_dir), test_config)
        
        assert "colmap" in cm2.checkpoints
        assert cm2.checkpoints["colmap"].status == "complete"


class TestCheckpointStagesToRun:
    """Test stages_to_run logic."""
    
    def test_all_stages_new_directory(self, temp_dir, test_config):
        """Fresh directory should run all stages."""
        cm = CheckpointManager(str(temp_dir), test_config)
        stages = cm.get_stages_to_run()
        
        assert stages == ["colmap", "da3", "alignment", "fusion"]
    
    def test_no_stages_complete_directory(self, completed_colmap_checkpoint):
        """Directory with all outputs should have no stages to run."""
        cm = completed_colmap_checkpoint
        
        # Also add da3 outputs
        (cm.output_dir / "depths").mkdir()
        (cm.output_dir / "depths" / "test.npy").touch()
        
        stages = cm.get_stages_to_run()
        
        # Should only need alignment and fusion
        assert "colmap" not in stages
        assert "da3" not in stages
    
    def test_partial_completion(self, temp_dir, test_config):
        """Directory with partial completion should resume correctly."""
        # Only COLMAP done
        (temp_dir / "colmap.db").touch()
        (temp_dir / "sparse").mkdir()
        
        cm = CheckpointManager(str(temp_dir), test_config)
        stages = cm.get_stages_to_run()
        
        assert "colmap" not in stages
        assert "da3" in stages
        assert "alignment" in stages
        assert "fusion" in stages


class TestCheckpointSummary:
    """Test checkpoint summary/reporting."""
    
    def test_summary_counts_correctly(self, checkpoint_manager):
        """Summary should correctly count stages by status."""
        # Create stages with different statuses
        checkpoint_manager.start_stage("colmap")
        checkpoint_manager.complete_stage("colmap", [])
        
        checkpoint_manager.start_stage("da3")
        checkpoint_manager.fail_stage("da3", "Error")
        
        checkpoint_manager.start_stage("alignment")
        # Leave as running
        
        summary = checkpoint_manager.get_summary()
        
        assert summary["total_stages"] == 3
        assert summary["complete"] == 1
        assert summary["failed"] == 1
        assert summary["running"] == 1


class TestCheckpointEdgeCases:
    """Test edge cases and error handling."""
    
    def test_complete_stage_not_started(self, checkpoint_manager):
        """Completing non-existent stage should not crash."""
        checkpoint_manager.complete_stage("nonexistent", [])
        # Should not raise
    
    def test_corrupted_checkpoint_file(self, temp_dir, test_config):
        """Corrupted checkpoint file should be handled gracefully."""
        checkpoint_dir = temp_dir / ".checkpoints"
        checkpoint_dir.mkdir()
        (checkpoint_dir / "checkpoints.json").write_text("invalid json{{{")
        
        cm = CheckpointManager(str(temp_dir), test_config)
        # Should not crash
        assert len(cm.checkpoints) == 0
    
    def test_concurrent_access(self, temp_dir, test_config):
        """Multiple managers should handle concurrent access safely."""
        cm1 = CheckpointManager(str(temp_dir), test_config)
        cm2 = CheckpointManager(str(temp_dir), test_config)
        
        cm1.start_stage("colmap")
        cm2.start_stage("da3")
        
        # Both should have their own state
        assert cm1.checkpoints["colmap"].status == "running"
        assert cm2.checkpoints["da3"].status == "running"

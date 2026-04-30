"""
Intelligent Checkpoint System for Nexus3D
=========================================

A clever checkpoint system that:
1. Tracks which pipeline stages are complete
2. Detects configuration changes that invalidate previous work
3. Only re-runs stages when necessary
4. Granular dependency tracking (e.g., changing chunk_size only affects DA3, not COLMAP)

Key Concepts:
- Stage: A pipeline phase (COLMAP, DA3, Alignment, Fusion)
- Checkpoint: Saved state of a completed stage
- Config Hash: Deterministic fingerprint of settings affecting a stage
- Dependency Graph: Which stages depend on which configs
"""

import hashlib
import json
import pickle
import os
from pathlib import Path
from typing import Dict, Any, Optional, List, Set
from dataclasses import dataclass, asdict
from datetime import datetime

from src.logging_system import get_logger

logger = get_logger(__name__)


@dataclass
class StageCheckpoint:
    """Represents a saved checkpoint for a pipeline stage."""
    stage_name: str
    config_hash: str
    output_files: List[str]
    timestamp: str
    status: str  # 'complete', 'failed', 'invalidated'
    metadata: Dict[str, Any]
    dependencies: List[str]  # Other stages this depends on


class CheckpointManager:
    """
    Manages pipeline checkpoints with intelligent change detection.
    
    Features:
    - Stage-level checkpointing (COLMAP, DA3, Alignment, Fusion)
    - Config hash-based change detection
    - Dependency tracking between stages
    - Granular invalidation (only re-run what's needed)
    """
    
    # Define which config keys affect which pipeline stages
    STAGE_CONFIG_DEPENDENCIES = {
        'colmap': [
            'processing.colmap_feature_type',
            'processing.target_resolution',
            'enable_colmap',
        ],
        'da3': [
            'processing.da3_model_type',
            'processing.image_chunk_size',
            'processing.target_resolution',
            'enable_da3',
            'gpu.device_id',
            'gpu.auto_mixed_precision',
        ],
        'alignment': [
            'alignment.method',
            'alignment.global_ransac_iterations',
            'alignment.outlier_threshold',
            'enable_alignment',
        ],
        'fusion': [
            'fusion.method',
            'fusion.tsdf_voxel_size',
            'fusion.tsdf_truncation',
            'fusion.enable_mesh_generation',
            'enable_fusion',
        ],
    }
    
    # Define stage dependencies (which stages must complete before this one)
    STAGE_DEPENDENCIES = {
        'colmap': [],  # First stage
        'da3': ['colmap'],  # DA3 needs COLMAP poses
        'alignment': ['colmap', 'da3'],  # Alignment needs both
        'fusion': ['colmap', 'da3', 'alignment'],  # Fusion needs everything
    }
    
    # Expected output files for each stage
    STAGE_OUTPUTS = {
        'colmap': ['colmap.db', 'sparse/'],
        'da3': ['depths/'],
        'alignment': ['aligned_poses.json'],
        'fusion': ['point_cloud.ply', 'mesh.ply'],
    }
    
    def __init__(self, output_dir: str, config: Any):
        """
        Initialize checkpoint manager.
        
        Args:
            output_dir: Pipeline output directory
            config: Configuration object (ConfigManager or dict)
        """
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = self.output_dir / '.checkpoints'
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert config to dict for hashing
        self.config = self._config_to_dict(config)
        
        # Load existing checkpoints
        self.checkpoints: Dict[str, StageCheckpoint] = {}
        self._load_checkpoints()
        
        logger.info(f"CheckpointManager initialized at {self.checkpoint_dir}")
    
    def _config_to_dict(self, config: Any) -> Dict[str, Any]:
        """Convert config object to nested dictionary."""
        if hasattr(config, 'to_dict'):
            return config.to_dict()
        elif hasattr(config, '__dict__'):
            return {k: v for k, v in config.__dict__.items() if not k.startswith('_')}
        elif isinstance(config, dict):
            return config
        else:
            return {'config': str(config)}
    
    def _get_nested_value(self, config: Dict, key: str) -> Any:
        """Get value from nested dict using dot notation (e.g., 'gpu.device_id')."""
        parts = key.split('.')
        value = config
        for part in parts:
            if isinstance(value, dict) and part in value:
                value = value[part]
            else:
                return None
        return value
    
    def _compute_stage_hash(self, stage: str) -> str:
        """
        Compute deterministic hash for stage's relevant config.
        
        This ensures that changing unrelated settings doesn't invalidate
        a stage (e.g., changing fusion settings doesn't re-run COLMAP).
        """
        relevant_keys = self.STAGE_CONFIG_DEPENDENCIES.get(stage, [])
        
        # Collect all relevant config values
        stage_config = {}
        for key in relevant_keys:
            value = self._get_nested_value(self.config, key)
            if value is not None:
                stage_config[key] = value
        
        # Also include image directory (files added/removed should invalidate)
        image_dir = self._get_nested_value(self.config, 'input_image_dir') or \
                    self._get_nested_value(self.config, 'images')
        if image_dir:
            stage_config['_image_dir'] = image_dir
            # Include image count and modification time
            img_path = Path(image_dir)
            if img_path.exists():
                image_files = sorted([f.name for f in img_path.iterdir() 
                                     if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
                stage_config['_image_files_hash'] = hashlib.md5(
                    json.dumps(image_files).encode()
                ).hexdigest()[:16]
        
        # Create deterministic hash
        config_str = json.dumps(stage_config, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]
    
    def _load_checkpoints(self):
        """Load existing checkpoints from disk."""
        checkpoint_file = self.checkpoint_dir / 'checkpoints.json'
        if checkpoint_file.exists():
            try:
                with open(checkpoint_file, 'r') as f:
                    data = json.load(f)
                    for stage_name, checkpoint_data in data.items():
                        self.checkpoints[stage_name] = StageCheckpoint(**checkpoint_data)
                logger.info(f"Loaded {len(self.checkpoints)} existing checkpoints")
            except Exception as e:
                logger.warning(f"Failed to load checkpoints: {e}")
                self.checkpoints = {}
    
    def _save_checkpoints(self):
        """Save checkpoints to disk."""
        checkpoint_file = self.checkpoint_dir / 'checkpoints.json'
        try:
            data = {
                name: {
                    'stage_name': cp.stage_name,
                    'config_hash': cp.config_hash,
                    'output_files': cp.output_files,
                    'timestamp': cp.timestamp,
                    'status': cp.status,
                    'metadata': cp.metadata,
                    'dependencies': cp.dependencies,
                }
                for name, cp in self.checkpoints.items()
            }
            with open(checkpoint_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save checkpoints: {e}")
    
    def is_stage_complete(self, stage: str) -> bool:
        """
        Check if a stage is complete AND still valid (config hasn't changed).
        
        Returns True only if:
        1. Stage was previously completed
        2. Config affecting this stage hasn't changed
        3. All output files still exist
        4. All dependency stages are still valid
        """
        if stage not in self.checkpoints:
            logger.debug(f"Stage '{stage}': No checkpoint found")
            return False
        
        checkpoint = self.checkpoints[stage]
        
        # Check if status is complete
        if checkpoint.status != 'complete':
            logger.debug(f"Stage '{stage}': Status is '{checkpoint.status}', not 'complete'")
            return False
        
        # Check if config hash matches
        current_hash = self._compute_stage_hash(stage)
        if checkpoint.config_hash != current_hash:
            logger.info(f"Stage '{stage}': Config changed (hash: {checkpoint.config_hash[:8]} -> {current_hash[:8]})")
            # Invalidate this checkpoint
            checkpoint.status = 'invalidated'
            self._save_checkpoints()
            return False
        
        # Check if output files still exist
        for output_path in checkpoint.output_files:
            full_path = self.output_dir / output_path
            if not full_path.exists():
                logger.info(f"Stage '{stage}': Output file missing: {output_path}")
                checkpoint.status = 'invalidated'
                self._save_checkpoints()
                return False
        
        # Check if dependencies are still valid
        for dep_stage in checkpoint.dependencies:
            if not self.is_stage_complete(dep_stage):
                logger.info(f"Stage '{stage}': Dependency '{dep_stage}' invalidated")
                checkpoint.status = 'invalidated'
                self._save_checkpoints()
                return False
        
        logger.info(f"Stage '{stage}': Complete and valid (hash: {current_hash[:8]})")
        return True
    
    def _scan_existing_outputs(self):
        """Scan output directory for existing stage outputs and create checkpoints."""
        # Check COLMAP outputs
        colmap_db = self.output_dir / 'colmap.db'
        sparse_dir = self.output_dir / 'sparse'
        if colmap_db.exists() and sparse_dir.exists():
            if 'colmap' not in self.checkpoints or self.checkpoints['colmap'].status != 'complete':
                logger.info("Found existing COLMAP output, creating checkpoint")
                self.checkpoints['colmap'] = StageCheckpoint(
                    stage_name='colmap',
                    config_hash=self._compute_stage_hash('colmap'),
                    output_files=['colmap.db', 'sparse/'],
                    timestamp=datetime.now().isoformat(),
                    status='complete',
                    metadata={'detected_existing': True},
                    dependencies=[]
                )
                self._save_checkpoints()
        
        # Check DA3 outputs
        depths_dir = self.output_dir / 'depths'
        if depths_dir.exists() and any(depths_dir.iterdir()):
            if 'da3' not in self.checkpoints or self.checkpoints['da3'].status != 'complete':
                logger.info("Found existing DA3 output, creating checkpoint")
                self.checkpoints['da3'] = StageCheckpoint(
                    stage_name='da3',
                    config_hash=self._compute_stage_hash('da3'),
                    output_files=['depths/'],
                    timestamp=datetime.now().isoformat(),
                    status='complete',
                    metadata={'detected_existing': True},
                    dependencies=['colmap']
                )
                self._save_checkpoints()
    
    def get_stages_to_run(self) -> List[str]:
        """
        Determine which stages need to be run.
        
        Returns ordered list of stages that need execution.
        Invalidated stages cause all dependent stages to be re-run.
        """
        # First scan for existing outputs
        self._scan_existing_outputs()
        
        stages_order = ['colmap', 'da3', 'alignment', 'fusion']
        stages_to_run = []
        
        for stage in stages_order:
            if not self.is_stage_complete(stage):
                stages_to_run.append(stage)
        
        if stages_to_run:
            logger.info(f"Stages to run: {stages_to_run}")
        else:
            logger.info("All stages complete and valid - nothing to run!")
        
        return stages_to_run
    
    def start_stage(self, stage: str) -> bool:
        """
        Mark a stage as starting.
        
        Returns True if stage should run, False if it's already complete.
        """
        if self.is_stage_complete(stage):
            logger.info(f"Stage '{stage}': Skipping (already complete)")
            return False
        
        logger.info(f"Stage '{stage}': Starting")
        
        # Create checkpoint entry
        self.checkpoints[stage] = StageCheckpoint(
            stage_name=stage,
            config_hash=self._compute_stage_hash(stage),
            output_files=[],
            timestamp=datetime.now().isoformat(),
            status='running',
            metadata={},
            dependencies=self.STAGE_DEPENDENCIES.get(stage, [])
        )
        self._save_checkpoints()
        
        return True
    
    def complete_stage(self, stage: str, output_files: List[str], metadata: Optional[Dict] = None):
        """
        Mark a stage as successfully completed.
        
        Args:
            stage: Stage name
            output_files: List of relative paths to output files
            metadata: Optional metadata about the stage execution
        """
        if stage not in self.checkpoints:
            logger.warning(f"Stage '{stage}': Completing stage that wasn't started")
            return
        
        checkpoint = self.checkpoints[stage]
        checkpoint.status = 'complete'
        checkpoint.output_files = output_files
        checkpoint.timestamp = datetime.now().isoformat()
        if metadata:
            checkpoint.metadata.update(metadata)
        
        self._save_checkpoints()
        logger.info(f"Stage '{stage}': Completed with {len(output_files)} outputs")
    
    def fail_stage(self, stage: str, error: str):
        """Mark a stage as failed."""
        if stage not in self.checkpoints:
            return
        
        checkpoint = self.checkpoints[stage]
        checkpoint.status = 'failed'
        checkpoint.metadata['error'] = error
        checkpoint.timestamp = datetime.now().isoformat()
        
        self._save_checkpoints()
        logger.error(f"Stage '{stage}': Failed - {error}")
    
    def get_stage_status(self, stage: str) -> str:
        """Get current status of a stage."""
        if stage not in self.checkpoints:
            return 'not_started'
        return self.checkpoints[stage].status
    
    def invalidate_all(self):
        """Invalidate all checkpoints (force full re-run)."""
        for checkpoint in self.checkpoints.values():
            checkpoint.status = 'invalidated'
        self._save_checkpoints()
        logger.info("All checkpoints invalidated")
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all checkpoints."""
        return {
            'total_stages': len(self.checkpoints),
            'complete': sum(1 for cp in self.checkpoints.values() if cp.status == 'complete'),
            'failed': sum(1 for cp in self.checkpoints.values() if cp.status == 'failed'),
            'invalidated': sum(1 for cp in self.checkpoints.values() if cp.status == 'invalidated'),
            'running': sum(1 for cp in self.checkpoints.values() if cp.status == 'running'),
            'stages': {
                name: {
                    'status': cp.status,
                    'hash': cp.config_hash[:8],
                    'timestamp': cp.timestamp,
                }
                for name, cp in self.checkpoints.items()
            }
        }

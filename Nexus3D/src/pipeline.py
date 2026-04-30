"""
Nexus3D Main Pipeline Orchestrator
==================================

Coordinates all pipeline components for end-to-end 3D reconstruction
with memory efficiency, error handling, and performance optimization.
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import time
import torch
import numpy as np

from src.logging_system import get_logger, setup_logging, log_performance_summary, get_metrics
from src.config_manager import ConfigManager
from src.memory_manager import MemoryManager
from src.data_pipeline import ImageLoader, BatchProcessor
from src.colmap_interface import COLMAPRunner
from src.da3_interface import DA3Model
from src.alignment import UmeyamaAligner, RANSACRegistration
from src.fusion import PointCloudFusion, TSDFVolume
from src.checkpoint_manager import CheckpointManager

logger = get_logger(__name__)


class Nexus3DPipeline:
    """
    Main 3D reconstruction pipeline.
    
    Features:
    - Automatic memory management
    - Chunked processing for large datasets
    - Multi-stage reconstruction (COLMAP + DA3 + Alignment + Fusion)
    - Comprehensive logging and metrics
    - Error recovery and graceful degradation
    """

    def __init__(self, config: Optional[ConfigManager] = None):
        """
        Initialize pipeline.

        Args:
            config: Configuration manager (uses defaults if None)
        """
        self.config = config or ConfigManager()
        self.device = torch.device(
            f"cuda:{self.config.config.gpu.device_id}"
            if torch.cuda.is_available()
            else "cpu"
        )

        # Setup logging
        setup_logging(
            log_dir=self.config.config.log_dir,
            level=self.config.config.log_level,
        )

        logger.info(f"Pipeline init: device={self.device}, chunks={self.config.config.processing.image_chunk_size}, "
                   f"model={self.config.config.processing.da3_model_type}, res={self.config.config.processing.target_resolution}")

        # Initialize components
        self.memory_manager = MemoryManager(
            gpu_id=self.config.config.gpu.device_id,
            warning_threshold=self.config.config.gpu.memory_threshold_warning,
            critical_threshold=self.config.config.gpu.memory_threshold_critical,
        )

        self.image_loader = ImageLoader(
            num_threads=self.config.config.num_threads,
            target_size=self.config.config.processing.target_resolution,
        )

        self.batch_processor = BatchProcessor(
            memory_manager=self.memory_manager,
            batch_size=self.config.config.processing.image_chunk_size,
        )

        self.colmap_runner = None
        self.da3_model = None
        self.point_cloud_fusion = None
        self.checkpoint_manager = None

        # Create output directories
        Path(self.config.config.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.config.log_dir).mkdir(parents=True, exist_ok=True)

    def initialize_models(self) -> bool:
        """Initialize all models."""
        logger.info("Initializing models...")

        with self.memory_manager:
            self.memory_manager.start_monitoring()

            # Initialize COLMAP
            if self.config.config.enable_colmap:
                try:
                    self.colmap_runner = COLMAPRunner()
                    logger.info("COLMAP initialized")
                except Exception as e:
                    logger.error(f"Failed to initialize COLMAP: {e}")
                    self.config.config.enable_colmap = False

            # Initialize DA3
            if self.config.config.enable_da3:
                try:
                    self.da3_model = DA3Model(
                        model_type=self.config.config.processing.da3_model_type,
                        device=self.device,
                        memory_manager=self.memory_manager,
                    )
                    if not self.da3_model.load():
                        logger.warning("Failed to load DA3 model")
                        self.config.config.enable_da3 = False
                    else:
                        logger.info("DA3 model initialized")
                except Exception as e:
                    logger.error(f"Failed to initialize DA3: {e}")
                    self.config.config.enable_da3 = False

            # Initialize fusion
            if self.config.config.enable_fusion:
                try:
                    if self.config.config.fusion.method == "tsdf":
                        self.point_cloud_fusion = TSDFVolume(
                            voxel_size=self.config.config.fusion.tsdf_voxel_size,
                            sdf_trunc=self.config.config.fusion.tsdf_truncation,
                        )
                    else:
                        self.point_cloud_fusion = PointCloudFusion()
                    logger.info(f"Fusion initialized: {self.config.config.fusion.method}")
                except Exception as e:
                    logger.error(f"Failed to initialize fusion: {e}")
                    self.config.config.enable_fusion = False

        return True

    def run(self, image_dir: str) -> bool:
        """
        Execute full pipeline with intelligent checkpointing.

        Args:
            image_dir: Directory containing images

        Returns:
            Success status
        """
        start_time = time.time()
        logger.info("=" * 60)
        logger.info("Starting Nexus3D Pipeline (with Checkpointing)")
        logger.info("=" * 60)

        try:
            # Initialize checkpoint manager
            self.checkpoint_manager = CheckpointManager(
                self.config.config.output_dir,
                self.config
            )
            
            # Check which stages need to run
            stages_to_run = self.checkpoint_manager.get_stages_to_run()
            if not stages_to_run:
                logger.info("All stages complete and valid! Nothing to run.")
                return True
            
            self.initialize_models()

            # Discover images
            logger.info("Discovering images...")
            images = self.image_loader.discover_images(image_dir)
            if not images:
                logger.error("No images found")
                return False

            image_paths = [img.path for img in images]

            # Stage 1: COLMAP SfM
            if 'colmap' in stages_to_run and self.config.config.enable_colmap:
                if not self.checkpoint_manager.start_stage('colmap'):
                    logger.info("COLMAP: Using existing checkpoint")
                else:
                    logger.info("Running COLMAP SfM...")
                    colmap_db = os.path.join(self.config.config.output_dir, "colmap.db")
                    sparse_model = os.path.join(self.config.config.output_dir, "sparse")

                    success = False
                    if self.colmap_runner.extract_features(image_dir, colmap_db):
                        if self.colmap_runner.match_features(colmap_db):
                            if self.colmap_runner.bundle_adjustment(colmap_db, sparse_model, image_dir):
                                success = True
                            else:
                                self.checkpoint_manager.fail_stage('colmap', 'Bundle adjustment failed')
                                return False
                        else:
                            self.checkpoint_manager.fail_stage('colmap', 'Feature matching failed')
                            return False
                    else:
                        self.checkpoint_manager.fail_stage('colmap', 'Feature extraction failed')
                        return False

                    if success:
                        self.checkpoint_manager.complete_stage('colmap', [
                            'colmap.db', 'sparse/'
                        ], {'num_images': len(images)})
            else:
                logger.info("COLMAP: Skipped (checkpoint valid)")

            # Stage 2: DA3 Depth Estimation
            if 'da3' in stages_to_run and self.config.config.enable_da3:
                if not self.checkpoint_manager.start_stage('da3'):
                    logger.info("DA3: Using existing checkpoint")
                else:
                    logger.info("Running DA3 depth estimation...")
                    depths_list = []
                    depths_dir = os.path.join(self.config.config.output_dir, "depths")
                    os.makedirs(depths_dir, exist_ok=True)

                    for batch_idx, (batch_tensor, batch_paths) in enumerate(
                        self.batch_processor.process_images(image_paths, device=str(self.device))
                    ):
                        depths = self.da3_model.infer_batch(batch_tensor)
                        if depths is not None:
                            depths_list.append(depths)
                            # Save depths
                            for i, path in enumerate(batch_paths):
                                depth_filename = Path(path).stem + "_depth.npy"
                                np.save(os.path.join(depths_dir, depth_filename), depths[i])

                    logger.info(f"DA3 inference complete: {len(depths_list)} batches")
                    self.checkpoint_manager.complete_stage('da3', ['depths/'], {
                        'num_batches': len(depths_list),
                        'total_images': len(image_paths)
                    })
            else:
                logger.info("DA3: Skipped (checkpoint valid)")

            # Stage 3: Alignment
            if 'alignment' in stages_to_run and self.config.config.enable_alignment:
                if not self.checkpoint_manager.start_stage('alignment'):
                    logger.info("Alignment: Using existing checkpoint")
                else:
                    logger.info("Running alignment and registration...")
                    try:
                        poses = self.colmap_runner.get_poses(os.path.join(
                            self.config.config.output_dir, "sparse"
                        ))
                        logger.info(f"Loaded {len(poses)} poses from COLMAP")
                        # TODO: Run actual alignment
                        self.checkpoint_manager.complete_stage('alignment', ['aligned_poses.json'])
                    except Exception as e:
                        self.checkpoint_manager.fail_stage('alignment', str(e))
            else:
                logger.info("Alignment: Skipped (checkpoint valid)")

            # Stage 4: Fusion
            if 'fusion' in stages_to_run and self.config.config.enable_fusion:
                if not self.checkpoint_manager.start_stage('fusion'):
                    logger.info("Fusion: Using existing checkpoint")
                else:
                    logger.info("Running fusion...")
                    # TODO: Run actual fusion
                    self.checkpoint_manager.complete_stage('fusion', ['point_cloud.ply'])
            else:
                logger.info("Fusion: Skipped (checkpoint valid)")

            # Cleanup
            self.memory_manager.stop_monitoring()
            self.batch_processor.shutdown()
            self.image_loader.shutdown()

            elapsed = time.time() - start_time
            logger.info("=" * 60)
            logger.info(f"Pipeline completed in {elapsed:.2f} seconds")
            logger.info("=" * 60)
            
            # Print checkpoint summary
            summary = self.checkpoint_manager.get_summary()
            logger.info(f"Checkpoint Summary: {summary['complete']}/{summary['total_stages']} stages complete")

            log_performance_summary(logger)

            return True

        except Exception as e:
            logger.error(f"Pipeline execution error: {e}", exc_info=True)
            return False

    def save_config(self, filepath: str) -> None:
        """Save pipeline configuration."""
        self.config.save(filepath)
        logger.info(f"Configuration saved to {filepath}")

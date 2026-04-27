"""
Configuration Management System for Nexus3D
============================================

Handles:
- YAML-based configuration files
- Runtime parameter validation
- Default configurations
- Environment variable overrides
"""

import yaml
import os
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass, asdict, field
import json
from src.logging_system import get_logger

logger = get_logger(__name__)


@dataclass
class GPUConfig:
    """GPU configuration."""

    device_id: int = 0
    memory_threshold_warning: float = 0.75
    memory_threshold_critical: float = 0.90
    auto_mixed_precision: bool = True


@dataclass
class ProcessingConfig:
    """Image processing configuration."""

    image_chunk_size: int = 25
    target_resolution: int = 1024
    colmap_feature_type: str = "sift"  # or "custom"
    da3_model_type: str = "small"  # small, base, large


@dataclass
class AlignmentConfig:
    """Alignment and registration configuration."""

    method: str = "umeyama"  # umeyama, icp, ransac
    global_ransac_iterations: int = 5000
    outlier_threshold: float = 0.1


@dataclass
class FusionConfig:
    """Fusion configuration."""

    method: str = "tsdf"  # tsdf, point_cloud, mesh
    tsdf_voxel_size: float = 0.01
    tsdf_truncation: float = 0.05
    enable_mesh_generation: bool = True


@dataclass
class PipelineConfig:
    """Main pipeline configuration."""

    gpu: GPUConfig = field(default_factory=GPUConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)

    # Pipeline control
    enable_colmap: bool = True
    enable_da3: bool = True
    enable_alignment: bool = True
    enable_fusion: bool = True

    # I/O
    input_image_dir: str = "images"
    output_dir: str = "outputs"
    log_dir: str = "logs"
    log_level: str = "INFO"

    # Performance
    num_threads: int = 4
    num_processes: int = 2


class ConfigManager:
    """Load and manage configuration."""

    def __init__(self, config_file: Optional[str] = None):
        """
        Initialize config manager.

        Args:
            config_file: Path to YAML config file (optional)
        """
        self.config = PipelineConfig()
        self._config_file = config_file

        if config_file and os.path.exists(config_file):
            self._load_yaml(config_file)
        else:
            self._load_defaults()

        self._apply_env_overrides()
        self._validate()
        logger.info("Configuration loaded and validated")

    def _load_yaml(self, filepath: str) -> None:
        """Load configuration from YAML file."""
        try:
            with open(filepath, "r") as f:
                data = yaml.safe_load(f) or {}

            # Update config from YAML
            for key, value in data.items():
                if hasattr(self.config, key):
                    if isinstance(getattr(self.config, key), dict):
                        getattr(self.config, key).update(value)
                    else:
                        setattr(self.config, key, value)

            logger.info(f"Configuration loaded from {filepath}")
        except Exception as e:
            logger.error(f"Error loading config file {filepath}: {e}")
            raise

    def _load_defaults(self) -> None:
        """Load default configuration."""
        self.config = PipelineConfig()
        logger.info("Default configuration loaded")

    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides."""
        overrides = {
            "NEXUS3D_GPU_DEVICE": ("gpu.device_id", int),
            "NEXUS3D_CHUNK_SIZE": ("processing.image_chunk_size", int),
            "NEXUS3D_LOG_LEVEL": ("log_level", str),
            "NEXUS3D_OUTPUT_DIR": ("output_dir", str),
            "NEXUS3D_NUM_THREADS": ("num_threads", int),
        }

        for env_var, (config_path, var_type) in overrides.items():
            if env_var in os.environ:
                value = os.environ[env_var]
                try:
                    value = var_type(value)
                    self._set_nested(config_path, value)
                    logger.info(f"Applied environment override: {env_var} = {value}")
                except Exception as e:
                    logger.warning(f"Failed to apply override {env_var}: {e}")

    def _set_nested(self, path: str, value: Any) -> None:
        """Set nested config value using dot notation."""
        parts = path.split(".")
        obj = self.config

        for part in parts[:-1]:
            obj = getattr(obj, part)

        setattr(obj, parts[-1], value)

    def _validate(self) -> None:
        """Validate configuration."""
        # Validate GPU device
        if not 0 <= self.config.gpu.device_id < 1:
            logger.warning(f"GPU device {self.config.gpu.device_id} may not exist")

        # Validate chunk size
        if self.config.processing.image_chunk_size < 1:
            raise ValueError("image_chunk_size must be >= 1")

        # Validate thresholds
        if not (0 < self.config.gpu.memory_threshold_warning < 1):
            raise ValueError("memory_threshold_warning must be between 0 and 1")

        if not (0 < self.config.gpu.memory_threshold_critical < 1):
            raise ValueError("memory_threshold_critical must be between 0 and 1")

        if (
            self.config.gpu.memory_threshold_warning
            >= self.config.gpu.memory_threshold_critical
        ):
            raise ValueError(
                "warning threshold must be less than critical threshold"
            )

        logger.debug("Configuration validation passed")

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self.config)

    def to_yaml(self) -> str:
        """Convert configuration to YAML string."""
        return yaml.dump(self.to_dict(), default_flow_style=False)

    def save(self, filepath: str) -> None:
        """Save configuration to YAML file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            f.write(self.to_yaml())
        logger.info(f"Configuration saved to {filepath}")

    def __repr__(self) -> str:
        """String representation."""
        return f"ConfigManager(\n{self.to_yaml()})"

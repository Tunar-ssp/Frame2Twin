"""
Adaptive Configuration Selector for Nexus3D
===========================================

Automatically selects optimal configuration based on available GPU VRAM.
Enables flexibility across different hardware (8GB, 16GB, 32GB systems).
"""

import yaml
from pathlib import Path
from typing import Optional
import torch
from src.logging_system import get_logger

logger = get_logger(__name__)


class AdaptiveConfigSelector:
    """Automatically select best config for available hardware."""

    # VRAM thresholds (in GB)
    VRAM_PROFILES = {
        "8gb": {"min_vram": 6, "max_vram": 12, "chunk_size": 25, "model_type": "small"},
        "16gb": {"min_vram": 12, "max_vram": 24, "chunk_size": 45, "model_type": "base"},
        "32gb": {"min_vram": 24, "max_vram": 100, "chunk_size": 80, "model_type": "large"},
    }

    @staticmethod
    def get_available_vram_gb() -> float:
        """Get available GPU VRAM in GB."""
        try:
            if torch.cuda.is_available():
                vram_bytes = torch.cuda.get_device_properties(0).total_memory
                vram_gb = vram_bytes / (1024 ** 3)
                logger.info(f"Detected GPU VRAM: {vram_gb:.2f} GB")
                return vram_gb
        except Exception as e:
            logger.warning(f"Could not detect VRAM: {e}")

        return 8.0  # Default to 8GB

    @staticmethod
    def select_profile_for_vram(vram_gb: Optional[float] = None) -> str:
        """
        Select configuration profile based on available VRAM.

        Args:
            vram_gb: Available VRAM in GB (auto-detect if None)

        Returns:
            Profile name ("8gb", "16gb", or "32gb")
        """
        if vram_gb is None:
            vram_gb = AdaptiveConfigSelector.get_available_vram_gb()

        for profile_name, profile_info in AdaptiveConfigSelector.VRAM_PROFILES.items():
            if profile_info["min_vram"] <= vram_gb < profile_info["max_vram"]:
                logger.info(f"Selected config profile: {profile_name} (VRAM: {vram_gb:.2f}GB)")
                return profile_name

        # Default to largest available
        logger.warning(f"VRAM {vram_gb:.2f}GB exceeds all profiles, using 32gb")
        return "32gb"

    @staticmethod
    def load_adaptive_config(config_dir: str = "configs") -> dict:
        """
        Load configuration file adaptive to available hardware.

        Args:
            config_dir: Configuration directory path

        Returns:
            Loaded configuration dictionary
        """
        profile = AdaptiveConfigSelector.select_profile_for_vram()
        config_path = Path(config_dir) / f"{profile}.yaml"

        if not config_path.exists():
            # Fall back to 8gb config
            config_path = Path(config_dir) / "default_8gb.yaml"
            logger.warning(f"Config not found, using default: {config_path}")

        logger.info(f"Loading config: {config_path}")

        try:
            with open(config_path) as f:
                config = yaml.safe_load(f)
                logger.info(f"✓ Config loaded successfully")
                return config
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            raise


# Auto-select on import
_adaptive_selector = AdaptiveConfigSelector()
_detected_vram = _adaptive_selector.get_available_vram_gb()
_selected_profile = _adaptive_selector.select_profile_for_vram(_detected_vram)

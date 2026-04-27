"""
Nexus3D - Professional-Grade 3D Reconstruction Pipeline
========================================================

A high-performance, memory-efficient system for large-scale 3D reconstruction
from image sequences using COLMAP, Depth-Anything-3, and advanced fusion.

Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Nexus3D Engineering"

from src.logging_system import get_logger, setup_logging
from src.config_manager import ConfigManager
from src.memory_manager import MemoryManager
from src.pipeline import Nexus3DPipeline

__all__ = [
    "get_logger",
    "setup_logging",
    "ConfigManager",
    "MemoryManager",
    "Nexus3DPipeline",
]

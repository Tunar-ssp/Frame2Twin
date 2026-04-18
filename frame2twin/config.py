"""
Frame2Twin v6 — Production Configuration.

All tunable parameters in one place. Auto-detects hardware capabilities
(CPU cores, GPU VRAM) and sets optimal defaults.
"""

import os
import multiprocessing

# ======================================================================
# Hardware Auto-Detection
# ======================================================================

CPU_COUNT = multiprocessing.cpu_count()

def _detect_gpu_vram_gb():
    """Detect available GPU VRAM in GB. Returns 0 if no GPU."""
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return props.total_memory / (1024 ** 3)
    except Exception:
        pass
    return 0.0

GPU_VRAM_GB = _detect_gpu_vram_gb()

# ======================================================================
# Input/Output Paths
# ======================================================================

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
IMAGE_DIR = os.path.join(BASE_DIR, "../images/myroom_frames")
OUTPUT_DIR = os.path.join(BASE_DIR, "../digital_twin")

# ======================================================================
# Depth Model (DA3 Pose-Conditioned)
# ======================================================================

DA3_MODEL_NAME = "da3-large"
DA3_BATCH_SIZE = 8 if round(GPU_VRAM_GB) >= 8 else 4
DA3_MIN_BATCH_SIZE = 1
DA3_BATCH_OVERLAP = 2
DA3_PROCESS_RES = 518
DA3_CONF_THRESHOLD = 0.6

# ======================================================================
# Legacy DA2 (kept for fallback / depth.py compatibility)
# ======================================================================

MODEL_NAME = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"

# ======================================================================
# Metric Scale Control
# ======================================================================

NEAR = 0.1       # Minimum valid depth (meters)
FAR = 10.0       # Maximum valid depth (meters)

# ======================================================================
# SfM Configuration (HLOC)
# ======================================================================

USE_COLMAP = True
COLMAP_USE_GPU = True
COLMAP_MAX_IMAGE_DIM = 2048
COLMAP_NUM_THREADS = min(CPU_COUNT, 16)

# HLOC Feature Extraction & Matching
HLOC_FEATURE_CONF = "superpoint_max"
HLOC_MATCHER_CONF = "superpoint+lightglue"
HLOC_NUM_MATCHES = 15
HLOC_NUM_RETRIEVAL_MATCHES = 20  # Top-K pairs from NetVLAD retrieval

# ======================================================================
# Frame Selection
# ======================================================================

FRAME_SELECTION_STRATEGY = "all"
MAX_FRAMES = 0               # 0 = disabled

# ======================================================================
# TSDF Volumetric Fusion
# ======================================================================

TSDF_VOXEL_SIZE = 0.02       # 2cm voxels
TSDF_TRUNCATION = 0.08       # 8cm truncation

# Alias used by graph.py PoseGraphManager
VOXEL_SIZE = TSDF_VOXEL_SIZE

# ======================================================================
# Pipeline & Resource Control
# ======================================================================

CHUNK_SIZE = 50
CACHE_DIR_NAME = "_cache"
CHECKPOINT_COLMAP = True
CHECKPOINT_DA3 = True
VRAM_FLUSH_INTERVAL = 10

# ======================================================================
# GPU / VRAM Management
# ======================================================================

VRAM_WATCHDOG_THRESHOLD = 0.85
FLUSH_GPU_EVERY_CHUNK = True
SUB_BATCH_SIZE = 2

# ======================================================================
# Performance Tuning
# ======================================================================

TARGET_FPS = 5
MAX_IMAGE_DIM = 1024
NUM_THREADS = min(CPU_COUNT, 16)  # For OMP/MKL/PyTorch

# ======================================================================
# Camera Intrinsics (Fallback)
# ======================================================================

DEFAULT_FOCAL_PX = 1200.0
FOV_H = 65.0

# ======================================================================
# Fragment Registration
# ======================================================================

FITNESS_THRESHOLD = 0.3
ICP_VOXEL_SIZE = 0.05
ICP_MAX_CORRESPONDENCE = 0.10
SCALE_SAMPLE_FRAMES = 5

# ======================================================================
# Sub-Mapping (Legacy — kept for backward compatibility)
# ======================================================================

SUBMAP_WINDOW_SIZE = 40
SUBMAP_OVERLAP = 10

# ======================================================================
# Post-Processing / Cleaning
# ======================================================================

POISSON_DEPTH = 10
CLEAN_STATISTICAL_NB = 30
CLEAN_STATISTICAL_STD = 1.2
CLEAN_RADIUS_NB = 20
CLEAN_RADIUS_VAL = 0.05
DOWNSAMPLE_VOXEL_SIZE = 0.02  # Match TSDF voxel size for true deduplication
MAX_CLEANING_POINTS = 5000000 # Skip slow KDTree cleaning if points > this

# ======================================================================
# Export Options
# ======================================================================

EXPORT_MESH = False           # Set True to also export a triangle mesh
EXPORT_FORMAT = "ply"         # "ply" or "glb"

# ======================================================================
# Profiling
# ======================================================================

ENABLE_TIMING = True          # Log per-phase wall-clock times

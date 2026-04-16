"""
config.py — Global Configuration for the Professional 3D Reconstruction Pipeline.
Tuned for RTX 4060 8GB Laptop GPU.
"""

import os

# ═══════════════════════════════════════════════════════════════
# MODEL & HARDWARE
# ═══════════════════════════════════════════════════════════════
DA3_MODEL_NAME = "google/depth-anything-v2-large-hf"
# Max dimension for depth inference to balance speed/memory
MAX_IMAGE_DIM = 1024 
GPU_SAFETY_THRESHOLD_PCT = 85.0
GPU_CLEANUP_EVERY_N_FRAMES = 5

# ═══════════════════════════════════════════════════════════════
# DIRECTORIES & IO
# ═══════════════════════════════════════════════════════════════
CACHE_SUBDIR = "temp_recon_cache"
SUPPORTED_EXTENSIONS = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG"]

# ═══════════════════════════════════════════════════════════════
# RECONSTRUCTION ARCHITECTURE (4-PHASE)
# ═══════════════════════════════════════════════════════════════

# PHASE 1: FRAGMENTS
BATCH_SIZE = 30         # Frames per DA3 inference chunk
BATCH_OVERLAP = 15      # Overlap for Sim3 alignment consensus
CHUNKS_PER_FRAGMENT = 2 # How many batches form one fragment pointcloud

# PHASE 2 & 3: ALIGNMENT & OPTIMIZATION
# Registration Sanity Thresholds
MAX_TRANSLATION_M = 2.0  # Reject jumps > 2 meters
MAX_ROTATION_DEG = 45.0  # Reject snaps > 45 degrees
ICP_MAX_CORRESPONDENCE_DIST = 0.07

# Pose Graph Optimization (PGO)
PGO_MAX_CORRESPONDENCE_DIST = 0.05
PGO_EDGE_PRUNE_THRESHOLD = 0.25
PGO_REFERENCE_NODE = 0

# ═══════════════════════════════════════════════════════════════
# DEPTH & GEOMETRY
# ═══════════════════════════════════════════════════════════════
DEPTH_NEAR_M = 0.4
DEPTH_FAR_M = 15.0      # Extended for larger warehouse settings
DEFAULT_HFOV_DEG = 70.0 # Standard mobile/laptop camera FOV

# Scale Alignment
SCALE_REFINEMENT_ITERATIONS = 5
CLIP_PERCENTILE_LOW = 2
CLIP_PERCENTILE_HIGH = 98

# ═══════════════════════════════════════════════════════════════
# VOLUMETRIC FUSION (TSDF)
# ═══════════════════════════════════════════════════════════════
TSDF_VOXEL_LENGTH = 0.02          # 4cm voxels for balance
TSDF_SDF_TRUNC = 0.08             # Truncation distance (4x voxel length)
TSDF_COLOR_TYPE = "rgb8"          # Use o3d enum type compatible with RGB

# ═══════════════════════════════════════════════════════════════
# CLEANING & EXPORT
# ═══════════════════════════════════════════════════════════════
VOXEL_DOWN_SAMPLE_M = 0.005       # 5mm final cloud density
STAT_OUTLIER_NB = 30
STAT_OUTLIER_STD_RATIO = 1.2
RADIUS_OUTLIER_NB = 15
RADIUS_OUTLIER_RADIUS = 0.05
POISSON_DEPTH = 10                # High quality meshing (Needs RAM)

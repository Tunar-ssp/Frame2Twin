import os

# ==========================================
# Professional 3D Reconstruction Config
# Optimized for RTX 4060 (8GB VRAM)
# ==========================================

# --- Input/Output Paths ---
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
IMAGE_DIR = os.path.join(BASE_DIR, "../images/myroom_frames2")
OUTPUT_DIR = os.path.join(BASE_DIR, "../digital_twin_output") # Default output dir

# --- Performance & Control ---
TARGET_FPS = 5                    # Target processing FPS to prevent overloading
CHECKPOINT_INTERVAL = 50          # Dump state every N frames
LIVE_VISUALIZATION = True         # Show live 3D map while building

# --- Dual-Mode Pipeline ---
CHUNK_SIZE = 50                   # Frames per RAM chunk before flushing to disk
OVERLAP_STRIDE = 5                # Overlap tracking stride (Frame N to N-5) for PGO
CACHE_DIR_NAME = "_cache"         # Sub-directory for cached RGB-D data
VRAM_FLUSH_INTERVAL = 20          # Flush CUDA cache every N frames during live capture

# --- Reconstruction Architecture (4-Phase) ---
# Phase 1: Local Fragments
# Phase 2: Global Registration
# Phase 3: Global Optimization (PGO)
# Phase 4: Volumetric Integration

# Phase 1: Fragments & Sliding Window
BATCH_SIZE = 30           # 8GB VRAM limit (DA3-LARGE-1.1)
BATCH_OVERLAP = 15        # 50% overlap for Sim(3) consensus
FRAGMENT_SIZE = 100       # Large fragments for warehouse stability
MAX_IMAGE_DIM = 1024      # High resolution for stable SIFT tracking

# Phase 2 & 3: Global Alignment (PGO)
SIM3_CONSENSUS_THRESHOLD = 0.05  # Max error after Umeyama (meters)
PGO_MAX_ITER = 100              # Global optimization iterations
VOXEL_SIZE = 0.05               # Alignment voxel size (5cm)
FITNESS_THRESHOLD = 0.3         # Minimum ICP fitness for edge creation
PGO_METHOD = "LEVENBERG_MARQUARDT"

# Phase 4: TSDF Volumetric Fusion
TSDF_VOXEL_SIZE = 0.015         # 1.5cm high-accuracy detail (RAM friendly)
TSDF_TRUNCATION = 0.04          # 4cm truncation for noise rejection
TSDF_COLOR_TYPE = "RGB8"
CONFIDENCE_THRESHOLD = 0.6      # DA3 confidence filter (0-1)

# --- Depth Estimation (DA-V2 Metric Indoor) ---
# Uses the metric-fine-tuned model that outputs DIRECT depth in meters.
# No disparity inversion needed — the model was trained on Hypersim (indoor scenes).
MODEL_NAME = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"
NEAR = 0.1
FAR = 20.0

# --- COLMAP SfM Configuration ---
USE_COLMAP = True                     # Use COLMAP for bundle-adjusted poses (highly recommended)
COLMAP_USE_GPU = True                 # Enable CUDA acceleration for SIFT extraction/matching
COLMAP_MATCHER = "exhaustive_matcher" # Forced exhaustive for high accuracy
COLMAP_MAX_IMAGE_DIM = 2048           # Higher resolution for better feature tracking
SEQUENTIAL_MATCHER_THRESHOLD = 1000   # Use exhaustive up to 1000 images for best quality
COLMAP_NUM_THREADS = 8                # CPU threads for mapping phase

# --- Reconstruction (TSDF / Poisson) ---
TSDF_VOXEL_SIZE = 0.01                # 1cm voxels for high-fidelity surfaces (requires good poses)
TSDF_TRUNCATION = 0.05                # 5cm truncation distance
POISSON_DEPTH = 11                    # Professional-grade surface reconstruction

# --- GPU / VRAM Management ---
VRAM_WATCHDOG_THRESHOLD = 0.80   # Trigger cleanup at 80% usage (more aggressive)
SUB_BATCH_SIZE = 1               # Per-frame inference sub-batching
FLUSH_GPU_EVERY_CHUNK = True
VRAM_FLUSH_INTERVAL = 10         # Flush every 10 frames during live capture

# --- Camera Intrinsics ---
# Default for 35mm film equivalent focal length mapping
DEFAULT_FOCAL_PX = 1200.0
FOV_H = 65.0 # Fallback field of view

# --- Export Settings ---
POISSON_DEPTH = 10              # High-detail meshing (9=standard, 10=professional)
CLEAN_STATISTICAL_NB = 20       # Outlier removal neighbors
CLEAN_STATISTICAL_STD = 2.0     # Standard deviation threshold
CLEAN_RADIUS_NB = 15            # Minimum neighbors in radius
CLEAN_RADIUS_VAL = 0.05         # Radius (meters)

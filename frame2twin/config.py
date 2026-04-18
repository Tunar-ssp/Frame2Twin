import os

# ==========================================
# Frame2Twin v3 — Sub-Map Digital Twin Config
# DA3 + COLMAP Hybrid Pipeline
# Optimized for RTX 4060 Laptop (8GB VRAM)
# ==========================================

# --- Input/Output Paths ---
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
IMAGE_DIR = os.path.join(BASE_DIR, "../images/myroom_frames")
OUTPUT_DIR = os.path.join(BASE_DIR, "../digital_twin_output")

# --- Sub-Mapping (NEW — replaces monolithic approach) ---
SUBMAP_WINDOW_SIZE = 40           # Frames per sub-map
SUBMAP_OVERLAP = 10              # Overlap between adjacent sub-maps
MAX_FRAMES = 0                   # 0 = disabled (sub-maps handle scale, don't discard data)

# --- Depth Model (DA3 Pose-Conditioned) ---
DA3_MODEL_NAME = "da3-large"          # 0.35B params, ~2.5GB VRAM (safe for 8GB)
DA3_BATCH_SIZE = 6                    # Images per batch (initial — auto-halves on OOM)
DA3_MIN_BATCH_SIZE = 1                # Minimum before giving up
DA3_BATCH_OVERLAP = 2                 # Overlap between consecutive batches
DA3_PROCESS_RES = 518                 # Safer for 8GB VRAM with headroom
DA3_CONF_THRESHOLD = 0.6             # Confidence filter — reject bad depth

# --- Legacy DA2 (kept for fallback) ---
MODEL_NAME = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"

# --- Depth Clipping ---
NEAR = 0.1                           # Minimum valid depth (meters)
FAR = 10.0                           # Maximum valid depth (meters)

# --- COLMAP / HLOC SfM Configuration ---
USE_COLMAP = True
COLMAP_USE_GPU = True
COLMAP_MAX_IMAGE_DIM = 2048
COLMAP_NUM_THREADS = 8

# HLOC Feature Extraction & Matching
HLOC_FEATURE_CONF = "superpoint_aether" # SuperPoint
HLOC_MATCHER_CONF = "superglue" # SuperGlue
HLOC_NUM_MATCHES = 15 # min_num_matches for COLMAP mapper

# --- Frame Selection ---
FRAME_SELECTION_STRATEGY = "all"      # "all" for sub-map mode (was "uniform")

# --- TSDF Volumetric Fusion ---
TSDF_VOXEL_SIZE = 0.02              # 2cm voxels — reduces noise while keeping detail
TSDF_TRUNCATION = 0.08              # 8cm truncation — handles depth inconsistencies

# --- Aliases for modules that reference older names ---
VOXEL_SIZE = TSDF_VOXEL_SIZE         # Used by graph.py PoseGraphManager

# --- Pipeline Control ---
CHUNK_SIZE = 50                      # Frames per TSDF chunk before flushing to disk
CACHE_DIR_NAME = "_cache"
VRAM_FLUSH_INTERVAL = 10

# --- Checkpointing ---
CHECKPOINT_COLMAP = True             # Reuse COLMAP results if they exist
CHECKPOINT_DA3 = True                # Reuse DA3 depth maps if they exist

# --- Performance & Control ---
TARGET_FPS = 5
MAX_IMAGE_DIM = 1024

# --- GPU / VRAM Management ---
VRAM_WATCHDOG_THRESHOLD = 0.80
FLUSH_GPU_EVERY_CHUNK = True
SUB_BATCH_SIZE = 2                   # Used by gpu.py SubBatcher

# --- Camera Intrinsics (Fallback) ---
DEFAULT_FOCAL_PX = 1200.0
FOV_H = 65.0

# --- Fragment Registration (NEW) ---
FITNESS_THRESHOLD = 0.3              # Minimum ICP fitness to accept registration
ICP_VOXEL_SIZE = 0.05               # Voxel size for ICP downsampling
ICP_MAX_CORRESPONDENCE = 0.10       # Max correspondence distance for fine ICP
SCALE_SAMPLE_FRAMES = 5             # Frames per sub-map to sample for scale estimation

# --- Cleaning (AGGRESSIVE multi-pass) ---
POISSON_DEPTH = 10
CLEAN_STATISTICAL_NB = 30           # More neighbors for better outlier detection
CLEAN_STATISTICAL_STD = 1.5         # Tighter threshold — remove more outliers
CLEAN_RADIUS_NB = 20                # Require 20 neighbors within radius
CLEAN_RADIUS_VAL = 0.04             # 4cm search radius
DOWNSAMPLE_VOXEL_SIZE = 0.005       # 5mm final voxel — deduplicates overlapping points

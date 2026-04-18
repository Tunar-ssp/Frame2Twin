import os

# ==========================================
# Frame2Twin v2 — Professional 3D Reconstruction Config
# DA3 + COLMAP Hybrid Pipeline
# Optimized for RTX 4060 (8GB VRAM)
# ==========================================

# --- Input/Output Paths ---
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
IMAGE_DIR = os.path.join(BASE_DIR, "../images/myroom_frames")
OUTPUT_DIR = os.path.join(BASE_DIR, "../digital_twin_output")

# --- Depth Model (DA3 Pose-Conditioned) ---
DA3_MODEL_NAME = "da3-large"          # 0.35B params, ~2.5GB VRAM (safe for 8GB)
DA3_PROCESS_RES = 504                 # DA3 native processing resolution
DA3_BATCH_SIZE = 10                   # Images per inference batch (8GB safe)
DA3_BATCH_OVERLAP = 3                 # Overlap between consecutive batches for continuity
DA3_CONF_THRESHOLD = 0.4             # Discard depth pixels below this confidence

# --- Legacy DA2 (kept for live-mode fallback) ---
MODEL_NAME = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"

# --- Depth Clipping ---
NEAR = 0.1                           # Minimum valid depth (meters)
FAR = 20.0                           # Maximum valid depth (meters)

# --- COLMAP SfM Configuration ---
USE_COLMAP = True
COLMAP_USE_GPU = True
COLMAP_MATCHER = "exhaustive_matcher"
COLMAP_MAX_IMAGE_DIM = 2048
SEQUENTIAL_MATCHER_THRESHOLD = 1000
COLMAP_NUM_THREADS = 8

# --- TSDF Volumetric Fusion ---
TSDF_VOXEL_SIZE = 0.01              # 1cm voxels for high-fidelity surfaces
TSDF_TRUNCATION = 0.05              # 5cm truncation distance

# --- Pipeline Control ---
CHUNK_SIZE = 50                      # Frames per TSDF chunk before flushing to disk
CACHE_DIR_NAME = "_cache"
VRAM_FLUSH_INTERVAL = 10

# --- Performance & Control ---
TARGET_FPS = 5
CHECKPOINT_INTERVAL = 50
LIVE_VISUALIZATION = True
MAX_IMAGE_DIM = 1024

# --- GPU / VRAM Management ---
VRAM_WATCHDOG_THRESHOLD = 0.80
FLUSH_GPU_EVERY_CHUNK = True

# --- Camera Intrinsics (Fallback) ---
DEFAULT_FOCAL_PX = 1200.0
FOV_H = 65.0

# --- Export / Cleaning ---
POISSON_DEPTH = 10
CLEAN_STATISTICAL_NB = 20
CLEAN_STATISTICAL_STD = 2.0
CLEAN_RADIUS_NB = 15
CLEAN_RADIUS_VAL = 0.05

import os

class PipelineConfig:
    # ---------------------------------------------------------
    # System Paths
    # ---------------------------------------------------------
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    LOG_DIR = os.path.join(BASE_DIR, "logs")
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")
    COLMAP_WORKSPACE = os.path.join(OUTPUT_DIR, "colmap_workspace")
    DA3_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "da3_chunks")
    
    # ---------------------------------------------------------
    # Hardware & Memory Monitoring Settings
    # ---------------------------------------------------------
    VRAM_CRITICAL_PERCENT = 90.0
    RAM_CRITICAL_PERCENT = 85.0
    MONITOR_INTERVAL_SEC = 2.0  # Check memory every 2 seconds

    # ---------------------------------------------------------
    # COLMAP Settings
    # ---------------------------------------------------------
    # Use "sequential" for video frames, "vocab_tree" for unorganized images
    COLMAP_MATCHER = "sequential" 
    COLMAP_USE_GPU = True

    # ---------------------------------------------------------
    # DA3 & Chunking Settings
    # ---------------------------------------------------------
    # Ensure chunk_size is safe for the target VRAM (e.g. 30 for 8GB GPU at 504px)
    CHUNK_SIZE = 30
    CHUNK_OVERLAP = 5
    
    # DA3 Model Presets: da3-giant, da3-large, da3metric-large, da3nested-giant-large
    DA3_MODEL_NAME = "da3metric-large"
    DA3_PROCESS_RES = 504
    
    # ---------------------------------------------------------
    # Point Cloud Fusion Settings
    # ---------------------------------------------------------
    VOXEL_SIZE_DOWNSAMPLE = 0.05  # Lower = denser, Higher = faster/lighter
    
    @classmethod
    def setup_directories(cls):
        os.makedirs(cls.LOG_DIR, exist_ok=True)
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.COLMAP_WORKSPACE, exist_ok=True)
        os.makedirs(cls.DA3_OUTPUT_DIR, exist_ok=True)

import os

class PipelineConfig:
    # ---------------------------------------------------------
    # System Paths
    # ---------------------------------------------------------
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    LOG_DIR = os.path.join(BASE_DIR, "logs")
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")
    DA3_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "da3_chunks")
    
    # ---------------------------------------------------------
    # Hardware & Memory Monitoring Settings
    # ---------------------------------------------------------
    VRAM_CRITICAL_PERCENT = 90.0
    RAM_CRITICAL_PERCENT = 85.0
    MONITOR_INTERVAL_SEC = 2.0  # Check memory every 2 seconds

    # ---------------------------------------------------------
    # DA3 & Chunking Settings
    # ---------------------------------------------------------
    # We use da3metric-large to get metric depth and allow inter-chunk alignment!
    DA3_MODEL_NAME = "da3metric-large"
    DA3_PROCESS_RES = 504
    CHUNK_SIZE = 15
    CHUNK_OVERLAP = 5
    
    # ---------------------------------------------------------
    # Point Cloud Fusion Settings
    # ---------------------------------------------------------
    VOXEL_SIZE_DOWNSAMPLE = 0.005  # 5mm voxel size for the final mesh
    
    @classmethod
    def setup_directories(cls):
        os.makedirs(cls.LOG_DIR, exist_ok=True)
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.DA3_OUTPUT_DIR, exist_ok=True)

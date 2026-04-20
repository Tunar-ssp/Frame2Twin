import os
import subprocess
from utils.logger import logger
from config.settings import PipelineConfig

class ColmapRunner:
    """
    Wrapper around the COLMAP CLI for large-scale pose estimation.
    Runs feature extraction, matching, and mapping.
    """
    def __init__(self, image_dir: str):
        self.image_dir = image_dir
        self.workspace = PipelineConfig.COLMAP_WORKSPACE
        self.db_path = os.path.join(self.workspace, "database.db")
        self.model_dir = os.path.join(self.workspace, "sparse")
        self.txt_model_dir = os.path.join(self.workspace, "sparse_txt")
        
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.txt_model_dir, exist_ok=True)
        
    def _run_cmd(self, cmd_args):
        logger.info(f"Running COLMAP Command: {' '.join(cmd_args)}")
        
        # Prevent Qt xcb plugin crashes in headless/CLI mode
        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        
        result = subprocess.run(cmd_args, capture_output=True, text=True, env=env)
        if result.returncode != 0:
            logger.error(f"COLMAP command failed: {result.stderr}")
            raise RuntimeError(f"COLMAP failed: {result.stderr}")
        return result.stdout
        
    def run_pipeline(self):
        logger.info("Starting COLMAP pipeline for global pose estimation...")
        
        # Determine GPU flags
        use_gpu_str = "1" if PipelineConfig.COLMAP_USE_GPU else "0"
        
        # 1. Feature Extraction
        # PINHOLE camera model is ideal for DA3
        self._run_cmd([
            "colmap", "feature_extractor",
            "--database_path", self.db_path,
            "--image_path", self.image_dir,
            "--ImageReader.camera_model", "PINHOLE",
            "--ImageReader.single_camera", "1",
            "--SiftExtraction.use_gpu", use_gpu_str
        ])
        
        # 2. Matching
        if PipelineConfig.COLMAP_MATCHER == "sequential":
            self._run_cmd([
                "colmap", "sequential_matcher",
                "--database_path", self.db_path,
                "--SiftMatching.use_gpu", use_gpu_str
            ])
        elif PipelineConfig.COLMAP_MATCHER == "vocab_tree":
            self._run_cmd([
                "colmap", "vocab_tree_matcher",
                "--database_path", self.db_path,
                "--SiftMatching.use_gpu", use_gpu_str
            ])
        else:
            # Fallback to exhaustive for small sets, though warned
            self._run_cmd([
                "colmap", "exhaustive_matcher",
                "--database_path", self.db_path,
                "--SiftMatching.use_gpu", use_gpu_str
            ])
            
        # 3. Mapping
        self._run_cmd([
            "colmap", "mapper",
            "--database_path", self.db_path,
            "--image_path", self.image_dir,
            "--output_path", self.model_dir
        ])
        
        # Mapping creates subdirectories like sparse/0/
        # We need to find the best model (usually 0) and convert it
        model_0_dir = os.path.join(self.model_dir, "0")
        if not os.path.exists(model_0_dir):
            raise RuntimeError("COLMAP failed to reconstruct any model (no sparse/0 directory).")
            
        # 4. Convert to TXT
        self._run_cmd([
            "colmap", "model_converter",
            "--input_path", model_0_dir,
            "--output_path", self.txt_model_dir,
            "--output_type", "TXT"
        ])
        
        logger.info(f"COLMAP pipeline completed. TXT model exported to {self.txt_model_dir}")
        return self.txt_model_dir

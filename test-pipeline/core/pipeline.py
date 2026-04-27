import os
import sys
import glob

# Ensure Depth-Anything-3 is in path so we can import its modules
DA3_PATH = "/home/tunar_ssp/Documents/MyCode/playground/Depth-Anything-3/src"
if DA3_PATH not in sys.path:
    sys.path.append(DA3_PATH)

import torch
import gc
from depth_anything_3.api import DepthAnything3
from utils.logger import logger
from utils.monitor import HardwareMonitor
from config.settings import PipelineConfig
from core.fusion import PointCloudFusion

class DigitalTwinPipeline:
    def __init__(self, input_image_dir: str):
        self.input_image_dir = os.path.abspath(input_image_dir)
        self.monitor = HardwareMonitor()
        PipelineConfig.setup_directories()
        
    def run(self):
        logger.info("=== Starting DA3-First Metric Digital Twin Pipeline ===")
        self.monitor.start()
        
        try:
            # 1. Image Discovery
            image_paths = sorted(glob.glob(os.path.join(self.input_image_dir, "*.png")) + 
                               glob.glob(os.path.join(self.input_image_dir, "*.jpg")))
            
            if not image_paths:
                raise RuntimeError(f"No images found in {self.input_image_dir}")
                
            logger.info(f"Found {len(image_paths)} images.")
            
            # 2. Chunking
            step = PipelineConfig.CHUNK_SIZE - PipelineConfig.CHUNK_OVERLAP
            chunks = []
            for i in range(0, len(image_paths), step):
                end = min(i + PipelineConfig.CHUNK_SIZE, len(image_paths))
                chunk_paths = image_paths[i:end]
                if len(chunk_paths) >= 2:
                    chunks.append(chunk_paths)
                if end == len(image_paths):
                    break
                    
            logger.info(f"Created {len(chunks)} chunks (size {PipelineConfig.CHUNK_SIZE}, overlap {PipelineConfig.CHUNK_OVERLAP}).")
            
            # 3. DA3 Inference
            logger.info("--- Step 1: DA3 Metric Inference (COLMAP Export) ---")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading DA3 model: {PipelineConfig.DA3_MODEL_NAME} on {device}")
            
            # Enable cuDNN autotuner to maximize GPU throughput for convolutions
            if device == "cuda":
                torch.backends.cudnn.benchmark = True
                
            da3_model = DepthAnything3(preset=PipelineConfig.DA3_MODEL_NAME)
            da3_model.to(device)
            
            from tqdm import tqdm
            logger.info(f"Starting DA3 Inference on {len(chunks)} chunks...")
            for chunk_idx, chunk_imgs in enumerate(tqdm(chunks, desc="DA3 Inference", unit="chunk")):
                self.monitor.check_memory_once()
                
                chunk_export_dir = os.path.join(PipelineConfig.DA3_OUTPUT_DIR, f"chunk_{chunk_idx:04d}")
                os.makedirs(chunk_export_dir, exist_ok=True)
                
                # Robust Checkpointing: Skip if chunk was previously completed successfully
                done_marker = os.path.join(chunk_export_dir, ".done")
                if os.path.exists(done_marker):
                    logger.debug(f"Chunk {chunk_idx + 1}/{len(chunks)} already processed. Skipping.")
                    continue
                
                # We use extrinsics=None to let DA3 estimate pose from scratch!
                prediction = da3_model.inference(
                    image=chunk_imgs,
                    extrinsics=None,
                    align_to_input_ext_scale=False, # We want DA3's native metric scale
                    process_res=PipelineConfig.DA3_PROCESS_RES,
                    export_dir=chunk_export_dir,
                    export_format="colmap", # Native COLMAP export (no GLB gltf axis flips!)
                )
                
                # Mark as successfully completed to guarantee checkpoint integrity
                with open(done_marker, "w") as f:
                    f.write("done")
                    
                logger.info(f"Chunk {chunk_idx + 1} completed.")
                
                # Aggressive memory flush
                del prediction
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
            # Free DA3 Model
            logger.info("Freeing DA3 Model...")
            del da3_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
            # 4. Point Cloud Fusion
            logger.info("--- Step 2: Global Point Cloud Fusion via Overlaps ---")
            fusion = PointCloudFusion(PipelineConfig.DA3_OUTPUT_DIR)
            final_output = os.path.join(PipelineConfig.OUTPUT_DIR, "final_digital_twin.ply")
            fusion.fuse(final_output)
            
            logger.info("=== Pipeline Completed Successfully ===")
            
        except Exception as e:
            logger.exception(f"Pipeline failed: {e}")
            sys.exit(1)
        finally:
            self.monitor.stop()

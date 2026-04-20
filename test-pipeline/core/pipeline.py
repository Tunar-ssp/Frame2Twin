import os
import sys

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
from colmap_integration.runner import ColmapRunner
from colmap_integration.parser import ColmapParser
from core.chunker import DatasetChunker
from core.fusion import PointCloudFusion
from utils.checkpoint import CheckpointManager

class DigitalTwinPipeline:
    def __init__(self, input_image_dir: str):
        self.input_image_dir = os.path.abspath(input_image_dir)
        self.monitor = HardwareMonitor()
        self.checkpoint = CheckpointManager()
        PipelineConfig.setup_directories()
        
    def run(self):
        logger.info("=== Starting Digital Twin Pipeline ===")
        self.monitor.start()
        
        try:
            # 1. Global Pose Estimation (COLMAP)
            logger.info("--- Step 1: Global Pose Estimation ---")
            
            txt_model_dir = os.path.join(PipelineConfig.COLMAP_WORKSPACE, "sparse_txt")
            if self.checkpoint.should_run_colmap(self.input_image_dir):
                runner = ColmapRunner(self.input_image_dir)
                txt_model_dir = runner.run_pipeline()
                self.checkpoint.mark_colmap_done(self.input_image_dir)
            
            parser = ColmapParser(txt_model_dir)
            image_names, extrinsics, intrinsics = parser.get_matrices()
            
            # Map filenames to full paths
            full_image_paths = [os.path.join(self.input_image_dir, name) for name in image_names]
            
            # Check if files exist
            valid_paths = []
            for p in full_image_paths:
                if not os.path.exists(p):
                    logger.warning(f"Image not found: {p}")
                else:
                    valid_paths.append(p)
                    
            if not valid_paths:
                raise RuntimeError("No valid images found after COLMAP parsing.")
            
            # 2. Chunking
            logger.info("--- Step 2: Chunking Dataset ---")
            chunker = DatasetChunker(chunk_size=PipelineConfig.CHUNK_SIZE, overlap=PipelineConfig.CHUNK_OVERLAP)
            chunks = chunker.create_chunks(valid_paths, extrinsics, intrinsics)
            logger.info(f"Created {len(chunks)} chunks.")
            
            # 3. DA3 Inference
            logger.info("--- Step 3: DA3 Depth Inference ---")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading DA3 model: {PipelineConfig.DA3_MODEL_NAME} on {device}")
            
            # Enable cuDNN autotuner to maximize GPU throughput for convolutions
            if device == "cuda":
                torch.backends.cudnn.benchmark = True
                logger.info("Enabled cuDNN benchmark for optimized GPU utilization.")
                
            da3_model = DepthAnything3(preset=PipelineConfig.DA3_MODEL_NAME)
            da3_model.to(device)
            
            from tqdm import tqdm
            logger.info(f"Starting DA3 Inference on {len(chunks)} chunks...")
            for chunk_idx, (chunk_imgs, chunk_ext, chunk_int) in enumerate(tqdm(chunks, desc="DA3 Inference", unit="chunk")):
                logger.debug(f"Processing Chunk {chunk_idx + 1}/{len(chunks)} ({len(chunk_imgs)} images)")
                
                # Check memory before inference
                self.monitor.check_memory_once()
                
                # We need to construct export kwargs
                chunk_export_dir = os.path.join(PipelineConfig.DA3_OUTPUT_DIR, f"chunk_{chunk_idx:04d}")
                os.makedirs(chunk_export_dir, exist_ok=True)
                
                prediction = da3_model.inference(
                    image=chunk_imgs,
                    extrinsics=chunk_ext,
                    intrinsics=chunk_int,
                    align_to_input_ext_scale=True, # Critical for maintaining COLMAP's global scale
                    process_res=PipelineConfig.DA3_PROCESS_RES,
                    export_dir=chunk_export_dir,
                    export_format="glb", # Fixed: DA3 uses 'glb' not 'ply'
                    show_cameras=False # Disable cameras to only get points
                )
                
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
            logger.info("--- Step 4: Point Cloud Fusion ---")
            fusion = PointCloudFusion(PipelineConfig.DA3_OUTPUT_DIR)
            final_output = os.path.join(PipelineConfig.OUTPUT_DIR, "final_digital_twin.ply")
            fusion.fuse(final_output)
            
            logger.info("=== Pipeline Completed Successfully ===")
            
        except RuntimeError as re:
            logger.error(f"Runtime Error during pipeline execution: {re}")
            sys.exit(1)
        except MemoryError as me:
            logger.error("Out of Memory! Try reducing CHUNK_SIZE or DA3_PROCESS_RES in config/settings.py.")
            sys.exit(1)
        except Exception as e:
            logger.exception("Pipeline failed with an unexpected error.")
            sys.exit(1)
        finally:
            self.monitor.stop()

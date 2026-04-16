import torch
import numpy as np
import cv2
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from . import config

class DepthEngine:
    """
    Pass 2: Real-Time Neural Depth Predictor.
    Designed to sit natively on a dedicated GPU thread and consume frames 
    as they stream in.
    """
    def __init__(self, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None

    def start_engine(self):
        """Loads model into isolated VRAM."""
        if self.model is None:
            print(f"[DepthEngine] Booting DA-V2 Core on {self.device}...")
            self.processor = AutoImageProcessor.from_pretrained(config.MODEL_NAME)
            self.model = AutoModelForDepthEstimation.from_pretrained(config.MODEL_NAME).to(self.device)
            self.model.eval()

    def stop_engine(self):
        self.model = None
        self.processor = None
        torch.cuda.empty_cache()

    @torch.no_grad()
    def infer_single(self, img_rgb):
        """Processes a single stream frame with sub-30ms latency target."""
        inputs = self.processor(images=img_rgb, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        
        post_processed = torch.nn.functional.interpolate(
            outputs.predicted_depth.unsqueeze(1),
            size=img_rgb.shape[:2],
            mode="bicubic", align_corners=False
        )
        
        disparity = post_processed.squeeze().cpu().numpy()
        
        # Pseudo-metric depth calculation
        # Raw DA v2 disparity is relative inverse depth.
        # We avoid per-frame min-max scaling to preserve spatial structure across frames.
        # Ensure parity and prevent division by zero using safe numerical bounds.
        disparity = np.clip(disparity, 1e-4, None)
        depth = config.DEPTH_SCALE / disparity
        
        # Soft clipping to prevent infinity outliers
        depth_metric = np.clip(depth, config.NEAR, 20.0)
        
        # Explicit VRAM Cleanup
        del inputs
        del outputs
        del post_processed
        
        return depth_metric.astype(np.float32)

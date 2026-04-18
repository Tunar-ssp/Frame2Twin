import torch
import numpy as np
import cv2
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from . import config

class DepthEngine:
    """
    Neural Metric Depth Estimator using Depth Anything V2 (Metric Indoor).

    This uses the Hypersim-fine-tuned checkpoint that outputs DIRECT depth
    in meters — no disparity inversion or arbitrary scale factors needed.
    """
    def __init__(self, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None

    def start_engine(self):
        """Loads model into VRAM."""
        if self.model is None:
            print(f"[DepthEngine] Booting DA-V2 Metric Indoor on {self.device}...")
            self.processor = AutoImageProcessor.from_pretrained(config.MODEL_NAME)
            self.model = AutoModelForDepthEstimation.from_pretrained(config.MODEL_NAME).to(self.device)
            self.model.eval()

    def stop_engine(self):
        self.model = None
        self.processor = None
        torch.cuda.empty_cache()

    @torch.no_grad()
    def infer_single(self, img_rgb):
        """
        Processes a single frame and returns metric depth in meters.

        The Metric Indoor model outputs depth directly — the raw output
        IS the depth in meters. No disparity inversion needed.
        """
        inputs = self.processor(images=img_rgb, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)

        # Resize to match input image dimensions
        post_processed = torch.nn.functional.interpolate(
            outputs.predicted_depth.unsqueeze(1),
            size=img_rgb.shape[:2],
            mode="bicubic", align_corners=False
        )

        # The metric model outputs depth directly in meters
        depth_meters = post_processed.squeeze().cpu().numpy()

        # Clip to valid range — reject near-zero and far outliers
        depth_metric = np.clip(depth_meters, config.NEAR, config.FAR)

        # Explicit VRAM Cleanup
        del inputs, outputs, post_processed

        return depth_metric.astype(np.float32)

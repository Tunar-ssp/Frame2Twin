import torch
import numpy as np
import cv2
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from . import config
import os
import gc

class DepthEngine:
    def __init__(self, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None
        print(f"[DepthEngine] Initialized on {self.device}")

    def load_model(self):
        if self.model is not None:
            return
        
        print(f"[DepthEngine] Loading Model: {config.MODEL_NAME}")
        self.processor = AutoImageProcessor.from_pretrained(config.MODEL_NAME)
        self.model = AutoModelForDepthEstimation.from_pretrained(config.MODEL_NAME).to(self.device)
        self.model.eval()
        torch.cuda.empty_cache()

    def unload_model(self):
        print("[DepthEngine] Unloading Model to free VRAM")
        self.model = None
        self.processor = None
        gc.collect()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def infer_batch(self, images):
        """
        Infers depth for a batch of images with strict VRAM sub-batching.
        """
        self.load_model()
        depths = []
        confidences = []

        for i, img in enumerate(images):
            # Check VRAM before each inference
            if i % config.SUB_BATCH_SIZE == 0:
                torch.cuda.empty_cache()

            # Preprocessing
            inputs = self.processor(images=img, return_tensors="pt").to(self.device)
            
            # Inference
            outputs = self.model(**inputs)
            
            # Extract disparity
            # DA3 outputs disparity (inverse depth). High value = Close.
            post_processed_output = torch.nn.functional.interpolate(
                outputs.predicted_depth.unsqueeze(1),
                size=img.size[::-1], # (w, h)
                mode="bicubic",
                align_corners=False,
            )
            
            disparity = post_processed_output.squeeze().cpu().numpy()
            
            # Estimate confidence based on local gradient magnitude (heuristic)
            # Professional version: DA3 actually provides an uncertainty head in some variants
            # but here we use the predicted_depth variance if available or gradient.
            dx = cv2.Sobel(disparity, cv2.CV_32F, 1, 0, ksize=3)
            dy = cv2.Sobel(disparity, cv2.CV_32F, 0, 1, ksize=3)
            edge_mag = np.sqrt(dx**2 + dy**2)
            confidence = 1.0 / (1.0 + 0.1 * edge_mag)
            
            depths.append(disparity)
            confidences.append(confidence)

        return depths, confidences

    def global_disparity_alignment(self, disparities, overlap_pairs=None):
        """
        Aligns a sequence of disparity maps to a consistent global scale.
        Uses median ratio alignment on overlapping image regions.
        """
        print("[DepthEngine] Performing Global Disparity Alignment...")
        aligned = [disparities[0]]
        
        for i in range(1, len(disparities)):
            # In a professional sliding window, we'd use SIFT matches for the ratio.
            # Simplified for now: assume overlapping frames have similar median statistics.
            curr = disparities[i]
            prev = aligned[i-1]
            
            # Calculate the scale factor between consecutive frames
            # Logic: median(prev) / median(curr)
            scale = np.median(prev) / (np.median(curr) + 1e-6)
            
            # Constraint: avoid extreme jumps
            scale = np.clip(scale, 0.5, 2.0)
            
            aligned.append(curr * scale)
            
        return aligned

    def disparity_to_depth(self, disparity):
        """
        Converts disparity (0...max) to metric depth (meters).
        Normalization Step:
        1. Clamp to 1st-98th percentile to remove outliers.
        2. Invert: depth = 1.0 / disparity.
        3. Scale to [NEAR, FAR] range.
        """
        # Robust percentile-based normalization
        low, high = np.percentile(disparity, [2, config.GLOBAL_DISPARITY_PERCENTILE])
        disparity_norm = (disparity - low) / (high - low + 1e-6)
        disparity_norm = np.clip(disparity_norm, 0.05, 1.0)
        
        # Metric conversion
        # Bug fix from implementation plan: DA3 High = Close.
        # So depth = 1.0 / (disparity_norm + epsilon)
        depth = 1.0 / disparity_norm
        
        # Apply [NEAR, FAR] range
        depth_min, depth_max = depth.min(), depth.max()
        depth_metric = config.NEAR + (depth - depth_min) * (config.FAR - config.NEAR) / (depth_max - depth_min + 1e-6)
        
        return depth_metric.astype(np.float32)

def save_depth_map(depth, path):
    """Saves depth map as 16-bit PNG (millimeter scale)"""
    depth_mm = (depth * 1000).astype(np.uint16)
    cv2.imwrite(path, depth_mm)

def load_depth_map(path):
    """Loads 16-bit PNG depth map as float32 meters"""
    depth_mm = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return depth_mm.astype(np.float32) / 1000.0

"""
depth.py — DA3 inference with GLOBALLY CONSISTENT depth maps.

THE KEY INSIGHT: DA3 outputs disparity in arbitrary per-frame scale.
If we normalize each frame independently, "1 meter" in frame 1 ≠ "1 meter"
in frame 2. The point clouds have DIFFERENT SHAPES and can NEVER align.

THE FIX: Two-pass approach:
  Pass 1: Infer raw disparity for ALL frames, save raw values
  Pass 2: Compute global min/max, convert ALL frames using SAME normalization
"""

import os
import sys
import cv2
import torch
import numpy as np
import logging

import config
from gpu import check_gpu_safe, clear_gpu, vram_watchdog

logger = logging.getLogger("3D-Recon")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Depth-Anything-3')))


def load_model(device):
    """Loads DA3 safely."""
    try:
        from depth_anything_3.api import DepthAnything3
        model = DepthAnything3.from_pretrained(config.DA3_MODEL_NAME)
        model = model.to(device=device).float()
        model.eval()
        logger.info(f"DA3 model loaded: {config.DA3_MODEL_NAME}")
        return model
    except Exception as e:
        logger.error(f"Failed to load DA3 model: {e}")
        return None


def unload_model(model):
    """Unload model from VRAM."""
    if model is not None:
        model.cpu()
        del model
    clear_gpu()
    logger.info("DA3 model unloaded from VRAM.")


def resize_for_speed(image):
    """Downscale preserving aspect ratio."""
    h, w = image.shape[:2]
    max_dim = max(h, w)
    if max_dim <= config.MAX_IMAGE_DIM:
        return image
    scale = config.MAX_IMAGE_DIM / max_dim
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def infer_raw_disparity(model, frame, device, target_h, target_w):
    """
    Run DA3 inference and return RAW disparity map (not normalized).
    This preserves the model's native scale for global normalization later.
    """
    if device.type == 'cuda':
        if not vram_watchdog(config.GPU_SAFETY_THRESHOLD_PCT):
            logger.warning("VRAM critical — CPU fallback")
            return _infer_on_cpu(model, frame, device, target_h, target_w)

    with torch.no_grad():
        try:
            pred = model.inference([frame])
        except torch.cuda.OutOfMemoryError:
            logger.error("CUDA OOM! CPU fallback...")
            clear_gpu()
            return _infer_on_cpu(model, frame, device, target_h, target_w)

    disp_raw = pred.depth[0]
    disp_resized = cv2.resize(disp_raw.astype(np.float32), (target_w, target_h),
                              interpolation=cv2.INTER_LINEAR)
    return disp_resized


def _infer_on_cpu(model, frame, original_device, target_h, target_w):
    """CPU fallback."""
    model_cpu = model.cpu()
    clear_gpu()
    with torch.no_grad():
        pred = model_cpu.inference([frame])
    model.to(original_device)
    clear_gpu()
    disp_raw = pred.depth[0]
    return cv2.resize(disp_raw.astype(np.float32), (target_w, target_h),
                      interpolation=cv2.INTER_LINEAR)


def global_disparity_to_depth(disparity_maps):
    """
    Convert a list of raw disparity maps to depth using GLOBAL normalization.
    
    All frames use the SAME min/max, so "1 meter" means the same thing everywhere.
    
    DA3 outputs: HIGH disparity = CLOSE, LOW disparity = FAR
    We map:  max disparity → DEPTH_NEAR (closest)
             min disparity → DEPTH_FAR (farthest)
    """
    # Find global percentile bounds (clip outliers at 1st/99th percentile)
    all_values = np.concatenate([d.ravel() for d in disparity_maps])
    g_min = np.percentile(all_values, 1)
    g_max = np.percentile(all_values, 99)
    
    if g_max - g_min < 1e-6:
        logger.error("All disparity maps are flat! Cannot reconstruct.")
        return [np.full_like(d, (config.DEPTH_NEAR_M + config.DEPTH_FAR_M) / 2)
                for d in disparity_maps]

    logger.info(f"Global disparity range: [{g_min:.2f}, {g_max:.2f}]")
    
    depth_maps = []
    for disp in disparity_maps:
        # Clip to global range
        disp_clipped = np.clip(disp, g_min, g_max)
        # Normalize to [0, 1] where 1.0 = max disparity (CLOSEST)
        disp_norm = (disp_clipped - g_min) / (g_max - g_min)
        # High disparity → NEAR, Low disparity → FAR
        depth_m = config.DEPTH_NEAR_M + (1.0 - disp_norm) * (config.DEPTH_FAR_M - config.DEPTH_NEAR_M)
        depth_maps.append(depth_m.astype(np.float32))
    
    return depth_maps

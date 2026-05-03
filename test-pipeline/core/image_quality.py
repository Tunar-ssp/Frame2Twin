"""
Image quality assessment: blur, exposure, texture, duplicates.

All functions operate on single images (numpy arrays) — no GPU needed.
"""

import numpy as np
from pathlib import Path
from typing import Optional

from utils.logging_setup import get_logger

log = get_logger("image_quality")


def compute_blur_score(gray: np.ndarray) -> float:
    """
    Laplacian variance — higher = sharper.

    A blurry image has smooth gradients → low Laplacian variance.
    Threshold ~100 works for typical indoor photos.
    """
    # Laplacian kernel: [[0,1,0],[1,-4,1],[0,1,0]]
    # Use numpy convolution to avoid OpenCV dependency at import time
    import cv2
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def compute_overexposure_ratio(image: np.ndarray) -> float:
    """
    Fraction of pixels at maximum value (255).
    Includes all channels — if ANY channel is at 255 for a pixel, it counts.
    """
    if image.ndim == 3:
        maxed = np.any(image == 255, axis=2)
    else:
        maxed = image == 255
    return float(maxed.sum()) / maxed.size


def compute_underexposure_ratio(image: np.ndarray, threshold: int = 20) -> float:
    """
    Fraction of pixels below brightness threshold.
    For RGB, checks the max channel value (if all channels < threshold → dark).
    """
    if image.ndim == 3:
        dark = np.all(image < threshold, axis=2)
    else:
        dark = image < threshold
    return float(dark.sum()) / dark.size


def compute_texture_score(gray: np.ndarray) -> float:
    """
    Mean gradient magnitude — higher = more texture.
    Texture-less surfaces (white walls) score < 5.
    """
    # Sobel-like gradient via numpy diff
    gx = np.diff(gray.astype(np.float32), axis=1)
    gy = np.diff(gray.astype(np.float32), axis=0)
    # Crop to same size
    h, w = min(gx.shape[0], gy.shape[0]), min(gx.shape[1], gy.shape[1])
    gx = gx[:h, :w]
    gy = gy[:h, :w]
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return float(mag.mean())


def compute_perceptual_hash(gray: np.ndarray, hash_size: int = 8) -> int:
    """
    Simple average-hash for duplicate detection.
    Resize to hash_size × hash_size, compute mean, threshold → binary hash.
    """
    import cv2
    small = cv2.resize(gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    mean_val = small.mean()
    bits = (small > mean_val).flatten()
    h = 0
    for bit in bits:
        h = (h << 1) | int(bit)
    return h


def hamming_distance(h1: int, h2: int) -> int:
    """Count differing bits between two hashes."""
    xor = h1 ^ h2
    count = 0
    while xor:
        count += xor & 1
        xor >>= 1
    return count


def assess_image(
    image_path: str,
    blur_threshold: float = 100.0,
    overexposure_pct: float = 0.15,
    underexposure_pct: float = 0.20,
    min_texture_gradient: float = 5.0,
) -> dict:
    """
    Run all quality checks on a single image.

    Returns:
        {
            "path": str,
            "valid": bool,
            "blur_score": float,
            "overexposure_ratio": float,
            "underexposure_ratio": float,
            "texture_score": float,
            "phash": int,
            "issues": list[str],
            "width": int,
            "height": int,
        }
    """
    import cv2

    result = {
        "path": image_path,
        "valid": True,
        "issues": [],
        "blur_score": 0.0,
        "overexposure_ratio": 0.0,
        "underexposure_ratio": 0.0,
        "texture_score": 0.0,
        "phash": 0,
        "width": 0,
        "height": 0,
    }

    # Load image
    try:
        image = cv2.imread(image_path)
        if image is None:
            result["valid"] = False
            result["issues"].append("corrupt_or_unreadable")
            return result
    except Exception as e:
        result["valid"] = False
        result["issues"].append(f"load_error: {e}")
        return result

    h, w = image.shape[:2]
    result["width"] = w
    result["height"] = h

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Blur
    blur = compute_blur_score(gray)
    result["blur_score"] = blur
    if blur < blur_threshold:
        result["issues"].append(f"blurry (score={blur:.1f})")
        result["valid"] = False

    # Overexposure
    over = compute_overexposure_ratio(rgb)
    result["overexposure_ratio"] = over
    if over > overexposure_pct:
        result["issues"].append(f"overexposed ({over:.1%})")
        # Don't invalidate — just flag (still has some useful depth)

    # Underexposure
    under = compute_underexposure_ratio(rgb)
    result["underexposure_ratio"] = under
    if under > underexposure_pct:
        result["issues"].append(f"underexposed ({under:.1%})")

    # Texture
    tex = compute_texture_score(gray)
    result["texture_score"] = tex
    if tex < min_texture_gradient:
        result["issues"].append(f"low_texture (score={tex:.1f})")
        # Don't invalidate — but warn

    # Perceptual hash (for duplicate detection)
    result["phash"] = compute_perceptual_hash(gray)

    return result

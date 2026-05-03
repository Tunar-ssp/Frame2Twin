"""
Flying pixel detection and removal.

At depth discontinuities (object edges), adjacent pixels can have
drastically different depth values. The pixels at the boundary get
interpolated depth that places them in mid-air ("flying pixels").

This module uses relative depth gradients (gradient / depth) so the
threshold works at any scale: a 6m jump at 2m depth is 300% = flying,
while a 0.01m gradient at 2m depth is 0.5% = fine.
"""

import numpy as np
from utils.logging_setup import get_logger

log = get_logger("flying_pixels")


def compute_depth_gradient(depth: np.ndarray) -> np.ndarray:
    """Compute absolute depth gradient magnitude via finite differences."""
    gx = np.zeros_like(depth)
    gy = np.zeros_like(depth)
    gx[:, 1:] = np.abs(depth[:, 1:] - depth[:, :-1])
    gy[1:, :] = np.abs(depth[1:, :] - depth[:-1, :])
    return np.sqrt(gx ** 2 + gy ** 2)


def detect_flying_pixels(
    depth: np.ndarray,
    rel_gradient_threshold: float = 0.5,
    erosion_px: int = 2,
    gradient_mult: float = 5.0,
) -> np.ndarray:
    """
    Detect flying pixels at depth discontinuities.

    Uses RELATIVE gradient (gradient / local_depth) as the primary signal.
    A pixel with depth=2m and gradient=6m has relative gradient=3.0 (300%),
    which clearly indicates a depth edge artifact.

    Args:
        depth: [H, W] depth map.
        rel_gradient_threshold: reject if (gradient / depth) > this.
            Default 0.5 = 50% change between adjacent pixels.
        erosion_px: dilate the rejected region by this many pixels.
        gradient_mult: fallback absolute threshold multiplier (unused
            if relative gradient catches everything, kept for API compat).

    Returns:
        [H, W] bool mask where True = valid (keep), False = flying (reject).
    """
    valid_depth = depth > 0.001
    grad = compute_depth_gradient(depth)

    # Relative gradient: what fraction of the depth does the gradient represent?
    safe_depth = np.where(valid_depth, depth, 1.0)  # avoid /0
    rel_grad = grad / safe_depth

    # Primary detection: relative gradient threshold
    flying_mask = (rel_grad > rel_gradient_threshold) & valid_depth

    # Secondary: pixels bordering invalid regions
    invalid_neighbors = _has_invalid_neighbor(depth, valid_threshold=0.001)
    flying_mask |= (invalid_neighbors & valid_depth)

    # Dilate to catch the halo around edges
    if erosion_px > 0:
        flying_mask = _dilate_mask(flying_mask, iterations=erosion_px)

    valid = ~flying_mask
    n_rejected = int(flying_mask.sum())
    n_total = int(valid_depth.sum())
    if n_rejected > 0:
        pct = n_rejected / max(n_total, 1) * 100
        log.debug(f"Flying pixels: removed {n_rejected}/{n_total} ({pct:.1f}%)")

    return valid


def _has_invalid_neighbor(depth: np.ndarray, valid_threshold: float) -> np.ndarray:
    """Check if any 4-connected neighbor has invalid depth."""
    invalid = depth <= valid_threshold
    H, W = depth.shape
    result = np.zeros((H, W), dtype=bool)
    result[:-1, :] |= invalid[1:, :]
    result[1:, :]  |= invalid[:-1, :]
    result[:, :-1] |= invalid[:, 1:]
    result[:, 1:]  |= invalid[:, :-1]
    return result


def _dilate_mask(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Dilate a boolean mask by N pixels (4-connected)."""
    dilated = mask.copy()
    for _ in range(iterations):
        padded = np.pad(dilated, 1, mode="constant", constant_values=False)
        dilated = (
            padded[1:-1, 1:-1] |
            padded[:-2, 1:-1]  |
            padded[2:, 1:-1]   |
            padded[1:-1, :-2]  |
            padded[1:-1, 2:]
        )
    return dilated

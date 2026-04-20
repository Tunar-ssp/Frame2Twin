"""
Per-Frame Metric Alignment.

DA3 produces *relative* depth maps, meaning both scale and offset (shift)
vary significantly between frames. Applying a single global scale factor
to the camera poses breaks geometry entirely.

This module computes a unique scale (s) and shift (t) for *every* frame
by solving a least-squares fit against the COLMAP sparse 3D point cloud
projected into the image: d_metric = s * d_da3 + t
"""

import numpy as np
from sklearn.linear_model import RANSACRegressor
from . import config
from .logger import log

def build_image_point_map(sparse_points):
    """
    Invert the COLMAP sparse point track dictionary.
    
    Args:
        sparse_points: dict { point_id: {'xyz': np.array(3), 'track': [(img_id, pt2d_idx), ...]} }
        
    Returns:
        dict: { img_id: list of np.array(3) world coordinates }
    """
    image_to_points = {}
    for pid, data in sparse_points.items():
        xyz = data['xyz']
        for img_id, _ in data['track']:
            if img_id not in image_to_points:
                image_to_points[img_id] = []
            image_to_points[img_id].append(xyz)
    
    # Convert lists to numpy arrays for faster projection
    for img_id in image_to_points:
        image_to_points[img_id] = np.array(image_to_points[img_id])
        
    return image_to_points


def align_depth_map(depth_map, world_points, pose, K, orig_w, orig_h):
    """
    Align a DA3 relative depth map to metric space using COLMAP sparse points.
    Solves: d_metric = scale * d_da3 + shift
    
    Args:
        depth_map:    np.ndarray (H, W) relative depth map from DA3
        world_points: np.ndarray (N, 3) COLMAP 3D points visible in this image
        pose:         np.ndarray (4, 4) c2w pose
        K:            np.ndarray (3, 3) intrinsic matrix
        orig_w:       int original image width
        orig_h:       int original image height
        
    Returns:
        aligned_depth: np.ndarray (H, W) metric depth map
        scale: float
        shift: float
    """
    if world_points is None or len(world_points) < 10:
        log.warning(f"[Align] Insufficient sparse points ({len(world_points) if world_points is not None else 0}). Returning raw depth.")
        return depth_map, 1.0, 0.0
        
    # 1. Project world points into camera space
    # pose is c2w, so w2c is inv(pose)
    R_w2c = pose[:3, :3].T
    t_w2c = -R_w2c @ pose[:3, 3]
    
    pts_cam = (R_w2c @ world_points.T).T + t_w2c  # (N, 3)
    
    # 2. Extract valid depths (z > 0)
    z_colmap = pts_cam[:, 2]
    valid_mask = z_colmap > 0.1
    pts_cam = pts_cam[valid_mask]
    z_colmap = z_colmap[valid_mask]
    
    if len(z_colmap) < 10:
        return depth_map, 1.0, 0.0
        
    # 3. Project to 2D image coordinates (original image space)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    u_orig = (pts_cam[:, 0] * fx / z_colmap) + cx
    v_orig = (pts_cam[:, 1] * fy / z_colmap) + cy
    
    # 3.5. Scale coordinates to the DA3 depth map resolution
    h, w = depth_map.shape
    u = u_orig * (w / float(orig_w))
    v = v_orig * (h / float(orig_h))
    
    u = np.round(u).astype(int)
    v = np.round(v).astype(int)
    
    in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    
    u = u[in_bounds]
    v = v[in_bounds]
    z_colmap = z_colmap[in_bounds]
    
    if len(z_colmap) < 10:
        return depth_map, 1.0, 0.0
        
    # 4. Extract DA3 relative depth values at these pixels
    z_da3 = depth_map[v, u]
    
    # Filter out extreme DA3 outliers (e.g. sky or invalid regions)
    valid_da3 = (z_da3 > 1e-3) & (z_da3 < np.percentile(z_da3, 99))
    z_da3 = z_da3[valid_da3].reshape(-1, 1)
    z_colmap = z_colmap[valid_da3]
    
    if len(z_da3) < 10:
        return depth_map, 1.0, 0.0
        
    # 5. RANSAC to solve for scale and shift
    try:
        ransac = RANSACRegressor(random_state=42)
        ransac.fit(z_da3, z_colmap)
        scale = float(ransac.estimator_.coef_[0])
        shift = float(ransac.estimator_.intercept_)
        
        # Prevent degenerate negative scales
        if scale <= 0:
            log.warning(f"[Align] Negative scale {scale:.4f} found. Falling back to median ratio.")
            scale = float(np.median(z_colmap / (z_da3.flatten() + 1e-6)))
            shift = 0.0
            
    except Exception as e:
        log.warning(f"[Align] RANSAC failed: {e}. Falling back to median ratio.")
        scale = float(np.median(z_colmap / (z_da3.flatten() + 1e-6)))
        shift = 0.0

    # 6. Apply to entire depth map
    aligned_depth = depth_map * scale + shift
    
    # Clamp to configured metric bounds
    aligned_depth = np.clip(aligned_depth, config.NEAR, config.FAR)
    
    return aligned_depth, scale, shift

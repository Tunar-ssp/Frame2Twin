"""
COLMAP ↔ Metric Scale Alignment.

COLMAP produces camera poses in an arbitrary coordinate system where
1 unit ≠ 1 meter. DA3 produces depth in real-world meters. This module
bridges the two by computing and applying a scale factor.

Algorithm:
  1. Pick N sample frames from the sub-map
  2. Run a quick DA3 inference to get metric depth maps
  3. Project COLMAP sparse 3D points into each camera's Z-space
  4. Compute ratio: z_metric / z_colmap for each projection
  5. Return the robust median of all ratios as the scale factor
  6. Apply scale to all COLMAP poses (translation component only)
"""

import os
import numpy as np
from . import config
from .logger import log


def estimate_metric_scale_from_images(poses, sparse_points, id_to_name,
                                       image_paths, da3_engine, extrinsics_np,
                                       intrinsics_np, sample_count=None):
    """
    Compute the scale factor to align COLMAP arbitrary units to real meters.

    This runs DA3 on a small sample of frames to get metric depth, then
    compares against COLMAP's triangulated 3D point depths.

    Args:
        poses:          dict { image_name: 4x4 c2w numpy array }
        sparse_points:  dict from parse_colmap_model (point_id -> {xyz, track})
        id_to_name:     dict mapping COLMAP image_id -> filename
        image_paths:    list of absolute paths to images (sorted, same order as poses)
        da3_engine:     Started DA3Engine instance
        extrinsics_np:  np.ndarray (N, 4, 4) world-to-camera transforms
        intrinsics_np:  np.ndarray (N, 3, 3) camera intrinsic matrices
        sample_count:   Number of frames to sample for scale estimation

    Returns:
        float: scale factor (multiply COLMAP translations by this)
    """
    if not sparse_points or not id_to_name:
        log.warning("[Scale] Insufficient data for scale estimation. Defaulting to 1.0.")
        return 1.0

    if sample_count is None:
        sample_count = getattr(config, 'SCALE_SAMPLE_FRAMES', 5)

    # Build name -> index mapping
    registered_names = sorted(poses.keys())
    name_to_idx = {name: i for i, name in enumerate(registered_names)}

    # Pick evenly-spaced sample frames
    n = len(registered_names)
    if n <= sample_count:
        sample_indices = list(range(n))
    else:
        sample_indices = np.linspace(0, n - 1, sample_count, dtype=int).tolist()

    log.info(f"[Scale] Sampling {len(sample_indices)} frames for scale estimation...")

    # Run quick DA3 on sample frames
    sample_paths = [image_paths[i] for i in sample_indices]
    sample_exts = extrinsics_np[sample_indices]
    sample_ixts = intrinsics_np[sample_indices]

    try:
        sample_depths, _ = da3_engine.infer_sample(sample_paths, sample_exts, sample_ixts)
    except Exception as e:
        log.error(f"[Scale] DA3 sample inference failed: {e}. Defaulting scale to 1.0.")
        return 1.0

    if not sample_depths:
        log.warning("[Scale] No depth maps from sample inference. Defaulting to 1.0.")
        return 1.0

    # Map sample index -> global frame info
    sample_map = {}  # sample_local_idx -> (global_name, global_idx)
    for local_i, global_i in enumerate(sample_indices):
        name = registered_names[global_i]
        sample_map[local_i] = (name, global_i)

    # Compute ratios by projecting COLMAP 3D points into sample cameras
    ratios = []
    point_keys = list(sparse_points.keys())
    np.random.shuffle(point_keys)
    sample_limit = min(2000, len(point_keys))

    for pid in point_keys[:sample_limit]:
        pt = sparse_points[pid]

        for img_id, pt2d_idx in pt['track'][:1]:
            name = id_to_name.get(img_id)
            if name is None or name not in name_to_idx:
                continue

            global_idx = name_to_idx[name]

            # Check if this frame is one of our samples
            local_idx = None
            for li, gi in enumerate(sample_indices):
                if gi == global_idx:
                    local_idx = li
                    break

            if local_idx is None or local_idx not in sample_depths:
                continue

            pose = poses[name]
            d_map = sample_depths[local_idx]

            # Project COLMAP 3D point into camera Z-space
            T_w2c = np.linalg.inv(pose)
            pt_cam = T_w2c[:3, :3] @ pt['xyz'] + T_w2c[:3, 3]
            z_colmap = pt_cam[2]

            if z_colmap <= 0.1:
                continue

            # Project to 2D image coordinates to find the corresponding depth pixel
            K = sample_ixts[local_idx]
            u = int((pt_cam[0] * K[0, 0] / z_colmap) + K[0, 2])
            v = int((pt_cam[1] * K[1, 1] / z_colmap) + K[1, 2])

            h, w = d_map.shape
            if v < 0 or v >= h or u < 0 or u >= w:
                continue

            # Sample a small 3x3 patch around the projected point for robustness
            v_start, v_end = max(0, v - 1), min(h, v + 2)
            u_start, u_end = max(0, u - 1), min(w, u + 2)
            patch = d_map[v_start:v_end, u_start:u_end]

            valid_depth = patch[(patch > config.NEAR) & (patch < config.FAR)]
            if len(valid_depth) == 0:
                continue

            z_metric = float(np.median(valid_depth))
            ratios.append(z_metric / z_colmap)

    if not ratios:
        log.warning("[Scale] No valid ratio samples. Defaulting scale to 1.0.")
        return 1.0

    # Robust median with outlier rejection (IQR filter)
    ratios = np.array(ratios)
    q1, q3 = np.percentile(ratios, [25, 75])
    iqr = q3 - q1
    mask = (ratios >= q1 - 1.5 * iqr) & (ratios <= q3 + 1.5 * iqr)
    filtered = ratios[mask]

    if len(filtered) < 3:
        scale_factor = float(np.median(ratios))
    else:
        scale_factor = float(np.median(filtered))

    log.info(f"[Scale] Computed scale factor: {scale_factor:.4f} "
             f"(from {len(filtered)}/{len(ratios)} inlier samples)")
    return scale_factor


def apply_scale_to_poses(poses, scale_factor):
    """
    Scale the translation component of all camera-to-world poses.

    COLMAP poses have arbitrary translation scale. Multiplying the
    translation by scale_factor converts them to metric (meters).

    Args:
        poses:        dict { image_name: 4x4 c2w numpy array }
        scale_factor: float — multiply translations by this

    Returns:
        dict { image_name: 4x4 c2w numpy array } — scaled poses
    """
    if abs(scale_factor - 1.0) < 1e-6:
        log.info("[Scale] Scale factor ~1.0, no adjustment needed.")
        return poses

    scaled_poses = {}
    for name, pose in poses.items():
        scaled = pose.copy()
        scaled[:3, 3] *= scale_factor  # Scale translation only
        scaled_poses[name] = scaled

    log.info(f"[Scale] Applied scale {scale_factor:.4f} to {len(scaled_poses)} poses.")
    return scaled_poses


def apply_scale_to_sparse_points(sparse_points, scale_factor):
    """
    Scale the 3D coordinates of COLMAP sparse points to metric.

    Args:
        sparse_points: dict { point_id: {'xyz': np.array(3), 'track': [...]} }
        scale_factor:  float

    Returns:
        dict — same structure with scaled xyz
    """
    if abs(scale_factor - 1.0) < 1e-6:
        return sparse_points

    for pid in sparse_points:
        sparse_points[pid]['xyz'] = sparse_points[pid]['xyz'] * scale_factor

    return sparse_points

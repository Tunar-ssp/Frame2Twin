import os
import numpy as np
from . import config
from .logger import log

def estimate_metric_scale(poses, sparse_points, id_to_name, image_dir, cache):
    """
    Computes the optimal scale factor to align COLMAP's arbitrary coordinate
    system to real-world meters from Depth Anything V2.
    
    Algorithm:
    1. Projects COLMAP triangulated 3D points into the camera space (z_colmap).
    2. Queries the metric depth map at the median depth of the frame (z_metric).
    3. Computes the ratio z_metric / z_colmap.
    4. Returns the robust median of all calculated ratios.
    """
    if not sparse_points or not id_to_name:
        log.warning("Insufficient data for scale estimation. Defaulting scale to 1.0.")
        return 1.0

    ratios = []
    
    # Pre-compute name -> fid mapping
    image_files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    name_to_fid = {name: i for i, name in enumerate(image_files)}
    
    # Shuffle point keys to ensure we sample randomly across the scene
    point_keys = list(sparse_points.keys())
    np.random.shuffle(point_keys)
    
    depth_cache = {}
    
    # Sample up to 2000 random points for statistical significance
    sample_limit = min(2000, len(point_keys))
    log.debug(f"Sampling {sample_limit} 3D points for scale estimation...")

    valid_samples = 0

    for pid in point_keys[:sample_limit]:
        pt = sparse_points[pid]
        
        # Only evaluate the first observation of the track to save I/O overhead
        for img_id, pt2d_idx in pt['track'][:1]:
            name = id_to_name.get(img_id)
            fid = name_to_fid.get(name)
            pose = poses.get(name)
            
            if fid is None or pose is None:
                continue
            
            # Load and cache metric depth map
            if fid not in depth_cache:
                if len(depth_cache) >= 50:
                    break # Stop reading new files if we have enough coverage
                try:
                    _, d_map = cache.load_frame(fid)
                    depth_cache[fid] = d_map
                except Exception as e:
                    log.error(f"Failed to load depth for fid {fid}: {e}")
                    continue
            
            d_map = depth_cache[fid]
            
            # 1. Project COLMAP 3D point into Camera Z-space
            # pose is camera-to-world. We need world-to-camera.
            T_w2c = np.linalg.inv(pose)
            pt_cam = T_w2c[:3, :3] @ pt['xyz'] + T_w2c[:3, 3]
            z_colmap = pt_cam[2]
            
            if z_colmap <= 0.1:
                continue # Ignore points behind the camera or too close
            
            # 2. Get the metric depth
            # Since we don't extract exact 2D pixel coords yet, we use the median depth 
            # of the frame as a robust proxy for the overall "depth scale" of that view.
            valid_depth = d_map[(d_map > config.NEAR) & (d_map < config.FAR)]
            if len(valid_depth) < 100:
                continue
                
            z_metric = float(np.median(valid_depth))
            
            # 3. Compute ratio
            ratios.append(z_metric / z_colmap)
            valid_samples += 1

    if not ratios:
        log.warning("No valid samples found during scale estimation. Defaulting scale to 1.0.")
        return 1.0
    
    # 4. Robust median
    scale_factor = float(np.median(ratios))
    log.info(f"Scale Alignment calculated factor {scale_factor:.4f} from {valid_samples} samples.")
    
    return scale_factor

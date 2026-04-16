import numpy as np
import open3d as o3d
import logging
import config

logger = logging.getLogger("3D-Recon")

def validate_transform(T):
    """
    Sanity check for camera transforms to prevent 'teleportation'.
    Checks if translation or rotation exceeds physical limits.
    """
    # 1. Translation magnitude
    t_dist = np.linalg.norm(T[:3, 3])
    if t_dist > config.MAX_TRANSLATION_M:
        logger.warning(f"Transform rejected: Translation {t_dist:.2f}m exceeds limit ({config.MAX_TRANSLATION_M}m)")
        return False
        
    # 2. Rotation angle
    R = T[:3, :3]
    # Remove scale before calculating angle
    scale = np.power(np.linalg.det(R), 1/3)
    R_norm = R / scale
    trace = np.trace(R_norm)
    angle = np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
    if angle > config.MAX_ROTATION_DEG:
        logger.warning(f"Transform rejected: Rotation {angle:.1f}° exceeds limit ({config.MAX_ROTATION_DEG}°)")
        return False
        
    return True

def compute_information_matrix(source, target, transformation, threshold):
    """Compute the information matrix for Pose Graph edges."""
    return o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        source, target, threshold, transformation
    )

def register_colored_icp(source_pcd, target_pcd, init_trans):
    """
    Multi-scale Colored ICP for fine-grained alignment.
    Requires point clouds to have normals and colors.
    """
    voxel_radius = [0.05, 0.025, 0.01]
    max_iter = [50, 30, 20]
    current_transformation = init_trans
    
    for scale in range(3):
        iter = max_iter[scale]
        radius = voxel_radius[scale]
        
        source_down = source_pcd.voxel_down_sample(radius)
        target_down = target_pcd.voxel_down_sample(radius)
        
        source_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30))
        target_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30))
        
        result_icp = o3d.pipelines.registration.registration_colored_icp(
            source_down, target_down, radius, current_transformation,
            o3d.pipelines.registration.TransformationEstimationForColoredICP(),
            o3d.pipelines.registration.ICPConvergenceCriteria(relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=iter)
        )
        current_transformation = result_icp.transformation
        
    return current_transformation

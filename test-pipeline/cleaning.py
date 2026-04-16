"""
cleaning.py — Point cloud noise reduction.
"""

import open3d as o3d
import logging

import config

logger = logging.getLogger("3D-Recon")


def clean_point_cloud(pcd):
    """3-stage cleaning pipeline for merged point clouds."""
    if pcd.is_empty():
        logger.warning("Cannot clean empty point cloud")
        return pcd

    n_before = len(pcd.points)

    # Stage 1: Voxel downsample
    pcd = pcd.voxel_down_sample(voxel_size=config.FINAL_VOXEL_DS)

    # Stage 2: Statistical outlier removal (with guard)
    if len(pcd.points) > config.FINAL_STAT_NEIGHBORS + 5:
        try:
            cl, ind = pcd.remove_statistical_outlier(
                nb_neighbors=config.FINAL_STAT_NEIGHBORS,
                std_ratio=config.FINAL_STAT_RATIO
            )
            pcd = pcd.select_by_index(ind)
        except Exception as e:
            logger.warning(f"Statistical outlier removal failed: {e}")

    # Stage 3: Radius outlier removal (with guard)
    if len(pcd.points) > config.FINAL_RADIUS_POINTS + 5:
        try:
            cl, ind = pcd.remove_radius_outlier(
                nb_points=config.FINAL_RADIUS_POINTS,
                radius=config.FINAL_RADIUS
            )
            pcd = pcd.select_by_index(ind)
        except Exception as e:
            logger.warning(f"Radius outlier removal failed: {e}")

    n_after = len(pcd.points)
    logger.info(f"Cleaned: {n_before} → {n_after} points ({n_before - n_after} removed)")
    return pcd

import open3d as o3d
import numpy as np
from . import config

def clean_pcd(pcd):
    """
    Professional 2-pass cleaning system.
    1. Statistical outlier removal for sensor noise.
    2. Radius outlier removal for ghosting/floating points.
    """
    print(f"[Cleaning] Input Cloud: {len(pcd.points)} points")
    
    # Pass 1: Statistical
    cl, ind = pcd.remove_statistical_outlier(
        nb_neighbors=config.CLEAN_STATISTICAL_NB,
        std_ratio=config.CLEAN_STATISTICAL_STD
    )
    pcd_clean = pcd.select_by_index(ind)
    
    # Pass 2: Radius
    cl, ind = pcd_clean.remove_radius_outlier(
        nb_points=config.CLEAN_RADIUS_NB,
        radius=config.CLEAN_RADIUS_VAL
    )
    pcd_final = pcd_clean.select_by_index(ind)
    
    print(f"[Cleaning] Output Cloud: {len(pcd_final.points)} points")
    return pcd_final

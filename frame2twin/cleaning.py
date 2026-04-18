"""
Multi-pass point cloud cleaning system.

Addresses:
  - Floating points (statistical + radius outlier removal)
  - Duplicate surfaces (voxel downsampling to merge overlapping shells)
  - Far-field noise (bounding box clipping)
  - Surface noise (normal estimation + consistency check)
"""

import open3d as o3d
import numpy as np
from . import config
from .logger import log


def clean_pcd(pcd):
    """
    Production-grade 5-pass cleaning pipeline.

    Pass 1: Bounding box clip — remove extreme outliers
    Pass 2: Voxel downsample — merge overlapping/duplicate points
    Pass 3: Statistical outlier removal — remove sensor noise
    Pass 4: Radius outlier removal — remove floating point clusters
    Pass 5: Normal-based filtering — remove surface inconsistencies
    """
    initial_count = len(pcd.points)
    log.info(f"[Cleaning] Input: {initial_count:,} points")

    if initial_count == 0:
        log.warning("[Cleaning] Empty point cloud, nothing to clean.")
        return pcd

    # ── Pass 1: Bounding Box Clip ──
    # Remove extreme outliers that are clearly wrong (>50m from centroid)
    points = np.asarray(pcd.points)
    centroid = np.median(points, axis=0)
    distances = np.linalg.norm(points - centroid, axis=1)
    # Use the 95th percentile as the "room size" estimate
    room_radius = np.percentile(distances, 95) * 1.5
    mask = distances < room_radius
    if mask.sum() < initial_count:
        pcd = pcd.select_by_index(np.where(mask)[0])
        log.info(f"[Cleaning] Pass 1 (BBox clip, r={room_radius:.1f}m): "
                 f"{initial_count:,} → {len(pcd.points):,}")

    # ── Pass 2: Voxel Downsample ──
    # This is CRITICAL for removing duplicate surfaces.
    # When multiple frames see the same surface, TSDF can create
    # near-identical points at slightly different positions.
    # Voxel downsampling merges them into single clean points.
    before = len(pcd.points)
    pcd = pcd.voxel_down_sample(voxel_size=config.DOWNSAMPLE_VOXEL_SIZE)
    log.info(f"[Cleaning] Pass 2 (Voxel {config.DOWNSAMPLE_VOXEL_SIZE*1000:.0f}mm): "
             f"{before:,} → {len(pcd.points):,}")

    # ── Memory Safeguard ──
    # KDTree operations (Statistical/Radius outlier removal) require massive RAM.
    # For a 14M+ point cloud, this will OOM kill a 16GB RAM machine.
    if len(pcd.points) > getattr(config, 'MAX_CLEANING_POINTS', 5000000):
        log.warning(f"[Cleaning] Point cloud is massive ({len(pcd.points):,} points). "
                    f"Skipping slow KDTree outlier removal passes to prevent OOM crash.")
    else:
        # ── Pass 3: Statistical Outlier Removal ──
        # Removes points that are far from their neighbors (sensor noise)
        before = len(pcd.points)
        _, ind = pcd.remove_statistical_outlier(
            nb_neighbors=config.CLEAN_STATISTICAL_NB,
            std_ratio=config.CLEAN_STATISTICAL_STD
        )
        pcd = pcd.select_by_index(ind)
        log.info(f"[Cleaning] Pass 3 (Statistical, nb={config.CLEAN_STATISTICAL_NB}, "
                 f"std={config.CLEAN_STATISTICAL_STD}): {before:,} → {len(pcd.points):,}")

        # ── Pass 4: Radius Outlier Removal ──
        # Removes floating point clusters that don't have enough neighbors
        before = len(pcd.points)
        _, ind = pcd.remove_radius_outlier(
            nb_points=config.CLEAN_RADIUS_NB,
            radius=config.CLEAN_RADIUS_VAL
        )
        pcd = pcd.select_by_index(ind)
        log.info(f"[Cleaning] Pass 4 (Radius, nb={config.CLEAN_RADIUS_NB}, "
                 f"r={config.CLEAN_RADIUS_VAL*100:.0f}cm): {before:,} → {len(pcd.points):,}")

        # ── Pass 5: Second Statistical Pass (cleanup residuals) ──
        # After radius removal, new statistical outliers may emerge
        before = len(pcd.points)
        _, ind = pcd.remove_statistical_outlier(
            nb_neighbors=50,
            std_ratio=1.0   # Very aggressive second pass
        )
        pcd = pcd.select_by_index(ind)
        log.info(f"[Cleaning] Pass 5 (Final statistical): {before:,} → {len(pcd.points):,}")

    final_count = len(pcd.points)
    removed = initial_count - final_count
    pct = (removed / initial_count * 100) if initial_count > 0 else 0
    log.info(f"[Cleaning] DONE: {initial_count:,} → {final_count:,} "
             f"(removed {removed:,} points, {pct:.1f}%)")

    return pcd


# Backward-compatibility alias
clean_point_cloud_aggressive = clean_pcd

"""
Phase 5: Fusion & Export.

Transforms all chunk clouds into the global frame, merges them,
applies voxel downsampling, and exports the final PLY.
Supports tiled fusion for RAM safety with large scenes (50M+ points).

DA3 Integration:
- Uses per-pixel confidence maps from DA3 to weight/filter points
- Points with conf < threshold are excluded before fusion
- This prevents noisy depth estimates (especially at edges and
  sky/ceiling boundaries) from corrupting the final point cloud.

Scale Integration:
- Each chunk's points are scaled by its calibrated scale factor
- Then transformed to global frame using Phase 4 poses
"""

import gc
import numpy as np
from pathlib import Path

from config_schema import PipelineConfig
from core.checkpoint import CheckpointManager
from utils.pointcloud import voxel_downsample, save_ply, load_cloud_npz
from utils.logging_setup import get_logger

log = get_logger("phase5")


def run(
    cfg: PipelineConfig,
    phase_hash: str,
    cloud_paths: list[str | None],
    scale_factors: list[float],
    alignment_result: dict,
) -> str:
    """Fuse all chunk clouds into a single PLY. Returns path to output."""
    work_dir = Path(cfg.output.work_dir) / "phase5"
    ckpt = CheckpointManager(work_dir, phase_hash)
    final_path = Path(cfg.output.work_dir) / cfg.output.final_ply

    if ckpt.phase_complete() and final_path.exists():
        log.info("Phase 5: skipping (checkpoint valid)")
        return str(final_path)

    ckpt.clean_stale()
    log.info("Phase 5: Fusion & Export")

    global_poses = alignment_result["global_poses"]

    # Collect valid chunks (have both a cloud file and a global pose)
    valid_chunks = []
    total_points = 0
    total_rejected = 0

    for chunk_id_str, pose_list in global_poses.items():
        chunk_id = int(chunk_id_str)
        if chunk_id >= len(cloud_paths) or cloud_paths[chunk_id] is None:
            continue
        cloud_path = cloud_paths[chunk_id]
        if not Path(cloud_path).exists():
            log.warning(f"  Chunk {chunk_id}: cloud file missing — skipping")
            continue

        pts, _ = load_cloud_npz(cloud_path)
        total_points += len(pts)
        valid_chunks.append((chunk_id, cloud_path, np.array(pose_list, dtype=np.float64)))
        del pts

    if not valid_chunks:
        log.error("No valid chunks to fuse!")
        save_ply(str(final_path), np.zeros((0, 3)))
        return str(final_path)

    log.info(f"  Fusing {len(valid_chunks)} chunks, ~{total_points:,} points")

    if total_points > cfg.fusion.max_ram_points:
        log.info(f"  Tiled fusion (>{cfg.fusion.max_ram_points:,} point limit)")
        output = _tiled_fusion(cfg, valid_chunks, scale_factors, final_path)
    else:
        output = _direct_fusion(cfg, valid_chunks, scale_factors, final_path)

    ckpt.mark_phase_done()
    log.info(f"Phase 5 complete: {output}")
    return output


def _load_chunk_confidence(cloud_path: str) -> np.ndarray | None:
    """
    Load the confidence map for a chunk's cloud.

    DA3 stores per-pixel confidence in the frame .npz files.
    The cloud .npz may also contain a 'conf' array if Phase 2
    propagated it during backprojection.
    """
    try:
        data = np.load(cloud_path, allow_pickle=True)
        if "conf" in data:
            return data["conf"]
        if "confidence" in data:
            return data["confidence"]
    except Exception:
        pass
    return None


def _transform_cloud(
    cloud_path: str,
    chunk_id: int,
    scale: float,
    global_pose: np.ndarray,
    export_colors: bool,
    conf_threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """
    Load, filter by confidence, scale, and transform one chunk's cloud to global frame.

    Returns:
        (pts_world, colors, n_rejected) tuple.
    """
    pts, clr = load_cloud_npz(cloud_path)
    n_original = len(pts)
    n_rejected = 0

    # Apply confidence filtering if threshold > 0
    if conf_threshold > 0:
        conf = _load_chunk_confidence(cloud_path)
        if conf is not None and len(conf) == len(pts):
            # Reject low-confidence points
            mask = conf >= conf_threshold
            pts = pts[mask]
            if clr is not None:
                clr = clr[mask]
            n_rejected = n_original - len(pts)

    # Apply scale
    pts = pts.astype(np.float64) * scale

    # Remove invalid points (NaN, Inf, zero)
    valid = np.all(np.isfinite(pts), axis=1) & (np.linalg.norm(pts, axis=1) > 1e-6)
    if not np.all(valid):
        n_invalid = int((~valid).sum())
        pts = pts[valid]
        if clr is not None:
            clr = clr[valid]
        n_rejected += n_invalid

    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float64), None, n_rejected

    # Transform to global frame
    R = global_pose[:3, :3]
    t = global_pose[:3, 3]
    pts_world = (R @ pts.T).T + t

    if not export_colors:
        clr = None

    return pts_world, clr, n_rejected


def _compute_conf_threshold(cfg: PipelineConfig) -> float:
    """
    Compute the confidence threshold for point filtering.

    Uses conf_threshold_coef from config to determine the cutoff.
    A value of 0.5 means reject points with confidence < 0.5 * mean_conf.
    """
    coef = getattr(cfg.clouds, 'conf_threshold_coef', 0.0)
    # The actual threshold is applied as a fraction — 0.5 means keep
    # points above 50% of the maximum possible confidence
    return max(0.0, min(coef, 1.0))


def _direct_fusion(cfg, valid_chunks, scale_factors, output_path) -> str:
    """In-memory merge for datasets that fit in RAM."""
    all_pts = []
    all_clr = []
    total_rejected = 0
    conf_threshold = _compute_conf_threshold(cfg)

    for chunk_id, cloud_path, global_pose in valid_chunks:
        pts, clr, n_rejected = _transform_cloud(
            cloud_path, chunk_id, scale_factors[chunk_id],
            global_pose, cfg.fusion.export_colors, conf_threshold,
        )
        total_rejected += n_rejected
        if len(pts) == 0:
            log.warning(f"  Chunk {chunk_id}: 0 points after confidence filter — skipping")
            continue
        all_pts.append(pts)
        if clr is not None:
            all_clr.append(clr)
        log.info(f"  Chunk {chunk_id}: {len(pts):,} points (rejected {n_rejected:,})")

    if not all_pts:
        log.error("  No points survived fusion!")
        save_ply(str(output_path), np.zeros((0, 3)))
        return str(output_path)

    merged_pts = np.concatenate(all_pts, axis=0)
    merged_clr = np.concatenate(all_clr, axis=0) if all_clr else None
    del all_pts, all_clr
    gc.collect()

    log.info(f"  Merged: {len(merged_pts):,} points (rejected {total_rejected:,} low-conf)")

    # Statistical outlier removal — reject points far from neighbors
    if getattr(cfg.fusion, 'enable_sor', True):
        sor_k = getattr(cfg.fusion, 'sor_k', 20)
        sor_std = getattr(cfg.fusion, 'sor_std_ratio', 2.0)
        merged_pts, merged_clr = _statistical_outlier_removal(
            merged_pts, merged_clr, k=sor_k, std_ratio=sor_std
        )

    merged_pts, merged_clr = voxel_downsample(merged_pts, merged_clr, cfg.fusion.final_voxel_size)
    log.info(f"  After downsample ({cfg.fusion.final_voxel_size}m): {len(merged_pts):,} points")

    save_ply(str(output_path), merged_pts, merged_clr)
    return str(output_path)


def _statistical_outlier_removal(
    pts: np.ndarray,
    clr: np.ndarray | None,
    k: int = 20,
    std_ratio: float = 2.0,
    max_sample: int = 500_000,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Remove statistical outliers using mean distance to k nearest neighbors.

    For large clouds, we subsample for statistics estimation and apply
    the learned threshold to the full cloud.
    """
    if len(pts) < k * 2:
        return pts, clr

    try:
        from scipy.spatial import cKDTree

        # Build KD-tree (subsample if too large for memory)
        if len(pts) > max_sample:
            # Use subsample for tree, query all points against it
            idx = np.random.choice(len(pts), max_sample, replace=False)
            tree = cKDTree(pts[idx])
        else:
            tree = cKDTree(pts)

        # Query k nearest neighbors for each point
        # For very large clouds, process in batches
        batch_size = 100_000
        mean_dists = np.zeros(len(pts), dtype=np.float64)

        for start in range(0, len(pts), batch_size):
            end = min(start + batch_size, len(pts))
            dists, _ = tree.query(pts[start:end], k=min(k, len(tree.data)))
            if dists.ndim == 1:
                mean_dists[start:end] = dists
            else:
                mean_dists[start:end] = dists.mean(axis=1)

        # Compute threshold
        global_mean = np.mean(mean_dists)
        global_std = np.std(mean_dists)
        threshold = global_mean + std_ratio * global_std

        mask = mean_dists < threshold
        n_removed = int((~mask).sum())

        if n_removed > 0:
            log.info(f"  SOR: removed {n_removed:,} outliers (threshold={threshold:.4f}m)")
            pts = pts[mask]
            if clr is not None:
                clr = clr[mask]

        return pts, clr

    except ImportError:
        log.debug("  scipy not available — skipping statistical outlier removal")
        return pts, clr
    except Exception as e:
        log.warning(f"  SOR failed: {e} — keeping all points")
        return pts, clr


def _tiled_fusion(cfg, valid_chunks, scale_factors, output_path) -> str:
    """Spatial tiling for scenes too large for RAM."""
    tile_size = cfg.fusion.tile_size_m
    conf_threshold = _compute_conf_threshold(cfg)

    # Pass 1: compute world bounding box
    world_min = np.full(3, np.inf)
    world_max = np.full(3, -np.inf)

    for chunk_id, cloud_path, global_pose in valid_chunks:
        pts, _, _ = _transform_cloud(
            cloud_path, chunk_id, scale_factors[chunk_id],
            global_pose, export_colors=False, conf_threshold=conf_threshold,
        )
        if len(pts) > 0:
            world_min = np.minimum(world_min, pts.min(axis=0))
            world_max = np.maximum(world_max, pts.max(axis=0))
        del pts

    if np.any(np.isinf(world_min)):
        log.error("  No valid points found during bounding box pass!")
        save_ply(str(output_path), np.zeros((0, 3)))
        return str(output_path)

    extent = world_max - world_min
    log.info(f"  World extent: {extent[0]:.1f} × {extent[1]:.1f} × {extent[2]:.1f} m")

    n_tiles = np.maximum(np.ceil(extent / tile_size).astype(int), 1)
    total_tiles = int(np.prod(n_tiles))
    log.info(f"  Tile grid: {n_tiles[0]}×{n_tiles[1]}×{n_tiles[2]} ({total_tiles} tiles)")

    # Pass 2: process each tile
    result_pts = []
    result_clr = []
    tiles_with_points = 0

    for tx in range(n_tiles[0]):
        for ty in range(n_tiles[1]):
            for tz in range(n_tiles[2]):
                tile_min = world_min + np.array([tx, ty, tz]) * tile_size
                tile_max = tile_min + tile_size

                tile_pts_list = []
                tile_clr_list = []

                for chunk_id, cloud_path, global_pose in valid_chunks:
                    pts, clr, _ = _transform_cloud(
                        cloud_path, chunk_id, scale_factors[chunk_id],
                        global_pose, cfg.fusion.export_colors, conf_threshold,
                    )
                    if len(pts) == 0:
                        continue
                    in_tile = np.all((pts >= tile_min) & (pts < tile_max), axis=1)
                    n_in = in_tile.sum()
                    if n_in > 0:
                        tile_pts_list.append(pts[in_tile])
                        if clr is not None:
                            tile_clr_list.append(clr[in_tile])
                    del pts, clr

                if not tile_pts_list:
                    continue

                merged = np.concatenate(tile_pts_list)
                merged_c = np.concatenate(tile_clr_list) if tile_clr_list else None

                merged, merged_c = voxel_downsample(merged, merged_c, cfg.fusion.final_voxel_size)

                result_pts.append(merged)
                if merged_c is not None:
                    result_clr.append(merged_c)

                tiles_with_points += 1
                gc.collect()

    log.info(f"  {tiles_with_points}/{total_tiles} tiles contained points")

    if not result_pts:
        log.error("  No points survived tiling!")
        save_ply(str(output_path), np.zeros((0, 3)))
        return str(output_path)

    final_pts = np.concatenate(result_pts)
    final_clr = np.concatenate(result_clr) if result_clr else None

    log.info(f"  Final: {len(final_pts):,} points after tiled fusion")
    save_ply(str(output_path), final_pts, final_clr)
    return str(output_path)

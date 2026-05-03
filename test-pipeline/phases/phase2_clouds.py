"""
Phase 2: Point Cloud Building.

Back-projects depth maps using intrinsics + chunk-internal poses into
per-chunk merged point clouds. Applies confidence filtering, flying
pixel removal, and subsampling.

DA3 Integration Notes:
- Uses per-frame extrinsics from Phase 1 .npz files (more reliable than
  chunk_poses.npy indexing when frames were skipped)
- Saves per-point confidence into cloud.npz for Phase 5's confidence
  filtering during fusion
- Handles both 3×4 and 4×4 extrinsics formats from DA3
"""

import numpy as np
from pathlib import Path

from config_schema import PipelineConfig
from core.checkpoint import CheckpointManager
from core.chunk_planner import Chunk
from utils.pointcloud import backproject_depth, subsample_cloud
from utils.flying_pixels import detect_flying_pixels
from utils.logging_setup import get_logger

log = get_logger("phase2")


def run(
    cfg: PipelineConfig,
    phase_hash: str,
    chunks: list[Chunk],
) -> list[str]:
    """
    Run Phase 2: build per-chunk point clouds from depth maps.

    Returns:
        List of chunk cloud file paths (or None for dead chunks).
    """
    work_dir = Path(cfg.output.work_dir) / "phase2"
    depth_dir = Path(cfg.output.work_dir) / "phase1"
    ckpt = CheckpointManager(work_dir, phase_hash)

    if ckpt.phase_complete():
        log.info("Phase 2: skipping (checkpoint valid)")
        return _collect_cloud_paths(work_dir, chunks)

    ckpt.clean_stale()
    log.info(f"Phase 2: Point Cloud Building — {len(chunks)} chunks (CS = Confidence Score)")

    cloud_paths = []

    for chunk in chunks:
        chunk_name = f"chunk_{chunk.chunk_id:03d}"

        if ckpt.unit_complete(chunk_name):
            path = work_dir / chunk_name / "cloud.npz"
            cloud_paths.append(str(path) if path.exists() else None)
            continue

        cloud_path = _build_chunk_cloud(cfg, chunk, chunk_name, depth_dir, work_dir)
        cloud_paths.append(cloud_path)

        if cloud_path is not None:
            ckpt.mark_unit_done(chunk_name)

    ckpt.mark_phase_done()
    log.info(f"Phase 2 complete: {sum(1 for p in cloud_paths if p)} valid clouds")
    return cloud_paths


def _build_chunk_cloud(
    cfg: PipelineConfig,
    chunk: Chunk,
    chunk_name: str,
    depth_dir: Path,
    work_dir: Path,
) -> str | None:
    """Build one chunk's merged point cloud. Returns output path or None."""
    chunk_depth_dir = depth_dir / chunk_name

    # Load chunk-level poses as fallback
    poses_path = chunk_depth_dir / "chunk_poses.npy"
    chunk_poses = None
    if poses_path.exists():
        chunk_poses = np.load(poses_path)  # [S, 4, 4]

    all_points = []
    all_colors = []
    all_conf = []
    frames_used = 0
    frames_skipped = 0

    for local_idx, global_idx in enumerate(chunk.frame_indices):
        frame_path = chunk_depth_dir / f"frame_{global_idx:04d}.npz"
        if not frame_path.exists():
            frames_skipped += 1
            continue

        data = np.load(frame_path, allow_pickle=True)
        depth = data["depth"]
        conf = data.get("conf", data.get("confidence", np.ones_like(depth)))
        K = data["intrinsics"]
        image = data.get("image", None)

        # Get pose — prefer per-frame extrinsics (from DA3 ray_pose)
        # over chunk_poses array (which may have indexing issues)
        c2w = _get_frame_pose(data, chunk_poses, local_idx, global_idx)
        if c2w is None:
            frames_skipped += 1
            continue

        # Validate intrinsics
        if K.shape != (3, 3) or K[0, 0] == 0 or K[1, 1] == 0:
            log.warning(f"    Frame {global_idx}: invalid intrinsics — skipping")
            frames_skipped += 1
            continue

        # Compute confidence threshold
        valid_conf = conf[conf > 0]
        if len(valid_conf) == 0:
            frames_skipped += 1
            continue
        conf_thr = float(np.mean(valid_conf)) * cfg.clouds.conf_threshold_coef

        # Flying pixel mask
        fp_mask = detect_flying_pixels(
            depth,
            gradient_mult=cfg.clouds.flying_pixel_gradient_mult,
            erosion_px=cfg.clouds.depth_edge_erosion_px,
        )

        # Apply flying pixel mask to confidence
        conf_masked = conf.copy()
        conf_masked[~fp_mask] = 0.0

        # Back-project
        result = backproject_depth(
            depth, K, c2w,
            conf=conf_masked,
            colors=image,
            min_depth=cfg.clouds.min_depth,
            max_depth=cfg.clouds.max_depth,
            conf_threshold=conf_thr,
        )

        pts = result["points"]
        clr = result["colors"]

        if len(pts) == 0:
            frames_skipped += 1
            continue

        # Extract per-point confidence for later use in fusion
        mask = result["mask"]
        pt_conf = conf_masked[mask]

        # Subsample per frame
        if len(pts) > cfg.clouds.max_points_per_frame:
            pts, clr, pt_conf = _subsample_with_conf(
                pts, clr, pt_conf, max_points=cfg.clouds.max_points_per_frame
            )

        all_points.append(pts)
        if clr is not None:
            all_colors.append(clr)
        all_conf.append(pt_conf)
        frames_used += 1

    if frames_used == 0:
        log.warning(f"  {chunk_name}: zero valid frames — dead chunk")
        return None

    # Merge
    merged_pts = np.concatenate(all_points, axis=0)
    merged_clr = np.concatenate(all_colors, axis=0) if all_colors else None
    merged_conf = np.concatenate(all_conf, axis=0)

    # Save
    out_dir = work_dir / chunk_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cloud.npz"

    save_dict = {
        "points": merged_pts.astype(np.float32),
        "conf": merged_conf.astype(np.float32),
    }
    if merged_clr is not None:
        save_dict["colors"] = merged_clr.astype(np.uint8)

    np.savez_compressed(out_path, **save_dict)

    log.info(
        f"  {chunk_name}: {frames_used}/{len(chunk.frame_indices)} frames, "
        f"{len(merged_pts):,} points "
        f"(skipped {frames_skipped}, CS: [{merged_conf.min():.2f}, {merged_conf.max():.2f}])"
    )
    return str(out_path)


def _get_frame_pose(
    frame_data: np.lib.npyio.NpzFile,
    chunk_poses: np.ndarray | None,
    local_idx: int,
    global_idx: int,
) -> np.ndarray | None:
    """
    Get the camera-to-world pose for a frame.

    Priority:
    1. Per-frame extrinsics from .npz (saved by Phase 1 with DA3 ray_pose)
    2. Chunk-level poses array (legacy path)

    Handles both 3×4 and 4×4 extrinsic formats.
    """
    # Try per-frame extrinsics first (more reliable)
    if "extrinsics" in frame_data:
        E = frame_data["extrinsics"]
        if E.shape == (4, 4):
            if not np.all(np.isfinite(E)):
                log.warning(f"    Frame {global_idx}: NaN in per-frame extrinsics")
                return None
            return E.astype(np.float64)
        elif E.shape == (3, 4):
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :] = E
            if not np.all(np.isfinite(c2w)):
                return None
            return c2w

    # Fallback to chunk poses
    if chunk_poses is not None and local_idx < len(chunk_poses):
        c2w = chunk_poses[local_idx].astype(np.float64)
        if np.all(np.isfinite(c2w)):
            return c2w

    log.warning(f"    Frame {global_idx}: no valid pose available")
    return None


def _subsample_with_conf(
    points: np.ndarray,
    colors: np.ndarray | None,
    conf: np.ndarray,
    max_points: int = 50_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Random subsample preserving point-confidence association."""
    if len(points) <= max_points:
        return points, colors, conf

    rng = np.random.RandomState(seed)
    idx = rng.choice(len(points), max_points, replace=False)
    return (
        points[idx],
        colors[idx] if colors is not None else None,
        conf[idx],
    )


def _collect_cloud_paths(work_dir: Path, chunks: list[Chunk]) -> list[str]:
    """Collect existing cloud paths for skipped phase."""
    paths = []
    for chunk in chunks:
        p = work_dir / f"chunk_{chunk.chunk_id:03d}" / "cloud.npz"
        paths.append(str(p) if p.exists() else None)
    return paths

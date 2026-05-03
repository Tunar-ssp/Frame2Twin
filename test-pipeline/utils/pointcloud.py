"""
Point cloud utilities: back-projection, filtering, I/O.
"""

import numpy as np
from pathlib import Path
from typing import Optional

from utils.logging_setup import get_logger

log = get_logger("pointcloud")


def backproject_depth(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    c2w: np.ndarray,
    conf: Optional[np.ndarray] = None,
    colors: Optional[np.ndarray] = None,
    min_depth: float = 0.01,
    max_depth: float = 10.0,
    conf_threshold: float = 0.0,
) -> dict:
    """
    Back-project a depth map to world-space 3D points.

    Args:
        depth: [H, W] metric depth.
        intrinsics: [3, 3] camera matrix K.
        c2w: [4, 4] camera-to-world transform.
        conf: [H, W] confidence map (optional).
        colors: [H, W, 3] uint8 RGB (optional).
        min_depth: reject closer than this (meters).
        max_depth: reject farther than this (meters).
        conf_threshold: reject below this confidence.

    Returns:
        dict with keys: points [N,3], colors [N,3] or None, mask [H,W] bool
    """
    H, W = depth.shape
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])

    if fx == 0 or fy == 0:
        log.warning("Zero focal length in intrinsics — skipping frame")
        return {"points": np.zeros((0, 3), dtype=np.float64), "colors": None, "mask": np.zeros((H, W), dtype=bool)}

    # Pixel grid
    u, v = np.meshgrid(np.arange(W, dtype=np.float32),
                       np.arange(H, dtype=np.float32))

    # Validity mask
    mask = (depth > min_depth) & (depth < max_depth) & np.isfinite(depth)
    if conf is not None:
        mask &= (conf > conf_threshold) & np.isfinite(conf)

    # Back-project valid pixels only (saves memory vs full-image computation)
    z = depth[mask]
    u_valid = u[mask]
    v_valid = v[mask]

    x = (u_valid - cx) * z / fx
    y = (v_valid - cy) * z / fy

    pts_cam = np.stack([x, y, z], axis=-1)  # [N, 3]

    if len(pts_cam) == 0:
        return {"points": np.zeros((0, 3), dtype=np.float64), "colors": None, "mask": mask}

    # Transform to world
    R = c2w[:3, :3].astype(np.float64)
    t = c2w[:3, 3].astype(np.float64)
    pts_world = (R @ pts_cam.astype(np.float64).T).T + t

    clr = colors[mask] if colors is not None else None

    return {"points": pts_world, "colors": clr, "mask": mask}


def subsample_cloud(
    points: np.ndarray,
    colors: Optional[np.ndarray] = None,
    max_points: int = 50_000,
    seed: int = 42,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Random subsample if point count exceeds max_points."""
    if len(points) <= max_points:
        return points, colors

    rng = np.random.RandomState(seed)
    idx = rng.choice(len(points), max_points, replace=False)
    return points[idx], colors[idx] if colors is not None else None


def voxel_downsample(
    points: np.ndarray,
    colors: Optional[np.ndarray] = None,
    voxel_size: float = 0.02,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Voxel grid downsampling.
    Keeps centroid per voxel cell. Color is averaged.
    """
    if len(points) == 0 or voxel_size <= 0:
        return points, colors

    # Quantize to voxel grid
    coords = np.floor(points / voxel_size).astype(np.int64)

    # Build unique key per voxel via structured array
    dtype = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
    structured = np.zeros(len(coords), dtype=dtype)
    structured["x"] = coords[:, 0]
    structured["y"] = coords[:, 1]
    structured["z"] = coords[:, 2]

    _, inverse, counts = np.unique(structured, return_inverse=True, return_counts=True)

    n_voxels = len(counts)
    centroids = np.zeros((n_voxels, 3), dtype=np.float64)
    np.add.at(centroids, inverse, points.astype(np.float64))
    centroids /= counts[:, None]

    clr_out = None
    if colors is not None:
        clr_agg = np.zeros((n_voxels, 3), dtype=np.float64)
        np.add.at(clr_agg, inverse, colors.astype(np.float64))
        clr_out = np.clip(clr_agg / counts[:, None], 0, 255).astype(np.uint8)

    return centroids, clr_out


def save_ply(
    path: str,
    points: np.ndarray,
    colors: Optional[np.ndarray] = None,
):
    """
    Write a PLY file in binary little-endian format.
    Uses vectorized numpy I/O — ~100× faster than per-point struct.pack loops.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    n = len(points)
    has_color = colors is not None and len(colors) == n

    # Build header
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_color:
        header_lines += [
            "property uchar red",
            "property uchar green",
            "property uchar blue",
        ]
    header_lines.append("end_header")
    header = "\n".join(header_lines) + "\n"

    with open(p, "wb") as f:
        f.write(header.encode("ascii"))

        if n == 0:
            pass
        elif has_color:
            # Interleave xyz (float32) + rgb (uint8) per vertex
            # Build a structured array for single-pass write
            pts_f32 = points.astype(np.float32)
            clr_u8 = colors.astype(np.uint8)
            vertex_dtype = np.dtype([
                ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                ('r', 'u1'), ('g', 'u1'), ('b', 'u1'),
            ])
            vertices = np.zeros(n, dtype=vertex_dtype)
            vertices['x'] = pts_f32[:, 0]
            vertices['y'] = pts_f32[:, 1]
            vertices['z'] = pts_f32[:, 2]
            vertices['r'] = clr_u8[:, 0]
            vertices['g'] = clr_u8[:, 1]
            vertices['b'] = clr_u8[:, 2]
            f.write(vertices.tobytes())
        else:
            pts_f32 = np.ascontiguousarray(points.astype(np.float32))
            f.write(pts_f32.tobytes())

    size_mb = p.stat().st_size / (1024 * 1024)
    log.info(f"Saved PLY: {p.name} ({n:,} points, {size_mb:.1f}MB)")


def load_cloud_npz(path: str) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Load a chunk cloud .npz file. Returns (points, colors_or_None)."""
    data = np.load(path)
    points = data["points"]
    colors = data["colors"] if "colors" in data else None
    return points, colors

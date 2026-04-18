"""
COLMAP Structure-from-Motion via HLOC.

Drives the HLOC pipeline (SuperPoint + LightGlue + COLMAP mapper) to produce
globally-consistent, bundle-adjusted camera poses and auto-calibrated intrinsics.

v6 Changes:
    - All imports at module top level with proper guards.
    - Removed dead CLI driver (_run_colmap).
    - Per-step timing instrumentation.
    - Configurable retrieval match count.
"""

import os
import sys
import shutil
import time
import numpy as np
from pathlib import Path

from . import config
from .logger import log

# ── HLOC / pycolmap imports (optional, guarded) ──
try:
    from hloc import extract_features, match_features, reconstruction, pairs_from_retrieval
    import pycolmap
    _HLOC_AVAILABLE = True
except ImportError:
    _HLOC_AVAILABLE = False

# Ensure third_party is in sys.path for SuperGluePretrainedNetwork
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_THIRD_PARTY_DIR = os.path.join(_BASE_DIR, "third_party")
if _THIRD_PARTY_DIR not in sys.path:
    sys.path.insert(0, _THIRD_PARTY_DIR)


# ======================================================================
#  HLOC SfM Pipeline
# ======================================================================

def run_colmap_sfm(image_dir, workspace_dir, max_image_dim=None, image_list_path=None):
    """
    Run the full SfM pipeline using HLOC (SuperPoint + LightGlue + COLMAP).

    Steps:
        1. Feature extraction (SuperPoint)
        2. Image pair retrieval (NetVLAD) + Feature matching (LightGlue)
        3. Incremental mapping (COLMAP)
        4. Model export to TXT

    Args:
        image_dir:       Path to directory containing input images.
        workspace_dir:   Path to COLMAP workspace (will be created).
        max_image_dim:   Max image dimension for feature extraction (unused, kept for API compat).
        image_list_path: Optional path to a text file listing image filenames.

    Returns:
        str: Path to the exported model_txt directory.
    """
    if not _HLOC_AVAILABLE:
        raise RuntimeError(
            "HLOC is not installed. Install with:\n"
            "  pip install git+https://github.com/cvg/Hierarchical-Localization.git"
        )

    os.makedirs(workspace_dir, exist_ok=True)
    images = Path(image_dir)
    outputs = Path(workspace_dir)
    sfm_pairs = outputs / "pairs-retrieval.txt"
    sfm_dir = outputs / "sparse"

    # Clean previous sparse dir to avoid reusing broken models
    if sfm_dir.exists():
        log.info("[COLMAP] Removing stale sparse directory...")
        shutil.rmtree(sfm_dir)
    os.makedirs(sfm_dir, exist_ok=True)

    # Count and validate images
    exts = ('.jpg', '.jpeg', '.png')
    image_files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(exts)])
    num_images = len(image_files)
    log.info(f"[COLMAP] Found {num_images} images in {image_dir}")

    if num_images < 3:
        raise ValueError(f"Need at least 3 images for SfM, found {num_images}")

    # ── Step 1: Feature Extraction (SuperPoint) ──────────────────────
    log.info("═" * 60)
    log.info("  Step 1/4: Feature Extraction (SuperPoint)")
    log.info("═" * 60)

    t0 = time.perf_counter()
    feature_conf = extract_features.confs[config.HLOC_FEATURE_CONF]
    feature_path = extract_features.main(
        feature_conf, images,
        image_list=image_list_path,
        feature_path=outputs / "features.h5"
    )
    elapsed = time.perf_counter() - t0
    log.info(f"[Step 1] Feature extraction complete ({elapsed:.1f}s)")

    # ── Step 2: Pair Generation (NetVLAD) + Matching (LightGlue) ─────
    log.info("═" * 60)
    log.info("  Step 2/4: Image Retrieval + Feature Matching")
    log.info("═" * 60)

    t0 = time.perf_counter()
    num_retrieval = config.HLOC_NUM_RETRIEVAL_MATCHES

    log.info(f"[Step 2] Extracting global features (NetVLAD) for retrieval...")
    retrieval_conf = extract_features.confs["netvlad"]
    global_feature_path = outputs / "global_features.h5"
    extract_features.main(
        retrieval_conf, images,
        image_list=image_list_path,
        feature_path=global_feature_path
    )

    log.info(f"[Step 2] Finding top {num_retrieval} image pairs per frame...")
    pairs_from_retrieval.main(global_feature_path, sfm_pairs, num_matched=num_retrieval)

    # Count pairs for logging
    if sfm_pairs.exists():
        with open(sfm_pairs, "r") as f:
            pair_count = sum(1 for _ in f)
        log.info(f"[Step 2] Generated {pair_count:,} image pairs (vs {num_images * (num_images - 1) // 2:,} exhaustive)")

    log.info(f"[Step 2] Matching with LightGlue...")
    matcher_conf = match_features.confs[config.HLOC_MATCHER_CONF]
    match_path = match_features.main(
        matcher_conf, sfm_pairs,
        features=feature_path,
        matches=outputs / "matches.h5"
    )
    elapsed = time.perf_counter() - t0
    log.info(f"[Step 2] Pair generation + matching complete ({elapsed:.1f}s)")

    # ── Step 3: Incremental Mapping (COLMAP) ─────────────────────────
    log.info("═" * 60)
    log.info("  Step 3/4: Incremental Mapping (Bundle Adjustment)")
    log.info("═" * 60)

    t0 = time.perf_counter()
    image_options = {
        "camera_model": "PINHOLE",
        "default_focal_length_factor": 0.8,
    }

    mapper_options = {}

    model = reconstruction.main(
        sfm_dir, images, sfm_pairs, feature_path, match_path,
        image_options=image_options,
        mapper_options=mapper_options,
    )

    if model is None:
        raise RuntimeError(
            "COLMAP mapper produced no models. "
            "This usually means images don't have enough visual overlap. "
            "Try: (1) adding more images, (2) increasing HLOC_NUM_RETRIEVAL_MATCHES, "
            "or (3) checking image quality."
        )

    elapsed = time.perf_counter() - t0
    log.info(f"[Step 3] Mapping complete: {len(model.images)} images registered ({elapsed:.1f}s)")

    # ── Step 4: Export to TXT ────────────────────────────────────────
    log.info("═" * 60)
    log.info("  Step 4/4: Exporting Model")
    log.info("═" * 60)

    txt_dir = os.path.join(workspace_dir, "model_txt")
    os.makedirs(txt_dir, exist_ok=True)

    model.write_text(txt_dir)
    log.info(f"[Step 4] SfM model exported to {txt_dir}")

    return txt_dir


# ======================================================================
#  COLMAP Model Parser
# ======================================================================

def parse_colmap_cameras(cameras_txt_path):
    """
    Parse cameras.txt to extract intrinsics.

    Returns:
        dict: { camera_id: { 'model': str, 'width': int, 'height': int,
                              'fx': float, 'fy': float, 'cx': float, 'cy': float } }
    """
    cameras = {}
    if not os.path.exists(cameras_txt_path):
        log.error(f"[COLMAP] cameras.txt not found: {cameras_txt_path}")
        return cameras

    with open(cameras_txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue

            try:
                cam_id = int(parts[0])
                model = parts[1]
                width = int(parts[2])
                height = int(parts[3])
                params = [float(p) for p in parts[4:]]
            except (ValueError, IndexError) as e:
                log.warning(f"[COLMAP] Skipping malformed camera line: {e}")
                continue

            # Parse based on camera model
            if model == "SIMPLE_PINHOLE":
                cameras[cam_id] = {
                    'model': model, 'width': width, 'height': height,
                    'fx': params[0], 'fy': params[0],
                    'cx': params[1], 'cy': params[2]
                }
            elif model == "PINHOLE":
                cameras[cam_id] = {
                    'model': model, 'width': width, 'height': height,
                    'fx': params[0], 'fy': params[1],
                    'cx': params[2], 'cy': params[3]
                }
            elif model in ("SIMPLE_RADIAL", "RADIAL"):
                cameras[cam_id] = {
                    'model': model, 'width': width, 'height': height,
                    'fx': params[0], 'fy': params[0],
                    'cx': params[1], 'cy': params[2]
                }
            elif model == "OPENCV":
                cameras[cam_id] = {
                    'model': model, 'width': width, 'height': height,
                    'fx': params[0], 'fy': params[1],
                    'cx': params[2], 'cy': params[3]
                }
            else:
                cameras[cam_id] = {
                    'model': model, 'width': width, 'height': height,
                    'fx': params[0], 'fy': params[0] if len(params) < 2 else params[1],
                    'cx': width / 2.0, 'cy': height / 2.0
                }
                log.warning(f"[COLMAP] Unknown camera model '{model}', guessing intrinsics")

    log.info(f"[COLMAP] Parsed {len(cameras)} camera(s)")
    return cameras


def parse_colmap_images(images_txt_path):
    """
    Parse images.txt to extract camera poses.

    COLMAP stores poses as world-to-camera (qw, qx, qy, qz, tx, ty, tz).
    We convert to camera-to-world 4×4 matrices for our pipeline.

    Returns:
        images: dict { image_name: { 'pose_c2w': np.array(4,4), 'camera_id': int } }
        id_to_name: dict { image_id (int): image_name (str) }
    """
    images = {}
    id_to_name = {}

    if not os.path.exists(images_txt_path):
        log.error(f"[COLMAP] images.txt not found: {images_txt_path}")
        return images, id_to_name

    with open(images_txt_path, "r") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue

        # Image line: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
        parts = line.split()
        if len(parts) < 10:
            continue

        try:
            image_id = int(parts[0])
            qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
            camera_id = int(parts[8])
            image_name = parts[9]
        except (ValueError, IndexError):
            continue

        # Skip the 2D point observation line (next line)
        if i < len(lines):
            i += 1

        # Convert quaternion to rotation matrix
        R_w2c = _quat_to_rotmat(qw, qx, qy, qz)
        t_w2c = np.array([tx, ty, tz])

        # Build world-to-camera 4×4
        T_w2c = np.eye(4)
        T_w2c[:3, :3] = R_w2c
        T_w2c[:3, 3] = t_w2c

        # Invert to get camera-to-world
        T_c2w = np.linalg.inv(T_w2c)

        images[image_name] = {
            'pose_c2w': T_c2w,
            'camera_id': camera_id,
        }
        id_to_name[image_id] = image_name

    log.info(f"[COLMAP] Parsed {len(images)} registered images")
    return images, id_to_name


def parse_colmap_points3d(points3D_txt_path):
    """Parse points3D.txt to get triangulated sparse 3D points."""
    points = {}
    if not os.path.exists(points3D_txt_path):
        log.warning(f"[COLMAP] points3D.txt not found: {points3D_txt_path}")
        return points

    with open(points3D_txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) < 8:
                continue

            try:
                point_id = int(parts[0])
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                track = []
                for j in range(8, len(parts), 2):
                    if j + 1 < len(parts):
                        track.append((int(parts[j]), int(parts[j + 1])))

                points[point_id] = {
                    'xyz': np.array([x, y, z]),
                    'track': track,
                }
            except (ValueError, IndexError):
                continue

    log.info(f"[COLMAP] Parsed {len(points):,} sparse 3D points")
    return points


def parse_colmap_model(model_dir):
    """
    Parse a full COLMAP TXT model and return poses + intrinsics + points.

    Returns:
        poses:         dict { image_name: np.array(4,4) camera-to-world }
        intrinsics:    dict with 'fx', 'fy', 'cx', 'cy', 'width', 'height'
        sparse_points: dict { point_id: {'xyz': np.array(3), 'track': [...]} }
        id_to_name:    dict mapping image_id to filename
    """
    cameras_path = os.path.join(model_dir, "cameras.txt")
    images_path = os.path.join(model_dir, "images.txt")
    points_path = os.path.join(model_dir, "points3D.txt")

    if not os.path.exists(cameras_path) or not os.path.exists(images_path):
        raise FileNotFoundError(f"COLMAP model files not found in {model_dir}")

    cameras = parse_colmap_cameras(cameras_path)
    images, id_to_name = parse_colmap_images(images_path)
    sparse_points = parse_colmap_points3d(points_path)

    # Extract poses
    poses = {}
    for img_name, img_data in images.items():
        poses[img_name] = img_data['pose_c2w']

    # Use the first camera's intrinsics (single camera mode)
    if cameras:
        cam = list(cameras.values())[0]
        intrinsics = {
            'fx': cam['fx'], 'fy': cam['fy'],
            'cx': cam['cx'], 'cy': cam['cy'],
            'width': cam['width'], 'height': cam['height'],
        }
    else:
        raise ValueError("No cameras found in COLMAP model")

    log.info(f"[COLMAP] Model summary: {len(poses)} images, "
             f"{len(cameras)} camera(s), {len(sparse_points):,} 3D points")

    return poses, intrinsics, sparse_points, id_to_name


# ======================================================================
#  Math Utilities
# ======================================================================

def _quat_to_rotmat(qw, qx, qy, qz):
    """Convert quaternion (w, x, y, z) to 3×3 rotation matrix."""
    n = np.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
    if n < 1e-10:
        return np.eye(3)
    qw, qx, qy, qz = qw/n, qx/n, qy/n, qz/n

    R = np.array([
        [1 - 2*(qy*qy + qz*qz),     2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [    2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz),     2*(qy*qz - qx*qw)],
        [    2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
    ])
    return R

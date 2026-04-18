"""
COLMAP Structure-from-Motion wrapper.

Drives COLMAP via CLI subprocess to produce globally-consistent,
bundle-adjusted camera poses and auto-calibrated intrinsics.

This replaces the sequential SIFT+PnP tracker which drifts badly
over large image sequences.
"""

import os
import subprocess
import shutil
import numpy as np
import re
from . import config
from .logger import log


# ======================================================================
#  COLMAP CLI Driver
# ======================================================================

def _run_colmap(command, args, log_prefix="COLMAP"):
    """Run a COLMAP CLI command and stream output."""
    cmd = ["colmap", command] + args
    log.info(f"[{log_prefix}] Running: {' '.join(cmd)}")

    try:
        # Using a pipe to stream output instead of capture_output (which buffers everything in RAM)
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        
        last_lines = []
        for line in process.stdout:
            # Only store the last 50 lines for error reporting to save RAM
            last_lines.append(line.strip())
            if len(last_lines) > 50:
                last_lines.pop(0)
            
            # Print important progress lines
            if any(k in line for k in ["Matching", "Extraction", "Mapping", "Registered"]):
                log.info(f"[{log_prefix}] {line.strip()}")

        process.wait(timeout=7200)
        
        if process.returncode != 0:
            error_log = "\n".join(last_lines)
            raise RuntimeError(f"COLMAP {command} failed (code {process.returncode}). Last log:\n{error_log}")
            
    except subprocess.TimeoutExpired:
        process.kill()
        raise RuntimeError(f"COLMAP {command} timed out after 2 hours")
    except Exception as e:
        if 'process' in locals():
            process.kill()
        raise RuntimeError(f"COLMAP {command} error: {e}")


def run_colmap_sfm(image_dir, workspace_dir, max_image_dim=None, image_list_path=None):
    """
    Run the full COLMAP SfM pipeline on a directory of images.

    Steps:
        1. Feature Extraction (SIFT)
        2. Feature Matching (exhaustive or sequential)
        3. Incremental Mapping (bundle adjustment)
        4. Model export to TXT

    Args:
        image_dir:     Path to directory containing input images.
        workspace_dir: Path for COLMAP workspace (database, models, etc.)
        max_image_dim: Max image dimension for feature extraction.

    Returns:
        Path to the exported model directory (contains cameras.txt, images.txt, points3D.txt)
    """
    if max_image_dim is None:
        max_image_dim = config.COLMAP_MAX_IMAGE_DIM

    os.makedirs(workspace_dir, exist_ok=True)
    db_path = os.path.join(workspace_dir, "database.db")
    sparse_dir = os.path.join(workspace_dir, "sparse")
    os.makedirs(sparse_dir, exist_ok=True)

    # Count images to decide matcher type
    exts = ('.jpg', '.jpeg', '.png')
    image_files = [f for f in os.listdir(image_dir)
                   if f.lower().endswith(exts)]
    num_images = len(image_files)
    log.info(f"[COLMAP] Found {num_images} images in {image_dir}")

    if num_images < 3:
        raise ValueError(f"Need at least 3 images for SfM, found {num_images}")

    # ---- Step 1: Feature Extraction ----
    log.info("[COLMAP] ══════ Step 1/4: Feature Extraction ══════")
    fe_args = [
        "--database_path", db_path,
        "--image_path", image_dir,
        "--ImageReader.single_camera", "1",
        "--ImageReader.camera_model", "PINHOLE",  
        "--ImageReader.default_focal_length_factor", "0.8", # Force sane prior (~64 deg FOV)
        "--SiftExtraction.max_image_size", str(max_image_dim),
        "--SiftExtraction.max_num_features", "8192",
        "--SiftExtraction.estimate_affine_shape", "1", # More robust features
        "--SiftExtraction.domain_size_pooling", "1",
    ]
    if image_list_path is not None:
        fe_args += ["--image_list_path", image_list_path]
        
    if config.COLMAP_USE_GPU:
        fe_args += ["--SiftExtraction.use_gpu", "1"]
    
    _run_colmap("feature_extractor", fe_args, "COLMAP-FE")

    # ---- Step 2: Feature Matching ----
    # For sequential drone/video footage, sequential_matcher is O(n) vs O(n²)
    if config.COLMAP_MATCHER == "auto":
        # Auto-detect: use sequential for >50 images, exhaustive for small sets
        matcher = "sequential_matcher" if num_images > 50 else "exhaustive_matcher"
    else:
        matcher = config.COLMAP_MATCHER

    log.info(f"[COLMAP] ══════ Step 2/4: {matcher} ({num_images} images) ══════")

    match_args = ["--database_path", db_path]
    if config.COLMAP_USE_GPU:
        match_args += [
            "--SiftMatching.use_gpu", "1",
            "--SiftMatching.max_num_matches", "32768",
        ]

    if matcher == "sequential_matcher":
        seq_overlap = getattr(config, 'SEQUENTIAL_MATCHER_OVERLAP', 15)
        match_args += [
            "--SequentialMatching.overlap", str(seq_overlap),
        ]
        # Only enable loop detection if vocab tree exists
        vocab_tree_candidates = [
            "/usr/share/colmap/vocab_tree_flickr100K_words32K.bin",
            "/usr/local/share/colmap/vocab_tree_flickr100K_words32K.bin",
            os.path.join(os.path.expanduser("~"), "vocab_tree.bin"),
        ]
        vocab_tree_path = None
        for vt in vocab_tree_candidates:
            if os.path.exists(vt):
                vocab_tree_path = vt
                break
        if vocab_tree_path:
            match_args += [
                "--SequentialMatching.loop_detection", "1",
                "--SequentialMatching.vocab_tree_path", vocab_tree_path,
            ]
            log.info(f"[COLMAP] Loop detection enabled with vocab tree: {vocab_tree_path}")
        else:
            log.info("[COLMAP] No vocab tree found — loop detection disabled.")
    elif matcher == "exhaustive_matcher":
        match_args += [
            "--ExhaustiveMatching.block_size", "100",
        ]

    _run_colmap(matcher, match_args, "COLMAP-Match")

    # ---- Step 3: Incremental Mapping ----
    log.info("[COLMAP] ══════ Step 3/4: Incremental Mapping (Bundle Adjustment) ══════")
    _run_colmap("mapper", [
        "--database_path", db_path,
        "--image_path", image_dir,
        "--output_path", sparse_dir,
        "--Mapper.ba_global_max_num_iterations", "100", # More iterations for stability
        "--Mapper.ba_global_max_refinements", "5",
        "--Mapper.ba_refine_focal_length", "1",        # Auto-calibrate focal length
        "--Mapper.ba_refine_extra_params", "1",        # Refine distortion
        "--Mapper.num_threads", str(config.COLMAP_NUM_THREADS),
        "--Mapper.min_num_matches", "8",              # Relaxed to register more images
    ], "COLMAP-Map")

    # Find the model directory (COLMAP creates 0/, 1/, etc. — take the largest)
    model_dirs = [d for d in os.listdir(sparse_dir)
                  if os.path.isdir(os.path.join(sparse_dir, d))]
    if not model_dirs:
        raise RuntimeError("COLMAP mapper produced no models. Images may not have enough overlap.")

    # Pick the model with the most registered images
    best_model = None
    best_count = 0
    for md in model_dirs:
        model_path = os.path.join(sparse_dir, md)
        # Count .bin files as a proxy
        files = os.listdir(model_path)
        if "images.bin" in files or "images.txt" in files:
            # Try to estimate registered image count from file size
            img_file = os.path.join(model_path, "images.bin")
            if os.path.exists(img_file):
                size = os.path.getsize(img_file)
                if size > best_count:
                    best_count = size
                    best_model = md

    if best_model is None:
        best_model = model_dirs[0]

    model_bin_dir = os.path.join(sparse_dir, best_model)
    log.info(f"[COLMAP] Using model: {best_model}")

    # ---- Step 4: Convert to TXT ----
    log.info("[COLMAP] ══════ Step 4/4: Exporting Model to TXT ══════")
    txt_dir = os.path.join(workspace_dir, "model_txt")
    os.makedirs(txt_dir, exist_ok=True)

    _run_colmap("model_converter", [
        "--input_path", model_bin_dir,
        "--output_path", txt_dir,
        "--output_type", "TXT",
    ], "COLMAP-Export")

    log.info(f"[COLMAP] SfM complete. Model exported to {txt_dir}")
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
    with open(cameras_txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = [float(p) for p in parts[4:]]

            # Parse based on camera model
            if model == "SIMPLE_PINHOLE":
                # f, cx, cy
                cameras[cam_id] = {
                    'model': model, 'width': width, 'height': height,
                    'fx': params[0], 'fy': params[0],
                    'cx': params[1], 'cy': params[2]
                }
            elif model == "PINHOLE":
                # fx, fy, cx, cy
                cameras[cam_id] = {
                    'model': model, 'width': width, 'height': height,
                    'fx': params[0], 'fy': params[1],
                    'cx': params[2], 'cy': params[3]
                }
            elif model in ("SIMPLE_RADIAL", "RADIAL"):
                # f, cx, cy, k1[, k2]
                cameras[cam_id] = {
                    'model': model, 'width': width, 'height': height,
                    'fx': params[0], 'fy': params[0],
                    'cx': params[1], 'cy': params[2]
                }
            elif model == "OPENCV":
                # fx, fy, cx, cy, k1, k2, p1, p2
                cameras[cam_id] = {
                    'model': model, 'width': width, 'height': height,
                    'fx': params[0], 'fy': params[1],
                    'cx': params[2], 'cy': params[3]
                }
            else:
                # Fallback: assume first param is focal length
                cameras[cam_id] = {
                    'model': model, 'width': width, 'height': height,
                    'fx': params[0], 'fy': params[0] if len(params) < 2 else params[1],
                    'cx': width / 2.0, 'cy': height / 2.0
                }
                log.warning(f"[COLMAP] Unknown camera model '{model}', guessing intrinsics")

    return cameras


def parse_colmap_images(images_txt_path):
    """
    Parse images.txt to extract camera poses.

    COLMAP stores poses as world-to-camera (qw, qx, qy, qz, tx, ty, tz).
    We convert to camera-to-world 4x4 matrices for our pipeline.

    Returns:
        images: dict { image_name: { 'pose_c2w': np.array(4,4), 'camera_id': int } }
        id_to_name: dict { image_id (int): image_name (str) }
    """
    images = {}
    id_to_name = {}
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

        # Build world-to-camera 4x4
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

    return images, id_to_name

def parse_colmap_points3d(points3D_txt_path):
    """
    Parse points3D.txt to get triangulated points.
    """
    points = {}
    if not os.path.exists(points3D_txt_path):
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
                # Track: IMAGE_ID POINT2D_IDX ...
                track = []
                for j in range(8, len(parts), 2):
                    if j + 1 < len(parts):
                        track.append((int(parts[j]), int(parts[j+1])))
                        
                points[point_id] = {
                    'xyz': np.array([x, y, z]),
                    'track': track
                }
            except (ValueError, IndexError):
                continue
                
    return points


def parse_colmap_model(model_dir):
    """
    Parse a full COLMAP TXT model and return poses + intrinsics + points.

    Returns:
        poses: dict { image_name: np.array(4,4) camera-to-world }
        intrinsics: dict with 'fx', 'fy', 'cx', 'cy', 'width', 'height'
        sparse_points: dict { point_id: {'xyz': np.array(3), 'track': [(img_id, pt2d_id)]} }
        id_to_name: dict mapping image_id to filename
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
        intrinsics = None

    log.info(f"[COLMAP] Parsed {len(poses)} registered images, "
          f"{len(cameras)} camera(s), and {len(sparse_points)} 3D points.")

    return poses, intrinsics, sparse_points, id_to_name


# ======================================================================
#  Math Utilities
# ======================================================================

def _quat_to_rotmat(qw, qx, qy, qz):
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix."""
    # Normalize
    n = np.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
    qw, qx, qy, qz = qw/n, qx/n, qy/n, qz/n

    R = np.array([
        [1 - 2*(qy*qy + qz*qz),     2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [    2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz),     2*(qy*qz - qx*qw)],
        [    2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
    ])
    return R

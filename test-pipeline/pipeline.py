"""
pipeline.py — Robust Fragment-Based 3D Reconstruction Pipeline.

Uses DA3 native multi-view consistency and sliding-window Pose Alignment.
"""

import os
import cv2
import glob
import logging
import traceback
import numpy as np
import open3d as o3d
import torch

import config
import camera
import depth
import gpu
import pointcloud
import registration
import cleaning
import export
from fusion import PointCloudBuilder
from graph import build_pose_graph, optimize_pose_graph, extract_optimized_poses
from fragments import FragmentManager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)-5s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("3D-Recon")


def load_images(dir_path):
    """Load all images sorted by name."""
    paths = []
    for ext in config.SUPPORTED_EXTENSIONS:
        paths.extend(glob.glob(os.path.join(dir_path, ext)))
    return sorted(paths)


# ═══════════════════════════════════════════════════════════════
# PHASE 1 & 2: Fragment Processing & Alignment
# ═══════════════════════════════════════════════════════════════

def phase_fragments(image_paths, cache_dir, device):
    """
    Process images in overlapping chunks using DA3.
    Aligns chunks on-the-fly to build a consistent 3D skeleton.
    """
    logger.info("=" * 60)
    logger.info("PHASE 1: Fragment Processing (DA3 Multi-view)")
    logger.info("=" * 60)
    os.makedirs(cache_dir, exist_ok=True)

    model = depth.load_model(device)
    if model is None:
        return None, None, None

    fm = FragmentManager(config.BATCH_OVERLAP)
    n = len(image_paths)
    
    # Pre-calculate target size
    sample = cv2.imread(image_paths[0])
    sample_resized = depth.resize_for_speed(sample)
    target_h, target_w = sample_resized.shape[:2]

    # Global depth normalization storage
    
    step = config.BATCH_SIZE - config.BATCH_OVERLAP
    for start in range(0, n, step):
        end = min(start + config.BATCH_SIZE, n)
        chunk_paths = image_paths[start:end]
        
        logger.info(f"[P1] Inference fragment {start}-{end-1} ({len(chunk_paths)} frames)")
        
        # Load batch of images and convert BGR (cv2) to RGB (DA3 & PointCloudBuilder)
        chunk_imgs_raw = [cv2.imread(p) for p in chunk_paths]
        chunk_imgs_rgb = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in chunk_imgs_raw]
        # Resize all
        chunk_imgs = [depth.resize_for_speed(img) for img in chunk_imgs_rgb]
        
        if start % (config.GPU_CLEANUP_EVERY_N_FRAMES) == 0:
            gpu.clear_gpu()

        try:
            # Native DA3 multi-view inference
            prediction = model.inference(
                chunk_imgs, 
                process_res=config.MAX_IMAGE_DIM
            )
            
            # Align this fragment to the global trajectory
            fm.add_fragment(prediction, start)
            
            # The scale factor of THIS fragment relative to the VERY FIRST global fragment
            frag_scale = fm.fragment_scales[-1]
            
            # Save data for fusion phase
            for i, (p_idx, d_map, img_rgb) in enumerate(zip(range(start, end), prediction.depth, chunk_imgs)):
                # We scale the depth map by the alignment scale so Z-distances match the global pose translations
                scaled_depth = d_map * frag_scale
                
                np.save(os.path.join(cache_dir, f"depth_{p_idx:04d}.npy"), scaled_depth)
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(cache_dir, f"color_{p_idx:04d}.png"), img_bgr)
                
        except torch.cuda.OutOfMemoryError:
            logger.error("CUDA OOM during batch inference! Batch size too large?")
            return None, None, None
        except Exception as e:
            logger.error(f"Inference error: {e}")
            traceback.print_exc()
            return None, None, None

        if end == n:
            break

    depth.unload_model(model)
    gpu.clear_gpu()
    
    final_extrinsics = fm.get_final_poses()
    return final_extrinsics, target_h, target_w


# ═══════════════════════════════════════════════════════════════
# PHASE 3: Refinement (Optional but good for loop closure)
# ═══════════════════════════════════════════════════════════════

def phase3_refine(extrinsics, n_frames):
    """
    Build a pose graph from the fragment skeleton and optimize globally.
    Distributes drift error across the entire trajectory.
    """
    logger.info("=" * 60)
    logger.info("PHASE 3: Skeleton Refinement (Global PGO)")
    logger.info("=" * 60)
    
    transforms = {}
    info_matrices = {}
    
    for i in range(n_frames - 1):
        j = i + 1
        Ei = extrinsics[i]
        Ej = extrinsics[j]
        
        try:
            T_ij = Ei @ np.linalg.inv(Ej)
            transforms[(i, j)] = T_ij
            info_matrices[(i, j)] = np.eye(6)
        except np.linalg.LinAlgError:
            logger.warning(f"Failed to calculate transform for frames {i}->{j}")
            continue

    # Build the pose graph
    pose_graph = build_pose_graph(n_frames, transforms, info_matrices)
    
    # Run optimization
    pose_graph = optimize_pose_graph(pose_graph)
    
    # Extract optimized camera-to-world poses
    poses_c2w = extract_optimized_poses(pose_graph)
    
    return poses_c2w


# ═══════════════════════════════════════════════════════════════
# PHASE 4: Unproject Fusion
# ═══════════════════════════════════════════════════════════════

def phase4_fuse(cache_dir, n_frames, intrinsic, poses, output_dir):
    """Integrate all frames into global PointCloud."""
    logger.info("=" * 60)
    logger.info("PHASE 4: Point Cloud Unprojection & Fusion")
    logger.info("=" * 60)

    builder = PointCloudBuilder()
    ok = 0

    for i in range(n_frames):
        color_path = os.path.join(cache_dir, f"color_{i:04d}.png")
        depth_path = os.path.join(cache_dir, f"depth_{i:04d}.npy")
        
        if not os.path.exists(color_path) or not os.path.exists(depth_path):
            continue
            
        color_bgr = cv2.imread(color_path)
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        dm_scaled = np.load(depth_path)

        if builder.integrate(color_rgb, dm_scaled, intrinsic, poses[i]):
            ok += 1
        if i % 10 == 0:
            logger.info(f"  Integrated {i + 1}/{n_frames}")

    logger.info(f"[P4] {ok}/{n_frames} frames integrated")

    # Extract geometry
    pcd = builder.extract_point_cloud()
    mesh = builder.extract_mesh()

    if pcd.is_empty():
        logger.error("[P4] PointCloudBuilder produced empty cloud. Poses might be wrong.")
        return False

    pcd = cleaning.clean_point_cloud(pcd)

    ply_path = os.path.join(output_dir, "scene.ply")
    glb_path = os.path.join(output_dir, "scene.glb")

    export.export_point_cloud(pcd, ply_path)
    if len(mesh.triangles) > 0:
        export.export_mesh(mesh, glb_path)
    else:
        logger.info("[P4] No mesh extracted, using cloud fallback.")

    return True


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def run_pipeline(input_dir, output_dir):
    """Execute full pipeline."""
    os.makedirs(output_dir, exist_ok=True)
    cache_dir = os.path.join(output_dir, config.CACHE_SUBDIR)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    logger.info(f"Device: {device}")
    gpu.log_gpu("Init: ")

    image_paths = load_images(input_dir)
    if not image_paths:
        logger.error(f"No images in {input_dir}")
        return False
    n = len(image_paths)
    logger.info(f"Found {n} images.")

    try:
        # Phase 1: Fragment Processing
        extrinsics, h, w = phase_fragments(image_paths, cache_dir, device)
        if extrinsics is None:
            return False
        
        # Immediate cleanup after Phase 1 inference
        gpu.clear_gpu()
            
        # Camera intrinsics
        intrinsic, has_exif = camera.auto_intrinsics(image_paths[0], w, h)
        fx, fy = intrinsic.get_focal_length()
        logger.info(f"Intrinsics: {w}x{h}, fx={fx:.1f} (EXIF={has_exif})")

        # Phase 3: Poses refinement/format
        poses = phase3_refine(extrinsics, len(extrinsics))
        
        # Cleanup before potentially heavy TSDF Fusion
        gpu.clear_gpu()

        # Phase 4: Fusion
        if not phase4_fuse(cache_dir, n, intrinsic, poses, output_dir):
            return False

    except Exception as e:
        logger.error(f"FATAL: {e}\n{traceback.format_exc()}")
        return False

    gpu.clear_gpu()
    logger.info("=" * 60)
    logger.info("Pipeline complete!")
    logger.info("=" * 60)
    return True

#!/usr/bin/env python3
"""
Digital Twin Pipeline — Best Accuracy Point Cloud

One pipeline. Images in → best possible 3D point cloud + mesh + GLB out.

Steps:
  1. DA3-Streaming  → per-chunk inference + Sim3 alignment + merged point cloud
  2. TSDF Fusion     → volumetric depth integration using per-frame NPZ data
  3. 3-Stage Clean   → voxel downsample + statistical + radius outlier removal
  4. Poisson Mesh    → watertight surface reconstruction
  5. GLB Export       → web/AR-viewable 3D model

Usage:
    python build_twin.py -i ./images/myroom_frames -o ./digital_twin_output

Hardware target: NVIDIA RTX 4060 Laptop GPU (8 GB VRAM)
"""

import argparse
import gc
import json
import os
import sys
import time

import numpy as np

# ─── DA3 path setup ─────────────────────────────────────────────────
DA3_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Depth-Anything-3")
DA3_STREAMING = os.path.join(DA3_ROOT, "da3_streaming")
sys.path.insert(0, DA3_ROOT)
sys.path.insert(0, DA3_STREAMING)


# ════════════════════════════════════════════════════════════════════
#  STEP 0 — Pre-flight checks
# ════════════════════════════════════════════════════════════════════

def preflight(image_dir):
    """Validate inputs and GPU before doing anything expensive."""
    import torch

    # Check images
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    images = sorted(
        f for f in os.listdir(image_dir)
        if os.path.splitext(f)[1].lower() in exts
    )
    if not images:
        print(f"ERROR: No images found in {image_dir}")
        sys.exit(1)
    print(f"  Images found : {len(images)}")

    # Check GPU
    if not torch.cuda.is_available():
        print("  WARNING: No CUDA GPU — this will be extremely slow")
        return len(images)

    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / 1e9
    used = torch.cuda.memory_allocated(0) / 1e9
    free_gb = total_gb - used
    print(f"  GPU          : {props.name}")
    print(f"  VRAM         : {total_gb:.1f} GB total, {free_gb:.1f} GB free")

    if free_gb < 4.0:
        print("  ⚠ Less than 4 GB free — risk of OOM. Close other apps.")

    return len(images)


# ════════════════════════════════════════════════════════════════════
#  STEP 1 — DA3-Streaming inference + Sim3 alignment
# ════════════════════════════════════════════════════════════════════

def step1_streaming(image_dir, output_dir, config_path):
    """
    Run the official DA3-Streaming engine.
    Produces:
      - pcd/combined_pcd.ply       (merged, globally-aligned point cloud)
      - camera_poses.txt           (per-frame 4×4 C2W matrices)
      - intrinsic.txt              (per-frame fx fy cx cy)
      - results_output/frame_*.npz (per-frame depth, conf, RGB, intrinsics)
    """
    import torch
    from loop_utils.config_utils import load_config
    from loop_utils.sim3utils import merge_ply_files
    from da3_streaming import DA3_Streaming

    config = load_config(config_path)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n  Chunk size   : {config['Model']['chunk_size']}")
    print(f"  Overlap      : {config['Model']['overlap']}")
    print(f"  Alignment    : {config['Model']['align_method']}")
    print(f"  Loop closure : {'ON' if config['Model']['loop_enable'] else 'OFF'}")
    print(f"  Save NPZ     : {config['Model']['save_depth_conf_result']}")

    t0 = time.time()

    streamer = DA3_Streaming(image_dir, output_dir, config)
    streamer.run()
    streamer.close()

    # Free GPU immediately
    del streamer
    torch.cuda.empty_cache()
    gc.collect()

    # Merge chunk PLY files into one
    pcd_dir = os.path.join(output_dir, "pcd")
    combined = os.path.join(pcd_dir, "combined_pcd.ply")
    merge_ply_files(pcd_dir, combined)

    elapsed = time.time() - t0
    print(f"\n  Step 1 done in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"  Raw cloud    : {combined}")
    return combined


# ════════════════════════════════════════════════════════════════════
#  STEP 2 — TSDF volumetric fusion (optional, uses per-frame NPZs)
# ════════════════════════════════════════════════════════════════════

def step2_tsdf_fusion(output_dir, conf_threshold_coef=0.5, voxel_length=0.02, sdf_trunc=0.08):
    """
    If per-frame NPZ data + camera poses exist, do TSDF fusion for a
    denser, more accurate point cloud/mesh than raw point merging.
    Returns the path to the TSDF-fused point cloud, or None if skipped.
    """
    import open3d as o3d

    results_dir = os.path.join(output_dir, "results_output")
    poses_file = os.path.join(output_dir, "camera_poses.txt")
    intrinsics_file = os.path.join(output_dir, "intrinsic.txt")

    if not os.path.isdir(results_dir) or not os.path.isfile(poses_file):
        print("  Skipping TSDF — no per-frame data available")
        return None

    # Load camera poses (C2W 4×4)
    poses_raw = []
    with open(poses_file, "r") as f:
        for line in f:
            vals = list(map(float, line.strip().split()))
            if len(vals) == 16:
                poses_raw.append(np.array(vals).reshape(4, 4))
    if not poses_raw:
        print("  Skipping TSDF — empty camera_poses.txt")
        return None

    # Load intrinsics (fx fy cx cy per line)
    intrinsics_list = []
    with open(intrinsics_file, "r") as f:
        for line in f:
            vals = list(map(float, line.strip().split()))
            if len(vals) == 4:
                intrinsics_list.append(vals)

    # Find all NPZ files
    npz_files = sorted(
        f for f in os.listdir(results_dir) if f.endswith(".npz")
    )
    if not npz_files:
        print("  Skipping TSDF — no NPZ files found")
        return None

    print(f"\n  TSDF fusion over {len(npz_files)} frames...")
    t0 = time.time()

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    integrated = 0
    for npz_name in npz_files:
        # Extract frame index from filename: "frame_42.npz" → 42
        try:
            idx = int(npz_name.replace("frame_", "").replace(".npz", ""))
        except ValueError:
            continue

        if idx >= len(poses_raw) or idx >= len(intrinsics_list):
            continue

        npz_path = os.path.join(results_dir, npz_name)
        data = np.load(npz_path, allow_pickle=True)

        depth = data["depth"].astype(np.float32)
        conf = data["conf"].astype(np.float32)
        image = data["image"]  # uint8 [H, W, 3]

        # Confidence masking — zero out unreliable pixels
        conf_thresh = np.mean(conf) * conf_threshold_coef
        depth[conf < conf_thresh] = 0.0
        depth[depth < 0.05] = 0.0  # Minimum physical distance
        depth[depth > 10.0] = 0.0  # Maximum range for indoor

        # Build Open3D RGBD
        color_o3d = o3d.geometry.Image(image)
        depth_o3d = o3d.geometry.Image(depth)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1.0,
            depth_trunc=8.0,
            convert_rgb_to_intensity=False,
        )

        # Camera intrinsic
        H, W = depth.shape
        fx, fy, cx, cy = intrinsics_list[idx]
        intrinsic = o3d.camera.PinholeCameraIntrinsic(W, H, fx, fy, cx, cy)

        # C2W → W2C (Open3D expects W2C = extrinsic)
        c2w = poses_raw[idx]
        w2c = np.linalg.inv(c2w)

        volume.integrate(rgbd, intrinsic, w2c)
        integrated += 1

    if integrated == 0:
        print("  TSDF: no frames integrated")
        return None

    # Extract point cloud from TSDF
    tsdf_pcd = volume.extract_point_cloud()
    tsdf_path = os.path.join(output_dir, "tsdf_cloud.ply")
    o3d.io.write_point_cloud(tsdf_path, tsdf_pcd)

    elapsed = time.time() - t0
    print(f"  Integrated {integrated} frames in {elapsed:.0f}s")
    print(f"  TSDF cloud   : {len(tsdf_pcd.points):,} points → {tsdf_path}")

    # Also extract mesh directly from TSDF (often better than Poisson)
    tsdf_mesh = volume.extract_triangle_mesh()
    tsdf_mesh.compute_vertex_normals()
    tsdf_mesh_path = os.path.join(output_dir, "tsdf_mesh.ply")
    o3d.io.write_triangle_mesh(tsdf_mesh_path, tsdf_mesh)
    print(f"  TSDF mesh    : {len(tsdf_mesh.triangles):,} triangles → {tsdf_mesh_path}")

    return tsdf_path


# ════════════════════════════════════════════════════════════════════
#  STEP 3 — 3-stage point cloud cleaning
# ════════════════════════════════════════════════════════════════════

def step3_clean(ply_path, output_dir):
    """
    3-stage cleaning: voxel downsample → statistical outlier → radius outlier.
    """
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(ply_path)
    n_raw = len(pcd.points)
    print(f"\n  Raw points   : {n_raw:,}")

    if n_raw == 0:
        print("  ERROR: Empty point cloud — nothing to clean!")
        return ply_path

    # Stage 1: Voxel downsampling — reduce density uniformly
    voxel_size = 0.005  # 5mm resolution
    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    print(f"  After voxel  : {len(pcd.points):,}  (voxel={voxel_size})")

    # Stage 2: Statistical outlier removal — remove noise
    if len(pcd.points) > 35:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.5)
        print(f"  After stat   : {len(pcd.points):,}  (nn=30, σ=1.5)")

    # Stage 3: Radius outlier removal — remove isolated clusters
    if len(pcd.points) > 20:
        pcd, _ = pcd.remove_radius_outlier(nb_points=16, radius=0.05)
        print(f"  After radius : {len(pcd.points):,}  (k=16, r=0.05)")

    # Estimate normals for meshing and better visualization
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    )

    clean_path = os.path.join(output_dir, "digital_twin.ply")
    o3d.io.write_point_cloud(clean_path, pcd)

    removed = n_raw - len(pcd.points)
    pct = (removed / n_raw * 100) if n_raw > 0 else 0
    print(f"  Cleaned      : {n_raw:,} → {len(pcd.points):,} ({removed:,} removed, {pct:.1f}%)")
    print(f"  Saved        : {clean_path}")
    return clean_path


# ════════════════════════════════════════════════════════════════════
#  STEP 4 — Poisson mesh reconstruction
# ════════════════════════════════════════════════════════════════════

def step4_mesh(ply_path, output_dir):
    """Poisson surface reconstruction from the cleaned point cloud."""
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(ply_path)
    if len(pcd.points) < 100:
        print("  Too few points for meshing")
        return None

    print(f"\n  Meshing {len(pcd.points):,} points (Poisson depth=9)...")
    t0 = time.time()

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=9, width=0, scale=1.1, linear_fit=False
    )

    # Remove low-density vertices (usually noise at the boundary)
    densities = np.asarray(densities)
    threshold = np.quantile(densities, 0.02)
    vertices_to_remove = densities < threshold
    mesh.remove_vertices_by_mask(vertices_to_remove)

    # Decimate if too large (keeps it viewable)
    if len(mesh.triangles) > 500_000:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=500_000)

    mesh.compute_vertex_normals()

    mesh_path = os.path.join(output_dir, "digital_twin_mesh.ply")
    o3d.io.write_triangle_mesh(mesh_path, mesh)

    elapsed = time.time() - t0
    print(f"  Mesh         : {len(mesh.triangles):,} triangles in {elapsed:.0f}s")
    print(f"  Saved        : {mesh_path}")
    return mesh_path


# ════════════════════════════════════════════════════════════════════
#  STEP 5 — GLB export + stats
# ════════════════════════════════════════════════════════════════════

def step5_export(mesh_path, ply_path, output_dir, total_time, n_images):
    """Export GLB and write stats JSON."""
    import open3d as o3d

    # GLB export
    glb_path = None
    if mesh_path and os.path.isfile(mesh_path):
        try:
            import trimesh
            tmesh = trimesh.load(mesh_path)
            glb_path = os.path.join(output_dir, "digital_twin.glb")
            tmesh.export(glb_path, file_type="glb")
            print(f"\n  GLB          : {glb_path}")
        except Exception as e:
            print(f"\n  GLB skipped  : {e}")

    # Stats
    pcd = o3d.io.read_point_cloud(ply_path)
    points = np.asarray(pcd.points)
    bounds_min = points.min(axis=0).tolist() if len(points) > 0 else [0, 0, 0]
    bounds_max = points.max(axis=0).tolist() if len(points) > 0 else [0, 0, 0]

    stats = {
        "pipeline": "DA3-Streaming + 3-stage cleaning + Poisson mesh",
        "n_images": n_images,
        "n_points": len(points),
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
        "total_time_s": round(total_time, 1),
        "outputs": {
            "point_cloud": os.path.basename(ply_path),
            "mesh": os.path.basename(mesh_path) if mesh_path else None,
            "glb": os.path.basename(glb_path) if glb_path else None,
        },
    }
    stats_path = os.path.join(output_dir, "digital_twin_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    return stats


# ════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Digital Twin Builder",
    )
    parser.add_argument("-i", "--input", required=True, help="Input image directory")
    parser.add_argument("-o", "--output", required=True, help="Output directory")
    parser.add_argument("--view", action="store_true", help="Open viewer after building")
    parser.add_argument("--no-tsdf", action="store_true", help="Skip TSDF fusion")
    parser.add_argument("--no-mesh", action="store_true", help="Skip mesh")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    abs_input = os.path.abspath(args.input)
    abs_output = os.path.abspath(args.output)

    print("=" * 64)
    print("  DIGITAL TWIN PIPELINE")
    print("=" * 64)
    
    n_images = preflight(abs_input)
    total_t0 = time.time()
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    original_cwd = os.getcwd()
    config_path = os.path.join(DA3_STREAMING, "configs", "warehouse_8gb.yaml")

    try:
        os.chdir(DA3_STREAMING)
        raw_ply = step1_streaming(abs_input, abs_output, config_path)
    finally:
        os.chdir(original_cwd)

    tsdf_ply = None
    if not args.no_tsdf:
        tsdf_ply = step2_tsdf_fusion(abs_output)
    
    # Force TSDF bypass if it failed, else use TSDF if it worked
    source_ply = tsdf_ply if tsdf_ply else raw_ply

    clean_ply = step3_clean(source_ply, abs_output)

    mesh_path = None
    if not args.no_mesh:
        mesh_path = step4_mesh(clean_ply, abs_output)

    stats = step5_export(mesh_path, clean_ply, abs_output, time.time() - total_t0, n_images)
    print("\n  ✓ DIGITAL TWIN COMPLETE\n" + "=" * 64)

if __name__ == "__main__":
    main()

import os
import sys
import subprocess
import shutil
import argparse
import numpy as np
import open3d as o3d
import trimesh
from test_pipeline import config, pipeline, fusion

def extract_frames(video_path, output_dir, fps=10):
    """Step 1: Extract frames from video using ffmpeg"""
    if os.path.exists(output_dir):
        print(f"[Build] Frames directory {output_dir} already exists. Skipping extraction.")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"[Build] Extracting frames at {fps} FPS...")
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vf", f"fps={fps}",
        os.path.join(output_dir, "frame_%04d.png")
    ]
    subprocess.run(cmd, check=True)
    print(f"[Build] Extracted {len(os.listdir(output_dir))} frames.")

def clean_and_mesh(pcd_path, output_dir):
    """Step 4: Statistical cleaning and Poisson meshing"""
    print(f"[Build] Cleaning point cloud: {pcd_path}")
    pcd = o3d.io.read_point_cloud(pcd_path)
    
    # Statistical outlier removal
    cl, ind = pcd.remove_statistical_outlier(
        nb_neighbors=config.CLEAN_STATISTICAL_NB,
        std_ratio=config.CLEAN_STATISTICAL_STD
    )
    pcd_clean = pcd.select_by_index(ind)
    
    # Radius outlier removal
    cl, ind = pcd_clean.remove_radius_outlier(
        nb_points=config.CLEAN_RADIUS_NB,
        radius=config.CLEAN_RADIUS_VAL
    )
    pcd_final = pcd_clean.select_by_index(ind)
    
    final_pcd_path = os.path.join(output_dir, "digital_twin_cleaned.ply")
    o3d.io.write_point_cloud(final_pcd_path, pcd_final)
    
    # Poisson Meshing
    mesh = fusion.poisson_reconstruction(pcd_final)
    mesh_path = os.path.join(output_dir, "digital_twin_poisson.ply")
    o3d.io.write_triangle_mesh(mesh_path, mesh)
    return mesh_path

def export_to_glb(mesh_path, output_path):
    """Step 5: Convert PLY mesh to GLB for web viewing"""
    print(f"[Build] Converting {mesh_path} to GLB...")
    # Using trimesh for robust GLB export
    mesh = trimesh.load(mesh_path)
    # Ensure it's a scene for GLB
    scene = trimesh.Scene(mesh)
    scene.export(output_path)
    print(f"[Build] SUCCESS: Digital Twin exported to {output_path}")

def run_pipeline(image_dir, output_dir):
    """Step 2 & 3: Run the 4-Phase Reconstruction Pipeline"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    pipe = pipeline.ReconstructionPipeline()
    pipe.run(image_dir, output_dir)

def main():
    parser = argparse.ArgumentParser(description="Professional Digital Twin Reconstruction Pipeline")
    parser.add_argument("-v", "--video", type=str, help="Path to input mp4 video")
    parser.add_argument("-i", "--input", type=str, default=config.IMAGE_DIR, help="Path to image directory")
    parser.add_argument("-o", "--output", type=str, default=config.OUTPUT_DIR, help="Output directory")
    parser.add_argument("--fps", type=int, default=10, help="Extraction FPS")
    args = parser.parse_args()

    print("="*60)
    print("STITCHING WORLD: PRODUCTION DIGITAL TWIN PIPELINE")
    print("="*60)

    # 1. Extraction
    if args.video:
        extract_frames(args.video, args.input, fps=args.fps)

    # 2 & 3. Reconstruction (Mapping & PGO & TSDF)
    run_pipeline(args.input, args.output)

    # 4. Cleaning & Meshing
    pcd_path = os.path.join(args.output, "digital_twin.ply")
    mesh_ply = clean_and_mesh(pcd_path, args.output)

    # 5. GLB Export
    glb_path = os.path.join(args.output, "digital_twin.glb")
    export_to_glb(mesh_ply, glb_path)

    print("\n[Build] All steps complete. Open digital_twin.glb to view your twin.")

if __name__ == "__main__":
    main()

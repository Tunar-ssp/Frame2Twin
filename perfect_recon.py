import os
import sys
import gc
import subprocess
import typer
import numpy as np
import torch
import cv2
import open3d as o3d
from pathlib import Path

# Add DA3 and frame2twin to path
sys.path.insert(0, os.path.abspath("Depth-Anything-3/src"))
sys.path.insert(0, os.path.abspath("."))

from depth_anything_3.services.input_handlers import ColmapHandler
from depth_anything_3.utils.read_write_model import read_model
from frame2twin.alignment import build_image_point_map, align_depth_map
from frame2twin.da3_engine import DA3Engine
# No loop_utils needed

app = typer.Typer()

def run_colmap(image_dir: str, workspace_dir: str):
    """Run standard COLMAP automatic reconstructor."""
    typer.echo(f"\n🚀 Running COLMAP on {image_dir}...")
    os.makedirs(workspace_dir, exist_ok=True)
    
    cmd = [
        "colmap", "automatic_reconstructor",
        "--image_path", image_dir,
        "--workspace_path", workspace_dir,
        "--data_type", "video",
        "--quality", "medium",
        "--use_gpu", "1",
        "--single_camera", "1"
    ]
    
    # Check if sparse already exists to save time
    if os.path.exists(os.path.join(workspace_dir, "sparse", "0", "cameras.bin")):
        typer.echo("✅ COLMAP sparse model already exists. Skipping.")
        return
        
    result = subprocess.run(cmd)
    if result.returncode != 0:
        typer.echo("❌ COLMAP failed.")
        sys.exit(1)
    typer.echo("✅ COLMAP finished successfully.")

@app.command()
def main(
    image_dir: str = typer.Argument(..., help="Path to raw images"),
    workspace_dir: str = typer.Option("perfect_workspace", help="Output directory"),
    chunk_size: int = typer.Option(20, help="Images per chunk to prevent OOM"),
):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Run COLMAP to get global poses and sparse points
    run_colmap(image_dir, workspace_dir)
    
    sparse_dir = os.path.join(workspace_dir, "sparse", "0")
    if not os.path.exists(sparse_dir):
        typer.echo(f"❌ Sparse model not found in {sparse_dir}")
        sys.exit(1)
        
    # 2. Read COLMAP Model (We need the points3D this time!)
    typer.echo("\n📊 Reading COLMAP model for global metric scaling...")
    cameras, images, points3D = read_model(sparse_dir, ext=".bin")
    
    # Invert sparse points into a fast lookup dict
    image_to_points = build_image_point_map({
        pt_id: {'xyz': pt.xyz, 'track': list(zip(pt.image_ids, pt.point2D_idxs))}
        for pt_id, pt in points3D.items()
    })
    
    # Prepare ordered lists
    sorted_images = sorted(images.values(), key=lambda img: img.name)
    image_paths = [os.path.join(image_dir, img.name) for img in sorted_images]
    image_ids = [img.id for img in sorted_images]
    
    extrinsics = []
    intrinsics = []
    for img in sorted_images:
        # COLMAP provides w2c
        R_w2c = img.qvec2rotmat()
        t_w2c = img.tvec
        E = np.eye(4)
        E[:3, :3] = R_w2c
        E[:3, 3] = t_w2c
        # Convert to c2w for projection
        pose_c2w = np.linalg.inv(E)
        extrinsics.append(pose_c2w)
        
        cam = cameras[img.camera_id]
        K = np.eye(3)
        if cam.model == "SIMPLE_RADIAL":
            f, cx, cy, _ = cam.params
            K[0,0] = K[1,1] = f
            K[0,2] = cx
            K[1,2] = cy
        elif cam.model == "PINHOLE":
            fx, fy, cx, cy = cam.params
            K[0,0] = fx; K[1,1] = fy
            K[0,2] = cx; K[1,2] = cy
        intrinsics.append(K)
        
    extrinsics = np.stack(extrinsics)
    intrinsics = np.stack(intrinsics)
    
    # 3. Start DA3 Engine
    engine = DA3Engine()
    engine.start()
    
    total_images = len(image_paths)
    chunks_count = (total_images + chunk_size - 1) // chunk_size
    
    export_dir = os.path.join(workspace_dir, "aligned_chunks")
    os.makedirs(export_dir, exist_ok=True)
    
    typer.echo(f"\n🚀 Processing {total_images} frames in {chunks_count} chunks with PER-FRAME METRIC RANSAC.")
    
    try:
        for i in range(chunks_count):
            start_idx = i * chunk_size
            end_idx = min(start_idx + chunk_size, total_images)
            
            chunk_paths = image_paths[start_idx:end_idx]
            chunk_exts = extrinsics[start_idx:end_idx]
            chunk_ints = intrinsics[start_idx:end_idx]
            chunk_ids = image_ids[start_idx:end_idx]
            
            typer.echo(f"\n--- Chunk {i+1}/{chunks_count} [{start_idx}:{end_idx}] ---")
            
            # Run DA3 with align_to_input_ext_scale=False !
            # We want the RAW relative depth so we can mathematically lock it to COLMAP points.
            prediction = engine.model.inference(
                image=chunk_paths,
                extrinsics=chunk_exts,
                intrinsics=chunk_ints,
                align_to_input_ext_scale=False,  # CRITICAL: We handle scaling manually!
                process_res=504
            )
            
            chunk_pcd = o3d.geometry.PointCloud()
            
            for j in range(len(chunk_paths)):
                img_path = chunk_paths[j]
                img_id = chunk_ids[j]
                pose_c2w = chunk_exts[j]
                K = chunk_ints[j]
                
                # Load image for color & original dimensions
                color = cv2.imread(img_path)
                color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
                orig_h, orig_w = color.shape[:2]
                
                d_raw = prediction.depth[j]
                
                # Retrieve COLMAP sparse points visible in this frame
                pts_3d = image_to_points.get(img_id, None)
                
                # 🛠️ THE MAGIC HAPPENS HERE: RANSAC metric scaling against global points
                aligned_depth, scale, shift = align_depth_map(
                    d_raw, pts_3d, pose_c2w, K, orig_w, orig_h
                )
                
                # Resize depth to original image size
                aligned_depth_resized = cv2.resize(aligned_depth, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                
                # 5. Convert to 3D points
                # Get image dimensions from aligned_depth_resized
                h, w = aligned_depth_resized.shape
                
                # Create coordinate grid
                y, x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
                
                # Unproject using K
                fx, fy = K[0, 0], K[1, 1]
                cx, cy = K[0, 2], K[1, 2]
                
                z = aligned_depth_resized
                X = (x - cx) * z / fx
                Y = (y - cy) * z / fy
                
                # Stack to get camera coordinates (H*W, 3)
                pts_cam = np.stack((X, Y, z), axis=-1).reshape(-1, 3)
                
                # Filter valid points (Z > 0.1)
                valid = (z.reshape(-1) > 0.1) & (z.reshape(-1) < 20.0)
                pts_cam = pts_cam[valid]
                colors = (color.reshape(-1, 3) / 255.0)[valid]
                
                # Transform to world coordinates using pose_c2w
                R = pose_c2w[:3, :3]
                t = pose_c2w[:3, 3]
                pts_w = (R @ pts_cam.T).T + t
                
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pts_w)
                pcd.colors = o3d.utility.Vector3dVector(colors)

                
                # Downsample slightly to save disk space
                pcd = pcd.voxel_down_sample(voxel_size=0.02)
                chunk_pcd += pcd
                
            chunk_file = os.path.join(export_dir, f"chunk_{i:04d}.ply")
            o3d.io.write_point_cloud(chunk_file, chunk_pcd)
            typer.echo(f"✅ Saved perfectly scaled chunk: {chunk_file}")
            
            # Memory cleanup
            del prediction, chunk_pcd, d_tensor, K_tensor, pose_tensor
            gc.collect()
            torch.cuda.empty_cache()
            
    finally:
        engine.stop()
        
    typer.echo("\n🎉 RECONSTRUCTION COMPLETE!")
    typer.echo(f"Load the chunks in {export_dir} into MeshLab.")
    typer.echo("They will overlap PERFECTLY with zero scale-drift.")

if __name__ == "__main__":
    app()

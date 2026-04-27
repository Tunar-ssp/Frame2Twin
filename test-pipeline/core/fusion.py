import os
import sys
import open3d as o3d
import numpy as np
import pycolmap
from tqdm import tqdm
from utils.logger import logger
from config.settings import PipelineConfig

# Ensure DA3 is in path for Umeyama alignment utils
DA3_PATH = "/home/tunar_ssp/Documents/MyCode/playground/Depth-Anything-3/src"
if DA3_PATH not in sys.path:
    sys.path.append(DA3_PATH)

from depth_anything_3.utils.pose_align import align_poses_umeyama, apply_umeyama_alignment_to_ext

def ext_to_matrix(image):
    """Convert pycolmap Image object to 4x4 World-to-Camera extrinsic matrix"""
    pose = image.cam_from_world()
    rot = pose.rotation.matrix()
    t = pose.translation
    ext = np.eye(4)
    ext[:3, :3] = rot
    ext[:3, 3] = t
    return ext

class PointCloudFusion:
    def __init__(self, da3_chunks_dir: str):
        self.chunks_dir = da3_chunks_dir
        
    def fuse(self, output_path: str):
        logger.info("Fusing COLMAP chunks via pose overlap...")
        
        chunk_dirs = sorted([
            os.path.join(self.chunks_dir, d) 
            for d in os.listdir(self.chunks_dir) 
            if os.path.isdir(os.path.join(self.chunks_dir, d))
        ])
        
        if not chunk_dirs:
            logger.error("No chunks to fuse.")
            return

        merged_pcd = o3d.geometry.PointCloud()
        global_extrinsics = {} # Map from image_name -> 4x4 w2c matrix in global frame

        for idx, cdir in enumerate(tqdm(chunk_dirs, desc="Fusing Chunks")):
            # Pycolmap exports either .txt or .bin, but mostly .txt or .bin in DA3
            if not (os.path.exists(os.path.join(cdir, "cameras.txt")) or os.path.exists(os.path.join(cdir, "cameras.bin"))):
                logger.warning(f"Skipping {cdir}: No COLMAP reconstruction found.")
                continue
                
            recon = pycolmap.Reconstruction(cdir)
            
            # 1. Extract image poses for this chunk
            chunk_images = {}
            for img_id, img in recon.images.items():
                chunk_images[img.name] = ext_to_matrix(img)
                
            # 2. Extract 3D points
            points = []
            colors = []
            for p3d in recon.points3D.values():
                points.append(p3d.xyz)
                colors.append(p3d.color / 255.0)
                
            points = np.array(points)
            colors = np.array(colors)
            
            if idx == 0:
                # Chunk 0 establishes the global coordinate system
                global_extrinsics.update(chunk_images)
                if len(points) > 0:
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(points)
                    pcd.colors = o3d.utility.Vector3dVector(colors)
                    merged_pcd += pcd
            else:
                # 3. Find overlapping frames
                overlap_names = sorted(list(set(global_extrinsics.keys()) & set(chunk_images.keys())))
                if not overlap_names:
                    logger.warning(f"No overlapping frames found for {cdir}. Point cloud will be disjointed!")
                    continue
                    
                # Get W2C extrinsics for overlaps
                ext_ref = np.stack([global_extrinsics[name] for name in overlap_names]) # (N, 4, 4)
                ext_est = np.stack([chunk_images[name] for name in overlap_names]) # (N, 4, 4)
                
                # 4. Compute Umeyama Sim(3) alignment
                # align_poses_umeyama takes W2C matrices (N, 3, 4) or (N, 4, 4)
                r, t, s = align_poses_umeyama(
                    ext_ref[:, :3, :], 
                    ext_est[:, :3, :], 
                    ransac=(len(overlap_names) >= 4)
                )
                
                # 5. Transform 3D Points
                # Umeyama returns transform that maps C2W_est -> C2W_ref
                # Since points are in world frame (like C2W origins), we apply it directly:
                # X_ref = s * R * X_est + t
                if len(points) > 0:
                    aligned_points = s * (r @ points.T).T + t
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(aligned_points)
                    pcd.colors = o3d.utility.Vector3dVector(colors)
                    merged_pcd += pcd
                    
                # 6. Transform all chunk extrinsics to global frame and store them
                all_names = list(chunk_images.keys())
                all_ext_est = np.stack(list(chunk_images.values())) # (M, 4, 4)
                
                # apply_umeyama_alignment_to_ext transforms W2C matrices
                aligned_ext = apply_umeyama_alignment_to_ext(r, t, s, all_ext_est[:, :3, :])
                
                for name, ext in zip(all_names, aligned_ext):
                    if name not in global_extrinsics:
                        global_extrinsics[name] = ext

        logger.info(f"Raw merged points: {len(merged_pcd.points)}")
        
        # 7. Downsample & Clean
        voxel_size = PipelineConfig.VOXEL_SIZE_DOWNSAMPLE
        logger.info(f"Downsampling (voxel_size={voxel_size}m)...")
        final_pcd = merged_pcd.voxel_down_sample(voxel_size=voxel_size)
        
        logger.info("Removing statistical outliers...")
        final_pcd, _ = final_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        
        logger.info(f"Final points: {len(final_pcd.points)}")
        o3d.io.write_point_cloud(output_path, final_pcd)
        logger.info(f"Saved to {output_path}")

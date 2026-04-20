import os
import open3d as o3d
from utils.logger import logger
from config.settings import PipelineConfig

class PointCloudFusion:
    """
    Loads individual chunk point clouds, concatenates them, 
    and applies voxel downsampling to remove overlapping duplicate points.
    """
    def __init__(self, chunks_dir: str):
        self.chunks_dir = chunks_dir
        
    def fuse(self, output_path: str):
        logger.info(f"Starting point cloud fusion from {self.chunks_dir}...")
        
        # Find all chunk directories
        chunk_dirs = [d for d in os.listdir(self.chunks_dir) if os.path.isdir(os.path.join(self.chunks_dir, d))]
        chunk_dirs.sort()
        
        if not chunk_dirs:
            logger.warning("No chunk directories found to fuse.")
            return
            
        import trimesh
        import numpy as np
        from tqdm import tqdm
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        all_vertices = []
        all_colors = []
        
        def load_chunk(cdir):
            file_path = os.path.join(self.chunks_dir, cdir, "scene.glb")
            if not os.path.exists(file_path):
                return None, None
                
            try:
                scene = trimesh.load(file_path, force='scene')
                v_list, c_list = [], []
                for geom_name, geom in scene.geometry.items():
                    if isinstance(geom, trimesh.points.PointCloud):
                        verts = np.array(geom.vertices)
                        if hasattr(geom, 'visual') and hasattr(geom.visual, 'vertex_colors'):
                            # Trimesh colors are RGBA [0,255], Open3D wants RGB [0,1]
                            cols = np.array(geom.visual.vertex_colors)[:, :3] / 255.0
                        else:
                            cols = np.ones((len(verts), 3))
                        v_list.append(verts)
                        c_list.append(cols)
                if v_list:
                    return np.concatenate(v_list, axis=0), np.concatenate(c_list, axis=0)
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")
                
            return None, None

        logger.info(f"Loading {len(chunk_dirs)} chunks in parallel...")
        
        with ThreadPoolExecutor() as executor:
            future_to_chunk = {executor.submit(load_chunk, c): c for c in chunk_dirs}
            # Add tqdm progress bar for loading
            for future in tqdm(as_completed(future_to_chunk), total=len(chunk_dirs), desc="Fusing Chunks"):
                verts, cols = future.result()
                if verts is not None and len(verts) > 0:
                    all_vertices.append(verts)
                    all_colors.append(cols)
                    
        if not all_vertices:
            logger.warning("No points could be loaded from chunks.")
            return

        # Concatenate arrays ONCE (O(N) performance vs O(N^2) using += operator)
        merged_pcd = o3d.geometry.PointCloud()
        merged_pcd.points = o3d.utility.Vector3dVector(np.concatenate(all_vertices, axis=0))
        merged_pcd.colors = o3d.utility.Vector3dVector(np.concatenate(all_colors, axis=0))
            
        logger.info(f"Merged point cloud has {len(merged_pcd.points)} points. Applying voxel downsample...")
        
        # Downsample to clean up overlap density
        final_pcd = merged_pcd.voxel_down_sample(voxel_size=PipelineConfig.VOXEL_SIZE_DOWNSAMPLE)
        
        logger.info(f"Final downsampled point cloud has {len(final_pcd.points)} points.")
        o3d.io.write_point_cloud(output_path, final_pcd)
        logger.info(f"Successfully saved fused digital twin to {output_path}")

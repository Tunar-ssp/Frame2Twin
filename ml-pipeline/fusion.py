import open3d as o3d
import numpy as np
import cv2
from . import config

class PointCloudBuilder:
    """
    Manages the 4-Phase reconstruction "Phase 4": Volumetric Scene Integration.
    Uses Scalable TSDF (Truncated Signed Distance Function) fusion for watertight meshes.
    """
    def __init__(self, voxel_size=config.TSDF_VOXEL_SIZE):
        self.voxel_size = voxel_size
        self.truncation = config.TSDF_TRUNCATION
        
        # Professional Scalable TSDF Volume
        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=self.voxel_size,
            sdf_trunc=self.truncation,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
        )

    def integrate_frame(self, rgb, depth, confidence, pose, intrinsics):
        """
        Integrates a single RGB-D frame into the global volume.
        Weights each pixel by its DA3 confidence to reduce noise.
        """
        # Convert to Open3D formats
        rgb_o3d = o3d.geometry.Image(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
        
        # Apply confidence mask to depth
        # Professional refinement: zeroing out low-confidence pixels prevents ghosting
        depth_masked = depth.copy()
        depth_masked[confidence < config.CONFIDENCE_THRESHOLD] = 0
        
        # 16-bit millimeter depth as expected by Open3D Integration
        depth_o3d = o3d.geometry.Image((depth_masked * 1000).astype(np.uint16))
        
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb_o3d, depth_o3d, 
            depth_scale=1000.0, depth_trunc=config.FAR, 
            convert_rgb_to_intensity=False
        )
        
        # TSDF expects the camera-to-world pose (inverted for integration internally)
        # Note: Open3D integration takes the extrinsic matrix (World-to-Camera)
        extrinsic = np.linalg.inv(pose)
        
        self.volume.integrate(rgbd, intrinsics, extrinsic)

    def get_point_cloud(self):
        """Extracts the high-density merged point cloud from the volume."""
        return self.volume.extract_point_cloud()

    def get_mesh(self):
        """Extracts the watertight triangle mesh from the volume."""
        mesh = self.volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        return mesh

    def save_cloud(self, path):
        pcd = self.get_point_cloud()
        o3d.io.write_point_cloud(path, pcd)

    def save_mesh(self, path):
        mesh = self.get_mesh()
        o3d.io.write_triangle_mesh(path, mesh)

def poisson_reconstruction(pcd, depth=config.POISSON_DEPTH):
    """
    Optional Phase: Provides a smoother surface mesh using the Screened Poisson algorithm.
    Better for artistic viewing than TSDF mesh in some sparse regions.
    """
    print(f"[Fusion] Running Screened Poisson Reconstruction (depth={depth})...")
    # Normals are required for Poisson
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    pcd.orient_normals_consistent_tangent_plane(10)
    
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    
    # Trim low-density regions (noise)
    vertices_to_remove = densities < np.quantile(densities, 0.02)
    mesh.remove_vertices_by_mask(vertices_to_remove)
    
    return mesh

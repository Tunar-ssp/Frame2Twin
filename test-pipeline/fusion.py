import numpy as np
import open3d as o3d
import logging
import config

logger = logging.getLogger("3D-Recon")

class PointCloudBuilder:
    """
    Volumetric Fusion Engine.
    Integrates multiple RGB-D frames into a single cohesive global TSDF volume.
    Extracts high-quality meshes and point clouds.
    """
    def __init__(self):
        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=config.TSDF_VOXEL_LENGTH,
            sdf_trunc=config.TSDF_SDF_TRUNC,
            color_type=config.TSDF_COLOR_TYPE
        )

    def integrate(self, color_rgb, depth_m, intrinsic, pose_c2w):
        """
        Integrates one RGB-D frame.
        color_rgb: [H, W, 3] uint8
        depth_m:   [H, W] float32 (meters)
        intrinsic: Open3D PinholeCameraIntrinsic
        pose_c2w:  4x4 camera-to-world matrix
        """
        try:
            # Validate input dimensions
            if color_rgb.shape[:2] != depth_m.shape:
                logger.error(f"Dimension mismatch: Color {color_rgb.shape[:2]} vs Depth {depth_m.shape}")
                return False

            # Pose sanity check (No singular matrices)
            if np.abs(np.linalg.det(pose_c2w)) < 1e-6:
                logger.error("Singular pose detected, skipping frame.")
                return False

            # Convert World-C2W to World-W2C for Open3D integration
            w2c = np.linalg.inv(pose_c2w)
            
            # Create Open3D RGBD image
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(color_rgb),
                o3d.geometry.Image(depth_m),
                depth_scale=1.0,
                depth_trunc=config.DEPTH_FAR_M,
                convert_rgb_to_intensity=False
            )
            
            # Integrate into volume
            self.volume.integrate(rgbd, intrinsic, w2c)
            return True
            
        except np.linalg.LinAlgError:
            logger.error("LinAlgError during pose inversion.")
            return False
        except Exception as e:
            logger.warning(f"Integration failed for a frame: {e}")
            return False

    def extract_point_cloud(self):
        """Extract a fused point cloud from the TSDF volume."""
        pcd = self.volume.extract_point_cloud()
        if pcd.is_empty():
            logger.warning("TSDF volume produced an empty point cloud.")
        return pcd

    def extract_mesh(self):
        """Extract a watertight triangle mesh from the TSDF volume."""
        mesh = self.volume.extract_triangle_mesh()
        if len(mesh.triangles) == 0:
            logger.warning("TSDF volume produced zero triangles.")
        mesh.compute_vertex_normals()
        return mesh

    def get_volume(self):
        """Access the raw TSDF volume."""
        return self.volume

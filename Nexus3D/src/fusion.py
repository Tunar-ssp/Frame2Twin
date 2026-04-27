"""
Fusion System for Nexus3D
=========================

TSDF (Truncated Signed Distance Field) volumetric fusion and
point cloud generation from depth maps and poses.
"""

import numpy as np
from typing import Optional, Tuple
from scipy.spatial.transform import Rotation
import trimesh
from src.logging_system import get_logger, increment_metric

logger = get_logger(__name__)


class TSDFVolume:
    """Truncated Signed Distance Field volume for depth fusion."""

    def __init__(
        self,
        voxel_size: float = 0.01,
        sdf_trunc: float = 0.05,
        volume_size: float = 5.0,
    ):
        """
        Initialize TSDF volume.

        Args:
            voxel_size: Size of each voxel in meters
            sdf_trunc: Truncation threshold
            volume_size: Size of volume cube in meters
        """
        self.voxel_size = voxel_size
        self.sdf_trunc = sdf_trunc
        self.volume_size = volume_size

        # Calculate grid dimensions
        self.grid_dims = int(volume_size / voxel_size)

        # TSDF and weight grids
        self.tsdf = np.zeros((self.grid_dims, self.grid_dims, self.grid_dims), dtype=np.float32)
        self.weight = np.zeros_like(self.tsdf)
        self.color = np.zeros((self.grid_dims, self.grid_dims, self.grid_dims, 3), dtype=np.uint8)

        logger.info(
            f"TSDF volume initialized: "
            f"{self.grid_dims**3 / 1e6:.1f}M voxels, "
            f"size: {volume_size}m x {volume_size}m x {volume_size}m"
        )

    def integrate(
        self,
        depth_map: np.ndarray,
        pose: np.ndarray,  # 4x4 transformation matrix
        camera_matrix: Optional[np.ndarray] = None,
        color_map: Optional[np.ndarray] = None,
        max_weight: float = 128.0,
    ) -> None:
        """
        Integrate a depth map into the TSDF volume.

        Args:
            depth_map: Depth map (H, W)
            pose: 4x4 camera pose matrix
            camera_matrix: Camera intrinsic matrix (3, 3)
            color_map: Optional color image (H, W, 3)
            max_weight: Maximum weight per voxel
        """
        try:
            # Default camera matrix if not provided (assumes centered at resolution/2)
            if camera_matrix is None:
                h, w = depth_map.shape
                fx = fy = max(h, w) / 2
                cx, cy = w / 2, h / 2
                camera_matrix = np.array([
                    [fx, 0, cx],
                    [0, fy, cy],
                    [0, 0, 1],
                ])

            # Get camera center
            camera_center = -pose[:3, :3].T @ pose[:3, 3]

            # Get voxel coordinates
            vox_coords = np.indices((self.grid_dims, self.grid_dims, self.grid_dims))
            vox_coords = np.stack([vox_coords[2], vox_coords[1], vox_coords[0]], axis=3)
            vox_coords = vox_coords.reshape(-1, 3)

            # Convert voxel coordinates to world coordinates
            world_coords = vox_coords * self.voxel_size - self.volume_size / 2

            # Transform to camera coordinates
            world_homo = np.hstack([world_coords, np.ones((len(world_coords), 1))])
            camera_coords = (pose @ world_homo.T).T[:, :3]

            # Project to image
            image_coords = (camera_matrix @ camera_coords.T).T
            image_coords = image_coords / (image_coords[:, 2:3] + 1e-6)
            image_coords = image_coords.astype(np.int32)

            # Get depth values at projected locations
            h, w = depth_map.shape
            valid_mask = (image_coords[:, 0] >= 0) & (image_coords[:, 0] < w) & \
                         (image_coords[:, 1] >= 0) & (image_coords[:, 1] < h) & \
                         (camera_coords[:, 2] > 0)

            valid_indices = np.where(valid_mask)[0]
            image_coords_valid = image_coords[valid_mask]
            camera_coords_valid = camera_coords[valid_mask]

            # Get depth at projected points
            depth_values = depth_map[image_coords_valid[:, 1], image_coords_valid[:, 0]]

            # Compute signed distance
            distance = depth_values - camera_coords_valid[:, 2]

            # Truncate
            distance = np.clip(distance, -self.sdf_trunc, self.sdf_trunc)

            # Update TSDF
            vox_indices = vox_coords[valid_indices]
            vox_int = vox_indices.astype(np.int32)

            for i, (x, y, z) in enumerate(vox_int):
                if 0 <= x < self.grid_dims and 0 <= y < self.grid_dims and 0 <= z < self.grid_dims:
                    old_tsdf = self.tsdf[z, y, x]
                    old_weight = self.weight[z, y, x]

                    new_weight = min(old_weight + 1, max_weight)
                    self.tsdf[z, y, x] = (old_tsdf * old_weight + distance[i]) / (new_weight + 1e-6)
                    self.weight[z, y, x] = new_weight

                    # Integrate color if available
                    if color_map is not None:
                        color = color_map[image_coords_valid[i, 1], image_coords_valid[i, 0]]
                        self.color[z, y, x] = color

            increment_metric("tsdf_integrations", 1)
            logger.debug(f"TSDF integrated: {len(valid_indices)} valid voxels")

        except Exception as e:
            logger.error(f"TSDF integration error: {e}")

    def extract_point_cloud(
        self,
        confidence_threshold: float = 16.0,
    ) -> np.ndarray:
        """
        Extract point cloud from TSDF volume.

        Args:
            confidence_threshold: Minimum weight for points

        Returns:
            Point cloud array (N, 3)
        """
        try:
            # Get voxels with sufficient confidence
            valid_voxels = self.weight >= confidence_threshold
            surface_voxels = valid_voxels & (np.abs(self.tsdf) < 0.5)

            # Get coordinates
            coords = np.argwhere(surface_voxels)
            if len(coords) == 0:
                logger.warning("No surface voxels found")
                return np.zeros((0, 3), dtype=np.float32)

            # Convert to world coordinates
            world_coords = coords * self.voxel_size - self.volume_size / 2
            world_coords = world_coords[:, [2, 1, 0]]  # Reorder to x, y, z

            logger.info(f"Extracted point cloud: {len(world_coords)} points")
            increment_metric("point_clouds_extracted", 1)

            return world_coords.astype(np.float32)

        except Exception as e:
            logger.error(f"Point cloud extraction error: {e}")
            return np.zeros((0, 3), dtype=np.float32)

    def extract_mesh(
        self,
        confidence_threshold: float = 16.0,
    ) -> Optional[trimesh.Trimesh]:
        """
        Extract mesh from TSDF volume using marching cubes.

        Args:
            confidence_threshold: Minimum weight for surface

        Returns:
            Trimesh object or None if failed
        """
        try:
            try:
                from skimage import measure
            except ImportError:
                logger.warning("scikit-image not available for mesh extraction")
                return None

            # Apply confidence threshold
            tsdf_filtered = np.copy(self.tsdf)
            tsdf_filtered[self.weight < confidence_threshold] = 1.0

            # Marching cubes
            vertices, faces, _, _ = measure.marching_cubes(
                -tsdf_filtered,
                level=0.0,
                spacing=(self.voxel_size, self.voxel_size, self.voxel_size),
            )

            # Shift to world coordinates
            vertices -= self.volume_size / 2

            # Create mesh
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

            logger.info(f"Extracted mesh: {len(vertices)} vertices, {len(faces)} faces")
            increment_metric("meshes_extracted", 1)

            return mesh

        except Exception as e:
            logger.error(f"Mesh extraction error: {e}")
            return None


class PointCloudFusion:
    """Simple point cloud fusion without TSDF."""

    def __init__(self, downsample_factor: int = 4):
        """
        Initialize point cloud fusion.

        Args:
            downsample_factor: Factor to downsample depth maps
        """
        self.downsample_factor = downsample_factor
        self.points = []
        self.colors = []

    def add_frame(
        self,
        depth_map: np.ndarray,
        pose: np.ndarray,
        camera_matrix: np.ndarray,
        color_map: Optional[np.ndarray] = None,
    ) -> None:
        """
        Add a depth frame to the point cloud.

        Args:
            depth_map: Depth map (H, W)
            pose: 4x4 camera pose
            camera_matrix: Camera intrinsic matrix
            color_map: Optional color image
        """
        try:
            # Downsample
            depth_down = depth_map[::self.downsample_factor, ::self.downsample_factor]
            h, w = depth_down.shape

            # Create coordinate grids
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            u = u * self.downsample_factor
            v = v * self.downsample_factor

            # Back-project to 3D
            x = (u - camera_matrix[0, 2]) * depth_down / camera_matrix[0, 0]
            y = (v - camera_matrix[1, 2]) * depth_down / camera_matrix[1, 1]
            z = depth_down

            # Stack into points
            points_cam = np.stack([x, y, z], axis=-1).reshape(-1, 3)

            # Transform to world coordinates
            points_homo = np.hstack([points_cam, np.ones((len(points_cam), 1))])
            points_world = (pose @ points_homo.T).T[:, :3]

            self.points.append(points_world)

            if color_map is not None:
                colors = color_map[::self.downsample_factor, ::self.downsample_factor]
                colors = colors.reshape(-1, 3)
                self.colors.append(colors)

            logger.debug(f"Added {len(points_world)} points to point cloud")

        except Exception as e:
            logger.error(f"Point cloud fusion error: {e}")

    def get_point_cloud(self) -> np.ndarray:
        """Get merged point cloud."""
        if not self.points:
            return np.zeros((0, 3), dtype=np.float32)
        return np.vstack(self.points).astype(np.float32)

    def save_ply(self, filepath: str) -> bool:
        """Save point cloud as PLY file."""
        try:
            points = self.get_point_cloud()
            if len(points) == 0:
                logger.warning("No points to save")
                return False

            # Create trimesh point cloud
            point_cloud = trimesh.PointCloud(vertices=points)
            point_cloud.export(filepath)

            logger.info(f"Saved point cloud to {filepath}")
            return True
        except Exception as e:
            logger.error(f"Error saving point cloud: {e}")
            return False

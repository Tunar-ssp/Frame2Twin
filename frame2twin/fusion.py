import open3d as o3d
import numpy as np
import cv2
from . import config


def unproject_rgbd_to_cloud(rgb, depth, pose, intrinsics, far_clip=None):
    """
    Pure stateless function: RGB-D frame → transformed Open3D PointCloud.

    No voxels, no TSDF, no accumulated state. Takes a single frame's RGB image,
    depth map, camera pose, and intrinsics, and returns a raw colored point cloud
    in world-space coordinates.

    Args:
        rgb:        numpy uint8 array (H, W, 3) in RGB order.
        depth:      numpy float32 array (H, W) in meters.
        pose:       4x4 numpy array — camera-to-world transform.
        intrinsics: Open3D PinholeCameraIntrinsic.
        far_clip:   Maximum depth to include (meters). Defaults to config.FAR.

    Returns:
        o3d.geometry.PointCloud with colors.
    """
    if far_clip is None:
        far_clip = config.FAR

    # Convert to Open3D image formats
    rgb_o3d = o3d.geometry.Image(rgb.astype(np.uint8))

    # Filter by confidence/depth validity — zero out anything beyond far clip
    depth_clean = depth.copy()
    depth_clean[depth_clean > far_clip] = 0
    depth_clean[depth_clean < config.NEAR] = 0

    # Open3D expects uint16 millimeter depth
    depth_o3d = o3d.geometry.Image((depth_clean * 1000).astype(np.uint16))

    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        rgb_o3d, depth_o3d,
        depth_scale=1000.0,
        depth_trunc=far_clip,
        convert_rgb_to_intensity=False
    )

    # Create point cloud in camera-local space
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsics)

    # Transform to world space using the camera pose
    pcd.transform(pose)

    return pcd


# ======================================================================
#  TSDF Volumetric Fusion
# ======================================================================

class TSDFVolumeBuilder:
    """
    TSDF (Truncated Signed Distance Function) Volumetric Fusion.

    Instead of naively stacking raw point clouds (which creates thick,
    noisy double-surfaces), TSDF probabilistically averages overlapping
    depth observations into a single clean, thin surface.

    Uses Open3D's ScalableTSDFVolume which dynamically allocates voxels
    only where geometry exists — RAM-efficient for large scenes.
    """

    def __init__(self, voxel_length=None, sdf_trunc=None):
        if voxel_length is None:
            voxel_length = config.TSDF_VOXEL_SIZE
        if sdf_trunc is None:
            sdf_trunc = config.TSDF_TRUNCATION

        self.voxel_length = voxel_length
        self.sdf_trunc = sdf_trunc
        self.frame_count = 0

        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_length,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )
        print(f"[TSDF] Initialized ScalableTSDFVolume "
              f"(voxel={voxel_length*100:.1f}cm, trunc={sdf_trunc*100:.1f}cm)")

    def integrate(self, rgb, depth, intrinsics, pose_c2w, confidence=None):
        """
        Integrate one RGB-D frame into the TSDF volume.

        Args:
            rgb:        numpy uint8 array (H, W, 3) in RGB order.
            depth:      numpy float32 array (H, W) in meters.
            intrinsics: Open3D PinholeCameraIntrinsic.
            pose_c2w:   4x4 numpy array — camera-to-world transform.
            confidence: Optional numpy float32 array (H, W) in [0, 1].
                        Pixels below DA3_CONF_THRESHOLD are zeroed out.
        """
        # Clean depth
        depth_clean = depth.copy()
        depth_clean[depth_clean > config.FAR] = 0
        depth_clean[depth_clean < config.NEAR] = 0

        # Confidence filtering — zero out low-confidence pixels
        if confidence is not None:
            depth_clean[confidence < config.DA3_CONF_THRESHOLD] = 0

        # Convert to Open3D formats
        rgb_o3d = o3d.geometry.Image(rgb.astype(np.uint8))
        depth_o3d = o3d.geometry.Image((depth_clean * 1000).astype(np.uint16))

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb_o3d, depth_o3d,
            depth_scale=1000.0,
            depth_trunc=config.FAR,
            convert_rgb_to_intensity=False
        )

        # TSDF expects world-to-camera (extrinsic), so invert the c2w pose
        T_w2c = np.linalg.inv(pose_c2w)

        self.volume.integrate(rgbd, intrinsics, T_w2c)
        self.frame_count += 1

    def extract_point_cloud(self):
        """Extract a clean, deduplicated point cloud from the TSDF volume."""
        print(f"[TSDF] Extracting point cloud from {self.frame_count} integrated frames...")
        pcd = self.volume.extract_point_cloud()
        print(f"[TSDF] Extracted {len(pcd.points):,} points")
        return pcd

    def extract_mesh(self):
        """Extract a triangle mesh from the TSDF volume."""
        print(f"[TSDF] Extracting mesh from {self.frame_count} integrated frames...")
        mesh = self.volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        print(f"[TSDF] Extracted mesh with {len(mesh.vertices):,} vertices, "
              f"{len(mesh.triangles):,} triangles")
        return mesh

    def reset(self):
        """Reset the volume for a new chunk."""
        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=self.voxel_length,
            sdf_trunc=self.sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )
        self.frame_count = 0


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

"""
Depth Fusion — TSDF Volumetric Integration and Point Cloud Generation.

Provides:
    - TSDFVolumeBuilder: Scalable volumetric fusion with progress tracking.
    - unproject_rgbd_to_cloud: Single-frame RGB-D unprojection.
    - poisson_reconstruction: Optional smooth mesh from point clouds.
"""

import open3d as o3d
import numpy as np
import cv2

from . import config
from .logger import log


def unproject_rgbd_to_cloud(rgb, depth, pose, intrinsics, far_clip=None):
    """
    Pure stateless function: RGB-D frame → transformed Open3D PointCloud.

    Args:
        rgb:        numpy uint8 array (H, W, 3) in RGB order.
        depth:      numpy float32 array (H, W) in meters.
        pose:       4×4 numpy array — camera-to-world transform.
        intrinsics: Open3D PinholeCameraIntrinsic.
        far_clip:   Maximum depth to include (meters).

    Returns:
        o3d.geometry.PointCloud with colors.
    """
    if far_clip is None:
        far_clip = config.FAR

    # Resize depth to intrinsic dimensions if needed (DA3 outputs at DA3_PROCESS_RES)
    target_size = (intrinsics.width, intrinsics.height)
    if depth.shape[1] != target_size[0] or depth.shape[0] != target_size[1]:
        depth = cv2.resize(depth, target_size, interpolation=cv2.INTER_LINEAR)

    # Resize RGB to match intrinsics if needed
    if rgb.shape[1] != target_size[0] or rgb.shape[0] != target_size[1]:
        rgb = cv2.resize(rgb, target_size, interpolation=cv2.INTER_LINEAR)

    rgb_o3d = o3d.geometry.Image(rgb.astype(np.uint8))

    depth_clean = depth.copy()
    depth_clean[depth_clean > far_clip] = 0
    depth_clean[depth_clean < config.NEAR] = 0

    depth_o3d = o3d.geometry.Image((depth_clean * 1000).astype(np.uint16))

    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        rgb_o3d, depth_o3d,
        depth_scale=1000.0,
        depth_trunc=far_clip,
        convert_rgb_to_intensity=False
    )

    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsics)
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
        log.info(f"[TSDF] Initialized ScalableTSDFVolume "
                 f"(voxel={voxel_length*100:.1f}cm, trunc={sdf_trunc*100:.1f}cm)")

    def integrate(self, rgb, depth, intrinsics, pose_c2w, confidence=None):
        """
        Integrate one RGB-D frame into the TSDF volume.

        Args:
            rgb:        numpy uint8 array (H, W, 3) in RGB order.
            depth:      numpy float32 array (H, W) in meters.
            intrinsics: Open3D PinholeCameraIntrinsic.
            pose_c2w:   4×4 numpy array — camera-to-world transform.
            confidence: Optional numpy float32 array (H, W) in [0, 1].
        """
        # Ensure dimensions match intrinsic parameters (DA3 outputs 518x294)
        target_size = (intrinsics.width, intrinsics.height)
        if depth.shape[1] != target_size[0] or depth.shape[0] != target_size[1]:
            depth = cv2.resize(depth, target_size, interpolation=cv2.INTER_LINEAR)

        if confidence is not None:
            if confidence.shape[1] != target_size[0] or confidence.shape[0] != target_size[1]:
                confidence = cv2.resize(confidence, target_size, interpolation=cv2.INTER_NEAREST)

        # Resize RGB to match intrinsics if needed
        if rgb.shape[1] != target_size[0] or rgb.shape[0] != target_size[1]:
            rgb = cv2.resize(rgb, target_size, interpolation=cv2.INTER_LINEAR)

        # Clean depth
        depth_clean = depth.copy()
        depth_clean[depth_clean > config.FAR] = 0
        depth_clean[depth_clean < config.NEAR] = 0
        depth_clean[np.isnan(depth_clean)] = 0
        depth_clean[np.isinf(depth_clean)] = 0

        # Confidence filtering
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

        # TSDF expects world-to-camera extrinsic
        T_w2c = np.linalg.inv(pose_c2w)

        self.volume.integrate(rgbd, intrinsics, T_w2c)
        self.frame_count += 1

    def extract_point_cloud(self):
        """Extract a clean, deduplicated point cloud from the TSDF volume."""
        log.info(f"[TSDF] Extracting point cloud from {self.frame_count} integrated frames...")
        pcd = self.volume.extract_point_cloud()
        log.info(f"[TSDF] Extracted {len(pcd.points):,} points")
        return pcd

    def extract_mesh(self):
        """Extract a triangle mesh from the TSDF volume."""
        log.info(f"[TSDF] Extracting mesh from {self.frame_count} integrated frames...")
        mesh = self.volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        log.info(f"[TSDF] Extracted mesh: {len(mesh.vertices):,} vertices, "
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


def poisson_reconstruction(pcd, depth=None):
    """
    Optional: Screened Poisson surface reconstruction for smooth meshes.
    """
    if depth is None:
        depth = config.POISSON_DEPTH

    log.info(f"[Fusion] Running Screened Poisson Reconstruction (depth={depth})...")

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    )
    pcd.orient_normals_consistent_tangent_plane(10)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth
    )

    # Trim low-density noise regions
    vertices_to_remove = densities < np.quantile(densities, 0.02)
    mesh.remove_vertices_by_mask(vertices_to_remove)

    log.info(f"[Fusion] Poisson mesh: {len(mesh.vertices):,} vertices, "
             f"{len(mesh.triangles):,} triangles")

    return mesh

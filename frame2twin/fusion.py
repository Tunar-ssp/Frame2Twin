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

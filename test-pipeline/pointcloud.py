import open3d as o3d
import numpy as np
import config

def create_point_cloud(color, depth, intrinsic, pose_c2w=None):
    """Create a point cloud from a single RGB-D frame."""
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(color),
        o3d.geometry.Image(depth),
        depth_scale=1.0,
        depth_trunc=config.DEPTH_FAR_M,
        convert_rgb_to_intensity=False
    )
    
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
        rgbd, intrinsic, np.eye(4) if pose_c2w is None else np.linalg.inv(pose_c2w)
    )
    return pcd

import open3d as o3d
import numpy as np
import cv2
from . import config

class RegistrationEngine:
    def __init__(self):
        self.sift = cv2.SIFT_create()
        self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        self.criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=1e-7, relative_rmse=1e-7, max_iteration=config.PGO_MAX_ITER
        )

    def extract_features(self, image_np):
        """Extracts SIFT features from a numpy image array (RGB)."""
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        return keypoints, descriptors

    def get_initial_transform(self, kps1, des1, kps2, des2, intrinsics):
        """
        Estimates an initial relative transformation between two frames using SIFT + RANSAC.
        Returns 4x4 relative pose and information matrix.
        """
        matches = self.matcher.knnMatch(des1, des2, k=2)
        
        # Lowe's ratio test
        good_matches = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)
        
        if len(good_matches) < 20:
            return None, None

        src_pts = np.float32([kps1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kps2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # Essential Matrix decomposition
        K = intrinsics.intrinsic_matrix
        E, mask = cv2.findEssentialMat(src_pts, dst_pts, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
        
        if E is None or E.shape != (3, 3):
            return None, None

        _, R, t, mask_pose = cv2.recoverPose(E, src_pts, dst_pts, K, mask=mask)
        
        # Build 4x4 matrix
        transform = np.eye(4)
        transform[:3, :3] = R
        transform[:3, 3] = t.flatten()
        
        # Info Matrix (Professional version: should be calculated based on feature covariance)
        # Placeholder for PGO
        info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
            o3d.geometry.PointCloud(), o3d.geometry.PointCloud(), 0.05, transform
        )
        
        return transform, info

    def refine_registration_colored(self, source, target, init_transform):
        """
        Performs multi-scale Colored Point Cloud Registration for pixel-perfect alignment.
        """
        if init_transform is None:
            init_transform = np.eye(4)

        current_transformation = init_transform
        
        # Professional Multi-Scale colored ICP
        voxel_radii = [config.VOXEL_SIZE * 2, config.VOXEL_SIZE, config.VOXEL_SIZE / 2]
        max_iters = [50, 30, 14]
        
        for radius, max_iter in zip(voxel_radii, max_iters):
            source_down = source.voxel_down_sample(radius)
            target_down = target.voxel_down_sample(radius)
            
            source_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30))
            target_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30))
            
            result = o3d.pipelines.registration.registration_colored_icp(
                source_down, target_down, radius, current_transformation,
                o3d.pipelines.registration.TransformationEstimationForColoredICP(),
                o3d.pipelines.registration.ICPConvergenceCriteria(
                    relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=max_iter
                )
            )
            current_transformation = result.transformation

        # Validate transformation
        if not self.validate_transform(current_transformation):
            return np.eye(4), 0.0

        return current_transformation, result.fitness

    def validate_transform(self, T):
        """
        Sanity checks for calculated transformations.
        1. Translation should not be physically impossible (>5m)
        2. Rotation should be reasonable (<90 degrees between consecutive frames)
        """
        translation = np.linalg.norm(T[:3, 3])
        if translation > 2.0: # 2 meters max between frames is plenty
            print(f"[Registration] WARNING: Rejected transform with suspicious translation: {translation:.2f}m")
            return False
        
        # Check rotation angle (trace method)
        trace = np.trace(T[:3, :3])
        angle = np.arccos(np.clip((trace - 1) / 2, -1.0, 1.0))
        if np.degrees(angle) > 45.0:
            print(f"[Registration] WARNING: Rejected transform with suspicious rotation: {np.degrees(angle):.2f}°")
            return False
            
        return True

def create_pcd_from_rgbd(rgb, depth, intrinsics):
    """Utility to create a colorized Open3D PointCloud"""
    rgb_o3d = o3d.geometry.Image(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
    depth_o3d = o3d.geometry.Image((depth * 1000).astype(np.uint16))
    
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        rgb_o3d, depth_o3d, 
        depth_scale=1000.0, depth_trunc=config.FAR, 
        convert_rgb_to_intensity=False
    )
    
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
        rgbd, intrinsics
    )
    pcd = pcd.voxel_down_sample(config.VOXEL_SIZE)
    return pcd

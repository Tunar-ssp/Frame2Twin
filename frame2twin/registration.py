import open3d as o3d
import numpy as np
import cv2
from abc import ABC, abstractmethod

class AbstractTracker(ABC):
    @abstractmethod
    def compute_relative_pose(self, curr_img, curr_depth, prev_img, prev_depth, intrinsics):
        pass

class DenseStreamTracker(AbstractTracker):
    """SOTA Strategy for Dense Videos & Live Webcams (Frames <5cm apart)"""
    def __init__(self):
        self.odo_option = o3d.pipelines.odometry.OdometryOption()
        self.odo_option.iteration_number_per_pyramid_level = o3d.utility.IntVector([20, 10, 5])
        self.odo_option.depth_diff_max = 0.5 

    def compute_relative_pose(self, curr_img, curr_depth, prev_img, prev_depth, intrinsics):
        # Convert depth from float32 meters → uint16 millimeters for Open3D
        curr_depth_mm = (curr_depth * 1000).astype(np.uint16)
        prev_depth_mm = (prev_depth * 1000).astype(np.uint16)

        c_rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(curr_img.astype(np.uint8)),
            o3d.geometry.Image(curr_depth_mm),
            depth_scale=1000.0, depth_trunc=10.0, convert_rgb_to_intensity=True)
        p_rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(prev_img.astype(np.uint8)),
            o3d.geometry.Image(prev_depth_mm),
            depth_scale=1000.0, depth_trunc=10.0, convert_rgb_to_intensity=True)
            
        success, transform, info = o3d.pipelines.odometry.compute_rgbd_odometry(
            c_rgbd, p_rgbd, intrinsics, np.eye(4),
            o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(),
            self.odo_option
        )
        return success, transform, info

class SparsePhotoTracker(AbstractTracker):
    """SOTA Strategy for Unstructured Photos (Wide Baseline)"""
    def __init__(self):
        self.sift = cv2.SIFT_create()
        # Use FLANN for faster/better SIFT matching
        index_params = dict(algorithm=1, trees=5) # FLANN_INDEX_KDTREE
        search_params = dict(checks=50)
        self.matcher = cv2.FlannBasedMatcher(index_params, search_params)

    def _backproject(self, keypoints, depth_map, K):
        """Converts 2D image keypoints to 3D points using depth."""
        obj_pts = []
        img_pts = []
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        h, w = depth_map.shape
        
        for kp in keypoints:
            u, v = int(kp.pt[0]), int(kp.pt[1])
            if 0 <= u < w and 0 <= v < h:
                z = depth_map[v, u]
                if z > 0.1 and z < 20.0: # Valid depth range
                    x = (u - cx) * z / fx
                    y = (v - cy) * z / fy
                    obj_pts.append([x, y, z])
                    img_pts.append([u, v])
                    
        return np.array(obj_pts, dtype=np.float32), np.array(img_pts, dtype=np.float32)

    def compute_relative_pose(self, curr_img, curr_depth, prev_img, prev_depth, intrinsics):
        # 1. Feature Extraction
        kp_curr, des_curr = self.sift.detectAndCompute(cv2.cvtColor(curr_img, cv2.COLOR_RGB2GRAY), None)
        kp_prev, des_prev = self.sift.detectAndCompute(cv2.cvtColor(prev_img, cv2.COLOR_RGB2GRAY), None)
        
        if des_curr is None or des_prev is None or len(des_curr) < 10 or len(des_prev) < 10:
            return False, np.eye(4), np.eye(6)

        # 2. Lowe's Ratio Match
        matches = self.matcher.knnMatch(des_curr, des_prev, k=2)
        good_matches = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)
        
        if len(good_matches) < 15:
            return False, np.eye(4), np.eye(6)

        # We are finding the pose of CURR relative to PREV.
        # So the "3D World" is the PREV frame's depth map.
        matched_kp_curr = [kp_curr[m.queryIdx] for m in good_matches]
        matched_kp_prev = [kp_prev[m.trainIdx] for m in good_matches]
        
        K = intrinsics.intrinsic_matrix
        
        # Backproject PREV keypoints to 3D using PREV depth map
        obj_pts_3d, valid_prev_img_pts = self._backproject(matched_kp_prev, prev_depth, K)
        
        # We need to filter curr_img_pts to only those that had valid 3D points in prev
        valid_curr_img_pts = []
        for i, kp in enumerate(matched_kp_prev):
            u, v = int(kp.pt[0]), int(kp.pt[1])
            z = prev_depth[v, u] if (0 <= u < prev_depth.shape[1] and 0 <= v < prev_depth.shape[0]) else 0
            if z > 0.1 and z < 20.0:
                valid_curr_img_pts.append(matched_kp_curr[i].pt)
                
        valid_curr_img_pts = np.array(valid_curr_img_pts, dtype=np.float32)
        
        if len(obj_pts_3d) < 10:
            return False, np.eye(4), np.eye(6)

        # 3. PnP Pose Estimation (Scale-Aware!)
        try:
            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj_pts_3d, valid_curr_img_pts, K, distCoeffs=None,
                flags=cv2.SOLVEPNP_SQPNP, iterationsCount=2000, reprojectionError=40.0
            )
        except Exception as e:
            print(f"[Tracker] solvePnPRansac threw exception: {e}")
            return False, np.eye(4), np.eye(6)
            
        inlier_count = len(inliers) if inliers is not None else 0
        print(f"[Tracker] SIFT KP: {len(kp_curr)}, Good Matches: {len(good_matches)}, 3D points: {len(obj_pts_3d)}, PnP Inliers: {inlier_count}")
        
        if not success or inliers is None or len(inliers) < 6:
            return False, np.eye(4), np.eye(6)

        # Convert to 4x4 transform
        R, _ = cv2.Rodrigues(rvec)
        transform = np.eye(4)
        transform[:3, :3] = R
        transform[:3, 3] = tvec.flatten()
        
        # PnP gives us world-to-camera. We want camera-to-world (relative to prev)
        transform = np.linalg.inv(transform)
        
        # Information matrix based on inlier count (more inliers = higher confidence)
        info = np.eye(6) * len(inliers)
        
        return True, transform, info

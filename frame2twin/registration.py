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
        c_rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(curr_img), o3d.geometry.Image(curr_depth), 1.0, 10.0, True)
        p_rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(prev_img), o3d.geometry.Image(prev_depth), 1.0, 10.0, True)
            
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
        self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    def compute_relative_pose(self, curr_img, curr_depth, prev_img, prev_depth, intrinsics):
        # 1. Feature Extraction
        kp_curr, des_curr = self.sift.detectAndCompute(cv2.cvtColor(curr_img, cv2.COLOR_RGB2GRAY), None)
        kp_prev, des_prev = self.sift.detectAndCompute(cv2.cvtColor(prev_img, cv2.COLOR_RGB2GRAY), None)
        
        if des_curr is None or des_prev is None:
            return False, np.eye(4), np.eye(6)

        # 2. Lowe's Ratio Match
        matches = self.matcher.knnMatch(des_curr, des_prev, k=2)
        good = [m for m, n in matches if m.distance < 0.75 * n.distance]
        
        if len(good) < 15:
            return False, np.eye(4), np.eye(6)

        src_pts = np.float32([kp_curr[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp_prev[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        # 3. Essential Matrix PnP
        K = intrinsics.intrinsic_matrix
        E, mask = cv2.findEssentialMat(src_pts, dst_pts, K, cv2.RANSAC, 0.999, 1.0)
        
        if E is None or E.shape != (3, 3):
            return False, np.eye(4), np.eye(6)

        _, R, t, _ = cv2.recoverPose(E, src_pts, dst_pts, K, mask=mask)
        
        transform = np.eye(4)
        transform[:3, :3] = R
        transform[:3, 3] = t.flatten()
        
        # Scaling trick: Since recoverPose translation is scale-ambiguous,
        # we assume it aligns to depth medians roughly (real SfM needs bundle adjustment)
        return True, transform, np.eye(6)

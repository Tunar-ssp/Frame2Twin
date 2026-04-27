"""
Alignment and Registration for Nexus3D (v2 - Professional)
==========================================================

Professional-grade alignment with:
- CRITICAL GLOBAL scale estimation (fixes garbage point clouds)
- Per-frame Umeyama alignment (for reference)
- Robust RANSAC registration
"""

import numpy as np
from typing import Tuple, List, Optional, Dict, Any
from scipy.spatial.transform import Rotation
from scipy.linalg import svd as scipy_svd
from src.logging_system import get_logger, increment_metric, record_metric

logger = get_logger(__name__)


class GlobalAligner:
    """
    CRITICAL: Global scale estimation from ALL COLMAP sparse points.
    
    This fixes the "garbage point cloud" problem by computing ONE scale factor
    that is applied consistently to ALL depth maps, instead of per-frame scaling.
    """

    @staticmethod
    def estimate_global_scale(
        colmap_sparse_points: np.ndarray,
        da3_depths: Dict[str, np.ndarray],
        camera_matrices: Dict[str, np.ndarray],
        camera_poses: Dict[str, np.ndarray],
        image_names: List[str],
        point_visibility: Optional[Dict] = None,
    ) -> float:
        """
        Estimate GLOBAL scale by aligning ALL sparse points at once.

        CRITICAL FOR METRIC RECONSTRUCTION:
        - Uses ALL COLMAP sparse points (10,000+ typically)
        - NOT per-frame RANSAC (only 50 points per frame, fragile)
        - Returns ONE scale for entire sequence
        - Mathematically robust (large sample size)

        Args:
            colmap_sparse_points: COLMAP 3D points (N, 3)
            da3_depths: Dict mapping image_name -> depth_map (H, W)
            camera_matrices: Dict mapping image_name -> intrinsics (3, 3)
            camera_poses: Dict mapping image_name -> 4x4 pose matrix
            image_names: List of image names
            point_visibility: (Optional) Dict with per-point visibility list

        Returns:
            Global scale factor (float)
        """
        try:
            logger.info(f"Estimating GLOBAL scale from {len(colmap_sparse_points)} sparse points...")

            projected_depths = []
            sparse_point_list = []

            # Project each COLMAP point into each image and get DA3 depth estimate
            for point_idx, point_3d in enumerate(colmap_sparse_points):
                for img_name in image_names:
                    if img_name not in da3_depths or img_name not in camera_matrices:
                        continue

                    K = camera_matrices[img_name]  # (3, 3)
                    pose = camera_poses[img_name]  # (4, 4)
                    depth_map = da3_depths[img_name]  # (H, W)

                    # Project 3D point to image
                    point_cam = pose[:3, :3] @ point_3d + pose[:3, 3]

                    if point_cam[2] < 0.01:  # Behind camera
                        continue

                    # Project to 2D
                    pixel = K @ point_cam / point_cam[2]
                    u, v = int(pixel[0]), int(pixel[1])

                    # Check bounds
                    H, W = depth_map.shape
                    if 0 <= u < W and 0 <= v < H:
                        # Get DA3 depth estimate at this pixel
                        da3_depth = depth_map[v, u]

                        if 0 < da3_depth < 100:  # Reasonable depth range
                            # Ground truth: COLMAP distance
                            colmap_depth = point_cam[2]

                            # Scale ratio
                            scale = colmap_depth / da3_depth

                            if 0.5 < scale < 2.0:  # Filter extreme outliers
                                projected_depths.append(scale)
                                sparse_point_list.append(point_3d)

            if len(projected_depths) < 100:
                logger.warning(
                    f"Only {len(projected_depths)} valid projections. "
                    f"Using median as robust estimator"
                )

            if len(projected_depths) == 0:
                logger.error("No valid point projections found!")
                return 1.0

            # Robust scale estimation
            projected_depths = np.array(projected_depths)

            # Remove outliers (median absolute deviation)
            median = np.median(projected_depths)
            mad = np.median(np.abs(projected_depths - median))
            outlier_threshold = median + 3.0 * mad  # 3-sigma

            inliers = projected_depths < outlier_threshold
            inlier_ratio = np.sum(inliers) / len(projected_depths)

            if inlier_ratio < 0.3:
                logger.warning(
                    f"Low inlier ratio ({inlier_ratio:.1%}). "
                    f"Reconstruction may have problems."
                )

            global_scale = np.median(projected_depths[inliers])

            logger.info(
                f"✓ GLOBAL scale estimated: {global_scale:.4f} "
                f"({np.sum(inliers)}/{len(projected_depths)} inliers, "
                f"{inlier_ratio:.1%})"
            )

            # Log scale consistency
            scale_std = np.std(projected_depths[inliers])
            scale_cv = scale_std / (global_scale + 1e-6)  # Coefficient of variation
            logger.info(f"  Scale std: {scale_std:.4f}, CV: {scale_cv:.1%}")

            record_metric("global_scale", global_scale)
            record_metric("scale_std", scale_std)
            record_metric("scale_inlier_ratio", inlier_ratio)

            return global_scale

        except Exception as e:
            logger.error(f"Global scale estimation error: {e}", exc_info=True)
            return 1.0

    @staticmethod
    def apply_global_scale(
        depth_maps: Dict[str, np.ndarray],
        scale: float,
    ) -> Dict[str, np.ndarray]:
        """
        Apply ONE global scale to all depth maps.

        Args:
            depth_maps: Dict mapping image_name -> depth_map (H, W)
            scale: Global scale factor

        Returns:
            Dict of scaled depth maps
        """
        scaled_depths = {}

        for img_name, depth_map in depth_maps.items():
            scaled_depths[img_name] = depth_map * scale
            logger.debug(f"{img_name}: scaled by {scale:.4f}")

        logger.info(f"✓ Applied global scale {scale:.4f} to {len(depth_maps)} depth maps")
        increment_metric("depth_maps_scaled", len(depth_maps))

        return scaled_depths


class UmeyamaAligner:
    """Rigid Sim(3) alignment using Umeyama's method."""

    @staticmethod
    def align_points(
        source_points: np.ndarray,
        target_points: np.ndarray,
        estimate_scale: bool = True,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        """
        Align two point clouds using Umeyama's method.

        Args:
            source_points: Source points (N, 3)
            target_points: Target points (N, 3)
            estimate_scale: Whether to estimate scale

        Returns:
            (4x4 transformation matrix, scale, centroid translation)
        """
        if len(source_points) < 3 or len(target_points) < 3:
            logger.warning("Insufficient points for alignment")
            return np.eye(4), 1.0, np.zeros(3)

        if len(source_points) != len(target_points):
            logger.warning("Point counts don't match")
            return np.eye(4), 1.0, np.zeros(3)

        try:
            # Compute centroids
            source_centroid = np.mean(source_points, axis=0)
            target_centroid = np.mean(target_points, axis=0)

            # Center points
            source_centered = source_points - source_centroid
            target_centered = target_points - target_centroid

            # Compute covariance matrix
            H = source_centered.T @ target_centered

            # SVD
            U, S, Vt = scipy_svd(H)
            R = Vt.T @ U.T

            # Ensure proper rotation (det(R) > 0)
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1
                R = Vt.T @ U.T

            # Compute scale if needed
            if estimate_scale:
                source_norm = np.sum(source_centered * source_centered)
                target_norm = np.sum(target_centered * target_centered)
                scale = np.sqrt(target_norm / (source_norm + 1e-10))
            else:
                scale = 1.0

            # Compute translation
            t = target_centroid - scale * R @ source_centroid

            # Build 4x4 transformation
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = t
            T[:3, :3] *= scale

            logger.debug(
                f"Alignment computed: scale={scale:.4f}, "
                f"rotation_det={np.linalg.det(R):.4f}"
            )
            increment_metric("alignments_computed", 1)
            record_metric("alignment_scale", scale)

            return T, scale, t

        except Exception as e:
            logger.error(f"Alignment error: {e}")
            return np.eye(4), 1.0, np.zeros(3)

    @staticmethod
    def compute_scale_from_correspondences(
        source_points: np.ndarray,
        target_points: np.ndarray,
        outlier_threshold: float = 0.1,
    ) -> float:
        """
        Estimate scale from point correspondences using robust statistics.

        Args:
            source_points: Source points (N, 3)
            target_points: Target points (N, 3)
            outlier_threshold: Fraction of outliers to tolerate

        Returns:
            Estimated scale factor
        """
        if len(source_points) < 3:
            return 1.0

        try:
            # Compute distances in both spaces
            source_distances = np.linalg.norm(source_points, axis=1)
            target_distances = np.linalg.norm(target_points, axis=1)

            # Avoid division by zero
            source_distances = np.maximum(source_distances, 1e-6)

            # Scale ratios
            scales = target_distances / source_distances

            # Robust mean (trim outliers)
            num_outliers = int(len(scales) * outlier_threshold)
            sorted_scales = np.sort(scales)
            valid_scales = sorted_scales[num_outliers:-num_outliers]

            if len(valid_scales) > 0:
                scale = np.median(valid_scales)
            else:
                scale = np.median(scales)

            logger.debug(f"Scale estimate: {scale:.4f}")
            return scale

        except Exception as e:
            logger.error(f"Scale estimation error: {e}")
            return 1.0


class RANSACRegistration:
    """RANSAC-based robust point cloud registration."""

    def __init__(
        self,
        max_iterations: int = 5000,
        inlier_threshold: float = 0.1,
        confidence: float = 0.99,
    ):
        """
        Initialize RANSAC registration.

        Args:
            max_iterations: Maximum RANSAC iterations
            inlier_threshold: Distance threshold for inliers
            confidence: Desired confidence level
        """
        self.max_iterations = max_iterations
        self.inlier_threshold = inlier_threshold
        self.confidence = confidence

    def register(
        self,
        source: np.ndarray,
        target: np.ndarray,
    ) -> Tuple[np.ndarray, float, List[bool]]:
        """
        Register point clouds using RANSAC.

        Args:
            source: Source point cloud (N, 3)
            target: Target point cloud (N, 3)

        Returns:
            (transformation_matrix, inlier_ratio, inlier_mask)
        """
        if len(source) < 4 or len(target) < 4:
            logger.warning("Insufficient points for RANSAC")
            return np.eye(4), 0.0, np.zeros(len(source), dtype=bool)

        best_T = np.eye(4)
        best_inliers = np.zeros(len(source), dtype=bool)
        best_inlier_count = 0

        try:
            for iteration in range(self.max_iterations):
                # Sample minimum set
                indices = np.random.choice(len(source), 3, replace=False)
                sample_source = source[indices]
                sample_target = target[indices]

                # Compute transformation
                T, scale, _ = UmeyamaAligner.align_points(
                    sample_source, sample_target
                )

                # Apply transformation
                transformed = (T[:3, :3] @ source.T).T + T[:3, 3]

                # Count inliers
                distances = np.linalg.norm(transformed - target, axis=1)
                inliers = distances < self.inlier_threshold
                inlier_count = np.sum(inliers)

                if inlier_count > best_inlier_count:
                    best_inlier_count = inlier_count
                    best_T = T
                    best_inliers = inliers

                # Early termination if good solution found
                inlier_ratio = inlier_count / len(source)
                if inlier_ratio > 0.8:
                    logger.debug(f"Good alignment found at iteration {iteration}")
                    break

            inlier_ratio = best_inlier_count / len(source)
            logger.info(
                f"RANSAC registration: "
                f"{best_inlier_count}/{len(source)} inliers ({inlier_ratio:.1%})"
            )
            increment_metric("ransac_registrations", 1)
            record_metric("registrations_inlier_ratio", inlier_ratio)

            return best_T, inlier_ratio, best_inliers

        except Exception as e:
            logger.error(f"RANSAC error: {e}")
            return np.eye(4), 0.0, np.zeros(len(source), dtype=bool)

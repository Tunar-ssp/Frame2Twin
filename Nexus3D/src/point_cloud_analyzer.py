"""
Point Cloud Quality Logger for Nexus3D
=======================================

Professional logging and analysis of point cloud reconstruction quality.
Tracks metrics that indicate whether output is "garbage cloud" or good reconstruction.
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
from src.logging_system import get_logger, record_metric, increment_metric

logger = get_logger(__name__)


class PointCloudAnalyzer:
    """Analyze and log point cloud quality metrics."""

    @staticmethod
    def analyze_point_cloud(
        points: np.ndarray,
        colors: Optional[np.ndarray] = None,
        name: str = "cloud",
    ) -> Dict[str, float]:
        """
        Comprehensive point cloud analysis.

        Logs metrics to detect:
        - Garbage clouds (random points everywhere)
        - Structural coherence (organized surfaces)
        - Scale consistency
        - Outlier contamination

        Args:
            points: Point cloud (N, 3)
            colors: Optional point colors (N, 3)
            name: Cloud identifier for logging

        Returns:
            Dictionary of metrics
        """
        try:
            logger.info(f"Analyzing point cloud: {name}")
            logger.info(f"  Points: {len(points)}")

            metrics = {}

            # 1. BASIC STATISTICS
            if len(points) == 0:
                logger.error("Empty point cloud")
                return metrics

            mean = np.mean(points, axis=0)
            std = np.std(points, axis=0)
            bounds = np.ptp(points, axis=0)  # Peak-to-peak

            logger.info(f"  Mean: {mean}")
            logger.info(f"  Std: {std}")
            logger.info(f"  Bounds: {bounds}")

            metrics["mean"] = float(np.mean(mean))
            metrics["std"] = float(np.mean(std))
            metrics["bounds"] = float(np.mean(bounds))
            record_metric(f"{name}_mean", float(np.mean(mean)))
            record_metric(f"{name}_std", float(np.mean(std)))

            # 2. STRUCTURAL COHERENCE
            # Good clouds have low std in one direction (surface normal)
            std_ratio = np.min(std) / (np.max(std) + 1e-6)
            logger.info(f"  Std ratio (min/max): {std_ratio:.4f}")

            if std_ratio < 0.05:
                logger.warning("  ✗ Very flat distribution (may be garbage or extreme compression)")
            elif std_ratio > 0.3:
                logger.info("  ✓ Good structural variation")

            metrics["std_ratio"] = float(std_ratio)
            record_metric(f"{name}_std_ratio", std_ratio)

            # 3. OUTLIER DETECTION (Isolation Forest style)
            distances = np.linalg.norm(points - mean, axis=1)
            median_dist = np.median(distances)
            mad = np.median(np.abs(distances - median_dist))

            outlier_threshold = median_dist + 3.0 * mad
            outliers = distances > outlier_threshold
            outlier_ratio = np.sum(outliers) / len(points)

            logger.info(f"  Outliers: {np.sum(outliers)}/{len(points)} ({outlier_ratio:.1%})")

            if outlier_ratio > 0.2:
                logger.warning(f"  ⚠ High outlier ratio ({outlier_ratio:.1%}) indicates garbage points")
            elif outlier_ratio < 0.01:
                logger.info(f"  ✓ Clean point cloud (outlier ratio: {outlier_ratio:.1%})")

            metrics["outlier_ratio"] = float(outlier_ratio)
            record_metric(f"{name}_outlier_ratio", outlier_ratio)

            # 4. DENSITY ANALYSIS (k-NN distances)
            PointCloudAnalyzer._analyze_density(points, name, metrics)

            # 5. SURFACE SMOOTHNESS (Laplacian spectrum)
            PointCloudAnalyzer._analyze_surface_smoothness(points, name, metrics)

            # 6. COLOR STATISTICS (if provided)
            if colors is not None and len(colors) > 0:
                PointCloudAnalyzer._analyze_colors(colors, name, metrics)

            logger.info(f"✓ Analysis complete: {name}")
            increment_metric(f"{name}_analyzed", 1)

            return metrics

        except Exception as e:
            logger.error(f"Error analyzing point cloud: {e}", exc_info=True)
            return {}

    @staticmethod
    def _analyze_density(
        points: np.ndarray,
        name: str,
        metrics: Dict,
    ) -> None:
        """Analyze point cloud density."""
        try:
            # Sample for speed (use 1000 points max)
            sample_size = min(1000, len(points))
            if sample_size < len(points):
                indices = np.random.choice(len(points), sample_size, replace=False)
                sample = points[indices]
            else:
                sample = points

            # Compute k-NN distances (k=5)
            from scipy.spatial.distance import cdist

            k = 5
            distances = cdist(sample, sample)

            nn_distances = []
            for i in range(len(sample)):
                dists = np.sort(distances[i])[1:k+1]
                nn_distances.append(np.mean(dists))

            nn_distances = np.array(nn_distances)
            nn_mean = np.mean(nn_distances)
            nn_std = np.std(nn_distances)
            nn_cv = nn_std / (nn_mean + 1e-6)

            logger.info(f"  k-NN distance (mean): {nn_mean:.6f}m")
            logger.info(f"  k-NN CV: {nn_cv:.3f}")

            if nn_cv > 0.5:
                logger.warning(f"  ⚠ Irregular density (CV={nn_cv:.3f})")
            elif nn_cv < 0.2:
                logger.info(f"  ✓ Uniform density (CV={nn_cv:.3f})")

            metrics["nn_distance_cv"] = float(nn_cv)
            record_metric(f"{name}_nn_cv", nn_cv)

        except Exception as e:
            logger.debug(f"Could not analyze density: {e}")

    @staticmethod
    def _analyze_surface_smoothness(
        points: np.ndarray,
        name: str,
        metrics: Dict,
    ) -> None:
        """Analyze surface smoothness using curvature."""
        try:
            # PCA on local neighborhoods
            from scipy.linalg import svd as scipy_svd

            # Sample for speed
            sample_size = min(500, len(points))
            indices = np.random.choice(len(points), sample_size, replace=False)
            sample = points[indices]

            # Compute local curvature (via PCA on k=10 neighbors)
            from scipy.spatial.distance import cdist

            k = 10
            distances = cdist(sample, sample)

            curvatures = []
            for i in range(len(sample)):
                neighbors_idx = np.argsort(distances[i])[:k+1]
                neighbors = sample[neighbors_idx]

                centered = neighbors - neighbors.mean(axis=0)
                try:
                    U, S, Vt = scipy_svd(centered)
                    # Smallest singular value / largest = curvature
                    curvature = S[-1] / (S[0] + 1e-6)
                    curvatures.append(curvature)
                except:
                    pass

            if curvatures:
                curvatures = np.array(curvatures)
                logger.info(f"  Mean local curvature: {np.mean(curvatures):.4f}")

                if np.mean(curvatures) > 0.5:
                    logger.warning(f"  ⚠ High curvature - may be noisy")
                elif np.mean(curvatures) < 0.1:
                    logger.info(f"  ✓ Smooth surfaces")

                metrics["curvature"] = float(np.mean(curvatures))
                record_metric(f"{name}_curvature", np.mean(curvatures))

        except Exception as e:
            logger.debug(f"Could not analyze surface smoothness: {e}")

    @staticmethod
    def _analyze_colors(
        colors: np.ndarray,
        name: str,
        metrics: Dict,
    ) -> None:
        """Analyze color consistency."""
        try:
            mean_color = np.mean(colors, axis=0)
            std_color = np.std(colors, axis=0)

            logger.info(f"  Mean color: RGB{tuple(mean_color.astype(int))}")
            logger.info(f"  Std color: {np.mean(std_color):.1f}")

            metrics["mean_color"] = float(np.mean(mean_color))
            record_metric(f"{name}_color_std", np.mean(std_color))

        except Exception as e:
            logger.debug(f"Could not analyze colors: {e}")

    @staticmethod
    def log_reconstruction_quality(
        colmap_points: np.ndarray,
        da3_depths: Dict[str, np.ndarray],
        camera_matrices: Dict[str, np.ndarray],
        scale_factor: float,
        name: str = "reconstruction",
    ) -> Dict[str, float]:
        """
        Log overall reconstruction quality based on alignment.

        Args:
            colmap_points: COLMAP sparse points (N, 3)
            da3_depths: Depth maps (image_name -> (H, W))
            camera_matrices: Camera intrinsics (image_name -> (3, 3))
            scale_factor: Global scale factor
            name: Reconstruction identifier

        Returns:
            Quality metrics dictionary
        """
        try:
            logger.info(f"Evaluating reconstruction quality: {name}")
            logger.info(f"  COLMAP points: {len(colmap_points)}")
            logger.info(f"  Depth maps: {len(da3_depths)}")
            logger.info(f"  Global scale: {scale_factor:.4f}")

            metrics = {
                "num_colmap_points": len(colmap_points),
                "num_depth_maps": len(da3_depths),
                "scale_factor": scale_factor,
            }

            # Check if scale is reasonable (should be close to 1.0)
            if 0.8 < scale_factor < 1.2:
                logger.info(f"  ✓ Scale factor reasonable ({scale_factor:.4f})")
                record_metric(f"{name}_scale_valid", 1)
            else:
                logger.warning(f"  ⚠ Scale factor suspicious ({scale_factor:.4f})")
                logger.warning(f"    This indicates misalignment between COLMAP and DA3")
                record_metric(f"{name}_scale_valid", 0)

            increment_metric(f"{name}_evaluated", 1)
            return metrics

        except Exception as e:
            logger.error(f"Error evaluating reconstruction quality: {e}", exc_info=True)
            return {}

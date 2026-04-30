"""
COLMAP Integration for Nexus3D
==============================

Global Structure-from-Motion pipeline using COLMAP for camera pose
estimation and sparse point cloud generation.
"""

import subprocess
import json
import os
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
from src.logging_system import get_logger, increment_metric

logger = get_logger(__name__)


class COLMAPRunner:
    """Interface to COLMAP SfM pipeline."""

    def __init__(self, colmap_bin: str = "colmap"):
        """
        Initialize COLMAP runner.

        Args:
            colmap_bin: Path to colmap binary
        """
        self.colmap_bin = colmap_bin
        self._verify_installation()

    def _verify_installation(self) -> bool:
        """Verify COLMAP is installed and accessible."""
        try:
            # Set Qt to offscreen to avoid GUI conflicts with OpenCV
            env = os.environ.copy()
            env["QT_QPA_PLATFORM"] = "offscreen"
            result = subprocess.run(
                [self.colmap_bin, "-h"],
                capture_output=True,
                timeout=5,
                env=env,
            )
            logger.info("COLMAP found and verified")
            return True
        except FileNotFoundError:
            logger.warning(f"COLMAP binary not found at {self.colmap_bin}")
            return False
        except Exception as e:
            logger.error(f"Error verifying COLMAP: {e}")
            return False

    def extract_features(
        self,
        image_dir: str,
        database_path: str,
        camera_model: str = "SIMPLE_PINHOLE",
        num_threads: int = 4,
    ) -> bool:
        """
        Extract features from images using COLMAP.

        Args:
            image_dir: Directory containing images
            database_path: Path to COLMAP database
            camera_model: Camera model (SIMPLE_PINHOLE, PINHOLE, OPENCV, etc.)
            num_threads: Number of threads to use

        Returns:
            Success status
        """
        try:
            cmd = [
                self.colmap_bin,
                "feature_extractor",
                "--database_path", database_path,
                "--image_path", image_dir,
                "--ImageReader.camera_model", camera_model,
                "--SiftExtraction.num_threads", str(num_threads),
                "--SiftExtraction.use_gpu", "1",
            ]

            # Set Qt to offscreen to avoid GUI conflicts
            env = os.environ.copy()
            env["QT_QPA_PLATFORM"] = "offscreen"

            logger.info(f"COLMAP: Extracting features from {image_dir}...")
            
            # Stream output in real-time for progress visibility
            process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, 
                text=True, env=env
            )
            
            for line in process.stdout:
                line = line.strip()
                if line and not line.startswith('Qt:'):  # Skip Qt warnings
                    logger.debug(f"COLMAP: {line}")
            
            process.wait()
            
            if process.returncode != 0:
                logger.error(f"COLMAP feature extraction failed (code {process.returncode})")
                return False

            logger.info("COLMAP: Feature extraction done")
            increment_metric("colmap_features_extracted", 1)
            return True
        except Exception as e:
            logger.error(f"Feature extraction error: {e}")
            return False

    def match_features(
        self,
        database_path: str,
        num_threads: int = 4,
    ) -> bool:
        """
        Match features between images.

        Args:
            database_path: Path to COLMAP database
            num_threads: Number of threads to use

        Returns:
            Success status
        """
        try:
            cmd = [
                self.colmap_bin,
                "exhaustive_matcher",
                "--database_path", database_path,
                "--SiftMatching.num_threads", str(num_threads),
                "--SiftMatching.use_gpu", "1",
            ]

            # Set Qt to offscreen to avoid GUI conflicts
            env = os.environ.copy()
            env["QT_QPA_PLATFORM"] = "offscreen"

            logger.info("COLMAP: Matching features...")
            process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, env=env
            )
            for line in process.stdout:
                line = line.strip()
                if line and not line.startswith('Qt:'):
                    logger.debug(f"COLMAP: {line}")
            process.wait()
            
            if process.returncode != 0:
                logger.error(f"COLMAP feature matching failed (code {process.returncode})")
                return False

            logger.info("COLMAP: Feature matching done")
            increment_metric("colmap_features_matched", 1)
            return True
        except Exception as e:
            logger.error(f"Feature matching error: {e}")
            return False

    def bundle_adjustment(
        self,
        database_path: str,
        sparse_model_dir: str,
        image_dir: str,
        num_threads: int = 4,
    ) -> bool:
        """
        Run bundle adjustment (incremental SfM).

        Args:
            database_path: Path to COLMAP database
            sparse_model_dir: Output directory for sparse model
            image_dir: Directory containing input images
            num_threads: Number of threads to use

        Returns:
            Success status
        """
        try:
            Path(sparse_model_dir).mkdir(parents=True, exist_ok=True)

            cmd = [
                self.colmap_bin,
                "mapper",
                "--database_path", database_path,
                "--image_path", image_dir,
                "--output_path", sparse_model_dir,
                "--Mapper.num_threads", str(num_threads),
                "--Mapper.ba_global_function_tolerance", "1e-6",
            ]

            # Set Qt to offscreen to avoid GUI conflicts
            env = os.environ.copy()
            env["QT_QPA_PLATFORM"] = "offscreen"

            logger.info("COLMAP: Running bundle adjustment (this may take several minutes)...")
            process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, env=env
            )
            for line in process.stdout:
                line = line.strip()
                if line and not line.startswith('Qt:') and 'iteration' in line.lower():
                    logger.info(f"COLMAP: {line}")  # Log iteration progress at INFO level
                elif line and not line.startswith('Qt:'):
                    logger.debug(f"COLMAP: {line}")
            process.wait()
            
            if process.returncode != 0:
                logger.error(f"COLMAP bundle adjustment failed (code {process.returncode})")
                return False

            logger.info("COLMAP: Bundle adjustment done")
            increment_metric("colmap_bundle_adjustment", 1)
            return True
        except Exception as e:
            logger.error(f"Bundle adjustment error: {e}")
            return False

    def export_model(
        self,
        sparse_model_dir: str,
        output_txt_dir: str,
    ) -> bool:
        """
        Export model to text format.

        Args:
            sparse_model_dir: Path to sparse model
            output_txt_dir: Output directory for text format

        Returns:
            Success status
        """
        try:
            Path(output_txt_dir).mkdir(parents=True, exist_ok=True)

            cmd = [
                self.colmap_bin,
                "model_converter",
                "--input_path", sparse_model_dir,
                "--output_path", output_txt_dir,
                "--output_type", "TXT",
            ]

            # Set Qt to offscreen to avoid GUI conflicts
            env = os.environ.copy()
            env["QT_QPA_PLATFORM"] = "offscreen"

            logger.info("Exporting model to text format")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)

            if result.returncode != 0:
                logger.error(f"COLMAP export failed: {result.stderr}")
                return False

            logger.info("Model export completed")
            return True
        except Exception as e:
            logger.error(f"Model export error: {e}")
            return False

    def get_cameras(self, sparse_model_dir: str) -> Dict[str, Any]:
        """
        Get camera parameters from reconstructed model.

        Args:
            sparse_model_dir: Path to sparse model

        Returns:
            Dictionary of camera parameters
        """
        cameras_file = Path(sparse_model_dir) / "cameras.txt"
        cameras = {}

        try:
            with open(cameras_file) as f:
                for line in f:
                    if line.startswith("#"):
                        continue
                    parts = line.strip().split()
                    if len(parts) >= 8:
                        camera_id = int(parts[0])
                        model = parts[1]
                        width, height = int(parts[2]), int(parts[3])
                        params = [float(p) for p in parts[4:]]

                        cameras[camera_id] = {
                            "model": model,
                            "width": width,
                            "height": height,
                            "params": params,
                        }

            logger.info(f"Loaded {len(cameras)} camera(s)")
            return cameras
        except Exception as e:
            logger.error(f"Error reading cameras: {e}")
            return {}

    def get_poses(self, sparse_model_dir: str) -> Dict[str, np.ndarray]:
        """
        Get camera poses from reconstructed model.

        Args:
            sparse_model_dir: Path to sparse model

        Returns:
            Dictionary of image_name -> 4x4 pose matrix
        """
        images_file = Path(sparse_model_dir) / "images.txt"
        poses = {}

        try:
            with open(images_file) as f:
                lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]

                for i in range(0, len(lines), 2):
                    if i + 1 >= len(lines):
                        break

                    parts = lines[i].split()
                    image_name = parts[4]
                    qw, qx, qy, qz = [float(p) for p in parts[:4]]
                    tx, ty, tz = [float(p) for p in parts[-3:]]

                    # Quaternion to rotation matrix
                    R = self._quat_to_rot(qw, qx, qy, qz)
                    t = np.array([tx, ty, tz])

                    # 4x4 pose matrix
                    pose = np.eye(4)
                    pose[:3, :3] = R
                    pose[:3, 3] = t

                    poses[image_name] = pose

            logger.info(f"Loaded {len(poses)} pose(s)")
            return poses
        except Exception as e:
            logger.error(f"Error reading poses: {e}")
            return {}

    @staticmethod
    def _quat_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
        """Convert quaternion to rotation matrix."""
        # Normalize quaternion
        norm = np.sqrt(qw**2 + qx**2 + qy**2 + qz**2)
        qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm

        # Quaternion to rotation matrix
        R = np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy)],
            [2*(qx*qy + qw*qz), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)],
            [2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1 - 2*(qx**2 + qy**2)],
        ])
        return R

    def validate_reconstruction(self, sparse_model_dir: str) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate COLMAP reconstruction output.

        Args:
            sparse_model_dir: Path to sparse model directory

        Returns:
            (is_valid, diagnostics dict)
        """
        sparse_path = Path(sparse_model_dir)
        diagnostics = {
            "valid": False,
            "cameras_found": False,
            "images_found": False,
            "points_found": False,
            "num_cameras": 0,
            "num_images": 0,
            "num_points": 0,
            "avg_track_length": 0.0,
        }

        try:
            # Check for required files
            cameras_file = sparse_path / "cameras.txt"
            images_file = sparse_path / "images.txt"
            points_file = sparse_path / "points3D.txt"

            if not cameras_file.exists():
                logger.error(f"Missing cameras.txt in {sparse_model_dir}")
                return False, diagnostics

            if not images_file.exists():
                logger.error(f"Missing images.txt in {sparse_model_dir}")
                return False, diagnostics

            if not points_file.exists():
                logger.warning(f"Missing points3D.txt in {sparse_model_dir} (sparse model may be incomplete)")

            diagnostics["cameras_found"] = True
            diagnostics["images_found"] = True

            # Count images and cameras
            with open(images_file) as f:
                images = [l.strip() for l in f if l.strip() and not l.startswith("#")]
                diagnostics["num_images"] = len(images) // 2  # Images file has 2 lines per image

            with open(cameras_file) as f:
                cameras = [l.strip() for l in f if l.strip() and not l.startswith("#")]
                diagnostics["num_cameras"] = len(cameras)

            # Count points and compute track length
            if points_file.exists():
                with open(points_file) as f:
                    points_lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
                    diagnostics["num_points"] = len(points_lines)
                    diagnostics["points_found"] = True

                    # Estimate track length
                    if points_lines:
                        total_track_len = 0
                        for line in points_lines[:min(100, len(points_lines))]:
                            # Count space-separated values minus XYZ, RGB, ERROR = track length
                            parts = line.split()
                            track_len = (len(parts) - 6) // 2
                            total_track_len += track_len
                        diagnostics["avg_track_length"] = total_track_len / min(100, len(points_lines))

            # Validation criteria
            is_valid = (
                diagnostics["num_cameras"] > 0 and
                diagnostics["num_images"] > 2 and
                diagnostics["num_points"] > 100  # At least 100 sparse points
            )

            if is_valid:
                logger.info(
                    f"✓ COLMAP reconstruction valid: "
                    f"{diagnostics['num_cameras']} camera(s), "
                    f"{diagnostics['num_images']} image(s), "
                    f"{diagnostics['num_points']} point(s)"
                )
            else:
                logger.warning(f"✗ COLMAP reconstruction incomplete or failed")

            diagnostics["valid"] = is_valid
            return is_valid, diagnostics

        except Exception as e:
            logger.error(f"Error validating reconstruction: {e}")
            return False, diagnostics

    def get_sparse_points(
        self,
        sparse_model_dir: str,
        max_points: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load sparse 3D points from COLMAP reconstruction.

        Critical for GLOBAL Umeyama alignment.

        Args:
            sparse_model_dir: Path to sparse model directory
            max_points: Maximum points to load (None = all)

        Returns:
            (points_3d (N, 3), point_colors (N, 3))
        """
        points_file = Path(sparse_model_dir) / "points3D.txt"

        if not points_file.exists():
            logger.error(f"points3D.txt not found in {sparse_model_dir}")
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)

        try:
            points_3d = []
            colors = []

            with open(points_file) as f:
                for line in f:
                    if line.startswith("#"):
                        continue

                    parts = line.strip().split()
                    if len(parts) < 6:
                        continue

                    # Format: POINT3D_ID X Y Z R G B ERROR TRACK[]
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    r, g, b = int(parts[4]), int(parts[5]), int(parts[6])

                    points_3d.append([x, y, z])
                    colors.append([r, g, b])

                    if max_points and len(points_3d) >= max_points:
                        break

            points_3d = np.array(points_3d, dtype=np.float32)
            colors = np.array(colors, dtype=np.uint8)

            logger.info(f"Loaded {len(points_3d)} sparse 3D points from COLMAP")
            return points_3d, colors

        except Exception as e:
            logger.error(f"Error loading sparse points: {e}")
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)

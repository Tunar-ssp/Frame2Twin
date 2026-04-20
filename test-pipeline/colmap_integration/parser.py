import os
import numpy as np
from scipy.spatial.transform import Rotation
from utils.logger import logger

class ColmapParser:
    """
    Parses COLMAP's images.txt and cameras.txt to generate
    extrinsics (N, 4, 4) and intrinsics (N, 3, 3) for DA3.
    """
    def __init__(self, txt_model_dir: str):
        self.images_file = os.path.join(txt_model_dir, "images.txt")
        self.cameras_file = os.path.join(txt_model_dir, "cameras.txt")
        
    def _parse_cameras(self):
        cameras = {}
        if not os.path.exists(self.cameras_file):
            raise FileNotFoundError(f"COLMAP cameras.txt not found at {self.cameras_file}. Did COLMAP run successfully?")
            
        with open(self.cameras_file, "r") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.strip().split()
                if not parts:
                    continue
                cam_id = int(parts[0])
                model = parts[1]
                # Pinhole: fx, fy, cx, cy
                # Simple Pinhole: f, cx, cy
                if model == "PINHOLE":
                    fx, fy, cx, cy = map(float, parts[4:8])
                elif model == "SIMPLE_PINHOLE":
                    f, cx, cy = map(float, parts[4:7])
                    fx = fy = f
                else:
                    logger.warning(f"Unsupported camera model {model}, attempting to parse as PINHOLE")
                    fx, fy, cx, cy = map(float, parts[4:8])
                    
                K = np.array([
                    [fx,  0, cx],
                    [ 0, fy, cy],
                    [ 0,  0,  1]
                ])
                cameras[cam_id] = K
        return cameras
        
    def _parse_images(self, cameras):
        images_info = []
        if not os.path.exists(self.images_file):
            raise FileNotFoundError(f"COLMAP images.txt not found at {self.images_file}. Did COLMAP reconstruct a model?")
            
        with open(self.images_file, "r") as f:
            lines = f.readlines()
            # images.txt has 2 lines per image. 
            # Line 1: IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
            # Line 2: POINTS2D[]
            for i in range(0, len(lines), 2):
                line = lines[i].strip()
                if not line or line.startswith("#"):
                    # Adjust index if there are comments
                    continue
                    
                parts = line.split()
                if len(parts) < 10:
                    continue
                    
                image_id = int(parts[0])
                qw, qx, qy, qz = map(float, parts[1:5])
                tx, ty, tz = map(float, parts[5:8])
                cam_id = int(parts[8])
                name = parts[9]
                
                # COLMAP uses quaternion (w, x, y, z)
                # scipy Rotation uses (x, y, z, w)
                rot = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
                
                # Build 4x4 Extrinsic (World-to-Camera)
                ext = np.eye(4)
                ext[:3, :3] = rot
                ext[:3, 3] = [tx, ty, tz]
                
                intrinsics = cameras[cam_id]
                
                images_info.append({
                    "name": name,
                    "extrinsic": ext,
                    "intrinsic": intrinsics
                })
                
        # Sort by name to ensure sequential ordering
        images_info.sort(key=lambda x: x["name"])
        return images_info
        
    def get_matrices(self):
        """
        Returns a tuple: (image_names, extrinsics, intrinsics)
        where extrinsics is (N, 4, 4) and intrinsics is (N, 3, 3)
        """
        logger.info(f"Parsing COLMAP output from {self.images_file}")
        cameras = self._parse_cameras()
        images_info = self._parse_images(cameras)
        
        image_names = [info["name"] for info in images_info]
        extrinsics = np.array([info["extrinsic"] for info in images_info])
        intrinsics = np.array([info["intrinsic"] for info in images_info])
        
        logger.info(f"Successfully parsed {len(image_names)} images with poses.")
        return image_names, extrinsics, intrinsics

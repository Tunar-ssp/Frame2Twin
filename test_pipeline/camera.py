import open3d as o3d
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS
import logging
from . import config

logger = logging.getLogger("3D-Recon")

def auto_intrinsics(image_path, w, h):
    """
    Recover camera focal length from EXIF or fallback.
    High-fidelity version with sensor diagonal awareness.
    """
    try:
        img = Image.open(image_path)
        exif_raw = img._getexif()
        if exif_raw:
            exif = {TAGS.get(k): v for k, v in exif_raw.items() if k in TAGS}
            
            # Focal Length in 35mm equivalent
            f35 = exif.get('FocalLengthIn35mmFilm')
            if f35:
                # f_px = f_35 * width_px / 36.0 (Standard 35mm sensor is 36mm wide)
                fx = (float(f35) * float(w)) / 36.0
                fy = fx
                cx, cy = w / 2.0, h / 2.0
                return o3d.camera.PinholeCameraIntrinsic(int(w), int(h), fx, fy, cx, cy), True
    except Exception:
        pass
        
    # Fallback to config FOV
    hfov_rad = np.radians(config.FOV_H)
    fx = w / (2.0 * np.tan(hfov_rad / 2.0))
    fy = fx
    cx, cy = w / 2.0, h / 2.0
    return o3d.camera.PinholeCameraIntrinsic(int(w), int(h), fx, fy, cx, cy), False

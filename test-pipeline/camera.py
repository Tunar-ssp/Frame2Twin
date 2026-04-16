import open3d as o3d
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS
import logging
import config

logger = logging.getLogger("3D-Recon")

def auto_intrinsics(image_path, w, h):
    """
    Attempts to recover the camera focal length and center from image EXIF data.
    Falls back to a default HFOV if no EXIF is present.
    """
    try:
        img = Image.open(image_path)
        exif_raw = img._getexif()
        if exif_raw:
            exif = {TAGS.get(k): v for k, v in exif_raw.items() if k in TAGS}
            
            # 1. Direct focal length in 35mm equivalent
            f35 = exif.get('FocalLengthIn35mmFilm')
            if f35:
                # Standard formula: f_px = f_35 * width_px / 36.0
                fx = f35 * w / 36.0
                fy = fx
                cx, cy = w / 2.0, h / 2.0
                logger.info(f"EXIF found: f35={f35}mm -> fx={fx:.1f}")
                return o3d.camera.PinholeCameraIntrinsic(int(w), int(h), fx, fy, cx, cy), True

            # 2. Regular focal length + sensor resolution (complex, usually f35 is enough for mobiles)
            fl = exif.get('FocalLength')
            if fl:
                # If we had sensor width here we could be more precise. 
                # For now, if f35 failed, we fall back to HFOV but note that FL was present.
                pass

    except Exception as e:
        logger.debug(f"EXIF extraction failed: {e}")
        
    # Fallback to standard HFOV (Default for most standard mobile cameras ~65-70 deg)
    hfov_rad = np.radians(config.DEFAULT_HFOV_DEG)
    fx = w / (2.0 * np.tan(hfov_rad / 2.0))
    fy = fx
    cx, cy = w / 2.0, h / 2.0
    logger.info(f"Using default HFOV ({config.DEFAULT_HFOV_DEG}°) -> fx={fx:.1f}")
    return o3d.camera.PinholeCameraIntrinsic(int(w), int(h), fx, fy, cx, cy), False

def get_projection_matrix(intrinsic):
    """Returns the 4x4 projection matrix from intrinsics."""
    return intrinsic.get_intrinsic_matrix()

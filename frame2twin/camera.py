"""
Camera intrinsics estimation from EXIF data and image geometry.

This module extracts real focal lengths from photo EXIF metadata
and computes correct Open3D intrinsics after resize, preserving
aspect ratio.
"""

import os
import numpy as np

from .logger import log

try:
    from PIL import Image as PILImage
    from PIL.ExifTags import TAGS
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def get_focal_length_from_exif(image_path):
    """
    Extract the 35mm equivalent focal length from EXIF data.
    Returns the focal length in mm, or None if not available.
    """
    if not HAS_PIL:
        return None

    try:
        img = PILImage.open(image_path)
        exif = img._getexif()
        if exif is None:
            return None

        focal_35mm = None
        for tag_id, value in exif.items():
            tag = TAGS.get(tag_id, tag_id)
            if tag == "FocalLengthIn35mmFilm":
                focal_35mm = float(value)
                break

        return focal_35mm
    except Exception:
        return None


def focal_35mm_to_pixels(focal_35mm, image_width_px):
    """
    Convert a 35mm-equivalent focal length to pixels for a given image width.

    The 35mm film frame is 36mm wide. So:
        focal_px = focal_35mm * (image_width_px / 36.0)

    For a 26mm lens on a 504px-wide image:
        26 * (504 / 36) = 364 px
    """
    return focal_35mm * (image_width_px / 36.0)


def estimate_intrinsics_from_folder(image_folder, target_width, target_height):
    """
    Scan the first image in a folder for EXIF data and compute
    Open3D-compatible intrinsics for the target (resized) resolution.

    Returns (fx, fy, cx, cy) in pixels at the target resolution.
    """
    import glob

    # Find first image
    exts = ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG')
    images = []
    for ext in exts:
        images.extend(glob.glob(os.path.join(image_folder, ext)))
    images.sort()

    if not images:
        return None

    first_img = images[0]
    focal_35mm = get_focal_length_from_exif(first_img)

    if focal_35mm is None or focal_35mm <= 0:
        # Fallback: assume 26mm (typical phone camera)
        focal_35mm = 26.0
        log.info(f"[Camera] No EXIF focal length found. Using fallback: {focal_35mm}mm")
    else:
        log.info(f"[Camera] EXIF focal length: {focal_35mm}mm (35mm equivalent)")

    fx = focal_35mm_to_pixels(focal_35mm, target_width)
    fy = fx # Assuming square pixels
    cx = target_width / 2.0
    cy = target_height / 2.0

    log.info(f"[Camera] Computed intrinsics: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
    return fx, fy, cx, cy

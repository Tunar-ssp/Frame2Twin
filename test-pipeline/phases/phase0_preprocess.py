"""
Phase 0: Image Preprocessing.

Filters, sorts, and quality-scores all input images BEFORE any GPU work.
Rejects blurry/corrupt frames, detects spatial gaps, removes duplicates.
"""

import json
from glob import glob
from pathlib import Path

from config_schema import PipelineConfig
from core.checkpoint import CheckpointManager
from core.image_quality import assess_image, hamming_distance
from utils.logging_setup import get_logger

log = get_logger("phase0")


def run(cfg: PipelineConfig, phase_hash: str) -> dict:
    """
    Run Phase 0: Image Preprocessing.

    Returns:
        {
            "accepted": [str],         # ordered list of accepted image paths
            "rejected": [str],         # rejected image paths
            "gap_indices": [int],      # indices in accepted where spatial gaps detected
            "quality_scores": [dict],  # per-image quality data
        }
    """
    work_dir = Path(cfg.output.work_dir) / "phase0"
    ckpt = CheckpointManager(work_dir, phase_hash)

    output_file = work_dir / "preprocessing_result.json"
    if ckpt.phase_complete() and output_file.exists():
        with open(output_file) as f:
            result = json.load(f)
        ckpt.print_resume_summary()
        return result

    ckpt.clean_stale()
    log.info("Phase 0: Image Preprocessing — starting")

    # --- Step 1: Discover images ---
    image_dir = Path(cfg.input.image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    all_files = []
    for ext in cfg.input.image_extensions:
        all_files.extend(glob(str(image_dir / f"*{ext}")))
        all_files.extend(glob(str(image_dir / f"*{ext.upper()}")))
    all_files = sorted(set(all_files))

    if len(all_files) == 0:
        raise ValueError(f"No images found in {image_dir}")

    log.info(f"  Found {len(all_files)} image files")

    # --- Step 2: Quality assessment ---
    quality_results = []
    for i, fpath in enumerate(all_files):
        if i % 50 == 0:
            log.info(f"  Assessing image {i}/{len(all_files)}...")
        result = assess_image(
            fpath,
            blur_threshold=cfg.preprocess.blur_threshold,
            overexposure_pct=cfg.preprocess.overexposure_pct,
            underexposure_pct=cfg.preprocess.underexposure_pct,
            min_texture_gradient=cfg.preprocess.min_texture_gradient,
        )
        quality_results.append(result)

    # --- Step 3: Remove duplicates ---
    if cfg.preprocess.remove_duplicates:
        seen_hashes = {}
        duplicates = set()
        for qr in quality_results:
            if not qr["valid"]:
                continue
            ph = qr["phash"]
            for seen_path, seen_hash in seen_hashes.items():
                if hamming_distance(ph, seen_hash) <= 3:
                    duplicates.add(qr["path"])
                    log.info(f"  Duplicate detected: {Path(qr['path']).name} ≈ {Path(seen_path).name}")
                    break
            else:
                seen_hashes[qr["path"]] = ph
        for qr in quality_results:
            if qr["path"] in duplicates:
                qr["valid"] = False
                qr["issues"].append("duplicate")

    # --- Step 4: Build accepted / rejected lists ---
    accepted = [qr["path"] for qr in quality_results if qr["valid"]]
    rejected = [qr["path"] for qr in quality_results if not qr["valid"]]

    # Compact rejection summary (by issue type, not per-file)
    issue_counts = {}
    for qr in quality_results:
        for issue in qr["issues"]:
            tag = issue.split(" ")[0]  # "blurry", "duplicate", "low_texture", etc.
            issue_counts[tag] = issue_counts.get(tag, 0) + 1
    reject_summary = ", ".join(f"{v}×{k}" for k, v in sorted(issue_counts.items(), key=lambda x: -x[1]))
    log.info(f"  {len(accepted)} accepted, {len(rejected)} rejected [{reject_summary}]")

    if len(accepted) < 4:
        raise ValueError(f"Only {len(accepted)} valid images — need at least 4")

    # --- Step 5: Sort ---
    if cfg.preprocess.sort_method == "name":
        accepted.sort()
    elif cfg.preprocess.sort_method == "exif":
        accepted = _sort_by_exif(accepted)

    # --- Step 6: Detect spatial gaps ---
    gap_indices = _detect_gaps(accepted, cfg.preprocess.min_feature_matches)

    # --- Save results ---
    result = {
        "accepted": accepted,
        "rejected": rejected,
        "gap_indices": gap_indices,
        "quality_scores": quality_results,
    }

    work_dir.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(result, f, indent=2, default=str)

    ckpt.mark_phase_done({
        "accepted": len(accepted),
        "rejected": len(rejected),
        "gaps": len(gap_indices),
        "rejection_breakdown": issue_counts,
    })
    log.info(f"Phase 0 done: {len(accepted)} images, {len(gap_indices)} gaps")
    return result


def _sort_by_exif(paths: list[str]) -> list[str]:
    """Sort images by EXIF DateTimeOriginal, fallback to filename."""
    from datetime import datetime

    def get_exif_time(p):
        try:
            from PIL import Image
            from PIL.ExifTags import Base as ExifBase
            img = Image.open(p)
            exif = img._getexif() or {}
            dt_str = exif.get(ExifBase.DateTimeOriginal, "")
            if dt_str:
                return datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S")
        except Exception:
            pass
        return datetime.max  # push to end if no EXIF

    return sorted(paths, key=get_exif_time)


def _detect_gaps(paths: list[str], min_matches: int) -> list[int]:
    """
    Detect spatial gaps between consecutive images using ORB feature matching.

    Returns list of indices where gaps occur (chunk boundaries should be forced here).
    """
    gaps = []
    if len(paths) < 2 or min_matches <= 0:
        return gaps

    try:
        import cv2
    except ImportError:
        log.warning("OpenCV not available — skipping gap detection")
        return gaps

    orb = cv2.ORB_create(nfeatures=500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    prev_des = None
    for i, path in enumerate(paths):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            gaps.append(i)
            prev_des = None
            continue

        # Resize for speed
        h, w = img.shape
        if max(h, w) > 800:
            scale = 800 / max(h, w)
            img = cv2.resize(img, None, fx=scale, fy=scale)

        kp, des = orb.detectAndCompute(img, None)

        if prev_des is not None and des is not None and len(des) > 0:
            matches = bf.match(prev_des, des)
            if len(matches) < min_matches:
                log.info(f"  Gap detected at frame {i}: only {len(matches)} ORB matches")
                gaps.append(i)

        prev_des = des if des is not None and len(des) > 0 else None

    return gaps

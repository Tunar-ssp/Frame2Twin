"""
Frame2Twin v2 — Entry Point.

Usage:
    python build_twin.py ./images/myroom_frames
    python build_twin.py ./images/myroom_frames -o ./output
"""
import os
import sys
import argparse
import open3d as o3d
from frame2twin import config, cleaning
from frame2twin.pipeline import ReconstructionPipeline
from frame2twin.logger import log

# --- Stability & Performance Tuning ---
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# Prevent Qt plugin conflicts between OpenCV and COLMAP
os.environ["QT_QPA_PLATFORM"] = "offscreen"


def global_exception_handler(exctype, value, traceback):
    if issubclass(exctype, KeyboardInterrupt):
        sys.__excepthook__(exctype, value, traceback)
        return
    log.critical("Uncaught Exception", exc_info=(exctype, value, traceback))

sys.excepthook = global_exception_handler


def clean_point_cloud(pcd_path, output_dir):
    """Clean the final point cloud to remove outliers."""
    log.info(f"[Build] Loading raw cloud for cleaning: {pcd_path}")
    pcd = o3d.io.read_point_cloud(pcd_path)
    pcd_final = cleaning.clean_pcd(pcd)

    final_pcd_path = os.path.join(output_dir, "digital_twin_cleaned.ply")
    o3d.io.write_point_cloud(final_pcd_path, pcd_final)
    log.info(f"[Build] SUCCESS: Cleaned point cloud saved to {final_pcd_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Frame2Twin v2 — DA3 + COLMAP Digital Twin Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python build_twin.py ./images/myroom_frames
  python build_twin.py ./images/warehouse -o ./output
        """
    )
    parser.add_argument("image_dir", type=str, help="Directory containing input images")
    parser.add_argument("-o", "--output", type=str, default=config.OUTPUT_DIR,
                        help="Output directory")
    args = parser.parse_args()

    # Validate image directory
    if not os.path.isdir(args.image_dir):
        log.error(f"Image directory not found: {args.image_dir}")
        sys.exit(1)

    os.makedirs(args.output, exist_ok=True)

    # Run the pipeline
    pipeline = ReconstructionPipeline(args.image_dir, args.output)
    success = pipeline.run()

    if success:
        # Clean the final cloud
        raw_path = os.path.join(args.output, "digital_twin_raw.ply")
        if os.path.exists(raw_path):
            clean_point_cloud(raw_path, args.output)
        else:
            log.error("Failed to find digital_twin_raw.ply for cleaning.")
    else:
        log.error("Pipeline failed. Check frame2twin.log for details.")
        sys.exit(1)

    log.info("")
    log.info("=" * 70)
    log.info("  ALL STEPS COMPLETE")
    log.info("=" * 70)
    log.info("  Open 'digital_twin_cleaned.ply' to view your result.")
    log.info("  Or view 'digital_twin_raw.ply' for the uncleaned version.")


if __name__ == "__main__":
    main()

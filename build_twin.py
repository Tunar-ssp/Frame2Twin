"""
Frame2Twin v6 — Entry Point.

Usage:
    python build_twin.py ./images/myroom_frames
    python build_twin.py ./images/myroom_frames -o ./output
    python build_twin.py ./images/myroom_frames --mesh
    python build_twin.py ./images/myroom_frames --no-cache
"""
import os
import sys
import argparse

# ── Hardware Optimization (must be set BEFORE any torch/numpy imports) ──
import multiprocessing
_cpu_count = multiprocessing.cpu_count()
_thread_count = str(min(_cpu_count, 16))

os.environ["OMP_NUM_THREADS"] = _thread_count
os.environ["MKL_NUM_THREADS"] = _thread_count
os.environ["OPENBLAS_NUM_THREADS"] = _thread_count
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["QT_QPA_PLATFORM"] = "offscreen"  # Prevent Qt conflicts

import open3d as o3d
from frame2twin import config
from frame2twin.pipeline import ReconstructionPipeline
from frame2twin.logger import log


def _optimize_torch():
    """Configure PyTorch for maximum hardware utilization."""
    try:
        import torch

        # CPU threading
        torch.set_num_threads(min(_cpu_count, 16))
        torch.set_num_interop_threads(min(_cpu_count, 8))

        # GPU optimization
        if torch.cuda.is_available():
            # cuDNN benchmark mode: 10-20% speedup for fixed input sizes
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.enabled = True

            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            log.info(f"[Hardware] GPU: {gpu_name} ({vram:.1f} GB VRAM)")
        else:
            log.warning("[Hardware] No CUDA GPU detected. Using CPU only.")

        log.info(f"[Hardware] CPU: {_cpu_count} cores, {_thread_count} threads allocated")

    except ImportError:
        log.warning("[Hardware] PyTorch not found. GPU optimization skipped.")


def global_exception_handler(exctype, value, traceback):
    """Catch uncaught exceptions and log them properly."""
    if issubclass(exctype, KeyboardInterrupt):
        sys.__excepthook__(exctype, value, traceback)
        return
    log.critical("Uncaught Exception", exc_info=(exctype, value, traceback))

sys.excepthook = global_exception_handler


def main():
    parser = argparse.ArgumentParser(
        description="Frame2Twin v6 — DA3 + COLMAP Digital Twin Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python build_twin.py ./images/myroom_frames
  python build_twin.py ./images/warehouse -o ./output
  python build_twin.py ./images/myroom_frames --mesh
        """
    )
    parser.add_argument("image_dir", type=str, help="Directory containing input images")
    parser.add_argument("-o", "--output", type=str, default=config.OUTPUT_DIR,
                        help="Output directory (default: %(default)s)")
    parser.add_argument("--mesh", action="store_true",
                        help="Also export a triangle mesh alongside the point cloud")
    parser.add_argument("--no-cache", action="store_true",
                        help="Ignore existing checkpoints and run fresh")
    parser.add_argument("--voxel-size", type=float, default=None,
                        help="TSDF voxel size in meters (default: 0.02)")

    args = parser.parse_args()

    # Validate image directory
    if not os.path.isdir(args.image_dir):
        log.error(f"Image directory not found: {args.image_dir}")
        sys.exit(1)

    # Apply CLI flags to config
    if args.mesh:
        config.EXPORT_MESH = True
    if args.no_cache:
        config.CHECKPOINT_COLMAP = False
        config.CHECKPOINT_DA3 = False
    if args.voxel_size is not None:
        config.TSDF_VOXEL_SIZE = args.voxel_size
        config.TSDF_TRUNCATION = args.voxel_size * 4
        config.VOXEL_SIZE = args.voxel_size

    os.makedirs(args.output, exist_ok=True)

    # Optimize hardware before starting
    _optimize_torch()

    # Run the pipeline
    log.info("")
    log.info("╔" + "═" * 58 + "╗")
    log.info("║   FRAME2TWIN v6 — Digital Twin Reconstruction Engine    ║")
    log.info("╚" + "═" * 58 + "╝")

    pipeline = ReconstructionPipeline(args.image_dir, args.output)
    success = pipeline.run()

    if not success:
        log.error("Pipeline failed. Check frame2twin.log for details.")
        sys.exit(1)


if __name__ == "__main__":
    main()

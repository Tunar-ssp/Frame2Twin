import os
import argparse
import time
import open3d as o3d
import sys
from frame2twin import config, pipeline, cleaning
from frame2twin.logger import log

def global_exception_handler(exctype, value, traceback):
    if issubclass(exctype, KeyboardInterrupt):
        sys.__excepthook__(exctype, value, traceback)
        return
    log.critical("Uncaught Exception", exc_info=(exctype, value, traceback))

sys.excepthook = global_exception_handler

# --- Stability & Performance Tuning ---
# Prevent Open3D and PyTorch from fighting over CPU threads
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
# Ensure CUDA doesn't try to use too much pinned memory
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"


def clean_point_cloud(pcd_path, output_dir):
    """
    Cleans the final aggregated Point Cloud to remove outliers.
    Outputs a pure dense color point cloud.
    """
    log.info(f"[Build] Loading raw cloud for cleaning: {pcd_path}")
    pcd = o3d.io.read_point_cloud(pcd_path)

    pcd_final = cleaning.clean_pcd(pcd)

    final_pcd_path = os.path.join(output_dir, "digital_twin_cleaned.ply")
    o3d.io.write_point_cloud(final_pcd_path, pcd_final)
    log.info(f"[Build] SUCCESS: Cleaned point cloud saved to {final_pcd_path}")


def run_live_mode(source, output_dir):
    live = pipeline.LiveCapturePipeline(source, output_dir)
    
    # Boot engine FIRST before opening UI window to prevent blank frozen window during model download
    log.info("[System] Pre-booting AI models... (May take a few minutes if downloading)")
    live.de.start_engine()
    
    live.run()

    # Only show live window if the config allows it AND we are not just processing a folder of photos offline.
    show_live_window = config.LIVE_VISUALIZATION and live.streamer.mode == "live"

    if show_live_window:
        log.info("[UI] Booting Live 3D Preview Viewer...")
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="Frame2Twin Live Preview", width=1280, height=720)

        pcd_geom = o3d.geometry.PointCloud()
        # Open3D crashes/freezes the camera if an empty geometry is added. Add a dummy point.
        pcd_geom.points = o3d.utility.Vector3dVector([[0.0, 0.0, 0.0]])
        pcd_geom.colors = o3d.utility.Vector3dVector([[0.0, 0.0, 0.0]])
        vis.add_geometry(pcd_geom)

        last_update = time.time()

        try:
            while live.running:
                vis.poll_events()
                vis.update_renderer()

                if time.time() - last_update > 0.5:
                    latest_cloud = live.get_live_cloud()
                    if latest_cloud and not latest_cloud.is_empty():
                        pcd_geom.points = latest_cloud.points
                        pcd_geom.colors = latest_cloud.colors
                        vis.update_geometry(pcd_geom)
                    last_update = time.time()

                time.sleep(0.01)
        except KeyboardInterrupt:
            log.warning("[System] Safety Stop. Finalizing capture...")
            live.running = False

        vis.destroy_window()
        live.wait()
    else:
        # Wait for the background threads to finish processing the offline photos
        log.info("[System] Processing photos offline in the background. Please wait...")
        live.wait()

    return live


def run_postprocess_mode(output_dir, source=None):
    """Run the Post-Processing Pipeline on an existing cache."""
    from frame2twin.pipeline import PostProcessPipeline
    pp = PostProcessPipeline(output_dir, source=source)
    success = pp.run()
    return success


def main():
    parser = argparse.ArgumentParser(
        description="Frame2Twin — Dual-Mode Digital Twin Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  live         Stream input, run depth inference, cache to disk with live preview.
  postprocess  Run offline graph optimization + perfect reconstruction on cached data.
  full         Run live capture first, then post-process automatically (default).

Examples:
  python build_twin.py ./images/warehouse --mode full
  python build_twin.py 0 --mode live                        # Webcam capture
  python build_twin.py --mode postprocess -o ./my_output    # Post-process existing cache
        """
    )
    parser.add_argument("pos_source", type=str, nargs='?', help="Input source (positional)")
    parser.add_argument("-s", "--source", type=str, help="Input source (flag)")
    parser.add_argument("-o", "--output", type=str, default=config.OUTPUT_DIR, help="Output directory")
    parser.add_argument("--mode", type=str, default="full",
                        choices=["live", "postprocess", "full"],
                        help="Pipeline mode (default: full)")
    args = parser.parse_args()

    # Resolve source
    source_val = args.source if args.source else args.pos_source

    log.info("=" * 70)
    log.info(" FRAME2TWIN — DUAL-MODE DIGITAL TWIN ENGINE")
    log.info("=" * 70)
    log.info(f" Mode   : {args.mode.upper()}")
    log.info(f" Output : {args.output}")
    if source_val:
        log.info(f" Source : {source_val}")
    log.info("=" * 70)

    os.makedirs(args.output, exist_ok=True)

    # Convert numeric strings to int for webcam support
    source = None
    if source_val:
        source = int(source_val) if source_val.isdigit() else source_val

    # ========================
    # MODE DISPATCH
    # ========================

    if args.mode in ("live", "full"):
        if source is None:
            parser.error("You must provide a source for live/full mode! Use: python build_twin.py [source]")
        run_live_mode(source, args.output)

    if args.mode in ("postprocess", "full"):
        log.info("-" * 70)
        success = run_postprocess_mode(args.output, source)

        if success:
            # Clean the final cloud
            raw_path = os.path.join(args.output, "perfect_raw_cloud.ply")
            if os.path.exists(raw_path):
                clean_point_cloud(raw_path, args.output)
            else:
                log.error("[Error] Failed to find perfect_raw_cloud.ply for cleaning.")
        else:
            log.error("[Error] Post-processing failed. Check logs above.")

    log.info("=" * 70)
    log.info(" ALL STEPS COMPLETE")
    log.info("=" * 70)
    log.info(" Open 'digital_twin_cleaned.ply' in visualize.py to view your result.")
    log.info(" Or view 'perfect_raw_cloud.ply' for the uncleaned version.")


if __name__ == "__main__":
    main()

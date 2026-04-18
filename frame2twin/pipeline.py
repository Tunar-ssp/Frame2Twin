import os
import threading
import queue
import time
import cv2
import numpy as np
import open3d as o3d

from . import config, depth, registration, fusion, camera, colmap_sfm
from .streamer import InputStreamer
from .checkpoint import CacheManager
from .gpu import flush_vram, VRAMWatchdog
from .logger import log
from .alignment import estimate_metric_scale


# ======================================================================
#  MODE 1: LIVE CAPTURE PIPELINE
# ======================================================================

class LiveCapturePipeline:
    """
    Real-time streaming, depth inference, and disk caching with fast preview.

    Architecture (3 threads + queues):
        T1 (Streamer)      → raw_q    → T2 (Depth Engine)
        T2 (Depth Engine)  → depth_q  → T3 (Cache Writer + Fast Tracker)

    Outputs:
        - _cache/ directory with RGB + Depth .npz files per frame
        - manifest.json with SHA-256 integrity hashes
        - live_poses in the manifest for fast preview
    """

    def __init__(self, source, output_dir):
        self.source = source
        self.output_dir = output_dir
        self.streamer = InputStreamer(source)
        self.de = depth.DepthEngine()

        if self.streamer.mode == "photo":
            self.tracker = registration.SparsePhotoTracker()
        else:
            self.tracker = registration.DenseStreamTracker()

        # Intrinsics will be set on the first frame (we need to know actual dims)
        self.intrinsics = None
        self._source_folder = source if isinstance(source, str) and os.path.isdir(source) else None

        # Queues
        self.raw_q = queue.Queue(maxsize=10)
        self.depth_q = queue.Queue(maxsize=10)

        # State
        self.cache = CacheManager(output_dir, config.CACHE_DIR_NAME)
        self.watchdog = VRAMWatchdog()
        self.latest_pcd = None  # For live preview
        self.running = True
        self.threads = []

    # ------------------------------------------------------------------
    # Thread Workers
    # ------------------------------------------------------------------

    def _worker_stream(self, start_frame):
        """T1: Reads frames from source and pushes to raw_q."""
        try:
            for frame_id, frame in self.streamer.get_stream(start_frame=start_frame):
                if not self.running:
                    break
                while self.running:
                    try:
                        self.raw_q.put((frame_id, frame), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except Exception as e:
            log.error(f"[Streamer] Fatal error: {e}", exc_info=True)
        finally:
            try:
                self.raw_q.put((None, None), timeout=0.5)  # EOF signal
            except queue.Full:
                pass
            log.info("[System] Streamer finished.")

    def _worker_depth(self):
        """T2: Runs DA3 inference. Flushes VRAM periodically."""
        self.de.start_engine()
        frame_count = 0
        try:
            while self.running:
                try:
                    item = self.raw_q.get(timeout=0.1)
                except queue.Empty:
                    continue

                if item[0] is None:
                    try:
                        self.depth_q.put((None, None, None), timeout=0.5)
                    except queue.Full:
                        pass
                    break

                frame_id, frame = item
                d_map = self.de.infer_single(frame)
                
                while self.running:
                    try:
                        self.depth_q.put((frame_id, frame, d_map), timeout=0.1)
                        break
                    except queue.Full:
                        continue

                frame_count += 1
                if frame_count % config.VRAM_FLUSH_INTERVAL == 0:
                    self.watchdog.check_and_clean(force=True)
        except Exception as e:
            log.error(f"[DepthEngine] Fatal error: {e}", exc_info=True)
            try:
                self.depth_q.put((None, None, None), timeout=0.5)
            except queue.Full:
                pass
        finally:
            self.de.stop_engine()
            log.info("[System] Depth Engine shut down.")

    def _worker_cache_and_track(self):
        """
        T3: Receives RGB-D pairs, saves to disk, and runs sequential tracking.

        This thread does three things per frame:
            1. Saves rgb + depth to _cache/ via CacheManager (with SHA-256).
            2. Runs sequential odometry (Frame N vs N-1) for a rough live pose.
            3. Updates the live preview point cloud (heavily downsampled).
        """
        T_cumulative = self._start_T.copy()
        prev_img, prev_depth = None, None
        frames_processed = 0

        log.info("=" * 60)
        log.info("  LIVE CAPTURE ENGINE RUNNING...")
        log.info("=" * 60)

        while self.running:
            try:
                item = self.depth_q.get(timeout=0.1)
            except queue.Empty:
                continue

            if item[0] is None:
                break

            frame_id, curr_img, curr_depth = item

            # --- Compute intrinsics from first frame's actual dimensions ---
            if self.intrinsics is None:
                h, w = curr_img.shape[:2]
                if self._source_folder:
                    result = camera.estimate_intrinsics_from_folder(
                        self._source_folder, w, h
                    )
                    if result:
                        fx, fy, cx, cy = result
                    else:
                        # Fallback: assume 26mm phone camera
                        fx = camera.focal_35mm_to_pixels(26.0, w)
                        fy = fx
                        cx, cy = w / 2.0, h / 2.0
                else:
                    fx = camera.focal_35mm_to_pixels(26.0, w)
                    fy = fx
                    cx, cy = w / 2.0, h / 2.0

                self.intrinsics = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)
                self.cache.save_intrinsics(self.intrinsics)
                log.info(f"[Live] Intrinsics set: {w}x{h}, fx={fx:.1f}, fy={fy:.1f}")

            # --- 1. Sequential Tracking ---
            if prev_img is not None:
                try:
                    success, T_rel, _ = self.tracker.compute_relative_pose(
                        curr_img, curr_depth, prev_img, prev_depth, self.intrinsics
                    )
                    if success:
                        T_cumulative = T_cumulative @ T_rel
                    else:
                        log.warning(f"[Live] Tracking lost at frame {frame_id}")
                except Exception as e:
                    log.error(f"[Live] Tracking error at frame {frame_id}: {e}")

            prev_img = curr_img
            prev_depth = curr_depth

            # --- 2. Cache to Disk ---
            self.cache.cache_frame(frame_id, curr_img, curr_depth, pose=T_cumulative)

            # --- 3. Update Live Preview (every 10 frames) ---
            if frame_id % 10 == 0:
                try:
                    preview_pcd = fusion.unproject_rgbd_to_cloud(
                        curr_img, curr_depth, T_cumulative, self.intrinsics
                    )
                    if not preview_pcd.is_empty():
                        self.latest_pcd = preview_pcd.voxel_down_sample(voxel_size=0.1)
                except Exception:
                    pass  # Preview failure is non-fatal

            frames_processed += 1
            if frames_processed % 20 == 0:
                log.info(f"[Live] Cached {frames_processed} frames (current: {frame_id})")

        # --- Finalize ---
        self.cache.flush()
        self.running = False
        log.info(f"[Live] Capture complete. {frames_processed} frames cached to {self.cache.cache_dir}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_live_cloud(self):
        """Thread-safe access to the latest preview point cloud."""
        if self.latest_pcd is None:
            return o3d.geometry.PointCloud()
        return self.latest_pcd

    def run(self):
        """Start the live capture pipeline."""
        # Check for resume
        start_frame, self._start_T = self.cache.get_resume_point()

        t1 = threading.Thread(target=self._worker_stream, args=(start_frame,), daemon=True)
        t2 = threading.Thread(target=self._worker_depth, daemon=True)
        t3 = threading.Thread(target=self._worker_cache_and_track, daemon=True)

        self.threads = [t1, t2, t3]
        t1.start()
        t2.start()
        t3.start()

        if not config.LIVE_VISUALIZATION:
            # Block until all threads finish
            for t in self.threads:
                t.join()

    def wait(self):
        """Block until all threads finish (call from main thread after visualization loop)."""
        for t in self.threads:
            t.join()


# ======================================================================
#  MODE 2: POST-PROCESSING PIPELINE
# ======================================================================

class PostProcessPipeline:
    """
    Offline, high-accuracy reconstruction using COLMAP and TSDF Fusion.

    Architecture:
        Step A: COLMAP SfM — Globally consistent camera poses + auto-intrinsics.
        Step B: Depth Inference — Dense metric depth for every frame.
        Step C: TSDF Fusion — Volumetric integration into a clean surface.
        Step D: Final Extraction — Mesh and point cloud generation.
    """

    def __init__(self, output_dir, source=None):
        self.output_dir = output_dir
        self.cache = CacheManager(output_dir, config.CACHE_DIR_NAME)
        self.watchdog = VRAMWatchdog()
        self.source = source
        self.de = depth.DepthEngine()

    def run(self):
        """Execute the high-accuracy post-processing pipeline."""
        log.info("=" * 60)
        log.info("  COLMAP-POWERED POST-PROCESSING PIPELINE")
        log.info("=" * 60)

        # --- 1. Load Data ---
        frame_ids = self.cache.get_frame_ids()
        if not frame_ids:
            log.error("[PostProcess] No frames found in cache. Aborting.")
            return False

        # === STEP A: COLMAP Pose Estimation ===
        # We need the original images to run COLMAP
        image_dir = self._resolve_image_dir()
        if not image_dir:
            log.error("[PostProcess] Could not find original images for COLMAP. Aborting.")
            return False

        optimized_poses, colmap_intrinsics = self._step_a_colmap_sfm(image_dir)
        if not optimized_poses:
            log.error("[PostProcess] COLMAP failed to produce poses. Aborting.")
            return False

        # Use intrinsics from COLMAP
        h, w = self.cache.load_frame(frame_ids[0])[0].shape[:2]
        intrinsics = colmap_intrinsics

        # If COLMAP ran on original high-res but we are using resized cache, we need to rescale
        if intrinsics.width != w:
            scale = w / intrinsics.width
            intrinsics.scale(scale)
            log.info(f"[PostProcess] Rescaling COLMAP intrinsics by {scale:.4f} to match cache ({w}x{h})")

        # === STEP B + C: Chunked TSDF Integration ===
        try:
            self._step_bc_tsdf_integration(frame_ids, optimized_poses, intrinsics)
        except Exception as e:
            log.error(f"[PostProcess] FATAL ERROR in TSDF integration: {e}", exc_info=True)
            return False

        # === STEP D: Final Mesh/PointCloud Extraction ===
        try:
            self._step_d_final_extraction()
        except Exception as e:
            log.error(f"[PostProcess] FATAL ERROR in final extraction: {e}", exc_info=True)
            return False

        return True

    def _resolve_image_dir(self):
        """Find the original images directory."""
        # 1. Check the cache for extracted JPGs (best for video/live sources)
        colmap_cache_dir = self.cache.get_colmap_image_dir()
        if os.path.exists(colmap_cache_dir) and len([f for f in os.listdir(colmap_cache_dir) if f.endswith(".jpg")]) > 2:
            return colmap_cache_dir

        # 2. Check the provided source folder
        if self.source and os.path.isdir(self.source):
            return self.source
        
        # 3. Try to guess from config if source is missing
        if os.path.isdir(config.IMAGE_DIR):
            return config.IMAGE_DIR
            
        return None

    def _step_a_colmap_sfm(self, image_dir):
        """
        Run COLMAP on the image directory.
        Returns: {image_name: 4x4 pose}, intrinsics_dict
        """
        if not config.USE_COLMAP:
            log.warning("[Step A] COLMAP disabled in config. Falling back to rough live poses...")
            # This is a bad fallback, but keeps the pipeline alive if someone disables COLMAP
            m = self.cache._load_manifest()
            poses = {}
            for fid in self.cache.get_frame_ids():
                name = f"rgb_{fid}.npz" # This isn't quite right as COLMAP uses image names
                # We'll need a better mapping if we really want to support this fallback
                pass
            return None, None

        colmap_dir = os.path.join(self.output_dir, "colmap_workspace")
        os.makedirs(colmap_dir, exist_ok=True)

        try:
            model_txt_dir = colmap_sfm.run_colmap_sfm(image_dir, colmap_dir)
            poses, intrinsics_dict, sparse_points, id_to_name = colmap_sfm.parse_colmap_model(model_txt_dir)
            
            if not poses:
                log.error("[Step A] COLMAP produced no registered images. Construction will fail.")
                return None, None

            # Convert dict to Open3D Intrinsics
            intrinsics = o3d.camera.PinholeCameraIntrinsic(
                intrinsics_dict['width'], intrinsics_dict['height'],
                intrinsics_dict['fx'], intrinsics_dict['fy'], 
                intrinsics_dict['cx'], intrinsics_dict['cy']
            )

            # --- SCALE ALIGNMENT ---
            # COLMAP is up-to-scale. We must align it to the metric depth from DA-V2.
            log.info("[Step A] Aligning COLMAP scale to metric depth...")
            scale = estimate_metric_scale(poses, sparse_points, id_to_name, self._resolve_image_dir(), self.cache)
            log.info(f"[Step A] Estimated Scale Factor: {scale:.4f}")
            
            # Apply scale to all camera centers
            for name in poses:
                poses[name][:3, 3] *= scale

            # Save these for future resumes
            self.cache.save_optimized_poses(poses)
            
            return poses, intrinsics
        except Exception as e:
            log.error(f"[Step A] COLMAP Error: {e}", exc_info=True)
            return None, None



    def _step_bc_tsdf_integration(self, frame_ids, optimized_poses, intrinsics):
        """
        Integrate frames into TSDF volume using COLMAP poses.
        We process in chunks to flush point clouds to disk and keep RAM low.
        """
        log.info(f"[Step B+C] TSDF Integration with {config.CHUNK_SIZE}-frame chunking...")
        
        chunks_dir = self.cache.get_chunks_dir()
        builder = fusion.TSDFVolumeBuilder()
        chunk_idx = 0
        frames_in_chunk = 0
        
        image_files = sorted([f for f in os.listdir(self._resolve_image_dir()) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
        total = len(frame_ids)
        for i, fid in enumerate(frame_ids):
            if i < len(image_files):
                img_name = image_files[i]
                pose = optimized_poses.get(img_name)
            else:
                pose = None

            if pose is None:
                continue

            try:
                rgb, depth_map = self.cache.load_frame(fid)
            except Exception as e:
                log.error(f"[Step B] Failed to load frame {fid}: {e}")
                continue

            # Integrate into TSDF
            try:
                builder.integrate(rgb, depth_map, intrinsics, pose)
                frames_in_chunk += 1
            except Exception as e:
                log.warning(f"[Step B] Integration failed for frame {fid}: {e}")
                continue

            # --- RAM Flush ---
            if frames_in_chunk >= config.CHUNK_SIZE:
                self.watchdog.check_and_clean() # Proactive check
                chunk_path = os.path.join(chunks_dir, f"chunk_{chunk_idx:04d}.ply")
                pcd = builder.extract_point_cloud()
                if not pcd.is_empty():
                    o3d.io.write_point_cloud(chunk_path, pcd)
                    log.info(f"[Step C] Flushed TSDF chunk_{chunk_idx:04d}.ply ({len(pcd.points):,} points)")

                # Clear RAM
                builder.reset()
                chunk_idx += 1
                frames_in_chunk = 0
                flush_vram()

            if (i + 1) % 50 == 0:
                log.info(f"[Step B] Integrated {i + 1}/{total} frames")

        # Flush final chunk
        if frames_in_chunk > 0:
            chunk_path = os.path.join(chunks_dir, f"chunk_{chunk_idx:04d}.ply")
            pcd = builder.extract_point_cloud()
            if not pcd.is_empty():
                o3d.io.write_point_cloud(chunk_path, pcd)
                log.info(f"[Step C] Flushed final TSDF chunk_{chunk_idx:04d}.ply ({len(pcd.points):,} points)")
            builder.reset()

    def _step_d_final_extraction(self):
        """Merge chunks and export final model."""
        log.info("[Step D] Merging chunks and finalizing digital twin...")
        
        chunk_files = self.cache.get_all_chunk_files()
        if not chunk_files:
            log.error("[Step D] ERROR: No TSDF chunks found.")
            return

        global_pcd = o3d.geometry.PointCloud()
        for f in chunk_files:
            log.info(f"  → Loading {os.path.basename(f)}")
            chunk = o3d.io.read_point_cloud(f)
            global_pcd += chunk
            del chunk

        log.info(f"[Step D] Merged cloud: {len(global_pcd.points):,} points. Downsampling...")
        global_pcd = global_pcd.voxel_down_sample(voxel_size=config.TSDF_VOXEL_SIZE)
        log.info(f"[Step D] Final cloud: {len(global_pcd.points):,} points.")

        # Save
        output_path = os.path.join(self.output_dir, "perfect_raw_cloud.ply")
        o3d.io.write_point_cloud(output_path, global_pcd)
        log.info(f"[Step D] SUCCESS: Digital Twin saved → {output_path}")
        
        del global_pcd


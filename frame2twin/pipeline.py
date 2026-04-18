import os
import threading
import queue
import time
import cv2
import numpy as np
import open3d as o3d

from . import config, depth, registration, graph, fusion, camera
from .streamer import InputStreamer
from .checkpoint import CacheManager
from .gpu import flush_vram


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
            print(f"[Streamer] Fatal error: {e}")
        finally:
            try:
                self.raw_q.put((None, None), timeout=0.5)  # EOF signal
            except queue.Full:
                pass
            print("[System] Streamer finished.")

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
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        except Exception as e:
            print(f"[DepthEngine] Fatal error: {e}")
            try:
                self.depth_q.put((None, None, None), timeout=0.5)
            except queue.Full:
                pass
        finally:
            self.de.stop_engine()
            print("[System] Depth Engine shut down.")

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

        print("\n" + "=" * 60)
        print("  LIVE CAPTURE ENGINE RUNNING...")
        print("=" * 60)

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
                print(f"[Live] Intrinsics set: {w}x{h}, fx={fx:.1f}, fy={fy:.1f}")

            # --- 1. Sequential Tracking ---
            if prev_img is not None:
                try:
                    success, T_rel, _ = self.tracker.compute_relative_pose(
                        curr_img, curr_depth, prev_img, prev_depth, self.intrinsics
                    )
                    if success:
                        T_cumulative = T_cumulative @ T_rel
                    else:
                        print(f"[Live] Warning: Tracking lost at frame {frame_id}")
                except Exception as e:
                    print(f"[Live] Tracking error at frame {frame_id}: {e}")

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
                print(f"[Live] Cached {frames_processed} frames (current: {frame_id})")

        # --- Finalize ---
        self.cache.flush()
        self.running = False
        print(f"\n[Live] Capture complete. {frames_processed} frames cached to {self.cache.cache_dir}")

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
    Offline, drift-free reconstruction from cached RGB-D data.

    Steps:
        A. Graph Optimization  — Sequential + overlap edges → PGO
        B. Raw RGB Unprojection — Stateless, no voxels
        C. RAM Chunking         — Flush to disk every CHUNK_SIZE frames
        D. Final Merge          — Concatenate chunks → perfect_raw_cloud.ply
    """

    def __init__(self, output_dir, source=None):
        self.output_dir = output_dir
        self.cache = CacheManager(output_dir, config.CACHE_DIR_NAME)
        
        # Auto-select tracker for offline overlap matching
        mode = "photo" # Default fallback for offline processing
        if source and os.path.exists(source):
            try:
                temp_streamer = InputStreamer(source)
                mode = temp_streamer.mode
            except ValueError:
                pass
                
        if mode == "photo":
            self.tracker = registration.SparsePhotoTracker()
        else:
            self.tracker = registration.DenseStreamTracker()

    def run(self):
        """Execute the full post-processing pipeline."""
        print("\n" + "=" * 60)
        print("  POST-PROCESSING PIPELINE")
        print("=" * 60)

        # --- Verify Cache Integrity ---
        valid, corrupted, missing = self.cache.verify_cache()
        if corrupted:
            print(f"[PostProcess] WARNING: {len(corrupted)} corrupted frames detected: {corrupted[:10]}...")
            print("[PostProcess] These frames will be skipped.")
        if missing:
            print(f"[PostProcess] WARNING: {len(missing)} missing frames: {missing[:10]}...")

        frame_ids = self.cache.get_frame_ids()
        # Remove corrupted and missing frames from processing
        bad_frames = set(corrupted + missing)
        frame_ids = [fid for fid in frame_ids if fid not in bad_frames]

        if len(frame_ids) < 2:
            print("[PostProcess] ERROR: Need at least 2 valid frames. Aborting.")
            return False

        print(f"[PostProcess] Processing {len(frame_ids)} valid frames.")

        intrinsics = self.cache.load_intrinsics()
        if intrinsics is None:
            print("[PostProcess] ERROR: No intrinsics found in cache. Aborting.")
            return False

        # === STEP A: Graph Optimization ===
        optimized_poses = self._step_a_graph_optimization(frame_ids, intrinsics)

        # === STEP B + C: Chunked Raw RGB Unprojection ===
        self._step_bc_chunked_unprojection(frame_ids, optimized_poses, intrinsics)

        # === STEP D: Final Merge ===
        self._step_d_final_merge()

        return True

    # ------------------------------------------------------------------
    # Step A: Pose Graph Optimization
    # ------------------------------------------------------------------

    def _step_a_graph_optimization(self, frame_ids, intrinsics):
        """
        Build a pose graph with:
            - Sequential edges (Frame N → N-1)
            - Overlap edges (Frame N → N-OVERLAP_STRIDE)
        Then run global Levenberg-Marquardt optimization.
        """
        print("\n[Step A] Building Pose Graph...")

        pgm = graph.PoseGraphManager()

        # Pre-load a sliding window of frames for overlap tracking
        # We keep a small ring buffer of recently loaded frames
        frame_cache = {}  # frame_id → (rgb, depth)

        def _load_cached(fid):
            if fid not in frame_cache:
                frame_cache[fid] = self.cache.load_frame(fid)
            return frame_cache[fid]

        # Add the first node (identity pose = world origin)
        T_cumulative = np.eye(4)
        pgm.add_node(T_cumulative)

        # Frame ID → node index mapping
        fid_to_node = {frame_ids[0]: 0}

        total = len(frame_ids)
        stride = config.OVERLAP_STRIDE

        for i in range(1, total):
            curr_fid = frame_ids[i]
            prev_fid = frame_ids[i - 1]

            curr_rgb, curr_depth = _load_cached(curr_fid)
            prev_rgb, prev_depth = _load_cached(prev_fid)

            # --- Sequential Edge (N → N-1) ---
            success, T_rel, info = self.tracker.compute_relative_pose(
                curr_rgb, curr_depth, prev_rgb, prev_depth, intrinsics
            )

            if success:
                T_cumulative = T_cumulative @ T_rel
            else:
                print(f"[Step A] Warning: Sequential tracking failed at frame {curr_fid}")

            node_idx = pgm.add_node(T_cumulative)
            fid_to_node[curr_fid] = node_idx

            if success:
                info_mat = np.eye(6) * 100  # High confidence for sequential
                pgm.add_edge(node_idx - 1, node_idx, T_rel, info_mat, uncertain=False)

            # --- Overlap Edge (N → N-stride) ---
            if i >= stride:
                overlap_fid = frame_ids[i - stride]
                if overlap_fid in fid_to_node:
                    overlap_rgb, overlap_depth = _load_cached(overlap_fid)

                    try:
                        ov_success, T_overlap, _ = self.tracker.compute_relative_pose(
                            curr_rgb, curr_depth, overlap_rgb, overlap_depth, intrinsics
                        )
                        if ov_success:
                            overlap_info = np.eye(6) * 50  # Lower confidence than sequential
                            pgm.add_edge(
                                fid_to_node[overlap_fid], node_idx,
                                T_overlap, overlap_info, uncertain=True
                            )
                    except Exception as e:
                        print(f"[Step A] Overlap edge failed ({overlap_fid}→{curr_fid}): {e}")

            # Memory: evict old frames from the ring buffer
            if i > stride + 2:
                evict_fid = frame_ids[i - stride - 2]
                frame_cache.pop(evict_fid, None)

            if i % 50 == 0:
                print(f"[Step A] Graph built: {i}/{total} frames")

        # Clear the frame cache before optimization
        frame_cache.clear()

        # --- Run PGO ---
        print(f"[Step A] Pose Graph: {len(pgm.pose_graph.nodes)} nodes, {len(pgm.pose_graph.edges)} edges")
        pgm.optimize()

        # Extract optimized poses
        optimized_raw = pgm.get_optimized_poses()
        optimized_poses = {}
        for i, fid in enumerate(frame_ids):
            if i < len(optimized_raw):
                optimized_poses[fid] = optimized_raw[i]

        # Save to disk
        self.cache.save_optimized_poses(optimized_poses)
        print(f"[Step A] {len(optimized_poses)} optimized poses saved.")

        return optimized_poses

    # ------------------------------------------------------------------
    # Step B + C: Chunked Raw RGB Unprojection
    # ------------------------------------------------------------------

    def _step_bc_chunked_unprojection(self, frame_ids, optimized_poses, intrinsics):
        """
        Iterate over frames, unproject each RGB-D pair using optimized poses,
        and flush accumulated points to disk every CHUNK_SIZE frames.
        """
        print(f"\n[Step B+C] Raw RGB Unprojection with {config.CHUNK_SIZE}-frame chunking...")

        chunks_dir = self.cache.get_chunks_dir()
        accumulator = o3d.geometry.PointCloud()
        chunk_idx = 0
        frames_in_chunk = 0

        total = len(frame_ids)

        for i, fid in enumerate(frame_ids):
            pose = optimized_poses.get(fid)
            if pose is None:
                continue

            try:
                rgb, depth_map = self.cache.load_frame(fid)
            except Exception as e:
                print(f"[Step B] Failed to load frame {fid}: {e}")
                continue

            # Stateless unprojection — no voxels, raw RGB points
            pcd = fusion.unproject_rgbd_to_cloud(rgb, depth_map, pose, intrinsics)

            if not pcd.is_empty():
                accumulator += pcd

            frames_in_chunk += 1

            # --- RAM Flush ---
            if frames_in_chunk >= config.CHUNK_SIZE:
                chunk_path = os.path.join(chunks_dir, f"chunk_{chunk_idx:04d}.ply")
                if not accumulator.is_empty():
                    o3d.io.write_point_cloud(chunk_path, accumulator)
                    print(f"[Step C] Flushed chunk_{chunk_idx:04d}.ply ({len(accumulator.points):,} points)")

                # Clear RAM
                accumulator.clear()
                accumulator = o3d.geometry.PointCloud()
                chunk_idx += 1
                frames_in_chunk = 0

                # Also flush GPU if any residual
                flush_vram()

            if (i + 1) % 100 == 0:
                print(f"[Step B] Unprojected {i + 1}/{total} frames")

        # Flush the final partial chunk
        if not accumulator.is_empty():
            chunk_path = os.path.join(chunks_dir, f"chunk_{chunk_idx:04d}.ply")
            o3d.io.write_point_cloud(chunk_path, accumulator)
            print(f"[Step C] Flushed final chunk_{chunk_idx:04d}.ply ({len(accumulator.points):,} points)")
            accumulator.clear()

        print(f"[Step C] Total chunks written: {chunk_idx + 1}")

    # ------------------------------------------------------------------
    # Step D: Final Merge
    # ------------------------------------------------------------------

    def _step_d_final_merge(self):
        """
        Load all chunk PLY files from disk, concatenate, clean, and write
        the final perfect_raw_cloud.ply.
        """
        print("\n[Step D] Merging all chunks into final point cloud...")

        chunk_files = self.cache.get_all_chunk_files()
        if not chunk_files:
            print("[Step D] ERROR: No chunks found. Reconstruction failed.")
            return

        global_pcd = o3d.geometry.PointCloud()

        for chunk_file in chunk_files:
            print(f"  → Stitching {os.path.basename(chunk_file)}")
            chunk_pcd = o3d.io.read_point_cloud(chunk_file)
            global_pcd += chunk_pcd
            # Free the loaded chunk immediately
            del chunk_pcd

        print(f"[Step D] Merged cloud: {len(global_pcd.points):,} total points")

        # Write the raw merged cloud
        output_path = os.path.join(self.output_dir, "perfect_raw_cloud.ply")
        o3d.io.write_point_cloud(output_path, global_pcd)
        print(f"[Step D] SUCCESS: Final raw cloud saved → {output_path}")

        del global_pcd

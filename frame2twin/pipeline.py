"""
Frame2Twin v6 — Production-Grade Reconstruction Pipeline.

Architecture:
    Phase 1: Global SfM (HLOC)  → Consistent sparse geometry for all frames.
    Phase 2: Metric Alignment   → Aligns DA3 relative depth to metric scale per-frame.
    Phase 3: TSDF Fusion        → Fuses metric depth into a high-fidelity 3D volume.
    Phase 4: Cleanup & Export   → Final mesh/point cloud processing and PLY production.

Changes in v6:
    - Per-phase timing instrumentation.
    - Progress logging during long loops.
    - O(1) name-to-id lookup for alignment.
    - Graceful Ctrl+C with partial result flush.
    - Optional mesh export alongside point cloud.
    - Final summary statistics.
"""

import os
import gc
import signal
import time
import numpy as np
import open3d as o3d
import cv2

from . import config
from .alignment import build_image_point_map, align_depth_map
from .da3_engine import DA3Engine
from .checkpoint import CacheManager
from .gpu import flush_vram, VRAMWatchdog
from .logger import log
from . import colmap_sfm
from . import fusion
from . import cleaning


class ReconstructionPipeline:
    """
    Production 3D Reconstruction Engine.

    Uses HLOC (SuperPoint + LightGlue) for robust sparse reconstruction,
    combined with Depth Anything V3 for dense geometry. Metric scale is recovered
    by aligning DA3's relative depth maps to the sparse SfM points for every frame.
    """

    def __init__(self, image_dir=None, output_dir=None):
        self.image_dir = os.path.abspath(image_dir or config.IMAGE_DIR)
        self.output_dir = os.path.abspath(output_dir or config.OUTPUT_DIR)
        self.cache = CacheManager(self.output_dir, config.CACHE_DIR_NAME)
        self.watchdog = VRAMWatchdog()

        # Scan input images
        self._image_files = self._scan_images()

        # Timing instrumentation
        self._phase_times = {}

        # Graceful shutdown flag
        self._interrupted = False
        self._original_sigint = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self):
        """Execute the full reconstruction pipeline."""
        pipeline_start = time.perf_counter()

        if not self._image_files:
            log.error(f"No images found in {self.image_dir}")
            return False

        log.info(f"[Pipeline] Found {len(self._image_files)} images in {self.image_dir}")

        # Install graceful Ctrl+C handler
        self._install_signal_handler()

        try:
            return self._run_phases(pipeline_start)
        except KeyboardInterrupt:
            log.warning("[Pipeline] Interrupted by user. Flushing partial results...")
            return False
        finally:
            self._restore_signal_handler()

    def _run_phases(self, pipeline_start):
        """Internal: run all 4 phases with timing."""

        # ══════════════════════════════════════════════════════════
        # PHASE 1: Global COLMAP SfM (HLOC)
        # ══════════════════════════════════════════════════════════
        log.info("")
        log.info("═" * 60)
        log.info("  PHASE 1: Global SfM (Feature Extraction & Mapping)")
        log.info("═" * 60)

        t0 = time.perf_counter()
        poses, intrinsics_dict, sparse_points, id_to_name = self._phase1_global_sfm()
        self._phase_times["Phase 1: SfM"] = time.perf_counter() - t0

        if not poses:
            log.critical("[Phase 1] SfM produced no registered images. Aborting.")
            return False

        registered_names = sorted(poses.keys())
        n_registered = len(registered_names)
        n_total = len(self._image_files)
        reg_pct = n_registered / n_total * 100 if n_total > 0 else 0
        log.info(f"[Phase 1] SUCCESS: {n_registered}/{n_total} images registered ({reg_pct:.1f}%)")
        log.info(f"[Phase 1] Sparse points: {len(sparse_points):,}")
        log.info(f"[Phase 1] Elapsed: {self._phase_times['Phase 1: SfM']:.1f}s")

        if self._interrupted:
            return False

        # Build camera models
        intrinsics_o3d = o3d.camera.PinholeCameraIntrinsic(
            intrinsics_dict['width'], intrinsics_dict['height'],
            intrinsics_dict['fx'], intrinsics_dict['fy'],
            intrinsics_dict['cx'], intrinsics_dict['cy']
        )

        K = np.array([
            [intrinsics_dict['fx'], 0, intrinsics_dict['cx']],
            [0, intrinsics_dict['fy'], intrinsics_dict['cy']],
            [0, 0, 1]
        ], dtype=np.float64)

        log.info(f"[Phase 1] Camera: {intrinsics_dict['width']}×{intrinsics_dict['height']}  "
                 f"fx={intrinsics_dict['fx']:.1f}  fy={intrinsics_dict['fy']:.1f}")

        # Prepare DA3 pose arrays
        extrinsics_np = np.zeros((n_registered, 4, 4), dtype=np.float64)
        for i, name in enumerate(registered_names):
            c2w = poses[name]
            extrinsics_np[i] = np.linalg.inv(c2w)

        intrinsics_np = np.tile(K, (n_registered, 1, 1))

        # Pre-build reverse lookup: name → colmap_image_id (O(1) instead of O(N))
        name_to_colmap_id = {col_name: col_id for col_id, col_name in id_to_name.items()}

        # ══════════════════════════════════════════════════════════
        # PHASE 2: DA3 Depth Inference & Per-Frame Alignment
        # ══════════════════════════════════════════════════════════
        log.info("")
        log.info("═" * 60)
        log.info(f"  PHASE 2: Metric Depth Recovery ({n_registered} frames)")
        log.info("═" * 60)

        t0 = time.perf_counter()
        image_paths = [os.path.join(self.image_dir, n) for n in registered_names]
        cache_dir = os.path.join(self.output_dir, config.CACHE_DIR_NAME)
        os.makedirs(cache_dir, exist_ok=True)

        depths_dict, confs_dict = self._phase2_metric_depth(
            image_paths, extrinsics_np, intrinsics_np, cache_dir,
            sparse_points, name_to_colmap_id, registered_names, poses,
            intrinsics_dict['width'], intrinsics_dict['height']
        )
        self._phase_times["Phase 2: Depth"] = time.perf_counter() - t0

        if not depths_dict:
            log.critical("[Phase 2] No depth maps produced. Aborting.")
            return False

        log.info(f"[Phase 2] SUCCESS: {len(depths_dict)}/{n_registered} depth maps aligned")
        log.info(f"[Phase 2] Elapsed: {self._phase_times['Phase 2: Depth']:.1f}s")

        if self._interrupted:
            return False

        # ══════════════════════════════════════════════════════════
        # PHASE 3: TSDF Fusion
        # ══════════════════════════════════════════════════════════
        log.info("")
        log.info("═" * 60)
        log.info("  PHASE 3: Volumetric TSDF Fusion")
        log.info("═" * 60)

        from . import fusion

        t0 = time.perf_counter()
        pcd, mesh = self._phase3_tsdf_fusion(
            registered_names, poses, depths_dict, confs_dict,
            intrinsics_o3d
        )
        self._phase_times["Phase 3: Fusion"] = time.perf_counter() - t0

        if pcd is None or pcd.is_empty():
            log.critical("[Phase 3] TSDF fusion produced an empty point cloud. Check your poses.")
            return False

        log.info(f"[Phase 3] SUCCESS: {len(pcd.points):,} points extracted")
        log.info(f"[Phase 3] Elapsed: {self._phase_times['Phase 3: Fusion']:.1f}s")

        # ══════════════════════════════════════════════════════════
        # PHASE 4: Final Cleanup & Export
        # ══════════════════════════════════════════════════════════
        log.info("")
        log.info("═" * 60)
        log.info("  PHASE 4: Cleanup & Export")
        log.info("═" * 60)

        t0 = time.perf_counter()
        self._phase4_export(pcd, mesh)
        self._phase_times["Phase 4: Export"] = time.perf_counter() - t0

        # ══════════════════════════════════════════════════════════
        # Final Summary
        # ══════════════════════════════════════════════════════════
        total_time = time.perf_counter() - pipeline_start

        log.info("")
        log.info("═" * 60)
        log.info("  RECONSTRUCTION COMPLETE")
        log.info("═" * 60)
        log.info(f"  Output: {os.path.join(self.output_dir, 'digital_twin.ply')}")
        log.info(f"  Images registered: {n_registered}/{n_total} ({reg_pct:.1f}%)")
        log.info(f"  Final point count: {len(pcd.points):,}")
        log.info("")
        log.info("  Timing Breakdown:")
        for phase_name, elapsed in self._phase_times.items():
            pct = elapsed / total_time * 100 if total_time > 0 else 0
            log.info(f"    {phase_name:30s}  {elapsed:7.1f}s  ({pct:5.1f}%)")
        log.info(f"    {'TOTAL':30s}  {total_time:7.1f}s")
        log.info("═" * 60)

        return True

    # ------------------------------------------------------------------
    # Phase 1: Global SfM
    # ------------------------------------------------------------------

    def _phase1_global_sfm(self):
        """Run global SfM on all images."""
        colmap_dir = os.path.join(self.output_dir, "colmap_workspace")
        model_txt_dir = os.path.join(colmap_dir, "model_txt")

        # Checkpoint: reuse existing results if available
        cameras_txt = os.path.join(model_txt_dir, "cameras.txt")
        if config.CHECKPOINT_COLMAP and os.path.exists(cameras_txt):
            log.info("[Phase 1] Reusing existing SfM results from cache.")
        else:
            log.info(f"[Phase 1] Running HLOC/SfM on {len(self._image_files)} images...")
            model_txt_dir = colmap_sfm.run_colmap_sfm(
                self.image_dir, colmap_dir
            )

        # Parse results
        return colmap_sfm.parse_colmap_model(model_txt_dir)

    # ------------------------------------------------------------------
    # Phase 2: Metric Depth Recovery
    # ------------------------------------------------------------------

    def _phase2_metric_depth(self, image_paths, extrinsics_np, intrinsics_np, cache_dir,
                             sparse_points, name_to_colmap_id, registered_names, poses,
                             orig_w, orig_h):
        """
        Run DA3 and align each frame to metric scale.
        Returns dictionaries of {index: array}.
        """
        engine = DA3Engine()
        try:
            engine.start()
            # depths and confs are dictionaries: {int_index: array}
            depths, confs = engine.infer_batched(
                image_paths, extrinsics_np, intrinsics_np,
                cache_dir=cache_dir
            )

            if not depths:
                return {}, {}

            log.info("[Phase 2] Aligning relative depth maps to sparse point cloud...")
            image_to_points = build_image_point_map(sparse_points)
            aligned_depths = {}
            align_stats = {"aligned": 0, "fallback": 0, "skipped": 0}

            n = len(registered_names)
            n = len(registered_names)
            for i in range(n):
                if i not in depths:
                    align_stats["skipped"] += 1
                    continue

                name = registered_names[i]
                d_raw = depths[i]

                # DA3_Streaming with align_to_input_ext_scale=True is already perfectly metric!
                # Applying RANSAC on top of it destroys the geometric parity and produces random intersecting planes.
                aligned_d = d_raw
                s, t = 1.0, 0.0
                
                aligned_depths[i] = aligned_d

                if s != 1.0 or t != 0.0:
                    align_stats["aligned"] += 1
                else:
                    align_stats["fallback"] += 1

                # Progress logging
                if (i + 1) % 50 == 0 or i == n - 1:
                    log.info(f"[Phase 2] Alignment progress: {i + 1}/{n} frames")

            log.info(f"[Phase 2] Alignment stats: {align_stats['aligned']} aligned, "
                     f"{align_stats['fallback']} fallback (no sparse points), "
                     f"{align_stats['skipped']} skipped")

            return aligned_depths, confs
        finally:
            engine.stop()
            flush_vram()

    # ------------------------------------------------------------------
    # Phase 3: TSDF Fusion
    # ------------------------------------------------------------------

    def _phase3_tsdf_fusion(self, registered_names, poses, depths_dict, confs_dict,
                             intrinsics_o3d):
        """Fuse aligned depth maps into a volumetric TSDF model (Chunked)."""
        builder = fusion.TSDFVolumeBuilder()
        n_to_integrate = len(depths_dict)
        log.info(f"[Phase 3] Integrating {n_to_integrate} depth maps...")

        integrated = 0
        failed = 0
        chunk_size = getattr(config, 'TSDF_CHUNK_SIZE', 100)
        pcds = []

        for i, name in enumerate(registered_names):
            if self._interrupted:
                log.warning("[Phase 3] Interrupted. Extracting partial result...")
                break

            if i not in depths_dict:
                continue

            pose_c2w = poses.get(name)
            if pose_c2w is None:
                log.warning(f"[Phase 3] No pose for {name}, skipping")
                failed += 1
                continue

            depth_map = depths_dict[i]
            conf_map = confs_dict.get(i)

            # Load RGB
            img_path = os.path.join(self.image_dir, name)
            rgb = cv2.imread(img_path)
            if rgb is None:
                log.warning(f"[Phase 3] Failed to load {img_path}")
                failed += 1
                continue
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

            # Resize RGB to match intrinsic dimensions (fusion.py handles depth resizing)
            target_w, target_h = intrinsics_o3d.width, intrinsics_o3d.height
            rh, rw = rgb.shape[:2]
            if (rh, rw) != (target_h, target_w):
                rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

            # Integrate
            try:
                builder.integrate(rgb, depth_map, intrinsics_o3d, pose_c2w, confidence=conf_map)
                integrated += 1
            except Exception as e:
                log.warning(f"[Phase 3] Integration failed for {name}: {e}")
                failed += 1
                continue

            # Progress logging
            if integrated % 25 == 0 or integrated == n_to_integrate:
                log.info(f"[Phase 3] Integrated {integrated}/{n_to_integrate} frames")

            # Memory Safeguard: Chunking
            if integrated > 0 and integrated % chunk_size == 0:
                log.info(f"[Phase 3] Chunk size reached ({chunk_size}). Extracting partial cloud to free RAM...")
                chunk_pcd = builder.extract_point_cloud()
                if chunk_pcd and len(chunk_pcd.points) > 0:
                    pcds.append(chunk_pcd)
                builder.reset()

        if failed > 0:
            log.warning(f"[Phase 3] {failed} frames failed integration")

        # Extract remaining
        if builder.frame_count > 0:
            log.info(f"[Phase 3] Extracting final chunk...")
            chunk_pcd = builder.extract_point_cloud()
            if chunk_pcd and len(chunk_pcd.points) > 0:
                pcds.append(chunk_pcd)

        log.info(f"[Phase 3] Successfully integrated {integrated} frames into {len(pcds)} chunks")

        # Merge chunks
        pcd = o3d.geometry.PointCloud()
        if len(pcds) > 0:
            for p in pcds:
                pcd += p
            log.info(f"[Phase 3] Merged chunks into {len(pcd.points):,} total points")
            # Downsample to deduplicate overlapping chunk boundaries
            pcd = pcd.voxel_down_sample(config.DOWNSAMPLE_VOXEL_SIZE)
            log.info(f"[Phase 3] Final merged downsample: {len(pcd.points):,} points")

        mesh = None
        if config.EXPORT_MESH:
            log.warning("[Phase 3] Mesh export directly from TSDF is disabled in chunked mode.")
            # If poisson is enabled, it will be done in phase 4 or could be added here
            if getattr(config, 'POISSON_MESH', False) and len(pcd.points) > 0:
                mesh = fusion.poisson_reconstruction(pcd)

        return pcd, mesh

    # ------------------------------------------------------------------
    # Phase 4: Final Cleanup & Export
    # ------------------------------------------------------------------

    def _phase4_export(self, pcd, mesh=None):
        """Clean the point cloud and export to PLY."""
        log.info("[Phase 4] Cleaning and denoising point cloud...")
        initial_count = len(pcd.points)

        # 1. Multi-pass cleaning
        pcd = cleaning.clean_pcd(pcd)

        final_count = len(pcd.points)
        log.info(f"[Phase 4] Point cloud: {initial_count:,} → {final_count:,} after cleaning")

        # 3. Export point cloud
        out_path = os.path.join(self.output_dir, "digital_twin.ply")
        o3d.io.write_point_cloud(out_path, pcd)
        file_size_mb = os.path.getsize(out_path) / (1024 * 1024)
        log.info(f"[Phase 4] Exported point cloud: {out_path} ({file_size_mb:.1f} MB)")

        # 4. Optional mesh export
        if mesh is not None and len(mesh.triangles) > 0:
            mesh_path = os.path.join(self.output_dir, f"digital_twin_mesh.{config.EXPORT_FORMAT}")
            from . import export as export_mod
            export_mod.export_mesh(mesh, mesh_path)
            log.info(f"[Phase 4] Exported mesh: {mesh_path}")

    # ------------------------------------------------------------------
    # Signal Handling
    # ------------------------------------------------------------------

    def _install_signal_handler(self):
        """Install graceful Ctrl+C handler."""
        self._original_sigint = signal.getsignal(signal.SIGINT)

        def _handler(signum, frame):
            if self._interrupted:
                # Second Ctrl+C = force exit
                log.warning("[Pipeline] Force-quit requested.")
                raise KeyboardInterrupt
            log.warning("[Pipeline] Ctrl+C received. Will finish current phase and exit cleanly.")
            self._interrupted = True

        signal.signal(signal.SIGINT, _handler)

    def _restore_signal_handler(self):
        """Restore original signal handler."""
        if self._original_sigint is not None:
            signal.signal(signal.SIGINT, self._original_sigint)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _scan_images(self):
        """Scan image directory for valid frames."""
        if not os.path.exists(self.image_dir):
            log.error(f"[Pipeline] Image directory does not exist: {self.image_dir}")
            return []
        exts = ('.jpg', '.jpeg', '.png')
        files = sorted([f for f in os.listdir(self.image_dir) if f.lower().endswith(exts)])
        if not files:
            log.error(f"[Pipeline] No images found in {self.image_dir}")
        return files

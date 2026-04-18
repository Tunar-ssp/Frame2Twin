"""
Frame2Twin v4 — Global SfM + Chunked Depth Pipeline.

Architecture:
    Phase 1: COLMAP SfM   → Run ONCE on ALL images → globally consistent poses
    Phase 2: Scale Align  → Single scale factor (COLMAP arbitrary → meters)
    Phase 3: DA3 Depth    → Batched depth inference (VRAM-safe chunking)
    Phase 4: TSDF Fusion  → Integrate all depth maps into one volume (chunked for RAM)
    Phase 5: Clean+Export → Multi-pass cleaning + PLY export

Key insight: COLMAP doesn't use significant VRAM (only during feature extraction,
which processes one image at a time). The VRAM bottleneck is DA3 depth inference.
So we run COLMAP globally for correct poses, and chunk only DA3+TSDF.

This eliminates the broken sub-map approach where independent COLMAP runs produced
fragments in different coordinate systems that couldn't be stitched via ICP.
"""

import os
import gc
import numpy as np
import open3d as o3d
import cv2

from . import config, colmap_sfm, fusion, cleaning
from .alignment import estimate_metric_scale_from_images, apply_scale_to_poses
from .da3_engine import DA3Engine
from .checkpoint import CacheManager
from .gpu import flush_vram, VRAMWatchdog
from .logger import log


class ReconstructionPipeline:
    """
    Global SfM + Chunked Depth Digital Twin Engine.

    Unlike the sub-map approach (v3) which ran COLMAP independently on small
    chunks (producing fragments in incompatible coordinate systems), this
    pipeline runs COLMAP ONCE on all images to get globally consistent poses,
    then chunks only the DA3 depth inference and TSDF fusion for VRAM safety.
    """

    def __init__(self, image_dir=None, output_dir=None):
        self.image_dir = os.path.abspath(image_dir or config.IMAGE_DIR)
        self.output_dir = os.path.abspath(output_dir or config.OUTPUT_DIR)
        self.cache = CacheManager(self.output_dir, config.CACHE_DIR_NAME)
        self.watchdog = VRAMWatchdog()

        # Scan input images
        self._image_files = self._scan_images()
        if len(self._image_files) < 3:
            raise ValueError(
                f"Need at least 3 images, found {len(self._image_files)} in {self.image_dir}"
            )
        log.info(f"[Pipeline] Found {len(self._image_files)} images in {self.image_dir}")

    def _scan_images(self):
        """Scan and sort input images."""
        exts = ('.jpg', '.jpeg', '.png')
        files = sorted([
            f for f in os.listdir(self.image_dir)
            if f.lower().endswith(exts)
        ])
        return files

    # ------------------------------------------------------------------
    # Main Entry Point
    # ------------------------------------------------------------------

    def run(self):
        """Execute the full reconstruction pipeline."""
        log.info("=" * 70)
        log.info("  FRAME2TWIN v4 — GLOBAL SfM + CHUNKED DEPTH PIPELINE")
        log.info("=" * 70)
        log.info(f"  Images   : {len(self._image_files)}")
        log.info(f"  Source   : {self.image_dir}")
        log.info(f"  Output   : {self.output_dir}")
        log.info(f"  TSDF     : voxel={config.TSDF_VOXEL_SIZE*100:.1f}cm, "
                 f"trunc={config.TSDF_TRUNCATION*100:.1f}cm")
        log.info("=" * 70)

        os.makedirs(self.output_dir, exist_ok=True)

        # ══════════════════════════════════════════════════════════
        # PHASE 1: Global COLMAP SfM (ALL images at once)
        # ══════════════════════════════════════════════════════════
        log.info("")
        log.info("═" * 60)
        log.info("  PHASE 1: Global COLMAP SfM (all images)")
        log.info("═" * 60)

        poses, intrinsics_dict, sparse_points, id_to_name = self._phase1_global_colmap()
        if not poses:
            log.critical("[Phase 1] COLMAP produced no registered images. Aborting.")
            return False

        registered_names = sorted(poses.keys())
        n_registered = len(registered_names)
        log.info(f"[Phase 1] SUCCESS: {n_registered}/{len(self._image_files)} images registered.")

        # Build numpy arrays for DA3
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

        extrinsics_np = np.zeros((n_registered, 4, 4), dtype=np.float64)
        for i, name in enumerate(registered_names):
            c2w = poses[name]
            extrinsics_np[i] = np.linalg.inv(c2w)

        intrinsics_np = np.tile(K, (n_registered, 1, 1))

        # ══════════════════════════════════════════════════════════
        # PHASE 2: Scale Alignment (COLMAP → Metric)
        # ══════════════════════════════════════════════════════════
        log.info("")
        log.info("═" * 60)
        log.info("  PHASE 2: Scale Alignment (COLMAP → Metric)")
        log.info("═" * 60)

        image_paths = [os.path.join(self.image_dir, n) for n in registered_names]

        try:
            scale = self._phase2_scale_alignment(
                poses, sparse_points, id_to_name,
                image_paths, extrinsics_np, intrinsics_np
            )
            poses = apply_scale_to_poses(poses, scale)
            # Rebuild extrinsics with scaled poses
            for i, name in enumerate(registered_names):
                extrinsics_np[i] = np.linalg.inv(poses[name])
            log.info(f"[Phase 2] Global scale factor = {scale:.4f}")
        except Exception as e:
            log.error(f"[Phase 2] Scale alignment failed: {e}. Using unscaled poses.",
                      exc_info=True)

        # ══════════════════════════════════════════════════════════
        # PHASE 3: DA3 Depth Inference (batched, VRAM-safe)
        # ══════════════════════════════════════════════════════════
        log.info("")
        log.info("═" * 60)
        log.info(f"  PHASE 3: DA3 Depth ({n_registered} frames, batched)")
        log.info("═" * 60)

        cache_dir = os.path.join(self.output_dir, config.CACHE_DIR_NAME)
        os.makedirs(cache_dir, exist_ok=True)

        all_depths, all_confs = self._phase3_da3_depth(
            image_paths, extrinsics_np, intrinsics_np, cache_dir
        )

        if not all_depths:
            log.critical("[Phase 3] No depth maps produced. Aborting.")
            return False

        log.info(f"[Phase 3] SUCCESS: {len(all_depths)}/{n_registered} depth maps generated.")

        # ══════════════════════════════════════════════════════════
        # PHASE 4: TSDF Fusion (chunked for RAM safety)
        # ══════════════════════════════════════════════════════════
        log.info("")
        log.info("═" * 60)
        log.info("  PHASE 4: TSDF Fusion")
        log.info("═" * 60)

        pcd = self._phase4_tsdf_fusion(
            registered_names, poses, all_depths, all_confs,
            intrinsics_o3d
        )

        if pcd is None or pcd.is_empty():
            log.critical("[Phase 4] Fusion produced empty point cloud. Aborting.")
            return False

        # Free depth maps
        del all_depths, all_confs
        gc.collect()
        flush_vram()

        # ══════════════════════════════════════════════════════════
        # PHASE 5: Clean + Export
        # ══════════════════════════════════════════════════════════
        log.info("")
        log.info("═" * 60)
        log.info("  PHASE 5: Clean + Export")
        log.info("═" * 60)

        self._phase5_export(pcd)

        log.info("")
        log.info("=" * 70)
        log.info("  RECONSTRUCTION COMPLETE")
        log.info("=" * 70)
        return True

    # ------------------------------------------------------------------
    # Phase 1: Global COLMAP SfM
    # ------------------------------------------------------------------

    def _phase1_global_colmap(self):
        """
        Run COLMAP SfM on ALL images at once.

        This produces globally consistent, bundle-adjusted camera poses
        in a single coordinate system. Much more robust than running
        COLMAP independently on small chunks.

        Returns:
            poses:          dict { image_name: 4x4 c2w }
            intrinsics:     dict with fx, fy, cx, cy, width, height
            sparse_points:  COLMAP triangulated 3D points
            id_to_name:     mapping of COLMAP image_id → filename
        """
        colmap_dir = os.path.join(self.output_dir, "colmap_workspace")
        model_txt_dir = os.path.join(colmap_dir, "model_txt")

        # Checkpoint: reuse existing COLMAP results if available
        if (getattr(config, "CHECKPOINT_COLMAP", False)
                and os.path.exists(os.path.join(model_txt_dir, "cameras.txt"))
                and os.path.exists(os.path.join(model_txt_dir, "images.txt"))):
            log.info("[Phase 1] CHECKPOINT — reusing existing COLMAP results.")
        else:
            log.info(f"[Phase 1] Running COLMAP on ALL {len(self._image_files)} images...")
            model_txt_dir = colmap_sfm.run_colmap_sfm(
                self.image_dir, colmap_dir
            )

        # Parse results
        poses, intrinsics, sparse_points, id_to_name = (
            colmap_sfm.parse_colmap_model(model_txt_dir)
        )

        return poses, intrinsics, sparse_points, id_to_name

    # ------------------------------------------------------------------
    # Phase 2: Scale Alignment
    # ------------------------------------------------------------------

    def _phase2_scale_alignment(self, poses, sparse_points, id_to_name,
                                 image_paths, extrinsics_np, intrinsics_np):
        """Compute and return the global COLMAP → metric scale factor."""
        engine = DA3Engine()
        try:
            engine.start()
            scale = estimate_metric_scale_from_images(
                poses, sparse_points, id_to_name,
                image_paths, engine, extrinsics_np, intrinsics_np
            )
            return scale
        finally:
            engine.stop()
            flush_vram()

    # ------------------------------------------------------------------
    # Phase 3: DA3 Depth Inference
    # ------------------------------------------------------------------

    def _phase3_da3_depth(self, image_paths, extrinsics_np, intrinsics_np, cache_dir):
        """
        Run DA3 batched depth inference on all registered images.

        The DA3Engine handles VRAM management internally with:
          - Sliding window batches
          - Automatic batch-size halving on OOM
          - Overlap between batches for depth continuity
        """
        engine = DA3Engine()
        try:
            engine.start()
            depths, confs = engine.infer_batched(
                image_paths, extrinsics_np, intrinsics_np,
                cache_dir=cache_dir
            )
            return depths, confs
        finally:
            engine.stop()
            flush_vram()

    # ------------------------------------------------------------------
    # Phase 4: TSDF Fusion
    # ------------------------------------------------------------------

    def _phase4_tsdf_fusion(self, registered_names, poses, all_depths, all_confs,
                             intrinsics_o3d):
        """
        Fuse all depth maps into a single TSDF volume.

        Since all poses are in the same global coordinate system (from the
        single COLMAP run), we can integrate everything into one volume
        without any ICP stitching.

        For RAM safety, we chunk the integration and extract partial point
        clouds every CHUNK_SIZE frames, then merge at the end.
        """
        chunk_size = getattr(config, 'CHUNK_SIZE', 50)
        n = len(registered_names)

        chunk_pcds = []
        builder = fusion.TSDFVolumeBuilder()
        integrated = 0
        chunk_integrated = 0

        for i, name in enumerate(registered_names):
            if i not in all_depths:
                continue

            pose_c2w = poses.get(name)
            if pose_c2w is None:
                continue

            depth_map = all_depths[i]
            conf_map = all_confs.get(i)

            # Load RGB
            img_path = os.path.join(self.image_dir, name)
            try:
                rgb = cv2.imread(img_path)
                if rgb is None:
                    continue
                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            except Exception as e:
                log.error(f"[Phase 4] Failed to load {name}: {e}")
                continue

            # Resize depth/conf to match RGB if needed
            h_rgb, w_rgb = rgb.shape[:2]
            h_d, w_d = depth_map.shape[:2]
            if (h_rgb, w_rgb) != (h_d, w_d):
                depth_map = cv2.resize(depth_map, (w_rgb, h_rgb),
                                       interpolation=cv2.INTER_LINEAR)
                if conf_map is not None:
                    conf_map = cv2.resize(conf_map, (w_rgb, h_rgb),
                                          interpolation=cv2.INTER_LINEAR)

            # Rescale intrinsics if needed
            if intrinsics_o3d.width != w_rgb:
                s = w_rgb / intrinsics_o3d.width
                scaled_intr = o3d.camera.PinholeCameraIntrinsic(
                    w_rgb, h_rgb,
                    intrinsics_o3d.intrinsic_matrix[0, 0] * s,
                    intrinsics_o3d.intrinsic_matrix[1, 1] * s,
                    intrinsics_o3d.intrinsic_matrix[0, 2] * s,
                    intrinsics_o3d.intrinsic_matrix[1, 2] * s,
                )
            else:
                scaled_intr = intrinsics_o3d

            try:
                builder.integrate(rgb, depth_map, scaled_intr, pose_c2w,
                                  confidence=conf_map)
                integrated += 1
                chunk_integrated += 1
            except Exception as e:
                log.warning(f"[Phase 4] Integration failed for {name}: {e}")

            # Periodic VRAM cleanup
            if integrated % config.VRAM_FLUSH_INTERVAL == 0:
                self.watchdog.check_and_clean()

            # Chunk extraction for RAM safety
            if chunk_integrated >= chunk_size and i < n - 1:
                log.info(f"[Phase 4] Chunk complete ({chunk_integrated} frames). "
                         f"Extracting partial cloud...")
                chunk_pcd = builder.extract_point_cloud()
                if not chunk_pcd.is_empty():
                    # Downsample chunk to save RAM
                    chunk_pcd = chunk_pcd.voxel_down_sample(
                        voxel_size=config.DOWNSAMPLE_VOXEL_SIZE
                    )
                    chunk_pcds.append(chunk_pcd)
                    log.info(f"[Phase 4] Chunk: {len(chunk_pcd.points):,} points")
                builder.reset()
                chunk_integrated = 0

        if integrated == 0:
            log.error("[Phase 4] No frames integrated.")
            return None

        # Extract final chunk
        final_pcd = builder.extract_point_cloud()
        if not final_pcd.is_empty():
            chunk_pcds.append(final_pcd)
            log.info(f"[Phase 4] Final chunk: {len(final_pcd.points):,} points")

        del builder
        gc.collect()

        # Merge all chunks
        if not chunk_pcds:
            log.error("[Phase 4] All TSDF chunks were empty.")
            return None

        if len(chunk_pcds) == 1:
            merged = chunk_pcds[0]
        else:
            log.info(f"[Phase 4] Merging {len(chunk_pcds)} chunks...")
            merged = o3d.geometry.PointCloud()
            for cp in chunk_pcds:
                merged += cp
            del chunk_pcds

        log.info(f"[Phase 4] TSDF fusion complete: {len(merged.points):,} points "
                 f"from {integrated} frames.")
        return merged

    # ------------------------------------------------------------------
    # Phase 5: Clean + Export
    # ------------------------------------------------------------------

    def _phase5_export(self, pcd):
        """Clean and export the final digital twin."""
        log.info(f"[Phase 5] Raw point cloud: {len(pcd.points):,} points")

        # Clean
        log.info("[Phase 5] Running multi-pass cleaning pipeline...")
        pcd = cleaning.clean_pcd(pcd)

        # Save raw (post-clean)
        raw_path = os.path.join(self.output_dir, "digital_twin_raw.ply")
        o3d.io.write_point_cloud(raw_path, pcd)
        log.info(f"[Phase 5] Raw twin saved → {raw_path}")

        # Final downsample
        final_pcd = pcd.voxel_down_sample(voxel_size=config.DOWNSAMPLE_VOXEL_SIZE)
        final_path = os.path.join(self.output_dir, "digital_twin_final.ply")
        o3d.io.write_point_cloud(final_path, final_pcd)
        log.info(f"[Phase 5] Final twin: {len(final_pcd.points):,} points → {final_path}")

        del pcd, final_pcd
        gc.collect()

        log.info("[Phase 5] Export complete.")

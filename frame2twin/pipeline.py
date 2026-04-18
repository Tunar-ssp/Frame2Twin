"""
Frame2Twin v2 — 3-Phase Digital Twin Reconstruction Pipeline.

Architecture:
    Phase 1: COLMAP SfM       → Globally consistent poses + intrinsics
    Phase 2: DA3 Depth         → Pose-conditioned metric depth + confidence
    Phase 3: TSDF Fusion       → Confidence-weighted volumetric integration

All phases are crash-resilient with try/except guards, centralized logging,
and checkpointing for resume capability.
"""

import os
import gc
import numpy as np
import open3d as o3d
import cv2

from . import config, colmap_sfm, fusion
from .da3_engine import DA3Engine
from .checkpoint import CacheManager
from .gpu import flush_vram, VRAMWatchdog
from .logger import log


# ======================================================================
#  MAIN RECONSTRUCTION PIPELINE
# ======================================================================

class ReconstructionPipeline:
    """
    3-Phase Digital Twin Reconstruction Engine.

    Phase 1: COLMAP SfM — bundle-adjusted camera poses + auto-calibrated intrinsics.
    Phase 2: DA3 Pose-Conditioned Depth — multi-view consistent depth + confidence.
    Phase 3: Confidence-Weighted TSDF — volumetric fusion into clean surface.
    """

    def __init__(self, image_dir, output_dir):
        """
        Args:
            image_dir:  Path to directory containing input images.
            output_dir: Path for all output (colmap workspace, cache, final PLY).
        """
        self.image_dir = os.path.abspath(image_dir)
        self.output_dir = os.path.abspath(output_dir)
        self.cache = CacheManager(output_dir, config.CACHE_DIR_NAME)
        self.watchdog = VRAMWatchdog()

        # Validate input
        self._image_files = self._scan_images()
        if len(self._image_files) < 3:
            raise ValueError(
                f"Need at least 3 images, found {len(self._image_files)} in {image_dir}"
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
        """Execute the full 3-phase reconstruction pipeline."""
        log.info("=" * 70)
        log.info("  FRAME2TWIN v2 — DA3 + COLMAP HYBRID PIPELINE")
        log.info("=" * 70)
        log.info(f"  Images : {len(self._image_files)}")
        log.info(f"  Source : {self.image_dir}")
        log.info(f"  Output : {self.output_dir}")
        log.info("=" * 70)

        os.makedirs(self.output_dir, exist_ok=True)

        # ══════════════════════════════════════════════════════════
        # PHASE 1: COLMAP Structure-from-Motion
        # ══════════════════════════════════════════════════════════
        log.info("")
        log.info("═" * 60)
        log.info("  PHASE 1: COLMAP Structure-from-Motion")
        log.info("═" * 60)

        try:
            poses, intrinsics_o3d, registered_names, extrinsics_np, intrinsics_np = (
                self._phase1_colmap()
            )
        except Exception as e:
            log.critical(f"[Phase 1] FATAL: {e}", exc_info=True)
            return False

        if poses is None or len(poses) < 3:
            log.error(f"[Phase 1] Only {len(poses) if poses else 0} images registered. "
                      f"Need at least 3. Aborting.")
            return False

        log.info(f"[Phase 1] SUCCESS: {len(poses)} poses, intrinsics calibrated.")

        # ══════════════════════════════════════════════════════════
        # PHASE 2: DA3 Pose-Conditioned Depth Estimation
        # ══════════════════════════════════════════════════════════
        log.info("")
        log.info("═" * 60)
        log.info("  PHASE 2: DA3 Pose-Conditioned Depth Estimation")
        log.info("═" * 60)

        try:
            depths, confs = self._phase2_da3_depth(
                registered_names, extrinsics_np, intrinsics_np
            )
        except Exception as e:
            log.critical(f"[Phase 2] FATAL: {e}", exc_info=True)
            return False

        if not depths:
            log.error("[Phase 2] No depth maps produced. Aborting.")
            return False

        log.info(f"[Phase 2] SUCCESS: {len(depths)} depth maps generated.")

        # ══════════════════════════════════════════════════════════
        # PHASE 3: Confidence-Weighted TSDF Fusion
        # ══════════════════════════════════════════════════════════
        log.info("")
        log.info("═" * 60)
        log.info("  PHASE 3: Confidence-Weighted TSDF Fusion")
        log.info("═" * 60)

        try:
            self._phase3_tsdf_fusion(
                registered_names, depths, confs, poses, intrinsics_o3d
            )
        except Exception as e:
            log.critical(f"[Phase 3] FATAL: {e}", exc_info=True)
            return False

        # ══════════════════════════════════════════════════════════
        # FINALIZE: Merge chunks and export
        # ══════════════════════════════════════════════════════════
        try:
            self._finalize()
        except Exception as e:
            log.critical(f"[Finalize] FATAL: {e}", exc_info=True)
            return False

        log.info("")
        log.info("=" * 70)
        log.info("  RECONSTRUCTION COMPLETE")
        log.info("=" * 70)
        return True

    # ------------------------------------------------------------------
    # Phase 1: COLMAP
    # ------------------------------------------------------------------

    def _phase1_colmap(self):
        """
        Run COLMAP SfM and return poses + intrinsics in multiple formats.

        Returns:
            poses:            dict { image_name: 4x4 c2w numpy }
            intrinsics_o3d:   Open3D PinholeCameraIntrinsic
            registered_names: list of image names that COLMAP registered (sorted)
            extrinsics_np:    np.ndarray (N, 4, 4) world-to-camera for DA3
            intrinsics_np:    np.ndarray (N, 3, 3) for DA3
        """
        colmap_dir = os.path.join(self.output_dir, "colmap_workspace")
        os.makedirs(colmap_dir, exist_ok=True)

        # Run COLMAP SfM
        model_txt_dir = colmap_sfm.run_colmap_sfm(self.image_dir, colmap_dir)
        poses, intrinsics_dict, sparse_points, id_to_name = (
            colmap_sfm.parse_colmap_model(model_txt_dir)
        )

        if not poses:
            return None, None, None, None, None

        # Build Open3D intrinsics
        intrinsics_o3d = o3d.camera.PinholeCameraIntrinsic(
            intrinsics_dict['width'], intrinsics_dict['height'],
            intrinsics_dict['fx'], intrinsics_dict['fy'],
            intrinsics_dict['cx'], intrinsics_dict['cy']
        )

        # Build numpy arrays for DA3 (sorted by image name for consistency)
        registered_names = sorted(poses.keys())
        n = len(registered_names)

        # DA3 expects world-to-camera extrinsics (4x4)
        extrinsics_np = np.zeros((n, 4, 4), dtype=np.float64)
        for i, name in enumerate(registered_names):
            c2w = poses[name]
            w2c = np.linalg.inv(c2w)
            extrinsics_np[i] = w2c

        # DA3 expects intrinsics as (N, 3, 3)
        K = np.array([
            [intrinsics_dict['fx'], 0, intrinsics_dict['cx']],
            [0, intrinsics_dict['fy'], intrinsics_dict['cy']],
            [0, 0, 1]
        ], dtype=np.float64)
        intrinsics_np = np.tile(K, (n, 1, 1))  # Same camera for all frames

        log.info(f"[Phase 1] Registered {n}/{len(self._image_files)} images.")
        log.info(f"[Phase 1] Intrinsics: fx={intrinsics_dict['fx']:.1f}, "
                 f"fy={intrinsics_dict['fy']:.1f}, "
                 f"res={intrinsics_dict['width']}x{intrinsics_dict['height']}")

        return poses, intrinsics_o3d, registered_names, extrinsics_np, intrinsics_np

    # ------------------------------------------------------------------
    # Phase 2: DA3 Depth
    # ------------------------------------------------------------------

    def _phase2_da3_depth(self, registered_names, extrinsics_np, intrinsics_np):
        """
        Run DA3 pose-conditioned depth inference on registered images.

        Returns:
            depths: dict { index: np.ndarray (H, W) }
            confs:  dict { index: np.ndarray (H, W) }
        """
        # Build absolute image paths for DA3
        image_paths = [
            os.path.join(self.image_dir, name) for name in registered_names
        ]

        # Verify all images exist
        missing = [p for p in image_paths if not os.path.exists(p)]
        if missing:
            log.warning(f"[Phase 2] {len(missing)} images not found, skipping them.")
            # Filter out missing
            valid_indices = [i for i, p in enumerate(image_paths) if os.path.exists(p)]
            image_paths = [image_paths[i] for i in valid_indices]
            extrinsics_np = extrinsics_np[valid_indices]
            intrinsics_np = intrinsics_np[valid_indices]

        # Run DA3 engine
        engine = DA3Engine()
        try:
            engine.start()
            depths, confs = engine.infer_batched(
                image_paths, extrinsics_np, intrinsics_np
            )
        finally:
            engine.stop()
            flush_vram()

        return depths, confs

    # ------------------------------------------------------------------
    # Phase 3: TSDF Fusion
    # ------------------------------------------------------------------

    def _phase3_tsdf_fusion(self, registered_names, depths, confs,
                            poses, intrinsics_o3d):
        """
        Fuse DA3 depth maps into TSDF volume using COLMAP poses.
        Processes in chunks to keep RAM bounded.
        """
        chunks_dir = self.cache.get_chunks_dir()
        builder = fusion.TSDFVolumeBuilder()
        chunk_idx = 0
        frames_in_chunk = 0
        total_integrated = 0

        n = len(registered_names)
        log.info(f"[Phase 3] Integrating {n} frames with "
                 f"{config.CHUNK_SIZE}-frame chunking...")

        for i, name in enumerate(registered_names):
            if i not in depths:
                log.warning(f"[Phase 3] No depth for frame {i} ({name}), skipping.")
                continue

            pose_c2w = poses.get(name)
            if pose_c2w is None:
                continue

            depth_map = depths[i]
            conf_map = confs.get(i)

            # Load the original RGB image for coloring
            img_path = os.path.join(self.image_dir, name)
            try:
                rgb = cv2.imread(img_path)
                if rgb is None:
                    log.warning(f"[Phase 3] Could not read {name}, skipping.")
                    continue
                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            except Exception as e:
                log.error(f"[Phase 3] Failed to load {name}: {e}")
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

            # Rescale intrinsics if image resolution differs from COLMAP calibration
            if intrinsics_o3d.width != w_rgb:
                scale = w_rgb / intrinsics_o3d.width
                scaled_intr = o3d.camera.PinholeCameraIntrinsic(
                    w_rgb, h_rgb,
                    intrinsics_o3d.intrinsic_matrix[0, 0] * scale,
                    intrinsics_o3d.intrinsic_matrix[1, 1] * scale,
                    intrinsics_o3d.intrinsic_matrix[0, 2] * scale,
                    intrinsics_o3d.intrinsic_matrix[1, 2] * scale,
                )
            else:
                scaled_intr = intrinsics_o3d

            # Integrate into TSDF
            try:
                builder.integrate(rgb, depth_map, scaled_intr, pose_c2w,
                                  confidence=conf_map)
                frames_in_chunk += 1
                total_integrated += 1
            except Exception as e:
                log.warning(f"[Phase 3] Integration failed for {name}: {e}")
                continue

            # RAM Flush — dump chunk to disk
            if frames_in_chunk >= config.CHUNK_SIZE:
                self.watchdog.check_and_clean()
                chunk_path = os.path.join(chunks_dir, f"chunk_{chunk_idx:04d}.ply")
                pcd = builder.extract_point_cloud()
                if not pcd.is_empty():
                    o3d.io.write_point_cloud(chunk_path, pcd)
                    log.info(f"[Phase 3] Flushed chunk_{chunk_idx:04d}.ply "
                             f"({len(pcd.points):,} points)")
                del pcd
                builder.reset()
                chunk_idx += 1
                frames_in_chunk = 0
                flush_vram()

            if (i + 1) % 20 == 0:
                log.info(f"[Phase 3] Progress: {i + 1}/{n} frames integrated")

        # Flush final partial chunk
        if frames_in_chunk > 0:
            chunk_path = os.path.join(chunks_dir, f"chunk_{chunk_idx:04d}.ply")
            pcd = builder.extract_point_cloud()
            if not pcd.is_empty():
                o3d.io.write_point_cloud(chunk_path, pcd)
                log.info(f"[Phase 3] Flushed final chunk_{chunk_idx:04d}.ply "
                         f"({len(pcd.points):,} points)")
            del pcd
            builder.reset()

        log.info(f"[Phase 3] TSDF integration complete. "
                 f"{total_integrated}/{n} frames integrated into "
                 f"{chunk_idx + 1} chunks.")

    # ------------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------------

    def _finalize(self):
        """Merge TSDF chunks and export final digital twin."""
        log.info("[Finalize] Merging chunks...")

        chunk_files = self.cache.get_all_chunk_files()
        if not chunk_files:
            log.error("[Finalize] No TSDF chunks found!")
            return

        global_pcd = o3d.geometry.PointCloud()
        for f in chunk_files:
            log.info(f"  → Loading {os.path.basename(f)}")
            try:
                chunk = o3d.io.read_point_cloud(f)
                global_pcd += chunk
                del chunk
            except Exception as e:
                log.error(f"  → Failed to load {os.path.basename(f)}: {e}")
                continue

        if global_pcd.is_empty():
            log.error("[Finalize] Merged cloud is empty!")
            return

        log.info(f"[Finalize] Merged: {len(global_pcd.points):,} points. Downsampling...")
        global_pcd = global_pcd.voxel_down_sample(voxel_size=config.TSDF_VOXEL_SIZE)
        log.info(f"[Finalize] Final: {len(global_pcd.points):,} points.")

        # Save
        output_path = os.path.join(self.output_dir, "digital_twin_raw.ply")
        o3d.io.write_point_cloud(output_path, global_pcd)
        log.info(f"[Finalize] SUCCESS: Digital Twin saved → {output_path}")

        del global_pcd
        gc.collect()

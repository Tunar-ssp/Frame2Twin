"""
DA3 Pose-Conditioned Depth Engine.

Uses Depth Anything V3 with COLMAP-derived camera poses to produce
spatially consistent, multi-view aware depth maps and confidence maps.

Key design decisions:
  - Sliding-window batching to stay within 8GB VRAM.
  - Overlap between batches for depth continuity at boundaries.
  - Pose-conditioned mode: feeds COLMAP extrinsics/intrinsics into DA3
    so the transformer cross-attends across views for geometric consistency.
  - Explicit VRAM cleanup between batches.
"""

import os
import gc
import numpy as np
import sys
import torch
from .logger import log
from . import config


class DA3Engine:
    """
    Memory-safe, batched DA3 inference engine.

    Usage:
        engine = DA3Engine()
        engine.start()
        depths, confs = engine.infer_batched(image_paths, extrinsics, intrinsics)
        engine.stop()
    """

    def __init__(self, model_name=None, device="cuda"):
        self.model_name = model_name or config.DA3_MODEL_NAME
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = None

    def start(self):
        """Load model into VRAM."""
        if self.model is not None:
            return

        # Add local DA3 repo to path if not already there
        da3_repo_path = os.path.join(config.BASE_DIR, "../Depth-Anything-3/src")
        if da3_repo_path not in sys.path:
            sys.path.append(da3_repo_path)
            log.info(f"[DA3] Added local repo to path: {da3_repo_path}")

        log.info(f"[DA3] Loading model from local weights...")
        from depth_anything_3.api import DepthAnything3

        # Use local weights path if provided, otherwise fallback to name
        weights_path = os.path.join(config.BASE_DIR, "../Depth-Anything-3/da3_streaming/weights")
        
        try:
            self.model = DepthAnything3.from_pretrained(weights_path)
            log.info(f"[DA3] Model loaded from {weights_path}")
        except Exception as e:
            log.warning(f"[DA3] Failed to load from local path {weights_path}: {e}")
            log.info(f"[DA3] Falling back to Hub with name: {self.model_name}")
            self.model = DepthAnything3.from_pretrained(self.model_name)

        self.model = self.model.to(device=self.device)
        log.info(f"[DA3] Model loaded successfully.")

    def stop(self):
        """Release VRAM."""
        if self.model is not None:
            del self.model
            self.model = None
            torch.cuda.empty_cache()
            gc.collect()
            log.info("[DA3] Engine shut down, VRAM released.")

    def infer_batched(self, image_paths, extrinsics, intrinsics,
                      batch_size=None, overlap=None):
        """
        Process images in overlapping batches with pose conditioning.

        Args:
            image_paths: List of absolute paths to images (sorted, matching pose order).
            extrinsics:  np.ndarray (N, 4, 4) — world-to-camera transforms from COLMAP.
            intrinsics:  np.ndarray (N, 3, 3) — camera intrinsic matrices.
            batch_size:  Images per batch (default from config).
            overlap:     Overlap between consecutive batches (default from config).

        Returns:
            depths: dict { index: np.ndarray (H, W) } — metric depth maps.
            confs:  dict { index: np.ndarray (H, W) } — confidence maps [0, 1].
        """
        if self.model is None:
            raise RuntimeError("[DA3] Engine not started. Call start() first.")

        if batch_size is None:
            batch_size = config.DA3_BATCH_SIZE
        if overlap is None:
            overlap = config.DA3_BATCH_OVERLAP

        n = len(image_paths)
        if n == 0:
            log.warning("[DA3] No images provided for inference.")
            return {}, {}

        # Clamp batch_size and overlap to sane values
        batch_size = min(batch_size, n)
        overlap = min(overlap, batch_size - 1)
        step = max(1, batch_size - overlap)

        log.info(f"[DA3] Processing {n} images in batches of {batch_size} "
                 f"(overlap={overlap}, step={step})")

        all_depths = {}
        all_confs = {}
        batch_num = 0

        for start in range(0, n, step):
            end = min(start + batch_size, n)
            # Don't process a tiny leftover batch smaller than 2 images
            if end - start < 2 and start > 0:
                # Extend the previous batch instead
                end = n
                start = max(0, end - batch_size)

            batch_imgs = image_paths[start:end]
            batch_exts = extrinsics[start:end]
            batch_ixts = intrinsics[start:end]

            batch_num += 1
            log.info(f"[DA3] Batch {batch_num}: images [{start}:{end}] "
                     f"({end - start} frames)")

            try:
                prediction = self.model.inference(
                    image=batch_imgs,
                    extrinsics=batch_exts,
                    intrinsics=batch_ixts,
                    align_to_input_ext_scale=True,
                    process_res=config.DA3_PROCESS_RES,
                )

                # Extract results
                batch_depths = prediction.depth   # (B, H, W)
                batch_confs = prediction.conf if hasattr(prediction, 'conf') and prediction.conf is not None else None

                for i, idx in enumerate(range(start, end)):
                    depth_i = batch_depths[i]

                    if batch_confs is not None:
                        conf_i = batch_confs[i]
                    else:
                        # If no confidence, assume full confidence
                        conf_i = np.ones_like(depth_i, dtype=np.float32)

                    if idx in all_depths:
                        # Overlap region: weighted average for continuity
                        old_conf = all_confs[idx]
                        new_conf = conf_i
                        total_conf = old_conf + new_conf + 1e-8
                        all_depths[idx] = (
                            all_depths[idx] * old_conf + depth_i * new_conf
                        ) / total_conf
                        all_confs[idx] = np.maximum(old_conf, new_conf)
                    else:
                        all_depths[idx] = depth_i.copy()
                        all_confs[idx] = conf_i.copy()

                log.info(f"[DA3] Batch {batch_num} complete.")

            except torch.cuda.OutOfMemoryError:
                log.error(f"[DA3] CUDA OOM on batch {batch_num}! "
                          f"Reduce DA3_BATCH_SIZE (currently {batch_size}).")
                torch.cuda.empty_cache()
                gc.collect()
                # Skip this batch but continue
                continue

            except Exception as e:
                log.error(f"[DA3] Batch {batch_num} failed: {e}", exc_info=True)
                continue

            finally:
                # Aggressive VRAM cleanup between batches
                if 'prediction' in locals():
                    del prediction
                torch.cuda.empty_cache()
                gc.collect()

            # Stop if we've reached the end
            if end >= n:
                break

        log.info(f"[DA3] Inference complete. {len(all_depths)}/{n} frames processed.")
        return all_depths, all_confs

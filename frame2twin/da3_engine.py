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
  - OOM auto-recovery: halves batch size on CUDA OOM instead of permanent failure.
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
    Memory-safe, batched DA3 inference engine with OOM auto-recovery.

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

    def _infer_single_batch(self, batch_imgs, batch_exts, batch_ixts, process_res):
        """
        Run inference on a single batch. Separated out so OOM recovery
        can retry with smaller batch sizes.

        Returns:
            prediction object with .depth and optionally .conf attributes.
        """
        return self.model.inference(
            image=batch_imgs,
            extrinsics=batch_exts,
            intrinsics=batch_ixts,
            align_to_input_ext_scale=True,
            process_res=process_res,
        )

    def _infer_with_oom_recovery(self, batch_imgs, batch_exts, batch_ixts,
                                  process_res, min_batch_size=None):
        """
        Run inference with automatic batch-size halving on CUDA OOM.

        Instead of permanently dropping a batch on OOM, this function:
          1. Catches the OOM error
          2. Halves the batch size
          3. Flushes VRAM
          4. Retries with smaller sub-batches
          5. Repeats until min_batch_size is reached

        Returns:
            List of (depth_array, conf_array) tuples, one per input image.
        """
        if min_batch_size is None:
            min_batch_size = getattr(config, 'DA3_MIN_BATCH_SIZE', 1)

        n = len(batch_imgs)
        current_batch_size = n

        while current_batch_size >= min_batch_size:
            results = []
            success = True

            for sub_start in range(0, n, current_batch_size):
                sub_end = min(sub_start + current_batch_size, n)
                sub_imgs = batch_imgs[sub_start:sub_end]
                sub_exts = batch_exts[sub_start:sub_end]
                sub_ixts = batch_ixts[sub_start:sub_end]

                # Need at least 2 images for DA3 pose-conditioning
                if len(sub_imgs) < 2 and sub_start > 0:
                    # Extend to include one from previous
                    sub_start_adj = max(0, sub_start - 1)
                    sub_imgs = batch_imgs[sub_start_adj:sub_end]
                    sub_exts = batch_exts[sub_start_adj:sub_end]
                    sub_ixts = batch_ixts[sub_start_adj:sub_end]
                    offset = sub_start - sub_start_adj
                else:
                    offset = 0

                try:
                    prediction = self._infer_single_batch(
                        sub_imgs, sub_exts, sub_ixts, process_res
                    )

                    sub_depths = prediction.depth
                    sub_confs = (prediction.conf
                                 if hasattr(prediction, 'conf') and prediction.conf is not None
                                 else None)

                    for i in range(offset, len(sub_imgs)):
                        depth_i = sub_depths[i]
                        if sub_confs is not None:
                            conf_i = sub_confs[i]
                        else:
                            conf_i = np.ones_like(depth_i, dtype=np.float32)
                        results.append((depth_i, conf_i))

                    del prediction
                    torch.cuda.empty_cache()

                except torch.cuda.OutOfMemoryError:
                    # OOM — halve and retry the ENTIRE batch from scratch
                    new_size = max(min_batch_size, current_batch_size // 2)
                    log.warning(
                        f"[DA3] CUDA OOM with batch_size={current_batch_size}. "
                        f"Halving to {new_size} and retrying..."
                    )
                    torch.cuda.empty_cache()
                    gc.collect()
                    current_batch_size = new_size
                    success = False
                    break

            if success:
                return results

        # If we get here, even min_batch_size failed
        log.error(
            f"[DA3] FATAL: OOM even with batch_size={min_batch_size}. "
            f"Reduce DA3_PROCESS_RES (currently {process_res}) or free GPU memory."
        )
        return None

    def infer_batched(self, image_paths, extrinsics, intrinsics,
                      batch_size=None, overlap=None, cache_dir=None):
        """
        Process images in overlapping batches with pose conditioning.
        Features OOM auto-recovery: halves batch size instead of permanent failure.

        Args:
            image_paths: List of absolute paths to images (sorted, matching pose order).
            extrinsics:  np.ndarray (N, 4, 4) — world-to-camera transforms from COLMAP.
            intrinsics:  np.ndarray (N, 3, 3) — camera intrinsic matrices.
            batch_size:  Images per batch (default from config).
            overlap:     Overlap between consecutive batches (default from config).
            cache_dir:   Path to cache directory for saving/resuming batch npz files.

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
                end = n
                start = max(0, end - batch_size)

            batch_imgs = image_paths[start:end]
            batch_exts = extrinsics[start:end]
            batch_ixts = intrinsics[start:end]

            batch_num += 1
            log.info(f"[DA3] Batch {batch_num}: images [{start}:{end}] "
                     f"({end - start} frames)")

            # Checkpoint: Check if this batch is already done
            batch_depth_file = os.path.join(cache_dir, f"batch_depth_{batch_num:04d}.npz") if cache_dir else None
            batch_conf_file = os.path.join(cache_dir, f"batch_conf_{batch_num:04d}.npz") if cache_dir else None

            if getattr(config, "CHECKPOINT_DA3", False) and batch_depth_file and os.path.exists(batch_depth_file):
                log.info(f"[DA3] Skipping Batch {batch_num} (found in cache)")
                try:
                    loaded_depths = np.load(batch_depth_file)
                    loaded_confs = np.load(batch_conf_file) if os.path.exists(batch_conf_file) else None

                    for i, idx in enumerate(range(start, end)):
                        all_depths[idx] = loaded_depths[str(idx)]
                        if loaded_confs is not None:
                            all_confs[idx] = loaded_confs[str(idx)]
                        else:
                            all_confs[idx] = np.ones_like(all_depths[idx])
                    continue
                except Exception as e:
                    log.warning(f"[DA3] Failed to load batch cache: {e}. Re-running.")

            # --- OOM-safe inference ---
            try:
                results = self._infer_with_oom_recovery(
                    batch_imgs, batch_exts, batch_ixts,
                    config.DA3_PROCESS_RES
                )

                if results is None:
                    log.error(f"[DA3] Batch {batch_num} failed permanently (OOM). Skipping.")
                    continue

                for i, idx in enumerate(range(start, end)):
                    if i >= len(results):
                        break
                    depth_i, conf_i = results[i]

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

                # Save batch checkpoint
                if cache_dir and getattr(config, "CHECKPOINT_DA3", False):
                    batch_depth_dict = {str(idx): all_depths[idx] for idx in range(start, end) if idx in all_depths}
                    batch_conf_dict = {str(idx): all_confs[idx] for idx in range(start, end) if idx in all_confs}
                    if batch_depth_dict:
                        np.savez_compressed(batch_depth_file, **batch_depth_dict)
                        np.savez_compressed(batch_conf_file, **batch_conf_dict)

                log.info(f"[DA3] Batch {batch_num} complete.")

            except Exception as e:
                log.error(f"[DA3] Batch {batch_num} failed: {e}", exc_info=True)
                continue

            finally:
                torch.cuda.empty_cache()
                gc.collect()

            # Stop if we've reached the end
            if end >= n:
                break

        log.info(f"[DA3] Inference complete. {len(all_depths)}/{n} frames processed.")
        return all_depths, all_confs

    def infer_sample(self, image_paths, extrinsics, intrinsics):
        """
        Quick inference on a small sample (for scale estimation).
        No batching, no caching — just runs and returns.
        """
        if self.model is None:
            raise RuntimeError("[DA3] Engine not started. Call start() first.")

        results = self._infer_with_oom_recovery(
            image_paths, extrinsics, intrinsics,
            config.DA3_PROCESS_RES
        )

        if results is None:
            return {}, {}

        depths = {}
        confs = {}
        for i, (d, c) in enumerate(results):
            depths[i] = d
            confs[i] = c

        return depths, confs

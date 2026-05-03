"""
GPU model manager — ensures only one large model in VRAM at a time.

Handles loading DA3 and BUFFER-X with proper cleanup between switches.

DA3 API Reference (from api.py):
  - DepthAnything3.from_pretrained(model_dir) → model
  - model.inference(images, use_ray_pose=True, ...) → Prediction
  - model.forward(imgs_tensor, use_ray_pose=True, ...) → dict[str, Tensor]

BUFFER-X API Reference (from BUFFERX.py):
  - BufferX(cfg) constructor
  - model(data_source) → (pose_4x4, times, n_inliers, n_mutual, n_inlier_ind, scales_used)
  - data_source must contain {"src_fds_pcd": [N,3], "tgt_fds_pcd": [M,3]}
  - Output pose is numpy [4,4], NOT tensor
"""

import gc
import sys
import time
from pathlib import Path
from typing import Optional

from utils.logging_setup import get_logger
from core.resource_monitor import get_gpu_free_mb

log = get_logger("gpu_manager")

_PLAYGROUND_ROOT = Path(__file__).resolve().parents[2]


class GPUManager:
    """
    Ensures mutual exclusion of large GPU models.

    Before loading a new model, unloads the current one and
    waits for VRAM to actually free (CUDA lazy deallocation).
    """

    def __init__(self, device: str = "cuda:0", min_free_mb: float = 4000):
        self.device = device
        self.min_free_mb = min_free_mb
        self._current_tag: Optional[str] = None
        self._model = None
        self._extras: dict = {}

    @property
    def current_model(self):
        return self._model

    @property
    def current_tag(self) -> Optional[str]:
        return self._current_tag

    def unload(self):
        """Unload whatever model is currently in VRAM."""
        if self._current_tag is None:
            return

        tag = self._current_tag
        log.info(f"Unloading {tag} from GPU...")

        del self._model
        self._model = None
        for key in list(self._extras.keys()):
            del self._extras[key]
        self._extras.clear()
        self._current_tag = None

        try:
            import torch
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        except Exception:
            pass
        gc.collect()

        # Wait for VRAM to actually free (CUDA is async)
        for _ in range(20):
            free = get_gpu_free_mb()
            if free >= self.min_free_mb:
                log.info(f"Unloaded {tag}. VRAM free: {free:.0f}MB")
                return
            time.sleep(0.5)

        log.warning(f"VRAM only {get_gpu_free_mb():.0f}MB free after unloading {tag}")

    def load_da3(self, model_dir: str, process_res: int):
        """
        Load Depth-Anything-3 model via the public API.

        IMPORTANT: Uses DepthAnything3 (from api.py), NOT DepthAnything3Net (internal).
        The public API provides:
          - from_pretrained() for weight loading
          - inference() for high-level usage (handles preprocessing)
          - forward() for low-level tensor-in/dict-out usage
        """
        self.unload()
        log.info(f"Loading DA3 from {model_dir} (process_res={process_res})...")

        import torch

        # Check VRAM before loading
        free_mb = get_gpu_free_mb()
        log.info(f"  VRAM before load: {free_mb:.0f}MB")
        if free_mb < 2000:
            log.warning(f"  Low VRAM ({free_mb:.0f}MB) — DA3 may OOM during loading")

        # Add DA3 source dirs
        da3_root = _PLAYGROUND_ROOT / "Depth-Anything-3"
        da3_src = da3_root / "src"
        for p in [str(da3_root), str(da3_src)]:
            if p not in sys.path:
                sys.path.insert(0, p)

        model = None
        errors = []

        # Attempt 1: Public API (CORRECT — this is the intended usage)
        try:
            from depth_anything_3.api import DepthAnything3
            model = DepthAnything3.from_pretrained(model_dir)
            log.info("  Loaded via DepthAnything3 public API")
        except Exception as e:
            errors.append(f"depth_anything_3.api.DepthAnything3: {e}")

        # Attempt 2: Direct model class (fallback for non-HuggingFace weight layout)
        if model is None:
            try:
                from depth_anything_3.api import DepthAnything3
                # Try constructing with model name and loading weights manually
                model = DepthAnything3(model_name="da3-large")
                weights_path = Path(model_dir)
                safetensors_file = weights_path / "model.safetensors"
                pytorch_file = weights_path / "pytorch_model.bin"

                if safetensors_file.exists():
                    from safetensors.torch import load_file
                    state_dict = load_file(str(safetensors_file))
                    model.load_state_dict(state_dict, strict=False)
                    log.info("  Loaded weights from model.safetensors")
                elif pytorch_file.exists():
                    state_dict = torch.load(str(pytorch_file), map_location="cpu", weights_only=False)
                    model.load_state_dict(state_dict, strict=False)
                    log.info("  Loaded weights from pytorch_model.bin")
                else:
                    errors.append(f"No weight files found in {model_dir}")
                    model = None
            except Exception as e:
                errors.append(f"Manual DepthAnything3 construction: {e}")
                model = None

        # Attempt 3: Streaming DA3 variant
        if model is None:
            try:
                from da3_streaming.da3_streaming import DA3Streaming
                model = DA3Streaming(model_dir, process_length=15)
                log.info("  Loaded via DA3Streaming")
            except Exception as e:
                errors.append(f"da3_streaming: {e}")

        if model is None:
            log.error("Failed to load DA3 model. Tried:")
            for err in errors:
                log.error(f"  - {err}")
            raise ImportError(
                f"Cannot load DA3 model from {model_dir}.\n"
                f"Expected either HuggingFace format (config.json + model.safetensors)\n"
                f"or pytorch format (pytorch_model.bin) in the model directory."
            )

        model = model.to(self.device)
        model.eval()

        self._model = model
        self._current_tag = "da3"
        self._extras["process_res"] = process_res

        log.info(f"DA3 loaded. VRAM free: {get_gpu_free_mb():.0f}MB")
        return model

    def load_bufferx(self, weights_dir: str, scene_type: str = "indoor"):
        """
        Load BUFFER-X model with pretrained weights.

        CRITICAL DESIGN DECISIONS (from BUFFER-X paper analysis):
        1. NO DataParallel — BUFFER-X returns a tuple (not tensor), and
           DataParallel corrupts non-tensor outputs. Single-GPU is fine.
        2. Geometric bootstrapping is internal — voxel size is auto-determined
           by sphericity analysis (Paper Eq. 3), not by our pipeline config.
        3. pose_refine=True enables ICP post-refinement for maximum accuracy.
        4. enable_early_exit=True uses BUFFER-X-Lite's adaptive scale selection
           (Paper §V-A) — processes only middle scale if confident enough.
        """
        self.unload()
        log.info(f"Loading BUFFER-X ({scene_type}) from {weights_dir}...")

        import torch

        # Check VRAM before loading
        free_mb = get_gpu_free_mb()
        log.info(f"  VRAM before load: {free_mb:.0f}MB")

        # ── BUFFER-X import isolation ────────────────────────────────
        # BUFFER-X does `import utils.common` internally.
        # Problem: BUFFER-X/utils/ has NO __init__.py (namespace pkg),
        # but test-pipeline/utils/ HAS __init__.py (regular pkg).
        # Python ALWAYS prefers regular packages, so even with BUFFER-X
        # first on sys.path, Python finds OUR utils → "no module utils.common".
        #
        # Fix: temporarily REMOVE test-pipeline paths from sys.path
        # AND evict cached modules, so Python can only find BUFFER-X's utils.
        bufferx_root = _PLAYGROUND_ROOT / "BUFFER-X"
        pipeline_root = str(_PLAYGROUND_ROOT / "test-pipeline")

        # 1. Save and remove paths that contain our conflicting utils/
        saved_paths = []
        for p in list(sys.path):
            if pipeline_root in p or p == pipeline_root:
                saved_paths.append(p)
                sys.path.remove(p)

        # 2. Ensure BUFFER-X root is first
        bx_str = str(bufferx_root)
        if bx_str not in sys.path:
            sys.path.insert(0, bx_str)

        # 3. Evict cached modules that collide
        saved_modules = {}
        for key in list(sys.modules.keys()):
            if key == 'utils' or key.startswith('utils.') or key == 'config':
                saved_modules[key] = sys.modules.pop(key)

        try:
            from config import make_cfg
            from models.BUFFERX import BufferX
        finally:
            # 4. Restore our paths
            for p in saved_paths:
                if p not in sys.path:
                    sys.path.append(p)
            # 5. Restore our modules (only if BUFFER-X didn't register same key)
            for key, mod in saved_modules.items():
                if key not in sys.modules:
                    sys.modules[key] = mod

        # Select config based on scene type
        # 3DMatch = indoor (0.3m des_r, 0.035 voxel) — from Table I
        # KITTI = outdoor (3.0m des_r, 0.3 voxel)
        dataset_map = {
            "indoor": "3DMatch",
            "outdoor": "KITTI",
            "large_indoor": "3DLoMatch",
        }
        dataset_name = dataset_map.get(scene_type, "3DMatch")
        cfg = make_cfg(dataset_name)

        # CRITICAL: Set test mode for inference (enables PoseEstimator)
        cfg.stage = "test"

        # Enable pose refinement for best accuracy (Paper §IV-C)
        cfg.test.pose_refine = True
        cfg.test.enable_timing = False

        # Enable early exit (BUFFER-X-Lite, Paper §V-A)
        # Process middle scale first; exit early if confident
        cfg.match.enable_early_exit = True
        cfg.match.early_exit_min_inliers = 30

        model = BufferX(cfg)

        # Load weights for each training stage (Desc + Pose)
        weights_path = Path(weights_dir)
        for stage in cfg.train.all_stage:
            weight_file = weights_path / stage / "best.pth"
            if not weight_file.exists():
                # Try flat layout
                weight_file = weights_path / f"{stage}_best.pth"
            if not weight_file.exists():
                log.warning(f"  Weight file not found: {weight_file}")
                continue

            state_dict = torch.load(weight_file, map_location=self.device, weights_only=False)

            # Filter to stage-relevant tensors
            model_dict = model.state_dict()
            loaded = 0
            skipped = 0
            for k, v in state_dict.items():
                if k in model_dict and model_dict[k].shape == v.shape:
                    model_dict[k] = v
                    loaded += 1
                elif k in model_dict:
                    log.debug(f"    Shape mismatch {k}: model={model_dict[k].shape} weight={v.shape}")
                    skipped += 1
            model.load_state_dict(model_dict)
            log.info(f"  Loaded {stage} weights ({loaded} tensors, {skipped} skipped)")

        # Move to GPU — NO DataParallel!
        # Reason: BUFFER-X forward() returns a tuple (pose, times, inliers, ...),
        # not a tensor. DataParallel's gather() cannot handle non-tensor outputs
        # and either crashes or corrupts the result.
        model = model.to(self.device)
        model.eval()

        self._model = model
        self._current_tag = "bufferx"
        self._extras["cfg"] = cfg

        log.info(f"BUFFER-X loaded ({dataset_name}). VRAM free: {get_gpu_free_mb():.0f}MB")
        return model, cfg

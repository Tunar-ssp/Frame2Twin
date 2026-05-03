"""
Phase 1: DA3 Chunked Depth Inference.

Loads DA3 once, processes all image chunks sequentially, saves per-frame
.npz files (depth, conf, intrinsics, extrinsics, image) and per-chunk poses.

COMPATIBILITY:
  Works with ALL DA3 model variants:
  - da3-large / da3-large-1.1   (ViT-L, ~1.2GB VRAM)
  - da3nested-giant-large       (ViT-G+ViT-L, ~8GB VRAM)
  - da3-small                   (ViT-S, ~0.5GB VRAM)
  - da3metric-large             (metric variant)

  Each variant may return different Prediction fields. This code
  handles all of them defensively.

RETRY STRATEGY:
  Only OOM errors trigger resolution/split retries.
  Code bugs (TypeError, KeyError, etc.) fail-fast with a clear message.
"""

import gc
import json
import sys
import numpy as np
import torch
from pathlib import Path

from config_schema import PipelineConfig
from core.checkpoint import CheckpointManager
from core.chunk_planner import Chunk, plan_chunks
from core.gpu_manager import GPUManager
from utils.logging_setup import get_logger

log = get_logger("phase1")

_PLAYGROUND_ROOT = Path(__file__).resolve().parents[2]


# ─── Custom exception to distinguish OOM from other errors ────────────────

class _OOMError(Exception):
    """Raised when CUDA runs out of memory during inference."""
    pass


# ─── Main entry point ─────────────────────────────────────────────────────

def run(
    cfg: PipelineConfig,
    phase_hash: str,
    accepted_images: list[str],
    gap_indices: list[int],
    gpu: GPUManager,
) -> list[Chunk]:
    """Run Phase 1: DA3 Depth Inference on all chunks."""

    work_dir = Path(cfg.output.work_dir) / "phase1"
    ckpt = CheckpointManager(work_dir, phase_hash)

    chunks = plan_chunks(
        accepted_images,
        chunk_size=cfg.da3.chunk_size,
        overlap=cfg.da3.overlap,
        gap_indices=gap_indices,
    )

    if ckpt.phase_complete():
        ckpt.print_resume_summary()
        return chunks

    ckpt.clean_stale()
    log.info(f"Phase 1: {len(chunks)} chunks from {len(accepted_images)} images "
             f"(size={cfg.da3.chunk_size}, overlap={cfg.da3.overlap})")

    _setup_da3_path()

    model = gpu.load_da3(cfg.da3.model_dir, cfg.da3.process_res)
    base_res = cfg.da3.process_res

    has_api = hasattr(model, 'inference')
    log.info(f"  API: {'inference()' if has_api else 'forward()'} | res={base_res}")

    dispatch = _process_chunk_api if has_api else _process_chunk_raw

    failed = []
    done_count = 0
    skipped_count = 0

    for chunk in chunks:
        cname = f"chunk_{chunk.chunk_id:03d}"

        if ckpt.unit_complete(cname):
            skipped_count += 1
            continue

        n_frames = len(chunk.frame_indices)
        log.info(f"  {cname}: frames {chunk.frame_indices[0]}-{chunk.frame_indices[-1]} ({n_frames})")

        try:
            result = _run_with_oom_retries(dispatch, model, chunk, cname, work_dir, cfg, base_res)
            ckpt.mark_unit_done(cname, {
                "frames": result["n_frames"],
                "depth_shape": result["depth_shape"],
                "has_poses": result["has_poses"],
            })
            done_count += 1
            log.info(f"    ✓ {result['n_frames']}f {result['depth_shape'][1]}×{result['depth_shape'][2]} "
                     f"{'metric' if result['is_metric'] else 'relative'}")

        except _OOMError:
            log.error(f"    ✗ OOM: all retry tiers exhausted")
            failed.append(chunk.chunk_id)

        except Exception as e:
            # Code bug — fail fast, don't retry
            log.error(f"    ✗ BUG: {type(e).__name__}: {e}")
            log.debug("Full traceback:", exc_info=True)
            failed.append(chunk.chunk_id)

    if skipped_count:
        log.info(f"  ({skipped_count} chunks cached)")

    ckpt.mark_phase_done({
        "n_chunks": len(chunks),
        "completed": done_count,
        "skipped": skipped_count,
        "failed": len(failed),
        "failed_ids": failed,
        "total_frames": len(accepted_images),
        "process_res": base_res,
    })
    gpu.unload()
    log.info(f"Phase 1 done: {done_count} ok, {skipped_count} cached, {len(failed)} failed")
    return chunks


# ─── OOM retry ladder ─────────────────────────────────────────────────────

def _run_with_oom_retries(dispatch, model, chunk, cname, work_dir, cfg, base_res) -> dict:
    """
    Try inference with increasingly aggressive VRAM reduction.
    Only retries on OOM. Any other exception propagates immediately.

    Tiers:
      0: full chunk at base_res
      1: full chunk at base_res - 56
      2: split in half at base_res - 84
      3: pairs at 140
    """
    # Tier 0
    try:
        return dispatch(model, chunk, cname, work_dir, cfg, base_res)
    except _OOMError:
        pass

    # Tier 1: lower resolution
    res1 = max(base_res - 56, 140)
    log.warning(f"    OOM→tier1 res={res1}")
    _flush_gpu()
    try:
        return dispatch(model, chunk, cname, work_dir, cfg, res1)
    except _OOMError:
        pass

    # Tier 2: split chunk + lower res
    res2 = max(base_res - 84, 140)
    log.warning(f"    OOM→tier2 split+res={res2}")
    _flush_gpu()
    mid = len(chunk.frame_indices) // 2
    sub_a = Chunk(chunk.chunk_id, chunk.frame_indices[:mid],
                  chunk.image_paths[:mid], chunk.overlap_with_prev)
    sub_b = Chunk(chunk.chunk_id, chunk.frame_indices[mid:],
                  chunk.image_paths[mid:], 0)
    try:
        result_a = dispatch(model, sub_a, cname, work_dir, cfg, res2)
        _flush_gpu()
        result_b = dispatch(model, sub_b, cname, work_dir, cfg, res2)
        # Merge results
        return {
            "n_frames": result_a["n_frames"] + result_b["n_frames"],
            "depth_shape": result_a["depth_shape"],
            "has_poses": result_a["has_poses"] and result_b["has_poses"],
            "is_metric": result_a["is_metric"],
        }
    except _OOMError:
        pass

    # Tier 3: pairs at minimum resolution
    min_res = 140
    log.warning(f"    OOM→tier3 pairs@{min_res}")
    _flush_gpu()
    total_frames = 0
    last_result = None
    for i in range(0, len(chunk.frame_indices), 2):
        end = min(i + 2, len(chunk.frame_indices))
        if end - i < 2:
            break  # single frame can't be processed
        micro = Chunk(chunk.chunk_id, chunk.frame_indices[i:end],
                      chunk.image_paths[i:end], 0)
        _flush_gpu()
        last_result = dispatch(model, micro, cname, work_dir, cfg, min_res)
        total_frames += last_result["n_frames"]

    if total_frames > 0 and last_result is not None:
        return {
            "n_frames": total_frames,
            "depth_shape": last_result["depth_shape"],
            "has_poses": last_result["has_poses"],
            "is_metric": last_result["is_metric"],
        }

    raise _OOMError(f"{cname}: all 4 OOM retry tiers exhausted")


# ─── Inference via DA3 inference() API ─────────────────────────────────────

def _process_chunk_api(
    model, chunk: Chunk, cname: str, work_dir: Path,
    cfg: PipelineConfig, process_res: int,
) -> dict:
    """
    Process chunk via DA3 inference() API.
    Returns metadata dict on success. Raises _OOMError on CUDA OOM.
    Any other error (TypeError, ValueError, etc.) propagates directly.
    """
    chunk_dir = work_dir / cname
    chunk_dir.mkdir(parents=True, exist_ok=True)

    # Filter valid paths
    valid_paths, valid_indices = [], []
    for idx, path in zip(chunk.frame_indices, chunk.image_paths):
        if Path(path).exists():
            valid_paths.append(path)
            valid_indices.append(idx)

    if len(valid_paths) < 2:
        raise ValueError(f"{cname}: only {len(valid_paths)} images (need ≥2)")

    S = len(valid_paths)

    try:
        prediction = model.inference(
            image=valid_paths,
            use_ray_pose=cfg.da3.use_ray_pose,
            process_res=process_res,
            process_res_method="upper_bound_resize",
            export_dir=None,
        )
    except torch.cuda.OutOfMemoryError:
        raise _OOMError(f"CUDA OOM at res={process_res}")

    # ── Extract outputs defensively (varies by model) ──────────────

    depth = prediction.depth  # (S, H, W) numpy — always present
    conf = _safe_conf(prediction)
    K = _safe_intrinsics(prediction, depth)
    poses = _safe_poses(prediction, S)
    is_metric = _safe_is_metric(prediction)
    scale_factor = _safe_scale_factor(prediction)
    images = getattr(prediction, 'processed_images', None)

    # ── Sanitize depth ─────────────────────────────────────────────

    bad = ~np.isfinite(depth)
    if bad.any():
        depth[bad] = 0.0
        conf[bad] = 0.0

    neg = depth < 0
    if neg.any():
        depth[neg] = 0.0
        conf[neg] = 0.0

    if not np.all(np.isfinite(poses)):
        raise ValueError(f"{cname}: NaN/Inf in poses")

    # ── Save per-frame .npz ────────────────────────────────────────

    for s in range(S):
        frame_path = chunk_dir / f"frame_{valid_indices[s]:04d}.npz"
        save_data = {
            "depth": depth[s],
            "conf": conf[s],
            "intrinsics": K[s],
            "extrinsics": poses[s],
        }
        if images is not None:
            save_data["image"] = images[s]
        np.savez_compressed(frame_path, **save_data)

    np.save(chunk_dir / "chunk_poses.npy", poses)

    # Save metadata
    meta = {
        "n_frames": S,
        "frame_indices": valid_indices,
        "is_metric": is_metric,
        "scale_factor": scale_factor,
        "use_ray_pose": cfg.da3.use_ray_pose,
        "process_res": process_res,
        "depth_shape": list(depth.shape),
    }
    with open(chunk_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    del prediction
    torch.cuda.empty_cache()

    return {
        "n_frames": S,
        "depth_shape": list(depth.shape),
        "has_poses": bool(np.any(poses[:, :3, :3] != 0)),
        "is_metric": is_metric,
    }


# ─── Inference via raw forward() ──────────────────────────────────────────

def _process_chunk_raw(
    model, chunk: Chunk, cname: str, work_dir: Path,
    cfg: PipelineConfig, process_res: int,
) -> dict:
    """
    Fallback: raw forward() when inference() is unavailable.
    Raises _OOMError on CUDA OOM.
    """
    import cv2

    chunk_dir = work_dir / cname
    chunk_dir.mkdir(parents=True, exist_ok=True)

    images_raw, valid_indices = [], []
    for idx, path in zip(chunk.frame_indices, chunk.image_paths):
        img = cv2.imread(path)
        if img is None:
            continue
        images_raw.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        valid_indices.append(idx)

    if len(images_raw) < 2:
        raise ValueError(f"{cname}: only {len(images_raw)} readable images (need ≥2)")

    target_H, target_W = _compute_uniform_size(images_raw, process_res)
    resized = [cv2.resize(img, (target_W, target_H)) for img in images_raw]
    S = len(resized)

    # Build normalized tensor
    batch = np.stack(resized, axis=0).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    batch = (batch - mean) / std
    batch = np.transpose(batch, (0, 3, 1, 2))
    batch_tensor = torch.from_numpy(batch).unsqueeze(0).to(cfg.da3.device)

    try:
        with torch.no_grad():
            output = model(batch_tensor, use_ray_pose=cfg.da3.use_ray_pose)
    except torch.cuda.OutOfMemoryError:
        raise _OOMError(f"CUDA OOM at res={process_res}")

    # Extract outputs
    if "depth" not in output:
        raise KeyError(f"{cname}: no 'depth' in output. Keys: {list(output.keys())}")

    depth = output["depth"]
    if isinstance(depth, torch.Tensor):
        depth = depth.squeeze(0)
        if depth.dim() == 4:  # (S, 1, H, W)
            depth = depth.squeeze(1)
        depth = depth.cpu().numpy()

    conf = _extract_raw_conf(output, depth)
    K = _extract_raw_intrinsics(output, S, target_H, target_W)
    E = _extract_raw_extrinsics(output, S)
    poses = _build_4x4_poses(E, S)

    # Sanitize
    bad = ~np.isfinite(depth)
    if bad.any():
        depth[bad] = 0.0
        conf[bad] = 0.0

    neg = depth < 0
    if neg.any():
        depth[neg] = 0.0
        conf[neg] = 0.0

    if not np.all(np.isfinite(poses)):
        raise ValueError(f"{cname}: NaN/Inf in poses")

    # Save
    for s in range(S):
        frame_path = chunk_dir / f"frame_{valid_indices[s]:04d}.npz"
        np.savez_compressed(
            frame_path,
            depth=depth[s], conf=conf[s],
            intrinsics=K[s], extrinsics=poses[s],
            image=resized[s],
        )
    np.save(chunk_dir / "chunk_poses.npy", poses)

    del batch_tensor, output
    torch.cuda.empty_cache()

    return {
        "n_frames": S,
        "depth_shape": list(depth.shape),
        "has_poses": bool(np.any(poses[:, :3, :3] != 0)),
        "is_metric": False,
    }


# ─── Safe extraction helpers (handle all model variants) ──────────────────

def _safe_conf(prediction) -> np.ndarray:
    """Extract confidence, fallback to ones if missing/None."""
    conf = getattr(prediction, 'conf', None)
    if conf is None or (hasattr(conf, '__len__') and len(conf) == 0):
        return np.ones_like(prediction.depth)
    if isinstance(conf, np.ndarray):
        return conf
    return np.ones_like(prediction.depth)


def _safe_intrinsics(prediction, depth: np.ndarray) -> np.ndarray:
    """Extract intrinsics, build default if missing."""
    K = getattr(prediction, 'intrinsics', None)
    if K is not None and isinstance(K, np.ndarray) and K.ndim >= 2:
        return K
    # Build default: focal = width, principal = center
    S, H, W = depth.shape
    K = np.zeros((S, 3, 3), dtype=np.float32)
    for s in range(S):
        K[s] = np.array([[W, 0, W/2], [0, W, H/2], [0, 0, 1]], dtype=np.float32)
    return K


def _safe_poses(prediction, S: int) -> np.ndarray:
    """Extract extrinsics → 4×4 poses, handling (N,3,4) and (N,4,4) shapes."""
    E = getattr(prediction, 'extrinsics', None)
    if E is None or not isinstance(E, np.ndarray):
        return np.tile(np.eye(4, dtype=np.float64), (S, 1, 1))

    if E.ndim == 2:
        # Single pose — expand
        E = E[np.newaxis, ...]

    if E.shape[-2:] == (4, 4):
        return E.astype(np.float64)
    elif E.shape[-2:] == (3, 4):
        poses = np.zeros((S, 4, 4), dtype=np.float64)
        for s in range(min(S, E.shape[0])):
            poses[s, :3, :] = E[s]
            poses[s, 3, 3] = 1.0
        return poses
    elif E.shape[-2:] == (3, 3):
        # Rotation only, no translation
        poses = np.zeros((S, 4, 4), dtype=np.float64)
        for s in range(min(S, E.shape[0])):
            poses[s, :3, :3] = E[s]
            poses[s, 3, 3] = 1.0
        return poses
    else:
        log.warning(f"  Unknown extrinsics shape {E.shape} → identity")
        return np.tile(np.eye(4, dtype=np.float64), (S, 1, 1))


def _safe_is_metric(prediction) -> bool:
    """
    DA3 uses addict.Dict internally. getattr on a missing key
    returns an empty Dict() instead of the default.
    Handle: int, bool, dict (empty = False), AddictDict, anything.
    """
    raw = getattr(prediction, 'is_metric', 0)
    if isinstance(raw, (bool, int, float)):
        return bool(raw)
    if isinstance(raw, dict):
        return bool(raw)  # empty dict → False
    # addict.Dict or other
    try:
        return bool(raw)
    except (TypeError, ValueError):
        return False


def _safe_scale_factor(prediction) -> float | None:
    """Extract scale_factor, handling tensors, Dicts, None."""
    raw = getattr(prediction, 'scale_factor', None)
    if raw is None:
        return None
    if isinstance(raw, dict) and len(raw) == 0:
        return None  # addict.Dict empty
    if isinstance(raw, torch.Tensor):
        return float(raw.item())
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


# ─── Raw forward() extraction helpers ─────────────────────────────────────

def _extract_raw_conf(output: dict, depth: np.ndarray) -> np.ndarray:
    for key in ["depth_conf", "conf", "confidence"]:
        val = output.get(key, None)
        if val is not None:
            if isinstance(val, torch.Tensor):
                val = val.squeeze(0).cpu().numpy()
            if val.shape == depth.shape:
                return val
    return np.ones_like(depth)


def _extract_raw_intrinsics(output: dict, S: int, H: int, W: int) -> np.ndarray:
    for key in ["intrinsics", "K"]:
        val = output.get(key, None)
        if val is not None:
            if isinstance(val, torch.Tensor):
                val = val.squeeze(0).cpu().numpy()
            return val
    K = np.zeros((S, 3, 3), dtype=np.float32)
    for s in range(S):
        K[s] = np.array([[W, 0, W/2], [0, W, H/2], [0, 0, 1]], dtype=np.float32)
    return K


def _extract_raw_extrinsics(output: dict, S: int) -> np.ndarray:
    for key in ["extrinsics", "E"]:
        val = output.get(key, None)
        if val is not None:
            if isinstance(val, torch.Tensor):
                val = val.squeeze(0).cpu().numpy()
            return val
    E = np.zeros((S, 3, 4), dtype=np.float32)
    for s in range(S):
        E[s] = np.eye(3, 4, dtype=np.float32)
    return E


def _build_4x4_poses(E: np.ndarray, S: int) -> np.ndarray:
    if E.shape[-2:] == (4, 4):
        return E.astype(np.float64)
    poses = np.zeros((S, 4, 4), dtype=np.float64)
    for s in range(min(S, E.shape[0])):
        if E.shape[-2:] == (3, 4):
            poses[s, :3, :] = E[s]
        elif E.shape[-2:] == (3, 3):
            poses[s, :3, :3] = E[s]
        poses[s, 3, 3] = 1.0
    return poses


# ─── Utilities ────────────────────────────────────────────────────────────

def _flush_gpu():
    gc.collect()
    try:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    except Exception:
        pass


def _setup_da3_path():
    da3_root = _PLAYGROUND_ROOT / "Depth-Anything-3"
    da3_src = da3_root / "src"
    for p in [str(da3_root), str(da3_src)]:
        if p not in sys.path:
            sys.path.insert(0, p)


def _compute_uniform_size(images: list[np.ndarray], process_res: int) -> tuple[int, int]:
    """Compute (H, W) from median aspect ratio, rounded to 14-pixel patches."""
    aspect_ratios = [img.shape[1] / img.shape[0] for img in images]
    median_ar = float(np.median(aspect_ratios))
    if median_ar >= 1.0:
        W = process_res
        H = int(W / median_ar)
    else:
        H = process_res
        W = int(H * median_ar)
    H = max(14, (H // 14) * 14)
    W = max(14, (W // 14) * 14)
    return H, W

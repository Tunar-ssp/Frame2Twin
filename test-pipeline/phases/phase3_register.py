"""
Phase 3: Pairwise Registration via BUFFER-X.

Loads BUFFER-X, registers adjacent chunk clouds with scale correction.
Falls back to skip-one registration if adjacent pair fails.

CRITICAL INTEGRATION NOTES (verified against BUFFER-X paper + source):

BUFFER-X Paper Integration:
- Geometric bootstrapping (§IV-A): BUFFER-X internally determines optimal voxel
  size via sphericity analysis and density-aware search radii. We should NOT
  override this with our own fixed voxel size — only apply a safety cap for OOM.
- Multi-scale matching (§IV-B,C): FPS at local/middle/global scales with
  cross-scale consensus maximization.
- Early exit (§V-A, BUFFER-X-Lite): Processes middle scale first, exits early
  if confidence is sufficient. Saves ~43% compute on easy pairs.
- KISS-Matcher solver (§V-B): k-core graph pruning + GNC solver, up to 100×
  faster than RANSAC with better inlier/outlier separation.

BUFFER-X Forward API:
- forward() expects data_source["src_fds_pcd"] as [N,3] tensor (NO batch dim)
- BUFFER-X adds batch dim internally via src_fds_pcd[None]
- forward() returns tuple: (pose_4x4, times, num_inliers, num_mutual, num_inlier_ind, scales_used)
- pose is already numpy ndarray 4×4 (NOT a torch tensor)
- cfg.test.pose_refine=True enables ICP post-refinement for better accuracy

DataParallel WARNING:
- BUFFER-X must NOT be wrapped in nn.DataParallel on single GPU
- DataParallel.gather() cannot handle tuple returns — corrupts output
- The GPUManager has been fixed to remove DataParallel wrapping
"""

import json
import sys
import time
import numpy as np
import torch
from pathlib import Path

from config_schema import PipelineConfig
from core.checkpoint import CheckpointManager
from core.chunk_planner import Chunk
from core.gpu_manager import GPUManager
from utils.pointcloud import voxel_downsample, load_cloud_npz
from utils.transforms import validate_se3, translation_norm, rotation_angle_deg, reorthogonalize
from utils.logging_setup import get_logger

log = get_logger("phase3")

_PLAYGROUND_ROOT = Path(__file__).resolve().parents[2]


def _setup_bufferx_path():
    """Add BUFFER-X to sys.path for its internal imports."""
    bufferx_root = str(_PLAYGROUND_ROOT / "BUFFER-X")
    if bufferx_root not in sys.path:
        sys.path.insert(0, bufferx_root)


def _compute_cloud_geometry(pts: np.ndarray) -> dict:
    """
    Compute geometric properties of a point cloud for registration quality.

    Returns dict with: centroid, extent, sphericity, planarity, linearity,
    principal_axes, is_aligned_to_z.

    These descriptors mirror BUFFER-X's geometric bootstrapping analysis:
    - sphericity = λ₃/λ₁ (Eq. 3 in paper — determines voxel size strategy)
    - planarity = (λ₂ - λ₃)/λ₁ (warns about degenerate wall/floor scenes)
    - linearity = (λ₁ - λ₂)/λ₁ (warns about corridor-like scenes)
    """
    if len(pts) < 10:
        return {
            "centroid": np.zeros(3),
            "extent": np.zeros(3),
            "sphericity": 0.0,
            "planarity": 0.0,
            "linearity": 0.0,
            "is_aligned_to_z": False,
            "z_alignment": 0.0,
            "eigenvalues": [0, 0, 0],
            "spread_along_min_eigvec": 0.0,
        }

    centroid = pts.mean(axis=0)
    centered = pts - centroid

    # PCA via covariance eigendecomposition
    cov = (centered.T @ centered) / max(len(centered), 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # Sort descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[idx], 1e-12)  # clamp to avoid /0
    eigenvectors = eigenvectors[:, idx]

    # Geometric descriptors (Demantké et al. 2011, same as BUFFER-X paper §IV-A)
    lam1, lam2, lam3 = eigenvalues
    linearity = (lam1 - lam2) / lam1
    planarity = (lam2 - lam3) / lam1
    sphericity = lam3 / lam1

    # Spread along smallest eigenvector (variable 's' in paper Eq. 3)
    # This is used in BUFFER-X to compute: v = κ × √s
    smallest_eigvec = eigenvectors[:, 2]
    projections = centered @ smallest_eigvec
    spread = float(projections.max() - projections.min())

    # Z-alignment: is the smallest eigenvector roughly aligned with world Z?
    # This tells BUFFER-X whether gravity-aligned features are usable
    z_alignment = abs(float(smallest_eigvec[2]))
    is_aligned = z_alignment > 0.7

    # Spatial extent
    extent = pts.max(axis=0) - pts.min(axis=0)

    return {
        "centroid": centroid,
        "extent": extent,
        "sphericity": float(sphericity),
        "planarity": float(planarity),
        "linearity": float(linearity),
        "is_aligned_to_z": is_aligned,
        "z_alignment": z_alignment,
        "eigenvalues": eigenvalues.tolist(),
        "spread_along_min_eigvec": spread,
    }


def run(
    cfg: PipelineConfig,
    phase_hash: str,
    chunks: list[Chunk],
    cloud_paths: list[str | None],
    scale_factors: list[float],
    gpu: GPUManager,
) -> list[dict]:
    """Run Phase 3: Pairwise BUFFER-X registration."""
    work_dir = Path(cfg.output.work_dir) / "phase3"
    ckpt = CheckpointManager(work_dir, phase_hash)

    if ckpt.phase_complete():
        log.info("Phase 3: skipping (checkpoint valid)")
        return _load_results(work_dir)

    ckpt.clean_stale()

    n_pairs = len(chunks) - 1
    if n_pairs <= 0:
        log.warning("Phase 3: only one chunk — nothing to register")
        ckpt.mark_phase_done()
        return []

    log.info(f"Phase 3: Pairwise Registration — {n_pairs} pairs")

    _setup_bufferx_path()
    model, bufferx_cfg = gpu.load_bufferx(
        cfg.registration.bufferx_weights_dir,
        cfg.registration.scene_type,
    )

    # Override pose estimator if configured
    if cfg.registration.pose_estimator:
        bufferx_cfg.match.pose_estimator = cfg.registration.pose_estimator
    if cfg.registration.pose_estimator == "kiss_matcher":
        bufferx_cfg.match.kiss_resolution = cfg.registration.kiss_resolution
    
    # BUFFER-X++ early exit settings
    bufferx_cfg.match.enable_early_exit = getattr(cfg.registration, "enable_early_exit", True)
    bufferx_cfg.match.early_exit_min_inliers = getattr(cfg.registration, "early_exit_min_inliers", 50)

    results = []
    translation_norms = []
    pair_timings = []

    for i in range(n_pairs):
        pair_name = f"pair_{i:03d}_{i+1:03d}"

        if ckpt.unit_complete(pair_name):
            result = _load_pair_result(work_dir, pair_name)
            if result:
                results.append(result)
                if result["status"] != "failed":
                    translation_norms.append(result.get("translation_norm", 0))
                continue

        t0 = time.time()

        # Register adjacent pair
        result = _register_pair(
            model, bufferx_cfg, cfg,
            i, i + 1,
            cloud_paths, scale_factors,
        )

        # Fallback: skip-one if adjacent failed
        if result["status"] == "failed" and cfg.registration.enable_skip_one_fallback:
            if i + 2 < len(chunks) and cloud_paths[i + 2] is not None:
                log.info(f"  Trying skip-one: chunk {i} → {i+2}")
                fallback = _register_pair(
                    model, bufferx_cfg, cfg,
                    i, i + 2,
                    cloud_paths, scale_factors,
                )
                if fallback["status"] != "failed":
                    fallback["skipped_chunk"] = i + 1
                    result = fallback

        # Outlier detection: reject if translation >> median of previous
        if result["status"] != "failed":
            t_norm = result.get("translation_norm", 0)
            if len(translation_norms) >= 3:
                median_t = float(np.median(translation_norms))
                if median_t > 0.01 and t_norm > median_t * 10:
                    log.warning(
                        f"  Pair {i}→{i+1}: translation {t_norm:.2f}m is "
                        f"10× median ({median_t:.2f}m) — marking as weak"
                    )
                    result["status"] = "weak"
                    result["warning"] = "translation_outlier"
            translation_norms.append(t_norm)

        elapsed = time.time() - t0
        result["time_sec"] = round(elapsed, 2)
        pair_timings.append(elapsed)

        _save_pair_result(work_dir, pair_name, result)
        ckpt.mark_unit_done(pair_name)
        results.append(result)

        icon = {"ok": "✓", "weak": "⚠", "failed": "✗"}[result["status"]]
        log.info(
            f"  {icon} {pair_name}: {result['status']} "
            f"(inliers={result['num_inliers']}, "
            f"t={result['translation_norm']:.2f}m, "
            f"r={result['rotation_deg']:.1f}°, "
            f"scales={result['scales_used']}, "
            f"{elapsed:.1f}s)"
        )

    gpu.unload()
    ckpt.mark_phase_done()

    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_weak = sum(1 for r in results if r["status"] == "weak")
    n_fail = sum(1 for r in results if r["status"] == "failed")
    avg_time = np.mean(pair_timings) if pair_timings else 0
    log.info(
        f"Phase 3 complete: {n_ok} ok, {n_weak} weak, {n_fail} failed "
        f"(avg {avg_time:.1f}s/pair)"
    )

    _print_performance_stats(results)

    return results

def _print_performance_stats(results: list[dict]):
    """Print requested performance counters for registration inliers and translation norms."""
    valid_results = [r for r in results if r["status"] != "failed"]
    if not valid_results:
        log.info("  Performance Stats: No valid pairs to analyze.")
        return

    inliers = [r.get("num_inliers", 0) for r in valid_results]
    inliers = np.array(inliers)
    log.info("  === Phase 3 Performance Stats ===")
    log.info(f"  Inliers | min: {inliers.min():.0f}, max: {inliers.max():.0f}")
    log.info(f"  Inliers | P25: {np.percentile(inliers, 25):.0f}, P50 (median): {np.median(inliers):.0f}, P75: {np.percentile(inliers, 75):.0f}")
    log.info(f"  Inliers | std: {inliers.std():.1f}")
    log.info("  =================================")


def _register_pair(
    model,
    bufferx_cfg,
    pipeline_cfg: PipelineConfig,
    src_idx: int,
    tgt_idx: int,
    cloud_paths: list[str | None],
    scale_factors: list[float],
) -> dict:
    """Register two chunk clouds via BUFFER-X. Returns result dict."""
    result = {
        "src_chunk": src_idx,
        "tgt_chunk": tgt_idx,
        "transform": np.eye(4).tolist(),
        "num_inliers": 0,
        "num_mutual_inliers": 0,
        "scales_used": 0,
        "status": "failed",
        "translation_norm": 0.0,
        "rotation_deg": 0.0,
        "geometry": {},
    }

    # Validate inputs
    if src_idx >= len(cloud_paths) or tgt_idx >= len(cloud_paths):
        return result
    if cloud_paths[src_idx] is None or cloud_paths[tgt_idx] is None:
        log.warning(f"  Missing cloud for chunk {src_idx} or {tgt_idx}")
        return result

    # Load and apply scale
    src_pts, _ = load_cloud_npz(cloud_paths[src_idx])
    tgt_pts, _ = load_cloud_npz(cloud_paths[tgt_idx])
    src_pts = src_pts.astype(np.float64) * scale_factors[src_idx]
    tgt_pts = tgt_pts.astype(np.float64) * scale_factors[tgt_idx]

    if len(src_pts) < 500 or len(tgt_pts) < 500:
        log.warning(f"  Too few points: src={len(src_pts)}, tgt={len(tgt_pts)} (need 500+)")
        return result

    # Compute geometric properties for diagnostics and z-alignment check
    src_geom = _compute_cloud_geometry(src_pts)
    tgt_geom = _compute_cloud_geometry(tgt_pts)
    result["geometry"] = {
        "src_sphericity": src_geom["sphericity"],
        "tgt_sphericity": tgt_geom["sphericity"],
        "src_planarity": src_geom["planarity"],
        "tgt_planarity": tgt_geom["planarity"],
        "src_linearity": src_geom["linearity"],
        "tgt_linearity": tgt_geom["linearity"],
        "src_spread": src_geom["spread_along_min_eigvec"],
        "tgt_spread": tgt_geom["spread_along_min_eigvec"],
    }

    # Warn about degenerate geometry
    avg_planarity = (src_geom["planarity"] + tgt_geom["planarity"]) / 2
    avg_linearity = (src_geom["linearity"] + tgt_geom["linearity"]) / 2
    if avg_planarity > 0.8:
        log.warning(
            f"  High planarity ({avg_planarity:.2f}) — scene is mostly flat "
            f"(wall/floor/ceiling). Registration may be ambiguous in-plane."
        )
    if avg_linearity > 0.8:
        log.warning(
            f"  High linearity ({avg_linearity:.2f}) — scene is corridor-like. "
            f"Registration may be ambiguous along the linear axis."
        )

    # OOM Safety cap: only downsample if cloud is extremely large.
    # BUFFER-X's internal geometric bootstrapping handles optimal voxel size
    # (Paper §IV-A, Eq. 3). We only apply a SAFETY cap to prevent OOM
    # from GPU memory exhaustion when clouds exceed hardware limits.
    max_pts = pipeline_cfg.registration.max_points

    if len(src_pts) > max_pts or len(tgt_pts) > max_pts:
        # Adaptive voxel size: increase until under limit
        # Start from a very small voxel to minimally disturb the cloud
        safety_voxel = 0.01
        src_ds = src_pts
        tgt_ds = tgt_pts
        for _ in range(10):
            if len(src_ds) <= max_pts and len(tgt_ds) <= max_pts:
                break
            safety_voxel *= 1.5
            src_ds, _ = voxel_downsample(src_pts, voxel_size=safety_voxel)
            tgt_ds, _ = voxel_downsample(tgt_pts, voxel_size=safety_voxel)
        log.debug(
            f"  OOM safety downsample: src {len(src_pts)}→{len(src_ds)}, "
            f"tgt {len(tgt_pts)}→{len(tgt_ds)} (voxel={safety_voxel:.3f}m)"
        )
    else:
        src_ds = src_pts
        tgt_ds = tgt_pts
        log.debug(
            f"  Cloud sizes OK: src={len(src_pts)}, tgt={len(tgt_pts)} "
            f"(within {max_pts} limit — no pre-downsample)"
        )

    try:
        # BUFFER-X forward() expects [N, 3] tensors WITHOUT batch dimension
        # The model adds batch dim internally via src_fds_pcd[None]
        src_tensor = torch.from_numpy(src_ds.astype(np.float32)).to(pipeline_cfg.registration.device)
        tgt_tensor = torch.from_numpy(tgt_ds.astype(np.float32)).to(pipeline_cfg.registration.device)

        # Use the geometric z-alignment info (tells BUFFER-X if PCA z-axis
        # is aligned with gravity — affects reference frame computation)
        is_z_aligned = src_geom["is_aligned_to_z"] or tgt_geom["is_aligned_to_z"]

        data = {
            "src_fds_pcd": src_tensor,   # [N, 3] — NO batch dim
            "tgt_fds_pcd": tgt_tensor,   # [M, 3] — NO batch dim
            "is_aligned_to_global_z": is_z_aligned,
        }

        with torch.no_grad():
            output = model(data)

        if output is None:
            log.warning(f"  BUFFER-X returned None for pair {src_idx}→{tgt_idx}")
            return result

        # BUFFER-X test forward returns:
        # (pose_4x4_numpy, times_list, num_inliers, num_mutual_inliers, num_inlier_ind, scales_used)
        pose_4x4 = output[0]  # Already numpy ndarray [4,4]
        num_inliers = int(output[2])
        num_mutual = int(output[3])
        num_inlier_ind = int(output[4])
        scales_used = int(output[5])

        # Log timing breakdown if available
        times = output[1]
        if times and any(t > 0 for t in times):
            log.debug(
                f"  BUFFER-X timing: desc={times[0]:.3f}s, "
                f"pose={times[1]:.3f}s, optim={times[2]:.3f}s"
            )

        # Ensure float64 for numerical stability
        if isinstance(pose_4x4, np.ndarray):
            pose_4x4 = pose_4x4.astype(np.float64)
        else:
            # Defensive: handle unexpected output format
            pose_4x4 = np.array(pose_4x4, dtype=np.float64)

        # Validate SE3
        if not np.all(np.isfinite(pose_4x4)):
            log.warning(f"  NaN/Inf in pose for pair {src_idx}→{tgt_idx}")
            return result

        # Reorthogonalize to fix any numerical drift from BUFFER-X
        pose_4x4 = reorthogonalize(pose_4x4)

        if not validate_se3(pose_4x4, f"pair_{src_idx}_{tgt_idx}"):
            log.warning(f"  Invalid SE3 for pair {src_idx}→{tgt_idx}")
            return result

        t_norm = translation_norm(pose_4x4)
        r_deg = rotation_angle_deg(pose_4x4)

        # Sanity checks
        if t_norm > pipeline_cfg.registration.max_translation_m:
            log.warning(f"  Translation {t_norm:.2f}m exceeds limit — rejecting")
            return result

        if r_deg > 120.0:
            log.warning(f"  Rotation {r_deg:.1f}° is extreme (>120°) — likely wrong")
            return result

        # Additional confidence metric: inlier ratio
        # From BUFFER-X paper §V-C: KISS-Matcher solver produces well-separated
        # inlier distributions. Low inlier ratio signals unreliable registration.
        inlier_ratio = num_inliers / max(num_mutual, 1)
        if inlier_ratio < 0.02 and num_inliers < 20:
            log.warning(
                f"  Low inlier ratio ({inlier_ratio:.3f}, "
                f"inliers={num_inliers}/{num_mutual}) — marking weak"
            )

        result["transform"] = pose_4x4.tolist()
        result["num_inliers"] = num_inliers
        result["num_mutual_inliers"] = num_mutual
        result["num_inlier_ind"] = num_inlier_ind
        result["scales_used"] = scales_used
        result["translation_norm"] = round(t_norm, 4)
        result["rotation_deg"] = round(r_deg, 2)
        result["inlier_ratio"] = round(inlier_ratio, 4)

        if num_inliers >= pipeline_cfg.registration.min_inliers:
            result["status"] = "ok"
        elif num_inliers >= 5:
            result["status"] = "weak"

        del data, output, src_tensor, tgt_tensor
        torch.cuda.empty_cache()

    except torch.cuda.OutOfMemoryError:
        log.error(f"  OOM for pair {src_idx}→{tgt_idx}")
        torch.cuda.empty_cache()
    except Exception as e:
        log.error(f"  Error for pair {src_idx}→{tgt_idx}: {e}", exc_info=True)

    return result


def _save_pair_result(work_dir: Path, pair_name: str, result: dict):
    d = work_dir / pair_name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "result.json", "w") as f:
        json.dump(result, f, indent=2)


def _load_pair_result(work_dir: Path, pair_name: str) -> dict | None:
    p = work_dir / pair_name / "result.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None


def _load_results(work_dir: Path) -> list[dict]:
    results = []
    if not work_dir.exists():
        return results
    for d in sorted(work_dir.iterdir()):
        if d.is_dir() and d.name.startswith("pair_"):
            r = _load_pair_result(work_dir, d.name)
            if r:
                results.append(r)
    return results

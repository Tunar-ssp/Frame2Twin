"""
Phase 2.5: Scale Calibration.

Two methods:
  "anchor" — Each chunk is compared directly to chunk 0 via transitive
              overlap. Prevents cumulative drift. (DEFAULT)
  "chain"  — Legacy sequential chaining. Accumulates error.

Abbreviations used in logs:
  SR=ScaleRatio, CS=CumulativeScale, DR=Drift%, OL=OverlapFrames
"""

import json
import numpy as np
from pathlib import Path

from config_schema import PipelineConfig
from core.checkpoint import CheckpointManager
from core.chunk_planner import Chunk
from utils.logging_setup import get_logger

log = get_logger("phase2_5")


def run(
    cfg: PipelineConfig,
    phase_hash: str,
    chunks: list[Chunk],
) -> list[float]:
    """
    Compute per-chunk scale factors.

    Returns:
        List of cumulative scale factors. scale_factors[0] = 1.0 (reference).
    """
    work_dir = Path(cfg.output.work_dir) / "phase2_5"
    depth_dir = Path(cfg.output.work_dir) / "phase1"
    ckpt = CheckpointManager(work_dir, phase_hash)

    output_file = work_dir / "scale_factors.json"
    if ckpt.phase_complete() and output_file.exists():
        log.info("Phase 2.5: skipping (checkpoint valid)")
        with open(output_file) as f:
            data = json.load(f)
        return data["cumulative_scales"]

    ckpt.clean_stale()

    method = getattr(cfg.scale, 'method', 'anchor')
    log.info(f"Phase 2.5: Scale Calibration — {len(chunks)} chunks, method={method}")

    if method == "anchor":
        cumulative, pairwise_ratios, stats = _anchor_calibration(chunks, depth_dir, cfg)
    else:
        cumulative, pairwise_ratios, stats = _chain_calibration(chunks, depth_dir, cfg)

    # Stats summary
    scales_arr = np.array(cumulative)
    max_drift = float(np.max(np.abs(scales_arr - 1.0)))
    log.info(
        f"  Scale stats: min={scales_arr.min():.3f} P25={np.percentile(scales_arr,25):.3f} "
        f"P50={np.median(scales_arr):.3f} P75={np.percentile(scales_arr,75):.3f} "
        f"max={scales_arr.max():.3f} std={scales_arr.std():.3f} "
        f"DR={max_drift:.1%}"
    )

    if max_drift > cfg.scale.cumulative_drift_warn:
        log.warning(f"  DR={max_drift:.1%} exceeds threshold {cfg.scale.cumulative_drift_warn:.0%}")

    # Save
    work_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "method": method,
        "pairwise_ratios": pairwise_ratios,
        "cumulative_scales": cumulative,
        "max_drift": max_drift,
        "stats": stats,
    }
    with open(output_file, "w") as f:
        json.dump(report, f, indent=2, default=str)

    # Human-readable report
    with open(work_dir / "scale_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Scale Calibration Report (method={method})\n")
        f.write("=" * 50 + "\n\n")
        for i, s in enumerate(cumulative):
            drift_pct = (s - 1.0) * 100
            f.write(f"Chunk {i:3d}: CS={s:.4f} (DR={drift_pct:+.1f}%)\n")
        f.write(f"\nMax DR: {max_drift:.2%}\n")

    ckpt.mark_phase_done()
    log.info(f"Phase 2.5 complete: max DR={max_drift:.2%}")
    return cumulative


def _anchor_calibration(
    chunks: list[Chunk],
    depth_dir: Path,
    cfg: PipelineConfig,
) -> tuple[list[float], list[float], dict]:
    """
    Anchor-based: compute each chunk's scale relative to chunk 0.

    For chunk i, find the shortest path of overlapping chunks back to
    chunk 0 and compute the scale ratio via overlap frames at each hop.
    Unlike chaining, each ratio is computed independently — errors don't
    multiply across the entire sequence.

    Key improvement: if chunk i overlaps with chunk 0 directly (rare for
    distant chunks), we use that direct ratio. Otherwise, we use the
    best single-hop ratio and normalize to the anchor.
    """
    n = len(chunks)
    if n <= 1:
        return [1.0], [], {}

    # Step 1: Compute ALL pairwise ratios (not just adjacent)
    # But only for overlapping chunks to keep it efficient
    pairwise = {}  # (i, j) -> ratio
    overlap_counts = {}  # (i, j) -> n_overlap_frames

    for i in range(n):
        for j in range(i + 1, min(i + 5, n)):  # Look up to 4 chunks ahead
            set_i = set(chunks[i].frame_indices)
            set_j = set(chunks[j].frame_indices)
            overlap = sorted(set_i & set_j)
            if len(overlap) < 2:
                continue

            ratio, n_valid = _compute_pairwise_ratio(
                chunks[i], chunks[j], overlap, depth_dir, cfg
            )
            if ratio is not None:
                pairwise[(i, j)] = ratio
                pairwise[(j, i)] = 1.0 / ratio
                overlap_counts[(i, j)] = n_valid
                overlap_counts[(j, i)] = n_valid

    # Step 2: BFS from chunk 0 to find best scale for each chunk
    # Prefer edges with more overlap frames (= more reliable ratio)
    import heapq

    cumulative = [None] * n
    cumulative[0] = 1.0
    visited = {0}
    # Priority queue: (-n_overlap, chunk_id)
    pq = []
    for j in range(n):
        if (0, j) in pairwise:
            heapq.heappush(pq, (-overlap_counts.get((0, j), 0), j, 0))

    while pq:
        neg_ol, current, parent = heapq.heappop(pq)
        if current in visited:
            continue
        visited.add(current)

        ratio = pairwise.get((parent, current), 1.0)
        cumulative[current] = cumulative[parent] * ratio

        # Enqueue neighbors
        for j in range(n):
            if j not in visited and (current, j) in pairwise:
                heapq.heappush(pq, (-overlap_counts.get((current, j), 0), j, current))

    # Fill any unreachable chunks with 1.0
    for i in range(n):
        if cumulative[i] is None:
            log.warning(f"  Chunk {i}: no overlap path to anchor — CS=1.0")
            cumulative[i] = 1.0

    # Log compact summary
    pairwise_list = []
    for i in range(n - 1):
        r = pairwise.get((i, i + 1), 1.0)
        pairwise_list.append(r)
        if abs(r - 1.0) > 0.2:
            log.info(f"  {i}→{i+1}: SR={r:.4f} (large)")

    stats = {
        "n_edges": len(pairwise) // 2,
        "n_unreachable": sum(1 for c in cumulative if c == 1.0 and cumulative.index(c) != 0),
    }

    return cumulative, pairwise_list, stats


def _chain_calibration(
    chunks: list[Chunk],
    depth_dir: Path,
    cfg: PipelineConfig,
) -> tuple[list[float], list[float], dict]:
    """Legacy chain method — each ratio multiplied sequentially."""
    pairwise_ratios = []

    for i in range(len(chunks) - 1):
        chunk_a = chunks[i]
        chunk_b = chunks[i + 1]
        overlap = sorted(set(chunk_a.frame_indices) & set(chunk_b.frame_indices))

        if len(overlap) < 2:
            pairwise_ratios.append(1.0)
            continue

        ratio, _ = _compute_pairwise_ratio(chunk_a, chunk_b, overlap, depth_dir, cfg)
        pairwise_ratios.append(ratio if ratio is not None else 1.0)
        log.info(f"  {i}→{i+1}: SR={pairwise_ratios[-1]:.4f}")

    cumulative = [1.0]
    for ratio in pairwise_ratios:
        cumulative.append(cumulative[-1] * ratio)

    return cumulative, pairwise_ratios, {}


def _compute_pairwise_ratio(
    chunk_a: Chunk,
    chunk_b: Chunk,
    overlap_indices: list[int],
    depth_dir: Path,
    cfg: PipelineConfig,
) -> tuple[float | None, int]:
    """
    Compute scale ratio between two chunks using overlap frames.

    Returns (ratio, n_valid_pixels) or (None, 0) if insufficient data.
    ratio = median(depth_a / depth_b) for valid overlap pixels.
    """
    chunk_a_name = f"chunk_{chunk_a.chunk_id:03d}"
    chunk_b_name = f"chunk_{chunk_b.chunk_id:03d}"

    all_ratios = []
    total_valid = 0

    for global_idx in overlap_indices:
        frame_a = depth_dir / chunk_a_name / f"frame_{global_idx:04d}.npz"
        frame_b = depth_dir / chunk_b_name / f"frame_{global_idx:04d}.npz"

        if not frame_a.exists() or not frame_b.exists():
            continue

        try:
            data_a = np.load(frame_a)
            data_b = np.load(frame_b)

            depth_a = data_a["depth"]
            depth_b = data_b["depth"]
            conf_a = data_a.get("conf", np.ones_like(depth_a))
            conf_b = data_b.get("conf", np.ones_like(depth_b))

            # Ensure same shape
            if depth_a.shape != depth_b.shape:
                continue

            # Valid mask: both depths positive, finite, and confident
            conf_thr_a = np.mean(conf_a[conf_a > 0]) * 0.3 if np.any(conf_a > 0) else 0
            conf_thr_b = np.mean(conf_b[conf_b > 0]) * 0.3 if np.any(conf_b > 0) else 0

            valid = (
                (depth_a > cfg.clouds.min_depth) &
                (depth_b > cfg.clouds.min_depth) &
                (depth_a < cfg.clouds.max_depth) &
                (depth_b < cfg.clouds.max_depth) &
                np.isfinite(depth_a) &
                np.isfinite(depth_b) &
                (conf_a > conf_thr_a) &
                (conf_b > conf_thr_b)
            )

            n_valid = int(valid.sum())
            if n_valid < 100:
                continue

            ratios = depth_a[valid] / depth_b[valid]

            # Robust: use IQR trimming instead of fixed percentiles
            q1, q3 = np.percentile(ratios, [25, 75])
            iqr = q3 - q1
            lo = q1 - 1.5 * iqr
            hi = q3 + 1.5 * iqr
            trimmed = ratios[(ratios >= lo) & (ratios <= hi)]

            if len(trimmed) > 0:
                all_ratios.append(trimmed)
                total_valid += len(trimmed)
        except Exception:
            continue

    if not all_ratios:
        return None, 0

    combined = np.concatenate(all_ratios)
    ratio = float(np.median(combined))

    # Clamp
    lo = cfg.scale.scale_ratio_clamp_min
    hi = cfg.scale.scale_ratio_clamp_max
    clamped = float(np.clip(ratio, lo, hi))
    if abs(clamped - ratio) > 0.001:
        log.warning(
            f"  SR {ratio:.4f} clamped to {clamped:.4f} "
            f"(limits: [{lo}, {hi}])"
        )
        ratio = clamped

    return ratio, total_valid

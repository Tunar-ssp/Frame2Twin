"""
Phase 4: Global Alignment.

Chains pairwise SE3 transforms into global poses. Handles broken chains
(failed registrations) by detecting disconnected components.
Supports both forward and reverse edge traversal.

Integration Notes:
- BUFFER-X returns T_src_to_tgt: tgt_world = T @ src_world
- Chains are built via BFS on a bidirectional graph (forward + inverse edges)
- Each pose is reorthogonalized to prevent SO(3) drift from multiplication chains
- Redundant loop edges (e.g., from skip-one fallback) are used for
  self-consistency validation — if the loop error is large, a warning is logged
"""

import json
import numpy as np
from pathlib import Path

from config_schema import PipelineConfig
from core.checkpoint import CheckpointManager
from utils.transforms import (
    identity_se3, invert_se3, compose_se3, reorthogonalize,
    validate_se3, translation_norm, rotation_angle_deg,
)
from utils.logging_setup import get_logger

log = get_logger("phase4")


def run(
    cfg: PipelineConfig,
    phase_hash: str,
    n_chunks: int,
    registration_results: list[dict],
) -> dict:
    """
    Chain pairwise transforms into global poses.

    Returns:
        {
            "global_poses": {chunk_id_str: [[4x4]]},
            "components": [[chunk_ids]],
            "drift_report": {...},
            "loop_closures": [...],
        }
    """
    work_dir = Path(cfg.output.work_dir) / "phase4"
    ckpt = CheckpointManager(work_dir, phase_hash)

    output_file = work_dir / "global_poses.json"
    if ckpt.phase_complete() and output_file.exists():
        log.info("Phase 4: skipping (checkpoint valid)")
        with open(output_file) as f:
            return json.load(f)

    ckpt.clean_stale()
    log.info(f"Phase 4: Global Alignment — {n_chunks} chunks")

    # Separate registrations by quality
    ok_results = [r for r in registration_results if r.get("status") == "ok"]
    weak_results = [r for r in registration_results if r.get("status") == "weak"]
    failed_results = [r for r in registration_results if r.get("status") == "failed"]

    log.info(
        f"  Registration quality: {len(ok_results)} ok, "
        f"{len(weak_results)} weak, {len(failed_results)} failed"
    )

    # Build bidirectional adjacency from registration results.
    # adj[a][b] = (T_ab, weight)  means: world_b = T_ab @ world_a
    # weight: ok=1.0, weak=0.3 — used for preferring better edges in BFS
    adj: dict[int, dict[int, tuple[np.ndarray, float]]] = {}

    for r in registration_results:
        src = r["src_chunk"]
        tgt = r["tgt_chunk"]
        if r.get("status") == "failed":
            continue

        T = np.array(r["transform"], dtype=np.float64)
        T = reorthogonalize(T)

        weight = 1.0 if r.get("status") == "ok" else 0.3

        # Forward: tgt = T @ src
        adj.setdefault(src, {})[tgt] = (T, weight)

        # Reverse: src = T_inv @ tgt
        adj.setdefault(tgt, {})[src] = (invert_se3(T), weight)

    # Find connected components via BFS on the bidirectional graph
    visited = set()
    components = []

    for start_node in range(n_chunks):
        if start_node in visited:
            continue
        component = []
        queue = [start_node]
        while queue:
            node = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)
            component.append(node)
            for neighbor in adj.get(node, {}):
                if neighbor not in visited:
                    queue.append(neighbor)
        component.sort()
        components.append(component)

    log.info(f"  Connected components: {len(components)}")
    for i, comp in enumerate(components):
        if len(comp) == 1:
            log.warning(f"  Component {i}: chunk {comp[0]} ISOLATED (no registration)")
        else:
            log.info(f"  Component {i}: chunks {comp[0]}..{comp[-1]} ({len(comp)} chunks)")

    # Compute global poses per component via Dijkstra-like BFS
    # (prefer edges with higher weight = better registration quality)
    global_poses: dict[int, np.ndarray] = {}
    parent_edges: dict[int, tuple[int, str]] = {}  # For loop closure analysis

    for comp in components:
        ref = comp[0]
        global_poses[ref] = identity_se3()
        parent_edges[ref] = (-1, "root")

        # Priority queue: (negative_weight, node) — highest weight first
        import heapq
        pq = []

        # Seed with neighbors of reference
        for neighbor, (T, weight) in adj.get(ref, {}).items():
            if neighbor in comp:
                heapq.heappush(pq, (-weight, neighbor, ref, T))

        visited_bfs = {ref}

        while pq:
            neg_w, current, parent, T_parent_to_current = heapq.heappop(pq)

            if current in visited_bfs:
                continue

            # global_poses[current] = T_parent_to_current @ global_poses[parent]
            parent_pose = global_poses[parent]
            new_pose = compose_se3(T_parent_to_current, parent_pose)
            new_pose = reorthogonalize(new_pose)

            if not validate_se3(new_pose, f"chunk_{current}"):
                log.warning(f"  Chunk {current}: pose has numerical issues (keeping anyway)")

            global_poses[current] = new_pose
            parent_edges[current] = (parent, f"weight={-neg_w:.2f}")
            visited_bfs.add(current)

            # Enqueue neighbors
            for neighbor, (T_cur_to_nbr, weight) in adj.get(current, {}).items():
                if neighbor not in visited_bfs and neighbor in comp:
                    heapq.heappush(pq, (-weight, neighbor, current, T_cur_to_nbr))

    # Loop closure consistency check
    # For edges NOT used in the spanning tree, check if the loop error is small
    loop_closures = _check_loop_consistency(adj, global_poses, parent_edges)

    # Convert to serializable
    global_poses_ser = {str(k): v.tolist() for k, v in global_poses.items()}

    drift_report = _compute_drift(global_poses, cfg.alignment.max_chain_drift_m)

    result = {
        "global_poses": global_poses_ser,
        "components": components,
        "drift_report": drift_report,
        "loop_closures": loop_closures,
    }

    work_dir.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(result, f, indent=2)

    # Human-readable report
    with open(work_dir / "alignment_report.txt", "w", encoding="utf-8") as f:
        f.write("Global Alignment Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total chunks: {n_chunks}\n")
        f.write(f"Connected components: {len(components)}\n")
        f.write(f"Poses computed: {len(global_poses)}\n")
        f.write(f"Loop closures checked: {len(loop_closures)}\n\n")

        for chunk_id in sorted(global_poses.keys()):
            T = global_poses[chunk_id]
            t_m = translation_norm(T)
            r_deg = rotation_angle_deg(T)
            parent, edge_info = parent_edges.get(chunk_id, (-1, ""))
            f.write(
                f"  Chunk {chunk_id:3d}: trans={t_m:7.3f}m  rot={r_deg:6.1f}°  "
                f"(from chunk {parent}, {edge_info})\n"
            )

        f.write(f"\n{'─' * 50}\n")
        f.write(f"Max translation:  {drift_report['max_translation']:.3f}m\n")
        f.write(f"Mean translation: {drift_report['mean_translation']:.3f}m\n")
        f.write(f"Max rotation:     {drift_report['max_rotation']:.1f}°\n")

        if loop_closures:
            f.write(f"\nLoop Closure Consistency:\n")
            for lc in loop_closures:
                f.write(
                    f"  {lc['src']}→{lc['tgt']}: "
                    f"RTE={lc['rte']:.4f}m  RRE={lc['rre']:.2f}°  "
                    f"{'✓ OK' if lc['consistent'] else '✗ DRIFT'}\n"
                )

    ckpt.mark_phase_done()
    log.info(f"Phase 4 complete: {len(global_poses)} poses across {len(components)} component(s)")
    _print_performance_stats(drift_report, global_poses)
    return result

def _print_performance_stats(report: dict, global_poses: dict):
    translations = []
    rotations = []
    for chunk_id, T in global_poses.items():
        if isinstance(T, list):
            T = np.array(T)
        translations.append(translation_norm(T))
        rotations.append(rotation_angle_deg(T))
    
    if not translations:
        return
        
    translations = np.array(translations)
    rotations = np.array(rotations)
    
    log.info("  === Phase 4 Performance Stats ===")
    log.info(f"  Translations (m) | min: {translations.min():.2f}, max: {translations.max():.2f}")
    log.info(f"  Translations (m) | P25: {np.percentile(translations, 25):.2f}, P50: {np.median(translations):.2f}, P75: {np.percentile(translations, 75):.2f}")
    log.info(f"  Translations (m) | std: {translations.std():.2f}")
    
    log.info(f"  Rotations (°)    | min: {rotations.min():.1f}, max: {rotations.max():.1f}")
    log.info(f"  Rotations (°)    | P25: {np.percentile(rotations, 25):.1f}, P50: {np.median(rotations):.1f}, P75: {np.percentile(rotations, 75):.1f}")
    log.info(f"  Rotations (°)    | std: {rotations.std():.1f}")
    log.info("  =================================")


def _check_loop_consistency(
    adj: dict,
    global_poses: dict,
    parent_edges: dict,
    rte_threshold: float = 0.5,
    rre_threshold: float = 15.0,
) -> list[dict]:
    """
    Check consistency of registration edges NOT used in the spanning tree.

    For each such edge (a, b), we have:
    - T_ab: the direct pairwise registration transform
    - global_poses[a], global_poses[b]: poses from the spanning tree

    The loop error is: T_loop = T_ab @ global_poses[a] @ inv(global_poses[b])
    If T_loop ≈ I, the loop is consistent.
    """
    closures = []

    for a, neighbors in adj.items():
        for b, (T_ab, weight) in neighbors.items():
            if a >= b:
                continue  # Process each undirected edge once

            if a not in global_poses or b not in global_poses:
                continue

            # Check if this edge was used in the tree
            parent_of_b, _ = parent_edges.get(b, (-1, ""))
            parent_of_a, _ = parent_edges.get(a, (-1, ""))
            if parent_of_b == a or parent_of_a == b:
                continue  # This is a tree edge, not a loop edge

            # Compute loop error
            T_tree = compose_se3(global_poses[b], invert_se3(global_poses[a]))
            T_diff = compose_se3(T_ab, invert_se3(T_tree))

            rte = translation_norm(T_diff)
            rre = rotation_angle_deg(T_diff)
            consistent = rte < rte_threshold and rre < rre_threshold

            if not consistent:
                log.warning(
                    f"  Loop closure {a}→{b}: RTE={rte:.4f}m, RRE={rre:.2f}° — INCONSISTENT"
                )
            else:
                log.debug(f"  Loop closure {a}→{b}: RTE={rte:.4f}m, RRE={rre:.2f}° — OK")

            closures.append({
                "src": a,
                "tgt": b,
                "rte": round(rte, 4),
                "rre": round(rre, 2),
                "consistent": consistent,
                "weight": weight,
            })

    return closures


def _compute_drift(global_poses: dict, max_drift: float) -> dict:
    """Compute drift statistics."""
    translations = []
    rotations = []

    for chunk_id, T in global_poses.items():
        if isinstance(T, list):
            T = np.array(T)
        translations.append(translation_norm(T))
        rotations.append(rotation_angle_deg(T))

    max_t = max(translations) if translations else 0.0
    max_r = max(rotations) if rotations else 0.0
    mean_t = float(np.mean(translations)) if translations else 0.0
    std_t = float(np.std(translations)) if len(translations) > 1 else 0.0

    report = {
        "max_translation": float(max_t),
        "max_rotation": float(max_r),
        "mean_translation": mean_t,
        "std_translation": std_t,
        "n_poses": len(translations),
    }

    if max_t > max_drift:
        log.warning(f"  Cumulative drift {max_t:.2f}m exceeds threshold {max_drift:.2f}m")

    return report

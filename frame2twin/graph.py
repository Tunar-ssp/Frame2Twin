"""
Pose Graph Optimization and Fragment Stitching.

Manages the global alignment of sub-map fragments using:
  - Pairwise ICP registration between overlapping fragments
  - Pose Graph Optimization (PGO) to distribute drift error
  - Loop closure detection for revisited areas
"""

import open3d as o3d
import numpy as np
from . import config
from .registration import register_fragments_icp
from .logger import log


class PoseGraphManager:
    """
    Manages Pose Graph Optimization for globally-consistent fragment alignment.
    Distributes accumulated drift error across all fragments.
    """
    def __init__(self):
        self.pose_graph = o3d.pipelines.registration.PoseGraph()
        self.nodes_to_frames = {} # node_idx -> frame_idx or fragment_id

    def add_node(self, pose, uncertain=False):
        """Adds a pose to the graph."""
        node = o3d.pipelines.registration.PoseGraphNode(pose)
        self.pose_graph.nodes.append(node)
        return len(self.pose_graph.nodes) - 1

    def add_edge(self, source_idx, target_idx, transformation, information, uncertain=False):
        """
        Adds a constraint (edge) between two nodes.
        'uncertain' = True denotes a loop closure edge which can be rejected by PGO
        if it doesn't fit the global geometry.
        """
        edge = o3d.pipelines.registration.PoseGraphEdge(
            source_idx, target_idx, transformation, information, uncertain=uncertain
        )
        self.pose_graph.edges.append(edge)

    def optimize(self):
        """
        Runs the Levenberg-Marquardt global optimization.
        """
        log.info(f"[PGO] Optimizing Pose Graph with {len(self.pose_graph.nodes)} nodes, "
                 f"{len(self.pose_graph.edges)} edges...")

        option = o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=config.VOXEL_SIZE * 1.5,
            edge_prune_threshold=0.75,
            preference_loop_closure=1.0,
            reference_node=0
        )

        solver = o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt()
        convergence = o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria()

        o3d.pipelines.registration.global_optimization(
            self.pose_graph,
            solver,
            convergence,
            option
        )
        log.info("[PGO] Optimization complete.")

    def get_optimized_poses(self):
        """Extracts the refined 4x4 poses after optimization."""
        poses = []
        for node in self.pose_graph.nodes:
            poses.append(np.copy(node.pose))
        return poses

    def save_graph(self, path):
        o3d.io.write_pose_graph(path, self.pose_graph)

    def load_graph(self, path):
        self.pose_graph = o3d.io.read_pose_graph(path)


def stitch_fragments(fragment_pcds, overlap_pairs=None):
    """
    Stitch a list of sub-map fragment point clouds into a globally-aligned whole.

    Algorithm:
      1. For each pair of adjacent (overlapping) fragments, run ICP registration
      2. Build a pose graph with sequential edges + any loop closure edges
      3. Run global PGO to distribute drift
      4. Return the optimized transforms for each fragment

    Args:
        fragment_pcds:  list of Open3D PointCloud objects (one per sub-map)
        overlap_pairs:  Optional list of (i, j) tuples specifying which fragments
                        overlap. If None, assumes sequential overlap (i, i+1).

    Returns:
        transforms: list of 4x4 numpy arrays — global transform for each fragment
        success:    bool — whether stitching succeeded
    """
    n = len(fragment_pcds)
    if n == 0:
        return [], False
    if n == 1:
        return [np.eye(4)], True

    log.info(f"[Stitch] Stitching {n} fragments...")

    # Build overlap pairs if not specified
    if overlap_pairs is None:
        overlap_pairs = [(i, i + 1) for i in range(n - 1)]

    # Initialize pose graph
    manager = PoseGraphManager()

    # Add nodes — initial pose for each fragment is identity
    # (fragment 0 is the reference frame)
    cumulative_transforms = [np.eye(4)]
    for i in range(n):
        manager.add_node(np.eye(4))

    # --- Sequential Registration ---
    log.info(f"[Stitch] Registering {len(overlap_pairs)} fragment pairs...")

    for src_idx, tgt_idx in overlap_pairs:
        if src_idx >= n or tgt_idx >= n:
            continue

        source = fragment_pcds[src_idx]
        target = fragment_pcds[tgt_idx]

        if source.is_empty() or target.is_empty():
            log.warning(f"[Stitch] Fragment {src_idx} or {tgt_idx} is empty, skipping pair.")
            continue

        log.info(f"[Stitch] Registering fragment {src_idx} → {tgt_idx} "
                 f"({len(source.points):,} ↔ {len(target.points):,} points)")

        try:
            T_ij, fitness, rmse = register_fragments_icp(source, target)
        except Exception as e:
            log.error(f"[Stitch] ICP failed for pair ({src_idx}, {tgt_idx}): {e}")
            # Add identity edge as fallback
            T_ij = np.eye(4)
            fitness = 0.0

        if fitness < config.FITNESS_THRESHOLD:
            log.warning(f"[Stitch] Low fitness {fitness:.4f} for pair ({src_idx}, {tgt_idx}). "
                        f"Using as uncertain edge.")
            uncertain = True
        else:
            uncertain = abs(tgt_idx - src_idx) > 1  # Non-sequential = loop closure

        # Compute information matrix from the registration
        try:
            info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                source, target, config.VOXEL_SIZE * 1.5, T_ij
            )
        except Exception:
            info = np.eye(6) * (fitness * 1000 + 1)

        manager.add_edge(src_idx, tgt_idx, T_ij, info, uncertain=uncertain)

    # --- Loop Closure Detection ---
    # Check for potential loop closures between non-adjacent fragments
    if n >= 4:
        _detect_loop_closures(fragment_pcds, manager, overlap_pairs)

    # --- Global Optimization ---
    try:
        manager.optimize()
    except Exception as e:
        log.error(f"[Stitch] PGO failed: {e}. Using sequential transforms.")
        return [np.eye(4)] * n, False

    transforms = manager.get_optimized_poses()
    log.info(f"[Stitch] Stitching complete. {len(transforms)} transforms computed.")

    return transforms, True


def _detect_loop_closures(fragment_pcds, manager, existing_pairs):
    """
    Heuristic loop closure detection: attempt to match non-consecutive
    fragments that have close spatial centroids.
    """
    n = len(fragment_pcds)
    existing_set = set((min(a, b), max(a, b)) for a, b in existing_pairs)

    log.info("[Stitch] Searching for loop closures...")
    closures_found = 0

    for i in range(n):
        if fragment_pcds[i].is_empty():
            continue
        center_i = fragment_pcds[i].get_center()

        for j in range(i + 2, n):
            pair_key = (min(i, j), max(i, j))
            if pair_key in existing_set:
                continue
            if fragment_pcds[j].is_empty():
                continue

            center_j = fragment_pcds[j].get_center()
            dist = np.linalg.norm(center_i - center_j)

            # Only try matching fragments within 3 meters of each other
            if dist < 3.0:
                log.info(f"[Stitch] Loop closure candidate: frag {i} ↔ {j} "
                         f"(centroid dist: {dist:.2f}m)")

                try:
                    T_ij, fitness, rmse = register_fragments_icp(
                        fragment_pcds[i], fragment_pcds[j]
                    )

                    if fitness > config.FITNESS_THRESHOLD:
                        info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                            fragment_pcds[i], fragment_pcds[j],
                            config.VOXEL_SIZE * 1.5, T_ij
                        )
                        manager.add_edge(i, j, T_ij, info, uncertain=True)
                        closures_found += 1
                        log.info(f"[Stitch] LOOP CLOSURE FOUND: frag {i} ↔ {j} "
                                 f"(fitness={fitness:.4f})")
                except Exception as e:
                    log.debug(f"[Stitch] Loop closure attempt {i}↔{j} failed: {e}")

    log.info(f"[Stitch] Loop closure search complete. Found {closures_found} closures.")

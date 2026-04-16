import open3d as o3d
import numpy as np
import logging
import config

logger = logging.getLogger("3D-Recon")

def build_pose_graph(n_frames, transforms, info_matrices):
    """
    Constructs a global Pose Graph for trajectory optimization.
    n_frames: Total number of frames in the sequence.
    transforms: Dictionary mapping (i, j) -> 4x4 relative transform.
    info_matrices: Dictionary mapping (i, j) -> 6x6 Information Matrix (weighting).
    """
    pose_graph = o3d.pipelines.registration.PoseGraph()
    
    # 1. Add Nodes
    # All nodes are initialized at identity; the optimization will solve for them.
    for i in range(n_frames):
        pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(np.eye(4)))
        
    # 2. Add Edges (Odometry and Loop Closures)
    for (i, j), T_ij in transforms.items():
        # Get weight for this connection (defaults to identity 6x6)
        info = info_matrices.get((i, j), np.eye(6))
        
        # Edge from node j back to node i
        # uncertain=False for odometry neighbors, True for loop closures
        uncertain = (j - i > 1) 
        
        edge = o3d.pipelines.registration.PoseGraphEdge(
            j, i, T_ij, info, uncertain=uncertain
        )
        pose_graph.edges.append(edge)
        
    logger.info(f"Built Pose Graph with {len(pose_graph.nodes)} nodes and {len(pose_graph.edges)} edges.")
    return pose_graph

def optimize_pose_graph(pose_graph):
    """
    Runs Levenberg-Marquardt optimization to minimize the total graph error.
    This distributes 'drift' error across the entire trajectory.
    """
    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=config.PGO_MAX_CORRESPONDENCE_DIST,
        edge_prune_threshold=config.PGO_EDGE_PRUNE_THRESHOLD,
        preference_loop_closure=config.PGO_REFERENCE_NODE,
        reference_node=0
    )
    
    logger.info("Optimizing Pose Graph...")
    o3d.pipelines.registration.global_optimization(
        pose_graph,
        o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        option
    )
    return pose_graph

def extract_optimized_poses(pose_graph):
    """Extract final 4x4 camera-to-world poses from optimized nodes."""
    return [np.array(node.pose) for node in pose_graph.nodes]

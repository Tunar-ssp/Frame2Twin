import open3d as o3d
import numpy as np
from . import config

class PoseGraphManager:
    """
    Manages the 4-Phase reconstruction "Phase 3": Global Pose Graph Optimization.
    This distributes accumulated drift error across all fragments and frames.
    """
    def __init__(self):
        self.pose_graph = o3d.pipelines.registration.PoseGraph()
        self.nodes_to_frames = {} # node_idx -> frame_idx or fragment_id

    def add_node(self, pose, uncertain=False):
        """Adds a pose to the graph."""
        node = o3d.pipelines.registration.PoseGraphNode(np.linalg.inv(pose))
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
        print(f"[PGO] Optimizing Pose Graph with {len(self.pose_graph.nodes)} nodes...")
        
        option = o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=config.VOXEL_SIZE * 1.5,
            edge_pruning_similarity_threshold=0.75,
            preference_loop_closure=1.0, # Increase to prioritize loop closures
            reference_node=0
        )
        
        # Professional PGO Setup
        solver = o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt()
        convergence = o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria()
        
        o3d.pipelines.registration.global_optimization(
            self.pose_graph,
            solver,
            convergence,
            option
        )
        print("[PGO] Optimization complete.")

    def get_optimized_poses(self):
        """Extracts the refined 4x4 poses after optimization."""
        poses = []
        for node in self.pose_graph.nodes:
            # PGO stores poses in the nodes
            poses.append(np.linalg.inv(node.pose))
        return poses

    def save_graph(self, path):
        o3d.io.write_pose_graph(path, self.pose_graph)

    def load_graph(self, path):
        self.pose_graph = o3d.io.read_pose_graph(path)

def build_loop_closure_edges(fragments, manager, registration_engine):
    """
    Heuristic: Search for potential loop closures by attempting to match 
    non-consecutive fragments that have close spatial centroids.
    """
    num_frags = len(fragments)
    if num_frags < 3:
        return

    print("[PGO] Searching for Loop Closures...")
    for i in range(num_frags):
        for j in range(i + 2, num_frags):
            # Check spatial distance
            dist = np.linalg.norm(fragments[i].center - fragments[j].center)
            if dist < 2.0: # Only try matching fragments within 2 meters
                print(f"[PGO] Attempting loop closure: Frag {i} <-> Frag {j}")
                
                # Attempt Colored ICP registration
                # Note: This is an expensive operation (Phase 3 style)
                T_ij, fitness = registration_engine.refine_registration_colored(
                    fragments[i], fragments[j], np.eye(4)
                )
                
                if fitness > config.FITNESS_THRESHOLD:
                    # Success! Add uncertain edge to the graph
                    info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                        fragments[i], fragments[j], config.VOXEL_SIZE, T_ij
                    )
                    manager.add_edge(i, j, T_ij, info, uncertain=True)
                    print(f"      LOOP FOUND! Fitness: {fitness:.4f}")

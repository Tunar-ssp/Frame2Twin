import numpy as np
import open3d as o3d
from . import config

class FragmentManager:
    """
    Manages the 4-Phase reconstruction "Phase 1": Creating consistent local fragments.
    Each fragment is a short sequence of frames where tracking is very reliable.
    We then stitch fragments using Sim(3) alignment (Umeyama).
    """
    def __init__(self):
        self.fragments = []
        self.poses = [] # Global poses per frame
        self.fragment_poses = [] # Poses of each fragment root

    def create_chunks(self, num_frames):
        """Generates indices for overlapping chunks."""
        chunks = []
        start = 0
        while start < num_frames:
            end = min(start + config.BATCH_SIZE, num_frames)
            chunks.append(list(range(start, end)))
            if end == num_frames:
                break
            start += (config.BATCH_SIZE - config.BATCH_OVERLAP)
        return chunks

    def umeyama_alignment(self, source_pts, target_pts):
        """
        Implementation of the Umeyama algorithm for Sim(3) alignment.
        Computes scale, rotation, and translation to align source to target.
        """
        # source_pts and target_pts are (N, 3) arrays
        # Note: Open3D doesn't have a direct Sim(3) Umeyama for poses, 
        # so we calculate it here or use pcd.compute_point_cloud_distance etc.
        # Actually, for Poses, we use the Umeyama on the camera centers.
        
        N = source_pts.shape[0]
        mu_s = np.mean(source_pts, axis=0)
        mu_t = np.mean(target_pts, axis=0)
        
        sigma_s = np.var(source_pts)
        
        cov = (1.0 / N) * (target_pts - mu_t).T @ (source_pts - mu_s)
        U, D, Vt = np.linalg.svd(cov)
        
        S = np.eye(3)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0:
            S[2, 2] = -1
            
        R = U @ S @ Vt
        
        # Scale
        scale = (1.0 / sigma_s) * np.trace(np.diag(D) @ S)
        
        # Translation
        t = mu_t - scale * R @ mu_s
        
        T = np.eye(4)
        T[:3, :3] = scale * R
        T[:3, 3] = t
        return T

    def stitch_fragments(self, frag_a_poses, frag_b_poses, overlap_indices):
        """
        Stitches two overlapping fragments by finding the Sim(3) transform
        between them using the overlapping frames as anchors.
        """
        # frag_a_poses: dict mapping frame_idx -> local_pose
        # frag_b_poses: dict mapping frame_idx -> local_pose
        
        pts_a = []
        pts_b = []
        
        for idx in overlap_indices:
            # We align based on the camera centers (last column of pose)
            pts_a.append(frag_a_poses[idx][:3, 3])
            pts_b.append(frag_b_poses[idx][:3, 3])
            
        pts_a = np.array(pts_a)
        pts_b = np.array(pts_b)
        
        # Compute transform that moves b into a's coordinate system
        T_b_to_a = self.umeyama_alignment(pts_b, pts_a)
        
        # Sanity Check
        residual = 0
        for i in range(len(pts_b)):
            p_b_transformed = T_b_to_a[:3, :3] @ pts_b[i] + T_b_to_a[:3, 3]
            residual += np.linalg.norm(p_b_transformed - pts_a[i])
        
        error = residual / len(pts_b)
        if error > config.SIM3_CONSENSUS_THRESHOLD:
            print(f"[Fragments] WARNING: High stitching error ({error:.4f}m). Drift likely.")
            
        return T_b_to_a

    def get_fragment_pointcloud(self, frames_data, intrinsics):
        """
        Integrates a single fragment into a local TSDF volume.
        This provides a 'clean' pointcloud fragment for global registration.
        """
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=config.VOXEL_SIZE,
            sdf_trunc=config.VOXEL_SIZE * 4,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
        )

        for rgb, depth, pose in frames_data:
            rgb_o3d = o3d.geometry.Image(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
            depth_o3d = o3d.geometry.Image((depth * 1000).astype(np.uint16))
            
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                rgb_o3d, depth_o3d, 
                depth_scale=1000.0, depth_trunc=config.FAR, 
                convert_rgb_to_intensity=False
            )
            
            volume.integrate(rgbd, intrinsics, np.linalg.inv(pose))

        return volume.extract_point_cloud()

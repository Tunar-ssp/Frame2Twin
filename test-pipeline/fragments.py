import numpy as np
import logging
import open3d as o3d
import torch

logger = logging.getLogger("3D-Recon")

def umeyama(X, Y, estimate_scale=True):
    """
    Standard Umeyama algorithm for similarity alignment (Sim3).
    Maps Y -> X : X = s * R * Y + t
    """
    if X.shape[1] == 4: X = X[:, :3]
    if Y.shape[1] == 4: Y = Y[:, :3]
    
    n = X.shape[0]
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    
    X_centered = X - mu_x
    Y_centered = Y - mu_y
    
    sigma_x_sq = (X_centered**2).sum() / n
    sigma_y_sq = (Y_centered**2).sum() / n
    
    Sigma_xy = (X_centered.T @ Y_centered) / n
    
    U, D, Vt = np.linalg.svd(Sigma_xy)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
        
    R = U @ S @ Vt
    
    if estimate_scale:
        s = np.trace(np.diag(D) @ S) / sigma_y_sq
    else:
        s = 1.0
        
    t = mu_x - s * R @ mu_y
    
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T


class FragmentManager:
    """
    Manages similarity alignment between overlapping image chunks.
    Ensures that frame N in chunk A maps to the same 3D location
    as frame N in chunk B.
    """
    def __init__(self, overlap):
        self.overlap = overlap
        self.chunks_raw_poses = []
        self.fragment_scales = [1.0]
        self.cumulative_transforms = [np.eye(4)]
        self.final_poses = []

    def add_fragment(self, prediction, start_idx):
        """
        prediction: Result of model.inference(chunk)
        start_idx: Global index of the first frame in this chunk
        """
        # Convert torch poses to numpy
        poses = [p.cpu().numpy() for p in prediction.pose]
        self.chunks_raw_poses.append(poses)

        if len(self.chunks_raw_poses) == 1:
            # First fragment is the global reference
            self.final_poses.extend(poses)
            return

        # 1. Get overlapping poses as anchor points (using translations)
        # Previous chunk's last 'overlap' poses
        prev_chunk = self.chunks_raw_poses[-2]
        prev_anchors = np.array([p[:3, 3] for p in prev_chunk[-self.overlap:]])
        
        # Current chunk's first 'overlap' poses
        curr_chunk = self.chunks_raw_poses[-1]
        curr_anchors = np.array([p[:3, 3] for p in curr_chunk[:self.overlap]])

        # 2. Solve Sim(3) alignment: Maps current chunk coord-sys -> previous chunk coord-sys
        T_align = umeyama(prev_anchors, curr_anchors, estimate_scale=True)
        
        # 3. Extract relative scale for depth map consistency
        s_rel = np.power(np.linalg.det(T_align[:3, :3]), 1/3)
        self.fragment_scales.append(s_rel)

        # 4. Chain the alignment to global world space
        # World_T_curr = World_T_prev @ prev_T_curr
        T_global = self.cumulative_transforms[-1] @ T_align
        self.cumulative_transforms.append(T_global)

        # 5. Project the NEW (non-overlapping) portion of this chunk into global space
        new_poses_raw = curr_chunk[self.overlap:]
        for p_raw in new_poses_raw:
            # P_global = T_global @ P_raw
            # We must handle the scale carefully: p_raw is (R, t)
            # T_global is (sR, t). The translation of p_raw must be scaled.
            p_transformed = T_global @ p_raw
            self.final_poses.append(p_transformed)

    def get_final_poses(self):
        return self.final_poses

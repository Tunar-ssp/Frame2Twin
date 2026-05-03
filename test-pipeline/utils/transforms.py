"""
SE3 transform utilities: chaining, inversion, validation, quaternions.

All transforms are 4×4 float64 matrices in homogeneous coordinates.
Rotation matrices are kept in SO(3) via periodic re-orthogonalization
to prevent accumulated numerical drift during long chains.
"""

import numpy as np
from utils.logging_setup import get_logger

log = get_logger("transforms")

# ─── Basic SE3 Operations ────────────────────────────────────────────────────


def identity_se3() -> np.ndarray:
    """Return 4×4 identity matrix."""
    return np.eye(4, dtype=np.float64)


def invert_se3(T: np.ndarray) -> np.ndarray:
    """Invert a 4×4 SE3 transform: T_inv = [R^T | -R^T @ t]."""
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def compose_se3(T1: np.ndarray, T2: np.ndarray) -> np.ndarray:
    """Compose two SE3 transforms: T1 @ T2."""
    return (T1.astype(np.float64) @ T2.astype(np.float64))


def decompose_se3(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose 4×4 SE3 into rotation [3,3] and translation [3]."""
    return T[:3, :3].copy(), T[:3, 3].copy()


def apply_scale(T: np.ndarray, scale: float) -> np.ndarray:
    """Scale the translation component of an SE3 transform."""
    T_scaled = T.copy()
    T_scaled[:3, 3] *= scale
    return T_scaled


# ─── Chaining ────────────────────────────────────────────────────────────────


def chain_se3(
    transforms: list[np.ndarray],
    reorthogonalize_every: int = 5,
) -> list[np.ndarray]:
    """
    Chain a sequence of pairwise SE3 transforms into global poses.

    transforms[i] maps chunk i → chunk i+1.
    Returns global_pose[i] where global_pose[0] = I.
    Result: list of N+1 global poses for N pairwise transforms.

    Re-orthogonalizes every K steps to prevent rotation drift.
    """
    n = len(transforms)
    global_poses = [identity_se3()]
    for i in range(n):
        T_i = transforms[i].astype(np.float64)
        new_pose = T_i @ global_poses[-1]

        # Periodic re-orthogonalization prevents drift
        if (i + 1) % reorthogonalize_every == 0:
            new_pose = reorthogonalize(new_pose)

        global_poses.append(new_pose)
    return global_poses


# ─── Metrics ─────────────────────────────────────────────────────────────────


def translation_norm(T: np.ndarray) -> float:
    """Euclidean norm of the translation component."""
    return float(np.linalg.norm(T[:3, 3]))


def rotation_angle_deg(T: np.ndarray) -> float:
    """
    Rotation angle in degrees from the rotation matrix.

    Uses the Rodrigues formula: angle = arccos((trace(R) - 1) / 2)
    Clamped to [-1, 1] to handle numerical drift.
    """
    R = T[:3, :3].astype(np.float64)
    cos_angle = (np.trace(R) - 1.0) / 2.0
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def rotation_axis(T: np.ndarray) -> np.ndarray:
    """
    Extract the rotation axis from a rotation matrix.
    Returns unit vector [3]. For identity rotation, returns [0, 0, 1].
    """
    R = T[:3, :3].astype(np.float64)
    angle = np.radians(rotation_angle_deg(T))

    if abs(angle) < 1e-8:
        return np.array([0.0, 0.0, 1.0])

    # Rodrigues: axis = (R - R^T) / (2 * sin(angle))
    sin_a = np.sin(angle)
    if abs(sin_a) < 1e-8:
        # 180° rotation — axis is the eigenvector with eigenvalue 1
        eigenvalues, eigenvectors = np.linalg.eigh(R)
        idx = np.argmin(np.abs(eigenvalues - 1.0))
        return eigenvectors[:, idx]

    axis = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ]) / (2.0 * sin_a)

    norm = np.linalg.norm(axis)
    if norm > 1e-8:
        axis /= norm
    return axis


def relative_transform_error(T_est: np.ndarray, T_gt: np.ndarray) -> tuple[float, float]:
    """
    Compute Relative Translation Error (RTE) and Relative Rotation Error (RRE).

    RTE = ||t_est - t_gt||
    RRE = angle(R_est @ R_gt^T)

    Returns (rte_meters, rre_degrees).
    """
    T_diff = T_est @ invert_se3(T_gt)
    rte = translation_norm(T_diff)
    rre = rotation_angle_deg(T_diff)
    return rte, rre


# ─── Validation & Repair ────────────────────────────────────────────────────


def validate_se3(T: np.ndarray, label: str = "") -> bool:
    """
    Check if T is a valid SE3 matrix.
    Returns True if valid, False + logs warning if not.
    """
    if T.shape != (4, 4):
        log.warning(f"SE3 {label}: wrong shape {T.shape}")
        return False

    ok = True
    R = T[:3, :3]

    # Check for NaN/Inf first (most critical)
    if not np.all(np.isfinite(T)):
        log.warning(f"SE3 {label}: contains NaN or Inf")
        return False

    # Check orthogonality: R @ R^T should be I
    err = np.linalg.norm(R @ R.T - np.eye(3))
    if err > 1e-4:
        log.warning(f"SE3 {label}: rotation not orthogonal (err={err:.6f})")
        ok = False

    # Check determinant: must be +1 (not -1, which would be a reflection)
    det = np.linalg.det(R)
    if abs(det - 1.0) > 1e-4:
        log.warning(f"SE3 {label}: det(R)={det:.6f} (expected 1.0)")
        ok = False

    # Check homogeneous row
    if abs(T[3, 3] - 1.0) > 1e-6 or np.linalg.norm(T[3, :3]) > 1e-6:
        log.warning(f"SE3 {label}: invalid homogeneous row")
        ok = False

    return ok


def reorthogonalize(T: np.ndarray) -> np.ndarray:
    """
    Re-orthogonalize rotation matrix via SVD.
    Fixes accumulated numerical drift from matrix multiplication chains.
    Guarantees det(R) = +1 (proper rotation, not reflection).
    """
    T = T.astype(np.float64)
    R = T[:3, :3]

    U, S, Vt = np.linalg.svd(R)

    # Correct determinant to ensure proper rotation (not reflection)
    d = np.linalg.det(U @ Vt)
    D = np.diag([1.0, 1.0, d])
    R_fixed = U @ D @ Vt

    T_fixed = T.copy()
    T_fixed[:3, :3] = R_fixed
    T_fixed[3, :] = [0, 0, 0, 1]  # ensure clean homogeneous row
    return T_fixed


# ─── Quaternion Utilities ────────────────────────────────────────────────────


def rotation_to_quaternion(R: np.ndarray) -> np.ndarray:
    """
    Convert 3×3 rotation matrix to unit quaternion [w, x, y, z].

    Uses Shepperd's method for numerical stability across all rotation angles.
    """
    R = R.astype(np.float64)
    trace = R[0, 0] + R[1, 1] + R[2, 2]

    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)  # normalize
    return q


def quaternion_to_rotation(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3×3 rotation matrix."""
    q = q.astype(np.float64)
    q /= np.linalg.norm(q)
    w, x, y, z = q

    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
        [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
        [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def slerp_quaternion(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """
    Spherical linear interpolation between two unit quaternions.

    t=0 → q0, t=1 → q1.
    Handles the "shortest path" by flipping q1 if dot < 0.
    """
    q0 = q0.astype(np.float64)
    q1 = q1.astype(np.float64)
    q0 /= np.linalg.norm(q0)
    q1 /= np.linalg.norm(q1)

    dot = np.dot(q0, q1)

    # Take shortest path
    if dot < 0:
        q1 = -q1
        dot = -dot

    dot = np.clip(dot, -1.0, 1.0)

    if dot > 0.9999:
        # Nearly identical — use linear interpolation to avoid divide-by-zero
        result = q0 + t * (q1 - q0)
        return result / np.linalg.norm(result)

    theta = np.arccos(dot)
    sin_theta = np.sin(theta)

    w0 = np.sin((1 - t) * theta) / sin_theta
    w1 = np.sin(t * theta) / sin_theta

    result = w0 * q0 + w1 * q1
    return result / np.linalg.norm(result)


def interpolate_se3(T0: np.ndarray, T1: np.ndarray, t: float) -> np.ndarray:
    """
    Interpolate between two SE3 transforms at parameter t ∈ [0, 1].

    Rotation: SLERP in quaternion space.
    Translation: linear interpolation.
    """
    R0, t0 = decompose_se3(T0)
    R1, t1 = decompose_se3(T1)

    q0 = rotation_to_quaternion(R0)
    q1 = rotation_to_quaternion(R1)
    q_interp = slerp_quaternion(q0, q1, t)

    T_out = identity_se3()
    T_out[:3, :3] = quaternion_to_rotation(q_interp)
    T_out[:3, 3] = (1 - t) * t0 + t * t1
    return T_out

import numpy as np

# Every camera matrix in this project is camera -> world.
# x is right, y is down, z is forward. A sim3 is a 4x4 matrix [s*R | t].


def make_pose(R, t, s=1.0):
    T = np.eye(4)
    T[:3, :3] = s * np.asarray(R)
    T[:3, 3] = t
    return T


def scale_of(S):
    return float(np.cbrt(np.linalg.det(S[:3, :3])))


def move_camera(S, c2w):
    """Moves a camera with a sim3. The result is a normal pose without scale."""
    T = S @ c2w
    U, _, Vt = np.linalg.svd(T[:3, :3])
    T[:3, :3] = U @ Vt
    return T


def move_points(S, points):
    return points @ S[:3, :3].T + S[:3, 3]


def fit_sim3(a, b):
    """Finds S so that S * a is as close as possible to b (Umeyama)."""
    ma, mb = a.mean(0), b.mean(0)
    a0, b0 = a - ma, b - mb
    U, D, Vt = np.linalg.svd(b0.T @ a0)
    sign = np.array([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = (U * sign) @ Vt
    s = (D * sign).sum() / (a0 ** 2).sum()
    return make_pose(R, mb - s * R @ ma, s)


def pixels_to_points(depth, K, mask=None, uv=None):
    """Depth image (or depths at uv) to 3D points as the camera sees them."""
    if uv is None:
        if mask is None:
            mask = depth > 0
        v, u = np.nonzero(mask)
        z = depth[v, u].astype(np.float32)
    else:
        u, v, z = uv[:, 0], uv[:, 1], np.asarray(depth, np.float32)
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], 1).astype(np.float32)

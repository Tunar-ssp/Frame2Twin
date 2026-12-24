import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .features import global_descriptor, learn_words, local_features, pack, unpack
from .geometry import make_pose, move_points, pixels_to_points

CELL = 0.02             # metres, the map keeps only the best point in each cell
PLACE_STEP = 0.25       # metres, a new place starts after moving this much ...
PLACE_TURN = 15         # ... or after turning this many degrees
POINT_ERROR = 0.01      # metres, usual error of a map point
ALIKE = 0.85            # how similar the descriptors of a pair must be, 1 is the same
MIN_MATCHES = 25        # fewer points than this is "not found"
MIN_SURE = 15           # and this many must be found without knowing the pose
MAX_ERROR_CM = 20
WIDTH = 640             # bigger photos are made smaller, for speed
FOLLOW_WIDTH = 400      # when the last pose is known


def shrink(image, width=WIDTH):
    scale = min(1.0, width / max(image.shape[:2]))
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale


def project(xyz, K, c2w):
    cam = (xyz - c2w[:3, 3]) @ c2w[:3, :3]
    z = np.maximum(cam[:, 2], 1e-6)
    return cam[:, :2] / z[:, None] * [K[0, 0], K[1, 1]] + K[:2, 2], cam


def angle(a, b):
    """Degrees between camera a and one or many cameras b."""
    trace = np.einsum("ij,...ij->...", a[:3, :3], b[..., :3, :3])
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


def pose_distance(a, b):
    """1 is one place step or one place turn."""
    return np.linalg.norm(b[..., :3, 3] - a[:3, 3], axis=-1) / PLACE_STEP + angle(a, b) / PLACE_TURN


def match_near(uv, desc, xyz, map_desc, K, c2w, radius):
    """Pairs map points with features close to where the camera should see them."""
    seen_at, cam = project(xyz, K, c2w)
    front = np.flatnonzero((cam[:, 2] > 0.1) & (seen_at > uv.min(0) - radius).all(1)
                           & (seen_at < uv.max(0) + radius).all(1))
    if not len(front):
        return front, front
    dist, near = cKDTree(uv).query(seen_at[front], k=8, distance_upper_bound=radius)
    near[dist > radius] = 0
    alike = np.where(dist <= radius, np.einsum("ijk,ik->ij", desc[near], map_desc[front]), 0)
    feature, alike = near[np.arange(len(front)), alike.argmax(1)], alike.max(1)
    # Best pairs first, then each feature is used only once.
    order = np.argsort(-alike)[:(alike > ALIKE).sum()]
    _, first = np.unique(feature[order], return_index=True)
    return front[order[first]], feature[order[first]]


def lift(uv, depth, conf, K):
    """3D points of the features and which of them have a depth we can trust."""
    h, w = depth.shape
    depth = depth.astype(np.float32)
    box = np.ones((5, 5), np.uint8)
    flat = cv2.dilate(depth, box) - cv2.erode(depth, box) < 0.06 * depth
    sure = conf > 1 + 0.4 * (np.median(conf) - 1)
    u, v = np.round(uv).astype(int).T.clip(0, [[w - 1], [h - 1]])
    z = depth[v, u]
    return pixels_to_points(z, K, uv=uv), (z > 0) & (flat & sure)[v, u]


class Map:
    """3D points that grow while the photos are read one by one."""

    def __init__(self):
        # One row for each point: x y z, weight, descriptor. It has room for more points.
        self.table = np.zeros((50000, 132), np.float32)
        self.count = 0
        self.places, self.place_points = [], []
        self.grid = defaultdict(list)       # 1 metre cell -> its places
        self.offsets = []                   # metres between each photo and the map

    def add(self, c2w, K, uv, desc, xyz):
        if self.count + len(uv) > len(self.table):
            self.clean()
        # Only places in this cell and its neighbours, so the time does not grow with the map.
        cell = np.floor(c2w[:3, 3]).astype(int)
        close = [p for step in np.ndindex(3, 3, 3) for p in self.grid[tuple(cell + step - 1)]]
        far = pose_distance(c2w, np.array([self.places[p] for p in close]).reshape(-1, 4, 4))
        order = np.argsort(far)[:12]
        ids = np.unique(np.concatenate([[]] + [self.place_points[close[n]] for n in order])).astype(int)

        rows = self.table[ids]
        old, new = match_near(uv, desc, rows[:, :3], rows[:, 4:], K, c2w, 8)
        offset = xyz[new] - rows[old, :3]
        same = np.linalg.norm(offset, axis=1) < 0.1
        old, new = old[same], new[same]
        if len(old) >= MIN_MATCHES:
            self.offsets.append(np.linalg.norm(np.median(offset[same], axis=0)))

        # A point seen again: average the position and the descriptor. Far points count less.
        weight = 1 / np.maximum(np.linalg.norm(xyz - c2w[:3, 3], axis=1), 0.3) ** 2
        fresh = np.column_stack([xyz, weight, desc]).astype(np.float32)
        rows, total = rows[old], rows[old, 3] + weight[new]
        rows += (weight[new] / total)[:, None] * (fresh[new] - rows)
        rows[:, 3], rows[:, 4:] = total, unpack(rows[:, 4:])
        self.table[ids[old]] = rows

        rest = np.delete(fresh, new, axis=0)
        self.table[self.count:self.count + len(rest)] = rest
        ids = np.concatenate([ids[old], self.count + np.arange(len(rest))])
        self.count += len(rest)

        if close and far.min() < 1:
            place = close[order[0]]
            self.place_points[place] = np.union1d(self.place_points[place], ids)
        else:
            self.grid[tuple(cell)].append(len(self.places))
            self.places.append(c2w)
            self.place_points.append(ids)

    def clean(self):
        """Keeps the best point in each cell, so the map grows with the room only."""
        table = self.table[:self.count]
        best_first = np.argsort(-table[:, 3])
        cells = np.floor(table[best_first, :3] / CELL)
        keep = np.sort(best_first[np.unique(cells, axis=0, return_index=True)[1]])
        number = np.full(self.count, -1)
        number[keep] = np.arange(len(keep))
        self.place_points = [n[n >= 0] for n in (number[p] for p in self.place_points)]
        self.count = len(keep)
        # Twice the needed size, so this happens rarely.
        self.table = np.zeros((max(50000, 2 * len(keep)), 132), np.float32)
        self.table[:len(keep)] = table[keep]


def learn_places(store):
    """Reads each photo once and writes places.npz."""
    frames, cams = store.load_frames(), store.load_cameras()
    room = Map()
    for chunk in np.unique(cams["chunk"]):
        data = store.load_chunk(chunk, ["depth", "conf"])
        for i in np.flatnonzero(cams["chunk"] == chunk):
            image = shrink(cv2.imread(frames[cams["ids"][i]]))[0]
            uv, desc = local_features(image)
            uv = uv * (cams["size"] / image.shape[1::-1])
            row, K, c2w = cams["row"][i], cams["K"][i], cams["c2w"][i]
            points, ok = lift(uv, data["depth"][row] * cams["scale"][i], data["conf"][row], K)
            if ok.sum() < MIN_MATCHES:
                continue
            room.add(c2w, K, uv[ok], desc[ok], move_points(c2w, points[ok]).astype(np.float32))
    if not room.count:
        raise ValueError("No usable points in the photos: they are too dark, blurred or plain, or have no depth")
    room.clean()
    xyz, desc = room.table[:room.count, :3], room.table[:room.count, 4:]
    words = learn_words(desc)
    looks = [global_descriptor(desc[p], words) for p in room.place_points]
    with open(store.places, "wb") as f:
        np.savez(f, xyz=xyz, desc=pack(desc), words=words, poses=np.array(room.places),
                 looks=np.array(looks, np.float16), points=np.concatenate(room.place_points),
                 ends=np.cumsum([len(p) for p in room.place_points]),
                 offset=np.median(room.offsets or [POINT_ERROR]))


@dataclass
class Found:
    ok: bool
    c2w: np.ndarray = None      # metres
    K: np.ndarray = None        # for the size of the given image
    inliers: int = 0
    error_cm: float = np.inf    # the position is usually better than this
    seconds: float = 0.0


def match_all(desc, map_desc, xyz):
    """Pairs each feature with its most similar point, if no point elsewhere is almost as similar."""
    alike = desc @ map_desc.T
    top = np.argpartition(-alike, 5, axis=1)[:, :6]
    score = np.take_along_axis(alike, top, 1)
    point, best = top[np.arange(len(top)), score.argmax(1)], score.max(1)
    elsewhere = np.linalg.norm(xyz[top] - xyz[point][:, None], axis=2) > 0.15
    second = np.where(elsewhere, score, 0).max(1)
    good = np.flatnonzero((best > 0.7) & (1 - best < 0.75 * (1 - second)))
    # Each point is used only once, by the feature that fits best.
    good = good[np.argsort(-best[good])]
    point, first = np.unique(point[good], return_index=True)
    return point, good[first]


def camera_matrix(focal, size):
    return np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1.0]])


def first_pose(xyz, uv, K):
    """Pose from pairs where many can be wrong (RANSAC)."""
    ok, r, t, good = cv2.solvePnPRansac(xyz.astype(np.float64), uv.astype(np.float64), K, None, None, None,
                                        False, 2000, 6.0, 0.999, flags=cv2.USAC_MAGSAC)
    if not ok:
        return None, 0
    R = cv2.Rodrigues(r)[0].T
    return make_pose(R, -R @ t.ravel()), len(good)


def refine(xyz, uv, K, c2w, with_focal):
    """Gauss-Newton on the pixel errors. Pairs with a big error lose their weight.

    Returns the camera, the errors (1 = usual) and the variance of the position.
    """
    for _ in range(8):
        # Seen from the camera centre, so the move of the camera is just a small t.
        local = (xyz - c2w[:3, 3]).astype(np.float64)
        turn = cv2.Rodrigues(c2w[:3, :3].T)[0]
        at, J = cv2.projectPoints(local, turn, np.zeros(3), K, None)
        # A map point that is 1 cm wrong moves more pixels when it is close.
        sigma = np.hypot(1.0, K[0, 0] * POINT_ERROR / np.maximum(local @ c2w[:3, 2], 0.05))
        diff = (uv - at[:, 0]) / sigma[:, None]
        error = np.linalg.norm(diff, axis=1)
        weight = np.repeat(1 / (1 + (error / 2) ** 2), 2)
        # The columns are turn, move and, for an unknown camera, log of the focal length.
        J = np.column_stack([J[:, :6], J[:, 6:8] @ K[[0, 1], [0, 1]]])[:, :7 if with_focal else 6]
        J /= np.repeat(sigma, 2)[:, None]
        H = J.T @ (J * weight[:, None]) + 1e-3 * np.eye(J.shape[1])
        step = np.linalg.solve(H, J.T @ (weight * diff.ravel()))
        R = cv2.Rodrigues(turn.ravel() + step[:3])[0].T
        c2w = make_pose(R, c2w[:3, 3] - R @ step[3:6])
        if with_focal:
            focal = np.exp(np.clip(step[6], -0.2, 0.2))
            K = K * [[focal, 1, 1], [1, focal, 1], [1, 1, 1]]
    return K, c2w, error, np.trace(np.linalg.inv(H)[3:6, 3:6])


class Finder:
    def __init__(self, store):
        with np.load(store.places) as f:
            self.xyz, self.desc = f["xyz"], unpack(f["desc"])
            self.words, self.poses, self.offset = f["words"], f["poses"], f["offset"]
            self.looks = f["looks"].astype(np.float32)
            self.points = np.split(f["points"], f["ends"][:-1])

    def find(self, image, K=None, near=None, exact=True):
        """near: the last pose, to look there first. exact=False: K is only a first guess."""
        start = time.time()
        small, scale = shrink(image, WIDTH if near is None else FOLLOW_WIDTH)
        uv, desc = local_features(small)
        if K is not None:
            K = np.diag([scale, scale, 1]) @ K
        likely = np.argsort(-self.looks @ global_descriptor(desc, self.words))[:15]
        tries = [likely[i:i + 5] for i in range(0, len(likely), 5)]
        if near is not None:
            tries.insert(0, np.argsort(pose_distance(near, self.poses))[:5])
        for places in tries:
            result = self.search(uv, desc, K, exact, small.shape[1::-1], places)
            if result.ok:
                result.K = np.diag([1 / scale, 1 / scale, 1]) @ result.K
                break
        result.seconds = time.time() - start
        return result

    def search(self, uv, desc, K, exact, size, places):
        ids = np.unique(np.concatenate([self.points[p] for p in places]))
        if min(len(ids), len(uv)) < MIN_MATCHES:
            return Found(False)
        xyz, map_desc = self.xyz[ids], self.desc[ids]
        sure = match_all(desc, map_desc, xyz)
        if len(sure[0]) < MIN_SURE:
            return Found(False)
        # Without a known camera, try fields of view from very wide to zoomed.
        cameras = [K] if K is not None else [camera_matrix(max(size) * f, size)
                                             for f in (0.5, 0.65, 0.85, 1.1, 1.45, 1.9)]
        poses = [(*first_pose(xyz[sure[0]], uv[sure[1]], camera), camera) for camera in cameras]
        c2w, count, camera = max(poses, key=lambda pose: pose[1])
        if count < 6:
            return Found(False)
        # The first pose shows where the other points should be, so more pairs can be used.
        for radius in (30, 15, 6):
            point, feature = match_near(uv, desc, xyz, map_desc, camera, c2w, radius)
            if len(point) < MIN_MATCHES:
                return Found(False)
            camera, c2w, error, variance = refine(xyz[point], uv[feature], camera, c2w, K is None or not exact)
        good = error < 3
        # Points close together are wrong in the same way, so all points in one part of the
        # photo count as one. The numbers 3 and 2 make about 85% of the answers better than this.
        parts = len(np.unique(uv[feature] // (max(size) / 6), axis=0))
        error_cm = 100 * np.sqrt((3 * self.offset) ** 2 + 2 * variance * len(point) / parts)
        # Pairs found near a pose always agree with it a little, even a wrong one.
        # The pairs from match_all did not know the pose, so they are the real proof.
        proof = np.linalg.norm(project(xyz[sure[0]], camera, c2w)[0] - uv[sure[1]], axis=1) < 8
        ok = (good.sum() >= MIN_MATCHES and proof.sum() >= MIN_SURE and proof.mean() > 0.25
              and error_cm < MAX_ERROR_CM)
        return Found(True, c2w, camera, int(good.sum()), float(error_cm)) if ok else Found(False)


class NewestFrame:
    """Reads a camera, stream or video in its own thread, so old frames never wait in a queue."""

    def __init__(self, source):
        self.video = cv2.VideoCapture(source)
        if not self.video.isOpened():
            raise OSError(f"cannot open {source}")
        # A file is played at about its real speed, a live camera has its own speed.
        self.pause = 1 / (self.video.get(cv2.CAP_PROP_FPS) or 30) if Path(str(source)).is_file() else 0
        self.image, self.ended = None, False
        self.changed = threading.Condition()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while not self.ended:
            ok, image = self.video.read()
            with self.changed:
                self.image, self.ended = image if ok else None, not ok
                self.changed.notify()
            time.sleep(self.pause)

    def read(self):
        """The newest frame that was not used yet, or None at the end."""
        with self.changed:
            self.changed.wait_for(lambda: self.image is not None or self.ended)
            image, self.image = self.image, None
            return image


def smooth(old, new):
    """Small changes are mostly noise and are damped, a real move is followed at once."""
    move = np.linalg.norm(new[:3, 3] - old[:3, 3]) / 0.02 + angle(old, new) / 1.0
    part = move ** 2 / (1 + move ** 2)
    turn = cv2.Rodrigues(old[:3, :3].T @ new[:3, :3])[0]
    R = old[:3, :3] @ cv2.Rodrigues(turn * part)[0]
    return make_pose(R, old[:3, 3] + part * (new[:3, 3] - old[:3, 3]))


def follow(store, source=0, viewer=None):
    """Shows live where the camera is in the model."""
    finder, frames = Finder(store), NewestFrame(source)
    last = shown = K = None
    focals = []
    while (image := frames.read()) is not None:
        found = finder.find(image, K, last, exact=len(focals) == 60)
        last = found.c2w if found.ok else None
        if found.ok:
            shown = found.c2w if shown is None else smooth(shown, found.c2w)
            if len(focals) < 60:
                # One photo gives a rough focal length, the middle of many is much better.
                focals.append(found.K[0, 0])
                K = camera_matrix(np.median(focals), image.shape[1::-1])
            x, y, z = shown[:3, 3]
            info = f"x {x:.2f} y {y:.2f} z {z:.2f} m, +-{found.error_cm:.0f} cm, {1 / found.seconds:.0f} fps"
        else:
            info = "not found"
        if viewer:
            viewer.move_camera(shown, found.K, image.shape[1::-1], found.ok, info)
        else:
            print(info)

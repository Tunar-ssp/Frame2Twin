"""Picks the photos to use, from a video or a folder. Only one or two images are in memory."""
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

MOVE = 0.04     # a new photo is taken when the picture moved this part of its width
SAME = 3.0      # mean gray difference (0-255) below this: the camera did not move
BLURRED = 0.2   # a photo with less than this part of its neighbours' sharpness is dropped


def shrink(image, side):
    scale = side / max(image.shape[:2])
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def look_at(image):
    """Sharpness, and a tiny gray copy to compare photos with."""
    gray = shrink(image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 640)
    tiny = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.Laplacian(gray, cv2.CV_64F).var(), tiny


def moved(old, new):
    """How far the picture moved between two small gray photos, as a part of the width."""
    points = cv2.goodFeaturesToTrack(old, 200, 0.01, 8)
    if points is None:
        return 1.0
    after, ok, _ = cv2.calcOpticalFlowPyrLK(old, new, points, None)
    ok = ok.ravel() == 1
    if ok.mean() < 0.5:
        return 1.0
    return np.median(np.linalg.norm(after[ok] - points[ok], axis=-1)) / old.shape[1]


def crop_to(image, shape):
    """Cuts the middle out, so that all photos have the same shape (height / width)."""
    h, w = image.shape[:2]
    new_h, new_w = min(h, round(w * shape)), min(w, round(h / shape))
    top, left = (h - new_h) // 2, (w - new_w) // 2
    return image[top:top + new_h, left:left + new_w]


def from_video(path, fps):
    """The sharpest frame of every 1/fps seconds, if the camera moved enough since the last one.
    Photos from almost the same place do not help to see depth."""
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise ValueError(f"cannot open {path}")
    window = max(1, round((video.get(cv2.CAP_PROP_FPS) or 30) / fps))
    last = best = None
    number = 0
    while True:
        ok, image = video.read()
        if ok:
            sharp, tiny = look_at(image)
            if best is None or sharp > best[0]:
                best = sharp, tiny, image
            number += 1
        if best and (not ok or number % window == 0):
            gray = shrink(cv2.cvtColor(best[2], cv2.COLOR_BGR2GRAY), 320)
            if last is None or moved(last, gray) > MOVE:
                last = gray
                yield best[2]
            best = None
        if not ok:
            return


def from_folder(folder):
    paths = sorted((p for p in Path(folder).iterdir() if p.is_file()),
                   key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.name.lower())])
    seen = []
    for path in paths:
        # half size is enough to judge a photo; OpenCV also turns it upright
        image = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        if image is None:
            print(f"cannot read {path.name}")
        else:
            seen.append((path, image.shape, *look_at(image)))
    if not seen:
        raise ValueError(f"no photos in {folder}")
    h, w = Counter(shape for _, shape, _, _ in seen).most_common(1)[0][0]
    last = None
    for i, (path, shape, sharp, tiny) in enumerate(seen):
        usual = np.median([s[2] for s in seen[max(0, i - 3):i + 4]])
        if sharp < BLURRED * usual or (last is not None and np.abs(tiny - last).mean() < SAME):
            continue
        last = tiny
        image = cv2.imread(str(path))
        yield image if shape == (h, w) else crop_to(image, h / w)


def pick_frames(source, store, fps=5.0, max_side=1600):
    source = Path(source)
    folder = store.folder / "photos"
    if source.resolve() == folder.resolve():
        raise ValueError("keep your photos outside of the result folder, its photos are replaced")
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.jpg"):
        old.unlink()
    saved, size = [], None
    for image in from_folder(source) if source.is_dir() else from_video(source, fps):
        image = shrink(image, max_side)
        size = size or image.shape[1::-1]
        if image.shape[1::-1] != size:
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        saved.append(folder / f"{len(saved):05d}.jpg")
        cv2.imwrite(str(saved[-1]), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    store.save_frames(saved)
    print(f"{len(saved)} photos")

"""Depth and cameras from Depth Anything 3, one chunk of photos at a time.

Every chunk repeats the last photos of the one before, that is how they are joined later.
A chunk that is already on the disk is not computed again.
"""
import gc
import json
from pathlib import Path

import cv2
import numpy as np
import torch

METRIC_MODEL = "depth-anything/DA3METRIC-LARGE"
SIDES = [504, 434, 364]   # longest side of the image for the model; smaller ones when memory is short
METRIC_PHOTOS = 3         # photos per chunk used to measure the real size


class Net:
    def __init__(self, name):
        from depth_anything_3.api import DepthAnything3

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = DepthAnything3.from_pretrained(name).to(device).eval()

    def cameras_and_depth(self, photos, side):
        p = self.model.inference(photos, process_res=side, use_ray_pose=True)
        # the model gives world -> camera, this project uses camera -> world
        w2c = np.tile(np.eye(4), (len(photos), 1, 1))
        w2c[:, :3] = p.extrinsics[:, :3]
        return p.depth, p.conf, p.intrinsics, np.linalg.inv(w2c)

    def metric_depth(self, photos, focal, side):
        """Metres. The model answers as if the focal length was 300 pixels."""
        p = self.model.inference(photos, process_res=side)
        depth = p.depth * focal[:, None, None] / 300
        depth[p.sky] = 0
        return depth


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def image_size(photo):
    """Size of the depth images: longest side 504, both sides a multiple of 14."""
    h, w = cv2.imread(photo).shape[:2]
    return tuple(int(round(x * SIDES[0] / max(h, w) / 14)) * 14 for x in (w, h))


def resize(images, size):
    return np.stack([cv2.resize(x.astype(np.float32), size, interpolation=cv2.INTER_NEAREST) for x in images])


def start_or_resume(store, photos, **settings):
    """Old chunks are only good for the same photos and settings."""
    settings["photos"] = [[p, Path(p).stat().st_size] for p in photos]
    note, text = store.folder / "depth.json", json.dumps(settings)
    if not note.exists() or note.read_text() != text:
        for path in store.chunk_paths():
            path.unlink()
        note.write_text(text)


def make_chunks(store, photos, model, length, shared):
    size = image_size(photos[0])
    net, level, start, number = None, 0, 0, 0
    done = len(store.chunk_paths())
    while True:
        if number < done:
            ids = store.load_chunk(number, ["ids"])["ids"]
        else:
            net = net or Net(model)
            ids = np.arange(start, min(start + length, len(photos)))
            try:
                depth, conf, K, c2w = net.cameras_and_depth([photos[i] for i in ids], SIDES[level])
            except torch.cuda.OutOfMemoryError:
                # the whole chunk is tried again, so it always comes from one run of the model
                if level + 1 < len(SIDES):
                    level += 1
                elif length // 2 > shared:
                    length //= 2
                else:
                    raise
                depth = None
            if depth is None:
                free_gpu()
                print(f"GPU memory is short: now {length} photos at {SIDES[level]} pixels")
                continue
            h, w = depth.shape[1:]
            K = K * np.array([[size[0] / w], [size[1] / h], [1]])
            conf = conf.clip(1, 10000)  # must fit in float16
            store.save_chunk(number, ids, resize(depth, size), resize(conf, size), K, c2w)
            print(f"depth: {ids[-1] + 1} of {len(photos)} photos")
        if ids[-1] == len(photos) - 1:
            return
        start = ids[-1] + 1 - shared
        number += 1


def measure_chunks(store, photos):
    """A second model knows real metres, but only for single photos. A few per chunk are enough."""
    net = None
    for number in range(len(store.chunk_paths())):
        if not np.isnan(store.load_chunk(number, ["metres"])["metres"]):
            continue
        net = net or Net(METRIC_MODEL)
        chunk = store.load_chunk(number)
        count = len(chunk["ids"])
        rows = np.unique(np.linspace(0, count - 1, METRIC_PHOTOS + 2).round().astype(int)[1:-1])
        depth, conf, K = chunk["depth"][rows], chunk["conf"][rows], chunk["K"][rows]
        focal = (K[:, 0, 0] + K[:, 1, 1]) / 2
        metric = net.metric_depth([photos[i] for i in chunk["ids"][rows]], focal, SIDES[0])
        metric = resize(metric, depth.shape[:0:-1])
        ratios = []
        for d, c, m in zip(depth.astype(np.float32), conf, metric):
            ok = (d > 0) & (m > 0) & (c >= np.median(c))
            if ok.any():
                ratios.append(np.median(m[ok] / d[ok]))
        chunk["metres"] = np.median(ratios) if ratios else np.nan
        store.save_chunk(number, **chunk)


def run(store, model="depth-anything/DA3-LARGE-1.1", length=16, shared=4):
    photos = store.load_frames()
    start_or_resume(store, photos, model=model, length=length, shared=shared)
    make_chunks(store, photos, model, length, shared)
    free_gpu()  # only one of the two models fits on a small GPU
    measure_chunks(store, photos)
    free_gpu()

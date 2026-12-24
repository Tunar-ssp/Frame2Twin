"""What each step leaves on the disk, so nothing big has to stay in memory.

twin/
  frames.json       the photos that are used, in order
  chunks/0000.npz   depth and cameras of one group of photos, in its own space and size
  cameras.npz       every camera in one space, in metres
  model.ply         the 3D model, in metres
  places.npz        what is needed to find a camera in the model
"""
import json
from pathlib import Path

import numpy as np


class Store:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.chunk_folder = self.folder / "chunks"
        self.model = self.folder / "model.ply"
        self.places = self.folder / "places.npz"
        self.cameras = self.folder / "cameras.npz"

    def save_frames(self, images):
        self.folder.mkdir(parents=True, exist_ok=True)
        text = json.dumps([str(Path(p).resolve()) for p in images], indent=0)
        (self.folder / "frames.json").write_text(text)

    def load_frames(self):
        return json.loads((self.folder / "frames.json").read_text())

    # ids    (m,)      index in frames.json
    # depth  (m,h,w)   float16, 0 = no depth, in the size of this chunk
    # conf   (m,h,w)   float16, bigger is better, starts from 1
    # K      (m,3,3)   for the size of the depth image
    # c2w    (m,4,4)   camera -> the space of this chunk
    # metres ()        metres in one unit of this chunk, or nan when it is not known
    def save_chunk(self, number, ids, depth, conf, K, c2w, metres=np.nan):
        self.chunk_folder.mkdir(parents=True, exist_ok=True)
        path = self.chunk_folder / f"{number:04d}.npz"
        part = path.with_suffix(".part")
        with open(part, "wb") as f:
            np.savez(f, ids=np.asarray(ids), depth=np.asarray(depth, np.float16),
                     conf=np.asarray(conf, np.float16), K=np.asarray(K, np.float64),
                     c2w=np.asarray(c2w, np.float64), metres=np.float64(metres))
        part.replace(path)

    def chunk_paths(self):
        return sorted(self.chunk_folder.glob("*.npz"))

    def load_chunk(self, number, only=None):
        with np.load(self.chunk_folder / f"{number:04d}.npz") as f:
            return {k: f[k] for k in (only or f.files)}

    # ids    (n,)    index in frames.json, each photo only once
    # c2w    (n,4,4) camera -> model, metres
    # K      (n,3,3) for the size of the depth image
    # chunk  (n,)    which chunk its depth is taken from
    # row    (n,)    place in that chunk
    # scale  (n,)    depth of the chunk * scale = metres
    # size   (2,)    width and height of the depth image
    def save_cameras(self, **arrays):
        with open(self.cameras, "wb") as f:
            np.savez(f, **arrays)

    def load_cameras(self):
        with np.load(self.cameras) as f:
            return {k: f[k] for k in f.files}

"""Joins the depth of all photos into one coloured surface, in metres.

The room is cut in small voxels. Every voxel keeps the average signed distance to the surface,
and the surface is where this distance is zero. Only blocks of 8x8x8 voxels near a surface exist,
and they live in a file on the disk, so the memory depends on the size of the room and not on the photos.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from numba import njit, prange, types
from numba.typed import Dict
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

B = 8  # voxels on one side of a block
FAR = 6.0  # metres, depth behind this is too rough to use
# Every voxel keeps 6 sums: weight, weight * distance, colour weight, colour weight * (r, g, b)


@njit(cache=True)
def pack(x, y, z):
    """Block position to one number, for the hash table."""
    return ((x + (1 << 20)) << 42) | ((y + (1 << 20)) << 21) | (z + (1 << 20))


@njit(cache=True)
def unpack(key):
    low = (1 << 21) - 1
    return (key >> 42) - (1 << 20), ((key >> 21) & low) - (1 << 20), (key & low) - (1 << 20)


@njit(cache=True, parallel=True)
def pixel_weights(depth, sure, K):
    """Confident, close and seen from the front is good. At the edge of an object the weight is 0."""
    h, w = depth.shape
    out = np.zeros((h, w), np.float32)
    for v in prange(2, h - 2):
        for u in range(2, w - 2):
            z = depth[v, u]
            left, right, up, down = depth[v, u - 2], depth[v, u + 2], depth[v - 2, u], depth[v + 2, u]
            if min(z, left, right, up, down) <= 0:
                continue
            slope_u = max(abs(right - z), abs(z - left)) / 2 * K[0, 0] / z
            slope_v = max(abs(down - z), abs(z - up)) / 2 * K[1, 1] / z
            facing = 1 / np.sqrt(1 + slope_u ** 2 + slope_v ** 2)
            if facing > 0.15:
                out[v, u] = sure[v, u] * facing / z ** 2
    return out


@njit(cache=True, parallel=True)
def believable(n, others, depth, K, c2w):
    """False where more photos look through the surface of photo n than see it at the same place."""
    h, w = depth.shape[1:]
    same, through = np.zeros((h, w), np.int32), np.zeros((h, w), np.int32)
    for m in others:
        T = np.linalg.inv(c2w[m]) @ c2w[n]
        for v in prange(h):
            for u in range(w):
                z = depth[n, v, u]
                if z <= 0:
                    continue
                x, y = (u - K[n, 0, 2]) / K[n, 0, 0] * z, (v - K[n, 1, 2]) / K[n, 1, 1] * z
                deep = T[2, 0] * x + T[2, 1] * y + T[2, 2] * z + T[2, 3]
                if deep <= 0.05:
                    continue
                a = (T[0, 0] * x + T[0, 1] * y + T[0, 2] * z + T[0, 3]) / deep * K[m, 0, 0] + K[m, 0, 2]
                b = (T[1, 0] * x + T[1, 1] * y + T[1, 2] * z + T[1, 3]) / deep * K[m, 1, 1] + K[m, 1, 2]
                if 0 <= a < w - 1 and 0 <= b < h - 1:
                    off = depth[m, int(np.rint(b)), int(np.rint(a))] - deep
                    same[v, u] += abs(off) < 0.03 * deep
                    through[v, u] += off > 0.06 * deep
    return same >= through


@njit(cache=True)
def find_blocks(table, depth, weight, K, c2w, size, band):
    """Walks along the rays of the photo. Adds blocks near the surface, returns all blocks on the way."""
    R, t = c2w[:3, :3].copy(), c2w[:3, 3]
    seen = set()
    for v in range(0, depth.shape[0], 5):
        for u in range(0, depth.shape[1], 5):
            if weight[v, u] == 0:
                continue
            ray = R @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
            step = size / 2
            x, y, z = (t + ray * step) / size  # counted in blocks
            last = -1
            for n in range(1, int((depth[v, u] + band) / step) + 2):
                key = pack(int(np.floor(x)), int(np.floor(y)), int(np.floor(z)))
                x, y, z = x + ray[0] / 2, y + ray[1] / 2, z + ray[2] / 2
                if key == last:
                    continue
                last = key
                if key not in table and n * step > depth[v, u] - band:
                    table[key] = len(table)
                if key in table:
                    seen.add(key)
    return np.array(list(seen))


@njit(cache=True, parallel=True)
def add_photo(voxels, table, keys, depth, weight, colour, K, c2w, voxel, band):
    h, w = depth.shape
    R, t = c2w[:3, :3], c2w[:3, 3]
    blocks = np.array([table[key] for key in keys])
    for n in prange(len(keys)):
        bx, by, bz = unpack(keys[n])
        for i in range(B ** 3):
            x = (bx * B + i // 64 + 0.5) * voxel - t[0]
            y = (by * B + i // 8 % 8 + 0.5) * voxel - t[1]
            z = (bz * B + i % 8 + 0.5) * voxel - t[2]
            deep = R[0, 2] * x + R[1, 2] * y + R[2, 2] * z
            if deep < 0.05:
                continue
            u = int(np.rint((R[0, 0] * x + R[1, 0] * y + R[2, 0] * z) / deep * K[0, 0] + K[0, 2]))
            v = int(np.rint((R[0, 1] * x + R[1, 1] * y + R[2, 1] * z) / deep * K[1, 1] + K[1, 2]))
            if u < 0 or v < 0 or u >= w or v >= h or weight[v, u] == 0:
                continue
            distance = depth[v, u] - deep
            if distance < -band:
                continue  # behind the surface, nothing is known
            cell = voxels[blocks[n], i]
            cell[0] += weight[v, u]
            cell[1] += weight[v, u] * min(distance, band)
            if distance < band:
                cell[2] += weight[v, u]
                for c in range(3):
                    cell[3 + c] += weight[v, u] * colour[v, u, c]


@njit(cache=True)
def find_cell(table, block, x, y, z):
    """Voxel x, y, z counted from the corner of a block, can also be in the next block."""
    if min(x, y, z) < 0 or max(x, y, z) >= B:
        bx, by, bz = unpack(block)
        block = pack(bx + x // B, by + y // B, bz + z // B)
    return table[block] if block in table else -1, (x % B) * 64 + (y % B) * 8 + z % B


@njit(cache=True)
def make_vertices(voxels, table, keys, ids, first, voxel, min_weight):
    """Surface nets: one vertex in every cube of 8 voxels where the distance changes its sign."""
    points = np.empty((len(keys) * B ** 3, 3), np.float32)
    colours = np.empty((len(keys) * B ** 3, 3), np.uint8)
    count = 0
    d = np.empty((2, 2, 2))
    for key in keys:
        corner = np.array(unpack(key)) * B
        for i in range(B ** 3):
            x, y, z = i // 64, i // 8 % 8, i % 8
            rgb, rgb_weight, known = np.zeros(3), 0.0, True
            for j in range(8):
                block, n = find_cell(table, key, x + j // 4, y + j // 2 % 2, z + j % 2)
                if block < 0 or voxels[block, n, 0] < min_weight:
                    known = False
                    break
                cell = voxels[block, n]
                d[j // 4, j // 2 % 2, j % 2] = cell[1] / cell[0]
                rgb += cell[3:]
                rgb_weight += cell[2]
            if not known or d.min() >= 0 or d.max() < 0:
                continue
            total, crossings = np.zeros(3), 0
            for a in range(8):
                for axis in range(3):
                    b = a | (1 << axis)
                    da, db = d[a & 1, a >> 1 & 1, a >> 2], d[b & 1, b >> 1 & 1, b >> 2]
                    if (da < 0) != (db < 0):
                        p = np.array([a & 1, a >> 1 & 1, a >> 2], np.float64)
                        p[axis] = da / (da - db)
                        total += p
                        crossings += 1
            points[count] = (corner + np.array([x, y, z]) + 0.5 + total / crossings) * voxel
            colours[count] = rgb / max(rgb_weight, 1e-9)
            count += 1
            ids[table[key], i] = first + count  # the first vertex is 1
    return points[:count].copy(), colours[:count].copy()


@njit(cache=True)
def make_faces(voxels, table, keys, ids):
    """Every edge between two voxels with a different sign gets two triangles from the 4 cubes around it."""
    faces = np.empty((len(keys) * B ** 3 * 6, 3), np.int32)
    count = 0
    step = np.eye(3).astype(np.int64)
    for key in keys:
        for i in range(B ** 3):
            p = np.array([i // 64, i // 8 % 8, i % 8])
            start = voxels[table[key], i]
            if start[0] == 0:
                continue
            for axis in range(3):
                q = p + step[axis]
                block, n = find_cell(table, key, q[0], q[1], q[2])
                if block < 0 or voxels[block, n, 0] == 0 or (start[1] < 0) == (voxels[block, n, 1] < 0):
                    continue
                s, t = step[(axis + 1) % 3], step[(axis + 2) % 3]
                quad = np.zeros(4, np.int64)
                for m, q in enumerate((p, p - s, p - s - t, p - t)):
                    block, n = find_cell(table, key, q[0], q[1], q[2])
                    if block >= 0:
                        quad[m] = ids[block, n]
                if quad.min() == 0:
                    continue
                if start[1] >= 0:  # the front of a triangle looks at the free space
                    quad = quad[::-1]
                faces[count] = quad[0] - 1, quad[1] - 1, quad[2] - 1
                faces[count + 1] = quad[0] - 1, quad[2] - 1, quad[3] - 1
                count += 2
    return faces[:count].copy()


def drop_islands(points, colours, faces, voxel, min_area):
    """Removes pieces that touch nothing and are smaller than min_area (square metres)."""
    links = coo_matrix((np.ones(len(faces) * 2, bool), (faces[:, [0, 1]].ravel(), faces[:, [1, 2]].ravel())),
                       shape=(len(points), len(points)))
    piece = connected_components(links, directed=False)[1]
    keep = np.bincount(piece)[piece] * voxel ** 2 > min_area
    new_id = np.cumsum(keep) - 1
    return points[keep], colours[keep], new_id[faces[keep[faces[:, 0]]]].astype(np.int32)


@njit(cache=True, parallel=True)
def see_points(points, image, depth, weight, K, c2w):
    """Colour of every point in this photo and how good it is, 0 if something stands in front of it."""
    h, w = depth.shape
    R, t = c2w[:3, :3], c2w[:3, 3]
    grow_u, grow_v = image.shape[1] / w, image.shape[0] / h
    seen = np.zeros((len(points), 4), np.float32)
    for n in prange(len(points)):
        x, y, z = points[n, 0] - t[0], points[n, 1] - t[1], points[n, 2] - t[2]
        deep = R[0, 2] * x + R[1, 2] * y + R[2, 2] * z
        if deep < 0.05:
            continue
        u = (R[0, 0] * x + R[1, 0] * y + R[2, 0] * z) / deep * K[0, 0] + K[0, 2]
        v = (R[0, 1] * x + R[1, 1] * y + R[2, 1] * z) / deep * K[1, 1] + K[1, 2]
        if not (0 <= u < w - 1 and 0 <= v < h - 1):
            continue
        column, row = int(np.rint(u)), int(np.rint(v))
        if weight[row, column] == 0 or abs(depth[row, column] - deep) > 0.03 + 0.02 * deep:
            continue
        a = min((u + 0.5) * grow_u - 0.5, image.shape[1] - 1.001)
        b = min((v + 0.5) * grow_v - 0.5, image.shape[0] - 1.001)
        i, j = int(b), int(a)
        b, a = b - i, a - j
        for c in range(3):
            top = image[i, j, c] * (1 - a) + image[i, j + 1, c] * a
            low = image[i + 1, j, c] * (1 - a) + image[i + 1, j + 1, c] * a
            seen[n, c] = top * (1 - b) + low * b
        seen[n, 3] = weight[row, column]
    return seen


def paint(store, points, colours):
    """Colours from the full photos. They have far more detail than the voxels."""
    sums = np.zeros((len(points), 4))
    for depth, weight, image, K, c2w in photos(store, "colours", 500):
        small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), depth.shape[::-1], interpolation=cv2.INTER_AREA)
        sharp = np.sqrt(cv2.Laplacian(small, cv2.CV_32F).var())
        seen = see_points(points, image, depth, weight, K, c2w)
        ids = np.flatnonzero(seen[:, 3])
        if len(ids) < 100:
            continue
        # a phone changes the brightness all the time, so bring every photo to the average colours
        light = np.median((colours[ids] + 5.0) / (seen[ids, :3] + 5), axis=0)
        # the 4th power: the best photos decide, the others hardly count
        good = (seen[ids, 3:].astype(float) * sharp / 20) ** 4
        sums[ids, :3] += good * seen[ids, :3] * light
        sums[ids, 3:] += good
    done = sums[:, 3] > 0
    colours[done] = np.clip(np.rint(sums[done, :3] / sums[done, 3:]), 0, 255)
    return colours


def write_ply(path, points, colours, faces):
    vertex = np.empty(len(points), [("p", "<f4", 3), ("c", "u1", 3)])
    vertex["p"], vertex["c"] = points, colours
    face = np.empty(len(faces), [("n", "u1"), ("v", "<i4", 3)])
    face["n"], face["v"] = 3, faces
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    header += [f"property float {c}" for c in "xyz"]
    header += [f"property uchar {c}" for c in ("red", "green", "blue")]
    header += [f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header\n"]
    with open(path, "wb") as f:
        f.write("\n".join(header).encode())
        vertex.tofile(f)
        face.tofile(f)


def open_scratch(path, dtype, *shape):
    """An array in a file. The system keeps the used parts in memory. A bigger shape adds zeros at the end."""
    mode = "r+" if path.exists() else "w+"
    return np.asarray(np.memmap(path, dtype, mode, shape=shape))


def photos(store, name, most):
    """Goes over the photos, not more than `most` of them: depth in metres, how good each pixel is,
    the photo and its camera."""
    cams, images = store.load_cameras(), store.load_frames()
    use = np.arange(len(cams["ids"])) % (len(cams["ids"]) // most + 1) == 0
    done = 0
    for number in np.unique(cams["chunk"]):
        chunk = store.load_chunk(number, ["depth", "conf"])
        sure = chunk["conf"].astype(np.float32) - 1
        typical = np.median(sure[chunk["depth"] > 0])
        # a typical pixel gets 1, also when the model is equally sure of everything
        sure = np.clip(sure / typical, 0, 2) if typical > 0 else np.ones_like(sure)
        mine = np.flatnonzero(cams["chunk"] == number)
        depths = chunk["depth"][cams["row"][mine]].astype(np.float32)
        depths *= cams["scale"][mine, None, None].astype(np.float32)
        depths[depths > FAR] = 0
        for n, i in enumerate(mine):
            if not use[i]:
                continue
            done += 1
            if done % 100 == 0:
                print(f"{name}: {done} of {use.sum()} photos")
            others = np.array([m for m in range(len(mine)) if m != n and abs(m - n) <= 4], np.int64)
            weight = pixel_weights(depths[n], sure[cams["row"][i]], cams["K"][i])
            if len(others):
                weight *= believable(n, others, depths, cams["K"][mine], cams["c2w"][mine])
            image = cv2.cvtColor(cv2.imread(images[cams["ids"][i]]), cv2.COLOR_BGR2RGB)
            yield depths[n], weight, image, cams["K"][i], cams["c2w"][i]


def fuse(store, path, voxel, band):
    table = Dict.empty(types.int64, types.int64)
    voxels = open_scratch(path, np.float32, 4096, B ** 3, 6)
    for depth, weight, image, K, c2w in photos(store, "model", 2000):
        colour = cv2.resize(image, depth.shape[::-1], interpolation=cv2.INTER_AREA)
        keys = find_blocks(table, depth, weight, K, c2w, voxel * B, band)
        if len(table) > len(voxels):
            voxels = open_scratch(path, np.float32, len(table) * 2, B ** 3, 6)
        add_photo(voxels, table, keys, depth, weight, colour, K, c2w, voxel, band)
    return voxels, table


def build(store, voxel=0.01, min_weight=0.1, min_area=0.05):
    """Writes store.model and returns the number of points and triangles.
    min_weight 1 is one good photo from 1 m, 0.1 is one from 3 m."""
    with TemporaryDirectory(dir=store.folder) as folder:
        voxels, table = fuse(store, Path(folder) / "voxels", voxel, band=max(4 * voxel, 0.06))
        keys = np.array(list(table.keys()))
        ids = open_scratch(Path(folder) / "ids", np.int32, len(keys), B ** 3)  # 0 = no vertex
        parts = [keys[i:i + 1024] for i in range(0, len(keys), 1024)]
        points, colours, count = [], [], 0
        for part in parts:
            p, c = make_vertices(voxels, table, part, ids, count, voxel, min_weight)
            points.append(p)
            colours.append(c)
            count += len(p)
        if count == 0:
            raise ValueError("the depth images give no surface")
        faces = np.concatenate([make_faces(voxels, table, part, ids) for part in parts])
        del voxels, ids
    points, colours, faces = drop_islands(np.concatenate(points), np.concatenate(colours), faces, voxel, min_area)
    write_ply(store.model, points, paint(store, points, colours), faces)
    return len(points), len(faces)

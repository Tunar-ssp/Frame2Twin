"""Joins all chunks into one space, in metres, with y pointing down.

1. neighbouring chunks share photos: link them with a sim3
2. find photos far apart in time that show the same place, and link their chunks too (a loop)
3. move all chunks a little until the links agree as well as possible
"""
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .geometry import fit_sim3, make_pose, move_camera, move_points, pixels_to_points, scale_of

KEY_EVERY = 2         # only every second photo is used to look for loops
FEATURES = 600        # SIFT points per photo
WORDS = 32            # size of the vocabulary that describes a photo
NEIGHBOURS = 10       # similar photos to look at for each photo
LOOPS_PER_CHUNK = 5   # most similar chunks to test for each chunk
MIN_MATCHES = 25      # a loop needs this many matches that agree
TOLERANCE = 0.04      # 3D error of a good match, relative to the usual depth
LOOP_WEIGHT = 0.1     # a loop is about three times less exact than a link between neighbours
ERROR = 0.03          # links that disagree more than this (relative to the depth) are doubted


def make_link(a, b, S, points):
    """S moves chunk b into chunk a. Six points with the same centre and spread as all the points
    hold the same information about S, so a link stays tiny."""
    centre = points.mean(0)
    spread, axes = np.linalg.eigh(np.cov(points.T))
    arms = np.sqrt(3 * np.maximum(spread, 0))[:, None] * axes.T
    six = centre + np.concatenate([arms, -arms])
    return a, b, move_points(S, six), six


def link_neighbours(number, a, b):
    """Every pixel of a shared photo has a point in both chunks, so nothing has to be searched.
    The cameras give the turn, the depth gives the size and the offset."""
    in_a, in_b, sizes, turn = [], [], [], np.zeros((3, 3))
    for i, j in zip(*np.nonzero(a["ids"][:, None] == b["ids"])):
        sure = np.minimum(a["conf"][i], b["conf"][j])
        mask = np.zeros(sure.shape, bool)
        mask[::6, ::6] = True
        mask &= (a["depth"][i] > 0) & (b["depth"][j] > 0)
        if not mask.any():
            continue
        mask &= sure >= (1 + np.median(sure[mask])) / 2  # confidence starts at 1
        in_a.append(move_points(a["c2w"][i], pixels_to_points(a["depth"][i], a["K"][i], mask)))
        in_b.append(move_points(b["c2w"][j], pixels_to_points(b["depth"][j], b["K"][j], mask)))
        sizes.append(np.median(a["depth"][i][mask].astype(float) / b["depth"][j][mask]))
        turn += a["c2w"][i][:3, :3] @ b["c2w"][j][:3, :3].T
    if not in_a:
        raise ValueError(f"chunks {number} and {number + 1} have no depth in the photos they share")
    turn = move_camera(make_pose(turn, np.zeros(3)), np.eye(4))[:3, :3]
    in_a, in_b = np.concatenate(in_a), np.concatenate(in_b)
    S = make_pose(turn, np.zeros(3), np.mean(sizes))
    S[:3, 3] = np.median(in_a - move_points(S, in_b), axis=0)
    # a good link is about 1 to 2 % off, a broken one more than 100 %
    off = np.median(np.linalg.norm(move_points(S, in_b) - in_a, axis=1))
    if off > 0.1 * np.median(a["depth"][a["depth"] > 0]):
        print(f"warning: chunks {number} and {number + 1} do not fit together")
    return make_link(number, number + 1, S, in_b)


def save_features(file, chunk, photos, sift):
    """SIFT points of some photos of the chunk, with their 3D place in the chunk."""
    h, w = chunk["depth"].shape[1:]
    all_words, all_points = [], []
    for row in range(0, len(chunk["ids"]), KEY_EVERY):
        gray = cv2.imread(photos[chunk["ids"][row]], cv2.IMREAD_GRAYSCALE)
        gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
        keys = sift.detect(gray)
        # SIFT can give one place twice, with two directions
        keys = list({k.pt: k for k in keys}.values())
        keys, words = sift.compute(gray, keys)
        if not keys:
            words = np.zeros((0, 128), np.float32)
        uv = np.array([k.pt for k in keys]).reshape(-1, 2)
        u, v = np.minimum(uv.round().astype(int), [w - 1, h - 1]).T
        z, sure = chunk["depth"][row][v, u], chunk["conf"][row]
        ok = (z > 0) & (sure[v, u] >= (1 + np.median(sure)) / 2)
        points = pixels_to_points(z[ok], chunk["K"][row], uv=uv[ok])
        all_points.append(move_points(chunk["c2w"][row], points))
        words = words[ok]
        all_words.append(np.sqrt(words / words.sum(1, keepdims=True)).astype(np.float32))
    starts = np.cumsum([0] + [len(w) for w in all_words])
    np.savez(file, words=np.concatenate(all_words), points=np.concatenate(all_points), starts=starts)


def describe_photos(files):
    """One short vector per photo (VLAD: how its SIFT points differ from the usual ones)."""
    rng = np.random.default_rng(0)
    sample = []
    for file in files:
        words = np.load(file)["words"]
        sample.append(words[rng.permutation(len(words))[:max(40000 // len(files), 1)]])
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-4)
    cv2.setRNGSeed(0)
    _, _, usual = cv2.kmeans(np.concatenate(sample), WORDS, None, stop, 1, cv2.KMEANS_PP_CENTERS)
    tree = cKDTree(usual)
    shorter = rng.normal(size=(WORDS * 128, 256)).astype(np.float32)
    vectors, where = [], []
    for number, file in enumerate(files):
        f = np.load(file)
        words, starts = f["words"], f["starts"]
        for k in range(len(starts) - 1):
            mine = words[starts[k]:starts[k + 1]]
            nearest = tree.query(mine)[1]
            vlad = np.zeros((WORDS, 128), np.float32)
            np.add.at(vlad, nearest, mine - usual[nearest])
            vlad /= np.linalg.norm(vlad, axis=1, keepdims=True) + 1e-9
            vectors.append(vlad.ravel() @ shorter)
            where.append((number, k))
    vectors = np.array(vectors) - np.mean(vectors, 0)
    _, _, main = np.linalg.svd(vectors, full_matrices=False)
    vectors = vectors @ main[:32].T
    return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9), where


def match_photos(f, g, i, j):
    """3D points of the same things in photo i of one chunk and photo j of another."""
    a, b = slice(*f["starts"][i:i + 2]), slice(*g["starts"][j:j + 2])
    pairs = cv2.BFMatcher().knnMatch(f["words"][a], g["words"][b], k=2)
    good = [(p[0].queryIdx, p[0].trainIdx) for p in pairs
            if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    one, two = np.array(good, int).reshape(-1, 2).T
    two, first = np.unique(two, return_index=True)
    one = one[first]
    return f["points"][a][one], g["points"][b][two]


def fit_matches(a, b, tolerance, rng):
    """RANSAC: try three matches at a time and keep the sim3 that most matches agree with."""
    best = np.zeros(len(a), bool)
    for _ in range(300):
        three = rng.choice(len(a), 3, replace=False)
        if (a[three] == a[three[0]]).all():
            continue
        S = fit_sim3(a[three], b[three])
        good = np.linalg.norm(move_points(S, a) - b, axis=1) < tolerance
        if good.sum() > best.sum():
            best = good
    return best


def find_loops(files, depths):
    vectors, where = describe_photos(files)
    distances, others = cKDTree(vectors).query(vectors, k=min(NEIGHBOURS + 1, len(vectors)))
    similar = defaultdict(set)
    for one, two in enumerate(others):
        for distance, other in zip(distances[one], two):
            (a, i), (b, j) = sorted((where[one], where[other]))
            if b - a > 1:
                similar[a, b].add((distance, i, j))
    partners = defaultdict(list)
    for (a, b), pairs in similar.items():
        partners[a].append((min(pairs), (a, b)))
        partners[b].append((min(pairs), (a, b)))
    tests = {pair for p in partners.values() for _, pair in sorted(p)[:LOOPS_PER_CHUNK]}

    rng = np.random.default_rng(0)
    loops = []
    for a, b in sorted(tests):
        f, g = (dict(np.load(files[n])) for n in (a, b))
        matches = [match_photos(f, g, i, j) for _, i, j in sorted(similar[a, b])[:6]]
        in_a, in_b = (np.concatenate(m) for m in zip(*matches))
        if len(in_a) < MIN_MATCHES:
            continue
        good = fit_matches(in_b, in_a, TOLERANCE * depths[a], rng)
        if good.sum() >= MIN_MATCHES:
            loops.append(make_link(a, b, fit_sim3(in_b[good], in_a[good]), in_b[good]))
    return loops


def move_by(points):
    """How points react to a small step (3), turn (3) and growth (1) of their chunk."""
    J = np.zeros(points.shape + (7,))
    x, y, z = np.moveaxis(points, -1, 0)
    J[..., 0, 0] = J[..., 1, 1] = J[..., 2, 2] = 1
    J[..., 0, 4], J[..., 0, 5] = z, -y
    J[..., 1, 3], J[..., 1, 5] = -z, x
    J[..., 2, 3], J[..., 2, 4] = y, -x
    J[..., 6] = points
    return J


def optimise(places, links, loops, depths):
    """Gauss-Newton on the sim3 of every chunk; the first one stays where it is.
    A link touches only two chunks, so the matrix is sparse and memory grows linearly."""
    n, m = len(places), len(links) + len(loops)
    a, b, in_a, in_b = (np.array(x) for x in zip(*(links + loops)))
    depth = depths[a][:, None, None]
    index = np.concatenate([a[:, None] * 7 + np.arange(7), b[:, None] * 7 + np.arange(7)], 1)
    rows, cols = np.repeat(index, 14, 1).ravel(), np.tile(index, (1, 14)).ravel()
    for step in range(40):
        # the points of b, seen from chunk a, against where chunk a has them
        world = np.einsum("nij,nkj->nki", places[b, :3, :3], in_b) + places[b, None, :3, 3]
        back = np.linalg.inv(places[a])
        r = np.einsum("nij,nkj->nki", back[:, :3, :3], world) + back[:, None, :3, 3] - in_a
        J = np.einsum("nij,nkjl->nkil", back[:, :3, :3], move_by(world))
        r, J = r / depth, np.concatenate([-J, J], 3) / depth[..., None]
        # At first everything counts, so a wrong link cannot win only because it was first.
        # Then we get stricter, and links and loops that do not fit the others lose their weight.
        error = (r ** 2).sum(2).mean(1)
        limit = max(1.0 * 0.8 ** step, ERROR) ** 2
        w = (limit / (limit + error)) ** 2
        if limit == ERROR ** 2:
            w[len(links):] *= LOOP_WEIGHT
        r, J = r.reshape(m, -1), J.reshape(m, -1, 14)
        H = np.einsum("n,nki,nkj->nij", w, J, J).ravel()
        g = np.einsum("n,nki,nk->ni", w, J, r).ravel()
        H = coo_matrix((H, (rows, cols)), (7 * n, 7 * n)).tocsc()
        g = np.bincount(index.ravel(), g, 7 * n)
        change = -spsolve(H[7:, 7:], g[7:]).reshape(-1, 7)
        for i, c in enumerate(change, 1):
            places[i] = make_pose(cv2.Rodrigues(c[3:6])[0], c[:3], np.exp(c[6])) @ places[i]
    return places, trusted_chunks(n, a, b, error)


def trusted_chunks(n, a, b, error):
    """A chunk is trusted when it is tied to the others in more than one way. One that hangs on a
    single link, while another link says it is wrong, is left out: a missing wall is better
    than a second one in the wrong place."""
    good = error < (3 * ERROR) ** 2
    ties = nx.Graph()
    ties.add_nodes_from(range(n))
    ties.add_edges_from(zip(a[good], b[good]))
    strong = ties.copy()
    strong.remove_edges_from(list(nx.bridges(ties)))
    groups = list(nx.connected_components(strong))
    main = max(groups, key=len)
    doubted = set(a[~good]) | set(b[~good])
    for group in groups:
        if group is not main and group & doubted:
            ties.remove_nodes_from(group)
    trusted = np.zeros(n, bool)
    trusted[list(nx.node_connected_component(ties, min(main)))] = True
    return trusted


def find_normals(depth, K, c2w):
    """Normals of a depth image on a coarse grid, in the space of the chunk."""
    depth = depth[::8, ::8].astype(np.float32)
    points = pixels_to_points(depth, K / [[8], [8], [1]], np.ones(depth.shape, bool))
    P = points.reshape(depth.shape + (3,))
    n = np.cross(P[2:, 1:-1] - P[:-2, 1:-1], P[1:-1, 2:] - P[1:-1, :-2])
    n = n[cv2.erode(depth, np.ones((3, 3)))[1:-1, 1:-1] > 0]
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / (length + 1e-12))[::10] @ c2w[:3, :3].T


def turn_level(normals, cameras):
    """The floor, tables and the ceiling share one normal: the most common one near the
    camera's own down. Gives the rotation that turns it to y."""
    down = cameras[:, :3, 1].mean(0)
    down /= np.linalg.norm(down)
    normals = normals * np.sign(normals @ down)[:, None]
    normals = normals[normals @ down > np.cos(np.radians(40))]
    if len(normals) > 100:
        normals = normals[::len(normals) // 3000 + 1]
        close = normals @ normals.T > np.cos(np.radians(5))
        down = normals[close[close.sum(1).argmax()]].mean(0)
        down /= np.linalg.norm(down)
    x = np.cross(down, np.eye(3)[np.abs(down).argmin()])
    x /= np.linalg.norm(x)
    return np.stack([x, down, np.cross(x, down)])


def weighted_median(x, weights):
    order = np.argsort(x)
    total = np.cumsum(weights[order])
    return x[order][np.searchsorted(total, total[-1] / 2)]


def join(store, scale_by=1.0, close_loops=True):
    """Writes all cameras in metres. scale_by corrects the size by hand: real length / length in
    the model. Returns False when the real size is not known."""
    photos = store.load_frames()
    count = len(store.chunk_paths())
    close_loops = close_loops and count > 2
    sift = cv2.SIFT_create(FEATURES)
    links, loops, depths, normals, metres = [], [], [], [], []
    seen = defaultdict(list)
    with tempfile.TemporaryDirectory() as folder:
        files = [Path(folder) / f"{number}.npz" for number in range(count)]
        before = None
        for number in range(count):
            chunk = store.load_chunk(number)
            metres.append(chunk["metres"])
            depths.append(np.median(chunk["depth"][chunk["depth"] > 0]).astype(float))
            if before is not None:
                links.append(link_neighbours(number - 1, before, chunk))
            for row, i in enumerate(chunk["ids"]):
                # a shared photo is taken from the chunk where it is further from the ends
                margin = min(row, len(chunk["ids"]) - 1 - row)
                seen[i].append((margin, number, row, chunk["c2w"][row], chunk["K"][row]))
                if row % 4 == 0:
                    found = find_normals(chunk["depth"][row], chunk["K"][row], chunk["c2w"][row])
                    normals.append((number, found))
            if close_loops:
                save_features(files[number], chunk, photos, sift)
            before = chunk
        if close_loops:
            loops = find_loops(files, depths)

    places = [np.eye(4)]
    for _, _, in_a, in_b in links:
        places.append(places[-1] @ fit_sim3(in_b, in_a))
    places = np.array(places)
    fits = np.ones(count, bool)
    if loops:
        places, fits = optimise(places, links, loops, np.array(depths))
    grow = np.array([scale_of(S) for S in places])
    print(f"{fits.sum()} of {count} chunks joined, {len(loops)} loops")

    best = {i: [s for s in all_seen if fits[s[1]]] for i, all_seen in seen.items()}
    best = {i: max(good, key=lambda s: s[0]) for i, good in best.items() if good}
    ids = np.array(sorted(best))
    _, chunk, row, c2w, K = (np.array(x) for x in zip(*(best[i] for i in ids)))
    c2w = np.array([move_camera(places[c], T) for c, T in zip(chunk, c2w)])
    normals = np.concatenate([n @ places[c][:3, :3].T / grow[c] for c, n in normals if fits[c]])
    c2w = make_pose(turn_level(normals, c2w), np.zeros(3)) @ c2w

    # each chunk has its own guess of the real size, the median of all is safer than any of them,
    # but if the model is wrong about the whole room, only scale_by can fix it
    metres = np.array(metres)
    known = ~np.isnan(metres) & fits
    unit = scale_by
    if known.any():
        unit *= weighted_median(metres[known] / grow[known], np.bincount(chunk, minlength=count)[known])
    else:
        print("the real size is not known, so lengths are not in metres")
    c2w[:, :3, 3] *= unit
    height, width = before["depth"].shape[1:]
    store.save_cameras(ids=ids, c2w=c2w, K=K, chunk=chunk, row=row, scale=grow[chunk] * unit,
                       size=np.array([width, height]))
    return bool(known.any())

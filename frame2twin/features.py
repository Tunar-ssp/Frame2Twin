import cv2
import numpy as np


def local_features(image, count=1200):
    """Corners and blobs of a photo: pixels (n,2) and descriptors (n,128) of length 1.

    To use another method, replace this function. The rest only needs unit vectors
    where a bigger dot product means more similar.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    # A low contrast limit, so plain walls and leather also give some points.
    sift = cv2.SIFT_create(count, contrastThreshold=0.02)
    keys, desc = sift.detectAndCompute(gray, None)
    if not keys:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    uv = np.array([k.pt for k in keys], np.float32)
    # RootSIFT: the square root makes a few very strong edges less important.
    desc = np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1e-6))
    return uv, desc.astype(np.float32)


def pack(desc):
    return np.round(desc * 255).astype(np.uint8)


def unpack(desc):
    desc = desc.astype(np.float32)
    return desc / np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-6)


def learn_words(desc, count=64):
    """Typical descriptors of this room (k-means), used by global_descriptor."""
    cv2.setRNGSeed(0)
    sample = desc[np.random.default_rng(0).permutation(len(desc))[:20000]]
    stop = (cv2.TERM_CRITERIA_MAX_ITER, 15, 0)
    return cv2.kmeans(sample, min(count, len(sample)), None, stop, 1, cv2.KMEANS_PP_CENTERS)[2]


def global_descriptor(desc, words):
    """One vector for the whole photo (VLAD): how its features differ from the words."""
    word = (desc @ words.T - (words ** 2).sum(1) / 2).argmax(1)
    total = np.zeros_like(words)
    np.add.at(total, word, desc - words[word])
    total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-6)
    return total.ravel() / max(np.linalg.norm(total), 1e-6)

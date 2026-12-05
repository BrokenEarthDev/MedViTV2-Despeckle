"""MedMNIST+ (224 x 224) data access as plain uint8 arrays."""
from __future__ import annotations

import os

import numpy as np


def load_split(dataset: str, split: str, root: str, size: int = 224):
    """Return (images uint8 (N,H,W[,3]), labels int (N,), task string)."""
    import medmnist
    from medmnist import INFO

    os.makedirs(root, exist_ok=True)
    info = INFO[dataset]
    cls = getattr(medmnist, info["python_class"])
    ds = cls(split=split, download=True, as_rgb=False, root=root, size=size)
    imgs = np.asarray(ds.imgs)
    labels = np.asarray(ds.labels).reshape(len(imgs), -1)
    if labels.shape[1] != 1:
        raise NotImplementedError("multi-label datasets are not supported")
    return imgs, labels[:, 0].astype(np.int64), info["task"]


def n_classes(dataset: str) -> int:
    from medmnist import INFO
    return len(INFO[dataset]["label"])


def stratified_subset(labels: np.ndarray, max_n: int | None, seed: int = 0) -> np.ndarray:
    """Indices of a class-stratified random subset (all indices if max_n is None or large)."""
    n = len(labels)
    if max_n is None or max_n >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    picked = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        take = max(1, int(round(max_n * len(idx) / n)))
        picked.append(rng.choice(idx, size=min(take, len(idx)), replace=False))
    return np.sort(np.concatenate(picked))[:max_n]


def synthetic_split(n: int = 32, n_cls: int = 2, size: int = 224, seed: int = 0):
    """Small fake dataset for tests: smooth blobs whose brightness encodes the class."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    labels = rng.integers(0, n_cls, size=n)
    imgs = np.empty((n, size, size), np.uint8)
    for i, c in enumerate(labels):
        cy, cx = rng.uniform(0.3, 0.7, 2)
        blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 0.02)
        img = 60 + 40 * c + 120 * blob + 10 * np.sin(12 * xx)
        imgs[i] = np.clip(img, 0, 255).astype(np.uint8)
    return imgs, labels.astype(np.int64), "binary-class" if n_cls == 2 else "multi-class"

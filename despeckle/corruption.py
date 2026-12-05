"""Reproducible MedMNIST-C corruptions.

We call the corruption objects of the official ``medmnistc`` package
(Di Salvo et al., 2024) and follow its dataset-generation recipe exactly:
grey image -> RGB -> corrupt -> back to grey with PIL ('L'). The only change is
seeding: MedMNIST-C draws noise from NumPy's global generator once per test
set, while we seed every image from (dataset, split, index, severity, repeat).
That makes each noisy image reproducible on its own and lets us repeat the
corruption with several independent noise seeds.

MedMNIST-C's speckle noise is u = clip(v + v * n), n ~ N(0, c^2), applied to
each RGB channel independently. Converting back to grey averages the channels
with weights (0.299, 0.587, 0.114), so the effective noise is still
multiplicative (gamma = 1 in the Coupé model) with std ~0.668 c.
"""
from __future__ import annotations

import zlib

import numpy as np
from PIL import Image

# MedMNIST-C speckle severities for the datasets used here, copied from
# medmnistc/corruptions/registry.py (v0.1.0). Used only if the full registry cannot be
# imported: it pulls in ImageMagick (via `wand`) for blur corruptions we do not need.
# tests/test_corruption.py checks these against the registry when it is importable.
SPECKLE_PARAMS = {
    "breastmnist": [0.10, 0.15, 0.20, 0.25, 0.30],
    "octmnist": [0.15, 0.30, 0.40, 0.50, 0.60],
    "pneumoniamnist": [0.05, 0.07, 0.10, 0.15, 0.20],
}

try:
    from medmnistc.corruptions.registry import CORRUPTIONS_DS, DATASET_RGB
except Exception:  # ImageMagick / wand missing: build just the speckle corruptor
    from medmnistc.corruptions.noise import SpeckleNoise

    CORRUPTIONS_DS = {d: {"speckle_noise": SpeckleNoise(severity_params=p)} for d, p in SPECKLE_PARAMS.items()}
    DATASET_RGB = {d: False for d in SPECKLE_PARAMS}


def severity_params(dataset: str, corruption: str = "speckle_noise") -> list:
    return list(CORRUPTIONS_DS[dataset][corruption].severity_params)


def image_seed(dataset: str, split: str, index: int, severity: int, repeat: int) -> int:
    return zlib.crc32(f"{dataset}|{split}|{int(index)}|{int(severity)}|{int(repeat)}".encode()) & 0xFFFFFFFF


def corrupt_images(
    imgs: np.ndarray,
    dataset: str,
    split: str,
    indices: np.ndarray,
    severity: int,
    repeat: int,
    corruption: str = "speckle_noise",
) -> np.ndarray:
    """Corrupt a stack of uint8 images.

    Args:
        imgs: (N, H, W) uint8 grey images (or (N, H, W, 3) for RGB datasets).
        indices: dataset indices of the N images (used for seeding).
        severity: 0 = clean (returned unchanged), 1..5 = MedMNIST-C severities.
        repeat: noise-seed index.
    """
    if severity == 0:
        return imgs.copy()
    if not 1 <= severity <= 5:
        raise ValueError("severity must be 0..5")
    corruptor = CORRUPTIONS_DS[dataset][corruption]
    is_rgb = DATASET_RGB[dataset]
    out = np.empty_like(imgs)
    for n, (img, idx) in enumerate(zip(imgs, indices)):
        np.random.seed(image_seed(dataset, split, idx, severity, repeat))
        rgb = Image.fromarray(img).convert("RGB")
        noisy = corruptor.apply(rgb, severity - 1)
        if not is_rgb:
            noisy = np.array(Image.fromarray(noisy).convert("L"))
        out[n] = noisy
    return out

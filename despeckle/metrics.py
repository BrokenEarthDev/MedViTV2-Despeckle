"""Classification metrics, image-quality metrics, and paired statistical tests."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import roc_auc_score

# ----------------------------------------------------------------------------- classification


def accuracy(y: np.ndarray, prob: np.ndarray) -> float:
    return float((prob.argmax(1) == y).mean())


def balanced_error(y: np.ndarray, prob: np.ndarray) -> float:
    pred = prob.argmax(1)
    recalls = [np.mean(pred[y == c] == c) for c in np.unique(y)]
    return float(1.0 - np.mean(recalls))


def auc(y: np.ndarray, prob: np.ndarray) -> float:
    """MedMNIST convention: binary -> AUC of the positive-class score; multi-class -> macro one-vs-rest."""
    if len(np.unique(y)) < 2:
        return float("nan")
    if prob.shape[1] == 2:
        return float(roc_auc_score(y, prob[:, 1]))
    return float(roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=np.arange(prob.shape[1])))


def _binary_auc_ranks(y: np.ndarray, score: np.ndarray) -> float:
    pos = y.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fast_auc(y: np.ndarray, prob: np.ndarray) -> float:
    """Same value as ``auc`` (Mann-Whitney form), ~50x faster; used inside bootstraps."""
    if prob.shape[1] == 2:
        return _binary_auc_ranks(y, prob[:, 1])
    vals = [_binary_auc_ranks(y == c, prob[:, c]) for c in range(prob.shape[1])]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


# ----------------------------------------------------------------------------- image quality


def psnr(x: torch.Tensor, ref: torch.Tensor, data_range: float = 255.0) -> torch.Tensor:
    """Per-image PSNR (dB) for (B,1,H,W) tensors."""
    mse = ((x.float() - ref.float()) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return 10.0 * torch.log10(data_range ** 2 / mse)


def _gaussian_window(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    g = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(x: torch.Tensor, ref: torch.Tensor, data_range: float = 255.0) -> torch.Tensor:
    """Per-image SSIM (Wang et al., 2004): 11x11 Gaussian window, sigma 1.5, valid region.
    Matches skimage.metrics.structural_similarity(gaussian_weights=True, sigma=1.5,
    use_sample_covariance=False, data_range=255)."""
    x, ref = x.float(), ref.float()
    w = _gaussian_window(device=x.device)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_x, mu_y = F.conv2d(x, w), F.conv2d(ref, w)
    sxx = F.conv2d(x * x, w) - mu_x ** 2
    syy = F.conv2d(ref * ref, w) - mu_y ** 2
    sxy = F.conv2d(x * ref, w) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return s.flatten(1).mean(1)


# ----------------------------------------------------------------------------- statistics


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    """Two-sided exact McNemar test on paired per-image correctness."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    if n01 + n10 == 0:
        return 1.0
    return float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong_test(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> tuple[float, float, float]:
    """DeLong et al. (1988) test for two correlated ROC AUCs (binary labels).
    Fast midrank algorithm of Sun & Xu (2014). Returns (auc_a, auc_b, two-sided p)."""
    y = np.asarray(y).astype(bool)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    m, n = len(pos), len(neg)
    preds = np.vstack([score_a, score_b])
    tx = np.array([_midrank(p[pos]) for p in preds])
    ty = np.array([_midrank(p[neg]) for p in preds])
    tz = np.array([_midrank(np.concatenate([p[pos], p[neg]])) for p in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 1.0
    z = (aucs[0] - aucs[1]) / math.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(2 * stats.norm.sf(abs(z)))


def cluster_bootstrap(metric_fn, n_items: int, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Bootstrap over images (the resampling unit). ``metric_fn(idx)`` returns a scalar
    computed on the resampled images (e.g. averaged over all noise seeds of those images)."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = metric_fn(rng.integers(0, n_items, n_items))
    return out


def ci95(samples: np.ndarray) -> tuple[float, float]:
    s = samples[np.isfinite(samples)]
    if len(s) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def bootstrap_p(diff_samples: np.ndarray) -> float:
    """Two-sided bootstrap p-value for H0: difference = 0 (percentile method)."""
    d = diff_samples[np.isfinite(diff_samples)]
    if len(d) == 0:
        return float("nan")
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return float(min(1.0, max(p, 1.0 / len(d))))


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()

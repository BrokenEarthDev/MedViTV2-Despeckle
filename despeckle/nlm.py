"""Bayesian non-local means with the Pearson distance (GPU, PyTorch).

Implements the speckle filter of

    P. Coupé, P. Hellier, C. Kervrann, C. Barillot,
    "Nonlocal means-based speckle filtering for ultrasound images,"
    IEEE Trans. Image Processing, 18(10):2221-2229, 2009.

Noise model (Loupas et al., as used by Coupé et al.):

    u(x) = v(x) + v(x)^gamma * eta(x),   eta ~ N(0, sigma^2)

Pearson distance between the block B_i around x_i and a candidate block B_j
(paper, Eq. 11; the candidate block is in the denominator):

    d_P(B_i, B_j) = sum_p (u_p(B_i) - u_p(B_j))^2 / u_p(B_j)^(2*gamma)

Block weight (paper, Eq. 3 with d_P substituted):

    w(B_i, B_j) = exp(-d_P / h^2) / Z_i

gamma = 0 makes d_P the squared Euclidean distance, i.e. the standard
(additive-Gaussian) blockwise NL-means. One implementation therefore covers
both the baseline and the speckle-aware filter, so the comparison changes
exactly one factor: the noise model.

Implementation notes (all documented in the README):
* Blockwise restoration with block step n = 1: every pixel is a block centre,
  and the final value of a pixel is the mean of all restored blocks covering
  it. The paper uses n = 2 only as a speed-up; on a GPU n = 1 is affordable.
* Block preselection on block means: mu1 < mean(B_i)/mean(B_j) < 1/mu1.
* The block's weight with itself is set to the maximum weight of the other
  blocks (the usual NL-means convention), so it cannot dominate.
* (u + eps)^(2*gamma) avoids division by zero on black pixels.
* Intensities are on the 0-255 scale, as in the paper and the authors'
  MATLAB package, so h values are comparable with the paper's.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class NLMParams:
    gamma: float = 0.5          # noise-model exponent (0 = Gaussian / standard NL-means)
    h: float = 14.0             # smoothing parameter
    search_radius: int = 5      # M  -> (2M+1)^2 search window (paper: M = 5 for the phantom)
    patch_radius: int = 2       # alpha -> (2 alpha+1)^2 blocks (paper: alpha = 2 for the phantom)
    mu1: float | None = 0.6     # block preselection threshold (paper: 0.6 for real US); None = off
    eps: float = 1.0            # stabiliser for (u + eps)^(2 gamma), 0-255 scale
    aggregation: str = "block"  # "block" (paper) or "pixel" (classic pixelwise NL-means)
    self_weight: str = "max"    # "max" (paper/Buades convention) or "one" (scikit-image fast mode)
    cutoff: float | None = None # drop weights with d_P/h^2 > cutoff (scikit-image uses 5); None = keep all


def h_reference(gamma: float, patch_radius: int, v_ref: float = 100.0, sigma_ref: float = 0.2) -> float:
    """Typical Pearson distance scale, used to put h on a unit-free grid.

    For two noisy copies of the same flat block of intensity v with relative
    noise std sigma (u = v(1 + n)), E[(u_i - u_j)^2 / u_j^(2 gamma)] is about
    2 sigma^2 v^(2 - 2 gamma), so E[d_P] is about 2 P sigma^2 v^(2 - 2 gamma).
    h = beta * sqrt(E[d_P]) lets one beta grid work for every gamma.
    For gamma = 0.5 and 5x5 blocks this gives h_ref = 14.1, which sits inside
    the paper's range (h = 12-16 for the phantom experiments).
    """
    P = (2 * patch_radius + 1) ** 2
    return math.sqrt(2.0 * P * sigma_ref ** 2 * v_ref ** (2.0 - 2.0 * gamma))


def _shift(U: torch.Tensor, off: int, dy: int, dx: int, H: int, W: int) -> torch.Tensor:
    """Crop of the padded image U whose top-left sits at (off+dy, off+dx)."""
    return U[:, :, off + dy: off + dy + H, off + dx: off + dx + W]


@torch.no_grad()
def bayesian_nlm(u: torch.Tensor, p: NLMParams) -> torch.Tensor:
    """Filter a batch of images.

    Args:
        u: (B, 1, H, W) float tensor on the 0-255 scale (any device).
        p: filter parameters.
    Returns:
        (B, 1, H, W) float tensor, same scale.
    """
    if u.dim() != 4 or u.shape[1] != 1:
        raise ValueError(f"expected (B,1,H,W), got {tuple(u.shape)}")
    if p.aggregation not in ("block", "pixel"):
        raise ValueError(f"unknown aggregation {p.aggregation!r}")
    u = u.float()
    B, _, H, W = u.shape
    M, a = int(p.search_radius), int(p.patch_radius)
    k = 2 * a + 1
    pad = M + a
    if pad >= min(H, W):
        raise ValueError("search_radius + patch_radius must be smaller than the image size")

    U = F.pad(u, (pad, pad, pad, pad), mode="reflect")
    Ha, Wa = H + 2 * a, W + 2 * a
    base = _shift(U, M, 0, 0, Ha, Wa)            # u(y) for y in the image grown by alpha
    two_g = 2.0 * float(p.gamma)
    inv_h2 = 1.0 / float(p.h) ** 2

    use_presel = p.mu1 is not None and 0.0 < p.mu1 < 1.0
    if use_presel:
        means = F.avg_pool2d(U, k, stride=1)     # block means on the image grown by M
        m_c = _shift(means, M, 0, 0, H, W) + p.eps
        lo, hi = float(p.mu1), 1.0 / float(p.mu1)

    offsets = [(dy, dx) for dy in range(-M, M + 1) for dx in range(-M, M + 1) if (dy, dx) != (0, 0)]

    def weight(dy: int, dx: int) -> torch.Tensor:
        sh = _shift(U, M, dy, dx, Ha, Wa)        # u(y + delta)
        t = (base - sh) ** 2
        if two_g != 0.0:
            t = t / (sh + p.eps) ** two_g
        d = F.avg_pool2d(t, k, stride=1) * (k * k) * inv_h2   # d_P / h^2 for every block centre
        w = torch.exp(-d)
        if p.cutoff is not None:
            w = w * (d <= p.cutoff)
        if use_presel:
            ratio = m_c / (_shift(means, M, dy, dx, H, W) + p.eps)
            w = w * ((ratio > lo) & (ratio < hi))
        return w

    # Pass 1: normalisation Z and the self weight.
    Z = torch.zeros_like(u)
    wmax = torch.zeros_like(u)
    num = torch.zeros_like(u) if p.aggregation == "pixel" else None
    for dy, dx in offsets:
        w = weight(dy, dx)
        Z += w
        torch.maximum(wmax, w, out=wmax)
        if num is not None:
            num += w * _shift(U, pad, dy, dx, H, W)
    w0 = torch.ones_like(u) if p.self_weight == "one" else torch.where(wmax > 0, wmax, torch.ones_like(wmax))
    Z += w0

    if p.aggregation == "pixel":
        num += w0 * u
        return num / Z

    # Pass 2 (blockwise): each block centre x restores its whole block as
    # sum_delta w_delta(x) u(x + delta + q) / Z(x); a pixel y averages the
    # estimates of every block that covers it, which gives
    #   out(y) = sum_delta u(y + delta) * mean_{x in block(y)} [w_delta(x) / Z(x)].
    def spread(wn: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(wn, k, stride=1, padding=a, count_include_pad=False)

    out = spread(w0 / Z) * u
    for dy, dx in offsets:
        out += spread(weight(dy, dx) / Z) * _shift(U, pad, dy, dx, H, W)
    return out

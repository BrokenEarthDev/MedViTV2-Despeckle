import numpy as np
import pytest
import torch
from scipy.ndimage import median_filter as scipy_median
from skimage.restoration import denoise_nl_means

from despeckle.filters import FilterSpec, apply_filter, median_filter, tuning_grid
from despeckle.metrics import psnr
from despeckle.nlm import NLMParams, bayesian_nlm, h_reference


def _phantom(size=64, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    v = 60 + 120 * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2 < 0.08) + 40 * (xx > 0.7)
    return v.astype(np.float64), rng


def _speckle(v, c, rng):
    return np.clip(v + v * rng.normal(0, c, v.shape), 0, 255)


def _reference_nlm(u, gamma, h, M, a, mu1, eps, aggregation):
    """Brute-force loop transcription of Coupé et al. (2009), Eqs. 3 and 11, with
    blockwise restoration (step 1), mean-based preselection and max self-weight."""
    H, W = u.shape
    pad = M + a
    U = np.pad(u, pad, mode="reflect")
    k = 2 * a + 1
    blk = lambda y, x: U[y + pad - a: y + pad + a + 1, x + pad - a: x + pad + a + 1]  # noqa: E731
    est = np.zeros((H, W))
    cnt = np.zeros((H, W))
    out_pix = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            bi = blk(y, x)
            ws, blocks = [], []
            for dy in range(-M, M + 1):
                for dx in range(-M, M + 1):
                    if dy == 0 and dx == 0:
                        continue
                    bj = blk(y + dy, x + dx)
                    d = np.sum((bi - bj) ** 2 / (bj + eps) ** (2 * gamma))
                    w = np.exp(-d / h ** 2)
                    if mu1 is not None:
                        r = (bi.mean() + eps) / (bj.mean() + eps)
                        w *= (mu1 < r < 1 / mu1)
                    ws.append(w)
                    blocks.append(bj)
            w0 = max(ws) if max(ws) > 0 else 1.0
            ws.append(w0)
            blocks.append(bi)
            ws = np.array(ws) / np.sum(ws)
            restored = np.tensordot(ws, np.array(blocks), axes=1)       # (k, k)
            out_pix[y, x] = restored[a, a]
            for i in range(k):
                for j in range(k):
                    yy, xx = y - a + i, x - a + j
                    if 0 <= yy < H and 0 <= xx < W:
                        est[yy, xx] += restored[i, j]
                        cnt[yy, xx] += 1
    return out_pix if aggregation == "pixel" else est / cnt


@pytest.mark.parametrize("gamma,mu1,aggregation", [(0.0, None, "block"), (0.5, 0.6, "block"),
                                                    (1.0, 0.8, "block"), (0.5, 0.6, "pixel")])
def test_matches_loop_reference(gamma, mu1, aggregation):
    v, rng = _phantom(size=14, seed=5)
    u = _speckle(v, 0.3, rng)
    M, a, eps = 2, 1, 1.0
    h = h_reference(gamma, a)
    ref = _reference_nlm(u, gamma, h, M, a, mu1, eps, aggregation)
    p = NLMParams(gamma=gamma, h=h, search_radius=M, patch_radius=a, mu1=mu1, eps=eps,
                  aggregation=aggregation)
    ours = bayesian_nlm(torch.tensor(u)[None, None].double(), p)[0, 0].double().numpy()
    assert np.allclose(ours, ref, atol=1e-3), np.abs(ours - ref).max()


def test_gamma0_pixelwise_agrees_with_scikit_image():
    """gamma=0 + pixel aggregation + self weight 1 + no preselection is plain NL-means.
    scikit-image's fast mode is not an exact reference: its integral-image box sums a
    4x4 window offset by half a pixel for patch_size=5 (while normalising by 25), cuts
    weights below exp(-5) and uses an approximate exp. So we only require the two
    outputs to be far closer to each other than to the noisy input. The exact check
    against the paper's formula is test_matches_loop_reference."""
    v, rng = _phantom()
    u = _speckle(v, 0.2, rng)
    a, M, h_sk = 2, 5, 0.15                      # skimage on [0,1] with mean (per-pixel) distances
    ref = denoise_nl_means(u / 255.0, patch_size=2 * a + 1, patch_distance=M, h=h_sk,
                           fast_mode=True, sigma=0.0) * 255.0
    P = (2 * a + 1) ** 2
    p = NLMParams(gamma=0.0, h=h_sk * 255.0 * np.sqrt(P), search_radius=M, patch_radius=a,
                  mu1=None, aggregation="pixel", self_weight="one", cutoff=5.0)
    ours = bayesian_nlm(torch.tensor(u)[None, None].float(), p)[0, 0].double().numpy()
    inner = (slice(M + a, -(M + a)), slice(M + a, -(M + a)))
    rmse = lambda x: np.sqrt(np.mean((x[inner] - ref[inner]) ** 2))  # noqa: E731
    assert 20 * np.log10(rmse(u) / rmse(ours)) > 12.0


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("aggregation", ["block", "pixel"])
def test_denoises_and_stays_in_range(gamma, aggregation):
    v, rng = _phantom(seed=1)
    u = torch.tensor(_speckle(v, 0.3, rng))[None, None].float()
    p = NLMParams(gamma=gamma, h=1.0 * h_reference(gamma, 2), aggregation=aggregation)
    out = bayesian_nlm(u, p)
    clean = torch.tensor(v)[None, None].float()
    assert psnr(out, clean) > psnr(u, clean) + 2.0
    assert out.min() >= u.min() - 1e-3 and out.max() <= u.max() + 1e-3   # convex combination


def test_constant_image_is_fixed_point():
    u = torch.full((2, 1, 32, 32), 77.0)
    for agg in ("block", "pixel"):
        out = bayesian_nlm(u, NLMParams(gamma=0.5, h=5.0, aggregation=agg))
        assert torch.allclose(out, u, atol=1e-3)


def test_tiny_h_returns_input():
    v, rng = _phantom(seed=2)
    u = torch.tensor(_speckle(v, 0.2, rng))[None, None].float()
    out = bayesian_nlm(u, NLMParams(gamma=1.0, h=1e-4, mu1=None))
    assert torch.allclose(out, u, atol=1e-2)


def test_median_matches_scipy():
    rng = np.random.default_rng(0)
    u = rng.uniform(0, 255, (40, 50))
    for k in (3, 5, 7):
        ours = median_filter(torch.tensor(u)[None, None].float(), k)[0, 0].numpy()
        ref = scipy_median(u, size=k, mode="mirror")
        assert np.allclose(ours, ref, atol=1e-3)


def test_filter_specs_roundtrip():
    cfg = {"filters": {"median": {"k": [3, 5]},
                       "nlm": {"gammas": [0.0, 1.0], "beta": [0.5, 1.0], "search_radius": 3,
                               "patch_radius": 1, "mu1": 0.6, "eps": 1.0}}}
    specs = tuning_grid(cfg)
    assert len(specs) == 1 + 2 + 4
    keys = [s.key for s in specs]
    assert len(set(keys)) == len(keys)
    for s in specs:
        assert FilterSpec.from_key(s.key, cfg["filters"]["nlm"]) == s
        out = apply_filter(s, torch.full((1, 1, 24, 24), 50.0), cfg["filters"]["nlm"])
        assert out.shape == (1, 1, 24, 24)
    assert {s.family for s in specs} == {"none", "median", "nlm_g0", "nlm_g1"}

import numpy as np
import torch
from skimage.metrics import structural_similarity
from sklearn.metrics import roc_auc_score

from despeckle import metrics as M


def test_ssim_matches_skimage():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 255, (64, 64))
    b = np.clip(a + rng.normal(0, 20, a.shape), 0, 255)
    ref = structural_similarity(a, b, gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
                                data_range=255)
    ours = float(M.ssim(torch.tensor(a)[None, None], torch.tensor(b)[None, None])[0])
    assert abs(ours - ref) < 1e-4


def test_psnr_value():
    a = torch.zeros(1, 1, 8, 8)
    b = torch.full((1, 1, 8, 8), 10.0)
    assert abs(float(M.psnr(b, a)[0]) - 10 * np.log10(255 ** 2 / 100)) < 1e-4


def test_delong_matches_sklearn_and_is_symmetric():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s1 = y + rng.normal(0, 1.0, 300)
    s2 = y + rng.normal(0, 1.5, 300)
    a1, a2, p = M.delong_test(y, s1, s2)
    assert abs(a1 - roc_auc_score(y, s1)) < 1e-9 and abs(a2 - roc_auc_score(y, s2)) < 1e-9
    assert abs(p - M.delong_test(y, s2, s1)[2]) < 1e-12
    assert M.delong_test(y, s1, s1)[2] == 1.0
    assert 0 <= p <= 1


def test_mcnemar():
    a = np.array([1] * 30 + [0] * 5 + [1] * 50, bool)
    b = np.array([0] * 30 + [1] * 5 + [1] * 50, bool)
    p = M.mcnemar_exact(a, b)
    assert p < 0.001
    assert M.mcnemar_exact(a, a) == 1.0


def test_holm():
    adj = M.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_auc_and_accuracy_conventions():
    y = np.array([0, 1, 1, 0])
    prob = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.9, 0.1]])
    assert M.accuracy(y, prob) == 0.75
    assert M.auc(y, prob) == roc_auc_score(y, prob[:, 1])
    assert abs(M.balanced_error(y, prob) - 0.25) < 1e-12

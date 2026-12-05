import numpy as np
from PIL import Image

from despeckle.corruption import CORRUPTIONS_DS, corrupt_images, image_seed, severity_params


def _imgs(n=4, size=64):
    rng = np.random.default_rng(0)
    return rng.integers(40, 200, (n, size, size)).astype(np.uint8)


def test_clean_is_unchanged():
    x = _imgs()
    assert np.array_equal(corrupt_images(x, "breastmnist", "test", np.arange(4), 0, 0), x)


def test_deterministic_and_seed_dependent():
    x = _imgs()
    idx = np.arange(4)
    a = corrupt_images(x, "breastmnist", "test", idx, 3, 0)
    b = corrupt_images(x, "breastmnist", "test", idx, 3, 0)
    c = corrupt_images(x, "breastmnist", "test", idx, 3, 1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.dtype == np.uint8 and a.shape == x.shape


def test_follows_medmnistc_recipe():
    """Same as MedMNIST-C's DatasetManager: grey -> RGB -> corrupt -> 'L'."""
    x = _imgs(1)
    ours = corrupt_images(x, "octmnist", "test", np.array([7]), 2, 3)[0]
    np.random.seed(image_seed("octmnist", "test", 7, 2, 3))
    rgb = Image.fromarray(x[0]).convert("RGB")
    ref = np.array(Image.fromarray(CORRUPTIONS_DS["octmnist"]["speckle_noise"].apply(rgb, 1)).convert("L"))
    assert np.array_equal(ours, ref)


def test_noise_is_multiplicative():
    """Residual std grows linearly with intensity (gamma = 1) at ~0.668 c."""
    c = severity_params("octmnist")[2]
    out = []
    for level in (60, 120):
        x = np.full((1, 128, 128), level, np.uint8)
        y = corrupt_images(x, "octmnist", "test", np.array([0]), 3, 0).astype(float)
        out.append(np.std(y - level) / level)
    assert abs(out[0] - out[1]) < 0.03
    assert abs(np.mean(out) - 0.668 * c) < 0.05


def test_vendored_params_match_registry():
    from despeckle.corruption import SPECKLE_PARAMS
    for d, params in SPECKLE_PARAMS.items():
        assert list(CORRUPTIONS_DS[d]["speckle_noise"].severity_params) == params

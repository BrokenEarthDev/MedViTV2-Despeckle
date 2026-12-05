"""Step 5 - check the Bayesian NL-means implementation against external references.

  python scripts/05_validate_filter.py skimage
      gamma = 0, pixelwise: compare with scikit-image's NL-means on BreastMNIST test images.
      (The exact check against the paper's equations is tests/test_nlm.py::test_matches_loop_reference.)

  python scripts/05_validate_filter.py export --n 5 --severity 3
      Write speckled BreastMNIST test images (and their clean versions) as PNGs to
      results/matlab_validation/input/ for the authors' MATLAB package (OBNLMpackage, SpeckleRemoval.m).

  python scripts/05_validate_filter.py compare --matlab-dir results/matlab_validation/matlab_out \
      --gamma 0.5 --h 10 --search-radius 5 --patch-radius 2
      Filter the same PNGs with our implementation using the parameters you set in
      SpeckleRemoval.m, and report the agreement (PSNR / SSIM between the two outputs, after a
      least-squares intensity scale, because the MATLAB package rescales its output to 0-255).
      The authors note the MATLAB version differs from the C++ code of the paper, so expect close
      agreement, not identical pixels.
"""
import glob
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image

from _common import get_data, parser, setup
from despeckle import metrics as M
from despeckle.corruption import corrupt_images
from despeckle.nlm import NLMParams, bayesian_nlm


def _t(a):
    return torch.from_numpy(np.asarray(a, np.float32))[None, None]


def cmd_skimage(cfg, args):
    from skimage.restoration import denoise_nl_means
    imgs, _, _ = get_data(cfg, "breastmnist", "test", args.synthetic)
    rows = []
    a, Mr, h_sk = 2, 5, 0.15
    for i in range(args.n):
        noisy = corrupt_images(imgs[i:i + 1], "breastmnist", "test", np.array([i]), args.severity, 0)[0].astype(float)
        ref = denoise_nl_means(noisy / 255.0, patch_size=2 * a + 1, patch_distance=Mr, h=h_sk,
                               fast_mode=True, sigma=0.0) * 255.0
        p = NLMParams(gamma=0.0, h=h_sk * 255.0 * (2 * a + 1), search_radius=Mr, patch_radius=a, mu1=None,
                      aggregation="pixel", self_weight="one", cutoff=5.0)
        ours = bayesian_nlm(_t(noisy), p)
        rows.append({"image": i, "PSNR(ours, skimage)": float(M.psnr(ours, _t(ref))),
                     "PSNR(noisy, skimage)": float(M.psnr(_t(noisy), _t(ref))),
                     "SSIM(ours, skimage)": float(M.ssim(ours, _t(ref)))})
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    print("scikit-image's fast mode sums a 4x4 window offset by half a pixel for patch_size=5, cuts weights "
          "below exp(-5) and uses an approximate exp, so agreement is close but not exact.")
    df.to_csv(os.path.join(cfg["results_dir"], "validate_skimage.csv"), index=False)


def cmd_export(cfg, args):
    d = os.path.join(cfg["results_dir"], "matlab_validation", "input")
    os.makedirs(d, exist_ok=True)
    imgs, _, _ = get_data(cfg, "breastmnist", "test", args.synthetic)
    for i in range(args.n):
        noisy = corrupt_images(imgs[i:i + 1], "breastmnist", "test", np.array([i]), args.severity, 0)[0]
        Image.fromarray(noisy).save(os.path.join(d, f"breast_{i:03d}_s{args.severity}.png"))
        Image.fromarray(imgs[i]).save(os.path.join(d, f"breast_{i:03d}_clean.png"))
    print(f"wrote {2 * args.n} PNGs to {d}. Run SpeckleRemoval.m on the *_s{args.severity}.png files and save "
          f"each output as <same name>_matlab.png in a folder you pass to --matlab-dir.")


def cmd_compare(cfg, args):
    inp = os.path.join(cfg["results_dir"], "matlab_validation", "input")
    p = NLMParams(gamma=args.gamma, h=args.h, search_radius=args.search_radius, patch_radius=args.patch_radius,
                  mu1=args.mu1, aggregation="block")
    rows = []
    for path in sorted(glob.glob(os.path.join(args.matlab_dir, "*_matlab.png"))):
        stem = os.path.basename(path).replace("_matlab.png", "")
        noisy = np.array(Image.open(os.path.join(inp, stem + ".png")).convert("L"), float)
        clean = np.array(Image.open(os.path.join(inp, stem.rsplit("_s", 1)[0] + "_clean.png")).convert("L"), float)
        mat = np.array(Image.open(path).convert("L"), float)
        ours = bayesian_nlm(_t(noisy), p)[0, 0].numpy()
        scale = float((mat * ours).sum() / max((mat * mat).sum(), 1e-9))   # least-squares intensity match
        mat_s = mat * scale
        rows.append({"image": stem, "scale": scale,
                     "PSNR(ours, matlab)": float(M.psnr(_t(ours), _t(mat_s))),
                     "SSIM(ours, matlab)": float(M.ssim(_t(ours), _t(mat_s))),
                     "PSNR(noisy, matlab)": float(M.psnr(_t(noisy), _t(mat_s))),
                     "PSNR(ours, clean)": float(M.psnr(_t(ours), _t(clean))),
                     "PSNR(matlab, clean)": float(M.psnr(_t(mat_s), _t(clean)))})
    if not rows:
        raise SystemExit(f"no *_matlab.png files in {args.matlab_dir}")
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    df.to_csv(os.path.join(cfg["results_dir"], "validate_matlab.csv"), index=False)


def main():
    p = parser(__doc__)
    p.add_argument("command", choices=["skimage", "export", "compare"])
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--matlab-dir", default=None)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--h", type=float, default=10.0)
    p.add_argument("--search-radius", type=int, default=5)
    p.add_argument("--patch-radius", type=int, default=2)
    p.add_argument("--mu1", type=float, default=None)
    args = p.parse_args()
    cfg = setup(args)
    {"skimage": cmd_skimage, "export": cmd_export, "compare": cmd_compare}[args.command](cfg, args)


if __name__ == "__main__":
    main()

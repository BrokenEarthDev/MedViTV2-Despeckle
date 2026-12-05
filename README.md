# Can Classical Despeckling Protect a Modern Classifier?
### Bayesian NL-means as a front-end for MedViTV2

ELEC 6661 (Medical Image Processing), Concordia University, Fall 2026 — final project by Karim Eldahshan.

This repository is a fork of **[MedViTV2](https://github.com/IMPACT-L/MedViTV2)** (Manzari et al., *Applied Soft Computing*, 2025).
The original README is kept as [`README_MedViTV2.md`](README_MedViTV2.md); all original code, history and the MIT licence are preserved.
Everything added by this project lives in `despeckle/`, `scripts/`, `tests/`, `configs/` and `notebooks/`.

**Main deliverable:** [`notebooks/MedViTV2_Despeckling.ipynb`](notebooks/MedViTV2_Despeckling.ipynb) ([open in Google Colab](https://colab.research.google.com/github/BrokenEarthDev/MedViTV2-Despeckle/blob/main/notebooks/MedViTV2_Despeckling.ipynb)). It contains the Abstract, Proposed Modifications, Experimental Results and Discussion, and runs every step below.

---

## What the project does

Speckle is the dominant noise in ultrasound and OCT, and MedViTV2 is evaluated on speckle-corrupted images in MedMNIST-C. We implement the speckle filter of **Coupé et al., "Nonlocal means-based speckle filtering for ultrasound images", IEEE TIP 2009** (one of the course's listed papers) as a GPU filter, put it in front of the **frozen, released** MedViTV2 classifier, and ask:

* **H1.** At high noise, does Bayesian NL-means beat standard NL-means, which beats a median filter?
* **H2.** Does filtering work best when the noise-model exponent γ matches the corruption (γ = 1 for MedMNIST-C speckle)?
* **H3.** Beyond a certain filtering strength, do gains in PSNR/SSIM stop translating into gains in accuracy?

**Comparison (each step adds one piece of noise-model knowledge):** no filter → median → standard NL-means (γ = 0, Gaussian model) → Bayesian NL-means (γ = 0.5, the paper's setting). **Ablation:** γ ∈ {0, 0.5, 1} and the filtering strength h.

**Data:** BreastMNIST (ultrasound) and OCTMNIST (OCT), plus PneumoniaMNIST (X-ray) as a control, at 224×224 with the official splits; speckle from the official `medmnistc` package at severities 1–5. BreastMNIST is derived from the BUSI dataset, so its *clean* images already contain real scanner speckle: filtering them is a real-speckle test.

**Protocol:** reproduce the baseline first; tune every filter with the same grid on the validation split; report a *blind* setting (one setting for all severities, the honest headline) and an *oracle* setting (tuned per severity, as if the noise level were known); measure the effect on clean images; repeat every corruption with 3 noise seeds; compare methods with a paired image bootstrap (Holm-corrected), McNemar's test and DeLong's test. The test split is used only for the final evaluation.

---

## Results

Blind-tuned filters on the test split: mean accuracy (%) over speckle severities 1–5 and three noise seeds. 95% confidence intervals, paired tests and all figures are in the notebook and in [`results/analysis/`](results/analysis/).

| Dataset | Clean, no filter | Speckle, no filter | Median | NL-means (γ = 0) | Bayesian NL-means (γ = 0.5) | γ = 1 (ablation) |
|---|---|---|---|---|---|---|
| BreastMNIST (ultrasound) | 89.7 | 81.8 | 73.9 | **87.6** | 85.8 | 87.1 |
| OCTMNIST (OCT) | 95.6 | 54.6 | 62.4 | **71.9** | 71.5 | 67.3 |
| PneumoniaMNIST (X-ray, control) | 97.9 | 66.8 | **95.0** | 92.8 | 92.7 | 92.8 |

* **Filtering recovers accuracy.** The best blind filter gains 17.3 points on OCTMNIST and 28.2 on PneumoniaMNIST, both significant after Holm correction. On BreastMNIST, NL-means gains 5.8 points, which is not significant after correction, while its AUC gain of 13.5 points is.
* **H1 is not supported.** NL-means beats the median filter on ultrasound and OCT, but Bayesian NL-means (γ = 0.5) is never more accurate than standard NL-means, and the median filter is best on X-ray.
* **H2 is not supported.** The matched γ = 1 is never the best setting and is 4.5 points worse than γ = 0 on OCTMNIST.
* **H3 is supported on OCTMNIST.** The rank correlation between PSNR and accuracy across filter settings falls from 0.84 at severity 1 to −0.27 at severity 5, and the classifier prefers lighter smoothing than the setting with the best PSNR.
* **Filtering clean images costs accuracy** (2.7 to 7.7 points), so the filter should run only when speckle is present.

![Accuracy vs. speckle severity](results/analysis/fig1_acc_vs_severity.png)

---

## Quick start (Google Colab, GPU runtime)

1. Open the notebook in Colab: [colab.research.google.com/github/BrokenEarthDev/MedViTV2-Despeckle/…/MedViTV2_Despeckling.ipynb](https://colab.research.google.com/github/BrokenEarthDev/MedViTV2-Despeckle/blob/main/notebooks/MedViTV2_Despeckling.ipynb).
2. *Runtime → Change runtime type → T4 GPU*, then *Run all*. The first code cells clone this repository and install the dependencies.
3. Results are written to Google Drive (optional), so a disconnected session resumes where it stopped.

Run time on a Colab T4 with the settings in `configs/default.yaml`: about 2 hours for tuning, test evaluation, analysis and Grad-CAM, plus about 30 minutes for the first download of OCTMNIST at 224×224 (a multi-GB file). Every step resumes from saved predictions.

## Local install

```bash
pip install -r requirements-despeckle.txt
pip install --no-deps medmnistc==0.1.0      # its metadata pins old scikit-image/medmnist versions
python -m pytest -q tests                    # 31 tests, ~10 s on CPU
```

## Running the experiments

All settings live in [`configs/default.yaml`](configs/default.yaml). Every script accepts `--config`, `--datasets`, `--results-dir` and `--impl`.

| Step | Command | Output |
|---|---|---|
| 0. Reproduce the baseline | `python scripts/00_smoke_test.py` | `results/smoke_test.csv` (accuracy vs. README, clean balanced error vs. the authors' MedMNIST-C JSON) |
| 1. Tune on validation | `python scripts/01_tune.py` | `results/summary_val.csv`, `results/selection.json` |
| 2. Evaluate on test | `python scripts/02_evaluate.py` | `results/summary_test.csv`, `results/preds/…` |
| 3. Analyse | `python scripts/03_analyze.py` | `results/analysis/table*.{md,csv}`, `fig*.png`, `key_numbers.md` |
| 4. Grad-CAM | `python scripts/04_gradcam.py` | `results/analysis/fig6_gradcam_*.png` |
| 5. Check the filter | `python scripts/05_validate_filter.py skimage` (and `export` / `compare` for MATLAB) | `results/validate_*.csv` |

`--synthetic` runs any step on fake data with an untrained tiny CNN (no downloads, CPU-friendly) to test the pipeline.

---

## Which model code? (read this before step 0)

The released MedViTV2 checkpoints (August 2025) were trained with the **original** `MedViT.py` (commit `8773791`), whose LFP blocks use NATTEN 0.17 neighborhood attention **with relative positional bias** and pass features to attention with `x.reshape(b, h, w, c)`. The repository's **current** `MedViT.py` (commit `8891a5c`, Oct 2026) targets NATTEN ≥ 0.20, which has no positional bias, and uses `permute`. Loading the released weights into the current code silently drops the `attn.rpb` tensors and changes what the attention computes.

`model.impl` in the config selects the code path:

* **`legacy-torch` (default):** `despeckle/legacy_attention.py` re-implements NATTEN 0.17's 2D neighborhood attention (with positional bias) in plain PyTorch and restores the original LFP forward pass. Runs the released weights as trained on any PyTorch install; NATTEN is not needed. Unit-tested against a loop transcription of NATTEN's kernels and against NATTEN 0.21; the smoke test checks the published accuracy end to end.
* `legacy-natten`: the original file with NATTEN 0.17 (`git show 8773791:MedViT.py > MedViT_legacy.py`, then torch 2.5 + `natten==0.17.3` wheels from shi-labs.com).
* `current`: the repository's current file with NATTEN ≥ 0.20 (expect lower accuracy with the released weights; the loader reports the dropped keys).

---

## Method details

**Filter** ([`despeckle/nlm.py`](despeckle/nlm.py)). Noise model u = v + v^γ η. Pearson distance between the block around x_i and a candidate block B_j (paper, Eq. 11): d_P = Σ_p (u_p(B_i) − u_p(B_j))² / u_p(B_j)^{2γ}; weights w = exp(−d_P/h²)/Z. γ = 0 gives standard blockwise NL-means, so the baseline and the speckle-aware filter share one implementation and differ only in the noise model.

| Setting | Value | Source |
|---|---|---|
| Search window | 11×11 (M = 5) | paper, phantom experiments |
| Block | 5×5 (α = 2) | paper, phantom experiments |
| Block preselection | μ1 = 0.6 on block means | paper, real-data value |
| Aggregation | blockwise, step n = 1 (every pixel is a block centre; overlapping estimates averaged) | paper uses n = 2 only as a speed-up |
| Self weight | max of the other weights | standard NL-means convention |
| Intensity scale | 0–255; (u + 1)^{2γ} in the denominator | paper / MATLAB package |
| h | h = β · h_ref(γ), h_ref = √(2P σ²v^{2−2γ}) with v = 100, σ = 0.2; β ∈ {0.25, 0.5, 0.75, 1, 1.5, 2, 4} | puts one grid on every γ; h_ref(0.5) = 14.1 lies in the paper's range (12–16) |

The GPU version loops over the (2M+1)² offsets, computes every block distance with a box filter, and aggregates the overlapping block estimates in a second pass. `tests/test_nlm.py::test_matches_loop_reference` checks it against a pixel-by-pixel loop transcription of the paper's equations (blockwise and pixelwise, γ ∈ {0, 0.5, 1}, with and without preselection).

**Corruption** ([`despeckle/corruption.py`](despeckle/corruption.py)). We call the official `medmnistc` speckle corruptor and follow its recipe (grey → RGB → corrupt → grey), seeding each image from (dataset, split, index, severity, repeat). MedMNIST-C speckle is u = clip(v + v·n) per RGB channel, so after conversion to grey it is still multiplicative (γ = 1) with std ≈ 0.668c.

**Statistics** ([`despeckle/analysis.py`](despeckle/analysis.py), [`despeckle/metrics.py`](despeckle/metrics.py)). Images are the bootstrap unit (all severities and noise seeds of an image are resampled together). Paired differences use the same resampled images for both methods; p-values are Holm-corrected within each dataset. McNemar (accuracy) and DeLong (AUC, binary tasks) are reported per (severity, seed) as the median p-value and the number of significant conditions.

## Validating against the authors' MATLAB package

```bash
python scripts/05_validate_filter.py export --n 5 --severity 3      # writes PNGs to results/matlab_validation/input/
# In MATLAB: run SpeckleRemoval.m (OBNLMpackage.zip from Coupé's website) on each *_s3.png and save each output
# in results/matlab_validation/matlab_out with the suffix _matlab.png, using the same parameters as below.
python scripts/05_validate_filter.py compare --matlab-dir results/matlab_validation/matlab_out --gamma 0.5 --h 14.1 --search-radius 5 --patch-radius 2
```
The authors note that the MATLAB version differs from the C++ code used in the paper, so expect close agreement rather than identical pixels.

## Data and privacy

MedMNIST+ images are downloaded at run time into `data/` (git-ignored); no images are committed except figures generated from public MedMNIST test images. MedMNIST is released under CC BY 4.0 (check each source dataset's licence at medmnist.com before publishing figures).

## Repository layout

```
despeckle/            nlm.py (Bayesian NL-means), filters.py, corruption.py, data.py,
                      legacy_attention.py, model.py, metrics.py, runner.py, analysis.py
scripts/              00_smoke_test … 05_validate_filter
tests/                unit tests (filter vs. loop reference, NATTEN equivalence, corruption recipe, statistics)
configs/default.yaml  every experimental setting
notebooks/            Colab notebook (main deliverable)
results/              outputs: analysis/ holds the reported tables and figures (predictions are git-ignored)
```

## References

1. P. Coupé, P. Hellier, C. Kervrann, C. Barillot, "Nonlocal means-based speckle filtering for ultrasound images," *IEEE Trans. Image Processing*, 18(10):2221–2229, 2009.
2. O. N. Manzari et al., "Medical image classification with KAN-integrated transformers and dilated neighborhood attention," *Applied Soft Computing*, 2025.
3. A. Buades, B. Coll, J.-M. Morel, "A non-local algorithm for image denoising," CVPR, 2005.
4. F. Di Salvo, S. Doerrich, C. Ledig, "MedMNIST-C: Comprehensive benchmark and improved classifier robustness by simulating realistic image corruptions," arXiv:2406.17536, 2024.
5. J. Yang et al., "MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification," *Scientific Data*, 2023.
6. E. R. DeLong, D. M. DeLong, D. L. Clarke-Pearson, "Comparing the areas under two or more correlated ROC curves," *Biometrics*, 1988; X. Sun, W. Xu, "Fast implementation of DeLong's algorithm," *IEEE Signal Processing Letters*, 2014.
7. W. Al-Dhabyani et al., "Dataset of breast ultrasound images," *Data in Brief*, 2020.

| dataset | filter | config | clean acc, no filter | clean acc, filtered | Δacc (pp) [95% CI] | p_boot | McNemar p | PSNR vs original (dB) |
|---|---|---|---|---|---|---|---|---|
| breastmnist | Median | median_k3 | 89.7 | 82.1 | -7.7 [-12.8, -2.6] | 0.004 | 0.00754 | 34.97 |
| breastmnist | NL-means (γ=0) | nlm_g0_b0.5 | 89.7 | 85.3 | -4.5 [-10.3, 1.3] | 0.132 | 0.167 | 32.44 |
| breastmnist | Bayesian NLM (γ=0.5) | nlm_g0.5_b0.5 | 89.7 | 85.3 | -4.5 [-9.6, 0.6] | 0.105 | 0.143 | 32.36 |
| breastmnist | Bayesian NLM (γ=1) | nlm_g1_b0.25 | 89.7 | 91.0 | 1.3 [-3.2, 5.8] | 0.697 | 0.791 | 36.88 |
| octmnist | Median | median_k3 | 95.6 | 76.4 | -19.2 [-21.9, -16.6] | 0.0005 | 5.68e-50 | 31.94 |
| octmnist | NL-means (γ=0) | nlm_g0_b0.25 | 95.6 | 87.9 | -7.7 [-9.5, -5.9] | 0.0005 | 5.08e-19 | 33.36 |
| octmnist | Bayesian NLM (γ=0.5) | nlm_g0.5_b0.25 | 95.6 | 89.3 | -6.3 [-8.0, -4.7] | 0.0005 | 9.69e-14 | 36.05 |
| octmnist | Bayesian NLM (γ=1) | nlm_g1_b0.25 | 95.6 | 87.8 | -7.8 [-9.8, -5.9] | 0.0005 | 3.64e-17 | 36.35 |
| pneumoniamnist | Median | median_k7 | 97.9 | 95.2 | -2.7 [-4.0, -1.6] | 0.0005 | 1.53e-05 | 35.01 |
| pneumoniamnist | NL-means (γ=0) | nlm_g0_b1.5 | 97.9 | 93.1 | -4.8 [-6.4, -3.2] | 0.0005 | 1.86e-09 | 31.85 |
| pneumoniamnist | Bayesian NLM (γ=0.5) | nlm_g0.5_b1.5 | 97.9 | 92.8 | -5.1 [-6.9, -3.5] | 0.0005 | 4.66e-10 | 31.60 |
| pneumoniamnist | Bayesian NLM (γ=1) | nlm_g1_b1.5 | 97.9 | 92.8 | -5.1 [-6.9, -3.5] | 0.0005 | 4.66e-10 | 31.32 |

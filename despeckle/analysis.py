"""Filter selection on validation data and the statistical analysis of test results."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import metrics as M
from .runner import load_pred

# ----------------------------------------------------------------------------- selection


def _strength(params_json: str) -> float:
    p = json.loads(params_json)
    if p["kind"] == "median":
        return float(p["k"])
    if p["kind"] == "nlm":
        return float(p["beta"])
    return 0.0


def _pick(sub: pd.DataFrame, objective: str) -> str:
    g = sub.groupby(["key", "params"], as_index=False)[[objective, "auc"]].mean()
    g["strength"] = g["params"].map(_strength)
    g = g.sort_values([objective, "auc", "strength"], ascending=[False, False, True])
    return str(g.iloc[0]["key"])


def select_filters(val: pd.DataFrame, severities: list[int], objective: str = "acc") -> dict:
    """For every dataset and filter family, pick the configuration with the best
    validation ``objective`` (ties: higher AUC, then the weaker filter).

    blind  = one setting for all severities (mean over severities 1..5 and noise seeds);
             this is the honest setting, because the noise level of a new image is unknown.
    oracle = a separate setting per severity, as if the noise level were known.
    """
    out: dict = {}
    noisy = val[val["severity"].isin(severities)]
    for ds, dsub in noisy.groupby("dataset"):
        out[ds] = {}
        for fam, fsub in dsub.groupby("family"):
            if fam == "none":
                continue
            out[ds][fam] = {
                "blind": _pick(fsub, objective),
                "oracle": {str(s): _pick(fsub[fsub["severity"] == s], objective) for s in severities},
            }
    return out


def evaluation_plan(selection: dict, dataset: str, severities: list[int]) -> dict[int, list[str]]:
    """Keys to run on the test split: 'none' and every blind filter at every severity
    (including clean, 0), and each oracle filter only at its own severity."""
    fams = selection[dataset]
    plan: dict[int, set] = {0: {"none"} | {f["blind"] for f in fams.values()}}
    for s in severities:
        plan[s] = set(plan[0]) | {f["oracle"][str(s)] for f in fams.values()}
    return {s: sorted(v) for s, v in plan.items()}


def key_for(selection: dict, dataset: str, family: str, regime: str, severity: int) -> str:
    if family == "none":
        return "none"
    entry = selection[dataset][family]
    return entry["blind"] if regime == "blind" or severity == 0 else entry["oracle"][str(severity)]


# ----------------------------------------------------------------------------- loading test predictions


class Conditions:
    """Per-image test predictions for one dataset, stacked over noise seeds."""

    def __init__(self, results_dir: str, dataset: str, seeds: list[int], split: str = "test"):
        self.results_dir, self.dataset, self.seeds, self.split = results_dir, dataset, seeds, split
        self._cache: dict = {}

    def get(self, key: str, severity: int) -> dict:
        """dict(prob (R,N,C), label (N,), correct (R,N), psnr (R,N), ssim (R,N))."""
        ck = (key, severity)
        if ck not in self._cache:
            seeds = self.seeds if severity > 0 else self.seeds[:1]
            preds = [load_pred(self.results_dir, self.dataset, self.split, key, severity, r) for r in seeds]
            prob = np.stack([p["prob"] for p in preds])
            label = preds[0]["label"]
            self._cache[ck] = dict(prob=prob, label=label, correct=prob.argmax(-1) == label[None],
                                   psnr=np.stack([p["psnr"] for p in preds]),
                                   ssim=np.stack([p["ssim"] for p in preds]))
        return self._cache[ck]


def _mean_auc(c: dict, idx=None) -> float:
    y = c["label"] if idx is None else c["label"][idx]
    vals = [M.fast_auc(y, p if idx is None else p[idx]) for p in c["prob"]]
    return float(np.nanmean(vals))


def _acc(c: dict, idx=None) -> float:
    corr = c["correct"] if idx is None else c["correct"][:, idx]
    return float(corr.mean())


def metric_with_ci(conds: list[dict], metric: str, n_boot: int, seed: int = 0):
    """Metric averaged over a list of conditions (severities) and their seeds, with a
    95% CI from a bootstrap over images (all conditions share the same images)."""
    fn = _acc if metric == "acc" else _mean_auc
    point = float(np.mean([fn(c) for c in conds]))
    n = len(conds[0]["label"])
    boots = M.cluster_bootstrap(lambda idx: np.mean([fn(c, idx) for c in conds]), n, n_boot, seed)
    lo, hi = M.ci95(boots)
    return point, lo, hi, boots


def paired_difference(conds_a: list[dict], conds_b: list[dict], metric: str, n_boot: int, seed: int = 0):
    """Difference b - a (averaged over severities and seeds) with a paired image bootstrap."""
    fn = _acc if metric == "acc" else _mean_auc
    point = float(np.mean([fn(c) for c in conds_b]) - np.mean([fn(c) for c in conds_a]))
    n = len(conds_a[0]["label"])
    boots = M.cluster_bootstrap(
        lambda idx: np.mean([fn(c, idx) for c in conds_b]) - np.mean([fn(c, idx) for c in conds_a]),
        n, n_boot, seed)
    lo, hi = M.ci95(boots)
    return point, lo, hi, M.bootstrap_p(boots)


def classical_tests(conds_a: list[dict], conds_b: list[dict]) -> dict:
    """McNemar (accuracy) and DeLong (AUC, binary tasks only) for every (severity, seed);
    summarised as the median p-value and the number of significant conditions."""
    mc, dl = [], []
    for ca, cb in zip(conds_a, conds_b):
        for r in range(ca["prob"].shape[0]):
            mc.append(M.mcnemar_exact(ca["correct"][r], cb["correct"][r]))
            if ca["prob"].shape[-1] == 2:
                dl.append(M.delong_test(ca["label"], ca["prob"][r][:, 1], cb["prob"][r][:, 1])[2])
    out = {"mcnemar_median_p": float(np.median(mc)), "mcnemar_sig": f"{sum(p < 0.05 for p in mc)}/{len(mc)}"}
    if dl:
        out.update({"delong_median_p": float(np.median(dl)), "delong_sig": f"{sum(p < 0.05 for p in dl)}/{len(dl)}"})
    return out


def fmt_ci(point: float, lo: float, hi: float, scale: float = 100.0, nd: int = 1) -> str:
    return f"{point*scale:.{nd}f} [{lo*scale:.{nd}f}, {hi*scale:.{nd}f}]"


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_table(df: pd.DataFrame, out_dir: str, name: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    with open(os.path.join(out_dir, f"{name}.md"), "w") as f:
        f.write(to_markdown(df) + "\n")

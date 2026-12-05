"""Step 3 - tables, statistics and figures for the Colab notebook.

Outputs go to results/analysis/:
  table1_blind.*        accuracy / AUC / PSNR / SSIM per filter family, blind tuning (headline)
  table2_oracle.*       same with per-severity (oracle) tuning
  table3_paired.*       paired comparisons: bootstrap CI + Holm, McNemar, DeLong
  table4_clean_cost.*   effect of each filter on clean images (BreastMNIST: real scanner speckle)
  table5_gamma.*        gamma ablation and the validation-chosen h per severity
  table6_quality_vs_acc.*  H3: does image quality track classification accuracy? (validation grid)
  fig1_acc_vs_severity.png, fig2_quality_vs_acc.png, fig3_gamma_ablation.png,
  fig4_examples.png, fig5_h_sweep.png, key_numbers.md
"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from _common import get_data, parser, setup  # noqa: E402
from despeckle import metrics as M  # noqa: E402
from despeckle.analysis import (Conditions, classical_tests, fmt_ci, key_for, metric_with_ci,  # noqa: E402
                                paired_difference, write_table)
from despeckle.corruption import corrupt_images  # noqa: E402
from despeckle.filters import FilterSpec, apply_filter  # noqa: E402
from despeckle.runner import load_json, read_summary  # noqa: E402

LABELS = {"none": "No filter", "median": "Median", "nlm_g0": "NL-means (γ=0)",
          "nlm_g0.5": "Bayesian NLM (γ=0.5)", "nlm_g1": "Bayesian NLM (γ=1)"}
COLORS = {"none": "#555555", "median": "#c9a227", "nlm_g0": "#3b75af", "nlm_g0.5": "#c0392b", "nlm_g1": "#7d3c98"}


def lab(f):
    return LABELS.get(f, f)


def beta_of(key):
    return float(key.split("_b")[1]) if key.startswith("nlm") else np.nan


def main():
    args = parser(__doc__).parse_args()
    cfg = setup(args)
    R = cfg["results_dir"]
    out = os.path.join(R, "analysis")
    os.makedirs(out, exist_ok=True)
    sel = load_json(os.path.join(R, "selection.json"))
    sev = cfg["corruption"]["severities"]
    seeds = cfg["corruption"]["test_seeds"]
    nb = cfg["analysis"]["n_boot"]
    ladder = cfg["analysis"]["ladder"]
    ablation = cfg["analysis"]["ablation"]
    test_sum = read_summary(R, "test")
    datasets = [d for d in cfg["datasets"] if d in sel]
    fams_all = ["none"] + [f for f in ["median", "nlm_g0", "nlm_g0.5", "nlm_g1"]
                           if all(f in sel[d] for d in datasets)]
    conds = {d: Conditions(R, d, seeds) for d in datasets}
    key_numbers = []

    # ------------------------------------------------------------------ tables 1-2
    curves = {}
    for regime, name in (("blind", "table1_blind"), ("oracle", "table2_oracle")):
        rows = []
        for d in datasets:
            for f in fams_all:
                cs = [conds[d].get(key_for(sel, d, f, regime, s), s) for s in sev]
                clean = conds[d].get(key_for(sel, d, f, "blind", 0), 0)
                acc = metric_with_ci(cs, "acc", nb)
                auc = metric_with_ci(cs, "auc", nb)
                keys = sorted({key_for(sel, d, f, regime, s) for s in sev})
                ms = test_sum[(test_sum.dataset == d) & test_sum.key.isin(keys) & (test_sum.severity > 0)]
                row = {"dataset": d, "filter": lab(f), "clean acc": f"{100 * clean['correct'].mean():.1f}"}
                per_sev = []
                for s, c in zip(sev, cs):
                    a = metric_with_ci([c], "acc", nb)
                    per_sev.append(a[:3])
                    row[f"s{s} acc"] = f"{100 * a[0]:.1f}"
                row.update({"mean acc [95% CI]": fmt_ci(*acc[:3]), "mean AUC [95% CI]": fmt_ci(*auc[:3]),
                            "PSNR (dB)": f"{np.mean([c['psnr'].mean() for c in cs]):.2f}",
                            "SSIM": f"{np.mean([c['ssim'].mean() for c in cs]):.3f}",
                            "ms/img": f"{ms['filter_ms_per_img'].mean():.2f}" if len(ms) else "",
                            "config": ", ".join(keys)})
                rows.append(row)
                curves[(regime, d, f)] = (np.array(per_sev), 100 * clean["correct"].mean())
                if regime == "blind":
                    key_numbers.append(f"{d} | {lab(f)} | mean acc s1-5 {fmt_ci(*acc[:3])} | "
                                       f"mean AUC {fmt_ci(*auc[:3])} | clean acc {row['clean acc']}")
        write_table(pd.DataFrame(rows), out, name)

    # ------------------------------------------------------------------ table 3: paired comparisons
    pairs = [(ladder[i], ladder[i + 1]) for i in range(len(ladder) - 1)]
    pairs += [("none", f) for f in fams_all if f != "none"]
    pairs += [(ablation[i], ablation[j]) for i in range(len(ablation)) for j in range(i + 1, len(ablation))]
    pairs = [p for i, p in enumerate(pairs) if p not in pairs[:i] and p[0] in fams_all and p[1] in fams_all]
    rows = []
    for d in datasets:
        drows = []
        for a, b in pairs:
            ca = [conds[d].get(key_for(sel, d, a, "blind", s), s) for s in sev]
            cb = [conds[d].get(key_for(sel, d, b, "blind", s), s) for s in sev]
            da = paired_difference(ca, cb, "acc", nb)
            du = paired_difference(ca, cb, "auc", nb)
            row = {"dataset": d, "comparison": f"{lab(b)} vs {lab(a)}",
                   "Δacc (pp) [95% CI]": fmt_ci(*da[:3]), "p_boot": da[3],
                   "ΔAUC (pp) [95% CI]": fmt_ci(*du[:3]), "p_boot AUC": du[3]}
            row.update(classical_tests(ca, cb))
            drows.append(row)
        adj = M.holm([r["p_boot"] for r in drows])
        adj_u = M.holm([r["p_boot AUC"] for r in drows])
        for r, p1, p2 in zip(drows, adj, adj_u):
            r["p_holm"], r["p_holm AUC"] = p1, p2
        rows += drows
    t3 = pd.DataFrame(rows)
    for c in t3.columns:
        if c.startswith("p_") or c.endswith("_p"):
            t3[c] = t3[c].map(lambda v: f"{v:.3g}" if isinstance(v, float) else v)
    write_table(t3, out, "table3_paired")

    # ------------------------------------------------------------------ table 4: clean images
    rows = []
    for d in datasets:
        c0 = [conds[d].get("none", 0)]
        for f in fams_all[1:]:
            cf = [conds[d].get(key_for(sel, d, f, "blind", 0), 0)]
            da = paired_difference(c0, cf, "acc", nb)
            rows.append({"dataset": d, "filter": lab(f), "config": key_for(sel, d, f, "blind", 0),
                         "clean acc, no filter": f"{100 * c0[0]['correct'].mean():.1f}",
                         "clean acc, filtered": f"{100 * cf[0]['correct'].mean():.1f}",
                         "Δacc (pp) [95% CI]": fmt_ci(*da[:3]), "p_boot": f"{da[3]:.3g}",
                         "McNemar p": f"{M.mcnemar_exact(c0[0]['correct'][0], cf[0]['correct'][0]):.3g}",
                         "PSNR vs original (dB)": f"{cf[0]['psnr'].mean():.2f}"})
    write_table(pd.DataFrame(rows), out, "table4_clean_cost")

    # ------------------------------------------------------------------ table 5: gamma ablation
    rows = []
    for d in datasets:
        for f in [x for x in ablation if x in fams_all]:
            r = {"dataset": d, "filter": lab(f), "blind β": beta_of(sel[d][f]["blind"])}
            for s in sev:
                r[f"oracle β s{s}"] = beta_of(sel[d][f]["oracle"][str(s)])
            per, _ = curves[("blind", d, f)]
            r["mean acc (blind)"] = f"{100 * per[:, 0].mean():.1f}"
            rows.append(r)
    write_table(pd.DataFrame(rows), out, "table5_gamma")

    # ------------------------------------------------------------------ table 6: H3 on the validation grid
    val = read_summary(R, "val")
    val = val[(val.severity > 0) & val.dataset.isin(datasets)]
    g = val.groupby(["dataset", "severity", "key", "family"], as_index=False)[["acc", "psnr", "ssim"]].mean()
    rows = []
    for d in datasets:
        for s in sev:
            sub = g[(g.dataset == d) & (g.severity == s)]
            rho_p = stats.spearmanr(sub.psnr, sub.acc).statistic
            rho_s = stats.spearmanr(sub.ssim, sub.acc).statistic
            r = {"dataset": d, "severity": s, "Spearman ρ(PSNR, acc)": f"{rho_p:.2f}",
                 "Spearman ρ(SSIM, acc)": f"{rho_s:.2f}", "n configs": len(sub)}
            for f in ["nlm_g0", "nlm_g0.5", "nlm_g1"]:
                fs = sub[sub.family == f]
                if len(fs):
                    r[f"{f}: β best PSNR / best acc"] = (f"{beta_of(fs.loc[fs.psnr.idxmax(), 'key']):g} / "
                                                        f"{beta_of(fs.loc[fs.acc.idxmax(), 'key']):g}")
            rows.append(r)
    write_table(pd.DataFrame(rows), out, "table6_quality_vs_acc")

    # ------------------------------------------------------------------ figures
    nd = len(datasets)
    fig, axes = plt.subplots(1, nd, figsize=(4.6 * nd, 3.8), squeeze=False)
    for ax, d in zip(axes[0], datasets):
        for f in fams_all:
            per, clean = curves[("blind", d, f)]
            xs = [0] + sev
            ys = [clean] + list(100 * per[:, 0])
            ax.plot(xs, ys, "-o", ms=3.5, color=COLORS.get(f), label=lab(f))
            ax.fill_between(sev, 100 * per[:, 1], 100 * per[:, 2], color=COLORS.get(f), alpha=0.12)
        ax.set_title(d)
        ax.set_xticks([0] + sev)
        ax.set_xlabel("speckle severity (0 = clean)")
        ax.set_ylabel("test accuracy (%)")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Accuracy under speckle, blind-tuned filters (95% CI over images)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_acc_vs_severity.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, nd, figsize=(4.6 * nd, 3.8), squeeze=False)
    for ax, d in zip(axes[0], datasets):
        sub = g[g.dataset == d]
        sc = ax.scatter(sub.psnr, 100 * sub.acc, c=sub.severity, cmap="viridis", s=14)
        ax.set_title(d)
        ax.set_xlabel("PSNR vs clean (dB)")
        ax.set_ylabel("validation accuracy (%)")
        ax.grid(alpha=0.3)
    fig.colorbar(sc, ax=axes[0].tolist(), label="severity")
    fig.suptitle("Image quality vs. classification accuracy (all validation configurations)")
    fig.savefig(os.path.join(out, "fig2_quality_vs_acc.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, nd, figsize=(4.6 * nd, 3.8), squeeze=False)
    for ax, d in zip(axes[0], datasets):
        for f in ["none"] + [x for x in ablation if x in fams_all]:
            per, clean = curves[("blind", d, f)]
            ax.plot([0] + sev, [clean] + list(100 * per[:, 0]), "-o", ms=3.5, color=COLORS.get(f), label=lab(f))
        ax.set_title(d)
        ax.set_xticks([0] + sev)
        ax.set_xlabel("speckle severity (0 = clean)")
        ax.set_ylabel("test accuracy (%)")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("γ ablation (blind tuning)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_gamma_ablation.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, nd, figsize=(4.6 * nd, 3.8), squeeze=False)
    s_mid = cfg["analysis"]["example_severity"]
    for ax, d in zip(axes[0], datasets):
        sub = g[(g.dataset == d) & (g.severity == s_mid)]
        base = sub[sub.key == "none"].acc.mean()
        for f in ["nlm_g0", "nlm_g0.5", "nlm_g1"]:
            fs = sub[sub.family == f].assign(beta=lambda t: t.key.map(beta_of)).sort_values("beta")
            ax.plot(fs.beta, 100 * fs.acc, "-o", ms=3.5, color=COLORS[f], label=lab(f))
        ax.axhline(100 * base, color="#555555", ls="--", label="No filter")
        ax.set_xscale("log")
        ax.set_title(f"{d}, severity {s_mid}")
        ax.set_xlabel("β  (h = β·h_ref(γ))")
        ax.set_ylabel("validation accuracy (%)")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig5_h_sweep.png"), dpi=160)
    plt.close(fig)

    # Example images (one per dataset): clean, noisy, and each blind-tuned filter.
    cols = ["clean", "noisy"] + fams_all[1:]
    fig, axes = plt.subplots(nd, len(cols), figsize=(2.2 * len(cols), 2.9 * nd), squeeze=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for i, d in enumerate(datasets):
        imgs, labels, _ = get_data(cfg, d, "test", args.synthetic)
        clean = imgs[:1]
        noisy = corrupt_images(clean, d, "test", np.array([0]), s_mid, 0)
        ref = torch.from_numpy(clean).float()[:, None]
        x = torch.from_numpy(noisy).float()[:, None].to(dev)
        panels = {"clean": clean[0].astype(float), "noisy": noisy[0].astype(float)}
        for f in fams_all[1:]:
            spec = FilterSpec.from_key(key_for(sel, d, f, "blind", s_mid), cfg["filters"]["nlm"])
            panels[f] = apply_filter(spec, x, cfg["filters"]["nlm"]).clamp(0, 255)[0, 0].cpu().numpy()
        for j, c in enumerate(cols):
            ax = axes[i][j]
            ax.imshow(panels[c], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            title = lab(c) if c not in ("clean", "noisy") else c
            if c != "clean":
                pv = float(M.psnr(torch.tensor(panels[c])[None, None], ref))
                title += f"\n{pv:.1f} dB"
            ax.set_title(title, fontsize=8)
        axes[i][0].set_ylabel(d, fontsize=9)
    fig.suptitle(f"Test image 0, speckle severity {s_mid}, blind-tuned filters")
    fig.tight_layout(h_pad=1.5)
    fig.savefig(os.path.join(out, "fig4_examples.png"), dpi=160)
    plt.close(fig)

    with open(os.path.join(out, "key_numbers.md"), "w") as fh:
        fh.write("# Key numbers (blind tuning, test set, mean over severities 1-5 and noise seeds)\n\n")
        fh.write("\n".join(f"- {k}" for k in key_numbers) + "\n")
    with open(os.path.join(out, "selection_used.json"), "w") as fh:
        json.dump(sel, fh, indent=2)
    print(f"analysis written to {out}")


if __name__ == "__main__":
    main()

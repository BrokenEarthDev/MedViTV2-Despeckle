"""Step 1 - tune every filter family on the validation split.

Runs the full grid (no filter; median k; NL-means gamma x beta) on a stratified
validation subset, at clean + severities 1-5, with the validation noise seeds, and
writes results/selection.json with the blind and oracle choices per family.
The test split is never touched here.
"""
import os

from _common import get_data, get_model, parser, setup
from despeckle.analysis import select_filters
from despeckle.data import stratified_subset
from despeckle.filters import tuning_grid
from despeckle.runner import read_summary, run_conditions, save_json


def main():
    args = parser(__doc__).parse_args()
    cfg = setup(args)
    sev = cfg["corruption"]["severities"]
    seeds = cfg["corruption"]["val_seeds"]
    specs = tuning_grid(cfg)
    print(f"{len(specs)} filter configurations x {len(sev)} severities x {len(seeds)} seeds (+ clean)")
    for ds in cfg["datasets"]:
        imgs, labels, _ = get_data(cfg, ds, "val", args.synthetic)
        idx = stratified_subset(labels, cfg["tuning"]["val_max_images"], cfg["tuning"]["subset_seed"])
        print(f"[{ds}] validation subset: {len(idx)} of {len(labels)} images")
        model, _ = get_model(cfg, ds, args.synthetic)
        run_conditions(model=model, imgs=imgs[idx], labels=labels[idx], indices=idx, dataset=ds, split="val",
                       plan={s: specs for s in [0] + sev}, seeds=seeds, nlm_cfg=cfg["filters"]["nlm"],
                       results_dir=cfg["results_dir"], batch_size=cfg["model"]["batch_size"],
                       amp=cfg["model"]["amp"])
    val = read_summary(cfg["results_dir"], "val")
    val = val[val["dataset"].isin(cfg["datasets"])]
    selection = select_filters(val, sev, cfg["tuning"]["objective"])
    path = os.path.join(cfg["results_dir"], "selection.json")
    save_json(selection, path)
    for ds, fams in selection.items():
        print(ds, {f: v["blind"] for f, v in fams.items()})
    print(f"saved {path}")


if __name__ == "__main__":
    main()

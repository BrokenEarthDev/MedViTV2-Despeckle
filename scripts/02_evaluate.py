"""Step 2 - final evaluation on the test split with the filters chosen in step 1.

Runs 'none' and every blind-tuned filter on clean images and at every severity
(every test noise seed in the config), and every oracle-tuned filter at its own severity.
"""
import os

import numpy as np

from _common import get_data, get_model, parser, setup
from despeckle.analysis import evaluation_plan
from despeckle.filters import FilterSpec
from despeckle.runner import load_json, run_conditions


def main():
    args = parser(__doc__).parse_args()
    cfg = setup(args)
    selection = load_json(os.path.join(cfg["results_dir"], "selection.json"))
    sev = cfg["corruption"]["severities"]
    nlm_cfg = cfg["filters"]["nlm"]
    for ds in cfg["datasets"]:
        imgs, labels, _ = get_data(cfg, ds, "test", args.synthetic)
        plan_keys = evaluation_plan(selection, ds, sev)
        plan = {s: [FilterSpec.from_key(k, nlm_cfg) for k in keys] for s, keys in plan_keys.items()}
        print(f"[{ds}] {len(labels)} test images; plan: { {s: len(v) for s, v in plan.items()} }")
        model, _ = get_model(cfg, ds, args.synthetic)
        run_conditions(model=model, imgs=imgs, labels=labels, indices=np.arange(len(labels)), dataset=ds,
                       split="test", plan=plan, seeds=cfg["corruption"]["test_seeds"], nlm_cfg=nlm_cfg,
                       results_dir=cfg["results_dir"], batch_size=cfg["model"]["batch_size"],
                       amp=cfg["model"]["amp"])
    print("done")


if __name__ == "__main__":
    main()

"""Step 0 - reproduce the baseline before changing anything.

Loads each released MedViTV2 checkpoint, classifies the clean MedMNIST+ test set,
and compares with the numbers the authors published:
  * test accuracy from the MedViTV2 README;
  * clean balanced error ("clean_score") from checkpoints/<dataset>_MedViT_small.json,
    the authors' MedMNIST-C results (Di Salvo et al., 2024, BE = 1 - balanced accuracy).
Only the clean balanced error is directly comparable: the per-corruption values in
those JSON files are normalised by AlexNet's errors (MedMNIST-C, Eq. 1).

PASS = accuracy within 1.0 percentage point of the README.
"""
import json
import os

import numpy as np
import pandas as pd
import torch

from _common import REPO, get_data, get_model, parser, setup
from despeckle import metrics as M
from despeckle.model import REPORTED_ACC, predict_proba
from despeckle.runner import get_device


def main():
    p = parser(__doc__)
    p.add_argument("--max-images", type=int, default=None, help="evaluate only the first N test images")
    args = p.parse_args()
    cfg = setup(args)
    device = get_device()
    name = cfg["model"]["name"]
    rows = []
    for ds in cfg["datasets"]:
        imgs, labels, _ = get_data(cfg, ds, "test", args.synthetic)
        if args.max_images:
            imgs, labels = imgs[:args.max_images], labels[:args.max_images]
        model, report = get_model(cfg, ds, args.synthetic)
        model = model.to(device).eval()
        probs = []
        bs = cfg["model"]["batch_size"]
        for s in range(0, len(imgs), bs):
            x = torch.from_numpy(imgs[s:s + bs]).float()[:, None].to(device)
            probs.append(predict_proba(model, x, amp=cfg["model"]["amp"]))
        prob = np.concatenate(probs)
        acc, auc, be = M.accuracy(labels, prob), M.auc(labels, prob), M.balanced_error(labels, prob)
        ref_acc = REPORTED_ACC.get((ds, name))
        ref_be = None
        jpath = os.path.join(REPO, "checkpoints", f"{ds}_{name}.json")
        if os.path.exists(jpath):
            ref_be = json.load(open(jpath))["metrics"]["clean_score"]
        ok = ref_acc is not None and abs(100 * acc - ref_acc) <= 1.0
        rows.append(dict(dataset=ds, model=name, impl=cfg["model"]["impl"], n=len(labels),
                         acc=round(100 * acc, 2), reported_acc=ref_acc, auc=round(100 * auc, 2),
                         bal_err=round(be, 4), reported_clean_bal_err=None if ref_be is None else round(ref_be, 4),
                         missing_keys=len(report["missing"]), unexpected_keys=len(report["unexpected"]),
                         status="PASS" if ok else ("n/a" if ref_acc is None or args.synthetic else "CHECK")))
        print(rows[-1], flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    out = os.path.join(cfg["results_dir"], "smoke_test.csv")
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"saved {out}")
    if (df["status"] == "CHECK").any():
        print("\nSome datasets do not reproduce the README accuracy. See README, 'Which model code?'.")


if __name__ == "__main__":
    main()

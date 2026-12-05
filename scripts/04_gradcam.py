"""Step 4 - Grad-CAM before and after filtering.

For each dataset, picks test images that MedViTV2 misclassifies when speckled but
classifies correctly after the best blind-tuned NL-means filter (falling back to
any images if there are none), and shows Grad-CAM maps for the clean, noisy and
filtered versions. Target layer: the final BatchNorm (model.norm), as in the
MedViTV2 visualisation tutorial.

Check the dataset licence before publishing these figures (MedMNIST is CC BY 4.0;
see medmnist.com for each source dataset).
"""
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pytorch_grad_cam import GradCAM  # noqa: E402
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget  # noqa: E402

from _common import get_data, get_model, parser, setup  # noqa: E402
from despeckle.analysis import Conditions, key_for  # noqa: E402
from despeckle.corruption import corrupt_images  # noqa: E402
from despeckle.filters import FilterSpec, apply_filter  # noqa: E402
from despeckle.model import to_model_input  # noqa: E402
from despeckle.runner import get_device, load_json  # noqa: E402


def main():
    p = parser(__doc__)
    p.add_argument("--n", type=int, default=3, help="images per dataset")
    p.add_argument("--severity", type=int, default=None)
    args = p.parse_args()
    cfg = setup(args)
    R = cfg["results_dir"]
    sel = load_json(os.path.join(R, "selection.json"))
    sev = args.severity or cfg["analysis"]["example_severity"]
    dev = get_device()
    out = os.path.join(R, "analysis")
    os.makedirs(out, exist_ok=True)
    for d in cfg["datasets"]:
        nlm_fams = [f for f in ("nlm_g0.5", "nlm_g1", "nlm_g0") if f in sel[d]]
        conds = Conditions(R, d, cfg["corruption"]["test_seeds"])
        # best NL-means family by blind test accuracy at this severity (for display only)
        fam = max(nlm_fams, key=lambda f: conds.get(key_for(sel, d, f, "blind", sev), sev)["correct"][0].mean())
        key = key_for(sel, d, fam, "blind", sev)
        c_none, c_f = conds.get("none", sev), conds.get(key, sev)
        fixed = np.flatnonzero(~c_none["correct"][0] & c_f["correct"][0])
        pick = list(fixed[:args.n]) or list(range(args.n))
        imgs, labels, _ = get_data(cfg, d, "test", args.synthetic)
        model, _ = get_model(cfg, d, args.synthetic)
        model = model.to(dev).eval()
        cam = GradCAM(model=model, target_layers=[model.norm])
        spec = FilterSpec.from_key(key, cfg["filters"]["nlm"])
        fig, axes = plt.subplots(len(pick), 3, figsize=(7.5, 2.6 * len(pick)), squeeze=False)
        for r, i in enumerate(pick):
            clean = imgs[i:i + 1]
            noisy = corrupt_images(clean, d, "test", np.array([i]), sev, 0)
            x_noisy = torch.from_numpy(noisy).float()[:, None].to(dev)
            versions = {"clean": torch.from_numpy(clean).float()[:, None].to(dev), "noisy": x_noisy,
                        "filtered": apply_filter(spec, x_noisy, cfg["filters"]["nlm"]).clamp(0, 255)}
            for j, (name, x) in enumerate(versions.items()):
                inp = to_model_input(x).contiguous()
                with torch.no_grad():
                    prob = torch.softmax(model(inp), 1)[0]
                pred = int(prob.argmax())
                heat = cam(input_tensor=inp, targets=[ClassifierOutputTarget(pred)])[0]
                ax = axes[r][j]
                ax.imshow(x[0, 0].detach().cpu().numpy(), cmap="gray", vmin=0, vmax=255)
                ax.imshow(heat, cmap="jet", alpha=0.35)
                ax.set_xticks([])
                ax.set_yticks([])
                ok = "✓" if pred == labels[i] else "✗"
                ax.set_title(f"{name}: pred {pred} ({prob[pred]:.2f}) {ok}", fontsize=8)
            axes[r][0].set_ylabel(f"#{i}, label {labels[i]}", fontsize=8)
        fig.suptitle(f"{d}: Grad-CAM, severity {sev}, filter {key}", fontsize=9)
        fig.tight_layout()
        path = os.path.join(out, f"fig6_gradcam_{d}.png")
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(f"saved {path}")


if __name__ == "__main__":
    main()

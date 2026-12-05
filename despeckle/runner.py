"""Experiment loop: corrupt -> filter -> classify -> record.

For each (severity, noise seed) the noisy images are generated once and every
filter configuration is run on the same noisy images, so all comparisons are
paired. Per-image outputs are written to one .npz per condition and the run
resumes where it stopped (useful when a Colab session disconnects).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml

from . import metrics as M
from .corruption import corrupt_images
from .filters import FilterSpec, apply_filter
from .model import predict_proba


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pred_path(results_dir: str, dataset: str, split: str, key: str, severity: int, seed: int) -> str:
    return os.path.join(results_dir, "preds", dataset, split, key, f"s{severity}_r{seed}.npz")


def load_pred(results_dir, dataset, split, key, severity, seed) -> dict:
    with np.load(pred_path(results_dir, dataset, split, key, severity, seed)) as z:
        return {k: z[k] for k in z.files}


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def run_conditions(
    *,
    model,
    imgs: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    dataset: str,
    split: str,
    plan: dict[int, list[FilterSpec]],
    seeds: list[int],
    nlm_cfg: dict,
    results_dir: str,
    batch_size: int = 32,
    amp: bool = True,
    device: torch.device | None = None,
    log_every: int = 1,
) -> pd.DataFrame:
    """Evaluate filter specs on (severity, seed) conditions.

    ``plan`` maps each severity to the filter specs to run at that severity
    (e.g. an oracle-tuned filter only at the severity it was tuned for).
    Severity 0 is the clean set; it has no noise, so only the first seed is used.
    Returns one summary row per (spec, severity, seed) and appends it to
    ``{results_dir}/summary_{split}.csv``.
    """
    device = device or get_device()
    model = model.to(device).eval()
    rows = []
    summary_csv = os.path.join(results_dir, f"summary_{split}.csv")
    clean_t = None
    total = sum((len(seeds) if s > 0 else 1) * len(sp) for s, sp in plan.items())
    done = 0
    t_start = time.time()
    for sev, specs in sorted(plan.items()):
        for seed in (seeds if sev > 0 else seeds[:1]):
            todo = [s for s in specs if not os.path.exists(pred_path(results_dir, dataset, split, s.key, sev, seed))]
            done += len(specs) - len(todo)
            if not todo:
                continue
            noisy = corrupt_images(imgs, dataset, split, indices, sev, seed)
            for spec in todo:
                probs, ps, ss, ftime = [], [], [], 0.0
                for s in range(0, len(noisy), batch_size):
                    x = torch.from_numpy(noisy[s:s + batch_size]).float()[:, None].to(device)
                    ref = torch.from_numpy(imgs[s:s + batch_size]).float()[:, None].to(device)
                    _sync(device)
                    t0 = time.perf_counter()
                    y = apply_filter(spec, x, nlm_cfg).clamp(0, 255)
                    _sync(device)
                    ftime += time.perf_counter() - t0
                    probs.append(predict_proba(model, y, amp=amp))
                    ps.append(M.psnr(y, ref).cpu().numpy())
                    ss.append(M.ssim(y, ref).cpu().numpy())
                prob = np.concatenate(probs)
                psnr_v, ssim_v = np.concatenate(ps), np.concatenate(ss)
                out = pred_path(results_dir, dataset, split, spec.key, sev, seed)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                np.savez_compressed(out, prob=prob.astype(np.float32), label=labels, index=indices,
                                    psnr=psnr_v.astype(np.float32), ssim=ssim_v.astype(np.float32))
                row = dict(dataset=dataset, split=split, key=spec.key, family=spec.family,
                           params=spec.to_json(), severity=sev, seed=seed, n=len(labels),
                           acc=M.accuracy(labels, prob), auc=M.auc(labels, prob),
                           bal_err=M.balanced_error(labels, prob),
                           psnr=float(np.mean(psnr_v)), ssim=float(np.mean(ssim_v)),
                           filter_ms_per_img=1000.0 * ftime / len(labels), device=device.type)
                rows.append(row)
                pd.DataFrame([row]).to_csv(summary_csv, mode="a", index=False,
                                           header=not os.path.exists(summary_csv))
                done += 1
                if log_every and done % log_every == 0:
                    el = time.time() - t_start
                    print(f"[{dataset}/{split}] {done}/{total} {spec.key:>18} s{sev} r{seed} "
                          f"acc={row['acc']:.3f} psnr={row['psnr']:.1f} ({el/60:.1f} min)", flush=True)
    return pd.DataFrame(rows)


def read_summary(results_dir: str, split: str) -> pd.DataFrame:
    """Summary table, de-duplicated (a resumed run may append a condition twice)."""
    path = os.path.join(results_dir, f"summary_{split}.csv")
    df = pd.read_csv(path)
    return df.drop_duplicates(subset=["dataset", "split", "key", "severity", "seed"], keep="last")


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)

"""Shared helpers for the experiment scripts."""
from __future__ import annotations

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from despeckle.data import load_split, n_classes, synthetic_split  # noqa: E402
from despeckle.model import build_model, download_checkpoint, load_checkpoint  # noqa: E402
from despeckle.runner import load_config  # noqa: E402


def parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default=os.path.join(REPO, "configs", "default.yaml"))
    p.add_argument("--datasets", nargs="*", default=None, help="override the dataset list")
    p.add_argument("--results-dir", default=None, help="override results_dir (e.g. a Google Drive folder)")
    p.add_argument("--impl", default=None, help="override model.impl")
    p.add_argument("--synthetic", action="store_true",
                   help="pipeline test: fake data + untrained tiny CNN (no downloads, CPU-friendly)")
    return p


def setup(args) -> dict:
    cfg = load_config(args.config)
    if args.datasets:
        cfg["datasets"] = args.datasets
    if args.results_dir:
        cfg["results_dir"] = args.results_dir
    if args.impl:
        cfg["model"]["impl"] = args.impl
    if args.synthetic:
        cfg["model"]["impl"] = "dummy"
        cfg["results_dir"] = cfg["results_dir"].rstrip("/") + "_synthetic"
    for key in ("data_root", "checkpoint_dir", "results_dir"):
        if not os.path.isabs(cfg[key]):
            cfg[key] = os.path.normpath(os.path.join(REPO, cfg[key]))
    os.makedirs(cfg["results_dir"], exist_ok=True)
    return cfg


def get_data(cfg: dict, dataset: str, split: str, synthetic: bool):
    if synthetic:
        n = {"val": 24, "test": 32}.get(split, 32)
        imgs, labels, task = synthetic_split(n=n, n_cls=2, size=224, seed=hash(split) % 1000)
        return imgs, labels, task
    return load_split(dataset, split, cfg["data_root"])


def get_model(cfg: dict, dataset: str, synthetic: bool):
    name, impl = cfg["model"]["name"], cfg["model"]["impl"]
    if synthetic:
        import torch
        torch.manual_seed(0)
        return build_model(name, 2, impl="dummy"), {"missing": [], "unexpected": []}
    model = build_model(name, n_classes(dataset), impl=impl)
    path = download_checkpoint(cfg["checkpoint_dir"], dataset, name)
    report = load_checkpoint(model, path, strict_missing=(impl != "current"))
    return model, report

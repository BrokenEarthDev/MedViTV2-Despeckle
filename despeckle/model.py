"""Build MedViTV2, load the released checkpoints, and classify image batches."""
from __future__ import annotations

import importlib
import os
import sys

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Released per-dataset checkpoints (Google Drive file ids from the MedViTV2 README).
CHECKPOINT_IDS = {
    ("breastmnist", "MedViT_small"): "1VL8-ZJ1KhCZY0CELyfaP6gHZCfqRRhkf",
    ("octmnist", "MedViT_small"): "1LyDzhY3dyutYp-Z1-uxCTpKEHwHTDPQ1",
    ("pneumoniamnist", "MedViT_small"): "1z-NpuR-U4irhfHV5pF6w2Da5kvfdNsoE",
    ("breastmnist", "MedViT_tiny"): "1vJAKCWTZIU3Q5gdY4Zu4k9RCzlwV1ZlY",
    ("octmnist", "MedViT_tiny"): "1hNoTKG9R4QLqgeT77CVBM2WJ0Qgtgzfv",
    ("pneumoniamnist", "MedViT_tiny"): "1EJmHGtmYqNhNlnEKpcKMUBieOaZbGFXg",
    ("breastmnist", "MedViT_large"): "1_e11jiGdy03fDokWqIq-uLQePSLuX4RZ",
    ("octmnist", "MedViT_large"): "14pWK-8dXX9tw9LiCRuOlVJ_njg9JXrGR",
    ("pneumoniamnist", "MedViT_large"): "1oYzejaGw7UuYMXibzeP922kEgW3hio7A",
}

# Test accuracy (%) reported in the MedViTV2 README, used by the smoke test.
REPORTED_ACC = {
    ("breastmnist", "MedViT_tiny"): 88.2, ("breastmnist", "MedViT_small"): 89.5, ("breastmnist", "MedViT_large"): 91.0,
    ("octmnist", "MedViT_tiny"): 92.7, ("octmnist", "MedViT_small"): 94.2, ("octmnist", "MedViT_large"): 95.2,
    ("pneumoniamnist", "MedViT_tiny"): 95.1, ("pneumoniamnist", "MedViT_small"): 96.5, ("pneumoniamnist", "MedViT_large"): 97.3,
}


def checkpoint_path(ckpt_dir: str, dataset: str, model_name: str) -> str:
    return os.path.join(ckpt_dir, f"{dataset}_{model_name}.pth")


def download_checkpoint(ckpt_dir: str, dataset: str, model_name: str) -> str:
    path = checkpoint_path(ckpt_dir, dataset, model_name)
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    file_id = CHECKPOINT_IDS.get((dataset, model_name))
    if file_id is None:
        raise KeyError(f"no released checkpoint id for {dataset}/{model_name}; add it to CHECKPOINT_IDS")
    import gdown
    os.makedirs(ckpt_dir, exist_ok=True)
    gdown.download(id=file_id, output=path, quiet=False)
    if not os.path.exists(path) or os.path.getsize(path) < 1_000_000:
        raise RuntimeError(f"download failed for {dataset}/{model_name} (Google Drive quota?). "
                           f"Download it manually from the MedViTV2 README into {path}.")
    return path


def _import_medvit(impl: str):
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    if impl == "legacy-natten":
        # Original model file; create it with:  git show 8773791:MedViT.py > MedViT_legacy.py
        # and install torch 2.5 + natten 0.17.x (see README).
        return importlib.import_module("MedViT_legacy")
    if impl == "legacy-torch":
        from .legacy_attention import ensure_natten_importable
        ensure_natten_importable()
    return importlib.import_module("MedViT")


class TinyCNN(nn.Module):
    """Stand-in classifier for tests (impl='dummy')."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 5, stride=4), nn.ReLU(), nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.Linear(128, num_classes))
        self.norm = self.net[1]

    def forward(self, x):
        return self.net(x)


def build_model(model_name: str, num_classes: int, impl: str = "legacy-torch") -> nn.Module:
    """impl: 'legacy-torch' (default, exact original architecture in pure PyTorch),
    'legacy-natten' (original MedViT.py + NATTEN 0.17), 'current' (repo HEAD + NATTEN >= 0.20),
    or 'dummy' (tiny CNN for tests)."""
    if impl == "dummy":
        return TinyCNN(num_classes)
    mod = _import_medvit(impl)
    model = getattr(mod, model_name)(num_classes=num_classes)
    if impl == "legacy-torch":
        from .legacy_attention import convert_to_legacy
        convert_to_legacy(model)
    return model


def load_checkpoint(model: nn.Module, path: str, strict_missing: bool = True) -> dict:
    """Load a released checkpoint; returns a report of missing/unexpected keys."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)  # trusted file from the MedViTV2 authors
    for key in ("model", "state_dict", "model_state_dict"):
        if isinstance(ckpt, dict) and key in ckpt and isinstance(ckpt[key], dict):
            ckpt = ckpt[key]
            break
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in ckpt.items()}
    result = model.load_state_dict(state, strict=False)
    report = {"missing": list(result.missing_keys), "unexpected": list(result.unexpected_keys)}
    if report["unexpected"]:
        print(f"[load_checkpoint] {len(report['unexpected'])} unexpected keys, e.g. {report['unexpected'][:3]}"
              " -- with impl='current' the released rel-pos-bias tensors are dropped.")
    if report["missing"]:
        msg = f"[load_checkpoint] {len(report['missing'])} missing keys, e.g. {report['missing'][:3]}"
        if all(k.endswith("attn.rpb") for k in report["missing"]):
            msg += (" -- this checkpoint has no relative-position-bias tensors, so it was trained with the"
                    " current MedViT.py; rerun with --impl current (NATTEN >= 0.20).")
        if strict_missing:
            raise RuntimeError(msg)
        print(msg)
    return report


def to_model_input(batch_0_255: torch.Tensor) -> torch.Tensor:
    """(B,1,H,W) 0-255 -> (B,3,H,W) normalised exactly like MedViTV2's test transform
    (ToTensor + Normalize(mean=.5, std=.5) on the RGB-replicated image)."""
    x = batch_0_255.clamp(0, 255) / 255.0
    x = (x - 0.5) / 0.5
    return x.expand(-1, 3, -1, -1)


@torch.no_grad()
def predict_proba(model: nn.Module, batch_0_255: torch.Tensor, amp: bool = True) -> np.ndarray:
    """Softmax probabilities for a (B,1,H,W) 0-255 batch."""
    x = to_model_input(batch_0_255)
    use_amp = amp and x.is_cuda
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        logits = model(x)
    return torch.softmax(logits.float(), dim=1).cpu().numpy()

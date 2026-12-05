"""Denoising front-ends compared in this project.

Every filter takes and returns a (B, 1, H, W) float tensor on the 0-255 scale.
A FilterSpec is a hashable description of one filter configuration; its
``key`` names result files, so the same configuration is never run twice.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .nlm import NLMParams, bayesian_nlm, h_reference


@torch.no_grad()
def median_filter(u: torch.Tensor, k: int, chunk: int = 16) -> torch.Tensor:
    """k x k median filter with mirror (whole-sample reflect) borders."""
    if k % 2 != 1:
        raise ValueError("median kernel size must be odd")
    r = k // 2
    out = []
    for s in range(0, u.shape[0], chunk):
        x = u[s:s + chunk].float()
        B, _, H, W = x.shape
        cols = F.unfold(F.pad(x, (r, r, r, r), mode="reflect"), k)   # (B, k*k, H*W)
        out.append(cols.median(dim=1).values.view(B, 1, H, W))
    return torch.cat(out, 0)


def _fmt(v: float) -> str:
    return f"{v:g}"


@dataclass(frozen=True)
class FilterSpec:
    kind: str                       # "none" | "median" | "nlm"
    params: tuple = field(default_factory=tuple)   # sorted (name, value) pairs

    @staticmethod
    def make(kind: str, **params) -> "FilterSpec":
        return FilterSpec(kind, tuple(sorted(params.items())))

    @property
    def p(self) -> dict:
        return dict(self.params)

    @property
    def family(self) -> str:
        """Comparison-ladder family: none, median, nlm_g0, nlm_g0.5, nlm_g1."""
        if self.kind == "nlm":
            return f"nlm_g{_fmt(self.p['gamma'])}"
        return self.kind

    @property
    def key(self) -> str:
        if self.kind == "none":
            return "none"
        if self.kind == "median":
            return f"median_k{self.p['k']}"
        p = self.p
        return f"nlm_g{_fmt(p['gamma'])}_b{_fmt(p['beta'])}"

    def to_json(self) -> str:
        return json.dumps({"kind": self.kind, **self.p}, sort_keys=True)

    @staticmethod
    def from_key(key: str, nlm_cfg: dict) -> "FilterSpec":
        if key == "none":
            return FilterSpec.make("none")
        if key.startswith("median_k"):
            return FilterSpec.make("median", k=int(key[len("median_k"):]))
        if key.startswith("nlm_g"):
            g, b = key[len("nlm_g"):].split("_b")
            return nlm_spec(float(g), float(b), nlm_cfg)
        raise ValueError(f"unknown filter key {key!r}")


def nlm_spec(gamma: float, beta: float, nlm_cfg: dict) -> FilterSpec:
    return FilterSpec.make("nlm", gamma=float(gamma), beta=float(beta))


def nlm_params(spec: FilterSpec, nlm_cfg: dict) -> NLMParams:
    p = spec.p
    a = int(nlm_cfg["patch_radius"])
    href = h_reference(p["gamma"], a, **nlm_cfg.get("h_ref", {}))
    return NLMParams(
        gamma=p["gamma"],
        h=p["beta"] * href,
        search_radius=int(nlm_cfg["search_radius"]),
        patch_radius=a,
        mu1=nlm_cfg.get("mu1"),
        eps=float(nlm_cfg.get("eps", 1.0)),
        aggregation=nlm_cfg.get("aggregation", "block"),
        self_weight=nlm_cfg.get("self_weight", "max"),
    )


def apply_filter(spec: FilterSpec, u: torch.Tensor, nlm_cfg: dict) -> torch.Tensor:
    """Apply one filter configuration to a (B,1,H,W) 0-255 batch."""
    if spec.kind == "none":
        return u.float()
    if spec.kind == "median":
        return median_filter(u, int(spec.p["k"]))
    if spec.kind == "nlm":
        return bayesian_nlm(u, nlm_params(spec, nlm_cfg))
    raise ValueError(f"unknown filter kind {spec.kind!r}")


def tuning_grid(cfg: dict) -> list[FilterSpec]:
    """All configurations searched on the validation split."""
    fcfg = cfg["filters"]
    specs = [FilterSpec.make("none")]
    specs += [FilterSpec.make("median", k=int(k)) for k in fcfg["median"]["k"]]
    for g in fcfg["nlm"]["gammas"]:
        for b in fcfg["nlm"]["beta"]:
            specs.append(nlm_spec(g, b, fcfg["nlm"]))
    return specs

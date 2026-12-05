"""Run the released MedViTV2 checkpoints without NATTEN 0.17.

The MedViTV2 checkpoints released in August 2025 were trained with the
original MedViT.py (commit 8773791), whose LFP block

  * builds NATTEN 0.17's NeighborhoodAttention2D with ``rel_pos_bias=True``
    (so every checkpoint contains ``features.*.attn.rpb`` tensors), and
  * passes the feature map to attention with ``x.reshape(b, h, w, c)``
    (a reshape, not a permute) and reshapes the output back the same way.

The repository's current MedViT.py (commit 8891a5c, Oct 2026) targets
NATTEN >= 0.20, which has no relative positional bias, and switches to
``permute``. Loading the released weights into it silently drops the ``rpb``
tensors and changes what the attention layers compute.

This module re-implements NATTEN 0.17's 2D neighborhood attention (dilation 1,
optional relative positional bias) in plain PyTorch and restores the original
LFP forward pass, so the released checkpoints run exactly as trained on any
PyTorch install, CPU or GPU, with no compiled extension.

NATTEN semantics reproduced here:
  * the k x k neighborhood of query i starts at clamp(i - k//2, 0, L - k)
    (windows are shifted inward at borders, not zero-padded);
  * the bias for query i and key j is rpb[head, j_row - i_row + k - 1, j_col - i_col + k - 1];
  * q is scaled by head_dim ** -0.5; qkv / proj are nn.Linear layers named
    ``qkv`` and ``proj``, and the bias table is named ``rpb``.
The neighborhood logic is unit-tested against NATTEN 0.21 (tests/test_attention.py);
the bias indexing is checked end to end by reproducing the published accuracy
(scripts/00_smoke_test.py).
"""
from __future__ import annotations

import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


def _window(length: int, k: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Key positions (L, k) and bias-table indices (L, k) for each query position."""
    i = torch.arange(length, device=device)
    start = (i - k // 2).clamp(0, length - k)
    keys = start[:, None] + torch.arange(k, device=device)[None, :]
    return keys, keys - i[:, None] + (k - 1)


class NeighborhoodAttention2DTorch(nn.Module):
    """Pure-PyTorch equivalent of natten 0.17 NeighborhoodAttention2D (dilation 1)."""

    def __init__(self, dim: int, num_heads: int, kernel_size: int = 7, qkv_bias: bool = True,
                 qk_scale: float | None = None, rel_pos_bias: bool = True, proj_drop: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or self.head_dim ** -0.5
        self.kernel_size = kernel_size
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        if rel_pos_bias:
            self.rpb = nn.Parameter(torch.zeros(num_heads, 2 * kernel_size - 1, 2 * kernel_size - 1))
            nn.init.trunc_normal_(self.rpb, std=0.02, mean=0.0, a=-2.0, b=2.0)
        else:
            self.register_parameter("rpb", None)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, H, W, C)
        B, H0, W0, C = x.shape
        k = self.kernel_size
        pad_b, pad_r = max(0, k - H0), max(0, k - W0)
        if pad_b or pad_r:  # NATTEN pads inputs smaller than the kernel
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H, W, 3, self.num_heads, self.head_dim).permute(3, 0, 4, 1, 2, 5)
        q, kk, v = qkv[0] * self.scale, qkv[1], qkv[2]             # (B, heads, H, W, hd)
        rows, brow = _window(H, k, x.device)
        cols, bcol = _window(W, k, x.device)

        logits = []
        for a in range(k):
            k_rows = kk[:, :, rows[:, a]]                            # key row for every query row
            for b in range(k):
                lg = (q * k_rows[:, :, :, cols[:, b]]).sum(-1)       # (B, heads, H, W)
                if self.rpb is not None:
                    lg = lg + self.rpb[:, brow[:, a]][:, :, bcol[:, b]]
                logits.append(lg)
        attn = torch.stack(logits, dim=-1).softmax(dim=-1)            # (B, heads, H, W, k*k)

        out = torch.zeros_like(q)
        n = 0
        for a in range(k):
            v_rows = v[:, :, rows[:, a]]
            for b in range(k):
                out = out + attn[..., n, None] * v_rows[:, :, :, cols[:, b]]
                n += 1
        out = out.permute(0, 2, 3, 1, 4).reshape(B, H, W, C)[:, :H0, :W0, :]
        return self.proj_drop(self.proj(out))


def legacy_lfp_forward(self, x):
    """LFP.forward exactly as in MedViTV2 commit 8773791 (reshape, not permute)."""
    x = self.patch_embed(x)
    b, c, h, w = x.shape
    shortcut = x
    x = self.norm1(x)
    x = self.attn(x.reshape(b, h, w, c))
    x = shortcut + self.attention_path_dropout(x.reshape(b, c, h, w))
    if not torch.onnx.is_in_onnx_export() and not self.is_bn_merged:
        out = self.norm2(x)
    else:
        out = x
    x = x + self.conv(out)
    return x


def ensure_natten_importable() -> None:
    """MedViT.py imports NATTEN at module level. If NATTEN is missing, install a
    stub so the module can be imported; every attention layer is replaced by
    NeighborhoodAttention2DTorch before use."""
    try:
        import natten  # noqa: F401
        return
    except Exception:
        pass

    class _Stub(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x):  # pragma: no cover
            raise RuntimeError("NATTEN stub called; use impl='legacy-torch'")

    stub = types.ModuleType("natten")
    stub.NeighborhoodAttention2D = _Stub
    sys.modules["natten"] = stub


def convert_to_legacy(model: nn.Module, kernel_size: int = 7) -> nn.Module:
    """Swap every LFP attention layer for the legacy pure-PyTorch version."""
    n = 0
    for module in model.modules():
        if type(module).__name__ == "LFP":
            dim = module.out_channels
            heads = dim // 32  # head_dim = 32 for every MedViTV2 variant
            module.attn = NeighborhoodAttention2DTorch(dim, heads, kernel_size=kernel_size, rel_pos_bias=True)
            module.forward = types.MethodType(legacy_lfp_forward, module)
            n += 1
    if n == 0:
        raise RuntimeError("no LFP blocks found; is this a MedViTV2 model?")
    return model

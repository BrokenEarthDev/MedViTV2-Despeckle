import math

import pytest
import torch

from despeckle.legacy_attention import NeighborhoodAttention2DTorch


def _natten_reference(x, qkv, proj, rpb, heads, k):
    """Direct transcription of NATTEN 0.17's naive kernels (window start and
    positional-bias start formulas from natten/csrc), with explicit loops."""
    B, H, W, C = x.shape
    hd = C // heads
    ns = k // 2

    def win_start(i, L):
        return max(i - ns, 0) + ((i + ns >= L) * (L - i - ns - 1))

    def pb_start(i, L):
        return ns + ((ns - i) if i < ns else 0) + ((L - i - 1 - ns) if i + ns >= L else 0)

    t = qkv(x).reshape(B, H, W, 3, heads, hd).permute(3, 0, 4, 1, 2, 5)
    q, kk, v = t[0] * hd ** -0.5, t[1], t[2]
    out = torch.zeros_like(q)
    for i in range(H):
        for j in range(W):
            si, sj, pi, pj = win_start(i, H), win_start(j, W), pb_start(i, H), pb_start(j, W)
            keys = kk[:, :, si:si + k, sj:sj + k].reshape(B, heads, k * k, hd)
            vals = v[:, :, si:si + k, sj:sj + k].reshape(B, heads, k * k, hd)
            lg = torch.einsum("bhd,bhnd->bhn", q[:, :, i, j], keys)
            if rpb is not None:
                lg = lg + rpb[:, pi:pi + k, pj:pj + k].reshape(heads, k * k)[None]
            out[:, :, i, j] = torch.einsum("bhn,bhnd->bhd", lg.softmax(-1), vals)
    return proj(out.permute(0, 2, 3, 1, 4).reshape(B, H, W, C))


@pytest.mark.parametrize("hw", [(7, 7), (9, 12), (14, 14)])
def test_matches_loop_reference_with_bias(hw):
    torch.manual_seed(0)
    C, heads, k = 64, 2, 7
    m = NeighborhoodAttention2DTorch(C, heads, kernel_size=k).double()
    with torch.no_grad():
        m.rpb.normal_(0, 0.5)
    x = torch.randn(2, *hw, C, dtype=torch.float64)
    ref = _natten_reference(x, m.qkv, m.proj, m.rpb, heads, k)
    assert torch.allclose(m(x), ref, atol=1e-10)


def test_matches_installed_natten_without_bias():
    natten = pytest.importorskip("natten")
    if not hasattr(natten, "NeighborhoodAttention2D"):
        pytest.skip("natten stub")
    torch.manual_seed(0)
    C, heads = 64, 2
    try:
        ref = natten.NeighborhoodAttention2D(embed_dim=C, num_heads=heads, kernel_size=7, dilation=1)
    except TypeError:
        ref = natten.NeighborhoodAttention2D(dim=C, num_heads=heads, kernel_size=7, dilation=1)
    ours = NeighborhoodAttention2DTorch(C, heads, kernel_size=7, rel_pos_bias=False)
    ours.qkv.load_state_dict(ref.qkv.state_dict())
    ours.proj.load_state_dict(ref.proj.state_dict())
    x = torch.randn(2, 14, 14, C)
    with torch.no_grad():
        assert torch.allclose(ours(x), ref(x), atol=1e-4)


def test_legacy_model_has_released_checkpoint_keys():
    from despeckle.model import build_model
    m = build_model("MedViT_tiny", num_classes=2, impl="legacy-torch").eval()
    keys = m.state_dict().keys()
    assert any(k.endswith("attn.rpb") for k in keys)
    with torch.no_grad():
        y = m(torch.randn(1, 3, 224, 224))
    assert y.shape == (1, 2) and math.isfinite(float(y.sum()))

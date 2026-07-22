"""Custom decoder-attention blocks for sand-boil segmentation, drop-in for SMP.

Motivated by the feature-infusion win (+0.024 from Gabor texture + Sobel/Canny
edges): bake texture + center-surround contrast into the attention.

- TC-SE  (tcse)    : texture channel gate (mean+std) + contrast spatial gate, learnable fuse.
- Texture-SE (texse): scSE but channel gate from [mean+std]; standard sSE; add-fuse.
- Atrous-scSE (atrousse): standard cSE; multi-scale dilated spatial gate; add-fuse.

patch_smp() makes decoder_attention_type='tcse'|'texse'|'atrousse' instantiate these.
Reference scSE = x*cSE(x) + x*sSE(x).
"""
import torch, torch.nn as nn, torch.nn.functional as F


class _TextureGate(nn.Module):
    """Channel gate from second-order [mean (+) std] pooling -> (b,c,1,1)."""
    def __init__(self, c, r=16):
        super().__init__()
        h = max(c // r, 4)
        self.fc = nn.Sequential(nn.Linear(2 * c, h), nn.ReLU(inplace=True),
                                nn.Linear(h, c), nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.shape
        d = torch.cat([x.mean((2, 3)), x.std((2, 3), unbiased=False)], 1)
        return self.fc(d).view(b, c, 1, 1)


class _MeanGate(nn.Module):
    """Standard cSE channel gate (mean pooling)."""
    def __init__(self, c, r=16):
        super().__init__()
        h = max(c // r, 4)
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, h, 1),
                                nn.ReLU(inplace=True), nn.Conv2d(h, c, 1), nn.Sigmoid())

    def forward(self, x):
        return self.fc(x)


class _ContrastGate(nn.Module):
    """Spatial gate from center-surround contrast (x - blur(x))."""
    def __init__(self, c, k=5):
        super().__init__()
        self.k = k
        self.conv = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        blur = F.avg_pool2d(x, self.k, 1, self.k // 2)
        return torch.sigmoid(self.conv(x - blur))


class _SpatialGate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        return torch.sigmoid(self.conv(x))


class _AtrousGate(nn.Module):
    """Multi-scale dilated spatial gate (captures variable boil size)."""
    def __init__(self, c):
        super().__init__()
        self.b = nn.ModuleList([nn.Conv2d(c, 1, 3, padding=d, dilation=d) for d in (1, 2, 4)])

    def forward(self, x):
        return torch.sigmoid(sum(b(x) for b in self.b))


class TC_SE(nn.Module):
    """Texture-Contrast SE: texture channel + contrast spatial, learnable fuse."""
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.cg = _TextureGate(in_channels, reduction)
        self.sg = _ContrastGate(in_channels)
        self.alpha = nn.Parameter(torch.tensor(0.0))      # sigmoid(0)=0.5 init

    def forward(self, x):
        a = torch.sigmoid(self.alpha)
        return a * (x * self.cg(x)) + (1 - a) * (x * self.sg(x))


class Texture_SE(nn.Module):
    """scSE with texture (mean+std) channel branch; standard sSE; add-fuse."""
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.cg = _TextureGate(in_channels, reduction)
        self.sg = _SpatialGate(in_channels)

    def forward(self, x):
        return x * self.cg(x) + x * self.sg(x)


class Atrous_scSE(nn.Module):
    """Standard cSE channel + atrous (multi-scale) spatial; add-fuse."""
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.cg = _MeanGate(in_channels, reduction)
        self.sg = _AtrousGate(in_channels)

    def forward(self, x):
        return x * self.cg(x) + x * self.sg(x)


CUSTOM = {"tcse": TC_SE, "texse": Texture_SE, "atrousse": Atrous_scSE}


def patch_smp():
    """Make SMP's decoder_attention_type accept our custom names (idempotent)."""
    from segmentation_models_pytorch.base import modules as md
    if getattr(md.Attention, "_sandboil_patched", False):
        return
    Orig = md.Attention

    class Attention(nn.Module):
        _sandboil_patched = True

        def __init__(self, name, **params):
            super().__init__()
            if name in CUSTOM:
                self.attention = CUSTOM[name](params["in_channels"])
            else:
                self.attention = Orig(name, **params).attention

        def forward(self, x):
            return self.attention(x)

    md.Attention = Attention

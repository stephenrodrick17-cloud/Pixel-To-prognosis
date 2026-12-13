"""Phase 4 - Model architectures (all weights randomly initialised).

Primary: `UNet3D` - a four-channel-in / four-class-out 3D U-Net.
Variants exposed for the architecture comparison required by the brief:
  * "unet"       : plain 3D U-Net
  * "resunet"    : residual 3D U-Net (residual conv blocks in encoder/decoder)
  * "lightunet"  : lightweight 3D encoder-decoder (fewer channels, 3 levels)
  * "attunet"    : attention-gated 3D U-Net (adds attention gates on skips)

All modules are randomly initialised; `count_parameters` reports size so the
final choice can trade performance against the 9 T4-GPU-hour budget.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class ConvNormAct(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 3, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, k, padding=k // 2, bias=False)
        self.norm = nn.InstanceNorm3d(cout, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.drop(self.act(self.norm(self.conv(x))))


class ResBlock(nn.Module):
    """Two conv-norm-act with an additive residual shortcut."""

    def __init__(self, cin: int, cout: int, dropout: float = 0.0):
        super().__init__()
        self.c1 = ConvNormAct(cin, cout, dropout=dropout)
        self.c2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.n2 = nn.InstanceNorm3d(cout, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.short = (
            nn.Identity() if cin == cout
            else nn.Sequential(nn.Conv3d(cin, cout, 1, bias=False),
                               nn.InstanceNorm3d(cout, affine=True))
        )

    def forward(self, x):
        h = self.c1(x)
        h = self.n2(self.c2(h))
        return self.act(h + self.short(x))


class AttentionGate(nn.Module):
    """Additive attention gate on skip connections (Attention U-Net)."""

    def __init__(self, g_ch: int, s_ch: int, i_ch: int):
        super().__init__()
        self.wg = nn.Conv3d(g_ch, i_ch, 1, bias=False)
        self.ws = nn.Conv3d(s_ch, i_ch, 1, bias=False)
        self.psi = nn.Conv3d(i_ch, 1, 1, bias=False)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.sig = nn.Sigmoid()

    def forward(self, skip, gate):
        att = self.sig(self.psi(self.act(self.wg(gate) + self.ws(skip))))
        return skip * att


class Down(nn.Module):
    def __init__(self, cin: int, cout: int, residual: bool = False, dropout: float = 0.0):
        super().__init__()
        self.pool = nn.MaxPool3d(2)
        blk = ResBlock if residual else _DoubleConv
        self.block = blk(cin, cout, dropout=dropout)

    def forward(self, x):
        return self.block(self.pool(x))


class _DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int, dropout: float = 0.0):
        super().__init__()
        self.c1 = ConvNormAct(cin, cout)
        self.c2 = ConvNormAct(cout, cout, dropout=dropout)

    def forward(self, x):
        return self.c2(self.c1(x))


class Up(nn.Module):
    def __init__(self, cin: int, cout: int, residual: bool = False, attention: bool = False):
        super().__init__()
        self.up = nn.ConvTranspose3d(cin, cout, 2, stride=2)
        self.attention = attention
        if attention:
            self.gate = AttentionGate(cin, cout, cout)
        blk = ResBlock if residual else _DoubleConv
        self.block = blk(cout * 2, cout)

    def forward(self, x, skip):
        x = self.up(x)
        # pad if odd spatial dims
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        if self.attention:
            skip = self.gate(skip, x)
        return self.block(torch.cat([skip, x], dim=1))


# --------------------------------------------------------------------------- #
# U-Net
# --------------------------------------------------------------------------- #
class UNet3D(nn.Module):
    """Configurable 3D U-Net.

    Args:
        in_channels: 4 MRI modalities.
        num_classes: 4 (bg / necrotic / edema / enhancing).
        base: channels at the first level.
        depth: number of down-sampling levels.
        residual / attention: enable ResBlocks / attention gates.
        dropout: spatial dropout in the deepest blocks.
    """

    def __init__(self, in_channels: int = 4, num_classes: int = 4, base: int = 16,
                 depth: int = 4, residual: bool = False, attention: bool = False,
                 dropout: float = 0.0):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        chans = [base * (2 ** i) for i in range(depth + 1)]  # e.g. 16,32,64,128,256

        blk = ResBlock if residual else _DoubleConv
        self.stem = blk(in_channels, chans[0])
        self.downs = nn.ModuleList([
            Down(chans[i], chans[i + 1], residual=residual,
                 dropout=dropout if i + 1 >= depth - 1 else 0.0)
            for i in range(depth)
        ])
        self.ups = nn.ModuleList([
            Up(chans[i + 1], chans[i], residual=residual, attention=attention)
            for i in range(depth - 1, -1, -1)
        ])
        self.head = nn.Conv3d(chans[0], num_classes, 1)

    def forward(self, x):
        skips = []
        x = self.stem(x)
        skips.append(x)
        for down in self.downs:
            x = down(x)
            skips.append(x)
        x = skips[-1]
        for i, up in enumerate(self.ups):
            skip = skips[len(skips) - 2 - i]
            x = up(x, skip)
        return self.head(x)  # raw logits (B, C, D, H, W)


def build_model(cfg: dict) -> UNet3D:
    """Instantiate the architecture named in `cfg['model']['arch']` if present."""
    m = cfg.get("model", {})
    arch = m.get("arch", "unet")
    kwargs = dict(
        in_channels=cfg["data"]["in_channels"],
        num_classes=cfg["data"]["num_classes"],
        base=m.get("base", 16),
        depth=m.get("depth", 4),
        dropout=m.get("dropout", 0.0),
    )
    if arch == "resunet":
        return UNet3D(residual=True, **kwargs)
    if arch == "attunet":
        return UNet3D(attention=True, **kwargs)
    if arch == "lightunet":
        kwargs["base"] = m.get("base", 12)
        kwargs["depth"] = m.get("depth", 3)
        return UNet3D(**kwargs)
    return UNet3D(**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

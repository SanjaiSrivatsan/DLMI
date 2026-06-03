"""
model.py — 2D U-Net for Medical Image Segmentation
====================================================
Configurable depth, double conv blocks with BatchNorm + ReLU,
max pooling down, bilinear upsample + conv up, skip connections.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv2d 3×3 → BatchNorm → ReLU) × 2"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    """MaxPool2d → DoubleConv"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    """Bilinear upsample → 1×1 conv → concat skip → DoubleConv"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(in_ch, in_ch // 2, kernel_size=1),
        )
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # Pad if spatial dims don't match
        dy = x2.size(2) - x1.size(2)
        dx = x2.size(3) - x1.size(3)
        if dy > 0 or dx > 0:
            x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class UNet(nn.Module):
    """
    2D U-Net for binary medical image segmentation.

    Parameters
    ----------
    in_channels : int
        Number of input channels (1 for grayscale CT).
    n_classes : int
        Number of output channels.
    depth : int
        Number of encoder/decoder levels (default 4).
    base_features : int
        Number of filters in the first layer (default 32).
    """

    def __init__(self, in_channels=1, n_classes=1, depth=4, base_features=32):
        super().__init__()
        self.depth = depth
        self.inc = DoubleConv(in_channels, base_features)

        # Encoder
        self.downs = nn.ModuleList()
        ch = base_features
        for _ in range(depth):
            self.downs.append(Down(ch, ch * 2))
            ch *= 2

        # Decoder
        self.ups = nn.ModuleList()
        for _ in range(depth):
            self.ups.append(Up(ch, ch // 2))
            ch //= 2

        self.outc = nn.Conv2d(base_features, n_classes, kernel_size=1)

    def forward(self, x):
        skips = []
        x = self.inc(x)
        skips.append(x)
        for down in self.downs:
            x = down(x)
            skips.append(x)
        skips.pop()  # remove bottleneck from skips
        for up in self.ups:
            x = up(x, skips.pop())
        return self.outc(x)


def model_summary(model):
    """Print a summary of model parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters     : {total:,}")
    print(f"  Trainable parameters : {trainable:,}")
    return total, trainable


if __name__ == "__main__":
    m = UNet(in_channels=1, n_classes=1, depth=4, base_features=32)
    x = torch.randn(2, 1, 512, 512)
    y = m(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {y.shape}")
    model_summary(m)

"""Multi-Path Coordinate Attention (MPCA).

A coordinate-attention variant that pools each spatial axis with both
average and max statistics ("dual-path") before producing per-row and
per-column attention gates. The extra max branch keeps strong, localized
responses (e.g. a bright corrosion patch) from being diluted by average
pooling.
"""
import torch
import torch.nn as nn


class MPCA(nn.Module):
    """Dual-path (Avg + Max) directional coordinate attention.

    Preserves the channel dimension (``c1 == c2``).
    """

    def __init__(self, c1, c2, reduction=16):
        super().__init__()
        assert c1 == c2, "MPCA preserves channel dimension"
        self.c = c1
        mid_c = max(8, c1 // reduction)
        self.conv_shared = nn.Sequential(
            nn.Conv2d(c1, mid_c, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.SiLU(inplace=True),
        )
        self.conv_h = nn.Conv2d(mid_c, c1, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mid_c, c1, kernel_size=1, stride=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True) + x.amax(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True) + x.amax(dim=2, keepdim=True)
        cat_hw = torch.cat([x_h, x_w.permute(0, 1, 3, 2)], dim=2)
        feat = self.conv_shared(cat_hw)
        feat_h, feat_w = torch.split(feat, [h, w], dim=2)
        return x * self.sigmoid(self.conv_h(feat_h)) * self.sigmoid(self.conv_w(feat_w.permute(0, 1, 3, 2)))

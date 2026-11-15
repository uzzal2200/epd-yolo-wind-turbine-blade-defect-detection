"""Modulated Deformable Convolution v2 (DCNv2).

Learns a per-pixel 2D offset and a modulation mask on top of a standard
convolution so the sampling grid can bend towards irregular defect shapes
(cracks, spalling) instead of sampling on a fixed square grid.

Uses the fast CUDA kernel from ``torchvision.ops.deform_conv2d`` when
available on a CUDA tensor, and falls back to a plain convolution
(ignoring the learned offsets/mask) on CPU so the model still runs for
quick CPU smoke tests and export.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision.ops  # noqa: F401
    HAS_TORCHVISION_OPS = hasattr(torchvision.ops, "deform_conv2d")
except Exception:  # pragma: no cover - torchvision always ships with ultralytics
    HAS_TORCHVISION_OPS = False


class DCNv2(nn.Module):
    """Modulated Deformable Convolution v2 with a pure-PyTorch CPU fallback.

    Args:
        c1: input channels.
        c2: output channels.
        k: kernel size.
        s: stride.
        p: padding.
        g: groups.
        bias: whether the main convolution has a bias term.
    """

    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, bias=False):
        super().__init__()
        self.c1, self.c2 = c1, c2
        self.k, self.s, self.p, self.g = k, s, p, g

        # Predicts, per spatial location: 2*k*k offset values + k*k modulation
        # scalars (before sigmoid). Initialized to zero so training starts
        # from a regular (non-deformed) convolution.
        self.offset_mask_conv = nn.Conv2d(
            c1, 3 * k * k, kernel_size=k, stride=s, padding=p, bias=True
        )
        nn.init.constant_(self.offset_mask_conv.weight, 0.0)
        nn.init.constant_(self.offset_mask_conv.bias, 0.0)

        self.weight = nn.Parameter(torch.empty(c2, c1 // g, k, k))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(c2)) if bias else None

    def forward(self, x):
        if HAS_TORCHVISION_OPS and x.is_cuda:
            out = self.offset_mask_conv(x)
            o1, o2, mask = torch.chunk(out, 3, dim=1)
            offset = torch.cat((o1, o2), dim=1)
            mask = torch.sigmoid(mask)
            return torchvision.ops.deform_conv2d(
                x, offset, self.weight, self.bias,
                stride=(self.s, self.s), padding=(self.p, self.p), mask=mask,
            )
        # CPU / no-torchvision-ops fallback: behaves as a regular convolution.
        return F.conv2d(x, self.weight, self.bias, stride=self.s, padding=self.p, groups=self.g)

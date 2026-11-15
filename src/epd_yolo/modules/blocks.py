"""Composite blocks built from DCNv2 + MPCA: the backbone's novel C3k2 variant."""
import torch
import torch.nn as nn

from .dcnv2 import DCNv2
from .mpca import MPCA


def autopad(k, p=None, d=1):
    """Pad to 'same' shape outputs (matches Ultralytics' own helper)."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Standard Conv2d -> BatchNorm -> SiLU block (Ultralytics-style)."""

    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck_DCN_MPCA(nn.Module):
    """Bottleneck where the usual second conv is replaced by DCNv2 + MPCA."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.dcn2 = DCNv2(c_, c2, k[1], 1, g=g)
        self.mpca = MPCA(c2, c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        out = self.mpca(self.dcn2(self.cv1(x)))
        return x + out if self.add else out


class C3k2_DCN_MPCA(nn.Module):
    """CSP-style bottleneck block with DCNv2 + MPCA coordinate attention.

    Drop-in replacement for YOLO's ``C3k2`` block at the P4/P5 backbone
    stages, where deformable sampling and coordinate attention help the
    most (larger receptive field, less fine-grained edge detail needed).
    """

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, self.c, 1, 1)
        self.cv2 = Conv(c1, self.c, 1, 1)
        self.cv3 = Conv(2 * self.c, c2, 1)
        self.m = nn.Sequential(*(Bottleneck_DCN_MPCA(self.c, self.c, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))

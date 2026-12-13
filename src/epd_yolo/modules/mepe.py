"""MEPE: fixed directional edge gradients on the P3 feature map (paper Eq. 1-3).

    G_o     = DWConv_{K_o}(F_P3),  o in {x, y, d}   (fixed, non-trainable)
    E_fused = SiLU(BN(Conv1x1(Concat[G_x, G_y, G_d])))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

_KERNELS = [
    [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],    # K_x
    [[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],    # K_y
    [[0., 1., 2.], [-1., 0., 1.], [-2., -1., 0.]],    # K_d
]


class MEPE(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.c = c1
        # (3*C, 1, 3, 3), ordered [x, y, d] per input channel for groups=C
        kernels = torch.tensor(_KERNELS).unsqueeze(1).repeat(c1, 1, 1, 1)
        self.register_buffer("kernels", kernels)
        self.proj = nn.Conv2d(3 * c1, c2, 1, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def edge_response(self, x):
        """Raw (B, 3*C, H, W) gradient maps."""
        return F.conv2d(x, self.kernels.to(x.dtype), padding=1, groups=self.c)

    def forward(self, x):
        return self.act(self.bn(self.proj(self.edge_response(x))))

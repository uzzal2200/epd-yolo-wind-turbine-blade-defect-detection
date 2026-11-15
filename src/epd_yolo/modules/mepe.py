"""Multi-scale Edge Perception Enhancement module (MEPE).

Sharpens hairline-crack / defect-boundary responses before the detection
head sees the P3 feature map. The implementation below is a 4-orientation
Sobel-like differential-operator bank applied to a learned single-channel
projection of the input, gated and projected back into the feature space
and added as a residual:

    mono  = ReLU(BN(1x1 Conv(x)))                      # single-channel projection
    grads = Sobel-bank(mono)                            # 4 directional gradients
    gate  = Sigmoid(BN(3x3 Conv(grads)))                 # where edges matter
    edge  = SiLU(BN(1x1 Conv(grads)))                    # edge features, back to c1 channels
    out   = x + alpha * (x * gate) + beta * edge         # residual edge enhancement

``alpha`` and ``beta`` are learned scalars (initialized small) so the
module starts close to identity and the network can grow into using the
edge signal during training.

Note: this directly mirrors the authors' reference notebooks. It is a
single learned projection + fixed Sobel-style kernel bank, not three
parallel depthwise convolutions at kernel sizes {3, 5, 7} — if you are
matching this code against the paper's Eq. (1)-(2), treat the equations
as the intended design and this class as the as-run implementation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

#: Four fixed 3x3 directional differential kernels (horizontal, vertical,
#: and the two diagonals), applied to a single-channel projection of the
#: input feature map.
_SOBEL_BANK = [
    [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
    [[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],
    [[0., 1., 2.], [-1., 0., 1.], [-2., -1., 0.]],
    [[-2., -1., 0.], [-1., 0., 1.], [0., 1., 2.]],
]


class MEPE(nn.Module):
    """Multi-scale Edge Perception Enhancement Module (4-orientation gradients)."""

    def __init__(self, c1, c2):
        super().__init__()
        assert c1 == c2, "MEPE preserves channel count"
        self.c = c1

        self.mono_conv = nn.Sequential(
            nn.Conv2d(c1, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
        )

        sobel_kernels = torch.tensor(_SOBEL_BANK, dtype=torch.float32).unsqueeze(1)
        self.register_buffer("sobel_weight", sobel_kernels)

        self.edge_gate = nn.Sequential(
            nn.Conv2d(4, 1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.edge_proj = nn.Sequential(
            nn.Conv2d(4, c1, kernel_size=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.beta = nn.Parameter(torch.tensor(0.1))

    def edge_response(self, x):
        """Return the raw 4-channel directional gradient map (for visualization/XAI)."""
        mono = self.mono_conv(x)
        return F.conv2d(mono, self.sobel_weight, padding=1)

    def forward(self, x):
        grads = self.edge_response(x)
        gate = self.edge_gate(grads)
        edge_feat = self.edge_proj(grads)
        return x + self.alpha * (x * gate) + self.beta * edge_feat

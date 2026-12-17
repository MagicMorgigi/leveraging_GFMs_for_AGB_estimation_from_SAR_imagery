"""Heads on top of the frozen AnySat encoder (Sect. 3.4 of the thesis)."""

from __future__ import annotations

import torch
from torch import nn


class LinearProbeHead(nn.Module):
    """1x1 convolution, i.e. a linear map per pixel, without output activation."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class MLPHead(nn.Module):
    """Two-layer MLP per pixel, built from two 1x1 convolutions."""

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden, 1, bias=False),  # the BatchNorm provides the bias
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

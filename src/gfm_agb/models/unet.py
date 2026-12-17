"""U-Net baseline (Sect. 3.2 of the thesis)."""

from __future__ import annotations

import torch
from torch import nn


class DoubleConv(nn.Module):
    """(Conv => BatchNorm => ReLU) x 2"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 1, dropout: float = 0.5):
        super().__init__()
        self.down1, self.pool1 = DoubleConv(in_channels, 64), nn.MaxPool2d(2)
        self.down2, self.pool2 = DoubleConv(64, 128), nn.MaxPool2d(2)
        self.down3, self.pool3 = DoubleConv(128, 256), nn.MaxPool2d(2)
        self.down4, self.pool4 = DoubleConv(256, 512), nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(512, 1024)
        self.dropout = nn.Dropout(p=dropout)

        self.upconv4, self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2), DoubleConv(1024, 512)
        self.upconv3, self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2), DoubleConv(512, 256)
        self.upconv2, self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2), DoubleConv(256, 128)
        self.upconv1, self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2), DoubleConv(128, 64)

        # ReLU keeps the AGB predictions non-negative.
        self.outc = nn.Sequential(nn.Conv2d(64, out_channels, 1), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.down1(x)
        x2 = self.down2(self.pool1(x1))
        x3 = self.down3(self.pool2(x2))
        x4 = self.down4(self.pool3(x3))

        x5 = self.dropout(self.bottleneck(self.pool4(x4)))

        x = self.up4(torch.cat([self.upconv4(x5), x4], dim=1))
        x = self.up3(torch.cat([self.upconv3(x), x3], dim=1))
        x = self.up2(torch.cat([self.upconv2(x), x2], dim=1))
        x = self.up1(torch.cat([self.upconv1(x), x1], dim=1))
        return self.outc(x)

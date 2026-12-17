"""Training objective (Sect. 3.5 of the thesis)."""

from __future__ import annotations

import torch
from torch import nn

from gfm_agb.config import LossConfig


def loss_mask(label: torch.Tensor, valid_mask: torch.Tensor, loss: LossConfig) -> torch.Tensor:
    """Pixels that enter the training loss and the training metrics.

    The masked variant leaves out pixels with AGB above the threshold.
    Validation and test always use all valid pixels.
    """
    if loss.variant == "masked":
        return valid_mask & (label <= loss.threshold)
    return valid_mask


class BiomassLoss(nn.Module):
    """Mean squared error over the valid pixels, optionally weighted.

    In the weighted variant, pixels whose target lies in ``weight_range``
    (bounds inclusive) count ``factor`` times.
    """

    def __init__(self, loss: LossConfig):
        super().__init__()
        self.weighted = loss.variant == "weighted"
        self.weight_range = loss.weight_range
        self.factor = loss.factor

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        se = (pred - target) ** 2
        w = torch.ones_like(target)
        if self.weighted:
            low, high = self.weight_range
            in_range = (target >= low) & (target <= high)
            w = torch.where(in_range, torch.full_like(w, self.factor), w)
        w = w * valid_mask.to(w.dtype)
        return (se * w).sum() / (w.sum() + 1e-8)

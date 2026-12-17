"""Regression metrics accumulated over batches."""

from __future__ import annotations

import torch


class StreamingMetrics:
    """MSE, RMSE, MAE and R2, accumulated in float64 whatever the model precision."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.sum_y = 0.0
        self.sum_y2 = 0.0
        self.sum_err2 = 0.0
        self.sum_abs = 0.0

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        p = pred.detach().flatten().double()
        t = target.detach().flatten().double()
        if p.numel() == 0:
            return
        e = p - t
        self.n += t.numel()
        self.sum_y += t.sum().item()
        self.sum_y2 += (t * t).sum().item()
        self.sum_err2 += (e * e).sum().item()
        self.sum_abs += e.abs().sum().item()

    def compute(self) -> dict[str, float]:
        if self.n == 0:
            return {"mse": 0.0, "rmse": 0.0, "mae": 0.0, "r2": 0.0}
        n = self.n
        mse = self.sum_err2 / n
        ss_tot = self.sum_y2 - (self.sum_y**2) / n
        r2 = (1.0 - self.sum_err2 / ss_tot) if ss_tot != 0 else 0.0
        return {"mse": mse, "rmse": mse**0.5, "mae": self.sum_abs / n, "r2": r2}

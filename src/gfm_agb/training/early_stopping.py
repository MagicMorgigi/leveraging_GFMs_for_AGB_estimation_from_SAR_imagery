"""Early stopping with a patience (Tab. 4.2 of the thesis)."""

from __future__ import annotations

from collections.abc import Sequence


def stop_epoch(val_mse: Sequence[float], patience: int, max_epochs: int) -> int:
    """Epoch (counted from 1) after which a run with this validation history stops.

    The run stops after ``patience`` epochs without a new lowest validation MSE,
    or after ``max_epochs``.
    """
    best = float("inf")
    without_improvement = 0
    for epoch, value in enumerate(val_mse, start=1):
        if value < best:
            best, without_improvement = value, 0
        else:
            without_improvement += 1
        if without_improvement >= patience or epoch == max_epochs:
            return epoch
    return len(val_mse)

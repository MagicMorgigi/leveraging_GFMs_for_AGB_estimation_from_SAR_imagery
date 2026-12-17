"""One pass of a model over a data set, as in the test pass of the thesis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from gfm_agb import constants
from gfm_agb.data.dataset import BiomassDataset
from gfm_agb.progress import Progress
from gfm_agb.training.metrics import StreamingMetrics


@dataclass
class Inference:
    metrics: dict[str, float]
    frac_negative: float
    n_tiles: int
    n_pixels: int
    # Only with keep=True: arrays [tiles, H, W] in the order of the data set.
    predictions: np.ndarray | None = None
    labels: np.ndarray | None = None
    valid: np.ndarray | None = None


@torch.no_grad()
def run_inference(
    model: nn.Module,
    dataset: BiomassDataset,
    device: torch.device | str,
    use_amp: bool,
    batch_size: int,
    num_workers: int,
    keep: bool = False,
    progress_name: str | None = None,
) -> Inference:
    """Metrics over the valid pixels. With ``keep``, predictions and labels are returned too."""
    device = torch.device(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    n = len(dataset)
    if keep:
        shape = (n, constants.TILE_SIZE_PX, constants.TILE_SIZE_PX)
        predictions = np.empty(shape, dtype=np.float32)
        labels = np.empty(shape, dtype=np.float32)
        valid = np.empty(shape, dtype=bool)
    metric = StreamingMetrics()
    n_negative = 0
    done = 0
    progress = Progress(progress_name, n, unit="tiles") if progress_name else None
    try:
        for sar, label, valid_mask, _ in loader:
            sar = sar.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            valid_mask = valid_mask.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                pred = model(sar)
            pred = pred.float()
            metric.update(pred[valid_mask], label[valid_mask])
            n_negative += int((pred[valid_mask] < 0).sum().item())
            if keep:
                batch = slice(done, done + sar.shape[0])
                predictions[batch] = pred[:, 0].cpu().numpy()
                labels[batch] = label[:, 0].cpu().numpy()
                valid[batch] = valid_mask[:, 0].cpu().numpy()
            done += sar.shape[0]
            if progress is not None:
                progress.update(done)
    finally:
        if progress is not None:
            progress.finish()
    n_pixels = metric.n
    result = Inference(
        metrics=metric.compute(),
        frac_negative=n_negative / n_pixels if n_pixels else 0.0,
        n_tiles=n,
        n_pixels=n_pixels,
    )
    if keep:
        result.predictions, result.labels, result.valid = predictions, labels, valid
    return result

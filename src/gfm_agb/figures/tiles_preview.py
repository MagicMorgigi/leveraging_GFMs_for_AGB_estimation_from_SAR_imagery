"""Target maps of randomly drawn test tiles, to choose tiles for the AGB map figures."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from gfm_agb.data.dataset import read_label
from gfm_agb.data.splits import tile_ids

N_COLUMNS = 4
TILE_INCH = 3.2


def draw(n: int, seed: int, root: Path | None = None) -> list[str]:
    """``n`` tile IDs drawn from the sorted test IDs with ``seed``, sorted."""
    ids = sorted(tile_ids("test", root))
    return sorted(random.Random(seed).sample(ids, min(n, len(ids))))


def plot(ids: list[str], files: dict[str, Path], seed: int, n_total: int,
         output_dir: Path) -> Path:
    """Each map with its own color scale (0 to its maximum)."""
    n_rows = math.ceil(len(ids) / N_COLUMNS)
    fig = Figure(figsize=(N_COLUMNS * TILE_INCH * 1.15, n_rows * TILE_INCH * 1.12))
    axes = fig.subplots(n_rows, N_COLUMNS, squeeze=False)
    for ax, tile in zip(axes.flat, ids):
        y = read_label(files[tile])[0]
        vmax = max(float(np.nanmax(y)), 1.0)
        im = ax.imshow(y, cmap="viridis", vmin=0.0, vmax=vmax, interpolation="none")
        ax.set_title(tile, fontsize=12, fontweight="bold")
        ax.text(0.5, -0.03, f"max {np.nanmax(y):.0f} | mean {np.nanmean(y):.1f} | "
                            f"zeros {100 * np.mean(y == 0):.0f} %",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.5)
        ax.set_axis_off()
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    for ax in axes.flat[len(ids):]:
        ax.set_axis_off()
    fig.suptitle(f"Test set - {len(ids)} random target maps (seed {seed}, {n_total} tiles in total)",
                 fontsize=13)
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"tiles_preview_seed{seed}.png"
    fig.savefig(path, dpi=100)
    return path

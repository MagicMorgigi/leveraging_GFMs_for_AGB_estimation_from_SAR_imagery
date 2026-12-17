"""Training and validation MSE per epoch of a run."""

from __future__ import annotations

import csv
from pathlib import Path

from matplotlib.figure import Figure


def read_history(path: Path | str) -> tuple[list[int], list[float], list[float]]:
    """Epochs, training MSE and validation MSE from ``training_history.csv``."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return (
        [int(r["epoch"]) for r in rows],
        [float(r["train_mse"]) for r in rows],
        [float(r["val_mse"]) for r in rows],
    )


def plot_training_curves(history_csv: Path | str, title: str, out_png: Path | str) -> Path:
    epochs, train_mse, val_mse = read_history(history_csv)
    fig = Figure(figsize=(10, 6))
    ax = fig.subplots()
    ax.plot(epochs, train_mse, linewidth=1.5, label="Training MSE")
    ax.plot(epochs, val_mse, linewidth=1.5, label="Validation MSE")

    best = min(range(len(val_mse)), key=val_mse.__getitem__)
    ax.axvline(epochs[best], color="grey", linestyle=":", linewidth=1.2)
    # Keep the label inside the plot when the best epoch is near the right edge.
    right = best > 0.7 * (len(epochs) - 1)
    ax.annotate(
        f"Best validation MSE: epoch {epochs[best]} ({val_mse[best]:.2f})",
        xy=(epochs[best], val_mse[best]),
        xytext=(-8 if right else 8, 12),
        textcoords="offset points",
        ha="right" if right else "left",
        fontsize=9,
        color="grey",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    return out_png

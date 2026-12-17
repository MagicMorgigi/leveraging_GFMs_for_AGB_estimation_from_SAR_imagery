"""Per-epoch training history (``training_history.csv``)."""

from __future__ import annotations

import csv
from pathlib import Path

HISTORY_COLUMNS = ("epoch", "train_mse", "val_mse", "val_rmse", "val_mae", "val_r2")


def append_history_row(row: dict, path: Path | str) -> None:
    path = Path(path)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow({c: row.get(c) for c in HISTORY_COLUMNS})


def write_history(history: list[dict], path: Path | str) -> None:
    """Rewrite the whole file, e.g. after resuming from a checkpoint."""
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for row in history:
            writer.writerow({c: row.get(c) for c in HISTORY_COLUMNS})

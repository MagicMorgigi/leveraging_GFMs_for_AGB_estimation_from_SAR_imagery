"""Regression statistics of the test predictions (Sect. 4.4.1, Fig. 4.4).

The formulas are those used for the thesis: float32 arrays of all test pixels,
``np.polyfit`` for the regression line, RMSE and R2 computed with NumPy.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

COLUMNS = ("run_id", "model", "data_volume", "precision", "n_pixels", "slope", "intercept",
           "rmse", "r2", "min_pred", "frac_neg_pred")
VALUE_COLUMNS = COLUMNS[4:]


def regression_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """Statistics over all pixels. The arrays can have any shape and are compared element by element."""
    t = np.ascontiguousarray(y_true, dtype=np.float32).ravel()
    p = np.ascontiguousarray(y_pred, dtype=np.float32).ravel()
    slope, intercept = np.polyfit(t, p, 1)
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    ss_res = float(np.sum((t - p) ** 2))
    ss_tot = float(np.sum((t - np.mean(t)) ** 2))
    n = int(t.size)
    return {
        "n_pixels": n,
        "slope": float(slope),
        "intercept": float(intercept),
        "rmse": rmse,
        "r2": 1.0 - ss_res / ss_tot if ss_tot != 0 else 0.0,
        "min_pred": float(p.min()),
        "frac_neg_pred": int(np.count_nonzero(p < 0)) / n,
    }


def read_rows(path: Path) -> dict[str, dict[str, str]]:
    """Rows of a regression statistics CSV by run ID (empty if the file is missing)."""
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {row["run_id"]: row for row in csv.DictReader(f)}


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _text(row[key]) for key in COLUMNS})


def _text(value: object) -> str:
    # repr keeps every digit of a float, as in the stored statistics.
    return repr(value) if isinstance(value, float) else str(value)

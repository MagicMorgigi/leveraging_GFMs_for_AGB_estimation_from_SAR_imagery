"""Tile IDs of the data sets, read from the split lists in ``data/splits/``."""

from __future__ import annotations

import csv
from pathlib import Path

from gfm_agb.config import repo_root
from gfm_agb.data import DataError

SETS: tuple[str, ...] = ("train-100", "train-10", "train-5", "train-1", "val", "test")

# set -> (file, value of the "split" column or None if the file has no such column)
_FILES: dict[str, tuple[str, str | None]] = {
    "train-100": ("train_val_split_file_ids.csv", "train"),
    "train-10": ("train_subset_10_file_ids.csv", None),
    "train-5": ("train_subset_5_file_ids.csv", None),
    "train-1": ("train_subset_1_file_ids.csv", None),
    "val": ("train_val_split_file_ids.csv", "val"),
    "test": ("test_split_file_ids.csv", None),
}


def splits_dir(root: Path | None = None) -> Path:
    return (root if root is not None else repo_root()) / "data" / "splits"


def train_set(data_volume: int) -> str:
    return f"train-{data_volume}"


def tile_ids(set_name: str, root: Path | None = None) -> list[str]:
    """Return the tile IDs of a set in the order of its split list."""
    if set_name not in _FILES:
        raise DataError(f"Unknown set '{set_name}', expected one of: {', '.join(SETS)}.")
    file_name, split = _FILES[set_name]
    path = splits_dir(root) / file_name
    try:
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except FileNotFoundError as exc:
        raise DataError(f"Split list not found: {path}") from exc
    if split is None:
        return [row["ID"] for row in rows]
    return [row["ID"] for row in rows if row["split"] == split]


def check_split_lists(root: Path | None = None) -> list[str]:
    """Return a list of problems (empty if the split lists are consistent)."""
    ids = {name: tile_ids(name, root) for name in SETS}
    problems = [
        f"{name}: {len(values) - len(set(values))} duplicate ID(s)"
        for name, values in ids.items()
        if len(values) != len(set(values))
    ]
    sets = {name: set(values) for name, values in ids.items()}
    for small, large in (("train-1", "train-5"), ("train-5", "train-10"), ("train-10", "train-100")):
        outside = sets[small] - sets[large]
        if outside:
            problems.append(f"{small}: {len(outside)} ID(s) not contained in {large}")
    for a, b in (("train-100", "val"), ("train-100", "test"), ("val", "test")):
        shared = sets[a] & sets[b]
        if shared:
            problems.append(f"{a} and {b} share {len(shared)} ID(s)")
    return problems

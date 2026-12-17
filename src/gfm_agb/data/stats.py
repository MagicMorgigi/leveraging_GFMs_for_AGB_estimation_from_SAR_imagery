"""Standardisation statistics of the training sets (``data/stats/``).

Mean and standard deviation per input channel, computed over all pixels of the
training tiles of one data volume. Values are float32.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from gfm_agb import constants
from gfm_agb.config import DATA_VOLUMES, repo_root
from gfm_agb.data import DataError

_KEYS = {"data_volume", "n_files", "n_pixels_per_channel", "mean", "std"}


@dataclass(frozen=True)
class ChannelStats:
    data_volume: int
    n_files: int
    n_pixels_per_channel: int
    mean: tuple[float, ...]
    std: tuple[float, ...]


def stats_path(data_volume: int, root: Path | None = None) -> Path:
    return (root if root is not None else repo_root()) / "data" / "stats" / f"train_{data_volume}.json"


def load_stats(data_volume: int, root: Path | None = None) -> ChannelStats:
    if data_volume not in DATA_VOLUMES:
        raise DataError(f"data_volume must be one of {DATA_VOLUMES}, got {data_volume}.")
    path = stats_path(data_volume, root)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DataError(f"Statistics file not found: {path}") from exc
    if not isinstance(data, dict) or set(data) != _KEYS:
        raise DataError(f"{path}: expected exactly the keys {sorted(_KEYS)}.")
    stats = ChannelStats(
        data_volume=data["data_volume"],
        n_files=data["n_files"],
        n_pixels_per_channel=data["n_pixels_per_channel"],
        mean=tuple(float(v) for v in data["mean"]),
        std=tuple(float(v) for v in data["std"]),
    )
    if stats.data_volume != data_volume:
        raise DataError(f"{path}: data_volume is {stats.data_volume}, expected {data_volume}.")
    if len(stats.mean) != constants.IN_CHANNELS or len(stats.std) != constants.IN_CHANNELS:
        raise DataError(f"{path}: mean and std need {constants.IN_CHANNELS} values each.")
    if min(stats.std) <= 0:
        raise DataError(f"{path}: std must be positive.")
    if stats.n_pixels_per_channel != stats.n_files * constants.TILE_SIZE_PX**2:
        raise DataError(f"{path}: n_pixels_per_channel does not match n_files.")
    return stats

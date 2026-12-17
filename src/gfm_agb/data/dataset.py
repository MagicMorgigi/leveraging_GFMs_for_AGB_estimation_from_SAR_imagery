"""Sentinel-1 tiles and AGB label maps of one set, as model inputs and targets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

from gfm_agb import constants
from gfm_agb.data import DataError
from gfm_agb.data.archives import extracted_dir, load_data_config
from gfm_agb.data.splits import tile_ids
from gfm_agb.data.stats import ChannelStats

# BioMassters S1 files: VV and VH of the ascending orbit, then of the descending orbit.
S1_BANDS = 4
_TILE = (constants.TILE_SIZE_PX, constants.TILE_SIZE_PX)


def read_s1(path: Path | str) -> np.ndarray:
    """Return VV, VH (ascending orbit, dB) and VV - VH as float32 array [3, H, W]."""
    bands = tifffile.imread(path)
    if bands.shape != (*_TILE, S1_BANDS):
        raise DataError(f"{path}: expected shape {(*_TILE, S1_BANDS)}, got {bands.shape}.")
    vv = bands[..., 0].astype(np.float32)
    vh = bands[..., 1].astype(np.float32)
    return np.stack([vv, vh, vv - vh], axis=0)


def read_label(path: Path | str) -> np.ndarray:
    """Return the AGB map (t per pixel) as float32 array [1, H, W]."""
    label = tifffile.imread(path)
    if label.shape != _TILE:
        raise DataError(f"{path}: expected shape {_TILE}, got {label.shape}.")
    return label.astype(np.float32)[np.newaxis]


def files_by_id(folder: Path, suffix: str) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in sorted(folder.rglob(f"*{suffix}")):
        tile_id = path.name[: -len(suffix)]
        if tile_id in found:
            raise DataError(f"Tile {tile_id} occurs more than once in {folder}.")
        found[tile_id] = path
    return found



def label_files(set_name: str, data_dir: Path, root: Path | None = None) -> dict[str, Path]:
    """Label files of a set by tile ID. Only the label archive of the set is needed."""
    (archive,) = load_data_config(root).select([set_name], labels_only=True)
    folder = extracted_dir(archive, data_dir)
    if not folder.is_dir():
        raise DataError(
            f"{folder} not found. Run 'gfm-agb data fetch {set_name} --labels-only' first."
        )
    found = files_by_id(folder, constants.LABEL_FILE_SUFFIX)
    if sorted(found) != sorted(tile_ids(set_name, root)):
        raise DataError(f"The files in {folder} do not match the split list of '{set_name}'. "
                        "Run 'gfm-agb data verify' for details.")
    return found

class BiomassDataset(Dataset):
    """Items ``(sar [3, H, W], label [1, H, W], valid_mask [1, H, W], tile_id)``.

    ``sar`` is standardised with ``stats`` if given. Tiles are ordered by ID.
    """

    def __init__(
        self,
        set_name: str,
        data_dir: Path,
        stats: ChannelStats | None = None,
        root: Path | None = None,
    ):
        archives = load_data_config(root).select([set_name])
        folders = {a.content: extracted_dir(a, data_dir) for a in archives}
        for folder in folders.values():
            if not folder.is_dir():
                raise DataError(
                    f"{folder} not found. Run 'gfm-agb data fetch {set_name}' first."
                )
        s1 = files_by_id(folders["s1"], constants.SAR_FILE_SUFFIX)
        labels = files_by_id(folders["agb"], constants.LABEL_FILE_SUFFIX)
        expected = sorted(tile_ids(set_name, root))
        if sorted(s1) != expected or sorted(labels) != expected:
            raise DataError(
                f"The files in {data_dir} do not match the split list of '{set_name}'. "
                "Run 'gfm-agb data verify' for details."
            )
        self.set_name = set_name
        self.items = [(tile_id, s1[tile_id], labels[tile_id]) for tile_id in expected]
        self.mean = self.std = None
        if stats is not None:
            self.mean = torch.tensor(stats.mean, dtype=torch.float32).view(-1, 1, 1)
            self.std = torch.tensor(stats.std, dtype=torch.float32).view(-1, 1, 1)

    def __len__(self) -> int:
        return len(self.items)

    def tile_ids(self) -> list[str]:
        return [tile_id for tile_id, _, _ in self.items]

    def __getitem__(self, index: int):
        tile_id, s1_path, label_path = self.items[index]
        sar = torch.from_numpy(read_s1(s1_path))
        if self.mean is not None:
            # The epsilon only matters for a channel with zero spread.
            sar = (sar - self.mean) / (self.std + 1e-8)
        label = torch.from_numpy(read_label(label_path))
        valid_mask = torch.ones_like(label, dtype=torch.bool)
        return sar, label, valid_mask, tile_id

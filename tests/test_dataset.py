from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch

from gfm_agb.config import repo_root
from gfm_agb.data import DataError
from gfm_agb.data.dataset import BiomassDataset, read_label, read_s1
from gfm_agb.data.stats import ChannelStats

IDS = ["0a0a0a0a", "1b1b1b1b", "2c2c2c2c"]


def write_s1(path: Path, seed: int) -> np.ndarray:
    # Same layout as the BioMassters files: 4 bands in the last axis, float32.
    bands = np.random.default_rng(seed).normal(-12, 3, (256, 256, 4)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, bands, photometric="minisblack", planarconfig="contig")
    return bands


def write_label(path: Path, seed: int) -> np.ndarray:
    label = np.random.default_rng(seed).uniform(0, 400, (256, 256)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, label)
    return label


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    """A repository copy whose train-1 split list contains only IDS."""
    root = tmp_path / "repo"
    shutil.copytree(repo_root() / "configs", root / "configs")
    shutil.copytree(repo_root() / "data" / "splits", root / "data" / "splits")
    (root / "data" / "splits" / "train_subset_1_file_ids.csv").write_text(
        "ID\n" + "\n".join(reversed(IDS)) + "\n", encoding="utf-8"
    )
    return root


def fill_data_dir(data_dir: Path, ids: list[str]) -> None:
    for k, tile_id in enumerate(ids):
        write_s1(data_dir / "s1_train_1" / f"{tile_id}_S1_10.tif", k)
        write_label(data_dir / "labels_train_1" / "sub" / f"{tile_id}_agbm.tif", k)


def test_read_s1_channels(tmp_path: Path) -> None:
    bands = write_s1(tmp_path / "x_S1_10.tif", 0)
    sar = read_s1(tmp_path / "x_S1_10.tif")
    assert sar.shape == (3, 256, 256) and sar.dtype == np.float32
    np.testing.assert_array_equal(sar[0], bands[..., 0])
    np.testing.assert_array_equal(sar[1], bands[..., 1])
    np.testing.assert_array_equal(sar[2], bands[..., 0] - bands[..., 1])


def test_read_label(tmp_path: Path) -> None:
    label = write_label(tmp_path / "x_agbm.tif", 0)
    np.testing.assert_array_equal(read_label(tmp_path / "x_agbm.tif"), label[np.newaxis])


def test_unexpected_s1_layout_is_rejected(tmp_path: Path) -> None:
    tifffile.imwrite(tmp_path / "x_S1_10.tif", np.zeros((256, 256, 2), np.float32))
    with pytest.raises(DataError, match="expected shape"):
        read_s1(tmp_path / "x_S1_10.tif")


def test_dataset_items(root: Path, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    fill_data_dir(data_dir, IDS)
    stats = ChannelStats(1, 1, 65536, mean=(-10.0, -15.0, 5.0), std=(2.0, 4.0, 1.0))
    dataset = BiomassDataset("train-1", data_dir, stats=stats, root=root)

    assert len(dataset) == 3
    assert dataset.tile_ids() == sorted(IDS)
    sar, label, valid_mask, tile_id = dataset[1]
    assert tile_id == IDS[1]
    raw = torch.from_numpy(read_s1(data_dir / "s1_train_1" / f"{IDS[1]}_S1_10.tif"))
    mean = torch.tensor(stats.mean).view(3, 1, 1)
    std = torch.tensor(stats.std).view(3, 1, 1)
    torch.testing.assert_close(sar, (raw - mean) / (std + 1e-8), rtol=0, atol=0)
    assert label.shape == (1, 256, 256) and valid_mask.all()


def test_dataset_without_stats_returns_raw_values(root: Path, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    fill_data_dir(data_dir, IDS)
    sar, *_ = BiomassDataset("train-1", data_dir, root=root)[0]
    expected = read_s1(data_dir / "s1_train_1" / f"{IDS[0]}_S1_10.tif")
    np.testing.assert_array_equal(sar.numpy(), expected)


def test_dataset_rejects_incomplete_data(root: Path, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    fill_data_dir(data_dir, IDS[:2])
    with pytest.raises(DataError, match="do not match the split list"):
        BiomassDataset("train-1", data_dir, root=root)


def test_dataset_needs_fetched_data(root: Path, tmp_path: Path) -> None:
    with pytest.raises(DataError, match="gfm-agb data fetch train-1"):
        BiomassDataset("train-1", tmp_path / "empty", root=root)

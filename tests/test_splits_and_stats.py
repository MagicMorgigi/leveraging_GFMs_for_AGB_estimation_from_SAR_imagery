from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from gfm_agb.config import repo_root
from gfm_agb.data import DataError
from gfm_agb.data.splits import SETS, check_split_lists, tile_ids, train_set
from gfm_agb.data.stats import load_stats

# Tab. 3.1 and Sect. 3.1 of the thesis
EXPECTED_COUNTS = {
    "train-100": 6952,
    "train-10": 695,
    "train-5": 347,
    "train-1": 69,
    "val": 1737,
    "test": 2773,
}


@pytest.mark.parametrize("set_name", SETS)
def test_tile_counts(set_name: str) -> None:
    assert len(tile_ids(set_name)) == EXPECTED_COUNTS[set_name]


def test_tile_ids_are_8_hex_characters() -> None:
    for set_name in SETS:
        assert all(re.fullmatch(r"[0-9a-f]{8}", i) for i in tile_ids(set_name))


def test_split_lists_are_consistent() -> None:
    assert check_split_lists() == []


def test_inconsistent_split_list_is_reported(tmp_path: Path) -> None:
    shutil.copytree(repo_root() / "data" / "splits", tmp_path / "data" / "splits")
    subset = tmp_path / "data" / "splits" / "train_subset_1_file_ids.csv"
    val_id = tile_ids("val")[0]
    subset.write_text(subset.read_text(encoding="utf-8") + val_id + "\n", encoding="utf-8")
    problems = check_split_lists(tmp_path)
    assert "train-1: 1 ID(s) not contained in train-5" in problems


def test_unknown_set() -> None:
    with pytest.raises(DataError, match="Unknown set"):
        tile_ids("train-50")


@pytest.mark.parametrize("volume", [100, 10, 5, 1])
def test_stats_match_split_lists(volume: int) -> None:
    stats = load_stats(volume)
    assert stats.n_files == len(tile_ids(train_set(volume)))
    assert stats.n_pixels_per_channel == stats.n_files * 256 * 256


def test_stats_values_are_plausible() -> None:
    # Channel order VV, VH, VV - VH (dB): VH is weaker than VV, so the
    # difference channel is positive.
    for volume in (100, 10, 5, 1):
        mean = load_stats(volume).mean
        assert mean[1] < mean[0] < 0 < mean[2]


def test_stats_file_with_wrong_volume(tmp_path: Path) -> None:
    stats_dir = tmp_path / "data" / "stats"
    stats_dir.mkdir(parents=True)
    shutil.copy(repo_root() / "data" / "stats" / "train_10.json", stats_dir / "train_5.json")
    with pytest.raises(DataError, match="data_volume is 10"):
        load_stats(5, tmp_path)

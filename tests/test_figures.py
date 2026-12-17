from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import tifffile

from gfm_agb.cli import main
from gfm_agb.config import repo_root
from gfm_agb.data import DataError
from gfm_agb.figures import label_distribution as fig33
from gfm_agb.figures.training_curves import plot_training_curves, read_history
from gfm_agb.results import default_results_dir, run_dir

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_training_curves(tmp_path: Path) -> None:
    history = run_dir(default_results_dir(), "mlp_1") / "training_history.csv"
    epochs, train_mse, val_mse = read_history(history)
    assert epochs[0] == 1 and len(epochs) == len(train_mse) == len(val_mse)
    out = plot_training_curves(history, "MLP, 1%", tmp_path / "sub" / "mlp_1.png")
    assert out.read_bytes().startswith(PNG_SIGNATURE)


def test_cli_curves(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["curves", "--run", "unet_100", "lp_1", "--output-dir", str(tmp_path)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lp_1.png", "unet_100.png"]
    assert main(["curves", "--run", "lp_1", "--results-dir", str(tmp_path / "none"),
                 "--output-dir", str(tmp_path)]) == 1
    assert "lp_1: skipped" in capsys.readouterr().out


def test_stored_training_curves_cover_all_runs() -> None:
    folder = repo_root() / "results" / "figures" / "training_curves"
    runs = {p.name for p in (default_results_dir() / "runs").iterdir()}
    assert {p.stem for p in folder.glob("*.png")} == runs


# Fig. 3.3 with small synthetic label sets: two tiles per set.
IDS = {"train-100": ["aa000001", "aa000002"], "val": ["bb000001", "bb000002"],
       "test": ["cc000001", "cc000002"]}
FOLDERS = {"train-100": "labels_train_100", "val": "labels_val", "test": "labels_test"}


@pytest.fixture()
def synthetic(tmp_path: Path) -> tuple[Path, Path, np.ndarray]:
    root = tmp_path / "repo"
    shutil.copytree(repo_root() / "configs", root / "configs")
    splits = root / "data" / "splits"
    splits.mkdir(parents=True)
    rows = [f"{i},train" for i in IDS["train-100"]] + [f"{i},val" for i in IDS["val"]]
    (splits / "train_val_split_file_ids.csv").write_text(
        "ID,split\n" + "\n".join(rows) + "\n", encoding="utf-8")
    (splits / "test_split_file_ids.csv").write_text(
        "ID\n" + "\n".join(IDS["test"]) + "\n", encoding="utf-8")
    data_dir = tmp_path / "data"
    rng = np.random.default_rng(0)
    tiles = []
    for set_name, ids in IDS.items():
        for tile_id in ids:
            tile = rng.gamma(1.2, 50.0, size=(256, 256)).astype(np.float32)
            tile[rng.random((256, 256)) < 0.25] = 0.0
            path = data_dir / FOLDERS[set_name] / f"{tile_id}_agbm.tif"
            path.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(path, tile)
            tiles.append(tile)
    tiles[0][0, :3] = -1.0
    tifffile.imwrite(data_dir / "labels_train_100" / "aa000001_agbm.tif", tiles[0])
    return root, data_dir, np.concatenate([t.ravel() for t in tiles])


def test_label_statistics(synthetic: tuple[Path, Path, np.ndarray]) -> None:
    root, data_dir, all_values = synthetic
    files = fig33.label_files(data_dir, root)
    assert len(files) == 6
    values, n_negative = fig33.load_values(files)
    assert n_negative == 3
    reference = all_values[all_values >= 0]
    stats = fig33.compute_stats(values, len(files), n_negative)
    v = stats.values
    assert v["n_pixels"] == reference.size
    assert v["min_t"] == 0.0 and v["max_t"] == float(reference.max())
    assert v["mean_t"] == float(np.mean(reference))
    assert v["median_t"] == float(np.median(reference))
    assert v["std_t"] == pytest.approx(float(np.std(reference.astype(np.float64))), rel=1e-9)
    assert v["zero_share_pct"] == pytest.approx(np.mean(reference == 0) * 100)
    expected = np.percentile(reference, fig33.PERCENTILES)
    assert [v[f"p{p}_t"] for p in fig33.PERCENTILES] == [float(x) for x in expected]
    assert v["share_up_to_400t_pct"] == pytest.approx(np.mean(reference <= 400) * 100)
    counts, edges = np.histogram(reference, bins=fig33.BINS)
    assert np.array_equal(stats.counts, counts) and np.array_equal(stats.edges, edges)


def test_comparison_with_the_thesis() -> None:
    stats = fig33.LabelStats(n_files=11462, n_negative=0)
    stats.values.update({"n_pixels": 751_173_632, "min_t": 0.0, "max_t": 12905.31,
                         "mean_t": 63.4649, "median_t": 45.55, "std_t": 70.0,
                         "zero_share_pct": 27.734, "share_up_to_5t_pct": 30.51,
                         "share_up_to_300t_pct": 98.9, "share_up_to_400t_pct": 99.77,
                         "p90_t": 157.41, "p99_t": 306.2, "p99.9_t": 427.6})
    result = {name: equal for name, _, _, equal in fig33.compare_with_thesis(stats)}
    assert result["mean_t"] and result["max_t"] and result["share_up_to_400t_pct"]
    assert result["p99_t"] is False
    assert result["std_t"] is None and result["share_up_to_300t_pct"] is None
    assert "differs" in fig33.report(stats)


def test_cli_figure_3_3(synthetic: tuple[Path, Path, np.ndarray], tmp_path: Path,
                        monkeypatch: pytest.MonkeyPatch,
                        capsys: pytest.CaptureFixture[str]) -> None:
    root, data_dir, _ = synthetic
    monkeypatch.setenv("GFM_AGB_ROOT", str(root))
    out = tmp_path / "out"
    # The synthetic values differ from the thesis.
    assert main(["figure", "3.3", "--data-dir", str(data_dir), "--output-dir", str(out)]) == 1
    assert (out / "figure_3_3.png").read_bytes().startswith(PNG_SIGNATURE)
    assert (out / "figure_3_3.pdf").read_bytes().startswith(b"%PDF")
    assert "n_pixels" in (out / "figure_3_3_stats.txt").read_text(encoding="utf-8")
    assert "Differs from Fig. 3.3" in capsys.readouterr().out


def test_figure_3_3_needs_the_labels(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="--labels-only"):
        fig33.label_files(tmp_path)

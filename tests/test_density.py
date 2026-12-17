from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np
import pytest

from gfm_agb import cli
from gfm_agb.config import ConfigError, repo_root
from gfm_agb.data import DataError
from gfm_agb.evaluation.evaluate import predictions_path
from gfm_agb.evaluation.regression_stats import COLUMNS, regression_stats
from gfm_agb.figures import density
from test_dataset import write_label, write_s1

TILES = ["c3c3c3c3", "a1a1a1a1", "b2b2b2b2"]
RUN_IDS = [f"{model}_{volume}" for volume, model in density.FIGURE_RUNS]


def _arrays(n: int = 20_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y_true = (rng.gamma(1.2, 55, n)).astype(np.float32)
    y_pred = (0.5 * y_true + 30 + rng.normal(0, 30, n)).astype(np.float32)
    return y_true, y_pred


def test_grid_has_the_size_of_fig_4_4(tmp_path: Path) -> None:
    y_true, y_pred = _arrays()
    panels, files, info = density.plot_grid(y_true, lambda run_id: y_pred, tmp_path,
                                            log=lambda m: None)
    assert [p.run_id for p in panels] == RUN_IDS
    assert [f.name for f in files] == ["figure_4_4.pdf", "figure_4_4.png"]
    # Size printed by the notebook that made the figure: 6.063 x 8.051 in, main plots 1.318 in.
    assert (round(info["width_in"], 3), round(info["height_in"], 3)) == (6.063, 8.051)
    assert round(info["main_in"], 3) == 1.318
    expected = regression_stats(y_true, y_pred)
    assert panels[0].stats == expected
    assert info["max_hex"] == max(p.max_hex for p in panels) > 0


def test_single_plot_sizes_and_scales(tmp_path: Path) -> None:
    y_true, y_pred = _arrays()
    panel, files, info = density.plot_single(y_true, y_pred, "lp", 1, tmp_path)
    assert [f.name for f in files] == ["density_lp_1.pdf", "density_lp_1.png"]
    assert info["width_in"] * 25.4 == pytest.approx(density.single_width_mm())
    assert info["main_in"] == pytest.approx(density.main_plot_size())
    assert (info["max_hex"], info["max_count"]) == (density.FIG_4_4_MAX_HEX,
                                                    density.FIG_4_4_MAX_COUNT)
    _, _, info = density.plot_single(y_true, y_pred, "lp", 1, tmp_path, width_mm=120,
                                     own_scale=True)
    assert info["width_in"] * 25.4 == pytest.approx(120)
    assert info["max_hex"] == panel.max_hex
    with pytest.raises(ConfigError, match="at least"):
        density.plot_single(y_true, y_pred, "lp", 1, tmp_path, width_mm=30)


def test_predictions_are_checked(tmp_path: Path) -> None:
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    np.save(pred_dir / "lp_1.npy", np.zeros((3, 256, 256), dtype=np.float32))
    assert density.check_predictions(tmp_path, ["lp_1", "mlp_1"], TILES) == ["mlp_1"]
    (pred_dir / "test_tile_ids.txt").write_text("\n".join(TILES[::-1]), encoding="utf-8")
    with pytest.raises(DataError, match="does not match"):
        density.check_predictions(tmp_path, ["lp_1"], TILES)
    assert density.load_predictions(tmp_path, "lp_1", 3 * 256 * 256).shape == (3 * 256 * 256,)
    with pytest.raises(DataError, match="float32"):
        density.load_predictions(tmp_path, "lp_1", 10)


@pytest.fixture()
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Repository copy with 3 test tiles and an evaluation folder with predictions."""
    root = tmp_path / "repo"
    for part in ("configs", "data/splits", "data/stats"):
        shutil.copytree(repo_root() / part, root / part)
    (root / "data" / "splits" / "test_split_file_ids.csv").write_text(
        "ID\n" + "\n".join(TILES) + "\n", encoding="utf-8")
    for k, tile in enumerate(TILES):
        write_s1(root / "data" / "biomassters" / "s1_test" / f"{tile}_S1_10.tif", k)
        write_label(root / "data" / "biomassters" / "labels_test" / f"{tile}_agbm.tif", 10 + k)
    rng = np.random.default_rng(0)
    for run_id in RUN_IDS:
        path = predictions_path(root / "outputs", run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, (rng.random((3, 256, 256)) * 300).astype(np.float32))
    (root / "outputs" / "predictions" / "test_tile_ids.txt").write_text(
        "\n".join(sorted(TILES)) + "\n", encoding="utf-8")
    monkeypatch.setenv("GFM_AGB_ROOT", str(root))
    return root


def test_cli_density(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["density", "--model", "mlp", "--volume", "5"]) == 0
    out_dir = repo / "outputs" / "figures"
    assert {p.name for p in out_dir.iterdir()} == {"density_mlp_5.pdf", "density_mlp_5.png",
                                                   "density_mlp_5.csv"}
    with (out_dir / "density_mlp_5.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == COLUMNS
    assert rows[0]["run_id"] == "mlp_5" and rows[0]["n_pixels"] == str(3 * 256 * 256)
    assert "Written:" in capsys.readouterr().out


def test_cli_figure_4_4(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    predictions_path(repo / "outputs", "lp_10").unlink()
    assert cli.main(["figure", "4.4"]) == 1
    assert "Run 'gfm-agb evaluate --run lp_10' first." in capsys.readouterr().out
    np.save(predictions_path(repo / "outputs", "lp_10"), np.ones((3, 256, 256), np.float32))
    assert cli.main(["figure", "4.4"]) == 0
    out = capsys.readouterr().out
    assert "Maximum per histogram bin" in out and "mlp_1" in out
    assert (repo / "outputs" / "figures" / "figure_4_4.pdf").is_file()

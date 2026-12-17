from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from gfm_agb import cli
from gfm_agb.config import ConfigError, load_run, repo_root
from gfm_agb.data import DataError
from gfm_agb.data.archives import sha256_of
from gfm_agb.data.dataset import BiomassDataset, label_files
from gfm_agb.data.splits import tile_ids
from gfm_agb.data.stats import load_stats
from gfm_agb.evaluation import evaluate as ev
from gfm_agb.figures import agb_maps, tiles_preview
from gfm_agb.models import anysat
from gfm_agb.models.factory import build_model, set_mode, trainable_module
from gfm_agb.training.checkpoint import save_best_model
from test_dataset import write_label, write_s1
from test_evaluation import FeatureEncoder

TILES = ["c3c3c3c3", "a1a1a1a1", "b2b2b2b2"]
# Drawn with seed 0 from the test set in the notebook that chose the tiles of the thesis.
NOTEBOOK_PREVIEW = ["10503c4c", "34fab9a9", "35497930", "532b7f55", "6301196c", "6b5ff8ab",
                    "74191a54", "89370277", "94b59af5", "9af4f59a", "9ff77d21", "b51aeedc",
                    "b7cbc116", "bf5b5388", "c29cdc40", "dd2a9ba2"]


@pytest.fixture()
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ev.Paths:
    """A repository copy with 3 test tiles and checkpoints of all LP and MLP runs."""
    root = tmp_path / "repo"
    for part in ("configs", "data/splits", "data/stats"):
        shutil.copytree(repo_root() / part, root / part)
    (root / "data" / "splits" / "test_split_file_ids.csv").write_text(
        "ID\n" + "\n".join(TILES) + "\n", encoding="utf-8")
    data_dir = tmp_path / "data"
    for k, tile in enumerate(TILES):
        write_s1(data_dir / "s1_test" / f"{tile}_S1_10.tif", k)
        write_label(data_dir / "labels_test" / f"{tile}_agbm.tif", 10 + k)
    paths = ev.Paths.default(root=root, data_dir=data_dir, checkpoint_dir=tmp_path / "checkpoints")
    paths.checkpoint_dir.mkdir()
    torch.manual_seed(0)
    sums = {}
    for model in ("lp", "mlp"):
        for volume in (100, 10, 5, 1):
            run_id = f"{model}_{volume}"
            path = paths.checkpoint_dir / f"{run_id}.pt"
            save_best_model(path, build_model(load_run(run_id, root), FeatureEncoder()), volume,
                            {"mse": 1.0, "rmse": 1.0, "mae": 1.0, "r2": 0.0}, 1.0)
            sums[run_id] = sha256_of(path)
    models_yaml = root / "configs" / "models.yaml"
    config = yaml.safe_load(models_yaml.read_text(encoding="utf-8"))
    config["sha256"].update(sums)
    models_yaml.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(anysat, "is_fetched", lambda cache_dir: True)
    monkeypatch.setattr(anysat, "load_encoder", lambda *args, **kwargs: FeatureEncoder())
    return paths


def _predict(paths: ev.Paths, plan: agb_maps.Plan) -> tuple[list, dict, agb_maps.Predictions]:
    runs = [load_run(run_id, paths.root) for run_id in plan.run_ids]
    assert ev.missing_files(runs, paths, with_val=False) == []
    setups = ev.run_setups(runs, allow_fallback=True)
    return runs, setups, agb_maps.predict(plan, runs, setups, paths, log=lambda m: None)


def test_plans_of_the_three_layouts() -> None:
    plan = agb_maps.FIGURES["4.1"]()
    assert plan.base == "figure_4_1" and plan.title == "U-Net"
    assert plan.columns == ("Target", "100%", "10%", "5%", "1%")
    assert plan.tile_ids == list(agb_maps.FIGURE_TILES)
    assert plan.run_ids == ["unet_100", "unet_10", "unet_5", "unet_1"]
    assert plan.axis_label == "BioMassters Tile ID" and not plan.shared_scale

    plan = agb_maps.by_model(5, ["a", "b"], ["mlp", "target"], transpose=True)
    assert plan.base == "agb_maps_by_model_5_a_b_T"
    assert plan.title == "5% Training Data Volume" and plan.columns == ("MLP", "Target")
    assert plan.rows[1] == ("b", (("b", "mlp_5"), ("b", None)))

    plan = agb_maps.by_tile("x", ["target", "lp"], ["1", "100"])
    assert plan.base == "agb_maps_by_tile_x" and plan.title == "Tile x" and plan.shared_scale
    assert [label for label, _ in plan.rows] == ["1%", "100%"]
    assert plan.run_ids == ["lp_1", "lp_100"]

    assert agb_maps.by_volume("mlp", ["d", "e"]).base == "agb_maps_by_volume_mlp_d_e"
    with pytest.raises(ConfigError, match="duplicates"):
        agb_maps.by_volume("lp", ["a", "a"])
    with pytest.raises(ConfigError, match="unknown"):
        agb_maps.by_model(1, order=["target", "100"])


def test_tiles_of_the_figures_are_test_tiles() -> None:
    test_ids = set(tile_ids("test"))
    assert set(agb_maps.FIGURE_TILES) <= test_ids
    agb_maps.check_plan(agb_maps.FIGURES["4.3"]())
    with pytest.raises(DataError, match="ffffffff"):
        agb_maps.check_plan(agb_maps.by_tile("ffffffff"))


def test_predictions_are_those_of_the_models(repo: ev.Paths) -> None:
    plan = agb_maps.by_tile("b2b2b2b2", ["target", "lp", "mlp"], ["1", "100"])
    _, _, predictions = _predict(repo, plan)
    for run_id in ("lp_1", "mlp_100"):
        cfg = load_run(run_id, repo.root)
        model = build_model(cfg, FeatureEncoder())
        state = torch.load(repo.checkpoint_dir / f"{run_id}.pt", weights_only=True)
        trainable_module(model).load_state_dict(state["model_state"])
        set_mode(model, False)
        dataset = BiomassDataset("test", repo.data_dir, load_stats(cfg.data_volume, repo.root),
                                 repo.root)
        sar, label, _, _ = dataset[dataset.tile_ids().index("b2b2b2b2")]
        with torch.no_grad():
            expected = model(sar.unsqueeze(0))[0, 0].numpy()
        np.testing.assert_allclose(predictions.maps[("b2b2b2b2", run_id)], expected, rtol=1e-6)
        np.testing.assert_array_equal(predictions.targets["b2b2b2b2"], label[0].numpy())
    assert predictions.best_epochs == {"lp_1": 1, "mlp_1": 1, "lp_100": 100, "mlp_100": 100}


def test_figure_files(repo: ev.Paths, tmp_path: Path) -> None:
    plan = agb_maps.by_volume("lp", TILES[:2], ["target", "100", "1"])
    runs, setups, predictions = _predict(repo, plan)
    maps = agb_maps.maps_by_row(plan, predictions)
    ranges = agb_maps.value_ranges(plan, maps)
    assert ranges.splitlines()[1].startswith(TILES[0])
    layout, warnings, files = agb_maps.render(plan, maps, tmp_path / "figures")
    assert [f.name for f in files] == [f"{plan.base}.pdf", f"{plan.base}.png"]
    assert warnings == []
    with Image.open(files[1]) as png:
        assert png.size[0] == int(154 / 25.4 * 600)
    info = agb_maps.info_text(plan, runs, setups, predictions, ranges, layout, repo.root)
    assert "lp_100       : best epoch 100, fp32, FlashAttention: replica" in info
    assert "no CUDA GPU: fp32 on the CPU" in info and "=== Environment ===" in info


@pytest.mark.parametrize("transpose", [False, True])
def test_layouts_fill_the_text_width(tmp_path: Path, transpose: bool) -> None:
    rng = np.random.default_rng(0)
    for plan in (agb_maps.by_volume("unet", transpose=transpose),
                 agb_maps.by_tile("2ad72c74", transpose=transpose)):
        maps = [[rng.random((256, 256), dtype=np.float32) * 400 for _ in row]
                for _, row in plan.rows]
        layout, warnings, _ = agb_maps.render(plan, maps, tmp_path)
        assert layout["width_mm"] == 154.0 and warnings == []
        assert layout["height_mm"] < agb_maps.TEXT_HEIGHT_MM


def test_cli_stops_if_files_are_missing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["figure", "4.1", "--data-dir", str(tmp_path / "data"),
                     "--checkpoint-dir", str(tmp_path / "ckpt"), "--output-dir", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert code == 1
    assert "gfm-agb data fetch test" in out
    assert "gfm-agb models fetch --run unet_100 unet_10 unet_5 unet_1" in out
    assert not (tmp_path / "out").exists()
    assert cli.main(["agb-maps", "by-tile", "--tile", "ffffffff"]) == 2


def test_tiles_preview_draws_the_tiles_of_the_notebook() -> None:
    assert tiles_preview.draw(16, 0) == NOTEBOOK_PREVIEW


def test_tiles_preview_plot(repo: ev.Paths, tmp_path: Path) -> None:
    files = label_files("test", repo.data_dir, repo.root)
    ids = tiles_preview.draw(16, 3, repo.root)
    assert ids == sorted(TILES)
    path = tiles_preview.plot(ids, files, 3, len(TILES), tmp_path)
    assert path.name == "tiles_preview_seed3.png" and path.stat().st_size > 0
    shutil.rmtree(repo.data_dir / "labels_test")
    with pytest.raises(DataError, match="data fetch test --labels-only"):
        label_files("test", repo.data_dir, repo.root)

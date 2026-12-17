from __future__ import annotations

import csv
import shutil
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from gfm_agb import cli
from gfm_agb.config import load_run, repo_root
from gfm_agb.evaluation import comparison
from gfm_agb.evaluation import evaluate as ev
from gfm_agb.models import anysat
from gfm_agb.results import default_results_dir, read_test_metrics, run_dir
from gfm_agb.training import trainer
from gfm_agb.training.sampler import ShuffleSampler
from test_dataset import write_label, write_s1
from test_evaluation import FeatureEncoder

TRAIN_IDS = ["f6f6f6f6", "a7a7a7a7", "b8b8b8b8", "c9c9c9c9", "d0d0d0d0"]
VAL_IDS = ["e5e5e5e5", "d4d4d4d4"]
TEST_IDS = ["c3c3c3c3", "a1a1a1a1"]
EPOCHS = 4


def _orders(loader: DataLoader, epochs: int) -> list[list[int]]:
    return [[int(i) for (batch,) in loader for i in batch] for _ in range(epochs)]


@pytest.mark.parametrize("num_workers", [0, 1])
def test_sampler_draws_like_the_notebook_dataloader(num_workers: int) -> None:
    data = TensorDataset(torch.arange(10))
    notebook = DataLoader(data, batch_size=3, shuffle=True, num_workers=1,
                          persistent_workers=True, generator=torch.Generator().manual_seed(42))
    ours = DataLoader(data, batch_size=3, sampler=ShuffleSampler(10, 42),
                      num_workers=num_workers, persistent_workers=num_workers > 0)
    expected = _orders(notebook, 4)
    assert len({tuple(order) for order in expected}) == 4
    assert _orders(ours, 4) == expected


def test_sampler_continues_from_its_state() -> None:
    sampler = ShuffleSampler(10, 42)
    expected = [list(sampler) for _ in range(4)]
    first = ShuffleSampler(10, 42)
    orders = [list(first) for _ in range(2)]
    resumed = ShuffleSampler(10, 7)
    resumed.load_state_dict(first.state_dict())
    orders += [list(resumed) for _ in range(2)]
    assert orders == expected


class DropoutNet(nn.Module):
    """Small stand-in for the U-Net, with dropout so that the random state matters."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Dropout(0.5),
                                 nn.Conv2d(4, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@pytest.fixture()
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ev.Paths:
    """A repository copy with small train-1, val and test sets and runs of 4 epochs."""
    root = tmp_path / "repo"
    for part in ("configs", "data/splits", "data/stats"):
        shutil.copytree(repo_root() / part, root / part)
    for run_id in ("unet_1", "lp_1"):
        shutil.copytree(run_dir(default_results_dir(), run_id), run_dir(root / "results", run_id))
        config = root / "configs" / "runs" / f"{run_id}.yaml"
        run = yaml.safe_load(config.read_text(encoding="utf-8"))
        run["training"] = {"num_epochs": EPOCHS, "early_stopping_patience": 2}
        if run_id == "lp_1":
            # The stand-in encoder yields 1536 full-size channels per tile.
            run["training"].update(batch_size=1, num_epochs=2)
        config.write_text(yaml.safe_dump(run), encoding="utf-8")
    shutil.copy(default_results_dir() / "regression_stats.csv", root / "results")
    splits = root / "data" / "splits"
    (splits / "test_split_file_ids.csv").write_text("ID\n" + "\n".join(TEST_IDS) + "\n",
                                                   encoding="utf-8")
    (splits / "train_val_split_file_ids.csv").write_text(
        "ID,split\n" + "".join(f"{i},val\n" for i in VAL_IDS), encoding="utf-8")
    (splits / "train_subset_1_file_ids.csv").write_text("ID\n" + "\n".join(TRAIN_IDS) + "\n",
                                                       encoding="utf-8")

    data_dir = tmp_path / "data"
    for set_name, ids in (("train_1", TRAIN_IDS), ("val", VAL_IDS), ("test", TEST_IDS)):
        for k, tile_id in enumerate(ids):
            write_s1(data_dir / f"s1_{set_name}" / f"{tile_id}_S1_10.tif", k)
            write_label(data_dir / f"labels_{set_name}" / f"{tile_id}_agbm.tif", 20 + k)

    monkeypatch.setenv("GFM_AGB_ROOT", str(root))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(anysat, "is_fetched", lambda cache_dir: True)
    monkeypatch.setattr(anysat, "load_encoder", lambda *args, **kwargs: FeatureEncoder())
    return ev.Paths.default(root=root, data_dir=data_dir, output_dir=tmp_path / "training")


def _train(paths: ev.Paths, run_id: str, num_workers: int = 0, resume: bool = False,
           stop_after: int | None = None) -> trainer.TrainingResult:
    cfg = load_run(run_id, paths.root)
    setup = ev.run_setups([cfg], allow_fallback=True)[run_id]

    def log(message: str) -> None:
        if stop_after is not None and f"epoch {stop_after:4d} |" in message:
            raise KeyboardInterrupt

    return trainer.train_and_test(cfg, setup, paths, num_workers, resume, log)


def _history(paths: ev.Paths, run_id: str) -> list[dict]:
    path = run_dir(paths.output_dir, run_id) / "training_history.csv"
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _weights(paths: ev.Paths, run_id: str) -> dict:
    return torch.load(run_dir(paths.output_dir, run_id) / "best_model.pt",
                      weights_only=True)["model_state"]


def test_resumed_training_equals_uninterrupted(paths: ev.Paths,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (trainer, ev):
        monkeypatch.setattr(module, "build_model", lambda cfg, encoder=None: DropoutNet())
    assert ev.missing_files([load_run("unet_1", paths.root)], paths, False, training=True) == []
    full = _train(paths, "unet_1")
    assert (full.epochs, full.interrupted) == (EPOCHS, False)
    expected_history, expected_weights = _history(paths, "unet_1"), _weights(paths, "unet_1")
    expected_test = read_test_metrics(run_dir(paths.output_dir, "unet_1") / "test_metrics.txt")

    shutil.rmtree(paths.output_dir)
    stopped = _train(paths, "unet_1", stop_after=2)
    assert (stopped.epochs, stopped.interrupted) == (2, True)
    assert not trainer.is_finished(run_dir(paths.output_dir, "unet_1"))
    resumed = _train(paths, "unet_1", num_workers=1, resume=True)
    assert (resumed.epochs, resumed.interrupted) == (EPOCHS, False)

    assert _history(paths, "unet_1") == expected_history
    weights = _weights(paths, "unet_1")
    assert all(torch.equal(weights[k], expected_weights[k]) for k in expected_weights)
    test = read_test_metrics(run_dir(paths.output_dir, "unet_1") / "test_metrics.txt")
    assert test.test == expected_test.test
    environment = (run_dir(paths.output_dir, "unet_1") / "environment.txt").read_text()
    assert "=== Training ===" in environment
    assert "=== Training resumed after epoch 2 ===" in environment


def test_early_stopping_and_best_epoch(paths: ev.Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    # Train and validation MSE per epoch. An equal validation MSE is no improvement.
    losses = iter([9.0, 4.0, 9.0, 4.0, 9.0, 4.5])
    monkeypatch.setattr(trainer.StreamingMetrics, "compute",
                        lambda self: dict.fromkeys(("mse", "rmse", "mae", "r2"), next(losses)))
    monkeypatch.setattr(trainer, "build_model", lambda cfg, encoder=None: DropoutNet())
    monkeypatch.setattr(trainer, "evaluate_run", lambda *args, **kwargs: None)
    cfg = load_run("unet_1", paths.root)
    setup = ev.run_setups([cfg], allow_fallback=True)["unet_1"]
    result = trainer.train(cfg, setup, paths, None, 0, log=lambda message: None)
    assert (result.epochs, result.best_epoch, result.stopped_early) == (3, 1, True)


def test_train_command(paths: ev.Paths, capsys: pytest.CaptureFixture) -> None:
    args = ["train", "--run", "lp_1", "--allow-fallback", "--num-workers", "0",
            "--data-dir", str(paths.data_dir), "--output-dir", str(paths.output_dir)]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "lp_1 epoch    1 |" in out
    assert "relative %" in out
    with (paths.output_dir / "comparison.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    quantities = [row["quantity"] for row in rows]
    assert quantities[:4] == ["test_mse", "test_rmse", "test_mae", "test_r2"]
    assert {"train_mse", "val_mse", "best_epoch", "epochs"} <= set(quantities)
    assert [row["relative_pct"] != "" for row in rows] == [q == "test_rmse" for q in quantities]
    folder = run_dir(paths.output_dir, "lp_1")
    assert {p.name for p in folder.iterdir()} >= {
        "training_history.csv", "best_model.pt", "last_checkpoint.pt", "environment.txt",
        "test_metrics.txt"}

    assert cli.main(args) == 1
    assert "already exists" in capsys.readouterr().out
    assert cli.main([*args, "--resume"]) == 0
    assert "already finished" in capsys.readouterr().out


def test_train_command_reports_missing_training_data(paths: ev.Paths,
                                                     capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["train", "--run", "unet_10", "--allow-fallback", "--data-dir",
                     str(paths.data_dir), "--output-dir", str(paths.output_dir)]) == 1
    assert "train-10" in capsys.readouterr().out


def test_relative_difference_only_for_test_rmse() -> None:
    rows = [comparison.Row("r", "s", "test_rmse", "40.0", "41.0"),
            comparison.Row("r", "s", "test_mse", "1600.0", "1681.0")]
    assert [comparison.relative_text(row) for row in rows] == ["+2.500", ""]

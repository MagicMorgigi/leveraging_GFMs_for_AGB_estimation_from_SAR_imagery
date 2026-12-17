from __future__ import annotations

import csv
from pathlib import Path

import pytest

from gfm_agb.config import load_all_runs
from gfm_agb.evaluation.regression_stats import COLUMNS
from gfm_agb.training.early_stopping import stop_epoch
from gfm_agb.results import (
    TEST_KEYS,
    TRAIN_VAL_KEYS,
    ResultsError,
    default_results_dir,
    load_test_metrics,
    read_test_metrics,
    run_dir,
    write_test_metrics,
)

RUNS = {cfg.run_id: cfg for cfg in load_all_runs()}


@pytest.mark.parametrize("run_id", sorted(RUNS))
def test_stored_results_of_each_run(run_id: str) -> None:
    cfg = RUNS[run_id]
    metrics = load_test_metrics(default_results_dir(), run_id)
    assert metrics is not None
    assert metrics.run["run_id"] == run_id
    assert metrics.run["label"] == cfg.label
    assert metrics.run["model"] == cfg.model
    assert metrics.run["data_volume"] == f"{cfg.data_volume}%"
    assert ("test_flash_attention" in metrics.run) == cfg.is_anysat
    assert metrics.run["n_test_tiles"] == "2773"
    assert 1 <= metrics.best_epoch <= cfg.training.num_epochs
    with (run_dir(default_results_dir(), run_id) / "training_history.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        history = list(csv.DictReader(f))
    best = min(history, key=lambda row: float(row["val_mse"]))
    assert int(best["epoch"]) == metrics.best_epoch
    assert round(float(best["val_mse"]), 6) == metrics.train_val["val_mse"]
    val_mse = [float(row["val_mse"]) for row in history]
    t = cfg.training
    assert len(history) == stop_epoch(val_mse, t.early_stopping_patience, t.num_epochs)


def test_regression_stats() -> None:
    with (default_results_dir() / "regression_stats.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["run_id"] for r in rows] == [
        f"{m}_{v}" for v in (100, 10, 5, 1) for m in ("unet", "lp", "mlp")
    ]
    for row in rows:
        assert row["data_volume"] == f"{RUNS[row['run_id']].data_volume}%"
        metrics = load_test_metrics(default_results_dir(), row["run_id"])
        assert abs(float(row["rmse"]) - metrics.rmse) < 1e-3
    assert tuple(rows[0]) == COLUMNS


def test_write_and_read(tmp_path: Path) -> None:
    run = {"run_id": "x", "data_volume": "10%", "best_epoch": 7}
    train_val = {k: i + 0.5 for i, k in enumerate(TRAIN_VAL_KEYS)}
    test = {k: i + 0.25 for i, k in enumerate(TEST_KEYS)}
    path = tmp_path / "test_metrics.txt"
    write_test_metrics(path, run, train_val, test)
    metrics = read_test_metrics(path)
    assert metrics.run == {"run_id": "x", "data_volume": "10%", "best_epoch": "7"}
    assert metrics.train_val == train_val and metrics.test == test
    assert "data_volume           : 10%" in path.read_text(encoding="utf-8")
    assert load_test_metrics(tmp_path, "missing") is None


def test_invalid_file(tmp_path: Path) -> None:
    path = tmp_path / "test_metrics.txt"
    path.write_text("=== Run ===\nbest_epoch : 3\n", encoding="utf-8")
    with pytest.raises(ResultsError, match="missing or invalid"):
        read_test_metrics(path)
    path.write_text("no section\n", encoding="utf-8")
    with pytest.raises(ResultsError, match="unexpected line"):
        read_test_metrics(path)

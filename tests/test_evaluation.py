from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from gfm_agb import cli, env_check
from gfm_agb.config import load_run, repo_root
from gfm_agb.data.archives import sha256_of
from gfm_agb.data.dataset import read_label
from gfm_agb.evaluation import comparison
from gfm_agb.evaluation import evaluate as ev
from gfm_agb.evaluation.regression_stats import COLUMNS, read_rows, regression_stats
from gfm_agb.models import anysat
from gfm_agb.models.factory import build_model
from gfm_agb.results import (
    TEST_KEYS,
    VAL_KEYS,
    default_results_dir,
    read_test_metrics,
    read_val_metrics,
    run_dir,
)
from gfm_agb.training.checkpoint import save_best_model
from test_dataset import write_label, write_s1

TEST_IDS = ["c3c3c3c3", "a1a1a1a1", "b2b2b2b2"]
VAL_IDS = ["e5e5e5e5", "d4d4d4d4"]
VAL_METRICS = {"mse": 1500.25, "rmse": 38.733, "mae": 20.5, "r2": 0.4}


class FeatureEncoder(nn.Module):
    """Stands in for AnySat: dense features [B, H, W, 1536] from the input channels."""

    def forward(self, data: dict, **kwargs) -> torch.Tensor:
        s1 = data["s1"][:, 0].permute(0, 2, 3, 1)
        return s1.repeat(1, 1, 1, 512)


@pytest.fixture()
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ev.Paths:
    """A repository copy with a test set of 3 and a val set of 2 tiles, and checkpoints of unet_1 and lp_1."""
    root = tmp_path / "repo"
    for part in ("configs", "data/splits", "data/stats"):
        shutil.copytree(repo_root() / part, root / part)
    for run_id in ("unet_1", "lp_1"):
        shutil.copytree(run_dir(default_results_dir(), run_id), run_dir(root / "results", run_id))
    shutil.copy(default_results_dir() / "regression_stats.csv", root / "results")
    splits = root / "data" / "splits"
    (splits / "test_split_file_ids.csv").write_text("ID\n" + "\n".join(TEST_IDS) + "\n",
                                                   encoding="utf-8")
    (splits / "train_val_split_file_ids.csv").write_text(
        "ID,split\n" + "".join(f"{i},val\n" for i in VAL_IDS), encoding="utf-8")

    data_dir = tmp_path / "data"
    for set_name, ids in (("test", TEST_IDS), ("val", VAL_IDS)):
        for k, tile_id in enumerate(ids):
            write_s1(data_dir / f"s1_{set_name}" / f"{tile_id}_S1_10.tif", k)
            write_label(data_dir / f"labels_{set_name}" / f"{tile_id}_agbm.tif", 10 + k)

    paths = ev.Paths.default(root=root, data_dir=data_dir,
                             checkpoint_dir=tmp_path / "checkpoints",
                             output_dir=tmp_path / "outputs")
    paths.checkpoint_dir.mkdir()
    torch.manual_seed(0)
    sums = {}
    for run_id, epoch in (("unet_1", 1392), ("lp_1", 2000)):
        cfg = load_run(run_id, root)
        model = build_model(cfg, FeatureEncoder() if cfg.is_anysat else None)
        path = paths.checkpoint_dir / f"{run_id}.pt"
        save_best_model(path, model, epoch, VAL_METRICS, 1234.5)
        sums[run_id] = sha256_of(path)
    models_yaml = root / "configs" / "models.yaml"
    config = yaml.safe_load(models_yaml.read_text(encoding="utf-8"))
    config["sha256"].update(sums)
    models_yaml.write_text(yaml.safe_dump(config), encoding="utf-8")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(anysat, "is_fetched", lambda cache_dir: True)
    monkeypatch.setattr(anysat, "load_encoder", lambda *args, **kwargs: FeatureEncoder())
    return paths


def _evaluate(paths: ev.Paths, run_ids: list[str], with_val: bool = False):
    runs = [load_run(run_id, paths.root) for run_id in run_ids]
    assert ev.missing_files(runs, paths, with_val) == []
    setups = ev.run_setups(runs, allow_fallback=True)
    return ev.evaluate(runs, setups, paths, batch_size=2, num_workers=0, with_val=with_val,
                       log=lambda message: None)


def test_evaluate_writes_the_result_files(setup: ev.Paths) -> None:
    paths = setup
    first = _evaluate(paths, ["unet_1"])
    assert {row.run_id for row in first} == {"unet_1"}
    rows = _evaluate(paths, ["lp_1"], with_val=True)
    assert {row.run_id for row in rows} == {"lp_1"}

    labels = np.stack([read_label(paths.data_dir / "labels_test" / f"{i}_agbm.tif")[0]
                       for i in sorted(TEST_IDS)])
    ids_file = paths.output_dir / "predictions" / "test_tile_ids.txt"
    assert ids_file.read_text(encoding="utf-8").split() == sorted(TEST_IDS)
    for run_id, model in (("unet_1", "unet"), ("lp_1", "lp")):
        out = run_dir(paths.output_dir, run_id)
        metrics = read_test_metrics(out / "test_metrics.txt")
        expected_run = {
            "run_id": run_id, "label": load_run(run_id).label, "model": model,
            "data_volume": "1%", "best_epoch": "1392" if model == "unet" else "2000",
            "test_precision": "fp32", "n_test_tiles": "3", "n_test_pixels": str(3 * 256 * 256),
        }
        if model == "lp":
            expected_run["test_flash_attention"] = "replica"
        assert metrics.run == expected_run
        assert metrics.train_val == {"train_mse": 1234.5, "val_mse": 1500.25, "val_rmse": 38.733,
                                     "val_mae": 20.5, "val_r2": 0.4}
        predictions = np.load(ev.predictions_path(paths.output_dir, run_id))
        assert predictions.shape == (3, 256, 256) and predictions.dtype == np.float32
        rmse = float(np.sqrt(np.mean((predictions.astype(np.float64) - labels) ** 2)))
        assert metrics.test["test_rmse"] == pytest.approx(rmse, abs=1e-5)
        assert metrics.test["frac_negative_preds"] == pytest.approx(np.mean(predictions < 0), abs=1e-6)
        environment = (out / "environment.txt").read_text(encoding="utf-8")
        assert "no CUDA GPU: fp32 on the CPU" in environment
        assert ("PyTorch replica" in environment) == (model == "lp")

    stats = read_rows(paths.output_dir / "regression_stats.csv")
    assert list(stats) == ["unet_1", "lp_1"]
    with (paths.output_dir / "regression_stats.csv").open(newline="", encoding="utf-8") as f:
        assert tuple(next(csv.reader(f))) == COLUMNS
    assert stats["lp_1"]["precision"] == "fp32"
    assert not (run_dir(paths.output_dir, "unet_1") / "val_metrics.txt").exists()
    val = read_val_metrics(run_dir(paths.output_dir, "lp_1") / "val_metrics.txt")
    assert set(val) == set(VAL_KEYS)

    with (paths.output_dir / "comparison.csv").open(newline="", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    assert [r["quantity"] for r in table if r["run_id"] == "unet_1"] == [
        *TEST_KEYS, "n_pixels", "slope", "intercept", "rmse", "r2", "min_pred", "frac_neg_pred"]
    assert len([r for r in table if r["run_id"] == "lp_1"]) == 5 + 4 + 7
    stored = read_test_metrics(run_dir(paths.results_dir, "lp_1") / "test_metrics.txt")
    for r in table:
        assert float(r["difference"]) == pytest.approx(float(r["new"]) - float(r["stored"]), abs=1e-6)
        if r["run_id"] == "lp_1" and r["quantity"] == "val_r2":
            assert float(r["stored"]) == stored.train_val["val_r2"] and float(r["new"]) == val["val_r2"]
        if r["quantity"] == "n_pixels":
            assert r["stored"] == "181731328" and r["new"] == str(3 * 256 * 256)


def test_evaluation_without_gpu_needs_the_fallback(setup: ev.Paths) -> None:
    with pytest.raises(env_check.EnvironmentCheckError):
        ev.run_setups([load_run("unet_1")], allow_fallback=False)


def test_missing_files_are_listed_with_the_fetch_commands(setup: ev.Paths,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    paths = setup
    runs = [load_run("unet_1", paths.root), load_run("lp_1", paths.root)]
    monkeypatch.setattr(anysat, "is_fetched", lambda cache_dir: False)
    (paths.checkpoint_dir / "unet_1.pt").unlink()
    (paths.checkpoint_dir / "lp_1.pt").write_bytes(b"other")
    shutil.rmtree(paths.data_dir / "s1_val")
    problems = "\n".join(ev.missing_files(runs, paths, with_val=True))
    assert "gfm-agb data fetch val" in problems
    assert "gfm-agb data fetch test" not in problems
    assert "gfm-agb models fetch --run unet_1' first" in problems
    assert "gfm-agb models fetch --run lp_1' to fetch them again" in problems
    assert "AnySat code and weights not found" in problems


def test_cli_stops_before_the_evaluation_if_files_are_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["evaluate", "--run", "unet_1", "--data-dir", str(tmp_path / "data"),
                     "--checkpoint-dir", str(tmp_path / "ckpt"),
                     "--output-dir", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert code == 1
    assert "gfm-agb data fetch test" in out and "gfm-agb models fetch --run unet_1" in out
    assert not (tmp_path / "out").exists()


def test_run_setups_need_flash_attention_only_for_anysat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(env_check, "flash_attn_problem", lambda: "flash-attn cannot be imported")
    unet, lp = load_run("unet_1"), load_run("lp_1")
    assert ev.run_setups([unet], allow_fallback=False)["unet_1"].fallbacks == ()
    with pytest.raises(env_check.EnvironmentCheckError):
        ev.run_setups([unet, lp], allow_fallback=False)
    setups = ev.run_setups([unet, lp], allow_fallback=True)
    assert setups["unet_1"].fallbacks == () and setups["unet_1"].use_amp
    assert not setups["lp_1"].use_flash_attn and len(setups["lp_1"].fallbacks) == 1


def test_figure_runs_follow_the_stored_regression_statistics() -> None:
    stored = read_rows(default_results_dir() / "regression_stats.csv")
    assert ev.FIGURE_RUNS == tuple(stored)
    assert "unet_100_mask400" not in ev.FIGURE_RUNS


def test_regression_stats_formulas() -> None:
    y_true = np.array([0.0, 10.0, 20.0, 30.0], dtype=np.float32)
    y_pred = np.array([-2.0, 12.0, 18.0, 33.0], dtype=np.float32)
    stats = regression_stats(y_true, y_pred)
    slope, intercept = np.polyfit(y_true.astype(np.float64), y_pred.astype(np.float64), 1)
    assert stats["slope"] == pytest.approx(slope) and stats["intercept"] == pytest.approx(intercept)
    assert stats["rmse"] == pytest.approx(np.sqrt(np.mean([4.0, 4.0, 4.0, 9.0])))
    assert stats["r2"] == pytest.approx(1 - 21.0 / 500.0)
    assert stats["n_pixels"] == 4 and stats["min_pred"] == -2.0 and stats["frac_neg_pred"] == 0.25


def test_comparison_difference_is_rounded() -> None:
    row = comparison.Row("lp_1", "test_metrics.txt", "test_r2", "0.303770", "0.3037704")
    assert row.difference == 0.0 and str(row.difference) == "0.0"
    assert comparison.Row("x", "f", "q", "1.0", "0.9999994").difference == pytest.approx(-1e-6)
    table = comparison.format_table([comparison.Row("lp_1", "f", "n_pixels", "10", "12"),
                                     comparison.Row("lp_1", "f", "slope", "0.5", "-3e-09")])
    assert table.splitlines()[1].split() == ["lp_1", "n_pixels", "10", "12", "+2"]
    assert table.splitlines()[2].split() == ["lp_1", "slope", "0.500000", "0.000000", "-0.500000"]


def test_git_commit_is_read_without_git(tmp_path: Path) -> None:
    git = tmp_path / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (git / "packed-refs").write_text("# pack-refs\nabc123 refs/heads/main\n", encoding="utf-8")
    assert ev.git_commit(tmp_path) == "abc123"
    (git / "refs" / "heads" / "main").write_text("def456\n", encoding="utf-8")
    assert ev.git_commit(tmp_path) == "def456"
    assert ev.git_commit(tmp_path / "missing") is None


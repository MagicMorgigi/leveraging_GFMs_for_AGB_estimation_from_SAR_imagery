from __future__ import annotations

import csv
import math
import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from gfm_agb.config import LossConfig, load_run
from gfm_agb.models.anysat import AnySatProbe
from gfm_agb.models.heads import LinearProbeHead
from gfm_agb.training import checkpoint, history, seed
from gfm_agb.training.early_stopping import stop_epoch
from gfm_agb.training.loss import BiomassLoss, loss_mask
from gfm_agb.training.metrics import StreamingMetrics


def no_log(message: str) -> None:
    pass


# Loss


def test_loss_is_mse_by_default() -> None:
    torch.manual_seed(0)
    pred, target = torch.randn(2, 1, 8, 8), torch.rand(2, 1, 8, 8) * 400
    valid = torch.ones_like(target, dtype=torch.bool)
    loss = BiomassLoss(LossConfig())(pred, target, valid)
    torch.testing.assert_close(loss, torch.mean((pred - target) ** 2))


def test_loss_ignores_invalid_pixels() -> None:
    pred = torch.tensor([1.0, 2.0, 30.0])
    target = torch.tensor([0.0, 0.0, 0.0])
    valid = torch.tensor([True, True, False])
    loss = BiomassLoss(LossConfig())(pred, target, valid)
    torch.testing.assert_close(loss, torch.tensor(2.5))


def test_masked_variant_keeps_pixels_up_to_the_threshold() -> None:
    cfg = load_run("unet_100_mask400").loss
    label = torch.tensor([10.0, 400.0, 400.5, 900.0])
    valid = torch.ones_like(label, dtype=torch.bool)
    assert loss_mask(label, valid, cfg).tolist() == [True, True, False, False]
    assert loss_mask(label, valid, LossConfig()).tolist() == [True] * 4
    pred = torch.zeros_like(label)
    loss = BiomassLoss(cfg)(pred, label, loss_mask(label, valid, cfg))
    torch.testing.assert_close(loss, torch.tensor((10.0**2 + 400.0**2) / 2))


def test_weighted_variant_weights_the_closed_range() -> None:
    cfg = load_run("unet_100_wloss5").loss
    assert cfg.weight_range == (5.0, 300.0) and cfg.factor == 5.0
    target = torch.tensor([4.0, 5.0, 300.0, 301.0])
    pred = target + torch.tensor([1.0, 2.0, 3.0, 4.0])
    valid = torch.ones_like(target, dtype=torch.bool)
    weights = torch.tensor([1.0, 5.0, 5.0, 1.0])
    expected = (weights * (pred - target) ** 2).sum() / weights.sum()
    torch.testing.assert_close(BiomassLoss(cfg)(pred, target, valid), expected)


# Metrics


def test_streaming_metrics_match_numpy() -> None:
    rng = np.random.default_rng(0)
    target = rng.uniform(0, 400, size=5000)
    pred = target + rng.normal(0, 30, size=5000)
    metrics = StreamingMetrics()
    for start in range(0, 5000, 700):
        metrics.update(
            torch.tensor(pred[start:start + 700], dtype=torch.float32),
            torch.tensor(target[start:start + 700], dtype=torch.float32),
        )
    result = metrics.compute()
    p = pred.astype(np.float32).astype(np.float64)
    t = target.astype(np.float32).astype(np.float64)
    mse = np.mean((p - t) ** 2)
    assert math.isclose(result["mse"], mse, rel_tol=1e-12)
    assert math.isclose(result["rmse"], math.sqrt(mse), rel_tol=1e-12)
    assert math.isclose(result["mae"], np.mean(np.abs(p - t)), rel_tol=1e-12)
    r2 = 1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)
    assert math.isclose(result["r2"], r2, rel_tol=1e-9)


def test_streaming_metrics_edge_cases() -> None:
    metrics = StreamingMetrics()
    assert metrics.compute() == {"mse": 0.0, "rmse": 0.0, "mae": 0.0, "r2": 0.0}
    metrics.update(torch.empty(0), torch.empty(0))
    assert metrics.n == 0
    metrics.update(torch.tensor([1.0, 3.0]), torch.tensor([2.0, 2.0]))
    assert metrics.compute()["r2"] == 0.0
    metrics.reset()
    assert metrics.n == 0


# Checkpoints


def test_safe_save_keeps_previous_version(tmp_path: Path) -> None:
    path = tmp_path / "ckpt.pt"
    checkpoint.safe_save({"epoch": 1}, path)
    checkpoint.safe_save({"epoch": 2}, path)
    assert torch.load(path, weights_only=True) == {"epoch": 2}
    assert torch.load(tmp_path / "ckpt.pt.bak", weights_only=True) == {"epoch": 1}
    assert not (tmp_path / "ckpt.pt.tmp").exists()


def test_safe_load_falls_back_to_backup(tmp_path: Path) -> None:
    path = tmp_path / "ckpt.pt"
    checkpoint.safe_save({"epoch": 1}, path)
    checkpoint.safe_save({"epoch": 2}, path)
    path.write_bytes(path.read_bytes()[:20])
    ckpt, used = checkpoint.safe_load(path, log=no_log)
    assert ckpt == {"epoch": 1} and used.name == "ckpt.pt.bak"
    path.write_bytes(b"")
    (tmp_path / "ckpt.pt.bak").write_bytes(b"broken")
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.safe_load(path, log=no_log)


def anysat_model() -> AnySatProbe:
    return AnySatProbe(nn.Linear(4, 4), LinearProbeHead(1536), patch_size_m=80)


def test_best_model_holds_only_the_trainable_part(tmp_path: Path) -> None:
    model = anysat_model()
    path = tmp_path / "best_model.pt"
    metrics = {"mse": 4.0, "rmse": 2.0, "mae": 1.5, "r2": 0.5}
    checkpoint.save_best_model(path, model, epoch=3, val_metrics=metrics, train_mse=5.0)
    saved = torch.load(path, weights_only=True)
    assert set(saved) == {"model_state", "epoch", "val_metrics", "train_mse"}
    assert set(saved["model_state"]) == {"proj.weight", "proj.bias"}
    assert saved["epoch"] == 3 and saved["val_metrics"] == metrics

    other = anysat_model()
    ckpt = checkpoint.load_best_model(path, other, log=no_log)
    assert ckpt["train_mse"] == 5.0
    torch.testing.assert_close(other.head.proj.weight, model.head.proj.weight)


def test_training_checkpoint_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = anysat_model()
    head = model.head
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    head(torch.randn(2, 1536, 4, 4)).mean().backward()
    optimizer.step()
    state = {"reference_mse": float("inf"), "best_val_mse": 12.5, "epochs_no_improve": 2}
    rows = [{"epoch": 1, "train_mse": 3.0, "val_mse": 12.5, "val_rmse": 3.5,
             "val_mae": 2.0, "val_r2": 0.1}]
    path = tmp_path / "last_checkpoint.pt"
    checkpoint.save_training_checkpoint(path, model, optimizer, scaler, 0, state, rows)

    restored = anysat_model()
    restored_optimizer = torch.optim.AdamW(restored.head.parameters(), lr=1e-4, weight_decay=0.05)
    ckpt = checkpoint.load_training_checkpoint(
        path, restored, restored_optimizer, scaler, log=no_log
    )
    assert ckpt["epoch"] == 0 and ckpt["history"] == rows
    assert ckpt["reference_mse"] == float("inf") and ckpt["epochs_no_improve"] == 2
    torch.testing.assert_close(restored.head.proj.weight, head.proj.weight)
    saved_state = optimizer.state_dict()["state"][0]
    restored_state = restored_optimizer.state_dict()["state"][0]
    torch.testing.assert_close(restored_state["exp_avg"], saved_state["exp_avg"])


# History


def test_history_csv(tmp_path: Path) -> None:
    path = tmp_path / "training_history.csv"
    row1 = {"epoch": 1, "train_mse": 3.25, "val_mse": 4.0, "val_rmse": 2.0,
            "val_mae": 1.5, "val_r2": 0.25, "extra": "ignored"}
    row2 = dict(row1, epoch=2)
    history.append_history_row(row1, path)
    history.append_history_row(row2, path)
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == history.HISTORY_COLUMNS
    assert [r["epoch"] for r in rows] == ["1", "2"] and rows[0]["train_mse"] == "3.25"
    history.write_history([row1], path)
    with path.open(newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 1


# Seeds


def test_seed_everything_repeats_random_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    draws = []
    for _ in range(2):
        seed.seed_everything(42)
        draws.append((random.random(), np.random.rand(), torch.rand(1).item()))
    assert draws[0] == draws[1]
    assert os.environ["PYTHONHASHSEED"] == "42"
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark


def test_generator_and_worker_seed() -> None:
    first = torch.randperm(10, generator=seed.make_generator(42))
    second = torch.randperm(10, generator=seed.make_generator(42))
    assert first.tolist() == second.tolist()
    torch.manual_seed(7)
    seed.seed_worker(0)
    value = np.random.rand()
    np.random.seed(7)
    assert value == np.random.rand()


# Early stopping


def test_stop_epoch() -> None:
    val = [10.0, 9.0, 9.5, 9.0, 8.0, 8.5, 8.5, 8.5]
    # Equal values are no improvement. Patience counts epochs after the last best one.
    assert stop_epoch(val, patience=2, max_epochs=100) == 4
    assert stop_epoch(val, patience=3, max_epochs=100) == 8
    assert stop_epoch(val, patience=3, max_epochs=6) == 6
    assert stop_epoch(val[:3], patience=5, max_epochs=100) == 3

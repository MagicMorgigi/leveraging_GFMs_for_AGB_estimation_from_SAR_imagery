"""Saving and loading of checkpoints.

``best_model.pt`` holds the weights of the trainable part (the U-Net, or the
head of an AnySat run) at the best validation epoch. The training checkpoint
also holds optimizer, gradient scaler and early-stopping state for resuming.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn

from gfm_agb.models.factory import trainable_module

Log = Callable[[str], None]


class CheckpointError(RuntimeError):
    pass


def _backup(path: Path) -> Path:
    return path.with_name(path.name + ".bak")


def safe_save(obj: Any, path: Path | str) -> None:
    """Write ``path`` via a temporary file and keep the previous version as ``.bak``.

    An interrupted write then only damages the temporary file.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    if path.exists():
        os.replace(path, _backup(path))
    os.replace(tmp, path)


def _try_load(path: Path, map_location: Any, log: Log) -> dict | None:
    if not path.is_file():
        return None
    if path.stat().st_size == 0:
        log(f"{path.name}: empty file")
        return None
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        log(f"{path.name}: cannot be read ({type(exc).__name__}: {exc})")
        return None


def safe_load(path: Path | str, map_location: Any = "cpu", log: Log = print) -> tuple[dict, Path]:
    """Load ``path``, or its ``.bak`` copy if ``path`` is missing or damaged."""
    path = Path(path)
    ckpt = _try_load(path, map_location, log)
    if ckpt is not None:
        return ckpt, path
    backup = _backup(path)
    ckpt = _try_load(backup, map_location, log)
    if ckpt is not None:
        log(f"Using {backup.name} (epoch {ckpt.get('epoch')}).")
        return ckpt, backup
    raise CheckpointError(f"Neither {path} nor {backup} can be read.")


def save_best_model(
    path: Path | str, model: nn.Module, epoch: int, val_metrics: dict, train_mse: float
) -> None:
    """Save ``best_model.pt``. ``epoch`` counts from 1."""
    safe_save(
        {
            "model_state": trainable_module(model).state_dict(),
            "epoch": epoch,
            "val_metrics": dict(val_metrics),
            "train_mse": train_mse,
        },
        path,
    )


def load_best_model(
    path: Path | str, model: nn.Module, map_location: Any = "cpu", log: Log = print
) -> dict:
    """Load ``best_model.pt`` into the trainable part of ``model`` and return the checkpoint."""
    ckpt, _ = safe_load(path, map_location, log)
    trainable_module(model).load_state_dict(ckpt["model_state"])
    return ckpt


def save_training_checkpoint(
    path: Path | str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    state: dict,
    history: list[dict],
    extra: dict | None = None,
) -> None:
    """Save what is needed to resume after ``epoch`` (counted from 0). ``extra`` is stored too."""
    safe_save(
        {
            "model_state": trainable_module(model).state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch,
            "reference_mse": state["reference_mse"],
            "best_val_mse": state["best_val_mse"],
            "epochs_no_improve": state["epochs_no_improve"],
            "history": history,
            **(extra or {}),
        },
        path,
    )


def load_training_checkpoint(
    path: Path | str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: Any = "cpu",
    log: Log = print,
) -> dict:
    """Restore model, optimizer and scaler from a training checkpoint and return the checkpoint."""
    ckpt, used = safe_load(path, map_location, log)
    trainable_module(model).load_state_dict(ckpt["model_state"])
    if optimizer is not None and ckpt.get("optimizer_state"):
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scaler is not None and ckpt.get("scaler_state"):
        scaler.load_state_dict(ckpt["scaler_state"])
    log(f"Checkpoint loaded from {used}")
    return ckpt

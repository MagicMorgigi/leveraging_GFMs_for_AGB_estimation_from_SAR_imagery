"""Training of a run as in the thesis (Sect. 3.5, Tab. 4.1, 4.2).

Per epoch: one pass over the training set, one validation pass, a line in
``training_history.csv``, ``best_model.pt`` on every new lowest validation MSE
and ``last_checkpoint.pt``. The run stops after ``early_stopping_patience`` epochs
without a new lowest validation MSE or after ``num_epochs``. The checkpoint holds
the random states, so a resumed run continues exactly like an uninterrupted one.
Afterwards the test set is evaluated with ``best_model.pt``.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader

from gfm_agb import env_check
from gfm_agb.config import RunConfig
from gfm_agb.data.dataset import BiomassDataset
from gfm_agb.data.splits import train_set
from gfm_agb.data.stats import load_stats
from gfm_agb.evaluation.evaluate import (
    ENVIRONMENT,
    Paths,
    environment_section,
    evaluate_run,
    flash_attention_label,
    precision_label,
    provenance_lines,
)
from gfm_agb.models import anysat
from gfm_agb.models.factory import build_model, set_mode, trainable_module
from gfm_agb.progress import Progress
from gfm_agb.results import TEST_METRICS, TRAINING_HISTORY, run_dir
from gfm_agb.training.checkpoint import (
    load_training_checkpoint,
    save_best_model,
    save_training_checkpoint,
)
from gfm_agb.training.history import append_history_row, write_history
from gfm_agb.training.loss import BiomassLoss, loss_mask
from gfm_agb.training.metrics import StreamingMetrics
from gfm_agb.training.sampler import ShuffleSampler
from gfm_agb.training.seed import make_generator, seed_everything, seed_worker

Log = Callable[[str], None]

BEST_MODEL = "best_model.pt"
LAST_CHECKPOINT = "last_checkpoint.pt"
_KEY_WIDTH = 22


@dataclass
class TrainingResult:
    epochs: int
    best_epoch: int
    stopped_early: bool
    interrupted: bool = False


def has_checkpoint(folder: Path) -> bool:
    return any((folder / name).is_file() for name in (LAST_CHECKPOINT, f"{LAST_CHECKPOINT}.bak"))


def is_finished(folder: Path) -> bool:
    return (folder / TEST_METRICS).is_file()


def check_output(cfg: RunConfig, output_dir: Path, resume: bool) -> str | None:
    """Problem with the output folder of the run, or None."""
    folder = run_dir(output_dir, cfg.run_id)
    if not resume and folder.exists() and any(folder.iterdir()):
        return (f"{cfg.run_id}: {folder} already exists. Continue it with --resume, or use "
                "another --output-dir.")
    return None


def _loaders(cfg: RunConfig, paths: Paths, num_workers: int, device: torch.device):
    stats = load_stats(cfg.data_volume, paths.root)
    train = BiomassDataset(train_set(cfg.data_volume), paths.data_dir, stats, paths.root)
    val = BiomassDataset("val", paths.data_dir, stats, paths.root)
    sampler = ShuffleSampler(len(train), cfg.training.seed)
    common = dict(batch_size=cfg.training.batch_size, num_workers=num_workers,
                  pin_memory=device.type == "cuda", persistent_workers=num_workers > 0,
                  worker_init_fn=seed_worker)
    # Without a generator, each loader would draw its worker seed from the global
    # random state, and how often depends on the number of workers.
    train_loader = DataLoader(train, sampler=sampler, generator=make_generator(cfg.training.seed),
                              **common)
    val_loader = DataLoader(val, shuffle=False, generator=make_generator(cfg.training.seed),
                            **common)
    return train_loader, val_loader, sampler


def _progress(name: str, total: int) -> Progress | None:
    # Hundreds of epochs would fill a log file with progress lines.
    return Progress(name, total, unit="batches") if sys.stderr.isatty() else None


def _random_states(device: torch.device, sampler: ShuffleSampler) -> dict:
    states = {"rng_cpu": torch.get_rng_state(), "sampler": sampler.state_dict()}
    if device.type == "cuda":
        states["rng_cuda"] = torch.cuda.get_rng_state_all()
    return states


def _restore_random_states(ckpt: dict, device: torch.device, sampler: ShuffleSampler) -> None:
    torch.set_rng_state(ckpt["rng_cpu"])
    sampler.load_state_dict(ckpt["sampler"])
    if device.type == "cuda" and ckpt.get("rng_cuda") is not None:
        torch.cuda.set_rng_state_all(ckpt["rng_cuda"])


def _session_text(cfg: RunConfig, setup: env_check.RunSetup, num_workers: int, start_epoch: int,
                  root: Path | None) -> str:
    title = "Training" if start_epoch == 0 else f"Training resumed after epoch {start_epoch}"
    lines = [*environment_section(), "", f"=== {title} ===",
             f"{'precision':<{_KEY_WIDTH}}: {precision_label(setup)}"]
    if cfg.is_anysat:
        lines.append(f"{'flash_attention':<{_KEY_WIDTH}}: {flash_attention_label(setup)}")
    lines += [f"{'fallbacks':<{_KEY_WIDTH}}: {', '.join(setup.fallbacks) or 'none'}",
              f"{'num_workers':<{_KEY_WIDTH}}: {num_workers}", *provenance_lines(root)]
    return "\n".join(lines) + "\n"


def _epoch_line(run_id: str, row: dict, seconds: float, best: bool) -> str:
    return (f"{run_id} epoch {row['epoch']:4d} | train MSE {row['train_mse']:9.4f} | val MSE "
            f"{row['val_mse']:9.4f}  RMSE {row['val_rmse']:7.4f}  MAE {row['val_mae']:7.4f}  "
            f"R2 {row['val_r2']:.4f} | {seconds:6.1f} s" + ("  (best)" if best else ""))


def train(cfg: RunConfig, setup: env_check.RunSetup, paths: Paths, encoder: nn.Module | None,
          num_workers: int, resume: bool = False, log: Log = print) -> TrainingResult:
    """Train one run into ``<output_dir>/runs/<run_id>/``.

    Expects the random state as after ``seed_everything`` and loading ``encoder``.
    With ``resume``, continue from the checkpoint in that folder.
    """
    folder = run_dir(paths.output_dir, cfg.run_id)
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device(setup.device)
    t = cfg.training

    # The thesis notebook built the model once to count its parameters before it
    # built the trained one. Doing the same gives the same initial weights.
    build_model(cfg, encoder)
    model = build_model(cfg, encoder).to(device)
    train_loader, val_loader, sampler = _loaders(cfg, paths, num_workers, device)
    optimizer = torch.optim.AdamW(trainable_module(model).parameters(), lr=t.learning_rate,
                                  weight_decay=t.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=setup.use_amp)
    criterion = BiomassLoss(cfg.loss)

    start_epoch, history = 0, []
    state = {"reference_mse": float("inf"), "best_val_mse": float("inf"), "epochs_no_improve": 0}
    if resume:
        ckpt = load_training_checkpoint(folder / LAST_CHECKPOINT, model, optimizer, scaler,
                                        log=log)
        start_epoch = ckpt["epoch"] + 1
        history = ckpt["history"]
        state = {k: ckpt[k] for k in state}
        _restore_random_states(ckpt, device, sampler)
        write_history(history, folder / TRAINING_HISTORY)
        log(f"{cfg.run_id}: resuming after epoch {start_epoch} (best validation MSE "
            f"{state['best_val_mse']:.4f}, {state['epochs_no_improve']} epochs without "
            "improvement)")
    else:
        # Left over from an attempt that ended before its first checkpoint.
        (folder / TRAINING_HISTORY).unlink(missing_ok=True)
    with (folder / ENVIRONMENT).open("a" if start_epoch else "w", encoding="utf-8") as f:
        f.write(("\n" if start_epoch else "")
                + _session_text(cfg, setup, num_workers, start_epoch, paths.root))

    best_epoch = min(history, key=lambda r: r["val_mse"])["epoch"] if history else 0
    stopped = state["epochs_no_improve"] >= t.early_stopping_patience
    epoch = start_epoch
    try:
        while not stopped and epoch < t.num_epochs:
            started = time.monotonic()
            set_mode(model, True)
            train_metric = StreamingMetrics()
            progress = _progress(f"epoch {epoch + 1} train", len(train_loader))
            for i, (sar, label, valid_mask, _) in enumerate(train_loader, start=1):
                sar = sar.to(device, non_blocking=True)
                label = label.to(device, non_blocking=True)
                mask = loss_mask(label, valid_mask.to(device, non_blocking=True), cfg.loss)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=setup.use_amp):
                    pred = model(sar)
                    loss = criterion(pred, label, mask)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_metric.update(pred[mask], label[mask])
                if progress is not None:
                    progress.update(i)
            if progress is not None:
                progress.finish()
            tm = train_metric.compute()

            set_mode(model, False)
            val_metric = StreamingMetrics()
            progress = _progress(f"epoch {epoch + 1} val", len(val_loader))
            with torch.no_grad():
                for i, (sar, label, valid_mask, _) in enumerate(val_loader, start=1):
                    sar = sar.to(device, non_blocking=True)
                    label = label.to(device, non_blocking=True)
                    valid_mask = valid_mask.to(device, non_blocking=True)
                    with torch.autocast(device_type=device.type, enabled=setup.use_amp):
                        pred = model(sar)
                    val_metric.update(pred[valid_mask], label[valid_mask])
                    if progress is not None:
                        progress.update(i)
            if progress is not None:
                progress.finish()
            vm = val_metric.compute()

            row = {"epoch": epoch + 1, "train_mse": tm["mse"], "val_mse": vm["mse"],
                   "val_rmse": vm["rmse"], "val_mae": vm["mae"], "val_r2": vm["r2"]}
            history.append(row)
            append_history_row(row, folder / TRAINING_HISTORY)
            improved = vm["mse"] < state["best_val_mse"]
            if improved:
                state["best_val_mse"] = state["reference_mse"] = vm["mse"]
                state["epochs_no_improve"] = 0
                best_epoch = epoch + 1
                save_best_model(folder / BEST_MODEL, model, epoch + 1, vm, tm["mse"])
            else:
                state["epochs_no_improve"] += 1
            save_training_checkpoint(folder / LAST_CHECKPOINT, model, optimizer, scaler, epoch,
                                     state, history, _random_states(device, sampler))
            log(_epoch_line(cfg.run_id, row, time.monotonic() - started, improved))
            stopped = state["epochs_no_improve"] >= t.early_stopping_patience
            epoch += 1
    except KeyboardInterrupt:
        log(f"\n{cfg.run_id}: interrupted. The last complete epoch is {len(history)}. "
            "Continue with --resume.")
        return TrainingResult(len(history), best_epoch, False, interrupted=True)
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if stopped:
        log(f"{cfg.run_id}: early stopping after epoch {len(history)} "
            f"({t.early_stopping_patience} epochs without improvement), best epoch {best_epoch}")
    else:
        log(f"{cfg.run_id}: all {t.num_epochs} epochs done, best epoch {best_epoch}")
    return TrainingResult(len(history), best_epoch, stopped)


def train_and_test(cfg: RunConfig, setup: env_check.RunSetup, paths: Paths, num_workers: int,
                   resume: bool = False, log: Log = print) -> TrainingResult:
    """Train a run (or continue it) and evaluate ``best_model.pt`` on the test set."""
    folder = run_dir(paths.output_dir, cfg.run_id)
    # As in the thesis notebook: seeds first, then the AnySat encoder, whose
    # construction draws random numbers, then the trained part of the model.
    seed_everything(cfg.training.seed)
    encoder = None
    if cfg.is_anysat:
        log(f"Loading the AnySat encoder (FlashAttention: {flash_attention_label(setup)})")
        encoder = anysat.load_encoder(setup.use_flash_attn, setup.device, paths.anysat_dir)
    result = train(cfg, setup, paths, encoder, num_workers,
                   resume=resume and has_checkpoint(folder), log=log)
    if not result.interrupted:
        log(f"{cfg.run_id}: test with {BEST_MODEL}")
        evaluate_run(cfg, setup, paths, encoder, cfg.training.batch_size, num_workers, log=log,
                     checkpoint=folder / BEST_MODEL, write_environment=False)
    return result

"""Test pass of the published checkpoints, as in the thesis, and its result files.

Per run, in ``<output_dir>/runs/<run_id>/``: ``test_metrics.txt`` (format of the
stored results), ``environment.txt`` and, with ``with_val``, ``val_metrics.txt``.
For the 12 runs of Fig. 4.4 also the predictions in ``<output_dir>/predictions/``
and a row of regression statistics. ``regression_stats.csv`` and
``comparison.csv`` in ``output_dir`` cover all runs evaluated so far.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn

import gfm_agb
from gfm_agb import env_check
from gfm_agb.config import DATA_VOLUMES, MODELS, RunConfig, load_all_runs, repo_root
from gfm_agb.data import DataError
from gfm_agb.data.archives import default_data_dir, sha256_of
from gfm_agb.data.dataset import BiomassDataset
from gfm_agb.data.splits import train_set
from gfm_agb.data.stats import load_stats
from gfm_agb.evaluation import comparison
from gfm_agb.evaluation.inference import Inference, run_inference
from gfm_agb.evaluation.regression_stats import read_rows, regression_stats, write_rows
from gfm_agb.models import anysat
from gfm_agb.models.checkpoints import checkpoint_path, default_checkpoint_dir, load_models_config
from gfm_agb.models.factory import build_model, set_mode
from gfm_agb.results import (
    REGRESSION_STATS,
    TEST_METRICS,
    VAL_METRICS,
    default_results_dir,
    run_dir,
    write_test_metrics,
    write_val_metrics,
)
from gfm_agb.training.checkpoint import load_best_model
from gfm_agb.training.seed import seed_everything

Log = Callable[[str], None]

ENVIRONMENT = "environment.txt"
COMPARISON = "comparison.csv"
PREDICTIONS = "predictions"
TILE_IDS = "test_tile_ids.txt"
# Order of the rows in results/regression_stats.csv.
FIGURE_RUNS = tuple(f"{model}_{volume}" for volume in DATA_VOLUMES for model in MODELS)
_KEY_WIDTH = 22


@dataclass(frozen=True)
class Paths:
    data_dir: Path
    checkpoint_dir: Path
    anysat_dir: Path
    output_dir: Path
    results_dir: Path
    root: Path | None = None

    @classmethod
    def default(cls, root: Path | None = None, data_dir: Path | None = None,
                checkpoint_dir: Path | None = None, output_dir: Path | None = None) -> Paths:
        base = root if root is not None else repo_root()
        return cls(
            data_dir=data_dir if data_dir is not None else default_data_dir(root),
            checkpoint_dir=checkpoint_dir if checkpoint_dir is not None else default_checkpoint_dir(root),
            anysat_dir=anysat.default_cache_dir(root),
            output_dir=output_dir if output_dir is not None else base / "outputs",
            results_dir=default_results_dir(root),
            root=root,
        )


def predictions_path(output_dir: Path, run_id: str) -> Path:
    return output_dir / PREDICTIONS / f"{run_id}.npy"


def missing_files(runs: list[RunConfig], paths: Paths, with_val: bool,
                  training: bool = False) -> list[str]:
    """What is missing for the runs, each with the command that provides it.

    ``training``: the training sets instead of the checkpoints.
    """
    problems = []
    sets = ["test", "val"] if with_val or training else ["test"]
    if training:
        sets += [train_set(v) for v in sorted({cfg.data_volume for cfg in runs}, reverse=True)]
    for set_name in sets:
        try:
            BiomassDataset(set_name, paths.data_dir, root=paths.root)
        except DataError as exc:
            problems.append(str(exc))
    for volume in sorted({cfg.data_volume for cfg in runs}, reverse=True):
        try:
            load_stats(volume, paths.root)
        except DataError as exc:
            problems.append(str(exc))
    sums = load_models_config(paths.root).sha256
    absent, damaged = [], []
    for cfg in [] if training else runs:
        path = checkpoint_path(cfg.run_id, paths.checkpoint_dir)
        if not path.is_file():
            absent.append(cfg.run_id)
        elif sums[cfg.run_id] is not None and sha256_of(path) != sums[cfg.run_id]:
            damaged.append(cfg.run_id)
    if absent:
        problems.append(f"Checkpoints not found in {paths.checkpoint_dir}: {', '.join(absent)}. "
                        f"Run 'gfm-agb models fetch --run {' '.join(absent)}' first.")
    if damaged:
        problems.append(f"Checkpoints that do not match configs/models.yaml (SHA-256): "
                        f"{', '.join(damaged)}. Run 'gfm-agb models fetch --run "
                        f"{' '.join(damaged)}' to fetch them again.")
    anysat_runs = [cfg.run_id for cfg in runs if cfg.is_anysat]
    if anysat_runs and not anysat.is_fetched(paths.anysat_dir):
        problems.append(f"AnySat code and weights not found in {paths.anysat_dir}. "
                        f"Run 'gfm-agb models fetch --run {anysat_runs[0]}' first.")
    return problems


def run_setups(runs: list[RunConfig], allow_fallback: bool) -> dict[str, env_check.RunSetup]:
    """Setup per run. Raises EnvironmentCheckError if a requirement of any run is not met."""
    problems = env_check.check(anysat=any(cfg.is_anysat for cfg in runs))
    env_check.run_setup(problems, allow_fallback)
    unet_problems = {env_check.GPU: problems[env_check.GPU]}
    return {
        cfg.run_id: env_check.run_setup(problems if cfg.is_anysat else unet_problems, allow_fallback)
        for cfg in runs
    }


def git_commit(root: Path | None = None) -> str | None:
    """Commit of the repository checkout, read from .git without calling git."""
    git = (root if root is not None else repo_root()) / ".git"
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head
        ref = head.removeprefix("ref: ")
        if (git / ref).is_file():
            return (git / ref).read_text(encoding="utf-8").strip()
        for line in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        return None
    return None


def precision_label(setup: env_check.RunSetup) -> str:
    return "fp16 (autocast)" if setup.use_amp else "fp32"


def flash_attention_label(setup: env_check.RunSetup) -> str:
    return "True" if setup.use_flash_attn else "replica"


def environment_section() -> list[str]:
    """Versions of this machine, marked where they differ from the thesis."""
    lines = ["=== Environment ==="]
    for key, value in env_check.current_environment().as_dict().items():
        shown = value if value is not None else ("not installed" if key == "flash-attn" else "none")
        if env_check.differs_from_reference(key, value):
            shown += f" (thesis: {env_check.REFERENCE[key]})"
        lines.append(f"{key:<{_KEY_WIDTH}}: {shown}")
    return lines


def provenance_lines(root: Path | None = None) -> list[str]:
    return [
        f"{'date':<{_KEY_WIDTH}}: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"{'gfm_agb':<{_KEY_WIDTH}}: {gfm_agb.__version__}",
        f"{'git_commit':<{_KEY_WIDTH}}: {git_commit(root) or 'unknown'}",
    ]


def environment_text(cfg: RunConfig, setup: env_check.RunSetup, batch_size: int,
                     root: Path | None = None) -> str:
    lines = environment_section()
    lines += ["", "=== Evaluation ===", f"{'precision':<{_KEY_WIDTH}}: {precision_label(setup)}"]
    if cfg.is_anysat:
        lines.append(f"{'flash_attention':<{_KEY_WIDTH}}: {flash_attention_label(setup)}")
    lines.append(f"{'fallbacks':<{_KEY_WIDTH}}: {', '.join(setup.fallbacks) or 'none'}")
    lines.append(f"{'batch_size':<{_KEY_WIDTH}}: {batch_size}")
    lines += provenance_lines(root)
    return "\n".join(lines) + "\n"


def _save_npy(path: Path, array: np.ndarray) -> None:
    # Via a temporary file, so that an interrupted run leaves no truncated .npy.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def _regression_row(cfg: RunConfig, setup: env_check.RunSetup, result: Inference) -> dict:
    labels, predictions = result.labels, result.predictions
    if not result.valid.all():
        labels, predictions = labels[result.valid], predictions[result.valid]
    return {
        "run_id": cfg.run_id,
        "model": cfg.model,
        "data_volume": f"{cfg.data_volume}%",
        "precision": "fp16" if setup.use_amp else "fp32",
        **regression_stats(labels, predictions),
    }


def evaluate_run(
    cfg: RunConfig,
    setup: env_check.RunSetup,
    paths: Paths,
    encoder: nn.Module | None,
    batch_size: int,
    num_workers: int,
    with_val: bool = False,
    log: Log = print,
    checkpoint: Path | None = None,
    write_environment: bool = True,
) -> Path:
    """Evaluate one run, write its result files and return its output folder.

    ``checkpoint`` replaces the published checkpoint, e.g. after a new training.
    """
    # As in the thesis: also sets cuDNN to deterministic algorithms.
    seed_everything(cfg.training.seed)
    device = torch.device(setup.device)
    model = build_model(cfg, encoder)
    ckpt = load_best_model(checkpoint or checkpoint_path(cfg.run_id, paths.checkpoint_dir), model,
                           log=log)
    model.to(device)
    set_mode(model, False)
    stats = load_stats(cfg.data_volume, paths.root)
    test_set = BiomassDataset("test", paths.data_dir, stats, paths.root)
    keep = cfg.run_id in FIGURE_RUNS
    result = run_inference(model, test_set, device, setup.use_amp, batch_size, num_workers,
                           keep=keep, progress_name=f"{cfg.run_id} test")

    out = run_dir(paths.output_dir, cfg.run_id)
    out.mkdir(parents=True, exist_ok=True)
    run = {
        "run_id": cfg.run_id,
        "label": cfg.label,
        "model": cfg.model,
        "data_volume": f"{cfg.data_volume}%",
        "best_epoch": ckpt["epoch"],
        "test_precision": precision_label(setup),
    }
    if cfg.is_anysat:
        run["test_flash_attention"] = flash_attention_label(setup)
    run["n_test_tiles"] = result.n_tiles
    run["n_test_pixels"] = result.n_pixels
    val = ckpt["val_metrics"]
    train_val = {"train_mse": ckpt["train_mse"], **{f"val_{k}": val[k] for k in ("mse", "rmse", "mae", "r2")}}
    test = {f"test_{k}": v for k, v in result.metrics.items()}
    test["frac_negative_preds"] = result.frac_negative
    write_test_metrics(out / TEST_METRICS, run, train_val, test)
    if write_environment:
        (out / ENVIRONMENT).write_text(environment_text(cfg, setup, batch_size, paths.root),
                                       encoding="utf-8")

    if keep:
        _save_npy(predictions_path(paths.output_dir, cfg.run_id), result.predictions)
        (paths.output_dir / PREDICTIONS / TILE_IDS).write_text(
            "\n".join(test_set.tile_ids()) + "\n", encoding="utf-8")
        write_rows(out / REGRESSION_STATS, [_regression_row(cfg, setup, result)])
    del result
    gc.collect()

    if with_val:
        val_set = BiomassDataset("val", paths.data_dir, stats, paths.root)
        val_result = run_inference(model, val_set, device, setup.use_amp, batch_size,
                                   num_workers, progress_name=f"{cfg.run_id} val")
        write_val_metrics(out / VAL_METRICS, val_result.metrics)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def update_summaries(paths: Paths, training: bool = False) -> list[comparison.Row]:
    """Rewrite regression_stats.csv and comparison.csv from all runs in the output folder.

    ``training``: the output folder holds new trainings, see ``comparison.compare_training``.
    """
    evaluated = [cfg.run_id for cfg in load_all_runs(paths.root)
                 if (run_dir(paths.output_dir, cfg.run_id) / TEST_METRICS).is_file()]
    stats = [read_rows(run_dir(paths.output_dir, run_id) / REGRESSION_STATS).get(run_id)
             for run_id in FIGURE_RUNS]
    stats = [row for row in stats if row is not None]
    if stats:
        write_rows(paths.output_dir / REGRESSION_STATS, stats)
    compare = comparison.compare_training if training else comparison.compare_run
    rows = [row for run_id in evaluated
            for row in compare(run_id, paths.output_dir, paths.results_dir)]
    comparison.write_csv(paths.output_dir / COMPARISON, rows, relative=training)
    return rows


def evaluate(
    runs: list[RunConfig],
    setups: dict[str, env_check.RunSetup],
    paths: Paths,
    batch_size: int,
    num_workers: int,
    with_val: bool = False,
    log: Log = print,
) -> list[comparison.Row]:
    """Evaluate the runs one after another and return the comparison rows of these runs."""
    encoder = None
    anysat_setups = [setups[cfg.run_id] for cfg in runs if cfg.is_anysat]
    if anysat_setups:
        setup = anysat_setups[0]
        log(f"Loading the AnySat encoder (FlashAttention: {flash_attention_label(setup)})")
        encoder = anysat.load_encoder(setup.use_flash_attn, setup.device, paths.anysat_dir)
    for cfg in runs:
        setup = setups[cfg.run_id]
        details = precision_label(setup)
        if cfg.is_anysat:
            details += f", FlashAttention: {flash_attention_label(setup)}"
        log(f"\n{cfg.run_id} ({cfg.label}): {details}")
        evaluate_run(cfg, setup, paths, encoder if cfg.is_anysat else None, batch_size,
                     num_workers, with_val, log)
    rows = update_summaries(paths)
    selected = {cfg.run_id for cfg in runs}
    return [row for row in rows if row.run_id in selected]

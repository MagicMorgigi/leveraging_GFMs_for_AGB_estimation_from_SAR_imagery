"""Result tables of the thesis (Tab. 4.3, 4.4 and 4.7-4.12), built from a results folder.

As in the thesis, metrics are rounded to two decimals and relative changes are
computed from the rounded values.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from gfm_agb.config import RunConfig, load_run, repo_root
from gfm_agb.results import RunMetrics, load_test_metrics

TABLES = ("4.3", "4.4", "4.7", "4.8", "4.9", "4.10", "4.11", "4.12")
VOLUMES = (100, 10, 5, 1)
LOSS_RUNS = (
    "unet_100", "unet_100_mask400", "unet_100_wloss1p5", "unet_100_wloss5",
    "unet_100_wloss10", "unet_100_wloss100", "unet_100_wloss1000",
)
MODEL_NAMES = {"unet": "U-Net", "lp": "LP", "mlp": "MLP"}

PLUS_MINUS = "\u00b1"
DAGGER = "\u2020"
RMSE = "RMSE [t per pixel]"
R2 = "R\u00b2"
RESULT_COLUMNS = ["Model configuration", "Training data volume", "Best epoch", RMSE, R2]
MAX_EPOCH_NOTE = f"{DAGGER} Best epoch equals the maximum number of epochs of the run."


class MissingRunsError(LookupError):
    def __init__(self, run_ids: list[str]):
        super().__init__(", ".join(run_ids))
        self.run_ids = run_ids


@dataclass
class Table:
    number: str
    title: str
    columns: list[str]
    rows: list[list[str]] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def relative_change(value: float, reference: float) -> float:
    """Change in percent, from the values rounded to two decimals."""
    value, reference = round(value, 2), round(reference, 2)
    return round((value - reference) / reference * 100, 2)


def _number(value: float) -> str:
    return f"{round(value, 2):.2f}"


def _change(change: float) -> str:
    return f"{PLUS_MINUS}0.00%" if change == 0 else f"{change:+.2f}%"


def _metrics(results_dir: Path, run_ids: list[str] | tuple[str, ...]) -> dict[str, RunMetrics]:
    found = {run_id: load_test_metrics(results_dir, run_id) for run_id in run_ids}
    missing = [run_id for run_id, metrics in found.items() if metrics is None]
    if missing:
        raise MissingRunsError(missing)
    return found


def _add_result_row(table: Table, name: str, cfg: RunConfig, metrics: RunMetrics,
                    reference: RunMetrics | None = None) -> None:
    at_max = metrics.best_epoch == cfg.training.num_epochs
    rmse_change = relative_change(metrics.rmse, reference.rmse) if reference else None
    r2_change = relative_change(metrics.r2, reference.r2) if reference else None
    rmse, r2 = _number(metrics.rmse), _number(metrics.r2)
    if reference is not None:
        rmse += f" ({_change(rmse_change)})"
        r2 += f" ({_change(r2_change)})"
    table.rows.append([name, f"{cfg.data_volume}%",
                       f"{metrics.best_epoch}{DAGGER if at_max else ''}", rmse, r2])
    table.records.append({
        "configuration": name,
        "run_id": cfg.run_id,
        "training_data_volume": f"{cfg.data_volume}%",
        "best_epoch": metrics.best_epoch,
        "best_epoch_is_max_epochs": at_max,
        "rmse": round(metrics.rmse, 2),
        "rmse_change_pct": "" if rmse_change is None else rmse_change,
        "r2": round(metrics.r2, 2),
        "r2_change_pct": "" if r2_change is None else r2_change,
    })
    if at_max and MAX_EPOCH_NOTE not in table.notes:
        table.notes.append(MAX_EPOCH_NOTE)


def _loss_table(results_dir: Path, root: Path | None) -> Table:
    metrics = _metrics(results_dir, LOSS_RUNS)
    table = Table("4.3", "U-Net baseline with different training objectives (100% training "
                  "data); changes relative to Vanilla", RESULT_COLUMNS)
    reference = metrics["unet_100"]
    for run_id in LOSS_RUNS:
        cfg = load_run(run_id, root)
        variant = cfg.label.split(", ")[1]
        _add_result_row(table, variant, cfg, metrics[run_id],
                        None if run_id == "unet_100" else reference)
    return table


def _volume_table(number: str, model: str, results_dir: Path, root: Path | None) -> Table:
    run_ids = [f"{model}_{volume}" for volume in VOLUMES]
    metrics = _metrics(results_dir, run_ids)
    name = "U-Net (Vanilla)" if model == "unet" else MODEL_NAMES[model]
    table = Table(number, f"{name} for different training data volumes; changes relative "
                  "to 100% training data", RESULT_COLUMNS)
    reference = metrics[run_ids[0]]
    for run_id in run_ids:
        _add_result_row(table, name, load_run(run_id, root), metrics[run_id],
                        None if run_id == run_ids[0] else reference)
    return table


def _comparison_table(number: str, base: str, other: str, results_dir: Path,
                      root: Path | None) -> Table:
    run_ids = [f"{model}_{volume}" for volume in VOLUMES for model in (base, other)]
    metrics = _metrics(results_dir, run_ids)
    table = Table(number, f"{MODEL_NAMES[other]} compared with {MODEL_NAMES[base]}; changes "
                  f"relative to {MODEL_NAMES[base]} with the same training data volume",
                  RESULT_COLUMNS)
    for volume in VOLUMES:
        reference = metrics[f"{base}_{volume}"]
        for model in (base, other):
            run_id = f"{model}_{volume}"
            _add_result_row(table, MODEL_NAMES[model], load_run(run_id, root), metrics[run_id],
                            None if model == base else reference)
    return table


def load_pangaea(root: Path | None = None) -> dict:
    path = (root if root is not None else repo_root()) / "data" / "external" / "pangaea.yaml"
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _parameters(count: int) -> str:
    return f"{count / 1e6:.2f} Mio." if count >= 100_000 else str(count)


def _overview_table(results_dir: Path, root: Path | None) -> Table:
    from gfm_agb.models.factory import trainable_parameter_count

    this_work = {"unet": "U-Net (Baseline)", "lp": "AnySat + LP", "mlp": "AnySat + MLP"}
    metrics = _metrics(results_dir, [f"{m}_{v}" for m in this_work for v in (100, 10)])
    table = Table("4.12", "Results of this work and of the uni-temporal Sentinel-1 "
                  "configurations in PANGAEA; RMSE change from 100% to 10% training data",
                  ["Source", "Configuration", "Trainable parameters", "RMSE 100% [t per pixel]",
                   "RMSE 10% [t per pixel]", "RMSE change"])

    def add(source: str, name: str, parameters: str, rmse_100: float, rmse_10: float) -> None:
        change = relative_change(rmse_10, rmse_100)
        table.rows.append([source, name, parameters, _number(rmse_100), _number(rmse_10),
                           _change(change)])
        table.records.append({
            "source": source, "configuration": name, "trainable_parameters": parameters,
            "rmse_100": round(rmse_100, 2), "rmse_10": round(rmse_10, 2),
            "rmse_change_pct": change,
        })

    for model, name in this_work.items():
        count = trainable_parameter_count(load_run(f"{model}_100", root))
        add("This work", name, _parameters(count), metrics[f"{model}_100"].rmse,
            metrics[f"{model}_10"].rmse)
    pangaea = load_pangaea(root)
    for entry in pangaea["configurations"]:
        add("PANGAEA", entry["name"], f"{entry['trainable_parameters_million']:.2f} Mio.",
            entry["rmse_t_100pct"], entry["rmse_t_10pct"])
    table.notes.append(f"PANGAEA values: {pangaea['source']}")
    return table


def build_table(number: str, results_dir: Path, root: Path | None = None) -> Table:
    """Build one table. Raises MissingRunsError if the results folder lacks a needed run."""
    results_dir = Path(results_dir)
    if number == "4.3":
        return _loss_table(results_dir, root)
    if number in ("4.4", "4.7", "4.9"):
        model = {"4.4": "unet", "4.7": "lp", "4.9": "mlp"}[number]
        return _volume_table(number, model, results_dir, root)
    if number in ("4.8", "4.10", "4.11"):
        base, other = {"4.8": ("unet", "lp"), "4.10": ("unet", "mlp"),
                       "4.11": ("lp", "mlp")}[number]
        return _comparison_table(number, base, other, results_dir, root)
    if number == "4.12":
        return _overview_table(results_dir, root)
    raise ValueError(f"Unknown table {number!r}, available: {', '.join(TABLES)}.")


def to_markdown(table: Table) -> str:
    lines = [f"Table {table.number}: {table.title}", ""]
    lines.append("| " + " | ".join(table.columns) + " |")
    lines.append("|" + "|".join("---" for _ in table.columns) + "|")
    lines += ["| " + " | ".join(row) + " |" for row in table.rows]
    if table.notes:
        lines.append("")
        lines += table.notes
    return "\n".join(lines) + "\n"


def write_table(table: Table, output_dir: Path) -> tuple[Path, Path]:
    """Write ``table_<number>.csv`` and ``table_<number>.md``. Return both paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"table_{table.number.replace('.', '_')}"
    csv_path = output_dir / f"{stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table.records[0]))
        writer.writeheader()
        writer.writerows(table.records)
    md_path = output_dir / f"{stem}.md"
    md_path.write_text(to_markdown(table), encoding="utf-8")
    return csv_path, md_path

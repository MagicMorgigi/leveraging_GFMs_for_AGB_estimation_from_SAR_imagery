"""New evaluation results next to the stored results of the thesis.

For every quantity: stored value, new value and the difference new - stored,
rounded to six decimals (the resolution of ``test_metrics.txt``).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from gfm_agb.evaluation.regression_stats import VALUE_COLUMNS, read_rows
from gfm_agb.results import (
    REGRESSION_STATS,
    TEST_KEYS,
    TEST_METRICS,
    TRAIN_VAL_KEYS,
    TRAINING_HISTORY,
    VAL_KEYS,
    VAL_METRICS,
    load_test_metrics,
    read_test_metrics,
    read_val_metrics,
    run_dir,
)

COLUMNS = ("run_id", "source", "quantity", "stored", "new", "difference")


@dataclass(frozen=True)
class Row:
    run_id: str
    source: str
    quantity: str
    stored: str
    new: str

    @property
    def difference(self) -> float:
        d = round(float(self.new) - float(self.stored), 6)
        return d if d != 0 else 0.0

    @property
    def is_count(self) -> bool:
        return _is_int(self.stored) and _is_int(self.new)

    def difference_text(self) -> str:
        if self.is_count:
            return f"{int(self.new) - int(self.stored):+d}"
        return f"{self.difference:+.6f}"


def _is_int(text: str) -> bool:
    return text.lstrip("-").isdigit()


def _stats_rows(run_id: str, new_dir: Path, results_dir: Path) -> list[Row]:
    new_stats = read_rows(new_dir / REGRESSION_STATS).get(run_id)
    stored_stats = read_rows(results_dir / REGRESSION_STATS).get(run_id)
    if new_stats is None or stored_stats is None:
        return []
    return [Row(run_id, REGRESSION_STATS, k, stored_stats[k], new_stats[k]) for k in VALUE_COLUMNS]


def compare_run(run_id: str, output_dir: Path, results_dir: Path) -> list[Row]:
    """Rows for the files of ``run_id`` in ``output_dir`` that have a stored counterpart."""
    stored = load_test_metrics(results_dir, run_id)
    new_dir = run_dir(output_dir, run_id)
    if stored is None or not (new_dir / TEST_METRICS).is_file():
        return []
    new = read_test_metrics(new_dir / TEST_METRICS)
    rows = [Row(run_id, TEST_METRICS, k, f"{stored.test[k]:.6f}", f"{new.test[k]:.6f}")
            for k in TEST_KEYS]
    if (new_dir / VAL_METRICS).is_file():
        val = read_val_metrics(new_dir / VAL_METRICS)
        rows += [Row(run_id, TEST_METRICS, k, f"{stored.train_val[k]:.6f}", f"{val[k]:.6f}")
                 for k in VAL_KEYS]
    return rows + _stats_rows(run_id, new_dir, results_dir)


def _history_length(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


def compare_training(run_id: str, output_dir: Path, results_dir: Path) -> list[Row]:
    """Rows for a new training: test values, values at the best epoch, best epoch, epochs."""
    stored = load_test_metrics(results_dir, run_id)
    new_dir = run_dir(output_dir, run_id)
    if stored is None or not (new_dir / TEST_METRICS).is_file():
        return []
    new = read_test_metrics(new_dir / TEST_METRICS)
    rows = [Row(run_id, TEST_METRICS, k, f"{stored.test[k]:.6f}", f"{new.test[k]:.6f}")
            for k in TEST_KEYS]
    rows += [Row(run_id, TEST_METRICS, k, f"{stored.train_val[k]:.6f}", f"{new.train_val[k]:.6f}")
             for k in TRAIN_VAL_KEYS]
    rows.append(Row(run_id, TEST_METRICS, "best_epoch", str(stored.run["best_epoch"]),
                    str(new.run["best_epoch"])))
    stored_history = run_dir(results_dir, run_id) / TRAINING_HISTORY
    if stored_history.is_file() and (new_dir / TRAINING_HISTORY).is_file():
        rows.append(Row(run_id, TRAINING_HISTORY, "epochs", str(_history_length(stored_history)),
                        str(_history_length(new_dir / TRAINING_HISTORY))))
    return rows + _stats_rows(run_id, new_dir, results_dir)


def relative_text(row: Row) -> str:
    """Relative difference in percent, given for the test RMSE only."""
    if row.quantity != "test_rmse" or float(row.stored) == 0:
        return ""
    return f"{100 * (float(row.new) - float(row.stored)) / float(row.stored):+.3f}"


def write_csv(path: Path, rows: list[Row], relative: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([*COLUMNS, "relative_pct"] if relative else COLUMNS)
        for r in rows:
            line = [r.run_id, r.source, r.quantity, r.stored, r.new, r.difference_text()]
            writer.writerow([*line, relative_text(r)] if relative else line)


def _number(text: str) -> str:
    if _is_int(text):
        return text
    shown = f"{float(text):.6f}"
    return "0.000000" if shown == "-0.000000" else shown


def format_table(rows: list[Row], relative: bool = False) -> str:
    header = ("run_id", "quantity", "stored", "new", "difference")
    table = [header + (("relative %",) if relative else ())]
    for r in rows:
        line = (r.run_id, r.quantity, _number(r.stored), _number(r.new), r.difference_text())
        table.append(line + ((relative_text(r),) if relative else ()))
    n = len(table[0])
    widths = [max(len(line[i]) for line in table) for i in range(n)]
    lines = []
    for line in table:
        left = [line[i].ljust(widths[i]) for i in range(2)]
        right = [line[i].rjust(widths[i]) for i in range(2, n)]
        lines.append("  ".join(left + right).rstrip())
    return "\n".join(lines)

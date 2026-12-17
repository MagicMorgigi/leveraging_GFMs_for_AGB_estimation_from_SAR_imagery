"""Result files of a run: ``test_metrics.txt`` and ``training_history.csv``.

The results of the thesis are stored in ``results/runs/<run_id>/``. New
evaluations and trainings write the same files elsewhere. ``val_metrics.txt``
holds validation metrics recomputed by ``gfm-agb evaluate --with-val``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from gfm_agb.config import repo_root

TEST_METRICS = "test_metrics.txt"
TRAINING_HISTORY = "training_history.csv"
VAL_METRICS = "val_metrics.txt"
REGRESSION_STATS = "regression_stats.csv"

RUN_SECTION = "Run"
TRAIN_VAL_SECTION = "Train/Val at best epoch"
TEST_SECTION = "Test"
TRAIN_VAL_KEYS = ("train_mse", "val_mse", "val_rmse", "val_mae", "val_r2")
TEST_KEYS = ("test_mse", "test_rmse", "test_mae", "test_r2", "frac_negative_preds")
VAL_SECTION = "Validation"
VAL_KEYS = ("val_mse", "val_rmse", "val_mae", "val_r2")
_KEY_WIDTH = 22


class ResultsError(ValueError):
    pass


@dataclass(frozen=True)
class RunMetrics:
    run: dict[str, str]
    train_val: dict[str, float]
    test: dict[str, float]

    @property
    def best_epoch(self) -> int:
        return int(self.run["best_epoch"])

    @property
    def rmse(self) -> float:
        return self.test["test_rmse"]

    @property
    def r2(self) -> float:
        return self.test["test_r2"]


def default_results_dir(root: Path | None = None) -> Path:
    return (root if root is not None else repo_root()) / "results"


def run_dir(results_dir: Path, run_id: str) -> Path:
    return Path(results_dir) / "runs" / run_id


def format_test_metrics(run: dict[str, object], train_val: dict[str, float],
                        test: dict[str, float]) -> str:
    """Text of ``test_metrics.txt``. Metrics are written with six decimals."""
    lines = [f"=== {RUN_SECTION} ==="]
    lines += [f"{key:<{_KEY_WIDTH}}: {value}" for key, value in run.items()]
    lines += ["", f"=== {TRAIN_VAL_SECTION} ==="]
    lines += [f"{key:<{_KEY_WIDTH}}: {train_val[key]:.6f}" for key in TRAIN_VAL_KEYS]
    lines += ["", f"=== {TEST_SECTION} ==="]
    lines += [f"{key:<{_KEY_WIDTH}}: {test[key]:.6f}" for key in TEST_KEYS]
    return "\n".join(lines) + "\n"


def write_test_metrics(path: Path | str, run: dict[str, object], train_val: dict[str, float],
                       test: dict[str, float]) -> None:
    Path(path).write_text(format_test_metrics(run, train_val, test), encoding="utf-8")


def parse_sections(text: str, source: str = "") -> dict[str, dict[str, str]]:
    """Sections ``=== name ===`` with lines ``key : value``."""
    sections: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("===") and stripped.endswith("==="):
            current = sections.setdefault(stripped.strip("= "), {})
        elif ":" in stripped and current is not None:
            key, value = stripped.split(":", 1)
            current[key.strip()] = value.strip()
        else:
            raise ResultsError(f"{source}: unexpected line {line!r}")
    return sections


def read_test_metrics(path: Path | str) -> RunMetrics:
    path = Path(path)
    sections = parse_sections(path.read_text(encoding="utf-8"), str(path))
    try:
        run = sections[RUN_SECTION]
        train_val = {k: float(sections[TRAIN_VAL_SECTION][k]) for k in TRAIN_VAL_KEYS}
        test = {k: float(sections[TEST_SECTION][k]) for k in TEST_KEYS}
        int(run["best_epoch"])
    except (KeyError, ValueError) as exc:
        raise ResultsError(f"{path}: missing or invalid entry ({exc})") from exc
    return RunMetrics(run=dict(run), train_val=train_val, test=test)


def load_test_metrics(results_dir: Path, run_id: str) -> RunMetrics | None:
    """The test metrics of a run, or None if the results folder has none."""
    path = run_dir(results_dir, run_id) / TEST_METRICS
    return read_test_metrics(path) if path.is_file() else None


def write_val_metrics(path: Path | str, metrics: dict[str, float]) -> None:
    """Write ``val_metrics.txt`` from metrics with the keys mse, rmse, mae, r2."""
    lines = [f"=== {VAL_SECTION} ==="]
    lines += [f"{key:<{_KEY_WIDTH}}: {metrics[key.removeprefix('val_')]:.6f}" for key in VAL_KEYS]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_val_metrics(path: Path | str) -> dict[str, float]:
    path = Path(path)
    sections = parse_sections(path.read_text(encoding="utf-8"), str(path))
    try:
        return {k: float(sections[VAL_SECTION][k]) for k in VAL_KEYS}
    except (KeyError, ValueError) as exc:
        raise ResultsError(f"{path}: missing or invalid entry ({exc})") from exc

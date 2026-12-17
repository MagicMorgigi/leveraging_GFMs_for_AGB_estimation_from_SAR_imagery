"""Golden tests: the tables built from results/ reproduce the values of the thesis."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import pytest

from gfm_agb.cli import main
from gfm_agb.results import default_results_dir
from gfm_agb.tables import TABLES, build_table, relative_change, to_markdown

# (best epoch, RMSE, RMSE change in %, R2, R2 change in %) as printed in the thesis,
# None where the thesis prints no change.
THESIS = {
    "4.3": [
        (18, 44.86, None, 0.63, None),
        (23, 44.73, -0.29, 0.63, 0.0),
        (23, 44.69, -0.38, 0.63, 0.0),
        (16, 45.18, 0.71, 0.62, -1.59),
        (12, 45.51, 1.45, 0.61, -3.17),
        (12, 45.85, 2.21, 0.61, -3.17),
        (12, 46.11, 2.79, 0.60, -4.76),
    ],
    "4.4": [
        (18, 44.86, None, 0.63, None),
        (128, 50.45, 12.46, 0.53, -15.87),
        (245, 51.85, 15.58, 0.50, -20.63),
        (1392, 53.78, 19.88, 0.46, -26.98),
    ],
    "4.7": [
        (100, 58.53, None, 0.36, None),
        (200, 60.99, 4.2, 0.31, -13.89),
        (400, 61.0, 4.22, 0.31, -13.89),
        (2000, 61.17, 4.51, 0.30, -16.67),
    ],
    "4.8": [
        (18, 44.86, None, 0.63, None), (100, 58.53, 30.47, 0.36, -42.86),
        (128, 50.45, None, 0.53, None), (200, 60.99, 20.89, 0.31, -41.51),
        (245, 51.85, None, 0.50, None), (400, 61.0, 17.65, 0.31, -38.0),
        (1392, 53.78, None, 0.46, None), (2000, 61.17, 13.74, 0.30, -34.78),
    ],
    # The thesis prints -4.12 % for the R2 change at 10 %, but (0.46 - 0.48) / 0.48 is -4.17 %.
    "4.9": [
        (62, 53.11, None, 0.48, None),
        (196, 54.01, 1.69, 0.46, -4.17),
        (396, 54.15, 1.96, 0.45, -6.25),
        (810, 55.51, 4.52, 0.43, -10.42),
    ],
    "4.10": [
        (18, 44.86, None, 0.63, None), (62, 53.11, 18.39, 0.48, -23.81),
        (128, 50.45, None, 0.53, None), (196, 54.01, 7.06, 0.46, -13.21),
        (245, 51.85, None, 0.50, None), (396, 54.15, 4.44, 0.45, -10.0),
        (1392, 53.78, None, 0.46, None), (810, 55.51, 3.22, 0.43, -6.52),
    ],
    "4.11": [
        (100, 58.53, None, 0.36, None), (62, 53.11, -9.26, 0.48, 33.33),
        (200, 60.99, None, 0.31, None), (196, 54.01, -11.44, 0.46, 48.39),
        (400, 61.0, None, 0.31, None), (396, 54.15, -11.23, 0.45, 45.16),
        (2000, 61.17, None, 0.30, None), (810, 55.51, -9.25, 0.43, 43.33),
    ],
}

# Source, configuration, trainable parameters, RMSE 100 %, RMSE 10 %, change in %.
THESIS_4_12 = [
    ("This work", "U-Net (Baseline)", "31.04 Mio.", 44.86, 50.45, 12.46),
    ("This work", "AnySat + LP", "1537", 58.53, 60.99, 4.20),
    ("This work", "AnySat + MLP", "0.79 Mio.", 53.11, 54.01, 1.69),
    ("PANGAEA", "CROMA + UPerNet", "46.95 Mio.", 49.19, 51.43, 4.55),
    ("PANGAEA", "S12-MAE + UPerNet", "30.89 Mio.", 51.69, 54.41, 5.26),
]


def as_tuple(record: dict) -> tuple:
    return (
        record["best_epoch"],
        record["rmse"],
        record["rmse_change_pct"] if record["rmse_change_pct"] != "" else None,
        record["r2"],
        record["r2_change_pct"] if record["r2_change_pct"] != "" else None,
    )


@pytest.mark.parametrize("number", sorted(THESIS))
def test_result_tables_match_the_thesis(number: str) -> None:
    table = build_table(number, default_results_dir())
    assert [as_tuple(r) for r in table.records] == THESIS[number]


def test_table_4_12_matches_the_thesis() -> None:
    table = build_table("4.12", default_results_dir())
    rows = [(r["source"], r["configuration"], r["trainable_parameters"], r["rmse_100"],
             r["rmse_10"], r["rmse_change_pct"]) for r in table.records]
    assert rows == THESIS_4_12


def test_best_epoch_at_the_maximum_is_marked() -> None:
    marked = {r["run_id"] for n in ("4.4", "4.7", "4.9")
              for r in build_table(n, default_results_dir()).records
              if r["best_epoch_is_max_epochs"]}
    assert marked == {"lp_100", "lp_10", "lp_5", "lp_1"}
    assert "\u2020" in to_markdown(build_table("4.7", default_results_dir()))


def test_relative_change_uses_rounded_values() -> None:
    assert relative_change(0.4649, 0.4751) == -4.17
    assert relative_change(44.864, 44.86) == 0.0


@pytest.fixture()
def partial_results(tmp_path: Path) -> Path:
    """A results folder with only the 100 % and 10 % U-Net runs and one changed RMSE."""
    for run_id in ("unet_100", "unet_10"):
        shutil.copytree(default_results_dir() / "runs" / run_id, tmp_path / "runs" / run_id)
    path = tmp_path / "runs" / "unet_10" / "test_metrics.txt"
    path.write_text(path.read_text(encoding="utf-8").replace("test_rmse             : 50.45",
                                                             "test_rmse             : 49.86"),
                    encoding="utf-8")
    return tmp_path


def test_cli_tables(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["tables", "--output-dir", str(tmp_path)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        f"table_{n.replace('.', '_')}.{ext}" for n in TABLES for ext in ("csv", "md")
    )
    with (tmp_path / "table_4_9.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[1]["r2_change_pct"] == "-4.17"
    assert "Table 4.12" in capsys.readouterr().out


def test_cli_tables_from_other_results(
    partial_results: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    code = main(["tables", "--table", "4.4", "4.7", "--results-dir", str(partial_results),
                 "--output-dir", str(out)])
    assert code == 1
    text = capsys.readouterr().out
    assert "Table 4.4: skipped" in text and "unet_5, unet_1" in text
    assert "Table 4.7: skipped" in text
    assert not out.exists() or not any(out.iterdir())


def test_tables_read_the_given_results(partial_results: Path) -> None:
    for run_id in ("unet_5", "unet_1"):
        shutil.copytree(default_results_dir() / "runs" / run_id, partial_results / "runs" / run_id)
    table = build_table("4.4", partial_results)
    assert table.records[1]["rmse"] == 49.86
    assert table.records[1]["rmse_change_pct"] == 11.15

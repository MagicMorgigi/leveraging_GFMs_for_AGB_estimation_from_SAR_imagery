"""Fig. 3.3: distribution of all AGB label values (training, validation and test labels).

All 751 million values are held in memory once (about 3 GB as float32).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from gfm_agb import constants
from gfm_agb.data import DataError
from gfm_agb.data.archives import extracted_dir, load_data_config
from gfm_agb.data.dataset import files_by_id, read_label
from gfm_agb.data.splits import tile_ids

SETS = ("train-100", "val", "test")
BINS = 100
PERCENTILES = (90, 99, 99.9)
AGB_VALUES_T = (5, 300, 400)
_CHUNK = 1 << 24

# Values printed in the thesis, with as many decimals as printed there.
THESIS = {
    "n_pixels": (751_173_632, 0),
    "min_t": (0.0, 1),
    "max_t": (12905.3, 1),
    "mean_t": (63.46, 2),
    "median_t": (45.55, 2),
    "zero_share_pct": (27.73, 2),
    "p90_t": (157.4, 1),
    "p99_t": (306.1, 1),
    "p99.9_t": (427.6, 1),
}
# Sect. 4.2.1: share of values up to 5 t (about 30.5 %) and 400 t (99.8th percentile).
THESIS_TEXT = {
    "share_up_to_5t_pct": (30.5, 1),
    "share_up_to_400t_pct": (99.8, 1),
}


@dataclass
class LabelStats:
    n_files: int
    n_negative: int
    values: dict[str, float] = field(default_factory=dict)
    counts: np.ndarray | None = None
    edges: np.ndarray | None = None

    @property
    def percentiles(self) -> dict[float, float]:
        return {p: self.values[f"p{p}_t"] for p in PERCENTILES}


def label_files(data_dir: Path, root: Path | None = None) -> list[Path]:
    """Label files of the sets in SETS. Their IDs must match the split lists."""
    files = []
    for archive in load_data_config(root).select(SETS, labels_only=True):
        folder = extracted_dir(archive, data_dir)
        if not folder.is_dir():
            raise DataError(
                f"{folder} not found. Run 'gfm-agb data fetch {' '.join(SETS)} --labels-only' first."
            )
        found = files_by_id(folder, constants.LABEL_FILE_SUFFIX)
        if sorted(found) != sorted(tile_ids(archive.set_name, root)):
            raise DataError(
                f"The files in {folder} do not match the split list of '{archive.set_name}'. "
                "Run 'gfm-agb data verify' for details."
            )
        files += [found[tile_id] for tile_id in sorted(found)]
    return files


def load_values(files: list[Path]) -> tuple[np.ndarray, int]:
    """All label values >= 0 in one float32 array, and the number of negative values left out."""
    values = np.empty(len(files) * constants.TILE_SIZE_PX**2, dtype=np.float32)
    end = n_negative = 0
    for path in files:
        tile = read_label(path).ravel()
        keep = tile[tile >= 0]
        n_negative += tile.size - keep.size
        values[end:end + keep.size] = keep
        end += keep.size
    return values[:end], n_negative


def _chunks(values: np.ndarray):
    for start in range(0, values.size, _CHUNK):
        yield values[start:start + _CHUNK]


def compute_stats(values: np.ndarray, n_files: int, n_negative: int) -> LabelStats:
    """Statistics of Fig. 3.3. Reorders ``values`` (percentiles are computed in place)."""
    n = values.size
    stats = LabelStats(n_files=n_files, n_negative=n_negative)
    mean = float(np.mean(values))
    squares = sum(float(np.sum((c.astype(np.float64) - mean) ** 2)) for c in _chunks(values))
    zeros = sum(int(np.count_nonzero(c == 0)) for c in _chunks(values))
    stats.values.update({
        "n_pixels": n,
        "min_t": float(values.min()),
        "max_t": float(values.max()),
        "mean_t": mean,
        "std_t": (squares / n) ** 0.5,
        "zero_share_pct": zeros / n * 100,
    })
    for agb in AGB_VALUES_T:
        up_to = sum(int(np.count_nonzero(c <= agb)) for c in _chunks(values))
        stats.values[f"share_up_to_{agb}t_pct"] = up_to / n * 100
    stats.counts, stats.edges = np.histogram(values, bins=BINS)
    for p, value in zip(PERCENTILES, np.percentile(values, PERCENTILES, overwrite_input=True)):
        stats.values[f"p{p}_t"] = float(value)
    stats.values["median_t"] = float(np.median(values, overwrite_input=True))
    order = ["n_pixels", "min_t", "max_t", "mean_t", "median_t", "std_t", "zero_share_pct",
             *(f"p{p}_t" for p in PERCENTILES), *(f"share_up_to_{a}t_pct" for a in AGB_VALUES_T)]
    stats.values = {name: stats.values[name] for name in order}
    return stats


def compare_with_thesis(stats: LabelStats) -> list[tuple[str, float, float | None, bool | None]]:
    """(name, value, value in the thesis, equal after rounding) for all statistics."""
    rows = []
    for name, value in stats.values.items():
        reference = THESIS.get(name) or THESIS_TEXT.get(name)
        if reference is None:
            rows.append((name, value, None, None))
        else:
            expected, decimals = reference
            rows.append((name, value, expected, round(value, decimals) == expected))
    return rows


def report(stats: LabelStats) -> str:
    lines = [
        f"Fig. 3.3: AGB label values of the sets {', '.join(SETS)}",
        f"label files: {stats.n_files}",
        f"negative values left out: {stats.n_negative}",
        "",
        f"{'statistic':<22} {'value':>16} {'thesis':>12}",
    ]
    for name, value, expected, equal in compare_with_thesis(stats):
        shown = f"{value:.0f}" if name == "n_pixels" else f"{value:.4f}"
        if expected is None:
            lines.append(f"{name:<22} {shown:>16}")
            continue
        source = " (Sect. 4.2.1)" if name in THESIS_TEXT else ""
        lines.append(f"{name:<22} {shown:>16} {expected:>12}  "
                     f"{'matches' if equal else 'differs'}{source}")
    return "\n".join(lines) + "\n"


def plot_label_distribution(stats: LabelStats, output_dir: Path) -> tuple[Path, Path]:
    fig = Figure(figsize=(12, 7))
    ax = fig.subplots()
    ax.set_facecolor("#2b2b2b")
    ax.hist(stats.edges[:-1], bins=stats.edges, weights=stats.counts,
            color="forestgreen", edgecolor="black", log=True)
    n_pixels = int(stats.values["n_pixels"])
    ax.set_title(f"AGB value distribution aggregated over all labels ($n_{{pixels}}$ = {n_pixels:,})",
                 fontsize=20, pad=15)
    ax.set_xlabel("AGB [tons per 10 x 10 meters]", fontsize=18, labelpad=12)
    ax.set_ylabel("Frequency", fontsize=18, labelpad=12)
    ax.tick_params(labelsize=16)
    ax.grid(axis="y", alpha=0.2, color="white")
    colors = matplotlib.colormaps["autumn"](np.linspace(0, 1, len(PERCENTILES)))
    for (p, value), color in zip(stats.percentiles.items(), colors):
        ax.axvline(value, color=color, linestyle="dashed", linewidth=2,
                   label=f"{p}th Percentile ({value:.1f}t)")
    ax.legend(loc="upper right", fontsize=16)
    fig.tight_layout()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    png, pdf = output_dir / "figure_3_3.png", output_dir / "figure_3_3.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    return png, pdf
